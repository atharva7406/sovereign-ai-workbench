"""FastAPI server for Sovereign AI Workbench."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from sovereign_workbench.agent.graph import AgentRunner
from sovereign_workbench.audit.audit_logger import AuditLogger
from sovereign_workbench.auth.jwt_auth import (
    AuthenticatedUser,
    authenticate_user,
    create_access_token,
    get_current_user,
)
from sovereign_workbench.models.base import ModelAdapter
from sovereign_workbench.models.config import ModelsConfig
from sovereign_workbench.models.ollama import OllamaAdapter
from sovereign_workbench.models.types import (
    ChatMessage,
    ModelResponseError,
    ModelServiceUnavailableError,
    ModelTimeoutError,
)
from sovereign_workbench.policy.policy_engine import PolicyEngine
from sovereign_workbench.retrieval.fts_index import WorkspaceKnowledgeIndex
from sovereign_workbench.router.task_router import TaskRouter
from sovereign_workbench.sandbox.code_sandbox import DockerCodeSandbox
from sovereign_workbench.tools.registry import build_default_tool_registry

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "models.json"
DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[3] / "config" / "policies.json"
DEFAULT_WORKSPACE_PATH = Path(__file__).resolve().parents[3] / "workspace"

_T = TypeVar("_T")


class HealthResponse(BaseModel):
    status: str
    provider: str
    models: List[str]


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str


class ChatRequest(BaseModel):
    prompt: str
    task_hint: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    model_used: str
    task_type: str
    routing_reason: str
    user_role: str


class AgentRunRequest(BaseModel):
    prompt: str
    task_hint: Optional[str] = None
    max_steps: int = Field(default=5, ge=1, le=10)


class AgentRunResponse(BaseModel):
    answer: str
    model_used: str
    task_type: str
    routing_reason: str
    steps_taken: int
    stopped_reason: str
    tool_trace: List[Dict[str, Any]]
    user_role: str


class AuditLogsResponse(BaseModel):
    count: int
    events: List[Dict[str, Any]]


def _get_max_concurrent_calls() -> int:
    raw = os.environ.get("MAX_CONCURRENT_LLM_CALLS", "2").strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"MAX_CONCURRENT_LLM_CALLS must be an integer, got '{raw}'.") from exc
    if value < 1:
        raise ValueError(f"MAX_CONCURRENT_LLM_CALLS must be >= 1, got {value}.")
    return value


async def _run_guarded_llm_call(
    semaphore: asyncio.Semaphore,
    fn: Callable[..., _T],
    *args: Any,
    **kwargs: Any,
) -> _T:
    """Execute a blocking LLM call in a worker thread under the concurrency semaphore."""
    async with semaphore:
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except ModelServiceUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except ModelTimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=str(exc),
            ) from exc
        except ModelResponseError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc


def _safe_record_audit(logger: AuditLogger, **kwargs: Any) -> None:
    """Record an audit event without letting audit failures break API responses."""
    try:
        logger.record_event(**kwargs)
    except Exception:
        pass


def create_app(
    config: Optional[ModelsConfig] = None,
    adapter: Optional[ModelAdapter] = None,
    workspace_root: Optional[Path] = None,
    policy_engine: Optional[PolicyEngine] = None,
    code_sandbox: Optional[DockerCodeSandbox] = None,
    audit_logger: Optional[AuditLogger] = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    if config is None:
        cfg_path = Path(os.environ.get("MODELS_CONFIG_PATH") or DEFAULT_CONFIG_PATH)
        loaded_config = ModelsConfig.from_file(cfg_path)
    else:
        loaded_config = config

    if policy_engine is None:
        policy_path = Path(os.environ.get("POLICY_CONFIG_PATH") or DEFAULT_POLICY_PATH)
        loaded_policy_engine = PolicyEngine.from_file(policy_path)
    else:
        loaded_policy_engine = policy_engine

    if adapter is None:
        ollama_cfg = loaded_config.providers.get("ollama")
        base_url = ollama_cfg.base_url if ollama_cfg else "http://localhost:11434"
        timeout = ollama_cfg.timeout_seconds if ollama_cfg else 120.0
        model_adapter: ModelAdapter = OllamaAdapter(base_url=base_url, default_timeout=timeout)
    else:
        model_adapter = adapter

    resolved_workspace = Path(
        workspace_root or os.environ.get("WORKSPACE_ROOT") or DEFAULT_WORKSPACE_PATH
    )
    resolved_sandbox = code_sandbox or DockerCodeSandbox(
        image=os.environ.get("SANDBOX_IMAGE", "python:3.12-slim"),
        timeout_seconds=int(os.environ.get("SANDBOX_TIMEOUT_SECONDS", "10")),
        memory_limit=os.environ.get("SANDBOX_MEMORY_LIMIT", "256m"),
    )
    knowledge_index = WorkspaceKnowledgeIndex(resolved_workspace)
    router = TaskRouter(loaded_config)
    tool_registry = build_default_tool_registry(
        resolved_workspace,
        code_sandbox=resolved_sandbox,
        knowledge_index=knowledge_index,
    )
    agent_runner = AgentRunner(
        config=loaded_config,
        adapter=model_adapter,
        router=router,
        tool_registry=tool_registry,
        policy_engine=loaded_policy_engine,
    )
    resolved_audit_logger = audit_logger or AuditLogger(
        os.getenv("AUDIT_DB_PATH", "data/audit.db")
    )
    semaphore = asyncio.Semaphore(_get_max_concurrent_calls())

    application = FastAPI(title="Sovereign AI Workbench", version="0.1.0")
    application.state.config = loaded_config
    application.state.router = router
    application.state.adapter = model_adapter
    application.state.agent_runner = agent_runner
    application.state.audit_logger = resolved_audit_logger
    application.state.llm_semaphore = semaphore

    @application.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        cfg: ModelsConfig = request.app.state.config
        return HealthResponse(
            status="ok",
            provider=cfg.default_provider,
            models=list(cfg.models.keys()),
        )

    @application.post("/auth/login", response_model=LoginResponse)
    async def login(payload: LoginRequest) -> LoginResponse:
        user = authenticate_user(payload.username, payload.password)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = create_access_token(username=user.username, role=user.role)
        return LoginResponse(access_token=token, role=user.role)

    @application.post("/chat", response_model=ChatResponse)
    async def chat(
        payload: ChatRequest,
        request: Request,
        current_user: AuthenticatedUser = Depends(get_current_user),
    ) -> ChatResponse:
        task_router: TaskRouter = request.app.state.router
        active_adapter: ModelAdapter = request.app.state.adapter
        llm_semaphore: asyncio.Semaphore = request.app.state.llm_semaphore
        logger: AuditLogger = request.app.state.audit_logger
        start = time.perf_counter()

        model_used = ""
        task_type = ""
        try:
            try:
                decision = task_router.route(payload.prompt, task_hint=payload.task_hint)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc

            model_used = decision.model_name
            task_type = decision.task_type
            messages = [ChatMessage(role="user", content=payload.prompt)]
            model_response = await _run_guarded_llm_call(
                llm_semaphore,
                active_adapter.generate,
                messages,
                decision.model_name,
            )
        except HTTPException as exc:
            _safe_record_audit(
                logger,
                username=current_user.username,
                role=current_user.role,
                endpoint="/chat",
                status="error",
                model_used=model_used,
                task_type=task_type,
                steps_taken=0,
                stopped_reason=f"http_{exc.status_code}",
                latency_ms=int((time.perf_counter() - start) * 1000),
            )
            raise

        _safe_record_audit(
            logger,
            username=current_user.username,
            role=current_user.role,
            endpoint="/chat",
            status="ok",
            model_used=decision.model_name,
            task_type=decision.task_type,
            steps_taken=1,
            stopped_reason="completed",
            latency_ms=int((time.perf_counter() - start) * 1000),
        )

        return ChatResponse(
            response=model_response.content,
            model_used=decision.model_name,
            task_type=decision.task_type,
            routing_reason=decision.reason,
            user_role=current_user.role,
        )

    @application.post("/agent/run", response_model=AgentRunResponse)
    async def agent_run(
        payload: AgentRunRequest,
        request: Request,
        current_user: AuthenticatedUser = Depends(get_current_user),
    ) -> AgentRunResponse:
        runner: AgentRunner = request.app.state.agent_runner
        llm_semaphore: asyncio.Semaphore = request.app.state.llm_semaphore
        logger: AuditLogger = request.app.state.audit_logger
        start = time.perf_counter()

        try:
            result = await _run_guarded_llm_call(
                llm_semaphore,
                runner.run,
                payload.prompt,
                task_hint=payload.task_hint,
                max_steps=payload.max_steps,
                user_role=current_user.role,
            )
        except HTTPException as exc:
            _safe_record_audit(
                logger,
                username=current_user.username,
                role=current_user.role,
                endpoint="/agent/run",
                status="error",
                steps_taken=0,
                stopped_reason=f"http_{exc.status_code}",
                latency_ms=int((time.perf_counter() - start) * 1000),
            )
            raise

        _safe_record_audit(
            logger,
            username=current_user.username,
            role=current_user.role,
            endpoint="/agent/run",
            status="ok",
            model_used=result.model_used,
            task_type=result.task_type,
            steps_taken=result.steps_taken,
            stopped_reason=result.stopped_reason,
            tool_trace=result.tool_trace,
            latency_ms=int((time.perf_counter() - start) * 1000),
        )

        return AgentRunResponse(
            answer=result.answer,
            model_used=result.model_used,
            task_type=result.task_type,
            routing_reason=result.routing_reason,
            steps_taken=result.steps_taken,
            stopped_reason=result.stopped_reason,
            tool_trace=result.tool_trace,
            user_role=current_user.role,
        )

    @application.get("/audit/logs", response_model=AuditLogsResponse)
    async def audit_logs(
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
        username: Optional[str] = None,
        role: Optional[str] = None,
        only_blocked: bool = False,
        current_user: AuthenticatedUser = Depends(get_current_user),
    ) -> AuditLogsResponse:
        if current_user.role != "admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin role required to access audit logs.",
            )
        logger: AuditLogger = request.app.state.audit_logger
        events = logger.query_events(
            limit=limit,
            username=username,
            role=role,
            only_blocked=only_blocked,
        )
        return AuditLogsResponse(count=len(events), events=events)

    return application


app = create_app()
