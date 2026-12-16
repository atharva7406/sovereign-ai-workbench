"""LangGraph agent loop and runner for Sovereign AI Workbench."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from langgraph.graph import END, StateGraph

from sovereign_workbench.agent.state import AgentState
from sovereign_workbench.models.base import ModelAdapter
from sovereign_workbench.models.config import ModelsConfig
from sovereign_workbench.models.types import ChatMessage, ToolCall
from sovereign_workbench.policy.policy_engine import PolicyEngine
from sovereign_workbench.router.task_router import TaskRouter
from sovereign_workbench.tools.file_tools import ToolError, ToolSecurityError
from sovereign_workbench.tools.registry import ToolRegistry

_MAX_TRACE_OUTPUT_CHARS = 500
_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to local workspace tools. "
    "When asked about local files or workspace contents, use the available tools "
    "to inspect them and never guess file contents."
)


@dataclass(frozen=True)
class AgentRunResult:
    """Final structured output from an AgentRunner execution."""

    answer: str
    model_used: str
    task_type: str
    routing_reason: str
    steps_taken: int
    stopped_reason: str
    tool_trace: List[Dict[str, Any]]


def _truncate_output(text: str, limit: int = _MAX_TRACE_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "... [truncated]"


def _serialize_tool_calls(tool_calls: List[ToolCall]) -> Optional[List[Dict[str, Any]]]:
    if not tool_calls:
        return None
    serialized: List[Dict[str, Any]] = []
    for tc in tool_calls:
        entry: Dict[str, Any] = {
            "function": {
                "name": tc.name,
                "arguments": tc.arguments,
            }
        }
        if tc.call_id:
            entry["id"] = tc.call_id
        serialized.append(entry)
    return serialized


def build_agent_graph(
    adapter: ModelAdapter,
    tool_registry: ToolRegistry,
    policy_engine: Optional[PolicyEngine] = None,
):
    """Build and compile the two-node LangGraph tool-calling StateGraph."""
    all_schemas = tool_registry.get_ollama_schemas()

    def call_model(state: AgentState) -> Dict[str, Any]:
        visible_schemas = (
            policy_engine.filter_schemas_for_role(state["user_role"], all_schemas)
            if policy_engine is not None
            else all_schemas
        )
        tools_param = visible_schemas if visible_schemas else None

        response = adapter.generate(
            state["messages"],
            model=state["model_name"],
            tools=tools_param,
        )
        new_steps = state["steps"] + 1
        assistant_msg = ChatMessage(
            role=response.role,
            content=response.content,
            tool_calls=_serialize_tool_calls(response.tool_calls),
        )
        updated_messages = [*state["messages"], assistant_msg]

        if not response.tool_calls:
            return {
                "messages": updated_messages,
                "steps": new_steps,
                "pending_tool_calls": [],
                "final_answer": response.content,
                "stopped_reason": "completed",
            }

        if new_steps >= state["max_steps"]:
            return {
                "messages": updated_messages,
                "steps": new_steps,
                "pending_tool_calls": response.tool_calls,
                "final_answer": response.content,
                "stopped_reason": "max_steps_reached",
            }

        return {
            "messages": updated_messages,
            "steps": new_steps,
            "pending_tool_calls": response.tool_calls,
        }

    def execute_tools(state: AgentState) -> Dict[str, Any]:
        updated_messages = list(state["messages"])
        updated_trace = list(state["tool_trace"])

        for tc in state["pending_tool_calls"]:
            try:
                output = tool_registry.execute(
                    tc.name,
                    tc.arguments,
                    role=state["user_role"],
                    policy_engine=policy_engine,
                )
                status = "ok"
            except ToolSecurityError as exc:
                output = f"Security error: {exc}"
                status = "blocked"
            except ToolError as exc:
                output = f"Tool error: {exc}"
                status = "error"

            updated_trace.append(
                {
                    "step": state["steps"],
                    "tool_name": tc.name,
                    "arguments": tc.arguments,
                    "status": status,
                    "output": _truncate_output(output),
                }
            )
            updated_messages.append(
                ChatMessage(
                    role="tool",
                    content=output,
                    tool_name=tc.name,
                )
            )

        return {
            "messages": updated_messages,
            "tool_trace": updated_trace,
            "pending_tool_calls": [],
        }

    def route_after_model(state: AgentState) -> Literal["execute_tools", "__end__"]:
        if state["pending_tool_calls"] and state["steps"] < state["max_steps"]:
            return "execute_tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("execute_tools", execute_tools)
    graph.set_entry_point("call_model")
    graph.add_conditional_edges(
        "call_model",
        route_after_model,
        {
            "execute_tools": "execute_tools",
            END: END,
        },
    )
    graph.add_edge("execute_tools", "call_model")
    return graph.compile()


class AgentRunner:
    """High-level runner combining TaskRouter, capability checks, and the LangGraph loop."""

    def __init__(
        self,
        config: ModelsConfig,
        adapter: ModelAdapter,
        router: TaskRouter,
        tool_registry: ToolRegistry,
        policy_engine: Optional[PolicyEngine] = None,
    ) -> None:
        self._config = config
        self._adapter = adapter
        self._router = router
        self._tool_registry = tool_registry
        self._policy_engine = policy_engine
        self._graph = build_agent_graph(
            adapter=adapter,
            tool_registry=tool_registry,
            policy_engine=policy_engine,
        )

    def _select_tool_capable_model(self, model_name: str, routing_reason: str) -> tuple[str, str]:
        meta = self._config.get_model(model_name)
        if meta is not None and "tools" in meta.capabilities:
            return model_name, routing_reason

        for candidate in self._config.list_models():
            if "tools" in candidate.capabilities:
                updated_reason = (
                    f"{routing_reason}; upgraded from '{model_name}' to '{candidate.name}' "
                    "for tool-calling capability"
                )
                return candidate.name, updated_reason

        return model_name, routing_reason

    def run(
        self,
        prompt: str,
        task_hint: Optional[str] = None,
        max_steps: int = 5,
        user_role: str = "analyst",
    ) -> AgentRunResult:
        """Route the prompt, run the LangGraph tool-calling loop, and return the result."""
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1.")

        effective_max_steps = (
            self._policy_engine.clamp_max_steps(user_role, max_steps)
            if self._policy_engine is not None
            else max_steps
        )

        decision = self._router.route(prompt, task_hint=task_hint)
        model_name, routing_reason = self._select_tool_capable_model(
            decision.model_name,
            decision.reason,
        )

        initial_state: AgentState = {
            "messages": [
                ChatMessage(role="system", content=_SYSTEM_PROMPT),
                ChatMessage(role="user", content=prompt),
            ],
            "model_name": model_name,
            "user_role": user_role,
            "steps": 0,
            "max_steps": effective_max_steps,
            "tool_trace": [],
            "pending_tool_calls": [],
            "final_answer": "",
            "stopped_reason": "",
        }

        final_state = self._graph.invoke(initial_state)

        return AgentRunResult(
            answer=final_state["final_answer"],
            model_used=model_name,
            task_type=decision.task_type,
            routing_reason=routing_reason,
            steps_taken=final_state["steps"],
            stopped_reason=final_state["stopped_reason"],
            tool_trace=final_state["tool_trace"],
        )
