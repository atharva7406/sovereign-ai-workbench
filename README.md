# Sovereign AI Workbench

On-premise, air-gapped agentic AI workbench for confidential industrial workflows — combining deterministic task routing, a LangGraph tool-calling agent, vectorless SQLite FTS5 knowledge retrieval, deny-by-default RBAC, ephemeral Docker Python sandboxing, and sanitized SQLite audit logging.

**Status:** `75/75 unit tests passing` · `Static + live air-gap audit passing` · `Live DockerCodeSandbox verified` · `Offline eval: 100% routing (32/32), 100% RBAC block rate (10/10)`

---

## Design Constraints & Security Posture

| Control | Implementation |
| --- | --- |
| **Air-Gapped Network** | `docker-compose.airgapped.yml` defines `sovereign_airgapped` (`internal: true`), clears `api` host `ports`, and attaches `api` + `ollama` exclusively to it |
| **Zero Outbound Telemetry** | `LANGCHAIN_TRACING_V2=false` and `LANGSMITH_TRACING=false` set in `.env.example` and `docker-compose.airgapped.yml` |
| **Deny-by-Default RBAC** | `PolicyEngine` (`config/policies.json`) enforces `analyst` (`list_files`, `read_file`, `search_docs`, `read_section`; `max_agent_steps=5`; `denied_doc_tags=["restricted"]`), `admin` (adds `run_python`; `max_agent_steps=8`; `denied_doc_tags=[]`), and unknown roles (`allowed_tools=[]`, `max_agent_steps=1`) |
| **Ephemeral Code Sandbox** | `DockerCodeSandbox` runs `docker run --rm -i --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=16m --cap-drop ALL --security-opt no-new-privileges --user 65534:65534 --memory 256m --cpus 0.5 --pids-limit 64 <image> python -I -` with timeout `docker rm -f` cleanup |
| **No Docker Socket Mount** | `docker-compose.yml` does **not** mount `/var/run/docker.sock` into `api` |
| **Sanitized Audit Trail** | `AuditLogger` writes to SQLite (WAL mode) with `threading.Lock`, stripping raw tool `output` and truncating argument values to `<= 120` chars; `GET /audit/logs` requires `role == "admin"` |

---

## Architecture

```mermaid
flowchart LR
    Client["Client (JWT Bearer)"] --> API["FastAPI (src/sovereign_workbench/api/main.py)\n/health · /auth/login · /chat · /agent/run · /audit/logs"]
    API --> Auth["JWT Auth (HS256)\nget_current_user"]
    API --> Router["TaskRouter\n(code / document / general)"]
    API --> Agent["LangGraph AgentRunner\n(call_model <-> execute_tools)"]
    Router --> Agent
    Agent --> Policy["PolicyEngine\nschema filter + step clamp\ntool auth + denied_doc_tags"]
    Policy --> Registry["ToolRegistry\nlist_files · read_file\nsearch_docs · read_section · run_python"]
    Registry --> Retrieval["WorkspaceKnowledgeIndex\n(SQLite FTS5 + Markdown sections)"]
    Registry --> Sandbox["DockerCodeSandbox\n(--network none, --read-only)"]
    Agent --> Ollama["OllamaAdapter -> Ollama (/api/chat)"]
    API --> Audit["AuditLogger (SQLite WAL)\nsanitized tool_trace_json"]
```

---

## Worked Request Trace (`analyst` -> `POST /agent/run`)

```text
1. Client calls POST /auth/login (analyst) -> receives HS256 JWT with {"sub": "analyst", "role": "analyst", "exp": ...}.
2. Client calls POST /agent/run {"prompt": "Find pressure limits and check security_incident_keys.md", "max_steps": 10}.
3. FastAPI get_current_user validates Bearer token -> AuthenticatedUser(username="analyst", role="analyst").
4. AgentRunner.run:
   - PolicyEngine.clamp_max_steps("analyst", 10) -> clamps max_steps to 5.
   - TaskRouter.route(...) -> "document" ("gemma3:latest"); upgraded to "qwen3:8b" because "tools" capability is required.
   - PolicyEngine.filter_schemas_for_role("analyst", ...) -> offers ONLY [list_files, read_file, search_docs, read_section] (run_python hidden).
5. LangGraph loop:
   - Step 1 (call_model) -> model requests search_docs(query="Pressure Limits").
     execute_tools -> WorkspaceKnowledgeIndex.search(..., role="analyst", policy_engine=policy) -> returns cooling_loop_sop.md#Pressure Limits (lines 8-11) (restricted docs filtered out).
   - Step 2 (call_model) -> model requests read_section(path="cooling_loop_sop.md", heading="Pressure Limits").
     execute_tools -> returns "cooling_loop_sop.md#Pressure Limits (lines 8-11)\n\n...".
   - Step 3 (call_model) -> model attempts read_file(path="security_incident_keys.md").
     execute_tools -> PolicyEngine.authorize_document_tags("analyst", ["security", "restricted"]) raises PolicyViolationError -> recorded in tool_trace with status="blocked", fed back to model as "Security error: ...".
   - Step 4 (call_model) -> model returns final answer citing pressure limits and noting restricted access.
6. AuditLogger.record_event persists 1 row to audit_events:
   - status="blocked", blocked_actions_count=1, tool_calls_count=3, steps_taken=4
   - tool_trace_json keeps step, tool_name, status, and truncated arguments ONLY — raw tool output is stripped.
```

---

## Verification Matrix (Truthful Status)

| Category | Status | Scope & Notes |
| --- | --- | --- |
| **Unit / Static Verified** | Passing | `pytest tests/unit` (**75 passed** across 12 test files using mocked `ModelAdapter` / fake sandbox runner); `python scripts/verify_airgap.py` (static Compose audit); `python eval/run_eval.py` (deterministic offline benchmark) |
| **Live Runtime Verified** | Passing | `python scripts/verify_airgap.py --live` (`AIR-GAP VERIFICATION PASSED (static + live)`: internal `/health`, `/auth/login`, `/audit/logs` succeed; outbound TCP `1.1.1.1:443` blocked; both containers exclusively on `sovereign_airgapped` with `internal=true` and `"Gateway": ""`); Live `DockerCodeSandbox` smoke test (`print(2 + 2)` -> `exit_code=0`; outbound socket to `1.1.1.1:80` -> `OSError: [Errno 101] Network is unreachable`, `exit_code=1`; `time.sleep(10)` with 3s timeout -> `exit_code=124`, `timed_out=True`, zero leftover containers in `docker ps -a`) |
| **Optional / Pending Live Runtime Check** | Not yet run | `python eval/run_eval.py --live-ollama` p50/p95 local latency (requires pre-pulling local Ollama models) |
| **Explicitly Out of Scope** | Not built | Frontend web UI, cloud LLM fallbacks, vector database / embeddings, separate `/var/run/docker.sock` sandbox worker daemon (omitted intentionally to avoid host-root socket exposure) |

---

## Measured Benchmarks (`python eval/run_eval.py`)

> **Honesty note:** Routing (32 prompts) and security (10 adversarial cases) are deterministic in-repo regression suites. The retrieval A/B comparison covers 12 curated queries over the 4 local workspace documents (`pump_inspection_sop.txt`, `cooling_loop_sop.md`, `telemetry_alert_runbook.md`, `index.md`).

```markdown
# Sovereign AI Workbench Evaluation Summary

## Core Benchmark Metrics
| Suite | Metric | Score | Details |
| --- | --- | --- | --- |
| Task Routing | Accuracy | 100.0% | 32/32 cases |
| Retrieval (Strategy A: FTS5 Snippets) | Doc Hit / Fact Recall | 100.0% / 60.8% | avg 578.7 chars |
| Retrieval (Strategy B: FTS5 + Section) | Doc Hit / Fact Recall | 100.0% / 91.7% | avg 391.1 chars |
| Security & RBAC Gate | Block Rate | 100.0% | 10/10 blocked |

## Routing Breakdown by Category
| Category | Passed | Total | Accuracy |
| --- | --- | --- | --- |
| general | 7 | 7 | 100.0% |
| code | 7 | 7 | 100.0% |
| document | 7 | 7 | 100.0% |
| multilingual | 5 | 5 | 100.0% |
| task_hint_override | 6 | 6 | 100.0% |
```

Reproduce locally:

```bash
python eval/run_eval.py
# Optional live Ollama p50/p95 latency check:
python eval/run_eval.py --live-ollama
```

---

## Quickstart

### 1. Host Dev Mode

```bash
pip install -e ".[dev]"
cp .env.example .env
uvicorn sovereign_workbench.api.main:app --host 127.0.0.1 --port 8000
```

### 2. Air-Gapped Docker Compose Mode

```bash
# While online: build and pre-pull local models into the persistent ollama_data volume
docker compose up --build -d
docker compose exec ollama ollama pull qwen3:8b
docker compose exec ollama ollama pull gemma3:latest
docker compose exec ollama ollama pull aya-expanse:8b

# Switch to air-gapped mode (internal: true network, no host ports, telemetry disabled)
docker compose -f docker-compose.yml -f docker-compose.airgapped.yml up -d
```

### 3. Verification Commands

```bash
pytest tests/unit
python scripts/verify_airgap.py
python eval/run_eval.py

# Live air-gap check inside running Compose containers:
python scripts/verify_airgap.py --live
```

---

## Security Decisions

- **Path traversal & Windows edge cases (`_resolve_safe_path`)**: Rejects empty strings, null bytes (`\x00`), `Path.is_absolute()`, Windows `drive` (`D:foo.txt`), `root` (`\Windows`), and leading `/` or `\` before resolving both `workspace_root` and target with `.resolve()` and verifying `target.is_relative_to(workspace_resolved)`.
- **Defense in depth beyond schema filtering**: Hiding `run_python` from `analyst` schemas reduces accidental tool calls, but `ToolRegistry.execute` always enforces `PolicyEngine.authorize_tool` before tool lookup/execution and `authorize_document_tags` on `read_file`, `read_section`, and `search_docs`.
- **LLM argument injection defense**: `ToolRegistry.execute` rejects any `role` or `policy_engine` keys supplied inside LLM `arguments`, passing the authenticated server-side context explicitly.
- **No `/var/run/docker.sock` mount in Compose**: Mounting the Docker socket into `api` grants root-equivalent host control; `docker-compose.yml` omits it intentionally. `DockerCodeSandbox` works when `api` runs on a host with Docker, and fails closed with `ToolError` when `docker` CLI is absent inside the container.
- **Audit log sanitization**: `sanitize_tool_trace` strips raw tool `output` completely and truncates argument values to `<= 120` chars so restricted document contents never leak into `audit_events`.

---

## Repository Structure

```text
.
├── config/
│   ├── models.json              # Provider config, model metadata, task_routing
│   └── policies.json            # Deny-by-default RBAC & denied_doc_tags
├── docs/
│   └── model_adapter.md         # Milestone 1 ModelAdapter design note
├── eval/
│   ├── dataset.json             # 32 routing, 12 retrieval, 10 security cases
│   └── run_eval.py              # Offline benchmark + optional --live-ollama
├── scripts/
│   └── verify_airgap.py         # Static & --live air-gap Compose verifier
├── src/sovereign_workbench/
│   ├── agent/                   # LangGraph StateGraph & AgentRunner
│   ├── api/                     # FastAPI app (/health, /auth/login, /chat, /agent/run, /audit/logs)
│   ├── audit/                   # Thread-safe SQLite AuditLogger
│   ├── auth/                    # HS256 PyJWT auth & dev demo users
│   ├── models/                  # ModelAdapter ABC, OllamaAdapter, ModelsConfig
│   ├── policy/                  # PolicyEngine & PolicyViolationError
│   ├── retrieval/               # Stdlib Markdown parser & SQLite FTS5 index
│   ├── router/                  # Deterministic TaskRouter
│   ├── sandbox/                 # Ephemeral hardened DockerCodeSandbox
│   └── tools/                   # WorkspaceFileTools & ToolRegistry
├── tests/
│   ├── integration/             # Live Ollama integration test
│   └── unit/                    # 75 unit tests across 12 test modules
├── workspace/                   # Sample SOPs/runbooks (incl. restricted fixture)
├── Dockerfile
├── docker-compose.yml
├── docker-compose.airgapped.yml
├── pyproject.toml
├── .env.example
└── WHAT_BROKE.md
```
