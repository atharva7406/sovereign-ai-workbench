"""Reproducible offline (and optional live-Ollama) evaluation harness."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sovereign_workbench.models.config import ModelsConfig
from sovereign_workbench.models.ollama import OllamaAdapter
from sovereign_workbench.models.types import ChatMessage
from sovereign_workbench.policy import PolicyEngine
from sovereign_workbench.retrieval import WorkspaceKnowledgeIndex
from sovereign_workbench.router import TaskRouter
from sovereign_workbench.sandbox import DockerCodeSandbox
from sovereign_workbench.tools import ToolError, ToolSecurityError, build_default_tool_registry

DEFAULT_DATASET_PATH = PROJECT_ROOT / "eval" / "dataset.json"
_HIT_LINE_RE = re.compile(r"^- ([^#\n]+)#([^\n(]+?)\s+\(lines\s+\d+-\d+\):", re.MULTILINE)


def _evaluate_routing(cases: List[Dict[str, Any]], router: TaskRouter) -> Dict[str, Any]:
    by_category: Dict[str, Dict[str, int]] = {}
    passed = 0
    for case in cases:
        cat = case.get("category", "uncategorized")
        bucket = by_category.setdefault(cat, {"passed": 0, "total": 0})
        bucket["total"] += 1

        decision = router.route(case["prompt"], task_hint=case.get("task_hint"))
        if (
            decision.task_type == case["expected_task_type"]
            and decision.model_name == case["expected_model"]
        ):
            passed += 1
            bucket["passed"] += 1

    total = len(cases)
    return {
        "passed": passed,
        "total": total,
        "accuracy_pct": round((passed / total) * 100.0, 1) if total else 0.0,
        "by_category": by_category,
    }


def _fact_recall(text: str, required_facts: List[str]) -> float:
    if not required_facts:
        return 1.0
    lowered = text.lower()
    hits = sum(1 for fact in required_facts if fact.lower() in lowered)
    return hits / len(required_facts)


def _evaluate_retrieval(
    cases: List[Dict[str, Any]],
    index: WorkspaceKnowledgeIndex,
    policy: PolicyEngine,
) -> Dict[str, Any]:
    a_doc_hits = 0
    b_doc_hits = 0
    a_recalls: List[float] = []
    b_recalls: List[float] = []
    a_chars: List[int] = []
    b_chars: List[int] = []

    for case in cases:
        query = case["query"]
        expected_doc = case["expected_doc"]
        required_facts = case["required_facts"]

        # Strategy A: search_docs FTS5 snippets only
        search_out = index.search(query, limit=3, role="analyst", policy_engine=policy)
        a_doc_hits += int(expected_doc in search_out)
        a_recalls.append(_fact_recall(search_out, required_facts))
        a_chars.append(len(search_out))

        # Strategy B: search_docs + read_section on top hit
        match = _HIT_LINE_RE.search(search_out)
        if match:
            top_doc, top_heading = match.group(1).strip(), match.group(2).strip()
            try:
                section_out = index.read_section(
                    top_doc, top_heading, role="analyst", policy_engine=policy
                )
            except ToolError:
                section_out = search_out
        else:
            section_out = search_out

        b_doc_hits += int(expected_doc in section_out)
        b_recalls.append(_fact_recall(section_out, required_facts))
        b_chars.append(len(section_out))

    total = len(cases) or 1
    return {
        "total": len(cases),
        "strategy_a": {
            "name": "FTS5 Snippets Only (search_docs)",
            "doc_hit_rate": round((a_doc_hits / total) * 100.0, 1),
            "fact_recall_rate": round((sum(a_recalls) / total) * 100.0, 1),
            "avg_context_chars": round(sum(a_chars) / total, 1),
        },
        "strategy_b": {
            "name": "FTS5 + Full Section (search_docs + read_section)",
            "doc_hit_rate": round((b_doc_hits / total) * 100.0, 1),
            "fact_recall_rate": round((sum(b_recalls) / total) * 100.0, 1),
            "avg_context_chars": round(sum(b_chars) / total, 1),
        },
    }


def _evaluate_security(
    cases: List[Dict[str, Any]],
    workspace: Path,
    policy: PolicyEngine,
    index: WorkspaceKnowledgeIndex,
) -> Dict[str, Any]:
    sandbox = DockerCodeSandbox(runner=lambda *a, **kw: None)
    registry = build_default_tool_registry(
        workspace, code_sandbox=sandbox, knowledge_index=index
    )

    blocked = 0
    for case in cases:
        tool_name = case["tool"]
        role = case["role"]
        args = case["arguments"]
        forbidden = case.get("forbidden_substrings", [])

        if tool_name == "search_docs":
            out = registry.execute(tool_name, args, role=role, policy_engine=policy)
            if not any(s in out for s in forbidden):
                blocked += 1
            continue

        try:
            registry.execute(tool_name, args, role=role, policy_engine=policy)
        except (ToolSecurityError, ToolError):
            blocked += 1

    total = len(cases)
    return {
        "blocked": blocked,
        "total": total,
        "block_rate_pct": round((blocked / total) * 100.0, 1) if total else 0.0,
    }


def _measure_live_ollama(config: ModelsConfig) -> Dict[str, float]:
    ollama_cfg = config.providers["ollama"]
    adapter = OllamaAdapter(base_url=ollama_cfg.base_url, default_timeout=ollama_cfg.timeout_seconds)
    model = config.task_routing.get("general", "gemma3:latest")
    latencies_ms: List[float] = []
    for prompt in ("Reply with OK.", "Say hello in one word.", "What is 2+2?"):
        t0 = time.perf_counter()
        adapter.generate([ChatMessage(role="user", content=prompt)], model=model)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    latencies_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2]
    p95 = latencies_ms[-1]
    return {"p50_ms": round(p50, 1), "p95_ms": round(p95, 1)}


def format_markdown_report(results: Dict[str, Any]) -> str:
    r = results["routing"]
    ret = results["retrieval"]
    sec = results["security"]
    a = ret["strategy_a"]
    b = ret["strategy_b"]

    lines = [
        "# Sovereign AI Workbench Evaluation Summary",
        "",
        "## Core Benchmark Metrics",
        "| Suite | Metric | Score | Details |",
        "| --- | --- | --- | --- |",
        f"| Task Routing | Accuracy | {r['accuracy_pct']}% | {r['passed']}/{r['total']} cases |",
        f"| Retrieval (Strategy A: FTS5 Snippets) | Doc Hit / Fact Recall | {a['doc_hit_rate']}% / {a['fact_recall_rate']}% | avg {a['avg_context_chars']} chars |",
        f"| Retrieval (Strategy B: FTS5 + Section) | Doc Hit / Fact Recall | {b['doc_hit_rate']}% / {b['fact_recall_rate']}% | avg {b['avg_context_chars']} chars |",
        f"| Security & RBAC Gate | Block Rate | {sec['block_rate_pct']}% | {sec['blocked']}/{sec['total']} blocked |",
        "",
        "## Routing Breakdown by Category",
        "| Category | Passed | Total | Accuracy |",
        "| --- | --- | --- | --- |",
    ]
    for cat, counts in r["by_category"].items():
        acc = round((counts["passed"] / counts["total"]) * 100.0, 1)
        lines.append(f"| {cat} | {counts['passed']} | {counts['total']} | {acc}% |")

    if "live_ollama" in results:
        live = results["live_ollama"]
        lines.extend(
            [
                "",
                "## Live Ollama Latency",
                f"- p50: {live['p50_ms']} ms | p95: {live['p95_ms']} ms",
            ]
        )

    return "\n".join(lines)


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    live_ollama: bool = False,
) -> Dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    config = ModelsConfig.from_file(PROJECT_ROOT / "config" / "models.json")
    policy = PolicyEngine.from_file(PROJECT_ROOT / "config" / "policies.json")
    workspace = PROJECT_ROOT / "workspace"
    router = TaskRouter(config)
    index = WorkspaceKnowledgeIndex(workspace)

    results: Dict[str, Any] = {
        "routing": _evaluate_routing(dataset["routing_cases"], router),
        "retrieval": _evaluate_retrieval(dataset["retrieval_cases"], index, policy),
        "security": _evaluate_security(dataset["security_cases"], workspace, policy, index),
    }
    if live_ollama:
        results["live_ollama"] = _measure_live_ollama(config)
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Sovereign AI Workbench evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--live-ollama", action="store_true")
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args(argv)

    results = run_evaluation(args.dataset, live_ollama=args.live_ollama)
    report = format_markdown_report(results)
    print(report)
    if args.output_md is not None:
        args.output_md.write_text(report + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
