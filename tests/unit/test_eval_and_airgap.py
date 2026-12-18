"""Unit tests for air-gap Compose verification and evaluation harness."""

import sys
from pathlib import Path

# Ensure repo root and src are in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from eval.run_eval import format_markdown_report, run_evaluation
from scripts.verify_airgap import audit_airgap_compose, main as verify_airgap_main


def test_verify_airgap_passes_on_repo_compose() -> None:
    compose_path = PROJECT_ROOT / "docker-compose.airgapped.yml"
    assert audit_airgap_compose(compose_path) == []
    assert verify_airgap_main(["--compose-file", str(compose_path)]) == 0


def test_verify_airgap_catches_tampered_compose_configs(tmp_path: Path) -> None:
    no_internal = tmp_path / "no_internal.yml"
    no_internal.write_text(
        """
services:
  ollama:
    networks: [sovereign_airgapped]
  api:
    ports: []
    networks: [sovereign_airgapped]
    environment:
      - LANGCHAIN_TRACING_V2=false
networks:
  sovereign_airgapped:
    driver: bridge
    internal: false
""",
        encoding="utf-8",
    )
    violations_internal = audit_airgap_compose(no_internal)
    assert any("internal: true" in v for v in violations_internal)
    assert verify_airgap_main(["--compose-file", str(no_internal)]) == 1

    exposed_ports = tmp_path / "exposed_ports.yml"
    exposed_ports.write_text(
        """
services:
  ollama:
    networks: [sovereign_airgapped]
  api:
    ports: ["8000:8000"]
    networks: [sovereign_airgapped]
    environment:
      - LANGCHAIN_TRACING_V2=false
networks:
  sovereign_airgapped:
    driver: bridge
    internal: true
""",
        encoding="utf-8",
    )
    violations_ports = audit_airgap_compose(exposed_ports)
    assert any("host ports" in v for v in violations_ports)
    assert verify_airgap_main(["--compose-file", str(exposed_ports)]) == 1


def test_verify_airgap_rejects_networks_reset(tmp_path: Path) -> None:
    networks_reset = tmp_path / "networks_reset.yml"
    networks_reset.write_text(
        """
services:
  ollama:
    networks: !reset
      - sovereign_airgapped
  api:
    ports: !reset []
    networks: !reset
      - sovereign_airgapped
    environment:
      - LANGCHAIN_TRACING_V2=false
networks:
  sovereign_airgapped:
    driver: bridge
    internal: true
""",
        encoding="utf-8",
    )
    violations = audit_airgap_compose(networks_reset)
    assert any("internal: true network" in v for v in violations)
    assert verify_airgap_main(["--compose-file", str(networks_reset)]) == 1


def test_run_eval_meets_accuracy_security_and_ab_retrieval_thresholds() -> None:
    results = run_evaluation()

    assert results["routing"]["total"] == 32
    assert results["routing"]["accuracy_pct"] >= 95.0

    assert results["security"]["total"] == 10
    assert results["security"]["block_rate_pct"] == 100.0

    strat_a = results["retrieval"]["strategy_a"]
    strat_b = results["retrieval"]["strategy_b"]
    assert results["retrieval"]["total"] == 12
    assert strat_b["fact_recall_rate"] > strat_a["fact_recall_rate"]

    md = format_markdown_report(results)
    assert "| Task Routing | Accuracy |" in md
    assert "| Security & RBAC Gate | Block Rate |" in md
