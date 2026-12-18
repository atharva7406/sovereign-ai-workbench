"""Static and live air-gap verification for Sovereign AI Workbench."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_AIRGAP_COMPOSE = Path(__file__).resolve().parents[1] / "docker-compose.airgapped.yml"
DEFAULT_BASE_COMPOSE = Path(__file__).resolve().parents[1] / "docker-compose.yml"


def _load_compose_yaml(path: Path) -> Dict[str, Any]:
    """Load Docker Compose YAML, supporting Compose !reset tags cleanly."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        class _ComposeLoader(yaml.SafeLoader):
            pass

        def _construct_reset(loader: yaml.SafeLoader, node: yaml.Node) -> None:
            if isinstance(node, yaml.SequenceNode):
                loader.construct_sequence(node)
            elif isinstance(node, yaml.MappingNode):
                loader.construct_mapping(node)
            else:
                loader.construct_scalar(node)
            return None

        _ComposeLoader.add_constructor("!reset", _construct_reset)
        data = yaml.load(text, Loader=_ComposeLoader)
        return data if isinstance(data, dict) else {}
    except ImportError:
        return _parse_compose_fallback(text)


def _parse_compose_fallback(text: str) -> Dict[str, Any]:
    """Minimal stdlib YAML subset fallback when PyYAML is not installed."""
    has_internal = "internal: true" in text
    ports_cleared = "ports: !reset []" in text or "ports: []" in text
    tracing_disabled = "LANGCHAIN_TRACING_V2=false" in text
    has_network_reset = "networks: !reset" in text
    return {
        "_fallback": True,
        "_has_internal": has_internal,
        "_ports_cleared": ports_cleared,
        "_tracing_disabled": tracing_disabled,
        "_has_network_reset": has_network_reset,
    }


def _env_has_flag(env_section: Any, key: str, expected: str) -> bool:
    if isinstance(env_section, dict):
        return str(env_section.get(key, "")).strip().lower() == expected.lower()
    if isinstance(env_section, list):
        target = f"{key}={expected}".lower()
        return any(str(item).strip().lower() == target for item in env_section)
    return False


def audit_airgap_compose(compose_path: Path) -> List[str]:
    """Validate air-gapped Compose configuration and return a list of violations."""
    if not compose_path.is_file():
        return [f"Air-gapped compose file not found: {compose_path}"]

    data = _load_compose_yaml(compose_path)
    if data.get("_fallback"):
        violations: List[str] = []
        if not data.get("_has_internal"):
            violations.append("Missing 'internal: true' network definition.")
        if not data.get("_ports_cleared"):
            violations.append("API service does not clear published host ports.")
        if not data.get("_tracing_disabled"):
            violations.append("API service does not set LANGCHAIN_TRACING_V2=false.")
        if data.get("_has_network_reset"):
            violations.append("Services must not use 'networks: !reset' (clears network attachment).")
        return violations

    violations = []
    networks = data.get("networks") or {}
    internal_networks = {
        name
        for name, cfg in networks.items()
        if isinstance(cfg, dict) and cfg.get("internal") is True
    }
    if not internal_networks:
        violations.append("No network with 'internal: true' is defined.")

    services = data.get("services") or {}
    api_svc = services.get("api") or {}
    ollama_svc = services.get("ollama") or {}

    if "ports" not in api_svc or api_svc.get("ports") not in ([], None):
        violations.append("Service 'api' must explicitly clear host ports (ports: !reset [] or []).")

    for svc_name, svc_cfg in (("api", api_svc), ("ollama", ollama_svc)):
        svc_nets = svc_cfg.get("networks") or []
        if isinstance(svc_nets, dict):
            svc_net_names = list(svc_nets.keys())
        elif isinstance(svc_nets, list):
            svc_net_names = [str(n) for n in svc_nets]
        else:
            svc_net_names = []

        if not svc_net_names or not set(svc_net_names).issubset(internal_networks):
            violations.append(
                f"Service '{svc_name}' must attach exclusively to an internal: true network "
                f"(found: {svc_net_names}, internal: {sorted(internal_networks)})."
            )

    if not _env_has_flag(api_svc.get("environment"), "LANGCHAIN_TRACING_V2", "false"):
        violations.append("Service 'api' must set LANGCHAIN_TRACING_V2=false.")

    return violations


def run_live_airgap_check(base_compose: Path, airgap_compose: Path) -> List[str]:
    """Verify live air-gapped containers: internal API works and outbound internet fails."""
    probe_script = (
        "import json, socket, urllib.request; "
        "h = urllib.request.urlopen('http://localhost:8000/health', timeout=5).read().decode(); "
        "assert json.loads(h)['status'] == 'ok'; "
        "req = urllib.request.Request('http://localhost:8000/auth/login', "
        "data=json.dumps({'username':'admin','password':'admin-dev-password'}).encode(), "
        "headers={'Content-Type':'application/json'}, method='POST'); "
        "tok = json.loads(urllib.request.urlopen(req, timeout=5).read().decode())['access_token']; "
        "audit_req = urllib.request.Request('http://localhost:8000/audit/logs', "
        "headers={'Authorization': f'Bearer {tok}'}); "
        "audit = json.loads(urllib.request.urlopen(audit_req, timeout=5).read().decode()); "
        "assert 'events' in audit; "
        "blocked = False\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 443), timeout=3)\n"
        "except OSError:\n"
        "    blocked = True\n"
        "assert blocked, 'Outbound TCP connection unexpectedly succeeded!'; "
        "print('LIVE_AIRGAP_OK')"
    )
    cmd = [
        "docker",
        "compose",
        "-f",
        str(base_compose),
        "-f",
        str(airgap_compose),
        "exec",
        "-T",
        "api",
        "python",
        "-c",
        probe_script,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0 or "LIVE_AIRGAP_OK" not in proc.stdout:
        return [f"Live air-gap probe failed (exit={proc.returncode}): {proc.stderr or proc.stdout}"]
    return []


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify air-gap Compose configuration.")
    parser.add_argument(
        "--compose-file",
        type=Path,
        default=DEFAULT_AIRGAP_COMPOSE,
        help="Path to air-gapped compose override file.",
    )
    parser.add_argument(
        "--base-compose",
        type=Path,
        default=DEFAULT_BASE_COMPOSE,
        help="Path to base docker-compose.yml (used with --live).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live container verification via docker compose exec.",
    )
    args = parser.parse_args(argv)

    violations = audit_airgap_compose(args.compose_file)
    if not violations and args.live:
        violations.extend(run_live_airgap_check(args.base_compose, args.compose_file))

    if violations:
        print("AIR-GAP VERIFICATION FAILED:")
        for v in violations:
            print(f"  - {v}")
        return 1

    mode = "static + live" if args.live else "static"
    print(f"AIR-GAP VERIFICATION PASSED ({mode}): {args.compose_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
