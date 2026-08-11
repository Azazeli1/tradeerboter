"""Agent tools for research orchestration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def tool_run_research() -> dict[str, Any]:
    """Execute full research pipeline."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_research.py")],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    return {
        "success": result.returncode == 0,
        "stdout": result.stdout[-8000:] if result.stdout else "",
        "stderr": result.stderr[-2000:] if result.stderr else "",
    }


def tool_load_reports() -> dict[str, Any]:
    """Load all research reports into context."""
    reports_dir = ROOT / "reports"
    context: dict[str, Any] = {}
    for name in [
        "research_summary.json",
        "oos_validation.json",
        "monte_carlo.json",
        "regime_analysis.json",
        "session_analysis.json",
        "optimization.json",
    ]:
        path = reports_dir / name
        if path.exists():
            context[name.replace(".json", "")] = json.loads(path.read_text())
    return context


def tool_run_optimization() -> dict[str, Any]:
    """Run IS-only parameter optimization."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_optimization.py")],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    return {
        "success": result.returncode == 0,
        "stdout": result.stdout[-5000:] if result.stdout else "",
        "stderr": result.stderr[-2000:] if result.stderr else "",
    }


def tool_paper_status() -> dict[str, Any]:
    """Get paper trading account status."""
    state_path = ROOT / "data" / "paper" / "account.json"
    if not state_path.exists():
        return {"status": "not_started", "message": "Run paper trading first"}
    return json.loads(state_path.read_text())


def tool_run_paper_cycle() -> dict[str, Any]:
    """Execute one paper trading cycle."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_paper.py"), "--once"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    return {
        "success": result.returncode == 0,
        "stdout": result.stdout[-3000:] if result.stdout else "",
        "stderr": result.stderr[-1000:] if result.stderr else "",
    }


def tool_update_config(updates: dict[str, Any]) -> dict[str, Any]:
    """Merge updates into research.yaml (agent-proposed changes)."""
    import yaml

    config_path = ROOT / "config" / "research.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    def deep_merge(base: dict, patch: dict) -> dict:
        for k, v in patch.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                deep_merge(base[k], v)
            else:
                base[k] = v
        return base

    deep_merge(cfg, updates)
    with open(config_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    return {"success": True, "updated_keys": list(updates.keys())}


TOOLS = {
    "run_research": tool_run_research,
    "load_reports": tool_load_reports,
    "run_optimization": tool_run_optimization,
    "paper_status": tool_paper_status,
    "run_paper_cycle": tool_run_paper_cycle,
    "update_config": tool_update_config,
}
