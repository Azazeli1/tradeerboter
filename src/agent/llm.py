"""LLM client with rule-based fallback."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any


def _has_openai() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def _has_anthropic() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def chat(prompt: str, system: str = "", context: dict | None = None) -> str:
    """
    Send prompt to LLM. Falls back to structured rule-based response.
    """
    full_context = json.dumps(context or {}, indent=2, default=str)[:12000]

    if _has_openai():
        return _openai_chat(prompt, system, full_context)
    if _has_anthropic():
        return _anthropic_chat(prompt, system, full_context)
    return _rule_based_response(prompt, context or {})


def _openai_chat(prompt: str, system: str, context: str) -> str:
    api_key = os.environ["OPENAI_API_KEY"]
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system or "You are a quantitative crypto trading research agent."},
            {"role": "user", "content": f"Context:\n{context}\n\nTask:\n{prompt}"},
        ],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]


def _anthropic_chat(prompt: str, system: str, context: str) -> str:
    api_key = os.environ["ANTHROPIC_API_KEY"]
    model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    payload = {
        "model": model,
        "max_tokens": 4096,
        "system": system or "You are a quantitative crypto trading research agent.",
        "messages": [{"role": "user", "content": f"Context:\n{context}\n\nTask:\n{prompt}"}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode(),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return data["content"][0]["text"]


def _rule_based_response(prompt: str, context: dict) -> str:
    """Deterministic analyst when no LLM API key is configured."""
    lines = ["# AI Research Agent (Rule-Based Mode)", "", "No LLM API key detected. Set OPENAI_API_KEY or ANTHROPIC_API_KEY for full AI analysis.", ""]

    summary = context.get("research_summary") or context.get("full_period_portfolio") or {}
    if summary:
        pf = summary.get("Profit Factor") or summary.get("full_period_portfolio", {}).get("Profit Factor", "N/A")
        ret = summary.get("Return %") or summary.get("full_period_portfolio", {}).get("Return %", "N/A")
        lines.append(f"## Portfolio Snapshot")
        lines.append(f"- Profit Factor: {pf}")
        lines.append(f"- Return: {ret}%")
        lines.append("")

    oos = context.get("oos_validation", {}).get("out_of_sample", {})
    if oos:
        lines.append("## OOS Validation")
        lines.append(f"- OOS Profit Factor: {oos.get('Profit Factor', 'N/A')}")
        lines.append(f"- OOS Return: {oos.get('Return %', 'N/A')}%")
        deg = context.get("oos_validation", {}).get("degradation_pct", {})
        if deg:
            lines.append(f"- IS→OOS PF degradation: {deg.get('Profit Factor', 'N/A')}%")
        lines.append("")

    regime = context.get("regime_analysis")
    if regime:
        lines.append("## Regime Analysis")
        for row in regime:
            lines.append(f"- {row.get('regime')}: expectancy={row.get('expectancy')}, trades={row.get('trades')}")
        lines.append("")

    sessions = context.get("session_analysis")
    if sessions:
        lines.append("## Best Sessions (UTC)")
        for row in sessions[:3]:
            lines.append(f"- {row.get('session')}: expectancy={row.get('expectancy')}, WR={row.get('win_rate')}%")
        lines.append("")

    opt = context.get("optimization")
    if opt:
        lines.append("## Optimization (IS → OOS)")
        is_m = opt.get("is_metrics", {})
        oos_m = opt.get("oos_metrics", {})
        lines.append(f"- Best IS PF: {is_m.get('Profit Factor', 'N/A')}")
        lines.append(f"- OOS PF after optimization: {oos_m.get('Profit Factor', 'N/A')}")
        lines.append("")

    lines.extend([
        "## Recommendations",
        "1. Do NOT select coins by backtest — keep objective universe.",
        "2. Enable regime filter (trending only) if ranging shows negative expectancy.",
        "3. Apply session filter only after OOS validation of session stats.",
        "4. Run paper trading 30+ days before live deployment.",
        "5. Set OPENAI_API_KEY for deeper AI-driven hypothesis generation.",
    ])
    return "\n".join(lines)
