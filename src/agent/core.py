"""AI Research Agent — orchestrates pipeline, analysis, and paper trading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.agent.llm import chat
from src.agent.tools import TOOLS, tool_load_reports

ROOT = Path(__file__).resolve().parents[2]

SYSTEM_PROMPT = """You are the TradeerBoter AI Research Agent for Bybit altcoin perpetual futures.

Your role:
- Analyze backtest results objectively (no survivorship bias)
- Recommend filter/regime/session changes validated on OOS data
- Never suggest selecting coins by historical profitability alone
- Guide toward paper trading before live deployment
- Explain what works, what fails, and what data is missing

Be concise, data-driven, and skeptical of overfitting."""


class ResearchAgent:
    """Autonomous research agent with tool use."""

    def __init__(self, memory_path: Path | None = None):
        self.memory_path = memory_path or ROOT / "data" / "agent" / "memory.json"
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory: list[dict] = self._load_memory()

    def _load_memory(self) -> list[dict]:
        if self.memory_path.exists():
            return json.loads(self.memory_path.read_text())
        return []

    def _save_memory(self, entry: dict) -> None:
        self.memory.append(entry)
        self.memory = self.memory[-50:]  # keep last 50 interactions
        self.memory_path.write_text(json.dumps(self.memory, indent=2, default=str))

    def run_tool(self, name: str, **kwargs) -> Any:
        if name not in TOOLS:
            raise ValueError(f"Unknown tool: {name}. Available: {list(TOOLS.keys())}")
        fn = TOOLS[name]
        if name == "update_config":
            return fn(kwargs.get("updates", {}))
        return fn()

    def analyze(self, question: str = "Provide a full research brief and next steps.") -> str:
        """Load reports and generate AI analysis."""
        reports = tool_load_reports()
        # Flatten research_summary for LLM context
        context = {**reports}
        if "research_summary" in context:
            rs = context["research_summary"]
            context["full_period_portfolio"] = rs.get("full_period_portfolio")
            context["oos_validation"] = rs.get("oos_validation")
            context["optimization"] = rs.get("optimization")

        response = chat(question, SYSTEM_PROMPT, context)
        self._save_memory({"type": "analyze", "question": question, "response": response[:2000]})
        return response

    def auto_research_cycle(self) -> dict[str, Any]:
        """
        Full autonomous cycle:
        1. Run research pipeline
        2. Run optimization
        3. Analyze results
        4. Propose config updates if OOS validates
        """
        results: dict[str, Any] = {"steps": []}

        step = self.run_tool("run_research")
        results["steps"].append({"name": "research", **step})

        step = self.run_tool("run_optimization")
        results["steps"].append({"name": "optimization", **step})

        reports = tool_load_reports()
        analysis = self.analyze(
            "Analyze the complete research results. Which filters help? "
            "Is the optimized strategy OOS-valid? What are the top 3 actionable changes?"
        )
        results["analysis"] = analysis

        # Auto-apply session filter if OOS session data supports it
        opt = reports.get("optimization", {})
        session_data = reports.get("session_analysis", [])
        if session_data and opt.get("oos_metrics", {}).get("Profit Factor", 0) > 1:
            good_sessions = [s["session"] for s in session_data if s.get("expectancy", 0) > 0][:2]
            if good_sessions:
                update = self.run_tool("update_config", updates={
                    "crypto_baseline": {"session_filter": True, "allowed_sessions": good_sessions}
                })
                results["steps"].append({"name": "config_update", **update})

        results["paper_status"] = self.run_tool("paper_status")
        self._save_memory({"type": "auto_cycle", "summary": analysis[:500]})
        return results

    def interactive(self, message: str) -> str:
        """Handle user message with tool routing."""
        msg_lower = message.lower()
        if "run research" in msg_lower or "запусти исследование" in msg_lower:
            r = self.run_tool("run_research")
            return f"Research complete.\n{r.get('stdout', '')[-2000:]}"
        if "optimize" in msg_lower or "оптимиз" in msg_lower:
            r = self.run_tool("run_optimization")
            return f"Optimization complete.\n{r.get('stdout', '')[-2000:]}"
        if "paper" in msg_lower or "бумажн" in msg_lower:
            r = self.run_tool("run_paper_cycle")
            return f"Paper cycle.\n{r.get('stdout', '')}"
        if "status" in msg_lower or "статус" in msg_lower:
            return json.dumps(self.run_tool("paper_status"), indent=2)
        return self.analyze(message)
