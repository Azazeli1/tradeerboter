#!/usr/bin/env python3
"""AI Research Agent CLI."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.core import ResearchAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="TradeerBoter AI Research Agent")
    parser.add_argument("command", nargs="?", default="analyze",
                        choices=["analyze", "auto", "research", "optimize", "paper", "chat"],
                        help="Agent command")
    parser.add_argument("-m", "--message", default="", help="Message for chat/analyze")
    args = parser.parse_args()

    agent = ResearchAgent()

    if args.command == "auto":
        result = agent.auto_research_cycle()
        print("=== AUTO RESEARCH CYCLE ===")
        print(result.get("analysis", ""))
        print("\n=== STEPS ===")
        for step in result.get("steps", []):
            print(f"- {step.get('name')}: success={step.get('success')}")
    elif args.command == "research":
        r = agent.run_tool("run_research")
        print(r.get("stdout", r))
    elif args.command == "optimize":
        r = agent.run_tool("run_optimization")
        print(r.get("stdout", r))
    elif args.command == "paper":
        r = agent.run_tool("run_paper_cycle")
        print(r.get("stdout", r))
    elif args.command == "chat":
        msg = args.message or input("You: ")
        print(agent.interactive(msg))
    else:
        question = args.message or "Provide full research brief with per-symbol insights and next steps."
        print(agent.analyze(question))


if __name__ == "__main__":
    main()
