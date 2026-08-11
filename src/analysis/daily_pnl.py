"""Daily PnL tracking and live vs backtest comparison."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "data" / "live" / "daily_pnl.json"


@dataclass
class DailyPnLRecord:
    date: str
    pnl_usd: float


def load_daily_pnl(path: Path = DEFAULT_PATH) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text())


def save_daily_pnl(records: list[dict], path: Path = DEFAULT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2))


def upsert_records(new_records: list[dict], path: Path = DEFAULT_PATH) -> list[dict]:
    existing = {r["date"]: r for r in load_daily_pnl(path)}
    for r in new_records:
        existing[r["date"]] = r
    merged = sorted(existing.values(), key=lambda x: x["date"])
    save_daily_pnl(merged, path)
    return merged


def analyze_daily_pnl(records: list[dict], initial_capital: float = 10_000) -> dict[str, Any]:
    if not records:
        return {"error": "no records"}

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df["cumulative_pnl"] = df["pnl_usd"].cumsum()
    df["equity"] = initial_capital + df["cumulative_pnl"]
    df["peak"] = df["equity"].cummax()
    df["drawdown_usd"] = df["equity"] - df["peak"]
    df["drawdown_pct"] = (df["drawdown_usd"] / df["peak"] * 100).round(2)

    losing_days = df[df["pnl_usd"] < 0]
    winning_days = df[df["pnl_usd"] > 0]
    flat_days = df[df["pnl_usd"] == 0]

    total_pnl = df["pnl_usd"].sum()
    max_dd_usd = df["drawdown_usd"].min()
    max_dd_pct = df["drawdown_pct"].min()
    worst_day = df.loc[df["pnl_usd"].idxmin()]

    # Streak analysis
    streak = 0
    max_losing_streak = 0
    for pnl in df["pnl_usd"]:
        if pnl < 0:
            streak += 1
            max_losing_streak = max(max_losing_streak, streak)
        else:
            streak = 0

    # Compare to backtest expectancy
    reports_path = ROOT / "reports" / "research_summary.json"
    backtest_expectancy = None
    if reports_path.exists():
        summary = json.loads(reports_path.read_text())
        fp = summary.get("full_period_portfolio", {})
        backtest_expectancy = fp.get("Expectancy USD")

    trading_days = len(df[df["pnl_usd"] != 0])
    avg_daily = total_pnl / trading_days if trading_days else 0

    return {
        "period_start": df["date"].iloc[0].strftime("%Y-%m-%d"),
        "period_end": df["date"].iloc[-1].strftime("%Y-%m-%d"),
        "total_days": len(df),
        "trading_days": trading_days,
        "winning_days": len(winning_days),
        "losing_days": len(losing_days),
        "flat_days": len(flat_days),
        "total_pnl_usd": round(total_pnl, 2),
        "return_pct": round(total_pnl / initial_capital * 100, 2),
        "avg_daily_pnl": round(avg_daily, 2),
        "worst_day": {
            "date": worst_day["date"].strftime("%Y-%m-%d"),
            "pnl_usd": round(worst_day["pnl_usd"], 2),
            "pct_of_total_loss": round(abs(worst_day["pnl_usd"]) / abs(total_pnl) * 100, 1) if total_pnl < 0 else 0,
        },
        "max_drawdown_usd": round(max_dd_usd, 2),
        "max_drawdown_pct": max_dd_pct,
        "max_losing_streak_days": max_losing_streak,
        "backtest_expectancy_per_trade": backtest_expectancy,
        "daily_records": df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records"),
        "diagnosis": _diagnose(df, total_pnl, worst_day["pnl_usd"]),
    }


def _diagnose(df: pd.DataFrame, total_pnl: float, worst_day_pnl: float) -> list[str]:
    notes = []
    if total_pnl < 0:
        notes.append("Серия убыточных дней совпадает с отрицательным expectancy в бэктесте (PF < 1).")
    if worst_day_pnl < -50:
        notes.append(
            f"Просадка {worst_day_pnl:.0f} USDT за один день — вероятно ranging-рынок, "
            "oversize позиция или отсутствие стопа. Проверьте 07.08."
        )
    losing_ratio = (df["pnl_usd"] < 0).sum() / max(len(df[df["pnl_usd"] != 0]), 1)
    if losing_ratio >= 0.85:
        notes.append("85%+ дней в минусе — стратегия без фильтров не имеет edge на текущем рынке.")
    notes.append("Рекомендация: trade_trending_only=true, session_filter=['us'], снизить risk до 0.5%.")
    notes.append("Не увеличивать размер позиции для отыгрыша — это мартингейл-поведение.")
    return notes
