"""Walk-forward analysis."""

from __future__ import annotations

from datetime import datetime
from dateutil.relativedelta import relativedelta

import pandas as pd

from src.analysis.metrics import compute_portfolio_metrics


def generate_walk_forward_windows(
    start: str,
    end: str,
    train_months: int,
    test_months: int,
    step_months: int,
) -> list[dict]:
    windows = []
    cursor = datetime.fromisoformat(start)
    end_dt = datetime.fromisoformat(end)

    while True:
        train_start = cursor
        train_end = train_start + relativedelta(months=train_months)
        test_start = train_end
        test_end = test_start + relativedelta(months=test_months)
        if test_end > end_dt:
            break
        windows.append(
            {
                "train_start": train_start.strftime("%Y-%m-%d"),
                "train_end": train_end.strftime("%Y-%m-%d"),
                "test_start": test_start.strftime("%Y-%m-%d"),
                "test_end": test_end.strftime("%Y-%m-%d"),
            }
        )
        cursor += relativedelta(months=step_months)

    return windows


def summarize_walk_forward(window_results: list[dict]) -> pd.DataFrame:
    rows = []
    for i, w in enumerate(window_results):
        oos = w.get("oos_metrics", {})
        rows.append(
            {
                "window": i + 1,
                "test_start": w["test_start"],
                "test_end": w["test_end"],
                "trades": oos.get("Total Trades", 0),
                "win_rate": oos.get("Win Rate %", 0),
                "profit_factor": oos.get("Profit Factor", 0),
                "net_pnl": oos.get("Net PnL USD", 0),
                "max_dd_pct": oos.get("Max Drawdown %", 0),
            }
        )
    return pd.DataFrame(rows)
