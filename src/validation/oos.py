"""Out-of-sample validation."""

from __future__ import annotations

from typing import Callable

import pandas as pd

from src.analysis.metrics import compute_portfolio_metrics, compute_symbol_metrics, trades_to_df


def run_oos_validation(
    symbols: list[str],
    is_trades: dict[str, list],
    oos_trades: dict[str, list],
    initial_capital: float,
) -> dict:
    is_all = [t for trades in is_trades.values() for t in trades]
    oos_all = [t for trades in oos_trades.values() for t in trades]

    is_portfolio = compute_portfolio_metrics(is_all, initial_capital)
    oos_portfolio = compute_portfolio_metrics(oos_all, initial_capital)

    is_per_symbol = [compute_symbol_metrics(is_trades.get(s, []), s) for s in symbols]
    oos_per_symbol = [compute_symbol_metrics(oos_trades.get(s, []), s) for s in symbols]

    degradation = {}
    for key in ["Profit Factor", "Win Rate %", "Expectancy USD", "Average R"]:
        is_val = is_portfolio.get(key, 0)
        oos_val = oos_portfolio.get(key, 0)
        if isinstance(is_val, (int, float)) and is_val != 0:
            degradation[key] = round((oos_val - is_val) / abs(is_val) * 100, 2)
        else:
            degradation[key] = None

    return {
        "in_sample": is_portfolio,
        "out_of_sample": oos_portfolio,
        "degradation_pct": degradation,
        "is_per_symbol": is_per_symbol,
        "oos_per_symbol": oos_per_symbol,
    }
