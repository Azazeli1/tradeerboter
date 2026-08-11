"""Monte Carlo robustness simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.engine import Trade
from src.analysis.metrics import trades_to_df


def monte_carlo_trade_shuffle(
    trades: list[Trade],
    initial_capital: float,
    n_simulations: int = 1000,
    confidence: float = 0.95,
) -> dict:
    """Shuffle trade order to estimate distribution of outcomes."""
    df = trades_to_df(trades)
    if df.empty or len(df) < 5:
        return {"error": "Insufficient trades for Monte Carlo"}

    pnls = df["pnl_usd"].values
    final_equities = []
    max_dds = []

    for _ in range(n_simulations):
        shuffled = np.random.permutation(pnls)
        equity_curve = initial_capital + np.cumsum(shuffled)
        final_equities.append(equity_curve[-1])
        peak = np.maximum.accumulate(equity_curve)
        dd = (equity_curve - peak) / peak
        max_dds.append(dd.min() * 100)

    # Note: trade-order shuffle preserves total PnL; path risk is in max DD distribution
    alpha = (1 - confidence) / 2
    return {
        "simulations": n_simulations,
        "confidence": confidence,
        "note": "Final equity is invariant to trade order; MC measures path/drawdown risk",
        "total_pnl": round(float(pnls.sum()), 2),
        "final_equity": round(initial_capital + float(pnls.sum()), 2),
        "max_dd_mean_pct": round(np.mean(max_dds), 2),
        "max_dd_median_pct": round(np.median(max_dds), 2),
        "max_dd_ci_low_pct": round(np.percentile(max_dds, alpha * 100), 2),
        "max_dd_ci_high_pct": round(np.percentile(max_dds, (1 - alpha) * 100), 2),
        "max_dd_worst_pct": round(np.min(max_dds), 2),
        "prob_dd_over_20pct": round(np.mean(np.array(max_dds) < -20) * 100, 2),
        "prob_dd_over_50pct": round(np.mean(np.array(max_dds) < -50) * 100, 2),
    }
