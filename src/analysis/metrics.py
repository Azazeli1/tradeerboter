"""Performance metrics per symbol and portfolio."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from src.backtest.engine import Trade


def trades_to_df(trades: list[Trade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame([asdict(t) for t in trades])


def compute_symbol_metrics(trades: list[Trade], symbol: str) -> dict:
    df = trades_to_df(trades)
    if df.empty:
        return {
            "Symbol": symbol,
            "Trades": 0,
            "Wins": 0,
            "Losses": 0,
            "WR": 0.0,
            "Profit Factor": 0.0,
            "Expectancy": 0.0,
            "Average R": 0.0,
            "Max DD": 0.0,
            "Average Slippage": 0.0,
            "Average Trade Duration": 0.0,
            "Net PnL": 0.0,
        }

    wins = df[df["pnl_usd"] > 0]
    losses = df[df["pnl_usd"] <= 0]
    gross_profit = wins["pnl_usd"].sum()
    gross_loss = abs(losses["pnl_usd"].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0)

    equity = df["pnl_usd"].cumsum()
    peak = equity.cummax()
    dd = (equity - peak)
    max_dd = abs(dd.min()) if len(dd) else 0

    return {
        "Symbol": symbol,
        "Trades": len(df),
        "Wins": len(wins),
        "Losses": len(losses),
        "WR": round(len(wins) / len(df) * 100, 2),
        "Profit Factor": round(pf, 3) if pf != float("inf") else "inf",
        "Expectancy": round(df["pnl_usd"].mean(), 2),
        "Average R": round(df["r_multiple"].mean(), 3),
        "Max DD": round(max_dd, 2),
        "Average Slippage": round(df["slippage_bps"].mean(), 2),
        "Average Trade Duration": round(df["duration_hours"].mean(), 2),
        "Net PnL": round(df["pnl_usd"].sum(), 2),
    }


def compute_portfolio_metrics(all_trades: list[Trade], initial_capital: float = 10_000) -> dict:
    df = trades_to_df(all_trades)
    if df.empty:
        return {"message": "No trades"}

    df = df.sort_values("exit_time")
    wins = df[df["pnl_usd"] > 0]
    losses = df[df["pnl_usd"] <= 0]
    gross_profit = wins["pnl_usd"].sum()
    gross_loss = abs(losses["pnl_usd"].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    equity = initial_capital + df["pnl_usd"].cumsum()
    peak = equity.cummax()
    max_dd_pct = ((equity - peak) / peak).min() * 100

    return {
        "Total Trades": len(df),
        "Wins": len(wins),
        "Losses": len(losses),
        "Win Rate %": round(len(wins) / len(df) * 100, 2),
        "Profit Factor": round(pf, 3) if pf != float("inf") else "inf",
        "Expectancy USD": round(df["pnl_usd"].mean(), 2),
        "Average R": round(df["r_multiple"].mean(), 3),
        "Max Drawdown USD": round(abs((equity - peak).min()), 2),
        "Max Drawdown %": round(max_dd_pct, 2),
        "Average Slippage bps": round(df["slippage_bps"].mean(), 2),
        "Avg Trade Duration hrs": round(df["duration_hours"].mean(), 2),
        "Net PnL USD": round(df["pnl_usd"].sum(), 2),
        "Return %": round((equity.iloc[-1] - initial_capital) / initial_capital * 100, 2),
        "Symbols Traded": df["symbol"].nunique(),
    }


def metrics_table(per_symbol: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(per_symbol)
