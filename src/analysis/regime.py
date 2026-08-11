"""Market regime classification: trending vs ranging."""

from __future__ import annotations

import numpy as np
import pandas as pd


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    tr = pd.concat(
        [(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    return dx.rolling(period).mean()


def classify_regime(df: pd.DataFrame, adx_period: int = 14, adx_trend_threshold: float = 25.0) -> pd.DataFrame:
    """
    Classify each bar as trending or ranging.

    trending: ADX > threshold
    ranging: ADX <= threshold
    """
    out = df.copy()
    out["adx"] = adx(out, adx_period)
    out["regime"] = np.where(out["adx"] > adx_trend_threshold, "trending", "ranging")
    out["regime_trending"] = out["regime"] == "trending"
    return out


def regime_performance(trades_df: pd.DataFrame, signals_df: pd.DataFrame) -> pd.DataFrame:
    """Break down trade performance by market regime at entry."""
    if trades_df.empty:
        return pd.DataFrame()

    merged = trades_df.copy()
    merged["entry_time"] = pd.to_datetime(merged["entry_time"], utc=True)
    regimes = signals_df[["datetime", "regime", "adx"]].copy()
    regimes["datetime"] = pd.to_datetime(regimes["datetime"], utc=True)
    merged = pd.merge_asof(
        merged.sort_values("entry_time"),
        regimes.sort_values("datetime"),
        left_on="entry_time",
        right_on="datetime",
        direction="backward",
    )
    summary = merged.groupby("regime").agg(
        trades=("pnl_usd", "count"),
        wins=("pnl_usd", lambda x: (x > 0).sum()),
        net_pnl=("pnl_usd", "sum"),
        avg_r=("r_multiple", "mean"),
        expectancy=("pnl_usd", "mean"),
    ).reset_index()
    summary["win_rate"] = (summary["wins"] / summary["trades"] * 100).round(2)
    return summary
