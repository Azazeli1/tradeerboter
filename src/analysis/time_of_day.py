"""Time-of-day / session analysis for crypto (UTC-based)."""

from __future__ import annotations

import pandas as pd


# Crypto-relevant sessions (UTC) — adapted from forex sessions
SESSIONS = {
    "asia": (0, 8),       # Tokyo/HK/SG
    "europe": (7, 16),    # London overlap
    "us": (13, 22),       # NY
    "off_hours": None,    # computed as remainder
}


def get_session(hour: int) -> str:
    if 0 <= hour < 8:
        return "asia"
    if 7 <= hour < 16:
        return "europe" if hour < 13 else "europe_us_overlap"
    if 13 <= hour < 22:
        return "us"
    return "off_hours"


def add_session_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour_utc"] = pd.to_datetime(out["datetime"], utc=True).dt.hour
    out["session"] = out["hour_utc"].apply(get_session)
    return out


def session_performance(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze trade PnL by UTC session at entry."""
    if trades_df.empty:
        return pd.DataFrame()

    df = trades_df.copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    df["hour_utc"] = df["entry_time"].dt.hour
    df["session"] = df["hour_utc"].apply(get_session)

    summary = df.groupby("session").agg(
        trades=("pnl_usd", "count"),
        wins=("pnl_usd", lambda x: (x > 0).sum()),
        net_pnl=("pnl_usd", "sum"),
        avg_r=("r_multiple", "mean"),
        expectancy=("pnl_usd", "mean"),
        avg_duration_h=("duration_hours", "mean"),
    ).reset_index()
    summary["win_rate"] = (summary["wins"] / summary["trades"] * 100).round(2)
    return summary.sort_values("net_pnl", ascending=False)


def recommended_session_filter(session_stats: pd.DataFrame, min_trades: int = 10) -> list[str]:
    """Return sessions with positive expectancy (for filter research, validate OOS)."""
    if session_stats.empty:
        return []
    valid = session_stats[session_stats["trades"] >= min_trades]
    return valid[valid["expectancy"] > 0]["session"].tolist()
