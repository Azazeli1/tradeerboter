"""Objective universe selection — no backtest PnL filtering."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.data.fetcher import batch_fetch_symbols, fetch_universe_tickers


@dataclass
class UniverseConfig:
    selection_date: str
    min_quote_volume_24h_usd: float
    min_history_days: int
    max_spread_pct: float
    exclude_symbols: list[str]
    max_universe_size: int
    liquidity_weight: float
    volume_weight: float
    spread_weight: float

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "UniverseConfig":
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def _spread_pct(ticker: dict) -> float:
    bid, ask = ticker.get("bid", 0), ticker.get("ask", 0)
    if bid <= 0 or ask <= 0:
        return 999.0
    mid = (bid + ask) / 2
    return (ask - bid) / mid * 100


def select_universe(
    config: UniverseConfig,
    data_dir,
    source: str = "okx",
    history_check_start: str = "2024-01-01",
) -> tuple[list[str], pd.DataFrame]:
    """
    Select trading universe based on objective market microstructure criteria.

    IMPORTANT: Selection uses liquidity/volume/spread/history ONLY.
    Strategy backtest results are NOT used here.
    """
    tickers = fetch_universe_tickers(source)
    rows = []
    for t in tickers:
        symbol = t["symbol"]
        if symbol in config.exclude_symbols:
            continue
        spread = _spread_pct(t)
        if t["quote_volume_24h"] < config.min_quote_volume_24h_usd:
            continue
        if spread > config.max_spread_pct:
            continue
        rows.append(
            {
                "symbol": symbol,
                "base": t["base"],
                "quote_volume_24h": t["quote_volume_24h"],
                "spread_pct": spread,
                "last": t["last"],
                "pct_change_24h": t["percentage"],
            }
        )

    if not rows:
        raise RuntimeError("No symbols passed initial liquidity/spread filters")

    df = pd.DataFrame(rows)

    # History availability check
    since = history_check_start
    until = config.selection_date
    sample = df.nlargest(min(40, len(df)), "quote_volume_24h")["symbol"].tolist()
    history = batch_fetch_symbols(sample, "1d", since, until, data_dir, source)

    valid = []
    min_bars = config.min_history_days * 0.8  # allow ~20% missing
    for symbol in df["symbol"]:
        if symbol not in history:
            continue
        if len(history[symbol]) >= min_bars:
            valid.append(symbol)
    df = df[df["symbol"].isin(valid)].copy()

    if df.empty:
        raise RuntimeError("No symbols with sufficient history")

    # Composite liquidity score (NOT profitability)
    df["vol_rank"] = df["quote_volume_24h"].rank(pct=True)
    df["spread_rank"] = 1 - df["spread_pct"].rank(pct=True)  # lower spread = better
    df["liquidity_score"] = (
        config.volume_weight * df["vol_rank"]
        + config.spread_weight * df["spread_rank"]
        + config.liquidity_weight * (df["vol_rank"] * df["spread_rank"])
    )

    df = df.sort_values("liquidity_score", ascending=False)
    selected = df.head(config.max_universe_size).copy()
    selected["selection_date"] = config.selection_date
    selected["selection_method"] = "objective_liquidity_volume_spread_history"
    return selected["symbol"].tolist(), selected.reset_index(drop=True)
