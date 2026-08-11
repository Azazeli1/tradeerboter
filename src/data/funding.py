"""Funding rate history fetcher for perpetual futures."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.fetcher import _create_exchange, _to_ms


def fetch_funding_rates(
    symbol: str,
    since: str,
    until: str,
    source: str = "okx",
) -> pd.DataFrame:
    """Fetch historical funding rates and return DataFrame indexed by datetime."""
    exchange = _create_exchange(source)
    since_ms = _to_ms(since)
    until_ms = _to_ms(until)
    rows = []
    cursor = since_ms

    while cursor < until_ms:
        batch = exchange.fetch_funding_rate_history(symbol, since=cursor, limit=100)
        if not batch:
            break
        rows.extend(batch)
        last_ts = batch[-1]["timestamp"]
        if last_ts <= cursor:
            break
        cursor = last_ts + 1
        if last_ts >= until_ms:
            break

    if not rows:
        return pd.DataFrame(columns=["datetime", "funding_rate"])

    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df[["datetime", "fundingRate"]].rename(columns={"fundingRate": "funding_rate"})
    df = df.drop_duplicates("datetime").sort_values("datetime")
    df = df[(df["datetime"] >= pd.Timestamp(since, tz="UTC")) & (df["datetime"] <= pd.Timestamp(until, tz="UTC"))]
    return df.reset_index(drop=True)


def funding_cache_path(data_dir: Path, symbol: str) -> Path:
    safe = symbol.replace("/", "_").replace(":", "_")
    return data_dir / f"{safe}_funding.parquet"


def load_or_fetch_funding(
    symbol: str,
    since: str,
    until: str,
    data_dir: Path,
    source: str = "okx",
    force_refresh: bool = False,
) -> pd.Series:
    """Return funding rate series indexed by datetime (forward-filled to signal bars)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = funding_cache_path(data_dir, symbol)
    if path.exists() and not force_refresh:
        df = pd.read_parquet(path)
    else:
        df = fetch_funding_rates(symbol, since, until, source)
        if not df.empty:
            df.to_parquet(path, index=False)

    if df.empty:
        return pd.Series(dtype=float)
    return df.set_index("datetime")["funding_rate"].sort_index()


def align_funding_to_bars(funding: pd.Series, bar_datetimes: pd.Series) -> pd.Series:
    """Forward-fill funding rates to OHLCV bar timestamps."""
    if funding.empty:
        return pd.Series(0.0, index=bar_datetimes)
    aligned = funding.reindex(
        pd.DatetimeIndex(bar_datetimes).union(funding.index).sort_values(),
        method="ffill",
    )
    return aligned.reindex(pd.DatetimeIndex(bar_datetimes)).fillna(0)
