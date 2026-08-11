"""Exchange data fetcher with Bybit target and fallback providers."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import ccxt
import pandas as pd
from tqdm import tqdm


TIMEFRAME_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}


def _create_exchange(source: str) -> ccxt.Exchange:
    if source == "bybit":
        return ccxt.bybit({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    if source == "okx":
        return ccxt.okx({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    raise ValueError(f"Unsupported exchange source: {source}")


def _to_ms(dt: str | datetime) -> int:
    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def fetch_ohlcv(
    symbol: str,
    timeframe: str,
    since: str | datetime,
    until: str | datetime | None = None,
    source: str = "okx",
    limit: int = 300,
) -> pd.DataFrame:
    """Fetch OHLCV candles and return normalized DataFrame."""
    exchange = _create_exchange(source)
    since_ms = _to_ms(since)
    until_ms = _to_ms(until) if until else int(datetime.now(timezone.utc).timestamp() * 1000)
    tf_ms = TIMEFRAME_MS[timeframe]

    rows: list[list] = []
    cursor = since_ms
    while cursor < until_ms:
        batch = exchange.fetch_ohlcv(symbol, timeframe, since=cursor, limit=limit)
        if not batch:
            break
        rows.extend(batch)
        last_ts = batch[-1][0]
        next_cursor = last_ts + tf_ms
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if last_ts >= until_ms:
            break

    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df[(df["timestamp"] >= since_ms) & (df["timestamp"] <= until_ms)]
    return df.reset_index(drop=True)


def cache_path(data_dir: Path, symbol: str, timeframe: str) -> Path:
    safe = symbol.replace("/", "_").replace(":", "_")
    return data_dir / f"{safe}_{timeframe}.parquet"


def load_or_fetch(
    symbol: str,
    timeframe: str,
    since: str,
    until: str,
    data_dir: Path,
    source: str = "okx",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load from parquet cache or fetch from exchange."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(data_dir, symbol, timeframe)
    if path.exists() and not force_refresh:
        df = pd.read_parquet(path)
        since_ms = _to_ms(since)
        until_ms = _to_ms(until)
        return df[(df["timestamp"] >= since_ms) & (df["timestamp"] <= until_ms)].reset_index(drop=True)

    df = fetch_ohlcv(symbol, timeframe, since, until, source=source)
    if not df.empty:
        df.to_parquet(path, index=False)
    return df


def fetch_universe_tickers(source: str = "okx") -> list[dict]:
    """Return ticker snapshots for all USDT perpetual swaps."""
    exchange = _create_exchange(source)
    markets = exchange.load_markets()
    tickers = exchange.fetch_tickers()
    result = []
    for symbol, market in markets.items():
        if not market.get("swap"):
            continue
        if market.get("quote") != "USDT":
            continue
        if not market.get("active", True):
            continue
        ticker = tickers.get(symbol, {})
        last = float(ticker.get("last") or 0)
        bid = float(ticker.get("bid") or 0)
        ask = float(ticker.get("ask") or 0)
        quote_vol = float(ticker.get("quoteVolume") or 0)
        if quote_vol <= 0:
            info = ticker.get("info") or {}
            vol_ccy = float(info.get("volCcy24h") or 0)
            contract_size = float(market.get("contractSize") or 1)
            base_vol = float(ticker.get("baseVolume") or 0)
            if vol_ccy > 0 and last > 0:
                # OKX: volCcy24h is base currency volume for most alts, BTC uses BTC units
                quote_vol = vol_ccy * last if market.get("base") != "BTC" else vol_ccy * last
            elif base_vol > 0 and last > 0:
                quote_vol = base_vol * contract_size * last
        result.append(
            {
                "symbol": symbol,
                "base": market.get("base"),
                "quote_volume_24h": quote_vol,
                "volume_24h": float(ticker.get("baseVolume") or 0),
                "last": last,
                "bid": bid,
                "ask": ask,
                "percentage": float(ticker.get("percentage") or 0),
            }
        )
    return result


def batch_fetch_symbols(
    symbols: list[str],
    timeframe: str,
    since: str,
    until: str,
    data_dir: Path,
    source: str = "okx",
) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV for multiple symbols with progress bar."""
    data: dict[str, pd.DataFrame] = {}
    for symbol in tqdm(symbols, desc=f"Fetching {timeframe}"):
        try:
            df = load_or_fetch(symbol, timeframe, since, until, data_dir, source)
            if len(df) >= 50:
                data[symbol] = df
        except Exception as exc:
            tqdm.write(f"Skip {symbol}: {exc}")
        time.sleep(0.2)
    return data
