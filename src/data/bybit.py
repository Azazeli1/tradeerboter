"""Bybit data access with automatic fallback when geo-blocked."""

from __future__ import annotations

import logging

import ccxt

logger = logging.getLogger(__name__)


def resolve_data_source(preferred: str = "bybit", fallback: str = "okx") -> str:
    """Test Bybit connectivity; return fallback if blocked."""
    if preferred != "bybit":
        return preferred
    try:
        ex = ccxt.bybit({"enableRateLimit": True, "options": {"defaultType": "swap"}})
        ex.fetch_ticker("BTC/USDT:USDT")
        logger.info("Bybit API accessible — using bybit data source")
        return "bybit"
    except Exception as exc:
        logger.warning("Bybit unavailable (%s) — falling back to %s", exc, fallback)
        return fallback


def bybit_symbol(symbol: str) -> str:
    """Normalize CCXT symbol for Bybit perpetual."""
    if ":USDT" in symbol:
        return symbol
    return f"{symbol}:USDT" if "/" in symbol else symbol
