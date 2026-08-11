"""Forex Machine Rules — systematic trend-pullback baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ForexBaselineConfig:
    trend_ema_fast: int = 20
    trend_ema_slow: int = 50
    trend_ema_context: int = 200
    atr_period: int = 14
    stop_atr_mult: float = 1.5
    take_profit_r: float = 2.0
    risk_per_trade_pct: float = 1.0
    min_rr: float = 1.5
    session_filter: bool = False

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "ForexBaselineConfig":
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def add_indicators(df: pd.DataFrame, cfg: ForexBaselineConfig) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = ema(out["close"], cfg.trend_ema_fast)
    out["ema_slow"] = ema(out["close"], cfg.trend_ema_slow)
    out["ema_context"] = ema(out["close"], cfg.trend_ema_context)
    out["atr"] = atr(out, cfg.atr_period)
    out["bullish_candle"] = out["close"] > out["open"]
    out["bearish_candle"] = out["close"] < out["open"]
    return out


def generate_signals(df: pd.DataFrame, cfg: ForexBaselineConfig) -> pd.DataFrame:
    """
    Forex baseline: trend-aligned pullback to fast EMA with candle confirmation.

  Long: close > ema_context & ema_fast > ema_slow & low touches ema_fast & bullish candle
  Short: close < ema_context & ema_fast < ema_slow & high touches ema_fast & bearish candle
    """
    out = add_indicators(df, cfg)
    out["signal"] = 0

    long_cond = (
        (out["close"] > out["ema_context"])
        & (out["ema_fast"] > out["ema_slow"])
        & (out["low"] <= out["ema_fast"])
        & (out["bullish_candle"])
        & (out["atr"] > 0)
    )
    short_cond = (
        (out["close"] < out["ema_context"])
        & (out["ema_fast"] < out["ema_slow"])
        & (out["high"] >= out["ema_fast"])
        & (out["bearish_candle"])
        & (out["atr"] > 0)
    )
    out.loc[long_cond, "signal"] = 1
    out.loc[short_cond, "signal"] = -1

    out["stop_distance"] = out["atr"] * cfg.stop_atr_mult
    out["take_profit_distance"] = out["stop_distance"] * cfg.take_profit_r
    return out
