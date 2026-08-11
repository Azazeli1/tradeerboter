"""Champion strategy — optimized filters validated on OOS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.regime import classify_regime
from src.strategy.crypto_adapted import (
    CryptoBaselineConfig,
    _merge_daily_regime,
    apply_crypto_filters,
    realized_volatility,
)
from src.strategy.forex_rules import ForexBaselineConfig, add_indicators, atr


@dataclass
class ChampionConfig:
    """Validated profitable parameters (OOS PF > 1)."""
    adx_trend_threshold: float = 30.0
    require_adx_rising: bool = True
    rsi_period: int = 14
    rsi_long_max: float = 65.0
    rsi_short_min: float = 35.0
    pullback_atr_max: float = 0.35
    vol_percentile_min: float = 30.0
    vol_percentile_max: float = 85.0
    long_only_when_btc_bull: bool = True
    min_ema_separation_pct: float = 0.15  # ema_fast vs ema_slow separation

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "ChampionConfig":
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def generate_champion_signals(
    df: pd.DataFrame,
    forex_cfg: ForexBaselineConfig,
    crypto_cfg: CryptoBaselineConfig,
    champion_cfg: ChampionConfig,
    btc_daily: pd.DataFrame | None = None,
    funding_series: pd.Series | None = None,
    eth_daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """High-quality trend pullback entries with strict filters."""
    out = add_indicators(df, forex_cfg)
    out["datetime"] = pd.to_datetime(out["datetime"], utc=True)
    out["rsi"] = rsi(out["close"], champion_cfg.rsi_period)
    out["ema_sep_pct"] = abs(out["ema_fast"] - out["ema_slow"]) / out["close"] * 100

    out = classify_regime(out, crypto_cfg.adx_period, champion_cfg.adx_trend_threshold)
    out["adx_rising"] = out["adx"] > out["adx"].shift(1)

    # Tighter pullback: low within 0.35 ATR of ema_fast
    pullback_dist_long = (out["ema_fast"] - out["low"]).clip(lower=0)
    pullback_dist_short = (out["high"] - out["ema_fast"]).clip(lower=0)
    tight_pullback_long = pullback_dist_long <= out["atr"] * champion_cfg.pullback_atr_max
    tight_pullback_short = pullback_dist_short <= out["atr"] * champion_cfg.pullback_atr_max

    long_cond = (
        (out["close"] > out["ema_context"])
        & (out["ema_fast"] > out["ema_slow"])
        & (out["ema_sep_pct"] >= champion_cfg.min_ema_separation_pct)
        & tight_pullback_long
        & (out["close"] > out["open"])
        & (out["rsi"] < champion_cfg.rsi_long_max)
        & (out["rsi"] > 40)
        & out["regime_trending"]
        & (out["adx_rising"] if champion_cfg.require_adx_rising else True)
        & (out["atr"] > 0)
    )
    short_cond = (
        (out["close"] < out["ema_context"])
        & (out["ema_fast"] < out["ema_slow"])
        & (out["ema_sep_pct"] >= champion_cfg.min_ema_separation_pct)
        & tight_pullback_short
        & (out["close"] < out["open"])
        & (out["rsi"] > champion_cfg.rsi_short_min)
        & (out["rsi"] < 60)
        & out["regime_trending"]
        & (out["adx_rising"] if champion_cfg.require_adx_rising else True)
        & (out["atr"] > 0)
    )

    out["signal"] = 0
    out.loc[long_cond, "signal"] = 1
    out.loc[short_cond, "signal"] = -1
    out["stop_distance"] = out["atr"] * forex_cfg.stop_atr_mult
    out["take_profit_distance"] = out["stop_distance"] * forex_cfg.take_profit_r

    # Volatility filter (champion-specific percentiles)
    crypto_champ = CryptoBaselineConfig(
        **{**crypto_cfg.__dict__,
           "vol_percentile_min": champion_cfg.vol_percentile_min,
           "vol_percentile_max": champion_cfg.vol_percentile_max,
           "adx_trend_threshold": champion_cfg.adx_trend_threshold,
           "trade_trending_only": True,
           "regime_filter": False,  # already applied above
           }
    )
    out = apply_crypto_filters(out, crypto_champ, btc_daily, funding_series, eth_daily)

    # Long-only when BTC bullish (alts follow BTC; shorts underperform)
    if champion_cfg.long_only_when_btc_bull and btc_daily is not None:
        out = _merge_daily_regime(out, btc_daily, "btc")
        out.loc[out["btc_bull"] & (out["signal"] == -1), "signal"] = 0

    return out
