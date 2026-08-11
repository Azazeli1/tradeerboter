"""Crypto market adaptations of Forex baseline rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.strategy.forex_rules import ForexBaselineConfig, add_indicators, generate_signals


@dataclass
class CryptoBaselineConfig:
    funding_rate_filter: bool = True
    funding_threshold: float = 0.0003
    btc_regime_filter: bool = True
    volatility_filter: bool = True
    vol_percentile_min: float = 20
    vol_percentile_max: float = 90
    slippage_bps: float = 5.0
    taker_fee_bps: float = 5.5

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "CryptoBaselineConfig":
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def realized_volatility(df: pd.DataFrame, window: int = 24) -> pd.Series:
    returns = np.log(df["close"] / df["close"].shift(1))
    return returns.rolling(window).std() * np.sqrt(24 * 365)


def apply_crypto_filters(
    signals: pd.DataFrame,
    crypto_cfg: CryptoBaselineConfig,
    btc_daily: pd.DataFrame | None = None,
    funding_series: pd.Series | None = None,
) -> pd.DataFrame:
    """Apply crypto-specific filters on top of forex baseline signals."""
    out = signals.copy()
    mask = out["signal"] != 0

    if crypto_cfg.volatility_filter:
        out["realized_vol"] = realized_volatility(out)
        vol = out["realized_vol"].dropna()
        if len(vol) > 30:
            lo = vol.quantile(crypto_cfg.vol_percentile_min / 100)
            hi = vol.quantile(crypto_cfg.vol_percentile_max / 100)
            mask &= (out["realized_vol"] >= lo) & (out["realized_vol"] <= hi)

    if crypto_cfg.btc_regime_filter and btc_daily is not None and len(btc_daily) > 50:
        btc = btc_daily.copy()
        btc["btc_ema50"] = btc["close"].ewm(span=50, adjust=False).mean()
        btc["btc_bull"] = btc["close"] > btc["btc_ema50"]
        btc_regime = btc[["datetime", "btc_bull"]].rename(columns={"datetime": "dt"})
        out = out.merge(btc_regime, left_on="datetime", right_on="dt", how="left")
        out["btc_bull"] = out["btc_bull"].ffill()
        # Long only in BTC bull regime, short only in BTC bear
        mask &= ((out["signal"] == 1) & out["btc_bull"]) | ((out["signal"] == -1) & ~out["btc_bull"].fillna(True))
        out = out.drop(columns=["dt"], errors="ignore")

    if crypto_cfg.funding_rate_filter and funding_series is not None:
        out = out.merge(
            funding_series.rename("funding_rate"),
            left_on="datetime",
            right_index=True,
            how="left",
        )
        out["funding_rate"] = out["funding_rate"].fillna(0)
        mask &= ~((out["signal"] == 1) & (out["funding_rate"] > crypto_cfg.funding_threshold))
        mask &= ~((out["signal"] == -1) & (out["funding_rate"] < -crypto_cfg.funding_threshold))

    out.loc[~mask, "signal"] = 0
    return out


def generate_crypto_signals(
    df: pd.DataFrame,
    forex_cfg: ForexBaselineConfig,
    crypto_cfg: CryptoBaselineConfig,
    btc_daily: pd.DataFrame | None = None,
    funding_series: pd.Series | None = None,
) -> pd.DataFrame:
    base = generate_signals(df, forex_cfg)
    return apply_crypto_filters(base, crypto_cfg, btc_daily, funding_series)
