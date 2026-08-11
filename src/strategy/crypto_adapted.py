"""Crypto market adaptations of Forex baseline rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.regime import classify_regime
from src.analysis.time_of_day import add_session_column, get_session
from src.strategy.forex_rules import ForexBaselineConfig, generate_signals


@dataclass
class CryptoBaselineConfig:
    funding_rate_filter: bool = True
    funding_threshold: float = 0.0003
    btc_regime_filter: bool = True
    eth_regime_filter: bool = True
    volatility_filter: bool = True
    vol_percentile_min: float = 20
    vol_percentile_max: float = 90
    regime_filter: bool = True
    adx_period: int = 14
    adx_trend_threshold: float = 25.0
    trade_trending_only: bool = True
    session_filter: bool = False
    allowed_sessions: list[str] | None = None
    slippage_bps: float = 5.0
    taker_fee_bps: float = 5.5

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "CryptoBaselineConfig":
        allowed = cfg.get("allowed_sessions")
        if allowed is None:
            allowed = cfg.get("allowed_sessions", None)
        fields = {k: v for k, v in cfg.items() if k in cls.__dataclass_fields__}
        return cls(**fields)


def realized_volatility(df: pd.DataFrame, window: int = 24) -> pd.Series:
    returns = np.log(df["close"] / df["close"].shift(1))
    return returns.rolling(window).std() * np.sqrt(24 * 365)


def _merge_daily_regime(
    out: pd.DataFrame,
    daily_df: pd.DataFrame,
    prefix: str,
    ema_span: int = 50,
) -> pd.DataFrame:
    col = f"{prefix}_bull"
    if col in out.columns:
        return out
    daily = daily_df.copy()
    daily["date"] = pd.to_datetime(daily["datetime"], utc=True).dt.normalize()
    daily[col] = daily["close"] > daily["close"].ewm(span=ema_span, adjust=False).mean()
    regime = daily[["date", col]].drop_duplicates("date")
    out = out.copy()
    if "date" not in out.columns:
        out["date"] = pd.to_datetime(out["datetime"], utc=True).dt.normalize()
    out = out.merge(regime, on="date", how="left")
    out[col] = out[col].ffill()
    return out


def apply_crypto_filters(
    signals: pd.DataFrame,
    crypto_cfg: CryptoBaselineConfig,
    btc_daily: pd.DataFrame | None = None,
    funding_series: pd.Series | None = None,
    eth_daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply crypto-specific filters on top of forex baseline signals."""
    out = signals.copy()
    out["datetime"] = pd.to_datetime(out["datetime"], utc=True)
    mask = out["signal"] != 0

    if crypto_cfg.regime_filter:
        out = classify_regime(out, crypto_cfg.adx_period, crypto_cfg.adx_trend_threshold)
        if crypto_cfg.trade_trending_only:
            mask &= out["regime_trending"]

    if crypto_cfg.volatility_filter:
        out["realized_vol"] = realized_volatility(out)
        vol = out["realized_vol"].dropna()
        if len(vol) > 30:
            lo = vol.quantile(crypto_cfg.vol_percentile_min / 100)
            hi = vol.quantile(crypto_cfg.vol_percentile_max / 100)
            mask &= (out["realized_vol"] >= lo) & (out["realized_vol"] <= hi)

    if crypto_cfg.btc_regime_filter and btc_daily is not None and len(btc_daily) > 50:
        out = _merge_daily_regime(out, btc_daily, "btc")
        mask &= ((out["signal"] == 1) & out["btc_bull"]) | ((out["signal"] == -1) & ~out["btc_bull"].fillna(True))

    if crypto_cfg.eth_regime_filter and eth_daily is not None and len(eth_daily) > 50:
        out = _merge_daily_regime(out, eth_daily, "eth")
        # Require ETH alignment for longs; shorts allowed when ETH bearish
        mask &= ((out["signal"] == 1) & out["eth_bull"]) | ((out["signal"] == -1) & ~out["eth_bull"].fillna(True))

    if crypto_cfg.funding_rate_filter and funding_series is not None and not funding_series.empty:
        fund_df = funding_series.reset_index()
        fund_df.columns = ["fund_dt", "funding_rate"]
        out = pd.merge_asof(
            out.sort_values("datetime"),
            fund_df.sort_values("fund_dt"),
            left_on="datetime",
            right_on="fund_dt",
            direction="backward",
        )
        out["funding_rate"] = out["funding_rate"].fillna(0)
        mask &= ~((out["signal"] == 1) & (out["funding_rate"] > crypto_cfg.funding_threshold))
        mask &= ~((out["signal"] == -1) & (out["funding_rate"] < -crypto_cfg.funding_threshold))

    if crypto_cfg.session_filter and crypto_cfg.allowed_sessions:
        out = add_session_column(out)
        mask &= out["session"].isin(crypto_cfg.allowed_sessions)

    out.loc[~mask, "signal"] = 0
    return out


def generate_crypto_signals(
    df: pd.DataFrame,
    forex_cfg: ForexBaselineConfig,
    crypto_cfg: CryptoBaselineConfig,
    btc_daily: pd.DataFrame | None = None,
    funding_series: pd.Series | None = None,
    eth_daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    base = generate_signals(df, forex_cfg)
    return apply_crypto_filters(base, crypto_cfg, btc_daily, funding_series, eth_daily)
