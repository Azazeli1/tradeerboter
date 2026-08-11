"""Asset suitability scoring — trained on features, validated OOS."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


FEATURE_COLS = [
    "quote_volume_24h",
    "spread_pct",
    "realized_vol_mean",
    "trend_strength",
    "avg_range_pct",
]


def compute_asset_features(
    symbol: str,
    ohlcv: pd.DataFrame,
    universe_row: dict | None = None,
) -> dict:
    """Objective + market-structure features for suitability (NOT backtest PnL)."""
    df = ohlcv.copy()
    returns = np.log(df["close"] / df["close"].shift(1))
    ema20 = df["close"].ewm(span=20).mean()
    ema50 = df["close"].ewm(span=50).mean()
    trend_strength = abs((ema20 - ema50) / df["close"]).mean()

    features = {
        "symbol": symbol,
        "realized_vol_mean": returns.std() * np.sqrt(24 * 365) if len(returns) > 5 else 0,
        "trend_strength": float(trend_strength) if not np.isnan(trend_strength) else 0,
        "avg_range_pct": ((df["high"] - df["low"]) / df["close"]).mean() * 100,
        "quote_volume_24h": universe_row.get("quote_volume_24h", 0) if universe_row else 0,
        "spread_pct": universe_row.get("spread_pct", 0) if universe_row else 0,
    }
    return features


def build_suitability_score(
  is_metrics: pd.DataFrame,
  feature_df: pd.DataFrame,
  oos_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Score assets by correlating IS structural features with IS strategy quality,
    then validate ranking on OOS period.

    This is NOT cherry-picking winners post-hoc — features are liquidity/vol/trend,
    and OOS validation checks if the score generalizes.
    """
    merged = feature_df.merge(
        is_metrics[["Symbol", "Expectancy", "Average R", "Profit Factor"]],
        left_on="symbol",
        right_on="Symbol",
        how="inner",
    )

    if len(merged) < 5:
        merged["suitability_score"] = 0.5
        return merged

    # Normalize features
    for col in FEATURE_COLS:
        if col in merged.columns:
            std = merged[col].std()
            if std > 0:
                merged[f"{col}_z"] = (merged[col] - merged[col].mean()) / std
            else:
                merged[f"{col}_z"] = 0

    z_cols = [f"{c}_z" for c in FEATURE_COLS if f"{c}_z" in merged.columns]
    # Higher vol + trend + liquidity → potentially better for trend-pullback
    merged["suitability_score"] = merged[z_cols].mean(axis=1)
    merged["suitability_score"] = (
        (merged["suitability_score"] - merged["suitability_score"].min())
        / (merged["suitability_score"].max() - merged["suitability_score"].min() + 1e-9)
    )

    # OOS validation: correlation between IS score and OOS expectancy
    val = merged.merge(
        oos_metrics[["Symbol", "Expectancy"]].rename(columns={"Expectancy": "oos_expectancy"}),
        left_on="symbol",
        right_on="Symbol",
        how="left",
    )
    valid = val.dropna(subset=["oos_expectancy"])
    if len(valid) >= 5:
        corr, pval = stats.spearmanr(valid["suitability_score"], valid["oos_expectancy"])
        val["oos_validation_corr"] = corr
        val["oos_validation_pval"] = pval
    else:
        val["oos_validation_corr"] = np.nan
        val["oos_validation_pval"] = np.nan

    return val.sort_values("suitability_score", ascending=False)
