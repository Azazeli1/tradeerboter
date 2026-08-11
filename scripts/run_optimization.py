#!/usr/bin/env python3
"""In-sample parameter optimization with OOS gate."""

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest.engine import BacktestConfig
from src.data.bybit import resolve_data_source
from src.data.fetcher import batch_fetch_symbols, load_or_fetch
from src.data.universe import UniverseConfig, select_universe
from src.pipeline.runner import align_daily, fetch_funding_map, slice_period
from src.strategy.crypto_adapted import CryptoBaselineConfig
from src.strategy.forex_rules import ForexBaselineConfig
from src.validation.optimizer import grid_search


def main() -> None:
    with open(ROOT / "config" / "research.yaml") as f:
        cfg = yaml.safe_load(f)

    source = resolve_data_source(cfg["exchange"].get("data_source", "bybit"), cfg["exchange"].get("fallback", "okx"))
    data_dir = ROOT / "data" / "cache"
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    uni_cfg = UniverseConfig.from_dict(cfg["universe"])
    symbols, _ = select_universe(uni_cfg, data_dir, source)

    forex_cfg = ForexBaselineConfig.from_dict(cfg["forex_baseline"])
    crypto_cfg = CryptoBaselineConfig.from_dict(cfg["crypto_baseline"])
    bt_cfg = BacktestConfig.from_dict(cfg["backtest"], forex_cfg)

    train_start, train_end = cfg["backtest"]["train_start"], cfg["backtest"]["train_end"]
    oos_start, oos_end = cfg["backtest"]["oos_start"], cfg["backtest"]["oos_end"]
    tf = cfg["timeframes"]["signal"]

    ohlcv = batch_fetch_symbols(symbols + ["BTC/USDT:USDT", "ETH/USDT:USDT"], tf, train_start, oos_end, data_dir, source)
    btc_is = align_daily(load_or_fetch("BTC/USDT:USDT", "1d", train_start, train_end, data_dir, source))
    btc_oos = align_daily(load_or_fetch("BTC/USDT:USDT", "1d", oos_start, oos_end, data_dir, source))
    eth_is = align_daily(load_or_fetch("ETH/USDT:USDT", "1d", train_start, train_end, data_dir, source))
    eth_oos = align_daily(load_or_fetch("ETH/USDT:USDT", "1d", oos_start, oos_end, data_dir, source))
    funding = fetch_funding_map(symbols, train_start, oos_end, data_dir, source)

    param_grid = cfg.get("optimization", {}).get("param_grid", {
        "stop_atr_mult": [1.2, 1.5, 2.0],
        "take_profit_r": [1.5, 2.0, 2.5],
        "adx_trend_threshold": [20, 25, 30],
    })

    print("Running IS-only grid search...")
    best, results_df = grid_search(
        symbols,
        slice_period(ohlcv, train_start, train_end),
        slice_period(ohlcv, oos_start, oos_end),
        btc_is, btc_oos, eth_is, eth_oos,
        funding, funding,
        forex_cfg, crypto_cfg, bt_cfg,
        param_grid,
    )

    results_df.to_csv(reports_dir / "optimization_grid.csv", index=False)

    def _json_safe(obj):
        import numpy as np
        if isinstance(obj, dict):
            return {k: _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        return obj

    with open(reports_dir / "optimization.json", "w") as f:
        json.dump(_json_safe(best), f, indent=2, default=str)

    print("Best params:", {k: v for k, v in best.items() if k not in ("is_metrics", "oos_metrics")})
    print("IS metrics:", best.get("is_metrics"))
    print("OOS metrics:", best.get("oos_metrics"))


if __name__ == "__main__":
    main()
