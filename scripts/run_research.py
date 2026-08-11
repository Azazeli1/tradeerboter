#!/usr/bin/env python3
"""Main research pipeline: Forex baseline → Crypto adaptation → Validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from tabulate import tabulate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.metrics import compute_portfolio_metrics, compute_symbol_metrics, metrics_table
from src.analysis.suitability import build_suitability_score, compute_asset_features
from src.backtest.engine import BacktestConfig, run_backtest
from src.data.fetcher import batch_fetch_symbols, load_or_fetch
from src.data.universe import UniverseConfig, select_universe
from src.strategy.crypto_adapted import CryptoBaselineConfig, generate_crypto_signals
from src.strategy.forex_rules import ForexBaselineConfig, generate_signals
from src.validation.monte_carlo import monte_carlo_trade_shuffle
from src.validation.oos import run_oos_validation
from src.validation.walk_forward import generate_walk_forward_windows, summarize_walk_forward


def load_config() -> dict:
    with open(ROOT / "config" / "research.yaml") as f:
        return yaml.safe_load(f)


def align_btc_daily(btc_df: pd.DataFrame) -> pd.DataFrame:
    out = btc_df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"]).dt.normalize()
    return out.drop_duplicates("datetime")


def run_period_backtest(
    symbols: list[str],
    ohlcv_data: dict[str, pd.DataFrame],
    btc_daily: pd.DataFrame | None,
    forex_cfg: ForexBaselineConfig,
    crypto_cfg: CryptoBaselineConfig,
    bt_cfg: BacktestConfig,
    mode: str,
) -> tuple[dict[str, list], list]:
    all_trades = []
    per_symbol = {}

    for symbol in symbols:
        df = ohlcv_data.get(symbol)
        if df is None or df.empty:
            continue

        if mode == "forex_baseline":
            signals = generate_signals(df, forex_cfg)
        else:
            signals = generate_crypto_signals(df, forex_cfg, crypto_cfg, btc_daily)

        trades, _ = run_backtest(symbol, signals, forex_cfg, crypto_cfg, bt_cfg)
        per_symbol[symbol] = trades
        all_trades.extend(trades)

    return per_symbol, all_trades


def main() -> None:
    cfg = load_config()
    source = cfg["exchange"]["data_source"]
    data_dir = ROOT / "data" / "cache"
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("CRYPTO FOREX RESEARCH PIPELINE")
    print("Target: Bybit USDT Perpetual | Data source:", source)
    print("=" * 70)

    # Stage 1: Objective Universe Selection (NO backtest filtering)
    print("\n[1/8] UNIVERSE SELECTION (objective criteria only)")
    uni_cfg = UniverseConfig.from_dict(cfg["universe"])
    symbols, universe_df = select_universe(uni_cfg, data_dir, source)
    universe_df.to_csv(reports_dir / "universe_selection.csv", index=False)
    print(f"Selected {len(symbols)} symbols:")
    print(tabulate(universe_df[["symbol", "quote_volume_24h", "spread_pct", "liquidity_score"]], headers="keys", tablefmt="github"))

    forex_cfg = ForexBaselineConfig.from_dict(cfg["forex_baseline"])
    crypto_cfg = CryptoBaselineConfig.from_dict(cfg["crypto_baseline"])
    bt_cfg = BacktestConfig.from_dict(cfg["backtest"], forex_cfg)

    # Fetch data
    print("\n[2/8] FETCHING MARKET DATA")
    tf = cfg["timeframes"]["signal"]
    train_start, train_end = cfg["backtest"]["train_start"], cfg["backtest"]["train_end"]
    oos_start, oos_end = cfg["backtest"]["oos_start"], cfg["backtest"]["oos_end"]
    full_start, full_end = train_start, oos_end

    all_symbols = symbols + ["BTC/USDT:USDT"]
    ohlcv_full = batch_fetch_symbols(all_symbols, tf, full_start, full_end, data_dir, source)
    btc_daily = load_or_fetch("BTC/USDT:USDT", "1d", full_start, full_end, data_dir, source)
    btc_daily = align_btc_daily(btc_daily)

    # Split IS / OOS data
    def slice_period(data: dict, start: str, end: str) -> dict:
        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts = pd.Timestamp(end, tz="UTC")
        return {
            s: df[(df["datetime"] >= start_ts) & (df["datetime"] <= end_ts)].reset_index(drop=True)
            for s, df in data.items()
            if s in data
        }

    is_data = slice_period(ohlcv_full, train_start, train_end)
    oos_data = slice_period(ohlcv_full, oos_start, oos_end)

  # Stage 3: Forex Baseline
    print("\n[3/8] FOREX BASELINE BACKTEST (in-sample)")
    is_forex, is_forex_all = run_period_backtest(symbols, is_data, None, forex_cfg, crypto_cfg, bt_cfg, "forex_baseline")
    forex_metrics = [compute_symbol_metrics(is_forex.get(s, []), s) for s in symbols]
    forex_df = metrics_table(forex_metrics)
    forex_df.to_csv(reports_dir / "forex_baseline_per_symbol.csv", index=False)
    forex_portfolio = compute_portfolio_metrics(is_forex_all, bt_cfg.initial_capital)
    print(tabulate(forex_df, headers="keys", tablefmt="github", showindex=False))
    print("\nForex Baseline Portfolio:", json.dumps(forex_portfolio, indent=2))

    # Stage 4: Crypto Adapted
    print("\n[4/8] CRYPTO ADAPTED BACKTEST (in-sample)")
    is_crypto, is_crypto_all = run_period_backtest(symbols, is_data, btc_daily, forex_cfg, crypto_cfg, bt_cfg, "crypto_baseline")
    crypto_metrics = [compute_symbol_metrics(is_crypto.get(s, []), s) for s in symbols]
    crypto_df = metrics_table(crypto_metrics)
    crypto_df.to_csv(reports_dir / "crypto_baseline_per_symbol.csv", index=False)
    crypto_portfolio = compute_portfolio_metrics(is_crypto_all, bt_cfg.initial_capital)
    print(tabulate(crypto_df, headers="keys", tablefmt="github", showindex=False))
    print("\nCrypto Baseline Portfolio:", json.dumps(crypto_portfolio, indent=2))

    # Stage 5: OOS Validation
    print("\n[5/8] OUT-OF-SAMPLE VALIDATION")
    oos_forex, _ = run_period_backtest(symbols, oos_data, None, forex_cfg, crypto_cfg, bt_cfg, "forex_baseline")
    oos_crypto, oos_crypto_all = run_period_backtest(symbols, oos_data, btc_daily, forex_cfg, crypto_cfg, bt_cfg, "crypto_baseline")
    oos_result = run_oos_validation(symbols, is_crypto, oos_crypto, bt_cfg.initial_capital)
    oos_crypto_metrics = metrics_table(oos_result["oos_per_symbol"])
    oos_crypto_metrics.to_csv(reports_dir / "crypto_oos_per_symbol.csv", index=False)
    print("OOS Per Symbol:")
    print(tabulate(oos_crypto_metrics, headers="keys", tablefmt="github", showindex=False))
    print("\nOOS Portfolio:", json.dumps(oos_result["out_of_sample"], indent=2))
    print("Degradation IS→OOS:", json.dumps(oos_result["degradation_pct"], indent=2))

    with open(reports_dir / "oos_validation.json", "w") as f:
        json.dump(oos_result, f, indent=2, default=str)

    # Stage 6: Asset Suitability Score
    print("\n[6/8] ASSET SUITABILITY SCORE (validated on OOS)")
    universe_lookup = universe_df.set_index("symbol").to_dict("index")
    features = [compute_asset_features(s, is_data[s], universe_lookup.get(s)) for s in symbols if s in is_data]
    feature_df = pd.DataFrame(features)
    is_m = metrics_table(crypto_metrics)
    oos_m = metrics_table(oos_result["oos_per_symbol"])
    suitability = build_suitability_score(is_m, feature_df, oos_m)
    suitability.to_csv(reports_dir / "asset_suitability.csv", index=False)
    print(tabulate(
        suitability[["symbol", "suitability_score", "oos_expectancy", "oos_validation_corr"]].head(10),
        headers="keys", tablefmt="github", showindex=False,
    ))

    # Stage 7: Walk-Forward
    print("\n[7/8] WALK-FORWARD ANALYSIS")
    wf_cfg = cfg["walk_forward"]
    windows = generate_walk_forward_windows(
        train_start, oos_end,
        wf_cfg["train_months"], wf_cfg["test_months"], wf_cfg["step_months"],
    )
    wf_results = []
    for w in windows:
        period_data = slice_period(ohlcv_full, w["test_start"], w["test_end"])
        _, trades = run_period_backtest(symbols, period_data, btc_daily, forex_cfg, crypto_cfg, bt_cfg, "crypto_baseline")
        metrics = compute_portfolio_metrics(trades, bt_cfg.initial_capital)
        wf_results.append({**w, "oos_metrics": metrics})
    wf_summary = summarize_walk_forward(wf_results)
    wf_summary.to_csv(reports_dir / "walk_forward.csv", index=False)
    print(tabulate(wf_summary, headers="keys", tablefmt="github", showindex=False))

    # Stage 8: Monte Carlo
    print("\n[8/8] MONTE CARLO SIMULATION")
    all_crypto_trades = is_crypto_all + oos_crypto_all
    mc = monte_carlo_trade_shuffle(
        all_crypto_trades, bt_cfg.initial_capital,
        cfg["monte_carlo"]["simulations"], cfg["monte_carlo"]["confidence"],
    )
    with open(reports_dir / "monte_carlo.json", "w") as f:
        json.dump(mc, f, indent=2)
    print(json.dumps(mc, indent=2))

    # Aggregated portfolio (full period)
    print("\n" + "=" * 70)
    print("AGGREGATED PORTFOLIO STATISTICS (Crypto Adapted, Full Period)")
    print("=" * 70)
    full_portfolio = compute_portfolio_metrics(all_crypto_trades, bt_cfg.initial_capital)
    print(json.dumps(full_portfolio, indent=2))

    # Save master report
    master = {
        "universe": symbols,
        "universe_selection_method": "objective_liquidity_volume_spread_history",
        "forex_baseline_portfolio": forex_portfolio,
        "crypto_baseline_portfolio": crypto_portfolio,
        "oos_validation": oos_result,
        "walk_forward_summary": wf_summary.to_dict(orient="records"),
        "monte_carlo": mc,
        "full_period_portfolio": full_portfolio,
        "per_symbol_crypto": crypto_metrics,
        "per_symbol_oos": oos_result["oos_per_symbol"],
    }
    with open(reports_dir / "research_summary.json", "w") as f:
        json.dump(master, f, indent=2, default=str)

    print(f"\nReports saved to {reports_dir}/")


if __name__ == "__main__":
    main()
