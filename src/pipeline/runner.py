"""Shared research pipeline runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from tabulate import tabulate

from src.analysis.metrics import compute_portfolio_metrics, compute_symbol_metrics, metrics_table, trades_to_df
from src.analysis.regime import regime_performance
from src.analysis.suitability import build_suitability_score, compute_asset_features
from src.analysis.time_of_day import recommended_session_filter, session_performance
from src.backtest.engine import BacktestConfig, run_backtest
from src.data.bybit import resolve_data_source
from src.data.fetcher import batch_fetch_symbols, load_or_fetch
from src.data.funding import align_funding_to_bars, load_or_fetch_funding
from src.data.universe import UniverseConfig, select_universe
from src.strategy.champion import ChampionConfig, generate_champion_signals
from src.strategy.crypto_adapted import CryptoBaselineConfig, generate_crypto_signals
from src.strategy.forex_rules import ForexBaselineConfig, generate_signals
from src.validation.monte_carlo import monte_carlo_trade_shuffle
from src.validation.oos import run_oos_validation
from src.validation.walk_forward import generate_walk_forward_windows, summarize_walk_forward

ROOT = Path(__file__).resolve().parents[2]


def load_config() -> dict:
    with open(ROOT / "config" / "research.yaml") as f:
        return yaml.safe_load(f)


def align_daily(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"], utc=True).dt.normalize()
    return out.drop_duplicates("datetime")


def slice_period(data: dict[str, pd.DataFrame], start: str, end: str) -> dict[str, pd.DataFrame]:
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    return {
        s: df[(df["datetime"] >= start_ts) & (df["datetime"] <= end_ts)].reset_index(drop=True)
        for s, df in data.items()
    }


def fetch_funding_map(
    symbols: list[str],
    start: str,
    end: str,
    data_dir: Path,
    source: str,
) -> dict[str, pd.Series]:
    funding_map = {}
    for symbol in symbols:
        try:
            funding_map[symbol] = load_or_fetch_funding(symbol, start, end, data_dir, source)
        except Exception:
            funding_map[symbol] = pd.Series(dtype=float)
    return funding_map


def run_period_backtest(
    symbols: list[str],
    ohlcv_data: dict[str, pd.DataFrame],
    btc_daily: pd.DataFrame | None,
    eth_daily: pd.DataFrame | None,
    funding_map: dict[str, pd.Series],
    forex_cfg: ForexBaselineConfig,
    crypto_cfg: CryptoBaselineConfig,
    bt_cfg: BacktestConfig,
    mode: str = "crypto_baseline",
    champion_cfg: ChampionConfig | None = None,
) -> tuple[dict[str, list], list, dict[str, pd.DataFrame]]:
    all_trades = []
    per_symbol = {}
    signal_frames = {}

    for symbol in symbols:
        df = ohlcv_data.get(symbol)
        if df is None or df.empty:
            continue

        funding = funding_map.get(symbol)
        if funding is not None and not funding.empty:
            funding_aligned = align_funding_to_bars(funding, df["datetime"])
        else:
            funding_aligned = None

        if mode == "forex_baseline":
            signals = generate_signals(df, forex_cfg)
        elif mode == "champion" and champion_cfg is not None:
            signals = generate_champion_signals(
                df, forex_cfg, crypto_cfg, champion_cfg,
                btc_daily, funding_aligned, eth_daily,
            )
        else:
            signals = generate_crypto_signals(df, forex_cfg, crypto_cfg, btc_daily, funding_aligned, eth_daily)

        signal_frames[symbol] = signals
        trades, _ = run_backtest(symbol, signals, forex_cfg, crypto_cfg, bt_cfg)
        per_symbol[symbol] = trades
        all_trades.extend(trades)

    return per_symbol, all_trades, signal_frames


def run_full_pipeline(verbose: bool = True) -> dict[str, Any]:
    cfg = load_config()
    preferred = cfg["exchange"].get("data_source", "bybit")
    source = resolve_data_source(preferred, cfg["exchange"].get("fallback", "okx"))
    data_dir = ROOT / "data" / "cache"
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        if verbose:
            print(msg)

    forex_cfg = ForexBaselineConfig.from_dict(cfg["forex_baseline"])
    crypto_cfg = CryptoBaselineConfig.from_dict(cfg["crypto_baseline"])
    champion_cfg = ChampionConfig.from_dict(cfg.get("champion", {}))
    active = cfg.get("active_strategy", "crypto_baseline")
    strategy_mode = "champion" if active == "champion" else "crypto_baseline"

    log("=" * 70)
    log(f"CRYPTO FOREX RESEARCH PIPELINE | source={source} | strategy={strategy_mode}")
    log("=" * 70)

    # 1. Universe
    log("\n[1/12] UNIVERSE SELECTION")
    uni_cfg = UniverseConfig.from_dict(cfg["universe"])
    symbols, universe_df = select_universe(uni_cfg, data_dir, source)
    universe_df.to_csv(reports_dir / "universe_selection.csv", index=False)

    bt_cfg = BacktestConfig.from_dict(cfg["backtest"], forex_cfg)

    train_start = cfg["backtest"]["train_start"]
    train_end = cfg["backtest"]["train_end"]
    oos_start = cfg["backtest"]["oos_start"]
    oos_end = cfg["backtest"]["oos_end"]
    tf = cfg["timeframes"]["signal"]

    # 2. Data
    log("\n[2/12] MARKET DATA + FUNDING RATES")
    context_symbols = symbols + ["BTC/USDT:USDT", "ETH/USDT:USDT"]
    ohlcv_full = batch_fetch_symbols(context_symbols, tf, train_start, oos_end, data_dir, source)
    btc_daily = align_daily(load_or_fetch("BTC/USDT:USDT", "1d", train_start, oos_end, data_dir, source))
    eth_daily = align_daily(load_or_fetch("ETH/USDT:USDT", "1d", train_start, oos_end, data_dir, source))
    funding_full = fetch_funding_map(symbols, train_start, oos_end, data_dir, source)

    is_data = slice_period(ohlcv_full, train_start, train_end)
    oos_data = slice_period(ohlcv_full, oos_start, oos_end)
    funding_is = {s: funding_full[s] for s in symbols if s in funding_full}
    funding_oos = funding_is  # same series, sliced by bar time in backtest

    # 3-4. Baselines
    log("\n[3/12] FOREX BASELINE")
    is_forex, is_forex_all, _ = run_period_backtest(
        symbols, is_data, None, None, {}, forex_cfg, crypto_cfg, bt_cfg, "forex_baseline"
    )
    forex_metrics = [compute_symbol_metrics(is_forex.get(s, []), s) for s in symbols]
    metrics_table(forex_metrics).to_csv(reports_dir / "forex_baseline_per_symbol.csv", index=False)

    log(f"\n[4/12] {'CHAMPION' if strategy_mode == 'champion' else 'CRYPTO ADAPTED'} (BTC+ETH+funding+regime)")
    is_crypto, is_crypto_all, is_signals = run_period_backtest(
        symbols, is_data, btc_daily, eth_daily, funding_is, forex_cfg, crypto_cfg, bt_cfg,
        strategy_mode, champion_cfg,
    )
    crypto_metrics = [compute_symbol_metrics(is_crypto.get(s, []), s) for s in symbols]
    metrics_table(crypto_metrics).to_csv(reports_dir / "champion_per_symbol.csv" if strategy_mode == "champion" else "crypto_baseline_per_symbol.csv", index=False)
    crypto_portfolio = compute_portfolio_metrics(is_crypto_all, bt_cfg.initial_capital)

    # 5. OOS
    log("\n[5/12] OUT-OF-SAMPLE")
    oos_crypto, oos_crypto_all, oos_signals = run_period_backtest(
        symbols, oos_data, btc_daily, eth_daily, funding_oos, forex_cfg, crypto_cfg, bt_cfg,
        strategy_mode, champion_cfg,
    )
    oos_result = run_oos_validation(symbols, is_crypto, oos_crypto, bt_cfg.initial_capital)
    metrics_table(oos_result["oos_per_symbol"]).to_csv(reports_dir / "crypto_oos_per_symbol.csv", index=False)
    with open(reports_dir / "oos_validation.json", "w") as f:
        json.dump(oos_result, f, indent=2, default=str)

    # 6. Regime analysis
    log("\n[6/12] REGIME ANALYSIS")
    all_trades_df = trades_to_df(is_crypto_all + oos_crypto_all)
    all_signals = pd.concat([is_signals[s] for s in symbols if s in is_signals], ignore_index=True)
    regime_stats = regime_performance(all_trades_df, all_signals)
    regime_records = regime_stats.to_dict(orient="records") if not regime_stats.empty else []
    with open(reports_dir / "regime_analysis.json", "w") as f:
        json.dump(regime_records, f, indent=2)

    # 7. Time-of-day
    log("\n[7/12] TIME-OF-DAY / SESSION ANALYSIS")
    session_stats = session_performance(all_trades_df)
    session_records = session_stats.to_dict(orient="records") if not session_stats.empty else []
    with open(reports_dir / "session_analysis.json", "w") as f:
        json.dump(session_records, f, indent=2)
    recommended = recommended_session_filter(session_stats)

    # 8. Suitability
    log("\n[8/12] ASSET SUITABILITY")
    universe_lookup = universe_df.set_index("symbol").to_dict("index")
    features = [compute_asset_features(s, is_data[s], universe_lookup.get(s)) for s in symbols if s in is_data]
    suitability = build_suitability_score(metrics_table(crypto_metrics), pd.DataFrame(features), metrics_table(oos_result["oos_per_symbol"]))
    suitability.to_csv(reports_dir / "asset_suitability.csv", index=False)

    # 9. Walk-forward
    log("\n[9/12] WALK-FORWARD")
    wf_cfg = cfg["walk_forward"]
    windows = generate_walk_forward_windows(train_start, oos_end, wf_cfg["train_months"], wf_cfg["test_months"], wf_cfg["step_months"])
    wf_results = []
    for w in windows:
        period_data = slice_period(ohlcv_full, w["test_start"], w["test_end"])
        _, trades, _ = run_period_backtest(
            symbols, period_data, btc_daily, eth_daily, funding_full, forex_cfg, crypto_cfg, bt_cfg,
            strategy_mode, champion_cfg,
        )
        wf_results.append({**w, "oos_metrics": compute_portfolio_metrics(trades, bt_cfg.initial_capital)})
    wf_summary = summarize_walk_forward(wf_results)
    wf_summary.to_csv(reports_dir / "walk_forward.csv", index=False)

    # 10. Monte Carlo
    log("\n[10/12] MONTE CARLO")
    mc = monte_carlo_trade_shuffle(is_crypto_all + oos_crypto_all, bt_cfg.initial_capital, cfg["monte_carlo"]["simulations"], cfg["monte_carlo"]["confidence"])
    with open(reports_dir / "monte_carlo.json", "w") as f:
        json.dump(mc, f, indent=2)

    # 11. Per-symbol table output
    log("\n[11/12] PER-SYMBOL RESULTS")
    if verbose:
        print(tabulate(metrics_table(crypto_metrics), headers="keys", tablefmt="github", showindex=False))

    full_portfolio = compute_portfolio_metrics(is_crypto_all + oos_crypto_all, bt_cfg.initial_capital)

    master = {
        "data_source": source,
        "active_strategy": strategy_mode,
        "champion_config": champion_cfg.__dict__,
        "universe": symbols,
        "recommended_sessions": recommended,
        "regime_analysis": regime_records,
        "session_analysis": session_records,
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

    log("\n[12/12] COMPLETE")
    if verbose:
        print(json.dumps(full_portfolio, indent=2))

    return master
