#!/usr/bin/env python3
"""Paper trading cycle — uses latest signals and prices."""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest.engine import BacktestConfig
from src.data.bybit import resolve_data_source
from src.data.fetcher import batch_fetch_symbols, load_or_fetch
from src.data.universe import UniverseConfig, select_universe
from src.live.paper_trader import PaperTrader, run_paper_cycle
from src.pipeline.runner import align_daily, fetch_funding_map, slice_period
from src.strategy.champion import ChampionConfig, generate_champion_signals
from src.strategy.crypto_adapted import CryptoBaselineConfig, generate_crypto_signals
from src.strategy.forex_rules import ForexBaselineConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Run single cycle")
    args = parser.parse_args()

    with open(ROOT / "config" / "research.yaml") as f:
        cfg = yaml.safe_load(f)

    source = resolve_data_source(cfg["exchange"].get("data_source", "bybit"), cfg["exchange"].get("fallback", "okx"))
    data_dir = ROOT / "data" / "cache"
    state_path = ROOT / "data" / "paper" / "account.json"

    uni_cfg = UniverseConfig.from_dict(cfg["universe"])
    symbols, _ = select_universe(uni_cfg, data_dir, source)

    forex_cfg = ForexBaselineConfig.from_dict(cfg["forex_baseline"])
    crypto_cfg = CryptoBaselineConfig.from_dict(cfg["crypto_baseline"])
    champion_cfg = ChampionConfig.from_dict(cfg.get("champion", {}))
    use_champion = cfg.get("paper_trading", {}).get("use_champion", cfg.get("active_strategy") == "champion")
    bt_cfg = BacktestConfig.from_dict(cfg["backtest"], forex_cfg)

    # Fetch recent data for signals
    from datetime import datetime, timedelta, timezone
    end = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    start = (datetime.now(timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%d")
    tf = cfg["timeframes"]["signal"]

    ohlcv = batch_fetch_symbols(symbols + ["BTC/USDT:USDT", "ETH/USDT:USDT"], tf, start, end, data_dir, source)
    btc_daily = align_daily(load_or_fetch("BTC/USDT:USDT", "1d", start, end, data_dir, source))
    eth_daily = align_daily(load_or_fetch("ETH/USDT:USDT", "1d", start, end, data_dir, source))
    funding = fetch_funding_map(symbols, start, end, data_dir, source)

    signals = {}
    latest_prices = {}
    for symbol in symbols:
        df = ohlcv.get(symbol)
        if df is None or df.empty:
            continue
        from src.data.funding import align_funding_to_bars
        fund = align_funding_to_bars(funding.get(symbol, None), df["datetime"]) if symbol in funding else None
        if use_champion:
            signals[symbol] = generate_champion_signals(
                df, forex_cfg, crypto_cfg, champion_cfg, btc_daily, fund, eth_daily,
            )
        else:
            signals[symbol] = generate_crypto_signals(df, forex_cfg, crypto_cfg, btc_daily, fund, eth_daily)
        latest_prices[symbol] = float(df.iloc[-1]["close"])

    trader = PaperTrader(state_path, bt_cfg.initial_capital)
    result = run_paper_cycle(
        trader, signals, latest_prices, forex_cfg.risk_per_trade_pct,
        cfg["backtest"]["max_positions"],
        cfg.get("paper_trading", {}).get("max_daily_loss_usd"),
    )

    import json
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
