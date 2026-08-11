"""In-sample parameter optimization with OOS validation gate."""

from __future__ import annotations

import itertools
from copy import deepcopy
from dataclasses import asdict
from typing import Any, Callable

import pandas as pd

from src.analysis.metrics import compute_portfolio_metrics
from src.backtest.engine import BacktestConfig, run_backtest
from src.strategy.crypto_adapted import CryptoBaselineConfig, generate_crypto_signals
from src.strategy.forex_rules import ForexBaselineConfig


def grid_search(
    symbols: list[str],
    ohlcv_is: dict[str, pd.DataFrame],
    ohlcv_oos: dict[str, pd.DataFrame],
    btc_daily_is: pd.DataFrame,
    btc_daily_oos: pd.DataFrame,
    eth_daily_is: pd.DataFrame | None,
    eth_daily_oos: pd.DataFrame | None,
    funding_map_is: dict[str, pd.Series],
    funding_map_oos: dict[str, pd.Series],
    forex_base: ForexBaselineConfig,
    crypto_base: CryptoBaselineConfig,
    bt_cfg: BacktestConfig,
    param_grid: dict[str, list[Any]],
    signal_fn: Callable | None = None,
) -> tuple[dict, pd.DataFrame]:
    """
    Grid search on IS only. Rank by profit factor with min trade count.
    Return best params and full results table.
    """
    if signal_fn is None:
        from src.strategy.crypto_adapted import generate_crypto_signals as signal_fn

    keys = list(param_grid.keys())
    values = list(param_grid.values())
    results = []

    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        forex_cfg = deepcopy(forex_base)
        crypto_cfg = deepcopy(crypto_base)
        for k, v in params.items():
            if hasattr(forex_cfg, k):
                setattr(forex_cfg, k, v)
            elif hasattr(crypto_cfg, k):
                setattr(crypto_cfg, k, v)

        is_trades = []
        for symbol in symbols:
            df = ohlcv_is.get(symbol)
            if df is None or df.empty:
                continue
            funding = funding_map_is.get(symbol)
            signals = signal_fn(
                df, forex_cfg, crypto_cfg,
                btc_daily_is, funding,
                eth_daily_is,
            )
            trades, _ = run_backtest(symbol, signals, forex_cfg, crypto_cfg, bt_cfg)
            is_trades.extend(trades)

        is_metrics = compute_portfolio_metrics(is_trades, bt_cfg.initial_capital)
        row = {**params, **{f"is_{k}": v for k, v in is_metrics.items() if isinstance(v, (int, float, str))}}
        results.append(row)

    df = pd.DataFrame(results)
    if df.empty:
        return {}, df

    # Rank: PF > 1, enough trades, then expectancy
    df = df[df.get("is_Total Trades", 0) >= 50].copy()
    if df.empty:
        df = pd.DataFrame(results)
    df["score"] = df.get("is_Profit Factor", 0).astype(float) * 0.5 + df.get("is_Expectancy USD", 0).astype(float) * 0.01
    df = df.sort_values("score", ascending=False)

    best_params = {k: df.iloc[0][k] for k in keys}
    best_forex = deepcopy(forex_base)
    best_crypto = deepcopy(crypto_base)
    for k, v in best_params.items():
        if hasattr(best_forex, k):
            setattr(best_forex, k, v)
        elif hasattr(best_crypto, k):
            setattr(best_crypto, k, v)

    # Validate best on OOS
    oos_trades = []
    for symbol in symbols:
        df_sym = ohlcv_oos.get(symbol)
        if df_sym is None or df_sym.empty:
            continue
        funding = funding_map_oos.get(symbol)
        signals = signal_fn(
            df_sym, best_forex, best_crypto,
            btc_daily_oos, funding,
            eth_daily_oos,
        )
        trades, _ = run_backtest(symbol, signals, best_forex, best_crypto, bt_cfg)
        oos_trades.extend(trades)

    oos_metrics = compute_portfolio_metrics(oos_trades, bt_cfg.initial_capital)
    best_params["oos_metrics"] = oos_metrics
    best_params["is_metrics"] = compute_portfolio_metrics(is_trades, bt_cfg.initial_capital)

    return best_params, df
