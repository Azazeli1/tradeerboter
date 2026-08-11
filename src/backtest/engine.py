"""Event-driven backtest engine for perpetual futures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.strategy.forex_rules import ForexBaselineConfig
from src.strategy.crypto_adapted import CryptoBaselineConfig


@dataclass
class Trade:
    symbol: str
    side: str  # long | short
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    r_multiple: float
    pnl_usd: float
    pnl_pct: float
    slippage_bps: float
    fees_usd: float
    duration_hours: float
    exit_reason: str


@dataclass
class BacktestConfig:
    initial_capital: float = 10_000
    position_sizing: str = "fixed_risk"
    max_positions: int = 3
    risk_per_trade_pct: float = 1.0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any], forex_cfg: ForexBaselineConfig) -> "BacktestConfig":
        return cls(
            initial_capital=cfg.get("initial_capital", 10_000),
            position_sizing=cfg.get("position_sizing", "fixed_risk"),
            max_positions=cfg.get("max_positions", 3),
            risk_per_trade_pct=forex_cfg.risk_per_trade_pct,
        )


def _apply_slippage(price: float, side: str, is_entry: bool, bps: float) -> float:
    slip = price * bps / 10_000
    if side == "long":
        return price + slip if is_entry else price - slip
    return price - slip if is_entry else price + slip


def _fee(notional: float, bps: float) -> float:
    return notional * bps / 10_000


def run_backtest(
    symbol: str,
    signals: pd.DataFrame,
    forex_cfg: ForexBaselineConfig,
    crypto_cfg: CryptoBaselineConfig,
    bt_cfg: BacktestConfig,
) -> tuple[list[Trade], pd.Series]:
    """Simulate trades bar-by-bar with stop/target exits."""
    equity = bt_cfg.initial_capital
    equity_curve = []
    trades: list[Trade] = []
    position = None

    for i, row in signals.iterrows():
        ts = row["datetime"]
        high, low, close = row["high"], row["low"], row["close"]

        if position is not None:
            side = position["side"]
            stop, target = position["stop"], position["target"]
            exit_price = None
            reason = None

            if side == "long":
                if low <= stop:
                    exit_price, reason = stop, "stop"
                elif high >= target:
                    exit_price, reason = target, "target"
            else:
                if high >= stop:
                    exit_price, reason = stop, "stop"
                elif low <= target:
                    exit_price, reason = target, "target"

            if exit_price is not None:
                exit_price = _apply_slippage(exit_price, side, False, crypto_cfg.slippage_bps)
                if side == "long":
                    pnl_pct = (exit_price - position["entry"]) / position["entry"]
                else:
                    pnl_pct = (position["entry"] - exit_price) / position["entry"]

                pnl_usd = position["risk_usd"] * (pnl_pct / position["risk_pct"]) if position["risk_pct"] else 0
                fees = _fee(position["notional"], crypto_cfg.taker_fee_bps) * 2
                pnl_usd -= fees
                r_mult = pnl_usd / position["risk_usd"] if position["risk_usd"] else 0
                duration = (ts - position["entry_time"]).total_seconds() / 3600

                trades.append(
                    Trade(
                        symbol=symbol,
                        side=side,
                        entry_time=position["entry_time"],
                        exit_time=ts,
                        entry_price=position["entry"],
                        exit_price=exit_price,
                        stop_price=stop,
                        target_price=target,
                        r_multiple=r_mult,
                        pnl_usd=pnl_usd,
                        pnl_pct=pnl_pct * 100,
                        slippage_bps=crypto_cfg.slippage_bps,
                        fees_usd=fees,
                        duration_hours=duration,
                        exit_reason=reason,
                    )
                )
                equity += pnl_usd
                position = None

        if position is None and row["signal"] != 0:
            side = "long" if row["signal"] == 1 else "short"
            entry = _apply_slippage(close, side, True, crypto_cfg.slippage_bps)
            stop_dist = row["stop_distance"]
            if stop_dist <= 0 or np.isnan(stop_dist):
                equity_curve.append((ts, equity))
                continue

            if side == "long":
                stop = entry - stop_dist
                target = entry + row["take_profit_distance"]
            else:
                stop = entry + stop_dist
                target = entry - row["take_profit_distance"]

            risk_pct = stop_dist / entry
            risk_usd = equity * bt_cfg.risk_per_trade_pct / 100
            notional = risk_usd / risk_pct if risk_pct > 0 else 0

            position = {
                "side": side,
                "entry": entry,
                "entry_time": ts,
                "stop": stop,
                "target": target,
                "risk_usd": risk_usd,
                "risk_pct": risk_pct,
                "notional": notional,
            }

        equity_curve.append((ts, equity))

    curve = pd.Series(
        [e for _, e in equity_curve],
        index=pd.DatetimeIndex([t for t, _ in equity_curve]),
        name="equity",
    )
    return trades, curve
