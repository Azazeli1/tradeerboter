"""Paper trading connector for Bybit perpetual futures (dry-run or testnet)."""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PaperPosition:
    id: str
    symbol: str
    side: str
    entry_price: float
    size_usd: float
    stop_price: float
    target_price: float
    entry_time: str
    status: str = "open"


@dataclass
class PaperAccount:
    initial_balance: float = 10_000.0
    balance: float = 10_000.0
    positions: list[PaperPosition] = field(default_factory=list)
    closed_trades: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "initial_balance": self.initial_balance,
            "balance": self.balance,
            "positions": [asdict(p) for p in self.positions],
            "closed_trades": self.closed_trades,
        }


class PaperTrader:
    """
    Simulates live execution against real-time or latest bar prices.
    Persists state to JSON for shadow trading / paper mode.
    """

    def __init__(self, state_path: Path, initial_balance: float = 10_000.0):
        self.state_path = state_path
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.account = self._load_or_create(initial_balance)

    def _load_or_create(self, initial_balance: float) -> PaperAccount:
        if self.state_path.exists():
            data = json.loads(self.state_path.read_text())
            positions = [PaperPosition(**p) for p in data.get("positions", [])]
            return PaperAccount(
                initial_balance=data.get("initial_balance", initial_balance),
                balance=data.get("balance", initial_balance),
                positions=positions,
                closed_trades=data.get("closed_trades", []),
            )
        return PaperAccount(initial_balance=initial_balance, balance=initial_balance)

    def save(self) -> None:
        self.state_path.write_text(json.dumps(self.account.to_dict(), indent=2))

    def open_position(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        size_usd: float,
        stop_price: float,
        target_price: float,
    ) -> PaperPosition:
        pos = PaperPosition(
            id=str(uuid.uuid4())[:8],
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            size_usd=size_usd,
            stop_price=stop_price,
            target_price=target_price,
            entry_time=datetime.now(timezone.utc).isoformat(),
        )
        self.account.positions.append(pos)
        self.save()
        logger.info("Paper OPEN %s %s @ %.4f", side, symbol, entry_price)
        return pos

    def update_prices(self, prices: dict[str, float]) -> list[dict]:
        """Check stops/targets against current prices; close positions."""
        closed = []
        remaining = []
        for pos in self.account.positions:
            price = prices.get(pos.symbol)
            if price is None:
                remaining.append(pos)
                continue
            exit_price, reason = None, None
            if pos.side == "long":
                if price <= pos.stop_price:
                    exit_price, reason = pos.stop_price, "stop"
                elif price >= pos.target_price:
                    exit_price, reason = pos.target_price, "target"
            else:
                if price >= pos.stop_price:
                    exit_price, reason = pos.stop_price, "stop"
                elif price <= pos.target_price:
                    exit_price, reason = pos.target_price, "target"

            if exit_price is None:
                remaining.append(pos)
                continue

            if pos.side == "long":
                pnl_pct = (exit_price - pos.entry_price) / pos.entry_price
            else:
                pnl_pct = (pos.entry_price - exit_price) / pos.entry_price
            pnl_usd = pos.size_usd * pnl_pct
            self.account.balance += pnl_usd
            trade = {**asdict(pos), "exit_price": exit_price, "exit_reason": reason, "pnl_usd": round(pnl_usd, 2)}
            self.account.closed_trades.append(trade)
            closed.append(trade)

        self.account.positions = remaining
        if closed:
            self.save()
        return closed

    def get_status(self) -> dict[str, Any]:
        return {
            "balance": self.account.balance,
            "open_positions": len(self.account.positions),
            "total_closed": len(self.account.closed_trades),
            "return_pct": round((self.account.balance - self.account.initial_balance) / self.account.initial_balance * 100, 2),
            "positions": [asdict(p) for p in self.account.positions],
        }


def daily_pnl_today(account: PaperAccount) -> float:
    today = datetime.now(timezone.utc).date().isoformat()
    return sum(
        t.get("pnl_usd", 0)
        for t in account.closed_trades
        if str(t.get("exit_time", t.get("entry_time", "")))[:10] == today
    )


def run_paper_cycle(
    trader: PaperTrader,
    signals: dict[str, pd.DataFrame],
    latest_prices: dict[str, float],
    risk_pct: float = 1.0,
    max_positions: int = 3,
    max_daily_loss_usd: float | None = None,
) -> dict:
    """One paper trading cycle: update exits, open new signals on latest bar."""
    closed = trader.update_prices(latest_prices)
    opened = []

    daily_pnl = daily_pnl_today(trader.account)
    if max_daily_loss_usd is not None and daily_pnl <= -max_daily_loss_usd:
        return {
            "closed": closed,
            "opened": opened,
            "status": trader.get_status(),
            "halted": True,
            "reason": f"Daily loss limit hit: {daily_pnl:.2f} USDT",
        }

    if len(trader.account.positions) >= max_positions:
        return {"closed": closed, "opened": opened, "status": trader.get_status()}

    for symbol, df in signals.items():
        if df.empty or len(trader.account.positions) >= max_positions:
            break
        last = df.iloc[-1]
        if last.get("signal", 0) == 0:
            continue
        if any(p.symbol == symbol for p in trader.account.positions):
            continue

        side = "long" if last["signal"] == 1 else "short"
        entry = latest_prices.get(symbol, last["close"])
        stop_dist = last.get("stop_distance", 0)
        if stop_dist <= 0:
            continue

        if side == "long":
            stop = entry - stop_dist
            target = entry + last.get("take_profit_distance", stop_dist * 2)
        else:
            stop = entry + stop_dist
            target = entry - last.get("take_profit_distance", stop_dist * 2)

        risk_usd = trader.account.balance * risk_pct / 100
        size_usd = risk_usd / (stop_dist / entry) if entry else 0
        pos = trader.open_position(symbol, side, entry, size_usd, stop, target)
        opened.append(asdict(pos))

    return {"closed": closed, "opened": opened, "status": trader.get_status()}
