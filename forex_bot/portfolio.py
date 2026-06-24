"""Urmărirea pozițiilor deschise și a istoricului tranzacțiilor."""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from .strategy import Signal

logger = logging.getLogger(__name__)


@dataclass
class Position:
    symbol: str
    direction: Signal         # BUY sau SELL
    entry_price: float
    stop_loss: float
    take_profit: float
    size: float               # loturi
    opened_at: datetime
    reason: str
    id: str = field(default_factory=lambda: datetime.utcnow().strftime("%Y%m%d%H%M%S%f"))

    @property
    def is_long(self) -> bool:
        return self.direction == Signal.BUY

    def unrealized_pnl(self, current_price: float) -> float:
        if self.is_long:
            return (current_price - self.entry_price) * self.size * 100_000
        else:
            return (self.entry_price - current_price) * self.size * 100_000

    def should_close(self, current_price: float) -> tuple[bool, str]:
        if self.is_long:
            if current_price <= self.stop_loss:
                return True, "stop_loss"
            if current_price >= self.take_profit:
                return True, "take_profit"
        else:
            if current_price >= self.stop_loss:
                return True, "stop_loss"
            if current_price <= self.take_profit:
                return True, "take_profit"
        return False, ""


@dataclass
class ClosedTrade:
    position: Position
    exit_price: float
    closed_at: datetime
    close_reason: str
    pnl: float

    @property
    def duration_hours(self) -> float:
        return (self.closed_at - self.position.opened_at).total_seconds() / 3600

    @property
    def is_winner(self) -> bool:
        return self.pnl > 0


class Portfolio:
    """Gestionează pozițiile deschise și istoricul tranzacțiilor."""

    def __init__(self):
        self._positions: Dict[str, Position] = {}  # id -> Position
        self._history: List[ClosedTrade] = []

    # ─── Deschidere / Închidere ────────────────────────────────────────────────

    def open_position(self, pos: Position):
        self._positions[pos.id] = pos
        logger.info(
            f"[DESCHIS] {pos.direction.value} {pos.symbol} @ {pos.entry_price:.5f} "
            f"| SL={pos.stop_loss:.5f} TP={pos.take_profit:.5f} | {pos.reason}"
        )

    def close_position(self, pos_id: str, exit_price: float, reason: str) -> Optional[ClosedTrade]:
        pos = self._positions.pop(pos_id, None)
        if pos is None:
            return None
        pnl = pos.unrealized_pnl(exit_price)
        trade = ClosedTrade(
            position=pos,
            exit_price=exit_price,
            closed_at=datetime.utcnow(),
            close_reason=reason,
            pnl=pnl,
        )
        self._history.append(trade)
        logger.info(
            f"[ÎNCHIS] {pos.direction.value} {pos.symbol} @ {exit_price:.5f} "
            f"| PnL={pnl:+.2f} | Motiv: {reason}"
        )
        return trade

    # ─── Interogări ───────────────────────────────────────────────────────────

    @property
    def open_positions(self) -> List[Position]:
        return list(self._positions.values())

    @property
    def open_count(self) -> int:
        return len(self._positions)

    def positions_for_symbol(self, symbol: str) -> List[Position]:
        return [p for p in self._positions.values() if p.symbol == symbol]

    def total_unrealized_pnl(self, prices: Dict[str, float]) -> float:
        total = 0.0
        for pos in self._positions.values():
            price = prices.get(pos.symbol)
            if price:
                total += pos.unrealized_pnl(price)
        return total

    # ─── Statistici ───────────────────────────────────────────────────────────

    def statistics(self) -> dict:
        if not self._history:
            return {"total_trades": 0}

        pnls = [t.pnl for t in self._history]
        winners = [t for t in self._history if t.is_winner]
        losers = [t for t in self._history if not t.is_winner]

        gross_profit = sum(t.pnl for t in winners) if winners else 0
        gross_loss = sum(t.pnl for t in losers) if losers else 0

        win_rate = len(winners) / len(self._history) * 100
        avg_win = gross_profit / len(winners) if winners else 0
        avg_loss = gross_loss / len(losers) if losers else 0
        profit_factor = abs(gross_profit / gross_loss) if gross_loss != 0 else float("inf")
        expectancy = sum(pnls) / len(pnls)

        return {
            "total_trades": len(self._history),
            "winners": len(winners),
            "losers": len(losers),
            "win_rate_pct": round(win_rate, 2),
            "total_pnl": round(sum(pnls), 2),
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(gross_loss, 2),
            "profit_factor": round(profit_factor, 3),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "expectancy": round(expectancy, 2),
            "max_win": round(max(pnls), 2),
            "max_loss": round(min(pnls), 2),
        }

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for t in self._history:
            rows.append({
                "symbol": t.position.symbol,
                "direction": t.position.direction.value,
                "entry": t.position.entry_price,
                "exit": t.exit_price,
                "size": t.position.size,
                "pnl": t.pnl,
                "reason": t.close_reason,
                "opened_at": t.position.opened_at,
                "closed_at": t.closed_at,
                "duration_h": round(t.duration_hours, 2),
            })
        return pd.DataFrame(rows)
