"""Managementul riscului: dimensionarea pozițiilor și limite de pierdere."""
import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class RiskMetrics:
    balance: float
    equity: float
    daily_pnl: float
    total_pnl: float
    max_drawdown: float
    open_positions: int
    daily_trades: int


class RiskManager:
    """Calculează dimensiunea poziției și aplică limitele de risc."""

    def __init__(self, cfg: dict, initial_balance: float):
        self.cfg = cfg
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.equity = initial_balance
        self.peak_equity = initial_balance

        self._daily_pnl = 0.0
        self._total_pnl = 0.0
        self._max_drawdown = 0.0
        self._daily_trades = 0
        self._today = date.today()
        self._open_positions: Dict[str, float] = {}  # symbol -> unrealized PnL

    # ─── Verificări înainte de tranzacție ──────────────────────────────────────

    def can_open_trade(self, symbol: str, open_count: int) -> tuple[bool, str]:
        self._reset_daily_if_needed()
        max_pos = self.cfg.get("max_open_positions", 5)
        if open_count >= max_pos:
            return False, f"Limită poziții deschise ({max_pos})"

        daily_limit = self.cfg.get("max_daily_loss", 0.05) * self.initial_balance
        if self._daily_pnl <= -daily_limit:
            return False, f"Limită pierdere zilnică atinsă ({self._daily_pnl:.2f})"

        dd_limit = self.cfg.get("max_total_drawdown", 0.15)
        if self._max_drawdown >= dd_limit:
            return False, f"Drawdown maxim atins ({self._max_drawdown*100:.1f}%)"

        return True, "OK"

    # ─── Dimensionarea poziției ─────────────────────────────────────────────────

    def position_size(self, entry: float, stop_loss: float) -> float:
        """Returnează dimensiunea poziției în unități (loturi mini)."""
        risk_amount = self.balance * self.cfg.get("max_risk_per_trade", 0.02)
        pip_risk = abs(entry - stop_loss)
        if pip_risk <= 0:
            return 0.01  # lot minim
        # 1 lot standard = 100.000 unități; pip value ≈ 10 USD pentru major pairs
        size = risk_amount / (pip_risk * 100_000)
        size = max(0.01, round(size, 2))  # minim 0.01 loturi
        logger.debug(f"Position size: {size:.2f} loturi (risc={risk_amount:.2f}, pip_risk={pip_risk:.5f})")
        return size

    # ─── Actualizare după închidere ────────────────────────────────────────────

    def record_trade(self, pnl: float):
        self._reset_daily_if_needed()
        self._daily_pnl += pnl
        self._total_pnl += pnl
        self.balance += pnl
        self.equity = self.balance
        self._daily_trades += 1
        self._update_drawdown()
        logger.info(f"Trade înregistrat: PnL={pnl:+.2f}, Sold={self.balance:.2f}")

    def update_equity(self, unrealized_total: float):
        self.equity = self.balance + unrealized_total
        self._update_drawdown()

    # ─── Metrici ───────────────────────────────────────────────────────────────

    def get_metrics(self) -> RiskMetrics:
        return RiskMetrics(
            balance=self.balance,
            equity=self.equity,
            daily_pnl=self._daily_pnl,
            total_pnl=self._total_pnl,
            max_drawdown=self._max_drawdown,
            open_positions=len(self._open_positions),
            daily_trades=self._daily_trades,
        )

    # ─── Interne ───────────────────────────────────────────────────────────────

    def _update_drawdown(self):
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        dd = (self.peak_equity - self.equity) / self.peak_equity if self.peak_equity > 0 else 0.0
        self._max_drawdown = max(self._max_drawdown, dd)

    def _reset_daily_if_needed(self):
        today = date.today()
        if today != self._today:
            self._daily_pnl = 0.0
            self._daily_trades = 0
            self._today = today
