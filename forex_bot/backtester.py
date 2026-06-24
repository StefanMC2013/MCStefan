"""Motor de backtesting: simulează tranzacțiile pe date istorice."""
import logging
from datetime import datetime
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")  # fara GUI pentru server
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from .data_feed import DataFeed
from .indicators import compute_indicators
from .portfolio import Portfolio, Position
from .risk_manager import RiskManager
from .strategy import BaseStrategy, Signal, TradeSignal

logger = logging.getLogger(__name__)


class Backtester:
    """Rulează o strategie pe date istorice și calculează performanța."""

    def __init__(self, strategy: BaseStrategy, cfg: dict):
        self.strategy = strategy
        self.cfg = cfg
        self.feed = DataFeed(
            timeframe=cfg.get("data", {}).get("timeframe", "1d"),
            history_bars=10_000,
        )

    def run(self, symbol: str, start: str, end: str, df: pd.DataFrame = None) -> dict:
        logger.info(f"Backtesting {symbol} ({start} -> {end})")
        if df is None:
            df = self.feed.fetch(symbol, start=start, end=end)
        if df.empty:
            logger.error(f"Nu s-au primit date pentru {symbol}")
            return {}

        initial_balance = self.cfg["trading"]["initial_balance"]
        risk_mgr = RiskManager(self.cfg.get("risk", self.cfg), initial_balance)
        portfolio = Portfolio()
        commission = self.cfg.get("backtesting", {}).get("commission", 0.0001)

        equity_curve = []

        for i in range(50, len(df)):
            window = df.iloc[:i]
            current_bar = df.iloc[i]
            current_price = float(current_bar["close"])
            timestamp = df.index[i]

            # Verifică dacă pozițiile existente trebuie închise
            for pos in list(portfolio.open_positions):
                should_close, close_reason = pos.should_close(current_price)
                if should_close:
                    trade = portfolio.close_position(pos.id, current_price, close_reason)
                    if trade:
                        pnl = trade.pnl - commission * pos.size * 100_000
                        risk_mgr.record_trade(pnl)

            # Generează semnal nou
            try:
                signal = self.strategy.generate_signal(window, symbol)
            except Exception as e:
                logger.debug(f"Eroare semnal la bara {i}: {e}")
                continue

            can_open, reason = risk_mgr.can_open_trade(symbol, portfolio.open_count)
            existing = portfolio.positions_for_symbol(symbol)

            if signal.signal != Signal.HOLD and can_open and not existing:
                size = risk_mgr.position_size(signal.price, signal.stop_loss)
                pos = Position(
                    symbol=symbol,
                    direction=signal.signal,
                    entry_price=current_price,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    size=size,
                    opened_at=timestamp.to_pydatetime(),
                    reason=signal.reason,
                )
                portfolio.open_position(pos)

            # Înregistrează equity
            unrealized = portfolio.total_unrealized_pnl({symbol: current_price})
            equity_curve.append({
                "timestamp": timestamp,
                "equity": risk_mgr.balance + unrealized,
                "balance": risk_mgr.balance,
            })

        # Închide pozițiile rămase la ultimul preț
        last_price = float(df["close"].iloc[-1])
        for pos in list(portfolio.open_positions):
            trade = portfolio.close_position(pos.id, last_price, "end_of_backtest")
            if trade:
                risk_mgr.record_trade(trade.pnl)

        stats = portfolio.statistics()
        stats["initial_balance"] = initial_balance
        stats["final_balance"] = round(risk_mgr.balance, 2)
        stats["return_pct"] = round(
            (risk_mgr.balance - initial_balance) / initial_balance * 100, 2
        )
        stats["max_drawdown_pct"] = round(risk_mgr._max_drawdown * 100, 2)
        stats["symbol"] = symbol
        stats["period"] = f"{start} -> {end}"

        if equity_curve:
            stats["equity_curve"] = pd.DataFrame(equity_curve).set_index("timestamp")
            self._print_report(stats)
        return stats

    def run_multiple(self, symbols: list, start: str, end: str) -> Dict[str, dict]:
        return {sym: self.run(sym, start, end) for sym in symbols}

    def plot_equity(self, stats: dict, output_path: str = "backtest_equity.png"):
        ec = stats.get("equity_curve")
        if ec is None or ec.empty:
            return

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        fig.suptitle(
            f"Backtest {stats.get('symbol', '')}  |  "
            f"Randament: {stats.get('return_pct', 0):+.2f}%  |  "
            f"Win rate: {stats.get('win_rate_pct', 0):.1f}%",
            fontsize=13,
        )

        ax1, ax2 = axes
        ax1.plot(ec.index, ec["equity"], label="Equity", color="#2196F3")
        ax1.plot(ec.index, ec["balance"], label="Balance", color="#4CAF50", linestyle="--")
        ax1.fill_between(ec.index, ec["equity"], ec["balance"], alpha=0.1, color="#2196F3")
        ax1.set_ylabel("USD")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Drawdown
        running_max = ec["equity"].cummax()
        drawdown = (ec["equity"] - running_max) / running_max * 100
        ax2.fill_between(ec.index, drawdown, 0, color="#f44336", alpha=0.6, label="Drawdown %")
        ax2.set_ylabel("Drawdown (%)")
        ax2.set_xlabel("Data")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Grafic salvat: {output_path}")

    @staticmethod
    def _print_report(stats: dict):
        sep = "─" * 50
        print(f"\n{sep}")
        print(f"  RAPORT BACKTEST: {stats.get('symbol')} | {stats.get('period')}")
        print(sep)
        print(f"  Capital inițial:    ${stats['initial_balance']:>10,.2f}")
        print(f"  Capital final:      ${stats['final_balance']:>10,.2f}")
        print(f"  Randament:          {stats['return_pct']:>+10.2f}%")
        print(f"  Max Drawdown:       {stats['max_drawdown_pct']:>10.2f}%")
        print(sep)
        print(f"  Total tranzacții:   {stats.get('total_trades', 0):>10}")
        print(f"  Câștigătoare:       {stats.get('winners', 0):>10}")
        print(f"  Pierzătoare:        {stats.get('losers', 0):>10}")
        print(f"  Win Rate:           {stats.get('win_rate_pct', 0):>10.2f}%")
        print(f"  Profit Factor:      {stats.get('profit_factor', 0):>10.3f}")
        print(f"  Expectancy:         ${stats.get('expectancy', 0):>10.2f}")
        print(f"  Câștig mediu:       ${stats.get('avg_win', 0):>10.2f}")
        print(f"  Pierdere medie:     ${stats.get('avg_loss', 0):>10.2f}")
        print(sep)
