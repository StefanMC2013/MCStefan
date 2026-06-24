"""Orchestratorul principal al botului de tranzacționare forex."""
import logging
import time
from datetime import datetime
from typing import Dict

from colorama import Fore, Style, init as colorama_init
from tabulate import tabulate

from .data_feed import DataFeed
from .portfolio import Portfolio, Position
from .risk_manager import RiskManager
from .strategy import BaseStrategy, Signal, get_strategy

colorama_init(autoreset=True)
logger = logging.getLogger(__name__)


class ForexBot:
    """Bot de tranzacționare forex în modul paper trading."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        trading_cfg = cfg["trading"]
        strategy_cfg = {**cfg.get("strategy", {}), **cfg.get("risk", {})}

        self.mode = trading_cfg.get("mode", "paper")
        self.pairs = trading_cfg.get("pairs", [])
        self.update_interval = cfg.get("data", {}).get("update_interval", 60)

        self.feed = DataFeed(
            timeframe=cfg.get("data", {}).get("timeframe", "1h"),
            history_bars=cfg.get("data", {}).get("history_bars", 500),
        )
        self.strategy: BaseStrategy = get_strategy(
            cfg.get("strategy", {}).get("name", "combined"), strategy_cfg
        )
        self.risk_mgr = RiskManager(
            cfg.get("risk", {}), trading_cfg.get("initial_balance", 10_000.0)
        )
        self.portfolio = Portfolio()
        self._running = False

    # ─── Pornire / Oprire ──────────────────────────────────────────────────────

    def start(self):
        logger.info(
            f"Forex Bot pornit | Mod: {self.mode.upper()} | "
            f"Strategie: {self.cfg.get('strategy', {}).get('name', 'combined').upper()} | "
            f"Perechi: {', '.join(self.pairs)}"
        )
        self._print_header()
        self._running = True

        # Descarcă datele inițiale
        logger.info("Descărcare date istorice...")
        data = self.feed.fetch_multiple(self.pairs)
        logger.info(f"Date disponibile pentru: {list(data.keys())}")

        iteration = 0
        while self._running:
            iteration += 1
            logger.debug(f"Iterație #{iteration}")
            try:
                self._tick()
            except KeyboardInterrupt:
                self.stop()
                break
            except Exception as e:
                logger.error(f"Eroare în ciclu principal: {e}", exc_info=True)

            if self._running:
                logger.debug(f"Aștept {self.update_interval}s...")
                time.sleep(self.update_interval)

    def stop(self):
        self._running = False
        logger.info("Bot oprit. Raport final:")
        self._print_summary()

    # ─── Ciclu principal ───────────────────────────────────────────────────────

    def _tick(self):
        prices: Dict[str, float] = {}

        for symbol in self.pairs:
            df = self.feed.refresh(symbol)
            if df.empty:
                continue

            current_price = float(df["close"].iloc[-1])
            prices[symbol] = current_price

            # Verifică dacă pozițiile existente trebuie închise
            for pos in list(self.portfolio.positions_for_symbol(symbol)):
                should_close, close_reason = pos.should_close(current_price)
                if should_close:
                    self._close_position(pos, current_price, close_reason)

            # Generează semnal
            try:
                signal = self.strategy.generate_signal(df, symbol)
            except Exception as e:
                logger.warning(f"Eroare semnal {symbol}: {e}")
                continue

            if signal.signal == Signal.HOLD:
                logger.debug(f"{symbol}: HOLD - {signal.reason}")
                continue

            can_open, reason = self.risk_mgr.can_open_trade(
                symbol, self.portfolio.open_count
            )
            if not can_open:
                logger.info(f"{symbol}: Semnal {signal.signal.value} blocat - {reason}")
                continue

            existing = self.portfolio.positions_for_symbol(symbol)
            if existing:
                logger.debug(f"{symbol}: Poziție deja deschisă")
                continue

            self._open_position(signal, current_price)

        # Actualizează equity cu PnL nerealizat
        unrealized = self.portfolio.total_unrealized_pnl(prices)
        self.risk_mgr.update_equity(unrealized)
        self._print_status(prices)

    # ─── Gestionare tranzacții ─────────────────────────────────────────────────

    def _open_position(self, signal, current_price: float):
        size = self.risk_mgr.position_size(signal.price, signal.stop_loss)
        pos = Position(
            symbol=signal.symbol,
            direction=signal.signal,
            entry_price=current_price,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            size=size,
            opened_at=datetime.utcnow(),
            reason=signal.reason,
        )
        self.portfolio.open_position(pos)
        color = Fore.GREEN if signal.signal == Signal.BUY else Fore.RED
        print(
            f"{color}{'▲ CUMPĂRARE' if signal.signal == Signal.BUY else '▼ VÂNZARE':12} "
            f"{signal.symbol:10} @ {current_price:.5f} | "
            f"SL={pos.stop_loss:.5f} TP={pos.take_profit:.5f} | "
            f"Size={size:.2f}L | {signal.reason[:60]}"
        )

    def _close_position(self, pos: Position, current_price: float, reason: str):
        trade = self.portfolio.close_position(pos.id, current_price, reason)
        if trade:
            self.risk_mgr.record_trade(trade.pnl)
            color = Fore.GREEN if trade.pnl > 0 else Fore.RED
            emoji = "✓" if trade.pnl > 0 else "✗"
            print(
                f"{color}{emoji} ÎNCHIS  {pos.symbol:10} | "
                f"PnL={trade.pnl:+8.2f} USD | {reason.upper():12} | "
                f"Durată={trade.duration_hours:.1f}h"
            )

    # ─── Afișare ───────────────────────────────────────────────────────────────

    def _print_header(self):
        print(Fore.CYAN + Style.BRIGHT + "=" * 70)
        print(Fore.CYAN + Style.BRIGHT + "         FOREX TRADING BOT - STEFAN")
        print(Fore.CYAN + Style.BRIGHT + "=" * 70)
        print(f"  Mod:       {Fore.YELLOW}{self.mode.upper()}")
        print(f"  Strategie: {Fore.YELLOW}{self.cfg.get('strategy', {}).get('name', '').upper()}")
        print(f"  Perechi:   {Fore.YELLOW}{', '.join(self.pairs)}")
        print(f"  Capital:   {Fore.YELLOW}${self.risk_mgr.balance:,.2f}")
        print(Fore.CYAN + Style.BRIGHT + "=" * 70)

    def _print_status(self, prices: Dict[str, float]):
        metrics = self.risk_mgr.get_metrics()
        now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"\n{Fore.CYAN}[{now} UTC] "
            f"Sold={Fore.WHITE}${metrics.balance:,.2f} "
            f"{Fore.CYAN}Equity={Fore.WHITE}${metrics.equity:,.2f} "
            f"{Fore.CYAN}PnL Zilnic={self._colored_pnl(metrics.daily_pnl)} "
            f"{Fore.CYAN}Total={self._colored_pnl(metrics.total_pnl)} "
            f"{Fore.CYAN}Pozitii={Fore.WHITE}{metrics.open_positions}"
        )

        if self.portfolio.open_positions:
            rows = []
            for pos in self.portfolio.open_positions:
                price = prices.get(pos.symbol, pos.entry_price)
                upnl = pos.unrealized_pnl(price)
                rows.append([
                    pos.symbol,
                    pos.direction.value,
                    f"{pos.entry_price:.5f}",
                    f"{price:.5f}",
                    f"{pos.stop_loss:.5f}",
                    f"{pos.take_profit:.5f}",
                    f"{pos.size:.2f}L",
                    f"{upnl:+.2f}",
                ])
            print(tabulate(
                rows,
                headers=["Simbol", "Dir", "Intrare", "Curent", "SL", "TP", "Size", "PnL"],
                tablefmt="simple",
            ))

    def _print_summary(self):
        stats = self.portfolio.statistics()
        metrics = self.risk_mgr.get_metrics()
        print(Fore.CYAN + "\n" + "=" * 60)
        print(Fore.CYAN + "  REZUMAT SESIUNE")
        print(Fore.CYAN + "=" * 60)
        print(f"  Capital final:  ${metrics.balance:,.2f}")
        print(f"  PnL total:      {self._colored_pnl(metrics.total_pnl)}")
        print(f"  Max drawdown:   {metrics.max_drawdown*100:.2f}%")
        if stats.get("total_trades", 0) > 0:
            print(f"  Tranzacții:     {stats['total_trades']}")
            print(f"  Win Rate:       {stats['win_rate_pct']:.1f}%")
            print(f"  Profit Factor:  {stats['profit_factor']:.3f}")
        print(Fore.CYAN + "=" * 60)

    @staticmethod
    def _colored_pnl(pnl: float) -> str:
        color = Fore.GREEN if pnl >= 0 else Fore.RED
        return f"{color}{pnl:+.2f}{Style.RESET_ALL}"
