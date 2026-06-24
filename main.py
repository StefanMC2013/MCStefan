#!/usr/bin/env python3
"""
Forex Trading Bot - Punct de intrare principal.

Utilizare:
  python main.py                     # Pornește botul (paper trading)
  python main.py --backtest          # Rulează backtesting
  python main.py --backtest --plot   # Backtesting cu grafic
  python main.py --pair EURUSD=X     # Backtesting pe o singură pereche
  python main.py --strategy combined # Alege strategia
  python main.py --live              # Mod live (necesită broker API)
"""
import argparse
import sys
from pathlib import Path

# Adaugă directorul rădăcină în path
sys.path.insert(0, str(Path(__file__).parent))

from forex_bot.config import load_config, setup_logging
from forex_bot.backtester import Backtester
from forex_bot.bot import ForexBot
from forex_bot.strategy import get_strategy


def parse_args():
    parser = argparse.ArgumentParser(
        description="Forex Trading Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default="config.yaml", help="Fișier de configurare")
    parser.add_argument("--backtest", action="store_true", help="Rulează backtesting")
    parser.add_argument("--plot", action="store_true", help="Generează grafic equity curve")
    parser.add_argument("--pair", help="Pereche forex pentru backtesting (ex: EURUSD=X)")
    parser.add_argument("--start", help="Data start backtesting (YYYY-MM-DD)")
    parser.add_argument("--end", help="Data end backtesting (YYYY-MM-DD)")
    parser.add_argument(
        "--strategy",
        choices=["ma_crossover", "rsi", "macd", "bollinger", "combined"],
        help="Strategia de tranzacționare",
    )
    parser.add_argument("--live", action="store_true", help="Activează modul live trading")
    parser.add_argument("--balance", type=float, help="Capital inițial")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg)

    # Suprascrie configurație din argumente CLI
    if args.strategy:
        cfg.setdefault("strategy", {})["name"] = args.strategy
    if args.balance:
        cfg["trading"]["initial_balance"] = args.balance
    if args.live:
        cfg["trading"]["mode"] = "live"

    if args.backtest:
        _run_backtest(args, cfg, logger)
    else:
        _run_bot(cfg, logger)


def _run_backtest(args, cfg, logger):
    from forex_bot.backtester import Backtester

    strategy_cfg = {**cfg.get("strategy", {}), **cfg.get("risk", {})}
    bt_cfg = cfg.get("backtesting", {})
    start = args.start or bt_cfg.get("start_date", "2024-01-01")
    end = args.end or bt_cfg.get("end_date", "2025-01-01")

    strategy = get_strategy(
        cfg.get("strategy", {}).get("name", "combined"), strategy_cfg
    )
    bt = Backtester(strategy, cfg)

    pairs = [args.pair] if args.pair else cfg["trading"]["pairs"]
    logger.info(f"Backtesting {len(pairs)} pereche(i): {pairs}")

    all_stats = {}
    for symbol in pairs:
        stats = bt.run(symbol, start, end)
        all_stats[symbol] = stats

        if args.plot and stats.get("equity_curve") is not None:
            output = f"backtest_{symbol.replace('=', '_')}.png"
            bt.plot_equity(stats, output)
            logger.info(f"Grafic salvat: {output}")

    # Sumarul tuturor perechilor
    if len(all_stats) > 1:
        _print_combined_summary(all_stats)


def _run_bot(cfg, logger):
    if cfg["trading"]["mode"] == "live":
        broker_cfg = cfg.get("broker", {})
        if not broker_cfg.get("api_key"):
            logger.error(
                "Modul LIVE necesită variabilele BROKER_API_KEY, BROKER_API_SECRET, "
                "BROKER_ACCOUNT_ID în fișierul .env"
            )
            sys.exit(1)
        logger.warning("ATENȚIE: Modul LIVE va efectua tranzacții REALE!")

    bot = ForexBot(cfg)
    try:
        bot.start()
    except KeyboardInterrupt:
        bot.stop()


def _print_combined_summary(all_stats: dict):
    from tabulate import tabulate
    rows = []
    for sym, s in all_stats.items():
        if s:
            rows.append([
                sym,
                f"{s.get('return_pct', 0):+.2f}%",
                f"{s.get('win_rate_pct', 0):.1f}%",
                s.get("total_trades", 0),
                f"{s.get('profit_factor', 0):.3f}",
                f"{s.get('max_drawdown_pct', 0):.2f}%",
                f"${s.get('final_balance', 0):,.2f}",
            ])
    print("\n" + "=" * 75)
    print("  SUMAR BACKTESTING TOATE PERECHILE")
    print("=" * 75)
    print(tabulate(
        rows,
        headers=["Pereche", "Randament", "Win Rate", "Trades", "Profit F.", "Drawdown", "Capital Final"],
        tablefmt="rounded_outline",
    ))


if __name__ == "__main__":
    main()
