#!/usr/bin/env python3
"""
Demo complet: backtesting pe date sintetice (fără conexiune internet).

Rulare:
  python demo.py
  python demo.py --strategy rsi
  python demo.py --strategy ma_crossover --plot
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from forex_bot.config import load_config, setup_logging
from forex_bot.backtester import Backtester
from forex_bot.demo_data import generate_forex_data
from forex_bot.strategy import get_strategy


DEMO_PAIRS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X"]
DEMO_SEEDS = [42, 17, 99, 7]

PAIR_PARAMS = {
    "EURUSD=X": {"S0": 1.0850, "sigma": 0.006},
    "GBPUSD=X": {"S0": 1.2700, "sigma": 0.007},
    "USDJPY=X": {"S0": 149.50, "sigma": 0.005},
    "AUDUSD=X": {"S0": 0.6500, "sigma": 0.008},
}


def main():
    parser = argparse.ArgumentParser(description="Demo Forex Bot - date sintetice")
    parser.add_argument("--strategy", default="combined",
                        choices=["ma_crossover", "rsi", "macd", "bollinger", "combined"])
    parser.add_argument("--plot", action="store_true", help="Generează grafice equity curve")
    parser.add_argument("--pair", help="Rulează doar o pereche (ex: EURUSD=X)")
    args = parser.parse_args()

    cfg = load_config()
    logger = setup_logging(cfg)
    cfg.setdefault("strategy", {})["name"] = args.strategy

    strategy_cfg = {**cfg.get("strategy", {}), **cfg.get("risk", {})}
    strategy = get_strategy(args.strategy, strategy_cfg)
    bt = Backtester(strategy, cfg)

    pairs = [args.pair] if args.pair else DEMO_PAIRS
    all_stats = {}

    print(f"\n{'='*65}")
    print(f"  FOREX BOT DEMO  |  Strategie: {args.strategy.upper()}")
    print(f"  Date SINTETICE (Geometric Brownian Motion)")
    print(f"{'='*65}")

    for i, symbol in enumerate(pairs):
        seed = DEMO_SEEDS[i % len(DEMO_SEEDS)]
        df = generate_forex_data(
            symbol=symbol,
            start=cfg["backtesting"]["start_date"],
            end=cfg["backtesting"]["end_date"],
            timeframe=cfg.get("data", {}).get("timeframe", "1h"),
            seed=seed,
        )
        logger.info(f"{symbol}: {len(df)} bare generate (seed={seed})")
        stats = bt.run(symbol, cfg["backtesting"]["start_date"],
                       cfg["backtesting"]["end_date"], df=df)
        all_stats[symbol] = stats

        if args.plot and stats.get("equity_curve") is not None:
            fname = f"demo_equity_{symbol.replace('=','_')}.png"
            bt.plot_equity(stats, fname)

    # Tabel rezumat
    if len(all_stats) > 1:
        try:
            from tabulate import tabulate
            rows = []
            for sym, s in all_stats.items():
                if s and s.get("total_trades", 0) > 0:
                    rows.append([
                        sym,
                        f"{s.get('return_pct', 0):+.2f}%",
                        f"{s.get('win_rate_pct', 0):.1f}%",
                        s.get("total_trades", 0),
                        f"{s.get('profit_factor', 0):.3f}",
                        f"{s.get('max_drawdown_pct', 0):.2f}%",
                        f"${s.get('final_balance', 0):,.2f}",
                    ])
            if rows:
                print(f"\n{'='*75}")
                print("  SUMAR TOATE PERECHILE")
                print("="*75)
                print(tabulate(
                    rows,
                    headers=["Pereche", "Randament", "Win Rate", "Trades",
                              "Profit F.", "Drawdown", "Capital Final"],
                    tablefmt="rounded_outline",
                ))
        except ImportError:
            pass


if __name__ == "__main__":
    main()
