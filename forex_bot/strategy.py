"""Strategii de tranzacționare forex."""
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import pandas as pd

from .indicators import compute_indicators

logger = logging.getLogger(__name__)


class Signal(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class TradeSignal:
    signal: Signal
    symbol: str
    price: float
    stop_loss: float
    take_profit: float
    strength: float          # 0.0 – 1.0
    reason: str
    timestamp: pd.Timestamp


# ─── Clasă de bază ─────────────────────────────────────────────────────────────

class BaseStrategy(ABC):
    def __init__(self, cfg: dict):
        self.cfg = cfg

    @abstractmethod
    def generate_signal(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        ...

    def _make_signal(self, signal: Signal, df: pd.DataFrame, symbol: str,
                     strength: float, reason: str) -> TradeSignal:
        atr_val = float(df["atr"].iloc[-1]) if "atr" in df.columns else 0.001
        price = float(df["close"].iloc[-1])
        rr = self.cfg.get("risk_reward_ratio", 2.0)
        sl_pips = self.cfg.get("default_stop_loss_pips", 30) * 0.0001

        if signal == Signal.BUY:
            sl = price - max(atr_val * 1.5, sl_pips)
            tp = price + max(atr_val * 1.5 * rr, sl_pips * rr)
        elif signal == Signal.SELL:
            sl = price + max(atr_val * 1.5, sl_pips)
            tp = price - max(atr_val * 1.5 * rr, sl_pips * rr)
        else:
            sl = tp = price

        return TradeSignal(
            signal=signal,
            symbol=symbol,
            price=price,
            stop_loss=round(sl, 5),
            take_profit=round(tp, 5),
            strength=round(strength, 3),
            reason=reason,
            timestamp=df.index[-1],
        )


# ─── Moving Average Crossover ──────────────────────────────────────────────────

class MACrossoverStrategy(BaseStrategy):
    """Semnal la încrucișarea EMA rapidă / EMA lentă."""

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        df = compute_indicators(df, self.cfg)
        if len(df) < 2:
            return self._make_signal(Signal.HOLD, df, symbol, 0.0, "date insuficiente")

        prev, curr = df.iloc[-2], df.iloc[-1]
        if prev["ma_fast"] <= prev["ma_slow"] and curr["ma_fast"] > curr["ma_slow"]:
            return self._make_signal(Signal.BUY, df, symbol, 0.7, "MA crossover bullish")
        if prev["ma_fast"] >= prev["ma_slow"] and curr["ma_fast"] < curr["ma_slow"]:
            return self._make_signal(Signal.SELL, df, symbol, 0.7, "MA crossover bearish")
        return self._make_signal(Signal.HOLD, df, symbol, 0.0, "fara crossover")


# ─── RSI ───────────────────────────────────────────────────────────────────────

class RSIStrategy(BaseStrategy):
    """Cumpără la supravânzare, vinde la supracumpărare."""

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        df = compute_indicators(df, self.cfg)
        curr = df.iloc[-1]
        rsi_val = curr["rsi"]
        oversold = self.cfg.get("rsi_oversold", 30)
        overbought = self.cfg.get("rsi_overbought", 70)

        if rsi_val < oversold:
            strength = (oversold - rsi_val) / oversold
            return self._make_signal(Signal.BUY, df, symbol, min(strength, 1.0),
                                     f"RSI supravândut ({rsi_val:.1f})")
        if rsi_val > overbought:
            strength = (rsi_val - overbought) / (100 - overbought)
            return self._make_signal(Signal.SELL, df, symbol, min(strength, 1.0),
                                     f"RSI supracumpărat ({rsi_val:.1f})")
        return self._make_signal(Signal.HOLD, df, symbol, 0.0,
                                 f"RSI neutru ({rsi_val:.1f})")


# ─── MACD ──────────────────────────────────────────────────────────────────────

class MACDStrategy(BaseStrategy):
    """Semnal la crossover-ul liniei MACD cu linia de semnal."""

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        df = compute_indicators(df, self.cfg)
        if len(df) < 2:
            return self._make_signal(Signal.HOLD, df, symbol, 0.0, "date insuficiente")

        prev, curr = df.iloc[-2], df.iloc[-1]
        if prev["macd"] <= prev["macd_signal"] and curr["macd"] > curr["macd_signal"]:
            strength = min(abs(curr["macd_hist"]) / (abs(curr["macd"]) + 1e-9), 1.0)
            return self._make_signal(Signal.BUY, df, symbol, 0.6 + 0.4 * strength,
                                     "MACD crossover bullish")
        if prev["macd"] >= prev["macd_signal"] and curr["macd"] < curr["macd_signal"]:
            strength = min(abs(curr["macd_hist"]) / (abs(curr["macd"]) + 1e-9), 1.0)
            return self._make_signal(Signal.SELL, df, symbol, 0.6 + 0.4 * strength,
                                     "MACD crossover bearish")
        return self._make_signal(Signal.HOLD, df, symbol, 0.0, "MACD fara crossover")


# ─── Bollinger Bands ───────────────────────────────────────────────────────────

class BollingerStrategy(BaseStrategy):
    """Tranzacționare pe revenire la banda Bollinger."""

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        df = compute_indicators(df, self.cfg)
        curr = df.iloc[-1]
        pct_b = curr["bb_pct_b"]

        if pct_b < 0.05:
            strength = 1.0 - pct_b / 0.05
            return self._make_signal(Signal.BUY, df, symbol, min(strength, 1.0),
                                     f"Preț sub BB inferioară (%B={pct_b:.2f})")
        if pct_b > 0.95:
            strength = (pct_b - 0.95) / 0.05
            return self._make_signal(Signal.SELL, df, symbol, min(strength, 1.0),
                                     f"Preț peste BB superioară (%B={pct_b:.2f})")
        return self._make_signal(Signal.HOLD, df, symbol, 0.0,
                                 f"Preț în interval BB (%B={pct_b:.2f})")


# ─── Strategie combinată (voting) ──────────────────────────────────────────────

class CombinedStrategy(BaseStrategy):
    """Confirmă semnalul prin vot majoritar între mai multe strategii."""

    MIN_CONFIRMATIONS = 2

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self._strategies = [
            MACrossoverStrategy(cfg),
            RSIStrategy(cfg),
            MACDStrategy(cfg),
            BollingerStrategy(cfg),
        ]

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> TradeSignal:
        df = compute_indicators(df, self.cfg)
        signals = [s.generate_signal(df, symbol) for s in self._strategies]

        buy_votes = [s for s in signals if s.signal == Signal.BUY]
        sell_votes = [s for s in signals if s.signal == Signal.SELL]

        if len(buy_votes) >= self.MIN_CONFIRMATIONS:
            avg_strength = sum(s.strength for s in buy_votes) / len(buy_votes)
            reasons = " | ".join(s.reason for s in buy_votes)
            return self._make_signal(Signal.BUY, df, symbol, avg_strength,
                                     f"[{len(buy_votes)}/4 confirmări] {reasons}")

        if len(sell_votes) >= self.MIN_CONFIRMATIONS:
            avg_strength = sum(s.strength for s in sell_votes) / len(sell_votes)
            reasons = " | ".join(s.reason for s in sell_votes)
            return self._make_signal(Signal.SELL, df, symbol, avg_strength,
                                     f"[{len(sell_votes)}/4 confirmări] {reasons}")

        return self._make_signal(Signal.HOLD, df, symbol, 0.0,
                                 f"BUY:{len(buy_votes)} SELL:{len(sell_votes)} - insuficient")


# ─── Factory ───────────────────────────────────────────────────────────────────

_STRATEGIES = {
    "ma_crossover": MACrossoverStrategy,
    "rsi": RSIStrategy,
    "macd": MACDStrategy,
    "bollinger": BollingerStrategy,
    "combined": CombinedStrategy,
}


def get_strategy(name: str, cfg: dict) -> BaseStrategy:
    cls = _STRATEGIES.get(name)
    if cls is None:
        raise ValueError(f"Strategie necunoscută: {name}. Disponibile: {list(_STRATEGIES)}")
    return cls(cfg)
