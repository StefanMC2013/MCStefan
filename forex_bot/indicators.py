"""Indicatori tehnici calculați pe DataFrame-uri OHLCV."""
import numpy as np
import pandas as pd


# ─── Moving Averages ───────────────────────────────────────────────────────────

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def wma(series: pd.Series, period: int) -> pd.Series:
    weights = np.arange(1, period + 1)
    return series.rolling(period).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


# ─── RSI ───────────────────────────────────────────────────────────────────────

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


# ─── MACD ──────────────────────────────────────────────────────────────────────

def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


# ─── Bollinger Bands ───────────────────────────────────────────────────────────

def bollinger_bands(series: pd.Series, period: int = 20, std: float = 2.0):
    mid = sma(series, period)
    std_dev = series.rolling(window=period).std()
    upper = mid + std * std_dev
    lower = mid - std * std_dev
    return upper, mid, lower


def bb_percent_b(series: pd.Series, period: int = 20, std: float = 2.0) -> pd.Series:
    upper, mid, lower = bollinger_bands(series, period, std)
    return (series - lower) / (upper - lower).replace(0, np.nan)


# ─── ATR ───────────────────────────────────────────────────────────────────────

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


# ─── Stochastic ────────────────────────────────────────────────────────────────

def stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3):
    lowest_low = df["low"].rolling(k_period).min()
    highest_high = df["high"].rolling(k_period).max()
    k = 100 * (df["close"] - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    d = sma(k, d_period)
    return k, d


# ─── Support / Resistance ──────────────────────────────────────────────────────

def pivot_points(df: pd.DataFrame) -> pd.DataFrame:
    """Classic pivot points din bara anterioară."""
    prev = df.shift(1)
    pp = (prev["high"] + prev["low"] + prev["close"]) / 3
    r1 = 2 * pp - prev["low"]
    s1 = 2 * pp - prev["high"]
    r2 = pp + (prev["high"] - prev["low"])
    s2 = pp - (prev["high"] - prev["low"])
    return pd.DataFrame({"PP": pp, "R1": r1, "S1": s1, "R2": r2, "S2": s2})


# ─── Compute all indicators on DataFrame ───────────────────────────────────────

def compute_indicators(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Adaugă toți indicatorii la DataFrame-ul OHLCV."""
    d = df.copy()
    close = d["close"]

    # Moving averages
    d["ma_fast"] = ema(close, cfg.get("ma_fast", 9))
    d["ma_slow"] = ema(close, cfg.get("ma_slow", 21))
    d["ma_signal"] = ema(close, cfg.get("ma_signal", 5))

    # RSI
    d["rsi"] = rsi(close, cfg.get("rsi_period", 14))

    # MACD
    d["macd"], d["macd_signal"], d["macd_hist"] = macd(
        close,
        cfg.get("macd_fast", 12),
        cfg.get("macd_slow", 26),
        cfg.get("macd_signal", 9),
    )

    # Bollinger Bands
    d["bb_upper"], d["bb_mid"], d["bb_lower"] = bollinger_bands(
        close, cfg.get("bb_period", 20), cfg.get("bb_std", 2.0)
    )
    d["bb_pct_b"] = bb_percent_b(close, cfg.get("bb_period", 20), cfg.get("bb_std", 2.0))

    # ATR
    d["atr"] = atr(d, cfg.get("atr_period", 14))

    # Stochastic
    d["stoch_k"], d["stoch_d"] = stochastic(d)

    return d.dropna()
