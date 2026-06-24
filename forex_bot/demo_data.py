"""Generator de date OHLCV sintetice pentru demo și testare unitară."""
import numpy as np
import pandas as pd


def generate_forex_data(
    symbol: str = "EURUSD=X",
    start: str = "2024-01-01",
    end: str = "2025-01-01",
    timeframe: str = "1h",
    seed: int = 42,
) -> pd.DataFrame:
    """Generează prețuri forex realiste folosind Geometric Brownian Motion."""
    rng = np.random.default_rng(seed)
    freq_map = {"1m": "1min", "5m": "5min", "15m": "15min",
                "30m": "30min", "1h": "1h", "4h": "4h", "1d": "1D"}
    freq = freq_map.get(timeframe, "1h")

    idx = pd.date_range(start=start, end=end, freq=freq, tz="UTC")
    n = len(idx)
    if n == 0:
        return pd.DataFrame()

    # Parametri GBM pentru EUR/USD
    S0, mu, sigma = 1.0850, 0.0, 0.008
    dt = 1 / (252 * 24) if timeframe == "1h" else 1 / 252

    # Drift cu ciclu săptămânal și trend subtil
    noise = rng.standard_normal(n)
    trend = np.linspace(0, 0.02, n)                   # trend ușor bullish
    weekly = 0.003 * np.sin(2 * np.pi * np.arange(n) / (5 * 24))
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * noise
    prices = S0 * np.exp(np.cumsum(log_returns) + trend + weekly)

    # Construim OHLCV
    bar_vol = sigma * np.sqrt(dt)
    high = prices * (1 + abs(rng.normal(0, bar_vol * 0.5, n)))
    low = prices * (1 - abs(rng.normal(0, bar_vol * 0.5, n)))
    open_ = np.roll(prices, 1)
    open_[0] = prices[0]
    volume = rng.uniform(500_000, 2_000_000, n)

    return pd.DataFrame({
        "open": np.round(open_, 5),
        "high": np.round(high, 5),
        "low": np.round(low, 5),
        "close": np.round(prices, 5),
        "volume": volume.astype(int),
    }, index=idx)
