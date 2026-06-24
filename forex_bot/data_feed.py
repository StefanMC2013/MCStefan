"""Sursă de date forex: descarcă prețuri OHLCV prin yfinance."""
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Mapare timeframe -> parametri yfinance
_TF_MAP = {
    "1m":  {"interval": "1m",  "period": "7d"},
    "5m":  {"interval": "5m",  "period": "60d"},
    "15m": {"interval": "15m", "period": "60d"},
    "30m": {"interval": "30m", "period": "60d"},
    "1h":  {"interval": "1h",  "period": "730d"},
    "4h":  {"interval": "4h",  "period": "730d"},
    "1d":  {"interval": "1d",  "period": "5y"},
}


class DataFeed:
    """Furnizor de date OHLCV pentru perechi forex."""

    def __init__(self, timeframe: str = "1h", history_bars: int = 500):
        if timeframe not in _TF_MAP:
            raise ValueError(f"Timeframe invalid: {timeframe}. Valide: {list(_TF_MAP)}")
        self.timeframe = timeframe
        self.history_bars = history_bars
        self._cache: Dict[str, pd.DataFrame] = {}
        self._last_update: Dict[str, datetime] = {}

    def fetch(self, symbol: str, start: str = None, end: str = None) -> pd.DataFrame:
        """Descarcă date istorice pentru un simbol forex."""
        params = _TF_MAP[self.timeframe].copy()
        kwargs: dict = {"ticker": symbol, "interval": params["interval"]}

        if start:
            kwargs["start"] = start
            if end:
                kwargs["end"] = end
        else:
            kwargs["period"] = params["period"]

        for attempt in range(3):
            try:
                ticker = yf.Ticker(symbol)
                df = ticker.history(**{k: v for k, v in kwargs.items() if k != "ticker"})
                if df.empty:
                    logger.warning(f"Nu s-au primit date pentru {symbol}")
                    return pd.DataFrame()
                df = self._clean(df)
                self._cache[symbol] = df
                self._last_update[symbol] = datetime.utcnow()
                logger.debug(f"{symbol}: {len(df)} bare descărcate")
                return df.tail(self.history_bars)
            except Exception as e:
                logger.warning(f"Eroare fetch {symbol} (tentativa {attempt+1}): {e}")
                time.sleep(2 ** attempt)
        return pd.DataFrame()

    def refresh(self, symbol: str) -> pd.DataFrame:
        """Actualizează ultimele date din cache."""
        return self.fetch(symbol)

    def get_latest_price(self, symbol: str) -> Optional[float]:
        """Returnează ultimul preț close disponibil."""
        df = self._cache.get(symbol)
        if df is None or df.empty:
            df = self.fetch(symbol)
        if df is not None and not df.empty:
            return float(df["close"].iloc[-1])
        return None

    def fetch_multiple(self, symbols: list) -> Dict[str, pd.DataFrame]:
        """Descarcă date pentru mai multe simboluri."""
        result = {}
        for sym in symbols:
            df = self.fetch(sym)
            if not df.empty:
                result[sym] = df
        return result

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        df.index = pd.to_datetime(df.index, utc=True)
        df = df[["open", "high", "low", "close", "volume"]].dropna()
        df = df[~df.index.duplicated(keep="last")]
        df.sort_index(inplace=True)
        return df
