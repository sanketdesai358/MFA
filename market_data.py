"""Latest regular-session Yahoo Finance price with a source timestamp."""
from dataclasses import dataclass
from datetime import datetime, timezone
import math

import pandas as pd
import yfinance as yf


class QuoteUnavailable(Exception):
    """Yahoo did not return a usable, timestamped USD price."""


@dataclass(frozen=True)
class MarketQuote:
    price: float
    as_of: str
    kind: str = "regular-session quote"

    def timestamp_label(self) -> str:
        stamp = pd.Timestamp(self.as_of).tz_convert("America/New_York")
        return stamp.strftime("%Y-%m-%d %H:%M:%S %Z")


def _quote(price, stamp, kind: str) -> MarketQuote:
    value = float(price)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid price")
    if isinstance(stamp, (int, float)):
        timestamp = pd.Timestamp(stamp, unit="s", tz="UTC")
    else:
        timestamp = pd.Timestamp(stamp)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("Quote timestamp must include a timezone")
    if timestamp > pd.Timestamp(datetime.now(timezone.utc)) + pd.Timedelta(minutes=5):
        raise ValueError("Quote timestamp is in the future")
    return MarketQuote(value, timestamp.tz_convert("UTC").isoformat(), kind)


def fetch_yahoo_quote(symbol: str = "MFA") -> MarketQuote:
    """Fetch a regular-session quote; use an unadjusted minute bar if needed.

    Five trading days cover weekends and market holidays. The chart metadata
    includes the last regular trade and timestamp, including the closing auction.
    This also works outside trading hours; after-hours prices are not mixed in.
    """
    try:
        ticker = yf.Ticker(symbol)
        history = ticker.history(period="5d", interval="1m", prepost=False,
                                 auto_adjust=False, actions=False, timeout=8)
        try:
            metadata = ticker.get_history_metadata()
        except Exception:
            metadata = {}
        if metadata.get("symbol", symbol).upper() != symbol.upper():
            raise QuoteUnavailable("Yahoo returned a different ticker")
        if metadata.get("currency", "USD") != "USD":
            raise QuoteUnavailable("Yahoo returned a non-USD price")
        try:
            return _quote(metadata["regularMarketPrice"], metadata["regularMarketTime"],
                          "regular-session quote")
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        if history is None or history.empty or "Close" not in history:
            raise QuoteUnavailable("Yahoo returned no recent prices")
        close = pd.to_numeric(history["Close"], errors="coerce")
        close = close[close.map(lambda x: math.isfinite(x) and x > 0)].sort_index()
        if close.empty:
            raise QuoteUnavailable("Yahoo returned no usable recent prices")
        return _quote(close.iloc[-1], close.index[-1], "regular-session 1-minute close")
    except QuoteUnavailable:
        raise
    except Exception as exc:
        raise QuoteUnavailable("Yahoo Finance price lookup failed") from exc
