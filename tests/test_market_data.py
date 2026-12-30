"""Yahoo quote semantics and failure handling without network dependencies."""
import unittest
from unittest.mock import patch

import pandas as pd

from market_data import QuoteUnavailable, fetch_yahoo_quote


class MarketDataTests(unittest.TestCase):
    def history(self, prices=(6.60, 6.64)):
        return pd.DataFrame({"Close": prices, "Adj Close": [1.0] * len(prices)},
                            index=pd.date_range("2026-12-28 15:58", periods=len(prices),
                                                freq="min", tz="America/New_York"))

    @patch("market_data.yf.Ticker")
    def test_prefers_timestamped_regular_quote_to_last_minute(self, factory):
        ticker = factory.return_value
        ticker.history.return_value = self.history()
        ticker.get_history_metadata.return_value = {
            "symbol": "MFA", "currency": "USD", "regularMarketPrice": 6.65,
            "regularMarketTime": pd.Timestamp("2026-12-28 16:00:02-05:00"),
        }
        quote = fetch_yahoo_quote()
        self.assertEqual(quote.price, 6.65)
        self.assertEqual(quote.timestamp_label(), "2026-12-28 16:00:02 EST")
        ticker.history.assert_called_once_with(period="5d", interval="1m", prepost=False,
                                                auto_adjust=False, actions=False, timeout=8)

    @patch("market_data.yf.Ticker")
    def test_missing_metadata_uses_raw_minute_close(self, factory):
        ticker = factory.return_value
        ticker.history.return_value = self.history((6.64, float("nan"), -1.0))
        ticker.get_history_metadata.side_effect = RuntimeError("No metadata")
        quote = fetch_yahoo_quote()
        self.assertEqual(quote.price, 6.64)
        self.assertEqual(quote.kind, "regular-session 1-minute close")
        self.assertIn("15:58:00 EST", quote.timestamp_label())

    @patch("market_data.yf.Ticker")
    def test_empty_prices_raise_unavailable(self, factory):
        factory.return_value.history.return_value = pd.DataFrame()
        factory.return_value.get_history_metadata.return_value = {}
        with self.assertRaises(QuoteUnavailable):
            fetch_yahoo_quote()

    @patch("market_data.yf.Ticker")
    def test_provider_error_raises_unavailable(self, factory):
        factory.return_value.history.side_effect = TimeoutError("Network unavailable")
        with self.assertRaises(QuoteUnavailable):
            fetch_yahoo_quote()

    @patch("market_data.yf.Ticker")
    def test_wrong_currency_is_rejected(self, factory):
        factory.return_value.history.return_value = self.history()
        factory.return_value.get_history_metadata.return_value = {"currency": "EUR"}
        with self.assertRaises(QuoteUnavailable):
            fetch_yahoo_quote()

    @patch("market_data.yf.Ticker")
    def test_timestamp_without_timezone_is_rejected(self, factory):
        factory.return_value.history.return_value = pd.DataFrame(
            {"Close": [6.64]}, index=pd.DatetimeIndex(["2026-12-28 16:00"]))
        factory.return_value.get_history_metadata.return_value = {}
        with self.assertRaises(QuoteUnavailable):
            fetch_yahoo_quote()


if __name__ == "__main__":
    unittest.main()
