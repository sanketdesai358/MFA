# Yahoo Finance share price

The dashboard uses Yahoo Finance for MFA's latest regular-session USD price by default. The sidebar shows the source and the actual quote timestamp in New York time. Price-to-book metrics and the live thesis summary all use the selected price; quarterly financial inputs are unchanged.

- On load, `market_data.fetch_yahoo_quote` requests five trading days of one-minute data through `yfinance`. It prefers the chart metadata's `regularMarketPrice` and `regularMarketTime`, which include the closing trade. If those are unavailable, it uses the latest valid unadjusted minute close. Dividend-adjusted prices and extended-hours prices are not used.
- Streamlit caches a successful lookup or an unavailable result for five minutes. An app rerun after cache expiry fetches again. The **Refresh price** button clears this cache and checks immediately. This is not a continuously streaming quote and an idle dashboard does not poll in the background. Yahoo quotes may be delayed.
- If Yahoo is unavailable, the app uses the last successful quote in the current browser session. If none exists, it uses `market.price_per_share` and `market.price_as_of` from the selected quarterly YAML as a dated historical fallback. The sidebar displays a warning and the original timestamp, so a fallback is not presented as current.
- Turn off **Use Yahoo Finance price** to enter a **Share-price override ($)**. This makes no Yahoo request, and the summary identifies the value as a manual override.
- `config/2026Q3.yaml` includes a refreshed fallback snapshot of $6.65 as of December 29, 2026 at 16:00:02 EST, verified through Yahoo during implementation. This is a fallback snapshot, not a promise of a current quote on later dates. Older-quarter fallback snapshots retain their original dates.

No API key is required. Install the updated requirements before running the app:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

References: [yfinance history API](https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html), [yfinance project](https://github.com/ranaroussi/yfinance), [MFA on Yahoo Finance](https://finance.yahoo.com/quote/MFA/).
