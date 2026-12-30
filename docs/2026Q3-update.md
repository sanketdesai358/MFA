# Q3 2026 input refresh

The dashboard, validator and model benchmark now default to September 30, 2026 financials, released November 4, 2026. Q1 and Q2 configurations remain available using the explicit `--config` argument.

Sources:

- [MFA Q3 2026 Form 10-Q](https://www.mfafinancial.com/sec-filings/all-sec-filings/content/0001055160-26-000023/mfa-20260930.htm)
- [November 4 earnings release](https://www.mfafinancial.com/news-events/press-releases/detail/370/mfa-financial-inc-announces-third-quarter-2026-financial-results)

## Filing references

| Configuration section | Filing location | Basis |
| --- | --- | --- |
| Balance sheet | Consolidated Balance Sheets, p. 3 | $ thousands, shares in thousands; preferred stock uses liquidation preference |
| Loan characteristics and aging | Note 3, p. 19 | September 30 LTV, FICO, rounded 60+ DPD rates and exact UPB aging buckets |
| Asset allocation | Information About Our Assets, p. 65 | Seven segments, $ millions; financing and unsettled payables entered as positive deductions |
| Net interest spread | Components of net interest spread, p. 73 | Q3 quarterly yields, funding costs and swap carry, converted to decimal rates |
| Book value bridge | GAAP to Economic Book Value reconciliation, p. 84 | GAAP common equity $1,123.7mm minus $23.2mm loan fair-value adjustment plus $55.9mm debt fair-value adjustment = $1,156.4mm economic common equity |
| Rate sensitivity | Item 3, Interest Rate Risk, p. 89 | Reported +/-50 and +/-100bps changes, duration and convexity |
| Available securities | Item 3, Liquidity Risk, p. 91 | $241.2mm of unencumbered Agency MBS |

## Changes from Q2

| Measure | Q2 | Q3 |
| --- | ---: | ---: |
| Reported GAAP BVPS | $12.71 | $11.12 |
| Reported economic BVPS | $13.20 | $11.44 |
| Stockholders' equity, $mm | 1,776.088 | 1,615.709 |
| Unrestricted cash, $mm | 141.193 | 119.548 |
| Unencumbered Agency MBS, $mm | 294.1 | 241.2 |
| Available liquidity at the default 15% securities haircut, $mm | 391.178 | 324.568 |
| Multifamily transitional WA LTV | 90% | 95% |
| Multifamily transitional 60+ delinquency | 24.4% | 23.7% |

## Reconciliation and modeling notes

- Q3 adds a $10mm net payable for unsettled Agency MBS transactions. It is stored separately as `unsettled_payable_mm`, with a corresponding allocation total. The validator checks this column and every allocation row's assets minus financing minus unsettled payable against allocated equity. The payable is not interest-bearing financing and is not added to repo margin-call exposure. It is already reflected in reported equity; it is not deducted a second time from the equity baseline. The existing liquidity method continues to use reported unrestricted cash plus haircut unencumbered securities and does not introduce a separate settlement cash-flow forecast.
- Allocation assets total $13,146mm, financing totals $11,520mm, the unsettled payable is $10mm, and allocated equity is $1,616mm. Allocation assets are net of certain other liabilities; consolidated balance-sheet assets are $13,541.288mm.
- The securities-only liquidity method excludes $207.318mm of restricted cash and the separately disclosed $33.9mm of unencumbered whole loans. The allocation footnote's $54.4mm of other securities is not presumed unencumbered.
- Duration bucket sizes retain the prior allocation-table proxy method: five credit segments $8,638mm, Agency MBS $3,923mm and Other net $585mm. This is not an exact reconstruction of MFA's proprietary duration model.
- The approximate NPV base is $14,100mm, implied by rounded published percentages. All four NPV percentage changes round to their disclosed values with this base. The fitted quadratic reproduces all published dollar anchors within $0.32 thousand, which rounds to the reported $1,000 precision. Scenarios outside +/-100bps, including +200bps, remain extrapolations.
- Business-purpose net yield uses the Q3 10-Q's current-quarter 7.50% disclosure. Prior-quarter configurations retain their originally entered disclosures; Q3 comparative-column revisions are not retroactively applied to them.
- Simulation assumptions, the original March thesis and the original Word document remain unchanged. The live summary and charts use Q3; the March narrative remains explicitly historical.
- A subsequent update added automatic Yahoo Finance prices and refreshed the dated fallback snapshot. See [market price behavior](market-price.md) for sources, caching and the manual override.

## Run and verify

```powershell
python validate.py
python model.py
python -m unittest discover -s tests
streamlit run app.py
```

To use the previous quarter:

```powershell
streamlit run app.py -- --config config/2026Q2.yaml
```
