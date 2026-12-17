# NSE 52-Week Strategy Lab

Backtests and screens three rule sets on Nifty 200 / Nifty 500 stocks, judged against your targets
(≥ 25% CAGR after Indian tax, worst drawdown ≤ 25%):

| | Entry | Exit |
|---|---|---|
| **A** | Near 52-week low + not broken + rebound started | 18% stop; trailing 8% once near 52-week high; 400-day time stop |
| **B1** | Near 52-week high, uptrend, ranked by 6-month momentum | −5% stop / +5% target |
| **B2** | Same as B1 | −10% stop; 12% trailing once up 5% |

## Run it (on your laptop, needs internet)

```bash
cd nse_strategy_lab
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads ~20 years of prices for ~500 stocks from Yahoo Finance (a few minutes) and caches them in
`data/prices.parquet`. After that it loads in seconds. Use **Re-download data** in the sidebar to refresh.

If the Nifty constituent download fails (niftyindices.com sometimes blocks scripts), download
`ind_nifty200list.csv` and `ind_nifty500list.csv` from niftyindices.com in your browser and save them in `data/`
as `nifty_200.csv` and `nifty_500.csv`.

Try **Demo (simulated prices)** in the sidebar first if you just want to check the app runs; demo numbers are meaningless.

## Tabs

* **Backtest** - pass/fail per strategy, equity and drawdown charts, yearly returns, every trade (CSV export).
  All thresholds are editable in the sidebar under *Rules: A / B1 / B2* and *Costs & tax*.
* **Today's screener** - stocks passing the price rules at the latest close, plus a fundamentals check
  (ROE > 12%, D/E < 1, positive operating cash flow) and Screener.in links.
* **GTT planner** - enter holdings, get today's stop-loss level (including trailing), and days left to LTCG.
  Works with any broker: if its GTT/GTD order can't trail, raise your stop-loss order to *Stop level today*.

## Costs modelled

HDFC Securities delivery brokerage: 0.3% of trade value, minimum ₹25 per order; ₹0.05 per share for stocks under ₹10.
Plus GST 18% (on brokerage + exchange fees), STT 0.1% each side, stamp duty 0.015% on buys, NSE/SEBI fees,
₹20 DP charge per sell (check your plan) and 0.1% slippage each side. All editable in the sidebar.
A ₹65,000 round trip costs about ₹625 (~1%).

## Files

* `engine.py` - indicators, entry rules, exit logic, Indian tax book, metrics (no internet needed)
* `data.py` - NSE constituent lists + Yahoo prices with local cache
* `app.py` - Streamlit UI
* `synthetic.py` - simulated prices for Demo mode
* `tests/smoke_app.py` - headless app test in Demo mode

## Read before trusting a result

* **Survivorship bias:** today's index members are used for all years. Stocks that collapsed and left the index
  are missing, which flatters strategy A in particular. Treat A's result as an upper bound.
* **No historical fundamentals:** the backtest's "health" check is price-based. The ROE/debt filters only apply in the live screener.
* **Tax:** current Indian rates are applied to all years; US tax and the DTAA credit aren't modelled.
* Yahoo data for Indian stocks has occasional gaps and bad prints. Spot-check odd trades against NSE charts.
* This is a research tool, not investment advice.
