"""
NSE 52-Week Strategy Lab
Run:  streamlit run app.py
"""
from __future__ import annotations

import copy
from dataclasses import fields
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine as E

st.set_page_config(page_title="NSE 52-Week Strategy Lab", layout="wide")

# Fixed colour per strategy (never re-assigned by rank)
COLORS = {"A": "#257de0", "B1": "#f47230", "B2": "#00b894", "C": "#6a4ce2", "CF": "#ee7fac",
          "Benchmark": "#8a8a8a"}
LABELS = {
    "A": "A · Buy near 52w low (health + rebound), trail near 52w high",
    "B1": "B1 · Buy near 52w high, −5% stop / +5% target",
    "B2": "B2 · Buy near 52w high, −10% stop, trailing GTT after +5%",
    "C": "C · Momentum: top 10 by risk-adjusted 6m+12m return, rebalance quarterly",
    "CF": "CF · Momentum + market filter: cash when Nifty < 200-day avg, rebalance half-yearly",
}

# ---------------------------------------------------------------- data
@st.cache_resource(show_spinner=False)
def get_panel(source: str, include_500: bool, start: str, bench: str, _refresh_token: int = 0):
    if source == "Demo (simulated prices)":
        from synthetic import make_panel
        return E.compute_indicators(make_panel()), pd.DataFrame()
    import data as D
    if source.startswith("Yahoo") and not (D.DATA_DIR / "prices.parquet").exists():
        D.fetch_published_cache()   # use the copy the daily GitHub Action published, if configured
    uni = D.universe(include_500=include_500)
    bar = st.progress(0.0, text="Downloading NSE prices (first run only, a few minutes)…")
    cb = lambda f: bar.progress(f, text=f"Downloading prices… {f:.0%}")
    if source.startswith("Zerodha"):
        wide = D.load_prices_kite(uni.Symbol.tolist(), start=start, progress_cb=cb)
    else:
        wide = D.load_prices(uni.Symbol.tolist(), start=start, refresh=bool(_refresh_token), progress_cb=cb)
    bar.empty()
    mkt = D.load_benchmark(bench, start=start, refresh=bool(_refresh_token))
    idx = wide["close"].index
    p = E.Panel(open=wide["open"], high=wide["high"], low=wide["low"], close=wide["close"],
                volume=wide["volume"], market=mkt.reindex(idx).ffill())
    st.session_state["clean_report"] = E.clean_panel(p)
    return E.compute_indicators(p), uni


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
source = st.sidebar.radio("Data", ["Yahoo Finance (free)", "Zerodha Kite Connect (₹500/month)",
                                  "Demo (simulated prices)"],
                          help="Zerodha needs KITE_API_KEY and a fresh KITE_ACCESS_TOKEN in the app's secrets. "
                               "Demo mode only checks that the app works; its results mean nothing.")
include_500 = st.sidebar.checkbox("Include Nifty 500 (not just Nifty 200)", value=True)
start = st.sidebar.date_input("Data from", date(2006, 1, 1)).isoformat()
bench = st.sidebar.selectbox("Benchmark", ["NIFTY 50", "NIFTY 500"])
capital = st.sidebar.number_input("Starting capital (₹)", 100_000, 100_000_000, 700_000, step=50_000)
target = st.sidebar.slider("Target CAGR after tax", 0.05, 0.60, 0.25, 0.01, format="%.2f")
dd_limit = st.sidebar.slider("Max drawdown you can sit through", 0.05, 0.60, 0.25, 0.01, format="%.2f")
if "refresh" not in st.session_state:
    st.session_state.refresh = 0
if st.sidebar.button("Re-download data"):
    st.session_state.refresh += 1

try:
    panel, uni = get_panel(source, include_500, start, bench, st.session_state.refresh)
except Exception as e:
    st.error(f"Couldn't load data: {e}")
    st.stop()

if "clean_report" in st.session_state and not source.startswith("Demo"):
    r_ = st.session_state["clean_report"]
    st.sidebar.caption(f"Data cleaning: {r_['bad_prints_removed']} bad prices removed, "
                       f"{r_['series_breaks']} unadjusted splits/relistings cut, {r_['dates_dropped']} stray dates dropped.")
if source.startswith("Demo"):
    st.warning("DEMO MODE - simulated prices. Use this only to check the app works; the numbers say nothing about real stocks.")

# ---------------------------------------------------------------- strategy editors
def param_editor(name: str) -> E.StrategyParams:
    sp = E.preset(name)
    with st.sidebar.expander(f"Rules: {name}"):
        sp.max_positions = st.number_input("Max positions", 3, 30, sp.max_positions, key=f"{name}mp")
        sp.min_turnover_cr = st.number_input("Min daily traded value (₹ cr)", 0.0, 500.0, sp.min_turnover_cr, key=f"{name}to")
        if sp.kind == "low":
            sp.low_band = st.slider("Entry: within X of 52w low", 0.02, 0.30, sp.low_band, 0.01, key=f"{name}lb")
            sp.max_fall_from_high = st.slider("Skip if fallen more than X from 52w high", 0.2, 0.9, sp.max_fall_from_high, 0.05, key=f"{name}mf")
            sp.max_underperf_vs_mkt = st.slider("Skip if 6m return trails market by more than", 0.05, 0.8, sp.max_underperf_vs_mkt, 0.05, key=f"{name}up")
            sp.require_rebound = st.checkbox("Require rebound (close > 20DMA, no new low in 10 days)", sp.require_rebound, key=f"{name}rb")
        elif sp.kind == "momentum":
            sp.rebalance_months = st.selectbox("Rebalance every (months)", [1, 3, 6, 12],
                                               [1, 3, 6, 12].index(sp.rebalance_months), key=f"{name}rm")
            sp.exit_rank = st.number_input("At rebalance, sell if rank falls below", 5, 200, sp.exit_rank, key=f"{name}er")
            sp.market_filter = st.checkbox("Market filter (cash when benchmark < 200-day average)",
                                           sp.market_filter, key=f"{name}mfl")
        else:
            sp.high_band = st.slider("Entry: within X of 52w high", 0.01, 0.15, sp.high_band, 0.01, key=f"{name}hb")
            sp.require_uptrend = st.checkbox("Require uptrend (close > 50DMA > 200DMA)", sp.require_uptrend, key=f"{name}ut")
        if sp.kind != "momentum":
            sp.stop_loss = st.slider("Stop-loss below entry", 0.02, 0.40, sp.stop_loss, 0.01, key=f"{name}sl")
        if sp.take_profit is not None:
            sp.take_profit = st.slider("Fixed profit target", 0.02, 0.50, sp.take_profit, 0.01, key=f"{name}tp")
        if sp.trail_activate != "none":
            sp.trail_pct = st.slider("Trailing stop distance", 0.03, 0.30, sp.trail_pct, 0.01, key=f"{name}tr")
        if sp.max_hold_days:
            sp.max_hold_days = st.number_input("Time stop (days)", 30, 2000, sp.max_hold_days, key=f"{name}th")
    return sp


st.sidebar.markdown("---")
picked = st.sidebar.multiselect("Strategies to compare", ["A", "B1", "B2", "C", "CF"], ["A", "B2", "C", "CF"])
params = {n: param_editor(n) for n in picked}

with st.sidebar.expander("Costs (your HDFC Securities plan)"):
    bpct = st.number_input("Brokerage, % of trade value", 0.0, 2.0, 0.30, 0.01) / 100
    bmin = st.number_input("Minimum brokerage per order (₹)", 0.0, 500.0, 25.0)
    blow = st.number_input("Per-share brokerage for stocks under ₹10 (₹)", 0.0, 1.0, 0.05, 0.01)
    dp = st.number_input("DP charge per scrip sold (₹)", 0.0, 200.0, 20.0)
    slp = st.number_input("Slippage, % per side", 0.0, 1.0, 0.10) / 100
    for sp in params.values():
        sp.brokerage_pct, sp.brokerage_min, sp.brokerage_per_share_low = bpct, bmin, blow
        sp.dp_per_sell, sp.slippage_pct = dp, slp
    _ex = E.cost_breakdown(65_000, 500, next(iter(params.values()), E.preset("A")))
    st.caption(f"Example: buying and later selling ₹65,000 of a ₹500 stock costs about "
               f"₹{_ex['round_trip']:,.0f} ({_ex['round_trip_pct']:.2%}) before slippage - "
               "brokerage, GST, STT, stamp duty, exchange and DP charges.")

st.title("NSE 52-Week Strategy Lab")
tab_bt, tab_scr, tab_gtt, tab_dq, tab_help = st.tabs(
    ["Backtest", "Today's screener", "GTT planner", "Data check", "How it works"])

# ---------------------------------------------------------------- backtest
@st.cache_data(show_spinner=False)
def _run(_panel, key, sp_dict, capital):
    sp = E.StrategyParams(**sp_dict)
    r = E.run_backtest(_panel, sp, capital=capital)
    sp0 = E.StrategyParams(**{**sp_dict, "apply_tax": False})
    r0 = E.run_backtest(_panel, sp0, capital=capital)
    return r, r0


with tab_bt:
    if not params:
        st.info("Pick at least one strategy in the sidebar.")
    elif st.button("Run backtest", type="primary") or st.session_state.get("ran"):
        st.session_state.ran = True
        results, rows = {}, []
        key = (source, include_500, start, bench, st.session_state.refresh)
        with st.spinner("Running…"):
            for n, sp in params.items():
                r, r0 = _run(panel, key, sp.to_dict(), capital)
                results[n] = r
                rows.append(E.summarize(r, panel.market, target, dd_limit, res_pretax=r0))
        summ = pd.DataFrame(rows).set_index("Strategy")

        # verdict cards
        cols = st.columns(len(summ))
        for c, (n, row) in zip(cols, summ.iterrows()):
            with c:
                st.markdown(f"**{LABELS[n]}**")
                st.metric("CAGR after tax", f"{row['CAGR after tax']:.1%}",
                          f"{row['CAGR after tax'] - row['Benchmark CAGR (after tax)']:+.1%} vs benchmark")
                st.metric("Worst drawdown", f"{row['Max drawdown']:.1%}")
                verdict = "✅ PASS - meets both targets" if row["PASS"] else (
                    "❌ FAIL - " + " & ".join(
                        [x for x, ok in [(f"CAGR < {target:.0%}", row["Meets CAGR target"]),
                                         (f"drawdown > {dd_limit:.0%}", row["Meets max drawdown limit"])] if not ok]))
                st.markdown(verdict)

        # equity curves
        fig = go.Figure()
        first = next(iter(results.values()))["equity"].index[0]
        m = panel.market.loc[first:]
        fig.add_trace(go.Scatter(x=m.index, y=capital * m / m.iloc[0], name=f"Benchmark ({bench})",
                                 line=dict(color=COLORS["Benchmark"], width=2, dash="dot")))
        for n, r in results.items():
            eq = r["equity"]["equity"]
            fig.add_trace(go.Scatter(x=eq.index, y=eq, name=n, line=dict(color=COLORS[n], width=2)))
        fig.update_layout(title="Portfolio value (₹, after tax paid each year)", yaxis_type="log",
                          hovermode="x unified", height=460, margin=dict(t=50, b=30),
                          legend=dict(orientation="h", y=-0.12), yaxis_tickformat=",.0f")
        st.plotly_chart(fig, width="stretch")

        fig2 = go.Figure()
        for n, r in results.items():
            eq = r["equity"]["equity"]
            dd = eq / eq.cummax() - 1
            fig2.add_trace(go.Scatter(x=dd.index, y=dd, name=n, line=dict(color=COLORS[n], width=2)))
        fig2.add_hline(y=-dd_limit, line=dict(color="#666", width=1, dash="dash"),
                       annotation_text=f"your limit −{dd_limit:.0%}")
        fig2.update_layout(title="Drawdown from peak", hovermode="x unified", height=320,
                           yaxis_tickformat=".0%", margin=dict(t=50, b=30), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig2, width="stretch")

        st.subheader("Full comparison")
        fmt = summ.T.copy()
        pct = ["CAGR pre-tax", "CAGR after tax", "Max drawdown", "Benchmark CAGR (after tax)",
               "Benchmark max drawdown", "% of 3y windows beating benchmark", "Win rate", "Avg win %",
               "Avg loss %", "% trades long-term", "Time invested %"]
        money = ["Final value (pre-tax)", "Final value (after tax)", "Total tax paid"]
        for r_ in fmt.index:
            for c_ in fmt.columns:
                v = fmt.at[r_, c_]
                if r_ in pct and pd.notna(v):
                    fmt.at[r_, c_] = f"{v:.1%}"
                elif r_ in money:
                    fmt.at[r_, c_] = f"₹{v:,.0f}"
                elif r_ == "Avg hold (days)" and pd.notna(v):
                    fmt.at[r_, c_] = f"{v:.0f}"
        st.dataframe(fmt.astype(str), width="stretch")

        st.subheader("Calendar-year returns")
        yr = pd.DataFrame({n: r["equity"]["equity"].resample("YE").last().pct_change()
                           for n, r in results.items()})
        mk = panel.market.resample("YE").last().pct_change()
        yr["Benchmark"] = mk.reindex(yr.index)
        yr.index = yr.index.year
        st.dataframe(yr.dropna(how="all").style.format("{:.1%}"), width="stretch")

        st.subheader("Trades")
        n_sel = st.selectbox("Strategy", list(results))
        t = results[n_sel]["trades"]
        if len(t):
            st.dataframe(t.sort_values("exit_date", ascending=False).style.format(
                {"entry": "{:.2f}", "exit": "{:.2f}", "pnl": "₹{:,.0f}", "ret": "{:.1%}"}),
                width="stretch", height=360)
            st.download_button("Download trades CSV", t.to_csv(index=False), f"trades_{n_sel}.csv")
        st.caption("Caveats: uses today's index members for the whole history (survivorship bias - "
                   "flatters results); fundamentals aren't available historically, so the backtest's "
                   "'health' check uses price-based proxies; current tax rates applied to all years.")

# ---------------------------------------------------------------- screener
with tab_scr:
    n_s = st.selectbox("Strategy rules to screen with", list(params) or ["A"], key="scr")
    sp = params.get(n_s, E.preset(n_s))
    i = len(panel.close.index) - 1
    st.write(f"Signals as of close on **{panel.close.index[i].date()}** (buy at next open).")
    cand = E.entry_candidates(panel, sp, i)
    I = panel.ind
    c = panel.close.iloc[i]
    df = pd.DataFrame({
        "Close": c, "52w low": I["lo52"].iloc[i], "52w high": I["hi52"].iloc[i],
        "% above 52w low": c / I["lo52"].iloc[i] - 1, "% below 52w high": c / I["hi52"].iloc[i] - 1,
        "6m return": I["ret126"].iloc[i], "Traded value ₹cr/day": I["turnover_cr"].iloc[i],
    }).loc[cand.index]
    df.insert(0, "Rank", range(1, len(df) + 1))
    if len(uni):
        df = df.join(uni.set_index("Symbol")[["Company Name", "Industry", "tier"]])
    st.write(f"{len(df)} stocks pass the price rules.")
    st.dataframe(df.style.format({k: "{:.1%}" for k in ["% above 52w low", "% below 52w high", "6m return"]} |
                                 {"Close": "{:.2f}", "52w low": "{:.2f}", "52w high": "{:.2f}",
                                  "Traded value ₹cr/day": "{:.0f}"}), width="stretch")

    if len(df) and not source.startswith("Demo"):
        st.markdown("**Health check (current fundamentals from Yahoo - cross-check before buying)**")
        top = st.slider("Check the top N", 5, 40, 15)
        if st.button("Fetch fundamentals"):
            import data as D
            with st.spinner("Fetching…"):
                f = D.fundamentals(df.index[:top].tolist()).set_index("Symbol")
            f["ROE > 12%"] = f["ROE"] > 0.12
            f["D/E < 1"] = f["DebtToEquity"] < 1
            f["Op. cash flow > 0"] = f["OperatingCashflow"] > 0
            f["Passes"] = f[["ROE > 12%", "D/E < 1", "Op. cash flow > 0"]].all(axis=1)
            f["Screener.in"] = [f"https://www.screener.in/company/{s}/" for s in f.index]
            st.dataframe(f, width="stretch",
                         column_config={"Screener.in": st.column_config.LinkColumn()})
            st.caption("Also check manually: promoter pledge < 10% (Screener.in → Shareholding), "
                       "NSE ASM/GSM surveillance lists, and any auditor resignation or fraud news. "
                       "Banks/NBFCs: D/E isn't meaningful - look at GNPA/NNPA and capital adequacy instead.")

# ---------------------------------------------------------------- GTT planner
with tab_gtt:
    st.markdown("Enter your holdings. The planner shows the stop-loss and trailing-GTT levels the chosen rules imply, "
                "so you can set them in Kite.")
    n_g = st.selectbox("Rules", list(params) or ["A"], key="gtt")
    sp = params.get(n_g, E.preset(n_g))
    default = pd.DataFrame([{"Symbol": panel.close.columns[0], "Buy price": float(panel.close.iloc[-1, 0]),
                             "Qty": 10, "Buy date": panel.close.index[-1].date()}])
    hold = st.data_editor(default, num_rows="dynamic", width="stretch",
                          column_config={"Buy date": st.column_config.DateColumn()})
    rows = []
    for _, h in hold.dropna(subset=["Symbol"]).iterrows():
        s = str(h["Symbol"]).upper().strip()
        if s not in panel.close.columns:
            rows.append({"Symbol": s, "Action": "Symbol not in loaded data"}); continue
        sub = panel.close[s].dropna()
        hi_since = panel.high[s].loc[pd.Timestamp(h["Buy date"]):].max()
        last = sub.iloc[-1]; hi52 = panel.ind["hi52"][s].iloc[-1]
        bp = float(h["Buy price"])
        stop = bp * (1 - sp.stop_loss)
        if sp.trail_activate == "near_high":
            act = hi52 * (1 - sp.trail_activate_band); trail_on = last >= act
        elif sp.trail_activate == "gain":
            act = bp * (1 + sp.trail_activate_gain); trail_on = last >= act
        else:
            act, trail_on = np.nan, False
        trail_level = hi_since * (1 - sp.trail_pct) if trail_on else np.nan
        held = (date.today() - pd.Timestamp(h["Buy date"]).date()).days
        today_stop = max(stop, trail_level) if trail_on else stop
        if sp.take_profit:
            action = f"Stop-loss sell at {stop:.2f} + target sell at {bp * (1 + sp.take_profit):.2f}"
        elif trail_on:
            action = (f"Trailing is ON - keep your stop-loss sell order at {today_stop:.2f} "
                      f"(highest high since buying {hi_since:.2f} − {sp.trail_pct:.0%}). Raise it whenever this number rises.")
        else:
            action = f"Stop-loss sell at {stop:.2f}. Trailing starts once price ≥ {act:.2f}"
        rows.append({"Symbol": s, "Last": round(last, 2), "P&L %": f"{last / bp - 1:.1%}",
                     "52w high": round(hi52, 2), "Days held": held,
                     "Days to LTCG (>365)": max(0, 366 - held), "Stop level today": round(today_stop, 2),
                     "Action": action})
    st.dataframe(pd.DataFrame(rows), width="stretch")
    st.caption("Works with any broker: if your broker's GTT/GTD order has no trailing option, use 'Stop level today' "
               "and raise your stop-loss order whenever it goes up. Triggers only fire in market hours, and a gap-down "
               "open can fill below your trigger. "
               "Near day 365, compare the tax saved by waiting for LTCG (20% → 12.5%) with the risk of holding.")

# ---------------------------------------------------------------- data check
with tab_dq:
    st.markdown("Compare **Yahoo** and **Zerodha** prices to decide which source to trust. "
                "Needs Zerodha keys in the app's secrets. Large one-day jumps usually mean a split or bonus "
                "that wasn't adjusted - those create fake 52-week lows and highs.")
    if st.button("Run comparison"):
        import data as D
        try:
            u = D.universe(include_500=include_500).Symbol.tolist()
            with st.spinner("Loading both sources…"):
                y = D.load_prices(u, start=start)
                z = D.load_prices_kite(u, start=start)
            q, agree = D.compare_sources(y, z)
            st.dataframe(q, width="stretch")
            st.markdown("**Stocks where the two sources disagree most (last 250 days)**")
            st.dataframe(agree.head(30).style.format({"Median gap": "{:.2%}", "Max gap": "{:.2%}"}),
                         width="stretch")
        except Exception as e:
            st.error(f"Comparison failed: {e}")

# ---------------------------------------------------------------- help
with tab_help:
    st.markdown("""
**Strategies**

* **A** - stock was within 10% of its 52-week low in the last 20 days, is no more than 60% below its 52-week high,
  hasn't lagged the market by over 30 points in 6 months, and is turning up (close above 20-day average, no new low
  in 10 days). Exit: 18% stop-loss; once price is within 5% of the 52-week high a trailing stop 8% below the highest
  high takes over; time stop at 400 days.
* **B1** - within 5% of the 52-week high and in an uptrend (close > 50DMA > 200DMA), ranked by 6-month return.
  Exit: −5% stop or +5% target (OCO GTT).
* **B2** - same entry as B1. Exit: −10% stop; once up 5%, a 12% trailing stop takes over.
* **C** - control strategy, similar to NSE's momentum indices: every 3 months rank stocks by 6- and 12-month
  return divided by volatility, hold the top 10, sell any holding that drops below rank 30. No stop-losses.
* **CF** - C plus a market filter: checked at each month end; if the benchmark is below its 200-day average,
  sell everything and hold cash until it recovers. Rebalanced every 6 months.

**Mechanics** - signals at the close, buy at the next open; equal-weight slots with ~7% kept in cash (for tax);
stops and targets are checked against each day's high/low, with gaps filled at the open; if a stop and target are
hit on the same day the stop is assumed first. Costs: 0.3% brokerage (min ₹25; ₹0.05/share under ₹10) + GST, STT, stamp duty, exchange, DP charges and slippage.

**Tax** - per Indian financial year: STCG 20%, LTCG 12.5% above ₹1.25 lakh, +4% cess, with loss set-off and
carry-forward; tax is paid from the portfolio at each year end, and the after-tax final value assumes everything is
sold on the last day. US tax on the same gains (and the DTAA credit) isn't modelled.

**Data cleaning** - before any backtest: stray dates with few prices are dropped, one-off bad prints are removed,
and where a price jumps over 50% in a day and stays there (unadjusted split/bonus/relisting) the earlier history is
discarded. Holdings are valued at their last known price on days a stock has no price.

**Known biases** - today's index members are used for the whole history, so stocks that crashed and were dropped
from the index are missing (makes buy-the-low strategies look better than reality). Fundamentals aren't available
historically, so the backtest can't test the ROE/debt filters - the screener applies them to today's stocks only.
""")
