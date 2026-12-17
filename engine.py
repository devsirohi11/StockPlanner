"""
Backtest engine for 52-week-high / 52-week-low strategies on NSE stocks.

Conventions
-----------
* Signals are computed on a day's close; entries fill at the NEXT day's open.
* Stops / targets / trailing stops are checked against each day's high/low.
  If the day opens beyond the level (gap), the fill is at the open (worse price).
* If a stop and a target are both touched on the same day, the stop is assumed
  to have hit first (conservative).
* Costs: HDFC Securities-style brokerage (0.3%, min Rs 25; Rs 0.05/share under Rs 10)
  plus STT, exchange, SEBI, stamp duty, GST and DP charges.
* Equal-weight slots: each new position gets (current equity / max_positions),
  capped by available cash.
* Indian capital-gains tax is applied per financial year (Apr-Mar) using the
  CURRENT rates for the whole history (STCG 20%, LTCG 12.5% above Rs 1.25 lakh,
  plus 4% cess), with simplified loss set-off and carry-forward.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
@dataclass
class StrategyParams:
    name: str = "A"
    kind: str = "low"                 # "low" = buy near 52w low, "high" = buy near 52w high
    max_positions: int = 10
    cash_reserve_pct: float = 0.07    # fraction of equity kept un-invested
    min_turnover_cr: float = 10.0     # min 20-day avg daily traded value, Rs crore

    # --- entry: near 52-week low (strategy A)
    low_band: float = 0.10            # close within 10% above 52w low (within last 20 days)
    max_fall_from_high: float = 0.60  # skip if > 60% below 52w high (likely broken)
    max_underperf_vs_mkt: float = 0.30  # skip if 6m return trails market by > 30 pts
    require_rebound: bool = True      # close > 20DMA and no new 52w low in last 10 days

    # --- entry: near 52-week high (strategies B1, B2)
    high_band: float = 0.05           # close within 5% of 52w high
    require_uptrend: bool = True      # close > 50DMA > 200DMA

    # --- entry/exit: periodic momentum rebalance (strategy C, a control like Nifty200 Momentum 30)
    rebalance_months: int = 6         # rebalance every N months
    exit_rank: int = 60               # at a rebalance, sell holdings that fell below this rank
    market_filter: bool = False       # hold cash while the benchmark is below its 200-day average
    filter_check: str = "monthly"     # "daily" or "monthly" (monthly avoids whipsaw trades)

    # --- exits
    stop_loss: float = 0.18           # initial stop below entry price
    take_profit: float | None = None  # fixed target above entry (B1); None = no fixed target
    trail_pct: float = 0.08           # trailing stop distance from highest high since activation
    trail_activate: str = "near_high" # "near_high" | "gain" | "none"
    trail_activate_gain: float = 0.05 # used when trail_activate == "gain"
    trail_activate_band: float = 0.05 # used when "near_high": within 5% of 52w high
    max_hold_days: int | None = 400   # calendar days; None = no time stop

    # --- costs (per side unless noted)
    # HDFC Securities-style delivery brokerage: 0.3% with Rs 25 minimum per order;
    # for shares priced below Rs 10, Rs 0.05 per share instead.
    brokerage_pct: float = 0.003
    brokerage_min: float = 25.0
    low_price_threshold: float = 10.0
    brokerage_per_share_low: float = 0.05
    # statutory charges (equity delivery, NSE)
    stt_pct: float = 0.001            # both sides
    exchange_pct: float = 0.0000297   # NSE transaction charge
    sebi_pct: float = 0.000001        # Rs 10 per crore
    stamp_buy_pct: float = 0.00015    # buy side only
    gst_pct: float = 0.18             # on brokerage + exchange + SEBI fees
    dp_per_sell: float = 20.0         # depository charge per scrip sold (check your HDFC Sec plan)
    slippage_pct: float = 0.001       # per side

    # --- tax
    apply_tax: bool = True
    stcg_rate: float = 0.20
    ltcg_rate: float = 0.125
    ltcg_exemption: float = 125_000.0
    cess: float = 0.04

    def to_dict(self):
        return asdict(self)


def preset(name: str) -> StrategyParams:
    """The three strategies being compared."""
    if name == "A":
        return StrategyParams(name="A", kind="low", stop_loss=0.18, take_profit=None,
                              trail_pct=0.08, trail_activate="near_high", max_hold_days=400)
    if name == "B1":
        return StrategyParams(name="B1", kind="high", stop_loss=0.05, take_profit=0.05,
                              trail_activate="none", max_hold_days=None)
    if name == "B2":
        return StrategyParams(name="B2", kind="high", stop_loss=0.10, take_profit=None,
                              trail_pct=0.12, trail_activate="gain", trail_activate_gain=0.05,
                              max_hold_days=None)
    if name == "C":   # momentum, rebalanced quarterly
        return StrategyParams(name="C", kind="momentum", max_positions=10, stop_loss=1.0,
                              take_profit=None, trail_activate="none", max_hold_days=None,
                              rebalance_months=3, exit_rank=30, min_turnover_cr=10.0)
    if name == "CF":  # momentum + market filter (cash when Nifty is below its 200-day average)
        return StrategyParams(name="CF", kind="momentum", max_positions=10, stop_loss=1.0,
                              take_profit=None, trail_activate="none", max_hold_days=None,
                              rebalance_months=6, exit_rank=30, min_turnover_cr=10.0,
                              market_filter=True, filter_check="monthly")
    raise ValueError(name)


# --------------------------------------------------------------------------
# Indicators
# --------------------------------------------------------------------------
@dataclass
class Panel:
    """Wide DataFrames (index = date, columns = symbol)."""
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    market: pd.Series                 # benchmark close, aligned to dates
    ind: dict = field(default_factory=dict)


def clean_panel(p: Panel, min_coverage: float = 0.5, spike: float = 0.40,
                break_jump: float = 0.50) -> dict:
    """Fix the common problems in free (Yahoo) Indian price data, in place.
    1. Drop stray dates where only a few stocks traded (special sessions / bad rows).
    2. Remove one-off bad prints: a close more than `spike` away from the median of the
       surrounding 11 days is set to missing.
    3. Unadjusted splits / bonuses / relistings: if a one-day move beyond `break_jump` sticks
       (it isn't reversed), history before the jump is discarded so it can't create fake
       52-week highs or lows.
    4. Clip impossible intraday highs/lows (outside 0.8x-1.25x of the open/close body).
    Returns a small report."""
    rep = {}
    n = p.close.notna().sum(axis=1)
    keep = n >= n.rolling(21, min_periods=1, center=True).median() * min_coverage
    rep["dates_dropped"] = int((~keep).sum())
    for f in ("open", "high", "low", "close", "volume"):
        setattr(p, f, getattr(p, f).loc[keep].astype("float64"))
    p.market = p.market.reindex(p.close.index).ffill()

    c = p.close
    med = c.rolling(11, center=True, min_periods=5).median()
    bad = (c / med - 1).abs() > spike
    rep["bad_prints_removed"] = int(bad.sum().sum())
    for f in ("open", "high", "low", "close"):
        getattr(p, f)[bad] = np.nan

    c = p.close
    r = c / c.ffill().shift(1) - 1
    jumps = r.abs() > break_jump
    rep["series_breaks"] = int(jumps.sum().sum())
    for sym in jumps.columns[jumps.any()]:
        last_break = jumps.index[jumps[sym]].max()
        for f in ("open", "high", "low", "close", "volume"):
            getattr(p, f).loc[:last_break - pd.Timedelta(days=1), sym] = np.nan

    body_hi = np.maximum(p.open, p.close)
    body_lo = np.minimum(p.open, p.close)
    p.high = p.high.clip(upper=body_hi * 1.25).where(p.high.notna(), body_hi)
    p.low = p.low.clip(lower=body_lo * 0.80).where(p.low.notna(), body_lo)
    p.high = np.maximum(p.high, body_hi)
    p.low = np.minimum(p.low, body_lo)
    p.ind = {}
    return rep


def compute_indicators(p: Panel) -> Panel:
    c, h, l = p.close, p.high, p.low
    W = 252
    ind = {}
    ind["hi52"] = h.rolling(W, min_periods=W).max()
    ind["lo52"] = l.rolling(W, min_periods=W).min()
    ind["dma20"] = c.rolling(20).mean()
    ind["dma50"] = c.rolling(50).mean()
    ind["dma200"] = c.rolling(200).mean()
    ind["turnover_cr"] = (c * p.volume).rolling(20).mean() / 1e7
    ind["ret126"] = c / c.shift(126) - 1
    mkt = p.market.reindex(c.index).ffill()
    ind["mkt_ret126"] = mkt / mkt.shift(126) - 1
    # min of close-to-low distance over the last 20 days (was it near the low recently?)
    dist_low = c / ind["lo52"] - 1
    ind["recent_near_low"] = dist_low.rolling(20).min()
    # has it made a new 52w low in the last 10 days?
    new_low = (l <= ind["lo52"] + 1e-9)
    ind["new_low_10d"] = new_low.rolling(10).max().fillna(1).astype(bool)
    p.ind = ind
    return p


def candidate_scores(p: Panel, sp: StrategyParams) -> pd.DataFrame:
    """Vectorised: DataFrame of ranking scores (higher = better); NaN where the stock doesn't qualify."""
    I = p.ind
    c, hi, lo = p.close, I["hi52"], I["lo52"]
    mkt = p.market.reindex(c.index).ffill()
    mkt_up = mkt > mkt.rolling(200, min_periods=150).mean()
    ok = c.notna() & hi.notna() & lo.notna()
    ok &= I["turnover_cr"] >= sp.min_turnover_cr
    if sp.kind == "low":
        ok &= I["recent_near_low"] <= sp.low_band
        ok &= (c / hi - 1) >= -sp.max_fall_from_high
        rel = I["ret126"].sub(I["mkt_ret126"], axis=0)
        ok &= rel >= -sp.max_underperf_vs_mkt
        if sp.require_rebound:
            ok &= c > I["dma20"]
            ok &= ~I["new_low_10d"]
        # closest to the 52w low among stocks that are turning up,
        # tie-broken by smaller underperformance vs the market
        score = -(c / lo - 1) + 0.25 * rel.fillna(-1)
    elif sp.kind == "momentum":
        # volatility-adjusted 6m and 12m return, like NSE's momentum indices
        vol = c.pct_change(fill_method=None).rolling(252, min_periods=200).std() * np.sqrt(252)
        r12 = c / c.shift(252) - 1
        score = 0.5 * (I["ret126"] / vol) + 0.5 * (r12 / vol)
        if sp.market_filter:
            ok = ok.mul(mkt_up, axis=0)
        return score.where(ok.fillna(False).astype(bool) & score.notna())
    else:
        ok &= (c / hi - 1) >= -sp.high_band
        if sp.require_uptrend:
            ok &= (c > I["dma50"]) & (I["dma50"] > I["dma200"])
        score = I["ret126"]  # momentum rank
    return score.where(ok.fillna(False))


def entry_candidates(p: Panel, sp: StrategyParams, i: int, scores: pd.DataFrame | None = None) -> pd.Series:
    """Qualifying symbols on day index i, best first."""
    if scores is None:
        scores = candidate_scores(p, sp)
    return scores.iloc[i].dropna().sort_values(ascending=False)


# --------------------------------------------------------------------------
# Tax
# --------------------------------------------------------------------------
def fy_of(ts: pd.Timestamp) -> int:
    """Indian financial year label: FY ending in March of the returned year."""
    return ts.year + 1 if ts.month >= 4 else ts.year


class TaxBook:
    def __init__(self, sp: StrategyParams):
        self.sp = sp
        self.st = 0.0
        self.lt = 0.0
        self.cf_st_loss = 0.0   # carried-forward short-term loss (can offset ST or LT)
        self.cf_lt_loss = 0.0   # carried-forward long-term loss (LT only)
        self.history = []

    def record(self, gain: float, long_term: bool):
        if long_term:
            self.lt += gain
        else:
            self.st += gain

    def close_year(self, fy: int, final: bool = False) -> float:
        st, lt = self.st, self.lt
        # current-year set-off
        if st < 0:
            lt += st; st = 0.0
            if lt < 0:  # remaining ST loss carries forward as ST loss
                self.cf_st_loss += -lt; lt = 0.0
        if lt < 0:
            self.cf_lt_loss += -lt; lt = 0.0
        # carried-forward set-off
        use = min(self.cf_st_loss, st); st -= use; self.cf_st_loss -= use
        use = min(self.cf_st_loss, lt); lt -= use; self.cf_st_loss -= use
        use = min(self.cf_lt_loss, lt); lt -= use; self.cf_lt_loss -= use
        sp = self.sp
        tax = (sp.stcg_rate * st + sp.ltcg_rate * max(0.0, lt - sp.ltcg_exemption)) * (1 + sp.cess)
        self.history.append({"FY": fy, "taxable_ST": st, "taxable_LT": lt, "tax": tax})
        self.st = self.lt = 0.0
        return tax if sp.apply_tax else 0.0


# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------
def brokerage(value: float, qty: int, price: float, sp: StrategyParams) -> float:
    if price < sp.low_price_threshold:
        return qty * sp.brokerage_per_share_low
    return max(value * sp.brokerage_pct, sp.brokerage_min)


def trade_cost(value: float, qty: int, price: float, side: str, sp: StrategyParams) -> float:
    """All-in charges for one executed order (side = 'buy' or 'sell')."""
    brk = brokerage(value, qty, price, sp)
    exch = value * (sp.exchange_pct + sp.sebi_pct)
    gst = (brk + exch) * sp.gst_pct
    stt = value * sp.stt_pct
    stamp = value * sp.stamp_buy_pct if side == "buy" else 0.0
    dp = sp.dp_per_sell if side == "sell" else 0.0
    return brk + exch + gst + stt + stamp + dp


def cost_breakdown(value: float, price: float, sp: StrategyParams) -> dict:
    """Round-trip costs for buying and later selling `value` rupees at `price` (for display)."""
    qty = max(1, int(value / price))
    b = trade_cost(qty * price, qty, price, "buy", sp)
    s = trade_cost(qty * price, qty, price, "sell", sp)
    return {"buy": b, "sell": s, "round_trip": b + s, "round_trip_pct": (b + s) / (qty * price)}


def run_backtest(p: Panel, sp: StrategyParams, capital: float = 700_000.0,
                 start: str | None = None, end: str | None = None) -> dict:
    if not p.ind:
        compute_indicators(p)
    dates = p.close.index
    i0 = 252 if start is None else max(252, dates.searchsorted(pd.Timestamp(start)))
    i1 = len(dates) if end is None else dates.searchsorted(pd.Timestamp(end), side="right")

    O, H, L, C = (p.open.values, p.high.values, p.low.values, p.close.values)
    CF = p.close.ffill().values          # last known close, for valuing holdings
    hi52 = p.ind["hi52"].values
    sym_idx = {s: k for k, s in enumerate(p.close.columns)}

    cash = capital
    positions = {}      # sym -> dict
    pending = []        # symbols to buy at next open
    trades = []
    equity_rows = []
    tax = TaxBook(sp)
    scores = candidate_scores(p, sp)
    pending_exit = set()
    last_rebal = None
    _m = p.market.reindex(dates).ffill()
    mkt_up_arr = (_m > _m.rolling(200, min_periods=150).mean()).values
    filt_state = True
    cur_fy = fy_of(dates[i0])
    taxes_paid = 0.0

    for i in range(i0, i1):
        d = dates[i]

        # ---- financial-year rollover: pay tax on last FY's realised gains
        fy = fy_of(d)
        if fy != cur_fy:
            t = tax.close_year(cur_fy)
            cash -= t; taxes_paid += t
            cur_fy = fy

        # ---- fill pending entries at today's open
        if pending:
            equity_now = cash + sum(pos["qty"] * CF[i - 1, sym_idx[s]] for s, pos in positions.items())
            slot = equity_now * (1 - sp.cash_reserve_pct) / sp.max_positions
            for s in pending:
                if s in positions or len(positions) >= sp.max_positions:
                    continue
                k = sym_idx[s]
                px = O[i, k]
                if not np.isfinite(px) or px <= 0:
                    continue
                fill = px * (1 + sp.slippage_pct)
                budget = min(slot, cash)
                qty = int(budget / fill)
                while qty > 0 and qty * fill + trade_cost(qty * fill, qty, fill, "buy", sp) > budget:
                    qty -= max(1, qty // 100)
                if qty <= 0:
                    continue
                val = qty * fill
                cst = trade_cost(val, qty, fill, "buy", sp)
                cash -= val + cst
                positions[s] = dict(qty=qty, entry=fill, entry_date=d, cost_basis=val + cst,
                                    stop=fill * (1 - sp.stop_loss),
                                    target=fill * (1 + sp.take_profit) if sp.take_profit else None,
                                    trail_on=False, peak=fill)
            pending = []

        # ---- manage exits
        for s in list(positions):
            pos = positions[s]
            k = sym_idx[s]
            o, h, l, c = O[i, k], H[i, k], L[i, k], C[i, k]
            if not np.isfinite(c):
                continue
            exit_px, reason = None, None
            if s in pending_exit and np.isfinite(o):
                exit_px, reason = o, "rebalance"
                pending_exit.discard(s)

            # entry day: entry was at open; still allow intraday stop/target
            stop = pos["stop"]
            if pos["trail_on"]:
                stop = max(stop, pos["peak"] * (1 - sp.trail_pct))

            if exit_px is not None:
                pass
            elif l <= stop:
                exit_px = min(o, stop); reason = "trail" if pos["trail_on"] and stop > pos["stop"] else "stop"
            elif pos["target"] is not None and h >= pos["target"]:
                exit_px = max(o, pos["target"]); reason = "target"

            if exit_px is None:
                # update trailing state using today's bar (applies from tomorrow)
                pos["peak"] = max(pos["peak"], h)
                if not pos["trail_on"]:
                    if sp.trail_activate == "near_high" and np.isfinite(hi52[i, k]) and c >= hi52[i, k] * (1 - sp.trail_activate_band):
                        pos["trail_on"] = True; pos["peak"] = h
                    elif sp.trail_activate == "gain" and c >= pos["entry"] * (1 + sp.trail_activate_gain):
                        pos["trail_on"] = True
                # time stop: exit at close
                if sp.max_hold_days and (d - pos["entry_date"]).days >= sp.max_hold_days:
                    exit_px, reason = c, "time"

            if exit_px is not None:
                fill = exit_px * (1 - sp.slippage_pct)
                val = pos["qty"] * fill
                cst = trade_cost(val, pos["qty"], fill, "sell", sp)
                cash += val - cst
                gain = val - cst - pos["cost_basis"]
                long_term = (d - pos["entry_date"]).days > 365
                tax.record(gain, long_term)
                trades.append(dict(symbol=s, entry_date=pos["entry_date"], exit_date=d,
                                   entry=pos["entry"], exit=fill, qty=pos["qty"],
                                   pnl=gain, ret=gain / pos["cost_basis"],
                                   days=(d - pos["entry_date"]).days, reason=reason,
                                   term="LT" if long_term else "ST"))
                del positions[s]

        # ---- mark to market
        mv = sum(pos["qty"] * CF[i, sym_idx[s]] for s, pos in positions.items())
        equity_rows.append((d, cash + mv, cash, len(positions)))

        # ---- new signals for tomorrow
        if sp.kind == "momentum":
            if sp.market_filter and i + 1 < i1:
                month_end = i + 1 < len(dates) and dates[i + 1].month != d.month
                if sp.filter_check == "monthly" and not month_end:
                    up = filt_state
                else:
                    up = filt_state = bool(mkt_up_arr[i])
                if not up and positions:
                    pending_exit = set(positions); pending = []
                    last_rebal = None          # rebuild the portfolio as soon as the market recovers
                    continue
                if not up:
                    continue
            if i + 1 < i1 and (last_rebal is None or
                               (d.year * 12 + d.month) - (last_rebal.year * 12 + last_rebal.month) >= sp.rebalance_months):
                last_rebal = d
                ranked = entry_candidates(p, sp, i, scores)
                rank = {sym: r + 1 for r, sym in enumerate(ranked.index)}
                pending_exit = {s for s in positions if rank.get(s, 10**9) > sp.exit_rank}
                free = sp.max_positions - len(positions) + len(pending_exit)
                keep = set(positions) - pending_exit
                pending = [x for x in ranked.index if x not in keep][:free]
            continue
        free = sp.max_positions - len(positions)
        if free > 0 and i + 1 < i1:
            cands = entry_candidates(p, sp, i, scores)
            cands = cands[~cands.index.isin(list(positions))]
            pending = list(cands.index[:free])

    eq = pd.DataFrame(equity_rows, columns=["date", "equity", "cash", "n_pos"]).set_index("date")

    # ---- final: tax if everything were sold on the last day (after-tax liquidation value)
    last = dates[i1 - 1]
    for s, pos in positions.items():
        c = CF[i1 - 1, sym_idx[s]]
        val = pos["qty"] * c * (1 - sp.slippage_pct)
        gain = val - trade_cost(val, pos["qty"], c, "sell", sp) - pos["cost_basis"]
        tax.record(gain, (last - pos["entry_date"]).days > 365)
    final_tax = tax.close_year(cur_fy, final=True)
    liquidation_cost = sum(trade_cost(pos["qty"] * CF[i1 - 1, sym_idx[s]], pos["qty"], CF[i1 - 1, sym_idx[s]], "sell", sp)
                           for s, pos in positions.items())
    after_tax_final = eq["equity"].iloc[-1] - final_tax - liquidation_cost

    trades_df = pd.DataFrame(trades)
    open_df = pd.DataFrame([dict(symbol=s, **{k: v for k, v in pos.items()}) for s, pos in positions.items()])
    return dict(params=sp, equity=eq, trades=trades_df, open_positions=open_df,
                tax_history=pd.DataFrame(tax.history), taxes_paid=taxes_paid + final_tax,
                after_tax_final=after_tax_final, capital=capital)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def max_drawdown(s: pd.Series) -> float:
    return float((s / s.cummax() - 1).min())


def cagr(start_val: float, end_val: float, days: int) -> float:
    yrs = days / 365.25
    if yrs <= 0 or start_val <= 0 or end_val <= 0:
        return float("nan")
    return (end_val / start_val) ** (1 / yrs) - 1


def summarize(res: dict, market: pd.Series, target_cagr=0.25, max_dd_limit=0.25,
              res_pretax: dict | None = None) -> dict:
    eq = res["equity"]["equity"]
    days = (eq.index[-1] - eq.index[0]).days
    cap = res["capital"]
    t = res["trades"]
    m = market.reindex(eq.index).ffill()
    # benchmark: buy & hold index, LTCG on gain above exemption at the end (approximation)
    m_gain = cap * (m.iloc[-1] / m.iloc[0] - 1)
    m_after = cap + m_gain - max(0, m_gain - 125_000) * 0.125 * 1.04
    # rolling 3-year excess
    roll = 756
    beat = float("nan")
    if len(eq) > roll:
        s3 = (eq / eq.shift(roll)) ** (1 / 3) - 1
        m3 = (m / m.shift(roll)) ** (1 / 3) - 1
        beat = float(((s3 - m3) > 0)[s3.notna()].mean())
    out = {
        "Strategy": res["params"].name,
        "Start": eq.index[0].date(), "End": eq.index[-1].date(),
        "Final value (pre-tax)": eq.iloc[-1],
        "Final value (after tax)": res["after_tax_final"],
        "CAGR pre-tax": (cagr(cap, res_pretax["equity"]["equity"].iloc[-1], days)
                         if res_pretax is not None else float("nan")),
        "CAGR after tax": cagr(cap, res["after_tax_final"], days),
        "Max drawdown": max_drawdown(eq),
        "Benchmark CAGR (after tax)": cagr(cap, m_after, days),
        "Benchmark max drawdown": max_drawdown(m),
        "% of 3y windows beating benchmark": beat,
        "Trades": len(t),
        "Win rate": float((t["pnl"] > 0).mean()) if len(t) else float("nan"),
        "Avg win %": float(t.loc[t.pnl > 0, "ret"].mean()) if len(t) else float("nan"),
        "Avg loss %": float(t.loc[t.pnl <= 0, "ret"].mean()) if len(t) else float("nan"),
        "Avg hold (days)": float(t["days"].mean()) if len(t) else float("nan"),
        "% trades long-term": float((t["term"] == "LT").mean()) if len(t) else float("nan"),
        "Total tax paid": res["taxes_paid"],
        "Time invested %": float((res["equity"]["n_pos"] > 0).mean()),
    }
    out["Meets CAGR target"] = bool(out["CAGR after tax"] >= target_cagr)
    out["Meets max drawdown limit"] = bool(-out["Max drawdown"] <= max_dd_limit)
    out["PASS"] = out["Meets CAGR target"] and out["Meets max drawdown limit"]
    return out
