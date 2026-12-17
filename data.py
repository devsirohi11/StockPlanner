"""
Data loading: NSE index constituents + daily OHLCV from Yahoo Finance (yfinance),
cached locally as parquet so you only download once.

Run this on your own computer (it needs internet access to niftyindices.com and Yahoo).
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(os.environ.get("NSE_LAB_DATA", Path(__file__).parent / "data"))
DATA_DIR.mkdir(exist_ok=True)

INDEX_CSV = {
    "NIFTY 200": "https://niftyindices.com/IndexConstituent/ind_nifty200list.csv",
    "NIFTY 500": "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv",
}
BENCHMARKS = {
    "NIFTY 50": "^NSEI",
    "NIFTY 500": "^CRSLDX",
}
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def load_constituents(index: str = "NIFTY 500", refresh: bool = False) -> pd.DataFrame:
    """Columns: Company Name, Industry, Symbol, Series, ISIN Code.
    Falls back to data/<index>.csv if download fails (you can also drop the CSV there yourself)."""
    path = DATA_DIR / f"{index.replace(' ', '_').lower()}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    try:
        r = requests.get(INDEX_CSV[index], headers=HEADERS, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = [c.strip() for c in df.columns]
        df.to_csv(path, index=False)
        return df
    except Exception as e:
        if path.exists():
            return pd.read_csv(path)
        raise RuntimeError(
            f"Couldn't download {index} list ({e}). Download it manually from "
            f"{INDEX_CSV[index]} and save it as {path}") from e


def universe(include_500: bool = True) -> pd.DataFrame:
    """Nifty 200 stocks flagged as core; Nifty 500 extras flagged as extended."""
    n200 = load_constituents("NIFTY 200")
    out = n200[["Symbol", "Company Name", "Industry"]].assign(tier="Nifty 200")
    if include_500:
        n500 = load_constituents("NIFTY 500")
        extra = n500[~n500.Symbol.isin(n200.Symbol)][["Symbol", "Company Name", "Industry"]]
        out = pd.concat([out, extra.assign(tier="Nifty 500 only")], ignore_index=True)
    return out.reset_index(drop=True)


def _download(tickers: list[str], start: str) -> pd.DataFrame:
    import yfinance as yf
    return yf.download(tickers, start=start, auto_adjust=True, progress=False,
                       group_by="column", threads=True)


def load_prices(symbols: list[str], start: str = "2006-01-01", refresh: bool = False,
                batch: int = 50, progress_cb=None) -> dict[str, pd.DataFrame]:
    """Returns dict of wide frames: open, high, low, close, volume (columns = NSE symbol).
    Prices are split/bonus/dividend adjusted (auto_adjust=True)."""
    cache = DATA_DIR / "prices.parquet"
    if cache.exists() and not refresh:
        long = pd.read_parquet(cache)
        have = set(long["symbol"].unique())
        missing = [s for s in symbols if s not in have]
    else:
        long = pd.DataFrame()
        missing = list(symbols)

    frames = []
    for j in range(0, len(missing), batch):
        chunk = missing[j:j + batch]
        tick = [f"{s}.NS" for s in chunk]
        for attempt in range(3):
            try:
                df = _download(tick, start)
                break
            except Exception:
                time.sleep(3 * (attempt + 1))
        else:
            continue
        if df.empty:
            continue
        if not isinstance(df.columns, pd.MultiIndex):  # single ticker
            df.columns = pd.MultiIndex.from_product([df.columns, tick])
        st = df.stack(level=1, future_stack=True).reset_index()
        st.columns = [str(c).lower() for c in st.columns]
        st = st.rename(columns={"ticker": "symbol", "level_1": "symbol"})
        st["symbol"] = st["symbol"].str.replace(".NS", "", regex=False)
        st = st[["date", "symbol", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])
        for f in ["open", "high", "low", "close"]:
            st[f] = st[f].astype("float32")
        frames.append(st)
        if progress_cb:
            progress_cb(min(1.0, (j + batch) / max(1, len(missing))))
    if frames:
        long = pd.concat([long] + frames, ignore_index=True).drop_duplicates(["date", "symbol"])
        long.to_parquet(cache, index=False)

    long = long[long.symbol.isin(symbols)]
    long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None)
    wide = {f: long.pivot(index="date", columns="symbol", values=f).sort_index()
            for f in ["open", "high", "low", "close", "volume"]}
    return wide


# --------------------------------------------------------------------------
# Zerodha Kite Connect (paid Connect plan, Rs 500/month, needed for historical data)
# --------------------------------------------------------------------------
def _kite():
    """Needs KITE_API_KEY and KITE_ACCESS_TOKEN (env vars or Streamlit secrets).
    Kite access tokens expire every day (~6 AM IST), so a fresh login is needed daily."""
    from kiteconnect import KiteConnect
    key = _secret("KITE_API_KEY"); tok = _secret("KITE_ACCESS_TOKEN")
    if not key or not tok:
        raise RuntimeError("Set KITE_API_KEY and KITE_ACCESS_TOKEN to use Zerodha data.")
    k = KiteConnect(api_key=key); k.set_access_token(tok)
    return k


def _secret(name: str):
    v = os.environ.get(name)
    if v:
        return v
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def load_prices_kite(symbols: list[str], start: str = "2006-01-01", progress_cb=None) -> dict[str, pd.DataFrame]:
    """Daily candles from Kite Connect, cached in data/prices_kite.parquet."""
    import datetime as dt
    cache = DATA_DIR / "prices_kite.parquet"
    k = _kite()
    tokens = {i["tradingsymbol"]: i["instrument_token"] for i in k.instruments("NSE")
              if i.get("segment") == "NSE" and i.get("instrument_type") == "EQ"}
    frames = []
    start_d = pd.Timestamp(start).date(); today = dt.date.today()
    for n, s in enumerate(symbols):
        tk = tokens.get(s)
        if tk is None:
            continue
        a = start_d
        while a <= today:                       # Kite allows ~2000 days of daily candles per call
            b = min(a + dt.timedelta(days=1999), today)
            for attempt in range(3):
                try:
                    rows = k.historical_data(tk, a, b, "day"); break
                except Exception:
                    time.sleep(1 + attempt)
            else:
                rows = []
            if rows:
                df = pd.DataFrame(rows); df["symbol"] = s
                frames.append(df)
            a = b + dt.timedelta(days=1)
            time.sleep(0.35)                    # stay under 3 requests/second
        if progress_cb:
            progress_cb((n + 1) / len(symbols))
    long = pd.concat(frames, ignore_index=True)
    long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None).dt.normalize()
    long = long[["date", "symbol", "open", "high", "low", "close", "volume"]]
    long.to_parquet(cache, index=False)
    return {f: long.pivot(index="date", columns="symbol", values=f).sort_index()
            for f in ["open", "high", "low", "close", "volume"]}


def compare_sources(a: dict[str, pd.DataFrame], b: dict[str, pd.DataFrame],
                    names=("Yahoo", "Zerodha")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Data-quality comparison of two price sources.
    Returns (quality per source, per-stock disagreement over the last 250 common days)."""
    q = []
    for nm, w in zip(names, (a, b)):
        c = w["close"]
        r = c.pct_change(fill_method=None)
        q.append({
            "Source": nm,
            "Stocks": c.shape[1],
            "First date": c.index.min().date(),
            "Last date": c.index.max().date(),
            "Missing values %": float(c.isna().mean().mean()),
            # one-day moves beyond +-35% are usually unadjusted splits/bonuses or bad prints
            "Suspicious 1-day jumps (>35%)": int((r.abs() > 0.35).sum().sum()),
            "Zero/negative prices": int((c <= 0).sum().sum()),
        })
    cs = a["close"].columns.intersection(b["close"].columns)
    ix = a["close"].index.intersection(b["close"].index)[-250:]
    if len(cs) and len(ix):
        d = (a["close"].loc[ix, cs] / b["close"].loc[ix, cs] - 1).abs()
        agree = pd.DataFrame({"Median gap": d.median(), "Max gap": d.max(),
                              "Days off by >2%": (d > 0.02).sum()}).sort_values("Max gap", ascending=False)
    else:
        agree = pd.DataFrame()
    return pd.DataFrame(q).set_index("Source"), agree


# --------------------------------------------------------------------------
# Shared cache published by the daily GitHub Action (release asset)
# --------------------------------------------------------------------------
def fetch_published_cache() -> bool:
    """Download data/prices.parquet published by the GitHub Action, if GH_TOKEN + GH_REPO are set."""
    tok, repo = _secret("GH_TOKEN"), _secret("GH_REPO")
    if not tok or not repo:
        return False
    h = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"}
    r = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/data-latest", headers=h, timeout=30)
    if r.status_code != 200:
        return False
    for asset in r.json().get("assets", []):
        if asset["name"] in ("prices.parquet", "nifty_200.csv", "nifty_500.csv", "bench_nifty_50.parquet",
                             "bench_nifty_500.parquet"):
            d = requests.get(asset["url"], headers={**h, "Accept": "application/octet-stream"}, timeout=300)
            if d.ok:
                (DATA_DIR / asset["name"]).write_bytes(d.content)
    return (DATA_DIR / "prices.parquet").exists()


def load_benchmark(name: str = "NIFTY 50", start: str = "2006-01-01", refresh: bool = False) -> pd.Series:
    path = DATA_DIR / f"bench_{name.replace(' ', '_').lower()}.parquet"
    if path.exists() and not refresh:
        s = pd.read_parquet(path)["close"]
    else:
        import yfinance as yf
        df = yf.download(BENCHMARKS[name], start=start, auto_adjust=True, progress=False)
        s = df["Close"].squeeze().rename("close")
        s.to_frame().to_parquet(path)
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s


def fundamentals(symbols: list[str]) -> pd.DataFrame:
    """Current (not historical) fundamentals from Yahoo for the live screener.
    Yahoo's Indian fundamentals can be patchy - always cross-check on Screener.in / company filings."""
    import yfinance as yf
    rows = []
    for s in symbols:
        try:
            info = yf.Ticker(f"{s}.NS").info
        except Exception:
            info = {}
        rows.append(dict(
            Symbol=s,
            ROE=info.get("returnOnEquity"),
            DebtToEquity=(info.get("debtToEquity") or float("nan")) / 100,  # Yahoo reports in %
            OperatingCashflow=info.get("operatingCashflow"),
            EarningsGrowth=info.get("earningsGrowth"),
            PE=info.get("trailingPE"),
            Sector=info.get("sector"),
        ))
    return pd.DataFrame(rows)
