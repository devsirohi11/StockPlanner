"""Simulated price panel for testing the app without internet (Demo mode).
Results on this data mean NOTHING about real markets - it only checks the mechanics."""
import numpy as np
import pandas as pd

from engine import Panel


def make_panel(n_stocks: int = 80, start="2008-01-01", end="2026-12-15", seed: int = 7) -> Panel:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T = len(dates)
    mkt_ret = rng.normal(0.0005, 0.011, T)
    # a couple of crashes
    for a, b, r in [(150, 260, -0.004), (3050, 3090, -0.012)]:
        if b < T:
            mkt_ret[a:b] += r
    beta = rng.uniform(0.6, 1.4, n_stocks)
    drift = rng.normal(0.0002, 0.0004, n_stocks)
    vol = rng.uniform(0.012, 0.025, n_stocks)
    idio = rng.normal(0, 1, (T, n_stocks)) * vol
    rets = mkt_ret[:, None] * beta + drift + idio
    close = 100 * np.exp(np.cumsum(rets, axis=0))
    gap = rng.normal(0, 0.004, (T, n_stocks))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(gap)
    rng_hl = np.abs(rng.normal(0, 1, (T, n_stocks))) * vol * 0.8
    high = np.maximum(open_, close) * (1 + rng_hl)
    low = np.minimum(open_, close) * (1 - rng_hl)
    volume = rng.uniform(2e5, 5e6, (T, n_stocks))
    cols = [f"SYN{k:03d}" for k in range(n_stocks)]
    f = lambda a: pd.DataFrame(a, index=dates, columns=cols)
    market = pd.Series(1000 * np.exp(np.cumsum(mkt_ret)), index=dates)
    return Panel(open=f(open_), high=f(high), low=f(low), close=f(close), volume=f(volume), market=market)
