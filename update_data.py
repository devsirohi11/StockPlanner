"""Daily data refresh, run by GitHub Actions after NSE close.
Downloads constituents + prices from Yahoo and writes them to data/ for publishing as a release asset."""
import data as D

if __name__ == "__main__":
    uni = D.universe(include_500=True)
    w = D.load_prices(uni.Symbol.tolist(), start="2006-01-01", refresh=True)
    for b in D.BENCHMARKS:
        D.load_benchmark(b, refresh=True)
    c = w["close"]
    print(f"{c.shape[1]} stocks, {c.index.min().date()} -> {c.index.max().date()}")
