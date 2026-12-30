"""Public liquid ETF universe loader with local caching and deterministic synthetic fallback."""

from pathlib import Path
import numpy as np
import pandas as pd

ETF_UNIVERSE: list[str] = [
    "XLB",
    "XLE",
    "XLF",
    "XLI",
    "XLK",
    "XLP",
    "XLU",
    "XLV",
    "XLY",
    "SPY",
    "QQQ",
    "IWM",
    "TLT",
    "IEF",
    "GLD",
    "DBC",
]


def generate_synthetic_prices(
    tickers: list[str] | None = None,
    n_days: int = 1800,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic daily price panel with mild cross-sectional dispersion."""
    tickers = tickers or ETF_UNIVERSE
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-29", periods=n_days)
    market = rng.normal(0.0003, 0.009, size=n_days)

    prices = {}
    for idx, ticker in enumerate(tickers):
        beta = 0.4 + 0.1 * (idx % 9)
        idio_vol = 0.006 + 0.0015 * (idx % 4)
        drift = 0.00005 * ((idx % 5) - 2)
        rets = drift + beta * market + rng.normal(0.0, idio_vol, size=n_days)
        prices[ticker] = 100.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(prices, index=dates)


def fetch_etf_prices(
    tickers: list[str] | None = None,
    start: str = "2007-01-01",
    end: str | None = None,
    cache_dir: Path = Path("data"),
) -> pd.DataFrame:
    """Download adjusted daily close prices via yfinance and cache locally."""
    import yfinance as yf

    tickers = tickers or ETF_UNIVERSE
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "etf_daily_prices.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(prices, pd.DataFrame):
        prices = prices.to_frame(name=tickers[0])
    prices = prices.dropna(how="all").sort_index()
    prices.to_parquet(cache_path)
    return prices
