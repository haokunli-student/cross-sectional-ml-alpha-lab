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


def _parquet_available() -> bool:
    """Return True if an optional parquet engine (pyarrow or fastparquet) is installed."""
    import importlib.util

    return (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )


def _normalize_price_frame(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Extract Close prices, preserve dynamic cross-section NaNs, and sort by date."""
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(prices, pd.DataFrame):
        prices = prices.to_frame(name=tickers[0])
    elif len(tickers) == 1 and list(prices.columns) == ["Close"]:
        prices = prices.rename(columns={"Close": tickers[0]})
    prices = prices.dropna(how="all").sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    prices.index = pd.DatetimeIndex(prices.index)
    prices.index.name = "Date"
    return prices


def fetch_etf_prices(
    tickers: list[str] | None = None,
    start: str = "2007-01-01",
    end: str | None = None,
    cache_dir: Path = Path("data"),
) -> pd.DataFrame:
    """Download adjusted daily close prices via yfinance and cache locally.

    Uses parquet when pyarrow/fastparquet is installed and falls back cleanly to CSV.
    Leading/interior missing values for late-listing ETFs are preserved as NaN.
    """
    tickers = list(tickers or ETF_UNIVERSE)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / "etf_daily_prices.parquet"
    csv_path = cache_dir / "etf_daily_prices.csv"

    use_parquet = _parquet_available()
    if use_parquet and parquet_path.exists():
        cached = pd.read_parquet(parquet_path)
        if all(t in cached.columns for t in tickers):
            return cached[tickers].dropna(how="all").sort_index()
    if csv_path.exists():
        cached = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        if all(t in cached.columns for t in tickers):
            return cached[tickers].dropna(how="all").sort_index()

    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = _normalize_price_frame(raw, tickers)
    ordered_cols = [t for t in tickers if t in prices.columns]
    prices = prices[ordered_cols]
    if use_parquet:
        prices.to_parquet(parquet_path)
    else:
        prices.to_csv(csv_path)
    return prices
