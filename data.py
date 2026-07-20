"""
data.py
-------
Data acquisition and cleaning. Replaces the WRDS/CRSP + FRED CSV loading
from the original EDHEC notebook with free, ticker-based downloads via
`yfinance`, so you can point this at any stocks you want.
"""

import numpy as np
import pandas as pd


def _get_yfinance():
    """Lazy import so the rest of the package works without yfinance installed."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "yfinance is required for downloading data. Install it with:\n"
            "    pip install yfinance --break-system-packages\n"
            "or, inside a conda env:\n"
            "    conda install -c conda-forge yfinance"
        ) from exc
    return yf


FREQ_MAP = {"D": 252, "W": 52, "M": 12}
_RESAMPLE_RULE = {"D": "B", "W": "W", "M": "ME"}


def download_prices(tickers, start, end, auto_adjust=False, price_field=None):
    """
    Download price data for a list of tickers.

    Parameters
    ----------
    tickers : list[str]
        e.g. ["AAPL", "MSFT", "GOOGL"]
    start, end : str ("YYYY-MM-DD")
    auto_adjust : bool
        If False (default, matches yfinance's own default and the
        `tech_data = yf.download(tech_stocks, ..., auto_adjust=False)`
        pattern), yfinance returns both a raw 'Close' and a
        split/dividend-adjusted 'Adj Close' column -- this function pulls
        'Adj Close' in that case, matching the "adjusted for splits and
        dividends" data used in the original notebook.
        If True, yfinance auto-adjusts OHLC in place and only returns
        'Close' (already adjusted), which is used instead.
    price_field : str, optional
        Explicit override ('Close' or 'Adj Close'). Only needed if you
        want to force a specific column regardless of auto_adjust.

    Returns
    -------
    pd.DataFrame
        Columns = tickers, index = trading dates, values = adjusted close.
    """
    yf = _get_yfinance()
    if isinstance(tickers, str):
        tickers = [tickers]

    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=auto_adjust,
        progress=False, group_by="ticker",
    )

    if price_field is None:
        price_field = "Close" if auto_adjust else "Adj Close"

    if isinstance(raw.columns, pd.MultiIndex):
        # Columns are (ticker, field) -- the common case, including for a
        # single ticker on newer yfinance versions that don't flatten it.
        available = [t for t in tickers if t in raw.columns.get_level_values(0)]
        missing = set(tickers) - set(available)
        if missing:
            print(f"WARNING: no data returned for {sorted(missing)} -- check the ticker symbol(s).")

        field = price_field
        if available and field not in raw[available[0]].columns:
            # This yfinance version/config didn't return 'Adj Close' at all;
            # fall back to 'Close' rather than raising.
            print(f"WARNING: '{price_field}' not found in downloaded columns, falling back to 'Close'.")
            field = "Close"

        prices = pd.DataFrame({t: raw[t][field] for t in available})
    else:
        # Flat columns -- single ticker on some yfinance versions.
        field = price_field if price_field in raw.columns else "Close"
        if field != price_field:
            print(f"WARNING: '{price_field}' not found in downloaded columns, falling back to 'Close'.")
        prices = raw[[field]].copy()
        prices.columns = tickers

    prices.index = pd.to_datetime(prices.index)
    return prices.sort_index()


def build_sector_map(sector_tickers):
    """
    Flatten a {sector_name: [tickers]} dict into a {ticker: sector_name}
    lookup, and return the combined flat list of all tickers too.

    Example
    -------
    >>> sector_tickers = {
    ...     "Tech": ["AAPL", "MSFT", "NVDA"],
    ...     "Energy": ["XOM", "CVX"],
    ...     "Industrials": ["CAT", "HON"],
    ... }
    >>> ticker_to_sector, all_tickers = build_sector_map(sector_tickers)
    >>> ticker_to_sector["AAPL"]
    'Tech'
    >>> all_tickers
    ['AAPL', 'MSFT', 'NVDA', 'XOM', 'CVX', 'CAT', 'HON']
    """
    ticker_to_sector = {}
    all_tickers = []
    for sector, tickers in sector_tickers.items():
        for t in tickers:
            ticker_to_sector[t] = sector
            all_tickers.append(t)
    return ticker_to_sector, all_tickers


def download_risk_free_rate(start, end, freq="W", ticker="^IRX"):
    """
    Download a risk-free rate proxy. Defaults to the 13-week T-Bill yield
    index (^IRX), which Yahoo Finance quotes as an annualized percentage
    (e.g. 5.10 means 5.10%/year) -- analogous to the FRED WTB3MS series
    used in the original notebook.

    Returns
    -------
    pd.Series named 'T-Bill', a *periodic* (not annualized) rate at the
    requested frequency, ready to subtract directly from stock returns.
    """
    # Reuse download_prices (handles both flat and MultiIndex yfinance
    # column layouts) rather than duplicating that logic here.
    prices = download_prices(ticker, start=start, end=end, auto_adjust=False, price_field="Close")
    raw = prices[ticker].dropna()

    periods_per_year = FREQ_MAP[freq]
    # Convert annualized % yield -> periodic decimal rate
    periodic_rate = (raw.values / 100 + 1) ** (1 / periods_per_year) - 1
    rf_daily = pd.Series(periodic_rate, index=raw.index, name="T-Bill")

    if freq == "D":
        return rf_daily

    rule = _RESAMPLE_RULE[freq]
    rf_resampled = (rf_daily + 1).resample(rule).prod() - 1
    rf_resampled.name = "T-Bill"
    return rf_resampled


def clean_prices(prices, drop_tickers=None):
    """
    Drop specified tickers, then drop any date rows with missing values so
    all remaining tickers share the same start/end date -- mirrors the
    "drop BABA, then dropna" approach in the original notebook.
    """
    df = prices.copy()
    if drop_tickers:
        df = df.drop(columns=[t for t in drop_tickers if t in df.columns])
    return df.dropna()


def to_returns(prices, freq="W"):
    """
    Convert a price DataFrame to periodic simple returns.

    freq: 'D' (daily, as-is), 'W' (weekly), or 'M' (monthly).
    Weekly/monthly returns are compounded from daily returns, matching
    the original notebook's `(1+r).resample(...).prod() - 1` approach.
    """
    daily_returns = prices.pct_change().dropna()

    if freq == "D":
        return daily_returns

    rule = _RESAMPLE_RULE[freq]
    resampled = (1 + daily_returns).resample(rule).prod() - 1
    return resampled.dropna()


def align(*frames):
    """
    Trim any number of DataFrames/Series to their common overlapping date
    range (intersection of indices). Useful after combining stock returns,
    a benchmark, and a risk-free series that may start/end on slightly
    different dates.
    """
    common_index = frames[0].index
    for f in frames[1:]:
        common_index = common_index.intersection(f.index)
    return tuple(f.loc[common_index] for f in frames)
