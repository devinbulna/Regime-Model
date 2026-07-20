"""
stats.py
--------
Per-asset performance statistics: annualized return, volatility, Sharpe
ratio, max drawdown, alpha/beta. Direct port of the functions in the
original EDHEC notebook, generalized to accept a `freq` argument instead
of hard-coding weekly (52) data.
"""

import numpy as np
import pandas as pd

from .data import FREQ_MAP


def ann_ret(x, freq="W"):
    """Annualize a periodic return (or array of them)."""
    n = FREQ_MAP[freq]
    return (1 + x) ** n - 1


def ann_std(x, freq="W"):
    """Annualize a periodic standard deviation."""
    n = FREQ_MAP[freq]
    return x * np.sqrt(n)


def ann_geo_mean(x, freq="W"):
    """Annualized geometric mean return of a periodic return series x."""
    n_obs = len(x)
    periods = FREQ_MAP[freq]
    return np.exp(np.sum(np.log(1 + x)) * periods / n_obs) - 1


def ann_sharpe(x, rf, freq="W"):
    """
    Annualized Sharpe ratio of periodic return series x, given a periodic
    risk-free rate series/scalar rf (same frequency as x).
    """
    n_obs = len(x)
    rf_aligned = rf.reindex(x.index) if isinstance(rf, pd.Series) else rf
    excess = x - rf_aligned
    ret_expected = np.sum(excess) / n_obs
    ret_avg = np.sum(x) / n_obs
    std_dev = np.sqrt(np.sum((x - ret_avg) ** 2) / n_obs)
    periods = FREQ_MAP[freq]
    annu_ret_expected = (1 + ret_expected) ** periods - 1
    annu_std_dev = std_dev * np.sqrt(periods)
    return annu_ret_expected / annu_std_dev


def max_drawdown(x):
    """Maximum drawdown of a periodic return series x."""
    wealth = (1 + x).cumprod()
    cummax = wealth.cummax()
    drawdown = wealth / cummax - 1
    return drawdown.min()


def alpha_beta(stock_returns, market_returns, rf):
    """
    OLS alpha/beta of a stock (or DataFrame of stocks) vs. a market
    benchmark, using excess returns over the risk-free rate.

    Returns
    -------
    pd.DataFrame with columns ['Alpha', 'Beta'], one row per stock.
    """
    from sklearn.linear_model import LinearRegression

    ex_ret = stock_returns.sub(rf, axis=0)
    mkt_ex_ret = market_returns.sub(rf, axis=0)

    X = mkt_ex_ret.values.reshape(-1, 1)

    if isinstance(stock_returns, pd.Series):
        stock_returns = stock_returns.to_frame()

    results = {}
    for col in stock_returns.columns:
        y = ex_ret[col].values.reshape(-1, 1)
        reg = LinearRegression().fit(X, y)
        results[col] = {"Alpha": reg.intercept_[0], "Beta": reg.coef_[0][0]}

    return pd.DataFrame(results).T


def summary_stats(returns, rf, freq="W", n_dec=3):
    """
    One-stop summary table: annualized geometric mean, volatility, Sharpe
    ratio, and max drawdown for every column (asset) in `returns`.
    """
    out = pd.DataFrame(index=returns.columns)
    out["Geo Mean (Annu, %)"] = np.round(returns.apply(lambda x: ann_geo_mean(x, freq)) * 100, n_dec)
    out["Volatility (Annu, %)"] = np.round(ann_std(returns.std(), freq) * 100, n_dec)
    out["Sharpe Ratio (Annu)"] = np.round(returns.apply(lambda x: ann_sharpe(x, rf, freq)), n_dec)
    out["Max Drawdown (%)"] = np.round(returns.apply(max_drawdown) * 100, n_dec)
    return out
