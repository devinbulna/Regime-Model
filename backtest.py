"""
backtest.py
-----------
Buy-and-hold backtesting of one or more portfolio allocations against
actual historical returns. Direct port of the portRet_BH function from
the original EDHEC notebook.
"""

import numpy as np
import pandas as pd

from .stats import ann_geo_mean, ann_std, ann_sharpe, max_drawdown


def buy_and_hold_returns(weights, returns):
    """
    Simulate a buy-and-hold strategy: invest according to `weights` once,
    then let asset drift (no rebalancing) as prices move.

    Parameters
    ----------
    weights : pd.Series or np.ndarray, indexed/ordered like returns.columns
    returns : pd.DataFrame of periodic returns over the backtest window

    Returns
    -------
    pd.Series of portfolio returns for each period, indexed like `returns`.
    """
    w = weights.values if isinstance(weights, pd.Series) else np.asarray(weights)
    n_periods = returns.shape[0]
    port_returns = np.zeros(n_periods)

    holdings = w * 1.0  # initial wealth = 1, split per weights
    for i in range(n_periods):
        period_returns = returns.iloc[i].values
        new_holdings = (1 + period_returns) * holdings
        port_returns[i] = (new_holdings.sum() - holdings.sum()) / holdings.sum()
        holdings = new_holdings

    return pd.Series(port_returns, index=returns.index)


def backtest_allocations(weights_df, returns, rf, freq="W", n_dec=2):
    """
    Run buy_and_hold_returns for every column (allocation) in weights_df,
    then summarize performance for each.

    Parameters
    ----------
    weights_df : pd.DataFrame
        One column per allocation to test (e.g. from
        optimize.efficient_frontier()['weights'], plus max-Sharpe and
        equal-weight columns appended).
    returns : pd.DataFrame
        Periodic returns over the backtest window, same assets/order as
        weights_df's index.
    rf : pd.Series
        Periodic risk-free rate over the same backtest window.

    Returns
    -------
    (portfolio_returns, summary) : (pd.DataFrame, pd.DataFrame)
        portfolio_returns has one column per allocation with periodic
        returns; summary has the usual Geo Mean / Std / Sharpe / MaxDD
        stats for each allocation.
    """
    port_returns = pd.DataFrame(index=returns.index, columns=weights_df.columns, dtype=float)

    for col in weights_df.columns:
        port_returns[col] = buy_and_hold_returns(weights_df[col], returns)

    summary = pd.DataFrame(index=weights_df.columns)
    summary["Geo Mean (Annu, %)"] = np.round(port_returns.apply(lambda x: ann_geo_mean(x, freq)) * 100, n_dec)
    summary["Std (Annu, %)"] = np.round(ann_std(port_returns.std(), freq) * 100, n_dec)
    summary["Sharpe Ratio (Annu)"] = np.round(port_returns.apply(lambda x: ann_sharpe(x, rf, freq)), n_dec)
    summary["Max Drawdown (%)"] = np.round(port_returns.apply(max_drawdown) * 100, n_dec)

    return port_returns, summary
