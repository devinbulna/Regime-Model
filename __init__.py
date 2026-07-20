"""
portfolio_optimizer
====================

A small, dependency-light toolkit for Markowitz mean-variance portfolio
optimization on real stock data, adapted from the EDHEC "Python and
Machine Learning for Investment Management" Module 1 notebook.

Typical usage
-------------
    from portfolio_optimizer import data, stats, optimize, backtest, plotting

    prices = data.download_prices(["AAPL", "MSFT", "GOOGL", "AMZN"],
                                   start="2015-01-01", end="2024-12-31")
    returns = data.to_returns(prices, freq="W")
    rf = data.download_risk_free_rate(start="2015-01-01", end="2024-12-31",
                                       freq="W")

    summary = stats.summary_stats(returns, rf)

    frontier = optimize.efficient_frontier(returns)
    max_sharpe = optimize.max_sharpe_portfolio(returns, rf.mean())

See the README and the example notebook for a full walkthrough.
"""

from . import data
from . import stats
from . import optimize
from . import backtest
from . import plotting
from . import diversification
from . import factors
from . import regime

__all__ = ["data", "stats", "optimize", "backtest", "plotting", "diversification", "factors", "regime"]
__version__ = "0.3.0"
