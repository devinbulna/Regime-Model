"""
optimize.py
-----------
Markowitz mean-variance optimization: single target-return portfolios,
the full efficient frontier, and the maximum-Sharpe-ratio (tangency)
portfolio. Long-only (no shorting), fully-invested (weights sum to 1).

Direct generalization of the MarkPortOpt / MaxSR functions from the
original EDHEC notebook -- same math, packaged as reusable functions
that take `returns` and `rf` as arguments instead of relying on globals.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .stats import ann_ret, ann_std


def portfolio_return(w, mean_returns):
    return w @ mean_returns


def portfolio_vol(w, cov_matrix):
    return np.sqrt(w @ cov_matrix @ w)


def covariance_matrix(returns, cov_method="sample"):
    """
    Estimate the covariance matrix of `returns`.

    Parameters
    ----------
    returns : pd.DataFrame
    cov_method : "sample", "shrinkage", or "graphical_lasso"
        "sample" (default): the plain sample covariance matrix
        (returns.cov()), same as the original notebook.

        "shrinkage": Ledoit-Wolf shrinkage, which blends the sample
        covariance matrix toward a more stable, structured target. This
        is strongly recommended whenever your number of return
        observations isn't comfortably larger than your number of
        assets (as a rule of thumb, aim for at least 3-5x more
        observations than assets; e.g. 50 stocks really wants 150-250+
        return periods). With too few observations, the raw sample
        covariance matrix is very noisy, and mean-variance optimization
        will latch onto that noise -- producing efficient frontiers that
        look unrealistically linear/steep and portfolios concentrated in
        just a couple of names. Shrinkage doesn't add data, but it
        meaningfully reduces how much the optimizer can be fooled by
        estimation error.

        "graphical_lasso": estimates a *sparse* covariance/precision
        matrix via the Graphical Lasso (see diversification.py), which
        assumes many stock pairs are conditionally independent once you
        control for the rest of the universe. Like shrinkage, this is a
        regularized/stabilized estimate rather than the raw sample
        covariance -- but it also gives you an interpretable dependency
        structure (diversification.fit_graphical_lasso /
        diversification.cluster_stocks) alongside the number. Requires
        enough observations for GraphicalLassoCV's cross-validation to
        run (works best with a similar or larger observation count than
        "shrinkage" needs).

    Returns
    -------
    pd.DataFrame, same shape/index/columns as returns.cov()
    """
    if cov_method == "sample":
        return returns.cov()

    if cov_method == "shrinkage":
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf().fit(returns.values)
        return pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)

    if cov_method == "graphical_lasso":
        from .diversification import fit_graphical_lasso
        return fit_graphical_lasso(returns, standardize=False)["covariance"]

    raise ValueError(
        f"cov_method must be 'sample', 'shrinkage', or 'graphical_lasso', got {cov_method!r}"
    )


def _build_sector_constraints(columns, ticker_to_sector, sector_bounds):
    """
    Build scipy 'ineq' constraint dicts enforcing per-sector min/max
    allocation.

    Parameters
    ----------
    columns : iterable of tickers, in the same order as the weight vector w
    ticker_to_sector : dict {ticker: sector_name}
    sector_bounds : dict {sector_name: (min_weight, max_weight)}
        Either bound can be None to leave that side unconstrained, e.g.
        {"Tech": (0.10, 0.50), "Energy": (None, 0.30)} means Tech must be
        between 10% and 50% of the portfolio, Energy at most 30% with no
        floor.

    Returns
    -------
    list of constraint dicts, ready to append to a scipy `minimize` call.

    Raises
    ------
    ValueError if a sector name in sector_bounds doesn't match any ticker
    in ticker_to_sector (likely a typo), or if min > max for a sector.
    """
    columns = list(columns)
    known_sectors = set(ticker_to_sector.get(t) for t in columns)

    cons = []
    for sector, (lo, hi) in sector_bounds.items():
        if sector not in known_sectors:
            raise ValueError(
                f"sector_bounds has '{sector}', which doesn't match any "
                f"sector in ticker_to_sector. Known sectors: {sorted(s for s in known_sectors if s)}"
            )
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"sector_bounds['{sector}'] has min ({lo}) > max ({hi})")

        idx = np.array([i for i, t in enumerate(columns) if ticker_to_sector.get(t) == sector])

        if lo is not None:
            cons.append({"type": "ineq", "fun": (lambda w, idx=idx, lo=lo: np.sum(w[idx]) - lo)})
        if hi is not None:
            cons.append({"type": "ineq", "fun": (lambda w, idx=idx, hi=hi: hi - np.sum(w[idx]))})

    return cons


def _check_sector_args(ticker_to_sector, sector_bounds):
    if sector_bounds and not ticker_to_sector:
        raise ValueError("sector_bounds was given but ticker_to_sector was not -- both are required together.")


def _restrict_universe(returns, allowed_tickers):
    """
    Restrict `returns` to just `allowed_tickers`, preserving the
    original column order they appear in. Returns the unmodified
    DataFrame if allowed_tickers is None.
    """
    if allowed_tickers is None:
        return returns
    allowed_set = set(allowed_tickers)
    missing = allowed_set - set(returns.columns)
    if missing:
        raise ValueError(f"allowed_tickers has tickers not found in returns.columns: {sorted(missing)}")
    kept = [t for t in returns.columns if t in allowed_set]
    return returns[kept]


def _expand_weights(w, sub_columns, full_columns):
    """
    Expand a weight vector solved on a restricted ticker subset back out
    to the full universe, filling 0 for every excluded ticker. Used so
    that allowed_tickers=... results stay compatible with sector_weights,
    backtest_allocations, plotting, etc., which expect the full universe.
    """
    full = pd.Series(0.0, index=full_columns)
    full.loc[list(sub_columns)] = w
    return full.values


def min_variance_for_target_return(returns, target_return, silent=True,
                                    ticker_to_sector=None, sector_bounds=None,
                                    allowed_tickers=None, cov_method="sample"):
    """
    Solve: minimize portfolio variance subject to
        sum(w) == 1, w >= 0, w @ mean_returns >= target_return
        (+ optional per-sector min/max allocation constraints)
        (+ optional restriction to a fixed subset of tickers)

    Parameters
    ----------
    returns : pd.DataFrame
        Periodic returns, one column per asset.
    target_return : float
        Target periodic (not annualized) return, e.g. 0.002 for 0.2%/week.
    ticker_to_sector : dict, optional
        {ticker: sector_name}, e.g. from data.build_sector_map(). Required
        if sector_bounds is given.
    sector_bounds : dict, optional
        {sector_name: (min_weight, max_weight)}. See
        _build_sector_constraints for details. Bounds are on total
        portfolio weight (0-1), not percent.
    allowed_tickers : list[str], optional
        If given, only these tickers may receive nonzero weight -- all
        others are excluded before solving. Use select_stocks_by_count()
        to pick which tickers to allow based on a target portfolio size.
        The returned weight vector still covers the full original
        universe (0 for excluded tickers), so downstream functions
        (sector_weights, backtest, plotting) work unchanged.
    cov_method : "sample" or "shrinkage"
        See covariance_matrix(). Use "shrinkage" when you have many
        assets relative to your number of return observations -- it
        stabilizes an otherwise noisy efficient frontier.

    Returns
    -------
    scipy.optimize.OptimizeResult (with 'x' expanded to the full
    universe if allowed_tickers was given)
    """
    _check_sector_args(ticker_to_sector, sector_bounds)
    full_columns = returns.columns
    sub_returns = _restrict_universe(returns, allowed_tickers)

    mean_returns = sub_returns.mean()
    cov_matrix = covariance_matrix(sub_returns, cov_method)
    n = len(sub_returns.columns)

    cons = [
        {"type": "ineq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq", "fun": lambda w: 1.0 - np.sum(w)},
        {"type": "ineq", "fun": lambda w: w},
        {"type": "ineq", "fun": lambda w: portfolio_return(w, mean_returns) - target_return},
    ]
    if sector_bounds:
        cons += _build_sector_constraints(sub_returns.columns, ticker_to_sector, sector_bounds)

    w0 = np.ones(n)
    sol = minimize(lambda w: portfolio_vol(w, cov_matrix), w0, method="SLSQP", constraints=cons)

    if not silent and not sol["success"]:
        print("WARNING: optimizer did not exit successfully for target return", target_return)

    if allowed_tickers is not None:
        sol["x"] = _expand_weights(sol["x"], sub_returns.columns, full_columns)

    return sol


def efficient_frontier(returns, target_returns=None, num_points=14,
                        ticker_to_sector=None, sector_bounds=None,
                        allowed_tickers=None, cov_method="sample"):
    """
    Sweep a range of target returns and solve the minimum-variance
    portfolio for each, tracing out the efficient frontier.

    Parameters
    ----------
    returns : pd.DataFrame
    target_returns : array-like, optional
        Explicit periodic target returns to solve for. If omitted, a
        range is auto-generated between the min and max single-asset
        mean returns (computed over allowed_tickers only, if given).
    num_points : int
        Number of points to generate if target_returns is not given.
    ticker_to_sector, sector_bounds : optional
        See min_variance_for_target_return -- pass both to constrain
        every point on the frontier to respect sector min/max weights.
    allowed_tickers : list[str], optional
        Restrict every point on the frontier to this fixed subset of
        tickers. See min_variance_for_target_return and
        select_stocks_by_count.
    cov_method : "sample" or "shrinkage"
        See covariance_matrix(). Recommended: "shrinkage" whenever your
        number of assets is a meaningful fraction of your number of
        return observations -- it directly addresses an efficient
        frontier that looks unrealistically linear or steep, which is a
        symptom of a noisy, poorly-estimated covariance matrix rather
        than a modeling bug.

    Returns
    -------
    dict with keys:
        'vol'        : np.ndarray of portfolio volatilities
        'ret'        : np.ndarray of portfolio expected returns
        'weights'    : pd.DataFrame, one column per successful target
                        return, indexed by asset (full universe)
        'target_returns': the target returns that succeeded

    Note: if sector_bounds or allowed_tickers make some target returns
    infeasible, those points are silently dropped, same as any other
    failed solve -- check len(result['target_returns']) if you want to
    confirm how many succeeded.
    """
    _check_sector_args(ticker_to_sector, sector_bounds)
    sub_returns = _restrict_universe(returns, allowed_tickers)
    mean_returns_full = returns.mean()
    mean_returns_sub = sub_returns.mean()

    if target_returns is None:
        lo, hi = mean_returns_sub.min(), mean_returns_sub.max()
        target_returns = np.linspace(lo, hi, num_points)

    vols, rets, weights_list, kept_targets = [], [], [], []

    for r in target_returns:
        sol = min_variance_for_target_return(
            returns, r, ticker_to_sector=ticker_to_sector, sector_bounds=sector_bounds,
            allowed_tickers=allowed_tickers, cov_method=cov_method,
        )
        if sol["success"]:
            vols.append(sol["fun"])
            rets.append(portfolio_return(sol["x"], mean_returns_full))
            weights_list.append(sol["x"])
            kept_targets.append(r)

    weights_df = pd.DataFrame(
        np.array(weights_list).T, index=returns.columns,
        columns=[f"{ann_ret(r)*100:.1f}%" for r in kept_targets],
    )

    return {
        "vol": np.array(vols),
        "ret": np.array(rets),
        "weights": weights_df,
        "target_returns": np.array(kept_targets),
    }


def max_sharpe_portfolio(returns, rf, silent=True, ticker_to_sector=None, sector_bounds=None,
                          allowed_tickers=None, cov_method="sample"):
    """
    Solve for the long-only, fully-invested portfolio that maximizes the
    (non-annualized) Sharpe ratio: mean(excess return) / vol.

    Parameters
    ----------
    returns : pd.DataFrame
    rf : float
        Periodic (not annualized) risk-free rate, e.g. TBill.mean().
    ticker_to_sector : dict, optional
        {ticker: sector_name}, e.g. from data.build_sector_map(). Required
        if sector_bounds is given.
    sector_bounds : dict, optional
        {sector_name: (min_weight, max_weight)}, e.g.
        {"Tech": (0.10, 0.50), "Energy": (None, 0.30)}. Either bound can
        be None to leave that side unconstrained. Bounds are on total
        portfolio weight (0-1), not percent.
    allowed_tickers : list[str], optional
        Restrict the optimization to this fixed subset of tickers. See
        select_stocks_by_count() for picking a subset by target count.
    cov_method : "sample" or "shrinkage"
        See covariance_matrix().

    Returns
    -------
    dict with keys 'weights' (pd.Series over the full universe, 0 for
    any excluded ticker), 'vol', 'ret', 'sharpe' (all periodic; use
    stats.ann_ret / stats.ann_std to annualize).
    """
    _check_sector_args(ticker_to_sector, sector_bounds)
    full_columns = returns.columns
    sub_returns = _restrict_universe(returns, allowed_tickers)

    mean_returns = sub_returns.mean()
    cov_matrix = covariance_matrix(sub_returns, cov_method)
    n = len(sub_returns.columns)

    def neg_sharpe(w):
        excess = sub_returns.values @ w - rf
        return -(excess.mean()) / portfolio_vol(w, cov_matrix.values)

    bounds = tuple((0, 1) for _ in range(n))
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if sector_bounds:
        cons += _build_sector_constraints(sub_returns.columns, ticker_to_sector, sector_bounds)

    w0 = np.ones(n)

    sol = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=cons)

    if not silent and not sol["success"]:
        print("WARNING: optimizer did not exit successfully for max-Sharpe problem")

    w_opt = sol["x"]
    vol = portfolio_vol(w_opt, cov_matrix.values)
    ret = portfolio_return(w_opt, mean_returns.values)
    sharpe = (ret - rf) / vol

    if allowed_tickers is not None:
        w_opt_full = _expand_weights(w_opt, sub_returns.columns, full_columns)
    else:
        w_opt_full = w_opt

    return {
        "weights": pd.Series(w_opt_full, index=full_columns),
        "vol": vol,
        "ret": ret,
        "sharpe": sharpe,
        "raw_result": sol,
    }


def equal_weight_portfolio(returns):
    """Simple 1/N benchmark portfolio."""
    n = len(returns.columns)
    return pd.Series(np.ones(n) / n, index=returns.columns)


def sector_weights(weights, ticker_to_sector):
    """
    Roll up per-stock weights into per-sector totals.

    Parameters
    ----------
    weights : pd.Series
        Per-stock weights, indexed by ticker (e.g. from
        max_sharpe_portfolio()['weights'] or a column of
        efficient_frontier()['weights']).
    ticker_to_sector : dict
        {ticker: sector_name}, e.g. from data.build_sector_map().

    Returns
    -------
    pd.Series indexed by sector name, summing to the same total as
    `weights` (1.0 for a fully-invested portfolio), sorted descending.
    """
    sectors = weights.index.map(lambda t: ticker_to_sector.get(t, "Unknown"))
    return weights.groupby(sectors).sum().sort_values(ascending=False)


def sector_weights_table(weights_df, ticker_to_sector):
    """
    Apply sector_weights() across every column of a weights DataFrame at
    once -- e.g. every point on the efficient frontier plus maxSR/Equal.

    Parameters
    ----------
    weights_df : pd.DataFrame
        One column per allocation, indexed by ticker (e.g.
        efficient_frontier()['weights'] with extra columns appended).
    ticker_to_sector : dict

    Returns
    -------
    pd.DataFrame, one row per sector, one column per allocation.
    """
    return weights_df.apply(lambda col: sector_weights(col, ticker_to_sector))


def select_stocks_by_count(returns, rf, stock_count, ticker_to_sector=None, sector_bounds=None,
                            cov_method="sample"):
    """
    Decide which tickers to keep for a target portfolio size, similar in
    spirit to sector_bounds but constraining the *number of holdings*
    instead of sector weight.

    Important limitation: a true "hold exactly/at most N stocks"
    constraint is a cardinality constraint -- it requires mixed-integer
    optimization (choosing which subset of tickers to use), which scipy's
    SLSQP solver (continuous variables only) cannot express directly.
    This function instead uses the standard practical workaround:

        1. Solve the ordinary (optionally sector-constrained) max-Sharpe
           problem across the *full* ticker universe.
        2. Rank tickers by the weight that solve assigned them.
        3. Keep the top N.

    This is not guaranteed to find the single best N-stock subset out of
    every possible combination (that would require a MIQP solver such as
    cvxpy + a mixed-integer backend), but in practice tracks it closely,
    since a continuous mean-variance solve already tends to concentrate
    weight in the names that contribute most to the Sharpe ratio.

    Parameters
    ----------
    returns : pd.DataFrame
    rf : float
        Periodic risk-free rate, e.g. TBill.mean().
    stock_count : int or (min_stocks, max_stocks) tuple
        If an int, selects exactly that many tickers (or fewer, if the
        universe itself is smaller).
        If a tuple, min_stocks/max_stocks bound how many tickers are
        kept; either side can be None. The number kept is the number
        that had non-negligible weight (> 0.1%) in the initial solve,
        clipped into [min_stocks, max_stocks] -- so a wide (min, max)
        range with a naturally concentrated solve may keep fewer than
        max_stocks, and a very diversified solve may keep more than
        min_stocks.
    ticker_to_sector, sector_bounds : optional
        Passed through to the initial max_sharpe_portfolio() solve, so
        the ranking used for selection already respects your sector caps
        and floors.
    cov_method : "sample" or "shrinkage"
        See covariance_matrix(). Recommended "shrinkage" for the same
        reasons as elsewhere when assets are numerous relative to your
        observation count.

    Returns
    -------
    list[str] of selected tickers, ranked largest-weight first. Pass
    this as `allowed_tickers=` to max_sharpe_portfolio() or
    efficient_frontier() to build the rest of the analysis restricted to
    exactly this set.
    """
    initial = max_sharpe_portfolio(
        returns, rf, ticker_to_sector=ticker_to_sector, sector_bounds=sector_bounds,
        cov_method=cov_method, silent=True,
    )
    ranked = initial["weights"].sort_values(ascending=False)

    if isinstance(stock_count, (tuple, list)):
        min_n, max_n = stock_count
        n = int((ranked > 0.001).sum())
        if min_n is not None:
            n = max(n, min_n)
        if max_n is not None:
            n = min(n, max_n)
        n = max(n, 1)
    else:
        n = int(stock_count)

    n = min(n, len(ranked))
    return ranked.head(n).index.tolist()
