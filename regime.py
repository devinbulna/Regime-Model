"""
regime.py
---------
Market regime identification and multi-period Monte Carlo scenario
simulation. Adapted from the "Regime-based Simulations and Multi-Period
Portfolio Models" training notebook: L1 trend filtering to split a
return series into growth/contraction regimes, regime-conditional return
statistics, Markov regime-transition estimation, and multi-period fund
(e.g. endowment) path simulation -- refactored into the same
functions-take-data-as-arguments style as the rest of this package.
 
Typical usage
-------------
    from portfolio_optimizer import regime
 
    # 1. Identify regimes from a benchmark series (e.g. S&P 500 monthly returns)
    regimes = regime.identify_regimes(sp500_returns, lambda_value=16)
    plotting.plot_regime_shading(sp500_level, regimes)
 
    # 2. Regime-conditional statistics for your asset universe
    trans = regime.transition_matrix(regimes)
    by_regime_stats = regime.regime_summary_stats(returns, regimes, rf)
 
    # 3. Regime-aware efficient frontier (drop-in replacement for `returns`
    #    in optimize.efficient_frontier() / max_sharpe_portfolio())
    scenario_returns = regime.regime_scenario_returns(returns, regimes, n_scenarios=10000)
    frontier = optimize.efficient_frontier(scenario_returns)
 
    # 4. Multi-period fund/endowment simulation
    paths, tickers = regime.simulate_regime_paths(returns, regimes, n_periods=600, n_scenarios=5000)
    wealth = regime.simulate_fund_path(holdings, paths, spending_rate=0.05, periods_per_year=12)
"""
 
import numpy as np
import pandas as pd
 
 
def _get_cvxpy():
    """Lazy import so the rest of the package works without cvxpy installed."""
    try:
        import cvxpy as cp
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "cvxpy is required for trend-filtering regime identification. Install it with:\n"
            "    pip install cvxpy --break-system-packages\n"
            "or, inside a conda env:\n"
            "    conda install -c conda-forge cvxpy"
        ) from exc
    return cp
 
 
# ---------------------------------------------------------------------------
# Regime identification (L1 trend filtering)
# ---------------------------------------------------------------------------
 
def trend_filter(series, lambda_value=16):
    """
    L1 trend filtering: fit a piecewise-linear trend to `series` by solving
 
        minimize  ||x - beta||_2^2 + lambda * ||D @ beta||_1
 
    where D is the first-difference operator. This is the same
    trend-filtering formulation used to separate a return series into
    regimes in the training notebook (Kim, Koh, Boyd & Gorinevsky's L1
    trend filter), just parameterized as a function instead of a script.
 
    Parameters
    ----------
    series : pd.Series
        A return (or other) series to fit a trend to, e.g. monthly S&P
        500 returns.
    lambda_value : float
        Regularization strength. Larger lambda -> fewer, longer regimes
        (the fitted trend changes less easily); smaller lambda -> more,
        shorter regimes that track noise more closely. There's no single
        "correct" value -- plot a few candidates (see
        plotting.plot_trend_filter) and pick the one that best matches
        economically meaningful regime lengths for your use case.
 
        IMPORTANT -- lambda_value's right order of magnitude depends on
        the *units* of `series`, since the penalty is on an absolute
        scale: the default of 16 was calibrated against percent-scale
        returns (e.g. 0.5 meaning "0.5%"). If you're passing decimal
        returns instead (e.g. 0.005, the convention used everywhere else
        in this package, such as data.to_returns() output), either
        multiply your series by 100 before calling this function, or use
        a lambda_value roughly 100x smaller (e.g. 0.16 instead of 16) --
        otherwise the penalty term will dominate and the fit will
        collapse to a single flat trend (i.e. one "regime" for the whole
        series).
 
    Returns
    -------
    pd.Series, same index as `series`, the fitted piecewise-linear trend.
    """
    cp = _get_cvxpy()
    x = series.values.astype(float)
    n = len(x)
 
    D_full = np.diag(np.ones(n)) - np.diag(np.ones(n - 1), 1)
    D = D_full[: n - 1, :]
 
    beta = cp.Variable(n)
    lambd = cp.Parameter(nonneg=True)
    lambd.value = lambda_value
 
    objective = cp.Minimize(cp.norm(x - beta, 2) ** 2 + lambd * cp.norm(D @ beta, 1))
    cp.Problem(objective).solve()
 
    return pd.Series(beta.value, index=series.index, name="trend")
 
 
def identify_regimes(series, lambda_value=16, threshold=1e-5):
    """
    Identify a two-state regime series (+1 = growth/expansion, -1 =
    contraction) from `series` via L1 trend filtering: periods where the
    fitted trend is above `threshold` are labeled growth, else contraction.
 
    Parameters
    ----------
    series : pd.Series
        e.g. a benchmark's periodic returns.
    lambda_value : float
        See trend_filter().
    threshold : float
        Level the fitted trend must exceed to count as "growth".
 
    Returns
    -------
    pd.Series of {-1, 1}, same index as `series`, named 'regime'.
    """
    fitted = trend_filter(series, lambda_value)
    return pd.Series(
        np.where(fitted.values > threshold, 1, -1), index=series.index, name="regime"
    )
 
 
def regime_segments(regime):
    """
    Collapse a regime Series into contiguous date ranges -- handy for
    reporting/plotting "growth from X to Y, contraction from Y to Z, ...".
 
    Parameters
    ----------
    regime : pd.Series of discrete regime labels.
 
    Returns
    -------
    pd.DataFrame with columns ['start', 'end', 'regime', 'n_periods'],
    one row per contiguous run of the same regime label.
    """
    values = regime.values
    idx = regime.index
    segments = []
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            segments.append({
                "start": idx[start], "end": idx[i - 1],
                "regime": values[start], "n_periods": i - start,
            })
            start = i
    return pd.DataFrame(segments)
 
 
# ---------------------------------------------------------------------------
# Regime-conditional statistics
# ---------------------------------------------------------------------------
 
def split_returns_by_regime(returns, regime):
    """
    Split a returns DataFrame into per-regime sub-DataFrames.
 
    Parameters
    ----------
    returns : pd.DataFrame
        Periodic returns, one column per asset (e.g. from data.to_returns).
    regime : pd.Series
        Regime label per period (e.g. from identify_regimes()). Forward-
        filled onto returns.index if the two aren't already aligned one-
        to-one (e.g. regime identified from a lower-frequency series).
 
    Returns
    -------
    dict {regime_label: pd.DataFrame}, each restricted to the periods in
    that regime.
    """
    aligned = regime.reindex(returns.index).ffill()
    return {label: returns.loc[aligned == label] for label in aligned.dropna().unique()}
 
 
def transition_matrix(regime):
    """
    Estimate a Markov transition matrix from a regime label series:
    P[i, j] = probability of moving from regime i in one period to
    regime j in the next period. Works for any number of discrete
    regime labels, not just two.
 
    Parameters
    ----------
    regime : pd.Series or array-like of discrete regime labels.
 
    Returns
    -------
    pd.DataFrame, square, index/columns = sorted unique regime labels.
    Each row sums to 1 (probability of transitioning FROM that regime to
    each other regime, including staying).
    """
    values = pd.Series(regime).dropna().values
    labels = sorted(pd.unique(values))
    pos = {lab: i for i, lab in enumerate(labels)}
 
    counts = np.zeros((len(labels), len(labels)))
    for t in range(len(values) - 1):
        counts[pos[values[t]], pos[values[t + 1]]] += 1
 
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid divide-by-zero for a regime never observed departing
    probs = counts / row_sums
 
    return pd.DataFrame(probs, index=labels, columns=labels)
 
 
def regime_summary_stats(returns, regime, rf, freq="W"):
    """
    Per-regime summary statistics table (reuses stats.summary_stats), so
    you can compare e.g. annualized return/vol/Sharpe/max drawdown across
    regimes side by side for every asset.
 
    Parameters
    ----------
    returns : pd.DataFrame
    regime : pd.Series
        Regime label per period. See split_returns_by_regime().
    rf : float or pd.Series
        Periodic risk-free rate, passed through to stats.summary_stats.
    freq : str
        Passed through to stats.summary_stats.
 
    Returns
    -------
    dict {regime_label: pd.DataFrame}, each a stats.summary_stats() table
    restricted to that regime's periods.
    """
    from .stats import summary_stats
 
    by_regime = split_returns_by_regime(returns, regime)
    out = {}
    for label, sub_returns in by_regime.items():
        sub_rf = rf.reindex(sub_returns.index) if isinstance(rf, pd.Series) else rf
        out[label] = summary_stats(sub_returns, sub_rf, freq=freq)
    return out
 
 
# ---------------------------------------------------------------------------
# Monte Carlo scenario simulation
# ---------------------------------------------------------------------------
 
def simulate_regime_paths(returns, regime, n_periods=600, n_scenarios=10000, random_state=None):
    """
    Simulate multi-period, regime-switching return paths via Monte Carlo:
    each period's returns are drawn from a multivariate normal fit to
    whichever regime is "active" that scenario-period, with regimes
    switching according to the Markov transition matrix estimated from
    history (transition_matrix()). Generalizes the two-regime
    `regime_asset`/`asset_simulation` functions from the training
    notebook to any number of assets and an arbitrary simulation length.
 
    Parameters
    ----------
    returns : pd.DataFrame
        Historical periodic returns, one column per asset.
    regime : pd.Series
        Historical regime label per period. Currently only two-regime
        (e.g. {-1, 1}) inputs are supported.
    n_periods : int
        Number of periods to simulate forward (e.g. 600 = 50 years of
        monthly periods).
    n_scenarios : int
        Number of independent Monte Carlo scenario paths to draw.
    random_state : int, optional
        Seed for reproducibility.
 
    Returns
    -------
    (paths, tickers) where paths is an np.ndarray of shape
    (n_periods, n_assets, n_scenarios) of simulated periodic simple
    returns, and tickers is the list of asset names (returns.columns, in
    order) matching the middle axis.
    """
    by_regime = split_returns_by_regime(returns, regime)
    labels = list(by_regime.keys())
    if len(labels) != 2:
        raise ValueError(
            f"simulate_regime_paths currently supports exactly 2 regimes, got {len(labels)}: {labels}"
        )
 
    aligned = regime.reindex(returns.index).ffill()
    trans = transition_matrix(aligned)
    p_stay = {lab: trans.loc[lab, lab] for lab in labels}
 
    mu = {lab: by_regime[lab].mean().values for lab in labels}
    cov = {lab: by_regime[lab].cov().values for lab in labels}
    n_assets = returns.shape[1]
 
    start_label = aligned.iloc[-1]
    other = {labels[0]: labels[1], labels[1]: labels[0]}
 
    rng = np.random.default_rng(random_state)
    out = np.zeros((n_periods, n_assets, n_scenarios))
    for s in range(n_scenarios):
        current = start_label
        for t in range(n_periods):
            out[t, :, s] = rng.multivariate_normal(mu[current], cov[current])
            if rng.random() > p_stay[current]:
                current = other[current]
 
    return out, list(returns.columns)
 
 
def regime_scenario_returns(returns, regime, n_scenarios=10000, random_state=None):
    """
    Generate a single-period Monte Carlo scenario set reflecting the
    *current* (most recently observed) regime's return distribution,
    blended with the chance of switching regime within the period per the
    estimated transition matrix. The result is shaped exactly like a
    normal `returns` DataFrame, so you can drop it straight into
    optimize.efficient_frontier() / max_sharpe_portfolio() in place of
    full-history returns, for a regime-aware (rather than
    unconditional-history) efficient frontier or max-Sharpe portfolio.
 
    Parameters
    ----------
    returns : pd.DataFrame
    regime : pd.Series
    n_scenarios : int
    random_state : int, optional
 
    Returns
    -------
    pd.DataFrame, columns = returns.columns, n_scenarios rows of
    simulated periodic returns -- pass directly as `returns` to any
    optimize.py function.
    """
    paths, tickers = simulate_regime_paths(
        returns, regime, n_periods=1, n_scenarios=n_scenarios, random_state=random_state,
    )
    return pd.DataFrame(paths[0].T, columns=tickers)
 
 
def simulate_fund_path(holdings, scenario_returns, spending_rate=0.0,
                        rebalance_every=None, periods_per_year=12):
    """
    Simulate a fund's (e.g. endowment's) wealth path given fixed target
    holdings weights and a tensor of simulated periodic returns, with an
    optional annual spending draw and optional periodic rebalancing.
    Generalizes `fund_simulation` from the training notebook.
 
    Parameters
    ----------
    holdings : array-like, shape (n_assets,)
        Starting allocation weights (sum to 1 for a $1 starting fund, or
        your actual starting dollar amounts if you want dollar-valued
        output).
    scenario_returns : np.ndarray, shape (n_periods, n_assets, n_scenarios)
        Periodic simple returns, e.g. from simulate_regime_paths().
    spending_rate : float
        Fraction of wealth withdrawn once per year (applied every
        `periods_per_year` periods).
    rebalance_every : int, optional
        Rebalance back to the `holdings` weights every this many periods.
        If None (default), buy-and-hold between spending draws.
    periods_per_year : int
        Number of simulated periods per year (12 for monthly returns).
 
    Returns
    -------
    np.ndarray, shape (n_scenarios, n_years): year-end wealth for every
    scenario path.
    """
    n_periods, n_assets, n_scenarios = scenario_returns.shape
    n_years = n_periods // periods_per_year
    holdings = np.asarray(holdings, dtype=float)
    wealth_path = np.zeros((n_scenarios, n_years))
 
    for s in range(n_scenarios):
        w = holdings.copy()
        for t in range(n_periods):
            w = w * (1 + scenario_returns[t, :, s])
            if rebalance_every is not None and t % rebalance_every == 0:
                w = np.sum(w) * holdings
            if (t + 1) % periods_per_year == 0:
                w = w * (1 - spending_rate)
                wealth_path[s, (t + 1) // periods_per_year - 1] = np.sum(w)
 
    return wealth_path