"""
diversification.py
-------------------
Graph-based diversification analysis: learns the *sparse partial-correlation
structure* between stocks (which stocks are directly linked once you control
for every other stock's influence) via the Graphical Lasso, clusters stocks
into groups that move together, and uses that structure to build genuinely
diversified portfolios -- as a complement to (not a replacement for)
sector-based diversification in optimize.py.

Adapted from the graphicalAnalysis() / affinity-propagation workflow in the
"Graphical Analysis" training notebooks (itself adapted from the scikit-learn
stock-market structure example: https://scikit-learn.org/stable/auto_examples/
applications/plot_stock_market.html), refactored into the same style as the
rest of this package: functions take `returns` as an argument instead of
loading a global Excel file, and return data structures instead of printing.

Typical usage
-------------
    from portfolio_optimizer import diversification as div

    network = div.fit_graphical_lasso(returns)
    clusters = div.cluster_stocks(network)
    print(div.cluster_summary(clusters))

    diversified = div.select_diversified_stocks(returns, rf.mean(), clusters, n_per_cluster=2)
    max_sharpe = optimize.max_sharpe_portfolio(returns, rf.mean(), allowed_tickers=diversified)

    # Or use the Graphical Lasso covariance estimate directly in the optimizer:
    frontier = optimize.efficient_frontier(returns, cov_method="graphical_lasso")

    # Diversify by factor exposure instead of (or alongside) co-movement:
    from portfolio_optimizer import factors
    loadings = factors.loadings_for_all_assets(returns, ff_factors, method="ols")
    factor_clusters = div.factor_exposure_clusters(loadings)
    factor_diversified = div.select_diversified_stocks(returns, rf.mean(), factor_clusters, n_per_cluster=1)
    print(div.portfolio_factor_exposure(max_sharpe["weights"], loadings))
"""

import numpy as np
import pandas as pd


def fit_graphical_lasso(returns, standardize=True, max_iter=1000):
    """
    Fit a Graphical Lasso model to estimate the sparse *precision* matrix
    (inverse covariance) of `returns`. Off-diagonal zeros in the precision
    matrix mean two stocks are conditionally independent -- i.e. any
    correlation between them is fully explained by other stocks in the
    universe -- so the nonzero entries reveal the direct "edges" of the
    market's dependency structure, rather than raw (often confounded)
    pairwise correlation.

    Parameters
    ----------
    returns : pd.DataFrame
        Periodic returns, one column per asset (same shape used elsewhere
        in this package).
    standardize : bool
        If True (default), divides each column by its std dev before
        fitting, so the model learns correlation structure rather than
        covariance structure -- more efficient for structure recovery per
        the scikit-learn reference example. Recommended in almost all
        cases.
    max_iter : int
        Passed to sklearn's GraphicalLassoCV.

    Returns
    -------
    dict with:
        'covariance'   : pd.DataFrame, estimated covariance matrix
        'precision'    : pd.DataFrame, estimated precision matrix
        'partial_corr' : pd.DataFrame, precision matrix rescaled to
                          partial correlations (diagonal = 1, off-diagonal
                          in [-1, 1]) -- the standard way to read edge
                          strength between two stocks
        'model'        : the fitted sklearn GraphicalLassoCV object
    """
    from sklearn.covariance import GraphicalLassoCV

    tickers = returns.columns
    X = returns / returns.std(axis=0) if standardize else returns

    model = GraphicalLassoCV(max_iter=max_iter)
    model.fit(X.values)

    cov = pd.DataFrame(model.covariance_, index=tickers, columns=tickers)
    prec = pd.DataFrame(model.precision_, index=tickers, columns=tickers)

    d = 1 / np.sqrt(np.diag(prec.values))
    partial_corr = prec.values * d * d[:, np.newaxis]
    partial_corr = pd.DataFrame(partial_corr, index=tickers, columns=tickers)

    return {
        "covariance": cov,
        "precision": prec,
        "partial_corr": partial_corr,
        "model": model,
    }


def cluster_stocks(network, random_state=0):
    """
    Cluster stocks by affinity propagation on the Graphical Lasso
    covariance estimate, grouping stocks that co-move together into the
    same cluster -- these are the natural "don't put all your eggs in one
    basket" groupings to diversify across.

    Parameters
    ----------
    network : dict
        Output of fit_graphical_lasso().
    random_state : int
        Passed to sklearn's affinity_propagation for reproducibility.

    Returns
    -------
    dict with:
        'labels'   : pd.Series, cluster id (int, 0-indexed) per ticker
        'n_clusters' : int
        'groups'   : dict {cluster_id: [tickers]}
    """
    from sklearn.cluster import affinity_propagation

    cov = network["covariance"]
    _, labels = affinity_propagation(cov.values, random_state=random_state)
    labels = pd.Series(labels, index=cov.columns, name="cluster")

    groups = {c: labels[labels == c].index.tolist() for c in sorted(labels.unique())}

    return {"labels": labels, "n_clusters": len(groups), "groups": groups}


def cluster_summary(clusters):
    """Human-readable one-row-per-cluster summary (cluster id, size, members)."""
    rows = [
        {"cluster": c, "n_stocks": len(members), "members": ", ".join(members)}
        for c, members in clusters["groups"].items()
    ]
    return pd.DataFrame(rows).set_index("cluster")


def select_diversified_stocks(returns, rf, clusters, n_per_cluster=1, rank_by="sharpe"):
    """
    Pick a diversified subset of tickers by taking the top `n_per_cluster`
    stocks *from each cluster* -- guaranteeing representation across every
    distinct co-movement group, rather than letting a Sharpe-only ranking
    (see optimize.select_stocks_by_count) concentrate picks in a single
    cluster that happens to have had the best recent numbers.

    Parameters
    ----------
    returns : pd.DataFrame
    rf : float
        Periodic risk-free rate, e.g. TBill.mean().
    clusters : dict
        Output of cluster_stocks() -- or factor_exposure_clusters(), which
        returns the same {'labels', 'n_clusters', 'groups'} shape.
    n_per_cluster : int
        How many top-ranked stocks to keep from each cluster. If a cluster
        has fewer members than this, every member of that cluster is kept.
    rank_by : "sharpe" or "vol"
        "sharpe" (default) keeps the highest-Sharpe stocks per cluster.
        "vol" keeps the lowest-volatility stocks per cluster instead.

    Returns
    -------
    list[str] of selected tickers -- pass this as `allowed_tickers=` to
    optimize.max_sharpe_portfolio() or optimize.efficient_frontier() to
    build the rest of the analysis restricted to a cluster-diversified set.
    """
    mean_ret = returns.mean()
    vol = returns.std()
    sharpe = (mean_ret - rf) / vol

    if rank_by not in ("sharpe", "vol"):
        raise ValueError(f"rank_by must be 'sharpe' or 'vol', got {rank_by!r}")
    score = sharpe if rank_by == "sharpe" else -vol

    selected = []
    for members in clusters["groups"].values():
        members_in_returns = [m for m in members if m in score.index]
        ranked = score.loc[members_in_returns].sort_values(ascending=False)
        selected += ranked.head(n_per_cluster).index.tolist()

    # preserve original column order for readability downstream
    return [t for t in returns.columns if t in selected]


# ---------------------------------------------------------------------------
# Factor-model-based diversification
# ---------------------------------------------------------------------------
#
# The functions above diversify by *historical co-movement* (Graphical
# Lasso + clustering on returns). The functions below add a complementary,
# *factor-exposure* lens: two stocks can look uncorrelated historically and
# still share the same underlying risk drivers (e.g. both are high-beta
# growth names), or look correlated and still have very different factor
# exposures. Pair this with factors.py (loadings_for_all_assets) to
# diversify across factor exposures rather than (or in addition to) raw
# co-movement or sector labels.

def factor_exposure_clusters(loadings_df, random_state=0, damping=0.75):
    """
    Cluster stocks by the *shape* of their factor exposure (e.g. Mkt-RF,
    SMB, HML, RMW, CMA loadings from factors.loadings_for_all_assets),
    rather than by historical return co-movement. Two stocks land in the
    same cluster here if they lean on the same risk factors in similar
    proportions, even if their raw historical returns aren't very
    correlated.

    Parameters
    ----------
    loadings_df : pd.DataFrame
        Output of factors.loadings_for_all_assets(...) or
        factors.compare_methods(...) sliced to one method's column set --
        rows = factors (plus 'Alpha', 'R2', 'Adj R2'), columns = tickers.
        Only factor-loading rows are used for clustering; 'Alpha', 'R2',
        and 'Adj R2' rows are dropped automatically if present.
    random_state : int
        Passed to sklearn's affinity_propagation for reproducibility.
    damping : float
        Affinity propagation damping factor (0.5-1.0). Factor-loading
        profiles are often more similar to each other across the board
        than return series are, which can make affinity propagation
        converge slowly or find only 1-2 clusters at the default damping;
        raising it (closer to 1.0) generally stabilizes convergence.

    Returns
    -------
    dict with the same shape as cluster_stocks(): 'labels' (pd.Series,
    cluster id per ticker), 'n_clusters', 'groups' (dict {cluster_id:
    [tickers]}).
    """
    from sklearn.cluster import affinity_propagation
    from sklearn.metrics import pairwise_distances

    drop_rows = [r for r in ("Alpha", "R2", "Adj R2") if r in loadings_df.index]
    exposures = loadings_df.drop(index=drop_rows)

    # Standardize each factor's loadings across stocks so no single factor
    # (e.g. a large-scale market beta) dominates the distance purely from
    # units, before turning distance into an affinity-propagation similarity.
    exposures_std = (exposures.T - exposures.T.mean()) / exposures.T.std().replace(0, 1)
    similarity = -pairwise_distances(exposures_std.values, metric="euclidean")

    _, labels = affinity_propagation(similarity, random_state=random_state, damping=damping)
    labels = pd.Series(labels, index=exposures.columns, name="cluster")

    groups = {c: labels[labels == c].index.tolist() for c in sorted(labels.unique())}

    return {"labels": labels, "n_clusters": len(groups), "groups": groups}


def portfolio_factor_exposure(weights, loadings_df):
    """
    Aggregate a portfolio's factor exposure as the weight-weighted average
    of each holding's factor loadings -- a diagnostic to check whether an
    allocation that looks diversified in *stock count* is secretly
    concentrated in one or two underlying risk factors (e.g. all your
    "diversified" picks turn out to be high market-beta growth names).

    Parameters
    ----------
    weights : pd.Series
        Per-stock portfolio weights, indexed by ticker (e.g. from
        optimize.max_sharpe_portfolio()['weights']).
    loadings_df : pd.DataFrame
        Output of factors.loadings_for_all_assets(...); rows = factors
        (plus 'Alpha', 'R2', 'Adj R2'), columns = tickers. Only tickers
        present in both `weights` and `loadings_df` are used, and weights
        are NOT renormalized -- if your allocation only partially overlaps
        the loadings universe, the result understates true exposure.

    Returns
    -------
    pd.Series indexed by factor (plus 'Alpha'), the portfolio's net
    exposure to each factor. 'R2'/'Adj R2' rows are dropped since they
    don't aggregate linearly across stocks.
    """
    drop_rows = [r for r in ("R2", "Adj R2") if r in loadings_df.index]
    exposures = loadings_df.drop(index=drop_rows)

    common = weights.index.intersection(exposures.columns)
    if len(common) == 0:
        raise ValueError("No overlapping tickers between weights and loadings_df.")

    return exposures[common] @ weights.loc[common]

