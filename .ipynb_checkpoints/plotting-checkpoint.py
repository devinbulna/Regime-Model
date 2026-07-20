"""
plotting.py
-----------
Matplotlib helpers for visualizing the efficient frontier, the max-Sharpe
and equal-weight portfolios, and allocation breakdowns.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.collections import LineCollection

from .stats import ann_ret, ann_std


def plot_efficient_frontier(vol, ret, freq="W", max_sharpe_point=None,
                             equal_weight_point=None, benchmark_point=None,
                             benchmark_label="Benchmark", title="Efficient Frontier",
                             figsize=(11, 6)):
    """
    Plot the efficient frontier, optionally overlaying the max-Sharpe
    portfolio, equal-weight portfolio, and a benchmark (e.g. S&P 500).

    vol, ret : array-like of periodic (not annualized) vol/return pairs
               tracing the frontier (e.g. from optimize.efficient_frontier).
    max_sharpe_point, equal_weight_point, benchmark_point : (vol, ret) tuples
               of periodic values, optional.
    """
    plt.figure(figsize=figsize)
    plt.plot(ann_std(vol, freq), ann_ret(ret, freq), "ro--", label="Efficient Frontier")

    if max_sharpe_point is not None:
        v, r = max_sharpe_point
        plt.plot(ann_std(v, freq), ann_ret(r, freq), "g*", markersize=15, label="Max Sharpe")

    if equal_weight_point is not None:
        v, r = equal_weight_point
        plt.plot(ann_std(v, freq), ann_ret(r, freq), "bs", markersize=10, label="Equal Weight")

    if benchmark_point is not None:
        v, r = benchmark_point
        plt.plot(ann_std(v, freq), ann_ret(r, freq), "md", markersize=10, label=benchmark_label)

    plt.xlabel("Annualized Volatility")
    plt.ylabel("Annualized Return")
    plt.grid(True, linestyle="--")
    plt.legend(bbox_to_anchor=(1, 1), loc="upper left")
    plt.title(title)
    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    plt.gca().xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    plt.tight_layout()
    plt.show()


def plot_allocation(weights, title="Portfolio Allocation", figsize=(8, 8)):
    """Pie chart of a single portfolio's weights (drops near-zero slices)."""
    w = weights[weights > 0.005]  # drop dust allocations for readability
    plt.figure(figsize=figsize)
    plt.pie(w.values, labels=w.index, autopct="%1.1f%%", startangle=90)
    plt.title(title)
    plt.axis("equal")
    plt.tight_layout()
    plt.show()


def plot_sector_allocation(sector_weights, title="Sector Allocation", figsize=(8, 8)):
    """
    Pie chart of sector-level weights. Takes the output of
    optimize.sector_weights() directly.
    """
    plot_allocation(sector_weights, title=title, figsize=figsize)


def plot_correlation_network(network, clusters, edge_threshold=0.02, random_state=0,
                              title="Stock Correlation Network", figsize=(12, 7)):
    """
    Plot the Graphical Lasso dependency network: one node per stock,
    positioned by a 2D MDS embedding of the partial-correlation
    structure, colored by cluster, with edges drawn between stocks that
    have a nonzero direct partial correlation (edge thickness/color =
    strength of that link).

    Parameters
    ----------
    network : dict
        Output of diversification.fit_graphical_lasso().
    clusters : dict
        Output of diversification.cluster_stocks(network).
    edge_threshold : float
        Minimum |partial correlation| for an edge to be drawn. Small
        near-zero entries are Graphical Lasso noise, not real structure.
    random_state : int
        Passed to sklearn's MDS embedding for reproducibility.
    """
    from sklearn import manifold

    names = network["partial_corr"].columns.to_numpy()
    partial_corr = network["partial_corr"].values
    labels = clusters["labels"].loc[names].values
    n_labels = labels.max()

    node_position_model = manifold.MDS(n_components=2, random_state=random_state,
                                        dissimilarity="precomputed", normalized_stress="auto",
                                        n_init=4)
    embedding = node_position_model.fit_transform(1 - np.abs(partial_corr)).T

    color_list = plt.cm.jet(np.linspace(0, 1, n_labels + 1))
    node_colors = [color_list[l] for l in labels]

    d = 1 / np.sqrt(np.diag(np.abs(partial_corr)) + 1e-12)
    non_zero = np.abs(np.triu(partial_corr, k=1)) > edge_threshold

    fig = plt.figure(figsize=figsize, facecolor="w")
    ax = plt.axes([0.02, 0.02, 0.8, 0.94])
    plt.axis("off")

    plt.scatter(embedding[0], embedding[1], s=400 * d ** 2, c=node_colors)

    start_idx, end_idx = np.where(non_zero)
    segments = [[embedding[:, s], embedding[:, e]] for s, e in zip(start_idx, end_idx)]
    values = np.abs(partial_corr[non_zero])
    val_max = values.max() if len(values) else 1.0
    lc = LineCollection(segments, zorder=0, cmap=plt.cm.hot_r,
                         norm=plt.Normalize(0, 0.7 * val_max))
    lc.set_array(values)
    lc.set_linewidths(np.minimum(15 * values, 5))
    ax.add_collection(lc)
    fig.colorbar(lc, ax=ax, fraction=0.04, pad=0.02, label="Partial correlation strength")

    for name, label, (x, y) in zip(names, labels, embedding.T):
        plt.text(x, y, name, size=9, ha="center", va="center",
                  bbox=dict(facecolor="w", edgecolor=plt.cm.jet(label / max(n_labels, 1)), alpha=0.7))

    pad_x = 0.15 * (embedding[0].max() - embedding[0].min() + 1e-9)
    pad_y = 0.15 * (embedding[1].max() - embedding[1].min() + 1e-9)
    plt.xlim(embedding[0].min() - pad_x, embedding[0].max() + pad_x)
    plt.ylim(embedding[1].min() - pad_y, embedding[1].max() + pad_y)
    plt.title(title)
    plt.show()


def plot_regime_shading(series, regime, title="Regime Plot", figsize=(12, 6), log_scale=False):
    """
    Plot a level/return series with background shading marking each
    regime -- green for the higher-numbered/positive regime label, red
    for the lower/negative one. Generalizes the two-color SP500 regime
    plot from the training notebook to any series + two-state regime
    Series (e.g. from regime.identify_regimes()).

    Parameters
    ----------
    series : pd.Series
        The series to plot (e.g. a total-return index level).
    regime : pd.Series
        Two-state regime labels, aligned or reindexable onto series.index
        (e.g. from regime.identify_regimes()).
    log_scale : bool
        Plot the y-axis on a log scale -- useful for a total-return index
        spanning decades.
    """
    aligned = regime.reindex(series.index).ffill()
    labels = sorted(aligned.dropna().unique())
    if len(labels) != 2:
        raise ValueError(
            f"plot_regime_shading expects exactly 2 regime labels, got {labels}. "
            "This usually means identify_regimes()/trend_filter() over-smoothed and found "
            "only one regime for the whole series -- try a smaller lambda_value. Note: "
            "lambda_value's right scale depends on the input series' units (it was "
            "calibrated for percent-scale returns, e.g. 0.5 meaning 0.5%% -- if you're "
            "passing decimal returns, e.g. 0.005, try lambda_value ~100x smaller, or "
            "multiply your returns by 100 before calling identify_regimes())."
        )
    high_label, low_label = labels[1], labels[0]

    fig, ax = plt.subplots(figsize=figsize)
    n = len(series)
    x = np.arange(n)

    start = 0
    for i in range(1, n + 1):
        if i == n or aligned.iloc[i] != aligned.iloc[start]:
            color = "green" if aligned.iloc[start] == high_label else "red"
            ax.axvspan(x[start], x[i - 1], color=color, alpha=0.15)
            start = i

    ax.plot(x, series.values, color="black", linewidth=1)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xticks(x[:: max(n // 10, 1)])
    ax.set_xticklabels([series.index[i].strftime("%Y") for i in x[:: max(n // 10, 1)]])
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_trend_filter(series, fitted, title="Trend Filter", figsize=(11, 6)):
    """
    Plot an original series against its fitted trend-filter output (see
    regime.trend_filter()) -- the standard "does this lambda look right"
    diagnostic plot.
    """
    plt.figure(figsize=figsize)
    plt.plot(series.index, series.values, alpha=0.4, label="Original Series")
    plt.plot(fitted.index, fitted.values, label="Fitted Trend", linewidth=2)
    plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.xlabel("Date")
    plt.ylabel("Return")
    plt.legend(loc="best")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_wealth_fan(wealth_path, title="Simulated Fund Wealth (Fan Chart)", figsize=(11, 6),
                     percentiles=(5, 25, 50, 75, 95)):
    """
    Fan chart of simulated fund wealth paths over time -- median plus
    percentile bands -- from regime.simulate_fund_path() output.

    Parameters
    ----------
    wealth_path : np.ndarray, shape (n_scenarios, n_years)
        Output of regime.simulate_fund_path().
    percentiles : tuple of int
        Percentile bands to show, must be an odd-length, symmetric-around-
        median sequence, e.g. (5, 25, 50, 75, 95).
    """
    years = np.arange(1, wealth_path.shape[1] + 1)
    bands = {p: np.percentile(wealth_path, p, axis=0) for p in percentiles}
    mid = percentiles[len(percentiles) // 2]

    plt.figure(figsize=figsize)
    n_pairs = len(percentiles) // 2
    for i in range(n_pairs):
        lo, hi = percentiles[i], percentiles[-(i + 1)]
        plt.fill_between(years, bands[lo], bands[hi], alpha=0.15 + 0.15 * i, color="steelblue",
                          label=f"{lo}-{hi}th pct")
    plt.plot(years, bands[mid], color="navy", linewidth=2, label=f"{mid}th pct (median)")
    plt.xlabel("Year")
    plt.ylabel("Wealth")
    plt.title(title)
    plt.legend(loc="best")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def plot_cumulative_returns(port_returns, title="Cumulative Growth of $1", figsize=(11, 6)):
    """Line chart of cumulative wealth for one or more return series."""
    wealth = (1 + port_returns).cumprod()
    plt.figure(figsize=figsize)
    wealth.plot(ax=plt.gca())
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.title(title)
    plt.grid(True, linestyle="--")
    plt.tight_layout()
    plt.show()

