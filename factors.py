"""
factors.py
----------
Linear factor models: explain an asset's returns as a linear function of
a set of factor returns, and estimate the factor loadings via OLS, LASSO
(fixed or cross-validated), cross-validated Elastic Net, or best-subset
regression. Adapted from the EDHEC "Python and Machine Learning for
Investment Management" Module 2 (Factor Models) MOOC notebook, refactored
into reusable functions and pointed at either:

  - Fama-French style factors (auto-downloaded via `pandas_datareader`), or
  - your own macro/custom factor series (e.g. the MOOC's five-factor
    dataset), loaded from a CSV or passed in as a DataFrame you already have.

Typical usage
-------------
    from portfolio_optimizer import data, factors

    prices = data.download_prices(["AAPL"], start="2015-01-01", end="2024-12-31")
    asset_returns = data.to_returns(prices, freq="W")["AAPL"]

    ff = factors.download_famafrench_factors(
        "F-F_Research_Data_5_Factors_2x3_daily",
        start="2015-01-01", end="2024-12-31", freq="W",
    )

    result = factors.ols_loadings(asset_returns, ff)
    print(result["loadings"])

    best = factors.best_subset_loadings(asset_returns, ff, max_vars=3)
    comparison = factors.compare_methods(asset_returns, ff, max_vars=3)
"""

import itertools
import warnings

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _get_sklearn():
    """Lazy import so the rest of the package works without scikit-learn installed."""
    try:
        from sklearn.linear_model import LinearRegression, Lasso, LassoCV, ElasticNetCV
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "scikit-learn is required for factor model estimation. Install it with:\n"
            "    pip install scikit-learn --break-system-packages\n"
            "or, inside a conda env:\n"
            "    conda install -c conda-forge scikit-learn"
        ) from exc
    return LinearRegression, Lasso, LassoCV, ElasticNetCV


def _get_pandas_datareader():
    """Lazy import so the rest of the package works without pandas_datareader installed."""
    try:
        import pandas_datareader.data as pdr
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pandas_datareader is required for downloading Fama-French factors. "
            "Install it with:\n"
            "    pip install pandas_datareader --break-system-packages\n"
            "or, inside a conda env:\n"
            "    conda install -c conda-forge pandas-datareader\n\n"
            "Alternatively, use factors.load_factor_csv() with your own factor data."
        ) from exc
    return pdr


_FF_RESAMPLE_RULE = {"D": "B", "W": "W", "M": "ME"}


def download_famafrench_factors(dataset="F-F_Research_Data_5_Factors_2x3_daily",
                                 start=None, end=None, freq="W"):
    """
    Download a Fama-French style factor set from Ken French's data library
    via `pandas_datareader`, and convert it to periodic decimal returns at
    the requested frequency.

    Parameters
    ----------
    dataset : str
        Name of the dataset as known to `pandas_datareader.data.DataReader`
        with `data_source='famafrench'`, e.g.:
          - "F-F_Research_Data_Factors_daily"    (Mkt-RF, SMB, HML, RF -- 3 factor, daily)
          - "F-F_Research_Data_5_Factors_2x3_daily" (adds RMW, CMA -- 5 factor, daily)
          - "F-F_Momentum_Factor_daily"
        Daily datasets are recommended even if you want weekly/monthly
        output, since this function resamples for you; French's own
        monthly files are also usable but going through the daily ones
        keeps resampling logic consistent with `data.to_returns`.
    start, end : str ("YYYY-MM-DD"), optional
    freq : 'D', 'W', or 'M'

    Returns
    -------
    pd.DataFrame
        Columns = factor names (e.g. 'Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA'),
        plus 'RF' (risk-free rate) if present in the dataset -- all as
        periodic decimal returns (French's files are in daily/monthly %).
        Index = period-end dates.
    """
    pdr = _get_pandas_datareader()

    raw = pdr.DataReader(dataset, "famafrench", start=start, end=end)[0]
    # French's files are percentages (e.g. 0.53 means 0.53%); convert to decimal.
    factors_pct = raw / 100.0
    factors_pct.index = pd.to_datetime(factors_pct.index.to_timestamp()
                                        if hasattr(factors_pct.index, "to_timestamp")
                                        else factors_pct.index)
    factors_pct = factors_pct.sort_index()

    if freq == "D":
        return factors_pct

    if freq not in _FF_RESAMPLE_RULE:
        raise ValueError(f"freq must be one of {list(_FF_RESAMPLE_RULE)}, got {freq!r}")

    rule = _FF_RESAMPLE_RULE[freq]
    resampled = (1 + factors_pct).resample(rule).prod() - 1
    return resampled.dropna(how="all")


def load_factor_csv(path, date_col="Date", freq=None):
    """
    Load a user-supplied factor CSV (e.g. the EDHEC MOOC five-factor
    dataset: World Equity, US Treasury, Bond Risk Premia, Inflation
    Protection, Currency Protection), keyed by a date column.

    Parameters
    ----------
    path : str
        Path to a CSV file. All non-date columns are treated as factors.
    date_col : str
        Name of the date column.
    freq : 'D', 'W', or 'M', optional
        If given, compounds the data up to that frequency the same way
        `data.to_returns` does. If None (default), returns the data as-is
        at its native frequency -- appropriate if your CSV is already at
        the frequency you want to regress against (e.g. the MOOC data,
        which is already monthly).

    Returns
    -------
    pd.DataFrame indexed by date, one column per factor.
    """
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    if freq is None:
        return df

    if freq not in _FF_RESAMPLE_RULE:
        raise ValueError(f"freq must be one of {list(_FF_RESAMPLE_RULE)}, got {freq!r}")
    rule = _FF_RESAMPLE_RULE[freq]
    resampled = (1 + df).resample(rule).prod() - 1
    return resampled.dropna(how="all")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _align_xy(asset_returns, factor_returns, factor_names=None):
    """
    Align one asset's return series with a factor return DataFrame on
    their common dates, optionally restricting to a subset of factors.

    Returns (X: pd.DataFrame, y: pd.Series).
    """
    if not isinstance(asset_returns, pd.Series):
        raise TypeError("asset_returns must be a 1-D pd.Series (pick one column if you have a DataFrame).")

    factors_df = factor_returns
    if factor_names is not None:
        factors_df = factor_returns[list(factor_names)]

    combined = pd.concat([asset_returns.rename("__y__"), factors_df], axis=1).dropna()
    if combined.empty:
        raise ValueError("No overlapping dates between asset_returns and factor_returns after aligning.")

    y = combined["__y__"]
    X = combined.drop(columns="__y__")
    return X, y


def _r2(y, yhat):
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1 - ss_res / ss_tot


def _adj_r2(r2, n_obs, n_params):
    if n_obs - n_params - 1 <= 0:
        return np.nan
    return 1 - (1 - r2) * (n_obs - 1) / (n_obs - n_params - 1)


def _package_result(intercept, coefs, factor_names, X, y, extra=None):
    loadings = pd.Series(coefs, index=factor_names, name="Loading")
    yhat = intercept + X @ coefs
    r2 = _r2(y.values if isinstance(y, pd.Series) else y, yhat)
    used = loadings[loadings != 0].index.tolist()
    result = {
        "intercept": float(intercept),
        "loadings": loadings,
        "r2": float(r2),
        "adj_r2": float(_adj_r2(r2, len(y), len(used))),
        "n_obs": int(len(y)),
        "factors_used": used,
    }
    if extra:
        result.update(extra)
    return result


def _fit_cv_model(model_cls, X, y, n_alphas, cv_folds, random_state, **extra_kwargs):
    """
    Fit a sklearn *CV model (LassoCV, ElasticNetCV) across sklearn versions.
    sklearn >=1.7 renamed the `n_alphas` constructor arg to `alphas` (which now
    also accepts a plain int meaning "try this many alphas along the path");
    sklearn <1.7 only understands `n_alphas`. Try the new spelling first and
    fall back to the old one so this works on either version.
    """
    try:
        return model_cls(alphas=n_alphas, cv=cv_folds, random_state=random_state,
                          **extra_kwargs).fit(X, y)
    except TypeError:
        return model_cls(n_alphas=n_alphas, cv=cv_folds, random_state=random_state,
                          **extra_kwargs).fit(X, y)


# ---------------------------------------------------------------------------
# Estimation methods
# ---------------------------------------------------------------------------

def ols_loadings(asset_returns, factor_returns, factor_names=None):
    """
    Ordinary least squares factor loadings for a single asset.

    Parameters
    ----------
    asset_returns : pd.Series
        Periodic returns for one asset, date-indexed.
    factor_returns : pd.DataFrame
        Periodic returns for each factor, date-indexed, same frequency.
    factor_names : list[str], optional
        Restrict to a subset of `factor_returns` columns.

    Returns
    -------
    dict with keys: 'intercept', 'loadings' (pd.Series), 'r2', 'adj_r2',
    'n_obs', 'factors_used'.
    """
    LinearRegression, _, _, _ = _get_sklearn()
    X, y = _align_xy(asset_returns, factor_returns, factor_names)
    reg = LinearRegression().fit(X.values, y.values)
    return _package_result(reg.intercept_, reg.coef_, X.columns, X.values, y)


def lasso_loadings(asset_returns, factor_returns, alpha=1e-5, factor_names=None):
    """
    LASSO factor loadings for a single asset at a fixed alpha (sklearn's
    alpha; relates to the lambda notation in the MOOC via lambda = 2*n*alpha).
    Coefficients on noisy/unhelpful factors are pushed toward (or to) zero.

    Note on scale: the MOOC's example data was in return-like units where
    alpha=.1 was reasonable. Stock/factor returns from `data.to_returns` are
    small decimals (e.g. 0.02, not 2), so an alpha of .1 will usually zero
    out every factor here -- a much smaller alpha (1e-4 to 1e-6) is typically
    needed. If you don't want to hand-tune this, use `cv_lasso_loadings`
    instead, which selects alpha for you via cross-validation.

    See `ols_loadings` for parameters/returns; adds 'alpha' to the result.
    """
    _, Lasso, _, _ = _get_sklearn()
    X, y = _align_xy(asset_returns, factor_returns, factor_names)
    reg = Lasso(alpha=alpha).fit(X.values, y.values)
    return _package_result(reg.intercept_, reg.coef_, X.columns, X.values, y,
                            extra={"alpha": alpha})


def cv_lasso_loadings(asset_returns, factor_returns, n_alphas=100, cv=5,
                       factor_names=None, random_state=0):
    """
    LASSO factor loadings with the regularization strength chosen via
    k-fold cross-validation (sklearn's LassoCV).

    Extra parameters
    ----------------
    n_alphas : int
        Number of alpha values to try along sklearn's automatic path.
    cv : int
        Number of cross-validation folds.

    Returns dict as in `ols_loadings`, plus 'alpha' (the selected value).
    """
    _, _, LassoCV, _ = _get_sklearn()
    X, y = _align_xy(asset_returns, factor_returns, factor_names)
    n_obs = len(y)
    cv_folds = min(cv, n_obs) if n_obs > 1 else 2
    if cv_folds < 2:
        raise ValueError("Not enough observations to cross-validate.")
    reg = _fit_cv_model(LassoCV, X.values, y.values, n_alphas, cv_folds, random_state)
    return _package_result(reg.intercept_, reg.coef_, X.columns, X.values, y,
                            extra={"alpha": float(reg.alpha_)})


def cv_elastic_net_loadings(asset_returns, factor_returns, l1_ratio=None, n_alphas=100,
                             cv=5, factor_names=None, random_state=0):
    """
    Elastic Net factor loadings with regularization strength (alpha) and
    the L1/L2 mix (l1_ratio) chosen via cross-validation (sklearn's
    ElasticNetCV). l1_ratio=1 is equivalent to LASSO; smaller values blend
    in Ridge-style shrinkage, which tends to be more stable when factors
    are correlated with each other.

    Extra parameters
    ----------------
    l1_ratio : float or list[float], optional
        Candidate L1 ratios to search over cross-validation. Defaults to
        [.1, .3, .5, .7, .9, .95, .99, 1] if not given.

    Returns dict as in `ols_loadings`, plus 'alpha' and 'l1_ratio' (selected).
    """
    _, _, _, ElasticNetCV = _get_sklearn()
    if l1_ratio is None:
        l1_ratio = [.1, .3, .5, .7, .9, .95, .99, 1]
    X, y = _align_xy(asset_returns, factor_returns, factor_names)
    n_obs = len(y)
    cv_folds = min(cv, n_obs) if n_obs > 1 else 2
    if cv_folds < 2:
        raise ValueError("Not enough observations to cross-validate.")
    reg = _fit_cv_model(ElasticNetCV, X.values, y.values, n_alphas, cv_folds, random_state,
                         l1_ratio=l1_ratio)
    return _package_result(reg.intercept_, reg.coef_, X.columns, X.values, y,
                            extra={"alpha": float(reg.alpha_), "l1_ratio": float(reg.l1_ratio_)})


def best_subset_loadings(asset_returns, factor_returns, max_vars=3, factor_names=None,
                          criterion="adj_r2"):
    """
    Best-subset regression: brute-force search over every combination of
    up to `max_vars` factors, fit by OLS, and keep the combination that
    scores best on `criterion`. Unlike LASSO/Elastic Net, this directly
    constrains "use at most k factors" rather than penalizing coefficient
    size, at the cost of being combinatorial (fine for the small factor
    counts typical of a factor model; a warning is printed if the search
    space gets large).

    Extra parameters
    ----------------
    max_vars : int
        Maximum number of non-zero factors allowed in the chosen model.
    criterion : 'adj_r2' or 'r2'
        Scoring rule used to pick the best combination. 'adj_r2' (default)
        penalizes adding factors that don't meaningfully improve fit;
        plain 'r2' will always prefer using all `max_vars` factors.

    Returns dict as in `ols_loadings`, with loadings of zero for factors
    outside the selected subset.
    """
    if criterion not in ("adj_r2", "r2"):
        raise ValueError("criterion must be 'adj_r2' or 'r2'")

    LinearRegression, _, _, _ = _get_sklearn()
    X, y = _align_xy(asset_returns, factor_returns, factor_names)
    all_factors = list(X.columns)
    max_vars = min(max_vars, len(all_factors))

    n_combos = sum(len(list(itertools.combinations(all_factors, k))) for k in range(1, max_vars + 1))
    if n_combos > 5000:
        warnings.warn(
            f"best_subset_loadings is searching {n_combos} combinations of {len(all_factors)} "
            f"factors (max_vars={max_vars}) -- this may be slow. Consider lowering max_vars "
            f"or using lasso/elastic net instead for large factor sets.",
            stacklevel=2,
        )

    best_score = -np.inf
    best = None
    for k in range(1, max_vars + 1):
        for combo in itertools.combinations(all_factors, k):
            X_sub = X[list(combo)].values
            reg = LinearRegression().fit(X_sub, y.values)
            yhat = reg.intercept_ + X_sub @ reg.coef_
            r2 = _r2(y.values, yhat)
            score = _adj_r2(r2, len(y), k) if criterion == "adj_r2" else r2
            if score is not None and score > best_score:
                best_score = score
                best = (combo, reg.intercept_, reg.coef_, r2)

    combo, intercept, coefs, r2 = best
    full_coefs = pd.Series(0.0, index=all_factors)
    full_coefs.loc[list(combo)] = coefs
    return _package_result(intercept, full_coefs.values, all_factors, X.values, y,
                            extra={"criterion": criterion})


# ---------------------------------------------------------------------------
# Multi-asset / multi-method convenience wrappers
# ---------------------------------------------------------------------------

_METHODS = {
    "ols": ols_loadings,
    "lasso": lasso_loadings,
    "cv_lasso": cv_lasso_loadings,
    "cv_elastic_net": cv_elastic_net_loadings,
    "best_subset": best_subset_loadings,
}


def loadings_for_all_assets(returns_df, factor_returns, method="ols", **kwargs):
    """
    Run one estimation method across every asset (column) in `returns_df`.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Periodic returns, one column per asset.
    factor_returns : pd.DataFrame
        Periodic factor returns.
    method : one of 'ols', 'lasso', 'cv_lasso', 'cv_elastic_net', 'best_subset'
    **kwargs
        Passed through to the underlying method (e.g. alpha=, max_vars=).

    Returns
    -------
    pd.DataFrame
        Rows = factors (plus 'Alpha' for the intercept, 'R2'/'Adj R2'),
        columns = assets.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {list(_METHODS)}, got {method!r}")
    fn = _METHODS[method]

    out = {}
    for col in returns_df.columns:
        result = fn(returns_df[col], factor_returns, **kwargs)
        row = result["loadings"].copy()
        row["Alpha"] = result["intercept"]
        row["R2"] = result["r2"]
        row["Adj R2"] = result["adj_r2"]
        out[col] = row

    return pd.DataFrame(out)


def compare_methods(asset_returns, factor_returns, factor_names=None, max_vars=3,
                     lasso_alpha=1e-5, cv=5):
    """
    Run OLS, fixed-alpha LASSO, CV LASSO, CV Elastic Net, and best-subset
    regression on the same asset/factor data and lay the results out
    side by side -- handy for the "which method should I trust" comparison
    the MOOC walks through.

    Returns
    -------
    pd.DataFrame
        Rows = factors (plus 'Alpha', 'R2', 'Adj R2'), columns = method names.
    """
    results = {
        "OLS": ols_loadings(asset_returns, factor_returns, factor_names=factor_names),
        f"LASSO (alpha={lasso_alpha})": lasso_loadings(
            asset_returns, factor_returns, alpha=lasso_alpha, factor_names=factor_names),
        "CV LASSO": cv_lasso_loadings(asset_returns, factor_returns, cv=cv, factor_names=factor_names),
        "CV Elastic Net": cv_elastic_net_loadings(asset_returns, factor_returns, cv=cv, factor_names=factor_names),
        f"Best Subset (max_vars={max_vars})": best_subset_loadings(
            asset_returns, factor_returns, max_vars=max_vars, factor_names=factor_names),
    }

    out = {}
    for name, result in results.items():
        row = result["loadings"].copy()
        row["Alpha"] = result["intercept"]
        row["R2"] = result["r2"]
        row["Adj R2"] = result["adj_r2"]
        out[name] = row

    return pd.DataFrame(out)
