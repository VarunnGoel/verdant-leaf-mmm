"""Benchmarks and sensitivity runs used to judge the models."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import CHANNELS, SPEND
from .models import regression_metrics, holdout_forecast, fit_ols, Spec, build_design


def baseline_on(df, rows=None):
    """The agency spec: six raw spends + festive + discount, plain OLS."""
    cols = [SPEND[c] for c in CHANNELS] + ["festive_flag", "avg_discount_pct"]
    X = sm.add_constant(df[cols])
    y = df["revenue_inr"]
    if rows is not None:
        X, y = X.loc[rows], y.loc[rows]
    return sm.OLS(y, X).fit()


def baseline_holdout(df, train, test):
    res = baseline_on(df, rows=train)
    cols = [SPEND[c] for c in CHANNELS] + ["festive_flag", "avg_discount_pct"]
    pred = res.predict(sm.add_constant(df.loc[test, cols], has_constant="add"))
    return pred


def seasonal_naive(df, test):
    """Same ISO week last year, scaled by last year's growth.

    Growth is measured from information available at the forecast origin
    (2024 total over 2023 total), so nothing from 2025 leaks in.
    """
    y = df.set_index(["iso_year", "iso_week"])["revenue_inr"]
    growth = y.loc[2024].sum() / y.loc[2023].sum()
    out = []
    for r in df.loc[test].itertuples():
        out.append(y.loc[(r.iso_year - 1, r.iso_week)] * growth)
    return pd.Series(out, index=df.index[test])


def no_media_holdout(df, spec, train, test):
    """Trend + seasonality + controls only: what do the ads add to the forecast?"""
    X = build_design(df, spec).drop(columns=CHANNELS)
    res = sm.OLS(df.loc[train, "revenue_inr"], X[train]).fit()
    return res.predict(X[test])


def holdout_table(df, train, test, specs, raw_df=None):
    actual = df.loc[test, "revenue_inr"]
    rows = []
    preds = {}
    preds["Seasonal naive (last year x growth)"] = seasonal_naive(df, test)
    preds["Baseline spec (cleaned data)"] = baseline_holdout(df, train, test)
    preds["No media: trend + season + controls"] = no_media_holdout(df, specs[-1], train, test)
    for spec in specs:
        preds[spec.name], _ = holdout_forecast(df, spec, train, test)
    for name, p in preds.items():
        rows.append({"model": name, **regression_metrics(actual, p)})
    return pd.DataFrame(rows), preds


def residual_periods(actual, pred, quarter):
    """Average holdout error by quarter, to spot systematic misses."""
    err = pd.Series(np.asarray(pred) - np.asarray(actual))
    q = pd.Series(np.asarray(quarter))
    act = pd.Series(np.asarray(actual))
    out = err.groupby(q).agg(["mean", "count"])
    out["error_pct_of_actual"] = err.groupby(q).sum() / act.groupby(q).sum()
    out.index.name = "iso_quarter"
    return out


def baseline_rolling_cv(df, origins=(65, 78, 91), horizon=13):
    """Same rolling quarter-ahead CV as the new models, for the agency spec."""
    cols = [SPEND[c] for c in CHANNELS] + ["festive_flag", "avg_discount_pct"]
    X = sm.add_constant(df[cols]).values
    y = df["revenue_inr"].values
    errs = []
    for o in origins:
        beta = np.linalg.lstsq(X[:o], y[:o], rcond=None)[0]
        errs.append(np.abs(X[o:o + horizon] @ beta - y[o:o + horizon]))
    return float(np.concatenate(errs).mean())
