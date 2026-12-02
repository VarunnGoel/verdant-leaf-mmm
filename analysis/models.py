"""Model specifications, decay selection, fitting and uncertainty."""
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools.sm_exceptions import ValueWarning

from .config import CHANNELS, SPEND, CONTROLS, BLOCK_LEN, N_BOOT, RANDOM_SEED
from .features import media_features, base_features, reference_level

DECAY_GRID = [0.0, 0.2, 0.4, 0.6, 0.8]
CV_ORIGINS = (65, 78, 91)   # rolling origins inside 2023-24 (weeks 1-104)
CV_HORIZON = 13             # one quarter ahead


@dataclass
class Spec:
    """A model specification. media=None means raw spend, no transformations."""
    name: str
    decays: dict | None = None        # {channel: decay}; None -> no adstock
    kappa: float = np.inf             # shared saturation multiplier; inf -> linear
    controls: tuple = tuple(CONTROLS)
    extra: tuple = ()                 # demand variables, only for sensitivity runs
    trend: bool = True
    fourier: int = 2
    ref: dict = field(default_factory=dict)  # spend scale for K (from training data)

    def media_params(self):
        decays = self.decays or {c: 0.0 for c in CHANNELS}
        params = {c: (decays[c], self.kappa) for c in CHANNELS}
        params["_ref"] = self.ref
        return params


def build_design(df, spec, spend_override=None):
    base = base_features(df, controls=spec.controls, extra=spec.extra,
                         trend=spec.trend, fourier=spec.fourier)
    media = media_features(df, spec.media_params(), spend_override=spend_override)
    X = pd.concat([base, media], axis=1)
    return sm.add_constant(X, has_constant="add")


def fit_ols(df, spec, rows=None, hac_lags=4):
    X = build_design(df, spec)
    y = df["revenue_inr"]
    if rows is not None:
        X, y = X.loc[rows], y.loc[rows]
    with warnings.catch_warnings():
        # statsmodels' overall F-test warns that the HAC covariance of the 17
        # slope restrictions is rank 16; coefficient-level errors are unaffected.
        warnings.simplefilter("ignore", category=ValueWarning)
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    if not np.all(np.isfinite(res.params)):
        raise RuntimeError(f"Model {spec.name} failed to produce finite coefficients")
    return res


def rolling_cv_mae(df, spec, origins=CV_ORIGINS, horizon=CV_HORIZON):
    """Mean absolute error of quarter-ahead forecasts from expanding windows."""
    X = build_design(df, spec).values
    y = df["revenue_inr"].values
    errors = []
    for o in origins:
        beta = np.linalg.lstsq(X[:o], y[:o], rcond=None)[0]
        errors.append(np.abs(X[o:o + horizon] @ beta - y[o:o + horizon]))
    return float(np.concatenate(errors).mean())


def select_decays(df, template, n_passes=3):
    """Coordinate search over a small decay grid, scored by rolling CV.

    Only the first 104 weeks are touched (all CV origins + horizon <= 104), so
    the 2025 holdout plays no part in choosing the carryover.
    """
    assert max(CV_ORIGINS) + CV_HORIZON <= 104
    decays = {c: 0.2 for c in CHANNELS}
    history = []
    for _ in range(n_passes):
        changed = False
        for ch in CHANNELS:
            scores = {}
            for d in DECAY_GRID:
                trial = dict(decays, **{ch: d})
                spec = Spec("search", decays=trial, kappa=template.kappa,
                            controls=template.controls, extra=template.extra, ref=template.ref)
                scores[d] = rolling_cv_mae(df.iloc[:104], spec)
            best = min(scores, key=scores.get)
            history.append({"channel": ch, **{f"decay_{k}": v for k, v in scores.items()}, "chosen": best})
            if best != decays[ch]:
                changed = True
            decays[ch] = best
        if not changed:
            break
    return decays, pd.DataFrame(history)


def training_reference(df, train_rows):
    return {c: reference_level(df.loc[train_rows], c) for c in CHANNELS}


def regression_metrics(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    err = pred - actual
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "WAPE": float(np.sum(np.abs(err)) / np.sum(np.abs(actual))),
        "R2": float(1 - ss_res / ss_tot),
        "Bias": float(np.mean(err)),
    }


def holdout_forecast(df, spec, train_rows, test_rows):
    X = build_design(df, spec)
    y = df["revenue_inr"]
    res = sm.OLS(y[train_rows], X[train_rows]).fit()
    pred = res.predict(X[test_rows])
    return pred, res


def channel_contributions(df, spec, res, spend_override=None):
    """Weekly revenue attributed to each channel (vs zero spend on that channel)."""
    media = media_features(df, spec.media_params(), spend_override=spend_override)
    return media.mul(res.params[CHANNELS], axis=1)


def moving_block_bootstrap(df, spec, n_boot=N_BOOT, block=BLOCK_LEN, seed=RANDOM_SEED, rows=None):
    """Re-fit on rows resampled in contiguous blocks.

    Features are built on the full, ordered series first (adstock needs the
    real spend history), then rows are resampled in 8-week blocks so residual
    autocorrelation is carried into each replicate. Decays and saturation are
    held fixed, so these intervals are conditional on those choices.

    `rows` (a boolean mask over a contiguous stretch, e.g. 2023-24) restricts
    the revenue observations that can be drawn, so a training-only bootstrap
    never sees later outcomes. Blocks are drawn inside that stretch only.
    """
    rng = np.random.default_rng(seed)
    X = build_design(df, spec).values
    y = df["revenue_inr"].values
    if rows is not None:
        mask = np.asarray(rows, dtype=bool)
        pos = np.flatnonzero(mask)
        if len(pos) == 0 or (np.diff(pos) != 1).any():
            raise ValueError("Bootstrap rows must form one contiguous block of weeks")
        X, y = X[mask], y[mask]
    n = len(y)
    n_blocks = int(np.ceil(n / block))
    cols = list(build_design(df.iloc[:5], spec).columns)
    draws = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        beta = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
        draws.append(beta)
    return pd.DataFrame(draws, columns=cols)


def residual_diagnostics(res):
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
    resid = res.resid
    lb = acorr_ljungbox(resid, lags=[4, 8], return_df=True)
    bp = het_breuschpagan(resid, res.model.exog)
    return {
        "durbin_watson": float(durbin_watson(resid)),
        "ljung_box_p_lag4": float(lb["lb_pvalue"].iloc[0]),
        "ljung_box_p_lag8": float(lb["lb_pvalue"].iloc[1]),
        "breusch_pagan_p": float(bp[1]),
        "lag1_autocorr": float(pd.Series(resid.values).autocorr(1)),
    }


def vif_table(X):
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    Xv = X.values
    return pd.Series({c: variance_inflation_factor(Xv, i) for i, c in enumerate(X.columns) if c != "const"})


def simulate_lift_test(df, spec, beta, lift, design="dark_regions"):
    """Replay the Meta geo-holdout through the model.

    The experiment switched Meta off completely in 20% of pin-code clusters
    (20% of spend) for six weeks and read revenue over those weeks plus four.

    design="dark_regions" (default, mirrors the experiment): treat the dark
    clusters as a proportional slice of the market with the same response
    curve, so they lose `share` x (Meta's full contribution with spend switched
    off in the test weeks). iROAS = lost revenue / withheld spend.

    design="national_cut": cut national Meta spend by `share` in the test weeks
    instead. Under diminishing returns this measures the *last* 20% of spend,
    which earns less than the average rupee, so it reads lower. Kept as a
    sensitivity; it is not what the experiment did.
    """
    start, end = lift["test_start"], lift["test_end"]
    share = float(lift["holdout_share_of_spend"])
    in_test = df["week_start"].between(start, end)
    window_end = end + pd.Timedelta(weeks=4)
    in_window = df["week_start"].between(start, window_end)

    base_spend = {c: df[SPEND[c]].values.astype(float) for c in CHANNELS}
    cut = {c: v.copy() for c, v in base_spend.items()}
    if design == "dark_regions":
        cut["meta"][in_test.values] = 0.0
        scale = share
    elif design == "national_cut":
        cut["meta"][in_test.values] *= (1 - share)
        scale = 1.0
    else:
        raise ValueError(design)

    meta_base = media_features(df, spec.media_params(), spend_override=base_spend)["meta"]
    meta_cut = media_features(df, spec.media_params(), spend_override=cut)["meta"]
    withheld = float(share * base_spend["meta"][in_test.values].sum())
    beta = np.atleast_1d(beta)
    lost = scale * np.outer(beta, (meta_base - meta_cut)[in_window.values].sum()).ravel()
    return withheld, lost / withheld, int(in_test.sum()), int(in_window.sum())
