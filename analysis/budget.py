"""Reference spend, channel response curves and the Q1 2026 allocation."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline

from .config import (CHANNELS, SPEND, CRORE, Q1_2026_BUDGET, BOUND_LOW, BOUND_HIGH,
                     HOLDOUT_ISO_YEAR)
from .features import geometric_adstock, saturate, saturate_deriv

MULT_GRID = np.round(np.arange(0.40, 1.6001, 0.01), 4)


def reference_quarterly_spend(df, iso_year=HOLDOUT_ISO_YEAR):
    """2025 average quarterly spend = ISO-2025 total / 4.

    ISO 2025 runs from the week of 30 Dec 2024 to the week of 22 Dec 2025,
    exactly 52 weeks. Filtering on calendar dates would give 51 weeks here
    because the 30 Dec 2024 week belongs to 2025 media plans.
    """
    year = df[df["iso_year"] == iso_year]
    if len(year) != 52:
        raise ValueError(f"Expected 52 weeks in ISO {iso_year}, found {len(year)}")
    total = year[[SPEND[c] for c in CHANNELS]].sum()
    total.index = CHANNELS
    return total / 4, year


def channel_response_curve(pattern, decay, half_sat, multipliers=MULT_GRID):
    """Quarterly response (before multiplying by beta) to scaling a 52-week plan.

    The 2025 weekly flighting is kept and scaled by m, run twice so the second
    year starts with realistic carryover, and the second year is summed and
    divided by four. This keeps TV in bursts rather than pretending it would be
    spread evenly, and stops carryover leaking out of the window.
    """
    pattern = np.asarray(pattern, dtype=float)
    out = []
    for m in multipliers:
        plan = np.tile(pattern * m, 2)
        ad = geometric_adstock(plan, decay)[len(pattern):]
        out.append(saturate(ad, half_sat).sum() / 4)
    return np.array(out)


def marginal_return(pattern, decay, half_sat, beta, m=1.0):
    """Revenue from the next rupee at multiplier m (per rupee, quarterly basis)."""
    eps = 0.005
    hi = channel_response_curve(pattern, decay, half_sat, [m + eps])[0]
    lo = channel_response_curve(pattern, decay, half_sat, [m - eps])[0]
    spend_change = 2 * eps * pattern.sum() / 4
    return beta * (hi - lo) / spend_change


class ResponseModel:
    """Spline interpolants of g_c(m) so the optimiser and bootstrap are fast."""

    def __init__(self, pattern_df, spec):
        self.spec = spec
        params = spec.media_params()
        self.curves = {}
        self.raw = {}
        for c in CHANNELS:
            decay, kappa = params[c]
            half_sat = np.inf if np.isinf(kappa) else kappa * params["_ref"][c]
            g = channel_response_curve(pattern_df[SPEND[c]].values, decay, half_sat)
            self.raw[c] = g
            self.curves[c] = CubicSpline(MULT_GRID, g)

    def g(self, mults):
        return np.array([self.curves[c](m) for c, m in zip(CHANNELS, mults)])

    def dg(self, mults):
        return np.array([self.curves[c](m, 1) for c, m in zip(CHANNELS, mults)])

    def revenue(self, mults, beta):
        return float(np.dot(beta, self.g(mults)))


def optimise_allocation(rm, beta, ref_q, budget=Q1_2026_BUDGET,
                        low=BOUND_LOW, high=BOUND_HIGH, start=None):
    """Maximise modelled incremental revenue subject to budget and bounds.

    `high` may be a scalar or a per-channel array (used for the cap at the
    highest quarter each channel has actually run).
    """
    # Work in crore so the optimiser sees well-scaled numbers.
    ref = ref_q.values / CRORE
    target = budget / CRORE
    beta = np.asarray(beta, dtype=float)
    x0 = np.full(len(ref), target / ref.sum()) if start is None else start
    cons = {"type": "eq", "fun": lambda m: np.dot(m, ref) - target,
            "jac": lambda m: ref}
    res = minimize(lambda m: -rm.revenue(m, beta) / CRORE, x0,
                   jac=lambda m: -beta * rm.dg(m) / CRORE,
                   bounds=list(zip(np.broadcast_to(low, ref.shape), np.broadcast_to(high, ref.shape))),
                   constraints=[cons],
                   method="SLSQP", options={"ftol": 1e-12, "maxiter": 1000})
    x = np.clip(res.x, low, high)
    feasible = abs(np.dot(x, ref) - target) < 1e-6
    # SLSQP sometimes reports a line-search failure when it is already sitting on
    # a corner of the box; accept the point if it is feasible, otherwise fail.
    if not (res.success or feasible):
        raise RuntimeError(f"Budget optimisation failed: {res.message}")
    return x


def validate_allocation(alloc_inr, ref_q, budget=Q1_2026_BUDGET,
                        low=BOUND_LOW, high=BOUND_HIGH, tol_inr=1.0):
    """Machine-checkable constraints. Raises if anything is off."""
    alloc = pd.Series(alloc_inr, index=CHANNELS)
    checks = {
        "sum_equals_budget": abs(alloc.sum() - budget) <= tol_inr,
        "within_lower_bounds": bool((alloc >= low * ref_q - tol_inr).all()),
        "within_upper_bounds": bool((alloc <= high * ref_q + tol_inr).all()),
        "shares_sum_to_100pct": abs((alloc / alloc.sum()).sum() - 1) < 1e-12,
        "no_negative": bool((alloc >= 0).all()),
    }
    if not all(checks.values()):
        raise ValueError(f"Allocation failed validation: {checks}")
    return checks


def round_allocation(mults, ref_q, budget=Q1_2026_BUDGET, unit=1 * 1e5):
    """Round to the nearest lakh while keeping the exact total."""
    alloc = np.asarray(mults) * ref_q.values
    rounded = np.round(alloc / unit) * unit
    diff = budget - rounded.sum()
    # put any rounding residue on the largest line so the total is exact
    rounded[np.argmax(rounded)] += diff
    return rounded


def peak_weekly_check(pattern_df, mults, history_df):
    """Compare the planned weekly schedule with the largest week ever observed.

    The planning schedule is the 2025 weekly pattern scaled by each channel's
    multiplier. The 50-150% rule is quarterly, so it says nothing about single
    weeks; this table shows where the scaled schedule would exceed 2023-25
    weekly experience, and what the schedule looks like once paced back.
    """
    rows = []
    for c, m in zip(CHANNELS, mults):
        weekly = pattern_df[SPEND[c]].values * m
        seen = history_df[SPEND[c]].max()
        paced = pace_within_cap(weekly, seen)
        rows.append({"channel": c, "multiplier": m, "planned_peak_week_inr": weekly.max(),
                     "historical_max_week_inr": seen, "ratio": weekly.max() / seen,
                     "weeks_above_historical_max": int((weekly > seen + 1).sum()),
                     "spend_above_max_inr": float(np.clip(weekly - seen, 0, None).sum()),
                     "paced_peak_ratio": paced.max() / seen,
                     "paced_total_matches": bool(abs(paced.sum() - weekly.sum()) < 1)})
    return pd.DataFrame(rows)


def pace_within_cap(weekly, cap, max_iter=100):
    """Trim weeks above `cap` and spread the excess over the other live weeks.

    Spend is moved in proportion to each live week's planned spend, so dark
    weeks stay dark and the total is unchanged. Repeats until no week exceeds
    the cap (feasible whenever live weeks x cap >= total).
    """
    w = np.asarray(weekly, dtype=float).copy()
    live = w > 0
    if live.sum() * cap < w.sum():
        raise ValueError("Total cannot be paced under the cap with the planned live weeks")
    for _ in range(max_iter):
        excess = np.clip(w - cap, 0, None).sum()
        if excess < 1e-6:
            break
        w = np.minimum(w, cap)
        room = live & (w < cap)
        w[room] += excess * w[room] / w[room].sum()
    return w


def schedule_response(pattern_df, mults, spec, caps=None):
    """g_c for a scaled 2025 schedule, optionally paced under per-channel caps.

    Same steady-state construction as channel_response_curve (52-week plan run
    twice, second year summed, divided by four) but for one specific schedule.
    """
    params = spec.media_params()
    out = []
    for i, (c, m) in enumerate(zip(CHANNELS, mults)):
        weekly = pattern_df[SPEND[c]].values * m
        if caps is not None:
            weekly = pace_within_cap(weekly, caps[i])
        decay, kappa = params[c]
        half_sat = np.inf if np.isinf(kappa) else kappa * params["_ref"][c]
        ad = geometric_adstock(np.tile(weekly, 2), decay)[len(weekly):]
        out.append(saturate(ad, half_sat).sum() / 4)
    return np.array(out)


def optimise_risk_adjusted(rm, beta_draws, baseline_mults, ref_q, risk_aversion,
                           budget=Q1_2026_BUDGET, low=BOUND_LOW, high=BOUND_HIGH):
    """Maximise mean(uplift) - risk_aversion * sd(uplift) across bootstrap draws.

    Uplift is measured against `baseline_mults` (the status-quo mix). A channel
    whose return is high but poorly pinned down adds variance as well as mean,
    so it only gains budget if the extra expected revenue outweighs the risk.
    """
    ref = ref_q.values / CRORE
    target = budget / CRORE
    B = np.asarray(beta_draws, dtype=float)
    g0 = rm.g(baseline_mults)

    def objective(m):
        u = B @ (rm.g(m) - g0) / CRORE
        return -(u.mean() - risk_aversion * u.std())

    cons = {"type": "eq", "fun": lambda m: np.dot(m, ref) - target, "jac": lambda m: ref}
    bounds = list(zip(np.broadcast_to(low, ref.shape), np.broadcast_to(high, ref.shape)))
    res = minimize(objective, np.asarray(baseline_mults, dtype=float), bounds=bounds,
                   constraints=[cons], method="SLSQP", options={"ftol": 1e-10, "maxiter": 1000})
    x = np.clip(res.x, low, high)
    if not (res.success or abs(np.dot(x, ref) - target) < 1e-6):
        raise RuntimeError(f"Risk-adjusted optimisation failed: {res.message}")
    return x
