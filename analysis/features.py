"""Media transformations and design-matrix construction."""
import numpy as np
import pandas as pd

from .config import CHANNELS, SPEND, CONTROLS


def geometric_adstock(spend, decay):
    """Carryover with weights normalised to sum to one.

    a_t = (1 - decay) * x_t + decay * a_{t-1}

    Normalising means a steady weekly spend of x produces a steady adstock of x,
    so a coefficient on adstocked spend is still "revenue per rupee" over the
    full life of the ad, not just the first week.
    """
    spend = np.asarray(spend, dtype=float)
    out = np.empty_like(spend)
    carry = 0.0
    for i, x in enumerate(spend):
        carry = (1 - decay) * x + decay * carry
        out[i] = carry
    return out


def saturate(adstock, half_sat):
    """Diminishing returns: f(a) = a / (1 + a / K).

    f behaves like `a` at low spend (so the coefficient reads as the return on
    the first rupee) and flattens as spend grows. At a = K the marginal return
    has fallen to a quarter of the initial return. K = inf gives a straight line.
    """
    if np.isinf(half_sat):
        return np.asarray(adstock, dtype=float)
    return adstock / (1 + adstock / half_sat)


def saturate_deriv(adstock, half_sat):
    if np.isinf(half_sat):
        return np.ones_like(np.asarray(adstock, dtype=float))
    return 1.0 / (1 + adstock / half_sat) ** 2


def reference_level(df, channel):
    """Typical weekly spend while the channel is live (used to scale K)."""
    s = df[SPEND[channel]]
    return float(s[s > 0].mean())


def media_features(df, params, spend_override=None):
    """Transformed media columns (in Rs) for given {channel: (decay, kappa)}.

    K for each channel is kappa x typical live-week spend, computed on the
    frame passed in. `spend_override` lets the budget simulator push a
    hypothetical spend plan through exactly the same transformation.
    """
    cols = {}
    for ch in CHANNELS:
        decay, kappa = params[ch]
        x = df[SPEND[ch]].values if spend_override is None else spend_override[ch]
        half_sat = np.inf if np.isinf(kappa) else kappa * params.get("_ref", {}).get(ch, reference_level(df, ch))
        cols[ch] = saturate(geometric_adstock(x, decay), half_sat)
    return pd.DataFrame(cols, index=df.index)


def base_features(df, controls=CONTROLS, extra=(), trend=True, fourier=2):
    """Intercept-free non-media design: trend, Fourier seasonality and controls."""
    X = pd.DataFrame(index=df.index)
    t = np.arange(len(df), dtype=float)
    if trend:
        X["trend"] = t / 52.0  # per year
    for k in range(1, fourier + 1):
        X[f"sin{k}"] = np.sin(2 * np.pi * k * t / 52.18)
        X[f"cos{k}"] = np.cos(2 * np.pi * k * t / 52.18)
    for c in list(controls) + list(extra):
        X[c] = df[c].astype(float)
    return X
