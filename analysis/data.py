"""Loading, auditing and cleaning the weekly export.

The raw file is never modified. `clean_data` returns a new frame plus a
row-level log of every value that was changed, so each correction can be
traced back to the original export.
"""
import numpy as np
import pandas as pd

from .config import CHANNELS, SPEND, EXPECTED_COLUMNS, LAKH, DATA_FILE, LIFT_FILE


def load_data(path=DATA_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Weekly data not found at {path}")
    df = pd.read_csv(path)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Weekly data is missing columns: {sorted(missing)}")
    df["week_start"] = pd.to_datetime(df["week_start"], errors="raise")
    return df


def load_lift_test(path=LIFT_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Lift test file not found at {path}")
    lift = pd.read_csv(path, parse_dates=["test_start", "test_end"])
    if len(lift) != 1 or lift.loc[0, "channel"] != "meta":
        raise ValueError("Expected a single Meta lift-test row")
    return lift.iloc[0]


def _local_median(series, idx, window=4):
    """Median of valid values within +/- `window` rows, excluding the row itself."""
    lo, hi = max(0, idx - window), min(len(series), idx + window + 1)
    neighbours = series.iloc[lo:hi].drop(index=series.index[idx], errors="ignore")
    return neighbours.dropna().median()


def audit_data(raw):
    """Return (summary dict, list of issue records) describing the raw export."""
    df = raw.copy()
    issues = []
    summary = {"raw_rows": len(df), "unique_weeks": df["week_start"].nunique()}

    # Duplicates
    exact_dups = df[df.duplicated(keep="first")]
    date_dups = df[df["week_start"].duplicated(keep=False)]
    summary["exact_duplicate_rows"] = len(exact_dups)
    summary["duplicate_week_dates"] = sorted(date_dups["week_start"].dt.date.astype(str).unique())
    summary["partial_duplicates"] = int(df["week_start"].duplicated().sum() - len(exact_dups))

    # Calendar integrity
    dedup = df.drop_duplicates().sort_values("week_start")
    gaps = dedup["week_start"].diff().dt.days.dropna()
    summary["all_mondays"] = bool((dedup["week_start"].dt.day_of_week == 0).all())
    summary["gaps_not_7_days"] = int((gaps != 7).sum())
    summary["sorted_in_export"] = bool(df["week_start"].is_monotonic_increasing)
    summary["first_week"] = str(dedup["week_start"].min().date())
    summary["last_week"] = str(dedup["week_start"].max().date())
    iso = dedup["week_start"].dt.isocalendar()
    summary["weeks_per_iso_year"] = iso.groupby("year").size().to_dict()

    # Missing values
    summary["missing_by_column"] = {k: int(v) for k, v in df.isna().sum().items() if v > 0}

    # Spend sanity
    for ch in CHANNELS:
        col = SPEND[ch]
        s = df[col]
        summary[f"{ch}_zeros"] = int((s == 0).sum())
        summary[f"{ch}_negative"] = int((s < 0).sum())

    # Meta: implied CPM flags values recorded in a different unit
    cpm = dedup["meta_spend"] / dedup["meta_impressions"] * 1000
    normal = cpm.between(50, 500)
    odd = dedup.loc[~normal]
    typical_cpm = cpm[normal].median()
    implied_mult = (odd["meta_impressions"] * typical_cpm / 1000) / odd["meta_spend"]
    summary["meta_typical_cpm"] = float(typical_cpm)
    summary["meta_cpm_range_normal"] = [float(cpm[normal].min()), float(cpm[normal].max())]
    summary["meta_suspect_weeks"] = [str(d.date()) for d in odd["week_start"]]
    summary["meta_suspect_value_range"] = [float(odd["meta_spend"].min()), float(odd["meta_spend"].max())]
    summary["meta_suspect_implied_multiplier_median"] = float(implied_mult.median())
    summary["meta_suspect_implied_multiplier_range"] = [float(implied_mult.min()), float(implied_mult.max())]
    rescaled_cpm = odd["meta_spend"] * LAKH / odd["meta_impressions"] * 1000
    summary["meta_rescaled_cpm_range"] = [float(rescaled_cpm.min()), float(rescaled_cpm.max())]

    # YouTube: are recorded zeros genuine pauses?
    yt_zero = dedup[dedup["youtube_spend"] == 0]
    yt_nan = dedup[dedup["youtube_spend"].isna()]
    summary["youtube_zero_weeks_with_zero_impr"] = int((yt_zero["youtube_impressions"] == 0).sum())
    summary["youtube_zero_weeks"] = len(yt_zero)
    summary["youtube_missing_weeks"] = [str(d.date()) for d in yt_nan["week_start"]]
    summary["youtube_missing_have_impressions"] = bool((yt_nan["youtube_impressions"] > 0).all())
    summary["youtube_missing_impr_range"] = [int(yt_nan["youtube_impressions"].min()),
                                             int(yt_nan["youtube_impressions"].max())]
    yt_cpm = dedup["youtube_spend"] / dedup["youtube_impressions"] * 1000
    summary["youtube_cpm_median"] = float(yt_cpm.median())

    # TV
    tv = dedup["tv_spend"]
    summary["tv_nonzero_weeks"] = int((tv != 0).sum())
    summary["tv_positive_weeks"] = int((tv > 0).sum())
    neg = dedup[tv < 0]
    summary["tv_negative"] = [(str(r.week_start.date()), float(r.tv_spend)) for r in neg.itertuples()]
    # Size of the flight immediately before the credit
    if len(neg):
        i = dedup.index.get_loc(neg.index[0])
        j = i - 1
        while j >= 0 and tv.iloc[j] > 0:
            j -= 1
        summary["tv_flight_before_credit"] = {"weeks": int(i - 1 - j), "spend": float(tv.iloc[j + 1:i].sum())}
    pos = dedup[tv > 0]
    summary["tv_positive_overlap_festive_or_sale"] = int(
        ((pos["festive_flag"] == 1) | (pos["marketplace_sale_flag"] == 1)).sum())
    summary["tv_positive_overlap_launch"] = int((pos["new_launch_flag"] == 1).sum())
    # Count flights (runs of consecutive positive weeks)
    is_on = (tv > 0).astype(int).values
    summary["tv_flights"] = int(((is_on[1:] == 1) & (is_on[:-1] == 0)).sum() + is_on[0])

    # Revenue/orders plausibility
    aov = dedup["revenue_inr"] / dedup["orders"]
    summary["aov_min_max"] = [float(aov.min()), float(aov.max())]
    summary["aov_cv"] = float(aov.std() / aov.mean())
    roll = dedup["revenue_inr"].rolling(9, center=True, min_periods=4).median()
    dev = (dedup["revenue_inr"] - roll) / roll
    top = dedup.assign(dev=dev).nlargest(5, "dev")
    summary["top_revenue_spikes"] = [
        (str(r.week_start.date()), round(float(r.dev), 3), int(r.marketplace_sale_flag), int(r.festive_flag))
        for r in top.itertuples()]
    summary["top_spikes_all_promo_weeks"] = bool(
        ((top["marketplace_sale_flag"] == 1) | (top["festive_flag"] == 1)).all())

    # Flags should be binary
    for f in ["festive_flag", "marketplace_sale_flag", "competitor_promo_flag", "new_launch_flag"]:
        if not set(df[f].unique()) <= {0, 1}:
            issues.append({"issue": f"{f} not binary"})

    # Channel correlations that matter for identification
    clean_like = dedup.copy()
    clean_like.loc[~normal, "meta_spend"] *= LAKH
    corr = clean_like[[SPEND[c] for c in CHANNELS] + ["brand_search_index", "organic_traffic_index", "revenue_inr"]].corr()
    summary["corr_search_amazon"] = float(corr.loc["google_search_spend", "amazon_ads_spend"])
    summary["corr_search_brandsearch"] = float(corr.loc["google_search_spend", "brand_search_index"])
    summary["corr_search_revenue"] = float(corr.loc["google_search_spend", "revenue_inr"])
    summary["corr_brandsearch_revenue"] = float(corr.loc["brand_search_index", "revenue_inr"])
    summary["corr_amazon_marketplace"] = float(
        clean_like["amazon_ads_spend"].corr(clean_like["marketplace_sale_flag"]))
    summary["corr_tv_festive"] = float(clean_like["tv_spend"].corr(clean_like["festive_flag"]))
    summary["corr_discount_marketplace"] = float(
        clean_like["avg_discount_pct"].corr(clean_like["marketplace_sale_flag"]))
    return summary, corr


def clean_data(raw, youtube_treatment="cpm_impute", meta_treatment="rescale_lakh",
               tv_credit_treatment="zero_exposure"):
    """Apply the documented corrections.

    The non-default treatments exist only so the sensitivity analysis can
    re-run the model under the alternatives I considered.
    """
    df = raw.copy()
    log = []

    # 1. Exact duplicate week (2025-03-10 appears twice with identical values).
    dup_mask = df.duplicated(keep="first")
    for r in df[dup_mask].itertuples():
        log.append(dict(week_start=r.week_start.date(), column="(row)", original="duplicate row",
                        cleaned="dropped", reason="Exact duplicate of the preceding row"))
    df = df[~dup_mask]
    if df["week_start"].duplicated().any():
        raise ValueError("Non-identical rows share a week_start; needs manual review")
    df = df.sort_values("week_start").reset_index(drop=True)

    # 2. Meta spend recorded in lakh for Oct-Dec 2023. Implied CPM is ~10^5 times
    #    too small while impressions look normal, so this is a unit problem, not
    #    a real near-zero spend.
    cpm = df["meta_spend"] / df["meta_impressions"] * 1000
    suspect = ~cpm.between(50, 500)
    df["flag_meta_unit_fix"] = suspect.astype(int)
    typical_cpm = cpm[~suspect].median()
    for i in df.index[suspect]:
        orig = df.at[i, "meta_spend"]
        if meta_treatment == "rescale_lakh":
            new = orig * LAKH
            reason = "Value in lakh (implied CPM ~1e-5x normal); multiplied by 1e5"
        elif meta_treatment == "cpm_impute":
            new = df.at[i, "meta_impressions"] * typical_cpm / 1000
            reason = "Re-estimated from impressions x median CPM"
        else:
            raise ValueError(meta_treatment)
        df.at[i, "meta_spend"] = new
        log.append(dict(week_start=df.at[i, "week_start"].date(), column="meta_spend",
                        original=orig, cleaned=round(new, 2), reason=reason))

    # 3. Missing YouTube spend. Impressions were delivered in all four weeks, and
    #    every recorded zero-spend week also has zero impressions, so "missing"
    #    here cannot mean "dark".
    yt_cpm = df["youtube_spend"] / df["youtube_impressions"].replace(0, np.nan) * 1000
    missing = df["youtube_spend"].isna()
    df["flag_youtube_imputed"] = missing.astype(int)
    for i in df.index[missing]:
        if youtube_treatment == "cpm_impute":
            local_cpm = _local_median(yt_cpm, i)
            new = df.at[i, "youtube_impressions"] * local_cpm / 1000
            reason = f"Imputed: impressions x local median CPM (Rs {local_cpm:.1f}, +/-4 weeks)"
        elif youtube_treatment == "zero":
            new = 0.0
            reason = "Set to zero (sensitivity only)"
        elif youtube_treatment == "interpolate":
            new = np.nan  # filled below
            reason = "Linear interpolation (sensitivity only)"
        else:
            raise ValueError(youtube_treatment)
        df.at[i, "youtube_spend"] = new
        log.append(dict(week_start=df.at[i, "week_start"].date(), column="youtube_spend",
                        original=np.nan, cleaned=None if np.isnan(new) else round(new, 2), reason=reason))
    if youtube_treatment == "interpolate":
        df["youtube_spend"] = df["youtube_spend"].interpolate()

    # 4. Negative TV spend (-12.5 lakh) the week after the Oct-Nov 2024 flight.
    #    Looks like a credit/make-good booked against that flight. Negative
    #    exposure is meaningless in a response curve, so exposure is set to 0;
    #    the credit is kept in a separate cost column.
    df["tv_credit_inr"] = 0.0
    neg = df["tv_spend"] < 0
    df["flag_tv_credit"] = neg.astype(int)
    for i in df.index[neg]:
        orig = df.at[i, "tv_spend"]
        df.at[i, "tv_credit_inr"] = orig
        df.at[i, "tv_spend"] = 0.0
        reason = "Negative spend treated as a credit note: exposure set to 0, credit kept in tv_credit_inr"
        if tv_credit_treatment == "net_against_flight":
            prev = i - 1
            df.at[prev, "tv_spend"] = df.at[prev, "tv_spend"] + orig
            reason += "; credit also netted off previous flight week (sensitivity)"
        log.append(dict(week_start=df.at[i, "week_start"].date(), column="tv_spend",
                        original=orig, cleaned=0.0, reason=reason))

    # Final integrity checks
    spend_cols = [SPEND[c] for c in CHANNELS]
    if df[spend_cols].isna().any().any():
        raise ValueError("Spend still has missing values after cleaning")
    if (df[spend_cols] < 0).any().any():
        raise ValueError("Negative spend remains after cleaning")
    if df["week_start"].diff().dropna().dt.days.ne(7).any():
        raise ValueError("Cleaned weeks are not contiguous")

    iso = df["week_start"].dt.isocalendar()
    df["iso_year"] = iso["year"].astype(int)
    df["iso_week"] = iso["week"].astype(int)
    return df, pd.DataFrame(log)
