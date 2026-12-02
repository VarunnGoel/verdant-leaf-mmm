"""Verdant Leaf MMM: one command reproduces every number in the report.

    python run_analysis.py      # analysis, tables, charts, results.json
    python create_report.py     # builds the PDF from those outputs
"""
import json
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

from analysis import charts
from analysis.budget import (ResponseModel, optimise_allocation, optimise_risk_adjusted,
                             reference_quarterly_spend,
                             round_allocation, validate_allocation, peak_weekly_check,
                             marginal_return, schedule_response)
from analysis.config import (CHANNELS, SPEND, LABELS, CONTROLS, CRORE, Q1_2026_BUDGET,
                             BOUND_LOW, BOUND_HIGH, TRAIN_END_ISO_YEAR, HOLDOUT_ISO_YEAR,
                             FINAL_KAPPA, KAPPA_CANDIDATES, RISK_AVERSION, N_BOOT, BLOCK_LEN, RANDOM_SEED,
                             OUTPUT_DIR, TABLE_DIR, CHART_DIR, DIAG_DIR, INPUT_DIR, BASELINE_SCRIPT)
from analysis.data import load_data, load_lift_test, audit_data, clean_data
from analysis.models import (Spec, fit_ols, DECAY_GRID, select_decays, rolling_cv_mae, training_reference,
                             holdout_forecast, regression_metrics, moving_block_bootstrap,
                             residual_diagnostics, vif_table, simulate_lift_test, build_design,
                             channel_contributions)
from analysis.validation import baseline_on, holdout_table, residual_periods, baseline_rolling_cv

warnings.filterwarnings("ignore", category=FutureWarning)


def run_supplied_baseline():
    """Run baseline_mmm.py exactly as supplied, from its own folder."""
    out = subprocess.run([sys.executable, BASELINE_SCRIPT.name], cwd=INPUT_DIR,
                         capture_output=True, text=True, check=True)
    (DIAG_DIR / "baseline_output_original.txt").write_text(out.stdout)
    return out.stdout


def baseline_analysis(raw, df, train, test):
    res = baseline_on(raw.dropna())  # identical to the supplied script
    from statsmodels.stats.stattools import durbin_watson
    from statsmodels.stats.diagnostic import het_breuschpagan
    coefs = {c: float(res.params[SPEND[c]]) for c in CHANNELS}
    ses = {c: float(res.bse[SPEND[c]]) for c in CHANNELS}
    vif = vif_table(res.model.data.orig_exog)
    on_clean = baseline_on(df)
    # How unstable are the coefficients? Refit on each half of the data.
    halves = {}
    for label, rows in [("2023-24", train), ("2025", test)]:
        r = baseline_on(df, rows=rows)
        halves[label] = {c: float(r.params[SPEND[c]]) for c in CHANNELS}
    return {
        "n_obs": int(res.nobs),
        "r2": float(res.rsquared),
        "coef": coefs,
        "se": ses,
        "durbin_watson": float(durbin_watson(res.resid)),
        "condition_number": float(res.condition_number),
        "breusch_pagan_p": float(het_breuschpagan(res.resid, res.model.exog)[1]),
        "lag1_autocorr": float(pd.Series(res.resid.values).autocorr(1)),
        "vif": {k: float(v) for k, v in vif.items()},
        "clean_coef": {c: float(on_clean.params[SPEND[c]]) for c in CHANNELS},
        "clean_r2": float(on_clean.rsquared),
        "split_coefs": halves,
        "rows_dropped": int(len(raw) - res.nobs),
        "clean_cv_mae": baseline_rolling_cv(df),
        "clean_durbin_watson": float(durbin_watson(on_clean.resid)),
        "clean_n_params": int(len(on_clean.params)),
    }


def compare_models(df, train, test, ref, lift):
    """Fit the candidate ladder and collect comparable metrics."""
    rows, specs, decay_tables = [], {}, {}
    no_adstock = Spec("Corrected linear: raw spend + trend, season, controls", decays=None, ref=ref)
    specs["corrected"] = no_adstock

    kappa_rows = []
    for k in KAPPA_CANDIDATES:
        template = Spec("t", kappa=k, ref=ref)
        decays, hist = select_decays(df, template)
        spec = Spec(f"Adstock, kappa={k}", decays=decays, kappa=k, ref=ref)
        decay_tables[k] = hist
        pred, _ = holdout_forecast(df, spec, train, test)
        kappa_rows.append({"kappa": k, **{f"decay_{c}": decays[c] for c in CHANNELS},
                           "cv_mae": rolling_cv_mae(df.iloc[:104], spec),
                           "holdout_wape": regression_metrics(df.loc[test, "revenue_inr"], pred)["WAPE"]})
        if np.isinf(k):
            spec.name = "Adstock (linear response)"
            specs["adstock"] = spec
        if k == FINAL_KAPPA:
            spec.name = "Final: adstock + saturation"
            specs["final"] = spec
    kappa_df = pd.DataFrame(kappa_rows)

    final = specs["final"]
    specs["final_brand"] = Spec("Final + brand search", decays=final.decays, kappa=FINAL_KAPPA,
                                extra=("brand_search_index",), ref=ref)
    specs["final_organic"] = Spec("Final + organic traffic", decays=final.decays, kappa=FINAL_KAPPA,
                                  extra=("organic_traffic_index",), ref=ref)
    specs["final_both"] = Spec("Final + both demand indices", decays=final.decays, kappa=FINAL_KAPPA,
                               extra=("brand_search_index", "organic_traffic_index"), ref=ref)

    for key, spec in specs.items():
        res = fit_ols(df, spec)
        pred, _ = holdout_forecast(df, spec, train, test)
        hm = regression_metrics(df.loc[test, "revenue_inr"], pred)
        diag = residual_diagnostics(res)
        X = build_design(df, spec)
        vifs = vif_table(X)
        # Stability: same spec fitted on 2023-24 only vs all three years
        res_train = fit_ols(df, spec, rows=train)
        # Meta experiment replay. The out-of-time figure uses the 2023-24 fit, which
        # has seen no 2025 revenue; the full-sample figure is an in-sample check only.
        _, lift_train, _, _ = simulate_lift_test(df, spec, res_train.params["meta"], lift)
        _, lift_full, _, _ = simulate_lift_test(df, spec, res.params["meta"], lift)
        drift = np.mean([abs(res_train.params[c] - res.params[c]) / max(abs(res.params[c]), 1e-9)
                         for c in CHANNELS])
        rows.append({
            "key": key, "model": spec.name, "n_obs": int(res.nobs), "n_params": int(len(res.params)),
            "r2_in_sample": float(res.rsquared), "cv_mae_2023_24": rolling_cv_mae(df.iloc[:104], spec),
            "holdout_mae": hm["MAE"], "holdout_rmse": hm["RMSE"], "holdout_wape": hm["WAPE"],
            "holdout_r2": hm["R2"], "durbin_watson": diag["durbin_watson"],
            "ljung_box_p_lag4": diag["ljung_box_p_lag4"], "breusch_pagan_p": diag["breusch_pagan_p"],
            "max_media_vif": float(vifs[CHANNELS].max()),
            "coef_drift_train_vs_full": float(drift),
            "meta_lift_replay_train_only": float(lift_train[0]),
            "meta_lift_replay_full_sample": float(lift_full[0]),
            **{f"coef_{c}": float(res.params[c]) for c in CHANNELS},
            **{f"se_{c}": float(res.bse[c]) for c in CHANNELS},
        })
    return pd.DataFrame(rows), specs, kappa_df, decay_tables


def cleaning_sensitivity(raw, ref, decays):
    """Re-run the final spec under the alternative cleaning choices."""
    variants = [
        ("Chosen treatments", {}),
        ("YouTube missing = 0", {"youtube_treatment": "zero"}),
        ("YouTube missing interpolated", {"youtube_treatment": "interpolate"}),
        ("Meta Q4-23 from impressions x CPM", {"meta_treatment": "cpm_impute"}),
        ("TV credit netted off flight", {"tv_credit_treatment": "net_against_flight"}),
    ]
    rows = []
    for name, kw in variants:
        d, _ = clean_data(raw, **kw)
        spec = Spec(name, decays=decays, kappa=FINAL_KAPPA, ref=ref)
        res = fit_ols(d, spec)
        rows.append({"variant": name, "r2": res.rsquared, **{c: res.params[c] for c in CHANNELS}})
    # Dropping the four YouTube weeks (what the baseline does implicitly)
    d, _ = clean_data(raw, youtube_treatment="zero")
    keep = d["flag_youtube_imputed"] == 0
    spec = Spec("drop", decays=decays, kappa=FINAL_KAPPA, ref=ref)
    res = fit_ols(d, spec, rows=keep)
    rows.append({"variant": "YouTube weeks dropped from fit", "r2": res.rsquared,
                 **{c: res.params[c] for c in CHANNELS}})
    # Leaving the Meta lakh values uncorrected
    d, _ = clean_data(raw)
    bad = raw.drop_duplicates().sort_values("week_start").reset_index(drop=True)
    d["meta_spend"] = bad["meta_spend"].values
    res = fit_ols(d, Spec("meta raw", decays=decays, kappa=FINAL_KAPPA, ref=ref))
    rows.append({"variant": "Meta Q4-23 left uncorrected", "r2": res.rsquared,
                 **{c: res.params[c] for c in CHANNELS}})
    return pd.DataFrame(rows)


def channel_performance(df, spec, res, boot, rm, ref_q, year25):
    """Average and marginal return at the 2025 spend plan, with bootstrap bands."""
    g1 = rm.g(np.ones(len(CHANNELS)))
    dg1 = rm.dg(np.ones(len(CHANNELS)))
    B = boot[CHANNELS].values
    contrib = channel_contributions(df, spec, res)
    params = spec.media_params()
    rows = []
    for i, c in enumerate(CHANNELS):
        avg_draws = B[:, i] * g1[i] / ref_q[c]
        marg_draws = B[:, i] * dg1[i] / ref_q[c]
        decay = params[c][0]
        rows.append({
            "channel": c, "label": LABELS[c],
            "spend_2023_25_cr": df[SPEND[c]].sum() / CRORE,
            "spend_2025_cr": year25[SPEND[c]].sum() / CRORE,
            "share_of_2025_spend": year25[SPEND[c]].sum() / sum(year25[SPEND[x]].sum() for x in CHANNELS),
            "contribution_2025_cr": contrib.loc[year25.index, c].sum() / CRORE,
            "decay": decay,
            "half_life_weeks": (np.log(0.5) / np.log(decay)) if decay > 0 else 0.0,
            "beta_first_rupee": res.params[c],
            "avg_roas": res.params[c] * g1[i] / ref_q[c],
            "avg_roas_p05": np.percentile(avg_draws, 5), "avg_roas_p95": np.percentile(avg_draws, 95),
            "avg_roas_p10": np.percentile(avg_draws, 10), "avg_roas_p90": np.percentile(avg_draws, 90),
            "marginal_roas": res.params[c] * dg1[i] / ref_q[c],
            "marginal_p05": np.percentile(marg_draws, 5), "marginal_p95": np.percentile(marg_draws, 95),
            "prob_avg_roas_gt_1": float((avg_draws > 1).mean()),
            "prob_positive": float((B[:, i] > 0).mean()),
            "hac_t": res.params[c] / res.bse[c],
        })
    return pd.DataFrame(rows)


def decay_sensitivity(df, final, year25, ref_q):
    """How much does each channel's average return move with its carryover?"""
    rows = []
    for ch in CHANNELS:
        for d in DECAY_GRID:
            spec = Spec("decay test", decays=dict(final.decays, **{ch: d}), kappa=final.kappa, ref=final.ref)
            r = fit_ols(df, spec)
            g = ResponseModel(year25, spec).g(np.ones(len(CHANNELS)))
            i = CHANNELS.index(ch)
            rows.append({"channel": ch, "decay": d, "chosen": d == final.decays[ch],
                         "cv_mae": rolling_cv_mae(df.iloc[:104], spec),
                         "avg_roas": r.params[ch] * g[i] / ref_q[ch]})
    out = pd.DataFrame(rows)
    out["cv_vs_best_pct"] = out.groupby("channel")["cv_mae"].transform(lambda s: s / s.min() - 1)
    return out


def historical_quarter_caps(df, ref_q):
    """Highest ISO quarter each channel actually ran in 2023-25, relative to 2025 average."""
    q = df.assign(q=df["iso_year"].astype(str) + "Q" + ((df["iso_week"] - 1) // 13 + 1).clip(upper=4).astype(str))
    totals = q.groupby("q")[[SPEND[c] for c in CHANNELS]].sum()
    totals.columns = CHANNELS
    ratio = totals / ref_q
    return totals, ratio


def budget_analysis(df, spec, res, boot, rm, ref_q, year25, alt_models):
    beta = res.params[CHANNELS].values
    B = boot[CHANNELS].values
    sq = np.full(len(CHANNELS), Q1_2026_BUDGET / ref_q.sum())
    q_totals, q_ratio = historical_quarter_caps(df, ref_q)
    hist_cap = np.minimum(BOUND_HIGH, q_ratio.max().values)

    # Three ways of answering the same question, from most to least trusting:
    optimum = optimise_allocation(rm, beta, ref_q)                         # point estimates, 50-150% only
    optimum_hist = optimise_allocation(rm, beta, ref_q, high=hist_cap)     # ...and never above a quarter we've run
    recommended = optimise_risk_adjusted(rm, B, sq, ref_q, RISK_AVERSION, high=hist_cap)

    # Round to whole lakh, keep the exact total, re-derive multipliers
    rec_inr = round_allocation(recommended, ref_q)
    recommended = rec_inr / ref_q.values
    opt_inr = round_allocation(optimum, ref_q)
    optimum = opt_inr / ref_q.values
    opth_inr = round_allocation(optimum_hist, ref_q)
    optimum_hist = opth_inr / ref_q.values

    checks = {}
    for name, alloc in [("recommended", rec_inr), ("model_optimum", opt_inr),
                        ("model_optimum_within_history", opth_inr), ("status_quo_16cr", sq * ref_q.values)]:
        checks[name] = validate_allocation(alloc, ref_q)

    def evaluate(mults, total):
        u = B @ (rm.g(mults) - rm.g(sq))
        row = {"total_cr": total / CRORE,
               "incremental_media_revenue_cr": rm.revenue(mults, beta) / CRORE,
               "uplift_vs_status_quo_cr": (rm.revenue(mults, beta) - rm.revenue(sq, beta)) / CRORE,
               "uplift_p10_cr": np.percentile(u, 10) / CRORE, "uplift_p50_cr": np.percentile(u, 50) / CRORE,
               "uplift_p90_cr": np.percentile(u, 90) / CRORE,
               # Share of bootstrap refits with positive modelled uplift. Conditional on the
               # chosen carryover and saturation; not a real-world probability of a gain.
               "share_refits_positive_uplift": float((u > 0).mean())}
        for name, (rm_alt, b_alt) in alt_models.items():
            row[f"uplift_under_{name}_cr"] = (rm_alt.revenue(mults, b_alt) - rm_alt.revenue(sq, b_alt)) / CRORE
        media_rev = B @ rm.g(mults)
        row["media_revenue_p10_cr"] = np.percentile(media_rev, 10) / CRORE
        row["media_revenue_p90_cr"] = np.percentile(media_rev, 90) / CRORE
        return row

    hist_mults = np.ones(len(CHANNELS))
    scenarios = {
        "2025 average quarter (Rs 16.27 Cr)": (hist_mults, ref_q.sum()),
        "Status quo mix scaled to Rs 16 Cr": (sq, Q1_2026_BUDGET),
        "Model optimum (50-150% bounds only)": (optimum, Q1_2026_BUDGET),
        "Model optimum within historical range": (optimum_hist, Q1_2026_BUDGET),
        "Recommended (risk-adjusted)": (recommended, Q1_2026_BUDGET),
    }
    scen_rows = []
    for name, (m, total) in scenarios.items():
        scen_rows.append({"scenario": name, **{f"{c}_cr": m[i] * ref_q[c] / CRORE for i, c in enumerate(CHANNELS)},
                          **evaluate(m, total)})
    scen_df = pd.DataFrame(scen_rows)

    alloc = pd.DataFrame({
        "channel": CHANNELS, "label": [LABELS[c] for c in CHANNELS],
        "avg_quarter_2025_cr": ref_q.values / CRORE,
        "current_share": ref_q.values / ref_q.sum(),
        "status_quo_16cr_cr": sq * ref_q.values / CRORE,
        "recommended_cr": rec_inr / CRORE,
        "recommended_inr": rec_inr,
        "recommended_share": rec_inr / rec_inr.sum(),
        "change_vs_2025_pct": recommended - 1,
        "multiplier_vs_2025": recommended,
        "min_allowed_cr": BOUND_LOW * ref_q.values / CRORE,
        "max_allowed_cr": BOUND_HIGH * ref_q.values / CRORE,
        "highest_quarter_2023_25_ratio": q_ratio.max().values,
        "cap_used": hist_cap,
        "model_optimum_cr": opt_inr / CRORE,
        "model_optimum_within_history_cr": opth_inr / CRORE,
        "marginal_roas_at_recommended": [beta[i] * rm.dg(recommended)[i] / ref_q[c] for i, c in enumerate(CHANNELS)],
        "marginal_roas_at_status_quo": [beta[i] * rm.dg(sq)[i] / ref_q[c] for i, c in enumerate(CHANNELS)],
    })

    # Weekly pacing. The 50-150% rule is quarterly. Scaling the 2025 weekly pattern
    # can push single weeks above anything run in 2023-25, so re-score the plan with
    # those weeks trimmed to the historical weekly maximum and the excess spread over
    # the channel's other live weeks (same quarterly totals).
    peaks = peak_weekly_check(year25, recommended, df)
    caps = np.array([df[SPEND[c]].max() for c in CHANNELS])
    g_rec_paced = schedule_response(year25, recommended, spec, caps)
    g_sq_paced = schedule_response(year25, sq, spec, caps)
    g_rec = schedule_response(year25, recommended, spec)
    g_sq = schedule_response(year25, sq, spec)
    u_paced = B @ (g_rec_paced - g_sq_paced)
    pacing = {
        "weeks_above_historical_max": int(peaks["weeks_above_historical_max"].sum()),
        "channels_above": [c for c, n in zip(CHANNELS, peaks["weeks_above_historical_max"]) if n > 0],
        "spend_above_max_cr": float(peaks["spend_above_max_inr"].sum() / CRORE),
        "uplift_unpaced_cr": float(beta @ (g_rec - g_sq) / CRORE),
        "uplift_paced_cr": float(beta @ (g_rec_paced - g_sq_paced) / CRORE),
        "uplift_paced_p10_cr": float(np.percentile(u_paced, 10) / CRORE),
        "uplift_paced_p90_cr": float(np.percentile(u_paced, 90) / CRORE),
    }
    # Horizon: how many Q1-2025 weeks each channel was live (TV ran one week).
    q1_25 = year25[year25["iso_week"] <= 13]
    horizon = {
        "q1_2025_live_weeks": {c: int((q1_25[SPEND[c]] > 0).sum()) for c in CHANNELS},
        "q1_2025_spend_cr": {c: float(q1_25[SPEND[c]].sum() / CRORE) for c in CHANNELS},
    }
    return {
        "scenarios": scen_df, "allocation": alloc, "checks": checks, "quarter_ratio": q_ratio,
        "quarter_totals": q_totals, "peaks": peaks, "status_quo_mult": sq[0],
        "pacing": pacing, "horizon": horizon,
    }


def lift_test_analysis(df, spec, res_full, train, lift, kappa_specs):
    """Replay the Meta geo-holdout through a model that has never seen 2025 revenue.

    The final spec (carryover chosen by CV inside 2023-24, saturation scale from
    2023-24 spend) is re-fitted on 2023-24 rows only, and its uncertainty comes
    from a block bootstrap drawn from those same rows. The replay itself needs
    2025 *spend* (to rebuild carryover through April-May) but no 2025 revenue.
    The experiment and the model are reported side by side, not averaged: the
    model's band is conditional on fixed carryover and saturation, and the two
    do not measure exactly the same thing (national model vs test regions).
    """
    res_train = fit_ols(df, spec, rows=train)
    last_train = df.loc[train, "week_start"].max()
    if not last_train < pd.Timestamp(lift["test_start"]):
        raise RuntimeError("Training window overlaps the Meta experiment")
    boot_train = moving_block_bootstrap(df, spec, rows=train)
    withheld, iroas, n_test, n_window = simulate_lift_test(df, spec, res_train.params["meta"], lift)  # dark clusters
    _, iroas_boot, _, _ = simulate_lift_test(df, spec, boot_train["meta"].values, lift)
    _, iroas_full, _, _ = simulate_lift_test(df, spec, res_full.params["meta"], lift)
    # Sensitivity: cut national spend by 20% instead of darkening 20% of clusters
    _, nat, _, _ = simulate_lift_test(df, spec, res_train.params["meta"], lift, design="national_cut")
    _, nat_boot, _, _ = simulate_lift_test(df, spec, boot_train["meta"].values, lift, design="national_cut")
    exp = float(lift["measured_iroas"])
    lo, hi = float(lift["iroas_90ci_low"]), float(lift["iroas_90ci_high"])
    kappa_replays = {}
    for name, ks in kappa_specs.items():
        rk = fit_ols(df, ks, rows=train)
        kappa_replays[name] = {
            "dark_regions": float(simulate_lift_test(df, ks, rk.params["meta"], lift)[1][0]),
            "national_cut": float(simulate_lift_test(df, ks, rk.params["meta"], lift, design="national_cut")[1][0])}
    in_test = df["week_start"].between(lift["test_start"], lift["test_end"])
    return {
        "train_rows": int(train.sum()), "train_last_week": str(last_train.date()),
        "train_meta_coef": float(res_train.params["meta"]), "full_meta_coef": float(res_full.params["meta"]),
        "boot_train": boot_train,
        "test_weeks": n_test, "read_window_weeks": n_window,
        "withheld_reported_inr": float(lift["spend_withheld_inr"]),
        "withheld_from_data_inr": withheld,
        "meta_spend_in_test_inr": float(df.loc[in_test, "meta_spend"].sum()),
        "incremental_revenue_reported_inr": float(lift["incremental_revenue_inr"]),
        "reported_iroas_recomputed": float(lift["incremental_revenue_inr"] / lift["spend_withheld_inr"]),
        "experiment_iroas": exp, "experiment_ci90": [lo, hi],
        # Out-of-time replay: 2023-24 fit, 2023-24 block bootstrap (90% = P5-P95)
        "model_replay_iroas": float(iroas[0]), "model_replay_p05": float(np.percentile(iroas_boot, 5)),
        "model_replay_p95": float(np.percentile(iroas_boot, 95)),
        "model_replay_p50": float(np.percentile(iroas_boot, 50)),
        "model_replay_share_above_1": float((iroas_boot > 1).mean()),
        "model_point_inside_experiment_ci": bool(lo <= iroas[0] <= hi),
        "experiment_inside_model_band": bool(np.percentile(iroas_boot, 5) <= exp <= np.percentile(iroas_boot, 95)),
        "replay_train_only_by_kappa": kappa_replays,
        "national_cut_replay": float(nat[0]),
        "national_cut_p05": float(np.percentile(nat_boot, 5)),
        "national_cut_p95": float(np.percentile(nat_boot, 95)),
        # In-sample consistency check only: this model was fitted on the test weeks' revenue
        "full_sample_replay_in_sample": float(iroas_full[0]),
        "tv_on_during_test": int((df.loc[in_test, "tv_spend"] > 0).sum()),
    }


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, pd.Series):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def main():
    for d in (TABLE_DIR, CHART_DIR, DIAG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_SEED)

    # 1. Data
    raw = load_data()
    lift = load_lift_test()
    audit, corr = audit_data(raw)
    df, corrections = clean_data(raw)
    df.to_csv(TABLE_DIR / "cleaned_weekly_data.csv", index=False)
    corrections.to_csv(TABLE_DIR / "data_corrections_log.csv", index=False)
    corr.round(3).to_csv(DIAG_DIR / "correlations_cleaned.csv")
    print(f"Data: {len(raw)} raw rows -> {len(df)} clean weeks, {len(corrections)} corrections logged")

    train = df["iso_year"] <= TRAIN_END_ISO_YEAR
    test = df["iso_year"] == HOLDOUT_ISO_YEAR
    ref = training_reference(df, train)

    # 2. Baseline
    baseline_stdout = run_supplied_baseline()
    base = baseline_analysis(raw, df, train, test)
    if f"{base['r2']:.3f}" not in baseline_stdout:
        raise RuntimeError("In-code baseline does not match the supplied script's output")
    print(f"Baseline reproduced: n={base['n_obs']}, R2={base['r2']:.3f}, "
          f"Search coef={base['coef']['google_search']:.2f}")

    # 3. Candidate models
    comparison, specs, kappa_df, decay_tables = compare_models(df, train, test, ref, lift)
    comparison.to_csv(TABLE_DIR / "model_comparison.csv", index=False)
    kappa_df.to_csv(TABLE_DIR / "saturation_and_decay_selection.csv", index=False)
    decay_tables[FINAL_KAPPA].to_csv(TABLE_DIR / "decay_search_final_kappa.csv", index=False)
    final = specs["final"]
    print("Final decays:", final.decays)

    # 4. Final model, validation, uncertainty
    res = fit_ols(df, final)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # summary's overall F-test; see fit_ols
        (DIAG_DIR / "final_model_summary.txt").write_text(str(res.summary()))
    coef_table = pd.DataFrame({"coef": res.params, "hac_se": res.bse, "t": res.tvalues, "p": res.pvalues})
    coef_table.to_csv(TABLE_DIR / "final_model_coefficients.csv")
    diag = residual_diagnostics(res)
    vifs = vif_table(build_design(df, final))
    vifs.to_csv(DIAG_DIR / "final_model_vif.csv")

    holdout_df, holdout_preds = holdout_table(df, train, test, [specs["adstock"], final])
    holdout_df.to_csv(TABLE_DIR / "holdout_2025_metrics.csv", index=False)
    final_pred = holdout_preds[final.name]
    iso_q = ((df.loc[test, "iso_week"] - 1) // 13 + 1).clip(upper=4)
    by_quarter = residual_periods(df.loc[test, "revenue_inr"], final_pred, iso_q)
    by_quarter.to_csv(DIAG_DIR / "holdout_error_by_quarter.csv")
    holdout_resid = pd.Series(np.asarray(final_pred) - df.loc[test, "revenue_inr"].values)
    holdout_diag = {"lag1_autocorr": float(holdout_resid.autocorr(1)),
                    "share_weeks_over": float((holdout_resid > 0).mean())}

    boot = moving_block_bootstrap(df, final, n_boot=N_BOOT, block=BLOCK_LEN, seed=RANDOM_SEED)
    boot.to_csv(DIAG_DIR / "bootstrap_coefficients.csv", index=False)

    kappa_specs = {}
    for k in KAPPA_CANDIDATES:
        if k == FINAL_KAPPA:
            continue
        row = kappa_df[kappa_df["kappa"] == k].iloc[0]
        kappa_specs["linear" if np.isinf(k) else f"kappa_{k:g}"] = Spec(
            f"kappa {k}", decays={c: row[f"decay_{c}"] for c in CHANNELS}, kappa=k, ref=ref)
    lift_info = lift_test_analysis(df, final, res, train, lift, kappa_specs)
    lift_info.pop("boot_train").to_csv(DIAG_DIR / "bootstrap_coefficients_train_2023_24.csv", index=False)

    ref_q, year25 = reference_quarterly_spend(df)
    rm = ResponseModel(year25, final)
    perf = channel_performance(df, final, res, boot, rm, ref_q, year25)
    perf.to_csv(TABLE_DIR / "channel_performance.csv", index=False)

    # Alternative models used to stress-test the budget
    alt_models = {}
    for name, spec in kappa_specs.items():
        r = fit_ols(df, spec)
        alt_models[name] = (ResponseModel(year25, spec), r.params[CHANNELS].values)
    for ch in ["influencer", "tv"]:  # carryover the data cannot pin down
        spec = Spec(f"slow {ch}", decays=dict(final.decays, **{ch: 0.8}), kappa=FINAL_KAPPA, ref=ref)
        r = fit_ols(df, spec)
        alt_models[f"slow_{ch}"] = (ResponseModel(year25, spec), r.params[CHANNELS].values)
    for key in ["final_brand", "final_organic"]:
        r = fit_ols(df, specs[key])
        alt_models[key.replace("final_", "plus_")] = (ResponseModel(year25, specs[key]), r.params[CHANNELS].values)

    # Stress test, not calibration: Meta only, scaled so the full-sample model's
    # replay of the experiment equals the experiment's lower 90% bound. Asks whether
    # the plan still pays if Meta is as weak as the test plausibly allows.
    meta_low = res.params[CHANNELS].values.copy()
    meta_low[0] *= lift_info["experiment_ci90"][0] / lift_info["full_sample_replay_in_sample"]
    alt_models["meta_at_experiment_low"] = (rm, meta_low)
    lift_info["meta_stress_scale"] = float(meta_low[0] / res.params["meta"])

    budget = budget_analysis(df, final, res, boot, rm, ref_q, year25, alt_models)
    budget["scenarios"].to_csv(TABLE_DIR / "budget_scenarios.csv", index=False)
    budget["allocation"].to_csv(TABLE_DIR / "budget_allocation_q1_2026.csv", index=False)
    budget["quarter_ratio"].to_csv(TABLE_DIR / "historical_quarterly_spend_vs_2025avg.csv")
    budget["peaks"].to_csv(DIAG_DIR / "planned_peak_week_vs_history.csv", index=False)
    (DIAG_DIR / "weekly_pacing_check.json").write_text(json.dumps(to_jsonable(budget["pacing"]), indent=2))
    pd.DataFrame([
        {"estimate": "Geo-holdout experiment (as reported)", "data_used": "Test vs synthetic-control regions; 6 test weeks from 7 Apr 2025 plus 4 read weeks",
         "iroas": lift_info["experiment_iroas"], "low_90": lift_info["experiment_ci90"][0],
         "high_90": lift_info["experiment_ci90"][1], "role": "Causal evidence; unchanged"},
        {"estimate": "Model replay, 2023-24 fit, 20% of clusters dark (out-of-time)", "data_used": f"{lift_info['train_rows']} weeks to {lift_info['train_last_week']}",
         "iroas": lift_info["model_replay_iroas"], "low_90": lift_info["model_replay_p05"],
         "high_90": lift_info["model_replay_p95"], "role": "Validation against the experiment"},
        {"estimate": "Model replay, 2023-24 fit, national 20% cut (sensitivity)",
         "data_used": f"{lift_info['train_rows']} weeks to {lift_info['train_last_week']}",
         "iroas": lift_info["national_cut_replay"], "low_90": lift_info["national_cut_p05"],
         "high_90": lift_info["national_cut_p95"], "role": "Measures the last 20% of spend, not the test design"},
        {"estimate": "Model replay, full-sample fit (in-sample)", "data_used": "All 156 weeks incl. test weeks",
         "iroas": lift_info["full_sample_replay_in_sample"], "low_90": np.nan, "high_90": np.nan,
         "role": "Consistency check only; not validation"},
    ]).to_csv(TABLE_DIR / "meta_experiment_comparison.csv", index=False)
    (DIAG_DIR / "budget_validation.json").write_text(json.dumps(to_jsonable(budget["checks"]), indent=2))

    decay_sens = decay_sensitivity(df, final, year25, ref_q)
    decay_sens.to_csv(TABLE_DIR / "decay_sensitivity.csv", index=False)

    sens = cleaning_sensitivity(raw, ref, final.decays)
    sens.to_csv(TABLE_DIR / "cleaning_sensitivity.csv", index=False)

    # Revenue context for the uplift
    q1_2025 = df[(df["iso_year"] == 2025) & (df["iso_week"] <= 13)]
    rev_2025_q = df.loc[test, "revenue_inr"].sum() / 4

    results = {
        "audit": audit, "corrections": corrections, "baseline": base,
        "comparison": comparison, "kappa_selection": kappa_df,
        "final": {"decays": final.decays, "kappa": FINAL_KAPPA, "ref_live_week_spend": ref,
                  "r2": float(res.rsquared), "adj_r2": float(res.rsquared_adj), "n_obs": int(res.nobs),
                  "n_params": int(len(res.params)), "diagnostics": diag,
                  "vif_media": {c: float(vifs[c]) for c in CHANNELS},
                  "coef": {k: float(v) for k, v in res.params.items()},
                  "se": {k: float(v) for k, v in res.bse.items()},
                  "p": {k: float(v) for k, v in res.pvalues.items()},
                  "holdout_quarter_error": by_quarter.reset_index().to_dict(orient="records"),
                  "holdout_resid": holdout_diag},
        "holdout": holdout_df, "lift": lift_info, "performance": perf,
        "reference_quarter_cr": (ref_q / CRORE).to_dict(),
        "reference_quarter_total_cr": float(ref_q.sum() / CRORE),
        "youtube_ref_if_missing_as_zero_cr": float(
            raw.drop_duplicates().assign(y=lambda d: pd.to_datetime(d["week_start"]).dt.isocalendar().year)
            .query("y == 2025")["youtube_spend"].sum() / 4 / CRORE),
        "budget": {k: v for k, v in budget.items() if k != "quarter_totals"},
        "cleaning_sensitivity": sens, "decay_sensitivity": decay_sens,
        "context": {"q1_2025_revenue_cr": float(q1_2025["revenue_inr"].sum() / CRORE),
                    "avg_quarter_revenue_2025_cr": float(rev_2025_q / CRORE),
                    "revenue_by_iso_year_cr": (df.groupby("iso_year")["revenue_inr"].sum() / CRORE).to_dict(),
                    "channel_spend_by_iso_year_cr": {c: (df.groupby("iso_year")[SPEND[c]].sum() / CRORE).to_dict()
                                                     for c in CHANNELS},
                    "spend_by_iso_year_cr": (df.groupby("iso_year")[[SPEND[c] for c in CHANNELS]].sum().sum(axis=1) / CRORE).to_dict(),
                    "aov_by_iso_year": (df.groupby("iso_year").apply(lambda d: d["revenue_inr"].sum() / d["orders"].sum())).to_dict(),
                    "price_index_by_iso_year": df.groupby("iso_year")["price_index"].mean().to_dict()},
        "settings": {"n_boot": N_BOOT, "block_len": BLOCK_LEN, "seed": RANDOM_SEED,
                     "controls": CONTROLS, "budget_cr": Q1_2026_BUDGET / CRORE,
                     "risk_aversion": RISK_AVERSION},
    }
    (OUTPUT_DIR / "results.json").write_text(json.dumps(to_jsonable(results), indent=2, default=str))

    charts.make_all(df, raw, res, final, holdout_preds, final.name, perf, base, budget, lift_info, train, test)
    print("Recommended allocation (Rs Cr):")
    print(budget["allocation"][["label", "avg_quarter_2025_cr", "recommended_cr", "change_vs_2025_pct"]]
          .round(3).to_string(index=False))
    print("Outputs written to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
