"""Independent consistency checks on the finished outputs.

Run after run_analysis.py and create_report.py. Recomputes key figures from the
raw CSV without using the analysis package, then checks that the PDF quotes
the same numbers as the output tables. One section (leakage tests) does import
the analysis code: it scrambles 2025 revenue and confirms that nothing fitted
on 2023-24 (carryover choice, the replay model, its bootstrap) moves.

    python qa_checks.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
PDF = ROOT / "submission" / "Verdant_Leaf_MMM_Report.pdf"
CH = ["meta", "google_search", "youtube", "influencer", "tv", "amazon_ads"]

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))


raw = pd.read_csv(ROOT / "input" / "original" / "mmm_weekly_data.csv", parse_dates=["week_start"])
r = json.loads((OUT / "results.json").read_text())
alloc = pd.read_csv(OUT / "tables" / "budget_allocation_q1_2026.csv").set_index("channel")
clean = pd.read_csv(OUT / "tables" / "cleaned_weekly_data.csv", parse_dates=["week_start"])

# --- data handling -----------------------------------------------------------
check("raw rows = 157, unique weeks = 156", len(raw) == 157 and raw["week_start"].nunique() == 156)
check("cleaned has 156 contiguous Mondays", len(clean) == 156 and
      (clean["week_start"].diff().dropna().dt.days == 7).all() and (clean["week_start"].dt.day_of_week == 0).all())
check("no missing or negative spend after cleaning",
      clean[[f"{c}_spend" for c in CH]].notna().all().all() and (clean[[f"{c}_spend" for c in CH]] >= 0).all().all())
check("exactly 4 YouTube imputations and 13 Meta unit fixes",
      clean["flag_youtube_imputed"].sum() == 4 and clean["flag_meta_unit_fix"].sum() == 13)
dedup = raw.drop_duplicates().sort_values("week_start").reset_index(drop=True)
untouched = clean["flag_meta_unit_fix"] == 0
check("non-flagged Meta values unchanged from raw",
      np.allclose(clean.loc[untouched, "meta_spend"], dedup.loc[untouched, "meta_spend"]))

# --- independent 2025 reference spend (ISO year) ------------------------------
iso = dedup["week_start"].dt.isocalendar()
y25 = dedup[iso["year"].values == 2025]
check("ISO 2025 has 52 weeks", len(y25) == 52)
for c in ["meta", "google_search", "influencer", "tv", "amazon_ads"]:  # no corrections touch 2025 here
    indep = y25[f"{c}_spend"].sum() / 4 / 1e7
    check(f"2025 avg quarter {c}", abs(indep - alloc.loc[c, "avg_quarter_2025_cr"]) < 1e-6,
          f"{indep:.4f} vs {alloc.loc[c, 'avg_quarter_2025_cr']:.4f}")
yt_c = clean.loc[clean["week_start"].isin(y25["week_start"]), "youtube_spend"].sum() / 4 / 1e7
check("2025 avg quarter youtube (with imputed week)", abs(yt_c - alloc.loc["youtube", "avg_quarter_2025_cr"]) < 1e-6)

# --- budget constraints --------------------------------------------------------
rec = alloc["recommended_inr"]
check("recommended sums to Rs 16.00 Cr", abs(rec.sum() - 16e7) < 1, f"{rec.sum():,.0f}")
check("every channel within 50-150%",
      ((rec >= 0.5 * alloc["avg_quarter_2025_cr"] * 1e7 - 1) & (rec <= 1.5 * alloc["avg_quarter_2025_cr"] * 1e7 + 1)).all())
check("shares sum to 100%", abs(alloc["recommended_share"].sum() - 1) < 1e-9 and abs(alloc["current_share"].sum() - 1) < 1e-9)
check("crore and rupee columns reconcile", np.allclose(alloc["recommended_cr"] * 1e7, rec))
check("budget_validation.json all true",
      all(all(v.values()) for v in json.loads((OUT / "diagnostics" / "budget_validation.json").read_text()).values()))

# --- baseline and experiment ---------------------------------------------------
base_txt = (OUT / "diagnostics" / "baseline_output_original.txt").read_text()
check("baseline output shows 153 obs and R2 0.872", "No. Observations:                 153" in base_txt and "0.872" in base_txt)
check("baseline Search 13.72 in original output", re.search(r"google_search_spend\s+13\.72", base_txt) is not None)
lift = pd.read_csv(ROOT / "input" / "original" / "lift_test_results.csv").iloc[0]
check("lift iROAS = revenue / withheld", abs(lift["incremental_revenue_inr"] / lift["spend_withheld_inr"] - lift["measured_iroas"]) < 0.005)
in_test = dedup["week_start"].between("2025-04-07", "2025-05-12")
check("20% of recorded Meta spend in test = withheld",
      abs(0.2 * dedup.loc[in_test, "meta_spend"].sum() - lift["spend_withheld_inr"]) < 1000)

# --- Meta experiment: out-of-time replay ----------------------------------------
L = r["lift"]
check("experiment values unchanged (1.39, 0.94-1.84, 44.59 / 62.09 lakh)",
      (lift["measured_iroas"], lift["iroas_90ci_low"], lift["iroas_90ci_high"]) == (1.39, 0.94, 1.84)
      and lift["spend_withheld_inr"] == 4459000 and lift["incremental_revenue_inr"] == 6209000
      and L["experiment_iroas"] == 1.39 and L["experiment_ci90"] == [0.94, 1.84])
check("replay model fitted on 104 weeks ending before the test", L["train_rows"] == 104
      and pd.Timestamp(L["train_last_week"]) < pd.Timestamp(lift["test_start"]))
boot_tr = pd.read_csv(OUT / "diagnostics" / "bootstrap_coefficients_train_2023_24.csv")
check("training-only bootstrap has 1,000 draws", len(boot_tr) == 1000)
check("no precision-weighted Meta blend in outputs",
      not any("combined" in k or "calibrat" in k for k in L) and
      not any("calibrated" in c for c in pd.read_csv(OUT / "tables" / "budget_scenarios.csv").columns))
check("replay band brackets the point estimate", L["model_replay_p05"] < L["model_replay_iroas"] < L["model_replay_p95"])

import sys
sys.path.insert(0, str(ROOT))
from analysis.data import load_data, load_lift_test, clean_data          # noqa: E402
from analysis.models import (Spec, fit_ols, simulate_lift_test, select_decays,  # noqa: E402
                             moving_block_bootstrap, training_reference)
from analysis.config import FINAL_KAPPA                                    # noqa: E402

d0, _ = clean_data(load_data())
lt = load_lift_test()
tr = d0["iso_year"] <= 2024
ref0 = training_reference(d0, tr)
dec0 = r["final"]["decays"]
spec0 = Spec("qa", decays=dec0, kappa=FINAL_KAPPA, ref=ref0)
d1 = d0.copy()  # scramble every 2025 revenue value
d1.loc[~tr, "revenue_inr"] = np.random.default_rng(7).permutation(d1.loc[~tr, "revenue_inr"].values) * 1.5
rep0 = simulate_lift_test(d0, spec0, fit_ols(d0, spec0, rows=tr).params["meta"], lt)[1][0]
rep1 = simulate_lift_test(d1, spec0, fit_ols(d1, spec0, rows=tr).params["meta"], lt)[1][0]
check("replay matches results.json", abs(rep0 - L["model_replay_iroas"]) < 1e-9, f"{rep0:.4f}")
check("leakage: scrambling 2025 revenue leaves the replay unchanged", abs(rep0 - rep1) < 1e-9)
b0 = moving_block_bootstrap(d0, spec0, n_boot=50, rows=tr)["meta"].values
b1 = moving_block_bootstrap(d1, spec0, n_boot=50, rows=tr)["meta"].values
check("leakage: training-only bootstrap ignores 2025 revenue", np.allclose(b0, b1))
dec1, _ = select_decays(d1, Spec("t", kappa=FINAL_KAPPA, ref=ref0))
check("leakage: carryover selection ignores 2025 revenue", dec1 == dec0, str(dec1))
try:
    moving_block_bootstrap(d0, spec0, n_boot=1, rows=d0.index % 2 == 0)
    check("bootstrap rejects non-contiguous rows", False)
except ValueError:
    check("bootstrap rejects non-contiguous rows", True)

# --- weekly pacing (independent of the analysis package) ------------------------
pk = pd.read_csv(OUT / "diagnostics" / "planned_peak_week_vs_history.csv").set_index("channel")
over = 0
for c in CH:
    wk = clean.loc[clean["week_start"].isin(y25["week_start"]), f"{c}_spend"].values * alloc.loc[c, "multiplier_vs_2025"]
    cap = clean[f"{c}_spend"].max()
    n_over = int((wk > cap + 1).sum())
    over += n_over
    check(f"peak-week ratio {c}", abs(wk.max() / cap - pk.loc[c, "ratio"]) < 1e-9 and n_over == pk.loc[c, "weeks_above_historical_max"],
          f"{wk.max() / cap:.3f}, {n_over} wk over")
check("paced plan keeps totals and stays within history",
      pk["paced_total_matches"].all() and (pk["paced_peak_ratio"] <= 1 + 1e-9).all())
pace = json.loads((OUT / "diagnostics" / "weekly_pacing_check.json").read_text())
check("pacing summary matches peak table", pace["weeks_above_historical_max"] == over)

# --- PDF ----------------------------------------------------------------------
reader = PdfReader(str(PDF))
text = " ".join(p.extract_text() for p in reader.pages)
text = re.sub(r"\s+", " ", text)
check("PDF has <= 6 pages", len(reader.pages) <= 6, str(len(reader.pages)))
check("PDF is A4", all(abs(float(p.mediabox.width) - 595.28) < 1 and abs(float(p.mediabox.height) - 841.89) < 1
                       for p in reader.pages))
for c in CH:
    check(f"PDF quotes recommended {c}", f"₹{alloc.loc[c, 'recommended_cr']:.2f} Cr" in text)
scen = pd.read_csv(OUT / "tables" / "budget_scenarios.csv").set_index("scenario")
rec_s = scen.loc["Recommended (risk-adjusted)"]
check("PDF quotes expected uplift", f"₹{rec_s['uplift_vs_status_quo_cr']:.2f} Cr" in text)
hold = pd.read_csv(OUT / "tables" / "holdout_2025_metrics.csv").set_index("model")
check("PDF quotes final holdout WAPE", f"{hold.loc['Final: adstock + saturation', 'WAPE'] * 100:.1f}%" in text)
perf = pd.read_csv(OUT / "tables" / "channel_performance.csv").set_index("channel")
for c in CH:
    check(f"PDF quotes avg ROAS {c}", f"{perf.loc[c, 'avg_roas']:.2f}" in text)
check("PDF quotes out-of-time Meta replay and band",
      f"gives {L['model_replay_iroas']:.2f}, 90% band {L['model_replay_p05']:.2f}–{L['model_replay_p95']:.2f}" in text)
check("PDF quotes experiment as reported", "iROAS 1.39, 90% CI 0.94–1.84" in text and "₹62.1 lakh" in text and "₹44.6 lakh" in text)
check("PDF has no blended Meta figure", "1.35" not in text and "Combining the two" not in text)
# the old label may appear only where the AI section quotes it as the thing that was changed
check("PDF uses conditional bootstrap label", text.count("Chance of a gain") == text.count('"Chance of a gain" read like')
      and "Refits with positive uplift" in text
      and "not a real-world probability" in text)
check("PDF quotes share of refits with positive uplift", f"{rec_s['share_refits_positive_uplift'] * 100:.0f}%" in text)
check("PDF discloses weekly pacing", f"put {pace['weeks_above_historical_max']} weeks" in text
      and f"₹{pace['uplift_paced_cr']:.2f} Cr" in text)
check("PDF states uplift is average-quarter, not a Q1 forecast", "average-quarter" in text and "not a Q1" in text)
check("no placeholder text in PDF", not re.search(r"TODO|TBD|XXX|lorem|nan\b|None\b", text))

width = max(len(n) for n, _, _ in results)
for name, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {name.ljust(width)}  {detail}")
failed = [n for n, ok, _ in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
if failed:
    raise SystemExit(1)
