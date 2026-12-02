# Verdant Leaf: marketing mix review and Q1 2026 budget

This project reviews the agency's marketing mix model (`baseline_mmm.py`), audits and cleans the weekly export, builds a more defensible MMM, checks it against the Meta geo-holdout experiment, and recommends how to split the ₹16 Cr Jan–Mar 2026 budget. The PDF report is generated from the analysis outputs. No number in it is typed by hand.

## Reproduce everything

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_analysis.py             # ~10 s: cleaning, models, validation, budget, charts
python create_report.py            # builds submission/Verdant_Leaf_MMM_Report.pdf
python qa_checks.py                # 63 checks: data, budget, leakage, pacing, PDF vs tables
```

Python 3.12 was used. All paths are relative to this folder, and the bootstrap uses a fixed seed, so a re-run reproduces the same numbers.

## What's in the folder

| Path | What it is |
|---|---|
| `input/original/` | The supplied files, untouched (`mmm_weekly_data.csv`, `lift_test_results.csv`, `baseline_mmm.py`, `Assignment_Brief.pdf`). |
| `run_analysis.py` | The single entry point for the analysis. It runs the supplied baseline unchanged, audits and cleans the data, fits and compares models, validates on 2025, analyses the lift test, optimises the budget and draws the charts. |
| `create_report.py` | Builds the six-page PDF from `outputs/results.json` and the charts. It asserts the qualitative claims made in the text (e.g. "TV < ₹1 in every specification") and fails if the PDF is longer than six pages. |
| `qa_checks.py` | Recomputes key figures from the raw CSV without the analysis package and checks the budget constraints, the lift-test arithmetic and that the PDF quotes the same numbers as the tables. |
| `analysis/config.py` | Paths, channel names, budget rules, and the few fixed modelling settings (saturation strength, bootstrap size, risk aversion). |
| `analysis/data.py` | `load_data`, `audit_data`, `clean_data`. Every correction is logged and flagged. |
| `analysis/features.py` | Geometric carryover (adstock), saturation curve, and design-matrix construction. |
| `analysis/models.py` | Model specification, carryover selection by rolling CV, OLS with Newey–West errors, block bootstrap, and lift-test replay. |
| `analysis/validation.py` | Baseline refits, 2025 holdout benchmarks, error-by-quarter. |
| `analysis/budget.py` | 2025 reference spend (ISO-year convention), channel response curves, optimisers, and allocation checks. |
| `analysis/charts.py` | The four report figures. |
| `outputs/tables/` | CSVs behind every table in the report (see below). |
| `outputs/diagnostics/` | Baseline output as run, final model summary, VIFs, bootstrap draws, budget validation checks. |
| `outputs/charts/` | PNG figures used in the report. |
| `outputs/results.json` | Every number the report uses. |
| `AI_DECISION_LOG.md` | Where the initial approach was changed after looking at the evidence, including the candidate's review of the first version. |
| `CANDIDATE_REVIEW_AND_CONTRIBUTIONS.md` | The five review observations, how each was verified, and what changed. |
| `submission/` | The final PDF. |

### Key output tables

- `cleaned_weekly_data.csv`: 156 weeks, with `flag_meta_unit_fix`, `flag_youtube_imputed`, `flag_tv_credit` and `tv_credit_inr`.
- `data_corrections_log.csv`: original value, cleaned value and reason for every changed cell.
- `model_comparison.csv`: all specifications. Includes in-sample R², rolling CV error, 2025 holdout error, residual tests, VIF, coefficient drift and the Meta lift-test replay.
- `holdout_2025_metrics.csv`: MAE, RMSE, WAPE, R² and bias on 2025 for the final model and benchmarks.
- `channel_performance.csv`: average and marginal ROAS with bootstrap bands, contribution and carryover per channel.
- `decay_sensitivity.csv`, `cleaning_sensitivity.csv`, `saturation_and_decay_selection.csv`: robustness checks.
- `budget_allocation_q1_2026.csv`, `budget_scenarios.csv`: the recommendation, the bounds, and how each scenario scores under the bootstrap and under eight alternative models. `share_refits_positive_uplift` is the share of bootstrap refits with a positive modelled gain. It is conditional on the selected specification and is not a real-world probability.
- `meta_experiment_comparison.csv`: the experiment and the model replays side by side (2023–24 out-of-time replay, national-cut sensitivity, full-sample in-sample check).
- `diagnostics/planned_peak_week_vs_history.csv`, `diagnostics/weekly_pacing_check.json`: weekly peaks of the scaled plan vs the 2023–25 record, and the plan re-scored after pacing.

## Method in brief

1. **Cleaning.** Drop the exact duplicate week (10 Mar 2025). Rescale 13 Meta weeks recorded in lakh (Oct–Dec 2023): the evidence is implied CPM. Impute 4 missing YouTube spends from delivered impressions × local CPM. Treat the −₹12.5 lakh TV entry as a credit (zero exposure, cost kept separately).
2. **Baseline.** Reproduced exactly (153 rows, R² 0.872, Search 13.72), then critiqued: no trend or seasonality, no carryover, no saturation, missing calendar controls, autocorrelated errors, unstable coefficients.
3. **Final model.** Revenue ~ trend + 2 Fourier pairs + calendar controls + Σ β·saturate(adstock(spend)). Carryover is chosen per channel by rolling quarter-ahead CV inside 2023–24. Saturation strength is fixed (κ = 3) because CV cannot identify it, and alternatives are checked. Brand-search and organic-traffic indices are excluded because they are partly outcomes of advertising (tested as sensitivities).
4. **Validation.** Fit on 2023–24 and forecast 2025 once. Benchmarked against the agency spec, a no-media model and a seasonal naive forecast. Uncertainty comes from an 8-week moving-block bootstrap (1,000 refits).
5. **Meta experiment.** The final specification is refitted on 2023–24 only, so it has seen no 2025 revenue, and used to replay the test as designed: Meta dark in 20% of clusters for six weeks, read over ten. It gives 1.58, 90% band 0.37–1.97 (2023–24 block bootstrap), against a measured 1.39 (CI 0.94–1.84). A national 20% trim gives 1.23 as a sensitivity. The two are shown side by side, not blended. The experiment is used only for Meta, as validation and as a lower-bound stress test on the budget.
6. **Budget.** 2025 reference = ISO-2025 spend ÷ 4. The recommended split maximises expected uplift minus one standard deviation across bootstrap refits, within 50–150% and never above the highest quarter each channel ran in 2023–25. Totals and bounds are checked in code. The uplift is an average-quarter, steady-state estimate: the 2025 weekly pattern is scaled and run for a year. It is not a Jan–Mar forecast and not total revenue. The 50–150% rule is quarterly; 4 scaled weeks exceed the weekly record, and pacing them back keeps the quarterly totals.

## Known limitations

These are covered on page 6 of the report:
- TV's long-term effect is unmeasured.
- Search is partly endogenous to demand.
- Influencer and YouTube carryover is weakly identified.
- Saturation strength is assumed.
- The objective is revenue, not margin.
- The uplift is an average-quarter estimate, and the weekly plan needs pacing.
