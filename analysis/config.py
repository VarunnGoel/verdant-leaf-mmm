"""Paths and constants shared across the analysis."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "input" / "original"
OUTPUT_DIR = ROOT / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
TABLE_DIR = OUTPUT_DIR / "tables"
DIAG_DIR = OUTPUT_DIR / "diagnostics"
SUBMISSION_DIR = ROOT / "submission"

DATA_FILE = INPUT_DIR / "mmm_weekly_data.csv"
LIFT_FILE = INPUT_DIR / "lift_test_results.csv"
BASELINE_SCRIPT = INPUT_DIR / "baseline_mmm.py"

CHANNELS = ["meta", "google_search", "youtube", "influencer", "tv", "amazon_ads"]
SPEND = {c: f"{c}_spend" for c in CHANNELS}
LABELS = {
    "meta": "Meta",
    "google_search": "Google Search",
    "youtube": "YouTube",
    "influencer": "Influencer",
    "tv": "TV",
    "amazon_ads": "Amazon Ads",
}

EXPECTED_COLUMNS = [
    "week_start", "revenue_inr", "orders",
    "meta_spend", "google_search_spend", "youtube_spend",
    "influencer_spend", "tv_spend", "amazon_ads_spend",
    "meta_impressions", "youtube_impressions",
    "avg_discount_pct", "price_index",
    "festive_flag", "marketplace_sale_flag", "competitor_promo_flag", "new_launch_flag",
    "brand_search_index", "organic_traffic_index",
]

# Non-media drivers that are plausibly set independently of this week's ad spend.
CONTROLS = [
    "festive_flag", "marketplace_sale_flag", "competitor_promo_flag",
    "new_launch_flag", "avg_discount_pct", "price_index",
]
# Demand signals that advertising itself can move, so they are tested as
# sensitivities rather than used as default controls.
DEMAND_VARS = ["brand_search_index", "organic_traffic_index"]

CRORE = 1e7
LAKH = 1e5

# Budget question
Q1_2026_BUDGET = 16 * CRORE
BOUND_LOW, BOUND_HIGH = 0.5, 1.5
WEEKS_PER_QUARTER = 13

# Chronological split: tune on 2023-24 (ISO years), hold out ISO 2025 once.
TRAIN_END_ISO_YEAR = 2024
HOLDOUT_ISO_YEAR = 2025

RANDOM_SEED = 20260101
N_BOOT = 1000
BLOCK_LEN = 8  # weeks; long enough to keep a quarter's autocorrelation together

# Saturation strength used in the final model. Rolling CV on 2023-24 cannot
# separate kappa in {inf, 5, 3, 2} (scores within ~2.5% of each other), so a
# middle value is used and the budget is re-checked under the others.
FINAL_KAPPA = 3.0
KAPPA_CANDIDATES = [float("inf"), 5.0, 3.0, 2.0]

# Budget objective: expected uplift minus this many standard deviations of the
# bootstrapped uplift. 1.0 is roughly "plan for a 1-in-6 bad-luck outcome".
RISK_AVERSION = 1.0
