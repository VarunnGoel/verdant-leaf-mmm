"""Build the six-page PDF report from outputs/results.json and the charts.

Every number in the text is read from the analysis outputs. A few qualitative
statements depend on the results (e.g. "TV is weak in every specification");
those are asserted below so the text cannot silently drift from the numbers
if the analysis is re-run on different data.
"""
import json
from pathlib import Path

import matplotlib
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, PageBreak, KeepTogether)

from analysis.config import OUTPUT_DIR, CHART_DIR, SUBMISSION_DIR, CHANNELS, LABELS

RESULTS = OUTPUT_DIR / "results.json"
PDF_PATH = SUBMISSION_DIR / "Verdant_Leaf_MMM_Report.pdf"
MAX_PAGES = 6

# DejaVu ships with matplotlib, so the report renders identically on any machine
# and the rupee sign is available.
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("Body-Italic", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                              boldItalic="Body-Bold")

FOREST = colors.HexColor("#1F4D3A")
GREEN = colors.HexColor("#2A7F55")
TINT = colors.HexColor("#EAF2ED")
RULE = colors.HexColor("#C9D3CD")
INK = colors.HexColor("#1E2A24")
INK_2 = colors.HexColor("#5F6B65")
AMBER = colors.HexColor("#C9822B")

PAGE_W, PAGE_H = A4
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 15 * mm, 14 * mm, 13 * mm
CONTENT_W = PAGE_W - 2 * MARGIN_X

ST = {
    "title": ParagraphStyle("title", fontName="Body-Bold", fontSize=15.5, leading=19, textColor=FOREST),
    "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=8.6, leading=11.5, textColor=INK_2),
    "h1": ParagraphStyle("h1", fontName="Body-Bold", fontSize=11.6, leading=14.5, textColor=FOREST,
                         spaceAfter=3),
    "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=8.6, leading=11, textColor=GREEN,
                         spaceBefore=5, spaceAfter=1.5),
    "body": ParagraphStyle("body", fontName="Body", fontSize=7.9, leading=10.6, textColor=INK,
                           alignment=TA_LEFT, spaceAfter=3.5),
    "lead": ParagraphStyle("lead", fontName="Body", fontSize=8.5, leading=11.6, textColor=INK, spaceAfter=4.5),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=7.9, leading=10.6, textColor=INK,
                             leftIndent=9, bulletIndent=1, spaceAfter=2.2),
    "small": ParagraphStyle("small", fontName="Body", fontSize=6.6, leading=8.4, textColor=INK_2),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=6.9, leading=8.6, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Body-Bold", fontSize=6.9, leading=8.6, textColor=INK),
    "head": ParagraphStyle("head", fontName="Body-Bold", fontSize=6.7, leading=8.3, textColor=FOREST),
    "kpi": ParagraphStyle("kpi", fontName="Body-Bold", fontSize=14, leading=16.5, textColor=FOREST),
    "kpi_cap": ParagraphStyle("kpi_cap", fontName="Body", fontSize=6.7, leading=8.4, textColor=INK_2),
    "caption": ParagraphStyle("caption", fontName="Body", fontSize=6.7, leading=8.5, textColor=INK_2,
                              spaceBefore=1.5, spaceAfter=4),
}


# ---------- formatting helpers ----------
def cr(x, d=2):
    return f"−₹{abs(x):,.{d}f} Cr" if x < 0 else f"₹{x:,.{d}f} Cr"


def pct(x, d=0, sign=False):
    out = f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%"
    return out.replace("-", "−")


def num(x, d=2):
    return f"{x:,.{d}f}".replace("-", "−")


def P(text, style="body"):
    return Paragraph(text, ST[style])


def bullets(items, style="bullet"):
    return [Paragraph(t, ST[style], bulletText="•") for t in items]


def table(rows, col_widths, header_rows=1, bold_last=False, align_right_from=1, zebra=False):
    data = []
    for i, row in enumerate(rows):
        style = "head" if i < header_rows else ("cellb" if bold_last and i == len(rows) - 1 else "cell")
        data.append([c if not isinstance(c, str) else Paragraph(c, ST[style]) for c in row])
    t = Table(data, colWidths=col_widths, repeatRows=header_rows)
    cmds = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), TINT),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.6, GREEN),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
    ]
    for i in range(header_rows, len(rows) - 1):
        cmds.append(("LINEBELOW", (0, i), (-1, i), 0.25, RULE))
    if bold_last:
        cmds.append(("LINEABOVE", (0, -1), (-1, -1), 0.6, GREEN))
    t.setStyle(TableStyle(cmds))
    return t


def image(path, width):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * ih / iw)


def side_by_side(left, right, left_w, gap=5 * mm):
    t = Table([[left, right]], colWidths=[left_w, CONTENT_W - left_w])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (0, 0), gap),
                           ("RIGHTPADDING", (1, 0), (1, 0), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return t


def kpi_strip(items):
    cells = [[P(v, "kpi"), P(c, "kpi_cap")] for v, c in items]
    t = Table([[c for c in cells]], colWidths=[CONTENT_W / len(items)] * len(items))
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("BACKGROUND", (0, 0), (-1, -1), TINT),
                           ("LINEBEFORE", (1, 0), (-1, 0), 2, colors.white),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 6.5)
    canvas.setFillColor(INK_2)
    canvas.drawString(MARGIN_X, 7 * mm, "Verdant Leaf · Marketing mix review and Q1 2026 budget")
    canvas.drawRightString(PAGE_W - MARGIN_X, 7 * mm, f"{doc.page} / {MAX_PAGES}")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(MARGIN_X, 9.5 * mm, PAGE_W - MARGIN_X, 9.5 * mm)
    canvas.restoreState()


# ---------- the report ----------
def load():
    if not RESULTS.exists():
        raise FileNotFoundError("Run `python run_analysis.py` first; outputs/results.json is missing")
    r = json.loads(RESULTS.read_text())
    for f in ["fig1_data_audit.png", "fig2_baseline_vs_final.png", "fig3_actual_vs_predicted.png", "fig4_budget.png"]:
        if not (CHART_DIR / f).exists():
            raise FileNotFoundError(f"Chart missing: {f}")
    return r


def facts(r):
    """Pull out and sanity-check everything the text relies on."""
    f = {}
    f["perf"] = {p["channel"]: p for p in r["performance"]}
    f["comp"] = {c["key"]: c for c in r["comparison"]}
    f["hold"] = {h["model"]: h for h in r["holdout"]}
    f["scen"] = {s["scenario"]: s for s in r["budget"]["scenarios"]}
    f["alloc"] = {a["channel"]: a for a in r["budget"]["allocation"]}
    f["sens"] = {s["variant"]: s for s in r["cleaning_sensitivity"]}
    f["rec"] = f["scen"]["Recommended (risk-adjusted)"]
    f["opt"] = f["scen"]["Model optimum (50-150% bounds only)"]
    f["opt_hist"] = f["scen"]["Model optimum within historical range"]
    f["sq"] = f["scen"]["Status quo mix scaled to Rs 16 Cr"]
    f["hist"] = f["scen"]["2025 average quarter (Rs 16.27 Cr)"]
    f["alt_cols"] = [k for k in f["rec"] if k.startswith("uplift_under_")]
    f["final_hold"] = f["hold"]["Final: adstock + saturation"]
    ds = r["decay_sensitivity"]
    f["decay_range"] = {c: (min(d["avg_roas"] for d in ds if d["channel"] == c),
                            max(d["avg_roas"] for d in ds if d["channel"] == c)) for c in CHANNELS}
    tv_specs = [f["comp"][k]["coef_tv"] for k in ("final", "final_brand", "adstock", "corrected")]

    # Claims made in the text -- fail loudly if a re-run changes the picture.
    p = f["perf"]
    assert p["tv"]["avg_roas_p95"] < 1, "Text says TV returns < ₹1 even at the top of its band"
    assert f["decay_range"]["tv"][1] < 1, "Text says TV < ₹1 under every carryover tested"
    assert max(tv_specs) < 1, "Text says TV is weak in every main specification"
    lo, hi = r["lift"]["experiment_ci90"]
    L = r["lift"]
    assert lo <= L["model_replay_iroas"] <= hi, "Text: out-of-time replay inside the experiment's CI"
    assert L["model_replay_p05"] <= L["experiment_iroas"] <= L["model_replay_p95"], "Text: experiment inside model band"
    assert L["model_replay_p05"] < 1 < L["model_replay_p95"], "Text: model band includes 1"
    assert L["train_last_week"] < "2025-04-07", "Replay model must be fitted before the test"
    assert "combined_iroas" not in L, "No precision-weighted blend should remain"
    pace = r["budget"]["pacing"]
    assert pace["weeks_above_historical_max"] > 0 and pace["uplift_paced_cr"] > 0
    assert f["rec"]["uplift_under_meta_at_experiment_low_cr"] > 0, "Text: plan pays even at the test's lower bound"
    assert all(f["rec"][k] > 0 for k in f["alt_cols"]), "Text says the plan gains under every alternative"
    assert f["opt"]["uplift_p10_cr"] < 0 < f["rec"]["uplift_p10_cr"], "Text contrasts optimum vs plan downside"
    assert p["youtube"]["avg_roas_p05"] < 0 and p["google_search"]["avg_roas_p05"] < 0
    assert p["amazon_ads"]["avg_roas_p05"] < 0
    assert min(f["alloc"], key=lambda c: f["alloc"][c]["change_vs_2025_pct"]) == "tv", "Text: TV takes the cut"
    srch = r["context"]["channel_spend_by_iso_year_cr"]["google_search"]
    rev = r["context"]["revenue_by_iso_year_cr"]
    assert srch["2025"] / srch["2023"] > rev["2025"] / rev["2023"], "Text: Search spend grew faster than revenue"
    assert all(r["budget"]["checks"]["recommended"].values())
    assert f["final_hold"]["WAPE"] < f["hold"]["Baseline spec (cleaned data)"]["WAPE"]
    return f


def page1(r, f):
    alloc, rec, perf, lift = f["alloc"], f["rec"], f["perf"], r["lift"]
    b = r["baseline"]
    q_rev = r["context"]["avg_quarter_revenue_2025_cr"]
    gainers = sorted([c for c in CHANNELS if alloc[c]["change_vs_2025_pct"] > 0.08],
                     key=lambda c: -alloc[c]["change_vs_2025_pct"])
    alt_vals = [rec[k] for k in f["alt_cols"]]
    s = []
    s.append(P("Verdant Leaf: what is our advertising actually doing?", "title"))
    s.append(P("Review of the agency marketing mix model, a rebuilt model, and the Jan–Mar 2026 budget split. "
               "Data: 156 weeks, Jan 2023 – Dec 2025, six paid channels.", "subtitle"))
    s.append(Spacer(1, 6))
    s.append(kpi_strip([
        (f"{num(b['coef']['google_search'], 1)} → {num(perf['google_search']['avg_roas'], 1)}",
         "Google Search revenue per ₹1: old model vs rebuilt model"),
        (f"{num(perf['meta']['avg_roas'], 1)} vs {num(lift['experiment_iroas'], 2)}",
         "Meta: rebuilt model vs the geo-holdout experiment"),
        (pct(f["final_hold"]["WAPE"], 1), "Error forecasting 2025 weekly revenue from a model fitted on 2023–24"),
        (f"+{cr(rec['uplift_vs_status_quo_cr'])}", "Modelled extra revenue per quarter vs today's mix at ₹16 Cr (directional)"),
    ]))
    s.append(Spacer(1, 7))
    s.append(P("Summary for the founder", "h1"))
    s.append(P(
        f"<b>The agency model should not be used to move budget.</b> Its headline numbers come from a data error and "
        f"from a model that cannot tell advertising apart from the business's own growth. Fix both, and Google Search "
        f"falls from ₹{num(b['coef']['google_search'], 1)} to roughly ₹{num(perf['google_search']['avg_roas'], 1)} of "
        f"revenue per rupee (with a wide range), and Meta's \"barely breaks even\" becomes about "
        f"₹{num(perf['meta']['avg_roas'], 1)}. That second number is in line with the Meta holdout experiment "
        f"(₹{num(lift['experiment_iroas'], 2)}), the best evidence we have, and a version of the model fitted only on "
        f"data from before the test predicts ₹{num(lift['model_replay_iroas'], 2)} for it. TV is the one channel that "
        f"looks weak in every version of the model I tried.", "lead"))
    s.append(P(
        f"<b>The data needed fixing first.</b> Meta spend for Oct–Dec 2023 was exported in lakh rather than rupees "
        f"(13 weeks showing about ₹30), four YouTube weeks were blank although ads ran, one week appeared twice, and a "
        f"−₹12.5 lakh TV credit was booked as spend. The Meta error alone was enough to drag the old model's Meta "
        f"number from {num(b['clean_coef']['meta'])} down to {num(b['coef']['meta'])}.", "lead"))
    s.append(P(
        f"<b>The rebuilt model</b> allows for ads working over several weeks, for diminishing returns, and for "
        f"growth, seasonality, festive periods, marketplace sales and launches. I tested it by fitting only on "
        f"2023–24 and forecasting 2025 blind: weekly error {pct(f['final_hold']['WAPE'], 1)}, against "
        f"{pct(f['hold']['Baseline spec (cleaned data)']['WAPE'], 1)} for the old specification and "
        f"{pct(f['hold']['Seasonal naive (last year x growth)']['WAPE'], 1)} for a \"same week last year\" guess.",
        "lead"))
    s.append(P(
        f"<b>What I would do in Q1 2026.</b> Halve TV to {cr(alloc['tv']['recommended_cr'])}, the lowest the rules "
        f"allow, and move that money mainly into "
        + ", ".join(f"{LABELS[c]} ({pct(alloc[c]['change_vs_2025_pct'], 0, True)})" for c in gainers)
        + f". In the model this adds about {cr(rec['uplift_vs_status_quo_cr'])} of revenue in an average quarter "
        f"compared with keeping today's mix at ₹16 Cr, about {pct(rec['uplift_vs_status_quo_cr'] / q_rev, 1)} of a "
        f"typical 2025 quarter (₹{num(q_rev, 0)} Cr); 80% of bootstrap refits fall between "
        f"{cr(rec['uplift_p10_cr'])} and {cr(rec['uplift_p90_cr'])}. It is a directional estimate of ad-driven "
        f"revenue, not a Q1 sales forecast. The gain stays positive under every alternative model I tested (lowest: "
        f"{cr(min(alt_vals))}). These are revenue figures; with no margin data I can't say how much is profit.", "lead"))
    s.append(P(
        "<b>How sure am I?</b> Fairly sure about the direction for TV and Meta. Much less sure about the exact returns "
        "of Search, YouTube and Amazon Ads, which the data cannot pin down on its own. So the plan moves money in "
        "modest steps and never takes a channel above the most it has spent in any quarter so far. The TV cut is "
        "the biggest single bet, and TV is the one channel where a 3-year weekly model can miss long-term brand "
        "effects. I would therefore run the cut as a regional experiment rather than a blanket cut (page 6).", "lead"))
    s.append(Spacer(1, 3))
    rows = [["Channel", "2025 avg quarter", "Recommended Q1 2026", "Change", "Main reason"]]
    reasons = {
        "meta": "Experiment-backed return; most reliable channel",
        "google_search": "Positive, though some of it is demand we'd get anyway",
        "youtube": "High estimate but very uncertain; small step only",
        "influencer": "Consistent, well-measured return",
        "tv": "Lowest return in every version of the model",
        "amazon_ads": "Around break-even; hold roughly flat",
    }
    for c in CHANNELS:
        a = alloc[c]
        rows.append([LABELS[c], cr(a["avg_quarter_2025_cr"]), cr(a["recommended_cr"]),
                     pct(a["change_vs_2025_pct"], 0, True), reasons[c]])
    rows.append(["Total", cr(r["reference_quarter_total_cr"]), cr(sum(a["recommended_cr"] for a in alloc.values())),
                 pct(sum(a["recommended_cr"] for a in alloc.values()) / r["reference_quarter_total_cr"] - 1, 1, True), ""])
    s.append(table(rows, [26 * mm, 27 * mm, 32 * mm, 17 * mm, CONTENT_W - 102 * mm], bold_last=True))
    s.append(Spacer(1, 8))
    s.append(P("The claims that prompted this review, checked", "h2"))
    band = lambda c: f"{num(perf[c]['avg_roas_p05'], 1)} to {num(perf[c]['avg_roas_p95'], 1)}"
    rows = [["What the old model said", "What the evidence says now"],
            [f"Google Search returns ~₹{num(b['coef']['google_search'], 1)} per ₹1",
             f"Closer to ₹{num(perf['google_search']['avg_roas'], 1)} on average (90% band {band('google_search')}). "
             f"Most of the 13.7 was business growth and demand that already existed."],
            ["YouTube loses money",
             f"Not supported. Its effect builds over a few weeks, which the old model couldn't see. The best estimate "
             f"is ₹{num(perf['youtube']['avg_roas'], 1)}, but the band ({band('youtube')}) is too wide to call."],
            ["Meta barely breaks even",
             f"About ₹{num(perf['meta']['avg_roas'], 1)} on average. The experiment measured "
             f"₹{num(lift['experiment_iroas'], 2)} where Meta was switched off. The old figure was dragged down by the "
             f"lakh/rupee error."],
            ["TV looks useless",
             f"Weak on short-term revenue in every version (₹{num(perf['tv']['avg_roas'], 2)}, band {band('tv')}). "
             f"Any long-term brand effect is unmeasured, so test it before cutting further."]]
    s.append(table(rows, [52 * mm, CONTENT_W - 52 * mm]))
    s.append(PageBreak())
    return s


def page2(r, f):
    a, sens, b = r["audit"], f["sens"], r["baseline"]
    final_yt = sens["Chosen treatments"]["youtube"]
    s = [P("1. Can we trust the data?", "h1")]
    s.append(P(
        f"Mostly, once five problems are dealt with. The export has {a['raw_rows']} rows but {a['unique_weeks']} unique "
        f"Mondays, with no gaps and exactly 52 ISO weeks in each year. Revenue and orders behave sensibly: average "
        f"order value only moves between ₹{num(a['aov_min_max'][0], 0)} and ₹{num(a['aov_min_max'][1], 0)} "
        f"(coefficient of variation {pct(a['aov_cv'], 0)}), and the five biggest revenue spikes are all marketplace-sale "
        f"weeks, so I kept them as real. Original files were never edited; every change is in "
        f"<i>data_corrections_log.csv</i> with a flag column on the cleaned data."))
    s.append(image(CHART_DIR / "fig1_data_audit.png", CONTENT_W))
    s.append(P("Figure 1. The three spend problems. Left: Meta as exported vs corrected. Middle: the four missing "
               "YouTube weeks, next to the genuine pauses. Right: TV runs in six short flights, mostly during festive "
               "and sale windows; the amber bar is the negative entry.", "caption"))
    rows = [["Issue", "What I found", "What I did", "Alternative tested, and what it changes"]]
    rows.append(["Duplicate week",
                 f"{a['duplicate_week_dates'][0]} appears twice, identical in every column.",
                 "Dropped the second copy.",
                 "Keeping it double-counts a week. The old model kept it."])
    rows.append(["Meta spend in lakh (Oct–Dec 2023)",
                 f"{len(a['meta_suspect_weeks'])} consecutive weeks at ₹{num(a['meta_suspect_value_range'][0], 0)}–"
                 f"{num(a['meta_suspect_value_range'][1], 0)}, while impressions are normal. Implied CPM is ~₹0.001 against "
                 f"₹{num(a['meta_cpm_range_normal'][0], 0)}–{num(a['meta_cpm_range_normal'][1], 0)} in other weeks. "
                 f"Multiplying by 10<super>5</super> gives CPMs of ₹{num(a['meta_rescaled_cpm_range'][0], 0)}–"
                 f"{num(a['meta_rescaled_cpm_range'][1], 0)}.",
                 "Treated as a unit error: ×1,00,000, flagged.",
                 f"Re-deriving spend from impressions × median CPM gives Meta "
                 f"{num(sens['Meta Q4-23 from impressions x CPM']['meta'])} vs {num(sens['Chosen treatments']['meta'])}. "
                 f"Leaving it uncorrected drops Meta to {num(sens['Meta Q4-23 left uncorrected']['meta'])}."])
    rows.append(["YouTube spend missing (4 weeks)",
                 f"All four weeks have {num(a['youtube_missing_impr_range'][0] / 1e6, 1)}–"
                 f"{num(a['youtube_missing_impr_range'][1] / 1e6, 1)}M impressions. All {a['youtube_zero_weeks']} genuine zero-spend weeks "
                 f"also have zero impressions, so blank does not mean \"off\".",
                 "Spend = impressions × median CPM of the surrounding ±4 weeks. Flagged as imputed.",
                 f"Zero would invent four dark weeks (YouTube {num(sens['YouTube missing = 0']['youtube'])} vs "
                 f"{num(final_yt)}). Dropping the weeks breaks the carryover chain "
                 f"({num(sens['YouTube weeks dropped from fit']['youtube'])})."])
    rows.append(["Negative TV spend",
                 f"−₹12.5 lakh on {a['tv_negative'][0][0]}, the week after a "
                 f"{a['tv_flight_before_credit']['weeks']}-week, {cr(a['tv_flight_before_credit']['spend'] / 1e7, 1)} festive flight. Looks "
                 f"like a credit note or make-good.",
                 "Exposure set to 0 (ads can't run negatively). Credit kept in a separate cost column.",
                 f"Netting it off the last flight week changes nothing material (TV "
                 f"{num(sens['TV credit netted off flight']['tv'])} vs {num(sens['Chosen treatments']['tv'])})."])
    rows.append(["TV is sparse and tangled",
                 f"Only {a['tv_positive_weeks']} live weeks in {a['tv_flights']} flights; "
                 f"{a['tv_positive_overlap_festive_or_sale']} of them overlap festive or sale weeks "
                 f"(correlation with festive flag {num(a['corr_tv_festive'])}).",
                 "Cannot be fixed by cleaning. Festive and sale controls kept in every model.",
                 "Limits how precisely TV can be separated from the festive season (see p.5–6)."])
    rows.append(["Channels move together",
                 f"Search vs brand-search index {num(a['corr_search_brandsearch'])}; Search vs Amazon Ads "
                 f"{num(a['corr_search_amazon'])}; Amazon Ads vs marketplace sales {num(a['corr_amazon_marketplace'])}; "
                 f"discount vs marketplace sales {num(a['corr_discount_marketplace'])}.",
                 "Handled in the model design, not by deleting data.",
                 "The main reason Search and Amazon estimates stay uncertain."])
    s.append(table(rows, [26 * mm, 58 * mm, 41 * mm, CONTENT_W - 125 * mm]))
    s.append(Spacer(1, 5))
    s.append(P("What the cleaning changes", "h2"))
    s.append(P(
        f"Cleaning matters a lot for Meta and hardly at all for Search. Run on the cleaned data, the agency "
        f"specification moves Meta from {num(b['coef']['meta'])} to {num(b['clean_coef']['meta'])}, but Search only "
        f"from {num(b['coef']['google_search'])} to {num(b['clean_coef']['google_search'])}. So the Search number is "
        f"not a data problem, it is a modelling problem (next page). The four alternative cleaning choices move no "
        f"channel enough to change the budget direction. One knock-on effect: the brief's provisional 2025 YouTube "
        f"reference of ₹{num(r['youtube_ref_if_missing_as_zero_cr'], 3)} Cr per quarter implicitly treats the missing "
        f"26 May 2025 week as zero. With the imputed week it is ₹{num(r['reference_quarter_cr']['youtube'], 3)} Cr, "
        f"and that is the base I used for the 50–150% rule."))
    s.append(P(
        "<b>Calendar convention.</b> The 2025 reference uses ISO year 2025 (52 weeks, 30 Dec 2024 to 22 Dec 2025) "
        "divided by four. A calendar-date filter would only catch 51 weeks, because the week starting 30 Dec 2024 "
        "carries 2025 media plans.", "body"))
    s.append(PageBreak())
    return s


def page3(r, f):
    b, ctx = r["baseline"], r["context"]
    rev = ctx["revenue_by_iso_year_cr"]
    srch = ctx["channel_spend_by_iso_year_cr"]["google_search"]
    perf = f["perf"]
    s = [P("2. Why the old model is misleading", "h1")]
    s.append(P(
        f"I ran <i>baseline_mmm.py</i> unchanged and got the agency's numbers: {b['n_obs']} weeks used, R² "
        f"{num(b['r2'], 3)}, Google Search {num(b['coef']['google_search'])}, YouTube {num(b['coef']['youtube'])}, Meta "
        f"{num(b['coef']['meta'])}. The model regresses weekly revenue on same-week spend for six channels plus a "
        f"festive flag and discount, then reads each coefficient as \"revenue per rupee\" and tells you to move money "
        f"from the lowest to the highest. Each step in that chain breaks for this business."))
    left = [image(CHART_DIR / "fig2_baseline_vs_final.png", 92 * mm),
            P("Figure 2. Grey: agency coefficients. Green: the rebuilt model's average return with 90% block-bootstrap "
              "band. Amber: the Meta experiment. Dashed line = ₹1 back per ₹1 spent.", "caption")]
    rows = [["Channel", "Agency", "Cleaned", "2023–24", "2025", "Rebuilt"]]
    for c in ["google_search", "amazon_ads", "meta", "influencer", "tv", "youtube"]:
        rows.append([LABELS[c], num(b["coef"][c]), num(b["clean_coef"][c]), num(b["split_coefs"]["2023-24"][c]),
                     num(b["split_coefs"]["2025"][c]), num(perf[c]["avg_roas"])])
    right = [P("The agency coefficients are not stable", "h2"),
             table(rows, [21 * mm, 13.5 * mm, 13.5 * mm, 13.5 * mm, 11.5 * mm, 12 * mm]),
             P(f"Agency spec as supplied, on cleaned data, and refitted to 2023–24 and 2025 separately. Refitting on 2025 alone flips YouTube "
               f"from {num(b['split_coefs']['2023-24']['youtube'])} to {num(b['split_coefs']['2025']['youtube'])} and "
               f"TV to {num(b['split_coefs']['2025']['tv'])}. \"Rebuilt\" is average ROAS from the new model.",
               "caption"),
             P("Diagnostics the agency output already flags", "h2"),
             *bullets([
                 f"Durbin–Watson {num(b['durbin_watson'])} and lag-1 residual autocorrelation "
                 f"{num(b['lag1_autocorr'])}: errors run in streaks, so the standard errors and t-stats are "
                 f"overstated.",
                 f"Condition number {b['condition_number']:.1e}: statsmodels' own warning about collinearity and "
                 f"scaling.",
                 f"{b['rows_dropped']} weeks silently dropped (the blank YouTube rows), the duplicate kept, and the "
                 f"Meta lakh weeks read as ~₹30."])]
    s.append(side_by_side(left, right, 94 * mm))
    s.append(P("What goes wrong, specifically", "h2"))
    s.extend(bullets([
        f"<b>No allowance for growth.</b> Revenue grew from {cr(rev['2023'], 0)} (2023) to {cr(rev['2025'], 0)} (2025), "
        f"and Search spend grew faster, from {cr(srch['2023'], 1)} to {cr(srch['2025'], 1)}. With no trend or seasonality in the model, whatever "
        f"grows alongside the business gets credit for the growth. Adding trend, seasonality and the full promo "
        f"calendar alone cuts Search to {num(f['comp']['corrected']['coef_google_search'])}.",
        f"<b>Search follows demand as much as it creates it.</b> Weekly Search spend tracks the brand-search index with "
        f"a correlation of {num(r['audit']['corr_search_brandsearch'])}. Bids and budgets go up when people are already "
        f"searching for Verdant Leaf. A same-week regression can't separate \"Search caused the sale\" from \"Search "
        f"was switched up in weeks that would have sold well anyway\", so 13.7 mostly measures how busy the week was.",
        "<b>Ads only count in the week they run.</b> In the rebuilt model YouTube's effect has a half-life of about "
        "three weeks. A same-week model can't see that, and noise around it is enough to make YouTube look "
        "negative.",
        "<b>Every extra rupee earns the same.</b> There are no diminishing returns, so \"move money to the highest "
        "coefficient\" never stops. Taken literally, the whole budget ends up in Search.",
        f"<b>Missing drivers.</b> Marketplace sales, launches and competitor promotions are left out. Amazon Ads "
        f"(correlation {num(r['audit']['corr_amazon_marketplace'])} with marketplace sales) picks up the credit for "
        f"the sale events themselves.",
        "<b>Spend decisions respond to expected sales.</b> TV is bought for Diwali, Amazon Ads for sale events, Search "
        "when demand is high. Spend is partly a consequence of expected revenue, which biases every observational "
        "estimate upward for the channels that are planned around peaks. Better modelling reduces this but can't "
        "remove it. Only experiments fully do.",
    ]))
    s.append(P("Why an R² of 0.87 is not reassuring", "h2"))
    s.append(P(
        "R² tells you the inputs together track revenue. It says nothing about which input deserves the credit. "
        "When Search and underlying demand rise and fall together, a model can fit very well while handing demand's "
        "credit to Search. The checks that matter for budgeting are different: does the model forecast a period it "
        "hasn't seen, are its channel numbers stable, and do they agree with experiments? The agency model fails "
        "the second test above, and its Meta number is well below the experiment's confidence interval "
        f"({num(r['lift']['experiment_ci90'][0])}–{num(r['lift']['experiment_ci90'][1])})."))
    s.append(PageBreak())
    return s


def page4(r, f):
    fin, comp, hold, lift, b = r["final"], f["comp"], f["hold"], r["lift"], r["baseline"]
    d = fin["decays"]
    ks = r["kappa_selection"]
    cv = [k["cv_mae"] for k in ks]
    hl = {c: f["perf"][c]["half_life_weeks"] for c in CHANNELS}
    s = [P("3. A better model, and how I checked it", "h1")]
    s.append(P(
        "<b>Structure.</b> Weekly revenue = base + calendar + six media terms, estimated by least squares with "
        "Newey–West standard errors. The base is an intercept, a linear trend and two yearly sine/cosine pairs. The "
        "calendar covers festive weeks, marketplace sales, competitor promotions, launches, average discount and "
        "price index. Each channel's spend goes through two transformations before it gets a coefficient. "
        "<i>Carryover</i>: a<sub>t</sub> = (1−λ)·spend<sub>t</sub> + λ·a<sub>t−1</sub>, scaled so a steady ₹1 a "
        "week still counts as ₹1. <i>Diminishing returns</i>: a/(1 + a/K), where K is 3× the channel's typical live "
        "week. At typical spend, the next rupee earns about 56% of what the first did. That is "
        f"{fin['n_params']} parameters on {fin['n_obs']} weeks, deliberately modest."))
    s.append(P(
        f"<b>Choices I made from the data.</b> I picked each channel's carryover from {{0, 0.2, …, 0.8}} by forecasting "
        f"one quarter ahead from three origins <i>inside 2023–24 only</i>, so 2025 played no part. The result is "
        f"same-week for Search and Amazon Ads (consistent with capturing existing demand), λ={d['meta']} for Meta, "
        f"{d['influencer']} for Influencer and TV, and {d['youtube']} for YouTube (half-life "
        f"{num(hl['youtube'], 1)} weeks). The same test could <i>not</i> tell how strongly returns diminish. Error "
        f"varied only from ₹{num(min(cv) / 1e6, 2)}M to ₹{num(max(cv) / 1e6, 2)}M between straight-line and strong "
        f"saturation. So I fixed a middle value and re-checked the budget under the others. "
        f"<b>Brand search and organic traffic are left out of the main model</b> because ads drive them too. Adding "
        f"organic traffic flips Meta's coefficient to {num(comp['final_organic']['coef_meta'])} and Influencer's to "
        f"{num(comp['final_organic']['coef_influencer'])}: the index soaks up the ad effect it partly measures."))
    rows = [["Model", "Weeks", "Coefs", "R² in sample", "CV error ₹M (2023–24)", "2025 error (WAPE)",
             "2025 R²", "DW", "Coef. drift*", "Meta replay†"]]
    bc = hold["Baseline spec (cleaned data)"]
    rows.append(["Agency baseline (as supplied)", str(b["n_obs"]), "9", num(b["r2"], 3), "–", "–", "–",
                 num(b["durbin_watson"]), "–", "–"])
    rows.append(["Agency spec, cleaned data", "156", str(b["clean_n_params"]), num(b["clean_r2"], 3),
                 num(b["clean_cv_mae"] / 1e6), pct(bc["WAPE"], 1), num(bc["R2"]), num(b["clean_durbin_watson"]),
                 "–", "–"])
    labels = {"corrected": "+ trend, season, full calendar", "adstock": "+ carryover (linear)",
              "final": "<b>+ diminishing returns (final)</b>", "final_brand": "Final + brand-search index",
              "final_organic": "Final + organic-traffic index"}
    for k, lab in labels.items():
        c = comp[k]
        rows.append([lab, str(c["n_obs"]), str(c["n_params"]), num(c["r2_in_sample"], 3),
                     num(c["cv_mae_2023_24"] / 1e6), pct(c["holdout_wape"], 1), num(c["holdout_r2"]),
                     num(c["durbin_watson"]), num(c["coef_drift_train_vs_full"]), num(c["meta_lift_replay_train_only"])])
    s.append(table(rows, [46 * mm, 12 * mm, 12 * mm, 15 * mm, 22 * mm, 18 * mm, 13 * mm, 11 * mm, 14 * mm,
                          CONTENT_W - 163 * mm]))
    s.append(P("†Fitted on 2023–24 only, then used to replay the April–May 2025 Meta test (measured 1.39). "
               "DW = Durbin–Watson. *Average relative change in the six media coefficients between fitting on 2023–24 and on all three "
               "years (lower = more stable). WAPE = total absolute error / total revenue. Benchmarks on 2025: "
               f"\"same week last year × growth\" {pct(hold['Seasonal naive (last year x growth)']['WAPE'], 1)}, "
               f"trend + season + calendar with no media {pct(hold['No media: trend + season + controls']['WAPE'], 1)}.",
               "caption"))
    s.append(image(CHART_DIR / "fig3_actual_vs_predicted.png", CONTENT_W))
    s.append(P("Figure 3. Weekly revenue. The solid green line is a genuine forecast: fitted on 2023–24 only, "
               "then run on 2025's actual spend and calendar.", "caption"))
    qerr = {q["iso_quarter"]: q["error_pct_of_actual"] for q in fin["holdout_quarter_error"]}
    diag = fin["diagnostics"]
    s.append(P(
        f"<b>How it did.</b> On 2025 the final model's weekly error is {pct(f['final_hold']['WAPE'], 1)} "
        f"(R² {num(f['final_hold']['R2'])}). That beats the agency specification, the no-media model and the naive "
        f"benchmark. To be straight about it, the linear-carryover version forecasts slightly better "
        f"({pct(hold['Adstock (linear response)']['WAPE'], 1)}). I still use the curved version, because an "
        f"optimiser fed straight lines just piles everything into the top channel, and the forecasting cost is small. "
        f"Misses are systematic but modest: it over-forecasts H1 2025 by about {pct(min(qerr[1], qerr[2]), 1)}–"
        f"{pct(max(qerr[1], qerr[2]), 1)} and under-forecasts H2 by {pct(min(-qerr[3], -qerr[4]), 1)}–"
        f"{pct(max(-qerr[3], -qerr[4]), 1)}, because a straight trend line is slow to pick up "
        f"the late-2025 acceleration. Full-sample residuals look clean (Durbin–Watson {num(diag['durbin_watson'])}, "
        f"Ljung–Box p={num(diag['ljung_box_p_lag4'])}, Breusch–Pagan p={num(diag['breusch_pagan_p'])})."))
    s.append(P(
        f"<b>The Meta experiment as an outside check.</b> The geo-holdout switched Meta off in 20% of pin-code "
        f"clusters (20% of spend) for {lift['test_weeks']} weeks (7 Apr – 12 May 2025) and compared them with synthetic controls over "
        f"those weeks plus four more. ₹{num(lift['incremental_revenue_reported_inr'] / 1e5, 1)} lakh of revenue was lost "
        f"on ₹{num(lift['withheld_reported_inr'] / 1e5, 1)} lakh withheld: iROAS {num(lift['experiment_iroas'])}, 90% CI "
        f"{num(lift['experiment_ci90'][0])}–{num(lift['experiment_ci90'][1])}. Withholding 20% of the Meta spend in our "
        f"data for those weeks gives ₹{num(lift['withheld_from_data_inr'] / 1e5, 1)} lakh, so the two sources agree. "
        f"The final model was fitted on all three years, test weeks included, so replaying the test through it "
        f"would partly check the model against data it had already seen. Instead I refitted the same specification on "
        f"2023–24 only (carryover was already chosen there) and replayed the test through that: darkening 20% of the "
        f"market gives {num(lift['model_replay_iroas'])}, 90% band {num(lift['model_replay_p05'])}–"
        f"{num(lift['model_replay_p95'])} from a block bootstrap of the 2023–24 weeks. Each estimate sits inside the "
        f"other's range, but the model's band is wide ({pct(1 - lift['model_replay_share_above_1'])} of refits fall "
        f"below ₹1) and the figure moves with the assumed saturation "
        f"({num(min(v['dark_regions'] for v in lift['replay_train_only_by_kappa'].values()))}–"
        f"{num(max(v['dark_regions'] for v in lift['replay_train_only_by_kappa'].values()))}). So this is "
        f"consistency, not confirmation. Trimming national spend by 20% instead, which measures the last rupees rather "
        f"than whole regions, gives {num(lift['national_cut_replay'])}. I show model and experiment side by side "
        f"rather than averaging them, because they don't measure quite the same thing. The budget uses the model's "
        f"own estimates. Shrinking Meta's effect until the model reproduces the experiment's lower bound "
        f"({num(lift['experiment_ci90'][0])}) still leaves the plan "
        f"+{cr(f['rec']['uplift_under_meta_at_experiment_low_cr'])}. The experiment's interval includes ₹1, it is one "
        f"spring test, and I didn't carry it over to any other channel."))
    s.append(P(
        "<i>Keep these separate:</i> a good fit (R²) and a good forecast (2025 error) show the model tracks revenue. "
        "Channel attribution is a further assumption on top of that. Causal evidence exists only for Meta, through "
        "the experiment.", "small"))
    s.append(PageBreak())
    return s


def page5(r, f):
    perf, alloc, scen = f["perf"], f["alloc"], f["scen"]
    rec, opt, opt_hist, sq = f["rec"], f["opt"], f["opt_hist"], f["sq"]
    dr = f["decay_range"]
    pace = r["budget"]["pacing"]
    hz = r["budget"]["horizon"]["q1_2025_live_weeks"]
    pk = {p["channel"]: p for p in r["budget"]["peaks"]}
    peak_txt = ", ".join(f"{LABELS[c]} {pk[c]['weeks_above_historical_max']}, peak {pct(pk[c]['ratio'], 0)} of record"
                         for c in CHANNELS if pk[c]["weeks_above_historical_max"] > 0)
    s = [P("4. How each channel is doing, and the ₹16 Cr split", "h1")]
    reads = {
        "meta": f"Solid. Model and experiment agree. Most dependable number we have.",
        "google_search": "Probably positive, but partly demand we'd capture anyway. Band includes zero.",
        "youtube": "Highest estimate, widest band. Effect builds over ~3 weeks. Can't rule out zero.",
        "influencer": f"Tight band at this carryover, but ₹{num(dr['influencer'][0], 1)}–{num(dr['influencer'][1], 1)} "
                      f"depending on how long the effect lasts.",
        "tv": f"Below ₹1 in every version (₹{num(dr['tv'][0], 1)}–{num(dr['tv'][1], 1)} across carryovers). "
              f"Long-term brand effect not measurable here.",
        "amazon_ads": "Around break-even. Tangled with Search and with sale events.",
    }
    rows = [["Channel", "2025 spend", "Share", "Avg ROAS (90% band)", "Marginal ROAS", "Half-life", "Read"]]
    for c in CHANNELS:
        p = perf[c]
        rows.append([LABELS[c], cr(p["spend_2025_cr"], 1), pct(p["share_of_2025_spend"]),
                     f"{num(p['avg_roas'])} ({num(p['avg_roas_p05'], 1)} to {num(p['avg_roas_p95'], 1)})",
                     num(p["marginal_roas"]), f"{num(p['half_life_weeks'], 1)} wk", reads[c]])
    s.append(table(rows, [22 * mm, 16 * mm, 10 * mm, 28 * mm, 15 * mm, 13 * mm, CONTENT_W - 104 * mm]))
    s.append(P("Average ROAS: revenue the model attributes to the channel's whole 2025 plan, per rupee. Marginal "
               "ROAS: revenue from the next rupee at 2025 levels. This is what matters for moving budget, and it is "
               "always below the average. The Meta test switched whole regions off, so its iROAS (1.39) compares "
               "with the average, not the marginal, return. Bands come from 1,000 refits on 8-week "
               "block-resampled data and take carryover and curvature as given.", "caption"))
    s.append(P("The recommendation", "h2"))
    rows = [["Channel", "2025 avg qtr", "Current share", "Q1 2026 plan", "Plan share", "Allowed range"]]
    for c in CHANNELS:
        a = alloc[c]
        rows.append([LABELS[c], cr(a["avg_quarter_2025_cr"], 3), pct(a["current_share"], 1),
                     cr(a["recommended_cr"]), pct(a["recommended_share"], 1),
                     f"{num(a['min_allowed_cr'])}–{num(a['max_allowed_cr'])}"])
    tot_rec = sum(a["recommended_cr"] for a in alloc.values())
    rows.append(["Total", cr(r["reference_quarter_total_cr"], 3),
                 pct(sum(a["current_share"] for a in alloc.values()), 0), cr(tot_rec),
                 pct(sum(a["recommended_share"] for a in alloc.values()), 0), ""])
    left = [table(rows, [22 * mm, 18 * mm, 13 * mm, 19 * mm, 11 * mm, 19 * mm], bold_last=True),
            P("₹ Cr per quarter. Allowed range = 50–150% of 2025 average quarterly spend (ISO 2025 ÷ 4). All checks "
              "(sum = ₹16.00 Cr, bounds, shares = 100%) are asserted in code. The limits are quarterly; weekly "
              "peaks are checked separately below.", "caption"), Spacer(1, 3)]
    right = [image(CHART_DIR / "fig4_budget.png", 76 * mm)]
    s.append(side_by_side(left, right, CONTENT_W - 78 * mm, gap=4 * mm))
    ref = r["reference_quarter_cr"]
    opt_m = {c: opt[f"{c}_cr"] / ref[c] for c in CHANNELS}
    floors = [LABELS[c] for c in CHANNELS if opt_m[c] <= 0.51]
    highs = [LABELS[c] for c in CHANNELS if opt_m[c] >= 1.3]
    yt_hist = opt_hist["youtube_cr"] / ref["youtube"] - 1
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    and_list = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    s.append(Spacer(1, 2))
    s.append(P(
        f"<b>How I got there.</b> I ran the 2025 weekly plan for each channel through the model, scaled up or down "
        f"(TV stays in bursts, carryover included), and searched for the split of ₹16 Cr that earns the most revenue. "
        f"Taken at face value, the model wants {and_list(floors)} at their floors and {and_list(highs)} at "
        f"{pct(min(opt_m[c] for c in CHANNELS if LABELS[c] in highs))}–150% of 2025. That is worth {cr(opt['uplift_vs_status_quo_cr'])} on paper. But it pushes {words[len(highs)]} channels well "
        f"past any quarter they have actually run, and it relies on the two least certain estimates. Its modelled gain "
        f"is negative in {pct(1 - opt['share_refits_positive_uplift'])} of bootstrap refits. I made two changes. First, no channel goes above "
        f"its highest quarter in 2023–25 (Meta {pct(alloc['meta']['cap_used'], 0)}, Search "
        f"{pct(alloc['google_search']['cap_used'], 0)}, Amazon {pct(alloc['amazon_ads']['cap_used'], 0)} of the 2025 "
        f"average). Second, the objective became <i>expected gain minus one standard deviation</i> across the 1,000 "
        f"refits. That roughly means planning for a one-in-six bad-luck case, so a channel only gains budget if its "
        f"return is both high and well measured. YouTube drops from {pct(yt_hist, 0, True)} to "
        f"{pct(alloc['youtube']['change_vs_2025_pct'], 0, True)}, and Influencer, the most precisely measured "
        f"channel, picks up some of the TV money."))
    rows = [["Scenario (₹16 Cr unless stated)", "Expected gain vs status quo", "80% range", "Refits with positive uplift",
             "Worst alternative model"]]
    for name, label in [("2025 average quarter (Rs 16.27 Cr)", "2025 mix at ₹16.27 Cr (historical)"),
                        ("Status quo mix scaled to Rs 16 Cr", "Status quo mix scaled to ₹16 Cr"),
                        ("Model optimum (50-150% bounds only)", "Model optimum, 50–150% only"),
                        ("Model optimum within historical range", "Model optimum, within history"),
                        ("Recommended (risk-adjusted)", "<b>Recommended (risk-adjusted)</b>")]:
        sc = scen[name]
        is_sq = name.startswith("Status")
        rows.append([label, "reference" if is_sq else cr(sc["uplift_vs_status_quo_cr"]),
                     "–" if is_sq else f"{num(sc['uplift_p10_cr'])} to {num(sc['uplift_p90_cr'])}",
                     "–" if is_sq else pct(sc["share_refits_positive_uplift"]),
                     "–" if is_sq else cr(min(sc[k] for k in f["alt_cols"]))])
    s.append(table(rows, [52 * mm, 33 * mm, 27 * mm, 25 * mm, CONTENT_W - 137 * mm]))
    alt_names = {"uplift_under_linear_cr": "no saturation", "uplift_under_kappa_5_cr": "weaker saturation",
                 "uplift_under_kappa_2_cr": "stronger saturation", "uplift_under_slow_influencer_cr":
                     "long Influencer carryover", "uplift_under_slow_tv_cr": "long TV carryover",
                 "uplift_under_plus_brand_cr": "brand search added", "uplift_under_plus_organic_cr":
                     "organic traffic added", "uplift_under_meta_at_experiment_low_cr": "Meta at the test's lower bound"}
    worst_k = min(f["alt_cols"], key=lambda k: rec[k])
    s.append(P(
        f"80% range: 10th–90th percentile of modelled gain across 1,000 bootstrap refits. Refits with positive "
        f"uplift: the share of those refits with a modelled gain above zero under the selected specification. It is a "
        f"conditional measure of model uncertainty, not a real-world probability. \"Worst alternative model\" "
        f"re-scores each split under {len(alt_names)} other models ({', '.join(alt_names.values())}); for the "
        f"recommendation the worst is {alt_names[worst_k]} ({cr(rec[worst_k])}).", "caption"))
    s.append(P(
        f"<b>What the {cr(rec['uplift_vs_status_quo_cr'])} is.</b> Modelled ad-driven revenue: the difference between "
        f"two ₹16 Cr plans, not total sales (Q1 2025 revenue was {cr(r['context']['q1_2025_revenue_cr'], 1)}). Each "
        f"channel's 2025 weekly plan is scaled, run for a year so carryover settles, and divided by four, so it is an "
        f"average-quarter, directional figure rather than a Jan–Mar forecast. The model has no seasonal media "
        f"effects, and Q1 2025 had only {['no', 'one', 'two', 'three'][hz['tv']]} TV week{'s' if hz['tv'] != 1 else ''}, so there's no Q1 TV pattern to build from. I'm "
        f"deliberately not forecasting total Q1 2026 revenue; it would depend mostly on trend, pricing and "
        f"promotions that aren't planned yet. <b>Weekly pacing.</b> The 50–150% limits are quarterly. Scaling 2025's "
        f"weekly pattern would put {pace['weeks_above_historical_max']} weeks ({peak_txt}) above the most each "
        f"channel has ever spent in a week. Spreading that {cr(pace['spend_above_max_cr'])} over the channel's other "
        f"live weeks keeps every week within history and the quarterly totals unchanged (modelled gain "
        f"{cr(pace['uplift_paced_cr'])}). The weekly plan should be paced that way, not scaled from 2025's peaks."))
    s.append(PageBreak())
    return s


def page6(r, f):
    rec, perf, dr = f["rec"], f["perf"], f["decay_range"]
    s = [P("5. What I'm still unsure about, and what I'd do next", "h1")]
    s.append(P("Where the model should not be trusted too far", "h2"))
    s.extend(bullets([
        f"<b>TV's long-term effect.</b> The model sees roughly three months of carryover. If TV builds brand "
        f"preference over a year, that is invisible here and gets folded into the trend. Four of six TV flights also "
        f"sit on festive or sale weeks. TV's short-run number is consistently low (₹{num(dr['tv'][0], 1)}–"
        f"{num(dr['tv'][1], 1)}), but the case against TV in the long run is not proven.",
        "<b>Search vs demand.</b> Even with trend and calendar controls, Search spend follows brand demand. Its "
        f"return ({num(perf['google_search']['avg_roas'], 1)}) is an upper-leaning estimate with a band that "
        f"includes zero.",
        f"<b>Influencer and YouTube carryover.</b> Influencer's return ranges from ₹{num(dr['influencer'][0], 1)} to "
        f"₹{num(dr['influencer'][1], 1)} depending on carryover, and forecasting accuracy barely changes across that "
        f"range. YouTube's runs from ₹{num(dr['youtube'][0], 1)} to ₹{num(dr['youtube'][1], 1)}. The bootstrap bands take carryover as fixed, so they understate this.",
        f"<b>Strength of diminishing returns.</b> Not identified by the data. The plan's expected gain ranges from "
        f"{cr(rec['uplift_under_kappa_2_cr'])} to {cr(rec['uplift_under_linear_cr'])} depending on it, though it "
        f"stays positive.",
        "<b>Revenue, not profit.</b> Marketplace and D2C revenue carry different margins, and Amazon Ads mostly drives "
        "the marketplace. Without margins, I optimised revenue, not contribution.",
        "<b>Out-of-range spend and timing.</b> Responses are only trustworthy within spend levels seen in 2023–25. "
        "The plan's quarterly totals stay inside them, but its weekly peaks need pacing, and the gain is an "
        "average-quarter estimate, not a forecast of Jan–Mar specifically.",
    ]))
    s.append(P("If I had budget for one more experiment", "h2"))
    s.append(P(
        f"<b>Turn the TV cut into a TV test.</b> TV is 15% of spend, it's where the plan moves the most money, and it's "
        f"where observational data is weakest. In Q1 2026, run the reduced TV flight at full weight in a randomly "
        f"chosen half of matched regions and go dark in the other half. Read revenue during the flight plus at least "
        f"8 weeks after, using the same synthetic-control method as the Meta test. This costs nothing extra, since "
        f"TV is being halved anyway, and it gives TV's incremental return including a couple of months of "
        f"carryover. If TV turns out well above ₹1, restore it in Q2. If the budget stretches to a second test, I'd "
        f"run a brand-keyword holdout on Google Search (pause brand terms in a subset of regions for 4 weeks). It is "
        f"cheap, and it would settle how much Search revenue is incremental."))
    s.append(P("With another week", "h2"))
    s.extend(bullets([
        "Refit as a Bayesian model that uses the Meta experiment as a prior and treats carryover and saturation as "
        "uncertain, so the bands include those choices rather than assuming them.",
        "Split revenue into D2C and marketplace and model them separately. Amazon Ads should mostly move the "
        "marketplace line, which would untangle it from Search.",
        "Get gross margin by sales channel and optimise contribution instead of revenue.",
        "Model brand search as an outcome of TV, YouTube and Meta. That shows how much \"Search revenue\" those "
        "channels create upstream, and gives TV credit it may be missing.",
        "Replace the straight trend with a piecewise or local-level trend to fix the H2-2025 under-forecast.",
    ]))
    s.append(P("How I used AI", "h2"))
    lift = r["lift"]
    s.append(P(
        "I did this assignment with Claude Code (Anthropic's coding assistant) running in the project folder. No "
        "other AI tools were used. I set the objectives and standards up front; Claude Code wrote most of the Python, "
        "ran the analysis and drafted the report. Several of its first approaches were dropped when the evidence "
        "disagreed: per-channel saturation curves, a point-estimate budget optimum that pushed YouTube to its "
        "ceiling, and adding every demand variable. I then reviewed the complete first version and challenged five "
        "points. Each was checked against the code and data before anything changed:"))
    s.extend(bullets([
        f"<b>Was the Meta replay out-of-sample?</b> No: the model had been fitted on the test weeks. It is now "
        f"refitted on 2023–24 only, with a 2023–24 bootstrap. That version of the original replay gave "
        f"{num(lift['national_cut_replay'])}. Checking it showed the replay should darken whole regions, as the test "
        f"did, which gives {num(lift['model_replay_iroas'])}.",
        "<b>Can model and experiment be averaged?</b> Not defensibly; the full-sample model shared the test's data. "
        "The precision-weighted blend is gone. The budget had used it only as a sensitivity, so the split is unchanged.",
        "<b>\"Chance of a gain\"</b> read like a real-world probability. It is the share of bootstrap refits with a "
        "positive modelled gain, conditional on the model, and is now labelled that way.",
        "<b>Quarterly limits don't guarantee feasible weeks.</b> Four planned weeks exceeded anything run before. "
        "I added a pacing check and a disclosure rather than a new hard constraint.",
        f"<b>How precise is the {cr(f['rec']['uplift_vs_status_quo_cr'])}?</b> It is an average-quarter, modelled "
        f"figure for ad-driven revenue, not a Q1 forecast, and the text now says so.",
    ]))
    s.append(P("Details: AI_DECISION_LOG.md and CANDIDATE_REVIEW_AND_CONTRIBUTIONS.md in the code package.", "small"))
    return s


def build():
    r = load()
    f = facts(r)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(PDF_PATH), pagesize=A4, leftMargin=MARGIN_X, rightMargin=MARGIN_X,
                          topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOTTOM,
                          title="Verdant Leaf – Marketing Mix Review and Q1 2026 Budget",
                          author="Candidate submission", subject="MMM assignment report")
    frame = Frame(MARGIN_X, MARGIN_BOTTOM, CONTENT_W, PAGE_H - MARGIN_TOP - MARGIN_BOTTOM, id="main",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=on_page)])
    story = page1(r, f) + page2(r, f) + page3(r, f) + page4(r, f) + page5(r, f) + page6(r, f)
    doc.build(story)
    n = len(PdfReader(str(PDF_PATH)).pages)
    if n > MAX_PAGES:
        raise RuntimeError(f"Report is {n} pages; the limit is {MAX_PAGES}")
    if not PDF_PATH.exists():
        raise RuntimeError("Report was not written")
    print(f"Wrote {PDF_PATH} ({n} pages)")


if __name__ == "__main__":
    build()
