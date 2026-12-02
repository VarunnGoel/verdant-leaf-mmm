"""Static charts for the PDF report (matplotlib, 300 dpi PNG)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from .config import CHANNELS, SPEND, LABELS, CHART_DIR, LAKH, CRORE

# Validated with the dataviz palette checker (green/amber pair passes CVD and
# contrast on white). Greys are reserved for context such as "actual" or "2025".
GREEN = "#2A7F55"
AMBER = "#C9822B"
GREY = "#9AA5A0"
GREY_LIGHT = "#DCE2DE"
INK = "#1E2A24"
INK_2 = "#5F6B65"
FESTIVE = "#F3EBDD"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.edgecolor": GREY,
    "axes.labelcolor": INK_2,
    "axes.titlesize": 8,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#EEF1EF",
    "grid.linewidth": 0.6,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def _date_axis(ax, half_years=False):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7] if half_years else [1]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y" if half_years else "%Y"))


def _shade_festive(ax, df):
    on = df["festive_flag"].values == 1
    dates = df["week_start"].values
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            ax.axvspan(dates[i], dates[j] + np.timedelta64(7, "D"), color=FESTIVE, lw=0, zorder=0)
            i = j + 1
        else:
            i += 1


def data_audit_chart(df, raw):
    raw = raw.drop_duplicates().sort_values("week_start").reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.85))

    ax = axes[0]
    ax.plot(df["week_start"], df["meta_spend"] / LAKH, color=GREEN, lw=1.2, label="Corrected")
    ax.plot(raw["week_start"], raw["meta_spend"] / LAKH, color=AMBER, lw=1.0, label="As exported")
    bad = df["flag_meta_unit_fix"] == 1
    ax.text(pd.Timestamp("2024-01-25"), 3, "13 weeks at ~₹30\n(lakh, not rupees)", fontsize=6.3, color=INK_2)
    ax.set_title("Meta spend (₹ lakh/week)")
    ax.set_ylim(-1, 76)
    ax.legend(loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)

    ax = axes[1]
    ax.plot(df["week_start"], df["youtube_spend"] / LAKH, color=GREY, lw=0.9)
    imp = df["flag_youtube_imputed"] == 1
    ax.scatter(df.loc[imp, "week_start"], df.loc[imp, "youtube_spend"] / LAKH, s=14, color=AMBER,
               zorder=3, edgecolor="white", linewidth=0.8, label="Missing → impressions × CPM")
    zero = df["youtube_spend"] == 0
    ax.scatter(df.loc[zero, "week_start"], np.zeros(zero.sum()), s=9, marker="|", color=INK_2,
               zorder=3, label="Real pause (0 impressions)")
    ax.set_title("YouTube spend (₹ lakh/week)")
    ax.set_ylim(-0.8, 22)
    ax.legend(loc="upper left", handlelength=1, borderaxespad=0.1)

    ax = axes[2]
    _shade_festive(ax, df)
    ax.bar(df["week_start"], df["tv_spend"] / CRORE, width=6, color=GREEN, lw=0)
    neg = raw["tv_spend"] < 0
    ax.bar(raw.loc[neg, "week_start"], raw.loc[neg, "tv_spend"] / CRORE, width=6, color=AMBER, lw=0)
    ax.annotate("−₹12.5 lakh credit", xy=(raw.loc[neg, "week_start"].iloc[0], -0.15),
                xytext=(pd.Timestamp("2024-12-20"), -0.55), fontsize=6.3, color=INK_2)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_title("TV spend (₹ Cr/week); shaded = festive")
    ax.set_ylim(-0.75, 1.55)
    for a in axes:
        _date_axis(a)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(CHART_DIR / "fig1_data_audit.png")
    plt.close(fig)


def baseline_vs_final_chart(perf, base, lift_info):
    order = ["google_search", "amazon_ads", "influencer", "meta", "tv", "youtube"]
    fig, ax = plt.subplots(figsize=(3.55, 2.35))
    y = np.arange(len(order))[::-1]
    for yi, c in zip(y, order):
        p = perf.set_index("channel").loc[c]
        ax.plot([p["avg_roas_p05"], p["avg_roas_p95"]], [yi - 0.13] * 2, color=GREEN, lw=2.2,
                solid_capstyle="round", alpha=0.45)
        ax.scatter(p["avg_roas"], yi - 0.13, s=26, color=GREEN, zorder=3, edgecolor="white", linewidth=1)
        b = base["coef"][c]
        ax.scatter(b, yi + 0.17, s=22, color=GREY, marker="s", zorder=3, edgecolor="white", linewidth=1)
        if c == "google_search":
            ax.annotate(f"{b:.1f}", (b, yi + 0.17), xytext=(-4, 4), textcoords="offset points",
                        fontsize=6.5, color=INK_2, ha="right")
    yi = y[order.index("meta")]
    lo, hi = lift_info["experiment_ci90"]
    ax.plot([lo, hi], [yi - 0.40] * 2, color=AMBER, lw=1.4)
    ax.scatter(lift_info["experiment_iroas"], yi - 0.40, marker="D", s=18, color=AMBER, zorder=3,
               edgecolor="white", linewidth=0.8)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.axvline(1, color=GREY, lw=0.6, ls=(0, (3, 2)))
    ax.set_yticks(y, [LABELS[c] for c in order])
    ax.set_xlim(-3.5, 15)
    ax.set_xlabel("₹ revenue per ₹1 of spend")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="s", ls="", color=GREY, markersize=4.5, label="Baseline OLS coefficient"),
               Line2D([], [], marker="o", ls="-", color=GREEN, markersize=4.5, lw=1.5,
                      label="New model avg ROAS, 90% band"),
               Line2D([], [], marker="D", ls="-", color=AMBER, markersize=3.8, lw=1.2,
                      label="Meta geo-holdout iROAS, 90% CI")]
    ax.legend(handles=handles, loc="center right", fontsize=6.3, handlelength=1.4, borderaxespad=0.2,
              bbox_to_anchor=(1.0, 0.56))
    fig.savefig(CHART_DIR / "fig2_baseline_vs_final.png")
    plt.close(fig)


def actual_vs_predicted_chart(df, res, holdout_preds, final_name, train, test):
    fig, ax = plt.subplots(figsize=(7.1, 2.05))
    _shade_festive(ax, df)
    ax.axvspan(df.loc[test, "week_start"].min(), df["week_start"].max() + pd.Timedelta(days=7),
               color="#F2F6F3", lw=0, zorder=0)
    ax.plot(df["week_start"], df["revenue_inr"] / CRORE, color=GREY, lw=1.3, label="Actual revenue")
    ax.plot(df.loc[train, "week_start"], res.fittedvalues[train] / CRORE, color=GREEN, lw=1.0,
            ls=(0, (3, 1.5)), label="Fitted, 2023-24 (in-sample)")
    ax.plot(df.loc[test, "week_start"], np.asarray(holdout_preds[final_name]) / CRORE, color=GREEN,
            lw=1.4, label="2025 forecast from a model trained only on 2023-24")
    ax.set_ylabel("₹ Cr per week")
    ax.text(df.loc[test, "week_start"].min() + pd.Timedelta(days=10), 3.05, "2025 holdout: not used for fitting",
            fontsize=6.5, color=INK_2)
    _date_axis(ax, half_years=True)
    ax.set_ylim(2.8, 9.0)
    ax.legend(loc="upper left", ncol=3, handlelength=1.6)
    fig.savefig(CHART_DIR / "fig3_actual_vs_predicted.png")
    plt.close(fig)


def budget_chart(budget):
    alloc = budget["allocation"].set_index("channel")
    order = alloc.sort_values("avg_quarter_2025_cr", ascending=True).index
    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    y = np.arange(len(order))
    h = 0.34
    for yi, c in zip(y, order):
        r = alloc.loc[c]
        ax.plot([r["min_allowed_cr"], r["max_allowed_cr"]], [yi] * 2, color=GREY_LIGHT, lw=7,
                solid_capstyle="butt", zorder=0)
        for edge in (r["min_allowed_cr"], r["max_allowed_cr"]):
            ax.plot([edge, edge], [yi - 0.42, yi + 0.42], color=INK_2, lw=0.7, zorder=4)
        ax.barh(yi + h / 2 + 0.01, r["avg_quarter_2025_cr"], height=h, color=GREY, lw=0)
        ax.barh(yi - h / 2 - 0.01, r["recommended_cr"], height=h, color=GREEN, lw=0)
        chg = r["change_vs_2025_pct"]
        ax.text(r["max_allowed_cr"] + 0.15, yi - 0.02,
                f"{r['recommended_cr']:.2f}  ({chg:+.0%})", va="center", fontsize=6.6, color=INK)
    ax.set_yticks(y, [LABELS[c] for c in order])
    ax.set_xlim(0, 9.9)
    ax.set_xlabel("₹ Cr per quarter")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREY, label="2025 avg quarter"),
                       Patch(color=GREEN, label="Recommended Q1 2026"),
                       Patch(color=GREY_LIGHT, label="Allowed 50-150% (ticks)")],
              loc="lower right", fontsize=6.3, handlelength=1, borderaxespad=0.2)
    fig.savefig(CHART_DIR / "fig4_budget.png")
    plt.close(fig)


def make_all(df, raw, res, final, holdout_preds, final_name, perf, base, budget, lift_info, train, test):
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    data_audit_chart(df, raw)
    baseline_vs_final_chart(perf, base, lift_info)
    actual_vs_predicted_chart(df, res, holdout_preds, final_name, train, test)
    budget_chart(budget)
