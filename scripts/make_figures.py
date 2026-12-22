"""Create the report/notebook figures from saved validation artefacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from pawfund.paths import FIGURES, REPORTS

INK = "#173f35"
CORAL = "#f26b4d"
YELLOW = "#f4c95d"
MINT = "#72b99e"
CREAM = "#fbf6ec"
GREY = "#8b978d"


def style_ax(ax, title, xlabel="", ylabel=""):
    ax.set_facecolor("#fffdf8")
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=13)
    ax.set_xlabel(xlabel, color=INK, fontsize=10)
    ax.set_ylabel(ylabel, color=INK, fontsize=10)
    ax.tick_params(colors="#52675c", labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8d3c8")
    ax.grid(axis="y", color="#e6e1d5", linewidth=.8)
    ax.set_axisbelow(True)


def fig_adoption():
    d = json.loads((REPORTS / "adoption_metrics.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(d["metrics"])
    # Make names human-friendly and sort by honest nested threshold.
    pretty = {
        "lgb_tabular": "LightGBM · tabular",
        "lgb_tab_text": "LightGBM · + text",
        "lgb_full": "LightGBM · multimodal",
        "ridge_text": "TF-IDF Ridge",
        "multiclass_expected": "Multiclass LGBM · expected",
        "blend_crossfit": "Final blend (cross-fitted)",
    }
    df["label"] = df["model"].map(pretty).fillna(df["model"])
    df = df.sort_values("qwk_nested_threshold")
    fig, ax = plt.subplots(figsize=(9.2, 5.1), dpi=160)
    fig.patch.set_facecolor(CREAM)
    colors = [GREY if m != "blend_crossfit" else CORAL for m in df["model"]]
    bars = ax.barh(df["label"], df["qwk_nested_threshold"], color=colors, height=.58, zorder=3)
    for b, v in zip(bars, df["qwk_nested_threshold"]):
        ax.text(v + .006, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=10, fontweight="bold", color=INK)
    style_ax(ax, "RescueTriage — out-of-fold quadratic weighted kappa", "QWK (higher is better)", "")
    ax.set_xlim(0, max(.15, df["qwk_nested_threshold"].max() * 1.2))
    ax.grid(axis="x", color="#e6e1d5", linewidth=.8); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "adoption_model_comparison.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)

    # Confusion matrix (row-normalised).
    cm = np.asarray(d["confusion"], dtype=float)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.3), dpi=160)
    fig.patch.set_facecolor(CREAM)
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="YlOrBr", cbar=False, ax=ax,
                xticklabels=["same week", "1 month", "2–3 mo", "3–6 mo", "6+ mo"],
                yticklabels=["same week", "1 month", "2–3 mo", "3–6 mo", "6+ mo"],
                annot_kws={"fontsize": 10}, linewidths=1, linecolor="#fffdf8")
    ax.set_title("Where RescueTriage gets confused (row-normalised)", loc="left", fontsize=13, fontweight="bold", color=INK, pad=12)
    ax.set_xlabel("Predicted adoption-speed band", fontsize=10); ax.set_ylabel("Observed band", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "adoption_confusion.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def fig_appeal():
    d = json.loads((REPORTS / "appeal_metrics.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(d["metrics"])
    pretty = {
        "dummy_mean": "Dummy mean", "flags_only_lgb": "Flags only · LGBM",
        "flags_stats_lgb": "Flags + image stats", "upload_lgb": "Upload · LGBM (no flags)",
        "upload_ridge": "Upload · Ridge on embeddings", "upload_blend": "Upload · final blend",
        "full_lgb": "Full · flags + embeddings", "full_ridge": "Full · Ridge", "full_blend": "Full · blend",
    }
    df["label"] = df["model"].map(pretty).fillna(df["model"])
    df = df.sort_values("rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=160)
    fig.patch.set_facecolor(CREAM)
    colors = [MINT if m == "upload_blend" else (YELLOW if m.startswith("full") else GREY) for m in df["model"]]
    bars = ax.barh(df["label"], df["rmse"], color=colors, height=.58, zorder=3)
    for b, v in zip(bars, df["rmse"]):
        ax.text(v + .08, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=9.5, fontweight="bold", color=INK)
    style_ax(ax, "PawAppeal — 5-fold RMSE on Pawpularity (1–100)", "RMSE (lower is better)", "")
    ax.set_xlim(0, max(df["rmse"]) * 1.16)
    ax.grid(axis="x", color="#e6e1d5", linewidth=.8); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "appeal_model_comparison.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)

    # Error by prediction quintile for the live upload blend.
    oof = pd.read_csv(REPORTS / "appeal_oof.csv.gz")
    p = oof["upload_blend"].values; y = oof["y"].values
    q = pd.qcut(p, 5, labels=["lowest", "low", "middle", "high", "highest"])
    err = pd.DataFrame({"q": q, "sq": (y - p) ** 2, "y": y, "p": p}).groupby("q", observed=False).agg(
        rmse=("sq", lambda s: np.sqrt(np.mean(s))), mean_pred=("p", "mean"), mean_y=("y", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=160)
    fig.patch.set_facecolor(CREAM)
    bars = ax.bar(err["q"].astype(str), err["rmse"], color=[MINT, MINT, YELLOW, CORAL, CORAL], width=.6, zorder=3)
    for b, v in zip(bars, err["rmse"]):
        ax.text(b.get_x() + b.get_width() / 2, v + .12, f"{v:.2f}", ha="center", fontsize=9.5, fontweight="bold", color=INK)
    style_ax(ax, "PawAppeal error by predicted-appeal quintile", "Predicted appeal quintile", "RMSE (points)")
    ax.set_ylim(0, err["rmse"].max() * 1.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "appeal_error_by_quintile.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def fig_giving():
    d = json.loads((REPORTS / "giving_metrics.json").read_text(encoding="utf-8"))
    pol = pd.DataFrame(d["policy_summary"]["policies"])
    pretty = {
        "fixed_rm10": "Fix RM10", "fixed_rm20": "Fix RM20", "fixed_rm30": "Fix RM30",
        "fixed_rm50": "Fix RM50", "givewise_contextual": "GiveWise",
    }
    pol["label"] = pol["policy"].map(pretty).fillna(pol["policy"])
    x = np.arange(len(pol)); w = .27
    fig, ax = plt.subplots(figsize=(9.4, 4.7), dpi=160)
    fig.patch.set_facecolor(CREAM)
    ax.bar(x - w, pol["dr_revenue"], w, label="Doubly-robust estimate", color=MINT, zorder=3)
    ax.bar(x, pol["true_sim_revenue"], w, label="Synthetic DGP expectation", color=YELLOW, zorder=3)
    ax.bar(x + w, pol["mean_predicted_q"], w, label="Model-predicted Q", color=CORAL, zorder=3)
    style_ax(ax, "GiveWise — simulated revenue per session by ask policy", "", "RM / session")
    ax.set_xticks(x); ax.set_xticklabels(pol["label"]); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "giving_policy_comparison.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)

    cal = pd.read_csv(REPORTS / "giving_calibration_oof.csv.gz")
    # Quantile calibration curve for the logistic model.
    bins = pd.qcut(cal["p_logit"], 12, duplicates="drop")
    g = cal.groupby(bins, observed=False).agg(pred=("p_logit", "mean"), obs=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=160)
    fig.patch.set_facecolor(CREAM)
    ax = axes[0]
    ax.plot([0, g["pred"].max() * 1.08], [0, g["pred"].max() * 1.08], "--", color=GREY, linewidth=1.2)
    ax.plot(g["pred"], g["obs"], "o-", color=CORAL, linewidth=2.2, markersize=5)
    style_ax(ax, "GiveWise calibration on randomised holdout", "Mean predicted conversion", "Observed conversion")
    ax = axes[1]
    score = d["calibration_metrics"]
    labels = ["Brier", "Log-loss"]
    logit_vals = [score["brier"], score["logloss"]]
    lgbm = d.get("lgb_baseline_metrics", {})
    lgb_vals = [lgbm.get("brier", np.nan), lgbm.get("logloss", np.nan)]
    xx = np.arange(2)
    ax.bar(xx - .19, logit_vals, .38, color=CORAL, label="GiveWise logistic", zorder=3)
    ax.bar(xx + .19, lgb_vals, .38, color=GREY, label="LightGBM baseline", zorder=3)
    ax.set_xticks(xx); ax.set_xticklabels(labels)
    style_ax(ax, "Calibration scores (lower is better)", "", "")
    ax.legend(frameon=False, fontsize=8.5)
    for i, (a, b) in enumerate(zip(logit_vals, lgb_vals)):
        ax.text(i - .19, a + .003, f"{a:.4f}", ha="center", fontsize=8.5, fontweight="bold")
        if np.isfinite(b): ax.text(i + .19, b + .003, f"{b:.4f}", ha="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "giving_calibration.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_adoption()
    fig_appeal()
    fig_giving()
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
