"""
Figure 1: complaint volume and reported losses, with ChatGPT release line.
Figure 2: scatter plot of % change complaints vs % change lossess, colored by AI classification.
Figure 3: Stacked area of absolute and share of total losses by group.
Figure 4: Loss-per-complaint trajectories, top 5 categories per group
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

PALETTE = {
    "AI-susceptible": "#C0392B",
    "AI-neutral":     "#2980B9",
    "Ambiguous":      "#95A5A6",
}

SHOCK_LABEL = "ChatGPT release\nNov 30, 2022"
SHOCK_X     = 2022.92

plt.rcParams.update({
    "font.family":         "DejaVu Sans",
    "font.size":           10,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.grid":           True,
    "grid.alpha":          0.25,
    "grid.linewidth":      0.6,
    "axes.titleweight":    "bold",
    "figure.dpi":          110,
})


def figure_1_timeseries(df, out_path):
    classified = df[df["ai_classification"].isin(["AI-susceptible", "AI-neutral"])].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    label_cats = {
        "Investment", "Government Impersonation", "Tech/Customer Support",
        "Phishing/Spoofing", "Employment", "Non-Payment/Non-Delivery",
    }

    for ax, metric, title, ylabel in [
        (axes[0], "complaints",  "Complaint volume",  "Complaints (indexed, 2020 = 100)"),
        (axes[1], "losses_usd",  "Reported losses",   "Losses (indexed, 2020 = 100)"),
    ]:
        for category, group in classified.groupby("category"):
            g = group.sort_values("year").dropna(subset=[metric])
            if g.empty or g[metric].iloc[0] == 0:
                continue
            indexed = 100 * g[metric] / g[metric].iloc[0]
            color   = PALETTE[g["ai_classification"].iloc[0]]
            ax.plot(g["year"], indexed, color=color, linewidth=1.4, alpha=0.75)
            if category in label_cats:
                ax.annotate(
                    category,
                    xy=(g["year"].iloc[-1], indexed.iloc[-1]),
                    xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=color, va="center",
                )

        ax.axvline(SHOCK_X, color="black", linestyle="--", alpha=0.6, linewidth=1.0)
        ax.text(
            SHOCK_X + 0.05, 0.97, SHOCK_LABEL,
            transform=ax.get_xaxis_transform(),
            fontsize=8.5, va="top", color="black", alpha=0.7,
        )
        ax.set_title(title)
        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        ax.set_xticks([2020, 2021, 2022, 2023, 2024, 2025])

    legend_handles = [
        Patch(color=PALETTE["AI-susceptible"], label="AI-susceptible categories"),
        Patch(color=PALETTE["AI-neutral"],     label="AI-neutral categories"),
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=2, bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.suptitle(
        "Figure 1. Indexed trends in fraud categories around the ChatGPT shock",
        fontsize=12, y=1.00,
    )
    fig.text(
        0.5, 0.92,
        "Each line is one IC3 crime category, indexed to 100 in 2020. "
        "Source: FBI IC3 Annual Reports 2020-2025.",
        ha="center", fontsize=9, color="#555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def figure_2_scatter(metrics, out_path):
    classified = metrics[
        metrics["ai_classification"].isin(["AI-susceptible", "AI-neutral"])
    ].dropna(subset=["pct_change_complaints", "pct_change_losses_usd"]).copy()

    offsets = {
        "Lottery/Sweepstakes":     (8,   12),
        "Non-Payment/Non-Delivery": (8,  -14),
        "Malware":                 (8,   -2),
        "Advanced Fee":            (8,    2),
        "Confidence/Romance":      (8,    4),
        "BEC":                     (8,    8),
        "Credit Card/Check Fraud": (-12, -16),
        "Real Estate":             (-12, -14),
        "Phishing/Spoofing":       (10,  -8),
        "Ransomware":              (8,    6),
    }

    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    ax.axhline(0, color="black", alpha=0.35, linewidth=0.8)
    ax.axvline(0, color="black", alpha=0.35, linewidth=0.8)

    for _, row in classified.iterrows():
        x     = 100 * row["pct_change_complaints"]
        y     = 100 * row["pct_change_losses_usd"]
        color = PALETTE[row["ai_classification"]]
        size  = min(max(80 + 0.000000015 * row["post_total_losses_usd"], 80), 1400)
        ax.scatter(x, y, s=size, color=color, alpha=0.7, edgecolor="white", linewidth=1.2)
        ox, oy = offsets.get(row["category"], (7, 7))
        ax.annotate(row["category"], xy=(x, y),
                    xytext=(ox, oy), textcoords="offset points",
                    fontsize=8.5, color="#222")

    ax.set_title("Figure 2. The AI fraud signature", pad=14)
    ax.set_xlabel("Change in complaint volume, pre-shock vs post-shock (%)")
    ax.set_ylabel("Change in reported losses, pre-shock vs post-shock (%)")
    ax.text(
        0.02, 0.97,
        "Upper-right quadrant: categories where both complaints and losses rose.\n"
        "Marker size is proportional to post-shock total losses.",
        transform=ax.transAxes, fontsize=9, color="#555", va="top",
    )
    ax.legend(
        handles=[Patch(color=PALETTE["AI-susceptible"], label="AI-susceptible"),
                 Patch(color=PALETTE["AI-neutral"],     label="AI-neutral")],
        loc="lower right", frameon=False,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def figure_3_composition(df, out_path):
    df_c   = df[df["ai_classification"].isin(["AI-susceptible", "AI-neutral"])].copy()
    yearly = df_c.groupby(["year", "ai_classification"])["losses_usd"].sum().unstack(fill_value=0)
    yearly = yearly[["AI-neutral", "AI-susceptible"]]
    shares = yearly.div(yearly.sum(axis=1), axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True)

    axes[0].stackplot(
        yearly.index,
        yearly["AI-neutral"] / 1e9,
        yearly["AI-susceptible"] / 1e9,
        labels=["AI-neutral", "AI-susceptible"],
        colors=[PALETTE["AI-neutral"], PALETTE["AI-susceptible"]],
        alpha=0.85,
    )
    axes[0].axvline(SHOCK_X, color="black", linestyle="--", alpha=0.6, linewidth=1.0)
    axes[0].set_title("Absolute losses by AI classification")
    axes[0].set_ylabel("Reported losses (billion USD)")
    axes[0].set_xlabel("Year")
    axes[0].set_xticks([2020, 2021, 2022, 2023, 2024, 2025])
    axes[0].legend(loc="upper left", frameon=False)

    axes[1].stackplot(
        shares.index,
        shares["AI-neutral"] * 100,
        shares["AI-susceptible"] * 100,
        labels=["AI-neutral", "AI-susceptible"],
        colors=[PALETTE["AI-neutral"], PALETTE["AI-susceptible"]],
        alpha=0.85,
    )
    axes[1].axvline(SHOCK_X, color="black", linestyle="--", alpha=0.6, linewidth=1.0)
    axes[1].set_title("Share of total losses")
    axes[1].set_ylabel("Share (%)")
    axes[1].set_xlabel("Year")
    axes[1].set_ylim(0, 100)
    axes[1].set_xticks([2020, 2021, 2022, 2023, 2024, 2025])

    for yr in (2020.5, 2022.5, 2024.5):
        pct = 100 * shares.loc[round(yr), "AI-susceptible"]
        axes[1].annotate(
            f"{pct:.0f}%", xy=(yr, 100 - pct / 2),
            ha="center", va="center", fontsize=12, color="white", weight="bold",
        )

    fig.suptitle(
        "Figure 3. Composition of reported fraud losses by AI classification",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def figure_4_loss_per_complaint(df, metrics, out_path):
    classified = metrics[metrics["ai_classification"].isin(["AI-susceptible", "AI-neutral"])].copy()

    top_susceptible = (
        classified[classified["ai_classification"] == "AI-susceptible"]
        .nlargest(5, "post_total_losses_usd")["category"].tolist()
    )
    top_neutral = (
        classified[classified["ai_classification"] == "AI-neutral"]
        .nlargest(5, "post_total_losses_usd")["category"].tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for ax, cats, title, color in [
        (axes[0], top_susceptible, "Top 5 AI-susceptible categories", PALETTE["AI-susceptible"]),
        (axes[1], top_neutral,     "Top 5 AI-neutral categories",     PALETTE["AI-neutral"]),
    ]:
        for cat in cats:
            sub = df[df["category"] == cat].sort_values("year").dropna(subset=["loss_per_complaint"])
            if sub.empty:
                continue
            ax.plot(sub["year"], sub["loss_per_complaint"],
                    marker="o", linewidth=1.6, color=color, alpha=0.85)
            ax.annotate(
                cat,
                xy=(sub["year"].iloc[-1], sub["loss_per_complaint"].iloc[-1]),
                xytext=(5, 0), textcoords="offset points",
                fontsize=8.5, color=color, va="center",
            )
        ax.axvline(SHOCK_X, color="black", linestyle="--", alpha=0.6, linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("Year")
        ax.set_ylabel("Loss per complaint (USD)")
        ax.set_xticks([2020, 2021, 2022, 2023, 2024, 2025])
        ax.set_yscale("log")

    fig.suptitle(
        "Figure 4. Loss per complaint over time, top 5 categories in each group (log scale)",
        fontsize=12, y=1.00,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    here     = Path(__file__).resolve().parent
    proc_dir = here.parent / "data" / "processed"
    fig_dir  = here.parent / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df      = pd.read_csv(proc_dir / "ic3_combined_long.csv")
    metrics = pd.read_csv(proc_dir / "category_metrics.csv")

    figure_1_timeseries(df, fig_dir / "figure_1_timeseries.png")
    figure_2_scatter(metrics, fig_dir / "figure_2_scatter.png")
    figure_3_composition(df, fig_dir / "figure_3_composition.png")
    figure_4_loss_per_complaint(df, metrics, fig_dir / "figure_4_lpc.png")

    print(f"Saved 4 figures to {fig_dir}")


if __name__ == "__main__":
    main()
