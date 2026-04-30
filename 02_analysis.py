"""
Pre/post-ChatGPT analysis of IC3 fraud category trends.

For each category:
  - Pre-shock total
  - Post-shock total 
  - Percent change
  - Pre-shock CAGR
  - Post-shock CAGR 
  - Acceleration = post-CAGR minus pre-CAGR 
  - Loss per complaint, pre vs post (supr rough average / proxy)

Pre-shock: 2020,2021, 2022
Post-shock: 2023, 2024,2025
Shock event: ChatGPTrelease, November 30, 2022
"""

import pandas as pd
import numpy as np
from pathlib import Path


def cagr(start, end, periods):
    """Returns CAGR as a decimal. Returns nan if inputs are bad."""
    if any(v is None or pd.isna(v) or v <= 0 for v in (start, end)) or periods <= 0:
        return np.nan
    return (end / start) ** (1.0 / periods) - 1.0


def pct_change(pre, post):
    if any(v is None or pd.isna(v) or v == 0 for v in (pre,)):
        return np.nan
    return (post - pre) / pre


def category_metrics(df, value_col):
    rows = []
    for category, group in df.groupby("category"):
        g = group.sort_values("year").set_index("year")[value_col]

        pre  = g.loc[[y for y in (2020, 2021, 2022) if y in g.index]].dropna()
        post = g.loc[[y for y in (2023, 2024, 2025) if y in g.index]].dropna()

        if len(pre) < 3 or len(post) < 3:
            continue

        pre_cagr  = cagr(g.loc[2020], g.loc[2022], 2)
        post_cagr = cagr(g.loc[2023], g.loc[2025], 2)
        accel = (post_cagr - pre_cagr) if not (pd.isna(pre_cagr) or pd.isna(post_cagr)) else np.nan

        rows.append({
            "category":                  category,
            "ai_classification":         group["ai_classification"].iloc[0],
            f"pre_total_{value_col}":    pre.sum(),
            f"post_total_{value_col}":   post.sum(),
            f"pct_change_{value_col}":   pct_change(pre.sum(), post.sum()),
            f"pre_cagr_{value_col}":     pre_cagr,
            f"post_cagr_{value_col}":    post_cagr,
            f"acceleration_{value_col}": accel,
        })
    return pd.DataFrame(rows)


def main():
    here     = Path(__file__).resolve().parent
    proc_dir = here.parent / "data" / "processed"
    out_dir  = here.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(proc_dir / "ic3_combined_long.csv")

    counts_metrics = category_metrics(df, "complaints")
    losses_metrics = category_metrics(df, "losses_usd")
    metrics = counts_metrics.merge(
        losses_metrics.drop(columns=["ai_classification"]),
        on="category", how="outer",
    )

    # Loss per complaint - add up pre and post windows per category
    lpc_rows = []
    for category, group in df.groupby("category"):
        g    = group.sort_values("year")
        pre  = g[g["year"] <= 2022]
        post = g[g["year"] >= 2023]
        if pre["complaints"].sum() <= 0 or post["complaints"].sum() <= 0:
            continue
        lpc_pre  = pre["losses_usd"].sum()  / pre["complaints"].sum()
        lpc_post = post["losses_usd"].sum() / post["complaints"].sum()
        lpc_rows.append({
            "category":                      category,
            "loss_per_complaint_pre":         lpc_pre,
            "loss_per_complaint_post":        lpc_post,
            "loss_per_complaint_pct_change":  pct_change(lpc_pre, lpc_post),
        })
    metrics = metrics.merge(pd.DataFrame(lpc_rows), on="category", how="left")

    classified = metrics[metrics["ai_classification"].isin(["AI-susceptible", "AI-neutral"])].copy()
    metrics.to_csv(proc_dir / "category_metrics.csv", index=False)

    # Group-level summary (mean and median across categories within each group)
    group_rows = []
    for grp in ("AI-susceptible", "AI-neutral"):
        sub = classified[classified["ai_classification"] == grp]
        if sub.empty:
            continue
        group_rows.append({
            "ai_classification":                grp,
            "n_categories":                     len(sub),
            "mean_pct_change_complaints":        sub["pct_change_complaints"].mean(),
            "median_pct_change_complaints":      sub["pct_change_complaints"].median(),
            "mean_pct_change_losses":            sub["pct_change_losses_usd"].mean(),
            "median_pct_change_losses":          sub["pct_change_losses_usd"].median(),
            "mean_acceleration_complaints":      sub["acceleration_complaints"].mean(),
            "mean_acceleration_losses":          sub["acceleration_losses_usd"].mean(),
            "mean_loss_per_complaint_pct_change": sub["loss_per_complaint_pct_change"].mean(),
        })
    group_summary = pd.DataFrame(group_rows)
    group_summary.to_csv(proc_dir / "group_summary.csv", index=False)

    # Aggregate totals (treating each group as a portfolio)
    agg_rows = []
    for grp in ("AI-susceptible", "AI-neutral"):
        cats   = classified[classified["ai_classification"] == grp]["category"].tolist()
        sub_df = df[df["category"].isin(cats)]
        pre    = sub_df[sub_df["year"] <= 2022]
        post   = sub_df[sub_df["year"] >= 2023]
        agg_rows.append({
            "ai_classification":        grp,
            "pre_total_complaints":     pre["complaints"].sum(),
            "post_total_complaints":    post["complaints"].sum(),
            "pre_total_losses_usd":     pre["losses_usd"].sum(),
            "post_total_losses_usd":    post["losses_usd"].sum(),
            "complaints_pct_change":    pct_change(pre["complaints"].sum(), post["complaints"].sum()),
            "losses_pct_change":        pct_change(pre["losses_usd"].sum(), post["losses_usd"].sum()),
        })
    pd.DataFrame(agg_rows).to_csv(proc_dir / "aggregate_summary.csv", index=False)

    # Print summary to console
    lines = [
        "=" * 70,
        "PRE/POST ANALYSIS SUMMARY",
        "Pre-shock: 2020-2022  |  Post-shock: 2023-2025",
        "=" * 70, "",
        "PER-CATEGORY RESULTS",
        "-" * 70,
    ]
    cls_sorted = classified.sort_values(
        ["ai_classification", "pct_change_complaints"], ascending=[True, False]
    )
    for _, r in cls_sorted.iterrows():
        lines.append(
            f"  {r['category']:<28} [{r['ai_classification']:<15}]  "
            f"complaints {100*r['pct_change_complaints']:+7.1f}%   "
            f"losses {100*r['pct_change_losses_usd']:+8.1f}%"
        )
    lines += ["", "GROUP SUMMARY", "-" * 70]
    for _, r in group_summary.iterrows():
        lines.append(f"\n  {r['ai_classification']} (n={r['n_categories']})")
        lines.append(f"    Mean % change complaints:   {100*r['mean_pct_change_complaints']:+.1f}%")
        lines.append(f"    Mean % change losses:       {100*r['mean_pct_change_losses']:+.1f}%")
        lines.append(f"    Mean acceleration (compl):  {100*r['mean_acceleration_complaints']:+.1f} pp")
        lines.append(f"    Mean acceleration (losses): {100*r['mean_acceleration_losses']:+.1f} pp")

    log = "\n".join(lines)
    with open(out_dir / "analysis_log.txt", "w") as f:
        f.write(log)
    print(log)


if __name__ == "__main__":
    main()
