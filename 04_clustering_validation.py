"""

--- AI Disclosure Statement: Claude was used to debug and format this file.

--- The prompt: "Properly debug and restructure the code for visibility. Do not make major changes to the intended functionality of the validation."

Clustering validation of the AI-susceptible / AI-neutral manual classification.

Uses k-means (k=2) on the per-category trend metrics produced by 02_analysis.py
to check whether a fully data-driven grouping recovers something close to the
manual labels. The idea is simple: if the manual classification was capturing a
real pattern in the data, an unsupervised algorithm should find a similar split
on its own without seeing the labels.

Reference:
    Jain, A. K. (2010). Data clustering: 50 years beyond K-means.
    Pattern Recognition Letters, 31(8), 651-666.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score


def main():
    here     = Path(__file__).resolve().parent
    proc_dir = here.parent / "data" / "processed"
    out_dir  = here.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(proc_dir / "category_metrics.csv")

    # Only use categories with a clear manual label (drop Ambiguous)
    labeled = metrics[
        metrics["ai_classification"].isin(["AI-susceptible", "AI-neutral"])
    ].copy()

    # Four features
    feature_cols = [
        "pct_change_complaints",
        "pct_change_losses_usd",
        "acceleration_complaints",
        "acceleration_losses_usd",
    ]

    # Drop rows that are missing any of the four features
    X_df = labeled[feature_cols].dropna()
    labeled = labeled.loc[X_df.index].copy()

    # Scale
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_df)

    # k-means with k=2
    km = KMeans(n_clusters=2, random_state=42, n_init=10)
    labeled["cluster"] = km.fit_predict(X_scaled)

    # Manual labels as 0/1
    manual_binary = (labeled["ai_classification"] == "AI-susceptible").astype(int).values
    ari = adjusted_rand_score(manual_binary, labeled["cluster"].values)

    # Cross-tab
    crosstab = (
        labeled.groupby(["ai_classification", "cluster"])
        .size()
        .unstack(fill_value=0)
    )

    # Figure out which cluster number model assigned
    suscept_cluster = (
        labeled[labeled["ai_classification"] == "AI-susceptible"]["cluster"]
        .mode()[0]
    )
    neutral_cluster = 1 - suscept_cluster  # the other one

    suscept_agree = int(crosstab.loc["AI-susceptible", suscept_cluster]) if suscept_cluster in crosstab.columns else 0
    neutral_agree = int(crosstab.loc["AI-neutral",     neutral_cluster])  if neutral_cluster  in crosstab.columns else 0
    total         = len(labeled)
    overall_agree = suscept_agree + neutral_agree

    lines = [
        "=" * 60,
        "CLUSTERING VALIDATION  (k-means, k=2)",
        "Reference: Jain (2010), Pattern Recognition Letters",
        "=" * 60,
        "",
        "Cross-tab: manual label vs. unsupervised cluster",
        str(crosstab),
        "",
        f"Categories that agree with manual label: {overall_agree}/{total}",
        f"Adjusted Rand Index (ARI): {ari:.3f}",
        "  (ARI=1.0 is perfect agreement, 0.0 is random)",
        "",
        "Category-level results (sorted by manual group):",
    ]

    for _, row in labeled.sort_values(["ai_classification", "category"]).iterrows():
        flag = "OK" if (
            (row["ai_classification"] == "AI-susceptible" and row["cluster"] == suscept_cluster) or
            (row["ai_classification"] == "AI-neutral"     and row["cluster"] == neutral_cluster)
        ) else "DIFF"
        lines.append(
            f"  {row['category']:<30}  manual={row['ai_classification']:<16}  "
            f"cluster={row['cluster']}  [{flag}]"
        )

    log = "\n".join(lines)
    print(log)

    with open(out_dir / "clustering_validation_log.txt", "w") as f:
        f.write(log)

    print(f"\nSaved log to {out_dir / 'clustering_validation_log.txt'}")


if __name__ == "__main__":
    main()
