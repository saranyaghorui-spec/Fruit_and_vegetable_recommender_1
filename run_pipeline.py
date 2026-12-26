"""End-to-end pipeline runner, validation benchmark, and visualization generator."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from recommender import (
    HOLISTIC_FEATURES,
    MACRO_FEATURES,
    MICRO_FEATURES,
    VegetableRecommender,
)

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def find_raw_cooked_pairs(names: List[str]) -> List[Tuple[str, str]]:
    """Identify paired raw vs prepared (cooked/baked/stewed) entries sharing the same base name."""
    suffixes = (", raw", ", cooked", ", baked", ", stewed")
    by_base: Dict[str, Dict[str, str]] = {}
    for name in names:
        lower = name.lower()
        for sfx in suffixes:
            if lower.endswith(sfx):
                base = name[: -len(sfx)].strip()
                kind = "raw" if sfx == ", raw" else "prepared"
                by_base.setdefault(base, {})[kind] = name
                break
    pairs: List[Tuple[str, str]] = []
    for base, variants in sorted(by_base.items()):
        if "raw" in variants and "prepared" in variants:
            pairs.append((variants["raw"], variants["prepared"]))
    return pairs


def evaluate_pair_retrieval(rec: VegetableRecommender) -> Dict[str, object]:
    """Compute unsupervised Hit@K and MRR for raw <-> prepared vegetable pairs."""
    pairs = find_raw_cooked_pairs(rec.cleaned_df.index.tolist())
    metrics: Dict[str, Dict[str, float]] = {}

    for engine in rec.VALID_ENGINES:
        sim_df = rec.similarity_matrices[engine]
        ranks: List[int] = []
        pair_sims: List[float] = []

        for raw_name, prep_name in pairs:
            pair_sims.append(float(sim_df.loc[raw_name, prep_name]))
            for src, target in ((raw_name, prep_name), (prep_name, raw_name)):
                ordered = sim_df[src].drop(index=src).sort_values(ascending=False).index.tolist()
                rank = ordered.index(target) + 1
                ranks.append(rank)

        ranks_arr = np.array(ranks, dtype=float)
        metrics[engine] = {
            "num_pairs": len(pairs),
            "num_queries": len(ranks),
            "hit_at_1": round(float(np.mean(ranks_arr <= 1)), 4),
            "hit_at_3": round(float(np.mean(ranks_arr <= 3)), 4),
            "hit_at_5": round(float(np.mean(ranks_arr <= 5)), 4),
            "mrr": round(float(np.mean(1.0 / ranks_arr)), 4),
            "mean_rank": round(float(np.mean(ranks_arr)), 2),
            "median_rank": round(float(np.median(ranks_arr)), 2),
            "mean_pair_similarity": round(float(np.mean(pair_sims)), 4),
        }

    return {"pairs": pairs, "engine_metrics": metrics}


def compute_descriptive_stats(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build clean descriptive statistics table for all 21 nutritional dimensions."""
    stats = cleaned_df.describe().T[["count", "mean", "std", "min", "50%", "max"]]
    stats = stats.rename(columns={"50%": "median"})
    return stats.round(4)


def detect_notable_outliers(cleaned_df: pd.DataFrame) -> List[Dict[str, object]]:
    """Highlight extreme domain/data outliers observed during assessment."""
    outliers = []
    # Check Z-score extremes (|z| > 4.0)
    z_df = (cleaned_df - cleaned_df.mean()) / cleaned_df.std(ddof=0)
    for col in cleaned_df.columns:
        extreme = z_df[z_df[col].abs() > 4.0][col]
        for veg, z_val in extreme.items():
            outliers.append(
                {
                    "vegetable": veg,
                    "feature": col,
                    "raw_value": round(float(cleaned_df.loc[veg, col]), 4),
                    "z_score": round(float(z_val), 2),
                }
            )
    return sorted(outliers, key=lambda x: abs(x["z_score"]), reverse=True)


def generate_figures(
    rec: VegetableRecommender,
    pair_eval: Dict[str, object],
) -> List[str]:
    """Generate Matplotlib/Seaborn figures for the README report."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    generated: List[str] = []

    # 1. Key Nutritional Distributions
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    key_cols = [
        ("energy_kcal", "Energy (kcal)"),
        ("protein (g)", "Protein (g)"),
        ("carbohydrates (g)", "Carbohydrates (g)"),
        ("total fat (g)", "Total Fat (g)"),
        ("vitamin A (IU)", "Vitamin A (IU)"),
        ("vitamin C (mg)", "Vitamin C (mg)"),
    ]
    for ax, (col, label) in zip(axes.flat, key_cols):
        sns.histplot(rec.cleaned_df[col], bins=20, kde=True, ax=ax, color="#2a9d8f")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
    fig.suptitle(
        "Distribution of Key Macronutrients & Micronutrients (n = 94 Unique Vegetables)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    p1 = FIGURES_DIR / "01_nutritional_distributions.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(str(p1.relative_to(BASE_DIR)))

    # 2. 21x21 Feature Correlation Heatmap
    fig, ax = plt.subplots(figsize=(14, 11))
    corr = rec.cleaned_df.corr()
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("21-Feature Nutritional Correlation Matrix", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p2 = FIGURES_DIR / "02_feature_correlation_heatmap.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(str(p2.relative_to(BASE_DIR)))

    # 3. Tripartite Cosine Similarity Heatmaps (15 Representative Vegetables)
    sample_vegs = [
        "Beet greens, raw",
        "Spinach, raw",
        "Kale, raw",
        "Lettuce, cos or romaine, raw",
        "Lettuce, iceberg (includes crisphead types), raw",
        "Peppers, sweet, red, raw",
        "Peppers, sweet, green, raw",
        "Tomatoes, red, ripe, raw",
        "Carrots, raw",
        "Sweet Potato, cooked",
        "Potatoes, cooked without skin",
        "Broccoli, raw",
        "Lentils, cooked",
        "Kidney beans, cooked",
        "Peanuts, dry-roasted",
    ]
    short_labels = [
        "Beet greens (raw)",
        "Spinach (raw)",
        "Kale (raw)",
        "Lettuce, romaine (raw)",
        "Lettuce, iceberg (raw)",
        "Peppers, red (raw)",
        "Peppers, green (raw)",
        "Tomatoes (raw)",
        "Carrots (raw)",
        "Sweet Potato (cooked)",
        "Potatoes (cooked)",
        "Broccoli (raw)",
        "Lentils (cooked)",
        "Kidney beans (cooked)",
        "Peanuts (dry-roasted)",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
    titles = [
        ("macro", "Engine 1: Macronutrient Lens"),
        ("micro", "Engine 2: Micronutrient Lens"),
        ("holistic", "Engine 3: Holistic Lens"),
    ]
    for idx, (eng, title) in enumerate(titles):
        sub_sim = rec.similarity_matrices[eng].loc[sample_vegs, sample_vegs].copy()
        sub_sim.index = short_labels
        sub_sim.columns = short_labels
        sns.heatmap(
            sub_sim,
            cmap="YlGnBu",
            vmin=-0.5,
            vmax=1.0,
            ax=axes[idx],
            cbar=(idx == 2),
            xticklabels=True,
            yticklabels=(idx == 0),
        )
        axes[idx].set_title(title, fontsize=11, fontweight="bold")
        axes[idx].tick_params(axis="x", rotation=45, labelsize=8)
        axes[idx].tick_params(axis="y", labelsize=8)
    fig.suptitle(
        "Cosine Similarity Across Representative Vegetables by Analytical Engine",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    p3 = FIGURES_DIR / "03_similarity_heatmaps.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    generated.append(str(p3.relative_to(BASE_DIR)))

    # 4. Raw-Cooked Pair Retrieval Benchmark Chart
    eng_m = pair_eval["engine_metrics"]
    bench_rows = []
    for eng in ("macro", "micro", "holistic"):
        for metric_key, metric_label in (
            ("hit_at_1", "Hit@1"),
            ("hit_at_3", "Hit@3"),
            ("hit_at_5", "Hit@5"),
            ("mrr", "MRR"),
        ):
            bench_rows.append(
                {
                    "Engine": eng.capitalize(),
                    "Metric": metric_label,
                    "Score": eng_m[eng][metric_key],
                }
            )
    bench_df = pd.DataFrame(bench_rows)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.barplot(data=bench_df, x="Metric", y="Score", hue="Engine", palette="viridis", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"Unsupervised Validation: Raw <-> Prepared Pair Retrieval (n = {eng_m['holistic']['num_pairs']} Pairs, {eng_m['holistic']['num_queries']} Queries)",
        fontsize=11,
        fontweight="bold",
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    fig.tight_layout()
    p4 = FIGURES_DIR / "04_validation_benchmark.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    generated.append(str(p4.relative_to(BASE_DIR)))

    return generated


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rec = VegetableRecommender(BASE_DIR / "vegetables.csv")

    stats_df = compute_descriptive_stats(rec.cleaned_df)
    stats_df.to_csv(REPORTS_DIR / "descriptive_stats.csv")

    outliers = detect_notable_outliers(rec.cleaned_df)
    pair_eval = evaluate_pair_retrieval(rec)
    figures = generate_figures(rec, pair_eval)

    # Sample queries for README report
    sample_single_queries = [
        ("Beet greens, raw", "macro"),
        ("Beet greens, raw", "micro"),
        ("Beet greens, raw", "holistic"),
        ("Tomatoes, red, ripe, raw", "macro"),
        ("Tomatoes, red, ripe, raw", "micro"),
        ("Tomatoes, red, ripe, raw", "holistic"),
        ("Peppers, sweet, red, raw", "holistic"),
        ("Lettuce, cos or romaine, raw", "holistic"),
        ("Lentils, cooked", "macro"),
    ]
    single_results = []
    for veg, eng in sample_single_queries:
        res = rec.recommend_vegetables_based_on_liking(veg, engine=eng, top_n=5)
        single_results.append(
            {
                "query": veg,
                "engine": eng,
                "status": res.status,
                "top_5": res.recommendations.to_dict(orient="records"),
            }
        )

    missing_queries = []
    for q in ("Peppers", "Lettuce", "Avocado"):
        res = rec.recommend_vegetables_based_on_liking(q, engine="holistic", top_n=5)
        missing_queries.append(
            {
                "query": q,
                "status": res.status,
                "message": res.message,
                "suggestions": res.suggestions,
            }
        )

    profile_queries = []
    for liked, eng in (
        (["Spinach, raw", "Kale, raw"], "micro"),
        (["Kidney beans, cooked", "Lentils, cooked"], "macro"),
        (["Peppers, sweet, red, raw", "Broccoli, raw"], "holistic"),
    ):
        res = rec.recommend_vegetables_based_on_liking(liked, engine=eng, top_n=5)
        profile_queries.append(
            {
                "liked": liked,
                "engine": eng,
                "status": res.status,
                "top_5": res.recommendations.to_dict(orient="records"),
            }
        )

    info_buf = io.StringIO()
    rec.raw_df.info(buf=info_buf)

    report = {
        "df_info": info_buf.getvalue(),
        "assessment": rec.assessment,
        "preprocessing": rec.preprocessing_report,
        "feature_groups": {
            "macro": MACRO_FEATURES,
            "micro": MICRO_FEATURES,
            "holistic": HOLISTIC_FEATURES,
        },
        "outliers": outliers,
        "pair_evaluation": pair_eval["engine_metrics"],
        "pair_count": len(pair_eval["pairs"]),
        "single_results": single_results,
        "missing_queries": missing_queries,
        "profile_queries": profile_queries,
        "figures": figures,
    }
    with open(REPORTS_DIR / "pipeline_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Pipeline completed successfully.")
    print("Pair evaluation:", json.dumps(pair_eval["engine_metrics"], indent=2))
    print("Generated figures:", figures)


if __name__ == "__main__":
    main()
