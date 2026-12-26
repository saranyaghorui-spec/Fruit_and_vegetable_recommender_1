"""Interactive Streamlit application for the Nutrient-Specific Vegetable Recommender."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from recommender import (  # noqa: E402
    HOLISTIC_FEATURES,
    MACRO_FEATURES,
    MICRO_FEATURES,
    VegetableRecommender,
)

st.set_page_config(
    page_title="Vegetable Recommender — Content-Based Filtering",
    page_icon="🥦",
    layout="wide",
)


@st.cache_resource
def load_recommender() -> VegetableRecommender:
    """Load and cache the VegetableRecommender instance."""
    return VegetableRecommender(BASE_DIR / "vegetables.csv")


@st.cache_data
def load_pipeline_report() -> dict:
    """Load precomputed pipeline benchmark report if available."""
    report_path = BASE_DIR / "reports" / "pipeline_report.json"
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def render_similarity_chart(rec_df: pd.DataFrame, title: str) -> None:
    """Render a horizontal bar chart of cosine similarity scores."""
    fig, ax = plt.subplots(figsize=(7, max(2.8, 0.48 * len(rec_df))))
    ordered = rec_df.sort_values("similarity_score", ascending=True)
    colors = sns.color_palette("viridis", n_colors=len(ordered))
    ax.barh(ordered["vegetable"], ordered["similarity_score"], color=colors)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Cosine Similarity Score")
    ax.set_title(title, fontsize=11, fontweight="bold")
    for idx, val in enumerate(ordered["similarity_score"]):
        ax.text(val + 0.015, idx, f"{val:.4f}", va="center", fontsize=8.5)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    rec = load_recommender()
    report = load_pipeline_report()
    all_vegetables = rec.cleaned_df.index.tolist()

    st.title("🥦 Nutrient-Specific Vegetable Recommender")
    st.caption(
        "Unsupervised Content-Based Filtering across 94 unique vegetables and 21 nutritional dimensions "
        "(Macronutrient, Micronutrient, and Holistic Cosine Similarity lenses)."
    )

    with st.sidebar:
        st.header("Model Overview")
        st.metric("Raw Rows", rec.assessment["shape"][0])
        st.metric("Unique Vegetables", len(all_vegetables))
        st.metric("Nutritional Features", len(HOLISTIC_FEATURES))
        st.markdown(
            """
            **Three Analytical Lenses**
            - **Macro (7 features):** Energy, Water, Protein, Fat, Carbs, Fiber, Sugars
            - **Micro (14 features):** 6 Minerals + 8 Vitamins
            - **Holistic (21 features):** Combined Macro + Micro profile
            """
        )

    tab_single, tab_profile, tab_reports = st.tabs(
        [
            "🔍 Single-Vegetable Substitutes",
            "🥗 Multi-Item User Profile",
            "📊 Data & Validation Reports",
        ]
    )

    # --- TAB 1: Single-Vegetable Substitutes ---
    with tab_single:
        col_left, col_mid, col_right = st.columns([2.2, 1.4, 1.0])
        with col_left:
            selected_veg = st.selectbox(
                "Choose a vegetable from the dataset",
                options=all_vegetables,
                index=all_vegetables.index("Beet greens, raw")
                if "Beet greens, raw" in all_vegetables
                else 0,
            )
        with col_mid:
            engine_choice = st.selectbox(
                "Recommendation Lens",
                options=["Compare All 3 Lenses", "macro", "micro", "holistic"],
                format_func=lambda x: {
                    "Compare All 3 Lenses": "Compare All 3 Lenses",
                    "macro": "Engine 1: Macronutrient Lens",
                    "micro": "Engine 2: Micronutrient Lens",
                    "holistic": "Engine 3: Holistic Lens",
                }[x],
            )
        with col_right:
            top_n = st.slider("Top-N Matches", min_value=1, max_value=15, value=5)

        custom_query = st.text_input(
            "Or test a custom/partial query (leave empty to use dropdown selection above)",
            placeholder="e.g. Peppers, Lettuce, Tomatoes, red, ripe, raw",
        ).strip()

        active_query = custom_query if custom_query else selected_veg

        if custom_query:
            probe = rec.recommend_vegetables_based_on_liking(
                active_query, engine="holistic", top_n=top_n
            )
            if probe.status == "not_found":
                st.warning(probe.message)
                if probe.suggestions:
                    st.info("Matching varieties in dataset: " + ", ".join(probe.suggestions))
                st.stop()
            active_query = probe.resolved_items[0]

        # Display selected vegetable profile
        row = rec.cleaned_df.loc[active_query]
        st.subheader(f"Selected Vegetable Profile: `{active_query}`")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Energy (kcal)", f"{row['energy_kcal']:.1f}")
        m2.metric("Protein (g)", f"{row['protein (g)']:.2f}")
        m3.metric("Carbs (g)", f"{row['carbohydrates (g)']:.2f}")
        m4.metric("Fat (g)", f"{row['total fat (g)']:.2f}")
        m5.metric("Vitamin A (IU)", f"{row['vitamin A (IU)']:.0f}")
        m6.metric("Vitamin C (mg)", f"{row['vitamin C (mg)']:.1f}")

        if engine_choice == "Compare All 3 Lenses":
            results = rec.compare_all_engines(active_query, top_n=top_n)
            c1, c2, c3 = st.columns(3)
            for col, (eng_key, title) in zip(
                (c1, c2, c3),
                (
                    ("macro", "Engine 1: Macronutrient Lens"),
                    ("micro", "Engine 2: Micronutrient Lens"),
                    ("holistic", "Engine 3: Holistic Lens"),
                ),
            ):
                with col:
                    st.markdown(f"### {title}")
                    df_out = results[eng_key].recommendations
                    st.dataframe(df_out, width="stretch", hide_index=True)
                    render_similarity_chart(df_out, title)
        else:
            res = rec.recommend_vegetables_based_on_liking(
                active_query, engine=engine_choice, top_n=top_n
            )
            c_tbl, c_plot = st.columns([1.4, 1.0])
            with c_tbl:
                st.dataframe(res.recommendations, width="stretch", hide_index=True)
            with c_plot:
                render_similarity_chart(
                    res.recommendations,
                    f"Top-{top_n} Substitutes ({engine_choice.capitalize()} Lens)",
                )

    # --- TAB 2: Multi-Item User Profile ---
    with tab_profile:
        st.markdown(
            "Build a **Content-Based User Profile** by selecting multiple liked vegetables. "
            "The system averages their Z-score normalized vectors and ranks the closest unseen matches."
        )
        p_col1, p_col2, p_col3 = st.columns([2.4, 1.3, 1.0])
        with p_col1:
            default_liked = [
                v for v in ("Spinach, raw", "Kale, raw") if v in all_vegetables
            ]
            liked_list = st.multiselect(
                "Liked Vegetables (User Profile)",
                options=all_vegetables,
                default=default_liked,
            )
        with p_col2:
            prof_engine = st.selectbox(
                "Profile Lens",
                options=["micro", "macro", "holistic"],
                format_func=lambda x: {
                    "macro": "Engine 1: Macronutrient Lens",
                    "micro": "Engine 2: Micronutrient Lens",
                    "holistic": "Engine 3: Holistic Lens",
                }[x],
            )
        with p_col3:
            prof_top_n = st.slider("Top-N Profile Matches", min_value=1, max_value=15, value=5)

        if not liked_list:
            st.info("Select at least one vegetable to build a user profile.")
        else:
            prof_res = rec.recommend_vegetables_based_on_liking(
                liked_list, engine=prof_engine, top_n=prof_top_n
            )
            c_tbl, c_plot = st.columns([1.4, 1.0])
            with c_tbl:
                st.dataframe(prof_res.recommendations, width="stretch", hide_index=True)
            with c_plot:
                render_similarity_chart(
                    prof_res.recommendations,
                    f"User Profile Matches ({prof_engine.capitalize()} Lens)",
                )

    # --- TAB 3: Data & Validation Reports ---
    with tab_reports:
        st.subheader("Preprocessing & Dataset Summary")
        prep = rec.preprocessing_report
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Raw Rows", prep["rows_raw"])
        r2.metric("After Deduplication", prep["rows_after_dedup"])
        r3.metric("Duplicates Removed", len(prep["removed_duplicates"]))
        r4.metric("Remaining Nulls", prep["remaining_nulls"])

        st.write(
            f"**Median Imputation Applied:** `fiber (g)` = `{prep['imputation_medians'].get('fiber (g)')}`, "
            f"`sugars (g)` = `{prep['imputation_medians'].get('sugars (g)')}`, "
            f"`vitamin E (mg)` = `{prep['imputation_medians'].get('vitamin E (mg)')}`."
        )

        if report and "pair_evaluation" in report:
            st.subheader("Unsupervised Validation: Raw ↔ Prepared Pair Retrieval (30 Pairs / 60 Queries)")
            bench_df = pd.DataFrame(report["pair_evaluation"]).T
            bench_df.index = [idx.capitalize() for idx in bench_df.index]
            st.dataframe(bench_df, width="stretch")

        stats_path = BASE_DIR / "reports" / "descriptive_stats.csv"
        if stats_path.exists():
            st.subheader("Descriptive Statistics (21 Nutritional Dimensions, n = 94)")
            st.dataframe(pd.read_csv(stats_path, index_col=0), width="stretch")

        fig_dir = BASE_DIR / "reports" / "figures"
        if fig_dir.exists():
            st.subheader("Generated Analytical Visualizations")
            for img_name, caption in (
                ("04_validation_benchmark.png", "Raw ↔ Prepared Pair Retrieval Benchmark"),
                ("03_similarity_heatmaps.png", "Tripartite Cosine Similarity Heatmaps"),
                ("01_nutritional_distributions.png", "Nutritional Distributions"),
                ("02_feature_correlation_heatmap.png", "21-Feature Correlation Matrix"),
            ):
                img_path = fig_dir / img_name
                if img_path.exists():
                    st.image(str(img_path), caption=caption, width="stretch")


if __name__ == "__main__":
    main()
