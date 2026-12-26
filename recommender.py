"""Nutrient-Specific Vegetable Recommendation System (Content-Based Filtering).

Implements a tripartite unsupervised content-based recommendation framework
with three nutritional lenses:
  1. Engine 1 (Macronutrient Lens)
  2. Engine 2 (Micronutrient Lens)
  3. Engine 3 (Holistic Lens)
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

# Phase D: Strategic Nutritional Grouping (7 Macronutrients + 14 Micronutrients = 21 features)
MACRO_FEATURES: List[str] = [
    "energy_kcal",
    "water (g)",
    "protein (g)",
    "total fat (g)",
    "carbohydrates (g)",
    "fiber (g)",
    "sugars (g)",
]

MICRO_FEATURES: List[str] = [
    "calcium (mg)",
    "iron (mg)",
    "magnessium (mg)",
    "phosphorus (mg)",
    "potassium (mg)",
    "sodium (g)",
    "vitamin A (IU)",
    "vitamin C (mg)",
    "vitamin B1 (mg)",
    "vitamin B2 (mg)",
    "viatmin B3 (mg)",
    "vitamin B5 (mg)",
    "vitamin B6 (mg)",
    "vitamin E (mg)",
]

HOLISTIC_FEATURES: List[str] = MACRO_FEATURES + MICRO_FEATURES


def load_raw_data(csv_path: Union[str, Path] = "vegetables.csv") -> pd.DataFrame:
    """Load the raw vegetables CSV dataset."""
    return pd.read_csv(csv_path)


def assess_raw_data(df: pd.DataFrame) -> Dict[str, object]:
    """Perform Phase B initial assessment on the raw DataFrame."""
    string_cols = [
        col for col in df.columns if col != "name" and pd.api.types.is_string_dtype(df[col])
    ]
    missing_dash_counts = {
        col: int((df[col].astype(str).str.strip() == "-").sum())
        for col in df.columns
        if col != "name"
    }
    missing_dash_counts = {k: v for k, v in missing_dash_counts.items() if v > 0}

    duplicate_names = df[df.duplicated(subset=["name"], keep=False)]["name"].unique().tolist()
    exact_duplicate_count = int(df.duplicated().sum())

    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "string_numeric_columns": string_cols,
        "missing_dash_counts": missing_dash_counts,
        "exact_duplicate_rows": exact_duplicate_count,
        "duplicate_names": duplicate_names,
        "pandas_null_counts": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
    }


def extract_energy_kcal(value: object) -> float:
    """Extract kcal float from dual 'kcal/kJ' string values (e.g., '22/92', '116/ 487')."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text or text == "-":
        return np.nan
    kcal_part = text.split("/")[0].strip()
    cleaned = re.sub(r"[^0-9.\-]", "", kcal_part)
    if cleaned in ("", "-", "."):
        return np.nan
    return float(cleaned)


def clean_numeric_value(value: object) -> float:
    """Strip non-numeric symbols and convert a cell value to float64 (or NaN)."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip()
    if text in ("", "-", "NA", "N/A", "nan", "None"):
        return np.nan
    cleaned = re.sub(r"[^0-9.\-]", "", text)
    if cleaned in ("", "-", "."):
        return np.nan
    return float(cleaned)


def preprocess_data(
    raw_df: pd.DataFrame,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Run Phase C preprocessing: split kcal/kJ, clean numeric columns, deduplicate, and impute medians.

    Returns:
        cleaned_df: DataFrame indexed by vegetable 'name' with 21 float64 features.
        report: Dictionary capturing preprocessing metrics, medians used, and row counts.
    """
    df = raw_df.copy()
    df["name"] = df["name"].astype(str).str.strip()

    # 1. Isolate energy_kcal from dual 'energy (kcal/kJ)' column
    if "energy (kcal/kJ)" in df.columns:
        df["energy_kcal"] = df["energy (kcal/kJ)"].apply(extract_energy_kcal).astype("float64")
        df = df.drop(columns=["energy (kcal/kJ)"])

    # Reorder columns cleanly: name + HOLISTIC_FEATURES
    ordered_cols = ["name"] + HOLISTIC_FEATURES
    df = df[ordered_cols]

    # 2. Clean non-numeric characters & convert all feature columns to float64
    nulls_before_imputation: Dict[str, int] = {}
    for col in HOLISTIC_FEATURES:
        df[col] = df[col].apply(clean_numeric_value).astype("float64")
        null_cnt = int(df[col].isna().sum())
        if null_cnt > 0:
            nulls_before_imputation[col] = null_cnt

    # 3. Handle exact duplicates before indexing by name
    rows_before_dedup = len(df)
    removed_duplicates: List[str] = []
    if deduplicate:
        dup_mask = df.duplicated(subset=["name"], keep="first")
        removed_duplicates = df.loc[dup_mask, "name"].tolist()
        df = df.loc[~dup_mask].reset_index(drop=True)
    rows_after_dedup = len(df)

    # 4. Median Imputation for missing values
    imputation_medians: Dict[str, float] = {}
    for col in HOLISTIC_FEATURES:
        median_val = float(df[col].median())
        if df[col].isna().any():
            imputation_medians[col] = median_val
            df[col] = df[col].fillna(median_val)

    # Verify zero remaining nulls and float64 dtypes
    remaining_nulls = int(df[HOLISTIC_FEATURES].isna().sum().sum())
    df = df.set_index("name")

    report = {
        "rows_raw": rows_before_dedup,
        "rows_after_dedup": rows_after_dedup,
        "removed_duplicates": removed_duplicates,
        "feature_count": len(HOLISTIC_FEATURES),
        "nulls_before_imputation": nulls_before_imputation,
        "imputation_medians": imputation_medians,
        "remaining_nulls": remaining_nulls,
        "all_float64": all(df[col].dtype == np.float64 for col in HOLISTIC_FEATURES),
    }
    return df, report


# Phase D: Strategic Grouping
def create_nutritional_subsets(cleaned_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Split cleaned nutritional DataFrame into Macro, Micro, and Holistic feature subsets."""
    missing_cols = [c for c in HOLISTIC_FEATURES if c not in cleaned_df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected nutritional columns: {missing_cols}")

    return {
        "macro": cleaned_df[MACRO_FEATURES].copy(),
        "micro": cleaned_df[MICRO_FEATURES].copy(),
        "holistic": cleaned_df[HOLISTIC_FEATURES].copy(),
    }


# Phase E: Scaling & Vectorization
def scale_feature_subsets(
    subsets: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, StandardScaler]]:
    """Apply Z-score standardization (StandardScaler) independently to each subset."""
    scaled_subsets: Dict[str, pd.DataFrame] = {}
    scalers: Dict[str, StandardScaler] = {}

    for engine_name, subset_df in subsets.items():
        scaler = StandardScaler()
        scaled_array = scaler.fit_transform(subset_df.values)
        scaled_subsets[engine_name] = pd.DataFrame(
            scaled_array,
            index=subset_df.index,
            columns=subset_df.columns,
        )
        scalers[engine_name] = scaler

    return scaled_subsets, scalers


# Phase F: Similarity Matrix Generation
def compute_similarity_matrices(
    scaled_subsets: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """Compute pairwise Cosine Similarity matrices as DataFrames for all three engines."""
    sim_matrices: Dict[str, pd.DataFrame] = {}
    for engine_name, scaled_df in scaled_subsets.items():
        sim_array = cosine_similarity(scaled_df.values)
        sim_matrices[engine_name] = pd.DataFrame(
            sim_array,
            index=scaled_df.index,
            columns=scaled_df.index,
        )
    return sim_matrices


@dataclass
class RecommendationResponse:
    """Structured result returned by the recommendation engine."""

    status: str  # "ok" or "not_found"
    query: Union[str, List[str]]
    resolved_items: List[str]
    engine: str
    recommendations: pd.DataFrame
    suggestions: List[str]
    message: str


class VegetableRecommender:
    """Tripartite Content-Based Vegetable Recommender (Macro, Micro, Holistic lenses)."""

    VALID_ENGINES = ("macro", "micro", "holistic")

    def __init__(self, csv_path: Union[str, Path] = "vegetables.csv", deduplicate: bool = True):
        self.csv_path = Path(csv_path)
        self.raw_df = load_raw_data(self.csv_path)
        self.assessment = assess_raw_data(self.raw_df)
        self.cleaned_df, self.preprocessing_report = preprocess_data(
            self.raw_df, deduplicate=deduplicate
        )
        self.subsets = create_nutritional_subsets(self.cleaned_df)
        self.scaled_subsets, self.scalers = scale_feature_subsets(self.subsets)
        self.similarity_matrices = compute_similarity_matrices(self.scaled_subsets)
        self._lower_name_map: Dict[str, str] = {
            name.lower(): name for name in self.cleaned_df.index
        }

    def search_vegetables(self, query: str, max_results: int = 10) -> List[str]:
        """Find matching vegetable names by case-insensitive substring or fuzzy match."""
        q = query.strip().lower()
        if not q:
            return []
        substring_matches = [
            name for name in self.cleaned_df.index if q in name.lower()
        ]
        if substring_matches:
            return substring_matches[:max_results]
        return difflib.get_close_matches(
            query.strip(), self.cleaned_df.index.tolist(), n=max_results, cutoff=0.45
        )

    def resolve_name(self, query: str) -> Optional[str]:
        """Resolve exact or case-insensitive vegetable name; returns None if not found."""
        cleaned_query = query.strip()
        if cleaned_query in self.cleaned_df.index:
            return cleaned_query
        return self._lower_name_map.get(cleaned_query.lower())

    def recommend_vegetables_based_on_liking(
        self,
        liked_vegetables: Union[str, Sequence[str]],
        engine: str = "holistic",
        top_n: int = 5,
    ) -> RecommendationResponse:
        """Recommend top-N similar vegetables using single-item lookup or multi-item user profile.

        Args:
            liked_vegetables: Single vegetable name or list of liked vegetable names.
            engine: 'macro' (Engine 1), 'micro' (Engine 2), or 'holistic' (Engine 3).
            top_n: Number of recommendations to return.
        """
        engine_key = engine.lower().strip()
        if engine_key not in self.VALID_ENGINES:
            raise ValueError(
                f"Invalid engine '{engine}'. Choose from {self.VALID_ENGINES}."
            )
        if top_n < 1:
            raise ValueError("top_n must be >= 1.")

        is_single = isinstance(liked_vegetables, str)
        raw_items = [liked_vegetables] if is_single else list(liked_vegetables)
        if not raw_items:
            return RecommendationResponse(
                status="not_found",
                query=liked_vegetables if is_single else raw_items,
                resolved_items=[],
                engine=engine_key,
                recommendations=pd.DataFrame(columns=["vegetable", "similarity_score"]),
                suggestions=[],
                message="No vegetable names provided.",
            )

        resolved: List[str] = []
        missing: List[str] = []
        suggestions_map: Dict[str, List[str]] = {}
        for item in raw_items:
            match = self.resolve_name(item)
            if match is None:
                missing.append(item)
                suggestions_map[item] = self.search_vegetables(item, max_results=5)
            elif match not in resolved:
                resolved.append(match)

        if missing:
            flat_suggestions = []
            for m in missing:
                for cand in suggestions_map[m]:
                    if cand not in flat_suggestions:
                        flat_suggestions.append(cand)
            hint = (
                f" Did you mean: {', '.join(flat_suggestions[:5])}?"
                if flat_suggestions
                else " No close vegetable names found in dataset."
            )
            return RecommendationResponse(
                status="not_found",
                query=liked_vegetables if is_single else raw_items,
                resolved_items=resolved,
                engine=engine_key,
                recommendations=pd.DataFrame(columns=["vegetable", "similarity_score"]),
                suggestions=flat_suggestions,
                message=f"Vegetable(s) not found: {', '.join(missing)}.{hint}",
            )

        # Single-item query uses pre-calculated similarity matrix directly;
        # Multi-item query builds a Content-Based User Profile vector (mean of liked item vectors)
        if len(resolved) == 1:
            target = resolved[0]
            sim_series = self.similarity_matrices[engine_key][target].drop(index=target)
        else:
            scaled_df = self.scaled_subsets[engine_key]
            user_profile_vec = scaled_df.loc[resolved].mean(axis=0).values.reshape(1, -1)
            candidate_df = scaled_df.drop(index=resolved)
            sims = cosine_similarity(user_profile_vec, candidate_df.values)[0]
            sim_series = pd.Series(sims, index=candidate_df.index)

        top_series = sim_series.sort_values(ascending=False).head(top_n)
        rec_df = self._format_recommendations(top_series, engine_key)
        return RecommendationResponse(
            status="ok",
            query=liked_vegetables if is_single else raw_items,
            resolved_items=resolved,
            engine=engine_key,
            recommendations=rec_df,
            suggestions=[],
            message=f"Found top {len(rec_df)} recommendations via '{engine_key}' engine.",
        )

    def compare_all_engines(
        self,
        liked_vegetables: Union[str, Sequence[str]],
        top_n: int = 5,
    ) -> Dict[str, RecommendationResponse]:
        """Run all three engines (macro, micro, holistic) for a given query."""
        return {
            eng: self.recommend_vegetables_based_on_liking(
                liked_vegetables, engine=eng, top_n=top_n
            )
            for eng in self.VALID_ENGINES
        }

    def _format_recommendations(
        self, top_series: pd.Series, engine_key: str
    ) -> pd.DataFrame:
        """Attach key nutritional context columns to ranked recommendation results."""
        context_cols = (
            ["energy_kcal", "protein (g)", "carbohydrates (g)", "total fat (g)", "water (g)"]
            if engine_key == "macro"
            else (
                ["vitamin A (IU)", "vitamin C (mg)", "potassium (mg)", "calcium (mg)", "iron (mg)"]
                if engine_key == "micro"
                else ["energy_kcal", "protein (g)", "carbohydrates (g)", "vitamin A (IU)", "vitamin C (mg)"]
            )
        )
        rows = []
        for rank, (veg_name, score) in enumerate(top_series.items(), start=1):
            row = {
                "rank": rank,
                "vegetable": veg_name,
                "similarity_score": round(float(score), 4),
            }
            for col in context_cols:
                row[col] = float(self.cleaned_df.loc[veg_name, col])
            rows.append(row)
        return pd.DataFrame(rows)


def recommend_vegetables_based_on_liking(
    liked_vegetables: Union[str, Sequence[str]],
    engine: str = "holistic",
    top_n: int = 5,
    recommender: Optional[VegetableRecommender] = None,
    csv_path: Union[str, Path] = "vegetables.csv",
) -> RecommendationResponse:
    """Module-level convenience wrapper matching the project's utility function name."""
    rec = recommender if recommender is not None else VegetableRecommender(csv_path=csv_path)
    return rec.recommend_vegetables_based_on_liking(
        liked_vegetables=liked_vegetables,
        engine=engine,
        top_n=top_n,
    )

