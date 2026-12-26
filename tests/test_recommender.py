"""Automated validation and unit tests for the Vegetable Recommender system."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recommender import (
    HOLISTIC_FEATURES,
    MACRO_FEATURES,
    MICRO_FEATURES,
    VegetableRecommender,
    extract_energy_kcal,
    recommend_vegetables_based_on_liking,
)

CSV_PATH = Path(__file__).resolve().parent.parent / "vegetables.csv"


class TestVegetableRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rec = VegetableRecommender(csv_path=CSV_PATH)

    def test_phase_b_assessment(self) -> None:
        self.assertEqual(self.rec.assessment["shape"], (96, 22))
        self.assertEqual(self.rec.assessment["exact_duplicate_rows"], 2)
        self.assertIn("energy (kcal/kJ)", self.rec.assessment["string_numeric_columns"])

    def test_phase_c_preprocessing(self) -> None:
        self.assertEqual(extract_energy_kcal("22/92"), 22.0)
        self.assertEqual(extract_energy_kcal("116/ 487"), 116.0)
        self.assertTrue(np.isnan(extract_energy_kcal("-")))

        rep = self.rec.preprocessing_report
        self.assertEqual(rep["rows_raw"], 96)
        self.assertEqual(rep["rows_after_dedup"], 94)
        self.assertEqual(rep["remaining_nulls"], 0)
        self.assertTrue(rep["all_float64"])
        self.assertEqual(self.rec.cleaned_df.shape, (94, 21))

    def test_phase_d_strategic_grouping(self) -> None:
        self.assertEqual(len(MACRO_FEATURES), 7)
        self.assertEqual(len(MICRO_FEATURES), 14)
        self.assertEqual(len(HOLISTIC_FEATURES), 21)
        self.assertEqual(set(MACRO_FEATURES).intersection(set(MICRO_FEATURES)), set())
        self.assertEqual(self.rec.subsets["macro"].shape, (94, 7))
        self.assertEqual(self.rec.subsets["micro"].shape, (94, 14))
        self.assertEqual(self.rec.subsets["holistic"].shape, (94, 21))

    def test_phase_e_standard_scaling(self) -> None:
        for eng in self.rec.VALID_ENGINES:
            scaled = self.rec.scaled_subsets[eng]
            self.assertLess(float(np.abs(scaled.mean()).max()), 1e-12)
            self.assertLess(float(np.abs(scaled.std(ddof=0) - 1.0).max()), 1e-12)

    def test_phase_f_similarity_matrices(self) -> None:
        for eng in self.rec.VALID_ENGINES:
            sim = self.rec.similarity_matrices[eng]
            self.assertEqual(sim.shape, (94, 94))
            self.assertLess(float(np.abs(np.diag(sim.values) - 1.0).max()), 1e-12)
            self.assertLess(float(np.abs(sim.values - sim.values.T).max()), 1e-12)
            self.assertLessEqual(float(sim.values.max()), 1.0 + 1e-12)
            self.assertGreaterEqual(float(sim.values.min()), -1.0 - 1e-12)

    def test_phase_g_single_item_recommendations(self) -> None:
        queries = [
            ("Beet greens, raw", "macro"),
            ("Tomatoes, red, ripe, raw", "micro"),
            ("Peppers, sweet, red, raw", "holistic"),
            ("Lettuce, cos or romaine, raw", "holistic"),
        ]
        for veg, engine in queries:
            res = recommend_vegetables_based_on_liking(
                veg, engine=engine, top_n=5, recommender=self.rec
            )
            self.assertEqual(res.status, "ok")
            self.assertEqual(len(res.recommendations), 5)
            self.assertNotIn(veg, res.recommendations["vegetable"].tolist())
            scores = res.recommendations["similarity_score"].tolist()
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_phase_g_missing_and_partial_queries_graceful(self) -> None:
        for partial in ("Peppers", "Lettuce"):
            res = self.rec.recommend_vegetables_based_on_liking(partial, engine="holistic", top_n=5)
            self.assertEqual(res.status, "not_found")
            self.assertTrue(len(res.suggestions) > 0)
            self.assertTrue(res.recommendations.empty)

        res_unknown = self.rec.recommend_vegetables_based_on_liking(
            "Chocolate Cake", engine="macro", top_n=5
        )
        self.assertEqual(res_unknown.status, "not_found")
        self.assertTrue(res_unknown.recommendations.empty)

    def test_phase_g_multi_item_user_profile_recommendations(self) -> None:
        liked = ["Spinach, raw", "Kale, raw"]
        res = self.rec.recommend_vegetables_based_on_liking(liked, engine="micro", top_n=5)
        self.assertEqual(res.status, "ok")
        self.assertEqual(len(res.recommendations), 5)
        for item in liked:
            self.assertNotIn(item, res.recommendations["vegetable"].tolist())

    def test_case_insensitive_resolution_and_invalid_engine(self) -> None:
        res = self.rec.recommend_vegetables_based_on_liking(
            "spinach, raw", engine="holistic", top_n=3
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.resolved_items, ["Spinach, raw"])

        with self.assertRaises(ValueError):
            self.rec.recommend_vegetables_based_on_liking("Spinach, raw", engine="unknown")


if __name__ == "__main__":
    unittest.main()
