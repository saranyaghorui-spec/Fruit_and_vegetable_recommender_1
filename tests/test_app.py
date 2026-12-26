"""Smoke tests for the Streamlit application module (app.py)."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402


class TestStreamlitAppModule(unittest.TestCase):
    def test_load_recommender_and_report(self) -> None:
        rec = app.load_recommender()
        self.assertEqual(rec.cleaned_df.shape, (94, 21))

        report = app.load_pipeline_report()
        self.assertIn("pair_evaluation", report)
        self.assertIn("holistic", report["pair_evaluation"])


if __name__ == "__main__":
    unittest.main()
