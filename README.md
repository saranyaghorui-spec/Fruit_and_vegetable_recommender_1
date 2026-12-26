# Vegetable Recommender — Content-Based Filtering

A **Nutrient-Specific Vegetable Recommendation System** built with **Unsupervised Learning** and **Content-Based Filtering**. The system quantifies nutritional similarity across **94 unique vegetables** (from **96 raw entries**) and **21 nutritional dimensions** using three specialized analytical lenses: **Macronutrient (Engine 1)**, **Micronutrient (Engine 2)**, and **Holistic (Engine 3)**.

> **Implementation Style Note**: Per the project scope (*"Content Based and Collaborative filtering, 1 per implementation style is fine"*), this implementation uses **Content-Based Filtering** because the dataset (`vegetables.csv`) provides rich item-level nutritional attributes without a user-item historical rating matrix required for Collaborative Filtering.

---

## 1. Problem Definition

Consumers and dietitians often need practical nutritional substitutes—for example, replacing `"Beet greens, raw"` with a vegetable matching its macronutrient energy profile, or substituting `"Tomatoes, red, ripe, raw"` with an item offering a similar vitamin and mineral profile. This project solves that gap with a mathematical similarity framework that:
1. Cleans and standardizes raw nutritional composition data into uniform numerical vectors.
2. Segments features into **Macronutrients** and **Micronutrients**.
3. Computes pairwise **Cosine Similarity** matrices and supports both **single-item lookup** and **multi-item user-profile matching** via `recommend_vegetables_based_on_liking`.

---

## 2. Dataset Used

- **File**: [`vegetables.csv`](vegetables.csv)
- **Raw Dimensions**: **96 rows × 22 columns** (`name` + 21 nutritional attributes)
- **Unique Items After Deduplication**: **94 unique vegetables** (raw, cooked, baked, and stewed preparations; includes legumes/nuts like chickpeas, lentils, soybeans, and dry-roasted peanuts as provided in the dataset)

### Schema & Column Breakdown (21 Nutritional Dimensions)

| Category | Count | Columns in Cleaned Dataset |
| :--- | :---: | :--- |
| **Macronutrients & Energy** | 7 | `energy_kcal` (isolated from `energy (kcal/kJ)`), `water (g)`, `protein (g)`, `total fat (g)`, `carbohydrates (g)`, `fiber (g)`, `sugars (g)` |
| **Minerals** | 6 | `calcium (mg)`, `iron (mg)`, `magnessium (mg)`, `phosphorus (mg)`, `potassium (mg)`, `sodium (g)` |
| **Vitamins** | 8 | `vitamin A (IU)`, `vitamin C (mg)`, `vitamin B1 (mg)`, `vitamin B2 (mg)`, `viatmin B3 (mg)`, `vitamin B5 (mg)`, `vitamin B6 (mg)`, `vitamin E (mg)` |

*(Note: Source column spellings `magnessium (mg)` and `viatmin B3 (mg)` and unit label `sodium (g)`—whose numerical values follow milligram scale `0–455`—are preserved from [`vegetables.csv`](vegetables.csv) for exact schema traceability.)*

---

## 3. Tech Stack & Architecture

- **Language**: Python `3.12.10`
- **Data Manipulation**: Pandas `3.1.0`, NumPy `2.5.4`
- **Mathematical Modeling**: Scikit-Learn `1.9.1` (`StandardScaler`, `cosine_similarity`)
- **Visualization**: Matplotlib `3.11.2`, Seaborn `0.13.2`

### Pipeline Phases (A–G)
1. **Phase A — Environment Setup**: Load core scientific computing libraries and [`vegetables.csv`](vegetables.csv).
2. **Phase B — Initial Assessment**: Inspect schema with `df.info()`, identify non-numeric string columns (`energy (kcal/kJ)`, `fiber (g)`, `sugars (g)`, `vitamin E (mg)`), `"-"` missing-value tokens, and exact duplicates.
3. **Phase C — Data Preprocessing**:
   - Split dual `energy (kcal/kJ)` strings (including whitespace variants like `"116/ 487"`) to isolate `energy_kcal` as `float64`.
   - Clean non-numeric tokens (`"-"`) and cast all 21 nutritional columns to `float64`.
   - Deduplicate 2 exact duplicate entries (`Celery, raw` and `Celery, cooked`), reducing `96 -> 94` unique items.
   - Apply **Median Imputation** (`fiber (g)`: `2.2`, `sugars (g)`: `1.97`, `vitamin E (mg)`: `0.365`), achieving `0` remaining nulls.
4. **Phase D — Strategic Grouping**: Partition the 21 features into disjoint `macro` (`7` features) and `micro` (`14` features) sets, and combine them into `holistic` (`21` features).
5. **Phase E — Scaling & Vectorization**: Apply Z-score standardization ($z = \frac{x - \mu}{\sigma}$) via `StandardScaler` independently to each engine's feature subset.
6. **Phase F — Similarity Matrix Generation**: Compute three `94 × 94` Cosine Similarity DataFrames (`macro`, `micro`, `holistic`).
7. **Phase G — System Validation & Content-Based Profile Matching**:
   - **Single-Item Query**: Looks up pre-computed cosine similarity scores for a liked vegetable and returns Top-N matches (excluding the query item).
   - **User Profile Query (Multi-Item)**: Averages the Z-score normalized feature vectors of multiple liked vegetables to create a **User Profile Vector**, then computes cosine similarity against all remaining candidates.
   - **Missing/Partial Query Handling**: Performs case-insensitive resolution and falls back to substring/fuzzy suggestions (`difflib`) when an item is absent or ambiguous (e.g., `"Peppers"`, `"Lettuce"`).

---

## 4. Training / Fitting Data Report

Because Content-Based Filtering with `StandardScaler` and `cosine_similarity` is an **unsupervised instance-based model**, there is no supervised train/test label split. Instead, the **fitting ("training") corpus** consists of all **94 deduplicated, imputed vegetable feature vectors** (`94 × 21`), on which each engine's `StandardScaler` parameters ($\mu, \sigma$) are fitted.

### 4.1 Raw Data Audit & Cleaning Summary

| Metric | Value | Details |
| :--- | :---: | :--- |
| Raw dataset shape | `(96, 22)` | 96 rows, `name` + 21 nutritional columns |
| Exact duplicate rows removed | `2` | `Celery, raw` (rows 13 & 71), `Celery, cooked` (rows 14 & 72) |
| Cleaned fitting matrix shape | `(94, 21)` | 94 unique vegetables, all `float64` |
| Dual-format string column split | `1` | `energy (kcal/kJ)` -> `energy_kcal` |
| Missing `"-"` tokens imputed (Median) | `25` cells total | `fiber (g)`: 1 (`median = 2.2`), `sugars (g)`: 12 (`median = 1.97`), `vitamin E (mg)`: 12 (`median = 0.365`) |
| Null values after preprocessing | `0` | Verified across all 21 dimensions |

### 4.2 Fitted Corpus Descriptive Statistics (`n = 94`)

Generated from [`reports/descriptive_stats.csv`](reports/descriptive_stats.csv):

| Feature | Mean | Std Dev | Min | Median | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `energy_kcal` | 51.2021 | 67.1872 | 13.000 | 30.0000 | 585.000 |
| `water (g)` | 86.1436 | 12.7396 | 1.550 | 90.8200 | 95.640 |
| `protein (g)` | 2.7027 | 3.3267 | 0.650 | 1.7050 | 23.680 |
| `total fat (g)` | 0.9722 | 5.1690 | 0.060 | 0.2200 | 49.660 |
| `carbohydrates (g)` | 10.0841 | 10.9662 | 2.180 | 6.5700 | 90.200 |
| `fiber (g)` | 2.8471 | 2.1173 | 0.500 | 2.2000 | 10.500 |
| `sugars (g)` | 2.3009 | 1.5620 | 0.250 | 1.9700 | 7.960 |
| `calcium (mg)` | 46.2447 | 38.3999 | 3.000 | 35.5000 | 187.000 |
| `iron (mg)` | 1.0723 | 0.9076 | 0.170 | 0.7600 | 5.140 |
| `magnessium (mg)` | 29.4787 | 26.6929 | 7.000 | 20.0000 | 176.000 |
| `phosphorus (mg)` | 57.3511 | 51.3675 | 15.000 | 40.0000 | 358.000 |
| `potassium (mg)` | 307.7340 | 141.3448 | 87.000 | 280.0000 | 909.000 |
| `sodium (g)` | 36.2021 | 63.6091 | 0.000 | 16.0000 | 455.000 |
| `vitamin A (IU)` | 2791.2553 | 4313.2252 | 0.000 | 644.5000 | 17033.000 |
| `vitamin C (mg)` | 26.6457 | 34.4329 | 0.000 | 13.3500 | 183.500 |
| `vitamin B1 (mg)` | 0.0829 | 0.0657 | 0.010 | 0.0605 | 0.438 |
| `vitamin B2 (mg)` | 0.0855 | 0.1049 | 0.017 | 0.0610 | 0.900 |
| `viatmin B3 (mg)` | 0.7495 | 1.3886 | 0.024 | 0.5085 | 13.525 |
| `vitamin B5 (mg)` | 0.2541 | 0.2072 | 0.036 | 0.2020 | 1.395 |
| `vitamin B6 (mg)` | 0.1576 | 0.1315 | 0.020 | 0.1390 | 1.235 |
| `vitamin E (mg)` | 0.6941 | 0.9502 | 0.000 | 0.3650 | 6.930 |

### 4.3 Scaling & Similarity Matrix Invariants

| Engine | Subset Shape | Max $\|\mu_{\text{scaled}}\|$ | Max $\|\sigma_{\text{scaled}} - 1\|$ | Matrix Shape | Max Diagonal Error | Max Asymmetry | Min Similarity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Macro** | `(94, 7)` | `1.32e-15` | `2.22e-16` | `(94, 94)` | `4.44e-16` | `0.00e+00` | `-0.9822` |
| **Micro** | `(94, 14)` | `2.55e-16` | `2.22e-16` | `(94, 94)` | `4.44e-16` | `0.00e+00` | `-0.8722` |
| **Holistic** | `(94, 21)` | `1.32e-15` | `2.22e-16` | `(94, 94)` | `6.66e-16` | `0.00e+00` | `-0.7686` |

### 4.4 Notable Outliers Observed (`|z| > 4.0`)

- **`Peanuts, dry-roasted`**: Extreme calorie/fat/mineral density (`total fat = 49.66 g`, `z = +9.47`; `vitamin B3 = 13.525 mg`, `z = +9.25`; `energy_kcal = 585.0`, `z = +7.99`; `water = 1.55 g`, `z = -6.68`).
- **`Garlic, raw`**: `vitamin B6 = 1.235 mg` (`z = +8.24`).
- **`Chard, swiss, raw`**: `vitamin B2 = 0.9 mg` (`z = +7.80`).
- **`Celeriac, raw`**: `carbohydrates = 90.2 g` (`z = +7.34`) despite `water = 88.0 g` (a clear source typo in the raw CSV, preserved faithfully and flagged below in the Decision-Making Report).
- **`Tomatoes, red, ripe, stewed`**: `sodium = 455.0` (`z = +6.62`).
- **`Peppers, sweet, yellow, raw`**: `vitamin C = 183.5 mg` (`z = +4.58`).

![Nutritional Distributions](reports/figures/01_nutritional_distributions.png)
![21-Feature Correlation Matrix](reports/figures/02_feature_correlation_heatmap.png)

---

## 5. Test & Validation Report

### 5.1 Automated Unit & Integration Tests
Command executed: `python -m unittest discover -s tests -v` (covering [`tests/test_recommender.py`](tests/test_recommender.py) and [`tests/test_app.py`](tests/test_app.py))
- **Unit & App Module Result**: All tests pass (covering assessment, kcal/numeric parsing, imputation, grouping, scaling invariants, similarity matrix properties, single-item queries, multi-item user profiles, case-insensitive lookup, graceful missing-item handling, and Streamlit data/model loaders).
- **Streamlit UI Verification**: Verified via `streamlit.testing.v1.AppTest` (`3` interactive tabs, `6` rendered tables, partial-query warning suggestions, `0` exceptions and `0` deprecation warnings).

### 5.2 Unsupervised Validation Benchmark: Raw ↔ Prepared Pair Retrieval
To evaluate recommendation quality quantitatively without supervised labels, we identified **30 vegetable pairs** appearing in both raw and prepared (`cooked`, `baked`, or `stewed`) forms (`60` directional queries total) and tested how accurately each engine retrieves the counterpart:

| Engine | Hit@1 | Hit@3 | Hit@5 | MRR | Mean Rank | Median Rank | Mean Pair Similarity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Engine 1: Macro** | 0.2167 | 0.3167 | 0.4500 | 0.3224 | 15.35 | 7.0 | 0.7505 |
| **Engine 2: Micro** | 0.7000 | 0.7667 | 0.8000 | 0.7627 | 4.55 | 1.0 | 0.8291 |
| **Engine 3: Holistic** | **0.7500** | **0.8333** | **0.8500** | **0.8024** | 5.20 | **1.0** | 0.8011 |

![Validation Benchmark](reports/figures/04_validation_benchmark.png)
![Similarity Heatmaps Across Engines](reports/figures/03_similarity_heatmaps.png)

### 5.3 Sample Single-Item Recommendation Outputs (Top-5)

#### Query: `"Beet greens, raw"` across all 3 engines
- **Engine 1 (Macro)**:
  1. `Broccoli, cooked` (`0.9819`) — 35 kcal, 2.38g protein, 7.18g carbs
  2. `Endive, raw` (`0.9128`) — 17 kcal, 1.25g protein, 3.35g carbs
  3. `Beet greens, cooked` (`0.8972`) — 27 kcal, 2.57g protein, 5.46g carbs
  4. `Dandelion greens, cooked` (`0.8858`) — 33 kcal, 2.00g protein, 6.40g carbs
  5. `Broccoli raab or Broccoli rabe, raw` (`0.8585`) — 22 kcal, 3.17g protein, 2.85g carbs
- **Engine 2 (Micro)**:
  1. `Beet greens, cooked` (`0.9741`) — 7654 IU Vit A, 909 mg K, 114 mg Ca
  2. `Chard, swiss, cooked` (`0.8517`) — 6124 IU Vit A, 549 mg K, 2.26 mg Fe
  3. `Spinach, raw` (`0.8228`) — 9377 IU Vit A, 558 mg K, 2.71 mg Fe
  4. `Spinach, cooked` (`0.7396`) — 10481 IU Vit A, 466 mg K, 3.57 mg Fe
  5. `Dandelion greens, raw` (`0.6117`) — 10161 IU Vit A, 397 mg K, 3.10 mg Fe
- **Engine 3 (Holistic)**:
  1. `Beet greens, cooked` (`0.9664`), 2. `Chard, swiss, cooked` (`0.8405`), 3. `Spinach, raw` (`0.8177`), 4. `Spinach, cooked` (`0.7452`), 5. `Dandelion greens, raw` (`0.6200`)

#### Query: `"Tomatoes, red, ripe, raw"` across all 3 engines
- **Engine 1 (Macro)**: `Squash, summer, zucchini or courgette, includes skin, raw` (`0.9929`), `Celery, cooked` (`0.9863`), `Peppers, sweet, green, raw` (`0.9859`), `Cabbage, common, cooked` (`0.9777`), `Lettuce, iceberg (includes crisphead types), raw` (`0.9555`).
- **Engine 2 (Micro)**: `Lettuce, iceberg (includes crisphead types), raw` (`0.9302`), `Eggplant or Aubergine, cooked` (`0.9184`), `Onions, cooked` (`0.9079`), `Turnips or swede, cooked` (`0.9079`), `Onions, raw` (`0.9008`).
- **Engine 3 (Holistic)**: `Lettuce, iceberg (includes crisphead types), raw` (`0.9359`), `Turnips or swede, cooked` (`0.9132`), `Radishes, raw` (`0.8995`), `Cucumber, with peel, raw` (`0.8795`), `Squash, summer, zucchini or courgette, includes skin, raw` (`0.8749`).

#### Additional Holistic & Macro Validation Queries
- **`"Peppers, sweet, red, raw"` (Holistic)**: `Peppers, sweet, red, cooked` (`0.9406`), `Peppers, sweet, yellow, raw` (`0.8179`), `Peppers, sweet, green, cooked` (`0.7651`), `Peppers, sweet, green, raw` (`0.7447`), `Cabbage, red, raw` (`0.6572`).
- **`"Lettuce, cos or romaine, raw"` (Holistic)**: `Lettuce, green leaf, raw` (`0.9521`), `Lettuce, red leaf, raw` (`0.9352`), `Lettuce, butterhead, raw` (`0.8404`), `Pumpkin, cooked` (`0.8156`), `Pumpkin, raw` (`0.7348`).
- **`"Lentils, cooked"` (Macro)**: `Pinto beans, cooked` (`0.9724`), `Broadbeans, cooked` (`0.9717`), `French beans, cooked` (`0.9710`), `Navy beans, cooked` (`0.9652`), `Kidney beans, cooked` (`0.9394`).

### 5.4 Multi-Item User Profile Test Outputs
- **Liked `["Spinach, raw", "Kale, raw"]` (Micro)**: `Spinach, cooked` (`0.8183`), `Dandelion greens, raw` (`0.7654`), `Cress, garden, raw` (`0.7607`), `Beet greens, raw` (`0.6900`), `Beet greens, cooked` (`0.6482`).
- **Liked `["Kidney beans, cooked", "Lentils, cooked"]` (Macro)**: `Pinto beans, cooked` (`0.9906`), `Broadbeans, cooked` (`0.9848`), `Navy beans, cooked` (`0.9684`), `French beans, cooked` (`0.9468`), `Wasabi, root, raw` (`0.9159`).
- **Liked `["Peppers, sweet, red, raw", "Broccoli, raw"]` (Holistic)**: `Peppers, sweet, red, cooked` (`0.8479`), `Peppers, sweet, yellow, raw` (`0.8344`), `Broccoli, cooked` (`0.7316`), `Peppers, sweet, green, raw` (`0.6543`), `Brussels Sprouts, cooked` (`0.6367`).

### 5.5 Graceful Missing / Partial Query Handling
- Query `"Peppers"` -> `status = "not_found"`, suggests: `Peppers, sweet, green, raw`, `Peppers, sweet, green, cooked`, `Peppers, sweet, red, raw`, `Peppers, sweet, red, cooked`, `Peppers, sweet, yellow, raw`.
- Query `"Lettuce"` -> `status = "not_found"`, suggests: `Lettuce, butterhead, raw`, `Lettuce, cos or romaine, raw`, `Lettuce, green leaf, raw`, `Lettuce, iceberg (includes crisphead types), raw`, `Lettuce, red leaf, raw`.
- Query `"Avocado"` -> `status = "not_found"`, message: `"Vegetable(s) not found: Avocado. No close vegetable names found in dataset."`.

---

## 6. Decision-Making Report

| Decision Area | Choice Made | Rationale & Empirical Justification |
| :--- | :--- | :--- |
| **Recommendation Paradigm** | Content-Based Filtering (over Collaborative Filtering) | `vegetables.csv` contains 21 domain attributes per item and zero user-item interaction/rating logs; Content-Based Filtering directly models nutritional similarity with zero cold-start issues for items. |
| **Duplicate Handling** | Deduplicate exact duplicates (`96 -> 94`) | `Celery, raw` and `Celery, cooked` appeared twice identically (rows 13–14 and 71–72). Deduplicating prevents self-duplicates from consuming rank #1 in Top-N outputs and ensures unique DataFrame index lookup. |
| **Missing Value Strategy** | Median Imputation (`fiber`, `sugars`, `vitamin E`) | Nutritional columns are strongly right-skewed (`Peanuts` fat = 49.66 g vs median 0.22 g; `Carrots` Vit A = 17,033 IU vs median 644.5 IU). Median imputation prevents extreme outliers from inflating imputed values while retaining all 94 items (12 rows would be lost under row deletion). |
| **Feature Scaling** | `StandardScaler` (Z-score) independently per engine | Features span 6+ orders of magnitude (`vitamin A`: up to `17,033 IU` vs `vitamin B1`: `0.01–0.438 mg`). Without Z-score scaling, Vitamin A and Potassium would completely dominate Cosine Similarity. |
| **Similarity Metric** | Cosine Similarity | Measures directional proportionality of standardized nutritional profiles rather than pure Euclidean magnitude, matching foods with similar *relative* nutrient ratios even when overall nutrient density shifts slightly (e.g., raw vs cooked hydration). |
| **Tripartite Lens Split** | Separate `Macro` (7), `Micro` (14), and `Holistic` (21) engines | Empirical benchmark confirms distinct behavior: `Macro` achieves `0.2167` Hit@1 (because low-calorie vegetables cluster tightly in macro space), whereas `Micro` achieves `0.7000` Hit@1 and `Holistic` achieves `0.7500` Hit@1 (`0.8024` MRR). Separating the lenses lets users prioritize either calorie/macro swaps or vitamin/mineral equivalents without one masking the other. |
| **Raw Anomaly Retention** | Document `Celeriac, raw` (`90.2 g` carbs) & `Peanuts, dry-roasted` (`585 kcal`) without altering raw CSV | Preserves full dataset reproducibility against the user-provided CSV while explicitly surfacing anomalies in the data report (`pipeline_report.json`) for future curation. |
| **Query Resolution** | Case-insensitive exact lookup + substring/fuzzy suggestions | Prevents `KeyError` crashes on ambiguous queries (`"Peppers"`, `"Lettuce"`) and guides users to exact dataset entries. |

---

## 7. Project Structure & How to Run

```text
.
├── vegetables.csv                  # Source dataset (96 raw rows, 22 columns)
├── requirements.txt                # Pinned Python dependencies
├── recommender.py                  # Core pipeline, 3 similarity engines & recommend_vegetables_based_on_liking
├── app.py                          # Interactive Streamlit web dashboard
├── run_pipeline.py                 # End-to-end validation benchmark & chart generator
├── tests/
│   ├── test_recommender.py         # Automated unit & integration tests (9 tests)
│   └── test_app.py                 # Streamlit module smoke tests
├── reports/
│   ├── descriptive_stats.csv       # 21-feature descriptive statistics (n = 94)
│   ├── pipeline_report.json        # Full structured audit, df.info(), metrics, & query outputs
│   └── figures/                    # Generated Matplotlib/Seaborn PNG visualizations
└── README.md                       # Complete project, training/test data, and decision report
```

### Reproduce Results, Run Tests & Launch Streamlit App
```powershell
python -m unittest discover -s tests -v
python run_pipeline.py
streamlit run app.py
```

### Example Python Usage
```python
from recommender import VegetableRecommender, recommend_vegetables_based_on_liking

rec = VegetableRecommender("vegetables.csv")

# Single-item query with Macronutrient Lens
macro_res = recommend_vegetables_based_on_liking("Beet greens, raw", engine="macro", top_n=5, recommender=rec)
print(macro_res.recommendations)

# Multi-item User Profile query with Micronutrient Lens
profile_res = rec.recommend_vegetables_based_on_liking(["Spinach, raw", "Kale, raw"], engine="micro", top_n=5)
print(profile_res.recommendations)
```
