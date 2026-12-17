# E-Commerce Customer RFM Analysis: Dataset Exploration & Preprocessing

**Internship Task 1 — SWYNEX Technologies**  
Preparing the UCI **Online Retail II** transactional dataset (1.07M+ rows across 2009–2011) for unsupervised customer segmentation (RFM Clustering).

## Key Highlights
- **Raw Dataset:** 1,067,371 transaction rows across 8 columns (`2009-12-01` to `2011-12-09`).
- **Clean Dataset:** 776,577 verified product transactions (`72.76%` retention, **0 missing values**).
- **Model-Ready Output:** 5,852 unique customer profiles engineered with RFM + behavioral features, categorical encoding, log transformation, and standardization.

## Data Cleaning Pipeline
| Step | Action Taken | Rows Remaining |
| :--- | :--- | ---: |
| 0 | Raw Online Retail II dataset | 1,067,371 |
| 1 | Dropped missing `Customer ID` (22.77%) | 824,364 |
| 2 | Removed exact duplicate rows | 797,885 |
| 3 | Filtered cancelled invoices (`Invoice` starting with `C`) | 779,495 |
| 4 | Kept strictly positive `Quantity > 0` and `Price > 0` | 779,425 |
| 5 | Removed non-product administrative codes (`POST`, `M`, `BANK CHARGES`, `ADJUST`, `TEST001`, etc.) | **776,577** |

## Feature Engineering & Preprocessing
1. **Customer-Level Aggregation (5,852 customers):** Engineered `Recency`, `Frequency`, `Monetary`, `TotalItems`, `UniqueProducts`, and `AvgOrderValue`.
2. **Categorical Encoding:** Consolidated 40+ highly imbalanced countries (91.15% UK) into 3 market tiers (`UK`: 5,334 | `Major_EU`: 330 | `Other`: 188) and applied One-Hot Encoding.
3. **Skewness Normalization & Scaling:** Applied `np.log1p` followed by `StandardScaler`, dramatically normalizing heavy right-skewness before distance-based clustering:
   - `AvgOrderValue`: **53.38 → 0.06**
   - `Monetary`: **25.33 → 0.27**
   - `TotalItems`: **21.82 → 0.06**
   - `Frequency`: **12.04 → 1.00**
4. **Outlier Discovery:** Flagged extreme wholesale anomalies (e.g., `Customer ID 12346`, scaled `AvgOrderValue` = `6.21σ`) for targeted handling prior to K-Means clustering.

## Visuals
- `01_cleaning_funnel.png` — Transaction retention audit funnel
- `02_monthly_revenue_trend.png` — Two-year monthly revenue seasonality
- `03_skewness_transformation.png` — Before vs. After `log1p` + `StandardScaler` distributions
- `04_correlation_and_outliers.png` — Correlation matrix & Z-score outlier inspection
