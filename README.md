# 🧹 Task 6: Data Cleaning & Preprocessing
### AI & ML Internship — EduTech Solutions

---

## 📌 Objective
Build a complete end-to-end preprocessing pipeline on the Telecom Customer Churn dataset — handling duplicates, missing values, outliers, encoding, transformation, and scaling — to produce a production-ready dataset for ML models.

---

## 📂 Repository Structure
```
├── data_cleaning_preprocessing.py    ← Main Python script (full pipeline)
├── telecom_churn_raw.csv             ← Original raw dataset (with noise)
├── telecom_churn_preprocessed.csv    ← Final cleaned & processed dataset
├── preprocessing_pipeline.png        ← 9-panel visualization dashboard
├── Task-6-Documentation.pdf          ← Full report with interview Q&A
└── README.md                         ← This file
```

---

## 📊 Dataset — Telecom Customer Churn
- **1030 rows** (including ~3% duplicates), **14 features**
- Intentional issues: ~10% missing values, outliers, mixed categorical/numerical types
- Target: `Churn` — whether a customer left the service

---

## 🛠️ Tools & Libraries
| Tool | Purpose |
|------|---------|
| Pandas / NumPy | Data manipulation |
| Scikit-learn | KNNImputer, StandardScaler |
| SciPy | Z-score calculation |
| Seaborn / Matplotlib | Visualizations |

---

## 🔄 Pipeline Steps

### Step 1 — Load & Inspect
- Shape: (1030, 14) | Missing: ~300 values | Duplicates: 30
- Checked dtypes, statistics, and null distributions

### Step 2 — Remove Duplicates
```python
df.drop_duplicates(inplace=True)   # 1030 → 1000 rows
```

### Step 3 — KNN Imputation (Missing Values)
```python
knn_imputer = KNNImputer(n_neighbors=5)
df[num_cols] = knn_imputer.fit_transform(df[num_cols])
```
- ~100 nulls per numerical column filled
- **Why KNN over mean?** KNN finds similar rows and imputes based on feature correlations — more realistic than a global mean

### Step 4 — Outlier Detection & Treatment
| Feature | IQR Outliers | Z-score Outliers | Treatment |
|---------|-------------|-----------------|-----------|
| MonthlyCharges | 20 | 8 | Winsorized |
| TotalCharges | 17 | 11 | Winsorized |

- **IQR Method**: Bounds = Q1 − 1.5×IQR, Q3 + 1.5×IQR
- **Treatment**: Capping (Winsorization) — preserves all rows

### Step 5 — Categorical Encoding
- **Label Encoding** → binary features: gender, Partner, Dependents, PhoneService, PaperlessBilling, Churn
- **One-Hot Encoding** (drop_first=True) → InternetService, Contract, PaymentMethod
- `drop_first=True` avoids the **Dummy Variable Trap**

### Step 6 — Log Transform (Skewed Features)
- `TotalCharges`: skewness reduced from **0.725 → near-zero** using `np.log1p()`
- `log1p()` handles zero values safely

### Step 7 — Feature Scaling
```python
scaler = StandardScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])
```
- Mean ≈ 0, Std ≈ 1 after scaling
- **Why StandardScaler over MinMax?** Dataset contains outliers; Z-score is more robust

### Step 8 — Final Output
| Property | Value |
|---------|-------|
| Original shape | (1030, 14) |
| Final shape | (1000, 18) |
| Missing values | 0 |
| Duplicates | 0 |

---

## 📸 Visualization Dashboard
![Preprocessing Pipeline](preprocessing_pipeline.png)

---

## 💡 Interview Q&A

**Normalization vs Standardization?**
Normalization (MinMax) scales to [0,1]; Standardization (Z-score) centers at mean=0, std=1. Use Standardization when outliers are present; Normalization when bounded range is needed (neural networks, KNN).

**KNN Imputer vs Mean Imputation?**
Mean imputation replaces all missing values with the same global average — ignoring feature relationships. KNN Imputer finds the k most similar rows and uses their values, preserving correlations. Use KNN when features are correlated and sample size is moderate.

**Dummy Variable Trap?**
With k categories, OHE creates k redundant columns (one is predictable from others = perfect multicollinearity). Solved by `drop_first=True` — keeps only k-1 columns.

**How to handle outliers?**
Detect: IQR method or Z-score (|z|>3). Treat by: (1) Capping/Winsorization, (2) Removal, (3) Log transform, (4) Robust scalers. Choice depends on domain context.

**Feature Engineering vs Feature Preprocessing?**
Preprocessing = cleaning and preparing existing features (imputation, scaling, encoding). Engineering = creating NEW features from existing ones (e.g., tenure_log, interaction terms, domain-derived features).

---

## ▶️ How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy
python data_cleaning_preprocessing.py
```

---
*EduTech Solutions — AI & ML Internship | Task 6*
