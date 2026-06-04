# ============================================================
# Task 6: Data Cleaning & Preprocessing
# AI & ML Internship – EduTech Solutions
# Dataset: Telecom Customer Churn
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

NAVY   = '#0D2B55'
ORANGE = '#E87722'
GREEN  = '#2ecc71'
RED    = '#e74c3c'
PURPLE = '#8e44ad'

print("=" * 65)
print("  TASK 6: DATA CLEANING & PREPROCESSING PIPELINE")
print("  Dataset: Telecom Customer Churn")
print("=" * 65)

# ─────────────────────────────────────────────────────────────
# STEP 1 – LOAD & INITIAL INSPECTION
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("STEP 1: LOAD DATASET & INITIAL INSPECTION")
print("─" * 65)

df = pd.read_csv('telecom_churn_raw.csv')
df_original = df.copy()

print(f"\n{'Shape':<30}: {df.shape}")
print(f"\nColumn Data Types:\n{df.dtypes.to_string()}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nBasic Statistics:\n{df.describe().round(2)}")

# Missing value report
miss = df.isnull().sum()
miss_pct = (miss / len(df) * 100).round(2)
miss_report = pd.DataFrame({'Missing Count': miss, 'Missing %': miss_pct})
miss_report = miss_report[miss_report['Missing Count'] > 0]
print(f"\nMissing Value Report:\n{miss_report}")

# Duplicate report
n_dups = df.duplicated().sum()
print(f"\nDuplicate rows: {n_dups}")

# ─────────────────────────────────────────────────────────────
# STEP 2 – REMOVE DUPLICATES
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("STEP 2: REMOVE DUPLICATES")
print("─" * 65)

df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"Rows before: {len(df_original)} → After removing {n_dups} duplicates: {len(df)}")

# ─────────────────────────────────────────────────────────────
# STEP 3 – HANDLE MISSING DATA (KNN IMPUTER)
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("STEP 3: HANDLE MISSING DATA — KNN IMPUTER")
print("─" * 65)

num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

print(f"\nMissing before KNN imputation:")
print(df[num_cols].isnull().sum().to_string())

# KNN Imputer: uses k=5 nearest neighbours to fill missing values
# Better than mean imputation as it considers feature correlations
knn_imputer = KNNImputer(n_neighbors=5)
df[num_cols] = knn_imputer.fit_transform(df[num_cols])
df[num_cols] = df[num_cols].round(2)

print(f"\nMissing after KNN imputation: {df[num_cols].isnull().sum().sum()}")
print("✅ KNN Imputer used — preserves feature correlations unlike mean/median imputation.")
print("   Why KNN over mean? Mean imputation ignores relationships between features.")
print("   KNN finds similar rows and uses their values → more realistic fill.")

# ─────────────────────────────────────────────────────────────
# STEP 4 – OUTLIER DETECTION & TREATMENT
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("STEP 4: OUTLIER DETECTION & TREATMENT (IQR + Z-Score)")
print("─" * 65)

outlier_summary = {}

for col in num_cols:
    # IQR Method
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    iqr_mask = (df[col] < lower) | (df[col] > upper)

    # Z-Score Method
    z_scores = np.abs(stats.zscore(df[col].dropna()))
    z_mask = pd.Series(False, index=df.index)
    z_mask.iloc[df[col].dropna().index] = z_scores > 3

    n_iqr = iqr_mask.sum()
    n_z   = z_mask.sum()
    outlier_summary[col] = {'IQR outliers': n_iqr, 'Z-score outliers': n_z,
                             'lower_bound': round(lower,2), 'upper_bound': round(upper,2)}

    # Treatment: Cap (Winsorize) at IQR bounds
    df[col] = df[col].clip(lower=lower, upper=upper)
    print(f"\n  {col}:")
    print(f"    IQR bounds  : [{lower:.2f}, {upper:.2f}]")
    print(f"    IQR outliers: {n_iqr}  |  Z-score outliers: {n_z}")
    print(f"    Treatment   : Winsorized (capped at IQR bounds)")

print("\n✅ Outliers capped using IQR Winsorization — preserves row count, removes extremes.")

# ─────────────────────────────────────────────────────────────
# STEP 5 – ENCODE CATEGORICAL VARIABLES
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("STEP 5: ENCODE CATEGORICAL VARIABLES")
print("─" * 65)

# Drop ID column — not useful for modelling
df.drop(columns=['customerID'], inplace=True)

# Binary columns → Label Encode (0/1)
binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService',
               'PaperlessBilling', 'Churn']
le = LabelEncoder()
for col in binary_cols:
    df[col] = le.fit_transform(df[col])
    print(f"  Label Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Multi-class nominal → One-Hot Encode (drop_first to avoid dummy trap)
ohe_cols = ['InternetService', 'Contract', 'PaymentMethod']
df = pd.get_dummies(df, columns=ohe_cols, drop_first=True, dtype=int)
new_cols = [c for c in df.columns if any(c.startswith(o+'_') for o in ohe_cols)]
print(f"\n  One-Hot Encoded {ohe_cols}")
print(f"  New OHE columns: {new_cols}")
print(f"\n  ✅ drop_first=True avoids Dummy Variable Trap (multicollinearity)")
print(f"  DataFrame shape after encoding: {df.shape}")

# ─────────────────────────────────────────────────────────────
# STEP 6 – LOG TRANSFORM (SKEWED FEATURES)
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("STEP 6: LOG TRANSFORM FOR SKEWED FEATURES")
print("─" * 65)

skew_before = {}
skew_after  = {}

for col in ['TotalCharges', 'tenure']:
    sk = df[col].skew()
    skew_before[col] = round(sk, 3)
    if abs(sk) > 0.5:
        df[f'{col}_log'] = np.log1p(df[col])   # log1p handles zero safely
        skew_after[col]  = round(df[f'{col}_log'].skew(), 3)
        print(f"  {col}: skew before={sk:.3f} → after log1p={skew_after[col]:.3f}  ✅")
    else:
        skew_after[col] = sk
        print(f"  {col}: skew={sk:.3f} — not highly skewed, no transform needed")

# ─────────────────────────────────────────────────────────────
# STEP 7 – FEATURE SCALING
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("STEP 7: FEATURE SCALING (StandardScaler)")
print("─" * 65)

# Scale all numerical columns (exclude binary/OHE and target)
scale_cols = ['tenure', 'MonthlyCharges', 'TotalCharges',
              'TotalCharges_log', 'tenure_log']
scale_cols = [c for c in scale_cols if c in df.columns]

scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[scale_cols] = scaler.fit_transform(df[scale_cols])
df_scaled[scale_cols] = df_scaled[scale_cols].round(4)

print(f"\n  StandardScaler applied to: {scale_cols}")
print(f"  Post-scaling stats (mean≈0, std≈1):")
print(df_scaled[scale_cols].describe().round(3).to_string())
print("\n  ✅ StandardScaler chosen — dataset has outliers; Z-score more robust than MinMax.")

# ─────────────────────────────────────────────────────────────
# STEP 8 – FINALIZE & SAVE
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("STEP 8: FINALIZE PREPROCESSED DATASET")
print("─" * 65)

# Reorder: target (Churn) last
cols = [c for c in df_scaled.columns if c != 'Churn'] + ['Churn']
df_final = df_scaled[cols]

df_final.to_csv('telecom_churn_preprocessed.csv', index=False)
print(f"\n  Original shape : {df_original.shape}")
print(f"  Final shape    : {df_final.shape}")
print(f"  Saved          : telecom_churn_preprocessed.csv")
print(f"  Missing values : {df_final.isnull().sum().sum()}")
print(f"  Duplicates     : {df_final.duplicated().sum()}")

# ─────────────────────────────────────────────────────────────
# STEP 9 – VISUALIZATIONS
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("STEP 9: GENERATING VISUALIZATIONS")
print("─" * 65)

fig = plt.figure(figsize=(20, 16))
fig.suptitle("Task 6 — Data Cleaning & Preprocessing Pipeline\nTelecom Customer Churn Dataset",
             fontsize=15, fontweight='bold', y=1.01)

# ── 1. Missing Value Heatmap ──
ax1 = fig.add_subplot(3, 3, 1)
miss_matrix = df_original[['tenure','MonthlyCharges','TotalCharges']].isnull()
sns.heatmap(miss_matrix.T, cbar=False, cmap=['#ecf0f1', RED],
            yticklabels=True, ax=ax1)
ax1.set_title("Missing Value Map\n(Red = Missing)", fontweight='bold', fontsize=10)
ax1.set_xlabel("Row Index"); ax1.tick_params(axis='x', labelsize=6)

# ── 2. Missing % Bar ──
ax2 = fig.add_subplot(3, 3, 2)
miss_pct_vals = (df_original[['tenure','MonthlyCharges','TotalCharges']].isnull().sum()
                 / len(df_original) * 100)
bars = ax2.bar(miss_pct_vals.index, miss_pct_vals.values,
               color=[NAVY, ORANGE, RED], edgecolor='white')
ax2.set_title("Missing Value %\n(Before Imputation)", fontweight='bold', fontsize=10)
ax2.set_ylabel("Missing %")
for b, v in zip(bars, miss_pct_vals):
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.2, f'{v:.1f}%',
             ha='center', fontsize=10, fontweight='bold')

# ── 3. Outlier Boxplot (before vs after) ──
ax3 = fig.add_subplot(3, 3, 3)
data_plot = pd.DataFrame({
    'MonthlyCharges\n(Before)': df_original['MonthlyCharges'].dropna(),
})
ax3b = ax3.twinx()
bp1 = ax3.boxplot(df_original['MonthlyCharges'].dropna(), positions=[1],
                  widths=0.5, patch_artist=True,
                  boxprops=dict(facecolor=RED, alpha=0.6),
                  medianprops=dict(color='white', linewidth=2))
bp2 = ax3b.boxplot(df['MonthlyCharges'], positions=[2],
                   widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor=GREEN, alpha=0.6),
                   medianprops=dict(color='white', linewidth=2))
ax3.set_xticks([1, 2])
ax3.set_xticklabels(['Before\n(outliers)', 'After\n(capped)'])
ax3.set_title("Outlier Treatment\nMonthlyCharges", fontweight='bold', fontsize=10)
ax3.set_ylabel("Before", color=RED); ax3b.set_ylabel("After", color=GREEN)

# ── 4. Distribution: Before Scaling ──
ax4 = fig.add_subplot(3, 3, 4)
ax4.hist(df['MonthlyCharges'], bins=40, color=NAVY, edgecolor='white', alpha=0.8)
ax4.set_title("MonthlyCharges\nBefore Scaling", fontweight='bold', fontsize=10)
ax4.set_xlabel("Value"); ax4.set_ylabel("Frequency")

# ── 5. Distribution: After Scaling ──
ax5 = fig.add_subplot(3, 3, 5)
ax5.hist(df_scaled['MonthlyCharges'], bins=40, color=ORANGE, edgecolor='white', alpha=0.8)
ax5.set_title("MonthlyCharges\nAfter StandardScaler", fontweight='bold', fontsize=10)
ax5.set_xlabel("Standardized Value"); ax5.set_ylabel("Frequency")

# ── 6. Log Transform: TotalCharges ──
ax6 = fig.add_subplot(3, 3, 6)
ax6.hist(df['TotalCharges'], bins=40, color=PURPLE, edgecolor='white', alpha=0.6,
         label=f'Original (skew={skew_before["TotalCharges"]})')
if 'TotalCharges_log' in df.columns:
    ax6b = ax6.twinx()
    ax6b.hist(df['TotalCharges_log'], bins=40, color=GREEN, edgecolor='white', alpha=0.5,
              label=f'Log (skew={skew_after["TotalCharges"]})')
    ax6b.set_ylabel("Log Frequency", color=GREEN)
ax6.set_title("Log Transform\nTotalCharges", fontweight='bold', fontsize=10)
ax6.set_xlabel("Value")
ax6.legend(loc='upper left', fontsize=8)

# ── 7. Churn Distribution ──
ax7 = fig.add_subplot(3, 3, 7)
churn_counts = df_final['Churn'].value_counts()
ax7.pie(churn_counts.values, labels=['No Churn','Churn'],
        colors=[NAVY, ORANGE], autopct='%1.1f%%', startangle=90,
        wedgeprops={'edgecolor':'white','linewidth':2})
ax7.set_title("Target: Churn Distribution", fontweight='bold', fontsize=10)

# ── 8. Correlation Heatmap ──
ax8 = fig.add_subplot(3, 3, 8)
corr_cols = ['tenure','MonthlyCharges','TotalCharges','SeniorCitizen','Churn']
corr_cols = [c for c in corr_cols if c in df_final.columns]
corr_matrix = df_final[corr_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            ax=ax8, linewidths=0.5, annot_kws={'size':8},
            center=0, vmin=-1, vmax=1)
ax8.set_title("Correlation Heatmap\n(Numerical Features)", fontweight='bold', fontsize=10)
ax8.tick_params(axis='x', rotation=30, labelsize=8)
ax8.tick_params(axis='y', rotation=0,  labelsize=8)

# ── 9. Pipeline Summary ──
ax9 = fig.add_subplot(3, 3, 9)
ax9.axis('off')
steps = [
    ("1. Load & Inspect",    f"{df_original.shape[0]} rows, {df_original.shape[1]} cols"),
    ("2. Remove Duplicates", f"{n_dups} rows removed"),
    ("3. KNN Imputation",    f"{df_original.isnull().sum().sum()} nulls filled"),
    ("4. Outlier Capping",   "IQR Winsorization"),
    ("5. Label Encoding",    f"{len(binary_cols)} binary cols"),
    ("6. One-Hot Encoding",  f"{len(ohe_cols)} nominal cols"),
    ("7. Log Transform",     "TotalCharges, tenure"),
    ("8. StandardScaler",    f"{len(scale_cols)} numerical cols"),
    ("Final Output",         f"{df_final.shape[0]} rows × {df_final.shape[1]} cols"),
]
y_pos = 0.97
ax9.text(0.5, y_pos, "PIPELINE SUMMARY", ha='center', va='top',
         fontsize=11, fontweight='bold', color=NAVY,
         transform=ax9.transAxes)
for i, (step, detail) in enumerate(steps):
    step_color   = NAVY    if "Final" in step else '#555555'
    detail_color = GREEN   if "Final" in step else '#888888'
    ax9.text(0.05, y_pos - 0.10*(i+1), f"✔ {step}", fontsize=9,
             fontweight='bold', color=step_color,
             transform=ax9.transAxes)
    ax9.text(0.55, y_pos - 0.10*(i+1), detail, fontsize=9,
             color=detail_color,
             transform=ax9.transAxes)

plt.tight_layout()
plt.savefig("preprocessing_pipeline.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: preprocessing_pipeline.png")

# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────
print(f"""
{'=' * 65}
FINAL SUMMARY
{'=' * 65}
Dataset         : Telecom Customer Churn
Original shape  : {df_original.shape}
Final shape     : {df_final.shape}

Steps completed:
  ✅ Duplicates removed       : {n_dups}
  ✅ Missing values imputed   : KNN (k=5)
  ✅ Outliers treated         : IQR Winsorization
  ✅ Binary cols encoded      : Label Encoding ({len(binary_cols)} cols)
  ✅ Nominal cols encoded     : One-Hot (drop_first) ({len(ohe_cols)} cols)
  ✅ Skewed features          : Log1p transform
  ✅ Numerical features scaled: StandardScaler
  ✅ Final CSV saved          : telecom_churn_preprocessed.csv

{'=' * 65}
✅ Task 6 Complete!
""")
