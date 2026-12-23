"""
STEP 1 - Exploratory Data Analysis
Run:  python src/step1_eda.py
Output: reports/eda/*.png  +  a printed summary you can paste into your report.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from common import REPORT_DIR, TARGET, load_test, load_train

OUT = REPORT_DIR / "eda"
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

df = load_train()
test = load_test()
df["Approved"] = (df[TARGET] == "Y").astype(int)

# %% 1. Basic facts
print(f"train.csv: {df.shape[0]} rows x {df.shape[1] - 1} columns | test.csv: {test.shape[0]} rows (no labels)")
print(f"Approval rate in train: {df['Approved'].mean():.1%}  (class imbalance is mild)\n")
print("Missing values (train):")
print(df.isna().sum()[lambda s: s > 0].sort_values(ascending=False), "\n")

# %% 2. Missing values + class balance
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
miss = df.drop(columns="Approved").isna().sum()
miss[miss > 0].sort_values().plot.barh(ax=ax[0], color="#c0504d")
ax[0].set_title("Missing values per column")
df[TARGET].value_counts().plot.bar(ax=ax[1], color=["#4f81bd", "#c0504d"], rot=0)
ax[1].set_title("Loan_Status balance (Y = approved)")
plt.tight_layout(); plt.savefig(OUT / "01_missing_and_balance.png", dpi=150); plt.close()

# %% 3. Approval rate by category
cats = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, c in zip(axes.ravel(), cats):
    rates = df.groupby(c)["Approved"].mean().sort_values()
    rates.plot.barh(ax=ax, color="#4f81bd")
    ax.set_title(f"Approval rate by {c}"); ax.set_xlim(0, 1); ax.set_ylabel("")
plt.tight_layout(); plt.savefig(OUT / "02_approval_by_category.png", dpi=150); plt.close()

# %% 4. Credit history - by far the strongest signal in this dataset
print("Approval rate by Credit_History:")
print(df.groupby(df["Credit_History"].fillna(-1))["Approved"].agg(["mean", "count"]).round(3), "\n")
fig, ax = plt.subplots(figsize=(5, 4))
df.groupby(df["Credit_History"].map({0.0: "0 (bad)", 1.0: "1 (good)"}).fillna("Missing"))["Approved"] \
  .mean().plot.bar(ax=ax, color="#9bbb59", rot=0)
ax.set_title("Approval rate by Credit_History"); ax.set_ylim(0, 1)
plt.tight_layout(); plt.savefig(OUT / "03_credit_history.png", dpi=150); plt.close()

# %% 5. Skewed numeric features -> why we log-transform
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for j, c in enumerate(["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]):
    sns.histplot(df[c].dropna(), bins=40, ax=axes[0, j], color="#4f81bd")
    axes[0, j].set_title(f"{c} (raw, skewed)")
    sns.histplot(np.log1p(df[c].dropna()), bins=40, ax=axes[1, j], color="#9bbb59")
    axes[1, j].set_title(f"log1p({c})")
plt.tight_layout(); plt.savefig(OUT / "04_skew_and_log.png", dpi=150); plt.close()

# %% 6. Correlation heat-map
num = df[["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
          "Credit_History", "Approved"]]
plt.figure(figsize=(6.5, 5))
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Correlation matrix"); plt.tight_layout()
plt.savefig(OUT / "05_correlation.png", dpi=150); plt.close()

print(f"Figures saved to {OUT}")
