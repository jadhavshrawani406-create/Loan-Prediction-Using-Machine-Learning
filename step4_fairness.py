"""
STEP 4 - Fairness audit + mitigation
Run:  python src/step4_fairness.py

We compare three versions of the chosen model, using out-of-fold predictions on all 614
labelled rows (bigger sample than the 123-row hold-out, so the group numbers are less noisy):

  A  uses Gender and Married as input features        (what a careless project would do)
  B  drops them                                       (= the model we ship)
  C  drops them AND trains with 'reweighing' by Gender (Kamiran & Calders pre-processing)

Metrics per group
  predicted approval rate  (a.k.a. selection rate)   -> demographic parity
  TPR = share of truly-approved applicants the model approves -> equal opportunity
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import (MODEL_DIR, RANDOM_STATE, REPORT_DIR, build_pipeline, candidate_models,
                    load_train, oof_proba, reweighing_weights, split_xy)

meta = json.loads((MODEL_DIR / "meta.json").read_text())
thr, name = meta["threshold"], meta["model"]
X, y = split_xy(load_train())
rng = np.random.default_rng(RANDOM_STATE)


def make(use_sensitive):
    return lambda: build_pipeline(candidate_models()[name], use_sensitive=use_sensitive)


variants = {
    "A: with Gender+Married": oof_proba(make(True), X, y),
    "B: without (shipped model)": oof_proba(make(False), X, y),
    "C: without + reweighing": oof_proba(
        make(False), X, y, weight_fn=lambda Xt, yt: reweighing_weights(Xt["Gender"], yt)),
}


def group_table(proba, attr):
    valid = X[attr].notna().values
    pred = (proba >= thr).astype(int)
    rows = []
    for g in sorted(X.loc[valid, attr].unique()):
        m = (X[attr] == g).values
        rows.append({
            "attribute": attr, "group": g, "n": int(m.sum()),
            "actual_approval_rate": y[m].mean(),
            "predicted_approval_rate": pred[m].mean(),
            "TPR": pred[m & (y.values == 1)].mean(),
            "FPR": pred[m & (y.values == 0)].mean(),
        })
    return pd.DataFrame(rows)


REFERENCE = {"Gender": ("Male", "Female"), "Married": ("Yes", "No")}


def gap_with_ci(proba, attr, n_boot=500):
    """Signed approval-rate difference (first - second group in REFERENCE) with a bootstrap
    95 % interval. Small groups are noisy, so always look at the interval, not just the number."""
    a, b = REFERENCE[attr]
    keep = np.where(X[attr].isin([a, b]).values)[0]
    g = X[attr].values[keep]
    pred = (proba >= thr).astype(int)[keep]

    def diff(idx):
        return pred[idx][g[idx] == a].mean() - pred[idx][g[idx] == b].mean()

    point = diff(np.arange(len(keep)))
    boots = [diff(rng.integers(0, len(keep), len(keep))) for _ in range(n_boot)]
    return point, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


detail, summary = [], []
for vname, proba in variants.items():
    for attr in ("Gender", "Married"):
        t = group_table(proba, attr)
        detail.append(t.assign(variant=vname))
        sel = t["predicted_approval_rate"]
        gap, lo, hi = gap_with_ci(proba, attr)
        summary.append({
            "variant": vname, "attribute": attr,
            "approval_rate_diff": gap, "diff_definition": " - ".join(REFERENCE[attr]),
            "diff_95%_CI": f"[{lo:.3f}, {hi:.3f}]",
            "disparate_impact_ratio": sel.min() / sel.max(),
            "TPR_gap": t["TPR"].max() - t["TPR"].min(),
            "overall_AUC": roc_auc_score(y, proba),
            "overall_accuracy": ((proba >= thr).astype(int) == y.values).mean(),
        })

detail = pd.concat(detail).round(3)
summary = pd.DataFrame(summary).round(3)
detail.to_csv(REPORT_DIR / "fairness_by_group.csv", index=False)
summary.to_csv(REPORT_DIR / "fairness_summary.csv", index=False)

print("Group-level results (variant B = shipped model):")
print(detail[detail.variant.str.startswith("B")].drop(columns="variant").to_string(index=False), "\n")
print("Summary across variants:")
print(summary.to_string(index=False), "\n")
print("How to read: disparate_impact_ratio = lowest group approval rate / highest "
      "(a common rule of thumb flags values below 0.80).\n"
      "If the 95 % CI of approval_rate_diff includes 0, the difference could be sampling noise.")

# %% Figure: predicted approval rate per group and variant
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, attr in zip(axes, ("Gender", "Married")):
    piv = detail[detail.attribute == attr].pivot(index="group", columns="variant",
                                                 values="predicted_approval_rate")
    piv.plot.bar(ax=ax, rot=0)
    ax.set_title(f"Predicted approval rate by {attr}"); ax.set_xlabel(""); ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(REPORT_DIR / "fairness_selection_rates.png", dpi=150); plt.close()
print(f"Saved fairness tables + figure to {REPORT_DIR}")
