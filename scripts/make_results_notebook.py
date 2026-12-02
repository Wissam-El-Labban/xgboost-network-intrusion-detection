"""Builds notebooks/results.ipynb (tables and figures from the saved results). Rebuild after editing:

    .venv/bin/python scripts/make_results_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()})


md("""
# Results and figures

Loads the saved outputs of the final experiments (no retraining) and writes every figure to `figures/`.
Run the experiments first (see the README's run order).

**Setups.**
- **A:** official split.
- **A_clean:** A minus the test rows whose features also appear in the training file (25% of the test set).
- **B:** time-based split, January capture session → February session.
- **B_nottl:** B without the three TTL features, a known shortcut in UNSW-NB15.

**Threshold conventions.**
- *val*: thresholds chosen on held-out normal training flows, what a deployed system can do. Normal traffic shifts between training and test, so these miss the target false-alarm rate; the actual test rate is reported next to them.
- *oracle*: thresholds chosen on the normal test flows (the Phase 2 pilot convention). Every model is compared at exactly the same false-alarm rate.
""")

code("""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
EXP, FIG = ROOT / "experiments", ROOT / "figures"
FIG.mkdir(exist_ok=True)
SETUPS = ["A", "A_clean", "B", "B_nottl"]
R = {s: json.loads((EXP / f"results_{s}.json").read_text()) for s in SETUPS}
MC = {s: json.loads((EXP / f"multiclass_results_{s}.json").read_text()) for s in SETUPS}
SH = {s: json.loads((EXP / f"shap_results_{s}.json").read_text()) for s in ["B", "B_nottl"]}

# one fixed colour per model in every figure (validated reference palette, light mode;
# Logistic Regression, the 9th model, is a neutral grey)
COLOR = {"xgb": "#257de0", "ae": "#f47230", "xgb|ae": "#00b894", "xgb+ae_feat": "#f2a600",
         "mlp": "#ee7fac", "rf": "#008a17", "iforest": "#6a4ce2", "xgb|iforest": "#6a4ce2",
         "rf+ae_feat": "#ec4647", "logreg": "#8c8c8c"}
LABEL = {"xgb": "XGBoost", "ae": "Autoencoder", "xgb|ae@0.5": "XGBoost OR AE (50/50)",
         "xgb|ae@0.7": "XGBoost OR AE (70/30)", "xgb|ae@0.9": "XGBoost OR AE (90/10)",
         "xgb+ae_feat": "XGBoost + AE features", "mlp": "MLP", "iforest": "Isolation Forest",
         "xgb|iforest@0.5": "XGBoost OR IF (50/50)", "xgb|iforest@0.7": "XGBoost OR IF (70/30)",
         "xgb|iforest@0.9": "XGBoost OR IF (90/10)", "rf": "Random Forest",
         "rf+ae_feat": "Random Forest + AE features", "logreg": "Logistic Regression"}
color = lambda m: COLOR[m.split("@")[0]]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.size": 10, "axes.titlesize": 11, "axes.edgecolor": "#999999"})
def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    print("saved figures/" + name)
def fmt(v): return f"{v['mean']:.3f} ± {v['std']:.3f}"
print("A_clean removed:", R["A_clean"]["setup"]["removed_test_overlap"])
""")

md("## 1. Main table: recall at a fixed false-alarm rate (mean ± std over 3 seeds)")
code("""
MODELS = ["xgb", "rf", "logreg", "mlp", "xgb+ae_feat", "rf+ae_feat", "ae", "iforest",
          "xgb|ae@0.5", "xgb|ae@0.7", "xgb|ae@0.9", "xgb|iforest@0.5"]
rows = []
for s in SETUPS:
    for test, block in [("known", R[s]["known"]), ("unseen (avg of 4)", R[s]["unseen_average"])]:
        for m in MODELS:
            v = block[m]
            rows.append({"setup": s, "test": test, "model": LABEL[m],
                         "val recall@1%": fmt(v["val_recall@1pct"]), "val recall@5%": fmt(v["val_recall@5pct"]),
                         "actual test FA (1% | 5%)": f"{v['val_fa@1pct']['mean']:.3f} | {v['val_fa@5pct']['mean']:.3f}",
                         "oracle recall@1%": fmt(v["oracle_recall@1pct"]), "oracle recall@5%": fmt(v["oracle_recall@5pct"])})
main_table = pd.DataFrame(rows)
main_table.to_csv(FIG / "main_table.csv", index=False)
main_table
""")

md("""
## 2. Default 0.5 threshold: macro-F1, false alarms and confusion matrices (known attacks)

Phase 1's original target (binary macro-F1 ≥ 0.90) was set at this threshold. Phase 2 replaced it with recall at a fixed false-alarm rate, because the default threshold flags a large share of normal test flows.
""")
code("""
SUP = ["xgb", "rf", "logreg", "mlp", "xgb+ae_feat", "rf+ae_feat"]
rows = []
for s in SETUPS:
    for m in SUP:
        v = R[s]["default_threshold"][m]
        rows.append({"setup": s, "model": LABEL[m], "macro-F1": fmt(v["macro_f1"]), "accuracy": fmt(v["accuracy"]),
                     "attack recall": fmt(v["attack_recall"]), "false-alarm rate": fmt(v["false_alarm_rate"])})
default_table = pd.DataFrame(rows)
default_table.to_csv(FIG / "default_threshold_table.csv", index=False)
display(default_table)

for s in SETUPS:
    fig, axes = plt.subplots(1, len(SUP), figsize=(17, 3.2))
    for ax, m in zip(axes, SUP):
        v = R[s]["default_threshold"][m]
        cm = np.array([[v["tn"]["mean"], v["fp"]["mean"]], [v["fn"]["mean"], v["tp"]["mean"]]])
        rate = cm / cm.sum(1, keepdims=True)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for k in range(2):
                ax.text(k, i, f"{rate[i, k]:.1%}\\n({cm[i, k]:,.0f})", ha="center", va="center", fontsize=8,
                        color="white" if rate[i, k] > 0.5 else "#191919")
        ax.set_xticks([0, 1], ["normal", "attack"])
        ax.set_yticks([0, 1], ["normal", "attack"] if m == SUP[0] else ["", ""])
        ax.grid(False)
        ax.set(title=f"{LABEL[m]}\\nmacro-F1 {v['macro_f1']['mean']:.3f}", xlabel="Predicted",
               ylabel="True" if m == SUP[0] else None)
    fig.suptitle(f"Setup {s}: binary confusion matrices at the 0.5 threshold (mean over 3 seeds; rows sum to 100%)", y=1.08)
    save(fig, f"confusion_binary_{s}.png")
""")

md("## 3. ROC and precision-recall curves (seed 0, known attacks)")
code("""
CURVES = ["xgb", "rf", "logreg", "mlp", "xgb+ae_feat", "ae", "iforest"]
for setup in SETUPS:
    S = np.load(EXP / f"scores_{setup}.npz", allow_pickle=True)
    y = S["y_test"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for m in CURVES:
        fpr, tpr, _ = roc_curve(y, S[f"test_{m}"])
        axes[0].plot(fpr, tpr, lw=2, color=COLOR[m], label=f"{LABEL[m]} (AUC {R[setup]['auc'][m]['roc_auc']['mean']:.3f})")
        p, r, _ = precision_recall_curve(y, S[f"test_{m}"])
        axes[1].plot(r, p, lw=2, color=COLOR[m], label=f"{LABEL[m]} (AP {R[setup]['auc'][m]['pr_auc']['mean']:.3f})")
    axes[0].set(xscale="log", xlim=(1e-3, 1), xlabel="False-alarm rate (log scale)", ylabel="Attack recall", title="ROC")
    for x in (0.01, 0.05):
        axes[0].axvline(x, color="#999999", lw=0.8, ls="--")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    for a in axes:
        a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.suptitle(f"Setup {setup}: binary detection, all attack families known")
    save(fig, f"roc_pr_{setup}.png")
""")

md("## 4. Hard zero-day test: recall on unseen attack families (1% and 5% false alarms)")
code("""
FAMS = ["Generic", "Exploits", "DoS", "Fuzzers"]
ZMODELS = ["xgb", "rf", "logreg", "mlp", "xgb+ae_feat", "ae", "xgb|iforest@0.5", "xgb|ae@0.5", "xgb|ae@0.7"]
for s in SETUPS:
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), sharey=True)
    for r, b in enumerate(["1pct", "5pct"]):
        for c, conv in enumerate(["val", "oracle"]):
            ax = axes[r, c]
            groups = FAMS + ["Average"]
            w = 0.84 / len(ZMODELS)
            for i, m in enumerate(ZMODELS):
                vals = [R[s]["unseen"][f][m][f"{conv}_recall@{b}"] for f in FAMS] + [R[s]["unseen_average"][m][f"{conv}_recall@{b}"]]
                ax.bar(np.arange(len(groups)) + (i - len(ZMODELS) / 2 + 0.5) * w, [v["mean"] for v in vals], w * 0.9,
                       yerr=[v["std"] for v in vals], color=color(m), label=LABEL[m], error_kw={"lw": 0.8, "ecolor": "#555555"},
                       hatch="///" if m.endswith("@0.7") else None, edgecolor="white", linewidth=0)
            ax.set_xticks(range(len(groups)), [f"only {g}\\nknown" if g != "Average" else g for g in groups])
            ax.set(ylim=(0, 1), title=f"{conv} thresholds, {b[0]}% false-alarm budget",
                   ylabel="Recall on unseen families" if c == 0 else None)
    axes[0, 1].legend(frameon=False, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.suptitle(f"Setup {s}: supervised part trained on Normal + one family (mean ± std, 3 seeds)")
    fig.tight_layout()
    save(fig, f"zero_day_{s}.png")
""")

md("## 5. False-alarm budget split: how much of the budget XGBoost gets in the OR rule")
code("""
shares = [0.5, 0.7, 0.9]
fig, axes = plt.subplots(2, len(SETUPS), figsize=(19, 8))
for r, (conv, b) in enumerate([("val", "5pct"), ("oracle", "1pct")]):
    for ax, s in zip(axes[r], SETUPS):
        for test, block, ls in [("known families", R[s]["known"], "-"), ("unseen families (avg)", R[s]["unseen_average"], "--")]:
            for det in ["ae", "iforest"]:
                v = [block[f"xgb|{det}@{sh}"][f"{conv}_recall@{b}"]["mean"] for sh in shares]
                ax.plot(shares, v, ls, marker="o", ms=6, lw=2, color=COLOR[f"xgb|{det}"],
                        label=f"XGBoost OR {'AE' if det == 'ae' else 'IF'}, {test}")
            ax.axhline(block["xgb"][f"{conv}_recall@{b}"]["mean"], color=COLOR["xgb"], lw=1.2, ls=ls,
                       label=f"XGBoost alone, {test}")
        ax.set(xticks=shares, xticklabels=["50/50", "70/30", "90/10"], title=f"Setup {s}: {conv} thresholds, {b[0]}% budget",
               xlabel="Budget share XGBoost / detector" if r == 1 else None,
               ylabel=f"Recall @{b[0]}% FA" if s == SETUPS[0] else None)
axes[0, -1].legend(frameon=False, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
fig.tight_layout()
save(fig, "budget_split.png")
""")

md("## 6. Where do the OR rule's alarms come from? (5% budget, val thresholds)")
code("""
for setup in SETUPS:
    fig, ax = plt.subplots(figsize=(8, 4))
    groups = [("known", R[setup]["alarm_sources_known"])] + [(f"only {f}\\nknown", R[setup]["alarm_sources_unseen"][f]) for f in FAMS]
    src = [("xgb_only", "XGBoost only", COLOR["xgb"]), ("both", "Both", "#999999"), ("ae_only", "Autoencoder only", COLOR["ae"])]
    for j, (gname, block) in enumerate(groups):
        left = 0
        for key, lab, c in src:
            v = block["xgb|ae@0.5"][key]["mean"]
            ax.barh(j, v, left=left, color=c, edgecolor="white", linewidth=2, label=lab if j == 0 else None)
            if v > 0.06:
                ax.text(left + v / 2, j, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
            left += v
    ax.set_yticks(range(len(groups)), [g for g, _ in groups])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Share of caught attacks", title=f"Setup {setup}: XGBoost OR autoencoder (50/50), source of each caught attack")
    ax.legend(frameon=False, ncol=3, bbox_to_anchor=(0.5, -0.18), loc="upper center")
    ax.grid(axis="y", visible=False)
    save(fig, f"alarm_sources_{setup}.png")
""")

md("## 7. Per-family recall, all families known (5% false alarms, val thresholds)")
code("""
pf = {s: pd.DataFrame({LABEL[m]: {f: v["mean"] for f, v in R[s]["per_family_recall@5pct_val"][m].items()}
                       for m in ["xgb", "ae", "xgb|ae@0.5"]}) for s in SETUPS}
pd.concat(pf, axis=1).round(3)
""")

md("## 8. Multiclass: class weights, with and without per-class probability scaling")
code("""
display(pd.DataFrame({s: {m: fmt(MC[s]["summary"][m]["macro_f1"]) for m in ["weighted", "weighted+cs"]} for s in SETUPS})
        .rename(index={"weighted": "macro-F1, class weights", "weighted+cs": "macro-F1, + per-class scaling"}))
display(pd.DataFrame({s: MC[s]["summary"]["weighted"]["per_class_recall_mean"] for s in SETUPS})
        .round(3).rename_axis("per-class recall, class weights"))
display(pd.DataFrame({s: MC[s]["train_class_counts"] for s in SETUPS}).rename_axis("training rows per class"))
for s in SETUPS:
    classes = MC[s]["classes"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, m in zip(axes, ["weighted", "weighted+cs"]):
        cm = np.array(MC[s]["per_seed"][0][m]["confusion_matrix"], dtype=float)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for k in range(len(classes)):
                if cm[i, k] >= 0.05:
                    ax.text(k, i, f"{cm[i, k]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, k] > 0.5 else "#191919")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.grid(False)
        ax.set(xlabel="Predicted", ylabel="True" if m == "weighted" else None,
               title=f"{'Class weights' if m == 'weighted' else 'Class weights + per-class scaling'} "
                     f"(macro-F1 {MC[s]['per_seed'][0][m]['macro_f1']:.3f})")
    fig.suptitle(f"Multiclass confusion matrices, setup {s}, seed 0 (rows normalized to recall)")
    save(fig, f"multiclass_confusion_{s}.png")
""")

md("## 9. SHAP summary (time-based split, with and without TTL)")
code("""
for s in ["B", "B_nottl"]:
    print(f"--- setup {s}")
    print("Top features, XGBoost raw:", SH[s]["xgb_top15_mean_abs_shap"][:8])
    print("AE features' share of total |SHAP| in the fused model:", SH[s]["fused_ae_feature_share_of_total_abs_shap"])
    print("Rank of total reconstruction error in the fused model:", SH[s]["fused_ae_total_error_rank"])
    display(Image(FIG / f"shap_xgb_{s}.png")); display(Image(FIG / f"shap_fused_{s}.png"))
""")

md("## 10. Training and prediction time (CPU, seconds, mean over seeds)")
code("""
pd.DataFrame({s: {k: v["mean"] for k, v in R[s]["times_seconds"].items()} for s in SETUPS}).round(2)
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = [line + "\n" for line in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
out = ROOT / "notebooks" / "results.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
