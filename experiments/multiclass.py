"""Multiclass (Normal + 9 attack families) on the official split (setup A).

Pilot result: macro-F1 about 0.50, DoS recall about 11%. Tested here, 3 seeds:
  weighted     XGBoost with balanced per-sample class weights (as pilot/pilot.py)
  weighted+cs  same model, then per-class probability scaling: each class's
               probability is multiplied by a weight chosen on held-out validation
               rows (coordinate search, 2 passes) to maximize validation macro-F1
Output: experiments/multiclass_results.json
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import ROOT, load_setup_a, log, make_xgb, save_json  # noqa: E402

SEEDS = [0, 1, 2]
GRID = np.exp(np.linspace(np.log(0.2), np.log(5), 15))

d = load_setup_a()
classes = sorted(set(d["cat_train"]))
idx = {c: i for i, c in enumerate(classes)}
y_tr = np.array([idx[c] for c in d["cat_train"]])
y_te = np.array([idx[c] for c in d["cat_test"]])
rng = np.random.default_rng(42)
val = np.zeros(len(y_tr), bool)
val[rng.choice(len(y_tr), size=int(0.15 * len(y_tr)), replace=False)] = True
X_fit, y_fit = d["X_train"][~val], y_tr[~val]
X_val, y_val = d["X_train"][val], y_tr[val]
log(f"classes {classes}; fit rows {len(y_fit):,}, validation rows {len(y_val):,}")


def macro_f1(y, p, w):
    return f1_score(y, (p * w).argmax(1), average="macro")


def fit_scaling(p_val):
    w = np.ones(len(classes))
    best = macro_f1(y_val, p_val, w)
    for _ in range(2):
        for c in range(len(classes)):
            for g in GRID:
                trial = w.copy()
                trial[c] = g
                f = macro_f1(y_val, p_val, trial)
                if f > best:
                    best, w = f, trial
    return w, best


def report(y, pred):
    return {"macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
            "per_class_recall": {c: round(float(r), 4) for c, r in
                                 zip(classes, recall_score(y, pred, average=None, labels=range(len(classes))))},
            "confusion_matrix": confusion_matrix(y, pred, labels=range(len(classes))).tolist()}


runs = []
for seed in SEEDS:
    m = make_xgb(seed, 300, objective="multi:softprob").fit(
        X_fit, y_fit, sample_weight=compute_sample_weight("balanced", y_fit))
    p_val, p_te = m.predict_proba(X_val), m.predict_proba(d["X_test"])
    w, f_val = fit_scaling(p_val)
    r = {"weighted": report(y_te, p_te.argmax(1)), "weighted+cs": report(y_te, (p_te * w).argmax(1)),
         "class_scales": {c: round(float(v), 3) for c, v in zip(classes, w)},
         "val_macro_f1": {"weighted": round(float(macro_f1(y_val, p_val, np.ones(len(classes)))), 4),
                          "weighted+cs": round(float(f_val), 4)}}
    runs.append(r)
    log(f"seed {seed}: test macro-F1 weighted {r['weighted']['macro_f1']:.3f}, "
        f"+class scaling {r['weighted+cs']['macro_f1']:.3f} (val {r['val_macro_f1']})")

summary = {}
for model in ["weighted", "weighted+cs"]:
    f1s = [r[model]["macro_f1"] for r in runs]
    summary[model] = {"macro_f1": {"mean": round(float(np.mean(f1s)), 4), "std": round(float(np.std(f1s)), 4)},
                      "per_class_recall_mean": {c: round(float(np.mean([r[model]["per_class_recall"][c] for r in runs])), 4)
                                                for c in classes}}
    log(f"{model}: macro-F1 {summary[model]['macro_f1']}, per-class recall {summary[model]['per_class_recall_mean']}")
save_json(ROOT / "experiments" / "multiclass_results.json",
          {"classes": classes, "seeds": SEEDS, "summary": summary, "per_seed": runs})
