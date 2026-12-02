"""SHAP explanations for XGBoost on the time-based split, seed 0.

Usage:  python experiments/shap_analysis.py --setup B        (with TTL features)
        python experiments/shap_analysis.py --setup B_nottl  (without)

Answers two questions:
  1. Which features drive XGBoost's attack decisions?
  2. When the autoencoder's outputs are given to XGBoost as extra features
     (feature fusion), does XGBoost actually use them?
Uses the same rows and settings as experiments/final_run.py.
Outputs: figures/shap_{xgb,fused}_<setup>.png, experiments/shap_results_<setup>.json
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import shap
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import (ROOT, ae_feature_names, ae_outputs, load, log, make_xgb, save_json,  # noqa: E402
                    split_rows, train_ae)

ap = argparse.ArgumentParser()
ap.add_argument("--setup", choices=["B", "B_nottl"], default="B")
SETUP = ap.parse_args().setup

SEED, N_EXPLAIN = 0, 3000
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

d = load(SETUP)
X_tr, X_te, y_tr, y_te = d["X_train"], d["X_test"], d["y_train"], d["y_test"]
det, val, clf = split_rows(y_tr, det_rows=100_000)
ae = train_ae(X_tr[det], SEED, epochs=20, batch=512)
_, F_clf = ae_outputs(ae, X_tr[clf])
_, F_te = ae_outputs(ae, X_te)
names = d["features"]
fused_names = names + ae_feature_names(names)
log("autoencoder trained")

xgb_raw = make_xgb(SEED, 400).fit(X_tr[clf], y_tr[clf])
xgb_fused = make_xgb(SEED, 400).fit(np.hstack([X_tr[clf], F_clf]), y_tr[clf])
log("XGBoost models trained")

# explain a sample with equal numbers of normal and attack test flows
rng = np.random.default_rng(SEED)
sample = np.concatenate([rng.choice(np.where(y_te == c)[0], N_EXPLAIN // 2, replace=False) for c in (0, 1)])
results = {"n_explained": int(len(sample)), "sample": "equal numbers of normal and attack test flows"}


def explain(model, X, feat_names, tag, title):
    # Exact tree SHAP values computed by XGBoost itself (same algorithm as shap.TreeExplainer,
    # which cannot parse XGBoost 3.x models in shap 0.49). Last column is the bias term.
    sv = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    imp = np.abs(sv).mean(0)
    order = np.argsort(imp)[::-1]
    plt.figure()
    shap.summary_plot(sv, X, feature_names=feat_names, max_display=15, show=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIG / f"shap_{tag}_{SETUP}.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    log(f"saved figures/shap_{tag}_{SETUP}.png")
    return imp, [(feat_names[i], round(float(imp[i]), 4)) for i in order[:15]]


imp_raw, top_raw = explain(xgb_raw, X_te[sample], names, "xgb", f"XGBoost (raw features), setup {SETUP}")
results["xgb_top15_mean_abs_shap"] = top_raw

H = np.hstack([X_te[sample], F_te[sample]])
imp_f, top_f = explain(xgb_fused, H, fused_names, "fused", f"XGBoost + autoencoder features, setup {SETUP}")
is_ae = np.array([n.startswith("ae_") for n in fused_names])
results["fused_top15_mean_abs_shap"] = top_f
results["fused_ae_feature_share_of_total_abs_shap"] = round(float(imp_f[is_ae].sum() / imp_f.sum()), 4)
results["fused_ae_total_error_rank"] = int((imp_f > imp_f[fused_names.index("ae_err_total")]).sum() + 1)
results["fused_n_ae_features_in_top15"] = int(sum(n.startswith("ae_") for n, _ in top_f))
log(f"AE features carry {results['fused_ae_feature_share_of_total_abs_shap']:.1%} of total |SHAP| "
    f"in the fused model; total reconstruction error ranks #{results['fused_ae_total_error_rank']} "
    f"of {len(fused_names)}")
save_json(ROOT / "experiments" / f"shap_results_{SETUP}.json", results)
