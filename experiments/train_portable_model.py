"""Train and persist the portable-feature detector for the live lab (setup B_portable, seed 0).

Saves experiments/portable_model.pkl with everything lab_score.py needs to put raw pcap flows in
the same space as the UNSW-NB15 training data and score them:
  * xgb            XGBoost on the portable inputs
  * xgb_ae         XGBoost on inputs + autoencoder features (the "xgb+ae_feat" model)
  * ae_state       autoencoder weights (+ input width) to rebuild it
  * encoding       num_cols, category vocabularies, mu, sd (from load_setup_b)
  * features       final encoded column order
  * val_scores     held-out-normal scores for xgb and ae -> reproduce any val threshold / OR rule
  * thresholds     precomputed val thresholds (xgb, ae, OR at shares 0.5/0.7/0.9) at 1% and 5%

Usage:  python experiments/train_portable_model.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import (ROOT, ae_outputs, load_setup_b, log, make_xgb, or_thresholds,  # noqa: E402
                    PORTABLE, split_rows, threshold, train_ae)

SEED = 0
BUDGETS = [0.01, 0.05]
SHARES = [0.5, 0.7, 0.9]

d = load_setup_b(drop_ttl=True, features=PORTABLE)
X_tr, y_tr = d["X_train"], d["y_train"]
det, val, clf = split_rows(y_tr, det_rows=100_000)
val_normal = val & (y_tr == 0)
log(f"B_portable: {X_tr.shape[1]} features; detector {det.sum():,}, clf {clf.sum():,}, val-normal {val_normal.sum():,}")

# autoencoder on normal det rows, same hyperparameters as setup B
ae = train_ae(X_tr[det], SEED, epochs=20, batch=512)
_, F_clf = ae_outputs(ae, X_tr[clf])
s_ae_val, F_val = ae_outputs(ae, X_tr[val_normal])

# supervised models
xgb = make_xgb(SEED, 400).fit(X_tr[clf], y_tr[clf])
Hc = np.hstack([X_tr[clf], F_clf])
Hv = np.hstack([X_tr[val_normal], F_val])
xgb_ae = make_xgb(SEED, 400).fit(Hc, y_tr[clf])

s_xgb_val = xgb.predict_proba(X_tr[val_normal])[:, 1]
s_xgbae_val = xgb_ae.predict_proba(Hv)[:, 1]

# precompute val thresholds (what a deployment calibrates on held-out normal training data)
thr = {}
for b in BUDGETS:
    tag = f"{int(b * 100)}pct"
    thr[f"xgb@{tag}"] = threshold(s_xgb_val, b)
    thr[f"ae@{tag}"] = threshold(s_ae_val, b)
    thr[f"xgb_ae@{tag}"] = threshold(s_xgbae_val, b)
    for sh in SHARES:
        ta, tb = or_thresholds(s_xgb_val, s_ae_val, b, sh)
        thr[f"or@{sh}@{tag}"] = {"xgb": ta, "ae": tb}

model = {
    "setup": "B_portable", "seed": SEED, "portable_features": PORTABLE,
    "features": d["features"], "encoding": d["encoding"],
    "xgb": xgb, "xgb_ae": xgb_ae,
    "ae_state": {k: v.cpu().numpy() for k, v in ae.state_dict().items()}, "ae_input_dim": X_tr.shape[1],
    "val_scores": {"xgb": s_xgb_val.astype("float32"), "ae": s_ae_val.astype("float32"),
                   "xgb_ae": s_xgbae_val.astype("float32")},
    "thresholds": thr, "budgets": BUDGETS, "shares": SHARES,
}
out = ROOT / "experiments" / "portable_model.pkl"
with open(out, "wb") as fh:
    pickle.dump(model, fh)
log(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
