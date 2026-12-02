"""Final binary experiment: XGBoost, the autoencoder, and how to combine them.

Usage:  python experiments/final_run.py --setup A     (official split, ~5 min)
        python experiments/final_run.py --setup A_clean  (A minus test rows also in training)
        python experiments/final_run.py --setup B     (time-based split, ~10 min)
        python experiments/final_run.py --setup B_nottl  (B without TTL features, ~10 min)
        python experiments/final_run.py --setup B_portable  (B on pcap-reproducible features only)

Per seed (0, 1, 2):
  * detectors (autoencoder, Isolation Forest) train on normal "det" rows only
  * supervised models (XGBoost, XGBoost + AE features, Random Forest, Random Forest +
    AE features, Logistic Regression, MLP) train on "clf" rows
  * thresholds come from held-out "val" normal rows (main result) and, for comparison
    with the Phase 2 pilot, from the normal test rows ("oracle")
  * known test:  all attack families seen in training
  * unseen test: supervised part trained on Normal + ONE family, recall on the others
  * OR rule:     alarm if XGBoost OR the detector is extreme; XGBoost gets a share
                 of 0.5 / 0.7 / 0.9 of the false-alarm budget, the detector the rest
  * default threshold: accuracy, macro-F1, false alarms and confusion matrix at p >= 0.5
Outputs: experiments/results_<setup>.json, experiments/scores_<setup>.npz (seed 0 test scores)
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import (KNOWN_FAMILIES, ROOT, ae_outputs, auc_scores, evaluate, load, log, make_xgb,  # noqa: E402
                    or_alarms, save_json, single_alarms, split_rows, summarize, train_ae, train_mlp)

ap = argparse.ArgumentParser()
ap.add_argument("--setup", choices=["A", "A_clean", "B", "B_nottl", "B_portable"], required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = ap.parse_args()
SETUP = args.setup
CFG = {"A": dict(det_rows=None, ae_epochs=60, ae_batch=256, n_trees=300, rf_max_samples=None),
       "B": dict(det_rows=100_000, ae_epochs=20, ae_batch=512, n_trees=400, rf_max_samples=0.5)}[SETUP[0]]
SHARES = [0.5, 0.7, 0.9]
SUPERVISED = ["xgb", "xgb+ae_feat", "rf", "rf+ae_feat", "logreg", "mlp"]
SINGLE_MODELS = SUPERVISED + ["ae", "iforest"]
OUT = ROOT / "experiments" / f"results_{SETUP}.json"

d = load(SETUP)
X_tr, X_te, y_tr, y_te = d["X_train"], d["X_test"], d["y_train"], d["y_test"]
cat_tr, cat_te = d["cat_train"], d["cat_test"]
det, val, clf = split_rows(y_tr, det_rows=CFG["det_rows"])
val_normal = val & (y_tr == 0)
test_normal = y_te == 0
log(f"rows: detector {det.sum():,} (normal only), validation {val.sum():,} "
    f"({val_normal.sum():,} normal), classifier {clf.sum():,}, test {len(y_te):,}")


def make_rf(seed):
    """Pilot settings (pilot/pilot.py). max_samples keeps setup B's fits fast."""
    return RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2, n_jobs=8,
                                  class_weight="balanced_subsample", random_state=seed,
                                  max_samples=CFG["rf_max_samples"])


def default_threshold(s):
    """Metrics at the default 0.5 probability threshold (supervised models, known test)."""
    out = {}
    for name in SUPERVISED:
        pred = (s[name][1] >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
        out[name] = {"accuracy": round(float(accuracy_score(y_te, pred)), 4),
                     "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
                     "attack_recall": round(float(tp / (tp + fn)), 4),
                     "false_alarm_rate": round(float(fp / (fp + tn)), 4),
                     "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return out


def timed(fn):
    t = time.time()
    r = fn()
    return r, round(time.time() - t, 2)


def score_table(s, positives):
    """{model: metrics} for single scores and OR rules. s[name] = (val_normal_scores, test_scores)."""
    row = {}
    for name in SINGLE_MODELS:
        if name in s:
            row[name] = evaluate(*single_alarms(s[name][0], s[name][1], test_normal), positives, test_normal)
    for det_name in ["ae", "iforest"]:
        for share in SHARES:
            fv, fo = or_alarms(s["xgb"][0], s[det_name][0], s["xgb"][1], s[det_name][1], test_normal, share)
            row[f"xgb|{det_name}@{share}"] = evaluate(fv, fo, positives, test_normal)
    return row


def alarm_sources(s, positives, budget=0.05):
    """Share of caught attacks flagged by XGBoost only / detector only / both (val thresholds)."""
    out = {}
    for share in SHARES:
        fv, _ = or_alarms(s["xgb"][0], s["ae"][0], s["xgb"][1], s["ae"][1], test_normal, share)
        alarm, src = fv(budget, return_source=True)
        caught = src[positives & alarm]
        n = max(len(caught), 1)
        out[f"xgb|ae@{share}"] = {"xgb_only": round(float((caught == 1).mean()) if len(caught) else 0, 4),
                                  "ae_only": round(float((caught == 2).mean()) if len(caught) else 0, 4),
                                  "both": round(float((caught == 3).mean()) if len(caught) else 0, 4),
                                  "n_caught": int(n)}
    return out


def per_family(s, budget=0.05):
    """Val-threshold recall per attack family for the main models."""
    out = {}
    fams = sorted(set(cat_te[y_te == 1]))
    alarms = {name: single_alarms(s[name][0], s[name][1], test_normal)[0](budget) for name in ["xgb", "ae"]}
    alarms["xgb|ae@0.5"] = or_alarms(s["xgb"][0], s["ae"][0], s["xgb"][1], s["ae"][1], test_normal, 0.5)[0](budget)
    for name, a in alarms.items():
        out[name] = {f: round(float(a[cat_te == f].mean()), 4) for f in fams}
    return out


runs = {"default_threshold": [], "known": [], "unseen": {k: [] for k in KNOWN_FAMILIES}, "auc": [], "times": [],
        "sources_known": [], "sources_unseen": {k: [] for k in KNOWN_FAMILIES}, "per_family": []}

for seed in args.seeds:
    times = {}
    # ---- detectors (normal rows only)
    ae, times["ae_fit"] = timed(lambda: train_ae(X_tr[det], seed, CFG["ae_epochs"], CFG["ae_batch"]))
    (s_ae_te, F_te), times["ae_predict_test"] = timed(lambda: ae_outputs(ae, X_te))
    s_ae_val, F_val = ae_outputs(ae, X_tr[val])
    _, F_clf = ae_outputs(ae, X_tr[clf])
    iso, times["iforest_fit"] = timed(lambda: IsolationForest(n_estimators=300, random_state=seed, n_jobs=8)
                                      .fit(X_tr[det]))
    s_if_te, times["iforest_predict_test"] = timed(lambda: -iso.score_samples(X_te))
    s_if_val = -iso.score_samples(X_tr[val])
    del iso
    log(f"seed {seed}: detectors trained ({times['ae_fit']}s AE, {times['iforest_fit']}s IF)")

    Xc, yc, cc = X_tr[clf], y_tr[clf], cat_tr[clf]
    Xv = X_tr[val]
    Hc, Hv, Ht = np.hstack([Xc, F_clf]), np.hstack([Xv, F_val]), np.hstack([X_te, F_te])
    del F_clf, F_val, F_te
    gc.collect()
    vn = (y_tr[val] == 0)

    def supervised(mask, tag):
        """Fit the three supervised models on clf rows in `mask`; return (val_normal, test) scores."""
        out = {}
        m, t_fit = timed(lambda: make_xgb(seed, CFG["n_trees"]).fit(Xc[mask], yc[mask]))
        p_te, t_pred = timed(lambda: m.predict_proba(X_te)[:, 1])
        out["xgb"] = (m.predict_proba(Xv[vn])[:, 1], p_te)
        if tag == "known":
            times["xgb_fit"], times["xgb_predict_test"] = t_fit, t_pred
        m = make_xgb(seed, CFG["n_trees"]).fit(Hc[mask], yc[mask])
        out["xgb+ae_feat"] = (m.predict_proba(Hv[vn])[:, 1], m.predict_proba(Ht)[:, 1])
        mlp, t_fit = timed(lambda: train_mlp(Xc[mask], yc[mask], seed))
        p_te, t_pred = timed(lambda: mlp(X_te))
        out["mlp"] = (mlp(Xv[vn]), p_te)
        if tag == "known":
            times["mlp_fit"], times["mlp_predict_test"] = t_fit, t_pred
        rf, t_fit = timed(lambda: make_rf(seed).fit(Xc[mask], yc[mask]))
        p_te, t_pred = timed(lambda: rf.predict_proba(X_te)[:, 1])
        out["rf"] = (rf.predict_proba(Xv[vn])[:, 1], p_te)
        if tag == "known":
            times["rf_fit"], times["rf_predict_test"] = t_fit, t_pred
        del rf
        rf = make_rf(seed).fit(Hc[mask], yc[mask])
        out["rf+ae_feat"] = (rf.predict_proba(Hv[vn])[:, 1], rf.predict_proba(Ht)[:, 1])
        del rf
        lr, t_fit = timed(lambda: LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xc[mask], yc[mask]))
        p_te, t_pred = timed(lambda: lr.predict_proba(X_te)[:, 1])
        out["logreg"] = (lr.predict_proba(Xv[vn])[:, 1], p_te)
        if tag == "known":
            times["logreg_fit"], times["logreg_predict_test"] = t_fit, t_pred
        gc.collect()
        out["ae"] = (s_ae_val[vn], s_ae_te)
        out["iforest"] = (s_if_val[vn], s_if_te)
        return out

    # ---- known attacks
    s = supervised(np.ones(len(yc), bool), "known")
    attacks = y_te == 1
    runs["known"].append(score_table(s, attacks))
    runs["default_threshold"].append(default_threshold(s))
    runs["auc"].append({k: auc_scores(v[1], y_te) for k, v in s.items()})
    runs["sources_known"].append(alarm_sources(s, attacks))
    runs["per_family"].append(per_family(s))
    runs["times"].append({"t": times})
    k = runs["known"][-1]
    log(f"seed {seed} known  (val recall@1% | @5%): " + ", ".join(
        f"{n} {k[n]['val_recall@1pct']:.3f}|{k[n]['val_recall@5pct']:.3f}"
        for n in ["xgb", "ae", "xgb|ae@0.5", "xgb|ae@0.9", "xgb+ae_feat", "rf", "rf+ae_feat", "logreg", "mlp"]))
    log(f"seed {seed} default 0.5 threshold (macro-F1 / false alarms): " + ", ".join(
        f"{n} {v['macro_f1']:.3f}/{v['false_alarm_rate']:.3f}" for n, v in runs["default_threshold"][-1].items()))
    if seed == args.seeds[0]:
        np.savez_compressed(ROOT / "experiments" / f"scores_{SETUP}.npz", y_test=y_te, cat_test=cat_te,
                            **{f"test_{n}": v[1] for n, v in s.items()},
                            **{f"valnormal_{n}": v[0] for n, v in s.items()})
    del s
    gc.collect()

    # ---- unseen attack families
    for fam in KNOWN_FAMILIES:
        mask = np.isin(cc, ["Normal", fam])
        unseen = (y_te == 1) & (cat_te != fam)
        s = supervised(mask, "unseen")
        runs["unseen"][fam].append(score_table(s, unseen))
        runs["sources_unseen"][fam].append(alarm_sources(s, unseen))
        u = runs["unseen"][fam][-1]
        log(f"seed {seed} only {fam:8s} known (val recall@5%): " + ", ".join(
            f"{n} {u[n]['val_recall@5pct']:.3f}" for n in ["xgb", "ae", "xgb|ae@0.5", "xgb|ae@0.7",
                                                            "xgb|ae@0.9", "xgb|iforest@0.5", "xgb+ae_feat", "rf", "logreg", "mlp"]))
        del s
        gc.collect()
    del Hc, Hv, Ht, ae
    gc.collect()

# ---------------------------------------------------------------- summary
unseen_avg = []
for i in range(len(args.seeds)):
    rows = [runs["unseen"][f][i] for f in KNOWN_FAMILIES]
    unseen_avg.append({m: {k: float(np.mean([r[m][k] for r in rows])) for k in rows[0][m]} for m in rows[0]})

results = {
    "setup": {"name": SETUP, "seeds": args.seeds, "budgets": [0.01, 0.05], "or_shares": SHARES,
              "rows": {"detector": int(det.sum()), "validation": int(val.sum()),
                       "validation_normal": int(val_normal.sum()), "classifier": int(clf.sum()),
                       "test": int(len(y_te))},
              "n_features": int(X_tr.shape[1]), "config": CFG,
              "removed_test_overlap": d.get("removed_test_overlap")},
    "default_threshold": summarize(runs["default_threshold"]),
    "known": summarize(runs["known"]),
    "unseen": {f: summarize(v) for f, v in runs["unseen"].items()},
    "unseen_average": summarize(unseen_avg),
    "auc": summarize(runs["auc"]),
    "alarm_sources_known": summarize(runs["sources_known"]),
    "alarm_sources_unseen": {f: summarize(v) for f, v in runs["sources_unseen"].items()},
    "per_family_recall@5pct_val": summarize(runs["per_family"]),
    "times_seconds": summarize(runs["times"])["t"],
    "per_seed": runs,
    "runtime_seconds": None,
}
log("summary, mean ± std over seeds, val thresholds (recall @1% | @5% false alarms):")
for name, block in [("known", results["known"]), ("unseen average", results["unseen_average"])]:
    log(f"  {name}")
    for model, v in block.items():
        log(f"    {model:16s} {v['val_recall@1pct']['mean']:.3f} ± {v['val_recall@1pct']['std']:.3f} | "
            f"{v['val_recall@5pct']['mean']:.3f} ± {v['val_recall@5pct']['std']:.3f}   "
            f"(actual test FA {v['val_fa@1pct']['mean']:.3f} | {v['val_fa@5pct']['mean']:.3f}; "
            f"oracle recall {v['oracle_recall@1pct']['mean']:.3f} | {v['oracle_recall@5pct']['mean']:.3f})")
from common import T0  # noqa: E402
results["runtime_seconds"] = round(time.time() - T0, 1)
save_json(OUT, results)
