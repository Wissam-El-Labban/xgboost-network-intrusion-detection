"""Final binary experiment: XGBoost, the autoencoder, and how to combine them.

Usage:  python experiments/final_run.py --setup A     (official split, ~5 min)
        python experiments/final_run.py --setup B     (time-based split, ~10 min)
        python experiments/final_run.py --setup B_nottl  (B without TTL features, ~10 min)

Per seed (0, 1, 2):
  * detectors (autoencoder, Isolation Forest) train on normal "det" rows only
  * supervised models (XGBoost, XGBoost + AE features, MLP) train on "clf" rows
  * thresholds come from held-out "val" normal rows (main result) and, for comparison
    with the Phase 2 pilot, from the normal test rows ("oracle")
  * known test:  all attack families seen in training
  * unseen test: supervised part trained on Normal + ONE family, recall on the others
  * OR rule:     alarm if XGBoost OR the detector is extreme; XGBoost gets a share
                 of 0.5 / 0.7 / 0.9 of the false-alarm budget, the detector the rest
Outputs: experiments/results_{A,B}.json, experiments/scores_{A,B}.npz (seed 0 test scores)
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import (KNOWN_FAMILIES, ROOT, ae_outputs, auc_scores, evaluate, load, log, make_xgb,  # noqa: E402
                    or_alarms, save_json, single_alarms, split_rows, summarize, train_ae, train_mlp)

ap = argparse.ArgumentParser()
ap.add_argument("--setup", choices=["A", "B", "B_nottl"], required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = ap.parse_args()
SETUP = args.setup
CFG = {"A": dict(det_rows=None, ae_epochs=60, ae_batch=256, n_trees=300),
       "B": dict(det_rows=100_000, ae_epochs=20, ae_batch=512, n_trees=400)}[SETUP[0]]
SHARES = [0.5, 0.7, 0.9]
OUT = ROOT / "experiments" / f"results_{SETUP}.json"

d = load(SETUP)
X_tr, X_te, y_tr, y_te = d["X_train"], d["X_test"], d["y_train"], d["y_test"]
cat_tr, cat_te = d["cat_train"], d["cat_test"]
det, val, clf = split_rows(y_tr, det_rows=CFG["det_rows"])
val_normal = val & (y_tr == 0)
test_normal = y_te == 0
log(f"rows: detector {det.sum():,} (normal only), validation {val.sum():,} "
    f"({val_normal.sum():,} normal), classifier {clf.sum():,}, test {len(y_te):,}")


def timed(fn):
    t = time.time()
    r = fn()
    return r, round(time.time() - t, 2)


def score_table(s, positives):
    """{model: metrics} for single scores and OR rules. s[name] = (val_normal_scores, test_scores)."""
    row = {}
    for name in ["xgb", "xgb+ae_feat", "mlp", "ae", "iforest"]:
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


runs = {"known": [], "unseen": {k: [] for k in KNOWN_FAMILIES}, "auc": [], "times": [],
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
        out["ae"] = (s_ae_val[vn], s_ae_te)
        out["iforest"] = (s_if_val[vn], s_if_te)
        return out

    # ---- known attacks
    s = supervised(np.ones(len(yc), bool), "known")
    attacks = y_te == 1
    runs["known"].append(score_table(s, attacks))
    runs["auc"].append({k: auc_scores(v[1], y_te) for k, v in s.items()})
    runs["sources_known"].append(alarm_sources(s, attacks))
    runs["per_family"].append(per_family(s))
    runs["times"].append({"t": times})
    k = runs["known"][-1]
    log(f"seed {seed} known  (val recall@1% | @5%): " + ", ".join(
        f"{n} {k[n]['val_recall@1pct']:.3f}|{k[n]['val_recall@5pct']:.3f}"
        for n in ["xgb", "ae", "xgb|ae@0.5", "xgb|ae@0.9", "xgb+ae_feat", "mlp"]))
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
                                                            "xgb|ae@0.9", "xgb|iforest@0.5", "xgb+ae_feat", "mlp"]))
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
              "n_features": int(X_tr.shape[1]), "config": CFG},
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
