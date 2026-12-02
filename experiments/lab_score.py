"""Score the live-lab flows with the portable UNSW-NB15 detector, two deployment modes.

(a) as_is       : the model exactly as trained on UNSW-NB15 -- same encoding, same autoencoder,
                  same val thresholds. Tests raw transfer to a different network.
(b) calibrated  : keep the supervised XGBoost and the UNSW encoding, but re-fit the autoencoder and
                  recompute every threshold on the lab's own normal-only baseline flows (what a real
                  deployment can legitimately do on site). The baseline normals are split in half:
                  one half re-fits the AE, the other half sets the thresholds.

For each mode we report, per scenario and per era, at a 1% and 5% lab false-alarm budget:
  recall for xgb, ae, the OR rule (shares 0.5/0.7/0.9) and xgb+ae_feat, the realised false-alarm
  rate on lab normals, and the alarm-source split (xgb-only / ae-only / both) for the OR rule.

Usage:  python experiments/lab_score.py
Output: experiments/lab_results.json
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import (AE, ROOT, ae_outputs, encode_b, log, or_thresholds, save_json, threshold)  # noqa: E402

BUDGETS = [0.01, 0.05]
SHARES = [0.5, 0.7, 0.9]


def rebuild_ae(state, dim):
    ae = AE(dim)
    ae.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    return ae.eval()


def recall_block(s_xgb, s_ae, s_xgbae, is_normal, groups, thr_xgb, thr_ae, thr_xgbae, or_thr):
    """Metrics for one threshold budget. groups: {name: boolean mask of that scenario's attack flows}."""
    out = {}
    fa = {"xgb": float((s_xgb[is_normal] > thr_xgb).mean()),
          "ae": float((s_ae[is_normal] > thr_ae).mean()),
          "xgb_ae": float((s_xgbae[is_normal] > thr_xgbae).mean())}
    alarms = {"xgb": s_xgb > thr_xgb, "ae": s_ae > thr_ae, "xgb_ae": s_xgbae > thr_xgbae}
    src = {}
    for sh in SHARES:
        ta, tb = or_thr[sh]
        ha, hb = s_xgb > ta, s_ae > tb
        alarms[f"or@{sh}"] = ha | hb
        src[f"or@{sh}"] = (ha.astype("int8") + 2 * hb.astype("int8"))
        fa[f"or@{sh}"] = float((alarms[f"or@{sh}"][is_normal]).mean())
    for gname, gmask in groups.items():
        n = int(gmask.sum())
        rec = {m: round(float(a[gmask].mean()), 4) if n else None for m, a in alarms.items()}
        rec["n_flows"] = n
        # alarm source for the balanced OR rule
        s = src["or@0.5"][gmask & alarms["or@0.5"]]
        rec["or@0.5_source"] = {"xgb_only": int((s == 1).sum()), "ae_only": int((s == 2).sum()),
                                "both": int((s == 3).sum())}
        out[gname] = rec
    out["_false_alarm"] = {k: round(v, 4) for k, v in fa.items()}
    return out


def main():
    with open(ROOT / "experiments" / "portable_model.pkl", "rb") as fh:
        M = pickle.load(fh)
    df = pd.read_parquet(ROOT / "lab" / "flows.parquet")
    log(f"{len(df)} lab flows; {int((df.label == 0).sum())} normal, {int((df.label == 1).sum())} attack")

    enc = M["encoding"]
    X = encode_b(df, enc)                         # UNSW encoding, frozen
    ae = rebuild_ae(M["ae_state"], M["ae_input_dim"])
    s_ae, F = ae_outputs(ae, X)
    s_xgb = M["xgb"].predict_proba(X)[:, 1]
    s_xgbae = M["xgb_ae"].predict_proba(np.hstack([X, F]))[:, 1]

    is_norm = (df["label"] == 0).to_numpy()
    base = df["is_baseline"].to_numpy()
    attack = (df["label"] == 1).to_numpy()
    scen = df["scenario"].to_numpy()
    era = df["era"].to_numpy()

    # attack groups: per scenario and per era
    groups = {}
    for s in sorted(set(scen[attack])):
        groups[f"scenario:{s}"] = attack & (scen == s)
    for e in sorted(set(era[attack])):
        groups[f"era:{e}"] = attack & (era == e)
    groups["all_attacks"] = attack

    results = {"n_flows": {"total": len(df), "normal": int(is_norm.sum()), "attack": int(attack.sum()),
                           "baseline_normal": int(base.sum())},
               "flow_counts": {s: int((scen == s).sum()) for s in sorted(set(scen))},
               "modes": {}}

    # ---- mode (a): UNSW as-is
    mode_a = {}
    for b in BUDGETS:
        tag = f"{int(b*100)}pct"
        t = M["thresholds"]
        or_thr = {sh: (t[f"or@{sh}@{tag}"]["xgb"], t[f"or@{sh}@{tag}"]["ae"]) for sh in SHARES}
        mode_a[tag] = recall_block(s_xgb, s_ae, s_xgbae, is_norm, groups,
                                   t[f"xgb@{tag}"], t[f"ae@{tag}"], t[f"xgb_ae@{tag}"], or_thr)
    results["modes"]["as_is"] = mode_a

    # ---- mode (b): deployment-calibrated on the lab normal baseline
    base_idx = np.where(base)[0]
    rng = np.random.default_rng(0)
    rng.shuffle(base_idx)
    half = len(base_idx) // 2
    fit_idx, thr_idx = base_idx[:half], base_idx[half:]
    log(f"calibration: {len(fit_idx)} baseline normals refit the AE, {len(thr_idx)} set thresholds")
    ae2 = train_ae_local(X[fit_idx])
    s_ae2, F2 = ae_outputs(ae2, X)
    s_xgbae2 = M["xgb_ae"].predict_proba(np.hstack([X, F2]))[:, 1]  # xgb_ae retrained-AE features

    mode_b = {}
    for b in BUDGETS:
        tag = f"{int(b*100)}pct"
        t_xgb = threshold(s_xgb[thr_idx], b)
        t_ae = threshold(s_ae2[thr_idx], b)
        t_xgbae = threshold(s_xgbae2[thr_idx], b)
        or_thr = {sh: or_thresholds(s_xgb[thr_idx], s_ae2[thr_idx], b, sh) for sh in SHARES}
        mode_b[tag] = recall_block(s_xgb, s_ae2, s_xgbae2, is_norm, groups, t_xgb, t_ae, t_xgbae, or_thr)
    results["modes"]["calibrated"] = mode_b

    save_json(ROOT / "experiments" / "lab_results.json", results)
    # short console summary
    for mode in ("as_is", "calibrated"):
        log(f"== {mode} (recall @5% lab false alarms) ==")
        blk = results["modes"][mode]["5pct"]
        for g in ["era:era2015", "era:modern", "all_attacks"]:
            r = blk[g]
            log(f"  {g:16s} xgb {r['xgb']} | ae {r['ae']} | or@0.5 {r['or@0.5']} | or@0.9 {r['or@0.9']}"
                f"   (lab FA xgb {blk['_false_alarm']['xgb']} / or@0.5 {blk['_false_alarm']['or@0.5']})")


def train_ae_local(Xfit):
    """Re-fit the autoencoder on lab baseline normals (setup B hyperparameters)."""
    from common import train_ae
    return train_ae(Xfit.astype("float32"), seed=0, epochs=40, batch=256)


if __name__ == "__main__":
    main()
