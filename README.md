# Autoencoder + XGBoost for known and unseen network intrusions

Machine Learning final project (individual), fall 2026.

**Question:** can an autoencoder trained only on normal traffic help XGBoost detect attack
families it has never seen, and does it matter how the two models are combined?

Dataset: [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (Moustafa & Slay, 2015).
Everything runs on a CPU; no GPU is needed.

## What is compared

| Model | Role |
|---|---|
| XGBoost | supervised classifier, the key control |
| Autoencoder (denoising, d → 96 → 48 → 12 → 48 → 96 → d) | trained on normal traffic only; anomaly score = mean reconstruction error |
| **XGBoost OR autoencoder** (main model) | alarm if either score is extreme; the false-alarm budget is shared (50/50, 70/30, 90/10) |
| XGBoost + AE features | first design: AE latent code and errors added as XGBoost features |
| Isolation Forest, XGBoost OR Isolation Forest | simpler, non-neural detector |
| MLP (128 → 64 → 1) | supervised neural baseline |

**Main metric:** attack recall at a fixed false-alarm rate (1% and 5% of normal flows flagged).
Thresholds are chosen on held-out normal *training* flows (`val`, the main result); results with
thresholds taken from the normal *test* flows (`oracle`, the Phase 2 pilot convention) are saved too.
Because normal traffic shifts between the training and test data, `val` thresholds do not hold the
target rate on the test set (e.g. a 1% target gives about 3–4% actual false alarms), so every
result also records the actual test false-alarm rate; `oracle` results compare models at exactly
the same false-alarm rate.

**Data setups**
- **A, official split:** the standard 175,341 / 82,332 partition (deduplicated training set).
- **B, time-based split (main):** train on flows captured on January 22, test on February 17–18,
  from the full ~2.5M-flow dataset (35% of normal flows sampled to fit in memory).
- **B_nottl:** setup B without the three time-to-live features (`sttl`, `dttl`, `ct_state_ttl`),
  a known shortcut in UNSW-NB15: their values reflect the lab setup (e.g. `sttl` 254 or 62 is almost
  always an attack, 31 always normal), and they are XGBoost's top two features in setup B.

**Hard zero-day test:** the supervised part is trained on Normal plus one attack family
(Generic, Exploits, DoS or Fuzzers); recall is measured on all other families.

## Setup

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download_data.py      # ~220 MB into data/full/ (data/raw/ is committed)
```

## Run order

| Step | Command | Runtime (6-core laptop CPU) | Output |
|---|---|---|---|
| 1 | `.venv/bin/python experiments/final_run.py --setup A` | ~3 min | `experiments/results_A.json`, `scores_A.npz` |
| 2 | `.venv/bin/python experiments/final_run.py --setup B` | ~10 min, ~3 GB RAM | `experiments/results_B.json`, `scores_B.npz` |
| 3 | `.venv/bin/python experiments/final_run.py --setup B_nottl` | ~10 min, ~3 GB RAM | `experiments/results_B_nottl.json`, `scores_B_nottl.npz` |
| 4 | `.venv/bin/python experiments/multiclass.py` | ~3–7 min | `experiments/multiclass_results.json` |
| 5 | `.venv/bin/python experiments/shap_analysis.py --setup B` (and `--setup B_nottl`) | ~3 min each | `experiments/shap_results_*.json`, `figures/shap_*.png` |
| 6 | `.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb` | <1 min | `figures/*.png`, `figures/main_table.csv` |

Run the setup B steps one at a time: each loads the full dataset.
Steps 1–5 print a timestamped log; the committed logs are `experiments/*.log`.
Seeds are fixed (0, 1, 2), so reruns reproduce the saved numbers up to small CPU threading differences.

## Layout

```
src/common.py               data loading (setups A and B), models, threshold and OR-rule scoring
experiments/final_run.py    main binary experiment: known + unseen attacks, OR rule, budget split
experiments/multiclass.py   10-class experiment with class weights and per-class scaling
experiments/shap_analysis.py SHAP explanations (setups B and B_nottl)
notebooks/results.ipynb     tables and figures from the saved results (no retraining)
scripts/download_data.py    data download from Hugging Face mirrors
figures/                    generated figures
pilot/, experiments/cascade_test.py
                            Phase 2 pilot scripts and their results, kept unchanged as a record
```

## Notes on the data

- The Hugging Face mirror of the official split swaps the files: `data/raw/test.parquet` is the
  official **training** set. All scripts correct for this and check the row count.
- Identifiers (IP addresses, ports, timestamps) are dropped, so models cannot memorize hosts.
- SHAP values are computed by XGBoost itself (`pred_contribs=True`, exact tree SHAP); shap 0.49's
  `TreeExplainer` cannot read XGBoost 3.x models. The shap package is used only for the plots.
- Duplicates are removed before any split, and all scaling and category statistics come from
  training data only.
