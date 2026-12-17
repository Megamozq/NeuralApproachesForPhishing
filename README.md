# DLC Assignment 1 — Neural Network Approaches to Phishing URL Detection

**Authors:** Nurali Yersakanov (ID 241410), Malika Zhazybekova (ID 242446) · Assignment section #1

Astana IT University · Deep Learning in Cybersecurity (2026–2027) · 1st attestation, 25 pts.

Leakage-free pipeline → Logistic Regression & HistGradientBoosting baselines → PyTorch residual MLP →
3-seed benchmark, regime-shift stress test and error analysis, on the public **Phishing Site URLs** corpus
(549,346 labelled URLs; 502,241 after de-duplication). The CIC-IDS2017 brief was adapted to URLs:
*sessions → registered domains*, *unseen attack day → unseen TLD families + perturbation slice*.

## Repository layout
```
src/features.py      lexical URL features, registered-domain / TLD keys
src/models.py        PhishMLP (residual bottleneck), training loop, threshold + metric helpers
src/download.py      fetches the offline CSV (static file, no live scanning)
DLC_Assignment_1_Report.pdf                    final report (PDF, A4) — in the root of the submission archive
notebooks/Assignment1_Phishing_URL_DLC.ipynb   executed notebook with all outputs (source of every number in the report)
notebooks/assignment1_phishing.py              same notebook as percent-format source
tools/py2nb.py, tools/run_notebook.py          build / execute the notebook
tools/replot_fig6.py                           re-draws Figure 6 of the report (same data, legend moved)
results/             CSV/JSON of every table;  figures/  PNGs
DEFENCE_NOTES.md     likely oral-defence questions with answers
```

## Reproduce
```bash
pip install -r requirements.txt
python src/download.py data/phishing_site_urls.csv
python tools/py2nb.py notebooks/assignment1_phishing.py notebooks/Assignment1_Phishing_URL_DLC.ipynb
python tools/run_notebook.py notebooks/Assignment1_Phishing_URL_DLC.ipynb   # ≈ 25 min on 1 CPU thread
```
`QUICK=1` env var runs a 60k-row smoke test (not for reported results). Seeds: 42, 1024, 2026.

## Key design decisions
* **Leakage audit:** URL/host/registered domain/TLD never used as inputs; collection-artefact features (`www.`, trailing `/`, bare host, scheme) dropped; TLD-only model scores 0.515 PR-AUC (source-bias shortcut).
* **Split:** TLDs `.au .de .info .uk` held out as shift slice, remainder split 70/15/15 with `StratifiedGroupKFold` on registered domain — zero overlap of domain, host and URL proven by assertion. A random row split inflates PR-AUC 0.924 → 0.934.
* **Preprocessing fitted on Train only:** log1p, correlation prune, median imputer, RobustScaler, clip ±10.
* **Threshold:** max recall s.t. validation FPR ≤ 2 %, locked for all test/shift sets (same rule for all models).

## Results (Test, mean ± std over 3 seeds; LR deterministic)
| Model | PR-AUC | Precision | Recall | Macro-F1 | Weighted-F1 | FPR | Train (s) | Infer (ms/1k) | Params |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8350 | 0.8838 | 0.6158 | 0.8329 | 0.8946 | 0.0218 | 3.96 | 0.03 | 44 |
| HistGradientBoosting | 0.9387 ± 0.0005 | 0.8940 ± 0.0023 | 0.8335 ± 0.0005 | 0.9137 ± 0.0005 | 0.9430 ± 0.0004 | 0.0266 ± 0.0007 | 20.98 ± 0.20 | 13.26 ± 2.79 | trees |
| PyTorch MLP | 0.9401 ± 0.0017 | 0.8981 ± 0.0061 | 0.8356 ± 0.0058 | 0.9156 ± 0.0025 | 0.9443 ± 0.0016 | 0.0255 ± 0.0017 | 95.15 ± 16.71 | 1.15 ± 0.03 | 39,681 |

Feature extraction adds ≈ 68 ms per 1,000 URLs for every model. MLP vs HGB is **within noise**; both far above LR.

**Shift (locked thresholds):** unseen-TLD slice PR-AUC change: HGB −0.0001, MLP −0.0176, LR −0.116; FPR jumps from ≈2.6 % to 22 % (MLP) / 28 % (HGB) / 46 % (LR).
The decoy-suffix perturbation did *not* act as evasion (recall rose for tree/MLP) — reported as a limitation. Full discussion and the three error cases are in notebook section D.5.

## Generative AI disclosure
Generative AI (Claude, Anthropic) was used as an assistant for: code scaffolding, notebook structure, drafting the analysis text,
adding code comments and typesetting the PDF report. All numbers in the report are taken from the executed notebook
(`results/`, `figures/`); the authors are responsible for the submitted work and can explain every step (see `DEFENCE_NOTES.md`).

## Data & citations
Phishing Site URLs dataset (Kaggle, `taruntiwarihp/phishing-site-urls`; mirrored on GitHub `gawns/Phising-Sites-URL-CSV-Data-Science`). Offline static CSV only.
