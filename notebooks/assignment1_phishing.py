# %% [markdown]
# # DLC Assignment 1 — Neural Network Approaches to Phishing URL Detection
# **Authors:** Nurali Yersakanov (ID 241410), Malika Zhazybekova (ID 242446) · **Assignment section:** #1 · School of Cybersecurity, Fall 2026
#
# **Course:** Deep Learning in Cybersecurity (Astana IT University, 2026–2027) · **Topic:** Neural-network approaches to phishing-URL detection
#
# **Adaptation note.** The assignment brief is written around CIC-IDS2017 flows; per the chosen topic this notebook applies exactly the same
# methodology (leakage-free engineering → classical baselines → PyTorch MLP → multi-seed / shift / error analysis) to a **phishing-URL** corpus:
# the public *Phishing Site URLs* dataset (549,346 labelled URLs, `good`/`bad`). "Session/capture" keys of the brief are mapped to the
# **registered domain** of each URL (all URLs of one domain form one group), and "unseen attack day" is mapped to **unseen top-level-domain regimes**
# plus an **evasion-style feature perturbation** slice.
#
# | Brief concept | Phishing-URL counterpart used here |
# |---|---|
# | Flow ID / IP / port / timestamp | raw URL string, host, registered domain, TLD (kept only as group / shift keys, never as model inputs) |
# | Capture-day / session split | domain-grouped split (`StratifiedGroupKFold` on registered domain) |
# | Unseen attack day | hold-out of whole TLD families (`.au .de .info .uk`) never seen in train/val/test |
# | Perturbed high-rate slice | decoy path-padding evasion applied to Test phishing URLs |
# | Positive class | `bad` = phishing (label 1) |

# %%
# --- Imports: standard library, data stack, plotting, project modules (src/), PyTorch and scikit-learn
import os, sys, time, json, platform, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown

# Project root: works whether the notebook is run from notebooks/ or from the repository root
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
# make src/ importable (features.py, models.py, download.py)
sys.path.insert(0, str(ROOT / "src"))
# project modules from src/
from download import ensure_dataset
from features import build_feature_frame, group_keys, extract_one
import models as M
import torch
# scikit-learn: pre-processing, models, grouped cross-validation and metrics
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, confusion_matrix

# silence library warnings to keep the notebook output readable
warnings.filterwarnings("ignore")
QUICK = os.environ.get("QUICK", "0") == "1"      # smoke-test mode (subsample) – NOT used for reported results
SEEDS = [42, 1024, 2026]
MAX_FPR = 0.02                                    # operating-point rule: max recall s.t. validation FPR <= 2 %
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
# use all available CPU cores for PyTorch (no GPU in this environment)
torch.set_num_threads(max(1, os.cpu_count() or 1))
sns.set_theme(style="whitegrid", context="notebook")
# record the software/hardware environment so the run is reproducible
env = {"python": platform.python_version(), "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
       "platform": platform.platform(), "cuda": torch.cuda.is_available(), "QUICK": QUICK}
print(json.dumps(env, indent=1))

# %% [markdown]
# ## Part A — Leakage-free data engineering & split audit
# ### A.1 Load, class counts, duplicates

# %%
# download the static CSV on first run (no live scanning of websites), then load it
csv = ensure_dataset(ROOT / "data" / "phishing_site_urls.csv")
raw = pd.read_csv(csv, encoding_errors="replace")
print("Raw shape:", raw.shape, "| columns:", list(raw.columns))
# strip whitespace and encode the target: bad (phishing) = 1, good (benign) = 0
raw["URL"] = raw["URL"].astype(str).str.strip()
raw["y"] = (raw["Label"] == "bad").astype(int)
print("\nClass counts (raw):"); display(raw["Label"].value_counts().to_frame("rows").assign(share=lambda d: (d.rows / d.rows.sum()).round(4)))

# --- data-quality audit: missing values and duplicate counts (reported in Table 3)
audit = {"raw_rows": len(raw), "nan_url": int(raw["URL"].isna().sum()), "nan_label": int(raw["Label"].isna().sum()),
         "exact_duplicate_rows(URL,Label)": int(raw.duplicated(["URL", "Label"]).sum()),
         "duplicate_URL_strings": int(raw.duplicated("URL").sum())}
# normalised key (lower-case, no trailing slash) to catch near-duplicates as well
raw["norm"] = raw["URL"].str.lower().str.rstrip("/")
audit["duplicates_after_case/trailing-slash normalisation"] = int(raw.duplicated("norm").sum())
# URLs that occur with BOTH labels are label noise and are removed entirely
lab_per_norm = raw.groupby("norm")["y"].nunique()
conflict = set(lab_per_norm[lab_per_norm > 1].index)
audit["URLs with CONFLICTING labels (dropped entirely)"] = len(conflict)
display(pd.Series(audit, name="count").to_frame())

# de-duplicate BEFORE splitting, otherwise the same URL could land in Train and Test (memorisation leak)
df = raw[~raw["norm"].isin(conflict)].drop_duplicates("norm", keep="first").reset_index(drop=True)
print(f"\nAfter de-duplication: {len(df):,} rows ({len(raw) - len(df):,} removed)")
display(df["Label"].value_counts().to_frame("rows").assign(share=lambda d: (d.rows / d.rows.sum()).round(4)))
# smoke-test mode only; never used for the reported results
if QUICK:
    df = df.sample(60000, random_state=0).reset_index(drop=True)
    print("QUICK MODE -> subsampled to", len(df))

# %% [markdown]
# *Why de-duplicate before splitting?* Duplicate URLs landing in different splits would be a trivial memorisation leak. Normalising case and the trailing slash
# also removes near-duplicates; the single URL seen with both labels is dropped (label noise).
#
# ### A.2 Feature extraction + NaN / ±Inf / constant audit
# 43 purely lexical features are computed from the URL text (no page fetching, no DNS, no WHOIS ⇒ fully offline). Four additional *artefact-candidate* features (`art_*`) are
# computed deliberately so that the leakage audit can measure them.

# %%
# feature extraction (about 35 s) is cached on disk so reruns are fast
cache = ROOT / "data" / ("features_quick.pkl" if QUICK else "features.pkl")
# load cached features if they exist, otherwise compute them
if cache.exists():
    feat = pd.read_pickle(cache)
else:
    t0 = time.time()
    # lexical features + identifier keys (host / registered domain / TLD) for every URL
    feat = pd.concat([build_feature_frame(df["URL"]), group_keys(df["URL"])], axis=1)
    feat.to_pickle(cache); print(f"feature extraction {time.time()-t0:.1f}s for {len(df):,} URLs")
# attach features and identifier keys (host, reg_domain, tld) to the main table
df = pd.concat([df.drop(columns=["norm"]), feat], axis=1)
# identifier columns are kept only as group/shift keys, never as model inputs
KEYCOLS = ["host", "reg_domain", "tld"]
FEATS_ALL = [c for c in feat.columns if c not in KEYCOLS]
Xall = df[FEATS_ALL].astype(float)
# share of rows taken by the most frequent value of each feature (near-constant detection)
near_const = {c: float(Xall[c].value_counts(normalize=True).iloc[0]) for c in FEATS_ALL}
# NaN / +Inf / -Inf / uniqueness audit table for every feature column
report = pd.DataFrame({"NaN": Xall.isna().sum(), "+Inf": np.isposinf(Xall).sum(), "-Inf": np.isneginf(Xall).sum(),
                       "n_unique": Xall.nunique(), "top_value_share": pd.Series(near_const)})
print("TOTAL NaN:", int(report.NaN.sum()), "| TOTAL +Inf:", int(report["+Inf"].sum()), "| TOTAL -Inf:", int(report["-Inf"].sum()))
# constant columns (1 unique value) and near-constant columns (>= 99.9 % one value)
const_cols = report.index[report.n_unique <= 1].tolist(); near_cols = report.index[(report.top_value_share >= 0.999) & (report.n_unique > 1)].tolist()
print("Constant columns:", const_cols); print("Near-constant (>=99.9 % one value):", near_cols)
display(report.sort_values("top_value_share", ascending=False).head(8))
print("Rows per dataset URL group: n_groups(reg_domain) =", df.reg_domain.nunique(), "| n_hosts =", df.host.nunique(), "| empty host rows =", int((df.host == "").sum()))

# %% [markdown]
# ### A.3 Leakage audit — what is dropped, what is kept, and why
# Three leakage vectors are examined: (1) **identifiers** that let a model memorise a site, (2) **collection artefacts** that reveal *which source list* a URL came from instead of
# whether it is phishing, and (3) **TLD / source-bias** (some TLDs are almost entirely one class in this corpus).

# %%
# phishing rate per TLD for the 15 largest TLDs: reveals source bias (e.g. .ru/.br almost all phishing)
tld_stats = df.groupby("tld")["y"].agg(["size", "mean"]).sort_values("size", ascending=False).head(15)
# Figure 1: TLD bias (left) and class means of the artefact-candidate features (right)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
# left panel: phishing share per TLD
sns.barplot(x=tld_stats.index, y=tld_stats["mean"], ax=ax[0], color="#c0392b"); ax[0].set_ylabel("share of phishing"); ax[0].set_title("Phishing rate by TLD (15 largest TLDs)")
# right panel: class means of the four artefact-candidate features
art = df.groupby("y")[[c for c in FEATS_ALL if c.startswith("art_")]].mean().T; art.columns = ["benign", "phishing"]
art.plot.bar(ax=ax[1], color=["#2c7fb8", "#c0392b"]); ax[1].set_title("Artefact-candidate features: mean per class"); plt.tight_layout()
# write the figure to figures/
plt.savefig(FIG / "A3_leakage_audit.png", dpi=140); plt.close()
display(tld_stats.round(3))
# univariate ROC-AUC of every feature (direction-free) to check that no single feature is a leak
uni_auc = pd.Series({c: roc_auc_score(df.y, Xall[c]) for c in FEATS_ALL if Xall[c].nunique() > 1}); uni_auc = (uni_auc - .5).abs() + .5
print("Strongest single-feature ROC-AUCs (direction-free):"); display(uni_auc.sort_values(ascending=False).head(8).round(3).to_frame("AUC"))

# %% [markdown]
# **Findings → decisions** (every column is accounted for):
#
# | Column(s) | Decision | Justification |
# |---|---|---|
# | `URL`, `Label` | **drop** (`Label`→`y` target) | raw string = perfect identifier; memorisable |
# | `host`, `reg_domain` | **drop as inputs; keep as GROUP key** | identifiers; used only to build leak-free splits |
# | `tld` | **drop as input; keep as shift key** | TLD identity is a *source-bias shortcut* (`.ru/.br/.cn` ≈ 93–98 % phishing, `.edu/.gov` ≈ 0 %); a model using it learns dataset provenance, not phishing semantics. Only `tld_len` (structural) is retained |
# | `art_has_scheme` | **drop** | near-constant (≈0.1 %) – almost no URL has a scheme in this corpus |
# | `art_starts_www`, `art_ends_slash`, `art_has_path` | **drop** | collection-protocol artefacts: class means differ because of how the two source lists were *formatted/scraped* (leading `www.`, trailing `/`, bare-host URLs), not because of malicious intent. They would not transfer to URLs from another feed |
# | the 43 remaining lexical features (lengths, character counts/ratios, entropy, host structure, path/query structure, suspicious-keyword and brand-impersonation flags) | **keep** | computed from the string alone, none is an identifier. Each has only a weak single-feature AUC (≤ 0.67) so no single feature is a leak; a *train-only* correlation prune (|ρ| > 0.98) is applied after splitting |
#
# Burst-type leakage (e.g. 13 k Wikipedia URLs, 52 identical-pattern `tor2web` URLs) is neutralised by the **domain-grouped split** below.

# %%
# artefact features and constant columns are removed from the model inputs
DROP_ART = [c for c in FEATS_ALL if c.startswith("art_")]
FEATS = [c for c in FEATS_ALL if c not in DROP_ART and c not in const_cols]
print(len(FEATS), "candidate model features retained;", len(DROP_ART) + len(const_cols), "dropped from the numeric block")
# column-level decision table (drop / target / group key / shift key), saved to results/
decision = pd.DataFrame({"column": ["URL", "Label", "host", "reg_domain", "tld"] + DROP_ART + const_cols,
                         "decision": ["drop (identifier)", "target", "drop -> group key", "drop -> group key", "drop -> shift key"] + ["drop (artefact)"] * len(DROP_ART) + ["drop (constant)"] * len(const_cols)})
decision.to_csv(RES / "A3_feature_decisions.csv", index=False)

# %% [markdown]
# ### A.4 Leak-free 70 / 15 / 15 split by registered domain + regime-shift slice
# 1. **Shift slice first:** every URL whose TLD ∈ {`au`, `de`, `info`, `uk`} (mixed-label regimes) is removed and held aside — never used to fit, tune, scale, or choose thresholds.
# 2. Remaining rows → `StratifiedGroupKFold(n_splits=20, shuffle=True)` with `groups = registered domain`; 14 folds → Train, 3 → Validation, 3 → Test. All URLs of one domain end up in exactly one split, and class balance is approximately preserved.

# %%
# regime-shift slice: whole TLD families that are held out of Train/Val/Test completely
SHIFT_TLDS = ["au", "de", "info", "uk"]
is_shift = df.tld.isin(SHIFT_TLDS)
# split the data into the shift slice and the 'core' used for 70/15/15 splitting
shift_df = df[is_shift].copy(); core = df[~is_shift].reset_index(drop=True)
# grouped, stratified 20-fold split: every registered domain falls into exactly one fold
sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
# assign a fold id to each row (-1 = not yet assigned)
fold = np.full(len(core), -1)
for k, (_, idx) in enumerate(sgkf.split(core, core.y, groups=core.reg_domain)): fold[idx] = k
# 14 folds -> Train (70 %), 3 -> Validation (15 %), 3 -> Test (15 %)
core["split"] = np.where(fold < 14, "train", np.where(fold < 17, "val", "test"))
# the three disjoint data frames
tr, va, te = (core[core.split == s].copy() for s in ["train", "val", "test"])

# --- proof of zero overlap on every key
rows = []
parts = {"train": tr, "val": va, "test": te, "shift": shift_df}
names = list(parts)
# count keys shared by every pair of splits (must all be zero)
for key in ["reg_domain", "host", "URL"]:
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            rows.append({"key": key, "pair": f"{names[i]} ∩ {names[j]}", "overlap": len(set(parts[names[i]][key]) & set(parts[names[j]][key]))})
# pivot table of overlaps; every cell must be 0 (printed as Table 5)
ov = pd.DataFrame(rows); display(ov.pivot(index="pair", columns="key", values="overlap"))
assert ov.overlap.sum() == 0, "LEAK: group/URL overlap between splits!"
print("✔ zero overlap of registered-domain, host and URL keys across Train / Val / Test / Shift")

# --- class distribution shift between splits
# split sizes, class counts, phishing rate and number of domains per split (Table 6)
dist = pd.DataFrame({n: {"rows": len(p), "row_share_of_core": len(p) / len(core) if n != "shift" else np.nan, "phishing": int(p.y.sum()), "benign": int((1 - p.y).sum()),
                          "phishing_rate": p.y.mean(), "n_domains": p.reg_domain.nunique()} for n, p in parts.items()}).T
display(dist.round(4)); dist.to_csv(RES / "A4_split_distribution.csv")
print("Row fractions of the 70/15/15 core:", {n: round(len(p) / len(core), 4) for n, p in parts.items() if n != "shift"})

# --- rare / low-support phishing sub-populations across splits
# flags for rare phishing sub-populations; checks that each split contains them
def rare_flags(d):
    return pd.DataFrame({"IP-address host": d.host_is_ip == 1, "'@' in URL": d.n_at_url > 0, "%-encoded (obfuscated)": d.n_pct_enc > 0,
                         "brand in path, not in domain": d.brand_in_path_not_domain == 1, "explicit port": d.has_port == 1})
# count rare phishing sub-populations in every split
rare = {n: rare_flags(p[p.y == 1]).sum() for n, p in parts.items()}
display(pd.DataFrame(rare).assign(note="phishing URLs only"))
# Figure 2: class counts and phishing rate per split
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
dist[["phishing", "benign"]].astype(int).plot.bar(stacked=True, ax=ax[0], color=["#c0392b", "#2c7fb8"], rot=0); ax[0].set_title("Class counts per split")
dist["phishing_rate"].astype(float).plot.bar(ax=ax[1], color="#555", rot=0); ax[1].set_title("Phishing rate per split"); plt.tight_layout()
plt.savefig(FIG / "A4_split_distribution.png", dpi=140); plt.close()

# %% [markdown]
# ### A.5 Empirical proof that grouping matters (leakage probe)
# Two probes using a *small* HistGradientBoosting model (identical hyper-parameters):
# * **random-row split vs domain-grouped split** — a gap in Test PR-AUC is the memorisation inflation a naive split would have produced;
# * **TLD-only target-encoding model** — shows how much "signal" is pure source bias.

# %%
# small fixed-hyper-parameter HistGradientBoosting used only for the leakage probe
def quick_hgb(Xa, ya, Xb, yb):
    m = HistGradientBoostingClassifier(max_depth=8, learning_rate=0.1, max_iter=100, random_state=0).fit(Xa, ya)
    return average_precision_score(yb, m.predict_proba(Xb)[:, 1])
# random 70/15/15 ROW split (leaky baseline) to compare against the domain-grouped split
rng = np.random.RandomState(0); perm = rng.permutation(len(core)); n1, n2 = int(.7 * len(core)), int(.85 * len(core))
# rows of the random split: first 70 % train, last 15 % test
rtr, rte = core.iloc[perm[:n1]], core.iloc[perm[n2:]]
# PR-AUC with the random split
ap_random = quick_hgb(rtr[FEATS], rtr.y, rte[FEATS], rte.y)
# PR-AUC with the domain-grouped split (our split)
ap_group = quick_hgb(tr[FEATS], tr.y, te[FEATS], te.y)
# TLD-only model: Train phishing rate per TLD used as score; unseen TLD -> global rate
te_rate = tr.groupby("tld").y.mean(); gm = tr.y.mean()
tld_score = te.tld.map(te_rate).fillna(gm)
# collect the three probe results into one table (Table 7)
probe = pd.DataFrame({"Test PR-AUC": {"HGB, RANDOM row split (leaky)": ap_random, "HGB, DOMAIN-grouped split (ours)": ap_group,
                                       "TLD-only target-encoding (source-bias shortcut)": average_precision_score(te.y, tld_score)}})
display(probe.round(4)); probe.to_csv(RES / "A5_leakage_probe.csv")
print(f"Naive random split inflates PR-AUC by {ap_random - ap_group:+.4f} through domain memorisation.")

# %% [markdown]
# ### A.6 Pre-processing fitted on Train only
# Steps (all *fitted on Train, applied to Val / Test / Shift*): (i) `log1p` on non-negative count/length features (stateless), (ii) train-only correlation prune (|ρ| > 0.98),
# (iii) `SimpleImputer(median)`, (iv) `RobustScaler`, (v) clip to ±10 (stateless guard against extreme URL lengths).

# %%
# features that must NOT be log-transformed: binary flags, ratios and entropies
BINARY_OR_RATIO = [c for c in FEATS if df[c].dropna().isin([0, 1]).all() or "ratio" in c or c.endswith("entropy")]
# count/length features get log1p to tame heavy tails
LOGC = [c for c in FEATS if c not in BINARY_OR_RATIO]
# stateless log1p transform of the count/length features
def log_tf(d):
    X = d[FEATS].astype(float).copy(); X[LOGC] = np.log1p(X[LOGC].clip(lower=0)); return X
# transformed Train matrix; every statistic below is computed on Train only
Xtr_raw = log_tf(tr)
# train-only correlation prune: drop one feature of every pair with |rho| > 0.98
corr = Xtr_raw.corr().abs(); upper = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool))
PRUNED = [c for c in upper.columns if (upper[c] > 0.98).any()]
# features that survive the prune
KEEP = [c for c in FEATS if c not in PRUNED]
# remove columns that are near-constant (>= 99.9 % one value) on Train
nc_train = [c for c in KEEP if Xtr_raw[c].value_counts(normalize=True).iloc[0] >= 0.999]
KEEP = [c for c in KEEP if c not in nc_train]
print(f"train-only correlation prune dropped {PRUNED}; near-constant on train dropped {nc_train}\nFINAL FEATURE COUNT = {len(KEEP)}")
# fit median imputer and robust (median/IQR) scaler on Train ONLY
imp = SimpleImputer(strategy="median").fit(Xtr_raw[KEEP]); scl = RobustScaler().fit(imp.transform(Xtr_raw[KEEP]))
# full pre-processing pipeline: log1p -> impute -> scale -> clip to [-10, 10]; applied to every split
def prep(d):
    Z = scl.transform(imp.transform(log_tf(d)[KEEP])); return np.clip(Z, -10, 10).astype(np.float32)
# final float32 matrices for Train / Validation / Test / Shift
Xtr, Xva, Xte, Xsh = prep(tr), prep(va), prep(te), prep(shift_df)
# matching label vectors
ytr, yva, yte, ysh = (a.y.values.astype(np.float32) for a in (tr, va, te, shift_df))
# sanity checks: imputer and scaler statistics must come from Train
assert np.allclose(imp.statistics_, Xtr_raw[KEEP].median().values), "imputer must be fitted on Train"
assert np.allclose(scl.center_, np.median(imp.transform(Xtr_raw[KEEP]), axis=0)), "scaler must be fitted on Train"
print("✔ imputer & scaler statistics equal Train medians/IQR; Val/Test/Shift only transformed.")
print("shapes:", Xtr.shape, Xva.shape, Xte.shape, Xsh.shape, "| NaN after prep:", int(np.isnan(Xtr).sum() + np.isnan(Xte).sum()))
# save the final feature list for reproducibility
json.dump({"features": KEEP, "log1p_cols": [c for c in LOGC if c in KEEP]}, open(RES / "final_features.json", "w"), indent=1)
# %% [markdown]
# ## Shared evaluation protocol
# * **Operating threshold** for *every* model: on the **Validation** set pick the highest-recall threshold whose FPR ≤ 2 % (`pick_threshold`); the threshold is then **locked** for Test / Shift / Perturbed sets.
#   (PR-AUC is threshold-free and is the primary metric.)
# * **Regime-shift sets:** (a) *Unseen-TLD slice* (`.au .de .info .uk`, never seen anywhere) and (b) *Evasion-perturbed Test*: Test benign URLs unchanged, each Test phishing URL gets a benign-looking decoy suffix
#   `/about/contact/help/index.html?lang=en` (lengthens the URL, dilutes digit/special-character ratios, adds an `.html` extension) and features are **re-extracted**.
# * **Compute cost:** training seconds (1 CPU thread-budget of this machine), inference ms per 1,000 *pre-extracted* feature vectors (median of 5 runs over 20 k test rows), and — for deployment honesty — feature-extraction ms per 1,000 raw URLs.

# %%
# evasion-style perturbation: append a benign-looking decoy path to a phishing URL
def perturb(u): return u.rstrip("/") + "/about/contact/help/index.html?lang=en"
# perturb only phishing URLs of the Test set; benign URLs stay unchanged
te_pert = te.copy()
te_pert["URL_p"] = np.where(te_pert.y == 1, te_pert.URL.map(perturb), te_pert.URL)
# re-extract features from the perturbed URLs and pre-process them with the Train-fitted pipeline
fp = build_feature_frame(te_pert["URL_p"]); Xpe = prep(fp); ype = yte.copy()
# measure feature-extraction cost (ms per 1,000 raw URLs)
t0 = time.perf_counter(); _ = build_feature_frame(te.URL.head(5000)); fe_ms = (time.perf_counter() - t0) / 5000 * 1e6
print(f"feature extraction cost ≈ {fe_ms:.1f} ms per 1,000 raw URLs (single thread)")
# all evaluation sets: Validation (threshold choice), Test, unseen-TLD Shift and perturbed Test
SETS = {"val": (Xva, yva), "test": (Xte, yte), "shift_tld": (Xsh, ysh), "test_perturbed": (Xpe, ype)}
print({k: (v[0].shape, round(float(v[1].mean()), 3)) for k, v in SETS.items()})

REG = {}          # model key -> dict(seed -> record)
# score every set, lock the validation threshold, compute metrics + cost and store the record
def register(name, seed, predict, train_s, params=None, extra=None):
    # probabilities for every evaluation set
    P = {k: predict(X) for k, (X, _) in SETS.items()}
    # operating threshold chosen on Validation only (max recall s.t. FPR <= 2 %) and then locked
    thr = M.pick_threshold(yva, P["val"], MAX_FPR)
    rec = {"P": P, "thr": thr, "train_s": train_s, "infer_ms_per_1k": M.latency_ms_per_1000(predict, Xte), "params": params,
           "metrics": {k: M.evaluate(SETS[k][1], P[k], thr) for k in SETS}}
    rec.update(extra or {}); REG.setdefault(name, {})[seed] = rec
    return rec

# %% [markdown]
# ## Part B — Classical baselines & validation tuning
# ### B.1 Logistic Regression (`class_weight='balanced'`, tune `C` on validation PR-AUC)

# %%
# tune the inverse regularisation strength C on validation PR-AUC
lr_rows = []
for C in [0.001, 0.01, 0.1, 1, 10]:
    # fit a class-balanced logistic regression and time it
    t = time.perf_counter(); m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Xtr, ytr); dt = time.perf_counter() - t
    lr_rows.append({"C": C, "val_PR_AUC": average_precision_score(yva, m.predict_proba(Xva)[:, 1]), "fit_s": dt, "model": m})
# Table 8: tuning results for Logistic Regression
lr_tab = pd.DataFrame(lr_rows); display(lr_tab.drop(columns="model").round(4))
# select the C with the highest validation PR-AUC
best_lr = lr_tab.loc[lr_tab.val_PR_AUC.idxmax()]; print("best C =", best_lr.C)
lr_model = best_lr.model
# register LR (deterministic, so one seed is enough)
register("Logistic Regression", 0, lambda X: lr_model.predict_proba(X)[:, 1], best_lr.fit_s, params=Xtr.shape[1] + 1)
lr_tab.drop(columns="model").to_csv(RES / "B1_lr_tuning.csv", index=False)

# %% [markdown]
# ### B.2 HistGradientBoostingClassifier (tune `max_depth`, `learning_rate`, `l2_regularization` on validation PR-AUC)

# %%
# hyper-parameter grid for HistGradientBoosting: depth x learning rate x L2
import itertools
grid = list(itertools.product([6, 10], [0.05, 0.1], [0.0, 1.0])) if not QUICK else [(6, 0.1, 0.0), (10, 0.1, 1.0)]
# factory for the boosted-tree model (class-balanced, 200 iterations, 63 leaves, 80 % feature sub-sampling)
def mk_hgb(d, lr_, l2, seed): return HistGradientBoostingClassifier(max_depth=d, learning_rate=lr_, l2_regularization=l2, max_iter=200, max_leaf_nodes=63, min_samples_leaf=50,
                                                                      max_features=0.8, class_weight="balanced", early_stopping=False, random_state=seed)
# grid search on validation PR-AUC (seed 42)
hg_rows = []
for d_, l_, l2 in grid:
    t = time.perf_counter(); m = mk_hgb(d_, l_, l2, 42).fit(Xtr, ytr); dt = time.perf_counter() - t
    hg_rows.append({"max_depth": d_, "learning_rate": l_, "l2": l2, "val_PR_AUC": average_precision_score(yva, m.predict_proba(Xva)[:, 1]), "fit_s": dt})
    print(hg_rows[-1])
# Table 9: tuning grid
hg_tab = pd.DataFrame(hg_rows); display(hg_tab.round(4)); hg_tab.to_csv(RES / "B2_hgb_tuning.csv", index=False)
# best configuration by validation PR-AUC
bh = hg_tab.loc[hg_tab.val_PR_AUC.idxmax()]; print("best:", dict(bh))
# retrain the best configuration with three seeds and register each run
hgb_models = {}
for s in SEEDS:
    t = time.perf_counter(); m = mk_hgb(int(bh.max_depth), float(bh.learning_rate), float(bh.l2), s).fit(Xtr, ytr); dt = time.perf_counter() - t
    hgb_models[s] = m; register("HistGradientBoosting", s, (lambda mm: (lambda X: mm.predict_proba(X)[:, 1]))(m), dt, params=None)
    print(f"seed {s}: train {dt:.1f}s | test PR-AUC {REG['HistGradientBoosting'][s]['metrics']['test']['pr_auc']:.4f}")

# %% [markdown]
# ## Part C — PyTorch residual MLP, imbalance handling, early stopping, calibrated threshold
# **Architecture (`models.PhishMLP`).** `Linear(d→128)` → 2 × **pre-norm residual bottleneck blocks** (`BatchNorm1d → Linear(128→64) → GELU → Dropout → Linear(64→128) → Dropout`, added to the skip path) → `BatchNorm1d → GELU → Dropout → Linear(128→1)`.
# That is ≥ 2 hidden layers (in fact 6 linear layers), GELU non-linearity, BatchNorm, Dropout.
# **Explicit design choices:** (1) *residual bottleneck* — tabular lexical features have mostly weak, additive effects plus a few interactions; the identity path keeps the easy linear signal (which LR already captures) while the 128→64→128 bottleneck forces the interactions
# through a narrow, regularised channel; (2) *cosine-annealed AdamW* — smooth LR decay stabilises the PR-AUC-based early stopping; (3) *class-weighted BCE* `pos_weight = N_neg/N_pos` (≈ 3.7 here, 21 % positives) and optionally focal loss.
# Early stopping monitors **validation PR-AUC** (patience 6) and **restores the best checkpoint**.

# %%
# epoch budgets: short for tuning, full for final training
EP_TUNE, EP_FULL = (3, 4) if QUICK else (12, 40)
# MLP tuning grid: learning rate x weight decay (weighted BCE loss)
cfgs = [dict(lr=1e-3, weight_decay=1e-4), dict(lr=3e-3, weight_decay=1e-4), dict(lr=1e-3, weight_decay=1e-2), dict(lr=3e-3, weight_decay=1e-2)]
tune_rows = []
for c in cfgs:
    m, h, dt = M.train_mlp(Xtr, ytr, Xva, yva, seed=42, epochs=EP_TUNE, patience=4, **c)
    tune_rows.append({**c, "loss": "bce", "best_val_PR_AUC": max(x["val_pr_auc"] for x in h), "epochs_run": len(h), "train_s": dt}); print(tune_rows[-1])
# best (lr, weight decay) so far; now compare BCE with focal loss at that setting
b = max(tune_rows, key=lambda r: r["best_val_PR_AUC"])
for lossname in ["focal"]:
    m, h, dt = M.train_mlp(Xtr, ytr, Xva, yva, seed=42, epochs=EP_TUNE, patience=4, lr=b["lr"], weight_decay=b["weight_decay"], loss=lossname)
    tune_rows.append({"lr": b["lr"], "weight_decay": b["weight_decay"], "loss": lossname, "best_val_PR_AUC": max(x["val_pr_auc"] for x in h), "epochs_run": len(h), "train_s": dt}); print(tune_rows[-1])
# Table 10: MLP tuning results
tune_df = pd.DataFrame(tune_rows); display(tune_df.round(4)); tune_df.to_csv(RES / "C2_mlp_tuning.csv", index=False)
# select the configuration with the best validation PR-AUC
best = tune_df.loc[tune_df.best_val_PR_AUC.idxmax()]; BEST = dict(lr=float(best.lr), weight_decay=float(best.weight_decay), loss=str(best["loss"]))
print("selected MLP hyper-parameters:", BEST)

# %% [markdown]
# ### C.3 Final training (3 seeds) with early stopping + checkpoint restore

# %%
# final training with three seeds, early stopping (patience 6) and best-checkpoint restore
HIST = {}; MLPS = {}
for s in SEEDS:
    # train one MLP per seed, early stopping on validation PR-AUC
    m, h, dt = M.train_mlp(Xtr, ytr, Xva, yva, seed=s, epochs=EP_FULL, patience=6, **BEST)
    HIST[s] = pd.DataFrame(h); MLPS[s] = m
    # score all sets, lock the validation threshold and store metrics / cost
    register("PyTorch MLP", s, (lambda mm: (lambda X: M.predict_proba(mm, X)))(m), dt, params=M.count_params(m), extra={"epochs_run": len(h), "best_epoch": int(np.argmax([x["val_pr_auc"] for x in h]) + 1)})
    # log epochs run, best epoch, locked threshold, test PR-AUC and parameter count
    r = REG["PyTorch MLP"][s]; print(f"seed {s}: {len(h)} epochs (best {r['best_epoch']}), train {dt:.0f}s, thr={r['thr']:.3f}, test PR-AUC={r['metrics']['test']['pr_auc']:.4f}, params={r['params']:,}")
# Figure 3: learning curves of seed 42 (train loss, validation BCE, validation PR-AUC)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8)); h = HIST[42]
# left: training loss; middle: unweighted validation BCE; right: validation PR-AUC with the restored checkpoint
ax[0].plot(h.epoch, h.train_loss, label="train (class-weighted loss)"); ax[0].set_title("Train loss"); ax[0].set_xlabel("epoch")
ax[1].plot(h.epoch, h.val_loss, c="C1"); ax[1].set_title("Validation BCE (unweighted)"); ax[1].set_xlabel("epoch")
ax[2].plot(h.epoch, h.val_pr_auc, c="C2"); ax[2].axvline(REG["PyTorch MLP"][42]["best_epoch"], ls="--", c="k", label="restored checkpoint"); ax[2].set_title("Validation PR-AUC (early-stopping metric)"); ax[2].legend(); ax[2].set_xlabel("epoch")
plt.tight_layout(); plt.savefig(FIG / "C_learning_curves.png", dpi=140); plt.close()
HIST[42].to_csv(RES / "C3_history_seed42.csv", index=False)

# %% [markdown]
# ### C.4 Validation-calibrated operating threshold (no blind 0.5)

# %%
# validation threshold sweep for the seed-42 MLP: precision / recall / FPR / macro-F1 versus threshold
r = REG["PyTorch MLP"][42]; pv = r["P"]["val"]; ths = np.linspace(0.02, 0.98, 97)
sw = pd.DataFrame([{"thr": t, **{k: M.evaluate(yva, pv, t)[k] for k in ["precision", "recall", "fpr", "macro_f1"]}} for t in ths])
# Figure 4: threshold sweep (left) and Test precision-recall curves (right)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for k, c in [("precision", "C0"), ("recall", "C2"), ("fpr", "C3"), ("macro_f1", "C4")]: ax[0].plot(sw.thr, sw[k], label=k, c=c)
ax[0].axvline(r["thr"], c="k", ls="--", label=f"chosen {r['thr']:.3f}"); ax[0].axhline(MAX_FPR, c="C3", ls=":", lw=1); ax[0].axvline(0.5, c="grey", ls=":", label="naive 0.5"); ax[0].legend(); ax[0].set_xlabel("threshold"); ax[0].set_title("Validation threshold sweep (MLP, seed 42)")
# PR curves of the three models on Test
for nm, c in [("Logistic Regression", "C1"), ("HistGradientBoosting", "C2"), ("PyTorch MLP", "C0")]:
    rr = REG[nm][0 if nm == "Logistic Regression" else 42]; p_, r_, _ = precision_recall_curve(yte, rr["P"]["test"]); ax[1].plot(r_, p_, c=c, label=f"{nm} (AP={rr['metrics']['test']['pr_auc']:.3f})")
ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Test PR curves"); ax[1].legend(); plt.tight_layout(); plt.savefig(FIG / "C4_threshold_and_pr.png", dpi=140); plt.close()
# Table 11: locked validation threshold versus naive 0.5 (validation and test recall / FPR)
chk = pd.DataFrame({"threshold": {"locked from val": r["thr"], "naive 0.5": 0.5}, 
                    "val recall": {"locked from val": M.evaluate(yva, pv, r["thr"])["recall"], "naive 0.5": M.evaluate(yva, pv, .5)["recall"]},
                    "val FPR": {"locked from val": M.evaluate(yva, pv, r["thr"])["fpr"], "naive 0.5": M.evaluate(yva, pv, .5)["fpr"]},
                    "TEST recall": {"locked from val": r["metrics"]["test"]["recall"], "naive 0.5": M.evaluate(yte, r["P"]["test"], .5)["recall"]},
                    "TEST FPR": {"locked from val": r["metrics"]["test"]["fpr"], "naive 0.5": M.evaluate(yte, r["P"]["test"], .5)["fpr"]}})
display(chk.round(4))

# %% [markdown]
# ## Part D — Multi-seed benchmark, regime-shift stress test, error analysis
# ### D.1 Multi-seed evaluation table (Test set, thresholds locked from Validation)

# %%
# models compared in Part D
MODELS = ["Logistic Regression", "HistGradientBoosting", "PyTorch MLP"]
# mean and population std of a metric over the seeds of one model
def agg(name, split, key):
    v = np.array([REG[name][s]["metrics"][split][key] for s in REG[name]]); return v.mean(), v.std(ddof=0)
# build the multi-seed table (Table 12): formatted strings for display and numeric values for CSV
rows, rows_num = [], []
for nm in MODELS:
    # one table row per model: formatted strings (row) and numeric values (rn)
    row, rn = {"Model": nm, "#seeds": len(REG[nm])}, {"Model": nm}
    # test-set metrics as mean +- std over seeds
    for k, lab in [("pr_auc", "PR-AUC"), ("precision", "Precision"), ("recall", "Recall"), ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted-F1"), ("fpr", "FPR")]:
        mu, sd = agg(nm, "test", k); row[lab] = f"{mu:.4f} ± {sd:.4f}"; rn[lab + "_mean"] = mu; rn[lab + "_std"] = sd
    # cost metrics: training time and inference time per 1,000 vectors
    for k, lab in [("train_s", "Train time (s)"), ("infer_ms_per_1k", "Inference (ms/1k flows)")]:
        v = np.array([REG[nm][s][k] for s in REG[nm]]); row[lab] = f"{v.mean():.2f} ± {v.std():.2f}"; rn[lab + "_mean"] = v.mean(); rn[lab + "_std"] = v.std()
    # parameter count (n/a for tree ensembles)
    row["Trainable params"] = f"{REG[nm][list(REG[nm])[0]]['params']:,}" if REG[nm][list(REG[nm])[0]]["params"] else "n/a (trees)"
    rows.append(row); rows_num.append(rn)
# show the table and save it as CSV / Markdown
main_tab = pd.DataFrame(rows); display(main_tab); main_tab.to_csv(RES / "D1_multiseed_table.csv", index=False)
pd.DataFrame(rows_num).to_csv(RES / "D1_multiseed_numeric.csv", index=False)
open(RES / "D1_multiseed_table.md", "w").write(main_tab.to_markdown(index=False))
print(f"Locked thresholds (MLP seeds): {[round(REG['PyTorch MLP'][s]['thr'], 3) for s in SEEDS]} | HGB: {[round(REG['HistGradientBoosting'][s]['thr'], 3) for s in SEEDS]} | LR: {REG['Logistic Regression'][0]['thr']:.3f}")
print(f"(+ {fe_ms:.0f} ms per 1,000 URLs for feature extraction, shared by all three models.)  LR / MLP-seed variance: LR is deterministic ⇒ std = 0.")

# %% [markdown]
# ### D.2 Distribution / regime-shift stress test

# %%
# stress test: evaluate every model on Test, unseen-TLD slice and perturbed Test with LOCKED thresholds
shift_rows = []
for nm in MODELS:
    # one row per (model, slice) with mean and std of each metric
    for split in ["test", "shift_tld", "test_perturbed"]:
        row = {"Model": nm, "Slice": split}
        for k in ["pr_auc", "recall", "fpr", "macro_f1"]:
            mu, sd = agg(nm, split, k); row[k] = mu; row[k + "_sd"] = sd
        shift_rows.append(row)
# long table with mean and std per (model, slice, metric)
sh = pd.DataFrame(shift_rows)
# wide view (Table 13) and degradation relative to the Test slice
piv = sh.pivot(index="Model", columns="Slice", values=["pr_auc", "recall", "fpr"]).round(4); display(piv)
# Delta of PR-AUC / recall / FPR relative to the in-regime Test slice
deg = pd.DataFrame({nm: {f"ΔPR-AUC ({s})": sh[(sh.Model == nm) & (sh.Slice == s)].pr_auc.item() - sh[(sh.Model == nm) & (sh.Slice == "test")].pr_auc.item() for s in ["shift_tld", "test_perturbed"]}
                    | {f"ΔRecall ({s})": sh[(sh.Model == nm) & (sh.Slice == s)].recall.item() - sh[(sh.Model == nm) & (sh.Slice == "test")].recall.item() for s in ["shift_tld", "test_perturbed"]}
                    | {f"ΔFPR ({s})": sh[(sh.Model == nm) & (sh.Slice == s)].fpr.item() - sh[(sh.Model == nm) & (sh.Slice == "test")].fpr.item() for s in ["shift_tld", "test_perturbed"]} for nm in MODELS}).T
# show and save the degradation table
display(deg.round(4)); sh.to_csv(RES / "D2_shift_table.csv", index=False); deg.to_csv(RES / "D2_degradation.csv")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
# Figure 6: PR-AUC, recall and FPR for every model and slice
for a, k, t in zip(ax, ["pr_auc", "recall", "fpr"], ["PR-AUC", "Recall @ locked thr", "FPR @ locked thr"]):
    sns.barplot(data=sh, x="Slice", y=k, hue="Model", ax=a); a.set_title(t); a.set_xlabel("")
    if k != "pr_auc": a.legend_.remove()
plt.tight_layout(); plt.savefig(FIG / "D2_shift_stress.png", dpi=140); plt.close()
# sizes of the shift slice and the perturbed test set
print("shift slice: n =", len(ysh), "phishing rate =", round(float(ysh.mean()), 3), "| perturbed test: n_phishing =", int(ype.sum()))

# %% [markdown]
# ### D.3 Confusion matrices (Test, seed-42 representatives, locked thresholds)

# %%
# Figure 5: confusion matrices of the seed-42 models (LR seed 0) at the locked thresholds
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
# draw one confusion matrix per model
for a, nm in zip(ax, MODELS):
    rr = REG[nm][0 if nm == "Logistic Regression" else 42]; mt = rr["metrics"]["test"]
    cm = np.array([[mt["tn"], mt["fp"]], [mt["fn"], mt["tp"]]]); sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=a, xticklabels=["pred benign", "pred phishing"], yticklabels=["true benign", "true phishing"])
    a.set_title(f"{nm}\nthr={rr['thr']:.3f}")
plt.tight_layout(); plt.savefig(FIG / "D3_confusion_matrices.png", dpi=140); plt.close()
# the same counts as a table
display(pd.DataFrame({nm: {k: REG[nm][0 if nm == "Logistic Regression" else 42]["metrics"]["test"][k] for k in ["tn", "fp", "fn", "tp"]} for nm in MODELS}))

# %% [markdown]
# ### D.4 Deep error analysis
# Helper: robust-scaled medians of key features for error populations, plus a **k-NN purity probe** (fraction of the 25 nearest *Train* neighbours that are phishing) that measures the local class overlap — a direct proxy for feature-space geometry.

# %%
# --- error analysis helpers (D.4): feature subset, predictions of both strong models, k-NN purity probe
from sklearn.neighbors import NearestNeighbors
# interpretable features used to profile the error populations
KEYF = ["url_len", "n_slash_url", "n_susp_kw_url", "digit_ratio_url", "host_len", "n_dots_host", "n_params", "url_entropy", "n_path_segs", "host_is_ip"]
# seed-42 records of MLP and HGB
mlp, hgb = REG["PyTorch MLP"][42], REG["HistGradientBoosting"][42]
# error table: Test rows with the scores of the three models
E = te.reset_index(drop=True).copy(); E["p_mlp"] = mlp["P"]["test"]; E["p_hgb"] = hgb["P"]["test"]; E["p_lr"] = REG["Logistic Regression"][0]["P"]["test"]
# hard predictions at the locked thresholds
E["pred_mlp"] = (E.p_mlp >= mlp["thr"]).astype(int); E["pred_hgb"] = (E.p_hgb >= hgb["thr"]).astype(int)
# exact k-NN index over scaled Train vectors (k = 25)
nn_ = NearestNeighbors(n_neighbors=25, algorithm="brute", n_jobs=1).fit(Xtr)
# fraction of phishing among the 25 nearest Train neighbours = local class overlap (sampled to 400 points)
def knn_phish_frac(idx, cap=400):
    idx = np.random.RandomState(0).choice(idx, min(cap, len(idx)), replace=False)
    _, nb = nn_.kneighbors(Xte[idx]); return float(ytr[nb].mean())
# helper: top-n rows of a subset, URL truncated to 95 characters
def show(sub, n=8, by="p_mlp", asc=True):
    return sub.sort_values(by, ascending=asc).head(n)[["URL", "p_mlp", "p_hgb"]].assign(URL=lambda d: d.URL.str.slice(0, 95)).round(3)
# the four outcome populations of the MLP
TP = E[(E.y == 1) & (E.pred_mlp == 1)]; FN = E[(E.y == 1) & (E.pred_mlp == 0)]; FP = E[(E.y == 0) & (E.pred_mlp == 1)]; TN = E[(E.y == 0) & (E.pred_mlp == 0)]
# Table 14: median feature values per outcome population
prof = pd.DataFrame({n: g[KEYF].median() for n, g in [("TN (benign ok)", TN), ("FP (benign flagged)", FP), ("FN (phish missed)", FN), ("TP (phish caught)", TP)]}).round(3)
print(f"MLP test errors: FN={len(FN):,}  FP={len(FP):,}"); display(prof)
# k-NN purity of each population
purity = pd.Series({"TP": knn_phish_frac(TP.index.values), "FN": knn_phish_frac(FN.index.values), "FP": knn_phish_frac(FP.index.values), "TN": knn_phish_frac(TN.index.values)}, name="mean phishing share among 25 nearest Train neighbours")
display(purity.round(3).to_frame()); prof.to_csv(RES / "D4_error_profiles.csv"); purity.to_csv(RES / "D4_knn_purity.csv")

# %% [markdown]
# **Case 1 — phishing missed as BENIGN (false negatives of the MLP)**

# %%
print("Most confidently-benign missed phishing URLs:"); display(show(FN, 10))
# recall of MLP and HGB on rare, structurally odd phishing sub-populations
sub = E[E.y == 1].assign(**rare_flags(E[E.y == 1]).astype(int).to_dict("series"))
# (recall, support) per sub-population
rec_by = {c: (sub[sub[c] == 1].pred_mlp.mean() if (sub[c] == 1).any() else np.nan, int((sub[c] == 1).sum())) for c in rare_flags(E[E.y == 1]).columns}
# final table with MLP and HGB recall
recdf = pd.DataFrame(rec_by, index=["MLP recall", "support"]).T; recdf.loc["ALL phishing"] = [E[E.y == 1].pred_mlp.mean(), int((E.y == 1).sum())]
# add HGB recall for the same sub-populations
recdf["HGB recall"] = [sub[sub[c] == 1].pred_hgb.mean() if c in rec_by and (sub[c] == 1).any() else E[E.y == 1].pred_hgb.mean() for c in list(rec_by) + ["ALL phishing"]]; display(recdf.round(3))
# registered domains that contribute most missed phishing URLs
fn_dom = FN.reg_domain.value_counts().head(8); print("Domains contributing most FNs:"); display(fn_dom.to_frame("FN"))

# %% [markdown]
# **Case 2 — high-volume benign bursts causing false positives**

# %%
print("Highest-scoring benign URLs (false positives):"); display(show(FP, 10, asc=False))
# false positives concentrated in a few benign domains
dom_fp = FP.reg_domain.value_counts(); print(f"FP total={len(FP):,}; distinct domains={FP.reg_domain.nunique():,}; top-10 domains account for {dom_fp.head(10).sum() / len(FP):.1%} of FPs")
# within-domain false-positive rate of the 10 worst domains
dom_tab = pd.DataFrame({"FP": dom_fp.head(10), "domain_rows_in_test": [int((E.reg_domain == d).sum()) for d in dom_fp.head(10).index]}); dom_tab["domain_FPR"] = dom_tab.FP / dom_tab.domain_rows_in_test; display(dom_tab.round(3))

# %% [markdown]
# **Case 3 — MLP and gradient-boosted trees disagree**

# %%
# Case 3: URLs on which MLP and HGB make different decisions
dis = E[E.pred_mlp != E.pred_hgb]; only_mlp = E[(E.pred_mlp == 1) & (E.pred_hgb == 0)]; only_hgb = E[(E.pred_mlp == 0) & (E.pred_hgb == 1)]
# size of each disagreement group and share of truly phishing URLs in it
summ = pd.DataFrame({"count": [len(dis), len(only_mlp), len(only_hgb)], "share of test": [len(dis) / len(E), len(only_mlp) / len(E), len(only_hgb) / len(E)],
                     "truly phishing": [dis.y.mean(), only_mlp.y.mean(), only_hgb.y.mean()]}, index=["any disagreement", "MLP flags / HGB not", "HGB flags / MLP not"]); display(summ.round(4))
print("Pearson corr of scores MLP vs HGB:", round(float(np.corrcoef(E.p_mlp, E.p_hgb)[0, 1]), 4))
print("\nExamples MLP flags but HGB does not:"); display(show(only_mlp.assign(abs_gap=(only_mlp.p_mlp - only_mlp.p_hgb)), 6, by="abs_gap", asc=False))
print("Examples HGB flags but MLP does not:"); display(show(only_hgb.assign(abs_gap=(only_hgb.p_hgb - only_hgb.p_mlp)), 6, by="abs_gap", asc=False))
# median feature profile of the disagreement groups
dprof = pd.DataFrame({"MLP-only flags": only_mlp[KEYF].median(), "HGB-only flags": only_hgb[KEYF].median(), "agree-benign": E[(E.pred_mlp == 0) & (E.pred_hgb == 0)][KEYF].median(), "agree-phish": E[(E.pred_mlp == 1) & (E.pred_hgb == 1)][KEYF].median()}).round(3)
display(dprof); summ.to_csv(RES / "D4_disagreement.csv"); dprof.to_csv(RES / "D4_disagreement_profile.csv")
# save all Test predictions of seed 42 for reproducibility
E[["URL", "reg_domain", "y", "p_lr", "p_hgb", "p_mlp"]].to_csv(RES / "test_predictions_seed42.csv.gz", index=False)

# %% [markdown]
# ### D.5 Written error analysis
# **Headline.** On the domain-grouped Test set the MLP (PR-AUC 0.9401 ± 0.0017) and HistGradientBoosting (0.9387 ± 0.0005) are statistically indistinguishable (difference < 1 std of the MLP); both beat Logistic Regression (0.8350) by ~0.10 PR-AUC, i.e. the problem is clearly non-linear. The locked operating point (val FPR ≤ 2 %) gave Test FPR ≈ 2.6 % — the validation→test drift is itself a result of group-wise splitting (new domains behave slightly differently than validation domains).
# 
# **Case 1 — phishing missed as BENIGN (MLP: FN ≈ 2.5 k of 15.4 k; recall 0.836).** Missed URLs look exactly like ordinary sites: median `url_len` 35 vs 60 for caught phishing, `digit_ratio` 0, no suspicious keywords. The k-NN probe shows why: only **23 %** of a missed URL's 25 nearest Train neighbours are phishing (vs 84 % for caught phishing and 6 % for true negatives) — they lie *inside the benign manifold*, so no decision boundary on lexical features can separate them. The errors are concentrated in whole domains (`directxex.com` 67, `jaaeza.com` 34, `tinyurl.com` 18 …) and many top examples (news-article and survey URLs on `worldpostjournal.com`, `zapsurvey.com`) are probably label noise or phishing that is only identifiable from page content/reputation. Rare, *structurally odd* phishing is **not** the problem: recall on IP-address hosts is 1.00 (n = 588), `@` 0.98, %-obfuscation 0.98, brand-in-path 0.99 — the low-support classes are easy; the hard mass is "clean-looking" phishing. Class imbalance (21 % positives) matters through the threshold: at the 2 % FPR budget the model must give up ≈ 16 % recall.
# 
# **Case 2 — benign bursts causing FALSE POSITIVES (MLP FP = 1,569 over 774 domains).** Only 26 % of FPs come from the top-10 domains, but those domains have very high within-domain FPR: `obsessedwithwrestling.com` 38/38, `interment.net` 54/81, `skyscraperpage.com` 31/48 versus 6 % for `flickr.com`. These are sites whose URLs are long, parameter-heavy, digit-rich (e.g. Amazon search `?ie=UTF8&rh=n%3A…`, `adf.ly`, `embedit.in` short-link IDs, bare IPs like `124.105.24.19/`): in feature space they sit at the phishing end of the length/entropy/digit axes (kNN phishing share of FPs = 42 % vs 6 % for TN). Grouped splitting makes this visible — a random split would have put sibling URLs of the same domain in Train and hidden the problem. Short-link and tracking-URL services are genuinely ambiguous for a purely lexical detector; a domain reputation / allow-list feature would be needed.
# 
# **Case 3 — MLP vs trees disagree (3.0 % of Test, 2,185 URLs; score correlation 0.96).** In the disagreement set only ≈ 41 % are truly phishing, i.e. both models are near coin-flips there. The MLP is smooth in the continuous inputs: it flags high-scoring benign URLs such as `amazon.com/s?ie=UTF8&rh=…` (p_MLP 1.00, p_HGB 0.06) and Flickr photo paths, extrapolating "long + many `%`/digits ⇒ phishing" along a near-linear direction. The trees use axis-aligned splits and can carve out narrow, memorised cells (they fire on `qijftdcnky.click/checkupdate`, random-looking short hosts, and garbage strings such as `?` or binary junk that the MLP scores < 0.1 (plausibly because such inputs lie outside the training range and are clipped by the scaler — not verified)). So the MLP errs where the boundary is *smooth but wrong*, the trees where it is *sharp but based on few samples*.
# 
# **Regime shift (D.2).** *Unseen TLD families (.au/.de/.info/.uk, phishing rate 38 % vs 21 %).* PR-AUC: HGB −0.0001, MLP −0.0176, LR −0.116 — the tree ensemble degraded most gracefully, the MLP moderately, the linear model badly. The **locked threshold does not transfer for any model**: FPR rises from ≈ 2.6 % to 22 % (MLP), 28 % (HGB) and 46 % (LR) — the MLP actually had the *lowest* FPR inflation, while recall rose (0.92/0.95/0.71) because the whole score distribution shifts upward. This is the practically important finding: a threshold calibrated on in-regime validation data must be re-calibrated per regime. Note PR-AUC is not strictly comparable across slices because the prior (21 % → 38 %) differs.
# *Decoy-suffix perturbation.* The attack **did not behave like an evasion**: recall *rose* for HGB (+0.06) and MLP (+0.07) and fell only for LR (−0.06), and PR-AUC rose. The appended `/about/contact/help/index.html?lang=en` lengthens URLs and adds path depth, which the non-linear models associate with phishing in this corpus — itself evidence that the models learn dataset-level length/structure priors rather than robust phishing semantics. A genuine evasion test would need adversarially optimised perturbations; we report this as a limitation rather than a robustness win.
# 
# **Limitations (honest).** (i) Labels are noisy and source-biased (benign and phishing URLs come from different feeds); absolute scores will not transfer to live traffic. (ii) Registered-domain grouping uses a heuristic eTLD+1 (no public-suffix list) and does not merge `brand.com`/`brand.de`. (iii) MLP/HGB were tuned with a small grid on seed 42; differences between them are within noise. (iv) Only 3 seeds ⇒ std estimates are rough; LR is deterministic (std 0). (v) HGB was timed with 1 CPU thread; MLP train time includes 40-epoch budget with early stopping.

# %%
# save run summary (environment, selected hyper-parameters, split sizes)
json.dump({"env": env, "selected_mlp": BEST, "lr_C": float(best_lr.C), "hgb": {k: float(v) for k, v in dict(bh).items()}, "feature_extraction_ms_per_1000_urls": fe_ms,
           "n_features": len(KEEP), "split_rows": {n: len(p) for n, p in parts.items()}}, open(RES / "run_summary.json", "w"), indent=1, default=str)
print("saved results to", RES)
