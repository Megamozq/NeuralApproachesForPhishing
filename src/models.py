"""PyTorch residual MLP, training loop, thresholding and metric helpers."""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch RNGs so every run is reproducible."""
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class ResBlock(nn.Module):
    """Pre-norm residual bottleneck block: x + Drop(W2 * Drop(GELU(W1 * BN(x))))."""
    def __init__(self, dim, hidden, p):
        super().__init__()
        self.norm = nn.BatchNorm1d(dim)       # normalise activations before the transformation (pre-norm)
        self.fc1 = nn.Linear(dim, hidden)     # squeeze 128 -> 64 (narrow bottleneck regularises interactions)
        self.fc2 = nn.Linear(hidden, dim)     # expand 64 -> 128 back to the residual width
        self.drop = nn.Dropout(p)             # regularisation against over-fitting

    def forward(self, x):
        # residual branch: BN -> Linear -> GELU -> Dropout -> Linear
        h = self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))
        return x + self.drop(h)  # identity skip path keeps the easy linear signal


class PhishMLP(nn.Module):
    """in -> Linear(width) -> [ResBlock x n_blocks] -> BN -> GELU -> Dropout -> Linear(1)."""
    def __init__(self, in_dim, width=128, n_blocks=2, bottleneck=64, dropout=0.2):
        super().__init__()
        self.inp = nn.Linear(in_dim, width)  # project the 43 input features to the hidden width
        # stack of residual bottleneck blocks (2 by default => 6 linear layers in total with in/out layers)
        self.blocks = nn.Sequential(*[ResBlock(width, bottleneck, dropout) for _ in range(n_blocks)])
        self.head_norm = nn.BatchNorm1d(width)
        self.head_drop = nn.Dropout(dropout)
        self.out = nn.Linear(width, 1)       # single logit: sigmoid(logit) = P(phishing)

    def forward(self, x):
        h = self.blocks(self.inp(x))                           # input layer + residual blocks
        h = self.head_drop(F.gelu(self.head_norm(h)))          # BN -> GELU -> Dropout head
        return self.out(h).squeeze(-1)                         # raw logit, shape (batch,)


def count_params(m):
    """Number of trainable parameters of a model."""
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


class FocalBCE(nn.Module):
    """Focal loss (Lin et al., 2017): (1 - p_t)^gamma * weighted BCE; down-weights easy examples."""
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__(); self.gamma = gamma; self.pw = pos_weight  # gamma: focusing strength

    def forward(self, logits, y):
        # class-weighted BCE per sample (pos_weight compensates the 21 % / 79 % imbalance)
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=self.pw)
        # p_t = probability assigned to the true class (unweighted BCE = -log p_t)
        pt = torch.exp(-F.binary_cross_entropy_with_logits(logits, y, reduction="none"))
        return ((1 - pt) ** self.gamma * bce).mean()


@torch.no_grad()
def predict_proba(model, X, bs=8192):
    """Batched P(phishing) for a NumPy feature matrix (eval mode, no gradients)."""
    model.eval()  # disables dropout and uses BatchNorm running statistics
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.as_tensor(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def train_mlp(Xtr, ytr, Xva, yva, seed=42, lr=2e-3, weight_decay=1e-4, width=128, n_blocks=2,
              bottleneck=64, dropout=0.2, epochs=40, patience=6, batch_size=1024, loss="bce",
              label_smoothing=0.0, verbose=False):
    """AdamW + cosine annealing + class-weighted (or focal) loss + early stopping on val PR-AUC
    with best-checkpoint restoration. Returns (model, history, train_seconds)."""
    set_seed(seed)
    # convert NumPy arrays to tensors once (targets as float for BCE)
    Xt = torch.as_tensor(Xtr); yt = torch.as_tensor(ytr, dtype=torch.float32)
    model = PhishMLP(Xtr.shape[1], width, n_blocks, bottleneck, dropout)
    # AdamW = Adam with decoupled weight decay; cosine schedule decays the LR smoothly to zero
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pw = torch.tensor((1 - ytr.mean()) / ytr.mean(), dtype=torch.float32)  # neg/pos ratio
    # imbalance handling: positive-class weight = N_neg / N_pos, with BCE or focal loss
    crit = FocalBCE(2.0, pw) if loss == "focal" else nn.BCEWithLogitsLoss(pos_weight=pw)
    g = torch.Generator().manual_seed(seed)  # seeded generator => reproducible mini-batch order
    # best = best validation PR-AUC so far; bad = epochs without improvement (early-stopping counter)
    best, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()  # enable dropout / batch-statistics BatchNorm
        perm = torch.randperm(len(Xt), generator=g)  # reshuffle training rows every epoch
        run = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:
                continue  # BatchNorm cannot normalise a batch of one row
            yb = yt[idx]
            if label_smoothing:  # optional label smoothing (0 = disabled in all reported runs)
                yb = yb * (1 - label_smoothing) + 0.5 * label_smoothing
            opt.zero_grad(set_to_none=True)   # clear gradients of the previous step
            l = crit(model(Xt[idx]), yb)      # forward pass + loss
            l.backward(); opt.step(); run += l.item() * len(idx)  # backward pass, weight update, loss bookkeeping
        sched.step()  # advance the cosine learning-rate schedule once per epoch
        pv = predict_proba(model, Xva)  # validation probabilities for monitoring
        with torch.no_grad():  # unweighted validation BCE (for the learning curves only)
            vl = F.binary_cross_entropy(torch.as_tensor(pv).clamp(1e-6, 1 - 1e-6),
                                        torch.as_tensor(yva, dtype=torch.float32)).item()
        ap = average_precision_score(yva, pv)  # validation PR-AUC = early-stopping metric
        hist.append({"epoch": ep + 1, "train_loss": run / len(Xt), "val_loss": vl, "val_pr_auc": ap})
        if verbose:
            print(f"ep{ep+1:02d} tr={run/len(Xt):.4f} val_bce={vl:.4f} val_prauc={ap:.4f}")
        if ap > best + 1e-5:  # improvement: remember this checkpoint and reset the counter
            best, bad, best_state = ap, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break  # early stop: no improvement for `patience` epochs
    model.load_state_dict(best_state)  # restore the best checkpoint, not the last epoch
    return model, hist, time.perf_counter() - t0


# ---------------------------------------------------------------- thresholds / metrics
def pick_threshold(y, p, max_fpr=0.02):
    """Highest-recall threshold on VALIDATION with FPR <= max_fpr (ties -> higher precision)."""
    cand = np.unique(np.quantile(p, np.linspace(0, 1, 2001)))  # 2001 candidate thresholds from score quantiles
    neg = max((y == 0).sum(), 1); pos = max((y == 1).sum(), 1)  # class sizes (clamped to avoid /0)
    best_t, best_r = 0.5, -1
    for t in cand:
        pred = p >= t                          # alert if score >= threshold
        fpr = (pred & (y == 0)).sum() / neg    # false-positive rate at this threshold
        if fpr <= max_fpr:                     # only thresholds inside the false-alarm budget are admissible
            r = (pred & (y == 1)).sum() / pos  # recall (true-positive rate)
            if r > best_r:
                best_r, best_t = r, t
    return float(best_t)


def evaluate(y, p, thr):
    """Threshold-free PR-AUC plus thresholded metrics and confusion-matrix counts."""
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()  # 2x2 matrix flattened
    return {
        "pr_auc": average_precision_score(y, p),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro"),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "fpr": fp / max(fp + tn, 1),  # false-positive rate = FP / (FP + TN)
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def latency_ms_per_1000(fn, X, reps=5):
    """Median inference time in milliseconds per 1,000 pre-extracted feature vectors."""
    n = min(len(X), 20000)  # at most 20k rows are timed
    Xs = X[:n]
    fn(Xs[:1000])  # warm-up call (allocations, lazy initialisation) is excluded from timing
    ts = []
    for _ in range(reps):  # repeat and take the median to suppress timing noise
        t = time.perf_counter(); fn(Xs); ts.append(time.perf_counter() - t)
    # seconds per row * 1000 rows * 1000 ms/s = ms per 1,000 rows
    return float(np.median(ts) / n * 1000 * 1000)
