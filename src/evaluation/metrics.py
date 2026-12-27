import numpy as np
from scipy.stats import rankdata

def accuracy(p, y): return float((p.argmax(1) == y).mean())
def macro_f1(pred, y, K):
    f = []
    for k in range(K):
        tp = ((pred == k) & (y == k)).sum(); d = (pred == k).sum() + (y == k).sum(); f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))
def ece(p, y, bins=10):
    c, h = p.max(1), (p.argmax(1) == y); b = np.minimum((c * bins).astype(int), bins - 1); return float(sum(abs(h[b == i].mean() - c[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))
def brier(p, y): return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())
def mean_nll(p, y): return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
def auroc(score, pos):
    pos = np.asarray(pos, bool); n1, n0 = pos.sum(), (~pos).sum(); return float("nan") if n1 == 0 or n0 == 0 else float((rankdata(score)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def set_metrics(C, y):
    s = C.sum(1); cov = C[np.arange(len(y)), y]
    return dict(coverage=float(cov.mean()), size=float(s.mean()), singleton=float((s == 1).mean()), empty=float((s == 0).mean()), full=float((s == C.shape[1]).mean()))
def risk_coverage(g, err):
    o = np.argsort(-g, kind="stable"); n = len(g); c = np.arange(1, n + 1); return c / n, np.cumsum(err[o]) / c
def aurc(g, err): return float(risk_coverage(g, err)[1].mean())
def all_point(p, y): return dict(accuracy=accuracy(p, y), macro_f1=macro_f1(p.argmax(1), y, p.shape[1]), ece=ece(p, y), brier=brier(p, y), nll=mean_nll(p, y), auroc_error=auroc(-p.max(1), p.argmax(1) != y), aurc=aurc(p.max(1), p.argmax(1) != y))
def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return (float(c - h), float(c + h))
