"""Split conformal calibration and nonconformity scores (all scores: larger = less conforming)."""
import math
import numpy as np

def conformal_quantile(s, alpha):
    """k-th smallest calibration score, k = ceil((n+1)(1-alpha)); +inf (full label set) when k > n."""
    n = len(s); k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
    return np.inf if k > n else np.sort(np.asarray(s))[max(k, 1) - 1]

def lac(p): return 1 - p

def aps(p, u=None):
    """Adaptive prediction sets.  u: n uniforms for the randomised (exact) version, None for the deterministic one."""
    o = np.argsort(-p, 1, kind="stable"); ps = np.take_along_axis(p, o, 1); c = np.cumsum(ps, 1)
    c = c if u is None else c - ps * np.asarray(u)[:, None]; s = np.empty_like(c); np.put_along_axis(s, o, c, 1); return s

def raps(p, lam=0.1, kreg=1, u=None):
    rank = np.argsort(np.argsort(-p, 1, kind="stable"), 1) + 1; return aps(p, u) + lam * np.maximum(rank - kreg, 0)

def additive(p, D, U, lam, beta): return 1 - p + lam * D + beta * U
def predict_sets(S, q): return S <= q
def true_scores(S, y): return S[np.arange(len(y)), y]
