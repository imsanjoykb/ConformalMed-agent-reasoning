"""Selective-risk certificates: Learn-then-Test with fixed-sequence testing, SGR, and the branch policy."""
import math
import numpy as np
from scipy.stats import beta, binom

def cp_upper(k, n, delta):
    """One-sided Clopper-Pearson upper bound for a binomial proportion."""
    return 1.0 if n == 0 or k >= n else float(beta.ppf(1 - delta, k + 1, n - k))

def pvalue(k, n, r):
    """Valid p-value for H0: P(error | answered) > r given k errors among n answered."""
    return 1.0 if n == 0 else float(binom.cdf(k, n, r))

def min_certifiable(r, delta): return math.ceil(math.log(delta) / math.log(1 - r))

def threshold_grid(g_dev, n_cal, r, delta, m=25, start_factor=2.0):
    """Grid from development confidences only: from the strictest threshold whose projected answered count can certify
    the target, down to answering everything.  Its order is the testing order, fixed before calibration labels are used."""
    a0 = min(1.0, start_factor * min_certifiable(r, delta) / n_cal); fr = np.linspace(a0, 1.0, m) if a0 < 1 else np.array([1.0])
    t = np.quantile(g_dev, 1 - fr); t[-1] = 0.0 if fr[-1] == 1.0 else t[-1]
    return np.unique(t)[::-1]

def ltt_fixed_sequence(g, err, grid, r, delta):
    """Walk from strict to permissive; stop at the first non-rejected hypothesis.  Returns the last certified threshold or None."""
    best = None; path = []
    for t in grid:
        m = g >= t; n, k = int(m.sum()), int(err[m].sum()); p = pvalue(k, n, r); path.append((float(t), n, k, p))
        if p > delta: break
        best = float(t)
    return best, path

def ltt_bonferroni(g, err, grid, r, delta):
    ok = [float(t) for t in grid if pvalue(int(err[g >= t].sum()), int((g >= t).sum()), r) <= delta / len(grid)]
    return min(ok) if ok else None

def sgr(g, err, r, delta):
    """Selection with Guaranteed Risk (Geifman & El-Yaniv 2017): binary search with a union bound over log2(n) steps."""
    s = np.sort(g); n = len(s); lo, hi = 0, n - 1; K = math.ceil(math.log2(n)); best = None
    for _ in range(K):
        z = math.ceil((lo + hi) / 2); t = s[z]; m = g >= t
        if cp_upper(int(err[m].sum()), int(m.sum()), delta / K) <= r: best = t if best is None else min(best, t); hi = z
        else: lo = z
    return best

def naive_threshold(g, err, r):
    """Uncorrected plug-in rule: the most permissive threshold with empirical calibration risk <= r (no guarantee)."""
    o = np.argsort(-g, kind="stable"); c = np.cumsum(err[o]) / np.arange(1, len(g) + 1); ok = np.where(c <= r)[0]
    return float(g[o][ok[-1]]) if len(ok) else None

ANSWER, SET, ABSTAIN = 0, 1, 2
def branches(g, dev_set_size, K, tau):
    """Frozen three-way routing.  Abstention is decided by the DEVELOPMENT-threshold set (full = uninformative), never by
    the calibrated set, so that conditioning on the SET branch keeps calibration and test points exchangeable."""
    b = np.where(dev_set_size >= K, ABSTAIN, SET)
    return b if tau is None else np.where(g >= tau, ANSWER, b)
