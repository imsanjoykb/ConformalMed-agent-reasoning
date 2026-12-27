"""Agent calibration, reliability- and correlation-aware logarithmic opinion pool, candidate-level features."""
import numpy as np
from scipy.optimize import minimize
EPS = 1e-12

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True); e = np.exp(z); return e / e.sum(axis=axis, keepdims=True)

def nll(p, y): return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1))

class VectorScaling:
    """p = softmax(a l + b) with slope a = 1/T >= 0; convex ridge-penalised likelihood on development data.
    a = 0 is allowed, so an agent without signal is mapped to the label prior."""
    def __init__(self, ridge=1e-2): self.ridge = ridge
    def fit(self, L, y):
        K = L.shape[1]
        def f(t):
            p = softmax(L * t[0] + t[1:]); r = p.copy(); r[np.arange(len(y)), y] -= 1; b = t[1:]
            return nll(p, y).mean() + self.ridge * (b @ b) + 1e-3 * t[0] ** 2, np.concatenate([[np.mean((r * L).sum(1)) + 2e-3 * t[0]], r.mean(0) + 2 * self.ridge * b])
        self.t = minimize(f, np.r_[0.3, np.zeros(K)], jac=True, method="L-BFGS-B", bounds=[(0, 5)] + [(-5, 5)] * K).x
        return self
    def __call__(self, L): return softmax(L * self.t[0] + self.t[1:])

def error_correlation(P, y):
    """phi-correlation of the 0/1 error indicators of the agents.  P: n x J x K."""
    E = (P.argmax(-1) != y[:, None]).astype(float); C = np.corrcoef(E.T) if P.shape[1] > 1 else np.ones((1, 1))
    C = np.nan_to_num(np.atleast_2d(C)); np.fill_diagonal(C, 1.0); return C

def reliability_weights(P, y, rho=1.0, use_corr=True):
    """w proportional to (C + rho I)^-1 r, clipped at 0, with r the information gain over the uniform guess."""
    J, K = P.shape[1:]; r = np.array([max(np.log(K) - nll(P[:, j], y).mean(), 0) for j in range(J)])
    if r.sum() == 0: return np.full(J, 1 / J)
    w = np.clip(np.linalg.solve(error_correlation(P, y) + rho * np.eye(J), r), 0, None) if use_corr else r
    return w / w.sum() if w.sum() > 0 else np.full(J, 1 / J)

def refine_weights(P, y, w0, eta):
    """Unnormalised non-negative weights v minimising NLL + eta |v - g0 w0|^2: the closed-form weights act as a ridge prior (convex)."""
    X = np.log(np.clip(P, 1e-6, 1)); n, i = len(y), np.arange(len(y)); q = lambda v: softmax(np.einsum("njk,j->nk", X, v))
    v0 = w0 * np.exp(minimize(lambda t: nll(q(w0 * np.exp(t[0])), y).mean() + 1e-3 * t[0] ** 2, [0.0], bounds=[(-3, 3)]).x[0])
    f = lambda v: (nll(q(v), y).mean() + eta * ((v - v0) ** 2).sum(), np.einsum("nk,njk->j", q(v), X) / n - X[i, :, y].mean(0) + 2 * eta * (v - v0))
    return minimize(f, v0, jac=True, method="L-BFGS-B", bounds=[(0, 5)] * len(w0)).x

def log_pool(P, w, gamma=1.0): return softmax(np.einsum("njk,j->nk", np.log(np.clip(P, EPS, 1)), w) * np.asarray(gamma).reshape(-1, 1))
def lin_pool(P, w=None): return np.einsum("njk,j->nk", P, np.full(P.shape[1], 1 / P.shape[1]) if w is None else w)
def entropy(p): return -(p * np.log(np.clip(p, EPS, 1))).sum(-1)

def disagreement(P, w):
    """Generalised Jensen-Shannon divergence of the panel, scaled to [0, 1] (one value per question)."""
    return np.clip(entropy(lin_pool(P, w)) - np.einsum("nj,j->n", entropy(P), w), 0, None) / np.log(P.shape[-1])

def candidate_features(P, w, p):
    """D (n x K): weighted dispersion of agent support for candidate y.   V: weighted share of agents NOT voting for y.
    U: normalised entropy times the relative rank of y (0 for the top candidate, so it is candidate specific)."""
    K = p.shape[1]; D = np.sqrt(np.einsum("njk,j->nk", (P - lin_pool(P, w)[:, None]) ** 2, w))
    V = 1 - np.einsum("njk,j->nk", np.eye(K)[P.argmax(-1)], w)
    rank = np.argsort(np.argsort(-p, 1, kind="stable"), 1); U = (entropy(p) / np.log(K))[:, None] * rank / (K - 1)
    return D, V, U

class LogPool:
    """Uncertainty-aware pool:  log p(y|x) = gamma(x) sum_j w_j log p_j(y|x) + const,  gamma(x) = g0 exp(-kappa JSD(x))."""
    def __init__(self, rho=1.0, use_corr=True, use_rel=True, use_unc=True, eta=None): self.rho, self.use_corr, self.use_rel, self.use_unc, self.eta = rho, use_corr, use_rel, use_unc, eta
    def fit(self, P, y):
        self.w = reliability_weights(P, y, self.rho, self.use_corr) if self.use_rel else np.full(P.shape[1], 1 / P.shape[1])
        if self.use_rel and self.eta is not None and P.shape[1] > 1: v = refine_weights(P, y, self.w, self.eta); self.w = v / v.sum() if v.sum() > 0 else self.w
        J = disagreement(P, self.w); f = lambda t: nll(log_pool(P, self.w, np.exp(t[0] - (t[1] * J if self.use_unc else 0))), y).mean() + 1e-3 * (t[0] ** 2 + t[1] ** 2)
        self.t = minimize(f, [0.0, 0.0], method="L-BFGS-B", bounds=[(-3, 3), (-10, 10) if self.use_unc else (0, 0)]).x; return self
    def __call__(self, P): return log_pool(P, self.w, np.exp(self.t[0] - self.t[1] * disagreement(P, self.w)))

class DisagreementPosterior:
    """DAP: conditional logit P(Y=y|x) = softmax_y(theta . f(x,y)), f = [log p, D, V, U]; plug-in for the size-optimal score."""
    def __init__(self, ridge=2e-2, use=("D", "V", "U")): self.ridge, self.use = ridge, use
    def _f(self, P, w, p):
        D, V, U = candidate_features(P, w, p); d = dict(D=D, V=V, U=U); return np.stack([np.log(np.clip(p, 1e-6, 1))] + [d[u] for u in self.use], -1)
    def fit(self, P, w, p, y):
        F = self._f(P, w, p); t0 = np.r_[1.0, np.zeros(F.shape[-1] - 1)]
        def f(t):
            q = softmax(F @ t); g = np.einsum("nk,nkf->f", q, F) / len(y) - F[np.arange(len(y)), y].mean(0)
            return nll(q, y).mean() + self.ridge * ((t - t0) @ (t - t0)), g + 2 * self.ridge * (t - t0)
        self.t = minimize(f, t0, jac=True, method="L-BFGS-B").x; return self
    def __call__(self, P, w, p): return softmax(self._f(P, w, p) @ self.t)
