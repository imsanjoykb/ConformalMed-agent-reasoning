"""Loads cached agent outputs and assembles every compared method.  Everything fitted here uses DEVELOPMENT data only."""
import json, os, pathlib
import numpy as np
from src.utils.io import ROOT, config, read_jsonl
from src.agents.prompts import PANEL as DEBATERS
PANEL = ["single"] + DEBATERS      # generalist (neutral prompt) + the three specialised roles
from src.aggregation import pool as A
from src.conformal import scores as S
from src.baselines import simple as B
RAW = pathlib.Path(os.environ.get("CMED_RAW", ROOT / "results/raw")); DS = ["medqa", "medmcqa", "pubmedqa"]; BB = ["gemma", "qwen", "llama"]
PAR = {m: c["params_b"] for m, c in config()["models"].items()}; CRIT = "critic:" + config()["critic_backbone"]
panel = lambda ms, roles=PANEL: [f"{r}:{m}" for m in ms for r in roles]

def load(ds, splits, task="main"):
    """-> dict with y, uid, split and per-agent raw option log-probabilities (renormalised over the options)."""
    rec = {m: {r["uid"]: r for r in read_jsonl(RAW / f"{task}_{m}.jsonl") if r["dataset"] == ds and r["split"] in splits} for m in BB}
    if task == "main":
        ids = [r["uid"] for sp in splits for r in read_jsonl(ROOT / f"data/splits/{ds}_{sp}.jsonl")]
        miss = [i for i in ids if any(i not in rec[m] for m in BB)]
        if miss: raise RuntimeError(f"{len(miss)} questions of {ds} {splits} have no cached inference")
    else: ids = sorted(set.intersection(*[set(rec[m]) for m in BB]))
    first = [rec["llama"][i] for i in ids]; y = np.array(["ABCDE".index(r["answer"]) for r in first]); L, tok = {}, {}
    for m in BB:
        for a in rec[m][ids[0]]["agents"]:
            if all(a in rec[m][i]["agents"] for i in ids):
                l = np.array([rec[m][i]["agents"][a]["logp"] for i in ids]); L[f"{a}:{m}"] = np.log(np.clip(A.softmax(l), 1e-9, 1)); tok[f"{a}:{m}"] = np.array([rec[m][i]["agents"][a]["tokens"] for i in ids])
    return dict(ds=ds, uid=ids, y=y, split=np.array([r["split"] for r in first]), L=L, tok=tok, prefix={m: np.array([rec[m][i]["prefix_tokens"] for i in ids]) for m in BB}, K=len(first[0]["agents"]["single"]["logp"]))

def cost(d, agents, mask=None):
    """Per-question calls, prompt tokens and compute proxy (billions of parameters x tokens); a prefix is paid once per backbone."""
    n = len(d["y"]); c = dict(calls=np.full(n, float(len(agents))), tokens=np.zeros(n), compute=np.zeros(n))
    for m in {a.split(":")[1] for a in agents}:
        t = d["prefix"][m] + sum(d["tok"][a] for a in agents if a.endswith(":" + m)); c["tokens"] += t; c["compute"] += PAR[m] * t
    return c

class Calibrators:
    """One vector-scaling map per agent, shared by ALL methods so that no baseline is handicapped by raw confidences."""
    def __init__(self, dev, idx): self.f = {a: A.VectorScaling().fit(l[idx], dev["y"][idx]) for a, l in dev["L"].items()}
    def __call__(self, d, agents): return np.stack([self.f[a](d["L"][a]) for a in agents], 1)

class Stage:
    """Pool + optional disagreement-adjusted posterior for a fixed agent set."""
    def __init__(self, agents, rho=1.0, eta=None, corr=True, rel=True, unc=True, dap=("D", "V", "U")): self.a = agents; self.kw = dict(rho=rho, eta=eta, use_corr=corr, use_rel=rel, use_unc=unc); self.dap = dap if len(agents) > 1 else None
    def fit(self, dev, idx, cal):
        P = cal(dev, self.a)[idx]; y = dev["y"][idx]; self.pool = A.LogPool(**self.kw).fit(P, y); self.q = A.DisagreementPosterior(use=self.dap).fit(P, self.pool.w, self.pool(P), y) if self.dap else None; return self
    def __call__(self, d, cal):
        P = cal(d, self.a); p = self.pool(P); D, V, U = A.candidate_features(P, self.pool.w, p); return dict(pool=p, p=self.q(P, self.pool.w, p) if self.q else p, D=D, V=V, U=U, jsd=A.disagreement(P, self.pool.w))

def cascade(order): b1, b2, b3 = order; return [[f"single:{b1}"], panel([b1]), panel([b1, b2]), panel([b1, b2, b3]), panel([b1, b2, b3]) + [CRIT]]

def run_cascade(d, cal, stages, kappa):
    """Stop at the first stage whose top posterior reaches kappa (last stage always stops).  kappa = inf uses every agent."""
    n = len(d["y"]); done = np.zeros(n, bool); out = None; at = np.zeros(n, int)
    for s, st in enumerate(stages):
        o = st(d, cal); new = ~done if s == len(stages) - 1 else (~done & (o["p"].max(1) >= kappa))
        if out is None: out = {k: v.copy() for k, v in o.items()}
        for k in out: out[k][new] = o[k][new]
        at[new] = s; done |= new
    c = [cost(d, st.a) for st in stages]; out["cost"] = {k: np.stack([x[k] for x in c])[at, np.arange(n)] for k in c[0]}; out["stage"] = at; return out

def folds(n, k=5, seed=0): return np.array_split(np.random.default_rng(seed).permutation(n), k)

class Method:
    """ConformalMed (or an ablation).  .oof: out-of-fold development outputs; .predict(d): outputs on other data."""
    def __init__(self, dev, frozen, agents=None, adaptive=True, corr=True, rel=True, unc=True, dap=("D", "V", "U")):
        self.fz = frozen; self.kappa = frozen["kappa"] if adaptive else np.inf; kw = dict(rho=frozen["rho"], eta=frozen["eta"], corr=corr, rel=rel, unc=unc, dap=dap)
        sets = cascade(frozen["order"]) if adaptive else [panel(BB) + [CRIT]]
        if agents is not None:
            sets = [[a for a in s if a in agents] for s in sets]; sets = [s for i, s in enumerate(sets) if s and s not in sets[:i]]
        n = len(dev["y"]); self.dev = dev; oof = None
        for f in folds(n):
            tr = np.setdiff1d(np.arange(n), f); cal = Calibrators(dev, tr); o = run_cascade(dev, cal, [Stage(s, **kw).fit(dev, tr, cal) for s in sets], self.kappa)
            if oof is None: oof = {k: (v.copy() if not isinstance(v, dict) else {a: b.copy() for a, b in v.items()}) for k, v in o.items()}
            for k in oof:
                if isinstance(oof[k], dict): [oof[k][a].__setitem__(f, o[k][a][f]) for a in oof[k]]
                else: oof[k][f] = o[k][f]
        self.oof = oof; self.cal = Calibrators(dev, np.arange(n)); self.stages = [Stage(s, **kw).fit(dev, np.arange(n), self.cal) for s in sets]
    def predict(self, d): return run_cascade(d, self.cal, self.stages, self.kappa)
    def scores(self, o): return score(o, self.fz["score"])

def score(o, spec):
    k = spec["kind"]
    if k == "pool-lac": return S.lac(o["pool"])
    if k == "dap-lac": return S.lac(o["p"])
    if k == "pool-aps": return S.aps(o["pool"])
    if k == "dap-aps": return S.aps(o["p"])
    if k == "dap-raps": return S.raps(o["p"], spec["lam"], spec["kreg"])
    if k == "additive": return S.additive(o["pool"], o["D"], o["U"], spec["lam"], spec["beta"])
    if k == "additive-v": return S.additive(o["pool"], o["V"], o["U"], spec["lam"], spec["beta"])
    raise KeyError(k)

def raps_params(p, y, alpha=0.1):
    """lambda and k_reg minimising the development set size (same protocol as the RAPS paper's tuning split).
    Without randomisation many scores are tied (the last label always has cumulative mass 1), so scores are rounded to 1e-9; otherwise
    the last floating-point digit, and hence the processor, would decide the choice.  Ties in size go to the smallest lambda, then k_reg."""
    def size(l, k): Sc = np.round(S.raps(p, l, k), 9); return round(float(S.predict_sets(Sc, S.conformal_quantile(S.true_scores(Sc, y), alpha)).sum(1).mean()), 9)
    best = min((size(l, k), l, k) for l in (0.01, 0.05, 0.1, 0.2, 0.5) for k in range(1, p.shape[1])); return best[1], best[2]

def baselines(dev, d):
    """Probability outputs of the non-ConformalMed methods: {name: (p, cost, development p)}."""
    cal = Calibrators(dev, np.arange(len(dev["y"]))); out = {}; best = max(BB, key=lambda m: -A.nll(cal.f[f"single:{m}"](dev["L"][f"single:{m}"]), dev["y"]).mean())
    for m in BB: out[f"Single ({m})"] = (cal(d, [f"single:{m}"])[:, 0], cost(d, [f"single:{m}"]), cal(dev, [f"single:{m}"])[:, 0])
    for nm, ag in [("homog.", panel([best])), ("heterog.", panel(BB))]:
        P, Q, c = cal(d, ag), cal(dev, ag), cost(d, ag)
        out[f"Majority vote ({nm})"] = (B.majority(P), c, B.majority(Q)); out[f"Prob. average ({nm})"] = (A.lin_pool(P), c, A.lin_pool(Q)); out[f"Conf.-weighted ({nm})"] = (B.confidence_weighted(P), c, B.confidence_weighted(Q))
    return out, best, cal
