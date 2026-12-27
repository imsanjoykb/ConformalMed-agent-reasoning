import hashlib, itertools, json, sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from src.utils.io import ROOT
from src.aggregation import pool as A
from src.conformal import scores as S
from src.evaluation import study as T, metrics as M
ALPHAS = (0.2, 0.1, 0.05); TOL = 0.005; KAPPAS = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
def cvsize(Sc, y): return float(np.mean([S.predict_sets(Sc, S.conformal_quantile(S.true_scores(Sc, y), a)).sum(1).mean() for a in ALPHAS]))
def main():
    dev = {ds: T.load(ds, ["dev"]) for ds in T.DS}; rep = {"agents": {}, "aggregation": [], "score": [], "cascade": []}
    for ds, d in dev.items():
        rep["agents"][ds] = {}
        for a in d["L"]:
            o = np.zeros_like(d["L"][a])
            for f in T.folds(len(d["y"])): tr = np.setdiff1d(np.arange(len(d["y"])), f); o[f] = A.VectorScaling().fit(d["L"][a][tr], d["y"][tr])(d["L"][a][f])
            rep["agents"][ds][a] = dict(raw_acc=M.accuracy(d["L"][a], d["y"]), cal_acc=M.accuracy(o, d["y"]), cal_nll=M.mean_nll(o, d["y"]))
    base = dict(order=["llama", "qwen", "gemma"], kappa=float("inf"), score={"kind": "dap-lac"})
    nl = lambda ds, m, k="p": M.mean_nll(m.oof[k], dev[ds]["y"])
    for rho, eta in itertools.product((0.1, 0.3, 1.0, 3.0), (None, 0.3, 0.1, 0.03, 0.01)):
        ms = {ds: T.Method(dev[ds], dict(base, rho=rho, eta=eta), adaptive=False) for ds in T.DS}; rep["aggregation"].append(dict(rho=rho, eta=eta, nll_pool=np.mean([nl(ds, m, "pool") for ds, m in ms.items()]), nll_dap=np.mean([nl(ds, m) for ds, m in ms.items()])))
    bst = min(rep["aggregation"], key=lambda r: r["nll_dap"]); rho, eta = bst["rho"], bst["eta"]; base.update(rho=rho, eta=eta); full = {ds: T.Method(dev[ds], base, adaptive=False) for ds in T.DS}
    specs = [{"kind": k} for k in ("pool-lac", "dap-lac", "pool-aps", "dap-aps")] + [{"kind": "dap-raps", "lam": l, "kreg": k} for l in (.01, .05, .1, .2) for k in (1, 2)] + [{"kind": kd, "lam": l, "beta": b} for kd in ("additive", "additive-v") for l in (0, .1, .25, .5, 1.) for b in (0, .1, .25, .5, 1.) if l or b]
    for sp in specs: z = {ds: cvsize(T.score(full[ds].oof, sp), dev[ds]["y"]) / dev[ds]["K"] for ds in T.DS}; rep["score"].append(dict(sp, rel_size=float(np.mean(list(z.values()))), **z))
    best = min(rep["score"], key=lambda r: r["rel_size"]); base["score"] = {k: best[k] for k in ("kind", "lam", "beta", "kreg") if k in best}
    for order in itertools.permutations(T.BB):
        sets = T.cascade(order); per = {}
        for ds, d in dev.items():
            n = len(d["y"]); per[ds] = []
            for f in T.folds(n): tr = np.setdiff1d(np.arange(n), f); cal = T.Calibrators(d, tr); per[ds].append((f, cal, [T.Stage(s, rho=rho, eta=eta).fit(d, tr, cal) for s in sets]))
        for k in KAPPAS + [float("inf")]:
            nlls, cs, calls = [], [], []
            for ds, d in dev.items():
                p = np.zeros((len(d["y"]), d["K"])); c = np.zeros(len(p)); nc = np.zeros(len(p))
                for f, cal, st in per[ds]: o = T.run_cascade(d, cal, st, k); p[f] = o["p"][f]; c[f] = o["cost"]["compute"][f]; nc[f] = o["cost"]["calls"][f]
                nlls.append(M.mean_nll(p, d["y"])); cs.append(c.mean() / T.cost(d, sets[-1])["compute"].mean()); calls.append(nc.mean())
            rep["cascade"].append(dict(order=list(order), kappa=k if np.isfinite(k) else 9.0, nll=float(np.mean(nlls)), rel_compute=float(np.mean(cs)), calls=float(np.mean(calls))))
    ok = [r for r in rep["cascade"] if r["nll"] <= min(q["nll"] for q in rep["cascade"]) + TOL]      # cheapest cascade within TOL of the best one
    pick = min(ok, key=lambda r: r["rel_compute"])
    # Starting point of the fixed-sequence test: maximise the mean answer rate over bootstrap draws of DEVELOPMENT data.
    fz0 = dict(base, order=pick["order"], kappa=np.inf if pick["kappa"] >= 9 else pick["kappa"]); from src.risk_control import selective as R; from src.utils.io import config
    rep["start"] = []; fin = {ds: T.Method(dev[ds], fz0) for ds in T.DS}
    for sf in (1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        rate = []
        for ds, m in fin.items():
            g, e = m.oof["p"].max(1), (m.oof["p"].argmax(1) != dev[ds]["y"]).astype(int); na = config()["splits"][ds]["cal"] // 2; rng = np.random.default_rng(17)
            for r in (0.1, 0.2, 0.3, 0.4):
                grid = R.threshold_grid(g, na, r, 0.1, start_factor=sf)
                for _ in range(200): i = rng.integers(0, len(g), na); t, _p = R.ltt_fixed_sequence(g[i], e[i], grid, r, 0.1); rate.append(0.0 if t is None else (g >= t).mean())
        rep["start"].append(dict(start_factor=sf, answer_rate=float(np.mean(rate))))
    sf = max(rep["start"], key=lambda r: r["answer_rate"])["start_factor"]
    code = hashlib.sha256(b"".join((ROOT / p).read_bytes() for p in ("src/aggregation/pool.py", "src/conformal/scores.py", "src/risk_control/selective.py", "src/evaluation/study.py", "src/agents/prompts.py", "src/models/backbone.py"))).hexdigest()
    fz = dict(start_factor=sf, frozen_at=time.strftime("%F %T"), code_sha256=code, rho=rho, eta=eta, score=base["score"], order=pick["order"], kappa=pick["kappa"], nll_tolerance=TOL, alphas=[0.2, 0.1, 0.05, 0.01], risk_targets=[0.1, 0.2, 0.3, 0.4], delta=0.1, primary=dict(alpha=0.1, risk=0.3), abstain_alpha=0.1, calibration_split="half A certifies answers, half B calibrates sets", resplits=200, population_draws=2000, bootstrap=5000,
              analysis_plan=["primary endpoint: average prediction-set size at alpha = 0.1 against Ensemble LAC/APS/RAPS (heterogeneous), paired bootstrap, Holm correction", "secondary: accuracy (exact McNemar, Holm), certified answer rate at r = 0.3, delta = 0.1", "MedQA: development accuracy on the official training split is unusually high for a 3B model, which suggests memorised training questions; calibration from that split may not be exchangeable with the official test set, so a within-test calibration (500 of the 1,273 test questions, 200 random splits) is planned before any test label is evaluated", "all agents, datasets and targets are reported whatever their sign"])
    (ROOT / "results/processed/development.json").write_text(json.dumps(rep, indent=1, default=float)); (ROOT / "configs/frozen.json").write_text(json.dumps(fz, indent=1, default=float)); return fz, rep
if __name__ == "__main__":
    fz, rep = main(); print(json.dumps(fz, indent=1))
    for ds in rep["agents"]: print(ds, {a: (round(v["raw_acc"], 3), round(v["cal_acc"], 3), round(v["cal_nll"], 3)) for a, v in rep["agents"][ds].items()})
    print(*[{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rep["start"] + rep["aggregation"] + sorted(rep["score"], key=lambda r: r["rel_size"])[:14] + sorted(rep["cascade"], key=lambda r: r["nll"])[:12]], sep="\n")
