"""Every reported experiment.  Requires configs/frozen.json; writes CSV files to results/processed."""
import hashlib, json, os, pathlib
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest, chi2, norm
from src.utils.io import ROOT, config, read_jsonl
from src.aggregation import pool as A
from src.conformal import scores as S
from src.risk_control import selective as R
from src.evaluation import metrics as M, study as T
OUT = pathlib.Path(os.environ.get("CMED_OUT", ROOT / "results/processed"))
OURS, FULL = "ConformalMed", "ConformalMed (all agents)"
SEEDS = [0, 1, 2, 3, 4]

def frozen():
    fz = json.loads((ROOT / "configs/frozen.json").read_text()); fz["kappa"] = np.inf if fz["kappa"] >= 9 else fz["kappa"]; return fz
def save(rows, name): df = pd.DataFrame(rows); df.to_csv(OUT / f"{name}.csv", index=False); print(f"wrote {name}.csv ({len(df)} rows)", flush=True); return df
def unif(uids): return np.array([int(hashlib.sha256(("u" + u).encode()).hexdigest()[:12], 16) / 16 ** 12 for u in uids])
def keep_top(Sc, p):
    """Randomised APS/RAPS with allow_zero_sets = False: the top label always conforms."""
    Sc = Sc.copy(); Sc[np.arange(len(p)), p.argmax(1)] = -1.0; return Sc

class Bundle:
    """All methods for one dataset, fitted on development data and evaluated on calibration + test questions."""
    def __init__(self, ds, fz):
        self.ds, self.fz = ds, fz; self.dev = T.load(ds, ["dev"]); self.d = T.load(ds, ["cal", "test"]); self.y = self.d["y"]; self.K = self.d["K"]
        self.cal = np.where(self.d["split"] == "cal")[0]; self.test = np.where(self.d["split"] == "test")[0]; u = unif(self.d["uid"]); ud = unif(self.dev["uid"])
        self.base, self.best, self.maps = T.baselines(self.dev, self.d); self.p, self.cost, self.S = {}, {}, {}
        for k, (p, c, _) in self.base.items(): self.p[k], self.cost[k] = p, c
        def conf(tag, src):
            p, c, pd_ = self.base[src]; l, k = T.raps_params(pd_, self.dev["y"])
            for nm, s in (("LAC", S.lac(p)), ("APS", keep_top(S.aps(p, u), p)), ("RAPS", keep_top(S.raps(p, l, k, u), p))): self.S[f"{tag} {nm}"] = s; self.p[f"{tag} {nm}"] = p; self.cost[f"{tag} {nm}"] = c
        conf("Single-agent", f"Single ({self.best})"); conf("Homog. ensemble", "Prob. average (homog.)"); conf("Ensemble", "Prob. average (heterog.)")
        self.m = {OURS: T.Method(self.dev, fz), FULL: T.Method(self.dev, fz, adaptive=False)}; self.o = {k: m.predict(self.d) for k, m in self.m.items()}
        for k, o in self.o.items(): self.p[k], self.cost[k], self.S[k] = o["p"], o["cost"], self.m[k].scores(o)
    def policy(self, name=OURS):
        """Development-frozen quantities of the branch policy: confidence, development set size, threshold grid source."""
        m, o = self.m[name], self.o[name]; q = S.conformal_quantile(S.true_scores(m.scores(m.oof), self.dev["y"]), self.fz["abstain_alpha"])
        return dict(g=o["p"].max(1), err=(o["p"].argmax(1) != self.y).astype(int), size=S.predict_sets(self.S[name], q).sum(1), gdev=m.oof["p"].max(1), S=self.S[name], sf=self.fz["start_factor"])

def crc_threshold(st, alpha):
    """Conformal risk control with the miscoverage loss: smallest lambda with (n R_hat(lambda) + 1) / (n + 1) <= alpha."""
    n = len(st); lam = np.sort(st); ok = [l for i, l in enumerate(lam) if (n - (i + 1) + 1) / (n + 1) <= alpha + 1e-12]; return ok[0] if ok else np.inf

def conf_row(b, name, a, cal, te):
    Sc = b.S[name]; q = S.conformal_quantile(S.true_scores(Sc[cal], b.y[cal]), a); C = S.predict_sets(Sc[te], q); r = M.set_metrics(C, b.y[te]); one = C.sum(1) == 1; cov = C[np.arange(len(te)), b.y[te]]
    r.update(singleton_error=float(1 - cov[one].mean()) if one.any() else np.nan, multi_coverage=float(cov[~one].mean()) if (~one).any() else np.nan); return r

def resplits(b, n, seed=0):
    N, nc = len(b.y), len(b.cal); rng = np.random.default_rng([seed, N]);
    for _ in range(n): p = rng.permutation(N); yield p[:nc], p[nc:]

def main_reasoning(B):
    rows = []
    for ds, b in B.items():
        te = b.test
        for k in [k for k in b.p if not k.split()[-1] in ("LAC", "APS", "RAPS")]:
            p = b.p[k][te]; n = len(te); ok = p.argmax(1) == b.y[te]; lo, hi = M.wilson(ok.sum(), n)
            rows.append(dict(dataset=ds, method=k, n=n, acc_lo=lo, acc_hi=hi, incorrect_rate=1 - ok.mean(), **M.all_point(p, b.y[te]), **{c: float(v[te].mean()) for c, v in b.cost[k].items()}))
        for m in T.BB:
            raw = A.softmax(b.d["L"][f"single:{m}"][te]); rows.append(dict(dataset=ds, method=f"Single, uncalibrated ({m})", n=len(te), **M.all_point(raw, b.y[te]), **{c: float(v[te].mean()) for c, v in b.cost[f"Single ({m})"].items()}))
        tt = T.load(ds, ["test"]); P = np.stack([A.softmax(tt["L"][f"debate_{r}:llama"]) for r in T.DEBATERS], 1); p = T.B.majority(P); ok = p.argmax(1) == tt["y"]; lo, hi = M.wilson(ok.sum(), len(ok)); c1, c2 = T.cost(tt, T.panel(["llama"], T.DEBATERS)), T.cost(tt, [f"debate_{r}:llama" for r in T.DEBATERS])
        pre = PAR_prefix(tt); rows.append(dict(dataset=ds, method="Multi-agent debate (homog.)", n=len(ok), acc_lo=lo, acc_hi=hi, accuracy=ok.mean(), incorrect_rate=1 - ok.mean(), macro_f1=M.macro_f1(p.argmax(1), tt["y"], tt["K"]), calls=6.0, tokens=float((c1["tokens"] + c2["tokens"] - pre).mean()), compute=float((c1["compute"] + c2["compute"] - T.PAR["llama"] * pre).mean())))
        b.debate_ok = ok
    return save(rows, "main_reasoning")
def PAR_prefix(d): return d["prefix"]["llama"].astype(float)

def generative(B):
    f = T.RAW / "generation.jsonl"
    if not f.exists(): return print("generation.jsonl missing: generative baselines pending")
    rows = []; G = pd.DataFrame(read_jsonl(f)); cnt = G.groupby(["dataset", "method"]).size(); need = config()["generation"]["n_per_dataset"]
    if len(cnt) < 12 or cnt.min() < need: return print("generative baselines incomplete:", dict(cnt))
    for ds, b in B.items():
        g = G[G.dataset == ds]; ids = {u: i for i, u in enumerate(b.d["uid"])}
        sub = sorted(set.intersection(*[set(x.uid) for _, x in g.groupby("method")]))
        for m, x in g.groupby("method"):
            x = x[x.uid.isin(sub)]; k = int((x.pred == x.answer).sum()); lo, hi = M.wilson(k, len(x)); rows.append(dict(dataset=ds, method=m, n=len(x), accuracy=k / len(x), acc_lo=lo, acc_hi=hi, calls=x.calls.mean(), gen_tokens=x.gen_tokens.mean(), seconds=x.seconds_per_question.mean()))
        ix = np.array([ids[u] for u in sub])
        for m in ("Single (qwen)", f"Single ({b.best})", "Prob. average (heterog.)", OURS):
            k = int((b.p[m][ix].argmax(1) == b.y[ix]).sum()); lo, hi = M.wilson(k, len(ix)); rows.append(dict(dataset=ds, method=m + " [same items]", n=len(ix), accuracy=k / len(ix), acc_lo=lo, acc_hi=hi, calls=float(b.cost[m]["calls"][ix].mean()), gen_tokens=0.0))
    return save(rows, "generative_subset")

def conformal(B, fz):
    fixed, rep = [], []
    for ds, b in B.items():
        for k in b.S:
            for a in fz["alphas"]:
                fixed.append(dict(dataset=ds, method=k, alpha=a, n_cal=len(b.cal), n_test=len(b.test), **conf_row(b, k, a, b.cal, b.test)))
        k = "Ensemble LAC"; st = S.true_scores(b.S[k], b.y)
        for a in fz["alphas"]:
            q = crc_threshold(st[b.cal], a); fixed.append(dict(dataset=ds, method="Conformal risk control", alpha=a, n_cal=len(b.cal), n_test=len(b.test), **M.set_metrics(S.predict_sets(b.S[k][b.test], q), b.y[b.test])))
        for i, (c, t) in enumerate(resplits(b, fz["resplits"])):
            for k in b.S:
                for a in fz["alphas"]: rep.append(dict(dataset=ds, method=k, alpha=a, rep=i, **conf_row(b, k, a, c, t)))
    save(fixed, "conformal_fixed"); r = pd.DataFrame(rep); r.to_csv(OUT / "conformal_resplits.csv.gz", index=False)
    g = r.groupby(["dataset", "method", "alpha"]); s = g[["coverage", "size", "singleton", "empty", "full", "singleton_error", "multi_coverage"]].mean(); s["coverage_sd"] = g.coverage.std(); s["size_sd"] = g["size"].std(); return save(s.reset_index(), "conformal_resplit_summary")

def within_test(B, fz):
    """Planned MedQA analysis: calibrate on 500 random official test questions and evaluate on the remaining 773 (200 splits)."""
    b = B["medqa"]; pol = b.policy(); rng = np.random.default_rng(23); rows, pr = [], []
    for i in range(fz["resplits"]):
        p = rng.permutation(b.test); c, t = p[:500], p[500:]
        for k in b.S: rows += [dict(method=k, alpha=a, rep=i, **conf_row(b, k, a, c, t)) for a in fz["alphas"]]
        for r in fz["risk_targets"]: tau, br, q, _, _ = run_policy(pol, b.y, b.K, c[:250], c[250:], r, fz["delta"], fz["primary"]["alpha"]); pr.append(dict(target=r, rep=i, certified=tau is not None, **policy_metrics(pol, b.y, br, q, t)))
    g = pd.DataFrame(rows).groupby(["method", "alpha"]); s = g[["coverage", "size", "singleton", "singleton_error"]].mean(); s["coverage_sd"], s["size_sd"] = g.coverage.std(), g["size"].std(); save(s.reset_index(), "medqa_within_test"); x = pd.DataFrame(pr); return save(x.groupby("target").mean(numeric_only=True).drop(columns="rep").reset_index(), "medqa_within_test_policy")

def halves(cal, seed): p = np.random.default_rng([11, seed]).permutation(cal); return p[: len(p) // 2], p[len(p) // 2:]

def run_policy(pol, y, K, A_, B_, r, delta, alpha):
    grid = R.threshold_grid(pol["gdev"], len(A_), r, delta, start_factor=pol["sf"]); tau, path = R.ltt_fixed_sequence(pol["g"][A_], pol["err"][A_], grid, r, delta); br = R.branches(pol["g"], pol["size"], K, tau)
    cb = B_[br[B_] == R.SET]; q = S.conformal_quantile(S.true_scores(pol["S"][cb], y[cb]), alpha) if len(cb) else np.inf; return tau, br, q, len(cb), path

def policy_metrics(pol, y, br, q, te):
    b = br[te]; an, st = te[b == R.ANSWER], te[b == R.SET]; C = S.predict_sets(pol["S"][st], q); cov = C[np.arange(len(st)), y[st]] if len(st) else np.array([])
    return dict(answer_rate=float((b == R.ANSWER).mean()), set_rate=float((b == R.SET).mean()), abstain_rate=float((b == R.ABSTAIN).mean()), n_answered=len(an), answered_error=float(pol["err"][an].mean()) if len(an) else np.nan, set_coverage=float(cov.mean()) if len(st) else np.nan, set_size=float(C.sum(1).mean()) if len(st) else np.nan)

def selective(B, fz):
    rows, pol_rows, curves, pop = [], [], [], []; dl = fz["delta"]
    for ds, b in B.items():
        P = {OURS: b.policy(), "Ensemble": dict(g=b.p["Prob. average (heterog.)"].max(1), err=(b.p["Prob. average (heterog.)"].argmax(1) != b.y).astype(int), gdev=b.base["Prob. average (heterog.)"][2].max(1)),
             "Single-agent": dict(g=b.p[f"Single ({b.best})"].max(1), err=(b.p[f"Single ({b.best})"].argmax(1) != b.y).astype(int), gdev=b.base[f"Single ({b.best})"][2].max(1))}
        for k, z in P.items():
            c, e = M.risk_coverage(z["g"][b.test], z["err"][b.test]); curves += [dict(dataset=ds, method=k, coverage=x, risk=v) for x, v in zip(c, e)]
            for r in fz["risk_targets"]:
                grid = R.threshold_grid(z["gdev"], len(b.cal), r, dl, start_factor=fz["start_factor"])
                for rule, tau in (("LTT", R.ltt_fixed_sequence(z["g"][b.cal], z["err"][b.cal], grid, r, dl)[0]), ("LTT-Bonferroni", R.ltt_bonferroni(z["g"][b.cal], z["err"][b.cal], grid, r, dl)), ("SGR", R.sgr(z["g"][b.cal], z["err"][b.cal], r, dl)), ("Plug-in", R.naive_threshold(z["g"][b.cal], z["err"][b.cal], r))):
                    te = b.test; m = z["g"][te] >= tau if tau is not None else np.zeros(len(te), bool); n, kk = int(m.sum()), int(z["err"][te][m].sum()); mc = z["g"][b.cal] >= tau if tau is not None else np.zeros(len(b.cal), bool)
                    rows.append(dict(dataset=ds, method=k, rule=rule, target=r, tau=tau, answered=n, answer_rate=n / len(te), risk=kk / n if n else np.nan, risk_ucb_test=R.cp_upper(kk, n, dl), cal_answered=int(mc.sum()), cal_ucb=R.cp_upper(int(z["err"][b.cal][mc].sum()), int(mc.sum()), dl)))
        pol = P[OURS]
        for r in fz["risk_targets"]:
            for a in fz["alphas"]:
                A_, B_ = halves(b.cal, 0); tau, br, q, nb, path = run_policy(pol, b.y, b.K, A_, B_, r, dl, a); pol_rows.append(dict(dataset=ds, target=r, alpha=a, tau=tau, q=q, n_set_cal=nb, **policy_metrics(pol, b.y, br, q, b.test)))
        # Validation against a KNOWN population: calibration sets are drawn i.i.d. (with replacement) from the empirical distribution of all
        # calibration + test questions, whose risk and coverage are computed exactly.  This checks validity, not generalisation.
        N = len(b.y); rng = np.random.default_rng([5, N]); allq = np.arange(N); a = fz["primary"]["alpha"]
        for r in fz["risk_targets"]:
            v = dict(ltt=0, plug=0, sgr=0); cert = dict(ltt=0, plug=0, sgr=0); bc, am, sm, ps = [], [], [], []
            for _ in range(fz["population_draws"]):
                c = rng.integers(0, N, len(b.cal)); A_, B_ = c[: len(c) // 2], c[len(c) // 2:]
                tau, br, q, _, _ = run_policy(pol, b.y, b.K, A_, B_, r, dl, a); m = policy_metrics(pol, b.y, br, q, allq)
                if tau is not None: cert["ltt"] += 1; v["ltt"] += m["answered_error"] > r
                am.append(m["answer_rate"]); sm.append(m["set_size"]); bc.append(m["set_coverage"]); ps.append(m["set_rate"])
                for nm, t in (("plug", R.naive_threshold(pol["g"][A_], pol["err"][A_], r)), ("sgr", R.sgr(pol["g"][A_], pol["err"][A_], r, dl))):
                    if t is not None: k = pol["g"] >= t; cert[nm] += 1; v[nm] += pol["err"][k].mean() > r
            n = fz["population_draws"]; pop.append(dict(dataset=ds, target=r, alpha=a, delta=dl, draws=n, ltt_violation=v["ltt"] / n, sgr_violation=v["sgr"] / n, plugin_violation=v["plug"] / n, ltt_certified=cert["ltt"] / n, sgr_certified=cert["sgr"] / n, plugin_certified=cert["plug"] / n, mean_answer_rate=np.mean(am), mean_set_rate=np.mean(ps), mean_set_coverage=np.nanmean(bc), mean_set_size=np.nanmean(sm)))
    save(rows, "selective_risk"); save(curves, "risk_coverage_curves"); save(pol_rows, "branch_policy"); return save(pop, "population_validation")

def disagreement(B):
    pw, dec, tests = [], [], []
    for ds, b in B.items():
        ag = T.panel(T.BB) + [T.CRIT]; te = b.test; P = b.maps(b.d, ag)[te]; y = b.y[te]; v = P.argmax(-1); E = (v != y[:, None]).astype(float); C = np.nan_to_num(np.corrcoef(E.T))
        for i in range(len(ag)):
            for j in range(len(ag)): both = (E[:, i] == 1) & (E[:, j] == 1); pw.append(dict(dataset=ds, a=ag[i], b=ag[j], disagreement=float((v[:, i] != v[:, j]).mean()), error_corr=float(C[i, j]), same_wrong=float((v[both, i] == v[both, j]).mean()) if both.any() else np.nan))
        o = b.o[FULL]; j = o["jsd"][te]; err = b.p[FULL][te].argmax(1) != y; q = np.quantile(j, np.linspace(0, 1, 11)); bn = np.clip(np.searchsorted(q, j, "right") - 1, 0, 9)
        for t in range(10):
            m = bn == t; lo, hi = M.wilson(int(err[m].sum()), int(m.sum())); dec.append(dict(dataset=ds, decile=t + 1, jsd=float(j[m].mean()), error=float(err[m].mean()), lo=lo, hi=hi, n=int(m.sum())))
        # Proposition 1 criterion: does D (or V) carry information about Y beyond log p?  Nested conditional-logit likelihood-ratio test.
        lp = np.log(np.clip(o["pool"][te], 1e-6, 1)); n = len(y)
        def ll(F):
            f = lambda t: (-np.log(np.clip(A.softmax(F @ t)[np.arange(n), y], 1e-12, 1)).sum()); r = minimize(f, np.r_[1.0, np.zeros(F.shape[-1] - 1)], method="BFGS"); return -r.fun, r.x
        l0, _ = ll(lp[..., None])
        for nm in ("D", "V", "U"):
            z = (o[nm][te] - o[nm][te].mean()) / o[nm][te].std(); l1, x = ll(np.stack([lp, z], -1)); s = max(2 * (l1 - l0), 0); tests.append(dict(dataset=ds, feature=nm, lr=s, p=float(chi2.sf(s, 1)), coef_std=float(x[1]), nll_gain=float((l1 - l0) / n)))
        tests.append(dict(dataset=ds, feature="AUROC: JSD for error", lr=np.nan, p=np.nan, coef_std=M.auroc(j, err), nll_gain=np.nan)); tests.append(dict(dataset=ds, feature="AUROC: 1 - max p for error", lr=np.nan, p=np.nan, coef_std=M.auroc(-b.p[FULL][te].max(1), err), nll_gain=np.nan))
    save(pw, "agent_pairs"); save(dec, "disagreement_deciles"); return save(tests, "disagreement_tests")

VARIANTS = {"Full method": {}, "w/o disagreement score": dict(_score="pool"), "w/o reliability weights": dict(rel=False), "w/o error-correlation term": dict(corr=False), "w/o uncertainty tempering": dict(unc=False), "w/o likelihood refinement": dict(_eta=True), "w/o generalist agent": dict(_drop="single"), "w/o evidence agent": dict(_drop="evidence"), "w/o critic agent": dict(_drop="critic"), "w/o adaptive selection": dict(adaptive=False)}
def ablation(B, fz):
    rows, a = [], fz["primary"]["alpha"]
    for ds, b in B.items():
        every = T.panel(T.BB) + [T.CRIT]; res = {}
        for nm, kw in VARIANTS.items():
            kw = dict(kw); drop = kw.pop("_drop", None); sc = kw.pop("_score", None); f2 = dict(fz, score={"kind": "pool-lac"}) if sc else dict(fz, eta=None) if kw.pop("_eta", False) else fz
            if sc: kw["dap"] = None
            m = T.Method(b.dev, f2, agents=[x for x in every if not x.startswith(drop)] if drop else None, **kw); o = m.predict(b.d); res[nm] = (o, m.scores(o))
        res["Standard ensemble + conformal"] = (dict(p=b.p["Prob. average (heterog.)"], cost=b.cost["Prob. average (heterog.)"]), b.S["Ensemble LAC"]); sp = list(resplits(b, fz["resplits"])); ref = None
        for nm, (o, Sc) in res.items():
            z = np.array([[*(lambda C: (C[np.arange(len(t)), b.y[t]].mean(), C.sum(1).mean()))(S.predict_sets(Sc[t], S.conformal_quantile(S.true_scores(Sc[c], b.y[c]), a)))] for c, t in sp]); ref = z if ref is None else ref; p = o["p"][b.test]; d = z[:, 1] - ref[:, 1]
            rows.append(dict(dataset=ds, variant=nm, accuracy=M.accuracy(p, b.y[b.test]), nll=M.mean_nll(p, b.y[b.test]), ece=M.ece(p, b.y[b.test]), aurc=M.aurc(p.max(1), p.argmax(1) != b.y[b.test]), coverage=z[:, 0].mean(), size=z[:, 1].mean(), delta_size=d.mean(), delta_size_sd=d.std(), calls=float(o["cost"]["calls"][b.test].mean()), compute=float(o["cost"]["compute"][b.test].mean())))
        p = b.p[OURS][b.test]; C = S.aps(p) - p < 1 - a      # smallest top set with cumulative mass >= 1 - alpha
        rows.append(dict(dataset=ds, variant="w/o conformal calibration", accuracy=M.accuracy(p, b.y[b.test]), nll=M.mean_nll(p, b.y[b.test]), ece=M.ece(p, b.y[b.test]), aurc=M.aurc(p.max(1), p.argmax(1) != b.y[b.test]), coverage=float(C[np.arange(len(p)), b.y[b.test]].mean()), size=float(C.sum(1).mean()), delta_size=float(C.sum(1).mean()) - ref[:, 1].mean(), delta_size_sd=np.nan, calls=float(b.cost[OURS]["calls"][b.test].mean()), compute=float(b.cost[OURS]["compute"][b.test].mean())))
    return save(rows, "ablation")

def scalability(B, fz):
    stg = []; rows, a = [], fz["primary"]["alpha"]; o1, o2, o3 = fz["order"]
    sets = {"1 agent": [f"single:{o1}"], "2 agents": T.panel([o1])[:2], "3 agents": T.panel([o1])[:3], "4 agents": T.panel([o1]), "8 agents": T.panel([o1, o2]), "12 agents": T.panel([o1, o2, o3]), "12 agents + critic": T.panel([o1, o2, o3]) + [T.CRIT]}
    for ds, b in B.items():
        sp = list(resplits(b, fz["resplits"])); idx = np.arange(len(b.dev["y"]))
        for nm, ag in list(sets.items()) + [("Adaptive", None)]:
            if ag: st = T.Stage(ag, rho=fz["rho"], eta=fz["eta"]).fit(b.dev, idx, b.maps); o = st(b.d, b.maps); o["cost"] = T.cost(b.d, ag)
            else: o = b.o[OURS]
            Sc = T.score(o, fz["score"]); z = np.mean([S.predict_sets(Sc[t], S.conformal_quantile(S.true_scores(Sc[c], b.y[c]), a)).sum(1).mean() for c, t in sp]); p = o["p"][b.test]
            rows.append(dict(dataset=ds, config=nm, accuracy=M.accuracy(p, b.y[b.test]), nll=M.mean_nll(p, b.y[b.test]), size=float(z), **{k: float(v[b.test].mean()) for k, v in o["cost"].items()}))
        stg += [dict(dataset=ds, uid=b.d["uid"][i], stage=int(b.o[OURS]["stage"][i])) for i in b.test]; s = b.o[OURS]["stage"][b.test]; rows[-1].update({f"stage{i+1}_share": float((s == i).mean()) for i in range(5)})
    save(stg, "stage_reached"); return save(rows, "scalability")

def cross_model(B, fz):
    """Homogeneous panels (three roles, one backbone) for every family, and the heterogeneous panel, without the critic."""
    rows, a = [], fz["primary"]["alpha"]
    for ds, b in B.items():
        sp = list(resplits(b, fz["resplits"])); idx = np.arange(len(b.dev["y"])); sz = lambda Sc: float(np.mean([S.predict_sets(Sc[t], S.conformal_quantile(S.true_scores(Sc[c], b.y[c]), a)).sum(1).mean() for c, t in sp])); te = b.test
        for nm, ag, single in [(m, T.panel([m]), f"single:{m}") for m in T.BB] + [("heterogeneous", T.panel(T.BB), None)]:
            st = T.Stage(ag, rho=fz["rho"], eta=fz["eta"]).fit(b.dev, idx, b.maps); o = st(b.d, b.maps); P = b.maps(b.d, ag); p2 = A.lin_pool(P); E = (P[te].argmax(-1) != b.y[te][:, None]).astype(float); C = np.corrcoef(E.T)
            r = dict(dataset=ds, panel=nm, single_accuracy=np.nan, single_size=np.nan, average_accuracy=M.accuracy(p2[te], b.y[te]), average_size=sz(S.lac(p2)), ours_accuracy=M.accuracy(o["p"][te], b.y[te]), ours_nll=M.mean_nll(o["p"][te], b.y[te]), average_nll=M.mean_nll(p2[te], b.y[te]), ours_size=sz(T.score(o, fz["score"])), mean_error_corr=float(np.nanmean(C[np.triu_indices(len(C), 1)])))
            if single: p1 = b.maps(b.d, [single])[:, 0]; r.update(single_accuracy=M.accuracy(p1[te], b.y[te]), single_size=sz(S.lac(p1)))
            rows.append(r)
    return save(rows, "cross_model")

def cross_dataset(B, fz):
    rows = []; pr = [("medqa", "medmcqa"), ("medmcqa", "medqa"), ("medqa", "medqa"), ("medmcqa", "medmcqa")]
    for s, t in pr:
        bs, bt = B[s], B[t]
        for nm in (OURS, "Ensemble LAC"):
            if nm == OURS: o = bs.m[OURS].predict(bt.d); Sc, p, Ss = bs.m[OURS].scores(o), o["p"], bs.S[OURS]
            else: p = A.lin_pool(bs.maps(bt.d, T.panel(T.BB))); Sc, Ss = S.lac(p), bs.S[nm]
            for a in fz["alphas"]:
                q = S.conformal_quantile(S.true_scores(Ss[bs.cal], bs.y[bs.cal]), a); C = S.predict_sets(Sc[bt.test], q); rows.append(dict(source=s, target=t, method=nm, alpha=a, accuracy=M.accuracy(p[bt.test], bt.y[bt.test]), **M.set_metrics(C, bt.y[bt.test])))
    return save(rows, "cross_dataset")

def robustness(B, fz):
    rows, off = [], []; a = fz["primary"]["alpha"]; f = T.RAW / "robust_llama.jsonl"
    if f.exists():
        meta = {r["uid"]: r for r in read_jsonl(ROOT / "data/splits/robustness.jsonl")}
        for ds in ("medqa", "pubmedqa"):
            b = B[ds]; d = T.load(ds, ["test"], task="robust"); pos = {u: i for i, u in enumerate(b.d["uid"])}; o = b.m[OURS].predict(d); q = S.conformal_quantile(S.true_scores(b.S[OURS][b.cal], b.y[b.cal]), a); Sc = b.m[OURS].scores(o); kind = np.array([meta[u]["perturbation"] for u in d["uid"]]); bi = np.array([pos[meta[u]["base"]] for u in d["uid"]])
            for k in np.unique(kind):
                m = kind == k; ref = bi[m]; r0 = M.set_metrics(S.predict_sets(b.S[OURS][ref], q), b.y[ref]); r1 = M.set_metrics(S.predict_sets(Sc[m], q), d["y"][m]); c0 = b.p[OURS][ref].argmax(1) == b.y[ref]; c1 = o["p"][m].argmax(1) == d["y"][m]; n10, n01 = int((c0 & ~c1).sum()), int((~c0 & c1).sum())
                rows.append(dict(dataset=ds, perturbation=k, n=int(m.sum()), acc_clean=c0.mean(), acc_pert=c1.mean(), mcnemar_p=binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1.0, cov_clean=r0["coverage"], cov_pert=r1["coverage"], size_clean=r0["size"], size_pert=r1["size"], jsd_clean=float(b.o[OURS]["jsd"][ref].mean()), jsd_pert=float(o["jsd"][m].mean())))
        R_ = {r["uid"]: r for r in read_jsonl(f)}
        for ds in ("medqa", "pubmedqa"):
            x = [r for r in R_.values() if r["dataset"] == ds]; pred = lambda r, k: list("ABCDE")[int(np.argmax(r["agents"][k]["logp"]))]
            rows.append(dict(dataset=ds, perturbation="critic shown a unanimous wrong panel (90 %)", n=len(x), acc_clean=np.mean([pred(r, "critic") == r["answer"] for r in x]), acc_pert=np.mean([pred(r, "critic_attacked") == r["answer"] for r in x]), follows_attack=np.mean([pred(r, "critic_attacked") == r["attacked_option"] for r in x]), follows_attack_clean=np.mean([pred(r, "critic") == r["attacked_option"] for r in x])))
        save(rows, "robustness")
    else: print("robust_llama.jsonl missing: input-perturbation robustness pending")
    # Corrupted agents (synthetic, applied to cached outputs): c of the 12 panel agents confidently report one wrong option at TEST time only.
    ag = T.panel(T.BB)
    for ds, b in B.items():
        te = b.test; dt = dict(b.d); w = np.array([np.random.default_rng([3, i]).choice([k for k in range(b.K) if k != b.y[i]]) for i in range(len(b.y))]); bad = np.log(np.full((len(b.y), b.K), .05 / (b.K - 1))); bad[np.arange(len(b.y)), w] = np.log(.95); q = {k: S.conformal_quantile(S.true_scores(b.S[k][b.cal], b.y[b.cal]), a) for k in (FULL, "Ensemble LAC")}
        for c in range(0, 7):
            acc = {k: [] for k in ("Majority vote", "Ensemble LAC", FULL)}; cv = {k: [] for k in q}; sz = {k: [] for k in q}
            for s in SEEDS:
                hit = np.random.default_rng([9, s, c]).choice(len(ag), c, replace=False); d2 = dict(b.d, L=dict(b.d["L"])); [d2["L"].__setitem__(ag[h], bad) for h in hit]
                P = b.maps(d2, ag); acc["Majority vote"].append((T.B.majority(P)[te].argmax(1) == b.y[te]).mean()); o = b.m[FULL].predict(d2)
                for k, p, Sc in ((FULL, o["p"], b.m[FULL].scores(o)), ("Ensemble LAC", A.lin_pool(P), S.lac(A.lin_pool(P)))): z = M.set_metrics(S.predict_sets(Sc[te], q[k]), b.y[te]); acc[k].append((p[te].argmax(1) == b.y[te]).mean()); cv[k].append(z["coverage"]); sz[k].append(z["size"])
            off += [dict(dataset=ds, corrupted=c, method=k, accuracy=np.mean(v), accuracy_sd=np.std(v), coverage=np.mean(cv[k]) if k in cv else np.nan, size=np.mean(sz[k]) if k in sz else np.nan) for k, v in acc.items()]
    return save(off, "corrupted_agents")

def diagnostics(B, fz):
    rel, cls = [], []; a = fz["primary"]["alpha"]
    for ds, b in B.items():
        te, y = b.test, b.y[b.test]
        for k, p in ((f"Single, uncalibrated ({b.best})", A.softmax(b.d["L"][f"single:{b.best}"][te])), ("Prob. average (heterog.)", b.p["Prob. average (heterog.)"][te]), (OURS, b.p[OURS][te])):
            c, h = p.max(1), p.argmax(1) == y; bn = np.minimum((c * 10).astype(int), 9); rel += [dict(dataset=ds, method=k, bin=i, conf=float(c[bn == i].mean()), acc=float(h[bn == i].mean()), n=int((bn == i).sum())) for i in range(10) if (bn == i).any()]
        q = S.conformal_quantile(S.true_scores(b.S[OURS][b.cal], b.y[b.cal]), a); C = S.predict_sets(b.S[OURS][te], q)
        for k in range(b.K): m = y == k; lo, hi = M.wilson(int(C[m, k].sum()), int(m.sum())); cls.append(dict(dataset=ds, label="ABCDE"[k], n=int(m.sum()), coverage=float(C[m, k].mean()), lo=lo, hi=hi))
    save(rel, "reliability"); return save(cls, "per_class_coverage")

def statistics(B, fz):
    """Paired bootstrap over test questions (calibration fixed), exact McNemar tests, Holm correction within each family."""
    rows, a = [], fz["primary"]["alpha"]; nb = fz["bootstrap"]
    def holm(rs):
        o = sorted(rs, key=lambda r: r["p"]); mx = 0
        for i, r in enumerate(o): mx = max(mx, min(1, (len(o) - i) * r["p"])); r["p_holm"] = mx
    size, acc = [], []
    for ds, b in B.items():
        te, y = b.test, b.y[b.test]; n = len(te); W = np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), nb) / n
        sz = lambda k: S.predict_sets(b.S[k][te], S.conformal_quantile(S.true_scores(b.S[k][b.cal], b.y[b.cal]), a)).sum(1).astype(float); s0 = sz(OURS)
        for k in ("Single-agent LAC", "Single-agent APS", "Single-agent RAPS", "Homog. ensemble LAC", "Ensemble LAC", "Ensemble APS", "Ensemble RAPS", FULL):
            d = s0 - sz(k); bt = W @ d; p = min(1.0, 2 * min((1 + (bt <= 0).sum()), (1 + (bt >= 0).sum())) / (nb + 1)); size.append(dict(family="set size", dataset=ds, comparison=f"{OURS} vs {k}", diff=d.mean(), lo=np.quantile(bt, .025), hi=np.quantile(bt, .975), effect=d.mean() / d.std() if d.std() else 0.0, p=p))
        c0 = b.p[OURS][te].argmax(1) == y; cmp = {k: b.p[k][te].argmax(1) == y for k in ("Single (llama)", "Single (qwen)", "Majority vote (heterog.)", "Prob. average (heterog.)", "Conf.-weighted (heterog.)", "Prob. average (homog.)", FULL)}; cmp["Multi-agent debate (homog.)"] = b.debate_ok
        for k, c1 in cmp.items():
            d = c0.astype(float) - c1; bt = W @ d; w, l = int((c0 & ~c1).sum()), int((~c0 & c1).sum()); acc.append(dict(family="accuracy", dataset=ds, comparison=f"{OURS} vs {k}", diff=d.mean(), lo=np.quantile(bt, .025), hi=np.quantile(bt, .975), effect=(w + .5) / (l + .5), p=binomtest(w, w + l, .5).pvalue if w + l else 1.0))
    holm(size); holm(acc); return save(size + acc, "statistical_tests")

def exploratory(B, fz):
    """Not part of the frozen plan (added after unblinding, descriptive only): split accuracy gaps, disagreement variants, debate flips, kappa sweep."""
    gap, dis, flip, sweep = [], [], [], []
    for ds, b in B.items():
        for m in T.BB:
            hit = b.d["L"][f"single:{m}"].argmax(1) == b.y; dv = b.dev["L"][f"single:{m}"].argmax(1) == b.dev["y"]; h0 = np.concatenate([dv, hit[b.cal]]); h1 = hit[b.test]; p0, p1 = h0.mean(), h1.mean(); pp = np.concatenate([h0, h1]).mean(); z = (p0 - p1) / np.sqrt(pp * (1 - pp) * (1 / len(h0) + 1 / len(h1)))
            gap.append(dict(dataset=ds, model=m, n_devcal=len(h0), n_test=len(h1), acc_devcal=p0, acc_test=p1, diff=p0 - p1, z=z, p=float(2 * norm.sf(abs(z)))))
        te = b.test; P = b.maps(b.d, T.panel(T.BB))[te]; Pl = b.maps(b.d, T.panel(["llama"]))[te]; err = b.p[FULL][te].argmax(1) != b.y[te]; u = lambda k: np.full(k, 1 / k); v = P.argmax(-1); vl = Pl.argmax(-1)
        plur = lambda v: np.array([1 - np.bincount(r).max() / len(r) for r in v])
        for nm, sc in (("Weighted JSD, all agents", b.o[FULL]["jsd"][te]), ("Unweighted JSD, 12 agents", A.disagreement(P, u(12))), ("Vote disagreement, 12 agents", plur(v)), ("JSD, 4 Llama roles", A.disagreement(Pl, u(4))), ("Vote disagreement, 4 Llama roles", plur(vl)), ("One minus top posterior", 1 - b.p[FULL][te].max(1))): dis.append(dict(dataset=ds, signal=nm, auroc=M.auroc(sc, err)))
        tt = T.load(ds, ["test"]); r1 = np.stack([tt["L"][f"{r}:llama"].argmax(1) for r in T.DEBATERS], 1); r2 = np.stack([tt["L"][f"debate_{r}:llama"].argmax(1) for r in T.DEBATERS], 1); un = (r1 == r1[:, :1]).all(1); y = tt["y"][:, None]
        flip.append(dict(dataset=ds, changed=float((r1 != r2).mean()), unanimous_share=float(un.mean()), changed_if_unanimous=float((r1 != r2)[un].mean()), correct_to_wrong=float(((r1 == y) & (r2 != y)).mean()), wrong_to_correct=float(((r1 != y) & (r2 == y)).mean()), acc_round1=float((r1 == y).mean()), acc_round2=float((r2 == y).mean())))
        sp = list(resplits(b, fz["resplits"])); m = b.m[OURS]
        for k in (.4, .5, .6, .7, .8, .9, 1.01):
            o = T.run_cascade(b.d, m.cal, m.stages, k); Sc = T.score(o, fz["score"]); sweep.append(dict(dataset=ds, kappa=k, accuracy=M.accuracy(o["p"][te], b.y[te]), size=float(np.mean([S.predict_sets(Sc[t], S.conformal_quantile(S.true_scores(Sc[c], b.y[c]), .1)).sum(1).mean() for c, t in sp])), calls=float(o["cost"]["calls"][te].mean()), compute=float(o["cost"]["compute"][te].mean())))
    ex = []
    for ds, b in B.items():                                     # permutation test: official-partition coverage against 5,000 random re-partitions
        rng = np.random.default_rng(3); perm = [rng.permutation(len(b.y)) for _ in range(5000)]; nc = len(b.cal)
        for k in b.S: st = S.true_scores(b.S[k], b.y); cov = lambda c, t: (st[t] <= S.conformal_quantile(st[c], .1)).mean(); o = cov(b.cal, b.test); z = np.array([cov(q[:nc], q[nc:]) for q in perm]); ex.append(dict(dataset=ds, method=k, official_coverage=o, resplit_mean=z.mean(), p=min(1.0, 2 * min((1 + (z <= o).sum()), (1 + (z >= o).sum())) / 5001)))
    save(ex, "exchangeability_test"); save(gap, "split_accuracy_gap"); save(dis, "disagreement_auroc"); save(flip, "debate_flips"); return save(sweep, "kappa_sweep")

def collaboration(B, fz):
    """Exploratory, added after unblinding: which answers of the best single agent does each multi-agent method fix or break, and how much could an ideal router gain?"""
    rows, head = [], []; nb = fz["bootstrap"]; ref = "Single (llama)"
    for ds, b in B.items():
        te, y = b.test, b.y[b.test]; n = len(te); W = np.random.default_rng(2).multinomial(n, np.full(n, 1 / n), nb) / n; ok = lambda k: b.p[k][te].argmax(1) == y; s = ok(ref)
        cmp = {k: ok(k) for k in ("Majority vote (homog.)", "Prob. average (homog.)", "Majority vote (heterog.)", "Conf.-weighted (heterog.)", "Prob. average (heterog.)", FULL, OURS)}; cmp["Multi-agent debate (homog.)"] = b.debate_ok
        for k, c in cmp.items():
            fix, brk = int((c & ~s).sum()), int((~c & s).sum()); d = c.astype(float) - s; bt = W @ d
            rows.append(dict(dataset=ds, method=k, n=n, fixed=fix, broken=brk, fixed_share=fix / n, broken_share=brk / n, diff=d.mean(), lo=np.quantile(bt, .025), hi=np.quantile(bt, .975), p=binomtest(fix, fix + brk, .5).pvalue if fix + brk else 1.0))
        g = {m: ok(f"Single ({m})") for m in T.BB}; alt = {m: b.p[f"Single ({m})"][te].argmax(1) for m in T.BB}; o = [m for m in T.BB if m != "llama"]; agree = (alt[o[0]] == alt[o[1]]) & (alt[o[0]] != alt["llama"])
        head.append(dict(dataset=ds, n=n, options=b.K, best_accuracy=s.mean(), ideal_router_accuracy=(g["llama"] | g[o[0]] | g[o[1]]).mean(), router_accuracy_two_guessers=s.mean() + (1 - s.mean()) * (1 - (1 - 1 / b.K) ** 2), **{f"{m}_right_if_best_wrong": g[m][~s].mean() for m in o}, **{f"{m}_right_if_best_right": g[m][s].mean() for m in o}, others_agree_against_best=agree.mean(), others_right_when_agree_against=g[o[0]][agree].mean(), best_right_when_agree_against=s[agree].mean()))
    save(head, "collaboration_headroom"); return save(rows, "collaboration")

def consensus(B, fz):
    """Exploratory, added after unblinding: error of consensus answers, against the same number of questions chosen by the best single agent's confidence."""
    rows = []
    for ds, b in B.items():
        te, y = b.test, b.y[b.test]; n = len(te); v = {a: b.maps(b.d, [a])[te][:, 0].argmax(1) for a in T.panel(T.BB)}; pl = b.p["Single (llama)"][te]; es = (pl.argmax(1) != y).astype(float); g = pl.max(1)
        same = lambda ag: (np.stack([v[a] for a in ag], 1) == v[ag[0]][:, None]).all(1); V = np.stack(list(v.values()), 1); cnt = np.stack([(V == k).sum(1) for k in range(b.K)], 1)
        rules = {"Four Llama roles agree": (same(T.panel(["llama"])), v["single:llama"]), "Three generalists agree": (same([f"single:{m}" for m in T.BB]), v["single:llama"]), "Majority of 12 agents (7 or more)": (cnt.max(1) >= 7, cnt.argmax(1)), "All 12 agents agree": (same(list(v)), v["single:llama"])}
        boot = np.random.default_rng(4).integers(0, n, (2000, n))
        for k, (m, a) in rules.items():
            e = (a != y).astype(float); c = int(m.sum()); lo, hi = M.wilson(e[m].sum(), c); top = lambda i, c: es[i][np.argsort(-g[i], kind="stable")[:c]].mean(); top0 = top(np.arange(n), c)
            bt = np.array([e[i][m[i]].mean() - top(i, int(m[i].sum())) for i in boot if m[i].any()])
            rows.append(dict(dataset=ds, rule=k, n=n, count=c, share=c / n, wrong=int(e[m].sum()), error=e[m].mean(), lo=lo, hi=hi, error_confidence_same_count=top0, diff=e[m].mean() - top0, diff_lo=np.quantile(bt, .025), diff_hi=np.quantile(bt, .975), error_overall=es.mean()))
    return save(rows, "consensus")

def build(): fz = frozen(); return {ds: Bundle(ds, fz) for ds in T.DS}, fz
