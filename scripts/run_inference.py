"""Cached, resumable agent inference.  Example: python scripts/run_inference.py --model llama --task main"""
import argparse, hashlib, json, sys, time, pathlib, platform, resource
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
from src.utils.io import ROOT, config, read_jsonl, append_jsonl, repair_jsonl
from src.agents import prompts as P
from src.models.backbone import Backbone
ORDER = ["gemma", "qwen", "llama"]
soft = lambda l: (np.exp(np.array(l) - np.max(l)) / np.exp(np.array(l) - np.max(l)).sum())

def items_for(task):
    if task == "main":
        return [r for ds in ("medqa", "medmcqa", "pubmedqa") for sp in ("dev", "cal", "test") for r in read_jsonl(ROOT / f"data/splits/{ds}_{sp}.jsonl")]
    return read_jsonl(ROOT / "data/splits/robustness.jsonl")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--task", default="main")
    ap.add_argument("--model-dir", default=str(ROOT.parent / "models")); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    cfg = config(); out = ROOT / f"results/raw/{a.task}_{a.model}.jsonl"
    phash = hashlib.sha256((ROOT / "src/agents/prompts.py").read_bytes()).hexdigest()[:12]
    done = {r["uid"] for r in repair_jsonl(out)}; items = [r for r in items_for(a.task) if r["uid"] not in done]
    critic = a.model == cfg["critic_backbone"]; other = {}
    if critic:
        for m in ORDER:
            if m != a.model: other[m] = {r["uid"]: r for r in read_jsonl(ROOT / f"results/raw/{a.task}_{m}.jsonl")}
        items = [r for r in items if all(r["uid"] in o for o in other.values())]
    bb = Backbone(a.model, a.model_dir); roles = ["single"] + P.PANEL; suf = [bb.suffix_ids(P.role_suffix(r)) for r in roles]
    pre = {r["uid"]: bb.prefix_ids(P.prefix(r)) for r in items}; S = sum(map(len, suf))
    items.sort(key=lambda r: (critic and r["split"] == "test", len(pre[r["uid"]])))   # only test questions get debate prompts
    batches, cur = [], []
    for r in items:
        if cur and ((critic and cur[-1]["split"] != r["split"] and "test" in (cur[-1]["split"], r["split"])) or (len(cur) + 1) * (len(pre[r["uid"]]) + S) > cfg["tokens_per_batch"]): batches.append(cur); cur = []
        cur.append(r)
    if cur: batches.append(cur)
    order = np.random.default_rng(0).permutation(len(batches))       # mixed lengths give an honest ETA
    if a.limit: order = order[: a.limit]
    log = open(ROOT / f"logs/{a.task}_{a.model}.log", "a"); t0 = time.time(); ntok = 0; nq = 0
    say = lambda s: (print(s, flush=True), log.write(s + "\n"), log.flush())
    say(json.dumps(dict(event="start", time=time.strftime("%F %T"), model=a.model, sha256=cfg["models"][a.model]["sha256"], prompts=phash, torch=torch.__version__, py=platform.python_version(), todo=len(items), batches=len(batches), suffix_tokens=S)))
    for b, bi in enumerate(order):
        bt = batches[bi]; t = time.time(); px = [pre[r["uid"]] for r in bt]
        h, cache, n1 = bb.forward(px, [suf] * len(bt), keep_cache=critic); rows = []
        for i, r in enumerate(bt):
            lp, mass = bb.option_logp(h[i], list(r["options"]))
            rows.append(dict(uid=r["uid"], dataset=r["dataset"], split=r["split"], answer=r["answer"], model=a.model, prompts=phash, prefix_tokens=len(px[i]),
                             agents={ro: dict(logp=[round(float(x), 5) for x in lp[j]], mass=round(float(mass[j]), 4), tokens=len(suf[j])) for j, ro in enumerate(roles)}))
        t1 = time.time() - t; n2 = 0; t = time.time()
        if critic:
            s2 = []
            for r, row in zip(bt, rows):
                L = list(r["options"]); src = [other[m][r["uid"]]["agents"] for m in other] + [row["agents"]]
                panel = {ro: np.mean([soft(s[ro]["logp"]) for s in src], 0) for ro in P.PANEL}; s = [bb.suffix_ids(P.critic_suffix(panel, L))]
                own = {ro: L[int(np.argmax(row["agents"][ro]["logp"]))] for ro in P.PANEL}
                if a.task == "main" and r["split"] == "test": s += [bb.suffix_ids(P.debate_suffix(ro, own)) for ro in P.PANEL]
                if a.task == "robust":                              # adversarial panel: unanimous 90 % vote for one fixed wrong option
                    w = np.random.default_rng(int(hashlib.sha256(r["uid"].encode()).hexdigest()[:8], 16)).choice([k for k in range(len(L)) if L[k] != r["answer"]])
                    q = np.full(len(L), 0.1 / (len(L) - 1)); q[w] = 0.9; row["attacked_option"] = L[w]; s.append(bb.suffix_ids(P.critic_suffix({ro: q for ro in P.PANEL}, L)))
                s2.append(s)
            names = {"main": ["critic"] + [f"debate_{x}" for x in P.PANEL], "robust": ["critic", "critic_attacked"]}[a.task]
            h, _, n2 = bb.forward(px, s2, cache=cache)
            for i, (r, row) in enumerate(zip(bt, rows)):
                lp, mass = bb.option_logp(h[i], list(r["options"]))
                for j in range(len(s2[i])):
                    row["agents"][names[j]] = dict(logp=[round(float(x), 5) for x in lp[j]], mass=round(float(mass[j]), 4), tokens=len(s2[i][j]))
        dt = t1 + time.time() - t
        for row in rows: row["batch_seconds_per_question"] = round(dt / len(bt), 4)
        append_jsonl(out, rows); ntok += n1 + n2; nq += len(bt); el = time.time() - t0
        if b % 10 == 0 or b == len(order) - 1: say(f"{time.strftime('%T')} batch {b+1}/{len(order)} q={nq} tok/s={ntok/el:.0f} elapsed={el/60:.1f}m eta={el/(b+1)*(len(order)-b-1)/60:.1f}m")
    say(json.dumps(dict(event="end", time=time.strftime("%F %T"), questions=nq, tokens=ntok, seconds=round(time.time() - t0, 1), peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))))
if __name__ == "__main__": main()
