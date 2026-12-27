import ast, json, re, sys, pathlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.utils.io import ROOT, config, sha256

RAW = ROOT / "data/raw"
SOURCES = {
 "mirage_benchmark.json": "https://raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/main/benchmark.json",
 "medqa_train.jsonl": "https://github.com/gersteinlab/medagents-benchmark (commit 43428a78) data/medqa/train.jsonl",
 "pubmedqa_ori_pqal.json": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json",
 "pubmedqa_test_ground_truth.json": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/test_ground_truth.json"}
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

def load_pools():
    mir = json.loads((RAW / "mirage_benchmark.json").read_text())
    conv = lambda uid, v, **k: dict(uid=uid, question=v["question"], options=v["options"], answer=v["answer"], **k)
    medqa_test = [conv(f"medqa-test-{i}", v) for i, v in mir["medqa"].items()]
    medqa_tr = []
    for l in (RAW / "medqa_train.jsonl").read_text().splitlines():
        r = json.loads(l)
        medqa_tr.append(dict(uid=f"medqa-train-{r['realidx']}", question=r["question"], options=r["options"],
                             answer=r["answer_idx"], category=r["meta_info"]))
    mc = [conv(f"medmcqa-val-{i}", v) for i, v in mir["medmcqa"].items()]
    pq, gt = json.loads((RAW / "pubmedqa_ori_pqal.json").read_text()), json.loads((RAW / "pubmedqa_test_ground_truth.json").read_text())
    lab = {"yes": "A", "no": "B", "maybe": "C"}
    def pconv(i):
        v = pq[i]; c = v["CONTEXTS"]; c = ast.literal_eval(c) if isinstance(c, str) else c
        return dict(uid=f"pubmedqa-{i}", question=v["QUESTION"], context=" ".join(c),
                    options={"A": "yes", "B": "no", "C": "maybe"}, answer=lab[v["final_decision"]])
    p_test = [pconv(i) for i in gt]; p_rest = [pconv(i) for i in pq if i not in gt]
    return {"medqa": (medqa_tr, medqa_test), "medmcqa": (mc, None), "pubmedqa": (p_rest, p_test)}

def main():
    cfg = config(); rng = np.random.default_rng(cfg["seed"]); manifest = {"seed": cfg["seed"], "sources": {}, "datasets": {}}
    for f, u in SOURCES.items():
        manifest["sources"][f] = {"url": u, "sha256": sha256(RAW / f), "bytes": (RAW / f).stat().st_size}
    for ds, (pool, test) in load_pools().items():
        n = cfg["splits"][ds]; log = {"pool": len(pool), "official_test": len(test) if test else None}
        text = lambda r: r["question"] + " " + r.get("context", "") + " " + " ".join(r["options"].values())
        # 1. exact duplicates inside the pool (question + options); 2. malformed items
        seen, clean = set(), []
        for r in pool:
            k = norm(text(r))
            if k in seen: continue
            seen.add(k)
            if r["answer"] in r["options"] and len(norm(r["question"])) >= 10 and all(str(o).strip() for o in r["options"].values()): clean.append(r)
        log["after_exact_dedup_and_validity"] = len(clean)
        order = rng.permutation(len(clean)); need = sum(n.values()) if test is None else n["dev"] + n["cal"]
        cand = [clean[i] for i in order[: int(need * 1.6)]]
        # 3. near duplicates: greedy TF-IDF cosine filter against test items and already accepted items
        ref = test or []; V = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit([norm(text(r)) for r in ref + cand])
        C = V.transform([norm(text(r)) for r in cand]); R = V.transform([norm(text(r)) for r in ref]) if ref else None
        hit = np.asarray((C @ R.T).max(axis=1).todense()).ravel() if ref else np.zeros(len(cand)); G = (C @ C.T).toarray()
        keep, drop_t, drop_p = [], 0, 0
        for i in range(len(cand)):
            if hit[i] >= cfg["near_duplicate_cosine"]: drop_t += 1; continue
            if keep and G[i, keep].max() >= cfg["near_duplicate_cosine"]: drop_p += 1; continue
            keep.append(i)
            if len(keep) == need: break
        log.update(near_dup_with_test_removed=drop_t, near_dup_in_pool_removed=drop_p, max_cosine_kept_vs_test=float(hit[keep].max()) if ref else None)
        rows = [cand[i] for i in keep]; assert len(rows) == need, (ds, len(rows), need)
        parts = {"dev": rows[: n["dev"]], "cal": rows[n["dev"]: n["dev"] + n["cal"]]}
        parts["test"] = test if test is not None else rows[n["dev"] + n["cal"]:]
        assert len(parts["test"]) == n["test"]
        ids = [r["uid"] for p in parts.values() for r in p]; assert len(ids) == len(set(ids))
        for p, rs in parts.items():
            path = ROOT / f"data/splits/{ds}_{p}.jsonl"
            path.write_text("".join(json.dumps(dict(r, dataset=ds, split=p)) + "\n" for r in rs))
            labs = [r["answer"] for r in rs]
            log[p] = {"n": len(rs), "sha256": sha256(path), "labels": {k: labs.count(k) for k in sorted(set(labs))},
                      "mean_words": float(np.mean([len(text(r).split()) for r in rs])), "ids": [r["uid"] for r in rs]}
        manifest["datasets"][ds] = log
        print(ds, {k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "ids"}) for k, v in log.items()})
    (ROOT / "data/manifests/manifest.json").write_text(json.dumps(manifest, indent=1))
if __name__ == "__main__": main()
