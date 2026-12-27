"""Create SYNTHETIC perturbations of n test items: the first n of MedQA, and a seeded random n of PubMedQA, whose file is ordered by label.  Inference: run_inference.py --task robust."""
import json, re, sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.utils.io import ROOT, config, read_jsonl
sent = lambda t: [s for s in re.split(r"(?<=[.?!])\s+", t.strip()) if s]
def main():
    cfg = config(); n = cfg["robustness_n"]; rng = np.random.default_rng(cfg["seed"] + 7); out = []
    mq = read_jsonl(ROOT / "data/splits/medqa_test.jsonl"); pq = read_jsonl(ROOT / "data/splits/pubmedqa_test.jsonl")
    pick = set(np.random.default_rng(cfg["seed"] + 11).choice(len(pq), n, replace=False).tolist()); pq = [r for i, r in enumerate(pq) if i in pick] + [r for i, r in enumerate(pq) if i not in pick]
    donors_m = [s for r in mq[n:] for s in sent(r["question"])[1:-1] if 6 <= len(s.split()) <= 40]
    donors_p = [sent(r["context"]) for r in pq[n:]]
    for r in mq[:n]:
        s = sent(r["question"]); body, q = s[:-1], s[-1]
        if len(body) >= 2:                                   # missing clinical information: drop 30 % of non-question sentences (at least one)
            k = max(1, round(0.3 * len(body))); drop = set(rng.choice(len(body), k, replace=False))
            out.append(dict(r, uid=r["uid"] + "|missing", base=r["uid"], perturbation="missing", question=" ".join([b for i, b in enumerate(body) if i not in drop] + [q])))
        extra = [donors_m[i] for i in rng.choice(len(donors_m), 2, replace=False)]; at = int(rng.integers(0, len(body) + 1))
        out.append(dict(r, uid=r["uid"] + "|irrelevant", base=r["uid"], perturbation="irrelevant", question=" ".join(body[:at] + extra + body[at:] + [q])))
    for r in pq[:n]:                                         # evidence corruption: replace half of the abstract sentences by sentences of unrelated abstracts
        s = sent(r["context"]); d = donors_p[int(rng.integers(len(donors_p)))]
        for i in rng.choice(len(s), max(1, len(s) // 2), replace=False): s[i] = d[int(rng.integers(len(d)))]
        out.append(dict(r, uid=r["uid"] + "|evidence", base=r["uid"], perturbation="evidence", context=" ".join(s)))
    (ROOT / "data/splits/robustness.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    print({p: sum(x["perturbation"] == p for x in out) for p in ("missing", "irrelevant", "evidence")})
if __name__ == "__main__": main()
