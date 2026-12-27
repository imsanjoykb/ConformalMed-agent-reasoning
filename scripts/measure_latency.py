"""Single-question (batch size 1) latency of every cascade building block on the current machine."""
import json, sys, time, pathlib, resource
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from src.utils.io import ROOT, read_jsonl
from src.agents import prompts as P
from src.models.backbone import Backbone
def main(name, n=20):
    bb = Backbone(name, str(ROOT.parent / "models"), verify=False); out = []
    for ds in ("medqa", "medmcqa", "pubmedqa"):
        for r in read_jsonl(ROOT / f"data/splits/{ds}_test.jsonl")[:n]:
            px = [bb.prefix_ids(P.prefix(r))]; L = list(r["options"])
            for k, roles in ((1, ["single"]), (4, ["single"] + P.PANEL)):
                t = time.perf_counter(); h, c, _ = bb.forward(px, [[bb.suffix_ids(P.role_suffix(x)) for x in roles]], keep_cache=name != "gemma"); bb.option_logp(h[0], L); out.append(dict(model=name, dataset=ds, uid=r["uid"], agents=k, seconds=time.perf_counter() - t))
            if name == "llama":
                t = time.perf_counter(); h, _, _ = bb.forward(px, [[bb.suffix_ids(P.critic_suffix({x: np.full(len(L), 1 / len(L)) for x in P.PANEL}, L))]], cache=c); bb.option_logp(h[0], L); out.append(dict(model=name, dataset=ds, uid=r["uid"], agents="critic", seconds=time.perf_counter() - t))
    f = ROOT / "results/raw/latency.json"; old = [x for x in (json.loads(f.read_text()) if f.exists() else []) if x["model"] != name]
    f.write_text(json.dumps(old + out)); print(name, {str(k): round(float(np.median([x["seconds"] for x in out if x["agents"] == k])), 2) for k in (1, 4, "critic") if any(x["agents"] == k for x in out)}, "peak RSS GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
if __name__ == "__main__": main(sys.argv[1])
