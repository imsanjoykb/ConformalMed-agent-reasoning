"""Second diagram: one real test question traced through the agents, the pool and the decision layer.  All numbers come from the cache.
Selection rule (fixed in advance): the first MedMCQA test question with at most 16 words in the stem, options of at most 26 characters,
all five stages reached, at least two different agent votes, a wrong Llama single-agent answer, and a SET decision that covers the reference."""
import sys, textwrap, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from xml.sax.saxutils import escape
from draw_architecture import C, INK, SUB
from src.evaluation import experiments as E, study as T
from src.conformal import scores as S
from src.risk_control import selective as R
from src.utils.io import ROOT, read_jsonl
def main():
    fz = E.frozen(); b = E.Bundle("medmcqa", fz); pol = b.policy(); A_, B_ = E.halves(b.cal, 0); a, r = fz["primary"]["alpha"], fz["primary"]["risk"]; tau, br, q, _, _ = E.run_policy(pol, b.y, b.K, A_, B_, r, fz["delta"], a)
    items = {x["uid"]: x for x in read_jsonl(ROOT / "data/splits/medmcqa_test.jsonl")}; o = b.o[E.OURS]; ag = T.panel(T.BB) + [T.CRIT]; P = b.maps(b.d, ag); Sg = b.p["Single (llama)"]
    ok = [i for i in b.test if br[i] == R.SET and o["stage"][i] == 4 and pol["S"][i, b.y[i]] <= q and Sg[i].argmax() != b.y[i] and len(set(P[i].argmax(1))) > 1 and len(items[b.d["uid"][i]]["question"].split()) <= 16 and max(len(v) for v in items[b.d["uid"][i]]["options"].values()) <= 26]
    i = ok[0]; it = items[b.d["uid"][i]]; L = list(it["options"]); C_ = [L[k] for k in range(b.K) if pol["S"][i, k] <= q]; print("example", b.d["uid"][i], "candidates", len(ok), it["question"], it["options"], "ref", it["answer"], "set", C_)
    c = C(1432, 560); c.text(16, 34, "Question", 22, 600); c.rect(16, 52, 372, 484, "#F9FAFB"); y = 88
    for ln in textwrap.wrap(it["question"].strip(), 32): c.text(34, y, escape(ln), 20); y += 28
    y += 22
    for k in L:
        ref = k == it["answer"]; c.rect(34, y - 26, 336, 40, "#E7F4EF" if ref else "#FFFFFF", "#007F5F" if ref else "#D1D5DB", 10); c.text(48, y + 1, f"{k}", 20, 600); c.text(76, y + 1, escape(it["options"][k].strip()), 20); y += 52
    c.text(34, 516, "Green: reference answer", 20, 400, SUB)
    c.text(428, 34, "Calibrated agent probabilities", 22, 600); c.rect(428, 52, 536, 484, "#F5F8FC", "#B8CDE6"); X = [686 + 68 * k for k in range(b.K)]
    [c.text(x + 30, 86, k, 20, 600, INK, "middle") for x, k in zip(X, L)]
    def cell(x, yy, v, h=28):
        t = 1 - .82 * v; rgb = tuple(int(255 * t + z * (1 - t)) for z in (11, 92, 173)); c.e.append(f'<rect x="{x}" y="{yy}" width="60" height="{h}" rx="7" fill="rgb{rgb}"/>'); c.text(x + 30, yy + h / 2 + 7, f"{v:.2f}".lstrip("0"), 20, 400, "#FFFFFF" if v > .52 else INK, "middle")
    y = 100; nm = dict(gemma="Gemma-3", qwen="Qwen3", llama="Llama-3.2")
    for m in fz["order"]:
        c.text(446, y + 21, nm[m], 20, 600)
        for ro in ("single", "evidence", "diagnostic", "reasoning"): j = ag.index(f"{ro}:{m}"); c.text(562, y + 21, {"single": "Generalist"}.get(ro, ro.capitalize()), 20, 400, SUB); [cell(X[k], y, P[i, j, k]) for k in range(b.K)]; y += 31
        y += 7
    c.text(446, y + 21, "Critic", 20, 600); [cell(X[k], y, P[i, -1, k]) for k in range(b.K)]
    c.path("M388,294 L424,294"); c.path("M964,294 L1000,294")
    c.text(1004, 34, "Pooled decision", 22, 600); c.rect(1004, 52, 412, 484, "#FFFFFF"); c.text(1022, 88, "Adjusted posterior p(y | x)", 20, 600); p = o["p"][i]
    for k in range(b.K): yy = 104 + 40 * k; inn = L[k] in C_; c.text(1022, yy + 21, L[k], 20, 600); c.e.append(f'<rect x="1050" y="{yy + 3}" width="{max(260 * p[k], 3):.1f}" height="28" rx="6" fill="{"#0B5CAD" if inn else "#B6BDC8"}"/>'); c.text(1060 + 260 * p[k], yy + 24, f"{p[k]:.2f}", 20)
    c.rect(1022, 280, 376, 92, "#F9FAFB", "#D1D5DB", 12); c.text(1038, 314, f"Top posterior {p.max():.2f} &lt; τ = {tau:.2f}" if tau is not None else "No certified threshold", 20); c.text(1038, 348, "not certified as an answer", 20, 400, SUB); c.path("M1210,372 L1210,398")
    c.rect(1022, 402, 376, 116, "#E8F0F9", "#0B5CAD", 14, 2.2); c.text(1040, 440, "Prediction set {" + ", ".join(C_) + "}", 22, 600, "#0B5CAD"); c.text(1040, 472, f"coverage ≥ {100 * (1 - a):.0f}% within this", 20, 400, SUB); c.text(1040, 499, "branch", 20, 400, SUB)
    c.out("worked_example")
if __name__ == "__main__": main()
