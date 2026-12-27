import json, re, sys, time, pathlib, collections
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
from src.utils.io import ROOT, config, read_jsonl, append_jsonl, repair_jsonl
from src.agents import prompts as P
from src.models.backbone import Backbone
CFG = config()["generation"]; OUT = ROOT / "results/raw/generation.jsonl"; BS = 60

def sample(rows, n):
    """Seeded random subset (the PubMedQA test file is ordered by label, so its first rows are not representative)."""
    return [rows[i] for i in sorted(np.random.default_rng(config()["seed"] + 13).choice(len(rows), n, replace=False))]

class Gen:
    def __init__(self, model_dir):
        self.bb = Backbone(CFG["backbone"], model_dir); self.calls = collections.Counter(); self.tokens = collections.Counter()
    def _batch(self, texts, tail=""):
        ids = [self.bb.enc(self.bb.pre + t + self.bb.post + tail) for t in texts]; m = max(map(len, ids))
        return torch.tensor([[self.bb.pad] * (m - len(i)) + i for i in ids]), torch.tensor([[0] * (m - len(i)) + [1] * len(i) for i in ids])
    @torch.inference_mode()
    def text(self, prompts, n, sample=False, seed=0):
        torch.manual_seed(seed); x, a = self._batch(prompts)
        kw = dict(do_sample=True, temperature=CFG["temperature"], top_p=CFG["top_p"], top_k=0) if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        eos = [self.bb.enc("<|im_end|>")[0], self.bb.enc("<|endoftext|>")[0]]
        y = self.bb.model.generate(input_ids=x, attention_mask=a, max_new_tokens=n, pad_token_id=eos[1], eos_token_id=eos, **kw)[:, x.shape[1]:]
        out, cnt = [], []
        for r in y:
            r = r.tolist(); k = next((i for i, t in enumerate(r) if t in eos), len(r)); out.append(self.bb.tok.decode(r[:k]).strip()); cnt.append(k)
        return out, cnt
    @torch.inference_mode()
    def choose(self, prompts, labels, tail=""):
        """Forced choice between label strings by next-token log-probability."""
        res = []
        for t, lab, tl in zip(prompts, labels, tail if isinstance(tail, list) else [tail] * len(prompts)):
            ids = torch.tensor([self.bb.enc(self.bb.pre + t + self.bb.post + tl)])
            h = self.bb.model.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
            lp = torch.log_softmax(torch.nn.functional.linear(h.float(), self.bb.W), -1)
            s = [torch.logsumexp(lp[list({self.bb.enc(v)[0] for v in (l, " " + l)})], 0).item() for l in lab]; res.append(lab[int(np.argmax(s))])
        return res

def parse(t, letters):
    m = re.findall(r"[Aa]nswer(?:\s+is)?\s*[:\-]?\s*\**\(?([A-E])\b", t)
    return m[-1] if m and m[-1] in letters else None

def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else str(ROOT.parent / "models"); g = Gen(model_dir); done = {(r["method"], r["uid"]) for r in repair_jsonl(OUT)}
    items = [r for ds in ("medqa", "medmcqa", "pubmedqa") for r in sample(read_jsonl(ROOT / f"data/splits/{ds}_test.jsonl"), CFG["n_per_dataset"])]
    log = open(ROOT / "logs/generation.log", "a"); say = lambda s: (print(s, flush=True), log.write(s + "\n"), log.flush()); say("start " + time.strftime("%F %T"))
    COT = " Think step by step in at most 80 words, then finish with a line 'Answer: X' where X is the option letter."
    def emit(method, batch, preds, calls, toks, dt, extra=None):
        append_jsonl(OUT, [dict(method=method, uid=r["uid"], dataset=r["dataset"], answer=r["answer"], pred=p, calls=c, gen_tokens=int(t), seconds_per_question=round(dt / len(batch), 3), **(extra[i] if extra else {})) for i, (r, p, c, t) in enumerate(zip(batch, preds, calls, toks))])
        say(f"{time.strftime('%T')} {method} {batch[0]['dataset']} acc={np.mean([p == r['answer'] for p, r in zip(preds, batch)]):.2f} {dt:.0f}s")
    def batches(method):
        todo = [r for r in items if (method, r["uid"]) not in done]
        for ds in ("medqa", "medmcqa", "pubmedqa"):
            d = [r for r in todo if r["dataset"] == ds]
            bs = BS // 3 if ds == "pubmedqa" else BS // 2 if ds == "medqa" else BS      # long prompts: smaller batches (memory)
            for i in range(0, len(d), bs): yield d[i:i + bs]
    def cot(b, sample, seed):
        pr = [P.prefix(r) + "Choose the single best option." + COT for r in b]; tx, n = g.text(pr, CFG["max_new_tokens"], sample, seed); pred = [parse(t, list(r["options"])) for t, r in zip(tx, b)]
        bad = [i for i, p in enumerate(pred) if p is None]
        if bad:
            f = g.choose([pr[i] for i in bad], [list(b[i]["options"]) for i in bad], [tx[i] + "\nAnswer:" for i in bad])
            for i, p in zip(bad, f): pred[i] = p
        return pred, n, tx, len(bad)
    for b in batches("cot"):
        t = time.time(); p, n, tx, bad = cot(b, False, 0); emit("cot", b, p, [1] * len(b), n, time.time() - t, [dict(text=x) for x in tx])
    for b in batches("medagents_style"):
        t = time.time(); pre = [P.prefix(r) for r in b]; n = np.zeros(len(b))
        ex, k = g.text([x + "Name the three medical specialties best suited to answer this question. Reply with three names separated by commas only." for x in pre], 24); n += k
        teams = [([s.strip(" .\n") for s in re.split(r"[,\n;]", e) if s.strip()] + ["internal medicine", "pathology", "pharmacology"])[:3] for e in ex]; an = []
        for j in range(3):
            a, k = g.text([x + f"You are an expert in {tm[j]}. In at most 50 words, analyse the question and say which option you support." for x, tm in zip(pre, teams)], 80); an.append(a); n += k
        rep = [x + "Expert analyses:\n" + "\n".join(f"{tm[j]}: {an[j][i]}" for j in range(3)) + "\n" for i, (x, tm) in enumerate(zip(pre, teams))]
        sm, k = g.text([r + "Synthesise the analyses into one report of at most 60 words." for r in rep], 100); n += k; calls = np.full(len(b), 5)
        votes = np.array([[v == "yes" for v in g.choose([x + f"Report: {s}\nYou are an expert in {tm[j]}. Do you agree with this report? Reply yes or no." for x, s, tm in zip(pre, sm, teams)], [["yes", "no"]] * len(b))] for j in range(3)]); calls += 3
        dis = np.where(~votes.all(0))[0]
        if len(dis):                                     # one revision round instead of iterating to consensus
            nr, k = g.text([rep[i] + f"Draft report: {sm[i]}\nSome experts disagree. Revise the report in at most 60 words." for i in dis], 100)
            for i, s, kk in zip(dis, nr, k): sm[i] = s; n[i] += kk; calls[i] += 1
        p = g.choose([x + f"Report: {s}\nBased on the report, choose the single best option. Reply with one letter only." for x, s in zip(pre, sm)], [list(r["options"]) for r in b]); calls += 1
        emit("medagents_style", b, p, calls.tolist(), n, time.time() - t, [dict(experts=tm, revised=bool(i in set(dis.tolist()))) for i, tm in enumerate(teams)])
    for b in batches("mdagents_style"):
        t = time.time(); pre = [P.prefix(r) for r in b]; n = np.zeros(len(b)); calls = np.ones(len(b), int)
        cx = g.choose([x + "Classify the complexity of this question. low: one clinician can answer; moderate: several experts should discuss; high: a multidisciplinary team is needed. Reply with one word: low, moderate or high." for x in pre], [["low", "moderate", "high"]] * len(b)); notes = [""] * len(b)
        for role in ("generalist physician", "relevant specialist", "clinical pharmacologist"):
            ix = [i for i in range(len(b)) if cx[i] != "low"]
            if not ix: break
            a, k = g.text([pre[i] + notes[i] + f"You are the {role} in a discussion. In at most 50 words, state your view and the option you support." for i in ix], 80)
            for i, s, kk in zip(ix, a, k): notes[i] += f"{role}: {s}\n"; n[i] += kk; calls[i] += 1
        ix = [i for i in range(len(b)) if cx[i] == "high"]
        if ix:
            a, k = g.text([pre[i] + notes[i] + "Write the team's joint report in at most 60 words." for i in ix], 100)
            for i, s, kk in zip(ix, a, k): notes[i] += f"Team report: {s}\n"; n[i] += kk; calls[i] += 1
        p = g.choose([x + nt + "Make the final decision: choose the single best option. Reply with one letter only." for x, nt in zip(pre, notes)], [list(r["options"]) for r in b]); calls += 1
        emit("mdagents_style", b, p, calls.tolist(), n, time.time() - t, [dict(complexity=c) for c in cx])
    for b in batches("self_consistency"):
        t = time.time(); S, n = [], np.zeros(len(b))
        for s in range(CFG["sc_samples"]): p, k, _, _ = cot(b, True, 100 + s); S.append(p); n += k
        V = [[S[s][i] for s in range(len(S))] for i in range(len(b))]
        emit("self_consistency", b, [collections.Counter(v).most_common(1)[0][0] for v in V], [CFG["sc_samples"]] * len(b), n, time.time() - t, [dict(samples=v) for v in V])
    say("end " + time.strftime("%F %T"))
if __name__ == "__main__": main()
