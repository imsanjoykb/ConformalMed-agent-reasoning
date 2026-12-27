"""Transformers backbone that scores option letters for several role prompts in ONE forward pass.

Sequence layout per question:  [question prefix][role suffix 1]...[role suffix R]
A block attention mask lets each suffix see the prefix and itself only, and position ids restart after the
prefix, so the result equals R separate forward passes while the prefix is computed once.
"""
import os, warnings
os.environ.setdefault("TQDM_DISABLE", "1")
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.utils.io import config, sha256
warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error(); transformers.utils.logging.disable_progress_bar()
SENT = "@@CONTENT@@"

class Backbone:
    def __init__(self, name, model_dir, verify=True, threads=2):
        cfg = config()["models"][name]; torch.set_num_threads(threads)
        if verify:
            h = sha256(f"{model_dir}/{cfg['file']}")
            if h != cfg["sha256"]: raise RuntimeError(f"checksum mismatch for {name}: {h}")
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(model_dir, gguf_file=cfg["file"])
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, gguf_file=cfg["file"], dtype=torch.bfloat16).eval()
        # Fixed date keeps the Llama template deterministic; Qwen3 runs in its non-thinking mode.
        t = self.tok.apply_chat_template([{"role": "user", "content": SENT}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False, date_string="01 Dec 2026")
        self.pre, self.post = t.split(SENT)
        self.window = getattr(self.model.config, "sliding_window", None) if name == "gemma" else None
        self.pad = 0; self.W = self.model.lm_head.weight.detach().float()
        self.letters = {}
        for L in "ABCDE":
            ids = {self.enc(v)[0] for v in (L, " " + L) if len(self.enc(v)) == 1}
            assert ids, f"option label {L} is not a single token for {name}"
            self.letters[L] = sorted(ids)

    def enc(self, s): return self.tok.encode(s, add_special_tokens=False)
    def prefix_ids(self, text): return self.enc(self.pre + text)
    def suffix_ids(self, text): return self.enc(text + self.post)

    def _mask(self, m, q_pos, k_pos):
        if self.window is None: return m
        s = m & ((q_pos[:, None, :, None] - k_pos[:, None, None, :]) < self.window)
        return {"full_attention": m, "sliding_attention": s}

    @torch.inference_mode()
    def forward(self, prefixes, suffixes, cache=None, keep_cache=False):
        """prefixes: B token lists.  suffixes: B x R token lists.  Returns last hidden states (B, R, d)."""
        B, R = len(prefixes), len(suffixes[0])
        P = max(map(len, prefixes)); W = [max(len(s[r]) for s in suffixes) for r in range(R)]; S = sum(W); L = P + S
        ids = torch.full((B, L), self.pad); pos = torch.zeros((B, L), dtype=torch.long)
        m = torch.zeros((B, L, L), dtype=torch.bool); last = torch.zeros((B, R), dtype=torch.long)
        tri = torch.tril(torch.ones(L, L, dtype=torch.bool))
        for i, p in enumerate(prefixes):
            n = len(p); ids[i, :n] = torch.tensor(p); pos[i, :n] = torch.arange(n); m[i, :n, :n] = tri[:n, :n]
            o = P
            for r in range(R):
                s = suffixes[i][r]; k = len(s)
                ids[i, o:o + k] = torch.tensor(s); pos[i, o:o + k] = torch.arange(n, n + k)
                m[i, o:o + k, :n] = True; m[i, o:o + k, o:o + k] = tri[:k, :k]; last[i, r] = o + k - 1; o += W[r]
        m |= torch.eye(L, dtype=torch.bool)      # padding positions attend to themselves only (never read)
        m = m[:, None]
        if cache is None:
            out = self.model.model(input_ids=ids, attention_mask=self._mask(m, pos, pos), position_ids=pos, use_cache=keep_cache)
            h, off = out.last_hidden_state, 0
        else:
            extra = cache.get_seq_length() - P
            if extra > 0: cache.crop(-extra)          # keep the question prefix only
            out = self.model.model(input_ids=ids[:, P:], attention_mask=self._mask(m[:, :, P:], pos[:, P:], pos), position_ids=pos[:, P:], past_key_values=cache, use_cache=True)
            h, off = out.last_hidden_state, P
        h = h[torch.arange(B)[:, None], last - off]
        n_tok = (0 if cache is not None else sum(map(len, prefixes))) + sum(len(s) for x in suffixes for s in x)
        return h, (out.past_key_values if keep_cache else None), n_tok

    @torch.inference_mode()
    def option_logp(self, h, options):
        """h (R, d) -> (R x K log-probabilities summed over label variants, letter mass per row)."""
        # float32 projection: bfloat16 logits near 20 have a resolution of 0.125 nats, too coarse for calibration
        lp = torch.log_softmax(torch.nn.functional.linear(h.float(), self.W), -1)
        v = torch.stack([torch.logsumexp(lp[:, self.letters[o]], -1) for o in options], -1)
        return v, v.exp().sum(-1)
