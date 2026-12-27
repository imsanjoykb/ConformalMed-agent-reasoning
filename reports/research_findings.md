# Research findings

**Is consensus a sign of correctness?** Not reliably. Answers shared by all 12 agents were wrong in 37.1, 26.0, and 19.9 % of the cases (MedQA, MedMCQA, PubMedQA). Equally many questions chosen by the single agent's own confidence had error rates of 6.5, 10.6, and 13.9 %.

**Does the panel help?** No measurable gain over the best single agent. When that agent is wrong, Qwen is right in 25.0, 25.6, and 18.9 % and Gemma in 25.0, 29.1, and 27.3 % of the cases (MedQA, MedMCQA, PubMedQA); a uniform guess gives 25, 25, and 33 %.

**Did ConformalMed outperform the closest baselines?** Against 12-agent conformal ensembles, yes: mean set size at 90 % target 2.49 / 2.52 / 1.73 versus 2.63 / 2.72 / 2.03 (MedQA / MedMCQA / PubMedQA). Against the best single agent, **no**: the sizes are equal (2.49 / 2.52 / 1.73).

**Were coverage guarantees supported?** Yes under random re-splits for all methods. No on the official MedQA partition (86.6 % at a 90 % target), where exchangeability is rejected.

**Were selective-risk claims justified?** Yes when the assumptions hold: at most 7.3 % of draws violated the target (10 % allowed). On the official MedQA partition the certified answers missed their targets.

**Which theoretical claims are established?** Theorems 1-3 and Propositions 1-2 are proved in the paper; a human must still verify the proofs. No guarantee is claimed under distribution shift.

**Unexpected findings.** (1) Weighted disagreement is lower, not higher, on wrong answers. (2) Role prompts on one backbone share almost all errors. (3) A one-round debate prompt made the 3B model reverse most PubMedQA answers. (4) Sets almost never contain the PubMedQA label *maybe*.

**What remains?** See limitations.md and submission_checklist.md.
