# Limitations and unresolved issues

1. **No accuracy gain from the panel.** ConformalMed is not measurably better than the single Llama generalist in accuracy or set size. The gains are against 12-agent ensembles and in the certificates.
2. **Unsupported components.** The disagreement score, error-correlation term, uncertainty tempering, evidence agent, and critic change mean set size by at most 0.01 when removed.
3. **MedQA official partition is not exchangeable** with training-set calibration questions for these models. Coverage and certified risk miss their targets there. The cause is not established (exposure to public training data is one candidate; chance contributed to the high development accuracy).
4. **Label-conditional coverage is poor** for PubMedQA *maybe* questions.
5. **Vulnerable to corrupted trusted agents.** Learned weights concentrate on few agents.
6. **Small models only** (1-3 billion parameters, 4-bit checkpoints). MedGemma-4B and Phi-4-mini were not obtainable from the hosts open to the computing environment; Gemma-3-1B replaced MedGemma.
7. **Generative baselines are small-scale** (60 questions per dataset, Qwen3-1.7B, reduced MedAgents and MDAgents protocols). They are not reproductions.
8. **Per-specialty accuracy is not reported**: the MedMCQA release used here carries no subject labels.
9. **Not run:** optional datasets (MedXpertQA, MMLU, MedAgentBench), optional models, weighted conformal prediction (likelihood ratios unknown), demographic bias analysis.
10. **Numerics.** bfloat16 inference depends slightly on batch composition (label-free).
11. **Exploratory analyses** (disagreement variants, debate flips, threshold sweep, split accuracy gap, permutation test) were added after unblinding and are marked as such.
12. **Proofs, text, and code were produced with AI assistance** and need human verification.
13. **The emphasis was set after the results were known.** The planned primary endpoint compares set size with 12-agent ensembles. The comparison with the single agent was planned as secondary, and the fixed/broken analysis is exploratory. The article says so.
14. **The negative result applies to this panel**: one dominant family and two weak ones. It says nothing about strong, equally capable models.
15. **The consensus analysis is exploratory.** It was added on 2026-12-26, after the results were known, and concerns independent answers of 12 role prompts on three small models, not agreement reached by discussion.
