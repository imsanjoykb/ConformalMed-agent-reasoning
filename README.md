# ConformalMed

Code, cached model outputs, results, and manuscript for *Consensus Is Not Correctness: Conformal Risk Control for Multi-Agent Medical Reasoning*. The framework is called ConformalMed.

## Reproduce

| Goal | Command | Time on 2 CPU cores |
|---|---|---|
| Install | `pip install -r requirements.txt` | minutes |
| Tests | `python -m pytest -q` | seconds |
| All results from the cached outputs | `python scripts/run_all_evaluation.py` | about 1 minute |
| All tables | `python scripts/generate_tables.py` | seconds |
| Figures | `python scripts/draw_architecture.py && python scripts/draw_worked_example.py && python scripts/generate_figures.py` | about 1 minute |
| Paper (every number in the text comes from the CSV files) | `python scripts/build_manuscript.py` | about 1 minute, needs LaTeX |

Full rerun, including inference (about 8-10 hours on 2 CPU cores with AMX, 16 GB RAM):

```
python scripts/download_models.py ../models          # checksums are verified
python scripts/prepare_data.py                       # needs the raw files listed in data/manifests/manifest.json
for m in gemma qwen llama; do python scripts/run_inference.py --model $m --task main; done    # llama last: it hosts the critic
python scripts/develop.py                            # development data only -> configs/frozen.json
python scripts/run_robustness.py
for m in gemma qwen llama; do python scripts/run_inference.py --model $m --task robust; done
python scripts/run_generation.py
for m in gemma qwen llama; do python scripts/measure_latency.py $m; done
```

Inference is resumable: finished questions are skipped. On hardware without AMX bfloat16, outputs can differ slightly in the last digits.

## Map

- `configs/experiment.json` data sizes, model files, checksums; `configs/frozen.json` the configuration frozen before unblinding
- `data/splits`, `data/manifests` exact questions, identifiers, seeds, checksums
- `src/agents` prompts; `src/models` one-pass multi-role scoring; `src/aggregation` calibration and pooling; `src/conformal` scores and quantiles; `src/risk_control` answer certificate and routing; `src/evaluation` all experiments
- `results/raw` cached agent outputs (one JSON line per question); `results/raw/superseded` runs replaced for a documented reason; `results/processed` CSV results; `results/tables`, `results/figures`
- `literature` verified references and comparison table; `proofs` checklist for verifying the proofs; `reports` execution report, findings, limitations, submission checklist

`git_history.bundle` holds the commit history, including the configuration freeze made before calibration and test labels were evaluated: `git clone git_history.bundle history`. The tag `v1-original-framing` holds the first version of the article. The raw public downloads are kept only in that history.

## Licences

Code: MIT. MedQA, MedMCQA, and PubMedQA keep the terms of their authors. Model weights are not included; Llama 3.2 Community License, Apache-2.0 (Qwen3), and Gemma Terms of Use apply. Built with Llama.
