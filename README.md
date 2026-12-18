<div align="center">

# PROBE

**Learned Proxy-Based Execution for Highly Selective Multimodal Semantic Queries**

[![VLDB submission](https://img.shields.io/badge/VLDB-submission-1f4e8c)](https://arxiv.org/abs/2611.01454)
[![arXiv](https://img.shields.io/badge/arXiv-2611.01454-b31b1b)](https://arxiv.org/abs/2611.01454)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](#quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

*Haikai Zhao · Haisheng Fu · Zhengjie Miao · Zhenman Fang*

[Quick start](#quick-start) · [Experiments](#experiments) · [Full reproduction](#full-reproduction) · [Configuration](#configuration) · [Citation](#citation)

</div>

Semantic queries call an LLM on every candidate row, which is too slow and too expensive at scale. Proxy-based execution labels a small sample with the LLM and trains a cheap proxy for the rest, but it breaks down when matches are rare: in MMQA Q7, only **5 of 230,400** candidate pairs match, and a uniform 10% sample misses all five about 59% of the time.

PROBE makes proxy execution work for these highly selective queries. On 14 queries from SemBench and LRO-Bench (positive rates from 2.17×10⁻⁵ to 0.139), PROBE with a 10% sampling budget reaches a **geometric-mean F1 of 0.762** (exhaustive LLM: 0.797), sends **12.8%** of rows to the LLM, and runs **4.87× faster** on geometric mean (up to **9.3×**).

<p align="center"><img src="docs/images/fig1_overview.png" alt="PROBE overview: selectivity-adaptive sampling and proxy training, graph-based proxy refinement, calibration and cost-aware routing" width="100%"></p>

## What is new

| | Idea | What it does | Code |
|---|---|---|---|
| 1 | **Selectivity-Adaptive Sampling (SAS)** | A pilot sample tests whether the query is highly selective. If it is, SAS searches for several separate clusters of matches along the score ranking and keeps 25% of each batch for uniform exploration. | [`probe/sampling/`](probe/sampling) (Alg. 1–2) |
| 2 | **Graph-based proxy refinement** | A k-NN graph spreads the proxy's known errors to neighbours (bias diffusion) and smooths scores between them (homogeneity propagation). No extra LLM calls. | [`probe/refinement/`](probe/refinement) (Alg. 3) |
| 3 | **Learned calibrated cascade routing** | A separate calibration sample with known inclusion probabilities corrects the bias of targeted sampling; routing chooses which rows the LLM re-checks by trading estimated F1 against LLM cost. | [`probe/routing/`](probe/routing) (Alg. 4) |

With the same 5% labelling budget on MMQA Q2a, SAS finds all five matches while the other sampling policies find one or two:

<p align="center"><img src="docs/images/fig2_sampling.png" alt="Sampling outcomes on MMQA Q2a: uniform 1/5, active 1/5, stratified 2/5, top-K 2/5, PROBE 5/5 positives" width="70%"></p>

## Quick start

No GPU, model download or API key is needed. Smoke mode runs every algorithm, all seven systems and all six experiments on small synthetic workloads with a simulated LLM, in about 25 seconds.

```bash
git clone https://github.com/DamonZhao-sfu/PROBE.git && cd PROBE
bash scripts/setup_env.sh            # creates .venv and installs requirements
.venv/bin/pip install tqdm pydantic  # used by the vendored BARGAIN baseline
bash scripts/smoke_test.sh           # syntax, imports, dry runs, Experiments 1–6, output checks
python -m pytest tests -v            # 24 unit and Spark integration tests, about 15 s
```

<p align="center"><img src="docs/images/term_smoke_test.png" alt="Smoke test output: all six experiments run and all checks pass in 23.2 seconds" width="90%"></p>

<details>
<summary>Test output</summary>

<img src="docs/images/term_pytest.png" alt="pytest: 24 tests passed in 14.14 seconds" width="80%">
</details>

## Experiments

| # | Experiment | Paper | Script | Headline result in the paper |
|---|---|---|---|---|
| 1 | [End-to-end comparison](#experiment-1--end-to-end-comparison) | §6.2 · Fig. 7–8 | `exp1_main.sh` | F1 0.762 vs 0.797 exhaustive, 4.87× faster |
| 2 | [Quality–cost tradeoff](#experiment-2--qualitycost-tradeoff) | §6.3 · Fig. 9, Table 3 | `exp2_tradeoff.sh` | Quality-first: F1 0.790 at 17.9% LLM share, 3.6× faster |
| 3 | [Ablations](#experiment-3--ablations) | §6.4–6.6 · Fig. 10–11 | `exp3_ablations.sh` | Refinement 1.3–1.5× F1; Platt calibration F1 0.691 → 0.762 |
| 4 | [Model sensitivity](#experiment-4--model-sensitivity) | §6.7 · Fig. 12–13 | `exp4_sensitivity.sh` | F1 varies ≤ 0.04 across encoders; 3.2–4.9× across 4 expert LLMs |
| 5 | [Time breakdown](#experiment-5--time-breakdown) | §6.8 · Fig. 14 | `exp5_timing.sh` | LLM calls 72.1% of time, embedding 16.7% |
| 6 | [Less selective queries](#experiment-6--less-selective-queries) | §6.9 · Table 4 | `exp6_low_selectivity.sh` | Raising B/N from 10% to 25% lifts F1 on all three queries |

### How to run an experiment

Every script in `scripts/` runs in one of three modes:

| Flag | What runs | Needs | Time |
|---|---|---|---|
| *(none)* | **Full run**: the real SemBench / LRO-Bench queries with live vLLM serving and real encoders | GPUs, vLLM, models, data ([Full reproduction](#full-reproduction)) | hours |
| `--smoke` | Same code path on small deterministic synthetic workloads; the LLM is simulated from stored labels | CPU only | seconds |
| `--dry-run` | Prints the exact command and exits | nothing | instant |

Smoke mode checks that the pipeline, every baseline and the output format work. Its numbers come from synthetic data, so they are not the paper's results, and its latencies are not meaningful because the simulated LLM answers instantly.

Each script writes one JSON summary under `$PROBE_RESULTS_DIR/<experiment>/` (default `./results`). `bash scripts/run_all.sh` runs all six in order (add `--smoke` for the CPU version).

The shell scripts accept only `--smoke` and `--dry-run`. To choose queries or seeds, call the Python runner directly:

```bash
# Experiment 1 on two queries with two seeds
python -m probe.experiments.run_main --mode full --queries mmqa_q2a lro_305 --seeds 0 1 --out results/exp1_main

# Experiments 3–6 take a single --seed
python -m probe.experiments.run_ablations --mode full --queries cars_q3 --seed 0 --out results/exp3_ablations
```

Query ids are the lower-case names in [`configs/workloads.json`](configs/workloads.json). To print any summary as a table, use [`tools/summarize.py`](tools/summarize.py):

```bash
python tools/summarize.py results exp1_main     # results dir, experiment name
```

---

### Experiment 1 — End-to-end comparison

> **Paper:** §6.2 · Figures 7 and 8 &nbsp;|&nbsp; **Script:** `bash scripts/exp1_main.sh` &nbsp;|&nbsp; **Output:** `results/exp1_main/main_summary.json`

Runs PROBE and six other systems on the 14 queries of [Table 2](#workloads) at their default settings, and tests whether PROBE's F1 differs significantly from each baseline with a paired stratified bootstrap.

| Setting | Full | Smoke |
|---|---|---|
| Systems | no-proxy, LOTUS, BARGAIN, ScaleDoc, CSV, UQE, PROBE | same |
| Queries | 14 (Table 2) | 4 synthetic |
| Seeds | 0–4 | 0–2 |
| Budget-based systems | B/N = 10% (PROBE α = 0.5) | same |
| Target-based systems | target 0.9, δ = 0.1 | same |
| Bootstrap draws | 10,000 | 200 |

**Paper results**

<p align="center"><img src="docs/images/fig7_quality.png" alt="Figure 7: mean F1 over five runs per query and system" width="100%"><br><sub><b>Figure 7.</b> Mean F1 over five runs; error bars are ±1 standard deviation. Budget-based systems use a 10% budget, target-based systems a target of 0.9.</sub></p>

<p align="center"><img src="docs/images/fig8_speedup.png" alt="Figure 8: speedup over the no-proxy baseline per query and system" width="100%"><br><sub><b>Figure 8.</b> Speedup over the no-proxy baseline under the settings of Figure 7.</sub></p>

| System | Geo-mean F1 | Geo-mean share of rows sent to the LLM |
|---|---:|---:|
| No proxy | 0.797 | 100% |
| **PROBE** | **0.762** | **12.8%** |
| ScaleDoc | 0.530 | 59.8% |
| LOTUS | 0.485 | 54.6% |
| BARGAIN | 0.473 | 25.6% |
| UQE, CSV | F1 below 0.2 on 9 and 6 of the 14 queries | — |

PROBE's geometric-mean speedup is **4.87×** (maximum **9.3×**). Its F1 95% CI is [0.733, 0.789], and it is significantly above all five proxy baselines. On the seven queries with fewer than 20 matches, PROBE reaches 0.902 [0.848, 0.920] against 0.905 [0.865, 0.961] for exhaustive LLM evaluation.

<details>
<summary>Output keys and smoke-mode run</summary>

| Key | Content |
|---|---|
| `per_query[q][system]` | `f1_mean`, `f1_std`, `delegation_mean`, `latency_mean_s`, `speedup` |
| `summary[system]` | `f1_geomean`, `delegation_geomean`, `speedup_geomean`, `max_speedup` |
| `bootstrap_groups` | 95% CIs for `all_queries` and `fewer_than_20_positives`, with PROBE-minus-system differences and a `significant` flag |

<img src="docs/images/term_exp1_main.png" alt="Experiment 1 smoke run and its summary table" width="85%">
</details>

---

### Experiment 2 — Quality–cost tradeoff

> **Paper:** §6.3 · Figure 9 and Table 3 &nbsp;|&nbsp; **Script:** `bash scripts/exp2_tradeoff.sh` &nbsp;|&nbsp; **Output:** `results/exp2_tradeoff/tradeoff_summary.json`

Sweeps each system's knob and keeps, per query, the lowest-cost point that reaches its highest F1. PROBE is swept twice: quality-first (α = 0.9) and cost-first (α = 0.1).

| Setting | Full | Smoke |
|---|---|---|
| Targets (LOTUS, BARGAIN, ScaleDoc) | 0.1, 0.3, 0.5, 0.7, 0.9 | 0.3, 0.9 |
| Budgets B/N (CSV, UQE, PROBE) | 5, 10, 15, 20, 25% | 5, 15% |
| Seeds | 0–4 | 0–1 |

**Paper results**

<p align="center"><img src="docs/images/fig9_tradeoff.png" alt="Figure 9: quality versus delegation rate for each query and system" width="100%"><br><sub><b>Figure 9.</b> Quality–cost tradeoff of each system. The grey dashed line marks the quality of full LLM evaluation.</sub></p>

<p align="center"><img src="docs/images/table3_best_points.png" alt="Table 3: best operating points per query and system with F1, delegation and latency" width="100%"><br><sub><b>Table 3.</b> Best operating points, averaged over five seeds. Dark green bold / light green mark the best and second-best F1; blue bold marks the lowest latency. Delegation d in percent, latency in seconds.</sub></p>

Quality-first PROBE reaches a geometric-mean F1 of **0.790** (no proxy: 0.797) with **17.9%** of rows sent to the LLM, **3.6×** faster (59.5 s vs 213.9 s). Cost-first PROBE reaches **0.760** at **12.7%**, **4.9×** faster, and keeps at least 90% of no-proxy quality on every query except Ecomm Q9. The strongest baseline, ScaleDoc, reaches 0.530 while sending 59.8% of rows to the LLM.

<details>
<summary>Output keys and smoke-mode run</summary>

| Key | Content |
|---|---|
| `curves[q][system]` | every sweep point: `target` or `budget_pct`, `f1_mean`, `delegation_mean`, `latency_mean_s` |
| `best_points[q][system]` | the selected operating point per query |
| `summary[system]` | geometric means of F1, delegation and latency over queries (Table 3, bottom row) |

<img src="docs/images/term_exp2_tradeoff.png" alt="Experiment 2 smoke run and its summary table" width="85%">
</details>

---

### Experiment 3 — Ablations

> **Paper:** §6.4–6.6 · Figures 10 and 11 &nbsp;|&nbsp; **Script:** `bash scripts/exp3_ablations.sh` &nbsp;|&nbsp; **Output:** `results/exp3_ablations/ablations_summary.json`

Three ablations, each isolating one part of PROBE:

1. **Sampling policy** (Fig. 10a): SAS vs uniform, stratified (Neyman), top-K and UQE active sampling, with refinement, calibration and routing turned off.
2. **Graph refinement** (Fig. 10b): logistic-regression proxy alone, + bias diffusion, + homogeneity propagation, all on the same SAS sample.
3. **Calibration and routing** (Fig. 11): Platt (default), GAM and no calibration across α, plus PROBE's refined scores fed to BARGAIN in accuracy (A) and precision (P) mode.

| Setting | Full | Smoke |
|---|---|---|
| Budgets B/N | 5, 10, 15, 20, 25% | 5, 15% |
| α (calibration sweep) | 0, 0.1, 0.3, 0.5, 0.7, 0.9 | 0, 0.5, 0.9 |
| BARGAIN targets | 0.1, 0.3, 0.5, 0.7, 0.9 | 0.5, 0.9 |
| Seed | 0 | 0 |

**Paper results**

<p align="center"><img src="docs/images/fig10_ablation.png" alt="Figure 10: geometric-mean quality for five sampling policies and for the graph refinement stages" width="75%"><br><sub><b>Figure 10.</b> Geometric-mean quality for (a) five sampling policies with graph refinement disabled and (b) the refinement stages added on top of PROBE sampling.</sub></p>

<p align="center"><img src="docs/images/fig11_calibration.png" alt="Figure 11: quality versus latency for Platt, GAM, no calibration and BARGAIN variants" width="40%"><br><sub><b>Figure 11.</b> Quality (F1) versus latency as α or the BARGAIN target (0.1–0.9) varies.</sub></p>

| Ablation | Finding |
|---|---|
| Sampling | SAS has the highest geo-mean F1 at every budget; top-K and active sampling are worst at 5% and 10% |
| Refinement | F1 rises from 0.47–0.53 to 0.60–0.79 (1.3–1.5×); bias diffusion gives most of the gain, homogeneity adds at most 0.07 |
| Calibration | At α = 0.5, Platt lifts F1 from 0.691 (no calibration) to 0.762 and cuts ECE from 0.213 to 0.057; GAM reaches 0.744 |
| Routing | Without routing (α = 0) F1 is 0.672 at 27.5 s; α = 0.9 adds about 5% F1 for 2.6× the latency of α = 0.5 |
| PROBE + BARGAIN | Accuracy mode reaches 0.56–0.63 F1; precision mode found no certified threshold and leaned on the LLM |

<details>
<summary>Output keys and smoke-mode run</summary>

| Key | Content |
|---|---|
| `sampling_ablation[policy][budget]` | geo-mean F1 |
| `refinement_ablation[stage][budget]` | geo-mean F1 for `lr`, `bias_diffusion`, `full_refinement` |
| `calibration_ablation[variant]` | list of points with `alpha` or `target`, `f1_geomean`, `latency_geomean_s`, `ece_mean` |

<img src="docs/images/term_exp3_ablations.png" alt="Experiment 3 smoke run and its summary tables" width="85%">
</details>

---

### Experiment 4 — Model sensitivity

> **Paper:** §6.7 · Figures 12 and 13 &nbsp;|&nbsp; **Script:** `bash scripts/exp4_sensitivity.sh` &nbsp;|&nbsp; **Output:** `results/exp4_sensitivity/sensitivity_summary.json`

Re-runs PROBE at B/N = 10%, α = 0.5 while swapping (1) the model that ranks and embeds candidates and (2) the expert LLM.

| | Models |
|---|---|
| Representation | Qwen3-VL-Reranker-2B (default) and jina-reranker-m0 (cross-encoders); SigLIP base and CLIP ViT-B/32 (bi-encoders) |
| Expert LLM | Gemma 4 26B-A4B (default), Qwen3-VL-30B-A3B-Instruct, Qwen3.8-27B, GLM-4.6V-Flash |

The runner sends each expert model name to `PROBE_ORACLE_URL`, so that endpoint must serve all four.

**Paper results**

<p align="center">
<img src="docs/images/fig12_representation.png" alt="Figure 12: geometric-mean quality with SigLIP 0.73, CLIP 0.72, Qwen 0.76, Jina 0.74" width="32%">
&nbsp;&nbsp;
<img src="docs/images/fig13_expert.png" alt="Figure 13: quality of no-proxy and PROBE per expert LLM, and PROBE speedups of 3.2x, 4.6x, 4.9x and 3.7x" width="62%">
<br><sub><b>Figure 12</b> (left): geometric-mean quality across representation models. <b>Figure 13</b> (right): (a) quality of the same-model no-proxy baseline and of PROBE; (b) PROBE's speedup over it.</sub></p>

Qwen3-VL-Reranker-2B gives the highest quality (0.762), against 0.74 for jina-reranker-m0, 0.73 for SigLIP and 0.72 for CLIP; quality varies by at most 0.04 across representation models. Across the four expert LLMs, PROBE stays within 0.04 of each model's own exhaustive run and is 3.2–4.9× faster.

<details>
<summary>Output keys and smoke-mode run</summary>

`representation_sensitivity[model]` holds `kind` and `f1_geomean`; `expert_sensitivity[model]` holds `no_proxy_f1_geomean`, `probe_f1_geomean` and `speedup_geomean`. In smoke mode, models of the same kind share one synthetic feature set and one simulated LLM, so they tie.

<img src="docs/images/term_exp4_sensitivity.png" alt="Experiment 4 smoke run and its summary tables" width="85%">
</details>

---

### Experiment 5 — Time breakdown

> **Paper:** §6.8 · Figure 14 &nbsp;|&nbsp; **Script:** `bash scripts/exp5_timing.sh` &nbsp;|&nbsp; **Output:** `results/exp5_timing/timing_summary.json`

Times each PROBE stage on every query at B/N = 10%, α = 0.5: embedding, sampling, LLM calling (sampling and routing calls), graph refinement with k-NN construction, proxy training and prediction, and calibration.

**Paper results**

<p align="center"><img src="docs/images/fig14_time.png" alt="Figure 14: normalized runtime breakdown of PROBE per query" width="60%"><br><sub><b>Figure 14.</b> Normalized end-to-end runtime breakdown of PROBE by query. LLM calling covers expert calls during sampling and cascade routing.</sub></p>

LLM calling takes **72.1%** of PROBE's time and embedding **16.7%**. Sampling (6.6%), calibration (2.3%), graph refinement with k-NN construction (1.7%) and proxy training and prediction (0.6%) add little. Embedding grows with the number of candidate pairs on large joins; pruning pairs before embedding is future work.

<details>
<summary>Output keys and smoke-mode run</summary>

`per_query[q]` holds `total_seconds`, `raw_seconds` and `normalized`; `mean_normalized` holds shares that sum to 1. The simulated LLM takes no time, so CPU stages dominate in smoke mode.

<img src="docs/images/term_exp5_timing.png" alt="Experiment 5 smoke run and its stage breakdown" width="85%">
</details>

---

### Experiment 6 — Less selective queries

> **Paper:** §6.9 · Table 4 &nbsp;|&nbsp; **Script:** `bash scripts/exp6_low_selectivity.sh` &nbsp;|&nbsp; **Output:** `results/exp6_low_selectivity/low_selectivity_summary.json`

Checks PROBE outside its target regime, on three queries with positive rates from 0.147 to 0.497, at B/N = 10% and 25%, against no-proxy, BARGAIN-A and ScaleDoc (target 0.9).

**Paper results**

<p align="center"><img src="docs/images/table4_low_selectivity.png" alt="Table 4: F1 and delegation rate on Cars Q7, Ecomm Q6 and Movie Q5" width="60%"><br><sub><b>Table 4.</b> F1 and delegation rate d on less selective queries (π: positive rate). Baselines use target 0.9, PROBE α = 0.5.</sub></p>

Raising the budget from 10% to 25% lifts PROBE's F1 from 0.627 to 0.667 on Cars Q7, 0.435 to 0.620 on Ecomm Q6, and 0.650 to 0.710 on Movie Q5, at 29.4–44.2% delegation. With weaker separation between matches and non-matches, PROBE needs a larger budget to approach exhaustive quality.

<details>
<summary>Output keys and smoke-mode run</summary>

`queries[q][config]` holds `f1`, `delegation` and `latency_s` for `no_proxy`, `BARGAIN-A`, `ScaleDoc`, `PROBE_10pct` and `PROBE_25pct`.

<img src="docs/images/term_exp6_low_selectivity.png" alt="Experiment 6 smoke run and its summary table" width="85%">
</details>

---

### Drawing the figures

After Experiments 1, 3 and 5:

```bash
python -m probe.experiments.plots --results results --out results/figures
```

| File (`.pdf` and `.png`) | From | Paper |
|---|---|---|
| `fig_sys_quality` | Exp. 1 | Fig. 7 |
| `fig_sys_speedup` | Exp. 1 | Fig. 8 |
| `sampling_ablation` | Exp. 3 | Fig. 10a |
| `graph_ablation` | Exp. 3 | Fig. 10b |
| `alpha_tradeoff` | Exp. 3 | Fig. 11 |
| `fig_time_breakdown` | Exp. 5 | Fig. 14 |

Table 3 (Exp. 2) and Table 4 (Exp. 6) come straight from their JSON summaries. The hyperparameter sweeps in the appendix ([appendixSensitivityStudy.pdf](appendixSensitivityStudy.pdf)) do not have a script in this repository.

### Walkthrough demo

[`probe/demo.py`](probe/demo.py) runs PROBE on one synthetic highly selective join (10,400 candidates, 10 matches in 3 clusters) and prints what each stage does. It takes about 2 seconds on CPU and writes figures plus `demo_summary.json`.

```bash
python -m probe.demo                                   # defaults
python -m probe.demo --n 20000 --rate 5e-4 --seed 3    # other sizes
```

<details>
<summary>Demo output</summary>

<img src="docs/images/term_demo.png" alt="Demo output: SAS finds 8 of 10 matches, refinement lifts F1 from 0.15 to 1.00, routing re-checks 67 rows, PROBE reaches F1 1.000 with 1,107 LLM calls" width="70%">

<img src="docs/images/demo_refinement.png" alt="Proxy scores before and after graph refinement" width="85%">
</details>

## Full reproduction

### Hardware used in the paper

| | |
|---|---|
| GPUs | 2× NVIDIA RTX PRO 6000 Blackwell Max-Q |
| CPU / RAM | 20-core Intel Xeon w7-3445, 128 GB |
| Software | Linux (Ubuntu 22.04 / 24.04), Python 3.11+ (tested on 3.12), Java 11+ for PySpark, vLLM |

### Steps

```bash
bash scripts/setup_env.sh          # 1. environment (or: docker build -t probe-vldb . && docker run --rm probe-vldb)
bash scripts/download_models.sh    # 2. models from Hugging Face into ./models
#                                    3. benchmark data: see data/README.md
bash scripts/start_services.sh     # 4. vLLM expert LLM on :8000, LOTUS filter proxy on :8004
bash scripts/run_all.sh            # 5. Experiments 1–6
```

For the ScaleDoc baseline, clone upstream [ScaleDoc](https://github.com/Seurgul/ScaleDoc) and set `PROBE_SCALEDOC_SOURCE` to its path.

### Models

| Role | Model |
|---|---|
| Default expert LLM | [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) |
| Default cross-encoder (ranking + features) | [`Qwen/Qwen3-VL-Reranker-2B`](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) |
| Alternate cross-encoder (Exp. 4) | [`jinaai/jina-reranker-m0`](https://huggingface.co/jinaai/jina-reranker-m0) |
| Bi-encoders (Exp. 4, baselines) | [`google/siglip-base-patch16-224`](https://huggingface.co/google/siglip-base-patch16-224), [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32), [`intfloat/e5-base-v2`](https://huggingface.co/intfloat/e5-base-v2) |
| LOTUS filter proxy | [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) |

### Workloads

The 14 main queries (paper Table 2). Experiment 6 adds Cars Q7, Ecomm Q6 and Movie Q5.

| Query | Type | Modality | Candidates | Positive rate |
|---|---|---|---:|---:|
| MMQA Q2a | join | text+image | 10,400 | 5×10⁻⁴ |
| MMQA Q7 | join | text+image | 230,400 | 2.17×10⁻⁵ |
| Ecomm Q7 | join | text | 525,625 | 9.4×10⁻³ |
| Ecomm Q8 | join | text+image | 115,768 | 3×10⁻⁴ |
| Ecomm Q9 | join | text+image | 25,440 | 2.65×10⁻² |
| Ecomm Q13 | filter | text+image | 3,992 | 3×10⁻³ |
| Cars Q3 | filter | text+image | 10,070 | 3.39×10⁻² |
| Cars Q4 | filter | text | 157,269 | 1.39×10⁻¹ |
| Cars Q8 | filter | text+image | 30,130 | 5.4×10⁻³ |
| Animals Q1 | filter | text+image | 1,600 | 6.1×10⁻² |
| LRO 113 | join | text | 266 | 7.52×10⁻³ |
| LRO 121 | join | text | 1,426 | 4.91×10⁻³ |
| LRO 202 | join | text | 384 | 7.81×10⁻³ |
| LRO 305 | join | text | 1,421 | 7.74×10⁻³ |

## Configuration

| Variable | Default | Description |
|---|---|---|
| `PROBE_PYTHON` | `.venv/bin/python` or `python3` | Interpreter used by all scripts |
| `PROBE_DATA_DIR` | `./data` | Root holding `SemBench/` and `databases/` |
| `PROBE_LRO_DIR` | `$PROBE_DATA_DIR/databases` | LRO-Bench databases |
| `PROBE_RESULTS_DIR` | `./results` | Experiment outputs and figures |
| `PROBE_MODELS_DIR` | `./models` | Local Hugging Face cache |
| `PROBE_ORACLE_URL` | `http://127.0.0.1:8000/v1/chat/completions` | OpenAI-compatible endpoint of the expert LLM |
| `PROBE_EXPERT_MODEL` | `google/gemma-4-26B-A4B-it` | Expert LLM name |
| `PROBE_REPRESENTATION_MODEL` | `Qwen/Qwen3-VL-Reranker-2B` | Cross-encoder or bi-encoder for ranking and features |
| `PROBE_LOTUS_PROXY_URL` | `http://127.0.0.1:8004/v1/chat/completions` | Endpoint for LOTUS filter log-probabilities |
| `PROBE_LOTUS_PROXY_MODEL` | `Qwen/Qwen3-VL-2B-Instruct` | LOTUS filter proxy |
| `PROBE_SCALEDOC_SOURCE` | unset | Path to an upstream ScaleDoc checkout |
| `PROBE_DEVICE` | `cuda` | Torch device for encoding |

Algorithm hyperparameters (paper Table 1 and §3.2) are in [`configs/probe_default.json`](configs/probe_default.json); baseline settings are in [`configs/baselines.json`](configs/baselines.json).

## Repository layout

```text
PROBE/
├── probe/
│   ├── sampling/          # Alg. 1–2: Selectivity-Adaptive Sampling, cluster-fitting DP, baseline samplers
│   ├── refinement/        # Alg. 3: symmetric k-NN graph, LR proxy, bias diffusion, homogeneity propagation
│   ├── routing/           # Alg. 4: calibration sampling, Platt / GAM calibration, Dinkelbach F1–cost routing
│   ├── representations/   # cross-encoders, bi-encoders, PCA-256 features
│   ├── oracle/            # async OpenAI/vLLM client and LLM-call budget ledger
│   ├── engine/            # end-to-end pipeline and PySpark SEM_FILTER / SEM_JOIN
│   ├── baselines/         # LOTUS, BARGAIN, ScaleDoc, CSV, UQE, no-proxy, PROBE+BARGAIN
│   ├── data/              # SemBench / LRO-Bench loaders and the synthetic smoke generator
│   ├── experiments/       # one runner per experiment, bootstrap CIs, plotting
│   └── demo.py            # step-by-step walkthrough on one query
├── configs/               # hyperparameters, workloads, baselines (JSON)
├── scripts/               # setup, models, serving, exp1–exp6, run_all, smoke_test
├── tests/                 # unit and Spark integration tests
├── tools/summarize.py     # prints any experiment summary as a table
├── data/                  # dataset layout and download links
├── docs/images/           # figures and screenshots used in this README
└── third_party/           # vendored BARGAIN, LOTUS helper, SemBench
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'tqdm'` (or `pydantic`) in Exp. 1 | The vendored BARGAIN package imports them: `pip install tqdm pydantic` |
| `vllm binary not found in PATH` | Install vLLM in the environment that runs `start_services.sh` |
| Spark tests fail | Install Java 11+ and `pip install pyspark pyarrow` |
| ScaleDoc results look like a small MLP | Without `PROBE_SCALEDOC_SOURCE`, a CPU fallback is used (meant for smoke mode) |

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for budget accounting, determinism and the artifact checklist.

## Citation

```bibtex
@article{zhao2027probe,
  title   = {PROBE: Learned Proxy-Based Execution for Highly Selective Multimodal Semantic Queries},
  author  = {Zhao, Haikai and Fu, Haisheng and Miao, Zhengjie and Fang, Zhenman},
  journal = {Proceedings of the VLDB Endowment},
  volume  = {20},
  year    = {2027},
  note    = {Under submission}
}
```

## License

MIT, see [LICENSE](LICENSE). Vendored code keeps its upstream license; see [NOTICE.md](NOTICE.md). Benchmark data and model weights are obtained separately under their own terms.
