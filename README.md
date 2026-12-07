# PROBE: Learned Proxy-Based Execution for Highly Selective Multimodal Semantic Queries

Official VLDB artifact repository for **PROBE: Learned Proxy-Based Execution for Highly Selective Multimodal Semantic Queries** ([arXiv:2611.01454](https://arxiv.org/abs/2611.01454)).

PROBE accelerates highly selective multimodal semantic filters and joins by combining Selectivity-Adaptive Sampling (SAS), graph-based proxy refinement (bias diffusion and homogeneity propagation), and learned calibrated cascade routing between a lightweight proxy and an expert LLM.

## Repository Structure

```text
PROBE/
├── probe/
│   ├── config.py             # Paper hyperparameters (Table 1 & §3.2) and runtime configuration
│   ├── representations/      # Cross-encoders (Qwen3-VL-Reranker-2B, jina-reranker-m0), bi-encoders (SigLIP, CLIP, E5), PCA256
│   ├── sampling/             # Algorithms 1-2: Selectivity-Adaptive Sampling (SAS), exact DP clustering, baseline samplers
│   ├── refinement/           # Algorithm 3: Symmetric k-NN graph, class-balanced L2 LR proxy, bias diffusion & homogeneity propagation
│   ├── routing/              # Algorithm 4: Score-stratified calibration sampling, joint Platt/GAM calibration, Dinkelbach F1-cost routing
│   ├── oracle/               # Async OpenAI/vLLM client and stage-aware preparation/routing budget ledger
│   ├── engine/               # End-to-end PROBE pipeline and PySpark SEM_FILTER / SEM_JOIN operators
│   ├── baselines/            # LOTUS, BARGAIN, ScaleDoc, CSV, UQE, no-proxy, and PROBE+BARGAIN-A/P
│   ├── data/                 # SemBench & LRO-Bench workload loaders, ground-truth scorers, and CPU smoke generator
│   └── experiments/          # Unified CLI entry points for Experiments 1-6, bootstrap CIs, and plotting
├── configs/                  # Declarative JSON specs for hyperparameters, 17 workloads, and baselines
├── data/                     # Dataset layout and official benchmark links
├── scripts/                  # Setup, model download, serving, experiment, and smoke-test scripts
├── tests/                    # Automated unit and Spark integration tests
├── third_party/              # Vendored upstream helpers (BARGAIN, LOTUS, SemBench)
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── REPRODUCIBILITY.md
├── NOTICE.md
└── LICENSE
```

## Hardware and Software Requirements

- **OS**: Linux (tested on Ubuntu 22.04 / 24.04)
- **Python**: 3.11+ (tested on 3.12)
- **Full-Scale GPU Experiments (Paper §6.1)**:
  - 2× NVIDIA RTX PRO 6000 Blackwell Max-Q GPUs, 20-core Intel Xeon w7-3445, 128 GB RAM
  - vLLM serving for expert LLMs (`google/gemma-4-26B-A4B-it` by default) and LOTUS filter proxy (`Qwen/Qwen3-VL-2B-Instruct`)
  - Java 11+ for PySpark SQL operators
- **Quick Smoke Test (CPU-Only)**:
  - Any modern CPU with >= 8 GB RAM (completes in under 30 seconds with zero external GPUs or API keys)

## Full Reproduction Guide

### 1. Environment Installation

```bash
bash scripts/setup_env.sh
```

Alternatively, build and run via Docker:

```bash
docker build -t probe-vldb .
docker run --rm probe-vldb
```

### 2. Model Downloads

Download the open-weights expert, cross-encoder, and embedding models from Hugging Face:

```bash
bash scripts/download_models.sh
```

| Role | Model | Official Link |
| :--- | :--- | :--- |
| Default Expert LLM | `google/gemma-4-26B-A4B-it` | https://huggingface.co/google/gemma-4-26B-A4B-it |
| Default Cross-Encoder | `Qwen/Qwen3-VL-Reranker-2B` | https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B |
| Alternate Cross-Encoder | `jinaai/jina-reranker-m0` | https://huggingface.co/jinaai/jina-reranker-m0 |
| Bi-Encoder (Multimodal) | `google/siglip-base-patch16-224` | https://huggingface.co/google/siglip-base-patch16-224 |
| Bi-Encoder (Multimodal / Baselines) | `openai/clip-vit-base-patch32` | https://huggingface.co/openai/clip-vit-base-patch32 |
| Bi-Encoder (Text Baselines) | `intfloat/e5-base-v2` | https://huggingface.co/intfloat/e5-base-v2 |
| LOTUS Filter Proxy | `Qwen/Qwen3-VL-2B-Instruct` | https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct |

### 3. Data Preparation

See [data/README.md](data/README.md) for SemBench and LRO-Bench preparation instructions and expected directory layout.

For the ScaleDoc baseline, clone upstream [ScaleDoc](https://github.com/Seurgul/ScaleDoc) and set `PROBE_SCALEDOC_SOURCE`.

### 4. Launch Local Serving Backends

```bash
bash scripts/start_services.sh
```

### 5. Run Experiments

Run all experiments sequentially or individually:

```bash
bash scripts/run_all.sh
```

Or step by step:

```bash
bash scripts/exp1_main.sh
bash scripts/exp2_tradeoff.sh
bash scripts/exp3_ablations.sh
bash scripts/exp4_sensitivity.sh
bash scripts/exp5_timing.sh
bash scripts/exp6_low_selectivity.sh
```

Every script supports `--smoke` (fast CPU end-to-end validation) and `--dry-run` (command inspection).

## Configuration via Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PROBE_PYTHON` | `.venv/bin/python` or `python3` | Python interpreter used by all shell scripts |
| `PROBE_DATA_DIR` | `./data` | Root directory containing `SemBench/` and `databases/` |
| `PROBE_LRO_DIR` | `$PROBE_DATA_DIR/databases` | LRO-Bench database directory |
| `PROBE_RESULTS_DIR` | `./results` | Output directory for experiment summaries and figures |
| `PROBE_MODELS_DIR` | `./models` | Local Hugging Face model cache directory |
| `PROBE_ORACLE_URL` | `http://127.0.0.1:8000/v1/chat/completions` | OpenAI-compatible vLLM endpoint for the expert LLM |
| `PROBE_EXPERT_MODEL` | `google/gemma-4-26B-A4B-it` | Default expert LLM model name |
| `PROBE_REPRESENTATION_MODEL` | `Qwen/Qwen3-VL-Reranker-2B` | Cross-encoder / bi-encoder representation model |
| `PROBE_LOTUS_PROXY_URL` | `http://127.0.0.1:8004/v1/chat/completions` | vLLM endpoint for LOTUS filter token log-probabilities |
| `PROBE_LOTUS_PROXY_MODEL` | `Qwen/Qwen3-VL-2B-Instruct` | LOTUS filter proxy model name |
| `PROBE_SCALEDOC_SOURCE` | unset | Path to upstream ScaleDoc checkout |
| `PROBE_DEVICE` | `cuda` | Torch device for representation encoding |

## License

Released under the [MIT License](LICENSE). Vendored dependencies retain their upstream licenses; see [NOTICE.md](NOTICE.md).
