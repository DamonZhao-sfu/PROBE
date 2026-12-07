# PVLDB Reproducibility Guide

This document details the reproducibility protocol, expected runtimes, and artifact verification checklist for **PROBE: Learned Proxy-Based Execution for Highly Selective Multimodal Semantic Queries** ([arXiv:2611.01454](https://arxiv.org/abs/2611.01454)).

## 1. Execution Modes

Every experiment script in `scripts/` supports three modes:

1. **Smoke Mode (`--smoke`)**: Runs the complete algorithmic pipeline (Algorithms 1–4, all 5 baseline systems, all 5 sampling policies, 3 graph refinement stages, Platt/GAM/uncalibrated routing, PROBE+BARGAIN-A/P, sensitivity sweeps, runtime breakdown, less-selective queries, paired stratified bootstrap CIs, and plotting) on CPU over deterministic synthetic highly selective workloads. Total wall-clock time: < 30 seconds.
2. **Dry-Run Mode (`--dry-run`)**: Validates shell flags, environment resolution, and prints exact commands without executing compute or network calls.
3. **Full Mode (default)**: Executes all 14 main SemBench/LRO-Bench queries (Table 2) and 3 less selective queries (Table 4) across 5 seeds with live vLLM serving and real multimodal representations.

## 2. Paper-to-Script Mapping

| Paper Section | Figures / Tables | Script |
| :--- | :--- | :--- |
| §6.2 End-to-End Comparison | Fig. 5, Fig. 6 | `scripts/exp1_main.sh` |
| §6.3 Quality–Cost Tradeoff | Fig. 7, Table 3 | `scripts/exp2_tradeoff.sh` |
| §6.4–§6.6 Ablations (Sampling, Refinement, Calibration) | Fig. 8, Fig. 9 | `scripts/exp3_ablations.sh` |
| §6.7 Sensitivity to Representation & Expert Models | Fig. 10, Fig. 11 | `scripts/exp4_sensitivity.sh` |
| §6.8 Time Breakdown | Fig. 12 | `scripts/exp5_timing.sh` |
| §6.9 Case Study: Less Selective Queries | Table 4 | `scripts/exp6_low_selectivity.sh` |

## 3. Reproducibility Notes

- **Deterministic Decoding**: All expert LLM calls use `temperature=0.0` and `top_p=1.0`.
- **Budget Accounting**: Preparation budget $B = \lfloor N \cdot b / 100 \rfloor$ is split into $B_L = \lfloor 0.6 B \rfloor$ for SAS training labels and $B_A = B - B_L$ for score-stratified calibration. Routing calls $D^*$ and whole-query fallback when $L$ has a single class are tracked separately in `PreparationLedger` and reflected in the total delegation rate $d = (|S| + |D|)/N$.
- **Ground-Truth Isolation**: Human-annotated ground truth is used strictly for post-execution $F_1$ and ECE evaluation and never enters sampling, proxy training, refinement, calibration, or routing.
- **ScaleDoc Smoke Fallback**: In `--smoke` mode without an external `PROBE_SCALEDOC_SOURCE` checkout, `probe/baselines/scaledoc_adapter.py` uses a lightweight CPU MLP + two-threshold cascade fallback so CPU validation remains self-contained.

## 4. Artifact Evaluation Checklist

- [x] Standalone repository with zero external local-path dependencies
- [x] All source files free of dead code, personal identifiers, and unnecessary comments
- [x] Exact algorithmic alignment with `arXiv:2611.01454` (Algorithms 1–4, Equations 1–9, Table 1–4)
- [x] Automated `scripts/smoke_test.sh` and `pytest` suite verifying syntax, imports, dry-runs, equations, Spark operators, and Experiments 1–6
- [x] Declarative JSON configs under `configs/` and official links for all benchmarks and models
