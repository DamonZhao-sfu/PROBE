from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


@dataclass(frozen=True)
class SamplingConfig:
    batch_size: int | None = None
    batch_fraction: float = 0.01
    f_pilot: float = 0.3
    p_star: float = 0.05
    delta_sel: float = 0.05
    m_train: int = 10
    n_min: int = 2
    eps_explore: float = 0.25
    mu: float = 1.5
    i_max: int = 6
    policy: str = "gated"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.m_train < 1 or self.i_max < 1 or self.n_min < 1:
            raise ValueError("m_train, i_max, and n_min must be positive")
        if not (
            0.0 <= self.f_pilot <= 1.0
            and 0.0 <= self.p_star <= 1.0
            and 0.0 < self.delta_sel < 1.0
            and 0.0 <= self.eps_explore <= 1.0
        ):
            raise ValueError("probability and fraction parameters must lie in [0, 1]")
        if self.mu < 0.0:
            raise ValueError("mu must be nonnegative")
        if self.policy not in ("gated", "multi", "stratified"):
            raise ValueError(f"unsupported sampling policy: {self.policy}")


@dataclass(frozen=True)
class RefinementConfig:
    pca_dim: int = 256
    c_lr: float = 1.0
    knn_k: int | None = None
    beta: float = 0.8
    gamma: float = 0.8
    t1: int = 50
    t2: int = 50
    theta_ref: float = 0.5

    def __post_init__(self) -> None:
        if self.pca_dim < 1 or self.c_lr <= 0.0:
            raise ValueError("pca_dim and c_lr must be positive")
        if self.t1 < 0 or self.t2 < 0:
            raise ValueError("t1 and t2 must be nonnegative")
        if not (0.0 <= self.beta <= 1.0 and 0.0 <= self.gamma <= 1.0):
            raise ValueError("beta and gamma must lie in [0, 1]")
        if not 0.0 <= self.theta_ref <= 1.0:
            raise ValueError("theta_ref must lie in [0, 1]")


@dataclass(frozen=True)
class CalibrationConfig:
    kappa_l: float = 0.6
    n_bin: int = 10
    eps_a: float = 0.2
    r_fold_max: int = 5
    logit_eps: float = 1e-6
    nu_cp: float = 0.15
    delta_cp: float = 0.05
    alpha: float = 0.5
    calibrator: str = "platt"
    gam_ridge: float = 1.0
    gam_knots: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if not (0.0 < self.kappa_l <= 1.0):
            raise ValueError("kappa_l must be in (0, 1]")
        if self.n_bin < 1 or self.r_fold_max < 2:
            raise ValueError("n_bin must be >= 1 and r_fold_max >= 2")
        if not (0.0 < self.eps_a <= 1.0 and 0.0 < self.delta_cp < 1.0):
            raise ValueError("eps_a must be in (0, 1] and delta_cp in (0, 1)")
        if not (0.0 <= self.nu_cp <= 1.0 and 0.0 <= self.alpha <= 1.0):
            raise ValueError("nu_cp and alpha must lie in [0, 1]")
        if self.calibrator not in ("platt", "gam", "none"):
            raise ValueError(f"unsupported calibrator: {self.calibrator}")

    def split_budget(self, total_budget: int) -> tuple[int, int]:
        if total_budget < 0:
            raise ValueError("total_budget must be nonnegative")
        b_l = int(self.kappa_l * total_budget)
        return b_l, total_budget - b_l


@dataclass(frozen=True)
class ProbeConfig:
    budget_pct: float = 10.0
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    refinement: RefinementConfig = field(default_factory=RefinementConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

    def preparation_budget(self, n_candidates: int) -> int:
        if n_candidates < 0 or not 0.0 <= self.budget_pct <= 100.0:
            raise ValueError("invalid candidate count or budget percentage")
        return int(n_candidates * self.budget_pct / 100.0)


@dataclass(frozen=True)
class RuntimeConfig:
    data_dir: Path
    lro_dir: Path
    results_dir: Path
    models_dir: Path
    oracle_url: str
    expert_model: str
    representation_model: str
    lotus_proxy_url: str
    lotus_proxy_model: str
    scaledoc_source: Path | None
    device: str
    concurrency: int
    timeout_s: float


def load_runtime_config() -> RuntimeConfig:
    data_dir = Path(os.environ.get("PROBE_DATA_DIR", str(REPO_ROOT / "data")))
    scaledoc_env = os.environ.get("PROBE_SCALEDOC_SOURCE", "").strip()
    return RuntimeConfig(
        data_dir=data_dir,
        lro_dir=Path(os.environ.get("PROBE_LRO_DIR", str(data_dir / "databases"))),
        results_dir=Path(
            os.environ.get("PROBE_RESULTS_DIR", str(REPO_ROOT / "results"))
        ),
        models_dir=Path(
            os.environ.get("PROBE_MODELS_DIR", str(REPO_ROOT / "models"))
        ),
        oracle_url=os.environ.get(
            "PROBE_ORACLE_URL", "http://127.0.0.1:8000/v1/chat/completions"
        ),
        expert_model=os.environ.get(
            "PROBE_EXPERT_MODEL", "google/gemma-4-26B-A4B-it"
        ),
        representation_model=os.environ.get(
            "PROBE_REPRESENTATION_MODEL", "Qwen/Qwen3-VL-Reranker-2B"
        ),
        lotus_proxy_url=os.environ.get(
            "PROBE_LOTUS_PROXY_URL", "http://127.0.0.1:8004/v1/chat/completions"
        ),
        lotus_proxy_model=os.environ.get(
            "PROBE_LOTUS_PROXY_MODEL", "Qwen/Qwen3-VL-2B-Instruct"
        ),
        scaledoc_source=Path(scaledoc_env) if scaledoc_env else None,
        device=os.environ.get("PROBE_DEVICE", "cuda"),
        concurrency=max(1, int(os.environ.get("PROBE_CONCURRENCY", "128"))),
        timeout_s=float(os.environ.get("PROBE_ORACLE_TIMEOUT", "300")),
    )


def load_json_config(name: str) -> dict:
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))
