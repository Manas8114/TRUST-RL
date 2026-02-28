"""Global configuration for TRUST-RL++ system."""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class SliceConfig:
    name: str
    slice_type: str  # "eMBB", "URLLC", "mMTC"
    min_bandwidth: float = 0.05
    max_bandwidth: float = 0.5
    max_latency_ms: float = 100.0
    min_pdr: float = 0.95
    priority: int = 1
    traffic_model: str = "poisson"
    traffic_rate: float = 50.0


@dataclass
class NetworkConfig:
    num_slices: int = 5
    total_bandwidth_mhz: float = 100.0
    max_power_dbm: float = 23.0
    num_users_per_slice: int = 10
    slices: List[SliceConfig] = field(default_factory=lambda: [
        SliceConfig("eMBB-1", "eMBB", 0.1, 0.4, 50.0, 0.95, 2, "poisson", 80.0),
        SliceConfig("URLLC-1", "URLLC", 0.05, 0.3, 10.0, 0.999, 5, "periodic", 30.0),
        SliceConfig("mMTC-1", "mMTC", 0.05, 0.3, 200.0, 0.90, 1, "poisson", 100.0),
        SliceConfig("eMBB-2", "eMBB", 0.1, 0.4, 50.0, 0.95, 2, "bursty", 60.0),
        SliceConfig("URLLC-2", "URLLC", 0.05, 0.3, 10.0, 0.999, 5, "periodic", 40.0),
    ])


@dataclass
class SafetyConfig:
    cbf_enabled: bool = True
    lyapunov_enabled: bool = True
    shield_enabled: bool = True
    shield_confidence: float = 0.99
    safe_baseline_action: Optional[np.ndarray] = None
    cbf_solver_timeout_ms: float = 5.0


@dataclass
class TrustConfig:
    w_stability: float = 0.20
    w_epistemic: float = 0.25
    w_explanation: float = 0.15
    w_history: float = 0.25
    w_reward_integrity: float = 0.15
    tau_high: float = 0.85
    tau_low: float = 0.60
    hysteresis_delta: float = 0.10
    history_decay: float = 0.99
    mc_dropout_samples: int = 20


@dataclass
class TrainingConfig:
    algorithm: str = "MAPPO"
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coeff: float = 0.01
    value_loss_coeff: float = 0.5
    max_grad_norm: float = 0.5
    batch_size: int = 64
    epochs_per_update: int = 10
    rollout_steps: int = 5000
    hidden_sizes: List[int] = field(default_factory=lambda: [256, 128, 64])
    total_timesteps: int = 500_000
    device: str = "cpu"


@dataclass
class ExplainabilityConfig:
    shap_background_samples: int = 100
    counterfactual_max_iter: int = 50
    sensitivity_mc_samples: int = 100
    distillation_tree_depth: int = 6
    distillation_interval: int = 1000
    cache_similarity_threshold: float = 0.98


@dataclass
class SystemConfig:
    network: NetworkConfig = field(default_factory=NetworkConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    trust: TrustConfig = field(default_factory=TrustConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    dashboard_port: int = 5173
    decision_interval_ms: float = 100.0
    log_level: str = "INFO"
