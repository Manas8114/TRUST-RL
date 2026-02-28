"""Custom Gymnasium environment for 6G network slice optimization."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Dict, Tuple, Any

from trust_rl.core.config import NetworkConfig, SliceConfig
from trust_rl.environment.traffic_generator import TrafficGenerator


class NetworkSliceEnv(gym.Env):
    """6G Network Slice Resource Allocation Environment.

    State space (per slice): [traffic_load, queue_length, snr, interference,
                              latency, pdr, bandwidth_util, mobility_factor,
                              priority, burst_active]
    Action space: continuous bandwidth allocation ratios + power levels per slice.
    Reward: multi-objective (throughput, latency, packet loss, fairness).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: Optional[NetworkConfig] = None, seed: int = 42):
        super().__init__()
        self.config = config or NetworkConfig()
        self.num_slices = self.config.num_slices
        self.rng = np.random.RandomState(seed)

        self._features_per_slice = 10
        obs_dim = self.num_slices * self._features_per_slice

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        # Action: bandwidth_ratio per slice (must sum to ≤1) + power_level per slice
        action_dim = self.num_slices * 2
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(action_dim,), dtype=np.float32
        )

        self._traffic_generators = [
            TrafficGenerator(
                model=s.traffic_model,
                base_rate=s.traffic_rate,
                seed=seed + i,
            )
            for i, s in enumerate(self.config.slices)
        ]

        self._step_count = 0
        self._max_steps = 1000
        self._state = None
        self._slice_metrics: Dict[str, np.ndarray] = {}
        self._constraint_violations = 0
        self._episode_reward = 0.0
        self._failure_injection = False
        self._failed_slice = -1

    def reset(self, *, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.RandomState(seed)

        self._step_count = 0
        self._constraint_violations = 0
        self._episode_reward = 0.0
        self._failure_injection = False
        self._failed_slice = -1

        self._slice_metrics = {
            "traffic_load": np.clip(self.rng.uniform(0.2, 0.6, self.num_slices), 0, 1),
            "queue_length": np.clip(self.rng.uniform(0.1, 0.3, self.num_slices), 0, 1),
            "snr": np.clip(self.rng.uniform(0.5, 0.9, self.num_slices), 0, 1),
            "interference": np.clip(self.rng.uniform(0.05, 0.2, self.num_slices), 0, 1),
            "latency": np.clip(self.rng.uniform(0.1, 0.3, self.num_slices), 0, 1),
            "pdr": np.clip(self.rng.uniform(0.9, 0.99, self.num_slices), 0, 1),
            "bandwidth_util": np.clip(self.rng.uniform(0.3, 0.6, self.num_slices), 0, 1),
            "mobility": np.clip(self.rng.uniform(0.0, 0.3, self.num_slices), 0, 1),
            "priority": np.array([s.priority / 5.0 for s in self.config.slices]),
            "burst_active": np.zeros(self.num_slices),
        }

        self._state = self._build_observation()
        return self._state, self._get_info()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        self._step_count += 1
        action = np.clip(action, 0.0, 1.0)

        bw_actions = action[:self.num_slices]
        power_actions = action[self.num_slices:]

        bw_sum = bw_actions.sum()
        if bw_sum > 1.0:
            bw_actions = bw_actions / bw_sum

        self._apply_traffic_dynamics()
        self._apply_actions(bw_actions, power_actions)
        violations = self._check_constraints()
        self._constraint_violations += violations

        reward, reward_components = self._compute_reward(bw_actions, power_actions, violations)
        self._episode_reward += reward

        self._state = self._build_observation()
        terminated = self._step_count >= self._max_steps
        truncated = False

        info = self._get_info()
        info["reward_components"] = reward_components
        info["constraint_violations"] = violations
        info["action_bandwidth"] = bw_actions.tolist()
        info["action_power"] = power_actions.tolist()

        return self._state, reward, terminated, truncated, info

    def _apply_traffic_dynamics(self):
        for i, gen in enumerate(self._traffic_generators):
            traffic = gen.generate(dt_ms=10.0)
            self._slice_metrics["traffic_load"][i] = np.clip(
                traffic.arrival_rate / (gen.base_rate * 2), 0, 1
            )
            self._slice_metrics["queue_length"][i] = np.clip(
                self._slice_metrics["queue_length"][i] * 0.8 + traffic.queue_length * 0.002,
                0, 1,
            )
            self._slice_metrics["burst_active"][i] = float(traffic.burst_active)

        noise = self.rng.randn(self.num_slices) * 0.02
        self._slice_metrics["snr"] = np.clip(
            self._slice_metrics["snr"] + noise, 0.1, 1.0
        )
        self._slice_metrics["interference"] = np.clip(
            self._slice_metrics["interference"] + self.rng.randn(self.num_slices) * 0.01,
            0, 0.5,
        )
        self._slice_metrics["mobility"] = np.clip(
            self._slice_metrics["mobility"] + self.rng.randn(self.num_slices) * 0.01,
            0, 1,
        )

        if self._failure_injection and self._failed_slice >= 0:
            self._slice_metrics["snr"][self._failed_slice] *= 0.3
            self._slice_metrics["interference"][self._failed_slice] = 0.8

    def _apply_actions(self, bw_actions: np.ndarray, power_actions: np.ndarray):
        for i in range(self.num_slices):
            capacity = bw_actions[i] * self._slice_metrics["snr"][i] * (1 - self._slice_metrics["interference"][i])
            load = self._slice_metrics["traffic_load"][i]

            utilization = min(load / max(capacity, 1e-6), 1.0)
            self._slice_metrics["bandwidth_util"][i] = np.clip(utilization, 0, 1)

            base_latency = 0.05 + 0.4 * (1 - bw_actions[i]) + 0.3 * self._slice_metrics["queue_length"][i]
            self._slice_metrics["latency"][i] = np.clip(base_latency, 0, 1)

            base_pdr = 0.99 - 0.1 * (1 - power_actions[i]) - 0.05 * self._slice_metrics["interference"][i]
            self._slice_metrics["pdr"][i] = np.clip(base_pdr, 0, 1)

            reduction = bw_actions[i] * 0.3
            self._slice_metrics["queue_length"][i] = np.clip(
                self._slice_metrics["queue_length"][i] - reduction, 0, 1
            )

    def _check_constraints(self) -> int:
        violations = 0
        for i, sc in enumerate(self.config.slices):
            latency_actual = self._slice_metrics["latency"][i] * 200.0
            if latency_actual > sc.max_latency_ms:
                violations += 1
            if self._slice_metrics["pdr"][i] < sc.min_pdr:
                violations += 1
        return violations

    def _compute_reward(self, bw_actions, power_actions, violations) -> Tuple[float, Dict]:
        throughput = np.mean(
            bw_actions * self._slice_metrics["snr"] * (1 - self._slice_metrics["interference"])
        )
        latency_penalty = np.mean(self._slice_metrics["latency"])
        pdr_reward = np.mean(self._slice_metrics["pdr"])

        jain_num = np.sum(bw_actions) ** 2
        jain_den = self.num_slices * np.sum(bw_actions ** 2) + 1e-8
        fairness = jain_num / jain_den

        r_throughput = throughput * 2.0
        r_latency = -latency_penalty * 1.5
        r_pdr = (pdr_reward - 0.9) * 5.0
        r_fairness = fairness * 1.0
        r_violation = -violations * 2.0
        r_power = -np.mean(power_actions) * 0.1

        total = r_throughput + r_latency + r_pdr + r_fairness + r_violation + r_power

        components = {
            "throughput": float(r_throughput),
            "latency": float(r_latency),
            "pdr": float(r_pdr),
            "fairness": float(r_fairness),
            "violation": float(r_violation),
            "power": float(r_power),
            "total": float(total),
        }
        return float(total), components

    def _build_observation(self) -> np.ndarray:
        features = []
        for key in ["traffic_load", "queue_length", "snr", "interference",
                     "latency", "pdr", "bandwidth_util", "mobility",
                     "priority", "burst_active"]:
            features.append(self._slice_metrics[key])
        return np.concatenate(features).astype(np.float32)

    def _get_info(self) -> Dict[str, Any]:
        return {
            "step": self._step_count,
            "slice_metrics": {k: v.tolist() for k, v in self._slice_metrics.items()},
            "total_violations": self._constraint_violations,
            "episode_reward": self._episode_reward,
            "num_slices": self.num_slices,
        }

    def inject_failure(self, slice_idx: int):
        self._failure_injection = True
        self._failed_slice = slice_idx

    def clear_failure(self):
        self._failure_injection = False
        self._failed_slice = -1

    def get_constraint_bounds(self) -> Dict:
        return {
            "min_bandwidth": [s.min_bandwidth for s in self.config.slices],
            "max_latency_ms": [s.max_latency_ms for s in self.config.slices],
            "min_pdr": [s.min_pdr for s in self.config.slices],
        }
