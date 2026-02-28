"""Three-tier safety layer: CBF + Lyapunov + Probabilistic Shielding."""

import numpy as np
from typing import Dict, Optional, Tuple, List
from collections import deque
from dataclasses import dataclass, field
from trust_rl.core.config import SafetyConfig


@dataclass
class SafetyEvent:
    tier: str
    original_action: list
    corrected_action: list
    constraint_type: str
    severity: str
    details: str


class CBFSafetyFilter:
    """Tier 1: Control Barrier Function hard constraint enforcement.
    Projects unsafe actions to nearest safe action within feasible set."""

    def __init__(self, num_slices: int, constraint_bounds: Dict):
        self.num_slices = num_slices
        self.min_bw = np.array(constraint_bounds.get("min_bandwidth", [0.05] * num_slices))
        self.max_latency = np.array(constraint_bounds.get("max_latency_ms", [100.0] * num_slices))
        self.min_pdr = np.array(constraint_bounds.get("min_pdr", [0.95] * num_slices))
        self._runtime_constraints: List[Dict] = []

    def filter_action(self, action: np.ndarray, state: np.ndarray = None) -> Tuple[np.ndarray, List[SafetyEvent]]:
        events = []
        safe_action = action.copy()
        bw = safe_action[:self.num_slices]
        power = safe_action[self.num_slices:]

        # Enforce minimum bandwidth per slice
        for i in range(self.num_slices):
            if bw[i] < self.min_bw[i]:
                events.append(SafetyEvent(
                    tier="CBF", original_action=action.tolist(),
                    corrected_action=[], constraint_type="min_bandwidth",
                    severity="HIGH", details=f"Slice {i}: bw {bw[i]:.3f} < min {self.min_bw[i]:.3f}",
                ))
                bw[i] = self.min_bw[i]

        # Enforce bandwidth sum <= 1.0
        total_bw = bw.sum()
        if total_bw > 1.0:
            bw = bw / total_bw
            events.append(SafetyEvent(
                tier="CBF", original_action=action.tolist(),
                corrected_action=[], constraint_type="total_bandwidth",
                severity="MEDIUM", details=f"Total bw {total_bw:.3f} exceeds 1.0, normalized",
            ))

        # Enforce minimum power for URLLC slices (high PDR requirement)
        for i in range(self.num_slices):
            if self.min_pdr[i] > 0.99 and power[i] < 0.5:
                events.append(SafetyEvent(
                    tier="CBF", original_action=action.tolist(),
                    corrected_action=[], constraint_type="min_power_urllc",
                    severity="HIGH", details=f"URLLC Slice {i}: power {power[i]:.3f} too low",
                ))
                power[i] = max(power[i], 0.5)

        # Apply runtime constraints
        for constraint in self._runtime_constraints:
            idx = constraint.get("slice_idx", 0)
            if constraint["type"] == "min_bandwidth" and idx < self.num_slices:
                if bw[idx] < constraint["value"]:
                    bw[idx] = constraint["value"]
                    total_bw = bw.sum()
                    if total_bw > 1.0:
                        surplus = total_bw - 1.0
                        other_indices = [j for j in range(self.num_slices) if j != idx]
                        for j in other_indices:
                            reduce = surplus * (bw[j] / sum(bw[k] for k in other_indices))
                            bw[j] = max(self.min_bw[j], bw[j] - reduce)

        safe_action[:self.num_slices] = bw
        safe_action[self.num_slices:] = np.clip(power, 0.0, 1.0)

        for e in events:
            e.corrected_action = safe_action.tolist()

        return safe_action, events

    def add_runtime_constraint(self, constraint: Dict):
        self._runtime_constraints.append(constraint)

    def remove_runtime_constraint(self, idx: int):
        if 0 <= idx < len(self._runtime_constraints):
            self._runtime_constraints.pop(idx)


class LyapunovCertifier:
    """Tier 2: Lyapunov stability certification for policy updates."""

    def __init__(self, kappa: float = 1.0):
        self.kappa = kappa
        self._lyapunov_value = 0.0
        self._history: deque = deque(maxlen=1000)

    def compute_lyapunov(self, state: np.ndarray, action: np.ndarray) -> float:
        energy = np.sum(state ** 2) * 0.5
        action_energy = np.sum(action ** 2) * 0.3
        return float(energy + action_energy)

    def certify_update(self, states: np.ndarray, actions: np.ndarray,
                       prev_states: np.ndarray, prev_actions: np.ndarray) -> Tuple[bool, float]:
        current_v = np.mean([self.compute_lyapunov(s, a) for s, a in zip(states, actions)])
        prev_v = np.mean([self.compute_lyapunov(s, a) for s, a in zip(prev_states, prev_actions)])

        self._lyapunov_value = current_v
        self._history.append(current_v)

        delta = current_v - prev_v
        certified = delta <= self.kappa * 0.1

        return certified, float(delta)

    def get_stability_score(self) -> float:
        if len(self._history) < 2:
            return 1.0
        recent = self._history[-10:]
        variance = np.var(recent)
        return float(np.exp(-variance * 10))


class ProbabilisticShield:
    """Tier 3: Probabilistic shielding with safe baseline fallback."""

    def __init__(self, num_slices: int, confidence: float = 0.99):
        self.num_slices = num_slices
        self.confidence = confidence
        self.safe_baseline = np.ones(num_slices * 2) * 0.5
        self.safe_baseline[:num_slices] = 1.0 / num_slices
        self._shield_activations = 0

    def shield_action(self, action: np.ndarray, state: np.ndarray,
                      uncertainty: float = 0.0) -> Tuple[np.ndarray, bool, SafetyEvent]:
        risk = self._estimate_risk(action, state, uncertainty)

        if risk > (1 - self.confidence):
            self._shield_activations += 1
            blend = max(0.3, 1.0 - risk * 2)
            shielded = blend * action + (1 - blend) * self.safe_baseline
            event = SafetyEvent(
                tier="Shield", original_action=action.tolist(),
                corrected_action=shielded.tolist(), constraint_type="risk_threshold",
                severity="CRITICAL", details=f"Risk {risk:.3f} > threshold {1-self.confidence:.3f}",
            )
            return shielded, True, event

        return action, False, None

    def _estimate_risk(self, action: np.ndarray, state: np.ndarray, uncertainty: float) -> float:
        bw = action[:self.num_slices]
        bw_variance = np.var(bw)
        extreme_allocation = np.max(np.abs(bw - 1.0 / self.num_slices))
        state_risk = 0.0

        if len(state) >= self.num_slices * 10:
            latency_idx = slice(4 * self.num_slices, 5 * self.num_slices)
            latencies = state[latency_idx]
            state_risk = float(np.mean(latencies > 0.7))

        risk = 0.3 * extreme_allocation + 0.2 * bw_variance + 0.3 * uncertainty + 0.2 * state_risk
        return float(np.clip(risk, 0, 1))


class SafetyLayer:
    """Orchestrator combining all three safety tiers.
    The SOLE path through which actions reach the environment."""

    def __init__(self, num_slices: int, constraint_bounds: Dict,
                 config: Optional[SafetyConfig] = None):
        self.config = config or SafetyConfig()
        self.num_slices = num_slices

        self.cbf = CBFSafetyFilter(num_slices, constraint_bounds)
        self.lyapunov = LyapunovCertifier()
        self.shield = ProbabilisticShield(num_slices, self.config.shield_confidence)

        self._total_events: deque = deque(maxlen=5000)
        self._step_count = 0

    def filter_action(self, action: np.ndarray, state: np.ndarray,
                      uncertainty: float = 0.0) -> Tuple[np.ndarray, List[SafetyEvent]]:
        self._step_count += 1
        events = []

        # Tier 1: CBF Hard Constraints
        if self.config.cbf_enabled:
            action, cbf_events = self.cbf.filter_action(action, state)
            events.extend(cbf_events)

        # Tier 3: Probabilistic Shielding (before execution)
        if self.config.shield_enabled:
            action, shielded, shield_event = self.shield.shield_action(action, state, uncertainty)
            if shield_event:
                events.append(shield_event)

        self._total_events.extend(events)
        return action, events

    def certify_policy_update(self, states, actions, prev_states, prev_actions) -> Tuple[bool, float]:
        if not self.config.lyapunov_enabled:
            return True, 0.0
        return self.lyapunov.certify_update(states, actions, prev_states, prev_actions)

    def get_safety_stats(self) -> Dict:
        return {
            "total_events": len(self._total_events),
            "shield_activations": self.shield._shield_activations,
            "lyapunov_stability": self.lyapunov.get_stability_score(),
            "lyapunov_value": self.lyapunov._lyapunov_value,
            "step_count": self._step_count,
            "recent_events": [
                {"tier": e.tier, "type": e.constraint_type, "severity": e.severity, "details": e.details}
                for e in self._total_events[-10:]
            ],
        }

    def add_constraint(self, constraint: Dict):
        self.cbf.add_runtime_constraint(constraint)

    def get_recent_events(self, n: int = 20) -> List[Dict]:
        return [
            {"tier": e.tier, "type": e.constraint_type, "severity": e.severity,
             "details": e.details, "original": e.original_action, "corrected": e.corrected_action}
            for e in self._total_events[-n:]
        ]
