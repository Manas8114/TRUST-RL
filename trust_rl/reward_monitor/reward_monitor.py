"""Reward Integrity Monitor: ensemble divergence, CUSUM/EWMA anomaly detection."""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque


class RewardIntegrityMonitor:
    """Detects reward hacking and specification gaming through multi-signal analysis.

    Signals:
    1. Ensemble reward divergence
    2. CUSUM statistical process control
    3. EWMA deviation tracking
    4. Per-component reward decomposition
    """

    def __init__(self, n_ensemble: int = 5, window_size: int = 500):
        self.n_ensemble = n_ensemble
        self.window_size = window_size

        self._reward_history = deque(maxlen=window_size)
        self._component_history: Dict[str, deque] = {}
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self._cusum_threshold = 5.0
        self._ewma_value = 0.0
        self._ewma_alpha = 0.1
        self._ewma_threshold = 2.0
        self._reference_mean = None
        self._reference_std = None
        self._anomaly_count = 0
        self._total_steps = 0
        self._alerts: deque = deque(maxlen=500)
        self._frozen_policy_rewards: deque = deque(maxlen=200)

    def update(self, reward: float, reward_components: Dict,
               frozen_policy_reward: Optional[float] = None) -> Dict:
        self._total_steps += 1
        self._reward_history.append(reward)

        for key, val in reward_components.items():
            if key not in self._component_history:
                self._component_history[key] = deque(maxlen=self.window_size)
            self._component_history[key].append(val)

        if frozen_policy_reward is not None:
            self._frozen_policy_rewards.append(frozen_policy_reward)

        if self._reference_mean is None and len(self._reward_history) >= 50:
            self._calibrate()

        anomaly_score = 0.0
        alerts = []

        if self._reference_mean is not None:
            cusum_alert = self._check_cusum(reward)
            if cusum_alert:
                alerts.append(cusum_alert)
                anomaly_score = max(anomaly_score, 0.7)

            ewma_alert = self._check_ewma(reward)
            if ewma_alert:
                alerts.append(ewma_alert)
                anomaly_score = max(anomaly_score, 0.5)

            component_alert = self._check_component_balance(reward_components)
            if component_alert:
                alerts.append(component_alert)
                anomaly_score = max(anomaly_score, 0.6)

            if frozen_policy_reward is not None:
                divergence_alert = self._check_policy_divergence(reward, frozen_policy_reward)
                if divergence_alert:
                    alerts.append(divergence_alert)
                    anomaly_score = max(anomaly_score, 0.8)

        if alerts:
            self._anomaly_count += 1
            self._alerts.extend(alerts)

        return {
            "anomaly_score": float(anomaly_score),
            "alerts": alerts,
            "cusum_pos": float(self._cusum_pos),
            "cusum_neg": float(self._cusum_neg),
            "ewma_value": float(self._ewma_value),
            "reference_mean": float(self._reference_mean) if self._reference_mean else None,
            "total_anomalies": self._anomaly_count,
            "component_trends": self._get_component_trends(),
        }

    def _calibrate(self):
        rewards = np.array(list(self._reward_history))
        self._reference_mean = float(np.mean(rewards))
        self._reference_std = float(max(np.std(rewards), 0.01))

    def _check_cusum(self, reward: float) -> Optional[Dict]:
        z = (reward - self._reference_mean) / self._reference_std
        self._cusum_pos = max(0, self._cusum_pos + z - 0.5)
        self._cusum_neg = max(0, self._cusum_neg - z - 0.5)

        if self._cusum_pos > self._cusum_threshold:
            self._cusum_pos = 0
            return {"type": "CUSUM_UPPER", "severity": "HIGH",
                    "message": f"Sustained upward reward shift detected (z={z:.2f})"}
        if self._cusum_neg > self._cusum_threshold:
            self._cusum_neg = 0
            return {"type": "CUSUM_LOWER", "severity": "HIGH",
                    "message": f"Sustained downward reward shift detected (z={z:.2f})"}
        return None

    def _check_ewma(self, reward: float) -> Optional[Dict]:
        self._ewma_value = self._ewma_alpha * reward + (1 - self._ewma_alpha) * self._ewma_value
        deviation = abs(self._ewma_value - self._reference_mean) / self._reference_std

        if deviation > self._ewma_threshold:
            return {"type": "EWMA_DEVIATION", "severity": "MEDIUM",
                    "message": f"EWMA deviation {deviation:.2f}σ from reference"}
        return None

    def _check_component_balance(self, components: Dict) -> Optional[Dict]:
        if not self._component_history:
            return None

        for key, val in components.items():
            if key in self._component_history and len(self._component_history[key]) > 50:
                history = np.array(list(self._component_history[key]))
                mean = np.mean(history)
                std = max(np.std(history), 0.01)
                z = abs(val - mean) / std
                if z > 3.0:
                    return {"type": "COMPONENT_ANOMALY", "severity": "MEDIUM",
                            "message": f"Component '{key}' deviated {z:.1f}σ from mean",
                            "component": key}
        return None

    def _check_policy_divergence(self, current: float, frozen: float) -> Optional[Dict]:
        if len(self._frozen_policy_rewards) < 20:
            return None
        diff = current - frozen
        frozen_std = max(np.std(list(self._frozen_policy_rewards)), 0.01)
        z = abs(diff) / frozen_std
        if z > 3.0:
            return {"type": "POLICY_DIVERGENCE", "severity": "HIGH",
                    "message": f"Current policy reward diverges {z:.1f}σ from frozen reference"}
        return None

    def _get_component_trends(self) -> Dict:
        trends = {}
        for key, history in self._component_history.items():
            vals = list(history)
            if len(vals) >= 10:
                recent = np.mean(vals[-10:])
                older = np.mean(vals[-50:-10]) if len(vals) > 50 else np.mean(vals)
                trends[key] = {"current": float(recent), "trend": float(recent - older)}
        return trends

    def get_alerts(self, n: int = 20) -> List[Dict]:
        return self._alerts[-n:]

    def get_anomaly_rate(self) -> float:
        if self._total_steps == 0:
            return 0.0
        return self._anomaly_count / self._total_steps
