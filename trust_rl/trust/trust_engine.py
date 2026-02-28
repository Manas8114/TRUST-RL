"""Trust Score Engine: 5-component continuous trust with hysteresis-stabilized autonomy transitions."""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque
from trust_rl.core.config import TrustConfig


class TrustScoreEngine:
    """Computes τ(t) = Σ wᵢ · fᵢ(t) with adaptive autonomy transitions.

    Components:
    f₁: Policy stability (KL divergence)
    f₂: Epistemic confidence (1 - uncertainty)
    f₃: Explanation consistency (SHAP rank stability)
    f₄: Historical safety (EWMA of constraint satisfaction)
    f₅: Reward integrity (1 - anomaly score)
    """

    FULL_AUTONOMY = "FULL"
    ADVISORY = "ADVISORY"
    MANUAL = "MANUAL"

    def __init__(self, config: Optional[TrustConfig] = None):
        self.config = config or TrustConfig()
        self.weights = np.array([
            self.config.w_stability,
            self.config.w_epistemic,
            self.config.w_explanation,
            self.config.w_history,
            self.config.w_reward_integrity,
        ])

        self._trust_score = 0.5
        self._components = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
        self._autonomy_level = self.ADVISORY
        self._history: deque = deque(maxlen=5000)
        self._safety_history = deque(maxlen=10000)
        self._shap_rank_history = deque(maxlen=100)
        self._hysteresis_counter = 0
        self._hysteresis_threshold = 100

        self._kl_normalizer = 1.0
        self._max_uncertainty = 1.0
        self._ewma_safety = 1.0

    def update(self, kl_divergence: float = 0.0, epistemic_uncertainty: float = 0.0,
               shap_ranks: Optional[List[int]] = None, constraint_satisfied: bool = True,
               reward_anomaly_score: float = 0.0) -> Dict:

        f1 = 1.0 - min(1.0, kl_divergence / self._kl_normalizer)
        f2 = 1.0 - min(1.0, epistemic_uncertainty / self._max_uncertainty)
        f3 = self._compute_explanation_consistency(shap_ranks)
        f4 = self._compute_historical_safety(constraint_satisfied)
        f5 = 1.0 - min(1.0, reward_anomaly_score)

        self._components = np.array([f1, f2, f3, f4, f5])
        self._trust_score = float(np.dot(self.weights, self._components))
        self._trust_score = np.clip(self._trust_score, 0.0, 1.0)

        self._update_autonomy_level()

        record = {
            "trust_score": self._trust_score,
            "components": {
                "stability": float(f1),
                "epistemic_confidence": float(f2),
                "explanation_consistency": float(f3),
                "historical_safety": float(f4),
                "reward_integrity": float(f5),
            },
            "autonomy_level": self._autonomy_level,
        }
        self._history.append(record)

        return record

    def _compute_explanation_consistency(self, shap_ranks: Optional[List[int]]) -> float:
        if shap_ranks is None:
            return 0.8

        self._shap_rank_history.append(shap_ranks)

        if len(self._shap_rank_history) < 5:
            return 0.8

        recent = list(self._shap_rank_history)[-10:]
        correlations = []
        for i in range(1, len(recent)):
            min_len = min(len(recent[0]), len(recent[i]))
            if min_len > 0:
                r1 = np.array(recent[0][:min_len], dtype=float)
                r2 = np.array(recent[i][:min_len], dtype=float)
                if np.std(r1) > 0 and np.std(r2) > 0:
                    corr = np.corrcoef(r1, r2)[0, 1]
                    correlations.append(abs(corr))

        return float(np.mean(correlations)) if correlations else 0.8

    def _compute_historical_safety(self, constraint_satisfied: bool) -> float:
        val = 1.0 if constraint_satisfied else 0.0
        alpha = self.config.history_decay
        self._ewma_safety = alpha * self._ewma_safety + (1 - alpha) * val
        return float(self._ewma_safety)

    def _update_autonomy_level(self):
        tau = self._trust_score
        delta = self.config.hysteresis_delta
        tau_high = self.config.tau_high
        tau_low = self.config.tau_low

        if self._autonomy_level == self.FULL_AUTONOMY:
            if tau < tau_high:
                self._hysteresis_counter += 1
                if self._hysteresis_counter > self._hysteresis_threshold:
                    self._autonomy_level = self.ADVISORY
                    self._hysteresis_counter = 0
            else:
                self._hysteresis_counter = 0

        elif self._autonomy_level == self.ADVISORY:
            if tau > tau_high + delta:
                self._hysteresis_counter += 1
                if self._hysteresis_counter > self._hysteresis_threshold:
                    self._autonomy_level = self.FULL_AUTONOMY
                    self._hysteresis_counter = 0
            elif tau < tau_low:
                self._hysteresis_counter += 1
                if self._hysteresis_counter > self._hysteresis_threshold:
                    self._autonomy_level = self.MANUAL
                    self._hysteresis_counter = 0
            else:
                self._hysteresis_counter = 0

        elif self._autonomy_level == self.MANUAL:
            if tau > tau_low + delta:
                self._hysteresis_counter += 1
                if self._hysteresis_counter > self._hysteresis_threshold:
                    self._autonomy_level = self.ADVISORY
                    self._hysteresis_counter = 0
            else:
                self._hysteresis_counter = 0

    @property
    def trust_score(self) -> float:
        return self._trust_score

    @property
    def autonomy_level(self) -> str:
        return self._autonomy_level

    @property
    def components(self) -> Dict:
        names = ["stability", "epistemic_confidence", "explanation_consistency",
                 "historical_safety", "reward_integrity"]
        return dict(zip(names, self._components.tolist()))

    def get_history(self, n: int = 100) -> List[Dict]:
        return self._history[-n:]

    def get_trust_trend(self, n: int = 50) -> List[float]:
        return [h["trust_score"] for h in self._history[-n:]]

    def force_autonomy_level(self, level: str):
        if level in [self.FULL_AUTONOMY, self.ADVISORY, self.MANUAL]:
            self._autonomy_level = level
            self._hysteresis_counter = 0
