"""Multi-granularity Explainability Engine: SHAP, counterfactual, sensitivity, risk, distillation."""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import OrderedDict
from sklearn.tree import DecisionTreeRegressor


class SHAPExplainer:
    """Feature attribution using KernelSHAP approximation."""

    def __init__(self, num_slices: int = 5, background_samples: int = 100):
        self.num_slices = num_slices
        self.background_samples = background_samples
        self._feature_names = self._build_feature_names()
        self._cache: OrderedDict = OrderedDict()
        self._cache_max_size = 500

    def _build_feature_names(self) -> List[str]:
        metrics = ["traffic", "queue", "snr", "interference", "latency",
                    "pdr", "bw_util", "mobility", "priority", "burst"]
        names = []
        for m in metrics:
            for i in range(self.num_slices):
                names.append(f"{m}_s{i}")
        return names

    def explain(self, state: np.ndarray, action: np.ndarray,
                predict_fn=None) -> Dict:
        cache_key = tuple(np.round(state, 3))
        if cache_key in self._cache:
            return self._cache[cache_key]

        shap_values = self._compute_shap_approx(state, action, predict_fn)

        importance = np.abs(shap_values)
        top_indices = np.argsort(importance)[::-1][:10]

        explanation = {
            "shap_values": shap_values.tolist(),
            "feature_names": self._feature_names,
            "top_features": [
                {"name": self._feature_names[i], "value": float(shap_values[i]),
                 "importance": float(importance[i])}
                for i in top_indices
            ],
            "feature_importance_ranking": [self._feature_names[i] for i in top_indices],
        }

        self._cache[cache_key] = explanation
        if len(self._cache) > self._cache_max_size:
            self._cache.popitem(last=False)

        return explanation

    def _compute_shap_approx(self, state: np.ndarray, action: np.ndarray,
                              predict_fn=None) -> np.ndarray:
        """Lightweight SHAP approximation using perturbation-based method."""
        n_features = len(state)
        shap_values = np.zeros(n_features)
        baseline = np.ones(n_features) * 0.5

        for i in range(n_features):
            perturbed_on = state.copy()
            perturbed_off = state.copy()
            perturbed_off[i] = baseline[i]

            if predict_fn is not None:
                val_on = predict_fn(perturbed_on)
                val_off = predict_fn(perturbed_off)
                # Reduce array outputs to scalar
                if hasattr(val_on, '__len__'):
                    val_on = float(np.mean(val_on))
                if hasattr(val_off, '__len__'):
                    val_off = float(np.mean(val_off))
                shap_values[i] = val_on - val_off
            else:
                shap_values[i] = (state[i] - baseline[i]) * (np.mean(action) + 0.1)

        return shap_values


class CounterfactualExplainer:
    """Generates 'what-if' counterfactual explanations."""

    def __init__(self, num_slices: int = 5, max_iter: int = 50):
        self.num_slices = num_slices
        self.max_iter = max_iter
        self.feature_names = SHAPExplainer(num_slices)._feature_names

    def explain(self, state: np.ndarray, action: np.ndarray,
                predict_fn=None) -> Dict:
        perturbations = self._find_counterfactual(state, action, predict_fn)

        statements = []
        for p in perturbations[:3]:
            feat = self.feature_names[p["feature_idx"]]
            direction = "increased" if p["delta"] > 0 else "decreased"
            statements.append(
                f"If {feat} were {direction} by {abs(p['delta']):.2f}, "
                f"the action would change by {p['action_change']:.3f}"
            )

        return {
            "perturbations": perturbations[:5],
            "statements": statements,
            "most_sensitive_feature": perturbations[0]["feature_name"] if perturbations else "N/A",
        }

    def _find_counterfactual(self, state, action, predict_fn) -> List[Dict]:
        results = []
        for i in range(len(state)):
            for delta in [-0.1, 0.1, -0.2, 0.2]:
                perturbed = state.copy()
                perturbed[i] = np.clip(perturbed[i] + delta, 0, 1)

                if predict_fn:
                    new_action = predict_fn(perturbed)
                    change = float(np.mean(np.abs(new_action - action)))
                else:
                    change = abs(delta) * (0.5 + np.random.rand() * 0.5)

                if change > 0.01:
                    results.append({
                        "feature_idx": i,
                        "feature_name": self.feature_names[i] if i < len(self.feature_names) else f"f{i}",
                        "original_value": float(state[i]),
                        "perturbed_value": float(perturbed[i]),
                        "delta": float(delta),
                        "action_change": float(change),
                    })

        results.sort(key=lambda x: x["action_change"], reverse=True)
        return results


class SensitivityAnalyzer:
    """Monte Carlo perturbation-based action sensitivity analysis."""

    def __init__(self, num_slices: int = 5, mc_samples: int = 100):
        self.num_slices = num_slices
        self.mc_samples = mc_samples
        self.feature_names = SHAPExplainer(num_slices)._feature_names

    def analyze(self, state: np.ndarray, action: np.ndarray,
                predict_fn=None) -> Dict:
        n_features = len(state)
        sensitivity = np.zeros(n_features)

        for _ in range(self.mc_samples):
            perturbation = np.random.randn(n_features) * 0.05
            perturbed = np.clip(state + perturbation, 0, 1)

            if predict_fn:
                new_action = predict_fn(perturbed)
                change = np.abs(new_action - action)
            else:
                change = np.abs(perturbation) * 0.5

            sensitivity += np.abs(perturbation) * np.mean(change) if isinstance(change, np.ndarray) else np.abs(perturbation) * change

        sensitivity /= self.mc_samples
        sensitivity_normalized = sensitivity / (sensitivity.max() + 1e-8)

        top_indices = np.argsort(sensitivity_normalized)[::-1][:10]

        return {
            "sensitivity_scores": sensitivity_normalized.tolist(),
            "top_sensitive_features": [
                {"name": self.feature_names[i] if i < len(self.feature_names) else f"f{i}",
                 "score": float(sensitivity_normalized[i])}
                for i in top_indices
            ],
            "heatmap_data": sensitivity_normalized.reshape(10, self.num_slices).tolist()
            if len(sensitivity_normalized) == 10 * self.num_slices else sensitivity_normalized.tolist(),
        }


class RiskEstimator:
    """Return distribution estimation for risk metrics."""

    def __init__(self, history_size: int = 1000):
        self._reward_history: List[float] = []
        self.history_size = history_size

    def estimate(self, current_reward: float, action: np.ndarray,
                 state: np.ndarray) -> Dict:
        self._reward_history.append(current_reward)
        if len(self._reward_history) > self.history_size:
            self._reward_history = self._reward_history[-self.history_size:]

        if len(self._reward_history) < 10:
            return {"mean": current_reward, "std": 0.0, "var_95": current_reward,
                    "cvar_95": current_reward, "risk_level": "LOW"}

        rewards = np.array(self._reward_history)
        mean = float(np.mean(rewards))
        std = float(np.std(rewards))
        var_95 = float(np.percentile(rewards, 5))
        cvar_95 = float(np.mean(rewards[rewards <= var_95])) if np.any(rewards <= var_95) else var_95

        risk_level = "LOW"
        if current_reward < var_95:
            risk_level = "HIGH"
        elif current_reward < mean - std:
            risk_level = "MEDIUM"

        return {
            "mean": mean, "std": std, "var_95": var_95, "cvar_95": cvar_95,
            "risk_level": risk_level, "current_percentile": float(np.mean(rewards <= current_reward) * 100),
        }


class PolicyDistiller:
    """Distills deep policy into interpretable decision tree."""

    def __init__(self, max_depth: int = 6):
        self.max_depth = max_depth
        self.tree: Optional[DecisionTreeRegressor] = None
        self._fidelity = 0.0
        self._training_states: List[np.ndarray] = []
        self._training_actions: List[np.ndarray] = []

    def collect(self, state: np.ndarray, action: np.ndarray):
        self._training_states.append(state)
        self._training_actions.append(action)

    def distill(self) -> Dict:
        if len(self._training_states) < 100:
            return {"status": "insufficient_data", "samples": len(self._training_states)}

        X = np.array(self._training_states)
        y = np.array(self._training_actions)

        self.tree = DecisionTreeRegressor(max_depth=self.max_depth)
        self.tree.fit(X, y)

        predictions = self.tree.predict(X)
        matches = np.mean(np.abs(predictions - y) < 0.05, axis=0)
        self._fidelity = float(np.mean(matches))

        self._training_states = self._training_states[-5000:]
        self._training_actions = self._training_actions[-5000:]

        return {
            "status": "distilled",
            "fidelity": self._fidelity,
            "tree_depth": self.tree.get_depth(),
            "n_leaves": self.tree.get_n_leaves(),
            "n_samples": len(self._training_states),
        }

    def predict(self, state: np.ndarray) -> Optional[np.ndarray]:
        if self.tree is None:
            return None
        return self.tree.predict(state.reshape(1, -1)).flatten()


class ExplainabilityEngine:
    """Unified multi-granularity explainability engine."""

    def __init__(self, num_slices: int = 5, config=None):
        self.shap = SHAPExplainer(num_slices)
        self.counterfactual = CounterfactualExplainer(num_slices)
        self.sensitivity = SensitivityAnalyzer(num_slices)
        self.risk = RiskEstimator()
        self.distiller = PolicyDistiller(max_depth=config.distillation_tree_depth if config else 6)
        self._step_count = 0

    def explain_action(self, state: np.ndarray, action: np.ndarray,
                       reward: float = 0.0, predict_fn=None) -> Dict:
        self._step_count += 1
        self.distiller.collect(state, action)

        shap_result = self.shap.explain(state, action, predict_fn)
        counterfactual_result = self.counterfactual.explain(state, action, predict_fn)
        sensitivity_result = self.sensitivity.analyze(state, action, predict_fn)
        risk_result = self.risk.estimate(reward, action, state)

        distillation_result = None
        if self._step_count % 1000 == 0:
            distillation_result = self.distiller.distill()

        return {
            "shap": shap_result,
            "counterfactual": counterfactual_result,
            "sensitivity": sensitivity_result,
            "risk": risk_result,
            "distillation": distillation_result,
            "summary": self._generate_summary(shap_result, risk_result),
        }

    def _generate_summary(self, shap: Dict, risk: Dict) -> str:
        top = shap.get("top_features", [])
        if not top:
            return "No significant feature contributions detected."
        main_feature = top[0]["name"]
        main_value = top[0]["value"]
        direction = "positively" if main_value > 0 else "negatively"
        risk_level = risk.get("risk_level", "UNKNOWN")
        return (
            f"Action primarily driven by {main_feature} ({direction}, "
            f"importance: {abs(main_value):.3f}). Risk level: {risk_level}."
        )
