"""Main decision pipeline: State → RL → Safety → Explain → Trust → Execute."""

import os
import time
import numpy as np
from typing import Dict, Optional, Any, Tuple

from trust_rl.core.config import SystemConfig
from trust_rl.core.logger import get_logger, generate_correlation_id
from trust_rl.environment.network_env import NetworkSliceEnv
from trust_rl.agent.ppo_agent import PPOAgent
from trust_rl.safety.safety_layer import SafetyLayer
from trust_rl.explainability.explainability_engine import ExplainabilityEngine
from trust_rl.trust.trust_engine import TrustScoreEngine
from trust_rl.reward_monitor.reward_monitor import RewardIntegrityMonitor
from trust_rl.hitl.intervention import HumanIntervention


logger = get_logger(__name__)


class DecisionPipeline:
    """Orchestrates the full TRUST-RL++ decision cycle.

    Flow: observe → infer → safety_filter → explain → trust → execute
    Target: sub-100ms total latency.
    """

    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()
        self._step_count = 0
        self._total_reward = 0.0

        self.env = NetworkSliceEnv(self.config.network)
        state_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.shape[0]
        num_slices = self.config.network.num_slices

        self.agent = PPOAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_sizes=self.config.training.hidden_sizes,
            lr_actor=self.config.training.lr_actor,
            lr_critic=self.config.training.lr_critic,
            gamma=self.config.training.gamma,
            gae_lambda=self.config.training.gae_lambda,
            clip_epsilon=self.config.training.clip_epsilon,
            entropy_coeff=self.config.training.entropy_coeff,
            value_loss_coeff=self.config.training.value_loss_coeff,
            max_grad_norm=self.config.training.max_grad_norm,
            device=self.config.training.device,
        )

        self.checkpoint_path = "checkpoints/policy.pt"
        if os.path.exists(self.checkpoint_path):
            try:
                self.agent.load(self.checkpoint_path)
                logger.info(f"Loaded pre-trained weights from {self.checkpoint_path}")
            except Exception as e:
                logger.error(f"Failed to load checkpoint: {e}")

        # Reward smoothing for visualization
        self._smoothed_reward = 0.0
        self._reward_alpha = 0.1  # EWMA factor

        constraint_bounds = self.env.get_constraint_bounds()
        self.safety = SafetyLayer(num_slices, constraint_bounds, self.config.safety)
        self.explainer = ExplainabilityEngine(num_slices, self.config.explainability)
        self.trust = TrustScoreEngine(self.config.trust)
        self.reward_monitor = RewardIntegrityMonitor()
        self.hitl = HumanIntervention(num_slices)

        self._current_state = None
        self._last_action = None
        self._last_reward = 0.0
        self._last_info = {}
        self._running = False
        self._rollout_buffer = {
            "states": [], "actions": [], "log_probs": [],
            "rewards": [], "values": [], "dones": [],
        }

    def reset(self) -> Dict:
        self._current_state, info = self.env.reset()
        self._step_count = 0
        self._total_reward = 0.0
        self._running = True
        self._rollout_buffer = {
            "states": [], "actions": [], "log_probs": [],
            "rewards": [], "values": [], "dones": [],
        }
        return {"state": self._current_state.tolist(), "info": info}

    def step(self) -> Dict:
        """Execute one full decision cycle."""
        t_start = time.time()
        cid = generate_correlation_id()

        if self._current_state is None:
            self.reset()

        if self.hitl.is_emergency_stopped:
            action = self.hitl.get_safe_baseline_action()
            state, reward, done, truncated, info = self.env.step(action)
            self._current_state = state
            return self._build_result(action, reward, info, 0.0, {}, {}, {}, [], t_start, "EMERGENCY_STOP")

        # 1. RL Inference
        action, log_prob, mean_action = self.agent.select_action(self._current_state)
        value = self.agent.get_value(self._current_state)

        # 2. Uncertainty estimation
        _, epistemic_std = self.agent.get_action_uncertainty(self._current_state, n_samples=10)

        # 3. Safety filtering
        safe_action, safety_events = self.safety.filter_action(action, self._current_state, epistemic_std)

        # 4. HITL check (Advisory mode)
        autonomy = self.hitl.autonomy_override or self.trust.autonomy_level
        if autonomy == "ADVISORY" and self.hitl.is_action_pending:
            if not self.hitl.is_action_approved:
                return self._build_result(
                    safe_action, 0, {}, 0, {}, {}, {},
                    safety_events, t_start, "AWAITING_APPROVAL"
                )
        elif autonomy == "MANUAL":
            self.hitl.submit_action_for_approval(
                safe_action, self._current_state,
                {"summary": "Manual mode - awaiting operator action"}, self.trust.trust_score
            )
            safe_action = self.hitl.get_safe_baseline_action()

        # 5. Execute in environment
        state, reward, done, truncated, info = self.env.step(safe_action)

        # 6. Explainability
        def predict_fn(s):
            a, _, _ = self.agent.select_action(s)
            return a

        explanation = self.explainer.explain_action(
            self._current_state, safe_action, reward, predict_fn
        )

        # 7. Reward integrity
        reward_report = self.reward_monitor.update(
            reward, info.get("reward_components", {}),
        )

        # 8. Trust score update
        kl = self.agent.get_policy_kl_divergence()
        shap_top = explanation.get("shap", {}).get("top_features", [])
        shap_indices = [i for i, _ in enumerate(shap_top[:5])]
        violations = info.get("constraint_violations", 0)

        trust_result = self.trust.update(
            kl_divergence=kl,
            epistemic_uncertainty=epistemic_std,
            shap_ranks=shap_indices,
            constraint_satisfied=(violations == 0),
            reward_anomaly_score=reward_report.get("anomaly_score", 0.0),
        )

        # 9. Store in rollout buffer
        self._rollout_buffer["states"].append(self._current_state)
        self._rollout_buffer["actions"].append(safe_action)
        self._rollout_buffer["log_probs"].append(log_prob if log_prob is not None else 0.0)
        self._rollout_buffer["rewards"].append(reward)
        self._rollout_buffer["values"].append(value)
        self._rollout_buffer["dones"].append(float(done or truncated))

        self._current_state = state
        self._last_action = safe_action
        self._last_reward = reward
        self._last_info = info
        self._step_count += 1
        self._total_reward += reward
        
        # Smoothed reward for charting
        if self._step_count == 1:
            self._smoothed_reward = reward
        else:
            self._smoothed_reward = (self._reward_alpha * reward) + ((1 - self._reward_alpha) * self._smoothed_reward)

        if done or truncated:
            self._current_state, _ = self.env.reset()

        result = self._build_result(
            safe_action, self._smoothed_reward, info, epistemic_std,
            explanation, trust_result, reward_report,
            safety_events, t_start, "OK"
        )

        return result

    def train_step(self) -> Optional[Dict]:
        """Trigger a PPO update if sufficient data collected."""
        if len(self._rollout_buffer["states"]) < self.config.training.rollout_steps:
            return None

        next_value = self.agent.get_value(self._current_state)

        states = np.array(self._rollout_buffer["states"])
        rewards = np.array(self._rollout_buffer["rewards"])
        values = np.array(self._rollout_buffer["values"])
        dones = np.array(self._rollout_buffer["dones"])

        advantages, returns = self.agent.compute_gae(rewards, values, dones, next_value)

        rollout = {
            "states": states,
            "actions": np.array(self._rollout_buffer["actions"]),
            "log_probs": np.array(self._rollout_buffer["log_probs"]),
            "advantages": advantages,
            "returns": returns,
        }

        prev_states = states[:min(100, len(states))]
        prev_actions = np.array(self._rollout_buffer["actions"][:min(100, len(states))])

        update_info = self.agent.update(
            rollout, epochs=self.config.training.epochs_per_update,
            batch_size=self.config.training.batch_size,
        )

        certified, lyap_delta = self.safety.certify_policy_update(
            states[:100], np.array(self._rollout_buffer["actions"][:100]),
            prev_states, prev_actions,
        )

        update_info["lyapunov_certified"] = certified
        update_info["lyapunov_delta"] = lyap_delta

        self._rollout_buffer = {
            "states": [], "actions": [], "log_probs": [],
            "rewards": [], "values": [], "dones": [],
        }

        # Save checkpoint periodically
        if self.agent._update_count % 5 == 0:
            try:
                self.agent.save(self.checkpoint_path)
            except Exception as e:
                logger.error(f"Failed to save checkpoint: {e}")

        return update_info

    def _build_result(self, action, reward, info, uncertainty,
                      explanation, trust_result, reward_report,
                      safety_events, t_start, status) -> Dict:
        elapsed_ms = (time.time() - t_start) * 1000
        return {
            "status": status,
            "step": self._step_count,
            "action": action.tolist() if isinstance(action, np.ndarray) else action,
            "reward": float(reward),
            "total_reward": float(self._total_reward),
            "uncertainty": float(uncertainty),
            "trust": trust_result if isinstance(trust_result, dict) else {},
            "trust_score": self.trust.trust_score,
            "autonomy_level": self.trust.autonomy_level,
            "explanation": explanation if isinstance(explanation, dict) else {},
            "reward_integrity": reward_report if isinstance(reward_report, dict) else {},
            "safety_events": [
                {"tier": e.tier, "type": e.constraint_type, "severity": e.severity}
                for e in safety_events
            ] if safety_events else [],
            "env_info": info if isinstance(info, dict) else {},
            "latency_ms": float(elapsed_ms),
        }

    def get_system_state(self) -> Dict:
        return {
            "step": self._step_count,
            "total_reward": self._total_reward,
            "trust_score": self.trust.trust_score,
            "trust_components": self.trust.components,
            "autonomy_level": self.hitl.autonomy_override or self.trust.autonomy_level,
            "safety_stats": self.safety.get_safety_stats(),
            "reward_anomaly_rate": self.reward_monitor.get_anomaly_rate(),
            "emergency_stop": self.hitl.is_emergency_stopped,
            "running": self._running,
            "env_info": self._last_info,
            "current_state": self._current_state.tolist() if self._current_state is not None else [],
        }

    def get_trust_history(self, n: int = 100) -> list:
        return self.trust.get_history(n)

    def get_safety_events(self, n: int = 20) -> list:
        return self.safety.get_recent_events(n)

    def get_reward_alerts(self, n: int = 20) -> list:
        return self.reward_monitor.get_alerts(n)
