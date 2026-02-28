"""PPO Agent with Actor-Critic architecture for network optimization."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from typing import Tuple, Dict, List, Optional


class ActorNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: List[int] = None):
        super().__init__()
        hidden_sizes = hidden_sizes or [256, 128, 64]

        layers = []
        prev_size = state_dim
        for h in hidden_sizes:
            layers.extend([nn.Linear(prev_size, h), nn.LayerNorm(h), nn.ReLU()])
            prev_size = h

        self.backbone = nn.Sequential(*layers)
        self.mean_head = nn.Linear(prev_size, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim) - 0.5)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(state)
        mean = torch.sigmoid(self.mean_head(features))
        std = torch.exp(torch.clamp(self.log_std, -5, 2))
        return mean, std

    def get_action(self, state: torch.Tensor, deterministic: bool = False):
        mean, std = self.forward(state)
        if deterministic:
            return mean, None, mean
        dist = Normal(mean, std)
        action = dist.sample()
        action = torch.clamp(action, 0.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, mean


class CriticNetwork(nn.Module):
    def __init__(self, state_dim: int, hidden_sizes: List[int] = None):
        super().__init__()
        hidden_sizes = hidden_sizes or [256, 128, 64]

        layers = []
        prev_size = state_dim
        for h in hidden_sizes:
            layers.extend([nn.Linear(prev_size, h), nn.LayerNorm(h), nn.ReLU()])
            prev_size = h

        self.backbone = nn.Sequential(*layers)
        self.value_head = nn.Linear(prev_size, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.backbone(state)).squeeze(-1)


class PPOAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = None,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coeff: float = 0.01,
        value_loss_coeff: float = 0.5,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coeff = entropy_coeff
        self.value_loss_coeff = value_loss_coeff
        self.max_grad_norm = max_grad_norm
        self.action_dim = action_dim
        self.state_dim = state_dim

        self.actor = ActorNetwork(state_dim, action_dim, hidden_sizes).to(self.device)
        self.critic = CriticNetwork(state_dim, hidden_sizes).to(self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

        self._update_count = 0
        self._previous_policy_params = None

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, Optional[float], np.ndarray]:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, log_prob, mean = self.actor.get_action(state_t, deterministic)
        action_np = action.cpu().numpy().flatten()
        log_prob_val = log_prob.item() if log_prob is not None else None
        mean_np = mean.cpu().numpy().flatten()
        return action_np, log_prob_val, mean_np

    def get_value(self, state: np.ndarray) -> float:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            value = self.critic(state_t)
        return value.item()

    def compute_gae(self, rewards, values, dones, next_value):
        advantages = np.zeros_like(rewards)
        returns = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_val = next_value if t == len(rewards) - 1 else values[t + 1]
            next_done = 0.0 if t == len(rewards) - 1 else dones[t + 1]
            delta = rewards[t] + self.gamma * next_val * (1 - next_done) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - next_done) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]
        return advantages, returns

    def update(self, rollout: Dict, epochs: int = 10, batch_size: int = 64) -> Dict:
        self._save_previous_policy()

        states = torch.FloatTensor(rollout["states"]).to(self.device)
        actions = torch.FloatTensor(rollout["actions"]).to(self.device)
        old_log_probs = torch.FloatTensor(rollout["log_probs"]).to(self.device)
        advantages = torch.FloatTensor(rollout["advantages"]).to(self.device)
        returns = torch.FloatTensor(rollout["returns"]).to(self.device)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        n_updates = 0

        for _ in range(epochs):
            indices = torch.randperm(len(states))
            for start in range(0, len(states), batch_size):
                end = min(start + batch_size, len(states))
                idx = indices[start:end]

                b_states = states[idx]
                b_actions = actions[idx]
                b_old_log_probs = old_log_probs[idx]
                b_advantages = advantages[idx]
                b_returns = returns[idx]

                mean, std = self.actor(b_states)
                dist = Normal(mean, std)
                new_log_probs = dist.log_prob(b_actions).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(new_log_probs - b_old_log_probs)
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                values = self.critic(b_states)
                value_loss = F.mse_loss(values, b_returns)

                actor_loss = policy_loss - self.entropy_coeff * entropy
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                n_updates += 1

        self._update_count += 1

        return {
            "policy_loss": total_policy_loss / max(n_updates, 1),
            "value_loss": total_value_loss / max(n_updates, 1),
            "entropy": total_entropy / max(n_updates, 1),
            "update_count": self._update_count,
        }

    def _save_previous_policy(self):
        self._previous_policy_params = {
            k: v.clone().detach() for k, v in self.actor.state_dict().items()
        }

    def get_policy_kl_divergence(self) -> float:
        if self._previous_policy_params is None:
            return 0.0
        kl = 0.0
        current = self.actor.state_dict()
        for key in current:
            diff = (current[key] - self._previous_policy_params[key]).float()
            kl += diff.pow(2).sum().item()
        return np.sqrt(kl)

    def get_action_uncertainty(self, state: np.ndarray, n_samples: int = 20) -> Tuple[np.ndarray, float]:
        """MC Dropout-style uncertainty via multiple stochastic forward passes."""
        self.actor.train()
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        actions = []
        for _ in range(n_samples):
            with torch.no_grad():
                mean, std = self.actor(state_t)
                dist = Normal(mean, std)
                a = dist.sample()
                actions.append(a.cpu().numpy().flatten())
        self.actor.eval()
        actions_arr = np.array(actions)
        epistemic_std = float(np.mean(np.std(actions_arr, axis=0)))
        mean_action = np.mean(actions_arr, axis=0)
        return mean_action, epistemic_std

    def save(self, path: str):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "update_count": self._update_count,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
        self._update_count = ckpt.get("update_count", 0)
