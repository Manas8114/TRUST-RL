"""Training script for TRUST-RL++ agents."""

import sys
import time
import numpy as np
from trust_rl.core.config import SystemConfig
from trust_rl.core.pipeline import DecisionPipeline
from trust_rl.core.logger import get_logger

logger = get_logger(__name__)


def train(total_steps: int = 50000, log_interval: int = 1000):
    config = SystemConfig()
    config.training.total_timesteps = total_steps
    pipeline = DecisionPipeline(config)

    print("\n" + "=" * 60)
    print("  TRUST-RL++ Training")
    print("=" * 60)
    print(f"  Total Steps:    {total_steps}")
    print(f"  Algorithm:      {config.training.algorithm}")
    print(f"  Network Slices: {config.network.num_slices}")
    print(f"  Safety:         CBF={config.safety.cbf_enabled}, "
          f"Lyapunov={config.safety.lyapunov_enabled}, "
          f"Shield={config.safety.shield_enabled}")
    print("=" * 60 + "\n")

    pipeline.reset()
    t_start = time.time()
    episode_rewards = []
    episode_reward = 0.0
    best_avg_reward = -float("inf")

    for step in range(1, total_steps + 1):
        result = pipeline.step()
        episode_reward += result["reward"]

        if result["env_info"].get("step", 0) >= 999 or step == total_steps:
            episode_rewards.append(episode_reward)
            episode_reward = 0.0

        train_info = pipeline.train_step()
        if train_info and step % log_interval == 0:
            elapsed = time.time() - t_start
            avg_reward = np.mean(episode_rewards[-10:]) if episode_rewards else 0.0
            trust_score = result.get("trust_score", 0.0)
            violations = result["env_info"].get("total_violations", 0)

            print(f"  Step {step:>6d}/{total_steps} | "
                  f"Avg Reward: {avg_reward:>8.2f} | "
                  f"Trust: {trust_score:.3f} | "
                  f"Violations: {violations} | "
                  f"P.Loss: {train_info['policy_loss']:.4f} | "
                  f"V.Loss: {train_info['value_loss']:.4f} | "
                  f"Lyap: {'✓' if train_info.get('lyapunov_certified', True) else '✗'} | "
                  f"Time: {elapsed:.0f}s")

            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                pipeline.agent.save("best_model.pt")

    elapsed = time.time() - t_start
    print("\n" + "=" * 60)
    print(f"  Training Complete!")
    print(f"  Total Time:       {elapsed:.1f}s")
    print(f"  Best Avg Reward:  {best_avg_reward:.2f}")
    print(f"  Final Trust:      {pipeline.trust.trust_score:.3f}")
    print(f"  Safety Events:    {pipeline.safety.get_safety_stats()['total_events']}")
    print(f"  Anomaly Rate:     {pipeline.reward_monitor.get_anomaly_rate():.4f}")
    print("=" * 60 + "\n")

    pipeline.agent.save("final_model.pt")
    return pipeline


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
    train(total_steps=steps)
