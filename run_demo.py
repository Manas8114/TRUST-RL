"""TRUST-RL++ Demo: Quick training + live dashboard server."""

import sys
import os
import time
import threading
import subprocess
import numpy as np

from trust_rl.core.config import SystemConfig
from trust_rl.core.pipeline import DecisionPipeline
from trust_rl.core.logger import get_logger

logger = get_logger(__name__)


def quick_train(pipeline: DecisionPipeline, steps: int = 5000):
    """Quick training run for demo purposes."""
    print("\n🧠 Quick Training Phase ({} steps)...".format(steps))
    print("─" * 50)

    pipeline.reset()
    episode_reward = 0
    episode_count = 0

    for step in range(1, steps + 1):
        result = pipeline.step()
        episode_reward += result["reward"]

        if result["env_info"].get("step", 0) >= 999:
            episode_count += 1
            if episode_count % 2 == 0:
                print(f"  Episode {episode_count} | "
                      f"Reward: {episode_reward:.2f} | "
                      f"Trust: {result['trust_score']:.3f} | "
                      f"Autonomy: {result['autonomy_level']}")
            episode_reward = 0

        pipeline.train_step()

    print(f"\n✅ Training complete! {episode_count} episodes.")
    print(f"   Final Trust Score: {pipeline.trust.trust_score:.3f}")
    print(f"   Autonomy Level: {pipeline.trust.autonomy_level}")
    print(f"   Safety Events: {pipeline.safety.get_safety_stats()['total_events']}")


def start_server():
    """Start the FastAPI backend."""
    import uvicorn
    uvicorn.run("trust_rl.api.main:app", host="0.0.0.0", port=8000, log_level="warning")


def main():
    print("\n" + "=" * 60)
    print("  ╔════════════════════════════════════════╗")
    print("  ║         TRUST-RL++ Demo                ║")
    print("  ║  Safe · Explainable · Human-Governed   ║")
    print("  ╚════════════════════════════════════════╝")
    print("=" * 60)

    # Phase 1: Quick training
    config = SystemConfig()
    pipeline = DecisionPipeline(config)
    quick_train(pipeline, steps=3000)

    # Phase 2: Start backend server
    print("\n🚀 Starting backend server on port 8000...")
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()
    time.sleep(2)

    print("\n" + "─" * 60)
    print("  ✅ Backend running at http://localhost:8000")
    print("  📖 API docs at http://localhost:8000/docs")
    print("")
    print("  To start the dashboard:")
    print("    cd dashboard && npm install && npm run dev")
    print("")
    print("  Then open http://localhost:5173")
    print("─" * 60)
    print("\n  Press Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down TRUST-RL++ Demo...")


if __name__ == "__main__":
    main()
