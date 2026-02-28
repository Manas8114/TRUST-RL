"""Traffic generation models for network simulation."""

import numpy as np
from dataclasses import dataclass


@dataclass
class TrafficState:
    arrival_rate: float
    queue_length: float
    packet_size: float
    burst_active: bool = False


class TrafficGenerator:
    def __init__(self, model: str = "poisson", base_rate: float = 50.0, seed: int = 42):
        self.model = model
        self.base_rate = base_rate
        self.rng = np.random.RandomState(seed)
        self._burst_state = False
        self._burst_timer = 0
        self._time_step = 0

    def generate(self, dt_ms: float = 10.0) -> TrafficState:
        self._time_step += 1
        dt_s = dt_ms / 1000.0

        if self.model == "poisson":
            arrivals = self.rng.poisson(self.base_rate * dt_s)
            rate = arrivals / max(dt_s, 1e-6)
        elif self.model == "bursty":
            rate = self._generate_bursty(dt_s)
        elif self.model == "periodic":
            rate = self._generate_periodic(dt_s)
        else:
            rate = self.base_rate

        queue = max(0, rate * dt_s * (1 + 0.1 * self.rng.randn()))
        pkt_size = max(64, 1500 * (0.5 + 0.5 * self.rng.rand()))

        return TrafficState(
            arrival_rate=max(0, rate),
            queue_length=queue,
            packet_size=pkt_size,
            burst_active=self._burst_state,
        )

    def _generate_bursty(self, dt_s: float) -> float:
        if not self._burst_state:
            if self.rng.rand() < 0.05:
                self._burst_state = True
                self._burst_timer = self.rng.randint(10, 50)
            return self.base_rate * 0.3 * (1 + 0.1 * self.rng.randn())
        else:
            self._burst_timer -= 1
            if self._burst_timer <= 0:
                self._burst_state = False
            return self.base_rate * 3.0 * (1 + 0.2 * self.rng.randn())

    def _generate_periodic(self, dt_s: float) -> float:
        period = 100
        phase = (self._time_step % period) / period
        modulation = 0.5 + 0.5 * np.sin(2 * np.pi * phase)
        return self.base_rate * modulation * (1 + 0.05 * self.rng.randn())

    def inject_surge(self, multiplier: float = 5.0, duration_steps: int = 50):
        self._burst_state = True
        self._burst_timer = duration_steps
        self.base_rate *= multiplier
