# TRUST-RL++

**Safe, Explainable, and Human-Governed Reinforcement Learning Infrastructure for Real-Time Network Optimization**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18+-61dafb.svg)](https://react.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🏛️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     TRUST-RL++ Architecture                       │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌─────────────┐     ┌──────────────┐     ┌──────────────────┐   │
│  │  6G Network  │────▶│  RL Decision │────▶│  3-Tier Safety   │   │
│  │  Environment │     │  Engine (PPO)│     │  Layer           │   │
│  │  (Gymnasium) │     │  MAPPO-CTDE  │     │  CBF│Lyapunov│   │   │
│  └─────────────┘     └──────────────┘     │  Shield          │   │
│         ▲                    │              └───────┬──────────┘   │
│         │                    │                      │              │
│         │              ┌─────▼──────┐         ┌─────▼──────┐      │
│         │              │ Explain.   │         │ Trust Score │      │
│         │              │ Engine     │         │ Engine      │      │
│         │              │ SHAP|CF|   │         │ 5-component │      │
│         │              │ Risk|Tree  │         │ τ(t) = Σwf  │      │
│         │              └────────────┘         └─────┬──────┘      │
│         │                                           │              │
│         │     ┌─────────────┐    ┌──────────────────▼──────┐      │
│         └─────│   Action    │◀───│  HITL Governance Layer  │      │
│               │  Execution  │    │  Approve|Reject|Modify  │      │
│               └─────────────┘    │  Emergency Stop|Override│      │
│                                  └─────────────────────────┘      │
├──────────────────────────────────────────────────────────────────┤
│  ┌──────────────────────────────────────────────────────────┐     │
│  │              FastAPI Backend (REST + WebSocket)           │     │
│  │  /api/state  /api/step  /api/trust  /api/override  /ws   │     │
│  └────────────────────────┬─────────────────────────────────┘     │
│                           │                                       │
│  ┌────────────────────────▼─────────────────────────────────┐     │
│  │           React Dashboard (Vite + Plotly)                 │     │
│  │  Trust Gauge│SHAP Charts│Network View│Controls│Audit Log  │     │
│  └──────────────────────────────────────────────────────────┘     │
└──────────────────────────────────────────────────────────────────┘
```

## ✨ Key Features

| Feature | Description |
|---------|------------|
| **Three-Tier Safety** | CBF hard constraints → Lyapunov certification → Probabilistic shielding |
| **Multi-Granularity XAI** | SHAP attribution, counterfactual what-ifs, sensitivity analysis, risk estimation |
| **Continuous Trust Score** | 5-component τ(t) with hysteresis-stabilized autonomy transitions |
| **Reward Integrity** | CUSUM/EWMA anomaly detection, frozen policy divergence checking |
| **Human-in-the-Loop** | Action approval/rejection, constraint injection, emergency stop |
| **Real-Time Dashboard** | WebSocket-connected React UI with live metrics and governance controls |

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+

### Backend Setup

```bash
# Install Python dependencies
pip install -r requirements.txt

# Start the backend server
python run_server.py
```

### Dashboard Setup

```bash
# Install frontend dependencies
cd dashboard
npm install

# Start the dashboard
npm run dev
```

### Run Training

```bash
# Train the RL agent (default: 50K steps)
python run_training.py

# Specify custom steps
python run_training.py 100000
```

### Run Complete Demo

```bash
python run_demo.py
```

Then open **<http://localhost:5173>** in your browser.

## 📁 Project Structure

```
trust_rl/
├── core/
│   ├── config.py          # Global configuration
│   ├── pipeline.py        # Main decision pipeline
│   └── logger.py          # Structured logging
├── environment/
│   ├── network_env.py     # 6G network Gymnasium env
│   └── traffic_generator.py
├── agent/
│   └── ppo_agent.py       # PPO with Actor-Critic
├── safety/
│   └── safety_layer.py    # CBF + Lyapunov + Shield
├── explainability/
│   └── explainability_engine.py  # SHAP, CF, Risk, Distillation
├── trust/
│   └── trust_engine.py    # 5-component trust score
├── reward_monitor/
│   └── reward_monitor.py  # CUSUM/EWMA anomaly detection
├── hitl/
│   └── intervention.py    # Human governance controls
└── api/
    ├── main.py            # FastAPI backend
    ├── schemas.py          # Pydantic models
    └── websocket_manager.py

dashboard/                  # React + Vite frontend
├── src/
│   ├── App.jsx            # Main dashboard
│   ├── index.css          # Design system
│   └── main.jsx
├── package.json
└── vite.config.js

run_server.py              # Start backend
run_training.py            # Train agents
run_demo.py                # Full demo
```

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|---------|-------------|
| GET | `/health` | Health check |
| GET | `/api/state` | Current system state |
| POST | `/api/step` | Execute one decision cycle |
| POST | `/api/simulation/start` | Start continuous simulation |
| POST | `/api/simulation/stop` | Stop simulation |
| POST | `/api/override` | Approve/reject/modify action |
| POST | `/api/constraints` | Add runtime constraint |
| POST | `/api/emergency-stop` | Trigger emergency stop |
| POST | `/api/autonomy` | Set autonomy level |
| GET | `/api/trust` | Current trust score |
| GET | `/api/trust/history` | Trust score history |
| GET | `/api/safety/events` | Recent safety events |
| GET | `/api/reward/alerts` | Reward integrity alerts |
| GET | `/api/audit` | Intervention audit log |
| WS | `/ws` | Real-time streaming |

## 📐 Trust Score Formulation

```
τ(t) = w₁·f₁(t) + w₂·f₂(t) + w₃·f₃(t) + w₄·f₄(t) + w₅·f₅(t)

where:
  f₁ = Policy stability (KL divergence)     w₁ = 0.20
  f₂ = Epistemic confidence (uncertainty)    w₂ = 0.25
  f₃ = Explanation consistency (SHAP rank)   w₃ = 0.15
  f₄ = Historical safety (EWMA)             w₄ = 0.25
  f₅ = Reward integrity (anomaly score)     w₅ = 0.15
```

**Autonomy Transitions (Hysteresis-Stabilized):**

- `τ > 0.95` → **FULL** autonomy
- `0.60 < τ < 0.85` → **ADVISORY** mode
- `τ < 0.50` → **MANUAL** control

## 🛡️ Safety Guarantees

1. **CBF (Tier 1):** Hard constraints on bandwidth, power, and QoS bounds
2. **Lyapunov (Tier 2):** Policy update rejection if stability degrades
3. **Shield (Tier 3):** Probabilistic risk estimation with safe baseline fallback

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.
