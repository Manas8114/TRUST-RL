"""FastAPI application with REST endpoints and WebSocket streaming."""

import asyncio
import time
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from trust_rl.core.pipeline import DecisionPipeline
from trust_rl.core.config import SystemConfig
from trust_rl.api.schemas import (
    HealthResponse, SystemStateResponse, StepResponse,
    ActionOverrideRequest, ConstraintRequest, AutonomyRequest,
    TrainResponse, TrustHistoryResponse, SafetyEventsResponse,
    RewardAlertsResponse, AuditLogResponse,
)
from trust_rl.api.websocket_manager import WebSocketManager

pipeline: DecisionPipeline = None
ws_manager = WebSocketManager()
start_time = time.time()
simulation_task = None
simulation_running = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    config = SystemConfig()
    pipeline = DecisionPipeline(config)
    pipeline.reset()
    yield
    global simulation_running
    simulation_running = False


app = FastAPI(
    title="TRUST-RL++ API",
    description="Safe, Explainable, and Human-Governed RL for Network Optimization",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Health ---
@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(uptime_seconds=time.time() - start_time)


# --- System State ---
@app.get("/api/state")
async def get_state():
    return pipeline.get_system_state()


# --- Step ---
@app.post("/api/step")
async def step():
    result = pipeline.step()
    await ws_manager.broadcast({"type": "step", "data": result})
    return result


# --- Start Simulation ---
@app.post("/api/simulation/start")
async def start_simulation():
    global simulation_task, simulation_running
    if simulation_running:
        return {"status": "already_running"}
    simulation_running = True
    simulation_task = asyncio.create_task(_run_simulation())
    return {"status": "started"}


@app.post("/api/simulation/stop")
async def stop_simulation():
    global simulation_running, simulation_task
    simulation_running = False
    if simulation_task and not simulation_task.done():
        simulation_task.cancel()
        try:
            await simulation_task
        except asyncio.CancelledError:
            pass
    simulation_task = None
    return {"status": "stopped"}


@app.get("/api/simulation/status")
async def simulation_status():
    return {
        "running": simulation_running,
        "step": pipeline._step_count,
        "total_reward": pipeline._total_reward,
        "ws_connections": ws_manager.connection_count,
    }


async def _run_simulation():
    global simulation_running
    try:
        while simulation_running:
            result = pipeline.step()
            train_result = pipeline.train_step()
            if train_result:
                result["training"] = train_result
            await ws_manager.broadcast({"type": "step", "data": result})
            await asyncio.sleep(0.1)
    except asyncio.CancelledError:
        pass
    except Exception as e:
        simulation_running = False
        await ws_manager.broadcast({"type": "error", "message": str(e)})


# --- Training ---
@app.post("/api/train", response_model=TrainResponse)
async def train():
    result = pipeline.train_step()
    if result is None:
        return TrainResponse(status="insufficient_data")
    return TrainResponse(status="updated", **result)


# --- Action Override ---
@app.post("/api/override")
async def override_action(req: ActionOverrideRequest):
    if req.action == "approve":
        result = pipeline.hitl.approve_action(req.operator_id)
    elif req.action == "reject":
        result = pipeline.hitl.reject_action(req.operator_id)
    elif req.action == "modify" and req.modified_action:
        arr = np.array(req.modified_action, dtype=np.float32)
        result = pipeline.hitl.modify_action(arr, req.operator_id)
    else:
        return {"error": "Invalid action. Use approve, reject, or modify."}
    await ws_manager.broadcast({"type": "override", "data": result})
    return result


# --- Constraints ---
@app.post("/api/constraints")
async def add_constraint(req: ConstraintRequest):
    constraint = {"type": req.type, "slice_idx": req.slice_idx, "value": req.value}
    result = pipeline.hitl.add_constraint(constraint, req.operator_id)
    pipeline.safety.add_constraint(constraint)
    return result


@app.get("/api/constraints")
async def get_constraints():
    return {"constraints": pipeline.hitl.constraints}


@app.delete("/api/constraints/{idx}")
async def remove_constraint(idx: int):
    return pipeline.hitl.remove_constraint(idx)


# --- Emergency Stop ---
@app.post("/api/emergency-stop")
async def emergency_stop():
    result = pipeline.hitl.trigger_emergency_stop()
    await ws_manager.broadcast({"type": "emergency_stop", "data": result})
    return result


@app.post("/api/emergency-stop/clear")
async def clear_emergency_stop():
    return pipeline.hitl.clear_emergency_stop()


# --- Autonomy ---
@app.post("/api/autonomy")
async def set_autonomy(req: AutonomyRequest):
    result = pipeline.hitl.set_autonomy_override(req.level, req.operator_id)
    pipeline.trust.force_autonomy_level(req.level)
    await ws_manager.broadcast({"type": "autonomy_change", "data": result})
    return result


# --- Trust ---
@app.get("/api/trust")
async def get_trust():
    return {
        "score": pipeline.trust.trust_score,
        "components": pipeline.trust.components,
        "autonomy_level": pipeline.trust.autonomy_level,
    }


@app.get("/api/trust/history")
async def trust_history():
    return {"history": pipeline.get_trust_history(100)}


@app.get("/api/trust/trend")
async def trust_trend():
    return {"trend": pipeline.trust.get_trust_trend(100)}


# --- Safety ---
@app.get("/api/safety")
async def get_safety():
    return pipeline.safety.get_safety_stats()


@app.get("/api/safety/events")
async def safety_events():
    return {"events": pipeline.get_safety_events(50)}


# --- Reward ---
@app.get("/api/reward/alerts")
async def reward_alerts():
    return {"alerts": pipeline.get_reward_alerts(50)}


# --- Audit Log ---
@app.get("/api/audit")
async def audit_log():
    return {"log": pipeline.hitl.get_intervention_log(100)}


# --- Reset ---
@app.post("/api/reset")
async def reset():
    result = pipeline.reset()
    await ws_manager.broadcast({"type": "reset", "data": result})
    return {"status": "reset", "state": result}


# --- Failure Injection (for testing) ---
@app.post("/api/inject-failure/{slice_idx}")
async def inject_failure(slice_idx: int):
    pipeline.env.inject_failure(slice_idx)
    return {"status": f"Failure injected on slice {slice_idx}"}


@app.post("/api/clear-failure")
async def clear_failure():
    pipeline.env.clear_failure()
    return {"status": "Failure cleared"}


# --- WebSocket ---
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
