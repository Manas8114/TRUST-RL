"""Pydantic models for all API request/response types."""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "1.0.0"
    uptime_seconds: float = 0.0


class SystemStateResponse(BaseModel):
    step: int
    total_reward: float
    trust_score: float
    trust_components: Dict[str, float]
    autonomy_level: str
    safety_stats: Dict[str, Any]
    reward_anomaly_rate: float
    emergency_stop: bool
    running: bool
    env_info: Dict[str, Any]
    current_state: List[float]


class StepResponse(BaseModel):
    status: str
    step: int
    action: List[float]
    reward: float
    total_reward: float
    uncertainty: float
    trust: Dict[str, Any]
    trust_score: float
    autonomy_level: str
    explanation: Dict[str, Any]
    reward_integrity: Dict[str, Any]
    safety_events: List[Dict[str, str]]
    env_info: Dict[str, Any]
    latency_ms: float


class ActionOverrideRequest(BaseModel):
    action: str = Field(..., description="approve, reject, or modify")
    modified_action: Optional[List[float]] = None
    operator_id: str = "operator"


class ConstraintRequest(BaseModel):
    type: str = Field(..., description="min_bandwidth, max_latency, etc.")
    slice_idx: int = 0
    value: float = 0.0
    operator_id: str = "operator"


class AutonomyRequest(BaseModel):
    level: str = Field(..., description="FULL, ADVISORY, or MANUAL")
    operator_id: str = "operator"


class TrainResponse(BaseModel):
    status: str
    policy_loss: Optional[float] = None
    value_loss: Optional[float] = None
    entropy: Optional[float] = None
    update_count: Optional[int] = None
    lyapunov_certified: Optional[bool] = None
    lyapunov_delta: Optional[float] = None


class TrustHistoryResponse(BaseModel):
    history: List[Dict[str, Any]]


class SafetyEventsResponse(BaseModel):
    events: List[Dict[str, Any]]


class RewardAlertsResponse(BaseModel):
    alerts: List[Dict[str, Any]]


class AuditLogResponse(BaseModel):
    log: List[Dict[str, Any]]
