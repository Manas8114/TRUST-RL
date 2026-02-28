"""Human-in-the-Loop intervention and governance controls."""

import numpy as np
from typing import Dict, List, Optional
from collections import deque
from datetime import datetime, timezone
from enum import Enum


class InterventionType(Enum):
    APPROVE = "approve"
    REJECT = "reject"
    MODIFY = "modify"
    CONSTRAINT = "constraint"
    EMERGENCY_STOP = "emergency_stop"
    AUTONOMY_CHANGE = "autonomy_change"


class HumanIntervention:
    """Manages human-in-the-loop controls for the RL system."""

    def __init__(self, num_slices: int = 5):
        self.num_slices = num_slices
        self._pending_action: Optional[np.ndarray] = None
        self._pending_state: Optional[np.ndarray] = None
        self._approved = False
        self._emergency_stop = False
        self._intervention_log: deque = deque(maxlen=1000)
        self._custom_constraints: List[Dict] = []
        self._autonomy_override: Optional[str] = None

    def submit_action_for_approval(self, action: np.ndarray, state: np.ndarray,
                                    explanation: Dict, trust_score: float):
        self._pending_action = action.copy()
        self._pending_state = state.copy()
        self._approved = False
        return {
            "pending": True,
            "action": action.tolist(),
            "explanation_summary": explanation.get("summary", ""),
            "trust_score": trust_score,
        }

    def approve_action(self, operator_id: str = "operator") -> Dict:
        self._approved = True
        self._log_intervention(InterventionType.APPROVE, operator_id, {})
        return {"status": "approved", "action": self._pending_action.tolist() if self._pending_action is not None else []}

    def reject_action(self, operator_id: str = "operator") -> Dict:
        self._approved = False
        self._log_intervention(InterventionType.REJECT, operator_id, {})
        action = self._pending_action
        self._pending_action = None
        return {"status": "rejected", "original_action": action.tolist() if action is not None else []}

    def modify_action(self, modified_action: np.ndarray, operator_id: str = "operator") -> Dict:
        original = self._pending_action.copy() if self._pending_action is not None else None
        self._pending_action = modified_action
        self._approved = True
        self._log_intervention(InterventionType.MODIFY, operator_id, {
            "original": original.tolist() if original is not None else [],
            "modified": modified_action.tolist(),
        })
        return {"status": "modified", "action": modified_action.tolist()}

    def add_constraint(self, constraint: Dict, operator_id: str = "operator") -> Dict:
        self._custom_constraints.append(constraint)
        self._log_intervention(InterventionType.CONSTRAINT, operator_id, constraint)
        return {"status": "constraint_added", "constraint": constraint,
                "total_constraints": len(self._custom_constraints)}

    def remove_constraint(self, idx: int) -> Dict:
        if 0 <= idx < len(self._custom_constraints):
            removed = self._custom_constraints.pop(idx)
            return {"status": "removed", "constraint": removed}
        return {"status": "error", "message": "Invalid constraint index"}

    def trigger_emergency_stop(self, operator_id: str = "operator") -> Dict:
        self._emergency_stop = True
        self._log_intervention(InterventionType.EMERGENCY_STOP, operator_id, {})
        return {"status": "emergency_stop_active"}

    def clear_emergency_stop(self, operator_id: str = "operator") -> Dict:
        self._emergency_stop = False
        return {"status": "emergency_stop_cleared"}

    def set_autonomy_override(self, level: str, operator_id: str = "operator") -> Dict:
        self._autonomy_override = level
        self._log_intervention(InterventionType.AUTONOMY_CHANGE, operator_id, {"level": level})
        return {"status": "autonomy_set", "level": level}

    def clear_autonomy_override(self):
        self._autonomy_override = None

    def get_safe_baseline_action(self) -> np.ndarray:
        action = np.ones(self.num_slices * 2) * 0.5
        action[:self.num_slices] = 1.0 / self.num_slices
        return action

    def _log_intervention(self, itype: InterventionType, operator_id: str, details: Dict):
        self._intervention_log.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": itype.value,
            "operator_id": operator_id,
            "details": details,
        })

    @property
    def is_emergency_stopped(self) -> bool:
        return self._emergency_stop

    @property
    def is_action_pending(self) -> bool:
        return self._pending_action is not None and not self._approved

    @property
    def is_action_approved(self) -> bool:
        return self._approved

    @property
    def autonomy_override(self) -> Optional[str]:
        return self._autonomy_override

    @property
    def constraints(self) -> List[Dict]:
        return self._custom_constraints

    def get_intervention_log(self, n: int = 50) -> List[Dict]:
        return self._intervention_log[-n:]

    def get_pending_action(self) -> Optional[np.ndarray]:
        return self._pending_action
