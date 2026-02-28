import pytest
import numpy as np
from trust_rl.hitl.intervention import HumanIntervention

def test_hitl_initialization():
    hitl = HumanIntervention(num_slices=3)
    assert hitl.autonomy_override is None
    assert not hitl.is_emergency_stopped
    assert not hitl.is_action_pending

def test_submit_and_approve_action():
    hitl = HumanIntervention(num_slices=3)
    action = np.array([0.5, 0.5, 0.5])
    state = np.zeros(50)
    
    hitl.submit_action_for_approval(action, state, {"msg": "test"}, 0.9)
    assert hitl.is_action_pending
    
    res = hitl.approve_action("operator_1")
    assert res["status"] == "approved"
    assert not hitl.is_action_pending

def test_emergency_stop():
    hitl = HumanIntervention(num_slices=3)
    hitl.trigger_emergency_stop()
    assert hitl.is_emergency_stopped
    
    action = hitl.get_safe_baseline_action()
    assert action is not None
    assert len(action) == 6
    
    hitl.clear_emergency_stop()
    assert not hitl.is_emergency_stopped
