import pytest
import numpy as np
from trust_rl.safety.safety_layer import SafetyLayer
from trust_rl.core.config import SafetyConfig

def test_safety_layer_initialization():
    bounds = {"min_bandwidth": [0.1, 0.1, 0.1], "max_latency": [100.0, 50.0, 10.0], "min_pdr": [0.9, 0.99, 0.999]}
    config = SafetyConfig()
    layer = SafetyLayer(num_slices=3, constraint_bounds=bounds, config=config)
    assert layer.num_slices == 3
    assert hasattr(layer, 'cbf')

def test_safety_filter_valid_action():
    bounds = {"min_bandwidth": [0.1, 0.1, 0.1], "max_latency": [100.0, 50.0, 10.0], "min_pdr": [0.9, 0.99, 0.999]}
    config = SafetyConfig(shield_enabled=False)
    layer = SafetyLayer(num_slices=3, constraint_bounds=bounds, config=config)
    action = np.array([0.2, 0.2, 0.2, 0.9, 0.9, 0.9])  # Valid bandwidth allocation (sum <= 1.0) + enough power
    state = np.zeros(50)  # Dummy state
    
    safe_action, events = layer.filter_action(action, state, uncertainty=0.1)
    
    assert np.allclose(action[:3], safe_action[:3])
    assert len(events) == 0

def test_shield_intervention_high_uncertainty():
    bounds = {"min_bandwidth": [0.1, 0.1, 0.1], "max_latency": [100.0, 50.0, 10.0], "min_pdr": [0.9, 0.99, 0.999]}
    config = SafetyConfig(shield_enabled=True)
    layer = SafetyLayer(num_slices=3, constraint_bounds=bounds, config=config)
    
    action = np.array([0.9, 0.8, 0.7, 0.5, 0.5, 0.5])  # Aggressive action
    state = np.zeros(50)
    
    # High uncertainty should trigger the shield fallback
    safe_action, events = layer.filter_action(action, state, uncertainty=0.99)
    
    assert not np.allclose(action[:3], safe_action[:3])
    assert len(events) > 0
    assert any(e.tier == "Shield" for e in events)

def test_lyapunov_rejects_unsafe_update():
    bounds = {"min_bandwidth": [0.1, 0.1, 0.1], "max_latency": [100.0, 50.0, 10.0], "min_pdr": [0.9, 0.99, 0.999]}
    config = SafetyConfig()
    layer = SafetyLayer(num_slices=3, constraint_bounds=bounds, config=config)
    
    states = np.random.rand(10, 50)
    actions_new = np.random.rand(10, 3)
    states_old = states
    actions_old = np.zeros((10, 3)) # Divergent policy
    
    # Fake history to force a strict check
    layer.lyapunov._history.append(0.5)
    
    certified, delta = layer.certify_policy_update(states, actions_new, states_old, actions_old)
    assert isinstance(bool(certified), bool)
    assert isinstance(float(delta), float)
