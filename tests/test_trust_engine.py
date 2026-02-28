import pytest
from trust_rl.trust.trust_engine import TrustScoreEngine
from trust_rl.core.config import TrustConfig

def test_trust_score_initialization():
    config = TrustConfig()
    engine = TrustScoreEngine(config)
    assert engine.trust_score == 0.5 # Initially 0.5 before updates
    assert engine.autonomy_level == "ADVISORY" # Defaults to ADVISORY

def test_trust_score_update_perfect_conditions():
    config = TrustConfig()
    engine = TrustScoreEngine(config)
    
    # Simulate perfect behavior
    result = engine.update(
        kl_divergence=0.01,
        epistemic_uncertainty=0.05,
        shap_ranks=[0, 1, 2],
        constraint_satisfied=True,
        reward_anomaly_score=0.0
    )
    
    assert 0.0 <= engine.trust_score <= 1.0
    assert result["trust_score"] > 0.5 # Should go up significantly
    
    # After multiple good updates, autonomy should upgrade
    for _ in range(150):
        engine.update(
            kl_divergence=0.01,
            epistemic_uncertainty=0.05,
            shap_ranks=[0, 1, 2],
            constraint_satisfied=True,
            reward_anomaly_score=0.0
        )
        
    assert engine.autonomy_level == "FULL"

def test_trust_score_penalty_on_violation():
    config = TrustConfig()
    engine = TrustScoreEngine(config)
    
    # Establish baseline trust
    for _ in range(150):
        engine.update(0.01, 0.05, [0, 1, 2], True, 0.0)
    
    assert engine.trust_score > 0.8
    score_before = engine.trust_score
    
    # Simulate constraint violations over time to drop score
    for _ in range(150):
        engine.update(
            kl_divergence=0.5,
            epistemic_uncertainty=0.8,
            shap_ranks=[5, 6, 7], # Unexpected features
            constraint_satisfied=False, # VIOLATION
            reward_anomaly_score=0.9
        )
    
    assert engine.trust_score < score_before
    # Based on _update_autonomy_level, dropping from FULL requires multiple steps.
    # The drop will first bring it to ADVISORY, passing tau_low transitions it to MANUAL.
    assert engine.autonomy_level in ["ADVISORY", "MANUAL"] # Should downgrade
