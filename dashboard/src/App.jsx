import { useState, useEffect, useRef, useCallback } from 'react';

const API_BASE = '/api';

function useWebSocket() {
    const [data, setData] = useState(null);
    const [connected, setConnected] = useState(false);
    const wsRef = useRef(null);
    const reconnectRef = useRef(null);

    const connect = useCallback(() => {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

        ws.onopen = () => {
            setConnected(true);
            if (reconnectRef.current) clearTimeout(reconnectRef.current);
        };

        ws.onmessage = (event) => {
            try {
                const parsed = JSON.parse(event.data);
                setData(parsed);
            } catch (e) { /* ignore */ }
        };

        ws.onclose = () => {
            setConnected(false);
            reconnectRef.current = setTimeout(connect, 3000);
        };

        ws.onerror = () => ws.close();
        wsRef.current = ws;
    }, []);

    useEffect(() => {
        connect();
        return () => {
            if (wsRef.current) wsRef.current.close();
            if (reconnectRef.current) clearTimeout(reconnectRef.current);
        };
    }, [connect]);

    return { data, connected };
}

async function apiCall(endpoint, method = 'GET', body = null) {
    const opts = { method, headers: { 'Content-Type': 'application/json' } };
    if (body) opts.body = JSON.stringify(body);
    const res = await fetch(`${API_BASE}${endpoint}`, opts);
    return res.json();
}

/* ===== Trust Gauge ===== */
function TrustGauge({ trustScore, autonomyLevel, components }) {
    const getClass = (score) => score >= 0.75 ? 'high' : score >= 0.5 ? 'medium' : 'low';
    const componentLabels = {
        stability: '⚖️ Stability',
        epistemic_confidence: '🧠 Confidence',
        explanation_consistency: '📊 Consistency',
        historical_safety: '🛡️ Safety Hist.',
        reward_integrity: '💎 Reward Int.',
    };

    return (
        <div className="card">
            <div className="card-title"><span className="icon">🎯</span> Trust Score</div>
            <div className="trust-gauge-container">
                <div className={`trust-score-value ${getClass(trustScore)}`}>
                    {(trustScore * 100).toFixed(1)}
                </div>
                <div className={`autonomy-badge ${autonomyLevel}`}>
                    {autonomyLevel === 'FULL' ? '🟢' : autonomyLevel === 'ADVISORY' ? '🟡' : '🔴'}
                    {autonomyLevel} Autonomy
                </div>
                <div className="trust-components">
                    {Object.entries(components || {}).map(([key, val]) => (
                        <div className="trust-component" key={key}>
                            <span className="trust-component-label">{componentLabels[key] || key}</span>
                            <div className="trust-component-bar">
                                <div className="trust-component-fill" style={{ width: `${val * 100}%` }} />
                            </div>
                            <span className="trust-component-value">{(val * 100).toFixed(0)}%</span>
                        </div>
                    ))}
                </div>
            </div>
        </div>
    );
}

/* ===== Explanation Panel ===== */
function ExplanationPanel({ explanation }) {
    const [tab, setTab] = useState('shap');
    const tabs = [
        { id: 'shap', label: 'SHAP' },
        { id: 'counterfactual', label: 'What-If' },
        { id: 'risk', label: 'Risk' },
        { id: 'summary', label: 'Summary' },
    ];

    const shap = explanation?.shap || {};
    const cf = explanation?.counterfactual || {};
    const risk = explanation?.risk || {};
    const summary = explanation?.summary || 'No explanation available.';

    return (
        <div className="card">
            <div className="card-title"><span className="icon">🔍</span> Explanations</div>
            <div className="explanation-tabs">
                {tabs.map((t) => (
                    <button key={t.id} className={`tab-btn ${tab === t.id ? 'active' : ''}`}
                        onClick={() => setTab(t.id)}>{t.label}</button>
                ))}
            </div>
            <div className="explanation-content">
                {tab === 'shap' && (
                    <div>
                        {(shap.top_features || []).slice(0, 8).map((f, i) => (
                            <div className="feature-bar" key={i}>
                                <span className="feature-name">{f.name}</span>
                                <div className="feature-bar-track">
                                    <div className={`feature-bar-fill ${f.value >= 0 ? 'positive' : 'negative'}`}
                                        style={{ width: `${Math.min(Math.abs(f.importance) * 200, 100)}%` }} />
                                </div>
                                <span className="feature-value" style={{ color: f.value >= 0 ? 'var(--accent-emerald)' : 'var(--accent-rose)' }}>
                                    {f.value >= 0 ? '+' : ''}{f.value.toFixed(3)}
                                </span>
                            </div>
                        ))}
                    </div>
                )}
                {tab === 'counterfactual' && (
                    <div>
                        {(cf.statements || []).map((s, i) => (
                            <div key={i} className="summary-bubble" style={{ marginBottom: 8, borderLeftColor: 'var(--accent-amber)' }}>{s}</div>
                        ))}
                        {(!cf.statements || cf.statements.length === 0) && <p style={{ color: 'var(--text-muted)' }}>No counterfactuals computed yet.</p>}
                    </div>
                )}
                {tab === 'risk' && (
                    <div className="metrics-grid">
                        <div className="metric-item">
                            <div className="metric-label">VaR (95%)</div>
                            <div className="metric-value">{risk.var_95?.toFixed(3) || '—'}</div>
                        </div>
                        <div className="metric-item">
                            <div className="metric-label">CVaR (95%)</div>
                            <div className="metric-value">{risk.cvar_95?.toFixed(3) || '—'}</div>
                        </div>
                        <div className="metric-item">
                            <div className="metric-label">Risk Level</div>
                            <div className={`metric-value ${risk.risk_level === 'LOW' ? 'positive' : risk.risk_level === 'HIGH' ? 'negative' : 'neutral'}`}>
                                {risk.risk_level || '—'}
                            </div>
                        </div>
                        <div className="metric-item">
                            <div className="metric-label">Mean Reward</div>
                            <div className="metric-value">{risk.mean?.toFixed(3) || '—'}</div>
                        </div>
                    </div>
                )}
                {tab === 'summary' && <div className="summary-bubble">{summary}</div>}
            </div>
        </div>
    );
}

/* ===== Network View ===== */
function NetworkView({ envInfo, onInjectFailure, onClearFailure }) {
    const metrics = envInfo?.slice_metrics || {};
    const sliceNames = ['eMBB-1', 'URLLC-1', 'mMTC-1', 'eMBB-2', 'URLLC-2'];

    return (
        <div className="card">
            <div className="card-title">
                <span className="icon">🌐</span> Network Slices
                <button className="btn btn-ghost" style={{ float: "right", fontSize: "0.8em" }} onClick={onClearFailure}>Clear All Failures</button>
            </div>
            <div className="network-slices">
                {sliceNames.map((name, i) => (
                    <div className="slice-card" key={i}>
                        <div className="slice-name">{name}</div>
                        <div className="slice-metric">Load: <span>{((metrics.traffic_load || [])[i] * 100 || 0).toFixed(0)}%</span></div>
                        <div className="slice-metric">Latency: <span>{((metrics.latency || [])[i] * 200 || 0).toFixed(0)}ms</span></div>
                        <div className="slice-metric">PDR: <span>{((metrics.pdr || [])[i] * 100 || 0).toFixed(1)}%</span></div>
                        <div className="slice-metric">BW: <span>{((metrics.bandwidth_util || [])[i] * 100 || 0).toFixed(0)}%</span></div>
                        <button className="btn btn-danger" style={{ marginTop: "10px", width: "100%", fontSize: "0.8em" }} onClick={() => onInjectFailure(i)}>Inject Failure</button>
                    </div>
                ))}
            </div>
        </div>
    );
}

/* ===== Control Panel ===== */
function ControlPanel({ running, onStart, onStop, onReset, onEmergencyStop, onClearEmergency,
    autonomyLevel, onAutonomyChange, onStep }) {
    return (
        <div className="card">
            <div className="card-title"><span className="icon">🎮</span> Governance Controls</div>

            <div className="control-group">
                <div className="control-group-label">Simulation</div>
                <div className="control-buttons">
                    {!running ? (
                        <button className="btn btn-success" onClick={onStart}>▶ Start</button>
                    ) : (
                        <button className="btn btn-warning" onClick={onStop}>⏸ Pause</button>
                    )}
                    <button className="btn btn-ghost" onClick={onStep}>⏭ Step</button>
                    <button className="btn btn-ghost" onClick={onReset}>↻ Reset</button>
                </div>
            </div>

            <div className="control-group">
                <div className="control-group-label">Autonomy Level</div>
                <div className="autonomy-selector">
                    {['FULL', 'ADVISORY', 'MANUAL'].map((level) => (
                        <button key={level}
                            className={`autonomy-option ${autonomyLevel === level ? 'active' : ''}`}
                            onClick={() => onAutonomyChange(level)}>
                            {level}
                        </button>
                    ))}
                </div>
            </div>

            <div className="control-group">
                <div className="control-group-label">Emergency</div>
                <div className="control-buttons">
                    <button className="btn btn-danger" onClick={onEmergencyStop}>🚨 Emergency Stop</button>
                    <button className="btn btn-ghost" onClick={onClearEmergency}>Clear</button>
                </div>
            </div>
        </div>
    );
}

/* ===== Metrics Overview ===== */
function MetricsOverview({ result }) {
    return (
        <div className="card">
            <div className="card-title"><span className="icon">📈</span> Live Metrics</div>
            <div className="metrics-grid">
                <div className="metric-item">
                    <div className="metric-label">Step</div>
                    <div className="metric-value">{result.step ?? 0}</div>
                </div>
                <div className="metric-item">
                    <div className="metric-label">Total Reward</div>
                    <div className={`metric-value ${(result.total_reward ?? 0) >= 0 ? 'positive' : 'negative'}`}>
                        {(result.total_reward ?? 0).toFixed(2)}
                    </div>
                </div>
                <div className="metric-item">
                    <div className="metric-label">Reward</div>
                    <div className={`metric-value ${(result.reward ?? 0) >= 0 ? 'positive' : 'negative'}`}>
                        {(result.reward ?? 0).toFixed(3)}
                    </div>
                </div>
                <div className="metric-item">
                    <div className="metric-label">Latency</div>
                    <div className="metric-value">{(result.latency_ms ?? 0).toFixed(1)}ms</div>
                </div>
                <div className="metric-item">
                    <div className="metric-label">Uncertainty</div>
                    <div className={`metric-value ${(result.uncertainty ?? 0) > 0.3 ? 'negative' : 'positive'}`}>
                        {(result.uncertainty ?? 0).toFixed(3)}
                    </div>
                </div>
                <div className="metric-item">
                    <div className="metric-label">Safety Events</div>
                    <div className={`metric-value ${(result.safety_events?.length ?? 0) > 0 ? 'negative' : 'positive'}`}>
                        {result.safety_events?.length ?? 0}
                    </div>
                </div>
            </div>
        </div>
    );
}

/* ===== Audit Log ===== */
function AuditLog({ safetyEvents, rewardAlerts }) {
    const allEvents = [
        ...(safetyEvents || []).map(e => ({ ...e, category: 'safety', text: `${e.tier}: ${e.type} (${e.severity})` })),
        ...(rewardAlerts || []).map(a => ({ ...a, category: 'reward', text: a.message || a.type })),
    ].slice(-20).reverse();

    return (
        <div className="card">
            <div className="card-title"><span className="icon">📋</span> Event Log</div>
            <div className="audit-log">
                {allEvents.length === 0 && (
                    <div style={{ textAlign: 'center', color: 'var(--text-muted)', padding: 20 }}>
                        No events yet. Start the simulation.
                    </div>
                )}
                {allEvents.map((e, i) => (
                    <div className="audit-entry" key={i}>
                        <div className={`audit-indicator ${e.category}`} />
                        <span className="audit-text">{e.text}</span>
                    </div>
                ))}
            </div>
        </div>
    );
}

/* ===== Main App ===== */
export default function App() {
    const { data: wsData, connected } = useWebSocket();
    const [result, setResult] = useState({});
    const [running, setRunning] = useState(false);
    const [autonomy, setAutonomy] = useState('ADVISORY');
    const [safetyEvents, setSafetyEvents] = useState([]);
    const [rewardAlerts, setRewardAlerts] = useState([]);

    useEffect(() => {
        if (wsData?.type === 'step' && wsData.data) {
            const d = wsData.data;
            setResult(d);
            setAutonomy(d.autonomy_level || 'ADVISORY');
            if (d.safety_events?.length > 0) {
                setSafetyEvents(prev => [...prev, ...d.safety_events].slice(-50));
            }
            if (d.reward_integrity?.alerts?.length > 0) {
                setRewardAlerts(prev => [...prev, ...d.reward_integrity.alerts].slice(-50));
            }
        } else if (wsData?.type === 'reset') {
            setResult({});
            setSafetyEvents([]);
            setRewardAlerts([]);
        }
    }, [wsData]);

    const handleStart = async () => {
        await apiCall('/simulation/start', 'POST');
        setRunning(true);
    };
    const handleStop = async () => {
        await apiCall('/simulation/stop', 'POST');
        setRunning(false);
    };
    const handleStep = async () => {
        const res = await apiCall('/step', 'POST');
        setResult(res);
    };
    const handleReset = async () => {
        await apiCall('/reset', 'POST');
        setResult({});
        setSafetyEvents([]);
        setRewardAlerts([]);
    };
    const handleEmergencyStop = async () => {
        await apiCall('/emergency-stop', 'POST');
    };
    const handleClearEmergency = async () => {
        await apiCall('/emergency-stop/clear', 'POST');
    };
    const handleAutonomyChange = async (level) => {
        await apiCall('/autonomy', 'POST', { level, operator_id: 'dashboard_user' });
        setAutonomy(level);
    };
    const handleInjectFailure = async (slice_idx) => {
        await apiCall(`/inject-failure/${slice_idx}`, 'POST');
    };
    const handleClearFailure = async () => {
        await apiCall('/clear-failure', 'POST');
    };

    return (
        <div className="dashboard">
            <div className="dashboard-header">
                <div className="logo-section">
                    <div className="logo-icon">T</div>
                    <div className="logo-text">
                        <h1>TRUST-RL++</h1>
                        <span>Human-Governed RL Infrastructure</span>
                    </div>
                </div>
                <div className="header-controls">
                    <div className={`status-badge ${connected ? 'running' : 'stopped'}`}>
                        <div className={`status-dot ${connected ? 'running' : 'stopped'}`} />
                        {connected ? 'Connected' : 'Disconnected'}
                    </div>
                    <div className={`status-badge ${running ? 'running' : 'stopped'}`}>
                        <div className={`status-dot ${running ? 'running' : 'stopped'}`} />
                        {running ? 'Running' : 'Idle'}
                    </div>
                </div>
            </div>

            <TrustGauge
                trustScore={result.trust_score ?? 0.5}
                autonomyLevel={autonomy}
                components={result.trust?.components || {}}
            />

            <MetricsOverview result={result} />

            <ExplanationPanel explanation={result.explanation} />

            <ControlPanel
                running={running}
                onStart={handleStart}
                onStop={handleStop}
                onReset={handleReset}
                onStep={handleStep}
                onEmergencyStop={handleEmergencyStop}
                onClearEmergency={handleClearEmergency}
                autonomyLevel={autonomy}
                onAutonomyChange={handleAutonomyChange}
            />

            <NetworkView
                envInfo={result.env_info}
                onInjectFailure={handleInjectFailure}
                onClearFailure={handleClearFailure}
            />

            <AuditLog safetyEvents={safetyEvents} rewardAlerts={rewardAlerts} />
        </div>
    );
}
