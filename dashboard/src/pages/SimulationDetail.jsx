import { useState, useEffect } from 'react';
import { useParams } from 'react-router-dom';
import { getSimulation, getAgents, scoreSimulation, injectMessage } from '../api/client';
import SimulationGraph from '../components/SimulationGraph';
import AgentPanel from '../components/AgentPanel';
import PredictionCard from '../components/PredictionCard';
import { Activity, Clock, Zap, Target, MessageSquare, Send, X, Loader2 } from 'lucide-react';

export default function SimulationDetail() {
  const { id } = useParams();
  const [sim, setSim] = useState(null);
  const [agents, setAgents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [showInject, setShowInject] = useState(false);
  const [injectMsg, setInjectMsg] = useState('');
  const [injecting, setInjecting] = useState(false);

  const fetchData = async () => {
    try {
      const simRes = await getSimulation(id);
      if (simRes.success) {
        setSim(simRes.data);
      }
      
      const agRes = await getAgents(id);
      if (agRes.success) {
        setAgents(agRes.data.agents || []);
      }
    } catch (e) {
      console.error("Fetch failed", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchData();
    const interval = setInterval(() => {
      if (sim?.status === 'running' || sim?.status === 'pending') {
        fetchData();
      }
    }, 2000); // Poll every 2 seconds for demo feel
    return () => clearInterval(interval);
  }, [id, sim?.status]);

  const handleInject = async () => {
    if (!injectMsg.trim()) return;
    setInjecting(true);
    try {
      await injectMessage({
        simulation_id: id,
        message: injectMsg,
        persona: { name: 'User', profession: 'Observer', emotion_bias: 'neutral' }
      });
      setInjectMsg('');
      setShowInject(false);
      fetchData();
    } catch (e) {
      console.error("Injection failed", e);
    } finally {
      setInjecting(false);
    }
  };

  if (loading && !sim) {
    return (
      <div className="flex-center" style={{ height: '80vh', flexDirection: 'column', gap: 16 }}>
        <Loader2 className="animate-spin" size={40} color="var(--accent-primary)" />
        <div className="mono" style={{ color: 'var(--text-muted)' }}>INITIALIZING NEURAL LINKS...</div>
      </div>
    );
  }

  if (!sim) return <div className="flex-center" style={{ height: '80vh' }}>Simulation Not Found</div>;

  const liveState = sim.live_state || null;
  const status = sim.status;
  const analysis = sim.router_analysis || {};

  return (
    <div style={{ background: 'var(--bg-void)', minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* Top Bar Navigation/Stats */}
      <div style={{ 
        height: 60, 
        borderBottom: '1px solid var(--border-subtle)', 
        display: 'flex', 
        alignItems: 'center', 
        justifyContent: 'space-between', 
        padding: '0 24px',
        background: 'rgba(5,5,8,0.8)',
        backdropFilter: 'blur(10px)',
        zIndex: 50
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 20 }}>
          <div className="mono" style={{ color: 'var(--text-primary)', fontWeight: 600, fontSize: '0.9rem' }}>
            {sim.simulation_title || id?.slice(0, 8)}
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <span className="mono" style={{ 
                fontSize: '0.65rem', 
                padding: '2px 8px', 
                background: status === 'running' ? 'rgba(79, 124, 255, 0.15)' : 'rgba(255,255,255,0.05)',
                color: status === 'running' ? 'var(--accent-primary)' : 'var(--text-muted)',
                borderRadius: 4,
                display: 'flex',
                alignItems: 'center',
                gap: 4
            }}>
                {status === 'running' && <div style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--accent-primary)', animation: 'breathe 1s infinite' }} />}
                {status.toUpperCase()}
            </span>
            <span className="mono" style={{ fontSize: '0.65rem', color: 'var(--text-muted)', background: 'rgba(255,255,255,0.05)', padding: '2px 8px', borderRadius: 4 }}>
                {sim.domain.toUpperCase()}
            </span>
          </div>
        </div>

        <div className="flex-center" style={{ gap: 24 }}>
          <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
            <Zap size={12} inline /> {sim.agent_count} AGENTS
          </div>
          <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
            <Clock size={12} inline /> {sim.total_rounds} ROUNDS
          </div>
          {status === 'running' && (
              <button 
                onClick={() => setShowInject(true)}
                className="mono glow"
                style={{ 
                    padding: '8px 16px', 
                    background: 'var(--bg-card)', 
                    border: '1px solid var(--border-glow)', 
                    color: 'var(--accent-primary)', 
                    borderRadius: 6, 
                    fontSize: '0.7rem', 
                    cursor: 'pointer' 
                }}
              >
                  <MessageSquare size={12} inline /> INJECT
              </button>
          )}
        </div>
      </div>

      {/* Main Content Area */}
      <div style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        {/* Left Side: Graph */}
        <div style={{ flex: 1, position: 'relative' }}>
          <SimulationGraph 
            agents={agents} 
            liveState={liveState} 
            width={window.innerWidth - 280} 
            height={window.innerHeight - 60} 
          />
        </div>

        {/* Right Sidebar: Agent Panel */}
        <AgentPanel agents={agents} liveState={liveState} />
      </div>

      {/* Bottom Verdict/Report Card */}
      {status === 'complete' && (
          <PredictionCard report={sim.report} onScore={() => {}} />
      )}

      {/* Injection Overlay */}
      {showInject && (
          <div className="flex-center" style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.8)', zIndex: 1000 }}>
              <div className="card" style={{ width: 400, padding: 32, background: 'var(--bg-card)' }}>
                  <div className="flex-center" style={{ justifyContent: 'space-between', marginBottom: 20 }}>
                      <h3 className="mono" style={{ fontSize: '1rem', color: 'var(--text-primary)' }}>HUMAN INJECTION</h3>
                      <button onClick={() => setShowInject(false)} style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer' }}><X size={20} /></button>
                  </div>
                  <textarea 
                    autoFocus
                    className="mono"
                    style={{ 
                        width: '100%', baseHeight: 120, background: 'var(--bg-void)', border: '1px solid var(--border-subtle)', borderRadius: 12, padding: 16, color: 'var(--text-primary)', outline: 'none', resize: 'none', fontSize: '0.9rem', marginBottom: 20
                    }}
                    placeholder="Enter your message..."
                    value={injectMsg}
                    onChange={(e) => setInjectMsg(e.target.value)}
                  />
                  <button 
                    onClick={handleInject}
                    disabled={injecting}
                    className="mono glow"
                    style={{ width: '100%', padding: '14px', background: 'var(--accent-primary)', color: 'white', borderRadius: 8, border: 'none', fontWeight: 600, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8, cursor: 'pointer' }}
                  >
                    {injecting ? <Loader2 className="animate-spin" size={16} /> : <><Send size={16} /> TRANSMIT</>}
                  </button>
              </div>
          </div>
      )}
    </div>
  );
}
