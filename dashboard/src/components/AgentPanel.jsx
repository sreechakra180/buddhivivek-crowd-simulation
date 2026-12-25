import { Users, Info, Activity } from 'lucide-react';

const PROF_COLORS = {
  medical: '#ff6b6b',
  education: '#ffd93d',
  technology: '#4ecdc4',
  media: '#a8e6cf',
  politics: '#c44dff',
  science: '#00d4ff',
  agriculture: '#95e06c',
  law: '#ff9f43',
  arts: '#fd79a8',
  business: '#fdcb6e',
  social: '#b2bec3',
  general: '#b2bec3',
  sports: '#55efc4'
};

const getProfessionCategory = (prof = "") => {
    const p = prof.toLowerCase();
    if (p.includes('doctor') || p.includes('physician') || p.includes('nurse') || p.includes('medical') || p.includes('hospital')) return 'medical';
    if (p.includes('teacher') || p.includes('professor') || p.includes('student') || p.includes('school') || p.includes('education')) return 'education';
    if (p.includes('engineer') || p.includes('software') || p.includes('tech') || p.includes('ai') || p.includes('data')) return 'technology';
    if (p.includes('journalist') || p.includes('media') || p.includes('news') || p.includes('influencer') || p.includes('anchor')) return 'media';
    if (p.includes('politician') || p.includes('analyst') || p.includes('voter') || p.includes('official') || p.includes('civil')) return 'politics';
    if (p.includes('scientist') || p.includes('researcher') || p.includes('physicist') || p.includes('biologist')) return 'science';
    if (p.includes('farmer') || p.includes('agriculture') || p.includes('rural')) return 'agriculture';
    if (p.includes('lawyer') || p.includes('judge') || p.includes('legal')) return 'law';
    if (p.includes('artist') || p.includes('musician') || p.includes('writer') || p.includes('director')) return 'arts';
    if (p.includes('business') || p.includes('entrepreneur') || p.includes('ceo') || p.includes('manager')) return 'business';
    if (p.includes('athlete') || p.includes('fan') || p.includes('coach') || p.includes('sports')) return 'sports';
    if (p.includes('social') || p.includes('volunteer') || p.includes('leader')) return 'social';
    return 'general';
};

export default function AgentPanel({ agents = [], liveState = null }) {
  const activeAgentIds = new Set(liveState?.latest_conversations?.map(c => String(c.agent_id)) || []);
  
  return (
    <div style={{ width: 280, display: 'flex', flexDirection: 'column', height: '100%', background: 'var(--bg-card)', borderLeft: '1px solid var(--border-subtle)' }}>
      <div style={{ padding: '24px 20px', borderBottom: '1px solid var(--border-subtle)' }}>
        <h3 className="mono" style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', gap: 8 }}>
          <Users size={14} /> MINDS ACTIVE
          <span style={{ color: 'var(--accent-primary)' }}>{agents.length}</span>
        </h3>
      </div>

      <div style={{ flex: 1, overflowY: 'auto', padding: '10px 0' }}>
        {agents.map((agent, i) => {
            const cat = getProfessionCategory(agent.profession);
            const color = PROF_COLORS[cat] || PROF_COLORS.general;
            const isActive = activeAgentIds.has(String(agent.id));
            
            return (
                <div 
                    key={agent.id}
                    className="animate-in"
                    style={{ 
                        padding: '12px 20px', 
                        display: 'flex', 
                        flexDirection: 'column', 
                        gap: 4,
                        borderLeft: isActive ? `3px solid ${color}` : '3px solid transparent',
                        background: isActive ? 'rgba(79, 124, 255, 0.05)' : 'transparent',
                        animationDelay: `${i * 10}ms`
                    }}
                >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                        <div style={{ width: 6, height: 6, borderRadius: '50%', background: color }} />
                        <span className="mono" style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-primary)' }}>{agent.name}</span>
                        <span className="mono" style={{ fontSize: '0.65rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>{cat}</span>
                    </div>
                    <div className="mono" style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', fontStyle: 'italic' }}>
                        {agent.initial_stance.slice(0, 50)}...
                    </div>
                    {isActive && (
                        <div style={{ color: 'var(--accent-primary)', fontSize: '0.6rem', marginTop: 4, display: 'flex', alignItems: 'center', gap: 4 }}>
                            <Activity size={10} /> POSTING ROUND {liveState.current_round}
                        </div>
                    )}
                </div>
            );
        })}
      </div>

      {liveState && (
          <div style={{ padding: 20, background: 'var(--bg-deep)', borderTop: '1px solid var(--border-subtle)' }}>
              <div className="mono" style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginBottom: 8 }}>DOMINANT NARRATIVE:</div>
              <div style={{ color: 'var(--accent-primary)', fontSize: '0.8rem', fontWeight: 600 }}>
                {liveState.narrative_clusters_current?.dominant_narrative?.toUpperCase() || 'NEUTRAL'}
              </div>
          </div>
      )}
    </div>
  );
}
