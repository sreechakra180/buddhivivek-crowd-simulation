import { Trophy, ArrowRight, Activity, TrendingUp, AlertCircle, Quote } from 'lucide-react';

export default function PredictionCard({ report = {}, onScore = null }) {
  if (!report || Object.keys(report).length === 0) return null;

  const confidence = report.confidence || 0.75;
  const confidencePct = Math.round(confidence * 100);
  
  // Dynamic color for confidence
  const getConfidenceColor = () => {
    if (confidence > 0.8) return '#22c55e'; // Green
    if (confidence > 0.5) return '#eab308'; // Yellow
    return '#ef4444'; // Red
  };

  return (
    <div className="animate-in" style={{ 
        position: 'fixed', 
        bottom: 24, 
        left: '50%', 
        transform: 'translateX(-50%)', 
        width: '90%', 
        maxWidth: 1000, 
        zIndex: 100 
    }}>
      <div className="card" style={{ padding: 32, background: 'var(--bg-card)', border: '1px solid var(--border-glow)' }}>
         <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 24 }}>
            <div>
                <div className="mono" style={{ fontSize: '0.7rem', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: 6, marginBottom: 8 }}>
                    <Activity size={14} /> SIMULATION VERDICT
                </div>
                <h2 style={{ fontSize: '1.8rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                    {report.predicted_outcome}
                </h2>
            </div>
            <div style={{ textAlign: 'right' }}>
                <div className="mono" style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginBottom: 4 }}>CONFIDENCE</div>
                <div className="mono" style={{ fontSize: '2rem', fontWeight: 600, color: getConfidenceColor() }}>
                    {confidencePct}%
                </div>
            </div>
         </div>

         {/* Confidence bar */}
         <div style={{ height: 4, background: 'rgba(255,255,255,0.05)', borderRadius: 2, marginBottom: 24, overflow: 'hidden' }}>
            <div style={{ width: `${confidencePct}%`, height: '100%', background: getConfidenceColor(), transition: 'width 1s ease-out' }} />
         </div>

         <div style={{ display: 'grid', gridTemplateColumns: '1.5fr 1fr', gap: 40 }}>
            <div>
                <div className="mono" style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginBottom: 16 }}>KEY NARRATIVES:</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
                    {report.key_narratives?.map((n, i) => (
                        <div key={i} className="mono" style={{ 
                            padding: '6px 12px', 
                            background: 'rgba(79, 124, 255, 0.1)', 
                            border: '1px solid var(--border-subtle)', 
                            borderRadius: 6,
                            fontSize: '0.75rem',
                            color: 'var(--text-primary)'
                        }}>
                             {n}
                        </div>
                    ))}
                </div>
                
                {report.influence_summary && (
                    <div style={{ marginTop: 24, display: 'flex', gap: 12, alignItems: 'flex-start' }}>
                        <Quote size={20} color="var(--accent-primary)" style={{ opacity: 0.5 }} />
                        <p className="mono" style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                            {report.influence_summary}
                        </p>
                    </div>
                )}
            </div>

            <div style={{ borderLeft: '1px solid var(--border-subtle)', paddingLeft: 40 }}>
                <div className="mono" style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginBottom: 16 }}>DISSENTING VIEWS:</div>
                <div style={{ marginBottom: 24 }}>
                    <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                        ↳ minority view: <span style={{ color: 'var(--text-secondary)' }}>{report.dissenting_view || "No significant dissent detected."}</span>
                    </p>
                </div>

                {onScore && (
                    <button 
                         onClick={onScore}
                        className="mono"
                        style={{ 
                            width: '100%', 
                            padding: '12px', 
                            background: 'transparent', 
                            border: '1px solid var(--border-glow)', 
                            color: 'var(--accent-primary)',
                            borderRadius: 6,
                            fontSize: '0.75rem',
                            cursor: 'pointer',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            gap: 8,
                            transition: 'all 0.2s',
                            opacity: 0,
                            animation: 'fade-in-up 0.5s 3s forwards'
                        }}
                    >
                        <Trophy size={14} /> SCORE THIS PREDICTION
                    </button>
                )}
            </div>
         </div>
      </div>
    </div>
  );
}
