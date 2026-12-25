import { useState, useEffect, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { startSimulation, analyzeRouter } from '../api/client';
import { Loader2, Sparkles, Brain, Zap, Target, Info, ArrowRight } from 'lucide-react';
import debounce from 'lodash/debounce';

export default function SimulationForm() {
  const navigate = useNavigate();
  const [document, setDocument] = useState('');
  const [analysis, setAnalysis] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [placeholder, setPlaceholder] = useState('');
  const [error, setError] = useState(null);

  // Typewriter effect for placeholder
  useEffect(() => {
    const text = "Paste any article, question, or scenario. Buddhi will assemble the right minds...";
    let i = 0;
    const interval = setInterval(() => {
      setPlaceholder(text.slice(0, i));
      i++;
      if (i > text.length) clearInterval(interval);
    }, 30);
    return () => clearInterval(interval);
  }, []);

  // Debounced analysis call
  const debouncedAnalyze = useCallback(
    debounce(async (doc) => {
      if (doc.length < 50) {
        setAnalysis(null);
        return;
      }
      setAnalyzing(true);
      try {
        const res = await analyzeRouter({ document: doc });
        if (res.success) {
          setAnalysis(res.data);
        }
      } catch (err) {
        console.error("Analysis failed", err);
      } finally {
        setAnalyzing(false);
      }
    }, 800),
    []
  );

  useEffect(() => {
    debouncedAnalyze(document);
  }, [document, debouncedAnalyze]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (document.length < 50) return;

    setSubmitting(true);
    setError(null);
    try {
      const res = await startSimulation({
        document,
        domain: analysis?.detected_category || 'general',
        agent_count: analysis?.recommended_agent_count || 100,
        rounds: 50 // Default for now
      });
      if (res.success) {
        navigate(`/simulate/${res.data.simulation_id}`);
      }
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to launch simulation');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex-center" style={{ minHeight: '90vh', padding: '40px 20px', flexDirection: 'column' }}>
      {/* Logo Area */}
      <div className="animate-in" style={{ textAlign: 'center', marginBottom: 40 }}>
        <h1 className="mono" style={{ fontSize: '2.5rem', letterSpacing: '8px', fontWeight: 300, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: 16 }}>
          BUD<span style={{ color: 'var(--accent-primary)' }}>DHI</span>
          <span style={{ width: 12, height: 40, background: 'var(--accent-primary)', animation: 'breathe 1s infinite' }} />
        </h1>
        <p className="mono" style={{ color: 'var(--text-secondary)', marginTop: 8, fontSize: '0.9rem', opacity: 0.8 }}>
          Collective intelligence engine — <span style={{ color: 'var(--accent-primary)' }}>thinking...</span>
        </p>
      </div>

      <form onSubmit={handleSubmit} style={{ width: '100%', maxWidth: 800 }}>
        {/* Input area */}
        <div className="card animate-in" style={{ padding: 2, marginBottom: 24, borderColor: document.length > 0 ? 'var(--border-glow)' : 'var(--border-subtle)' }}>
           <textarea
            className="mono"
            style={{
              width: '100%',
              minHeight: 200,
              background: 'var(--bg-void)',
              border: 'none',
              borderRadius: 14,
              padding: 24,
              color: 'var(--text-primary)',
              fontSize: '1rem',
              lineHeight: 1.6,
              outline: 'none',
              resize: 'vertical',
            }}
            placeholder={placeholder}
            value={document}
            onChange={(e) => setDocument(e.target.value)}
          />
        </div>

        {/* Status Bar */}
        {(analyzing || analysis) && (
          <div className="animate-in" style={{ marginBottom: 24 }}>
            <div className="flex-center" style={{ justifyContent: 'space-between', marginBottom: 8, fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              <span className="mono" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <Brain size={14} /> {analyzing ? 'ANALYZING INPUT...' : 'SIMULATION PLAN READY'}
              </span>
              <span className="mono" style={{ color: 'var(--accent-primary)' }}>[GROQ]</span>
            </div>
            
            {analysis && (
              <div className="card" style={{ padding: 24, background: 'var(--bg-deep)' }}>
                <div style={{ marginBottom: 16 }}>
                  <h3 style={{ fontSize: '1.2rem', fontWeight: 600, color: 'var(--text-primary)' }}>"{analysis.simulation_title}"</h3>
                  <div className="flex-center" style={{ justifyContent: 'flex-start', gap: 16, marginTop: 8, fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                    <span className="mono"><Zap size={12} inline /> {analysis.recommended_agent_count} agents</span>
                    <span className="mono"><Target size={12} inline /> {(analysis.expected_controversy || 'Medium').toUpperCase()} controversy</span>
                    <span className="mono" style={{ color: 'var(--accent-primary)' }}>{(analysis.detected_category || 'general').toUpperCase()}</span>
                  </div>
                </div>

                <div style={{ marginBottom: 20 }}>
                  <div className="mono" style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginBottom: 8 }}>ASSEMBLING STAKEHOLDERS:</div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                    {Object.entries(analysis.profession_mix).map(([domain, count], i) => (
                      <div key={domain} className="animate-in" style={{ animationDelay: `${i * 100}ms` }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                          <div style={{ width: 80, height: 4, background: 'rgba(255,255,255,0.05)', borderRadius: 2, overflow: 'hidden' }}>
                            <div style={{ width: `${(count / analysis.recommended_agent_count) * 100}%`, height: '100%', background: 'var(--accent-primary)' }} />
                          </div>
                          <span className="mono" style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>{domain} ({count})</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="flex-center" style={{ justifyContent: 'flex-start', gap: 8, fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  <Info size={14} />
                  <span>{analysis.simulation_rationale}</span>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Error message */}
        {error && (
            <div className="mono" style={{ color: '#ff6b6b', fontSize: '0.8rem', marginBottom: 16, textAlign: 'center' }}>
                Error: {error}
            </div>
        )}

        {/* Submit Button */}
        <button 
          type="submit" 
          disabled={submitting || document.length < 50}
          className="glow"
          style={{
            width: '100%',
            padding: '20px',
            background: document.length >= 50 ? 'var(--accent-primary)' : 'var(--bg-card)',
            border: 'none',
            borderRadius: 14,
            color: 'white',
            fontWeight: 600,
            fontSize: '1rem',
            cursor: document.length >= 50 ? 'pointer' : 'not-allowed',
            transition: 'all 0.3s ease',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 12,
            opacity: document.length >= 50 ? 1 : 0.5,
          }}
        >
          {submitting ? (
            <><Loader2 className="animate-spin" size={20} /> ASSEMBLING MINDS...</>
          ) : (
            <><ArrowRight size={20} /> {document.length < 50 ? 'INPUT TOO SHORT' : 'RUN SIMULATION'}</>
          )}
        </button>
      </form>
    </div>
  );
}
