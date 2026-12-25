import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { ArrowRight, Activity, Sparkles, Database, ShieldCheck } from 'lucide-react';

export default function Home() {
  const navigate = useNavigate();
  const [tagline, setTagline] = useState('');
  const [taglineIndex, setTaglineIndex] = useState(0);

  const taglines = [
    "The world's thoughts, simulated.",
    "Every perspective. One screen.",
    "Collective intelligence, made visible.",
    "What would 500 minds say?"
  ];

  useEffect(() => {
    let currentText = taglines[taglineIndex];
    let i = 0;
    const interval = setInterval(() => {
      setTagline(currentText.slice(0, i));
      i++;
      if (i > currentText.length) {
        clearInterval(interval);
        setTimeout(() => {
          setTaglineIndex((prev) => (prev + 1) % taglines.length);
        }, 2000);
      }
    }, 40);
    return () => clearInterval(interval);
  }, [taglineIndex]);

  return (
    <div className="flex-center" style={{ minHeight: '90vh', flexDirection: 'column', textAlign: 'center', background: 'var(--bg-void)' }}>
      {/* Background Hero Visualization (Placeholder for demo) */}
      <div style={{ 
          position: 'absolute', 
          top: '50%', 
          left: '50%', 
          transform: 'translate(-50%, -50%)', 
          width: '100%', 
          height: '100%', 
          opacity: 0.1, 
          zIndex: 0,
          pointerEvents: 'none'
      }}>
          {/* Animated SVG/Canvas or simple CSS here */}
          <div style={{ width: '100%', height: '100%', background: 'radial-gradient(circle, var(--accent-glow) 0%, transparent 70%)' }} />
      </div>

      <div className="animate-in" style={{ zIndex: 1, position: 'relative' }}>
          <h1 className="mono" style={{ fontSize: '4rem', letterSpacing: '12px', fontWeight: 300, color: 'var(--text-primary)', marginBottom: 24 }}>
            BUD<span style={{ color: 'var(--accent-primary)' }}>DHI</span>
          </h1>
          
          <div className="mono" style={{ height: 24, fontSize: '1.1rem', color: 'var(--text-secondary)', marginBottom: 60 }}>
            {tagline}<span style={{ borderLeft: '2px solid var(--accent-primary)', marginLeft: 4, animation: 'breathe 0.5s infinite' }} />
          </div>

          <div style={{ display: 'flex', gap: 24, justifyContent: 'center' }}>
            <button 
                onClick={() => navigate('/new')}
                className="glow"
                style={{
                  padding: '20px 48px',
                  background: 'var(--accent-primary)',
                  border: 'none',
                  borderRadius: 14,
                  color: 'white',
                  fontWeight: 600,
                  fontSize: '1.1rem',
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 12,
                  transition: 'all 0.3s ease',
                }}
            >
              BEGIN SIMULATION <ArrowRight size={20} />
            </button>
          </div>

          {/* Stats Bar */}
          <div className="flex-center" style={{ marginTop: 80, gap: 40 }}>
              <div className="animate-in" style={{ animationDelay: '100ms' }}>
                  <div className="mono" style={{ fontSize: '1.5rem', color: 'var(--text-primary)', fontWeight: 600 }}>12</div>
                  <div className="mono" style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>SIMULATIONS RUN</div>
              </div>
              <div className="animate-in" style={{ animationDelay: '200ms' }}>
                  <div className="mono" style={{ fontSize: '1.5rem', color: 'var(--text-primary)', fontWeight: 600 }}>4,847</div>
                  <div className="mono" style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>AGENTS DEPLOYED</div>
              </div>
              <div className="animate-in" style={{ animationDelay: '300ms' }}>
                  <div className="mono" style={{ fontSize: '1.5rem', color: 'var(--text-primary)', fontWeight: 600 }}>3</div>
                  <div className="mono" style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>DOMAINS</div>
              </div>
              <div className="animate-in" style={{ animationDelay: '400ms' }}>
                  <div className="mono" style={{ fontSize: '1.5rem', color: 'var(--text-primary)', fontWeight: 600 }}>89%</div>
                  <div className="mono" style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>AVG ACCURACY</div>
              </div>
          </div>
      </div>
    </div>
  );
}
