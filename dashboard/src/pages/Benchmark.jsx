import { useState, useEffect } from 'react';
import { getBenchmark } from '../api/client';
import { Trophy, Target, Zap, Clock, Globe, Loader2, ArrowUpRight } from 'lucide-react';

export default function Benchmark() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [domain, setDomain] = useState('');

  const fetchBenchmark = async (d = '') => {
    setLoading(true);
    try {
      const res = await getBenchmark(d);
      if (res.success) {
        setData(res.data);
      }
    } catch (e) {
      console.error("Benchmark fetch failed", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchBenchmark();
  }, []);

  const handleDomainChange = (newDomain) => {
    setDomain(newDomain);
    fetchBenchmark(newDomain);
  };

  return (
    <div style={{ maxWidth: 1200, margin: '40px auto', padding: '0 20px', minHeight: '80vh' }}>
      <div className="animate-in" style={{ marginBottom: 60, textAlign: 'center' }}>
          <h1 className="mono" style={{ fontSize: '2.5rem', fontWeight: 300, color: 'var(--text-primary)', marginBottom: 12 }}>
            BENCHMARK<span style={{ color: 'var(--accent-primary)' }}>.CORE</span>
          </h1>
          <p className="mono" style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
              Measuring the accuracy of collective intelligence.
          </p>
      </div>

      {/* Domain Filter Bar */}
      <div className="flex-center" style={{ gap: 12, marginBottom: 40, flexWrap: 'wrap' }}>
        {['', 'finance', 'sports', 'politics', 'general'].map((d) => (
            <button 
                key={d}
                onClick={() => handleDomainChange(d)}
                className="mono"
                style={{ 
                    padding: '10px 24px', 
                    background: domain === d ? 'var(--accent-primary)' : 'var(--bg-card)',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 10,
                    color: domain === d ? 'white' : 'var(--text-secondary)',
                    fontSize: '0.75rem',
                    cursor: 'pointer',
                    transition: 'all 0.2s',
                    textTransform: 'uppercase'
                }}
            >
                {d || 'ALL DOMAINS'}
            </button>
        ))}
      </div>

      {loading ? (
          <div className="flex-center" style={{ height: 200, flexDirection: 'column', gap: 16 }}>
              <Loader2 className="animate-spin" size={32} color="var(--accent-primary)" />
              <div className="mono" style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>RETRIEVING LEADERBOARD...</div>
          </div>
      ) : (
          <div className="grid" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(360px, 1fr))', gap: 32 }}>
              {data?.leaderboard?.map((sim, i) => (
                  <div key={sim.simulation_id} className="card animate-in" style={{ padding: 24, animationDelay: `${i * 100}ms` }}>
                      <div className="flex-center" style={{ justifyContent: 'space-between', marginBottom: 20 }}>
                          <div className="mono" style={{ fontSize: '1.2rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                              #{i + 1}
                          </div>
                          <div className="mono" style={{ fontSize: '1.5rem', fontWeight: 600, color: 'var(--accent-primary)' }}>
                              {(sim.accuracy_score * 100).toFixed(0)}%
                          </div>
                      </div>

                      <div style={{ marginBottom: 24 }}>
                        <div className="mono" style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginBottom: 8, display: 'flex', alignItems: 'center', gap: 6 }}>
                             <Target size={12} /> PREDICTED OUTCOME:
                        </div>
                        <div style={{ fontSize: '1rem', color: 'var(--text-primary)', fontWeight: 500, lineHeight: 1.4 }}>
                            {sim.predicted_outcome}
                        </div>
                      </div>

                      <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: 20, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20 }}>
                          <div>
                            <div className="mono" style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginBottom: 4 }}>DOMAIN</div>
                            <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>{sim.domain.toUpperCase()}</div>
                          </div>
                          <div>
                            <div className="mono" style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginBottom: 4 }}>AGENTS</div>
                            <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>{sim.agent_count}</div>
                          </div>
                      </div>

                      <div style={{ marginTop: 24 }}>
                           <button className="mono" style={{ width: '100%', padding: '12px', background: 'var(--bg-void)', border: '1px solid var(--border-subtle)', color: 'var(--text-muted)', borderRadius: 8, fontSize: '0.7rem', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8 }}>
                               VIEW FULL ANALYSIS <ArrowUpRight size={14} />
                           </button>
                      </div>
                  </div>
              ))}

              {!data?.leaderboard?.length && (
                  <div className="flex-center" style={{ gridColumn: '1 / -1', height: 200, color: 'var(--text-muted)', fontSize: '0.9rem' }}>
                      No benchmark data available for this domain.
                  </div>
              )}
          </div>
      )}
    </div>
  );
}
