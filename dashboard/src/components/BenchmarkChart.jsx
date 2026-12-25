import { useState, useEffect } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ReferenceLine, ResponsiveContainer, Dot,
} from 'recharts';
import { getBenchmark } from '../api/client';
import { BarChart3 } from 'lucide-react';

const DOMAINS = ['All', 'Finance', 'Sports', 'Politics', 'General'];
const GRADE_COLORS = { A: '#22c55e', B: '#3b82f6', C: '#eab308', D: '#ef4444' };

function getGrade(avg) {
  if (avg >= 0.8) return 'A';
  if (avg >= 0.6) return 'B';
  if (avg >= 0.4) return 'C';
  return 'D';
}

export default function BenchmarkChart({ domain: propDomain, stats: propStats }) {
  const [activeDomain, setActiveDomain] = useState(propDomain || 'All');
  const [stats, setStats] = useState(propStats || null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (propStats) {
      setStats(propStats);
      return;
    }
    fetchStats(activeDomain);
  }, [activeDomain, propStats]);

  const fetchStats = async (dom) => {
    setLoading(true);
    try {
      const domParam = dom === 'All' ? '' : dom.toLowerCase();
      const res = await getBenchmark(domParam);
      if (res.success) setStats(res.data);
    } catch (e) {
      // Benchmark not available
    }
    setLoading(false);
  };

  const trend = stats?.accuracy_trend || [];
  const chartData = trend.map((entry, i) => ({
    index: typeof entry === 'object' ? entry.index : i + 1,
    score: typeof entry === 'object' ? entry.score : entry,
  }));

  const avg = stats?.avg_accuracy || 0;
  const grade = getGrade(avg);
  const gradeColor = GRADE_COLORS[grade];

  return (
    <div className="glass-card" style={{ padding: 24 }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 }}>
        <h3 style={{ fontSize: '1rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: 8 }}>
          <BarChart3 size={18} color="var(--accent-cyan)" /> Accuracy Tracking
        </h3>
        {/* Grade Badge */}
        <div
          style={{
            width: 40,
            height: 40,
            borderRadius: '50%',
            background: gradeColor + '22',
            border: `2px solid ${gradeColor}`,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            fontSize: '1.1rem',
            fontWeight: 800,
            color: gradeColor,
          }}
        >
          {grade}
        </div>
      </div>

      {/* Domain Tabs */}
      <div style={{ display: 'flex', gap: 6, marginBottom: 20 }}>
        {DOMAINS.map((dom) => (
          <button
            key={dom}
            onClick={() => setActiveDomain(dom)}
            className={activeDomain === dom ? 'btn-primary' : 'btn-secondary'}
            style={{ padding: '5px 14px', fontSize: '0.75rem' }}
          >
            {dom}
          </button>
        ))}
      </div>

      {/* Chart */}
      {loading ? (
        <div className="skeleton" style={{ width: '100%', height: 250 }} />
      ) : chartData.length > 0 ? (
        <ResponsiveContainer width="100%" height={250}>
          <LineChart data={chartData} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
            <XAxis dataKey="index" tick={{ fontSize: 11, fill: 'var(--text-muted)' }} />
            <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: 'var(--text-muted)' }} />
            <Tooltip
              contentStyle={{
                background: 'var(--bg-card)',
                border: '1px solid var(--glass-border)',
                borderRadius: 8,
                fontSize: '0.8rem',
              }}
            />
            <ReferenceLine y={0.8} stroke="#22c55e55" strokeDasharray="5 5" label={{ value: 'Good', fill: '#22c55e88', fontSize: 10 }} />
            <ReferenceLine y={0.6} stroke="#eab30855" strokeDasharray="5 5" label={{ value: 'Fair', fill: '#eab30888', fontSize: 10 }} />
            <ReferenceLine y={0.4} stroke="#ef444455" strokeDasharray="5 5" label={{ value: 'Poor', fill: '#ef444488', fontSize: 10 }} />
            <Line
              type="monotone"
              dataKey="score"
              stroke="var(--accent-purple)"
              strokeWidth={2.5}
              dot={<Dot fill="var(--accent-purple)" r={4} />}
              activeDot={{ r: 6, fill: 'var(--accent-cyan)' }}
            />
          </LineChart>
        </ResponsiveContainer>
      ) : (
        <div style={{ height: 250, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', fontSize: '0.85rem' }}>
          No accuracy data yet
        </div>
      )}

      {/* Stats */}
      {stats && (
        <div
          style={{
            display: 'flex',
            gap: 20,
            marginTop: 16,
            padding: '12px 0',
            borderTop: '1px solid var(--border-subtle)',
            fontSize: '0.78rem',
            color: 'var(--text-secondary)',
          }}
        >
          <div>
            <strong style={{ color: 'var(--text-primary)' }}>{stats.total_predictions || 0}</strong> predictions
          </div>
          <div>
            <strong style={{ color: 'var(--text-primary)' }}>{stats.scored_count || 0}</strong> scored
          </div>
          <div>
            Avg: <strong style={{ color: gradeColor }}>{(avg * 100).toFixed(1)}%</strong>
          </div>
        </div>
      )}
    </div>
  );
}
