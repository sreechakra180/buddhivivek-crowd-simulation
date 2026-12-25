import { useState, useEffect } from 'react';
import { BrowserRouter, Routes, Route, Link, useLocation } from 'react-router-dom';
import { Sun, Moon, Activity, Trophy, BookOpen, Sparkles } from 'lucide-react';
import Home from './pages/Home';
import NewSimulation from './pages/NewSimulation';
import SimulationDetail from './pages/SimulationDetail';
import Benchmark from './pages/Benchmark';

function NavBar() {
  const location = useLocation();
  const [dark, setDark] = useState(() => {
    const stored = localStorage.getItem('buddhi_theme');
    return stored ? stored === 'dark' : true;
  });

  useEffect(() => {
    document.documentElement.className = dark ? '' : 'light';
    localStorage.setItem('buddhi_theme', dark ? 'dark' : 'light');
  }, [dark]);

  const isActive = (path) => location.pathname === path;

  const linkStyle = (path) => ({
    display: 'flex',
    alignItems: 'center',
    gap: 6,
    padding: '6px 14px',
    borderRadius: 8,
    fontSize: '0.8rem',
    fontWeight: isActive(path) ? 700 : 500,
    color: isActive(path) ? 'var(--accent-cyan)' : 'var(--text-secondary)',
    background: isActive(path) ? 'rgba(0, 212, 255, 0.08)' : 'transparent',
    textDecoration: 'none',
    transition: 'all 0.2s',
  });

  return (
    <nav
      style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        padding: '10px 24px',
        background: 'var(--glass-bg)',
        backdropFilter: 'blur(20px)',
        borderBottom: '1px solid var(--glass-border)',
        position: 'sticky',
        top: 0,
        zIndex: 100,
      }}
    >
      {/* Logo */}
      <Link to="/" style={{ display: 'flex', alignItems: 'center', gap: 8, textDecoration: 'none' }}>
        <Sparkles size={20} color="var(--accent-purple)" />
        <span
          style={{
            fontSize: '1.05rem',
            fontWeight: 800,
            background: 'linear-gradient(135deg, var(--accent-cyan), var(--accent-purple))',
            WebkitBackgroundClip: 'text',
            WebkitTextFillColor: 'transparent',
          }}
        >
          Buddhi
        </span>
      </Link>

      {/* Links */}
      <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
        <Link to="/" style={linkStyle('/')}>
          <Activity size={14} /> Simulations
        </Link>
        <Link to="/benchmark" style={linkStyle('/benchmark')}>
          <Trophy size={14} /> Benchmark
        </Link>
        <a
          href="http://localhost:8000/docs"
          target="_blank"
          rel="noreferrer"
          style={{
            ...linkStyle('/docs'),
            color: 'var(--text-muted)',
          }}
        >
          <BookOpen size={14} /> Docs
        </a>
      </div>

      {/* Dark mode toggle */}
      <button
        onClick={() => setDark(!dark)}
        style={{
          background: 'var(--bg-card)',
          border: '1px solid var(--border-subtle)',
          borderRadius: 8,
          padding: '6px 10px',
          cursor: 'pointer',
          color: 'var(--text-secondary)',
          display: 'flex',
          alignItems: 'center',
          gap: 6,
          fontSize: '0.75rem',
          transition: 'all 0.2s',
        }}
        title={dark ? 'Switch to light mode' : 'Switch to dark mode'}
      >
        {dark ? <Sun size={14} /> : <Moon size={14} />}
        {dark ? 'Light' : 'Dark'}
      </button>
    </nav>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <NavBar />
      <main style={{ minHeight: 'calc(100vh - 52px)' }}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/new" element={<NewSimulation />} />
          <Route path="/simulate/:id" element={<SimulationDetail />} />
          <Route path="/benchmark" element={<Benchmark />} />
        </Routes>
      </main>
    </BrowserRouter>
  );
}
