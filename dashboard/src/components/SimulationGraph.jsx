import { useRef, useEffect, useState, useMemo } from 'react';
import * as d3 from 'd3';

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

export default function SimulationGraph({ agents = [], liveState = null, width = 800, height = 500 }) {
  const canvasRef = useRef(null);
  const [bubbles, setBubbles] = useState([]);
  const simulationRef = useRef(null);

  // Initialize nodes
  const nodes = useMemo(() => {
    return agents.map(a => ({
        ...a,
        x: Math.random() * width,
        y: Math.random() * height,
        category: getProfessionCategory(a.profession),
        active: false,
        pulseRadius: 0,
        pulseOpacity: 0
    }));
  }, [agents, width, height]);

  // Handle live state updates (bubbles and active status)
  useEffect(() => {
    if (!liveState || !liveState.latest_conversations) return;
    
    const activeIds = new Set(liveState.latest_conversations.map(c => c.agent_id));
    
    // Set nodes to active
    nodes.forEach(n => {
        if (activeIds.has(String(n.id))) {
            n.active = true;
            n.pulseRadius = 1;
            n.pulseOpacity = 0.8;
            setTimeout(() => { n.active = false; }, 4000);
        }
    });

    // Add speech bubbles
    const newBubbles = liveState.latest_conversations.map(conv => ({
        id: Math.random(),
        agentId: String(conv.agent_id),
        text: conv.content.slice(0, 40),
        startTime: Date.now()
    }));

    setBubbles(prev => {
        const filtered = prev.filter(b => Date.now() - b.startTime < 4000);
        return [...filtered, ...newBubbles].slice(-30);
    });
  }, [liveState, nodes]);

  useEffect(() => {
    if (!canvasRef.current || !nodes.length) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    
    // Scale for high DPI
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);

    // Force Simulation
    const simulation = d3.forceSimulation(nodes)
        .force('center', d3.forceCenter(width / 2, height / 2))
        .force('charge', d3.forceManyBody().strength(-30))
        .force('collision', d3.forceCollide().radius(12))
        .force('x', d3.forceX(width / 2).strength(0.05))
        .force('y', d3.forceY(height / 2).strength(0.05));

    simulationRef.current = simulation;

    // Animation Loop
    let animationId;
    const render = () => {
        // Clear with trails
        ctx.fillStyle = 'rgba(5, 5, 8, 0.2)';
        ctx.fillRect(0, 0, width, height);

        // Draw Nodes
        nodes.forEach(node => {
            const color = PROF_COLORS[node.category] || PROF_COLORS.general;
            
            // Pulse Ring if active
            if (node.pulseRadius > 0) {
                ctx.beginPath();
                ctx.arc(node.x, node.y, 8 + node.pulseRadius * 15, 0, Math.PI * 2);
                ctx.strokeStyle = color;
                ctx.globalAlpha = node.pulseOpacity;
                ctx.stroke();
                node.pulseRadius += 0.02;
                node.pulseOpacity -= 0.01;
                if (node.pulseOpacity <= 0) node.pulseRadius = 0;
            }

            // Node Circle
            ctx.globalAlpha = 1.0;
            ctx.beginPath();
            ctx.arc(node.x, node.y, node.active ? 6 : 4, 0, Math.PI * 2);
            ctx.fillStyle = color;
            ctx.shadowBlur = node.active ? 20 : 8;
            ctx.shadowColor = color;
            ctx.fill();
            ctx.shadowBlur = 0;

            // Inner dot
            ctx.beginPath();
            ctx.arc(node.x, node.y, 1.5, 0, Math.PI * 2);
            ctx.fillStyle = 'white';
            ctx.fill();

            // Drift
            node.x += (Math.random() - 0.5) * 0.2;
            node.y += (Math.random() - 0.5) * 0.2;
        });

        // Use requestAnimationFrame for smooth 60fps
        animationId = requestAnimationFrame(render);
    };

    render();

    return () => {
        cancelAnimationFrame(animationId);
        simulation.stop();
    };
  }, [nodes, width, height]);

  // Bubble position mapper
  const getBubbleNode = (agentId) => nodes.find(n => String(n.id) === agentId);

  return (
    <div style={{ position: 'relative', width, height, background: 'var(--bg-void)', overflow: 'hidden', borderRadius: 16 }}>
      <canvas 
        ref={canvasRef} 
        style={{ width: '100%', height: '100%', display: 'block' }} 
      />

      {/* Overlays: Bubbles */}
      {bubbles.map(bubble => {
        const node = getBubbleNode(bubble.agentId);
        if (!node) return null;
        return (
            <div 
                key={bubble.id}
                className="mono"
                style={{
                    position: 'absolute',
                    left: node.x + 10,
                    top: node.y - 30,
                    background: 'rgba(13,14,26,0.9)',
                    border: `1px solid ${PROF_COLORS[node.category] || 'white'}`,
                    padding: '4px 8px',
                    borderRadius: '4px 4px 4px 0',
                    fontSize: '7px',
                    color: 'white',
                    maxWidth: 120,
                    pointerEvents: 'none',
                    zIndex: 10,
                    animation: 'fade-in-up 0.2s ease-out'
                }}
            >
                {bubble.text}...
            </div>
        );
      })}

      {/* Legend */}
      <div style={{ position: 'absolute', bottom: 20, left: 20, display: 'flex', flexDirection: 'column', gap: 6, opacity: 0.7 }}>
         {Object.entries(PROF_COLORS).slice(0, 7).map(([label, color]) => (
             <div key={label} style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                 <div style={{ width: 8, height: 8, background: color, borderRadius: 2 }} />
                 <span className="mono" style={{ fontSize: '8px', color: 'var(--text-secondary)', textTransform: 'uppercase' }}>{label}</span>
             </div>
         ))}
      </div>

      {/* Round Counter */}
      {liveState && (
          <div style={{ position: 'absolute', top: 20, right: 30, textAlign: 'right' }}>
              <div className="mono" style={{ fontSize: '10px', color: 'var(--text-muted)' }}>ROUND</div>
              <div className="mono" style={{ fontSize: '2rem', fontWeight: 600, color: 'var(--accent-primary)' }}>
                {liveState.current_round}
              </div>
          </div>
      )}
    </div>
  );
}
