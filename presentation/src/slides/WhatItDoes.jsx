export default function WhatItDoes() {
  return (
    <div>
      <h2>What It Does</h2>
      <p>
        Takes a short voice sample and any target song, then outputs that song
        sung in the cloned voice -- fully automated, end to end.
      </p>
      <div className="flow">
        <div className="flow-box">
          <div style={{ fontWeight: 600, color: 'var(--text-bright)' }}>Voice Sample</div>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-dim)', marginTop: 4 }}>~45 seconds</div>
        </div>
        <span className="flow-arrow">+</span>
        <div className="flow-box">
          <div style={{ fontWeight: 600, color: 'var(--text-bright)' }}>Target Song</div>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-dim)', marginTop: 4 }}>any track</div>
        </div>
        <span className="flow-arrow">&#10132;</span>
        <div className="flow-box accent">
          <div style={{ fontWeight: 600 }}>Pipeline</div>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-dim)', marginTop: 4 }}>5 automated steps</div>
        </div>
        <span className="flow-arrow">&#10132;</span>
        <div className="flow-box" style={{ borderColor: 'var(--border-accent)' }}>
          <div style={{ fontWeight: 600, color: 'var(--text-bright)' }}>Voice Cover</div>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-dim)', marginTop: 4 }}>final output</div>
        </div>
      </div>
    </div>
  )
}
