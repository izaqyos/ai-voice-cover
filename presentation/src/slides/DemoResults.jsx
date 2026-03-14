export default function DemoResults() {
  return (
    <div className="center-content">
      <h2>Results</h2>
      <p style={{ maxWidth: 600, textAlign: 'center' }}>
        From 45 seconds of voice audio to a full song cover --
        entirely automated on a local machine.
      </p>
      <div className="stats-grid" style={{ marginTop: 40, width: '100%', maxWidth: 800 }}>
        <div className="stat-card">
          <div className="stat-value">45s</div>
          <div className="stat-label">Voice Sample</div>
        </div>
        <div className="stat-card">
          <div className="stat-value">3:15</div>
          <div className="stat-label">Target Song</div>
        </div>
        <div className="stat-card">
          <div className="stat-value">~50m</div>
          <div className="stat-label">Training Time</div>
        </div>
        <div className="stat-card">
          <div className="stat-value">200</div>
          <div className="stat-label">Epochs</div>
        </div>
      </div>
      <p style={{ marginTop: 32, color: 'var(--text-dim)', fontSize: '0.92rem' }}>
        Hardware: Apple M4 Pro -- CPU inference (MPS fallback disabled)
      </p>
    </div>
  )
}
