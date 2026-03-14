const challenges = [
  {
    problem: 'RVC designed for Linux + NVIDIA GPU',
    solution: 'Adapted the full pipeline to run on macOS with M4 Pro. Patched device selection, path handling, and build scripts.',
  },
  {
    problem: 'Dependency conflicts: fairseq vs omegaconf, PyTorch 2.6 breaking changes',
    solution: 'Pinned specific versions, patched fairseq source to work with modern omegaconf, handled PyTorch weights_only defaults.',
  },
  {
    problem: 'MPS GPU limitations on Apple Silicon',
    solution: 'MPS backend lacks several ops needed by RVC. Fell back to CPU for inference -- slower but fully functional.',
  },
  {
    problem: 'FAISS segfaults on Apple Silicon',
    solution: 'Disabled FAISS index during inference. Minimal quality loss in practice; avoids native library crash.',
  },
  {
    problem: 'Python version pinning required',
    solution: 'RVC and fairseq require Python 3.10 specifically. Managed via dedicated venv to avoid system conflicts.',
  },
]

export default function AppleSiliconChallenges() {
  return (
    <div>
      <h2>Apple Silicon Challenges</h2>
      <div className="challenge-list">
        {challenges.map((c, i) => (
          <div className="challenge-item" key={i}>
            <div className="challenge-icon" />
            <div>
              <div className="problem">{c.problem}</div>
              <div className="solution">{c.solution}</div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
