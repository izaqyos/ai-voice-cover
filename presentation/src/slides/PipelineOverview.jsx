const steps = [
  {
    title: 'Source Separation',
    tech: 'Demucs',
    desc: 'Splits the target song into isolated vocals and instrumental tracks.',
  },
  {
    title: 'RVC Setup',
    tech: 'Git + venv',
    desc: 'Clones the RVC repo, creates a Python 3.10 virtual environment, installs all dependencies.',
  },
  {
    title: 'Voice Training',
    tech: 'PyTorch + HuBERT',
    desc: 'Preprocesses audio, extracts pitch and features, trains a voice model over 200 epochs.',
  },
  {
    title: 'Voice Conversion',
    tech: 'RVC Inference',
    desc: 'Runs the trained model on isolated vocals to transform them into the target voice.',
  },
  {
    title: 'Audio Merge',
    tech: 'ffmpeg',
    desc: 'Combines converted vocals with the original instrumental into the final output.',
  },
]

export default function PipelineOverview() {
  return (
    <div>
      <h2>Pipeline Overview</h2>
      <div className="pipeline">
        {steps.map((step, i) => (
          <div className="pipeline-step" key={i}>
            <div className="pipeline-line">
              <div className="pipeline-dot" />
              {i < steps.length - 1 && <div className="pipeline-connector" />}
            </div>
            <div className="pipeline-content">
              <div className="step-num">Step {i + 1} -- {step.tech}</div>
              <h3>{step.title}</h3>
              <p>{step.desc}</p>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
