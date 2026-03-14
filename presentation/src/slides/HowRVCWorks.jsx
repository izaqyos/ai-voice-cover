const flowSteps = [
  { label: 'Audio Input', detail: 'voice sample' },
  { label: 'HuBERT', detail: 'feature extraction' },
  { label: 'Pitch Extraction', detail: 'F0 estimation' },
  { label: 'Generator', detail: 'neural synthesis' },
  { label: 'Discriminator', detail: 'GAN training' },
  { label: 'Output Voice', detail: 'synthesized audio' },
]

export default function HowRVCWorks() {
  return (
    <div>
      <h2>How RVC Works</h2>
      <div className="rvc-flow">
        {flowSteps.map((step, i) => (
          <span key={i} style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <div className={`rvc-box${i === 3 || i === 4 ? ' active' : ''}`}>
              <div className="rvc-label">{step.label}</div>
              <div className="rvc-detail">{step.detail}</div>
            </div>
            {i < flowSteps.length - 1 && <span className="rvc-arrow">&#10132;</span>}
          </span>
        ))}
      </div>
      <div className="rvc-note">
        Trained on just <strong>45 seconds</strong> of voice data over{' '}
        <strong>200 epochs</strong>. The GAN architecture (generator + discriminator)
        learns to produce natural-sounding speech that matches the target voice
        characteristics.
      </div>
    </div>
  )
}
