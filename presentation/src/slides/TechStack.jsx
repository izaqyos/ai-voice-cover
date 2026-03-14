const techs = [
  { name: 'Demucs', desc: 'Source separation model by Meta. Splits audio into stems.' },
  { name: 'RVC', desc: 'Retrieval-based Voice Conversion. Core voice cloning engine.' },
  { name: 'HuBERT', desc: 'Self-supervised speech representation. Extracts voice features.' },
  { name: 'PyTorch', desc: 'ML framework. Powers model training and inference.' },
  { name: 'FAISS', desc: 'Similarity search by Meta. Retrieves voice feature matches.' },
  { name: 'ffmpeg', desc: 'Audio processing toolkit. Handles merge, format conversion.' },
  { name: 'fairseq', desc: 'Sequence modeling library. Provides HuBERT model weights.' },
]

export default function TechStack() {
  return (
    <div>
      <h2>Tech Stack</h2>
      <div className="card-grid">
        {techs.map((t) => (
          <div className="card" key={t.name}>
            <div className="card-title">{t.name}</div>
            <div className="card-desc">{t.desc}</div>
          </div>
        ))}
      </div>
    </div>
  )
}
