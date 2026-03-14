export default function ArchitectureDiagram() {
  return (
    <div>
      <h2>Architecture / Data Flow</h2>
      <div className="arch-block">
{`  `}<span className="highlight">input/</span>{`
  |-- voice_sample.wav          `}<span className="dim"># 45s reference audio</span>{`
  |-- target_song.mp3           `}<span className="dim"># song to cover</span>{`

  `}<span className="highlight">Step 1: Demucs</span>{`
  target_song.mp3
       |
       v
  separated/htdemucs/
  |-- vocals.wav                `}<span className="dim"># isolated singing</span>{`
  |-- no_vocals.wav             `}<span className="dim"># instrumental</span>{`

  `}<span className="highlight">Step 2-3: RVC Training</span>{`
  voice_sample.wav
       |
       v
  Retrieval-based-Voice-Conversion-WebUI/
  |-- logs/                     `}<span className="dim"># training logs + model checkpoints</span>{`
  |-- assets/weights/           `}<span className="dim"># final .pth model</span>{`

  `}<span className="highlight">Step 4: RVC Inference</span>{`
  vocals.wav + trained_model.pth
       |
       v
  output/converted_vocals.wav   `}<span className="dim"># voice-converted vocals</span>{`

  `}<span className="highlight">Step 5: ffmpeg Merge</span>{`
  converted_vocals.wav + no_vocals.wav
       |
       v
  output/final_cover.wav        `}<span className="dim"># finished voice cover</span>
      </div>
    </div>
  )
}
