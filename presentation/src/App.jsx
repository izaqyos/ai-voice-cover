import { useState, useEffect, useCallback } from 'react'
import { slides } from './slides'

export default function App() {
  const [current, setCurrent] = useState(0)
  const total = slides.length

  const goNext = useCallback(() => {
    setCurrent((c) => Math.min(c + 1, total - 1))
  }, [total])

  const goPrev = useCallback(() => {
    setCurrent((c) => Math.max(c - 1, 0))
  }, [])

  useEffect(() => {
    const handleKey = (e) => {
      if (e.key === 'ArrowRight' || e.key === ' ') {
        e.preventDefault()
        goNext()
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault()
        goPrev()
      }
    }
    window.addEventListener('keydown', handleKey)
    return () => window.removeEventListener('keydown', handleKey)
  }, [goNext, goPrev])

  const SlideComponent = slides[current]
  const progress = ((current + 1) / total) * 100

  return (
    <div className="presentation">
      <div className="progress-bar" style={{ width: `${progress}%` }} />
      <div className="slide-wrapper">
        <div className="slide" key={current}>
          <SlideComponent />
        </div>
      </div>
      <div className="nav-bar">
        <button className="nav-btn" onClick={goPrev} disabled={current === 0}>
          &#8592;
        </button>
        <span className="slide-counter">
          {current + 1} / {total}
        </span>
        <button className="nav-btn" onClick={goNext} disabled={current === total - 1}>
          &#8594;
        </button>
      </div>
    </div>
  )
}
