import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import Checker from './Checker.jsx'
import './styles.css'

const HOSPITALS = [['Cleveland (held out)', 0.955, 61], ['Hungary', 0.878, 293],
  ['Switzerland', 0.752, 123], ['VA Long Beach', 0.734, 200]]
const BEAT = 'l30 0 q10 -18 20 0 l18 0 l8 14 l10 -110 l12 140 l9 -44 l26 0 q18 -40 36 0 l31 0'

function Hero() {
  const [bpm, setBpm] = useState(72)
  return (
    <header className="hero">
      <h1>Would your heart get a second look?</h1>
      <p>A model trained on Cleveland patient records reads ten clinical measurements and says whether it would flag them.</p>
      <a className="button" href="#check">Check a patient</a>
      <svg className="trace" viewBox="0 0 800 200" preserveAspectRatio="none" aria-hidden="true">
        <path style={{ animationDuration: `${(60 / bpm) * 4}s` }} pathLength="100" d={'M0 130 ' + BEAT.repeat(4)} />
      </svg>
      <label className="pulse">Set the pulse: {bpm} bpm
        <input type="range" min="40" max="180" value={bpm} onChange={e => setBpm(+e.target.value)} />
      </label>
    </header>
  )
}

function App() {
  return (
    <>
      <Hero />
      <section className="travel">
        <h2>It does worse away from home</h2>
        <p>ROC AUC by hospital, where 1.0 ranks every patient correctly and 0.5 is a coin toss.</p>
        {HOSPITALS.map(([name, auc, n]) => (
          <div className="bar" key={name}>
            <span>{name}, {n} patients</span>
            <div style={{ width: `${auc * 100}%` }}>{auc}</div>
          </div>
        ))}
      </section>
      <Checker />
      <footer>For research and learning only. This is not a diagnosis. If you have chest pain, call emergency services.</footer>
    </>
  )
}

createRoot(document.getElementById('root')).render(<App />)
