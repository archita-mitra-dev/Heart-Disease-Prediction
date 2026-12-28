import { useEffect, useState } from 'react'

const NUMBERS = { age: 'Age (years)', trestbps: 'Resting blood pressure (mm Hg)', chol: 'Cholesterol (mg/dl)',
  thalch: 'Maximum heart rate', oldpeak: 'ST depression (oldpeak)' }
const CHOICES = {
  sex: ['Sex', ['Female', 'Male']],
  cp: ['Chest pain type', ['asymptomatic', 'atypical angina', 'non-anginal', 'typical angina']],
  fbs: ['Fasting sugar above 120 mg/dl', ['False', 'True']],
  restecg: ['Resting ECG', ['normal', 'lv hypertrophy', 'st-t abnormality']],
  exang: ['Angina during exercise', ['False', 'True']],
}
const show = v => ({ True: 'Yes', False: 'No' })[v] || v

export default function Checker() {
  const [form, setForm] = useState({})
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const load = () => fetch('/api/history').then(r => r.ok ? r.json() : []).then(setHistory).catch(() => {})
  useEffect(() => { load() }, [])

  const set = e => { setForm({ ...form, [e.target.name]: e.target.value }); setResult(null) }

  async function submit(e) {
    e.preventDefault()
    setError(''); setBusy(true)
    const body = Object.fromEntries(Object.entries(form).filter(([, v]) => v !== ''))
    try {
      const res = await fetch('/api/predict', { method: 'POST',
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail)
      setResult(data); load()
    } catch (err) {
      setError(`Couldn't score this patient. ${err.message}`)
    } finally { setBusy(false) }
  }

  return (
    <section id="check">
      <h2>Check a patient</h2>
      <p>Leave anything you don't know blank.</p>
      <form onSubmit={submit}>
        {Object.entries(NUMBERS).map(([key, label]) => (
          <label key={key}>{label}
            <input type="number" step="any" name={key} onChange={set} />
          </label>
        ))}
        {Object.entries(CHOICES).map(([key, [label, options]]) => (
          <label key={key}>{label}
            <select name={key} onChange={set}>
              <option value="">Unknown</option>
              {options.map(o => <option key={o} value={o}>{show(o)}</option>)}
            </select>
          </label>
        ))}
        <button className="button" disabled={busy || !Object.values(form).some(Boolean)}>
          {busy ? 'Checking…' : 'Check patient'}
        </button>
      </form>
      <div aria-live="polite">
        {error && <p className="flag">{error}</p>}
        {result && (
          <div className={result.flagged ? 'result flag' : 'result'}>
            <strong>{Math.round(result.score * 100)}</strong>
            <div>
              <h3>{result.flagged ? 'Flagged for a second look' : 'Not flagged'}</h3>
              <p>Model score out of 100. The flag starts at {Math.round(result.cutoff * 100)}.</p>
              {result.notes.map(n => <small key={n}>{n}</small>)}
              {result.explanation?.length > 0 && <div className="explanation">
                <h4>What moved this score</h4>
                <p>SHAP shows how these inputs shifted the model score relative to its training baseline. It does not show causes or medical importance.</p>
                <ul>{result.explanation.map(item => (
                  <li key={item.feature}>
                    <span><b>{item.feature}</b><small>{item.value}</small></span>
                    <b className={item.direction === 'raises' ? 'raises' : 'lowers'}>
                      {item.direction === 'raises' ? '↑' : '↓'} {item.direction} score
                    </b>
                  </li>
                ))}</ul>
                <small>Contributions are in log-odds, not percentage points. Correlated inputs can share or redistribute attribution.</small>
              </div>}
            </div>
          </div>
        )}
      </div>
      {history.length > 0 && <>
        <h3>Recent checks</h3>
        <ul>{history.map(h => (
          <li key={h.id}>
            <span>{new Date(h.created_at).toLocaleString()}</span>
            <span>{h.inputs.age ? `Age ${h.inputs.age}` : 'Age unknown'}</span>
            <b className={h.flagged ? 'flag' : ''}>{Math.round(h.score * 100)}{h.flagged && ', flagged'}</b>
          </li>
        ))}</ul>
      </>}
    </section>
  )
}
