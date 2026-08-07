import { useEffect, useRef, useState } from 'react'
import { checkHealth, predictImage } from './api.js'

// Ordered list of severity classes — used to render the probability bars in
// a stable order regardless of dictionary key order from the backend.
const SEVERITY_ORDER = [
  'No Tumor',
  'Mild',
  'Moderate',
  'Serious',
  'Very Serious',
]

export default function App() {
  const fileInputRef = useRef(null)
  const payloadRef = useRef(null) // holds the selected File for the submit handler

  const [imageUrl, setImageUrl] = useState(null)
  const [fileName, setFileName] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [backendUp, setBackendUp] = useState(null)

  // Report backend health on mount (and whenever loading settles).
  useEffect(() => {
    let cancelled = false
    if (loading) return
    checkHealth()
      .then((ok) => !cancelled && setBackendUp(ok))
      .catch(() => !cancelled && setBackendUp(false))
    return () => {
      cancelled = true
    }
  }, [loading])

  function onFileChange(e) {
    const file = e.target.files?.[0]
    if (!file) return
    setFileName(file.name)
    setError('')
    setResult(null)
    // Show a local preview.
    setImageUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev)
      return URL.createObjectURL(file)
    })
    payloadRef.current = file
  }

  async function onSubmit(e) {
    e.preventDefault()
    const file = payloadRef.current
    if (!file) {
      setError('Please choose an image first.')
      return
    }
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const data = await predictImage(file)
      setResult(data)
    } catch (err) {
      setError(err?.message || 'Prediction failed. Is the backend running?')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page">
      <main className="card">
        <header className="header">
          <h1>Brain Tumor Severity</h1>
          <p className="subtitle">
            Upload a grayscale brain MRI (FLAIR) slice. Research demo — not a
            diagnostic tool.
          </p>
          <span className={`badge ${backendUp ? 'badge-ok' : 'badge-off'}`}>
            {backendUp === null
              ? 'checking backend…'
              : backendUp
                ? 'backend online'
                : 'backend offline'}
          </span>
        </header>

        <form onSubmit={onSubmit} className="form">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/jpg"
            onChange={onFileChange}
            className="file-input"
          />

          {imageUrl && (
            <div className="preview">
              <img src={imageUrl} alt="MRI preview" className="preview-img" />
              <span className="preview-name">{fileName}</span>
            </div>
          )}

          <button type="submit" className="btn-primary" disabled={loading}>
            {loading ? 'Analyzing…' : 'Analyze MRI'}
          </button>
        </form>

        {error && <div className="error">{error}</div>}

        {result && <ResultPanel data={result} />}
      </main>
    </div>
  )
}

function ResultPanel({ data }) {
  return (
    <section className="results">
      <div className="grid-2">
        <StatCard
          label="Tumor area"
          value={`${data.tumor_area_percent}%`}
          hint="of the slice, from the U-Net segmentation"
        />
        <StatCard
          label="Segmentation severity"
          value={data.segmentation_based_severity}
        />
        <StatCard
          label="Classifier severity"
          value={data.classifier_severity}
        />
        <StatCard
          label="Classifier confidence"
          value={`${data.classifier_confidence_percent}%`}
        />
      </div>

      <h3 className="probs-title">Per-class probabilities</h3>
      <ProbabilityBars probs={data.class_probabilities} />
    </section>
  )
}

function StatCard({ label, value, hint }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {hint && <div className="stat-hint">{hint}</div>}
    </div>
  )
}

function ProbabilityBars({ probs }) {
  return (
    <div className="probs">
      {SEVERITY_ORDER.map((name) => {
        const pct = probs?.[name] ?? 0
        return (
          <div key={name} className="prob-row">
            <span className="prob-name">{name}</span>
            <div className="prob-track">
              <div
                className="prob-fill"
                style={{ width: `${Math.min(pct, 100)}%` }}
              />
            </div>
            <span className="prob-pct">{pct.toFixed(1)}%</span>
          </div>
        )
      })}
    </div>
  )
}