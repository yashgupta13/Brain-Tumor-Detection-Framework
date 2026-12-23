import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { checkHealth, predictImage } from './api.js'

// Ordered list of severity classes — the backend always returns these five
// names; we render them in this stable order regardless of dict key order.
const SEVERITY_ORDER = [
  { name: 'No Tumor', color: '#16a34a' },
  { name: 'Mild', color: '#84cc16' },
  { name: 'Moderate', color: '#eab308' },
  { name: 'Serious', color: '#f97316' },
  { name: 'Very Serious', color: '#dc2626' },
]

const ACCEPTED_MIME = ['image/png', 'image/jpeg', 'image/jpg']
const MAX_SIZE_MB = 10
const MAX_SIZE_BYTES = MAX_SIZE_MB * 1024 * 1024

export default function App() {
  const fileInputRef = useRef(null)
  const dragCounter = useRef(0)
  const payloadRef = useRef(null) // holds the selected File for the submit handler

  const [imageUrl, setImageUrl] = useState(null)
  const [fileName, setFileName] = useState('')
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [backendUp, setBackendUp] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [dark, setDark] = useState(() =>
    typeof window !== 'undefined' &&
    window.matchMedia?.('(prefers-color-scheme: dark)').matches,
  )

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

  // Apply the theme class to <html> so CSS vars flip correctly.
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
  }, [dark])

  const reset = useCallback(() => {
    setError('')
    setResult(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }, [])

  function acceptFile(file) {
    if (!file) return
    if (!ACCEPTED_MIME.includes(file.type)) {
      setError(
        `Unsupported file type "${file.type || 'unknown'}". Please choose a PNG or JPEG.`,
      )
      return
    }
    if (file.size > MAX_SIZE_BYTES) {
      setError(`File is ${(file.size / 1048576).toFixed(1)} MB — max allowed is ${MAX_SIZE_MB} MB.`)
      return
    }
    setFileName(file.name)
    setError('')
    setResult(null)
    setImageUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev)
      return URL.createObjectURL(file)
    })
    payloadRef.current = file
  }

  function onFileChange(e) {
    acceptFile(e.target.files?.[0])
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
      setHistory((prev) => [
        { id: crypto.randomUUID?.() ?? String(Date.now()), fileName, data },
        ...prev,
      ])
    } catch (err) {
      setError(err?.message || 'Prediction failed. Is the backend running?')
    } finally {
      setLoading(false)
    }
  }

  function onDragEnter(e) {
    e.preventDefault()
    dragCounter.current += 1
    setDragging(true)
  }

  function onDragOver(e) {
    e.preventDefault()
  }

  function onDragLeave(e) {
    e.preventDefault()
    dragCounter.current -= 1
    if (dragCounter.current <= 0) {
      dragCounter.current = 0
      setDragging(false)
    }
  }

  function onDrop(e) {
    e.preventDefault()
    dragCounter.current = 0
    setDragging(false)
    acceptFile(e.dataTransfer?.files?.[0])
  }

  const severityMeta = useMemo(() => {
    if (!result) return {}
    const idx = SEVERITY_ORDER.findIndex(
      (s) => s.name === result.classifier_severity,
    )
    return { idx, ...SEVERITY_ORDER[Math.max(idx, 0)] }
  }, [result])

  return (
    <div className="page">
      <main className="card">
        <header className="header">
          <div className="header-row">
            <div>
              <h1>Brain Tumor Severity</h1>
              <p className="subtitle">
                Upload a grayscale brain MRI (FLAIR) slice. Research demo — not a
                diagnostic tool.
              </p>
            </div>
            <button
              type="button"
              className="btn-theme"
              onClick={() => setDark((d) => !d)}
              aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'}
              title={dark ? 'Light theme' : 'Dark theme'}
            >
              {dark ? '☀️' : '🌙'}
            </button>
          </div>
          <span
            className={`badge ${backendUp ? 'badge-ok' : 'badge-off'}`}
            role="status"
            aria-live="polite"
          >
            {backendUp === null
              ? 'checking backend…'
              : backendUp
                ? 'backend online'
                : 'backend offline'}
          </span>
        </header>

        <form onSubmit={onSubmit} className="form">
          <div
            className={`dropzone ${dragging ? 'dropzone-active' : ''}`}
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                fileInputRef.current?.click()
              }
            }}
            onDragEnter={onDragEnter}
            onDragOver={onDragOver}
            onDragLeave={onDragLeave}
            onDrop={onDrop}
            role="button"
            tabIndex={0}
            aria-label="Upload a brain MRI image. Drag and drop, press Enter, or click to browse."
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/jpg"
              onChange={onFileChange}
              className="file-input"
              hidden
            />
            <span className="dropzone-icon">🧠</span>
            {imageUrl ? (
              <>
                <img src={imageUrl} alt="Uploaded MRI preview" className="preview-img" />
                <span className="preview-name">{fileName}</span>
              </>
            ) : (
              <p className="dropzone-hint">
                Drag &amp; drop an MRI here, or click to browse
                <span className="dropzone-sub">PNG / JPEG · max {MAX_SIZE_MB} MB</span>
              </p>
            )}
          </div>

          <div className="form-actions">
            <button
              type="submit"
              className="btn-primary"
              disabled={loading || !backendUp || !imageUrl}
            >
              {loading ? 'Analyzing…' : 'Analyze MRI'}
            </button>
            {imageUrl && (
              <button type="button" className="btn-ghost" onClick={reset} disabled={loading}>
                Clear
              </button>
            )}
          </div>
          {backendUp === false && (
            <p className="inline-note">
              ⚠ Backend is offline — upload is disabled until it responds.
            </p>
          )}
        </form>

        {error && (
          <div className="error" role="alert">
            {error}
          </div>
        )}

        {loading && (
          <div className="loading" role="status" aria-live="polite">
            <span className="spinner" aria-hidden="true" />
            Running inference on the backend…
          </div>
        )}

        {result && !loading && <ResultPanel data={result} themeColor={severityMeta.color} />}

        {history.length > 0 && (
          <HistoryPanel history={history} onSelect={(r) => setResult(r)} />
        )}
        <AboutModel />
      </main>
    </div>
  )
}

function ResultPanel({ data, themeColor }) {
  return (
    <section className="results" aria-label="Analysis results">
      <div className="grid-2">
        <StatCard
          label="Tumor area"
          value={`${data.tumor_area_percent}%`}
          hint="of the slice, from the U-Net segmentation"
        />
        <StatCard
          label="Segmentation severity"
          value={data.segmentation_based_severity}
          accent={themeColor}
        />
        <StatCard
          label="Classifier severity"
          value={data.classifier_severity}
          accent={themeColor}
        />
        <StatCard
          label="Classifier confidence"
          value={`${data.classifier_confidence_percent}%`}
        />
      </div>

      <h3 className="probs-title">Per-class probabilities</h3>
      <ProbabilityBars probs={data.class_probabilities} />

      <p className="disclaimer">Research demo only — not a diagnostic tool.</p>
    </section>
  )
}

function AboutModel() {
  return (
    <section className="about-model" aria-label="About the model">
      <h3 className="about-title">About the Model</h3>
      <div className="about-grid">
        <div className="about-card">
          <h4>🧠 U-Net Segmentation</h4>
          <p>A custom U-Net architecture (base 32 channels) trained with combined Dice + BCE loss for pixel-level tumor segmentation on BraTS 2020 FLAIR MRI slices.</p>
          <ul className="about-stats">
            <li><strong>Dice Coefficient:</strong> 0.703</li>
            <li><strong>IoU (Jaccard):</strong> 0.628</li>
            <li><strong>Sensitivity:</strong> 0.847</li>
            <li><strong>Specificity:</strong> 0.996</li>
          </ul>
        </div>
        <div className="about-card">
          <h4>📊 Severity Classification</h4>
          <p>A custom CNN (SeverityCNN) classifying tumor burden into 5 clinical stages using inverse-frequency weighting for balanced training.</p>
          <ul className="about-stats">
            <li><strong>Accuracy:</strong> 0.656</li>
            <li><strong>Precision (macro):</strong> 0.665</li>
            <li><strong>Recall (macro):</strong> 0.655</li>
            <li><strong>F1-Score (macro):</strong> 0.657</li>
          </ul>
        </div>
      </div>
      <div className="about-severity">
        <h4>Severity Stages</h4>
        <div className="severity-badges">
          {SEVERITY_ORDER.map(({ name, color }) => (
            <span key={name} className="severity-badge" style={{ background: color }}>
              {name}
            </span>
          ))}
        </div>
        <p className="about-disclaimer">
          ⚠️ <strong>Disclaimer:</strong> This project is for research and educational purposes only. It is not a certified medical device and should not be used for real clinical diagnosis or decision-making without proper validation, regulatory approval, and medical oversight.
        </p>
      </div>
    </section>
  )
}

function StatCard({ label, value, hint, accent }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value" style={accent ? { color: accent } : undefined}>
        {value}
      </div>
      {hint && <div className="stat-hint">{hint}</div>}
    </div>
  )
}

function ProbabilityBars({ probs }) {
  return (
    <div className="probs">
      {SEVERITY_ORDER.map(({ name, color }) => {
        const pct = probs?.[name] ?? 0
        return (
          <div key={name} className="prob-row">
            <span className="prob-name" style={{ color }}>
              {name}
            </span>
            <div className="prob-track" role="img" aria-label={`${name}: ${pct.toFixed(1)}%`}>
              <div className="prob-fill" style={{ width: `${Math.min(pct, 100)}%`, background: color }} />
            </div>
            <span className="prob-pct">{pct.toFixed(1)}%</span>
          </div>
        )
      })}
    </div>
  )
}

function HistoryPanel({ history, onSelect }) {
  return (
    <section className="history" aria-label="Analysis history">
      <h3 className="probs-title">Session history</h3>
      <ul className="history-list">
        {history.map((item) => (
          <li key={item.id}>
            <button
              type="button"
              className="history-item"
              onClick={() => onSelect(item.data)}
            >
              <span className="history-file">{item.fileName}</span>
              <span className="history-sev">{item.data.classifier_severity}</span>
              <span className="history-pct">{item.data.tumor_area_percent}%</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
