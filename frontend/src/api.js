/**
 * api.js — thin client for the FastAPI inference service (fastapi_app.py).
 *
 * In the Vite dev server, `vite.config.js` proxies /predict, /health, /docs
 * to http://127.0.0.1:8000, so calls here are same-origin and avoid CORS.
 *
 * For a production build served separately, set VITE_API_BASE to the backend
 * origin, e.g. https://your-host.example.com.
 */

// Resolve the backend base:
const API_BASE = import.meta.env.VITE_API_BASE || ''

/**
 * Shape of the `/predict` response (matches fastapi_app.PredictionResponse).
 * @typedef {Object} Prediction
 * @property {number} tumor_area_percent
 * @property {string} segmentation_based_severity
 * @property {string} classifier_severity
 * @property {number} classifier_confidence_percent
 * @property {Object<string, number>} class_probabilities  // name -> percent
 */

/**
 * POST an image (File or Blob) to `/predict`.
 * Resolves with Prediction; rejects with Error carrying a `status` or
 * `network` flag so the UI can distinguish client vs server vs transport
 * failures.
 * @param {File|Blob} imageFile
 * @returns {Promise<Prediction>}
 */
export async function predictImage(imageFile) {
  const form = new FormData()
  form.append('file', imageFile, imageFile.name || 'image.png')

  let res
  try {
    res = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      body: form,
    })
  } catch {
    const err = new Error('Could not reach the backend. Is it running?')
    err.network = true
    throw err
  }

  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const body = await res.json()
      if (body && body.detail) detail = body.detail
    } catch {
      /* not JSON */
    }
    const err = new Error(detail)
    err.status = res.status
    throw err
  }

  return res.json()
}

/** Probe the backend. Returns true if it responds to GET /health. */
export async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`)
    if (!res.ok) return false
    const body = await res.json()
    return body && body.status === 'healthy'
  } catch {
    return false
  }
}