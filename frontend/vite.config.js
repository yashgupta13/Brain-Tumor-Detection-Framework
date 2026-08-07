import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
// The `server.proxy` rules forward the API endpoints to the FastAPI backend
// in dev, so the browser makes same-origin requests and never hits CORS.
// NOTE: the SPA root `/` is deliberately NOT proxied — Vite serves index.html
// for it. Only the API paths (`/predict`, `/health`, `/docs`, `/openapi.json`)
// are forwarded to the backend at :8000.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/predict': 'http://127.0.0.1:8000',
      '/health': 'http://127.0.0.1:8000',
      '/docs': 'http://127.0.0.1:8000',
      '/openapi.json': 'http://127.0.0.1:8000',
    },
  },
})