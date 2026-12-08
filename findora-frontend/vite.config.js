import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  // Reads findora-frontend/.env (see .env.example)
  const env = loadEnv(mode, process.cwd(), '')
  // FindoraAI backend (findora-backend) — Vision, Memory and login all live there.
  const backend = env.FINDORA_BACKEND_URL || 'http://127.0.0.1:8000'

  // Helper so backend restarts or slow cold starts return clean 503 JSON instead of proxy 500s.
  const proxyEntry = (extra = {}) => ({
    target: backend,
    timeout: 60000,
    proxyTimeout: 60000,
    configure: (proxyServer) => {
      proxyServer.on('error', (_err, _req, res) => {
        if (res && !res.headersSent && typeof res.writeHead === 'function') {
          res.writeHead(503, { 'Content-Type': 'application/json' })
          res.end(JSON.stringify({ detail: 'The FindOra backend is starting up. Retrying…' }))
        }
      })
    },
    ...extra,
  })

  // Only the app's own API is forwarded to the backend (not its admin pages like /docs).
  const proxy = {
    '/auth': proxyEntry(),
    '/memory': proxyEntry(),
    '/vision': proxyEntry({ ws: true }),
  }

  return {
    plugins: [react()],
    // `npm run dev` — development with live reload
    server: {
      host: true, // reachable from a phone on the same Wi-Fi
      port: Number(env.FRONTEND_PORT) || 5173,
      strictPort: true, // fail clearly instead of silently moving to another port
      proxy,
    },
    // `npm run share` — the built, installable app; this is what the public share link points to
    preview: {
      host: true,
      port: Number(env.SHARE_PORT) || 4173,
      strictPort: true,
      proxy,
      // Requests through the share link arrive with the tunnel's host name; Vite blocks unknown hosts.
      allowedHosts: ['.trycloudflare.com', 'localhost', '127.0.0.1'],
    },
  }
})
