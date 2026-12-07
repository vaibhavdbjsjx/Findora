import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './install.js' // must load early: catches the browser's one-time "can be installed" event
import './index.css'
import App from './App.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)

// Service worker = installable app. Only in the built app (`npm run share` / `vite preview`);
// in `npm run dev` it would fight with live reloading.
if (import.meta.env.PROD && 'serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js').catch(() => {})
  })
}
