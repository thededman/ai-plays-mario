import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The engine runs on :8765; in dev the viewer reaches it through this proxy, and in a
// build the engine serves the viewer itself, so the viewer always talks to its own origin.
// MARIO_ENGINE points a second viewer at a test engine, e.g. MARIO_ENGINE=http://127.0.0.1:8766
const engine = process.env.MARIO_ENGINE ?? 'http://127.0.0.1:8765'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': engine,
      '/ws': { target: engine, ws: true },
    },
  },
})
