import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// El proxy reenvía /api al backend FastAPI (puerto 8000) en desarrollo.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // WSL2 + /mnt/d (filesystem de Windows): inotify no propaga cambios → usar polling
    // para que el hot-reload detecte ediciones.
    watch: { usePolling: true, interval: 300 },
    proxy: {
      '/api': { target: 'http://localhost:8000', changeOrigin: true },
    },
  },
})
