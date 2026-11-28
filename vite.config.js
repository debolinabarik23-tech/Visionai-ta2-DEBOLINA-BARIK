import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// In development the React dev server (port 5173) forwards /api/* to the Flask backend (port 5000),
// so the browser never has to deal with CORS.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { '/api': { target: process.env.VITE_BACKEND || 'http://127.0.0.1:5000', changeOrigin: true } },
  },
});
