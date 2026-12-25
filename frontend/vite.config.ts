import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // The backend's CORS list names this port; `vite preview` inherits the flag.
    strictPort: true,
  },
});
