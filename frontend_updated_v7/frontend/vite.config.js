import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Proxy all API routes to your FastAPI backend
      "/upload":     { target: "http://localhost:8000", changeOrigin: true },
      "/rules":      { target: "http://localhost:8000", changeOrigin: true },
      "/processing": { target: "http://localhost:8000", changeOrigin: true },
      "/fixes":      { target: "http://localhost:8000", changeOrigin: true },
      "/kafka":      { target: "http://localhost:8000", changeOrigin: true },
    },
  },
});
