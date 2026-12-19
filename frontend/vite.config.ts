import { defineConfig } from "vite";
import react from "@vitejs/plugin-react-swc";
import path from "path";

// https://vitejs.dev/config/
export default defineConfig(() => ({
  server: {
    host: "127.0.0.1",
    port: 8080,
    hmr: {
      overlay: false,
    },
    proxy: {
      "/sop/": "http://127.0.0.1:8001",
      "/rag/": "http://127.0.0.1:8001",
      "/review/": "http://127.0.0.1:8001",
      "/suggestions/": "http://127.0.0.1:8001",
      "/realtime/": "http://127.0.0.1:8001",
      "/studio/": "http://127.0.0.1:8001",
      "/costs/": "http://127.0.0.1:8001",
      "/ready": "http://127.0.0.1:8001",
      "/health": "http://127.0.0.1:8001",
      "/test-cases": "http://127.0.0.1:8001",
      "/simulation": "http://127.0.0.1:8001",
      "/evaluation/": "http://127.0.0.1:8001",
      "/agents/provider": "http://127.0.0.1:8001",
      "/benchmarks": "http://127.0.0.1:8001",
      "/prompts": "http://127.0.0.1:8001",
      "/regression": "http://127.0.0.1:8001",
      "/reports": "http://127.0.0.1:8001",
    },
  },
  plugins: [react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
    dedupe: [
      "react",
      "react-dom",
      "react/jsx-runtime",
      "react/jsx-dev-runtime",
      "@tanstack/react-query",
      "@tanstack/query-core",
      "@react-oauth/google",
    ],
  },
}));
