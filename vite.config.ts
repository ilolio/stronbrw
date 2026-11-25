import { defineConfig } from "vite";

// Cross-origin isolation enables SharedArrayBuffer, which ONNX Runtime needs for multithreaded WASM.
const isolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  base: "./",
  server: { headers: isolationHeaders },
  preview: { headers: isolationHeaders },
  worker: { format: "es" },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
});
