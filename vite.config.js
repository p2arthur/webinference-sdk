import { defaultClientConditions, defineConfig } from 'vite'

export default defineConfig({
  resolve: {
    conditions: [...defaultClientConditions, 'onnxruntime-web-use-extern-wasm'],
  },
  build: {
    lib: { entry: 'src/index.js', formats: ['es'], fileName: () => 'index.js' },
  },
  worker: {
    // LiteRT-LM needs a classic worker for its WebAssembly loader.
    format: 'iife',
  },
})
