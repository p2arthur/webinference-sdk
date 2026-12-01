import { defaultClientConditions, defineConfig } from 'vite'

export default defineConfig({
  resolve: {
    conditions: [...defaultClientConditions, 'onnxruntime-web-use-extern-wasm'],
  },
  build: {
    lib: { entry: { index: 'src/index.js', testing: 'src/testing.js' }, formats: ['es'], fileName: (_format, name) => name + '.js' },
  },
  worker: {
    // LiteRT-LM needs a classic worker for its WebAssembly loader.
    format: 'iife',
  },
})
