import { resolve } from 'node:path'
import { defineConfig } from 'vite'

const root = import.meta.dirname
const pages = ['', 'chat', 'image-generation', 'decision-routing', 'model-inspector', 'local-models']

export default defineConfig({
  root,
  base: './',
  build: {
    outDir: '../dist-examples',
    emptyOutDir: true,
    rolldownOptions: {
      input: pages.map((page) => resolve(root, page, 'index.html')),
    },
  },
})
