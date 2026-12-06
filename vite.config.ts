import { resolve } from 'node:path';
import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    rollupOptions: {
      input: {
        main: resolve(import.meta.dirname, 'index.html'),
        validation: resolve(import.meta.dirname, 'validation.html'),
      },
    },
  },
  worker: { format: 'es' },
});
