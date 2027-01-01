import { resolve } from 'node:path';
import { cloudflare } from '@cloudflare/vite-plugin';
import { defineConfig } from 'vite';

export default defineConfig({
  cacheDir: 'node_modules/.vite-worker',
  plugins: [cloudflare({ types: { generate: false } })],
  publicDir: 'dist-static',
  resolve: { alias: { '@': resolve(import.meta.dirname, 'src') } },
  preview: { host: 'localhost', strictPort: true },
});
