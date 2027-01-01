import react from '@astrojs/react';
import sitemap from '@astrojs/sitemap';
import tailwindcss from '@tailwindcss/vite';
import { defineConfig } from 'astro/config';
import { origin } from './src/site.ts';

export default defineConfig({
  site: origin,
  trailingSlash: 'never',
  output: 'static',
  outDir: './dist-static',
  build: { inlineStylesheets: 'never' },
  integrations: [
    react(),
    sitemap({
      // Saved /models/<slug> links show the default configuration at its own canonical URL.
      filter: page => !/^\/(?:models\/[^/]+|404(?:\.html)?)\/?$/u.test(new URL(page).pathname),
    }),
  ],
  server: { host: 'localhost', port: 4188 },
  vite: {
    plugins: [tailwindcss()],
    build: { assetsInlineLimit: 0 },
    // Preserve Astro's Host so the Worker can enforce the browser's same-origin rule.
    server: { strictPort: true, proxy: { '/api/': { target: 'http://localhost:4191', changeOrigin: false } } },
  },
});
