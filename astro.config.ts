import react from '@astrojs/react';
import sitemap from '@astrojs/sitemap';
import tailwindcss from '@tailwindcss/vite';
import { defineConfig } from 'astro/config';
import redirects from './src/generated/redirects.json';
import selections from './src/generated/selections.json';
import { resolveLink } from './src/routing.ts';
import { origin } from './src/site.ts';

const nonCanonicalPage = /^\/(?:models\/[^/]+|404(?:\.html)?)\/?$/u;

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
			filter: (page) => !nonCanonicalPage.test(new URL(page).pathname),
		}),
	],
	server: { host: 'localhost', port: 4188 },
	vite: {
		plugins: [
			tailwindcss(),
			{
				name: 'recipe-links',
				// Astro serves pages directly in development, bypassing the Worker.
				configureServer(server) {
					server.middlewares.use((request, response, next) => {
						if (!request.url?.startsWith('/')) {
							return next();
						}
						const target = resolveLink(
							new URL(origin + request.url),
							selections,
							redirects
						);
						if (!target) {
							return next();
						}
						response.writeHead(302, { Location: target }).end();
					});
				},
			},
		],
		build: { assetsInlineLimit: 0 },
		// Preserve Astro's Host so the Worker can enforce the browser's same-origin rule.
		server: {
			strictPort: true,
			proxy: { '/api/': { target: 'http://localhost:4191', changeOrigin: false } },
		},
	},
});
