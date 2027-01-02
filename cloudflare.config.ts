import { bindings, defineConfig, exports } from 'cf/config';

const name = 'hotaisle-recipes';
export default defineConfig(({ mode }) => ({
	worker: {
		name,
		// The Vite plugin excludes config imports from the dev Worker's module graph.
		domains: ['recipes.hotaisle.app'],
		entrypoint: './src/worker/index.ts',
		compatibilityDate: '2026-07-26',
		compatibilityFlags: ['nodejs_compat'],
		assets: {
			htmlHandling: 'drop-trailing-slash',
			notFoundHandling: '404-page',
			runWorkerFirst: [
				'/',
				'/models/*',
				'/training',
				'/training/*',
				'/tinygrad',
				'/tinygrad/*',
				'/security',
				'/docs',
				'/docs/*',
				'/import',
				'/import/',
				'/workbench',
				'/workbench/',
				'/workbench.md',
				'/private-inference',
				'/private-inference/*',
				'/api/*',
			],
		},
		env: {
			ASSETS: bindings.assets(),
			ATTRIBUTION_QUEUE: bindings.queue({ name: 'hotos-attribution' }),
			ATTRIBUTION_LIMIT: bindings.rateLimit({
				namespace: '391126106',
				simple: { limit: 120, period: 60 },
			}),
			RECIPES_METRICS: bindings.analyticsEngineDataset({ name: 'hotaisle_recipes' }),
			INQUIRY_DEV_ORIGIN: mode === 'development' && bindings.text('http://localhost:4188'),
			MODEL_FIT_LIMITS: bindings.durableObject({
				exportName: 'ModelFitLimiter',
				worker: name,
			}),
			TINYGRAD_RESULTS: bindings.durableObject({
				exportName: 'TinygradResults',
				worker: name,
			}),
		},
		exports: {
			ModelFitLimiter: exports.durableObject({ storage: 'sqlite' }),
			TinygradResults: exports.durableObject({ storage: 'sqlite' }),
		},
		observability: { enabled: true, logs: { enabled: true, invocationLogs: false } },
	},
}));
