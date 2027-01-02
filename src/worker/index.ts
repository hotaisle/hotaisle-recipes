import type { Context } from 'hono';
import { Hono } from 'hono';
import redirects from '@/generated/redirects.json';
import selections from '@/generated/selections.json';
import { CLOUD_INIT_PATH } from '@/lib/fit-cloud-init.ts';
import { MODEL_LOOKUP_PATH } from '@/lib/fit-models.ts';
import { snapshot, upstreamFeed } from '@/lib/tinygrad-results.ts';
import { framePath } from '@/metrics/google.ts';
import { endpoint } from '@/metrics/protocol.ts';
import type { MetricsEnv } from '@/metrics/worker.ts';
import { countCloudInit, handleMetrics } from '@/metrics/worker.ts';
import { resolveLink } from '@/routing.ts';
import { handleFitCloudInit } from './fit-cloud-init.ts';
import { servePage } from './markdown.ts';
import { measurementFrame } from './measurement.ts';
import type { ModelFitBindings } from './model-fit.ts';
import { handleModelFit } from './model-fit.ts';

export { ModelFitLimiter } from './model-fit-limiter.ts';
export { TinygradResults } from './tinygrad.ts';

interface Bindings extends ModelFitBindings, MetricsEnv {
	ASSETS: FetcherLike;
	TINYGRAD_RESULTS?: { getByName: (name: string) => FetcherLike };
}
interface Env {
	Bindings: Bindings;
}

const app = new Hono<Env>({
	// Keep encoded paths distinct from the exact API and boot-file URLs.
	getPath: (request) => new URL(request.url).pathname,
});

function bootFile(c: Context<Env>) {
	const { raw, path } = c.req;
	const params = new URL(raw.url).searchParams;
	const reply = handleFitCloudInit(raw, params, path === CLOUD_INIT_PATH ? undefined : path);
	c.executionCtx.waitUntil(countCloudInit(raw, reply, c.env));
	return reply;
}

// Each handler owns its method checks, including HEAD, and must never fall back to assets.
app.all(CLOUD_INIT_PATH, bootFile);
app.all('/private-inference/:file{.*\\.yaml}', bootFile);
app.all(framePath, (c) => measurementFrame(c.req.raw));
app.all(endpoint, (c) => handleMetrics(c.req.raw, c.env));
app.all(MODEL_LOOKUP_PATH, (c) => handleModelFit(c.req.raw, c.env));
app.get(
	upstreamFeed,
	(c) =>
		c.env.TINYGRAD_RESULTS?.getByName('45').fetch('https://tinygrad.internal/') ??
		Response.json(snapshot)
);

app.all('*', (c) => {
	const url = new URL(c.req.url);
	const target = resolveLink(url, selections, redirects);
	if (target) {
		return Response.redirect(new URL(target, url.origin), 302);
	}
	return servePage(c.req.raw, url.pathname, c.env.ASSETS);
});

export default app;
