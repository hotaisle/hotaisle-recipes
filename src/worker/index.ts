import redirects from '@/generated/redirects.json';
import selections from '@/generated/selections.json';
import { CLOUD_INIT_PATH } from '@/lib/fit-cloud-init.ts';
import { MODEL_LOOKUP_PATH } from '@/lib/fit-models.ts';
import { framePath } from '@/metrics/google.ts';
import type { MetricsEnv } from '@/metrics/worker.ts';
import { countCloudInit, handleMetrics } from '@/metrics/worker.ts';
import { resolveLink } from '@/routing.ts';
import { handleFitCloudInit } from './fit-cloud-init.ts';
import { servePage } from './markdown.ts';
import { measurementFrame } from './measurement.ts';
import type { ModelFitBindings } from './model-fit.ts';
import { handleModelFit } from './model-fit.ts';

export { ModelFitLimiter } from './model-fit-limiter.ts';

interface Env extends ModelFitBindings, MetricsEnv {
	ASSETS: FetcherLike;
}
interface Context {
	waitUntil: (task: Promise<unknown>) => void;
}

export default {
	async fetch(request: Request, env: Env, ctx: Context) {
		const url = new URL(request.url);
		const demo =
			url.pathname.startsWith('/private-inference/') && url.pathname.endsWith('.yaml');
		if (demo || url.pathname === CLOUD_INIT_PATH) {
			const reply = handleFitCloudInit(
				request,
				url.searchParams,
				demo ? url.pathname : undefined
			);
			ctx.waitUntil(countCloudInit(request, reply, env));
			return reply;
		}
		switch (url.pathname) {
			case framePath:
				return measurementFrame(request);
			case '/api/metrics':
				return await handleMetrics(request, env);
			case MODEL_LOOKUP_PATH:
				return await handleModelFit(request, env);
			default: {
				const target = resolveLink(url, selections, redirects);
				if (target) {
					return Response.redirect(new URL(target, url.origin), 302);
				}
				return await servePage(request, url.pathname, env.ASSETS);
			}
		}
	},
};
