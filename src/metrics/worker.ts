import { CLOUD_INIT_PATH } from '@/lib/fit-cloud-init.ts';
import { origin } from '@/site.ts';
import { formRequestError, isRecord, readBoundedJson } from '@/worker/form-request.ts';
import { dimensions, knownPage, knownSelection, recipeFor, templateFor } from './catalog.ts';
import type { Metric } from './protocol.ts';
import {
	actionFor,
	controls,
	copyOptions,
	demoAction,
	destinations,
	endpoint,
	filterOptions,
	fitSteps,
	gpus,
	hasFitTools,
	isCompatibilityGuide,
	pageMarks,
	pageType,
	visitId,
} from './protocol.ts';

export interface MetricsEnv {
	ATTRIBUTION_LIMIT?: { limit: (options: { key: string }) => Promise<{ success: boolean }> };
	ATTRIBUTION_QUEUE?: {
		send: (body: unknown) => Promise<void>;
		sendBatch: (messages: { body: unknown }[]) => Promise<void>;
	};
	RECIPES_METRICS?: {
		writeDataPoint: (point: { indexes: string[]; blobs: string[]; doubles: number[] }) => void;
	};
}

const maxBytes = 1024;
const automatedAgent = /bot\b|crawler|spider|headlesschrome|preview|curl\/|wget\//iu;
const speculativePurpose = /prefetch|prerender/iu;
const sha256Hex = /^[a-f0-9]{64}$/u;
const fields = [
	'page',
	'type',
	'id',
	'target',
	'model',
	'selection',
	'modified',
	'gpu',
	'estimate',
	'engine',
	'chosen',
	'visit',
	'start',
	'option',
	'counted',
];
const types = ['view', 'impression', 'click', 'change', 'copy', 'expand', 'collapse', 'fit'];
const receipt = (at: number) => ({
	v: 1,
	at: Math.floor(at / 60_000) * 60_000,
	delivery: crypto.randomUUID(),
});
const response = (status: number) =>
	new Response(null, { status, headers: { 'Cache-Control': 'no-store' } });

function optedOut(headers: Headers) {
	return headers.get('Sec-GPC') === '1' || headers.get('DNT') === '1';
}

function automated(request: Request) {
	const { cf } = request as Request & {
		cf?: { verifiedBotCategory?: string; botManagement?: { verifiedBot?: boolean } };
	};
	return (
		cf?.verifiedBotCategory?.trim() ||
		cf?.botManagement?.verifiedBot ||
		automatedAgent.test(request.headers.get('User-Agent') ?? '')
	);
}

type MetricFields = { [Key in keyof Metric]: string };

function hasMetricFields(value: unknown): value is MetricFields {
	return (
		isRecord(value) &&
		Object.hasOwn(value, 'page') &&
		Object.hasOwn(value, 'type') &&
		Object.hasOwn(value, 'id') &&
		Object.entries(value).every(
			([key, item]) => fields.includes(key) && typeof item === 'string' && !!item
		)
	);
}

function validTarget({ type, id, target, modified, gpu }: MetricFields) {
	if (type === 'impression') {
		if (id !== 'console' || target !== 'console' || !gpu) {
			return false;
		}
	} else if (
		target &&
		!(type === 'click' && (destinations.includes(target) || knownPage(target)))
	) {
		return false;
	}
	if (modified && !(type === 'click' || type === 'expand' || type === 'collapse')) {
		return false;
	}
	if (modified && modified !== 'modifier' && modified !== 'middle') {
		return false;
	}
	return !gpu || (target === 'console' && gpus.some((count) => count === gpu));
}

function validControl({ page, type, id, estimate, gpu, engine, chosen }: MetricFields) {
	if ((type === 'fit' || estimate) && !hasFitTools(page)) {
		return false;
	}
	if (estimate && !(gpu && id === 'console' && estimate === '1')) {
		return false;
	}
	if (type !== 'fit') {
		return (
			!(engine || chosen) && (type === 'view' ? id === pageType(page) : controls.includes(id))
		);
	}
	if (!fitSteps.includes(id)) {
		return false;
	}
	if (id.startsWith('fit_') || id === 'no_fit') {
		return (engine === 'vllm' || engine === 'sglang') && (!chosen || chosen === '1');
	}
	return !(engine || chosen);
}

function validInteraction(event: MetricFields): event is Metric {
	const { page, type, id, option, start } = event;
	if (!(knownPage(page) && types.includes(type) && validTarget(event) && validControl(event))) {
		return false;
	}
	if (start && start !== '1') {
		return false;
	}
	if (!option) {
		return true;
	}
	const options = type === 'change' ? filterOptions : copyOptions;
	return (
		(type === 'click' || type === 'copy' || type === 'change') &&
		Object.hasOwn(options, id) &&
		options[id].includes(option)
	);
}

function validMetric(event: unknown): event is Metric {
	if (!(hasMetricFields(event) && validInteraction(event) && knownSelection(event))) {
		return false;
	}
	const { visit, start, type } = event;
	if (event.counted) {
		const marks = pageMarks(event);
		if (!visit || event.counted.split(',').some((mark) => !marks.includes(mark))) {
			return false;
		}
	}
	if (!visit) {
		return !start;
	}
	if (!visitId.test(visit)) {
		return false;
	}
	if (actionFor(event)) {
		return true;
	}
	return !start && (type === 'view' || !!demoAction(event));
}

function recipeAction(event: Metric) {
	if (event.type === 'view' && ['configuration', 'model', 'inspect', 'demo'].includes(event.id)) {
		return 'loaded';
	}
	// Model page views already count the embedded recipe's initial load.
	if (
		event.type === 'fit' &&
		(event.id === 'failed' ||
			event.id === 'search' ||
			(event.id === 'loaded' && event.page === '/import'))
	) {
		return event.id;
	}
	switch (actionFor(event)) {
		case 'recipe':
			return event.target ? 'search' : undefined;
		case 'rent_recipe':
			return 'rent_click';
		case 'console':
			return 'console';
		case 'cloud_copy':
			return 'cloud_copy';
		case 'cloud_download':
			return 'cloud_download';
		case 'launch_copy':
			return 'launch_copy';
		default:
			return;
	}
}

function addFitCounters(event: Metric, metrics: string[]) {
	if (event.engine) {
		metrics.push(event.engine);
		if (event.chosen) {
			metrics.push(`choose_${event.engine}`);
		}
		if (event.id === 'no_fit') {
			metrics.push('no_fit');
		}
	} else if (
		event.id === 'invalid' ||
		event.id.startsWith('recipe_') ||
		event.id.startsWith('model_')
	) {
		metrics.push(event.id);
	}
}

function counters(event: Metric) {
	// Keep guide landings and clicks, but don't include them in the rental funnel.
	if (isCompatibilityGuide(event.page)) {
		return [];
	}
	const metrics: string[] = [];
	if (event.type === 'view' && event.page !== '/security' && event.id !== 'docs') {
		metrics.push('view');
	}
	if (event.start) {
		metrics.push('start');
	}
	if (event.type === 'fit') {
		addFitCounters(event, metrics);
	}
	if (event.visit || event.type === 'impression') {
		const counted = event.counted?.split(',');
		for (const mark of pageMarks(event)) {
			if (!counted?.includes(mark)) {
				metrics.push(mark);
			}
		}
	}
	return metrics;
}

function messages(event: Metric, selection?: string) {
	const { page, visit } = event;
	const at = Date.now();
	const placement = page === '/' ? 'homepage' : 'standalone';
	const batch: { body: unknown }[] = [];
	// A product referral, not a paid acquisition. Never accept campaign fields,
	// arrival, signup, provisioning or billing claims from a public client.
	if (visit && event.type === 'view') {
		// hotOS accepts only inference engines in recipe_count. Identify a
		// training landing by its published selection, never a client-supplied ID.
		const creative = event.id === 'training' ? selection : event.id;
		batch.push({
			body: {
				v: 1,
				kind: 'landing_view',
				visit,
				at,
				source: 'recipes',
				medium: 'referral',
				campaign: 'mi300x',
				creative,
				term: '',
				country: 'XX',
				device: 'unknown',
			},
		});
	}
	const demo = demoAction(event);
	if (visit && demo) {
		batch.push({ body: { v: 1, kind: 'demo_action', visit, at, action: demo } });
	}
	const action = actionFor(event);
	if (visit && action && !demo) {
		batch.push({
			body: {
				v: 1,
				kind: 'model_fit',
				visit,
				at,
				placement,
				action,
				...(event.start && { start: crypto.randomUUID() }),
			},
		});
		if (event.target === 'console') {
			batch.push({ body: { v: 1, kind: 'console_click', visit, at } });
		}
	}
	// Delivery receipts deduplicate queue retries, not visitors. Never attach
	// a visit, request or caller-supplied model metadata to aggregate counts.
	const metrics = counters(event);
	if (metrics.length) {
		batch.push({
			body: { ...receipt(at), kind: 'fit_count', placement, metrics, rentAvailable: true },
		});
	}
	const demand = recipeAction(event);
	const recipe = demand && selection && recipeFor(selection);
	if (recipe) {
		batch.push({
			body: { ...receipt(at), kind: 'recipe_count', placement, ...recipe, action: demand },
		});
	}
	return batch;
}

function earlyResponse(request: Request) {
	const invalid = formRequestError(request);
	if (invalid) {
		return response(invalid);
	}
	const h = request.headers;
	if (
		request.url !== origin + endpoint ||
		h.has('Cookie') ||
		h.has('Authorization') ||
		h.has('Referer')
	) {
		return response(400);
	}
	if (optedOut(h) || automated(request)) {
		return response(204);
	}
	if (Number(h.get('Content-Length')) > maxBytes) {
		return response(413);
	}
}

export async function handleMetrics(request: Request, env: MetricsEnv): Promise<Response> {
	const early = earlyResponse(request);
	if (early) {
		return early;
	}
	if (!(env.ATTRIBUTION_LIMIT && env.ATTRIBUTION_QUEUE && env.RECIPES_METRICS)) {
		return response(503);
	}
	try {
		// Edge throttling only; no IP, UA or other request headers enter either sink.
		const key = request.headers.get('CF-Connecting-IP') ?? 'unknown';
		if (!(await env.ATTRIBUTION_LIMIT.limit({ key })).success) {
			return response(429);
		}
		let event: unknown;
		try {
			event = await readBoundedJson(request, maxBytes);
		} catch (error) {
			return response(error instanceof RangeError ? 413 : 400);
		}
		if (!validMetric(event)) {
			return response(400);
		}
		const { model, selection, engine, gpu } = dimensions(event);
		const batch = messages(event, selection);
		if (batch.length) {
			await env.ATTRIBUTION_QUEUE.sendBatch(batch);
		}
		const target = event.target ?? '';
		env.RECIPES_METRICS.writeDataPoint({
			indexes: [event.type],
			blobs: [
				event.id,
				pageType(event.page) ?? '',
				pageType(target) ?? target,
				model ?? '',
				selection ?? '',
				engine ?? '',
				event.modified ?? '',
				event.option ?? '',
			],
			doubles: [1, gpu],
		});
		return response(204);
	} catch {
		return response(503);
	}
}

function cloudInitFile(params: URLSearchParams, demo: boolean) {
	if (demo) {
		return 'private';
	}
	const omp = params.get('omp') === '1';
	if (params.get('node') === '1') {
		return omp ? 'node2_omp' : 'node2';
	}
	return omp ? 'omp' : 'standard';
}

// Called only after a published boot template has been validated and rendered.
// hotOS joins non-browser template fetches to independently verified VM starts.
// Browser downloads are counted by the opt-out-aware client, never by this
// endpoint: verification fetches and link previews are not provisioning.
export async function countCloudInit(request: Request, reply: Response, env: MetricsEnv) {
	if (
		!(env.ATTRIBUTION_QUEUE && env.ATTRIBUTION_LIMIT) ||
		request.method !== 'GET' ||
		reply.status !== 200 ||
		!reply.body ||
		request.headers.has('Sec-Fetch-Dest') ||
		request.headers.has('Sec-Fetch-Mode') ||
		optedOut(request.headers) ||
		['Sec-Purpose', 'Purpose'].some((name) =>
			speculativePurpose.test(request.headers.get(name) ?? '')
		)
	) {
		return;
	}
	const url = new URL(request.url);
	if (url.origin !== origin) {
		return;
	}
	try {
		const params = url.searchParams;
		const demo = url.pathname !== CLOUD_INIT_PATH;
		const recipe = templateFor(params, demo ? url.pathname : undefined);
		if (!recipe) {
			return;
		}
		const sha256 = reply.headers.get('X-Content-SHA256');
		if (!(sha256 && sha256Hex.test(sha256))) {
			return;
		}
		const key = `cloud-init:${request.headers.get('CF-Connecting-IP') ?? 'unknown'}`;
		if (!(await env.ATTRIBUTION_LIMIT.limit({ key })).success) {
			return;
		}
		const file = cloudInitFile(params, demo);
		await env.ATTRIBUTION_QUEUE.send({
			...receipt(Date.now()),
			kind: 'cloud_init_count',
			...recipe,
			action: 'yaml_load',
			file,
			sha256,
		});
	} catch {
		// Analytics failure must never change the successful original boot-file response.
	}
}
