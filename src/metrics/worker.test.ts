import { expect, test } from 'bun:test';
import { SHA256 } from 'bun';
import { modelCloudInitPath } from '@/lib/fit-cloud-init.ts';
import { FIT_MODELS } from '@/lib/fit-models.ts';
import { RECIPES, recipePath } from '@/lib/inference-recipes.ts';
import { DEFAULT_FIT_SETTINGS } from '@/lib/model-fit.ts';
import { origin } from '@/site.ts';
import { handleFitCloudInit } from '@/worker/fit-cloud-init.ts';
import worker from '@/worker/index.ts';
import type { MetricsEnv } from './worker.ts';
import { countCloudInit, handleMetrics } from './worker.ts';

const visit = '1234567890abcdef1234567890abcdef';
const configuration = '/models/deepseek-r1-0528/4/sglang/sglang-deepseek-r1-0528';
const identifyingHeaders = /192\.0\.2\.25|sensitive-agent/u;
const launchActions = /launch_copy|rental_created|console_click/u;
const recipeDemand = /rent_recipe|recipe_count/u;
const excludedBootFields = /hotManager|visit|rental_created|https:/u;
const cta = {
	type: 'click',
	page: configuration,
	id: 'console',
	target: 'console',
	gpu: '4',
	visit,
	start: '1',
};
const view = { type: 'view', page: '/', id: 'catalog', visit };
const request = (
	body: unknown,
	extra: Record<string, string> = {},
	url = `${origin}/api/metrics`
) =>
	new Request(url, {
		method: 'POST',
		body: JSON.stringify(body),
		headers: { 'Content-Type': 'application/json', Origin: origin, ...extra },
	});

function capture(allowed = true) {
	const events: unknown[] = [];
	const points: unknown[] = [];
	const env: MetricsEnv = {
		ATTRIBUTION_LIMIT: { limit: () => Promise.resolve({ success: allowed }) },
		ATTRIBUTION_QUEUE: {
			send(body) {
				events.push(body);
				return Promise.resolve();
			},
			sendBatch(messages) {
				for (const { body } of messages) {
					events.push(body);
				}
				return Promise.resolve();
			},
		},
		RECIPES_METRICS: {
			writeDataPoint(point) {
				points.push(point);
			},
		},
	};
	const submit = async (payload: unknown, status = 204) => {
		expect((await handleMetrics(request(payload), env)).status).toBe(status);
	};
	return { events, points, env, submit };
}

test('links a scoped landing and Console intent without asserting an arrival, allocation or payment', async () => {
	const { events, points, env } = capture();
	const headers = { 'User-Agent': 'sensitive-agent', 'CF-Connecting-IP': '192.0.2.25' };
	expect((await handleMetrics(request(view, headers), env)).status).toBe(204);
	expect((await handleMetrics(request(cta, headers), env)).status).toBe(204);
	const at = expect.any(Number);
	const delivery = expect.any(String);
	expect(events).toEqual([
		{
			v: 1,
			kind: 'landing_view',
			visit,
			at,
			source: 'recipes',
			medium: 'referral',
			campaign: 'mi300x',
			creative: 'catalog',
			term: '',
			country: 'XX',
			device: 'unknown',
		},
		{
			v: 1,
			kind: 'fit_count',
			placement: 'homepage',
			at,
			delivery,
			metrics: ['view'],
			rentAvailable: true,
		},
		{
			v: 1,
			kind: 'model_fit',
			visit,
			at,
			placement: 'standalone',
			start: expect.any(String),
			action: 'rent_recipe',
		},
		{ v: 1, kind: 'console_click', visit, at },
		{
			v: 1,
			kind: 'fit_count',
			placement: 'standalone',
			at,
			delivery,
			rentAvailable: true,
			metrics: ['start', 'handoff', 'console', 'rent_view', 'rent_click', 'rent_recipe'],
		},
		{
			v: 1,
			kind: 'recipe_count',
			placement: 'standalone',
			at,
			delivery,
			action: 'rent_click',
			model: 'deepseek-ai/DeepSeek-R1-0528',
			recipe: 'sglang-deepseek-r1-0528',
			engine: 'SGLang',
			label: expect.any(String),
			testedAt: expect.anything(),
		},
	]);
	expect(points[1]).toEqual({
		indexes: ['click'],
		doubles: [1, 4],
		blobs: [
			'console',
			'configuration',
			'console',
			'deepseek-r1-0528',
			'sglang-deepseek-r1-0528',
			'sglang',
			'',
			'',
		],
	});
	expect(JSON.stringify(points)).not.toContain(visit);
	expect(JSON.stringify([points, events])).not.toMatch(identifyingHeaders);
});

test('a compatibility page has no recipe, GPU count or memory calculator', async () => {
	const { points, submit, events } = capture();
	const page = '/models/trellis-3';
	const guide = { type: 'view', page, id: 'model', visit };
	await submit(guide);
	await submit({ ...guide, selection: 'sglang-deepseek-r1-0528' }, 400);
	await submit({ ...guide, model: 'deepseek-r1-0528' }, 400);
	await submit({ ...cta, page }, 400);
	await submit({ ...cta, model: 'trellis-3' }, 400);
	await submit({ type: 'fit', page, id: 'fit_1', engine: 'vllm' }, 400);
	expect(events).toEqual([expect.objectContaining({ kind: 'landing_view', creative: 'model' })]);
	expect(points).toEqual([
		{
			indexes: ['view'],
			doubles: [1, 0],
			blobs: ['model', 'model', '', 'trellis-3', '', '', '', ''],
		},
	]);
});

test('catalog links attribute the destination without inventing a recipe for a guide', async () => {
	const { points, submit } = capture();
	const click = {
		type: 'click',
		page: '/',
		id: 'model',
		model: 'trellis-3',
		target: '/models/trellis-3',
	};
	await submit(click);
	await submit({ ...click, target: configuration }, 400);
	expect(points).toMatchObject([
		{ doubles: [1, 0], blobs: ['model', 'catalog', 'model', 'trellis-3', '', '', '', ''] },
	]);
});

test('only a completed private demo prompt copy is a hotOS demo action', async () => {
	const { env, events } = capture();
	const prompt = { page: '/private-inference/qwen3', type: 'copy', id: 'copy-prompt', visit };
	expect((await handleMetrics(request({ ...prompt, page: configuration }), env)).status).toBe(
		400
	);
	expect((await handleMetrics(request({ ...prompt, type: 'click' }), env)).status).toBe(400);
	expect((await handleMetrics(request(prompt), env)).status).toBe(204);
	expect(events).toEqual([
		{ v: 1, kind: 'demo_action', at: expect.any(Number), visit, action: 'prompt_copy' },
	]);
});

test('counts a visible offer and a later click as a single exposed page without any arrival claim', async () => {
	const { events, env } = capture();
	const impression = {
		type: 'impression',
		id: 'console',
		page: configuration,
		target: 'console',
		gpu: '4',
	};
	await handleMetrics(request(impression), env);
	await handleMetrics(request({ ...cta, counted: 'rent_view' }), env);
	const counts = events.flatMap((e) =>
		e && typeof e === 'object' && 'metrics' in e && Array.isArray(e.metrics) ? e.metrics : []
	);
	expect(counts).toEqual([
		'rent_view',
		'start',
		'handoff',
		'console',
		'rent_click',
		'rent_recipe',
	]);
	expect(events[0]).not.toHaveProperty('visit');
	expect(JSON.stringify(events)).not.toContain('console_loaded');
});

test('resolves the selected catalog target, including an inspect-only choice; copies are not launches', async () => {
	const { events, points, submit } = capture();
	const click = {
		type: 'click',
		id: 'model',
		page: '/',
		target: configuration,
		modified: 'middle',
		visit,
	};
	const inspect = { type: 'view', id: 'inspect', page: '/models/qwen3-8b/inspect/qwen3-8b' };
	await submit(click);
	await submit(inspect);
	await submit({ type: 'copy', id: 'copy-prompt', page: configuration });
	expect(points[0]).toMatchObject({
		doubles: [1, 4],
		blobs: [
			'model',
			'catalog',
			'configuration',
			'deepseek-r1-0528',
			'sglang-deepseek-r1-0528',
			'sglang',
			'middle',
			'',
		],
	});
	expect(points[1]).toMatchObject({ doubles: [1, 0] });
	expect(events).toContainEqual(
		expect.objectContaining({
			kind: 'recipe_count',
			action: 'search',
			recipe: 'sglang-deepseek-r1-0528',
		})
	);
	expect(JSON.stringify(events)).not.toMatch(launchActions);
});

test.each([
	['', '8', '8'],
	['/1', '1', '1'],
	['/2', '2', '2'],
	['/4', '4', '4'],
	['/4-of-8', '4-of-8', '8'],
])(
	'counts a tinygrad%s landing once with its active selection and billed GPUs',
	async (suffix, width, billed) => {
		const { events, points, env } = capture();
		const event = { ...view, page: `/training/tinygrad${suffix}`, id: 'training' };
		expect((await handleMetrics(request(event), env)).status).toBe(204);
		expect(points).toEqual([
			{
				indexes: ['view'],
				doubles: [1, Number(billed)],
				blobs: [
					'training',
					'training',
					'',
					'anvil2',
					`tinygrad-${width}`,
					'tinygrad',
					'',
					'',
				],
			},
		]);
		expect(events).toEqual([
			expect.objectContaining({ kind: 'landing_view', creative: `tinygrad-${width}`, visit }),
			expect.objectContaining({
				kind: 'fit_count',
				metrics: ['view'],
				placement: 'standalone',
			}),
		]);
	}
);

test('clears recipe dimensions on directory visits, then attributes selections to the destination', async () => {
	const { events, points, submit } = capture();
	const directory = { ...view, page: '/training', id: 'training-directory' };
	const enter = {
		type: 'click',
		page: configuration,
		id: 'training',
		target: '/training',
		selection: 'sglang-deepseek-r1-0528',
	};
	const select = {
		type: 'click',
		page: '/training',
		id: 'training',
		target: '/training/tinygrad/4-of-8',
		visit,
		start: '1',
	};
	await submit(enter);
	await submit(directory);
	await submit(select);
	expect(points).toMatchObject([
		{
			doubles: [1, 0],
			blobs: ['training', 'configuration', 'training-directory', '', '', '', '', ''],
		},
		{
			doubles: [1, 0],
			blobs: ['training-directory', 'training-directory', '', '', '', '', '', ''],
		},
		{
			doubles: [1, 8],
			blobs: [
				'training',
				'training-directory',
				'training',
				'anvil2',
				'tinygrad-4-of-8',
				'tinygrad',
				'',
				'',
			],
		},
	]);
	expect(events).toEqual([
		expect.objectContaining({ kind: 'landing_view', creative: 'training-directory' }),
		expect.objectContaining({ kind: 'fit_count', metrics: ['view'] }),
		expect.objectContaining({ kind: 'model_fit', action: 'recipe', visit }),
		expect.objectContaining({ kind: 'fit_count', metrics: ['start'] }),
	]);
});

test('import navigation, lookup and estimates do not inherit catalog recipe demand', async () => {
	const { submit, events, points } = capture();
	const page = '/import';
	await submit({
		type: 'click',
		id: 'import',
		page: configuration,
		target: page,
		selection: 'sglang-deepseek-r1-0528',
	});
	await submit({ ...view, page, id: 'import' });
	await submit({ page, type: 'fit', id: 'model_started', visit, start: '1' });
	await submit({ page, type: 'fit', id: 'model_success' });
	await submit({ page, type: 'fit', id: 'fit_2', engine: 'vllm', chosen: '1', visit });
	await submit({ ...cta, page, gpu: '2', estimate: '1' });
	expect(points[0]).toMatchObject({
		doubles: [1, 0],
		blobs: ['import', 'configuration', 'import', '', '', '', '', ''],
	});
	expect(points[4]).toMatchObject({
		doubles: [1, 2],
		blobs: ['fit_2', 'import', '', '', '', 'vllm', '', ''],
	});
	expect(events).toContainEqual(
		expect.objectContaining({ kind: 'landing_view', creative: 'import' })
	);
	expect(events).toContainEqual(expect.objectContaining({ kind: 'model_fit', action: 'lookup' }));
	expect(events).toContainEqual(
		expect.objectContaining({
			kind: 'fit_count',
			metrics: ['vllm', 'choose_vllm', 'calculated'],
		})
	);
	expect(events).toContainEqual(
		expect.objectContaining({ kind: 'model_fit', action: 'rent_estimate' })
	);
	expect(JSON.stringify(events)).not.toContain('recipe_count');
});

test.each([configuration, '/models/deepseek-r1-0528', '/models/qwen3-8b/inspect/qwen3-8b'])(
	'attributes embedded calculations and estimate handoffs on %s to the result, not the default GPU count',
	async (page) => {
		const { submit, events, points } = capture();
		await submit({ page, type: 'fit', id: 'fit_2', engine: 'vllm', visit, start: '1' });
		await submit({
			page,
			type: 'fit',
			id: 'no_fit',
			engine: 'sglang',
			visit,
			counted: 'calculated',
		});
		await submit({
			page,
			type: 'impression',
			target: 'console',
			id: 'console',
			gpu: '2',
			estimate: '1',
		});
		await submit({ ...cta, page, gpu: '2', estimate: '1', counted: 'rent_view' });
		expect(points[0]).toMatchObject({ doubles: [1, 2] });
		expect(points[1]).toMatchObject({ doubles: [1, 0] });
		expect(events).toContainEqual(
			expect.objectContaining({ kind: 'model_fit', action: 'fit_2' })
		);
		expect(events).toContainEqual(
			expect.objectContaining({ kind: 'fit_count', metrics: ['sglang', 'no_fit'] })
		);
		expect(events).toContainEqual(
			expect.objectContaining({ kind: 'model_fit', action: 'rent_estimate' })
		);
		expect(JSON.stringify(events)).not.toMatch(recipeDemand);
	}
);

test('an untested replacement launcher does not attribute demand to an earlier test', async () => {
	const { submit, events } = capture();
	const selection = 'vllm-inclusionai-ling-3.2-air-default';
	const page = `/models/inclusionai-ling-3-2-air/1/vllm/${selection}`;
	await submit({ type: 'view', page, id: 'configuration' });
	await submit({ type: 'copy', page, id: 'copy-command', selection, visit });
	for (const action of ['loaded', 'launch_copy']) {
		expect(events).toContainEqual(
			expect.objectContaining({
				kind: 'recipe_count',
				action,
				recipe: selection,
				testedAt: null,
			})
		);
	}
});

test('copying measured settings records the interaction but not a launch', async () => {
	const { submit, events, points } = capture();
	await submit({
		type: 'copy',
		page: configuration,
		id: 'copy-command',
		selection: 'sglang-deepseek-r1-0528',
		option: 'measured-recipe',
	});
	expect(points).toHaveLength(1);
	expect(events).toEqual([]);
});

test('initializing embedded launch tools does not double-count a model view as a second recipe load', async () => {
	const { submit, events } = capture();
	const selection = 'sglang-deepseek-r1-0528';
	await submit({ type: 'view', page: configuration, id: 'configuration' });
	await submit({ type: 'fit', page: configuration, id: 'loaded', selection });
	await submit({ type: 'copy', page: configuration, id: 'copy-command', selection, visit });
	expect(events).toEqual([
		expect.objectContaining({ kind: 'fit_count', metrics: ['view'] }),
		expect.objectContaining({ kind: 'recipe_count', recipe: selection, action: 'loaded' }),
		expect.objectContaining({ kind: 'model_fit', action: 'launch_copy', visit }),
		expect.objectContaining({ kind: 'fit_count', metrics: ['launch_copy'] }),
		expect.objectContaining({ kind: 'recipe_count', recipe: selection, action: 'launch_copy' }),
	]);
});

test.each([
	'/',
	'/workbench',
	'/security',
	'/training',
	'/training/tinygrad',
	'/private-inference/qwen3',
	'/models/secret',
])('rejects fit results and estimate handoffs on %s without a calculator', async (page) => {
	const { submit, events, points } = capture();
	await submit({ page, type: 'fit', id: 'model_started', visit }, 400);
	await submit({ page, type: 'fit', id: 'fit_4', engine: 'sglang', visit }, 400);
	await submit({ ...cta, page, estimate: '1' }, 400);
	expect(events).toEqual([]);
	expect(points).toEqual([]);
});

test('rejects injected dimensions, off-catalog IDs, bogus paths, and attempts to spoof server evidence', async () => {
	const { events, points, submit } = capture();
	const rejected = [
		{ ...cta, type: 'rental_created' },
		{ ...cta, kind: 'console_loaded' },
		{ ...cta, assignment: crypto.randomUUID() },
		{ ...cta, id: 'sign_in_success' },
		{ ...cta, target: 'https://console.hotaisle.app/?gpus=4' },
		{ ...cta, id: 'constructor' },
		{ ...cta, visit: 'not-a-reference' },
		{ ...cta, gpu: '3' },
		{ ...cta, counted: 'rental_created' },
		{ ...cta, type: 'impression' },
		{ page: '/import', type: 'copy', id: 'copy-command', option: 'release', visit },
		{ page: '/workbench', type: 'view', id: 'workbench' },
		{ page: '/', type: 'click', id: 'workbench', target: '/import' },
		{ ...cta, sha256: 'a'.repeat(64) },
		{ ...cta, selection: 'unknown-model' },
		{ type: 'view', id: 'configuration', page: configuration, selection: 'qwen3-8b' },
		{ ...cta, model: 'constructor' },
		{ ...cta, page: `${configuration}?auth=private` },
		{ ...cta, page: '/models/secret' },
		{ ...view, page: '/tinygrad', id: 'training' },
		{ ...view, page: '/training', id: 'training' },
		{ ...view, page: '/training/tinygrad/8', id: 'training' },
		{ ...cta, target: '/training/tinygrad/3' },
		{ ...cta, page: configuration.replace('/4/', '/2/') },
		{ ...cta, target: '/models/private/1/vllm/foo' },
		{ ...cta, model: 'qwen3-8b', selection: 'sglang-deepseek-r1-0528' },
		{ page: '/', type: 'change', id: 'search', option: 'private' },
		{ page: '/', type: 'change', id: 'gpu', option: ['1'] },
		{ page: '/', type: 'click', id: 'link', visit },
		{ page: '/import', type: 'fit', id: 'rental_created', visit },
		{ page: '/import', type: 'fit', id: 'fit_4', engine: 'private', visit },
		{ page: '/import', type: 'fit', id: 'model_started', engine: 'vllm', visit },
		{ page: configuration, type: 'fit', id: 'fit_4', visit },
		{ page: configuration, type: 'fit', id: 'fit_4', engine: 'sglang', selection: 'qwen3-8b' },
		{ ...cta, estimate: '1', id: 'history' },
		{ ...cta, estimate: 'private' },
	];
	await Promise.all(rejected.map((payload) => submit(payload, 400)));
	expect(events).toEqual([]);
	expect(points).toEqual([]);
});

test('enforces origin, credential-free requests, actual byte limits, opt-outs, bots and throttling before either sink', async () => {
	const { events, points, env } = capture();
	const bot = Object.assign(request(view), { cf: { botManagement: { verifiedBot: true } } });
	const rejected: [Request, number][] = [
		[request(view, { Origin: 'https://example.org' }), 403],
		[request(view, { 'Content-Type': 'text/plain' }), 415],
		[request(view, {}, `${origin}/api/metrics?user=private`), 400],
		[request(view, { Authorization: 'secret' }), 400],
		[request(view, { Cookie: 'auth=private' }), 400],
		[request(view, { Referer: origin }), 400],
		[request({ ...view, id: 'x'.repeat(2048) }, { 'Content-Length': '10' }), 413],
		[request(view, { DNT: '1' }), 204],
		[request(view, { 'Sec-GPC': '1' }), 204],
		[request(view, { 'User-Agent': 'Googlebot' }), 204],
		[bot, 204],
	];
	await Promise.all(
		rejected.map(async ([input, status]) => {
			expect((await handleMetrics(input, env)).status).toBe(status);
		})
	);
	expect(
		(
			await handleMetrics(request(cta), {
				...env,
				ATTRIBUTION_LIMIT: capture(false).env.ATTRIBUTION_LIMIT,
			})
		).status
	).toBe(429);
	expect(events).toEqual([]);
	expect(points).toEqual([]);
});

test.each(RECIPES)(
	'private boot pins fail closed without counting stale files, HEAD or previews: $slug',
	async (demo) => {
		const { env, events } = capture();
		const pending: Promise<unknown>[] = [];
		const url = `${origin}${recipePath(demo)}.yaml`;
		const get = (query = '', method = 'GET', headers?: Record<string, string>) =>
			worker.fetch(
				new Request(url + query, { method, headers }),
				{
					...env,
					ASSETS: {
						fetch: () =>
							Promise.reject(new Error('Must not bypass the boot file guard')),
					},
				},
				{
					props: {},
					waitUntil: (task) => pending.push(task),
					passThroughOnException() {
						throw new Error('Boot files must fail closed');
					},
				}
			);
		const file = await get('', 'GET', { 'Sec-Fetch-Dest': 'document' });
		const source = await file.text();
		expect(source).toStartWith('#cloud-config');
		expect(source).toContain(demo.revision);
		const sha256 = SHA256.hash(source, 'hex');
		const pin = `?sha256=${sha256}`;
		expect(file.headers.get('X-Content-SHA256')).toBe(sha256);
		const head = await get(pin, 'HEAD');
		expect(head.status).toBe(200);
		expect(head.body).toBeNull();
		expect(head.headers.get('X-Content-SHA256')).toBe(sha256);
		await Promise.all(
			['GET', 'HEAD'].map(async (method) => {
				expect((await get(`?sha256=${'0'.repeat(64)}`, method)).status).toBe(412);
				expect((await get(`${pin}&sha256=${sha256}`, method)).status).toBe(400);
				expect((await get('?token=sensitive', method)).status).toBe(400);
			})
		);
		expect((await get(pin, 'POST')).status).toBe(405);
		expect(await (await get(pin)).text()).toBe(source);
		await Promise.all(pending);
		expect(events).toMatchObject([
			{
				kind: 'cloud_init_count',
				recipe: `demo-${demo.slug}`,
				model: demo.model,
				file: 'private',
				sha256,
			},
		]);
	}
);

test('only the actual successfully delivered boot file establishes a digest for independent VM evidence', async () => {
	const { env, events, points } = capture();
	const preset = FIT_MODELS.find((model) => model.id === 'Qwen/Qwen3-8B');
	if (!preset) {
		throw new Error('Missing public preset');
	}
	const url = new URL(modelCloudInitPath(preset, DEFAULT_FIT_SETTINGS), origin);
	const get = new Request(url, {
		headers: { 'X-Content-SHA256': 'a'.repeat(64), 'User-Agent': 'hotManager' },
	});
	const reply = handleFitCloudInit(get, url.searchParams);
	await countCloudInit(new Request(url, { method: 'HEAD' }), reply, env);
	await countCloudInit(new Request(url, { headers: { 'Sec-Purpose': 'prefetch' } }), reply, env);
	await countCloudInit(new Request(url, { headers: { 'Sec-GPC': '1' } }), reply, env);
	await countCloudInit(
		new Request(url, { headers: { 'Sec-Fetch-Dest': 'document' } }),
		reply,
		env
	);
	await countCloudInit(
		new Request(url, {
			headers: { 'Sec-Fetch-Dest': 'empty', 'Sec-Fetch-Mode': 'same-origin' },
		}),
		reply,
		env
	);
	await countCloudInit(get, new Response('error', { status: 400 }), env);
	await countCloudInit(get, new Response('not a public template'), env);
	await countCloudInit(get, reply, {
		...env,
		ATTRIBUTION_LIMIT: capture(false).env.ATTRIBUTION_LIMIT,
	});
	await countCloudInit(get, reply, { ...env, ATTRIBUTION_LIMIT: undefined });
	await countCloudInit(get, reply, {
		...env,
		ATTRIBUTION_LIMIT: {
			limit: () => Promise.reject(new Error('offline')),
		},
	});
	expect(events).toEqual([]);
	const delivered = countCloudInit(get, reply, env);
	const digest = SHA256.hash(await reply.arrayBuffer(), 'hex');
	await delivered;
	expect(events).toMatchObject([
		{
			kind: 'cloud_init_count',
			action: 'yaml_load',
			file: 'standard',
			recipe: 'preset-vllm-bf16-qwen3-8b',
			sha256: digest,
		},
	]);
	expect(JSON.stringify(events)).not.toMatch(excludedBootFields);
	expect(points).toEqual([]);
});
