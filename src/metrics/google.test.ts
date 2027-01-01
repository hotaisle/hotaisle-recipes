import { expect, test } from 'bun:test';
import { origin } from '@/site.ts';
import { measurementFrame } from '@/worker/measurement.ts';
import { framePath, googleEvent } from './google.ts';

const page = '/models/deepseek-r1-0528/4/sglang/sglang-deepseek-r1-0528';
const visit = 'a3'.repeat(16);
const excludedFields = /private|rental_created|console_loaded/u;
const bootstrap = /<script>(?<script>[^<]+)<\/script>/u;
const unsafePolicy = /allow-same-origin|unsafe-inline|unsafe-eval/u;

test('GA4 distinguishes intent and copies without exporting Console join keys or private input', () => {
	const metric = {
		page,
		id: 'console',
		type: 'click',
		visit,
		target: 'console',
		search: 'private',
		start: '1',
	} as const;
	const event = googleEvent(metric, 'DeepSeek');
	expect(event.name).toBe('recipes_console_click');
	expect(event.parameters).toMatchObject({
		page_location: origin + page,
		page_referrer: '',
		gpu_count: '4',
		recipe_model: 'deepseek-r1-0528',
		recipe_selection: 'sglang-deepseek-r1-0528',
		inference_engine: 'sglang',
	});
	expect(JSON.stringify(event)).not.toContain(visit);
	expect(JSON.stringify(event)).not.toMatch(excludedFields);
	expect(
		googleEvent({ page, id: 'copy-prompt', type: 'copy', option: 'text-release' }, 'DeepSeek')
	).toMatchObject({
		name: 'recipes_copy',
		parameters: { control: 'copy-prompt', control_option: 'text-release' },
	});
});

test.each([
	['', '8', '8'],
	['/1', '1', '1'],
	['/2', '2', '2'],
	['/4', '4', '4'],
	['/4-of-8', '4-of-8', '8'],
])('GA4 identifies the selected tinygrad%s recipe and its billed GPUs', (suffix, width, billed) => {
	const path = `/training/tinygrad${suffix}`;
	const expected = {
		recipe_model: 'anvil2',
		recipe_selection: `tinygrad-${width}`,
		inference_engine: 'tinygrad',
		gpu_count: billed,
	};
	const view = googleEvent({ page: path, id: 'training', type: 'view' }, 'Training');
	expect(view).toMatchObject({
		name: 'page_view',
		parameters: { page_location: origin + path, ...expected },
	});
	const click = googleEvent(
		{ page: '/training', id: 'training', type: 'click', target: path },
		'Training'
	);
	expect(click.parameters).toMatchObject({ destination: 'training', ...expected });
});

test('the training directory never inherits a recipe or an eight-GPU default', () => {
	const view = googleEvent(
		{ page: '/training', type: 'view', id: 'training-directory' },
		'Training'
	);
	const click = googleEvent(
		{
			page,
			type: 'click',
			id: 'training',
			target: '/training',
			model: 'deepseek-r1-0528',
			gpu: '4',
			engine: 'sglang',
			selection: 'sglang-deepseek-r1-0528',
		},
		'DeepSeek'
	);
	expect(view.parameters.page_kind).toBe('training-directory');
	expect(click.parameters.destination).toBe('training-directory');
	for (const { parameters } of [view, click]) {
		expect(parameters.recipe_model).toBeUndefined();
		expect(parameters.recipe_selection).toBeUndefined();
		expect(parameters.gpu_count).toBeUndefined();
		expect(parameters.inference_engine).toBeUndefined();
	}
});

test('a GPU or engine switch is attributed to the destination, not the previous configuration', () => {
	const click = {
		type: 'click',
		page,
		id: 'gpu',
		model: 'deepseek-r1-0528',
		gpu: '4',
		engine: 'sglang',
		selection: 'sglang-deepseek-r1-0528',
	} as const;
	const next = googleEvent(
		{ ...click, target: '/models/gpt-oss-120b/1/vllm/vllm-gpt-oss-120b' },
		'DeepSeek'
	);
	expect(next.parameters).toMatchObject({
		recipe_model: 'gpt-oss-120b',
		gpu_count: '1',
		inference_engine: 'vllm',
		recipe_selection: 'vllm-gpt-oss-120b',
	});
	const estimate = googleEvent(
		{ ...click, target: '/models/qwen3-8b/inspect/qwen3-8b' },
		'DeepSeek'
	);
	expect(estimate.parameters.recipe_selection).toBe('qwen3-8b');
	expect(estimate.parameters.inference_engine).toBeUndefined();
	expect(estimate.parameters.gpu_count).toBeUndefined();
});

test('import navigation drops prior recipe dimensions and fit results reflect the selected engine and size', () => {
	const enter = googleEvent(
		{
			page,
			type: 'click',
			id: 'import',
			target: '/import',
			selection: 'sglang-deepseek-r1-0528',
		},
		'DeepSeek'
	);
	expect(enter.parameters.destination).toBe('import');
	expect(enter.parameters.recipe_selection).toBeUndefined();
	expect(enter.parameters.recipe_model).toBeUndefined();
	for (const path of ['/import', page, '/models/qwen3-8b/inspect/qwen3-8b']) {
		const fit = googleEvent(
			{ page: path, id: 'fit_2', type: 'fit', engine: 'vllm', visit },
			'Fit'
		);
		expect(fit.parameters).toMatchObject({ gpu_count: '2', inference_engine: 'vllm' });
		expect(JSON.stringify(fit)).not.toContain(visit);
		const none = googleEvent({ page: path, id: 'no_fit', type: 'fit', engine: 'vllm' }, 'Fit');
		expect(none.parameters.gpu_count).toBeUndefined();
	}
});

test('a private inference selection keeps the demo distinct from the standard model recipe', () => {
	const click = {
		page,
		id: 'demo',
		type: 'click',
		target: '/private-inference/qwen3',
		visit,
	} as const;
	expect(googleEvent(click, 'DeepSeek').parameters).toMatchObject({
		destination: 'demo',
		recipe_selection: 'demo-qwen3',
		gpu_count: '1',
		inference_engine: 'vllm',
	});
});

test('only the dedicated, same-site, opaque frame can load the Google tag', async () => {
	const url = origin + framePath;
	const frame = (extra: Record<string, string> = {}, target = url) =>
		measurementFrame(
			new Request(target, {
				headers: { 'Sec-Fetch-Dest': 'iframe', 'Sec-Fetch-Site': 'same-origin', ...extra },
			})
		);
	for (const blocked of [
		frame({ DNT: '1' }),
		frame({ 'Sec-GPC': '1' }),
		frame({ 'Sec-Fetch-Site': 'cross-site' }),
		frame({ 'Sec-Fetch-Dest': 'document' }),
		frame({}, `${url}?private`),
		frame({}, `http://localhost${framePath}`),
	]) {
		expect(blocked.status).toBe(404);
	}
	const response = frame();
	const script = bootstrap.exec(await response.text())?.groups?.script;
	if (!script) {
		throw new Error('Missing analytics frame bootstrap');
	}
	const policy = response.headers.get('Content-Security-Policy');
	expect(policy).toContain(`'sha256-${Bun.SHA256.hash(script, 'base64')}'`);
	expect(policy).toContain("sandbox allow-scripts; frame-ancestors 'self'");
	expect(policy).not.toMatch(unsafePolicy);
});
