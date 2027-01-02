import { expect, test } from 'bun:test';
import { configurations, defaultConfig, models } from './catalog.ts';
import shortcuts from './generated/redirects.json';
import selections from './generated/selections.json';
import { catalogHardware } from './lib/fit-search.ts';
import { recipeMemory } from './lib/recipe-memory.ts';
import { resolveLink } from './routing.ts';
import { origin } from './site.ts';

function resolve(path: string) {
	return resolveLink(new URL(path, origin), selections, shortcuts);
}

test('Qwen FP8 has one two-server setup with distinct recipe, import and results-only links', () => {
	const model = models.find((entry) => entry.checkpoint === 'Qwen/Qwen3.8-2.4T-A95B-FP8');
	if (!model) {
		throw new Error('Missing two-server Qwen model');
	}
	const options = model.configs.map(({ hardware, engine, path, status }) => ({
		...hardware,
		engine,
		href: path,
		status,
		text: '',
	}));
	expect(catalogHardware(options)).toEqual({ label: '2 × 8', machine: 'Bare metal' });
	expect(options.map(({ engine, gpu, nodes }) => [engine, gpu, nodes])).toEqual(
		expect.arrayContaining([
			['SGLang', 8, 2],
			['vLLM', 8, 2],
			['ATOM', 8, 2],
		])
	);
	expect(model.configs.map((config) => config.reportStatus)).toEqual([
		'Tested run',
		'Tested run',
		'Tested run',
	]);
	const atom = model.configs.find(({ engine }) => engine === 'ATOM');
	expect(atom?.path).toContain('/inspect/');
	expect(atom?.status).toBe('Results only');
	expect(atom?.recipe).toBeUndefined();
	expect(atom?.tested).toBeFalse();
	expect(
		atom?.history?.events.some((event) => event.engine === 'ATOM' && event.throughput)
	).toBeTrue();
	const imported = model.configs.find(({ choice }) => choice.live);
	expect(imported?.path).toContain('/inspect/');
	expect(imported?.recipe).toBeUndefined();
	expect(imported?.history?.events.some((run) => run.sustained)).toBeTrue();
	expect(imported?.history?.eligibility).toMatchObject([
		{ kind: 'historical', blocker: 'multiNode', status: 'skipped' },
	]);
	for (const { history } of model.configs) {
		expect(history?.events.some((run) => run.blocker === 'multiNode')).toBeFalse();
	}
});

test('the SGLang pipeline reserves 16 GPUs but only replicates KV heads across TP8', () => {
	const recipe = configurations.find(({ id }) => id === 'sglang-qwen3-8-2-4t-a95b-fp8')?.recipe;
	if (!recipe) {
		throw new Error('Missing distributed SGLang recipe');
	}
	const fit = recipeMemory(recipe, 8192, 48);
	expect(fit?.capacity).toBe(3072);
	expect(fit?.cache).toBeCloseTo(102.3, 1);
	expect(fit?.remaining).toBeGreaterThan(0);
});

test('every saved selection and original guide setting restores the same model', () => {
	for (const model of models) {
		expect(resolve(`${model.path}/?context=4096&tab=history`)).toBe(
			`${defaultConfig(model).path}?context=4096&tab=history`
		);
		expect(resolve(model.path)).toBeUndefined();
		expect(resolve(`${model.path}?utm_source=docs`)).toBeUndefined();
		expect(resolve(`${model.path}?compare=1#history`)).toBeUndefined();
		for (const { id, path } of model.configs) {
			expect(resolve(`/?model=${id}&utm_source=docs`)).toBe(`${path}?utm_source=docs`);
			expect(resolve(`${model.path}?model=${id}`)).toBe(path);
			expect(resolve(`/workbench?model=${id}&from=${id}:details&context=4096`)).toBe(
				`${path}?context=4096`
			);
			expect(resolve(`/import?model=${id}`)).toBe(path);
			expect(resolve(path)).toBeUndefined();
		}
	}
});
test.each(['', '/1', '/2', '/4', '/4-of-8'])(
	'old /tinygrad%s links retain filters and fragments in one hop',
	(suffix) => {
		const state = '?model=custom&utm_source=a%2Bb&view=history#performance';
		const target = `/training/tinygrad${suffix}${state}`;
		expect(resolve(`/tinygrad${suffix}${state}`)).toBe(target);
		expect(resolve(`/tinygrad${suffix}/${state}`)).toBe(target);
		expect(resolve(target)).toBeUndefined();
	}
);
test('shared workloads keep settings, disclosures and tracking without using a return URL', () => {
	const { id, path } = configurations[0];
	const options = 'engine=sglang&open=sizing&open=playground&tp=4&utm_source=a%2Bb';
	for (const entry of ['/', '/workbench/', '/import', models[0].path]) {
		const target = `${path}?${options}#details`;
		expect(resolve(`${entry}?model=${id}&from=https://example.org&${options}#details`)).toBe(
			target
		);
		expect(resolve(target)).toBeUndefined();
	}
});
test('history links reopen comparisons only for saved measurement controls', () => {
	const { id, path } = configurations[0];
	const link = `/workbench?model=${id}&tab=history`;
	expect(resolve(link)).toBe(`${path}?tab=history`);
	expect(resolve(`/workbench?model=${id}&tab=details`)).toBe(`${path}?tab=details`);
	expect(resolve(`${link}&open=sizing`)).toBe(`${path}?tab=history&open=sizing`);
	expect(resolve(`${link}&tab=history`)).toBe(path);
	for (const state of [
		'historyPage=2',
		'historyFilter=Failed',
		'open=sizing&open=configurations',
		'open=stream-m123',
	]) {
		expect(resolve(`${link}&${state}`)).toBe(`${path}?tab=history&${state}&compare=1`);
	}
});
test('the retired entry point distinguishes browsing from an import with settings', () => {
	expect(resolve('/workbench')).toBe('/');
	expect(resolve('/workbench#model=Qwen%2FQwen3-8B')).toBe('/#model=Qwen%2FQwen3-8B');
	expect(resolve('/workbench/?utm_source=docs&gclid=abc')).toBe('/?utm_source=docs&gclid=abc');
	expect(resolve('/workbench?context=4096')).toBe('/import?context=4096');
	expect(resolve('/import')).toBeUndefined();
});
test('custom imports and ambiguous legacy parameters stay on the import page', () => {
	const { id } = configurations[0];
	for (const query of [
		'model=custom&recipe=https%3A%2F%2Fexample.org%2Fa%2Bb%3D%3D',
		`model=${id}&model=other`,
		'model=custom&model=other',
		'model=__proto__',
		'model=constructor',
		'model=%2F%2Fexample.org',
		'model=one&precision=fp8&engine=sglang',
	]) {
		expect(resolve(`/?${query}`)).toBe(`/import?${query}`);
		expect(resolve(`/workbench?${query}&from=${id}:details`)).toBe(`/import?${query}`);
		expect(resolve(`/import?${query}`)).toBeUndefined();
	}
});
test('directory filters stay on the catalog, unlike legacy workload settings', () => {
	expect(resolve('/?gpus=2&engine=vLLM&tested=1')).toBeUndefined();
	expect(resolve('/?sort=family&engine=vllm')).toBeUndefined();
	expect(resolve('/?engine=sglang')).toBe('/import?engine=sglang');
	expect(resolve('/?engine=sglang&tested=1')).toBe('/import?engine=sglang&tested=1');
	expect(resolve('/?engine=SGLang&tested=1')).toBeUndefined();
	expect(resolve('/?sort=family&engine=vllm&context=4096')).toBe(
		'/import?sort=family&engine=vllm&context=4096'
	);
	expect(resolve('/?sequences=4&engine=sglang')).toBe('/import?sequences=4&engine=sglang');
	expect(resolve('/?context=4096&precision=fp8')).toBe('/import?context=4096&precision=fp8');
});
test.each([1, 2, 4, 8])(
	'%d GPUs per machine and engine shortcuts stay within the requested bundle',
	(size) => {
		const matches = configurations.filter((c) => c.gpus === size);
		expect(matches.length).toBeGreaterThan(0);
		for (const config of matches) {
			expect(resolve(`${config.nodePath}/`)).toStartWith(`${config.nodePath}/`);
			expect(resolve(config.enginePath)).toStartWith(`${config.enginePath}/`);
			const { recipe } = config;
			if (!recipe) {
				throw new Error(`Missing recipe for ${config.id}`);
			}
			expect(recipe.gpus).toBe(size * recipe.commands.length);
		}
	}
);
test('historical and blocked results do not endorse a replacement or refused launch', () => {
	for (const config of configurations) {
		if (config.blockedReason) {
			expect(config.recipe).toBeUndefined();
		}
		if (config.tested) {
			expect(config.current?.measuredAt).toBeTruthy();
			if (config.recipe?.launchVersion) {
				expect(config.current?.build).toBe(config.recipe.launchVersion);
			}
		}
	}
});
