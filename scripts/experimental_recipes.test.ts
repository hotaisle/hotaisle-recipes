import { describe, expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import tests from '@/data/recipes/test-runs.json';
import type { HistoryEvent } from '@/lib/fit-history.ts';
import { costTrends } from '@/lib/output-cost.ts';
import { configurationReport } from '@/lib/run-settings.ts';
import { formatThroughput, launchWarning } from '@/lib/serving-recipes.ts';
import { fitExample } from '@/worker/fit-examples.ts';
import {
	calculatorChoices,
	coverage,
	experimentalRecipes,
	historicalRecipes,
	histories,
} from './recipe_history_site.ts';
import { mergeMeasurements } from './recipe_measurements.ts';

const BASH_DATA = /(?:\/Users\/|\/mnt\/|\/home\/|HF_TOKEN=[^\s"']|ssh-ed25519|Bearer )/u;
const current = new Map(
	histories.map(({ selection, events }) => [
		selection,
		events.filter((event) => event.status === 'current'),
	])
);

function localMeasurement() {
	const choice = { id: 'vllm-gpt-oss-20b', checkpoint: 'openai/gpt-oss-20b' };
	const recipe = fitExample(choice.checkpoint);
	const first = current.get(choice.id)?.[0];
	const evidence = tests.find(
		(run) => run.source === recipe?.source && run.testedAt === first?.measuredAt
	);
	if (!(recipe && first?.configuration && evidence?.command)) {
		throw new Error('Missing GPT-OSS benchmark fixture');
	}
	return { choice, recipe, first: structuredClone(first), evidence };
}

describe('local measurements', () => {
	test.each([true, false])(
		'GGUF retests compare only matching quantizations (bare metal: %s)',
		(bareMetal) => {
			const choice = {
				id: 'llama-cpp-step-3-5-flash-int4',
				checkpoint: 'stepfun-ai/Step-3.5-Flash-INT4',
			};
			const recipe = fitExample(choice.checkpoint);
			const measured = current.get(choice.id)?.[0];
			const run = tests.find((item) => item.source === recipe?.source && item.command);
			if (!(recipe && measured && run)) {
				throw new Error('Missing Step 3.5 Flash GGUF fixture');
			}
			const first = { ...measured, bareMetal, precision: 'GGUF Q4_K_S', configuration: 1 };
			const testedAt = '2030-01-01T00:00:00Z';
			const next = {
				...first,
				measuredAt: testedAt,
				configuration: 100,
				throughput: [
					[1, '120.00'],
					[16, '175.00'],
					[64, '160.00'],
				],
			} satisfies HistoryEvent;
			const { history } = mergeMeasurements({
				choice,
				recipe: { ...recipe, testedAt },
				retests: [next],
				tests: [
					{
						...run,
						testedAt,
						benchmark: {
							bareMetal,
							outputTokensPerSecond: { 1: 120, 16: 175, 64: 160 },
						},
					},
				],
			});
			const start = { event: first, value: 101.56 };
			const retest = {
				event: { ...history.events[0], precision: run.precision },
				value: 120,
			};
			expect(costTrends([start, retest])[0]?.change).toBe('15.4% lower');
			const report = (event: HistoryEvent) =>
				configurationReport({ ...history, events: [first, event] });
			expect(report(retest.event).shared).toContainEqual(['Precision', 'Q4_K_S']);
			const different = { ...retest.event, precision: 'Q8_0' };
			expect(costTrends([start, { ...retest, event: different }])).toEqual([]);
			expect(report(different).rows[1].differences).toContainEqual(['Precision', 'Q8_0']);
		}
	);

	test('a second retest retains the first measurement and its original publication link', () => {
		const { choice, recipe, first, evidence } = localMeasurement();
		const publication = {
			...first,
			configuration: undefined,
			measuredAt: undefined,
			workloadId: undefined,
		};
		const testedAt = '2030-01-01T00:00:00Z';
		const next = { ...first, configuration: 100, measuredAt: testedAt };
		const { history, original } = mergeMeasurements({
			choice,
			imported: {
				selection: choice.id,
				checkpoint: choice.checkpoint,
				events: [publication],
				comparisons: [],
			},
			recipe: { ...recipe, testedAt },
			retests: [first, next],
			tests: [evidence, { ...evidence, testedAt }],
		});
		expect(original?.configuration).toBe(first.configuration);
		expect(original?.event).toEqual(publication);
		expect(
			history.events.map(({ configuration, status, measuredAt }) => [
				configuration,
				status,
				measuredAt,
			])
		).toEqual([
			[100, 'current', testedAt],
			[first.configuration, 'previous', evidence.testedAt],
		]);
	});

	test('an experiment can precede the first stock test without certifying it', () => {
		const { choice, recipe, first, evidence } = localMeasurement();
		const experiment: HistoryEvent = {
			...first,
			kind: 'experiment',
			status: 'failed',
			configuration: 1,
			measuredAt: undefined,
			throughput: undefined,
			energy: undefined,
			streaming: undefined,
			validation: undefined,
		};
		const { history } = mergeMeasurements({ choice, experiments: [experiment], tests: [] });
		expect(history.events.map((event) => event.status)).toEqual(['failed']);
		mergeMeasurements({
			choice,
			imported: history,
			recipe,
			retests: [first],
			tests: [evidence],
		});
		expect(history.events.map((event) => event.status)).toEqual(['current', 'failed']);
	});

	test('a passed standard experiment must contain the three measured batches', () => {
		const { choice, first } = localMeasurement();
		const experiment: HistoryEvent = { ...first, kind: 'experiment', status: 'passed' };
		const publish = (throughput: HistoryEvent['throughput']) =>
			mergeMeasurements({ choice, experiments: [{ ...experiment, throughput }], tests: [] });
		expect(() => publish(first.throughput?.slice(0, 2))).toThrow('Review experiment');
		expect(() =>
			publish([
				[1, '12.00'],
				[16, '30.00'],
				[64, '0.00'],
			])
		).toThrow('Review experiment');
	});

	test('first measurement requires matching command, hardware, workload and rates', () => {
		const { choice, recipe, first, evidence } = localMeasurement();
		for (const command of [undefined, `${evidence.command} --enforce-eager`]) {
			expect(() =>
				mergeMeasurements({
					choice,
					recipe,
					retests: [first],
					tests: [{ ...evidence, command }],
				})
			).toThrow('Review retest');
		}
		const shortSweep: HistoryEvent = {
			...first,
			throughput: [
				[1, '100.00'],
				[4, '200.00'],
			],
		};
		const benchmark = {
			bareMetal: !!first.bareMetal,
			outputTokensPerSecond: { 1: 100, 4: 200 },
		};
		expect(() =>
			mergeMeasurements({
				choice,
				recipe,
				retests: [shortSweep],
				tests: [{ ...evidence, benchmark }],
			})
		).toThrow('Review retest');
		const mismatches: HistoryEvent[] = [
			{ ...first, bareMetal: !first.bareMetal },
			{ ...first, workload: 'Completion · 38–40 input tokens + 128 output tokens' },
			{ ...first, workloadId: 'different-inputs' },
			{ ...first, throughput: [[1, '3.00']] },
		];
		for (const run of mismatches) {
			expect(() =>
				mergeMeasurements({ choice, recipe, retests: [run], tests: [evidence] })
			).toThrow('Review retest');
		}
	});
});

describe('reviewed recipe publication', () => {
	test('local example IDs retain checkpoint-specific launch and cloud-init safeguards', () => {
		const result = Bun.spawnSync([
			process.execPath,
			'-e',
			`
			import assert from 'node:assert/strict';
			import vllm from './src/data/recipes/vllm.json';
			import { OPEN_QWEN4_MODEL, HY41_MODEL } from './src/lib/serving-recipes.ts';
			import { PENANCE_MODEL } from './src/lib/penance.ts';
			import { recipeCloudInitPath } from './src/lib/fit-cloud-init.ts';
			const nemotron = 'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16';
			const checkpoints = [OPEN_QWEN4_MODEL, PENANCE_MODEL, HY41_MODEL, nemotron];
			for (const [i, checkpoint] of checkpoints.entries()) {
				vllm.recipes[checkpoint + '-local'] = {
					...vllm.recipes[checkpoint], source: 'huggingface', checkpoint, selectionId: 'local-' + i
				};
			}
			const { fitExample } = await import('./src/worker/fit-examples.ts');
			const { handleFitCloudInit } = await import('./src/worker/fit-cloud-init.ts');
			async function cloudInit(id) {
				const url = new URL(recipeCloudInitPath(id, 0), 'https://recipes.hotaisle.app');
				const response = handleFitCloudInit(new Request(url), url.searchParams);
				assert.equal(response.status, 200);
				return response.text();
			}
			for (const checkpoint of checkpoints) {
				const id = checkpoint + '-local';
				const stock = fitExample(checkpoint);
				const variant = fitExample(id);
				assert.deepEqual(variant.commands, stock.commands);
				assert.equal(variant.servedModelName, stock.servedModelName);
				assert.equal(variant.testedAt, undefined);
				if (checkpoint !== nemotron) {
					assert.equal(await cloudInit(id), await cloudInit(checkpoint));
				}
			}
		`,
		]);
		expect(result.exitCode, result.stderr.toString()).toBe(0);
	});

	test('adding a local variant preserves live and weights-only configuration URLs', () => {
		// Build a fresh catalog without changing the shared JSON modules in this test process.
		const result = Bun.spawnSync([
			process.execPath,
			'-e',
			`
			import vllm from './src/data/recipes/vllm.json';
			import upstream from './src/data/recipes/vllm-catalog.json';
			import revisions from './src/data/recipes/revisions.json';
			const checkpoint = 'publisher/Example-7B';
			upstream.push({ id: checkpoint, variant: 'default', precision: 'bf16' });
			revisions[checkpoint] = 'a'.repeat(40);
			vllm.recipes[checkpoint] = {
				source: 'huggingface', checkpoint, selectionId: 'vllm-example-7b-local',
				displayVariant: '4K context', precision: 'BF16', hostIpc: false, env: {},
				args: ['--max-model-len', '4096', '--tensor-parallel-size', '1']
			};
			const weights = 'OpenUncensored/GLM-5.4-Uncensored';
			revisions[weights] = 'b'.repeat(40);
			vllm.recipes[weights] = { ...vllm.recipes[checkpoint], checkpoint: weights, selectionId: 'vllm-glm-local' };
			const { configurations } = await import('./src/catalog.ts');
			console.log(JSON.stringify(configurations.filter(c => [checkpoint, weights].includes(c.choice.checkpoint)).map(c => c.path).sort()));
		`,
		]);
		expect(result.exitCode, result.stderr.toString()).toBe(0);
		expect(JSON.parse(result.stdout.toString())).toEqual([
			'/models/openuncensored-glm-5-4-uncensored/1/vllm/vllm-glm-local',
			'/models/openuncensored-glm-5-4-uncensored/inspect/openuncensored-glm-5-4-uncensored',
			'/models/publisher-example-7b/1/vllm/vllm-example-7b-local',
			'/models/publisher-example-7b/inspect/vllm-publisher-example-7b-default',
		]);
	});

	test.each(Array.from(experimentalRecipes))(
		'%s preserves measured configuration and verifies its launcher pins',
		(id, { recipe, script }) => {
			const events = current.get(id);
			expect(launchWarning(recipe)).toBe('');
			const [command] = recipe.commands;
			expect(command).toContain(`https://recipes.hotaisle.app/recipe-launch/${id}.sh`);
			expect(command).toContain(createHash('sha256').update(script).digest('hex'));
			expect(script).not.toMatch(BASH_DATA);
			const choice = calculatorChoices.find((item) => item.id === id);
			expect(choice?.blocked).toBeUndefined();
			expect(choice?.live).toBeUndefined();
			expect(choice?.testedAt).toBe(recipe.testedAt);
			if (!recipe.testedAt) {
				expect(events).toEqual([]);
				expect(choice?.benchmarks).toBeUndefined();
				expect(recipe.benchmark).toBeUndefined();
				return;
			}
			expect(events).toHaveLength(1);
			expect(events?.[0]).toMatchObject({
				measuredAt: recipe.testedAt,
				checkpoint: recipe.checkpoint,
				gpu: `${recipe.gpus} × MI300X`,
			});
			if (recipe.benchmark) {
				const rates = Object.entries(recipe.benchmark.outputTokensPerSecond).map(
					([batch, value]) => [batch, formatThroughput(value)]
				);
				expect(Object.fromEntries(events?.[0].throughput ?? [])).toEqual(
					Object.fromEntries(rates)
				);
			} else {
				expect(choice?.validation?.at).toBe(recipe.testedAt);
				expect(
					choice?.validation?.facts.some(([name]) => name === 'Request time')
				).toBeTrue();
			}
		}
	);

	test.each([
		['vllm-meta-llama-llama-3.1-8b-default', 1, 'Completion'],
		['vllm-meta-llama-llama-3.1-8b-instruct-default', 1, 'Chat'],
		['vllm-meta-llama-llama-4-scout-17b-16e-instruct-default', 2, 'Chat'],
	] as const)('keeps access instructions and the validated endpoint for %s', (id, gpus, task) => {
		const recipe = experimentalRecipes.get(id)?.recipe;
		expect(recipe?.note).toContain('HF_TOKEN');
		expect(recipe?.note?.includes('/v1/completions')).toBe(task === 'Completion');
		expect(recipe?.gpus).toBe(gpus);
		const measured = current.get(id)?.[0];
		expect(measured?.validation?.task).toBe(task);
		expect(measured?.streaming?.points.map(({ concurrency }) => concurrency)).toEqual([
			1, 16, 64,
		]);
		expect(measured?.energy).toBeDefined();
	});

	test.each(Array.from(historicalRecipes))(
		'%s keeps the earlier launcher reproducible and prefers a measured current build',
		(id, { recipe, script }) => {
			const choice = calculatorChoices.find((item) => item.id === id);
			const { testedLauncher, retest } = choice?.benchmarks ?? {};
			const path = `/recipe-launch/${id}.sh`;
			expect(recipe.launcher).toBe(path);
			expect(recipe.commands[0]).toContain(`https://recipes.hotaisle.app${path}`);
			expect(recipe.commands[0]).toContain(createHash('sha256').update(script).digest('hex'));
			expect(script).not.toMatch(BASH_DATA);
			const events = current.get(id);
			expect(events).toHaveLength(1);
			const published = events?.[0];
			if (published?.measuredAt) {
				expect(testedLauncher).toBeUndefined();
				expect(choice?.testedVersion).toBe(published.build);
				expect(choice?.testedAt).toBe(published.measuredAt);
				expect(published.throughput).toBeDefined();
				return;
			}
			expect(testedLauncher).toEqual({ path, command: recipe.commands[0] });
			expect(retest?.at).toBe(recipe.testedAt);
			expect(choice?.testedVersion).toBe(recipe.launchVersion);
			expect(published?.build).not.toBe(recipe.launchVersion);
			expect(published?.throughput).toBeUndefined();
		}
	);

	test('counts a model with multiple experiments once per selectable recipe, excluding estimates', () => {
		const ids = new Set(
			calculatorChoices
				.filter((item) => item.value !== item.checkpoint)
				.map((item) => item.id)
		);
		expect(Object.values(coverage).reduce((sum, count) => sum + count, 0)).toBe(ids.size);
		expect(coverage.experimental).toBe(experimentalRecipes.size);
	});
});
