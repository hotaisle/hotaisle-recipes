import { describe, expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import { formatThroughput, launchWarning } from '@/lib/serving-recipes.ts';
import {
	calculatorChoices,
	coverage,
	experimentalRecipes,
	historicalRecipes,
	histories,
} from './recipe_history_site.ts';

const BASH_DATA = /(?:\/Users\/|\/mnt\/|\/home\/|HF_TOKEN=[^\s"']|ssh-ed25519|Bearer )/u;
const current = new Map(
	histories.map(({ selection, events }) => [
		selection,
		events.filter((event) => event.status === 'current'),
	])
);

describe('reviewed recipe publication', () => {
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
