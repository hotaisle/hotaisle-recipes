import { describe, expect, test } from 'bun:test';
import type { FitHistory, HistoryEvent } from '@/lib/fit-history.ts';
import { configurationReport, runReport } from '@/lib/run-settings.ts';

const earlier: HistoryEvent = {
	at: '2026-12-27T01:57:29Z',
	bareMetal: false,
	build: '0.36.0',
	checkpoint: 'tencent/Hy4.1-flash',
	configuration: 1,
	engine: 'vLLM',
	gpu: '2 × MI300X',
	kind: 'historical',
	revision: 'e08355106a4203e212bc512c809912a28d2509ff',
	status: 'passed',
};
const current: HistoryEvent = {
	...earlier,
	bareMetal: true,
	configuration: 2,
	kind: 'catalog',
	launchSettings: { 'Sequence limit': '4', 'Tensor parallelism': '2' },
	measuredAt: '2026-12-31T09:13:59Z',
	status: 'current',
};
const history: FitHistory = {
	checkpoint: earlier.checkpoint,
	comparisons: [],
	selection: 'vllm-hy4-1-flash',
	events: [current, earlier],
};

describe('run-specific launch evidence', () => {
	test('distinguishes an automatic limit from the context the engine actually allocated', () => {
		const vm = { ...earlier, context: 38_896 };
		const server = { ...current, context: 42_992 };
		const runs = {
			...history,
			configurations: { 1: ['Context limit: auto'], 2: ['Context limit: auto'] },
			events: [server, vm],
		};
		expect(configurationReport(runs).shared).toContainEqual(['Context limit', 'auto']);
		expect(runReport(runs)(vm).changes).toContainEqual({
			label: 'Resolved context',
			from: '42,992 tokens',
			to: '38,896 tokens',
		});
	});

	test('does not attribute current launch options to a VM run without a saved command', () => {
		const report = runReport(history);
		expect(report(earlier).options).toEqual([]);
		expect(report(earlier).note).toContain('weren’t recorded');
		expect(report(earlier).changes).toEqual([
			{ label: 'Machine', from: 'Bare metal', to: 'VM' },
		]);
		expect(report(current).changes).toEqual([
			{ label: 'Machine', from: 'VM', to: 'Bare metal' },
		]);
		expect(configurationReport(history).shared).not.toContainEqual(['Sequence limit', '4']);
	});

	test('compares a patched run to its stock GPU count when the recipe is unmeasured', () => {
		const stock = { ...earlier, kind: 'experiment' as const, bareMetal: true };
		const patch = { ...stock, configuration: 2, launchSettings: { Kernel: 'Patched' } };
		const larger = { ...patch, configuration: 3, gpu: '8 × MI300X' };
		const report = runReport({
			...history,
			events: [
				larger,
				patch,
				stock,
				{ ...current, configuration: undefined, measuredAt: undefined },
			],
		});
		expect(report(patch).reference).toBe(stock);
		expect(report(stock).reference).toBe(patch);
		expect(report(larger).reference).toBe(patch);
	});

	test('uses the linked run’s values, not a later repeat of the same configuration', () => {
		const repeat = {
			...current,
			status: 'passed' as const,
			kind: 'experiment' as const,
			launchSettings: { 'Sequence limit': '12' },
			measuredAt: '2027-01-01T03:02:01Z',
		};
		const first = { ...earlier, launchSettings: { 'Sequence limit': '2' } };
		const runs = { ...history, events: [repeat, current, first] };
		const report = runReport(runs);
		expect(report(repeat).changes).toContainEqual({
			label: 'Sequence limit',
			from: '2',
			to: '12',
		});
		expect(report(first).changes).toContainEqual({
			label: 'Sequence limit',
			from: '4',
			to: '2',
		});
		expect(configurationReport(runs).rows[1].event).toBe(current);
	});
});
