import { describe, expect, test } from 'bun:test';
import { configurations } from '@/catalog.ts';
import { bestExecution, compareEngines } from '@/lib/executions.ts';
import type { HistoryEvent } from '@/lib/fit-history.ts';
import { manifest } from '@/manifest.ts';

function engineConfig(engine: string) {
	const config = configurations.find(
		(row) => row.engine === engine && row.history?.checkpoint === 'Qwen/Qwen3.8-2.4T-A95B-FP8'
	);
	if (!(config?.history && config.best)) {
		throw new Error(`No measured ${engine} recipe`);
	}
	return { ...config, history: config.history, best: config.best };
}

const vllm = engineConfig('vLLM');
const sglang = engineConfig('SGLang');
const atom = engineConfig('ATOM');

function withEvents(config: typeof vllm, events: HistoryEvent[]) {
	const source = { ...config, history: { ...config.history, events } };
	return { ...source, best: bestExecution(source) };
}

describe('Qwen two-server evidence', () => {
	test.each([
		{ config: vllm, id: 'vl11', rate: 2855.12, count: 768, kv: 'fp8_per_token_head' },
		{ config: sglang, id: 'sg2', rate: 989.57, count: 64, kv: 'fp8_e4m3' },
		{ config: atom, id: 'at4', rate: 937.83, count: 64, kv: 'bf16' },
	])(
		'publishes $id without attributing its results to a different launcher',
		async ({ config, id, rate, count, kv }) => {
			const { body } = await manifest(config);
			const { bestExecution: record } = JSON.parse(body);
			expect(record).toMatchObject({
				studyRun: id,
				gpu: '16 × MI300X',
				outputTokensPerSecond: rate,
				concurrency: count,
				settings: { '--kv-cache-dtype': kv },
				matchesPublishedLaunch: false,
			});
			expect(record.url).toContain(`${config.path}?tab=history#run-`);
			expect(config.tested).toBeFalsy();
		}
	);

	test('ranks the best matched recipes, not the streaming peak or the latest attempt', () => {
		const { comparison } = sglang;
		expect(comparison?.winner).toBe('vLLM');
		expect(
			comparison?.matches
				.filter((m) => m.count === 64)
				.map(({ mode, results }) => [
					mode,
					results.map(({ event, rate }) => [event.studyRun?.id, rate]),
				])
		).toEqual([
			[
				'Burst',
				[
					['vl12', 1176.84],
					['sg2', 989.57],
				],
			],
			[
				'Non-streaming',
				[
					['vl7', 1202.75],
					['at4', 937.83],
				],
			],
		]);
	});

	test('rejects failed, diagnostic, and unmeasured attempts instead of filling in a default', () => {
		const { event } = sglang.best;
		const invalid = [
			{ ...event, status: 'failed' as const },
			{ ...event, supplemental: true },
			{ ...event, throughput: undefined },
		];
		expect(withEvents(sglang, invalid).best).toBeUndefined();
		expect(
			withEvents(sglang, [...invalid, { ...event, throughput: [[1, '42.5']] }]).best?.rate
		).toBe(42.5);
	});

	test('uses pinned weights when a launcher omits precision but respects an explicit override', () => {
		const { event } = sglang.best;
		const sg = withEvents(sglang, [{ ...event, precision: undefined }]);
		const same: HistoryEvent = { ...event, engine: 'vLLM', throughput: [[64, '1,100.00']] };
		expect(compareEngines([sg, withEvents(vllm, [same])])?.winner).toBe('vLLM');
		const other = withEvents(vllm, [{ ...same, precision: 'BF16' }]);
		expect(compareEngines([sg, other])?.matches).toEqual([]);
		const quantized = withEvents(sglang, [
			{ ...event, precision: undefined, launchSettings: { 'Weight quantization': 'int4' } },
		]);
		expect(compareEngines([quantized, withEvents(vllm, [same])])?.matches).toEqual([]);
	});

	test('does not name a winner for different protocols, revisions, inputs, or a tie', () => {
		const { event } = sglang.best;
		const sg = withEvents(sglang, [event]);
		const v = withEvents(vllm, [vllm.best.event]);
		expect(compareEngines([sg, v])?.matches).toEqual([]);
		const same = { ...event, engine: 'vLLM' };
		const tied = compareEngines([sg, withEvents(vllm, [same])]);
		expect(tied?.matches[0]?.winner).toBeUndefined();
		expect(tied?.winner).toBeUndefined();
		for (const mismatch of [{ revision: 'other' }, { workloadId: 'different' }]) {
			expect(
				compareEngines([sg, withEvents(vllm, [{ ...same, ...mismatch }])])?.matches
			).toEqual([]);
		}
	});
});
