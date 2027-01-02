import { describe, expect, test } from 'bun:test';
import study from '@/data/recipes/qwen38-study.json';
import type { HistoryEvent } from '@/lib/fit-history.ts';
import { formatMfu } from '@/lib/mfu.ts';
import { outputCost } from '@/lib/output-cost.ts';
import { histories } from './recipe_history_site.ts';
import { mergeMeasurements } from './recipe_measurements.ts';
import { estimateMfu } from './recipe_mfu.ts';

const id = 'vllm-qwen-qwen3.8-2.4t-a95b-fp8';
function measured(configuration: number) {
	const event = histories
		.find((history) => history.selection === id)
		?.events.find((run) => run.configuration === configuration);
	if (!event?.throughput) {
		throw new Error(`Missing two-node measurement: ${configuration}`);
	}
	return event;
}

describe('two-server inference measurements', () => {
	const events = histories
		.filter(({ checkpoint }) => checkpoint === study.model)
		.flatMap((history) => history.events);

	test('publishes every completed point and failed attempt under the measured engine', () => {
		const selections = new Map([
			['vLLM', id],
			['SGLang', 'sglang-qwen3-8-2-4t-a95b-fp8'],
			['ATOM', 'atom-qwen3-8-2-4t-a95b-fp8'],
		]);
		for (const history of histories) {
			for (const event of history.events) {
				if (event.studyRun) {
					expect(selections.get(event.engine)).toBe(history.selection);
				}
			}
		}
		for (const run of study.runs) {
			const records = events.filter((event) => event.studyRun?.id === run.id);
			expect(records.length).toBeGreaterThan(0);
			for (const record of records) {
				expect(record.engine).toBe(run.engine);
				expect(record.revision).toBe(study.revision);
				expect(record.kind).toBe('experiment');
				expect(record.studyRun?.samples?.sha256).toBe(run.samples?.sha256);
				if (run.excluded) {
					expect(record.detail).toContain(run.excluded);
					expect(record.energy).toBeUndefined();
				}
			}
			if (run.failure) {
				const failed = records.find((event) => event.status === 'failed');
				expect(failed?.detail).toContain(run.failure);
				expect(failed?.throughput).toBeUndefined();
				expect(failed?.mfu).toBeUndefined();
			}
			const points = records.flatMap((record) =>
				(record.throughput ?? []).map(([count, rate]) => [
					record.sustained?.protocol ?? 'burst',
					count,
					Number(rate.replaceAll(',', '')),
					formatMfu(record.mfu?.[count]),
				])
			);
			const measuredPoints = [
				...(run.burst?.points ?? []).map((p) => [
					'burst',
					p.concurrency,
					p.medianTps,
					formatMfu(p.mfuMixedReferencePct),
				]),
				...run.sustained.map((p) => [
					p.protocol,
					p.concurrency,
					Number(p.overallTps.toFixed(2)),
					formatMfu(p.mfuMixedReferencePct),
				]),
			];
			expect(points).toHaveLength(measuredPoints.length);
			expect(points).toEqual(expect.arrayContaining(measuredPoints));
		}
	});

	test('SGLang burst and latency are not evidence for the stock recipe', () => {
		const [passed, failed, stock] = events.filter((event) => event.engine === 'SGLang');
		expect(passed.build).toContain('v1.0.1-rocm10-mi30x');
		expect(passed.launchSettings).toMatchObject({
			'--attention-backend': 'aiter',
			'--tensor-parallel-size': '8',
			'--pipeline-parallel-size': '2',
		});
		expect(passed.energy?.[64].watts).toBe('10,823');
		expect(passed.streaming?.points[2].ttftMs?.p95).toBeCloseTo(2192.82, 2);
		expect(passed.sustained).toBeUndefined();
		expect(failed.detail).toContain('Graph capture');
		expect(stock).toMatchObject({ status: 'current', build: '0.5.22' });
		expect(stock.measuredAt).toBeUndefined();
		expect(stock.throughput).toBeUndefined();
	});

	test('ATOM keeps variable load lengths, not streaming latency or burst energy', () => {
		const [passed, ...failed] = events.filter((event) => event.engine === 'ATOM');
		expect(failed.map((event) => event.studyRun?.id)).toEqual(['at3', 'at2', 'at1']);
		expect(passed.throughput).toEqual([
			[1, '31.80'],
			[16, '429.92'],
			[64, '937.83'],
		]);
		expect(passed.sustained?.points[1].requests).toBe(9);
		expect(passed.sustained?.points[64].requests).toBe(384);
		expect(passed.sustained?.points[64].p95Ms).toBeCloseTo(9515.84, 2);
		expect(passed.sustained?.points[64].ttftP95Ms).toBeNull();
		expect(passed.sustained?.points[64].sampledPreemptionsDelta).toBeNull();
		expect(passed.energy).toBeUndefined();
		expect(passed.streaming).toBeUndefined();
		expect(passed.launchSettings).toMatchObject({
			'--tensor-parallel-size': '16',
			'--tensor-parallel-size-local': '8',
			NCCL_RMA_DISABLE: '1',
			NCCL_GRAPH_MIXING_SUPPORT: '1',
		});
	});

	test('repeated 64-client passes with different prompts do not share a comparison', () => {
		const repeats = events.filter(
			(event) => event.studyRun?.id === 'vl4mix' && event.sustained?.seed === 150
		);
		expect(repeats.map((event) => event.throughput?.at(-1))).toEqual([
			[64, '857.48'],
			[64, '880.12'],
		]);
		expect(repeats[0].workloadId).not.toBe(repeats[1].workloadId);
	});

	test('streaming repeats must match prompts at each shared concurrency, not just the seed', () => {
		const run = measured(2);
		const { sustained } = run;
		if (!sustained) {
			throw new Error('Missing streaming sweep');
		}
		const { 768: point } = sustained.points;
		const publish = (inputSha256: string) =>
			mergeMeasurements({
				choice: { id, checkpoint: run.checkpoint },
				tests: [],
				experiments: [
					run,
					{
						...run,
						configuration: 30,
						throughput: [[768, '2,855.12']],
						sustained: { ...sustained, points: { 768: { ...point, inputSha256 } } },
					},
				],
			});
		expect(publish(point.inputSha256).history.events).toHaveLength(2);
		expect(() => publish(sustained.points[64].inputSha256)).toThrow('Review streaming prompts');
	});

	test('counts all 16 GPUs, not 8 per host or one GPU per client', () => {
		const sweep = measured(2);
		const repeat = measured(3);
		// Independent mixed-precision calculation from the saved representative tensor shapes.
		expect(sweep.mfu?.[768]).toBeCloseTo(9.423_048, 4);
		expect(formatMfu(repeat.mfu?.[768])).toBe('9.32%');
		expect(repeat.mfu?.[832]).toBeUndefined();
		expect(sweep.energy).toBeUndefined();
		expect(sweep.sustained?.points[768].meanGpuBusy).toBeCloseTo(99.57, 2);
		expect(outputCost(sweep.gpu, '2,855.12')).toBe('$5.277');
		expect(measured(1).mfu?.[64]).toBeCloseTo(3.475_116, 4);
	});

	test('retains a failed streaming attempt before the first completed request', () => {
		const run = measured(2);
		const attempt: HistoryEvent = {
			...run,
			status: 'failed',
			throughput: undefined,
			sustained: undefined,
			mfu: undefined,
			mfuBasis: undefined,
			metrics: ['Timed out during capture'],
		};
		const { history } = mergeMeasurements({
			choice: { id, checkpoint: run.checkpoint },
			tests: [],
			experiments: [attempt],
		});
		expect(history.events).toMatchObject([
			{ workloadId: run.workloadId, status: 'failed', metrics: ['Timed out during capture'] },
		]);
	});

	test('rejects an interior rate or a repeat relabeled as the full sweep', () => {
		const run = measured(3);
		const publish = (change: Partial<HistoryEvent>) =>
			mergeMeasurements({
				choice: { id, checkpoint: run.checkpoint },
				tests: [],
				experiments: [{ ...run, ...change }],
			});
		expect(() => publish({ workloadId: measured(2).workloadId })).toThrow('Review experiment');
		expect(() =>
			publish({
				throughput: [
					[64, '1,006.63'],
					[768, '2,873.46'],
				],
			})
		).toThrow('Review experiment');
	});
});

describe('offline MFU', () => {
	test('backfills both Qwen4 builds from their own rates and preserves unsupported runs', () => {
		const runs = histories.find((h) => h.selection === 'vllm-qwen4-35b-a3b')?.events;
		const estimates = runs?.map((run) => formatMfu(run.mfu?.[64]));
		expect(estimates).toContain('5.61%');
		expect(estimates).toContain('5.47%');
		const replay = histories.flatMap((h) => h.events).find((run) => run.sample);
		expect(replay?.mfuUnavailable).toContain('individual requests');
		expect(replay?.mfu).toBeUndefined();
	});

	test('explains unscored measurements without attributing a different precision or workload', () => {
		const runs = histories.flatMap((h) => h.events);
		const warm = runs.find((run) => run.workloadId === '20b337228a0c28a6');
		expect(warm?.mfuUnavailable).toContain('cache reuse');
		const integer = runs.find(
			(run) => run.throughput && run.checkpoint === 'google/gemma-4-E2B-it-qat-mobile-ct'
		);
		expect(integer?.mfuUnavailable).toContain('Integer activations');
		expect(integer?.mfu).toBeUndefined();
		expect(integer?.mfuBasis).toBeUndefined();
	});

	test('uses the workload and aggregate rate, independent of concurrency and display precision', () => {
		const event = measured(1);
		const rates: HistoryEvent['throughput'] = [
			[1, '1,000.00'],
			[64, '1000'],
			[128, '0.1'],
		];
		const estimate = estimateMfu({ ...event, throughput: rates });
		expect(estimate?.mfu[1]).toBeCloseTo(3.3004, 3);
		expect(estimate?.mfu[64]).toBe(estimate?.mfu[1]);
		expect(formatMfu(estimate?.mfu[128])).toBe('<0.01%');
		const longer = estimateMfu({
			...event,
			workloadId: '4153d6ed732bca1f',
			workload:
				'Completion · 1024 input tokens + 64 output tokens = 1088 tokens per request · median of 5 batches',
			throughput: rates,
		});
		expect(longer?.mfu[1]).toBeGreaterThan(10);
		expect(longer?.mfuBasis.outputTokens).toBe(64);
	});

	test('does not borrow estimates from similar or unsupported runs', () => {
		const event = measured(1);
		const unsupported: Partial<HistoryEvent>[] = [
			{ status: 'failed', throughput: [[1, '60.46']] },
			{ status: 'skipped' },
			{ revision: '0'.repeat(40) },
			{ checkpoint: 'Unknown checkpoint' },
			{ precision: 'BF16' },
			{ gpu: '16 × MI355X' },
			{ gpu: undefined },
			{ workloadId: 'warm-38-40-in-128-out-v1' },
			{ workload: 'Prefix cache' },
			{
				throughput: [
					[1, '—'],
					[16, '0'],
					[64, '2,,340'],
					[128, '999999.00'],
				],
			},
		];
		for (const change of unsupported) {
			expect(estimateMfu({ ...event, ...change })).toBeUndefined();
		}
	});
});
