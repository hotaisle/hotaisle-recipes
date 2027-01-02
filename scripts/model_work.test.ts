import { describe, expect, test } from 'bun:test';
import { modelWork } from './model_work.ts';

const qwen = 'Qwen/Qwen3.8-2.4T-A95B-FP8';
const revision = '20eb193648df645e73f4572dbf53df50cb4d9fdd';

describe('useful inference work per request', () => {
	test('matches the independently counted Qwen hybrid tensor shapes', () => {
		expect(modelWork(qwen, revision, 512, 128)).toEqual({
			fp8: 59_177_938_452_480,
			bf16: 58_782_235_000_832,
		});
	});

	test('a one-token completion needs prefill but no extra decode forward', () => {
		const work = modelWork('Qwen/Qwen3-0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca', 1, 1);
		// 28 layers of grouped-query projections, gated MLP, one attention pair, one LM head.
		const projections = 1024 * (2048 + 1024 + 1024 + 2048 + 3 * 3072);
		expect(work).toEqual({
			fp8: 0,
			bf16: 2 * (28 * (projections + 2 * 2048) + 1024 * 151_936),
		});
	});

	test('GPT-OSS uses four active weight-only experts and alternating 128-token windows', () => {
		const work = modelWork(
			'openai/gpt-oss-20b',
			'6cee5e81ee83917806bbde320786a8fb61efebee',
			129,
			1
		);
		const fullPairs = (129 * 130) / 2;
		const localPairs = fullPairs - 1;
		const projections = 2880 * (9216 + 32 + 4 * 3 * 2880);
		const attention = 12 * (fullPairs + localPairs) * 2 * 4096;
		expect(work).toEqual({
			fp8: 0,
			bf16: 2 * (129 * 24 * projections + attention + 2880 * 201_088),
		});
	});

	test('different quantization exclusions shift only the eligible DeltaNet projections', () => {
		const publisher = modelWork(
			'Qwen/Qwen3.6-35B-A3B-FP8',
			'c653bba46dfa06e9658dcc0b0dc87fe4685f14a2',
			1,
			1
		);
		const dynamic = modelWork(
			'RedHatAI/Qwen3.6-35B-A3B-FP8-dynamic',
			'12763824bf554406fc28817e31e9d43947d695ba',
			1,
			1
		);
		if (!(publisher && dynamic)) {
			throw new Error('Missing Qwen3.6 precision evidence');
		}
		const projections = 2 * 30 * 2048 * (2 * 16 * 128 + 3 * 32 * 128);
		expect(publisher.fp8 - dynamic.fp8).toBe(projections);
		expect(dynamic.bf16 - publisher.bf16).toBe(projections);
	});

	test('never borrows a shape from a different checkpoint or a new revision', () => {
		expect(modelWork('Qwen/Qwen3.8-27B-FP8', revision, 512, 128)).toBeUndefined();
		expect(modelWork(qwen, '0'.repeat(40), 512, 128)).toBeUndefined();
	});

	test.each([
		[0, 1],
		[1, 0],
		[1.5, 1],
		[1, Number.NaN],
	])('rejects incomplete token counts %i in, %i out', (input, output) => {
		expect(modelWork(qwen, revision, input, output)).toBeUndefined();
	});
});
