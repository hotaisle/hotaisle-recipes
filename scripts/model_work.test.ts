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

	test('Qwen4 indexes completed blocks but retains the unfinished attention tail', () => {
		const work = modelWork(
			'Qwen/Qwen4-35B-A3B',
			'c93e56b88723044caa5fb44d752795e41f7a0cc8',
			2048,
			6
		);
		// Sum over 2,053 queries: only the last two drop a complete four-token block.
		const scores = 10 * (16 * 512 * 2_108_423 + 4 * 128 * 526_338);
		expect(work).toEqual({
			fp8: 0,
			bf16: 2 * (2053 * 2_861_359_104 + scores + 6 * 2048 * 248_320),
		});
	});

	test('Flash Next uses FP8 only for active routed expert projections', () => {
		const work = modelWork(
			'Qwen/Qwen3.8-Flash-Next-FP8',
			'7fb48d708ca6cd8eeed8f4db0433be18af96984f',
			512,
			128
		);
		expect(work).toEqual({
			fp8: 2 * 639 * 48 * 10 * 3 * 2560 * 640,
			bf16: 5_029_208_240_128,
		});
	});

	test('Ling excludes recurrent state, routing, attention scores and logits from FP8', () => {
		const work = modelWork(
			'inclusionAI/Ling-2.6-1T',
			'653026b0ba07b69ff81e03ef2e44eddd8b493cf5',
			512,
			128
		);
		const states = 70 * 2 * 64 * 128 * 128;
		const scores = 10 * 64 * (192 + 128) * ((639 * 640) / 2);
		expect(work).toEqual({
			fp8: 77_758_149_427_200,
			bf16: 2 * (639 * (states + 76 * 8192 * 256) + scores + 128 * 8192 * 157_184),
		});
	});

	test('GLM Flash pools index keys and keeps KDA, KV up and the indexer at 16-bit', () => {
		const fp8 = modelWork(
			'zai-org/GLM-5.3-Flash',
			'46a050bec13002ad29ee795c16e61cf4fa3c4a9c',
			512,
			128
		);
		const bf16 = modelWork(
			'zai-org/GLM-5.3-Flash-BF16',
			'f9fed3bbc82291073373d67452e9f25317ef7577',
			512,
			128
		);
		expect(fp8).toEqual({ fp8: 14_151_246_151_680, bf16: 6_896_200_712_192 });
		expect(bf16).toEqual({ fp8: 0, bf16: 21_047_446_863_872 });
	});

	test('GLM-5.4 repeats 28 layers with a second KV bank but no second indexer', () => {
		const work = modelWork(
			'zai-org/GLM-5.4-FP8',
			'8821d1de13c36c09d7eb89c3b5c95dc6d24599cd',
			512,
			128
		);
		expect(work).toEqual({ fp8: 68_190_647_353_344, bf16: 2_046_775_894_016 });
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
