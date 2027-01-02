import { expect, test } from 'bun:test';
import { trellisSearch } from '@/compatibility.ts';
import { catalogFamily, catalogFilter } from '@/lib/fit-search.ts';

test('TRELLIS.3 is searchable but never presented as a launchable configuration', () => {
	for (const query of ['TRELLIS.3', 'trellis-3', 'Microsoft', 'Microsoft TRELLIS']) {
		expect(catalogFilter(query, '', '', false)(trellisSearch)).toBeTrue();
	}
	expect(catalogFilter('trellis', '1', '', false)(trellisSearch)).toBeFalse();
	expect(catalogFilter('trellis', '', 'vLLM', false)(trellisSearch)).toBeFalse();
	expect(catalogFilter('trellis', '', '', true)(trellisSearch)).toBeFalse();
});

test('Tested only includes verified nightlies but not superseded or untested builds', () => {
	const matches = catalogFilter('', '', '', true);
	const statuses = [
		'Tested',
		'Nightly tested',
		'Tested run',
		'Earlier build',
		'Untested',
		'Blocked',
	];
	expect(statuses.filter((status) => matches({ ...trellisSearch, status }))).toEqual([
		'Tested',
		'Nightly tested',
		'Tested run',
	]);
});

test('directory groups generations, specializations and third-party checkpoints by family', () => {
	const families = {
		Qwen: [
			'Qwen/Qwen-Image-2.1',
			'RedHatAI/Qwen2.5-VL-72B-Instruct-FP8-dynamic',
			'Qwen/Qwen3Guard-Gen-8B',
			'OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF-Q4_K_M',
		],
		DeepSeek: [
			'deepseek-ai/DeepSeek-R1-Distill-Llama-70B',
			'deepseek-ai/DeepSeek-OCR-2',
			'sgl-project/DeepSeek-V4-Flash-FP8',
		],
		GLM: ['RedHatAI/GLM-4.6-FP8', 'zai-org/GLM-OCR', 'OpenUncensored/GLM-5.4-Uncensored'],
		Llama: ['amd/Llama-3.3-70B-Instruct-FP8-KV', 'meta-llama/Llama-4-Scout-17B-16E-Instruct'],
		Mistral: [
			'mistralai/Mistral-Medium-3.5-128B',
			'RedHatAI/Ministral-3-14B-Instruct-2512-FP8-dynamic',
		],
		Gemma: ['Infomaniak-AI/vllm-translategemma-27b-it', 'google/gemma-4-12B-it'],
		Nemotron: [
			'RedHatAI/NVIDIA-Nemotron-Nano-9B-v2-FP8-dynamic',
			'nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8',
		],
	};
	for (const [family, checkpoints] of Object.entries(families)) {
		for (const checkpoint of checkpoints) {
			expect(catalogFamily({ checkpoint })).toBe(family);
		}
	}
});

test('distinct families from one publisher retain compound names and significant numbers', () => {
	const checkpoints = [
		'IFM/K2-Horizon-7B',
		'IFM/Jais-3-7B',
		'IFM/FastPAN2',
		'stabilityai/stable-audio-open-1.0',
		'stabilityai/stable-diffusion-3.5-large',
	];
	expect(checkpoints.map((checkpoint) => catalogFamily({ checkpoint }))).toEqual([
		'K2-Horizon',
		'Jais',
		'PAN2',
		'Stable Audio',
		'Stable Diffusion',
	]);
});
