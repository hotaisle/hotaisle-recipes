/// <reference types="bun-types" />
import { describe, expect, setSystemTime, test } from 'bun:test';
import { Window } from 'happy-dom';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { configurations } from '@/catalog.ts';
import { ModelFit } from '@/components/ModelFit.tsx';
import images from '@/data/recipes/images.json';
import type { ModelPage } from '@/lib/fit-catalog.ts';
import { MODEL_PAGES } from '@/lib/fit-catalog.ts';
import { CLOUD_INIT_PATH } from '@/lib/fit-cloud-init.ts';
import { MODEL_CHOICES } from '@/lib/fit-directory.ts';
import type { FitModel } from '@/lib/fit-models.ts';
import { FIT_MODELS, MODEL_LOOKUP_PATH } from '@/lib/fit-models.ts';
import { DEFAULT_FIT_SETTINGS, estimateFit } from '@/lib/model-fit.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import {
	DEEPSEEK_MODEL, DEEPSEEK_TEMPLATE, QWEN3_MODEL, QWEN3_TEMPLATE,
	SGLANG_ROOT, VLLM_ORIGIN, WORLDFLOW_MODEL, WORLDFLOW_TEMPLATE,
} from '@/lib/serving-recipes.ts';
import { lifecycle } from '@/lifecycle/index.ts';
import { manifest } from '@/manifest.ts';
import { initializeCopyCommandScript } from '@/scripts/copy-command.ts';
import { initializeModelFit } from '@/scripts/model-fit.ts';
import { handleFitCloudInit } from '@/worker/fit-cloud-init.ts';
import type { HubFetch } from '@/worker/hugging-face.ts';
import type { ModelFitBindings } from '@/worker/model-fit.ts';
import { handleModelFit } from '@/worker/model-fit.ts';
import { ModelFitLimiter } from '@/worker/model-fit-limiter.ts';
import { experimentalRecipes, histories } from '../../scripts/recipe_history_site.ts';

const ORIGIN = 'https://recipes.hotaisle.app';
const CUSTOM = 'Qwen/Qwen3-4B';
const LIVE_MODEL = 'mindlab-research/Macaron-V1-Coding-Venti';
const LIVE_URL = `${VLLM_ORIGIN}/${LIVE_MODEL}?hardware=mi300x&variant=default`;
const INKLING = 'thinkingmachines/Inkling-2-Small-MXFP8';
const RECIPE_URL = `https://recipes.vllm.ai/${INKLING}?hardware=mi300x`;
const SHA = '1cfa9a7208912126459214e8b04321603b3df60c';
const PINNED_CONTAINER = /--entrypoint \S+ \S+@sha256:[0-9a-f]{64}\s/u;
const META = {
	id: CUSTOM,
	sha: SHA,
	safetensors: { parameters: { BF16: 4_022_468_096 }, total: 4_022_468_096 },
};
const CONFIG = {
	architectures: ['Qwen3ForCausalLM'],
	num_hidden_layers: 36,
	num_attention_heads: 32,
	num_key_value_heads: 8,
	hidden_size: 2560,
	vocab_size: 151_936,
	head_dim: 128,
	max_position_embeddings: 40_960,
	tie_word_embeddings: true,
};

const HY_FLASH = 'tencent/Hy4.1-flash';
function flashHub(id: string): HubFetch {
	return (url) =>
		Promise.resolve(
			Response.json(
				url.includes('/raw/')
					? {
							architectures: ['HYV4FlashForConditionalGeneration'],
							vision_config: {},
							text_config: { kv_lora_rank: 512 },
						}
					: { id, sha: SHA, safetensors: { totalFileSize: 440_534_097_179 } }
			)
		);
}

const GLM = 'ginsongsong/GLM-5.2-FP8-PTPC';
const GLM_CONFIG = {
	architectures: ['GlmMoeDsaForCausalLM'],
	num_hidden_layers: 78,
	num_attention_heads: 64,
	num_key_value_heads: 64,
	hidden_size: 6144,
	vocab_size: 154_880,
	head_dim: 192,
	max_position_embeddings: 1_048_576,
	kv_lora_rank: 512,
	qk_rope_head_dim: 64,
	index_head_dim: 128,
	indexer_types: Array.from({ length: 78 }, (_, i) => (i < 3 || i % 4 === 2 ? 'full' : 'shared')),
	quantization_config: { quant_method: 'w8a8_fp8' },
};
const glmHub: HubFetch = (url) =>
	Promise.resolve(
		Response.json(
			url.includes('/raw/')
				? GLM_CONFIG
				: { id: GLM, sha: SHA, safetensors: { totalFileSize: 756_277_445_507 } }
		)
	);

const NEMO = 'mistralai/NemoChonk-Nano-95B-A7B-Preview';
const PARAMS = {
	dim: 3072,
	n_layers: 72,
	n_heads: 16,
	n_kv_heads: 1,
	head_dim: 256,
	vocab_size: 262_144,
	max_position_embeddings: 1_048_576,
	vision_encoder: { num_hidden_layers: 30 },
	hybrid_layer_pattern:
		'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-',
	dsa: { head_dim: 128, fp8_kv_cache: true, fp8_indexer: true },
	gdp: {
		n_qk_heads: 24,
		n_v_heads: 24,
		qk_head_dim: 128,
		v_head_dim: 64,
		conv_kernel_size: 4,
		num_householder: 3,
	},
	quantization: { qformat_weight: 'fp8_e4m3' },
	converted: { PackMxfp4RoutedExperts: true },
};
const SHARDS = [19_998_636_842, 19_978_548_978, 19_998_712_196, 3_314_684_526].map(
	(size, index) => ({
		rfilename: `consolidated-0000${index + 1}-of-00004.safetensors`,
		size,
	})
);

function nativeHub(params: Record<string, unknown>, siblings: readonly unknown[]): HubFetch {
	const meta = { id: NEMO, sha: SHA };
	return (url) => {
		if (url.endsWith(`/${SHA}/config.json`)) {
			return Promise.resolve(new Response(null, { status: 404 }));
		}
		if (url.endsWith(`/${SHA}/params.json`)) {
			return Promise.resolve(Response.json(params));
		}
		if (url.includes(`/revision/${SHA}?`)) {
			return Promise.resolve(Response.json({ ...meta, siblings }));
		}
		return Promise.resolve(Response.json(meta));
	};
}

function request(data: unknown, origin = ORIGIN) {
	return new Request(`${ORIGIN}${MODEL_LOOKUP_PATH}`, {
		method: 'POST',
		body: JSON.stringify(data),
		headers: { 'content-type': 'application/json', origin, 'CF-Connecting-IP': '192.0.2.20' },
	});
}

function lookupBindings(): ModelFitBindings {
	const limits = new Map<string, ModelFitLimiter>();
	return {
		MODEL_FIT_LIMITS: {
			getByName: (key) => {
				const existing = limits.get(key);
				if (existing) {
					return existing;
				}
				const buckets = new Map<string, number[]>();
				let alarm: number | null = null;
				const limiter = new ModelFitLimiter({
					storage: {
						deleteAll: () => Promise.resolve(buckets.clear()),
						getAlarm: () => Promise.resolve(alarm),
						kv: {
							get: (action) => buckets.get(action),
							put: (action, times) => buckets.set(action, times),
						},
						setAlarm: (time) => {
							alarm = time;
							return Promise.resolve();
						},
					},
				});
				limits.set(key, limiter);
				return limiter;
			},
		},
	};
}

const hub: HubFetch = (url, options) => {
	expect(options.redirect).toBe('manual');
	expect(options.signal).toBeDefined();
	if (url === `https://huggingface.co/api/models/${CUSTOM}?expand=safetensors&expand=sha`) {
		return Promise.resolve(Response.json(META));
	}
	expect(url).toBe(`https://huggingface.co/${CUSTOM}/raw/${SHA}/config.json`);
	return Promise.resolve(Response.json(CONFIG));
};

describe('Model fit Worker', () => {
	test('an example flag cannot substitute a default installer for cookbook options', async () => {
		const recipe = SGLANG_ROOT + 'Meta/Llama3.3-70B#toolcall=disabled';
		const reply = await handleModelFit(request({ recipe, example: true }), lookupBindings(), hub);
		expect(reply.status).toBe(200);
		const result = await reply.json() as { recipe: ServingRecipe };
		expect(result.recipe.example).toBeUndefined();
		expect(result.recipe.commands[0]).not.toContain('--tool-call-parser');
	});

	test('resolves only a complete, pinned OpenUncensored GGUF model', async () => {
		const repo = 'OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF';
		const revision = '81a0b3d826fcfb27cdc3a04ee91df94218a451d7';
		const url = `https://huggingface.co/${repo}/blob/${revision}/`;
		const lookup = (model: string) =>
			handleModelFit(request({ model, supportsWeightsOnly: true }), lookupBindings(), hub);
		const file = 'Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf';
		expect(await (await lookup(url + file)).json()).toEqual({
			model: { id: `${repo}-Q4_K_M`, revision, weightBytes: 36_007_915_296 },
		});
		expect((await lookup(`${url}mtp-${file}`)).status).toBe(400);
		const ambiguous = await lookup(repo.toLowerCase());
		expect(ambiguous.status).toBe(422);
		expect(await ambiguous.text()).toContain('Q4_K_M, Q6_K or Q8_0');
		const unavailable = [repo, `${url}mtp-${file}`, `${url}mmproj-${file}`];
		const results = await Promise.all(
			unavailable.map((recipe) => handleModelFit(request({ recipe }), lookupBindings(), hub))
		);
		for (const response of results) {
			expect(response.status).toBe(422);
		}
	});

	test.each(['Q4_K_M', 'Q6_K', 'Q8_0'])(
		'serves only the selected OpenUncensored GGUF file for %s',
		async (precision) => {
			const repo = 'OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF';
			const revision = '81a0b3d826fcfb27cdc3a04ee91df94218a451d7';
			const file = `Qwen4-35B-A3B-Uncensored-${precision}.gguf`;
			const source = `https://huggingface.co/${repo}/blob/${revision}/${file}`;
			const response = await handleModelFit(
				request({ recipe: source }),
				lookupBindings(),
				hub
			);
			const { recipe }: { recipe: ServingRecipe } = await response.json();
			expect(recipe).toMatchObject({
				checkpoint: `${repo}-${precision}`,
				servedModelName: repo,
				engine: 'llama.cpp',
				manualOnly: true,
				precision,
				source,
				gpus: 1,
				trustRemoteCode: false,
			});
			expect(recipe.example).toBeUndefined();
			expect(recipe.commands[0]).toContain(source.replace('/blob/', '/resolve/'));
			expect(recipe.commands[0]).toContain(`--model /models/${file}`);
			expect(recipe.commands[0]).toContain(`--alias ${repo}`);
			expect(recipe.checkCommand).toContain(repo);
		}
	);

	test('keeps an OpenUncensored launch separate from base weights, adapters and live links', async () => {
		const checkpoint = 'OpenUncensored/Inkling-2-Mini-Uncensored';
		const source = `https://huggingface.co/${checkpoint}`;
		const lookup = (url: string) =>
			handleModelFit(request({ recipe: url }), lookupBindings(), hub);
		const response = await lookup(checkpoint.toLowerCase());
		const { recipe }: { recipe: ServingRecipe } = await response.json();
		expect(recipe).toMatchObject({
			checkpoint,
			engine: 'vLLM',
			gpus: 1,
			precision: 'NVFP4 / MXFP8',
			source,
			trustRemoteCode: false,
		});
		expect(recipe.commands[0]).toContain(`serve ${checkpoint}`);
		expect(recipe.commands[0]).toContain('--revision 8ffa938590c1e3f9c9a395d111a0f24742624293');
		expect(recipe.commands[0]).toContain('-e OMP_NUM_THREADS=4');
		expect(recipe.commands[0]).not.toContain('--trust-remote-code');
		expect((await lookup(`${source}-LoRA`)).status).toBe(422);
		expect((await lookup(`${VLLM_ORIGIN}/${checkpoint}?hardware=mi300x`)).status).toBe(422);
	});

	test('rejects a standalone lookup for the adapter even when its base is known', async () => {
		const model = 'openuncensored/qwen4-35b-a3b-uncensored-lora';
		const result = await handleModelFit(
			request({ model, supportsWeightsOnly: true }),
			lookupBindings(),
			hub
		);
		expect(result.status).toBe(422);
		expect(await result.text()).toContain('LoRA adapter requires Qwen/Qwen4-35B-A3B');
	});

	test('does not follow a redirect from the model registry', async () => {
		const env = lookupBindings();
		const urls: string[] = [];
		const redirect: HubFetch = (url, options) => {
			expect(options.redirect).toBe('manual');
			urls.push(url);
			return Promise.resolve(Response.redirect('https://example.org/other', 302));
		};
		const response = await handleModelFit(request({ model: CUSTOM }), env, redirect);
		expect(response.status).toBe(503);
		expect(urls).toHaveLength(1);
	});

	test.each([{ model: 'https://example.org/a/b' }, { model: CUSTOM, excess: 'x'.repeat(3000) }])(
		'rejects invalid or oversized model lookups %#',
		async (body) => {
			const response = await handleModelFit(request(body), lookupBindings(), hub);
			expect(response.status).toBe(400);
		}
	);

	test.each([
		['int4', 'Q4_K_S', '00012', '0'],
		['int8', 'Q8_0', '00022', '0,1'],
	])(
		'serves the pinned Step %s GGUF without offering a stock vLLM launch',
		async (variant, quant, count, devices) => {
			const id = 'stepfun-ai/Step-3.5-Flash';
			const repository = `${id}-GGUF-${quant}`;
			const alias = `${id}-${variant.toUpperCase()}`;
			const source = `https://huggingface.co/${repository}`;
			const supported = [
				source,
				repository,
				`${source}/`,
				alias,
				`https://huggingface.co/${alias}`,
			];
			await Promise.all(
				supported.map(async (recipe) => {
					const response = await handleModelFit(
						request({ recipe }),
						lookupBindings(),
						hub
					);
					expect(response.status).toBe(200);
					const result: { recipe: ServingRecipe } = await response.json();
					const launch = result.recipe;
					expect(launch).toMatchObject({
						engine: 'llama.cpp',
						checkpoint: alias,
						servedModelName: repository,
						precision: quant,
						source,
						manualOnly: true,
						testedVersion: launch.launchVersion,
					});
					expect(launch.benchmark?.bareMetal).toBe(true);
					expect(launch.example).toBeUndefined();
					expect(launch.commands).toHaveLength(1);
					const [command] = launch.commands;
					expect(command).toContain(`${source}/resolve/${launch.memory?.revision}/`);
					expect(command).toContain(`ROCR_VISIBLE_DEVICES=${devices} `);
					expect(command).toContain(
						`--model /models/step3p5_flash_${quant}-00001-of-${count}.gguf`
					);
					expect(command).toContain(`--alias ${repository}`);
					expect(command).toContain('--gpu-layers all --fit off --split-mode layer');
					expect(command).toContain('-p 127.0.0.1:8080:8080');
					expect(command).toMatch(PINNED_CONTAINER);
					expect(launch.checkCommand).toContain('/v1/chat/completions');
					expect(launch.checkCommand).toContain(`"model":"${repository}"`);
				})
			);
			const blocked = [
				`${VLLM_ORIGIN}/${id}?variant=${variant}`,
				`${VLLM_ORIGIN}/${alias}`,
				`${VLLM_ORIGIN}/${repository}`,
			];
			await Promise.all(
				blocked.map(async (recipe) => {
					const response = await handleModelFit(
						request({ recipe }),
						lookupBindings(),
						hub
					);
					expect(response.status).toBe(422);
					expect(await response.json()).toEqual({
						error: expect.stringContaining('GGUF'),
					});
				})
			);
		}
	);

	test('limits concurrent lookups by IP and expires attempts individually', async () => {
		const env = lookupBindings();
		const lookup = () => handleModelFit(request({ model: CUSTOM }), env, hub);
		const start = Date.now();
		try {
			setSystemTime(start);
			expect((await lookup()).status).toBe(200);
			setSystemTime(start + 30_000);
			const remaining = await Promise.all(Array.from({ length: 19 }, lookup));
			for (const response of remaining) {
				expect(response.status).toBe(200);
			}
			expect((await lookup()).status).toBe(429);
			const other = request({ model: CUSTOM });
			other.headers.set('CF-Connecting-IP', '192.0.2.21');
			expect((await handleModelFit(other, env, hub)).status).toBe(200);
			setSystemTime(start + 60_000);
			expect((await lookup()).status).toBe(200);
			expect((await lookup()).status).toBe(429);
		} finally {
			setSystemTime();
		}
	});

	test('rejects cross-origin requests, GETs and lookups without a limiter', async () => {
		const env = lookupBindings();
		const body = { model: CUSTOM };
		const foreign = request(body, 'https://example.org');
		expect((await handleModelFit(foreign, env)).status).toBe(403);
		const get = new Request(`${ORIGIN}${MODEL_LOOKUP_PATH}`);
		expect((await handleModelFit(get, env)).status).toBe(405);
		expect((await handleModelFit(request(body))).status).toBe(503);
		expect((await handleModelFit(request(body), {})).status).toBe(503);
	});

	test('does not send checkpoint-only data to a calculator expecting parameter counts', async () => {
		const env = lookupBindings();
		const response = await handleModelFit(
			request({ model: NEMO }),
			env,
			nativeHub(PARAMS, SHARDS)
		);
		expect(response.status).toBe(422);
		expect(await response.json()).toEqual({ error: expect.stringContaining('Refresh') });

		const standard = await handleModelFit(request({ model: CUSTOM }), env, hub);
		expect(await standard.json()).toMatchObject({
			model: { parameters: META.safetensors.total },
		});
	});

	test.each([
		{ model: 'zai-org/GLM-5.2-FP8', method: 'fp8', supported: true },
		{ model: 'other/GLM-5.2-FP8', method: 'fp8', supported: false },
		{ model: GLM, method: 'fp8', supported: false },
		{ model: 'zai-org/GLM-5.2-FP8', method: 'w8a8_fp8', supported: false },
	])('checks $model with $method for SGLang', async ({ model, method, supported }) => {
		const env = lookupBindings();
		const lookup: HubFetch = (url) =>
			Promise.resolve(
				Response.json(
					url.includes('/raw/')
						? { ...GLM_CONFIG, quantization_config: { quant_method: method } }
						: { id: model, sha: SHA, safetensors: { totalFileSize: 756_277_445_507 } }
				)
			);
		const response = await handleModelFit(
			request({ model, supportsCheckpoints: true, supportsMla: true }),
			env,
			lookup
		);
		expect(response.status).toBe(200);
		const { model: loaded } = (await response.json()) as { model: FitModel };
		const { command } = estimateFit(loaded, {
			...DEFAULT_FIT_SETTINGS,
			engine: 'sglang',
			precision: 'fp8',
		});
		if (!supported) {
			expect(command).toBe('');
			return;
		}
		expect(command).toContain(`--model-path ${model}`);
		expect(command).toContain('--dsa-prefill-backend tilelang');
		expect(command).not.toContain('--quantization');
		expect(command).not.toContain('SGLANG_USE_AITER_FP8_PER_TOKEN');
	});

	test('does not send a replicated GLM cache to a calculator expecting standard KV heads', async () => {
		const response = await handleModelFit(
			request({ model: GLM, supportsCheckpoints: true }),
			lookupBindings(),
			glmHub
		);
		expect(response.status).toBe(422);
		expect(await response.json()).toEqual({ error: expect.stringContaining('Refresh') });
	});

	test.each([
		{ quant_method: 'awq', bits: 4, precision: 'AWQ · 4 bit' },
		{ quant_method: 'gptq', bits: 4, precision: 'GPTQ · 4 bit' },
		{ quant_method: 'fp8', bits: 8, precision: 'FP8' },
	])(
		'uses stored bytes instead of packed element counts for $quant_method',
		async ({ precision, ...quantization }) => {
			const env = lookupBindings();
			const meta = {
				...META,
				safetensors: {
					parameters: { I32: 3_633_315_840, BF16: 389_152_256 },
					total: 4_022_468_096,
					totalFileSize: 2_666_027_672,
				},
			};
			const lookup: HubFetch = (url) =>
				Promise.resolve(
					Response.json(
						url.includes('/raw/')
							? { ...CONFIG, quantization_config: quantization }
							: meta
					)
				);
			const response = await handleModelFit(
				request({ model: CUSTOM, supportsCheckpoints: true }),
				env,
				lookup
			);
			expect(await response.json()).toMatchObject({
				model: { checkpoint: { bytes: 2_666_027_672, precision } },
			});
		}
	);

	test('reads a native Mistral text config with a single weight file', async () => {
		const lookup = nativeHub(
			{
				dim: 4096,
				n_heads: 32,
				n_kv_heads: 8,
				n_layers: 32,
				vocab_size: 32_000,
				max_seq_len: 32_768,
			},
			[{ rfilename: 'consolidated.safetensors', size: 14_000_000_000 }]
		);
		const response = await handleModelFit(
			request({ model: NEMO, supportsCheckpoints: true }),
			lookupBindings(),
			lookup
		);
		expect(await response.json()).toMatchObject({
			model: {
				headDim: 128,
				kvHeads: 8,
				maxContext: 32_768,
				checkpoint: { bytes: 14_000_000_000 },
			},
		});
	});

	test.each([
		{ siblings: SHARDS.slice(1) },
		{ siblings: [...SHARDS.slice(1), SHARDS[1]] },
		{ siblings: [{ ...SHARDS[0], size: -1 }, ...SHARDS.slice(1)] },
		{
			siblings: [
				{ rfilename: 'consolidated-00001-of-00003.safetensors', size: 1024 },
				...SHARDS.slice(1),
			],
		},
		{ siblings: [{ rfilename: 'adapter_model.safetensors', size: 1024 }] },
	])('rejects incomplete or inconsistent weight sets %#', async ({ siblings }) => {
		const response = await handleModelFit(
			request({ model: NEMO }),
			lookupBindings(),
			nativeHub(PARAMS, siblings)
		);
		expect(response.status).toBe(422);
		expect(await response.json()).toMatchObject({
			error: expect.stringContaining('complete set of safetensors'),
		});
	});

	test('keeps weights-only results out of calculators expecting a cache layout', async () => {
		const response = await handleModelFit(
			request({ model: HY_FLASH, supportsCheckpoints: true, supportsMla: true }),
			lookupBindings(),
			flashHub(HY_FLASH)
		);
		expect(response.status).toBe(422);
		expect(await response.json()).toEqual({ error: expect.stringContaining('Refresh') });
	});

	test.each([
		{ architectures: ['OtherForCausalLM'] },
		{ kv_lora_rank: 512 },
		{ vision_config: {} },
	])('counts pinned weight shards without assuming a text cache %#', async (layout) => {
		const lookup: HubFetch = (url) => {
			if (url.includes('/raw/')) {
				return Promise.resolve(Response.json({ ...CONFIG, ...layout }));
			}
			if (url.includes(`/revision/${SHA}?`)) {
				const siblings = [
					{ rfilename: 'model-00001-of-00002.safetensors', size: 5_000_000_000 },
					{ rfilename: 'model-00002-of-00002.safetensors', size: 3_045_000_000 },
				];
				return Promise.resolve(Response.json({ ...META, siblings }));
			}
			return Promise.resolve(Response.json(META));
		};
		const response = await handleModelFit(
			request({ model: CUSTOM, supportsWeightsOnly: true }),
			lookupBindings(),
			lookup
		);
		expect(await response.json()).toEqual({
			model: { id: CUSTOM, revision: SHA, weightBytes: 8_045_000_000 },
		});
	});

	test.each([
		{ bad: { num_key_value_heads: 7 }, reason: 'attention cache' },
		{ bad: { ...GLM_CONFIG, kv_lora_rank: 0 }, reason: 'attention cache' },
		{ bad: { ...GLM_CONFIG, qk_rope_head_dim: null }, reason: 'attention cache' },
		{ bad: { ...GLM_CONFIG, index_head_dim: 64 }, reason: 'attention cache' },
		{ bad: { ...GLM_CONFIG, indexer_types: ['full'] }, reason: 'attention cache' },
		{
			bad: { ...GLM_CONFIG, indexer_types: new Array(78).fill('shared') },
			reason: 'attention cache',
		},
		{ bad: { hidden_size: -2 }, reason: 'dimensions' },
		{ bad: { max_position_embeddings: null }, reason: 'context length' },
		{ bad: { hybrid_layer_pattern: 'M*' }, reason: 'attention cache' },
	])('explains unsupported Hugging Face configurations %#', async ({ bad, reason }) => {
		const lookup: HubFetch = (url) =>
			Promise.resolve(Response.json(url.includes('/raw/') ? { ...CONFIG, ...bad } : META));
		const response = await handleModelFit(request({ model: CUSTOM }), lookupBindings(), lookup);
		expect(response.status).toBe(422);
		expect(await response.json()).toMatchObject({ error: expect.stringContaining(reason) });
	});

	test.each([
		{ status: 401, reason: 'access' },
		{ status: 403, reason: 'access' },
		{ status: 404, reason: 'config.json or params.json' },
	])(
		'distinguishes missing configurations from denied access ($status)',
		async ({ status, reason }) => {
			const lookup: HubFetch = (url) =>
				Promise.resolve(
					url.includes('/raw/')
						? new Response('private details', { status })
						: Response.json(META)
				);
			const response = await handleModelFit(
				request({ model: CUSTOM }),
				lookupBindings(),
				lookup
			);
			expect(response.status).toBe(422);
			const text = await response.text();
			expect(text).toContain(reason);
			expect(text).not.toContain('private details');
		}
	);
});

function modelChoice(value: string) {
	const choice = MODEL_CHOICES.find((entry) => entry.value === value);
	if (!choice) {
		throw new Error(`Missing model choice for ${value}`);
	}
	return choice;
}

function page(hubFetch: HubFetch = hub, suffix = '', guide?: ModelPage) {
	const site = new Window({ url: `${ORIGIN}/workbench${suffix}` });
	const doc = site.document as unknown as Document;
	const env = lookupBindings();
	const calls: string[] = [];
	Object.assign(site, {
		fetch: (url: string, init: RequestInit) => {
			if (url.startsWith(CLOUD_INIT_PATH + '?')) {
				const boot = new URL(url, ORIGIN);
				return Promise.resolve(handleFitCloudInit(new Request(boot, init), boot.searchParams));
			}
			if (url.startsWith('/recipe-history/')) {
				const id = url.slice('/recipe-history/'.length, -'.json'.length);
				const history = histories.find(({ selection }) => selection === id);
				return Promise.resolve(history ? Response.json(history) : new Response(null, { status: 404 }));
			}
			calls.push(url);
			if (url.startsWith('/recipe-launch/') && url.endsWith('.json')) {
				const launch = experimentalRecipes.get(
					url.slice('/recipe-launch/'.length, -'.json'.length)
				);
				return Promise.resolve(
					launch ? Response.json(launch.recipe) : new Response(null, { status: 404 })
				);
			}
			const lookup = new Request(url, init);
			lookup.headers.set('Origin', ORIGIN);
			return handleModelFit(lookup, env, hubFetch);
		},
	});
	doc.body.innerHTML = renderToStaticMarkup(createElement(ModelFit, { guide }));
	initializeCopyCommandScript(doc);
	initializeModelFit(doc);
	const field = (id: string) => {
		const node = doc.querySelector<HTMLInputElement>(`[id="fit-${id}"]`);
		if (!node) {
			throw new Error(`missing ${id}`);
		}
		return node;
	};
	const change = (id: string, value: string, event = 'input') => {
		const choice = id === 'model' && event === 'change' ? modelChoice(value) : undefined;
		const input = field(id);
		input.value = choice?.label ?? value;
		input.dispatchEvent(
			new site.Event(choice ? 'input' : event, { bubbles: true }) as unknown as Event
		);
		if (choice) {
			const option = doc.querySelector<HTMLElement>(`[id="fit-option-${choice.id}"]`);
			if (!option || option.hidden) {
				throw new Error(`No search result for ${value}`);
			}
			option.click();
		}
	};
	const submit = () =>
		field('lookup').dispatchEvent(
			new site.Event('submit', { cancelable: true }) as unknown as Event
		);
	const settled = () => {
		const node = site.document.querySelector('#fit-output');
		if (!node) {
			throw new Error('Missing model fit output');
		}
		if (node.getAttribute('aria-busy') !== 'true') {
			return Promise.resolve();
		}
		const { promise, resolve } = Promise.withResolvers<void>();
		const observer = new site.MutationObserver(() => {
			if (node.getAttribute('aria-busy') !== 'true') {
				observer.disconnect();
				resolve();
			}
		});
		observer.observe(node, { attributes: true, attributeFilter: ['aria-busy'] });
		return promise;
	};
	return { field, calls, site, change, submit, settled };
}

type FitField = (id: string) => HTMLInputElement;

async function cloudInitURL(field: FitField) {
	const section = field('cloud-init') as unknown as HTMLDetailsElement;
	expect(section.hidden).toBe(false);
	if (!section.open) {
		const { promise, resolve } = Promise.withResolvers<void>();
		section.addEventListener('toggle', () => resolve(), { once: true });
		section.querySelector('summary')?.click();
		await promise;
	}
	expect(field('cloud-copy').disabled).toBe(false);
	const url = new URL(field('cloud-copy').dataset.copyCommandText ?? '');
	expect(url.origin).toBe(ORIGIN);
	expect(url.pathname).toBe(CLOUD_INIT_PATH);
	const reply = handleFitCloudInit(new Request(url), url.searchParams);
	expect(reply.status).toBe(200);
	expect(url.searchParams.get('sha256')).toBe(Bun.SHA256.hash(await reply.arrayBuffer(), 'hex'));
	for (const id of ['cloud-view', 'cloud-download']) {
		expect(field(id).getAttribute('href')).toBe(url.pathname + url.search);
	}
	return url;
}

async function loadCookbookRecipe(recipe: string) {
	const response = await handleModelFit(request({ recipe }), lookupBindings(), hub);
	expect(response.status).toBe(200);
	const result = (await response.json()) as { recipe: ServingRecipe };
	return result.recipe;
}

const GLM52 = `${SGLANG_ROOT}GLM/GLM-5.2`;
const GLM53 = `${SGLANG_ROOT}GLM/GLM-5.3`;
const GLM53_BALANCED = `${GLM53}#hw=mi300x&variant=default&quant=fp8&strategy=balanced&nodes=single&pdMode=unified&parsers=auto`;

describe('Recipes workbench', () => {
	test('a stale HEAD response cannot restore a boot link after the selected variant fails', async () => {
		const { site, field } = page(undefined, '?model=qwen3-8b');
		try {
			await cloudInitURL(field);
			const old = Promise.withResolvers<Response>();
			let requests = 0;
			Object.assign(site, { fetch: () => ++requests === 1 ? old.promise : Promise.resolve(new Response(null, { status: 503 })) });
			field('cloud-omp').click();
			expect(field('cloud-copy').disabled).toBe(true);
			field('cloud-omp').click();
			old.resolve(new Response(null, { headers: { 'X-Content-SHA256': 'a'.repeat(64) } }));
			await old.promise;
			expect(field('cloud-status').textContent).toContain('Unable to pin');
			expect(field('cloud-copy').dataset.copyCommandText).toBeUndefined();
			expect(field('cloud-download').hasAttribute('href')).toBe(false);
			expect(field('cloud-view').hasAttribute('href')).toBe(false);
		} finally {
			await site.happyDOM.close();
		}
	});

	test('restores history independently of the reviewed launch', async () => {
		const id = 'vllm-zai-org-glm-5.3-default';
		const { site, field, settled } = page(undefined, `?model=${id}&tab=history`);
		try {
			await settled();
			await site.happyDOM.waitUntilComplete();
			expect(field('history').hidden).toBe(false);
			expect(field('history-model').textContent).toContain('zai-org/GLM-5.3');
			expect(field('history-status').textContent).toBe('');
			expect(field('history').querySelector('time')).not.toBeNull();
			field('overview-tab').click();
			expect(field('serve-copy').dataset.copyCommandText).toContain(`${ORIGIN}/recipe-launch/${id}.sh`);
			expect(site.location.search).toBe(`?model=${id}`);
		} finally {
			await site.happyDOM.close();
		}
	});

	test('a second remote selection can finish without waiting for the first request', async () => {
		const { promise, resolve } = Promise.withResolvers<Response>();
		const { field, change, site, settled, calls } = page(() => promise);
		try {
			change('model', LIVE_URL, 'change');
			change('model', QWEN3_TEMPLATE, 'change');
			await settled();
			expect(calls).toHaveLength(2);
			expect(field('name').textContent).toBe(QWEN3_MODEL);
			resolve(new Response(null, { status: 503 }));
			await site.happyDOM.waitUntilComplete();
			expect(field('lookup-status').textContent).toBe('');
			expect(field('result').hidden).toBe(false);
			expect(field('serve').textContent).toContain(QWEN3_MODEL);
			expect(
				field('lookup').querySelector('button[type="submit"]')?.hasAttribute('disabled')
			).toBe(false);
		} finally {
			await site.happyDOM.close();
		}
	});

	test.each(['vllm-qwen3-30b-a3b', 'vllm-zai-org-glm-5.3-default', 'pytorch-worldflow'])(
		'copies only the canonical provision step for %s',
		async (id) => {
			const config = configurations.find((entry) => entry.id === id)!;
			const info = await manifest(config);
			const expected = lifecycle({
				checkpoint: config.choice.checkpoint,
				selection: id,
				url: info.url,
				manifestUrl: ORIGIN + info.path,
				sha256: info.sha256,
				recipe: config.recipe,
				blockedReason: config.blockedReason,
			}).find((step) => step.id === 'provision')!;
			const { site, field, settled } = page(undefined, `?model=${id}`);
			try {
				await settled();
				expect(field('prompt').textContent).toBe(expected.prompt);
				field('prompt-copy').click();
				expect(await site.navigator.clipboard.readText()).toBe(expected.prompt);
				expect(expected.prompt).toContain(`SHA-256: ${info.sha256}`);
				expect(expected.prompt).toContain(`Selection: ${id}`);
				expect(expected.prompt).toContain(`Checkpoint: ${config.choice.checkpoint}`);
				expect(expected.prompt).toContain('total USD cap');
				expect(expected.prompt).toContain('StrictHostKeyChecking=yes');
			} finally {
				await site.happyDOM.close();
			}
		}
	);

	test('clears the provision prompt immediately for edited and disaggregated workers', async () => {
		const { site, field, change, settled } = page(undefined, `?model=${modelChoice(GLM52).id}`);
		try {
			await settled();
			expect(field('prompt').textContent).toContain('Provision only');
			field('cache-enabled').click();
			expect(field('prompt-copy').dataset.copyCommandText).toContain('Do not access my account');
			change('role', 'prefill', 'change');
			expect(field('router-setup').hidden).toBe(false);
			field('prompt-copy').click();
			const text = await site.navigator.clipboard.readText();
			expect(text).toContain('Inspect public metadata only');
			expect(text).not.toMatch(/Manifest:|hotaisle --json|Provision only/u);
		} finally {
			await site.happyDOM.close();
		}
	});

	test('a live import or changed response cannot inherit a matching guide’s approval flow', async () => {
		const { site, change, field, settled } = page();
		const config = configurations.find(({ id }) => id === 'vllm-qwen3-30b-a3b')!;
		const recipe = config.recipe!;
		const fetch = site.fetch;
		try {
			change('model', QWEN3_TEMPLATE, 'change');
			await settled();
			expect(field('prompt').textContent).toContain('Provision only');
			for (const [source, response] of [
				[LIVE_URL, recipe],
				[QWEN3_TEMPLATE, { ...recipe, checkCommand: 'UNREVIEWED_COMMAND' }],
				[QWEN3_TEMPLATE, { ...recipe, checkpoint: 'other/UNREVIEWED_CHECKPOINT' }],
			] as const) {
				Object.assign(site, {
					fetch: (...args: Parameters<typeof fetch>) => args[0] === `${ORIGIN}${MODEL_LOOKUP_PATH}`
						? Promise.resolve(Response.json({ recipe: response }))
						: fetch(...args),
				});
				change('model', source, 'change');
				expect(field('prompt-copy').dataset.copyCommandText).toBeUndefined();
				await settled();
				const text = field('prompt-copy').dataset.copyCommandText;
				expect(text).toContain('Inspect public metadata only');
				expect(text).toContain('Do not access my account, spend money');
				expect(text).not.toMatch(/UNREVIEWED|Manifest:|hotaisle --json|Provision only/u);
			}
		} finally {
			await site.happyDOM.close();
		}
	});

	test('switches away from a guide and back without mixing checkpoints or settings', async () => {
		const guide = MODEL_PAGES.find(({ slug }) => slug === 'qwen3-coder-30b-a3b-instruct');
		if (!guide) {
			throw new Error('Missing Qwen3 Coder guide');
		}
		const { field, site, change } = page(undefined, '', guide);
		try {
			change('sequences', '8');
			change('model', guide.recipes[0].selection, 'change');
			expect(field('settings').hidden).toBe(true);
			expect(field('ai-prompt').hidden).toBe(false);
			change('model', 'Qwen/Qwen3-8B', 'change');
			expect(field('heading').textContent).toBe('Qwen3-8B');
			expect(field('ai-prompt').hidden).toBe(true);
			expect(field('prompt').textContent).toBe('');
			expect(field('prompt-copy').dataset.copyCommandText).toBeUndefined();
			expect(field('configuration').hidden).toBe(true);
			expect(field('command').textContent).toContain('Qwen/Qwen3-8B');
			change('model', guide.checkpoint, 'change');
			expect(field('configuration').hidden).toBe(false);
			expect(field('estimate-option').checked).toBe(true);
			expect(field('command').textContent).toContain(guide.checkpoint);
			expect(field('command').textContent).toContain('--max-num-seqs 8');
		} finally {
			await site.happyDOM.close();
		}
	});

	test.each([
		['Qwen/Qwen3-8B', 'Qwen/Qwen3-8B', 0, 'qwen3-8b'],
		[QWEN3_TEMPLATE, QWEN3_MODEL, 1, 'vllm-qwen3-30b-a3b'],
		[DEEPSEEK_TEMPLATE, DEEPSEEK_MODEL, 1, 'sglang-deepseek-r1-0528-aiter'],
		[WORLDFLOW_TEMPLATE, WORLDFLOW_MODEL, 1, 'pytorch-worldflow'],
		[
			`${VLLM_ORIGIN}/openai/gpt-oss-120b?hardware=mi300x`,
			'openai/gpt-oss-120b',
			1,
			'vllm-gpt-oss-120b',
		],
		[
			`${SGLANG_ROOT}DeepSeek/DeepSeek-R1`,
			'deepseek-ai/DeepSeek-R1-0528',
			1,
			'sglang-deepseek-r1-0528',
		],
		[
			`${SGLANG_ROOT}Qwen/Qwen3.8`,
			'Qwen/Qwen3.8-2.4T-A95B-FP8',
			1,
			'sglang-qwen3-8-2-4t-a95b-fp8',
		],
		[
			`${SGLANG_ROOT}Qwen/Qwen3-Coder-Next#quantization=fp8`,
			'Qwen/Qwen3-Coder-Next-FP8',
			1,
			'sglang-qwen3-coder-next-fp8',
		],
	] as const)('reloads %s from the search picker', async (model, expected, requests, id) => {
		const original = page(undefined, '?source=guide');
		const { location, history } = original.site;
		const entries = history.length;
		const query = `?source=guide&model=${id}`;
		try {
			original.change('model', model, 'change');
			if (requests) {
				await original.settled();
			}
			expect(history.length).toBe(entries);
			expect(location.search).toBe(query);
			expect(location.hash).toBe('');
		} finally {
			await original.site.happyDOM.close();
		}
		const { field, calls, site, settled } = page(undefined, query);
		try {
			if (requests) {
				await settled();
			}
			expect(field('model').value).toBe(modelChoice(model).label);
			expect(field('name').textContent).toBe(expected);
			expect(calls).toHaveLength(requests);
			if (model.includes('#quantization=fp8')) {
				expect(field('cloud-init').hidden).toBe(true);
				expect(field('serve').textContent).toContain(expected);
			}
		} finally {
			await site.happyDOM.close();
		}
	});

	test.each([
		['#model=Qwen%2FQwen3-8B', 'Qwen3-8B', 'qwen3-8b'],
		['#serving-recipes', '', 'custom'],
	])('upgrades shared links using %s', async (hash, selection, id) => {
		const { field, site } = page(undefined, hash);
		try {
			expect(field('model').value).toBe(selection);
			expect(site.location.href).toBe(`${ORIGIN}/workbench?model=${id}`);
		} finally {
			await site.happyDOM.close();
		}
	});

	test.each(['?', '#'])(
		'ignores unknown %smodel links without making a lookup',
		async (prefix) => {
			const model = 'https://huggingface.co/unknown/repository';
			const suffix = `${prefix}${new URLSearchParams({ model })}`;
			const { field, calls, site } = page(undefined, suffix);
			try {
				expect(field('name').textContent).toBe(FIT_MODELS[0].id);
				expect(calls).toHaveLength(0);
			} finally {
				await site.happyDOM.close();
			}
		}
	);

	test('replaces the model without losing the page anchor or other query parameters', async () => {
		const { site, change, field } = page(undefined, '?model=custom&source=guide#models');
		try {
			expect(field('import').hasAttribute('open')).toBe(true);
			change('model', 'Qwen/Qwen3-8B', 'change');
			expect(field('import').hasAttribute('open')).toBe(false);
			expect(site.location.search).toBe('?model=qwen3-8b&source=guide');
			expect(site.location.hash).toBe('#models');
		} finally {
			await site.happyDOM.close();
		}
	});

	test('restores sizing, engine, cloud-init and picker order from a shared estimate', async () => {
		const original = page(undefined, '?source=guide#models');
		let link: URL;
		let command: string;
		let boot: string;
		try {
			const { field, change, site } = original;
			const entries = site.history.length;
			change('model', 'Qwen/Qwen3-8B', 'change');
			field('sglang').click();
			field('fp8').click();
			change('context', '16384');
			change('sequences', '7');
			field('cloud-omp').click();
			field('tested-first').click();
			link = new URL(site.location.href);
			expect(site.history.length).toBe(entries);
			expect(link.hash).toBe('#models');
			expect(Object.fromEntries(link.searchParams)).toEqual({
				source: 'guide',
				model: 'qwen3-8b',
				engine: 'sglang',
				precision: 'fp8',
				context: '16384',
				sequences: '7',
				omp: '1',
				tested: '1',
			});
			command = field('command').textContent;
			boot = (await cloudInitURL(field)).href;
		} finally {
			await original.site.happyDOM.close();
		}
		const { site, field, calls, change } = page(undefined, link.search + link.hash);
		try {
			expect(field('command').textContent).toBe(command);
			expect(field('command').textContent).toContain('--max-running-requests 7');
			expect(field('check').textContent).toContain('localhost:30000');
			expect(field('count').textContent).toBe('7');
			expect(field('context').value).toBe('16384');
			expect(field('cloud-omp').checked).toBe(true);
			expect((await cloudInitURL(field)).href).toBe(boot);
			field('cloud-init').querySelector('summary')?.click();
			await site.happyDOM.waitUntilComplete();
			field('model').focus();
			expect(
				field('model-options').firstElementChild?.querySelector('.fit-tested')
			).not.toBeNull();
			field('model').blur();
			field('tested-first').click();
			field('cloud-omp').click();
			field('vllm').click();
			field('bf16').click();
			change('context', String(DEFAULT_FIT_SETTINGS.context));
			change('sequences', String(DEFAULT_FIT_SETTINGS.sequences));
			expect(site.location.search).toBe('?source=guide&model=qwen3-8b');
			expect(site.location.hash).toBe('#models');
			expect(calls).toHaveLength(0);
		} finally {
			await site.happyDOM.close();
		}
	});

	test('drops invalid, ambiguous and out-of-range controls instead of passing them to the command', async () => {
		const { site, field, calls } = page(
			undefined,
			'?model=qwen3-8b&engine=sglang&engine=vllm&precision=fp8%3Becho&context=1000&sequences=129&omp=1&omp=1'
		);
		try {
			expect(field('vllm').checked).toBe(true);
			expect(field('bf16').checked).toBe(true);
			expect(field('command').textContent).toContain('--max-num-seqs 4');
			expect(field('command').textContent).toContain('--max-model-len 8192');
			expect(field('command').textContent).not.toContain('echo');
			expect((await cloudInitURL(field)).searchParams.has('omp')).toBe(false);
			expect(calls).toHaveLength(0);
		} finally {
			await site.happyDOM.close();
		}
	});

	test('shares the workload but keeps precision and worker selection specific to each launch', async () => {
		const original = page();
		let query: string;
		try {
			const { change, settled, site, field } = original;
			field('fp8').click();
			change('sequences', '8');
			change('model', `${SGLANG_ROOT}Qwen/Qwen3.8`, 'change');
			await settled();
			change('node', '1', 'change');
			query = site.location.search;
			const settings = new URLSearchParams(query);
			expect(settings.has('precision')).toBe(false);
			expect(settings.get('sequences')).toBe('8');
		} finally {
			await original.site.happyDOM.close();
		}
		const { site, field, change, settled } = page(undefined, query);
		try {
			await settled();
			expect(field('node-picker').hidden).toBe(false);
			for (const action of ['recipe', 'cloud-init']) {
				expect(field('node-picker').compareDocumentPosition(field(action))).toBe(
					site.Node.DOCUMENT_POSITION_FOLLOWING
				);
			}
			expect(field('node').value).toBe('1');
			expect(field('serve-copy').dataset.copyCommandText).toContain('--node-rank 1');
			expect(field('serve-label').textContent).toContain('Worker 1');
			expect(field('sequences').value).toBe('8');
			change('model', 'Qwen/Qwen3-8B', 'change');
			expect(field('node-picker').hidden).toBe(true);
			const settings = new URLSearchParams(site.location.search);
			expect(settings.get('model')).toBe('qwen3-8b');
			expect(settings.has('node')).toBe(false);
			expect(settings.get('sequences')).toBe('8');
			expect(field('command').textContent).toContain('--max-num-seqs 8');
		} finally {
			await site.happyDOM.close();
		}
	});

	test('never saves unvalidated cookbook parameters, even while the request is pending', async () => {
		const { change, submit, site, field, settled } = page();
		try {
			change('repo', `${SGLANG_ROOT}Meta/Llama3.3-70B?token=private`);
			submit();
			expect(site.location.href).not.toContain('private');
			await settled();
			expect(field('result').hidden).toBeTrue();
			expect(site.location.href).not.toContain('private');
		} finally {
			await site.happyDOM.close();
		}
	});

	test('keeps a pasted MiniMax cookbook distinct from the experimental guide on reload', async () => {
		const recipe = `${SGLANG_ROOT}MiniMax/MiniMax-M3`;
		const guide = MODEL_PAGES.find(({ recipes }) =>
			recipes.some(({ selection }) => selection === recipe)
		);
		if (!guide) {
			throw new Error('Missing MiniMax guide');
		}
		const query = new URLSearchParams({ model: 'custom', recipe });
		const { site, field, settled } = page(undefined, `?${query}`, guide);
		try {
			await settled();
			expect(field('serve').textContent).toContain('--quantization mxfp8');
			expect(field('title').textContent).toContain('8 × MI300X');
			expect(field('launcher').hidden).toBeTrue();
		} finally {
			await site.happyDOM.close();
		}
	});

	test('reopens a pasted cookbook variant without activating its default installer', async () => {
		const original = page(undefined, '?source=guide#models');
		const recipe = `${SGLANG_ROOT}Meta/Llama3.3-70B`;
		let query: string;
		try {
			const { change, submit, settled, site } = original;
			change('repo', `${recipe}?utm_source=private#toolcall=disabled`);
			submit();
			await settled();
			query = site.location.search;
			expect(query).not.toContain('private');
			expect(new URLSearchParams(query).get('recipe')).toBe(`${recipe}#toolcall=disabled`);
		} finally {
			await original.site.happyDOM.close();
		}
		const { site, change, settled, field } = page(undefined, `${query}#models`);
		try {
			await settled();
			expect(field('serve').textContent).toContain('--model-path meta-llama/');
			expect(field('serve').textContent).not.toContain('--tool-call-parser');
			expect(field('prompt-copy').dataset.copyCommandText).toContain('Inspect public metadata only');
			expect(field('cloud-init').hidden).toBe(true);
			change('repo', 'private/replacement');
			expect(site.location.href).toBe(
				`${ORIGIN}/workbench?source=guide&model=custom#models`
			);
		} finally {
			await site.happyDOM.close();
		}
	});

	test.each([
		['https://huggingface.co/qwen/Qwen3-8B', 'qwen3-8b'],
		[DEEPSEEK_MODEL, 'sglang-deepseek-r1-0528-aiter'],
		[`${SGLANG_ROOT}Qwen/Qwen3-Coder-Next#quantization=fp8`, 'sglang-qwen3-coder-next-fp8'],
	])('normalizes a pasted menu match %s to its existing link', async (input, id) => {
		const { site, change, submit, settled } = page();
		try {
			change('repo', input);
			submit();
			await settled();
			expect(site.location.search).toBe(`?model=${id}`);
		} finally {
			await site.happyDOM.close();
		}
	});

	test.each([
		`https://huggingface.co/${CUSTOM}`,
		`${SGLANG_ROOT}unknown/model`,
		'https://docs.sglang.io.example.org/cookbook/autoregressive/GLM/GLM-5.3',
		RECIPE_URL,
	])('never replays a non-cookbook or unlisted recipe: %s', async (recipe) => {
		const query = new URLSearchParams({ model: 'custom', recipe });
		const { site, calls, field } = page(undefined, `?${query}`);
		try {
			expect(calls).toHaveLength(0);
			expect(field('repo').value).toBe('');
			expect(field('result').hidden).toBe(true);
		} finally {
			await site.happyDOM.close();
		}
	});

	test('restores sizing for a private model only after the user supplies its ID again', async () => {
		const original = page(glmHub);
		let query: string;
		try {
			const { change, submit, settled, site } = original;
			change('repo', GLM);
			submit();
			await settled();
			change('context', '1048576');
			change('sequences', '2');
			query = site.location.search;
			expect(Object.fromEntries(new URLSearchParams(query))).toEqual({
				model: 'custom',
				context: '1048576',
				sequences: '2',
			});
		} finally {
			await original.site.happyDOM.close();
		}
		const { site, field, calls, change, submit, settled } = page(glmHub, query);
		try {
			expect(calls).toHaveLength(0);
			expect(field('repo').value).toBe('');
			change('repo', GLM);
			submit();
			await settled();
			expect(field('context').value).toBe('1048576');
			expect(field('sequences').value).toBe('2');
			expect(field('name').textContent).toBe(GLM);
		} finally {
			await site.happyDOM.close();
		}
	});

	test('shares cloud-init after a restored bare-metal estimate changes to a VM', async () => {
		const { site, field, change } = page(undefined, '?context=32768&sequences=64');
		try {
			expect(field('cloud-init').hidden).toBeTrue();
			change('sequences', '1');
			expect(field('cloud-init').hidden).toBeFalse();
			field('cloud-init').querySelector('summary')?.click();
			await site.happyDOM.waitUntilComplete();
			expect(new URLSearchParams(site.location.search).has('open', 'cloud-init')).toBeTrue();
		} finally {
			await site.happyDOM.close();
		}
	});

	test('hides cloud-init for bare metal and restores boot instructions for a VM', async () => {
		const { site, field, change } = page();
		try {
			change('context', '32768');
			change('sequences', '64');
			expect(field('terms').textContent).toContain('Bare metal');
			expect(field('cloud-init').hidden).toBe(true);
			expect(field('cloud-copy').dataset.copyCommandText).toBeUndefined();
			expect(field('cloud-view').getAttribute('href')).toBeNull();
			expect(field('cloud-start').textContent).toBe('');
			change('sequences', '1');
			expect(field('cloud-init').hidden).toBe(false);
			expect(field('cloud-init').querySelector('summary')?.textContent).toContain('Set up');
			expect(field('cloud-start').textContent).toContain('on boot');
		} finally {
			await site.happyDOM.close();
		}
	});

	test.each([
		'recipe=__proto__&node=0',
		'recipe=GLM/GLM-5.2&node=1',
		'recipe=GLM/GLM-5.2&node=0&HF_TOKEN=secret',
		'recipe=Meta/Llama3.3-70B&node=0&omp=1&omp=1',
		'recipe=Meta/Llama3.3-70B&node=0&omp=https://example.org',
		'recipe=Qwen/Qwen3.8&node=0&omp=1',
		`recipe=${WORLDFLOW_MODEL}&node=0&omp=1`,
		'model=Qwen/Qwen3-8B&engine=vllm&precision=bf16&context=8192&sequences=1&omp=1&port=9000',
		'recipe=https://example.org/&node=0',
		'model=org/unknown&engine=vllm&precision=bf16&context=8192&sequences=1',
		'model=Qwen/Qwen3-8B&engine=vllm&precision=bf16&context=8192&sequences=1;echo',
		'model=meta-llama/Llama-3.3-70B-Instruct&engine=vllm&precision=bf16&context=131072&sequences=128',
	])('rejects unsafe, invalid or oversized boots: %s', (query) => {
		const url = new URL(`${ORIGIN}${CLOUD_INIT_PATH}?${query}`);
		expect(handleFitCloudInit(new Request(url), url.searchParams).status).toBe(400);
	});

	test('clears previous copy controls after a pasted cookbook refusal', async () => {
		const { site, field, change, submit, settled } = page();
		try {
			change('model', GLM52, 'change');
			await settled();
			expect(field('serve-copy').dataset.copyCommandText).toContain('zai-org/GLM-5.2-FP8');
			change('repo', GLM53_BALANCED);
			submit();
			await settled();
			expect(field('lookup-status').textContent).toContain('GPU memory fault');
			expect(field('serve-copy').dataset.copyCommandText).toBeFalsy();
			expect(field('verify-copy').dataset.copyCommandText).toBeFalsy();
			expect(field('cloud-copy').dataset.copyCommandText).toBeUndefined();
			expect(field('sglang-options').hidden).toBe(true);
		} finally {
			await site.happyDOM.close();
		}
	});

	test.each([`${SGLANG_ROOT}GLM/GLM-5.1`, GLM53])(
		'does not restore tool or boot controls through share settings for %s',
		async (url) => {
			const query = `?model=${modelChoice(url).id}&tp=8&strategy=balanced&tool-call=on&reasoning=off&omp=1`;
			const { site, calls, field, settled } = page(undefined, query);
			try {
				await settled();
				const { id } = modelChoice(url);
				expect(calls).toEqual([`/recipe-launch/${id}.json`]);
				expect(field('serve-copy').dataset.copyCommandText).toContain(
					`/recipe-launch/${id}.sh`
				);
				expect(field('sglang-options').hidden).toBe(true);
				expect(field('tested').hidden).toBe(false);
				expect(field('tools').hidden).toBe(true);
				expect(field('cloud-download').hasAttribute('href')).toBe(false);
			} finally {
				await site.happyDOM.close();
			}
		}
	);

	test.each([
		[`${SGLANG_ROOT}GLM/GLM-5.2`, '--cuda-graph-max-bs 256'],
		[`${SGLANG_ROOT}DeepSeek/DeepSeek-V4`, '--attn-dp-size 8'],
	])(
		'shares a reviewed strategy and discards overrides on base changes for %s',
		async (model, flag) => {
			const { site, field, change, settled, calls } = page();
			try {
				change('model', model, 'change');
				await settled();
				const balanced = field('serve').textContent;
				expect(field('balanced').checked).toBe(true);
				field('cache-enabled').click();
				expect(field('serve').textContent).toContain('--enable-hierarchical-cache');
				field('low-latency').click();
				const low = await loadCookbookRecipe(`${model}#strategy=low-latency`);
				expect(field('serve').textContent).toBe(low.commands[0]);
				expect(field('cache-enabled').checked).toBe(false);
				expect(field('repo').value).toBe(low.source);
				expect(field('source').getAttribute('href')).toBe(low.source);
				field('high-throughput').click();
				expect(field('serve').textContent).toContain(flag);
				expect(field('serve-copy').dataset.copyCommandText).toBe(
					field('serve').textContent
				);
				expect(field('base').textContent).toContain('High-Throughput');
				expect(calls).toHaveLength(1);
				expect(site.location.search).toContain('strategy=high-throughput');
				field('balanced').click();
				expect(field('base').textContent).toContain('Balanced');
				expect(field('serve').textContent).toBe(balanced);
				field('cache-enabled').click();
				change('model', `${SGLANG_ROOT}GLM/GLM-5.3-Flash`, 'change');
				await settled();
				expect(field('strategy').hidden).toBe(true);
				expect(field('base').textContent).toBe('MI300X · FP8');
				expect(site.location.search).not.toContain('strategy=');
				expect(site.location.search).not.toContain('cache=');
			} finally {
				await site.happyDOM.close();
			}
		}
	);

	test('discards incompatible, duplicate and unsafe overrides while retaining unrelated URL state', async () => {
		const { id } = modelChoice(GLM52);
		const { site, field, settled } = page(
			undefined,
			`?model=${id}&strategy=low-latency&tp=4&tp=8&cp=8&moe=deepep&speculative=dflash&dp=4%3Becho&role=bad&storage=file&write=write_back&x=y#share`
		);
		try {
			await settled();
			expect(field('serve').textContent).toBe(
				(await loadCookbookRecipe(`${GLM52}#strategy=low-latency`)).commands[0]
			);
			expect(Object.fromEntries(new URLSearchParams(site.location.search))).toEqual({
				model: id,
				x: 'y',
				strategy: 'low-latency',
			});
			expect(site.location.hash).toBe('#share');
			expect(field('playground').hasAttribute('open')).toBe(false);
		} finally {
			await site.happyDOM.close();
		}
	});

	test('shows and copies the selected Qwen machine’s launch command', async () => {
		const { site, field, change, settled } = page();
		const checkCommand = async (rank: number, label: string) => {
			const command = field('serve').textContent;
			expect(field('serve-label').textContent).toContain(label);
			expect(command).toContain(`--node-rank ${rank}`);
			expect(command).toContain(images.sglangRocm72);
			expect(command).toContain('--network host');
			expect(command).toContain('--host 127.0.0.1 --port 30000');
			expect(command).toContain('-e GLOO_SOCKET_IFNAME=');
			expect(field('serve-copy').textContent).toBe('Copy');
			field('serve-copy').click();
			expect(await site.navigator.clipboard.readText()).toBe(command);
		};
		try {
			change('model', `${SGLANG_ROOT}Qwen/Qwen3.8`, 'change');
			await settled();
			await checkCommand(0, 'Head node');
			change('node', '1', 'change');
			await checkCommand(1, 'Worker 1');
			change('node', '0', 'change');
			await checkCommand(0, 'Head node');
		} finally {
			await site.happyDOM.close();
		}
	});

	test('opening model help does not submit a lookup or disable help while loading', async () => {
		const { site, field, calls, change, submit, settled } = page();
		try {
			change('repo', CUSTOM);
			const form = field('lookup');
			const help = form.querySelector<HTMLButtonElement>('button[popovertarget]');
			const load = form.querySelector<HTMLButtonElement>('button[type="submit"]');
			help?.click();
			expect(calls).toHaveLength(0);
			submit();
			expect(load?.disabled).toBe(true);
			expect(help?.disabled).toBe(false);
			await settled();
			expect(load?.disabled).toBe(false);
			expect(field('name').textContent).toBe(CUSTOM);
		} finally {
			await site.happyDOM.close();
		}
	});

	test('associates the specific lookup failure with the field until it changes', async () => {
		const { site, field, change, submit, settled } = page(nativeHub(PARAMS, []));
		try {
			change('repo', NEMO);
			submit();
			await settled();
			expect(field('lookup-status').textContent).toContain('complete set of safetensors');
			expect(field('repo').getAttribute('aria-describedby')).toContain('fit-lookup-status');
			expect(field('import').hasAttribute('open')).toBe(true);
			expect(field('repo').getAttribute('aria-invalid')).toBe('true');
			expect(field('result').hidden).toBe(true);
			change('repo', CUSTOM);
			expect(field('lookup-status').textContent).toBe('');
			expect(field('repo').getAttribute('aria-invalid')).toBe('false');
			expect(field('repo').getAttribute('aria-describedby')).toBeNull();
		} finally {
			await site.happyDOM.close();
		}
	});

	test('updates layout, command and price, and suppresses impossible setups', async () => {
		const { site, field, change } = page();
		try {
			expect(field('rate').textContent).toBe('$2.99/hr');
			expect(field('demo').getAttribute('href')).toBe('/private-inference/deepseek-r1');
			change('context', '32768');
			expect(field('title').querySelector('strong')?.textContent).toBe('2');
			expect(field('rate').textContent).toBe('$5.98/hr');
			expect(field('detail-reserve').textContent).toBe('54.4 GB · 14.2% of 384 GB');
			field('fp8').click();
			expect(field('rate').textContent).toBe('$2.99/hr');
			expect(field('command-copy').dataset.copyCommandText).toContain(
				'--quantization fp8_per_tensor'
			);
			change('sequences', '128');
			expect(field('title').textContent).toBe('No single machine fits');
			expect(field('launch').hidden).toBe(true);
			expect(field('command').textContent).toBe('');
			expect(field('bar-remaining').hidden).toBe(true);
			expect(field('detail-cache').textContent).toBe('1374.4 GB · 89.5% of 1536 GB');
			change('model', 'Qwen/Qwen3-8B', 'change');
			expect(field('title').textContent).toBe('Memory estimate: 4 × MI300X');
			expect(field('bar-remaining').hidden).toBe(false);
			expect(field('demo').getAttribute('href')).toBe('/private-inference/qwen3');
			expect(field('launch').hidden).toBe(false);
			expect(field('command').textContent).toContain('vllm serve Qwen/Qwen3-8B');
		} finally {
			await site.happyDOM.close();
		}
	});
	test('validates custom URLs and restores the preset without a second lookup', async () => {
		const { site, field, calls, submit, change, settled } = page();
		try {
			change('repo', 'https://example.com/other/model');
			expect(field('result').hidden).toBe(true);
			submit();
			expect(field('repo').getAttribute('aria-invalid')).toBe('true');
			expect(calls).toHaveLength(0);
			change('repo', `https://huggingface.co/${CUSTOM}`);
			submit();
			await settled();
			expect(field('repo').getAttribute('aria-invalid')).toBe('false');
			expect(field('demo').getAttribute('href')).toBe('/private-inference');
			expect(field('name').textContent).toBe(CUSTOM);
			expect(field('command').textContent).toContain(`--revision ${SHA}`);
			expect(field('cloud-init').hidden).toBe(true);
			change('model', FIT_MODELS[0].id, 'change');
			expect(field('cloud-init').hidden).toBe(false);
			expect(field('command').textContent).toContain(`--revision ${FIT_MODELS[0].revision}`);
			expect(calls).toEqual([`${ORIGIN}${MODEL_LOOKUP_PATH}`]);
			expect(field('lookup').hidden).toBe(false);
			expect(field('repo').value).toBe(FIT_MODELS[0].id);
			change('repo', 'another/model');
			expect(field('result').hidden).toBe(true);
		} finally {
			await site.happyDOM.close();
		}
	});
});