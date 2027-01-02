import sglang from '@/data/recipes/sglang-reference.json';
import vllm from '@/data/recipes/vllm-reference.json';
import { measuredSettings } from '@/lib/measured-settings.ts';
import { ENGINES, formatGB } from '@/lib/model-fit.ts';
import { reference } from '@/scripts/command-parameter-references.ts';
import { commandSettings, settingId } from '@/scripts/command-parameters.ts';

// Display names in historical measurements aren't necessarily valid flags.
// Map them to each engine’s own spelling, never to another engine’s defaults.
const common = {
	'Tensor parallelism': '--tensor-parallel-size',
	'Pipeline parallelism': '--pipeline-parallel-size',
	'Data parallelism': '--data-parallel-size',
	'Data type': '--dtype',
	'KV cache precision': '--kv-cache-dtype',
	'Weight quantization': '--quantization',
	'Attention backend': '--attention-backend',
	'Reasoning parser': '--reasoning-parser',
	'Tool call parser': '--tool-call-parser',
	'Remote model code': '--trust-remote-code',
	'AITER online tuning': 'AITER_ONLINE_TUNE',
};
const vllmLabels = {
	...common,
	'Context limit': '--max-model-len',
	'Sequence limit': '--max-num-seqs',
	'Maximum sequences': '--max-num-seqs',
	'Batch token limit': '--max-num-batched-tokens',
	'Chunked prefill': '--enable-chunked-prefill',
	'GPU memory target': '--gpu-memory-utilization',
	'GPU memory limit': '--gpu-memory-utilization',
	'Cache block size': '--block-size',
	'Expert parallelism': '--enable-expert-parallel',
	'MoE backend': '--moe-backend',
	'Linear backend': '--linear-backend',
	'Encoder parallelism': '--mm-encoder-tp-mode',
	'Language model only': '--language-model-only',
	'Images per prompt': '--limit-mm-per-prompt.image',
	'Videos per prompt': '--limit-mm-per-prompt.video',
	'Local media access': '--allowed-local-media-path',
	'Eager execution': '--enforce-eager',
	'Prefix caching': '--enable-prefix-caching',
	'Async scheduling': '--async-scheduling',
	'Automatic tool choice': '--enable-auto-tool-choice',
	'Tokenizer mode': '--tokenizer-mode',
	'Tool parser': '--tool-call-parser',
	Tokenizer: '--tokenizer',
	'Weight loading format': '--load-format',
	'Weight tracking': '--model-loader-extra-config.enable_weights_track',
	'Weight loading threads': '--model-loader-extra-config.num_threads',
	'CPU offload (GB)': '--cpu-offload-gb',
	'Engram CPU offload': '--engram-config.cpu_offload',
	LoRA: '--enable-lora',
	'LoRA adapter': '--lora-modules',
	'LoRA limit': '--max-loras',
	'LoRA rank limit': '--max-lora-rank',
	'Maximum LoRA rank': '--max-lora-rank',
	'LoRA split-K reduction': '--lora-split-k-reduction',
	'Speculative decoding': '--speculative-config.method',
	'Speculative tokens': '--speculative-config.num_speculative_tokens',
	'Draft sampling': '--speculative-config.draft_sample_method',
	'Adaptive verification': '--speculative-config.enable_adaptive_verification',
	'Compilation mode': '--compilation-config.mode',
	'Graph mode': '--compilation-config.cudagraph_mode',
	'Graph capture limit': '--max-cudagraph-capture-size',
	'RoPE and KV cache fusion': '--compilation-config.pass_config.fuse_rope_kvcache',
	'Inductor graph partitioning': '--compilation-config.use_inductor_graph_partition',
	'AITER kernels': 'VLLM_ROCM_USE_AITER',
	'AITER MoE': 'VLLM_ROCM_USE_AITER_MOE',
	'AITER multi-head attention': 'VLLM_ROCM_USE_AITER_MHA',
	'AITER linear layers': 'VLLM_ROCM_USE_AITER_LINEAR',
	'AITER RMSNorm': 'VLLM_ROCM_USE_AITER_RMSNORM',
	'Fastokens tokenizer': 'VLLM_USE_FASTOKENS',
	'KV cache shuffling': 'VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT',
	'Breakable graphs': 'VLLM_USE_BREAKABLE_CUDAGRAPH',
	'MXFP8 dequantization at load': 'VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD',
	'Dual-stream LoRA': 'VLLM_LORA_ENABLE_DUAL_STREAM',
	'API frontend': 'VLLM_USE_RUST_FRONTEND',
	'OpenMP threads': 'OMP_NUM_THREADS',
	'Model ID': '--served-model-name',
	Attention: '--attention-backend',
	'Gated delta prefill': '--gdn-prefill-backend',
};
const sglangLabels = {
	...common,
	'Context limit': '--context-length',
	'Attention data parallelism': '--attention-data-parallel-size',
	'Expert parallelism': '--expert-parallel-size',
	'Request limit': '--max-running-requests',
	'Chunked prefill': '--chunked-prefill-size',
	'Prefill token limit': '--max-prefill-tokens',
	'Prefill delay': '--enable-prefill-delayer',
	'Static memory fraction': '--mem-fraction-static',
	'Page size': '--page-size',
	'MoE backend': '--moe-runner-backend',
	'DSA prefill backend': '--dsa-prefill-backend',
	'DSA decode backend': '--dsa-decode-backend',
	'DSA top-k': '--dsa-topk-backend',
	'Linear attention': '--linear-attn-backend',
	'Linear attention verification': '--linear-attn-verify-backend',
	'Hierarchical cache': '--enable-hierarchical-cache',
	'Radix cache': '--disable-radix-cache',
	'Speculative decoding': '--speculative-algorithm',
	'Speculative steps': '--speculative-num-steps',
	'EAGLE top-k': '--speculative-eagle-topk',
	'Draft tokens': '--speculative-num-draft-tokens',
	'Graph batch limit': '--cuda-graph-max-bs',
	'Decode graph batch limit': '--cuda-graph-max-bs-decode',
	'Prefill graphs': '--cuda-graph-backend-prefill',
	'Decode graphs': '--cuda-graph-backend-decode',
	'AITER kernels': 'SGLANG_USE_AITER',
	'Unified AITER attention': 'SGLANG_USE_AITER_UNIFIED_ATTN',
	'Persistent AITER MLA': 'SGLANG_AITER_MLA_PERSIST',
	'AITER block-scale CK': 'SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK',
	'Write-after-read barrier': 'SGLANG_ENABLE_WAR_BARRIER',
};
const llamaLabels = {
	'Context limit': '--ctx-size',
	'Context pool': '--ctx-size',
	'Parallel slots': '--parallel',
	'GPU layers': '--gpu-layers',
	'GPU split mode': '--split-mode',
	'Automatic fit': '--fit',
	'Unified KV cache': '--kv-unified',
	'KV cache': '--kv-unified',
	'Model file': '--model',
	'Model ID': '--alias',
	Adapter: '--lora',
	'LoRA scale': '--lora-scaled',
};

export const controls = {
	strategy: {
		name: 'Strategy',
		description:
			'Low-Latency favors fast replies to one chat. High-Throughput favors total tokens per second for batch jobs. Balanced serves several chats at once. Standard uses the model’s default tensor-parallel recipe.',
		source: 'https://cookbook.sglang.io/',
	},
	repo: {
		name: 'Model ID or URL',
		description:
			'Paste a Hugging Face model ID or a link to a model, vLLM recipe or SGLang Cookbook page. If the model is in our catalog, we’ll open its page.',
		source: 'https://huggingface.co/docs/hub/models-the-hub',
	},
	engine: {
		name: 'Inference engine',
		description: `The engine loads the weights, schedules requests and manages the cache. Our memory estimate reserves ${formatGB(ENGINES.vllm.reserve)} per GPU for vLLM and ${formatGB(ENGINES.sglang.reserve)} for SGLang. Actual memory use depends on the build and workload.`,
		source: reference('vLLM', '--gpu-memory-utilization'),
	},
	precision: {
		name: 'Weight precision',
		description:
			'Weights are the numbers a model learns during training. FP8 uses roughly half as much memory for weights as BF16, so you may need fewer GPUs. BF16 keeps more detail, which can help preserve answer quality.',
		source: reference('vLLM', '--quantization'),
	},
	context: {
		name: 'Context per request',
		description:
			'Your prompt, chat history and reply share one token budget. With 8,192 tokens, a 6,000-token input leaves 2,192 for the reply. A longer context needs more GPU memory.',
		source: reference('vLLM', '--max-model-len'),
	},
	sequences: {
		name: 'Concurrent requests',
		description:
			'How many requests the model handles at once. Each needs memory for its own context. If you’re trying one chat at a time, start with 1.',
		source: reference('SGLang', '--max-running-requests'),
	},
	node: {
		name: 'Machine',
		description:
			'For a model split across machines, select each machine to see its command. Run the head node command on the first machine and each worker command on its own machine.',
		source: reference('vLLM', '--node-rank'),
	},
};

interface Setting {
	aliases?: string[];
	description: string;
	name: string;
	source: string;
}

// This module is used only at build time. Neither full engine index ships
// with the model page; each link carries just its own description and URL.
function group(name: string, settings: Setting[], labels?: Record<string, string>) {
	const id = name.toLowerCase().replaceAll(/[ .]+/gu, '-');
	const byName = new Map<string, Setting>();
	for (const setting of settings) {
		byName.set(setting.name, setting);
		for (const alias of setting.aliases ?? []) {
			byName.set(alias, setting);
		}
	}
	if (labels) {
		for (const [label, key] of Object.entries(labels)) {
			const setting = byName.get(key);
			if (!setting) {
				throw new Error(`Missing ${name} setting ${key} for ${label}`);
			}
			setting.aliases?.push(label);
			byName.set(label, setting);
		}
	}
	return { name, id, settings, byName };
}

export const settingGroups = [
	group('Recipe controls', Object.values(controls)),
	group('vLLM', commandSettings('vLLM', vllm), vllmLabels),
	group('SGLang', commandSettings('SGLang', sglang), sglangLabels),
	group('llama.cpp', commandSettings('llama.cpp'), llamaLabels),
	...measuredSettings.map(({ name, settings }) => group(name, settings)),
	...(
		[
			'River',
			'SGLang Router',
			'vLLM Router',
			'Docker',
			'Docker build',
			'Shell',
			'Python',
			'curl',
			'base64',
			'tr',
		] as const
	).map((name) => group(name, commandSettings(name))),
];
const groups = new Map(settingGroups.map((section) => [section.name, section]));

export function settingHelp(
	engine: string,
	label: string
): { class: string; href: string; title: string } | undefined {
	// These host variables are shared across engines. Keep just one definition.
	const owner = label === 'NCCL_MIN_NCHANNELS' || label === 'OMP_NUM_THREADS' ? 'vLLM' : engine;
	for (const name of [owner, 'Runtime', 'Measured builds', 'Generation checks']) {
		const setting = groups.get(name)?.byName.get(label);
		if (setting) {
			return {
				class: 'docs-help',
				href: `/docs/settings#${settingId(name, setting.name)}`,
				title: `${setting.name}: ${setting.description}`,
			};
		}
	}
}
