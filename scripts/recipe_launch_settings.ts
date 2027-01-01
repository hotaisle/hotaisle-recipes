import { createHash } from 'node:crypto';

// The archive contains arbitrary commands, JSON, file names and machine identifiers.
// Only literal arguments or environment entries with a reviewed name AND value may leave it.
export interface ArchivedLaunch {
	argv?: string[];
	commands?: string[];
	environment?: Record<string, string>;
	settings?: { pins?: unknown };
}

type Settings = Record<string, string>;
type Format = (value: string) => string | undefined;

function oneOf(options: string): Format {
	const values = new Set(options.split(' '));
	return (value) => (values.has(value) ? value : undefined);
}

const COUNT = /^(?:0|[1-9]\d{0,7})$/u;
const FRACTION = /^(?:0(?:\.\d{1,4})?|1(?:\.0{1,4})?)$/u;
const count: Format = (value) => (COUNT.test(value) ? value : undefined);
const fraction: Format = (value) => (FRACTION.test(value) ? value : undefined);
const limit: Format = (value) => (value === 'auto' ? value : count(value));
const backend = oneOf(
	'auto aiter aiter_triton_mxfp4_bf16 dsa dsv4 flashinfer_cutlass rocm_aiter_fa ROCM_AITER_FA ROCM_AITER_MLA_SPARSE ROCM_AITER_UNIFIED_ATTN tilelang torch triton TRITON_ATTN TRITON_MLA'
);
const precision = oneOf(
	'auto awq bfloat16 float16 float32 fp8 fp8_e4m3 fp8_per_channel int8 mxfp8'
);
const parser = oneOf(
	'auto beam deepseek_r1 deepseek_v3 deepseek_v31 deepseek_v32 deepseek_v4 deepseek_v41 ergo gemma4 glm45 glm47 glm5_next hermes hy_v3 hy_v4 inkling intellect4 internlm k2_horizon kimi_k2 lfm2 ling3 llama3 mimo minicpm5 minimax_m2 minimax_m3 mistral muse_glimmer nemotron_json nemotron_v3 openai openai_gptoss poolside_v1 qwen3 qwen3_coder qwen4 ripple seed_oss step3p5 step5'
);
const toggle: Format = (value) => {
	if (value === 'true' || value === '1' || value === 'True') {
		return 'enabled';
	}
	if (value === 'false' || value === '0' || value === 'False') {
		return 'disabled';
	}
};
const disabled: Format = (value) => (toggle(value) === 'enabled' ? 'disabled' : undefined);

// Aliases share one display name so switches between engines can be compared directly.
const fields = new Map<string, [string, Format]>();
function field(names: string, label: string, format: Format) {
	for (const name of names.split(' ')) {
		fields.set(name, [label, format]);
	}
}
field('--tp --tp-size --tensor-parallel-size', 'Tensor parallelism', count);
field('--ep --ep-size --expert-parallel-size', 'Expert parallelism', count);
field('--enable-expert-parallel', 'Expert parallelism', toggle);
field('--pp --pipeline-parallel-size', 'Pipeline parallelism', count);
field('--dp --data-parallel-size', 'Data parallelism', count);
field('--attn-dp-size', 'Attention data parallelism', count);
field('--max-model-len --context-length --ctx-size', 'Context limit', limit);
field('--max-num-seqs', 'Sequence limit', count);
field('--max-num-batched-tokens', 'Batch token limit', count);
field('--max-running-requests', 'Request limit', count);
field('--chunked-prefill-size', 'Chunked prefill', count);
field('--max-prefill-tokens', 'Prefill token limit', count);
field('--enable-chunked-prefill', 'Chunked prefill', toggle);
field('--enable-prefill-delayer', 'Prefill delay', toggle);
field('--gpu-memory-utilization', 'GPU memory target', fraction);
field('--mem-fraction-static', 'Static memory fraction', fraction);
field('--block-size', 'Cache block size', count);
field('--page-size', 'Page size', count);
field('--dtype', 'Data type', precision);
field('--kv-cache-dtype', 'KV cache precision', precision);
field('--quantization', 'Weight quantization', precision);
field('--attention-backend', 'Attention backend', backend);
field('--moe-backend --moe-runner-backend', 'MoE backend', backend);
field('--linear-backend', 'Linear backend', backend);
field('--dsa-prefill-backend', 'DSA prefill backend', backend);
field('--dsa-decode-backend', 'DSA decode backend', backend);
field('--mm-encoder-tp-mode', 'Encoder parallelism', oneOf('data weights'));
field('--language-model-only', 'Language model only', toggle);
field('--limit-mm-per-prompt.image', 'Images per prompt', count);
field('--limit-mm-per-prompt.video', 'Videos per prompt', count);
field('--allowed-local-media-path', 'Local media access', (value) =>
	value === '/' ? 'enabled' : undefined
);
field('--enforce-eager', 'Eager execution', toggle);
field('--enable-prefix-caching', 'Prefix caching', toggle);
field('--no-enable-prefix-caching --disable-prefix-caching', 'Prefix caching', disabled);
field('--disable-radix-cache', 'Radix cache', disabled);
field('--async-scheduling', 'Async scheduling', toggle);
field('--enable-auto-tool-choice', 'Automatic tool choice', toggle);
field('--tool-call-parser', 'Tool call parser', parser);
field('--reasoning-parser --reasoning-config.reasoning_parser', 'Reasoning parser', parser);
field('--tokenizer-mode', 'Tokenizer mode', parser);
field('--trust-remote-code', 'Remote model code', toggle);
field('--load-format', 'Weight loading format', oneOf('auto safetensors mistral'));
field('--model-loader-extra-config.enable_weights_track', 'Weight tracking', toggle);
field('--model-loader-extra-config.num_threads', 'Weight loading threads', count);
field('--parallel', 'Parallel slots', count);
field('--gpu-layers', 'GPU layers', (value) => (value === 'all' ? value : count(value)));
field('--split-mode', 'GPU split mode', oneOf('none layer row tensor'));
field('--fit', 'Automatic fit', oneOf('on off'));
field('--kv-unified', 'Unified KV cache', toggle);
field('--cpu-offload-gb', 'CPU offload (GB)', count);
field('--engram-config.cpu_offload', 'Engram CPU offload', toggle);
field('--enable-lora', 'LoRA', toggle);
field('--max-loras', 'LoRA limit', count);
field('--max-lora-rank', 'LoRA rank limit', count);
field('--lora-split-k-reduction', 'LoRA split-K reduction', oneOf('kernel atomic'));
field(
	'--speculative-algorithm --spec-method --speculative-config.method',
	'Speculative decoding',
	oneOf('dspark eagle3 EAGLE mtp')
);
field('--spec-tokens --speculative-config.num_speculative_tokens', 'Speculative tokens', count);
field('--speculative-config.draft_sample_method', 'Draft sampling', oneOf('probabilistic greedy'));
field('--speculative-config.enable_adaptive_verification', 'Adaptive verification', toggle);
field('--speculative-num-steps', 'Speculative steps', count);
field('--speculative-eagle-topk', 'EAGLE top-k', count);
field('--speculative-num-draft-tokens', 'Draft tokens', count);
field('--cuda-graph-max-bs', 'Graph batch limit', count);
field('--cuda-graph-max-bs-decode', 'Decode graph batch limit', count);
field('--cuda-graph-backend-prefill', 'Prefill graphs', oneOf('disabled full'));
field('--cuda-graph-backend-decode', 'Decode graphs', oneOf('disabled full'));
field('--compilation-config.mode', 'Compilation mode', oneOf('0 1 2 3'));
field(
	'--compilation-config.cudagraph_mode',
	'Graph mode',
	oneOf('FULL_DECODE_ONLY FULL_AND_PIECEWISE FULL PIECEWISE NONE')
);
field('--compilation-config.max_cudagraph_capture_size', 'Graph capture limit', count);
field('VLLM_ROCM_USE_AITER SGLANG_USE_AITER', 'AITER kernels', toggle);
field('VLLM_ROCM_USE_AITER_MOE', 'AITER MoE', toggle);
field('VLLM_ROCM_USE_AITER_MHA', 'AITER multi-head attention', toggle);
field('VLLM_ROCM_USE_AITER_LINEAR', 'AITER linear layers', toggle);
field('VLLM_ROCM_USE_AITER_RMSNORM', 'AITER RMSNorm', toggle);
field('SGLANG_USE_AITER_UNIFIED_ATTN', 'Unified AITER attention', toggle);
field('SGLANG_AITER_MLA_PERSIST', 'Persistent AITER MLA', toggle);
field('SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK', 'AITER block-scale CK', toggle);
field('AITER_ONLINE_TUNE', 'AITER online tuning', toggle);
field('SGLANG_ENABLE_WAR_BARRIER', 'Write-after-read barrier', toggle);
field('VLLM_USE_FASTOKENS', 'Fastokens tokenizer', toggle);
field('VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT', 'KV cache shuffling', toggle);
field('VLLM_USE_BREAKABLE_CUDAGRAPH', 'Breakable graphs', toggle);
field('VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD', 'MXFP8 dequantization at load', toggle);
field('VLLM_LORA_ENABLE_DUAL_STREAM', 'Dual-stream LoRA', toggle);

const nested = new Set([
	'--compilation-config',
	'--engram-config',
	'--limit-mm-per-prompt',
	'--model-loader-extra-config',
	'--reasoning-config',
	'--speculative-config',
]);

function record(value: unknown): Record<string, unknown> | undefined {
	if (value && typeof value === 'object' && !Array.isArray(value)) {
		return value as Record<string, unknown>;
	}
}

function add(settings: Settings, name: string, value?: string) {
	const rule = fields.get(name);
	if (!rule) {
		return;
	}
	const [label, format] = rule;
	const bare = format === toggle || format === disabled;
	const result = format(value ?? (bare && name.startsWith('--') ? 'true' : ''));
	if (result !== undefined) {
		settings[label] = result;
	} else if (Object.hasOwn(settings, label)) {
		// Never retain an earlier value when a later override can't be published.
		Reflect.deleteProperty(settings, label);
	}
}

function jsonOptions(settings: Settings, name: string, value: string) {
	let parsed: unknown;
	try {
		parsed = JSON.parse(value);
	} catch {
		return;
	}
	for (const [key, option] of Object.entries(record(parsed) ?? {})) {
		if (
			typeof option === 'number' ||
			typeof option === 'string' ||
			typeof option === 'boolean'
		) {
			add(settings, `${name}.${key}`, String(option));
		}
	}
}

const ARGUMENT = /^(?<name>--[a-z][\w.-]*)(?:=(?<value>[^\r\n]*))?$/u;
function argumentsToSettings(settings: Settings, argv: string[]) {
	let structured: Set<string> | undefined;
	for (const [i, arg] of argv.entries()) {
		if (arg === '--') {
			break;
		}
		const match = ARGUMENT.exec(arg)?.groups;
		if (!match) {
			continue;
		}
		const name = match.name.includes('.') ? match.name : match.name.replaceAll('_', '-');
		const next = argv[i + 1];
		const value = match.value ?? (next?.startsWith('-') ? undefined : next);
		if (nested.has(name)) {
			// Different engines replace or merge repeated JSON options differently.
			structured ??= new Set();
			if (!value || structured.has(name)) {
				return false;
			}
			structured.add(name);
			jsonOptions(settings, name, value);
		} else {
			add(settings, name, value);
		}
	}
	return true;
}

// A few measured revisions saved literal shell commands instead of argv. Support only
// a single launch, not shell expansion, pipelines or code embedded inside quoted words.
const WORD =
	/[ \t]*(?:'(?<single>[^']*)'|"(?<double>[^"`\n\\]*)"|(?<plain>[^\s'"`;&|<>#()$\\]+|&&))(?=[ \t]|$)/guy;
const CACHE_VOLUME = /^\$(?:[A-Z_]+|\{[A-Z_]+:-[\w-]+\})(?:\/[\w.-]+)*:\/models(?::ro)?$/u;
function commandLaunch(command: string) {
	const line = command
		.replaceAll(/\\\r?\n/gu, '')
		.replaceAll('&&\n', '&& ')
		.trim();
	const words: string[] = [];
	let end = 0;
	for (const token of line.matchAll(WORD)) {
		const { single, double, plain } = token.groups ?? {};
		// An archive cache mount is one Docker option, never an engine argument.
		if (double?.includes('$') && (words.at(-1) !== '-v' || !CACHE_VOLUME.test(double))) {
			return;
		}
		if (single === '&&' || double === '&&') {
			return;
		}
		words.push(single ?? double ?? plain);
		end = token.index + token[0].length;
	}
	if (end !== line.length) {
		return;
	}
	const start = words[0] === 'curl' ? words.indexOf('&&') + 1 : 0;
	const argv = start ? words.slice(start) : words;
	if (argv.includes('&&')) {
		return;
	}
	if (argv[0] === 'docker' && argv[1] === 'run') {
		return dockerLaunch(argv);
	}
	if (isEngine(argv)) {
		return { argv, environment: undefined };
	}
}

function isEngine([executable, first, second]: string[]) {
	return (
		(executable === 'vllm' && first === 'serve') ||
		executable === '/app/llama-server' ||
		executable === 'llama-server' ||
		(executable === 'python3' && first === '-m' && second === 'sglang.launch_server')
	);
}

// Only these archived installers have been reviewed to forward argv to vLLM.
const FORWARDERS = new Set([
	'03083c7ce68326056cfa83e3509421fcba81a636ba42fd093b8ffd843da589ff',
	'bfe34deca1258f30361533c96eb9fe6c3aa536010d0716cfed7634cc7134ea46',
	'2e47602a82b382c0bdf57d36a1f03ec63524de81180826595ce473f9c4633342',
]);
const DOCKER_VALUES = new Set([
	'--device',
	'--group-add',
	'--shm-size',
	'-p',
	'-e',
	'--env',
	'--ipc',
	'--ulimit',
	'-v',
	'--network',
	'--security-opt',
	'--user',
	'--cap-drop',
	'--entrypoint',
]);

function dockerEnvironment(environment: Record<string, string>, assignment: string) {
	const equal = assignment.indexOf('=');
	const name = assignment.slice(0, equal);
	if (equal > 0 && fields.has(name)) {
		environment[name] = assignment.slice(equal + 1);
	}
}

function dockerOptions(words: string[]) {
	const environment: Record<string, string> = {};
	let entrypoint: string | undefined;
	let i = 2;
	while (words[i]?.startsWith('-')) {
		const option = words[i];
		i += 1;
		if (option === '--rm' || option === '-i') {
			continue;
		}
		const separator = option.indexOf('=');
		const flag = separator < 0 ? option : option.slice(0, separator);
		const value = separator < 0 ? words[i] : option.slice(separator + 1);
		if (!(DOCKER_VALUES.has(flag) && value)) {
			return;
		}
		if (separator < 0) {
			i += 1;
		}
		if (flag === '--entrypoint') {
			entrypoint = value;
		} else if (flag === '-e' || flag === '--env') {
			dockerEnvironment(environment, value);
		}
	}
	// The first positional argument is the image. Never scan its arguments for an engine.
	return words[i] ? { entrypoint, environment, start: i + 1 } : undefined;
}

function dockerLaunch(words: string[]) {
	const options = dockerOptions(words);
	if (!options) {
		return;
	}
	const { entrypoint, environment, start } = options;
	let argv = words.slice(start);
	if (entrypoint) {
		argv.unshift(entrypoint);
	}
	if (
		argv.slice(0, 5).join(' ') === 'python3 -I -B -S -c' &&
		argv[6] === 'vllm' &&
		FORWARDERS.has(createHash('sha256').update(argv[5]).digest('hex'))
	) {
		argv = argv.slice(6);
	}
	if (isEngine(argv)) {
		return { argv, environment };
	}
}

const INDEX_PATCHES: Record<string, [string, string]> = {
	'vllm-76830': ['Cache compression', 'vLLM PR #76830'],
	'vllm-70294': ['Key indexer', 'vLLM PR #70294'],
	'sglang-61546': ['FP8 index cache', 'SGLang PR #61546'],
};
const AITER_PATCHES: Record<string, string> = {
	'8424': 'AITER unified attention',
	'9383': 'AITER fused MoE',
	'9687': 'AITER unified attention',
	'10225': 'AITER GEMM tuning',
};
const TUNING = oneOf('9534 76119 76126 76184 76528 76559 76649');
const SGLANG_PATCHES: Record<string, string> = {
	'r1-absorb': 'V-absorb (PR #51408)',
	'glm53f-mhc': 'mHC (PR #44544)',
	ling31: 'PRs #60656 and #60887',
};

function addExperiments(settings: Settings, pins: Record<string, unknown>) {
	const index = record(pins.indexOverlay);
	if (index && typeof index.profile === 'string') {
		const patch = Object.hasOwn(INDEX_PATCHES, index.profile) && INDEX_PATCHES[index.profile];
		if (patch && (index.arm === 'control' || index.arm === index.profile)) {
			settings.Patch = `${patch[0]}: ${index.arm === 'control' ? 'original (control)' : patch[1]}`;
		}
	}
	const pair = record(pins.aiterPair);
	if (pair && typeof pair.pr === 'string') {
		const operation = Object.hasOwn(AITER_PATCHES, pair.pr) && AITER_PATCHES[pair.pr];
		if (operation && (pair.arm === 'control' || pair.arm === 'treatment')) {
			settings[operation] = pair.arm === 'control' ? 'original (control)' : `PR #${pair.pr}`;
		}
	}
}

const DIGEST = /^[\da-f]{64}$/u;
function addPatches(settings: Settings, pins: Record<string, unknown>) {
	addExperiments(settings, pins);
	const tuning = record(pins.tuning);
	if (tuning?.baseline === false && typeof tuning.pr === 'string' && TUNING(tuning.pr)) {
		settings.Patch = `MoE tuning: ${tuning.pr === '9534' ? 'AITER' : 'vLLM'} PR #${tuning.pr}`;
	}
	if (record(pins.groupedTopk)?.pr === 76_953) {
		settings['Grouped top-k routing'] = 'vLLM PR #76953';
	}
	const profile = record(pins.sglangOverlay)?.profile;
	if (typeof profile === 'string' && Object.hasOwn(SGLANG_PATCHES, profile)) {
		settings['SGLang patch'] = SGLANG_PATCHES[profile];
	}
	const zipapp = record(pins.portable)?.zipapp;
	if (typeof zipapp === 'string' && DIGEST.test(zipapp)) {
		settings.Launcher = 'portable';
	}
}

function addEnvironment(settings: Settings, env?: Record<string, string>) {
	if (!env) {
		return;
	}
	for (const [name, value] of Object.entries(env)) {
		if (!name.startsWith('--')) {
			add(settings, name, value);
		}
	}
}

export function launchSettings(
	launch: ArchivedLaunch,
	evidence: Record<string, unknown> | undefined,
	fingerprint: (input: unknown) => string
) {
	const command =
		!launch.argv && launch.commands?.length === 1
			? commandLaunch(launch.commands[0])
			: undefined;
	const argv = launch.argv ?? command?.argv;
	if (!argv) {
		return;
	}
	const proof = record(evidence?.launch);
	if (proof?.engineArgvSha256 !== undefined) {
		const extra = proof.metricsFlag;
		const actual =
			extra === '--metrics' || extra === '--enable-metrics' ? [...argv, extra] : argv;
		if (proof.engineArgvSha256 !== fingerprint(actual)) {
			return;
		}
	}
	const settings: Settings = {};
	if (!argumentsToSettings(settings, argv)) {
		return;
	}
	addEnvironment(settings, command?.environment);
	addEnvironment(settings, launch.environment);
	const pins = record(launch.settings?.pins);
	if (pins) {
		addPatches(settings, pins);
	}
	const modules = record(evidence?.nativeTokenizer)?.modules;
	if (
		Array.isArray(modules) &&
		record(modules[0])?.file === 'encoding_qwen4.py' &&
		record(modules[1])?.file === 'tokenization_qwen4.py'
	) {
		settings.Tokenizer = 'native Qwen4';
	}
	// An empty public subset is different from a missing or unverifiable launch.
	return settings;
}
