import data from '@/data/recipes/model-work.json';

interface Checkpoint {
	architecture: string;
	fp8?: string[];
	// Some checkpoints exclude whole layers of an otherwise quantized projection.
	fp8ExpertLayers?: number;
	fp8MambaLayers?: number;
}

interface Attention {
	layers: number;
	heads: number;
	kv: number;
	dim: number;
	value?: number;
	window?: number;
	gate?: number;
	tiedKV?: boolean;
	reuseKV?: number;
	valueExperts?: { layers: number; experts: number; active: number };
}

interface Architecture {
	hidden: number;
	vocab: number;
	attention?: Attention[];
	mla?: {
		layers: number;
		heads: number;
		queryRank?: number;
		kvRank: number;
		nope: number;
		rope: number;
		value: number;
		gate?: number;
	};
	indexer?: { layers: number; heads: number; dim: number; topK: number; weighted?: boolean };
	dense?: { layers: number; width: number; doubleWidthLayers?: number };
	moe?: {
		layers: number;
		experts: number;
		active: number;
		width: number;
		shared?: number;
		sharedGate?: boolean;
		latent?: number;
	};
	perLayerInput?: number;
	delta?: {
		layers: number;
		keyHeads: number;
		keyDim: number;
		valueHeads: number;
		valueDim: number;
		kernel: number;
	};
	kda?: { layers: number; heads: number; dim: number; kernel: number; gateRank?: number };
	mamba?: {
		layers: number;
		heads: number;
		dim: number;
		groups: number;
		state: number;
		kernel: number;
	};
	conv?: { layers: number; kernel: number };
}

const checkpoints: Record<string, Checkpoint> = data.checkpoints;
const architectures: Record<string, Architecture> = data.architectures;

// Matrix entries used per forward token. An unmarked operation has the dense 16-bit
// reference, including weight-only quantization. This is not a trace of kernel dtypes.
type Project = (entries: number, group?: string) => void;

function pairs(tokens: number, window = tokens) {
	const width = Math.min(tokens, window);
	return (width * (2 * tokens - width + 1)) / 2;
}

function groupedAttention(a: Attention, hidden: number, tokens: number, project: Project) {
	const value = a.value ?? a.dim;
	const kvLayers = a.layers - (a.reuseKV ?? 0);
	const kv = a.kv * (a.dim + (a.tiedKV ? 0 : value));
	project(hidden * (a.layers * a.heads * a.dim + kvLayers * kv), 'qkv');
	project(hidden * a.layers * a.heads * value, 'output');
	project(hidden * a.layers * (a.gate ?? 0), 'gate');
	// MoVA replaces one ordinary V projection with a router and top-k V projections.
	const v = a.valueExperts;
	if (v) {
		project(hidden * v.layers * (v.experts + (v.active - 1) * a.kv * value));
	}
	return a.layers * a.heads * (a.dim + value) * pairs(tokens, a.window);
}

function attentionWork(model: Architecture, tokens: number, project: Project) {
	const { hidden, attention, mla, indexer } = model;
	let scores = 0;
	if (attention) {
		for (const group of attention) {
			scores += groupedAttention(group, hidden, tokens, project);
		}
	}
	if (mla) {
		// Canonical unabsorbed MLA, not a particular backend's decode optimization.
		const { layers, heads, queryRank, kvRank, nope, rope, value } = mla;
		project(layers * hidden * (queryRank ?? 0), 'queryDown');
		project(layers * (queryRank ?? hidden) * heads * (nope + rope), 'queryUp');
		project(layers * hidden * (kvRank + rope), 'kvDown');
		project(layers * kvRank * heads * (nope + value), 'kvUp');
		project(layers * hidden * heads * value, 'output');
		project(layers * hidden * (mla.gate ?? 0));
		scores += layers * heads * (nope + rope + value) * pairs(tokens, indexer?.topK);
	}
	if (indexer) {
		const { layers, heads, dim, weighted } = indexer;
		project(layers * dim * (heads * (mla?.queryRank ?? hidden) + hidden), 'indexer');
		if (weighted) {
			project(layers * heads * hidden);
		}
		scores += layers * heads * dim * pairs(tokens);
	}
	return scores;
}

function feedForward(model: Architecture, pin: Checkpoint, project: Project) {
	const { hidden, dense, moe, perLayerInput } = model;
	// Nemotron-H uses two ReLU² matrices instead of gated up, gate and down.
	const matrices = model.mamba ? 2 : 3;
	if (dense) {
		const layers = dense.layers + (dense.doubleWidthLayers ?? 0);
		project(matrices * hidden * dense.width * layers, 'dense');
		if (perLayerInput) {
			// Gemma's model-wide input projection, then gate and return projection per layer.
			project(3 * hidden * dense.layers * perLayerInput);
		}
	}
	if (!moe) {
		return;
	}
	const { layers, experts, active, width, latent, shared, sharedGate } = moe;
	project(hidden * layers * (experts + (sharedGate ? 1 : 0)));
	project(matrices * hidden * layers * (shared ?? 0), 'shared');
	project(2 * hidden * layers * (latent ?? 0));
	const routed = matrices * (latent ?? hidden) * active * width;
	const quantized = pin.fp8ExpertLayers ?? layers;
	project(routed * quantized, 'routed');
	project(routed * (layers - quantized));
}

function recurrent(model: Architecture, pin: Checkpoint, project: Project) {
	const { hidden, delta, kda, conv, mamba } = model;
	if (delta) {
		const { layers, keyHeads, keyDim, valueHeads, valueDim, kernel } = delta;
		const values = valueHeads * valueDim;
		const qkv = 2 * keyHeads * keyDim + values;
		project(layers * hidden * (qkv + 2 * values), 'delta'); // QKV, Z and output
		project(layers * (2 * hidden * valueHeads + kernel * qkv)); // A/B and depthwise conv
		// Delta rule: state-key read, rank-one update and state-query read.
		project(3 * layers * values * keyDim);
	}
	if (kda) {
		const { layers, heads, dim, kernel, gateRank } = kda;
		const width = heads * dim;
		const gate = gateRank ? gateRank * (hidden + width) : hidden * width;
		project(layers * (4 * hidden * width + 2 * gate), 'kda');
		project(layers * (hidden * heads + 3 * width * (kernel + dim)));
	}
	if (conv) {
		project(conv.layers * hidden * (4 * hidden + conv.kernel));
	}
	if (mamba) {
		const { layers, heads, dim, groups, state, kernel } = mamba;
		const width = heads * dim;
		const channels = width + 2 * groups * state;
		const projections = hidden * (channels + 2 * width + heads);
		const quantized = pin.fp8MambaLayers ?? layers;
		project(quantized * projections, 'mamba');
		project((layers - quantized) * projections);
		// Depthwise convolution, rank-one state update and output read.
		project(layers * (kernel * channels + 2 * state * width));
	}
}

/** Useful text-decoder FLOPs for one uncached request, not physical GPU operations. */
export function modelWork(
	checkpoint: string,
	revision: string,
	input: number,
	output: number
): { fp8: number; bf16: number } | undefined {
	const pin = checkpoints[`${checkpoint}@${revision}`];
	if (
		!pin ||
		!Number.isSafeInteger(input) ||
		input < 1 ||
		!Number.isSafeInteger(output) ||
		output < 1
	) {
		return;
	}
	const model = architectures[pin.architecture];
	// Prefill supplies the first sample. Never run the final sample through the decoder.
	const tokens = input + output - 1;
	if (model.indexer && !model.mla && tokens > model.indexer.topK) {
		// Block-sparse selections beyond the all-blocks regime depend on the prompt.
		return;
	}
	let fp8 = 0;
	let bf16 = 0;
	const project: Project = (entries, group) => {
		if (group && pin.fp8?.includes(group)) {
			fp8 += entries;
		} else {
			bf16 += entries;
		}
	};
	feedForward(model, pin, project);
	recurrent(model, pin, project);
	const scores = attentionWork(model, tokens, project);
	// Only sampled positions need logits, even with a tied embedding. Two FLOPs per MAC.
	const logits = model.hidden * model.vocab * output;
	return { fp8: 2 * fp8 * tokens, bf16: 2 * (bf16 * tokens + scores + logits) };
}
