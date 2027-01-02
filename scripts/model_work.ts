import data from '@/data/recipes/model-work.json';

interface Checkpoint {
	architecture: string;
	fp8?: string[];
	// Some checkpoints exclude whole layers of an otherwise quantized projection.
	fp8ExpertLayers?: number;
	fp8MambaLayers?: number;
}

interface Attention {
	dim: number;
	gate?: number;
	heads: number;
	kv: number;
	layers: number;
	reuseKV?: number;
	tiedKV?: boolean;
	value?: number;
	valueExperts?: { layers: number; experts: number; active: number };
	window?: number;
}

interface Architecture {
	attention?: Attention[];
	conv?: { layers: number; kernel: number };
	delta?: {
		layers: number;
		keyHeads: number;
		keyDim: number;
		valueHeads: number;
		valueDim: number;
		kernel: number;
	};
	dense?: { layers: number; width: number; doubleWidthLayers?: number };
	gatedResidual?: { branches: number; rank: number; pleDim: number; pleKernel: number };
	hc?: { layers: number; streams: number };
	hidden: number;
	indexer?: {
		layers: number;
		heads: number;
		dim: number;
		topK: number;
		weighted?: boolean;
		blockSize?: number;
		poolGate?: boolean;
	};
	kda?: { layers: number; heads: number; dim: number; kernel: number; gateRank?: number };
	linear?: { layers: number; heads: number; dim: number };
	mamba?: {
		layers: number;
		heads: number;
		dim: number;
		groups: number;
		state: number;
		kernel: number;
	};
	mla?: {
		layers: number;
		// Layer counts already include all passes through the loop.
		loop?: { layers: number; cycles: number; window: number };
		heads: number;
		queryRank?: number;
		kvRank: number;
		nope: number;
		rope: number;
		value: number;
		gate?: number;
	};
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
	vocab: number;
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

// The block-end token is the first query that can see a complete index block.
function blockPairs(tokens: number, blockSize: number) {
	const blocks = Math.floor(tokens / blockSize);
	return blocks * (tokens + 1) - blockSize * pairs(blocks);
}

function groupedAttention(a: Attention, hidden: number, attended: number, project: Project) {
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
	return a.layers * a.heads * (a.dim + value) * attended;
}

function indexerWork(
	indexer: NonNullable<Architecture['indexer']>,
	hidden: number,
	queryRank: number,
	tokens: number,
	project: Project
) {
	const { layers, heads, dim, weighted, poolGate, blockSize } = indexer;
	project(layers * dim * (heads * queryRank + hidden), 'indexer');
	if (weighted) {
		project(layers * heads * hidden);
	}
	if (poolGate) {
		project(layers * hidden * dim);
	}
	const indexed = blockSize ? blockPairs(tokens, blockSize) : pairs(tokens);
	return layers * heads * dim * indexed;
}

function attentionWork(model: Architecture, tokens: number, project: Project) {
	const { hidden, attention, mla, indexer } = model;
	let scores = 0;
	// Qwen and GLM Flash cap complete blocks, keeping the unfinished tail.
	const dropped =
		indexer?.blockSize && tokens > indexer.topK
			? indexer.blockSize * blockPairs(tokens - indexer.topK, indexer.blockSize)
			: 0;
	if (attention) {
		for (const group of attention) {
			const attended = pairs(tokens, group.window) - dropped;
			scores += groupedAttention(group, hidden, attended, project);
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
		const attended = indexer?.blockSize
			? pairs(tokens) - dropped
			: pairs(tokens, indexer?.topK);
		const headWork = heads * (nope + rope + value);
		scores += layers * headWork * attended;
		if (mla.loop) {
			// Later passes attend to the original selections plus a separate local KV bank.
			const { cycles, window } = mla.loop;
			project(cycles * hidden);
			scores += (cycles - 1) * mla.loop.layers * headWork * pairs(tokens, window);
		}
	}
	if (indexer) {
		scores += indexerWork(indexer, hidden, mla?.queryRank ?? hidden, tokens, project);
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
	if (model.gatedResidual) {
		const { branches, rank, pleDim, pleKernel } = model.gatedResidual;
		const channels = hidden * branches;
		// Two residual reads and writes per layer, plus a final read.
		project(channels * ((2 * layers + 1) * 2 * rank + 2 * layers * branches));
		// N-gram keys, shared value, branch dot products and depthwise convolution.
		project(pleDim * (channels + hidden) + channels * (1 + pleKernel));
	}
	project(hidden * layers * (experts + (sharedGate ? 1 : 0)));
	project(matrices * hidden * layers * (shared ?? 0), 'shared');
	project(2 * hidden * layers * (latent ?? 0));
	const routed = matrices * (latent ?? hidden) * active * width;
	const quantized = pin.fp8ExpertLayers ?? layers;
	project(routed * quantized, 'routed');
	project(routed * (layers - quantized));
}

function recurrent(model: Architecture, pin: Checkpoint, project: Project) {
	const { hidden, delta, kda, conv, linear, mamba } = model;
	if (linear) {
		const { layers, heads, dim } = linear;
		// Ling/Ring: Q, K, V, output and gate, then a state update and read per head.
		project(5 * layers * hidden * heads * dim, 'linear');
		project(2 * layers * heads * dim * dim);
	}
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
		!(pin && Number.isSafeInteger(input)) ||
		input < 1 ||
		!Number.isSafeInteger(output) ||
		output < 1
	) {
		return;
	}
	const model = architectures[pin.architecture];
	// Prefill supplies the first sample. Never run the final sample through the decoder.
	const tokens = input + output - 1;
	if (model.indexer && !model.mla && !model.indexer.blockSize && tokens > model.indexer.topK) {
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
	if (model.hc) {
		// Each attention and MLP block projects then applies pre, post and mixing coefficients.
		const { layers, streams } = model.hc;
		const coefficients = streams * (streams + 2);
		project(2 * layers * coefficients * (streams + 1) * model.hidden);
	}
	feedForward(model, pin, project);
	recurrent(model, pin, project);
	const scores = attentionWork(model, tokens, project);
	// Only sampled positions need logits, even with a tied embedding. Two FLOPs per MAC.
	const logits = model.hidden * model.vocab * output;
	return { fp8: 2 * fp8 * tokens, bf16: 2 * (bf16 * tokens + scores + logits) };
}
