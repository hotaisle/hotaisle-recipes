import type { CacheLayout, FitModel } from '@/lib/fit-models.ts';
import type { FitSettings, MemoryEstimate } from '@/lib/model-fit.ts';
import {
	DEFAULT_CONTEXT,
	DEFAULT_SEQUENCES,
	ENGINES,
	estimateMemory,
	formatGB,
	GB,
	memoryFor,
} from '@/lib/model-fit.ts';
import { PENANCE_MODEL } from '@/lib/penance.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { AJAX_ROUTER, RIVER_MODEL } from '@/lib/serving-recipes.ts';
import { ggufVariant } from '@/lib/step-gguf.ts';

export type RecipeLayout = CacheLayout &
	Pick<FitModel, 'heads' | 'kvHeads' | 'headDim' | 'layers' | 'maxContext'>;

export function mixedCacheNote({ window, linear }: CacheLayout) {
	if (window) {
		const tokens = window.tokens.toLocaleString('en-US');
		return `Full attention keeps BF16 keys and values for the entire context. Sliding attention keeps up to ${tokens} tokens per request. We count shared caches once. The engine may reserve more space.`;
	}
	if (linear?.convolutionOnly) {
		return 'We count BF16 keys and values for full attention, plus a fixed amount of BF16 convolution history per request.';
	}
	return 'We count BF16 keys and values for full attention, plus FP32 recurrent state and BF16 convolution history per request.';
}

export interface RecipeSnapshot {
	layout?: RecipeLayout;
	revision: string;
	weightBytes: number;
}

export function recipeMemory(
	{ memory, engine, commands, gpus, distributed }: ServingRecipe,
	context = DEFAULT_CONTEXT,
	sequences = DEFAULT_SEQUENCES
): MemoryEstimate | undefined {
	if (!memory?.layout) {
		return undefined;
	}
	const settings: Pick<FitSettings, 'context' | 'sequences' | 'engine'> = {
		context: Math.min(context, memory.layout.maxContext),
		sequences,
		engine: engine === 'SGLang' ? 'sglang' : 'vllm',
	};
	const weights = memory.weightBytes / GB;
	if (commands.length > 1 && gpus) {
		const { tensor = gpus, attentionGroups = 1 } = distributed ?? {};
		// SGLang splits attention, not weights, across the groups within each TP stage.
		if (attentionGroups > 1) {
			settings.sequences = Math.ceil(sequences / attentionGroups) * attentionGroups;
		}
		return memoryFor(memory.layout, weights, settings, gpus, tensor / attentionGroups);
	}
	return estimateMemory(memory.layout, weights, settings);
}

export function memorySummary({ memory, commands }: ServingRecipe, fit?: MemoryEstimate) {
	if (fit) {
		if (fit.remaining < 0) {
			return `Estimated demand exceeds ${fit.gpus} × MI300X`;
		}
		return commands.length > 1
			? `Estimated total across ${fit.gpus} × MI300X`
			: `Estimated fit: ${fit.gpus} × MI300X`;
	}
	return memory
		? `Published weights: ${formatGB(memory.weightBytes / GB)}`
		: 'Weight size unavailable';
}

export function checkpointUrl(checkpoint: string) {
	return `https://huggingface.co/${ggufVariant(checkpoint)?.repository ?? checkpoint}`;
}

export function weightFiles(recipe?: ServingRecipe) {
	if (!recipe?.memory) {
		return;
	}
	const gguf = ggufVariant(recipe.checkpoint);
	return gguf && 'file' in gguf
		? gguf.source
		: `${checkpointUrl(recipe.checkpoint)}/tree/${recipe.memory.revision}`;
}

export function memoryExplanation({ checkpoint, memory, commands, distributed }: ServingRecipe) {
	if (!memory) {
		return 'We couldn’t verify a complete set of weight files for this checkpoint, so we can’t estimate its GPU memory needs.';
	}
	if (checkpoint === AJAX_ROUTER) {
		return 'The download includes the Jeff v1.3 base weights, both adapters and their classification heads. The linked repository contains the adapters and heads.';
	}
	if (checkpoint === RIVER_MODEL) {
		return 'The checkpoint exceeds the 1.54 TB of GPU memory on eight MI300Xs. Allow 5.4 TB of free NVMe space. Dense layers stay on the GPUs. Each token loads only the selected experts (about 50 GB) and Engram rows from memory-mapped files.';
	}
	if (checkpoint === PENANCE_MODEL) {
		return 'This includes the Blackfrost base and Penance adapter weights. It is not a VRAM estimate. Engram uses host RAM, and active requests need additional memory.';
	}
	if (distributed?.weightsOnly === 'data') {
		return 'This is the file size. We can’t tell from it which weights vLLM splits across data-parallel ranks and which it copies to every rank.';
	}
	if (distributed?.weightsOnly === 'context') {
		return 'This is the file size. We don’t estimate GPU memory for context-parallel launches.';
	}
	if (!memory.layout) {
		return 'This is the file size, not GPU memory use. The model may need other components, and we can’t yet estimate memory for active requests.';
	}
	if (commands.length > 1) {
		return 'This total can’t tell you whether each GPU has enough memory. Pipeline stages can hold different numbers of layers. We assume text requests and all weights on GPU.';
	}
	return 'This estimate assumes text requests and all weights on GPU. The recipe may use different settings or more GPUs for throughput.';
}

export function recipeAssumptions({ engine, memory, commands, distributed }: ServingRecipe) {
	const layout = memory?.layout;
	let cache =
		'We count BF16 keys and values for the full context. Sliding windows can reduce usage.';
	if (layout?.linear || layout?.window) {
		cache = mixedCacheNote(layout);
	} else if (layout?.hybrid) {
		cache =
			'We count FP8 keys, values and index entries per token, plus recurrent state per request.';
	} else if (layout?.mlaBytesPerTokenPerGpu) {
		cache =
			'Each GPU holds a copy of the compressed BF16 cache, including index storage where applicable.';
	}
	const { note } = engine === 'SGLang' ? ENGINES.sglang : ENGINES.vllm;
	let sizing =
		commands.length > 1
			? 'We use the GPU count in the distributed recipe, including a reserve on every GPU.'
			: 'We show the smallest compatible tensor-parallel layout on one machine, or the largest if none fits.';
	if (distributed) {
		sizing += ` The tensor parallel size is ${distributed.tensor}.`;
		if (engine === 'SGLang') {
			sizing +=
				' With DP attention, we divide that width by the number of attention groups and round the requests per group up to a whole number.';
		}
	}
	return `We use the published weight size in decimal GB and assume each request fills its context. ${cache} ${note} ${sizing} Unpacking weights, images and speculative decoding can require more memory.`;
}
