const SEPARATORS = /[^a-z0-9]+/gu;
const WORD_BREAK = /\s+/u;
const MODEL_PREFIX = /^(?:NVIDIA-|vllm-)/u;
const GENERATION = /^(?:Qwen|LFM|Hy|Ling-|Llama-|GLM-|Kimi-K|MiniMax-[HM]|DeepSeek-[RV])\d+/u;
const COMPOUND_NAME =
	/^(?:DeepSeek-OCR|Qwen-Image|K2-Horizon|gpt-oss|stable-diffusion|stable-audio)/u;
const NAME_SEPARATOR = /[.-]/u;
const FAMILY_LABELS: Record<string, string> = {
	FastPAN2: 'PAN2',
	gemma: 'Gemma',
	granite: 'Granite',
	HunyuanOCR: 'Hunyuan',
	jina: 'Jina',
	translategemma: 'TranslateGemma',
};

export function modelFamily({ checkpoint }: { checkpoint: string }) {
	// Group by the model, not the publisher of a quantized checkpoint. A generation
	// includes minor releases and specializations like Qwen3.8 and Qwen3Guard.
	const [, model] = checkpoint.split('/');
	const name = model.replace(MODEL_PREFIX, '');
	const family =
		GENERATION.exec(name)?.[0] ??
		COMPOUND_NAME.exec(name)?.[0] ??
		name.split(NAME_SEPARATOR, 1)[0];
	return FAMILY_LABELS[family] ?? family;
}

// The workbench distinguishes generations. The directory groups generations and
// their specializations together, retaining distinct names such as K2-Horizon.
const SERIES =
	/^(?:Cosmos|DeepSeek|GLM|Hy|InternVL|Kimi|LFM|Ling|Llama|Mellum|MiniCPM|MiniMax|Qwen|Wan)(?=[\d-])/u;
const SERIES_LABELS: Record<string, string> = {
	Hy: 'Hunyuan',
	Ministral: 'Mistral',
	'stable-audio': 'Stable Audio',
	'stable-diffusion': 'Stable Diffusion',
	TranslateGemma: 'Gemma',
};

export function catalogFamily(model: { checkpoint: string }) {
	const generation = modelFamily(model);
	const family = SERIES.exec(generation)?.[0] ?? generation;
	return SERIES_LABELS[family] ?? family;
}

// Hub IDs, friendly recipe names and search queries use different punctuation.
export function modelSearchText(value: string) {
	return value.toLowerCase().replace(SEPARATORS, '');
}

export interface CatalogOption {
	engine: string | null;
	gpu: number | null;
	href: string;
	nodes: number;
	status: string;
	text: string;
}

export function catalogHardware(options: CatalogOption[]) {
	const sizes = new Map<string, number>();
	let machine = '';
	for (const { gpu, nodes } of options) {
		if (gpu) {
			sizes.set(nodes > 1 ? `${nodes} × ${gpu}` : `${gpu}×`, gpu * nodes);
			machine = gpu === 8 ? 'Bare metal' : 'VM';
		}
	}
	const counts = [...sizes].sort((a, b) => a[1] - b[1]);
	return {
		label: counts.map(([label]) => label).join(', ') || 'N/A',
		machine: counts.length === 1 ? machine : '',
	};
}

export function isTestedStatus(status: string) {
	return status === 'Tested' || status === 'Nightly tested' || status === 'Tested run';
}

export function catalogFilter(query: string, gpu: string, engine: string, testedOnly: boolean) {
	const terms = query.split(WORD_BREAK).map(modelSearchText).filter(Boolean);
	return (option: CatalogOption) =>
		(!gpu || String(option.gpu) === gpu) &&
		(!engine || option.engine === engine) &&
		(!testedOnly || isTestedStatus(option.status)) &&
		terms.every((term) => option.text.includes(term));
}

// Keep keyboard, screen reader and visual order identical without replacing links or options.
export function orderModels(list: HTMLElement, ...groups: Iterable<Element>[]) {
	let next = list.firstElementChild;
	for (const group of groups) {
		for (const item of group) {
			if (item === next) {
				next = next.nextElementSibling;
			} else if (list.moveBefore) {
				list.moveBefore(item, next);
			} else {
				list.insertBefore(item, next);
			}
		}
	}
}
