import type { Configuration } from '@/catalog.ts';
import { defaultConfig, models } from '@/catalog.ts';
import { trellis } from '@/compatibility.ts';
import { lifecycle, manualLaunch } from '@/lifecycle/index.ts';
import { manifest } from '@/manifest.ts';
import { origin } from '@/site.ts';
import { eight, info, training, trainingPage } from '@/training.ts';

const directory = origin + trainingPage.path;
export const trainingIndex = {
	directory: { url: directory, markdown: `${directory}.md` },
	url: origin + eight.path,
	markdown: `${origin}/recipes/tinygrad.md`,
	manifest: origin + info.path,
	sha256: info.sha256,
	configurations: training,
};

interface InferenceEntry {
	access: 'Inspect only' | 'Manual launch only' | 'Approval required';
	description: string;
	engine: Configuration['engine'];
	gpusPerNode: number | null;
	manifest: string;
	markdown: string;
	nodes?: number;
	selection: string;
	sha256: string;
	status: string;
	url: string;
}

const compatibility = [
	{
		name: trellis.name,
		publisher: trellis.publisher,
		status: trellis.status,
		url: origin + trellis.path,
		markdown: `${origin}${trellis.path}.md`,
		source: trellis.source,
		gallery: trellis.gallery,
	},
];

interface RecipeIndex {
	compatibility: typeof compatibility;
	hardware: string;
	models: { checkpoint: string; url: string; configurations: InferenceEntry[] }[];
	schema: 1;
	training: typeof trainingIndex;
}

export async function selection(config: Configuration) {
	const { choice, id, engine, label, reportStatus, blockedReason } = config;
	const files = await manifest(config);
	const { url, path, sha256 } = files;
	const manifestUrl = origin + path;
	const steps = lifecycle({
		checkpoint: choice.checkpoint,
		selection: id,
		url,
		manifestUrl,
		sha256,
		recipe: config.recipe,
		blockedReason,
	});
	// A recipe can describe only part of a deployment. The lifecycle decides whether it can run.
	const recipe = steps.length > 1 ? config.recipe : undefined;
	let access: InferenceEntry['access'] = 'Inspect only';
	if (recipe) {
		access = manualLaunch(recipe) ? 'Manual launch only' : 'Approval required';
	}
	const entry: InferenceEntry = {
		selection: id,
		gpusPerNode: config.hardware.gpu,
		nodes: config.hardware.gpu ? config.hardware.nodes : undefined,
		engine,
		description: label,
		status: reportStatus,
		access,
		url,
		markdown: `${origin}/recipes/${id}.md`,
		manifest: manifestUrl,
		sha256,
	};
	return { entry, files, recipe, workflow: steps[0] };
}

async function buildIndex(): Promise<RecipeIndex> {
	// Build one manifest at a time and keep just its compact index entry.
	const entries = await Array.fromAsync(models, async (model) => ({
		checkpoint: model.checkpoint,
		url: origin + defaultConfig(model).path,
		configurations: await Array.fromAsync(
			model.configs,
			async (config) => (await selection(config)).entry
		),
	}));
	return {
		schema: 1,
		hardware: 'AMD Instinct MI300X',
		models: entries,
		compatibility,
		training: trainingIndex,
	};
}

// Share the compact records between the two static indexes, not the manifest bodies or prompts.
let index: Promise<RecipeIndex> | undefined;
export function recipeIndex() {
	index ??= buildIndex();
	return index;
}

export function hardware({ gpusPerNode, nodes }: InferenceEntry) {
	if (!(gpusPerNode && nodes)) {
		return 'GPU count unknown';
	}
	const machine = gpusPerNode === 8 ? 'bare-metal server' : 'VM';
	return `${nodes} ${machine}${nodes > 1 ? 's' : ''}, ${gpusPerNode} MI300X per host`;
}

export function trainingHardware({ gpus, billedGPUs, bareMetal }: (typeof training)[number]) {
	return `${bareMetal ? 'Bare metal' : 'VM'}: ${gpus} active, ${billedGPUs} billed`;
}

export function inline(value: string) {
	return value.replace(/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/gu, ' ').replace(/[\\`*[\]<>~&]/gu, '\\$&');
}

const invalidLinkCharacter = /[\s()<>\\]/u;

export function link(label: string, url: string) {
	if (!url.startsWith(`${origin}/`) || invalidLinkCharacter.test(url)) {
		throw new Error(`Invalid recipe URL: ${url}`);
	}
	return `[${inline(label)}](${url})`;
}
