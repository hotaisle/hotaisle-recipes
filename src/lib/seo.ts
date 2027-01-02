import type { Configuration } from '@/catalog.ts';
import { configurations, models, testedCount } from '@/catalog.ts';
import { trellis } from '@/compatibility.ts';
import { loadLabel } from '@/lib/executions.ts';
import { RECIPES, recipePath } from '@/lib/inference-recipes.ts';
import { openUncensoredModel } from '@/lib/open-uncensored.ts';
import { formatThroughput } from '@/lib/serving-recipes.ts';
import { ggufVariant } from '@/lib/step-gguf.ts';
import { manualLaunch } from '@/lifecycle/index.ts';
import { sha256 } from '@/manifest.ts';
import { origin } from '@/site.ts';
import { rows, trainingPage } from '@/training.ts';

export const siteName = 'Hot Aisle Recipes';

export interface ShareCard {
	accent: string;
	detail: string;
	evidence?: string;
	headline: string;
	publisher?: string;
}

const date = new Intl.DateTimeFormat('en-US', {
	month: 'short',
	day: 'numeric',
	year: 'numeric',
	timeZone: 'UTC',
});

const sentenceBoundary = /(?<=\.)\s/u;

function blockedCard(
	checkpoint: string,
	publisher: string,
	headline: string,
	engine: Configuration['engine'],
	reason: string
) {
	const title = `${checkpoint}: ${engine ?? 'standalone'} launch blocked`;
	const base = openUncensoredModel(checkpoint)?.adapterBase;
	const gguf = ggufVariant(checkpoint);
	let detail = 'Review the launch warning';
	if (base) {
		detail = 'Required base model';
	} else if (gguf) {
		detail = `GGUF ${gguf.precision} weights`;
	}
	return {
		title,
		description: `${title}. ${reason.split(sentenceBoundary, 1)[0]}`,
		card: {
			publisher,
			headline,
			accent: `${engine ?? 'Standalone'} launch blocked`,
			detail,
			evidence: base,
		},
	};
}

function modelPage({
	best,
	choice,
	label,
	engine,
	recipe,
	gpus,
	status,
	tested,
	current,
	nightly,
	blockedReason,
}: Configuration) {
	const { checkpoint } = choice;
	const [publisher, headline] = checkpoint.split('/');
	const setup = label.replaceAll(' · ', ' ');
	if (blockedReason) {
		return blockedCard(checkpoint, publisher, headline, engine, blockedReason);
	}
	if (best) {
		const rate = `${formatThroughput(best.rate)} output tokens/s`;
		const detail = `${best.event.gpu} · ${loadLabel(best)}`;
		return {
			title: `${checkpoint}: ${engine} benchmark and tested settings`,
			description: `We measured ${rate} with ${engine} ${best.event.build} on ${best.event.gpu}. See the settings, workload and execution history.`,
			card: { publisher, headline, accent: `${engine} · ${rate}`, detail },
		};
	}
	if (!recipe) {
		if (choice.resultsOnly) {
			return {
				title: `${checkpoint}: ${engine} benchmark results`,
				description: `See ${engine} throughput, latency, power and failed launches for ${checkpoint} on 16 MI300X GPUs across two servers.`,
				card: {
					publisher,
					headline,
					accent: `${engine} results`,
					detail: '2 servers, 16 MI300X GPUs',
				},
			};
		}
		if (choice.live) {
			return {
				title: `${checkpoint}: ${setup} publisher recipe`,
				description: `Inspect the publisher’s ${setup} configuration for ${checkpoint} before choosing MI300X GPUs. No fixed launch commands.`,
				card: {
					publisher,
					headline,
					accent: setup,
					detail: 'Publisher recipe',
					evidence: 'No fixed launch commands',
				},
			};
		}
		if (choice.lookup) {
			const publication = openUncensoredModel(checkpoint);
			if (!publication?.precision) {
				throw new Error(`Missing weight format for ${checkpoint}`);
			}
			const { precision, license } = publication;
			return {
				title: `${checkpoint}: ${precision} weights`,
				description: `Inspect the published ${precision} weights for ${checkpoint}. License: ${license}. No fixed launch commands.`,
				card: { publisher, headline, accent: `${precision} weights only`, detail: license },
			};
		}
		return {
			title: `${checkpoint}: MI300X memory estimate`,
			description: `Estimate GPU memory for ${checkpoint} on AMD MI300X. This entry has no fixed launch commands.`,
			card: {
				publisher,
				headline,
				accent: 'MI300X memory estimate',
				detail: 'No fixed launch commands',
			},
		};
	}
	const nodes = recipe.commands.length;
	const hardware = nodes > 1 ? `${nodes} nodes with ${gpus}× MI300X each` : `${gpus}× MI300X`;
	const measuredAt = tested && current?.measuredAt;
	let evidence =
		status === 'Earlier build' ? 'Only an earlier build was tested' : 'Untested build';
	if (nightly) {
		evidence = `Tested with ${nightly.label}`;
	} else if (measuredAt) {
		evidence = `Build tested ${date.format(new Date(measuredAt))}`;
	}
	const manual = manualLaunch(recipe);
	return {
		title: `${checkpoint}: ${setup} on ${hardware}`,
		description: `Review ${setup} commands for ${checkpoint} on ${hardware}.${nodes > 1 ? ' Billed per node.' : ''} ${evidence}.${manual ? ' Manual launch only.' : ''}`,
		card: {
			publisher,
			headline,
			accent: setup,
			detail: hardware,
			evidence: manual ? `${evidence}. Manual launch only` : evidence,
		},
	};
}

export const shareCards = new Map<string, ShareCard>([
	[
		'/',
		{
			headline: 'Run AI models on AMD MI300X',
			accent: `${models.length + 1} models`,
			detail: `${configurations.length} configurations, ${testedCount} tested`,
		},
	],
	[
		trellis.path,
		{
			publisher: trellis.publisher,
			headline: trellis.name,
			accent: 'Text and images to 3D meshes',
			detail: trellis.status,
			evidence: 'MI300X compatibility unknown',
		},
	],
	[
		trainingPage.path,
		{
			headline: trainingPage.title,
			accent: 'tinygrad on AMD MI300X',
			detail: 'Train modded-NanoGPT',
			evidence: 'Compare 1, 2, 4 and 8 GPUs',
		},
	],
	[
		'/import',
		{
			headline: 'Import a model',
			accent: 'Hugging Face on AMD MI300X',
			detail: 'Estimate memory and rental costs',
			evidence: 'Adjust context length and concurrent requests',
		},
	],
	[
		'/private-inference',
		{
			headline: 'Private inference',
			accent: 'Qwen and DeepSeek',
			detail: 'One MI300X VM',
			evidence: 'Check container isolation over SSH',
		},
	],
	[
		'/docs',
		{
			headline: 'Hot Aisle Recipes',
			accent: 'How to use a recipe',
			detail: 'Benchmarks, evidence and rental costs',
		},
	],
	[
		'/docs/glossary',
		{
			headline: 'GPU glossary',
			accent: 'From AITER to xGMI',
			detail: 'Inference and training terms explained',
		},
	],
	[
		'/docs/settings',
		{
			headline: 'Inference settings',
			accent: 'Launch options',
			detail: 'What each setting changes',
		},
	],
	[
		'/security',
		{
			headline: 'Security and verification',
			accent: 'SHA-256 checksums',
			detail: 'Manifests, launchers and cloud-init',
		},
	],
]);
for (const demo of RECIPES) {
	shareCards.set(recipePath(demo), {
		headline: demo.name,
		accent: 'Private inference',
		detail: '1× MI300X VM',
		evidence: demo.task,
	});
}
for (const row of rows) {
	const active =
		row.gpus === row.allocated
			? `${row.gpus}× MI300X`
			: `${row.gpus} of ${row.allocated} MI300X GPUs active`;
	shareCards.set(row.path, {
		headline: 'modded-NanoGPT',
		accent: 'Train with tinygrad',
		detail: `${active} on ${row.bareMetal ? 'bare metal' : 'a VM'}`,
		evidence: `Earlier runner: ${row.training.toFixed(2)} s training`,
	});
}

const metadata = new Map<string, { title: string; description: string }>();
for (const config of configurations) {
	const { title, description, card } = modelPage(config);
	metadata.set(config.path, { title, description });
	shareCards.set(config.path, card);
}

export function modelMetadata(config: Configuration) {
	const page = metadata.get(config.path);
	if (!page) {
		throw new Error(`Missing model metadata: ${config.path}`);
	}
	return page;
}

export function imageFile(path: string) {
	return `${path === '/' ? 'index' : path.slice(1)}.jpg`;
}

export function previewImage(canonical: string) {
	const card = shareCards.get(canonical);
	if (!card) {
		throw new Error(`Missing share image: ${canonical}`);
	}
	const { publisher, headline, accent, detail, evidence } = card;
	const subject = publisher ? `${publisher}/${headline}` : headline;
	return {
		url: `${origin}/og/${imageFile(canonical)}?v=${sha256(JSON.stringify(card)).slice(0, 16)}`,
		alt: `${siteName}: ${subject}. ${accent}. ${detail}.${evidence ? ` ${evidence}.` : ''} Pictured: AMD Instinct MI300X.`,
	};
}

export function pageSchema(
	url: string,
	title: string,
	description: string,
	article: boolean,
	image: string
) {
	const home = `${origin}/`;
	const siteId = `${home}#website`;
	const pageId = `${url}#page`;
	const graph: object[] = [
		{ '@type': 'WebSite', '@id': siteId, name: siteName, url: home, inLanguage: 'en' },
		{
			'@type': 'WebPage',
			'@id': pageId,
			url,
			name: title,
			description,
			image,
			inLanguage: 'en',
			isPartOf: { '@id': siteId },
			breadcrumb: url === home ? undefined : { '@id': `${url}#breadcrumbs` },
			mainEntity: article ? { '@id': `${url}#article` } : undefined,
		},
	];
	if (url !== home) {
		const training = origin + trainingPage.path;
		const trail = [{ name: siteName, item: home }];
		if (url.startsWith(`${training}/`)) {
			trail.push({ name: trainingPage.title, item: training });
		}
		if (url.startsWith(`${origin}/docs/`)) {
			trail.push({ name: 'Docs', item: `${origin}/docs` });
		}
		trail.push({ name: title, item: url });
		graph.push({
			'@type': 'BreadcrumbList',
			'@id': `${url}#breadcrumbs`,
			itemListElement: trail.map(({ name, item }, i) => ({
				'@type': 'ListItem',
				position: i + 1,
				name,
				item,
			})),
		});
	}
	if (article) {
		graph.push({
			'@type': 'TechArticle',
			'@id': `${url}#article`,
			url,
			headline: title,
			description,
			mainEntityOfPage: { '@id': pageId },
			image,
			inLanguage: 'en',
			publisher: { '@type': 'Organization', name: 'Hot Aisle', url: 'https://hotaisle.xyz/' },
		});
	}
	// Escape the HTML script boundary without changing the decoded JSON values.
	return JSON.stringify({ '@context': 'https://schema.org', '@graph': graph }).replaceAll(
		'<',
		'\\u003c'
	);
}
