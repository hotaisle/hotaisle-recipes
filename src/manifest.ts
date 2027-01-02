import { createHash } from 'node:crypto';
import type { Configuration } from '@/catalog.ts';
import study from '@/data/recipes/qwen38-study.json';
import type { Execution } from '@/lib/executions.ts';
import { weightFormat } from '@/lib/executions.ts';
import {
	pinnedCloudInitPath,
	recipeCloudInitPath,
	supportsCloudInit,
} from '@/lib/fit-cloud-init.ts';
import type { HistoryEvent } from '@/lib/fit-history.ts';
import { presetModel } from '@/lib/fit-models.ts';
import { PENANCE_LAUNCHER, PENANCE_MODEL, PENANCE_SHA256 } from '@/lib/penance.ts';
import { runSnapshot } from '@/lib/run-settings.ts';
import { RIVER_MODEL } from '@/lib/serving-recipes.ts';
import { revisionUrl } from '@/scripts/fit-revision.ts';
import { origin } from '@/site.ts';
import { handleFitCloudInit } from '@/worker/fit-cloud-init.ts';
import { riverRunner } from '@/worker/river.ts';
import {
	experimentalRecipes,
	historicalRecipes,
	originalPublications,
} from '../scripts/recipe_history_site.ts';

export function sha256(body: string) {
	return createHash('sha256').update(body).digest('hex');
}

export function runId(id: string, event: HistoryEvent) {
	const original = originalPublications.get(id);
	const identity =
		original && original.configuration === event.configuration ? original.event : event;
	const { kind, engine, build, revision, gpu, at, configuration, workloadId } = identity;
	return `run-${kind}-${sha256(JSON.stringify([at, engine, build, revision, configuration, workloadId, gpu])).slice(0, 16)}`;
}

export function executionPath({ path, id, event }: Execution) {
	return `${path}?tab=history#${runId(id, event)}`;
}

function measuredRecipe({ best, history, current, tested }: Configuration) {
	if (!(best && history)) {
		return;
	}
	const { event, mode, count, rate, at } = best;
	const { options, note } = runSnapshot(history, event);
	return {
		checkpoint: event.checkpoint,
		revision: event.revision,
		engine: event.engine,
		build: event.build,
		gpu: event.gpu,
		bareMetal: event.bareMetal,
		precision: weightFormat(event),
		context: event.context,
		configuration: event.configuration,
		label: event.configurationLabel,
		studyRun: event.studyRun?.id,
		measuredAt: at,
		workload: event.sample?.task ?? event.workload,
		mode,
		concurrency: count,
		outputTokensPerSecond: rate,
		estimatedMfuPercent: event.mfu?.[count],
		settings: Object.fromEntries(options),
		note,
		matchesPublishedLaunch: tested && event === current,
		url: origin + executionPath(best),
	};
}

export interface Artifact {
	label: string;
	path: string;
	sha256: string;
}

function staticArtifacts({ id, recipe, history, choice }: Configuration) {
	const artifacts: Artifact[] = [];
	if (choice.checkpoint === study.model) {
		artifacts.push({
			label: 'Two-server study',
			path: '/recipe-history/qwen38-mi300x.json',
			sha256: sha256(JSON.stringify(study)),
		});
	}
	if (recipe?.checkpoint === RIVER_MODEL) {
		artifacts.push(riverRunner);
	}
	if (recipe?.checkpoint === PENANCE_MODEL) {
		artifacts.push({
			label: 'Penance launcher · mirror',
			path: `/assets/recipes/${PENANCE_LAUNCHER}`,
			sha256: PENANCE_SHA256,
		});
	}
	const launched = experimentalRecipes.get(id);
	const earlier = historicalRecipes.get(id);
	const script = launched ?? earlier;
	if (script) {
		const digest = sha256(script.script);
		if (!(script.recipe.launcher && script.recipe.commands[0].includes(digest))) {
			throw new Error(`Launcher checksum mismatch: ${id}`);
		}
		artifacts.push({
			label: earlier ? 'Earlier launcher' : 'Launcher',
			path: script.recipe.launcher,
			sha256: digest,
		});
	}
	if (history) {
		artifacts.push({
			label: 'History',
			path: `/recipe-history/${id}.json`,
			sha256: sha256(JSON.stringify(history)),
		});
		for (const { rawSamples, engine, configuration } of history.events) {
			if (rawSamples) {
				const { path, sha256: digest } = rawSamples;
				artifacts.push({
					label: `${engine} samples · Config ${configuration}`,
					path,
					sha256: digest,
				});
			}
		}
	}
	return { artifacts, launchScript: launched?.script };
}

function* cloudInitSources({ recipe, gpus }: Configuration) {
	if (!(recipe?.example && !recipe.manualOnly && supportsCloudInit(gpus))) {
		return;
	}
	for (const node of recipe.commands.keys()) {
		const source = recipeCloudInitPath(recipe.example, node);
		const label = recipe.commands.length === 1 ? 'Cloud-init' : `Cloud-init · node ${node + 1}`;
		yield { source, label };
		if (recipe.port !== null) {
			yield { source: `${source}&omp=1`, label: `${label} with omp` };
		}
	}
}

export async function manifest(config: Configuration) {
	const { id, choice, recipe, blockedReason } = config;
	const { artifacts, launchScript } = staticArtifacts(config);
	const bootFiles = await Array.fromAsync(cloudInitSources(config), async ({ source, label }) => {
		const url = new URL(source, origin);
		const yaml = handleFitCloudInit(new Request(url), url.searchParams);
		if (yaml.status !== 200) {
			throw new Error(`Invalid cloud-init example: ${id} ${source}`);
		}
		const body = await yaml.text();
		const digest = sha256(body);
		if (digest !== yaml.headers.get('X-Content-SHA256')) {
			throw new Error(`Cloud-init checksum mismatch: ${id} ${source}`);
		}
		artifacts.push({ label, path: pinnedCloudInitPath(source, digest), sha256: digest });
		return body;
	});
	const commands = recipe
		? [
				...recipe.commands,
				...(recipe.routerCommand ? [recipe.routerCommand] : []),
				recipe.checkCommand,
			]
		: [];
	const content = [...commands, launchScript, ...bootFiles].join('\n');
	const images = [...new Set(content.match(/[\w./:-]+@sha256:[a-f0-9]{64}/gu) ?? [])];
	// A past run alone is not a pin. The downloaded launcher or boot file must use that revision.
	const measured = config.current?.revision;
	const embedded =
		measured &&
		(content.includes(`revision='${measured}'`) || content.includes(`--revision ${measured} `));
	const revision =
		recipe?.modelScopeRevision ??
		recipe?.memory?.revision ??
		(embedded ? measured : presetModel(choice.checkpoint)?.revision);
	const url = origin + config.path;
	const bestExecution = measuredRecipe(config);
	const body = `${JSON.stringify(
		{
			schema: 1,
			checkpoint: choice.checkpoint,
			selection: id,
			url,
			status: config.status,
			bestExecution,
			source: recipe?.source ?? (choice.live ? choice.value : undefined),
			revision,
			blockedReason,
			recipe,
			images,
			commandSha256: commands.map(sha256),
			artifacts,
		},
		null,
		2
	)}\n`;
	const path = `/manifest/${id}.json`;
	const revisionHref =
		revision &&
		revisionUrl({
			checkpoint: choice.checkpoint,
			revision,
			modelScope: recipe?.modelScopeRevision ? true : undefined,
		});
	return {
		body,
		path,
		url,
		sha256: sha256(body),
		artifacts,
		images,
		revision,
		revisionHref,
		bestExecution,
	};
}
