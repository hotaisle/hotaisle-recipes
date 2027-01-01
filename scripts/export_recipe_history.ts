import { createHash } from 'node:crypto';
import { writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import type { FitHistory, HistoryEvent } from '@/lib/fit-history.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { origin } from '@/site.ts';
import evidence from './recipe_launch_evidence.json' with { type: 'json' };
import type { ArchivedLaunch } from './recipe_launch_settings.ts';
import { launchSettings } from './recipe_launch_settings.ts';

interface Run {
	evidence?: Record<string, unknown>;
	metrics: { name: string }[];
	revisionId: string;
	status: string;
	supplemental?: boolean;
	system: { bareMetal?: boolean; accelerator?: { model: string; count: number } };
	testedAt: string;
	workloadId: string;
}
interface Revision {
	engine: { id: string };
	launch?: ArchivedLaunch;
	model: { checkpoint: string; revision: string };
	recipeId: string;
}
interface Archive {
	revisions: ReadonlyMap<string, Revision>;
	runs: ReadonlyMap<string, Run>;
}

type Identity = Pick<
	HistoryEvent,
	| 'at'
	| 'measuredAt'
	| 'workloadId'
	| 'checkpoint'
	| 'revision'
	| 'engine'
	| 'build'
	| 'gpu'
	| 'bareMetal'
>;

function measurementKey(recipe: string, event: Identity) {
	return JSON.stringify([
		recipe,
		event.measuredAt ?? event.at,
		event.workloadId,
		event.checkpoint,
		event.revision,
		event.engine,
		event.build,
		event.gpu,
		event.bareMetal,
	]);
}

// For revisions missing argv, the reviewed evidence consists of the Dec 27 Hy4.1
// measurement log and Dec 31 retests checked against the sealed plan, targets,
// runners and launch receipts. Bind each record to the whole run AND revision,
// never just the shared plan hash or a revision reused by a later measurement.
const reviewed: Record<string, Record<string, string>> = evidence;

function measurementIndex(
	archive: Archive,
	fingerprint: (value: unknown) => string,
	publicConfiguration: (revision: Revision) => { build?: string }
) {
	const matches = new Map<string, { run: Run; revision: Revision } | undefined>();
	for (const run of archive.runs.values()) {
		if (
			run.status !== 'passed' ||
			run.supplemental ||
			!run.metrics.some(({ name }) => name === 'outputThroughput')
		) {
			continue;
		}
		const revision = archive.revisions.get(run.revisionId);
		if (!revision) {
			continue;
		}
		const { accelerator, bareMetal } = run.system;
		const key = measurementKey(revision.recipeId, {
			at: run.testedAt,
			workloadId: fingerprint(run.workloadId).slice(0, 16),
			checkpoint: revision.model.checkpoint,
			revision: revision.model.revision,
			engine: revision.engine.id,
			build: publicConfiguration(revision).build,
			gpu: accelerator && `${accelerator.count} × ${accelerator.model}`,
			bareMetal,
		});
		// The public projection intentionally omits private run IDs. Never break ties.
		matches.set(key, matches.has(key) ? undefined : { run, revision });
	}
	return matches;
}

export function addLaunchSettings(
	histories: FitHistory[],
	archive: Archive,
	fingerprint: (value: unknown) => string,
	publicConfiguration: (revision: Revision) => { build?: string }
) {
	const matches = measurementIndex(archive, fingerprint, publicConfiguration);
	for (const { selection, events } of histories) {
		for (const event of events) {
			if (!(event.configuration && event.workloadId) || event.supplemental) {
				continue;
			}
			const match = matches.get(measurementKey(`wif:${selection}`, event));
			if (!match) {
				continue;
			}
			// A promoted event describes the catalog revision, not necessarily the tested launch.
			const { revision, run } = match;
			const settings = revision.launch
				? launchSettings(revision.launch, run.evidence, fingerprint)
				: reviewed[fingerprint([run, revision])];
			if (settings) {
				event.launchSettings = settings;
			}
		}
	}
}

function launches(entries: Map<string, { recipe: ServingRecipe; script: string }>) {
	return Array.from(entries, ([id, { recipe, script }]) => {
		// Keep reviewed scripts byte-identical, including their verified upstream assets.
		// Only the public download origin changes, never the embedded SHA-256.
		const sha = createHash('sha256').update(script).digest('hex');
		const path = `/recipe-launch/${id}.sh`;
		const [command] = recipe.commands;
		if (recipe.launcher !== path || !command.includes(sha) || recipe.commands.length !== 1) {
			throw new Error(`Unexpected reviewed launcher: ${id}`);
		}
		const commands = [command.replace(`https://hotaisle.xyz${path}`, origin + path)];
		const checkCommand = recipe.checkCommand.replaceAll(
			'https://hotaisle.xyz/assets/will-it-fit/',
			`${origin}/assets/recipes/`
		);
		return [id, { recipe: { ...recipe, commands, checkCommand }, script }];
	});
}

// One selection per line keeps updates reviewable without serializing the private
// run on each launch. Neither the site build nor the Worker needs the archive.
function rows(values: unknown[]) {
	return `[\n${values.map((value) => JSON.stringify(value)).join(',\n')}\n]`;
}
// Run with Bun against the trusted publishing checkout. Its build-time projection
// enforces the review pins and strips machine identifiers, raw runs and logs.
if (import.meta.main) {
	const [, , source] = process.argv;
	if (!source) {
		throw new Error('Usage: bun scripts/export_recipe_history.ts <publisher-checkout>');
	}
	const output = resolve(import.meta.dirname, '../src/data/recipes/public-history.json');
	process.chdir(source);
	// Modules come from the publisher checkout selected at runtime, not this project.
	const publisher = pathToFileURL(resolve('scripts/recipe_history_site.ts'));
	const { histories, coverage, experimentalRecipes, historicalRecipes } = await import(
		publisher.href
	);
	const { indexHistory, readBatches, fingerprint } = await import(
		new URL('recipe_history_store.ts', publisher).href
	);
	const { publicConfiguration } = await import(
		new URL('recipe_history_events.ts', publisher).href
	);
	const archive = indexHistory(await readBatches(resolve('src/data/recipes/history')));
	addLaunchSettings(histories, archive, fingerprint, publicConfiguration);
	await writeFile(
		output,
		`{
"coverage": ${JSON.stringify(coverage)},
"experimentalRecipes": ${rows(launches(experimentalRecipes))},
"historicalRecipes": ${rows(launches(historicalRecipes))},
"histories": ${rows(histories)}
}\n`
	);
}
