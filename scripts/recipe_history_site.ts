import { readFileSync } from 'node:fs';
import tests from '@/data/recipes/test-runs.json';
import { MODEL_PAGES } from '@/lib/fit-catalog.ts';
import type { ModelChoice } from '@/lib/fit-directory.ts';
import { groupDirectory, MODEL_CHOICES, MODEL_DIRECTORY } from '@/lib/fit-directory.ts';
import type { FitHistory, HistoryEvent } from '@/lib/fit-history.ts';
import { recipeTools } from '@/lib/fit-tools.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { ajaxRecipes } from '@/worker/ajax.ts';
import { ajaxLauncher } from './ajax/launcher.ts';
import { atomResults, qwenExperiments } from './qwen38_history.ts';
import { matchesSweep, mergeMeasurements } from './recipe_measurements.ts';
import { estimateMfu, missingMfuReason } from './recipe_mfu.ts';
import { withRecipeSecurity } from './recipe_security.ts';

interface PublishedLaunch {
	recipe: ServingRecipe;
	script: string;
}

interface Publication {
	coverage: Record<
		| 'standard'
		| 'experimental'
		| 'historical'
		| 'single'
		| 'access'
		| 'missing'
		| 'multiNode'
		| 'unsupported'
		| 'failed'
		| 'untested',
		number
	>;
	experimentalRecipes: [string, PublishedLaunch][];
	historicalRecipes: [string, PublishedLaunch][];
	histories: FitHistory[];
}

// Build-time data only. The workbench fetches one selection's history on demand.
const publication: Publication = JSON.parse(
	readFileSync('src/data/recipes/public-history.json', 'utf8')
);
// Keep local measurements separate from the imported sweep so a fresh export preserves them.
const ajaxHistory: FitHistory[] = JSON.parse(
	readFileSync('src/data/recipes/ajax-history.json', 'utf8')
);
export const histories = publication.histories.concat(ajaxHistory);
export const historicalRecipes = new Map(publication.historicalRecipes);
// A catalog entry gains a configuration number and workload on its first test.
// Keep the identity that its existing History links point to.
export const originalPublications = new Map<
	string,
	{ configuration: number; event: HistoryEvent }
>();
const retests: Record<string, HistoryEvent[]> = JSON.parse(
	readFileSync('src/data/recipes/retests.json', 'utf8')
);
const experiments: Record<string, HistoryEvent[]> = JSON.parse(
	readFileSync('src/data/recipes/experiments.json', 'utf8')
);
for (const [id, events] of qwenExperiments()) {
	if (Object.hasOwn(experiments, id)) {
		experiments[id].push(...events);
	} else {
		experiments[id] = events;
	}
}
for (const selection of new Set([...Object.keys(retests), ...Object.keys(experiments)])) {
	const choice =
		selection === atomResults.id
			? atomResults
			: MODEL_CHOICES.find((entry) => entry.id === selection);
	if (!choice || choice.value === choice.checkpoint) {
		throw new Error(`No published recipe for ${selection}`);
	}
	const imported = histories.find((row) => row.selection === selection);
	const blocker = imported?.events[0]?.blocker;
	const measurements = retests[selection];
	const page =
		measurements && MODEL_PAGES.find((entry) => entry.checkpoint === choice.checkpoint);
	const { history, original } = mergeMeasurements({
		choice,
		imported,
		recipe: page?.recipes.find((entry) => entry.selection === choice.value)?.recipe,
		retests: measurements,
		experiments: experiments[selection],
		tests,
	});
	if (original) {
		originalPublications.set(selection, original);
	}
	if (!imported) {
		histories.push(history);
		if (!choice.resultsOnly) {
			publication.coverage[measurements?.length ? 'standard' : 'untested'] += 1;
		}
	} else if (measurements?.length) {
		const previous = historicalRecipes.has(selection) ? 'historical' : blocker;
		if (previous) {
			publication.coverage[previous] -= 1;
			publication.coverage.standard += 1;
		}
	}
}
export const experimentalRecipes = new Map<string, PublishedLaunch>();
for (const [id, launch] of publication.experimentalRecipes) {
	const published = withRecipeSecurity(id, launch);
	if (launch.recipe.testedAt && !published.recipe.testedAt) {
		const measured = histories
			.find((row) => row.selection === id)
			?.events.find((event) => event.status === 'current');
		if (measured?.measuredAt !== launch.recipe.testedAt) {
			throw new Error(`Review the superseded measurement for ${id}`);
		}
		measured.status = 'previous';
	}
	experimentalRecipes.set(id, published);
}
for (const [id, recipe] of ajaxRecipes) {
	const { checkpoint, precision, memory } = recipe;
	const current = ajaxHistory
		.find((row) => row.selection === id)
		?.events.filter((event) => event.status === 'current');
	const measured = current?.[0];
	const { benchmark } = recipe;
	if (
		!(precision && measured && memory) ||
		current?.length !== 1 ||
		measured.kind !== 'catalog' ||
		measured.engine !== recipe.engine ||
		measured.gpu !== `${recipe.gpus} × MI300X` ||
		(benchmark &&
			(measured.workloadId !== benchmark.workload || !matchesSweep(measured, benchmark))) ||
		measured.checkpoint !== checkpoint ||
		measured.revision !== memory.revision ||
		measured.build !== recipe.launchVersion ||
		measured.precision !== precision ||
		measured.measuredAt !== recipe.testedAt
	) {
		throw new Error(`Ajax measurement does not match ${id}`);
	}
	experimentalRecipes.set(id, {
		recipe,
		script: ajaxLauncher(checkpoint, precision, memory.revision),
	});
}
export const coverage = { ...publication.coverage, experimental: experimentalRecipes.size };
// Enrich imported measurements, new retests and independent experiments identically.
for (const history of histories) {
	const { events } = history;
	// Preserve links and downloadable evidence without counting a hardware check as a run.
	for (let index = events.length - 1; index >= 0; index -= 1) {
		const event = events[index];
		if (event.status === 'skipped' && event.blocker === 'multiNode') {
			history.eligibility ??= [];
			history.eligibility.unshift(event);
			events.splice(index, 1);
			continue;
		}
		if (event.throughput?.length || event.sample) {
			const estimate = estimateMfu(event);
			if (estimate) {
				Object.assign(event, estimate);
			} else if (
				event.status === 'current' ||
				event.status === 'passed' ||
				event.status === 'previous'
			) {
				event.mfuUnavailable = missingMfuReason(event);
			}
		}
	}
}
const bySelection = new Map(histories.map(({ selection, events }) => [selection, events]));
for (const choice of MODEL_CHOICES) {
	if (choice.value !== choice.checkpoint && !bySelection.has(choice.id)) {
		coverage.untested += 1;
	}
}

function publishedChoice(choice: ModelChoice): ModelChoice {
	const launch = experimentalRecipes.get(choice.id);
	if (!launch) {
		return choice;
	}
	const { recipe } = launch;
	if (recipe.checkpoint !== choice.checkpoint || recipe.source !== choice.value) {
		throw new Error(`Reviewed launcher no longer matches ${choice.id}`);
	}
	const engine = recipe.variant ? `${recipe.engine} ${recipe.variant}` : recipe.engine;
	const variant = new URL(choice.value).searchParams.get('variant');
	const qualifier =
		variant && variant !== 'default' ? ` · ${variant.replaceAll('_', ' ').toUpperCase()}` : '';
	return {
		checkpoint: choice.checkpoint,
		detail: `${engine}${qualifier} · Experimental`,
		experimental: true,
		id: choice.id,
		label: choice.label,
		manualOnly: recipe.manualOnly,
		tools: recipeTools(recipe),
		testedAt: recipe.testedAt,
		testedVersion: recipe.testedVersion,
		value: choice.value,
	};
}

function withResults(choice: ModelChoice): ModelChoice {
	if (!choice.testedAt) {
		return choice;
	}
	const events = bySelection.get(choice.id);
	const current = events?.find(({ status }) => status === 'current');
	const earlier = historicalRecipes.get(choice.id);
	if (earlier && !current?.measuredAt) {
		const { recipe } = earlier;
		const test = events?.find(
			(event) => event.kind === 'historical' && event.at === recipe.testedAt
		);
		if (!(test?.throughput && recipe.launcher)) {
			throw new Error(`Review the tested build for ${choice.id}`);
		}
		const { at, throughput, energy, mfu, mfuUnavailable, bareMetal } = test;
		return {
			...choice,
			benchmarks: {
				retest: { at, throughput, energy, mfu, mfuUnavailable, bareMetal },
				testedLauncher: { command: recipe.commands[0], path: recipe.launcher },
			},
		};
	}
	if (!current?.measuredAt) {
		return choice;
	}
	const { measuredAt, throughput, energy, mfu, mfuUnavailable, bareMetal, validation } = current;
	const published = Date.parse(choice.testedAt);
	const measured = Date.parse(measuredAt);
	if (!throughput && validation && measured >= published) {
		return { ...choice, validation: { at: measuredAt, ...validation } };
	}
	if (
		throughput &&
		(measured > published || ((energy || mfu || mfuUnavailable) && measured === published))
	) {
		return {
			...choice,
			benchmarks: {
				retest: { at: measuredAt, throughput, energy, mfu, mfuUnavailable, bareMetal },
			},
		};
	}
	return choice;
}

const choices = MODEL_CHOICES.map(publishedChoice);
export const calculatorChoices = choices.map(withResults);
const published = new Map(choices.map((choice) => [choice.id, choice]));
export const calculatorDirectory = groupDirectory(
	MODEL_DIRECTORY.entries.map((entry) => ({
		...entry,
		choices: entry.choices.map((choice) => published.get(choice.id) ?? choice),
	}))
);
