import { readFileSync } from 'node:fs';
import { MODEL_PAGES } from '@/lib/fit-catalog.ts';
import type { ModelChoice } from '@/lib/fit-directory.ts';
import { groupDirectory, MODEL_CHOICES, MODEL_DIRECTORY } from '@/lib/fit-directory.ts';
import type { FitHistory, HistoryEvent } from '@/lib/fit-history.ts';
import { historyDate } from '@/lib/fit-history.ts';
import { recipeTools } from '@/lib/fit-tools.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { ajaxRecipes } from '@/worker/ajax.ts';
import { pinnedRevision } from '@/worker/recipe-commands.ts';
import { ajaxLauncher } from './ajax/launcher.ts';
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
export const originalPublications = new Map<string, HistoryEvent>();
const retests: Record<string, HistoryEvent> = JSON.parse(
	readFileSync('src/data/recipes/retests.json', 'utf8')
);
for (const [selection, run] of Object.entries(retests)) {
	const history = histories.find((row) => row.selection === selection);
	const current = history?.events.find((event) => event.status === 'current');
	const choice = MODEL_CHOICES.find((entry) => entry.id === selection);
	if (!history && choice) {
		// A first measurement in a public checkout has no imported sweep record.
		const page = MODEL_PAGES.find((entry) => entry.checkpoint === choice.checkpoint);
		const recipe = page?.recipes.find((entry) => entry.selection === choice.value)?.recipe;
		if (
			!recipe ||
			run.kind !== 'catalog' ||
			run.status !== 'current' ||
			run.checkpoint !== recipe.checkpoint ||
			run.revision !== pinnedRevision(recipe.checkpoint) ||
			run.engine !== recipe.engine ||
			run.gpu !== `${recipe.gpus} × MI300X` ||
			!run.measuredAt ||
			run.measuredAt !== recipe.testedAt ||
			run.build !== recipe.testedVersion ||
			!run.throughput?.length ||
			run.configuration === undefined
		) {
			throw new Error(`Review first measurement for ${selection}`);
		}
		histories.push({
			selection,
			checkpoint: choice.checkpoint,
			events: [run],
			comparisons: [],
		});
		publication.coverage.standard += 1;
		continue;
	}
	// The worker matches the full command, revision and hardware before exposing
	// testedAt. Never apply the measurement to a replacement recipe.
	if (
		!(history && current && choice && run.measuredAt && run.throughput?.length) ||
		run.kind !== 'catalog' ||
		run.status !== 'current' ||
		run.checkpoint !== choice.checkpoint ||
		run.revision !== current.revision ||
		run.engine !== current.engine ||
		run.gpu !== current.gpu ||
		run.at !== current.at ||
		run.build !== choice.testedVersion ||
		run.measuredAt !== choice.testedAt ||
		run.configuration === undefined ||
		history.configurations?.[run.configuration] ||
		history.events.some((event) => event.configuration === run.configuration)
	) {
		throw new Error(`Review retest for ${selection}`);
	}
	if (current.measuredAt) {
		current.status = 'previous';
	} else {
		originalPublications.set(selection, current);
		history.events.splice(history.events.indexOf(current), 1);
	}
	history.events.unshift(run);
	if (historicalRecipes.has(selection)) {
		publication.coverage.historical -= 1;
		publication.coverage.standard += 1;
	}
}
const experiments: Record<string, HistoryEvent[]> = JSON.parse(
	readFileSync('src/data/recipes/experiments.json', 'utf8')
);
for (const [selection, runs] of Object.entries(experiments)) {
	const history = histories.find((row) => row.selection === selection);
	if (!history) {
		throw new Error(`No published history for ${selection}`);
	}
	// Config numbers are part of run permalinks. Never reuse an imported number
	// or let an experiment certify the published launcher.
	for (const run of runs) {
		if (
			run.kind !== 'experiment' ||
			run.status === 'current' ||
			run.checkpoint !== history.checkpoint ||
			run.configuration === undefined ||
			history.configurations?.[run.configuration] ||
			history.events.some((event) => event.configuration === run.configuration)
		) {
			throw new Error(`Review experiment ${selection} at ${run.at}`);
		}
	}
	history.events.push(...runs);
	history.events.sort((a, b) => Date.parse(historyDate(b)) - Date.parse(historyDate(a)));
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
	const measured = ajaxHistory
		.find((row) => row.selection === id)
		?.events.find((event) => event.status === 'current');
	if (
		!(precision && measured && memory) ||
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
		const { at, throughput, energy, bareMetal } = test;
		return {
			...choice,
			benchmarks: {
				retest: { at, throughput, energy, bareMetal },
				testedLauncher: { command: recipe.commands[0], path: recipe.launcher },
			},
		};
	}
	if (!current?.measuredAt) {
		return choice;
	}
	const { measuredAt, throughput, energy, bareMetal, validation } = current;
	const published = Date.parse(choice.testedAt);
	const measured = Date.parse(measuredAt);
	if (!throughput && validation && measured >= published) {
		return { ...choice, validation: { at: measuredAt, ...validation } };
	}
	if (throughput && (measured > published || (energy && measured === published))) {
		return {
			...choice,
			benchmarks: { retest: { at: measuredAt, throughput, energy, bareMetal } },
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
