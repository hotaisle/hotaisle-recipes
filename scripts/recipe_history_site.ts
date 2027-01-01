import { readFileSync } from 'node:fs';
import type { ModelChoice } from '@/lib/fit-directory.ts';
import { groupDirectory, MODEL_CHOICES, MODEL_DIRECTORY } from '@/lib/fit-directory.ts';
import type { FitHistory } from '@/lib/fit-history.ts';
import { recipeTools } from '@/lib/fit-tools.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { ajaxRecipes } from '@/worker/ajax.ts';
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
export const experimentalRecipes = new Map(
	publication.experimentalRecipes.map(([id, launch]) => [id, withRecipeSecurity(id, launch)])
);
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
export const historicalRecipes = new Map(publication.historicalRecipes);
const bySelection = new Map(histories.map(({ selection, events }) => [selection, events]));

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
	if (earlier) {
		const { recipe } = earlier;
		const test = events?.find(
			(event) => event.kind === 'historical' && event.at === recipe.testedAt
		);
		if (!(test?.throughput && recipe.launcher) || current?.measuredAt) {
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
