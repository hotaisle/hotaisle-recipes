import { readFileSync } from 'node:fs';
import type { ModelChoice } from '@/lib/fit-directory.ts';
import { groupDirectory, MODEL_CHOICES, MODEL_DIRECTORY } from '@/lib/fit-directory.ts';
import type { FitHistory } from '@/lib/fit-history.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';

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
export const { histories, coverage } = publication;
export const experimentalRecipes = new Map(publication.experimentalRecipes);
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
		manualOnly: true,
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
