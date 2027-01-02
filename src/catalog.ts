import { fitSelectionId, MODEL_PAGES } from '@/lib/fit-catalog.ts';
import type { ModelChoice } from '@/lib/fit-directory.ts';
import type { FitHistory, HistoryEvent } from '@/lib/fit-history.ts';
import { testedNightly } from '@/lib/fit-history.ts';
import { LAUNCH_BLOCKED, recipeBlocked } from '@/lib/fit-launch.ts';
import { isTestedStatus } from '@/lib/fit-search.ts';
import { withRecipeMemory } from '@/lib/recipe-snapshots.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { atomResults } from '../scripts/qwen38_history.ts';
import {
	calculatorChoices,
	calculatorDirectory,
	experimentalRecipes,
	histories,
} from '../scripts/recipe_history_site.ts';

const guides = new Map(MODEL_PAGES.map((page) => [page.checkpoint, page]));
const pinned = new Map<string, ServingRecipe>();
for (const page of MODEL_PAGES) {
	for (const { selection, recipe } of page.recipes) {
		pinned.set(fitSelectionId(selection), recipe);
	}
}
const evidence = new Map(histories.map((history) => [history.selection, history]));
const releases = new Map(calculatorDirectory.entries.map((row) => [row.checkpoint, row.released]));
const curated = [
	'qwen4-35b-a3b',
	'deepseek-r1-0528',
	'glm-5-4-fp8',
	'gpt-oss-120b',
	'hy4-1-flash',
	'deepseek-v4-1-flash',
	'qwen3-30b-a3b',
	'worldflow',
];

export interface Configuration {
	blockedReason?: string;
	choice: ModelChoice;
	current?: HistoryEvent;
	engine: ServingRecipe['engine'] | NonNullable<ModelChoice['resultsOnly']> | null;
	enginePath: string;
	gpus: number | null;
	hardware: { gpu: number | null; nodes: number };
	history?: FitHistory;
	id: string;
	label: string;
	nightly?: ReturnType<typeof testedNightly>;
	nodePath: string;
	path: string;
	recipe?: ServingRecipe;
	status: string;
	tested: boolean;
}

function configurationStatus(
	choice: ModelChoice,
	tested: boolean,
	blocked: boolean,
	hasRecipe: boolean
) {
	if (tested) {
		return 'Tested';
	}
	if (blocked) {
		return 'Blocked';
	}
	if (hasRecipe) {
		return choice.testedAt ? 'Earlier build' : 'Untested';
	}
	if (choice.resultsOnly) {
		return 'Results only';
	}
	if (choice.live) {
		return 'Live import';
	}
	return choice.lookup ? 'Weights only' : 'Estimate';
}

function buildEvidence(recipe?: ServingRecipe, history?: FitHistory) {
	const current = history?.events.find((event) => event.status === 'current');
	const tested = Boolean(
		recipe &&
			current?.measuredAt &&
			(!recipe.launchVersion || current.build === recipe.launchVersion)
	);
	const nightly =
		recipe && current && history && current.build === recipe.launchVersion
			? testedNightly(current, history.events)
			: undefined;
	return { current, tested, nightly };
}

function launchHardware(choice: ModelChoice, recipe?: ServingRecipe) {
	const nodes = recipe?.commands.length ?? 1;
	const gpus = recipe?.gpus ? recipe.gpus / nodes : null;
	if (gpus && ![1, 2, 4, 8].includes(gpus)) {
		throw new Error(`Unsupported node shape: ${choice.id}`);
	}
	// An import may specify hardware without a reviewed launcher or rental route.
	const hardware =
		!recipe && choice.bareMetalNodes
			? { gpu: 8, nodes: choice.bareMetalNodes }
			: { gpu: gpus, nodes };
	return { gpus, hardware };
}

function configuration(base: string, choice: ModelChoice): Configuration {
	const { id } = choice;
	// Only a reviewed launcher can supersede a blocked stock configuration.
	const experiment = experimentalRecipes.get(id)?.recipe;
	const stock = pinned.get(id);
	const blocked = !experiment && (choice.blocked || (stock && recipeBlocked(stock)));
	const blockedReason = blocked ? (choice.blockedReason ?? LAUNCH_BLOCKED) : undefined;
	const recipe = experiment ?? (!blocked && stock ? withRecipeMemory(stock) : undefined);
	const history = evidence.get(id);
	const { current, tested, nightly } = buildEvidence(recipe, history);
	const { gpus, hardware } = launchHardware(choice, recipe);
	const engine = recipe?.engine ?? choice.resultsOnly ?? (choice.live ? 'vLLM' : null);
	const nodePath = gpus ? `${base}/${gpus}` : `${base}/inspect`;
	const enginePath = gpus && engine ? `${nodePath}/${engine.toLowerCase()}` : nodePath;
	const path = `${enginePath}/${id}`;
	const status = nightly
		? 'Nightly tested'
		: configurationStatus(choice, tested, Boolean(blocked), Boolean(recipe));
	const label = choice.live
		? `${choice.detail} · ${new URL(choice.value).searchParams.get('variant') ?? 'Live'}`
		: choice.detail;
	return {
		choice,
		id,
		path,
		nodePath,
		enginePath,
		gpus,
		hardware,
		engine,
		recipe,
		history,
		current,
		nightly,
		tested,
		status,
		blockedReason,
		label,
	};
}

export interface Model {
	checkpoint: string;
	configs: Configuration[];
	name: string;
	path: string;
	pick: number;
	publisher: string;
	released: string;
	slug: string;
}

function model([checkpoint, choices]: [string, ModelChoice[]]): Model {
	const guide = guides.get(checkpoint);
	const slug = guide?.slug ?? checkpoint.toLowerCase().replace(/[^a-z0-9]+/gu, '-');
	const path = `/models/${slug}`;
	const [publisher, name] = checkpoint.split('/');
	const configs = choices.map((choice) => configuration(path, choice));
	configs.sort(
		(a, b) =>
			Number(!a.recipe) - Number(!b.recipe) ||
			Number(b.tested) - Number(a.tested) ||
			(a.gpus ?? 0) - (b.gpus ?? 0)
	);
	const released = releases.get(checkpoint) ?? '';
	const pick = curated.indexOf(slug);
	return {
		slug,
		path,
		name,
		publisher,
		checkpoint,
		configs,
		released,
		pick: pick < 0 ? Number.POSITIVE_INFINITY : pick,
	};
}

export const models = Array.from(
	Map.groupBy([...calculatorChoices, atomResults], (choice) => choice.checkpoint),
	model
);
models.sort(
	(a, b) =>
		a.pick - b.pick ||
		Number(b.configs[0].tested) - Number(a.configs[0].tested) ||
		b.released.localeCompare(a.released) ||
		a.name.localeCompare(b.name, 'en', { numeric: true })
);
export const configurations = models.flatMap((entry) => entry.configs);
export const testedCount = configurations.filter((config) => isTestedStatus(config.status)).length;

// Keep the original guide default when following a saved link without ?model=.
export function defaultConfig(entry: Model) {
	const guide = guides.get(entry.checkpoint);
	if (!guide) {
		return entry.configs[0];
	}
	const id = guide.estimate ? guide.slug : fitSelectionId(guide.recipes[0].selection);
	return entry.configs.find((config) => config.id === id) ?? entry.configs[0];
}
