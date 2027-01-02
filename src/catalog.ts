import type { Execution } from '@/lib/executions.ts';
import { bestExecution, compareEngines } from '@/lib/executions.ts';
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
	best?: Execution;
	blockedReason?: string;
	choice: ModelChoice;
	comparison?: ReturnType<typeof compareEngines>;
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
	reportStatus: string;
	// Launch status is deliberately narrower than evidence for an engine.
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
		return 'Publisher recipe';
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
	const best = blocked ? undefined : bestExecution({ history, engine, path, id });
	const reportStatus =
		best && !tested && !nightly && best.event.status === 'passed' ? 'Tested run' : status;
	const label = choice.live
		? `${choice.detail} · ${new URL(choice.value).searchParams.get('variant') ?? 'Publisher'}`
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
		best,
		reportStatus,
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
	const shapes = Map.groupBy(configs, ({ hardware }) => `${hardware.nodes}:${hardware.gpu}`);
	for (const group of shapes.values()) {
		if (new Set(group.filter((c) => c.best).map((c) => c.engine)).size < 2) {
			continue;
		}
		const comparison = compareEngines(group);
		for (const config of group) {
			config.comparison = comparison;
		}
	}
	const priority = (config: Configuration) =>
		config.comparison?.winner === config.engine && config.best
			? 2
			: Number(isTestedStatus(config.reportStatus));
	configs.sort(
		(a, b) =>
			priority(b) - priority(a) ||
			Number(!a.recipe) - Number(!b.recipe) ||
			(a.hardware.gpu ?? 0) - (b.hardware.gpu ?? 0) ||
			(b.best?.rate ?? 0) - (a.best?.rate ?? 0)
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
		Number(isTestedStatus(b.configs[0].reportStatus)) -
			Number(isTestedStatus(a.configs[0].reportStatus)) ||
		b.released.localeCompare(a.released) ||
		a.name.localeCompare(b.name, 'en', { numeric: true })
);
export const configurations = models.flatMap((entry) => entry.configs);
export const testedCount = configurations.filter((config) =>
	isTestedStatus(config.reportStatus)
).length;

// Keep the original guide default when following a saved link without ?model=.
export function defaultConfig(entry: Model) {
	const guide = guides.get(entry.checkpoint);
	if (!guide) {
		return entry.configs[0];
	}
	const id = guide.estimate ? guide.slug : fitSelectionId(guide.recipes[0].selection);
	return entry.configs.find((config) => config.id === id) ?? entry.configs[0];
}
