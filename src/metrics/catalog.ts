import routesJson from '@/generated/routes.json';
import selectionsJson from '@/generated/selections.json';
import { experiments, fitSelectionId, MODEL_PAGES } from '@/lib/fit-catalog.ts';
import { MODEL_CHOICES } from '@/lib/fit-directory.ts';
import { FIT_MODELS } from '@/lib/fit-models.ts';
import { RECIPES, recipePath } from '@/lib/inference-recipes.ts';
import { ENGINES } from '@/lib/model-fit.ts';
import type { Metric } from './protocol.ts';
import { changesRecipe, measuredGpu, pageType, publicId, trainingRoute } from './protocol.ts';

interface Route {
	model: string;
	selection?: string;
}
const routes: Record<string, Route> = routesJson;
const selections: Record<string, string> = selectionsJson;

export function knownPage(path: string) {
	return Boolean(pageType(path) && (!path.startsWith('/models/') || Object.hasOwn(routes, path)));
}

export function knownSelection({ page, type, model, selection, gpu, target }: Metric) {
	const route = routes[page];
	if (route) {
		// Model pages supply their own dimensions. Guides have no rental configuration.
		return (
			(!model || model === route.model) &&
			(!selection || selection === route.selection) &&
			(!gpu || !!route.selection)
		);
	}
	if (model !== undefined) {
		const destination = target && routes[target];
		if (
			page !== '/' ||
			type !== 'click' ||
			gpu ||
			!publicId.test(model) ||
			!Object.hasOwn(routes, `/models/${model}`) ||
			(destination && destination.model !== model)
		) {
			return false;
		}
	}
	if (selection === undefined) {
		return true;
	}
	return (
		publicId.test(selection) &&
		Object.hasOwn(selections, selection) &&
		(!model || routes[selections[selection]].model === model)
	);
}

export function dimensions(event: Metric) {
	const destination =
		event.target && changesRecipe(pageType(event.target)) ? event.target : event.page;
	if (destination === '/training' || event.target === '/import') {
		return { model: '', engine: '', selection: '', gpu: 0 };
	}
	const training = trainingRoute(destination);
	if (training) {
		return training;
	}
	if (pageType(destination) === 'demo') {
		const [, , slug] = destination.split('/');
		return {
			model: slug,
			engine: slug ? 'vllm' : '',
			selection: slug && `demo-${slug}`,
			gpu: slug ? 1 : 0,
		};
	}
	return modelDimensions(event);
}

function modelDimensions(event: Metric) {
	const target = event.target && routes[event.target];
	const route =
		target || (event.selection && routes[selections[event.selection]]) || routes[event.page];
	const selection = route?.selection;
	const model = target ? target.model : (event.model ?? route?.model);
	const path = selection && selections[selection];
	const parts = path ? path.split('/') : [];
	return {
		model,
		selection,
		engine: event.engine ?? (parts[3] === 'inspect' ? '' : parts[4]),
		gpu: Number(measuredGpu(event, parts[3] === 'inspect' ? undefined : parts[3]) ?? 0),
	};
}

// The public POST body can never supply a model name, engine label, timestamp,
// digest or command. Resolve recipe_count and cloud_init_count server-side.
interface Recipe {
	engine: string;
	label: string;
	model: string;
	recipe: string;
	testedAt: number | null;
}

interface Published {
	presets: Map<string, string>;
	recipes: Map<string, Recipe>;
	templates: Map<string, Recipe>;
}

function modelRecipes() {
	const recipes = new Map<string, Recipe>();
	const engines = new Map<string, string>();
	for (const page of MODEL_PAGES) {
		for (const { selection, recipe } of page.recipes) {
			engines.set(selection, recipe.engine);
		}
	}
	for (const choice of MODEL_CHOICES) {
		if (!URL.canParse(choice.value)) {
			continue;
		}
		const { detail, testedAt } = experiments.get(choice.id) ?? choice;
		recipes.set(choice.id, {
			recipe: choice.id,
			model: choice.checkpoint,
			engine: engines.get(choice.value) ?? 'vLLM',
			label: `${choice.label} · ${detail}`,
			testedAt: testedAt ? Date.parse(testedAt) : null,
		});
	}
	return recipes;
}

function catalog(): Published {
	const recipes = modelRecipes();
	const templates = new Map<string, Recipe>();
	for (const page of MODEL_PAGES) {
		for (const { selection, recipe } of page.recipes) {
			if (!recipe.example) {
				continue;
			}
			const entry = recipes.get(fitSelectionId(selection));
			if (!entry || templates.has(recipe.example)) {
				throw new Error('Ambiguous public cloud-init recipe');
			}
			templates.set(recipe.example, entry);
		}
	}
	for (const demo of RECIPES) {
		const item = {
			recipe: `demo-${demo.slug}`,
			model: demo.model,
			engine: 'vLLM',
			label: `${demo.name} · vLLM · Private demo`,
			testedAt: null,
		};
		recipes.set(item.recipe, item);
		templates.set(`${recipePath(demo)}.yaml`, item);
	}
	const presets = new Map(FIT_MODELS.map(({ id }) => [id.toLowerCase(), id]));
	return { recipes, templates, presets };
}

let published: Published | undefined;
export function recipeFor(selection: string) {
	published ??= catalog();
	return published.recipes.get(selection);
}

export function templateFor(params: URLSearchParams, demoPath?: string): Recipe | undefined {
	published ??= catalog();
	if (demoPath) {
		return published.templates.get(demoPath);
	}
	const recipe = params.get('recipe');
	if (recipe) {
		return published.templates.get(recipe);
	}
	const model = published.presets.get(params.get('model')?.toLowerCase() ?? '');
	const tool = params.get('engine');
	const precision = params.get('precision');
	if (
		!(
			model &&
			(tool === 'vllm' || tool === 'sglang') &&
			(precision === 'bf16' || precision === 'fp8')
		)
	) {
		return;
	}
	const engine = ENGINES[tool].name;
	return {
		model,
		engine,
		testedAt: null,
		recipe: `preset-${tool}-${precision}-${fitSelectionId(model)}`,
		label: `${model} · ${engine} · ${precision.toUpperCase()} · Preset`,
	};
}
