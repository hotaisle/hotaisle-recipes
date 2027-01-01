import presets from '@/data/recipes/models.json';
import { MI300X_VM_CENTS } from '@/lib/pricing.ts';
import { origin } from '@/site.ts';

// Demo order is independent of the calculator's default model.
export const RECIPES = presets.shapes
	.flatMap(({ models }) =>
		models.flatMap((model) =>
			'demo' in model && model.demo
				? [{ model: model.id, revision: model.revision, ...model.demo }]
				: []
		)
	)
	.sort((a, b) => a.order - b.order);
export type DemoRecipe = (typeof RECIPES)[number];

export const MACHINE_SETUP =
	'Every Hot Aisle machine comes with Docker or Podman and a recent version of AMD ROCm preinstalled.';
export const PRIVATE_INFERENCE = {
	href: '/private-inference',
	label: 'Run a model privately',
} as const;

export const recipePath = (recipe: DemoRecipe) => `${PRIVATE_INFERENCE.href}/${recipe.slug}`;

export function demoPath(model?: string) {
	const recipe = model && RECIPES.find((item) => item.model === model);
	return recipe ? recipePath(recipe) : PRIVATE_INFERENCE.href;
}

export function recipePage(recipe?: DemoRecipe) {
	if (!recipe) {
		return {
			title: PRIVATE_INFERENCE.label,
			description:
				'Try private inference with Qwen or DeepSeek on one AMD MI300X VM. Compare costs, run a sample prompt and verify network isolation over SSH.',
			url: PRIVATE_INFERENCE.href,
		};
	}
	return {
		title: `Run ${recipe.name} privately`,
		description: `${recipe.task} with ${recipe.name} on one AMD MI300X VM. Launch with cloud-init or an AI agent and verify network isolation over SSH.`,
		url: recipePath(recipe),
	};
}

export const recipeURL = (recipe: DemoRecipe, sha256?: string) =>
	`${origin}${recipePath(recipe)}.yaml${sha256 ? `?sha256=${sha256}` : ''}`;

export const recipeCost = (minutes: number) =>
	`$${(Math.round((MI300X_VM_CENTS * minutes) / 60) / 100).toFixed(2)}`;
