import type { ModelChoice } from '@/lib/fit-directory.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { lifecycle } from '@/lifecycle/index.ts';
import { SAFETY } from '@/lifecycle/safety.ts';
import { origin } from '@/site.ts';

export interface WorkbenchChoice extends ModelChoice {
	review?: { url: string; sha256: string; recipeSha256: string; revisionHref?: string };
}

export const INSPECT_ONLY = {
	title: 'Inspect only',
	prompt: `Inspect public metadata only. This Workbench configuration has no verified match to a complete, reviewed recipe. Explain what needs review. Do not access my account, spend money, rent hardware, generate launch commands or run code.\n\n${SAFETY}`,
};

// Bind the entire recipe, not just its source URL: playground edits and reviewed
// launchers can share a URL with a different command or checkpoint.
export function reviewContent({ id, value, checkpoint }: ModelChoice, recipe: ServingRecipe) {
	return JSON.stringify([id, value, checkpoint, recipe]);
}

export function recipePrompt(choice: WorkbenchChoice, recipe: ServingRecipe, digest: string) {
	const { checkpoint, id, review } = choice;
	if (!review || choice.live || choice.blocked || review.recipeSha256 !== digest) {
		return INSPECT_ONLY;
	}
	const steps = lifecycle({
		checkpoint,
		selection: id,
		url: review.url,
		manifestUrl: `${origin}/manifest/${id}.json`,
		sha256: review.sha256,
		recipe,
	});
	return steps.find(({ id }) => id === 'provision') ?? INSPECT_ONLY;
}
