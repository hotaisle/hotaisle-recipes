import { createHash } from 'node:crypto';
import { writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { origin } from '@/site.ts';

// Run with Bun against the trusted publishing checkout. Its build-time projection
// enforces the review pins and strips machine identifiers, raw runs and logs.
const [, , source] = process.argv;
if (!source) {
	throw new Error('Usage: bun scripts/export_recipe_history.ts <publisher-checkout>');
}
const output = resolve(import.meta.dirname, '../src/data/recipes/public-history.json');
process.chdir(source);
const publisher = pathToFileURL(resolve('scripts/recipe_history_site.ts'));
const { histories, coverage, experimentalRecipes, historicalRecipes } = await import(
	publisher.href
);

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
await writeFile(
	output,
	`{
"coverage": ${JSON.stringify(coverage)},
"experimentalRecipes": ${rows(launches(experimentalRecipes))},
"historicalRecipes": ${rows(launches(historicalRecipes))},
"histories": ${rows(histories)}
}\n`
);
