import { defaultConfig, models } from '../src/catalog.ts';
import { trellis } from '../src/compatibility.ts';
import { RECIPES, recipePath } from '../src/lib/inference-recipes.ts';
import { rows } from '../src/training.ts';

const routes: Record<string, { model: string; selection?: string }> = {
	[trellis.path]: { model: trellis.slug },
};
const redirects: Record<string, string> = {};
const selections: Record<string, string> = {};
for (const model of models) {
	const entry = { model: model.slug, selection: defaultConfig(model).id };
	if (routes[model.path]) {
		throw new Error(`Duplicate model path: ${model.path}`);
	}
	routes[model.path] = entry;
	redirects[model.path] = entry.selection;
	for (const config of model.configs) {
		const { id, path, nodePath, enginePath } = config;
		if (selections[id] || !/^[a-z0-9._-]+$/u.test(id)) {
			throw new Error(`Invalid selection: ${id}`);
		}
		selections[id] = path;
		routes[path] = { model: model.slug, selection: id };
		redirects[nodePath] ??= path;
		redirects[enginePath] ??= path;
	}
}
const training: Record<string, { model: string; engine: string; selection: string; gpu: number }> =
	{};
for (const { path, gpus, allocated } of rows) {
	const width = gpus === allocated ? gpus : `${gpus}-of-${allocated}`;
	training[path] = {
		model: 'anvil2',
		engine: 'tinygrad',
		selection: `tinygrad-${width}`,
		gpu: allocated,
	};
	redirects[path.slice('/training'.length)] = path;
}
const demos = RECIPES.map(recipePath);
const outputs = Object.entries({ routes, redirects, selections, demos, training });
await Array.fromAsync(outputs, ([name, data]) =>
	Bun.write(`src/generated/${name}.json`, JSON.stringify(data))
);
