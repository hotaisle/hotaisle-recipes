import { defaultConfig, models } from '../src/catalog.ts';
import { RECIPES, recipePath } from '../src/lib/inference-recipes.ts';

const routes: Record<string, { model: string; selection: string }> = {};
const redirects: Record<string, string> = {};
const selections: Record<string, string> = {};
for (const model of models) {
  const entry = { model: model.slug, selection: defaultConfig(model).id };
  if (routes[model.path]) throw new Error(`Duplicate model path: ${model.path}`);
  routes[model.path] = entry;
  redirects[model.path] = entry.selection;
  for (const config of model.configs) {
    const { id, path, nodePath, enginePath } = config;
    if (selections[id] || !/^[a-z0-9._-]+$/u.test(id)) throw new Error(`Invalid selection: ${id}`);
    selections[id] = path;
    routes[path] = { model: model.slug, selection: id };
    redirects[nodePath] ??= path;
    redirects[enginePath] ??= path;
  }
}
const demos = RECIPES.map(recipePath);
for (const [name, data] of Object.entries({ routes, redirects, selections, demos })) {
  await Bun.write(`src/generated/${name}.json`, JSON.stringify(data));
}
