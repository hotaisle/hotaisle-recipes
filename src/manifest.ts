import { createHash } from 'node:crypto';
import type { Configuration } from '@/catalog.ts';
import { pinnedCloudInitPath, recipeCloudInitPath, supportsCloudInit } from '@/lib/fit-cloud-init.ts';
import { presetModel } from '@/lib/fit-models.ts';
import { PENANCE_LAUNCHER, PENANCE_MODEL, PENANCE_SHA256 } from '@/lib/penance.ts';
import { RIVER_MODEL } from '@/lib/serving-recipes.ts';
import { origin } from '@/site.ts';
import { revisionUrl } from '@/scripts/fit-revision.ts';
import { handleFitCloudInit } from '@/worker/fit-cloud-init.ts';
import { riverRunner } from '@/worker/river.ts';
import { experimentalRecipes, historicalRecipes } from '../scripts/recipe_history_site.ts';

export function sha256(body: string) {
  return createHash('sha256').update(body).digest('hex');
}

export interface Artifact { label: string; path: string; sha256: string }
export async function manifest(config: Configuration) {
  const { id, choice, recipe, history, blockedReason } = config;
  const artifacts: Artifact[] = [];
  if (recipe?.checkpoint === RIVER_MODEL) artifacts.push(riverRunner);
  if (recipe?.checkpoint === PENANCE_MODEL) {
    artifacts.push({ label: 'Penance launcher · mirror', path: `/assets/recipes/${PENANCE_LAUNCHER}`, sha256: PENANCE_SHA256 });
  }
  const bootFiles: string[] = [];
  const launched = experimentalRecipes.get(id);
  const earlier = historicalRecipes.get(id);
  const script = launched ?? earlier;
  if (script) {
    const digest = sha256(script.script);
    if (!script.recipe.launcher || !script.recipe.commands[0].includes(digest)) throw new Error(`Launcher checksum mismatch: ${id}`);
    artifacts.push({ label: earlier ? 'Earlier launcher' : 'Launcher', path: script.recipe.launcher, sha256: digest });
  }
  if (history) artifacts.push({ label: 'History', path: `/recipe-history/${id}.json`, sha256: sha256(JSON.stringify(history)) });
  if (recipe?.example && !recipe.manualOnly && supportsCloudInit(config.gpus)) {
    const variants = recipe.port === null ? [false] : [false, true];
    for (const node of recipe.commands.keys()) {
      const base = recipeCloudInitPath(recipe.example, node);
      const name = recipe.commands.length === 1 ? 'Cloud-init' : `Cloud-init · node ${node + 1}`;
      for (const omp of variants) {
        const source = omp ? `${base}&omp=1` : base;
        const url = new URL(source, origin);
        const yaml = handleFitCloudInit(new Request(url), url.searchParams);
        if (yaml.status !== 200) throw new Error(`Invalid cloud-init example: ${id} ${source}`);
        const body = await yaml.text();
        const digest = sha256(body);
        if (digest !== yaml.headers.get('X-Content-SHA256')) throw new Error(`Cloud-init checksum mismatch: ${id} ${source}`);
        bootFiles.push(body);
        const label = omp ? `${name} with omp` : name;
        artifacts.push({ label, path: pinnedCloudInitPath(source, digest), sha256: digest });
      }
    }
  }
  const commands = recipe ? [...recipe.commands, ...(recipe.routerCommand ? [recipe.routerCommand] : []), recipe.checkCommand] : [];
  const content = [...commands, launched?.script, ...bootFiles].join('\n');
  const images = [...new Set(content.match(/[\w./:-]+@sha256:[a-f0-9]{64}/gu) ?? [])];
  // A past run alone is not a pin. The downloaded launcher or boot file must use that revision.
  const measured = config.current?.revision;
  const embedded = measured && (content.includes(`revision='${measured}'`) || content.includes(`--revision ${measured} `));
  const revision = recipe?.modelScopeRevision ?? recipe?.memory?.revision ?? (embedded ? measured : presetModel(choice.checkpoint)?.revision);
  const url = origin + config.path;
  const body = JSON.stringify({
    schema: 1, checkpoint: choice.checkpoint, selection: id, url, status: config.status,
    source: recipe?.source ?? (choice.live ? choice.value : undefined), revision,
    blockedReason, recipe, images, commandSha256: commands.map(sha256), artifacts,
  }, null, 2) + '\n';
  const path = `/manifest/${id}.json`;
  const revisionHref = revision && revisionUrl({
    checkpoint: choice.checkpoint, revision, modelScope: recipe?.modelScopeRevision ? true : undefined,
  });
  return { body, path, url, sha256: sha256(body), artifacts, images, revision, revisionHref };
}
