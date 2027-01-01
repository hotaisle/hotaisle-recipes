import { defaultConfig, models, type Configuration } from '@/catalog.ts';
import { lifecycle, manualLaunch } from '@/lifecycle/index.ts';
import { manifest } from '@/manifest.ts';
import { origin } from '@/site.ts';
import { eight, info, training, trainingPage } from '@/training.ts';

const directory = origin + trainingPage.path;
export const trainingIndex = {
  directory: { url: directory, markdown: `${directory}.md` },
  url: origin + eight.path, markdown: `${origin}/recipes/tinygrad.md`,
  manifest: origin + info.path, sha256: info.sha256, configurations: training,
};

interface InferenceEntry {
  selection: string;
  gpusPerNode: number | null;
  nodes?: number;
  engine: Configuration['engine'];
  description: string;
  status: string;
  access: 'Inspect only' | 'Manual launch only' | 'Approval required';
  url: string;
  markdown: string;
  manifest: string;
  sha256: string;
}

interface RecipeIndex {
  schema: 1;
  hardware: string;
  models: { checkpoint: string; url: string; configurations: InferenceEntry[] }[];
  training: typeof trainingIndex;
}

export async function selection(config: Configuration) {
  const { choice, id, gpus, engine, label, status, blockedReason } = config;
  const files = await manifest(config);
  const { url, path, sha256 } = files;
  const manifestUrl = origin + path;
  const steps = lifecycle({ checkpoint: choice.checkpoint, selection: id, url, manifestUrl, sha256, recipe: config.recipe, blockedReason });
  // A recipe can describe only part of a deployment. The lifecycle decides whether it can run.
  const recipe = steps.length > 1 ? config.recipe : undefined;
  const access = !recipe ? 'Inspect only' : manualLaunch(recipe) ? 'Manual launch only' : 'Approval required';
  const entry: InferenceEntry = {
    selection: id, gpusPerNode: gpus, nodes: config.recipe?.commands.length, engine, description: label, status,
    access, url, markdown: `${origin}/recipes/${id}.md`, manifest: manifestUrl, sha256,
  };
  return { entry, files, recipe, workflow: steps[0] };
}

async function buildIndex(): Promise<RecipeIndex> {
  const entries = [];
  for (const model of models) {
    const configurations = [];
    for (const config of model.configs) configurations.push((await selection(config)).entry);
    entries.push({ checkpoint: model.checkpoint, url: origin + defaultConfig(model).path, configurations });
  }
  return { schema: 1, hardware: 'AMD Instinct MI300X', models: entries, training: trainingIndex };
}

// Share the compact records between the two static indexes, not the manifest bodies or prompts.
let index: Promise<RecipeIndex> | undefined;
export function recipeIndex() {
  index ??= buildIndex();
  return index;
}

export function hardware({ gpusPerNode, nodes }: InferenceEntry) {
  if (!gpusPerNode || !nodes) return 'GPU count unknown';
  const machine = gpusPerNode === 8 ? 'bare-metal server' : 'VM';
  return `${nodes} ${machine}${nodes > 1 ? 's' : ''}, ${gpusPerNode} MI300X per host`;
}

export function trainingHardware({ gpus, billedGPUs, bareMetal }: (typeof training)[number]) {
  return `${bareMetal ? 'Bare metal' : 'VM'}: ${gpus} active, ${billedGPUs} billed`;
}

export function inline(value: string) {
  return value.replace(/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/gu, ' ').replace(/[\\`*[\]<>~&]/gu, '\\$&');
}

export function link(label: string, url: string) {
  if (!url.startsWith(`${origin}/`) || /[\s()<>\\]/u.test(url)) throw new Error(`Invalid recipe URL: ${url}`);
  return `[${inline(label)}](${url})`;
}
