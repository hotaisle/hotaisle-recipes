import demos from '@/generated/demos.json';
import trainingJson from '@/generated/training.json';

export const endpoint = '/api/metrics';
export const visitId = /^[0-9a-f]{32}$/u;
export const publicId = /^[a-z0-9][a-z0-9._-]{0,127}$/u;
export const gpus = ['1', '2', '4', '8'] as const;

// No text, arbitrary DOM ids, free-form values, query strings or fragments in events.
export const filterOptions: Record<string, string[]> = {
  gpu: [...gpus, 'all'],
  engine: ['vllm', 'sglang', 'pytorch', 'llama.cpp', 'all'],
  sort: ['recent', 'name', 'gpus', 'family', 'all'],
  tested: ['on', 'off'],
};
export const copyOptions: Record<string, string[]> = {
  'copy-command': ['start-0', 'start-1', 'router', 'check', 'check-result', 'manual-all', 'manual-provision', 'manual-run', 'release', 'inspect', 'chat'],
  'copy-prompt': ['text-all', 'text-provision', 'text-run', 'text-verify', 'text-release'],
};
export const controls = [
  'catalog', 'training', 'demo', 'assistant', 'manual', 'import', 'security', 'theme', 'console', 'feedback', 'improve', 'search', 'gpu',
  'engine', 'tested', 'sort', 'family', 'pagination', 'model', 'configuration', 'details', 'history', 'copy-prompt',
  'copy-command', 'copy-hash', 'copy-link', 'copy-cloud', 'source', 'manifest', 'download',
  'inspect', 'compare', 'link', 'button', 'input', 'select', 'textarea', 'copy',
  'precision', 'sequences', 'context', 'node', 'replay', 'omp', 'quick-start', 'cloud-init',
];
export const fitSteps = [
  'search', 'loaded', 'failed', 'preset', 'recipe', 'invalid', 'model_started', 'model_success',
  'model_error', 'model_rate_limited', 'recipe_started', 'recipe_success', 'recipe_error',
  'recipe_rate_limited', 'fit_1', 'fit_2', 'fit_4', 'fit_8', 'no_fit',
];
export const destinations = [
  'external', 'github', 'website', 'local', 'cloud-init', 'console', 'quick-start',
];

const training: Record<string, { model: string; engine: string; selection: string; gpu: number }> = trainingJson;
export function trainingRoute(path: string) {
  return Object.hasOwn(training, path) ? training[path] : undefined;
}

// Only public, site-owned route shapes. The Worker additionally requires a match
// against the built catalog before emitting any dimensions.
const modelRoute = /^\/models\/[a-z0-9][a-z0-9-]{0,127}(?:\/(inspect|[1248]\/(?:vllm|sglang|llama\.cpp|pytorch))\/[a-z0-9][a-z0-9._-]{0,127})?$/u;
export function pageType(path: string) {
  switch (path) {
    case '/': return 'catalog';
    case '/training': return 'training-directory';
    case '/import': return 'import';
    case '/security': return 'security';
    case '/private-inference': return 'demo';
    default: {
      if (trainingRoute(path)) return 'training';
      if (demos.includes(path)) return 'demo';
      const route = modelRoute.exec(path);
      if (!route) return null;
      if (route[1] === 'inspect') return 'inspect';
      return route[1] ? 'configuration' : 'model';
    }
  }
}

// Call only after validating the page against the public routes.
export function hasFitTools(page: string) {
  return page === '/import' || page.startsWith('/models/');
}

// Navigating to a directory or the importer clears the previous recipe's dimensions.
export function changesRecipe(kind: string | null) {
  return kind === 'configuration' || kind === 'training' || kind === 'training-directory' ||
    kind === 'demo' || kind === 'model' || kind === 'inspect' || kind === 'import';
}

export interface Interaction {
  type: 'view' | 'impression' | 'click' | 'expand' | 'collapse' | 'change' | 'copy' | 'fit';
  id: string;
  target?: string;
  modified?: 'middle' | 'modifier';
  model?: string;
  selection?: string;
  gpu?: string;
  estimate?: '1';
  engine?: 'vllm' | 'sglang';
  chosen?: '1';
  option?: string;
}

export interface Metric extends Interaction {
  page: string;
  visit?: string;
  start?: '1';
  counted?: string;
}

// A calculation can differ from the published configuration, including no fit.
export function measuredGpu(event: Interaction, routeGpu?: string) {
  if (event.type !== 'fit' || !event.engine) return event.gpu ?? routeGpu;
  return event.id === 'no_fit' ? undefined : event.id.slice('fit_'.length);
}

export function demoAction({ page, type, id }: Metric) {
  if (pageType(page) !== 'demo') return;
  if (type === 'click' && (id === 'manual' || id === 'assistant')) return id;
  if (type === 'copy' && id === 'copy-prompt') return 'prompt_copy';
}

// Only product milestones accepted by the private hotOS model_fit contract.
// A click is not proof of a copy, Console arrival, assignment, or payment.
export function actionFor(event: Interaction) {
  if (event.type === 'fit') {
    switch (event.id) {
      case 'preset': case 'recipe': case 'fit_1': case 'fit_2': case 'fit_4': case 'fit_8':
      case 'no_fit': return event.id;
      case 'model_started': return 'lookup';
      case 'recipe_started': return 'recipe_lookup';
      case 'invalid': return 'invalid_lookup';
      default: return;
    }
  }
  if (event.type === 'copy') {
    if (event.id === 'copy-command' && (!event.option || event.option.startsWith('start-') || event.option === 'router')) return 'launch_copy';
    if (event.id === 'copy-cloud') return 'cloud_copy';
  }
  if (event.type !== 'click') return;
  switch (event.target) {
    case 'console':
      if (!event.gpu) return 'console';
      return event.estimate ? 'rent_estimate' : 'rent_recipe';
    case 'quick-start': return 'quick_start';
    case 'cloud-init': return event.id === 'download' ? 'cloud_download' : undefined;
    default:
      if (!event.target) return;
      const kind = pageType(event.target);
      if (kind === 'configuration' || kind === 'training' || demos.includes(event.target)) return 'recipe';
  }
}

// hotOS reports unique visible/engaged pages, whereas Analytics Engine counts
// every activation. A click also proves visibility on browsers without IO.
export function pageMarks(event: Interaction) {
  if (event.type === 'impression') return ['rent_view'];
  if (event.type === 'fit' && event.engine) return ['calculated'];
  const action = actionFor(event);
  switch (action) {
    case 'console': case 'quick_start': return ['handoff', action];
    case 'rent_recipe': case 'rent_estimate': return ['handoff', 'console', 'rent_view', 'rent_click', action];
    case 'launch_copy': case 'cloud_copy': case 'cloud_download': return [action];
    default: return [];
  }
}
