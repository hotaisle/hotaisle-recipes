import { trellis } from '@/compatibility.ts';
import demos from '@/generated/demos.json';
import trainingJson from '@/generated/training.json';

export const endpoint = '/api/metrics';
export const visitId = /^[0-9a-f]{32}$/u;
export const publicId = /^[a-z0-9][a-z0-9._-]{0,127}$/u;
export const gpus = ['1', '2', '4', '8'] as const;

// No text, arbitrary DOM ids, free-form values, query strings or fragments in events.
export const filterOptions: Record<string, string[]> = {
	gpu: [...gpus, 'all'],
	engine: ['vllm', 'sglang', 'atom', 'pytorch', 'llama.cpp', 'all'],
	sort: ['recent', 'name', 'gpus', 'family', 'all'],
	tested: ['on', 'off'],
};
export const copyOptions: Record<string, string[]> = {
	'copy-command': [
		'start-0',
		'start-1',
		'router',
		'check',
		'check-result',
		'manual-all',
		'manual-provision',
		'manual-run',
		'measured-recipe',
		'pr45-download',
		'pr45-check',
		'pr45-original',
		'pr45-patch',
		'pr45-run',
		'pr45-retry',
		'release',
		'inspect',
		'chat',
	],
	'copy-prompt': ['text-all', 'text-provision', 'text-run', 'text-verify', 'text-release'],
};
export const controls = [
	'catalog',
	'training',
	'demo',
	'assistant',
	'manual',
	'import',
	'security',
	'docs',
	'theme',
	'build',
	'console',
	'feedback',
	'improve',
	'search',
	'gpu',
	'engine',
	'tested',
	'sort',
	'family',
	'pagination',
	'model',
	'configuration',
	'details',
	'history',
	'copy-prompt',
	'copy-command',
	'copy-hash',
	'copy-link',
	'copy-cloud',
	'source',
	'manifest',
	'download',
	'inspect',
	'compare',
	'link',
	'button',
	'input',
	'select',
	'textarea',
	'copy',
	'precision',
	'sequences',
	'context',
	'node',
	'replay',
	'omp',
	'quick-start',
	'cloud-init',
];
export const fitSteps = [
	'search',
	'loaded',
	'failed',
	'preset',
	'recipe',
	'invalid',
	'model_started',
	'model_success',
	'model_error',
	'model_rate_limited',
	'recipe_started',
	'recipe_success',
	'recipe_error',
	'recipe_rate_limited',
	'fit_1',
	'fit_2',
	'fit_4',
	'fit_8',
	'no_fit',
];
export const destinations = [
	'external',
	'github',
	'website',
	'local',
	'cloud-init',
	'console',
	'quick-start',
];

const training: Record<string, { model: string; engine: string; selection: string; gpu: number }> =
	trainingJson;
export function trainingRoute(path: string) {
	return Object.hasOwn(training, path) ? training[path] : undefined;
}

// Only public, site-owned route shapes. The Worker additionally requires a match
// against the built catalog before emitting any dimensions.
const modelRoute =
	/^\/models\/[a-z0-9][a-z0-9-]{0,127}(?:\/(?<configuration>inspect|[1248]\/(?:vllm|sglang|llama\.cpp|pytorch))\/[a-z0-9][a-z0-9._-]{0,127})?$/u;
export function pageType(path: string) {
	switch (path) {
		case '/':
			return 'catalog';
		case '/training':
			return 'training-directory';
		case '/import':
			return 'import';
		case '/security':
			return 'security';
		case '/docs':
		case '/docs/glossary':
		case '/docs/settings':
			return 'docs';
		case '/private-inference':
			return 'demo';
		default: {
			if (trainingRoute(path)) {
				return 'training';
			}
			if (demos.includes(path)) {
				return 'demo';
			}
			const route = modelRoute.exec(path);
			if (!route) {
				return null;
			}
			const configuration = route.groups?.configuration;
			if (configuration === 'inspect') {
				return 'inspect';
			}
			return configuration ? 'configuration' : 'model';
		}
	}
}

export function isCompatibilityGuide(page: string) {
	return page === trellis.path;
}

// Call only after validating the page against the public routes.
export function hasFitTools(page: string) {
	return page === '/import' || (page.startsWith('/models/') && !isCompatibilityGuide(page));
}

// Navigating to a directory or the importer clears the previous recipe's dimensions.
export function changesRecipe(kind: string | null) {
	return (
		kind === 'configuration' ||
		kind === 'training' ||
		kind === 'training-directory' ||
		kind === 'demo' ||
		kind === 'model' ||
		kind === 'inspect' ||
		kind === 'import'
	);
}

export interface Interaction {
	chosen?: '1';
	engine?: 'vllm' | 'sglang';
	estimate?: '1';
	gpu?: string;
	id: string;
	model?: string;
	modified?: 'middle' | 'modifier';
	option?: string;
	selection?: string;
	target?: string;
	type: 'view' | 'impression' | 'click' | 'expand' | 'collapse' | 'change' | 'copy' | 'fit';
}

export interface Metric extends Interaction {
	counted?: string;
	page: string;
	start?: '1';
	visit?: string;
}

// A calculation can differ from the published configuration, including no fit.
export function measuredGpu(event: Interaction, routeGpu?: string) {
	if (event.type !== 'fit' || !event.engine) {
		return event.gpu ?? routeGpu;
	}
	return event.id === 'no_fit' ? undefined : event.id.slice('fit_'.length);
}

export function demoAction({ page, type, id }: Metric) {
	if (pageType(page) !== 'demo') {
		return;
	}
	if (type === 'click' && (id === 'manual' || id === 'assistant')) {
		return id;
	}
	if (type === 'copy' && id === 'copy-prompt') {
		return 'prompt_copy';
	}
}

function fitAction(id: string) {
	switch (id) {
		case 'preset':
		case 'recipe':
		case 'fit_1':
		case 'fit_2':
		case 'fit_4':
		case 'fit_8':
		case 'no_fit':
			return id;
		case 'model_started':
			return 'lookup';
		case 'recipe_started':
			return 'recipe_lookup';
		case 'invalid':
			return 'invalid_lookup';
		default:
			return;
	}
}

function copyAction({ id, option }: Interaction) {
	if (
		id === 'copy-command' &&
		(!option ||
			option.startsWith('start-') ||
			option === 'router' ||
			option === 'pr45-run' ||
			option === 'pr45-retry')
	) {
		return 'launch_copy';
	}
	if (id === 'copy-cloud') {
		return 'cloud_copy';
	}
}

// Only product milestones accepted by the private hotOS model_fit contract.
// A click is not proof of a copy, Console arrival, assignment, or payment.
export function actionFor(event: Interaction) {
	if (event.type === 'fit') {
		return fitAction(event.id);
	}
	if (event.type === 'copy') {
		return copyAction(event);
	}
	if (event.type !== 'click') {
		return;
	}
	switch (event.target) {
		case 'console':
			if (!event.gpu) {
				return 'console';
			}
			return event.estimate ? 'rent_estimate' : 'rent_recipe';
		case 'quick-start':
			return 'quick_start';
		case 'cloud-init':
			return event.id === 'download' ? 'cloud_download' : undefined;
		default: {
			if (!event.target) {
				return;
			}
			const kind = pageType(event.target);
			if (kind === 'configuration' || kind === 'training' || demos.includes(event.target)) {
				return 'recipe';
			}
		}
	}
}

// hotOS reports unique visible/engaged pages, whereas Analytics Engine counts
// every activation. A click also proves visibility on browsers without IO.
export function pageMarks(event: Interaction) {
	if (event.type === 'impression') {
		return ['rent_view'];
	}
	if (event.type === 'fit' && event.engine) {
		return ['calculated'];
	}
	const action = actionFor(event);
	switch (action) {
		case 'console':
		case 'quick_start':
			return ['handoff', action];
		case 'rent_recipe':
		case 'rent_estimate':
			return ['handoff', 'console', 'rent_view', 'rent_click', action];
		case 'launch_copy':
		case 'cloud_copy':
		case 'cloud_download':
			return [action];
		default:
			return [];
	}
}
