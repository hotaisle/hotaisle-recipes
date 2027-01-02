import { batchSummary } from '@/lib/fit-chart-data.ts';
import {
	cloudInitStart,
	cloudInitUsage,
	FIT_ORIGIN,
	modelCloudInitPath,
	pinnedCloudInitPath,
	REMOTE_CODE_START,
	recipeCloudInitPath,
	supportsCloudInit,
} from '@/lib/fit-cloud-init.ts';
import type { ModelChoice } from '@/lib/fit-directory.ts';
import type { BenchmarkUpdates, ThroughputUpdate } from '@/lib/fit-history.ts';
import {
	benchmarkContext,
	benchmarkRates,
	ENERGY_METHOD,
	measurementDate,
} from '@/lib/fit-history.ts';
import { LAUNCH_BLOCKED, launchBlocked, recipeBlocked } from '@/lib/fit-launch.ts';
import type { FitModel, LookupModel, WeightSummary } from '@/lib/fit-models.ts';
import {
	MODEL_LOOKUP_PATH,
	MODEL_REFRESH_MESSAGE,
	MODEL_REVISION,
	presetModel,
	repositoryId,
} from '@/lib/fit-models.ts';
import type { ToolCalling } from '@/lib/fit-tools.ts';
import { presetTools, recipeTools, TOOL_LABELS } from '@/lib/fit-tools.ts';
import { demoPath } from '@/lib/inference-recipes.ts';
import { formatMfu, MFU_METHOD } from '@/lib/mfu.ts';
import type { FitEstimate, FitSettings, MemoryEstimate } from '@/lib/model-fit.ts';
import {
	contextOptions,
	DEFAULT_CONTEXT,
	DEFAULT_SEQUENCES,
	estimateFit,
	formatGB,
	GB,
	MAX_SEQUENCES,
} from '@/lib/model-fit.ts';
import { outputCost } from '@/lib/output-cost.ts';
import {
	checkpointUrl,
	memoryExplanation,
	memorySummary,
	mixedCacheNote,
	recipeAssumptions,
	recipeMemory,
	weightFiles,
} from '@/lib/recipe-memory.ts';
import type { RecipeLink, ServingRecipe } from '@/lib/serving-recipes.ts';
import {
	AJAX_ROUTER,
	benchmarkHost,
	benchmarkMethod,
	formatThroughput,
	isDisaggregated,
	launchWarning,
	measuredMemory,
	nodeLabel,
	parseRecipeURL,
	recipeName,
	recipeRuntime,
	recipeSummary,
	replayCommand,
	SGLANG_BROWSE,
	SGLANG_ROOT,
	testedBuild,
	testStatus,
	VLLM_BROWSE,
	WORLDFLOW_MODEL,
	WORLDFLOW_POSTER,
	WORLDFLOW_START,
} from '@/lib/serving-recipes.ts';
import { checkpointLabel, ggufVariant } from '@/lib/step-gguf.ts';
import { commandDigest } from '@/lib/workbench-prompt.ts';
import type { FitSelection } from '@/metrics/workbench.ts';
import { initializeFitAnalytics, RENTAL_OPTIONS } from '@/metrics/workbench.ts';
import { renderParameters, setupHint } from '@/scripts/command-parameters.ts';
import { renderInstruction } from '@/scripts/copy-command.ts';
import { element } from '@/scripts/fit-element.ts';
import { rememberDisclosure, replaceLink, setOption, sharedOption } from '@/scripts/fit-url.ts';
import { clearSglangParams, setupSglangPlayground } from '@/scripts/sglang-playground.ts';

const RATE_LIMIT = 'Too many attempts. Wait a minute and try again.';
const LOOKUP_FAILURE = 'Hugging Face is unavailable. Try again later.';
const RECIPE_FAILURE = 'We couldn’t load this recipe. Try again later.';
const WEIGHT_LIMITATIONS: Record<string, string> = {
	'OpenUncensored/GLM-5.4-Uncensored':
		'In our MI300X test, the Transformers version bundled with vLLM didn’t recognize the glm_loop architecture.',
	'OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored':
		'In our MI300X test, the vLLM build didn’t support mistral5 quantization on ROCm.',
};
const INVALID_ID =
	'Paste a Hugging Face model ID or URL, a vLLM recipe or an SGLang Cookbook link.';
const BROWSE_HELP = 'Open a model in the catalog, select MI300X and paste the model page URL here.';
const COOKBOOK_HELP =
	'Search for “mi300x” in the SGLang Cookbook, open a model and paste its URL here.';
const CUSTOM_MODEL_HASH = '#serving-recipes';
const CUSTOM_MODEL: ModelChoice = {
	id: 'custom',
	value: '',
	label: '',
	detail: '',
	checkpoint: '',
};
const DIRECTORY_SUFFIX = /\/?(?:[?#].*)?$/u;
const START_ANCHOR = /^#start-(?<node>\d+)$/u;
type Selection = LookupModel | ServingRecipe;
const MEMORY_KEYS = ['weights', 'cache', 'reserve', 'remaining'] as const;
const DIMENSIONS = [
	'headDim',
	'heads',
	'hidden',
	'kvHeads',
	'layers',
	'maxContext',
	'vocab',
] as const;

const positiveInteger = (value: unknown) =>
	typeof value === 'number' && Number.isSafeInteger(value) && value > 0;

function lookupHelp(input: string) {
	if (input.replace(DIRECTORY_SUFFIX, '') === SGLANG_BROWSE) {
		return COOKBOOK_HELP;
	}
	return input === VLLM_BROWSE ? BROWSE_HELP : INVALID_ID;
}

function isLookupModel(model: Partial<LookupModel> | undefined, id: string): model is LookupModel {
	if (
		typeof model?.id !== 'string' ||
		model.id.toLowerCase() !== id.toLowerCase() ||
		typeof model.revision !== 'string' ||
		!MODEL_REVISION.test(model.revision)
	) {
		return false;
	}
	if ('weightBytes' in model) {
		return positiveInteger(model.weightBytes);
	}
	if (
		!('tied' in model) ||
		typeof model.tied !== 'boolean' ||
		!DIMENSIONS.every((key) => positiveInteger(model[key]))
	) {
		return false;
	}
	if (model.checkpoint === undefined) {
		return 'parameters' in model && positiveInteger(model.parameters);
	}
	const { checkpoint } = model;
	if (!positiveInteger(checkpoint?.bytes) || typeof checkpoint.precision !== 'string') {
		return false;
	}
	const { hybrid, linear, mlaBytesPerTokenPerGpu, window } = checkpoint;
	if (window !== undefined) {
		return (
			hybrid === undefined &&
			linear === undefined &&
			mlaBytesPerTokenPerGpu === undefined &&
			positiveInteger(window?.layers) &&
			positiveInteger(window.headDim) &&
			positiveInteger(window.kvHeads) &&
			positiveInteger(window.tokens)
		);
	}
	if (mlaBytesPerTokenPerGpu !== undefined) {
		return (
			hybrid === undefined && linear === undefined && positiveInteger(mlaBytesPerTokenPerGpu)
		);
	}
	if (
		hybrid !== undefined &&
		(linear !== undefined || !positiveInteger(hybrid?.bytesPerTokenPerGpu))
	) {
		return false;
	}
	const state = hybrid ?? linear;
	return (
		state === undefined ||
		(positiveInteger(state?.stateBytesPerRequest) && positiveInteger(state.stateHeads))
	);
}

function renderMemory(doc: Document, fit: MemoryEstimate) {
	const used = fit.weights + fit.cache + fit.reserve;
	element(doc, 'total').textContent = `${formatGB(used)} of ${fit.capacity} GB`;
	// When the model overflows, the bar scales to demand but percentages still refer to hardware.
	const scale = Math.max(fit.capacity, used);
	for (const key of MEMORY_KEYS) {
		const amount = formatGB(fit[key]);
		element(doc, `value-${key}`).textContent = amount;
		const bar = element(doc, `bar-${key}`);
		bar.hidden = fit[key] <= 0;
		if (bar.hidden) {
			continue;
		}
		bar.style.width = `${(100 * fit[key]) / scale}%`;
		const share = (100 * fit[key]) / fit.capacity;
		element(doc, `detail-${key}`).textContent =
			`${amount} · ${share < 0.05 ? '<0.1' : share.toFixed(1)}% of ${fit.capacity} GB`;
	}
	element(doc, 'label-remaining').textContent = fit.remaining < 0 ? 'Short by' : 'Headroom';
	element(doc, 'value-remaining').classList.toggle('text-destructive', fit.remaining < 0);
}

function renderCommand(
	doc: Document,
	id: string,
	command: string,
	tool?: ServingRecipe['engine'] | 'curl' | 'vLLM Router' | 'SGLang Router'
) {
	const button = element(doc, `${id}-copy`);
	const code = element(doc, id);
	// Server-rendered commands already have copy text but no interactive parameters.
	if (button.dataset.copyCommandText === command && code.firstElementChild) {
		return;
	}
	if (tool) {
		renderParameters(code, element(doc, `${id}-hints`), command, tool);
	} else {
		code.textContent = command;
	}
	if (button.dataset.copyCommandText !== command) {
		const digest = element(doc, `${id}-hash`);
		digest.textContent = '';
		const details = digest.closest('details');
		if (details) {
			const update = async () => {
				if (!(details.open && command) || digest.textContent) {
					return;
				}
				if (!globalThis.crypto?.subtle) {
					digest.textContent = 'Open this page over HTTPS to calculate the hash.';
					return;
				}
				const hash = await commandDigest(command);
				if (button.dataset.copyCommandText === command) {
					digest.textContent = hash;
				}
			};
			details.ontoggle = update;
			void update();
		}
	}
	button.dataset.copyCommandText = command;
	delete button.dataset.copyStatus;
	button.textContent = 'Copy';
}

function renderTools(doc: Document, tools?: ToolCalling) {
	const badge = doc.querySelector<HTMLElement>('#fit-tools');
	if (badge) {
		badge.hidden = !tools;
		badge.textContent = tools ? TOOL_LABELS[tools] : '';
	}
	const help = element(doc, 'cloud-tools');
	if (tools === 'omp') {
		help.textContent = 'Selecting omp enables tool calling in cloud-init.';
	} else if (tools === 'enabled') {
		help.textContent = 'This recipe already enables tool calling.';
	} else {
		help.textContent = 'Chat only: this launch does not enable tool calling.';
	}
}

// Keep the server-rendered label and its id, but only expose a link with a verified target.
function renderLink(label: HTMLElement, link?: HTMLAnchorElement) {
	if (!(link || label.hasAttribute('href'))) {
		return;
	}
	const next = link ?? label.ownerDocument.createElement('span');
	next.hidden = !link;
	next.id = label.id;
	next.className = label.className;
	next.append(...label.childNodes);
	label.replaceWith(next);
}

const pendingPins = new WeakMap<HTMLDetailsElement, AbortController>();

function renderCloudInit(
	doc: Document,
	path: string | undefined,
	checkpoint: string,
	gpus: number | null,
	manualSetup?: string,
	node?: number
) {
	const section = element<HTMLDetailsElement>(doc, 'cloud-init');
	const omp = element<HTMLInputElement>(doc, 'cloud-omp');
	const button = element<HTMLButtonElement>(doc, 'cloud-copy');
	const status = element(doc, 'cloud-status');
	const clear = () => {
		pendingPins.get(section)?.abort();
		pendingPins.delete(section);
		renderLink(element(doc, 'cloud-view'));
		renderLink(element(doc, 'cloud-download'));
		delete button.dataset.copyCommandText;
		delete button.dataset.copyStatus;
		button.disabled = true;
		status.textContent = '';
		const feedback = button.querySelector('[data-copy-feedback]');
		if (feedback) {
			feedback.textContent = '';
		}
	};
	section.hidden = !(path && supportsCloudInit(gpus));
	if (section.hidden || !path) {
		clear();
		section.ontoggle = null;
		section.open = false;
		omp.onchange = null;
		element(doc, 'cloud-use').textContent = '';
		element(doc, 'cloud-start').textContent = '';
		return;
	}
	const rank = node === undefined ? '' : `-node-${node}`;
	const file = `${checkpoint.split('/')[1]}${rank}`;
	const updateLinks = async () => {
		clear();
		if (!(section.open && doc.defaultView)) {
			return;
		}
		const target = omp.checked ? `${path}&omp=1` : path;
		const controller = new AbortController();
		pendingPins.set(section, controller);
		status.textContent = 'Checking the file…';
		try {
			const response = await doc.defaultView.fetch(target, {
				method: 'HEAD',
				credentials: 'omit',
				mode: 'same-origin',
				redirect: 'error',
				cache: 'no-store',
				signal: AbortSignal.any([controller.signal, AbortSignal.timeout(15_000)]),
			});
			if (controller.signal.aborted) {
				return;
			}
			if (response.status !== 200) {
				throw new Error('Boot file unavailable');
			}
			const digest = response.headers.get('X-Content-SHA256');
			const href = pinnedCloudInitPath(target, digest);
			const view = doc.createElement('a');
			view.href = href;
			view.rel = 'noopener';
			view.target = '_blank';
			const download = doc.createElement('a');
			download.href = href;
			download.download = `${file}${omp.checked ? '-omp' : ''}.yaml`;
			renderLink(element(doc, 'cloud-view'), view);
			renderLink(element(doc, 'cloud-download'), download);
			button.dataset.copyCommandText = FIT_ORIGIN + href;
			button.disabled = false;
			status.textContent = `SHA-256: ${digest}`;
		} catch {
			if (!controller.signal.aborted) {
				status.textContent = 'Unable to pin the file. Close and reopen to retry.';
			}
		}
	};
	section.ontoggle = updateLinks;
	omp.onchange = updateLinks;
	updateLinks();
	element(doc, 'cloud-use').textContent = cloudInitUsage();
	const start = element(doc, 'cloud-start');
	if (checkpoint === AJAX_ROUTER) {
		renderInstruction(
			start,
			'The VM routes four sample requests once at first boot. No API server starts. Over SSH, run `timeout 15m cloud-init status --wait --long`. If setup fails or times out, check `/var/log/cloud-init-output.log`. Once setup finishes without errors, run `cd /var/lib/hotaisle-fit` before the verification command.'
		);
		return;
	}
	if (node === undefined) {
		const instructions =
			checkpoint === WORLDFLOW_MODEL
				? WORLDFLOW_START
				: cloudInitStart(presetModel(checkpoint)?.gated);
		renderInstruction(start, manualSetup ?? instructions);
		return;
	}
	const role = node ? 'worker 1' : 'the head node';
	renderInstruction(
		start,
		`This file is for ${role}. Choose each machine in the launch commands to get both files. On a private network, run \`sudo hotaisle-fit\` on each machine and enter the head IP and local interface.`
	);
}

function renderTitle(doc: Document, { label, gpus }: FitEstimate['title']) {
	const prefix = element(doc, 'title-label');
	const hardware = element(doc, 'hardware');
	if (prefix.textContent !== label) {
		prefix.textContent = label;
	}
	if (hardware.firstElementChild?.textContent === gpus?.toString()) {
		return;
	}
	if (gpus === null) {
		hardware.replaceChildren();
		return;
	}
	const count = doc.createElement('strong');
	count.className = 'fit-count-changed';
	count.textContent = String(gpus);
	hardware.replaceChildren(' ', count, ' × MI300X');
}

function renderRental(doc: Document, gpus: number | null, type?: 'estimate' | 'recipe') {
	const link = element<HTMLAnchorElement>(doc, 'rent-link');
	const option = RENTAL_OPTIONS.find(({ count }) => Number(count) === gpus);
	element(doc, 'rent').hidden = !option;
	if (option && type) {
		link.href = option.href;
		link.dataset.resultType = type;
	} else {
		link.removeAttribute('href');
		delete link.dataset.resultType;
	}
}

function renderWeightsOnly(doc: Document, model: WeightSummary) {
	renderRental(doc, null);
	renderTitle(doc, { label: `${formatGB(model.weightBytes / GB)} of model weights`, gpus: null });
	element(doc, 'terms').textContent =
		WEIGHT_LIMITATIONS[model.id] ?? 'MI300X compatibility: unverified';
	element(doc, 'rate').textContent = '';
	element(doc, 'launch').hidden = true;
	renderCommand(doc, 'command', '', 'vLLM');
	renderCommand(doc, 'check', '', 'curl');
	renderCloudInit(doc, undefined, model.id, null);
}

function renderResult(doc: Document, model: FitModel, settings: FitSettings) {
	const fit = estimateFit(model, settings);
	const canLaunch = fit.command.length > 0;
	renderTitle(doc, fit.title);
	renderRental(doc, canLaunch ? fit.title.gpus : null, 'estimate');
	element(doc, 'terms').textContent = fit.terms;
	element(doc, 'rate').textContent = fit.rate;
	element(doc, 'launch').hidden = !canLaunch;
	element(doc, 'actions').hidden = !canLaunch;
	const preset = canLaunch ? presetModel(model.id) : undefined;
	renderTools(doc, preset ? presetTools(preset.id, fit) : undefined);
	renderCloudInit(
		doc,
		preset ? modelCloudInitPath(preset, settings) : undefined,
		model.id,
		fit.gpus
	);
	element(doc, 'contact').hidden = fit.remaining >= 0;
	element(doc, 'estimate-note').textContent = fit.estimateNote;
	element(doc, 'launch-summary').textContent = `View ${fit.engineName} launch commands`;
	element(doc, 'command-label').textContent = `Start ${fit.engineName}`;
	element(doc, 'instructions').textContent = fit.instructions;
	renderInstruction(element(doc, 'launch-note'), fit.launchNote);
	renderCommand(doc, 'command', fit.command, fit.engineName);
	renderCommand(doc, 'check', fit.checkCommand, 'curl');
	element(doc, 'gated').hidden = !model.gated;
	renderMemory(doc, fit);
	return fit;
}

function post(site: Window, data: Record<string, unknown>, signal: AbortSignal) {
	return site.fetch(new URL(MODEL_LOOKUP_PATH, site.location.origin).href, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		mode: 'same-origin',
		redirect: 'error',
		referrerPolicy: 'origin',
		body: JSON.stringify(data),
		signal: AbortSignal.any([signal, AbortSignal.timeout(20_000)]),
	});
}

function validatedRecipe(recipe?: ServingRecipe) {
	if (recipe?.checkpoint && recipe.engine && recipeBlocked(recipe)) {
		return LAUNCH_BLOCKED;
	}
	return recipe?.commands?.length &&
		recipe.checkpoint &&
		recipe.checkCommand &&
		recipe.engine &&
		recipe.source
		? recipe
		: MODEL_REFRESH_MESSAGE;
}

async function lookupModel(
	site: Window,
	id: string,
	signal: AbortSignal,
	page?: URL
): Promise<Selection | string> {
	const preset = !page && presetModel(id);
	if (preset) {
		return preset;
	}
	const failure = page ? RECIPE_FAILURE : LOOKUP_FAILURE;
	try {
		const lookup = page
			? { recipe: page.href, example: false, supportsWindow: true }
			: {
					model: id,
					supportsCheckpoints: true,
					supportsMla: true,
					supportsLinear: true,
					supportsWindow: true,
					supportsWeightsOnly: true,
				};
		const response = await post(site, lookup, signal);
		if (response.status === 429) {
			return RATE_LIMIT;
		}
		if (response.status === 422) {
			const { error } = await response.json();
			return typeof error === 'string' ? error : failure;
		}
		if (response.ok) {
			const { model, recipe }: { model?: Partial<LookupModel>; recipe?: ServingRecipe } =
				await response.json();
			if (page) {
				return validatedRecipe(recipe);
			}
			return isLookupModel(model, id) ? model : MODEL_REFRESH_MESSAGE;
		}
	} catch {
		return failure;
	}
	return failure;
}

function legacyModel(hash: string) {
	if (hash === CUSTOM_MODEL_HASH) {
		return '';
	}
	if (hash.startsWith('#model=')) {
		return new URLSearchParams(hash.slice(1)).get('model') || null;
	}
	return null;
}

function saveModel(site: Window, choice?: ModelChoice) {
	const url = new URL(site.location.href);
	const params = url.searchParams;
	// A legacy import may carry a workload before the user enters a model ID.
	const pending = choice === CUSTOM_MODEL && !params.has('model') && !params.has('recipe');
	setOption(params, 'model', choice?.id ?? false);
	setOption(params, 'recipe', choice?.id === CUSTOM_MODEL.id && choice.value);
	clearSglangParams(params);
	if (!pending) {
		for (const key of ['engine', 'precision', 'context', 'sequences']) {
			params.delete(key);
		}
	}
	for (const key of ['node', 'omp', 'open', 'closed', 'historyPage', 'historyFilter', 'replay']) {
		params.delete(key);
	}
	if (legacyModel(url.hash) !== null) {
		url.hash = '';
	}
	replaceLink(site, url);
}

// A cookbook variant may differ from the menu's pinned boot file. Only replay a
// canonical SGLang link for a cookbook ID or template already in the picker.
function cookbookChoice(choices: ModelChoice[], link?: RecipeLink) {
	if (link?.engine !== 'SGLang') {
		return;
	}
	const base = link.template ? link.page.href : `${SGLANG_ROOT}${link.id}`;
	if (choices.some(({ value }) => value === base)) {
		return { ...CUSTOM_MODEL, value: link.page.href, live: true };
	}
}

function pastedChoice(choices: ModelChoice[], id: string, recipe?: RecipeLink) {
	// Pasting a vLLM URL requests the live command, not a pinned snapshot of it.
	if (recipe?.engine === 'vLLM' && !recipe.template) {
		// The parser can append the default hardware after an explicit variant.
		const page = new URL(recipe.page);
		page.searchParams.sort();
		return choices.find(({ value, live }) => live && value === page.href);
	}
	const canonical = recipe?.page.href ?? presetModel(id)?.id;
	if (!canonical) {
		const key = id.toLowerCase();
		return choices.find(({ checkpoint }) => checkpoint.toLowerCase() === key);
	}
	return (
		choices.find(({ value, experimental }) => !experimental && value === canonical) ??
		cookbookChoice(choices, recipe)
	);
}

type ImportTarget = ModelChoice & { path?: string };

function importSelection(input: string, choices?: ImportTarget[]) {
	// Only catalogued snapshots and files can bypass the bare Hub repository parser.
	const snapshot = input.startsWith('https://huggingface.co/')
		? choices?.find(({ value }) => value === input)
		: undefined;
	const recipe = parseRecipeURL(input);
	const id =
		snapshot?.checkpoint ?? recipe?.id ?? ggufVariant(input)?.checkpoint ?? repositoryId(input);
	const match: ImportTarget | undefined =
		snapshot ?? (id && choices ? pastedChoice(choices, id, recipe) : undefined);
	return { id, recipe, match };
}

function rememberSections(root: HTMLElement, signal: AbortSignal) {
	for (const section of root.querySelectorAll<HTMLDetailsElement>('details[id^="fit-"]')) {
		const key = section.id.slice(4);
		if (
			key !== 'cloud-init' &&
			(section.hidden || section.firstElementChild?.hasAttribute('hidden'))
		) {
			continue;
		}
		rememberDisclosure(section, key, signal, section.open);
	}
}

function setupSelection(
	calculator: HTMLElement,
	site: Window,
	analytics: ReturnType<typeof initializeFitAnalytics>,
	onSelect: (value?: Selection, selection?: FitSelection) => void
) {
	const doc = calculator.ownerDocument;
	const form = doc.querySelector<HTMLFormElement>('#fit-lookup');
	const repo = doc.querySelector<HTMLInputElement>('#fit-repo');
	const button = form?.querySelector<HTMLButtonElement>('button[type="submit"]');
	const choices: ImportTarget[] = JSON.parse(form?.dataset.choices ?? '[]');
	const catalog: ModelChoice | undefined =
		calculator.dataset.choice && JSON.parse(calculator.dataset.choice);
	const status = element(doc, 'lookup-status');
	const controls = element(doc, 'options');
	const output = element(doc, 'output');
	let request: AbortController | undefined;
	let disclosures = new AbortController();
	const select = (value?: Selection, source?: FitSelection) => {
		disclosures.abort();
		const recipe = value && 'commands' in value ? value : undefined;
		renderRecipeStatus(doc, recipe);
		controls.hidden =
			!value ||
			'weightBytes' in value ||
			(!!recipe && element(doc, 'sglang-options').hidden && !recipe.memory?.layout);
		onSelect(value, source);
		disclosures = new AbortController();
		if (value) {
			rememberSections(calculator, disclosures.signal);
		}
	};
	const configure = setupSglangPlayground(doc, site, repo, select);
	const setPending = (busy: boolean) => {
		controls.toggleAttribute('inert', busy);
		output.toggleAttribute('inert', busy);
		output.setAttribute('aria-busy', String(busy));
		if (button) {
			button.disabled = busy;
		}
	};
	const clear = () => {
		request?.abort();
		request = undefined;
		setPending(false);
		status.textContent = '';
		repo?.setAttribute('aria-invalid', 'false');
		repo?.removeAttribute('aria-describedby');
		configure(undefined, false);
		select();
	};
	const invalid = (message: string) => {
		status.textContent = message;
		repo?.setAttribute('aria-invalid', 'true');
		repo?.setAttribute('aria-describedby', status.id);
	};
	const lookupFailed = (
		message: string,
		recipe: RecipeLink | undefined,
		source?: 'recipe' | 'hugging_face'
	) => {
		if (source) {
			analytics.lookup(source, message === RATE_LIMIT ? 'rate_limited' : 'error');
		}
		if (catalog) {
			analytics.recipe(catalog.id, true);
		}
		invalid(message);
		if (recipe?.engine === 'vLLM' && message !== LAUNCH_BLOCKED) {
			const link = doc.createElement('a');
			link.href = recipe.page.href;
			link.className = 'underline';
			link.textContent = 'Open the original vLLM recipe';
			status.append(' ', link);
		}
	};
	const lookupSucceeded = (
		result: Selection,
		match: ImportTarget | undefined,
		restoreSettings: boolean,
		source?: 'recipe' | 'hugging_face'
	) => {
		// Only canonical, allowlisted Cookbook variants can be restored from the URL.
		if (match?.id === CUSTOM_MODEL.id) {
			saveModel(site, match);
		}
		if (source) {
			analytics.lookup(source, 'success');
		}
		select('commands' in result ? configure(result, restoreSettings) : result, source);
		if (catalog?.live) {
			analytics.recipe(catalog.id);
		}
	};
	const load = async (input: string, submitted: boolean) => {
		const { id, recipe, match } = importSelection(input, submitted ? choices : undefined);
		if (!id) {
			analytics.lookup('unknown', 'invalid');
			invalid(lookupHelp(input));
			repo?.focus();
			return;
		}
		if (match?.path) {
			analytics.search(match.id);
			site.location.assign(match.path);
			return;
		}
		const source = recipe ? 'recipe' : 'hugging_face';
		if (submitted) {
			analytics.lookup(source, 'started');
		}
		const controller = new AbortController();
		request = controller;
		element(doc, 'loading-name').textContent = checkpointLabel(catalog?.checkpoint ?? id);
		setPending(true);
		const result = await lookupModel(site, id, controller.signal, recipe?.page);
		if (controller.signal.aborted) {
			return;
		}
		setPending(false);
		const selection = submitted ? source : undefined;
		if (typeof result === 'string') {
			lookupFailed(result, recipe, selection);
			return;
		}
		// Restored URLs have already passed the catalog or Cookbook allowlist.
		lookupSucceeded(result, match, !submitted || !!match, selection);
	};
	if (catalog) {
		const preset = !(catalog.live || catalog.lookup) && presetModel(catalog.value);
		if (preset) {
			select(preset);
		} else {
			void load(catalog.value, false);
		}
		return;
	}
	if (!(form && repo)) {
		return;
	}
	repo.addEventListener('invalid', () => {
		analytics.lookup('unknown', 'invalid');
		invalid(INVALID_ID);
	});
	repo.addEventListener('input', () => {
		const params = new URLSearchParams(site.location.search);
		if (params.get('model') !== 'custom' || params.has('recipe')) {
			saveModel(site, CUSTOM_MODEL);
		}
		clear();
	});
	form.addEventListener('submit', (event) => {
		event.preventDefault();
		if (button?.disabled) {
			return;
		}
		clear();
		void load(repo.value.trim(), true);
	});
	const url = new URL(site.location.href);
	const legacy = legacyModel(url.hash);
	if (legacy !== null) {
		const match = choices.find((choice) => choice.value === legacy);
		if (match?.path) {
			url.pathname = match.path;
			url.searchParams.delete('model');
			url.hash = '';
			site.location.replace(url.href);
			return;
		}
		saveModel(site, CUSTOM_MODEL);
	}
	const sharedRecipe = sharedOption(url.searchParams, 'recipe');
	const restoredRecipe = sharedRecipe && parseRecipeURL(sharedRecipe);
	if (
		sharedOption(url.searchParams, 'model') === 'custom' &&
		restoredRecipe &&
		restoredRecipe.page.href === sharedRecipe &&
		cookbookChoice(choices, restoredRecipe)
	) {
		repo.value = restoredRecipe.page.href;
		void load(repo.value, false);
	}
}

function setChoice(doc: Document, name: string, value?: string) {
	const fixed = element(doc, `${name}-fixed`);
	element(doc, `${name}-options`).hidden = !!value;
	fixed.hidden = !value;
	fixed.textContent = value ?? '';
}

function updateContextOptions(
	context: HTMLSelectElement,
	model: Pick<FitModel, 'maxContext'>,
	requested?: string
) {
	const sizes = contextOptions(model);
	const previous = Number(context.value) || DEFAULT_CONTEXT;
	const restored = requested && sizes.find((size) => String(size) === requested);
	context.replaceChildren(
		...sizes.map((size) => {
			const option = context.ownerDocument.createElement('option');
			option.textContent = `${size.toLocaleString('en-US')} tokens`;
			option.value = String(size);
			return option;
		})
	);
	context.value = String(
		restored ||
			(sizes.includes(previous) ? previous : Math.min(DEFAULT_CONTEXT, model.maxContext))
	);
}

function renderCacheLabel(doc: Document, recurrent: boolean) {
	const label = recurrent ? 'Cache and state' : 'KV cache';
	element(doc, 'label-cache').textContent = label;
	element(doc, 'hint-label-cache').textContent = label;
}

function renderRecipeMemory(doc: Document, recipe: ServingRecipe) {
	const { memory } = recipe;
	const measured = element(doc, 'measured-memory');
	measured.textContent = measuredMemory(recipe);
	measured.hidden = !measured.textContent;
	element(doc, 'memory-explanation').textContent = memoryExplanation(recipe);
	const files = element<HTMLAnchorElement>(doc, 'weight-files');
	const url = weightFiles(recipe);
	files.hidden = !url;
	if (url) {
		files.href = url;
	} else {
		files.removeAttribute('href');
	}
	const layout = memory?.layout;
	if (layout) {
		element(doc, 'estimate-only').hidden = true;
		element(doc, 'estimate-note').textContent = recipeAssumptions(recipe);
		renderCacheLabel(doc, !!(layout.hybrid || layout.linear));
	}
}

function setupModelOptions(doc: Document) {
	const weightNote = element(doc, 'weight-note');
	const cacheNote = element(doc, 'cache-note');
	const defaultWeightNote = weightNote.textContent;
	const defaultCacheNote = cacheNote.textContent;
	return (model?: FitModel) => {
		const checkpoint = model?.checkpoint;
		if (model?.checkpoint) {
			const card = element<HTMLAnchorElement>(doc, 'model-card');
			card.href = `https://huggingface.co/${model.id}`;
		}
		element(doc, 'engine').hidden = !!checkpoint && !checkpoint.sglang;
		setChoice(doc, 'engine', checkpoint?.sglang ? 'SGLang' : undefined);
		setChoice(doc, 'precision', checkpoint?.precision);
		element(doc, 'estimate-only').hidden =
			!model?.checkpoint || launchBlocked(model.id, checkpoint?.sglang ? 'sglang' : 'vllm');
		weightNote.textContent = checkpoint
			? 'We use the published safetensors file sizes. Unpacking weights may require more memory.'
			: defaultWeightNote;
		renderCacheLabel(doc, !!(checkpoint?.hybrid || checkpoint?.linear));
		if (checkpoint?.linear || checkpoint?.window) {
			cacheNote.textContent = mixedCacheNote(checkpoint);
		} else if (checkpoint?.mlaBytesPerTokenPerGpu) {
			cacheNote.textContent =
				'Each GPU holds a copy of the compressed BF16 KV cache. We count FP8 index keys only for layers that build their own index, as in SGLang. Speculative decoding is excluded.';
		} else if (checkpoint?.hybrid) {
			cacheNote.textContent =
				'For text only, we count the FP8 keys, values and index per token, plus recurrent state per request. Images and speculative decoding are excluded.';
		} else {
			cacheNote.textContent = defaultCacheNote;
		}
	};
}

function renderMeasurementDate(doc: Document, at?: string) {
	const date = element<HTMLTimeElement>(doc, 'tested-date');
	if (at) {
		date.dateTime = at;
		date.textContent = measurementDate(at);
	} else {
		date.removeAttribute('datetime');
		date.textContent = '';
	}
}

function renderRecipeStatus(doc: Document, recipe?: ServingRecipe, updates?: BenchmarkUpdates) {
	const tested = element(doc, 'tested');
	tested.textContent = testStatus(recipe);
	tested.hidden = !recipe?.testedVersion;
	renderMeasurementDate(doc, updates?.retest.at ?? recipe?.testedAt);
	const change = element(doc, 'launch-change');
	change.textContent = launchWarning(recipe);
	change.hidden = !change.textContent;
	renderTools(doc, recipe && recipeTools(recipe));
	const benchmark = recipe?.benchmark;
	element(doc, 'benchmark').hidden = !benchmark;
	element(doc, 'benchmark-build').textContent = benchmark ? testedBuild(recipe) : '';
	element(doc, 'benchmark-context').textContent = benchmarkContext(benchmark?.workload);
	element(doc, 'benchmark-host').textContent = benchmark
		? benchmarkHost(benchmark, updates?.retest.bareMetal)
		: '';
	element(doc, 'benchmark-details').textContent = benchmark ? benchmarkMethod(benchmark) : '';
	const rates = benchmark ? benchmarkRates(benchmark, updates) : [];
	const energy = updates?.retest.energy;
	renderRates(doc, rates, recipe?.gpus, energy, updates?.retest.mfu);
	element(doc, 'benchmark-summary').textContent = batchSummary(rates, energy);
}

function renderRates(
	doc: Document,
	rates: ThroughputUpdate['throughput'],
	gpus: number | null | undefined,
	energy?: ThroughputUpdate['energy'],
	mfu?: ThroughputUpdate['mfu']
) {
	element(doc, 'power-heading').hidden = !energy;
	element(doc, 'energy-heading').hidden = !energy;
	element(doc, 'energy-method').textContent = energy ? ENERGY_METHOD : '';
	element(doc, 'mfu-heading').hidden = !mfu;
	element(doc, 'mfu-method').textContent = mfu ? MFU_METHOD : '';
	const cost = mfu ? 3 : 2;
	const columns = cost + (energy ? 3 : 1);
	const body = element(doc, 'benchmark-rates');
	let index = 0;
	for (const [count, rate] of rates) {
		let row = body.children[index];
		if (!row) {
			row = doc.createElement('tr');
			const header = doc.createElement('th');
			header.scope = 'row';
			row.append(header);
			body.append(row);
		}
		while (row.childElementCount < columns) {
			row.append(doc.createElement('td'));
		}
		while (row.childElementCount > columns) {
			row.children[columns].remove();
		}
		const [requests, throughput] = row.children;
		requests.textContent = String(count);
		throughput.id = `fit-throughput-${count}`;
		throughput.textContent = rate;
		if (mfu) {
			row.children[2].textContent = formatMfu(mfu[count]);
		}
		row.children[cost].textContent = outputCost(gpus, rate) ?? '—';
		if (energy) {
			row.children[cost + 1].textContent = energy[count]?.watts ?? '—';
			row.children[cost + 2].textContent = energy[count]?.joulesPerToken ?? '—';
		}
		index += 1;
	}
	while (body.childElementCount > index) {
		body.children[index].remove();
	}
}

function renderReplay(doc: Document, { replay }: Pick<ServingRecipe, 'replay'>) {
	const panel = element<HTMLDetailsElement>(doc, 'replay');
	const point = element<HTMLSelectElement>(doc, 'replay-point');
	panel.hidden = !replay;
	panel.open = false;
	point.onchange = null;
	if (!replay) {
		return;
	}
	element(doc, 'replay-instructions').textContent = replay.instructions;
	element(doc, 'replay-label').textContent = replay.unit;
	point.replaceChildren(
		...replay.points.map(({ concurrency }) => {
			const option = doc.createElement('option');
			option.textContent = String(concurrency);
			return option;
		})
	);
	point.disabled = replay.points.length === 1;
	const requested = sharedOption(new URLSearchParams(doc.location.search), 'replay');
	const selected = replay.points.findIndex(
		({ concurrency }) => String(concurrency) === requested
	);
	point.selectedIndex = Math.max(0, selected);
	const showPoint = () => {
		const index = point.selectedIndex;
		const { url, date, outputPerGpu } = replay.points[index];
		element<HTMLAnchorElement>(doc, 'replay-source').href = url;
		element(doc, 'replay-rate').textContent =
			` (${date}): ${formatThroughput(outputPerGpu)} output tokens/s per GPU`;
		renderCommand(doc, 'client', replayCommand(replay, index));
	};
	point.onchange = showPoint;
	showPoint();
}

function renderCustomHardware(doc: Document, recipe: ServingRecipe, edited: boolean) {
	const hardware = doc.querySelector<HTMLElement>('#custom-hardware');
	const label = hardware?.querySelector('.fixed-choice');
	if (!(hardware && label)) {
		return;
	}
	hardware.hidden = !edited;
	const historyNote = doc.querySelector<HTMLElement>('#custom-history');
	if (historyNote) {
		historyNote.hidden = !edited;
	}
	if (!edited) {
		return;
	}
	const workers = recipe.commands.length;
	const perWorker = Number(recipe.gpus) / workers;
	const machines = isDisaggregated(recipe) ? 2 : workers;
	const kind = perWorker === 8 ? 'Bare metal' : 'VM';
	const spec = `${perWorker} × MI300X · ${kind}`;
	label.textContent = machines > 1 ? `${machines} machines, each with ${spec}` : spec;
}

function selectedNode(group: HTMLElement) {
	for (const input of group.querySelectorAll('input')) {
		if (input.checked) {
			return Number(input.value);
		}
	}
	return 0;
}

function renderNodeOptions(group: HTMLElement, count: number, sharedNode?: string) {
	group.replaceChildren();
	if (count < 2) {
		return;
	}
	const doc = group.ownerDocument;
	for (let index = 0; index < count; index += 1) {
		const label = doc.createElement('label');
		const input = doc.createElement('input');
		input.type = 'radio';
		input.name = 'node';
		input.value = String(index);
		input.dataset.event = 'node';
		input.setAttribute('aria-controls', 'fit-serve');
		label.append(input, nodeLabel(index));
		group.append(label);
		input.checked = index === 0 || input.value === sharedNode;
	}
}

function renderRecipe(
	doc: Document,
	recipe: ServingRecipe,
	sharedNode?: string,
	published?: ServingRecipe
) {
	const { commands, engine, gpus } = recipe;
	const cluster = commands.length > 1;
	const { title, rate, terms, checkLabel, startLabel } = recipeSummary(recipe);
	const disaggregated = isDisaggregated(recipe);
	const billing = disaggregated ? `Per worker · Two machines required · ${terms}` : terms;
	if (published) {
		const edited = recipe !== published;
		for (const section of doc.querySelectorAll<HTMLElement>(
			'.published-setting, #published-launch, #published-commands, #published-release, #integrity, .rental, #fit-tested-launch, #fit-benchmark, #fit-validation'
		)) {
			section.hidden = edited;
		}
		renderCustomHardware(doc, recipe, edited);
		const custom = doc.querySelector<HTMLElement>('#custom-launch');
		const price = custom?.querySelector('#custom-price');
		if (custom && price) {
			custom.hidden = !edited;
			price.textContent = [`${gpus} × MI300X`, rate, billing].filter(Boolean).join(' · ');
		}
	} else {
		renderTitle(doc, title);
		element(doc, 'recipe-heading').textContent = `View ${recipeName(recipe)} launch commands`;
		element(doc, 'rate').textContent = rate;
		renderRental(doc, rate && !cluster && !disaggregated ? gpus : null, 'recipe');
		element(doc, 'terms').textContent = billing;
	}
	const note = element(doc, 'recipe-note');
	renderInstruction(note, recipe.note ?? '');
	note.hidden = !recipe.note;
	element<HTMLAnchorElement>(doc, 'source').href = recipe.source;
	const launcher = element<HTMLAnchorElement>(doc, 'launcher');
	launcher.hidden = !recipe.launcher;
	if (recipe.launcher) {
		launcher.href = recipe.launcher;
	} else {
		launcher.removeAttribute('href');
	}
	element(doc, 'trust').hidden = !recipe.trustRemoteCode || recipe === published;
	const files = element<HTMLAnchorElement>(doc, 'publisher-files');
	const url = weightFiles(recipe);
	files.hidden = !url;
	if (url) {
		files.href = url;
	} else {
		files.removeAttribute('href');
	}
	element(doc, 'recipe-gated').hidden = !presetModel(recipe.checkpoint)?.gated;
	element(doc, 'cluster').hidden = !cluster;
	element(doc, 'runtime').textContent = recipeRuntime(recipe);
	const node = element(doc, 'node');
	renderNodeOptions(node, commands.length, sharedNode);
	const showMachine = () => {
		const index = selectedNode(node);
		if (published) {
			element(doc, 'serve').parentElement?.setAttribute('id', `start-${index}`);
		}
		element(doc, 'serve-label').textContent = cluster
			? `${nodeLabel(index)} · ${startLabel}`
			: startLabel;
		renderCommand(doc, 'serve', commands[index], engine);
		renderCloudInit(
			doc,
			recipe.example && recipeCloudInitPath(recipe.example, index),
			recipe.checkpoint,
			gpus,
			recipe.trustRemoteCode ? REMOTE_CODE_START : undefined,
			cluster ? index : undefined
		);
	};
	node.onchange = showMachine;
	showMachine();
	renderRecipeCheck(doc, recipe, checkLabel, disaggregated);
	renderReplay(doc, recipe);
}

function renderRecipeCheck(
	doc: Document,
	recipe: ServingRecipe,
	checkLabel: string,
	disaggregated: boolean
) {
	element(doc, 'verify-label').textContent = disaggregated
		? 'Check from the router host'
		: checkLabel;
	element(doc, 'router-setup').hidden = !recipe.routerCommand;
	if (recipe.routerCommand) {
		const router = disaggregated ? 'SGLang Router' : 'vLLM Router';
		element(doc, 'sglang-router').hidden = !disaggregated;
		element(doc, 'vllm-router').hidden = disaggregated;
		element(doc, 'router-label').textContent = `Start ${router}`;
		renderCommand(doc, 'router', recipe.routerCommand, router);
	}
	renderCommand(doc, 'verify', recipe.checkCommand, 'curl');
}

function showSample(doc: Document, sample: HTMLElement, worldflow: boolean) {
	const video = sample.querySelector('video');
	if (worldflow) {
		if (video && !video.hasAttribute('poster')) {
			video.poster = WORLDFLOW_POSTER;
		}
		element<HTMLDetailsElement>(doc, 'cloud-init').open = true;
	} else if (!sample.hidden) {
		video?.pause();
		element<HTMLDetailsElement>(doc, 'cloud-init').open = false;
	}
	sample.hidden = !worldflow;
}

function checkpointSource(checkpoint: string, model?: Selection) {
	if (model && 'modelScopeRevision' in model && model.modelScopeRevision) {
		return `https://modelscope.cn/models/${checkpoint}/files?Revision=${model.modelScopeRevision}`;
	}
	if (model && 'weightBytes' in model) {
		return (
			ggufVariant(checkpoint)?.source ?? `${checkpointUrl(checkpoint)}/tree/${model.revision}`
		);
	}
	return checkpointUrl(checkpoint);
}

function showCheckpoint(doc: Document, model?: Selection, blockedId?: string) {
	const checkpoint = model && 'commands' in model ? model.checkpoint : (model?.id ?? blockedId);
	const worldflow = checkpoint === WORLDFLOW_MODEL;
	const id = checkpoint?.toLowerCase();
	for (const notice of doc.querySelectorAll<HTMLElement>('[data-fit-license]')) {
		notice.hidden = notice.dataset.fitLicense !== id;
	}
	const display = checkpoint && checkpointLabel(checkpoint);
	showSample(doc, element(doc, 'sample'), worldflow);
	const hideOmp =
		!!blockedId ||
		!!(model && 'commands' in model && (model.manualOnly || model.port === null));
	element(doc, 'cloud-omp-option').hidden = hideOmp;
	if (hideOmp) {
		element<HTMLInputElement>(doc, 'cloud-omp').checked = false;
	}
	const name = doc.querySelector<HTMLElement>('#fit-name');
	if (name) {
		name.textContent = display ?? '';
		if (checkpoint && display) {
			const link = doc.createElement('a');
			link.href = checkpointSource(checkpoint, model);
			renderLink(name, link);
		} else {
			renderLink(name);
		}
	}
}

function clearRecipeCommands(doc: Document, node: HTMLElement, recipe: ServingRecipe) {
	node.onchange = null;
	renderCommand(doc, 'serve', '');
	renderCommand(doc, 'verify', '');
	if (recipe.routerCommand) {
		renderCommand(doc, 'router', '');
	}
	if (recipe.replay) {
		renderReplay(doc, {});
		renderCommand(doc, 'client', '');
	}
}

function setupSizing(doc: Document, workload: HTMLElement, settings: HTMLElement) {
	const sizing = element<HTMLDetailsElement>(doc, 'sizing');
	const toggle = element(doc, 'sizing-toggle');
	return (adjustable: boolean, changed: boolean, shared: boolean) => {
		const moved = adjustable !== (workload.parentElement === sizing);
		if (moved && adjustable) {
			toggle.after(workload);
		} else if (moved) {
			settings.after(workload);
		}
		if (changed || moved) {
			toggle.hidden = !adjustable;
			sizing.open = !adjustable || shared;
		}
	};
}

function renderWorkload(doc: Document, recipe: ServingRecipe, context: string, sequences: string) {
	const fit = recipeMemory(recipe, Number(context), Number(sequences));
	element(doc, 'memory-summary').textContent = memorySummary(recipe, fit);
	if (fit) {
		renderMemory(doc, fit);
	}
}

function setupPublished(calculator: HTMLElement, site: Window, published: ServingRecipe) {
	const doc = calculator.ownerDocument;
	const node = element(doc, 'node');
	const replay = element<HTMLSelectElement>(doc, 'replay-point');
	const cloud = element<HTMLDetailsElement>(doc, 'cloud-init');
	const omp = element<HTMLInputElement>(doc, 'cloud-omp');
	initializeFitAnalytics(calculator, site).recipe(calculator.dataset.selection);
	const updateLink = (key: string, value: string | number | false) => {
		const url = new URL(site.location.href);
		setOption(url.searchParams, key, value);
		if (key === 'node' && url.hash.startsWith('#start-')) {
			url.hash = `start-${value || 0}`;
		}
		replaceLink(site, url);
	};
	const saveNode = () => updateLink('node', selectedNode(node) || false);
	let active = published;
	let recalculate: (() => void) | undefined;
	const render = (recipe: ServingRecipe) => {
		const changed = active.distributed?.attentionGroups !== recipe.distributed?.attentionGroups;
		active = recipe;
		if (changed) {
			recalculate?.();
		}
		const query = new URLSearchParams(site.location.search);
		const anchor = START_ANCHOR.exec(site.location.hash)?.groups?.node;
		const rank = anchor ?? sharedOption(query, 'node');
		element(doc, 'node-picker').hidden = recipe.commands.length <= 1;
		const hideOmp = !!recipe.manualOnly || recipe.port === null;
		element(doc, 'cloud-omp-option').hidden = hideOmp;
		omp.checked = !hideOmp && sharedOption(query, 'omp') === '1';
		renderRecipe(doc, recipe, rank, published);
		// A tab change drops the command anchor, not the selected machine.
		if (anchor !== undefined) {
			saveNode();
		}
		renderTools(doc, recipeTools(recipe));
		if (cloud.hidden) {
			omp.checked = false;
			updateLink('omp', false);
		}
	};
	const configure =
		doc.querySelector('#fit-sglang-options') && setupSglangPlayground(doc, site, null, render);
	const restoreLaunch = () => render(configure?.(published, true) ?? published);
	restoreLaunch();
	site.addEventListener('popstate', restoreLaunch);
	cloud.removeAttribute('inert');
	if (published.checkpoint === WORLDFLOW_MODEL) {
		cloud.open = true;
	}
	omp.addEventListener('change', () => updateLink('omp', omp.checked && 1));
	node.addEventListener('change', saveNode);
	replay.addEventListener('change', () =>
		updateLink('replay', replay.selectedIndex > 0 && replay.value)
	);
	const layout = published.memory?.layout;
	if (layout) {
		const context = element<HTMLSelectElement>(doc, 'context');
		const sequences = element<HTMLInputElement>(doc, 'sequences');
		const calculate = () => {
			element(doc, 'count').textContent = sequences.value;
			renderWorkload(doc, active, context.value, sequences.value);
		};
		recalculate = calculate;
		const restoreWorkload = () => {
			const params = new URLSearchParams(site.location.search);
			const size = sharedOption(params, 'context');
			context.value =
				size && Array.from(context.options).some((option) => option.value === size)
					? size
					: String(Math.min(DEFAULT_CONTEXT, layout.maxContext));
			const count = sharedOption(params, 'sequences');
			sequences.value =
				count &&
				String(Number(count)) === count &&
				positiveInteger(Number(count)) &&
				Number(count) <= MAX_SEQUENCES
					? count
					: String(DEFAULT_SEQUENCES);
			calculate();
		};
		restoreWorkload();
		site.addEventListener('popstate', restoreWorkload);
		context.addEventListener('input', () => {
			calculate();
			updateLink(
				'context',
				Number(context.value) !== Math.min(DEFAULT_CONTEXT, layout.maxContext) &&
					context.value
			);
		});
		sequences.addEventListener('input', () => {
			calculate();
			updateLink(
				'sequences',
				Number(sequences.value) !== DEFAULT_SEQUENCES && sequences.value
			);
		});
	}
	const disclosures = new AbortController();
	rememberSections(calculator, disclosures.signal);
	for (const section of doc.querySelectorAll<HTMLDetailsElement>(
		'.model-controls details[id^="fit-"]'
	)) {
		rememberDisclosure(section, section.id.slice(4), disclosures.signal, section.open);
	}
}

export function initializeModelFit(doc: Document) {
	const calculator = doc.querySelector<HTMLElement>('[data-fit-calculator]');
	const site = doc.defaultView;
	if (!(calculator && site) || calculator.dataset.ready) {
		return;
	}
	for (const trigger of doc.querySelectorAll<HTMLButtonElement>(
		':is([data-fit-calculator], .model-controls) button[popovertarget]'
	)) {
		const target = trigger.getAttribute('popovertarget');
		const hint = target && doc.querySelector<HTMLElement>(`#${target}`);
		if (hint) {
			setupHint(trigger, hint);
		}
	}
	if (calculator.dataset.recipe) {
		setupPublished(calculator, site, JSON.parse(calculator.dataset.recipe));
		calculator.dataset.ready = 'true';
		return;
	}
	const context = element<HTMLSelectElement>(doc, 'context');
	const sequences = element<HTMLInputElement>(doc, 'sequences');
	const fp8 = element<HTMLInputElement>(doc, 'fp8');
	const sglang = element<HTMLInputElement>(doc, 'sglang');
	const omp = element<HTMLInputElement>(doc, 'cloud-omp');
	const node = element(doc, 'node');
	const replayPoint = element<HTMLSelectElement>(doc, 'replay-point');
	const settingsPanel = element(doc, 'settings');
	const workload = element(doc, 'workload');
	const recipePanel = element<HTMLDetailsElement>(doc, 'recipe');
	const showSizing = setupSizing(doc, workload, settingsPanel);
	const result = element(doc, 'result');
	const cloudInit = element(doc, 'cloud-init');
	const params = new URLSearchParams(site.location.search);
	omp.checked = sharedOption(params, 'omp') === '1';
	context.value = String(DEFAULT_CONTEXT);
	const updateOptions = setupModelOptions(doc);
	const analytics = initializeFitAnalytics(calculator, site);
	const wait = doc.querySelector<HTMLElement>('#fit-wait');
	let selected: FitModel | undefined;
	let recipe: ServingRecipe | undefined;
	let latest: { fit: FitEstimate; engine: FitSettings['engine'] } | undefined;
	const saveSettings = () => {
		const url = new URL(site.location.href);
		const query = url.searchParams;
		const sizing = !workload.hidden;
		const editable = !(settingsPanel.hidden || selected?.checkpoint);
		const cloud = !(result.hidden || cloudInit.hidden);
		const layout = selected ?? recipe?.memory?.layout;
		const defaultContext = Math.min(DEFAULT_CONTEXT, layout?.maxContext ?? DEFAULT_CONTEXT);
		setOption(query, 'engine', editable && sglang.checked && 'sglang');
		setOption(query, 'precision', editable && fp8.checked && 'fp8');
		setOption(
			query,
			'context',
			sizing && Number(context.value) !== defaultContext && context.value
		);
		setOption(
			query,
			'sequences',
			sizing && Number(sequences.value) !== DEFAULT_SEQUENCES && sequences.value
		);
		setOption(query, 'node', (!recipePanel.hidden && selectedNode(node)) || false);
		setOption(
			query,
			'replay',
			!!recipe?.replay && replayPoint.selectedIndex > 0 && replayPoint.value
		);
		setOption(query, 'omp', cloud && omp.checked && 1);
		replaceLink(site, url);
	};
	omp.addEventListener('change', saveSettings);
	node.addEventListener('change', saveSettings);
	replayPoint.addEventListener('change', saveSettings);
	const recordResult = (selectedEngine = false) => {
		if (latest) {
			analytics.result(latest.fit, latest.engine, selectedEngine);
		}
	};
	const render = () => {
		latest = undefined;
		element(doc, 'count').textContent = sequences.value;
		result.hidden = !(selected || recipe);
		if (wait) {
			wait.hidden = !result.hidden;
		}
		if (recipe) {
			renderWorkload(doc, recipe, context.value, sequences.value);
			return;
		}
		if (!selected) {
			renderRental(doc, null);
			element(doc, 'actions').hidden = true;
			element(doc, 'launch').hidden = true;
			renderCommand(doc, 'command', '');
			renderCommand(doc, 'check', '');
			renderCloudInit(doc, undefined, '', null);
			return;
		}
		const { checkpoint } = selected;
		const useSglang = checkpoint ? !!checkpoint.sglang : sglang.checked;
		const useFp8 = checkpoint ? !!checkpoint.sglang : fp8.checked;
		const settings: FitSettings = {
			engine: useSglang ? 'sglang' : 'vllm',
			precision: useFp8 ? 'fp8' : 'bf16',
			context: Number(context.value),
			sequences: Number(sequences.value),
		};
		latest = { fit: renderResult(doc, selected, settings), engine: settings.engine };
	};
	const restoreEstimate = (model?: Pick<FitModel, 'maxContext'>) => {
		const query = new URLSearchParams(site.location.search);
		const size = sharedOption(query, 'context');
		if (model) {
			// A private checkpoint's context limit is known only after manual submission.
			updateContextOptions(context, model, size);
		} else if (sharedOption(query, 'model') === CUSTOM_MODEL.id && !query.has('recipe')) {
			for (const option of context.options) {
				if (option.value === size) {
					context.value = size;
					break;
				}
			}
		} else {
			return;
		}
		const count = sharedOption(query, 'sequences');
		const requests = Number(count);
		if (count === String(requests) && positiveInteger(requests) && requests <= MAX_SEQUENCES) {
			sequences.value = count;
		}
		if (recipe) {
			return;
		}
		if (sharedOption(query, 'engine') === 'sglang') {
			sglang.checked = true;
		}
		if (sharedOption(query, 'precision') === 'fp8') {
			fp8.checked = true;
		}
	};
	const showRecipe = (model: ServingRecipe) => {
		const sharedNode =
			model.commands.length > 1
				? sharedOption(new URLSearchParams(site.location.search), 'node')
				: undefined;
		renderRecipe(doc, model, sharedNode);
		renderRecipeMemory(doc, model);
		if (model.memory?.layout) {
			restoreEstimate(model.memory.layout);
		}
		render();
	};
	const setRecipe = (next?: ServingRecipe) => {
		if (!next && recipe) {
			clearRecipeCommands(doc, node, recipe);
		}
		const changed = recipe?.source !== next?.source;
		if (changed) {
			recipePanel.open = false;
		}
		recipe = next;
		const adjustable = !!recipe?.memory?.layout;
		const query = adjustable && new URLSearchParams(site.location.search);
		showSizing(adjustable, changed, query && (query.has('context') || query.has('sequences')));
		recipePanel.hidden = !recipe;
		element(doc, 'recipe-instructions').hidden = !recipe;
		element(doc, 'node-picker').hidden = !recipe || recipe.commands.length <= 1;
		element(doc, 'recipe-memory').hidden = !recipe || (recipe.port === null && !recipe.memory);
		element(doc, 'model-notes').hidden = !!recipe;
	};
	const showWeights = (model: WeightSummary) => {
		latest = undefined;
		result.hidden = false;
		if (wait) {
			wait.hidden = true;
		}
		renderWeightsOnly(doc, model);
	};
	setupSelection(calculator, site, analytics, (model, selection) => {
		if (model && selection) {
			analytics.select(selection);
		}
		const isRecipe = !!model && 'commands' in model;
		showCheckpoint(doc, model);
		const weightsOnly = !!model && 'weightBytes' in model;
		const fixed = isRecipe || weightsOnly;
		setRecipe(isRecipe ? model : undefined);
		workload.hidden = fixed && !recipe?.memory?.layout;
		element(doc, 'memory').hidden = workload.hidden;
		element(doc, 'weights-only').hidden = !weightsOnly;
		settingsPanel.hidden = fixed;
		element(doc, 'estimate').hidden = fixed;
		selected = fixed ? undefined : model;
		const demo = element<HTMLAnchorElement>(doc, 'demo');
		demo.href = demoPath(selected?.id);
		demo.hidden = !selected;
		if (fixed) {
			element(doc, 'actions').hidden = true;
			if (isRecipe) {
				showRecipe(model);
			} else {
				showWeights(model);
			}
			saveSettings();
			return;
		}
		updateOptions(model);
		restoreEstimate(model);
		render();
		if (model) {
			saveSettings();
		}
		// Don't count the initial render as a user selection.
		if (selection) {
			recordResult();
		}
	});
	if (calculator.dataset.fitPlacement === 'model') {
		site.addEventListener('popstate', () => {
			if (!(selected || recipe)) {
				return;
			}
			const query = new URLSearchParams(site.location.search);
			omp.checked = sharedOption(query, 'omp') === '1';
			const layout = selected ?? recipe?.memory?.layout;
			context.value = String(
				Math.min(DEFAULT_CONTEXT, layout?.maxContext ?? DEFAULT_CONTEXT)
			);
			sequences.value = String(DEFAULT_SEQUENCES);
			if (recipe) {
				showRecipe(recipe);
			} else {
				element<HTMLInputElement>(doc, 'vllm').checked = true;
				element<HTMLInputElement>(doc, 'bf16').checked = true;
				restoreEstimate(selected);
				render();
			}
		});
	}
	const fields = [sglang, element(doc, 'vllm'), fp8, element(doc, 'bf16'), context, sequences];
	const update = () => {
		render();
		saveSettings();
	};
	for (const field of fields) {
		field.addEventListener('input', update);
		// Range inputs render continuously. Only count the committed setting.
		field.addEventListener('change', () =>
			recordResult(field === sglang || field.id === 'fit-vllm')
		);
	}
	cloudInit.removeAttribute('inert');
	calculator.dataset.ready = 'true';
	calculator.removeAttribute('inert');
}
