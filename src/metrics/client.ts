import { consoleUrl, origin } from '@/site.ts';
import { measureGoogle, stopGoogle } from './google.ts';
import type { Interaction, Metric } from './protocol.ts';
import {
	actionFor,
	controls,
	copyOptions,
	demoAction,
	endpoint,
	filterOptions,
	hasFitTools,
	pageMarks,
	pageType,
	publicId,
	visitId,
} from './protocol.ts';

const visitKey = 'hotaisle:recipes-visit';
type Recorder = (event: Interaction) => string | undefined;
const handlers = new WeakMap<Document, Recorder>();
const consoleLink = /^https:\/\/console\.hotaisle\.app\/(?:\?gpus=(?<gpu>[1248]))?$/u;
const fitIds: Record<string, string> = {
	'fit-command-copy': 'copy-command',
	'fit-serve-copy': 'copy-command',
	'fit-tested-serve-copy': 'copy-command',
	'fit-router-copy': 'copy-command',
	'fit-cloud-copy': 'copy-cloud',
	'fit-cloud-download': 'download',
	'fit-cloud-view': 'cloud-init',
	'fit-prompt-copy': 'copy-prompt',
	'fit-sglang': 'engine',
	'fit-vllm': 'engine',
	'fit-fp8': 'precision',
	'fit-bf16': 'precision',
	'fit-model': 'model',
	'fit-repo': 'search',
	'fit-precision': 'precision',
	'fit-context': 'context',
	'fit-sequences': 'sequences',
	'fit-node': 'node',
	'fit-replay-point': 'replay',
	'fit-cloud-omp': 'omp',
	'fit-quick-start': 'quick-start',
	'fit-console': 'console',
	'fit-rent-link': 'console',
};

type Site = Window & typeof globalThis;
function canMeasure(site: Site) {
	try {
		const nav = site.navigator as Navigator & { globalPrivacyControl?: boolean };
		if (
			nav.globalPrivacyControl ||
			nav.doNotTrack === '1' ||
			nav.webdriver ||
			site.localStorage.getItem('hotaisle:analytics') === 'denied'
		) {
			stopGoogle(site);
			site.sessionStorage.removeItem(visitKey);
			return false;
		}
		return true;
	} catch {
		return false;
	}
}

function post(site: Site, metric: Metric) {
	measureGoogle(site, metric);
	const init: RequestInit = {
		method: 'POST',
		mode: 'cors',
		credentials: 'omit',
		referrerPolicy: 'no-referrer',
		redirect: 'error',
		priority: 'low',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(metric),
	};
	// Handoffs must be queued before Console can observe an arrival. Only defer
	// unlinked interactions, never sendBeacon (which includes credentials).
	const deferred = site as Site & {
		fetchLater?: (url: string, init: RequestInit & { activateAfter: number }) => unknown;
	};
	if (!metric.visit && deferred.fetchLater) {
		try {
			deferred.fetchLater(endpoint, { ...init, activateAfter: 500 });
			return;
		} catch {
			// The browser's deferred-request quota can be exhausted.
		}
	}
	void site.fetch(endpoint, { ...init, keepalive: true }).catch(() => undefined);
}

function sessionVisit(site: Site, metric: Metric) {
	const stored = site.sessionStorage.getItem(visitKey);
	if (stored && visitId.test(stored)) {
		return stored;
	}
	const visit = site.crypto.randomUUID().replaceAll('-', '');
	site.sessionStorage.setItem(visitKey, visit);
	if (metric.type === 'view') {
		metric.visit = visit;
	}
	return visit;
}

function markPage(metric: Metric, counted: Set<string>) {
	const marks = pageMarks(metric);
	const repeated = marks.filter((mark) => counted.has(mark));
	if (repeated.length) {
		metric.counted = repeated.join(',');
	}
	for (const mark of marks) {
		counted.add(mark);
	}
}

function recorder(site: Site, page: string) {
	const actions = new Set<string>();
	const counted = new Set<string>();
	let active: string | undefined;

	function attachVisit(metric: Metric) {
		const demo = demoAction(metric);
		const action = demo ?? actionFor(metric);
		if (!action && metric.type !== 'view') {
			return;
		}
		const visit = sessionVisit(site, metric);
		if (active !== visit) {
			actions.clear();
			active = visit;
		}
		if (action && !actions.has(action)) {
			metric.visit = visit;
			if (!(demo || actions.has('started'))) {
				metric.start = '1';
				actions.add('started');
			}
			actions.add(action);
			markPage(metric, counted);
		}
		return visit;
	}

	return (event: Interaction) => {
		if (!canMeasure(site)) {
			return;
		}
		try {
			const metric: Metric = { page, ...event };
			if (event.type === 'impression') {
				if (counted.has('rent_view')) {
					return;
				}
				counted.add('rent_view');
			}
			const visit = attachVisit(metric);
			post(site, metric);
			return visit;
		} catch {
			// Unavailable storage or a blocked network must not change the original action.
		}
	};
}

function control(element: Element, fallback: string) {
	const id = element.getAttribute('data-event');
	if (id && controls.includes(id)) {
		return id;
	}
	if (Object.hasOwn(fitIds, element.id)) {
		return fitIds[element.id];
	}
	if (element.hasAttribute('data-copy-command-button')) {
		return 'copy';
	}
	return fallback;
}

function copyOption(element: Element, id: string) {
	const option = element.getAttribute('data-copy');
	return option && Object.hasOwn(copyOptions, id) && copyOptions[id].includes(option)
		? { option }
		: {};
}

function context(element: Element) {
	// Imported repositories have no public model or selection dimensions.
	if (element.ownerDocument.location.pathname === '/import') {
		return {};
	}
	const selection = element.closest('[data-selection]')?.getAttribute('data-selection');
	const model = element.closest('[data-model]')?.getAttribute('data-model');
	return {
		...(selection && publicId.test(selection) && { selection }),
		...(model && publicId.test(model) && { model }),
	};
}

function localDestination(path: string, page: string) {
	if (
		path === '/api/model-fit/cloud-init.yaml' ||
		(path.endsWith('.yaml') && pageType(path.slice(0, -5)) === 'demo')
	) {
		return 'cloud-init';
	}
	return path !== page && pageType(path) ? path : 'local';
}

function destination(link: HTMLAnchorElement, metric: Interaction, page: string) {
	const match = !link.hasAttribute('download') && consoleLink.exec(link.href);
	if (match) {
		if (match.groups?.gpu) {
			metric.gpu = match.groups.gpu;
			if (hasFitTools(page) && link.dataset.resultType === 'estimate') {
				metric.estimate = '1';
			}
		}
		return 'console';
	}
	if (link.origin === origin) {
		return localDestination(link.pathname, page);
	}
	if (link.origin === 'https://github.com') {
		return 'github';
	}
	if (link.origin === 'https://hotaisle.xyz') {
		return link.pathname === '/quick-start' ? 'quick-start' : 'website';
	}
	return 'external';
}

// Let the browser perform the original activation, including Ctrl/Cmd, Shift
// and middle clicks. Restore the public link after the native default action.
function handoff(site: Site, link: HTMLAnchorElement, visit: string) {
	const original = link.getAttribute('href') ?? link.href;
	const tagged = `${consoleUrl}${link.search}#via=${visit}`;
	link.href = tagged;
	site.setTimeout(() => {
		if (link.href === tagged) {
			link.setAttribute('href', original);
		}
	}, 0);
}

function observeOffer(site: Site, record: Recorder) {
	const doc = site.document;
	const link = doc.querySelector<HTMLAnchorElement>(
		`#fit-rent-link, a[href^="${consoleUrl}?gpus="]`
	);
	if (!link || typeof site.IntersectionObserver !== 'function') {
		return;
	}
	let visible = false;
	const check = () => {
		if (!visible || doc.hidden || !consoleLink.exec(link.href)?.groups?.gpu) {
			return;
		}
		observer.disconnect();
		doc.removeEventListener('visibilitychange', check);
		const metric: Interaction = { type: 'impression', id: 'console', ...context(link) };
		metric.target = destination(link, metric, site.location.pathname);
		record(metric);
	};
	const observer = new site.IntersectionObserver(
		(entries) => {
			const entry = entries.at(-1);
			visible = !!entry?.isIntersecting && entry.intersectionRatio >= 0.5;
			check();
		},
		{ threshold: 0.5 }
	);
	doc.addEventListener('visibilitychange', check);
	observer.observe(link);
}

function activatedElement(site: Site, event: MouseEvent) {
	if (
		event.defaultPrevented ||
		(event.type === 'auxclick' ? event.button !== 1 : event.button !== 0) ||
		!(event.target instanceof site.Element)
	) {
		return;
	}
	const element = event.target.closest(
		'a[href], button, summary, [role="button"], input[type="submit"], input[type="button"]'
	);
	if (
		!element ||
		element.id === 'privacy-toggle' ||
		element.closest('[hidden], [inert], :disabled, [aria-disabled="true"]')
	) {
		return;
	}
	return element;
}

function activationMetric(
	event: MouseEvent,
	element: Element,
	link: HTMLAnchorElement | null,
	page: string
) {
	const details = element.matches('summary') ? element.closest('details') : null;
	const fallback = link ? 'link' : 'button';
	const id = control(element, details ? control(details, 'details') : fallback);
	const metric: Interaction = {
		type: 'click',
		id,
		...context(element),
		...copyOption(element, id),
	};
	if (details) {
		metric.type = details.open ? 'collapse' : 'expand';
	}
	if (event.button === 1) {
		metric.modified = 'middle';
	} else if (event.altKey || event.shiftKey || event.ctrlKey || event.metaKey) {
		metric.modified = 'modifier';
	}
	if (link) {
		metric.target = event.altKey ? 'external' : destination(link, metric, page);
	}
	return metric;
}

function filterValue(site: Site, target: HTMLInputElement | HTMLSelectElement) {
	if (target instanceof site.HTMLInputElement && target.type === 'checkbox') {
		return target.checked ? 'on' : 'off';
	}
	return target.value.toLowerCase() || 'all';
}

export function initializeMetrics(doc: Document = document) {
	const site = doc.defaultView;
	if (!site || handlers.has(doc) || site.location.origin !== origin || !canMeasure(site)) {
		return;
	}
	const page = site.location.pathname;
	if (page.startsWith('/models/')) {
		// Don't send a plausible-looking path from a mistyped deep link or 404.
		const canonical = doc.querySelector<HTMLLinkElement>('link[rel="canonical"]');
		const model = doc.querySelector<HTMLElement>('article[data-model]')?.dataset.model;
		if (canonical?.href !== origin + page && !(model && page === `/models/${model}`)) {
			return;
		}
	}
	const viewId = pageType(page);
	if (!viewId) {
		return;
	}
	const record = recorder(site, page);
	handlers.set(doc, record);
	const view = () => {
		if (doc.hidden) {
			return;
		}
		doc.removeEventListener('visibilitychange', view);
		record({ type: 'view', id: viewId });
	};
	if (doc.hidden) {
		doc.addEventListener('visibilitychange', view);
	} else {
		view();
	}
	site.addEventListener('storage', (event) => {
		if (event.key === 'hotaisle:analytics' || event.key === null) {
			canMeasure(site);
		}
	});
	doc.addEventListener('hotaisle:privacy', () => canMeasure(site));

	const click = (event: MouseEvent) => {
		const element = activatedElement(site, event);
		if (!element) {
			return;
		}
		const link = element instanceof site.HTMLAnchorElement ? element : null;
		if (!link && event.type === 'auxclick') {
			return;
		}
		// Comparison replaces a model alias with its canonical path without loading a new page.
		const metric = activationMetric(event, element, link, site.location.pathname);
		const visit = record(metric);
		if (visit && link && metric.target === 'console') {
			handoff(site, link, visit);
		}
	};
	doc.addEventListener('click', click, true);
	doc.addEventListener('auxclick', click, true);
	doc.addEventListener(
		'change',
		({ target }) => {
			if (!(target instanceof site.Element && target.matches('input, select, textarea'))) {
				return;
			}
			const id = control(target, target.localName);
			const metric: Interaction = { type: 'change', id, ...context(target) };
			if (
				Object.hasOwn(filterOptions, id) &&
				(target instanceof site.HTMLSelectElement ||
					(target instanceof site.HTMLInputElement &&
						['checkbox', 'radio'].includes(target.type)))
			) {
				const option = filterValue(site, target);
				if (filterOptions[id].includes(option)) {
					metric.option = option;
				}
			}
			record(metric);
		},
		true
	);
	doc.addEventListener('copy', () => record({ type: 'copy', id: 'copy' }), true);
	doc.addEventListener(
		'hotaisle:command-copied',
		({ target }) => {
			if (!(target instanceof site.Element)) {
				return;
			}
			const id = control(target, 'copy');
			record({ type: 'copy', id, ...context(target), ...copyOption(target, id) });
		},
		true
	);
	try {
		observeOffer(site, record);
	} catch {
		// Extensions can block intersection tracking without disabling clicks.
	}
}

export function fitRecorder(doc: Document) {
	initializeMetrics(doc);
	return hasFitTools(doc.location.pathname) ? handlers.get(doc) : undefined;
}
