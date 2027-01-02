import { elementById, requiredElement } from '@/interface/dom.ts';
import { localizeTimelines } from '@/lib/timeline.ts';
import { initializeMetrics } from '@/metrics/client.ts';
import { showCopyFeedback } from '@/scripts/copy-command.ts';
import { LAUNCH_FIELDS } from '@/scripts/fit-url.ts';

if (
	(location.pathname === '/' || location.pathname.startsWith('/models/')) &&
	location.hash.startsWith('#model=')
) {
	location.replace(`/import${location.search}${location.hash}`);
} else if (
	location.pathname === '/' &&
	(location.hash === '#serving-recipes' || location.hash.startsWith('#fit-'))
) {
	location.replace(`/import${location.search}`);
}
initializeMetrics();
localizeTimelines(document);

const buildButton = requiredElement<HTMLButtonElement>(document, '#build-history');
const built = requiredElement<HTMLTimeElement>(buildButton, 'time');
built.textContent = new Intl.DateTimeFormat(undefined, {
	month: 'short',
	day: 'numeric',
	year: 'numeric',
	hour: 'numeric',
	minute: '2-digit',
	timeZoneName: 'short',
}).format(new Date(built.dateTime));
if (!('commandForElement' in HTMLButtonElement.prototype)) {
	buildButton.addEventListener('click', () => {
		requiredElement<HTMLDialogElement>(document, '#changes').showModal();
	});
}

// Text inputs and script-focused hash targets can match :focus-visible even after a click.
const root = document.documentElement;
document.addEventListener(
	'pointerdown',
	() => {
		root.dataset.focus = 'pointer';
	},
	true
);
document.addEventListener(
	'keydown',
	(event) => {
		if (event.altKey || event.ctrlKey || event.metaKey) {
			return;
		}
		if (
			event.key === 'Tab' ||
			!(
				event.target instanceof HTMLInputElement ||
				event.target instanceof HTMLTextAreaElement
			)
		) {
			root.dataset.focus = 'keyboard';
		}
	},
	true
);

const publicValue = /^[a-z0-9_-]{1,32}$/u;

function permalink() {
	// Share the public view, not tracking parameters or other values from the address bar.
	const url = new URL(location.href);
	const options = url.searchParams;
	const publicSettings = new URLSearchParams();
	const active = document
		.querySelector('[data-tabs="view"] [aria-selected=true]')
		?.getAttribute('aria-controls');
	if (active) {
		publicSettings.set('tab', active);
	}
	const prompt = document
		.querySelector('#details [data-tabs="prompt"] [aria-selected=true]')
		?.getAttribute('aria-controls');
	if (
		active === 'details' &&
		prompt &&
		prompt !== 'prompt-all' &&
		!document.querySelector<HTMLElement>('#published-launch')?.hidden
	) {
		publicSettings.set('prompt', prompt.slice('prompt-'.length));
	}
	if (document.querySelector('#compare:not([hidden])')) {
		publicSettings.set('compare', '1');
	}
	const filter = document.querySelector<HTMLSelectElement>('#fit-history-filter');
	if (filter && filter.selectedIndex > 0) {
		publicSettings.set('historyFilter', filter.value);
	}
	const disclosures = new Set(
		Array.from(
			document.querySelectorAll<HTMLElement>('details[data-disclosure]'),
			(d) => d.dataset.disclosure
		)
	);
	for (const key of ['open', 'closed']) {
		for (const value of options.getAll(key)) {
			if (disclosures.has(value)) {
				publicSettings.append(key, value);
			}
		}
	}
	if (document.querySelector('.detail[data-model]')) {
		for (const key of [
			'engine',
			'precision',
			'context',
			'sequences',
			'node',
			'replay',
			'omp',
			'strategy',
			...LAUNCH_FIELDS,
			'historyPage',
		]) {
			const values = options.getAll(key);
			if (values.length === 1 && publicValue.test(values[0])) {
				publicSettings.set(key, values[0]);
			}
		}
	}
	url.search = publicSettings.toString();
	return url.href;
}

document.addEventListener('click', async (event) => {
	const button =
		event.target instanceof Element &&
		event.target.closest<HTMLButtonElement>('button[data-copy]');
	if (!button) {
		return;
	}
	const id = button.dataset.copy;
	const source = id === 'permalink' ? null : elementById(id);
	const text = id === 'permalink' ? permalink() : source?.textContent;
	if (!text) {
		return;
	}
	try {
		await navigator.clipboard.writeText(text);
		button.dispatchEvent(new CustomEvent('hotaisle:command-copied', { bubbles: true }));
		showCopyFeedback(button, 'success');
	} catch {
		if (source) {
			const range = document.createRange();
			range.selectNodeContents(source);
			const selection = window.getSelection();
			selection?.removeAllRanges();
			selection?.addRange(range);
		}
		showCopyFeedback(button, 'error');
	}
});
