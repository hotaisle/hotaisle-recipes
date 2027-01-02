import { elementById, requiredAttribute } from '@/interface/dom.ts';
import { element } from '@/scripts/fit-element.ts';
import { rememberDisclosure, replaceLink, setOption, sharedOption } from '@/scripts/fit-url.ts';
import { setupTabs } from '@/scripts/tabs.ts';

const model = document.querySelector<HTMLElement>('.detail[data-model]')?.dataset.selection;
const configurations = document.querySelectorAll<HTMLAnchorElement>(
	'.configurator a:is([href^="/models/"],[href^="/training/"])'
);
const comparison = document.querySelector<HTMLElement>('#compare');
const runs = document.querySelector<HTMLElement>('#history .timeline');
const open = document.querySelector<HTMLAnchorElement>(
	'#history > .heading-row [data-event="compare"]'
);
const back = document.querySelector<HTMLAnchorElement>(
	'#history > .heading-row [data-event="history"]'
);
let comparisonStarted = false;

async function loadComparison(panel: HTMLElement, id: string, returnLink: HTMLElement) {
	const status = element(document, 'history-status');
	status.textContent = 'Loading measurements…';
	try {
		const { setupHistoryMeasurements } = await import('@/scripts/fit-history.ts');
		const measurements = setupHistoryMeasurements(document, window, returnLink);
		measurements.select({
			id,
			checkpoint: requiredAttribute(panel, 'data-checkpoint'),
			testedVersion: panel.dataset.version,
			hasTestedLauncher: panel.dataset.testedLauncher === 'true',
		});
		await measurements.load();
	} catch (error) {
		status.textContent = 'Could not open measurements. Reload the page to try again.';
		console.error(error);
	}
}

function showComparison(comparing: boolean) {
	if (!(model && comparison && runs && open && back)) {
		return;
	}
	back.hidden = !comparing;
	comparison.hidden = !comparing;
	open.hidden = comparing;
	runs.hidden = comparing;
	if (comparing && !comparisonStarted) {
		comparisonStarted = true;
		void loadComparison(comparison, model, back);
	}
}

function navigate(
	view: string,
	{
		compare,
		prompt,
		replace,
		hash = '',
	}: {
		compare?: boolean;
		prompt?: string;
		replace?: boolean;
		hash?: string;
	}
) {
	const url = new URL(location.href);
	url.hash = hash;
	url.searchParams.set('tab', view);
	setOption(url.searchParams, 'compare', compare ? 1 : false);
	if (prompt) {
		setOption(
			url.searchParams,
			'prompt',
			prompt !== 'prompt-all' && prompt.slice('prompt-'.length)
		);
	}
	if (url.href !== location.href) {
		if (replace) {
			replaceLink(window, url);
		} else {
			history.pushState(null, '', url);
		}
	}
	reveal();
}

const groups = Array.from(document.querySelectorAll<HTMLElement>('[data-tabs]'), (group) => {
	const items = Array.from(group.querySelectorAll('button'), (tab) => {
		const panel = elementById(tab.getAttribute('aria-controls'));
		if (!panel) {
			throw new Error(`Missing panel for tab: ${tab.id}`);
		}
		return { tab, panel };
	});
	const activate = setupTabs(items, 'until-found');
	const prompts = group.dataset.tabs === 'prompt';
	for (const { tab, panel } of items) {
		const select = (replace: boolean) =>
			prompts
				? navigate('details', { prompt: panel.id, replace })
				: navigate(panel.id, { replace });
		tab.addEventListener('click', () => select(false));
		panel.addEventListener('beforematch', (event) => {
			if (event.target === panel) {
				select(true);
			}
		});
	}
	return { items, activate, prompts };
});

for (const link of document.querySelectorAll<HTMLAnchorElement>('.detail a[href^="?tab="]')) {
	const view = new URL(link.href).searchParams.get('tab');
	if (view === null) {
		continue;
	}
	link.addEventListener('click', (event) => {
		if (
			event.button !== 0 ||
			event.metaKey ||
			event.ctrlKey ||
			event.shiftKey ||
			event.altKey
		) {
			return;
		}
		event.preventDefault();
		navigate(view, { compare: link === open, hash: link.hash });
		if (link === open || link === back) {
			(link === open ? back : open)?.focus({ preventScroll: true });
		} else {
			elementById(`tab-${view}`)?.focus({ preventScroll: true });
			if (link.classList.contains('jump')) {
				document
					.querySelector('#details .prompt-box:not([hidden]):not([hidden] *)')
					?.scrollIntoView();
			}
		}
	});
}

function scrollTarget(url: URL) {
	const target = elementById(url.hash.slice(1));
	// Old tab links name the panel. A comparison can also be a scroll destination.
	if (!target?.matches('.pane, .prompt, #compare')) {
		return target;
	}
	const pane = target.closest('.pane');
	if (!pane) {
		return target;
	}
	url.searchParams.set('tab', pane.id);
	if (target.id === 'compare') {
		url.searchParams.set('compare', '1');
	}
	if (target.classList.contains('prompt')) {
		url.searchParams.set('prompt', target.id.slice('prompt-'.length));
	}
	url.hash = '';
	return target === comparison ? target : null;
}

function revealTarget(target: Element | null) {
	for (let ancestor = target; ancestor; ancestor = ancestor.parentElement) {
		if (ancestor instanceof HTMLDetailsElement) {
			ancestor.open = true;
		}
	}
	target?.scrollIntoView({ block: 'start' });
}

function reveal() {
	const url = new URL(location.href);
	const query = url.searchParams;
	const target = scrollTarget(url);
	const destination = target?.closest('.pane')?.id;
	const tab = sharedOption(query, 'tab');
	const wantsComparison = !!comparison && sharedOption(query, 'compare') === '1';
	const historyView = destination
		? destination === 'history'
		: tab === 'history' || (!tab && wantsComparison);
	const comparing = historyView && wantsComparison && (!target || target === comparison);
	const view = historyView ? 'history' : 'details';
	if (destination || wantsComparison || query.has('tab')) {
		query.set('tab', view);
	}
	if (!comparing) {
		query.delete('compare');
	}
	const prompt = sharedOption(query, 'prompt');
	for (const { items, activate, prompts } of groups) {
		const id = prompts ? `prompt-${prompt}` : view;
		const selected =
			items.find(({ panel }) => panel.contains(target)) ??
			items.find(({ panel }) => panel.id === id) ??
			items[0];
		activate(selected.tab);
	}
	if (comparing) {
		url.pathname = requiredAttribute(comparison, 'data-path');
	}
	replaceLink(window, url);
	for (const link of configurations) {
		link.search = historyView ? '?tab=history' : '';
	}
	showComparison(comparing);
	revealTarget(target);
}

for (const fold of document.querySelectorAll<HTMLDetailsElement>('.fold, .run-settings[id]')) {
	rememberDisclosure(fold, fold.id.replace(/^fit-/u, ''), undefined, fold.open);
}
reveal();
const root = document.documentElement;
delete root.dataset.initialView;
delete root.dataset.initialPrompt;
delete root.dataset.initialCompare;
delete root.dataset.initialSettings;
window.addEventListener('popstate', reveal);
window.addEventListener('hashchange', reveal);
