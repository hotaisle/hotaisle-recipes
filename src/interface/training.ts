import { requiredAttribute } from '@/interface/dom.ts';
import type { UpstreamResults } from '@/lib/tinygrad-results.ts';
import { resultNote, scoreCells, scoreLabels, upstreamFeed } from '@/lib/tinygrad-results.ts';
import { showChart } from '@/scripts/fit-charts.ts';
import { element } from '@/scripts/fit-element.ts';
import { rememberDisclosure } from '@/scripts/fit-url.ts';

const params = new URLSearchParams(location.search);
const controller = new AbortController();
const validation = element<HTMLDetailsElement>(document, 'validation');
rememberDisclosure(validation, 'validation', controller.signal);
if (
	!(location.hash || params.has('tab')) &&
	(validation.open || params.has('open', 'cost-values') || params.has('open', 'training-values'))
) {
	params.set('tab', 'history');
	history.replaceState(history.state, '', `?${params}`);
}
for (const target of document.querySelectorAll<HTMLElement>('[data-benchmark]')) {
	showChart(target, JSON.parse(requiredAttribute(target, 'data-benchmark')), controller.signal);
}
async function refreshScores() {
	const body = document.querySelector<HTMLTableSectionElement>('[data-upstream-scores]');
	const note = document.querySelector<HTMLElement>('[data-upstream-note]');
	if (!(body && note)) {
		return;
	}
	const response = await fetch(upstreamFeed, { signal: controller.signal });
	if (!response.ok) {
		return;
	}
	const result: UpstreamResults = await response.json();
	const rows = result.scores.map((score) => {
		const row = document.createElement('tr');
		const [name, ...values] = scoreCells(score);
		const heading = document.createElement('th');
		heading.scope = 'row';
		heading.textContent = name;
		row.append(heading);
		for (const [index, value] of values.entries()) {
			const cell = row.insertCell();
			cell.dataset.label = scoreLabels[index];
			cell.textContent = value;
		}
		return row;
	});
	note.textContent = resultNote(result);
	body.replaceChildren(...rows);
}

refreshScores().catch(() => {
	// Keep the dated build-time table offline and on static mirrors.
});
window.addEventListener('pagehide', (event) => {
	if (!event.persisted) {
		controller.abort();
	}
});
