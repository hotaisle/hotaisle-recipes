import { requiredAttribute } from '@/interface/dom.ts';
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
window.addEventListener('pagehide', (event) => {
	if (!event.persisted) {
		controller.abort();
	}
});
