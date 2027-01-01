import { showChart } from '@/scripts/fit-charts.ts';
import { rememberDisclosure } from '@/scripts/fit-url.ts';

const params = new URLSearchParams(location.search);
const controller = new AbortController();
const validation = document.querySelector<HTMLDetailsElement>('#fit-validation')!;
rememberDisclosure(validation, 'validation', controller.signal);
if (!location.hash) {
  const section = validation.open ? 'fit-validation' : params.has('open', 'cost-values') ? 'cost'
    : params.has('open', 'training-values') ? 'performance' : params.has('open', 'requirements') ? 'fit-requirements' : '';
  if (section) history.replaceState(history.state, '', `#${section}`);
}
if (params.has('open', 'requirements')) document.querySelector<HTMLDetailsElement>('#fit-requirements')!.open = true;
for (const target of document.querySelectorAll<HTMLElement>('[data-benchmark]')) {
  showChart(target, JSON.parse(target.dataset.benchmark!), controller.signal);
}
window.addEventListener('pagehide', event => {
  if (!event.persisted) controller.abort();
});
