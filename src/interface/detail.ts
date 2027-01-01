import { rememberDisclosure, replaceLink, setOption, sharedOption } from '@/scripts/fit-url.ts';
import { setupTabs } from '@/scripts/tabs.ts';

const model = document.querySelector<HTMLElement>('.detail[data-model]')?.dataset.selection;
const configurations = document.querySelectorAll<HTMLAnchorElement>('.configurator a:is([href^="/models/"],[href^="/training/"])');
const comparison = document.getElementById('compare');
const runs = document.querySelector<HTMLElement>('#history .timeline');
const open = document.querySelector<HTMLAnchorElement>('#history > .heading-row [data-event="compare"]');
const back = document.querySelector<HTMLAnchorElement>('#history > .heading-row [data-event="history"]');
let comparisonStarted = false;

async function loadComparison(panel: HTMLElement, id: string, returnLink: HTMLElement) {
  const status = document.getElementById('fit-history-status')!;
  status.textContent = 'Loading measurements…';
  try {
    const { setupHistoryMeasurements } = await import('@/scripts/fit-history.ts');
    const measurements = setupHistoryMeasurements(document, window, returnLink);
    measurements.select({
      id, checkpoint: panel.dataset.checkpoint!, testedVersion: panel.dataset.version,
      hasTestedLauncher: panel.dataset.testedLauncher === 'true',
    });
    await measurements.load();
  } catch (error) {
    status.textContent = 'Could not open measurements. Reload the page to try again.';
    console.error(error);
  }
}

function showComparison(comparing: boolean) {
  if (!model || !comparison || !runs || !open || !back) return;
  comparison.hidden = back.hidden = !comparing;
  runs.hidden = open.hidden = comparing;
  if (comparing && !comparisonStarted) {
    comparisonStarted = true;
    void loadComparison(comparison, model, back);
  }
}

function navigate(view: string, compare = false, prompt?: string, replace = false) {
  const url = new URL(location.href);
  url.hash = '';
  url.searchParams.set('tab', view);
  setOption(url.searchParams, 'compare', compare && 1);
  if (prompt) setOption(url.searchParams, 'prompt', prompt !== 'prompt-all' && prompt.slice('prompt-'.length));
  if (url.href !== location.href) {
    if (replace) replaceLink(window, url);
    else history.pushState(null, '', url);
  }
  reveal();
}

const groups = Array.from(document.querySelectorAll<HTMLElement>('[data-tabs]'), group => {
  const items = Array.from(group.querySelectorAll('button'), tab => ({ tab, panel: document.getElementById(tab.getAttribute('aria-controls')!)! }));
  const activate = setupTabs(items, 'until-found');
  const prompts = group.dataset.tabs === 'prompt';
  for (const { tab, panel } of items) {
    const select = (replace: boolean) => prompts
      ? navigate('details', false, panel.id, replace)
      : navigate(panel.id, false, undefined, replace);
    tab.addEventListener('click', () => select(false));
    panel.addEventListener('beforematch', event => {
      if (event.target === panel) select(true);
    });
  }
  return { items, activate, prompts };
});

for (const link of document.querySelectorAll<HTMLAnchorElement>('.detail a[href^="?tab="]')) {
  const view = new URL(link.href).searchParams.get('tab')!;
  link.addEventListener('click', event => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate(view, link === open);
    if (link === open || link === back) (link === open ? back : open)?.focus({ preventScroll: true });
    else {
      document.getElementById(`tab-${view}`)?.focus({ preventScroll: true });
      if (link.classList.contains('jump')) document.querySelector('#details .prompt-box:not([hidden]):not([hidden] *)')?.scrollIntoView();
    }
  });
}

function reveal() {
  const url = new URL(location.href);
  const query = url.searchParams;
  let target = document.getElementById(url.hash.slice(1));
  // Old tab links name the panel, not a scroll destination.
  if (target?.matches('.pane, .prompt, #compare')) {
    query.set('tab', target.closest('.pane')!.id);
    if (target.id === 'compare') query.set('compare', '1');
    if (target.classList.contains('prompt')) query.set('prompt', target.id.slice('prompt-'.length));
    url.hash = '';
    target = null;
  }
  const destination = target?.closest('.pane')?.id;
  const tab = sharedOption(query, 'tab');
  const wantsComparison = !!comparison && sharedOption(query, 'compare') === '1';
  const historyView = destination ? destination === 'history' : tab === 'history' || (!tab && wantsComparison);
  const comparing = historyView && wantsComparison && !target;
  if (destination || wantsComparison || query.has('tab')) query.set('tab', historyView ? 'history' : 'details');
  if (!comparing) query.delete('compare');
  const prompt = sharedOption(query, 'prompt');
  for (const { items, activate, prompts } of groups) {
    const id = prompts ? `prompt-${prompt}` : historyView ? 'history' : 'details';
    const selected = items.find(({ panel }) => panel.contains(target)) ?? items.find(({ panel }) => panel.id === id) ?? items[0];
    activate(selected.tab);
  }
  if (comparing) url.pathname = comparison!.dataset.path!;
  replaceLink(window, url);
  for (const link of configurations) link.search = historyView ? '?tab=history' : '';
  showComparison(comparing);
  for (let fold = target?.closest('details'); fold; fold = fold.parentElement?.closest('details')) fold.open = true;
  target?.scrollIntoView({ block: 'start' });
}

for (const fold of document.querySelectorAll<HTMLDetailsElement>('.fold')) {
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
