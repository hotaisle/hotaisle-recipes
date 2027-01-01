import { setupTabs } from '@/scripts/tabs.ts';

const groups = Array.from(document.querySelectorAll<HTMLElement>('[data-tabs]'), group => {
  const items = Array.from(group.querySelectorAll('button'), tab => ({ tab, panel: document.getElementById(tab.getAttribute('aria-controls')!)! }));
  const activate = setupTabs(items, 'until-found');
  for (const { tab, panel } of items) {
    tab.addEventListener('click', () => {
      const prompt = panel.querySelector('[data-tabs="prompt"] [aria-selected=true]')?.getAttribute('aria-controls');
      const hash = `#${prompt && prompt !== 'prompt-all' ? prompt : panel.id}`;
      if (location.hash !== hash) history.pushState(null, '', hash);
      activate(tab);
    });
    panel.addEventListener('beforematch', event => {
      if (event.target === panel) {
        activate(tab);
        history.replaceState(null, '', `#${panel.id}`);
      }
    });
  }
  return { items, activate };
});

function reveal() {
  const target = document.getElementById(location.hash.slice(1));
  for (const { items, activate } of groups) {
    const selected = items.find(({ panel }) => panel.contains(target)) ?? items[0];
    activate(selected.tab);
  }
  const fold = target?.closest('details');
  if (fold) fold.open = true;
  if (target && !target.classList.contains('prompt')) target.scrollIntoView({ block: 'start' });
}
reveal();
window.addEventListener('hashchange', reveal);
for (const fold of document.querySelectorAll<HTMLDetailsElement>('.fold')) {
  fold.addEventListener('toggle', () => {
    if (fold.open) history.replaceState(null, '', `#${fold.id}`);
    else if (location.hash === `#${fold.id}`) history.replaceState(null, '', '#details');
  });
}
