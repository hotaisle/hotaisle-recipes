import { initializeMetrics } from '@/metrics/client.ts';
import { showCopyFeedback } from '@/scripts/copy-command.ts';

if (location.pathname === '/' || location.pathname.startsWith('/models/')) {
  if (location.hash.startsWith('#model=') || location.hash === '#serving-recipes' || location.hash.startsWith('#fit-')) {
    const target = new URL(`/workbench${location.search}${location.hash}`, location.origin);
    const selected = document.querySelector<HTMLElement>('article[data-selection]')?.dataset.selection;
    if (selected && !location.hash.startsWith('#model=')) target.searchParams.set('model', selected);
    location.replace(target);
  }
}
initializeMetrics();

// Text inputs and script-focused hash targets can match :focus-visible even after a click.
const root = document.documentElement;
document.addEventListener('pointerdown', () => { root.dataset.focus = 'pointer'; }, true);
document.addEventListener('keydown', event => {
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key === 'Tab' || !(event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement)) {
    root.dataset.focus = 'keyboard';
  }
}, true);

document.addEventListener('click', async event => {
  const button = event.target instanceof Element && event.target.closest<HTMLButtonElement>('button[data-copy]');
  if (!button) return;
  const id = button.dataset.copy;
  const source = id && document.getElementById(id);
  const text = id === 'permalink' ? `${location.origin}${location.pathname}${location.hash}` : source && source.textContent;
  if (!text) return;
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
