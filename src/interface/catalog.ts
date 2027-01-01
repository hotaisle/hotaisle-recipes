import { matchesModel, modelSearchTerms, orderModels } from '@/lib/fit-search.ts';
import { MI300X_BARE_METAL_CENTS, MI300X_VM_CENTS } from '@/lib/pricing.ts';

interface Option { gpu: number | null; nodes: number; engine: string | null; href: string; status: string; text: string }
interface Family {
  details: HTMLDetailsElement;
  body: HTMLUListElement;
  members: HTMLLIElement[];
  count: HTMLElement;
  autoOpen: boolean;
}
const form = document.querySelector<HTMLFormElement>('#filters')!;
const list = document.querySelector<HTMLUListElement>('#model-list')!;
const familyList = document.getElementById('family-list')!;
const input = form.querySelector<HTMLInputElement>('#search')!;
const sort = form.querySelector<HTMLSelectElement>('#sort')!;
const engine = form.querySelector<HTMLSelectElement>('#engine')!;
const tested = form.querySelector<HTMLInputElement>('#tested')!;
const more = document.querySelector<HTMLButtonElement>('#more')!;
const items = list.querySelectorAll('li');
const rows = Array.from(items, li => ({
  li, options: JSON.parse(li.dataset.options!) as Option[], link: li.querySelector('a')!,
}));
const names = new Intl.Collator('en', { numeric: true, sensitivity: 'base' });
const pageSize = 24;
let visible = pageSize;
let families: Family[] | undefined;

function createFamilies() {
  const template = document.querySelector<HTMLTemplateElement>('#family-template')!;
  const source = template.content.querySelector('details')!;
  const groups = Map.groupBy(items, li => li.dataset.family!);
  return [...groups].sort(([a], [b]) => names.compare(a, b)).map(([name, members]) => {
    const details = source.cloneNode(true) as HTMLDetailsElement;
    details.dataset.family = name;
    details.querySelector('strong')!.textContent = name;
    const body = details.querySelector('ul')!;
    body.setAttribute('aria-label', name);
    familyList.append(details);
    members.sort((a, b) => names.compare(a.dataset.name!, b.dataset.name!));
    return { details, body, members, count: details.querySelector('small')!, autoOpen: false };
  });
}

function showFamilies(total: number) {
  families ??= createFamilies();
  for (const family of families) {
    const { details, body, members, count } = family;
    if (familyList.hidden) body.append(...members);
    let size = 0;
    for (const li of members) if (!li.hidden) size++;
    details.hidden = size === 0;
    if (!size) continue;
    count.textContent = `${size} ${size === 1 ? 'model' : 'models'}`;
    // Reveal focused results, but keep families the visitor opened across filter changes.
    if (!details.open || family.autoOpen) {
      family.autoOpen = size === total || total <= pageSize;
      details.open = family.autoOpen;
    }
  }
}

function showMatch(link: HTMLAnchorElement, options: Option[]) {
  const [first] = options;
  const counts = [...new Set(options.flatMap(o => o.gpu ? [o.gpu] : []))].sort();
  const engines = new Set(options.flatMap(o => o.engine ? [o.engine] : []));
  link.setAttribute('href', first.href);
  const gpu = link.querySelector<HTMLElement>('.gpu-value')!;
  gpu.textContent = counts.map(count => `${count}×`).join(', ') || 'N/A';
  if (counts.length === 1) {
    const note = document.createElement('small');
    note.textContent = first.nodes > 1 ? `${first.nodes} nodes` : first.gpu === 8 ? 'Bare metal' : 'VM';
    gpu.append(note);
  }
  link.querySelector('.engine-value')!.textContent = [...engines].join(', ') || 'N/A';
  const status = link.querySelector<HTMLElement>('.status')!;
  status.dataset.tested = String(first.status === 'Tested');
  status.querySelector('span')!.textContent = first.status;
  const rate = first.gpu === 8 ? MI300X_BARE_METAL_CENTS : MI300X_VM_CENTS;
  link.querySelector('.rate')!.textContent = first.gpu && first.nodes === 1 ? `$${(rate * first.gpu / 100).toFixed(2)}/hr` : 'N/A';
}

function update() {
  const gpu = new FormData(form).get('gpus');
  const terms = modelSearchTerms(input.value);
  const grouped = sort.value === 'family';
  const matches = [];
  for (const row of rows) {
    const found = row.options.filter(o => (!gpu || String(o.gpu) === gpu) && (!engine.value || o.engine === engine.value) && (!tested.checked || o.status === 'Tested') && matchesModel(o.text, terms));
    if (found.length) matches.push({ row, found });
    else row.li.hidden = true;
  }
  if (sort.value && !grouped) matches.sort((a, b) => {
    const left = a.row.li.dataset;
    const right = b.row.li.dataset;
    if (sort.value === 'recent') return right.release!.localeCompare(left.release!);
    if (sort.value === 'name') return names.compare(left.name!, right.name!);
    return (a.found[0].gpu ?? Infinity) - (b.found[0].gpu ?? Infinity);
  });
  const shown = [];
  for (const [index, { row, found }] of matches.entries()) {
    row.li.hidden = !grouped && index >= visible;
    if (!row.li.hidden) {
      if (row.options.length > 1) showMatch(row.link, found);
      if (!grouped) shown.push(row.li);
    }
  }
  if (grouped) {
    showFamilies(matches.length);
  } else {
    if (list.hidden) list.append(...items);
    orderModels(list, shown);
  }
  list.hidden = grouped;
  familyList.hidden = !grouped;
  document.getElementById('count')!.textContent = String(matches.length);
  document.getElementById('empty')!.hidden = matches.length !== 0;
  more.hidden = grouped || matches.length <= visible;
}

function restore() {
  const params = new URLSearchParams(location.search);
  for (const control of [engine, sort]) {
    const value = params.get(control.name)?.toLowerCase();
    control.value = Array.from(control.options).find(option => option.value.toLowerCase() === value)?.value ?? '';
  }
  const sizes = Array.from(form.querySelectorAll<HTMLInputElement>('[name=gpus]'));
  (sizes.find(el => el.value === params.get('gpus')) ?? sizes[0]).checked = true;
  tested.checked = params.get('tested') === '1';
  input.value = (params.get('q') ?? '').slice(0, 100);
  visible = pageSize;
  update();
}

function changed() {
  visible = pageSize;
  const url = new URL(location.href);
  const values = new FormData(form);
  // Avoid putting private repository names or pasted URLs in shared links.
  const query = input.value.trim();
  if (query && /^[\w. -]+$/u.test(query)) values.set('q', query);
  for (const key of ['gpus', 'engine', 'sort', 'tested', 'q']) {
    const value = values.get(key);
    if (value) url.searchParams.set(key, String(value));
    else url.searchParams.delete(key);
  }
  if (sort.value === 'family' && !url.hash) url.hash = 'models';
  history.replaceState(null, '', url);
  update();
}
form.addEventListener('submit', event => event.preventDefault());
form.addEventListener('input', changed);
form.addEventListener('reset', () => queueMicrotask(changed));
window.addEventListener('popstate', restore);
more.addEventListener('click', () => {
  const count = visible;
  visible += pageSize;
  update();
  list.querySelectorAll<HTMLAnchorElement>('li:not([hidden]) a')[count]?.focus({ preventScroll: true });
});
document.addEventListener('keydown', event => {
  if (event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey && !form.contains(event.target as Node)) {
    event.preventDefault();
    input.focus();
  }
});
restore();
