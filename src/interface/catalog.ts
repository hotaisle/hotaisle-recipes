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
const pagination = document.getElementById('pagination')!;
const pageLinks = document.getElementById('page-links')!;
const range = document.getElementById('page-range')!;
const rangeTotal = document.createElement('span');
const picker = document.querySelector<HTMLSelectElement>('#page-select')!;
const previous = document.querySelector<HTMLAnchorElement>('#previous-page')!;
const next = document.querySelector<HTMLAnchorElement>('#next-page')!;
const items = list.querySelectorAll('li');
const rows = Array.from(items, li => ({
  li, options: JSON.parse(li.dataset.options!) as Option[], link: li.querySelector('a')!,
}));
const names = new Intl.Collator('en', { numeric: true, sensitivity: 'base' });
const pageSize = 24;
let families: Family[] | undefined;
let activeSearch = location.search;
let currentPage = 0;
let total = 0;
const starts: HTMLAnchorElement[] = [];
const pageHash = /^#page-(\d+)$/u;
const nativeMarkers = CSS.supports('scroll-target-group: auto');

function markPage(page: number) {
  if (page === currentPage) return;
  pageLinks.children[currentPage - 1]?.removeAttribute('aria-current');
  currentPage = page;
  pageLinks.children[page - 1].setAttribute('aria-current', 'page');
  picker.value = String(page);
  range.replaceChildren(`${(page - 1) * pageSize + 1}–${Math.min(page * pageSize, total)}`, rangeTotal);
  for (const [link, index] of [[previous, page - 2], [next, page]] as const) {
    if (starts[index]) {
      link.href = `#${starts[index].id}`;
      link.removeAttribute('aria-disabled');
    } else {
      link.removeAttribute('href');
      link.setAttribute('aria-disabled', 'true');
    }
  }
}

function syncPage() {
  if (pagination.hidden) return;
  const active = nativeMarkers && pageLinks.querySelector('a:target-current');
  const edge = pagination.offsetHeight + 1;
  const page = active ? Number(active.textContent) : Math.max(1, starts.findLastIndex(row => row.getBoundingClientRect().top <= edge) + 1);
  const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 1;
  markPage(atEnd ? starts.length : page);
  if (currentPage === 1 && !pageHash.test(location.hash)) return;
  const hash = `#page-${currentPage}`;
  if (location.hash !== hash) history.replaceState(history.state, '', hash);
}

// The compact picker and browsers without CSS scroll markers use the same row boundaries.
const observer = new IntersectionObserver(syncPage, { rootMargin: '-72px 0px 0px' });
document.addEventListener('scrollend', syncPage);
picker.addEventListener('change', () => { location.hash = `page-${picker.value}`; });

function paginate(shown: HTMLLIElement[]) {
  observer.disconnect();
  for (const row of starts) row.removeAttribute('id');
  starts.length = 0;
  pageLinks.children[currentPage - 1]?.removeAttribute('aria-current');
  currentPage = 0;
  total = shown.length;
  pagination.hidden = total <= pageSize;
  if (pagination.hidden) return;
  rangeTotal.textContent = ` of ${total}`;
  const pages = Math.ceil(total / pageSize);
  const rebuild = pages !== pageLinks.childElementCount;
  if (rebuild) {
    pageLinks.replaceChildren();
    picker.replaceChildren();
  }
  for (let page = 1; page <= pages; page++) {
    const row = shown[(page - 1) * pageSize].querySelector('a')!;
    row.id = `page-${page}`;
    starts.push(row);
    observer.observe(row);
    if (!rebuild) continue;
    const link = document.createElement('a');
    link.href = `#${row.id}`;
    link.dataset.event = 'pagination';
    link.setAttribute('aria-label', `Page ${page}`);
    link.textContent = String(page);
    pageLinks.append(link);
    picker.add(new Option(`Page ${page} of ${pages}`, String(page)));
  }
  markPage(1);
}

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
  for (const { row, found } of matches) {
    row.li.hidden = false;
    if (row.options.length > 1) showMatch(row.link, found);
    if (!grouped) shown.push(row.li);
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
  paginate(shown);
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
  activeSearch = location.search;
  update();
  const page = pageHash.exec(location.hash);
  if (!page) return;
  if (pagination.hidden) {
    history.replaceState(history.state, '', '#models');
    return;
  }
  markPage(Math.max(1, Math.min(starts.length, Number(page[1]))));
  starts[currentPage - 1].scrollIntoView();
}

function changed() {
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
  if (pageHash.test(url.hash) || (sort.value === 'family' && !url.hash)) url.hash = 'models';
  history.replaceState(null, '', url);
  activeSearch = url.search;
  update();
}
form.addEventListener('submit', event => event.preventDefault());
form.addEventListener('input', changed);
// A native reset applies the default values after the event and its microtasks.
form.addEventListener('reset', () => requestAnimationFrame(() => {
  changed();
  input.focus({ preventScroll: true });
}));
window.addEventListener('popstate', () => {
  if (location.search !== activeSearch) restore();
});
document.addEventListener('keydown', event => {
  if (event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey && !form.contains(event.target as Node)) {
    event.preventDefault();
    input.focus();
  }
});
restore();
