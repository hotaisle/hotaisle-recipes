const acquisition = /^(?:utm_[a-z]+|twclid|gclid|fbclid)$/u;

// A query with workload settings must reopen the calculator, not a static default.
export function resolveLink(url: URL, selections: Record<string, string>, shortcuts: Record<string, string>) {
  const path = url.pathname.replace(/\/$/u, '') || '/';
  const root = path === '/';
  const guide = /^\/models\/[^/]+$/u.test(path);
  const params = url.searchParams;
  const id = params.get('model');
  if ((root || guide) && id !== null) {
    const simple = params.getAll('model').length === 1 && Array.from(params.keys()).every(key => key === 'model' || acquisition.test(key));
    if (simple && Object.hasOwn(selections, id)) {
      const tags = new URLSearchParams(params);
      tags.delete('model');
      return selections[id] + (tags.size ? `?${tags}` : '');
    }
    return `/workbench${url.search}`;
  }
  // The old calculator also shared tested=1, but never directory sort, GPU or text filters.
  const directory = ['q', 'sort', 'gpus'].some(key => params.has(key));
  const legacyEngine = !directory && (params.get('engine') === 'sglang' || params.get('engine') === 'vllm');
  if (root && (legacyEngine ||
    ['context', 'precision', 'sequences', 'node', 'omp', 'open', 'closed', 'tab', 'historyPage', 'historyFilter', 'replay', 'recipe'].some(key => params.has(key)))) {
    return `/workbench${url.search}`;
  }
  if (guide && Array.from(params.keys()).some(key => !acquisition.test(key))) {
    const selection = shortcuts[path];
    if (selection) return `/workbench?model=${selection}${url.search.replace('?', '&')}`;
  }
  return !guide && Object.hasOwn(shortcuts, path) ? `${shortcuts[path]}${url.search}${url.hash}` : undefined;
}
