const acquisition = /^(?:utm_[a-z]+|twclid|gclid|fbclid)$/u;
const measurementPanel = /^(?:compare|configurations|notes|(?:samples|stream)-[a-z0-9]+)$/u;
const trailingSlash = /\/$/u;
const modelGuide = /^\/models\/[^/]+$/u;

function calculatorQuery(params: URLSearchParams) {
	// The old calculator also shared tested=1, but never directory sort, GPU or text filters.
	const directory = ['q', 'sort', 'gpus'].some((key) => params.has(key));
	const legacyEngine =
		!directory && (params.get('engine') === 'sglang' || params.get('engine') === 'vllm');
	return (
		legacyEngine ||
		[
			'context',
			'precision',
			'sequences',
			'node',
			'omp',
			'open',
			'closed',
			'tab',
			'historyPage',
			'historyFilter',
			'replay',
			'recipe',
		].some((key) => params.has(key))
	);
}

function measurementQuery(params: URLSearchParams) {
	return (
		params.has('historyPage') ||
		params.has('historyFilter') ||
		params.getAll('open').some((key) => measurementPanel.test(key))
	);
}

function selectionPath(ids: string[], selections: Record<string, string>) {
	if (ids.length !== 1) {
		return;
	}
	const [id] = ids;
	if (Object.hasOwn(selections, id)) {
		return selections[id];
	}
	// Published weights links predate the vLLM guide and have no engine prefix.
	if (id.startsWith('openuncensored-') && Object.hasOwn(selections, `vllm-${id}`)) {
		return selections[`vllm-${id}`];
	}
}

function normalizeSelectionQuery(query: URLSearchParams) {
	query.delete('model');
	const tabs = query.getAll('tab');
	const [tab] = tabs;
	if (tabs.length !== 1 || (tab !== 'history' && tab !== 'details')) {
		query.delete('tab');
	} else if (tab === 'history' && measurementQuery(query)) {
		query.set('compare', '1');
	}
}

export function resolveLink(
	url: URL,
	selections: Record<string, string>,
	shortcuts: Record<string, string>
) {
	const path = url.pathname.replace(trailingSlash, '') || '/';
	if (path === '/workbench.md') {
		return `/import.md${url.search}${url.hash}`;
	}
	const guide = modelGuide.test(path);
	if (!guide && path !== '/' && path !== '/workbench' && path !== '/import') {
		return Object.hasOwn(shortcuts, path)
			? `${shortcuts[path]}${url.search}${url.hash}`
			: undefined;
	}

	const params = url.searchParams;
	let target: string | undefined;
	if (params.has('model')) {
		target = selectionPath(params.getAll('model'), selections);
	} else if (guide) {
		// Plain guides already render their default configuration, including comparisons.
		if (
			!Object.hasOwn(shortcuts, path) ||
			Array.from(params.keys()).every(
				(key) => ['tab', 'prompt', 'compare'].includes(key) || acquisition.test(key)
			)
		) {
			return;
		}
		target = selections[shortcuts[path]];
	} else if (path === '/' && !calculatorQuery(params)) {
		return;
	}

	if (!target && path === '/import') {
		return;
	}
	const query = new URLSearchParams(params);
	query.delete('from');
	if (target) {
		normalizeSelectionQuery(query);
	} else if (
		path === '/workbench' &&
		Array.from(query.keys()).every((key) => acquisition.test(key))
	) {
		// A Location without a fragment preserves old #model= links for the client.
		target = '/';
	} else {
		// Keep custom recipes and ambiguous IDs as data, never as redirect destinations.
		target = '/import';
	}
	return target + (query.size ? `?${query}` : '') + url.hash;
}
