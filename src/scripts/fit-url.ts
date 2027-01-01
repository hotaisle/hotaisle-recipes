export const LAUNCH_FIELDS = [
	'tp',
	'cp',
	'dp',
	'moe',
	'ep',
	'reasoning',
	'tool-call',
	'speculative',
	'role',
	'transfer',
	'cache',
	'storage',
	'write',
	'concurrency',
	'mamba',
] as const;

export function sharedOption(params: URLSearchParams, key: string) {
	const values = params.getAll(key);
	return values.length === 1 ? values[0] : undefined;
}

export function setOption(params: URLSearchParams, key: string, value: string | number | false) {
	if (value) {
		params.set(key, String(value));
	} else if (params.has(key)) {
		params.delete(key);
	}
}

export function replaceLink(site: Window, url: URL) {
	if (url.href !== site.location.href) {
		site.history.replaceState(site.history.state, '', url.href);
	}
}

// Each section owns one key, including charts that mount only when scrolled into view.
export function rememberDisclosure(
	details: HTMLDetailsElement,
	key: string,
	signal?: AbortSignal,
	defaultOpen = false
) {
	const site = details.ownerDocument.defaultView;
	if (!site) {
		return;
	}
	details.dataset.disclosure = key;
	let open: boolean;
	const implicit = (params: URLSearchParams) => {
		switch (key) {
			case 'sizing':
				return params.has('context') || params.has('sequences');
			case 'playground':
				return details.open;
			case 'replay':
				return params.has('replay');
			case 'commands':
				return (
					params.has('open', 'recipe') ||
					params.has('open', 'replay') ||
					params.has('replay')
				);
			default:
				return defaultOpen;
		}
	};
	const restore = () => {
		const params = new URLSearchParams(site.location.search);
		open = params.has('open', key) || (implicit(params) && !params.has('closed', key));
		details.open = open;
	};
	restore();
	site.addEventListener('popstate', restore, { signal });
	details.addEventListener(
		'toggle',
		() => {
			if (details.open === open || !details.isConnected) {
				return;
			}
			({ open } = details);
			const url = new URL(site.location.href);
			const query = url.searchParams;
			query.delete('open', key);
			query.delete('closed', key);
			if (open) {
				query.append('open', key);
			} else {
				// An explicit collapse takes precedence over shared settings and old anchors.
				if (key === 'playground' || implicit(query)) {
					query.append('closed', key);
				}
				if (
					url.hash &&
					details.contains(
						details.ownerDocument.querySelector(
							`#${site.CSS.escape(url.hash.slice(1))}`
						)
					)
				) {
					url.hash = '';
				}
			}
			replaceLink(site, url);
		},
		{ signal }
	);
}
