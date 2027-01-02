import routesJson from '@/generated/routes.json';
import { pageType } from '@/metrics/protocol.ts';
import { origin } from '@/site.ts';

const routes: Record<string, { model: string; selection?: string }> = routesJson;
const discovery =
	'</llms.txt>; rel="index"; type="text/plain", </catalog.json>; rel="collection"; type="application/json", </sitemap-index.xml>; rel="sitemap"';

function markdownPath(path: string) {
	if (path === '/') {
		return '/llms.txt';
	}
	const kind = pageType(path);
	if (
		kind === 'security' ||
		kind === 'docs' ||
		kind === 'import' ||
		kind === 'demo' ||
		kind === 'training-directory'
	) {
		return `${path}.md`;
	}
	if (kind === 'training') {
		return '/recipes/tinygrad.md';
	}
	if (Object.hasOwn(routes, path)) {
		const { selection } = routes[path];
		return selection ? `/recipes/${selection}.md` : `${path}.md`;
	}
}

const markdownRange = /text\/markdown/iu;
const quotedParameter = /"(?:[^"\\]|\\.)*"/gu;
const parameterSeparator = /\s*;\s*/u;
const qualityParameter = /^q\s*=\s*/u;
const qualityValue = /^(?:0(?:\.\d{0,3})?|\.\d{1,3}|1(?:\.0{0,3})?)$/u;
const variesByAccept = /(?:^|,)\s*(?:accept|\*)\s*(?:,|$)/iu;

function rangeQuality(params: string[]) {
	const weight = params
		.find((param) => qualityParameter.test(param))
		?.replace(qualityParameter, '');
	if (weight === undefined) {
		return 1;
	}
	return qualityValue.test(weight) ? Number(weight) : 0;
}

// Only an explicit Markdown range opts in. At equal quality, prefer an explicit
// HTML range over Markdown, and Markdown over a wildcard.
function wantsMarkdown(accept: string | null) {
	if (!(accept && markdownRange.test(accept))) {
		return false;
	}
	let markdown = 0,
		html = -1,
		text = -1,
		any = -1;
	// Quoted parameters can contain commas and semicolons, not additional ranges.
	for (const range of accept.toLowerCase().replace(quotedParameter, '""').split(',')) {
		const [type, ...params] = range.trim().split(parameterSeparator);
		const q = rangeQuality(params);
		switch (type) {
			case 'text/markdown':
				markdown = Math.max(markdown, q);
				break;
			case 'text/html':
				html = Math.max(html, q);
				break;
			case 'text/*':
				text = Math.max(text, q);
				break;
			case '*/*':
				any = Math.max(any, q);
				break;
			default:
				break;
		}
	}
	return markdown > 0 && (html >= 0 ? markdown > html : markdown >= (text >= 0 ? text : any));
}

export async function servePage(request: Request, path: string, assets: FetcherLike) {
	const { method } = request;
	const file = (method === 'GET' || method === 'HEAD') && markdownPath(path);
	if (!file) {
		return assets.fetch(request);
	}

	const markdown = wantsMarkdown(request.headers.get('Accept'));
	// Never forward import settings, user credentials, or an arbitrary destination.
	const asset = markdown ? new Request(origin + file, { method, redirect: 'manual' }) : request;
	const response = await assets.fetch(asset);
	if (!response.ok && response.status !== 304) {
		if (markdown && response.headers.has('Location')) {
			return new Response(null, { status: 502 });
		}
		return response;
	}

	const result = new Response(method === 'HEAD' ? null : response.body, response);
	const { headers } = result;
	if (markdown) {
		headers.set('Content-Type', 'text/markdown; charset=utf-8');
	}
	if (!variesByAccept.test(headers.get('Vary') ?? '')) {
		headers.append('Vary', 'Accept');
	}
	headers.set('Content-Signal', 'search=yes, ai-input=yes, ai-train=no');
	headers.append('Link', discovery);
	// The direct llms.txt resource is text/plain; its Markdown representation is at /.
	headers.append('Link', `<${path === '/' ? '/' : file}>; rel="alternate"; type="text/markdown"`);
	return result;
}
