import { expect, test } from 'bun:test';
import { origin } from '../site.ts';
import { runner } from '../training.ts';
import worker from './index.ts';

const configuration = '/models/deepseek-r1-0528/4/sglang/sglang-deepseek-r1-0528';
const recipe = '/recipes/sglang-deepseek-r1-0528.md';
const assets = new Map([
	['/', '<html>Catalog</html>'],
	['/llms.txt', '# Agent index'],
	[recipe, '# DeepSeek R1'],
	['/recipes/qwen3-8b.md', '# Inspect only'],
	['/training.md', '# Training directory'],
	['/recipes/tinygrad.md', '# Training'],
	['/manifest/tinygrad.json', '{}'],
	['/recipe-history/tinygrad.json', '{}'],
	[runner, '#!/bin/bash'],
	['/security.md', '# Verification'],
	['/docs.md', '# Docs'],
	['/docs/glossary.md', '# Glossary'],
	['/docs/settings.md', '# Settings'],
	['/import.md', '# Import a model'],
	['/models/trellis-3.md', '# TRELLIS.3'],
	['/private-inference.md', '# Demos'],
	['/private-inference/qwen3.md', '# Private Qwen3'],
]);

function assetResponse(request: Request, redirect: boolean) {
	if (redirect) {
		return Response.redirect('https://example.org/', 302);
	}
	const { pathname } = new URL(request.url);
	const body = assets.get(pathname);
	if (!body) {
		return new Response('Not found', { status: 404 });
	}
	return new Response(request.method === 'HEAD' ? null : body, {
		headers: {
			'Content-Type': pathname === '/' ? 'text/html' : 'text/plain',
			Vary: 'Accept-Encoding',
			ETag: '"asset"',
		},
	});
}

async function visit(path: string, accept = 'text/markdown', method = 'GET', redirect = false) {
	const calls: Request[] = [];
	const pending: Promise<unknown>[] = [];
	const request = new Request(origin + path, {
		method,
		headers: { Accept: accept, Authorization: 'Bearer private', Cookie: 'id=private' },
	});
	const response = await worker.fetch(
		request,
		{
			ASSETS: {
				fetch(input: RequestInfo | URL, init?: RequestInit) {
					const asset = new Request(input, init);
					calls.push(asset);
					return Promise.resolve(assetResponse(asset, redirect));
				},
			},
		},
		{
			props: {},
			passThroughOnException() {
				throw new Error('Unexpected origin fallback');
			},
			waitUntil: (task) => pending.push(task),
		}
	);
	await Promise.all(pending);
	return { calls, response };
}

test.each([
	['/', '# Agent index'],
	[configuration, '# DeepSeek R1'],
	['/models/deepseek-r1-0528?utm_source=test', '# DeepSeek R1'],
	['/models/qwen3-8b/inspect/qwen3-8b', '# Inspect only'],
	['/models/trellis-3', '# TRELLIS.3'],
	['/security', '# Verification'],
	['/docs', '# Docs'],
	['/docs/glossary', '# Glossary'],
	['/docs/settings?engine=vllm', '# Settings'],
	['/import?recipe=https%3A%2F%2Fexample.org%2Fprivate', '# Import a model'],
	['/private-inference', '# Demos'],
	['/private-inference/qwen3', '# Private Qwen3'],
	['/training?utm_source=docs', '# Training directory'],
	...['', '/1', '/2', '/4', '/4-of-8'].map((suffix) => [
		`/training/tinygrad${suffix}`,
		'# Training',
	]),
])(
	'serves the matching static document for %s without forwarding private state',
	async (path, content) => {
		const { calls, response } = await visit(path);
		expect(await response.text()).toBe(content);
		expect(response.headers.get('Content-Type')).toBe('text/markdown; charset=utf-8');
		expect(response.headers.get('Vary')).toBe('Accept-Encoding, Accept');
		expect(response.headers.get('ETag')).toBe('"asset"');
		expect(response.headers.get('Link')).toContain('</llms.txt>');
		expect(response.headers.get('Content-Signal')).toBe(
			'search=yes, ai-input=yes, ai-train=no'
		);
		expect(calls).toHaveLength(1);
		expect(new URL(calls[0].url).origin).toBe(origin);
		expect(new URL(calls[0].url).search).toBe('');
		expect(calls[0].headers.has('Cookie') || calls[0].headers.has('Authorization')).toBe(false);
	}
);

test.each([
	'',
	'*/*',
	'text/*',
	'text/html, */*;q=0.8',
	'text/markdown;q=0, */*',
	'text/markdown;q=0.4, text/*;q=0.8',
	'text/markdown, text/html',
	'text/html, text/markdown;q=.8',
	'text/markdown;q=invalid',
	'text/markdownx',
	'application/json;note="a,text/markdown,b"',
])('preserves HTML and advertises the alternate for Accept: %s', async (accept) => {
	const { response } = await visit('/', accept);
	expect(await response.text()).toBe('<html>Catalog</html>');
	expect(response.headers.get('Content-Type')).toBe('text/html');
	expect(response.headers.get('Vary')).toBe('Accept-Encoding, Accept');
	expect(response.headers.get('Link')).toContain('rel="alternate"; type="text/markdown"');
});

test.each([
	'text/markdown, */*',
	'TEXT/MARKDOWN; charset=utf-8; Q=0.9, text/html;q=0.1',
	'text/html;q=0, */*, text/markdown;q=.5',
])('honors an explicit Markdown preference for HEAD: %s', async (accept) => {
	const { calls, response } = await visit(configuration, accept, 'HEAD');
	expect(calls[0].method).toBe('HEAD');
	expect(response.body).toBeNull();
	expect(response.headers.get('Content-Type')).toStartWith('text/markdown');
	expect(response.headers.get('Link')).toContain(`<${recipe}>; rel="alternate"`);
});

test.each([
	['/?model=sglang-deepseek-r1-0528&utm_source=a', `${configuration}?utm_source=a`],
	['/models/deepseek-r1-0528/4/sglang', configuration],
	['/tinygrad/4-of-8/?view=history', '/training/tinygrad/4-of-8?view=history'],
	['/models/deepseek-r1-0528?context=4096', `${configuration}?context=4096`],
	['/workbench?model=sglang-deepseek-r1-0528&tab=history', `${configuration}?tab=history`],
	['/workbench?model=custom&context=4096', '/import?model=custom&context=4096'],
	['/workbench.md', '/import.md'],
])('resolves %s before negotiating', async (path, target) => {
	const { response, calls } = await visit(path);
	expect(calls).toHaveLength(0);
	expect(response.status).toBe(302);
	expect(response.headers.get('Location')).toBe(origin + target);
});

test.each([
	'/import.md',
	'/training.md',
	'/recipes/tinygrad.md',
	'/manifest/tinygrad.json',
	'/recipe-history/tinygrad.json',
	runner,
])('serves the direct file %s without redirect or negotiation', async (path) => {
	const { calls, response } = await visit(path);
	expect(response.status).toBe(200);
	expect(calls[0].url).toBe(origin + path);
	expect(response.headers.has('Link')).toBe(false);
});

test.each([
	'/tinygrad/8',
	'/tinygrad/4/extra',
	'/training/4',
	'/training/tinygrad/8',
	'/training/tinygrad/4/extra',
	'/models/unknown',
	'/security/',
	'/docs/unknown',
	'/models/unknown/inspect/qwen3-8b',
	'/models/deepseek-r1-0528/1/sglang/sglang-deepseek-r1-0528',
	'/api/unknown',
])('does not invent Markdown for %s', async (path) => {
	const { response } = await visit(path);
	expect(response.status).toBe(404);
	expect(response.headers.has('Link')).toBe(false);
});

test.each([
	['/api/model-fit', 'GET', 405],
	['/api/model-fit', 'POST', 403],
	['/api/measurement', 'GET', 404],
	['/api/metrics', 'POST', 403],
	['/api/model-fit/cloud-init.yaml', 'POST', 405],
	['/private-inference/unknown.yaml', 'GET', 404],
	['/private-inference/nested/qwen3.yaml', 'GET', 404],
] as const)('protects %s on %s before asset negotiation', async (path, method, status) => {
	const { response, calls } = await visit(path, 'text/markdown', method);
	expect(calls).toHaveLength(0);
	expect(response.status).toBe(status);
	expect(response.headers.has('Link')).toBe(false);
});

test.each(['/api/model-fit/', '/api/model%2Dfit', '/private-inference/qwen3xyaml'])(
	'does not treat %s as an API or boot file',
	async (path) => {
		const { response, calls } = await visit(path);
		expect(response.status).toBe(404);
		expect(calls[0].url).toBe(origin + path);
	}
);

test('does not negotiate API requests or POST requests, or forward an asset redirect', async () => {
	const api = await visit('/api/metrics');
	expect(api.response.status).toBe(405);
	expect(api.calls).toHaveLength(0);
	const post = await visit('/', 'text/markdown', 'POST');
	expect(post.calls[0].url).toBe(`${origin}/`);
	expect(post.calls[0].method).toBe('POST');
	const redirect = await visit('/security', 'text/markdown', 'GET', true);
	expect(redirect.calls[0].redirect).toBe('manual');
	expect(redirect.response.status).toBe(502);
	expect(redirect.response.headers.has('Location')).toBe(false);
});
