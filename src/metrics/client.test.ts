import { expect, test } from 'bun:test';
import { Window } from 'happy-dom';
import { consoleUrl, origin } from '@/site.ts';
import { initializeMetrics } from './client.ts';
import type { Metric } from './protocol.ts';
import { initializeFitAnalytics } from './workbench.ts';

const anonymousVisit = /^[a-f0-9]{32}$/u;
const privateSelection = /private|sglang-deepseek-r1-0528/u;

function page(path = '/') {
	const site = new Window({ url: `${origin}${path}` });
	const doc = site.document as unknown as Document;
	const calls: Metric[] = [];
	const requests: RequestInit[] = [];
	Object.defineProperty(site.navigator, 'webdriver', { configurable: true, value: false });
	Object.assign(site, {
		fetchLater: undefined,
		fetch: (_url: string, options: RequestInit) => {
			requests.push(options);
			calls.push(JSON.parse(String(options.body)));
			return Promise.resolve(new Response(null, { status: 204 }));
		},
	});
	const click = (
		element: Element,
		options: Pick<MouseEventInit, 'button' | 'metaKey' | 'ctrlKey' | 'shiftKey'> = {}
	) => {
		const event = new site.MouseEvent(options.button === 1 ? 'auxclick' : 'click', {
			bubbles: true,
			cancelable: true,
			...options,
		});
		// Observe the native destination without navigating the fixture.
		let url: string | undefined;
		element.addEventListener(
			event.type,
			(e) => {
				url = element.closest('a')?.href;
				e.preventDefault();
			},
			{ once: true }
		);
		element.dispatchEvent(event as unknown as MouseEvent);
		return url;
	};
	return { site, doc, calls, requests, click, close: () => site.happyDOM.close() };
}

test('a dynamic Console link carries the same anonymous reference on modified and middle activation only', async () => {
	const { site, doc, calls, requests, click, close } = page('/?token=private#private');
	try {
		initializeMetrics(doc);
		initializeMetrics(doc);
		const link = doc.createElement('a');
		const child = doc.createElement('span');
		link.dataset.event = 'console';
		link.href = `${consoleUrl}?gpus=8`;
		link.append(child);
		doc.body.append(link);
		const { visit } = calls[0];
		expect(visit).toMatch(anonymousVisit);
		const activate = async (options: MouseEventInit) => {
			expect(click(child, options)).toBe(`${consoleUrl}?gpus=8#via=${visit}`);
			await site.happyDOM.waitUntilComplete();
			expect(link.href).toBe(`${consoleUrl}?gpus=8`);
		};
		await activate({ metaKey: true });
		await activate({ button: 1 });
		await activate({ ctrlKey: true });
		await activate({ shiftKey: true });
		click(child, { button: 2 });
		expect(calls.map((e) => e.type)).toEqual(['view', 'click', 'click', 'click', 'click']);
		expect(calls[1]).toMatchObject({
			visit,
			start: '1',
			modified: 'modifier',
			id: 'console',
			gpu: '8',
		});
		expect(calls[2]).toMatchObject({ modified: 'middle', target: 'console' });
		expect(calls[2]).not.toHaveProperty('visit');
		for (const request of requests) {
			expect(request).toMatchObject({
				method: 'POST',
				credentials: 'omit',
				referrerPolicy: 'no-referrer',
				redirect: 'error',
				keepalive: true,
			});
		}
		for (const href of [
			`${consoleUrl}?gpus=3`,
			`${consoleUrl}?gpus=1&token=private`,
			`${consoleUrl}#private`,
			'https://console.hotaisle.app.evil.example/',
		]) {
			link.href = href;
			expect(click(child)).toBe(href);
			expect(calls.at(-1)?.target).toBe('external');
		}
		expect(JSON.stringify(calls)).not.toContain('private');
	} finally {
		await close();
	}
});

test('catalog links to import omit queries and fragments without starting a lookup', async () => {
	const { doc, calls, click, close } = page();
	try {
		const link = doc.createElement('a');
		link.dataset.event = 'import';
		link.href = '/import?model=private#private';
		doc.body.append(link);
		initializeMetrics(doc);
		click(link);
		expect(calls[1]).toEqual({ page: '/', type: 'click', id: 'import', target: '/import' });
	} finally {
		await close();
	}
});

test('records one training directory view and only starts a recipe when a configuration is chosen', async () => {
	const { doc, calls, click, close } = page('/training?token=private#private');
	try {
		doc.body.innerHTML = `<button data-event="theme" value="dark">Theme</button>
      <a data-event="training" href="/training/tinygrad?token=private#private">tinygrad</a>`;
		initializeMetrics(doc);
		click(doc.querySelector('button') as HTMLButtonElement);
		click(doc.querySelector('a') as HTMLAnchorElement);
		expect(calls).toEqual([
			{
				page: '/training',
				type: 'view',
				id: 'training-directory',
				visit: expect.any(String),
			},
			{ page: '/training', type: 'click', id: 'theme' },
			{
				page: '/training',
				type: 'click',
				id: 'training',
				target: '/training/tinygrad',
				start: '1',
				visit: calls[0].visit,
			},
		]);
	} finally {
		await close();
	}
});

test('suppresses tracking and forgets the reference on denied storage, GPC, DNT, automation and preview origins', async () => {
	const { site, doc, calls, click, close } = page();
	try {
		initializeMetrics(doc);
		const link = doc.createElement('a');
		link.href = consoleUrl;
		doc.body.append(link);
		site.localStorage.setItem('hotaisle:analytics', 'denied');
		expect(click(link)).toBe(consoleUrl);
		expect(site.sessionStorage.length).toBe(0);
		site.localStorage.clear();
		for (const [key, value] of [
			['doNotTrack', '1'],
			['globalPrivacyControl', true],
			['webdriver', true],
		] as const) {
			Object.defineProperty(site.navigator, key, { configurable: true, value });
			expect(click(link)).toBe(consoleUrl);
			Object.defineProperty(site.navigator, key, { configurable: true, value: false });
		}
		Object.defineProperty(site, 'localStorage', {
			get() {
				throw new Error('disabled');
			},
		});
		expect(click(link)).toBe(consoleUrl);
		expect(calls.map((e) => e.type)).toEqual(['view']);
	} finally {
		await close();
	}
	const preview = page();
	try {
		preview.site.happyDOM.setURL('http://localhost:4190/');
		initializeMetrics(preview.doc);
		expect(preview.calls).toEqual([]);
	} finally {
		await preview.close();
	}
});

test('distinguishes successful copy from a button press, ignores clipboard and form contents, and classifies disclosures', async () => {
	const { doc, site, calls, click, close } = page('/import?model=private');
	try {
		initializeMetrics(doc);
		doc.body.innerHTML = `<section data-selection="private/path" data-model="private-slug">
      <button data-event="copy-prompt">private command</button><input data-event="search" value="private text">
      <details data-event="history"><summary>private details</summary></details>
      <a data-event="private-name" href="https://private.example/?token=private">private</a>
    </section>`;
		const button = doc.querySelector('button') as HTMLButtonElement;
		click(button);
		button.dispatchEvent(
			new site.Event('hotaisle:command-copied', { bubbles: true }) as unknown as Event
		);
		doc.querySelector('input')?.dispatchEvent(
			new site.Event('change', { bubbles: true }) as unknown as Event
		);
		click(doc.querySelector('summary') as Element);
		click(doc.querySelector('a') as Element);
		button.dispatchEvent(new site.Event('copy', { bubbles: true }) as unknown as Event);
		expect(calls.slice(1).map(({ type, id }) => [type, id])).toEqual([
			['click', 'copy-prompt'],
			['copy', 'copy-prompt'],
			['change', 'search'],
			['expand', 'history'],
			['click', 'link'],
			['copy', 'copy'],
		]);
		expect(JSON.stringify(calls)).not.toContain('private');
		expect(calls.slice(1).some((event) => event.visit)).toBe(false);
	} finally {
		await close();
	}
});

test('jumping to a comparison run after canonicalizing a model alias is not new demand', async () => {
	const { doc, site, calls, click, close } = page('/models/qwen4-35b-a3b');
	try {
		const path = '/models/qwen4-35b-a3b/1/vllm/vllm-qwen4-35b-a3b';
		doc.head.innerHTML = `<link rel="canonical" href="${origin}${path}">`;
		doc.body.innerHTML =
			'<article data-model="qwen4-35b-a3b" data-selection="vllm-qwen4-35b-a3b"><a data-event="history" href="#run-historical-932b73bac2f47e9f">Config 1</a></article>';
		initializeMetrics(doc);
		site.history.replaceState(null, '', `${path}?tab=history&compare=1`);
		click(doc.querySelector('a') as HTMLAnchorElement);
		expect(calls[1]).toMatchObject({ type: 'click', id: 'history', target: 'local' });
		expect(calls[1]).not.toHaveProperty('start');
		expect(calls[1]).not.toHaveProperty('visit');
	} finally {
		await close();
	}
});

test('only training copies that actually run the experiment start a launch', async () => {
	const { doc, site, calls, close } = page('/training/tinygrad');
	try {
		const button = doc.createElement('button');
		button.dataset.event = 'copy-command';
		doc.body.append(button);
		initializeMetrics(doc);
		for (const step of ['download', 'check', 'original', 'patch', 'run', 'retry']) {
			const option = `pr45-${step}`;
			button.dataset.copy = option;
			button.dispatchEvent(
				new site.Event('hotaisle:command-copied', { bubbles: true }) as unknown as Event
			);
			const event = calls.at(-1);
			expect(event).toMatchObject({ type: 'copy', option });
			expect(Boolean(event?.visit)).toBe(step === 'run' || step === 'retry');
		}
	} finally {
		await close();
	}
});

test.each(['release', 'measured-recipe'])(
	'tracks model aliases, visible offers and %s copies without inventing an extra impression or launch',
	async (option) => {
		const { doc, site, calls, click, close } = page('/models/deepseek-r1-0528?token=private');
		try {
			const canonical = '/models/deepseek-r1-0528/4/sglang/sglang-deepseek-r1-0528';
			doc.head.innerHTML = `<link rel="canonical" href="${origin}${canonical}">`;
			doc.body.innerHTML = `<article data-model="deepseek-r1-0528" data-selection="sglang-deepseek-r1-0528">
      <a href="${consoleUrl}?gpus=4" data-event="console">Rent</a>
      <button data-event="copy-command" data-copy="${option}">Copy</button>
    </article>`;
			let show: (ratio: number) => void = () => {
				throw new Error('Missing observer');
			};
			Object.assign(site, {
				IntersectionObserver: class {
					private target: Element | undefined;

					constructor(callback: (entries: object[]) => void) {
						show = (ratio) => {
							if (this.target) {
								callback([
									{
										target: this.target,
										isIntersecting: true,
										intersectionRatio: ratio,
									},
								]);
							}
						};
					}

					observe(target: Element) {
						this.target = target;
					}

					disconnect() {
						this.target = undefined;
					}
				},
			});
			initializeMetrics(doc);
			show(0.25);
			show(0.75);
			const button = doc.querySelector('button') as HTMLElement;
			button.dispatchEvent(
				new site.Event('hotaisle:command-copied', { bubbles: true }) as unknown as Event
			);
			click(doc.querySelector('a') as HTMLAnchorElement);
			expect(calls.map((e) => e.type)).toEqual(['view', 'impression', 'copy', 'click']);
			expect(calls[1]).toMatchObject({ gpu: '4', selection: 'sglang-deepseek-r1-0528' });
			expect(calls[1]).not.toHaveProperty('visit');
			expect(calls[2]).toMatchObject({ option });
			expect(calls[2]).not.toHaveProperty('visit');
			expect(calls[3]).toMatchObject({
				counted: 'rent_view',
				start: '1',
				visit: calls[0].visit,
			});
			expect(JSON.stringify(calls)).not.toContain('private');
		} finally {
			await close();
		}
	}
);

test('falls back from deferred quota failure and permits only predefined filter values', async () => {
	const { doc, site, calls, close } = page();
	try {
		Object.assign(site, {
			fetchLater() {
				throw new Error('quota');
			},
		});
		initializeMetrics(doc);
		doc.body.innerHTML = `<select data-event="engine"><option>SGLang</option><option>ATOM</option><option>private</option></select>`;
		const select = doc.querySelector('select') as HTMLSelectElement;
		for (const index of [0, 1, 2]) {
			select.selectedIndex = index;
			select.dispatchEvent(new site.Event('change', { bubbles: true }) as unknown as Event);
		}
		expect(calls[1]).toMatchObject({ type: 'change', id: 'engine', option: 'sglang' });
		expect(calls[2]).toMatchObject({ type: 'change', id: 'engine', option: 'atom' });
		expect(calls[3]).not.toHaveProperty('option');
		expect(JSON.stringify(calls)).not.toContain('private');
	} finally {
		await close();
	}
});

test('calculator resets the public selection before custom lookup, keeping private inputs out of milestones', async () => {
	const { doc, site, calls, click, close } = page('/import');
	try {
		const calculator = doc.createElement('section');
		doc.body.append(calculator);
		if (!doc.defaultView) {
			throw new Error('Fixture is detached');
		}
		const analytics = initializeFitAnalytics(calculator, doc.defaultView);
		initializeMetrics(doc);
		analytics.recipe('sglang-deepseek-r1-0528');
		analytics.recipe();
		analytics.lookup('hugging_face', 'started');
		analytics.recipe('private/weights');
		analytics.search('private-weights');
		const button = doc.createElement('button');
		button.id = 'fit-command-copy';
		calculator.append(button);
		click(button);
		const copied = new site.Event('hotaisle:command-copied', { bubbles: true });
		button.dispatchEvent(copied as unknown as Event);
		expect(calls[0]).toMatchObject({ type: 'view', page: '/import', id: 'import' });
		expect(calls[1]).toMatchObject({ id: 'loaded', selection: 'sglang-deepseek-r1-0528' });
		expect(calls[2]).toMatchObject({ id: 'model_started', visit: calls[0].visit, start: '1' });
		expect(calls.at(-1)).toMatchObject({
			type: 'copy',
			id: 'copy-command',
			visit: calls[0].visit,
		});
		expect(JSON.stringify(calls.slice(2))).not.toMatch(privateSelection);
	} finally {
		await close();
	}
});
