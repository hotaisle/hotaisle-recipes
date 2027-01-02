import { strict as assert } from 'node:assert/strict';
import type { Element } from 'happy-dom';
import { Window } from 'happy-dom';
import { origin } from '../src/site.ts';

function text(value: string) {
	return value.replace(/\s+/gu, ' ').trim();
}

function inlineMarkdown(guide: string, node: Element) {
	const label = text(node.textContent);
	if (node.localName === 'a') {
		const href = node.getAttribute('href');
		assert(href, `Missing ${guide} link: ${label}`);
		const url = new URL(href, `${origin}/${guide}`);
		assert.equal(url.protocol, 'https:');
		return `[${label}](${url.href})`;
	}
	const mark = node.localName === 'code' ? '`' : '**';
	return `${mark}${label}${mark}`;
}

// Parse only at build time, in inert template content disconnected from the document.
export function guideMarkdown(
	guide: 'security' | 'import' | `models/${string}` | 'docs' | `docs/${string}`,
	html: string
) {
	const window = new Window({
		settings: {
			enableJavaScriptEvaluation: false,
			disableJavaScriptFileLoading: true,
			enableCSSFileLoading: false,
			enableImageFileLoading: false,
		},
	});
	try {
		const template = window.document.createElement('template');
		template.innerHTML = html;
		const page = template.content;
		function block(selector: string) {
			const value = page.querySelector(selector)?.textContent.trim();
			assert(value, `Missing ${guide} content: ${selector}`);
			return text(value);
		}
		const scope = guide === 'import' ? '#fit-wait' : 'main article';
		for (const item of page.querySelectorAll(`${scope} .sr-only, ${scope} svg`)) {
			item.remove();
		}
		for (const node of page.querySelectorAll(`${scope} a, ${scope} code, ${scope} strong`)) {
			node.textContent = inlineMarkdown(guide, node);
		}
		const title = block('main h1');
		const action = guide === 'import' ? title : `Open ${title}`;
		const sections = [`# ${title}`, `[${action} in your browser](${origin}/${guide})`];
		if (guide === 'import') {
			// The calculator renders hidden templates for different models. Publish only
			// instructions and assumptions, never a default price, command or fit result.
			const description = page
				.querySelector('meta[name="description"]')
				?.getAttribute('content');
			assert(description, 'Missing model import description');
			sections.push(
				description,
				block('#fit-wait'),
				`## ${block('#fit-memory-method summary')}`,
				block('#fit-estimate-note'),
				`Review [security and verification](${origin}/security) before renting.`
			);
		} else {
			const article = page.querySelector(scope);
			assert(article, `Missing ${guide} article`);
			if (guide === 'security') {
				assert(
					article.querySelector('#end-rental p') && article.querySelector('#privacy p'),
					'Missing security guidance'
				);
			}
			const selector = guide.startsWith('docs')
				? 'h2, h3, p:not(dd p, li p), li, dt, dd'
				: 'h2, p, .links a, .model-heading a, .overview a';
			const prefix: Record<string, string> = { h2: '## ', h3: '### ', dt: '### ', li: '- ' };
			for (const element of article.querySelectorAll(selector)) {
				const label = text(element.textContent);
				if (label) {
					sections.push(`${prefix[element.localName] ?? ''}${label}`);
				}
			}
		}
		return `${sections.join('\n\n')}\n`;
	} finally {
		window.close();
	}
}
