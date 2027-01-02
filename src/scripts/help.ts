export {};

// Keep links and native titles usable without JavaScript. The same term can
// occur many times in a history table; share its top-layer hint across rows.
const selector = 'a.docs-help[title]';
const hints = new Map<string, HTMLDivElement>();

function enhance(link: HTMLAnchorElement) {
	const { title } = link;
	let hint = hints.get(title);
	if (!hint) {
		hint = document.createElement('div');
		hint.id = `docs-hint-${hints.size}`;
		hint.className = 'docs-hint';
		hint.setAttribute('popover', 'hint');
		hint.setAttribute('role', 'tooltip');
		hint.textContent = title;
		document.body.append(hint);
		hints.set(title, hint);
	}
	link.setAttribute('aria-describedby', hint.id);
	link.setAttribute('interestfor', hint.id);
	// Avoid stacking a second browser tooltip on top of the styled one.
	link.removeAttribute('title');
}

for (const link of document.querySelectorAll<HTMLAnchorElement>(selector)) {
	enhance(link);
}

// Comparison tables render new cells when the user switches runs or loads.
const main = document.querySelector('main');
if (main) {
	const observer = new MutationObserver((records) => {
		for (const { addedNodes } of records) {
			for (const node of addedNodes) {
				if (!(node instanceof Element)) {
					continue;
				}
				if (node instanceof HTMLAnchorElement && node.matches(selector)) {
					enhance(node);
				}
				for (const link of node.querySelectorAll<HTMLAnchorElement>(selector)) {
					enhance(link);
				}
			}
		}
	});
	observer.observe(main, { childList: true, subtree: true });
}

// These patches are only needed on platforms missing the native APIs. Static
// imports would patch every browser, including ones with built-in support.
if (!('popover' in HTMLElement.prototype)) {
	await import('@oddbird/popover-polyfill');
}
if (!('interestForElement' in HTMLButtonElement.prototype)) {
	await import('interestfor');
}
