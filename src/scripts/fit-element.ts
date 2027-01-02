export function element<T extends HTMLElement = HTMLElement>(doc: Document, id: string): T {
	const node = doc.querySelector<T>(`#fit-${id}`);
	if (!node) {
		throw new Error(`Missing model calculator element: ${id}`);
	}
	return node;
}

// Only the help for the comparison controls needs to reach the browser.
export function metricLink(doc: Document, id: string, label: string) {
	const terms = element<HTMLTemplateElement>(doc, 'terms').content;
	const source = terms.querySelector<HTMLAnchorElement>(`[data-term="${id}"]`);
	if (!source) {
		throw new Error(`Missing history term: ${id}`);
	}
	const link = source.cloneNode(false) as HTMLAnchorElement;
	link.textContent = label;
	return link;
}
