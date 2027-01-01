export function elementById(id: string | null | undefined) {
	return id ? document.querySelector<HTMLElement>(`#${CSS.escape(id)}`) : null;
}

export function requiredElement<T extends HTMLElement = HTMLElement>(
	parent: ParentNode,
	selector: string
) {
	const node = parent.querySelector<T>(selector);
	if (!node) {
		throw new Error(`Missing element: ${selector}`);
	}
	return node;
}

export function requiredAttribute(node: Element, name: string) {
	const value = node.getAttribute(name);
	if (value === null) {
		throw new Error(`Missing attribute: ${name}`);
	}
	return value;
}
