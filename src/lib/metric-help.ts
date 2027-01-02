import { glossaryTerm } from '@/lib/glossary.ts';

export function metricHelp(id: string) {
	const term = glossaryTerm(id);
	if (!term) {
		throw new Error(`No glossary entry for ${id}`);
	}
	return { href: term.href, title: `${term.label}: ${term.description}`, class: 'docs-help' };
}
