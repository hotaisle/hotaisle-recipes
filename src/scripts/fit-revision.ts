import type { RevisionSource } from '@/lib/fit-history.ts';
import { checkpointUrl } from '@/lib/recipe-memory.ts';

const REPOSITORY = /^[\w-]+\/[\w-][\w.-]*$/u;
const PINNED_REVISION = /^[\da-f]{7,64}$/iu;

export function revisionUrl({ checkpoint, revision, modelScope }: RevisionSource) {
	if (!(REPOSITORY.test(checkpoint) && PINNED_REVISION.test(revision))) {
		return;
	}
	return modelScope
		? `https://modelscope.cn/models/${checkpoint}/files?Revision=${revision}`
		: `${checkpointUrl(checkpoint)}/tree/${revision}`;
}

export function appendRevision(target: HTMLElement, source: RevisionSource, compact = false) {
	const { checkpoint, revision } = source;
	const href = revisionUrl(source);
	if (!href) {
		target.append(revision);
		return;
	}
	const link = target.ownerDocument.createElement('a');
	link.className =
		'inline-block max-w-[14ch] truncate align-bottom font-mono text-sm underline hover:text-hot-orange-contrast @md:max-w-none';
	link.title = revision;
	link.href = href;
	link.dataset.event = 'source';
	link.target = '_blank';
	link.rel = 'noopener';
	link.textContent = compact ? revision.slice(0, 10) : revision;
	link.setAttribute('aria-label', `${checkpoint} revision ${revision} (opens in a new tab)`);
	target.append(link);
}
