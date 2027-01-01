import { inlineCode } from '@/lib/inline-code.ts';

function addInlineCopy(code: HTMLElement): void {
	const doc = code.ownerDocument;
	const template = doc.querySelector<HTMLTemplateElement>('#inline-command-copy');
	if (!template) {
		throw new Error('Missing inline command copy template');
	}
	const controls = doc.importNode(template.content, true);
	const button = controls.querySelector('button');
	if (!button) {
		throw new Error('Missing inline command copy button');
	}
	button.dataset.copyCommandText = code.textContent;
	button.setAttribute('aria-label', `Copy command: ${code.textContent}`);
	code.append(controls);
}

export function renderInstruction(target: HTMLElement, text: string) {
	if (!text.includes('`')) {
		target.textContent = text;
		return;
	}
	const parts = inlineCode(text, (command) => {
		const code = target.ownerDocument.createElement('code');
		code.textContent = command;
		addInlineCopy(code);
		return code;
	});
	target.replaceChildren(...parts);
}

export function showCopyFeedback(button: HTMLButtonElement, status: 'success' | 'error') {
	const site = button.ownerDocument.defaultView;
	if (!site) {
		return;
	}
	const feedback =
		button.querySelector('[data-copy-feedback]') ??
		button.parentElement?.querySelector(':scope > [data-copy-feedback]') ??
		button;
	button.dataset.copyStatus = status;
	feedback.textContent = status === 'success' ? 'Copied' : 'Failed';
	if (button.dataset.copyResetTimeout) {
		site.clearTimeout(Number(button.dataset.copyResetTimeout));
	}
	button.dataset.copyResetTimeout = String(
		site.setTimeout(() => {
			delete button.dataset.copyStatus;
			feedback.textContent =
				feedback === button ? (button.dataset.copyDefaultLabel ?? 'Copy') : '';
			delete button.dataset.copyResetTimeout;
		}, 2000)
	);
}

export function initializeCopyCommandScript(doc: Document = document): void {
	const site = doc.defaultView;
	if (!site) {
		return;
	}
	const COPY_BUTTON_SELECTOR = '[data-copy-command-button]';
	const COPY_TEXT_ATTRIBUTE = 'data-copy-command-text';

	for (const code of doc.querySelectorAll<HTMLElement>('code[data-inline-command]')) {
		addInlineCopy(code);
	}

	doc.addEventListener('click', async ({ target }) => {
		if (!(target instanceof site.Element)) {
			return;
		}

		const button = target.closest(COPY_BUTTON_SELECTOR);
		if (!(button instanceof site.HTMLButtonElement)) {
			return;
		}

		const text = button.getAttribute(COPY_TEXT_ATTRIBUTE) ?? '';
		try {
			await site.navigator.clipboard.writeText(text);
		} catch {
			showCopyFeedback(button, 'error');
			return;
		}
		showCopyFeedback(button, 'success');
		if (text) {
			button.dispatchEvent(new site.Event('hotaisle:command-copied', { bubbles: true }));
		}
	});
}
