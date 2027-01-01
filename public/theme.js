// This same-origin script runs before styles paint. System mode needs no saved value.
(() => {
	const key = 'hotaisle:recipes-theme';
	const root = document.documentElement;
	const scheme = document.querySelector('meta[name="color-scheme"]');
	const tint = document.querySelector('meta[name="theme-color"]');
	const system = matchMedia('(prefers-color-scheme: dark)');
	let picker, toggle;

	function apply(value) {
		const preference = value === 'light' || value === 'dark' ? value : 'system';
		const dark = preference === 'system' ? system.matches : preference === 'dark';
		root.dataset.theme = preference;
		scheme.content = preference === 'system' ? 'light dark' : preference;
		tint.content = dark ? '#0e0f11' : '#ffffff';
		if (picker) {
			picker.value = preference;
			picker.options[0].text = `System (${system.matches ? 'dark' : 'light'})`;
			toggle.title = dark ? 'Switch to light mode' : 'Switch to dark mode';
			toggle.setAttribute('aria-label', toggle.title);
		}
	}

	function restore() {
		let value = root.dataset.theme;
		try {
			value = localStorage.getItem(key);
		} catch {
			/* Keep the in-page choice. */
		}
		apply(value);
	}

	function choose(value) {
		apply(value);
		try {
			if (value === 'system') {
				localStorage.removeItem(key);
			} else {
				localStorage.setItem(key, value);
			}
		} catch {
			/* Storage can be disabled. The current page still switches. */
		}
	}

	restore();
	// The HTML includes every panel for readers without JavaScript. Select the
	// initial view before the deferred tab and calculator modules arrive.
	if (document.currentScript.dataset.recipe) {
		const query = new URLSearchParams(location.search);
		const { hash } = location;
		const history = hash
			? hash === '#history' || hash === '#compare' || hash.startsWith('#run-')
			: query.get('tab') === 'history' || (!query.has('tab') && query.get('compare') === '1');
		root.dataset.initialView = history ? 'history' : 'details';
		if (hash === '#compare' || (!hash && history && query.get('compare') === '1')) {
			root.dataset.initialCompare = '';
		}
		if (query.has('prompt') || hash.startsWith('#prompt-')) {
			root.dataset.initialPrompt = '';
		}
		if (
			location.search &&
			document.currentScript.dataset.recipe.split(' ').some((field) => query.has(field))
		) {
			root.dataset.initialSettings = '';
		}
	}
	document.addEventListener('click', (event) => {
		if (!event.target.closest('#theme-toggle')) {
			return;
		}
		const os = system.matches ? 'dark' : 'light';
		const current = root.dataset.theme === 'system' ? os : root.dataset.theme;
		const next = current === 'dark' ? 'light' : 'dark';
		choose(next === os ? 'system' : next);
	});
	system.addEventListener('change', () => apply(root.dataset.theme));
	window.addEventListener('storage', (event) => {
		if (event.key === key || event.key === null) {
			restore();
		}
	});
	window.addEventListener('pageshow', (event) => {
		if (event.persisted) {
			restore();
		}
	});
	document.addEventListener('DOMContentLoaded', () => {
		picker = document.querySelector('#theme');
		toggle = document.querySelector('#theme-toggle');
		apply(root.dataset.theme);
		picker.addEventListener('change', () => choose(picker.value));
		picker.parentElement.hidden = false;
	});
})();
