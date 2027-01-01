// This same-origin script runs before styles paint. System mode needs no saved value.
(() => {
  const key = 'hotaisle:recipes-theme';
  const root = document.documentElement;
  const scheme = document.querySelector('meta[name="color-scheme"]');
  const tint = document.querySelector('meta[name="theme-color"]');
  const system = matchMedia('(prefers-color-scheme: dark)');
  let picker;

  function apply(value) {
    const preference = value === 'light' || value === 'dark' ? value : 'system';
    const dark = preference === 'system' ? system.matches : preference === 'dark';
    root.dataset.theme = preference;
    scheme.content = preference === 'system' ? 'light dark' : preference;
    tint.content = dark ? '#0e0f11' : '#ffffff';
    if (picker) {
      picker.value = preference;
      picker.options[0].text = `System (${system.matches ? 'dark' : 'light'})`;
      picker.title = `Theme: ${picker.selectedOptions[0].text}`;
    }
  }

  function restore() {
    let value = root.dataset.theme;
    try { value = localStorage.getItem(key); } catch { /* Keep the in-page choice. */ }
    apply(value);
  }

  restore();
  system.addEventListener('change', () => apply(root.dataset.theme));
  window.addEventListener('storage', event => {
    if (event.key === key || event.key === null) restore();
  });
  window.addEventListener('pageshow', event => { if (event.persisted) restore(); });
  document.addEventListener('DOMContentLoaded', () => {
    picker = document.getElementById('theme');
    apply(root.dataset.theme);
    picker.addEventListener('change', () => {
      apply(picker.value);
      try {
        if (picker.value === 'system') localStorage.removeItem(key);
        else localStorage.setItem(key, picker.value);
      } catch { /* Site storage can be disabled. */ }
    });
  });
})();
