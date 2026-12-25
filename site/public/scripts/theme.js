// Shared theme state for blog pages and artifacts. Loaded synchronously in
// <head> so the right palette applies before first paint (no flash).
(function () {
  var KEY = 'ks:theme', LEGACY = 'osf:theme'; // osf:theme = old claude-artifacts key
  function get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
  function set(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
  var root = document.documentElement;
  var saved = get(KEY) || get(LEGACY);
  if (saved === 'dark' || saved === 'light') root.setAttribute('data-theme', saved);

  function isDark() {
    var t = root.getAttribute('data-theme');
    return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  }
  document.addEventListener('click', function (e) {
    var btn = e.target.closest && e.target.closest('[data-theme-toggle]');
    if (!btn) return;
    var next = isDark() ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    set(KEY, next); set(LEGACY, next); // keep any un-migrated artifact in sync
    document.dispatchEvent(new CustomEvent('themechange', { detail: next }));
  });
})();
