// Runs synchronously in <head> on every page (blog and artifacts) so the
// right palette applies before first paint. Modes: light | dark | (system).
(function () {
  var mode = null;
  try { mode = localStorage.getItem('ks:theme') || localStorage.getItem('osf:theme'); } catch (e) {}
  if (mode === 'light' || mode === 'dark') document.documentElement.setAttribute('data-theme', mode);
})();
