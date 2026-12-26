// Shell behaviour shared by blog pages and artifacts: theme switch, sidebar
// drawer, search, back-to-top, code copy, and contents scroll-spy.
(function () {
  var root = document.documentElement;
  function store(k, v) { try { if (v == null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch (e) {} }
  function stored() { try { return localStorage.getItem('ks:theme') || localStorage.getItem('osf:theme'); } catch (e) { return null; } }

  // ── theme ────────────────────────────────────────────────────────────
  var media = matchMedia('(prefers-color-scheme: dark)');
  function effective() { var t = root.getAttribute('data-theme'); return t || (media.matches ? 'dark' : 'light'); }
  function setMode(mode) {
    if (mode === 'system') { root.removeAttribute('data-theme'); store('ks:theme', null); store('osf:theme', null); }
    else { root.setAttribute('data-theme', mode); store('ks:theme', mode); store('osf:theme', mode); } // osf:theme keeps old artifacts in sync
    syncSwitch();
    document.dispatchEvent(new CustomEvent('themechange', { detail: effective() }));
  }
  function syncSwitch() {
    var mode = root.getAttribute('data-theme') || 'system';
    document.querySelectorAll('[data-theme-set]').forEach(function (b) { b.setAttribute('aria-checked', String(b.dataset.themeSet === mode)); });
  }
  syncSwitch();
  media.addEventListener && media.addEventListener('change', function () { document.dispatchEvent(new CustomEvent('themechange', { detail: effective() })); });

  // ── side panel toggle ────────────────────────────────────────────────
  function syncPanel() {
    var hidden = root.getAttribute('data-panel') === 'hidden';
    document.querySelectorAll('[data-panel-toggle]').forEach(function (b) {
      b.setAttribute('aria-pressed', String(hidden));
      var l = hidden ? 'Show side panel' : 'Hide side panel';
      b.setAttribute('aria-label', l); b.setAttribute('title', l);
    });
  }
  function togglePanel() {
    var hide = root.getAttribute('data-panel') !== 'hidden';
    if (hide) root.setAttribute('data-panel', 'hidden'); else root.removeAttribute('data-panel');
    store('ks:panel', hide ? 'hidden' : null);
    syncPanel();
    dispatchEvent(new Event('resize')); // artifact figures re-fit to the new width
  }
  syncPanel();

  // ── drawer ───────────────────────────────────────────────────────────
  var scrim = document.querySelector('.ks-scrim');
  function drawer(open) {
    root.classList.toggle('ks-drawer-open', open);
    if (scrim) scrim.hidden = !open;
    if (open) { var f = document.querySelector('.ks-sidebar a'); f && f.focus({ preventScroll: true }); }
  }

  document.addEventListener('click', function (e) {
    var t = e.target.closest ? e.target : e.target.parentElement;
    var b;
    if ((b = t.closest('[data-theme-set]'))) return setMode(b.dataset.themeSet);
    if (t.closest('[data-theme-cycle]')) return setMode(effective() === 'dark' ? 'light' : 'dark');
    if (t.closest('[data-panel-toggle]')) return togglePanel();
    if (t.closest('[data-drawer-open]')) return drawer(true);
    if (t.closest('[data-drawer-close]')) return drawer(false);
    if (t.closest('[data-back-top]')) return scrollTo({ top: 0, behavior: 'smooth' });
    if ((b = t.closest('[data-copy]'))) return copyCode(b);
    if ((b = t.closest('[data-copy-link]'))) return copyText(location.href.split('#')[0], b);
    if (!t.closest('.ks-search')) closeSearch();
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') { drawer(false); closeSearch(true); }
    var typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement && document.activeElement.tagName) || (document.activeElement && document.activeElement.isContentEditable);
    if (!typing && (e.key === '/' || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k'))) {
      if (input) { e.preventDefault(); openSearch(); }
    }
  });

  // ── back to top ──────────────────────────────────────────────────────
  var top = document.querySelector('[data-back-top]');
  if (top) addEventListener('scroll', function () { top.hidden = scrollY < 600; }, { passive: true });

  // ── copy ─────────────────────────────────────────────────────────────
  function flash(btn) { btn.classList.add('copied'); setTimeout(function () { btn.classList.remove('copied'); }, 1400); }
  function copyText(text, btn) {
    (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject()).then(function () { flash(btn); }, function () {
      var ta = document.createElement('textarea'); ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select(); try { document.execCommand('copy'); flash(btn); } catch (e) {} ta.remove();
    });
  }
  function copyCode(btn) {
    var pre = btn.closest('.code-block').querySelector('pre');
    var lines = pre.querySelectorAll('.line');
    copyText(lines.length ? Array.prototype.map.call(lines, function (l) { return l.textContent; }).join('\n') : pre.textContent, btn);
  }

  // ── contents scroll-spy ──────────────────────────────────────────────
  var tocLinks = document.querySelectorAll('[data-toc] a[href^="#"]');
  // The current section is the last target whose top has scrolled past a line
  // just under the topbar. Works for heading targets (posts) and whole
  // <section> targets (artifacts) alike.
  if (tocLinks.length) {
    var map = {};
    tocLinks.forEach(function (a) { var id = decodeURIComponent(a.hash.slice(1)); (map[id] = map[id] || []).push(a); });
    var heads = Object.keys(map).map(function (id) { return document.getElementById(id); }).filter(Boolean);
    var current = null, ticking = false;
    function mark(id) {
      if (id === current) return; current = id;
      tocLinks.forEach(function (a) { a.removeAttribute('aria-current'); });
      (map[id] || []).forEach(function (a) { a.setAttribute('aria-current', 'true'); var box = a.closest('.toc-scroll'); if (box) box.scrollTo({ top: a.offsetTop - box.clientHeight / 2 }); });
    }
    function spy() {
      ticking = false;
      var line = (parseFloat(getComputedStyle(root).getPropertyValue('--ks-top-h')) || 60) + 90;
      var cur = null;
      for (var i = 0; i < heads.length; i++) { if (heads[i].getBoundingClientRect().top <= line) cur = heads[i]; else break; }
      if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) cur = heads[heads.length - 1]; // bottom of page
      if (cur) mark(cur.id); else { current = null; tocLinks.forEach(function (a) { a.removeAttribute('aria-current'); }); }
    }
    addEventListener('scroll', function () { if (!ticking) { ticking = true; requestAnimationFrame(spy); } }, { passive: true });
    addEventListener('resize', spy);
    spy();
  }

  // ── search ───────────────────────────────────────────────────────────
  var input = document.getElementById('ks-search-input');
  var box = document.querySelector('.ks-search');
  var out = document.getElementById('ks-search-results');
  var index = null, loading = null, sel = -1;
  function load() {
    if (index) return Promise.resolve(index);
    return loading || (loading = fetch('/search.json').then(function (r) { return r.json(); }).then(function (d) {
      index = d.map(function (x) { x._t = norm(x.title); x._g = norm((x.tags || []).join(' ') + ' ' + (x.categories || []).join(' ')); x._d = norm(x.description || ''); x._c = norm(x.content || ''); return x; });
      return index;
    }));
  }
  function norm(s) { return s.toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, ''); }
  function escH(s) { return s.replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function hl(text, terms) {
    var h = escH(text);
    terms.forEach(function (t) { if (t.length > 1) h = h.replace(new RegExp('(' + t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'ig'), '<mark>$1</mark>'); });
    return h;
  }
  function snippet(x, terms) {
    var src = x.description || '';
    var c = x.content || '', i = -1;
    for (var k = 0; k < terms.length && i < 0; k++) i = norm(c).indexOf(terms[k]);
    if (i >= 0 && !terms.every(function (t) { return norm(src).indexOf(t) >= 0; })) src = (i > 40 ? '…' : '') + c.slice(Math.max(0, i - 40), i + 140) + '…';
    return src;
  }
  function search(q) {
    var terms = norm(q).split(/\s+/).filter(Boolean);
    if (!terms.length) return [];
    return index.map(function (x) {
      var s = 0;
      for (var i = 0; i < terms.length; i++) {
        var t = terms[i], w = 0;
        if (x._t.indexOf(t) >= 0) w += x._t.indexOf(t) === 0 ? 12 : 8;
        if (x._g.indexOf(t) >= 0) w += 5;
        if (x._d.indexOf(t) >= 0) w += 3;
        if (x._c.indexOf(t) >= 0) w += 1;
        if (!w) return null;
        s += w;
      }
      return { x: x, s: s };
    }).filter(Boolean).sort(function (a, b) { return b.s - a.s || (b.x.date || '').localeCompare(a.x.date || ''); }).slice(0, 12);
  }
  function render() {
    var q = input.value.trim();
    if (!q) { out.hidden = true; return; }
    load().then(function () {
      var terms = norm(q).split(/\s+/).filter(Boolean);
      var res = search(q); sel = -1;
      out.innerHTML = res.length ? res.map(function (r, i) {
        var x = r.x;
        return '<a href="' + x.url + '" role="option" data-i="' + i + '"><div class="ks-r-meta">' + escH(x.kind + (x.date ? ' · ' + x.date : '')) + '</div>' +
          '<div class="ks-r-title">' + hl(x.title, terms) + '</div><div class="ks-r-snip">' + hl(snippet(x, terms), terms) + '</div></a>';
      }).join('') : '<div class="ks-r-empty">No results for “' + escH(q) + '”</div>';
      out.hidden = false;
    });
  }
  function move(d) {
    var items = out.querySelectorAll('a'); if (!items.length) return;
    sel = (sel + d + items.length) % items.length;
    items.forEach(function (a, i) { a.setAttribute('aria-selected', String(i === sel)); });
    items[sel].scrollIntoView({ block: 'nearest' });
  }
  function openSearch() { box.classList.add('ks-open'); input.focus(); load(); }
  function closeSearch(blur) { if (!box) return; out.hidden = true; if (!input.value) box.classList.remove('ks-open'); if (blur) input.blur(); }
  if (input) {
    input.addEventListener('focus', function () { load(); if (input.value.trim()) render(); });
    input.addEventListener('input', render);
    input.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowDown') { e.preventDefault(); move(1); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); move(-1); }
      else if (e.key === 'Enter') { var a = out.querySelectorAll('a')[Math.max(sel, 0)]; if (a) location.href = a.href; }
    });
    box.querySelector('.ks-search-box').addEventListener('click', function () { openSearch(); });
  }
})();
