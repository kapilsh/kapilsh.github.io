// Turns a raw, self-contained Claude artifact page into the parts of a
// post-style page: header fields (kicker/title/lede), a Contents list, scoped
// CSS, and the body HTML. The artifact keeps its figures, interactive scripts
// and section structure; the site supplies the shell, header and Contents.
//
// What changes, and why:
//   • Its own section nav (nav.index / nav.toc) → becomes the site Contents
//     panel (scroll-spy included); the nav itself stays in the DOM, hidden,
//     because the artifact's own scripts may depend on it.
//   • Its hero eyebrow / h1 / lede → become the post header; removed from body.
//   • Its <style> → scoped under `.artifact`. Shared design tokens (--bg,
//     --ink, --accent, fonts…) are dropped so the site's values win; its own
//     variables (--host, --dist…) and their dark variants are kept.
//   • The old claude-artifacts nav bar + theme script → removed (site owns theme).
//   • Sticky elements pinned at top:0 → offset below the site topbar.
import fs from 'node:fs';
import { parseHTML } from 'linkedom';
import postcss from 'postcss';

const TOKENS = new Set(
  [...fs.readFileSync(new URL('../../public/styles/tokens.css', import.meta.url), 'utf8').matchAll(/(--[a-z0-9-]+)\s*:/g)].map((m) => m[1]),
);
const NAV_SEL = 'nav.index, nav.toc, nav#toc, nav[aria-label="Sections"], nav[aria-label="Contents"]';
const ROOT = '.artifact';

// ── CSS scoping ─────────────────────────────────────────────────────────────
// html/body/:root → .artifact; a theme qualifier on html/:root stays on :root.
function scopeSelector(sel) {
  const s = sel.trim();
  if (!s) return s;
  const m = s.match(/^(?:(html|:root)((?:\[[^\]]*\]|:not\([^)]*\))*)|((?:\[data-theme[^\]]*\])+))(?=[\s>+~,.#:[]|$)(.*)$/);
  if (m) {
    const qual = m[2] || m[3] || '';
    const rest = m[4] || '';
    const restScoped = rest.trim().replace(/^body\b/, '');
    return (qual ? `:root${qual} ` : '') + ROOT + (restScoped ? (/^[\s>+~]/.test(restScoped) ? restScoped : ' ' + restScoped.trim()) : '');
  }
  if (/^body\b/.test(s)) return ROOT + s.slice(4);
  return `${ROOT} ${s}`;
}
const BODY_DROP = /^(background|background-color|padding|padding-(left|right|top|bottom|block|inline)|margin|margin-(left|right|top|bottom|block|inline)|min-height|height|scroll-padding.*)$/;

export function scopeCss(css) {
  const root = postcss.parse(css);
  root.walkRules((rule) => {
    if (rule.parent?.type === 'atrule' && /keyframes$/i.test(rule.parent.name)) return;
    const original = rule.selectors;
    const isRootish = original.every((s) => /^(html|body|:root|\[data-theme)/.test(s.trim()));
    rule.selectors = original.map(scopeSelector);
    if (isRootish) {
      rule.walkDecls((d) => {
        if (d.prop.startsWith('--') && TOKENS.has(d.prop)) d.remove();            // site token wins
        else if (!d.prop.startsWith('--') && BODY_DROP.test(d.prop)) d.remove();   // page gutters/bg belong to the site
        else if (d.prop === 'color-scheme') d.remove();
      });
      if (!rule.nodes.length) rule.remove();
    }
    // Text fills the post column like a post does: drop reading-measure caps
    // (ch/em/rem) and page-container caps (≥ 600px). Small fixed widths
    // (tooltips, chips) and max-width:100% stay.
    rule.walkDecls(/^(max-width|max-inline-size)$/, (d) => {
      const v = d.value.trim();
      const px = v.match(/^(\d+(?:\.\d+)?)px$/);
      if (/^\d+(\.\d+)?(ch|em|rem)$/.test(v) || (px && +px[1] >= 600)) d.remove();
    });
    // sticky at the very top would slide under the site topbar
    if (rule.nodes?.some((d) => d.prop === 'position' && /sticky/.test(d.value))) {
      rule.walkDecls('top', (d) => { if (/^0(px)?$/.test(d.value.trim())) d.value = 'calc(var(--ks-top-h) + 12px)'; });
    }
  });
  root.walkAtRules('font-face', (a) => a.remove());
  return root.toString();
}

// ── HTML ────────────────────────────────────────────────────────────────────
const text = (el) => (el?.textContent || '').replace(/\s+/g, ' ').trim();
function cleanTocText(a) {
  const c = a.cloneNode(true);
  c.querySelectorAll('.n, .num').forEach((n) => n.remove());
  return text(c).replace(/^[\dA-Z✓]{1,2}\s*·\s*/, '');
}
function removeIfEmpty(el) {
  while (el && el.tagName !== 'BODY' && !el.children.length && !text(el)) { const p = el.parentElement; el.remove(); el = p; }
}

export function transformArtifact(html) {
  const { document } = parseHTML(html);
  const body = document.body;

  // Legacy claude-artifacts top bar: hidden, not removed — in some artifacts
  // the theme toggle and reading bar are wired up inside the same big script
  // that drives every figure, which would throw if #themeBtn/#readBar vanished.
  // (That code reads osf:theme, which the site keeps in sync, so themes agree.)
  body.querySelectorAll('div.top').forEach((d) => { if (d.querySelector('#themeBtn')) { d.setAttribute('hidden', ''); d.classList.add('artifact-legacy-bar'); } });
  // Small standalone theme scripts can go entirely.
  document.querySelectorAll('script').forEach((s) => {
    const src = s.textContent;
    if (src.length < 1500 && /themeBtn/.test(src) && /osf:theme/.test(src)) s.remove();
  });

  // styles (head and body) → one scoped sheet
  const css = [...document.querySelectorAll('style')].map((s) => { const t = s.textContent; s.remove(); return t; }).join('\n');
  body.querySelectorAll('title, meta, link[rel="stylesheet"]').forEach((e) => e.remove());

  // header fields
  const h1 = body.querySelector('h1');
  const eyebrow = body.querySelector('.eyebrow, .kicker');
  const lede = body.querySelector('p.lede');
  const header = { title: text(h1), kicker: text(eyebrow), lede: text(lede) };
  [eyebrow, h1, lede].forEach((el) => { if (el) { const p = el.parentElement; el.remove(); removeIfEmpty(p); } });

  // contents: prefer the artifact's own nav (authored order + wording)
  let toc = [];
  const nav = body.querySelector(NAV_SEL);
  if (nav) {
    toc = [...nav.querySelectorAll('a[href^="#"]')].map((a) => ({ slug: decodeURIComponent(a.getAttribute('href').slice(1)), text: cleanTocText(a), depth: 2 }));
    // Hidden, not removed: artifact scripts often drive their own scroll-spy
    // from this nav (e.g. links[id].classList…) and would throw without it.
    nav.setAttribute('hidden', '');
    nav.classList.add('artifact-legacy-nav');
    const parent = nav.parentElement;
    if (parent && parent !== body) parent.classList.add('artifact-unshell');
  }
  if (!toc.length) {
    toc = [...body.querySelectorAll('section[id]')].map((s) => {
      const h = s.querySelector('h2, h3'); if (!h) return null;
      const c = h.cloneNode(true); c.querySelectorAll('.num, .n').forEach((n) => n.remove());
      return { slug: s.id, text: text(c), depth: 2 };
    }).filter(Boolean);
  }
  toc = toc.filter((t) => t.slug && t.text && document.getElementById(t.slug));

  // <body> attributes: scripts may read them (e.g. data-mod="m2"). data-* and
  // friends go on the real <body>; the class goes on the .artifact wrapper so
  // scoped `body.x` rules (→ `.artifact.x`) still match.
  const bodyAttrs = {};
  let bodyClass = '';
  for (const { name, value } of [...body.attributes]) {
    if (name === 'class') bodyClass = value;
    else if (name !== 'style' && name !== 'id' && !name.startsWith('on')) bodyAttrs[name] = value;
  }

  const plain = body.cloneNode(true);
  plain.querySelectorAll('script, style, .artifact-legacy-bar, .artifact-legacy-nav').forEach((e) => e.remove());
  const words = text(plain).split(' ').length;
  const figures = body.querySelectorAll('svg[viewBox], canvas, figure').length;
  return {
    header, toc, words, figures, bodyAttrs, bodyClass,
    css: scopeCss(css) + `\n${ROOT} .artifact-legacy-bar, ${ROOT} .artifact-legacy-nav{display:none!important}\n/* the post header replaces the hero's title block; drop the space it left */\n${ROOT} .hero, ${ROOT} main, ${ROOT} .artifact-unshell{padding-top:0!important;margin-top:0!important}\n${ROOT} main, ${ROOT} .artifact-unshell{padding-bottom:0!important}\n${ROOT} .artifact-unshell{display:block!important;max-width:none!important;margin-inline:0!important;padding-inline:0!important;grid-template-columns:none!important}`,
    html: body.innerHTML,
    bodyText: text(plain),
  };
}
