// The site shell — sidebar, topbar, footer — as plain HTML strings, so the
// exact same markup is rendered by Astro layouts AND injected into raw
// artifact HTML at build time (src/integrations/static-mounts.mjs).
// Behaviour (theme, drawer, search, TOC) lives in /scripts/site.js.
import { ICONS, SPRITE, ksMark } from './icons.mjs';

export const SITE = {
  title: 'Kapil Sharma',
  tagline: 'Making GPUs Go Brrr',
  description: 'Technical blog of Kapil Sharma — GPU kernels, compilers, PyTorch and distributed training.',
  avatar: '/assets/profile_avatar.jpg',
  author: 'Kapil Sharma',
};

export const NAV = [
  { href: '/', label: 'Home', icon: 'mark', match: (p) => p === '/' || /^\/page\d+\/$/.test(p) },
  { href: '/claude-artifacts/', label: 'AI Artifacts', icon: 'flask' },
  { href: '/categories/', label: 'Categories', icon: 'categories' },
  { href: '/tags/', label: 'Tags', icon: 'tags' },
  { href: '/archives/', label: 'Archives', icon: 'archives' },
  { href: '/mxfp4/', label: 'MXFP4 Visualizer', icon: 'mxfp4' },
  { href: '/rope/', label: 'RoPE Visualizer', icon: 'rope' },
  { href: '/about/', label: 'About', icon: 'about' },
];

// Standalone apps: separate GitHub Pages project sites under the same domain,
// so they are not part of this build. Full URLs on purpose (as the old Jekyll
// sidebar did): root-relative ones would 404 in local dev/preview builds.
// (AI Artifacts, formerly a separate app too, now lives in this repo — see NAV.)
export const APPS = [
  { href: 'https://www.kapilsharma.dev/shardlock/', label: 'Shardlock', icon: 'shardlock' },
  { href: 'https://www.kapilsharma.dev/perfessor/', label: 'Perfessor', icon: 'perfessor' },
  { href: 'https://www.kapilsharma.dev/cuda-quiz/', label: 'CUDA Quiz', icon: 'cuda' },
  { href: 'https://www.kapilsharma.dev/nano-shards/', label: 'Nano Shards', icon: 'nano' },
  { href: 'https://www.kapilsharma.dev/memory_viz/', label: 'Memory Viz', icon: 'memory' },
];

export const SOCIAL = [
  { href: 'https://github.com/kapilsh', label: 'GitHub', icon: 'github' },
  { href: 'https://twitter.com/kapil_sh_', label: 'X (Twitter)', icon: 'x' },
  { href: 'https://www.linkedin.com/in/sharma-k/', label: 'LinkedIn', icon: 'linkedin' },
  { href: '/feed.xml', label: 'RSS feed', icon: 'rss', self: true },
];

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const isActive = (n, p) => (n.match ? n.match(p) : p.startsWith(n.href));
const navItem = (n, p) =>
  `<li><a class="ks-nav-link" href="${n.href}"${isActive(n, p) ? ' aria-current="page"' : ''}>` +
  (n.icon === 'mark' ? ksMark('ks-ico ks-mark') : ICONS[n.icon]) +
  `<span>${esc(n.label)}</span></a></li>`;

const themeSwitch = () =>
  `<div class="ks-theme-switch" role="radiogroup" aria-label="Colour theme">` +
  [['light', 'sun', 'Light'], ['dark', 'moon', 'Dark'], ['system', 'monitor', 'System']]
    .map(([m, i, l]) => `<button type="button" role="radio" data-theme-set="${m}" title="${l}" aria-label="${l}">${ICONS[i]}</button>`)
    .join('') +
  `</div>`;

export function sidebarHtml(pathname = '/') {
  return `<aside class="ks-sidebar" id="ks-sidebar" aria-label="Sidebar">` +
    `<div class="ks-side-scroll">` +
    `<header class="ks-profile">` +
    `<a class="ks-avatar" href="/"><img src="${SITE.avatar}" width="112" height="112" alt="${esc(SITE.author)}" loading="eager"></a>` +
    `<a class="ks-site-title" href="/">${esc(SITE.title)}</a>` +
    `<p class="ks-site-sub">${esc(SITE.tagline)}</p>` +
    `</header>` +
    `<nav aria-label="Site"><ul class="ks-nav">${NAV.map((n) => navItem(n, pathname)).join('')}</ul>` +
    `<p class="ks-nav-label">Apps</p>` +
    `<ul class="ks-nav">${APPS.map((n) => navItem(n, pathname)).join('')}</ul></nav>` +
    `</div>` +
    `<div class="ks-side-bottom">${themeSwitch()}<span class="ks-sep"></span>` +
    SOCIAL.map((s) => `<a class="ks-social" href="${s.href}" aria-label="${s.label}" title="${s.label}"${s.self ? '' : ' target="_blank" rel="noopener noreferrer"'}>${ICONS[s.icon]}</a>`).join('') +
    `</div></aside>` +
    `<div class="ks-scrim" data-drawer-close hidden></div>`;
}

// crumbs: [{ label, href? }] after "Home". The last crumb is the current page.
export function topbarHtml(crumbs = []) {
  const trail = [{ label: 'Home', href: crumbs.length ? '/' : undefined }, ...crumbs];
  const bc = trail.map((c, i) =>
    (i ? `<span class="ks-bc-sep">${ICONS.chevron}</span>` : '') +
    (c.href && i < trail.length - 1 ? `<a href="${c.href}">${esc(c.label)}</a>` : `<span aria-current="page">${esc(c.label)}</span>`)).join('');
  return `<header class="ks-topbar"><div class="ks-topbar-in">` +
    `<button type="button" class="ks-icon-btn ks-menu-btn" data-drawer-open aria-label="Open menu" aria-controls="ks-sidebar">${ICONS.menu}</button>` +
    `<nav class="ks-breadcrumb" aria-label="Breadcrumb">${ksMark('ks-ico ks-mark')}${bc}</nav>` +
    `<div class="ks-search" role="search">` +
    `<label class="ks-search-box">${ICONS.search}<input type="search" id="ks-search-input" placeholder="Search…" autocomplete="off" spellcheck="false" aria-label="Search posts and artifacts" aria-controls="ks-search-results"><kbd>/</kbd></label>` +
    `<div class="ks-search-results" id="ks-search-results" role="listbox" hidden></div>` +
    `</div>` +
    `<button type="button" class="ks-panel-toggle" data-panel-toggle aria-controls="ks-panel" aria-pressed="false" aria-label="Hide side panel" title="Hide side panel">${ICONS.panelClose}${ICONS.panelOpen}</button>` +
    `<button type="button" class="ks-icon-btn ks-theme-quick" data-theme-cycle aria-label="Toggle colour theme" title="Toggle colour theme">${ICONS.sun}${ICONS.moon}</button>` +
    `</div></header>`;
}

export function footerHtml() {
  return `<footer class="ks-footer"><div class="ks-footer-in">` +
    `<p>© ${new Date().getFullYear()} <a href="https://twitter.com/kapil_sh_">${esc(SITE.author)}</a>. Some rights reserved.</p>` +
    `<p>Posts are licensed under <a href="https://creativecommons.org/licenses/by/4.0/" rel="license">CC BY 4.0</a> by the author.</p>` +
    `</div></footer>` +
    `<button type="button" class="ks-back-top" data-back-top aria-label="Back to top" hidden>${ICONS.up}</button>`;
}

// <head> tags shared by blog pages and artifacts. theme-init.js is tiny and
// synchronous so the palette is right before first paint.
export const HEAD_EARLY = `<script src="/scripts/theme-init.js"></script>`;
export const HEAD_STYLES =
  `<link rel="preload" href="/fonts/source-sans-3.woff2" as="font" type="font/woff2" crossorigin>` +
  `<link rel="stylesheet" href="/styles/tokens.css"><link rel="stylesheet" href="/styles/chrome.css">` +
  `<link rel="icon" href="/assets/img/favicons/favicon-32x32.png" sizes="32x32">` +
  `<link rel="apple-touch-icon" href="/assets/img/favicons/apple-touch-icon.png">`;
export const BODY_END = `<script src="/scripts/site.js" defer></script>`;
export { SPRITE };
