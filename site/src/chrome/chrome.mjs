// The site header/footer as plain HTML strings, so the exact same markup is
// rendered by Astro layouts AND injected into raw artifact HTML at build time.
export const NAV = [
  { href: '/', label: 'Posts', match: (p) => p === '/' || p.startsWith('/posts/') },
  { href: '/claude-artifacts/', label: 'Artifacts', match: (p) => p.startsWith('/claude-artifacts/') },
  { href: '/about/', label: 'About', match: (p) => p.startsWith('/about/') },
];

export function headerHtml(pathname = '/') {
  const links = NAV.map(
    (n) => `<a href="${n.href}"${n.match(pathname) ? ' aria-current="page"' : ''}>${n.label}</a>`,
  ).join('');
  return `<header class="ks-top"><div class="ks-in">` +
    `<a class="ks-brand" href="/">Kapil Sharma <small>Making GPUs Go Brrr</small></a>` +
    `<nav class="ks-nav">${links}</nav><span class="ks-sp"></span>` +
    `<button class="ks-theme" type="button" data-theme-toggle title="Toggle light/dark" aria-label="Toggle light/dark">◐<span class="ks-theme-label"> Theme</span></button>` +
    `</div></header>`;
}

export function footerHtml() {
  return `<footer class="ks-foot"><div class="ks-in">` +
    `<span>© ${new Date().getFullYear()} Kapil Sharma</span>` +
    `<a href="https://github.com/kapilsh">GitHub</a>` +
    `<a href="https://twitter.com/kapil_sh_">Twitter</a>` +
    `<a href="https://www.linkedin.com/in/sharma-k">LinkedIn</a>` +
    `<a href="/feed.xml">RSS</a>` +
    `</div></footer>`;
}

// Tags placed at the top of <head> on every page (blog and artifact).
export const HEAD_TAGS =
  `<link rel="stylesheet" href="/styles/tokens.css">` +
  `<link rel="stylesheet" href="/styles/chrome.css">` +
  `<script src="/scripts/theme.js"></script>`;
