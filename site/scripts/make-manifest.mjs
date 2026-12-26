// Phase 0: snapshot every URL the OLD site serves, plus the heading anchors
// on each page, into url-manifest.json. This is the contract the new site
// is checked against (scripts/check-urls.mjs).
//
//   node scripts/make-manifest.mjs <jekyll _site dir> <claude-artifacts build dir>
import fs from 'node:fs';
import path from 'node:path';

const [siteDir = '../_site', artDir = '../../claude-artifacts/docs'] = process.argv.slice(2);
const pages = {};      // url -> [anchor ids]
const files = [];      // non-HTML urls (feeds, images, downloads)

function* walk(d) {
  for (const e of fs.readdirSync(d, { withFileTypes: true })) {
    const p = path.join(d, e.name);
    if (e.isDirectory()) yield* walk(p); else yield p;
  }
}
// related-label = Chirpy's "Further Reading" box (theme chrome, not content)
const ids = (html) => [...html.matchAll(/<h[1-6][^>]*\sid="([^"]+)"/g)].map((m) => m[1]).filter((id) => id !== 'related-label');
function add(root, prefix, filter = () => true) {
  for (const f of walk(root)) {
    const rel = path.relative(root, f).split(path.sep).join('/');
    if (!filter(rel)) continue;
    if (rel.endsWith('.html')) {
      const url = prefix + (rel === 'index.html' ? '' : rel.endsWith('/index.html') || rel === 'index.html' ? rel.replace(/index\.html$/, '') : rel);
      if (url.endsWith('404.html')) continue;
      pages[url] = ids(fs.readFileSync(f, 'utf8'));
    } else files.push(prefix + rel);
  }
}

// Jekyll: every page + user content. Theme internals (Chirpy's own js/css/lib,
// the PWA worker) are not URLs anyone links to, so they're left out.
const THEME = /^(assets\/(js\/dist|lib|css\/jekyll-theme-chirpy|img\/favicons)|app\.min\.js|sw\.min\.js|CNAME)/;
add(siteDir, '/', (rel) => !THEME.test(rel));
// claude-artifacts: everything except the Vite-hashed bundle for its index.
add(artDir, '/claude-artifacts/', (rel) => !rel.startsWith('assets/'));

const out = { generated: new Date().toISOString(), pages, files: files.sort() };
fs.writeFileSync('url-manifest.json', JSON.stringify(out, null, 1));
console.log(`url-manifest.json: ${Object.keys(pages).length} pages, ${files.length} files`);
