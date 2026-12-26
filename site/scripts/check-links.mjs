// Every href/src in the built site (dist/) must resolve to a file, and every
// #anchor to an id on the target page. Run after `npm run build`.

import fs from 'node:fs';
import path from 'node:path';
import { parseHTML } from 'linkedom';
const DIST = path.resolve('dist');
// Served by their own GitHub Pages repos on the same domain, not this build.
const EXTERNAL_APPS = ['/shardlock/', '/perfessor/', '/cuda-quiz/', '/nano-shards/', '/memory_viz/'];
const files = fs.readdirSync(DIST, { recursive: true }).filter((f) => f.endsWith('.html'));
const idCache = new Map();
function ids(file) {
  if (!idCache.has(file)) idCache.set(file, new Set([...fs.readFileSync(file, 'utf8').matchAll(/\sid="([^"]+)"/g)].map((m) => m[1])));
  return idCache.get(file);
}
function resolveFile(urlPath) {
  let p = path.join(DIST, decodeURIComponent(urlPath));
  if (urlPath.endsWith('/')) p = path.join(p, 'index.html');
  if (fs.existsSync(p) && fs.statSync(p).isFile()) return p;
  if (fs.existsSync(path.join(p, 'index.html'))) return path.join(p, 'index.html');
  return null;
}
const broken = [], badAnchor = [], noSlash = new Set();
let checked = 0;
for (const f of files) {
  const html = fs.readFileSync(path.join(DIST, f), 'utf8');
  const { document } = parseHTML(html);
  const pageUrl = '/' + f.split(path.sep).join('/').replace(/index\.html$/, '');
  for (const el of document.querySelectorAll('[href], [src]')) {
    const raw = el.getAttribute('href') ?? el.getAttribute('src');
    if (!raw || /^(https?:|mailto:|tel:|data:|javascript:|#$)/.test(raw) || raw.startsWith('//')) continue;
    if (el.tagName === 'A' && el.closest('.gh-embed')) continue;
    const u = new URL(raw, 'https://x' + pageUrl);
    if (EXTERNAL_APPS.some((a) => u.pathname.startsWith(a))) continue;
    checked++;
    const target = resolveFile(u.pathname);
    if (!target) { broken.push(`${pageUrl}  →  ${raw}`); continue; }
    if (!u.pathname.endsWith('/') && !path.extname(u.pathname) && el.tagName === 'A') noSlash.add(`${pageUrl} → ${raw}`);
    if (u.hash && u.hash.length > 1 && target.endsWith('.html') && !ids(target).has(decodeURIComponent(u.hash.slice(1)))) badAnchor.push(`${pageUrl}  →  ${raw}`);
  }
}
console.log(`pages: ${files.length}  links/resources checked: ${checked}  broken: ${broken.length}  bad anchors: ${badAnchor.length}  links missing trailing slash: ${noSlash.size}`);
const uniq = (a) => [...new Set(a)];
if (broken.length) console.log('\nBROKEN\n  ' + uniq(broken).slice(0, 40).join('\n  '));
if (badAnchor.length) console.log('\nBAD ANCHORS\n  ' + uniq(badAnchor).slice(0, 40).join('\n  '));
if (noSlash.size) console.log('\nNO TRAILING SLASH (redirect hop)\n  ' + [...noSlash].slice(0, 20).join('\n  '));
