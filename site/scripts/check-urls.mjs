// Checks the new build (dist/) against url-manifest.json:
//   • every old page URL resolves (as a page, or via redirects.json)
//   • every old heading anchor still exists on that page
//   • every old file URL (images, feed, downloads) is still served
//
//   node scripts/check-urls.mjs            # report
//   node scripts/check-urls.mjs --strict   # exit 1 on anything missing (CI)
//   node scripts/check-urls.mjs --only /posts/foo/,/claude-artifacts/x/  # scope
import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
const strict = args.includes('--strict');
const onlyIdx = args.indexOf('--only');
const only = onlyIdx >= 0 ? args[onlyIdx + 1].split(',') : null;
const inScope = (u) => !only || only.some((p) => u.startsWith(p));

const m = JSON.parse(fs.readFileSync('url-manifest.json', 'utf8'));
const redirects = fs.existsSync('redirects.json') ? JSON.parse(fs.readFileSync('redirects.json', 'utf8')) : {};
const exc = fs.existsSync('url-exceptions.json') ? JSON.parse(fs.readFileSync('url-exceptions.json', 'utf8')) : {};
const retired = exc.retired || {};
const okAnchor = (u, a) => (exc.anchors?.[u]?.ids || []).includes(a);
const DIST = 'dist';
const fileFor = (u) => path.join(DIST, u.endsWith('/') ? u + 'index.html' : u);
const ids = (html) => new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((x) => x[1]));

const missing = [], redirected = [], anchorLoss = [], gone = [];
let okPages = 0, okFiles = 0;
for (const [url, anchors] of Object.entries(m.pages)) {
  if (!inScope(url)) continue;
  const f = fileFor(url);
  if (!fs.existsSync(f)) { (retired[url] ? gone : redirects[url] ? redirected : missing).push(url); continue; }
  okPages++;
  const have = ids(fs.readFileSync(f, 'utf8'));
  const lost = anchors.filter((a) => !have.has(a) && !okAnchor(url, a));
  if (lost.length) anchorLoss.push([url, lost]);
}
for (const url of m.files) {
  if (!inScope(url)) continue;
  if (fs.existsSync(fileFor(url))) okFiles++;
  else (retired[url] ? gone : redirects[url] ? redirected : missing).push(url);
}

console.log(`pages ok: ${okPages}   files ok: ${okFiles}   redirected: ${redirected.length}   retired: ${gone.length}   missing: ${missing.length}   pages with lost anchors: ${anchorLoss.length}`);
if (missing.length) console.log('\nMISSING\n  ' + missing.slice(0, 60).join('\n  ') + (missing.length > 60 ? `\n  … +${missing.length - 60} more` : ''));
for (const [u, lost] of anchorLoss) console.log(`\nLOST ANCHORS ${u}\n  #` + lost.join('\n  #'));
if (strict && (missing.length || anchorLoss.length)) process.exit(1);
