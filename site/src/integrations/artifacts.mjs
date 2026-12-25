// Serves raw, Claude-generated HTML artifacts from ./artifacts/<slug>/ at
// /claude-artifacts/<slug>/ — in dev (middleware) and in the build (copy).
//
// Files are copied byte-for-byte, except that each .html page gets:
//   1. theme.js at the top of <head>   (shared light/dark state, no flash)
//   2. tokens.css + chrome.css before </head> (site palette wins over the
//      artifact's own copy of the same variables)
//   3. the site header/footer, replacing the old claude-artifacts nav bar
// meta.json in each folder is metadata for the index page and is not served.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { headerHtml, footerHtml } from '../chrome/chrome.mjs';

const SKIP = new Set(['meta.json', '.DS_Store']);
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.jpg': 'image/jpeg', '.py': 'text/plain; charset=utf-8', '.sh': 'text/plain; charset=utf-8',
  '.cu': 'text/plain; charset=utf-8',
};

// The nav bar + theme script every claude-artifacts page shipped with. The
// site header replaces both, so drop them when present (left alone otherwise).
const LEGACY_NAV = /<div class="top"><div class="in">[\s\S]*?<\/div><\/div>\s*(<script>\(function\(\)\{[\s\S]*?osf:theme[\s\S]*?<\/script>)?/;

export function transformArtifactHtml(html, pathname) {
  let out = html.replace(LEGACY_NAV, '');
  const early = `<script src="/scripts/theme.js"></script>`;
  const late = `<link rel="stylesheet" href="/styles/tokens.css"><link rel="stylesheet" href="/styles/chrome.css">`;
  out = /<head[^>]*>/i.test(out) ? out.replace(/<head[^>]*>/i, (m) => m + early) : early + out;
  out = /<\/head>/i.test(out) ? out.replace(/<\/head>/i, late + '</head>') : out.replace(/<body[^>]*>/i, (m) => late + m);
  // Artifacts put their side gutter on <body>; pull the header out to the
  // viewport edges so it lines up with the blog's full-bleed header.
  // (Measured after parse: artifacts often put their <style> after <body>.)
  const bleed = `<script>(function(h){function f(){var s=getComputedStyle(document.body);` +
    `h.style.marginLeft='-'+s.paddingLeft;h.style.marginRight='-'+s.paddingRight;` +
    `h.style.marginTop=parseFloat(s.paddingTop)?'-'+s.paddingTop:''}` +
    `document.addEventListener('DOMContentLoaded',f);addEventListener('resize',f)})(document.currentScript.previousElementSibling)</script>`;
  out = out.replace(/<body[^>]*>/i, (m) => m + headerHtml(pathname) + bleed);
  out = /<\/body>/i.test(out) ? out.replace(/<\/body>(?![\s\S]*<\/body>)/i, footerHtml() + '</body>') : out + footerHtml();
  return out;
}

function* walk(dir) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (SKIP.has(e.name)) continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) yield* walk(p);
    else yield p;
  }
}

export default function artifacts({ dir = 'artifacts', base = '/claude-artifacts/' } = {}) {
  let root;
  return {
    name: 'ks-artifacts',
    hooks: {
      'astro:config:setup': ({ config }) => {
        root = path.resolve(fileURLToPath(config.root), dir);
      },
      'astro:server:setup': ({ server }) => {
        server.middlewares.use((req, res, next) => {
          const url = decodeURIComponent((req.url || '').split('?')[0]);
          if (!url.startsWith(base)) return next();
          let rel = url.slice(base.length);
          if (rel === '' ) return next(); // the index page is an Astro route
          if (rel.endsWith('/')) rel += 'index.html';
          const file = path.join(root, rel);
          if (!file.startsWith(root) || SKIP.has(path.basename(file)) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
            // /claude-artifacts/<slug> without a slash → redirect like GitHub Pages does
            if (fs.existsSync(path.join(root, rel, 'index.html'))) { res.statusCode = 301; res.setHeader('Location', url + '/'); return res.end(); }
            return next();
          }
          const ext = path.extname(file);
          res.setHeader('Content-Type', TYPES[ext] || 'application/octet-stream');
          if (ext === '.html') return res.end(transformArtifactHtml(fs.readFileSync(file, 'utf8'), url));
          fs.createReadStream(file).pipe(res);
        });
      },
      'astro:build:done': ({ dir: outDir, logger }) => {
        const out = path.join(fileURLToPath(outDir), base);
        let n = 0;
        for (const file of walk(root)) {
          const rel = path.relative(root, file);
          const dest = path.join(out, rel);
          fs.mkdirSync(path.dirname(dest), { recursive: true });
          if (file.endsWith('.html')) {
            const pathname = base + rel.replace(/index\.html$/, '').split(path.sep).join('/');
            fs.writeFileSync(dest, transformArtifactHtml(fs.readFileSync(file, 'utf8'), pathname));
          } else fs.copyFileSync(file, dest);
          n++;
        }
        logger.info(`copied ${n} artifact files to ${base}`);
      },
    },
  };
}
