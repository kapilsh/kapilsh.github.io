// Serves folders outside public/ at fixed URL prefixes — in dev (middleware)
// and in the build (copied into dist/):
//
//   ../assets  → /assets/            the existing 160 MB of images/JS, used in
//                                    place (moves to public/ at cutover)
//   artifacts  → /claude-artifacts/  raw Claude-generated HTML; each page gets
//                                    the site shell injected (see below)
//
// Artifact pages are byte-for-byte except for:
//   1. theme-init.js at the top of <head> (shared light/dark, no flash)
//   2. tokens.css + chrome.css before </head> (site palette + fonts win over
//      the artifact's own copy of the same variables)
//   3. the site topbar + drawer sidebar after <body>, replacing the old
//      claude-artifacts nav bar; site footer + site.js before </body>
// meta.json in each artifact folder feeds the index page and is not served.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { HEAD_EARLY, HEAD_STYLES, BODY_END, SPRITE, sidebarHtml, topbarHtml, footerHtml } from '../chrome/chrome.mjs';

const TYPES = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
  '.gif': 'image/gif', '.webp': 'image/webp', '.ico': 'image/x-icon', '.mp4': 'video/mp4', '.webm': 'video/webm',
  '.pdf': 'application/pdf', '.woff2': 'font/woff2', '.py': 'text/plain; charset=utf-8', '.sh': 'text/plain; charset=utf-8',
  '.cu': 'text/plain; charset=utf-8', '.txt': 'text/plain; charset=utf-8',
};

// The nav bar + theme script every claude-artifacts page shipped with.
const LEGACY_NAV = /<div class="top"><div class="in">[\s\S]*?<\/div><\/div>\s*(<script>\(function\(\)\{[\s\S]*?osf:theme[\s\S]*?<\/script>)?/;

function artifactTitle(file, html) {
  try {
    const meta = JSON.parse(fs.readFileSync(path.join(path.dirname(file), 'meta.json'), 'utf8'));
    if (path.basename(file) === 'index.html') return meta.title;
  } catch {}
  return (html.match(/<title>([^<]*)<\/title>/i)?.[1] || path.basename(file, '.html')).trim();
}

export function transformArtifactHtml(html, pathname, title) {
  let out = html.replace(LEGACY_NAV, '');
  const early = `<script>document.documentElement.classList.add('ks-artifact')</script>` + HEAD_EARLY;
  out = /<head[^>]*>/i.test(out) ? out.replace(/<head[^>]*>/i, (m) => m + early) : early + out;
  out = /<\/head>/i.test(out) ? out.replace(/<\/head>/i, HEAD_STYLES + '</head>') : out.replace(/<body[^>]*>/i, (m) => HEAD_STYLES + m);
  // Artifacts put their side gutter on <body>; pull the topbar out to the
  // viewport edges. Measured after parse: their <style> often follows <body>.
  const bleed = `<script>(function(h){function f(){var s=getComputedStyle(document.body);` +
    `h.style.marginLeft='-'+s.paddingLeft;h.style.marginRight='-'+s.paddingRight;` +
    `h.style.marginTop=parseFloat(s.paddingTop)?'-'+s.paddingTop:''}` +
    `document.addEventListener('DOMContentLoaded',f);addEventListener('resize',f)})(document.currentScript.previousElementSibling)</script>`;
  const crumbs = [{ label: 'Artifacts', href: '/claude-artifacts/' }, { label: title }];
  out = out.replace(/<body[^>]*>/i, (m) => m + SPRITE + sidebarHtml(pathname) + topbarHtml(crumbs) + bleed);
  const end = footerHtml() + BODY_END;
  out = /<\/body>/i.test(out) ? out.replace(/<\/body>(?![\s\S]*<\/body>)/i, end + '</body>') : out + end;
  return out;
}

function* walk(dir, skip) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (skip(p, e)) continue;
    if (e.isDirectory()) yield* walk(p, skip);
    else yield p;
  }
}

export default function staticMounts(mounts) {
  let resolved;
  return {
    name: 'ks-static-mounts',
    hooks: {
      'astro:config:setup': ({ config }) => {
        const root = fileURLToPath(config.root);
        resolved = mounts.map((m) => ({ ...m, dir: path.resolve(root, m.dir) }));
      },
      'astro:server:setup': ({ server }) => {
        server.middlewares.use((req, res, next) => {
          const url = decodeURIComponent((req.url || '').split('?')[0]);
          const m = resolved.find((m) => url.startsWith(m.base));
          if (!m) return next();
          let rel = url.slice(m.base.length);
          if (rel === '' && !m.serveIndex) return next(); // e.g. /claude-artifacts/ is an Astro page
          if (rel === '' || rel.endsWith('/')) rel += 'index.html';
          const file = path.join(m.dir, rel);
          if (!file.startsWith(m.dir) || m.skip?.(file) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) return next();
          const ext = path.extname(file).toLowerCase();
          res.setHeader('Content-Type', TYPES[ext] || 'application/octet-stream');
          if (m.artifacts && ext === '.html') {
            const html = fs.readFileSync(file, 'utf8');
            return res.end(transformArtifactHtml(html, url, artifactTitle(file, html)));
          }
          fs.createReadStream(file).pipe(res);
        });
      },
      'astro:build:done': ({ dir: outDir, logger }) => {
        for (const m of resolved) {
          const out = path.join(fileURLToPath(outDir), m.base);
          let n = 0;
          for (const file of walk(m.dir, (p) => !!m.skip?.(p))) {
            const rel = path.relative(m.dir, file);
            const dest = path.join(out, rel);
            fs.mkdirSync(path.dirname(dest), { recursive: true });
            if (m.artifacts && file.endsWith('.html')) {
              const html = fs.readFileSync(file, 'utf8');
              const pathname = m.base + rel.split(path.sep).join('/').replace(/index\.html$/, '');
              fs.writeFileSync(dest, transformArtifactHtml(html, pathname, artifactTitle(file, html)));
            } else fs.copyFileSync(file, dest);
            n++;
          }
          logger.info(`${m.base}: ${n} files`);
        }
      },
    },
  };
}
