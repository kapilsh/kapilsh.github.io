// Serves folders outside public/ at fixed URL prefixes — in dev (middleware)
// and in the build (copied into dist/):
//
//   ../assets  → /assets/            the existing images/JS, used in place
//                                    (they move into public/ at cutover)
//   artifacts  → /claude-artifacts/  non-HTML artifact files (drills, images).
//                                    Artifact HTML pages are Astro routes
//                                    (src/pages/claude-artifacts/[...path].astro).
//
// Also keeps old `.html` page URLs (e.g. /claude-artifacts/x/m1-machine.html)
// exact: Astro emits those as `m1-machine.html/index.html`, so after the build
// they are moved to `m1-machine.html`, and in dev the request is routed to them.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const TYPES = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
  '.gif': 'image/gif', '.webp': 'image/webp', '.ico': 'image/x-icon', '.mp4': 'video/mp4', '.webm': 'video/webm',
  '.pdf': 'application/pdf', '.woff2': 'font/woff2', '.py': 'text/plain; charset=utf-8', '.sh': 'text/plain; charset=utf-8',
  '.cu': 'text/plain; charset=utf-8', '.txt': 'text/plain; charset=utf-8',
};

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
          const [rawPath, query = ''] = (req.url || '').split('?');
          const url = decodeURIComponent(rawPath);
          // /…/page.html → the Astro route that renders it
          if (url.endsWith('.html') && !url.endsWith('/index.html') && resolved.some((m) => m.pages && url.startsWith(m.base))) {
            req.url = rawPath + '/' + (query ? '?' + query : '');
            return next();
          }
          const m = resolved.find((m) => url.startsWith(m.base));
          if (!m) return next();
          const rel = url.slice(m.base.length);
          if (!rel || rel.endsWith('/')) return next();
          const file = path.join(m.dir, rel);
          if (!file.startsWith(m.dir) || m.skip?.(file) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) return next();
          res.setHeader('Content-Type', TYPES[path.extname(file).toLowerCase()] || 'application/octet-stream');
          fs.createReadStream(file).pipe(res);
        });
      },
      'astro:build:done': ({ dir: outDir, logger }) => {
        const dist = fileURLToPath(outDir);
        for (const m of resolved) {
          const out = path.join(dist, m.base);
          let n = 0;
          for (const file of walk(m.dir, (p) => !!m.skip?.(p))) {
            const dest = path.join(out, path.relative(m.dir, file));
            fs.mkdirSync(path.dirname(dest), { recursive: true });
            fs.copyFileSync(file, dest);
            n++;
          }
          logger.info(`${m.base}: ${n} files`);
        }
        // foo.html/index.html → foo.html
        let moved = 0;
        for (const f of walk(dist, () => false)) {
          const dir = path.dirname(f);
          if (path.basename(f) === 'index.html' && dir.endsWith('.html') && fs.readdirSync(dir).length === 1) {
            const html = fs.readFileSync(f);
            fs.rmSync(dir, { recursive: true });
            fs.writeFileSync(dir, html);
            moved++;
          }
        }
        if (moved) logger.info(`${moved} .html page(s) placed at their exact old URLs`);
      },
    },
  };
}
