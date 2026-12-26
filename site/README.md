# Astro redesign — prototype

Lives in `site/` alongside the Jekyll site so nothing on `master` changes until cutover.
Needs Node ≥ 20.3 (Astro 5). Moving to Astro 7 needs Node ≥ 22.

```
npm install
npm run dev          # http://localhost:4321
npm run build        # → dist/
npm run check:urls   # new build vs. old site's url-manifest.json
```

Test in **both** `npm run dev` and `npm run build` — the dev compiler is stricter in places
(e.g. a literal `<script>` inside a frontmatter comment breaks dev but not build).
In dev, URLs without a trailing slash 404 by design (`trailingSlash: 'always'`);
GitHub Pages 301s them to the slash form in production.

## Layout

| Path | What |
|---|---|
| `public/styles/tokens.css` | **The** design tokens (palette, fonts, light/dark). Blog, viz and artifacts all use it. |
| `public/styles/chrome.css`, `src/chrome/chrome.mjs` | Shell — sidebar, topbar, search, footer. Same markup on blog pages and artifacts (where the sidebar is a drawer). |
| `public/scripts/theme-init.js`, `public/scripts/site.js` | Light/dark/system theme (key `ks:theme`, reads the old `osf:theme`), drawer, search, contents scroll-spy, code copy. |
| `src/lib/posts.ts` | Post ordering (pinned first), Jekyll-compatible tag/category slugs, related posts, read time. |
| `src/tools/` | MXFP4 / RoPE visualizer pages, verbatim from the old `_tabs/`. |
| `public/sw.min.js` | Kill switch for the old Chirpy PWA service worker. |
| `src/content/posts/` | Posts, Jekyll filenames kept. `YYYY-MM-DD-slug.md` → `/posts/slug/`. |
| `src/components/viz/` | Reusable interactive figures, imported from `.mdx` posts. |
| `artifacts/<slug>/` | Raw Claude-generated HTML + `meta.json`. Rendered as post-style pages at `/claude-artifacts/<slug>/` (and `…/<page>.html` for multi-page ones). |
| `src/lib/artifact-html.mjs` | Turns an artifact page into post parts: header (eyebrow/h1/lede), Contents (from its own nav), CSS scoped under `.artifact`, body. |
| `src/plugins/remark-callouts.mjs` | `{: .prompt-*}` (legacy) and `> [!NOTE]` callouts. |
| `src/integrations/static-mounts.mjs` | Serves `../assets` at `/assets/` (in place until cutover) and non-HTML artifact files; keeps `.html` page URLs exact. |

## Adding things

- **Post:** drop `YYYY-MM-DD-slug.md` in `src/content/posts/`. Use `.mdx` to import components.
- **Interactive figure:** `src/components/viz/Foo.astro` (markup + `<style>` + `<script>`) → `import Foo from '../../components/viz/Foo.astro'` → `<Foo />`. Use only `var(--…)` tokens for colour so it follows light/dark.
- **Artifact:** `artifacts/<slug>/index.html` + `artifacts/<slug>/meta.json` (`title`, `kind`, `description`, `tags`, `date`, optional `updated`, and `pages` order for multi-page ones). It renders like a post: its `.eyebrow`/`h1`/`.lede` become the header, its `nav.toc`/`nav.index` becomes the Contents panel, everything else (figures, scripts) stays. Index page updates itself.

## URL safety

`url-manifest.json` is a snapshot of every URL (and heading anchor) the old site serves
(`node scripts/make-manifest.mjs ../_site <claude-artifacts docs/ at origin/main>`). `check:urls` fails on
anything missing that isn't in `redirects.json` or `url-exceptions.json`. Regenerate the manifest from a fresh Jekyll
build before cutover.
