import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import remarkCallouts from './src/plugins/remark-callouts.mjs';
import rehypeCodeBlocks from './src/plugins/rehype-code-blocks.mjs';
import staticMounts from './src/integrations/static-mounts.mjs';

const junk = (p) => /(^|\/)(\.DS_Store|meta\.json)$/.test(p);

// URL contract with the old Jekyll site: every page is a directory with a
// trailing slash (/posts/<slug>/), exactly as Jekyll + Chirpy emitted them.
export default defineConfig({
  site: 'https://www.kapilsharma.dev',
  trailingSlash: 'always',
  build: { format: 'directory' },
  markdown: {
    remarkPlugins: [remarkMath, remarkCallouts],
    rehypePlugins: [
      // `\\` inside a display `equation` is ignored by KaTeX — and was by MathJax on
      // the old site too (see gram-schmidt-procedure), so that one check is muted.
      [rehypeKatex, { strict: (code) => (code === 'newLineInDisplayMode' ? 'ignore' : 'warn') }],
      rehypeCodeBlocks,
    ],
    shikiConfig: {
      themes: { light: 'github-light', dark: 'github-dark' },
      defaultColor: false,
    },
  },
  integrations: [
    mdx(),
    sitemap({
      filter: (page) => !page.endsWith('/404/'),
      // artifact pages keep their old .html URLs (see static-mounts)
      serialize: (item) => ({ ...item, url: item.url.replace(/\.html\/$/, '.html') }),
    }),
    staticMounts([
      // Existing images/scripts, used in place until cutover moves them into public/.
      // Chirpy's own vendored bundles (lib/, js/dist/) are not content and stay behind.
      { dir: '../assets', base: '/assets/', skip: (p) => junk(p) || /\/assets\/(lib|js\/dist)(\/|$)/.test(p) },
      // Artifact files (drills, images). Their HTML pages are Astro routes; `pages`
      // routes /claude-artifacts/…/x.html requests to them in dev.
      { dir: 'artifacts', base: '/claude-artifacts/', pages: true, skip: (p) => junk(p) || p.endsWith('.html') },
    ]),
  ],
});
