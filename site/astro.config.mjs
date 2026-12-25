import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import remarkCallouts from './src/plugins/remark-callouts.mjs';
import artifacts from './src/integrations/artifacts.mjs';

// URL contract with the old Jekyll site: every page is a directory with a
// trailing slash (/posts/<slug>/), exactly as Jekyll + Chirpy emitted them.
export default defineConfig({
  site: 'https://www.kapilsharma.dev',
  trailingSlash: 'always',
  build: { format: 'directory' },
  markdown: {
    remarkPlugins: [remarkMath, remarkCallouts],
    rehypePlugins: [rehypeKatex],
    shikiConfig: {
      themes: { light: 'github-light', dark: 'github-dark' },
      defaultColor: false,
    },
  },
  integrations: [
    mdx(),
    sitemap(),
    // Raw Claude-generated HTML in ./artifacts is served at /claude-artifacts/,
    // byte-for-byte except for the injected shared theme + site header.
    artifacts({ dir: 'artifacts', base: '/claude-artifacts/' }),
  ],
});
