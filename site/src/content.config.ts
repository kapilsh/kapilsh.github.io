import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

// Posts keep their Jekyll filenames (YYYY-MM-DD-slug.md); the id is the slug,
// which reproduces Jekyll's `permalink: /posts/:title/` exactly.
const posts = defineCollection({
  loader: glob({
    pattern: '**/*.{md,mdx}',
    base: './src/content/posts',
    generateId: ({ entry }) => entry.replace(/\.(md|mdx)$/, '').replace(/^\d{4}-\d{2}-\d{2}-/, ''),
  }),
  schema: z.object({
    title: z.string(),
    description: z.string().optional(),
    date: z.coerce.date(),
    categories: z.array(z.string()).default([]),
    tags: z.array(z.string()).default([]),
    pin: z.boolean().default(false),
    math: z.boolean().default(false),
    draft: z.boolean().default(false),
    author: z.string().optional(),
    last_modified_at: z.coerce.date().optional(),
  }),
});

// One folder per artifact: artifacts/<slug>/index.html (+ any assets) and a
// meta.json describing it for the /claude-artifacts/ index.
const artifacts = defineCollection({
  loader: glob({
    pattern: '*/meta.json',
    base: './artifacts',
    generateId: ({ entry }) => entry.split('/')[0],
  }),
  schema: z.object({
    title: z.string(),
    kind: z.string(),
    description: z.string(),
    tags: z.array(z.string()).default([]),
    date: z.coerce.date().optional(),
    updated: z.coerce.date().optional(),
    pages: z.array(z.string()).optional(), // page order for multi-page artifacts
  }),
});

export const collections = { posts, artifacts };
