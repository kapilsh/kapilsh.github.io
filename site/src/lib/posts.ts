import { getCollection, type CollectionEntry } from 'astro:content';

export type Post = CollectionEntry<'posts'>;

// Jekyll's `slugify` in its default mode (anything not a-z/0-9 becomes '-'), as used by jekyll-archives for
// /tags/<slug>/ and /categories/<slug>/ — must match the old URLs exactly.
export const slugify = (s: string) =>
  s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');

export const postUrl = (p: Post) => `/posts/${p.id}/`;
export const tagUrl = (t: string) => `/tags/${slugify(t)}/`;
export const categoryUrl = (c: string) => `/categories/${slugify(c)}/`;
export const updated = (p: Post) => p.data.last_modified_at ?? p.data.date;

const byDate = (a: Post, b: Post) => b.data.date.valueOf() - a.data.date.valueOf();

let cache: Post[] | undefined;
/** All published posts, newest first. */
export async function allPosts() {
  return (cache ??= (await getCollection('posts', (p) => !p.data.draft)).sort(byDate));
}
/** Home order, as Chirpy: pinned posts first, then the rest, each newest first. */
export async function homePosts() {
  const ps = await allPosts();
  return [...ps.filter((p) => p.data.pin), ...ps.filter((p) => !p.data.pin)];
}
export async function recentlyUpdated(n = 5) {
  return [...(await allPosts())].sort((a, b) => updated(b).valueOf() - updated(a).valueOf()).slice(0, n);
}
/** Tag/category name -> posts, keyed by the display name used in front matter. */
export async function groupBy(field: 'tags' | 'categories') {
  const m = new Map<string, Post[]>();
  for (const p of await allPosts()) for (const t of p.data[field]) (m.get(t) ?? m.set(t, []).get(t)!).push(p);
  return m;
}
export async function trendingTags(n = 10) {
  return [...(await groupBy('tags')).entries()].sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0])).slice(0, n);
}
/** Chirpy's "Further Reading": most shared tags/categories, then recency. */
export async function related(post: Post, n = 3) {
  const tags = new Set(post.data.tags), cats = new Set(post.data.categories);
  return (await allPosts()).filter((p) => p.id !== post.id)
    .map((p) => ({ p, s: p.data.tags.filter((t) => tags.has(t)).length * 2 + p.data.categories.filter((c) => cats.has(c)).length * 0.5 }))
    .filter((x) => x.s > 0.5).sort((a, b) => b.s - a.s || byDate(a.p, b.p)).slice(0, n).map((x) => x.p);
}
export async function neighbours(post: Post) {
  const ps = await allPosts();
  const i = ps.findIndex((p) => p.id === post.id);
  return { newer: ps[i - 1], older: ps[i + 1] };
}
// Chirpy's read-time.html: every word of the HTML-stripped content (code
// included) at 180 wpm, so read times match what the old site showed.
export function readingMinutes(body = '') {
  const text = body.replace(/^import .*$/gm, '').replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, ' ');
  return Math.max(1, Math.ceil(text.split(/\s+/).filter(Boolean).length / 180));
}
export function plainText(body = '', max = 4000) {
  return body.replace(/^import .*$/gm, '').replace(/```[\s\S]*?```/g, ' ').replace(/<style[\s\S]*?<\/style>|<script[\s\S]*?<\/script>/g, ' ')
    .replace(/<[^>]+>/g, ' ').replace(/!\[[^\]]*\]\([^)]*\)/g, ' ').replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\$\$[\s\S]*?\$\$/g, ' ').replace(/[#>*_`|{}]|\[!\w+\]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, max);
}
export const fmtDate = (d: Date, month: 'short' | 'long' = 'short') =>
  new Intl.DateTimeFormat('en-US', { year: 'numeric', month, day: 'numeric', timeZone: 'UTC' }).format(d);
