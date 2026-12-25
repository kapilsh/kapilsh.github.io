import rss from '@astrojs/rss';
import { getCollection } from 'astro:content';

// Same URL as the Jekyll feed. Item guid = post URL, which is what the old
// Atom feed used as <id>, so readers don't re-surface old posts as new.
export async function GET(context) {
  const posts = (await getCollection('posts', (p) => !p.data.draft))
    .sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
  return rss({
    title: 'Kapil Sharma',
    description: 'Making GPUs Go Brrr — technical blog of Kapil Sharma.',
    site: context.site,
    trailingSlash: true,
    items: posts.map((p) => ({
      title: p.data.title,
      description: p.data.description,
      pubDate: p.data.date,
      link: `/posts/${p.id}/`,
      categories: p.data.tags,
    })),
  });
}
