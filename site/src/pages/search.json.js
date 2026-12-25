import { getCollection } from 'astro:content';
import { allPosts, postUrl, plainText } from '../lib/posts';

// Client-side search index for /scripts/site.js (posts, artifacts, pages).
export async function GET() {
  const posts = (await allPosts()).map((p) => ({
    kind: 'Post', url: postUrl(p), title: p.data.title, description: p.data.description ?? '',
    tags: p.data.tags, categories: p.data.categories, date: p.data.date.toISOString().slice(0, 10),
    content: plainText(p.body),
  }));
  const artifacts = (await getCollection('artifacts')).map((a) => ({
    kind: 'Artifact', url: `/claude-artifacts/${a.id}/`, title: a.data.title, description: a.data.description, tags: a.data.tags,
  }));
  const pages = [
    { kind: 'Tool', url: '/mxfp4/', title: 'MXFP4 Visualizer', description: 'Interactive MXFP4 quantization: block scales, E2M1 elements, error.', tags: ['Quantization'] },
    { kind: 'Tool', url: '/rope/', title: 'RoPE Visualizer', description: 'Interactive rotary position embeddings: frequencies, rotations, relative position.', tags: ['Transformers'] },
  ];
  return new Response(JSON.stringify([...posts, ...artifacts, ...pages]), { headers: { 'Content-Type': 'application/json' } });
}
