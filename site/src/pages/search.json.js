import { allPosts, postUrl, plainText } from '../lib/posts';
import { artifactPages, loadArtifact } from '../lib/artifacts';

// Client-side search index for /scripts/site.js (posts, artifacts, pages).
export async function GET() {
  const posts = (await allPosts()).map((p) => ({
    kind: 'Post', url: postUrl(p), title: p.data.title, description: p.data.description ?? '',
    tags: p.data.tags, categories: p.data.categories, date: p.data.date.toISOString().slice(0, 10),
    content: plainText(p.body),
  }));
  const artifacts = (await artifactPages()).map((p) => {
    const a = loadArtifact(p);
    return {
      kind: 'Artifact', url: p.url, title: p.index === 0 ? p.artifact.data.title : a.header.title,
      description: a.header.lede || p.artifact.data.description, tags: p.artifact.data.tags,
      date: p.artifact.data.date?.toISOString().slice(0, 10), content: a.bodyText.slice(0, 4000),
    };
  });
  const pages = [
    { kind: 'Tool', url: '/mxfp4/', title: 'MXFP4 Visualizer', description: 'Interactive MXFP4 quantization: block scales, E2M1 elements, error.', tags: ['Quantization'] },
    { kind: 'Tool', url: '/rope/', title: 'RoPE Visualizer', description: 'Interactive rotary position embeddings: frequencies, rotations, relative position.', tags: ['Transformers'] },
  ];
  return new Response(JSON.stringify([...posts, ...artifacts, ...pages]), { headers: { 'Content-Type': 'application/json' } });
}
