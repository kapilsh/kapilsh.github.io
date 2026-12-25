import fs from 'node:fs';
import path from 'node:path';
import { getCollection, type CollectionEntry } from 'astro:content';
import { transformArtifact } from './artifact-html.mjs';

export type Artifact = CollectionEntry<'artifacts'>;
const DIR = path.resolve('artifacts');

export interface ArtifactPage {
  artifact: Artifact;
  file: string;          // e.g. 'index.html', 'm1-machine.html'
  url: string;           // public URL, identical to the old claude-artifacts one
  index: number;         // position within a multi-page artifact
  count: number;
}

/** Every HTML page of every artifact. Order within an artifact: meta.json `pages`, then the rest. */
export async function artifactPages(): Promise<ArtifactPage[]> {
  const out: ArtifactPage[] = [];
  for (const a of (await getCollection('artifacts')).sort((x, y) => (x.data.date?.valueOf() ?? 0) - (y.data.date?.valueOf() ?? 0))) {
    const files = fs.readdirSync(path.join(DIR, a.id)).filter((f) => f.endsWith('.html'));
    const order = a.data.pages ?? ['index.html'];
    files.sort((x, y) => (order.indexOf(x) + 1 || 999) - (order.indexOf(y) + 1 || 999) || x.localeCompare(y));
    files.forEach((file, i) => out.push({
      artifact: a, file, index: i, count: files.length,
      url: `/claude-artifacts/${a.id}/` + (file === 'index.html' ? '' : file),
    }));
  }
  return out;
}

const cache = new Map<string, ReturnType<typeof transformArtifact>>();
export function loadArtifact(p: Pick<ArtifactPage, 'artifact' | 'file'>) {
  const f = path.join(DIR, p.artifact.id, p.file);
  if (!cache.has(f) || import.meta.env.DEV) cache.set(f, transformArtifact(fs.readFileSync(f, 'utf8')));
  return cache.get(f)!;
}
