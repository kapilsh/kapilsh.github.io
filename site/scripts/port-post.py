"""Port a Jekyll/Chirpy post to the Astro content dir.

  python3 scripts/port-post.py <jekyll_post.md> [--mdx]

Plain .md posts need no changes (remark-callouts understands {: .prompt-*}).
With --mdx the post is made MDX-safe: kramdown callouts -> GitHub alerts,
Liquid {{ ... | relative_url }} -> plain paths, HTML comments removed, void
tags self-closed. Component swaps (visualizers etc.) are done by hand after.
"""
import re, sys, pathlib, subprocess

src = pathlib.Path(sys.argv[1]).resolve(); mdx = '--mdx' in sys.argv
dest_dir = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--dest=')), None)
text = src.read_text()
text = re.sub(r"\{\{\s*'([^']+)'\s*\|\s*relative_url\s*\}\}", r"\1", text)
# {% include embed/youtube.html id='…' %} -> responsive iframe
text = re.sub(r"\{%\s*include\s+embed/youtube\.html\s+id='([^']+)'\s*%\}",
    r'<div class="embed-video"><iframe src="https://www.youtube-nocookie.com/embed/\1" title="YouTube video" loading="lazy" allowfullscreen allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture"></iframe></div>', text)

# "Updated" date, as Chirpy's posts-lastmod-hook did: last commit, if >1 commit.
def git(*a):
    return subprocess.run(['git', *a], cwd=src.parent, capture_output=True, text=True).stdout.strip()
if 'last_modified_at:' not in text.split('\n---', 2)[0] + '\n---' and text.startswith('---'):
    n = len(git('log', '--format=%H', '--follow', '--', src.name).split())
    if n > 1:
        lm = git('log', '-1', '--format=%cI', '--', src.name)
        text = text.replace('\n---', f'\nlast_modified_at: {lm}\n---', 1)

if mdx:
    lines = text.split('\n'); out = []
    KIND = {'prompt-info': 'NOTE', 'prompt-tip': 'TIP', 'prompt-warning': 'WARNING', 'prompt-danger': 'CAUTION'}
    for line in lines:
        m = re.fullmatch(r'\s*\{:\s*\.(prompt-[a-z]+)\s*\}\s*', line)
        if m:
            # walk back to the first line of this blockquote, insert the alert marker
            i = len(out) - 1
            while i > 0 and out[i - 1].strip() and not out[i].startswith('>'):
                i -= 1
            while i > 0 and out[i - 1].startswith('>'):
                i -= 1
            out.insert(i, f'> [!{KIND.get(m.group(1), "NOTE")}]')
            continue
        out.append(line)
    text = '\n'.join(out)
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    text = re.sub(r'<(br|hr|img|input|source)(\s[^>]*?)?\s*(?<!/)>', lambda m: f'<{m.group(1)}{m.group(2) or ""} />', text)

name = src.name.replace('.md', '.mdx') if mdx else src.name
dest = pathlib.Path(dest_dir).resolve() / name if dest_dir else pathlib.Path(__file__).resolve().parent.parent / 'src/content/posts' / name
dest.write_text(text)
print(dest)
