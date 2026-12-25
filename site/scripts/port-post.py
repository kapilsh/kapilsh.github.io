"""Port a Jekyll/Chirpy post to the Astro content dir.

  python3 scripts/port-post.py <jekyll_post.md> [--mdx]

Plain .md posts need no changes (remark-callouts understands {: .prompt-*}).
With --mdx the post is made MDX-safe: kramdown callouts -> GitHub alerts,
Liquid {{ ... | relative_url }} -> plain paths, HTML comments removed, void
tags self-closed. Component swaps (visualizers etc.) are done by hand after.
"""
import re, sys, pathlib

src = pathlib.Path(sys.argv[1]); mdx = '--mdx' in sys.argv
text = src.read_text()
text = re.sub(r"\{\{\s*'([^']+)'\s*\|\s*relative_url\s*\}\}", r"\1", text)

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
dest = pathlib.Path(__file__).resolve().parent.parent / 'src/content/posts' / name
dest.write_text(text)
print(dest)
