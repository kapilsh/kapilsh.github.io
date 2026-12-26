"""Port a Jekyll/Chirpy post to the Astro content dir.

  python3 scripts/port-post.py <jekyll_post.md> [--mdx]

Plain .md posts need no changes (remark-callouts understands {: .prompt-*}).
With --mdx the post is made MDX-safe: kramdown callouts -> GitHub alerts,
Liquid {{ ... | relative_url }} -> plain paths, HTML comments removed, void
tags self-closed. Component swaps (visualizers etc.) are done by hand after.
"""
import re, sys, pathlib, subprocess

# Bare LaTeX environments (MathJax rendered these from page text) -> $$ display
# blocks, so Markdown leaves their backslashes alone and KaTeX renders them.
def wrap_bare_math(text):
    lines, out, i, in_math, in_code = text.split('\n'), [], 0, False, False
    n_eq = 0
    while i < len(lines):
        ln = lines[i]
        if ln.lstrip().startswith('```'): in_code = not in_code
        if not in_code and ln.strip() == '$$': in_math = not in_math
        m = None if (in_code or in_math) else re.match(r'\s*\\begin\{(equation\*?|align\*?|gather\*?)\}', ln)
        if m:
            env = m.group(1); j = i
            while j < len(lines) and not re.search(r'\\end\{' + re.escape(env) + r'\}', lines[j]): j += 1
            # MathJax saw this text *after* kramdown's backslash-escape pass
            # (e.g. the author's `\\{` reached MathJax as `\{`); replay it.
            body = [re.sub(r'\\([\\.*_+\-`()\[\]{}#!:|"\'=<>])', r'\1', l) for l in lines[i:j + 1]]
            # MathJax (ams tags) numbered each `equation`; KaTeX doesn't, so
            # number them explicitly, per post, in the same order.
            if env == 'equation':
                n_eq += 1
                body = [l.replace('\\begin{equation}', '').replace('\\end{equation}', f'\\tag{{{n_eq}}}') for l in body]
                # multi-line (\\ breaks): one `gathered` box, so the number is centred, not clipped
                if any('\\\\' in l for l in body):
                    body[0] = '\\begin{gathered}' + body[0]
                    body[-1] = body[-1].replace(f'\\tag{{{n_eq}}}', f'\\end{{gathered}}\\tag{{{n_eq}}}')
            out += ['$$', *body, '$$']; i = j + 1; continue
        out.append(ln); i += 1
    return '\n'.join(out)

# kramdown keeps a block-level HTML element intact across blank lines;
# CommonMark ends the HTML block at the first blank line and turns the
# indented markup after it into a code block. Drop blank lines inside
# top-level HTML blocks (raw HTML either way: kramdown doesn't parse Markdown
# inside them). <pre>/<script>/<style>/<textarea> already survive blank lines.
BLOCK_TAGS = 'div|section|article|aside|figure|table|details|form|ul|ol|dl|nav|header|footer|main|svg|center|blockquote'
def join_html_blocks(text):
    lines, out, i, in_code = text.split('\n'), [], 0, False
    while i < len(lines):
        ln = lines[i]
        if ln.lstrip().startswith('```'): in_code = not in_code
        m = None if in_code else re.match(r' {0,3}<(' + BLOCK_TAGS + r')(?=[\s>])', ln, re.I)
        if m:
            tag, depth, j = m.group(1).lower(), 0, i
            while j < len(lines):
                depth += len(re.findall(r'<' + tag + r'(?=[\s>])', lines[j], re.I)) - len(re.findall(r'</' + tag + r'\s*>', lines[j], re.I))
                if depth <= 0: break
                j += 1
            if j < len(lines):  # balanced: keep the block, minus blank lines
                out += [l for l in lines[i:j + 1] if l.strip()]; i = j + 1; continue
        out.append(ln); i += 1
    return '\n'.join(out)

src = pathlib.Path(sys.argv[1]).resolve(); mdx = '--mdx' in sys.argv
dest_dir = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--dest=')), None)
text = src.read_text()
text = re.sub(r"\{\{\s*'([^']+)'\s*\|\s*relative_url\s*\}\}", r"\1", text)
# {% include embed/youtube.html id='…' %} -> responsive iframe
text = re.sub(r"\{%\s*include\s+embed/youtube\.html\s+id='([^']+)'\s*%\}",
    r'<div class="embed-video"><iframe src="https://www.youtube-nocookie.com/embed/\1" title="YouTube video" loading="lazy" allowfullscreen allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture"></iframe></div>', text)

text = wrap_bare_math(text)
text = join_html_blocks(text)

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
