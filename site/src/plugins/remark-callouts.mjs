// Callout blockquotes, in two syntaxes:
//
//   Legacy Chirpy/kramdown (so old posts migrate untouched):
//     > Some text
//     {: .prompt-warning}
//
//   GitHub-style alerts (preferred for new posts; also MDX-safe):
//     > [!WARNING]
//     > Some text
//
// Both become <blockquote class="callout callout-warning" data-callout="warning">.
import { visit, SKIP } from 'unist-util-visit';

const KRAMDOWN = { 'prompt-info': 'note', 'prompt-tip': 'tip', 'prompt-warning': 'warning', 'prompt-danger': 'danger' };
const GITHUB = { NOTE: 'note', TIP: 'tip', IMPORTANT: 'important', WARNING: 'warning', CAUTION: 'danger' };

// Trailing kramdown IAL, e.g. "\n{: .prompt-info}" at the end of a text node.
const IAL_TAIL = /\s*\{:\s*\.(prompt-[a-z]+)\s*\}\s*$/;
const GH_HEAD = /^\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*\n?/;

function mark(node, kind) {
  node.data ??= {};
  node.data.hProperties = { ...(node.data.hProperties || {}), className: ['callout', `callout-${kind}`], 'data-callout': kind };
}

export default function remarkCallouts() {
  return (tree) => {
    visit(tree, 'blockquote', (node) => {
      // GitHub alert: marker at the very start of the first paragraph.
      const first = node.children[0];
      const head = first?.type === 'paragraph' && first.children[0];
      if (head?.type === 'text' && GH_HEAD.test(head.value)) {
        const kind = GITHUB[head.value.match(GH_HEAD)[1]];
        head.value = head.value.replace(GH_HEAD, '');
        if (!head.value) first.children.shift();
        if (!first.children.length) node.children.shift();
        mark(node, kind);
        return;
      }
      // Kramdown IAL: lazily continued onto the blockquote's last paragraph.
      const last = node.children[node.children.length - 1];
      const tail = last?.type === 'paragraph' && last.children[last.children.length - 1];
      if (tail?.type === 'text' && IAL_TAIL.test(tail.value)) {
        const kind = KRAMDOWN[tail.value.match(IAL_TAIL)[1]] ?? 'note';
        tail.value = tail.value.replace(IAL_TAIL, '');
        if (!tail.value) last.children.pop();
        mark(node, kind);
      }
    });

    // Kramdown IAL written as its own paragraph right after a blockquote.
    visit(tree, 'paragraph', (node, index, parent) => {
      const only = node.children.length === 1 && node.children[0];
      if (only?.type !== 'text' || !parent || index == null) return;
      const m = only.value.trim().match(/^\{:\s*\.(prompt-[a-z]+)\s*\}$/);
      const prev = parent.children[index - 1];
      if (m && prev?.type === 'blockquote') {
        mark(prev, KRAMDOWN[m[1]] ?? 'note');
        parent.children.splice(index, 1);
        return [SKIP, index];
      }
    });
  };
}
