// Wraps every highlighted <pre> in a frame with a language label and a copy
// button (wired up by /scripts/site.js). Single-line and console/text blocks
// get no line numbers.
import { visit, SKIP } from 'unist-util-visit';
import { fromHtml } from 'hast-util-from-html';
import { ICONS } from '../chrome/icons.mjs';

const NO_NUMBERS = new Set(['console', 'text', 'plaintext', 'txt', 'output', 'plain']);
const LABEL = { py: 'python', sh: 'shell', bash: 'shell', zsh: 'shell', js: 'javascript', ts: 'typescript', cu: 'cuda', cpp: 'c++', 'c++': 'c++', yml: 'yaml' };
// Real hast elements, not `raw` nodes: MDX can't serialise raw HTML nodes.
const svg = (html) => fromHtml(html, { fragment: true, space: 'svg' }).children[0];

export default function rehypeCodeBlocks() {
  return (tree) => {
    visit(tree, 'element', (node, index, parent) => {
      if (node.tagName !== 'pre' || !parent || index == null) return;
      if (parent.properties?.className?.includes?.('code-block')) return;
      const code = node.children.find((c) => c.type === 'element' && c.tagName === 'code');
      const cls = [...(node.properties?.className || []), ...(code?.properties?.className || [])];
      let lang = node.properties?.dataLanguage || cls.map(String).find((c) => c.startsWith('language-'))?.slice(9) || '';
      if (lang === 'plaintext') lang = '';
      let lines = 0;
      visit(node, 'element', (n) => { if (n.properties?.className?.includes?.('line')) lines++; });
      const numbered = lines > 1 && !NO_NUMBERS.has(lang);
      parent.children[index] = {
        type: 'element', tagName: 'div',
        properties: { className: ['code-block', numbered ? 'numbered' : 'plain'] },
        children: [
          { type: 'element', tagName: 'div', properties: { className: ['code-head'] }, children: [
            { type: 'element', tagName: 'span', properties: { className: ['code-lang'] }, children: [{ type: 'text', value: LABEL[lang] || lang || 'text' }] },
            { type: 'element', tagName: 'button', properties: { type: 'button', className: ['code-copy'], dataCopy: '', ariaLabel: 'Copy code', title: 'Copy code' },
              children: [svg(ICONS.copy.trim()), svg(ICONS.check.trim())] },
          ] },
          node,
        ],
      };
      return [SKIP, index + 1];
    });
  };
}
