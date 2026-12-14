// Parse every ```mermaid block in the repo's Markdown files with the real Mermaid parser.
// Usage:  cd tools && npm ci && node check_mermaid.mjs            (all tracked .md files)
//         node check_mermaid.mjs ../docs/DL_DIAGRAMS.md            (specific files)
import { JSDOM } from 'jsdom';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const dom = new JSDOM('<!DOCTYPE html><body></body>');
globalThis.window = dom.window;
globalThis.document = dom.window.document;
Object.defineProperty(globalThis, 'navigator', { value: dom.window.navigator, configurable: true });
const mermaid = (await import('mermaid')).default;

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const skip = new Set(['node_modules', '.git', 'tools']);
function walk(dir, out) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (skip.has(e.name)) continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else if (e.name.endsWith('.md')) out.push(p);
  }
  return out;
}
const files = process.argv.length > 2 ? process.argv.slice(2) : walk(root, []);

let bad = 0, n = 0;
for (const f of files) {
  const text = fs.readFileSync(f, 'utf8');
  const re = /```mermaid\n([\s\S]*?)```/g;
  let m;
  while ((m = re.exec(text))) {
    n++;
    try {
      await mermaid.parse(m[1]);
    } catch (e) {
      bad++;
      console.log('FAIL', path.relative(root, f), 'diagram #' + n, String(e.message).slice(0, 300));
      console.log(m[1].slice(0, 120));
    }
  }
}
console.log('mermaid diagrams checked:', n, '| failures:', bad);
process.exit(bad ? 1 : 0);
