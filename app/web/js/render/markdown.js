// Safe Markdown → DOM (no HTML strings anywhere). Works on partial text while an answer streams:
// an unclosed code fence renders as a code block in progress, an unclosed component fence as a
// placeholder, and nothing that is already on screen changes its formatting when tokens arrive.
//
// Blocks: # headings (1–4), paragraphs, - * + and 1. lists (nested by indentation), > quotes,
//   ``` code fences ```, ```aether-component {json}``` components, | tables |, --- separators,
//   $$ display math $$.
// Inline: **bold**, *italic* / _italic_, ++underline++, ~~strike~~, ==highlight==, `code`,
//   [link](https://…), bare https:// links, $inline math$, [text]{.red|green|blue|yellow|purple|orange|gray},
//   \-escapes.
import { h } from '../dom.js';
import { renderMath } from './math.js';
import { codeBlock } from './message.js';

const COLORS = new Set(['red', 'green', 'blue', 'yellow', 'purple', 'orange', 'gray']);

export function safeUrl(u) {
  try {
    const url = new URL(u, location.href);
    return ['http:', 'https:', 'mailto:'].includes(url.protocol) ? url.href : null;
  } catch { return null; }
}

// ───────────── inline ─────────────

const INLINE = new RegExp([
  /\\([\\`*_{}\[\]()#+\-.!~=$|>])/.source,                  // 1 escape
  /(`+)([\s\S]*?[^`])\2(?!`)/.source,                      // 2,3 code
  /\*\*(?=\S)([\s\S]*?\S)\*\*/.source,                      // 4 bold
  /__(?=\S)([\s\S]*?\S)__/.source,                          // 5 bold
  /\+\+(?=\S)([\s\S]*?\S)\+\+/.source,                      // 6 underline
  /~~(?=\S)([\s\S]*?\S)~~/.source,                          // 7 strike
  /==(?=\S)([\s\S]*?\S)==/.source,                          // 8 highlight
  /\*(?=[^\s*])([\s\S]*?[^\s*])\*/.source,                  // 9 italic
  /(?<![\w])_(?=\S)([\s\S]*?\S)_(?![\w])/.source,           // 10 italic
  /\[([^\]\n]+)\]\(([^)\s]+)\)/.source,                     // 11,12 link
  /\[([^\]\n]+)\]\{\.([a-z]+)\}/.source,                     // 13,14 colored span
  /(?<![\w$\\])\$(?=[^\s$\d])([^$\n]*?[^\s$\\])\$(?![\w$])/.source, // 15 inline math
  /(https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"])/.source,        // 16 autolink
].join('|'), 'g');

export function inline(text) {
  const out = [];
  let last = 0;
  const re = new RegExp(INLINE.source, 'g'); // own lastIndex: inline() recurses for nested formats
  let m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(document.createTextNode(text.slice(last, m.index)));
    last = re.lastIndex;
    if (m[1] !== undefined) out.push(document.createTextNode(m[1]));
    else if (m[3] !== undefined) out.push(h('code', { class: 'inline', text: m[3].replace(/^ (.*) $/, '$1') }));
    else if (m[4] !== undefined) out.push(h('strong', {}, inline(m[4])));
    else if (m[5] !== undefined) out.push(h('strong', {}, inline(m[5])));
    else if (m[6] !== undefined) out.push(h('u', {}, inline(m[6])));
    else if (m[7] !== undefined) out.push(h('s', {}, inline(m[7])));
    else if (m[8] !== undefined) out.push(h('mark', {}, inline(m[8])));
    else if (m[9] !== undefined) out.push(h('em', {}, inline(m[9])));
    else if (m[10] !== undefined) out.push(h('em', {}, inline(m[10])));
    else if (m[11] !== undefined) {
      const href = safeUrl(m[12]);
      out.push(href ? h('a', { href, target: '_blank', rel: 'noopener noreferrer nofollow' }, inline(m[11])) : document.createTextNode(m[0]));
    } else if (m[13] !== undefined) {
      out.push(COLORS.has(m[14]) ? h('span', { class: `c-${m[14]}` }, inline(m[13])) : document.createTextNode(m[0]));
    } else if (m[15] !== undefined) out.push(renderMath(m[15], false));
    else if (m[16] !== undefined) {
      const href = safeUrl(m[16]);
      out.push(href ? h('a', { href, target: '_blank', rel: 'noopener noreferrer nofollow', text: m[16] }) : document.createTextNode(m[16]));
    }
  }
  if (last < text.length) out.push(document.createTextNode(text.slice(last)));
  return out;
}

// ───────────── blocks ─────────────

const LIST_ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const TABLE_SEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

function splitRow(line) {
  let s = line.trim();
  if (s.startsWith('|')) s = s.slice(1);
  if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);
  const cells = [];
  let cur = '';
  for (let i = 0; i < s.length; i++) {
    if (s[i] === '\\' && s[i + 1] === '|') { cur += '|'; i++; continue; }
    if (s[i] === '|') { cells.push(cur.trim()); cur = ''; continue; }
    cur += s[i];
  }
  cells.push(cur.trim());
  return cells;
}

export function table(headers, rows, cls = '') {
  return h('div', { class: `table-wrap ${cls}` }, h('table', {},
    h('thead', {}, h('tr', {}, headers.map(c => h('th', {}, typeof c === 'string' ? inline(c) : String(c))))),
    h('tbody', {}, rows.map(r => h('tr', {}, headers.map((_, i) => h('td', { 'data-label': String(headers[i] ?? '') }, typeof r[i] === 'string' ? inline(r[i]) : String(r[i] ?? ''))))))));
}

function list(lines) {
  // lines: [{indent, ordered, text}] → nested <ul>/<ol>
  const root = { children: [], indent: -1 };
  const stack = [root];
  for (const it of lines) {
    while (stack.length > 1 && it.indent <= stack[stack.length - 1].indent) stack.pop();
    const parent = stack[stack.length - 1];
    const node = { ...it, children: [] };
    parent.children.push(node);
    stack.push(node);
  }
  const build = items => {
    const ordered = items[0].ordered;
    const el = h(ordered ? 'ol' : 'ul', ordered && items[0].start > 1 ? { start: items[0].start } : {});
    for (const it of items) {
      const li = h('li', {});
      const task = it.text.match(/^\[([ xX])\]\s+(.*)$/);
      if (task) {
        li.classList.add('task');
        li.append(h('span', { class: `checkbox ${task[1] !== ' ' ? 'on' : ''}`, 'aria-hidden': 'true' }), ...inline(task[2]));
      } else li.append(...inline(it.text));
      if (it.children.length) li.append(build(it.children));
      el.append(li);
    }
    return el;
  };
  return build(root.children);
}

/**
 * Markdown text → DocumentFragment. `components(json, raw)` renders an aether-component fence;
 * `streaming` marks unfinished trailing blocks.
 */
export function markdown(text, { component, streaming = false } = {}) {
  const frag = document.createDocumentFragment();
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  let i = 0;
  let para = [];
  const flush = () => {
    if (para.length) {
      const p = h('p', {});
      para.forEach((l, k) => {
        if (k) p.append(h('br'));
        p.append(...inline(l.replace(/\s+$/, '')));
      });
      frag.append(p);
      para = [];
    }
  };
  while (i < lines.length) {
    const line = lines[i];
    // code fence
    const fence = line.match(/^\s*(`{3,}|~{3,})\s*([\w+#.\-]*)\s*(.*)$/);
    if (fence) {
      flush();
      const marker = fence[1];
      const lang = fence[2];
      const body = [];
      i++;
      let closed = false;
      while (i < lines.length) {
        if (lines[i].trim().startsWith(marker[0].repeat(marker.length)) && lines[i].trim().replace(/[`~]/g, '') === '') { closed = true; i++; break; }
        body.push(lines[i]);
        i++;
      }
      const code = body.join('\n');
      if (lang === 'aether-component') {
        if (!closed && streaming) frag.append(h('div', { class: 'component-pending' }, h('span', { class: 'spinner' }), 'komponent w trakcie generowania…'));
        else if (component) frag.append(component(code));
      } else if (lang === 'math' || lang === 'latex' || lang === 'tex') {
        frag.append(h('div', { class: 'math-block' }, renderMath(code, true)));
      } else {
        frag.append(codeBlock(code, lang, null, !closed && streaming));
      }
      continue;
    }
    // display math
    if (line.trim().startsWith('$$')) {
      flush();
      const rest = line.trim().slice(2);
      const body = [];
      let closed = false;
      if (rest.endsWith('$$') && rest.length >= 2) { body.push(rest.slice(0, -2)); closed = true; i++; }
      else {
        if (rest) body.push(rest);
        i++;
        while (i < lines.length) {
          const l = lines[i];
          i++;
          if (l.trim().endsWith('$$')) { body.push(l.trim().slice(0, -2)); closed = true; break; }
          body.push(l);
        }
      }
      frag.append(closed || !streaming ? h('div', { class: 'math-block' }, renderMath(body.join('\n'), true)) : h('pre', { class: 'math-pending', text: body.join('\n') }));
      continue;
    }
    if (!line.trim()) { flush(); i++; continue; }
    // heading
    const hd = line.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/);
    if (hd) {
      flush();
      frag.append(h(`h${Math.min(hd[1].length + 1, 5)}`, { class: 'md-h' }, inline(hd[2])));
      i++;
      continue;
    }
    // separator
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flush(); frag.append(h('hr')); i++; continue; }
    // table
    if (line.includes('|') && i + 1 < lines.length && TABLE_SEP.test(lines[i + 1])) {
      flush();
      const headers = splitRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) { rows.push(splitRow(lines[i])); i++; }
      frag.append(table(headers, rows));
      continue;
    }
    // quote
    if (/^\s*>/.test(line)) {
      flush();
      const body = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) { body.push(lines[i].replace(/^\s*>\s?/, '')); i++; }
      frag.append(h('blockquote', {}, markdown(body.join('\n'), { component, streaming })));
      continue;
    }
    // list
    if (LIST_ITEM.test(line)) {
      flush();
      const items = [];
      while (i < lines.length) {
        const m = lines[i].match(LIST_ITEM);
        // a top-level item of the other kind (bullet ↔ numbered) starts a new list
        if (m && items.length && m[1].replace(/\t/g, '    ').length <= items[0].indent && /\d/.test(m[2]) !== items[0].ordered) break;
        if (m) {
          items.push({ indent: m[1].replace(/\t/g, '    ').length, ordered: /\d/.test(m[2]), start: parseInt(m[2], 10) || 1, text: m[3] });
          i++;
        } else if (lines[i].trim() && /^\s{2,}/.test(lines[i]) && items.length) {
          items[items.length - 1].text += ' ' + lines[i].trim(); // continuation line
          i++;
        } else break;
      }
      frag.append(list(items));
      continue;
    }
    para.push(line);
    i++;
  }
  flush();
  return frag;
}
