// MessageRenderer: validated protocol blocks → UI components (cards, code with copy, terminal
// output, tests, steps, progress, statistics, tables, sources, files, images, buttons…).
import { h, icon, copyText, toast } from '../dom.js';
import { markdown, inline, table, safeUrl } from './markdown.js';
import { renderMath } from './math.js';
import { validate, parseComponent } from './protocol.js';

// ───────────── code with lightweight highlighting ─────────────

const KEYWORDS = {
  rust: 'as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while',
  python: 'and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield print self',
  js: 'async await break case catch class const continue debugger default delete do else export extends false finally for function if import in instanceof let new null of return static super switch this throw true try typeof undefined var void while yield',
  c: 'auto bool break case char class const constexpr continue default delete do double else enum explicit extern false float for friend goto if inline int long namespace new nullptr operator private protected public return short signed sizeof static struct switch template this throw true try typedef typename union unsigned using virtual void volatile while include define std',
  java: 'abstract boolean break byte case catch char class continue default do double else enum extends final finally float for if implements import instanceof int interface long new null package private protected public return short static super switch this throw throws true false try void while var',
  go: 'break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var nil true false',
  sql: 'select from where and or not insert into values update set delete create table drop alter index primary key foreign references join left right inner outer on group by order having limit offset as distinct null is in like between union all case when then else end integer text real',
  sh: 'if then else elif fi for while do done case esac function in return export local echo cd ls',
};
const ALIASES = { rs: 'rust', py: 'python', python3: 'python', javascript: 'js', ts: 'js', typescript: 'js', jsx: 'js', tsx: 'js', node: 'js',
  cpp: 'c', 'c++': 'c', cc: 'c', h: 'c', hpp: 'c', csharp: 'c', cs: 'c', golang: 'go', bash: 'sh', shell: 'sh', zsh: 'sh', console: 'sh', kotlin: 'java' };
const kwCache = {};

function highlight(code, lang) {
  const l = ALIASES[(lang || '').toLowerCase()] || (lang || '').toLowerCase();
  const kw = KEYWORDS[l];
  if (!kw || code.length > 60000) return [document.createTextNode(code)];
  const words = kwCache[l] || (kwCache[l] = new Set(kw.split(' ')));
  const comment = l === 'python' || l === 'sh' ? '#[^\\n]*' : l === 'sql' ? '--[^\\n]*' : '\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/';
  const re = new RegExp(`(${comment})|("(?:\\\\.|[^"\\\\\\n])*"|'(?:\\\\.|[^'\\\\\\n])*'|\`(?:\\\\.|[^\`\\\\])*\`)|(\\b\\d[\\d_]*(?:\\.\\d+)?(?:e[+-]?\\d+)?\\b)|([A-Za-z_][\\w]*)`, 'g');
  const out = [];
  let last = 0, m;
  while ((m = re.exec(code))) {
    if (m.index > last) out.push(document.createTextNode(code.slice(last, m.index)));
    last = re.lastIndex;
    if (m[1]) out.push(h('span', { class: 'tok-c', text: m[1] }));
    else if (m[2]) out.push(h('span', { class: 'tok-s', text: m[2] }));
    else if (m[3]) out.push(h('span', { class: 'tok-n', text: m[3] }));
    else if (m[4]) {
      const isKw = words.has(l === 'sql' ? m[4].toLowerCase() : m[4]);
      const isCall = !isKw && code[re.lastIndex] === '(';
      out.push(isKw ? h('span', { class: 'tok-k', text: m[4] }) : isCall ? h('span', { class: 'tok-f', text: m[4] }) : document.createTextNode(m[4]));
    }
  }
  if (last < code.length) out.push(document.createTextNode(code.slice(last)));
  return out;
}

function copyButton(getText, label = 'Kopiuj') {
  const b = h('button', { class: 'copy-btn', type: 'button', title: label, 'aria-label': label }, icon('copy', 15), h('span', { text: label }));
  b.addEventListener('click', async () => {
    if (await copyText(getText())) {
      b.replaceChildren(icon('check', 15), h('span', { text: 'Skopiowano' }));
      setTimeout(() => b.replaceChildren(icon('copy', 15), h('span', { text: label })), 1500);
    } else toast('Nie udało się skopiować', 'error');
  });
  return b;
}

export function codeBlock(code, language, filename, pending = false) {
  return h('div', { class: `code-block ${pending ? 'pending' : ''}` },
    h('div', { class: 'code-head' }, h('span', { text: [language, filename].filter(Boolean).join(' · ') || 'kod' }), copyButton(() => code)),
    h('pre', {}, h('code', {}, highlight(code, language))));
}

// ───────────── components ─────────────

const STATUS_ICON = { info: 'info', success: 'ok', warning: 'warn', error: 'err' };
const STEP_MARK = { pending: '○', running: '◐', done: '✓', failed: '✕', skipped: '–' };

function invalid(reason, raw) {
  return h('div', { class: 'component-invalid' }, h('small', { text: `Nie wyświetlono komponentu: ${reason}` }), raw ? h('pre', { text: raw.slice(0, 4000) }) : null);
}

function expandable(title, body, open = false) {
  const d = h('details', { class: 'expandable' }, h('summary', {}, icon('chevron', 14), h('span', { text: title })), h('div', { class: 'expandable-body' }, body));
  if (open) d.open = true;
  return d;
}

const RENDERERS = {
  markdown: (b, ctx) => h('div', { class: 'md' }, markdown(b.text, { streaming: ctx.streaming, component: raw => components(raw, ctx) })),
  paragraph: b => h('p', {}, inline(b.text)),
  heading: b => h(`h${b.level + 1}`, { class: 'md-h' }, inline(b.text)),
  code: b => codeBlock(b.code, b.language, b.filename),
  terminal: b => h('div', { class: 'terminal' },
    h('div', { class: 'code-head' }, h('span', {}, icon('terminal', 14), ' terminal'), copyButton(() => [b.command && `$ ${b.command}`, b.stdout, b.stderr].filter(Boolean).join('\n'))),
    h('pre', {}, b.command ? h('span', { class: 'term-cmd', text: `$ ${b.command}\n` }) : null, b.stdout ? h('span', { text: b.stdout }) : null,
      b.stderr ? h('span', { class: 'term-err', text: (b.stdout ? '\n' : '') + b.stderr }) : null),
    b.exit_code != null ? h('div', { class: `term-exit ${b.exit_code === 0 ? 'ok' : 'bad'}`, text: `kod wyjścia ${b.exit_code}` }) : null),
  status: b => h('div', { class: `status ${b.status}` }, icon(STATUS_ICON[b.status], 16), h('span', {}, inline(b.text))),
  card: b => h('div', { class: `card ${b.variant}` }, h('div', { class: 'card-icon' }, icon(STATUS_ICON[b.variant], 18)),
    h('div', {}, b.title ? h('strong', { text: b.title }) : null, h('div', {}, markdown(b.text)))),
  tests: b => expandable(`Testy: ${b.passed}/${b.total} zaliczonych`,
    h('ul', { class: 'tests' }, b.items.map(t => h('li', { class: t.passed ? 'pass' : 'fail' },
      h('span', { class: 'mark', text: t.passed ? '✓' : '✕' }), h('span', {}, h('strong', { text: t.name }), t.case ? h('small', { text: ` ${t.case}` }) : null,
        t.detail ? h('div', { class: 'detail', text: t.detail }) : null)))), b.passed < b.total),
  steps: b => {
    const list = h('ol', { class: 'steps' }, b.items.map(s => h('li', { class: `step ${s.status || 'pending'}` },
      h('span', { class: 'mark', text: STEP_MARK[s.status || 'pending'] }), h('span', {}, h('span', { text: s.title }), s.note ? h('small', { class: 'muted', text: ` — ${s.note}` }) : null))));
    return b.title ? expandable(b.title, list, !b.collapsed) : list;
  },
  progress: b => h('div', { class: 'progress' }, b.label ? h('div', { class: 'progress-label' }, h('span', { text: b.label }), h('span', { text: `${Math.round(b.value * 100)}%` })) : null,
    h('div', { class: 'bar', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round(b.value * 100)) }, h('div', { style: { width: `${b.value * 100}%` } }))),
  stats: b => h('div', { class: 'stats' }, b.items.map(s => h('div', { class: 'stat' }, h('div', { class: 'stat-value', text: String(s.value) }), h('div', { class: 'stat-label', text: s.label })))),
  table: b => table(b.headers.map(String), b.rows),
  comparison: b => table(b.headers.map(String), b.rows, 'comparison'),
  expandable: b => expandable(b.title, h('div', { class: 'md' }, markdown(b.text))),
  divider: () => h('hr'),
  math: b => h('div', { class: b.display === false ? '' : 'math-block' }, renderMath(b.tex, b.display !== false)),
  sources: b => h('div', { class: 'sources' }, h('div', { class: 'sources-title', text: 'Źródła' }),
    h('ol', {}, b.items.map(s => {
      const href = s.url && safeUrl(s.url);
      return h('li', { value: String(s.n) }, href ? h('a', { href, target: '_blank', rel: 'noopener noreferrer nofollow', text: s.title }) : h('span', { text: s.title }),
        s.license ? h('small', { class: 'muted', text: ` · ${s.license}` }) : null);
    }))),
  confidence: b => h('div', { class: 'status info' }, icon('info', 16), h('span', { text: `Pewność ${b.level}${b.reasons.length ? ` — ${b.reasons.join('; ')}` : ''}` })),
  file: b => h('div', { class: 'file-chip' }, icon('file', 16), h('span', {}, h('strong', { text: b.path }), b.note ? h('small', { class: 'muted', text: ` · ${b.note}` }) : null)),
  image: b => h('figure', { class: 'image' }, h('img', { src: b.src, alt: b.alt || '', loading: 'lazy', referrerpolicy: 'no-referrer' }), b.alt ? h('figcaption', { text: b.alt }) : null),
  button: (b, ctx) => h('button', { class: 'btn component-btn', type: 'button', text: b.label, onclick: () => ctx.onSend && ctx.onSend(b.value) }),
  loading: b => h('div', { class: 'component-pending' }, h('span', { class: 'spinner' }), b.text || 'trwa…'),
};

function components(raw, ctx) {
  const frag = document.createDocumentFragment();
  for (const r of parseComponent(raw)) frag.append(r.ok ? renderBlock(r.block, ctx) : invalid(r.reason, r.raw));
  return frag;
}

export function renderBlock(block, ctx = {}) {
  const v = validate(block);
  if (!v.ok) return invalid(v.reason, JSON.stringify(block, null, 2));
  try {
    return RENDERERS[block.type](block, ctx);
  } catch (e) {
    return invalid(`błąd renderowania (${e.message})`, JSON.stringify(block, null, 2));
  }
}

/** Blocks → fragment, in order. */
export function renderBlocks(blocks, ctx = {}) {
  const frag = document.createDocumentFragment();
  for (const b of blocks) frag.append(renderBlock(b, ctx));
  return frag;
}
