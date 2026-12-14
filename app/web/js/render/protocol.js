// MessageProtocol `aether-msg/1` (see app/src/protocol.rs). Every block is validated against its
// schema before rendering; an invalid or unknown block is shown as plain text, never as markup.

export const PROTOCOL = 'aether-msg/1';

const str = v => typeof v === 'string';
const optStr = v => v === undefined || v === null || typeof v === 'string';
const num = v => typeof v === 'number' && Number.isFinite(v);
const optNum = v => v === undefined || v === null || num(v);
const bool = v => v === undefined || typeof v === 'boolean';
const oneOf = (...xs) => v => xs.includes(v);
const arr = (item, max = 500) => v => Array.isArray(v) && v.length <= max && v.every(item);
const cell = v => str(v) || num(v) || typeof v === 'boolean';
const grid = v => arr(c => arr(cell, 50)(c), 1000)(v);
const STATUS = oneOf('info', 'success', 'warning', 'error');

const SCHEMAS = {
  markdown: { text: str },
  paragraph: { text: str },
  heading: { level: v => num(v) && v >= 1 && v <= 4, text: str },
  code: { language: optStr, code: str, filename: optStr },
  terminal: { command: optStr, stdout: optStr, stderr: optStr, exit_code: optNum },
  status: { status: STATUS, text: str },
  card: { variant: STATUS, title: optStr, text: str },
  tests: { passed: num, total: num, items: arr(i => i && str(i.name) && typeof i.passed === 'boolean' && optStr(i.case) && optStr(i.detail)) },
  steps: { title: optStr, collapsed: bool, items: arr(i => i && str(i.title) && (i.status === undefined || oneOf('pending', 'running', 'done', 'failed', 'skipped')(i.status)) && optStr(i.note)) },
  progress: { value: v => num(v) && v >= 0 && v <= 1, label: optStr },
  stats: { items: arr(i => i && str(i.label) && cell(i.value), 24) },
  table: { headers: arr(cell, 50), rows: grid },
  comparison: { headers: arr(cell, 50), rows: grid },
  expandable: { title: str, text: str },
  divider: {},
  math: { tex: str, display: bool },
  sources: { items: arr(i => i && num(i.n) && str(i.title) && optStr(i.url) && optStr(i.license), 50) },
  confidence: { level: str, reasons: arr(str, 20) },
  file: { path: str, note: optStr },
  image: { src: v => str(v) && (/^https:\/\//.test(v) || /^data:image\/(png|jpeg|gif|webp);base64,[A-Za-z0-9+/=]+$/.test(v)), alt: optStr },
  button: { label: str, action: oneOf('send'), value: str },
  loading: { text: optStr },
};

/** → {ok: true, block} or {ok: false, reason} */
export function validate(block) {
  if (!block || typeof block !== 'object' || Array.isArray(block)) return { ok: false, reason: 'blok nie jest obiektem' };
  const schema = SCHEMAS[block.type];
  if (!schema) return { ok: false, reason: `nieznany typ komponentu „${String(block.type).slice(0, 40)}”` };
  for (const [field, check] of Object.entries(schema)) {
    if (!check(block[field])) return { ok: false, reason: `pole „${field}” komponentu ${block.type} ma zły format` };
  }
  return { ok: true, block };
}

/** Parse the JSON of an ```aether-component fence (one block or an array of blocks). */
export function parseComponent(raw) {
  let v;
  try { v = JSON.parse(raw); } catch { return [{ ok: false, reason: 'niepoprawny JSON komponentu', raw }]; }
  const list = Array.isArray(v) ? v.slice(0, 50) : [v];
  return list.map(b => ({ ...validate(b), raw: JSON.stringify(b, null, 2) }));
}

/** Blocks of a stored message: metadata.blocks when present, otherwise its text as Markdown. */
export function messageBlocks(message) {
  const md = message.metadata || {};
  if (md.protocol === PROTOCOL && Array.isArray(md.blocks) && md.blocks.length) return md.blocks;
  return [{ type: 'markdown', text: message.content || '' }];
}
