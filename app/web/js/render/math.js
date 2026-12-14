// A small TeX → MathML converter (MathML Core is rendered natively by Chrome, Edge, Firefox and
// Safari — no external library, nothing executed). Covers what answers usually need: ^ _ \frac
// \sqrt \sum \int \lim, Greek letters, relations, arrows, \left( \right), \text, \mathbb,
// matrices (pmatrix/bmatrix), accents. Anything it cannot parse is shown as the TeX source.

const NS = 'http://www.w3.org/1998/Math/MathML';
const el = (tag, children = [], attrs = {}) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  for (const c of children) e.append(typeof c === 'string' ? document.createTextNode(c) : c);
  return e;
};

const GREEK = {
  alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ϵ', varepsilon: 'ε', zeta: 'ζ', eta: 'η', theta: 'θ', vartheta: 'ϑ',
  iota: 'ι', kappa: 'κ', lambda: 'λ', mu: 'μ', nu: 'ν', xi: 'ξ', pi: 'π', varpi: 'ϖ', rho: 'ρ', sigma: 'σ', tau: 'τ',
  upsilon: 'υ', phi: 'ϕ', varphi: 'φ', chi: 'χ', psi: 'ψ', omega: 'ω', Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ',
  Xi: 'Ξ', Pi: 'Π', Sigma: 'Σ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω', ell: 'ℓ', hbar: 'ℏ', infty: '∞', partial: '∂', nabla: '∇',
  emptyset: '∅', aleph: 'ℵ',
};
const OPS = {
  cdot: '⋅', times: '×', div: '÷', pm: '±', mp: '∓', le: '≤', leq: '≤', ge: '≥', geq: '≥', ne: '≠', neq: '≠', approx: '≈',
  equiv: '≡', sim: '∼', simeq: '≃', cong: '≅', propto: '∝', in: '∈', notin: '∉', ni: '∋', subset: '⊂', subseteq: '⊆',
  supset: '⊃', supseteq: '⊇', cup: '∪', cap: '∩', setminus: '∖', land: '∧', lor: '∨', wedge: '∧', vee: '∨', neg: '¬', lnot: '¬',
  forall: '∀', exists: '∃', to: '→', rightarrow: '→', leftarrow: '←', Rightarrow: '⇒', Leftarrow: '⇐', leftrightarrow: '↔',
  Leftrightarrow: '⇔', iff: '⇔', implies: '⇒', mapsto: '↦', ldots: '…', cdots: '⋯', dots: '…', vdots: '⋮', ddots: '⋱',
  circ: '∘', bullet: '∙', star: '⋆', ast: '∗', oplus: '⊕', otimes: '⊗', perp: '⊥', parallel: '∥', angle: '∠', degree: '°',
  langle: '⟨', rangle: '⟩', lfloor: '⌊', rfloor: '⌋', lceil: '⌈', rceil: '⌉', mid: '∣', vert: '|', Vert: '‖', lbrace: '{',
  rbrace: '}', ll: '≪', gg: '≫', prime: '′', triangle: '△', square: '□',
};
const BIG = { sum: '∑', prod: '∏', coprod: '∐', int: '∫', iint: '∬', iiint: '∭', oint: '∮', bigcup: '⋃', bigcap: '⋂' };
const FUNCS = ['sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'arcsin', 'arccos', 'arctan', 'sinh', 'cosh', 'tanh', 'log', 'ln',
  'lg', 'exp', 'det', 'dim', 'ker', 'deg', 'gcd', 'max', 'min', 'sup', 'inf', 'arg', 'mod'];
const LIMITS = ['lim', 'limsup', 'liminf', 'max', 'min', 'sup', 'inf'];
const ACCENTS = { hat: '^', bar: '¯', overline: '¯', vec: '→', dot: '˙', ddot: '¨', tilde: '~', widehat: '^', widetilde: '~' };
const BB = { R: 'ℝ', N: 'ℕ', Z: 'ℤ', Q: 'ℚ', C: 'ℂ', P: 'ℙ' };

class Parser {
  constructor(src) { this.s = src; this.i = 0; }
  peek() { return this.s[this.i]; }
  ws() { while (this.i < this.s.length && /\s/.test(this.s[this.i])) this.i++; }

  command() {
    this.i++; // backslash
    const m = this.s.slice(this.i).match(/^([A-Za-z]+|.)/);
    if (!m) throw new Error('\\');
    this.i += m[1].length;
    return m[1];
  }

  group() {
    this.ws();
    if (this.peek() === '{') {
      this.i++;
      const row = this.list('}');
      this.i++;
      return row;
    }
    return this.atom();
  }

  rawGroup() {
    this.ws();
    if (this.peek() !== '{') return this.s[this.i++] || '';
    let depth = 0;
    const start = ++this.i;
    while (this.i < this.s.length) {
      if (this.s[this.i] === '{') depth++;
      else if (this.s[this.i] === '}') { if (depth === 0) break; depth--; }
      this.i++;
    }
    const t = this.s.slice(start, this.i);
    this.i++;
    return t;
  }

  list(end) {
    const items = [];
    for (;;) {
      this.ws();
      if (this.i >= this.s.length) { if (end) throw new Error('unclosed'); break; }
      const c = this.peek();
      if (end && c === end) break;
      if (c === '}' && end !== '}') throw new Error('}');
      if (end === 'right' && this.s.startsWith('\\right', this.i)) break;
      if (end === 'env' && (this.s.startsWith('\\end', this.i) || this.s.startsWith('\\\\', this.i) || c === '&')) break;
      items.push(this.scripted());
    }
    return items.length === 1 ? items[0] : el('mrow', items);
  }

  scripted() {
    let base = this.atom();
    let sub = null, sup = null;
    for (;;) {
      this.ws();
      const c = this.peek();
      if (c === '^' && !sup) { this.i++; sup = this.group(); }
      else if (c === '_' && !sub) { this.i++; sub = this.group(); }
      else if (c === "'") { this.i++; sup = el('mo', ['′']); }
      else break;
    }
    const under = base.getAttribute && base.getAttribute('data-limits') === '1';
    if (sub && sup) return el(under ? 'munderover' : 'msubsup', [base, sub, sup]);
    if (sub) return el(under ? 'munder' : 'msub', [base, sub]);
    if (sup) return el(under ? 'mover' : 'msup', [base, sup]);
    return base;
  }

  atom() {
    this.ws();
    const c = this.peek();
    if (c === '{') { this.i++; const r = this.list('}'); this.i++; return r; }
    if (c === '\\') return this.cmd();
    this.i++;
    if (/[0-9.]/.test(c)) {
      let n = c;
      while (/[0-9.,]/.test(this.peek() || '') && !(this.peek() === ',' && !/[0-9]/.test(this.s[this.i + 1] || ''))) n += this.s[this.i++];
      return el('mn', [n]);
    }
    if (/[A-Za-z]/.test(c)) return el('mi', [c]);
    if (c === '-') return el('mo', ['−']);
    return el('mo', [c]);
  }

  cmd() {
    const name = this.command();
    if (name === '\\') return el('mspace', [], { linebreak: 'newline' });
    if (name in GREEK) return el('mi', [GREEK[name]], /^[A-Z]/.test(name) ? { mathvariant: 'normal' } : {});
    if (name in OPS) return el('mo', [OPS[name]]);
    if (name in BIG) { const o = el('mo', [BIG[name]], { largeop: 'true' }); if (!name.includes('int')) o.setAttribute('data-limits', '1'); return o; }
    if (FUNCS.includes(name) || LIMITS.includes(name)) { const f = el('mi', [name], { mathvariant: 'normal' }); if (LIMITS.includes(name)) f.setAttribute('data-limits', '1'); return f; }
    if (name === 'lim') { const f = el('mi', ['lim'], { mathvariant: 'normal' }); f.setAttribute('data-limits', '1'); return f; }
    if (name === 'frac' || name === 'dfrac' || name === 'tfrac') return el('mfrac', [this.group(), this.group()]);
    if (name === 'binom') return el('mrow', [el('mo', ['(']), el('mfrac', [this.group(), this.group()], { linethickness: '0' }), el('mo', [')'])]);
    if (name === 'sqrt') {
      this.ws();
      if (this.peek() === '[') { this.i++; const end = this.s.indexOf(']', this.i); const idx = new Parser(this.s.slice(this.i, end)).list(); this.i = end + 1; return el('mroot', [this.group(), idx]); }
      return el('msqrt', [this.group()]);
    }
    if (name in ACCENTS) return el('mover', [this.group(), el('mo', [ACCENTS[name]], { stretchy: 'true' })], { accent: 'true' });
    if (name === 'underline') return el('munder', [this.group(), el('mo', ['_'], { stretchy: 'true' })]);
    if (name === 'text' || name === 'mathrm' || name === 'textrm' || name === 'operatorname' || name === 'textbf' || name === 'mathbf') {
      const t = this.rawGroup();
      return el(name === 'text' || name === 'textrm' ? 'mtext' : 'mi', [t], { mathvariant: name.endsWith('bf') ? 'bold' : 'normal' });
    }
    if (name === 'mathbb') { const t = this.rawGroup(); return el('mi', [[...t].map(ch => BB[ch] || ch).join('')]); }
    if (name === 'mathcal') { const t = this.rawGroup(); return el('mi', [t], { mathvariant: 'script' }); }
    if (name === 'left') {
      this.ws();
      const open = this.delim();
      const inner = this.list('right');
      this.command(); // right
      this.ws();
      const close = this.delim();
      return el('mrow', [el('mo', [open], { stretchy: 'true' }), inner, el('mo', [close], { stretchy: 'true' })]);
    }
    if (['quad', 'qquad', ',', ';', ':', '!', ' '].includes(name)) return el('mspace', [], { width: { quad: '1em', qquad: '2em', ',': '0.17em', ';': '0.28em', ':': '0.22em', '!': '0', ' ': '0.25em' }[name] });
    if (name === 'begin') {
      const env = this.rawGroup();
      const rows = [];
      let row = [];
      for (;;) {
        row.push(el('mtd', [this.list('env')]));
        if (this.s.startsWith('&', this.i)) { this.i++; continue; }
        if (this.s.startsWith('\\\\', this.i)) { this.i += 2; rows.push(el('mtr', row)); row = []; continue; }
        if (this.s.startsWith('\\end', this.i)) { this.i += 4; this.rawGroup(); rows.push(el('mtr', row)); break; }
        throw new Error('env');
      }
      const t = el('mtable', rows);
      const fences = { pmatrix: ['(', ')'], bmatrix: ['[', ']'], vmatrix: ['|', '|'], Bmatrix: ['{', '}'], cases: ['{', ''] }[env];
      return fences ? el('mrow', [el('mo', [fences[0]]), t, fences[1] ? el('mo', [fences[1]]) : el('mrow')]) : t;
    }
    if (name === '{' || name === '}' || name === '%' || name === '$' || name === '&' || name === '#' || name === '_') return el('mo', [name]);
    throw new Error(`\\${name}`);
  }

  delim() {
    if (this.peek() === '\\') {
      const n = this.command();
      return { langle: '⟨', rangle: '⟩', '{': '{', '}': '}', '|': '‖', vert: '|', Vert: '‖', lfloor: '⌊', rfloor: '⌋', lceil: '⌈', rceil: '⌉' }[n] || '';
    }
    const c = this.s[this.i++];
    return c === '.' ? '' : c;
  }
}

export function renderMath(tex, display) {
  try {
    const p = new Parser(tex.trim());
    const body = p.list();
    const m = el('math', [body], display ? { display: 'block' } : {});
    const wrap = document.createElement('span');
    wrap.className = display ? 'math display' : 'math';
    wrap.title = tex;
    wrap.append(m);
    return wrap;
  } catch {
    const code = document.createElement('code');
    code.className = 'inline math-fallback';
    code.title = 'nie udało się wyrenderować wzoru';
    code.textContent = display ? tex : `$${tex}$`;
    return code;
  }
}
