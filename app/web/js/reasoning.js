// ReasoningController + FastmodeController: the effort level and Fastmode sent with every message.
// Levels and their descriptions come from the server (/api/info), so the menu shows exactly what
// the backend will do.
import { h, icon, clear } from './dom.js';
import { settings } from './settings.js';

export class ReasoningController {
  constructor(levels) {
    this.levels = levels;
    this.button = h('button', { class: 'chip', type: 'button', 'aria-haspopup': 'menu', title: 'Poziom rozumowania' });
    this.button.addEventListener('click', e => { e.stopPropagation(); this.toggleMenu(); });
    settings.onChange(k => { if (!k || k === 'effort') this.render(); });
    this.render();
  }

  get level() {
    const v = settings.get('effort');
    return this.levels.find(l => l.name === v) ? v : 'high';
  }

  render() {
    const l = this.levels.find(x => x.name === this.level);
    clear(this.button).append(icon('brain', 16), h('span', { text: l ? l.label.replace('VERY HIGH', 'Very High').toLowerCase().replace(/^\w/, c => c.toUpperCase()) : '' }), icon('chevron', 14));
  }

  toggleMenu() {
    const existing = document.querySelector('.popover.levels');
    if (existing) { existing.remove(); return; }
    document.querySelectorAll('.popover').forEach(p => p.remove());
    const close = () => { pop.remove(); document.removeEventListener('mousedown', outside); };
    const outside = e => { if (!pop.contains(e.target) && e.target !== this.button) close(); };
    const pop = h('div', { class: 'popover levels', role: 'menu' },
      h('div', { class: 'popover-title', text: 'Poziom rozumowania' }),
      ...this.levels.map(l => h('button', {
        type: 'button', role: 'menuitemradio', 'aria-checked': String(l.name === this.level),
        class: l.name === this.level ? 'selected' : '',
        onclick: () => { settings.set('effort', l.name); close(); },
      }, h('span', { class: 'level-text' }, h('strong', { text: l.label }), h('small', { text: l.description })),
         l.name === this.level ? icon('check', 16) : h('span', { class: 'icon-space' }))));
    document.body.append(pop);
    const r = this.button.getBoundingClientRect();
    pop.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - pop.offsetWidth - 8))}px`;
    pop.style.top = `${Math.max(8, r.top - pop.offsetHeight - 6)}px`;
    setTimeout(() => document.addEventListener('mousedown', outside), 0);
  }
}

export class FastmodeController {
  constructor(description) {
    this.button = h('button', { class: 'chip toggle', type: 'button', 'aria-pressed': 'false', title: `Fastmode: ${description}` },
      icon('bolt', 16), h('span', { text: 'Fast' }));
    this.button.addEventListener('click', () => settings.set('fast', !settings.get('fast')));
    settings.onChange(k => { if (!k || k === 'fast') this.render(); });
    this.render();
  }

  get enabled() { return !!settings.get('fast'); }

  render() {
    this.button.classList.toggle('on', this.enabled);
    this.button.setAttribute('aria-pressed', String(this.enabled));
  }
}
