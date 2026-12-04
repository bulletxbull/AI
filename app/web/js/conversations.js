// ConversationManager: the sidebar list — grouping by date, search, rename, pin, delete.
import { api } from './api.js';
import { h, clear, icon, iconButton, toast, confirmDialog } from './dom.js';

const DAY = 86400;

function group(c, now) {
  if (c.pinned) return 'Przypięte';
  const start = new Date(now * 1000);
  start.setHours(0, 0, 0, 0);
  const today = start.getTime() / 1000;
  const t = c.updated_at;
  if (t >= today) return 'Dzisiaj';
  if (t >= today - DAY) return 'Wczoraj';
  if (t >= today - 7 * DAY) return 'Ostatnie 7 dni';
  if (t >= today - 30 * DAY) return 'Ostatnie 30 dni';
  return new Date(t * 1000).toLocaleDateString('pl-PL', { month: 'long', year: 'numeric' });
}

export class ConversationManager {
  constructor(listEl, { onOpen, onDeleted }) {
    this.el = listEl;
    this.items = [];
    this.activeId = null;
    this.query = '';
    this.onOpen = onOpen;
    this.onDeleted = onDeleted;
    this.searchTimer = null;
  }

  async refresh() {
    try {
      const q = this.query.trim();
      this.items = await api.get(`/conversations?limit=200${q ? `&q=${encodeURIComponent(q)}` : ''}`);
      this.render();
    } catch (e) {
      toast(e.message, 'error');
    }
  }

  search(q) {
    this.query = q;
    clearTimeout(this.searchTimer);
    this.searchTimer = setTimeout(() => this.refresh(), 200);
  }

  setActive(id) {
    this.activeId = id;
    for (const el of this.el.querySelectorAll('.conv')) el.classList.toggle('active', Number(el.dataset.id) === id);
  }

  /** A conversation changed on the server (new message, auto title): move it to the top. */
  touch(conv) {
    const i = this.items.findIndex(c => c.id === conv.id);
    if (i >= 0) this.items.splice(i, 1);
    this.items.unshift(conv);
    this.render();
  }

  render() {
    clear(this.el);
    if (!this.items.length) {
      this.el.append(h('p', { class: 'muted small pad', text: this.query ? 'Nic nie znaleziono.' : 'Brak rozmów. Zacznij nową.' }));
      return;
    }
    const now = Date.now() / 1000;
    const sorted = [...this.items].sort((a, b) => (b.pinned - a.pinned) || (b.updated_at - a.updated_at));
    let current = null;
    for (const c of sorted) {
      const g = group(c, now);
      if (g !== current) {
        current = g;
        this.el.append(h('div', { class: 'conv-group', text: g }));
      }
      this.el.append(this.item(c));
    }
  }

  item(c) {
    const title = h('span', { class: 'conv-title', text: c.title || 'Nowa rozmowa' });
    const menuBtn = iconButton('more', 'Opcje rozmowy', e => { e.stopPropagation(); this.menu(c, row, menuBtn); }, 'conv-more');
    const row = h('div', {
      class: `conv ${c.id === this.activeId ? 'active' : ''}`, role: 'button', tabindex: '0', dataset: { id: c.id },
      onclick: () => this.onOpen(c.id),
      onkeydown: e => { if (e.key === 'Enter') this.onOpen(c.id); },
    }, c.pinned ? icon('pin', 14) : null, title, menuBtn);
    return row;
  }

  menu(c, row, anchor) {
    document.querySelectorAll('.popover').forEach(p => p.remove());
    const close = () => { pop.remove(); document.removeEventListener('mousedown', outside); };
    const outside = e => { if (!pop.contains(e.target)) close(); };
    const pop = h('div', { class: 'popover', role: 'menu' },
      h('button', { type: 'button', role: 'menuitem', onclick: () => { close(); this.rename(c, row); } }, icon('edit', 16), 'Zmień nazwę'),
      h('button', { type: 'button', role: 'menuitem', onclick: async () => { close(); await this.pin(c); } }, icon('pin', 16), c.pinned ? 'Odepnij' : 'Przypnij'),
      h('button', { type: 'button', role: 'menuitem', class: 'danger', onclick: async () => { close(); await this.remove(c); } }, icon('trash', 16), 'Usuń'));
    document.body.append(pop);
    const r = anchor.getBoundingClientRect();
    pop.style.top = `${Math.min(r.bottom + 4, window.innerHeight - pop.offsetHeight - 8)}px`;
    pop.style.left = `${Math.min(r.left, window.innerWidth - pop.offsetWidth - 8)}px`;
    setTimeout(() => document.addEventListener('mousedown', outside), 0);
  }

  rename(c, row) {
    const input = h('input', { class: 'conv-rename', value: c.title || '', maxlength: 200, 'aria-label': 'Nowa nazwa rozmowy' });
    const titleEl = row.querySelector('.conv-title');
    titleEl.replaceWith(input);
    input.focus();
    input.select();
    let done = false;
    const finish = async save => {
      if (done) return;
      done = true;
      const t = input.value.trim();
      if (save && t && t !== c.title) {
        try {
          Object.assign(c, await api.patch(`/conversations/${c.id}`, { title: t }));
        } catch (e) { toast(e.message, 'error'); }
      }
      this.render();
    };
    input.addEventListener('keydown', e => {
      if (e.key === 'Enter') finish(true);
      if (e.key === 'Escape') finish(false);
      e.stopPropagation();
    });
    input.addEventListener('click', e => e.stopPropagation());
    input.addEventListener('blur', () => finish(true));
  }

  async pin(c) {
    try {
      Object.assign(c, await api.patch(`/conversations/${c.id}`, { pinned: !c.pinned }));
      this.render();
    } catch (e) { toast(e.message, 'error'); }
  }

  async remove(c) {
    if (!await confirmDialog('Usunąć rozmowę?', `„${c.title || 'Nowa rozmowa'}” zostanie usunięta razem z wiadomościami. Tego nie da się cofnąć.`)) return;
    try {
      await api.del(`/conversations/${c.id}`);
      this.items = this.items.filter(x => x.id !== c.id);
      this.render();
      this.onDeleted(c.id);
    } catch (e) { toast(e.message, 'error'); }
  }
}
