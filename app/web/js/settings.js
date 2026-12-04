// SettingsManager: UI settings kept per user in localStorage and mirrored to the server's
// user_preferences (so they follow the account to another browser).
import { api } from './api.js';
import { h, modal, toast } from './dom.js';

const DEFAULTS = {
  effort: 'high',
  fast: false,
  sttLanguage: 'pl',
  sttBrowser: false,      // the browser's own recogniser (may send audio to the browser vendor)
  showThinking: true,
  sidebarCollapsed: false,
  sendOnEnter: true,
};
const SYNCED = ['effort', 'fast', 'sttLanguage', 'sttBrowser', 'showThinking', 'sendOnEnter'];

export class SettingsManager {
  constructor() {
    this.values = { ...DEFAULTS };
    this.key = 'aether.settings';
    this.listeners = new Set();
  }

  load(userId) {
    this.key = `aether.settings.u${userId}`;
    try { Object.assign(this.values, JSON.parse(localStorage.getItem(this.key) || '{}')); } catch { /* defaults */ }
  }

  async syncFromServer() {
    try {
      const prefs = await api.get('/user/preferences');
      for (const k of SYNCED) {
        const v = prefs[`ui.${k}`];
        if (v === undefined) continue;
        this.values[k] = typeof DEFAULTS[k] === 'boolean' ? v === 'true' : v;
      }
      this.persistLocal();
      this.emit();
    } catch { /* offline: local values stay */ }
  }

  get(k) { return this.values[k]; }

  set(k, v) {
    this.values[k] = v;
    this.persistLocal();
    this.emit(k);
    if (SYNCED.includes(k)) api.put('/user/preferences', { [`ui.${k}`]: String(v) }).catch(() => {});
  }

  persistLocal() { localStorage.setItem(this.key, JSON.stringify(this.values)); }
  onChange(fn) { this.listeners.add(fn); }
  emit(k) { for (const fn of this.listeners) fn(k, this.values); }

  open(info, user, onLogout) {
    return modal('Ustawienia', close => {
      const row = (label, hint, control) => h('label', { class: 'setting' },
        h('span', {}, h('strong', { text: label }), hint ? h('small', { class: 'muted', text: hint }) : null), control);
      const toggle = k => {
        const c = h('input', { type: 'checkbox', class: 'switch' });
        c.checked = !!this.values[k];
        c.addEventListener('change', () => this.set(k, c.checked));
        return c;
      };
      const lang = h('select', {}, ...info.stt.languages.map(l => h('option', { value: l, text: { pl: 'polski', en: 'angielski', de: 'niemiecki', fr: 'francuski', es: 'hiszpański', auto: 'automatycznie' }[l] || l })));
      lang.value = this.values.sttLanguage;
      lang.addEventListener('change', () => this.set('sttLanguage', lang.value));
      const sttInfo = info.stt.available ? `silnik serwera: ${info.stt.engine}` : 'serwer nie ma silnika rozpoznawania mowy (whisper.cpp)';
      const exportBtn = h('button', { class: 'btn', type: 'button', text: 'Eksportuj moje dane (JSON)', onclick: async () => {
        try {
          const data = await api.get('/user/export');
          const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
          const a = h('a', { href: url, download: `aether-${user.username}.json` });
          document.body.append(a); a.click(); a.remove();
          setTimeout(() => URL.revokeObjectURL(url), 5000);
        } catch (e) { toast(e.message, 'error'); }
      } });
      return h('div', { class: 'settings' },
        h('h3', { text: 'Rozmowa' }),
        row('Enter wysyła wiadomość', 'Shift+Enter — nowa linia (wyłączone: Ctrl+Enter wysyła)', toggle('sendOnEnter')),
        row('Pokazuj przebieg rozumowania', 'panel „Myślenie” przy odpowiedziach', toggle('showThinking')),
        h('h3', { text: 'Mowa' }),
        row('Język rozpoznawania', sttInfo, lang),
        row('Rozpoznawanie w przeglądarce', 'gdy serwer nie ma silnika; Chrome wysyła dźwięk do usługi Google', toggle('sttBrowser')),
        h('h3', { text: 'Konto' }),
        h('p', { class: 'muted small', text: `${user.username} · rola ${user.role} · AETHER ${info.version} · ${info.model.available ? info.model.description : 'model niezaładowany'}` }),
        h('div', { class: 'modal-actions left' }, exportBtn,
          h('button', { class: 'btn danger', type: 'button', text: 'Wyloguj', onclick: () => { close(); onLogout(); } })));
    });
  }
}

export const settings = new SettingsManager();
