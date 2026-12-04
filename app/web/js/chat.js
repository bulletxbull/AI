// ChatManager: the conversation view — history (paged), sending, streaming answers, Stop,
// copy / regenerate / edit / continue / good / bad, and the message field.
import { api } from './api.js';
import { h, clear, icon, iconButton, toast, copyText, formatTime } from './dom.js';
import { renderBlocks } from './render/message.js';
import { messageBlocks } from './render/protocol.js';
import { StreamingManager } from './streaming.js';
import { ReasoningController, FastmodeController } from './reasoning.js';
import { STTManager } from './stt.js';
import { settings } from './settings.js';
import { persistence } from './persistence.js';

const PAGE = 30;
const NEAR_BOTTOM = 120;

export class ChatManager {
  constructor({ info, user, conversations }) {
    this.info = info;
    this.user = user;
    this.conversations = conversations;
    this.conversationId = null;
    this.messages = [];
    this.hasMore = false;
    this.loadingOlder = false;
    this.stream = new StreamingManager();
    this.stickToBottom = true;
    this.build();
  }

  // ───────────── layout ─────────────

  build() {
    this.list = h('div', { class: 'messages', role: 'log', 'aria-label': 'Rozmowa' });
    this.welcome = h('div', { class: 'welcome' },
      h('h1', { text: `Hey, ${this.user.username}. Ready to dive in?` }),
      !this.info.model.available ? h('p', { class: 'muted', text: 'Model nie jest załadowany na serwerze — odpowiedzi są niedostępne.' }) : null);
    this.scroller = h('div', { class: 'scroller' }, this.welcome, this.list);
    this.scroller.addEventListener('scroll', () => this.onScroll(), { passive: true });

    this.input = h('textarea', { class: 'composer-input', rows: 1, placeholder: 'Napisz do AETHER…', 'aria-label': 'Wiadomość', maxlength: 20000 });
    this.input.addEventListener('input', () => { this.autosize(); this.updateSend(); this.saveDraft(); });
    this.input.addEventListener('keydown', e => this.onKey(e));
    this.reasoning = new ReasoningController(this.info.effort_levels);
    this.fast = new FastmodeController(this.info.fastmode);
    this.sendBtn = h('button', { class: 'send-btn', type: 'button', 'aria-label': 'Wyślij', title: 'Wyślij (Enter)' }, icon('send', 18));
    this.sendBtn.addEventListener('click', () => (this.stream.running ? this.stream.stop() : this.submit()));
    this.sttBar = h('div', { class: 'stt-bar', hidden: true, role: 'status' });
    this.stt = new STTManager(this.info, { insert: t => this.insertText(t), bar: this.sttBar });
    this.modeNote = h('span', { class: 'mode-note' });
    settings.onChange(() => this.updateModeNote());
    this.updateModeNote();
    this.composer = h('div', { class: 'composer' },
      this.sttBar,
      h('div', { class: 'composer-box' }, this.input,
        h('div', { class: 'composer-row' },
          h('div', { class: 'composer-left' }, this.reasoning.button, this.fast.button, this.modeNote),
          h('div', { class: 'composer-right' }, this.stt.button, this.sendBtn))),
      h('p', { class: 'disclaimer', text: 'AETHER to mały model i często się myli — sprawdzaj ważne informacje.' }));
    this.el = h('main', { class: 'chat' }, this.scroller, this.composer);
    this.updateSend();
  }

  updateModeNote() {
    const level = this.info.effort_levels.find(l => l.name === settings.get('effort'));
    this.modeNote.textContent = settings.get('fast') ? `Fastmode · ${level ? level.label : ''}` : '';
  }

  autosize() {
    this.input.style.height = 'auto';
    this.input.style.height = `${Math.min(this.input.scrollHeight, Math.round(window.innerHeight * 0.4))}px`;
  }

  updateSend() {
    const running = this.stream.running;
    this.sendBtn.replaceChildren(icon(running ? 'stop' : 'send', 18));
    this.sendBtn.classList.toggle('stop', running);
    this.sendBtn.setAttribute('aria-label', running ? 'Zatrzymaj generowanie' : 'Wyślij');
    this.sendBtn.title = running ? 'Zatrzymaj generowanie' : 'Wyślij (Enter)';
    this.sendBtn.disabled = !running && (!this.input.value.trim() || !this.info.model.available);
  }

  onKey(e) {
    if (e.key !== 'Enter' || e.isComposing) return;
    const send = settings.get('sendOnEnter') ? !e.shiftKey : (e.ctrlKey || e.metaKey);
    if (send) {
      e.preventDefault();
      if (!this.stream.running) this.submit();
    }
  }

  insertText(t) {
    const { selectionStart: a, selectionEnd: b, value } = this.input;
    const before = value.slice(0, a);
    const sep = before && !/\s$/.test(before) ? ' ' : '';
    this.input.value = before + sep + t + value.slice(b);
    const pos = (before + sep + t).length;
    this.input.focus();
    this.input.setSelectionRange(pos, pos);
    this.autosize();
    this.updateSend();
    this.saveDraft();
  }

  saveDraft() {
    clearTimeout(this.draftTimer);
    const id = this.conversationId;
    const text = this.input.value;
    this.draftTimer = setTimeout(() => persistence.saveDraft(id, text), 250);
  }

  setEmpty(empty) {
    this.el.classList.toggle('empty', empty);
    this.welcome.hidden = !empty;
  }

  // ───────────── conversations ─────────────

  newChat() {
    if (this.stream.running) { toast('Poczekaj na koniec odpowiedzi albo ją zatrzymaj.'); return false; }
    persistence.saveDraft(this.conversationId, this.input.value);
    this.conversationId = null;
    this.messages = [];
    this.hasMore = false;
    clear(this.list);
    this.setEmpty(true);
    this.input.value = persistence.draft(null);
    this.autosize();
    this.updateSend();
    persistence.setLastConversation(null);
    this.conversations.setActive(null);
    this.input.focus();
    return true;
  }

  async open(id) {
    if (this.stream.running) { toast('Poczekaj na koniec odpowiedzi albo ją zatrzymaj.'); return false; }
    persistence.saveDraft(this.conversationId, this.input.value);
    let r;
    try { r = await api.get(`/conversations/${id}?limit=${PAGE}`); } catch (e) { toast(e.message, 'error'); return false; }
    this.conversationId = id;
    this.messages = r.messages;
    this.hasMore = r.messages.length === PAGE;
    clear(this.list);
    for (const m of this.messages) this.list.append(this.renderMessage(m));
    this.setEmpty(!this.messages.length);
    this.input.value = persistence.draft(id);
    this.autosize();
    this.updateSend();
    persistence.setLastConversation(id);
    this.conversations.setActive(id);
    this.stickToBottom = true;
    this.scrollToBottom();
    return true;
  }

  onScroll() {
    const s = this.scroller;
    this.stickToBottom = s.scrollHeight - s.scrollTop - s.clientHeight < NEAR_BOTTOM;
    if (s.scrollTop < 300 && this.hasMore && !this.loadingOlder) this.loadOlder();
  }

  async loadOlder() {
    if (!this.messages.length) return;
    this.loadingOlder = true;
    const id = this.conversationId;
    try {
      const r = await api.get(`/conversations/${id}?limit=${PAGE}&before_id=${this.messages[0].id}`);
      if (id !== this.conversationId) return;
      const prevHeight = this.scroller.scrollHeight;
      const frag = document.createDocumentFragment();
      for (const m of r.messages) frag.append(this.renderMessage(m));
      this.list.prepend(frag);
      this.messages = [...r.messages, ...this.messages];
      this.hasMore = r.messages.length === PAGE;
      this.scroller.scrollTop += this.scroller.scrollHeight - prevHeight; // keep the view where it was
    } catch (e) {
      toast(e.message, 'error');
    } finally {
      this.loadingOlder = false;
    }
  }

  scrollToBottom() {
    requestAnimationFrame(() => { this.scroller.scrollTop = this.scroller.scrollHeight; });
  }

  // ───────────── messages ─────────────

  renderMessage(m) {
    return m.role === 'user' ? this.renderUser(m) : this.renderAssistant(m);
  }

  renderUser(m) {
    const bubble = h('div', { class: 'bubble', text: m.content });
    const el = h('div', { class: 'msg user', dataset: { id: m.id } }, bubble,
      h('div', { class: 'msg-actions' },
        iconButton('copy', 'Kopiuj', () => this.copy(m.content)),
        iconButton('edit', 'Edytuj wiadomość', () => this.edit(m, el))));
    return el;
  }

  assistantFooter(m) {
    const md = m.metadata || {};
    const st = md.stats || {};
    const parts = [];
    if (st.time_ms != null) parts.push(formatTime(st.time_ms));
    if (st.tokens != null) parts.push(`${st.tokens} tok.`);
    if (st.tokens_per_s != null) parts.push(`${st.tokens_per_s} tok/s`);
    if (md.effort) parts.push(`${md.effort}${md.fast ? ' · fast' : ''}`);
    if (md.route) parts.push(md.route);
    if (md.confidence && md.confidence.level) parts.push(`pewność ${md.confidence.level}`);
    if (md.state === 'stopped') parts.push('zatrzymano');
    if (md.continued) parts.push(`kontynuowano ×${md.continued}`);
    const fb = md.feedback;
    const canContinue = typeof md.route === 'string' && md.route.startsWith('model') && !md.route.includes('piaskownic');
    const good = iconButton('up', 'Dobra odpowiedź', () => this.feedback(m, fb === 'good' ? null : 'good'), fb === 'good' ? 'on' : '');
    const bad = iconButton('down', 'Zła odpowiedź', () => this.feedback(m, fb === 'bad' ? null : 'bad'), fb === 'bad' ? 'on' : '');
    return h('div', { class: 'msg-footer' },
      h('div', { class: 'msg-actions' },
        iconButton('copy', 'Kopiuj', () => this.copy(m.content)),
        iconButton('refresh', 'Wygeneruj ponownie', () => this.regenerate(m)),
        canContinue ? iconButton('forward', 'Kontynuuj generowanie', () => this.continueAnswer(m)) : null,
        good, bad),
      h('span', { class: 'msg-meta', text: parts.join(' · '), title: (md.confidence && md.confidence.reasons || []).join('\n') }));
  }

  thinkingPanel(lines, live) {
    const list = h('ol', { class: 'thinking-list' }, lines.map(t => h('li', { class: /^\s/.test(t) ? 'sub' : '', text: t.trim() })));
    const d = h('details', { class: `thinking ${live ? 'live' : ''}` },
      h('summary', {}, live ? h('span', { class: 'spinner' }) : icon('brain', 15), h('span', { class: 'thinking-label', text: live ? 'Myślę…' : 'Myślenie' }), icon('chevron', 14)),
      list);
    return d;
  }

  renderAssistant(m) {
    const md = m.metadata || {};
    const body = h('div', { class: 'msg-body' }, renderBlocks(messageBlocks(m), { onSend: t => this.sendText(t) }));
    const thinking = settings.get('showThinking') && Array.isArray(md.thinking) && md.thinking.length ? this.thinkingPanel(md.thinking, false) : null;
    return h('div', { class: 'msg assistant', dataset: { id: m.id } }, h('div', { class: 'avatar', text: 'Æ', 'aria-hidden': 'true' }),
      h('div', { class: 'msg-main' }, thinking, body, this.assistantFooter(m)));
  }

  replaceMessage(oldEl, m) {
    const i = this.messages.findIndex(x => x.id === m.id);
    if (i >= 0) this.messages[i] = m;
    const el = this.renderMessage(m);
    oldEl.replaceWith(el);
    return el;
  }

  async copy(text) {
    toast(await copyText(text) ? 'Skopiowano' : 'Nie udało się skopiować', 'info');
  }

  async feedback(m, value) {
    try {
      const updated = await api.post(`/messages/${m.id}/feedback`, { value });
      const el = this.list.querySelector(`.msg[data-id="${m.id}"]`);
      if (el) this.replaceMessage(el, { ...m, metadata: updated.metadata });
      if (value) toast(value === 'good' ? 'Dziękuję za ocenę' : 'Zapisano: zła odpowiedź');
    } catch (e) { toast(e.message, 'error'); }
  }

  /** Remove `m` and everything after it — on the server and on screen. */
  async truncateFrom(m) {
    await api.post(`/messages/${m.id}/truncate`);
    const i = this.messages.findIndex(x => x.id === m.id);
    if (i >= 0) this.messages.splice(i);
    let el = this.list.querySelector(`.msg[data-id="${m.id}"]`);
    while (el) { const next = el.nextElementSibling; el.remove(); el = next; }
  }

  async regenerate(m) {
    if (this.stream.running) return;
    const i = this.messages.findIndex(x => x.id === m.id);
    const userMsg = [...this.messages.slice(0, i)].reverse().find(x => x.role === 'user');
    if (!userMsg) { toast('Brak pytania do ponownego wygenerowania', 'error'); return; }
    try {
      await this.truncateFrom(userMsg);
      await this.sendText(userMsg.content);
    } catch (e) { toast(e.message, 'error'); }
  }

  edit(m, el) {
    if (this.stream.running) return;
    const ta = h('textarea', { class: 'edit-input', rows: 3 });
    ta.value = m.content;
    const cancel = () => box.replaceWith(el);
    const save = async () => {
      const t = ta.value.trim();
      if (!t) return;
      if (t === m.content) { cancel(); return; }
      try {
        box.replaceWith(el);
        await this.truncateFrom(m);
        await this.sendText(t);
      } catch (e) { toast(e.message, 'error'); }
    };
    ta.addEventListener('keydown', e => {
      if (e.key === 'Escape') cancel();
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); save(); }
    });
    const box = h('div', { class: 'msg user editing' }, h('div', { class: 'edit-box' }, ta,
      h('p', { class: 'muted small', text: 'Zapisanie usunie odpowiedzi po tej wiadomości i wygeneruje nową.' }),
      h('div', { class: 'modal-actions' },
        h('button', { class: 'btn', type: 'button', text: 'Anuluj', onclick: cancel }),
        h('button', { class: 'btn primary', type: 'button', text: 'Wyślij', onclick: save }))));
    el.replaceWith(box);
    ta.focus();
    ta.setSelectionRange(ta.value.length, ta.value.length);
  }

  // ───────────── sending & streaming ─────────────

  async submit() {
    const text = this.input.value.trim();
    if (!text || this.stream.running) return;
    this.input.value = '';
    this.autosize();
    persistence.saveDraft(this.conversationId, '');
    try {
      await this.sendText(text);
    } catch (e) {
      toast(e.message, 'error');
      if (!this.input.value) { this.input.value = text; this.autosize(); }
    }
    this.updateSend();
  }

  async ensureConversation() {
    if (this.conversationId != null) return this.conversationId;
    const r = await api.post('/conversations', { title: '' });
    this.conversationId = r.id;
    persistence.setLastConversation(r.id);
    persistence.saveDraft(null, '');
    const now = Math.floor(Date.now() / 1000);
    this.conversations.touch({ id: r.id, title: '', pinned: false, project_id: null, created_at: now, updated_at: now });
    this.conversations.setActive(r.id);
    return r.id;
  }

  async sendText(text) {
    if (this.stream.running) return;
    const cid = await this.ensureConversation();
    this.setEmpty(false);
    const temp = { id: -Date.now(), role: 'user', content: text, metadata: {} };
    const userEl = this.renderUser(temp);
    this.list.append(userEl);
    this.messages.push(temp);
    this.stickToBottom = true;
    await this.runStream(`/conversations/${cid}/stream`, { content: text, effort: settings.get('effort'), fast: !!settings.get('fast') }, null);
    // the stored ids of this exchange (for edit / regenerate)
    try {
      const r = await api.get(`/conversations/${cid}?limit=2`);
      const u = r.messages.find(x => x.role === 'user' && x.content === text);
      if (u) {
        Object.assign(temp, u);
        userEl.dataset.id = u.id;
      }
      this.conversations.touch(r.conversation);
    } catch { /* ids refresh on next open */ }
  }

  async continueAnswer(m) {
    if (this.stream.running) return;
    const el = this.list.querySelector(`.msg[data-id="${m.id}"]`);
    this.stickToBottom = true;
    await this.runStream(`/messages/${m.id}/continue`, { effort: settings.get('effort') }, { message: m, el });
  }

  /** Streams one generation into a live assistant element. `cont` = continuing an existing answer. */
  async runStream(path, body, cont) {
    const thinkingLines = [];
    const drafts = new Map();
    let current = null;
    const showThinking = settings.get('showThinking');
    const panel = this.thinkingPanel([], true);
    if (!showThinking) panel.hidden = true;
    const label = h('div', { class: 'draft-label' });
    const content = h('div', { class: 'msg-body streaming' });
    const cursor = h('span', { class: 'cursor', 'aria-hidden': 'true' });
    const live = h('div', { class: 'msg assistant live' }, h('div', { class: 'avatar', text: 'Æ', 'aria-hidden': 'true' }),
      h('div', { class: 'msg-main' }, panel, label, content, h('div', { class: 'msg-footer' }, h('span', { class: 'msg-meta', text: 'generowanie…' }))));
    const prefix = cont ? cont.message.content : '';
    if (cont && cont.el) cont.el.replaceWith(live);
    else this.list.append(live);

    let dirty = false;
    const render = () => {
      dirty = false;
      const list = panel.querySelector('.thinking-list');
      while (list.children.length < thinkingLines.length) {
        const t = thinkingLines[list.children.length];
        list.append(h('li', { class: /^\s/.test(t) ? 'sub' : '', text: t.trim() }));
      }
      const text = current != null ? prefix + (drafts.get(current) || '') : prefix;
      const many = drafts.size > 1 || (current != null && current > 0);
      label.textContent = current != null && many && !cont ? `wariant ${current + 1} — szkic (ostateczną odpowiedź wybiorę po porównaniu wariantów)` : '';
      clear(content).append(renderBlocks([{ type: 'markdown', text }], { streaming: true }));
      const tail = [...content.querySelectorAll('p, li, pre code, h2, h3, h4, h5, td, blockquote')].pop() || content;
      tail.append(cursor);
      if (this.stickToBottom) this.scroller.scrollTop = this.scroller.scrollHeight;
    };
    const schedule = () => {
      if (!dirty) { dirty = true; requestAnimationFrame(render); }
    };
    render();

    let final = null;
    let error = null;
    try {
      const running = this.stream.run(path, body, {
        thinking: t => { thinkingLines.push(t); schedule(); },
        draftStart: i => { current = i; drafts.set(i, ''); schedule(); },
        draft: (i, t) => { drafts.set(i, (drafts.get(i) || '') + t); current = i; schedule(); },
        final: m => { final = m; },
        error: e => { error = e; },
      });
      this.updateSend(); // the stream is registered now: the send button becomes Stop
      await running;
    } catch (e) {
      error = e.message;
    }
    this.updateSend();
    if (final) {
      const i = this.messages.findIndex(x => x.id === final.id);
      if (i >= 0) this.messages[i] = final; else this.messages.push(final);
      const el = this.renderAssistant(final);
      live.replaceWith(el);
      if (this.stickToBottom) this.scrollToBottom();
    } else {
      if (cont && cont.el) live.replaceWith(cont.el);
      else {
        live.classList.remove('live');
        clear(content).append(renderBlocks([{ type: 'status', status: 'error', text: error || 'brak odpowiedzi' }]));
        panel.classList.remove('live');
        live.querySelector('.msg-meta').textContent = '';
      }
      if (error && error !== 'zatrzymano') toast(error, 'error');
    }
  }
}
