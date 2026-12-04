// AETHER web UI — startup and the page layout (sidebar + chat).
import { api } from './api.js';
import { h, clear, icon, iconButton, toast } from './dom.js';
import { UserManager } from './user.js';
import { settings } from './settings.js';
import { persistence } from './persistence.js';
import { ConversationManager } from './conversations.js';
import { ChatManager } from './chat.js';

const root = document.getElementById('app');

async function start() {
  let info;
  try {
    info = await api.get('/info');
  } catch (e) {
    clear(root).append(h('div', { class: 'login-screen' }, h('div', { class: 'login-card' },
      h('div', { class: 'logo-mark big', text: 'Æ' }), h('h1', { text: 'Brak połączenia' }),
      h('p', { class: 'muted', text: `Serwer AETHER nie odpowiada (${e.message}). Uruchom: aether_server` }),
      h('button', { class: 'btn primary wide', type: 'button', text: 'Spróbuj ponownie', onclick: () => start() }))));
    return;
  }
  const users = new UserManager(info);
  let user = await users.restore().catch(() => null);
  if (!user) user = await users.showLogin(root);
  api.onUnauthorized = () => { api.setToken(''); location.reload(); };
  settings.load(user.id);
  persistence.forUser(user.id);
  layout(info, user, users);
  settings.syncFromServer();
}

function layout(info, user, users) {
  clear(root);
  const list = h('nav', { class: 'conv-list', 'aria-label': 'Rozmowy' });
  const shell = h('div', { class: 'shell' });
  const isMobile = () => window.matchMedia('(max-width: 800px)').matches;
  const setCollapsed = c => {
    if (isMobile()) shell.classList.toggle('drawer-open', !c);
    else { shell.classList.toggle('collapsed', c); settings.set('sidebarCollapsed', c); }
  };
  const closeDrawer = () => { if (isMobile()) shell.classList.remove('drawer-open'); };

  let chat;
  const conversations = new ConversationManager(list, {
    onOpen: async id => { if (await chat.open(id)) closeDrawer(); },
    onDeleted: id => { if (chat.conversationId === id) chat.newChat(); },
  });
  chat = new ChatManager({ info, user, conversations });

  const search = h('input', { class: 'search', type: 'search', placeholder: 'Szukaj rozmów', 'aria-label': 'Szukaj rozmów' });
  search.addEventListener('input', () => conversations.search(search.value));
  const logout = async () => { await users.logout(); location.reload(); };
  const sidebar = h('aside', { class: 'sidebar' },
    h('div', { class: 'side-top' },
      h('div', { class: 'brand' }, h('div', { class: 'logo-mark', text: 'Æ' }), h('span', { text: 'AETHER' })),
      iconButton('sidebar', 'Zwiń panel', () => setCollapsed(true), 'side-toggle')),
    h('button', { class: 'new-chat', type: 'button', onclick: () => { if (chat.newChat()) closeDrawer(); } }, icon('edit', 17), h('span', { text: 'Nowa rozmowa' })),
    h('div', { class: 'search-wrap' }, icon('search', 16), search),
    list,
    h('div', { class: 'side-user' },
      h('button', { class: 'user-btn', type: 'button', title: 'Ustawienia', onclick: () => settings.open(info, user, logout) },
        h('div', { class: 'avatar user-avatar', text: user.username.slice(0, 1).toUpperCase() }),
        h('span', { class: 'user-text' }, h('strong', { text: user.username }), h('small', { text: `AETHER ${info.version}${info.model.available ? '' : ' · bez modelu'}` })),
        icon('settings', 17))));
  const scrim = h('div', { class: 'scrim', onclick: closeDrawer });
  const topbar = h('header', { class: 'topbar' },
    iconButton('menu', 'Pokaż rozmowy', () => setCollapsed(false), 'open-side'),
    h('span', { class: 'topbar-title', text: 'AETHER' }),
    iconButton('edit', 'Nowa rozmowa', () => chat.newChat(), 'topbar-new'));
  shell.append(sidebar, scrim, h('div', { class: 'main' }, topbar, chat.el));
  if (settings.get('sidebarCollapsed') && !isMobile()) shell.classList.add('collapsed');
  root.append(shell);

  document.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'o') { e.preventDefault(); chat.newChat(); }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); if (isMobile()) setCollapsed(false); search.focus(); }
  });
  window.addEventListener('beforeunload', () => persistence.saveDraft(chat.conversationId, chat.input.value));

  conversations.refresh().then(async () => {
    const last = persistence.lastConversation();
    if (last != null && conversations.items.some(c => c.id === last)) await chat.open(last);
    else chat.newChat();
  });
}

start().catch(e => toast(e.message, 'error'));
