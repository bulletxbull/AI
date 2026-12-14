// UserManager: login, registration, logout and the current user.
import { api, ApiError } from './api.js';
import { h, clear } from './dom.js';

export class UserManager {
  constructor(info) {
    this.info = info;
    this.user = null;
  }

  async restore() {
    if (!api.token) return null;
    try {
      this.user = await api.get('/user');
      return this.user;
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) api.setToken('');
      else throw e;
      return null;
    }
  }

  async logout() {
    try { await api.post('/auth/logout'); } catch { /* the token is dropped anyway */ }
    api.setToken('');
    this.user = null;
  }

  /** Renders the login screen into `root`; resolves once a user is logged in. */
  showLogin(root) {
    return new Promise(resolve => {
      clear(root);
      let mode = 'login';
      const err = h('p', { class: 'form-error', role: 'alert' });
      const username = h('input', { name: 'username', autocomplete: 'username', required: true, minlength: 3, maxlength: 32, placeholder: 'Login' });
      const password = h('input', { name: 'password', type: 'password', autocomplete: 'current-password', required: true, placeholder: 'Hasło' });
      const submit = h('button', { class: 'btn primary wide', type: 'submit', text: 'Zaloguj się' });
      const switcher = h('button', { class: 'link', type: 'button' });
      const title = h('h1', { text: 'Witaj w AETHER' });
      const setMode = m => {
        mode = m;
        title.textContent = m === 'login' ? 'Witaj w AETHER' : 'Nowe konto';
        submit.textContent = m === 'login' ? 'Zaloguj się' : 'Utwórz konto';
        password.autocomplete = m === 'login' ? 'current-password' : 'new-password';
        switcher.textContent = m === 'login' ? 'Nie masz konta? Zarejestruj się' : 'Masz konto? Zaloguj się';
        err.textContent = '';
      };
      switcher.addEventListener('click', () => setMode(mode === 'login' ? 'register' : 'login'));
      setMode('login');
      const form = h('form', { class: 'login-card', novalidate: true },
        h('div', { class: 'logo-mark big', text: 'Æ' }), title,
        h('p', { class: 'muted', text: 'Lokalny asystent z własnym modelem językowym.' }),
        username, password, err, submit,
        this.info.allow_register ? switcher : h('p', { class: 'muted small', text: 'Konto zakłada administrator (aether_server --allow-register).' }));
      form.addEventListener('submit', async e => {
        e.preventDefault();
        err.textContent = '';
        submit.disabled = true;
        try {
          if (mode === 'register') {
            await api.post('/auth/register', { username: username.value.trim(), password: password.value });
          }
          const r = await api.post('/auth/login', { username: username.value.trim(), password: password.value });
          api.setToken(r.token);
          this.user = await api.get('/user');
          resolve(this.user);
        } catch (ex) {
          err.textContent = ex.message;
        } finally {
          submit.disabled = false;
        }
      });
      root.append(h('div', { class: 'login-screen' }, form));
      username.focus();
    });
  }
}
