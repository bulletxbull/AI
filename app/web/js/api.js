// Backend client: JSON requests with the session token, and Server-Sent Events over fetch
// (EventSource cannot POST or send the Authorization header).

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

export class Api {
  constructor() {
    this.token = localStorage.getItem('aether.token') || '';
    this.onUnauthorized = () => {};
  }

  setToken(t) {
    this.token = t || '';
    if (t) localStorage.setItem('aether.token', t);
    else localStorage.removeItem('aether.token');
  }

  headers(extra = {}) {
    const h = { ...extra };
    if (this.token) h.Authorization = `Bearer ${this.token}`;
    return h;
  }

  async request(method, path, body) {
    let res;
    try {
      res = await fetch(`/api${path}`, {
        method,
        headers: this.headers(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
    } catch {
      throw new ApiError(0, 'brak połączenia z serwerem AETHER');
    }
    let data = null;
    try { data = await res.json(); } catch { data = null; }
    if (!res.ok) {
      if (res.status === 401 && this.token) this.onUnauthorized();
      throw new ApiError(res.status, (data && data.error) || `błąd ${res.status}`);
    }
    return data;
  }

  get(p) { return this.request('GET', p); }
  post(p, b = {}) { return this.request('POST', p, b); }
  put(p, b = {}) { return this.request('PUT', p, b); }
  patch(p, b = {}) { return this.request('PATCH', p, b); }
  del(p, b) { return this.request('DELETE', p, b); }

  async upload(path, blob, contentType) {
    let res;
    try {
      res = await fetch(`/api${path}`, { method: 'POST', headers: this.headers({ 'Content-Type': contentType }), body: blob });
    } catch {
      throw new ApiError(0, 'brak połączenia z serwerem AETHER');
    }
    const data = await res.json().catch(() => null);
    if (!res.ok) throw new ApiError(res.status, (data && data.error) || `błąd ${res.status}`);
    return data;
  }

  /**
   * POST that answers with text/event-stream. `onEvent(name, data)` is called for every event.
   * Resolves when the stream ends; rejects on HTTP errors (with the server's message).
   */
  async stream(path, body, onEvent, signal) {
    let res;
    try {
      res = await fetch(`/api${path}`, {
        method: 'POST',
        headers: this.headers({ 'Content-Type': 'application/json', Accept: 'text/event-stream' }),
        body: JSON.stringify(body),
        signal,
      });
    } catch (e) {
      if (e.name === 'AbortError') return;
      throw new ApiError(0, 'brak połączenia z serwerem AETHER');
    }
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      if (res.status === 401 && this.token) this.onUnauthorized();
      throw new ApiError(res.status, (data && data.error) || `błąd ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) >= 0) {
          const chunk = buf.slice(0, i);
          buf = buf.slice(i + 2);
          let name = 'message';
          const data = [];
          for (const line of chunk.split('\n')) {
            if (line.startsWith(':')) continue; // keep-alive comment
            if (line.startsWith('event:')) name = line.slice(6).trim();
            else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
          }
          if (!data.length) continue;
          let parsed;
          try { parsed = JSON.parse(data.join('\n')); } catch { continue; }
          onEvent(name, parsed);
        }
      }
    } catch (e) {
      if (e.name !== 'AbortError') throw new ApiError(0, 'połączenie przerwane');
    }
  }
}

export const api = new Api();
