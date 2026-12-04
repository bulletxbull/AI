// PersistenceManager: what lives only in this browser — unsent drafts per conversation and the
// last opened conversation. Conversations and messages themselves are stored by the server.

export class PersistenceManager {
  constructor() { this.prefix = 'aether'; }

  forUser(userId) { this.prefix = `aether.u${userId}`; }

  draft(conversationId) {
    return localStorage.getItem(`${this.prefix}.draft.${conversationId ?? 'new'}`) || '';
  }

  saveDraft(conversationId, text) {
    const k = `${this.prefix}.draft.${conversationId ?? 'new'}`;
    if (text.trim()) localStorage.setItem(k, text);
    else localStorage.removeItem(k);
  }

  lastConversation() {
    const v = parseInt(localStorage.getItem(`${this.prefix}.last`) || '', 10);
    return Number.isFinite(v) ? v : null;
  }

  setLastConversation(id) {
    if (id == null) localStorage.removeItem(`${this.prefix}.last`);
    else localStorage.setItem(`${this.prefix}.last`, String(id));
  }
}

export const persistence = new PersistenceManager();
