// StreamingManager: one generation at a time per chat view. Events from the server are delivered
// as they come; rendering is batched to animation frames by the caller (see chat.js), so a burst
// of tokens costs one render, not one per token.
import { api } from './api.js';

export class StreamingManager {
  constructor() {
    this.active = null; // {generationId, controller, stopping}
  }

  get running() { return !!this.active; }

  /**
   * handlers: {start(id), thinking(text), draftStart(i), draft(i, text), draftDone(i), final(message), error(text)}
   */
  async run(path, body, handlers) {
    if (this.active) throw new Error('odpowiedź jest już generowana');
    const controller = new AbortController();
    const g = { generationId: null, controller, stopping: false, finished: false };
    this.active = g;
    try {
      await api.stream(path, body, (name, data) => {
        switch (name) {
          case 'start': g.generationId = data.generation_id; handlers.start?.(data.generation_id); break;
          case 'thinking': handlers.thinking?.(data.text); break;
          case 'draft_start': handlers.draftStart?.(data.index); break;
          case 'draft': handlers.draft?.(data.index, data.text); break;
          case 'draft_done': handlers.draftDone?.(data.index); break;
          case 'final': g.finished = true; handlers.final?.(data); break;
          case 'error': g.finished = true; handlers.error?.(data.error || 'błąd generowania'); break;
          default: break;
        }
      }, controller.signal);
      if (!g.finished) handlers.error?.(g.stopping ? 'zatrzymano' : 'połączenie zakończyło się bez odpowiedzi');
    } finally {
      clearTimeout(g.abortTimer);
      this.active = null;
    }
  }

  /** Stop: the server stops the model at the next token and still sends the (partial) answer. */
  async stop() {
    const g = this.active;
    if (!g || g.stopping) return;
    g.stopping = true;
    if (g.generationId != null) {
      try { await api.post(`/generations/${g.generationId}/stop`); } catch { /* fall back to closing the stream */ }
    }
    // if the final answer does not arrive soon, close the connection (the server cancels then too)
    g.abortTimer = setTimeout(() => g.controller.abort(), 4000);
  }
}
