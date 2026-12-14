// STTManager: speech → text into the message field. Providers:
//   server  — the AETHER server's engine (whisper.cpp, local); audio is recorded here, converted to
//             16 kHz mono WAV and sent to POST /api/stt. Used whenever the server has an engine.
//   browser — the Web Speech API, only when the user enabled it in Settings (Chrome sends audio to
//             Google for this). Off by default.
// With neither, the microphone button is disabled and says why — nothing pretends to listen.
import { api } from './api.js';
import { h, icon, clear, toast } from './dom.js';
import { settings } from './settings.js';

const LOCALES = { pl: 'pl-PL', en: 'en-US', de: 'de-DE', fr: 'fr-FR', es: 'es-ES', auto: '' };

function encodeWav(samples, rate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); w(8, 'WAVE'); w(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data');
  v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: 'audio/wav' });
}

async function toWav16k(blob) {
  const data = await blob.arrayBuffer();
  const ctx = new AudioContext();
  try {
    const decoded = await ctx.decodeAudioData(data);
    const frames = Math.ceil(decoded.duration * 16000);
    const off = new OfflineAudioContext(1, Math.max(frames, 1), 16000);
    const src = off.createBufferSource();
    src.buffer = decoded;
    src.connect(off.destination);
    src.start();
    const rendered = await off.startRendering();
    return encodeWav(rendered.getChannelData(0), 16000);
  } finally {
    ctx.close();
  }
}

export class STTManager {
  /** insert(text) puts recognised text into the message field; bar is the element for the recording UI. */
  constructor(info, { insert, bar }) {
    this.info = info;
    this.insert = insert;
    this.bar = bar;
    this.state = 'idle';
    this.lastWav = null;
    this.button = h('button', { class: 'icon-btn mic', type: 'button' }, icon('mic'));
    this.button.addEventListener('click', () => (this.state === 'recording' ? this.finish() : this.start()));
    settings.onChange(k => { if (!k || k === 'sttBrowser') this.updateButton(); });
    this.updateButton();
  }

  get provider() {
    if (this.info.stt.available) return 'server';
    const Rec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (Rec && settings.get('sttBrowser')) return 'browser';
    return null;
  }

  updateButton() {
    const p = this.provider;
    this.button.disabled = !p;
    const label = p === 'server' ? `Dyktuj (${this.info.stt.engine})`
      : p === 'browser' ? 'Dyktuj (rozpoznawanie w przeglądarce)'
      : 'Rozpoznawanie mowy niedostępne: serwer nie ma silnika (whisper.cpp), a rozpoznawanie w przeglądarce jest wyłączone w Ustawieniach';
    this.button.title = label;
    this.button.setAttribute('aria-label', label);
  }

  showBar(kind, text, actions = []) {
    clear(this.bar);
    this.bar.hidden = kind === 'hidden';
    if (kind === 'hidden') return;
    this.bar.className = `stt-bar ${kind}`;
    this.bar.append(kind === 'recording' ? h('span', { class: 'rec-dot', 'aria-hidden': 'true' }) : kind === 'processing' ? h('span', { class: 'spinner' }) : icon('warn', 16),
      h('span', { class: 'stt-text', text }), ...actions);
  }

  async start() {
    const p = this.provider;
    if (!p || this.state !== 'idle') return;
    if (p === 'browser') return this.startBrowser();
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    } catch (e) {
      this.showBar('error', e.name === 'NotAllowedError' ? 'Brak zgody na mikrofon — zezwól w ustawieniach przeglądarki.' : `Mikrofon niedostępny: ${e.message}`,
        [h('button', { class: 'btn small', type: 'button', text: 'Zamknij', onclick: () => this.showBar('hidden') })]);
      return;
    }
    const chunks = [];
    const rec = new MediaRecorder(stream);
    this.recorder = { rec, stream, chunks, cancelled: false, t0: Date.now() };
    rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    rec.onstop = () => this.recorded();
    rec.start(1000);
    this.state = 'recording';
    this.button.classList.add('active');
    const tick = () => {
      if (this.state !== 'recording') return;
      const s = Math.floor((Date.now() - this.recorder.t0) / 1000);
      this.showBar('recording', `Nagrywanie… ${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`, [
        h('button', { class: 'btn small', type: 'button', text: 'Anuluj', onclick: () => this.cancel() }),
        h('button', { class: 'btn small primary', type: 'button', text: 'Gotowe', onclick: () => this.finish() })]);
      if (s >= 300) this.finish(); // 5 minutes per recording
      else this.timer = setTimeout(tick, 1000);
    };
    tick();
  }

  finish() {
    if (this.state !== 'recording') return;
    if (this.browserRec) { this.browserRec.stop(); return; }
    this.recorder.rec.stop();
  }

  cancel() {
    if (this.state !== 'recording') return;
    if (this.browserRec) { this.browserRec.cancelled = true; this.browserRec.abort(); return; }
    this.recorder.cancelled = true;
    this.recorder.rec.stop();
  }

  async recorded() {
    clearTimeout(this.timer);
    const { stream, chunks, cancelled, rec } = this.recorder;
    stream.getTracks().forEach(t => t.stop());
    this.button.classList.remove('active');
    this.state = 'idle';
    if (cancelled || !chunks.length) { this.showBar('hidden'); return; }
    this.showBar('processing', 'Przygotowuję nagranie…');
    try {
      this.lastWav = await toWav16k(new Blob(chunks, { type: rec.mimeType }));
    } catch (e) {
      this.showBar('error', `Nie udało się odczytać nagrania: ${e.message}`, [h('button', { class: 'btn small', type: 'button', text: 'Zamknij', onclick: () => this.showBar('hidden') })]);
      return;
    }
    await this.transcribe();
  }

  async transcribe() {
    const lang = settings.get('sttLanguage') || 'pl';
    this.state = 'processing';
    this.showBar('processing', 'Rozpoznaję mowę…');
    try {
      const r = await api.upload(`/stt?lang=${encodeURIComponent(lang)}`, this.lastWav, 'audio/wav');
      this.state = 'idle';
      if (!r.text.trim()) {
        this.showBar('error', 'Nie rozpoznano mowy w nagraniu.', [h('button', { class: 'btn small', type: 'button', text: 'Zamknij', onclick: () => this.showBar('hidden') })]);
        return;
      }
      this.showBar('hidden');
      this.insert(r.text.trim());
    } catch (e) {
      this.state = 'idle';
      this.showBar('error', `Rozpoznawanie nie powiodło się: ${e.message}`, [
        h('button', { class: 'btn small', type: 'button', text: 'Odrzuć', onclick: () => { this.lastWav = null; this.showBar('hidden'); } }),
        h('button', { class: 'btn small primary', type: 'button', text: 'Ponów', onclick: () => this.transcribe() })]);
    }
  }

  startBrowser() {
    const Rec = window.SpeechRecognition || window.webkitSpeechRecognition;
    const r = new Rec();
    r.lang = LOCALES[settings.get('sttLanguage')] || 'pl-PL';
    r.continuous = true;
    r.interimResults = true;
    let finalText = '';
    let interim = '';
    this.browserRec = r;
    this.state = 'recording';
    this.button.classList.add('active');
    const bar = () => this.showBar('recording', interim || finalText || 'Słucham… (rozpoznawanie w przeglądarce)', [
      h('button', { class: 'btn small', type: 'button', text: 'Anuluj', onclick: () => this.cancel() }),
      h('button', { class: 'btn small primary', type: 'button', text: 'Gotowe', onclick: () => this.finish() })]);
    bar();
    r.onresult = e => {
      interim = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        if (e.results[i].isFinal) finalText += e.results[i][0].transcript;
        else interim += e.results[i][0].transcript;
      }
      bar();
    };
    r.onerror = e => {
      if (e.error === 'aborted') return;
      toast(`Rozpoznawanie w przeglądarce: ${e.error === 'not-allowed' ? 'brak zgody na mikrofon' : e.error}`, 'error');
    };
    r.onend = () => {
      this.state = 'idle';
      this.button.classList.remove('active');
      this.browserRec = null;
      this.showBar('hidden');
      if (!r.cancelled && finalText.trim()) this.insert(finalText.trim());
    };
    r.start();
  }
}
