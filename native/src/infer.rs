//! AETHER inference engine: the same transformer as aether/lm/model.py, on CPU, without PyTorch.
//!
//! Weights file (.aew): b"AEW1" | u32 LE header length | JSON header | padding to 64 | f32 LE tensors.
//! The header holds the model config and, per tensor, its name, shape and byte offset.
//! Matrices can be quantized at load time to int8 with one scale per row (≈4× less memory traffic,
//! which is what limits single-token decoding speed).

use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize, Clone, Debug)]
pub struct Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_hidden: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
}

#[derive(Deserialize)]
struct TensorInfo {
    shape: Vec<usize>,
    offset: usize,
}

#[derive(Deserialize)]
struct Header {
    config: Config,
    tensors: HashMap<String, TensorInfo>,
}

pub enum Mat {
    F32 { w: Vec<f32>, rows: usize, cols: usize },
    Q8 { w: Vec<i8>, scale: Vec<f32>, rows: usize, cols: usize },
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // 8 independent accumulators so the compiler can vectorize (float addition is not associative)
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

#[inline]
fn dot_q8(a: &[i8], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] += x[i] as f32 * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += *x as f32 * y;
    }
    s
}

impl Mat {
    pub fn rows(&self) -> usize {
        match self {
            Mat::F32 { rows, .. } | Mat::Q8 { rows, .. } => *rows,
        }
    }

    fn quantize(w: &[f32], rows: usize, cols: usize) -> Mat {
        let mut q = vec![0i8; rows * cols];
        let mut scale = vec![0f32; rows];
        q.par_chunks_mut(cols).zip(scale.par_iter_mut()).enumerate().for_each(|(r, (qr, s))| {
            let row = &w[r * cols..(r + 1) * cols];
            let m = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            *s = if m > 0.0 { m / 127.0 } else { 1.0 };
            for (o, v) in qr.iter_mut().zip(row) {
                *o = (v / *s).round().clamp(-127.0, 127.0) as i8;
            }
        });
        Mat::Q8 { w: q, scale, rows, cols }
    }

    /// Y[t] = W · X[t] for every row t of X (shape [n, cols] → [n, rows]). Each block of weight rows is
    /// read once and applied to all n inputs while it is hot in cache, instead of once per token.
    pub fn matmul(&self, x: &[f32], n: usize, y: &mut [f32]) {
        const BLOCK: usize = 32;
        let rows = self.rows();
        let cols = match self {
            Mat::F32 { cols, .. } | Mat::Q8 { cols, .. } => *cols,
        };
        let blocks: Vec<Vec<f32>> = (0..rows.div_ceil(BLOCK))
            .into_par_iter()
            .map(|b| {
                let (r0, r1) = (b * BLOCK, ((b + 1) * BLOCK).min(rows));
                let mut out = vec![0f32; n * (r1 - r0)];
                for t in 0..n {
                    let xt = &x[t * cols..(t + 1) * cols];
                    for r in r0..r1 {
                        out[t * (r1 - r0) + (r - r0)] = match self {
                            Mat::F32 { w, .. } => dot_f32(&w[r * cols..(r + 1) * cols], xt),
                            Mat::Q8 { w, scale, .. } => dot_q8(&w[r * cols..(r + 1) * cols], xt) * scale[r],
                        };
                    }
                }
                out
            })
            .collect();
        for (b, out) in blocks.iter().enumerate() {
            let (r0, r1) = (b * BLOCK, ((b + 1) * BLOCK).min(rows));
            let width = r1 - r0;
            for t in 0..n {
                y[t * rows + r0..t * rows + r1].copy_from_slice(&out[t * width..(t + 1) * width]);
            }
        }
    }

    /// out = W · x. Rows are split across threads in blocks.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        const BLOCK: usize = 64;
        match self {
            Mat::F32 { w, cols, .. } => out.par_chunks_mut(BLOCK).enumerate().for_each(|(b, o)| {
                for (i, v) in o.iter_mut().enumerate() {
                    let r = b * BLOCK + i;
                    *v = dot_f32(&w[r * cols..(r + 1) * cols], x);
                }
            }),
            Mat::Q8 { w, scale, cols, .. } => out.par_chunks_mut(BLOCK).enumerate().for_each(|(b, o)| {
                for (i, v) in o.iter_mut().enumerate() {
                    let r = b * BLOCK + i;
                    *v = dot_q8(&w[r * cols..(r + 1) * cols], x) * scale[r];
                }
            }),
        }
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    mlp_norm: Vec<f32>,
    w_gate: Mat,
    w_up: Mat,
    w_down: Mat,
}

pub struct Model {
    pub cfg: Config,
    tok_emb: Vec<f32>,
    lm_head: Mat,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Model {
    pub fn load(bytes: &[u8], quantize: bool) -> Result<Model, String> {
        if bytes.len() < 8 || &bytes[..4] != b"AEW1" {
            return Err("not an AETHER weights file (AEW1)".into());
        }
        let hlen = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let header: Header = serde_json::from_slice(&bytes[8..8 + hlen]).map_err(|e| e.to_string())?;
        let data_start = (8 + hlen).div_ceil(64) * 64;
        let cfg = header.config.clone();
        let get = |name: &str, expect: &[usize]| -> Result<Vec<f32>, String> {
            let t = header.tensors.get(name).ok_or(format!("missing tensor {name}"))?;
            if t.shape != expect {
                return Err(format!("{name}: shape {:?}, expected {:?}", t.shape, expect));
            }
            let n: usize = t.shape.iter().product();
            let start = data_start + t.offset;
            let raw = bytes.get(start..start + 4 * n).ok_or(format!("{name}: truncated file"))?;
            Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let mat = |name: &str, rows: usize, cols: usize| -> Result<Mat, String> {
            let w = get(name, &[rows, cols])?;
            Ok(if quantize { Mat::quantize(&w, rows, cols) } else { Mat::F32 { w, rows, cols } })
        };
        let (d, hd) = (cfg.d_model, cfg.d_model / cfg.n_heads);
        let kv = cfg.n_kv_heads * hd;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blocks.{i}.{s}");
            layers.push(Layer {
                attn_norm: get(&p("attn_norm.weight"), &[d])?,
                wq: mat(&p("attn.wq.weight"), d, d)?,
                wk: mat(&p("attn.wk.weight"), kv, d)?,
                wv: mat(&p("attn.wv.weight"), kv, d)?,
                wo: mat(&p("attn.wo.weight"), d, d)?,
                mlp_norm: get(&p("mlp_norm.weight"), &[d])?,
                w_gate: mat(&p("mlp.w_gate.weight"), cfg.ffn_hidden, d)?,
                w_up: mat(&p("mlp.w_up.weight"), cfg.ffn_hidden, d)?,
                w_down: mat(&p("mlp.w_down.weight"), d, cfg.ffn_hidden)?,
            });
        }
        let tok_emb = get("tok_emb.weight", &[cfg.vocab_size, d])?;
        let lm_head = if quantize {
            Mat::quantize(&tok_emb, cfg.vocab_size, d)
        } else {
            Mat::F32 { w: tok_emb.clone(), rows: cfg.vocab_size, cols: d }
        };
        // RoPE tables, computed exactly as in model.py (f32)
        let half = hd / 2;
        let mut cos = vec![0f32; cfg.max_seq_len * half];
        let mut sin = vec![0f32; cfg.max_seq_len * half];
        for pos in 0..cfg.max_seq_len {
            for i in 0..half {
                let freq = 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32);
                let a = pos as f32 * freq;
                cos[pos * half + i] = a.cos();
                sin[pos * half + i] = a.sin();
            }
        }
        Ok(Model { norm: get("norm.weight", &[d])?, cfg, tok_emb, lm_head, layers, cos, sin })
    }
}

pub const RECENT: usize = 64;

pub fn remember(st: &mut State, token: u32) {
    if st.recent.len() == RECENT {
        st.recent.pop_front();
    }
    st.recent.push_back(token);
}

#[derive(Clone)]
pub struct State {
    pub pos: usize,
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att_out: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    pub logits: Vec<f32>,
    /// Most recent tokens (prompt and generated), used by the repetition penalty.
    pub recent: std::collections::VecDeque<u32>,
    k_cache: Vec<f32>, // [layer][pos][kv_dim]
    v_cache: Vec<f32>,
}

impl State {
    pub fn new(cfg: &Config) -> State {
        let hd = cfg.d_model / cfg.n_heads;
        let kv = cfg.n_kv_heads * hd;
        let cache = cfg.n_layers * cfg.max_seq_len * kv;
        State {
            pos: 0,
            x: vec![0.0; cfg.d_model],
            xb: vec![0.0; cfg.d_model],
            q: vec![0.0; cfg.d_model],
            k: vec![0.0; kv],
            v: vec![0.0; kv],
            att_out: vec![0.0; cfg.d_model],
            proj: vec![0.0; cfg.d_model],
            gate: vec![0.0; cfg.ffn_hidden],
            up: vec![0.0; cfg.ffn_hidden],
            logits: vec![0.0; cfg.vocab_size],
            recent: std::collections::VecDeque::with_capacity(RECENT),
            k_cache: vec![0.0; cache],
            v_cache: vec![0.0; cache],
        }
    }
}

fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * g;
    }
}

fn rope(x: &mut [f32], n_heads: usize, hd: usize, cos: &[f32], sin: &[f32]) {
    for h in 0..n_heads {
        let v = &mut x[h * hd..(h + 1) * hd];
        for i in 0..hd / 2 {
            let (a, b) = (v[2 * i], v[2 * i + 1]);
            v[2 * i] = a * cos[i] - b * sin[i];
            v[2 * i + 1] = a * sin[i] + b * cos[i];
        }
    }
}

impl Model {
    /// Process one token at position st.pos; fills st.logits and advances st.pos.
    pub fn step(&self, st: &mut State, token: u32) -> Result<(), String> {
        let c = &self.cfg;
        if st.pos >= c.max_seq_len {
            return Err("context window full".into());
        }
        if token as usize >= c.vocab_size {
            return Err(format!("token {token} out of range"));
        }
        let (d, hd) = (c.d_model, c.d_model / c.n_heads);
        let kv_dim = c.n_kv_heads * hd;
        let rep = c.n_heads / c.n_kv_heads;
        let pos = st.pos;
        let half = hd / 2;
        let (cos, sin) = (&self.cos[pos * half..(pos + 1) * half], &self.sin[pos * half..(pos + 1) * half]);
        st.x.copy_from_slice(&self.tok_emb[token as usize * d..(token as usize + 1) * d]);
        remember(st, token);
        let inv_sqrt = 1.0 / (hd as f32).sqrt();

        for (l, layer) in self.layers.iter().enumerate() {
            rmsnorm(&mut st.xb, &st.x, &layer.attn_norm, c.norm_eps);
            layer.wq.matvec(&st.xb, &mut st.q);
            layer.wk.matvec(&st.xb, &mut st.k);
            layer.wv.matvec(&st.xb, &mut st.v);
            rope(&mut st.q, c.n_heads, hd, cos, sin);
            rope(&mut st.k, c.n_kv_heads, hd, cos, sin);
            let base = l * c.max_seq_len * kv_dim;
            st.k_cache[base + pos * kv_dim..base + (pos + 1) * kv_dim].copy_from_slice(&st.k);
            st.v_cache[base + pos * kv_dim..base + (pos + 1) * kv_dim].copy_from_slice(&st.v);

            let (kc, vc, q) = (&st.k_cache, &st.v_cache, &st.q);
            st.att_out.par_chunks_mut(hd).enumerate().for_each(|(h, out)| {
                let qh = &q[h * hd..(h + 1) * hd];
                let kvh = h / rep;
                let mut scores: Vec<f32> = (0..=pos)
                    .map(|t| {
                        let o = base + t * kv_dim + kvh * hd;
                        dot_f32(qh, &kc[o..o + hd]) * inv_sqrt
                    })
                    .collect();
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for s in scores.iter_mut() {
                    *s = (*s - m).exp();
                    sum += *s;
                }
                out.fill(0.0);
                for (t, s) in scores.iter().enumerate() {
                    let o = base + t * kv_dim + kvh * hd;
                    let w = s / sum;
                    for (a, b) in out.iter_mut().zip(&vc[o..o + hd]) {
                        *a += w * b;
                    }
                }
            });
            layer.wo.matvec(&st.att_out, &mut st.proj);
            for (x, p) in st.x.iter_mut().zip(&st.proj) {
                *x += p;
            }

            rmsnorm(&mut st.xb, &st.x, &layer.mlp_norm, c.norm_eps);
            layer.w_gate.matvec(&st.xb, &mut st.gate);
            layer.w_up.matvec(&st.xb, &mut st.up);
            for (g, u) in st.gate.iter_mut().zip(&st.up) {
                *g = *g / (1.0 + (-*g).exp()) * u; // silu(g) * u
            }
            layer.w_down.matvec(&st.gate, &mut st.proj);
            for (x, p) in st.x.iter_mut().zip(&st.proj) {
                *x += p;
            }
        }
        rmsnorm(&mut st.xb, &st.x, &self.norm, c.norm_eps);
        self.lm_head.matvec(&st.xb, &mut st.logits);
        st.pos += 1;
        Ok(())
    }
}

impl Model {
    /// Process several tokens at once (prompt processing). Equivalent to calling step() for each token,
    /// but every weight matrix is read once per block instead of once per token.
    pub fn prefill(&self, st: &mut State, tokens: &[u32]) -> Result<(), String> {
        let c = &self.cfg;
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            return self.step(st, tokens[0]);
        }
        if st.pos + n > c.max_seq_len {
            return Err("context window full".into());
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= c.vocab_size) {
            return Err(format!("token {t} out of range"));
        }
        let (d, hd) = (c.d_model, c.d_model / c.n_heads);
        let kv_dim = c.n_kv_heads * hd;
        let (rep, half, start) = (c.n_heads / c.n_kv_heads, hd / 2, st.pos);
        let inv_sqrt = 1.0 / (hd as f32).sqrt();
        let mut x = vec![0f32; n * d];
        for &t in tokens {
            remember(st, t);
        }
        for (i, &t) in tokens.iter().enumerate() {
            x[i * d..(i + 1) * d].copy_from_slice(&self.tok_emb[t as usize * d..(t as usize + 1) * d]);
        }
        let mut xb = vec![0f32; n * d];
        let (mut q, mut k, mut v) = (vec![0f32; n * d], vec![0f32; n * kv_dim], vec![0f32; n * kv_dim]);
        let mut att = vec![0f32; n * d];
        let mut proj = vec![0f32; n * d];
        let (mut gate, mut up) = (vec![0f32; n * c.ffn_hidden], vec![0f32; n * c.ffn_hidden]);

        for (l, layer) in self.layers.iter().enumerate() {
            for i in 0..n {
                rmsnorm(&mut xb[i * d..(i + 1) * d], &x[i * d..(i + 1) * d], &layer.attn_norm, c.norm_eps);
            }
            layer.wq.matmul(&xb, n, &mut q);
            layer.wk.matmul(&xb, n, &mut k);
            layer.wv.matmul(&xb, n, &mut v);
            let base = l * c.max_seq_len * kv_dim;
            for i in 0..n {
                let pos = start + i;
                let (cs, sn) = (&self.cos[pos * half..(pos + 1) * half], &self.sin[pos * half..(pos + 1) * half]);
                rope(&mut q[i * d..(i + 1) * d], c.n_heads, hd, cs, sn);
                rope(&mut k[i * kv_dim..(i + 1) * kv_dim], c.n_kv_heads, hd, cs, sn);
                st.k_cache[base + pos * kv_dim..base + (pos + 1) * kv_dim].copy_from_slice(&k[i * kv_dim..(i + 1) * kv_dim]);
                st.v_cache[base + pos * kv_dim..base + (pos + 1) * kv_dim].copy_from_slice(&v[i * kv_dim..(i + 1) * kv_dim]);
            }
            let (kc, vc, qr) = (&st.k_cache, &st.v_cache, &q);
            att.par_chunks_mut(hd).enumerate().for_each(|(idx, out)| {
                let (i, h) = (idx / c.n_heads, idx % c.n_heads);
                let pos = start + i;
                let qh = &qr[i * d + h * hd..i * d + (h + 1) * hd];
                let kvh = h / rep;
                let mut scores: Vec<f32> = (0..=pos)
                    .map(|t| {
                        let o = base + t * kv_dim + kvh * hd;
                        dot_f32(qh, &kc[o..o + hd]) * inv_sqrt
                    })
                    .collect();
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for sc in scores.iter_mut() {
                    *sc = (*sc - m).exp();
                    sum += *sc;
                }
                out.fill(0.0);
                for (t, sc) in scores.iter().enumerate() {
                    let o = base + t * kv_dim + kvh * hd;
                    let w = sc / sum;
                    for (a, b) in out.iter_mut().zip(&vc[o..o + hd]) {
                        *a += w * b;
                    }
                }
            });
            layer.wo.matmul(&att, n, &mut proj);
            for (a, p) in x.iter_mut().zip(&proj) {
                *a += p;
            }
            for i in 0..n {
                rmsnorm(&mut xb[i * d..(i + 1) * d], &x[i * d..(i + 1) * d], &layer.mlp_norm, c.norm_eps);
            }
            layer.w_gate.matmul(&xb, n, &mut gate);
            layer.w_up.matmul(&xb, n, &mut up);
            for (g, u) in gate.iter_mut().zip(&up) {
                *g = *g / (1.0 + (-*g).exp()) * u;
            }
            layer.w_down.matmul(&gate, n, &mut proj);
            for (a, p) in x.iter_mut().zip(&proj) {
                *a += p;
            }
        }
        // logits only for the last position; keep the single-token buffers consistent
        st.x.copy_from_slice(&x[(n - 1) * d..n * d]);
        rmsnorm(&mut st.xb, &st.x, &self.norm, c.norm_eps);
        self.lm_head.matvec(&st.xb, &mut st.logits);
        st.pos += n;
        Ok(())
    }
}

/// log P(token) under softmax(logits) (temperature 1), computed stably.
pub fn logprob(logits: &[f32], token: u32) -> f32 {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = m + logits.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
    logits[token as usize] - lse
}

/// Small, fast PRNG (SplitMix64); sampling does not need cryptographic randomness.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Repetition penalty (as in CTRL / llama.cpp): logits of recently seen tokens are divided by `penalty`
/// when positive and multiplied when negative, which breaks "TYYYYY…" style loops of small models.
pub fn penalize(logits: &[f32], recent: &std::collections::VecDeque<u32>, penalty: f32) -> Vec<f32> {
    let mut l = logits.to_vec();
    if penalty != 1.0 {
        let mut seen = rustc_hash::FxHashSet::default();
        for &t in recent {
            if seen.insert(t) {
                let v = &mut l[t as usize];
                *v = if *v > 0.0 { *v / penalty } else { *v * penalty };
            }
        }
    }
    l
}

/// Sample a token: temperature 0 = argmax; otherwise softmax(logits/T) restricted to top-k and top-p.
pub fn sample(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, rng: &mut Rng) -> u32 {
    if temperature <= 0.0 {
        return logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
            as u32;
    }
    let mut idx: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &v)| (v / temperature, i as u32)).collect();
    let k = if top_k == 0 { idx.len() } else { top_k.min(idx.len()) };
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
        idx.truncate(k);
    }
    idx.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let m = idx[0].0;
    let mut probs: Vec<f32> = idx.iter().map(|(v, _)| (v - m).exp()).collect();
    let total: f32 = probs.iter().sum();
    let mut cum = 0.0;
    let mut cut = probs.len();
    for (i, p) in probs.iter_mut().enumerate() {
        *p /= total;
        cum += *p;
        if cum >= top_p && i + 1 < cut {
            cut = i + 1;
        }
    }
    let kept: f32 = probs[..cut].iter().sum();
    let mut r = rng.next_f32() * kept;
    for i in 0..cut {
        r -= probs[i];
        if r <= 0.0 {
            return idx[i].1;
        }
    }
    idx[cut - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_matvec_close_to_f32() {
        let (rows, cols) = (70, 100);
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
        let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
        Mat::F32 { w: w.clone(), rows, cols }.matvec(&x, &mut a);
        Mat::quantize(&w, rows, cols).matvec(&x, &mut b);
        for (p, q) in a.iter().zip(&b) {
            assert!((p - q).abs() < 0.05 * (1.0 + p.abs()), "{p} vs {q}");
        }
    }

    /// Build a small random model as an in-memory .aew file.
    fn tiny_model(quantize: bool) -> Model {
        let (v, d, l, h, kvh, f, ms) = (50usize, 16usize, 2usize, 4usize, 2usize, 32usize, 64usize);
        let hd = d / h;
        let mut shapes: Vec<(String, Vec<usize>)> = vec![("tok_emb.weight".into(), vec![v, d]), ("norm.weight".into(), vec![d])];
        for i in 0..l {
            for (n, s) in [("attn_norm.weight", vec![d]), ("attn.wq.weight", vec![d, d]), ("attn.wk.weight", vec![kvh * hd, d]),
                           ("attn.wv.weight", vec![kvh * hd, d]), ("attn.wo.weight", vec![d, d]), ("mlp_norm.weight", vec![d]),
                           ("mlp.w_gate.weight", vec![f, d]), ("mlp.w_up.weight", vec![f, d]), ("mlp.w_down.weight", vec![d, f])] {
                shapes.push((format!("blocks.{i}.{n}"), s));
            }
        }
        let mut tensors = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        let mut seed = 12345u64;
        for (name, shape) in &shapes {
            tensors.insert(name.clone(), serde_json::json!({"shape": shape, "offset": data.len()}));
            for _ in 0..shape.iter().product::<usize>() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let val = ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4 + if name.contains("norm") { 1.0 } else { 0.0 };
                data.extend_from_slice(&val.to_le_bytes());
            }
        }
        let header = serde_json::json!({"config": {"vocab_size": v, "d_model": d, "n_layers": l, "n_heads": h,
            "n_kv_heads": kvh, "ffn_hidden": f, "max_seq_len": ms, "rope_theta": 10000.0, "norm_eps": 1e-5},
            "tensors": tensors}).to_string();
        let mut bytes = b"AEW1".to_vec();
        bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        while bytes.len() % 64 != 0 {
            bytes.push(0);
        }
        bytes.extend_from_slice(&data);
        Model::load(&bytes, quantize).unwrap()
    }

    #[test]
    fn prefill_matches_step_by_step() {
        for q in [false, true] {
            let m = tiny_model(q);
            let toks = [3u32, 17, 42, 8, 0, 49, 21];
            let mut a = State::new(&m.cfg);
            for &t in &toks {
                m.step(&mut a, t).unwrap();
            }
            let mut b = State::new(&m.cfg);
            m.prefill(&mut b, &toks[..4]).unwrap(); // prefill, then continue: must agree with the KV cache too
            m.prefill(&mut b, &toks[4..]).unwrap();
            assert_eq!(a.pos, b.pos);
            for (x, y) in a.logits.iter().zip(&b.logits) {
                assert!((x - y).abs() < 1e-4, "{x} vs {y}");
            }
            m.step(&mut a, 5).unwrap();
            m.step(&mut b, 5).unwrap();
            for (x, y) in a.logits.iter().zip(&b.logits) {
                assert!((x - y).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn repetition_penalty_lowers_recent_tokens() {
        let logits = vec![2.0, 2.0, -1.0];
        let recent: std::collections::VecDeque<u32> = [0u32, 2, 0].into_iter().collect();
        let l = penalize(&logits, &recent, 2.0);
        assert_eq!(l, vec![1.0, 2.0, -2.0]); // token 0 penalized once despite appearing twice
    }

    #[test]
    fn logprob_is_normalized() {
        let logits = vec![1.0, 2.0, 3.0];
        let total: f32 = (0..3).map(|t| logprob(&logits, t).exp()).sum();
        assert!((total - 1.0).abs() < 1e-5);
    }

    #[test]
    fn sampling() {
        let logits = vec![0.0, 5.0, 1.0, -2.0];
        let mut rng = Rng::new(1);
        assert_eq!(sample(&logits, 0.0, 0, 1.0, &mut rng), 1);
        assert_eq!(sample(&logits, 1.0, 1, 1.0, &mut rng), 1); // top-k = 1 is greedy
        let mut counts = [0; 4];
        for _ in 0..2000 {
            counts[sample(&logits, 1.0, 0, 1.0, &mut rng) as usize] += 1;
        }
        assert!(counts[1] > 1800 && counts[2] > 0 && counts[3] < 20, "{counts:?}");
    }
}
