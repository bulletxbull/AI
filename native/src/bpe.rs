//! Byte-level BPE: training and encoding.
//! Token ids: 0..=255 are raw bytes; merge i creates id 256 + i.

use crate::pretok::pretokenize;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub type Pair = (u32, u32);

/// Count pre-tokenized chunks across texts (parallel).
pub fn count_chunks(texts: &[String]) -> FxHashMap<String, u64> {
    texts
        .par_iter()
        .fold(FxHashMap::default, |mut acc: FxHashMap<String, u64>, t| {
            for c in pretokenize(t) {
                *acc.entry(c.to_owned()).or_insert(0) += 1;
            }
            acc
        })
        .reduce(FxHashMap::default, |a, b| if a.len() >= b.len() { merge_into(a, b) } else { merge_into(b, a) })
}

fn merge_into(mut big: FxHashMap<String, u64>, small: FxHashMap<String, u64>) -> FxHashMap<String, u64> {
    for (k, v) in small {
        *big.entry(k).or_insert(0) += v;
    }
    big
}

/// Learn up to `n_merges` merges. Ties are broken by the smallest pair, so results are deterministic.
pub fn train(counts: &FxHashMap<String, u64>, n_merges: usize, min_word_freq: u64, progress: bool) -> Vec<Pair> {
    let mut words: Vec<Vec<u32>> = Vec::new();
    let mut freqs: Vec<i64> = Vec::new();
    for (w, &c) in counts {
        if c >= min_word_freq && w.len() > 1 {
            words.push(w.bytes().map(u32::from).collect());
            freqs.push(c as i64);
        }
    }
    let mut pair_counts: FxHashMap<Pair, i64> = FxHashMap::default();
    let mut where_: FxHashMap<Pair, FxHashSet<u32>> = FxHashMap::default();
    for (i, w) in words.iter().enumerate() {
        for p in w.windows(2) {
            let p = (p[0], p[1]);
            *pair_counts.entry(p).or_insert(0) += freqs[i];
            where_.entry(p).or_default().insert(i as u32);
        }
    }
    let mut heap: BinaryHeap<(i64, Reverse<Pair>)> = pair_counts.iter().map(|(&p, &c)| (c, Reverse(p))).collect();

    let mut merges = Vec::with_capacity(n_merges);
    let mut changed: FxHashSet<Pair> = FxHashSet::default();
    while merges.len() < n_merges {
        let Some((c, Reverse(p))) = heap.pop() else { break };
        if pair_counts.get(&p).copied().unwrap_or(0) != c {
            continue; // stale entry
        }
        if c < 2 {
            break;
        }
        let new_id = 256 + merges.len() as u32;
        merges.push(p);
        changed.clear();
        for i in where_.remove(&p).unwrap_or_default() {
            let i = i as usize;
            let f = freqs[i];
            let w = &words[i];
            for q in w.windows(2) {
                let q = (q[0], q[1]);
                *pair_counts.get_mut(&q).unwrap() -= f;
                changed.insert(q);
            }
            let mut nw = Vec::with_capacity(w.len());
            let mut j = 0;
            while j < w.len() {
                if j + 1 < w.len() && w[j] == p.0 && w[j + 1] == p.1 {
                    nw.push(new_id);
                    j += 2;
                } else {
                    nw.push(w[j]);
                    j += 1;
                }
            }
            for q in nw.windows(2) {
                let q = (q[0], q[1]);
                *pair_counts.entry(q).or_insert(0) += f;
                where_.entry(q).or_default().insert(i as u32);
                changed.insert(q);
            }
            words[i] = nw;
        }
        pair_counts.remove(&p);
        for q in changed.iter() {
            match pair_counts.get(q).copied() {
                Some(c) if c > 0 => heap.push((c, Reverse(*q))),
                _ => {
                    pair_counts.remove(q);
                    where_.remove(q);
                }
            }
        }
        if progress && merges.len() % 1000 == 0 {
            eprintln!("  merges: {}/{}", merges.len(), n_merges);
        }
    }
    merges
}

pub struct Bpe {
    ranks: FxHashMap<Pair, u32>,
    pub vocab: Vec<Vec<u8>>,
}

impl Bpe {
    pub fn new(merges: &[Pair]) -> Result<Self, String> {
        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let mut ranks = FxHashMap::default();
        for (i, &(a, b)) in merges.iter().enumerate() {
            let limit = 256 + i as u32;
            if a >= limit || b >= limit {
                return Err(format!("merge {i} refers to a token that does not exist yet"));
            }
            let mut t = vocab[a as usize].clone();
            t.extend_from_slice(&vocab[b as usize]);
            vocab.push(t);
            ranks.insert((a, b), i as u32);
        }
        Ok(Bpe { ranks, vocab })
    }

    fn encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        let mut ids: Vec<u32> = chunk.bytes().map(u32::from).collect();
        while ids.len() >= 2 {
            let mut best: Option<(u32, Pair)> = None;
            for w in ids.windows(2) {
                if let Some(&r) = self.ranks.get(&(w[0], w[1])) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, (w[0], w[1])));
                    }
                }
            }
            let Some((rank, pair)) = best else { break };
            let new_id = 256 + rank;
            let mut j = 0;
            let mut k = 0;
            while j < ids.len() {
                if j + 1 < ids.len() && ids[j] == pair.0 && ids[j + 1] == pair.1 {
                    ids[k] = new_id;
                    j += 2;
                } else {
                    ids[k] = ids[j];
                    j += 1;
                }
                k += 1;
            }
            ids.truncate(k);
        }
        out.extend_from_slice(&ids);
    }

    /// Encode with a caller-owned chunk cache (one per thread in batch jobs).
    pub fn encode_cached(&self, text: &str, cache: &mut FxHashMap<String, Vec<u32>>, out: &mut Vec<u32>) {
        for chunk in pretokenize(text) {
            if let Some(ids) = cache.get(chunk) {
                out.extend_from_slice(ids);
            } else {
                let start = out.len();
                self.encode_chunk(chunk, out);
                if cache.len() > 200_000 {
                    cache.clear();
                }
                cache.insert(chunk.to_owned(), out[start..].to_vec());
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3);
        for chunk in pretokenize(text) {
            self.encode_chunk(chunk, &mut out);
        }
        out
    }

    pub fn encode_batch(&self, texts: &[String]) -> Vec<Vec<u32>> {
        texts
            .par_iter()
            .map_init(FxHashMap::default, |cache, t| {
                let mut out = Vec::with_capacity(t.len() / 3);
                self.encode_cached(t, cache, &mut out);
                out
            })
            .collect()
    }

    /// Ids outside the byte/merge vocabulary (special tokens) are skipped.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &i in ids {
            if let Some(t) = self.vocab.get(i as usize) {
                out.extend_from_slice(t);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus() -> Vec<String> {
        let base = "Ala ma kota, a kot ma Alę. Kot jest czarny i ma długi ogon. ";
        (0..50).map(|i| format!("{base}Liczba {i}. Zażółć gęślą jaźń.")).collect()
    }

    #[test]
    fn train_encode_roundtrip_and_compression() {
        let texts = corpus();
        let merges = train(&count_chunks(&texts), 200, 2, false);
        assert!(!merges.is_empty());
        let bpe = Bpe::new(&merges).unwrap();
        for t in &texts {
            let ids = bpe.encode(t);
            assert_eq!(String::from_utf8(bpe.decode_bytes(&ids)).unwrap(), *t);
            assert!(ids.len() < t.len() / 2, "BPE should compress repetitive text");
        }
        let odd = "😀 ∑ 中文 \u{0301}\t\r\n end";
        assert_eq!(String::from_utf8(bpe.decode_bytes(&bpe.encode(odd))).unwrap(), odd);
    }

    #[test]
    fn deterministic_and_batch_matches_single() {
        let texts = corpus();
        let a = train(&count_chunks(&texts), 150, 2, false);
        let b = train(&count_chunks(&texts), 150, 2, false);
        assert_eq!(a, b);
        let bpe = Bpe::new(&a).unwrap();
        let batch = bpe.encode_batch(&texts);
        for (t, ids) in texts.iter().zip(batch) {
            assert_eq!(ids, bpe.encode(t));
        }
    }

    #[test]
    fn rejects_invalid_merges() {
        assert!(Bpe::new(&[(300, 1)]).is_err());
    }
}
