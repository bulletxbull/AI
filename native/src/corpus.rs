//! Corpus files (JSON Lines with a "text" field) → tokenizer training sample and binary token datasets.

use crate::bpe::Bpe;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

#[derive(Deserialize)]
struct Doc {
    text: String,
}

fn parse(line: &str) -> Option<String> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    serde_json::from_str::<Doc>(line).ok().map(|d| d.text)
}

/// Read texts, taking at most `max_bytes / paths.len()` bytes from each file so every source is represented.
pub fn read_sample(paths: &[String], max_bytes: Option<u64>) -> std::io::Result<Vec<String>> {
    let per_file = max_bytes.map(|m| m / paths.len().max(1) as u64);
    let mut out = Vec::new();
    for p in paths {
        let mut taken = 0u64;
        for line in BufReader::new(File::open(p)?).lines() {
            if let Some(t) = parse(&line?) {
                taken += t.len() as u64;
                out.push(t);
                if per_file.is_some_and(|m| taken >= m) {
                    break;
                }
            }
        }
    }
    Ok(out)
}

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Whether a document belongs to the validation split. Decided by a hash of its text,
/// so the split is stable across rebuilds and a document never lands in both splits.
pub fn is_validation(text: &str, val_fraction: f64) -> bool {
    (fnv1a(text) % 1_000_000) < (val_fraction * 1_000_000.0) as u64
}

#[derive(Default, Debug, Clone, Copy)]
pub struct EncodeStats {
    pub docs: u64,
    pub train_tokens: u64,
    pub val_tokens: u64,
}

/// Tokenize every document and append it, followed by `eos_id`, to train.bin or val.bin
/// as little-endian u16. Streams in batches, so memory stays bounded.
pub fn encode_to_bin(bpe: &Bpe, paths: &[String], out_dir: &Path, val_fraction: f64, eos_id: u32)
    -> std::io::Result<EncodeStats> {
    if eos_id > u16::MAX as u32 || bpe.vocab.len() > u16::MAX as usize {
        return Err(std::io::Error::other("vocabulary too large for u16 token files"));
    }
    std::fs::create_dir_all(out_dir)?;
    let mut train = BufWriter::with_capacity(1 << 22, File::create(out_dir.join("train.bin"))?);
    let mut val = BufWriter::with_capacity(1 << 22, File::create(out_dir.join("val.bin"))?);
    let mut stats = EncodeStats::default();
    const BATCH: usize = 4096;

    let mut flush = |batch: &mut Vec<String>, stats: &mut EncodeStats| -> std::io::Result<()> {
        let encoded: Vec<(bool, Vec<u32>)> = batch
            .par_iter()
            .map_init(FxHashMap::default, |cache, t| {
                let mut ids = Vec::with_capacity(t.len() / 3 + 1);
                bpe.encode_cached(t, cache, &mut ids);
                ids.push(eos_id);
                (is_validation(t, val_fraction), ids)
            })
            .collect();
        for (is_val, ids) in encoded {
            let bytes: Vec<u8> = ids.iter().flat_map(|&i| (i as u16).to_le_bytes()).collect();
            if is_val {
                val.write_all(&bytes)?;
                stats.val_tokens += ids.len() as u64;
            } else {
                train.write_all(&bytes)?;
                stats.train_tokens += ids.len() as u64;
            }
            stats.docs += 1;
        }
        batch.clear();
        Ok(())
    };

    let mut batch = Vec::with_capacity(BATCH);
    for p in paths {
        for line in BufReader::new(File::open(p)?).lines() {
            if let Some(t) = parse(&line?) {
                batch.push(t);
                if batch.len() == BATCH {
                    flush(&mut batch, &mut stats)?;
                }
            }
        }
    }
    flush(&mut batch, &mut stats)?;
    drop(flush);
    train.flush()?;
    val.flush()?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe::{count_chunks, train};

    #[test]
    fn writes_split_u16_files() {
        let dir = std::env::temp_dir().join(format!("aether_native_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("c.jsonl");
        let texts: Vec<String> = (0..300).map(|i| format!("Dokument numer {i}. Ala ma kota.")).collect();
        let mut f = File::create(&src).unwrap();
        for t in &texts {
            writeln!(f, "{}", serde_json::json!({"text": t, "source": "test"})).unwrap();
        }
        let bpe = Bpe::new(&train(&count_chunks(&texts), 100, 2, false)).unwrap();
        let eos = bpe.vocab.len() as u32 + 1;
        let stats = encode_to_bin(&bpe, &[src.to_string_lossy().into()], &dir, 0.1, eos).unwrap();
        assert_eq!(stats.docs, 300);
        assert!(stats.val_tokens > 0 && stats.train_tokens > stats.val_tokens);
        let n_train = std::fs::metadata(dir.join("train.bin")).unwrap().len();
        assert_eq!(n_train, stats.train_tokens * 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
