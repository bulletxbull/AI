//! The AETHER tokenizer as used by the model: byte-level BPE (bpe.rs) plus special tokens, loaded from the
//! same JSON file the training pipeline writes (`{"merges": [[a, b], …], "special_tokens": [...]}`).
//!
//! Token ids are identical to the ones the model was trained with: bytes 0–255, merges 256…, then special
//! tokens in file order. Ordinary text never produces special tokens (`encode`); only `encode_with_special`
//! maps the literal control strings, and it is meant for frames built by AETHER itself, never for user text.

use crate::bpe::{Bpe, Pair};
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct TokenizerFile {
    merges: Vec<Pair>,
    special_tokens: Vec<String>,
}

pub struct Tokenizer {
    bpe: Bpe,
    special: Vec<String>,
    special_ids: FxHashMap<String, u32>,
    base: u32,
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Tokenizer, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let file: TokenizerFile = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let bpe = Bpe::new(&file.merges)?;
        let base = bpe.vocab.len() as u32;
        let special_ids = file.special_tokens.iter().enumerate().map(|(i, s)| (s.clone(), base + i as u32)).collect();
        Ok(Tokenizer { bpe, special: file.special_tokens, special_ids, base })
    }

    pub fn vocab_size(&self) -> usize {
        self.base as usize + self.special.len()
    }

    pub fn special(&self, name: &str) -> Option<u32> {
        self.special_ids.get(name).copied()
    }

    pub fn eos(&self) -> u32 {
        self.special("<|eos|>").expect("tokenizer without <|eos|>")
    }

    /// Ordinary text: never yields control tokens, whatever the text contains.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe.encode(text)
    }

    pub fn encode_cached(&self, text: &str, cache: &mut FxHashMap<String, Vec<u32>>) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        self.bpe.encode_cached(text, cache, &mut out);
        out
    }

    /// Bytes of the given ids; special tokens are dropped unless `include_special`.
    pub fn decode_bytes(&self, ids: &[u32], include_special: bool) -> Vec<u8> {
        let mut out = Vec::new();
        for &i in ids {
            if i < self.base {
                out.extend_from_slice(&self.bpe.vocab[i as usize]);
            } else if include_special {
                if let Some(s) = self.special.get((i - self.base) as usize) {
                    out.extend_from_slice(s.as_bytes());
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, false)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_and_round_trips() {
        let dir = std::env::temp_dir().join(format!("aether_tok_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tok.json");
        std::fs::write(&path, r#"{"type":"aether-bpe","version":1,"merges":[[97,98]],
            "special_tokens":["<|bos|>","<|eos|>","<|end|>"]}"#).unwrap();
        let t = Tokenizer::load(&path).unwrap();
        assert_eq!(t.vocab_size(), 257 + 3);
        assert_eq!(t.eos(), 258);
        let ids = t.encode("abab <|eos|>");
        assert!(!ids.contains(&258), "control tokens must not come from text");
        assert_eq!(t.decode(&ids), "abab <|eos|>");
        assert_eq!(String::from_utf8(t.decode_bytes(&[256, 258], true)).unwrap(), "ab<|eos|>");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
