//! AETHER native core. Pure Rust modules; Python bindings behind the `python` feature.
//! Run Rust tests with: cargo test --release --no-default-features

pub mod bpe;
pub mod corpus;
pub mod infer;
pub mod pretok;
pub mod tokenizer;

#[cfg(feature = "python")]
mod python {
    use crate::{bpe, corpus, infer, pretok};
    use pyo3::exceptions::{PyIOError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;
    use std::path::PathBuf;

    #[pyfunction]
    fn pretokenize(text: &str) -> Vec<String> {
        pretok::pretokenize(text).into_iter().map(str::to_owned).collect()
    }

    /// Learn BPE merges from JSONL corpus files (field "text").
    #[pyfunction]
    #[pyo3(signature = (paths, n_merges, max_bytes=None, min_word_freq=2, progress=false))]
    fn train_bpe(py: Python<'_>, paths: Vec<String>, n_merges: usize, max_bytes: Option<u64>,
                 min_word_freq: u64, progress: bool) -> PyResult<Vec<(u32, u32)>> {
        py.detach(|| {
            let texts = corpus::read_sample(&paths, max_bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
            if progress {
                eprintln!("  sample: {} documents, {} MB", texts.len(),
                          texts.iter().map(|t| t.len()).sum::<usize>() / 1_000_000);
            }
            let counts = bpe::count_chunks(&texts);
            drop(texts);
            Ok(bpe::train(&counts, n_merges, min_word_freq, progress))
        })
    }

    #[pyclass]
    struct NativeBpe {
        inner: bpe::Bpe,
    }

    #[pymethods]
    impl NativeBpe {
        #[new]
        fn new(merges: Vec<(u32, u32)>) -> PyResult<Self> {
            bpe::Bpe::new(&merges).map(|inner| NativeBpe { inner }).map_err(PyValueError::new_err)
        }

        fn base_vocab_size(&self) -> usize {
            self.inner.vocab.len()
        }

        fn encode(&self, py: Python<'_>, text: &str) -> Vec<u32> {
            py.detach(|| self.inner.encode(text))
        }

        fn encode_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<u32>> {
            py.detach(|| self.inner.encode_batch(&texts))
        }

        fn decode_bytes<'py>(&self, py: Python<'py>, ids: Vec<u32>) -> Bound<'py, PyBytes> {
            PyBytes::new(py, &self.inner.decode_bytes(&ids))
        }

        /// Returns (documents, train_tokens, val_tokens).
        fn encode_jsonl_to_bin(&self, py: Python<'_>, paths: Vec<String>, out_dir: PathBuf, val_fraction: f64,
                               eos_id: u32) -> PyResult<(u64, u64, u64)> {
            py.detach(|| corpus::encode_to_bin(&self.inner, &paths, &out_dir, val_fraction, eos_id))
                .map(|s| (s.docs, s.train_tokens, s.val_tokens))
                .map_err(|e| PyIOError::new_err(e.to_string()))
        }
    }

    /// AETHER's own CPU inference engine (see infer.rs).
    #[pyclass]
    struct Engine {
        model: infer::Model,
        state: infer::State,
        rng: infer::Rng,
        saved: Option<infer::State>,
    }

    #[pymethods]
    impl Engine {
        #[new]
        #[pyo3(signature = (path, quantize=true, seed=None))]
        fn new(py: Python<'_>, path: PathBuf, quantize: bool, seed: Option<u64>) -> PyResult<Self> {
            let model = py.detach(|| {
                let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
                infer::Model::load(&bytes, quantize)
            }).map_err(PyValueError::new_err)?;
            let seed = seed.unwrap_or_else(|| {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
            });
            let state = infer::State::new(&model.cfg);
            Ok(Engine { model, state, rng: infer::Rng::new(seed), saved: None })
        }

        fn reset(&mut self) {
            self.state.pos = 0;
            self.state.recent.clear();
        }

        /// Run tokens through the model (prompt processing).
        fn feed(&mut self, py: Python<'_>, ids: Vec<u32>) -> PyResult<()> {
            let (model, state) = (&self.model, &mut self.state);
            py.detach(|| model.prefill(state, &ids)).map_err(PyValueError::new_err)
        }

        /// Sample the next token from the current logits, feed it, and return (token, log-probability).
        /// The log-probability is under the untempered distribution: how likely the model itself finds it.
        #[pyo3(signature = (temperature=0.8, top_k=50, top_p=0.95, repeat_penalty=1.0))]
        fn next(&mut self, py: Python<'_>, temperature: f32, top_k: usize, top_p: f32, repeat_penalty: f32)
            -> PyResult<(u32, f32)> {
            let (model, state, rng) = (&self.model, &mut self.state, &mut self.rng);
            py.detach(|| {
                let shaped = infer::penalize(&state.logits, &state.recent, repeat_penalty);
                let t = infer::sample(&shaped, temperature, top_k, top_p, rng);
                let lp = infer::logprob(&state.logits, t);
                model.step(state, t).map(|_| (t, lp))
            }).map_err(PyValueError::new_err)
        }

        /// Sum of log-probabilities of `tokens` as a continuation of the current state (feeds them).
        fn score(&mut self, py: Python<'_>, tokens: Vec<u32>) -> PyResult<f32> {
            let (model, state) = (&self.model, &mut self.state);
            py.detach(|| -> Result<f32, String> {
                let mut total = 0.0f32;
                for &t in &tokens {
                    total += infer::logprob(&state.logits, t);
                    model.step(state, t)?;
                }
                Ok(total)
            }).map_err(PyValueError::new_err)
        }

        /// Remember the current state (KV cache, position, logits) so several continuations can branch from it.
        fn snapshot(&mut self) {
            self.saved = Some(self.state.clone());
        }

        fn restore(&mut self) -> PyResult<()> {
            match &self.saved {
                Some(s) => {
                    self.state.clone_from(s);
                    Ok(())
                }
                None => Err(PyValueError::new_err("no snapshot")),
            }
        }

        fn logits(&self) -> Vec<f32> {
            self.state.logits.clone()
        }

        #[getter]
        fn pos(&self) -> usize {
            self.state.pos
        }

        #[getter]
        fn max_seq_len(&self) -> usize {
            self.model.cfg.max_seq_len
        }
    }

    #[pymodule]
    fn aether_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(pretokenize, m)?)?;
        m.add_function(wrap_pyfunction!(train_bpe, m)?)?;
        m.add_class::<NativeBpe>()?;
        m.add_class::<Engine>()?;
        Ok(())
    }
}
