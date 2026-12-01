//! AETHER benchmark: tokenizer and inference engine, measured on this machine.
//!
//!   aether-bench --model ~/.aether/runs/chat/model.aew --tokenizer ~/.aether/runs/chat/tokenizer.json \
//!                --corpus ~/.aether/corpus/wikipedia-pl.jsonl [--label before] [--out bench.jsonl]
//!
//! Prints a Markdown report and appends one JSON line per run to --out, so runs can be compared.

use aether_native::infer::{self, Model, Rng, State};
use aether_native::tokenizer::Tokenizer;
use rustc_hash::FxHashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::time::Instant;

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
}

fn rss_mb() -> (f64, f64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |key: &str| {
        status.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<f64>().ok()).map(|kb| kb / 1024.0).unwrap_or(0.0)
    };
    (field("VmRSS:"), field("VmHWM:"))
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() as f64 - 1.0) * p).round() as usize]
}

#[derive(serde::Deserialize)]
struct Doc {
    text: String,
}

fn main() {
    let model_path = arg("--model").map(PathBuf::from).unwrap_or(home().join(".aether/runs/chat/model.aew"));
    let tok_path = arg("--tokenizer").map(PathBuf::from).unwrap_or(home().join(".aether/runs/chat/tokenizer.json"));
    let corpus = arg("--corpus").map(PathBuf::from).unwrap_or(home().join(".aether/corpus/wikipedia-pl.jsonl"));
    let label = arg("--label").unwrap_or_else(|| "run".into());
    let out = arg("--out").map(PathBuf::from);
    let threads = rayon::current_num_threads();

    // ---------------------------------------------------------------- tokenizer
    let tok = Tokenizer::load(&tok_path).expect("tokenizer");
    let mut texts = Vec::new();
    let mut chars = 0usize;
    for line in BufReader::new(std::fs::File::open(&corpus).expect("corpus")).lines() {
        let d: Doc = serde_json::from_str(&line.unwrap()).unwrap();
        chars += d.text.chars().count();
        texts.push(d.text);
        if chars > 4_000_000 {
            break;
        }
    }
    let bytes: usize = texts.iter().map(|t| t.len()).sum();
    let t = Instant::now();
    let mut n_tok = 0usize;
    for x in &texts {
        n_tok += tok.encode(x).len();
    }
    let enc_plain = t.elapsed().as_secs_f64();
    let mut cache = FxHashMap::default();
    let t = Instant::now();
    let mut ids_all = Vec::new();
    for x in &texts {
        ids_all.push(tok.encode_cached(x, &mut cache));
    }
    let enc_cached = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut dec_chars = 0usize;
    for ids in &ids_all {
        dec_chars += tok.decode(ids).len();
    }
    let dec = t.elapsed().as_secs_f64();
    assert!(dec_chars > 0);
    // round-trip check on everything that was encoded
    let lossless = texts.iter().zip(&ids_all).all(|(x, ids)| &tok.decode(ids) == x);

    println!("# AETHER benchmark — {label}\n");
    println!("wątki: {threads} · model: {} · tokenizer: {}\n", model_path.display(), tok_path.display());
    println!("## Tokenizer ({:.1} MB tekstu, {} znaków, {} tokenów)\n", bytes as f64 / 1e6, chars, n_tok);
    println!("| test | czas | znaki/s | tokeny/s |\n|---|---:|---:|---:|");
    println!("| kodowanie bez cache | {:.2} s | {:.2} M | {:.2} M |", enc_plain, chars as f64 / enc_plain / 1e6,
             n_tok as f64 / enc_plain / 1e6);
    println!("| kodowanie z cache słów | {:.2} s | {:.2} M | {:.2} M |", enc_cached, chars as f64 / enc_cached / 1e6,
             n_tok as f64 / enc_cached / 1e6);
    println!("| dekodowanie | {:.3} s | {:.1} M | {:.1} M |", dec, chars as f64 / dec / 1e6, n_tok as f64 / dec / 1e6);
    println!("\nbezstratność (decode(encode(x)) == x): {}\n", if lossless { "tak" } else { "NIE" });

    // ---------------------------------------------------------------- inference
    let bytes_model = std::fs::read(&model_path).expect("model");
    let prompt_long: Vec<u32> = ids_all.iter().flatten().copied().take(256).collect();
    let prompt_short: Vec<u32> = prompt_long[..32].to_vec();
    let mut results = serde_json::Map::new();
    println!("## Silnik inferencji\n");
    println!("| wariant | wczytanie | TTFT (32 tok.) | TTFT (256 tok.) | tok/s | opóźnienie p50 | p95 | RSS |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for quant in [false, true] {
        let t = Instant::now();
        let model = Model::load(&bytes_model, quant).expect("load");
        let load = t.elapsed().as_secs_f64();
        let mut rng = Rng::new(7);
        let ttft = |prompt: &[u32], rng: &mut Rng| -> f64 {
            let mut st = State::new(&model.cfg);
            let t = Instant::now();
            model.prefill(&mut st, prompt).unwrap();
            let shaped = infer::penalize(&st.logits, &st.recent, 1.3);
            let tk = infer::sample(&shaped, 0.8, 50, 0.95, rng);
            model.step(&mut st, tk).unwrap();
            t.elapsed().as_secs_f64()
        };
        ttft(&prompt_short, &mut rng); // warm-up (thread pool, page faults)
        let ttft_s = ttft(&prompt_short, &mut rng);
        let ttft_l = ttft(&prompt_long, &mut rng);
        let mut st = State::new(&model.cfg);
        model.prefill(&mut st, &prompt_short).unwrap();
        let mut lat = Vec::new();
        let t = Instant::now();
        for _ in 0..200 {
            let t1 = Instant::now();
            let shaped = infer::penalize(&st.logits, &st.recent, 1.3);
            let tk = infer::sample(&shaped, 0.8, 50, 0.95, &mut rng);
            model.step(&mut st, tk).unwrap();
            lat.push(t1.elapsed().as_secs_f64() * 1000.0);
        }
        let total = t.elapsed().as_secs_f64();
        let tps = 200.0 / total;
        let (p50, p95) = (percentile(&mut lat.clone(), 0.5), percentile(&mut lat, 0.95));
        let (rss, _) = rss_mb();
        let name = if quant { "int8" } else { "f32" };
        println!("| {name} | {:.2} s | {:.0} ms | {:.0} ms | {:.0} | {:.2} ms | {:.2} ms | {:.0} MB |",
                 load, ttft_s * 1e3, ttft_l * 1e3, tps, p50, p95, rss);
        results.insert(name.into(), serde_json::json!({"load_s": load, "ttft_32_ms": ttft_s * 1e3,
            "ttft_256_ms": ttft_l * 1e3, "tok_per_s": tps, "p50_ms": p50, "p95_ms": p95, "rss_mb": rss}));
    }
    let (_, peak) = rss_mb();
    println!("\nszczytowe RSS procesu: {peak:.0} MB");

    if let Some(out) = out {
        let line = serde_json::json!({"label": label, "threads": threads,
            "time": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(),
            "tokenizer": {"chars": chars, "tokens": n_tok, "encode_s": enc_plain, "encode_cached_s": enc_cached,
                          "decode_s": dec, "lossless": lossless},
            "inference": results, "peak_rss_mb": peak});
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap();
        writeln!(f, "{line}").unwrap();
    }
}
