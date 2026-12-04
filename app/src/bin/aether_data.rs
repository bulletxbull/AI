//! aether-data: builds training data from the corpus (Rust, no Python).
//!
//!   aether_data code-sft [--max 10000] [--out ~/.aether/sft/code_sft.jsonl]
//!
//! Extracts "description → function" pairs from the permissively licensed code corpus with tree-sitter:
//! Python functions with a docstring and Rust functions with `///` doc comments. Each pair becomes a
//! conversation in the format the chat model is fine-tuned on: system "Odpowiadaj samym kodem w języku X.",
//! user = the description, assistant = the code. The license of the source project is kept per example.

use aether::generate::CODE_SYSTEM;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use tree_sitter::{Node, Parser};
// (grammars for C, C++, JS, TS, Go and Java are used by `doc_comment_pairs` through `code_lang`)

fn first_sentence(doc: &str) -> Option<String> {
    let line = doc.trim().lines().next()?.trim().trim_end_matches(['.', ':']).to_string();
    let n = line.chars().count();
    ((15..=160).contains(&n) && !line.starts_with(['>', '-', '=', '#', ':', '@']) && line.chars().any(char::is_alphabetic)).then_some(line)
}

fn python_pairs(src: &str, parser: &mut Parser, out: &mut Vec<(String, String)>) {
    let Some(tree) = parser.parse(src, None) else { return };
    let mut stack = vec![tree.root_node()];
    while let Some(node) = stack.pop() {
        let mut c = node.walk();
        for child in node.children(&mut c) {
            stack.push(child);
        }
        if node.kind() != "function_definition" {
            continue;
        }
        // standalone, public, non-test functions: what "napisz funkcję, która…" asks for
        let name = node.child_by_field_name("name").map(|n| &src[n.byte_range()]).unwrap_or("");
        let params = node.child_by_field_name("parameters").map(|n| &src[n.byte_range()]).unwrap_or("");
        let first_param = params.trim_start_matches('(').trim_start();
        if name.starts_with("test") || name.starts_with('_') || first_param.starts_with("self") || first_param.starts_with("cls") {
            continue;
        }
        let Some(body) = node.child_by_field_name("body") else { continue };
        let Some(first) = body.named_child(0) else { continue };
        if first.kind() != "expression_statement" || first.named_child(0).is_none_or(|n| n.kind() != "string") {
            continue;
        }
        let doc = src[first.byte_range()].trim_matches(|c| c == '"' || c == '\'' || c == 'r' || c == ' ').to_string();
        let Some(desc) = first_sentence(&doc) else { continue };
        // the function without its docstring, dedented to column 0
        let start_col = node.start_position().column;
        let header = &src[node.start_byte()..first.start_byte()];
        let rest = &src[first.end_byte()..node.end_byte()];
        let code: String = format!("{}{}", header.trim_end(), rest).lines()
            .map(|l| if l.len() >= start_col && l[..start_col].trim().is_empty() { &l[start_col..] } else { l.trim_start() })
            .filter(|l| !l.trim().is_empty()).collect::<Vec<_>>().join("\n");
        let lines = code.lines().count();
        if (2..=30).contains(&lines) && code.len() <= 900 && !node_has_error(node) {
            out.push((desc, code));
        }
    }
}

fn node_has_error(n: Node) -> bool {
    n.has_error()
}

fn rust_pairs(src: &str, parser: &mut Parser, out: &mut Vec<(String, String)>) {
    let Some(tree) = parser.parse(src, None) else { return };
    let root = tree.root_node();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        let mut c = node.walk();
        for child in node.children(&mut c) {
            stack.push(child);
        }
        if node.kind() != "function_item" || node.has_error() {
            continue;
        }
        // doc comments are the previous siblings
        let mut doc = vec![];
        let mut prev = node.prev_sibling();
        while let Some(p) = prev {
            let t = &src[p.byte_range()];
            if p.kind() == "line_comment" && t.starts_with("///") {
                doc.push(t.trim_start_matches('/').trim().to_string());
                prev = p.prev_sibling();
            } else if p.kind() == "attribute_item" {
                prev = p.prev_sibling();
            } else {
                break;
            }
        }
        doc.reverse();
        let Some(desc) = first_sentence(&doc.join(" ")) else { continue };
        let code = src[node.byte_range()].to_string();
        let name = node.child_by_field_name("name").map(|n| &src[n.byte_range()]).unwrap_or("");
        if name.starts_with("test") || code.contains("&self") || code.contains("&mut self") {
            continue;
        }
        if (2..=30).contains(&code.lines().count()) && code.len() <= 900 {
            out.push((desc, code));
        }
    }
}

/// Text of a doc comment (`/** … */`, `/* … */`, `// …`, `/// …`) without comment markers and tags.
fn comment_text(raw: &str) -> String {
    raw.lines().map(|l| l.trim().trim_start_matches("/**").trim_start_matches("/*").trim_end_matches("*/")
        .trim_start_matches("///").trim_start_matches("//").trim_start_matches('*').trim())
        .take_while(|l| !l.starts_with('@') && !l.starts_with('\\'))   // stop at @param / \\brief-style tags
        .filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" ")
}

/// Functions documented by the comment right above them, for C-like languages (C, C++, JS, TS, Go, Java).
/// `kinds`: node kinds of function definitions in the language's grammar.
fn doc_comment_pairs(src: &str, parser: &mut Parser, kinds: &[&str], out: &mut Vec<(String, String)>) {
    let Some(tree) = parser.parse(src, None) else { return };
    let mut stack = vec![tree.root_node()];
    while let Some(node) = stack.pop() {
        let mut c = node.walk();
        for child in node.children(&mut c) {
            stack.push(child);
        }
        if !kinds.contains(&node.kind()) || node.has_error() {
            continue;
        }
        // the comment block directly above (no empty line between comment and function)
        let mut parts = vec![];
        let mut cur = node;
        while let Some(p) = cur.prev_sibling() {
            if p.kind() != "comment" || cur.start_position().row > p.end_position().row + 1 {
                break;
            }
            parts.push(&src[p.byte_range()]);
            cur = p;
        }
        if parts.is_empty() {
            continue;
        }
        parts.reverse();
        let doc = comment_text(&parts.join("\n"));
        let low = doc.to_lowercase();
        if low.contains("copyright") || low.contains("license") || low.contains("spdx") || low.contains("todo") || low.contains("fixme") {
            continue;
        }
        let Some(desc) = first_sentence(&doc) else { continue };
        // dedent: the first line starts at the node, the following ones carry the enclosing indentation
        let col = node.start_position().column;
        let code: String = src[node.byte_range()].lines().enumerate()
            .map(|(i, l)| if i > 0 && l.len() >= col && l.is_char_boundary(col) && l[..col].trim().is_empty() { &l[col..] } else { l })
            .collect::<Vec<_>>().join("\n");
        let first_line = code.lines().next().unwrap_or("");
        let low_code = code.to_lowercase();
        if first_line.to_lowercase().contains("test") || code.contains("#if")
            || ["not implemented", "not available", "unimplemented", "todo", "not supported"].iter().any(|m| low_code.contains(m)) {
            continue;
        }
        if (3..=40).contains(&code.lines().count()) && code.len() <= 1200 {
            out.push((desc, code));
        }
    }
}

/// tree-sitter grammar, function node kinds and Polish request prefix per corpus language
fn code_lang(lang: &str) -> Option<(tree_sitter::Language, &'static [&'static str], &'static str)> {
    Some(match lang {
        "C" => (tree_sitter_c::LANGUAGE.into(), &["function_definition"][..], "Napisz funkcję w C"),
        "C++" => (tree_sitter_cpp::LANGUAGE.into(), &["function_definition"][..], "Napisz funkcję w C++"),
        "JavaScript" => (tree_sitter_javascript::LANGUAGE.into(), &["function_declaration"][..], "Napisz funkcję w JavaScripcie"),
        "TypeScript" => (tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(), &["function_declaration"][..], "Napisz funkcję w TypeScripcie"),
        "Go" => (tree_sitter_go::LANGUAGE.into(), &["function_declaration"][..], "Napisz funkcję w Go"),
        "Java" => (tree_sitter_java::LANGUAGE.into(), &["method_declaration"][..], "Napisz metodę w Javie"),
        _ => return None,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let home = PathBuf::from(std::env::var("HOME").unwrap()).join(".aether");
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1).cloned());
    if args.get(1).map(String::as_str) == Some("mix") {
        mix(&home, get("--chat-n").and_then(|v| v.parse().ok()).unwrap_or(15_000),
            get("--out").map(PathBuf::from).unwrap_or(home.join("sft/conversations_code.jsonl")));
        return;
    }
    if args.get(1).map(String::as_str) == Some("clean") {
        let out = get("--out").map(PathBuf::from).unwrap_or(home.join("corpus-clean"));
        let min_words = get("--min-words").and_then(|v| v.parse().ok()).unwrap_or(30);
        let inputs: Vec<PathBuf> = args.iter().skip(2).enumerate()
            .filter(|(i, a)| !a.starts_with("--") && !args[i + 1].starts_with("--"))
            .map(|(_, a)| PathBuf::from(a)).collect();
        if inputs.is_empty() {
            eprintln!("użycie: aether_data clean [--out katalog] [--min-words 30] plik1.jsonl plik2.jsonl …  (kolejność = priorytet przy duplikatach)");
            std::process::exit(2);
        }
        clean_corpus(&inputs, &out, min_words, get("--samples").and_then(|v| v.parse().ok()).unwrap_or(20));
        return;
    }
    if args.get(1).map(String::as_str) != Some("code-sft") {
        eprintln!("użycie: aether_data code-sft [--max N] [--out plik] | aether_data mix [--chat-n N] [--out plik] | aether_data clean …");
        std::process::exit(2);
    }
    let max: usize = get("--max").and_then(|v| v.parse().ok()).unwrap_or(10_000);
    let out_path = get("--out").map(PathBuf::from).unwrap_or(home.join("sft/code_sft.jsonl"));
    let mut py = Parser::new();
    py.set_language(&tree_sitter_python::LANGUAGE.into()).unwrap();
    let mut rs = Parser::new();
    rs.set_language(&tree_sitter_rust::LANGUAGE.into()).unwrap();
    let mut other: std::collections::HashMap<String, Parser> = std::collections::HashMap::new();
    let mut per_lang: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let per_lang_max: usize = get("--max-per-language").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);

    let mut seen = HashSet::new();
    let mut rows: Vec<Value> = vec![];
    let (mut n_py, mut n_rs) = (0usize, 0usize);
    // the cleaned corpus when it exists (no junk, no duplicates), otherwise the raw files
    let clean_dir = home.join("corpus-clean");
    let dir = if clean_dir.join("clean-report.json").exists() { clean_dir } else { home.join("corpus") };
    let files: Vec<PathBuf> = std::fs::read_dir(&dir).map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("code-") && n.to_string_lossy().ends_with(".jsonl")))
        .collect()).unwrap_or_default();
    let mut files = files;
    files.sort();
    for file in files {
        let Ok(f) = std::fs::File::open(&file) else { continue };
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(d) = serde_json::from_str::<Value>(&line) else { continue };
            let (lang, text) = (d["language"].as_str().unwrap_or(""), d["text"].as_str().unwrap_or(""));
            let src = text.split_once("\n\n").map(|(_, b)| b).unwrap_or(text);
            let mut pairs = vec![];
            let prefix: &str = match lang {
                "Python" => { python_pairs(src, &mut py, &mut pairs); "Napisz funkcję w Pythonie" }
                "Rust" => { rust_pairs(src, &mut rs, &mut pairs); "Napisz funkcję w Ruście" }
                _ => {
                    let Some((grammar, kinds, prefix)) = code_lang(lang) else { continue };
                    let p = other.entry(lang.to_string()).or_insert_with(|| {
                        let mut p = Parser::new();
                        p.set_language(&grammar).unwrap();
                        p
                    });
                    doc_comment_pairs(src, p, kinds, &mut pairs);
                    prefix
                }
            };
            for (desc, code) in pairs {
                let count = per_lang.entry(lang.to_string()).or_default();
                if *count >= per_lang_max || !seen.insert(code.clone()) {
                    continue;
                }
                *count += 1;
                let lname = lang;
                if lang == "Python" { n_py += 1 } else if lang == "Rust" { n_rs += 1 }
                rows.push(json!({
                    "messages": [
                        {"role": "system", "content": format!("{CODE_SYSTEM} {lname}.")},
                        {"role": "user", "content": format!("{prefix}: {desc}")},
                        {"role": "assistant", "content": code},
                    ],
                    "source": format!("code-sft:{}", d["title"].as_str().unwrap_or("")),
                    "license": d["license"].as_str().unwrap_or(""),
                }));
            }
        }
    }
    // spread over projects: deterministic shuffle by hash, then cap
    rows.sort_by_key(|r| {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        r["messages"][2]["content"].as_str().unwrap_or("").hash(&mut h);
        h.finish()
    });
    rows.truncate(max);
    let mut f = std::fs::File::create(&out_path).unwrap();
    for r in &rows {
        writeln!(f, "{r}").unwrap();
    }
    let _ = (n_py, n_rs);
    println!("pary opis → kod: {per_lang:?}; zapisano {} → {}", rows.len(), out_path.display());
}

/// Code-focused SFT mix: every description → code pair plus a sample of ordinary conversations
/// (so the model keeps conversing while it learns to answer with code).
fn mix(home: &std::path::Path, chat_n: usize, out: PathBuf) {
    let read = |p: PathBuf| -> Vec<String> {
        std::fs::read_to_string(&p).unwrap_or_default().lines().map(str::to_string).filter(|l| !l.is_empty()).collect()
    };
    let code = read(home.join("sft/code_sft.jsonl"));
    let chat: Vec<String> = read(home.join("sft/conversations.jsonl")).into_iter()
        .filter(|l| !l.contains("\"source\": \"code-sft") && !l.contains("\"source\":\"code-sft")).collect();
    // deterministic spread over the chat set
    let step = (chat.len() / chat_n.max(1)).max(1);
    let mut rows: Vec<&String> = code.iter().chain(chat.iter().step_by(step).take(chat_n)).collect();
    rows.sort_by_key(|r| {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        r.hash(&mut h);
        h.finish()
    });
    let mut f = std::fs::File::create(&out).unwrap();
    for r in &rows {
        writeln!(f, "{r}").unwrap();
    }
    println!("mieszanka SFT: kod {} + rozmowy {} = {} → {}", code.len(), rows.len() - code.len(), rows.len(), out.display());
}

/// `aether_data clean`: junk filters + exact / near-duplicate removal + repeated paragraphs (see `aether::clean`).
/// Files are processed in the given order; within duplicates the earliest document wins.
/// A few rejected documents per reason go to `<out>/rejected-samples.jsonl`, to check the filters by eye.
fn clean_corpus(inputs: &[PathBuf], out_dir: &std::path::Path, min_words: usize, samples: usize) {
    use aether::clean::*;
    use rayon::prelude::*;
    use std::collections::{BTreeMap, HashSet as Set};
    std::fs::create_dir_all(out_dir).unwrap();
    let t0 = std::time::Instant::now();
    let mut exact: Set<u64> = Set::new();
    let mut near = NearDupIndex::new();
    let mut paragraphs: Set<u64> = Set::new();
    let mut report = serde_json::Map::new();
    let mut sample_out = std::io::BufWriter::new(std::fs::File::create(out_dir.join("rejected-samples.jsonl")).unwrap());
    let mut sample_n: std::collections::HashMap<(String, Reject), usize> = std::collections::HashMap::new();
    let mut sample = |file: &str, r: Reject, d: &Value, text: &str| {
        let n = sample_n.entry((file.to_string(), r)).or_default();
        *n += 1;
        if *n <= samples {
            let _ = writeln!(sample_out, "{}", json!({"file": file, "reason": r.label(), "title": d["title"], "text": text.chars().take(1500).collect::<String>()}));
        }
    };
    for input in inputs {
        let name = input.file_name().unwrap().to_string_lossy().replace(".jsonl.part", ".jsonl");
        let Ok(f) = std::fs::File::open(input) else { eprintln!("brak pliku {}", input.display()); continue };
        let tmp = out_dir.join(format!("{name}.tmp"));
        let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp).unwrap());
        let mut rejected: BTreeMap<Reject, usize> = BTreeMap::new();
        let (mut n_in, mut n_out, mut chars_in, mut chars_out, mut para_dropped) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut lines = BufReader::with_capacity(1 << 22, f).lines().map_while(Result::ok);
        loop {
            let chunk: Vec<String> = lines.by_ref().take(20_000).collect();
            if chunk.is_empty() {
                break;
            }
            // parallel: parse, normalise, filter, hash
            #[allow(clippy::type_complexity)]
            let prepared: Vec<Option<(Value, String, Kind, ProseRules, Result<(), Reject>, u64, Option<[u32; NUM_HASHES]>)>> = chunk.par_iter().map(|line| {
                let mut d: Value = serde_json::from_str(line).ok()?;
                let mut text = normalize(d["text"].as_str()?);
                let kind = if d["source"].as_str() == Some("code") || d.get("language").is_some() { Kind::Code } else { Kind::Prose };
                let rules = if d["source"].as_str() == Some("wolnelektury") { ProseRules::literature() } else { ProseRules::standard(min_words) };
                if kind == Kind::Prose {
                    text = repair_prose(&text).0;
                }
                let verdict = match kind { Kind::Prose => check_prose(&text, rules), Kind::Code => check_code(&text) };
                let (key, sig) = if verdict.is_ok() { (exact_key(&text), minhash(&text)) } else { (0, None) };
                d["text"] = Value::Null;
                Some((d, text, kind, rules, verdict, key, sig))
            }).collect();
            // sequential: duplicates depend on what was kept before
            for (mut d, text, kind, rules, verdict, key, sig) in prepared.into_iter().flatten() {
                n_in += 1;
                chars_in += text.len();
                if let Err(r) = verdict {
                    sample(&name, r, &d, &text);
                    *rejected.entry(r).or_default() += 1;
                    continue;
                }
                if !exact.insert(key) {
                    *rejected.entry(Reject::ExactDuplicate).or_default() += 1;
                    continue;
                }
                if sig.as_ref().is_some_and(|s| near.check_insert(s)) {
                    sample(&name, Reject::NearDuplicate, &d, &text);
                    *rejected.entry(Reject::NearDuplicate).or_default() += 1;
                    continue;
                }
                let text = if kind == Kind::Prose {
                    let (t, dropped) = drop_seen_paragraphs(&text, &mut paragraphs);
                    para_dropped += dropped;
                    // mostly made of paragraphs already kept elsewhere → a copy; otherwise keep what is new
                    if dropped > 0 && (t.len() * 2 < text.len() || check_prose(&t, rules).is_err()) {
                        sample(&name, Reject::EmptyAfterParagraphDedup, &d, &text);
                        *rejected.entry(Reject::EmptyAfterParagraphDedup).or_default() += 1;
                        continue;
                    }
                    t
                } else {
                    text
                };
                chars_out += text.len();
                d["text"] = Value::String(text);
                writeln!(w, "{d}").unwrap();
                n_out += 1;
            }
            eprint!("\r  {name}: {n_in} przeczytanych, {n_out} zostaje ({:.0} s)   ", t0.elapsed().as_secs_f64());
        }
        w.flush().unwrap();
        drop(w);
        std::fs::rename(&tmp, out_dir.join(&name)).unwrap();
        eprintln!();
        let rej: serde_json::Map<String, Value> = rejected.iter().map(|(r, n)| (r.label().to_string(), json!(n))).collect();
        println!("{name}: {n_in} → {n_out} dokumentów ({:.0}% zostaje), {:.0} → {:.0} MB tekstu, usunięte akapity-powtórki: {para_dropped}",
                 100.0 * n_out as f64 / n_in.max(1) as f64, chars_in as f64 / 1e6, chars_out as f64 / 1e6);
        for (r, n) in &rejected {
            println!("    {:<40} {n}", r.label());
        }
        report.insert(name, json!({"documents_in": n_in, "documents_out": n_out, "bytes_in": chars_in, "bytes_out": chars_out,
                                    "paragraphs_dropped": para_dropped, "rejected": rej}));
    }
    std::fs::write(out_dir.join("clean-report.json"), serde_json::to_string_pretty(&Value::Object(report)).unwrap()).unwrap();
    println!("gotowe w {:.0} s → {}", t0.elapsed().as_secs_f64(), out_dir.display());
}
