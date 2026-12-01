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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let home = PathBuf::from(std::env::var("HOME").unwrap()).join(".aether");
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1).cloned());
    if args.get(1).map(String::as_str) == Some("mix") {
        mix(&home, get("--chat-n").and_then(|v| v.parse().ok()).unwrap_or(15_000),
            get("--out").map(PathBuf::from).unwrap_or(home.join("sft/conversations_code.jsonl")));
        return;
    }
    if args.get(1).map(String::as_str) != Some("code-sft") {
        eprintln!("użycie: aether_data code-sft [--max N] [--out plik] | aether_data mix [--chat-n N] [--out plik]");
        std::process::exit(2);
    }
    let max: usize = get("--max").and_then(|v| v.parse().ok()).unwrap_or(10_000);
    let out_path = get("--out").map(PathBuf::from).unwrap_or(home.join("sft/code_sft.jsonl"));
    let mut py = Parser::new();
    py.set_language(&tree_sitter_python::LANGUAGE.into()).unwrap();
    let mut rs = Parser::new();
    rs.set_language(&tree_sitter_rust::LANGUAGE.into()).unwrap();

    let mut seen = HashSet::new();
    let mut rows: Vec<Value> = vec![];
    let (mut n_py, mut n_rs) = (0usize, 0usize);
    for file in ["code-python-stdlib.jsonl", "code-github.jsonl"] {
        let Ok(f) = std::fs::File::open(home.join("corpus").join(file)) else { continue };
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(d) = serde_json::from_str::<Value>(&line) else { continue };
            let (lang, text) = (d["language"].as_str().unwrap_or(""), d["text"].as_str().unwrap_or(""));
            let src = text.split_once("\n\n").map(|(_, b)| b).unwrap_or(text);
            let mut pairs = vec![];
            match lang {
                "Python" => python_pairs(src, &mut py, &mut pairs),
                "Rust" => rust_pairs(src, &mut rs, &mut pairs),
                _ => continue,
            }
            for (desc, code) in pairs {
                if !seen.insert(code.clone()) {
                    continue;
                }
                let (lname, prefix) = if lang == "Python" { ("Python", "Napisz funkcję w Pythonie") } else { ("Rust", "Napisz funkcję w Ruście") };
                if lang == "Python" { n_py += 1 } else { n_rs += 1 }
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
    println!("pary opis → kod: Python {n_py}, Rust {n_rs}; zapisano {} → {}", rows.len(), out_path.display());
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
