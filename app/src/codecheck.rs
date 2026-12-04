//! Code analysis tool: extracts code from an answer and checks its syntax with a real parser (tree-sitter,
//! a C library — no Python involved). Code is never executed here; the report says so.

use tree_sitter::{Language, Parser};

#[derive(Clone, Debug, PartialEq)]
pub struct CodeReport {
    pub language: String,
    pub code: String,
    /// a parser for this language is available
    pub checked: bool,
    pub syntax_ok: bool,
    pub error_nodes: usize,
    pub lines: usize,
    /// share of non-empty lines that look like code (not prose)
    pub code_likeness: f32,
}

fn grammar(language: &str) -> Option<Language> {
    match language.to_lowercase().as_str() {
        "python" => Some(tree_sitter_python::LANGUAGE.into()),
        "rust" => Some(tree_sitter_rust::LANGUAGE.into()),
        "c" => Some(tree_sitter_c::LANGUAGE.into()),
        "c++" | "cpp" => Some(tree_sitter_cpp::LANGUAGE.into()),
        "javascript" | "js" => Some(tree_sitter_javascript::LANGUAGE.into()),
        "typescript" | "ts" => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
        "go" => Some(tree_sitter_go::LANGUAGE.into()),
        "java" => Some(tree_sitter_java::LANGUAGE.into()),
        _ => None,
    }
}

/// The code part of an answer: a fenced block if there is one, otherwise the whole text.
pub fn extract(answer: &str) -> String {
    if let Some(start) = answer.find("```") {
        let rest = &answer[start + 3..];
        let body = rest.split_once('\n').map(|(_, b)| b).unwrap_or(rest);
        return body.split("```").next().unwrap_or(body).trim_end().to_string();
    }
    answer.trim_end().to_string()
}

/// A line of natural-language prose: several plain words, mostly letters, ending like a sentence.
fn looks_like_prose(line: &str) -> bool {
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.len() < 5 {
        return false;
    }
    let plain = words.iter().filter(|w| w.trim_matches(|c: char| ",.;:!?„”\"'()–-".contains(c)).chars().all(char::is_alphabetic)).count();
    plain as f32 / words.len() as f32 >= 0.75
}

fn looks_like_code(line: &str) -> bool {
    let l = line.trim();
    if looks_like_prose(l) && !l.starts_with('#') && !l.starts_with("//") {
        return false;
    }
    l.starts_with('#') || l.starts_with("//") || l.ends_with(':') || l.ends_with('{') || l.ends_with('}')
        || l.ends_with(';') || l.ends_with(')') || l.contains(" = ") || l.contains("(") && l.contains(')')
        || ["def ", "class ", "import ", "from ", "return", "if ", "for ", "while ", "print", "fn ", "let ", "use ", "pub ", "else",
            "#include", "int ", "void ", "char ", "const ", "struct ", "func ", "package ", "public ", "private ", "static ",
            "function ", "var ", "std::", "printf", "}"]
            .iter().any(|k| l.starts_with(k))
}

fn count_errors(node: tree_sitter::Node) -> usize {
    let mut n = usize::from(node.is_error() || node.is_missing());
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        n += count_errors(child);
    }
    n
}

pub fn check(answer: &str, language: &str) -> CodeReport {
    let code = extract(answer);
    let lines: Vec<&str> = code.lines().filter(|l| !l.trim().is_empty()).collect();
    let code_likeness = if lines.is_empty() { 0.0 } else { lines.iter().filter(|l| looks_like_code(l)).count() as f32 / lines.len() as f32 };
    let n_lines = lines.len();
    let (checked, syntax_ok, error_nodes) = match grammar(language) {
        Some(lang) => {
            let mut p = Parser::new();
            p.set_language(&lang).expect("grammar version");
            match p.parse(&code, None) {
                Some(tree) => {
                    let errs = count_errors(tree.root_node());
                    (true, errs == 0 && !code.trim().is_empty(), errs)
                }
                None => (true, false, 1),
            }
        }
        None => (false, false, 0),
    };
    CodeReport { language: language.into(), code, checked, syntax_ok, error_nodes, lines: n_lines, code_likeness }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_syntax() {
        let ok = check("name = input(\"Jak masz na imię? \")\nprint(f\"Cześć, {name}!\")\n", "Python");
        assert!(ok.checked && ok.syntax_ok && ok.code_likeness > 0.9);
        let bad = check("def f(x)\n    return (x+1\n", "Python");
        assert!(bad.checked && !bad.syntax_ok && bad.error_nodes > 0);
        let prose = check("W porządku. Daj znać, jeśli będziesz czegoś potrzebować.", "Python");
        assert!(prose.code_likeness < 0.5);
        let prose2 = check("Mam nadzieję, że jest bardzo młodym modelem (i często się mylę) — sprawdzaj ważne informacje.", "Python");
        assert!(prose2.code_likeness < 0.5, "prose with parentheses is not code");
    }

    #[test]
    fn fenced_and_other_languages() {
        let r = check("Oto kod:\n```python\nfor i in range(3):\n    print(i)\n```\nGotowe.", "Python");
        assert_eq!(r.code, "for i in range(3):\n    print(i)");
        assert!(r.syntax_ok);
        assert!(check("fn main() { println!(\"hej\"); }", "Rust").syntax_ok);
        let js = check("console.log(1);", "JavaScript");
        assert!(js.checked && js.syntax_ok);
        assert!(check("#include <stdio.h>\nint main(void) { printf(\"hej\\n\"); return 0; }", "C").syntax_ok);
        assert!(!check("int main(void) { return 0 ", "C").syntax_ok);
        assert!(check("#include <vector>\nint sum(const std::vector<int>& v) { int s = 0; for (int x : v) s += x; return s; }", "C++").syntax_ok);
        assert!(check("package main\nfunc add(a, b int) int { return a + b }", "Go").syntax_ok);
        assert!(check("class A { int f() { return 1; } }", "Java").syntax_ok);
        let kt = check("fun main() = println(1)", "Kotlin");
        assert!(!kt.checked); // no parser: reported honestly as unchecked
    }
}
