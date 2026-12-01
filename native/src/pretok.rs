//! Pre-tokenization: split text into chunks that BPE merges never cross.
//!
//! Character classes: letter (`char::is_alphabetic`), digit (`is_numeric`),
//! space (`is_whitespace`), other (everything else, incl. `_` and punctuation).
//!
//! Rules (GPT-2 style, defined here without regex lookahead):
//! * a single `' '` directly before a non-space character is glued to the chunk that follows;
//! * a chunk is a run of letters, a run of 1–3 digits, or a run of "other";
//! * a whitespace run is one chunk, except that before a non-space character its last
//!   character is split off (so a final space can glue to the next word).
//!
//! The chunks are contiguous and cover the whole input, so encoding is lossless.

#[derive(PartialEq, Eq, Clone, Copy)]
enum Class {
    Letter,
    Digit,
    Space,
    Other,
}

#[inline]
fn class(c: char) -> Class {
    if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

pub fn pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |k: usize| if k < n { chars[k].0 } else { text.len() };
    let mut out = Vec::with_capacity(n / 4 + 1);
    let mut i = 0;
    while i < n {
        let mut j = i;
        if chars[i].1 == ' ' && i + 1 < n && class(chars[i + 1].1) != Class::Space {
            j = i + 1;
        }
        match class(chars[j].1) {
            Class::Letter => {
                while j < n && class(chars[j].1) == Class::Letter {
                    j += 1;
                }
            }
            Class::Digit => {
                let s = j;
                while j < n && j - s < 3 && class(chars[j].1) == Class::Digit {
                    j += 1;
                }
            }
            Class::Other => {
                while j < n && class(chars[j].1) == Class::Other {
                    j += 1;
                }
            }
            Class::Space => {
                while j < n && class(chars[j].1) == Class::Space {
                    j += 1;
                }
                if j < n && j - i > 1 {
                    j -= 1;
                }
            }
        }
        out.push(&text[byte_at(i)..byte_at(j)]);
        i = j;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_and_expected_chunks() {
        let t = "Zażółć gęślą jaźń, 12345 zł!\n\n  x_y  😀 end";
        let chunks = pretokenize(t);
        assert_eq!(chunks.concat(), t);
        assert_eq!(&chunks[..4], &["Zażółć", " gęślą", " jaźń", ","]);
        assert!(chunks.contains(&" 123") && chunks.contains(&"45"));
    }

    #[test]
    fn whitespace_rules() {
        assert_eq!(pretokenize("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pretokenize("a\nb"), vec!["a", "\n", "b"]);
        assert_eq!(pretokenize("a   "), vec!["a", "   "]);
        assert_eq!(pretokenize(""), Vec::<&str>::new());
    }
}
