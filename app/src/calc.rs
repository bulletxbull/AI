//! Exact arithmetic. A 20M-parameter model cannot compute; this module can, and the answer says so.
//!
//! Recursive-descent parser over exact rationals (i128 numerator/denominator, every operation checked for
//! overflow). Operators: + − - * × · / ÷ : ^ ** %, parentheses, decimals with "." or ",", and Polish words
//! ("razy", "plus", "minus", "podzielić przez", "do potęgi"). No code is ever evaluated.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q {
    pub n: i128,
    pub d: i128,
}

#[derive(Debug, PartialEq, Eq)]
pub enum CalcError {
    Syntax,
    DivisionByZero,
    Overflow,
    TooLong,
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

impl Q {
    pub fn int(n: i128) -> Q {
        Q { n, d: 1 }
    }

    fn new(n: i128, d: i128) -> Result<Q, CalcError> {
        if d == 0 {
            return Err(CalcError::DivisionByZero);
        }
        let g = gcd(n, d);
        let (mut n, mut d) = (n / g, d / g);
        if d < 0 {
            n = n.checked_neg().ok_or(CalcError::Overflow)?;
            d = d.checked_neg().ok_or(CalcError::Overflow)?;
        }
        Ok(Q { n, d })
    }

    fn add(self, o: Q) -> Result<Q, CalcError> {
        let n = self.n.checked_mul(o.d).and_then(|a| o.n.checked_mul(self.d).and_then(|b| a.checked_add(b)));
        Q::new(n.ok_or(CalcError::Overflow)?, self.d.checked_mul(o.d).ok_or(CalcError::Overflow)?)
    }

    fn neg(self) -> Result<Q, CalcError> {
        Ok(Q { n: self.n.checked_neg().ok_or(CalcError::Overflow)?, d: self.d })
    }

    fn mul(self, o: Q) -> Result<Q, CalcError> {
        Q::new(self.n.checked_mul(o.n).ok_or(CalcError::Overflow)?, self.d.checked_mul(o.d).ok_or(CalcError::Overflow)?)
    }

    fn div(self, o: Q) -> Result<Q, CalcError> {
        if o.n == 0 {
            return Err(CalcError::DivisionByZero);
        }
        Q::new(self.n.checked_mul(o.d).ok_or(CalcError::Overflow)?, self.d.checked_mul(o.n).ok_or(CalcError::Overflow)?)
    }

    fn rem(self, o: Q) -> Result<Q, CalcError> {
        if self.d != 1 || o.d != 1 {
            return Err(CalcError::Syntax);
        }
        if o.n == 0 {
            return Err(CalcError::DivisionByZero);
        }
        Ok(Q::int(self.n.rem_euclid(o.n)))
    }

    fn pow(self, e: Q) -> Result<Q, CalcError> {
        if e.d != 1 || e.n.abs() > 4096 {
            return Err(CalcError::Overflow);
        }
        let mut r = Q::int(1);
        for _ in 0..e.n.abs() {
            r = r.mul(self)?;
        }
        if e.n < 0 {
            r = Q::int(1).div(r)?;
        }
        Ok(r)
    }
}

impl fmt::Display for Q {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.d == 1 {
            return write!(f, "{}", self.n);
        }
        let v = self.n as f64 / self.d as f64;
        let s = format!("{v:.10}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        if self.d < 1000 {
            write!(f, "{s} (= {}/{})", self.n, self.d)
        } else {
            write!(f, "{s}")
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(Q),
    Op(char),
    LParen,
    RParen,
}

fn lex(s: &str) -> Result<Vec<Tok>, CalcError> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() {
            let mut int: i128 = 0;
            while i < chars.len() && chars[i].is_ascii_digit() {
                int = int.checked_mul(10).and_then(|v| v.checked_add(chars[i] as i128 - 48)).ok_or(CalcError::Overflow)?;
                i += 1;
            }
            let mut q = Q::int(int);
            if i + 1 < chars.len() && (chars[i] == '.' || chars[i] == ',') && chars[i + 1].is_ascii_digit() {
                i += 1;
                let (mut frac, mut scale) = (0i128, 1i128);
                while i < chars.len() && chars[i].is_ascii_digit() {
                    frac = frac.checked_mul(10).and_then(|v| v.checked_add(chars[i] as i128 - 48)).ok_or(CalcError::Overflow)?;
                    scale = scale.checked_mul(10).ok_or(CalcError::Overflow)?;
                    i += 1;
                }
                q = q.add(Q::new(frac, scale)?)?;
            }
            out.push(Tok::Num(q));
        } else if c == '*' && chars.get(i + 1) == Some(&'*') {
            out.push(Tok::Op('^'));
            i += 2;
        } else {
            out.push(match c {
                '+' => Tok::Op('+'),
                '-' | '−' | '–' => Tok::Op('-'),
                '*' | '×' | '·' | 'x' => Tok::Op('*'),
                '/' | '÷' | ':' => Tok::Op('/'),
                '^' => Tok::Op('^'),
                '%' => Tok::Op('%'),
                '(' => Tok::LParen,
                ')' => Tok::RParen,
                _ => return Err(CalcError::Syntax),
            });
            i += 1;
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn expr(&mut self) -> Result<Q, CalcError> {
        let mut v = self.term()?;
        while let Some(Tok::Op(o @ ('+' | '-'))) = self.peek().cloned() {
            self.pos += 1;
            let r = self.term()?;
            v = if o == '+' { v.add(r)? } else { v.add(r.neg()?)? };
        }
        Ok(v)
    }
    fn term(&mut self) -> Result<Q, CalcError> {
        let mut v = self.unary()?;
        while let Some(Tok::Op(o @ ('*' | '/' | '%'))) = self.peek().cloned() {
            self.pos += 1;
            let r = self.unary()?;
            v = match o {
                '*' => v.mul(r)?,
                '/' => v.div(r)?,
                _ => v.rem(r)?,
            };
        }
        Ok(v)
    }
    fn unary(&mut self) -> Result<Q, CalcError> {
        if let Some(Tok::Op('-')) = self.peek() {
            self.pos += 1;
            return self.unary()?.neg();
        }
        if let Some(Tok::Op('+')) = self.peek() {
            self.pos += 1;
        }
        self.power()
    }
    fn power(&mut self) -> Result<Q, CalcError> {
        let base = self.atom()?;
        if let Some(Tok::Op('^')) = self.peek() {
            self.pos += 1;
            let e = self.unary()?; // right-associative
            return base.pow(e);
        }
        Ok(base)
    }
    fn atom(&mut self) -> Result<Q, CalcError> {
        match self.peek().cloned() {
            Some(Tok::Num(q)) => {
                self.pos += 1;
                Ok(q)
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let v = self.expr()?;
                if self.peek() != Some(&Tok::RParen) {
                    return Err(CalcError::Syntax);
                }
                self.pos += 1;
                Ok(v)
            }
            _ => Err(CalcError::Syntax),
        }
    }
}

pub fn evaluate(expr: &str) -> Result<Q, CalcError> {
    if expr.chars().count() > 200 {
        return Err(CalcError::TooLong);
    }
    let toks = lex(expr)?;
    let mut p = Parser { toks, pos: 0 };
    let v = p.expr()?;
    if p.pos != p.toks.len() {
        return Err(CalcError::Syntax);
    }
    Ok(v)
}

/// Polish operator words → symbols. Longer phrases first.
const WORDS: &[(&str, &str)] = &[
    ("podzielone przez", "/"), ("podzielić przez", "/"), ("dzielone przez", "/"), ("przez", "/"),
    ("pomnożone przez", "*"), ("pomnożyć przez", "*"), ("razy", "*"), ("do potęgi", "^"),
    ("plus", "+"), ("dodać", "+"), ("minus", "-"), ("odjąć", "-"), ("modulo", "%"),
];

fn is_expr_char(c: char) -> bool {
    c.is_ascii_digit() || " .,()+-−–*×·x/÷:^%".contains(c)
}

/// Arithmetic found in free text, each with its exact value: [(expression, result)].
pub fn find_calculations(text: &str) -> Vec<(String, Q)> {
    let mut t = format!(" {} ", text.to_lowercase());
    for (w, sym) in WORDS {
        // only between numbers / parentheses: "12 razy 13", not "razy" in an ordinary sentence
        let pat = format!(" {w} ");
        while let Some(i) = t.find(&pat) {
            let before = t[..i].trim_end().chars().last();
            let after = t[i + pat.len()..].trim_start().chars().next();
            let ok = before.is_some_and(|c| c.is_ascii_digit() || c == ')')
                && after.is_some_and(|c| c.is_ascii_digit() || c == '(' || c == '-');
            if !ok {
                break;
            }
            t.replace_range(i..i + pat.len(), &format!(" {sym} "));
        }
    }
    let chars: Vec<char> = t.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !(chars[i].is_ascii_digit() || chars[i] == '(') {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && is_expr_char(chars[i]) {
            // 'x' counts as multiplication only between numbers ("12 x 3"), not inside words
            if chars[i] == 'x' {
                let prev = chars[..i].iter().rev().find(|c| !c.is_whitespace());
                let next = chars[i + 1..].iter().find(|c| !c.is_whitespace());
                if !(prev.is_some_and(|c| c.is_ascii_digit() || *c == ')')
                    && next.is_some_and(|c| c.is_ascii_digit() || *c == '('))
                {
                    break;
                }
            }
            i += 1;
        }
        let raw: String = chars[start..i].iter().collect();
        let expr = raw.trim().trim_end_matches(|c: char| " .,=:".contains(c)).trim().to_string();
        let has_op = expr.chars().enumerate().any(|(k, c)| k > 0 && "+-−–*×·x/÷^%:".contains(c));
        let year_range = {
            let parts: Vec<&str> = expr.split(['-', '–']).collect();
            parts.len() == 2 && !expr.contains(' ') && parts.iter().all(|p| (3..=4).contains(&p.len()) && p.chars().all(|c| c.is_ascii_digit()))
        };
        if has_op && !year_range {
            if let Ok(v) = evaluate(&expr) {
                out.push((expr.split_whitespace().collect::<Vec<_>>().join(" "), v));
            }
        }
    }
    out
}

/// True when the message is essentially only arithmetic ("ile to 17*23?", "5323 × 3242").
pub fn is_pure_calculation(text: &str) -> bool {
    let calcs = find_calculations(text);
    if calcs.is_empty() {
        return false;
    }
    let mut rest = text.to_lowercase();
    for (w, _) in WORDS {
        rest = rest.replace(w, " ");
    }
    for filler in ["ile to", "ile jest", "ile wynosi", "policz", "oblicz", "wynik", "równa się", "jest równe", "ile",
                   "to", "jest", "wynosi", "proszę", "what is", "calculate"] {
        rest = rest.replace(filler, " ");
    }
    rest.chars().filter(|c| c.is_alphabetic()).count() <= 3
}

/// Step-by-step explanation of a calculation with an independent check (the inverse operation).
/// For a binary operation on integers the steps are worked out; otherwise the exact evaluation is described.
pub fn explain(expr: &str) -> Vec<String> {
    let Ok(value) = evaluate(expr) else { return vec![] };
    let toks = lex(expr).unwrap_or_default();
    if let [Tok::Num(a), Tok::Op(op), Tok::Num(b)] = toks.as_slice() {
        if a.d == 1 && b.d == 1 {
            let (a, b) = (a.n, b.n);
            match op {
                '*' => {
                    // split the second factor by place value: 15 × 12 = 15 × 10 + 15 × 2
                    let ds: Vec<i128> = b.abs().to_string().chars().map(|d| d as i128 - 48).collect();
                    let n = ds.len();
                    let places: Vec<i128> = ds.iter().enumerate()
                        .map(|(i, d)| d * 10i128.pow((n - 1 - i) as u32)).filter(|p| *p != 0).collect();
                    let parts: Vec<String> = places.iter().map(|p| format!("{a} × {p}")).collect();
                    let vals: Vec<String> = places.iter().map(|p| (a * p).to_string()).collect();
                    let mut steps = vec![format!("rozkładam drugi czynnik według rzędów: {a} × {b} = {}", parts.join(" + "))];
                    if parts.len() > 1 {
                        steps.push(format!("= {} = {value}", vals.join(" + ")));
                    }
                    if b != 0 {
                        steps.push(format!("sprawdzenie odwrotnym działaniem: {value} ÷ {b} = {}", value.div(Q::int(b)).map(|q| q.to_string()).unwrap_or_default()));
                    }
                    return steps;
                }
                '+' => return vec![format!("{a} + {b} = {value}"), format!("sprawdzenie: {value} − {b} = {}", value.n - b)],
                '-' => return vec![format!("{a} − {b} = {value}"), format!("sprawdzenie: {value} + {b} = {}", value.n + b)],
                '/' => return vec![format!("{a} ÷ {b} = {value}"),
                                   format!("sprawdzenie: {value} × {b} = {}", value.mul(Q::int(b)).map(|q| q.to_string()).unwrap_or_default())],
                _ => {}
            }
        }
    }
    vec![format!("{expr} = {value}: wyrażenie obliczone dokładnie (kolejność działań, ułamki zwykłe bez zaokrągleń)")]
}

#[cfg(test)]
mod tests {
    #[test]
    fn explanation_with_check() {
        let e = super::explain("15 × 12");
        assert_eq!(e[0], "rozkładam drugi czynnik według rzędów: 15 × 12 = 15 × 10 + 15 × 2");
        assert_eq!(e[1], "= 150 + 30 = 180");
        assert_eq!(e[2], "sprawdzenie odwrotnym działaniem: 180 ÷ 12 = 15");
    }

    use super::*;

    fn calc(s: &str) -> String {
        evaluate(s).map(|q| q.to_string()).unwrap_or_else(|e| format!("{e:?}"))
    }

    #[test]
    fn arithmetic() {
        assert_eq!(calc("5323 × 3242"), "17257166");
        assert_eq!(calc("15 × 12"), "180");
        assert_eq!(calc("2+2*2"), "6");
        assert_eq!(calc("(3+4)*2"), "14");
        assert_eq!(calc("2^10 + 5"), "1029");
        assert_eq!(calc("2**3**2"), "512"); // right-associative
        assert_eq!(calc("7 / 2"), "3.5 (= 7/2)");
        assert_eq!(calc("1/3"), "0.3333333333 (= 1/3)");
        assert_eq!(calc("10 ÷ 4"), "2.5 (= 5/2)");
        assert_eq!(calc("0,1 + 0,2"), "0.3 (= 3/10)"); // exact, unlike floating point
        assert_eq!(calc("-3 + 5"), "2");
        assert_eq!(calc("17 % 5"), "2");
    }

    #[test]
    fn errors_are_safe() {
        assert_eq!(evaluate("1/0"), Err(CalcError::DivisionByZero));
        assert_eq!(evaluate("9^9^9"), Err(CalcError::Overflow));
        assert_eq!(evaluate("abc"), Err(CalcError::Syntax));
        assert_eq!(evaluate("(1+2"), Err(CalcError::Syntax));
        assert_eq!(evaluate("99999999999999999999999999999999999999999"), Err(CalcError::Overflow));
    }

    #[test]
    fn finds_arithmetic_in_text() {
        let f = |s: &str| find_calculations(s).into_iter().map(|(e, v)| format!("{e} = {v}")).collect::<Vec<_>>();
        assert_eq!(f("Ile to 15 × 12?"), vec!["15 × 12 = 180"]);
        assert_eq!(f("ile to 12 razy 13"), vec!["12 * 13 = 156"]);
        assert_eq!(f("7 podzielić przez 2"), vec!["7 / 2 = 3.5 (= 7/2)"]);
        assert_eq!(f("policz 3 x 4"), vec!["3 x 4 = 12"]);
        assert!(f("Wojna trwała 1939-1945").is_empty());
        assert!(f("W 1410 roku").is_empty());
        assert!(f("Mam 3 pudełka i 2 klucze").is_empty());
        assert_eq!(f("1000 - 357 ="), vec!["1000 - 357 = 643"]);
    }

    #[test]
    fn pure_calculation() {
        assert!(is_pure_calculation("Ile to 15 × 12?"));
        assert!(is_pure_calculation("5323 × 3242"));
        assert!(is_pure_calculation("policz 2^10 + 5"));
        assert!(!is_pure_calculation("Ile lat miał Kopernik w 1500 - 1473?"));
    }
}
