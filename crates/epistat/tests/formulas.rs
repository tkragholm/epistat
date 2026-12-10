//! The guard of the formulas in the documentation.
//!
//! Every formula in rustdoc is LaTeX, `$...$` inline and `$$...$$` on its own
//! lines, which docs.rs renders with KaTeX (each crate's `katex-header.html`).
//! This test reads the doc comments (`///` and `//!`) of every crate's
//! sources and fails on
//!
//! - a formula outside `$`: a mathematical Unicode character (Greek letters,
//!   operators, arrows, super- and subscripts, combining accents) in prose, in
//!   a `text` block or in an inline code span, or the ASCII forms `sum_i`,
//!   `beta_hat`, `x_i`, `x^2`, `sqrt(..)`, `S(t)`, `E[..]`, `<=` and
//!   `a = b` in prose, and the first five of them in a `text` block and in a
//!   code span that does not read as Rust or R code;
//! - a `$` without its pair, which KaTeX would join with the next one;
//! - a character inside the math that Markdown changes before KaTeX sees it:
//!   `*` and an `_` after punctuation start emphasis, a backslash before
//!   punctuation is an escape (`\,` reaches KaTeX as `,`), quotes and dashes
//!   become typographic ones, `~` strikes through, `<` opens an HTML tag, and
//!   a line of a `$$` block that starts with `- ` or `> ` is a list or a quote.
//!
//! Prose words ("less than", "the sum over") are fine. Rust code blocks are
//! not read.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

/// One problem, at a line of a source file.
pub(crate) struct Finding {
    file: PathBuf,
    line: usize,
    rule: &'static str,
    text: String,
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}: {}: {}",
            self.file.display(),
            self.line,
            self.rule,
            self.text.trim()
        )
    }
}

#[test]
fn formulas_are_latex() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    // Outside the workspace (a packaged crate) the other crates are absent.
    if !root.join("epistat-core").join("src").is_dir() {
        return;
    }
    let crates = crate_dirs(&root);
    assert!(
        crates.len() >= 20,
        "found only {} crates under {}",
        crates.len(),
        root.display()
    );
    let findings: Vec<Finding> = crates.iter().flat_map(|c| check_crate(c)).collect();
    let shown: Vec<String> = findings.iter().take(200).map(ToString::to_string).collect();
    assert!(
        findings.is_empty(),
        "{} formulas outside LaTeX or unsafe inside it (the first 200):\n{}",
        findings.len(),
        shown.join("\n")
    );
}

/// The crate directories of the workspace, `crates/epistat*`, in name order.
pub(crate) fn crate_dirs(root: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(root)
        .expect("the crates directory")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.join("src").is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("epistat"))
        })
        .collect();
    dirs.sort();
    dirs
}

/// Every finding in the `src` tree of one crate.
pub(crate) fn check_crate(dir: &Path) -> Vec<Finding> {
    let mut files = Vec::new();
    rust_files(&dir.join("src"), &mut files);
    let mut findings = Vec::new();
    for file in files {
        let source = fs::read_to_string(&file).expect("a readable source file");
        for block in doc_blocks(&source) {
            check_block(&file, &block, &mut findings);
        }
    }
    findings
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .expect("a source directory")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// A run of doc comment lines of one kind: line numbers from 1 and the text
/// after the marker and its one space.
type Block = Vec<(usize, String)>;

fn doc_blocks(source: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut block: Block = Vec::new();
    let mut kind = "";
    for (index, raw) in source.lines().enumerate() {
        let line = raw.trim_start();
        let (this, body) = if line.starts_with("///") && !line.starts_with("////") {
            ("///", &line[3..])
        } else if let Some(body) = line.strip_prefix("//!") {
            ("//!", body)
        } else {
            ("", "")
        };
        if this.is_empty() || this != kind {
            if !block.is_empty() {
                blocks.push(std::mem::take(&mut block));
            }
            kind = this;
        }
        if !this.is_empty() {
            block.push((index + 1, body.strip_prefix(' ').unwrap_or(body).to_owned()));
        }
    }
    if !block.is_empty() {
        blocks.push(block);
    }
    blocks
}

/// The parts of a block: Markdown prose, and the lines of `text` blocks.
/// Other code blocks (Rust, R, Python) are dropped.
fn check_block(file: &Path, block: &Block, findings: &mut Vec<Finding>) {
    let mut prose: Block = Vec::new();
    let mut fence: Option<(char, bool)> = None;
    for (line, text) in block {
        let trimmed = text.trim_start();
        let opens = trimmed.starts_with("```") || trimmed.starts_with("~~~");
        match fence {
            Some((marker, _)) if opens && trimmed.starts_with(marker) => fence = None,
            Some((_, true)) => check_plain(file, *line, text, Context::Text, findings),
            Some((_, false)) => {}
            None if opens => {
                let marker = trimmed.chars().next().unwrap_or('`');
                let language = trimmed.trim_start_matches(marker).trim();
                fence = Some((marker, language == "text"));
                check_prose(file, &std::mem::take(&mut prose), findings);
            }
            None => prose.push((*line, text.clone())),
        }
    }
    check_prose(file, &prose, findings);
}

/// Where a piece of text sits, which decides the rules it meets.
#[derive(Clone, Copy, PartialEq)]
enum Context {
    /// Markdown prose outside code and math.
    Prose,
    /// A line of a `text` block.
    Text,
    /// An inline code span.
    Code,
}

/// Splits prose into code spans, math and plain text, and checks each.
fn check_prose(file: &Path, prose: &Block, findings: &mut Vec<Finding>) {
    if prose.is_empty() {
        return;
    }
    let lines: Vec<usize> = prose.iter().map(|(n, _)| *n).collect();
    let joined: Vec<char> = prose
        .iter()
        .map(|(_, t)| t.as_str())
        .collect::<Vec<_>>()
        .join("\n")
        .chars()
        .collect();
    let line_at = |pos: usize| lines[joined[..pos].iter().filter(|&&c| c == '\n').count()];
    let table_row = |pos: usize| {
        let row = joined[..pos].iter().filter(|&&c| c == '\n').count();
        prose[row].1.trim_start().starts_with('|')
    };
    let mut plain: Vec<char> = Vec::with_capacity(joined.len());
    let mut i = 0;
    while i < joined.len() {
        let c = joined[i];
        if c == '`' {
            let run = joined[i..].iter().take_while(|&&c| c == '`').count();
            if let Some(end) = closing_ticks(&joined, i + run, run) {
                let span: String = joined[i + run..end].iter().collect();
                check_plain(file, line_at(i), &span, Context::Code, findings);
                blank(&joined[i..end + run], &mut plain);
                i = end + run;
            } else {
                plain.extend(&joined[i..i + run]);
                i += run;
            }
        } else if c == '$' {
            let display = joined.get(i + 1) == Some(&'$');
            let open = if display { 2 } else { 1 };
            if let Some(end) = closing_dollar(&joined, i + open, display) {
                let math: String = joined[i + open..end].iter().collect();
                check_math(file, line_at(i), &math, table_row(i), findings);
                blank(&joined[i..end + open], &mut plain);
                i = end + open;
            } else {
                findings.push(Finding {
                    file: file.to_owned(),
                    line: line_at(i),
                    rule: "a $ without its pair",
                    text: joined[i..].iter().take(60).collect(),
                });
                plain.extend(&joined[i..i + open]);
                i += open;
            }
        } else {
            plain.push(c);
            i += 1;
        }
    }
    let plain: String = plain.into_iter().collect();
    for (k, text) in plain.split('\n').enumerate() {
        check_plain(file, lines[k], text, Context::Prose, findings);
    }
}

/// Blanks what is an address rather than prose: a link reference
/// definition, a link's destination and a bare URL.
fn without_links(text: &str) -> Vec<char> {
    let mut s: Vec<char> = text.chars().collect();
    let trimmed = text.trim_start();
    if trimmed.starts_with('[') && trimmed.contains("]: ") {
        return Vec::new();
    }
    let mut i = 0;
    while i < s.len() {
        let end = if starts_with(&s, i, "](") {
            s[i..].iter().position(|&c| c == ')').map(|n| i + n)
        } else if starts_with(&s, i, "http://") || starts_with(&s, i, "https://") {
            Some(
                s[i..]
                    .iter()
                    .position(|&c| c.is_whitespace() || c == '>')
                    .map_or(s.len(), |n| i + n)
                    - 1,
            )
        } else {
            None
        };
        if let Some(end) = end {
            for c in &mut s[i..=end] {
                *c = ' ';
            }
            i = end;
        }
        i += 1;
    }
    s
}

/// Spaces for every character but the line breaks, so lines keep their place.
fn blank(chars: &[char], out: &mut Vec<char>) {
    out.extend(chars.iter().map(|&c| if c == '\n' { '\n' } else { ' ' }));
}

/// The start of the backtick run of exactly `run` ticks that closes a span.
fn closing_ticks(text: &[char], from: usize, run: usize) -> Option<usize> {
    let mut j = from;
    while j < text.len() {
        if text[j] == '`' {
            let n = text[j..].iter().take_while(|&&c| c == '`').count();
            if n == run {
                return Some(j);
            }
            j += n;
        } else {
            j += 1;
        }
    }
    None
}

/// The closing delimiter of a math span, braces counted and a backslash
/// skipping the next character, as KaTeX's auto-render finds it.
fn closing_dollar(text: &[char], from: usize, display: bool) -> Option<usize> {
    let mut depth = 0_i32;
    let mut j = from;
    while j < text.len() {
        let c = text[j];
        if depth <= 0 && c == '$' && (!display || text.get(j + 1) == Some(&'$')) {
            return Some(j);
        }
        match c {
            '\\' => j += 1,
            '{' => depth += 1,
            '}' => depth -= 1,
            _ => {}
        }
        j += 1;
    }
    None
}

/// Whether a character is mathematical notation: Greek, combining accents,
/// super- and subscripts, modifier letters, letterlike symbols, arrows,
/// operators, brackets and the Latin-1 signs of arithmetic.
fn is_math_char(c: char) -> bool {
    matches!(c,
        '\u{0300}'..='\u{036F}' | '\u{0370}'..='\u{03FF}' | '\u{2016}' | '\u{2032}'..='\u{2034}'
        | '\u{2070}'..='\u{209F}' | '\u{2100}'..='\u{214F}' | '\u{2190}'..='\u{21FF}'
        | '\u{2200}'..='\u{22FF}' | '\u{2308}'..='\u{230B}' | '\u{27E8}'..='\u{27E9}'
        | '\u{2A00}'..='\u{2AFF}' | '\u{1D400}'..='\u{1D7FF}'
        | '\u{1D2C}'..='\u{1D6A}' | '×' | '÷' | '±' | '·' | '¬' | '¹' | '²' | '³' | '½')
}

const GREEK: &[&str] = &[
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "kappa", "lambda", "mu",
    "nu", "xi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega",
];

const FUNCTIONS: &[&str] = &[
    "sqrt", "exp", "log", "ln", "logit", "expit", "Var", "Cov", "Pr", "argmin", "argmax",
];

/// Whether a code span reads as Rust or R code rather than as a formula.
fn reads_as_code(span: &[char]) -> bool {
    let s: String = span.iter().collect();
    let words = [
        "let ", "mut ", "fn ", "Some(", "None", "Ok(", "Err(", "Vec<", "Option<", "f64", "usize",
    ];
    ["::", "$", "\"", "<-", "|>", ";", "=>", "&", "()"]
        .iter()
        .any(|m| s.contains(m))
        || words.iter().any(|w| s.contains(w))
        || span
            .windows(2)
            .any(|w| w[0] == '.' && (w[1].is_ascii_alphabetic() || w[1] == '_'))
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Whether position `i` starts a word: the character before it is not part
/// of a word or a number.
fn word_start(s: &[char], i: usize) -> bool {
    i == 0 || !(is_word(s[i - 1]) || s[i - 1] == '.')
}

fn starts_with(s: &[char], i: usize, word: &str) -> bool {
    let w: Vec<char> = word.chars().collect();
    s.len() >= i + w.len() && s[i..i + w.len()] == w[..]
}

/// The first ASCII or Unicode formula in a piece of plain text, by rule.
fn formula_rule(s: &[char], context: Context) -> Option<&'static str> {
    if s.iter().any(|&c| is_math_char(c)) {
        return Some("Unicode notation outside $");
    }
    if context == Context::Code && reads_as_code(s) {
        return None;
    }
    let prose = context == Context::Prose;
    for i in 0..s.len() {
        let c = s[i];
        let start = word_start(s, i);
        if start
            && ((starts_with(s, i, "sum_") && subscript(s, i + 4))
                || (starts_with(s, i, "prod_") && subscript(s, i + 5)))
        {
            return Some("sum_ outside $");
        }
        if c == '_' && i > 0 && s[i - 1].is_ascii_alphanumeric() {
            for accent in ["_hat", "_bar", "_tilde", "_star"] {
                let end = i + accent.len();
                if starts_with(s, i, accent) && s.get(end).is_none_or(|&n| !n.is_alphanumeric()) {
                    return Some("_hat outside $");
                }
            }
        }
        if c == '^'
            && i > 0
            && (s[i - 1].is_ascii_alphanumeric() || matches!(s[i - 1], ')' | ']' | '}'))
            && s.get(i + 1)
                .is_some_and(|&n| n.is_ascii_alphanumeric() || matches!(n, '(' | '{' | '-' | '+'))
        {
            return Some("x^2 outside $");
        }
        if start && c.is_ascii_alphabetic() && s.get(i + 1) == Some(&'_') && subscript(s, i + 2) {
            return Some("x_i outside $");
        }
        if start {
            for name in GREEK {
                let end = i + name.len();
                let lower: String = s
                    .iter()
                    .skip(i)
                    .take(name.len())
                    .collect::<String>()
                    .to_lowercase();
                let marked = match s.get(end) {
                    Some('^') => true,
                    Some('_') => subscript(s, end + 1),
                    _ => false,
                };
                if lower == *name && marked {
                    return Some("beta_j outside $");
                }
            }
        }
        if !prose {
            continue;
        }
        for op in ["<=", ">=", "!=", "==", "+/-"] {
            if starts_with(s, i, op) {
                return Some("<= outside $");
            }
        }
        if start {
            for name in FUNCTIONS {
                if starts_with(s, i, name) && s.get(i + name.len()) == Some(&'(') {
                    return Some("sqrt(..) outside $");
                }
            }
            if c.is_ascii_alphabetic() && s.get(i + 1) == Some(&'(') && short_argument(s, i + 2) {
                return Some("S(t) outside $");
            }
            if c == 'E' && s.get(i + 1) == Some(&'[') {
                return Some("E[..] outside $");
            }
            if c.is_ascii_alphabetic() && equation(s, i) {
                return Some("a = b outside $");
            }
        }
        if c == ' '
            && i > 0
            && (s[i - 1].is_ascii_alphanumeric() || s[i - 1] == ')')
            && matches!(s.get(i + 1), Some('*' | '<' | '>'))
            && s.get(i + 2) == Some(&' ')
            && s.get(i + 3)
                .is_some_and(|&n| n.is_ascii_alphanumeric() || n == '(')
        {
            return Some("a < b outside $");
        }
    }
    None
}

/// A subscript after `x_`: `{`, or one to three letters or digits ending
/// the word, other than two or three capitals (a register variable such as
/// `C_ADIAG`'s parts).
fn subscript(s: &[char], from: usize) -> bool {
    if s.get(from) == Some(&'{') {
        return true;
    }
    let rest = &s[from.min(s.len())..];
    let n = rest
        .iter()
        .take_while(|c| c.is_ascii_alphanumeric())
        .count();
    let capitals = n >= 2 && rest[..n].iter().all(char::is_ascii_uppercase);
    (1..=3).contains(&n) && !capitals && s.get(from + n).is_none_or(|&c| !is_word(c))
}

/// One to twelve characters with no space or parenthesis, then `)`.
fn short_argument(s: &[char], from: usize) -> bool {
    let n = s[from.min(s.len())..]
        .iter()
        .take_while(|&&c| !matches!(c, '(' | ')') && !c.is_whitespace())
        .count();
    (1..=12).contains(&n) && s.get(from + n) == Some(&')')
}

/// A name of one to four characters, ` = `, then a value or an expression.
fn equation(s: &[char], from: usize) -> bool {
    let n = s[from..].iter().take_while(|&&c| is_word(c)).count();
    (1..=4).contains(&n)
        && starts_with(s, from + n, " = ")
        && s.get(from + n + 3)
            .is_some_and(|&c| c.is_alphanumeric() || matches!(c, '(' | '-'))
}

fn check_plain(
    file: &Path,
    line: usize,
    text: &str,
    context: Context,
    findings: &mut Vec<Finding>,
) {
    let s: Vec<char> = if context == Context::Code {
        text.chars().collect()
    } else {
        without_links(text)
    };
    if let Some(rule) = formula_rule(&s, context) {
        findings.push(Finding {
            file: file.to_owned(),
            line,
            rule,
            text: text.to_owned(),
        });
    }
}

/// The characters inside `$` that Markdown turns into something else before
/// KaTeX reads the page.
fn math_hazard(m: &[char], table_row: bool) -> Option<&'static str> {
    for i in 0..m.len() {
        let c = m[i];
        let next = m.get(i + 1).copied();
        let rule = match c {
            '*' => Some("* in math (emphasis): \\ast, \\cdot or \\times"),
            '\\' if next.is_some_and(|n| n.is_ascii_punctuation()) => Some(
                "backslash before punctuation in math (a Markdown escape): \\thinspace, \\lbrace, \\Vert",
            ),
            '\'' | '"' => Some("quote in math (made typographic): ^{\\prime}"),
            '~' => Some("~ in math (strikethrough): \\sim"),
            '<' if next
                .is_some_and(|n| n.is_ascii_alphabetic() || matches!(n, '/' | '!' | '?')) =>
            {
                Some("< before a letter in math (an HTML tag): \\lt")
            }
            '_' if i > 0
                && m[i - 1].is_ascii_punctuation()
                && m[i - 1] != '\\'
                && next.is_some_and(|n| !n.is_whitespace()) =>
            {
                Some("_ after punctuation in math (emphasis): write `)_ {i}`")
            }
            '.' if starts_with(m, i, "...") => Some("... in math (an ellipsis): \\dots"),
            '-' if next == Some('-') => Some("-- in math (a dash)"),
            '|' if table_row => Some("| in math in a table row: \\vert or \\mid"),
            '\n' => {
                let rest: String = m[i + 1..].iter().collect();
                let line = rest.split('\n').next().unwrap_or("").trim_start();
                if line.is_empty() && rest.contains('\n') {
                    Some("blank line in math (a new paragraph)")
                } else if ["- ", "+ ", "> ", "# "].iter().any(|p| line.starts_with(p))
                    || line == "-"
                {
                    Some("math line that Markdown reads as a list, quote or heading")
                } else {
                    None
                }
            }
            _ if is_math_char(c) => Some("Unicode in math: use the LaTeX command"),
            _ => None,
        };
        if rule.is_some() {
            return rule;
        }
    }
    None
}

fn check_math(file: &Path, line: usize, math: &str, table_row: bool, findings: &mut Vec<Finding>) {
    let m: Vec<char> = math.chars().collect();
    if let Some(rule) = math_hazard(&m, table_row) {
        findings.push(Finding {
            file: file.to_owned(),
            line,
            rule,
            text: math.to_owned(),
        });
    }
}
