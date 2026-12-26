//! The codes a rule holds for, written as a code list prints them.

use std::fmt::Display;

/// The members of `domain` for which `holds`, as text: the first and last of
/// each run of neighbours joined by a hyphen, runs separated by `", "`.
///
/// `domain` is every code there is, in order, so a run stands for the codes of
/// the domain between its ends and no others.
///
/// ```
/// use epistat_register::codes::runs_text;
///
/// let groups = [10, 15, 20, 30, 35, 40];
/// assert_eq!(runs_text(&groups, |g| (20..=39).contains(g) || *g == 10), "10, 20-35");
/// ```
pub fn runs_text<T: Display>(domain: &[T], holds: impl Fn(&T) -> bool) -> String {
    let mut runs: Vec<(&T, &T)> = Vec::new();
    let mut open = false;
    for code in domain {
        let held = holds(code);
        match runs.last_mut() {
            Some(run) if held && open => run.1 = code,
            _ if held => runs.push((code, code)),
            _ => {}
        }
        open = held;
    }
    let texts: Vec<String> = runs
        .iter()
        .map(|(first, last)| {
            let (first, last) = (first.to_string(), last.to_string());
            if first == last {
                first
            } else {
                format!("{first}-{last}")
            }
        })
        .collect();
    texts.join(", ")
}

/// The ICD-10 codes for which `holds`, as text such as
/// `"G31.0, G31.8-G31.9, G37"`.
///
/// `holds` is asked about every category (a letter and two digits, `G31`) and
/// every subcategory (with a third digit, `G310`). A category is written alone
/// where the rule holds for it and its ten subcategories, otherwise the
/// subcategories are written, and one that is only met without a fourth
/// character is written `G31 (no fourth character)`.
///
/// ```
/// use epistat_register::codes::icd10_text;
///
/// assert_eq!(icd10_text(|code| code.starts_with("G80")), "G80");
/// assert_eq!(icd10_text(|code| code == "G800" || code == "G801"), "G80.0-G80.1");
/// ```
pub fn icd10_text(holds: impl Fn(&str) -> bool) -> String {
    let digits: Vec<u8> = (0..10).collect();
    let mut items: Vec<String> = Vec::new();
    for letter in 'A'..='Z' {
        let categories: Vec<String> = (0..100).map(|n| format!("{letter}{n:02}")).collect();
        let sub = |category: &str, digit: u8| holds(&format!("{category}{digit}"));
        let whole: Vec<bool> = categories
            .iter()
            .map(|c| holds(c) && digits.iter().all(|&d| sub(c, d)))
            .collect();
        let mut at = 0;
        while at < 100 {
            let category = &categories[at];
            if whole[at] {
                let run = whole[at..].iter().take_while(|&&w| w).count();
                items.push(runs_text(&categories[at..at + run], |_| true));
                at += run;
                continue;
            }
            if holds(category) {
                items.push(format!("{category} (no fourth character)"));
            }
            let subcodes: Vec<String> = digits.iter().map(|d| format!("{category}.{d}")).collect();
            let some = runs_text(&subcodes, |code| holds(&code.replace('.', "")));
            if !some.is_empty() {
                items.push(some);
            }
            at += 1;
        }
    }
    items.join(", ")
}
