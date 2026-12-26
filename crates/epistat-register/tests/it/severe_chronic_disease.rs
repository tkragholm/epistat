//! The list of severe chronic disease as data against the predicate it
//! replaces, over every code.

use epistat_register::phenotype::severe_chronic_disease::{category_of, condition_of};

/// Letter and digits, three to six characters, as the registers may write them.
#[test]
fn the_list_and_the_predicate_agree_on_every_code() {
    let mut asked = 0_u64;
    let mut on_list = 0_u64;
    let mut differ = Vec::new();
    let mut ask = |code: &str| {
        let old = category_of(code);
        asked += 1;
        on_list += u64::from(old.is_some());
        if condition_of(code).map(|condition| condition.category) != old {
            differ.push(code.to_owned());
        }
    };
    for letter in 'A'..='Z' {
        for (digits, codes) in [(2_usize, 100_u32), (3, 1_000), (4, 10_000), (5, 100_000)] {
            for number in 0..codes {
                let code = format!("{letter}{number:0digits$}");
                ask(&code);
                ask(&format!("D{code}"));
                ask(&code.to_lowercase());
                ask(&format!("d{}", code.to_lowercase()));
                ask(&format!("  D{code} "));
                ask(&format!("{} {}", &code[..2], &code[2..]));
                ask(&format!("D{}.{}", &code[..3], &code[3..]));
            }
        }
    }
    println!("{asked} codes as written, {on_list} on the list");
    assert!(
        differ.is_empty(),
        "{} differ: {:?}",
        differ.len(),
        &differ[..differ.len().min(50)]
    );
}

/// Every string of up to four letters and digits: a code is classified by its
/// first four characters, so these are all there are.
#[test]
fn the_list_and_the_predicate_agree_on_every_string_of_four() {
    const ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut texts = vec![String::new()];
    let mut from = 0;
    let mut asked = 0_u64;
    let mut differ = Vec::new();
    for length in 0..=4 {
        let to = texts.len();
        for at in from..to {
            for prefix in ["", "D"] {
                let code = format!("{prefix}{}", texts[at]);
                if condition_of(&code).map(|condition| condition.category) != category_of(&code) {
                    differ.push(code);
                }
                asked += 1;
            }
            if length < 4 {
                for &next in ALPHABET {
                    let text = format!("{}{}", texts[at], char::from(next));
                    texts.push(text);
                }
            }
        }
        from = to;
    }
    println!("{asked} strings");
    assert!(
        differ.is_empty(),
        "{} differ: {:?}",
        differ.len(),
        &differ[..differ.len().min(100)]
    );
}
