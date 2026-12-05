//! Codes for the ids of test records, in the text order of the ids, as the
//! engine takes them.
//!
//! Included by `#[path = "common/codes.rs"] mod codes;`.

#![allow(
    dead_code,
    reason = "each test binary uses only part of the shared module"
)]

/// The code of an id of at most four bytes: its bytes as a big-endian
/// integer, padded with zeros. Codes order as the ids do under `str::cmp`.
///
/// # Panics
///
/// For an id longer than four bytes; code those with [`Labels`] or
/// [`number`].
pub fn code(label: &str) -> u32 {
    let bytes = label.as_bytes();
    assert!(
        bytes.len() <= 4,
        "the id {label:?} is longer than four bytes"
    );
    let mut word = [0_u8; 4];
    word[..bytes.len()].copy_from_slice(bytes);
    u32::from_be_bytes(word)
}

/// The id of a code that [`code`] made.
pub fn label(code: u32) -> String {
    let bytes = code.to_be_bytes();
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(4);
    String::from_utf8(bytes[..len].to_vec()).expect("a code of an id")
}

/// The code of the id `n.to_string()`, a number of at most nine digits:
/// the digits plus one in base 11, padded with zeros to nine places, so
/// that codes order as the decimal texts do, `"10"` before `"9"`.
pub fn number(n: usize) -> u32 {
    let digits = n.to_string();
    assert!(digits.len() <= 9, "{n} has more than nine digits");
    let mut code = 0_u32;
    for place in 0..9 {
        let digit = digits
            .as_bytes()
            .get(place)
            .map_or(0, |&b| u32::from(b - b'0') + 1);
        code = code * 11 + digit;
    }
    code
}

/// The number whose id [`number`] coded.
pub fn unnumber(code: u32) -> usize {
    let mut places = [0_u32; 9];
    let mut rest = code;
    for place in (0..9).rev() {
        places[place] = rest % 11;
        rest /= 11;
    }
    places
        .iter()
        .take_while(|&&digit| digit > 0)
        .fold(0, |n, &digit| n * 10 + (digit - 1) as usize)
}

/// The code of a generated id `{prefix}{n}`: the prefix byte in the high
/// eight bits and `n` below, so the ids of one prefix order by `n`.
pub fn numbered(prefix: u8, n: usize) -> u32 {
    let n = u32::try_from(n).ok().filter(|&n| n < 1 << 24);
    (u32::from(prefix) << 24) | n.expect("a number below 2^24")
}

/// Ids of any length, coded by their position in text order.
pub struct Labels {
    sorted: Vec<String>,
}

impl Labels {
    /// The distinct ids among `labels`.
    pub fn new<I, S>(labels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut sorted: Vec<String> = labels.into_iter().map(Into::into).collect();
        sorted.sort_unstable();
        sorted.dedup();
        Self { sorted }
    }

    /// The code of `label`.
    ///
    /// # Panics
    ///
    /// For an id that is not among the ids.
    pub fn code(&self, label: &str) -> u32 {
        let position = self
            .sorted
            .binary_search_by(|known| known.as_str().cmp(label))
            .unwrap_or_else(|_| panic!("the id {label:?} is not among the ids"));
        u32::try_from(position).expect("fewer than 2^32 ids")
    }

    /// The id of `code`.
    pub fn label(&self, code: u32) -> &str {
        &self.sorted[code as usize]
    }

    /// The ids in text order.
    pub fn sorted(&self) -> &[String] {
        &self.sorted
    }
}

#[test]
fn codes_follow_the_text_order() {
    let mut ids: Vec<usize> = (1..2_000).collect();
    ids.sort_by_key(ToString::to_string);
    let codes: Vec<u32> = ids.iter().map(|&n| number(n)).collect();
    assert!(codes.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(ids.iter().all(|&n| unnumber(number(n)) == n));
    assert!(code("a") < code("a1") && code("a1") < code("b"));
    assert_eq!(label(code("c2")), "c2");
}
