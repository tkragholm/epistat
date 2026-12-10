use std::fs::OpenOptions;
use std::io::Write;

use crate::Fingerprint;

/// Whether the recorded constants apply to this target, x86_64.
///
/// The constants were recorded on x86_64 with AVX2 and FMA. The maths is the
/// same on every target, as it goes through `epistat-kernels`, but on aarch64 a
/// result that passes through faer's matrix kernels may differ in the last
/// bits, so tests assert their constants only where this is true.
pub const RECORDED_PLATFORM: bool = cfg!(target_arch = "x86_64");

/// Appends one line, `<crate>/<test-file>/<case> <hex hash>`, to the file named
/// by the environment variable `EPISTAT_HASH_OUT`, and does nothing when the
/// variable is not set.
///
/// Whitespace in `case` becomes `_`, so that a line is a name and a hash.
///
/// The crate is read from `CARGO_PKG_NAME`. The test file is the name of the
/// running test binary, except in a test target `tests/NAME/main.rs` whose
/// modules are the crate's test files, where it is the name of the caller's
/// module file under `tests/NAME/`. So the same call in the same test gives the
/// same line on every platform, and a test file keeps its lines when it moves
/// between a target of its own and a module of a shared target. Each line is written with one append, so tests that
/// run on several threads, or several binaries in turn, can share the file.
/// `scripts/hashes.sh` sorts the lines and writes them to a file, so that the
/// hashes of two commits can be compared with `diff` on a target where the
/// recorded constants are not asserted.
///
/// # Panics
///
/// Panics if the variable is set and the file cannot be opened or written.
#[track_caller]
pub fn hash_out(case: &str, hash: u64) {
    let Some(path) = std::env::var_os("EPISTAT_HASH_OUT") else {
        return;
    };
    let package = std::env::var("CARGO_PKG_NAME").unwrap_or_else(|_| "unknown".into());
    let case = case.replace(char::is_whitespace, "_");
    let file = test_file(&binary_name(), std::panic::Location::caller().file());
    let line = format!("{package}/{file}/{case} {hash:016x}\n");
    OpenOptions::new()
        .append(true)
        .create(true)
        .open(&path)
        .and_then(|mut file| file.write_all(line.as_bytes()))
        .unwrap_or_else(|e| panic!("cannot append to EPISTAT_HASH_OUT {}: {e}", path.display()));
}

/// [`hash_out`] of the digest of `words` and their count, for a case recorded
/// as a list of integers.
#[track_caller]
pub fn hash_out_words(case: &str, words: &[u64]) {
    let hash = words
        .iter()
        .fold(Fingerprint::new().u64(words.len() as u64), |h, &w| h.u64(w));
    hash_out(case, hash.finish());
}

/// The test file of a line written from `caller`, a source path as the
/// compiler gives it, in the test binary `binary`: the first path component
/// after `tests/<binary>/`, without `.rs`, where the caller lies under that
/// folder, and otherwise the binary's name.
fn test_file(binary: &str, caller: &str) -> String {
    let parts: Vec<&str> = caller.split(['/', '\\']).collect();
    parts
        .windows(3)
        .find(|w| w[0] == "tests" && w[1] == binary)
        .map_or_else(
            || binary.to_string(),
            |w| w[2].strip_suffix(".rs").unwrap_or(w[2]).to_string(),
        )
}

/// The name of the running test binary without the hash cargo appends.
fn binary_name() -> String {
    let exe = std::env::current_exe().ok();
    let stem = exe
        .as_ref()
        .and_then(|path| path.file_stem())
        .map_or_else(|| "unknown".into(), |s| s.to_string_lossy().into_owned());
    match stem.rsplit_once('-') {
        Some((name, suffix))
            if suffix.len() == 16 && suffix.bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            name.to_string()
        }
        _ => stem,
    }
}

#[cfg(test)]
mod tests {
    use super::test_file;

    #[test]
    fn a_module_of_a_shared_target_names_its_own_file() {
        let file = |caller| test_file("it", caller);
        assert_eq!(
            file("crates/epistat-glm/tests/it/golden_af.rs"),
            "golden_af"
        );
        assert_eq!(file("tests/it/golden_af.rs"), "golden_af");
        assert_eq!(file("crates\\x\\tests\\it\\golden_af.rs"), "golden_af");
        assert_eq!(file("crates/x/tests/it/sim/mod.rs"), "sim");
    }

    #[test]
    fn a_target_of_its_own_and_a_library_name_the_binary() {
        assert_eq!(
            test_file("study_path", "crates/x/tests/study_path.rs"),
            "study_path"
        );
        assert_eq!(
            test_file("epistat_x", "crates/x/src/tests/fingerprint.rs"),
            "epistat_x"
        );
        assert_eq!(test_file("it", "crates/x/src/it/a.rs"), "it");
    }
}
