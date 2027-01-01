//! The specifications of the workspace, read from the crates' sources, for
//! the guards that must miss none.

use std::collections::BTreeSet;
use std::path::Path;

/// The names of the public specifications of every crate.
pub fn written_specifications() -> BTreeSet<String> {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut found = BTreeSet::new();
    for entry in std::fs::read_dir(&crates).expect("the crates folder") {
        let dir = entry.expect("a folder entry").path();
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
        // core's only specifications are the examples of its documentation.
        if !name.starts_with("epistat-") || name == "epistat-core" {
            continue;
        }
        collect_specifications(&dir.join("src"), &mut found);
    }
    found
}

/// The names of the public specifications written under `dir`: by `spec!`
/// or `panel_spec!`, or by hand with `impl Specification for`. Comment
/// lines are skipped, so documentation examples do not count.
fn collect_specifications(dir: &Path, found: &mut BTreeSet<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries {
        let path = entry.expect("a folder entry").path();
        if path.is_dir() {
            collect_specifications(&path, found);
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let source = std::fs::read_to_string(&path).expect("a source file");
        let code: Vec<&str> = source
            .lines()
            .map(str::trim_start)
            .filter(|line| !line.starts_with("//"))
            .collect();
        let mut in_spec = false;
        for line in &code {
            if line.contains("spec! {") && !line.contains("macro_rules!") {
                in_spec = true;
            }
            if in_spec && let Some(rest) = line.strip_prefix("pub struct ") {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                // A macro's `pub struct $name` gives no name.
                if !name.is_empty() {
                    found.insert(name);
                }
                in_spec = false;
            }
            if in_spec && line.starts_with("pub(") {
                in_spec = false;
            }
            if let Some(at) = line.find("Specification for ") {
                let rest = &line[at + "Specification for ".len()..];
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() && !name.starts_with('$') {
                    found.insert(name);
                }
            }
        }
    }
}
