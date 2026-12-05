//! Every type from another epistat crate or from faer that a crate's public
//! signatures name is re-exported by that crate, so a caller needs no second
//! dependency, and no second version of it, to call the crate.
//!
//! The check reads the rustdoc JSON of each crate, which only a nightly
//! rustdoc writes, so it is ignored by default and run by
//! `scripts/reexports.sh`, which writes the JSON and passes its directory in
//! `EPISTAT_RUSTDOC_JSON`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use serde_json::Value;

/// The crates whose types a signature may not leave to the caller.
fn is_foreign_api(crate_name: &str) -> bool {
    crate_name.starts_with("epistat_") || crate_name == "faer"
}

/// Every `{ "path", "id" }` object below `value`: the resolved paths of the
/// types and traits it names.
fn resolved_ids(value: &Value, out: &mut BTreeSet<u64>) {
    match value {
        Value::Object(map) => {
            if let (Some(Value::String(_)), Some(Value::Number(id))) =
                (map.get("path"), map.get("id"))
                && let Some(id) = id.as_u64()
            {
                out.insert(id);
            }
            for v in map.values() {
                resolved_ids(v, out);
            }
        }
        Value::Array(values) => {
            for v in values {
                resolved_ids(v, out);
            }
        }
        _ => {}
    }
}

/// The types and traits of other API crates that `json`'s public items name
/// and that the crate does not re-export, each with one item that names it.
fn missing_reexports(json: &Value) -> BTreeMap<String, String> {
    let index = json["index"].as_object().expect("index");
    let paths = json["paths"].as_object().expect("paths");
    let external = json["external_crates"]
        .as_object()
        .expect("external_crates");
    let reexported: BTreeSet<u64> = index
        .values()
        .filter(|item| item["visibility"] == "public")
        .filter_map(|item| item["inner"]["use"]["id"].as_u64())
        .collect();
    let mut missing = BTreeMap::new();
    for item in index.values() {
        if item["crate_id"] != 0 || item["deprecation"] != Value::Null {
            continue;
        }
        let inner = &item["inner"];
        let named = [
            "function",
            "struct_field",
            "type_alias",
            "constant",
            "assoc_const",
            "assoc_type",
        ];
        if !named.iter().any(|kind| inner.get(kind).is_some()) {
            continue;
        }
        let mut ids = BTreeSet::new();
        resolved_ids(inner, &mut ids);
        for id in ids {
            let Some(path) = paths.get(&id.to_string()) else {
                continue;
            };
            let crate_id = path["crate_id"].to_string();
            if crate_id == "0" {
                continue;
            }
            let crate_name = external[&crate_id]["name"].as_str().unwrap_or_default();
            if !is_foreign_api(crate_name) || reexported.contains(&id) {
                continue;
            }
            let full: Vec<&str> = path["path"]
                .as_array()
                .expect("path")
                .iter()
                .filter_map(Value::as_str)
                .collect();
            let user = format!(
                "{} ({})",
                item["name"].as_str().unwrap_or("?"),
                item["span"]["filename"].as_str().unwrap_or("?")
            );
            missing.entry(full.join("::")).or_insert(user);
        }
    }
    missing
}

#[test]
#[ignore = "needs the rustdoc JSON that scripts/reexports.sh writes with a nightly rustdoc"]
fn public_signatures_name_only_reexported_types() {
    let dir = std::env::var("EPISTAT_RUSTDOC_JSON").expect("EPISTAT_RUSTDOC_JSON");
    let crates = std::env::var("EPISTAT_REEXPORT_CRATES").expect("EPISTAT_REEXPORT_CRATES");
    let mut report = String::new();
    for name in crates.split_whitespace() {
        let file = Path::new(&dir).join(format!("{}.json", name.replace('-', "_")));
        let text =
            std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let json: Value = serde_json::from_str(&text).expect("rustdoc JSON");
        for (path, user) in missing_reexports(&json) {
            writeln!(report, "{name}: {path}, named by {user}").expect("a String takes the line");
        }
    }
    assert!(report.is_empty(), "types to re-export:\n{report}");
}
