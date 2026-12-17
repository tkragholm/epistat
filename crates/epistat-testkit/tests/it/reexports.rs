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

/// The rustdoc JSON of the crates, by crate name.
type Docs = BTreeMap<String, Value>;

/// The path at which the item `id` is defined, with the name of its crate.
fn definition(json: &Value, id: u64) -> Option<(String, String)> {
    let path = &json["paths"][id.to_string()];
    let full: Vec<&str> = path["path"]
        .as_array()?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    Some(((*full.first()?).to_owned(), full.join("::")))
}

/// Adds the definition paths of everything that the module at `module` of the
/// crate `name` exports, its public submodules and its own re-exports included.
fn exported_by_module(
    docs: &Docs,
    name: &str,
    module: &str,
    seen: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    if !seen.insert(module.to_owned()) {
        return;
    }
    let Some(json) = docs.get(name) else { return };
    let index = json["index"].as_object().expect("index");
    let Some(items) = index
        .iter()
        .filter(|(_, item)| item["inner"].get("module").is_some())
        .find(|(id, _)| {
            id.parse()
                .ok()
                .and_then(|id| definition(json, id))
                .is_some_and(|(_, path)| path == module)
        })
        .and_then(|(_, item)| item["inner"]["module"]["items"].as_array())
    else {
        return;
    };
    for id in items.iter().filter_map(Value::as_u64) {
        let item = &index[&id.to_string()];
        if item["visibility"] != "public" {
            continue;
        }
        let target = item["inner"]["use"]["id"].as_u64().unwrap_or(id);
        exported_item(docs, json, target, seen, out);
    }
}

/// Adds the item `id` of `json`, and what it exports if it is a module.
fn exported_item(
    docs: &Docs,
    json: &Value,
    id: u64,
    seen: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let Some((name, path)) = definition(json, id) else {
        return;
    };
    if json["paths"][id.to_string()]["kind"] == "module" {
        exported_by_module(docs, &name, &path, seen, out);
    } else {
        out.insert(path);
    }
}

/// The types and traits of other API crates that the public items of the crate
/// `name` use and that the crate does not re-export, each with one item that
/// names it. A re-export of a module, as `pub use epistat_core::prelude::*` or
/// `pub use epistat_glm as glm`, counts for everything the module exports.
fn missing_reexports(docs: &Docs, name: &str) -> BTreeMap<String, String> {
    let json = &docs[name];
    let index = json["index"].as_object().expect("index");
    let paths = json["paths"].as_object().expect("paths");
    let external = json["external_crates"]
        .as_object()
        .expect("external_crates");
    let mut seen = BTreeSet::new();
    let mut reexported = BTreeSet::new();
    for item in index.values() {
        if item["visibility"] == "public"
            && let Some(id) = item["inner"]["use"]["id"].as_u64()
        {
            exported_item(docs, json, id, &mut seen, &mut reexported);
        }
    }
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
            if !is_foreign_api(crate_name) {
                continue;
            }
            let Some((_, full)) = definition(json, id) else {
                continue;
            };
            if reexported.contains(&full) {
                continue;
            }
            let user = format!(
                "{} ({})",
                item["name"].as_str().unwrap_or("?"),
                item["span"]["filename"].as_str().unwrap_or("?")
            );
            missing.entry(full).or_insert(user);
        }
    }
    missing
}

#[test]
#[ignore = "needs the rustdoc JSON that scripts/reexports.sh writes with a nightly rustdoc"]
fn public_signatures_name_only_reexported_types() {
    let dir = std::env::var("EPISTAT_RUSTDOC_JSON").expect("EPISTAT_RUSTDOC_JSON");
    let crates = std::env::var("EPISTAT_REEXPORT_CRATES").expect("EPISTAT_REEXPORT_CRATES");
    let mut docs = Docs::new();
    for entry in std::fs::read_dir(&dir).expect("the directory of EPISTAT_RUSTDOC_JSON") {
        let file = entry.expect("an entry of the directory").path();
        let name = file.file_stem().and_then(|stem| stem.to_str());
        let name = name.expect("a file named after its crate").to_owned();
        let text =
            std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        docs.insert(name, serde_json::from_str(&text).expect("rustdoc JSON"));
    }
    let mut report = String::new();
    for name in crates.split_whitespace() {
        for (path, user) in missing_reexports(&docs, &name.replace('-', "_")) {
            writeln!(report, "{name}: {path}, named by {user}").expect("a String takes the line");
        }
    }
    assert!(report.is_empty(), "types to re-export:\n{report}");
}
