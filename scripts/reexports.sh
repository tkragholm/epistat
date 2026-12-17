#!/bin/sh
# Checks that every type from another epistat crate or from faer that a
# crate's public signatures name is re-exported by that crate.
#
# Usage, from the workspace root:
#   scripts/reexports.sh                     every crate of the workspace
#   scripts/reexports.sh epistat-glm ...     the crates named
#
# rustdoc writes JSON only on a nightly toolchain, so the script builds the
# JSON with `cargo +nightly rustdoc` into target/rustdoc-json/checked and then runs
# the ignored test `reexports` of epistat-testkit, which reads it. The test
# prints each type to re-export with an item that names it. The JSON of every
# crate is written whichever are named, as a crate may re-export the prelude of
# another. EPISTAT_NIGHTLY names another nightly toolchain than `nightly`.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
if [ $# -gt 0 ]; then
  CRATES="$*"
else
  CRATES=$(ls crates)
fi
OUT="$ROOT/target/rustdoc-json"
mkdir -p "$OUT/checked"
rm -f "$OUT/checked"/*.json
for crate in $(ls crates); do
  CARGO_TARGET_DIR="$OUT" cargo "+${EPISTAT_NIGHTLY:-nightly}" rustdoc -q -p "$crate" --lib --all-features \
    -- -Z unstable-options --output-format json
  # A later rustdoc run may replace the doc directory, so each file is kept.
  file=$(printf "%s" "$crate" | tr - _).json
  cp "$OUT/doc/$file" "$OUT/checked/$file"
done
EPISTAT_RUSTDOC_JSON="$OUT/checked" EPISTAT_REEXPORT_CRATES="$CRATES" \
  cargo test -q -p epistat-testkit --test it reexports:: -- --ignored
