#!/bin/sh
# Records the hash of every pinned result in the workspace, so that two commits
# can be compared, or one target with another. The constants were recorded on
# x86_64 with AVX2 and FMA. The maths is the same on every target, as it goes
# through epistat-kernels, but on aarch64 a result that passes through faer's
# matrix kernels may differ in the last bits, so the golden, fingerprint and
# study-path tests assert their constants only on x86_64 and elsewhere only
# compute their hashes.
#
# Usage, from the workspace root:
#   scripts/hashes.sh before.txt     on the base commit
#   scripts/hashes.sh after.txt      on the head
#   diff before.txt after.txt        every line that differs is a moved hash
#
# A branch's comparison may be limited to the packages it can affect, which
# are its changed packages and every package that depends on them (the
# reverse dependencies in `cargo metadata`), by naming them after the output
# file:
#   scripts/hashes.sh after.txt epistat-did epistat-survival
# Run the same package list on the base commit and on the head. The full run,
# with no package named, is the default and the final check.
#
# The output has one line per hash, `<crate>/<test-file>/<case> <hex hash>`,
# sorted. Each test appends its lines to the file named by EPISTAT_HASH_OUT
# (see `epistat_testkit::hash_out`), one write per line, so tests running on
# several threads share the file without a lock.
#
# Only the tests that can write a hash line are built and run, with all
# features, in the `ci` profile when the workspace defines it. They are found
# from the source on every run, from the files that mention hash_out:
#   - a crate's integration tests live in targets `tests/NAME/main.rs` whose
#     modules are the test files, `tests/NAME/FILE.rs`, one target per crate or
#     a few by topic, plus targets of their own `tests/FILE.rs` where a test
#     needs a process to itself. A module file
#     that mentions hash_out and holds tests runs as `--test NAME` with the
#     filter `FILE::`; a target of its own runs whole; and a mention elsewhere
#     under `tests/NAME/` (main.rs, a helper module) runs the whole target.
#   - a crate whose src/ mentions hash_out runs its library unit tests (doctests
#     write no hashes).
# Target names come from the [[test]] entries of the crate's Cargo.toml, or
# from the file or folder name where there is none. If a mention cannot be tied
# to a target, for instance because it sits in a helper module directly under
# tests/ or in an example, the script selects every test target of the crate
# (tests/ helpers) or stops with an error (anything else), so a hash test
# cannot go unrecorded. The script stops with an error if a test fails,
# because a failed test may not have written its lines. Ignored tests are not
# run.
#
# CARGO_CMD names the cargo to run (default `cargo`).
set -eu

if [ "$#" -lt 1 ]; then
    echo "usage: scripts/hashes.sh OUTPUT-FILE [PACKAGE ...]" >&2
    exit 2
fi
out=$1
shift
cd "$(dirname "$0")/.."

raw=$(mktemp)
tmp=$(mktemp -d)
trap 'rm -rf "$raw" "$tmp"' EXIT
: > "$raw"

if grep -q '^\[profile\.ci\]' Cargo.toml; then
    profile="--profile ci"
else
    profile=""
fi

# The package name of a crate directory, from its manifest.
package_name() {
    awk '/^\[/ { in_package = ($0 == "[package]"); next }
         in_package && /^name[ \t]*=/ { gsub(/^[^"]*"|".*$/, ""); print; exit }' "$1/Cargo.toml"
}

# `<name> <path>` for each [[test]] entry of a crate's manifest.
test_entries() {
    awk 'function flush() { if (name != "") print name, (path == "" ? "tests/" name ".rs" : path); name = ""; path = "" }
         /^\[/ { flush(); in_test = ($0 == "[[test]]"); next }
         in_test && /^name[ \t]*=/ { n = $0; gsub(/^[^"]*"|".*$/, "", n); name = n }
         in_test && /^path[ \t]*=/ { p = $0; gsub(/^[^"]*"|".*$/, "", p); path = p }
         END { flush() }' "$1/Cargo.toml"
}

# Every package of the workspace, `<name> <directory>`.
: > "$tmp/all"
for dir in crates/*; do
    [ -f "$dir/Cargo.toml" ] && echo "$(package_name "$dir") $dir" >> "$tmp/all"
done

: > "$tmp/chosen"
if [ "$#" -eq 0 ]; then
    cp "$tmp/all" "$tmp/chosen"
else
    for pkg in "$@"; do
        if ! grep "^$pkg " "$tmp/all" >> "$tmp/chosen"; then
            echo "hashes.sh: no workspace package named $pkg" >&2
            exit 2
        fi
    done
fi

# The defining crate mentions hash_out in its own source without writing lines.
: > "$tmp/pkgs"      # `<package> <target>` run whole
: > "$tmp/filtered"  # `<package> <target> <module>` run with a module filter
: > "$tmp/libs"      # packages whose library unit tests run
: > "$tmp/alltests"  # packages whose every test target runs
bad=0
while read -r pkg dir; do
    [ "$pkg" = epistat-testkit ] && skip_src=1 || skip_src=0
    # A source mention outside the testkit's definition: the unit tests.
    if [ "$skip_src" -eq 0 ] && [ -d "$dir/src" ] && grep -rqE 'hash_out' "$dir/src" --include='*.rs'; then
        echo "$pkg" >> "$tmp/libs"
    fi
    # Anything else that mentions it and is not a test file or the library.
    for sub in examples benches build.rs; do
        if [ -e "$dir/$sub" ] && grep -rqE 'hash_out' "$dir/$sub" --include='*.rs'; then
            echo "hashes.sh: $dir/$sub mentions hash_out but is not a test target" >&2
            bad=1
        fi
    done
    [ -d "$dir/tests" ] || continue
    test_entries "$dir" > "$tmp/entries"
    if ! grep -q '^autotests *= *false' "$dir/Cargo.toml"; then
        # The targets cargo finds by itself: tests/NAME.rs and tests/NAME/main.rs.
        for f in "$dir"/tests/*.rs "$dir"/tests/*/main.rs; do
            [ -f "$f" ] || continue
            rel=${f#"$dir"/}
            name=${rel#tests/}; name=${name%.rs}; name=${name%/main}
            awk -v n="$name" '$1 == n { found = 1 } END { exit !found }' "$tmp/entries" ||
                echo "$name $rel" >> "$tmp/entries"
        done
    fi
    all_targets=0
    grep -rlE 'hash_out' "$dir/tests" --include='*.rs' | LC_ALL=C sort > "$tmp/files" || true
    while read -r file; do
        [ -n "$file" ] || continue
        rel=${file#"$dir"/}
        # The target this file is the root of.
        name=$(awk -v p="$rel" '$2 == p { print $1; exit }' "$tmp/entries")
        if [ -n "$name" ]; then
            echo "$pkg $name" >> "$tmp/pkgs"
            continue
        fi
        # A file under the folder of a target tests/NAME/main.rs.
        sub=${rel#tests/}; folder=${sub%%/*}
        name=$(awk -v p="tests/$folder/main.rs" '$2 == p { print $1; exit }' "$tmp/entries")
        if [ -n "$name" ] && [ "$sub" != "$folder" ]; then
            module=${sub#"$folder"/}
            case $module in
                */*) echo "$pkg $name" >> "$tmp/pkgs" ;;
                *.rs)
                    if grep -q '#\[test\]' "$file"; then
                        echo "$pkg $name ${module%.rs}" >> "$tmp/filtered"
                    else
                        echo "$pkg $name" >> "$tmp/pkgs"
                    fi ;;
            esac
        else
            all_targets=1
        fi
    done < "$tmp/files"
    if [ "$all_targets" -eq 1 ]; then
        # A helper module under tests/ writes the lines for whichever targets
        # include it, so every target of the crate runs.
        echo "$pkg" >> "$tmp/alltests"
    fi
done < "$tmp/chosen"
if [ "$bad" -ne 0 ]; then
    exit 1
fi

run() {
    # shellcheck disable=SC2086 # $profile is empty or two words
    EPISTAT_HASH_OUT=$raw ${CARGO_CMD:-cargo} test $profile --all-features --no-fail-fast "$@"
}

# Packages that run every test target are left out of the other runs, and a
# target name that some package runs whole runs whole in every package, so no
# test runs twice. A `--test NAME` selects the target of that name in every
# selected package that has one, so a name shared by two crates (it) runs in
# both.
awk 'FILENAME == ARGV[1] { all[$1] = 1; next } !($1 in all)' "$tmp/alltests" "$tmp/pkgs" > "$tmp/whole"
awk 'FILENAME == ARGV[1] { all[$1] = 1; next } !($1 in all)' "$tmp/alltests" "$tmp/filtered" > "$tmp/part"
awk 'FILENAME == ARGV[1] { whole[$2] = 1; next } $2 in whole { print $1, $2 }' "$tmp/whole" "$tmp/part" > "$tmp/promoted"
awk 'FILENAME == ARGV[1] { whole[$2] = 1; next } !($2 in whole)' "$tmp/whole" "$tmp/part" > "$tmp/filtered"
cat "$tmp/promoted" >> "$tmp/whole"

if [ -s "$tmp/alltests" ]; then
    set --
    for pkg in $(LC_ALL=C sort -u "$tmp/alltests"); do set -- "$@" -p "$pkg"; done
    run "$@" --tests
fi
if [ -s "$tmp/whole" ]; then
    set --
    for pkg in $(cut -d' ' -f1 "$tmp/whole" | LC_ALL=C sort -u); do set -- "$@" -p "$pkg"; done
    for name in $(cut -d' ' -f2 "$tmp/whole" | LC_ALL=C sort -u); do set -- "$@" --test "$name"; done
    run "$@"
fi
if [ -s "$tmp/filtered" ]; then
    set --
    for pkg in $(cut -d' ' -f1 "$tmp/filtered" | LC_ALL=C sort -u); do set -- "$@" -p "$pkg"; done
    for name in $(cut -d' ' -f2 "$tmp/filtered" | LC_ALL=C sort -u); do set -- "$@" --test "$name"; done
    set -- "$@" --
    for module in $(cut -d' ' -f3 "$tmp/filtered" | LC_ALL=C sort -u); do set -- "$@" "$module::"; done
    run "$@"
fi
if [ -s "$tmp/libs" ]; then
    set --
    while read -r pkg; do set -- "$@" -p "$pkg"; done < "$tmp/libs"
    run "$@" --lib
fi

# The same case twice with different hashes would hide a difference between
# two runs, so it is an error.
LC_ALL=C sort "$raw" > "$out"
LC_ALL=C awk '$1 == key && $2 != hash { print "conflicting hashes for " $1 > "/dev/stderr"; bad = 1 }
              { key = $1; hash = $2 } END { exit bad }' "$out"
echo "$(wc -l < "$out" | tr -d ' ') hashes written to $out"
