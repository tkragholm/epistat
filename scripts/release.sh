#!/bin/sh
# Publishes the workspace's crates to crates.io in dependency order.
#
# Usage, from a clean checkout of main:
#   scripts/release.sh             print the order and package every crate
#   scripts/release.sh --publish   publish them, one after the other
#   scripts/release.sh --publish --from epistat-glm
#                                  resume a release that stopped, starting
#                                  at the crate named
#
# The order is read from `cargo metadata` with python3: each crate comes
# after every workspace crate it depends on, counting normal and build
# dependencies and dev-dependencies that carry a version, which stay in the
# published manifest. Ties go alphabetically, so the order is the same on
# every run. A cycle through such dependencies stops the script. cargo
# publish waits until the registry serves a crate before it returns, so the
# next crate finds its dependencies.
#
# A crate that fails to publish stops the script. Nothing that was published
# can be removed: a broken version is yanked with `cargo yank --version X
# CRATE` and fixed by a new patch version, and the release is resumed with
# --from.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

# One line per crate, `name version`, in publishing order.
LINES=$(cargo metadata --no-deps --format-version 1 | python3 -I -c '
import json, sys
meta = json.load(sys.stdin)
members = {p["name"]: p for p in meta["packages"] if p["id"] in meta["workspace_members"]}
deps = {
    name: {
        d["name"]
        for d in p["dependencies"]
        if d["name"] in members
        and d["name"] != name
        and (d["kind"] != "dev" or d["req"] != "*")
    }
    for name, p in members.items()
}
done = []
while len(done) < len(members):
    ready = sorted(n for n in members if n not in done and deps[n] <= set(done))
    if not ready:
        left = sorted(n for n in members if n not in done)
        sys.exit("the dependencies of these crates form a cycle: " + " ".join(left))
    done.append(ready[0])
for name in done:
    print(name, members[name]["version"])
')
ORDER=$(printf '%s\n' "$LINES" | cut -d' ' -f1)

PUBLISH=0
FROM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --publish) PUBLISH=1 ;;
    --from) shift; FROM="$1" ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

# Every folder of crates/ is a crate of the workspace.
listed=$(printf '%s\n' $ORDER | sort)
present=$(ls crates | sort)
if [ "$listed" != "$present" ]; then
  echo "the workspace's crates and crates/ differ:" >&2
  printf '%s\n' "$listed" > target/release-order.txt
  printf '%s\n' "$present" | diff target/release-order.txt - >&2 || true
  exit 1
fi

if [ -n "$(git status --porcelain)" ]; then
  echo "the working tree is not clean" >&2
  exit 1
fi

if [ "$PUBLISH" -eq 0 ]; then
  printf '%s\n' "$LINES" | awk '{ print NR, $0 }'
  # Crates whose dependencies are not on crates.io yet cannot be verified
  # alone, so the dry run packages the workspace without building it.
  cargo package --workspace --no-verify --quiet
  echo "packaged every crate; run with --publish to publish"
  exit 0
fi

started=0
[ -z "$FROM" ] && started=1
for crate in $ORDER; do
  if [ "$started" -eq 0 ]; then
    [ "$crate" = "$FROM" ] || continue
    started=1
  fi
  echo "publishing $crate"
  cargo publish -p "$crate"
done
