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
# The order publishes each crate after every crate it depends on, counting
# normal dependencies and dev-dependencies that carry a version. The
# umbrella crate epistat goes last. cargo publish waits until the registry
# serves a crate before it returns, so the next crate finds its
# dependencies.
#
# A crate that fails to publish stops the script. Nothing that was published
# can be removed: a broken version is yanked with `cargo yank --version X
# CRATE` and fixed by a new patch version, and the release is resumed with
# --from.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

ORDER="epistat-core epistat-rng epistat-testkit epistat-stats epistat-optim
epistat-epi epistat-linalg epistat-register epistat-sequences
epistat-inference epistat-glm epistat-honestdid epistat-did epistat-causal
epistat-mixed epistat-semicontinuous epistat-survival epistat-matching
epistat-impute epistat"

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

# Every crate of the workspace is in the order, once.
listed=$(printf '%s\n' $ORDER | sort)
present=$(ls crates | sort)
if [ "$listed" != "$present" ]; then
  echo "the order and crates/ differ:" >&2
  printf '%s\n' "$listed" > target/release-order.txt
  printf '%s\n' "$present" | diff target/release-order.txt - >&2 || true
  exit 1
fi

if [ -n "$(git status --porcelain)" ]; then
  echo "the working tree is not clean" >&2
  exit 1
fi

if [ "$PUBLISH" -eq 0 ]; then
  i=1
  for crate in $ORDER; do
    version=$(cargo metadata --no-deps --format-version 1 \
      | sed -n "s/.*\"name\":\"$crate\",\"version\":\"\([^\"]*\)\".*/\1/p")
    echo "$i $crate $version"
    i=$((i + 1))
  done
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
