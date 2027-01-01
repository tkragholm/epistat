#!/usr/bin/env bash
# Runs every method of this program by size and by threads, one process each,
# and appends a line per run to OUT, default scale.csv here:
#
#   SIZES="100000 1000000" THREADS="1 12" REPS=3 OUT=/tmp/scale.csv ./run.sh [METHOD..]
#
# The columns are those of src/main.rs, followed by the load average of the
# machine before the run. A size is left out when the size before it took more
# than LIMIT seconds (default 20) at the same number of threads, or when more
# than ROOM bytes (default 6e9) of memory would be needed by that size's peak.
set -u
cd "$(dirname "$0")" || exit 1
BIN="${BIN:-target/release/epistat-scale}"
OUT="${OUT:-scale.csv}"
SIZES="${SIZES:-100000 1000000 10000000}"
THREADS="${THREADS:-1 $(getconf _NPROCESSORS_ONLN)}"
[ -s "$OUT" ] || echo "method,rows,threads,reps,min,median,max,input,peak,bytes,allocations,hash,load" > "$OUT"
for method in ${@:-$("$BIN" list)}; do
  for threads in $THREADS; do
    last=""
    for rows in $SIZES; do
      if [ -n "$last" ]; then
        echo "$last" | awk -F, -v n="$rows" -v limit="${LIMIT:-20}" -v room="${ROOM:-6e9}" \
          '{exit !($6 <= limit && ($8 + $9) * n / $2 <= room)}' || continue
      fi
      load=$(uptime | sed 's/.*averages*: *//; s/[ ,].*//')
      last=$(RAYON_NUM_THREADS=$threads "$BIN" "$method" "$rows" "${REPS:-3}" 2>/dev/null)
      [ -n "$last" ] && echo "$last,$load" >> "$OUT"
    done
  done
done
