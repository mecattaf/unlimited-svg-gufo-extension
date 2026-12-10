#!/bin/sh
# gpu_step.sh LABEL -- COMMAND...   (compute host only; plan section 7.0)
#
# 1. Takes <scratch>/gpu.lock so our own GPU steps never overlap.
# 2. Waits, sampling every 10 s for at most 2 hours, until three consecutive
#    samples show: every card's gpu_busy_percent under 20, no foreign ctest,
#    *_probe, ref_run.py, reference_run.py or run_all.sh process, and a
#    1-minute load average of at most 48. On timeout it exits 75 and runs
#    nothing. It never signals another process.
# 3. Logs label, time, busy percent, load and the processes holding the render
#    node to <scratch>/logs/gpu-steps.jsonl (the resident Gufo server is
#    expected there and is left alone).
# 4. Runs `nice -n 5 runtime-test --allow-gpu /dev/dri/renderD128 -- COMMAND`,
#    tees its output to <scratch>/logs/LABEL-N.log, logs status and duration,
#    and returns the command's status.
#
# Scratch root: $UNLIMITED_SVG_SCRATCH, else the checkout's parent directory
# (its grandparent when the parent is named "wt"), as in check.sh.
set -eu

usage() {
  echo "usage: gpu_step.sh LABEL -- COMMAND..." >&2
  exit 2
}
[ $# -ge 3 ] || usage
LABEL=$1
[ "$2" = -- ] || usage
shift 2
case "$LABEL" in
  *[!A-Za-z0-9._-]* | '' | .* ) echo "gpu_step: bad label '$LABEL'" >&2; exit 2 ;;
esac

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PARENT=$(dirname "$REPO")
if [ "$(basename "$PARENT")" = wt ]; then
  DEFAULT_SCRATCH=$(dirname "$PARENT")
else
  DEFAULT_SCRATCH=$PARENT
fi
SCRATCH=${UNLIMITED_SVG_SCRATCH:-$DEFAULT_SCRATCH}
RT=$HOME/.local/bin/runtime-test
NODE=/dev/dri/renderD128
LOGS=$SCRATCH/logs
mkdir -p "$LOGS"
JSONL=$LOGS/gpu-steps.jsonl

[ -x "$RT" ] || { echo "gpu_step: $RT is missing" >&2; exit 2; }

exec 9>"$SCRATCH/gpu.lock"
flock 9

busy() {
  max=0
  for path in /sys/class/drm/card*/device/gpu_busy_percent; do
    card=${path#/sys/class/drm/}
    card=${card%%/*}
    case "$card" in
      card[0-9] | card[0-9][0-9]) ;;
      *) continue ;;
    esac
    [ -r "$path" ] || continue
    value=$(cat "$path" 2>/dev/null || echo 100)
    [ "$value" -gt "$max" ] && max=$value
  done
  echo "$max"
}

load() {
  cut -d' ' -f1 /proc/loadavg
}

# Our own process and its ancestors (the shells that launched this step).
ancestors() {
  pid=$$
  while [ -n "$pid" ] && [ "$pid" -gt 1 ]; do
    echo "$pid"
    pid=$(awk '/^PPid:/ {print $2}' "/proc/$pid/status" 2>/dev/null || true)
  done
}

# Foreign GPU work: argv[0] is ctest or *_probe, or a reference script or
# run_all.sh appears in the command line. Lines naming gpu_step.sh, or
# xc_gstep.sh (scout C's copy of this script, which yields to every waiting
# gpu_step.sh), are other steps waiting on the lock or this step's launchers,
# not GPU work. Counting a waiting xc_gstep.sh line (it names xc_ref_run.py)
# as GPU work deadlocked both scripts on 2026-12-09.
foreign() {
  own=$(ancestors | tr '\n' ' ')
  pgrep -af '^([^ ]*/)?(ctest|[^ /]*_probe)( |$)|(ref_run|reference_run)\.py( |$)|run_all\.sh( |$)' 2>/dev/null |
    while IFS=' ' read -r pid rest; do
      case " $own " in *" $pid "*) continue ;; esac
      case "$rest" in *gpu_step.sh* | *xc_gstep.sh*) continue ;; esac
      echo "$pid $rest"
    done
}

holders() {
  find /proc/[0-9]*/fd -maxdepth 1 -lname "$NODE" 2>/dev/null |
    cut -d/ -f3 | sort -un | while read -r pid; do
      name=$(tr -cd 'A-Za-z0-9._:-' < "/proc/$pid/comm" 2>/dev/null || true)
      printf '"%s:%s" ' "$pid" "$name"
    done | sed 's/" "/","/g; s/ $//'
}

now() {
  date -u +%Y-%m-%dT%H:%M:%SZ
}

started=$(date +%s)
quiet=0
while :; do
  b=$(busy)
  l=$(load)
  f=$(foreign)
  if [ "$b" -lt 20 ] && [ -z "$f" ] && awk -v l="$l" 'BEGIN {exit !(l <= 48)}'; then
    quiet=$((quiet + 1))
  else
    quiet=0
  fi
  [ "$quiet" -ge 3 ] && break
  if [ $(($(date +%s) - started)) -ge 7200 ]; then
    printf '{"label":"%s","time":"%s","phase":"timeout","busy_percent":%s,"load1":%s,"status":75}\n' \
      "$LABEL" "$(now)" "$b" "$l" >> "$JSONL"
    echo "gpu_step: GPU not idle after 2 hours (busy $b%, load $l); nothing run" >&2
    [ -z "$f" ] || printf 'gpu_step: foreign processes:\n%s\n' "$f" >&2
    exit 75
  fi
  sleep 10
done

n=1
while [ -e "$LOGS/$LABEL-$n.log" ]; do n=$((n + 1)); done
LOG=$LOGS/$LABEL-$n.log
WAITED=$(($(date +%s) - started))
LINE=$(printf '"label":"%s","time":"%s","busy_percent":%s,"load1":%s,"waited_seconds":%s,"render_node_holders":[%s],"log":"%s"' \
  "$LABEL" "$(now)" "$b" "$l" "$WAITED" "$(holders)" "$(basename "$LOG")")
printf '{%s,"phase":"start"}\n' "$LINE" >> "$JSONL"

STATUS_FILE=$LOGS/.$LABEL-$n.status
begin=$(date +%s)
{
  set +e
  nice -n 5 "$RT" --allow-gpu "$NODE" -- "$@" 9>&- 2>&1
  echo $? > "$STATUS_FILE"
} | tee "$LOG"
status=$(cat "$STATUS_FILE" 2>/dev/null || echo 1)
rm -f "$STATUS_FILE"
duration=$(($(date +%s) - begin))
printf '{%s,"phase":"end","status":%s,"duration_seconds":%s}\n' "$LINE" "$status" "$duration" >> "$JSONL"
exit "$status"
