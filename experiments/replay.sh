#!/usr/bin/env bash
# Replay a frozen policy: no pauses, one seed, CPU clock.
# usage: experiments/replay.sh POLICY.py INSTANCE.mps SEED [TIME_LIMIT=60]
# Output: runs/<policy>_<instance>_s<seed>/ (final.json, log.txt; window_v3/v4 also write v3_cuts.json there).
# Set PYTHON to choose the interpreter (default: python). For batches use python -m agentbnb.runner.
set -euo pipefail
if [ $# -lt 3 ]; then echo "usage: $0 POLICY.py INSTANCE.mps SEED [TIME_LIMIT]" >&2; exit 2; fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POLICY="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
INST="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
SEED="$3"; TLIM="${4:-60}"
NAME="$(basename "$POLICY" .py)_$(basename "$INST" .mps)_s$SEED"
OUT="$REPO/runs/$NAME"
mkdir -p "$OUT"
cd "$OUT"
read -r -a PY <<< "${PYTHON:-python}"
PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" "${PY[@]}" -m agentbnb.harness "$INST" \
  --policy "$POLICY" --out "$OUT" --pause-every 0 --seed "$SEED" --time-limit "$TLIM" --clock cpu > log.txt 2>&1
tail -n 1 log.txt
