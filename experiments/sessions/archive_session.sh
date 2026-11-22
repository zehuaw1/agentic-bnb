#!/usr/bin/env bash
# Archive a finished agent session into the repo:
#   results/sessions/NAME/   prompt, the agent's notes, every policy version, head.json of each pause, final.json,
#                            the cut log (gzipped) and SCIP statistics at each pause
#   policies/sessions/NAME_final.py   the final policy, kept unedited, for frozen-policy replay
# Usage: experiments/sessions/archive_session.sh SESSION_DIR NAME
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$(cd "$1" && pwd)"; NAME="$2"
[ -f "$SRC/final.json" ] || { echo "$SRC has no final.json: the session has not finished"; exit 1; }
DST="$REPO/results/sessions/$NAME"
mkdir -p "$DST" "$REPO/policies/sessions"
cp "$SRC"/PROMPT.md "$SRC"/final.json "$SRC"/policy_v*.py "$DST/"
[ -f "$SRC/NOTES.md" ] && cp "$SRC/NOTES.md" "$DST/"
for d in "$SRC"/dump_*; do
  k="${d##*_}"
  cp "$d/head.json" "$DST/head_$k.json"
  cp "$d/stats.txt" "$DST/stats_$k.txt"
done
[ -f "$SRC/cuts.jsonl" ] && gzip -c "$SRC/cuts.jsonl" > "$DST/cuts.jsonl.gz"
last="$(ls "$SRC"/policy_v*.py | sed 's/.*policy_v\([0-9]*\)\.py/\1/' | sort -n | tail -1)"
{ echo "# Agent session $NAME, final policy (policy_v$last.py), archived unedited by experiments/sessions/archive_session.sh."
  echo "# Session record: results/sessions/$NAME/"
  cat "$SRC/policy_v$last.py"; } > "$REPO/policies/sessions/${NAME}_final.py"
# helper modules the final policy imports from its own directory go next to it (policies/sessions/)
for f in "$SRC"/*.py; do
  mod="$(basename "$f" .py)"
  case "$mod" in policy|policy_v*) continue ;; esac
  if grep -qE "^[[:space:]]*(from[[:space:]]+$mod[[:space:]]+import|import[[:space:]]+$mod\b)" "$SRC/policy_v$last.py"; then
    dest="$REPO/policies/sessions/$mod.py"
    if [ -f "$dest" ] && ! cmp -s "$f" "$dest"; then echo "conflict: $dest exists and differs"; exit 1; fi
    cp "$f" "$dest"; cp "$f" "$DST/"
    echo "  helper module $mod.py copied"
  fi
done
echo "archived $SRC -> results/sessions/$NAME/ and policies/sessions/${NAME}_final.py (from policy_v$last.py)"
