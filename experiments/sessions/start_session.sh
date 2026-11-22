#!/usr/bin/env bash
# Start one in-loop agent session (run this in the background): the solve waits at each pause for an agent.
#   experiments/sessions/start_session.sh DIR [INSTANCE=instances/ls_15_30_s1.mps] [SEED=0] [TIME_LIMIT=60]
# Then give an agent experiments/sessions/agent_prompt.md with {DIR} replaced by DIR.
# The session starts from policies/noop.py (plain SCIP) and pauses at 25/50/75% of the CPU budget.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIR="$(mkdir -p "$1" && cd "$1" && pwd)"
INST="$(cd "$(dirname "${2:-$REPO/instances/ls_15_30_s1.mps}")" && pwd)/$(basename "${2:-ls_15_30_s1.mps}")"
SEED="${3:-0}"; TLIM="${4:-60}"
read -r -a PY <<< "${PYTHON:-$REPO/.venv/bin/python}"
[ -f "$DIR/policy.py" ] || cp "$REPO/policies/noop.py" "$DIR/policy.py"
cp "$DIR/policy.py" "$DIR/policy_v0.py"
sed "s#{DIR}#$DIR#g" "$REPO/experiments/sessions/agent_prompt.md" > "$DIR/PROMPT.md"
cd "$DIR"
echo "session in $DIR; prompt: $DIR/PROMPT.md; the solve runs in the foreground (start this in the background)"
PYTHONPATH="$REPO/src" exec "${PY[@]}" -m agentbnb.harness "$INST" --policy "$DIR/policy.py" --out "$DIR" \
  --pause-at 0.25,0.5,0.75 --seed "$SEED" --time-limit "$TLIM" --clock cpu --log-cuts > "$DIR/harness.log" 2>&1
