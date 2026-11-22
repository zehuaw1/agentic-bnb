#!/bin/bash
# Run the final-report experiments on MIT Engaging from your Mac:
#   bash experiments/engaging/from_mac.sh launch   # sync the code, set up once, submit the overnight job
#   bash experiments/engaging/from_mac.sh launch sessions   # submit the session-replay job (after the
#                                                  # overnight job's benchmark stage has finished)
#   bash experiments/engaging/from_mac.sh status   # queue, progress, end of the log
#   bash experiments/engaging/from_mac.sh fetch    # copy results/ (and the logs) back into this repo
# One SSH connection is opened and reused for 15 minutes: password + Duo once.
set -euo pipefail
ACTION="${1:-}"
STAGE="${2:-overnight}"
HOST="${ENGAGING_HOST:-avrilcui@orcd-login.mit.edu}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$HOME/.ssh"
OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%r@%h:%p" -o ControlPersist=15m)
connect() {
  if ! ssh "${OPTS[@]}" -O check "$HOST" 2>/dev/null; then
    echo ">>> Opening one SSH connection to Engaging (password + Duo once)"
    ssh "${OPTS[@]}" -fN "$HOST"
  fi
}
case "$ACTION" in
  launch)
    connect
    echo ">>> Syncing the repo to Engaging (~/agentic-bnb)"
    # code and docs; results/ only where Engaging has nothing newer (-u), so a relaunch never clobbers results
    rsync -a --exclude='.git/' --exclude='.venv/' --exclude='__pycache__/' --exclude='runs/' --exclude='instances/' \
      --exclude='results/' --exclude='logs/' --exclude='Claude outputs/' \
      -e "ssh ${OPTS[*]}" "$REPO/" "$HOST:~/agentic-bnb/"
    rsync -au -e "ssh ${OPTS[*]}" "$REPO/results/" "$HOST:~/agentic-bnb/results/"
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/agentic-bnb/experiments/engaging/remote.sh launch $STAGE"
    ;;
  status)
    connect
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/agentic-bnb/experiments/engaging/remote.sh status"
    ;;
  fetch)
    connect
    echo ">>> Copying results/ back"
    rsync -a -e "ssh ${OPTS[*]}" "$HOST:~/agentic-bnb/results/" "$REPO/results/"
    mkdir -p "$REPO/runs/engaging_logs"
    rsync -a -e "ssh ${OPTS[*]}" "$HOST:~/agentic-bnb/logs/" "$REPO/runs/engaging_logs/"
    echo ">>> Done. New or changed files:"; (cd "$REPO" && git status --short results/)
    ;;
  *)
    echo "usage: bash experiments/engaging/from_mac.sh launch [overnight|sessions] | status | fetch" >&2
    exit 2
    ;;
esac
