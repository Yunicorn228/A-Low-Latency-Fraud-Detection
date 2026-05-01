#!/usr/bin/env bash
#
# One-command runner for the session-fragile experiment.
#
#   bash scripts/run_session_fragile.sh            # default: N=500+500
#   bash scripts/run_session_fragile.sh --large    # N=2000+2000
#   bash scripts/run_session_fragile.sh --smoke    # N=200+200 (fast sanity)
#
# Outputs land in outputs_session_fragile/ (or outputs_session_fragile_<mode>/).

set -euo pipefail

N_BENIGN=500
N_ATTACKER=500
OUT_DIR="outputs_session_fragile"
BOOTSTRAP_N=500
ENABLE_XGB=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --large)
            N_BENIGN=2000
            N_ATTACKER=2000
            OUT_DIR="outputs_session_fragile_large"
            BOOTSTRAP_N=1000
            shift
            ;;
        --smoke)
            N_BENIGN=200
            N_ATTACKER=200
            OUT_DIR="outputs_session_fragile_smoke"
            BOOTSTRAP_N=200
            shift
            ;;
        --out)
            OUT_DIR="$2"
            shift 2
            ;;
        --no-xgb)
            ENABLE_XGB=0
            shift
            ;;
        *)
            echo "Unknown arg: $1" >&2
            exit 1
            ;;
    esac
done

export AGENT_FRAUD_ENABLE_XGBOOST="$ENABLE_XGB"

echo "[run_session_fragile] N_benign=$N_BENIGN N_attacker=$N_ATTACKER out=$OUT_DIR xgb=$ENABLE_XGB"

python3 main.py \
    --experiment session_fragile \
    --n_benign "$N_BENIGN" \
    --n_attacker "$N_ATTACKER" \
    --output_dir "$OUT_DIR" \
    --bootstrap_n "$BOOTSTRAP_N" \
    --min_turns 2 \
    --max_turns 6

echo "[run_session_fragile] done — artifacts under $OUT_DIR/"
