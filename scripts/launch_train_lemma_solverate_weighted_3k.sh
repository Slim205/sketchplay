#!/usr/bin/env bash
# =============================================================================
# Launcher for one 8xB200 node.
#
# TRAINED sketch-generator decomposition self-play on the FULL 3k prover dataset
# (D_3k_prover_dataset.json, 3323 targets), 1 sketch/target, pass@8, PER-LEMMA
# SOLVERATE-WEIGHTED reward (lemma_solverate_weighted): each sketch's reward is
# the MEAN over its DISTINCT lemmas of (1 - solve_rate) for lemmas the prover
# solved in the hard band 0 < solve_rate <= batch p70 (0 otherwise), min-max
# normalized to [0,1] (SGS_SKETCH_STANDARDIZE=0). SGS_SKETCH_BETA and
# SGS_SKETCH_PROVER_RATE_UPPER are UNUSED in this mode (cutoff is the batch p70,
# computed internally).
#
# Notes:
#   * runs scripts/train_sketch_generator.py directly,
#   * GPU count auto-detected (all 8 B200s),
#   * Lean verifier via the local .env (SGS_REPL_PATH / SGS_MATHLIB_PATH),
#   * wandb ONLINE to a NEW project (train_decomposition_b200), entity <WANDB_ENTITY>.
#     The real 40-char WANDB_API_KEY must be exported in the shell (it is NOT
#     stored here); the repo .env only ships a 10-char dummy, loaded with
#     override=False so a key exported here wins.
#
# HEADS-UP: 3323 targets x 1 sketch/iter is ~33x the 100-target runs -- each
# iteration is LONG. Ctrl-C / kill to stop; it runs up to 500 iterations.
#
# Launch:  export WANDB_API_KEY=<40-char key>
#          bash scripts/launch_train_lemma_solverate_weighted_3k.sh
# =============================================================================
set -euo pipefail
NODE_ROOT="${NODE_ROOT:?set NODE_ROOT to the node directory holding setup_node.sh, miniforge3/ and bin/tini}"

cd "$(dirname "$0")/.."  # -> sgs/ repo root

# Restore node env (conda sgs env, elan, HOME + HF cache -- all under $NODE_ROOT).
source $NODE_ROOT/setup_node.sh

# ----- entry: TRAINED sketch generator, decomposition pipeline -----
export SGS_CHECKPOINT_DIR="${SGS_CHECKPOINT_DIR:-./checkpoints/sgs_decomposition_train_lemma_solverate_weighted_3k}"

# Fresh start: drop any stale wandb run-id pointer so we begin a FRESH wandb run
# (pipeline defaults wandb_resume_id=True; a leftover wandb.json force-resumes).
# On a RESUME (SGS_RESUME_START_ITERATION>0) KEEP it, to continue the SAME run.
if [ "${SGS_RESUME_START_ITERATION:-0}" = "0" ]; then
    rm -f "$SGS_CHECKPOINT_DIR/wandb.json"
fi

# ----- this run's knobs (mirror the YAML) -----
export SGS_SEED_PROVER_DATASET="${SGS_SEED_PROVER_DATASET:-data/D_3k_prover_dataset.json}"   # full 3k (3323 targets)
export SGS_SKETCHES_PER_STATEMENT="${SGS_SKETCHES_PER_STATEMENT:-1}"      # 1 sketch / target
export SGS_PROOFS_PER_SAMPLE="${SGS_PROOFS_PER_SAMPLE:-8}"                # pass@8 proofs
export SGS_SKETCH_REWARD_MODE="${SGS_SKETCH_REWARD_MODE:-lemma_solverate_weighted}"
export SGS_SKETCH_STANDARDIZE="${SGS_SKETCH_STANDARDIZE:-0}"              # min-max to [0,1]
export SGS_LOCAL_KEEP="${SGS_LOCAL_KEEP:-4}"                              # keep newest 4 iteration_* dirs

# ----- wandb: ONLINE to a NEW project, entity <WANDB_ENTITY> -----
export WANDB_MODE="${WANDB_MODE:-online}"
export SGS_WANDB_PROJECT="${SGS_WANDB_PROJECT:-train_decomposition_b200}"
export SGS_WANDB_NAME="${SGS_WANDB_NAME:-sgs_decomposition_train_lemma_solverate_weighted_3k}"
export SGS_WANDB_ENTITY="${SGS_WANDB_ENTITY:-}"

# Online logging needs the REAL 40-char key in the environment. Fail loudly
# rather than silently loading the .env dummy and 401-ing / logging offline.
_wandb_key="${WANDB_API_KEY:-}"
if [ "$WANDB_MODE" = "online" ] && [ "${#_wandb_key}" -lt 40 ]; then
    echo "ERROR: WANDB_MODE=online but WANDB_API_KEY is not a full 40-char key (len=${#_wandb_key})." >&2
    echo "       Run:  export WANDB_API_KEY=<your 40-char key>   then re-launch." >&2
    exit 1
fi
export WANDB_API_KEY="$_wandb_key"

# Run under tini as a subreaper (-s) so orphaned Lean `repl` procs get reaped
# instead of accumulating as zombies (this container's PID1 doesn't reap).
exec $NODE_ROOT/bin/tini -s -- $NODE_ROOT/miniforge3/envs/sgs/bin/python scripts/train_sketch_generator.py
