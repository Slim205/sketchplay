#!/usr/bin/env bash
# =============================================================================
# Launcher for one 8xB200 node.
#
# Depth-1 sketch-decomposition self-play on the FULL 3k prover dataset
# (D_3k_prover_dataset.json, 3323 targets), TRAINED decomposer, 4 sketches/target,
# pass@8, cross-iteration proof harvest + batched hard-band sketch-gen reward
# (solverate_hard_batched, prover-rate<=0.25, fire SFT at buffer>=16).
#
# Notes:
#   * runs scripts/train_sketch_generator.py directly,
#   * GPU count auto-detected (all 8 B200s),
#   * Lean verifier via the local .env (SGS_REPL_PATH / SGS_MATHLIB_PATH -> /root/lean_toolchain),
#   * wandb offline by default (set WANDB_MODE=online + WANDB_API_KEY for cloud logging).
#
# HEADS-UP: 3323 targets x 4 sketches/iter is ~33x the 100-target runs — each
# iteration is LONG. Ctrl-C / kill to stop; it runs up to 500 iterations.
#
# Launch:  bash scripts/launch_decomp_depth1_4sketch_3k_harvest_batched.sh
# =============================================================================
set -euo pipefail
NODE_ROOT="${NODE_ROOT:?set NODE_ROOT to the node directory holding setup_node.sh, miniforge3/ and bin/tini}"

cd "$(dirname "$0")/.."  # -> sgs/ repo root

# Restore node env (conda sgs env, elan, HOME + HF cache — all under $NODE_ROOT).
source $NODE_ROOT/setup_node.sh

# ----- entry: TRAINED sketch generator, decomposition pipeline -----
export SGS_CHECKPOINT_DIR="${SGS_CHECKPOINT_DIR:-./checkpoints/decomp_depth1_4sketch_3k_harvest_batched}"

# Fresh start: drop any stale wandb run-id pointer so we begin a fresh wandb run
# (pipeline defaults wandb_resume_id=True; a leftover wandb.json force-resumes and
# crashes if the prior run was offline-only or never logged num_generations).
# On a RESUME (SGS_RESUME_START_ITERATION>0) KEEP it, to continue the SAME run.
if [ "${SGS_RESUME_START_ITERATION:-0}" = "0" ]; then
    rm -f "$SGS_CHECKPOINT_DIR/wandb.json"
fi

# ----- this run's knobs (mirror the YAML) -----
export SGS_SEED_PROVER_DATASET="${SGS_SEED_PROVER_DATASET:-data/D_3k_prover_dataset.json}"   # full 3k (3323 targets)
export SGS_SKETCHES_PER_STATEMENT="${SGS_SKETCHES_PER_STATEMENT:-4}"      # 4 sketches / target
export SGS_PROOFS_PER_SAMPLE="${SGS_PROOFS_PER_SAMPLE:-8}"                # pass@8 proofs
export SGS_SKETCH_RECURSION_DEPTH="${SGS_SKETCH_RECURSION_DEPTH:-1}"      # depth 1 (no round-2 recursion)
export SGS_SKETCH_REWARD_MODE="${SGS_SKETCH_REWARD_MODE:-solverate_hard_batched}"
export SGS_SKETCH_BATCH_THRESHOLD="${SGS_SKETCH_BATCH_THRESHOLD:-16}"     # fire SFT once buffer >= 16
export SGS_SKETCH_PROVER_RATE_UPPER="${SGS_SKETCH_PROVER_RATE_UPPER:-0.25}"

# ----- cross-iteration proof harvest (read in full_pipeline.py) -----
export SGS_CROSS_ITER_HARVEST="${SGS_CROSS_ITER_HARVEST:-1}"
export SGS_HARVEST_CAP="${SGS_HARVEST_CAP:-1}"

# ----- wandb: offline by default (rotate the leaked key, then WANDB_MODE=online + WANDB_API_KEY) -----
# NEW dedicated project for this B200 run (separate from the cluster's train_decomposition_h100).
export WANDB_MODE="${WANDB_MODE:-offline}"
export SGS_WANDB_PROJECT="${SGS_WANDB_PROJECT:-decomposition_b200}"
export SGS_WANDB_NAME="${SGS_WANDB_NAME:-sgs_decomposition_depth1_4sketch_3k_harvest_batched}"

# Run under tini as a subreaper (-s) so orphaned Lean `repl` procs get reaped
# instead of accumulating as zombies (this container's PID1 doesn't reap; ~5k
# zombies piled up over ~11 iterations and wedged the run).
exec $NODE_ROOT/bin/tini -s -- $NODE_ROOT/miniforge3/envs/sgs/bin/python scripts/train_sketch_generator.py
