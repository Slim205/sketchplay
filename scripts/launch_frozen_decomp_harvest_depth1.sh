#!/usr/bin/env bash
# =============================================================================
# Frozen decomposition self-play + CROSS-ITERATION PROOF HARVEST, DEPTH 1.
#
# Flow per iteration (matches the requested setup):
#   1. the FROZEN decomposer emits 1 sketch per still-unsolved target
#      (helper `lemma ... := by sorry` + a glue theorem),
#   2. the prover attempts the helper lemmas (pass@8),
#   3. the HARVEST forward-chains the accumulated proof bank against every
#      pending valid-but-incomplete sketch: any target whose lemmas are all
#      proved by now (this iter or an earlier one) is re-spliced with the
#      canonical target pinned, Lean-verified, and marked solved.
#
# Depth 1: no round-2 sub-decomposition of lemmas — frozen_sketch_generator.py
# uses the PipelineConfig default sketch_recursion_depth=1.
#
# Runs locally on all visible GPUs. Launch:  bash scripts/launch_frozen_decomp_harvest_depth1.sh
# =============================================================================
set -euo pipefail
NODE_ROOT="${NODE_ROOT:?set NODE_ROOT to the node directory holding setup_node.sh, miniforge3/ and bin/tini}"

cd "$(dirname "$0")/.."  # -> sgs/ repo root

# Restore node env (conda sgs env, elan, HOME + HF cache — all under $NODE_ROOT).
source $NODE_ROOT/setup_node.sh

# ----- this run's knobs -----
export SGS_CHECKPOINT_DIR="${SGS_CHECKPOINT_DIR:-./checkpoints/frozen_decomp_harvest_depth1}"

# Fresh start: drop any stale wandb run-id pointer (pipeline defaults
# wandb_resume_id=True; a leftover wandb.json force-resumes a prior run and
# crashes if it never logged num_generations). Training data untouched.
rm -f "$SGS_CHECKPOINT_DIR/wandb.json"
export SGS_SKETCHES_PER_STATEMENT="${SGS_SKETCHES_PER_STATEMENT:-1}"   # 1 sketch per target
export SGS_PROOFS_PER_SAMPLE="${SGS_PROOFS_PER_SAMPLE:-8}"             # pass@8 lemma/target proofs
export SGS_SEED_PROVER_DATASET="${SGS_SEED_PROVER_DATASET:-data/D_3k_prover_dataset_solved_last100.json}"

# ----- cross-iteration proof harvest (read in full_pipeline.py) -----
export SGS_CROSS_ITER_HARVEST="${SGS_CROSS_ITER_HARVEST:-1}"           # <-- the harvest
export SGS_HARVEST_CAP="${SGS_HARVEST_CAP:-1}"                         # per-target rescued-sketch cap

# ----- wandb: offline by default (rotate the leaked key, then WANDB_MODE=online + WANDB_API_KEY) -----
export WANDB_MODE="${WANDB_MODE:-offline}"
export SGS_WANDB_PROJECT="${SGS_WANDB_PROJECT:-decomposition}"
export SGS_WANDB_NAME="${SGS_WANDB_NAME:-frozen_decomp_harvest_depth1}"

exec $NODE_ROOT/miniforge3/envs/sgs/bin/python scripts/frozen_sketch_generator.py
