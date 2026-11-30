"""Train the SKETCH GENERATOR in decomposition self-play (the trained-decomposer counterpart of
scripts/frozen_sketch_generator.py).

Same decomposition pipeline (a decomposer proposes, for each still-unsolved target, a sketch of
helper `lemma ... := by sorry` declarations + a glue theorem; the prover proves the lemmas + the
targets), BUT the sketch generator is now TRAINED each iteration via weighted SFT on its VALID
sketches, weighted by the soft-min (LogSumExp, temperature beta) reward over each sketch's lemma
solve rates (standardized across the batch). The prover trains as usual.

Knobs read from the environment (see the run YAMLs):
  * SGS_SKETCHES_PER_STATEMENT -> sketches generated per unsolved target (we use 4)
  * SGS_PROOFS_PER_SAMPLE      -> pass@N proof attempts for lemmas + targets
  * SGS_SKETCH_BETA            -> soft-min temperature of the sketch reward
  * SGS_SKETCH_STANDARDIZE     -> "1" (z-score the batch rewards) or "0" (min-max to [0,1])
  * SGS_SKETCH_GROUP_NORM      -> "1" (per-(iteration, seed_id) GROUP z-score / GRPO-style; drop zero-variance groups) or "0" (batch-level norm above). Overrides STANDARDIZE when "1".
  * SGS_SKETCH_REWARD_MODE     -> "soft_min" (LogSumExp temperature beta), "product" (prod of lemma rates), or "mean" (arithmetic mean of lemma rates), or "completeness_hard" (per-seed completeness rate, HARD 0<ssr<=0.5, weight 1.0 -- pairs with recursion depth 2), or "completeness_batched" (accumulate COMPLETE sketches with per-seed completeness in (0, SGS_SKETCH_COMPLETION_UPPER] across iterations; train the sketch generator with weight 1.0 only once >= SGS_SKETCH_BATCH_THRESHOLD are buffered, then drain; carry it forward unchanged on skip iterations), or "solverate_hard" (complete sketches, seed PROVER solve rate <= 0.5, fires every iteration), or "solverate_hard_batched" (same prover-rate gate as solverate_hard but with a configurable ceiling SGS_SKETCH_PROVER_RATE_UPPER and BATCHED accumulation like completeness_batched), or "hard_lemma_count" (reward = number of DISTINCT lemmas whose prover solve rate is in the HARD band 0<sr<=SGS_SKETCH_PROVER_RATE_UPPER, then batch-normalized like mean; excludes trivial padding sr~1 and target-copies sr==0 -- kills the trivial-padding + target-copy hack), or "lemma_solverate_weighted" (per-LEMMA reward = 1 - solve_rate for lemmas the prover solved but not trivially and no easier than the batch's 70th percentile of the DISTINCT 0<sr<1 lemma rates (deduped as the prover proves them) -- i.e. 0<sr<=lemma_p70; unsolved/trivial/too-easy lemmas score 0; a sketch's reward is the MEAN over its DISTINCT lemmas of that per-lemma reward, then batch-normalized like mean)
  * SGS_SKETCH_BATCH_THRESHOLD -> completeness_batched/solverate_hard_batched: how many complete sketches to accumulate before a sketch update fires (default 16)
  * SGS_SKETCH_COMPLETION_UPPER-> completeness_batched: upper bound of the per-seed completeness band (1.0 = "just reinforce"/no upper bound; 0.5 = reinforce-1/2)
  * SGS_SKETCH_PROVER_RATE_UPPER-> upper bound of the solve-rate band for solverate_hard_batched (seed PROVER rate) and hard_lemma_count (per-LEMMA solve rate); default 0.5
  * SGS_SKETCH_RECURSION_DEPTH -> 1 (decompose targets only) or 2 (also decompose each deduped depth-1 lemma)
  * SGS_SKETCHES_PER_LEMMA     -> sketches generated per depth-1 lemma when recursion depth >= 2 (default 8)
  * SGS_MAX_LEMMAS_TO_RECURSE  -> optional cap on how many depth-1 lemmas are decomposed in round-2 (default: all)
Resume uses the SAME env hooks as the other scripts; here we also restore the trained sketch
generator from SGS_RESUME_CONJECTURER_MODEL.
"""
from typing import List
import json
import os

from sgs.utils import (
    get_standard_training_config,
    get_submitit_executor,
)
from sgs.utils.experiment_utils import (
    get_deepseek_prover_v2_prover_config,
    get_deepseek_prover_v2_sketch_generator_config,
    example_get_master_running_config,
    get_local_running_config,
)
from sgs.data import DatasetType
from sgs.pipeline.config import PipelineConfig
from sgs.pipeline.full_pipeline import run_pipeline, RunPipelineCheckpointable
from sgs.pipeline.config import StatementSelectionMode


def run_experiment(
    checkpoint_dir: str,
    lr: float,
    wandb_tags: List[str],
    run_local: bool = False,
    start_iteration: int = 0,
    prover_model_name: str | None = None,
    conjecturer_model_name: str | None = None,
    prover_dataset_path: str | None = None,
    conjecturer_dataset_path: str | None = None,
    remote_backup: bool = False,
    wandb_entity: str | None = None,
    wandb_run_name: str | None = None,
    seed_prover_dataset: str | None = None,
    sketches_per_statement_count: int = 4,
    proofs_per_sample: int = 8,
    sketch_reward_beta: float = 1.0,
    sketch_reward_standardize: bool = True,
    sketch_reward_group_norm: bool = False,
    sketch_reward_mode: str = "soft_min",
    sketch_batch_threshold: int = 16,
    sketch_completion_upper: float = 1.0,
    sketch_prover_rate_upper: float = 0.5,
    sketch_recursion_depth: int = 1,
    sketches_per_lemma: int = 8,
    max_lemmas_to_recurse: int | None = None,
    wandb_project: str = "decomposition",
):
    # How many sketches to generate per (unsolved) target per iteration.
    sketches_per_statement = {
        DatasetType.D_3K: sketches_per_statement_count,
    }

    prover_config = get_deepseek_prover_v2_prover_config()

    # Turn all the penalties off (same reward shaping as test_no_guide.py / frozen_sketch_generator.py)
    prover_config.penalize_double_lean = False
    prover_config.penalize_try = True
    prover_config.dapo_length_penalty = True
    prover_config.stp_length_penalty = False
    prover_config.penalize_long_proof_str_over_1000 = False

    # The decomposer occupies the conjecturer slot (setup=SKETCH_DECOMPOSITION + required prefill).
    # Here it is TRAINED (train_sketch_generator=True below), NOT frozen.
    sketch_generator_config = get_deepseek_prover_v2_sketch_generator_config()

    # Resume support: continue the prover AND the trained sketch generator from restored checkpoints.
    if prover_model_name:
        prover_config.model_name = prover_model_name
    if conjecturer_model_name:
        sketch_generator_config.model_name = conjecturer_model_name

    guide_config = None
    guide_class = None

    training_config = get_standard_training_config()
    training_config.learning_rate = lr
    training_config.prover_learning_rate = lr
    training_config.conjecturer_learning_rate = lr  # LR for the sketch generator (conjecturer slot)
    training_config.batch_size = 32
    training_config.zero_stage = 2
    training_config.reset_trainer = True

    training_resource_config = get_local_running_config()
    gen_resource_config = get_local_running_config()
    guide_resource_config = get_local_running_config()
    eval_gen_resource_config = get_local_running_config()
    verification_resource_config = get_local_running_config()
    eval_verification_resource_config = get_local_running_config()

    pipeline_config = PipelineConfig(
        save_data_extension="pkl",
        eval_init_model=False,
        num_master_verification_workers=64,
        verification_memory_limit=-1,
        pipeline_proving_and_verification=True,
        eval_in_seperate_job=False,
        eval_gen_resources_config=eval_gen_resource_config,
        prover_dataset_path=prover_dataset_path
        or seed_prover_dataset
        or "data/D_3k_prover_dataset_solved_last100.json",
        conjecturer_dataset_path=conjecturer_dataset_path
        or "data/conjecturer_dataset.json",
        proofs_per_sample=proofs_per_sample,
        # Models
        checkpoint_dir=checkpoint_dir,
        # Training
        training_config=training_config,
        retrain_prover_from_scratch=False,
        retrain_conjecturer_from_scratch=False,
        # Prover
        prover_iterations_in_buffer=1,
        num_train_examples=None,
        conjecture_multiplier=None,
        prover_model_config=prover_config,
        subsample_target_statements=None,
        # Decomposer (conjecturer slot) — TRAINED
        conjectures_per_statement=sketches_per_statement,
        conjecturer_model_config=sketch_generator_config,
        conjecturer_iterations_in_buffer=1,
        freeze_conjecturer=False,
        train_sketch_generator=True,
        sketch_reward_beta=sketch_reward_beta,
        sketch_reward_standardize=sketch_reward_standardize,
        sketch_reward_group_norm=sketch_reward_group_norm,
        sketch_reward_mode=sketch_reward_mode,
        sketch_batch_threshold=sketch_batch_threshold,
        sketch_completion_upper=sketch_completion_upper,
        sketch_prover_rate_upper=sketch_prover_rate_upper,
        sketch_recursion_depth=sketch_recursion_depth,
        sketches_per_lemma=sketches_per_lemma,
        max_lemmas_to_recurse=max_lemmas_to_recurse,
        # Guide (none — decomposition has no guide)
        guide_class=guide_class,
        guide_config=guide_config,
        # Verification
        verification_address="server",
        verifier_timeout=300,
        eval_every=200,
        # Pipeline level — SELECT the decomposition runner
        pipeline_class="PipelineRunnerSketchDecomposition",
        end_iteration=500,
        start_iteration=start_iteration,
        remote_backup=remote_backup,
        parameter_sharing=False,
        num_conjecturer_warmup_rounds=0,
        # Resource configs
        training_resources_config=training_resource_config,
        gen_resources_config=gen_resource_config,
        guide_resources_config=guide_resource_config,
        verification_resources_config=verification_resource_config,
        eval_verification_resources_config=eval_verification_resource_config,
        # Evaluation
        eval_datasets=None,
        eval_best_of_n=8,
        # Wandb
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
        wandb_tags=wandb_tags,
        wandb_run_name=wandb_run_name,
        freeze_prover=False,
        statement_selection_mode=StatementSelectionMode.HARD,
    )

    if run_local:
        run_pipeline(pipeline_config=pipeline_config)
    else:
        executor = get_submitit_executor(example_get_master_running_config())
        executor.submit(RunPipelineCheckpointable(), pipeline_config=pipeline_config)

    return


if __name__ == "__main__":
    lrs = [3e-6]
    run_local = True

    # Resume-from-checkpoint hook. Unset => fresh run at 0. Since the sketch generator is now
    # TRAINED, we also restore it from SGS_RESUME_CONJECTURER_MODEL (set by the bootstrap when
    # PROVER_ONLY=0, i.e. SGS_FREEZE_CONJECTURER=0).
    start_iteration = int(os.environ.get("SGS_RESUME_START_ITERATION", "0"))
    prover_model_name = os.environ.get("SGS_RESUME_PROVER_MODEL") or None
    conjecturer_model_name = os.environ.get("SGS_RESUME_CONJECTURER_MODEL") or None
    prover_dataset_path = os.environ.get("SGS_RESUME_PROVER_DATASET") or None
    conjecturer_dataset_path = os.environ.get("SGS_RESUME_CONJECTURER_DATASET") or None
    remote_backup = os.environ.get("SGS_REMOTE_BACKUP", "0") == "1"

    wandb_entity = os.environ.get("SGS_WANDB_ENTITY") or None
    wandb_resume_run_id = os.environ.get("SGS_WANDB_RESUME_ID") or None
    wandb_run_name = os.environ.get("SGS_WANDB_NAME") or None
    seed_prover_dataset = os.environ.get("SGS_SEED_PROVER_DATASET") or None

    # Per-run knobs (defaults = the training setup: 4 sketches/target, pass@8, soft-min beta=1).
    sketches_per_statement_count = int(os.environ.get("SGS_SKETCHES_PER_STATEMENT", "4"))
    proofs_per_sample = int(os.environ.get("SGS_PROOFS_PER_SAMPLE", "8"))
    sketch_reward_beta = float(os.environ.get("SGS_SKETCH_BETA", "1.0"))
    sketch_reward_standardize = os.environ.get("SGS_SKETCH_STANDARDIZE", "1") == "1"
    # Per-(iteration, seed_id) GROUP z-score (GRPO-style); drops zero-variance groups. Overrides STANDARDIZE.
    sketch_reward_group_norm = os.environ.get("SGS_SKETCH_GROUP_NORM", "0") == "1"
    # How to aggregate a sketch's lemma solve rates into its scalar reward:
    # "soft_min" (LogSumExp temperature beta), "product" (prod of rates; beta unused),
    # or "mean" (arithmetic mean of rates; beta unused).
    sketch_reward_mode = os.environ.get("SGS_SKETCH_REWARD_MODE") or "soft_min"
    # completeness_batched knobs: batch size before a sketch update fires, and the per-seed
    # completeness upper band (1.0 = just reinforce / no upper bound; 0.5 = reinforce-1/2).
    sketch_batch_threshold = int(os.environ.get("SGS_SKETCH_BATCH_THRESHOLD", "16"))
    sketch_completion_upper = float(os.environ.get("SGS_SKETCH_COMPLETION_UPPER", "1.0"))
    # solverate_hard_batched knob: upper bound of the seed's PROVER solve-rate band.
    sketch_prover_rate_upper = float(os.environ.get("SGS_SKETCH_PROVER_RATE_UPPER", "0.5"))
    # Depth-2 recursion (decomposition): depth 2 => also decompose each deduped depth-1 lemma.
    sketch_recursion_depth = int(os.environ.get("SGS_SKETCH_RECURSION_DEPTH", "1"))
    sketches_per_lemma = int(os.environ.get("SGS_SKETCHES_PER_LEMMA", "8"))
    _max_lemmas_env = os.environ.get("SGS_MAX_LEMMAS_TO_RECURSE")
    max_lemmas_to_recurse = int(_max_lemmas_env) if _max_lemmas_env else None
    wandb_project = os.environ.get("SGS_WANDB_PROJECT") or "decomposition"

    for lr in lrs:
        checkpoint_dir = os.environ.get(
            "SGS_CHECKPOINT_DIR", "./checkpoints/train_sketch_generator"
        )

        os.makedirs(checkpoint_dir, exist_ok=True)

        if wandb_resume_run_id:
            with open(os.path.join(checkpoint_dir, "wandb.json"), "w") as f:
                json.dump({"wandb_run_id": wandb_resume_run_id}, f)

        run_experiment(
            checkpoint_dir=checkpoint_dir,
            lr=lr,
            wandb_tags=[
                "sketch_decomposition",
                "trained_decomposer",
                "solved_last100",
                f"reward_{sketch_reward_mode}",
                f"beta_{sketch_reward_beta}",
            ],
            run_local=run_local,
            start_iteration=start_iteration,
            prover_model_name=prover_model_name,
            conjecturer_model_name=conjecturer_model_name,
            prover_dataset_path=prover_dataset_path,
            conjecturer_dataset_path=conjecturer_dataset_path,
            remote_backup=remote_backup,
            wandb_entity=wandb_entity,
            wandb_run_name=wandb_run_name,
            seed_prover_dataset=seed_prover_dataset,
            sketches_per_statement_count=sketches_per_statement_count,
            proofs_per_sample=proofs_per_sample,
            sketch_reward_beta=sketch_reward_beta,
            sketch_reward_standardize=sketch_reward_standardize,
            sketch_reward_group_norm=sketch_reward_group_norm,
            sketch_reward_mode=sketch_reward_mode,
            sketch_batch_threshold=sketch_batch_threshold,
            sketch_completion_upper=sketch_completion_upper,
            sketch_prover_rate_upper=sketch_prover_rate_upper,
            sketch_recursion_depth=sketch_recursion_depth,
            sketches_per_lemma=sketches_per_lemma,
            max_lemmas_to_recurse=max_lemmas_to_recurse,
            wandb_project=wandb_project,
        )
