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
    prover_dataset_path: str | None = None,
    conjecturer_dataset_path: str | None = None,
    remote_backup: bool = False,
    wandb_entity: str | None = None,
    wandb_run_name: str | None = None,
    seed_prover_dataset: str | None = None,
    sketches_per_statement_count: int = 1,
    proofs_per_sample: int = 8,
    sketch_recursion_depth: int = 1,
    sketches_per_lemma: int = 8,
    max_lemmas_to_recurse: int | None = None,
    wandb_project: str = "sgs",
    end_iteration: int = 500,
):
    # DECOMPOSITION self-play. A FROZEN decomposer proposes, for each still-unsolved target, a
    # sketch (helper `lemma ... := by sorry` declarations + a glue theorem). The prover proves the
    # helper lemmas + the targets; targets solved either directly by the prover OR by decomposition
    # leave the pool. Only the PROVER trains. Mirrors scripts/test_no_guide.py / sgs_frozen_conjecturer.py.

    # How many sketches to generate per (unsolved) target per iteration.
    sketches_per_statement = {
        DatasetType.D_3K: sketches_per_statement_count,
    }

    prover_config = get_deepseek_prover_v2_prover_config()

    # Turn all the penalties off (same reward shaping as test_no_guide.py)
    prover_config.penalize_double_lean = False
    prover_config.penalize_try = True
    prover_config.dapo_length_penalty = True
    prover_config.stp_length_penalty = False
    prover_config.penalize_long_proof_str_over_1000 = False

    # The FROZEN decomposer occupies the conjecturer slot (setup=SKETCH_DECOMPOSITION, with the
    # required assistant-turn prefill). It is never trained (freeze_conjecturer=True below).
    sketch_generator_config = get_deepseek_prover_v2_sketch_generator_config()

    # Resume support: continue the prover from a restored checkpoint if provided.
    if prover_model_name:
        prover_config.model_name = prover_model_name

    guide_config = None
    guide_class = None

    training_config = get_standard_training_config()
    training_config.learning_rate = lr
    training_config.prover_learning_rate = lr
    training_config.conjecturer_learning_rate = lr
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
        # Data: the last-100-solved target set (the only dataset used for these experiments). On
        # resume this points at the restored iteration_N cumulative pkl so the solved-set history
        # (which targets have already left the pool) is preserved.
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
        # Decomposer (conjecturer slot) — FROZEN
        conjectures_per_statement=sketches_per_statement,
        conjecturer_model_config=sketch_generator_config,
        conjecturer_iterations_in_buffer=1,
        freeze_conjecturer=True,
        # Depth-2 recursion (round-2 decomposes each deduped depth-1 lemma). This runs in the
        # data-generation step, independent of training, so a FROZEN generator supports depth 2
        # exactly like the trained one; only the prover trains either way.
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
        end_iteration=end_iteration,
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

    # Resume-from-checkpoint hook (same env vars as the other scripts). Unset => fresh run at 0.
    start_iteration = int(os.environ.get("SGS_RESUME_START_ITERATION", "0"))
    prover_model_name = os.environ.get("SGS_RESUME_PROVER_MODEL") or None
    prover_dataset_path = os.environ.get("SGS_RESUME_PROVER_DATASET") or None
    conjecturer_dataset_path = os.environ.get("SGS_RESUME_CONJECTURER_DATASET") or None
    remote_backup = os.environ.get("SGS_REMOTE_BACKUP", "0") == "1"

    wandb_entity = os.environ.get("SGS_WANDB_ENTITY") or None
    wandb_resume_run_id = os.environ.get("SGS_WANDB_RESUME_ID") or None
    wandb_run_name = os.environ.get("SGS_WANDB_NAME") or None
    seed_prover_dataset = os.environ.get("SGS_SEED_PROVER_DATASET") or None

    # Per-run knobs (defaults reproduce the measured setup: 1 sketch/target, pass@8 proofs):
    #  * SGS_SKETCHES_PER_STATEMENT -> sketches generated per unsolved target
    #  * SGS_PROOFS_PER_SAMPLE      -> pass@N proof attempts for lemmas + targets
    #  * SGS_SKETCH_RECURSION_DEPTH -> 1 (targets only) or 2 (also decompose each deduped depth-1 lemma)
    #  * SGS_SKETCHES_PER_LEMMA     -> sketches per depth-1 lemma when recursion depth >= 2 (default 8)
    #  * SGS_MAX_LEMMAS_TO_RECURSE  -> optional cap on how many depth-1 lemmas are decomposed (default: all)
    sketches_per_statement_count = int(os.environ.get("SGS_SKETCHES_PER_STATEMENT", "1"))
    proofs_per_sample = int(os.environ.get("SGS_PROOFS_PER_SAMPLE", "8"))
    # Depth-2 recursion (decomposition): depth 2 => also decompose each deduped depth-1 lemma. Runs in
    # data-gen, independent of the frozen generator; same env knobs as train_sketch_generator.py.
    sketch_recursion_depth = int(os.environ.get("SGS_SKETCH_RECURSION_DEPTH", "1"))
    sketches_per_lemma = int(os.environ.get("SGS_SKETCHES_PER_LEMMA", "8"))
    _max_lemmas_env = os.environ.get("SGS_MAX_LEMMAS_TO_RECURSE")
    max_lemmas_to_recurse = int(_max_lemmas_env) if _max_lemmas_env else None
    wandb_project = os.environ.get("SGS_WANDB_PROJECT") or "sgs"
    # Stop after this many iterations (loop is range(start, end)). Default 500 =
    # full run; the sampling experiments set SGS_END_ITERATION=1 for a single pass.
    end_iteration = int(os.environ.get("SGS_END_ITERATION", "500"))

    for lr in lrs:
        # Local checkpoint dir. Overridable via SGS_CHECKPOINT_DIR so a resumed run can point it at
        # the directory its previous iterations were restored into -> full resume consistency,
        # including the cumulative sketch_dataset. Defaults to a decomposition-specific dir for standalone runs.
        checkpoint_dir = os.environ.get(
            "SGS_CHECKPOINT_DIR", "./checkpoints/frozen_sketch_generator"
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
                "frozen_decomposer",
                "solved_last100",
            ],
            run_local=run_local,
            start_iteration=start_iteration,
            prover_model_name=prover_model_name,
            prover_dataset_path=prover_dataset_path,
            conjecturer_dataset_path=conjecturer_dataset_path,
            remote_backup=remote_backup,
            wandb_entity=wandb_entity,
            wandb_run_name=wandb_run_name,
            seed_prover_dataset=seed_prover_dataset,
            sketches_per_statement_count=sketches_per_statement_count,
            proofs_per_sample=proofs_per_sample,
            sketch_recursion_depth=sketch_recursion_depth,
            sketches_per_lemma=sketches_per_lemma,
            max_lemmas_to_recurse=max_lemmas_to_recurse,
            wandb_project=wandb_project,
            end_iteration=end_iteration,
        )
