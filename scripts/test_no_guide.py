from typing import List
import json
import os

from sgs.utils import (
    get_standard_training_config,
    get_submitit_executor,
)
from sgs.utils.experiment_utils import (
    get_deepseek_prover_v2_prover_config,
    get_deepseek_prover_v2_conjecturer_config,
    example_get_master_running_config,
    get_local_running_config,
)
from sgs.data import DatasetType
from sgs.pipeline.config import PipelineConfig
from sgs.models.model_types import ConjecturerSetup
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
    conjectures_per_statement_count: int = 1,
    conjecturer_start_model: str | None = None,
    wandb_project: str = "sgs",
    freeze_conjecturer: bool = False,
):
    conjectures_per_statement = {
        DatasetType.D_3K: conjectures_per_statement_count,
    }

    prover_config = get_deepseek_prover_v2_prover_config()

    # Turn all the penalties off
    prover_config.penalize_double_lean = False
    prover_config.penalize_try = True
    prover_config.dapo_length_penalty = True
    prover_config.stp_length_penalty = False
    prover_config.penalize_long_proof_str_over_1000 = False

    conjecturer_config = get_deepseek_prover_v2_conjecturer_config(
        ConjecturerSetup.TARGET_STATEMENT_ONLY_UNSOLVED
    )
    # Optional custom STARTING conjecturer model for a FRESH run (e.g. a
    # conjecturer pretrained elsewhere). A restored resume model (below) still
    # takes precedence so a preempted run continues from its own checkpoint.
    if conjecturer_start_model:
        conjecturer_config.model_name = conjecturer_start_model

    # Resume support: when checkpoint paths are provided (e.g. restored from
    # backup after a preemption) continue from those
    # models instead of the base DeepSeek-Prover-V2-7B weights.
    if prover_model_name:
        prover_config.model_name = prover_model_name
    if conjecturer_model_name:
        conjecturer_config.model_name = conjecturer_model_name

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
        # Data: original full 3k set (3323 target statements). On resume these
        # point at the restored iteration_N cumulative pkls so the pipeline keeps
        # its history (target statements + prior iterations) instead of the seed
        # datasets.
        prover_dataset_path=prover_dataset_path
        or seed_prover_dataset
        or "data/D_3k_prover_dataset.json",
        conjecturer_dataset_path=conjecturer_dataset_path
        or "data/conjecturer_dataset.json",
        proofs_per_sample=8,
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
        # full 3k set: no subsample
        subsample_target_statements=None,
        # Conjecturer
        conjectures_per_statement=conjectures_per_statement,
        conjecturer_model_config=conjecturer_config,
        conjecturer_iterations_in_buffer=1,
        # freeze_conjecturer=True => GENERATE conjectures with a fixed conjecturer
        # but never TRAIN it ("frozen conjecturer" runs). Allowed here because
        # parameter_sharing is False.
        freeze_conjecturer=freeze_conjecturer,
        # Guide
        guide_class=guide_class,
        guide_config=guide_config,
        # Verification
        verification_address="server",
        verifier_timeout=300,
        eval_every=200,
        # Pipeline level
        pipeline_class="PipelineRunnerStandard",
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

    if pipeline_config.guide_class is not None:
        eval(pipeline_config.guide_class)(pipeline_config.guide_config)

    if run_local:
        run_pipeline(pipeline_config=pipeline_config)
    else:
        executor = get_submitit_executor(example_get_master_running_config())
        executor.submit(RunPipelineCheckpointable(), pipeline_config=pipeline_config)

    return

if __name__ == "__main__":
    lrs = [3e-6]
    run_local = True

    # Resume-from-checkpoint hook. A resume script restores the latest
    # complete iteration from backup and sets these env vars so the pipeline
    # continues at iteration N+1. When they are unset the run starts fresh at
    # iteration 0, identical to the original behaviour.
    start_iteration = int(os.environ.get("SGS_RESUME_START_ITERATION", "0"))
    prover_model_name = os.environ.get("SGS_RESUME_PROVER_MODEL") or None
    conjecturer_model_name = os.environ.get("SGS_RESUME_CONJECTURER_MODEL") or None
    prover_dataset_path = os.environ.get("SGS_RESUME_PROVER_DATASET") or None
    conjecturer_dataset_path = (
        os.environ.get("SGS_RESUME_CONJECTURER_DATASET") or None
    )
    # Per-iteration non-blocking checkpoint backup. Defaults OFF so plain runs are unaffected.
    remote_backup = os.environ.get("SGS_REMOTE_BACKUP", "0") == "1"

    # Optional: resume logging to an EXISTING wandb run instead of starting a
    # fresh one. SGS_WANDB_RESUME_ID is the run id (e.g. dyohgeqn); the pipeline
    # reads it from <checkpoint_dir>/wandb.json (wandb_resume_id defaults True)
    # and calls wandb.init(resume="must", id=...). SGS_WANDB_ENTITY pins the
    # run's entity/team (e.g. <WANDB_ENTITY>) so the right run is found.
    wandb_entity = os.environ.get("SGS_WANDB_ENTITY") or None
    wandb_resume_run_id = os.environ.get("SGS_WANDB_RESUME_ID") or None

    # Optional per-run knobs (defaults reproduce the original behaviour):
    #  * SGS_WANDB_NAME                -> explicit wandb run name
    #  * SGS_SEED_PROVER_DATASET       -> seed prover dataset for a FRESH run
    #  * SGS_CONJECTURES_PER_STATEMENT -> conjectures generated per target
    wandb_run_name = os.environ.get("SGS_WANDB_NAME") or None
    seed_prover_dataset = os.environ.get("SGS_SEED_PROVER_DATASET") or None
    conjectures_per_statement_count = int(
        os.environ.get("SGS_CONJECTURES_PER_STATEMENT", "1")
    )
    # More per-run knobs:
    #  * SGS_CONJECTURER_START_MODEL -> custom starting conjecturer (fresh runs)
    #  * SGS_WANDB_PROJECT           -> wandb project (default "sgs")
    #  * SGS_FREEZE_CONJECTURER="1"  -> FREEZE the conjecturer (generate but never
    #    train it -- "frozen conjecturer" runs)
    conjecturer_start_model = os.environ.get("SGS_CONJECTURER_START_MODEL") or None
    wandb_project = os.environ.get("SGS_WANDB_PROJECT") or "sgs"
    freeze_conjecturer = os.environ.get("SGS_FREEZE_CONJECTURER", "0") == "1"

    for lr in lrs:
        checkpoint_dir = "./checkpoints/test_no_guide"

        os.makedirs(checkpoint_dir, exist_ok=True)

        if wandb_resume_run_id:
            with open(os.path.join(checkpoint_dir, "wandb.json"), "w") as f:
                json.dump({"wandb_run_id": wandb_resume_run_id}, f)

        run_experiment(
            checkpoint_dir=checkpoint_dir,
            lr=lr,
            wandb_tags=[
                "no_guide",
                "test_100",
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
            conjectures_per_statement_count=conjectures_per_statement_count,
            conjecturer_start_model=conjecturer_start_model,
            wandb_project=wandb_project,
            freeze_conjecturer=freeze_conjecturer,
        )
