from typing import Optional, Dict, List
from dataclasses import dataclass, field
from enum import Enum

from sgs.models import (
    ProverConfig,
    ConjecturerConfig,
    ResourcesConfig,
    GuideConfig,
)
from sgs.training import TrainingConfig
from sgs.data import DatasetType
from sgs.utils import get_standard_training_config


# This config defines all the attributes of a pipeline run

class StatementSelectionMode(Enum):
    HARD = "hard"  # Select only statements and conjectures with solve rate less than 0.5
    UNSOLVED = "unsolved"  # Select only problems that were previously unsolved. This is what standard EI would do
    STP_IMPROVED_EI = "stp_improved_ei"  # In STP they do at most 16/64 proofs per problem. This is what we should do for RL 
    ALL_NONE_0_1 = "all_none_0_1"  # All conjectures and statements, which is what we should do for RL 
    ALL = "all"  # All conjectures and statements, which is what we should do for RL 
    LESS_16_PROOFS = "less_16_proofs"  # Select statements with less than 16 proofs. Select, all conjectures that have proofs

@dataclass
class PipelineConfig:
    # Budget
    budget: float = 100.0  # Our default budget is 100 USD
    # ^ We only spend this if we are using any API models

    statement_selection_mode: StatementSelectionMode = StatementSelectionMode.HARD
    save_data_extension: str = "pkl"    # Or "json"

    restart_from_most_recent_checkpoint: bool = True
    eval_init_model: bool = False
    num_master_verification_workers: int = 0

    pipeline_proving_and_verification: bool = False

    # Data
    prover_dataset_path: str = "data/prover_dataset.json"
    conjecturer_dataset_path: str = "data/conjecturer_dataset.json"

    # Models
    checkpoint_dir: str = "./checkpoints/temp"

    # Training
    training_config: TrainingConfig = field(
        default_factory=get_standard_training_config
    )
    parameter_sharing: bool = True
    num_conjecturer_warmup_rounds: int = 0

    # Prover
    prover_iterations_in_buffer: int = 1
    num_train_examples: Optional[int] = None
    conjecture_multiplier: Optional[int] = None
    prover_model_config: Optional[ProverConfig] = None
    proofs_per_sample: int = 16
    subsample_target_statements: Optional[int] = None
    batch_target_statements: Optional[int] = None
    retrain_prover_from_scratch: bool = False
    freeze_prover: bool = False

    # Conjecturer
    conjecturer_iterations_in_buffer: int = 1  # We normally do this online
    conjectures_per_statement: int | Dict[DatasetType, int] = 1
    conjecturer_model_config: Optional[ConjecturerConfig] = None
    retrain_conjecturer_from_scratch: bool = False
    freeze_conjecturer: bool = False

    # Sketch-generator training (decomposition path). When train_sketch_generator=True the
    # sketch generator (conjecturer slot) is TRAINED via weighted SFT on the VALID sketches,
    # weighted by the soft-min (LogSumExp, temperature `sketch_reward_beta`) reward over each
    # sketch's lemma solve rates, standardized (z-score) or min-max-normalized across the batch.
    train_sketch_generator: bool = False
    sketch_reward_beta: float = 1.0
    sketch_reward_standardize: bool = True
    # When True, weights are the per-(iteration, seed_id) GROUP z-score (GRPO-style group-relative
    # advantage) instead of a batch-level normalization; groups with <2 sketches or zero within-group
    # variance are DROPPED (not trained on). Overrides sketch_reward_standardize when set.
    sketch_reward_group_norm: bool = False
    # How each sketch's scalar reward is aggregated from its lemma solve rates:
    # "soft_min" (LogSumExp, temperature sketch_reward_beta) or "product" (prod of rates), or
    # "completeness_hard": per-seed completeness rate (ssr = #complete sketches / #generated), keep
    # sketches whose seed is HARD (0 < ssr <= 0.5) AND solved_by_decomposition, weight 1.0 (mirrors the prover), or
    # "completeness_batched": keep every COMPLETE sketch (solved_by_decomposition) whose per-seed
    # completeness rate is in (0, sketch_completion_upper], weight 1.0, but ACCUMULATE them across
    # iterations into a persistent buffer and only TRAIN the sketch generator once the buffer holds
    # >= sketch_batch_threshold complete sketches (then drain it). On non-trigger iterations the sketch
    # generator is carried forward unchanged. This gives a dense, low-variance batch despite the sparse
    # per-iteration completeness signal.
    sketch_reward_mode: str = "soft_min"
    # completeness_batched knobs: how many complete sketches to accumulate before a sketch update
    # fires, and the upper bound of the per-seed completeness band (1.0 = "just reinforce" / no upper
    # bound; 0.5 = reinforce-1/2, the HARD band).
    sketch_batch_threshold: int = 16
    sketch_completion_upper: float = 1.0
    # solverate_hard_batched: same batch threshold as above, but gates on the seed's PROVER solve
    # rate instead of its completeness rate (upper bound of that band; default 0.5).
    sketch_prover_rate_upper: float = 0.5
    # lemma_solverate_weighted_sum (imp): when True, STEP A stores EVERY structurally-valid sketch
    # (Lean-valid AND non-compiling) in the sketch dataset so lemma_p70 is computed over ALL lemmas
    # sent to the prover; the reward still TRAINS only on the Lean-valid sketches.
    sketch_train_on_structural: bool = False

    # Depth-2 recursion (decomposition path). When sketch_recursion_depth>=2, each deduped depth-1
    # lemma is itself decomposed (sketches_per_lemma sketches per lemma); its depth-2 lemmas join the
    # prover proving pool, and both (target->sketch) and (depth-1 lemma->sketch) pairs train the sketch
    # generator. max_lemmas_to_recurse caps how many depth-1 lemmas are decomposed (None = all).
    sketch_recursion_depth: int = 1
    sketches_per_lemma: int = 8
    max_lemmas_to_recurse: Optional[int] = None

    # Guide
    guide_class: Optional[str] = None  # We eval() this to instantiate the guide
    guide_config: Optional[GuideConfig] = None
    update_guide: bool = True

    # Value-function variant (PipelineRunnerValueFunction): the conjecturer is
    # frozen until value_start_iteration; the value function predicts the prover
    # accuracy gain over value_horizon iterations.
    value_start_iteration: int = 10
    value_horizon: int = 5

    # Verification
    verification_address: str = "server"
    verifier_timeout: int = 300
    verification_memory_limit: int = -1
    across_node: bool = False
    across_node_dir: str = "results_temp"
    across_node_poll_seconds: int = 300

    # Pipeline level
    pipeline_class: str = (
        "PipelineRunnerStandard"  # We eval() this to instantiate the pipeline
    )
    end_iteration: int = 5
    start_iteration: int = 0

    # Resource configs
    training_resources_config: Optional[ResourcesConfig] = None
    gen_resources_config: Optional[ResourcesConfig] = None
    eval_gen_resources_config: Optional[ResourcesConfig] = None
    guide_resources_config: Optional[ResourcesConfig] = None
    verification_resources_config: Optional[ResourcesConfig] = None
    eval_verification_resources_config: Optional[ResourcesConfig] = None

    # Evaluation
    eval_datasets: Optional[List[DatasetType]] = None
    eval_best_of_n: int = 16
    eval_every: int = 1
    eval_in_seperate_job: bool = True

    # Wandb
    wandb_project: Optional[str] = "sgs"
    wandb_entity: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=lambda: [])
    # Optional explicit wandb run name; when None the pipeline auto-generates one
    # from the pipeline/guide/conjecturer setup (see full_pipeline.py).
    wandb_run_name: Optional[str] = None
    wandb_resume_id: Optional[bool] = True
    num_generations_at_start: Optional[int] = None

    # Non-blocking checkpoint backup after each iteration. OFF by default
    # so it never affects other SGS runs; enable per-run (remote_backup=True) and set
    # the destination via the SGS_BACKUP_DIR env var. See
    # PipelineRunner._fire_backup / scripts/backup_iteration.sh.
    remote_backup: bool = False



    def to_dict(self):
        output = {}
        for k, v in self.__dict__.items():
            if isinstance(v, dict):
                temp_dict = {}
                for k2, v2 in v.items():
                    if isinstance(k2, DatasetType):
                        temp_dict[k2.value] = v2
                    else:
                        temp_dict[k2] = v2
                output[k] = temp_dict
            else:
                output[k] = v

        return output


    def __post_init__(self):

        if self.training_config.prover_trainer_cls in ["GroupedImportanceSampledWeightedTrainer"]:
            assert self.training_config.prover_group_size == self.proofs_per_sample, "Prover group size must be equal to proofs per sample"

        if self.training_config.conjecturer_trainer_cls in ["GroupedImportanceSampledWeightedTrainer"]:
            raise ValueError("Training conjecturer with group advantage estimation is not supported yet")

        if not self.update_guide:
            raise ValueError("Update guide must be True. We currently do not support keeping the guide fixed.")