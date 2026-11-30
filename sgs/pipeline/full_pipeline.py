"""
Here we define full pipelines that can be run.

This is object oriented.
"""

from abc import ABC, abstractmethod
import logging
from pathlib import Path
import os
import shutil
import subprocess
import time
from typing import List, Dict, Any
import json
import pickle
import multiprocessing as mp
import sys

import wandb
from termcolor import colored
from matplotlib.figure import Figure
import submitit

from sgs.data.dataset_types import IterationMetadata
from sgs.models import Guide
from sgs.pipeline.config import PipelineConfig
from sgs.pipeline.step1_data_gen import data_gen
from sgs.pipeline.step1_sketch_gen import sketch_data_gen
from sgs.pipeline.step2_train import (
    train_prover_and_conjecturer,
    prepare_sketch_generator_train_data,
)
from sgs.training.evaluate import evaluate_prover
from sgs.utils import (
    export,
    get_submitit_executor,
    example_get_master_running_config,
    cleanup_submitit_job,
)
from sgs.models.guide.llm_judge_guide import (  # noqa: F401
    DeepseekProverV2LemmaGuideLocal,
)

logger = logging.getLogger(__name__)


class PipelineRunner(ABC):
    def __init__(
        self,
        # Data
        pipeline_config: PipelineConfig,
    ):
        export()

        self.config: PipelineConfig = pipeline_config
        # Explicit run name (config.wandb_run_name) wins; otherwise auto-generate
        # one from the pipeline / guide / conjecturer setup.
        run_name: str = self.config.wandb_run_name or (
            f"Pipeline:{self.__class__.__name__}_Guide:{self.config.guide_class}_CMode:{self.config.conjecturer_model_config.setup}"
        )

        slurm_job_id = os.environ.get("SLURM_JOB_ID")
        if slurm_job_id:
            logger.info(f"Running in SLURM job: {slurm_job_id}")
        else:
            logger.info("No SLURM job ID found")

        wandb_tags = list(self.config.wandb_tags) if self.config.wandb_tags else []
        if slurm_job_id:
            wandb_tags.append(f"slurm_job:{slurm_job_id}")

        wandb_checkpoint_path = Path(self.config.checkpoint_dir) / "wandb.json"
        if self.config.wandb_project is not None:
            if self.config.wandb_resume_id and wandb_checkpoint_path.exists():
                with open(wandb_checkpoint_path, "r") as f:
                    wandb_run_id = json.load(f)["wandb_run_id"]

                # Resume existing run
                self.wandb_run = wandb.init(
                    name=run_name,
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    config=self.config.to_dict(),
                    tags=wandb_tags,
                    resume="must",  # Will error if ID does not exist
                    id=wandb_run_id,  # The run ID to resume
                )
                logger.info(f"Resumed wandb run: {self.wandb_run.id}")

                # Use the entity wandb actually resolved (handles entity=None -> user default).
                api = wandb.Api()
                run_path = f"{self.wandb_run.entity}/{self.config.wandb_project}/{wandb_run_id}"
                historical_run = api.run(run_path)
                history = historical_run.history(keys=["num_generations"])

                if not history.empty:
                    last_value = history["num_generations"].iloc[-1]
                    self.total_num_generations = int(last_value)
                    print(
                        f"Recovered total num generations: {self.total_num_generations}"
                    )
                else:
                    if self.config.num_generations_at_start is not None:
                        self.total_num_generations = (
                            self.config.num_generations_at_start
                        )
                    else:
                        raise ValueError(
                            "Could not retrieve last generations from wandb"
                        )

            else:
                self.wandb_run = wandb.init(
                    name=run_name,
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    config=self.config.to_dict(),
                    tags=wandb_tags,
                )

                with open(wandb_checkpoint_path, "w") as f:
                    json.dump({"wandb_run_id": self.wandb_run.id}, f)

                # If this has been provided
                if self.config.num_generations_at_start is not None:
                    self.total_num_generations = self.config.num_generations_at_start
                else:
                    # Fresh wandb run: CONTINUE the generation counter across a
                    # resume if the bootstrap restored it (it reads the value the
                    # pipeline persisted per-iteration to num_generations.txt and
                    # exports SGS_NUM_GENERATIONS_AT_START); otherwise start at 0.
                    _env_ng = os.environ.get("SGS_NUM_GENERATIONS_AT_START")
                    self.total_num_generations = int(_env_ng) if _env_ng else 0
        else:
            self.wandb_run = None

        # Set this up as the path to the data that we start at?
        self.conjecturer_dataset_load_path = self.config.conjecturer_dataset_path
        self.prover_dataset_load_path = self.config.prover_dataset_path

        self.starting_prover_model_path = self.config.prover_model_config.model_name
        self.starting_conjecturer_model_path = (
            self.config.conjecturer_model_config.model_name
        )

        # Parallel job handling
        # Non sequential eval jobs are handled in parallel
        # We keep at most 1 eval job running simultaneously with other jobs
        self.eval_job_queue: List = []

        self.total_cost: float = 0.0

        # Fire-and-forget checkpoint backups (see _fire_backup). Each
        # entry is a (Popen, open-logfile) tuple for an in-flight background copy.
        self._backup_procs: List = []

    def check_parallel_jobs(self, block=False):
        """
        Polls parallel jobs and cleans up after finished jobs.

        For now we only fun eval jobs in parallel so this is all we need to do.

        Args:
            block: If True, we will block and wait for the job to finish.
        """

        new_eval_job_queue: List = []

        for job in self.eval_job_queue:
            # Check if the job is done:
            if job.done() or block:
                # Now we can handle logging
                result: List[Dict[str, Any]] = job.result()
                if self.wandb_run is not None:
                    for log_item in result:
                        for key, value in log_item.items():
                            if isinstance(value, Figure):
                                self.wandb_run.log({key: wandb.Image(value)})
                            else:
                                self.wandb_run.log({key: value})

                # The job is done, so we clean up those pesky files
                cleanup_submitit_job(job)
            else:
                new_eval_job_queue.append(job)

        self.eval_job_queue = new_eval_job_queue

    def _fire_backup(self, iteration: int) -> None:
        """Fire-and-forget backup of iteration_N to backup storage.

        Launches a DETACHED background copy (staging dir + atomic move + .DONE
        marker, at idle I/O priority) and returns immediately, so the next
        iteration starts without waiting for the ~26 GB transfer. OFF by default:
        enabled only when config.remote_backup is True AND SGS_BACKUP_DIR is set,
        so it never affects other SGS runs. At most one backup runs at a time: if
        the previous copy is still going we skip this iteration (resume only ever
        needs the newest complete checkpoint).
        """
        if not getattr(self.config, "remote_backup", False):
            return
        backup_dir = os.environ.get("SGS_BACKUP_DIR", "").strip()
        if not backup_dir:
            return

        src = Path(self.config.checkpoint_dir) / f"iteration_{iteration}"
        if not src.is_dir():
            logger.warning(f"[backup] iteration_{iteration} dir missing -> skip")
            return

        # Reap finished backups; if one is still running, skip (bound to 1).
        self._reap_backups()
        if self._backup_procs:
            logger.info(
                f"[backup] previous copy still running -> skip iteration_{iteration}"
            )
            return

        script = (
            Path(__file__).resolve().parents[2] / "scripts" / "backup_iteration.sh"
        )
        if not script.exists():
            logger.warning(f"[backup] {script} not found -> backups disabled")
            return

        keep = os.environ.get("SGS_BACKUP_KEEP", "3")
        # Frozen-conjecturer / expert-iteration runs never write a
        # model_conjecturer_iteration_N, so tell the backup script to require only
        # the prover model. Otherwise every backup is judged "incomplete" (exit 3)
        # and nothing is ever marked .DONE in the backup -> each preemption restarts from
        # scratch at iteration 0.
        prover_only = "1" if getattr(self.config, "freeze_conjecturer", False) else "0"
        # Batched sketch-generator training (sketch_reward_mode=completeness_batched) only writes a
        # model_conjecturer_iteration_N on the iterations where a full batch triggered a sketch
        # update; before the first trigger the sketch generator is still the base model. Fall back to
        # a prover-only backup for those iterations (rather than judging them incomplete forever) so
        # they remain valid resume points that still carry the accumulation buffer + prover.
        if prover_only == "0" and not getattr(self.config, "parameter_sharing", True):
            _conj_ckpt = src / f"model_conjecturer_iteration_{iteration}"
            if not (_conj_ckpt / "model.safetensors.index.json").exists():
                prover_only = "1"
        log_path = Path(self.config.checkpoint_dir) / "backup.log"

        log = None
        try:
            log = open(log_path, "a")
            proc = subprocess.Popen(
                ["bash", str(script), str(src), backup_dir, str(keep), prover_only],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,  # detach: a signal to the run won't abort the copy
            )
            self._backup_procs.append((proc, log))
            logger.info(
                colored(
                    f"[backup] fired background copy iteration_{iteration} "
                    f"-> {backup_dir}/iteration_{iteration} "
                    f"(pid={proc.pid}, keep={keep}, prover_only={prover_only})",
                    "green",
                )
            )
        except Exception as e:  # a backup must NEVER break the run
            if log is not None:
                try:
                    log.close()
                except Exception:
                    pass
            logger.warning(
                f"[backup] failed to launch backup for iteration_{iteration}: {e}"
            )

    def _reap_backups(self) -> None:
        """Poll outstanding backups; close logs + log failures for finished ones."""
        still = []
        for proc, log in getattr(self, "_backup_procs", []):
            if proc.poll() is None:
                still.append((proc, log))
                continue
            try:
                log.close()
            except Exception:
                pass
            # 0 = ok, 3 = source not (yet) complete (benign); else a real error.
            if proc.returncode not in (0, 3):
                logger.warning(
                    f"[backup] a background backup exited with code "
                    f"{proc.returncode} (see "
                    f"{Path(self.config.checkpoint_dir) / 'backup.log'})"
                )
        self._backup_procs = still

    def _drain_backups(self, timeout_per_proc: float = 3600.0) -> None:
        """Best-effort wait for outstanding backups at the very end of the run."""
        for proc, log in getattr(self, "_backup_procs", []):
            try:
                proc.wait(timeout=timeout_per_proc)
            except Exception:
                logger.warning(
                    "[backup] an outstanding backup did not finish in time "
                    "-> leaving it running detached"
                )
            try:
                log.close()
            except Exception:
                pass
        self._backup_procs = []

    def _prune_local_checkpoints(self, iteration: int) -> None:
        """Keep only the newest SGS_LOCAL_KEEP iteration_* dirs on LOCAL disk.

        Deletes older local iteration checkpoints to bound scratch usage on the
        node, but ONLY for iterations already confirmed in the backup (a
        <SGS_BACKUP_DIR>/iteration_M/.DONE marker exists). Everything stays
        in the backup (the backup runs with keep=0); this only frees local disk and
        never removes an iteration that has not been safely backed up. No-op
        unless config.remote_backup is True and SGS_BACKUP_DIR is set, so other
        runs are unaffected. Pruning must NEVER break the run.
        """
        if not getattr(self.config, "remote_backup", False):
            return
        backup_dir = os.environ.get("SGS_BACKUP_DIR", "").strip()
        if not backup_dir:
            return
        try:
            keep = int(os.environ.get("SGS_LOCAL_KEEP", "4"))
        except ValueError:
            keep = 4
        if keep <= 0:
            return

        ckpt_root = Path(self.config.checkpoint_dir)
        local_iters = []
        for d in ckpt_root.glob("iteration_*"):
            suffix = d.name[len("iteration_") :]
            if d.is_dir() and suffix.isdigit():
                local_iters.append((int(suffix), d))
        local_iters.sort(key=lambda t: t[0])

        # Keep the newest `keep`; the rest are candidates for deletion.
        candidates = local_iters[:-keep] if keep < len(local_iters) else []
        for n, d in candidates:
            backup_done = Path(backup_dir) / f"iteration_{n}" / ".DONE"
            if not backup_done.exists():
                logger.warning(
                    f"[local-prune] iteration_{n} not yet confirmed in the backup "
                    f"-> keeping local copy ({backup_done} missing)"
                )
                continue
            try:
                shutil.rmtree(d)
                logger.info(
                    colored(
                        f"[local-prune] removed local iteration_{n} "
                        f"(safe in the backup; keeping newest {keep} locally)",
                        "green",
                    )
                )
            except Exception as e:  # pruning must NEVER break the run
                logger.warning(f"[local-prune] failed to remove {d}: {e}")

    def run(self):
        logger.info(colored("*" * 100, "green", attrs=["bold"]))
        logger.info(
            colored(
                f"Running pipeline with {self.config.end_iteration - self.config.start_iteration} iterations",
                "green",
                attrs=["bold"],
            )
        )
        logger.info(
            colored(
                "We will start with an evaluation of the prover model",
                "green",
                attrs=["bold"],
            )
        )
        logger.info(colored("*" * 100, "green", attrs=["bold"]))

        save_proofs_path = (
            Path(self.config.checkpoint_dir)
            / "eval_proofs"
            / f"eval_proofs_initial_model.{self.config.save_data_extension}"
        )
        if (
            self.config.start_iteration == 0
            and not Path(save_proofs_path).exists()
            and self.config.eval_init_model
            and self.config.eval_datasets
        ):
            if self.config.eval_in_seperate_job:
                eval_executor = get_submitit_executor(example_get_master_running_config())
                eval_job = eval_executor.submit(
                    evaluate_prover,
                    prover_config=self.config.prover_model_config,
                    gen_resources_config=self.config.eval_gen_resources_config,
                    eval_datasets=self.config.eval_datasets,
                    verifier_address=self.config.verification_address,
                    best_of_n=self.config.eval_best_of_n,
                    verification_resources_config=self.config.eval_verification_resources_config,
                    wandb_run=None,  # Set to None as submitting wandb runs doesn't work
                    save_proofs_path=str(save_proofs_path),
                    iteration_metadata=IterationMetadata(
                        num_generated_conjectures=0,
                        num_target_statements=0,
                        proofs_per_statement=0,
                        num_generated_proofs=0,
                        num_generations=0,
                        num_generated_tokens=0,
                        num_input_tokens=0,
                    ),
                )
                self.eval_job_queue.append(eval_job)

            else:
                result: List[Dict[str, Any]] = evaluate_prover(
                    prover_config=self.config.prover_model_config,
                    gen_resources_config=self.config.eval_gen_resources_config,
                    eval_datasets=self.config.eval_datasets,
                    verifier_address=self.config.verification_address,
                    best_of_n=self.config.eval_best_of_n,
                    verification_resources_config=self.config.eval_verification_resources_config,
                    wandb_run=None,  # We set this to none as we want logging to be handled in this master process
                    save_proofs_path=save_proofs_path,
                    iteration_metadata=IterationMetadata(
                        num_generated_conjectures=0,
                        num_target_statements=0,
                        proofs_per_statement=0,
                        num_generated_proofs=0,
                        num_generations=0,
                        num_generated_tokens=0,
                        num_input_tokens=0,
                    ),
                )

                if self.wandb_run is not None:
                    for log_item in result:
                        for key, value in log_item.items():
                            if isinstance(value, Figure):
                                self.wandb_run.log({key: wandb.Image(value)})
                            else:
                                self.wandb_run.log({key: value})

        start_iteration = self.config.start_iteration

        for i in range(start_iteration, self.config.end_iteration):
            # Check if we have exceed our budget
            if self.total_cost > self.config.budget:
                logger.info(colored("*" * 100, "red", attrs=["bold"]))
                logger.info(
                    colored(
                        f"We have exceeded our budget of {self.config.budget}",
                        "red",
                        attrs=["bold"],
                    )
                )
                logger.info(
                    colored("We will stop the pipeline here.", "red", attrs=["bold"])
                )
                logger.info(colored("*" * 100, "red", attrs=["bold"]))
                return

            self.run_iteration(i)

            # Persist the running generation counter INSIDE this iteration's dir
            # (so it is backed up with the iteration) -- on resume the bootstrap
            # reads it back into SGS_NUM_GENERATIONS_AT_START so num_generations
            # CONTINUES instead of restarting at 0 on the fresh wandb run.
            try:
                _ng_path = (
                    Path(self.config.checkpoint_dir)
                    / f"iteration_{i}"
                    / "num_generations.txt"
                )
                if _ng_path.parent.is_dir():
                    _ng_path.write_text(str(self.total_num_generations))
            except Exception as e:  # persisting this must never break the run
                logger.warning(
                    f"[num-gen] failed to persist num_generations for iteration_{i}: {e}"
                )

            # Fire-and-forget: back up this iteration's checkpoint to the backup in a
            # detached background process and immediately continue to the next
            # iteration (no waiting for the ~26 GB copy). No-op unless
            # SGS_BACKUP_DIR is set. See scripts/backup_iteration.sh.
            self._fire_backup(i)

            # Keep only the newest SGS_LOCAL_KEEP (default 4) iteration_* dirs on
            # local disk; older ones already confirmed in the backup are removed to
            # bound scratch usage. Everything stays in the backup (backup keep=0).
            self._prune_local_checkpoints(i)

        # Drain any still-running backups so the FINAL iterations land in the backup
        # before we exit (only blocks here, at the very end of the run).
        self._drain_backups()

        # Now we are done
        if self.wandb_run is not None:
            self.wandb_run.finish()

    @abstractmethod
    def run_iteration(self, i: int):
        # We run a full round of STP
        # 1. Data gen, conjectures, proofs of conjectures and statements
        # 2. Train guide, review, train prover, train conjecturer
        pass


class PipelineRunnerStandard(PipelineRunner):
    def get_conjecturer_dataset_name(self, iteration: int) -> str:
        return f"conjecturer_dataset_{iteration}.{self.config.save_data_extension}"

    def get_prover_dataset_name(self, iteration: int) -> str:
        return f"prover_dataset_{iteration}.{self.config.save_data_extension}"

    def get_model_name(self, iteration: int) -> str:
        return f"model_prover_conjecturer_iteration_{iteration}"

    def get_prover_model_name(
        self,
        iteration: int,
        checkpoint_dir: str,
    ) -> str:
        if self.config.parameter_sharing:
            ending = f"model_prover_conjecturer_iteration_{iteration}"
        else:
            ending = f"model_prover_iteration_{iteration}"

        return str(Path(checkpoint_dir) / ending)

    def get_conjecturer_model_name(self, iteration: int, checkpoint_dir: str) -> str:
        if self.config.parameter_sharing:
            ending = f"model_prover_conjecturer_iteration_{iteration}"
        else:
            ending = f"model_conjecturer_iteration_{iteration}"

        return str(Path(checkpoint_dir) / ending)

    def check_if_datasets_exist(self, checkpoint_dir: Path, iteration: int) -> bool:
        # List all files in checkpoint dir
        files = os.listdir(checkpoint_dir)

        conjecturer_dataset_name = self.get_conjecturer_dataset_name(iteration)
        prover_dataset_name = self.get_prover_dataset_name(iteration)

        if conjecturer_dataset_name in files and prover_dataset_name in files:
            return True
        if conjecturer_dataset_name in files and prover_dataset_name not in files:
            raise ValueError(
                f"We checkpointed the conjectuer dataset but not the prover dataset for iteration {iteration}?"
            )
        if conjecturer_dataset_name not in files and prover_dataset_name in files:
            raise ValueError(
                f"We checkpointed the prover dataset but not the conjectuer dataset for iteration {iteration}?"
            )

        return False

    def check_if_models_exists(
        self,
        prover_model_save_path: Path,
        conjecturer_model_save_path: Path,
        iteration: int,
    ) -> bool:
        # HF models won't be stored on disk so we keep track of them here

        hf_models_list = [
            "deepseek-ai/DeepSeek-Prover-V2-7B",
            "LukeBailey181Pub/dspv2_guide",
        ]

        def local_model_is_complete(path: Path) -> bool:
            # A valid HF model dir saves config.json; treat bare dirs (e.g. from
            # a crashed run) as missing so we retrain rather than crash on load.
            return path.exists() and (path / "config.json").exists()

        prover_exists = (
            local_model_is_complete(Path(prover_model_save_path))
            or str(prover_model_save_path) in hf_models_list
        )
        # A frozen conjecturer is never trained or saved to a per-iteration
        # checkpoint (it stays the fixed base model), so do not require one to
        # exist. Requiring it would force needless prover retraining on resume.
        conjecturer_exists = (
            getattr(self.config, "freeze_conjecturer", False)
            or local_model_is_complete(Path(conjecturer_model_save_path))
            or str(conjecturer_model_save_path) in hf_models_list
        )
        return prover_exists and conjecturer_exists

    def run_iteration(self, iteration: int):
        # Run data generation
        # Fail early on instantiating the guide
        if self.config.guide_config is not None:
            guide: Guide | None = eval(self.config.guide_class)(  # type: ignore
                self.config.guide_config
            )
        else:
            guide = None

        start_iteration_time = time.time()
        start_data_gen_time = time.time()
        logger.info(colored("*" * 100, "cyan", attrs=["bold"]))
        logger.info(
            colored(
                f"STEP A: DATA GENERATION for iteration {iteration}",
                "cyan",
                attrs=["bold"],
            )
        )
        logger.info(colored("*" * 100, "cyan", attrs=["bold"]))

        # We will periodically check the parallel jobs
        self.check_parallel_jobs()

        # We set up the save paths for the data
        checkpoint_dir = Path(self.config.checkpoint_dir) / f"iteration_{iteration}"
        eval_dir = Path(self.config.checkpoint_dir) / "eval_proofs"

        eval_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        conjecturer_dataset_save_path = (
            checkpoint_dir / self.get_conjecturer_dataset_name(iteration)
        )
        prover_dataset_save_path = checkpoint_dir / self.get_prover_dataset_name(
            iteration
        )

        # first we check if the datasets already exist
        iteration_metadata: IterationMetadata | None = None
        if not self.check_if_datasets_exist(checkpoint_dir, iteration):
            # We do not have a checkpoint of the dataset, so we need to generate it
            iteration_metadata = data_gen(
                pipeline_proving_and_verification=self.config.pipeline_proving_and_verification,
                conjecturer_config=self.config.conjecturer_model_config,
                prover_config=self.config.prover_model_config,
                conjecturer_dataset_path=self.conjecturer_dataset_load_path,
                prover_dataset_path=self.prover_dataset_load_path,
                iteration=iteration,
                conjectures_per_statement=self.config.conjectures_per_statement,
                gen_resources_config=self.config.gen_resources_config,
                proofs_per_sample=self.config.proofs_per_sample,
                subsample_target_statements=self.config.subsample_target_statements,
                current_num_generations=self.total_num_generations,
                batch_target_statements=self.config.batch_target_statements,
                batching_check_file_path=str(
                    Path(self.config.checkpoint_dir) / "batching_check.json"
                ),
                # We save to the same path as we load the data from
                conjecturer_dataset_save_path=str(conjecturer_dataset_save_path),
                prover_dataset_save_path=str(prover_dataset_save_path),
                # Verifier
                verifier_address=self.config.verification_address,
                verifier_timeout=self.config.verifier_timeout,
                verification_resources_config=self.config.verification_resources_config,
                num_master_verification_workers=self.config.num_master_verification_workers,
                verification_memory_limit=self.config.verification_memory_limit,
                across_node=self.config.across_node,
                across_node_dir=self.config.across_node_dir,
                across_node_poll_seconds=self.config.across_node_poll_seconds,
                # Wandb
                statement_selection_mode=self.config.statement_selection_mode,
                wandb_run=self.wandb_run,
            )

            self.total_num_generations = iteration_metadata.total_num_generations  # type: ignore
            assert (
                self.total_num_generations is not None
            ), "Total num generations should be set"

        else:
            # Log that we already have the datasets
            logger.info(
                colored(
                    f"We already have the datasets for iteration {iteration} checkpointed, so we move on.",
                    "cyan",
                    attrs=["bold"],
                )
            )

        # We will periodically check the parallel jobs
        self.check_parallel_jobs()

        # Update the load paths
        self.conjecturer_dataset_load_path = str(conjecturer_dataset_save_path)
        self.prover_dataset_load_path = str(prover_dataset_save_path)

        # Model save dir is the parent directory of wherever the
        prover_model_save_path: Path = Path(
            self.get_prover_model_name(iteration, checkpoint_dir)
        )
        conjecturer_model_save_path: Path = Path(
            self.get_conjecturer_model_name(iteration, checkpoint_dir)
        )

        end_data_gen_time = time.time()

        logger.info(
            colored(
                f"STEP A: Data gen time: {end_data_gen_time - start_data_gen_time} seconds",
                "cyan",
                attrs=["bold"],
            )
        )
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "timing/step_A_data_gen_time(mins)": (
                        end_data_gen_time - start_data_gen_time
                    )
                    / 60,
                    "iteration": iteration,
                }
            )

        start_train_time = time.time()

        logger.info(colored("*" * 100, "cyan", attrs=["bold"]))
        logger.info(
            colored(
                f"STEP B: TRAINING for iteration {iteration}", "cyan", attrs=["bold"]
            )
        )
        logger.info(colored("*" * 100, "cyan", attrs=["bold"]))

        freeze_conjecturer = self.config.freeze_conjecturer
        if not self.config.parameter_sharing:
            if (
                iteration < self.config.num_conjecturer_warmup_rounds
                or self.config.freeze_prover
            ):
                # If you are in a conjecturer warmup round, you freeze the prover
                freeze_prover = True

                # If we are freezing the prover, then the prover_save_path is the same as current path
                prover_model_save_path = Path(
                    self.config.prover_model_config.model_name
                )
            else:
                freeze_prover = False

            if freeze_conjecturer:
                # for updating purposes
                conjecturer_model_save_path = Path(
                    self.config.conjecturer_model_config.model_name
                )

        else:
            # You can't freeze the models if they are sharing params!
            freeze_prover = False
            assert (
                not freeze_conjecturer
            ), "You can't freeze the models if they are sharing params!"

        if self.config.retrain_prover_from_scratch:
            # We need to set the prover config model name to the original
            self.config.prover_model_config.model_name = self.starting_prover_model_path
        if self.config.retrain_conjecturer_from_scratch:
            # We need to set the conjecturer config model name to the original
            self.config.conjecturer_model_config.model_name = (
                self.starting_conjecturer_model_path
            )

        # Now you basically have the paths that you will save the conjecturer and prover models to
        # prover_model_save_path and conjecturer_model_save_path
        # If both exist, then you can just load them and move on

        if not self.check_if_models_exists(
            prover_model_save_path=Path(prover_model_save_path),
            conjecturer_model_save_path=Path(conjecturer_model_save_path),
            iteration=iteration,
        ):
            # We do not have a checkpoint of the models(s), so we train them
            cost = train_prover_and_conjecturer(
                iteration=iteration,
                checkpoint_dir=self.config.checkpoint_dir,
                # Prover information
                prover_dataset_path=self.prover_dataset_load_path,
                prover_config=self.config.prover_model_config,
                prover_iterations_in_buffer=self.config.prover_iterations_in_buffer,
                conjecture_multiplier=self.config.conjecture_multiplier,
                num_prover_train_examples=self.config.num_train_examples,
                # Conjecturer information
                conjecturer_dataset_path=self.conjecturer_dataset_load_path,
                conjecturer_config=self.config.conjecturer_model_config,
                conjecturer_iterations_in_buffer=self.config.conjecturer_iterations_in_buffer,
                # Shared information
                prover_model_save_path=str(prover_model_save_path),
                conjecturer_model_save_path=str(conjecturer_model_save_path),
                training_config=self.config.training_config,
                resources_config=self.config.training_resources_config,
                wandb_run=self.wandb_run,
                stp_round=iteration,
                parameter_sharing=self.config.parameter_sharing,
                freeze_prover=freeze_prover,
                freeze_conjecturer=freeze_conjecturer,
                statement_selection_mode=self.config.statement_selection_mode,
                # guide specific
                guide=guide,
                guide_resources_config=self.config.guide_resources_config,
            )

            self.total_cost += cost
        else:
            logger.info(
                colored(
                    f"We already have the model for iteration {iteration} checkpointed, so we move on.",
                    "cyan",
                    attrs=["bold"],
                )
            )

        self.config.prover_model_config.model_name = str(prover_model_save_path)
        self.config.conjecturer_model_config.model_name = str(
            conjecturer_model_save_path
        )

        end_train_time = time.time()

        # We will periodically check the parallel jobs
        self.check_parallel_jobs()

        logger.info(
            colored(
                f"STEP B: Train time: {end_train_time - start_train_time} seconds",
                "cyan",
                attrs=["bold"],
            )
        )
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "timing/step_B_train_time(mins)": (
                        end_train_time - start_train_time
                    )
                    / 60,
                    "iteration": iteration,
                }
            )

        start_eval_time = time.time()

        logger.info(colored("*" * 100, "cyan", attrs=["bold"]))
        logger.info(
            colored(
                f"STEP C: EVALUATION for iteration {iteration}", "cyan", attrs=["bold"]
            )
        )
        logger.info(colored("*" * 100, "cyan", attrs=["bold"]))

        save_proofs_path: str = str(
            eval_dir
            / f"eval_proofs_end_of_iteration_{iteration}.{self.config.save_data_extension}"
        )

        if not self.config.eval_datasets:
            logger.info(
                colored(
                    "No eval datasets configured, skipping evaluation",
                    "cyan",
                    attrs=["bold"],
                )
            )
        elif iteration % self.config.eval_every != 0 or iteration == 0:
            logger.info(
                colored(
                    f"We are not evaluating this iteration as we only eval every {self.config.eval_every} iteration",
                    "cyan",
                    attrs=["bold"],
                )
            )
        elif not Path(save_proofs_path).exists():
            if self.config.eval_in_seperate_job:
                self.check_parallel_jobs(block=True)

                assert (
                    len(self.eval_job_queue) == 0
                ), "We should have no eval jobs running"
                eval_executor = get_submitit_executor(example_get_master_running_config())
                eval_job = eval_executor.submit(
                    evaluate_prover,
                    prover_config=self.config.prover_model_config,
                    gen_resources_config=self.config.eval_gen_resources_config,
                    eval_datasets=self.config.eval_datasets,
                    verifier_address=self.config.verification_address,
                    best_of_n=self.config.eval_best_of_n,
                    verification_resources_config=self.config.eval_verification_resources_config,
                    wandb_run=None,  # We set this to none as we want logging to be handled in this master process
                    save_proofs_path=save_proofs_path,
                    iteration_metadata=iteration_metadata,
                )
                self.eval_job_queue.append(eval_job)

            else:
                # We are not running the evaluation in a separate job, so we need to do it here
                result: List[Dict[str, Any]] = evaluate_prover(
                    prover_config=self.config.prover_model_config,
                    gen_resources_config=self.config.eval_gen_resources_config,
                    eval_datasets=self.config.eval_datasets,
                    verifier_address=self.config.verification_address,
                    best_of_n=self.config.eval_best_of_n,
                    verification_resources_config=self.config.eval_verification_resources_config,
                    wandb_run=None,  # We set this to none as we want logging to be handled in this master process
                    save_proofs_path=save_proofs_path,
                    iteration_metadata=iteration_metadata,
                )

                if self.wandb_run is not None:
                    for log_item in result:
                        for key, value in log_item.items():
                            if isinstance(value, Figure):
                                self.wandb_run.log({key: wandb.Image(value)})
                            else:
                                self.wandb_run.log({key: value})

        else:
            logger.info(
                colored(
                    f"We already have the eval proofs for iteration {iteration} checkpointed, so we move on.",
                    "cyan",
                    attrs=["bold"],
                )
            )

        end_eval_time = time.time()

        logger.info(
            colored(
                f"STEP C: Eval time: {end_eval_time - start_eval_time} seconds",
                "cyan",
                attrs=["bold"],
            )
        )
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "timing/step_C_eval_time(mins)": (end_eval_time - start_eval_time)
                    / 60,
                    "iteration": iteration,
                }
            )

        end_iteration_time = time.time()

        logger.info(
            colored(
                f"Iteration {iteration} time: {end_iteration_time - start_iteration_time} seconds",
                "red",
                attrs=["bold"],
            )
        )
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "timing/iteration_time(mins)": (
                        end_iteration_time - start_iteration_time
                    )
                    / 60,
                    "iteration": iteration,
                }
            )


class PipelineRunnerSketchDecomposition(PipelineRunnerStandard):
    """Decomposition self-play pipeline (NEW; selected via pipeline_class).

    Same three-step structure as ``PipelineRunnerStandard`` but STEP A generates + Lean-verifies
    decomposition SKETCHES (helper ``lemma ... := by sorry`` + a glue theorem) via
    ``sketch_data_gen`` instead of conjectures, and STEP B trains the PROVER ONLY — the decomposer
    (conjecturer slot) is always frozen. A target leaves the pool when it is solved either directly
    by the prover or by decomposition. Reuses all of ``PipelineRunnerStandard``'s helper methods;
    the standard runners are untouched.
    """

    # decomposition_imp opt-in (the PipelineRunnerSketchDecompositionImp subclass sets this True):
    # STEP A extracts lemmas from EVERY structurally-valid sketch (valid AND invalid under the
    # pinned-target Lean check), dedups them by EXACT statement match, and disables the target-copy
    # filter. False = standard decomposition (unchanged).
    _imp_mode: bool = False

    def _sketch_buffer_file(self, iteration: int) -> Path:
        return (
            Path(self.config.checkpoint_dir)
            / f"iteration_{iteration}"
            / "sketch_train_buffer.pkl"
        )

    def _load_sketch_buffer(self, iteration: int) -> list:
        """Load the persistent complete-sketch accumulation buffer from the PREVIOUS iteration dir
        (restored from the backup on resume). Empty on a fresh run / first iteration."""
        prev = self._sketch_buffer_file(iteration - 1)
        if prev.exists():
            try:
                with open(prev, "rb") as f:
                    return list(pickle.load(f))
            except Exception as e:  # a corrupt buffer must never kill the run
                logger.warning(f"[sketch-batched] failed to load buffer {prev}: {e}")
        return []

    def _save_sketch_buffer(self, iteration: int, buffer: list) -> None:
        """Persist the accumulation buffer INSIDE this iteration's dir so it is backed up with the
        iteration and restored on resume."""
        cur = self._sketch_buffer_file(iteration)
        cur.parent.mkdir(parents=True, exist_ok=True)
        tmp = cur.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(buffer, f)
        os.replace(tmp, cur)

    def run_iteration(self, iteration: int):
        start_iteration_time = time.time()
        start_data_gen_time = time.time()

        logger.info(colored("*" * 100, "cyan", attrs=["bold"]))
        logger.info(
            colored(
                f"STEP A: SKETCH DATA GENERATION for iteration {iteration}",
                "cyan",
                attrs=["bold"],
            )
        )
        logger.info(colored("*" * 100, "cyan", attrs=["bold"]))

        self.check_parallel_jobs()

        checkpoint_dir = Path(self.config.checkpoint_dir) / f"iteration_{iteration}"
        eval_dir = Path(self.config.checkpoint_dir) / "eval_proofs"
        eval_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        conjecturer_dataset_save_path = (
            checkpoint_dir / self.get_conjecturer_dataset_name(iteration)
        )
        prover_dataset_save_path = checkpoint_dir / self.get_prover_dataset_name(iteration)

        # Decomposition analysis artifacts: a cumulative curated dataset of VALID sketches
        # (sketch_dataset_{i}) and a full per-iteration dump of EVERY generated sketch
        # (all_sketches_{i}.json). The curated dataset continues from the previous iteration.
        sketch_dataset_save_path = (
            checkpoint_dir / f"sketch_dataset_{iteration}.{self.config.save_data_extension}"
        )
        all_sketches_save_path = checkpoint_dir / f"all_sketches_{iteration}.json"
        _prev_sketch = (
            Path(self.config.checkpoint_dir)
            / f"iteration_{iteration - 1}"
            / f"sketch_dataset_{iteration - 1}.{self.config.save_data_extension}"
        )
        sketch_dataset_path = str(_prev_sketch) if _prev_sketch.exists() else None

        iteration_metadata: IterationMetadata | None = None
        if not self.check_if_datasets_exist(checkpoint_dir, iteration):
            iteration_metadata = sketch_data_gen(
                sketch_generator_config=self.config.conjecturer_model_config,
                prover_config=self.config.prover_model_config,
                prover_dataset_path=self.prover_dataset_load_path,
                conjecturer_dataset_path=self.conjecturer_dataset_load_path,
                iteration=iteration,
                sketches_per_statement=self.config.conjectures_per_statement,
                proofs_per_sample=self.config.proofs_per_sample,
                lemma_proof_attempts=getattr(self.config, "lemma_proof_attempts", None),
                subsample_target_statements=self.config.subsample_target_statements,
                sketch_recursion_depth=getattr(self.config, "sketch_recursion_depth", 1),
                sketches_per_lemma=getattr(self.config, "sketches_per_lemma", 8),
                max_lemmas_to_recurse=getattr(self.config, "max_lemmas_to_recurse", None),
                current_num_generations=self.total_num_generations,
                gen_resources_config=self.config.gen_resources_config,
                statement_selection_mode=self.config.statement_selection_mode,
                conjecturer_dataset_save_path=str(conjecturer_dataset_save_path),
                prover_dataset_save_path=str(prover_dataset_save_path),
                sketch_dataset_path=sketch_dataset_path,
                sketch_dataset_save_path=str(sketch_dataset_save_path),
                all_sketches_save_path=str(all_sketches_save_path),
                verifier_address=self.config.verification_address,
                verifier_timeout=self.config.verifier_timeout,
                verification_resources_config=self.config.verification_resources_config,
                num_master_verification_workers=self.config.num_master_verification_workers,
                verification_memory_limit=self.config.verification_memory_limit,
                across_node=self.config.across_node,
                across_node_dir=self.config.across_node_dir,
                across_node_poll_seconds=self.config.across_node_poll_seconds,
                cross_iter_harvest=(
                    os.environ.get("SGS_CROSS_ITER_HARVEST") == "1"
                    or getattr(self.config, "cross_iter_harvest", False)
                ),
                harvest_state_path=str(
                    Path(self.config.checkpoint_dir)
                    / f"iteration_{iteration - 1}"
                    / "harvest_state.pkl"
                ),
                harvest_state_save_path=str(checkpoint_dir / "harvest_state.pkl"),
                harvest_per_target_cap=int(
                    os.environ.get(
                        "SGS_HARVEST_CAP", getattr(self.config, "harvest_per_target_cap", 1)
                    )
                ),
                imp_mode=self._imp_mode,
                store_structural_sketches=getattr(
                    self.config, "sketch_train_on_structural", False
                ),
                wandb_run=self.wandb_run,
            )
            self.total_num_generations = iteration_metadata.total_num_generations  # type: ignore
            assert (
                self.total_num_generations is not None
            ), "Total num generations should be set"
        else:
            logger.info(
                colored(
                    f"We already have the datasets for iteration {iteration} checkpointed, so we move on.",
                    "cyan",
                    attrs=["bold"],
                )
            )

        self.check_parallel_jobs()

        self.conjecturer_dataset_load_path = str(conjecturer_dataset_save_path)
        self.prover_dataset_load_path = str(prover_dataset_save_path)

        prover_model_save_path: Path = Path(
            self.get_prover_model_name(iteration, checkpoint_dir)
        )

        end_data_gen_time = time.time()
        logger.info(
            colored(
                f"STEP A: Sketch data gen time: {end_data_gen_time - start_data_gen_time} seconds",
                "cyan",
                attrs=["bold"],
            )
        )
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "timing/step_A_data_gen_time(mins)": (
                        end_data_gen_time - start_data_gen_time
                    )
                    / 60,
                    "iteration": iteration,
                }
            )

        # ------------------------------ STEP B: TRAIN (prover only) ------------------------------
        start_train_time = time.time()
        logger.info(colored("*" * 100, "cyan", attrs=["bold"]))
        logger.info(
            colored(
                f"STEP B: TRAINING (prover only, decomposer frozen) for iteration {iteration}",
                "cyan",
                attrs=["bold"],
            )
        )
        logger.info(colored("*" * 100, "cyan", attrs=["bold"]))

        # The decomposer occupies the conjecturer slot. In the FROZEN baseline its save path stays
        # the base model. When train_sketch_generator=True it is TRAINED (weighted SFT on the valid
        # sketches), so its save path is the per-iteration checkpoint.
        train_sketch = getattr(self.config, "train_sketch_generator", False)
        sketch_mode = getattr(self.config, "sketch_reward_mode", "soft_min")
        batched = train_sketch and sketch_mode in ("completeness_batched", "solverate_hard_batched")

        # ---- batched completeness training: accumulate the COMPLETE sketches across iterations and
        # ---- only update the sketch generator once a full batch (sketch_batch_threshold) is ready.
        sketch_train_data = None
        do_sketch_update = train_sketch
        sketch_buffer = []
        if batched:
            this_iter_complete = prepare_sketch_generator_train_data(
                sketch_dataset_path=str(sketch_dataset_save_path),
                conjecturer_config=self.config.conjecturer_model_config,
                beta=getattr(self.config, "sketch_reward_beta", 1.0),
                standardize=getattr(self.config, "sketch_reward_standardize", True),
                mode=sketch_mode,
                completion_upper=getattr(self.config, "sketch_completion_upper", 1.0),
                prover_rate_upper=getattr(self.config, "sketch_prover_rate_upper", 0.5),
                iterations_in_buffer=self.config.conjecturer_iterations_in_buffer,
                iteration=iteration,
                wandb_run=self.wandb_run,
            )
            sketch_buffer = self._load_sketch_buffer(iteration)
            sketch_buffer.extend(this_iter_complete)
            threshold = int(getattr(self.config, "sketch_batch_threshold", 16))
            do_sketch_update = len(sketch_buffer) >= threshold
            if do_sketch_update:
                sketch_train_data = list(sketch_buffer)
            logger.info(
                colored(
                    f"[sketch-batched] iter {iteration}: +{len(this_iter_complete)} complete "
                    f"sketch(es) -> buffer {len(sketch_buffer)}/{threshold} -> "
                    f"{'TRAIN + drain' if do_sketch_update else 'accumulate (skip sketch update)'}",
                    "cyan",
                    attrs=["bold"],
                )
            )
            if self.wandb_run is not None:
                self.wandb_run.log(
                    {
                        "sketch_training/buffer_size": len(sketch_buffer),
                        "sketch_training/buffer_threshold": threshold,
                        "sketch_training/buffer_added_this_iter": len(this_iter_complete),
                        "sketch_training/sketch_update_fired": int(do_sketch_update),
                        "iteration": iteration,
                    }
                )
        elif train_sketch:
            sketch_train_data = prepare_sketch_generator_train_data(
                sketch_dataset_path=str(sketch_dataset_save_path),
                conjecturer_config=self.config.conjecturer_model_config,
                beta=getattr(self.config, "sketch_reward_beta", 1.0),
                standardize=getattr(self.config, "sketch_reward_standardize", True),
                group_norm=getattr(self.config, "sketch_reward_group_norm", False),
                mode=sketch_mode,
                iterations_in_buffer=self.config.conjecturer_iterations_in_buffer,
                iteration=iteration,
                wandb_run=self.wandb_run,
            )
            # No sketch training data this iteration (e.g. group_norm dropped every zero-variance
            # group, or no valid sketches) => SKIP the sketch update and carry the current generator
            # forward, instead of writing an empty/broken conjecturer checkpoint that next iteration's
            # sketch-gen vLLM load would reject (see sgs-pickle-argskwargs-crash).
            if not sketch_train_data:
                do_sketch_update = False

        # On a SKIP iteration (batched accumulation OR a non-batched empty-data iteration) we carry
        # the sketch generator forward unchanged: if it is already a local checkpoint we materialize
        # it into this iteration's dir (empty-data finetune => copytree in finetune_model) so the
        # iteration stays a self-contained resume point; if it is still the base (HF) model we leave
        # it frozen (no per-iteration conjecturer checkpoint -> the backup falls back to prover-only
        # for these early iterations).
        current_sketch_is_local = os.path.isdir(
            self.config.conjecturer_model_config.model_name
        )
        carry_forward_sketch = (not do_sketch_update) and current_sketch_is_local
        if carry_forward_sketch and sketch_train_data is None:
            sketch_train_data = []  # empty => finetune_model copytrees the current model forward

        if do_sketch_update or carry_forward_sketch:
            conjecturer_model_save_path = Path(
                self.get_conjecturer_model_name(iteration, str(checkpoint_dir))
            )
        else:
            conjecturer_model_save_path = Path(
                self.config.conjecturer_model_config.model_name
            )
        freeze_conjecturer_this_iter = not (do_sketch_update or carry_forward_sketch)

        freeze_prover = self.config.freeze_prover
        if freeze_prover:
            prover_model_save_path = Path(self.config.prover_model_config.model_name)

        if self.config.retrain_prover_from_scratch:
            self.config.prover_model_config.model_name = self.starting_prover_model_path

        if not self.check_if_models_exists(
            prover_model_save_path=Path(prover_model_save_path),
            conjecturer_model_save_path=Path(conjecturer_model_save_path),
            iteration=iteration,
        ):
            cost = train_prover_and_conjecturer(
                iteration=iteration,
                checkpoint_dir=self.config.checkpoint_dir,
                prover_dataset_path=self.prover_dataset_load_path,
                prover_config=self.config.prover_model_config,
                prover_iterations_in_buffer=self.config.prover_iterations_in_buffer,
                conjecture_multiplier=self.config.conjecture_multiplier,
                num_prover_train_examples=self.config.num_train_examples,
                conjecturer_dataset_path=self.conjecturer_dataset_load_path,
                conjecturer_config=self.config.conjecturer_model_config,
                conjecturer_iterations_in_buffer=self.config.conjecturer_iterations_in_buffer,
                prover_model_save_path=str(prover_model_save_path),
                conjecturer_model_save_path=str(conjecturer_model_save_path),
                training_config=self.config.training_config,
                resources_config=self.config.training_resources_config,
                wandb_run=self.wandb_run,
                stp_round=iteration,
                parameter_sharing=False,
                freeze_prover=freeze_prover,
                freeze_conjecturer=freeze_conjecturer_this_iter,
                sketch_train_data=sketch_train_data,
                statement_selection_mode=self.config.statement_selection_mode,
                guide=None,
                guide_resources_config=None,
            )
            self.total_cost += cost
        else:
            logger.info(
                colored(
                    f"We already have the model for iteration {iteration} checkpointed, so we move on.",
                    "cyan",
                    attrs=["bold"],
                )
            )

        self.config.prover_model_config.model_name = str(prover_model_save_path)
        if do_sketch_update or carry_forward_sketch:
            # Next iteration generates sketches with the (freshly trained or carried-forward) sketch
            # generator, now materialized in this iteration's self-contained checkpoint dir.
            self.config.conjecturer_model_config.model_name = str(
                conjecturer_model_save_path
            )
        # else: the sketch generator stays what it was (base model in the early window before the
        # first batch triggers, or the last trained checkpoint) — unchanged this iteration.

        # Persist the accumulation buffer INSIDE this iteration's dir so it is backed up with the
        # iteration and restored on resume (drained after a sketch update, else the grown buffer).
        if batched:
            self._save_sketch_buffer(
                iteration, [] if do_sketch_update else sketch_buffer
            )

        end_train_time = time.time()
        self.check_parallel_jobs()
        logger.info(
            colored(
                f"STEP B: Train time: {end_train_time - start_train_time} seconds",
                "cyan",
                attrs=["bold"],
            )
        )
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "timing/step_B_train_time(mins)": (
                        end_train_time - start_train_time
                    )
                    / 60,
                    "iteration": iteration,
                }
            )

        # ------------------------------ STEP C: EVAL (optional) ------------------------------
        start_eval_time = time.time()
        save_proofs_path: str = str(
            eval_dir
            / f"eval_proofs_end_of_iteration_{iteration}.{self.config.save_data_extension}"
        )
        if not self.config.eval_datasets:
            logger.info(
                colored(
                    "No eval datasets configured, skipping evaluation",
                    "cyan",
                    attrs=["bold"],
                )
            )
        elif iteration % self.config.eval_every != 0 or iteration == 0:
            logger.info(
                colored(
                    f"We are not evaluating this iteration as we only eval every {self.config.eval_every} iteration",
                    "cyan",
                    attrs=["bold"],
                )
            )
        elif not Path(save_proofs_path).exists():
            if self.config.eval_in_seperate_job:
                self.check_parallel_jobs(block=True)
                assert len(self.eval_job_queue) == 0, "We should have no eval jobs running"
                eval_executor = get_submitit_executor(example_get_master_running_config())
                eval_job = eval_executor.submit(
                    evaluate_prover,
                    prover_config=self.config.prover_model_config,
                    gen_resources_config=self.config.eval_gen_resources_config,
                    eval_datasets=self.config.eval_datasets,
                    verifier_address=self.config.verification_address,
                    best_of_n=self.config.eval_best_of_n,
                    verification_resources_config=self.config.eval_verification_resources_config,
                    wandb_run=None,
                    save_proofs_path=save_proofs_path,
                    iteration_metadata=iteration_metadata,
                )
                self.eval_job_queue.append(eval_job)
            else:
                result: List[Dict[str, Any]] = evaluate_prover(
                    prover_config=self.config.prover_model_config,
                    gen_resources_config=self.config.eval_gen_resources_config,
                    eval_datasets=self.config.eval_datasets,
                    verifier_address=self.config.verification_address,
                    best_of_n=self.config.eval_best_of_n,
                    verification_resources_config=self.config.eval_verification_resources_config,
                    wandb_run=None,
                    save_proofs_path=save_proofs_path,
                    iteration_metadata=iteration_metadata,
                )
                if self.wandb_run is not None:
                    for log_item in result:
                        for key, value in log_item.items():
                            if isinstance(value, Figure):
                                self.wandb_run.log({key: wandb.Image(value)})
                            else:
                                self.wandb_run.log({key: value})

        end_eval_time = time.time()
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "timing/step_C_eval_time(mins)": (end_eval_time - start_eval_time) / 60,
                    "iteration": iteration,
                }
            )

        end_iteration_time = time.time()
        logger.info(
            colored(
                f"Iteration {iteration} time: {end_iteration_time - start_iteration_time} seconds",
                "red",
                attrs=["bold"],
            )
        )
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "timing/iteration_time(mins)": (
                        end_iteration_time - start_iteration_time
                    )
                    / 60,
                    "iteration": iteration,
                }
            )


class PipelineRunnerSketchDecompositionImp(PipelineRunnerSketchDecomposition):
    """decomposition_imp self-play pipeline (NEW; selected via pipeline_class).

    Identical to ``PipelineRunnerSketchDecomposition`` (frozen decomposer, prover-only training)
    except STEP A runs ``sketch_data_gen`` with ``imp_mode=True``:

      * lemmas are extracted from EVERY structurally-valid sketch, not only the Lean-valid ones,
        so the prover attempts helper lemmas coming from BOTH valid and invalid sketches;
      * lemmas are deduplicated by EXACT statement match (SGS-style), not the normalized signature;
      * the target==lemma (target-copy) filter is disabled.

    The pinned-target Lean check still selects the VALID sketches used for the
    ``solved_by_decomposition`` accounting (step 8 is unchanged). Everything else -- proving,
    HARD training slice, saving, metrics, STEP B prover training -- is inherited unchanged.
    """

    _imp_mode: bool = True


def run_pipeline(pipeline_config: PipelineConfig):
    pipeline: PipelineRunner = eval(pipeline_config.pipeline_class)(pipeline_config)
    pipeline.run()


# This will automatically reschedule jobs that are preemted
class RunPipelineCheckpointable(submitit.helpers.Checkpointable):
    def __call__(self, pipeline_config: PipelineConfig) -> None:
        pipeline: PipelineRunner = eval(pipeline_config.pipeline_class)(pipeline_config)
        pipeline.run()

    def checkpoint(self, *args, **kwargs):
        """
        Override checkpoint to only allow the main process to checkpoint.
        Child processes spawned by ProcessPoolExecutor should not try to checkpoint.
        """
        current_process = mp.current_process()

        # Only checkpoint if we're in the main process
        if current_process.name != "MainProcess":
            print(
                f"Checkpoint signal received in child process '{current_process.name}' "
                f"(pid={current_process.pid}). Skipping checkpoint - only main process should handle this."
            )
            # Return None to indicate we should not requeue from this child process
            sys.exit(0)

        # We're in the main process, proceed with normal checkpointing
        print(
            "Checkpoint signal received in main process. Proceeding with checkpoint and requeue."
        )
        return super().checkpoint(*args, **kwargs)
