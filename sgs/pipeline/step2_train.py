"""
step2_train.py

Functions for second step of STP pipeline which involves training:
1. Train prover model
2. Train conjecturer model
3. Evaluate prover on held out set
4. Save models
"""

from typing import List, Dict, Tuple, Optional
import random
import logging
import time
import re
from pathlib import Path
import copy

import wandb
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from dataclasses import dataclass
import uuid
import torch
import json

from sgs.utils.gpu import free_torch_cache, wait_for_gpus_free
from sgs.pipeline.config import StatementSelectionMode
from sgs.data.dataset_types import (
    ProverDataset,
    ProverIterationData,
    Statement,
    ConjecturerDataset,
    Conjecture,
    StatementTag,
    ConjectureIterationData,
)
from sgs.models.model_types import (
    ConjecturerConfig,
    ResourcesConfig,
    ProverConfig,
    ConjecturerSetup,
    ModelConfig,
)
from sgs.training.training_types import TrainingConfig, TrainingSampleDatum
from sgs.training.train import finetune_model
from sgs.models.guide import Guide
from sgs.utils import SubmititCleanupExecutor
from sgs.utils import chunk_list

import math


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def length_reward(model_config, generation_tokens: List[int]) -> float:
    total_length = len(generation_tokens)

    gamma = 0.8
    start_negative_reward = model_config.max_tokens * gamma

    if total_length <= start_negative_reward:
        return 0.0

    negative_reward_interval = model_config.max_tokens - start_negative_reward
    if negative_reward_interval <= 0:
        return -1.0  # degenerate case

    amount_too_long = total_length - start_negative_reward
    reward = -1 * amount_too_long / negative_reward_interval

    return max(-1.0, reward)

def stp_proof_length_reward(proof_str: str) -> float:
    # This is the stp weighting on correct proofs, which acts on the character level
    return math.exp(-0.001 * len(proof_str))


def prepare_conjecturer_train_data(
    conjecturer_dataset_path: str,
    conjecturer_config: ConjecturerConfig,
    weight_by_review: bool,
    iteration: int,
    wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
    iterations_in_buffer: int = 1,  # We set this to 1 as we normally use most recent, if -1 then we use all the data
    reward_from_review_only: bool = False,
) -> List[Tuple[str, str, float, List[float], List[int], float, int]]:
    """
    Prepare the train data for the conjecturer

    This is easier than preparing the prover dataset as we simply train on all
    of the conjectures from the last round in the conjecturer dataset.

    Args:
        conjecturer_dataset_path: Path to conjecturer dataset
    """
    conjecturer_dataset = ConjecturerDataset.load(conjecturer_dataset_path)

    iter_nums = [x.iteration for x in conjecturer_dataset.iterations]
    # assert all different
    assert len(iter_nums) == len(set(iter_nums)), "Iterations must be different"

    # Now we must select the proofs to use
    iterations: List[ConjectureIterationData] = sorted(
        conjecturer_dataset.iterations, key=lambda x: x.iteration, reverse=True
    )
    assert (
        iterations[0].iteration >= iterations[-1].iteration
    ), "Iterations must be in reverse order"

    # Get the last `iterations_in_buffer` iterations
    if iterations_in_buffer == -1:
        # Use all the iterations!
        pass
    else:
        iterations = iterations[:iterations_in_buffer]

    conjectures: List[Conjecture] = [
        conjecture for iteration in iterations for conjecture in iteration.iter_data
    ]

    # Review the data if it has reviews
    conjectures_with_reviews: List[Tuple[Conjecture, float]] = []

    solve_rates: List[float] = [conjecture.solve_rate for conjecture in conjectures]  # type: ignore
    for solve_rate in solve_rates:
        assert solve_rate is not None, "All conjectures must have a solve rate"
        assert 0 < solve_rate < 1, "Solve rate must be between 0 and 1 non inclusive"

    if weight_by_review:
        num_conjectures_before_review = len(conjectures)
        # For each conjecture we have a review for each proof
        # So we take the average review over the proofs

        for conjecture in conjectures:
            # Get the average review over the proofs

            assert (
                len(conjecture.proofs) > 0
            ), "All conjectures must have at least one proof"
            for proof in conjecture.proofs:
                assert proof.review is not None, "All proofs must have a review"

            average_review = sum([proof.review for proof in conjecture.proofs]) / len(  # type: ignore
                conjecture.proofs
            )
            conjectures_with_reviews.append((conjecture, average_review))

        reviews = [review for _, review in conjectures_with_reviews]
        average_review = sum(reviews) / max(len(reviews), 1)

        review_rewards = reviews

        if wandb_run is not None:
            wandb_run.log(
                {
                    "conjectures/average_review": average_review,
                    "iteration": iteration,
                }
            )

            # Create a histogram of the reviews
            # Create histogram of reviews
            fig = plt.figure(figsize=(8, 6))
            plt.hist(reviews, bins=50)
            plt.xlabel("Review Score")
            plt.ylabel("Count")
            plt.title("Distribution of Conjecture Review Scores")

            # Log to wandb if available
            wandb_run.log(
                {
                    "conjectures/review_distribution": wandb.Image(fig),
                    "iteration": iteration,
                }
            )

            plt.close()

            wandb_run.log(
                {
                    "conjectures/num_conjectures_before_review": num_conjectures_before_review,
                    "iteration": iteration,
                }
            )
    else:
        review_rewards = [1.0] * len(conjectures)

    assert len(review_rewards) == len(solve_rates)

    # Now we will get the rewards
    solve_rate_rewards = [1 - solve_rate for solve_rate in solve_rates]
    average_solve_rate_reward = sum(solve_rate_rewards) / max(
        len(solve_rate_rewards), 1
    )

    if wandb_run is not None:
        wandb_run.log(
            {
                "conjectures/average_solve_rate_reward": average_solve_rate_reward,
                "iteration": iteration,
            }
        )

    if reward_from_review_only:
        # Value-function variant: reward is the (value) review alone; the
        # (1 - solve_rate) difficulty factor is dropped.
        rewards = list(review_rewards)
    else:
        rewards = [
            review_reward * (1 - solve_rate)
            for review_reward, solve_rate in zip(review_rewards, solve_rates)
        ]

    average_reward = sum(rewards) / max(len(rewards), 1)

    if wandb_run is not None:
        wandb_run.log(
            {"conjectures/average_reward": average_reward, "iteration": iteration}
        )

    # Linearly project the reviews to the range [0, 1]
    min_reward = min(rewards)
    max_reward = max(rewards)
    if max_reward == min_reward:
        normalized_rewards = [1.0 for _ in rewards]
    else:
        normalized_rewards = [
            (reward - min_reward) / (max_reward - min_reward) for reward in rewards
        ]

    # --------- Take a break to do some logging --------- #

    if wandb_run is not None:
        fig = plt.figure(figsize=(8, 6))
        plt.hist(solve_rates, bins=50)
        plt.xlabel("Solve Rates")
        plt.ylabel("Count")
        plt.title("Distribution of Conjecture Solve Rates")
        wandb_run.log(
            {
                "conjectures/solve_rate_distribution": wandb.Image(fig),
                "iteration": iteration,
            }
        )

        plt.close()
        fig = plt.figure(figsize=(8, 6))
        plt.hist(rewards, bins=20)
        plt.xlabel("Rewards")
        plt.ylabel("Count")
        plt.title("Distribution of Conjecture Rewards")
        wandb_run.log(
            {
                "conjectures/reward_distribution": wandb.Image(fig),
                "iteration": iteration,
            }
        )
        plt.close()

        fig = plt.figure(figsize=(8, 6))
        plt.hist(normalized_rewards, bins=20)
        plt.xlabel("Normalized Rewards (0-1)")
        plt.ylabel("Count")
        plt.title("Distribution of Normalized Conjecture Rewards (0-1)")
        wandb_run.log(
            {
                "conjectures/normalized_reward_distribution": wandb.Image(fig),
                "iteration": iteration,
            }
        )
        plt.close()

    # --------------------------------------------------- #

    train_data: List[Tuple[str, str, float, List[float], List[int]]] = []

    assert len(conjectures) == len(
        normalized_rewards
    ), "Number of conjectures and normalized rewards must match"

    for conjecture, weight in zip(conjectures, normalized_rewards):
        assert any(
            proof.is_correct for proof in conjecture.proofs
        ), "All conjectures must have at least one correct proof"

        if conjecturer_config.setup == ConjecturerSetup.SEED_STATEMENT:
            assert conjecture.seed_proof is not None
            prompt = conjecturer_config.prompt_getter(
                seed_theorem=conjecture.seed_theorem,
                seed_proof=conjecture.seed_proof.proof_str,
                conjecturer_config=conjecturer_config,
            )
        elif conjecturer_config.setup in [
            ConjecturerSetup.TARGET_STATEMENT,
            ConjecturerSetup.TARGET_STATEMENT_ONLY_UNSOLVED,
        ]:
            prompt = conjecturer_config.prompt_getter(
                seed_theorem=conjecture.seed_theorem,
                conjecturer_config=conjecturer_config,
            )
        else:
            raise ValueError(f"Invalid conjecturer setup: {conjecturer_config.setup}")

        target = conjecture.conjecture_full_generation
        target_tokens = conjecture.conjecture_full_generation_tokens
        log_probs: List[float] = conjecture.conjecture_full_generation_logprobs  # type: ignore

        if conjecturer_config.dapo_length_penalty:
            len_reward = length_reward(
                conjecturer_config,
                target_tokens,
            )
            if len_reward < 0.0:
                weight = len_reward

        train_datum = TrainingSampleDatum(
            prompt_str=prompt,
            gen_str=target,
            reward=weight,
            advantage=float("nan"),   # For conjecturer, we do not calculate advantages for now
            log_prob_over_gen=log_probs,
            gen_tokens=target_tokens,
            group_id=str(uuid.uuid4())[:4],
            num_tokens_in_group=len(target_tokens),
        )

        train_data.append(train_datum)

    # Shuffle the data
    random.shuffle(train_data)

    return train_data


def prepare_prover_train_data(
    prover_dataset_path: str,
    iterations_in_buffer: int,  # If -1 then we use all the data
    model_config: ProverConfig,
    num_train_examples: Optional[int] = None,
    statement_selection_mode: Optional[StatementSelectionMode] = None,
    conjecture_multiplier: Optional[int] = None,
    using_groups: bool = False,
) -> Tuple[List[Tuple[str, str, float, List[float], List[int]]], Dict]:
    """
    Prepare the train data for the prover

    Args:
        prover_dataset_path: Path to dataset we use to train the prover so far
        iterations_in_buffer: Number of iterations to train on
        num_train_examples: Number of examples to train on (can have repeat statements with different proofs)
            If None then we use all of the data that we have
        conjecture_multiplier: Multiplier for number of conjectures to statements in final dataset
            If None then we use all of the data that we have
    """

    logger.info("=" * 100)
    logger.info("Preparing prover train data")
    logger.info(f"Loading prover dataset from {prover_dataset_path}")
    logger.info("=" * 100)
    prover_dataset = ProverDataset.load(prover_dataset_path)

    to_log = {}

    iter_nums = [x.iteration for x in prover_dataset.iterations]
    # assert all different
    assert len(iter_nums) == len(set(iter_nums)), "Iterations must be different"

    # Now we must select the proofs to use
    iterations: List[ProverIterationData] = sorted(
        prover_dataset.iterations, key=lambda x: x.iteration, reverse=True
    )
    assert (
        iterations[0].iteration >= iterations[-1].iteration
    ), "Iterations must be in reverse order"

    if iterations_in_buffer == -1:
        # We use all the data!
        pass
    else:
        # Get the last `iterations_in_buffer` iterations
        iterations = iterations[:iterations_in_buffer]

    # Combine to get all statements
    target_statements: List[Statement] = [
        statement
        for iteration in iterations
        for statement in iteration.iter_data
        if statement.tag == StatementTag.TARGET.value
    ]
    



    # Random shuffle statements
    random.shuffle(target_statements)

    chosen_target_statements: Dict[str, Statement] = {}
    # Go through all the statements and add all of the proofs
    for statement in target_statements:
        if statement.theorem in chosen_target_statements:
            # Add proofs to the existing statement
            existing_statement = chosen_target_statements[statement.theorem]
            # Dedup
            existing_statement.proofs = list(
                set(existing_statement.proofs + statement.proofs)
            )
        else:
            chosen_target_statements[statement.theorem] = statement

    # Then go through and prune one by one. The problems with the most proofs get pruned first
    if num_train_examples is not None:
        chosen_target_statements = prune_dict(
            chosen_target_statements, num_train_examples
        )

    # Now we must select the conjectures to use
    conjecture_statements: List[Statement] = [
        statement
        for iteration in iterations
        for statement in iteration.iter_data
        if statement.tag == StatementTag.CONJECTURE.value
    ]
    chosen_conjectures: Dict[str, Statement] = {}
    for statement in conjecture_statements:
        if statement.theorem in chosen_conjectures:
            # Add proofs to the existing statement
            existing_statement = chosen_conjectures[statement.theorem]
            # Dedup
            existing_statement.proofs = list(
                set(existing_statement.proofs + statement.proofs)
            )
        else:
            chosen_conjectures[statement.theorem] = statement

    # Now combine all the values into a single list
    train_statements = list(chosen_target_statements.values()) + list(
        chosen_conjectures.values()
    )

    if statement_selection_mode == StatementSelectionMode.LESS_16_PROOFS:
        # We do something a bit different here

        assert not using_groups, "Using groups is not supported with statement selection mode LESS_16_PROOFS"

        statements_that_were_conjectured = [
            statement for statement in train_statements if statement.tag == StatementTag.CONJECTURE.value
        ]

        train_statements = []
        # now we will actually get the target statements from the last three iterations
        current_iteration = iterations[0].iteration

        num_proofs_in_this_iteration = 0
        num_proofs_in_prev_iterations = 0
        num_proofs_in_prev_prev_iterations = 0
        for statement in prover_dataset.target_statements.values():

            valid_proofs = [x for x in statement.proofs if x.is_correct]
            if len(valid_proofs) >= 0:
                # Create a copy of the statement
                new_statement = copy.deepcopy(statement)
                proofs_in_last_three_iterations = [x for x in valid_proofs if x.iteration_created > current_iteration - 3]

                for proof in proofs_in_last_three_iterations:
                    if proof.iteration_created == current_iteration:
                        num_proofs_in_this_iteration += 1
                    elif proof.iteration_created == current_iteration - 1:
                        num_proofs_in_prev_iterations += 1
                    elif proof.iteration_created == current_iteration - 2:
                        num_proofs_in_prev_prev_iterations += 1

                if len(proofs_in_last_three_iterations) > 0:
                    new_statement.proofs = proofs_in_last_three_iterations
                    train_statements.append(new_statement)

        train_statements += statements_that_were_conjectured

        to_log = to_log | {
            "data_gen/K2_num_proofs_in_this_iteration": num_proofs_in_this_iteration,
            "data_gen/K2_num_proofs_in_prev_iterations": num_proofs_in_prev_iterations,
            "data_gen/K2_num_proofs_in_prev_prev_iterations": num_proofs_in_prev_prev_iterations,
        }
    

    logging.info("-" * 100)
    logging.info(
        f"Number of target statements proof pairs in prover training set: {len(chosen_target_statements)}"
    )
    logging.info(
        f"Number of conjectures proof pairs in prover training set: {len(chosen_conjectures)}"
    )
    logging.info("-" * 100)


    # And shuffle
    random.shuffle(train_statements)

    grouped_train_data: List[List[Tuple[str, str, float, List[float], List[int]]]] = []

    num_proofs_with_try = 0
    num_proofs_under_1000_chars = 0
    total_num_proofs = 0
    num_length_penalized = 0
    num_double_lean_penalized = 0

    num_train_statements = len(train_statements)
    for statement in train_statements:
        group_train_data: List[Tuple[str, str, float, List[float], List[int]]] = []

        group_id = str(uuid.uuid4())[:4]
        for proof in statement.proofs:
            if not using_groups:
                if not proof.is_correct:
                    # There is nothing to learn from incorrect proofs so continue
                    continue

            if proof.is_correct:
                weight = 1.0  # Correct proofs get positive weight
            else:
                weight = 0.0

            prompt = model_config.prompt_getter(
                header=statement.header, theorem=statement.theorem
            )
            target = proof.full_generation

            total_num_proofs += 1

            # Now lets see how long that wretched proof string is
            proof_str = proof.proof_str
            # Need to strip out the comments?
            # Coments start with \-- and end with -\
            proof_str = re.sub(r"/-[\s\S]*?-/", "", proof_str)
            proof_str = re.sub(r"--.*", "", proof_str)

            proof_len = len(proof_str)

            if model_config.penalize_long_proof_str_over_1000:

                if proof_len > 1000:
                    weight = 0.0

                    if not using_groups:
                        continue


            if proof_len <= 1000:
                num_proofs_under_1000_chars += 1


            if model_config.penalize_try:
                if "try" in proof_str:
                    # We do not want the model to get into habbit of always using try
                    num_proofs_with_try += 1
                    weight = 0.0

                    if not using_groups:
                        continue

            if model_config.dapo_length_penalty:
                len_reward = length_reward(
                    model_config, 
                    proof.full_generation_tokens, 
                )

                if len_reward < 0.0:
                    # We are too long
                    weight = len_reward
                    num_length_penalized += 1

            if model_config.stp_length_penalty:
                full_proof_str = proof.proof_str
                stp_len_weight = stp_proof_length_reward(full_proof_str)

                if weight == 1.0:
                    # This means so far the proof is correct, so we will reduce to weight to stp_len_weight
                    weight = stp_len_weight


            if model_config.penalize_double_lean:
                num_lean4_in_target = target.count("```lean4")
                if num_lean4_in_target > 1:
                    num_double_lean_penalized += 1
                    weight = 0.0

                    if not using_groups:
                        continue

            group_train_data.append(
                {
                    "prompt_str": prompt,
                    "gen_str": target,
                    "reward": weight,
                    "log_prob_over_gen": proof.full_generation_logprobs,
                    "gen_tokens": proof.full_generation_tokens,
                    "group_id": group_id,
                }
            )

        group_train_datums = []

        # log the length penalized

        if all(x["reward"] == 0.0 for x in group_train_data):
            # Don't add, when we got rid of tries and too long, this problem has no correct proofs
            continue

        rewards = [x["reward"] for x in group_train_data]
        average_reward = sum(rewards) / len(rewards)
        std_reward = torch.tensor(rewards).std(unbiased=False).item()

        if using_groups:
            advantages = [(x["reward"] - average_reward) / (std_reward + 1e-6) for x in group_train_data]
        else:
            # If we are not using groups, then we do not have a notion of advantages
            advantages = [x["reward"] for x in group_train_data]

        tokens_in_group = sum([len(x["gen_tokens"]) for x in group_train_data])


        for i, traj_dict in enumerate(group_train_data):
            train_datum = TrainingSampleDatum(
                prompt_str=traj_dict["prompt_str"],
                gen_str=traj_dict["gen_str"],
                reward=traj_dict["reward"],
                advantage=advantages[i],
                log_prob_over_gen=traj_dict["log_prob_over_gen"],
                gen_tokens=traj_dict["gen_tokens"],
                group_id=group_id,
                num_tokens_in_group=tokens_in_group,
            )
            group_train_datums.append(train_datum)


        grouped_train_data.append(group_train_datums)

    # Shuffle the data
    random.shuffle(grouped_train_data)

    if using_groups:
        # Need to check that all the groups are the same size
        group_lengths = [len(group) for group in grouped_train_data]
        assert (
            len(set(group_lengths)) == 1
        ), f"All groups must have the same length, we got {set(group_lengths)}"

    # Now flatten the grouped train data
    train_data: List[TrainingSampleDatum] = []
    for group in grouped_train_data:
        train_data.extend(group)

    if not using_groups:
        # We don't need to preserve the grouped structure
        random.shuffle(train_data)

    if total_num_proofs == 0:
        percent_proofs_with_try = 0.0
        percent_num_proofs_under_1000_chars = 0.0
        percent_num_proofs_pass_pruning = 0.0
        percent_length_penalized = 0.0
        percent_double_lean_penalized = 0.0
    else:
        percent_proofs_with_try = num_proofs_with_try / total_num_proofs
        percent_num_proofs_under_1000_chars = num_proofs_under_1000_chars / total_num_proofs
        percent_num_proofs_pass_pruning = len(train_data) / total_num_proofs
        percent_length_penalized = num_length_penalized / total_num_proofs
        percent_double_lean_penalized = num_double_lean_penalized / total_num_proofs


    to_log = to_log | {
        "data_gen/num_proofs_with_try": num_proofs_with_try,
        "data_gen/percent_proofs_with_try": percent_proofs_with_try,
        "data_gen/percent_num_proofs_under_1000_chars": percent_num_proofs_under_1000_chars,
        "data_gen/num_proofs_pre_pruning": total_num_proofs,
        "data_gen/percent_num_proofs_pass_pruning": percent_num_proofs_pass_pruning,
        "data_gen/num_length_penalized": num_length_penalized,
        "data_gen/percent_length_penalized": percent_length_penalized,
        "data_gen/number_of_prover_train_samples_in_prepare_prover_train_data" : len(train_data),
        "data_gen/number_of_prover_statements_in_prepare_prover_train_data" : num_train_statements,
    }

    if model_config.penalize_double_lean:
        to_log["data_gen/num_double_lean_penalized"] = num_double_lean_penalized
        to_log["data_gen/percent_double_lean_penalized"] = percent_double_lean_penalized


    return train_data, to_log


def prune_dict(d: Dict[str, Statement], num_examples: int) -> Dict[str, Statement]:
    total_count = sum(len(x.proofs) for x in d.values())
    while total_count > num_examples:
        # Find the statement with the most proofs
        statement = max(d.values(), key=lambda x: len(x.proofs))
        # Prune one proof
        statement.proofs = statement.proofs[:-1]
        # If we have no proofs left, remove the statement
        if len(statement.proofs) == 0:
            del d[statement.theorem]
        total_count -= 1

    return d


logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# Sketch-generator (decomposition) training data
# ------------------------------------------------------------


def _sketch_soft_min_reward(solve_rates: List[float], beta: float) -> float:
    """Soft-min (LogSumExp) over a sketch's lemma solve rates:
    R = -(1/beta) * log( (1/m) * sum_i exp(-beta * solve_rate_i) ), which lies in [min, mean]."""
    import math

    if not solve_rates:
        return 0.0
    shift = max(-beta * sr for sr in solve_rates)  # log-sum-exp stabilization
    mean_exp = sum(math.exp(-beta * sr - shift) for sr in solve_rates) / len(solve_rates)
    return float(-(shift + math.log(mean_exp)) / beta)


def _sketch_product_reward(solve_rates: List[float]) -> float:
    """Product of a sketch's lemma solve rates (in [0,1]); 0 if any lemma is unsolved."""
    import math

    if not solve_rates:
        return 0.0
    return float(math.prod(solve_rates))


def _sketch_mean_reward(solve_rates: List[float]) -> float:
    """Arithmetic mean of a sketch's lemma solve rates (in [0,1])."""
    if not solve_rates:
        return 0.0
    return float(sum(solve_rates) / len(solve_rates))


def _sketch_hard_lemma_count_reward(lemmas, prover_rate_upper: float) -> float:
    """Number of DISTINCT helper lemmas whose prover solve rate is in the HARD band
    (0 < solve_rate <= prover_rate_upper). Distinctness is by name-agnostic binders+goal signature
    (the same key the pipeline uses to dedup lemmas), so repeating one in-band lemma cannot inflate
    the count. Trivially-provable padding (solve_rate > upper, e.g. `0 <= 1500`) and unprovable
    target restatements (solve_rate == 0) BOTH contribute 0 -- so the "many trivial lemmas + one
    target-copy" reward hack collapses to reward 0."""
    from sgs.pipeline.step1_sketch_gen import _statement_signature

    seen = set()
    for lm in lemmas:
        if 0.0 < lm.solve_rate <= prover_rate_upper:
            seen.add(_statement_signature(lm.statement))
    return float(len(seen))


def _sketch_lemma_solverate_weighted_reward(lemmas, lemma_p70: float) -> float:
    """Mean over the sketch's DISTINCT helper lemmas of a per-lemma solve-rate reward. A lemma the
    prover solved but NOT trivially, whose solve rate sits at or below the batch's 70th percentile of
    such rates (0 < solve_rate <= lemma_p70), earns ``1 - solve_rate`` (harder => bigger reward);
    every other lemma -- unsolved (sr==0), trivial (sr==1) or too easy (sr > p70) -- earns 0.
    Distinctness is by name-agnostic binders+goal signature, so a lemma repeated inside the same
    sketch is counted (and rewarded) once. The average is over ALL distinct lemmas (the 0-reward
    ones included), so padding a genuine sub-lemma with trivial/unsolvable ones dilutes the reward."""
    from sgs.pipeline.step1_sketch_gen import _statement_signature

    seen: dict = {}
    for lm in lemmas:
        sig = _statement_signature(lm.statement)
        if sig in seen:
            continue
        sr = lm.solve_rate
        seen[sig] = (1.0 - sr) if (0.0 < sr <= lemma_p70) else 0.0
    if not seen:
        return 0.0
    return float(sum(seen.values()) / len(seen))


def _sketch_lemma_solverate_sum_reward(lemmas, lemma_p70: float) -> float:
    """SUM (not mean) over a sketch's DISTINCT helper lemmas (by name-agnostic binders+goal
    signature) of the per-lemma ``1 - solve_rate`` reward, keeping only the solved-but-hard band
    ``0 < solve_rate <= lemma_p70`` (unsolved sr==0, trivial sr==1, or too-easy sr>p70 lemmas score
    0). Summing (vs the MEAN of ``lemma_solverate_weighted``) rewards decomposing the target into
    MORE in-band useful sub-lemmas; a lemma repeated in the sketch is counted once."""
    from sgs.pipeline.step1_sketch_gen import _statement_signature

    seen: dict = {}
    for lm in lemmas:
        sig = _statement_signature(lm.statement)
        if sig in seen:
            continue
        sr = lm.solve_rate
        seen[sig] = (1.0 - sr) if (0.0 < sr <= lemma_p70) else 0.0
    return float(sum(seen.values()))


def _sketch_obj_has_target_copy(sketch) -> bool:
    """True iff a helper lemma just restates the target theorem (same name-agnostic binders+goal
    signature) -- the circular "prove the target by assuming a copy of it" sketch. Operates on a
    Sketch object (``.target_theorem`` + ``.lemmas[].statement``); used to mark such sketches
    INVALID for sketch-generator training in the ``lemma_solverate_weighted_sum`` mode."""
    from sgs.pipeline.step1_sketch_gen import _statement_signature

    tgt = _statement_signature(sketch.target_theorem or "")
    if not tgt:
        return False
    return any(_statement_signature(lm.statement) == tgt for lm in sketch.lemmas)


def prepare_sketch_generator_train_data(
    sketch_dataset_path: str,
    conjecturer_config: ConjecturerConfig,
    beta: float,
    standardize: bool,
    iterations_in_buffer: int,
    iteration: int,
    mode: str = "soft_min",
    completion_upper: float = 1.0,
    prover_rate_upper: float = 0.5,
    group_norm: bool = False,
    wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
) -> List[TrainingSampleDatum]:
    """Weighted-SFT training data for the SKETCH GENERATOR (decomposition path).

    Trains on the VALID sketches of the last ``iterations_in_buffer`` iteration(s). The prompt is
    the reconstructed sketch-generation prompt (target header + theorem); the completion is the raw
    sketch generation. The per-sequence weight is the soft-min (LogSumExp, temperature ``beta``)
    reward -- or the PRODUCT of the rates when ``mode='product'``, or their arithmetic MEAN when
    ``mode='mean'``, or the COUNT of DISTINCT lemmas in the hard band ``0 < solve_rate <=
    prover_rate_upper`` when ``mode='hard_lemma_count'`` -- or the MEAN over the sketch's DISTINCT
    lemmas of a per-lemma ``1 - solve_rate`` reward (0 for unsolved/trivial/too-easy lemmas, keeping
    only the solved-but-hard band ``0 < solve_rate <= lemma_p70``, where ``lemma_p70`` is the batch's
    70th percentile of the DISTINCT non-trivial ``0 < solve_rate < 1`` lemma rates (deduped by
    (round, header, signature) exactly as the prover proves them)) when
    ``mode='lemma_solverate_weighted'`` -- over the sketch's lemma solve
    rates, then either standardized (z-score) or min-max-normalized across the batch. When
    ``group_norm=True`` the weight is instead the per-(iteration, seed_id) GROUP z-score (GRPO-style
    group-relative advantage); groups with <2 sketches or zero within-group variance carry no signal
    and are DROPPED (never added to train_data). ``gen_tokens``/``log_prob_over_gen`` are left EMPTY on
    purpose: the sketch generation uses an assistant-turn prefill, so the training tokenizer
    re-derives the completion tokens from the full generation (see train_local.preprocess_function).
    """
    import statistics

    from sgs.data.sketch_dataset_types import SketchDataset

    dataset = SketchDataset.load(sketch_dataset_path)
    iterations = sorted(dataset.iterations, key=lambda x: x.iteration, reverse=True)
    if iterations_in_buffer != -1:
        iterations = iterations[:iterations_in_buffer]

    kept_sketches = []
    raw_rewards: List[float] = []
    group_keys: List[str] = []  # per-(iteration, seed_id) key for group_norm (general modes only)

    # solverate_weighted: 70th-percentile threshold over the PROVER rates of ALL complete
    # decompositions in this batch. We keep seeds with prover_rate <= p70, INCLUDING prover_rate==0
    # (the rescues the solver cannot do at all -- the most valuable), unlike the SGS conjecturer
    # which drops sr==0. The weight (1 - prover_rate) then emphasizes the solver's hard problems.
    solverate_p70 = 1.0
    if mode in ("solverate_weighted", "solverate_weighted_strict"):
        _prs = sorted(
            sk.seed_prover_solve_rate
            for it in iterations
            for sk in it.iter_data
            if sk.solved_by_decomposition
        )
        solverate_p70 = _prs[int(len(_prs) * 0.7)] if _prs else 1.0
    elif mode == "solverate_weighted_nontrivial":
        # Percentile computed over every complete seed EXCEPT the prover-trivial ones
        # (rate==1.0); unlike SGS's own nontrivial_rates, rate==0.0 rescues STAY IN this
        # population on purpose (they still pull p70 down, but always survive selection
        # below since 0 <= any p70 >= 0). Excluding the 1.0's here means p70 itself is
        # always < 1.0, so plain '<=' below can never admit a rate==1.0 seed.
        _prs_below1 = sorted(
            sk.seed_prover_solve_rate
            for it in iterations
            for sk in it.iter_data
            if sk.solved_by_decomposition and sk.seed_prover_solve_rate < 1.0
        )
        # Empty-pool fallback (e.g. every complete seed this batch is rate==1.0): 0.0, so
        # nothing (not even a rate==0 rescue, since none exist) is kept this iteration.
        solverate_p70 = _prs_below1[int(len(_prs_below1) * 0.7)] if _prs_below1 else 0.0

    # lemma_solverate_weighted: 70th-percentile threshold over the per-LEMMA prover solve rates of
    # every DISTINCT helper lemma the prover solved but NOT trivially (0 < sr < 1). Distinct = the
    # (round, header, name-agnostic signature) key the pipeline dedups on before proving, so a lemma
    # shared across many sketches (its solve rate fans out identically) is counted ONCE -- the set the
    # prover actually proves. Round = seed_kind ("target"=round-1/depth-1, "lemma"=round-2/depth-2),
    # since the pipeline dedups each round independently. Lemmas at or below p70 are the
    # HARD-but-solvable ones the per-sketch reward pays (weight 1 - sr); above p70 (too easy), unsolved
    # (sr==0) or trivial (sr==1) score 0.
    lemma_p70 = 0.0
    if mode in ("lemma_solverate_weighted", "lemma_solverate_weighted_sum"):
        from sgs.pipeline.step1_sketch_gen import _statement_signature

        _rate_by_lemma: dict = {}
        for it in iterations:
            for sk in it.iter_data:
                for lm in sk.lemmas:
                    key = (sk.seed_kind, sk.header, _statement_signature(lm.statement))
                    _rate_by_lemma[key] = lm.solve_rate
        _lrs = sorted(sr for sr in _rate_by_lemma.values() if 0.0 < sr < 1.0)
        lemma_p70 = _lrs[int(len(_lrs) * 0.7)] if _lrs else 0.0

    for it in iterations:
        for sk in it.iter_data:
            if mode == "completeness_batched":
                # Batched "just reinforce": keep every COMPLETE sketch (solved_by_decomposition)
                # whose per-seed completeness rate is in (0, completion_upper] (upper=1.0 => no upper
                # bound), weight 1.0. The runner ACCUMULATES these across iterations and only trains
                # once a full batch is ready; this call returns just THIS iteration's contribution.
                if not (
                    sk.solved_by_decomposition and 0.0 < sk.seed_solve_rate <= completion_upper
                ):
                    continue
                kept_sketches.append(sk)
                raw_rewards.append(1.0)
                continue
            if mode == "completeness_hard":
                # Expert-iteration on decompositions: SFT on the sketches that fully closed their
                # seed (solved_by_decomposition), for seeds on the HARD frontier (0 < ssr <= 0.5),
                # weight 1.0 -- the exact analogue of the prover's HARD slice.
                if not (sk.solved_by_decomposition and 0.0 < sk.seed_solve_rate <= 0.5):
                    continue
                kept_sketches.append(sk)
                raw_rewards.append(1.0)
                continue
            if mode == "solverate_hard":
                # Like completeness_hard but keyed on the SEED'S PROVER rate: SFT on complete
                # decompositions of prover-hard seeds (seed_prover_solve_rate <= 0.5, INCLUDING 0 --
                # the ones the prover cannot do at all), weight 1.0. This is the band the
                # cross-iteration harvest feeds; rescued round-1 sketches sit at prover rate ~0.
                if not (sk.solved_by_decomposition and sk.seed_prover_solve_rate <= 0.5):
                    continue
                kept_sketches.append(sk)
                raw_rewards.append(1.0)
                continue
            if mode == "solverate_hard_batched":
                # Batched analogue of solverate_hard: the SAME prover-rate gate but with a
                # CONFIGURABLE ceiling (prover_rate_upper, not hardcoded 0.5) and ACCUMULATED across
                # iterations like completeness_batched -- the runner only fires a sketch update once
                # the buffer reaches sketch_batch_threshold.
                if not (
                    sk.solved_by_decomposition and sk.seed_prover_solve_rate <= prover_rate_upper
                ):
                    continue
                kept_sketches.append(sk)
                raw_rewards.append(1.0)
                continue
            if mode in ("solverate_weighted", "solverate_weighted_strict"):
                # Train on complete decompositions whose SEED prover rate is below the batch p70
                # (rescues at prover_rate==0 INCLUDED). Weight = 1 - seed prover rate. The _strict
                # variant uses '<' instead of '<=': since p70 is often exactly 1.0, '<' drops every
                # prover-trivial (rate==1, solved 8/8) seed. weights min-max normalized across batch.
                pr = sk.seed_prover_solve_rate
                keep = (pr < solverate_p70) if mode == "solverate_weighted_strict" else (pr <= solverate_p70)
                if not (sk.solved_by_decomposition and keep):
                    continue
                kept_sketches.append(sk)
                raw_rewards.append(1.0 - pr)
                continue
            if mode == "solverate_weighted_nontrivial":
                # p70 was computed above with rate==1.0 excluded (rate==0 rescues included), so
                # p70 < 1.0 always: plain '<=' both (a) auto-keeps every rate==0 rescue and
                # (b) auto-drops every rate==1.0 seed -- no special-casing or strict '<' needed.
                pr = sk.seed_prover_solve_rate
                if not (sk.solved_by_decomposition and pr <= solverate_p70):
                    continue
                kept_sketches.append(sk)
                raw_rewards.append(1.0 - pr)
                continue
            if mode == "solverate_weighted_hard":
                # FIXED-band alternative: skip percentile machinery entirely and gate on the SAME
                # absolute prover_rate_upper (default 0.5) used by solverate_hard/solverate_hard_batched
                # elsewhere in this file -- consistent with the HARD band used throughout the rest of
                # the pipeline. Empirically (repo audit), a percentile computed even over the strictly
                # nontrivial (0,1) rates still lands near the top of that band at pass@8's coarse 1/8
                # granularity + typical per-iteration sample sizes, so it barely lowers the kept set's
                # mean seed rate vs solverate_weighted_strict. A fixed cutoff avoids that noise.
                # Rescues (pr==0) pass automatically since 0 <= any positive prover_rate_upper.
                pr = sk.seed_prover_solve_rate
                if not (sk.solved_by_decomposition and pr <= prover_rate_upper):
                    continue
                kept_sketches.append(sk)
                raw_rewards.append(1.0 - pr)
                continue
            solve_rates = [lemma.solve_rate for lemma in sk.lemmas]
            if not solve_rates:
                continue
            if mode == "lemma_solverate_weighted_sum":
                # lemma_p70 above already ran over ALL structural sketches (every lemma sent to the
                # prover). For the training SLICE: drop a sketch with a helper lemma that restates the
                # target (by signature; circular), and TRAIN only on the VALID (Lean-compiling)
                # sketches -- the non-compiling ones fed p70 but are not trained on.
                if _sketch_obj_has_target_copy(sk) or not sk.valid:
                    continue
            kept_sketches.append(sk)
            group_keys.append(f"{it.iteration}::{sk.seed_id}")
            if mode == "product":
                raw_rewards.append(_sketch_product_reward(solve_rates))
            elif mode == "mean":
                raw_rewards.append(_sketch_mean_reward(solve_rates))
            elif mode == "hard_lemma_count":
                raw_rewards.append(_sketch_hard_lemma_count_reward(sk.lemmas, prover_rate_upper))
            elif mode == "lemma_solverate_weighted":
                raw_rewards.append(
                    _sketch_lemma_solverate_weighted_reward(sk.lemmas, lemma_p70)
                )
            elif mode == "lemma_solverate_weighted_sum":
                raw_rewards.append(
                    _sketch_lemma_solverate_sum_reward(sk.lemmas, lemma_p70)
                )
            else:
                raw_rewards.append(_sketch_soft_min_reward(solve_rates, beta))

    if not kept_sketches:
        logger.info(
            "No valid sketches available to train the sketch generator this iteration."
        )
        return []

    if mode in ("completeness_hard", "solverate_hard"):
        weights = list(raw_rewards)  # all 1.0; expert iteration does not normalize
        keep_mask = [True] * len(raw_rewards)
    elif mode in ("completeness_batched", "solverate_hard_batched"):
        weights = list(raw_rewards)  # all 1.0; batched expert iteration does not normalize
        keep_mask = [True] * len(raw_rewards)
    elif mode in (
        "solverate_weighted",
        "solverate_weighted_strict",
        "solverate_weighted_nontrivial",
        "solverate_weighted_hard",
        "lemma_solverate_weighted_sum",
    ):
        lo, hi = min(raw_rewards), max(raw_rewards)
        weights = [((r - lo) / (hi - lo)) if hi > lo else 1.0 for r in raw_rewards]  # min-max to [0,1]
        keep_mask = [True] * len(raw_rewards)
    elif group_norm:
        # Per-(iteration, seed_id) z-score (GRPO-style group-relative advantage). Groups with <2
        # sketches or zero within-group variance carry NO learning signal and are DROPPED entirely
        # (keep_mask False => never added to train_data), so all-zero-reward targets do not dilute
        # the update. Negative (below-group-mean) weights are kept (they push the model away).
        from collections import defaultdict

        idxs_by_group = defaultdict(list)
        for i, gk in enumerate(group_keys):
            idxs_by_group[gk].append(i)
        weights = [0.0] * len(raw_rewards)
        keep_mask = [False] * len(raw_rewards)
        for idxs in idxs_by_group.values():
            if len(idxs) < 2:
                continue
            vals = [raw_rewards[i] for i in idxs]
            sd = statistics.pstdev(vals)
            if sd <= 1e-8:
                continue
            mu = statistics.fmean(vals)
            for i in idxs:
                weights[i] = (raw_rewards[i] - mu) / sd
                keep_mask[i] = True
    elif standardize:
        mu = statistics.fmean(raw_rewards)
        sd = statistics.pstdev(raw_rewards)
        weights = [((r - mu) / sd) if sd > 1e-8 else 0.0 for r in raw_rewards]
        keep_mask = [True] * len(raw_rewards)
    else:
        lo, hi = min(raw_rewards), max(raw_rewards)
        weights = [((r - lo) / (hi - lo)) if hi > lo else 1.0 for r in raw_rewards]
        keep_mask = [True] * len(raw_rewards)

    live_weights = [w for w, keep in zip(weights, keep_mask) if keep]

    train_data: List[TrainingSampleDatum] = []
    for sk, weight, keep in zip(kept_sketches, weights, keep_mask):
        if not keep:
            continue
        formal = sk.header.rstrip() + "\n\n" + sk.target_theorem
        prompt = conjecturer_config.prompt_getter(
            seed_theorem=formal, conjecturer_config=conjecturer_config
        )
        train_data.append(
            TrainingSampleDatum(
                prompt_str=prompt,
                gen_str=sk.full_generation,
                reward=float(weight),
                advantage=float("nan"),
                log_prob_over_gen=[],
                gen_tokens=[],
                group_id=str(uuid.uuid4())[:4],
                num_tokens_in_group=1,
            )
        )

    random.shuffle(train_data)

    avg_reward = sum(raw_rewards) / len(raw_rewards)
    logger.info(
        f"[sketch-train] iter {iteration}: {len(train_data)} sketch training examples "
        f"(mode={mode}, beta={beta}, standardize={standardize}, group_norm={group_norm}); "
        f"avg reward {avg_reward:.4f}"
    )

    # ---- monitoring (logging ONLY; reward/weight unchanged) ----
    n_lems = [len(sk.lemmas) for sk in kept_sketches]
    try:
        corr_reward_nlemmas = statistics.correlation(raw_rewards, n_lems)
    except Exception:
        corr_reward_nlemmas = 0.0  # <2 points or zero variance
    complete_rw = [
        rw for sk, rw in zip(kept_sketches, raw_rewards)
        if sk.lemmas and min(lm.solve_rate for lm in sk.lemmas) > 0
    ]
    incomplete_rw = [
        rw for sk, rw in zip(kept_sketches, raw_rewards)
        if sk.lemmas and min(lm.solve_rate for lm in sk.lemmas) == 0
        and max(lm.solve_rate for lm in sk.lemmas) > 0
    ]

    if wandb_run is not None:
        wandb_run.log(
            {
                "sketch_training/num_sketch_train_data": len(train_data),
                "sketch_training/average_reward": avg_reward,
                "sketch_training/average_weight": (
                    sum(live_weights) / len(live_weights)
                ) if live_weights else 0.0,
                "sketch_training/num_dropped_zero_variance": keep_mask.count(False),
                "sketch_training/live_frac": len(live_weights) / max(len(kept_sketches), 1),
                "sketch_training/beta": beta,
                # hack monitors (logging only): is reward rewarding more lemmas? complete vs not?
                "sketch_training/avg_n_lemmas": (sum(n_lems) / len(n_lems)) if n_lems else 0.0,
                "sketch_training/corr_reward_nlemmas": corr_reward_nlemmas,
                "sketch_training/frac_complete": len(complete_rw) / max(len(kept_sketches), 1),
                "sketch_training/reward_complete_mean": (
                    sum(complete_rw) / len(complete_rw)
                ) if complete_rw else 0.0,
                "sketch_training/reward_incomplete_mean": (
                    sum(incomplete_rw) / len(incomplete_rw)
                ) if incomplete_rw else 0.0,
                "iteration": iteration,
            }
        )
        # Reward / weight distributions as matplotlib images (SGS convention, matches the
        # conjecturer solve-rate/reward plots above), not wandb.Histogram.
        fig = plt.figure(figsize=(8, 6))
        plt.hist(raw_rewards, bins=20)
        plt.xlabel("Sketch Reward (soft-min)")
        plt.ylabel("Count")
        plt.title("Distribution of Sketch Rewards")
        wandb_run.log(
            {"sketch_training/reward_distribution": wandb.Image(fig), "iteration": iteration}
        )
        plt.close()

        fig = plt.figure(figsize=(8, 6))
        plt.hist(live_weights if live_weights else [0.0], bins=20)
        plt.xlabel("Sketch Training Weight")
        plt.ylabel("Count")
        plt.title("Distribution of Sketch Training Weights")
        wandb_run.log(
            {"sketch_training/weight_distribution": wandb.Image(fig), "iteration": iteration}
        )
        plt.close()

    return train_data


# ------------------------------------------------------------
# Main train function for step 2
# ------------------------------------------------------------


def train_prover_and_conjecturer(
    iteration: int,
    # Prover information
    prover_dataset_path: str,
    prover_config: ProverConfig,
    prover_iterations_in_buffer: int,
    conjecture_multiplier: int | None,
    num_prover_train_examples: int | None,
    # Conjecturer information
    conjecturer_dataset_path: str,
    conjecturer_config: ConjecturerConfig,
    conjecturer_iterations_in_buffer: int,
    # Shared information
    prover_model_save_path: str,
    conjecturer_model_save_path: str,
    training_config: TrainingConfig,
    resources_config: ResourcesConfig,
    checkpoint_dir: str,
    wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
    stp_round: Optional[int] = None,
    parameter_sharing: bool = True,
    freeze_prover: bool = False,
    freeze_conjecturer: bool = False,
    # decomposition: pre-built, reward-weighted training data for the sketch generator (conjecturer
    # slot). When provided it REPLACES the SGS conjecturer training data.
    sketch_train_data: Optional[List[TrainingSampleDatum]] = None,
    statement_selection_mode: Optional[StatementSelectionMode] = None,
    # guide specific
    guide: Optional[Guide] = None,
    guide_resources_config: Optional[ResourcesConfig] = None,
    # value-function variant: reward the conjecturer by the review (value score) alone
    reward_from_review_only: bool = False,
) -> float:
    """
    Train the prover and conjecturer as a single model
    by mixing the prover and conjecturer datasets together
    """

    if parameter_sharing:
        # Do some sanity checks
        assert (
            prover_config.model_name == conjecturer_config.model_name
        ), "Prover and conjecturer must use the same model"
        assert (
            prover_config.model_type == conjecturer_config.model_type
        ), "Prover and conjecturer must use the same model type"
        assert (
            prover_config.dtype == conjecturer_config.dtype
        ), "Prover and conjecturer must use the same dtype"
        assert (
            prover_model_save_path == conjecturer_model_save_path
        ), "Prover and conjecturer must use the same model save path if parameter sharing is enabled"
        assert (
            training_config.prover_trainer_cls
            == training_config.conjecturer_trainer_cls
            and training_config.prover_trainer_cls == "WeightedTrainer"
        ), "Prover and conjecturer must use the same trainer class if parameter sharing is enabled, and must be WeightedTrainer"

    conjectures: ConjecturerDataset = ConjecturerDataset.load(conjecturer_dataset_path)
    conjectures_to_review: List[Conjecture] = conjectures.iterations[-1].iter_data

    if len(conjectures.iterations) == 0:
        logger.info("No conjectures to review, skipping review")

    start_review_time = time.time()

    cost: float = 0.0
    if guide is not None and len(conjectures_to_review) > 0:
        assert (
            guide_resources_config is not None
        ), "Guide resources config must be provided if guide is provided"

        # We load up the conjectures, review them, and then save them

        logger.info("=" * 100)
        logger.info("Reviewing conjectures before training prover and conjecturer")
        logger.info(
            f"Reviewing with model from path: {guide.guide_config.prover_config.model_name}"
        )
        logger.info(f"Number of conjectures to review: {len(conjectures_to_review)}")
        logger.info("=" * 100)

        # This will load up the conjectures and add review scores, then save to the same path
        reviewed_conjectures: List[Conjecture]
        reviewed_conjectures, cost = review_conjectures(
            conjectures=conjectures_to_review,
            guide=guide,
            resources_config=guide_resources_config,
            wandb_run=wandb_run,
        )

        conjectures.iterations[-1].iter_data = reviewed_conjectures
        conjectures.save(conjecturer_dataset_path)

    end_review_time = time.time()
    # Log review time
    logger.info(f"Review time: {end_review_time - start_review_time} seconds")
    if wandb_run is not None:
        wandb_run.log(
            {
                "timing/review_time(mins)": (end_review_time - start_review_time) / 60,
                "iteration": iteration,
            }
        )

    prover_using_groups = (
        training_config.prover_trainer_cls == "GroupedImportanceSampledWeightedTrainer"
    )

    prover_train_data: List[TrainingSampleDatum]
    prover_train_data, data_metrics_to_log = prepare_prover_train_data(
        prover_dataset_path=prover_dataset_path,
        iterations_in_buffer=prover_iterations_in_buffer,
        num_train_examples=num_prover_train_examples,
        conjecture_multiplier=conjecture_multiplier,
        statement_selection_mode=statement_selection_mode,
        model_config=prover_config,
        using_groups=prover_using_groups,
    )

    if sketch_train_data is not None:
        # Decomposition path: the sketch generator (conjecturer slot) trains on pre-built,
        # soft-min-reward-weighted sketch data instead of SGS conjectures.
        conjecturer_train_data: List[TrainingSampleDatum] = sketch_train_data
    elif len(conjectures.iterations[-1].iter_data) > 0:
        conjecturer_train_data = (
            prepare_conjecturer_train_data(
                conjecturer_dataset_path=conjecturer_dataset_path,
                conjecturer_config=conjecturer_config,
                weight_by_review=guide is not None,
                wandb_run=wandb_run,
                iterations_in_buffer=conjecturer_iterations_in_buffer,
                iteration=iteration,
                reward_from_review_only=reward_from_review_only,
            )
        )
    else:
        logger.info("No conjectures to review, skipping review")
        conjecturer_train_data = []

    logger.info("=" * 100)
    logger.info("Training data prepared for prover and conjecturer")
    logger.info(f"Prover train data: {len(prover_train_data)} examples")
    logger.info(f"Conjecturer train data: {len(conjecturer_train_data)} examples")
    logger.info(f"Conjecturer model load path: {conjecturer_config.model_name}")
    logger.info(f"Prover model load path: {prover_config.model_name}")
    logger.info(f"Conjecturer model save path: {conjecturer_model_save_path}")
    logger.info(f"Prover model save path: {prover_model_save_path}")
    logger.info("=" * 100)

    if wandb_run is not None:
        wandb_run.log(
            {
                "train_prover_and_conjecturer/num_prover_train_data": len(
                    prover_train_data
                ),
                "train_prover_and_conjecturer/num_conjecturer_train_data": len(
                    conjecturer_train_data
                ),
                "iteration": iteration,
            }
            | data_metrics_to_log
        )

    # Free any GPU memory held by the guide review before launching the training
    # torchrun. The guide's vLLM engines run in short-lived ProcessPoolExecutor
    # subprocesses; drop this process' CUDA cache and wait until the driver has
    # reclaimed the devices so the 8-way finetune does not OOM against
    # not-yet-released memory. Returns fast when the GPUs are already idle.
    free_torch_cache()
    wait_for_gpus_free(label="pre-finetune")

    start_train_time = time.time()

    # Train the prover

    if prover_using_groups and parameter_sharing:
        raise ValueError(
            "Using groups in training and parameter sharing is not supported."
        )

    if parameter_sharing:
        if (
            training_config.prover_trainer_cls
            != training_config.conjecturer_trainer_cls
        ):
            raise ValueError(
                "Prover and conjecturer must use the same trainer class if parameter sharing is enabled."
            )

    if parameter_sharing:
        if stp_round is not None:
            wandb_log_prefix = f"train_round_{stp_round}_prover_and_conjecturer"
        else:
            wandb_log_prefix = "train_prover_and_conjecturer_train"

        # Now we randomly shuffle the data together
        train_data: List[TrainingSampleDatum] = (
            prover_train_data + conjecturer_train_data
        )

        # We can shuffle the data here as we do not care about preserving the prover dataset grouped structure
        random.shuffle(train_data)

        finetune_model(
            group_size=training_config.prover_group_size,
            trainer_cls=training_config.prover_trainer_cls,
            model_save_path=prover_model_save_path,
            train_data=train_data,
            training_config=training_config,
            resources_config=resources_config,
            model_config=prover_config,  # Prover config and conjecturer config the same for purposes of finetune_model
            wandb_run=wandb_run,
            wandb_log_prefix=wandb_log_prefix,
            iteration=iteration,
        )

    else:
        # Train the prover and conjecturer separately
        if stp_round is not None:
            prover_wandb_log_prefix = f"train_round_{stp_round}_prover"
            conjecturer_wandb_log_prefix = f"train_round_{stp_round}_conjecturer"
        else:
            prover_wandb_log_prefix = "train_prover"
            conjecturer_wandb_log_prefix = "train_conjecturer"

        # Train the prover
        if not freeze_prover:

            # Set learning rate to prover learning rate
            if training_config.prover_learning_rate is not None:
                training_config.learning_rate = training_config.prover_learning_rate

            finetune_model(
                group_size=training_config.prover_group_size,
                trainer_cls=training_config.prover_trainer_cls,
                model_save_path=prover_model_save_path,
                train_data=prover_train_data,
                training_config=training_config,
                resources_config=resources_config,
                model_config=prover_config,
                wandb_run=wandb_run,
                wandb_log_prefix=prover_wandb_log_prefix,
                iteration=iteration,
            )

        # Train the conjectuer
        random.shuffle(conjecturer_train_data)
        if not freeze_conjecturer:

            # Set learning rate to conjecturer learning rate
            if training_config.conjecturer_learning_rate is not None:
                training_config.learning_rate = training_config.conjecturer_learning_rate

            finetune_model(
                group_size=training_config.conjecturer_group_size,
                trainer_cls=training_config.conjecturer_trainer_cls,
                model_save_path=conjecturer_model_save_path,
                train_data=conjecturer_train_data,
                training_config=training_config,
                resources_config=resources_config,
                model_config=conjecturer_config,
                wandb_run=wandb_run,
                wandb_log_prefix=conjecturer_wandb_log_prefix,
                iteration=iteration,
            )

    end_train_time = time.time()
    logger.info(f"Train time: {end_train_time - start_train_time} seconds")
    if wandb_run is not None:
        wandb_run.log(
            {
                "timing/train_time(mins)": (end_train_time - start_train_time) / 60,
                "iteration": iteration,
            }
        )

    return cost


def review_conjectures(
    conjectures: List[Conjecture],
    guide: Guide,
    resources_config: ResourcesConfig,
    _debug: bool = False,
    wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
    iteration: Optional[int] = None,
    wandb_log_prefix: Optional[str] = None,
) -> Tuple[List[Conjecture], float]:
    """
    Review the conjectures
    """


    num_with_review = 0
    for conjecture in conjectures:
        if all(proof.review is not None for proof in conjecture.proofs):
            num_with_review += 1
    
    if num_with_review == len(conjectures):
        logger.info("All conjectures already have reviews, skipping review")
        return conjectures, 0.0

    logger.info("=" * 100)
    logger.info(f"Reviewing {len(conjectures)} conjectures")
    logger.info("=" * 100)

    # Sanity check
    for conjecture in conjectures:
        num_correct = sum(1 for proof in conjecture.proofs if proof.is_correct)
        assert (
            num_correct > 0
        ), "All conjectures must have at least one correct proof for review"

    # Now we need to review this data
    def review_conjectures_local(
        conjectures: List[Conjecture], guide: Guide
    ) -> Tuple[List[Conjecture], List[Dict]]:
        to_log = guide.review(conjectures)
        # This will cause inplace change to conjectures, which we return
        return conjectures, to_log

    if resources_config.submitit:
        with SubmititCleanupExecutor(resources_config=resources_config) as executor:
            # We can consider spitting into different jobs here
            if resources_config.num_jobs > 1:
                # We chunk the data and launch many jobs
                # We chunk the data into resources_config.num_jobs chunks
                conjectures_chunks: List[List[Conjecture]] = chunk_list(
                    conjectures, resources_config.num_jobs
                )

                # We launch many jobs
                jobs = []
                for conjectures_chunk in conjectures_chunks:
                    job = executor.submit(
                        review_conjectures_local,
                        conjectures=conjectures_chunk,
                        guide=guide,
                    )
                    jobs.append(job)

                # We wait for all the jobs to finish
                return_conjectures: List[Conjecture] = []
                to_log: List[Dict] = []
                for job in jobs:
                    conjectures, log_data = job.result()  # type: ignore
                    return_conjectures.extend(conjectures)
                    to_log.extend(log_data)
            else:
                # We submitit call here
                job = executor.submit(
                    review_conjectures_local, conjectures=conjectures, guide=guide
                )

                if _debug:
                    print(dir(job))

                return_conjectures, to_log = job.result()  # type: ignore

    else:
        # Run locally
        return_conjectures, to_log = review_conjectures_local(conjectures, guide)

    # Extract the cost from the log data
    # This is rather janky, but we will do it for now

    found_cost = False
    for log_item in to_log:
        if "guide/cost" in log_item:
            assert not found_cost, "Found multiple cost items in log data"
            cost = log_item["guide/cost"]
            found_cost = True
    if not found_cost:
        cost = 0.0

    if wandb_run is not None:
        if wandb_log_prefix is None:
            wandb_log_prefix = "guide"
        for log_item in to_log:
            for key, value in log_item.items():
                if isinstance(value, Figure):
                    if iteration is not None:
                        wandb_run.log(
                            {
                                f"{wandb_log_prefix}/{key}": wandb.Image(value),
                                "iteration": iteration,
                            }
                        )
                    else:
                        wandb_run.log({f"{wandb_log_prefix}/{key}": wandb.Image(value)})
                else:
                    if iteration is not None:
                        wandb_run.log(
                            {f"{wandb_log_prefix}/{key}": value, "iteration": iteration}
                        )
                    else:
                        wandb_run.log({f"{wandb_log_prefix}/{key}": value})

    return return_conjectures, cost
