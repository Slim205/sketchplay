#!/usr/bin/env python3
"""step1_sketch_gen.py — DECOMPOSITION self-play data generation (NEW; decomposition path only).

This is the decomposition analogue of ``step1_data_gen.data_gen``. Nothing in the standard SGS
pipeline imports it, so existing runs are unaffected. It is driven by
``full_pipeline.PipelineRunnerSketchDecomposition``.

Per iteration, over the target theorems NOT yet solved (by the prover OR by a prior decomposition):

  1. GENERATE SKETCHES   — the frozen decomposer proposes, for each unsolved target, a sketch:
                           helper ``lemma ... := by sorry`` declarations + a glue ``theorem``
                           (assistant-turn PREFILL forces the model to decompose, not re-prove).
  2. FILTER (sorry-trick) — structural check + normalize every helper-lemma body to ``sorry``.
  3. VERIFY SKETCHES      — Lean-check the (sorry-tricked) file: it must ``pass`` (compile; the
                            helper ``sorry`` s are fine). A sketch that passes is VALID. We also
                            check the raw (no sorry-trick) file to log the WITHOUT baseline.
  4. EXTRACT LEMMAS       — from every valid sketch, take each helper lemma STATEMENT.
  5. PROVE                — the PROVER samples pass@N proofs for the helper lemmas AND for the
                            target theorems (direct attempts + anti-forgetting).
  6. VERIFY PROOFS        — Lean-check each proof: verdict = ``complete`` (no sorry).
  7. TRAIN SLICE          — HARD filter (0 < solve_rate <= 0.5) selects lemmas + targets that go
                            into the prover training dataset.
  8. GROUP + RE-VERIFY    — for every valid sketch whose EVERY helper lemma has a working proof,
                            splice the proofs into the glue and Lean-check the full file. If it is
                            ``complete`` the TARGET is solved by decomposition and leaves the pool.

A target is "solved" iff ``prover_dataset.target_statements[id].proofs`` is non-empty. Prover
direct solves add real proofs; decomposition solves add a marker proof
(``verification_dict={"solved_by": "decomposition"}``). Both remove the target from the
sketch-seed pool next round. The decomposer is FROZEN (never trained); only the prover trains.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
from collections import defaultdict
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wandb

from sgs.data import DatasetType
from sgs.data.dataset_types import (
    ConjecturerDataset,
    ConjectureIterationData,
    IterationMetadata,
    Proof,
    ProverDataset,
    ProverIterationData,
    Statement,
    StatementTag,
)
from sgs.data.sketch_dataset_types import (
    Sketch,
    SketchDataset,
    SketchIterationData,
    SketchLemma,
)
from sgs.models.model_types import ConjecturerConfig, ProverConfig, ResourcesConfig
from sgs.models.query import query_model_batch
from sgs.pipeline.config import StatementSelectionMode
from sgs.utils.prompts import NO_CODE_FOUND_TAG
from sgs.utils.sketch_parse import (
    check_sketch,
    extract_lean,
    lemma_statement,
    pinned_assemble,
    raw_assemble,
    split_lemmas,
    splice_full_proof,
    splice_full_proof_pinned,
)
from sgs.verification.verify_across_node import verify_across_node
from sgs.verification.verify_client import verify_lean_code

logger = logging.getLogger(__name__)


def _pass(output) -> bool:
    """Sketch validity: the Lean file compiles (no error-severity messages). Sorries are OK."""
    return bool(output.get("pass")) if isinstance(output, dict) else False


def _statement_signature(decl_text: str) -> str:
    """Binders+goal of a `theorem/lemma <name> ... : <goal> := ...`, keyword+name stripped and
    whitespace-collapsed. Lets us compare a helper lemma against the target theorem the same way the
    SGS conjecturer dedups conjectures against targets (step1_data_gen), but name/keyword-agnostic."""
    if not decl_text:
        return ""
    t = re.sub(r"^\s*(?:theorem|lemma)\s+\S+", "", decl_text.strip(), count=1)
    m = re.search(r":=", t)
    if m:
        t = t[: m.start()]
    return re.sub(r"\s+", " ", t).strip()


def _sketch_has_target_copy_lemma(sk: dict) -> bool:
    """True iff a helper lemma just restates the target theorem (same signature). Such a sketch is
    circular -- the glue 'proves' the target by assuming a copy of it -- so it is not a decomposition."""
    tgt = _statement_signature(sk.get("theorem", ""))
    if not tgt:
        return False
    return any(_statement_signature(d) == tgt for d in split_lemmas(sk.get("lean") or ""))


def _lemma_to_theorem_target(statement: str) -> str:
    """Present a depth-1 lemma as a fresh THEOREM target for round-2 decomposition. Fed a
    `lemma <name> ... := by`, the sketch generator just PROVES it inline instead of decomposing
    (round-2 produced 0 valid sketches); rewriting to `theorem reclem_<hash> ... := by` (fresh name,
    no Mathlib shadow) makes a round-2 seed look like a round-1 target so the generator decomposes
    it. Only the string shown to the generator + pinned as the round-2 target changes; the lemma's
    own prover problem (rec['statement']) is untouched."""
    body = re.sub(r"^\s*(?:lemma|theorem)\s+\S+", "", statement.strip(), count=1)
    h = hashlib.sha1(_statement_signature(statement).encode()).hexdigest()[:8]
    return f"theorem reclem_{h}{body}"


def sketch_data_gen(
    sketch_generator_config: ConjecturerConfig,
    prover_config: ProverConfig,
    prover_dataset_path: str,
    conjecturer_dataset_path: str,
    iteration: int,
    sketches_per_statement: int | Dict[DatasetType, int],
    verifier_address: str,
    verifier_timeout: int,
    gen_resources_config: ResourcesConfig,
    current_num_generations: int,
    statement_selection_mode: StatementSelectionMode,
    proofs_per_sample: int = 8,
    lemma_proof_attempts: Optional[int] = None,
    subsample_target_statements: Optional[int] = None,
    sketch_recursion_depth: int = 1,
    sketches_per_lemma: int = 8,
    max_lemmas_to_recurse: Optional[int] = None,
    prover_dataset_save_path: Optional[str] = None,
    conjecturer_dataset_save_path: Optional[str] = None,
    sketch_dataset_path: Optional[str] = None,
    sketch_dataset_save_path: Optional[str] = None,
    all_sketches_save_path: Optional[str] = None,
    verification_resources_config: Optional[ResourcesConfig] = None,
    num_master_verification_workers: int = 0,
    verification_memory_limit: int = -1,
    across_node: bool = False,
    across_node_dir: str = "results_temp",
    across_node_poll_seconds: int = 300,
    cross_iter_harvest: bool = False,
    harvest_state_path: Optional[str] = None,
    harvest_state_save_path: Optional[str] = None,
    harvest_per_target_cap: int = 1,
    imp_mode: bool = False,
    store_structural_sketches: bool = False,
    wandb_run: Optional[wandb.sdk.wandb_run.Run] = None,
) -> IterationMetadata:
    t0 = time.time()
    if lemma_proof_attempts is None:
        lemma_proof_attempts = proofs_per_sample

    prover_dataset = ProverDataset.load(prover_dataset_path)
    conjecturer_dataset = ConjecturerDataset.load(conjecturer_dataset_path)

    target_statements: List[Statement] = list(prover_dataset.target_statements.values())
    # A target is "solved" (by the prover OR by decomposition in a prior iter) iff it already has
    # >=1 stored proof. We only generate sketches for the still-unsolved targets.
    seed_statements = [s for s in target_statements if len(s.proofs) == 0]
    if (
        subsample_target_statements is not None
        and len(seed_statements) > subsample_target_statements
    ):
        seed_statements = random.sample(seed_statements, subsample_target_statements)

    def _num_sketches_for(statement: Statement) -> int:
        if isinstance(sketches_per_statement, int):
            return sketches_per_statement
        return sketches_per_statement[DatasetType(statement.source)]

    def _selected(sr: float) -> bool:
        """Whether a (lemma / target) solve rate qualifies it for the prover training slice."""
        if statement_selection_mode == StatementSelectionMode.HARD:
            return 0.0 < sr <= 0.5
        return sr > 0.0  # other modes: keep anything the prover can prove at least once

    # ------------------------- verification helper (server / local / across-node) -------------------------
    def _verify(lean_files: List[str], phase: str):
        if not lean_files:
            return []
        if across_node:
            outs, _reports = verify_across_node(
                lean_code=lean_files,
                iteration=iteration,
                across_node_dir=f"{across_node_dir}/it{iteration}_{phase}",
                poll_seconds=across_node_poll_seconds,
            )
        else:
            outs, _reports = verify_lean_code(
                verifier_address=verifier_address,
                lean_code=lean_files,
                resources_config=verification_resources_config,
                timeout=verifier_timeout,
                master_num_workers=num_master_verification_workers,
            )
        return outs

    num_generated_tokens = 0
    num_input_tokens = 0
    util_reports: List = []

    def _dedup_round(records: List[dict], key_prefix: str) -> List[dict]:
        """Dedup `records` WITHIN a single round by (header + normalized signature); give each a
        `prove_key` in this round's OWN namespace ({prefix}#i) and return that round's unique lemmas.
        Rounds are deduped INDEPENDENTLY (L1 on its own, L2 on its own): a lemma that happens to
        appear in BOTH rounds gets one key per round and is proved once per round (rare; accepted)."""
        local_map: Dict[tuple, str] = {}
        uniques: List[dict] = []
        for rec in records:
            # decomposition_imp: dedup on the EXACT lemma statement (SGS-style exact match, seeded
            # by nothing but the lemmas themselves); standard decomposition: dedup on the
            # name/whitespace-normalized signature.
            dedup_key = (
                (rec["header"], rec["statement"])
                if imp_mode
                else (rec["header"], _statement_signature(rec["statement"]))
            )
            pk = local_map.get(dedup_key)
            if pk is None:
                pk = f"{key_prefix}#{len(uniques)}"
                local_map[dedup_key] = pk
                uniques.append(rec)
            rec["prove_key"] = pk
        return uniques

    def _gen_and_filter(seeds: List[tuple], seed_kind: str):
        """One decomposition round over `seeds` (each = (seed_id, header, theorem, n_sketches)):
        GENERATE -> structural + target-copy filter -> Lean-verify (sorry-trick) -> EXTRACT lemmas.
        `seed_kind` ("target" round-1 / "lemma" round-2) is stamped on every sketch. Returns
        (all_sketches, valid_sketches, lemma_records, funnel_counts)."""
        nonlocal num_generated_tokens, num_input_tokens
        prompts: List[str] = []
        prompt_seeds: List[tuple] = []
        for (sid, header, theorem, n_sk) in seeds:
            formal = header.rstrip() + "\n\n" + theorem
            prompt = sketch_generator_config.prompt_getter(
                seed_theorem=formal, conjecturer_config=sketch_generator_config
            )
            for _ in range(n_sk):
                prompts.append(prompt)
                prompt_seeds.append((sid, header, theorem))

        sk_list: List[dict] = []
        if prompts:
            responses, reports = query_model_batch(
                prompts=prompts,
                model_config=sketch_generator_config,
                resources_config=gen_resources_config,
            )
            util_reports.extend(reports)
            for r, (sid, header, theorem) in zip(responses, prompt_seeds):
                num_generated_tokens += r.output_token_count or 0
                num_input_tokens += r.input_token_count or 0
                lean = extract_lean(r.response_text)
                sk_list.append(
                    {
                        "seed_id": sid,
                        "seed_kind": seed_kind,
                        "header": header,
                        "theorem": theorem,
                        "full_generation": r.response_text,
                        "lean": lean,
                        "check": check_sketch(lean),
                        # progressively filled in below (verification -> proving -> grouping)
                        "passed_with": None,
                        "passed_raw": None,
                        "valid": False,
                        "valid_raw": False,
                        "all_lemmas_proved": False,
                        "solved_by_decomposition": False,
                        "full_proof": None,
                        "seed_solve_rate": 0.0,
                    }
                )

        # STRUCTURAL filter + circular (target-copy) lemma filter: drop sketches whose helper lemma
        # just restates the seed (same signature) -- assuming a copy of the goal is not a decomposition.
        # decomposition_imp keeps EVERY structurally-valid sketch (target-copy filter disabled).
        structural = [sk for sk in sk_list if sk["check"]["structural_valid"]]
        if imp_mode:
            n_dropped = 0
        else:
            _target_copy = [_sketch_has_target_copy_lemma(sk) for sk in structural]
            n_dropped = sum(_target_copy)
            structural = [sk for sk, bad in zip(structural, _target_copy) if not bad]

        # Validity = glue proof body spliced under the REAL seed (lemmas -> sorry) type-checks; this
        # pass is the drift guard. The raw pass (as generated) only feeds the "valid without" diagnostic.
        with_files = [pinned_assemble(sk["header"], sk["theorem"], sk["lean"]) for sk in structural]
        raw_files = [raw_assemble(sk["header"], sk["lean"]) for sk in structural]
        combined_outs = _verify(with_files + raw_files, f"sketch_{seed_kind}")
        with_outs = combined_outs[: len(with_files)]
        raw_outs = combined_outs[len(with_files):]

        valid: List[dict] = []
        n_valid_raw = 0
        for sk, wo, ro in zip(structural, with_outs, raw_outs):
            sk["passed_with"] = _pass(wo.output)
            sk["passed_raw"] = _pass(ro.output)
            sk["valid"] = sk["passed_with"]
            sk["valid_raw"] = sk["passed_raw"]
            n_valid_raw += int(sk["valid_raw"])
            if sk["valid"]:
                valid.append(sk)

        # EXTRACT helper-lemma STATEMENTS into records (linked back to the sketch). Standard
        # decomposition extracts from LEAN-VALID sketches only; decomposition_imp extracts from
        # EVERY structurally-valid sketch, so the prover also attempts lemmas from sketches whose
        # glue did not type-check (lemmas from valid AND invalid sketches).
        extract_source = structural if imp_mode else valid
        records: List[dict] = []
        for sk in extract_source:
            sk["lemma_decls"] = split_lemmas(sk["lean"])
            for k, decl in enumerate(sk["lemma_decls"]):
                idx = len(records)
                records.append(
                    {
                        "key": f"{sk['seed_id']}#L{k}#{idx}",
                        "sketch": sk,
                        "lemma_index": k,
                        "decl": decl,
                        "header": sk["header"],
                        "statement": lemma_statement(decl),
                        "prove_key": None,
                        "working_proof": None,
                        "solve_rate": 0.0,
                    }
                )

        funnel = {
            "generated": len(sk_list),
            "has_lemma": sum(1 for sk in sk_list if sk["check"]["n_lemmas"] >= 1),
            "has_glue": sum(1 for sk in sk_list if sk["check"]["has_glue_theorem"]),
            "glue_no_sorry": sum(1 for sk in sk_list if sk["check"]["glue_no_sorry"]),
            "structural": len(structural),
            "dropped_target_copy": n_dropped,
            "valid_with": len(valid),
            "valid_without": n_valid_raw,
        }
        return sk_list, valid, records, funnel

    # ===================== ROUND 1: decompose the unsolved TARGET theorems =====================
    seeds_r1 = [(s.id, s.header, s.theorem, _num_sketches_for(s)) for s in seed_statements]
    logger.info(
        f"[sketch] iter {iteration}: ROUND-1 {len(seed_statements)} unsolved targets "
        f"-> {sum(n for *_, n in seeds_r1)} sketch prompts"
    )
    sketches_r1, valid_r1, records_r1, funnel_r1 = _gen_and_filter(seeds_r1, "target")
    depth1_uniques = _dedup_round(records_r1, "l1")  # L1: depth-1 lemmas, deduped within round 1

    # ===================== ROUND 2: decompose the deduped depth-1 LEMMAS =====================
    sketches_r2: List[dict] = []
    valid_r2: List[dict] = []
    records_r2: List[dict] = []
    depth2_uniques: List[dict] = []
    funnel_r2: Dict[str, int] = {}
    recurse_lemmas: List[dict] = []
    if sketch_recursion_depth >= 2 and depth1_uniques:
        recurse_lemmas = depth1_uniques
        if max_lemmas_to_recurse is not None and len(recurse_lemmas) > max_lemmas_to_recurse:
            recurse_lemmas = random.sample(recurse_lemmas, max_lemmas_to_recurse)
        seeds_r2 = [
            (rec["prove_key"], rec["header"], _lemma_to_theorem_target(rec["statement"]), sketches_per_lemma)
            for rec in recurse_lemmas
        ]
        logger.info(
            f"[sketch] iter {iteration}: ROUND-2 {len(recurse_lemmas)} depth-1 lemmas "
            f"-> {len(recurse_lemmas) * sketches_per_lemma} sketch prompts"
        )
        sketches_r2, valid_r2, records_r2, funnel_r2 = _gen_and_filter(seeds_r2, "lemma")
        depth2_uniques = _dedup_round(records_r2, "l2")  # L2: depth-2 lemmas, deduped within round 2

    # Merge both rounds; every downstream step (prove / HARD slice / splice / save) runs over the union.
    sketches = sketches_r1 + sketches_r2
    valid_sketches = valid_r1 + valid_r2
    lemma_records = records_r1 + records_r2
    unique_lemmas = depth1_uniques + depth2_uniques  # L1 U L2 for the prover (per-round dedup; no cross-dedup)

    n_has_lemma = funnel_r1["has_lemma"] + funnel_r2.get("has_lemma", 0)
    n_has_glue = funnel_r1["has_glue"] + funnel_r2.get("has_glue", 0)
    n_glue_no_sorry = funnel_r1["glue_no_sorry"] + funnel_r2.get("glue_no_sorry", 0)
    n_structural = funnel_r1["structural"] + funnel_r2.get("structural", 0)
    n_dropped_target_copy = funnel_r1["dropped_target_copy"] + funnel_r2.get("dropped_target_copy", 0)
    n_valid_with = len(valid_sketches)
    n_valid_without = funnel_r1["valid_without"] + funnel_r2.get("valid_without", 0)
    logger.info(
        f"[sketch] iter {iteration}: structural {n_structural}, VALID (sorry-trick) {n_valid_with}, "
        f"valid (raw) {n_valid_without}"
    )

    n_unique_lemmas = len(unique_lemmas)
    n_dup_lemmas_merged = len(lemma_records) - n_unique_lemmas
    logger.info(
        f"[sketch] iter {iteration}: lemmas to prove after dedup = {n_unique_lemmas} "
        f"(from {len(lemma_records)} extracted; {n_dup_lemmas_merged} duplicates merged; "
        f"depth-1 {len(depth1_uniques)}, depth-2 {n_unique_lemmas - len(depth1_uniques)})"
    )

    # ============ 5. SAMPLE PROVER PROOFS: target theorems + helper lemmas ============
    # (kind, key, header, theorem_used_for_prompt_and_assembly)
    proof_jobs: List[tuple] = []
    for s in target_statements:
        for _ in range(proofs_per_sample):
            proof_jobs.append(("target", s.id, s.header, s.theorem))
    # only UNIQUE lemmas are proved (shared prove_key); the result fans out to all sketches below.
    for rec in unique_lemmas:
        for _ in range(lemma_proof_attempts):
            proof_jobs.append(("lemma", rec["prove_key"], rec["header"], rec["statement"]))

    attempts_by_key: Dict[str, List[dict]] = defaultdict(list)
    if proof_jobs:
        prover_prompts = [
            prover_config.prompt_getter(header=h, theorem=thm) for (_, _, h, thm) in proof_jobs
        ]
        logger.info(
            f"[sketch] iter {iteration}: {len(prover_prompts)} proof prompts "
            f"({len(target_statements)} targets + {n_unique_lemmas} unique lemmas "
            f"[{len(lemma_records)} extracted, {n_dup_lemmas_merged} dup merged])"
        )
        responses, reports = query_model_batch(
            prompts=prover_prompts,
            model_config=prover_config,
            resources_config=gen_resources_config,
        )
        util_reports.extend(reports)
        for (kind, key, header, theorem), r in zip(proof_jobs, responses):
            num_generated_tokens += r.output_token_count or 0
            num_input_tokens += r.input_token_count or 0
            proof_str = prover_config.output_extractor(r.response_text)
            has_proof = NO_CODE_FOUND_TAG not in proof_str
            attempts_by_key[key].append(
                {
                    "kind": kind,
                    "proof_str": proof_str,
                    "full_generation": r.response_text,
                    "output_tokens": r.output_tokens,
                    "log_probs": r.log_probs,
                    "has_proof": has_proof,
                    "lean_file": f"{header}{theorem}{proof_str}" if has_proof else None,
                    "is_correct": False,
                    "verification_dict": None,
                }
            )

    # ============================ 6. VERIFY PROOFS (complete) ============================
    to_verify = [a for atts in attempts_by_key.values() for a in atts if a["has_proof"]]
    proof_outs = _verify([a["lean_file"] for a in to_verify], "proofs")
    for a, out in zip(to_verify, proof_outs):
        a["is_correct"] = bool(out.verdict)  # verdict == Lean "complete"
        a["verification_dict"] = out.output if isinstance(out.output, dict) else None

    def _mk_proof(a: dict) -> Proof:
        return Proof(
            proof_str=a["proof_str"],
            full_generation=a["full_generation"],
            full_generation_tokens=a["output_tokens"],
            full_generation_logprobs=a["log_probs"],
            is_correct=a["is_correct"],
            verification_dict=a["verification_dict"],
            iteration_created=iteration,
        )

    def _solve_rate(key: str, denom: int) -> float:
        atts = attempts_by_key.get(key, [])
        return (sum(1 for a in atts if a["is_correct"]) / denom) if denom else 0.0

    # ============ 7. HARD filter (0 < sr <= 0.5) -> prover training statements ============
    prover_training_statements: List[Statement] = []
    provable_targets: List[Statement] = []
    target_solve_rates: List[float] = []
    for s in target_statements:
        sr = _solve_rate(s.id, proofs_per_sample)
        target_solve_rates.append(sr)
        if sr > 0:
            provable_targets.append(s)
        if _selected(sr):
            prover_training_statements.append(
                Statement(
                    id=str(s.id),
                    header=s.header,
                    theorem=s.theorem,
                    tag=StatementTag.TARGET.value,
                    source=s.source,
                    proofs=[_mk_proof(a) for a in attempts_by_key[s.id]],
                )
            )

    # solve-rate + working proof fan out to ALL records sharing a prove_key (each proved once).
    lemma_solve_rates: List[float] = []
    for rec in lemma_records:
        sr = _solve_rate(rec["prove_key"], lemma_proof_attempts)
        rec["solve_rate"] = sr
        lemma_solve_rates.append(sr)
        rec["working_proof"] = next(
            (a["proof_str"] for a in attempts_by_key.get(rec["prove_key"], []) if a["is_correct"]),
            None,
        )
    # prover-training slice: ONE statement per unique lemma (dedup), not per sketch occurrence.
    for rec in unique_lemmas:
        if _selected(rec["solve_rate"]):
            prover_training_statements.append(
                Statement(
                    id=rec["prove_key"].replace("#", "_"),
                    header=rec["header"],
                    theorem=rec["statement"],
                    tag=StatementTag.CONJECTURE.value,  # lemmas are the "conjectures" of this method
                    proofs=[_mk_proof(a) for a in attempts_by_key[rec["prove_key"]]],
                )
            )

    # ============ 8. GROUP: valid sketches with EVERY lemma proved -> splice + verify complete ============
    full_files: List[str] = []
    full_refs: List[dict] = []
    for sk in valid_sketches:
        decls = sk.get("lemma_decls", [])
        if not decls:
            continue
        recs = [r for r in lemma_records if r["sketch"] is sk]
        by_index = {r["lemma_index"]: r for r in recs}
        if not all(by_index.get(k) and by_index[k]["working_proof"] for k in range(len(decls))):
            continue
        working = {k: by_index[k]["working_proof"] for k in range(len(decls))}
        # PIN the canonical target (sk["theorem"], ends ':= by') in place of the model's glue
        # restatement so a 'complete' verdict proves the REAL target, never a drifted statement.
        full_files.append(splice_full_proof_pinned(sk["header"], sk["theorem"], sk["lean"], working))
        full_refs.append(sk)
    full_outs = _verify(full_files, "full")
    n_sketches_fully_proved = len(full_files)

    decomp_solved_ids: set = set()
    for sk, full, out in zip(full_refs, full_files, full_outs):
        sk["all_lemmas_proved"] = True  # by construction (only all-lemmas-proved sketches are here)
        if not bool(out.verdict):  # complete: fully proved by decomposition, no sorry
            continue
        sk["solved_by_decomposition"] = True
        sk["full_proof"] = full
        tid = sk["seed_id"]
        if tid in decomp_solved_ids:
            continue
        tstmt = prover_dataset.target_statements.get(tid)
        if tstmt is None:
            continue
        decomp_solved_ids.add(tid)
        if not any(
            (p.verification_dict or {}).get("solved_by") == "decomposition"
            for p in tstmt.proofs
        ):
            tstmt.proofs.append(
                Proof(
                    proof_str=full,
                    full_generation=full,
                    is_correct=True,
                    verification_dict={"solved_by": "decomposition", "complete": True},
                    iteration_created=iteration,
                )
            )

    # --------- prover DIRECT solves: mark solved (anti-forget cache up to 16), SGS-style ---------
    for s in provable_targets:
        proofs_list = prover_dataset.target_statements[s.id].proofs
        if len(proofs_list) < 16:
            room = 16 - len(proofs_list)
            correct = [a for a in attempts_by_key[s.id] if a["is_correct"]]
            proofs_list.extend([_mk_proof(a) for a in correct[:room]])
            seen: set = set()
            deduped: List[Proof] = []
            for p in proofs_list:
                if p.proof_str not in seen:
                    seen.add(p.proof_str)
                    deduped.append(p)
            prover_dataset.target_statements[s.id].proofs = deduped

    # ============ per-seed completeness rate (ssr) + depth-2 rescue accounting ============
    # ssr = (#complete sketches of a seed) / (#GENERATED for that seed). Denominator is the number
    # GENERATED (all rounds), per the locked spec. This is the signal that trains the sketch
    # generator: mode "completeness_hard" keeps a complete sketch iff its seed is HARD (0<ssr<=0.5).
    gen_by_seed: Dict[str, int] = defaultdict(int)
    complete_by_seed: Dict[str, int] = defaultdict(int)
    for sk in sketches:
        gen_by_seed[sk["seed_id"]] += 1
        if sk.get("solved_by_decomposition"):
            complete_by_seed[sk["seed_id"]] += 1
    for sk in sketches:
        denom = gen_by_seed[sk["seed_id"]]
        sk["seed_solve_rate"] = (complete_by_seed[sk["seed_id"]] / denom) if denom else 0.0

    # per-seed PROVER direct solve rate (target -> its target proofs; depth-1 lemma -> its l1# proofs).
    # Used by the "solverate_weighted" sketch-gen reward (weight = 1 - seed prover rate).
    for sk in sketches:
        denom_p = proofs_per_sample if sk.get("seed_kind") == "target" else lemma_proof_attempts
        sk["seed_prover_solve_rate"] = _solve_rate(sk["seed_id"], denom_p)

    # DIRECT completeness trains everything; the RECURSIVE counterfactual is logged only. A depth-1
    # lemma the prover could NOT prove directly (solve_rate==0) whose OWN round-2 sketch closed is a
    # genuine depth-2 rescue -- the single metric that justifies recursion (prior audit: ~0-2).
    depth1_direct_solved = {rec["prove_key"] for rec in depth1_uniques if rec["solve_rate"] > 0}
    depth2_rescue_count = len(
        {
            sk["seed_id"]
            for sk in sketches_r2
            if sk.get("solved_by_decomposition") and sk["seed_id"] not in depth1_direct_solved
        }
    )

    # per-unit-type ssr (targets from round-1, depth-1 lemmas from round-2) for the HARD-slice shape.
    target_ssrs = [
        complete_by_seed[s.id] / gen_by_seed[s.id] for s in seed_statements if gen_by_seed.get(s.id)
    ]
    lemma_seed_ids = {sk["seed_id"] for sk in sketches_r2}
    lemma_ssrs = [
        complete_by_seed[sid] / gen_by_seed[sid] for sid in lemma_seed_ids if gen_by_seed.get(sid)
    ]

    # ============================ SAVE DATASETS ============================
    prover_dataset.iterations.append(
        ProverIterationData(iteration=iteration, iter_data=prover_training_statements)
    )
    prover_dataset.save(prover_dataset_save_path or prover_dataset_path)

    # The decomposer is FROZEN (never trained); we still append an EMPTY conjecturer iteration so
    # train_prover_and_conjecturer's `iterations[-1]` bookkeeping stays valid.
    conjecturer_dataset.iterations.append(
        ConjectureIterationData(iteration=iteration, iter_data=[])
    )
    conjecturer_dataset.save(conjecturer_dataset_save_path or conjecturer_dataset_path)

    # ===================== SKETCH ARTIFACTS (for post-hoc analysis) =====================
    def _to_sketch(sk: dict) -> Sketch:
        chk = sk["check"]
        recs = sorted(
            (r for r in lemma_records if r["sketch"] is sk), key=lambda r: r["lemma_index"]
        )
        lemmas = [
            SketchLemma(
                lemma_id=r["key"],
                lemma_index=r["lemma_index"],
                decl=r["decl"],
                statement=r["statement"],
                num_attempts=len(attempts_by_key.get(r["prove_key"], [])),
                num_correct=sum(1 for a in attempts_by_key.get(r["prove_key"], []) if a["is_correct"]),
                solve_rate=r["solve_rate"],
                working_proof=r["working_proof"],
                selected_for_prover_training=_selected(r["solve_rate"]),
            )
            for r in recs
        ]
        return Sketch(
            seed_id=sk["seed_id"],
            header=sk["header"],
            target_theorem=sk["theorem"],
            full_generation=sk.get("full_generation", ""),
            lean=sk.get("lean"),
            n_lemmas=chk["n_lemmas"],
            lemma_names=chk["lemma_names"],
            has_glue_theorem=chk["has_glue_theorem"],
            glue_no_sorry=chk["glue_no_sorry"],
            glue_cites_lemma=chk["glue_cites_lemma"],
            structural_valid=chk["structural_valid"],
            passed_lean_with_sorry_trick=sk.get("passed_with"),
            passed_lean_raw=sk.get("passed_raw"),
            valid=bool(sk.get("valid", False)),
            lemmas=lemmas,
            all_lemmas_proved=bool(sk.get("all_lemmas_proved", False)),
            solved_by_decomposition=bool(sk.get("solved_by_decomposition", False)),
            full_proof=sk.get("full_proof"),
            iteration_created=iteration,
            seed_kind=sk.get("seed_kind", "target"),
            seed_solve_rate=float(sk.get("seed_solve_rate", 0.0)),
            seed_prover_solve_rate=float(sk.get("seed_prover_solve_rate", 0.0)),
        )

    all_sketch_objs = [_to_sketch(sk) for sk in sketches]
    valid_sketch_objs = [so for so in all_sketch_objs if so.valid]

    # ============ CROSS-ITERATION HARVEST (opt-in: SGS_CROSS_ITER_HARVEST=1) ============
    # Forward-chain the accumulated proof bank against the PENDING valid-incomplete sketches: any
    # sketch whose helper lemmas are ALL proved by now (this iter or an earlier one) is re-spliced
    # with the CANONICAL target pinned and Lean-verified; a complete one closes its target across
    # iterations and joins THIS iteration's sketch-generator training slice. depth-1 and depth-2
    # atoms share one bank. The bank+pending persist per iteration (backed up) like the sketch
    # buffer. Marks solved targets in prover_dataset (re-saved) so they leave the pool next round.
    n_harvested = 0
    if cross_iter_harvest:
        from sgs.pipeline import cross_iter_harvest as _cih

        _hstate = _cih.load_state(harvest_state_path)
        _new_certs, _new_pending = _cih.build_iteration_inputs(all_sketch_objs)

        def _harvest_verify(files: List[str]) -> List[bool]:
            return [bool(o.verdict) for o in _verify(files, "harvest")]

        _rescued = _cih.run_harvest(
            _hstate, _new_certs, _new_pending, _harvest_verify,
            per_target_cap=harvest_per_target_cap,
        )
        for r in _rescued:
            tstmt = prover_dataset.target_statements.get(r["seed_id"])
            if tstmt is not None and not any(
                (p.verification_dict or {}).get("solved_by") == "decomposition" for p in tstmt.proofs
            ):
                tstmt.proofs.append(
                    Proof(
                        proof_str=r["full_proof"],
                        full_generation=r["full_proof"],
                        is_correct=True,
                        verification_dict={"solved_by": "decomposition", "complete": True, "cross_iter": True},
                        iteration_created=iteration,
                    )
                )
            valid_sketch_objs.append(
                Sketch(
                    seed_id=r["seed_id"],
                    header=r["header"],
                    target_theorem=r["target_theorem"],
                    full_generation=r["full_generation"],
                    lean=r["lean"],
                    valid=True,
                    all_lemmas_proved=True,
                    solved_by_decomposition=True,
                    full_proof=r["full_proof"],
                    iteration_created=iteration,
                    seed_kind="target",
                    seed_solve_rate=0.5,  # passes completeness_hard; solverate_hard uses the prover rate
                    seed_prover_solve_rate=r["seed_prover_solve_rate"],
                )
            )
        if harvest_state_save_path:
            _cih.save_state(_hstate, harvest_state_save_path)
        if _rescued:
            prover_dataset.save(prover_dataset_save_path or prover_dataset_path)
        n_harvested = len(_rescued)
        logger.info(
            f"[sketch] iter {iteration}: cross-iter harvest rescued {n_harvested} target(s) "
            f"(bank={len(_hstate['bank'])}, pending={len(_hstate['pending'])})"
        )
        if wandb_run is not None:
            # bank/pending composition distinguishes cross-iter DIRECT reuse from depth-2 rescue
            # certs, and round-1 (target) vs round-2 (lemma) pending backlog -- the "recursive
            # closure explosion" watchers (a ballooning round-2 backlog with a flat bank signals
            # redundant, unrescuable pending rules; see decomp-vs-frozenconj-comparison notes).
            _n_direct_certs = sum(1 for c in _hstate["bank"].values() if c.get("kind") == "direct")
            _n_pending_r1 = sum(1 for p in _hstate["pending"] if p.get("is_round1"))
            wandb_run.log(
                {
                    "decomposition/cross_iter_rescued": n_harvested,
                    # state["solved"] accumulates every seed_id ever rescued (beyond per_target_cap
                    # too) -> the harvest's cumulative, attributable-to-this-feature solve count.
                    "decomposition/cumulative_cross_iter_rescued": len(_hstate["solved"]),
                    "decomposition/harvest_bank_size": len(_hstate["bank"]),
                    "decomposition/harvest_bank_direct_certs": _n_direct_certs,
                    "decomposition/harvest_bank_decomp_certs": len(_hstate["bank"]) - _n_direct_certs,
                    "decomposition/harvest_pending_size": len(_hstate["pending"]),
                    "decomposition/harvest_pending_round1_targets": _n_pending_r1,
                    "decomposition/harvest_pending_round2_lemmas": len(_hstate["pending"]) - _n_pending_r1,
                    "decomposition/harvest_tried_failed_cumulative": len(_hstate["tried_failed"]),
                    "iteration": iteration,
                }
            )

    # (a) cumulative curated dataset. By default it holds the VALID sketches only. In the imp
    #     trained-generator mode (store_structural_sketches) it holds EVERY structurally-valid sketch
    #     (Lean-valid AND non-compiling) so the sketch reward's lemma_p70 can be computed over ALL
    #     lemmas sent to the prover; the trainer still trains only on the Lean-valid ones. One
    #     SketchIterationData per iteration (mirrors ConjecturerDataset).
    if sketch_dataset_path and os.path.exists(sketch_dataset_path):
        sketch_dataset = SketchDataset.load(sketch_dataset_path)
    else:
        sketch_dataset = SketchDataset()
    if store_structural_sketches:
        # keep every structurally-valid sketch (for the p70 population), plus the harvest-rescued
        # complete sketches (appended to valid_sketch_objs above, not present in all_sketch_objs).
        _structural = [so for so in all_sketch_objs if so.structural_valid]
        _struct_ids = {id(o) for o in _structural}
        _harvest_extra = [so for so in valid_sketch_objs if id(so) not in _struct_ids]
        sketch_train_objs = _structural + _harvest_extra
    else:
        sketch_train_objs = valid_sketch_objs
    sketch_dataset.iterations.append(
        SketchIterationData(iteration=iteration, iter_data=sketch_train_objs)
    )
    if sketch_dataset_save_path:
        sketch_dataset.save(sketch_dataset_save_path)

    # (b) full per-iteration dump: EVERY generated sketch + the first-round (pass) verdicts.
    if all_sketches_save_path:
        dump = {
            "iteration": iteration,
            "num_sketches": len(all_sketch_objs),
            "num_structural_valid": n_structural,
            "num_valid_with_sorry_trick": n_valid_with,
            "num_valid_without_sorry_trick": n_valid_without,
            "num_sketches_fully_proved": n_sketches_fully_proved,
            "num_targets_solved_by_decomposition": len(decomp_solved_ids),
            "sketches": [so.model_dump() for so in all_sketch_objs],
        }
        os.makedirs(os.path.dirname(all_sketches_save_path) or ".", exist_ok=True)
        with open(all_sketches_save_path, "w", encoding="utf-8") as f:
            json.dump(dump, f, indent=2, ensure_ascii=False)

    # ============================ METRICS ============================
    cumulative_solved = sum(
        1 for s in prover_dataset.target_statements.values() if len(s.proofs) > 0
    )
    cumulative_decomp = sum(
        1
        for s in prover_dataset.target_statements.values()
        if any((p.verification_dict or {}).get("solved_by") == "decomposition" for p in s.proofs)
    )
    n_lemmas_proved = sum(1 for r in lemma_records if r["working_proof"])
    n_unique_lemmas_proved = sum(1 for r in unique_lemmas if r["working_proof"])
    # imp_mode extracts lemmas from EVERY structural sketch; count the ones whose parent sketch
    # failed the pinned-target Lean check (0 in standard decomposition, which extracts from valid only).
    n_lemmas_from_invalid = sum(1 for r in lemma_records if not r["sketch"].get("valid", False))
    avg_lemma_sr = (sum(lemma_solve_rates) / len(lemma_solve_rates)) if lemma_solve_rates else 0.0
    frac_lemmas_provable = (
        sum(1 for sr in lemma_solve_rates if sr > 0) / len(lemma_solve_rates)
        if lemma_solve_rates
        else 0.0
    )
    overall_solve_rate = sum(1 for sr in target_solve_rates if sr > 0) / max(
        len(target_solve_rates), 1
    )

    # ---- monitoring aggregates (logging ONLY; reward/selection unchanged) ----
    valid_n_lemmas = [sk["check"]["n_lemmas"] for sk in valid_sketches]
    avg_n_lemmas = (sum(valid_n_lemmas) / len(valid_n_lemmas)) if valid_n_lemmas else 0.0
    frac_glue_cites = (
        sum(1 for sk in valid_sketches if sk["check"]["glue_cites_lemma"]) / len(valid_sketches)
        if valid_sketches
        else 0.0
    )
    avg_gen_len = (
        sum(len(sk.get("full_generation") or "") for sk in sketches) / len(sketches)
        if sketches
        else 0.0
    )
    frac_valid_all_proved = n_sketches_fully_proved / max(n_valid_with, 1)
    frac_structural_pass_pinned = n_valid_with / max(n_structural, 1)

    logger.info(
        f"[sketch] iter {iteration}: targets solved by decomposition={len(decomp_solved_ids)} "
        f"(cumulative decomp={cumulative_decomp}); prover direct={len(provable_targets)}; "
        f"cumulative solved total={cumulative_solved}; prover-train stmts={len(prover_training_statements)}"
    )

    # Per-iteration generations (sketch prompts + every proof attempt) and the running
    # cumulative total, logged below as the generations x-axis.
    num_generations = len(sketches) + len(proof_jobs)
    total_num_generations = current_num_generations + num_generations

    if wandb_run is not None:
        wandb_run.log(
            {
                "iteration": iteration,
                # charts/ = dashboard section (tinker-loop convention). Bare `num_generations`
                # is kept too so full_pipeline's resume recovery (history["num_generations"])
                # and standard-pipeline parity keep working.
                "charts/num_generations": total_num_generations,
                "num_generations": total_num_generations,
                # ---- sketch generation funnel ----
                "decomposition/num_unsolved_targets_seeded": len(seed_statements),
                "decomposition/num_sketches_generated": len(sketches),
                "decomposition/num_has_geq1_lemma": n_has_lemma,
                "decomposition/num_has_glue_theorem": n_has_glue,
                "decomposition/num_glue_no_sorry": n_glue_no_sorry,
                "decomposition/num_structural_valid": n_structural,
                "decomposition/num_sketches_dropped_target_copy_lemma": n_dropped_target_copy,
                "decomposition/num_sketches_pass_lean": n_valid_with,
                "decomposition/num_valid_with_sorry_trick": n_valid_with,
                "decomposition/num_valid_without_sorry_trick": n_valid_without,
                "decomposition/sorry_trick_rescued": n_valid_with - n_valid_without,
                # ---- lemmas ----
                "decomposition/imp_mode": int(imp_mode),
                "decomposition/num_lemmas_extracted": len(lemma_records),
                "decomposition/num_lemmas_from_invalid_sketches": n_lemmas_from_invalid,
                "decomposition/num_unique_lemmas_after_dedup": n_unique_lemmas,
                "decomposition/num_duplicate_lemmas_merged": n_dup_lemmas_merged,
                "decomposition/num_lemmas_proved": n_lemmas_proved,
                "decomposition/num_unique_lemmas_proved": n_unique_lemmas_proved,
                "decomposition/avg_lemma_solve_rate": avg_lemma_sr,
                "decomposition/frac_lemmas_provable": frac_lemmas_provable,
                # ---- targets solved ----
                "decomposition/num_sketches_fully_proved": n_sketches_fully_proved,
                "decomposition/num_targets_solved_by_decomposition": len(decomp_solved_ids),
                "decomposition/cumulative_targets_solved_by_decomposition": cumulative_decomp,
                "decomposition/cumulative_targets_solved_by_decomposition_pct": 100.0
                * cumulative_decomp
                / max(len(prover_dataset.target_statements), 1),
                "decomposition/num_targets_solved_by_prover_this_iter": len(provable_targets),
                "decomposition/cumulative_targets_solved_total": cumulative_solved,
                "decomposition/cumulative_targets_solved_pct": 100.0
                * cumulative_solved
                / max(len(prover_dataset.target_statements), 1),
                # ---- prover training slice ----
                "decomposition/num_prover_training_statements": len(prover_training_statements),
                # ---- degeneracy / hack monitors (logging only) ----
                "decomposition/avg_n_lemmas": avg_n_lemmas,
                "decomposition/frac_glue_cites_lemma": frac_glue_cites,
                "decomposition/avg_generation_length_chars": avg_gen_len,
                "decomposition/frac_valid_all_lemmas_proved": frac_valid_all_proved,
                "decomposition/frac_structural_valid_pass_pinned": frac_structural_pass_pinned,
                # ---- SGS-parity keys ----
                "data_gen/num_seed_statements": len(seed_statements),
                "data_gen/num_provable_statements": len(provable_targets),
                "data_gen/overall_solve_rate": overall_solve_rate,
                "data_gen/cumulative_num_target_problems_solved_d_3k": cumulative_solved,
                "data_gen/cumulative_solve_rate_pct": 100.0
                * cumulative_solved
                / max(len(prover_dataset.target_statements), 1),
                "timing/step_A_sketch_data_gen_time(mins)": (time.time() - t0) / 60,
            }
        )
        # Distributions as matplotlib images (SGS convention). n_lemmas = over-decomposition
        # watcher; lemma solve rates = reward-signal shape.
        if valid_n_lemmas:
            fig = plt.figure(figsize=(8, 6))
            plt.hist(valid_n_lemmas, bins=range(1, max(valid_n_lemmas) + 2))
            plt.xlabel("n_lemmas per valid sketch")
            plt.ylabel("Count")
            plt.title("Distribution of Lemmas per Valid Sketch")
            wandb_run.log(
                {"decomposition/n_lemmas_histogram": wandb.Image(fig), "iteration": iteration}
            )
            plt.close()
        if lemma_solve_rates:
            fig = plt.figure(figsize=(8, 6))
            plt.hist(lemma_solve_rates, bins=20)
            plt.xlabel("Lemma solve rate")
            plt.ylabel("Count")
            plt.title("Distribution of Lemma Solve Rates")
            wandb_run.log(
                {
                    "decomposition/lemma_solve_rate_histogram": wandb.Image(fig),
                    "iteration": iteration,
                }
            )
            plt.close()

    if wandb_run is not None:
        n_ct_hard = sum(
            1
            for sk in sketches_r1
            if sk.get("solved_by_decomposition") and 0 < sk.get("seed_solve_rate", 0.0) <= 0.5
        )
        n_cl_hard = sum(
            1
            for sk in sketches_r2
            if sk.get("solved_by_decomposition") and 0 < sk.get("seed_solve_rate", 0.0) <= 0.5
        )
        wandb_run.log(
            {
                "iteration": iteration,
                # ---- per-round generation funnel ----
                "decomposition/round1_sketches_generated": funnel_r1["generated"],
                "decomposition/round1_valid": funnel_r1["valid_with"],
                "decomposition/round1_dropped_target_copy": funnel_r1["dropped_target_copy"],
                "decomposition/round2_sketches_generated": funnel_r2.get("generated", 0),
                "decomposition/round2_valid": funnel_r2.get("valid_with", 0),
                "decomposition/round2_dropped_target_copy": funnel_r2.get("dropped_target_copy", 0),
                # ---- recursion tree ----
                "decomposition/num_depth1_lemmas_pre_dedup": len(records_r1),
                "decomposition/num_depth2_lemmas_pre_dedup": len(records_r2),
                "decomposition/num_depth1_lemmas": len(depth1_uniques),
                "decomposition/num_depth1_lemmas_recursed": len(recurse_lemmas),
                "decomposition/num_depth2_unique_lemmas": n_unique_lemmas - len(depth1_uniques),
                # ---- the ROI metric for depth-2 (rescues the prover could not do directly) ----
                "decomposition/depth2_rescue_count": depth2_rescue_count,
                # ---- per-unit completeness (ssr) driving the sketch-gen HARD slice ----
                "decomposition/num_targets_with_sketches": len(target_ssrs),
                "decomposition/target_ssr_mean": (sum(target_ssrs) / len(target_ssrs)) if target_ssrs else 0.0,
                "decomposition/frac_targets_ssr_hard": (sum(1 for x in target_ssrs if 0 < x <= 0.5) / len(target_ssrs)) if target_ssrs else 0.0,
                "decomposition/frac_targets_ssr_all_complete": (sum(1 for x in target_ssrs if x >= 1.0) / len(target_ssrs)) if target_ssrs else 0.0,
                "decomposition/frac_targets_ssr_none": (sum(1 for x in target_ssrs if x == 0.0) / len(target_ssrs)) if target_ssrs else 0.0,
                "decomposition/num_lemmas_with_sketches": len(lemma_ssrs),
                "decomposition/lemma_ssr_mean": (sum(lemma_ssrs) / len(lemma_ssrs)) if lemma_ssrs else 0.0,
                "decomposition/frac_lemmas_ssr_hard": (sum(1 for x in lemma_ssrs if 0 < x <= 0.5) / len(lemma_ssrs)) if lemma_ssrs else 0.0,
                # ---- sketch-gen training pool (complete sketches on the HARD frontier) ----
                "decomposition/num_complete_sketches_target_hard": n_ct_hard,
                "decomposition/num_complete_sketches_lemma_hard": n_cl_hard,
                "decomposition/num_complete_sketches_train_total": n_ct_hard + n_cl_hard,
                # ---- cost accounting (to weigh depth-2 against its rescue/augmentation value) ----
                "decomposition/cost_sketch_gens_round1": funnel_r1["generated"],
                "decomposition/cost_sketch_gens_round2": funnel_r2.get("generated", 0),
                "decomposition/cost_proof_attempts": len(proof_jobs),
            }
        )
        if target_ssrs:
            fig = plt.figure(figsize=(8, 6))
            plt.hist(target_ssrs, bins=20)
            plt.xlabel("target sketch solve rate (ssr)")
            plt.ylabel("Count")
            plt.title("Distribution of Target Completeness Rates (round-1)")
            wandb_run.log({"decomposition/target_ssr_histogram": wandb.Image(fig), "iteration": iteration})
            plt.close()
        if lemma_ssrs:
            fig = plt.figure(figsize=(8, 6))
            plt.hist(lemma_ssrs, bins=20)
            plt.xlabel("depth-1 lemma sketch solve rate (ssr)")
            plt.ylabel("Count")
            plt.title("Distribution of Depth-1 Lemma Completeness Rates (round-2)")
            wandb_run.log({"decomposition/lemma_ssr_histogram": wandb.Image(fig), "iteration": iteration})
            plt.close()

    return IterationMetadata(
        num_generated_conjectures=len(sketches),
        num_target_statements=len(seed_statements),
        proofs_per_statement=proofs_per_sample,
        num_generated_proofs=len(proof_jobs),
        num_generations=num_generations,
        num_generated_tokens=num_generated_tokens,
        num_input_tokens=num_input_tokens,
        util_reports=util_reports,
        total_num_generations=total_num_generations,
    )
