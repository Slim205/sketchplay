#!/usr/bin/env python3
"""Pydantic types for the DECOMPOSITION sketch datasets (NEW; decomposition path only).

Mirrors the SGS ``ConjecturerDataset`` / ``ConjectureIterationData`` / ``Conjecture`` structure so
the sketch pipeline can persist per-iteration snapshots the same way SGS persists conjectures.
Nothing in the standard SGS pipeline imports this module, so existing runs are unaffected.

Two artifacts are written each iteration by ``step1_sketch_gen.sketch_data_gen``:

  * ``sketch_dataset_{i}.pkl``  — a cumulative ``SketchDataset`` (one ``SketchIterationData`` per
    iteration) holding ONLY the VALID sketches, each with its helper lemmas' solve rates and the
    decomposition-solved status. This is the curated dataset for analysis.
  * ``all_sketches_{i}.json``   — a per-iteration dump of EVERY generated sketch with its structural
    check and the first-round Lean verdicts (the ``pass`` result WITH and WITHOUT the sorry-trick),
    for funnel analysis.

The lemma <-> sketch linkage is explicit: each ``Sketch`` nests its ``SketchLemma`` list (ordered by
``lemma_index``), and every ``SketchLemma.lemma_id`` encodes its parent target (``{seed_id}#L{k}#...``).
"""
import json
import os
import pickle
import tempfile
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def _atomic_json_dump(path: str, data: Dict[str, Any]) -> None:
    """Atomically write JSON to avoid NFS partial/corrupt writes."""
    dir_path = os.path.dirname(path) or "."
    os.makedirs(dir_path, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=dir_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _assert_and_get_file_ext(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    assert ext in {".json", ".pkl"}, f"Expected path ending in .json or .pkl, got: {path}"
    return ext


class SketchLemma(BaseModel):
    """One helper lemma of a sketch, with the prover's pass@N outcome on it."""

    lemma_id: str  # "{seed_id}#L{lemma_index}#{global_index}" -> links back to the parent sketch/target
    lemma_index: int  # position within the sketch (0-based)
    decl: str  # the raw `lemma ... := by <maybe inline proof>` as generated
    statement: str  # normalized prover problem: `lemma ... := by`
    num_attempts: int = 0
    num_correct: int = 0
    solve_rate: float = 0.0
    working_proof: Optional[str] = None  # a verified-correct proof body, if any was found
    selected_for_prover_training: bool = False  # 0 < solve_rate <= 0.5 (HARD)


class Sketch(BaseModel):
    """A single generated decomposition sketch + everything that happened to it this iteration."""

    seed_id: str  # id of the target statement this sketch decomposes
    header: str
    target_theorem: str
    full_generation: str  # the raw decomposer output (includes the ```lean4 block)
    lean: Optional[str] = None  # the extracted ```lean4 block (helper lemmas + glue)
    # ---- structural check (parse.check_sketch) ----
    n_lemmas: int = 0
    lemma_names: List[str] = Field(default_factory=list)
    has_glue_theorem: bool = False
    glue_no_sorry: bool = False
    glue_cites_lemma: bool = False
    structural_valid: bool = False
    # ---- first-round Lean verification (the "pass" thing) ----
    passed_lean_with_sorry_trick: Optional[bool] = None  # compiles after normalizing lemmas to sorry
    passed_lean_raw: Optional[bool] = None  # compiles exactly as generated (WITHOUT baseline)
    valid: bool = False  # structural_valid AND passed_lean_with_sorry_trick
    # ---- lemma proving + grouping (populated for VALID sketches) ----
    lemmas: List[SketchLemma] = Field(default_factory=list)
    all_lemmas_proved: bool = False  # every helper lemma got >=1 working proof (pass@N)
    solved_by_decomposition: bool = False  # spliced full proof type-checked (complete, no sorry)
    full_proof: Optional[str] = None  # the assembled full proof of the target, if solved
    iteration_created: Optional[int] = None
    # ---- recursion / weighted-SFT (depth-2 sketch generator) ----
    seed_kind: str = "target"  # "target" (round-1: decomposes a target) or "lemma" (round-2: decomposes a depth-1 lemma)
    seed_solve_rate: float = 0.0  # per-seed completeness rate (ssr): #complete sketches of this seed / #generated
    seed_prover_solve_rate: float = 0.0  # the SEED's own direct prover pass@N rate (target, or depth-1 lemma for round-2)


class SketchIterationData(BaseModel):
    iteration: int
    iter_data: List[Sketch]


class SketchDataset(BaseModel):
    """Cumulative curated dataset of VALID sketches (one SketchIterationData per iteration)."""

    iterations: List[SketchIterationData] = Field(default_factory=list)

    @classmethod
    def load(cls, path: str) -> "SketchDataset":
        ext = _assert_and_get_file_ext(path)
        if ext == ".pkl":
            with open(path, "rb") as f:
                dataset: SketchDataset = pickle.load(f)
            return dataset
        with open(path, "rb") as f:
            raw = f.read()
        return cls(**json.loads(raw.decode("utf-8")))

    def save(self, path: str) -> None:
        ext = _assert_and_get_file_ext(path)
        if ext == ".pkl":
            with open(path, "wb") as f:
                pickle.dump(self, f)
            return
        _atomic_json_dump(path, self.model_dump())
