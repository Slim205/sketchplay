#!/usr/bin/env python3
"""Parse a generated decomposition SKETCH and apply the sorry-trick.

Pure stdlib (only ``re``), so the sketch-decomposition self-play pipeline can import it without
pulling in torch or vllm.
It is NEW code used ONLY by the decomposition path; nothing in the standard SGS pipeline
imports it, so existing runs are unaffected.

A *sketch* is the decomposition analogue of an SGS conjecture: instead of proposing a new
theorem, the generator proposes a *plan* for the target — a handful of standalone helper

    lemma <name> <binders> : <statement> := by sorry

declarations, followed by a GLUE ``theorem`` that re-proves the target by combining those
lemmas **by name** (``exact lemmaName ...``, ``have h := lemmaName ...``, ``apply lemmaName``).

Two things happen here:
  1. PARSING          — split the model output into helper lemmas + the glue theorem.
  2. THE SORRY-TRICK  — ``lemma_to_sorry`` / ``assemble_lean``: rewrite every helper-lemma body
                        to ``:= by sorry`` before we Lean-check the sketch. The sketch only needs
                        the lemma STATEMENTS (the decomposition); the PROVER discharges them
                        later. This is MONOTONIC — sorry-ing a lemma can only make the glue
                        easier to type-check, so it never breaks an already-valid sketch and
                        rescues ones whose inline lemma proofs were wrong.
"""
from __future__ import annotations

import re


# ----------------------------------------------------------------------------------------
# extract the Lean code block from a raw model generation
# ----------------------------------------------------------------------------------------
def extract_lean(text: str):
    """Return the LAST ```lean4 (or ```) fenced code block in ``text``, or None."""
    if not text:
        return None
    blocks = re.findall(r"```lean4?\s*\n(.*?)```", text, re.DOTALL)
    if not blocks:
        blocks = re.findall(r"```\s*\n(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() if blocks else None


# ----------------------------------------------------------------------------------------
# split a sketch into helper lemmas + the glue theorem
# ----------------------------------------------------------------------------------------
def split_lemmas(lean: str):
    """Top-level ``lemma ...`` declaration chunks (boundaries at ``^lemma`` / ``^theorem``)."""
    if not lean:
        return []
    starts = [m.start() for m in re.finditer(r"(?m)^\s*(?:lemma|theorem)\b", lean)]
    if not starts:
        return []
    starts.append(len(lean))
    chunks = [lean[starts[i]:starts[i + 1]].strip() for i in range(len(starts) - 1)]
    return [c for c in chunks if c.startswith("lemma")]


def glue_theorem(lean: str):
    """The glue proof = from the LAST top-level ``theorem`` to the end (target restated + proved)."""
    if not lean:
        return None
    starts = [m.start() for m in re.finditer(r"(?m)^\s*theorem\b", lean)]
    return lean[starts[-1]:].strip() if starts else None


def lemma_name(decl: str):
    m = re.match(r"lemma\s+([A-Za-z_][\w']*)", decl)
    return m.group(1) if m else "?"


def lemma_is_sorry(decl: str):
    """True iff the lemma body is exactly ``sorry`` (an open subgoal), not an inline proof."""
    has_sorry = re.search(r":=\s*(?:by\s+)?sorry\b", decl) is not None
    other = re.search(r":=\s*by\s+(?!sorry\b)\S", decl) is not None
    return has_sorry and not other


# ----------------------------------------------------------------------------------------
# THE SORRY-TRICK
# ----------------------------------------------------------------------------------------
def lemma_to_sorry(decl: str) -> str:
    """Keep the lemma SIGNATURE, replace whatever body it has with ``:= by sorry``."""
    m = re.search(r":=", decl)
    head = (decl[:m.start()] if m else decl).rstrip()
    return head + " := by sorry"


def lemma_statement(decl: str) -> str:
    """The lemma reduced to a prover problem: signature ending in ``:= by`` (proof to be filled)."""
    m = re.search(r":=", decl)
    head = (decl[:m.start()] if m else decl).rstrip()
    return head + " := by"


# ----------------------------------------------------------------------------------------
# structural validity + assembly for the Lean check
# ----------------------------------------------------------------------------------------
def check_sketch(lean: str):
    """Structural validity of a parsed sketch (no Lean needed).

    A sketch is structurally valid iff it parses into >=1 helper lemma AND has a glue theorem
    whose body contains no ``sorry``. We do NOT require the model to leave the lemmas as ``sorry``
    (it usually proves them inline) — they are normalized to ``sorry`` at assembly time.
    """
    lemmas = split_lemmas(lean)
    glue = glue_theorem(lean)
    names = [lemma_name(x) for x in lemmas]
    n_lemmas = len(lemmas)
    has_glue = glue is not None
    glue_no_sorry = has_glue and ("sorry" not in glue)
    glue_cites = has_glue and any(
        re.search(r"\b" + re.escape(nm) + r"\b", glue) for nm in set(names) if nm != "?")
    return {
        "n_lemmas": n_lemmas,
        "lemma_names": names,
        "lemmas_left_sorry": n_lemmas > 0 and all(lemma_is_sorry(x) for x in lemmas),  # info only
        "has_glue_theorem": has_glue,
        "glue_no_sorry": glue_no_sorry,
        "glue_cites_lemma": glue_cites,      # glue references a lemma by name = real decomposition
        "structural_valid": (n_lemmas >= 1) and has_glue and glue_no_sorry,
    }


def assemble_lean(header: str, lean: str) -> str:
    """Build the Lean file to type-check: canonical header + helper lemmas (bodies NORMALIZED to
    ``sorry`` — the sorry-trick) + the glue theorem. If this file passes, the glue relies only on
    the lemma STATEMENTS, which is exactly what makes the sketch a valid decomposition."""
    lemmas = [lemma_to_sorry(x) for x in split_lemmas(lean)]
    glue = glue_theorem(lean)
    parts = lemmas + ([glue] if glue else [])
    body = "\n\n".join(p for p in parts if p)
    # drop any preamble the model re-emitted inside the block (the header already carries it)
    body = "\n".join(ln for ln in body.splitlines()
                     if not re.match(r"\s*(import|open|set_option)\b", ln)).strip()
    return header.rstrip() + "\n\n" + body + "\n"


def raw_assemble(header: str, lean: str) -> str:
    """Assemble the sketch EXACTLY as generated (no sorry-normalization) — the WITHOUT baseline
    used to measure how much the sorry-trick helps."""
    return header.rstrip() + "\n\n" + (lean or "").strip() + "\n"


def splice_full_proof(header: str, lean: str, working_proofs: dict) -> str:
    """Assemble a candidate FULL proof of the target: header + each helper lemma with a WORKING
    proof spliced in (``lemma_statement`` + proof body) + the glue theorem. ``working_proofs``
    maps lemma index -> proof body (the tactic block the prover produced, starting after ``:= by``).
    If this file is ``complete`` (no sorry) the target is solved by decomposition.
    """
    decls = split_lemmas(lean)
    proved = []
    for k, decl in enumerate(decls):
        proof = working_proofs.get(k, "")
        proved.append(lemma_statement(decl) + proof)
    glue = glue_theorem(lean)
    parts = proved + ([glue] if glue else [])
    body = "\n\n".join(p for p in parts if p)
    body = "\n".join(ln for ln in body.splitlines()
                     if not re.match(r"\s*(import|open|set_option)\b", ln)).strip()
    return header.rstrip() + "\n\n" + body + "\n"


def glue_proof_body(lean: str):
    """The glue's PROOF as a tactic block to append after a canonical ``... := by``. Tactic-mode
    glue (``... := by <tacs>``) -> ``<tacs>``; term-mode (``... := <term>``) -> ``exact (<term>)``.
    Splitting at ``:= by`` (not the first ``:=``) keeps a goal's ``let x := v`` intact.
    """
    glue = glue_theorem(lean)
    if not glue:
        return None
    parts = re.split(r":=\s*by\b", glue, maxsplit=1)
    if len(parts) == 2:
        return parts[1]
    idx = glue.rfind(":=")
    if idx == -1:
        return None
    return "\n  exact (\n" + glue[idx + 2:].strip() + "\n  )"


def splice_full_proof_pinned(header: str, target_theorem: str, lean: str,
                             working_proofs: dict) -> str:
    """Like ``splice_full_proof`` but PINS the goal to the canonical ``target_theorem`` (which ends
    in ``:= by``) instead of the model's glue restatement, keeping only the glue's proof body. A
    ``complete`` verdict then proves the REAL target end-to-end (helper lemmas + glue), so a drifted
    or weakened glue statement can never be counted as a solve.
    """
    decls = split_lemmas(lean)
    proved = [lemma_statement(decls[k]) + working_proofs.get(k, "") for k in range(len(decls))]
    gbody = glue_proof_body(lean)
    tail = ((target_theorem or "").rstrip() + gbody) if gbody is not None else (glue_theorem(lean) or "")
    parts = proved + ([tail] if tail else [])
    body = "\n\n".join(p for p in parts if p)
    body = "\n".join(ln for ln in body.splitlines()
                     if not re.match(r"\s*(import|open|set_option)\b", ln)).strip()
    return header.rstrip() + "\n\n" + body + "\n"


def pinned_assemble(header: str, target_theorem: str, lean: str) -> str:
    """Validity file WITH the drift guard: canonical header + helper lemmas (bodies normalized to
    ``sorry`` — the sorry-trick) + the CANONICAL ``target_theorem`` (ends ``:= by``) closed by the
    glue's OWN proof body, NOT the model's glue restatement. It ``pass`` es iff the glue actually
    proves the REAL target given the lemma statements, so a drifted / weakened / re-stated glue is
    rejected at validity time. This is ``splice_full_proof_pinned`` with the lemmas left as ``sorry``
    instead of spliced proofs, so any sketch valid here is guaranteed to become a ``complete`` solve
    once every lemma is proved (sorry -> proof only turns ``pass`` into ``complete``).
    """
    lemmas = [lemma_to_sorry(x) for x in split_lemmas(lean)]
    gbody = glue_proof_body(lean)
    tail = ((target_theorem or "").rstrip() + gbody) if gbody is not None else (glue_theorem(lean) or "")
    parts = lemmas + ([tail] if tail else [])
    body = "\n\n".join(p for p in parts if p)
    body = "\n".join(ln for ln in body.splitlines()
                     if not re.match(r"\s*(import|open|set_option)\b", ln)).strip()
    return header.rstrip() + "\n\n" + body + "\n"
