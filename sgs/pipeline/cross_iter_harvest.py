#!/usr/bin/env python3
"""Cross-iteration proof closure for the decomposition pipeline (NEW; opt-in, flag-guarded).

The default sketch pipeline throws away every valid-but-incomplete sketch and demands that ALL of a
target's helper lemmas be proved in the SAME iteration (the "same-iteration assembly gate"). Many
targets have a valid decomposition generated early whose lemmas the prover only closes many
iterations later, so they never assemble. This module keeps two persistent structures and re-checks
incomplete sketches as the prover's reach grows:

  * PROOF BANK   ``(header, signature) -> certificate``  — every helper lemma ever closed, by the
                 prover DIRECTLY (a ``direct`` cert = a tactic body) OR by its own round-2
                 decomposition (a ``decomp`` cert = a namespace-scoped block). Depth-1 and depth-2
                 lemmas live in ONE bank (no separation).
  * PENDING      list of valid-but-incomplete sketches (round-1 target sketches AND round-2 lemma
                 sketches), each recorded with the lemma KEYS it still needs.

Each iteration the caller adds the newly-proved lemmas (atoms) and the newly-generated incomplete
sketches, then calls :func:`run_harvest`, which forward-chains to a FIXPOINT: a late round-2 proof
mints a depth-1 lemma atom that can cascade up and complete a round-1 target sketch. Every candidate
target closure is re-assembled with the CANONICAL target pinned and Lean-verified (the callback) —
composition is never trusted, so a mis-composing cert simply fails the check and stays pending.

Soundness: the ``(header, signature)`` key makes a stored proof LIKELY to compose (same binders +
goal), but the Lean gate is what makes it SAFE. The only residual hole is a vacuous depth-2 cert
(sub-lemmas proving ``False``); that is handled by the caller's optional vacuity guard, not here.

Nothing in the standard SGS pipeline imports this module.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import re
from collections import defaultdict, deque
from typing import Callable, Dict, List, Optional, Tuple

from sgs.utils.sketch_parse import (
    glue_proof_body,
    glue_theorem,
    lemma_statement,
    split_lemmas,
)

# A lemma key: (header, statement signature). A certificate: a plain dict (pickle-safe, no pydantic).
LemmaKey = Tuple[str, str]
Cert = Dict[str, object]

# preamble lines re-emitted inside a proof/glue body that the file header already carries. We strip
# `import`/`set_option` and file-level `open X Y Z`, but NOT `open _resc_k in` (depth-2 cert scoping).
_PREAMBLE_RE = re.compile(r"\s*(?:import|set_option)\b")
_OPEN_PREAMBLE_RE = re.compile(r"\s*open\b(?!.*\bin\b)")


def statement_signature(decl_text: str) -> str:
    """Binders+goal of a ``theorem/lemma <name> ... : <goal> := ...`` with keyword+name stripped and
    whitespace collapsed — the same name/keyword-agnostic signature the pipeline uses to dedup, so a
    proof found for a lemma in iteration j drops into a sketch from iteration i unchanged."""
    if not decl_text:
        return ""
    t = re.sub(r"^\s*(?:theorem|lemma)\s+\S+", "", decl_text.strip(), count=1)
    m = re.search(r":=", t)
    if m:
        t = t[: m.start()]
    return re.sub(r"\s+", " ", t).strip()


def lemma_key(header: str, statement: str) -> LemmaKey:
    return (header.strip(), statement_signature(statement))


def direct_cert(proof_body: str) -> Cert:
    """A self-contained one-lemma proof: the tactic block after ``:= by`` (as the prover produced)."""
    return {"kind": "direct", "body": proof_body}


def decomp_cert(subs: List[Tuple[str, str]], glue_body: str) -> Cert:
    """A depth-2 certificate: ``subs`` = [(sub-lemma statement ending ``:= by``, proof body), ...]
    for the round-2 helper lemmas, plus the round-2 ``glue_body`` that recombines them. Emitted as a
    ``namespace`` block so it composes as the proof of ANY parent lemma with the same signature."""
    return {"kind": "decomp", "subs": subs, "glue_body": glue_body}


def _is_direct(cert: Optional[Cert]) -> bool:
    return bool(cert) and cert.get("kind") == "direct"


def _clean_body(body_text: str) -> str:
    return "\n".join(
        ln
        for ln in body_text.splitlines()
        if not _PREAMBLE_RE.match(ln) and not _OPEN_PREAMBLE_RE.match(ln)
    ).strip()


def _emit_lemma(decl: str, cert: Cert, k: int) -> str:
    """Render one helper lemma of the parent sketch with its banked certificate spliced in.

    ``direct`` -> ``<lemma sig> := by <body>``. ``decomp`` -> the round-2 sub-lemmas under a private
    ``namespace _resc_k`` (unique per lemma index, so certs never clash) followed by the parent lemma
    proved by the round-2 glue via ``open _resc_k in`` (the glue body reuses verbatim because the
    signatures match)."""
    stmt = lemma_statement(decl)  # "<lemma sig> := by"
    if _is_direct(cert):
        return stmt + str(cert["body"])
    ns = f"_resc_{k}"
    subs = "\n\n".join(s + p for (s, p) in cert["subs"])  # type: ignore[index]
    return (
        f"namespace {ns}\n{subs}\nend {ns}\n\n"
        f"open {ns} in\n{stmt}{cert['glue_body']}"
    )


def splice_banked_pinned(
    header: str, target_theorem: str, lean: str, cert_by_index: Dict[int, Cert]
) -> str:
    """Assemble a candidate FULL proof of the target from the bank, PINNING the canonical
    ``target_theorem`` (ends ``:= by``) in place of the model's glue restatement so a ``complete``
    verdict proves the REAL target end-to-end. Mirrors ``sketch_parse.splice_full_proof_pinned`` but
    each helper lemma is filled from its ``direct``/``decomp`` certificate instead of a raw body, and
    ``open _resc_k in`` scoping is preserved (the base splicer strips all ``open`` lines)."""
    decls = split_lemmas(lean)
    parts = [_emit_lemma(decls[k], cert_by_index[k], k) for k in range(len(decls))]
    gbody = glue_proof_body(lean)
    tail = ((target_theorem or "").rstrip() + gbody) if gbody is not None else (glue_theorem(lean) or "")
    if tail:
        parts.append(tail)
    body = _clean_body("\n\n".join(p for p in parts if p))
    return header.rstrip() + "\n\n" + body + "\n"


# ---------------------------------------------------------------------------------------------------
# pending-sketch records + per-iteration input builders (operate on pydantic ``Sketch`` objects)
# ---------------------------------------------------------------------------------------------------
def _pending_id(header: str, target_theorem: str, lean: str) -> str:
    return hashlib.sha1(f"{header}\u241f{target_theorem}\u241f{lean}".encode()).hexdigest()[:16]


def make_pending_record(sk) -> Optional[dict]:
    """Turn a valid-but-incomplete ``Sketch`` into a pending rule (plain dict, pickle-safe). ``ante``
    = the lemma keys the sketch needs (split-lemma order); ``cons`` = the depth-1 lemma key a round-2
    sketch would MINT when it closes (None for a round-1 target sketch). Returns None if unparseable."""
    lean = sk.lean or ""
    decls = split_lemmas(lean)
    if not decls or glue_proof_body(lean) is None:
        return None
    header = sk.header
    is_round1 = getattr(sk, "seed_kind", "target") == "target"
    ante = [lemma_key(header, lemma_statement(d)) for d in decls]
    cons = None if is_round1 else lemma_key(header, sk.target_theorem)
    if cons is not None and cons in ante:  # circular (target-copy) -> not a real decomposition
        return None
    return {
        "id": _pending_id(header, sk.target_theorem, lean),
        "seed_id": sk.seed_id,
        "header": header,
        "target_theorem": sk.target_theorem,
        "lean": lean,
        "full_generation": sk.full_generation or "",
        "seed_prover_solve_rate": float(getattr(sk, "seed_prover_solve_rate", 0.0) or 0.0),
        "is_round1": is_round1,
        "ante": ante,
        "cons": cons,
    }


def build_iteration_inputs(sketch_objs) -> Tuple[Dict[LemmaKey, Cert], List[dict]]:
    """From this iteration's ``Sketch`` objects, build (new atoms, new pending rules).

    New atoms = every helper lemma with a working proof (``direct`` cert) + every round-2 lemma
    sketch that closed this iteration (``decomp`` cert for the depth-1 lemma it proves). New pending =
    every valid sketch NOT yet complete. Depth-1 and depth-2 atoms share one bank."""
    new_certs: Dict[LemmaKey, Cert] = {}
    new_pending: List[dict] = []
    for sk in sketch_objs:
        if not getattr(sk, "valid", False):
            continue
        header = sk.header
        for L in sk.lemmas:
            if L.working_proof and (L.solve_rate or 0.0) > 0:
                k = lemma_key(header, L.statement)
                new_certs.setdefault(k, direct_cert(L.working_proof))
        is_round1 = getattr(sk, "seed_kind", "target") == "target"
        if (not is_round1) and sk.solved_by_decomposition:
            cons = lemma_key(header, sk.target_theorem)
            if not _is_direct(new_certs.get(cons)):
                cert = _decomp_cert_from_sketch(sk)
                if cert is not None:
                    new_certs[cons] = cert
        if not sk.solved_by_decomposition:
            rec = make_pending_record(sk)
            if rec is not None:
                new_pending.append(rec)
    return new_certs, new_pending


def _decomp_cert_from_sketch(sk) -> Optional[Cert]:
    """Build a ``decomp`` cert from a round-2 lemma sketch that closed same-iteration (every helper
    lemma has a working proof)."""
    decls = split_lemmas(sk.lean or "")
    by_index = {L.lemma_index: L for L in sk.lemmas}
    subs: List[Tuple[str, str]] = []
    for i, decl in enumerate(decls):
        L = by_index.get(i)
        if L is None or not L.working_proof:
            return None
        subs.append((lemma_statement(decl), L.working_proof))
    gbody = glue_proof_body(sk.lean or "")
    if gbody is None:
        return None
    return decomp_cert(subs, gbody)


# ---------------------------------------------------------------------------------------------------
# the harvest driver
# ---------------------------------------------------------------------------------------------------
def new_state() -> dict:
    """A fresh persistent harvest state (pickle-safe plain containers)."""
    return {"bank": {}, "pending": [], "tried_failed": set(), "solved": set()}


def load_state(path: Optional[str]) -> dict:
    """Load the harvest state from the PREVIOUS iteration dir (restored from backup on resume), or a
    fresh state on a first run / corrupt file. A corrupt state must never kill the run."""
    if path and os.path.exists(path):
        try:
            with open(path, "rb") as f:
                st = pickle.load(f)
            for k in ("bank", "pending", "tried_failed", "solved"):
                st.setdefault(k, new_state()[k])
            return st
        except Exception:
            pass
    return new_state()


def save_state(state: dict, path: str) -> None:
    """Persist the harvest state INSIDE this iteration's dir so it is backed up + restored on resume."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    os.replace(tmp, path)


def _mint_decomp_cert(p: dict, bank: Dict[LemmaKey, Cert]) -> Optional[Cert]:
    """When a round-2 pending rule fires, assemble the ``decomp`` cert for the depth-1 lemma it
    proves, pulling each round-2 sub-lemma's proof from the bank. Requires every sub-lemma to have a
    DIRECT cert (true at recursion depth 2); returns None otherwise (the caller keeps it pending)."""
    decls = split_lemmas(p["lean"])
    subs: List[Tuple[str, str]] = []
    for i, decl in enumerate(decls):
        c = bank.get(p["ante"][i])
        if not _is_direct(c):
            return None
        subs.append((lemma_statement(decl), str(c["body"])))  # type: ignore[index]
    gbody = glue_proof_body(p["lean"])
    if gbody is None:
        return None
    return decomp_cert(subs, gbody)


def _closure(bank: Dict[LemmaKey, Cert], pending: List[dict]) -> Tuple[set, List[int]]:
    """Forward-chain to a FIXPOINT over the pending rules: fire a rule once all its ``ante`` keys are
    atoms. A firing round-2 rule mints its consequent atom (optimistically; validated transitively by
    the round-1 Lean gate) which can cascade. Returns (fired rule indices, fired round-1 indices)."""
    atoms = set(bank)
    need: Dict[LemmaKey, List[int]] = defaultdict(list)
    missing: Dict[int, int] = {}
    for ri, p in enumerate(pending):
        m = 0
        for k in p["ante"]:
            if k not in atoms:
                need[k].append(ri)
                m += 1
        missing[ri] = m
    fired: set = set()
    fired_round1: List[int] = []
    q: deque = deque()

    def fire(ri: int) -> None:
        if ri in fired:
            return
        fired.add(ri)
        p = pending[ri]
        if p["is_round1"]:
            fired_round1.append(ri)
            return
        cons = p["cons"]
        if not cons or cons in atoms:
            return
        cert = _mint_decomp_cert(p, bank)
        if cert is None:
            return
        bank[cons] = cert
        atoms.add(cons)
        q.append(cons)

    for ri in range(len(pending)):
        if missing[ri] == 0:
            fire(ri)
    while q:
        k = q.popleft()
        for ri in need.get(k, []):
            if ri in fired:
                continue
            missing[ri] -= 1
            if missing[ri] == 0:
                fire(ri)
    return fired, fired_round1


def run_harvest(
    state: dict,
    new_certs: Dict[LemmaKey, Cert],
    new_pending: List[dict],
    verify_fn: Callable[[List[str]], List[bool]],
    per_target_cap: int = 1,
) -> List[dict]:
    """Advance the cross-iteration closure by one iteration and return the newly-rescued targets.

    ``state`` (mutated) is the persistent {bank, pending, tried_failed, solved}. ``new_certs`` are
    this iteration's newly-proved lemma atoms; ``new_pending`` its newly-generated incomplete
    sketches. ``verify_fn`` maps a list of Lean files to their ``complete`` verdicts (the soundness
    gate). ``per_target_cap`` bounds how many rescued sketches per target are emitted for training
    (dedup guardrail); the target is still marked solved beyond the cap.

    Returns a list of rescued round-1 records (with ``full_proof`` = the verified pinned file) to mark
    solved in the prover dataset and feed to the sketch-generator training slice.
    """
    bank: Dict[LemmaKey, Cert] = state["bank"]
    pending: List[dict] = state["pending"]
    tried: set = state["tried_failed"]
    solved: set = state["solved"]

    for k, c in new_certs.items():
        if _is_direct(bank.get(k)):  # a direct cert is simpler/safer; never downgrade to decomp
            continue
        bank[k] = c

    have = {p["id"] for p in pending}
    for p in new_pending:
        if p["id"] in have:
            continue
        if p["is_round1"] and p["seed_id"] in solved:
            continue
        pending.append(p)
        have.add(p["id"])

    _fired, fired_round1 = _closure(bank, pending)

    candidates: List[Tuple[dict, str, str]] = []
    for ri in fired_round1:
        p = pending[ri]
        if p["seed_id"] in solved:
            continue
        cert_by_index = {i: bank[p["ante"][i]] for i in range(len(p["ante"]))}
        lean_file = splice_banked_pinned(p["header"], p["target_theorem"], p["lean"], cert_by_index)
        h = hashlib.sha1(lean_file.encode()).hexdigest()
        if h in tried:
            continue
        candidates.append((p, lean_file, h))

    rescued: List[dict] = []
    if candidates:
        verdicts = verify_fn([c[1] for c in candidates])
        emitted_per_target: Dict[str, int] = defaultdict(int)
        for (p, lean_file, h), ok in zip(candidates, verdicts):
            if not ok:
                tried.add(h)
                continue
            solved.add(p["seed_id"])
            if emitted_per_target[p["seed_id"]] >= per_target_cap:
                continue
            emitted_per_target[p["seed_id"]] += 1
            rescued.append(
                {
                    "seed_id": p["seed_id"],
                    "header": p["header"],
                    "target_theorem": p["target_theorem"],
                    "lean": p["lean"],
                    "full_generation": p["full_generation"],
                    "seed_prover_solve_rate": p["seed_prover_solve_rate"],
                    "full_proof": lean_file,
                }
            )

    # prune: drop round-1 rules whose target is now solved, and round-2 rules whose atom is banked.
    fired_r2_ids = {pending[ri]["id"] for ri in _fired if not pending[ri]["is_round1"]}
    pending[:] = [
        p
        for p in pending
        if not (p["is_round1"] and p["seed_id"] in solved) and p["id"] not in fired_r2_ids
    ]
    return rescued
