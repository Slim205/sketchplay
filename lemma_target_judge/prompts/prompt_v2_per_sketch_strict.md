# Prompt v2 — per-sketch, strict (binary Yes/No)

**Task.** Same as v1 (per-sketch: does any helper lemma restate the *entire* target?),
but with an explicit instruction that fixes the dominant failure of the difflib heuristic:
**a lemma that proves only PART of the target (e.g. one conjunct of `A ∧ B`) is a
legitimate sub-goal, NOT a copy.**

**Granularity.** One query per sketch.

**Rendering.** `{target}`, `{lemmas}` (numbered ```lean4``` blocks), same as v1.

**Verdict.** Ends at `Answer (Yes or No): `; `q = p(Yes)/(p(Yes)+p(No))`, predict has-copy
when `q > 0.5`.

**Design note.** Adds the conjunct/partial-goal carve-out and requires whole-statement
equivalence (same conclusion AND same hypotheses). This directly targets the false
positives where the difflib method flagged genuine conjunct decompositions as copies.

### Template

````text
You are a Lean 4 expert reviewing a proof-decomposition sketch for a degenerate pattern.

A decomposition sketch breaks a TARGET theorem into smaller helper lemmas. The sketch is
CIRCULAR (degenerate) if one helper lemma simply RESTATES the ENTIRE target theorem — the
same statement up to renamed variables/hypotheses and formatting — i.e. it "proves X by
assuming a copy of X".

IMPORTANT — do NOT confuse a real decomposition with a copy:
- A lemma that proves only PART of the target is a legitimate sub-goal, NOT a copy.
  Example: if the target is a conjunction `A ∧ B`, a lemma proving just `A` (or just `B`)
  is fine — answer No for that.
- A lemma that proves an intermediate fact, a bound, or one case is NOT a copy.
- Only count a lemma as a copy if, on its own, it is equivalent to the WHOLE target
  (same conclusion AND same hypotheses, up to renaming and formatting).

TARGET theorem:
```lean4
{target}
```

Helper lemmas of the sketch:
{lemmas}

Question: does ANY single helper lemma restate the ENTIRE target theorem (as defined above)?
Answer (Yes or No): 
````
