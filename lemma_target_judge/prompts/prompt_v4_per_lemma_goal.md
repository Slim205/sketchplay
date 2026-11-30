# Prompt v4 — per-lemma, GOAL-focused (binary Yes/No)

**Task.** Like v3 (per-lemma), but aligned with the gold definition of a circular
restatement: compare **only the goal/conclusion** (the part to be proved), **ignoring the
hypotheses**. v3 required identical hypotheses too, which caused false negatives (it missed
`f93d8c8c`'s `‖A-F‖/‖B-F‖ = 2/3` lemma, q=0.018, because the hypothesis block differed).

**Granularity.** One query per (target, lemma) pair; sketch has-copy = any lemma Yes.

**Rendering.** `{target}`, `{lemma}`.

**Verdict.** Ends at `Answer (Yes or No): `; `q = p(Yes)/(p(Yes)+p(No))`.

**Design note.** Focusing on the conclusion (and treating every conjunct of an `A ∧ B` goal
as part of the whole) should raise recall while still rejecting partial/conjunct lemmas.

### Template

````text
You are a Lean 4 expert checking a proof-decomposition sketch for a circular helper lemma.

A helper lemma is CIRCULAR if its GOAL (the statement to be proved, i.e. the conclusion after
the hypotheses) is the SAME as the target theorem's GOAL — so the "lemma" just asks to prove
the whole target again instead of a simpler sub-goal.

Target theorem:
```lean4
{target}
```

Helper lemma:
```lean4
{lemma}
```

Compare ONLY the goals (the conclusions to be proved), up to renaming of variables and
formatting. IGNORE any differences in the hypotheses/assumptions. Answer Yes if the lemma's
goal is the SAME as the target's WHOLE goal (including every conjunct if the goal is a
conjunction `A ∧ B`). Answer No if the lemma's goal is different, or is only a PART of the
target's goal (for example just `A`, a bound, or an intermediate step).
Answer (Yes or No): 
````
