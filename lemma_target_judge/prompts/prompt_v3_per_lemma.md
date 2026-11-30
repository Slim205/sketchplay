# Prompt v3 — per-lemma pairwise identity (binary Yes/No)

**Task.** The most granular variant: compare the target against **one** helper lemma at a
time and decide whether that lemma is the *same theorem* as the target (up to renaming and
formatting). A sketch is then labeled has-copy if **any** of its lemmas gets a Yes.

**Granularity.** One query per (target, lemma) pair. The harness aggregates per sketch
(`has_copy = OR over its lemmas`) and also yields which lemma is the copy.

**Rendering.** `{target}` = target theorem; `{lemma}` = a single helper lemma statement.

**Verdict.** Ends at `Answer (Yes or No): `; `q = p(Yes)/(p(Yes)+p(No))`, predict this
lemma is a copy when `q > 0.5`.

**Design note.** Pairwise identity is the cleanest signal (no need to scan a list) and gives
per-lemma attribution, at the cost of more queries (~1 per lemma). Framing it as
"proving B is equivalent to proving A" naturally excludes partial/conjunct lemmas.

### Template

````text
You are a Lean 4 expert. Decide whether two theorem statements are the SAME theorem, up to
renaming of variables and hypotheses and up to formatting/whitespace differences.

Statement A (the target):
```lean4
{target}
```

Statement B (a helper lemma):
```lean4
{lemma}
```

Two statements are the SAME theorem only if proving B is equivalent to proving A: they must
have the same conclusion AND the same hypotheses (up to renaming/formatting). If B proves
only a PART of A (for example one conjunct of a conjunction), a weaker fact, an intermediate
step, or a single case, then B is NOT the same theorem as A.

Is statement B the same theorem as statement A?
Answer (Yes or No): 
````

## Experimental findings (exp lemma-judge2/3, 95 hand-verified sketches, iters 0+240)

Best prompt across both judge models. Ranking: **v3 (per-lemma) > v1/v2 (per-sketch) > v4
(goal-only, which regressed — full-statement identity beats "compare goal, ignore hypotheses").**

Best-accuracy after a threshold sweep (`q = p(Yes)/(p(Yes)+p(No))`), vs the difflib baseline 0.674:
- **Qwen2.5-7B-Instruct + v3:** acc ~0.78 across a broad band `t≈0.3–0.5`, AUC 0.862 (robust).
- **DeepSeek-Prover-V2-7B + v3:** peak acc 0.737 at `t≈0.67` (narrow/sensitive), AUC 0.751.
Both beat difflib; Qwen is the more robust engine, DeepSeek-V2 the acceptable Lean-native pick.

**Only the LAST lemma needs checking.** On all 41 gold-positive sketches the target-restatement
lemma is the LAST one (100%: single-lemma copies, or the "punt" — real helpers first, then the
whole target restated as the final lemma). So run this pairwise check on `lemmas[-1]` only:
~2.3× cheaper on average (up to 10× for long sketches), same recall, and likely better precision
(one lemma → fewer spurious Yes). Re-validate the "copy-is-last" pattern if applied to a very
different run/reward-mode; keep all-lemmas as a fallback.
