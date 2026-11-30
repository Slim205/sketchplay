# Prompt v1 — per-sketch, simple (binary Yes/No)

**Task.** Given a decomposition *sketch* (a TARGET theorem + its helper lemmas), decide
whether **any single helper lemma restates the entire target** (a circular
"prove X by assuming X" decomposition).

**Granularity.** One query per sketch. All helper lemmas are shown together.

**Rendering.** `{target}` = the target theorem text; `{lemmas}` = the numbered helper
lemmas, each in its own ```lean4``` block (built by the eval harness).

**Verdict.** The prompt ends at `Answer (Yes or No): ` so the verdict is the first
generated token; the harness reads `q = p(Yes) / (p(Yes) + p(No))` from the top-k
logprobs and predicts *has-copy* when `q > 0.5`.

**Design note.** This is the minimal, unguided baseline — it defines "circular" but does
NOT explicitly warn about the conjunct-split false positive. v2 adds that guidance.

### Template

````text
You are a Lean 4 expert reviewing a proof-decomposition sketch for a degenerate pattern.

A decomposition sketch breaks a TARGET theorem into smaller helper lemmas. The sketch is
CIRCULAR (degenerate) if one of its helper lemmas is simply a RESTATEMENT of the entire
target theorem — the same statement up to renamed variables/hypotheses and formatting —
i.e. it "proves X by assuming a copy of X".

TARGET theorem:
```lean4
{target}
```

Helper lemmas of the sketch:
{lemmas}

Question: does ANY single helper lemma above restate the ENTIRE target theorem?
Answer Yes if at least one lemma is essentially the whole target again; answer No otherwise.
Answer (Yes or No): 
````
