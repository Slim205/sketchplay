# The sketch-generator prompt

This is the prompt the decomposition self-play uses to turn a **target theorem** into a
**sketch** — a few standalone `lemma ... := by sorry` helpers plus a **glue** `theorem` that
re-proves the target by combining them by name.

- **Model:** `deepseek-ai/DeepSeek-Prover-V2-7B`
- **Prefill (required):** `` ```lean4\nlemma `` — appended to the assistant turn.
- **Sampling (base-model study):** `temperature 0.8`, `top_p 0.95`, `max_new_tokens 2048`, one generation per target.

In the training pipeline, the prompt is built by `get_deepseek_prover_v2_sketch_prompt` and the
prefill is `SKETCH_GENERATOR_PREFILL`, both in [`sgs/utils/prompts.py`](../sgs/utils/prompts.py).
That version adds one rule to the text below: reproduce the target theorem's signature exactly
(no renamed, reordered, weakened or added hypotheses).

## Prompt text

````text
You are a proof planner. Decompose the proof of the target theorem into standalone
helper LEMMAS and then GLUE them into a proof of the target.

Output rules:
- First, output 3 to 5 top-level `lemma` declarations, each ending in `:= by sorry`. Do NOT prove
  them. Each lemma is self-contained (declares its own variables and hypotheses) and states one
  step of the proof; together they should let the target be proved by simply combining them.
- Then, output the target `theorem` with a GLUE proof that combines the helper lemmas. Reference
  the helper lemmas BY NAME: `exact lemmaName ...`, `have h := lemmaName ...`, `apply lemmaName`.
  The glue is a REGROUPING of the lemmas, not a direct proof.
- The target theorem proof must contain NO `sorry`. Keep the helper lemmas unchanged (still
  `:= by sorry`) above the theorem.
- Output a single ```lean4 code block containing the `lemma ... := by sorry` declarations followed
  by the target theorem and its glue proof.

Target theorem:
```lean4
{formal}
```
````

`{formal}` is filled with `header + "\n\n" + theorem` for the target.

## Why the prefill is not optional

DeepSeek-Prover-V2 is fine-tuned to **prove**. With an empty assistant turn it ignores the
"emit standalone lemmas" instruction and just re-proves the target directly — so there is
nothing to decompose. Prefilling the assistant turn with `` ```lean4\nlemma `` forces the first
emitted token to open a lemma declaration, which is what produces a real decomposition.

Measured on 100 targets, both datasets (empty assistant turn vs. this prefill):

| dataset | mode | ≥1 lemma | valid (WITH sorry-trick) |
|---|---|---:|---:|
| D_3k_small | prefill | 79/100 | **18** |
| D_3k_small | empty turn | 1/100 | **0** |
| solved_last100 | prefill | 79/100 | **13** |
| solved_last100 | empty turn | 1/100 | **0** |

The empty turn *does* buy chain-of-thought (~27–32% of outputs reason first), but the prover
reflex collapses decomposition to essentially zero. **Prefill vs. CoT is a real tension**; for a
base (untrained) generator, prefill wins. Getting both would need generation-time forcing (stop
each lemma at `sorry`) or training the sketch generator.

See [`prompt_history.md`](prompt_history.md) for how this prompt was chosen (v0 → v6 ablations).
