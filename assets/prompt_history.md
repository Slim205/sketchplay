# How the prompt was chosen (v0 → v6)

We swept prompt styles and measured **valid sketches** (after the sorry-trick) on held-out
targets. The winner is **v6** (the text in [`prompt.md`](prompt.md)): the v0
baseline with two lines removed and a lemma-count range kept.

## Styles tried

| style | idea | result |
|---|---|---|
| v0 baseline | moderate detail, one-shot | 6/40 valid |
| v1 concise | short instruction | 2/40 |
| v2 detailed | hammer "do NOT prove, leave `sorry`" | 7/40 |
| v3 example | concise + one worked example | 0/40 |
| v4 detailed + example | detailed + worked example | 1/40 |
| **v6 (final)** | **v0 − `nlinarith`-ban − numeric line, "3 to 5" lemmas** | **9/40** |

## What moved the needle

1. **Prompting cannot make this model leave `sorry` natively.** Native-valid (the model itself
   stops each lemma at `sorry`) was **0 across every style**, and native `sorry` never exceeded
   3/40. It is out-of-distribution for a proving-tuned model. → we rely on the **sorry-trick**
   (normalize lemma bodies to `sorry` before checking) instead of chasing native `sorry`.

2. **Remove the `nlinarith`/`linarith`-ban.** Biggest lever (6 → 9). Many *correct* glues
   legitimately close with `nlinarith [h1, h2, h3]` over the lemma facts; banning it made valid
   glues fail to compile.

3. **Remove the numeric-literals hygiene line.** No effect on sketch validity — that is the
   *prover's* concern, not the sketch generator's.

4. **Keep "3 to 5", not "at least 3".** A concrete range anchors the model; the open floor
   produced *fewer* lemmas (1.7 vs 2.3 avg) and fewer valid sketches.

5. **Few-shot examples hurt.** The model imitates the example's length instead of producing a
   clean glue (v3/v4 had the worst glue rates). More context ≠ better for a proving-tuned model.

## Recommendation

Use v6 (see [`prompt.md`](prompt.md)) with the prefill and the sorry-trick, and report **valid WITH the
sorry-trick**. If ≥3 lemmas is required, enforce it **structurally** (regenerate any sketch with
<3 lemmas), not through wording.
