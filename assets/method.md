# Method

The prompt is in [`prompt.md`](prompt.md) and the results are in [`results.md`](results.md).

## Loop

Two models start from DeepSeek-Prover-V2-7B: a sketch generator and a prover. Each iteration, on
the unsolved D_3k targets:

1. **Sketch.** The sketch generator writes helper lemmas (`:= by sorry`) and a glue proof of the
   target from them.
2. **Check.** Lemma bodies are reset to `sorry`, and Lean checks the glue.
3. **Prove.** The prover gets 8 attempts at each target and at each distinct lemma.
4. **Assemble.** If every lemma of a sketch is proved, the full file is checked again. If it
   compiles with no `sorry`, the target is solved.
5. **Train.** Both models are fine-tuned, with the rewards below.

Code: [`train_sketch_generator.py`](../scripts/train_sketch_generator.py) (entry point),
[`step1_sketch_gen.py`](../sgs/pipeline/step1_sketch_gen.py) (steps 1-4),
[`step2_train.py`](../sgs/pipeline/step2_train.py) (step 5).

## Getting the base model to decompose

- **Prefill.** With an empty answer, the model proves the target directly. Prefilling it with
  `` ```lean4\nlemma `` makes it write lemmas.
- **Sorry-trick.** The model proves its lemmas inline, often wrongly. Only the statements matter,
  so lemma bodies are reset to `sorry` before checking.

## What counts as solved

- The final file uses the original target statement, not the glue's restatement of it
  (`splice_full_proof_pinned`).
- Sketches with a lemma that restates the target are dropped (`_sketch_has_target_copy_lemma`).
- Lemma proofs and glue are checked together; any `sorry` or error means not solved.

## Rewards

**Sketch generator** (`lemma_solverate_weighted`): each distinct lemma scores `1 - sr` if
`0 < sr <= p70`, else 0, where `sr` is the prover's solve rate on it (out of 8) and `p70` the 70th
percentile of the batch's lemma solve rates (excluding 0 and 1). A sketch's reward is the mean over
its lemmas, min-max normalised across the batch, and weights its SFT loss.

**Prover:** SFT on its correct proofs of targets and lemmas solved 1 to 4 times out of 8. Proofs
using `try` are dropped, and generations longer than 80% of the 8,192-token limit get a negative
weight (DAPO length penalty).

## Reward hacking

Getting the sketch generator's reward right was the hard part. Rewards like the mean or product of
lemma solve rates were hacked quickly and gave no improvement over a frozen sketch generator:

- **Padding:** sketches full of trivial lemmas (`sr ≈ 1`). Fixed by rewarding only lemmas that are
  solved but hard.
- **Target copy:** a lemma that restates the target, so the glue is trivial. Fixed by the copy
  filter and the pinned target.

The copy filter only catches exact copies. For near-copies (renamed variables, reordered
hypotheses), [`lemma_target_judge/`](../lemma_target_judge/) evaluates an LLM judge
against a `difflib` baseline.

## Main run settings

| Setting | Value |
|---|---|
| Targets | D_3k, 3,323 Lean 4 theorems |
| Sketches per unsolved target | 1 |
| Proof attempts per target and per lemma | 8 |
| Sketch reward | `lemma_solverate_weighted`, min-max normalised |
| Learning rate (both models), batch size | 3e-6, 32 (DeepSpeed ZeRO-2) |
| Hardware | one 8×B200 node |
