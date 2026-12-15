# SketchPlay: self-play theorem proving by learning to decompose

Blog post: [slim205.github.io/sketchplay](https://slim205.github.io/sketchplay/)

Starting from DeepSeek-Prover-V2-7B, a sketch generator looks at each theorem the prover hasn't
solved yet and writes a few helper lemmas plus a short "glue" proof of the theorem from those
lemmas. The prover then tries to prove the lemmas, and Lean checks everything. Both models are
fine-tuned on whatever passes, and the loop repeats.

On D_3k (3,323 theorems), this solves more targets than SGS and RLVR for the same number of
generations:

![Targets solved vs generations used](assets/targets_solved_vs_generations.png)

| Method | Targets solved at 2M generations |
|---|---:|
| SketchPlay | 1,971 |
| SGS | 1,956 |
| RLVR | 1,929 |

After 0.1M generations, SketchPlay is ahead of both. How the numbers are measured is in
[`assets/results.md`](assets/results.md).

## How it works

In SGS, conjectures are generated one at a time, and nothing checks that they add up to a proof of
the target. Here the stepping stones come together as one plan, and Lean checks that, together,
they're enough to prove the target.

Each iteration:

1. **Sketch.** For each unsolved target, the sketch generator writes helper lemmas (statements
   only) and a short glue proof of the target from those lemmas.
2. **Check the sketch.** Lean checks that the glue proves the target from the lemma statements
   alone.
3. **Prove the lemmas.** The prover gets 8 attempts at each lemma and at each unsolved target.
4. **Train.** Both models are fine-tuned on what passed:
   - **Sketch generator:** each lemma scores `1 - sr` if `0 < sr <= p70`, else 0, where `sr` is
     the prover's solve rate on it and `p70` the 70th percentile of the batch's lemma solve rates.
     A sketch's reward is the mean over its lemmas.
   - **Prover:** its own correct proofs of the targets and lemmas it solves 1 to 4 times out of 8,
     as in SGS.

```lean4
-- helper lemmas: statements only, the prover proves them later
lemma step_one (a b : ℝ) (h : 0 ≤ a) : a * b ≤ … := by sorry
lemma step_two … := by sorry

-- glue: proves the target from the lemmas, by name
theorem target … := by
  have h1 := step_one …
  nlinarith [h1, step_two …]
```

## What mattered in practice

- **Reward hacking.** Getting the sketch generator's reward right was the hard part. Simple rewards
  like the mean or product of lemma solve rates were hacked quickly (padding sketches with trivial
  lemmas, restating the target as a lemma) and gave no improvement over a frozen sketch generator.
  See [`assets/method.md`](assets/method.md).

## Running at scale

One 8×B200 node runs the whole loop: vLLM generation, DeepSpeed ZeRO-2 training of both 7B models,
and 64 Lean verifier workers.

## Layout

```
assets/                  method, prompt and results write-ups, and the chart
sgs/pipeline/            self-play loop (decomposition: step1_sketch_gen.py, step2_train.py)
scripts/                 entry points (main method: train_sketch_generator.py)
data/                    D_3k and other datasets
lemma_target_judge/      LLM judge for lemmas that copy the target
```

## Setup

```bash
conda env create -f environment.yml && conda activate sgs
pip install -r requirements.txt && pip install -e .
./setup.sh   # Lean REPL + mathlib4 (Lean v4.15.0)
```

Then create `.env` with `SGS_REPL_PATH=./repl/.lake/build/bin/repl` and
`SGS_MATHLIB_PATH=./mathlib4`.

## Running the main experiment

```bash
export SGS_SEED_PROVER_DATASET=data/D_3k_prover_dataset.json
export SGS_SKETCHES_PER_STATEMENT=1 SGS_PROOFS_PER_SAMPLE=8
export SGS_SKETCH_REWARD_MODE=lemma_solverate_weighted SGS_SKETCH_STANDARDIZE=0
export WANDB_MODE=offline   # or run `wandb login` first
python scripts/train_sketch_generator.py
```

The other reward modes are listed in the docstring of
[`train_sketch_generator.py`](scripts/train_sketch_generator.py).
