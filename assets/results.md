# Results on D_3k

![Targets solved vs generations used](targets_solved_vs_generations.png)

All runs start from DeepSeek-Prover-V2-7B, train on the same 3,323 Lean 4 targets, and are cut at
2M generations.

| Method | Targets solved at 2M generations |
|---|---:|
| SketchPlay | 1,971 |
| SGS | 1,956 |
| RLVR | 1,929 |

After 0.1M generations, SketchPlay is ahead of both baselines. Its lead over SGS peaks at about
+50 targets (0.25M generations) and is +15 at 2M.

## How it's measured

- **Targets solved:** targets with at least one Lean-verified proof so far
  (`data_gen/cumulative_num_target_problems_solved_d_3k`).
- **Generations:** the cumulative `num_generations` counter, which counts every sampled sketch,
  conjecture and proof attempt. RLVR has no conjectures, so 2M generations is iteration 77 for RLVR
  and iteration 50 for the other two.

## Without the 48 broken statements

SGS later fixed 48 D_3k statements whose `:= by` sat inside a comment; these runs used the original
file. Without those 48, at 2M generations: SketchPlay 1,936, SGS 1,919, RLVR 1,897. SketchPlay is
ahead of SGS throughout, and ahead of RLVR after 0.35M generations. SGS and RLVR are counted from
their training data, which is accurate to about one target.

![Targets solved vs generations, 48 broken statements excluded](targets_solved_vs_generations_excl48.png)
