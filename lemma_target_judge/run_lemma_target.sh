#!/usr/bin/env bash
# Evaluate the lemma=target LLM judge on the held-out test set with two judge models.
# Run with the `sgs` conda env active; results go to $OUT (default: sgs/lemma_judge_out).
set -euxo pipefail
cd "$(dirname "$0")/.."  # -> sgs/

OUT="${OUT:-lemma_judge_out}"
mkdir -p "$OUT"
DATA=lemma_target_judge/data/sketches_heldout_hlc.json

# 1) DeepSeek-Prover-V2-7B (Lean-native).
python lemma_target_judge/eval_lemma_target.py \
  --data "$DATA" --out "$OUT/deepseek_prover" \
  --model deepseek-ai/DeepSeek-Prover-V2-7B --prompts v3 --tp 4 --max-model-len 8192 \
  2>&1 | tee "$OUT/deepseek_prover.log"

# 2) Qwen2.5-7B-Instruct (stronger instruction-following). Best-effort: a failure here must
#    not lose the DeepSeek result above.
python lemma_target_judge/eval_lemma_target.py \
  --data "$DATA" --out "$OUT/qwen25_7b_instruct" \
  --model Qwen/Qwen2.5-7B-Instruct --prompts v3 --tp 4 --max-model-len 8192 \
  2>&1 | tee "$OUT/qwen25_7b_instruct.log" || echo "[lemma-judge] qwen run failed (non-fatal)"
