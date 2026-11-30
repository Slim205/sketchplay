#!/usr/bin/env bash
# =============================================================================
# backup_iteration.sh — copy ONE finished SGS iteration checkpoint to backup storage.
#
# Usage: backup_iteration.sh <src_iteration_dir> <backup_dst_root> [keep]
#   e.g. backup_iteration.sh \
#          /scratch/.../checkpoints/test_no_guide/iteration_42 \
#          /path/to/backups/my_run 3
#
# It is launched DETACHED and non-blocking by sgs/pipeline/full_pipeline.py
# after each iteration (see _fire_backup), so the run never waits for the
# ~26 GB transfer. It is fully self-contained and never touches the running job.
#
# Safety: copies straight into the final dir with rsync (ALL metadata updates
# disabled -- see below) and writes a .DONE marker LAST, so a partial or
# interrupted copy is never mistaken for a complete checkpoint (it is simply
# re-done on the next attempt). rsync runs at idle I/O priority so it does not
# slow the next training iteration. Optionally prunes the backup to the newest
# <keep> .DONE iterations (keep=0 => keep everything).
# =============================================================================
set -uo pipefail

SRC="${1:?usage: backup_iteration.sh <src_iteration_dir> <backup_dst_root> [keep] [prover_only]}"
DST_ROOT="${2:?usage: backup_iteration.sh <src_iteration_dir> <backup_dst_root> [keep] [prover_only]}"
KEEP="${3:-0}"
# prover_only=1 => frozen-conjecturer / expert-iteration run that never writes a
# model_conjecturer_iteration_N; require ONLY the prover model to be complete
# (rsync still copies whatever else the dir holds: prover model + the pkls).
PROVER_ONLY="${4:-0}"

ts()  { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(ts)] [backup_iteration] $*"; }

name="$(basename "$SRC")"                       # iteration_<N>
case "$name" in
  iteration_[0-9]*) : ;;
  *) log "refusing: '$name' is not an iteration_<N> dir"; exit 2 ;;
esac
n="${name#iteration_}"

[ -d "$SRC" ] || { log "src '$SRC' missing"; exit 2; }

# Only back up a COMPLETE iteration (all expected models fully written). A
# frozen-conjecturer / expert-iteration run (prover_only=1) never writes a
# model_conjecturer_iteration_N, so require only the prover model there.
models="model_prover_iteration_$n"
if [ "$PROVER_ONLY" != "1" ]; then
  models="$models model_conjecturer_iteration_$n"
fi
for m in $models; do
  for f in model.safetensors.index.json \
           model-00001-of-00003.safetensors \
           model-00002-of-00003.safetensors \
           model-00003-of-00003.safetensors; do
    if [ ! -f "$SRC/$m/$f" ]; then
      log "src '$SRC' incomplete (missing $m/$f) -> skip"; exit 3
    fi
  done
done

DST="$DST_ROOT/$name"

if [ -f "$DST/.DONE" ]; then
  log "$DST already backed up (.DONE) -> skip copy"
else
  log "START copy $SRC ($(du -sh "$SRC" 2>/dev/null | cut -f1)) -> $DST"
  ION=""
  command -v ionice >/dev/null 2>&1 && ION="ionice -c3"
  if ! command -v rsync >/dev/null 2>&1; then
    log "rsync not found -> cannot copy to the backup mount safely (cp's chmod can fail there); install rsync"
    exit 1
  fi
  # Copy straight into the FINAL dir and write the .DONE marker LAST: resume and
  # local-prune only ever trust a dir that already has .DONE, so a partial or
  # interrupted copy is ignored and simply re-done next time (we wipe $DST first).
  #
  # Use rsync with EVERY metadata update disabled (--no-perms/--no-owner/
  # --no-group/--no-times/--omit-dir-times, --inplace). The destination is an
  # network/FUSE mount that may reject chmod/chown/utimes with "Operation not
  # permitted". Even `cp --no-preserve=mode` still issues a final chmod per file
  # and ABORTS non-zero on such a mount, so the good bytes are discarded and
  # NOTHING is backed up. rsync --no-perms never calls chmod/chown/utimes at all,
  # so it copies exactly the bytes resume needs.
  # --inplace avoids per-file temp+rename (renames on such mounts can be unreliable).
  rm -rf "$DST"
  mkdir -p "$DST"
  if $ION nice -n 19 rsync -rl --no-perms --no-owner --no-group --no-times \
        --omit-dir-times --inplace --whole-file "$SRC/" "$DST/"; then
    touch "$DST/.DONE"
    log "DONE $DST ($(du -sh "$DST" 2>/dev/null | cut -f1))"
  else
    log "FAILED rsync for $name -> no .DONE written; cleaning"
    rm -rf "$DST"
    exit 1
  fi
fi

# Prune to the newest KEEP .DONE iterations (KEEP=0 keeps everything).
if [ "$KEEP" -gt 0 ] 2>/dev/null; then
  mapfile -t done_iters < <(
    for d in "$DST_ROOT"/iteration_*; do
      [ -d "$d" ] || continue
      b="${d##*/iteration_}"
      case "$b" in ''|*[!0-9]*) continue ;; esac
      [ -f "$d/.DONE" ] && echo "$b"
    done | sort -n
  )
  remove=$(( ${#done_iters[@]} - KEEP ))
  if [ "$remove" -gt 0 ]; then
    for (( idx=0; idx<remove; idx++ )); do
      old="$DST_ROOT/iteration_${done_iters[$idx]}"
      log "prune old backup $old (keeping newest $KEEP)"
      rm -rf "$old"
    done
  fi
fi

exit 0
