"""GPU memory barrier utilities.

Wait until all visible GPUs are (nearly) empty before launching a GPU-heavy
phase (vLLM generation, torchrun finetune). Memory left behind by a previous
phase -- e.g. the vLLM engines used by the guide review or a prior sampling
round, which run in short-lived ProcessPoolExecutor subprocesses -- is reclaimed
by the driver only once those subprocesses fully exit. Allocating on the same
devices before that happens causes CUDA OOM. These helpers make the reclaim
explicit and observable.

Cross-process by design: the heavy vLLM/torchrun work happens in *subprocesses*,
so this (parent) process usually holds no CUDA context of its own. We therefore
measure real occupancy with `nvidia-smi` rather than torch, and only call
`torch.cuda.empty_cache()` when this process actually has a live CUDA context
(guarded, so we never accidentally create one right before spawning workers).
"""

from __future__ import annotations

import gc
import subprocess
import time
from typing import List, Optional, Tuple


def _gpu_used_mib() -> Optional[List[int]]:
    """Per-GPU used memory (MiB) via nvidia-smi, or None if it can't be read
    (e.g. nvidia-smi missing on a CPU node, or an unexpected output format)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except Exception:
        return None

    used: List[int] = []
    for line in out.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            used.append(int(line))
        except ValueError:
            return None
    return used or None


def free_torch_cache() -> None:
    """Best-effort release of this process' cached CUDA memory.

    Runs gc.collect() and, ONLY if this process already has an initialized CUDA
    context, torch.cuda.empty_cache(). The is_initialized() guard avoids lazily
    creating a context in a parent process that otherwise never touches CUDA
    (which would needlessly pin memory right before we spawn GPU workers)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:
        pass


def wait_for_gpus_free(
    threshold_mib: int = 1024,
    timeout_s: float = 300.0,
    poll_s: float = 5.0,
    label: str = "",
) -> bool:
    """Block until every visible GPU reports < threshold_mib used, or timeout.

    Args:
        threshold_mib: a GPU is considered "free" below this many MiB used
            (default 1 GiB tolerates a small resident CUDA context while still
            catching multi-GiB leftovers).
        timeout_s: give up after this long and return False (non-fatal: the
            caller may proceed and let its own phase surface any OOM).
        poll_s: seconds between nvidia-smi polls.
        label: short tag for log lines (e.g. "pre-finetune", "pre-sampling").

    Returns True if all GPUs came free (or nvidia-smi is unavailable -> we do not
    block the pipeline on a missing tool); False on timeout.
    """
    free_torch_cache()
    tag = f"[gpu-free{(' ' + label) if label else ''}]"
    deadline = time.time() + timeout_s

    while True:
        used = _gpu_used_mib()
        if used is None:
            print(f"{tag} nvidia-smi unavailable -> skipping GPU-free check", flush=True)
            return True

        busy: List[Tuple[int, int]] = [
            (i, m) for i, m in enumerate(used) if m >= threshold_mib
        ]
        if not busy:
            print(
                f"{tag} all {len(used)} GPU(s) free (< {threshold_mib} MiB used)",
                flush=True,
            )
            return True

        busy_str = ", ".join(f"GPU{i}={m}MiB" for i, m in busy)
        remaining = deadline - time.time()
        if remaining <= 0:
            print(
                f"{tag} TIMEOUT after {timeout_s:.0f}s; still busy: {busy_str} "
                f"-> proceeding anyway",
                flush=True,
            )
            return False

        print(
            f"{tag} waiting for {len(busy)} GPU(s) to free ({busy_str}); "
            f"{remaining:.0f}s left",
            flush=True,
        )
        free_torch_cache()
        time.sleep(poll_s)
