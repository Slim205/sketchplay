"""
verify_across_node.py

GPU-side half of "across-node" verification.

The GPU job samples proofs as usual, but instead of verifying Lean locally it:
  1. writes all lean files to <dir>/verification_input.json (atomic tmp->rename),
  2. polls <dir>/verification.json every `poll_seconds` until the CPU verifier
     job writes verdicts back (also atomic),
  3. returns verdicts in the SAME order as the input lean files.

Only one bulk file is written and one bulk file is read per iteration, so the
shared-filesystem small-file/cross-node-read problem never occurs. All heavy
per-proof I/O happens on the verifier node's local disk.
"""

import json
import os
import shutil
import time
from typing import List, Tuple

from sgs.verification.types import VerificationOutput
from sgs.utils.monitor import UtilizationReport

INPUT_NAME = "verification_input.json"
RESULT_NAME = "verification_output.json"
STATUS_NAME = "status.json"


def _atomic_write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)  # atomic on same filesystem; readers never see a partial file


def verify_across_node(
    lean_code: List[str],
    iteration: int,
    across_node_dir: str,
    poll_seconds: int = 300,
) -> Tuple[List[VerificationOutput], List[UtilizationReport]]:
    """Dump lean files for an external verifier, poll for verdicts, return them in order."""
    os.makedirs(across_node_dir, exist_ok=True)
    input_path = os.path.join(across_node_dir, INPUT_NAME)
    result_path = os.path.join(across_node_dir, RESULT_NAME)
    status_path = os.path.join(across_node_dir, STATUS_NAME)

    # Clear any stale result/status before publishing the new input so the verifier
    # daemon (which only runs when input present AND status absent) picks this up.
    for p in (result_path, status_path):
        if os.path.exists(p):
            os.remove(p)

    _atomic_write_json(
        input_path,
        {
            "iteration": iteration,
            "n": len(lean_code),
            "lean_files": [{"id": i, "lean_file": code} for i, code in enumerate(lean_code)],
        },
    )
    print(
        f"[across_node] wrote {len(lean_code)} lean files to {input_path}; "
        f"polling {status_path} every {poll_seconds}s"
    )

    while not os.path.exists(status_path):
        time.sleep(poll_seconds)

    with open(result_path) as f:
        results = json.load(f)

    by_id = {r["id"]: r for r in results["results"]}
    assert len(by_id) == len(lean_code), (
        f"across_node verdict count {len(by_id)} != {len(lean_code)} inputs"
    )
    outputs: List[VerificationOutput] = [
        VerificationOutput(
            verdict=by_id[i]["verdict"],
            output=by_id[i].get("output", {}),
            system_error=by_id[i].get("system_error", False),
        )
        for i in range(len(lean_code))
    ]
    print(f"[across_node] received {len(outputs)} verdicts for iteration {iteration}")

    # Archive this iteration's input+output to results_permanent/iteration_N, then
    # clear status+input so the daemon idles until the next iteration's input.
    perm = os.path.join(os.path.dirname(across_node_dir), "results_permanent", f"iteration_{iteration}")
    os.makedirs(perm, exist_ok=True)
    for name in (INPUT_NAME, RESULT_NAME):
        try:
            shutil.copy(os.path.join(across_node_dir, name), os.path.join(perm, name))
        except OSError as e:
            print(f"[across_node] archive warn: {name}: {e}")
    for p in (status_path, input_path, result_path):
        if os.path.exists(p):
            os.remove(p)
    print(f"[across_node] archived iteration {iteration} -> {perm}")
    return outputs, []
