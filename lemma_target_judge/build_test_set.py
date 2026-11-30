"""Build the lemma=target judge test set from a local sketch_dataset pkl.

Run LOCALLY (the pkl lives in ~/decomp_audit, not in the repo). Writes a small
self-contained JSON into data/, so the GPU
job needs no pkl. Each record = one valid sketch (target + its helper lemmas)
plus the GOLD label (does any lemma restate the whole target) computed by the
whitespace-stripped goal-conclusion match I hand-verified on iters 0 + 240, and
the difflib>=0.85 whole-signature baseline prediction for comparison.
"""
import argparse
import difflib
import importlib.util
import json
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PKL = os.path.expanduser("~/decomp_audit/sketch_lsw_240.pkl")


def _stubs():
    if "dotenv" not in sys.modules:
        d = types.ModuleType("dotenv"); d.load_dotenv = lambda *a, **k: None; d.find_dotenv = lambda *a, **k: ""
        sys.modules["dotenv"] = d
    for p in ("sgs", "sgs.data"):
        if p not in sys.modules:
            m = types.ModuleType(p); m.__path__ = []; sys.modules[p] = m
    for mn, pa in (
        ("sgs.data.dataset_types", os.path.join(HERE, "..", "sgs", "data", "dataset_types.py")),
        ("sgs.data.sketch_dataset_types", os.path.join(HERE, "..", "sgs", "data", "sketch_dataset_types.py")),
    ):
        s = importlib.util.spec_from_file_location(mn, pa); mo = importlib.util.module_from_spec(s)
        sys.modules[mn] = mo; s.loader.exec_module(mo)


_stubs()
from sgs.data.sketch_dataset_types import SketchDataset  # noqa: E402


def sig(t):
    if not t:
        return ""
    t = re.sub(r"^\s*(?:theorem|lemma)\s+\S+", "", t.strip(), count=1)
    m = re.search(r":=", t)
    if m:
        t = t[: m.start()]
    return re.sub(r"\s+", " ", t).strip()


def goal_of(s):
    depth = 0; last = -1
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == ":" and depth == 0:
            last = i
    return s[last + 1:].strip() if last >= 0 else s


def sw(g):
    return re.sub(r"\s+", "", g)


def rat(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default=DEFAULT_PKL)
    ap.add_argument("--iters", default="0,240")
    ap.add_argument("--max-lemmas", type=int, default=8)
    ap.add_argument("--max-chars", type=int, default=800)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "sketches_test.json"))
    args = ap.parse_args()

    ds = SketchDataset.load(args.pkl)
    by_iter = {it.iteration: it.iter_data for it in ds.iterations}
    want = [int(x) for x in args.iters.split(",")]

    recs = []
    for it in want:
        for k, sk in enumerate(by_iter.get(it, [])):
            target = (sk.target_theorem or "").strip()
            lemmas = [(l.statement or "").strip()[: args.max_chars] for l in sk.lemmas[: args.max_lemmas]]
            tgn = sw(goal_of(sig(target)))
            lgoals = [sw(goal_of(sig(l))) for l in lemmas]
            copies = [g == tgn and tgn != "" for g in lgoals]
            gold_idx = [i for i, c in enumerate(copies) if c]
            non_copy = {g for g, c in zip(lgoals, copies) if not c}
            tsig = sig(target)
            difflib_pred = any((sig(l) == tsig) or (rat(sig(l), tsig) >= 0.85) for l in lemmas)
            recs.append({
                "id": f"it{it}_{k:03d}",
                "iteration": it,
                "seed_id": sk.seed_id,
                "target": target[: args.max_chars],
                "lemmas": lemmas,
                "gold_has_copy": bool(gold_idx),
                "gold_copy_indices": gold_idx,
                "gold_pure": bool(gold_idx) and len(non_copy) == 0,
                "difflib_pred": bool(difflib_pred),
            })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(recs, open(args.out, "w"), ensure_ascii=False, indent=1)
    npos = sum(r["gold_has_copy"] for r in recs)
    ndl = sum(r["difflib_pred"] for r in recs)
    agree = sum(r["gold_has_copy"] == r["difflib_pred"] for r in recs)
    print(f"wrote {args.out}: {len(recs)} sketches")
    print(f"  gold has-copy: {npos} ({100*npos//len(recs)}%)   difflib pred: {ndl}   "
          f"difflib-vs-gold agree: {agree}/{len(recs)} ({100*agree//len(recs)}%)")
    for it in want:
        sub = [r for r in recs if r["iteration"] == it]
        p = sum(r["gold_has_copy"] for r in sub)
        print(f"  iter {it}: {len(sub)} sketches, gold-positive {p}")


if __name__ == "__main__":
    main()
