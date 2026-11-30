"""Evaluate LLM prompts for the 'does this sketch contain a lemma == target' judge.

Loads data/sketches_test.json (built by build_test_set.py; each record has gold
has-copy + the difflib baseline prediction), renders one or more prompt variants,
runs a vLLM model, reads the Yes/No verdict from first-token logprobs
(q = p(Yes)/(p(Yes)+p(No))), and reports accuracy / precision / recall / F1 / AUC
per prompt vs the GOLD label, broken down by iteration, alongside the difflib
baseline. Writes results.json + summary.txt to --out.

Prompt modes (by filename):
  per_sketch (v1, v2): one query per sketch, all lemmas shown; predict has-copy.
  per_lemma  (v3):     one query per (target, lemma) pair; sketch has-copy = any lemma Yes.
"""
import argparse
import json
import math
import os
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_DIR = os.path.join(HERE, "prompts")

PROMPTS = {
    "v1": ("prompt_v1_per_sketch_simple.md", "per_sketch"),
    "v2": ("prompt_v2_per_sketch_strict.md", "per_sketch"),
    "v3": ("prompt_v3_per_lemma.md", "per_lemma"),
    "v4": ("prompt_v4_per_lemma_goal.md", "per_lemma"),
}

_FENCE_OPEN = re.compile(r"^`{4,}text\s*$")
_FENCE_ANY = re.compile(r"^`{4,}\s*$")


def load_template(md_name):
    with open(os.path.join(PROMPT_DIR, md_name), encoding="utf-8") as f:
        lines = f.read().split("\n")
    i = 0
    while i < len(lines):
        if _FENCE_OPEN.match(lines[i]):
            j = i + 1
            while j < len(lines) and not _FENCE_ANY.match(lines[j]):
                j += 1
            return "\n".join(lines[i + 1:j])
        i += 1
    raise SystemExit(f"no ````text fence in {md_name}")


def lemmas_block(lemmas):
    return "\n".join(f"Lemma {i}:\n```lean4\n{lm}\n```" for i, lm in enumerate(lemmas))


def render_sketch(tmpl, rec):
    return tmpl.replace("{target}", rec["target"]).replace("{lemmas}", lemmas_block(rec["lemmas"]))


def render_pair(tmpl, target, lemma):
    return tmpl.replace("{target}", target).replace("{lemma}", lemma)


def build_yes_no_ids(tok):
    def first_ids(forms):
        ids = set()
        for s in forms:
            try:
                t = tok.encode(s, add_special_tokens=False)
            except TypeError:
                t = tok.encode(s)
            if t:
                ids.add(t[0])
        return ids
    return (first_ids([" Yes", "Yes", " yes", "yes", " YES", "YES"]),
            first_ids([" No", "No", " no", "no", " NO", "NO"]))


def read_q(out, yes_ids, no_ids, scan=4):
    lps = out.outputs[0].logprobs
    if not lps:
        return None
    for pos in range(min(scan, len(lps))):
        d = lps[pos]
        py = sum(math.exp(v.logprob) for tid, v in d.items() if tid in yes_ids)
        pn = sum(math.exp(v.logprob) for tid, v in d.items() if tid in no_ids)
        if py > 0 or pn > 0:
            return py / (py + pn) if (py + pn) > 0 else None
    return None


def metrics(preds, golds):
    n = len(golds)
    TP = sum(p and g for p, g in zip(preds, golds))
    FP = sum(p and not g for p, g in zip(preds, golds))
    FN = sum((not p) and g for p, g in zip(preds, golds))
    TN = sum((not p) and (not g) for p, g in zip(preds, golds))
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(n=n, acc=round((TP + TN) / n, 3), precision=round(prec, 3),
                recall=round(rec, 3), f1=round(f1, 3), TP=TP, FP=FP, FN=FN, TN=TN)


def auc(qs, golds):
    pos = [q for q, g in zip(qs, golds) if g and q is not None]
    neg = [q for q, g in zip(qs, golds) if (not g) and q is not None]
    if not pos or not neg:
        return None
    c = sum((1.0 if p > nq else 0.5 if p == nq else 0.0) for p in pos for nq in neg)
    return round(c / (len(pos) * len(neg)), 3)


def sweep_rows(qs, golds, threshs=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
    out = []
    for th in threshs:
        preds = [(q is not None and q > th) for q in qs]
        m = metrics(preds, golds)
        out.append({"t": th, "acc": m["acc"], "prec": m["precision"], "rec": m["recall"], "f1": m["f1"]})
    return out


def best_threshold(qs, golds):
    """Threshold (over observed q midpoints) that maximizes accuracy."""
    cands = sorted({round(q, 3) for q in qs if q is not None})
    best = None
    for th in [0.0] + cands:
        preds = [(q is not None and q > th) for q in qs]
        m = metrics(preds, golds)
        if best is None or m["acc"] > best["acc"]:
            best = {"t": th, "acc": m["acc"], "precision": m["precision"],
                    "recall": m["recall"], "f1": m["f1"]}
    return best


def by_iter_metrics(recs, preds):
    out = {}
    for it in sorted({r["iteration"] for r in recs}):
        idx = [i for i, r in enumerate(recs) if r["iteration"] == it]
        out[f"iter{it}"] = metrics([preds[i] for i in idx], [recs[i]["gold_has_copy"] for i in idx])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "sketches_test.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-Prover-V2-7B")
    ap.add_argument("--prompts", default="v1,v2,v3")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    recs = json.load(open(args.data, encoding="utf-8"))
    golds = [r["gold_has_copy"] for r in recs]
    want = [p.strip() for p in args.prompts.split(",")]
    print(f"[judge] {len(recs)} sketches, gold-pos={sum(golds)}, prompts={want}, model={args.model}", flush=True)

    # difflib baseline (already stored)
    dl_pred = [r["difflib_pred"] for r in recs]
    baseline = {"overall": metrics(dl_pred, golds), "by_iter": by_iter_metrics(recs, dl_pred)}

    if args.dry_run:
        r0 = recs[0]
        for name in want:
            tmpl = load_template(PROMPTS[name][0])
            print(f"\n===== {name} ({PROMPTS[name][1]}) FIRST PROMPT =====")
            if PROMPTS[name][1] == "per_sketch":
                print(render_sketch(tmpl, r0)[:1600])
            else:
                print(render_pair(tmpl, r0["target"], r0["lemmas"][0])[:1600])
        print("\n[dry-run] difflib baseline:", baseline["overall"])
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype="bfloat16",
              gpu_memory_utilization=0.9, max_model_len=args.max_model_len,
              trust_remote_code=True, seed=0)
    tok = llm.get_tokenizer()
    yes_ids, no_ids = build_yes_no_ids(tok)
    sp = SamplingParams(n=1, temperature=1.0, max_tokens=8, logprobs=20)

    results = {"model": args.model, "n": len(recs), "gold_positive": sum(golds),
               "difflib_baseline": baseline, "prompts": {}}
    result_labels = []

    def store(label, mode, qs, dt):
        preds = [(q is not None and q > args.thresh) for q in qs]
        ov = metrics(preds, golds)
        results["prompts"][label] = {
            "mode": mode, "seconds": round(dt),
            "coverage": round(sum(q is not None for q in qs) / len(qs), 3),
            "overall": ov, "auc": auc(qs, golds), "by_iter": by_iter_metrics(recs, preds),
            "q_all": [round(q, 4) if q is not None else None for q in qs],
            "sweep": sweep_rows(qs, golds), "best_threshold": best_threshold(qs, golds),
            "disagreements": [
                {"id": recs[i]["id"], "iter": recs[i]["iteration"], "seed": recs[i]["seed_id"],
                 "gold": golds[i], "pred": preds[i], "q": round(qs[i], 3) if qs[i] is not None else None,
                 "difflib": dl_pred[i]}
                for i in range(len(recs)) if preds[i] != golds[i]][:40]}
        result_labels.append(label)
        print(f"[judge] {label}: acc={ov['acc']} P={ov['precision']} R={ov['recall']} "
              f"F1={ov['f1']} AUC={results['prompts'][label]['auc']} ({dt:.0f}s)", flush=True)

    for name in want:
        md, mode = PROMPTS[name]
        tmpl = load_template(md)
        t0 = time.time()
        if mode == "per_sketch":
            outs = llm.generate([render_sketch(tmpl, r) for r in recs], sp)
            qs = [read_q(o, yes_ids, no_ids) for o in outs]
            store(name, mode, qs, time.time() - t0)
        else:  # per_lemma: one query per (target, lemma) -> aggregate two ways: ANY lemma vs LAST lemma.
            flat, owner = [], []
            for si, r in enumerate(recs):
                for lm in r["lemmas"]:
                    flat.append(render_pair(tmpl, r["target"], lm))
                    owner.append(si)
            outs = llm.generate(flat, sp)
            lemma_q = [read_q(o, yes_ids, no_ids) for o in outs]
            per = [[] for _ in recs]
            for q, si in zip(lemma_q, owner):
                per[si].append(q)
            dt = time.time() - t0
            qs_any = [max([q for q in lst if q is not None], default=None) for lst in per]
            qs_last = [(lst[-1] if lst else None) for lst in per]
            store(f"{name}_any", mode, qs_any, dt)
            store(f"{name}_last", mode, qs_last, dt)

    json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=2)

    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(f"model={args.model}  n={len(recs)}  gold_positive={sum(golds)}\n\n")
        b = baseline["overall"]
        f.write(f"{'method':<10}{'acc':>6}{'prec':>7}{'rec':>7}{'F1':>7}{'AUC':>7}"
                f"{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>5}\n")
        f.write(f"{'difflib':<10}{b['acc']:>6}{b['precision']:>7}{b['recall']:>7}{b['f1']:>7}"
                f"{'-':>7}{b['TP']:>5}{b['FP']:>5}{b['FN']:>5}{b['TN']:>5}\n")
        for name in result_labels:
            r = results["prompts"][name]["overall"]
            a = results["prompts"][name]["auc"]
            f.write(f"{name:<10}{r['acc']:>6}{r['precision']:>7}{r['recall']:>7}{r['f1']:>7}"
                    f"{(a if a is not None else '-'):>7}{r['TP']:>5}{r['FP']:>5}{r['FN']:>5}{r['TN']:>5}\n")
        f.write("\nper-iteration accuracy:\n")
        for name in result_labels:
            bi = results["prompts"][name]["by_iter"]
            f.write(f"  {name}: " + "  ".join(f"{k} acc={v['acc']} (FP{v['FP']}/FN{v['FN']})"
                                              for k, v in bi.items()) + "\n")
        f.write(f"  difflib: " + "  ".join(f"{k} acc={v['acc']} (FP{v['FP']}/FN{v['FN']})"
                                           for k, v in baseline["by_iter"].items()) + "\n")
        f.write("\nthreshold sweep (accuracy at q>t) + best-accuracy threshold:\n")
        for name in result_labels:
            sw = results["prompts"][name]["sweep"]
            bt = results["prompts"][name]["best_threshold"]
            f.write(f"  {name}: " + " ".join(f"t{r['t']}={r['acc']}" for r in sw) +
                    f"  || BEST t={bt['t']} acc={bt['acc']} P={bt['precision']} R={bt['recall']} F1={bt['f1']}\n")
    print("[judge] wrote results.json + summary.txt", flush=True)


if __name__ == "__main__":
    main()
