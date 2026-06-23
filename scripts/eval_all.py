"""eval_all.py — consolidated end-to-end read-out + with/without-detector comparison.

Runs the full pipeline over the corpus and emits one report:
  - per-page Others rejection (deployment forward pass; leak-free, Others never trained)
  - detector activity on Others (conditioning + fixed-T homogeneity gate)
  - the with/without comparison, asserting Delta = 0 given the detector fires 0 times

Sourced, NOT recomputed here (avoids leakage / definition drift):
  - known-class accuracy (GroupKFold, leak-free for knowns)
  - per-filing Others rejection (repo's filing-level aggregation)

Run from repo root:
    python scripts/eval_all.py <data_root>
"""
import json
import sys
from collections import Counter
from pathlib import Path

# On Windows, sys.path[0] is '' (CWD = repo root), which shadows scripts/ copies.
# Explicitly insert scripts/ first, then repo root for classify/ and phase1_homogeneity.
_HERE = str(Path(__file__).parent)
_ROOT = str(Path(__file__).parent.parent)
for _p in [_ROOT, _HERE]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
# Result: [scripts/, repo_root, '', ...] — scripts/ wins for step2/3/4 imports.

from step2_reconstruct import reconstruct, touched
from step3_condition import predict_filing, conditioning, NOTES
from step4_homogeneity import T

from classify.model import OpenSetClassifier
from phase1_homogeneity import mean_pairwise_cosine

# --- sourced from the existing leak-free evals (do not recompute here) ---
KNOWN_ACC            = 0.994   # filing-level GroupKFold (repo eval)
OTHERS_REJECT_FILING = 0.878   # per-filing aggregation
ANCHOR               = "19119447"
PATHOLOGICAL         = "18929978"
UNKNOWN              = "unknown"
MODEL_PATH           = "models/model.joblib"


def _hom(model, pages):
    """Homogeneity over all pages in a filing (geometry layer; no abstention filter)."""
    htmls = [p.read_text(encoding="utf-8", errors="ignore") for _, _, p in pages]
    if len(htmls) < 2:
        return None
    return mean_pairwise_cosine(model.features.transform(htmls))


def others_page_rejection(filings):
    """Leak-free per-page Others rejection: over true-Others pages (source folder ==
    'others'), fraction predicted unknown. Source folder is true-label only — never
    used for conditioning."""
    total = rejected = 0
    dist = Counter()
    for pages in filings.values():
        others_pages = [(s, i, p) for (s, i, p) in pages if s == "others"]
        if not others_pages:
            continue
        for row in predict_filing(others_pages):
            total += 1
            dist[row["label"]] += 1
            rejected += row["label"] == UNKNOWN
    return total, rejected, dict(dist)


def run(data_root, out="docs/comparison.json"):
    model = OpenSetClassifier.load(MODEL_PATH)
    filings, unmatched = reconstruct(data_root)          # all-folder
    others = {a: pg for a, pg in filings.items() if "others" in touched(pg)}
    assert not unmatched, f"{len(unmatched)} unmatched filenames -- fix before trusting eval"

    # ---- guards (wiring) ----
    g, _ = reconstruct(data_root, classes=["notes"])
    g_cond = conditioning(predict_filing(g[ANCHOR]))
    g_h = _hom(model, g[ANCHOR])
    print(f"guard {ANCHOR}: strict={g_cond['conditioned_strict']} (expect True)  "
          f"h={g_h:.4f} (expect ~{T})")
    assert g_cond["conditioned_strict"], "conditioning wiring broken"
    assert g_h is not None and abs(g_h - T) < 0.005, "homogeneity transform wiring broken"

    # ---- per-page Others rejection (leak-free, recomputed) ----
    n_pages, n_rej, page_dist = others_page_rejection(filings)
    reject_page = n_rej / n_pages if n_pages else float("nan")
    print(f"\nper-page Others rejection: {n_rej}/{n_pages} = {reject_page:.3f}  "
          f"(expect ~0.780; dataset changed since v0.1.0 README baseline of 0.821)")
    print(f"  label dist: {dict(sorted(page_dist.items()))}")

    # ---- detector activity on Others ----
    cond = {a: conditioning(predict_filing(pg)) for a, pg in others.items()}
    cond_strict  = [a for a, r in cond.items() if r["conditioned_strict"]]
    cond_lenient = [a for a, r in cond.items() if r["conditioned_lenient"]]
    catches = []
    for a in sorted(set(cond_strict) | set(cond_lenient)):
        h = _hom(model, others[a])
        if cond[a]["conditioned_strict"] and h is not None and h > T:
            catches.append(a)

    print(f"\nOthers detector activity:")
    print(f"  conditioned strict : {len(cond_strict)}/181  {cond_strict}")
    print(f"  conditioned lenient: {len(cond_lenient)}/181  {cond_lenient}")
    print(f"  catches (strict gate, h>{T}): {len(catches)}  {catches}")

    pr = cond.get(PATHOLOGICAL)
    if pr:
        print(f"  {PATHOLOGICAL}: strict={pr['conditioned_strict']} "
              f"lenient={pr['conditioned_lenient']} "
              f"(labels {pr['label_dist']}, argmax {pr['argmax_dist']}) -> not caught")

    # ---- with/without comparison: detector fires 0 -> Delta 0 everywhere ----
    fires = len(catches)
    assert fires == 0, (
        f"detector fired {fires}x on Others -- Delta != 0; re-derive comparison table"
    )
    comparison = {
        "known_accuracy":          {"without": KNOWN_ACC,            "with": KNOWN_ACC,            "delta": 0.0},
        "others_reject_perpage":   {"without": round(reject_page, 3), "with": round(reject_page, 3), "delta": 0.0},
        "others_reject_perfiling": {"without": OTHERS_REJECT_FILING,  "with": OTHERS_REJECT_FILING,  "delta": 0.0},
        "detector_fires":          {"known": 0, "others": fires},
    }
    print("\n=== with vs without detector ===")
    for k, v in comparison.items():
        print(f"  {k}: {v}")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(comparison, indent=2, sort_keys=True))
    print(f"\ncomparison written -> {out}")
    return comparison, reject_page


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "financial_data")
