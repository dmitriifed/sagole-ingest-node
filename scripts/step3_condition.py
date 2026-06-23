"""Step 3 — Predict + condition (all-folder, no homogeneity).

Deployment-identical predictions via the saved v0.1.0 model. Conditioning =
predicted-100%-Notes. Homogeneity deferred to step 4.

Run from repo root:
    python scripts/step3_condition.py financial_data
"""
import json
import sys
from collections import Counter
from pathlib import Path

# Ensure repo root is on sys.path when run from any directory.
sys.path.insert(0, str(Path(__file__).parent.parent))

from step2_reconstruct import reconstruct, touched

from classify.config import UNKNOWN_LABEL
from classify.model import OpenSetClassifier

# Model classes are the full folder names used in training (KNOWN_CLASSES).
NOTES = "Notes"
MODEL_PATH = "models/model.joblib"

# Module-level lazy singleton so predict_filing() needs no model argument.
_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = OpenSetClassifier.load(MODEL_PATH)
    return _MODEL


def _classify_filing(model, pages):
    """Batch-predict all pages in one filing.

    Returns list of dicts with:
      src    — source folder label (from step-2 CLASS_DIRS keys)
      idx    — page index (from filename)
      label  — post-abstention prediction ("Notes"|"Balance Sheets"|...|"unknown")
      argmax — pre-abstention argmax (always a known class, never "unknown")
    """
    paths = [p for _, _, p in pages]
    htmls = [p.read_text(encoding="utf-8", errors="ignore") for p in paths]

    pred, conf, sim = model._raw(htmls)
    reject = (conf < model.conf_threshold) | (sim < model.sim_threshold)

    results = []
    for (src, idx, p), argmax, r in zip(pages, pred, reject):
        results.append({
            "idx": idx,
            "src": src,
            "label": UNKNOWN_LABEL if r else argmax,
            "argmax": argmax,
        })
    return results


def predict_filing(pages):
    """Public entry point: classify all pages in a filing using the saved model.

    pages — list of (label, page_idx, path) tuples as returned by reconstruct().
    Returns list of per-page dicts with 'idx', 'src', 'label', 'argmax'.
    """
    return _classify_filing(_get_model(), pages)


def conditioning(rows):
    n = len(rows)
    labels = [r["label"] for r in rows]
    n_notes = sum(l == NOTES for l in labels)
    n_abst  = sum(l == UNKNOWN_LABEL for l in labels)
    n_other = n - n_notes - n_abst
    non_abst = n - n_abst
    return {
        "n": n,
        "label_dist":  dict(Counter(labels)),
        "argmax_dist": dict(Counter(r["argmax"] for r in rows)),
        "n_notes_label":    n_notes,
        "n_other_known":    n_other,
        "n_abstain":        n_abst,
        # strict: every page == Notes, no abstentions allowed
        "conditioned_strict":  n_notes == n,
        # lenient: all non-abstained pages == Notes (abstentions transparent)
        "conditioned_lenient": non_abst > 0 and n_notes == non_abst,
    }


def run(data_root, out="docs/phase2_conditioning.json"):
    filings, _ = reconstruct(data_root)           # all-folder
    others = {a: pg for a, pg in filings.items() if "others" in touched(pg)}

    print(f"others filings to predict: {len(others)}", flush=True)

    res = {}
    for i, (acc, pages) in enumerate(sorted(others.items()), 1):
        rows = predict_filing(pages)
        cond = conditioning(rows)
        res[acc] = {
            "folders": sorted(touched(pages)),
            "pages":   rows,
            **cond,
        }
        if i % 20 == 0 or i == len(others):
            print(f"  {i}/{len(others)} filed", flush=True)

    cs = sorted(a for a, r in res.items() if r["conditioned_strict"])
    cl = sorted(a for a, r in res.items() if r["conditioned_lenient"])
    print(f"\nothers filings:                  {len(others)}")
    print(f"conditioned (strict 100% notes): {len(cs)}")
    for a in cs:
        r = res[a]
        print(f"   {a}  n={r['n']}  folders={r['folders']}  "
              f"label_dist={r['label_dist']}")
    print(f"conditioned (lenient, ex-abst):  {len(cl)}")
    if set(cl) - set(cs):
        print("  lenient-only (has abstentions but rest all-Notes):")
        for a in sorted(set(cl) - set(cs)):
            r = res[a]
            print(f"   {a}  n={r['n']}  abstain={r['n_abstain']}  "
                  f"label_dist={r['label_dist']}")

    acc = "18929978"
    r = res.get(acc)
    if r:
        print(f"\n{acc}: n={r['n']} folders={r['folders']}")
        print(f"   label_dist  {r['label_dist']}")
        print(f"   argmax_dist {r['argmax_dist']}")
        print(f"   notes={r['n_notes_label']}  other_known={r['n_other_known']}  "
              f"abstain={r['n_abstain']}")
        print(f"   conditioned_strict={r['conditioned_strict']}  "
              f"conditioned_lenient={r['conditioned_lenient']}")
        src_rows = {}
        for row in r["pages"]:
            src_rows.setdefault(row["src"], []).append(row["label"])
        print(f"   per-src label breakdown:")
        for src, lbls in sorted(src_rows.items()):
            print(f"      {src:<18}  n={len(lbls):>3}  {dict(Counter(lbls))}")
    else:
        print(f"\n{acc}: ABSENT")

    g, _ = reconstruct(data_root, classes=["notes"])
    if "19119447" in g:
        gr_rows = predict_filing(g["19119447"])
        gr = conditioning(gr_rows)
        print(f"\nguard 19119447 (notes-only): n={gr['n']} "
              f"labels={gr['label_dist']} "
              f"strict={gr['conditioned_strict']}  # expect True")
    else:
        print("\nguard 19119447: ABSENT from Notes folder")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    slim = {
        a: {k: v for k, v in r.items() if k != "pages"}
        for a, r in res.items()
    }
    Path(out).write_text(json.dumps(slim, indent=2, sort_keys=True))
    print(f"\nmanifest written -> {out}")
    return res


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "financial_data")
