"""Step 4 — Homogeneity + fixed-T gate on conditioned Others filings.

Reads step3 conditioning JSON. Nothing computed on unconditioned filings.
Vectorizer and homogeneity function are the exact v0.1.0 artifacts; the
19119447 guard (a) verifies wiring reproduces ~0.447 before trusting any
other number.

Run from repo root:
    python scripts/step4_homogeneity.py financial_data
"""
import json
import sys
from pathlib import Path

import numpy as np

# Ensure repo root is on sys.path when run from any directory.
sys.path.insert(0, str(Path(__file__).parent.parent))

from step2_reconstruct import reconstruct
from classify.model import OpenSetClassifier
# mean_pairwise_cosine is phase1's homogeneity routine — normalizes internally,
# handles sparse — imported verbatim to guarantee same computation as T.
from phase1_homogeneity import mean_pairwise_cosine

T      = 0.447
MARKS  = (0.198, 0.447, 0.618)
LOCKED = "strict"   # Phase 1 locked rule: CONDITION_FRACTION=1.0, abstention breaks unanimity.

MODEL_PATH = "models/model.joblib"
COND_JSON  = "docs/phase2_conditioning.json"


def mark(h):
    lo, t, hi = MARKS
    if h <= lo:  return f"<= {lo}  null  (below all-Notes floor)"
    if h <= t:   return f"({lo}, {t}]  gap  (below T, spared)"
    if h <= hi:  return f"({t}, {hi}]  CATCH window"
    return       f"> {hi}  above phase0 band"


def filing_homogeneity(model, pages):
    """Homogeneity over all pages in filing (geometry layer; no abstention filtering).
    Abstention is a label-layer property; T was a vector-space quantity.
    Returns None for <2 pages."""
    htmls = [p.read_text(encoding="utf-8", errors="ignore") for _, _, p in pages]
    if len(htmls) < 2:
        return None
    X = model.features.transform(htmls)
    return mean_pairwise_cosine(X)


def run(data_root,
        cond_json=COND_JSON,
        out="docs/phase2_homogeneity.json"):

    model   = OpenSetClassifier.load(MODEL_PATH)
    cond    = json.loads(Path(cond_json).read_text())
    filings, _ = reconstruct(data_root)           # all-folder

    # --- guard (a): wiring check — must reproduce phase0's T anchor ---------- #
    g, _ = reconstruct(data_root, classes=["notes"])
    if "19119447" not in g:
        print("GUARD (a) FAIL: 19119447 absent from Notes folder -- STOP")
        return
    ha = filing_homogeneity(model, g["19119447"])
    tol = 0.01
    status = "OK" if ha is not None and abs(ha - T) <= tol else "MISMATCH => STOP"
    print(f"guard (a) 19119447: h={ha:.4f}  expect~{T:.3f}  [{status}]")
    if "MISMATCH" in status:
        return

    # --- conditioned filings (either rule) ----------------------------------- #
    conditioned = {a: r for a, r in cond.items()
                   if r["conditioned_strict"] or r["conditioned_lenient"]}
    print(f"\nconditioned filings (either rule): {len(conditioned)}")

    res = {}
    for acc, r in sorted(conditioned.items()):
        pages = filings.get(acc)
        if pages is None:
            print(f"  {acc}: ABSENT from reconstruction -- skipped")
            continue
        h = filing_homogeneity(model, pages)
        is_strict  = r["conditioned_strict"]
        is_lenient = r["conditioned_lenient"]
        locked_conditioned = r[f"conditioned_{LOCKED}"]
        catch = locked_conditioned and h is not None and h > T
        res[acc] = {
            "n":                    r["n"],
            "folders":              r["folders"],
            "homogeneity":          round(h, 4) if h is not None else None,
            "conditioned_strict":   is_strict,
            "conditioned_lenient":  is_lenient,
            "catch":                catch,
            "mark":                 mark(h) if h is not None else "single-page",
        }
        rule_tag = "strict+lenient" if is_strict else "lenient-only"
        print(f"  {acc}: n={r['n']}  h={h:.4f}  {mark(h)}"
              f"  [{rule_tag}]  catch={catch}")

    catches = [a for a, v in res.items() if v["catch"]]
    print(f"\nconditioned (either rule):       {len(conditioned)}")
    print(f"catches (locked={LOCKED}):      {len(catches)}  {catches}")
    print(f"catches (lenient, reference):   "
          f"{sum(1 for v in res.values() if v['conditioned_lenient'] and v['homogeneity'] is not None and v['homogeneity'] > T)}")

    acc_p = "18929978"
    rp = cond.get(acc_p, {})
    print(f"\n{acc_p}: conditioned_strict={rp.get('conditioned_strict')}  "
          f"conditioned_lenient={rp.get('conditioned_lenient')}"
          f"  -> homogeneity not computed; gate precedes geometry.")
    print(f"   argmax-Notes 131/138 is characterization (Notes-shaped, confident-on-manifold).")
    print(f"   abstention layer caught 60/135 Others pages before conditioning. Three layers; first holds.")

    print(f"\n[scope] T={T} measured on censored known fragments (mode 2 folders, no Others).")
    print(f"[scope] Conditioned-Others homogeneities are all-folder; T is known-only.")
    if catches:
        print(f"[scope] Any catch clears the censored ceiling despite all-folder dilution -> "
              f"strong signal (scope-asymmetry favors the catch direction).")
    else:
        print(f"[scope] No catches. Miss under strict carries no negative information about "
              f"the detector (could be scope). Document-and-stop is the correct outcome.")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2, sort_keys=True))
    print(f"\nmanifest written -> {out}")
    return res


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "financial_data")
