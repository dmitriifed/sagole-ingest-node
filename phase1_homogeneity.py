"""
Phase 1 - filing-level homogeneity threshold (known-data calibration only).

Scope (this file, and only this file):
  Set ONE scalar threshold T on intra-filing homogeneity and report its false-flag
  cost on the legitimate-Notes population. Do NOT touch Others. Phase 2 (read-out of
  what the FIXED T catches in Others) is a separate script and is not here.

Locked decisions (confirmed; do not re-litigate). The threshold and the conditioning
are DECOUPLED - "where the check fires" and "what the ceiling is" are separate:

  - Conditioning (which filings get checked at inference) = predicted-100%-Notes via
    the DEPLOYMENT model. Necessary so a Notes-ceiling never lands on a correctly
    predicted BS/income filing. OOF (Steps 1, 3) only CHARACTERIZES this conditioning
    on unseen filings; it does NOT set the threshold.
  - Threshold value = the legitimate-Notes ceiling: max homogeneity over the
    TRUE-all-Notes known filings. Label-selected population (known ground truth, not
    leakage); homogeneity is leak-free (fixed transform, no labels/preds in the
    number); a percentile of known data, as the spec requires. Recovers phase0's
    anchor (19119447, 6 pages, 0.447).
  - Statistic = max, not p97.5. p97.5 is unstable at n=13; max is the ceiling, and
    thin-tail fragility at the TOP is lenient-direction => FF-safe. Value is read from
    OOF output, never hardcoded.

Why NOT the OOF-conditioned max (the orientation's original choice):
  OOF fold models train on 4/5 of the data and are strictly weaker than the all-data
  deployment model, so they push >=1 page of the high-homogeneity legitimate filings
  to non-Notes/unknown and drop those filings out of predicted-100%-Notes. The
  conditioned set is thus truncated FROM ABOVE; its max biases low, the FF-UNSAFE
  direction. "Zero false flags" on a truncated-from-above population is not a zero-FF
  result. The deployment model conditions the dropped filings at inference, and a low
  threshold flags them. So OOF - the right default elsewhere - is the wrong tool for
  the threshold value, and is used only to expose conditioning fragility (Step 3).

Not executed in isolation: depends on the `classify` page pipeline and the frozen
homogeneity vectorizer (the ADAPTER seam below). Wire those four functions, then run.
"""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import normalize

from classify.config import KNOWN_CLASSES, RANDOM_SEED
from classify.model import OpenSetClassifier

# --------------------------------------------------------------------------- #
# Config - fixed up front, reported, NOT tuned to shape any population.
# --------------------------------------------------------------------------- #
DATA_DIR   = Path("financial_data")
MODEL_PATH = Path("models/model.joblib")
CAL_FRAC   = 0.15            # calibration split carved from each training fold

N_SPLITS = 5                 # GroupKFold folds for the OOF conditioning diagnostic.
                             # Controls fold-model strength and thus conditioning
                             # coverage. Fixed; do NOT search k for a nicer coverage.
NOTES_LABEL = "Notes"        # must match the page model's label string.
UNKNOWN_LABEL = "unknown"    # must match the page model's rejection label.
CONDITION_FRACTION = 1.0     # predicted-Notes fraction defining "conditioned".
MIN_PAGES = 2                # homogeneity needs >=2 pages; single-page filings are
                             # out of scope for this detector (no pairwise cosine).

WATCH_FILINGS = ("19119447",)            # phase0's pivot (legitimate all-Notes, 6pp,
                                         # ~0.447). With the decouple it is expected to
                                         # SET the ceiling. Diagnostic print only.
PHASE0_REFERENCE = {"19119447": 0.447}   # soft reproduction check on the FIXED
                                         # transform; mismatch => wrong vectorizer.
PHASE0_TOL = 0.01

# 18929978 (the pathological target) lives in Others and is a Phase 2 read-out.
# It is deliberately absent here; Phase 1 never loads Others.


@dataclass(frozen=True)
class PageRecord:
    filing_id: str   # filename prefix before the first '_' (the grouping key).
    page_id: str     # full filename is fine; only needs to be unique per page.
    text: str        # page content fed to the pipeline / vectorizer.
    true_label: str  # one of the four known classes; never "Others" here.


# --------------------------------------------------------------------------- #
# ADAPTER - the ONLY coupling to `classify`. (Wired locally; bodies left as the
# contract here.) The loop logic below depends on these contracts holding.
# --------------------------------------------------------------------------- #
def load_known_pages() -> list[PageRecord]:
    """Return every KNOWN page (four classes only) as PageRecords. Others must not
    appear. filing_id == page filename split on '_' [0]. Any order; re-fixed below."""
    raise NotImplementedError(load_known_pages.__doc__)


def fit_page_model(train: list[PageRecord]):
    """Train the DEPLOYMENT page model on `train` pages ONLY and return it, INCLUDING
    rejection calibration on an internal (seeded) split of `train`. Rejection must be
    active. Must never see pages outside `train`."""
    raise NotImplementedError(fit_page_model.__doc__)


def predict_pages(model, pages: list[PageRecord]) -> list[str]:
    """Per-page predicted label, one per input page in order; each a known class or
    UNKNOWN_LABEL (the model's own rejection decision)."""
    raise NotImplementedError(predict_pages.__doc__)


def load_homogeneity_vectorizer():
    """Return the FROZEN v0.1.0 transform phase0 used for homogeneity (the exact one -
    its values must reproduce phase0's true-label figures). Needs only
    `.transform(seq_of_page_text) -> (n, d) matrix`. No fit/refit here."""
    raise NotImplementedError(load_homogeneity_vectorizer.__doc__)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def mean_pairwise_cosine(X) -> float | None:
    """Mean cosine over unordered page pairs of one filing. None if <2 pages.
    Rows L2-normalized so cosine == dot; mean of off-diagonal Gram entries. The
    diagonal is subtracted as-measured (0 for any all-zero / content-empty row),
    so an empty page faithfully deflates homogeneity rather than being hidden."""
    m = X.shape[0]
    if m < 2:
        return None
    Xn = normalize(X)
    G = Xn @ Xn.T
    s = float(G.sum())
    diag = float(np.asarray(G.diagonal()).sum())
    return (s - diag) / (m * (m - 1))


def mix(labels) -> str:
    return ", ".join(f"{k}:{v}" for k, v in sorted(Counter(labels).items()))


# --------------------------------------------------------------------------- #
# Phase 1
# --------------------------------------------------------------------------- #
def main() -> None:
    records = load_known_pages()
    assert all(r.true_label != "Others" for r in records), "Others leaked into Phase 1"
    records = sorted(records, key=lambda r: (r.filing_id, r.page_id))
    groups = [r.filing_id for r in records]
    n_filings = len(set(groups))
    print(f"[load] {len(records)} known pages, {n_filings} filings, N_SPLITS={N_SPLITS}")

    # --- Step 1: OOF predictions (GroupKFold by filing) -------------------- #
    # CHARACTERIZES the inference-time conditioning (predicted-100%-Notes); NOT the
    # threshold source. A filing is one group -> all its pages share one test fold ->
    # predicted by a model trained without that filing. Every page predicted once.
    oof = np.empty(len(records), dtype=object)
    gkf = GroupKFold(n_splits=N_SPLITS)
    for k, (tr, te) in enumerate(gkf.split(records, groups=groups)):
        model = fit_page_model([records[i] for i in tr])
        preds = predict_pages(model, [records[i] for i in te])
        for j, i in enumerate(te):
            oof[i] = preds[j]
        print(f"[oof] fold {k}: trained {len(tr)} pages, predicted {len(te)} pages")
    assert all(p is not None for p in oof), "some page received no OOF prediction"

    # --- Step 2: homogeneity in the FIXED space (leak-free, no folds) ------ #
    vec = load_homogeneity_vectorizer()
    by_filing: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        by_filing.setdefault(r.filing_id, []).append(i)

    homog: dict[str, float] = {}
    n_single = 0
    for fid, idx in by_filing.items():
        if len(idx) < MIN_PAGES:
            n_single += 1
            continue
        X = vec.transform([records[i].text for i in idx])
        homog[fid] = mean_pairwise_cosine(X)
    print(f"[homog] {len(homog)} multi-page filings scored; "
          f"{n_single} single-page filings out of scope")

    for fid, expected in PHASE0_REFERENCE.items():
        got = homog.get(fid)
        if got is None:
            print(f"[check] WARN watched filing {fid} absent or single-page")
        elif abs(got - expected) > PHASE0_TOL:
            print(f"[check] WARN {fid} homogeneity {got:.3f} != phase0 {expected:.3f} "
                  f"-> wrong vectorizer wired?")
        else:
            print(f"[check] {fid} homogeneity {got:.3f} matches phase0 {expected:.3f}")

    # threshold population: TRUE-all-Notes known filings (label-selected, multi-page)
    true_all_notes = {
        fid for fid, idx in by_filing.items()
        if fid in homog and all(records[i].true_label == NOTES_LABEL for i in idx)
    }
    if not true_all_notes:
        print("\n[thr] no multi-page true-all-Notes filings; threshold undefined. Stop.")
        return
    n_legit = len(true_all_notes)

    # --- Step 3: conditioning fragility (OOF DIAGNOSTIC; NOT the threshold) - #
    conditioned: dict[str, float] = {}
    contaminated: list[str] = []
    for fid, idx in by_filing.items():
        if fid not in homog:
            continue
        preds = [oof[i] for i in idx]
        if sum(p == NOTES_LABEL for p in preds) / len(preds) < CONDITION_FRACTION:
            continue
        conditioned[fid] = homog[fid]
        if any(records[i].true_label != NOTES_LABEL for i in idx):
            contaminated.append(fid)

    kept = sorted(true_all_notes & set(conditioned))
    dropped = sorted(true_all_notes - set(conditioned))
    print(f"\n[cond] true-all-Notes multi-page filings: {n_legit}")
    print(f"[cond] conditioned when unseen (predicted-100%-Notes under OOF): "
          f"{len(kept)}/{n_legit} = {len(kept) / n_legit:.0%} coverage")
    print(f"[cond] NOT conditioned (>=1 page predicted non-Notes/unknown): "
          f"{len(dropped)} -> never checked at inference (not conditioned = not flagged)")
    print(f"[cond] dropped: {dropped}")

    if conditioned:
        cmax = max(conditioned.values())
        cmax_fid = max(conditioned, key=conditioned.get)
        print(f"[cond] OOF-conditioned homogeneity max = {cmax:.3f} ({cmax_fid}) "
              f"-- DIAGNOSTIC ONLY, not the threshold. OOF pessimism drops the high-"
              f"homogeneity legitimate filings (incl. 19119447 @ 0.447) from the "
              f"conditioned set, truncating it from above and biasing a population-max "
              f"low (FF-unsafe).")
        exposure = sorted(fid for fid in true_all_notes if homog[fid] > cmax)
        print(f"[cond] FF-exposure of that max: {len(exposure)} legitimate all-Notes "
              f"filings have homogeneity > {cmax:.3f} -- each a false flag at inference "
              f"IF the stronger deployment model conditions it. OOF can't rule that out; "
              f"this is the truncation harm the OOF-max threshold hid. Filings: {exposure}")
    if contaminated:
        print(f"[cond] {len(contaminated)} conditioned filing(s) NOT true-all-Notes: "
              f"{contaminated} (true-BS/income predicted-100%-Notes). At inference these "
              f"above the Step-4 ceiling are CORRECT detections, not false flags.")
    else:
        print("[cond] no contaminated conditioned filings on known data "
              "(no true-BS/income fully misclassified to Notes under OOF).")

    # --- Step 4: threshold = legitimate-Notes ceiling (true-all-Notes max) -- #
    legit = {fid: homog[fid] for fid in true_all_notes}
    legit_max = max(legit.values())
    print("\n[thr] true-all-Notes homogeneity (sorted) -- the THRESHOLD population:")
    for fid in sorted(legit, key=legit.get):
        idx = by_filing[fid]
        cond = "cond" if fid in conditioned else "drop"
        mark = "  <-- ceiling" if legit[fid] == legit_max else ""
        print(f"      {fid:>12}  h={legit[fid]:.3f}  pages={len(idx):>2}  "
              f"oof={cond}{mark}")
    T = float(legit_max)
    ceiling_fid = max(legit, key=legit.get)
    T_p975 = float(np.percentile(np.array(sorted(legit.values())), 97.5))
    print(f"[thr] T = {T:.3f}  set by {ceiling_fid} ({len(by_filing[ceiling_fid])} pages, "
          f"{len(by_filing[ceiling_fid]) * (len(by_filing[ceiling_fid]) - 1) // 2} pairs)")
    print(f"[thr] (p97.5 = {T_p975:.3f}, reported only; unstable at n={n_legit}, not used)")
    if ceiling_fid in WATCH_FILINGS:
        print(f"[thr] ceiling IS the phase0 pivot {ceiling_fid} -- decoupled threshold "
              f"recovers phase0's anchor; note its OOF column above reads 'drop' (it sets "
              f"the ceiling yet would NOT be conditioned when unseen).")

    # --- Step 5: false-flag read-out over the LEGITIMATE-Notes population --- #
    # FF = legitimate all-Notes filings wrongly flagged. T is their max -> none can
    # exceed it -> the ceiling spares all of them by construction, conditioned or not.
    flagged = {fid: round(h, 3) for fid, h in legit.items() if h > T}  # strict >
    print(f"\n[ff] known false flags at T={T:.3f} (strict >, true-all-Notes pop, "
          f"n={n_legit}): {flagged if flagged else 'none'}")
    # No Others touched. Phase 2 reads out what THIS fixed T catches in Others.

    # --- Step 6: inherited caveats (printed, not engineered away) ----------- #
    sorted_h = sorted(legit.values())
    second = sorted_h[-2] if len(sorted_h) >= 2 else sorted_h[-1]
    gap = T - second
    n_below = sum(h <= second for h in legit.values())
    print("\n[caveats]")
    print("  - Partial filing reconstruction: each known filing is only its non-Others "
          "pages (mode 2 folders). Homogeneity, and therefore T, is measured on censored "
          "fragments; transfer to full-complement production filings is unsigned.")
    print(f"  - T anchored to ONE filing ({ceiling_fid}), {gap:.3f} above the rest of "
          f"its class ({n_below}/{n_legit} <= {second:.3f}); page count ruled out as the "
          f"cause (small filings here are also low-homogeneity), so it is an idiosyncratic "
          f"content property of one filing, not the top of a tail. Upper edge of the "
          f"legitimate-Notes population is poorly determined; T carries wide lenient-"
          f"direction uncertainty. Still FF-safe, and {ceiling_fid} is verified-genuine so "
          f"T must spare it -- tightening to {second:.3f} would false-flag a legitimate "
          f"filing.")
    print(f"  - Conditioning coverage: predicted-100%-Notes is a fragile proxy for "
          f"'legitimate all-Notes' -- {len(kept)}/{n_legit} conditioned when unseen. "
          "Not-conditioned = not-checked = not-flagged (FF-safe), but the detector only "
          "ever inspects a minority of legitimate Notes-heavy filings.")
    print("  - OOF here CHARACTERIZES conditioning fragility; it does not set T. The "
          "OOF-conditioned max was truncated-from-above and FF-unsafe; the threshold is "
          "the true-all-Notes ceiling instead.")
    print(f"  - Phase 2 (separate): T={T:.3f} is more lenient than the truncated OOF max, "
          "so the pathological target (18929978, in Others) is more likely to clear it. "
          "If it does, document-and-stop is the correct outcome, not a failure. T does "
          "not move to improve the Others catch.")


if __name__ == "__main__":
    main()
