# Phase 1 brief — sagole-ingest-node detector

You're picking up Phase 1 of a filing-level anomaly detector layered on an open-set
financial-HTML page classifier. Read `detector-spec.md` (source of truth: what + order) and
`docs/phase0.md` (locked working state) first. This brief is the one-screen orientation.

## What the detector is

A filing-level signal on the page classifier's outputs that flags a filing whose prediction
pattern is anomalous and routes it to HUMAN REVIEW. Not an auto-relabeler. Not a geometry/table
feature (that branch was tested and removed, net-negative — do not revisit). Default action of
a flag is defer-to-review, so the detector is complete with no resolver attached.

## Why it exists

v0.1.0 rejects 82.1% of Others per-page (87.8% per-filing), short of 85%. The miss is confident
on-manifold false negatives: pages labeled Notes at conf ≥ 0.95, similarity ~0.624 (= median of
real Notes), clearing both abstention floors. Invisible per-page. One filing, 18929978, is ~38%
of the slip-through. The only thing unusual about it is visible ACROSS its pages, not in any one —
hence filing-level.

## Standing constraint (non-negotiable)

Others is NEVER used for training, feature fitting, or threshold selection. Every threshold is a
percentile of KNOWN data. Whatever it catches in Others is a read-out, never a target. Violating
this is calibration-on-the-rejected-set, the project's standing prohibition.

## Where Phase 0 landed (done, verified on known data)

- Concentration: dead as a standalone feature. 16 legitimate all-Notes filings sit at
  concentration = 1.0; pathological case also concentrates on Notes; can't separate.
- Boundary mass: context only, won't separate (pathological pages mid-manifold → near-zero
  boundary mass, same as cleanly-classified legit filings).
- Homogeneity (intra-filing mean pairwise cosine, fitted v0.1.0 vectorizer space): THE feature.
  Outcome (a) — legitimate Notes-heavy filings do NOT saturate. Leak-free (unsupervised).
- Key shape: legitimate ceiling is ONE filing (19119447, 0.447, 6 pages — genuine, page-count
  checked), then a 0.249 cliff; rest of legit Notes-heavy tops out at 0.198. Any threshold
  < 0.447 flags 19119447 (legitimate). False-flag budget is one named filing, not a rate.

## Your job — Phase 1

Define the homogeneity signal and set its threshold as a PERCENTILE OF KNOWN FILINGS (mirrors the
page-level 2.5th-pct discipline). Validate on known filings. The cost metric is the false-flag rate
— legitimate filings wrongly routed to review (filing-level analogue of the page-level false-reject
budget). Then STOP. Do not touch Others. Phase 2 (separate, later) reads out what the fixed
threshold catches in Others, 18929978 included, as a diagnostic — and never moves the threshold to
improve that catch.

## Two decisions to make first

1. Threshold population. All 195 multi-page known filings, or the n=13 all-Notes? All-195 puts
   BS/income (most homogeneous in corpus, they own the 0.447–0.618 band) in the base → an
   unconditioned upper threshold flags them before any Notes pathology. So homogeneity is only
   useful CONDITIONED on the predicted-Notes-concentrated population. But n=13 is too thin for a
   stable 97.5th percentile. Resolving this is decision one.
2. Conditioning needs per-page predictions to define "Notes-concentrated" → those predictions must
   be OUT-OF-FOLD (GroupKFold by filing, retrain per fold, each page predicted once by a fold that
   didn't train on it). Else the threshold is set on optimistic in-sample data and unseen filings
   read anomalous from leakage. Homogeneity itself stays leak-free; only the conditioning is
   prediction-derived. NOTE: train.py currently uses a page-level stratified split, not GroupKFold —
   the OOF loop is new code you'll write.

## Carry this caveat into any result

Phase 0's known corpus is PARTIAL filing reconstruction (incidence: mode 2 folders, none reaching
all 4). The legitimate envelope is measured over censored fragments. Whether its headroom transfers
to production filings (full page complement) is unverified. Any Phase 1 threshold inherits this.

## What success is

Not necessarily catching 18929978. A correctly-set, leak-free, known-only threshold with a
characterized false-flag cost is the deliverable. If the pathological case turns out to land below
the legitimate ceiling (Phase 2 question), document-and-stop is a valid, reportable result — not a
failure. Measurement before claims.
