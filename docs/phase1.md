# Phase 1 — working state

Companion to `detector-spec.md` and `docs/phase0.md`. Records the locked Phase 1
decisions and the readout over known data. Phase 2 (`docs/phase2.md`) reads out
what the fixed threshold catches in Others. Do not re-litigate.

Status: COMPLETE. T = 0.447 locked. Conditioning = strict. Zero FP / zero TP on
known data.

## Locked decisions

### Threshold and conditioning decoupled

- **Conditioning** (which filings get checked at inference) = predicted-100%-Notes
  via the DEPLOYMENT model. `CONDITION_FRACTION = 1.0` — every page must predict
  Notes; a single abstention (`unknown`) or non-Notes page breaks unanimity and the
  filing is skipped.
  - OOF (GroupKFold by filing, 5 splits) only CHARACTERIZES this rule on known-data
    unseen filings; it does NOT set the threshold.
- **Threshold** T = legitimate-Notes ceiling = max homogeneity over the TRUE-all-Notes
  known filings = **0.447**, set by filing `19119447` (6 pages). Label-selected
  population; homogeneity leak-free (fixed v0.1.0 transform, no labels or predictions
  in the number); max not p97.5 (p97.5 = 0.372 lands in an empty gap; unstable at n=13).
- **Rejected: OOF-conditioned max (0.176).** The OOF-conditioned set is truncated FROM
  ABOVE — weaker fold models drop the high-homogeneity legitimate filings out of
  predicted-100%-Notes. Its max biases low: FF-unsafe. The deployment model conditions
  those dropped filings at inference; a threshold set from the truncated OOF population
  would flag them. Used only to expose conditioning fragility (Step 3 diagnostic), never
  as the threshold source.

### Threshold value

T = 0.447, set by filing `19119447` (6 pages, genuine). Guard: `phase1_homogeneity.py`
reproduces `h = 0.447 ± 0.001` on the fixed v0.1.0 transform. Any mismatch => wrong
vectorizer wired.

Phase 0 structural break (unchanged):
- Ceiling is ONE filing. 19119447 at 0.447; cliff of 0.249 to the rest.
- 12/13 true-all-Notes filings <= 0.198.
- p97.5 = 0.372 lands in the cliff. Max is the only stable statistic for this tail.
- T is outlier-determined AND non-negotiable: tightening to 0.198 false-flags a
  legitimate verified filing. Resolved lenient.

### Conditioning rule (locked = strict)

Phase 2 guard (b) confirms: `19119447` (6 pages, notes-only reconstruction) passes
strict under the DEPLOYMENT model. The strict rule is unambiguous for deployment:
a filing reaches geometry iff every one of its pages predicts Notes.

## Known-data readout at T = 0.447

- **Zero false flags** over 13 true-all-Notes filings. The ceiling spares all by
  construction — max over a set cannot exceed the max of that set.
- **Detector fired zero times on all known data** — zero FP and zero TP — because
  every OOF-conditioned filing caps at h = 0.176. The non-trivial content is the
  margin (0.447 spares the full observed legitimate ceiling incl. the most homogeneous
  filing) plus the structural point that a max over a from-above-truncated population
  is mismeasured.
- **OOF conditioning coverage: 5/13** legitimate all-Notes filings conditioned when
  unseen. Not-conditioned = not-checked = not-flagged (FF-safe), but the detector
  only ever inspects a minority of legitimate Notes-heavy filings. Fragility is
  documented, not solved.

## Caveats carried to Phase 2 (unchanged, quantified in Phase 2)

- **Partial filing reconstruction.** Known corpus incidence: known-4 {1:53, 2:173,
  3:2}, mode 2 folders, none reaching all 4. T is measured over censored fragments
  (Notes-folder pages only for the threshold population). Transfer to full-complement
  production filings is unverified.
- **Ceiling fragility.** T anchored to one filing, 0.249 above the rest. Idiosyncratic
  content property (likely a repeated schedule across 6 pages), not the top of a tail.
  Upper edge of the legitimate-Notes population is poorly determined; T carries wide
  lenient-direction uncertainty. Still FF-safe.
- **Scope asymmetry.** Phase 2 computes conditioned-Others homogeneities over all-folder
  complements; T was set on censored Notes-only fragments. A miss is not evidence the
  detector fails; a catch clears the censored ceiling despite dilution.

## Standing constraint (unchanged)

Others is NEVER used for training, feature fitting, or threshold selection. T fixed at
0.447 by KNOWN data. Phase 2 is read-out only. T does not move to improve the
Others catch.
