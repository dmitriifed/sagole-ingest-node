# Phase 2 — Others read-out against the fixed detector

Phase 2 applied the FIXED filing-level homogeneity detector to the Others folder as a
pure read-out and reported what it catches. No tuning, no refit, T unchanged. Closed,
measured on the full Others set; do not re-litigate. Read with `detector-spec.md`
(source of truth) and `docs/phase1.md` (locked Phase 1). This file is the Phase 2 record
in the same locked-state format.

Detector fires on a filing iff (1) conditioned — predicted-100%-Notes by the DEPLOYMENT
model — AND (2) homogeneity > T = 0.447 in the fixed v0.1.0 space. Applied to Others
under all-folder accession reconstruction (inference-faithful: a real filing has no
folder labels; the model sees every page). All-folder is consistent with INFERENCE, not
with T's derivation — T was set on censored Notes-only fragments. That asymmetry is the
load-bearing caveat; see scope-asymmetry below.

## Reconstruction & incidence reconciliation
- 232 filings (all 5 folders), 0 unmatched — every accession parsed against v0.1.0's
  `stem.split("_")[0]`.
- incidence known-4: {1:53, 2:173, 3:2} — reproduces the carried number exactly.
- incidence all-5:  {1:25, 2:62, 3:143, 4:2}.
- Settled: {1:53,2:173,3:2} was KNOWN-4 ONLY; Others was never counted. The 51 non-Others
  filings (232−181) back out cleanly: known-folder counts {1:21, 2:30, 3:0}
  (= 53−32, 173−143, 2−2), sum 51, and feed all-5 exactly (4+21=25, 32+30=62, 143+0=143, 2).
- Others: 181 of 232. Others-only 4; spanning (≥1 known page) 177. Folder-count dist
  {1:4, 2:32, 3:143, 4:2}. All-folder reconstruction almost always pulls known + Others
  pages into one object (177/181).
- Grouping is recoverable from filenames (input-side) only; no classifier output field
  carries it — see deployment plumbing below.

## Conditioning result
- conditioned strict (every page Notes; abstention breaks unanimity): 0 of 181.
- conditioned lenient (all non-abstained pages Notes): 1 of 181 — 18889499, n=5,
  label_dist {Notes:3, unknown:2}.
- The gate essentially never fires at filing scope. Structural reason in the finding below.

## 18929978 — the named pathology
- n=138, folders {balance_sheet, income_statement, others}. Known complement 3 pages
  (1, 2, 95); 135 in Others. Cash Flow and Notes absent.
- label_dist  {Income Statement:1, Balance Sheets:2, unknown:60, Notes:75}.
- argmax_dist {Income Statement:3, Balance Sheets:4, Notes:131}.
- per-src: balance_sheet n=2 → {BS:2}; income_statement n=1 → {IS:1};
  others n=135 → {unknown:60, Notes:75}.
- conditioned_strict = False, conditioned_lenient = False. Fails before homogeneity.
- The 3 known pages predict their TRUE class — no page-level slip-through. The 135 Others
  pages split 75 Notes / 60 abstain. Unanimity breaks two independent ways: the known
  pages vote BS/IS, and 60 abstentions break lenient too.
- 131/138 argmax-Notes: the filing IS Notes-shaped to the model (confident on-manifold,
  exactly the Phase 1 case), but the abstention layer and the correct known-page votes
  stop it before geometry. Homogeneity NOT computed (gate precedes geometry); the argmax
  figure is characterization, not a catch.

## Homogeneity & fixed-T gate
- Guard (a): 19119447 (notes-only, T anchor) reproduces h = 0.4471, within 0.001 of
  T = 0.447. Transform is the one that set T; all numbers trustworthy.
- Conditioned (either rule): 1 → 18889499. h = 0.1529 — lands ≤ 0.198 (null band), below
  the entire legitimate-Notes floor (12/13 ≤ 0.198). Spared by T regardless of rule.
- Catches (locked = strict): 0. Catches (lenient, reference): 0.

## Guards
- (a) transform fidelity: 19119447 h = 0.4471 ≈ T. Pass.
- (b) conditioning fidelity: 19119447 (notes-only, 6 pages) → strict = True under
  deployment. Pass. `_raw()` used directly; reject logic replicated identically from
  `_decide()`. Inference deployment-identical.

## The finding — three-layer structure, layer 1 holds
The detector is a geometry backstop for confident on-manifold false negatives. Phase 2
shows that at filing scope under all-folder reconstruction the backstop is reached
essentially never, and the reason is structural, not a tuning miss:

1. Abstention layer (open-set rejection) absorbs Others pages before they can form a
   unanimous Notes vote. 60/135 Others pages abstain on 18929978; across 181 Others
   filings only 1 passes even lenient conditioning.
2. Conditioning gate (strict 100%-Notes) — the single lenient-conditioned filing fails
   strict because abstentions break unanimity. Catch set empty under the locked rule.
3. Homogeneity gate — the one filing that reaches geometry (18889499) sits at h = 0.1529,
   far below T. Relaxing strict would not catch it.

18929978 is the confirmed-and-defused pathology: Notes-shaped (131/138 argmax-Notes), but
stopped one layer before the detector applies. A stronger statement about the open-set
machinery than a geometry catch would have been.

## Standing constraint (unchanged, restated — it is the discipline)
Others is NEVER used for training, feature fitting, or threshold selection. T fixed at
0.447 by KNOWN data; Phase 2 is read-out only. The argmax-majority conditioning rule
(which would pass 18929978 on 131/138 argmax-Notes) was deliberately LEFT UNCOMPUTED as a
catch: relaxing the locked conditioning clause after seeing the locked rule yields zero,
specifically because it would pass the named target, is the threshold-move prohibition
relocated to the conditioning axis — calibration-on-the-rejected-set by another name.
argmax-Notes survives only as a one-line characterization diagnostic; no homogeneity
computed off it. argmax-conditioning, if wanted, is a fresh Phase-1-style pass (define a
priori → threshold on KNOWN data → FF-characterize on knowns → read out on Others), never
a post-hoc tweak.

## Scope-asymmetry (why document-and-stop is the VALID terminus, not inconclusive)
Conditioned-Others homogeneities are all-folder; T is a censored Notes-only ceiling
(Phase 1 universe was 228, Others never loaded). The comparison is scope-asymmetric:
- A miss under strict carries NO negative information about the detector — it can be scope
  dilution (a conditioned Others filing's homogeneity is over its full all-folder page
  set, diluted by non-Notes pages), not a real null.
- A catch would have been a STRONG signal — clearing a censored ceiling despite all-folder
  dilution.
The zero is consistent with a working, correctly-placed detector that this corpus
structure never exercises — which layer-1 absorption explains. Do not collapse "never
fired" into "doesn't work."

## External validity (carried, now quantified)
Known corpus is PARTIAL filing reconstruction. Quantified by this run: known-4 incidence
{1:53,2:173,3:2} vs all-5 {1:25,2:62,3:143,4:2}. T's population — the 13 true-all-Notes
filings, incidence-1 in known space — was reconstructed from Notes-folder pages only.
Others filings arrive with all-folder complements (177/181 spanning, mode 3 folders).
Whether the 0.447 ceiling means the same against an all-folder complement as against a
censored Notes-only fragment is unverified; every Phase 2 catch/miss inherits this, and it
is exactly what makes the scope-asymmetry load-bearing rather than cosmetic.

## Locked state → carries to revision
- Detector as specified: correctly placed, leak-free, FF-characterized, fires zero times
  on Others. T = 0.447 non-negotiable, outlier-determined (anchor 19119447), resolved
  lenient.
- Conditioning rule locked = strict (guard (b) passes strict). Phase 2 outcome is
  rule-invariant (0 catches strict and lenient), but the lock is recorded so the deployed
  detector is unambiguous.
- Deployment plumbing: filing grouping is input-side (filename parse), not on the
  classifier output. Production must thread accession (group-before-classify, or carry
  accession per prediction) and expose the same filing boundary / page complement as the
  eval, or the read-out does not transfer. Confirm output schema — if records already
  carry a doc/filing id upstream of classification, the join is free.
- Binding deliverable gap UNCHANGED by this detector: per-page Others rejection
  78.0% < 85% (recomputed; dataset changed since v0.1.0 README), concentrated in
  (not solely) 18929978's 75 Notes-predicted Others pages. The filing-level layer does
  not address the per-page number. Revision target.
