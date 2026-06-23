# Phase 0 — working state

Companion to `detector-spec.md`. The spec is the source of truth for *what* and *in
what order*; this records only decisions and open questions added during execution.

Status: COMPLETE. Verdict (a). Phase 1 entry decisions open — see below.

## Locked this session

- Grouping key = filename prefix before first `_`. Verified: matches `train.py`'s
  stratified split (README "GroupKFold" is eval-method only, not a code path).
- Boundary mass = fixed *relative* margin δ on conf and on similarity (not the
  floor-disagreement set, which is empty for the conf-0.95/sim-0.624 failure). δ fixed
  by inspection of the known distribution; never moved to improve the Others catch.
- Homogeneity = mean pairwise cosine over a filing's own page vectors, in the
  *fitted* v0.1.0 vectorizer space. The prime-suspect feature. CONFIRMED as the feature.
- Two-representation check on homogeneity: RETIRED. gap_w ≈ gap_c across all classes
  (Notes: 0.081 vs 0.072; BS: 0.144 vs 0.141) — char_wb is not a clean name-component
  isolator for this corpus. Union space is the single representation going forward.
  Side benefit: Notes within-filing signal survives char → homogeneity is NOT a
  company-name proxy (not the page-level Notes-on-company-names problem in disguise).
- Headroom criterion: SATISFIED. Legitimate all-Notes ceiling (0.447) leaves 0.553 to 1.0.
- Concentration: DEAD as standalone feature. 16 legitimate all-Notes filings at ceiling
  (concentration = 1.0); pathological case also concentrates on Notes; inseparable.
- Censoring: filings reconstructed from four known folders only (Others untouched).
  Mode = 2 folders; no filing reaches all 4 — partial reconstruction throughout.

## Standing constraint

Others is never used for training, feature fitting, or threshold selection. Thresholds
are percentiles of known data; whatever they catch in Others is a read-out, never a
target.

## Tier 2 — VERDICT: outcome (a), proceed to Phase 1 [ceiling page-count-checked; mid-band not]

Homogeneity decided it. Legitimate all-Notes filings do not saturate the ceiling →
headroom exists → percentile threshold constructible → (a).

Numbers (195 multi-page known filings; 228 total, 33 single-page undefined; all-Notes 16, 13 multi-page):
- Union space: all-Notes max 0.447, median pct-rank 16.4 (median all-Notes filing internally
  LESS uniform than 83% of corpus). Char-only max 0.378. Unsaturated in both → (a) in both.
- Spec hypothesis confirmed on legitimate half: Notes-heavy filings are internally diverse.
  Notes within-filing cosine 0.120, lowest of any class (BS 0.593, income 0.506) — two Notes
  pages of one filing are barely alike, so all-Notes filings sit low by construction.

Structural break (the Phase 1-relevant finding):
- Ceiling is ONE filing. 19119447 at 0.447 (6 pages — genuine, not a 2-page coin-flip).
- Cliff of 0.249 to the rest: second-highest all-Notes is 0.198 (21 pages). Rest of legitimate
  Notes-heavy population tops out at 0.198.
- Full-known p97.5 = 0.413 lands in the cliff, isolating the single outlier from the body.
- Consequence: any threshold below 0.447 flags 19119447, a LEGITIMATE filing. The false-flag
  budget for any sub-0.447 line is exactly one named filing, not a rate. Ceiling-artifactual
  caveat now CLOSED (6 pages, genuine).

What (a) buys / does not:
- Buys: legitimate envelope leaves headroom; threshold on known filings won't flag the body.
- Does NOT buy: that homogeneity catches 18929978. That's whether the pathological case sits
  above the envelope — Phase 2 read-out, still blind.

External validity (carried, unresolved): incidence was partial reconstruction (mode 2 folders,
none at 4). Envelope is over censored fragments; transfer to full production filings (which
arrive with complete page complement) is unverified by Phase 0. Log with any Phase 1 result.

## Phase 1 — the question, three branches (all blind until Phase 2)

Cold-start orientation for the Phase 1 chat: docs/phase1-brief.md.

Threshold is a percentile of KNOWN filings; Others catch is read-out only. The pathological
case (18929978) decides which branch:
1. scores > 0.447 → clean catch, zero false flags, homogeneity is a real feature.
2. lands 0.198–0.447 → below legitimate ceiling; no threshold catches it without flagging
   19119447 first → false-flag budget decision (one legit filing per ~228), spec sanctions
   document-and-stop.
3. scores < 0.198 → inside legitimate body → homogeneity doesn't separate → document-and-stop.

## Phase 1 entry decisions (open)

- Threshold population: all 195 (BS/income dominate the 0.447–0.618 high-homogeneity band →
  unconditioned upper threshold flags THEM first; homogeneity useful only conditioned on the
  predicted-Notes-concentrated population) vs n=13 all-Notes (right population, too thin for p97.5).
- The fork above is not just population-size. The pathological filing 18929978 is
  Notes-PREDICTED at inference but BS+income-LABELED on its known side. If the threshold
  is conditioned on predicted-Notes-concentrated filings, the target may not enter the
  population the threshold governs — a possible structural defect, not a detail. Whether a
  filing's homogeneity means the same thing predicted-Notes vs true-Notes is UNMEASURED
  (Phase 0 characterized true-label populations; pathological filing correctly held out).
  Phase 1 sets the threshold eyes-open to this; Phase 2 tests it. Full statement in
  phase1-brief.md.
- Conditioning pulls per-page predictions back in → must be OOF (GroupKFold by filing) per the
  leakage point. Homogeneity itself stays leak-free (unsupervised vectorizer transform).
- train.py currently uses page-level stratified split; README "GroupKFold" is eval-method only.
  Phase 1's OOF loop is the first place that gap has to be closed in code.

## Page-count validation scope (limitation; does not affect verdict)

Only the top two homogeneity points are individually page-count-checked: 19119447
(0.447, 6 pages) and the 0.198 second-place (21 pages). The legitimate mid-band is
distributional-only — individual mid-values may be small-n (2–3 page) artifacts. This
does NOT threaten verdict (a): non-saturation is a top-of-distribution property and the
top IS checked. It CAN matter in exactly one Phase 1 branch — if the threshold is a
percentile of the full legitimate body (the all-195 conditioning path), that percentile
inherits any mid-band noise. Not a concern for the n=13 or unconditioned-top approaches.
Close only if Phase 1 takes the all-195 path: page-count-vs-homogeneity scatter over all
195 filings.
