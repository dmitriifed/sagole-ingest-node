# Changelog

All notable changes to this project are documented here.

## detector/phase2-characterization — 2026-06-24

Filing-level homogeneity detector: characterized and dormant on corpus.

### Added
- `scripts/eval_all.py` — consolidated end-to-end read-out: per-page Others rejection
  (deployment forward pass), detector activity on Others (conditioning + fixed-T
  homogeneity gate), and with/without-detector comparison asserting Delta = 0.
- Step-wise scripts under `scripts/`: `step2_reconstruct.py` (all-folder filing
  reconstruction), `step3_condition.py` (deployment-model conditioning on Others),
  `step4_homogeneity.py` (fixed-T gate over conditioned filings).
- `docs/phase1.md` — locked Phase 1 state: T = 0.447 (max over true-all-Notes known
  filings, anchor `19119447`), conditioning = strict (`CONDITION_FRACTION = 1.0`),
  zero FP / zero TP on known data, caveats carried to Phase 2.
- `docs/phase2.md` — Phase 2 read-out: Others reconstruction, conditioning results,
  18929978 breakdown, homogeneity gate, three-layer characterization, scope-asymmetry
  annotation, external validity note.
- `docs/detector-spec.md` — detector design note (post-v0.1.0 orienting document).
- `docs/phase2_conditioning.json`, `docs/phase2_homogeneity.json` — per-filing
  conditioning and homogeneity manifests.

### Measured (Phase 2, locked — do not re-litigate)
- Others filings (all-folder reconstruction): 232 filings, 181 bearing Others pages.
  Incidence known-4: {1:53, 2:173, 3:2} (reproduces carried figure exactly, known-only).
  Incidence all-5: {1:25, 2:62, 3:143, 4:2}.
- Conditioned strict (every page Notes; abstention breaks unanimity): 0/181.
  Conditioned lenient (all non-abstained pages Notes): 1/181 — `18889499`, n=5,
  h = 0.1529 <= 0.198 (null band, below T). Catches (strict gate): 0.
- Named pathology `18929978`: n=138, folders {balance_sheet, income_statement, others}.
  131/138 argmax-Notes (Notes-shaped, confident on-manifold). Stopped before geometry:
  60/135 Others pages abstain; 3 known pages predict their true class (BS×2, IS×1).
  conditioned_strict = False, conditioned_lenient = False. Homogeneity not computed.
- Guard (a): `19119447` h = 0.4471 (expect ~0.447). Pass.
- Guard (b): `19119447` (notes-only, 6 pages) strict = True under deployment. Pass.
- Per-page Others rejection: 78.0% (recomputed; dataset changed since v0.1.0 README; detector is filing-level, fires 0).

### Decided
- Conditioning rule locked = strict. Guard (b) passes; `phase1_homogeneity.py` confirms
  `CONDITION_FRACTION = 1.0` is Phase 1's locked rule.
- `18929978` homogeneity not computed: fails conditioning under both rules; gate precedes
  geometry. argmax-majority conditioning left uncomputed — post-hoc relaxation after
  seeing zero fires is calibration-on-the-rejected-set relocated to the conditioning axis.
- T does not move. Document-and-stop is the correct terminus for this corpus. The zero
  is a characterized null (abstention layer structural explanation), not an unmeasured gap.

## [0.1.0] — 2026-06-22

First functional version of the open-set classifier.

### Added
- Open-set document classifier for financial HTML: word + character TF-IDF
  features into a class-weighted logistic regression. Character n-grams
  (`char_wb`, 3–5) provide robustness to the OCR noise in the source documents.
- Dual-signal abstention for out-of-distribution input. A document is labeled
  `unknown` if either the maximum class probability falls below a confidence
  floor or the mean cosine similarity to its 5 nearest training documents falls
  below a similarity floor. Both thresholds are the 2.5th percentile of the
  respective signal over known validation documents only.
- Structural-feature branch (table geometry, numeric density, subtotal and
  date / percentage cues) behind a `USE_STRUCTURE` config toggle.
- Filing-level `GroupKFold` evaluation (grouping on the source filing) and a
  structural-feature ablation.

### Decided
- `USE_STRUCTURE = False` is locked. The ablation showed the structural branch
  net-negative — −0.34pp known-class accuracy and −10.7pp per-page Others
  rejection — because the text features already saturate the known-class task
  and table shape is shared with the out-of-distribution documents. Removed on
  parsimony and the absence of known-side benefit; not selected on its Others
  effect. The code is kept behind the toggle so the ablation stays reproducible.

### Results (locked configuration)
- Known-class accuracy: 99.4% (filing-level `GroupKFold`; 99.5% under an
  optimistic page-level split).
- Others rejection: 82.1% per-page, 87.8% per-filing (mean over filings).

### Constraints and known limitations
- The Others folder is never used for training, feature fitting, or threshold
  calibration. The reported Others rate is a read-out of a fixed rule, not a
  tuning target; no hyperparameter was selected by its effect on Others.
- Per-page Others rejection (82.1%) is below the 85% target on the provided set.
  The residual miss is concentrated in one pathological filing (`18929978`,
  ~12% of the Others folder, structure-invariant) plus the lexical overlap
  between Notes and other financial disclosures.
