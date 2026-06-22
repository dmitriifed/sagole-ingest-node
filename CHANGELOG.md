# Changelog

All notable changes to this project are documented here.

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
