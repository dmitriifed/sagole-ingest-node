# sagole-ingest-node

Open-set classifier for financial HTML documents. It labels the four statement
types it was trained on — Balance Sheets, Cash Flow, Income Statement, Notes —
and returns `unknown` for anything outside them. Out-of-distribution documents
are handled by abstention, not by a fifth class. No large language models are
used: the pipeline is TF-IDF features into a linear classifier with a two-signal
rejection rule.

The repository is framed as one node of a document-ingest pipeline — a step that
classifies the four statement types and abstains on the rest.

![A filing as an element graph; each HTML file is one view](docs/assets/filing-as-graph.svg)

## Problem

Classify real-world financial HTML documents into four statement types, with
explicit handling of out-of-distribution input. Constraints: train on the four
types only — the `Others` folder is never used for training or threshold
calibration — and use no large language models. Targets: at least 85% of
`Others` classified `unknown`, and at least 85% accuracy on the known classes
(or `Others`) on a held-out internal set.

## Approach

<!-- you noted your Approach section is already clean; diff this against yours
     and keep your wording if you prefer. Included so the README reads as one piece. -->

Documents flow through the pipeline as raw HTML; each feature branch converts as
it needs to.

Features (a `FeatureUnion`):
- Word TF-IDF — 1–2 grams, token pattern `[a-z]{2,}`, `min_df=2`, sublinear tf.
- Character TF-IDF — `char_wb` 3–5 grams, `min_df=2`. Substring features give
  robustness to the OCR corruption in the source documents (for example
  "iiabiiities" for "liabilities", "dexaware" for "Hexaware"), which whole-word
  features miss.
- Structural features — table count, row and column counts, cell count, numeric
  density, subtotal-row count, date and percentage cues, text length. Behind the
  `USE_STRUCTURE` toggle, default `False`: an ablation found the branch
  net-negative on this task (see Results).

Classifier: `LogisticRegression(class_weight="balanced", C=10.0, max_iter=2000)`.
The classes are heavily imbalanced (Notes is ~53% of training documents, Cash
Flow ~3%); balanced weighting removes the frequency prior so the minority
classes are not swamped.

Out-of-distribution handling: a document is labeled `unknown` if either signal
falls below its floor —

1. maximum class probability below a confidence threshold, or
2. mean cosine similarity to its 5 nearest training documents below a similarity
   threshold.

The two catch different failure modes: (1) low-confidence boundary cases, and
(2) documents the model is confident about but that sit far from anything it was
trained on. Both thresholds are the 2.5th percentile of the respective signal
over known validation documents only. The `Others` folder is never used to set
them.

## Repository layout

```
sagole-ingest-node/
├── README.md
├── CHANGELOG.md
├── requirements.txt
├── .gitignore
├── classify/
│   ├── __init__.py
│   ├── config.py        # paths, class names, n-gram / min_df, USE_STRUCTURE, REJECT_PERCENTILE
│   ├── data.py          # load raw HTML for the known classes and Others
│   ├── features.py      # html_to_text, word/char TF-IDF, StructuralFeatures, build_features
│   ├── model.py         # OpenSetClassifier: fit, predict_with_confidence, abstention, save/load
│   ├── train.py         # fit on the four classes, calibrate thresholds, write the model file
│   ├── evaluate.py      # known-class metrics + Others rejection
│   └── predict.py       # classify a file or a folder
├── docs/
│   ├── assignment.md
│   ├── financial-statements.md
│   ├── idea.md
│   ├── schedule.md
│   ├── assets/              # SVG + PNG figure
│   └── references/
│       ├── reading-list.md
│       ├── fin/             # finance background papers
│       └── tech/            # technical background papers
├── models/
│   └── model.joblib     # trained model, committed for the internal evaluation
└── financial_data/      # dataset — gitignored
```

## Setup

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dataset layout expected under `financial_data/`:

```
financial_data/
├── Balance Sheets/
├── Cash Flow/
├── Income Statement/
├── Notes/
└── Others/        # evaluation only — never used for training or calibration
```

## Usage

Train — fits the model, calibrates the thresholds on a known-class validation
split, and writes the model file:

```
python -m classify.train --data-dir financial_data
```

Evaluate — per-class metrics on the four classes, plus the percentage of
`Others` classified `unknown`:

```
python -m classify.evaluate --data-dir financial_data --model models/model.joblib
```

Predict — on a single file or a folder; prints `name <tab> label <tab>
confidence`, where `label` is one of the four classes or `unknown`:

```
python -m classify.predict --model models/model.joblib path/to/file_or_dir
```

## Model file

`models/model.joblib` is the trained model, committed so the internal evaluation
can load and run it without retraining. It bundles the fitted feature pipeline,
the logistic-regression weights, the reference document vectors used for the
similarity signal, and the two calibrated thresholds. Regenerate it with
`classify.train`.

## Results

| Metric | Value |
|---|---|
| Known-class accuracy (filing-level GroupKFold) | 99.4% |
| Others rejection — per-page | 78.0% |
| Others rejection — per-filing (mean) | 87.8% |

A structural-feature ablation found the structural branch net-negative on both
known accuracy and Others rejection, so `USE_STRUCTURE` is locked to `False`.
Per-class results, the ablation table, the calibration discipline (no tuning to
`Others`), and the failure cases are in the Evaluation section below.

## Filing-level detector (dormant backstop)

The classifier is page-level: TF-IDF (word + char n-grams) → class-weighted
LogisticRegression → per-page label, with dual-signal abstention (confidence floor +
cosine to 5-NN training docs, both at the 2.5th percentile of *known* validation) routing
out-of-distribution pages to `unknown`. The four-class accuracy and the Others-rejection
metric both live at this layer.

A filing-level homogeneity detector sits downstream as a backstop for confident
on-manifold false negatives — filings whose pages are confidently but wrongly classified
Notes and slip past the per-page abstention floors. It regroups pages into filings by
accession (input-side, from the filename — not recoverable from the classifier output),
inspects only filings predicted 100% Notes, and flags any whose intra-filing homogeneity
exceeds the legitimate-Notes ceiling `T = 0.447` (the max homogeneity over the known
true-all-Notes filings, in the fixed v0.1.0 vector space). A flagged filing defers to
review; deferral is the default action (the detector detects, it does not resolve).

```mermaid
flowchart TD
  A[HTML page] --> B[TF-IDF: word + char n-grams]
  B --> C[class-weighted LogReg]
  C --> D["dual-signal abstention<br/>conf floor + cosine-5NN @ 2.5th pct"]
  D --> L(["per-page label<br/>BS / CF / IS / Notes / unknown"])
  L --> E["group by accession<br/>all-folder, input-side"]
  E --> F{"predicted 100% Notes?"}
  F -- "no: 181/181 Others" --> G([no flag])
  F -- "yes: 0/181 Others strict" --> H{"homogeneity &gt; 0.447?"}
  H -- no --> G
  H -- "yes: 0 filings" --> I([defer / review])

  classDef dormant fill:#f1efe8,stroke:#999,color:#5f5e5a;
  class E,F,H,I dormant;
```

### With vs without the detector

The detector operates at the filing level and fires zero times on this corpus, so it
moves no metric. It cannot alter page-level labels (it is downstream of them), and with
zero fires it alters no filing-level label either.

| metric | scope | without detector | with detector | Δ |
|---|---|---|---|---|
| known-class accuracy | filing-level GroupKFold | 99.4% | 99.4% | 0 |
| Others rejection | per-page (per-document) | 78.0% | 78.0% | 0 |
| Others rejection | per-filing | 87.8% | 87.8% | 0 |
| detector activity | known data | — | 0 fires (0 TP / 0 FP) | — |
| detector activity | Others (181 filings) | — | 0 fires (0/181 conditioned strict; 1 lenient at h=0.153) | — |

Known accuracy is GroupKFold-cross-validated (leak-free for knowns); the Others rows are a
deployment-model forward pass (leak-free — Others is never trained on). Reproduce with
`python scripts/eval_all.py <data_root>`.

### Why it is dormant here

The abstention layer absorbs Others pages before they can form a unanimous Notes vote, so
the conditioning gate almost never opens at filing scope: across 181 Others filings, 0
condition strictly and 1 leniently. The named pathological filing `18929978` is the clean
illustration — 131/138 of its pages take argmax Notes (it is Notes-shaped to the model,
exactly the case the detector targets), but 60/135 of its Others pages abstain and its 3
known pages predict their true class, so it never reaches the geometry layer. Three layers;
the first one holds.

This is a characterized null, not an unmeasured gap, and it is consistent with a correctly
placed detector that this corpus's structure never exercises — see `docs/phase0.md`,
`docs/phase1.md`, `docs/phase2.md`, and `detector-spec.md`. The comparison is also
scope-asymmetric: the conditioned-Others homogeneities are computed over full all-folder
filings, while `T` was set on censored Notes-only fragments, so a non-fire carries no
negative evidence about the detector.

### Known limitation this does not address

The binding deliverable gap is per-page Others rejection (78.0% < 85%, concentrated in but
not solely `18929978`'s Notes-predicted Others pages). The filing-level detector does not
touch the per-page metric; closing it is page-layer work, tracked separately.

## Evaluation

Locked configuration: `USE_STRUCTURE = False`. Known-class accuracy is reported
under filing-level `GroupKFold` (grouping on the source filing, recovered from
the filename prefix) rather than a random page-level split. A random split lets
pages of the same filing fall on both sides of a fold, so the model can
recognise a filing it has partly seen; filing-level CV measures the
cross-document generalisation the held-out internal set will actually pose. The
Others folder is used here only as a read-out — it is never seen during
training, feature fitting, or threshold calibration (see *Calibration discipline*
below).

### Known classes

Accuracy: **99.4%** (filing-level `GroupKFold`). A random page-level split
scores 99.5%; the gap is the intra-filing leakage that filing-level CV removes.

Per-class (locked config, filing-level CV):

```
                  precision    recall   f1-score   support
  Balance Sheets      1.000     0.988     0.994       243
       Cash Flow      1.000     0.970     0.985        33
Income Statement      0.993     0.996     0.995       275
           Notes      0.992     0.997     0.994       621
        accuracy                          0.994      1172
```

Under the (optimistic) page-level split the per-class F1 ranged 0.985–0.996,
with Cash Flow weakest by count (33 documents, ~97% recall) and Notes at perfect
recall. The only systematic confusion is a small Balance-Sheet / Income → Notes
attraction, consistent with Notes being the broadest class.

### Out-of-distribution (Others) rejection

| Metric | Rate |
|---|---|
| Per-page rejection | 78.0% |
| Per-filing rejection (mean over filings) | 87.8% |

Per-page rejection is **below the 85% target on the provided set**; it is
reported as-is, not tuned away. Across the 181 source filings in Others, 116
are rejected on every page, 3 slip entirely, and 62 are partial.

The residual miss is concentrated, not uniform. One filing — `18929978`, 135
pages, ~12% of the entire Others folder — slips 74 of 135 pages and accounts
for roughly 38% of all slip-throughs. Its pages sit inside the Notes text
distribution and are structure-invariant (72/135 slip with structure, 74/135
without). Excluding that single filing, per-page rejection is ~87%. The honest
characterisation is "82.1% per-page, dominated by one pathological multi-page
filing," not uniform weakness.

### Structural-feature ablation

The project's central hypothesis was that statement types carry company-invariant
structural shape — table geometry, numeric density, subtotal counts — usable as
a classification signal. A controlled ablation with the `USE_STRUCTURE` toggle
tested it:

| Metric | With structure | Without structure | Δ |
|---|---|---|---|
| Filing-level CV accuracy | 99.06% | 99.40% | −0.34pp |
| Others rejection (per-page) | 71.4% | 82.1% | −10.7pp |
| Others rejection (per-filing) | 76.5% | 87.8% | −11.3pp |

Δ is with-structure minus without-structure; negative means removing structure
improves the metric.

The structural branch is net-negative on both axes. The text branches already
saturate the known-class task, and structural features are *shared* between real
statements and other financial documents — both are HTML tables with rows,
subtotals, and high numeric density — so adding them pulls Others *toward* the
known manifold on both abstention signals at once. Structure is descriptively
real but redundant where text already wins and counterproductive exactly where it
was expected to help.

`USE_STRUCTURE = False` is locked. The branch is removed on parsimony and the
absence of any known-side benefit — not because it improves Others rejection.
The structural code is retained behind the toggle so the ablation stays
reproducible.

### Calibration discipline

Both abstention thresholds are set at the 2.5th percentile of the corresponding
signal over known validation documents only: confidence ≥ 0.853, mean
5-nearest-neighbour cosine ≥ 0.544. The Others folder is never used for
training, feature fitting, or threshold selection. The reported 82.1% is a
read-out of that fixed rule, not an optimisation target: no hyperparameter was
selected by its effect on Others. The provided Others set is a sample; tuning to
it would raise the number on this folder while lowering it on the held-out
internal set.

### Failure cases and limitations

- **Confident, on-manifold OOD — the binding failure.** Slip-throughs are
  documents the model is sure about (many at confidence ≥ 0.95, one at 1.000)
  that also sit close to the training manifold. The confidence floor cannot catch
  confidence ≈ 1; the similarity floor cannot catch on-manifold documents without
  raising the bar past real Notes and false-rejecting roughly half of them. No
  global threshold separates these populations — it is a mechanism limitation.
- **Notes / Others lexical overlap.** 81% of slip-throughs are predicted Notes.
  Others are themselves financial disclosures — governance tables,
  accounting-policy text, segment breakdowns — that share Notes' vocabulary.
- **Cash Flow small-n.** 33 training documents; per-class metrics are
  high-variance and true behaviour will only show on the internal set.
- **Per-page miss and constraint-safe avenues.** Avenues to close the gap to 85%
  without touching Others: a novelty detector on the known manifold (One-Class
  SVM, LOF, or per-class Mahalanobis); synthetic outlier exposure; or a stricter
  per-class abstention floor for Notes-predicted documents, justified from the
  known-side distribution alone.

## References

Background reading and citations are in `docs/references/reading-list.md`. The
out-of-distribution approach follows the softmax-confidence baseline of
Hendrycks & Gimpel (2017); the abstention design draws on scikit-learn's
novelty- and outlier-detection guide.

## Changelog

See `CHANGELOG.md`.
