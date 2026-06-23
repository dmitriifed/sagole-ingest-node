# Detector — design note (post-v0.1.0)

Status: design only. Not built, not part of the v0.1.0 deliverable. This is the
orienting document for the next iteration.

## The problem it addresses

v0.1.0 rejects 82.1% of Others per-page, short of the 85% target. The residual is
dominated by confident, on-manifold false negatives: documents the node labels as
a known class (mostly Notes) at high confidence (conf ≥ 0.95) and similarity
~0.62 — the median of real Notes (0.624). They trip neither abstention floor. By
every signal the node has, they look like real Notes. One filing, `18929978`, is
~38% of the slip-through mass.

## What it is, and is not

It is a filing-level signal layered on the page-level classifier's outputs that
flags a *filing* whose prediction pattern is anomalous and routes it to human
review.

It is **not**: an auto-classifier (it does not relabel), a shape/geometry signal
(the structural branch was tested and removed as net-negative), or anything tuned
on Others.

A flag's default action is defer to review. The detector is therefore complete and
useful with no resolver attached.

## Why filing-level, not page-level

The failure is invisible at the page level: an individual pathological page is
indistinguishable from a real Notes page on confidence and similarity. The only
thing unusual about `18929978` is visible *across* its pages — one source emitting
a large, uniform volume of one class. That is a property of the prediction
distribution over a filing, not of any single page. The filing key is already
available from the filename prefix (the same key GroupKFold used).

## The caveat carried forward (do not lose this)

The concentration signature — many of a filing's pages landing in Notes — is also
the signature of a legitimate Notes-heavy annual report. Concentration alone cannot
decide pathological vs legitimate. So the detector's honest job is triage, not
classification: surface unusual filings; a human decides. Whether any filing-level
feature actually *separates* the two populations is an open empirical question,
answered in Phase 0 — not assumed.

## Candidate features (selected by Phase 0, not assumed)

Per filing, computed over its page-level predictions:
- page count;
- class concentration — max fraction of pages assigned to one class, Notes especially;
- boundary mass — fraction of pages sitting near the abstention thresholds;
- confidence / similarity distribution across pages (mean, spread);
- intra-filing homogeneity — how self-similar the filing's pages are. Hypothesis
  worth testing: a pathological filing of near-identical Notes-like pages is
  internally uniform, while a legitimate Notes-heavy filing spans varied note
  topics and is internally diverse. If that holds, homogeneity — not concentration —
  is the discriminator. Unverified; Phase 0 tests it.

## Build order: characterize, then decide, then read out

Phase 0 — characterization, no building. Known data only, grouped by filing.
Establish how legitimate filings, Notes-heavy ones in particular, distribute across
the candidate features. The question: does the normal-filing envelope leave headroom
below the extreme on any feature (homogeneity the prime suspect)? Outcomes:
- (a) a feature leaves headroom (legitimate filings don't saturate the extreme) →
  proceed; Phase 2 then reveals whether the actual pathological case falls outside
  that envelope.
- (b) legitimate Notes-heavy filings already occupy the extreme → no threshold
  separates them from the pathological case without flagging them too → the case is
  irreducible at this level. Document it and stop. This is a valid, reportable
  result, not a failure.

Phase 1 — if (a): define the signal; set its threshold as a percentile of the
*known*-filing distribution, mirroring the page-level 2.5th-percentile discipline.
Validate on known filings. The cost is the false-flag rate — legitimate filings
wrongly routed to review — the filing-level analogue of the page-level false-reject
budget.

Phase 2 — read out, do not tune. Report what the fixed signal catches in Others,
`18929978` included, as a diagnostic. Never adjust the threshold to improve the
Others catch: that is calibration on the rejected set, the project's standing
prohibition.

## Constraint discipline

Others is never used for training, feature fitting, or threshold selection. The
threshold is a percentile of known filings; the Others catch is a read-out. The
detector keys only on the node's own predictions over known-derived structure.

## Hypothetical resolvers (do not build; per-type, optional, downstream)

A flag's default is review. A resolver is an optional upgrade per *characterized,
recurring* failure type — one filing is n=1, an illustration, not a basis to build
on. Candidates:
- Human review — the baseline; the default, not really a resolver.
- A dedicated handler for a specific, recurring, separable type — a dispatch-table
  entry — only if Phase 0 finds a distinguishing cue. For the genuinely
  indistinguishable case no such handler can exist; that is the irreducible edge.
- Filing-level re-examination (treat the filing as a unit) — needs labeled
  filing-level data and shifts the problem from page-level open-set to something
  semi-supervised. A methodology change, not a free add-on.
- An agent-based contextual resolver — interpretation or recode of a flagged filing,
  with full transparency. Belongs only in the product layer (the discretionary,
  human-invoked downstream function), and is excluded from the assignment deliverable,
  where LLMs are disallowed. The detector that feeds it is classical and belongs in both.

Dispatch (discrete handlers keyed on known types) beats continuous per-segment levers
until several characterized types make discrete handlers stop scaling. Not now.

## The ordering that governs all of the above

Detection before resolution. The first buildable question is whether the node can
raise its own hand on this class of case at all — Phase 0 answers it. Resolver design
matters only once a reliable flag exists.
