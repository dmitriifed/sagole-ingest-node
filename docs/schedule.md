# Working plan

Scope is about one focused working day; the deadline is end of the week. The
work splits into four threads that share this project's files, so each can be a
separate chat. Order only matters in that thread 1 fixes the data interface the
others build on; 2 and 3 can then overlap, and 4 comes last.

## Setup (15 min)
- Clone the repo, `pip install -r requirements.txt`, point it at the dataset.
- Run `python -m classify.train --data-dir <dataset>` once to confirm it runs
  end to end and to get baseline numbers.

## Thread 1 — data and exploration (45–60 min)
- Look at what the Others folder actually contains, and the class balance.
- Sanity-check the parser on a few of the messier files.
- Confirm the train/validation/test split holds up for Cash Flow's ~30 files.

## Thread 2 — features and classifier (60–90 min)
- Settle the vectorizer (n-grams, min_df) against cross-validated accuracy.
- Test the Notes / company-name overfitting risk directly: hold out whole
  companies and check whether accuracy holds.

## Thread 3 — unknown detection (60–90 min)
- Tune REJECT_PERCENTILE and the neighbour count.
- Look at the trade-off between Others rejected and real documents wrongly
  rejected, and choose the operating point.

## Thread 4 — evaluation and write-up (45–60 min)
- Run evaluate.py, fill the README's evaluation section with real numbers.
- Finish the failure-case discussion, commit, and push to GitHub.

Total: roughly 5–6 hours of focused work.
