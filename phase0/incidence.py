"""Phase 0 — Tier 1: filing incidence across known folders.

Run from repo root:
    python phase0/incidence.py

Prints the distribution of how many known folders each filing prefix spans,
then a per-filing breakdown sorted by folder count descending.
"""
from pathlib import Path
from collections import defaultdict, Counter

# Folder names match config.KNOWN_CLASSES exactly.
KNOWN = {
    "balance_sheet":  "financial_data/Balance Sheets",
    "cash_flow":      "financial_data/Cash Flow",
    "income":         "financial_data/Income Statement",
    "notes":          "financial_data/Notes",
}


def filing_key(filename):
    """Prefix before the first underscore — matches the v0.1.0 GroupKFold key."""
    return Path(filename).stem.split("_")[0]


def main():
    inc = defaultdict(lambda: defaultdict(int))
    for label, d in KNOWN.items():
        for f in Path(d).glob("*.htm*"):
            inc[filing_key(f.name)][label] += 1

    spread = Counter(len(folders) for folders in inc.values())
    print("filings spanning N known folders:", dict(sorted(spread.items())))
    print("total filings:", len(inc), "\n")
    for p in sorted(inc, key=lambda p: (-len(inc[p]), -sum(inc[p].values()))):
        print(p, f"n_folders={len(inc[p])}", f"pages={sum(inc[p].values())}", dict(inc[p]))


if __name__ == "__main__":
    main()
