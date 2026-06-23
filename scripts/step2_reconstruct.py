"""Step 2 — Reconstruction manifest.

Groups HTML pages into filings across all five folders by accession prefix,
measures Others incidence, and dumps the manifest steps 3-4 consume.

Run from repo root:
    python scripts/step2_reconstruct.py financial_data
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

# Ensure repo root is on sys.path when run from any directory.
sys.path.insert(0, str(Path(__file__).parent.parent))

# Folder names must match the real dirs under data_root.
CLASS_DIRS = {
    "balance_sheet":    "Balance Sheets",
    "cash_flow":        "Cash Flow",
    "income_statement": "Income Statement",
    "notes":            "Notes",
    "others":           "Others",
}
KNOWN = {"balance_sheet", "cash_flow", "income_statement", "notes"}

# Matches the v0.1.0 GroupKFold key exactly.
def filing_key(name: str) -> str:
    return Path(name).stem.split("_")[0]


def page_index(name: str) -> int:
    """Numeric page index for sort stability. Falls back to 0 on parse failure."""
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) >= 2 and parts[-1].isdigit():
        return int(parts[-1])
    return 0


def reconstruct(data_root, classes=None):
    """Group HTML pages into filings by accession across class dirs.

    Returns
      filings:   {acc: [(label, page_idx, path), ...]} page-sorted
      unmatched: [path, ...]  names where page index is non-numeric
    """
    root = Path(data_root)
    classes = classes or list(CLASS_DIRS)
    filings, unmatched = defaultdict(list), []
    for label in classes:
        d = root / CLASS_DIRS[label]
        if not d.is_dir():
            raise FileNotFoundError(d)
        for p in sorted(d.glob("*.htm*")):
            acc = filing_key(p.name)
            stem = Path(p.name).stem
            parts = stem.split("_")
            if len(parts) >= 2 and parts[-1].isdigit():
                filings[acc].append((label, int(parts[-1]), p))
            else:
                unmatched.append(p)
    for acc in filings:
        filings[acc].sort(key=lambda t: t[1])
    return dict(filings), unmatched


def touched(pages):
    return {label for label, _, _ in pages}


def incidence(filings, universe):
    dist = defaultdict(int)
    for pages in filings.values():
        k = len(touched(pages) & universe)
        if k:
            dist[k] += 1
    return dict(sorted(dist.items()))


def others_filings(filings):
    return {a: pg for a, pg in filings.items() if "others" in touched(pg)}


def report(data_root):
    filings, unmatched = reconstruct(data_root)
    others = others_filings(filings)

    print(f"filings (all 5):       {len(filings)}")
    print(f"unmatched filenames:   {len(unmatched)}")
    for p in unmatched[:20]:
        print("   ", p)

    print("incidence known-4:", incidence(filings, KNOWN))
    print("incidence all-5  :", incidence(filings, set(CLASS_DIRS)))

    spanning = {a: pg for a, pg in others.items() if touched(pg) - {"others"}}
    span_dist = defaultdict(int)
    for pg in others.values():
        span_dist[len(touched(pg))] += 1
    print(f"\nothers filings:        {len(others)}")
    print(f"   others-only:         {len(others) - len(spanning)}")
    print(f"   spanning:            {len(spanning)}")
    print("   folder-count dist:  ", dict(sorted(span_dist.items())))

    acc = "18929978"
    pg = filings.get(acc)
    if pg:
        print(f"\n{acc}: {len(pg)} pages, folders={sorted(touched(pg))}")
        for label, idx, p in pg:
            print(f"   {idx:>3}  {label:<16}  {p.name}")
    else:
        print(f"\n{acc}: ABSENT")


if __name__ == "__main__":
    report(sys.argv[1] if len(sys.argv) > 1 else "financial_data")
