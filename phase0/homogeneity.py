"""
phase0/homogeneity.py — Phase 0, the deciding measurement.

Intra-filing homogeneity of legitimate known filings in the fitted v0.1.0 space and
in the char-only (name-suppressed) sub-space. Decides whether the legitimate all-Notes
filings saturate the homogeneity ceiling (outcome b, document-and-stop) or leave
headroom below it (outcome a, proceed to Phase 1). Includes a mechanism check on
whether char-only actually suppresses company names.

No thresholds. No Others. No predictions. Pure geometry over page vectors.
Run from repo root:  python -m phase0.homogeneity
"""

from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.preprocessing import normalize

from classify.model import OpenSetClassifier
from classify.features import html_to_text

# Must match the tier-1 incidence grouping exactly.
KNOWN = {
    "balance_sheet": "financial_data/Balance Sheets",
    "cash_flow":     "financial_data/Cash Flow",
    "income":        "financial_data/Income Statement",
    "notes":         "financial_data/Notes",
}
MODEL_PATH = "models/model.joblib"


def filing_key(name: str) -> str:
    return Path(name).stem.split("_")[0]


def load_corpus():
    """Re-glob the four known folders -> aligned (keys, labels, clean_texts).
    Reads files directly so filenames (hence filing keys) stay attached; load_known
    drops them. Preprocessing is html_to_text, matching what the vectorizers were fit on.
    """
    keys, labels, texts = [], [], []
    for label, folder in KNOWN.items():
        for f in sorted(Path(folder).glob("*.htm*")):
            html = f.read_text(encoding="utf-8", errors="ignore")
            keys.append(filing_key(f.name))
            labels.append(label)
            texts.append(html_to_text(html))
    return keys, labels, texts


def filing_homogeneity(rows):
    """rows: L2-normalized (m x d) for one filing's pages.
    Mean off-diagonal cosine, or nan if m < 2."""
    m = rows.shape[0]
    if m < 2:
        return np.nan
    G = rows @ rows.T
    G = G.toarray() if hasattr(G, "toarray") else np.asarray(G)
    return float(G[np.triu_indices(m, k=1)].mean())


def pct_row(a, pcts=(0, 5, 25, 50, 75, 95, 97.5, 100)):
    a = np.asarray(a, float); a = a[~np.isnan(a)]
    return "  ".join(f"p{p}={np.percentile(a, p):.3f}" for p in pcts), len(a)


def main():
    keys, labels, texts = load_corpus()
    model = OpenSetClassifier.load(MODEL_PATH)

    assert model.features.transformer_list[0][0] == "word"
    assert model.features.transformer_list[1][0] == "char"
    word_vec = model.features.transformer_list[0][1]
    char_vec = model.features.transformer_list[1][1]

    # Each space L2-normalized so row dot products are cosines.
    # Union: the FeatureUnion concatenates two separately-normalized blocks, so its raw
    # output is NOT unit-norm -> renormalize, else union cosines are wrong.
    X_union = normalize(model.features.transform(texts))
    X_word  = normalize(word_vec.transform(texts))
    X_char  = normalize(char_vec.transform(texts))

    filings = defaultdict(list)
    for i, k in enumerate(keys):
        filings[k].append(i)

    # True-label all-Notes filings = the single-folder Notes population (the 16).
    labelset = {k: {labels[i] for i in idx} for k, idx in filings.items()}
    all_notes = {k for k, ls in labelset.items() if ls == {"notes"}}

    hom_u, hom_c, np_ = {}, {}, {}
    for k, idx in filings.items():
        np_[k] = len(idx)
        hom_u[k] = filing_homogeneity(X_union[idx])
        hom_c[k] = filing_homogeneity(X_char[idx])

    multipage = [k for k in filings if np_[k] >= 2]
    notes_mp  = [k for k in multipage if k in all_notes]

    print(f"filings: {len(filings)}  multi-page (homogeneity defined): {len(multipage)}")
    print(f"all-Notes filings: {len(all_notes)}  of which multi-page: {len(notes_mp)}")
    print(f"single-page all-Notes (homogeneity undefined): {len(all_notes) - len(notes_mp)}\n")

    for name, hom in (("UNION (v0.1.0 space)", hom_u),
                      ("CHAR-only (name-suppressed)", hom_c)):
        allvals = [hom[k] for k in multipage]
        row, n = pct_row(allvals)
        nv = np.array([hom[k] for k in notes_mp], float); nv = nv[~np.isnan(nv)]
        base = np.sort(np.asarray(allvals, float))
        ranks = np.searchsorted(base, nv) / len(base) * 100 if len(base) else np.array([])
        print(f"[{name}]")
        print(f"  all multi-page filings (n={n}):  {row}")
        if len(nv):
            print(f"  all-Notes (n={len(nv)}):  min={nv.min():.3f}  med={np.median(nv):.3f}  max={nv.max():.3f}")
            print(f"  all-Notes percentile-rank in full dist:  min={ranks.min():.1f}  med={np.median(ranks):.1f}  max={ranks.max():.1f}")
            print(f"  headroom to ceiling (1.0 - all-Notes max): {1.0 - nv.max():.3f}")
        print()

    # Mechanism: does CHAR actually suppress company names?
    # within-filing pairs share a company; cross-filing same-class pairs differ in company,
    # same statement type. names drive within-filing similarity + char suppresses names
    #   => the word-space within-vs-cross excess collapses in char space.
    print("[mechanism: within-filing vs cross-filing same-class mean cosine]")
    print(f"  {'class':<14}{'w_in':>8}{'w_x':>8}{'gap_w':>8}{'c_in':>8}{'c_x':>8}{'gap_c':>8}   n_in")
    for c in KNOWN:
        idx = [i for i, l in enumerate(labels) if l == c]
        if len(idx) < 2:
            continue
        kc = np.array([keys[i] for i in idx])
        def split(X):
            G = X @ X.T
            G = G.toarray() if hasattr(G, "toarray") else np.asarray(G)
            iu = np.triu_indices(G.shape[0], k=1)
            same = kc[iu[0]] == kc[iu[1]]
            return G[iu][same], G[iu][~same]
        w_in, w_x = split(X_word[idx])
        c_in, c_x = split(X_char[idx])
        if len(w_in) == 0:
            continue
        print(f"  {c:<14}{w_in.mean():>8.3f}{w_x.mean():>8.3f}{w_in.mean()-w_x.mean():>8.3f}"
              f"{c_in.mean():>8.3f}{c_x.mean():>8.3f}{c_in.mean()-c_x.mean():>8.3f}   {len(w_in)}")
    print("\n  read: gap_w >> gap_c  => char suppresses the name-driven within-filing excess")
    print("        gap_w ~  gap_c  => char does NOT suppress names; char reading invalid for the verdict")

    print("\n[all-Notes filings: page count vs homogeneity]")
    for k in sorted(notes_mp, key=lambda k: hom_u[k], reverse=True):
        print(f"  {k}  pages={np_[k]:<3}  hom_union={hom_u[k]:.3f}  hom_char={hom_c[k]:.3f}")


if __name__ == "__main__":
    main()
