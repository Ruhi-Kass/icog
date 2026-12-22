#!/usr/bin/env python3
"""
DNA sequence alignment using dynamic programming (implemented from scratch).

Includes:
  - needleman_wunsch : global alignment, linear gap penalty, O(nm) time/space
  - smith_waterman   : local alignment, linear gap penalty, O(nm) time/space
  - gotoh_affine     : global alignment, affine gap penalty (open + extend)
  - hirschberg       : global alignment, linear gap, O(len(b)) DP row space
  - star_msa         : centre-star multiple sequence alignment

Examples:
  python task1.py --fasta crops_dna_sequence.fasta
  python task1.py --fasta crops_dna_sequence.fasta --match 2 --mismatch -1 --gap -2
  python task1.py --selftest
"""
import argparse
import os
import random
import sys

import numpy as np

# Big negative number to act like -infinity inside int64 matrices (avoids float issues)
NEG = -10 ** 9


def read_fasta(path):
    """Read a FASTA file into an ordered {name: sequence} dict (upper-case)."""
    seqs, name, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(buf).upper()
                # Take just the first word after '>' as the sequence ID
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line)
    if name is not None:
        seqs[name] = "".join(buf).upper()
    return seqs


def make_scorer(match, mismatch):
    return lambda x, y: match if x == y else mismatch


def needleman_wunsch(a, b, match=1, mismatch=-1, gap=-2):
    """Global alignment (end-to-end) with a linear gap penalty.

    Returns (score, aligned_a, aligned_b, H, path).
    """
    s = make_scorer(match, mismatch)
    n, m = len(a), len(b)
    H = np.zeros((n + 1, m + 1), dtype=np.int64)

    # Border cells: aligning a prefix against nothing means all gaps
    H[:, 0] = np.arange(n + 1) * gap
    H[0, :] = np.arange(m + 1) * gap

    # Fill the table using the best of the 3 ways to reach (i, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            H[i, j] = max(
                H[i - 1, j - 1] + s(a[i - 1], b[j - 1]),  # align both bases
                H[i - 1, j] + gap,                        # gap in b
                H[i, j - 1] + gap,                        # gap in a
            )

    # Walk back from bottom-right to top-left; on ties prefer diagonal, then up, then left
    i, j, ra, rb, path = n, m, [], [], [(n, m)]
    while i > 0 or j > 0:
        if i > 0 and j > 0 and H[i, j] == H[i - 1, j - 1] + s(a[i - 1], b[j - 1]):
            ra.append(a[i - 1]); rb.append(b[j - 1]); i -= 1; j -= 1
        elif i > 0 and H[i, j] == H[i - 1, j] + gap:
            ra.append(a[i - 1]); rb.append("-"); i -= 1
        else:
            ra.append("-"); rb.append(b[j - 1]); j -= 1
        path.append((i, j))
    return int(H[n, m]), "".join(reversed(ra)), "".join(reversed(rb)), H, path[::-1]


def smith_waterman(a, b, match=2, mismatch=-1, gap=-2):
    """Local alignment (best matching region) with a linear gap penalty.

    Returns (score, aligned_a, aligned_b, H, path).
    """
    s = make_scorer(match, mismatch)
    n, m = len(a), len(b)
    H = np.zeros((n + 1, m + 1), dtype=np.int64)

    # Clamp negative scores to 0 so the match can start anywhere instead of paying for bad ends
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            H[i, j] = max(
                0,
                H[i - 1, j - 1] + s(a[i - 1], b[j - 1]),
                H[i - 1, j] + gap,
                H[i, j - 1] + gap,
            )

    best = int(H.max())
    if best == 0:
        return 0, "", "", H, []

    # Start traceback at the highest score in the whole matrix and stop when we hit 0
    i, j = np.unravel_index(int(H.argmax()), H.shape)
    i, j = int(i), int(j)
    ra, rb, path = [], [], [(i, j)]
    while i > 0 and j > 0 and H[i, j] > 0:
        if H[i, j] == H[i - 1, j - 1] + s(a[i - 1], b[j - 1]):
            ra.append(a[i - 1]); rb.append(b[j - 1]); i -= 1; j -= 1
        elif H[i, j] == H[i - 1, j] + gap:
            ra.append(a[i - 1]); rb.append("-"); i -= 1
        else:
            ra.append("-"); rb.append(b[j - 1]); j -= 1
        path.append((i, j))
    return best, "".join(reversed(ra)), "".join(reversed(rb)), H, path[::-1]


def gotoh_affine(a, b, match=2, mismatch=-1, gap_open=-4, gap_extend=-1):
    """Global alignment with affine gaps (Gotoh): a gap of length k costs gap_open + (k-1)*gap_extend.

    Tracks 3 matrices depending on how the alignment ends at (i, j):
      M: matched/mismatched pair (a[i-1], b[j-1])
      X: gap in b (a[i-1] vs '-')
      Y: gap in a ('-' vs b[j-1])
    """
    s = make_scorer(match, mismatch)
    n, m = len(a), len(b)
    M = np.full((n + 1, m + 1), NEG, dtype=np.int64)
    X = np.full((n + 1, m + 1), NEG, dtype=np.int64)
    Y = np.full((n + 1, m + 1), NEG, dtype=np.int64)

    # At (0, 0) only M is valid; borders can only come from opening/extending a gap
    M[0, 0] = 0
    for i in range(1, n + 1):
        X[i, 0] = gap_open + (i - 1) * gap_extend
    for j in range(1, m + 1):
        Y[0, j] = gap_open + (j - 1) * gap_extend

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            M[i, j] = s(a[i - 1], b[j - 1]) + max(
                M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1]
            )
            # Staying in the same gap state costs gap_extend; switching/opening costs gap_open
            X[i, j] = max(
                M[i - 1, j] + gap_open,
                X[i - 1, j] + gap_extend,
                Y[i - 1, j] + gap_open,
            )
            Y[i, j] = max(
                M[i, j - 1] + gap_open,
                Y[i, j - 1] + gap_extend,
                X[i, j - 1] + gap_open,
            )

    # Pick whichever ending state gave the best final score, then trace back state by state
    mats = {"M": M, "X": X, "Y": Y}
    state = max(mats, key=lambda k: mats[k][n, m])
    score = int(mats[state][n, m])

    i, j, ra, rb = n, m, [], []
    while i > 0 or j > 0:
        if state == "M":
            ra.append(a[i - 1]); rb.append(b[j - 1])
            prev = M[i, j] - s(a[i - 1], b[j - 1])
            for st in ("M", "X", "Y"):
                if mats[st][i - 1, j - 1] == prev:
                    nxt = st
                    break
            i, j, state = i - 1, j - 1, nxt
        elif state == "X":
            ra.append(a[i - 1]); rb.append("-")
            v = X[i, j]
            if v == X[i - 1, j] + gap_extend:
                nxt = "X"
            elif v == M[i - 1, j] + gap_open:
                nxt = "M"
            else:
                nxt = "Y"
            i, state = i - 1, nxt
        else:
            ra.append("-"); rb.append(b[j - 1])
            v = Y[i, j]
            if v == Y[i, j - 1] + gap_extend:
                nxt = "Y"
            elif v == M[i, j - 1] + gap_open:
                nxt = "M"
            else:
                nxt = "X"
            j, state = j - 1, nxt
    return score, "".join(reversed(ra)), "".join(reversed(rb))


def _nw_last_row(a, b, s, gap):
    """Run Needleman-Wunsch keeping only 2 rows in memory, returning just the last row."""
    prev = [j * gap for j in range(len(b) + 1)]
    for i in range(1, len(a) + 1):
        cur = [i * gap]
        for j in range(1, len(b) + 1):
            cur.append(max(
                prev[j - 1] + s(a[i - 1], b[j - 1]),
                prev[j] + gap,
                cur[j - 1] + gap,
            ))
        prev = cur
    return prev


def hirschberg(a, b, match=1, mismatch=-1, gap=-2):
    """Same optimal global alignment as Needleman-Wunsch, using divide-and-conquer to save memory."""
    s = make_scorer(match, mismatch)

    def rec(a, b):
        if len(a) == 0:
            return "-" * len(b), b
        if len(b) == 0:
            return a, "-" * len(a)
        if len(a) == 1 or len(b) == 1:
            _, x, y, _, _ = needleman_wunsch(a, b, match, mismatch, gap)
            return x, y

        # Split `a` in the middle, score the left half forward and the right half backward,
        # then pick the column k in `b` where their sum is highest — that's where the best path crosses.
        mid = len(a) // 2
        left = _nw_last_row(a[:mid], b, s, gap)
        right = _nw_last_row(a[mid:][::-1], b[::-1], s, gap)[::-1]
        k = max(range(len(b) + 1), key=lambda j: left[j] + right[j])

        x1, y1 = rec(a[:mid], b[:k])
        x2, y2 = rec(a[mid:], b[k:])
        return x1 + x2, y1 + y2

    x, y = rec(a, b)
    score = sum(gap if "-" in (p, q) else s(p, q) for p, q in zip(x, y))
    return score, x, y


def star_msa(seqs, match=1, mismatch=-1, gap=-2):
    """Centre-star heuristic multiple sequence alignment.

    Picks the sequence with the best total pairwise NW score as the centre, aligns everything
    else to it, and merges them using "once a gap, always a gap".
    """
    names = list(seqs)
    if len(names) == 1:
        return {names[0]: seqs[names[0]]}, names[0]

    # Step 1: find the centre sequence that is closest overall to all the others
    totals = {k: 0 for k in names}
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            sc = needleman_wunsch(seqs[names[x]], seqs[names[y]], match, mismatch, gap)[0]
            totals[names[x]] += sc
            totals[names[y]] += sc
    centre = max(names, key=totals.get)

    # Step 2: align each sequence to the centre and keep all previous gap columns in sync
    rows = {centre: seqs[centre]}
    mc = seqs[centre]
    for name in names:
        if name == centre:
            continue
        _, pc, po, _, _ = needleman_wunsch(seqs[centre], seqs[name], match, mismatch, gap)
        i = j = 0
        new_c, new_o = [], []
        new_rows = {k: [] for k in rows}

        while i < len(mc) or j < len(pc):
            if i < len(mc) and j < len(pc) and mc[i] == pc[j]:
                # Columns line up (either matching base or both already have a gap)
                new_c.append(mc[i]); new_o.append(po[j])
                for k in rows:
                    new_rows[k].append(rows[k][i])
                i += 1; j += 1
            elif i < len(mc) and mc[i] == "-":
                # Old MSA already has a gap here, so put a gap in the new sequence too
                new_c.append("-"); new_o.append("-")
                for k in rows:
                    new_rows[k].append(rows[k][i])
                i += 1
            else:
                # New alignment opened a gap in the centre, so shift every earlier row by '-'
                new_c.append("-"); new_o.append(po[j])
                for k in rows:
                    new_rows[k].append("-")
                j += 1
        mc = "".join(new_c)
        rows = {k: "".join(v) for k, v in new_rows.items()}
        rows[name] = "".join(new_o)
    return {k: rows[k] for k in names}, centre


def identity(x, y):
    """Fraction of matching non-gap columns across the full alignment (gaps count in denominator)."""
    cols = [(p, q) for p, q in zip(x, y)]
    return sum(p == q and p != "-" for p, q in cols) / max(1, len(cols))


def format_alignment(x, y, width=60):
    mid = "".join(
        "|" if p == q and p != "-" else (" " if "-" in (p, q) else ".")
        for p, q in zip(x, y)
    )
    out = []
    for k in range(0, len(x), width):
        out += [x[k:k + width], mid[k:k + width], y[k:k + width], ""]
    return "\n".join(out)


def plot_dp_matrix(H, path, a, b, title, fname):
    import matplotlib
    matplotlib.use("Agg")  # render straight to PNG without needing a GUI window
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(6, len(b) * 0.18 + 2), max(5, len(a) * 0.18 + 2)))
    im = ax.imshow(H, cmap="viridis", aspect="auto")
    if path:
        ax.plot([p[1] for p in path], [p[0] for p in path], color="red", lw=2, label="traceback")
        ax.legend(loc="upper right")
    ax.set_xticks(range(1, len(b) + 1)); ax.set_xticklabels(list(b), fontsize=6)
    ax.set_yticks(range(1, len(a) + 1)); ax.set_yticklabels(list(a), fontsize=6)
    ax.set_title(title); fig.colorbar(im, ax=ax, label="DP score")
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def plot_heatmap(mat, labels, title, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j, i, f"{mat[i, j]:.0f}", ha="center", va="center",
                color="white" if mat[i, j] > 60 else "black", fontsize=8,
            )
    ax.set_title(title); fig.colorbar(im, ax=ax, label="% identity")
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


def selftest():
    rng = random.Random(1)

    # Classic textbook sanity check: GATTACA vs GCATGCU gives optimal score 0
    sc = needleman_wunsch("GATTACA", "GCATGCU", 1, -1, -1)[0]
    assert sc == 0, sc

    sc, x, y, _, _ = needleman_wunsch("ACGT", "ACGT", 2, -1, -2)
    assert sc == 8 and x == y == "ACGT"

    # Cross-check on random pairs: Hirschberg and affine (when open==extend) must match NW,
    # and local alignment can never do worse than max(0, global)
    for _ in range(60):
        a = "".join(rng.choice("ACGT") for _ in range(rng.randint(1, 25)))
        b = "".join(rng.choice("ACGT") for _ in range(rng.randint(1, 25)))
        nw, x, y, _, _ = needleman_wunsch(a, b, 1, -1, -2)
        assert x.replace("-", "") == a and y.replace("-", "") == b
        hs, hx, hy = hirschberg(a, b, 1, -1, -2)
        assert hs == nw and hx.replace("-", "") == a and hy.replace("-", "") == b, (a, b)
        af, fx, fy = gotoh_affine(a, b, 1, -1, -2, -2)
        assert af == nw and fx.replace("-", "") == a and fy.replace("-", "") == b
        sw = smith_waterman(a, b, 1, -1, -2)[0]
        assert sw >= max(0, nw)

    # Make sure affine gaps actually prefer one longer gap over splitting it up
    _, x, y = gotoh_affine("ACGTACGTAAAACGTACGT", "ACGTACGTACGTACGT", 2, -3, -6, -1)
    assert "----" in y or "---" in y

    # Every MSA row should end up the same length and strip back to the original sequence
    seqs = {
        "s1": "ACGTACGTACGT",
        "s2": "ACGTTCGTACGT",
        "s3": "ACGTACGAACGT",
        "s4": "ACGTACGT",
    }
    msa, _ = star_msa(seqs)
    assert len({len(v) for v in msa.values()}) == 1
    for k, v in msa.items():
        assert v.replace("-", "") == seqs[k]
    print("All self-tests passed.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--fasta",
        default="crops_dna_sequence.fasta",
        help="FASTA file with 2+ DNA sequences (default: crops_dna_sequence.fasta)",
    )
    ap.add_argument("--match", type=int, default=2)
    ap.add_argument("--mismatch", type=int, default=-1)
    ap.add_argument("--gap", type=int, default=-2, help="linear gap penalty")
    ap.add_argument("--gap-open", type=int, default=-4)
    ap.add_argument("--gap-extend", type=int, default=-1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    seqs = read_fasta(args.fasta)
    names = list(seqs)
    if len(names) < 2:
        sys.exit("Need at least two sequences.")
    os.makedirs(args.out, exist_ok=True)
    mt, mm, g, go, ge = args.match, args.mismatch, args.gap, args.gap_open, args.gap_extend
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log(f"Scoring: match={mt} mismatch={mm} linear gap={g} | affine open={go} extend={ge}")
    log("Sequences: " + ", ".join(f"{k} ({len(v)} bp)" for k, v in seqs.items()) + "\n")

    # Pairwise global identity table — only compute the upper triangle since scores are symmetric
    n = len(names)
    ident = np.zeros((n, n))
    scores = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                ident[i, j] = 100
                scores[i, j] = mt * len(seqs[names[i]])
                continue
            if j < i:
                ident[i, j], scores[i, j] = ident[j, i], scores[j, i]
                continue
            sc, x, y, _, _ = needleman_wunsch(seqs[names[i]], seqs[names[j]], mt, mm, g)
            ident[i, j] = 100 * identity(x, y)
            scores[i, j] = sc
    log("Pairwise global (Needleman-Wunsch) % identity:")
    log("            " + " ".join(f"{k[:10]:>10}" for k in names))
    for i, k in enumerate(names):
        log(f"{k[:11]:<12}" + " ".join(f"{ident[i, j]:>10.1f}" for j in range(n)))
    plot_heatmap(ident, names, "Pairwise identity (global alignment)", os.path.join(args.out, "identity_heatmap.png"))

    # Pairwise local identity table — catches shorter fragments that global scoring penalizes
    loc_id = np.zeros((n, n))
    loc_len = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if j < i:
                loc_id[i, j], loc_len[i, j] = loc_id[j, i], loc_len[j, i]
                continue
            if i == j:
                loc_id[i, j], loc_len[i, j] = 100, len(seqs[names[i]])
                continue
            _, x, y, _, _ = smith_waterman(seqs[names[i]], seqs[names[j]], mt, mm, g)
            loc_id[i, j] = 100 * identity(x, y)
            loc_len[i, j] = len(x)
    log("\nPairwise LOCAL (Smith-Waterman) % identity of the best-matching region  [aligned length]:")
    log("            " + " ".join(f"{k[:10]:>10}" for k in names))
    for i, k in enumerate(names):
        log(f"{k[:11]:<12}" + " ".join(f"{loc_id[i, j]:>5.0f}[{loc_len[i, j]:>3}]" for j in range(n)))
    plot_heatmap(loc_id, names, "Best local-region identity (Smith-Waterman)", os.path.join(args.out, "local_identity_heatmap.png"))

    a_name, b_name = names[0], names[1]
    a, b = seqs[a_name], seqs[b_name]
    log(f"\n=== Detailed comparison: {a_name} vs {b_name} ===")
    sc, x, y, H, path = needleman_wunsch(a, b, mt, mm, g)
    log(f"\n[Needleman-Wunsch global] score={sc} identity={100 * identity(x, y):.1f}%")
    log(format_alignment(x, y))
    plot_dp_matrix(H, path, a, b, "Needleman-Wunsch DP matrix + traceback", os.path.join(args.out, "nw_matrix.png"))

    sc, x, y, H, path = smith_waterman(a, b, mt, mm, g)
    log(f"[Smith-Waterman local] score={sc} aligned region length={len(x)}")
    log(format_alignment(x, y))
    plot_dp_matrix(H, path, a, b, "Smith-Waterman DP matrix + local traceback", os.path.join(args.out, "sw_matrix.png"))

    sc, x, y = gotoh_affine(a, b, mt, mm, go, ge)
    log(f"[Affine-gap global (Gotoh)] score={sc} identity={100 * identity(x, y):.1f}%")
    log(format_alignment(x, y))

    sc_h, x, y = hirschberg(a, b, mt, mm, g)
    sc_nw = needleman_wunsch(a, b, mt, mm, g)[0]
    log(f"[Hirschberg linear-space] score={sc_h} (matches Needleman-Wunsch: {sc_h == sc_nw})\n")

    msa, centre = star_msa(seqs, mt, mm, g)
    log(f"=== Star multiple sequence alignment (centre = {centre}) ===")
    width = max(len(k) for k in msa) + 2
    L = len(next(iter(msa.values())))
    for k0 in range(0, L, 60):
        for k, v in msa.items():
            log(f"{k:<{width}}{v[k0:k0 + 60]}")
        cons = "".join(
            "*" if len({v[c] for v in msa.values()}) == 1 and msa[names[0]][c] != "-" else " "
            for c in range(k0, min(L, k0 + 60))
        )
        log(f"{'':<{width}}{cons}\n")

    # Save the aligned sequences and full text report next to the PNG plots
    with open(os.path.join(args.out, "msa.fasta"), "w") as fh:
        for k, v in msa.items():
            fh.write(f">{k}\n{v}\n")
    with open(os.path.join(args.out, "report.txt"), "w") as fh:
        fh.write("\n".join(lines))
    print(f"Saved report, plots and msa.fasta in ./{args.out}/")


if __name__ == "__main__":
    main()
