"""Exact and near-duplicate detection, within and across datasets.

Exact duplicates: images whose raw bytes have the same SHA-256. Grouping by hash is O(n).

Near duplicates: two images are linked when the Hamming distance between their 64-bit pHashes is
<= t. We compute ALL pairwise distances exactly (no approximate index), in blocks:
    for each block of B rows:  d = popcount(h[block, None] XOR h[None, :])
which is O(n^2) bit operations and O(B*n) memory. For n = 80,000 that is 3.2e9 XOR+popcount
operations, i.e. tens of seconds with NumPy. Linked pairs are merged into groups with a
union-find structure (near-linear, inverse-Ackermann amortised).

Caveat: perceptual hashing is a heuristic. Small t misses heavily edited copies; large t merges
genuinely different but visually similar images (e.g. two leaves on identical lab backgrounds).
The report therefore shows counts for several thresholds and saves example pairs for visual
inspection rather than trusting a single number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.parent))])


def hex_to_uint64(hashes: pd.Series) -> np.ndarray:
    return np.array([int(h, 16) for h in hashes], dtype=np.uint64)


def near_duplicate_pairs(h: np.ndarray, max_dist: int, block: int = 512) -> np.ndarray:
    """Return array (k, 3) of (i, j, dist) with i < j and Hamming(h_i, h_j) <= max_dist."""
    n = len(h)
    out = []
    for s in range(0, n, block):
        e = min(n, s + block)
        d = np.bitwise_count(h[s:e, None] ^ h[None, s:])  # only j >= s (upper triangle)
        ii, jj = np.nonzero(d <= max_dist)
        jj = jj + s
        ii = ii + s
        keep = jj > ii
        if keep.any():
            out.append(np.stack([ii[keep], jj[keep], d[ii[keep] - s, jj[keep] - s]], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 3), dtype=np.int64)


def group_pairs(n: int, pairs: np.ndarray) -> np.ndarray:
    uf = UnionFind(n)
    for i, j, _ in pairs:
        uf.union(int(i), int(j))
    return uf.labels()


def exact_duplicate_groups(df: pd.DataFrame) -> pd.Series:
    """Group id = sha256 for rows sharing it with at least one other row, else None."""
    counts = df["sha256"].map(df["sha256"].value_counts())
    return df["sha256"].where(counts > 1)


def summarise_groups(df: pd.DataFrame, group_col: str) -> dict:
    """Leakage-relevant statistics for duplicate groups (rows with group_col not null)."""
    g = df[df[group_col].notna()]
    if g.empty:
        return {"n_groups": 0, "n_images_in_groups": 0, "redundant_copies": 0,
                "groups_with_conflicting_labels": 0, "groups_spanning_datasets": 0,
                "groups_spanning_leaf_ids": 0}
    by = g.groupby(group_col)
    lab = g[g["labelled"] & g["label"].notna()].groupby(group_col)["label"].nunique()
    spans_leaf = g[g["group_id"].notna()].groupby(group_col)["group_id"].nunique()
    return {
        "n_groups": int(by.ngroups),
        "n_images_in_groups": int(len(g)),
        "redundant_copies": int(len(g) - by.ngroups),
        "groups_with_conflicting_labels": int((lab > 1).sum()),
        "groups_spanning_datasets": int((by["dataset"].nunique() > 1).sum()),
        "groups_spanning_leaf_ids": int((spans_leaf > 1).sum()),
    }
