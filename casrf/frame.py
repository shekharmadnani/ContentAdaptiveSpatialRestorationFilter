"""Frame -> single feature vector: tile into patches, run the ensemble on each,
pool the per-patch residual characteristics across patches.

Pooling uses mean + std + low/high percentiles. The percentiles matter: video
quality is dominated by the worst regions, and mean-pooling alone hides
localized damage (a few corrupt patches in an otherwise clean frame).
"""

from __future__ import annotations

import numpy as np

from .residual import ensemble_features


def to_luma01(frame):
    """Any frame (uint8/float, gray or RGB) -> float64 luma in [0,1]."""
    a = np.asarray(frame, dtype=np.float64)
    if a.max() > 1.5:  # looks like [0,255]
        a = a / 255.0
    if a.ndim == 3:
        a = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return np.clip(a, 0.0, 1.0)


class PatchTiler:
    """Yields (patch, (row, col)) tiles. stride < patch_size => overlapping."""

    def __init__(self, patch_size=64, stride=32):
        self.patch_size = int(patch_size)
        self.stride = int(stride)

    def positions(self, shape):
        h, w = shape
        ps, st = self.patch_size, self.stride
        if h < ps or w < ps:
            return []
        rows = list(range(0, h - ps + 1, st))
        cols = list(range(0, w - ps + 1, st))
        if rows and rows[-1] != h - ps:
            rows.append(h - ps)  # cover the trailing edge
        if cols and cols[-1] != w - ps:
            cols.append(w - ps)
        return [(r, c) for r in rows for c in cols]

    def tiles(self, frame):
        ps = self.patch_size
        for r, c in self.positions(frame.shape):
            yield frame[r : r + ps, c : c + ps], (r, c)


_POOLERS = {
    "mean": lambda m: m.mean(axis=0),
    "std": lambda m: m.std(axis=0),
    "p10": lambda m: np.percentile(m, 10, axis=0),
    "p50": lambda m: np.percentile(m, 50, axis=0),
    "p90": lambda m: np.percentile(m, 90, axis=0),
    "p95": lambda m: np.percentile(m, 95, axis=0),
    "p99": lambda m: np.percentile(m, 99, axis=0),
    "max": lambda m: m.max(axis=0),
}


def pool(keys, matrix, stats=("mean", "std", "p10", "p90")):
    """(feature keys, n_patches x n_feats matrix) -> pooled {name: value}."""
    m = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    out = {}
    for stat in stats:
        vals = _POOLERS[stat](m)
        for k, v in zip(keys, vals):
            out[f"{stat}_{k}"] = float(v)
    return out


class FrameFeatureExtractor:
    """Frame -> pooled feature vector over its patches."""

    def __init__(
        self,
        ensemble,
        patch_size=64,
        stride=32,
        stats=("mean", "std", "p10", "p90"),
        max_patches=None,
        seed=0,
    ):
        self.ensemble = ensemble
        self.tiler = PatchTiler(patch_size, stride)
        self.stats = stats
        self.max_patches = max_patches
        self.rng = np.random.default_rng(seed)

    def patch_matrix(self, frame):
        """Returns (keys, matrix (n_patches x n_feats), positions)."""
        f = to_luma01(frame)
        positions = self.tiler.positions(f.shape)
        if not positions:
            raise ValueError("frame smaller than patch_size")
        if self.max_patches and len(positions) > self.max_patches:
            idx = self.rng.choice(len(positions), self.max_patches, replace=False)
            positions = [positions[i] for i in sorted(idx)]
        ps = self.tiler.patch_size
        rows = []
        keys = None
        for r, c in positions:
            feats = ensemble_features(f[r : r + ps, c : c + ps], self.ensemble)
            if keys is None:
                keys = sorted(feats.keys())
            rows.append([feats[k] for k in keys])
        return keys, np.asarray(rows, dtype=np.float64), positions

    def extract(self, frame):
        keys, matrix, _pos = self.patch_matrix(frame)
        return pool(keys, matrix, self.stats)


def video_features(frames, extractor, temporal_stats=("mean", "p10", "p90")):
    """Sequence of frames -> one segment vector (spatial pool per frame, then
    temporal pool across frames)."""
    per_frame = [extractor.extract(fr) for fr in frames]
    keys = sorted(per_frame[0].keys())
    mat = np.asarray([[d[k] for k in keys] for d in per_frame], dtype=np.float64)
    return pool(keys, mat, temporal_stats)
