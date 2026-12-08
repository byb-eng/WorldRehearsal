"""Offline candidate: semantic support is explicit input, not inferred from depth."""
import numpy as np


def estimate(depth, confidence, support, excluded, valid_pixels=None,
             grid=(8, 12), confidence_percentile=10):
    depth = np.asarray(depth, float)
    if any(np.shape(x) != depth.shape for x in (confidence, support, excluded)):
        raise ValueError('All inputs must share the processed depth pixel grid')
    finite = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence)
    if valid_pixels is not None:
        finite &= np.asarray(valid_pixels, bool)
    eligible = finite & np.asarray(support, bool) & ~np.asarray(excluded, bool)
    if not eligible.any():
        return dict(status='insufficient_support', D=None, tiles=[], valid_fraction=0), eligible
    # Raw confidence is a ranking signal, not a calibrated probability.
    threshold = float(np.percentile(np.asarray(confidence)[eligible], confidence_percentile))
    valid = eligible & (confidence >= threshold)
    ys = np.linspace(0, depth.shape[0], grid[0]+1, dtype=int)
    xs = np.linspace(0, depth.shape[1], grid[1]+1, dtype=int)
    tiles = []
    for i in range(grid[0]):
        for j in range(grid[1]):
            sl = np.s_[ys[i]:ys[i+1], xs[j]:xs[j+1]]
            n = int(valid[sl].sum())
            if n >= max(20, int(np.ceil(valid[sl].size*.01))):
                tiles.append(dict(row=i, col=j, pixels=n, median=float(np.median(depth[sl][valid[sl]]))))
    enough = len(tiles) >= 8 and valid.mean() >= .01
    return dict(status='candidate' if enough else 'insufficient_support',
                D=float(np.median([t['median'] for t in tiles])) if enough else None,
                grid=list(grid), tiles=tiles, valid_fraction=float(valid.mean()),
                confidence_threshold=threshold, confidence_percentile=confidence_percentile,
                thresholds_are_exploratory=True), valid
