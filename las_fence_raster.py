#!/usr/bin/env python3
"""Rasterize a LAS point cloud into a top-down image with height-colored
fence/boundary contours, matching the "slice + color by height" look
requested in the FL.ru order (contrasting contours of plot fences).

Usage:
    python las_fence_raster.py INPUT.las OUTPUT.png \
        [--resolution 0.1] [--low-percentile 2] [--high-percentile 98] \
        [--colormap turbo]
"""
import argparse
import sys

import laspy
import numpy as np
from PIL import Image

# A handful of small perceptually-ordered colormaps (RGB stops, 0..255) so we
# don't need matplotlib just to color pixels by height.
COLORMAPS = {
    "turbo": [
        (48, 18, 59), (70, 107, 227), (37, 180, 219), (69, 219, 128),
        (189, 227, 56), (238, 176, 32), (219, 68, 25), (122, 4, 3),
    ],
    "blue-green": [
        (5, 10, 40), (10, 40, 120), (20, 120, 200), (40, 200, 200),
        (120, 230, 120), (220, 240, 80),
    ],
}


def colormap_lut(name, n=256):
    stops = np.array(COLORMAPS[name], dtype=np.float64)
    xs = np.linspace(0, 1, len(stops))
    xi = np.linspace(0, 1, n)
    r = np.interp(xi, xs, stops[:, 0])
    g = np.interp(xi, xs, stops[:, 1])
    b = np.interp(xi, xs, stops[:, 2])
    return np.stack([r, g, b], axis=1).astype(np.uint8)


def load_points(path):
    with laspy.open(path) as f:
        las = f.read()
    return np.vstack([las.x, las.y, las.z]).T


def rasterize_by_height(points, resolution, low_p, high_p, colormap):
    """Grid points into resolution-sized cells; each pixel gets the color of
    its highest point (so raised fence lines stay visible over lower ground),
    colored by height percentile so relief/contours stand out."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()
    width = max(1, int(np.ceil((xmax - xmin) / resolution)))
    height = max(1, int(np.ceil((ymax - ymin) / resolution)))

    col = np.clip(((x - xmin) / resolution).astype(np.int64), 0, width - 1)
    row = np.clip(((ymax - y) / resolution).astype(np.int64), 0, height - 1)

    z_max_grid = np.full((height, width), -np.inf)
    flat_idx = row * width + col
    np.maximum.at(z_max_grid.reshape(-1), flat_idx, z)

    valid = np.isfinite(z_max_grid)
    lo = np.percentile(z[np.isfinite(z)], low_p)
    hi = np.percentile(z[np.isfinite(z)], high_p)
    if hi <= lo:
        hi = lo + 1e-6

    norm = np.zeros_like(z_max_grid)
    norm[valid] = np.clip((z_max_grid[valid] - lo) / (hi - lo), 0, 1)
    idx = (norm * 255).astype(np.uint8)

    lut = colormap_lut(colormap)
    rgb = lut[idx]
    rgb[~valid] = (0, 0, 0)
    return rgb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="Input .las/.laz point cloud")
    ap.add_argument("output", help="Output raster image (.png)")
    ap.add_argument("--resolution", type=float, default=0.1,
                     help="Cell size in point-cloud units (default 0.1)")
    ap.add_argument("--low-percentile", type=float, default=2.0)
    ap.add_argument("--high-percentile", type=float, default=98.0)
    ap.add_argument("--colormap", choices=list(COLORMAPS), default="turbo")
    args = ap.parse_args(argv)

    points = load_points(args.input)
    print(f"Loaded {len(points):,} points from {args.input}", file=sys.stderr)

    rgb = rasterize_by_height(
        points, args.resolution, args.low_percentile, args.high_percentile,
        args.colormap,
    )
    Image.fromarray(rgb, mode="RGB").save(args.output)
    print(f"Wrote {rgb.shape[1]}x{rgb.shape[0]} raster to {args.output}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
