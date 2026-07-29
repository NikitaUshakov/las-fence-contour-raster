# las-fence-contour-raster

Turn a `.las`/`.laz` point cloud (terrestrial or aerial LiDAR scan) into a
top-down raster image where raised features — fences, curbs, walls, plot
boundaries — stand out as bright contour lines, colored by height.

Built for a real-world request: a scanned neighborhood where property-line
fences needed to be visually extracted from a raw point cloud, matching a
"slice + color by height" reference image.

## How it works

1. Read the point cloud with `laspy` (`X, Y, Z` for every point).
2. Bin points into a 2D grid (`--resolution` sets cell size in point-cloud
   units, e.g. meters).
3. For each grid cell, keep the **highest** point — this is what makes a
   thin raised fence line win over the lower ground points around it,
   even when ground points vastly outnumber fence points.
4. Normalize height to the 2nd–98th percentile range (robust to outlier
   spikes) and map it through a perceptual colormap (`turbo` by default).
5. Write the result as a PNG.

No GIS server, no QGIS/CloudCompare license — just numpy + laspy + Pillow.

## Usage

```bash
python -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python las_fence_raster.py INPUT.las OUTPUT.png --resolution 0.1
```

Options:
- `--resolution` — grid cell size in point-cloud units (default `0.1`; use a
  smaller value for denser/closer scans, larger for aerial LiDAR to keep
  runtime and image size reasonable).
- `--low-percentile` / `--high-percentile` — height-normalization clipping
  range (defaults `2` / `98`), tune if the whole image looks washed out or
  overly dark.
- `--colormap` — `turbo` (default, matches most LiDAR viewers) or
  `blue-green`.

For scans with rolling terrain (not flat lots), pipe the cloud through a
ground-classification step first (e.g. PDAL's SMRF filter) and feed this
script the *height-above-ground* instead of raw Z — the rest of the
pipeline is unchanged.

## Tests

```bash
./venv/bin/python -m pytest -q
```

`test_las_fence_raster.py` generates a synthetic point cloud (flat ground +
a grid of raised "fence" lines, no real scan data needed) and asserts the
rasterizer highlights the fence cells above the surrounding ground — this
is the actual behavior the order needs, not just "does it run."

## Demo

`demo.las` / `demo_output.png` in this repo were generated purely from the
synthetic test fixture (`make_synthetic_plot_grid`) to show the pipeline
end-to-end without needing the client's multi-GB scan file.
