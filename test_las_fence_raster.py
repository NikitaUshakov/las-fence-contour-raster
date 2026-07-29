import numpy as np
import laspy
import pytest

from las_fence_raster import colormap_lut, rasterize_by_height, load_points


def make_synthetic_plot_grid(path, plots_per_side=4, cell_size=10.0,
                              fence_height=1.2, points_per_cell_edge=20):
    """Ground plane at z=0 plus raised "fences" on a grid of plot boundaries,
    mimicking the real-world scan: flat terrain with thin raised lines
    marking property boundaries."""
    rng = np.random.default_rng(0)
    xs, ys, zs = [], [], []

    span = plots_per_side * cell_size
    # Ground: scattered points across the whole area, near-zero height.
    n_ground = 20000
    xs.append(rng.uniform(0, span, n_ground))
    ys.append(rng.uniform(0, span, n_ground))
    zs.append(rng.normal(0, 0.02, n_ground))

    # Fences: dense points along every grid line (both axes).
    for i in range(plots_per_side + 1):
        line_pos = i * cell_size
        along = np.linspace(0, span, points_per_cell_edge * plots_per_side)
        jitter = rng.normal(0, 0.01, along.shape)

        xs.append(along)
        ys.append(np.full_like(along, line_pos) + jitter)
        zs.append(np.full_like(along, fence_height) + rng.normal(0, 0.01, along.shape))

        xs.append(np.full_like(along, line_pos) + jitter)
        ys.append(along)
        zs.append(np.full_like(along, fence_height) + rng.normal(0, 0.01, along.shape))

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    z = np.concatenate(zs)

    header = laspy.LasHeader(point_format=3, version="1.2")
    header.offsets = [0, 0, 0]
    header.scales = [0.001, 0.001, 0.001]
    las = laspy.LasData(header)
    las.x = x
    las.y = y
    las.z = z
    las.write(str(path))
    return span


def test_colormap_lut_shape_and_range():
    lut = colormap_lut("turbo")
    assert lut.shape == (256, 3)
    assert lut.dtype == np.uint8
    assert (lut >= 0).all() and (lut <= 255).all()


def test_rasterize_highlights_fences_above_ground(tmp_path):
    las_path = tmp_path / "synthetic_plots.las"
    span = make_synthetic_plot_grid(las_path)

    points = load_points(str(las_path))
    resolution = 0.2
    rgb = rasterize_by_height(points, resolution, low_p=2, high_p=98,
                               colormap="turbo")

    expected_cols = int(np.ceil((points[:, 0].max() - points[:, 0].min()) / resolution))
    expected_rows = int(np.ceil((points[:, 1].max() - points[:, 1].min()) / resolution))
    assert rgb.shape == (expected_rows, expected_cols, 3)

    # A cell on a fence line (grid boundary) should end up brighter (higher
    # colormap index -> higher channel sum) than a cell deep inside a plot,
    # since the fence points are taller and win the per-cell max-height pick.
    fence_row = expected_rows - 1  # y=0 fence line -> bottom-most row (ymax - y)
    mid_col = expected_cols // 2
    interior_row = expected_rows // 2 - (expected_rows // 8)  # inside a plot, away from any grid line
    interior_col = expected_cols // 2 - (expected_cols // 8)

    fence_brightness = int(rgb[fence_row, mid_col].sum())
    interior_brightness = int(rgb[interior_row, interior_col].sum())
    assert fence_brightness > interior_brightness


def test_rasterize_rejects_degenerate_height_range():
    # All points at the same height: shouldn't divide by zero or crash.
    points = np.array([[0, 0, 5.0], [1, 0, 5.0], [0, 1, 5.0], [1, 1, 5.0]])
    rgb = rasterize_by_height(points, resolution=1.0, low_p=2, high_p=98,
                               colormap="blue-green")
    assert np.isfinite(rgb).all()
    assert rgb.shape[2] == 3
