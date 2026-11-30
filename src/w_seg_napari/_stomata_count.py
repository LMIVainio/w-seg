"""
Stomata per image from over-segmented stomatal cells (no napari, no Qt).

DIC images often cut one stoma into several cells, nearly all classified as
stomatal. Counting cells then over-counts. Here

1. the stomatal cells are grouped by the gap between cell edges
   (`group_cells`: single linkage, so fragments of one stoma end up together),
2. the typical area of one stoma is read from the main peak of the group areas
   of all images (`typical_area`),
3. every group is counted as round(area / typical area) stomata
   (`count_groups`); groups far below one stoma are fragments (0), groups of
   two or more are flagged.
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

# 110 x 70 px ellipse: the stoma size to look for (about 6,000 px^2)
EXPECTED_AREA = float(np.pi / 4 * 110 * 70)


def group_cells(labels, cell_ids, max_gap):
    """{cell id: group id} for the cells `cell_ids` of the label image.
    Two cells are in the same group when the gap between their edges is at
    most `max_gap` pixels (chains of cells included). Group ids start at 1."""
    ids = np.asarray(sorted({int(i) for i in cell_ids} - {0}), dtype=int)
    if len(ids) == 0:
        return {}
    labels = np.asarray(labels)
    mask = np.isin(labels, ids)
    if not mask.any():
        return {}
    near = (
        ndi.distance_transform_edt(~mask) <= max_gap / 2.0
        if max_gap > 0
        else mask
    )
    comp, _ = ndi.label(near, structure=np.ones((3, 3), dtype=bool))
    # every cell lies inside one component: any of its pixels gives the group
    got = ndi.maximum(comp, labels, index=ids)
    present = np.isin(ids, np.unique(labels))
    return {int(i): int(g) for i, g, p in zip(ids, got, present) if p and g}


def _axis(rp, which):
    # skimage >= 0.26 renamed {major,minor}_axis_length
    new = getattr(rp, f'axis_{which}_length', None)
    return new if new is not None else getattr(rp, f'{which}_axis_length')


def group_table(labels, cell_to_group):
    """One row per group: n_cells, area_px (of the cells only, not the gaps),
    centroid_y/x, major/minor axis length (px)."""
    from skimage.measure import regionprops

    labels = np.asarray(labels)
    if not cell_to_group:
        return pd.DataFrame(
            columns=[
                'group', 'n_cells', 'area_px', 'centroid_y', 'centroid_x',
                'major_axis_px', 'minor_axis_px',
            ]
        )  # fmt: skip
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    for cell, g in cell_to_group.items():
        if cell < len(lut):
            lut[cell] = g
    group_img = lut[labels]
    n_cells = pd.Series(cell_to_group).value_counts()
    rows = []
    for rp in regionprops(group_img):
        y, x = rp.centroid
        rows.append(
            {
                'group': rp.label,
                'n_cells': int(n_cells.get(rp.label, 0)),
                'area_px': int(rp.area),
                'centroid_y': float(y),
                'centroid_x': float(x),
                'major_axis_px': float(_axis(rp, 'major')),
                'minor_axis_px': float(_axis(rp, 'minor')),
            }
        )
    return pd.DataFrame(rows)


def typical_area(
    areas, expected=EXPECTED_AREA, low=0.4, high=2.5, min_groups=5
):
    """Area of one stoma: the main peak of the group areas inside
    [low, high] x `expected` (a kernel density estimate on the log areas).
    Returns None when there are too few groups in that range."""
    from scipy.stats import gaussian_kde

    a = np.asarray(areas, dtype=float)
    a = a[(a >= expected * low) & (a <= expected * high)]
    if len(a) < min_groups or np.ptp(np.log(a)) == 0:
        return None
    kde = gaussian_kde(np.log(a))
    grid = np.linspace(np.log(expected * low), np.log(expected * high), 400)
    return float(np.exp(grid[np.argmax(kde(grid))]))


def count_groups(groups, typical, min_frac=0.5):
    """Adds n_stomata and flags to the group table: round(area / typical),
    0 for groups smaller than `min_frac` of a stoma (fragments), flags
    'fragment' / 'multiple'."""
    g = groups.copy()
    ratio = g['area_px'] / typical
    g['area_ratio'] = ratio
    n = np.maximum(np.rint(ratio), 1).astype(int)
    n[ratio.to_numpy() < min_frac] = 0
    g['n_stomata'] = n
    g['flags'] = np.where(
        g['n_stomata'] == 0,
        'fragment',
        np.where(g['n_stomata'] > 1, 'multiple', ''),
    )
    return g
