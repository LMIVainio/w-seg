"""
Grow or shrink cell labels by a few pixels (plain numpy / scipy, no Qt).

Used to fine-tune the wall thickness after segmentation: growing the cells
eats the wall between them, shrinking gives it back.

  * grow_labels  every cell expands into the wall / background pixels next to
                 it, but cells never touch each other: at least ``min_wall``
                 wall pixels always stay between two different cells, so the
                 wall never disappears. A pixel that two cells would both
                 claim stays wall. When the wall is only one pixel wider than
                 min_wall, just one of the two cells can take its pixel (the
                 one with the lower id), so that wall shrinks by one instead
                 of two.
  * shrink_labels  every cell loses the pixels that touch the wall, another
                 cell or the background. Cells on the image edge are not
                 shrunk from the edge itself.
  * update_wall  the same change applied to a wall mask / wall prediction.
"""

import numpy as np
from scipy import ndimage as ndi

CROSS = ndi.generate_binary_structure(2, 1)  # 4-neighbourhood, with centre


def _square_without_centre(radius):
    fp = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    fp[radius, radius] = False
    return fp


def _as_int(labels):
    lab = np.squeeze(np.asarray(labels))
    if lab.ndim != 2:
        raise ValueError(f'Labels must be a 2D image, got shape {lab.shape}.')
    if lab.dtype.kind not in 'iub':
        raise ValueError('Labels must be an integer image.')
    return lab.astype(np.int64)


BIG = 1 << 40  # stands for "no label" in minimum filters (exact as a float)


def _min_nonzero(lab, footprint):
    return ndi.minimum_filter(
        np.where(lab > 0, lab, BIG),
        footprint=footprint,
        mode='constant',
        cval=BIG,
    )


def _other_label_near(lab, own, footprint):
    """True where a label different from ``own`` lies inside the footprint."""
    hi = ndi.maximum_filter(lab, footprint=footprint, mode='constant', cval=0)
    lo = _min_nonzero(lab, footprint)
    return (hi > own) | (lo < own)


def _grow_once(lab, min_wall):
    """One pixel of growth; returns the new label image."""
    nmax = ndi.maximum_filter(lab, footprint=CROSS, mode='constant', cval=0)
    nmin = _min_nonzero(lab, CROSS)
    # a wall pixel next to exactly one cell id (all its labelled neighbours agree)
    take = (lab == 0) & (nmax > 0) & (nmin == nmax)
    new = lab.copy()
    new[take] = nmax[take]
    # No other cell may come within min_wall pixels of a newly taken pixel.
    # A cell that was already there always wins. When two cells both want
    # pixels that would close the wall, the cell with the lower id keeps its
    # pixels and the other gives them up, so a wall one pixel wider than the
    # minimum can still shrink to it (and never to nothing).
    fp = _square_without_centre(int(min_wall))
    hard = take & _other_label_near(lab, new, fp)
    lo = _min_nonzero(new, fp)
    smaller_claim = take & (lo < new)
    new[take & (hard | smaller_claim)] = 0
    return new


def grow_labels(labels, pixels=1, min_wall=1):
    """
    Cells expanded by ``pixels`` into the wall, never closer than ``min_wall``
    pixels to another cell. Cell ids are kept; returns an array of the input
    dtype.
    """
    lab = _as_int(labels)
    if lab.min() < 0:
        raise ValueError('Labels contain negative values.')
    if pixels < 0 or min_wall < 1:
        raise ValueError('pixels must be >= 0 and min_wall >= 1.')
    for _ in range(int(pixels)):
        new = _grow_once(lab, int(min_wall))
        if np.array_equal(new, lab):
            break
        lab = new
    return lab.astype(np.asarray(labels).dtype)


def shrink_labels(labels, pixels=1):
    """Cells reduced by ``pixels`` (cells that vanish are removed)."""
    lab = _as_int(labels)
    if lab.min() < 0:
        raise ValueError('Labels contain negative values.')
    if pixels < 0:
        raise ValueError('pixels must be >= 0.')
    for _ in range(int(pixels)):
        lo = ndi.minimum_filter(lab, footprint=CROSS, mode='nearest')
        hi = ndi.maximum_filter(lab, footprint=CROSS, mode='nearest')
        lab = np.where((lab > 0) & (lo == lab) & (hi == lab), lab, 0)
    return lab.astype(np.asarray(labels).dtype)


def update_wall(wall, old_labels, new_labels):
    """
    The wall image with the same change as the labels: where a cell grew the
    wall becomes 0, where a cell shrank it becomes 1 (wall). Returns a copy
    of the wall in its own dtype.
    """
    w = np.squeeze(np.asarray(wall))
    old = np.squeeze(np.asarray(old_labels))
    new = np.squeeze(np.asarray(new_labels))
    if not (w.shape == old.shape == new.shape):
        raise ValueError(
            f'The wall {w.shape} and the labels {old.shape} must have the '
            'same shape.'
        )
    out = w.copy()
    out[(old == 0) & (new > 0)] = 0
    out[(old > 0) & (new == 0)] = 1
    return out
