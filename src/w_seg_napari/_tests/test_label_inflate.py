import numpy as np

from w_seg_napari._label_inflate import (
    grow_labels,
    shrink_labels,
    update_wall,
)


def two_cells(wall_width):
    """Two cells side by side with a wall of the given width between them."""
    lab = np.zeros((9, 6 + wall_width), np.int32)
    lab[:, :3] = 1
    lab[:, 3 + wall_width :] = 2
    return lab


def wall_width_between(lab):
    row = lab[4]
    return int((row == 0).sum())


def test_wall_shrinks_by_two_but_never_to_zero():
    # (wall before, wall after one pixel of growth with min_wall 1)
    for before, after in ((6, 4), (4, 2), (3, 1), (2, 1), (1, 1)):
        lab = two_cells(before)
        out = grow_labels(lab, 1)
        assert wall_width_between(out) == after, before
        assert (out[4] == 1).any() and (out[4] == 2).any()
        assert set(np.unique(out)) == {0, 1, 2}


def test_growing_more_pixels_and_min_wall():
    lab = two_cells(6)
    assert wall_width_between(grow_labels(lab, 2)) == 2
    assert wall_width_between(grow_labels(lab, 5)) == 1  # stops at min_wall
    assert wall_width_between(grow_labels(lab, 5, min_wall=2)) == 2
    assert wall_width_between(grow_labels(lab, 5, min_wall=3)) == 3
    assert np.array_equal(grow_labels(lab, 0), lab)


def test_cells_never_touch_even_diagonally_and_ids_are_kept():
    lab = np.zeros((12, 12), np.int32)
    lab[1:5, 1:5] = 3
    lab[6:10, 6:10] = 9  # diagonal neighbours with a gap of 1 px
    out = grow_labels(lab, 3)
    a, b = out == 3, out == 9
    from scipy import ndimage as ndi

    near = ndi.binary_dilation(a, np.ones((3, 3), bool))
    assert not (near & b).any()
    assert a.sum() >= (lab == 3).sum() and b.sum() >= (lab == 9).sum()
    assert out.dtype == lab.dtype
    assert not out[lab > 0][
        lab[lab > 0] != out[lab > 0]
    ].any()  # old pixels keep ids


def test_symmetric_between_two_cells_unless_the_wall_is_one_too_wide():
    out = grow_labels(two_cells(4), 1)
    assert (out == 1).sum() == (out == 2).sum()
    out = grow_labels(two_cells(2), 1)  # only one side can take a pixel
    assert (out == 1).sum() == (out == 2).sum() + 9


def test_cell_grows_into_background_up_to_the_edge_only():
    lab = np.zeros((7, 7), np.int32)
    lab[3, 3] = 5
    out = grow_labels(lab, 1)
    assert (out == 5).sum() == 5  # plus shape
    out = grow_labels(lab, 10)
    assert out.shape == lab.shape and (out == 5).all()


def test_shrink_and_roundtrip_area():
    lab = np.zeros((10, 10), np.int32)
    lab[2:8, 2:8] = 4
    out = shrink_labels(lab, 1)
    assert (out == 4).sum() == 16 and out[2:8, 2:8][0].sum() == 0
    assert (shrink_labels(lab, 3) == 0).all()  # vanished cells are gone
    # a cell on the image edge is not eaten from the edge
    edge = np.zeros((6, 6), np.int32)
    edge[:, :3] = 1
    s = shrink_labels(edge, 1)
    assert s[:, 0].all() and not s[:, 2].any()


def test_update_wall_follows_the_labels():
    lab = two_cells(4)
    wall = (lab == 0).astype(np.float32)
    grown = grow_labels(lab, 1)
    thin = update_wall(wall, lab, grown)
    assert thin.dtype == wall.dtype
    assert (thin == 1).sum() == (grown == 0).sum()
    back = update_wall(thin, grown, shrink_labels(grown, 1))
    assert back.sum() >= thin.sum()
