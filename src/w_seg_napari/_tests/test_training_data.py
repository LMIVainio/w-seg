import numpy as np
import pytest

from w_seg_napari._training_data import (
    build_training_stack,
    save_training_stack,
)


def test_rgb_stack_layout_and_dtype():
    img = np.random.randint(0, 255, (8, 6, 3), dtype=np.uint8)
    sem = np.zeros((8, 6), np.float32)
    sem[2:4] = 0.9
    lab = np.zeros((8, 6), np.int32)
    lab[:, :3] = 7
    st = build_training_stack(img, sem, lab)
    assert st.shape == (5, 8, 6)
    assert st.dtype == np.uint8
    assert np.array_equal(st[0], img[..., 0])
    assert st[3].sum() == 12 and st[3].max() == 1
    assert np.array_equal(st[4], lab)


def test_grey_is_repeated_and_large_labels_promote_dtype():
    img = np.arange(12, dtype=np.uint8).reshape(3, 4)
    lab = np.zeros((3, 4), np.int64)
    lab[0, 0] = 70000
    st = build_training_stack(img, lab > 0, lab)
    assert st.dtype == np.uint32
    assert all(np.array_equal(st[c], img) for c in range(3))
    assert st[4, 0, 0] == 70000


def test_size_mismatch_and_roundtrip(tmp_path):
    img = np.zeros((4, 4, 3), np.uint8)
    with pytest.raises(ValueError):
        build_training_stack(img, np.zeros((5, 4)), np.zeros((4, 4), int))
    st = build_training_stack(img, np.ones((4, 4)), np.ones((4, 4), int))
    save_training_stack(tmp_path / 'a.tif', st)
    import tifffile

    back = tifffile.imread(tmp_path / 'a.tif')
    assert back.shape == (5, 4, 4) and np.array_equal(back, st)


def test_mask_labels_cuts_walls_out():
    img = np.zeros((4, 4, 3), np.uint8)
    wall = np.zeros((4, 4), np.float32)
    wall[1] = 1.0
    lab = np.full((4, 4), 5, np.int32)
    lab[0] = 1  # background label stays
    st = build_training_stack(img, wall, lab, mask_labels=True)
    assert (st[4, 1] == 0).all() and (st[4, 0] == 1).all()
    assert (st[4, 2:] == 5).all()
    plain = build_training_stack(img, wall, lab)
    assert (plain[4, 1] == 5).all()


def test_split_shared_label_gives_each_cell_its_own_id(tmp_path):
    img = np.zeros((6, 9, 3), np.uint8)
    lab = np.zeros((6, 9), np.int32)
    lab[:, 0:3] = 1  # three separate regions share label 1
    lab[:, 4:6] = 1
    lab[:, 7:9] = 1
    lab[0:2, 3] = 9
    st = build_training_stack(img, np.zeros((6, 9)), lab, split_label=1)
    ids = set(np.unique(st[4])) - {0, 9}
    assert len(ids) == 3 and 1 not in ids
    assert (st[4][lab == 9] == 9).all()
    # off by default
    assert set(
        np.unique(build_training_stack(img, np.zeros((6, 9)), lab)[4])
    ) == {0, 1, 9}


def test_saved_stack_is_memory_mappable(tmp_path):
    import tifffile

    st = build_training_stack(
        np.zeros((4, 4, 3), np.uint8), np.ones((4, 4)), np.ones((4, 4), int)
    )
    save_training_stack(tmp_path / 'm.tif', st)
    assert tifffile.memmap(tmp_path / 'm.tif').shape == (5, 4, 4)


def test_wall_from_label_value_and_remove_it():
    img = np.zeros((4, 6, 3), np.uint8)
    lab = np.zeros((4, 6), np.int32)
    lab[:, 2] = 1  # drawn wall
    lab[:, :2] = 5
    lab[:, 3:] = 7
    st = build_training_stack(img, None, lab, wall_label=1, remove_labels=[1])
    assert st[3].sum() == 4 and st[3][:, 2].all()
    assert not (st[4] == 1).any() and not st[4][:, 2].any()
    assert set(np.unique(st[4])) == {0, 5, 7}


def test_remove_labels_without_wall_label_and_errors():
    img = np.zeros((4, 4, 3), np.uint8)
    sem = np.zeros((4, 4), np.float32)
    lab = np.array([[1, 2, 3, 3]] * 4)
    st = build_training_stack(img, sem, lab, remove_labels=[1, 3])
    assert set(np.unique(st[4])) == {0, 2}
    with pytest.raises(ValueError):
        build_training_stack(img, None, lab)  # no wall source
    with pytest.raises(ValueError):
        build_training_stack(img, None, lab, wall_label=9)  # label absent


def test_thin_wall_makes_one_pixel_lines_but_cuts_with_full_wall():
    img = np.zeros((9, 9, 3), np.uint8)
    lab = np.full((9, 9), 5, np.int32)
    lab[:, 3:6] = 1  # a 3 px wide drawn wall
    st = build_training_stack(img, None, lab, wall_label=1, thin_wall=True)
    assert st[3].sum() > 0 and st[3].sum() <= 9 * 2
    assert st[3][:, 3:6].sum(axis=1).max() == 1  # one pixel per row
    st = build_training_stack(img, None, lab, remove_labels=[1], wall_label=1)
    thick = st[3].sum()
    assert thick == 27
    sem = (lab == 1).astype(np.float32)
    cut = build_training_stack(img, sem, lab, mask_labels=True, thin_wall=True)
    assert (cut[4][:, 3:6] == 0).all() and cut[3].sum() < thick
