import numpy as np
import pytest

from w_seg_napari._stomata_count import (
    count_groups,
    group_cells,
    group_table,
    typical_area,
)


def _scene():
    """Stomata as rectangles of fragments, with gaps between the fragments."""
    lab = np.zeros((400, 700), int)
    # stoma A: 3 fragments 8 px apart (about 100 x 60)
    lab[20:80, 20:60] = 1
    lab[20:80, 68:100] = 2
    lab[20:80, 108:125] = 3
    # stoma B, 70 px to the right of A (an edge gap well above 20 px): one cell
    lab[20:80, 200:300] = 4
    # stoma C: two stomata touching (one big group)
    lab[150:210, 20:120] = 5
    lab[150:210, 120:220] = 6
    # a small fragment far away
    lab[300:310, 400:410] = 7
    # a pavement cell (not stomatal)
    lab[300:380, 20:200] = 8
    return lab


def test_groups_by_edge_gap():
    lab = _scene()
    g = group_cells(lab, [1, 2, 3, 4, 5, 6, 7], max_gap=20)
    assert g[1] == g[2] == g[3]  # fragments 8 px apart
    assert g[4] != g[1]  # next stoma: gap 100 px
    assert g[5] == g[6]
    assert len({g[1], g[4], g[5], g[7]}) == 4
    assert 8 not in g
    # a gap limit of 0 only joins touching cells
    g0 = group_cells(lab, [1, 2, 3, 5, 6], max_gap=0)
    assert g0[1] != g0[2] and g0[5] == g0[6]


def test_table_typical_and_counts():
    lab = _scene()
    g = group_cells(lab, [1, 2, 3, 4, 5, 6, 7], max_gap=20)
    t = group_table(lab, g)
    # areas: A 60*(40+32+17), B 60*100, C 60*200, fragment 100
    typ = 5800
    by_area = count_groups(t, typ).sort_values('area_px')
    assert by_area.n_stomata.tolist() == [0, 1, 1, 2]
    assert by_area['flags'].tolist() == ['fragment', '', '', 'multiple']


def test_typical_area_finds_main_peak():
    rng = np.random.default_rng(0)
    singles = rng.normal(5500, 400, 80)
    pairs = rng.normal(11000, 800, 6)  # merged pairs
    frags = rng.normal(900, 200, 40)  # fragments
    typ = typical_area(np.concatenate([singles, pairs, frags]))
    assert typ == pytest.approx(5500, abs=275)
    assert typical_area([100, 200]) is None


def test_large_single_stoma_is_not_split_but_a_lobed_pair_is():
    import pandas as pd

    g = pd.DataFrame(
        {
            'area_px': [3500, 6400, 6400, 7200, 8200],
            # smooth big blob, lobed blob at 1.8x, smooth at 2.05x, ...
            'solidity': [0.97, 0.97, 0.80, 0.97, 0.97],
        }
    )
    c = count_groups(g, typical=3500, split_at=1.8)
    # ratios: 1.0, 1.83, 1.83, 2.06, 2.34
    assert c.n_stomata.tolist() == [1, 1, 2, 2, 2]
    assert c['flags'].tolist() == [
        '',
        'large',
        'multiple',
        'multiple',
        'multiple',
    ]
    # without solidity only the area decides
    c2 = count_groups(g[['area_px']], typical=3500, split_at=1.8)
    assert c2.n_stomata.tolist() == [1, 2, 2, 2, 2]


def test_group_table_has_shape_columns():
    lab = _scene()
    g = group_cells(lab, [1, 2, 3, 4], max_gap=20)
    t = group_table(lab, g, max_gap=20)
    assert {'solidity', 'axis_ratio'} <= set(t.columns)
    # a smooth rectangle (cell 4) and the fragmented stoma with gaps closed
    assert (t.solidity > 0.9).all()
