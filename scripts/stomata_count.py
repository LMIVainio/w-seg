"""Count stomata per image when one stoma is cut into several cells.

For every <image>_morphology.csv (and its <image>_session.h5 with the labels):

1. the stomatal cells (--class-col, --stoma-class) are grouped by the gap
   between cell edges (--max-gap px, chains included),
2. the area of one stoma is read from the main peak of the group areas of all
   images (or per treatment with --typical-by treatment, or given with
   --typical-area),
3. every group is counted from its area relative to one stoma: below
   --min-frac a fragment (0), up to --split-at one stoma (flagged 'large' from
   1.4), from --split-at round(area / typical) stomata (flagged 'multiple').
   A smooth, convex group (one big stoma) needs --smooth-split to count as
   two.

    python scripts/stomata_count.py wt=/path/wt/wseg_batch 13_est=/path/13_est/wseg_batch \\
        --class-col predicted_class --stoma-class 2 --out results/stomata \\
        --plots-dir checks/stomata

Writes <out>.xlsx (per_image, groups, summary, settings) and <out>_areas.png
(the area histograms with the typical area: check that the peak is clear).
With --plots-dir a picture per image shows the groups, their counts and flags.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from w_seg_napari import _class_layer as cl
from w_seg_napari import _session_io as sio
from w_seg_napari import _stomata_count as sc
from w_seg_napari._phloem_distance import select_cells


def treatment_and_folder(arg):
    if '=' in arg:
        name, _, path = arg.partition('=')
        return name, Path(path)
    path = Path(arg)
    name = path.parent.name if path.name == 'wseg_batch' else path.name
    return name, path


def collect(folders, a):
    """Group tables of all images: (groups DataFrame, cells per image info)."""
    rows, images, store = [], [], {}
    for arg in folders:
        treatment, folder = treatment_and_folder(arg)
        sess_dir = Path(a.sessions) if a.sessions else folder
        for table in sorted(folder.glob('*_morphology.csv')):
            name = table.name[: -len('_morphology.csv')]
            session = sess_dir / f'{name}{sio.SESSION_SUFFIX}'
            if not session.is_file():
                print(f'{name}: no session file, skipped')
                continue
            df = pd.read_csv(table, comment='#')
            if a.class_col not in df.columns or 'label_id' not in df.columns:
                print(f'{name}: no {a.class_col!r} / label_id column, skipped')
                continue
            source = (
                str(df['labels_source'].iloc[0])
                if 'labels_source' in df.columns and len(df)
                else 'corrected'
            )
            labels = sio.read_dataset(
                session, cl.LABELS_DATASET.get(source, 'labels_corrected')
            )
            if labels is None:
                print(f'{name}: the session has no {source} labels, skipped')
                continue
            ids = select_cells(df, a.class_col, a.stoma_class)['label_id']
            cell_group = sc.group_cells(labels, ids, a.max_gap)
            g = sc.group_table(labels, cell_group, a.max_gap)
            g.insert(0, 'image', name)
            g.insert(0, 'treatment', treatment)
            rows.append(g)
            row = {
                'treatment': treatment,
                'image': name,
                'n_cells': len(df),
                'n_stomatal_cells': len(cell_group),
            }
            for spec in a.count_class:
                label, _, cls = spec.partition('=')
                row[f'n_{label}'] = len(
                    select_cells(df, a.class_col, cls.split(','))
                )
            images.append(row)
            store[(treatment, name)] = (session, labels, cell_group)
    groups = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return groups, pd.DataFrame(images), store


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('folders', nargs='+', help='[name=]folder with the tables')
    p.add_argument('--class-col', default='predicted_class')
    p.add_argument('--stoma-class', nargs='+', default=['2'])
    p.add_argument('--count-class', action='append', default=[], metavar='NAME=CLASS',
                   help='also count the cells of another class per image, as column '
                   'n_NAME (repeat the option), e.g. --count-class pavement=3 '
                   '--count-class meristemoid=4')  # fmt: skip
    p.add_argument('--max-gap', type=float, default=18.0,
                   help='largest gap between cell edges inside one group, px')  # fmt: skip
    p.add_argument('--expected-area', type=float, default=sc.EXPECTED_AREA,
                   help='about the area of one stoma, px^2: the peak is looked '
                   'for between 0.4 and 2.5 times this (default 110 x 70 ellipse)')  # fmt: skip
    p.add_argument('--typical-area', type=float, default=None,
                   help='use this area of one stoma (px^2) instead of the estimate')  # fmt: skip
    p.add_argument('--typical-by', choices=['all', 'treatment'], default='all')
    p.add_argument('--min-frac', type=float, default=0.5,
                   help='groups smaller than this share of a stoma are fragments')  # fmt: skip
    p.add_argument('--split-at', type=float, default=1.8,
                   help='area ratio (group / one stoma) from which a group may be '
                   'two or more stomata (default 1.8; read it off the area '
                   'histogram: the valley between the 1x and 2x bumps)')  # fmt: skip
    p.add_argument('--smooth-solidity', type=float, default=0.92,
                   help='solidity from which a group counts as a smooth blob, '
                   'e.g. one large stoma (default 0.92)')  # fmt: skip
    p.add_argument('--smooth-split', type=float, default=2.0,
                   help='area ratio from which even a smooth blob counts as '
                   'two or more stomata (default 2.0)')  # fmt: skip
    p.add_argument(
        '--sessions', default=None, help='default: the table folder'
    )
    p.add_argument('--out', default='stomata_count')
    p.add_argument('--plots-dir', default=None)
    a = p.parse_args()

    groups, images, store = collect(a.folders, a)
    if groups.empty:
        raise SystemExit('No stomatal groups found.')

    # area of one stoma
    typical = {}
    keys = (
        sorted(groups.treatment.unique())
        if a.typical_by == 'treatment'
        else ['all']
    )
    for k in keys:
        areas = (
            groups.area_px
            if k == 'all'
            else groups.loc[groups.treatment == k, 'area_px']
        )
        if a.typical_area:
            typical[k] = a.typical_area
        else:
            t = sc.typical_area(areas, a.expected_area)
            if t is None:
                print(f'!! too few groups near {a.expected_area:.0f} px^2 for {k!r}: '
                      'using the expected area; give --typical-area to set it')  # fmt: skip
                t = a.expected_area
            typical[k] = t
        print(f'area of one stoma ({k}): {typical[k]:.0f} px^2')

    parts = []
    for tr, g in groups.groupby('treatment', sort=False):
        t = typical['all' if a.typical_by == 'all' else tr]
        c = sc.count_groups(
            g, t, a.min_frac, a.split_at, a.smooth_solidity, a.smooth_split
        )
        c['typical_area_px'] = t
        parts.append(c)
    groups = pd.concat(parts, ignore_index=True)

    per_image = (
        groups.groupby(['treatment', 'image'], sort=False)
        .agg(
            n_stomata=('n_stomata', 'sum'),
            n_groups=('n_stomata', lambda s: int((s > 0).sum())),
            n_multiple=('flags', lambda s: int((s == 'multiple').sum())),
            n_large=('flags', lambda s: int((s == 'large').sum())),
            n_fragments=('flags', lambda s: int((s == 'fragment').sum())),
            stomatal_area_px=('area_px', 'sum'),
            typical_area_px=('typical_area_px', 'first'),
        )
        .reset_index()
    )
    per_image = images.merge(per_image, on=['treatment', 'image'], how='left')
    for col in (
        'n_stomata',
        'n_groups',
        'n_multiple',
        'n_large',
        'n_fragments',
    ):
        per_image[col] = per_image[col].fillna(0).astype(int)
    per_image['flags'] = np.where(
        per_image.n_multiple > 0,
        'groups of 2+',
        np.where(per_image.n_large > 0, 'large groups', ''),
    )

    summary = (
        per_image.groupby('treatment', sort=False)
        .agg(
            images=('image', 'size'),
            stomata_total=('n_stomata', 'sum'),
            stomata_mean=('n_stomata', 'mean'),
            stomata_sd=('n_stomata', 'std'),
            groups_mean=('n_groups', 'mean'),
            fragments_mean=('n_fragments', 'mean'),
            multiple_groups_total=('n_multiple', 'sum'),
        )
        .round(2)
        .reset_index()
    )
    print(summary.to_string(index=False))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = pd.DataFrame(
        {
            'setting': ['class_col', 'stoma_class', 'max_gap_px', 'expected_area_px2',
                        'typical_by', 'min_frac', 'split_at', 'smooth_solidity', 'smooth_split'] + [f'typical_area_{k}' for k in typical],
            'value': [a.class_col, ' '.join(a.stoma_class), a.max_gap, a.expected_area,
                      a.typical_by, a.min_frac, a.split_at, a.smooth_solidity, a.smooth_split] + list(typical.values()),
        }
    ).astype(str)  # fmt: skip
    with pd.ExcelWriter(f'{out}.xlsx') as w:
        per_image.to_excel(w, sheet_name='per_image', index=False)
        groups.to_excel(w, sheet_name='groups', index=False)
        summary.to_excel(w, sheet_name='summary', index=False)
        settings.to_excel(w, sheet_name='settings', index=False)
    plot_areas(groups, typical, a, f'{out}_areas.png')
    print(f'Wrote {out}.xlsx and {out}_areas.png')

    if a.plots_dir:
        plot_dir = Path(a.plots_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)
        from w_seg_napari._phloem_distance import session_image

        for (tr, name), (session, labels, cell_group) in store.items():
            g = groups[(groups.treatment == tr) & (groups.image == name)]
            plot_image(name, session_image(session), labels, cell_group, g,
                       plot_dir / f'{tr}_{name}.png')  # fmt: skip


def plot_areas(groups, typical, a, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(groups.treatment))
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.6),
                             squeeze=False, sharex=True)  # fmt: skip
    top = float(groups.area_px.quantile(0.995))
    bins = np.linspace(0, top, 60)
    for ax, tr in zip(axes[0], names):
        ax.hist(groups.loc[groups.treatment == tr, 'area_px'].clip(upper=top),
                bins=bins, color='#999999')  # fmt: skip
        t = typical['all' if 'all' in typical else tr]
        ax.axvline(t, color='#d95f02', lw=1.5, label=f'one stoma {t:.0f}')
        ax.axvspan(a.expected_area * 0.4, a.expected_area * 2.5,
                   color='#1b9e77', alpha=0.08)  # fmt: skip
        ax.axvline(
            a.min_frac * t, color='k', ls=':', lw=1, label='fragment limit'
        )
        ax.set_title(tr, fontsize=10)
        ax.set_xlabel('group area (px$^2$)')
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel('groups')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_image(name, image, labels, cell_group, g, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    for cell, grp in cell_group.items():
        if cell < len(lut):
            lut[cell] = grp
    group_img = lut[labels]
    colors = plt.cm.tab20(np.arange(int(group_img.max()) + 1) % 20)
    colors[0] = (0, 0, 0, 0)
    overlay = colors[group_img]
    overlay[..., 3] = np.where(group_img > 0, 0.45, 0.0)
    h, w = labels.shape[:2]
    fig, ax = plt.subplots(figsize=(8, 8 * h / max(w, 1)))
    ax.imshow(image)
    ax.imshow(overlay)
    for _, r in g.iterrows():
        txt = str(int(r.n_stomata)) if r['flags'] != 'fragment' else 'frag'
        if r['flags'] == 'multiple':
            txt += '!'
        elif r['flags'] == 'large':
            txt += '?'
        ax.text(r.centroid_x, r.centroid_y, txt, color='white', fontsize=11,
                ha='center', va='center', weight='bold',
                bbox={'fc': 'k', 'alpha': 0.5, 'pad': 1, 'lw': 0})  # fmt: skip
    ax.set_title(f'{name}: {int(g.n_stomata.sum())} stomata in {len(g)} groups '
                 '(! = 2 or more, ? = large single, frag = fragment)', fontsize=8)  # fmt: skip
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    main()
