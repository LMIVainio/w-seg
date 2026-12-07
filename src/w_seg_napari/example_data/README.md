# Example data

Files that the plugin opens from **Example data** in tab 1 and from
*File > Open Sample > w-seg-napari*:

| File | What it is |
| --- | --- |
| `arabidopsis_root.jpg` | An *Arabidopsis* root cross section (RGB), for the Arabidopsis root model |
| `arabidopsis_root_classifier.joblib` | A cell classifier trained on that kind of image |

The file names do not have to match exactly: the plugin takes
`arabidopsis_root.*` if it exists, otherwise the first image in this folder, and
the first `*.joblib` file. A scikit-learn model can only be read by the
scikit-learn version that saved it, so the example classifier may not load with
another version: train your own in tab 4 in that case.
