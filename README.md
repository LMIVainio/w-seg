# w-seg-napari

[![npe2](https://img.shields.io/badge/plugin-npe2-blue?link=https://napari.org/stable/plugins/index.html)](https://napari.org/stable/plugins/index.html)
[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-inverted-border-purple.json)](https://github.com/copier-org/copier)

A [napari](https://napari.org) plugin for segmenting and measuring cells in
plant tissue sections (developed on toluidine blue stained plastic sections of
aspen and *Arabidopsis*, and on DIC images of *Arabidopsis* leaf epidermis).

You open an image, a neural network predicts the cell walls, the cells are
cut out of that prediction, and the cells are measured: area, shape, cell wall
thickness and cell type. You can correct the result by hand and process whole
folders of images unattended.

<!-- TODO: add a screenshot or short GIF of the plugin on a section, e.g. docs/img/overview.png -->

----------------------------------

## What it does

| Step | What happens | Where |
| --- | --- | --- |
| 1. Predict | A W-net predicts the cell walls and how strongly neighbouring pixels belong to the same cell (affinities) | Tab 1 |
| 2. Superpixels | The prediction is cut into small regions (an over-segmentation) | Tab 1 |
| 3. GASP | The superpixels are merged into cells using the affinities | Tab 1 |
| 4. Correct | Merge, split, cut and delete cells; the plugin can flag the cells that are probably wrong | Tab 3 |
| 5. Measure | Cell geometry, cell wall thickness and (optionally) cell type, with a classifier | Tab 4 |
| 6. Batch | All of the above for a folder of images, with summary tables per group | Tab 5 |
| 7. Train | Make training data and train your own model and YOLO cell classifier on your images | Tab 6 |

The plugin appears in napari as **Plugins > W-Seg: Pipeline** and has six tabs:
`1. W-seg and GASP`, `2. ROI Selection`, `3. Curation`, `4. Cell Morphology`,
`5. Batch Mode` and `6. Train Model`.

Everything the plugin keeps for one image (the image, the predictions, the
cell labels, your corrections) is stored in one **session file**
(`<image>_session.h5`) that you can close and open again later.

## Installation

```bash
pip install w-seg-napari
```

If napari is not installed yet, install it together with Qt:

```bash
pip install "w-seg-napari[all]"
```

Then start napari (`napari` on the command line) and open **Plugins > W-Seg: Pipeline**.

A GPU is not required, but prediction is much faster with one. The plugin
uses CUDA if it is available (and Apple MPS on macOS), otherwise the CPU; the
device is shown under the model selection in tab 1.
<!-- TODO: state tested Python / OS / GPU combinations and the memory needed for a typical image size. -->

## Models

Three trained models are available from the model dropdown. A model that is
not on your computer yet is marked `[download]` and is downloaded (about 200 MB)
the first time you load it. Models are stored in `~/.wseg_models`.

| Model | Made for |
| --- | --- |
| Aspen shoot (Populus, ToBlu) | Toluidine blue stained sections of aspen shoots |
| Arabidopsis root (RuR + ToBlu) | Arabidopsis root sections, ruthenium red and toluidine blue |
| Arabidopsis leaf epidermis | DIC images of the leaf epidermis (pavement cells, stomata) |

Your own models can be added from a folder or a zip file. See
[the tutorial](docs/tutorial.md#1-inference-and-model-selection).

## Quick start

1. Open an image in napari (`File > Open File(s)...`).
2. Open **Plugins > W-Seg: Pipeline**, pick a model in tab 1 and press **Load / Reload Model**.
3. Press **Predict Matrix Output**, then **Generate Superpixels**, then **Run GASP Clustering**.
4. In tab 4 press **Measure Cell Walls & Morphology**.
5. Save your work with **Save Session** in tab 5, and export the table with **Export Data and Metadata** in tab 4.

The [tutorial](docs/tutorial.md) goes through each step, the settings, and
how to run a whole folder as a batch.

## Documentation

* [Tutorial](docs/tutorial.md): inference and model selection, superpixels,
  GASP, morphology, sessions, exporting data, batch processing.

## Command line scripts

The `scripts/` folder holds tools that work on the files the plugin writes.
Run any of them with `--help`.

| Script | Purpose |
| --- | --- |
| `phloem_distance.py` | Distance of every cell to the phloem pole, per image and group; compares with manual measurements |
| `stomata_count.py` | Counts stomata (also when one stoma is split into several cells) and the stomatal index |
| `error_model.py` | Trains the model that flags likely segmentation errors from your corrected sessions |
| `apply_class_layer.py` | Adds hand-corrected cell classes to the batch's morphology tables |
| `train_cell_classifier.py` | Trains the cell classifier from batch sessions, outside napari |
| `train_tissue_mask.py`, `make_tissue_mask.py`, `check_tissue_mask.py` | Tissue mask model: train it, put a crude mask into sessions to edit, see what it does on your images |
| `pack_model_zip.py` | Packs a trained model (and its YOLO classifier / tissue mask) into a zip you can install in tab 1 |
| `instance_f1.py` | How many cells did the tool get right: F1 at IoU 0.5 / 0.75 / 0.9 against your corrected labels |
| `check_overlap.py`, `data_stats.py`, `profile_model.py`, `check_model_in_plugin.py` | Diagnostics: overlap with the training data, image statistics of training folders, speed and memory of the model, end-to-end check of a model bundle |

## Citing

<!-- TODO: add the paper / preprint and the DOI of the release once they exist. -->

## Contributing

Contributions are very welcome. Tests can be run with [tox], please ensure
the coverage at least stays the same before you submit a pull request.

## License

Distributed under the terms of the [MIT] license,
"w-seg" is free and open source software.

## Issues

If you encounter any problems, please [file an issue] along with a detailed
description: the plugin version, your operating system, what you did and the
text of any error message.

[tox]: https://tox.wiki/en/latest/
[MIT]: https://opensource.org/licenses/MIT
[file an issue]: https://github.com/LMIVainio/w-seg/issues
