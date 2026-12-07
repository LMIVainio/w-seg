# w-seg-napari tutorial

This tutorial follows one image through the plugin, from the first prediction
to a table of measurements, and then shows how to do the same for a whole
folder. Each part names the buttons and options as they appear on screen.


Contents

0. [Before you start](#0-before-you-start)
1. [Inference and model selection](#1-inference-and-model-selection)
2. [Superpixels](#2-superpixels)
3. [GASP](#3-gasp)
4. [Morphology](#4-morphology)
5. [Saving and loading sessions](#5-saving-and-loading-sessions)
6. [Exporting data](#6-exporting-data)
7. [Batch processing and batch settings](#7-batch-processing-and-batch-settings)
8. [Command line scripts](#8-command-line-scripts)
9. [Troubleshooting](#9-troubleshooting)

----------------------------------

## 0. Before you start

**Start the plugin.** Open napari, then **Plugins > W-Seg: Pipeline**. The
plugin has six tabs:

| Tab | Contents |
| --- | --- |
| 1. W-seg and GASP | Model selection, prediction, superpixels, GASP |
| 2. ROI Selection | Cut out part of the image, or select cells along a line |
| 3. Curation | Fix cells by hand: merge, split, cut, delete; review flagged cells |
| 4. Cell Morphology | Measure cells and cell wall thickness; classify cell types; export |
| 5. Batch Mode | Process folders; open, correct and save sessions; summary tables |
| 6. Train Model | Make training data and train your own model |

![Tabs](/img/tabs.png)

**Images.** The plugin works on 2D images. In batch mode the accepted file
types are `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`, `.h5` and `.hdf5`. Open a
single image with `File > Open File(s)...`.

**The layer naming rules.** Each step reads layers made by the step before it,
and finds them by their names:

| Layer | Made by | Name |
| --- | --- | --- |
| Wall prediction | Prediction | `pred_<image>` |
| Affinities | Prediction | `aff_k<range>_<image>` (older models: `affH_`, `affV_`) |
| Geometry maps (models with a geometry head) | Prediction | `geo_skel_<image>`, `geo_dist_<image>` |
| Superpixels | Superpixels | `sp_<image>` |
| Cells | GASP | `gasp_cells_<image>` |

Do not rename these layers between steps. A layer you make yourself (for
example a wall mask you drew) can be used as the wall prediction too: see
[section 2](#2-superpixels).

**Long steps.** When you press a button that starts slow work (loading a model,
predicting, superpixels, GASP, measuring, training, saving), the button turns
dark and greyed out and shows what it is doing, for example `Measuring...`, and
the other run buttons are disabled until it is done. Everything is restored
when the step ends, or if it fails. On large images some steps take minutes;
the viewer's status bar and the progress bars show how far they are.

----------------------------------

## 1. Inference and model selection

Everything starts in tab **1. W-seg and GASP**.

### Choose and load a model

The **Model & Weights Selection** box has a dropdown with all models.

* Models you have installed are listed first. Released models that are not on
  your computer yet are marked **[download]**; they are downloaded (about
  200 MB) the first time you press **Load**, and then stored in
  `~/.wseg_models`.
* **Add model bundle folder...** adds a model that you trained yourself. A
  bundle is a folder with `model.keras` and `config.json`.
* **Install model zip...** installs a zip made by `scripts/pack_model_zip.py`
  (or downloaded from a release). A zip holds `model.keras`, `config.json` and,
  if the model has them, its paired YOLO cell classifier and its tissue mask
  model.
* **Load / Reload Model** loads the selected model. The line below the buttons
  shows the device (`CUDA`, `MPS` or `CPU`) and the active model. Press it
  again after you change the selection.

Which model to pick:

| Model | Use it for |
| --- | --- |
| Aspen shoot (Populus, ToBlu) | Toluidine blue stained sections of aspen shoots |
| Arabidopsis root (RuR + ToBlu) | Arabidopsis root sections |
| Arabidopsis leaf epidermis | DIC images of the leaf epidermis |

A model carries its own settings (`config.json`): the number and ranges of
affinities it predicts, whether it has a geometry head, and the YOLO cell
classifier and tissue mask that belong to it. You normally do not need to
change anything for these to work.

Aspen shoot model is trained on with large magnification (40x) and with Toluidine
blue stained sections. It might work with other Toluidine Blue sections as well-
Arabidopsis root model is trained with 20x magnification and with Toluidine blue
and Ruthenium red staining.
Arabidopsis leaf epidermis is trained on Differential interference contrast (DIC)
microscopy with x magnification
**TODO:** check DIC magnification

### Predict

1. Open your image so that it is a layer in napari.
2. In the **W-net** panel pick it in **Image Layer**.
3. Set **Patch Size** and **Stride**. The image is cut into square patches that
   are predicted one by one. The defaults are a patch of 256 and a stride of
   128, so neighbouring patches overlap by half. A smaller stride means more
   overlap (and more patches), so it is slower. A larger patch needs more
   memory.
4. Pick an **Execution Mode**:
   * **Live View** shows the prediction building up on the image while it runs
     (the default).
   * **Normal (Fast)** only shows the result at the end.
5. If the model comes with a tissue mask model, **Skip background (tissue
   mask)** is available and switched on. The tissue is found on the whole
   image first (shown as a `tissue_mask` layer) and patches outside it are
   not predicted, which is faster and avoids false cells in empty areas.
   **Convex** uses the convex hull of each piece of tissue, so a thin edge of
   the tissue is not cut off.
6. Press **Predict Matrix Output**. **Cancel** stops it.

When it finishes you have the wall prediction `pred_<image>` (bright = cell
wall) and the affinity layers `aff_k..._<image>`. Models with a geometry head
also add `geo_skel_<image>` and `geo_dist_<image>`.

![Original image and predicted layer side by side](/img/pred.png)

**Check the prediction before you continue.** Walls should be continuous and
should close the cells. Gaps in the walls lead to merged cells; extra wall
fragments inside cells lead to split cells. If the whole prediction looks
wrong, try another model before changing any settings.

----------------------------------

## 2. Superpixels

The cells are not cut out of the prediction in one step. First the image is
divided into many small regions, the **superpixels**, that should not cross
a wall. In the next step ([GASP](#3-gasp)) those are merged into cells. It is
therefore fine, and wanted, that superpixels are smaller than the cells: too
small is repaired by GASP, a superpixel that crosses a wall is not.

The **Superpixel & Seed Generation** panel in tab 1 makes them.

1. Pick an **Algorithm**.
2. Pick the **Semantic / Pred Layer**. Any image layer can be used, for example
   a wall mask you drew yourself. The predictions (`pred_...`) are listed first,
   and a new prediction is selected automatically when it appears.
3. Set the parameters (see below) and press **Generate Superpixels**.

The result is the labels layer `sp_<image>`. Each colour is one superpixel.
Look at it zoomed in: walls should separate the superpixels, and the cells
should be covered by several superpixels each.

### Algorithms

| Algorithm | Uses | Notes |
| --- | --- | --- |
| Distance Watershed | Wall prediction only | The simplest option and needs nothing but the wall prediction. Seeds are the peaks of the distance from the walls. |
| Local Affinity Watershed | Affinities | Has its own seed distance, peak height and affinity threshold settings. |
| Felzenszwalb Superpixels | Affinities | Graph-based over-segmentation. |
| Seeded Mutex Watershed (elf) | Affinities (and a signal layer) | |
| Mutex Watershed (elf) | Affinities (and a signal layer) | |
| Seeded EDT Watershed (any seed layer) | Wall prediction and seeds | **Seeds from** a seed layer (a skeleton or distance map such as `geo_skel_`, `geo_dist_`, or a Labels layer you made), or one of the ridge options (convergence, Sato filter, or both), which are built from the `geo_dist_` and `geo_dir_` layers of a model with a geometry head. |

For most models Seeded EDT Watershed or Distance Watershed - Local affinity Watershed can work on some cases, Mutex and Felzenszwalb
are recommended only for cases where the output data is specifically trained for these algorithms.

The algorithms that use affinities enable **Affinities of** (which prediction)
and **Affinity Smoothing (Sigma)**.

### Common settings

* **Pre-Smoothing (Sigma)** (default 1.0): blur applied to the wall prediction
  before segmenting, to reduce noise.
* **Mask Threshold** (default 0.35): pixels of the wall prediction at or above
  this value count as wall, the rest is cell interior.
* **Min Superpixel Size** (default 15): regions smaller than this many pixels
  are removed.

Each algorithm has its own settings (peak distance, compactness, affinity
threshold and so on) in the section that appears when you select it. Hover
over a setting for a tooltip where there is one.

### Tuning

* Superpixels that cross a wall: lower **Mask Threshold** (more of the
  prediction counts as wall) or lower **Min Peak Distance** (more seeds).
* Far too many tiny superpixels: raise **Min Superpixel Size** or
  **Pre-Smoothing (Sigma)**.
* Cells with no superpixel: for the seeded EDT watershed, switch on
  **Label cells without a seed**.

**Seed layer for the seeded EDT watershed.** The entries called "every image"
use the map of whichever image is being processed. Choose those when you set up
a batch, because a layer that belongs to one image cannot be used for the
others.

----------------------------------

## 3. GASP

GASP (generalised agglomerative clustering of signed graphs) merges the
superpixels into cells. It looks at the affinities across the border of two
neighbouring superpixels: where they say "same cell" the superpixels are merged,
where they say "different cell" they stay apart.

In the **GASP** panel:

1. **Affinities of**: the prediction whose affinities are used.
2. **Ranges used**: **All ranges** (default), **Shortest range only** or
   **Longest range only**. Use it to test what the long-range affinities add.
3. **Superpixel Layer**: the `sp_<image>` layer from the previous step.
4. **Linkage Type**: how the affinities between two groups of superpixels are
   combined: `average` (default), `single_linkage`, `complete_linkage`, `sum`
   or `abs_max`.
5. **Beta** (default 0.90): the bias towards merging or not merging the
   superpixels. The lower the value, the more the superpixels are merged.
   Beta of 1 will keep superpixels as they are.
6. **K Offset (old models)**: only for old models with `affH_` / `affV_`
   layers. Newer models store their offsets with the layers.
7. Press **Run GASP Clustering**.

The result is the labels layer `gasp_cells_<image>`, and the superpixel layer
is hidden. Check it against the image:

* **Two cells joined into one** (under-segmentation) or **one cell cut into
  pieces** (over-segmentation): change **Beta** in small steps (for example
  0.05) and run again. Higher beta gives larger superpixels.
* A mistake that comes back for the same cells whatever you set: go back to
  the superpixels. GASP cannot split a superpixel, so a superpixel that crosses
  a wall always ends up inside one cell.

Remaining mistakes are fixed by hand in tab **3. Curation**: merge cells, split
a cell, cut a cell along a line, delete cells. The batch tab can also flag the
cells that are probably wrong
([section 7](#7-batch-processing-and-batch-settings)). Further tools in the
same tab grow or shrink all the cells by a number of pixels (**Inflate / erode
labels**), merge touching cells by border length, and remove unconnected noise.

![GASP labels overlayed on top of the original image](/img/gasp.png)

----------------------------------

## 4. Morphology

Tab **4. Cell Morphology** measures every cell of a labels layer. There are two
boxes: **1. Cell Morphology & CW Thickness** and **2. Cell Classification &
Contact Topology**.

### Measure

**Layer Selection**

* **Labels Layer**: the cells to measure, usually `gasp_cells_<image>` or your
  corrected version of it.
* **Signal Layer**: the layer the cell wall thickness is read from, usually
  the wall prediction `pred_<image>`. **Invert Signal Intensity** is on by
  default; If you are using predicted layer (pred_your image name) turn
  Invert Signal Intensity **OFF**. Higher pixels values are interpreted as
  cell wall in ray casting. To check from where the cell wall rays are
  sampled you can activate **Show processed Signal Image** to make sure.
  You can use **Label Inspection Tools** to visualize rays and cell neighbours
  to fine tune Sampling Parameters

**Sampling Parameters**

* **Pixel Spacing (um/px)**: the size of one pixel. Wall thickness and other
  lengths are reported in micrometres only if this is right. The default of 1.0
  gives pixels.
* The wall thickness is measured along rays that start at the outline of every
  cell and go outwards through the wall. The width of the wall along each ray is
  the thickness at that point. The settings control the rays:
  **Max Search Radius (px)** and **Min Search Radius (px)** limit how far a ray
  looks (the length is a fraction, **Ray search scale**, of the cell radius,
  kept between the two limits), **Ray Sampling step** and **Max Ray samples**
  set how many rays are used, **Threshold Offset** sets where the edge of the
  wall is on the signal, and **Parallel Threads** the number of CPU threads.
* **Label Expansion (px)** (default 4) grows the cells so that they reach the
  walls between them, and **Lumen Erosion (px)** (default 4) shrinks the
  cell interior that is excluded from the wall signal.
* **Clear Border Cells** removes the cells that touch the edge of the image.
* **Show processed Signal Image** adds the processed signal as a layer so you
  can check what the measurement sees.
* **Use Radial Symmetry and center point**: adds measurements relative to a
  centre (for organs with a radial layout). Press **Manually Set Center Point** and
  click the centre of the organ.
* **Add segmentation-error features (err_* columns)** adds the measurements
  that the error model uses, which can also help the cell classifier.

**YOLO Parameters.** **Use YOLO Classifier** names every cell with a tissue
type from a YOLO model. The classifier comes with the model you loaded in
tab 1 (shown under **Paired YOLO weights**); **RGB image for YOLO** is the
image it looks at.

Press **Measure Cell Walls & Morphology**. A progress bar runs; **Cancel
Measurement** stops it.

### What you get

A table with one row per cell. The columns include `label_id`, position and
shape of the cell, the wall thickness (`mean_`, `median_`, `std_`, `min_` and
`max_wall_thickness`), and, with YOLO on, `yolo_pred_tissue` (the tissue type,
for example `07_periderm`) and `yolo_pred_confidence`.

**Feature Visualization** colours the cells by one measurement
(**Feature to Visualize**, **Colormap**, **Visualize Feature Map**).
**Label Inspection Tools** draws the sampling rays (**Draw Sampling Rays**) or
the neighbours (**Draw Neighbours**) of selected cells, which is the way to see
why a measurement looks odd.

### Classify cells

The second box assigns every cell to a class from its measurements and its
neighbours:

1. **Create/Reset Manual Class Layer** makes a labels layer of the cells. Paint
   the class number over a few cells of each class. This is your training
   data. The class numbers and what they mean are up to you.
2. **Train Classifier** trains on your painted cells. **Save Model** and
   **Load Model** keep it.
3. **Predict Cell Classes** classifies all cells. They are added to the table
   as `predicted_class`.

Classes you paint can also be reused: see **Copy classes** and **Train on
layer** in the same box.

----------------------------------

## 5. Saving and loading sessions

A **session** is one file that holds everything for one image:

```
<folder>/wseg_batch/<image>_session.h5
```

It stores the image, the predictions, the superpixel and GASP labels, your
**corrected labels**, and any other layers you chose to keep (class layers,
shape layers, ...). The batch run creates the sessions, and you can also make
one by hand from an image you worked on in napari.

The session controls are in tab **5. Batch Mode**, in the box **Sessions
(open, correct, save)**.

| Button | What it does |
| --- | --- |
| **Open Session...** | Opens a `*_session.h5` file: image, predictions, labels and an editable copy of the labels. Older "Export Napari Layers" files open too (layers only). |
| **Save Session** | Saves the corrected labels and the extra layers you ticked into the open session. |
| **Save session as...** | Saves a copy under a new name or in another folder (the image and predictions are copied along). The viewer continues with the new file. |
| **Close and save Session** | Saves and closes all layers. Nothing is closed if saving fails. |
| **< Previous / Next >** | Opens the previous or next session of the same folder (alphabetical). With **Save the open session first** ticked, the open one is saved first. |

Choose what is saved:

* **Corrected labels**: the labels layer that is stored as your corrected
  cells. The original batch labels stay in the file next to it.
* **Image (new session)**: only needed for a session made by hand, without a
  batch run behind it. It is the image layer saved as the session image, so
  that the batch can open the session later.
* **Also keep these layers**: tick any other layers to store (Image, Labels and
  Shapes layers are supported).

The usual correcting loop is therefore:

1. Run a batch ([section 7](#7-batch-processing-and-batch-settings)).
2. **Open Session...**, correct the cells in tab 3, and **Save Session**.
3. **Next >** to the next image, repeat.
4. Rerun the measurement stage of the batch with **Input: Sessions** and
   **Labels Input: Corrected labels (saved sessions)**, so that the table is made from
   your corrected cells.

Corrected sessions are also what the error model and the cell classifier are
trained on (`scripts/error_model.py`, `scripts/train_cell_classifier.py`).
Only save sessions you have really gone through: an image you did not review
teaches the error model that every cell is fine.

----------------------------------

## 6. Exporting data

**Table of one image.** In tab 4, box **2. Cell Classification & Contact
Topology**, the part **3. Export & Analytics** has:

* **Annotation/Class Layer**: the Labels layer with your class numbers (your
  painted or predicted classes). **🔄** refreshes the list.
* **Export Data and Metadata**: saves the measurements of all cells as an Excel
  file (`.xlsx`) or as a CSV file with the settings as a header ("CSV File with
  Header Meta"). The settings used (pixel spacing and the other parameters)
  travel with the numbers, so they can be reproduced later. The button is
  enabled once a measurement exists.
* **Export Layers as TIFF**: saves all image and labels layers in the viewer
  to a folder as TIFF files. This is for using the cells in other software. To
  keep a working state you can reopen in the plugin, use a session
  ([section 5](#5-saving-and-loading-sessions)), not TIFF files.

**Tables of many images.** The batch run writes `<image>_morphology.csv` for
every image (stage 6, **Export Morphology Table (.csv)**) in the results
folder, and, if you leave **Make the summary tables after the run** ticked,
three tables in a summary folder:

| File | Contents |
| --- | --- |
| `cells_all.csv` | Every cell of every image in one table |
| `per_image_summary.csv` | One row per image: mean, median, SD and quartiles of every measurement, shares of the cell types, cell density |
| `per_group_summary.csv` | One row per folder (group) and measurement |

`summary_info.json` records how the summary was made. **Make summary now**
rebuilds the tables from the tables that are already there. The folder is set
with **Summary folder...**; by default it is `summary` inside the results
folder, or `wseg_summary` next to the image folders if there are several.

A group is a folder in the batch list. If your two genotypes or treatments are
in separate folders, the per-group table compares them directly. Rename a
group with **Group name...**.

Further analysis (phloem distance, stomata counts) is done with the scripts in
[section 8](#8-command-line-scripts) on these tables.

----------------------------------

## 7. Batch processing and batch settings

Tab **5. Batch Mode** runs the whole pipeline on a folder (or several), writes a
session and a table for every image, and makes the summary tables. It uses the
model loaded in tab 1 and the settings of the tabs 1 and 4 at the moment you
press **Start**. So **set up one image first** in the normal way, check that
the superpixel, GASP and morphology settings give good cells, and only then run
the batch.

### Set up

**1. Choose the data.** Under **Target Directory**:

* **Select Folder...** chooses the image folder. **Add folder...** adds more
  folders to the list, and **Remove** takes one out. All folders in the list
  are processed with the same settings.
* Each folder is a **group** in the summary tables. Use one folder per line,
  genotype or treatment. **Group name...** changes the name used in the
  tables (default: the folder name).
* **Input** is **Image files** (default) or **Sessions (*_session.h5)**. With
  sessions, the image is taken from the session, so the original files are not
  needed. Use sessions to remeasure corrected cells or to try other settings
  on images that are already predicted.
* The label under the list tells you how many compatible files were found and
  where the results will be written: a folder called `wseg_batch` inside each
  image folder.

**2. Check the active models.** The box **Active Pipeline Models &
Configurations** shows the model, superpixel, GASP and morphology settings that
will be used. If one is wrong, change it in tab 1 or tab 4 and come back.

**3. Choose the stages** (**Execution Stages**):

| Stage | What it does |
| --- | --- |
| 1. Run Model Prediction (walls + affinities) | Needs a loaded model |
| 2. Run Superpixel Segmentation | Uses the algorithm and settings of tab 1 |
| 3. Run GASP Graph Partitioning | Uses the GASP settings of tab 1 |
| 4. Run Morphology & Cell Wall Measurements | Uses the settings of tab 4; **Labels Input** chooses which cells to measure (GASP labels, superpixel labels, or **Corrected labels (saved sessions)**) and **Signal Input** the wall signal (**Wall prediction** or **Raw image (gray)**) |
| 5. Run Cell Classification | Uses the cell classifier of tab 4 |
| Flag likely segmentation errors | Adds `p_error` and `error_type` columns and an `error_<image>` layer; needs an error model (**Error model...**), and a built-in one is used if there is one. **Fix flagged cells** (Off, Merge fragments, Delete not-a-cell, Merge and delete) fixes the cells the model is sure about (`if p >=` the value you set). Too large (merged) cells are left alone, and every change is written to `<image>_cleanup.csv` |
| 6. Export Morphology Table (.csv) | Writes `<image>_morphology.csv` |

**4. Initial processing and settings.** The **Settings** and **Initial
processing** boxes control how images are handled before the stages:

* **Crop to saved regions**: cut each image to the rectangle saved for it, so
  only that part is predicted, segmented and measured. Set the rectangles with
  **Select regions...** (draw a region on each image; saved in `batch_rois.json`
  in the results folder). **Suggest regions from tissue mask** proposes a
  rectangle around the tissue of every image and opens them for review; the
  dropdown next to it decides what to do when an image has several separate
  pieces of tissue (one rectangle around all of them, or around the biggest
  only).
* **Remove cells touching the image border**: right after GASP, cells cut by
  the edge of the image (or region) are removed, so they are not measured. What
  was removed is listed in `<image>_cleanup.csv`.
* **Skip background tiles (tissue mask)** and **Remove cells outside the tissue
  (tissue mask)**: need a model with a tissue mask. The first skips empty tiles
  in the prediction (faster); the second removes cells that are mostly outside
  the tissue after GASP, such as a peeling layer or debris.
* **Skip images that are already processed**: lets you stop and continue a large
  batch later. An image is skipped if its session and table already hold the
  selected stages. **Switch this off after you change the model or any setting,**
  otherwise the old results are kept.
* **Keep corrected labels (never replace them)** (on by default): a session
  that holds your corrected labels keeps them, whichever stages run. New
  labels are computed next to them.
* **Show results in the viewer while processing** adds each image's layers to
  napari; off is faster and uses less memory (results are written to disk
  either way). **Keep only the latest image in the viewer** replaces the
  previous image's layers.

**5. Save and reuse the settings.**

* **Save the settings (batch_settings.json) with the results, before
  processing** (on by default): the settings are written first, so every
  results folder says how it was made. An older file that differs is kept as
  `batch_settings_<date>.json`.
* **Use the saved settings of the results folder, if it has them**: continue a
  batch with exactly the settings of the earlier run (the tabs for superpixels,
  GASP and morphology, patch size, stages). The loaded model and the cell
  classifier stay as they are.
* **Load settings file...** uses any settings file; **Clear** goes back to the
  current tabs.

### Run

1. Press **Start Batch Processing**. The progress bar and the line above it
   show the image being processed. **Cancel** stops the run; the current step finishes first.
2. When it finishes, the summary tables are written if that is ticked
   (see [section 6](#6-exporting-data)).
3. Open the results with **Open Session...** to check and correct them
   ([section 5](#5-saving-and-loading-sessions)).

### A typical setup

For two genotypes, with checking and correcting:

1. Put the images of each genotype in their own folder.
2. In the normal tabs, load the model and settle the settings on one image.
3. Tab 5: select the first folder, **Add folder...** for the second, check the
   group names.
4. Tick stages 1 to 4 and 6; leave **Skip images that are already processed**
   on. Optionally tick **Remove cells touching the image border** and the
   tissue mask options if your model has them.
5. **Start Batch Processing**.
6. Go through the sessions with **Open Session...** and **Next >**. Correct
   and **Save Session**.
7. Run again with **Input: Sessions**, **Labels Input: Corrected labels** and only
   stages 4 and 6 (and 5 if you classify). Switch **Skip images that are
   already processed** off.
8. Use `per_group_summary.csv` or the scripts in the next section.

![Batch tab example](/img/batch_tab.png)
![Batch tab example for settings](/img/batch_settings.png)

----------------------------------

## 8. Command line scripts

These work on the files the plugin writes. Each has `--help`.

* **Phloem distance** (distance of every cell to the phloem pole), per image and
  group, with a comparison against manual measurements:

  ```bash
  python scripts/phloem_distance.py wseg_batch/ --phloem-class 3 --xylem-class 4 \
      --pixel-size 0.5 --out phloem
  ```

  Run it with `--list-classes` first to see the class names in your tables.
  If the poles are wrong for a few images, draw them by hand: put a line on a
  Shapes layer called `phloem_line` in the session and save the session.
* **Stomata count**: `scripts/stomata_count.py` groups the stomatal cells and
  counts the stomata by area, so a stoma that was cut into several cells is
  counted once and a pair of stomata that was merged is counted twice. Use
  `--count-class NAME=CLASS` to also count other classes, for example
  `--count-class pavement=3`.
* **Error model**: `scripts/error_model.py SESSIONS --out error_model.joblib`,
  then select the file under **Error model...** in the batch tab.
* **Cell classifier from sessions**:
  `scripts/train_cell_classifier.py SESSIONS --out cell_classifier.joblib`.
* **How good is the segmentation?** `scripts/instance_f1.py` compares the
  batch labels with your corrected labels (F1 at IoU 0.5, 0.75, 0.9).

----------------------------------

## 9. Troubleshooting

* **The model dropdown shows `[download]` and nothing happens.** The first load
  downloads about 200 MB; check the status line and your connection. A model
  can also be installed from a zip with **Install model zip...**.
* **The superpixel tool does not list my layer.** Only image layers are listed
  under **Semantic / Pred Layer**. A Labels layer must first be converted to an
  image layer (right-click the layer in napari).
* **"Seed layer" complains that there is no `geo_skel_` layer.** The skeleton
  and ridge seeds need a model with a geometry head. Pick a different seed, or use another
  algorithm (Distance Watershed needs only the wall prediction).
* **An error about a classifier or error model that cannot be loaded.** The
  file was written with a different scikit-learn version. Retrain it with the
  version you use now.
* **A batch skips images and nothing changes.** **Skip images that are already
  processed** is on and the earlier results are kept. Switch it off.
* **The table has `NaN` wall thickness for some cells.** No wall was found along
  any ray. Check the signal layer, **Invert Signal Intensity**, and the search
  radii, with **Draw Sampling Rays**.
* **Out of memory when predicting.** Lower **Patch Size**, or use the tissue
  mask so fewer patches are predicted.

Still stuck? [Open an issue](https://github.com/LMIVainio/w-seg/issues) with
the plugin version, your operating system, the steps you took and the error
text.
