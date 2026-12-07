# Video tutorial scripts (draft)

Three short videos. Each section lists what is on screen, what to say, and
what to click. Button and box names are taken from the plugin UI; anything
marked **TODO** I could not verify and needs a check while recording.

Suggested length: video 1 about 10 min, video 2 about 6 min, video 3 about
12 min. Record at 1920x1080, napari window maximized, plugin docked on the
right. Zoom into the dock widget when showing small settings.

Before recording, prepare:

- `src/w_seg_napari/example_data/arabidopsis_root.jpg` and
  `arabidopsis_root_classifier.joblib` (see the README in that folder).
- A folder of 3-5 images for video 2 and a settings file
  (`batch_settings.json`) from an earlier run.
- Training data and a validation folder for video 3, small enough that
  training finishes in a minute or two (or a pre-recorded speed-up).

---

## Video 1: First look, inference, morphology and classification

**Goal:** a new user opens the plugin, infers one image with different
settings, measures morphology and classifies cells.

### 1.1 Intro (0:00)

- Screen: napari with the plugin closed.
- Say: "This plugin segments plant cells from cell wall images. We will open
  an example, predict walls, build cells, measure them and classify them."

### 1.2 Open the plugin and the example data (0:30)

- Plugin menu: *Plugins > w-seg-napari*. Show the six tabs:
  1. W-seg and GASP, 2. ROI Selection, 3. Curation, 4. Cell Morphology,
  5. Batch Mode, 6. Train Model.
- On tab 1 click **Open example image (Arabidopsis root)** in the
  *Example data* box. (Alternative: *File > Open Sample > w-seg-napari >
  Arabidopsis root cross section (example)*, which only opens the image.)
- A question appears: load the example classifier too?
  - Say: "If you are testing your own classifier, answer **No** so it is not
    overwritten. We answer **Yes**."
  - Mention the caveat shown in the dialog: the example classifier was saved
    with a certain scikit-learn version. A different installed version can
    make loading fail or give different results. If it fails, the plugin
    says so, and you can train your own classifier (see tab 4).
- Show that the image is now the selected *Image Layer* in tab 1.

### 1.3 Select a model (1:30)

- *Model & Weights Selection*: **Add model bundle folder...** or **Install
  model zip...**, choose the model, then **Load / Reload Model**.
- The example hint in the dialog suggests a model for this image
  ("Arabidopsis root (RuR + ToBlu)").
- **TODO** confirm the name of the model bundle shipped for the example.
- Say that the button shows a busy state while loading.

### 1.4 Predict, first run (2:30)

- Settings: *Patch Size*, *Stride*, *Execution Mode* (Normal (Fast) or Live
  View), *Skip background (tissue mask)* with *Convex*.
- Click **Predict Matrix Output**. Show the new layers (`pred_...`,
  `aff_k...`).
- Say what each is: `pred_` is the cell wall prediction; `aff_` layers are
  affinity channels used later by GASP.

### 1.5 Predict again with different settings (4:00)

Do three quick runs and compare in napari (toggle layer visibility):

| Run | Change | What to point out |
| --- | --- | --- |
| A | Defaults | baseline |
| B | Smaller *Stride* (more overlap) | smoother, fewer seams, slower |
| C | *Live View* | prediction appears patch by patch; good for checking a model quickly |
| D | *Skip background* on | faster on images with empty areas |

- **TODO** check on the example image that A to D actually show a visible
  difference; if not, swap in a larger image for this part.

### 1.6 Superpixels and GASP (6:00)

- *Superpixels* box: *Semantic / Pred Layer* picks the new `pred_` layer
  automatically; any image layer can be used.
- Run superpixels, then GASP, and show the resulting `gasp_cells_...`
  labels layer.
- Keep this part short; the details are in the written tutorial.

### 1.7 Morphology, two ways (7:00)

Tab 4, *Layer Selection*: *Labels Layer* = the GASP cells.

1. **Signal Layer = the predicted cell walls (`pred_...`).**
   Click **Measure Cell Walls & Morphology**.
   Say: "The prediction is clean and has the same contrast everywhere, so
   wall thickness and intensity are consistent."
2. **Signal Layer = the RGB image.**
   Measure again.
   Say: "Now the wall signal comes from the real image, so intensities
   reflect the staining."
   Mention *Invert Signal Intensity* if the walls are dark on a light
   background.
- Show *Feature Visualization*: pick a feature, **Visualize Feature Map**.
- **TODO** decide which of the two the example classifier expects (it was
  trained on one of them) and say it in the video.

### 1.8 Classify cells (9:00)

- *Classifier Selection*: the example classifier is already loaded if we
  answered Yes. If not, **Load Model**.
- Click **Predict Cell Classes**. Show the class layer.
- Briefly show *1. Interactive Annotation* and **Train Classifier** for
  readers who want their own.
- Show *3. Export & Analytics* **Export Data and Metadata**.

### 1.9 Outro (9:45)

- Point to video 2 (batch) and the written tutorial.

---

## Video 2: Batch processing with the settings of an earlier run

**Goal:** process a folder using the exact settings of an earlier run.

### 2.1 Why (0:00)

- Say: "Once a result looks right you want the same settings for the whole
  experiment. The plugin saves them with the results."

### 2.2 Show where the settings come from (0:30)

- Open a finished results folder in a file browser: show `wseg_batch/`,
  `<image>_session.h5`, `<image>_morphology.csv`, `batch_settings.json`.
- Say that `batch_settings.json` holds the Superpixel, GASP and Morphology
  settings, patch size and stages. The loaded model and the cell classifier
  are **not** in it.

### 2.3 Set up the new batch (1:30)

Tab 5:

1. *Target Directory*: **Select Folder...** (or **Add folder...** for several
   groups; **Group name...** names them).
2. Load the model and the cell classifier in tabs 1 and 4 first. Show the
   *Active Pipeline Models & Configurations* box to confirm.
3. *Run Control*, settings area, two ways:
   - Tick **Use the saved settings of the results folder, if it has them**
     (continue an earlier run in the same folder), or
   - **Load settings file...** and pick the `batch_settings.json` of the
     earlier run (use **Clear** to drop it again).
4. Show that the *Execution Stages* checkboxes and the other settings now
   match the file.
5. Keep **Save the settings (...) with the results, before processing**
   ticked. Mention that an older, different file is kept as
   `batch_settings_<date>.json`.

### 2.4 Options worth showing (3:00)

- *Skip finished images* and *Keep corrected labels* (resume safely).
- *Crop to saved regions* and **Suggest regions from tissue mask**.
- *Remove cells touching the image border*.
- **TODO** use the exact checkbox texts from the UI when recording.

### 2.5 Run (4:00)

- **Start Batch Processing**. Show the busy state, the progress, and that
  other tabs are locked while it runs. **Cancel** stops it.
- Optionally tick **Make the summary tables after the run**.

### 2.6 Check and correct (5:00)

- *Sessions*: **Open Session...**, correct labels, **Save Session**, then
  **Next >**. Mention **Close and save Session**.

---

## Video 3: Training models (W-net and YOLO classifier)

### 3.1 Overview (0:00)

- Two things can be trained: the **W-net** (wall prediction) and the **YOLO**
  cell classifier. Both are on tab 6, *Train Model*.

### 3.2 Create training data (0:30)

Tab 6, training data box (*Signal image*, *Semantic (wall)*, *Labels*):

1. Draw or load a labels layer with the cells in napari.
2. Choose the *Signal image*. If the labels contain the wall, set **Wall =
   label value** (for example 1) so the wall comes from the labels; then
   *Semantic (wall)* is not needed.
3. **Remove label values** drops values you do not want as cells.
4. **Thin the wall to a 1-pixel skeleton** is optional; not needed for batch
   data.
5. **Save 5-channel training tif...**
6. Alternative: **From batch session files** with a *Wall threshold* mode,
   *Only sessions with corrected labels*, *Validation share*.
- Tip: the plain Distance Watershed in the superpixel box works with only the
  wall layer, which helps while labelling.

### 3.3 Train the W-net (3:00)

- *Training data* and *Validation data* folders, *Start from* (a base model
  to fine-tune, or from scratch), *Add geometry head*, *Model name*,
  *Output folder*.
- Basic settings: *Training steps*, *Batch size* (or auto), *Gradient
  accumulation*, mixed precision, *Image augmentation*, *Evaluate every
  (steps)*.
- **Start training**; show the status and the log (*Show training log*).
  **Stop (keeps best model)** ends early.
- Advanced settings, use the tooltips on screen:
  - *Tversky alpha (false walls)* and *Tversky beta (missed walls)*:
    defaults 0.3 and 0.7. Beta larger than alpha favours finding walls and
    tends to give thicker walls. For thin walls try 0.5 and 0.5 when
    fine-tuning.
  - *Wall weight sigma (px)*: default 5. Controls how far from a wall the
    extra weight reaches.
  - **TODO** show a before/after example of fine-tuning with 0.5/0.5 once
    you have run it; do not promise the result before testing.
- After training, show how the new model appears in tab 1 (bundle folder)
  and use it in **Load / Reload Model**.

### 3.4 Train the YOLO classifier (8:00)

- *Samples*: **Add this image as a sample** (*RGB image*, *Cell labels*,
  *Class layer*) or **Add from session files...** (with *Only sessions with
  corrected labels*). **Remove selected** removes a sample.
- Define *Classes* (names are stored in the model).
- Settings: *Start from*, *Epochs*, *Validation share*, *Attach to model*
  (pairs the classifier with a W-net model), *New model name*.
- *Advanced: crop and training settings*: context factor, crop sizes, crop
  resolution, batch size, early-stop patience.
- **Build crops and train**; **Stop (keeps best classifier)**.
- Then, in tab 4, tick **Use YOLO Classifier** in the morphology widget and
  show the *Paired YOLO weights* label.

### 3.5 Outro (11:30)

- Remind: fine-tune from an existing model rather than starting from scratch
  when you have few labels.

---

## Recording checklist

- Restart napari between videos so the layer list is clean.
- Make sure no personal paths show in file dialogs.
- Record the example data flow on a machine with the same scikit-learn
  version as the example classifier, and once with a different one to show
  the warning.
- After recording, add the chapter times above to the video description.
