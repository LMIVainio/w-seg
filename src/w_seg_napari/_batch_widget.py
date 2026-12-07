import shutil
import threading
from pathlib import Path

import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from w_seg_napari import _batch_summary as bsum
from w_seg_napari import _session_io as sio
from w_seg_napari._batch_io import (
    find_session_dir,
    list_input_files,
    list_session_names,
    output_dir,
)
from w_seg_napari._batch_pipeline import is_done, run_batch_many
from w_seg_napari._batch_roi_selector import RegionSelectorWidget
from w_seg_napari._batch_rois import load_rois
from w_seg_napari._batch_settings import (
    FILENAME as SETTINGS_FILENAME,
)
from w_seg_napari._batch_settings import (
    apply_loaded,
    describe,
    load_settings,
    model_differences,
    settings_document,
)
from w_seg_napari._busy import busy, busy_handler, clear_busy, set_busy
from w_seg_napari._session_io import CORRECTED, has_dataset


class BatchTabWidget(QWidget):
    """Batch tab: runs the pipeline of tabs 1 and 4 on every image of a folder.

    The batch runs in a background thread, so napari stays responsive. While it
    runs, the other tabs are locked (their settings were copied when the batch
    started) and this tab shows a progress bar and a cancel button.
    """

    def __init__(self, parent_widget, parent=None):
        super().__init__(parent)
        self.main_widget = parent_widget  # the WSegMasterWidget
        self.selected_dir = ''
        self.files = []
        self.folders = []  # [{'path': str, 'group': str}], all are run
        self.total_files = 0
        self.summary_dir = None
        self.worker = None
        self.cancel_event = threading.Event()
        self.failed = []
        self.notes = []
        self.n_skipped = 0
        self._rendered = []  # layers the batch added for the last image
        self.settings_file = None  # a settings file chosen with "Load..."
        self.session = None  # {'path': Path | None, 'base': str} once opened

        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(12)

        # --- Section 1: folder --------------------------------------------
        group_io = QGroupBox('Target Directory')
        io_layout = QVBoxLayout()

        dir_btn_layout = QHBoxLayout()
        self.btn_select_dir = QPushButton('Select Folder...')
        self.btn_select_dir.clicked.connect(self._select_folder)
        self.lbl_selected_dir = QLabel('No folder selected.')
        self.lbl_selected_dir.setStyleSheet('color: gray; font-style: italic;')
        self.lbl_selected_dir.setWordWrap(True)
        dir_btn_layout.addWidget(self.btn_select_dir)
        dir_btn_layout.addWidget(self.lbl_selected_dir, stretch=1)

        self.list_folders = QListWidget()
        self.list_folders.setMaximumHeight(90)
        self.list_folders.setToolTip(
            'All folders in this list are processed with the same settings '
            'when you press Start. A folder is a group (line or treatment) in '
            'the summary tables. Click one to see its files and set its '
            'regions.'
        )
        self.list_folders.currentRowChanged.connect(self._on_folder_row)
        folder_btns = QHBoxLayout()
        self.btn_add_dir = QPushButton('Add folder...')
        self.btn_add_dir.clicked.connect(self._add_folder)
        self.btn_remove_dir = QPushButton('Remove')
        self.btn_remove_dir.clicked.connect(self._remove_folder)
        self.btn_rename_group = QPushButton('Group name...')
        self.btn_rename_group.setToolTip(
            'The name of the selected folder in the summary tables '
            '(default: the folder name), e.g. the line or the treatment.'
        )
        self.btn_rename_group.clicked.connect(self._rename_group)
        for b in (
            self.btn_add_dir,
            self.btn_remove_dir,
            self.btn_rename_group,
        ):
            folder_btns.addWidget(b)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel('Input:'))
        self.combo_input = QComboBox()
        self.combo_input.addItem('Image files', 'images')
        self.combo_input.addItem('Sessions (*_session.h5)', 'sessions')
        self.combo_input.setToolTip(
            'Sessions: process the sessions of an earlier run, or sessions '
            'you saved by hand. The image is taken from the session, so the '
            'original image files are not needed.'
        )
        self.combo_input.currentIndexChanged.connect(self._refresh_files)
        mode_row.addWidget(self.combo_input, stretch=1)

        self.lbl_file_count = QLabel('Found: 0 compatible image files')
        self.lbl_output = QLabel('')
        self.lbl_output.setWordWrap(True)

        io_layout.addLayout(dir_btn_layout)
        io_layout.addWidget(self.list_folders)
        io_layout.addLayout(folder_btns)
        io_layout.addLayout(mode_row)
        io_layout.addWidget(self.lbl_file_count)
        io_layout.addWidget(self.lbl_output)
        group_io.setLayout(io_layout)

        # --- Section 2: active models ---------------------------------------
        group_summary = QGroupBox('Active Pipeline Models & Configurations')
        summary_layout = QVBoxLayout()
        self.predict_label = QLabel('<b>Model:</b> No model loaded')
        self.superpixel_label = QLabel(
            '<b>Superpixels:</b> Default parameters'
        )
        self.seed_label = QLabel('')
        self.seed_label.setWordWrap(True)
        self.seed_label.setVisible(False)
        self.gasp_linkage_label = QLabel(
            '<b>GASP linkage:</b> Default linkage'
        )
        self.classifier_label = QLabel('<b>Classifier:</b> No model loaded')
        for lbl in (
            self.predict_label,
            self.superpixel_label,
            self.seed_label,
            self.gasp_linkage_label,
            self.classifier_label,
        ):
            summary_layout.addWidget(lbl)
        group_summary.setLayout(summary_layout)

        # --- Section 3: stages ------------------------------------------------
        group_stages = (
            QWidget()
        )  # three boxes: Settings, Initial processing, Stages
        outer_layout = QVBoxLayout()
        outer_layout.setContentsMargins(0, 0, 0, 0)
        box_settings = QGroupBox('Settings')
        settings_layout = QVBoxLayout()
        box_initial = QGroupBox('Initial processing')
        initial_layout = QVBoxLayout()
        box_stages = QGroupBox('Execution Stages')
        stage_layout = QVBoxLayout()

        self.chk_render_viewer = QCheckBox(
            'Show results in the viewer while processing'
        )
        self.chk_render_viewer.setChecked(False)
        self.chk_render_viewer.setToolTip(
            'Adds the layers of each processed image to the viewer.\n'
            'Off is faster and uses less memory; results are saved to disk either way.'
        )

        self.chk_only_latest = QCheckBox(
            'Keep only the latest image in the viewer'
        )
        self.chk_only_latest.setChecked(True)
        self.chk_only_latest.setToolTip(
            'When an image is finished, its layers replace those of the '
            'previous image. The previous image stays visible while the '
            'next one is processed.\nLayers you made yourself are never '
            'removed.'
        )
        self.chk_render_viewer.toggled.connect(self.chk_only_latest.setEnabled)
        self.chk_only_latest.setEnabled(False)
        self.chk_predict = QCheckBox(
            '1. Run Model Prediction (walls + affinities)'
        )
        self.chk_predict.setChecked(True)
        self.chk_superpixels = QCheckBox('2. Run Superpixel Segmentation')
        self.chk_superpixels.setChecked(True)
        self.chk_gasp = QCheckBox('3. Run GASP Graph Partitioning')
        self.chk_gasp.setChecked(True)
        self.chk_morphology = QCheckBox(
            '4. Run Morphology & Cell Wall Measurements'
        )
        self.chk_morphology.setChecked(True)
        self.chk_morphology.toggled.connect(self._toggle_morphology_options)

        morph_opts = QVBoxLayout()
        morph_opts.setContentsMargins(20, 0, 0, 0)
        lbl_layout = QHBoxLayout()
        lbl_layout.addWidget(QLabel('Labels Input:'))
        self.morphology_labels = QComboBox()
        self.morphology_labels.addItem('GASP labels', 'gasp')
        self.morphology_labels.addItem('Superpixel labels', 'sp')
        self.morphology_labels.addItem(
            'Corrected labels (saved sessions)', 'corrected'
        )
        self.morphology_labels.setToolTip(
            'Corrected: the labels you saved with "Save session"; an image '
            'without them is measured from its GASP labels (and reported).'
        )
        lbl_layout.addWidget(self.morphology_labels)
        morph_opts.addLayout(lbl_layout)
        sig_layout = QHBoxLayout()
        sig_layout.addWidget(QLabel('Signal Input:'))
        self.morphology_signal = QComboBox()
        self.morphology_signal.addItem('Wall prediction', 'prediction')
        self.morphology_signal.addItem('Raw image (gray)', 'image')
        sig_layout.addWidget(self.morphology_signal)
        morph_opts.addLayout(sig_layout)

        self.chk_classification = QCheckBox(
            '5. Run Cell Classification (classifier from tab 4)'
        )
        self.chk_classification.setChecked(False)
        self.chk_errors = QCheckBox('Flag likely segmentation errors')
        self.chk_errors.setToolTip(
            'Adds p_error and error_type columns and an error_<image> layer '
            '(needs an error model trained with scripts/error_model.py '
            'from your corrected sessions).'
        )
        self.chk_errors.setChecked(False)
        self.chk_errors.toggled.connect(self._toggle_error_options)
        err_row = QHBoxLayout()
        err_row.setContentsMargins(20, 0, 0, 0)
        self.btn_error_model = QPushButton('Error model...')
        self.btn_error_model.clicked.connect(self._select_error_model)
        self.lbl_error_model = QLabel('No model selected.')
        self.lbl_error_model.setWordWrap(True)
        self.lbl_error_model.setStyleSheet('color: gray; font-style: italic;')
        err_row.addWidget(self.btn_error_model)
        err_row.addWidget(self.lbl_error_model, stretch=1)
        self.error_model_path = ''
        from w_seg_napari._segmentation_errors import (
            default_error_model_path,
        )

        default_model = default_error_model_path()
        if default_model:
            self.error_model_path = str(default_model)
            self.lbl_error_model.setText(f'{default_model.name} (built in)')
            self.lbl_error_model.setStyleSheet('font-style: normal;')
        self._toggle_error_options(False)
        self.chk_export_table = QCheckBox('6. Export Morphology Table (.csv)')
        self.chk_export_table.setChecked(True)
        for chk in (
            self.chk_predict,
            self.chk_superpixels,
            self.chk_gasp,
            self.chk_morphology,
            self.chk_classification,
            self.chk_export_table,
        ):
            chk.toggled.connect(self._update_done_count)

        self.chk_skip_done = QCheckBox(
            'Skip images that are already processed'
        )
        self.chk_skip_done.setToolTip(
            'Lets you continue a large batch later: an image is skipped when '
            'its session (and table) from an earlier run already hold the '
            'results of the selected stages.\n'
            'Switch this off after changing the model or the settings, '
            'otherwise old results are kept.'
        )
        self.chk_skip_done.toggled.connect(self._update_done_count)
        self.lbl_done = QLabel('')
        self.lbl_done.setContentsMargins(20, 0, 0, 0)
        self.chk_keep_corrected = QCheckBox(
            'Keep corrected labels (never replace them)'
        )
        self.chk_keep_corrected.setChecked(True)
        self.chk_keep_corrected.setToolTip(
            'A session that holds corrected labels keeps them, whichever '
            'stages run: new superpixel / GASP labels are computed next to '
            'them, and the corrections stay in the file. Switch off only '
            'to throw the corrections away on purpose (you are asked '
            'first).'
        )

        settings_layout.addWidget(self.chk_render_viewer)
        settings_layout.addWidget(self.chk_only_latest)
        settings_layout.addWidget(self.chk_skip_done)
        settings_layout.addWidget(self.chk_keep_corrected)
        settings_layout.addWidget(self.lbl_done)

        self.chk_crop = QCheckBox('Crop to saved regions')
        self.chk_crop.setToolTip(
            'Each image is cut to the rectangle saved for it (see "Select '
            'regions") before anything is calculated, so only that part is '
            'predicted, segmented and measured. Images without a rectangle '
            'are processed whole. The sessions hold the cropped image. Not '
            'used when sessions are the input.'
        )
        self.chk_crop.toggled.connect(self._update_done_count)
        self.btn_regions = QPushButton('Select regions...')
        self.btn_regions.setToolTip(
            'Step through the images and draw the region to analyse on each. '
            'Saved in batch_rois.json in the results folder.'
        )
        self.btn_regions.clicked.connect(self._on_select_regions)
        self.btn_suggest = QPushButton('Suggest regions from tissue mask')
        self.btn_suggest.setToolTip(
            'Uses the tissue mask model of the loaded model to propose a '
            'rectangle around the tissue of every image (peeling layers and '
            'background are left out). The suggestions are saved and opened '
            'for review: correct any of them, then Finish. If an image has '
            'several separate pieces of tissue the rectangle covers all of '
            'them.'
        )
        self.btn_suggest.clicked.connect(self._on_suggest_regions)
        self.combo_pieces = QComboBox()
        self.combo_pieces.addItem('Around all pieces of tissue', False)
        self.combo_pieces.addItem('Largest piece only', True)
        self.combo_pieces.setToolTip(
            'What to do when the mask finds several separate pieces of '
            'tissue (several roots) in one image. A region is one rectangle: '
            'either around all of them, or around the piece with the most '
            'tissue only.'
        )
        self.lbl_regions = QLabel('')
        self.regions = RegionSelectorWidget(self.main_widget.viewer)
        self.regions.closed.connect(self._update_regions_label)
        self.chk_borders = QCheckBox('Remove cells touching the image border')
        self.chk_borders.setToolTip(
            'Right after GASP, before anything is measured: every cell that '
            'touches the edge of the image (or of its saved region) is '
            'removed from the GASP labels, so it is not measured, '
            'classified or flagged. A cell cut by the edge is not a whole '
            'cell. What was removed is written to <image>_cleanup.csv.'
        )
        initial_layout.addWidget(self.chk_crop)
        initial_layout.addWidget(self.btn_regions)
        initial_layout.addWidget(self.btn_suggest)
        initial_layout.addWidget(self.combo_pieces)
        initial_layout.addWidget(self.lbl_regions)
        initial_layout.addWidget(self.regions)
        initial_layout.addWidget(self.chk_borders)

        self.chk_tissue_tiles = QCheckBox(
            'Skip background tiles (tissue mask)'
        )
        self.chk_tissue_tiles.setToolTip(
            'Needs a model that comes with a tissue mask model. The mask '
            '(the whole image at 512 x 512) is made first; tiles of the '
            'prediction that lie outside the tissue are skipped. Faster, '
            'and nothing is predicted in the empty area.'
        )
        self.chk_tissue_cells = QCheckBox(
            'Remove cells outside the tissue (tissue mask)'
        )
        self.chk_tissue_cells.setToolTip(
            'Right after GASP, cells of which less than the set share lies '
            'in the tissue are removed from the GASP labels (peeling layer, '
            'debris). They are listed in <image>_cleanup.csv.'
        )
        self.chk_tissue_convex = QCheckBox('Convex')
        self.chk_tissue_convex.setToolTip(
            'Use the convex hull of every piece of tissue: no notches.'
        )
        self.spin_tissue_thr = QDoubleSpinBox()
        self.spin_tissue_thr.setRange(0.05, 0.95)
        self.spin_tissue_thr.setSingleStep(0.05)
        self.spin_tissue_thr.setValue(0.5)
        self.spin_tissue_thr.setToolTip(
            'Tissue where the mask model is at least this sure. Lower keeps '
            'more, higher cuts closer to the tissue.'
        )
        self.spin_tissue_inside = QDoubleSpinBox()
        self.spin_tissue_inside.setRange(0.05, 1.0)
        self.spin_tissue_inside.setSingleStep(0.05)
        self.spin_tissue_inside.setValue(0.5)
        self.spin_tissue_inside.setToolTip(
            'A cell is kept when at least this share of its area is tissue.'
        )
        tissue_row = QHBoxLayout()
        tissue_row.setContentsMargins(20, 0, 0, 0)
        tissue_row.addWidget(QLabel('tissue if p >='))
        tissue_row.addWidget(self.spin_tissue_thr)
        tissue_row.addWidget(QLabel('cell inside >='))
        tissue_row.addWidget(self.spin_tissue_inside)
        tissue_row.addWidget(self.chk_tissue_convex)
        initial_layout.addWidget(self.chk_tissue_tiles)
        initial_layout.addWidget(self.chk_tissue_cells)
        initial_layout.addLayout(tissue_row)

        fix_row = QHBoxLayout()
        fix_row.setContentsMargins(20, 0, 0, 0)
        fix_row.addWidget(QLabel('Fix flagged cells:'))
        self.combo_fix = QComboBox()
        for text, key in (
            ('Off', 'off'),
            ('Merge fragments', 'merge'),
            ('Delete not-a-cell', 'delete'),
            ('Merge and delete', 'both'),
        ):
            self.combo_fix.addItem(text, key)
        self.combo_fix.setToolTip(
            'After GASP, before the measurement, the error model (chosen '
            'below) scores every cell. Cells it is sure about are fixed: '
            '"fragment" cells are merged into the touching cell they share '
            'the longest border with, "not a cell" cells are deleted. Too '
            'large (merged) cells are left alone. Only newly computed GASP '
            'labels are fixed, never your corrected labels. Every change is '
            'written to <image>_cleanup.csv.'
        )
        self.spin_fix_p = QDoubleSpinBox()
        self.spin_fix_p.setRange(0.5, 1.0)
        self.spin_fix_p.setSingleStep(0.05)
        self.spin_fix_p.setValue(0.8)
        self.spin_fix_p.setToolTip(
            'Only cells with an error probability of at least this are '
            'changed. Higher is safer.'
        )
        fix_row.addWidget(self.combo_fix, stretch=1)
        fix_row.addWidget(QLabel('if p >='))
        fix_row.addWidget(self.spin_fix_p)
        self.combo_fix.currentIndexChanged.connect(
            self._update_error_model_enabled
        )
        stage_layout.addWidget(self.chk_predict)
        stage_layout.addWidget(self.chk_superpixels)
        stage_layout.addWidget(self.chk_gasp)
        stage_layout.addWidget(self.chk_morphology)
        stage_layout.addLayout(morph_opts)
        stage_layout.addWidget(self.chk_classification)
        stage_layout.addWidget(self.chk_errors)
        stage_layout.addLayout(fix_row)
        stage_layout.addLayout(err_row)
        self._update_error_model_enabled()
        stage_layout.addWidget(self.chk_export_table)
        box_settings.setLayout(settings_layout)
        box_initial.setLayout(initial_layout)
        box_stages.setLayout(stage_layout)
        for box in (box_settings, box_initial, box_stages):
            outer_layout.addWidget(box)
        group_stages.setLayout(outer_layout)
        self.group_stages = group_stages

        # --- Section 4: run control -------------------------------------------
        group_exec = QGroupBox('Run Control')
        exec_layout = QVBoxLayout()

        btn_layout = QHBoxLayout()
        self.btn_start_batch = QPushButton('Start Batch Processing')
        self.btn_start_batch.setStyleSheet(
            'font-weight: bold; background-color: #2b5b84; color: white; padding: 8px;'
        )
        self.btn_start_batch.setEnabled(False)
        self.btn_start_batch.clicked.connect(self._on_start_batch)

        self.btn_cancel = QPushButton('Cancel')
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel_batch)

        btn_layout.addWidget(self.btn_start_batch, stretch=2)
        btn_layout.addWidget(self.btn_cancel, stretch=1)

        self.status_label = QLabel('Select a folder to begin.')
        self.status_label.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)

        self.chk_save_settings = QCheckBox(
            f'Save the settings ({SETTINGS_FILENAME}) with the results, '
            'before processing'
        )
        self.chk_save_settings.setChecked(True)
        self.chk_save_settings.setToolTip(
            'Written first, before the first image. An older file that '
            'differs is kept as batch_settings_<date>.json.'
        )
        self.chk_use_saved = QCheckBox(
            'Use the saved settings of the results folder, if it has them'
        )
        self.chk_use_saved.setToolTip(
            'Continue a batch with exactly the settings of the earlier run '
            '(Superpixel, GASP and Morphology tabs, patch size, stages).\n'
            'The loaded model and the cell classifier stay as they are.'
        )
        self.chk_use_saved.toggled.connect(self._update_settings_label)
        set_row = QHBoxLayout()
        self.btn_load_settings = QPushButton('Load settings file...')
        self.btn_load_settings.clicked.connect(self._on_load_settings_file)
        self.btn_clear_settings = QPushButton('Clear')
        self.btn_clear_settings.setEnabled(False)
        self.btn_clear_settings.clicked.connect(self._on_clear_settings_file)
        set_row.addWidget(self.btn_load_settings)
        set_row.addWidget(self.btn_clear_settings)
        self.lbl_settings = QLabel('Settings: the current tabs.')
        self.lbl_settings.setWordWrap(True)
        self.lbl_settings.setStyleSheet('color: gray;')

        exec_layout.addWidget(self.chk_save_settings)
        exec_layout.addWidget(self.chk_use_saved)
        exec_layout.addLayout(set_row)
        exec_layout.addWidget(self.lbl_settings)
        exec_layout.addLayout(btn_layout)
        exec_layout.addWidget(self.status_label)
        exec_layout.addWidget(self.progress_bar)
        group_exec.setLayout(exec_layout)

        # --- Section: sessions --------------------------------------------------
        group_sess = QGroupBox('Sessions (open, correct, save)')
        sess_layout = QVBoxLayout()
        sess_btns = QHBoxLayout()
        self.btn_open_session = QPushButton('Open Session...')
        self.btn_open_session.setToolTip(
            'Opens a *_session.h5 file in the viewer: image, predictions, '
            'labels and an editable copy of the labels.\n'
            'Old "Export Napari Layers" files open too (layers only).'
        )
        self.btn_open_session.clicked.connect(self._on_open_session)
        self.btn_close_session = QPushButton('Close and save Session')
        self.btn_close_session.setToolTip(
            'Saves the open session (labels and the layers ticked below) '
            'and closes all layers. Nothing is closed if saving fails.'
        )
        self.btn_close_session.clicked.connect(self._on_close_session)
        self.btn_save_session = QPushButton('Save Session')
        self.btn_save_session.clicked.connect(
            lambda _=False: self._on_save_session()
        )
        self.btn_save_session_as = QPushButton('Save session as...')
        self.btn_save_session_as.setToolTip(
            'Saves a copy of the session under a new name or in another '
            'folder (the image and predictions are copied along). The '
            'viewer then continues with the new file.'
        )
        self.btn_save_session_as.clicked.connect(
            lambda _=False: self._on_save_session(save_as=True)
        )
        self.btn_prev_session = QPushButton('< Previous')
        self.btn_next_session = QPushButton('Next >')
        for b, step in (
            (self.btn_prev_session, -1),
            (self.btn_next_session, 1),
        ):
            b.setToolTip(
                'Opens the previous / next *_session.h5 of the same folder '
                '(alphabetical) and closes all the other layers.'
            )
            b.clicked.connect(lambda _=False, st=step: self._step_session(st))
        self.chk_save_first = QCheckBox('Save the open session first')
        self.chk_save_first.setChecked(True)
        self.chk_save_first.setToolTip(
            'Previous / Next save the open session (labels and the layers '
            'ticked below) before closing its layers. Switch off to move on '
            'without saving; you are then asked first.'
        )
        sess_btns.addWidget(self.btn_open_session)
        sess_btns.addWidget(self.btn_close_session)
        save_row = QHBoxLayout()
        save_row.addWidget(self.btn_save_session)
        save_row.addWidget(self.btn_save_session_as)
        step_row = QHBoxLayout()
        step_row.addWidget(self.btn_prev_session)
        step_row.addWidget(self.btn_next_session)
        step_row.addWidget(self.chk_save_first)
        self.lbl_session = QLabel('No session open.')
        self.lbl_session.setWordWrap(True)
        self.lbl_session.setStyleSheet('color: gray; font-style: italic;')
        lab_row = QHBoxLayout()
        lab_row.addWidget(QLabel('Corrected labels:'))
        self.combo_save_labels = QComboBox()
        self.combo_save_labels.setToolTip(
            'The Labels layer saved as the corrected cell labels. The '
            'original batch labels stay in the file.'
        )
        lab_row.addWidget(self.combo_save_labels, stretch=1)
        img_row = QHBoxLayout()
        img_row.addWidget(QLabel('Image (new session):'))
        self.combo_save_image = QComboBox()
        self.combo_save_image.setToolTip(
            'Only for a session made by hand, without a batch run behind it: '
            'the image layer saved as the session image, so the batch can '
            'open the session later (Input: Sessions).'
        )
        img_row.addWidget(self.combo_save_image, stretch=1)
        self.list_extra = QListWidget()
        self.list_extra.setMaximumHeight(110)
        self.list_extra.setToolTip(
            'Other layers to keep in the session (class layers, shapes, ...).'
        )
        sess_layout.addLayout(sess_btns)
        sess_layout.addLayout(save_row)
        sess_layout.addLayout(step_row)
        sess_layout.addWidget(self.lbl_session)
        sess_layout.addLayout(lab_row)
        sess_layout.addLayout(img_row)
        sess_layout.addWidget(QLabel('Also keep these layers:'))
        sess_layout.addWidget(self.list_extra)
        group_sess.setLayout(sess_layout)
        self.group_sess = group_sess

        main_layout.addWidget(group_io)
        main_layout.addWidget(group_sess)
        main_layout.addWidget(group_summary)
        main_layout.addWidget(group_stages)
        main_layout.addWidget(self._make_summary_group())
        main_layout.addWidget(group_exec)
        main_layout.addStretch()

    # --------------------------------------------------------------------------
    # UI event handlers
    # --------------------------------------------------------------------------
    def _select_folder(self):
        dirpath = QFileDialog.getExistingDirectory(
            self,
            'Select Directory for Batch Processing',
            '',
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks,
        )
        if not dirpath:
            return
        self.folders = [{'path': dirpath, 'group': Path(dirpath).name}]
        self._fill_folder_list(0)

    def _add_folder(self):
        dirpath = QFileDialog.getExistingDirectory(
            self,
            'Add a folder (a line or treatment)',
            str(Path(self.selected_dir).parent) if self.selected_dir else '',
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks,
        )
        if not dirpath:
            return
        if any(f['path'] == dirpath for f in self.folders):
            return
        names = {f['group'] for f in self.folders}
        group, n = Path(dirpath).name, 2
        while group in names:  # the same folder name in another place
            group = f'{Path(dirpath).name}_{n}'
            n += 1
        self.folders.append({'path': dirpath, 'group': group})
        self._fill_folder_list(len(self.folders) - 1)

    def _remove_folder(self):
        row = self.list_folders.currentRow()
        if row < 0:
            return
        del self.folders[row]
        if self.folders:
            self._fill_folder_list(min(row, len(self.folders) - 1))
        else:
            self.selected_dir = ''
            self.files = []
            self.list_folders.clear()
            self.lbl_selected_dir.setText('No folder selected.')
            self.btn_start_batch.setEnabled(False)

    def _rename_group(self):
        row = self.list_folders.currentRow()
        if row < 0:
            return
        text, ok = QInputDialog.getText(
            self,
            'Group name',
            'Name of this folder in the summary tables:',
            text=self.folders[row]['group'],
        )
        text = text.strip()
        if not ok or not text:
            return
        if any(
            f['group'] == text for i, f in enumerate(self.folders) if i != row
        ):
            QMessageBox.warning(
                self, 'Group name', 'Another folder already has this name.'
            )
            return
        self.folders[row]['group'] = text
        self._fill_folder_list(row)

    def _fill_folder_list(self, row):
        self.list_folders.blockSignals(True)
        self.list_folders.clear()
        for f in self.folders:
            self.list_folders.addItem(f'{f["group"]}   ({f["path"]})')
        self.list_folders.setCurrentRow(row)
        self.list_folders.blockSignals(False)
        self._on_folder_row(row)

    def _on_folder_row(self, row):
        if not 0 <= row < len(self.folders):
            return
        dirpath = self.folders[row]['path']
        self.selected_dir = dirpath
        self.lbl_selected_dir.setText(dirpath)
        self.lbl_selected_dir.setStyleSheet('color: gray; font-style: normal;')
        self._refresh_files()
        self._update_summary_label()

    def _group_dir(self, folder):
        if self._sessions_mode():
            return find_session_dir(folder)
        return output_dir(folder)

    def _job_list(self):
        """[(folder, files)] of every folder in the list that has files."""
        jobs = []
        for f in self.folders:
            files = (
                list_session_names(f['path'])
                if self._sessions_mode()
                else list_input_files(f['path'])
            )
            if files:
                jobs.append((f['path'], files))
        return jobs

    # ---------------------------------------------------------- summary
    def _make_summary_group(self):
        box = QGroupBox('Summary tables')
        lay = QVBoxLayout()
        info = QLabel(
            'One row per image (the replicate) with mean, median, SD and '
            'quartiles of every measurement, the cell type shares and the '
            'cell density, and one row per folder (group) and measurement; '
            'plus every cell in one table.'
        )
        info.setWordWrap(True)
        self.chk_summary = QCheckBox('Make the summary tables after the run')
        self.chk_summary.setChecked(True)
        row = QHBoxLayout()
        self.btn_summary_dir = QPushButton('Summary folder...')
        self.btn_summary_dir.clicked.connect(self._pick_summary_dir)
        self.btn_make_summary = QPushButton('Make summary now')
        self.btn_make_summary.setToolTip(
            'Uses the tables that are already in the folders of the list.'
        )
        self.btn_make_summary.clicked.connect(self._make_summary)
        row.addWidget(self.btn_summary_dir)
        row.addWidget(self.btn_make_summary)
        self.lbl_summary = QLabel('')
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setStyleSheet('color: gray;')
        for w in (info, self.chk_summary):
            lay.addWidget(w)
        lay.addLayout(row)
        lay.addWidget(self.lbl_summary)
        box.setLayout(lay)
        return box

    def _default_summary_dir(self):
        if not self.folders:
            return None
        if len(self.folders) == 1:
            return self._group_dir(self.folders[0]['path']) / 'summary'
        parents = {Path(f['path']).parent for f in self.folders}
        base = parents.pop() if len(parents) == 1 else Path.home()
        return base / 'wseg_summary'

    def _summary_target(self):
        return self.summary_dir or self._default_summary_dir()

    def _update_summary_label(self):
        target = self._summary_target()
        self.lbl_summary.setText(f'Written to: {target}' if target else '')

    def _pick_summary_dir(self):
        d = QFileDialog.getExistingDirectory(
            self, 'Folder for the summary tables'
        )
        if d:
            self.summary_dir = Path(d)
            self._update_summary_label()

    @busy_handler('btn_make_summary', 'Making summary...', lock=False)
    def _make_summary(self, quiet=False):
        if not self.folders:
            return
        groups = [
            (f['group'], self._group_dir(f['path'])) for f in self.folders
        ]
        try:
            result = bsum.build_summary(groups, area_of=bsum.session_area)
            if result['cells'] is None:
                raise ValueError(
                    'No cell tables found: run the morphology and export '
                    'stages first.\n\n' + '\n'.join(result['warnings'])
                )
            paths = bsum.write_summary(result, self._summary_target())
        except Exception as e:
            QMessageBox.warning(
                self, 'Summary tables', f'{type(e).__name__}: {e}'
            )
            return
        text = f'Wrote {len(paths)} tables to {self._summary_target()}.'
        if result['warnings']:
            text += '\n\nCheck:\n' + '\n'.join(
                f'- {w}' for w in result['warnings']
            )
        self.lbl_summary.setText(f'Written to: {self._summary_target()}')
        if not quiet or result['warnings']:
            QMessageBox.information(self, 'Summary tables', text)

    def _sessions_mode(self):
        return self.combo_input.currentData() == 'sessions'

    def _out_dir(self):
        """Where the sessions and tables of this folder are (or will be)."""
        if self._sessions_mode():
            return find_session_dir(self.selected_dir)
        return output_dir(self.selected_dir)

    def _refresh_files(self, *_):
        if not self.selected_dir:
            return
        if self._sessions_mode():
            self.files = list_session_names(self.selected_dir)
            self.lbl_file_count.setText(
                f'Found: {len(self.files)} session file(s)'
            )
        else:
            self.files = list_input_files(self.selected_dir)
            self.lbl_file_count.setText(
                f'Found: {len(self.files)} compatible image file(s)'
            )
        self.lbl_output.setText(f'Results go to: {self._out_dir()}')
        self.btn_start_batch.setEnabled(
            len(self.files) > 0 or len(self.folders) > 1
        )
        self.status_label.setText('Ready to start batch process.')
        self._update_regions_label()
        self._update_settings_label()

    # --------------------------------------------------------------------------
    # Settings file
    # --------------------------------------------------------------------------
    def _folder_settings_path(self):
        if not self.selected_dir:
            return None
        path = self._out_dir() / SETTINGS_FILENAME
        return path if path.is_file() else None

    def _settings_source(self):
        """(path or None, is it the results folder's own file)."""
        if self.settings_file:
            return Path(self.settings_file), False
        folder = self._folder_settings_path()
        if self.chk_use_saved.isChecked() and folder:
            return folder, True
        return None, False

    def _update_settings_label(self, *_):
        src, _own = self._settings_source()
        if src is None:
            note = ''
            if self.chk_use_saved.isChecked():
                note = ' The results folder has no saved settings yet.'
            self.lbl_settings.setText(f'Settings: the current tabs.{note}')
            return
        try:
            text = describe(load_settings(src))
        except ValueError as e:
            text = str(e)
        self.lbl_settings.setText(f'Settings from {src.name}: {text}')

    def _on_load_settings_file(self):
        start = str(self._out_dir()) if self.selected_dir else ''
        path, _ = QFileDialog.getOpenFileName(
            self, 'Batch settings', start, 'Settings (*.json)'
        )
        if not path:
            return
        try:
            load_settings(path)
        except ValueError as e:
            QMessageBox.warning(self, 'Cannot use this file', str(e))
            return
        self.settings_file = path
        self.btn_clear_settings.setEnabled(True)
        self._update_settings_label()

    def _on_clear_settings_file(self):
        self.settings_file = None
        self.btn_clear_settings.setEnabled(False)
        self._update_settings_label()

    def _apply_doc_to_ui(self, doc):
        """Shows the stages / choices of a settings file in this tab."""
        st = doc['stages']
        for key, chk in (
            ('predict', self.chk_predict),
            ('superpixels', self.chk_superpixels),
            ('gasp', self.chk_gasp),
            ('morphology', self.chk_morphology),
            ('classification', self.chk_classification),
            ('export', self.chk_export_table),
        ):
            chk.setChecked(bool(st.get(key)))
        for combo, key in (
            (self.morphology_labels, 'morph_labels'),
            (self.morphology_signal, 'morph_signal'),
        ):
            i = combo.findData(doc[key])
            if i >= 0:
                combo.setCurrentIndex(i)
        path = doc.get('error_model')
        tissue = doc.get('tissue') or {}
        self.chk_tissue_tiles.setChecked(bool(tissue.get('skip_tiles')))
        self.chk_tissue_cells.setChecked(bool(tissue.get('drop_outside')))
        self.spin_tissue_thr.setValue(float(tissue.get('threshold', 0.5)))
        self.spin_tissue_inside.setValue(float(tissue.get('min_inside', 0.5)))
        self.chk_tissue_convex.setChecked(bool(tissue.get('convex')))
        cleanup = doc.get('cleanup') or {}
        self.chk_borders.setChecked(bool(cleanup.get('borders')))
        i = self.combo_fix.findData(cleanup.get('mode', 'off'))
        self.combo_fix.setCurrentIndex(max(i, 0))
        self.spin_fix_p.setValue(float(cleanup.get('min_p', 0.8)))
        self.chk_errors.setChecked(
            bool(cleanup.get('flag_errors', bool(path)))
        )
        if not path:  # the settings used no model: back to the built-in one
            from w_seg_napari._segmentation_errors import (
                default_error_model_path,
            )

            default = default_error_model_path()
            path = str(default) if default else ''
        self.error_model_path = path or ''
        self.lbl_error_model.setText(
            Path(path).name if path else 'No model selected.'
        )

    def _on_select_regions(self):
        if self._sessions_mode() or not self.files:
            QMessageBox.information(
                self,
                'Select regions',
                'Choose a folder of image files first (regions are not used '
                'with sessions as input).',
            )
            return
        self.regions.start(self.files, self.selected_dir, self._out_dir())
        self._update_regions_label()

    def _on_suggest_regions(self):
        if self._sessions_mode() or not self.files:
            QMessageBox.information(
                self,
                'Suggest regions',
                'Choose a folder of image files first (regions are not used '
                'with sessions as input).',
            )
            return
        from w_seg_napari import _tissue_mask as tm
        from w_seg_napari._wsegutils import get_active_model_info

        folder = tm.find_tissue_mask(get_active_model_info().get('folder'))
        if folder is None:
            QMessageBox.information(
                self,
                'Suggest regions',
                'The loaded model has no tissue mask model '
                '(tissue_mask.keras + tissue_mask.json in its folder).',
            )
            return
        existing = load_rois(self._out_dir())
        keep = {}
        if existing:
            answer = QMessageBox.question(
                self,
                'Suggest regions',
                f'{len(existing)} image(s) already have a saved region. '
                'Replace them with new suggestions?\n\nYes: replace all. '
                'No: keep the saved regions, suggest only for the others.',
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                QMessageBox.No,
            )
            if answer == QMessageBox.Cancel:
                return
            if answer == QMessageBox.No:
                keep = existing
        tissue = self._batch_ui_settings().get('tissue') or {}
        convex = bool(tissue.get('convex'))
        threshold = tissue.get('threshold')
        device = self.main_widget.tab1.device
        try:
            model = tm.load_tissue_mask(folder, device)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, 'Suggest regions', str(e))
            return
        from w_seg_napari._batch_rois import save_rois, suggest_rois

        largest = bool(self.combo_pieces.currentData())
        files, sel, out = list(self.files), self.selected_dir, self._out_dir()
        set_busy(self.btn_suggest, 'Suggesting regions...', lock=False)
        self.stats = {'pieces': 0, 'multi': 0, 'none': 0}

        @thread_worker
        def _work():
            return (
                yield from suggest_rois(
                    files,
                    sel,
                    model,
                    device,
                    keep,
                    threshold,
                    convex,
                    None,
                    largest,
                )
            )

        def _on_event(ev):
            if ev[0] == 'progress':
                self.progress_bar.setValue(int(ev[1]))
                self.status_label.setText(ev[2])
            elif ev[0] == 'roi':
                if ev[2] is None:
                    self.stats['none'] += 1
                if ev[3] > 1:
                    self.stats['multi'] += 1

        def _on_done(rois):
            save_rois(out, rois)
            self.progress_bar.setValue(0)
            self.status_label.setText(
                f'Suggested regions for {len(rois)} image(s); '
                f'{self.stats["multi"]} with several pieces of tissue, '
                f'{self.stats["none"]} left whole. Review them.'
            )
            self._update_regions_label()
            self.regions.start(files, sel, out)

        def _on_error(e):
            QMessageBox.warning(self, 'Suggest regions', str(e))

        worker = _work()
        worker.yielded.connect(_on_event)
        worker.returned.connect(_on_done)
        worker.errored.connect(_on_error)
        worker.finished.connect(lambda: clear_busy(self.btn_suggest))
        self._suggest_worker = worker
        worker.start()

    def _update_regions_label(self):
        if not self.selected_dir or self._sessions_mode():
            self.lbl_regions.setText('')
            return
        n = len(load_rois(self._out_dir()))
        self.lbl_regions.setText(
            f'{n} image(s) with a saved region (batch_rois.json).' if n else ''
        )
        self._update_done_count()

    def _update_done_count(self, *_):
        """Shows how many files a run with the skip option would leave out."""
        if not self.chk_skip_done.isChecked() or not self.files:
            self.lbl_done.setText('')
            return
        stages = self._batch_ui_settings()['stages']
        out = self._out_dir()
        crop = (
            None
            if self._sessions_mode()
            else self._batch_ui_settings()['crop_to_rois']
        )
        n = sum(is_done(f, out, stages, crop) for f in self.files)
        self.lbl_done.setText(
            f'{n} of {len(self.files)} file(s) already processed '
            f'(for the selected stages); {len(self.files) - n} to do.'
        )

    def _toggle_morphology_options(self, enabled):
        self.morphology_labels.setEnabled(enabled)
        self.morphology_signal.setEnabled(enabled)

    def _toggle_error_options(self, enabled=None):
        self._update_error_model_enabled()

    def _update_error_model_enabled(self, *_):
        # the error model is used for flagging and for the clean-up
        fix = hasattr(self, 'combo_fix') and self.combo_fix.currentData()
        self.btn_error_model.setEnabled(
            self.chk_errors.isChecked() or bool(fix and fix != 'off')
        )

    def _select_error_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Error model', '', 'Error model (*.joblib)'
        )
        if path:
            self.error_model_path = path
            self.lbl_error_model.setText(Path(path).name)
            self.lbl_error_model.setStyleSheet('font-style: normal;')

    def update_model_summary(self):
        """Call this whenever tabs are switched or new models/settings are loaded."""
        if hasattr(self.main_widget, 'get_active_models_info'):
            info = self.main_widget.get_active_models_info()
            self.predict_label.setText(
                f'<b>Model:</b> {info.get("model_name", "None")}'
            )
            self.superpixel_label.setText(
                f'<b>Superpixels:</b> {info.get("sp_algo", "Default")}'
            )
            seed = info.get('seed') or {}
            if seed.get('text'):
                color = '#c0392b' if seed.get('problem') else '#2e7d32'
                note = (
                    f'<br><span style="color:{color}">{seed["problem"]}</span>'
                    if seed.get('problem')
                    else ''
                )
                self.seed_label.setText(
                    f'<b>Seeds</b> (from the Superpixel tab): '
                    f'{seed["text"]}{note}'
                )
                self.seed_label.setVisible(True)
            else:
                self.seed_label.setVisible(False)
            self.gasp_linkage_label.setText(
                f'<b>GASP linkage:</b> {info.get("gasp_linkage", "Default")}'
            )
            self.classifier_label.setText(
                f'<b>Classifier:</b> {info.get("classifier_type", "None")}'
            )

    # --------------------------------------------------------------------------
    # Sessions
    # --------------------------------------------------------------------------
    @property
    def viewer(self):
        return self.main_widget.viewer

    def refresh_layer_choices(self):
        """Refills the layer choices of the Sessions box (the batch itself uses files)."""
        v = self.viewer
        labels = [la.name for la in v.layers if la._type_string == 'labels']
        keep = self.combo_save_labels.currentText()
        self.combo_save_labels.blockSignals(True)
        self.combo_save_labels.clear()
        self.combo_save_labels.addItem('(do not save labels)')
        self.combo_save_labels.addItems(labels)
        pick = keep if keep in labels else self._default_label_layer(labels)
        if pick:
            self.combo_save_labels.setCurrentText(pick)
        self.combo_save_labels.blockSignals(False)

        images = [
            la.name
            for la in v.layers
            if la._type_string == 'image' and not self._is_batch_layer(la.name)
        ]
        keep_img = self.combo_save_image.currentText()
        self.combo_save_image.blockSignals(True)
        self.combo_save_image.clear()
        self.combo_save_image.addItem('(do not save an image)')
        self.combo_save_image.addItems(images)
        if keep_img in images:
            self.combo_save_image.setCurrentText(keep_img)
        elif images and not self.session:
            self.combo_save_image.setCurrentText(images[0])
        self.combo_save_image.blockSignals(False)

        ticked = {
            self.list_extra.item(i).text()
            for i in range(self.list_extra.count())
            if self.list_extra.item(i).checkState() == Qt.Checked
        }
        known = {
            self.list_extra.item(i).text()
            for i in range(self.list_extra.count())
        }
        self.list_extra.clear()
        for la in v.layers:
            if la._type_string not in ('image', 'labels', 'shapes'):
                continue
            item = QListWidgetItem(la.name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            on = (
                la.name in ticked
                if la.name in known
                else not self._is_batch_layer(la.name)
                and la.name != self.combo_save_labels.currentText()
            )
            item.setCheckState(Qt.Checked if on else Qt.Unchecked)
            self.list_extra.addItem(item)

    def _default_label_layer(self, labels):
        if self.session:
            name = f'corrected_{self.session["base"]}'
            if name in labels:
                return name
        return None

    @staticmethod
    def _is_batch_layer(name):
        return name.startswith(
            (
                'pred_',
                'sp_',
                'gasp_cells_',
                'geo_',
                'error_',
                'errortype_',
                'flagged_',
                'review_cell',
                '[Predicted Classes]',
                '[YOLO Cell Types]',
                'aff_',
                'affinity',
            )
        )

    def _on_open_session(self):
        start = str(self._out_dir()) if self.selected_dir else ''
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open session', start, 'HDF5 sessions (*.h5 *.hdf5)'
        )
        if not path:
            return
        try:
            with busy(self.btn_open_session, 'Opening...', lock=False):
                self._open_session(Path(path))
        except Exception as e:  # unreadable file, missing h5py, ...
            QMessageBox.warning(
                self, 'Cannot open session', f'{type(e).__name__}: {e}'
            )

    def _session_files(self):
        """The sessions of the folder of the open session (or of the list)."""
        if self.session and self.session.get('path'):
            folder = Path(self.session['path']).parent
        elif self.selected_dir:
            folder = self._out_dir()
        else:
            return []
        return sorted(folder.glob(f'*{sio.SESSION_SUFFIX}'))

    def _step_session(self, step):
        """Open the next (+1) or previous (-1) session, closing the open layers."""
        files = self._session_files()
        if not files:
            self.lbl_session.setText(
                'No session files found: open one with Open Session or '
                'select a folder first.'
            )
            return
        current = self.session['path'] if self.session else None
        current = Path(current) if current else None
        if current in files:
            index = files.index(current) + step
        else:
            index = 0 if step > 0 else len(files) - 1
        if not 0 <= index < len(files):
            self.lbl_session.setText(
                f'{current.name} is the '
                f'{"last" if step > 0 else "first"} of {len(files)} sessions '
                'in this folder.'
            )
            return
        if self.chk_save_first.isChecked():
            if self.session and not self._on_save_session():
                return  # not saved: stay where we are
        elif (
            len(self.viewer.layers)
            and QMessageBox.question(
                self,
                'Close layers',
                'Close all layers without saving? Changes since the last '
                'save are lost.',
            )
            != QMessageBox.Yes
        ):
            return
        target = files[index]
        self.viewer.layers.clear()
        self._rendered = []
        self.session = None
        try:
            self._open_session(target)
        except Exception as e:
            QMessageBox.warning(
                self, 'Cannot open session', f'{type(e).__name__}: {e}'
            )
            return
        self.lbl_session.setText(
            self.lbl_session.text() + f'  ({index + 1} of {len(files)})'
        )

    def _open_session(self, path: Path):
        v = self.viewer
        kind = sio.session_kind(path)
        if kind == 'layers':
            names = sio.add_layers_to_viewer(v, sio.read_layer_file(path))
            self.session = None
            self.lbl_session.setText(
                f'Opened {path.name}: {len(names)} layer(s). This is an old '
                'layers-only file; "Save Session" asks for a new file.'
            )
            self.refresh_layer_choices()
            return
        if kind != 'session':
            raise ValueError('This file is not a w-seg session.')

        results, _store, info = sio.session_results(path)
        base = info['base']
        if 'raw' in results and 'pred_sem' in results:
            self.main_widget.render_batch_results(info['source_file'], results)
        elif 'raw' in results:
            v.add_image(results['raw'], name=base)
        if info['editable'] is not None:
            name = f'corrected_{base}'
            if name in v.layers:
                v.layers[name].data = info['editable']
            else:
                v.add_labels(info['editable'], name=name, opacity=0.8)
        names = {la.name for la in v.layers}
        extras = [p for p in info['extras'] if p['name'] not in names]
        sio.add_layers_to_viewer(v, extras)
        sio.apply_layer_state(v, info.get('layer_state') or [])
        self.session = {'path': path, 'base': base}
        origin = {
            'corrected': 'your saved corrections',
            'gasp': 'a copy of the GASP labels',
            'superpixels': 'a copy of the superpixel labels',
        }.get(info['origin'], 'no labels')
        self.lbl_session.setText(
            f'Session: {path.name}. Edit "corrected_{base}" ({origin}), '
            'then Save Session.'
        )
        self.lbl_session.setStyleSheet('font-style: normal;')
        self.refresh_layer_choices()

    def _on_close_session(self):
        """Save the open session, then close all layers."""
        if not len(self.viewer.layers) and self.session is None:
            self.lbl_session.setText('Nothing to close.')
            return
        if not self._on_save_session():
            return  # not saved: keep everything open
        name = Path(self.session['path']).name if self.session else 'session'
        self.viewer.layers.clear()
        self._rendered = []
        self.session = None
        self.refresh_layer_choices()
        self.lbl_session.setText(f'Saved and closed {name}.')
        self.lbl_session.setStyleSheet('color: gray; font-style: italic;')

    def _on_save_session(self, save_as=False):
        v = self.viewer
        path = self.session['path'] if self.session else None
        copy_from = None
        if save_as and path is not None:
            chosen, _ = QFileDialog.getSaveFileName(
                self, 'Save session as', str(path), 'HDF5 sessions (*.h5)'
            )
            if not chosen:
                return False
            new = Path(chosen)
            if not new.name.endswith(sio.SESSION_SUFFIX):
                new = new.with_name(new.stem + sio.SESSION_SUFFIX)
            if new != Path(path):
                copy_from, path = Path(path), new
        raw, source_name = None, None
        if path is None:  # a session made by hand: the image goes in too
            image_name = self.combo_save_image.currentText()
            if image_name in v.layers:
                layer = v.layers[image_name]
                raw = layer.data[0] if layer.multiscale else layer.data
                source_name = image_name
            start = str(self._out_dir()) if self.selected_dir else ''
            if source_name:
                start = str(Path(start) / f'{source_name}_session.h5')
            chosen, _ = QFileDialog.getSaveFileName(
                self, 'Save session', start, 'HDF5 sessions (*.h5)'
            )
            if not chosen:
                return False
            path = Path(chosen)
            if not path.name.endswith(sio.SESSION_SUFFIX):
                path = path.with_name(path.stem + sio.SESSION_SUFFIX)
        corrected, layer_name = None, None
        label_name = self.combo_save_labels.currentText()
        if label_name in v.layers:
            corrected = v.layers[label_name].data
            layer_name = label_name
        payloads = []
        for i in range(self.list_extra.count()):
            item = self.list_extra.item(i)
            name = item.text()
            if (
                item.checkState() == Qt.Checked
                and name in v.layers
                and name != label_name
                and name != source_name  # the image is stored as raw
            ):
                payload = sio.layer_to_payload(v.layers[name], order=i)
                if payload is not None:
                    payloads.append(payload)
        if corrected is None and not payloads and raw is None:
            QMessageBox.information(
                self,
                'Nothing to save',
                'Pick a Labels layer for the corrected labels or tick at '
                'least one other layer. The session file was not changed.',
            )
            return False
        if corrected is not None and not np.any(corrected):
            answer = QMessageBox.question(
                self,
                'Empty labels',
                f'The layer "{label_name}" has no labels at all. Saving it '
                'replaces the corrected labels in the session with an empty '
                'image. Save anyway?',
            )
            if answer != QMessageBox.Yes:
                return False
        button = self.btn_save_session_as if save_as else self.btn_save_session
        try:
            with busy(button, 'Saving...', lock=False):
                if (
                    copy_from is not None
                ):  # the image and predictions come along
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(copy_from, path)
                sio.save_edits(
                    path,
                    corrected=corrected,
                    corrected_layer=layer_name,
                    # no ticked layers: keep the ones already in the file
                    extras=payloads or None,
                    raw=raw,
                    source_name=source_name,
                    layer_state=sio.layer_state_of(v),
                )
        except Exception as e:
            QMessageBox.warning(
                self, 'Cannot save session', f'{type(e).__name__}: {e}'
            )
            return False
        if copy_from is not None:
            self.session['path'] = path
        if self.session is None:
            self.session = {
                'path': path,
                'base': sio.base_name(
                    source_name or path.stem.removesuffix('_session')
                ),
            }
        self.lbl_session.setText(
            f'Saved to {path.name}: '
            + (f'labels "{layer_name}"' if layer_name else 'no labels')
            + f' and {len(payloads)} other layer(s).'
        )
        return True

    # --------------------------------------------------------------------------
    # Running
    # --------------------------------------------------------------------------
    def _batch_ui_settings(self) -> dict:
        return {
            'stages': {
                'predict': self.chk_predict.isChecked(),
                'superpixels': self.chk_superpixels.isChecked(),
                'gasp': self.chk_gasp.isChecked(),
                'morphology': self.chk_morphology.isChecked(),
                'classification': self.chk_classification.isChecked()
                and self.chk_morphology.isChecked(),
                'export': self.chk_export_table.isChecked()
                and self.chk_morphology.isChecked(),
            },
            'render': self.chk_render_viewer.isChecked(),
            'skip_done': self.chk_skip_done.isChecked(),
            'keep_corrected': self.chk_keep_corrected.isChecked(),
            'crop_to_rois': self.chk_crop.isChecked()
            and not self._sessions_mode(),
            'input_mode': self.combo_input.currentData(),
            'morph_labels': self.morphology_labels.currentData(),
            'morph_signal': self.morphology_signal.currentData(),
            'cleanup': {
                'borders': self.chk_borders.isChecked(),
                'mode': self.combo_fix.currentData(),
                'min_p': float(self.spin_fix_p.value()),
                'flag_errors': self.chk_errors.isChecked(),
            },
            'tissue': {
                'skip_tiles': self.chk_tissue_tiles.isChecked(),
                'drop_outside': self.chk_tissue_cells.isChecked(),
                'threshold': float(self.spin_tissue_thr.value()),
                'min_inside': float(self.spin_tissue_inside.value()),
                'convex': self.chk_tissue_convex.isChecked(),
                'min_tile': 0.01,
            },
        }

    def _set_running(self, running: bool):
        """Locks everything except the cancel button while a batch runs."""
        self.btn_select_dir.setEnabled(not running)
        for w in (
            self.list_folders,
            self.btn_add_dir,
            self.btn_remove_dir,
            self.btn_rename_group,
        ):
            w.setEnabled(not running)
        self.combo_input.setEnabled(not running)
        self.group_stages.setEnabled(not running)
        if running:
            self.regions.finish()
        for w in (
            self.chk_save_settings,
            self.chk_use_saved,
            self.btn_load_settings,
        ):
            w.setEnabled(not running)
        self.group_sess.setEnabled(not running)
        if running:
            set_busy(self.btn_start_batch, 'Processing...', lock=False)
        else:
            clear_busy(self.btn_start_batch)
        self.btn_start_batch.setEnabled(
            not running and (bool(self.files) or len(self.folders) > 1)
        )
        self.btn_cancel.setEnabled(running)
        if hasattr(self.main_widget, 'set_batch_running'):
            self.main_widget.set_batch_running(running)

    def _confirm_discard(self) -> bool:
        """Warns when this run would throw away corrected labels."""
        ui = self._batch_ui_settings()
        stages = ui['stages']
        if ui['keep_corrected']:
            return True  # corrections are never replaced
        if not (stages.get('superpixels') or stages.get('gasp')):
            return True  # the labels are not recomputed
        out = self._out_dir()
        from w_seg_napari._batch_io import session_path

        n = 0
        for f in self.files:
            if ui['skip_done'] and is_done(
                f,
                out,
                stages,
                None if self._sessions_mode() else ui['crop_to_rois'],
            ):
                continue
            sp = session_path(out, f)
            try:
                if sp.is_file() and has_dataset(sp, CORRECTED):
                    n += 1
            except OSError:
                pass
        if not n:
            return True
        answer = QMessageBox.question(
            self,
            'Corrected labels will be discarded',
            f'{n} session(s) hold corrected labels. This run computes new '
            'superpixel / GASP labels, and "Keep corrected labels" is off, '
            'so those corrections are DELETED.\n\nContinue and delete them?',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def _on_start_batch(self):
        if not self.selected_dir or self.worker is not None:
            return
        jobs = self._job_list()
        if not jobs:
            return

        try:
            doc = None
            src, own_file = self._settings_source()
            if src is not None:
                doc = load_settings(src)
                self._apply_doc_to_ui(doc)
            # Copies the settings of tabs 1 and 4 on the main thread
            settings = self.main_widget.collect_batch_settings(
                self._batch_ui_settings()
            )
            info = self.main_widget.get_active_models_info()
            if doc is not None:
                diffs = model_differences(
                    doc, info.get('model_name'), settings.get('model_cfg')
                )
                if (
                    diffs
                    and QMessageBox.question(
                        self,
                        'Different model',
                        f'The settings in {src.name} were made with another '
                        'model:\n- '
                        + '\n- '.join(diffs)
                        + '\n\nContinue anyway?',
                    )
                    != QMessageBox.Yes
                ):
                    return
                settings = apply_loaded(settings, doc)
            if self.chk_errors.isChecked() and self.chk_morphology.isChecked():
                if not self.error_model_path:
                    raise ValueError(
                        'Choose an error model, or switch the flagging off.'
                    )
                from w_seg_napari._segmentation_errors import load_error_model

                settings['error_bundle'] = load_error_model(
                    self.error_model_path
                )
            tissue = settings.get('tissue') or {}
            if tissue.get('skip_tiles') or tissue.get('drop_outside'):
                from w_seg_napari import _tissue_mask as tm
                from w_seg_napari._wsegutils import get_active_model_info

                folder = tm.find_tissue_mask(
                    get_active_model_info().get('folder')
                )
                if folder is None:
                    raise ValueError(
                        'The loaded model has no tissue mask model '
                        '(tissue_mask.keras + tissue_mask.json in its '
                        'folder). Switch the tissue mask options off, or load '
                        'a model that comes with one.'
                    )
                tissue['model'] = tm.load_tissue_mask(
                    folder, settings.get('device')
                )
            cleanup = settings.get('cleanup') or {}
            if cleanup.get('mode', 'off') != 'off':
                if not self.error_model_path:
                    raise ValueError(
                        'Choose an error model for "Fix flagged cells", or '
                        'set it to Off.'
                    )
                from w_seg_napari._segmentation_errors import load_error_model

                settings['cleanup_bundle'] = load_error_model(
                    self.error_model_path
                )
            # the file that goes with the results (built now, so that a value
            # that cannot be saved is found before the run starts)
            settings['settings_doc'] = settings_document(
                settings,
                model_name=info.get('model_name', ''),
                classifier=info.get('classifier_type', ''),
                error_model_path=(
                    self.error_model_path
                    if settings.get('error_bundle')
                    or settings.get('cleanup_bundle')
                    else None
                ),
            )
            # the folder's own file is already what will be used
            settings['save_settings'] = (
                self.chk_save_settings.isChecked()
                and not (doc is not None and own_file)
            )
        except (ValueError, TypeError) as e:
            QMessageBox.warning(self, 'Cannot start batch', str(e))
            return

        if not self._confirm_discard():
            return

        self.cancel_event.clear()
        self.failed = []
        self.notes = []
        self.n_skipped = 0
        self._rendered = []
        self.progress_bar.setValue(0)
        self._set_running(True)

        self.total_files = sum(len(files) for _, files in jobs)
        is_cancelled = self.cancel_event.is_set

        @thread_worker
        def _work():
            return (yield from run_batch_many(jobs, settings, is_cancelled))

        self.worker = _work()
        self.worker.yielded.connect(self._on_event)
        self.worker.returned.connect(self._on_returned)
        self.worker.errored.connect(self._on_error)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

    def _on_event(self, event):
        kind = event[0]
        if kind == 'progress':
            _, percent, message = event
            self.progress_bar.setValue(int(percent))
            self.status_label.setText(message)
        elif kind == 'render':
            _, name, results = event
            self._render(name, results)
        elif kind == 'skipped':
            self.n_skipped += 1
        elif kind == 'note':
            self.notes.append(event[1])
        elif kind == 'failed':
            _, name, message = event
            print(f'[w-seg] Batch: {name} failed: {message}')

    def _render(self, name, results):
        """Shows one finished image; the previous image's layers go afterwards."""
        layers = self.viewer.layers
        before = {id(la) for la in layers}
        self.main_widget.render_batch_results(name, results)
        added = [la for la in layers if id(la) not in before]
        if self.chk_only_latest.isChecked():
            for la in self._rendered:
                if la in layers:
                    layers.remove(la)
            self._rendered = added
        else:
            self._rendered = []

    def _on_cancel_batch(self):
        self.cancel_event.set()
        self.btn_cancel.setEnabled(False)
        self.status_label.setText(
            'Cancelling... (the current step finishes first)'
        )

    def _on_returned(self, result):
        n_ok, failed = result if result else (0, [])
        self.failed = failed
        cancelled = self.cancel_event.is_set()
        msg = f'{"Batch cancelled" if cancelled else "Batch finished"}.\nProcessed: {n_ok} of {self.total_files} file(s).'
        if self.n_skipped:
            msg += f'\nSkipped (already processed): {self.n_skipped}.'
        if failed:
            msg += f'\n\nFailed on {len(failed)} file(s):\n' + '\n'.join(
                f'- {f}: {err}' for f, err in failed[:5]
            )
            if len(failed) > 5:
                msg += f'\n... and {len(failed) - 5} more (see the console)'
        if self.notes:
            msg += '\n\nNotes:\n' + '\n'.join(f'- {n}' for n in self.notes[:8])
            if len(self.notes) > 8:
                msg += f'\n... and {len(self.notes) - 8} more'
        QMessageBox.information(self, 'Batch Execution', msg)
        self.status_label.setText(f'Results are in {self._out_dir()}')
        if self.chk_summary.isChecked() and not cancelled:
            self._make_summary(quiet=True)

    def _on_error(self, exc):
        print(f'[w-seg] Batch stopped by an error: {exc}')
        QMessageBox.critical(
            self, 'Batch stopped', f'{type(exc).__name__}: {exc}'
        )
        self.status_label.setText('Batch stopped by an error.')

    def _on_worker_finished(self):
        self.worker = None
        self._set_running(False)
