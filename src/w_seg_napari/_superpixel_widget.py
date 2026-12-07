import napari
import numpy as np
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import felzenszwalb, relabel_sequential, watershed

from w_seg_napari._affinity import (
    AffinitySet,
    boundary_magnitude,
    find_sources,
    gather,
    mutex_inputs,
)
from w_seg_napari._batch_io import VIRTUAL_SEEDS, virtual_seed_layer_name
from w_seg_napari._busy import busy_handler, register_heavy
from w_seg_napari._geometry_fields import rgb_to_direction
from w_seg_napari._seeded_watershed import seeded_edt_watershed

# Importing skimage.morphology remove_small_objects() in a version independent manner
from w_seg_napari._wsegutils import remove_small_objects_safe

SKELETON_ALGO = 'Seeded EDT Watershed (any seed layer)'
# index of the "Seeds from" dropdown -> ridge_method of seeded_edt_watershed
RIDGE_SOURCES = (None, 'convergence', 'sato', 'both')


def seed_kind(layer):
    """
    Which map a seed layer stands for, so the batch tab can take the same kind
    of map for every image. None means the layer exists for one image only.
    """
    if layer is None:
        return None
    if isinstance(layer, napari.layers.Labels):
        return 'labels'
    if layer.name.startswith('geo_skel_'):
        return 'skeleton'
    if layer.name.startswith('geo_dist_'):
        return 'edge_distance'
    if layer.name.startswith('pred_'):
        return 'prediction'
    return 'other'


class SuperpixelWidget(QGroupBox):
    def __init__(self, viewer: napari.Viewer, parent=None):
        super().__init__('Superpixel & Seed Generation', parent)
        self.viewer = viewer
        self._known_predictions = set()

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        self._init_ui()

        if self.viewer is not None:
            self.viewer.layers.events.inserted.connect(
                self.refresh_layer_choices
            )
            self.viewer.layers.events.removed.connect(
                self.refresh_layer_choices
            )
            self.viewer.layers.events.changed.connect(
                self.refresh_layer_choices
            )

        self.refresh_layer_choices()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        form_layout = QFormLayout()

        # 1. Algorithm Selection Dropdown
        self.combo_algorithm = QComboBox()
        self.combo_algorithm.addItems(
            [
                'Distance Watershed',
                'Local Affinity Watershed',
                'Felzenszwalb Superpixels',
                'Seeded Mutex Watershed (elf)',
                'Mutex Watershed (elf)',
                SKELETON_ALGO,
            ]
        )
        self.combo_algorithm.currentIndexChanged.connect(
            self._on_algorithm_changed
        )
        form_layout.addRow('Algorithm:', self.combo_algorithm)

        # 2. Layer Dropdowns
        self.combo_sem_layer = QComboBox()
        self.combo_sem_layer.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        form_layout.addRow('Semantic / Pred Layer:', self.combo_sem_layer)

        # One entry per prediction: all of its affinity layers are used
        # (aff_k<range>_<image> for new models, affH_/affV_ for old ones).
        self.combo_aff = QComboBox()
        self.combo_aff.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        form_layout.addRow('Affinities of:', self.combo_aff)

        # Seeds for the seeded EDT watershed: any image layer (skeleton,
        # edge distance, ...) or a Labels layer
        self.combo_seed = QComboBox()
        self.combo_seed.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo_seed.setToolTip(
            'The "every image" choices need no layer: they use the map of '
            'the image being processed, so a batch can be set up before any '
            'image is predicted.\n'
            'Image layers are thresholded (connected pieces become seeds); '
            'Labels layers are used as seeds directly (one image only).'
        )
        form_layout.addRow('Seed layer:', self.combo_seed)

        # 3. Global Pre-Smoothing Parameter
        self.spin_smooth_sigma = QDoubleSpinBox()
        self.spin_smooth_sigma.setRange(0.0, 10.0)
        self.spin_smooth_sigma.setSingleStep(0.1)
        self.spin_smooth_sigma.setValue(1.0)
        self.spin_smooth_sigma.setToolTip(
            'Gaussian blur sigma applied to semantic maps to reduce noise before segmentation.'
        )
        form_layout.addRow('Pre-Smoothing (Sigma):', self.spin_smooth_sigma)

        self.spin_aff_sigma = QDoubleSpinBox()
        self.spin_aff_sigma.setRange(0.0, 10.0)
        self.spin_aff_sigma.setSingleStep(0.1)
        self.spin_aff_sigma.setValue(1.0)
        self.spin_aff_sigma.setToolTip(
            'Gaussian blur sigma applied to affinity maps to reduce noise before segmentation.'
        )
        form_layout.addRow('Affinity Smoothing (Sigma):', self.spin_aff_sigma)

        self.spin_mask_thresh = QDoubleSpinBox()
        self.spin_mask_thresh.setRange(0.0, 1.0)
        self.spin_mask_thresh.setSingleStep(0.05)
        self.spin_mask_thresh.setValue(0.35)
        form_layout.addRow('Mask Threshold:', self.spin_mask_thresh)

        self.spin_min_cell_size = QSpinBox()
        self.spin_min_cell_size.setRange(0, 1000)
        self.spin_min_cell_size.setValue(15)
        self.spin_min_cell_size.setToolTip(
            'Minimum size of superpixel regions to retain. Smaller regions will be removed.'
        )
        form_layout.addRow('Min Superpixel Size:', self.spin_min_cell_size)

        main_layout.addLayout(form_layout)

        # 4. Stacked Widget for Algorithm-Specific Hyperparameters
        self.param_stack = QStackedWidget()

        # --- Page 0: Distance Watershed Params ---
        page_dist = QWidget()
        layout_dist = QFormLayout(page_dist)
        layout_dist.setContentsMargins(0, 0, 0, 0)

        self.spin_compactness = QDoubleSpinBox()
        self.spin_compactness.setRange(0.0, 10.0)
        self.spin_compactness.setSingleStep(0.01)
        self.spin_compactness.setValue(0.0)
        layout_dist.addRow('Compactness:', self.spin_compactness)

        self.spin_min_dist = QSpinBox()
        self.spin_min_dist.setRange(1, 100)
        self.spin_min_dist.setValue(10)
        layout_dist.addRow('Min Peak Distance:', self.spin_min_dist)

        self.spin_min_peak_height = QDoubleSpinBox()
        self.spin_min_peak_height.setRange(0.0, 10.0)
        self.spin_min_peak_height.setSingleStep(0.1)
        self.spin_min_peak_height.setValue(2.0)
        layout_dist.addRow('Min Peak Height:', self.spin_min_peak_height)

        self.param_stack.addWidget(page_dist)

        # --- Page 1: Local Affinity Watershed Params ---
        page_aff_ws = QWidget()
        layout_aff_ws = QFormLayout(page_aff_ws)
        layout_aff_ws.setContentsMargins(0, 0, 0, 0)

        self.spin_aff_compactness = QDoubleSpinBox()
        self.spin_aff_compactness.setRange(0.0, 10.0)
        self.spin_aff_compactness.setSingleStep(0.01)
        self.spin_aff_compactness.setValue(0.0)
        layout_aff_ws.addRow('Compactness:', self.spin_aff_compactness)

        self.spin_aff_min_dist = QSpinBox()
        self.spin_aff_min_dist.setRange(1, 100)
        self.spin_aff_min_dist.setValue(7)
        layout_aff_ws.addRow('Seed Min Distance:', self.spin_aff_min_dist)

        self.spin_aff_min_peak_height = QDoubleSpinBox()
        self.spin_aff_min_peak_height.setRange(0.0, 10.0)
        self.spin_aff_min_peak_height.setSingleStep(0.1)
        self.spin_aff_min_peak_height.setValue(2.0)
        layout_aff_ws.addRow('Min Peak Height:', self.spin_aff_min_peak_height)

        self.spin_aff_threshold = QDoubleSpinBox()
        self.spin_aff_threshold.setRange(0.0, 1.0)
        self.spin_aff_threshold.setSingleStep(0.05)
        self.spin_aff_threshold.setValue(0.5)
        layout_aff_ws.addRow('Affinity Threshold:', self.spin_aff_threshold)

        self.param_stack.addWidget(page_aff_ws)

        # --- Page 2: Felzenszwalb Params ---
        page_felz = QWidget()
        layout_felz = QFormLayout(page_felz)
        layout_felz.setContentsMargins(0, 0, 0, 0)

        self.spin_felz_scale = QDoubleSpinBox()
        self.spin_felz_scale.setRange(1.0, 2000.0)
        self.spin_felz_scale.setSingleStep(10.0)
        self.spin_felz_scale.setValue(100.0)
        layout_felz.addRow('Scale:', self.spin_felz_scale)

        self.spin_felz_aff_weight = QDoubleSpinBox()
        self.spin_felz_aff_weight.setRange(0.1, 10.0)
        self.spin_felz_aff_weight.setSingleStep(0.1)
        self.spin_felz_aff_weight.setValue(1.0)
        layout_felz.addRow('Affinity Weight:', self.spin_felz_aff_weight)

        self.felz_signal = QComboBox()
        self.felz_signal.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        layout_felz.addRow('Signal layer:', self.felz_signal)

        self.param_stack.addWidget(page_felz)

        # --- Page 3: Mutex seeded Watershed Params ---
        page_smutex = QWidget()
        layout_smutex = QFormLayout(page_smutex)
        layout_smutex.setContentsMargins(0, 0, 0, 0)

        self.spin_smutex_seed_min_distance = QSpinBox()
        self.spin_smutex_seed_min_distance.setRange(1, 100)
        self.spin_smutex_seed_min_distance.setValue(7)
        layout_smutex.addRow(
            'Seed Min Distance:', self.spin_smutex_seed_min_distance
        )

        self.spin_smutex_strides = QSpinBox()
        self.spin_smutex_strides.setRange(1, 16)
        self.spin_smutex_strides.setValue(1)
        layout_smutex.addRow('Attr. Strides:', self.spin_smutex_strides)

        self.check_smutex_randomize_strides = QCheckBox()
        self.check_smutex_randomize_strides.setChecked(False)
        layout_smutex.addRow(
            'Randomize Strides:', self.check_smutex_randomize_strides
        )

        self.spin_smutex_noise_level = QDoubleSpinBox()
        self.spin_smutex_noise_level.setRange(0.0, 1.0)
        self.spin_smutex_noise_level.setSingleStep(0.01)
        self.spin_smutex_noise_level.setValue(0.0)
        layout_smutex.addRow('Noise Level:', self.spin_smutex_noise_level)

        self.smutex_signal = QComboBox()
        self.smutex_signal.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        layout_smutex.addRow('Signal layer:', self.smutex_signal)

        self.param_stack.addWidget(page_smutex)

        # --- Page 4: Mutex  Watershed Params ---
        page_mutex = QWidget()
        layout_mutex = QFormLayout(page_mutex)
        layout_mutex.setContentsMargins(0, 0, 0, 0)

        self.spin_mutex_strides = QSpinBox()
        self.spin_mutex_strides.setRange(1, 16)
        self.spin_mutex_strides.setValue(1)
        layout_mutex.addRow('Attr. Strides:', self.spin_mutex_strides)

        self.check_mutex_randomize_strides = QCheckBox()
        self.check_mutex_randomize_strides.setChecked(False)
        layout_mutex.addRow(
            'Randomize Strides:', self.check_mutex_randomize_strides
        )

        self.spin_mutex_noise_level = QDoubleSpinBox()
        self.spin_mutex_noise_level.setRange(0.0, 1.0)
        self.spin_mutex_noise_level.setSingleStep(0.01)
        self.spin_mutex_noise_level.setValue(0.0)
        layout_mutex.addRow('Noise Level:', self.spin_mutex_noise_level)

        self.mutex_signal = QComboBox()
        self.mutex_signal.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        layout_mutex.addRow('Signal layer:', self.mutex_signal)

        self.param_stack.addWidget(page_mutex)

        # --- Page 5: Skeleton-seeded EDT Watershed Params ---
        page_skel = QWidget()
        layout_skel = QFormLayout(page_skel)
        layout_skel.setContentsMargins(0, 0, 0, 0)

        self.combo_seed_source = QComboBox()
        self.combo_seed_source.addItems(
            [
                'Seed layer',
                'Ridge: convergence (direction field)',
                'Ridge: Sato filter (edge distance)',
                'Ridge: convergence x Sato',
            ]
        )
        self.combo_seed_source.setToolTip(
            'Ridge sources are built from the geo_dist_ and geo_dir_ layers '
            'that belong to the selected prediction layer (pred_<image>); '
            'they follow the middle of each cell.'
        )
        self.combo_seed_source.currentIndexChanged.connect(
            self._on_seed_source_changed
        )
        layout_skel.addRow('Seeds from:', self.combo_seed_source)

        self.spin_ridge_min_dist = QDoubleSpinBox()
        self.spin_ridge_min_dist.setRange(0.0, 1.0)
        self.spin_ridge_min_dist.setSingleStep(0.05)
        self.spin_ridge_min_dist.setValue(0.2)
        self.spin_ridge_min_dist.setToolTip(
            'Ridge sources ignore pixels whose predicted edge distance is '
            'below this (removes the noisy zone next to the walls).'
        )
        layout_skel.addRow(
            'Ridge Min Edge Distance:', self.spin_ridge_min_dist
        )

        self.spin_ridge_sigma = QDoubleSpinBox()
        self.spin_ridge_sigma.setRange(0.0, 10.0)
        self.spin_ridge_sigma.setSingleStep(0.5)
        self.spin_ridge_sigma.setValue(1.0)
        self.spin_ridge_sigma.setToolTip(
            'Smoothing (pixels) of the direction field / edge distance before '
            'the ridge is computed. Raise it for noisy predictions.'
        )
        layout_skel.addRow('Ridge Smoothing (Sigma):', self.spin_ridge_sigma)

        self.spin_skel_threshold = QDoubleSpinBox()
        self.spin_skel_threshold.setRange(0.0, 1.0)
        self.spin_skel_threshold.setSingleStep(0.05)
        self.spin_skel_threshold.setValue(0.5)
        self.spin_skel_threshold.setToolTip(
            'Pixels of the seed layer / ridge map above this value belong to '
            'a seed; each connected piece becomes one cell. Try 0.6-0.8 for '
            'an edge-distance layer or a blobby skeleton, 0.2-0.3 for a '
            'ridge source (switching the source sets a sensible value). '
            'Ignored for Labels layers.'
        )
        layout_skel.addRow('Seed Threshold:', self.spin_skel_threshold)

        self.check_skel_thin = QCheckBox('Thin seeds to lines')
        self.check_skel_thin.setToolTip(
            'Reduce every seed piece to a one-pixel line before the watershed.'
        )
        layout_skel.addRow(self.check_skel_thin)

        self.spin_skel_min_seed = QSpinBox()
        self.spin_skel_min_seed.setRange(1, 1000)
        self.spin_skel_min_seed.setValue(5)
        self.spin_skel_min_seed.setToolTip(
            'Seed pieces with fewer pixels are ignored as noise.'
        )
        layout_skel.addRow('Min Seed Pixels:', self.spin_skel_min_seed)

        self.spin_skel_compactness = QDoubleSpinBox()
        self.spin_skel_compactness.setRange(0.0, 10.0)
        self.spin_skel_compactness.setSingleStep(0.01)
        self.spin_skel_compactness.setValue(0.0)
        layout_skel.addRow('Compactness:', self.spin_skel_compactness)

        self.check_skel_fill = QCheckBox('Label cells without a seed')
        self.check_skel_fill.setChecked(True)
        self.check_skel_fill.setToolTip(
            'Interior regions without a seed become a cell of their own '
            '(seeded at their deepest point) instead of staying empty.'
        )
        layout_skel.addRow(self.check_skel_fill)

        self.param_stack.addWidget(page_skel)

        main_layout.addWidget(self.param_stack)

        # 5. Run Button
        self.btn_run = QPushButton('Generate Superpixels')
        self.btn_run.setStyleSheet(
            'font-weight: bold; background-color: #2b5b84; color: white; padding: 6px;'
        )
        self.btn_run.clicked.connect(self._on_run_clicked)
        register_heavy(self.btn_run)
        main_layout.addWidget(self.btn_run)

        self._on_algorithm_changed(0)

    def _on_algorithm_changed(self, index: int):
        self.param_stack.setCurrentIndex(index)
        # Get selected algorithm name
        selected_algo = self.combo_algorithm.currentText()
        # Get algorithms that require affinity maps
        affinity_algorithms = [
            'Local Affinity Watershed',
            'Felzenszwalb Superpixels',
            'Seeded Mutex Watershed (elf)',
            'Mutex Watershed (elf)',
        ]
        # Check if the selected algorithm requires affinity maps
        uses_affinity = selected_algo in affinity_algorithms
        self.combo_aff.setEnabled(uses_affinity)
        self.spin_aff_sigma.setEnabled(uses_affinity)

        # Get algorithms that require semantic/prediction maps
        semantic_algorithms = [
            'Distance Watershed',
            'Local Affinity Watershed',
            'Seeded Mutex Watershed (elf)',
            SKELETON_ALGO,
        ]
        uses_semantic = selected_algo in semantic_algorithms
        self.combo_sem_layer.setEnabled(uses_semantic)
        self._update_seed_widgets()

    def _update_seed_widgets(self):
        is_seeded = self.combo_algorithm.currentText() == SKELETON_ALGO
        from_layer = self.combo_seed_source.currentIndex() == 0
        self.combo_seed.setEnabled(is_seeded and from_layer)

    def _on_seed_source_changed(self, index: int):
        self._update_seed_widgets()
        # sensible starting thresholds: a ridge map is fragmented by high ones
        self.spin_skel_threshold.setValue(0.5 if index == 0 else 0.25)

    def refresh_layer_choices(self, event=None):
        if self.viewer is None:
            return

        def _update_combo(combo: QComboBox, prefix=None, allow_none=False):
            current_selection = combo.currentText()
            combo.blockSignals(True)
            combo.clear()

            if allow_none:
                combo.addItem('None', userData=None)

            matching_layers = [
                lay
                for lay in self.viewer.layers
                if isinstance(lay, napari.layers.Image)
                and (prefix is None or lay.name.startswith(prefix))
            ]

            for layer in matching_layers:
                combo.addItem(layer.name, userData=layer)

            index = combo.findText(current_selection)
            if index != -1:
                combo.setCurrentIndex(index)

            combo.blockSignals(False)

        def _update_prediction_combo(combo: QComboBox):
            """
            Every image layer can be used; the predictions (pred_*) come first
            and a new prediction is selected automatically.
            """
            current = combo.currentText()
            images = [
                lay
                for lay in self.viewer.layers
                if isinstance(lay, napari.layers.Image)
            ]
            images.sort(key=lambda lay: not lay.name.startswith('pred_'))
            preds = [
                lay.name for lay in images if lay.name.startswith('pred_')
            ]
            new_preds = [n for n in preds if n not in self._known_predictions]
            self._known_predictions = set(preds)
            combo.blockSignals(True)
            combo.clear()
            for layer in images:
                combo.addItem(layer.name, userData=layer)
            pick = new_preds[-1] if new_preds else current
            index = combo.findText(pick)
            combo.setCurrentIndex(index if index != -1 else 0)
            combo.blockSignals(False)

        # Standar layers with selected prfixes
        _update_prediction_combo(self.combo_sem_layer)
        self._refresh_seed_combo()
        current = self.combo_aff.currentText()
        self.combo_aff.blockSignals(True)
        self.combo_aff.clear()
        image_names = [
            lay.name
            for lay in self.viewer.layers
            if isinstance(lay, napari.layers.Image)
        ]
        for source in find_sources(image_names):
            self.combo_aff.addItem(source, userData=source)
        index = self.combo_aff.findText(current)
        if index != -1:
            self.combo_aff.setCurrentIndex(index)
        self.combo_aff.blockSignals(False)

        # Layers that accept None
        _update_combo(self.felz_signal, prefix=None, allow_none=True)
        _update_combo(self.smutex_signal, prefix='pred_', allow_none=True)
        _update_combo(self.mutex_signal, prefix='pred_', allow_none=True)

    def _refresh_seed_combo(self):
        """All image and Labels layers; geometry layers are listed first."""
        current = self.combo_seed.currentText()
        layers = [
            lay
            for lay in self.viewer.layers
            if isinstance(lay, (napari.layers.Image, napari.layers.Labels))
            and not getattr(lay, 'rgb', False)
        ]
        layers.sort(
            key=lambda lay: not lay.name.startswith(('geo_skel_', 'geo_dist_'))
        )
        self.combo_seed.blockSignals(True)
        self.combo_seed.clear()
        for kind, (label, _prefix) in VIRTUAL_SEEDS.items():
            self.combo_seed.addItem(label, userData=kind)
        for layer in layers:
            self.combo_seed.addItem(layer.name, userData=layer)
        index = self.combo_seed.findText(current)
        if index != -1:
            self.combo_seed.setCurrentIndex(index)
        self.combo_seed.blockSignals(False)

    def _seed_choice(self):
        """The kind of a virtual seed choice ('skeleton', ...), None for a layer."""
        data = self.combo_seed.currentData()
        return data if isinstance(data, str) else None

    def _seed_data(self, source_name):
        """Array of the chosen seed layer; a virtual choice is resolved for this image."""
        data = self.combo_seed.currentData()
        if data is None:
            return None
        if not isinstance(data, str):
            return data.data
        name = virtual_seed_layer_name(data, source_name)
        if source_name is None or name not in self.viewer.layers:
            raise ValueError(
                f'There is no layer {name!r} for this image: predict it '
                'with a geometry-head model first (the batch makes it '
                'for every image by itself).'
            )
        return self.viewer.layers[name].data

    def snapshot_params(self) -> dict:
        """Every value the algorithms read from the UI, as one plain dict.

        Take it on the main thread; run_algorithm() can then run anywhere
        (the batch tab runs it in a background thread).
        """

        def signal_kind(combo):
            # Which map the optional 'Signal layer' stands for, so that the
            # batch tab can pick the same kind of map for every image.
            layer = combo.currentData()
            if layer is None:
                return None
            return 'prediction' if layer.name.startswith('pred_') else 'image'

        return {
            'felz_signal_kind': signal_kind(self.felz_signal),
            'smutex_signal_kind': signal_kind(self.smutex_signal),
            'mutex_signal_kind': signal_kind(self.mutex_signal),
            'algo_idx': self.combo_algorithm.currentIndex(),
            'algo_name': self.combo_algorithm.currentText(),
            'sigma': self.spin_smooth_sigma.value(),
            'aff_sigma': self.spin_aff_sigma.value(),
            'mask_thresh': self.spin_mask_thresh.value(),
            'min_cell_size': self.spin_min_cell_size.value(),
            # 0: Distance Watershed
            'min_dist': self.spin_min_dist.value(),
            'min_peak_height': self.spin_min_peak_height.value(),
            'compactness': self.spin_compactness.value(),
            # 1: Local Affinity Watershed
            'aff_compactness': self.spin_aff_compactness.value(),
            'aff_min_dist': self.spin_aff_min_dist.value(),
            'aff_threshold': self.spin_aff_threshold.value(),
            'aff_min_peak_height': self.spin_aff_min_peak_height.value(),
            # 2: Felzenszwalb
            'felz_scale': self.spin_felz_scale.value(),
            'felz_aff_weight': self.spin_felz_aff_weight.value(),
            # 3: Seeded Mutex Watershed
            'smutex_strides': self.spin_smutex_strides.value(),
            'smutex_randomize': self.check_smutex_randomize_strides.isChecked(),
            'smutex_noise': self.spin_smutex_noise_level.value(),
            'smutex_seed_min_distance': self.spin_smutex_seed_min_distance.value(),
            # 4: Mutex Watershed
            'mutex_strides': self.spin_mutex_strides.value(),
            'mutex_randomize': self.check_mutex_randomize_strides.isChecked(),
            'mutex_noise': self.spin_mutex_noise_level.value(),
            # 5: Seeded EDT watershed (any seed layer)
            'ridge_method': RIDGE_SOURCES[
                self.combo_seed_source.currentIndex()
            ],
            'ridge_min_distance': self.spin_ridge_min_dist.value(),
            'ridge_sigma': self.spin_ridge_sigma.value(),
            'seed_kind': self._seed_choice()
            or seed_kind(self.combo_seed.currentData()),
            'seed_layer': (
                '' if self._seed_choice() else self.combo_seed.currentText()
            ),
            'seed_is_labels': isinstance(
                self.combo_seed.currentData(), napari.layers.Labels
            ),
            'seed_threshold': self.spin_skel_threshold.value(),
            'seed_thin': self.check_skel_thin.isChecked(),
            'seed_min_px': self.spin_skel_min_seed.value(),
            'seed_compactness': self.spin_skel_compactness.value(),
            'seed_fill': self.check_skel_fill.isChecked(),
        }

    @classmethod
    def run_algorithm(
        cls,
        params: dict,
        sem_data=None,
        aset=None,
        felz_signal=None,
        smutex_sem=None,
        mutex_sem=None,
        seed_data=None,
        edge_distance=None,
        direction=None,
    ):
        """Runs the algorithm chosen in ``params`` (see snapshot_params).

        sem_data   semantic (wall) prediction, used by algorithms 0 and 1
        aset       AffinitySet, used by algorithms 1-4
        felz_signal / smutex_sem / mutex_sem   optional extra maps
        seed_data  seed layer of algorithm 5: a map (thresholded) or, when
                   params['seed_is_labels'], an integer label image
        Returns the superpixel labels; raises ValueError when an input the
        algorithm needs is missing.
        """
        algo_idx = params['algo_idx']
        sigma = params['sigma']
        aff_sigma = params['aff_sigma']

        if algo_idx == 0:  # Distance Watershed
            if sem_data is None:
                raise ValueError('Semantic prediction layer required.')
            return cls._compute_distance_watershed(
                sem_data,
                min_distance=params['min_dist'],
                threshold=params['mask_thresh'],
                sigma=sigma,
                min_peak_height=params['min_peak_height'],
                compactness=params['compactness'],
                min_cell_size=params['min_cell_size'],
                fill_holes=False,
            )

        if algo_idx == 5:  # Skeleton-seeded EDT watershed (geometry head)
            if sem_data is None:
                raise ValueError('Semantic prediction layer required.')
            ridge = params.get('ridge_method')
            if ridge is None and seed_data is None:
                raise ValueError(
                    'A seed layer is required (for example geo_skel_* or '
                    'geo_dist_*, made by models with a geometry head).'
                )
            as_labels = params['seed_is_labels'] and ridge is None
            return seeded_edt_watershed(
                sem_data,
                None if as_labels else seed_data,
                seed_labels=seed_data if as_labels else None,
                ridge_method=ridge,
                edge_distance=edge_distance,
                direction=direction,
                ridge_sigma=params.get('ridge_sigma', 1.0),
                ridge_min_distance=params.get('ridge_min_distance', 0.2),
                wall_threshold=params['mask_thresh'],
                sigma=sigma,
                seed_threshold=params['seed_threshold'],
                thin_seeds=params['seed_thin'],
                min_seed_px=params['seed_min_px'],
                fill_unseeded=params['seed_fill'],
                min_cell_size=params['min_cell_size'],
                compactness=params['seed_compactness'],
            )

        if aset is None:
            raise ValueError('Affinity layers are required.')

        if algo_idx == 1:  # Local Affinity Watershed
            return cls._compute_affinity_watershed(
                None,
                None,
                boundary_map=boundary_magnitude(aset),
                sem_mask=sem_data,
                compactness=params['aff_compactness'],
                min_distance=params['aff_min_dist'],
                threshold=params['mask_thresh'],
                aff_threshold=params['aff_threshold'],
                min_cell_size=params['min_cell_size'],
                sigma=sigma,
                aff_sigma=aff_sigma,
                min_peak_height=params['aff_min_peak_height'],
            )

        if algo_idx == 2:  # Felzenszwalb Superpixels
            return cls._compute_felzenszwalb(
                None,
                None,
                boundary_mag=boundary_magnitude(aset),
                scale=params['felz_scale'],
                aff_sigma=aff_sigma,
                sigma=sigma,
                min_size=params['min_cell_size'],
                signal_or_sem=felz_signal,
                affinity_weight=params['felz_aff_weight'],
                bg_threshold=params['mask_thresh'],
            )

        if algo_idx == 3:  # Mutex seeded Watershed
            mutex_fn = (
                cls._compute_mutex_watershed_seeded
                if aset.legacy
                else cls._compute_mutex_multi_seeded
            )
            return mutex_fn(
                *cls._mutex_affinity_args(aset),
                semantic_map=smutex_sem,
                strides=params['smutex_strides'],
                randomize_strides=params['smutex_randomize'],
                noise_level=params['smutex_noise'],
                min_cell_size=params['min_cell_size'],
                sigma=sigma,
                aff_sigma=aff_sigma,
                seed_min_distance=params['smutex_seed_min_distance'],
                mask_threshold=params['mask_thresh'],
            )

        if algo_idx == 4:  # Mutex Watershed
            mutex_fn = (
                cls._compute_mutex_watershed
                if aset.legacy
                else cls._compute_mutex_multi
            )
            return mutex_fn(
                *cls._mutex_affinity_args(aset),
                semantic_map=mutex_sem,
                strides=params['mutex_strides'],
                randomize_strides=params['mutex_randomize'],
                noise_level=params['mutex_noise'],
                min_cell_size=params['min_cell_size'],
                sigma=sigma,
                aff_sigma=aff_sigma,
                mask_threshold=params['mask_thresh'],
            )

        raise ValueError(f'Unknown superpixel algorithm index {algo_idx}')

    @busy_handler('btn_run', 'Generating superpixels...')
    def _on_run_clicked(self):
        params = self.snapshot_params()
        algo_name = params['algo_name']

        sem_layer = self.combo_sem_layer.currentData()

        # All affinity layers of the chosen prediction, as one object
        aset = None
        source = self.combo_aff.currentData()
        if source is not None:
            try:
                aset = gather(list(self.viewer.layers), source)
            except ValueError as e:
                print(f'[w-seg] Error: {e}')
                return

        if self.viewer:
            self.viewer.status = f'[w-seg] Computing {algo_name}...'

        def _data(combo):
            layer = combo.currentData()
            return layer.data if layer is not None else None

        geo_args = {}
        if params['algo_name'] == SKELETON_ALGO and params['ridge_method']:
            if sem_layer is None:
                print('[w-seg] Error: select the prediction layer (pred_*).')
                return
            source_name = sem_layer.name.replace('pred_', '', 1)
            names = (f'geo_dist_{source_name}', f'geo_dir_{source_name}')
            missing = [n for n in names if n not in self.viewer.layers]
            if missing:
                print(
                    f'[w-seg] Error: ridge seeds need the layers {missing}. '
                    'They are created when a model with a geometry head '
                    'predicts this image.'
                )
                return
            geo_args = {
                'edge_distance': self.viewer.layers[names[0]].data,
                'direction': rgb_to_direction(
                    self.viewer.layers[names[1]].data
                ),
            }

        try:
            image_name = (
                sem_layer.name.replace('pred_', '', 1)
                if sem_layer is not None
                else (aset.source if aset is not None else None)
            )
            superpixels = self.run_algorithm(
                params,
                sem_data=sem_layer.data if sem_layer is not None else None,
                aset=aset,
                felz_signal=_data(self.felz_signal),
                smutex_sem=_data(self.smutex_signal),
                mutex_sem=_data(self.mutex_signal),
                seed_data=(
                    self._seed_data(image_name)
                    if params['algo_name'] == SKELETON_ALGO
                    else None
                ),
                **geo_args,
            )
        except ValueError as e:
            print(f'[w-seg] Error: {e}')
            return

        if superpixels is None:
            if self.viewer:
                self.viewer.status = f'[w-seg] Failed to generate {algo_name}.'
            return

        # Determine reference input layer for spatial coordinate alignment
        ref_layer = sem_layer
        if ref_layer is None and aset is not None:
            ref_layer = next(
                lay
                for lay in self.viewer.layers
                if lay.name.startswith(('aff_k', 'affH_', 'affV_'))
                and lay.name.endswith(aset.source)
            )
        layer_scale = ref_layer.scale
        layer_translate = ref_layer.translate

        source_name = (
            sem_layer.name.replace('pred_', '')
            if sem_layer
            else (aset.source if aset is not None else 'result')
        )
        layer_name = f'sp_{source_name}'

        # Update existing layer or create new labels layer with scale & translate
        if layer_name in self.viewer.layers:
            existing_layer = self.viewer.layers[layer_name]
            existing_layer.data = superpixels
            existing_layer.scale = layer_scale
            existing_layer.translate = layer_translate
            existing_layer.refresh()
        else:
            self.viewer.add_labels(
                superpixels,
                name=layer_name,
                opacity=0.7,
                scale=layer_scale,
                translate=layer_translate,
            )

        if self.viewer:
            self.viewer.status = (
                f'[w-seg] Created superpixel layer: {layer_name}'
            )

    # ------------------ Core Algorithms ------------------

    @staticmethod
    def _compute_distance_watershed(
        semantic_map: np.ndarray,
        min_distance: int = 10,
        threshold: float = 0.35,
        sigma: float = 1.0,
        min_peak_height: float = 2.0,  # Ignore peaks near borders/noise
        compactness: float = 0.0,  # Smoother cell shapes (>0)
        min_cell_size: int = 15,  # Remove tiny spurious labels
        fill_holes: bool = True,  # Prevent internal false peaks
    ) -> np.ndarray:
        """Enhanced distance watershed with morph-cleaning and vectorized seeding."""
        sem_clean = np.squeeze(semantic_map).astype(np.float32)
        # Smooth the semantic map to reduce noise and small artifacts
        if sigma > 0:
            sem_clean = ndi.gaussian_filter(sem_clean, sigma=sigma)
        # Threshold to create a binary mask of cell interiors
        cell_interiors = sem_clean < threshold

        if not np.any(cell_interiors):
            return np.zeros_like(sem_clean, dtype=np.uint64)

        # Distance Transform
        print('[w-seg] Computing distance transform for seed generation...')
        distance = ndi.distance_transform_edt(cell_interiors)

        # Local Maxima with height threshold
        coords = peak_local_max(
            distance,
            min_distance=min_distance,
            threshold_abs=min_peak_height,
            labels=cell_interiors,
            exclude_border=False,
        )

        if len(coords) == 0:
            return np.zeros_like(sem_clean, dtype=np.uint64)

        # Fast Vectorized Marker Placement
        seeds = np.zeros(distance.shape, dtype=bool)
        seeds[tuple(coords.T)] = True
        markers, _ = ndi.label(seeds)
        print('[w-seg] Running distance watershed segmentation...')
        # Compact Watershed
        ws_labels = watershed(
            -distance,
            markers=markers,
            mask=cell_interiors,
            compactness=compactness,
        )

        # Post-processing
        # Max size is the threshold that removes objects smaller than
        # **or equal to** its value, while the previous parameter called min_size
        #  only removed smaller ones. Min cell size is used for clarity
        if min_cell_size > 0:
            ws_labels = remove_small_objects_safe(
                ws_labels, max_size=min_cell_size
            )
        ws_labels = relabel_sequential(ws_labels)[0]
        return ws_labels.astype(np.uint64)

    @staticmethod
    def _compute_affinity_watershed(
        aff_h: np.ndarray,
        aff_v: np.ndarray,
        sem_mask: np.ndarray,
        compactness: float,
        min_distance: int,
        boundary_map: np.ndarray = None,
        threshold: float = 0.5,
        aff_threshold: float = 0.5,
        min_cell_size: int = 15,
        sigma: float = 1.0,
        aff_sigma: float = 1.0,
        min_peak_height: float = 2.0,
    ) -> np.ndarray:
        """
        Local affinity watershed using directional affinity vectors.
        Pass either aff_h and aff_v (old models) or a ready boundary_map
        (see _affinity.boundary_magnitude).
        """
        if boundary_map is None:
            aff_h_clean = np.squeeze(aff_h).astype(np.float32)
            aff_v_clean = np.squeeze(aff_v).astype(np.float32)
            # Compute boundary map as the magnitude of the affinity vectors
            boundary_map = np.sqrt(
                (1.0 - aff_h_clean) ** 2 + (1.0 - aff_v_clean) ** 2
            )
        # Normalize boundary map to [0, 1] range
        boundary_norm = boundary_map / (boundary_map.max() + 1e-8)
        # Apply Gaussian smoothing to the boundary map to reduce noise and small artifacts
        if aff_sigma > 0:
            boundary_norm = ndi.gaussian_filter(boundary_norm, sigma=aff_sigma)
        # Normalize to strictly [0, 1] range safely
        b_max = boundary_norm.max()
        if b_max > 0:
            boundary_norm /= b_max
        # Apply Gaussian smoothing to the semantic mask to reduce noise and small artifacts
        if sem_mask is not None:
            sem_mask = np.squeeze(sem_mask).astype(np.float32)
            if sigma > 0:
                sem_mask = ndi.gaussian_filter(sem_mask, sigma=sigma)

        # Threshold to create a binary mask of cell interiors (low boundary probability)
        interior_mask = boundary_norm < aff_threshold
        if sem_mask is not None:
            sem_mask = sem_mask < threshold
        else:  # no semantic layer selected: no extra masking
            sem_mask = np.ones(boundary_norm.shape, dtype=bool)
        # Return empty if no interior regions are found
        if not np.any(interior_mask):
            return np.zeros_like(boundary_map, dtype=np.uint64)

        # Compute distance transform of the interior mask to find seed locations
        print('[w-seg] Computing distance transform for seed generation...')
        distance = ndi.distance_transform_edt(interior_mask)
        # Find local maxima in the distance map to use as markers for watershed
        coords = peak_local_max(
            distance,
            min_distance=min_distance,
            threshold_abs=min_peak_height,
            labels=interior_mask,
            exclude_border=False,
        )
        if len(coords) == 0:
            return np.zeros_like(boundary_map, dtype=np.uint64)

        # Fast Vectorized Marker Placement
        seeds = np.zeros(distance.shape, dtype=bool)
        seeds[tuple(coords.T)] = True
        markers, _ = ndi.label(seeds)
        print('[w-seg] Running watershed segmentation...')
        ws_labels = watershed(
            boundary_norm,
            markers=markers,
            mask=sem_mask,
            compactness=compactness,
        )
        # Remove small objects from the watershed labels to clean up spurious regions
        if min_cell_size > 0:
            ws_labels = remove_small_objects_safe(
                ws_labels, max_size=min_cell_size
            )
        ws_labels = relabel_sequential(ws_labels)[0]
        print('[w-seg] Watershed segmentation completed.')
        return ws_labels.astype(np.uint64)

    @staticmethod
    def _compute_felzenszwalb(
        aff_h: np.ndarray,
        aff_v: np.ndarray,
        scale: float = 100.0,
        aff_sigma: float = 0.8,
        sigma: float = 0.8,
        min_size: int = 20,
        signal_or_sem=None,  # 1-channel or 3-channel (RGB) array/layer
        affinity_weight: float = 1.5,  # Strength of boundary walls added to image
        bg_threshold: float = None,
        boundary_mag: np.ndarray = None,  # ready boundary map (new models)
    ) -> np.ndarray:
        """
        Felzenszwalb segmentation with blended boundary magnitude support.
        Pass either aff_h and aff_v (old models) or a ready boundary_mag
        (see _affinity.boundary_magnitude).
        """

        if hasattr(signal_or_sem, 'data'):
            signal_data = signal_or_sem.data
        else:
            signal_data = signal_or_sem

        # 2./3. Convert Affinities to an isotropic boundary magnitude
        # (0 = interior, 1 = boundary), unless one was passed in
        if boundary_mag is None:
            aff_h_clean = np.squeeze(
                aff_h.data if hasattr(aff_h, 'data') else aff_h
            ).astype(np.float32)
            aff_v_clean = np.squeeze(
                aff_v.data if hasattr(aff_v, 'data') else aff_v
            ).astype(np.float32)
            b_h = 1.0 - np.clip(aff_h_clean, 0.0, 1.0)
            b_v = 1.0 - np.clip(aff_v_clean, 0.0, 1.0)
            boundary_mag = np.sqrt(0.5 * (b_h**2 + b_v**2))

        # 4. Process Signal / Semantic Input
        if signal_data is not None:
            sig_clean = np.squeeze(signal_data).astype(np.float32)
            if sigma > 0:
                sig_clean = ndi.gaussian_filter(sig_clean, sigma=sigma)
            # Normalize signal/semantic map to [0, 1]
            sig_min, sig_max = sig_clean.min(), sig_clean.max()
            if sig_max > sig_min:
                sig_norm = (sig_clean - sig_min) / (sig_max - sig_min)
            else:
                sig_norm = np.zeros_like(sig_clean)

            # Blend boundary magnitude directly into signal channel(s)
            # For RGB (M, N, 3), broadcast boundary_mag along the channel axis
            if sig_norm.ndim == 3 and sig_norm.shape[-1] == 3:
                boundary_weight = affinity_weight * boundary_mag
                feature_stack = sig_norm + boundary_weight[..., np.newaxis]
                channel_axis = -1
            else:
                # 1-channel grayscale or semantic map
                # Ivert signal channel if it's a semantic map (0 = interior, 1 = boundary)
                sig_norm = 1.0 - sig_norm
                feature_stack = sig_norm + (affinity_weight * boundary_mag)
                channel_axis = None
        else:
            # Fallback: Just use the boundary magnitude map
            feature_stack = boundary_mag
            channel_axis = None
        print('[w-seg] Running Felzenszwalb segmentation...')
        # 5. Run Felzenszwalb
        labels = felzenszwalb(
            feature_stack,
            scale=scale,
            sigma=aff_sigma,
            min_size=min_size,
            channel_axis=channel_axis,
        )

        # 6. Optional Background Masking
        if bg_threshold is not None and signal_data is not None:
            if sig_norm.ndim == 3:
                bg_mask = sig_norm.mean(axis=-1) < bg_threshold
            else:
                bg_mask = sig_norm < bg_threshold
            labels[bg_mask] = 0
        labels = relabel_sequential(labels)[0]
        return labels.astype(np.uint64)

    @staticmethod
    def _mutex_affinity_args(aset):
        """Old models: (affH, affV) arrays for the original mutex functions; new models: the AffinitySet."""
        if aset.legacy:
            return (aset.data[0], aset.data[1])
        return (aset,)

    @staticmethod
    def _mutex_multi_core(
        aset: AffinitySet,
        semantic_map,
        strides: int,
        randomize_strides: bool,
        noise_level: float,
        min_cell_size: int,
        sigma: float,
        aff_sigma: float,
        mask_threshold: float,
        seed_min_distance=None,
    ) -> np.ndarray:
        """
        Mutex watershed for new models (any ranges and directions).

        Attractive edges: nearest neighbours, strength from the predicted wall
        map (or, without one, from the affinities' boundary magnitude).
        Repulsive edges: every affinity channel (short and long range),
        weight 1 - affinity. With seed_min_distance the seeded variant is used.
        See _affinity.mutex_inputs.
        """
        try:
            from elf.segmentation.mutex_watershed import (
                mutex_watershed,
                mutex_watershed_with_seeds,
            )
        except ImportError:
            print('[w-seg] Error: elf module is required for Mutex Watershed.')
            return None

        if len(aset.ranges()) < 2 and aset.legacy is False:
            print(
                '[w-seg] Note: only one affinity range found; mutex watershed works best with a short and a long range.'
            )

        data = aset.data
        if aff_sigma > 0:
            data = np.stack(
                [ndi.gaussian_filter(c, sigma=aff_sigma) for c in data]
            ).astype(np.float32)
        smoothed = AffinitySet(aset.source, aset.offsets, data, aset.legacy)

        if semantic_map is not None:
            # Semantic map: cell interior low (0), cell wall high (1)
            wall = np.squeeze(semantic_map).astype(np.float32)
            if sigma > 0:
                wall = ndi.gaussian_filter(wall, sigma=sigma)
        else:
            wall = boundary_magnitude(smoothed)
        fg_mask = wall < mask_threshold
        if not np.any(fg_mask):
            return np.zeros(fg_mask.shape, dtype=np.uint64)

        affs, offsets = mutex_inputs(smoothed, wall)
        strides_arg = [strides, strides]

        if seed_min_distance is None:
            print('[w-seg] Executing Mutex Watershed...')
            labels = mutex_watershed(
                affs=affs,
                offsets=offsets,
                strides=strides_arg,
                randomize_strides=randomize_strides,
                mask=fg_mask,
                noise_level=noise_level,
            )
        else:
            print('[w-seg] Generating seeds for Mutex Watershed...')
            dist_map = ndi.distance_transform_edt(fg_mask)
            coords = peak_local_max(
                dist_map, min_distance=seed_min_distance, labels=fg_mask
            )
            seeds = np.zeros(fg_mask.shape, dtype=np.uint64)
            for idx, (r, c) in enumerate(coords, start=1):
                seeds[r, c] = idx
            if seeds.max() == 0:
                return np.zeros(fg_mask.shape, dtype=np.uint64)
            print('[w-seg] Executing Mutex Watershed with seeds...')
            labels = mutex_watershed_with_seeds(
                affs=affs,
                offsets=offsets,
                seeds=seeds,
                strides=strides_arg,
                randomize_strides=randomize_strides,
                mask=fg_mask,
                noise_level=noise_level,
            )

        labels[~fg_mask] = 0
        if min_cell_size > 0:
            labels = remove_small_objects_safe(labels, max_size=min_cell_size)
        labels = relabel_sequential(labels)[0]
        print('[w-seg] Mutex Watershed completed')
        return labels.astype(np.uint64)

    @staticmethod
    def _compute_mutex_multi(
        aset: AffinitySet,
        semantic_map: np.ndarray = None,
        strides: int = 1,
        randomize_strides: bool = False,
        noise_level: float = 0.0,
        min_cell_size: int = 15,
        sigma: float = 1.0,
        aff_sigma: float = 1.0,
        mask_threshold: float = 0.5,
    ) -> np.ndarray:
        """Mutex watershed on a new-model AffinitySet."""
        return SuperpixelWidget._mutex_multi_core(
            aset,
            semantic_map,
            strides,
            randomize_strides,
            noise_level,
            min_cell_size,
            sigma,
            aff_sigma,
            mask_threshold,
        )

    @staticmethod
    def _compute_mutex_multi_seeded(
        aset: AffinitySet,
        semantic_map: np.ndarray = None,
        strides: int = 1,
        randomize_strides: bool = False,
        noise_level: float = 0.0,
        min_cell_size: int = 15,
        sigma: float = 1.0,
        aff_sigma: float = 1.0,
        seed_min_distance: int = 7,
        mask_threshold: float = 0.5,
    ) -> np.ndarray:
        """Seeded mutex watershed on a new-model AffinitySet."""
        return SuperpixelWidget._mutex_multi_core(
            aset,
            semantic_map,
            strides,
            randomize_strides,
            noise_level,
            min_cell_size,
            sigma,
            aff_sigma,
            mask_threshold,
            seed_min_distance=seed_min_distance,
        )

    @staticmethod
    def _compute_mutex_watershed_seeded(
        aff_h: np.ndarray,
        aff_v: np.ndarray,
        semantic_map: np.ndarray = None,
        strides: int = 1,
        randomize_strides: bool = False,
        noise_level: float = 0.0,
        min_cell_size: int = 15,
        return_graph: bool = False,
        sigma: float = 1.0,
        aff_sigma: float = 1.0,
        seed_min_distance: int = 7,
        mask_threshold: float = 0.5,
    ) -> np.ndarray:
        """Seeded Mutex Watershed with corrected attractive channel inversion."""
        try:
            from elf.segmentation.mutex_watershed import (
                mutex_watershed_with_seeds,
            )
        except ImportError:
            print('[w-seg] Error: elf module is required for Mutex Watershed.')
            return None

        # Squeeze and float32 cast
        aff_h_clean = np.squeeze(aff_h).astype(np.float32)
        aff_v_clean = np.squeeze(aff_v).astype(np.float32)

        if aff_sigma > 0:
            aff_h_clean = ndi.gaussian_filter(aff_h_clean, sigma=aff_sigma)
            aff_v_clean = ndi.gaussian_filter(aff_v_clean, sigma=aff_sigma)
        print('[w-seg] Generating seeds and mask for Mutex Watershed...')
        # 1. Masking & Seeds
        if semantic_map is not None:
            # Semantic map has cell interior as low values (0) and cell wall as high values (1)
            sem_clean = np.squeeze(semantic_map).astype(np.float32)
            if sigma > 0:
                sem_clean = ndi.gaussian_filter(sem_clean, sigma=sigma)
            fg_mask = sem_clean < mask_threshold
        else:
            sem_clean = 1.0 - ((aff_h_clean + aff_v_clean) / 2.0)
            fg_mask = sem_clean < mask_threshold

        # Seeds from distance transform on cell interior mask
        dist_map = ndi.distance_transform_edt(fg_mask)
        coords = peak_local_max(
            dist_map, min_distance=seed_min_distance, labels=fg_mask
        )

        seeds = np.zeros(fg_mask.shape, dtype=np.uint64)
        for idx, (r, c) in enumerate(coords, start=1):
            seeds[r, c] = idx

        if seeds.max() == 0:
            return np.zeros_like(fg_mask, dtype=np.uint64)

        # 2. Offsets (2 Attractive + 2 Repulsive)
        offsets = [
            [0, 1],  # Channel 0: Horizontal attractive (+X)
            [1, 0],  # Channel 1: Vertical attractive (+Y)
            [0, 8],  # Channel 2: Horizontal repulsive (+X, k=8)
            [8, 0],  # Channel 3: Vertical repulsive (+Y, k=8)
        ]

        # 3. Channel Pre-processing
        # Because elf internal code executes: affs[:2] = 1 - affs[:2]
        # We pass (1.0 - aff) so elf converts it back to 1.0 = interior
        att_h = 1.0 - aff_h_clean
        att_v = 1.0 - aff_v_clean

        # Repulsive channels expect boundary probability (1.0 = wall)
        rep_h = sem_clean / (sem_clean.max() + 1e-8)
        rep_v = sem_clean / (sem_clean.max() + 1e-8)

        affs_stacked = np.stack([att_h, att_v, rep_h, rep_v], axis=0)
        affs_input = np.ascontiguousarray(affs_stacked, dtype=np.float32)
        print('[w-seg] Executing Mutex Watershed with seeds...')
        # Execute Mutex Watershed
        labels = mutex_watershed_with_seeds(
            affs=affs_input,
            offsets=offsets,
            seeds=seeds,
            strides=[strides, strides],
            randomize_strides=randomize_strides,
            mask=fg_mask,
            noise_level=noise_level,
            return_graph=return_graph,
        )

        # Zero out background / cell wall region
        labels[~fg_mask] = 0

        if min_cell_size > 0:
            labels = remove_small_objects_safe(labels, max_size=min_cell_size)
        labels = relabel_sequential(labels)[0]
        '[w-seg] Mutex Watershed completed'
        return labels.astype(np.uint64)

    @staticmethod
    def _compute_mutex_watershed(
        aff_h: np.ndarray,
        aff_v: np.ndarray,
        semantic_map: np.ndarray = None,
        strides: int = 1,
        randomize_strides: bool = False,
        noise_level: float = 0.0,
        min_cell_size: int = 15,
        return_graph: bool = False,
        sigma: float = 1.0,
        aff_sigma: float = 1.0,
        mask_threshold: float = 0.5,
    ) -> np.ndarray:
        """Seeded Mutex Watershed with corrected attractive channel inversion."""
        try:
            from elf.segmentation.mutex_watershed import mutex_watershed
        except ImportError:
            print('[w-seg] Error: elf module is required for Mutex Watershed.')
            return None

        # Squeeze and float32 cast
        aff_h_clean = np.squeeze(aff_h).astype(np.float32)
        aff_v_clean = np.squeeze(aff_v).astype(np.float32)

        if aff_sigma > 0:
            aff_h_clean = ndi.gaussian_filter(aff_h_clean, sigma=aff_sigma)
            aff_v_clean = ndi.gaussian_filter(aff_v_clean, sigma=aff_sigma)
        print('[w-seg] Generating seeds and mask for Mutex Watershed...')
        # 1. Masking & Seeds
        if semantic_map is not None:
            # Semantic map has cell interior as low values (0) and cell wall as high values (1)
            sem_clean = np.squeeze(semantic_map).astype(np.float32)
            if sigma > 0:
                sem_clean = ndi.gaussian_filter(sem_clean, sigma=sigma)
            fg_mask = sem_clean < mask_threshold
        else:
            sem_clean = 1.0 - ((aff_h_clean + aff_v_clean) / 2.0)
            fg_mask = sem_clean < mask_threshold

        # 2. Offsets (2 Attractive + 2 Repulsive)
        offsets = [
            [0, 1],  # Channel 0: Horizontal attractive (+X)
            [1, 0],  # Channel 1: Vertical attractive (+Y)
            [0, 8],  # Channel 2: Horizontal repulsive (+X, k=8)
            [8, 0],  # Channel 3: Vertical repulsive (+Y, k=8)
        ]

        # 3. Channel Pre-processing
        # Because elf internal code executes: affs[:2] = 1 - affs[:2]
        # We pass (1.0 - aff) so elf converts it back to 1.0 = interior
        att_h = 1.0 - aff_h_clean
        att_v = 1.0 - aff_v_clean

        # Repulsive channels expect boundary probability (1.0 = wall)
        rep_h = sem_clean / (sem_clean.max() + 1e-8)
        rep_v = sem_clean / (sem_clean.max() + 1e-8)

        affs_stacked = np.stack([att_h, att_v, rep_h, rep_v], axis=0)
        affs_input = np.ascontiguousarray(affs_stacked, dtype=np.float32)
        print('[w-seg] Executing Mutex Watershed with seeds...')
        # Execute Mutex Watershed
        labels = mutex_watershed(
            affs=affs_input,
            offsets=offsets,
            strides=[strides, strides],
            randomize_strides=randomize_strides,
            mask=fg_mask,
            noise_level=noise_level,
        )

        # Zero out background / cell wall region
        labels[~fg_mask] = 0

        if min_cell_size > 0:
            labels = remove_small_objects_safe(labels, max_size=min_cell_size)
        labels = relabel_sequential(labels)[0]
        '[w-seg] Mutex Watershed completed'
        return labels.astype(np.uint64)

    def get_settings(self):
        selected_algo = self.combo_algorithm.currentText()

        # Base settings common to all algorithms
        settings = {
            'sp_algorithm': selected_algo,
            'sp_affinity_smoothing_sigma': self.spin_aff_sigma.value(),
            'sp_mask_threshold': self.spin_mask_thresh.value(),
            'sp_min_size': self.spin_min_cell_size.value(),
        }

        # Algorithm-specific parameters merged directly into top-level dict
        if selected_algo == 'Distance Watershed':
            settings.update(
                {
                    'sp_compactness': self.spin_compactness.value(),
                    'sp_min_distance': self.spin_min_dist.value(),
                    'sp_min_peak_height': self.spin_min_peak_height.value(),
                }
            )
        elif selected_algo == 'Local Affinity Watershed':
            settings.update(
                {
                    'sp_compactness': self.spin_aff_compactness.value(),
                    'sp_min_distance': self.spin_aff_min_dist.value(),
                    'sp_min_peak_height': self.spin_aff_min_peak_height.value(),
                    'sp_affinity_threshold': self.spin_aff_threshold.value(),
                }
            )
        elif selected_algo == 'Felzenszwalb Superpixels':
            settings.update(
                {
                    'sp_scale': self.spin_felz_scale.value(),
                    'sp_affinity_weight': self.spin_felz_aff_weight.value(),
                }
            )
        elif selected_algo == 'Seeded Mutex Watershed (elf)':
            settings.update(
                {
                    'sp_seed_min_distance': self.spin_smutex_seed_min_distance.value(),
                    'sp_strides': self.spin_smutex_strides.value(),
                    'sp_randomize_strides': self.check_smutex_randomize_strides.isChecked(),
                    'sp_noise_level': self.spin_smutex_noise_level.value(),
                }
            )
        elif selected_algo == SKELETON_ALGO:
            settings.update(
                {
                    'sp_seed_source': self.combo_seed_source.currentText(),
                    'sp_ridge_min_distance': self.spin_ridge_min_dist.value(),
                    'sp_ridge_sigma': self.spin_ridge_sigma.value(),
                    'sp_seed_layer': self.combo_seed.currentText(),
                    'sp_seed_threshold': self.spin_skel_threshold.value(),
                    'sp_thin_seeds': self.check_skel_thin.isChecked(),
                    'sp_min_seed_pixels': self.spin_skel_min_seed.value(),
                    'sp_compactness': self.spin_skel_compactness.value(),
                    'sp_fill_unseeded': self.check_skel_fill.isChecked(),
                }
            )
        elif selected_algo == 'Mutex Watershed (elf)':
            settings.update(
                {
                    'sp_strides': self.spin_mutex_strides.value(),
                    'sp_randomize_strides': self.check_mutex_randomize_strides.isChecked(),
                    'sp_noise_level': self.spin_mutex_noise_level.value(),
                }
            )

        return settings
