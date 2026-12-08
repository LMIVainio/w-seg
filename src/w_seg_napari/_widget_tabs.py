import sys
from pathlib import Path

import napari
from qtpy.QtCore import QSize, Qt, Signal
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import w_seg_napari._wsegutils as w
from w_seg_napari import _example_data as ex
from w_seg_napari._batch_widget import BatchTabWidget
from w_seg_napari._busy import busy_handler, register_heavy
from w_seg_napari._cell_classification_widget import CellClassificationWidget
from w_seg_napari._combine_layers_widget import (
    create_blend_widget,
    create_border_merge_widget,
    create_cleanup_widget,
    create_inflate_widget,
    create_label_combine_widget,
)
from w_seg_napari._gasp_widget import GaspWidget
from w_seg_napari._label_selector_widget import LabelSelectorWidget
from w_seg_napari._morphology_widget import MorphologyWidget
from w_seg_napari._review_widget import ReviewFlaggedWidget
from w_seg_napari._ROI_selection_widget import (
    LineLabelSelectionWidget,
    ROISelectionWidget,
)
from w_seg_napari._superpixel_widget import SuperpixelWidget
from w_seg_napari._w_net_widget import WNetWidget
from w_seg_napari._wsegutils import CurationWidget

# Import your widget instantiators / utilities
# import w_seg_napari._wsegutils as w


class Tab1Pipeline(QScrollArea):
    example_requested = Signal()  # the "open example" button was pressed

    def __init__(self, viewer: napari.Viewer, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Ensure scrollbar only appears when content actually overflows
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidgetResizable(True)

        self.device = w.get_device()
        self.model_state = {'generator': None, 'device': self.device}
        self.loaded_weights = 'No weights loaded'

        # Build UI
        container = QWidget()
        container.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.MinimumExpanding
        )
        layout = QVBoxLayout(container)

        # Instantiate Sub-widgets
        selected_generator = self.model_state['generator']
        self.w_net_widget = WNetWidget(
            viewer=self.viewer,
            generator=selected_generator,
            device=self.device,
        )
        self.superpixel_widget = SuperpixelWidget(viewer=self.viewer)
        self.gasp_widget = GaspWidget(viewer=self.viewer)

        layout.addWidget(self._build_example_group())
        layout.addWidget(self._build_model_group())
        layout.addWidget(self.w_net_widget)
        layout.addWidget(self.superpixel_widget)
        layout.addWidget(self.gasp_widget)
        layout.addStretch()

        container.setLayout(layout)
        self.setWidget(container)

    # Ugly size hint override on windows - it should fallback on default on other systems
    def sizeHint(self) -> QSize:
        if sys.platform == 'win32':
            return QSize(400, 1200)
        return super().sizeHint()

    def _build_example_group(self) -> QGroupBox:
        group = QGroupBox('Example data')
        layout = QVBoxLayout()
        self.btn_example = QPushButton('Open example image (Arabidopsis root)')
        self.btn_example.setToolTip(
            'Opens an Arabidopsis root cross section that goes with the '
            'Arabidopsis root model, and asks if you also want to load the '
            'example cell classifier (tab 4). Pick the model '
            f'"{ex.MODEL_HINT}" below and load it to try the pipeline.'
        )
        self.btn_example.clicked.connect(self.example_requested.emit)
        layout.addWidget(self.btn_example)
        group.setLayout(layout)
        return group

    def _build_model_group(self) -> QGroupBox:
        model_group = QGroupBox('Model & Weights Selection')
        layout = QVBoxLayout()

        self.combo_weights = QComboBox()
        self._populate_weights()

        self.btn_browse = QPushButton('📂 Add model bundle folder...')
        self.btn_browse.setToolTip(
            'A model bundle is a folder with model.keras and config.json, '
            'written by the training code. Bundles stored in ~/.wseg_models '
            'are listed automatically.'
        )
        self.btn_browse.clicked.connect(self._on_browse_bundle)

        self.btn_zip = QPushButton('📦 Install model zip...')
        self.btn_zip.setToolTip(
            'A model zip holds model.keras, config.json and, if the model has '
            'one, its paired YOLO classifier. It is unpacked into ~/.wseg_models.'
        )
        self.btn_zip.clicked.connect(self._on_install_zip)

        self.btn_reload = QPushButton('🔄 Load / Reload Model')
        self.status_label = QLabel(
            f'Device: {self.device.type.upper()} | Model not loaded'
        )

        self.btn_reload.clicked.connect(self._on_reload_clicked)
        register_heavy(self.btn_reload)

        layout.addWidget(QLabel('Model:'))
        layout.addWidget(self.combo_weights)
        layout.addWidget(self.btn_browse)
        layout.addWidget(self.btn_zip)
        layout.addWidget(self.btn_reload)
        layout.addWidget(self.status_label)
        model_group.setLayout(layout)

        self._load_default_model()
        return model_group

    @staticmethod
    def _model_label(name):
        return w.MODEL_ZIP_LABELS.get(name, name)

    def _populate_weights(self):
        """Models installed in ~/.wseg_models, then released models not yet downloaded."""
        self.combo_weights.blockSignals(True)
        self.combo_weights.clear()
        installed = {name for name, _ in w.list_local_bundles()}
        for name, folder in w.list_local_bundles():
            self.combo_weights.addItem(
                self._model_label(name), userData=folder
            )
        for name in w.MODEL_ZIP_URL_MAP:
            if name not in installed:  # downloaded when it is first loaded
                self.combo_weights.addItem(
                    f'{self._model_label(name)} [download]',
                    userData=f'zip:{name}',
                )
        self.combo_weights.blockSignals(False)

    def _load_default_model(self):
        """Loads the first installed model; never downloads on its own."""
        if str(self.combo_weights.currentData()).startswith('zip:'):
            self.status_label.setText(
                f'Device: {self.device.type.upper()} | No model installed. '
                'Pick one and press Load (it is downloaded first, ~200 MB).'
            )
            return
        self._on_reload_clicked()

    def _on_browse_bundle(self):
        start = w.BUNDLE_DIR if w.BUNDLE_DIR.is_dir() else Path.home()
        folder = QFileDialog.getExistingDirectory(
            self,
            'Select a model bundle folder (contains model.keras and config.json)',
            str(start),
        )
        if not folder:
            return
        if w.find_bundle(folder) is None:
            QMessageBox.warning(
                self,
                'Not a model bundle',
                'This folder does not contain both model.keras and config.json.',
            )
            return
        self._select_bundle(folder)

    def _on_install_zip(self):
        zip_file, _ = QFileDialog.getOpenFileName(
            self,
            'Select a model zip (model.keras + config.json)',
            str(Path.home()),
            'Model zip (*.zip)',
        )
        if not zip_file:
            return
        try:
            folder = w.install_model_zip(zip_file, overwrite=True)
        except (RuntimeError, OSError, ValueError) as e:
            QMessageBox.warning(self, 'Could not install model', str(e))
            return
        self._select_bundle(folder)

    def _select_bundle(self, folder):
        """Selects a bundle folder in the dropdown (adding it if needed) and loads it."""
        self._populate_weights()
        index = self.combo_weights.findData(str(folder))
        if index == -1:
            self.combo_weights.addItem(
                self._model_label(Path(folder).name), userData=str(folder)
            )
            index = self.combo_weights.findData(str(folder))
        self.combo_weights.setCurrentIndex(index)
        self._on_reload_clicked()

    def unload_model(self):
        """Drops the loaded model so that its GPU memory can be released."""
        self.model_state['generator'] = None
        if hasattr(self, 'w_net_widget'):
            self.w_net_widget.generator = None
        self.loaded_weights = 'No weights loaded'
        self.status_label.setText(
            f'Device: {self.device.type.upper()} | Model unloaded for '
            'training. Select a model and reload it afterwards.'
        )

    @busy_handler('btn_reload', 'Loading model...')
    def _on_reload_clicked(self):
        selected_weight_identifier = (
            self.combo_weights.currentData()
            or self.combo_weights.currentText()
        )
        if str(selected_weight_identifier).startswith('zip:'):
            # A released model that is not on this computer yet
            self.status_label.setText('Downloading model...')
            self.viewer.status = '[w-seg] Downloading model...'
            try:
                folder = w.install_model_zip(selected_weight_identifier[4:])
            except (RuntimeError, OSError, ValueError) as e:
                self.status_label.setText('❌ Download failed!')
                self.viewer.status = f'[w-seg] Failed to get model: {e}'
                return
            self._select_bundle(folder)
            return
        self.status_label.setText('Loading model weights...')
        self.viewer.status = (
            f'[w-seg] Loading {self.combo_weights.currentText()}...'
        )

        try:
            new_generator = w.load_my_generator(
                device=self.device, w_name=selected_weight_identifier
            )
            self.model_state['generator'] = new_generator

            if hasattr(self, 'w_net_widget'):
                self.w_net_widget.generator = new_generator

            self.status_label.setText(
                f'Active: {self.combo_weights.currentText()} ({self.device.type.upper()})'
            )
            self.viewer.status = f'[w-seg] Successfully loaded {self.combo_weights.currentText()}'
            self.loaded_weights = self.combo_weights.currentText()
        except Exception as e:  # noqa: BLE001 - report everything, keep the GUI alive
            self.status_label.setText('❌ Error loading model!')
            self.viewer.status = f'[w-seg] Failed to load model: {str(e)}'
            from w_seg_napari._load_error import show_model_load_error

            show_model_load_error(self, e, 'Could not load the model')

    def refresh_layer_choices(self):
        """Refreshes layer dropdown choices for widgets contained in this tab."""
        for widget in (
            self.w_net_widget,
            self.superpixel_widget,
            self.gasp_widget,
        ):
            if hasattr(widget, 'refresh_layer_choices'):
                widget.refresh_layer_choices()

    def get_settings(self) -> dict:
        """Returns a flat dictionary combining Tab1 state and all sub-widget parameters."""
        # Top-level tab parameters
        settings = {
            'generator': self.model_state.get('generator'),
            'device': self.device,
            'weights': self.loaded_weights,
        }

        # Safely extract flat sub-widget dictionaries
        w_net_settings = (
            self.w_net_widget.get_settings()
            if hasattr(self, 'w_net_widget')
            and hasattr(self.w_net_widget, 'get_settings')
            else {}
        )
        superpixel_settings = (
            self.superpixel_widget.get_settings()
            if hasattr(self, 'superpixel_widget')
            and hasattr(self.superpixel_widget, 'get_settings')
            else {}
        )
        gasp_settings = (
            self.gasp_widget.get_settings()
            if hasattr(self, 'gasp_widget')
            and hasattr(self.gasp_widget, 'get_settings')
            else {}
        )

        # Merge all sub-dictionaries into the flat top-level dictionary
        return {
            **settings,
            **w_net_settings,
            **superpixel_settings,
            **gasp_settings,
        }


class Tab2ROI_selection(QScrollArea):
    """Tab 2 Container in w-seg-napari."""

    def __init__(self, viewer: napari.Viewer, parent=None):
        super().__init__(parent=parent)
        self.viewer = viewer

        # QScrollArea Layout setup
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidgetResizable(True)

        # Internal scroll container
        self.container = QWidget()
        self.container.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.MinimumExpanding
        )
        self.main_layout = QVBoxLayout(self.container)

        # 1. GroupBox for ROI Selection
        self.roi_group = QGroupBox('ROI selection')
        roi_group_layout = QVBoxLayout(self.roi_group)
        roi_group_layout.setContentsMargins(8, 12, 8, 8)

        self.ROI_selection = ROISelectionWidget(viewer=self.viewer)
        roi_group_layout.addWidget(self.ROI_selection)
        self.main_layout.addWidget(self.roi_group)

        # 2. GroupBox for Select Labels Lineage
        self.lineage_group = QGroupBox('Select labels lineage')
        lineage_group_layout = QVBoxLayout(self.lineage_group)
        lineage_group_layout.setContentsMargins(8, 12, 8, 8)

        self.labels_line_selection = LineLabelSelectionWidget(
            viewer=self.viewer
        )
        lineage_group_layout.addWidget(self.labels_line_selection)
        self.main_layout.addWidget(self.lineage_group)

        self.refresh_layer_choices = self.ROI_selection.refresh_layer_choices
        self.refresh_labels_choices = (
            self.labels_line_selection.refresh_layer_choices
        )
        self.main_layout.addStretch()
        self.setWidget(self.container)


class Tab3Curation(QScrollArea):
    def __init__(self, viewer: napari.Viewer, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Ensure scrollbar only appears when content actually overflows
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidgetResizable(True)

        container = QWidget()
        layout = QVBoxLayout()

        self.curation_panel = CurationWidget(self.viewer)

        # Separate tools, each in its own box
        self.blend_widget = create_blend_widget(self.viewer)
        self.cleanup_widget = create_cleanup_widget(self.viewer)
        self.label_combine_widget = create_label_combine_widget(self.viewer)
        self.border_merge_widget = create_border_merge_widget(self.viewer)
        self.inflate_widget = create_inflate_widget(self.viewer)

        layout.addWidget(self.curation_panel)
        self.review = ReviewFlaggedWidget(self.viewer)
        layout.addWidget(self.review)
        self.selector = LabelSelectorWidget(self.viewer)
        layout.addWidget(self.selector)
        for title, tool in (
            ('Combine / threshold images', self.blend_widget),
            ('Remove unconnected noise', self.cleanup_widget),
            ('Combine labels layers', self.label_combine_widget),
            (
                'Merge touching labels by border length',
                self.border_merge_widget,
            ),
            ('Inflate / erode labels', self.inflate_widget),
        ):
            box = QGroupBox(title)
            box_layout = QVBoxLayout(box)
            box_layout.addWidget(tool.native)
            layout.addWidget(box)

        container.setLayout(layout)
        self.setWidget(container)

    def refresh_layer_choices(self):
        """Refreshes the layer dropdowns of all tools in this tab."""
        self.review.refresh_layer_choices()
        self.selector.refresh_layer_choices()
        for tool in (
            self.blend_widget,
            self.cleanup_widget,
            self.label_combine_widget,
            self.border_merge_widget,
            self.inflate_widget,
        ):
            for name in (
                'layer_a',
                'layer_b',
                'clean_target_layer',
                'child_layer',
                'parent_layer',
                'labels_layer',
                'wall_layer',
            ):
                if hasattr(tool, name):
                    getattr(tool, name).reset_choices()


class Tab4Analysis(QScrollArea):
    def __init__(self, viewer: napari.Viewer, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Ensure scrollbar only appears when content actually overflows
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidgetResizable(True)

        container = QWidget()
        layout = QVBoxLayout()

        # Instantiate widgets and pass the cached data
        self.morphology_widget = MorphologyWidget(viewer=self.viewer)
        self.cell_classifier = CellClassificationWidget(
            viewer=self.viewer,
            df=self.morphology_widget.cached_df,
            labels_data=self.morphology_widget.cached_labels_data,
            feature_extraction_config=self.morphology_widget.cached_feature_extraction_config,
        )

        # Measured data goes to the classifier (connected once, here)
        self.morphology_widget.measurement_finished_signal.connect(
            self.cell_classifier.bind_measured_data
        )

        # Bridge the "Apply Config" action from ClassificationWidget back to MorphologyWidget
        def _apply_model_config_to_morphology(config: dict):
            self.morphology_widget.set_feature_extraction_config(config)

        self.cell_classifier.on_apply_config_callback = (
            _apply_model_config_to_morphology
        )

        # Frame each widget cleanly in a titled group box
        morphology_box = QGroupBox('1. Cell Morphology & CW Thickness')
        morphology_layout = QVBoxLayout()
        morphology_layout.addWidget(self.morphology_widget)
        morphology_box.setLayout(morphology_layout)

        classification_box = QGroupBox(
            '2. Cell Classification & Contact Topology'
        )
        classification_layout = QVBoxLayout()
        classification_layout.addWidget(self.cell_classifier)
        classification_box.setLayout(classification_layout)
        # Add group boxes to layout
        layout.addWidget(morphology_box)
        layout.addWidget(classification_box)
        # layout.addStretch()

        container.setLayout(layout)
        self.setWidget(container)

        if self.viewer is not None:
            self.viewer.layers.events.inserted.connect(
                self.refresh_layer_choices
            )
            self.viewer.layers.events.removed.connect(
                self.refresh_layer_choices
            )
            self.viewer.layers.events.reordered.connect(
                self.refresh_layer_choices
            )
        self.refresh_layer_choices()

    def refresh_layer_choices(self, event=None):
        """Refreshes layer dropdown choices manually from the viewer."""
        if self.viewer is None:
            return

        # Gather current layers directly from Napari viewer
        label_layers = [
            lay
            for lay in self.viewer.layers
            if isinstance(lay, napari.layers.Labels)
        ]
        image_layers = [
            lay
            for lay in self.viewer.layers
            if isinstance(lay, napari.layers.Image)
        ]

        # Update Morphology Widget
        if hasattr(self, 'morphology_widget'):
            if hasattr(self.morphology_widget, 'labels_layer'):
                self.morphology_widget.labels_layer.choices = label_layers
            if hasattr(self.morphology_widget, 'signal_layer'):
                self.morphology_widget.signal_layer.choices = image_layers

        # Update Classification Widget
        if hasattr(self, 'cell_classifier'):
            if hasattr(self.cell_classifier, 'labels_layer'):
                self.cell_classifier.labels_layer.choices = label_layers
            if hasattr(self.cell_classifier, 'signal_layer'):
                self.cell_classifier.signal_layer.choices = image_layers

    def refresh_paired_model(self):
        """Shows the YOLO classifier paired with the model loaded in tab 1."""
        self.morphology_widget.refresh_paired_model()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_paired_model()

    def get_settings(self):
        return self.cell_classifier.get_settings()


class Tab5Batch(QScrollArea):
    """Dedicated tab container for automated directory batch processing and HDF5 export."""

    def __init__(self, viewer: 'napari.Viewer', main_widget=None, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.main_widget = main_widget  # Reference to master plugin widget (e.g., CellClassificationWidget)

        # ----------------------------------------------------------------------
        # Scroll Area Setup
        # ----------------------------------------------------------------------
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # ----------------------------------------------------------------------
        # Main Scroll Container & Layout
        # ----------------------------------------------------------------------
        self.container = QWidget()
        self.container.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.MinimumExpanding
        )

        layout = QVBoxLayout(self.container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # ----------------------------------------------------------------------
        # Inner Batch Widget Instantiation
        # ----------------------------------------------------------------------
        # We pass self.main_widget so BatchTabWidget can call parent pipeline runners
        self.batch_widget = BatchTabWidget(
            parent_widget=self.main_widget, parent=self.container
        )

        layout.addWidget(self.batch_widget)
        layout.addStretch()

        self.setWidget(self.container)

    # --------------------------------------------------------------------------
    # Sync Hooks & Layer Refreshing
    # --------------------------------------------------------------------------
    def refresh_layer_choices(self):
        """Refreshes dynamic layer dropdowns in batch UI when napari layers change."""
        if hasattr(self.batch_widget, 'refresh_layer_choices'):
            self.batch_widget.refresh_layer_choices()

    def update_active_models_summary(self):
        """Refreshes active model/segmentation snapshots from sibling tabs."""
        if hasattr(self.batch_widget, 'update_model_summary'):
            self.batch_widget.update_model_summary()

    def showEvent(self, event):
        """Automatically refresh layer dropdowns and model summaries whenever tab becomes visible."""
        super().showEvent(event)
        self.refresh_layer_choices()
        self.update_active_models_summary()
