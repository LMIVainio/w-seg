"""
Sample data for napari (File > Open Sample > w-seg-napari).

The example image is the Arabidopsis root cross section in ``example_data/``;
it goes with the Arabidopsis root model. The plugin's own "Example data" box
(tab 1) opens the same image and can also load the example cell classifier.
"""

from __future__ import annotations

from w_seg_napari import _example_data as ex


def make_sample_data():
    """The Arabidopsis root example image, as an RGB image layer."""
    image = ex.load_example_image()
    return [(image, {'name': ex.LAYER_NAME, 'rgb': image.ndim == 3})]
