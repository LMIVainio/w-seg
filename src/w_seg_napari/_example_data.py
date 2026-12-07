"""
The example image and example cell classifier that ship with the plugin.

No Qt or napari imports. The files live in ``example_data/`` next to this
module; the names are looked up, so a file can be replaced without code
changes.
"""

from pathlib import Path

EXAMPLE_DIR = Path(__file__).parent / 'example_data'
IMAGE_STEM = 'arabidopsis_root'
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')
LAYER_NAME = 'arabidopsis_root_example'
MODEL_HINT = 'Arabidopsis root (RuR + ToBlu)'

CLASSIFIER_CAVEAT = (
    'A scikit-learn model can only be read safely by the scikit-learn '
    'version that saved it. If your version is different, loading can fail '
    'or the predictions can be wrong. In that case train your own classifier '
    'in tab 4 (Train Classifier).'
)


def _folder(folder):
    return Path(folder) if folder is not None else EXAMPLE_DIR


def find_example_image(folder=None):
    """arabidopsis_root.* if it exists, else the first image in the folder."""
    d = _folder(folder)
    if not d.is_dir():
        return None
    images = sorted(
        p
        for p in d.iterdir()
        if p.suffix.lower() in IMAGE_EXTS and p.is_file()
    )
    for p in images:
        if p.stem == IMAGE_STEM:
            return p
    return images[0] if images else None


def find_example_classifier(folder=None):
    """The first ``*.joblib`` file of the folder (None if there is none)."""
    d = _folder(folder)
    if not d.is_dir():
        return None
    files = sorted(p for p in d.glob('*.joblib') if p.is_file())
    return files[0] if files else None


def load_example_image(folder=None):
    """The example image as an array. FileNotFoundError if there is none."""
    path = find_example_image(folder)
    if path is None:
        raise FileNotFoundError(
            f'No example image found in {_folder(folder)}. Put an image '
            f'called {IMAGE_STEM}.jpg there.'
        )
    from skimage import io

    return io.imread(str(path))


def classifier_question(already_loaded, installed_sklearn):
    """Text of the "load the example classifier?" question."""
    text = (
        'Also load the example cell classifier?\n\n'
        'It is made for the example image (Arabidopsis root).\n\n'
    )
    if already_loaded:
        text += (
            'A classifier is already loaded in tab 4. Choose "No" to keep it '
            '(for example when you are testing your own); "Yes" replaces it.\n\n'
        )
    text += (
        f'{CLASSIFIER_CAVEAT}\n\nInstalled scikit-learn: {installed_sklearn}.'
    )
    return text
