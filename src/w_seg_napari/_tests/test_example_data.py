import joblib
import numpy as np

from w_seg_napari import _example_data as ex
from w_seg_napari._classifiers import read_classifier_file


def _error_text(exc, fn, *args):
    try:
        fn(*args)
    except exc as e:
        return str(e)
    raise AssertionError('no error was raised')


def _image(path, shape=(12, 10, 3)):
    from skimage import io

    io.imsave(str(path), np.full(shape, 120, np.uint8), check_contrast=False)


def test_the_named_image_is_preferred(tmp_path):
    _image(tmp_path / 'a_other.png')
    _image(tmp_path / 'arabidopsis_root.jpg')
    assert ex.find_example_image(tmp_path).name == 'arabidopsis_root.jpg'
    (tmp_path / 'arabidopsis_root.jpg').unlink()
    assert ex.find_example_image(tmp_path).name == 'a_other.png'  # else first


def test_nothing_found_gives_none_and_a_clear_error(tmp_path):
    assert ex.find_example_image(tmp_path) is None
    assert ex.find_example_image(tmp_path / 'missing') is None
    assert ex.find_example_classifier(tmp_path) is None
    (tmp_path / 'notes.txt').write_text('x')
    assert ex.find_example_image(tmp_path) is None
    text = _error_text(FileNotFoundError, ex.load_example_image, tmp_path)
    assert 'arabidopsis_root.jpg' in text


def test_load_example_image_and_classifier_lookup(tmp_path):
    _image(tmp_path / 'arabidopsis_root.jpg')
    img = ex.load_example_image(tmp_path)
    assert img.shape == (12, 10, 3) and img.dtype == np.uint8
    (tmp_path / 'b.joblib').write_text('x')
    (tmp_path / 'a.joblib').write_text('x')
    assert ex.find_example_classifier(tmp_path).name == 'a.joblib'


def test_the_shipped_folder_is_found_by_default():
    assert ex.EXAMPLE_DIR.is_dir()  # holds at least the README


def test_question_text_mentions_the_caveat_and_a_loaded_classifier():
    fresh = ex.classifier_question(False, '1.9.1')
    assert 'scikit-learn' in fresh and '1.9.1' in fresh
    assert 'already loaded' not in fresh
    again = ex.classifier_question(True, '1.9.1')
    assert 'already loaded' in again and '"No"' in again


def test_sample_data_returns_the_example_image(tmp_path, monkeypatch):
    from w_seg_napari import _sample_data

    _image(tmp_path / 'arabidopsis_root.jpg')
    monkeypatch.setattr(ex, 'EXAMPLE_DIR', tmp_path)
    ((data, kwargs),) = _sample_data.make_sample_data()
    assert data.shape == (12, 10, 3) and kwargs['rgb'] is True


def test_classifier_file_errors_name_the_version_problem(tmp_path):
    bad = tmp_path / 'broken.joblib'
    bad.write_bytes(b'this is not a joblib file')
    text = _error_text(ValueError, read_classifier_file, str(bad))
    assert 'scikit-learn' in text and 'version' in text

    other = tmp_path / 'other.joblib'
    joblib.dump({'something': 1}, other)
    text = _error_text(ValueError, read_classifier_file, str(other))
    assert 'not a w-seg classifier' in text

    good = tmp_path / 'good.joblib'
    joblib.dump({'pipeline': object.__name__}, good)
    assert read_classifier_file(str(good))['pipeline'] == 'object'
