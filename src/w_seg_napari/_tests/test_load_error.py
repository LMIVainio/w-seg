from w_seg_napari._load_error import model_load_report


def test_report_has_hint_and_versions():
    try:
        raise TypeError('X could not be deserialized properly')
    except TypeError as e:
        r = model_load_report(e)
    assert 'different Keras' in r
    assert 'Installed:' in r and 'Traceback' in r


def test_report_no_hint_for_other_errors():
    r = model_load_report(ValueError('boom'))
    assert 'different Keras' not in r
