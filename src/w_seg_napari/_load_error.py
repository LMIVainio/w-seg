"""Readable report for a model that failed to load."""

from __future__ import annotations

import traceback


def _version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001
        return 'not installed'


def environment_summary() -> str:
    return ', '.join(
        f'{n} {_version(n)}'
        for n in ('keras', 'torch', 'numpy', 'scikit-learn', 'napari')
    )


def model_load_report(exc: BaseException) -> str:
    """Full text for a dialog: message, hint for Keras version problems,
    installed versions and the traceback."""
    text = str(exc)
    parts = [f'{type(exc).__name__}: {text}', '']
    if 'deserializ' in text.lower() or 'from_config' in text.lower():
        parts.append(
            'This usually means the model was saved with a different Keras '
            'version than the one installed here (or a layer of the model is '
            'not available in this install). Compare the Keras version below '
            'with the one used for training, and install that version.'
        )
        parts.append('')
    parts += [f'Installed: {environment_summary()}', '']
    parts.append(
        ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    )
    return '\n'.join(parts)


def show_model_load_error(parent, exc: BaseException, title: str) -> None:
    """Short line in the dialog, everything else under 'Show Details...'."""
    from qtpy.QtWidgets import QMessageBox

    report = model_load_report(exc)
    print(f'[w-seg] {title}\n{report}')
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle(title)
    box.setText(f'{type(exc).__name__}: {str(exc)[:300]}')
    box.setInformativeText(f'Installed: {environment_summary()}')
    box.setDetailedText(report)
    box.exec_()
