"""
Busy state for the buttons that start slow work.

While a button's work runs, the button is disabled, shows a short "doing it"
text (for example "Measuring...") in a darker, italic style, and the other
heavy run buttons of the plugin are disabled too, so a second slow job cannot
be started on top of the first. Everything is put back when the work ends,
also when it fails.

    with busy(self.btn_run, 'Generating superpixels...'):
        ...slow work in the GUI thread...

    set_busy(self.run_btn, 'Measuring...')    # work that runs in a thread
    ...                                       # (later, when it has finished)
    clear_busy(self.run_btn)

    @busy_handler('btn_run', 'Running GASP...')
    def _on_run_clicked(self): ...

Work in the GUI thread cannot repaint while it runs, so set_busy lets Qt paint
once (without handling clicks) before the work starts.

register_heavy(...) lists the buttons that are locked while any other busy
button runs with lock=True. Qt is only needed for that one repaint, so the
logic can be tested with plain stand-in objects.
"""

import functools
import inspect
from contextlib import contextmanager

BUSY_STYLE = (
    'background-color: #1b3347; color: #9fb0c0; '
    'border: 1px solid #2c4a66; font-style: italic;'
)

_heavy = []  # buttons that are locked while a heavy job runs
_locking = set()  # ids of the busy buttons that locked the others
_locked = []  # buttons disabled by the lock, to be enabled again


def register_heavy(*buttons):
    """Buttons that must not run at the same time as another heavy job."""
    for b in buttons:
        if not any(b is x for x in _heavy):
            _heavy.append(b)


def _alive(button):
    """False for a button whose Qt object was deleted (plugin closed)."""
    try:
        button.isEnabled()
    except RuntimeError:
        return False
    return True


def _repaint(button):
    """Lets Qt draw the busy look before blocking work starts."""
    try:
        if not button.isVisible():
            return
        from qtpy.QtCore import QEventLoop
        from qtpy.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            app.processEvents(QEventLoop.ExcludeUserInputEvents)
    except (ImportError, RuntimeError, AttributeError):
        pass


def is_busy(button) -> bool:
    return getattr(button, '_wseg_busy', None) is not None


def set_busy(button, text=None, lock=True):
    """Disable the button, show ``text`` in the busy style, lock the others."""
    if is_busy(button):
        return
    saved = {
        'enabled': button.isEnabled(),
        'text': button.text(),
        'style': button.styleSheet(),
        'lock': bool(lock),
    }
    button._wseg_busy = saved
    if text:
        button.setText(text)
    button.setStyleSheet(f'{saved["style"]}; {BUSY_STYLE}')
    button.setEnabled(False)
    if lock:
        _locking.add(id(button))
        for other in list(_heavy):
            if not _alive(other):
                _heavy.remove(other)
            elif other is not button and other.isEnabled():
                other.setEnabled(False)
                _locked.append(other)
    _repaint(button)


def clear_busy(button):
    """Undo set_busy (does nothing for a button that is not busy)."""
    saved = getattr(button, '_wseg_busy', None)
    if saved is None:
        return
    button._wseg_busy = None
    if _alive(button):
        button.setText(saved['text'])
        button.setStyleSheet(saved['style'])
        button.setEnabled(saved['enabled'])
    if saved['lock']:
        _locking.discard(id(button))
        if not _locking:  # the last heavy job is over
            while _locked:
                other = _locked.pop()
                if _alive(other):
                    other.setEnabled(True)


@contextmanager
def busy(button, text=None, lock=True):
    """Busy for the duration of the block, whatever happens inside it."""
    nested = is_busy(button)  # already busy: just run (re-entrant handlers)
    if not nested:
        set_busy(button, text, lock)
    try:
        yield
    finally:
        if not nested:
            clear_busy(button)


def busy_handler(button_attr, text=None, lock=True):
    """
    Decorator for a button's click handler (a method): the button called
    ``button_attr`` is busy while the method runs. The ``checked`` argument
    that Qt passes to a click handler is dropped when the method does not
    take it.
    """

    def decorate(fn):
        params = list(inspect.signature(fn).parameters.values())[1:]
        n_positional = sum(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            for p in params
        )

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            with busy(getattr(self, button_attr), text, lock):
                return fn(self, *args[:n_positional], **kwargs)

        return wrapper

    return decorate
