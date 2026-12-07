import pytest

from w_seg_napari import _busy
from w_seg_napari._busy import (
    BUSY_STYLE,
    busy,
    busy_handler,
    clear_busy,
    is_busy,
    register_heavy,
    set_busy,
)


class Btn:
    """Stand-in for a QPushButton."""

    def __init__(self, text='Go', style='', enabled=True):
        self._t, self._s, self._e = text, style, enabled
        self.deleted = False

    def _check(self):
        if self.deleted:
            raise RuntimeError('wrapped C/C++ object has been deleted')

    def text(self):
        return self._t

    def setText(self, t):
        self._t = t

    def styleSheet(self):
        return self._s

    def setStyleSheet(self, s):
        self._s = s

    def isEnabled(self):
        self._check()
        return self._e

    def setEnabled(self, e):
        self._check()
        self._e = e

    def isVisible(self):
        return False


@pytest.fixture(autouse=True)
def clean():
    _busy._heavy.clear()
    _busy._locking.clear()
    _busy._locked.clear()
    yield


def test_button_is_disabled_dark_and_restored():
    b = Btn('Run', 'font-weight: bold')
    with busy(b, 'Working...'):
        assert not b.isEnabled() and b.text() == 'Working...'
        assert (
            BUSY_STYLE in b.styleSheet()
            and 'font-weight: bold' in b.styleSheet()
        )
        assert is_busy(b)
    assert (
        b.isEnabled()
        and b.text() == 'Run'
        and b.styleSheet() == 'font-weight: bold'
    )
    assert not is_busy(b)


def test_restored_when_the_work_fails():
    b = Btn('Run')
    with pytest.raises(ValueError), busy(b, 'Working...'):
        raise ValueError('boom')
    assert b.isEnabled() and b.text() == 'Run' and b.styleSheet() == ''


def test_other_heavy_buttons_are_locked_and_only_those_that_were_enabled():
    a, c, off = Btn('A'), Btn('C'), Btn('Off', enabled=False)
    run = Btn('Run')
    register_heavy(a, c, off, run)
    with busy(run, 'Working...'):
        assert not a.isEnabled() and not c.isEnabled()
    assert a.isEnabled() and c.isEnabled() and run.isEnabled()
    assert not off.isEnabled()  # was disabled before: stays so


def test_lock_false_leaves_the_others_alone():
    a, run = Btn('A'), Btn('Run')
    register_heavy(a, run)
    with busy(run, 'Saving...', lock=False):
        assert a.isEnabled() and not run.isEnabled()


def test_two_jobs_unlock_only_when_the_last_one_ends():
    a, r1, r2 = Btn('A'), Btn('R1'), Btn('R2')
    register_heavy(a, r1, r2)
    set_busy(r1, 'one')
    set_busy(r2, 'two')  # r2 was locked by r1: it is not enabled any more
    assert not a.isEnabled()
    clear_busy(r1)
    assert not a.isEnabled()  # r2 still runs
    clear_busy(r2)
    assert a.isEnabled() and r1.isEnabled() and r2.isEnabled()


def test_set_busy_twice_and_clear_without_busy_are_harmless():
    b = Btn('Run')
    set_busy(b, 'x')
    set_busy(b, 'y')
    assert b.text() == 'x'
    clear_busy(b)
    clear_busy(b)
    assert b.text() == 'Run' and b.isEnabled()


def test_nested_use_of_the_same_button_does_not_end_it_early():
    b = Btn('Run')
    with busy(b, 'outer'):
        with busy(b, 'inner'):
            assert b.text() == 'outer'
        assert not b.isEnabled()
    assert b.isEnabled() and b.text() == 'Run'


def test_deleted_buttons_do_not_break_the_lock():
    gone, run = Btn('Gone'), Btn('Run')
    register_heavy(gone, run)
    gone.deleted = True
    with busy(run, 'x'):
        pass
    assert run.isEnabled()
    assert gone not in _busy._heavy


def test_handler_decorator_drops_the_checked_argument():
    class W:
        def __init__(self):
            self.btn = Btn('Run')
            self.seen = None

        @busy_handler('btn', 'Working...')
        def no_args(self):
            self.seen = (self.btn.text(), self.btn.isEnabled())
            return 7

        @busy_handler('btn', 'Working...')
        def one_arg(self, quiet=False):
            return quiet

    w = W()
    assert w.no_args(False) == 7  # Qt passes checked=False
    assert w.seen == ('Working...', False)
    assert w.btn.text() == 'Run' and w.btn.isEnabled()
    assert w.one_arg(True) is True and w.one_arg() is False
