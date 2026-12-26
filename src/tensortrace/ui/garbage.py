"""Python's garbage collection, kept on the window's thread.

Python collects on whichever thread happens to allocate. When the worker did,
it could delete an old VTK object while the window was drawing: the worker held
Python's lock and waited for VTK's, the window held VTK's and waited for
Python's, and the program froze.
"""

from __future__ import annotations

import gc

from PySide6.QtCore import QObject, QTimer


class WindowCollector:
    """Collects from a timer of the thread that made it, until :meth:`stop`."""

    def __init__(self, parent: QObject) -> None:
        self._was_enabled = gc.isenabled()
        gc.disable()
        self._timer = QTimer(parent)
        self._timer.timeout.connect(self.collect)
        self._timer.start(100)

    @staticmethod
    def collect() -> None:
        """What Python would have collected by now, oldest generation first."""
        for generation in (2, 1, 0):
            if gc.get_count()[generation] > gc.get_threshold()[generation]:
                gc.collect(generation)
                return

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
            if self._was_enabled:
                gc.enable()
