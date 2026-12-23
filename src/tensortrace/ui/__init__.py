"""UI package (implementation phase 7).

Modules planned in ARCHITECTURE.md Appendix A.1:
  inspector.py        inspector panel (values, quant metadata, raw bytes)     (done)
  shell.py            Qt shell: viewport, docks, worker-thread executor        (done)
  ledger_view.py      edit ledger dock (phase 8)
  scope_selector.py   edit-lifetime selector in the toolbar (phase 8)

Shell choice (phase 7): **Qt via pyvistaqt** — the PyVista viewport embeds
directly in a QMainWindow with dockable panels; trame remains the remote/
browser option.
"""

from . import inspector

__all__ = ["inspector"]
