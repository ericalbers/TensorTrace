"""Choosing a model: the drop-down in the window, and the start without one."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QLabel, QMessageBox, QPushButton, QSizePolicy, QToolBar,
)

from tensortrace.exec import ModelDesc
from tensortrace.exec.support import FAMILIES, Found, check, find_models, identify
from tensortrace.gguf import GGUFFile

_BROWSE = "Open another file..."


def problem_with(path: str | Path) -> str | None:
    """Why a model cannot be opened: first by its design, then by all it holds."""
    found = identify(path)
    if found.problem:
        return found.problem
    try:
        with GGUFFile(path) as gguf:
            check(ModelDesc.from_gguf(gguf), gguf)
    except (ValueError, KeyError, IndexError, OSError) as exc:
        return str(exc)
    return None


def ask_for_model(parent=None, folder: str | Path = ".") -> str | None:
    """A file dialog that asks again until the model can be opened or it is cancelled."""
    while True:
        path, _ = QFileDialog.getOpenFileName(parent, "Open a model", str(folder),
                                              "GGUF models (*.gguf);;All files (*)")
        if not path:
            return None
        problem = problem_with(path)
        if problem is None:
            return str(identify(path).path)     # a split model by its first part
        folder = Path(path).parent
        QMessageBox.warning(parent, "This model cannot be opened",
                            f"{Path(path).name}\n\n{problem}")


def starting_folder() -> Path:
    """Where models are likely to be when none was named."""
    here = Path.cwd()
    return here / "models" if (here / "models").is_dir() else here


def _label(found: Found) -> str:
    return f"{found.path.name}   ({found.family}, {found.size / 1e9:.1f} GB)"


class ModelPicker:
    """The models beside the open one, with what each is. ``choose(path)`` gets a usable one."""

    def __init__(self, current: str | Path, choose: Callable[[str], None]) -> None:
        self.current = identify(current).path.absolute()
        self.choose = choose
        self.combo = QComboBox()
        self.combo.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.combo.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.combo.setToolTip("the models in the same folder. TensorTrace detects the design of "
                              "each: " + ", ".join(FAMILIES.values()))
        self.refresh()
        self.combo.activated.connect(self._activated)     # only by the user
        self.button = QPushButton("Refresh")
        self.button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.button.setToolTip("look in the folder again")
        self.button.clicked.connect(self.refresh)

    def add_to(self, bar: QToolBar) -> None:
        bar.addWidget(QLabel(" Model: "))
        bar.addWidget(self.combo)
        bar.addWidget(self.button)

    def refresh(self) -> None:
        self.combo.clear()
        found = find_models(self.current.parent)
        if all(f.path != self.current for f in found):      # its name does not end in .gguf
            found.insert(0, identify(self.current))
        for f in found:
            self.combo.addItem(_label(f), str(f.path))
            if f.problem:
                row = self.combo.count() - 1
                self.combo.model().item(row).setEnabled(False)
                self.combo.setItemData(row, f.problem, Qt.ItemDataRole.ToolTipRole)
        self.combo.insertSeparator(self.combo.count())
        self.combo.addItem(_BROWSE)
        self._show_current()

    def _show_current(self) -> None:
        self.combo.setCurrentIndex(self.combo.findData(str(self.current)))

    def _activated(self, row: int) -> None:
        path = self.combo.itemData(row)
        self._show_current()        # until the other model is really open
        if path is None:
            path = ask_for_model(self.combo.window(), self.current.parent)
        elif Path(path) != self.current:
            problem = problem_with(path)
            if problem:
                QMessageBox.warning(self.combo.window(), "This model cannot be opened",
                                    f"{Path(path).name}\n\n{problem}")
                return
        if path is not None and Path(path).absolute() != self.current:
            self.choose(str(path))
