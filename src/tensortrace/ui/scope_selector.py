"""Edit-lifetime selector for the inspector toolbar (Part II section 10.2).

A small Qt combo box mapping the three lifetimes to their user-facing
descriptions: the distinction is made visible, as the spec asks.
"""

from __future__ import annotations

from tensortrace.edits import Lifetime


class LifetimeSelector:
    """Qt combo box for STEP / TOKEN / SESSION edit lifetimes."""

    def __init__(self, parent=None, default: Lifetime = Lifetime.SESSION) -> None:
        from PySide6.QtWidgets import QComboBox

        self.widget = QComboBox(parent)
        self.widget.addItem("Step  (dies after this op)", Lifetime.STEP)
        self.widget.addItem("Token (dies at token advance)", Lifetime.TOKEN)
        self.widget.addItem("Session (until reverted)", Lifetime.SESSION)
        self.widget.setCurrentIndex(
            max(0, [Lifetime.STEP, Lifetime.TOKEN, Lifetime.SESSION].index(default)))
        self.widget.setToolTip(
            "STEP: reverts once execution moves past the operation during\n"
            "which the edit was active. TOKEN: reverts when the next token\n"
            "begins. SESSION: persists until undo/revert (Part II §10.2).")

    @property
    def lifetime(self) -> Lifetime:
        return self.widget.currentData()
