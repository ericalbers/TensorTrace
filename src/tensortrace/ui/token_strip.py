"""Token strip: one clickable chip per token of the current prompt."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QScrollArea, QWidget

_STYLE = ("QPushButton {{ font-family: monospace; padding: 3px 7px; "
          "border: 1px {border} {edge}; border-radius: 4px; "
          "background: {bg}; color: {fg}; }}")


def chip_text(text: str) -> str:
    """Token text with its whitespace made visible."""
    return (text.replace(" ", "·").replace("\n", "⏎").replace("\t", "⇥")
            or "(special)")


class TokenStrip:
    """Horizontal row of token chips; ``on_click(position)`` on a click."""

    def __init__(self, on_click: Callable[[int], None]) -> None:
        self.on_click = on_click
        self.current = -1
        self._chips: list[QPushButton] = []
        self._generated: list[bool] = []

        self.widget = QScrollArea()
        self.widget.setWidgetResizable(True)
        self.widget.setFixedHeight(72)
        self.widget.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        self._layout = QHBoxLayout(body)
        self._layout.setContentsMargins(4, 2, 4, 2)
        self._layout.setSpacing(4)
        self._layout.addStretch(1)
        self.widget.setWidget(body)

    def __len__(self) -> int:
        return len(self._chips)

    def set_tokens(self, tokens: list[tuple[int, str]]) -> None:
        for chip in self._chips:
            self._layout.removeWidget(chip)
            chip.hide()          # until Qt gets round to deleting it
            chip.deleteLater()
        self._chips.clear()
        self._generated.clear()
        self.current = -1
        for token_id, text in tokens:
            self.append(token_id, text)

    def append(self, token_id: int, text: str, generated: bool = False) -> None:
        position = len(self._chips)
        # "&" would otherwise become a keyboard mnemonic
        chip = QPushButton(f"{chip_text(text)}\n{token_id}".replace("&", "&&"))
        chip.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # clicks keep the fly keys live
        kind = "generated token" if generated else "token"
        chip.setToolTip(f"{kind} {position + 1}: {text!r}, id {token_id}\n"
                        "click to run to this token")
        chip.clicked.connect(lambda _=False, p=position: self.on_click(p))
        self._layout.insertWidget(position, chip)
        self._chips.append(chip)
        self._generated.append(generated)
        self._style(position)

    def set_current(self, position: int) -> None:
        if position == self.current or not 0 <= position < len(self._chips):
            return
        previous, self.current = self.current, position
        for p in range(max(0, min(previous, position)), max(previous, position) + 1):
            self._style(p)
        self.widget.ensureWidgetVisible(self._chips[position])

    def _style(self, position: int) -> None:
        if position == self.current:
            colors = dict(bg="#2f6fb0", fg="white", edge="#8cc4ff")
        elif position < self.current:
            colors = dict(bg="#2b3a48", fg="#c8d4de", edge="#4a6072")
        else:
            colors = dict(bg="transparent", fg="palette(text)", edge="#808080")
        border = "dashed" if self._generated[position] else "solid"
        self._chips[position].setStyleSheet(_STYLE.format(border=border, **colors))
