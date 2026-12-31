"""
main_window.py - the one window of the GUI, with pages.

The start screen, the review, the FalseTagFinder overview and the crop tool
are pages of this window, not windows of their own. Opening one (e.g. the
review from the start screen) puts it on top of the page it came from; the
back arrow of the top bar closes it and shows that page again. A run that
follows from a page ("Search again" of a review, "Apply corrections and run
again" of an overview) replaces it. So the same run is never open twice, and
the keys of a page work only while it is shown.

A page is a QMainWindow (its status bar and its closeEvent keep working)
shown as a widget of this window. Leaving a page closes it: a page that
refuses (the crop tool, when its question is cancelled) stays.

The window opens with the size and place it had when it was closed the last
time (rapid.gui.settings).
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from rapid.gui import settings

APP_TITLE = "RAPID"


def main_window_of(page: QWidget) -> MainWindow:
    """The window ``page`` is a page of."""
    main = page.window()
    if not isinstance(main, MainWindow):
        raise RuntimeError(f"{type(page).__name__} is not a page of a MainWindow")
    return main


class MainWindow(QMainWindow):
    """The window: a top bar with the back arrow and the page's title, and
    the pages, the last one opened on top."""

    def __init__(self, first_page: QMainWindow):
        super().__init__()
        self.pages: list[QMainWindow] = []

        self.back_button = QPushButton("←")
        self.back_button.setObjectName("back")
        self.back_button.setToolTip("Back to the page before")
        self.back_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.back_button.clicked.connect(self.back)
        self.title_label = QLabel()
        self.title_label.setObjectName("pageTitle")
        self.title_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        top_bar = QFrame()
        top_bar.setObjectName("topBar")
        top = QHBoxLayout(top_bar)
        top.setContentsMargins(10, 6, 10, 6)
        top.setSpacing(10)
        top.addWidget(self.back_button)
        top.addWidget(self.title_label, 1)

        self.stack = QStackedWidget()
        central = QWidget()
        central.setObjectName("central")
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(top_bar)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.resize(1640, 880)
        geometry = settings.read_bytes(settings.WINDOW_GEOMETRY)
        if geometry is not None:
            self.restoreGeometry(geometry)
        self.open_page(first_page)

    @property
    def page(self) -> QMainWindow | None:
        """The page shown."""
        return self.pages[-1] if self.pages else None

    def open_page(self, page: QMainWindow) -> QMainWindow:
        """Show ``page`` on top of the one shown."""
        page.setWindowFlags(Qt.WindowType.Widget)
        self.stack.addWidget(page)
        self.pages.append(page)
        page.windowTitleChanged.connect(self._show_title)
        self._show_page()
        return page

    def back(self) -> bool:
        """Close the page shown and show the one before; False if there is
        none, or the page refused to close."""
        if len(self.pages) < 2:
            return False
        return self._close_from(self.pages[-1])

    def replace_page(self, old: QMainWindow, new: QMainWindow) -> bool:
        """Close ``old`` (and the pages on top of it) and show ``new`` in its
        place; False, with ``new`` not shown, if one of them refused to
        close."""
        if old not in self.pages or not self._close_from(old):
            return False
        self.open_page(new)
        return True

    def _close_from(self, first: QMainWindow) -> bool:
        """Close ``first`` and the pages on top of it, the top one first.
        Stops at a page that refuses; the pages closed so far are gone."""
        while first in self.pages:
            page = self.pages[-1]
            if not page.close():
                self._show_page()
                return False
            self.pages.pop()
            self.stack.removeWidget(page)
            page.deleteLater()
        self._show_page()
        return True

    def _show_page(self) -> None:
        page = self.page
        if page is not None:
            self.stack.setCurrentWidget(page)
            # Back to where the keys went on it (e.g. the review's images)
            (page.focusWidget() or page).setFocus()
        self.back_button.setVisible(len(self.pages) > 1)
        self._show_title()

    def _show_title(self) -> None:
        page = self.page
        title = page.windowTitle() if page is not None else ""
        self.title_label.setText(title)
        self.setWindowTitle(title or APP_TITLE)

    def closeEvent(self, event) -> None:
        """Every page closes with the window, the top one first; one that
        refuses keeps the window open. The pages stay: they are deleted with
        the window."""
        for page in reversed(self.pages):
            if not page.close():
                event.ignore()
                return
        settings.write_bytes(settings.WINDOW_GEOMETRY, self.saveGeometry())
        super().closeEvent(event)
