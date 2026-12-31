"""
start_app.py - the ``RAPID-GUI`` command: open the start screen.

    RAPID-GUI

The start screen offers a RAPID run, the review of a finished run folder, and
the tools: cropping, renaming and FalseTagFinder. It needs the GUI install,
``rapid[gui]``. Everything opens as a page of one window
(rapid.gui.main_window). It is the only command of the GUI.
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="RAPID-GUI",
        description="Start screen of RAPID: run it, review a run, or both",
    ).parse_args(argv)
    try:
        # Only here: the rest of RAPID works without the GUI install
        from PySide6.QtWidgets import QApplication

        from rapid.gui.main_window import MainWindow
        from rapid.gui.start_window import StartWindow
        from rapid.gui.style import apply_theme
    except ImportError as error:
        sys.exit(
            f'The start screen needs the GUI install: pip install "rapid[gui]" '
            f"({error})"
        )

    app = QApplication.instance() or QApplication(sys.argv[:1])
    apply_theme(app)
    window = MainWindow(StartWindow())
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
