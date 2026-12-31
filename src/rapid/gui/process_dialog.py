"""
process_dialog.py - a window that runs one command of RAPID as a process of
its own and shows its output.

The review screen starts "Search again" with it, and the overview window the
next FalseTagFinder round. The start screen has its own output view for the
runs it starts. ``finished_ok`` is emitted when the process ends without an
error; the window stays open with the output until it is closed.
"""

from __future__ import annotations

import codecs

from PySide6.QtCore import QProcess, QProcessEnvironment, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from rapid.modules.run_form import ProcessLog


class ProcessDialog(QDialog):
    """Runs ``command`` (a list) and shows its output as a terminal would."""

    finished_ok = Signal()

    def __init__(self, title: str, command: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.command = [str(part) for part in command]
        self.log = ProcessLog()
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.ok: bool | None = None  # None while running
        self.status_label = QLabel(f"{title}…")
        self.status_label.setObjectName("muted")
        self.status_label.setWordWrap(True)
        self.view = QPlainTextEdit()
        self.view.setObjectName("log")
        self.view.setReadOnly(True)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("remove")
        self.cancel_button.clicked.connect(self.cancel)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)
        self.close_button.setEnabled(False)
        buttons = QHBoxLayout()
        buttons.addWidget(self.status_label, 1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.close_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, 1)
        layout.addLayout(buttons)
        self.resize(900, 420)

        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(environment)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)

    def start(self) -> None:
        self.show()
        self.process.start(self.command[0], self.command[1:])

    def _read(self) -> None:
        data = bytes(self.process.readAllStandardOutput().data())
        if data:
            self.log.feed(self._decoder.decode(data))
            self.view.setPlainText(self.log.text)
            bar = self.view.verticalScrollBar()
            bar.setValue(bar.maximum())

    def _done(self, ok: bool, message: str) -> None:
        self.ok = ok
        self.status_label.setText(message)
        self.cancel_button.setEnabled(False)
        self.close_button.setEnabled(True)
        if ok:
            self.finished_ok.emit()

    def _finished(self, exit_code: int, exit_status) -> None:
        self._read()
        if self.ok is not None:
            return
        ok = exit_status == QProcess.ExitStatus.NormalExit and exit_code == 0
        self._done(ok, "Finished." if ok else "Failed; the output is above.")

    def _error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart and self.ok is None:
            self._done(False, f"Could not start: {self.process.errorString()}")

    def cancel(self) -> None:
        if self.ok is None:
            self.process.kill()
            self._done(False, "Cancelled.")

    def closeEvent(self, event) -> None:
        if self.ok is None:
            self.cancel()
            self.process.waitForFinished(3000)
        super().closeEvent(event)
