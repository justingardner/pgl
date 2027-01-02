################################################################
#   filename: pglTraitsDialogStandalone.py
#    purpose: Standalone process which just runs _pglTraitsDialog
#             outside of the jupyter notebook to avoid crashy-conflicty behavior
#         by: JLG
#       date: Jul 18, 2026
################################################################
import base64
import json
import os
from pathlib import Path
import sys

from PySide6.QtCore import QByteArray, QBuffer, QEvent, QIODevice, QPoint, QPointF, QRect, QSettings, QTimer, Qt
from PySide6.QtGui import QKeyEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QDialog, QFrame, QHBoxLayout, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget

from pgl.pglDialog import _pglDesktopApp, _pglTraitsDialog, pglToolDialog
from pgl.pglSerialize import pglSerialize


################################################################
# Mirror the live Qt windows and dispatch desktop input on the SSH host
################################################################
class _TraitsDisplayBridge:
    # ========================================================================
    def __init__(self, app, dialog, directory):
        from PySide6.QtTest import QTest

        self.app = app
        self.dialog = dialog
        self.directory = directory
        self.qtTest = QTest
        self.ack = 0
        self.previousFrame = None
        self.previousKey = None
        self.clipboardText = None
        self.failed = False
        self.app.clipboard().dataChanged.connect(self._recordClipboard)
        self.timer = QTimer(dialog)
        self.timer.timeout.connect(self._poll)
        self.timer.start(65)

    # ========================================================================
    def _recordClipboard(self):
        self.clipboardText = self.app.clipboard().text()[:65536]

    # ========================================================================
    def _poll(self):
        try:
            self._queueInput()
            self._capture()
        except Exception:
            self._fail()

    # ========================================================================
    def _fail(self):
        import traceback

        self.failed = True
        self.timer.stop()
        traceback.print_exc()
        self.app.exit(2)

    # ========================================================================
    def _queueInput(self):
        try:
            with (self.directory / "input.json").open("rb") as source:
                content = source.read(1024 * 1024 + 1)
        except FileNotFoundError:
            return
        if len(content) > 1024 * 1024: raise ValueError("Desktop input is too large.")
        for index, event in json.loads(content):
            if index <= self.ack: continue
            if index != self.ack + 1: raise ValueError("Invalid desktop input sequence.")
            self.ack = index
            # Input can open a nested modal dialog. Keep the capture timer free
            # to service the new window while that callback is waiting.
            QTimer.singleShot(0, lambda event=event: self._dispatch(event))

    # ========================================================================
    def _dispatch(self, event):
        try:
            kind, *args = event
            if kind in ("keyPress", "keyRelease"):
                key, modifiers, text, repeat, clipboard = args
                if clipboard is not None: self.app.clipboard().setText(clipboard)
                focus = self.app.focusWidget() or self.app.activeModalWidget() or self.dialog
                eventType = QEvent.Type.KeyPress if kind == "keyPress" else QEvent.Type.KeyRelease
                self.app.sendEvent(focus, QKeyEvent(eventType, key, Qt.KeyboardModifier(modifiers), text, repeat))
                return

            x, y, button, buttons, modifiers, dx, dy = args
            point = QPoint(x, y)
            hit = self.app.widgetAt(point)
            window = self.app.activePopupWidget() or self.app.activeModalWidget() or (hit.window() if hit is not None else self.dialog)
            handle = window.windowHandle()
            if handle is None: return
            local = window.mapFromGlobal(point)
            modifiers = Qt.KeyboardModifier(modifiers)
            if kind == "wheel":
                target = self.app.widgetAt(point)
                if target is None or target.window() is not window: target = window
                wheel = QWheelEvent(
                    QPointF(target.mapFromGlobal(point)), QPointF(point), QPoint(), QPoint(dx, dy),
                    Qt.MouseButton(buttons), modifiers, Qt.ScrollPhase.NoScrollPhase, False,
                )
                self.app.sendEvent(target, wheel)
            elif kind == "move":
                self.qtTest.mouseMove(handle, local)
            else:
                mouse = {"press": self.qtTest.mousePress, "release": self.qtTest.mouseRelease, "doubleClick": self.qtTest.mouseDClick}[kind]
                mouse(handle, Qt.MouseButton(button), modifiers, local)
        except Exception:
            self._fail()

    # ========================================================================
    def _capture(self):
        screen = self.dialog.screen()
        bounds = QRect()
        for widget in self.app.topLevelWidgets():
            if widget.isVisible(): bounds = bounds.united(QRect(widget.mapToGlobal(QPoint()), widget.size()))
        bounds = bounds.intersected(screen.geometry())
        if bounds.isEmpty(): return
        frame = screen.grabWindow(0, bounds.x(), bounds.y(), bounds.width(), bounds.height()).toImage()
        if frame.isNull(): raise RuntimeError("Qt could not capture the settings dialog.")
        key = (bounds.x(), bounds.y(), self.ack, self.clipboardText)
        if key == self.previousKey and frame == self.previousFrame: return
        self.previousKey, self.previousFrame = key, frame

        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        if not frame.save(buffer, "PNG"): raise RuntimeError("Qt could not save the settings dialog frame.")
        pending = self.directory / "frame.tmp"
        pending.write_text(json.dumps({
            "origin": [bounds.x(), bounds.y()], "ack": self.ack,
            "image": base64.b64encode(data.data()).decode("ascii"), "clipboard": self.clipboardText,
        }), encoding="utf-8")
        pending.replace(self.directory / "frame.json")


################################################################
# A live dialog's link to its caller in another process (pglDialogs.liveDialog)
################################################################
class _LiveChannel:
    """
    The dialog's side of pglDialogs.liveDialog, through files in directory: a button pressed writes its settings to request.json;
    the caller answers with the settings to show next (reply.json) or a close file. Each is saved whole (pglSerialize.save writes
    beside it, then renames), so neither side reads half a file. The dialog closes too if the caller's process goes away.
    """
    # how often the answer is looked for (ms)
    pollMilliseconds = 50

    # ========================================================================
    def __init__(self, dialog, directory):
        self.dialog, self.directory = dialog, Path(directory)
        self.parentID = os.getppid()
        # (looking all the time, so the caller can close it whenever, e.g. as it is interrupted)
        self.timer = QTimer(dialog)
        self.timer.setInterval(self.pollMilliseconds)
        self.timer.timeout.connect(self.poll)
        self.timer.start()

    # ========================================================================
    def __call__(self, settings):
        """The dialog's liveHandler: pass on the settings with the button pressed (the answer comes to poll)."""
        if not settings.save(self.directory / "request.json"): raise OSError(f"could not write {self.directory / 'request.json'} (see the message above)")

    # ========================================================================
    def poll(self):
        """Give the dialog the caller's answer once it has come (liveReply), or close it if the caller says so or has gone."""
        reply, close = self.directory / "reply.json", self.directory / "close"
        if self.dialog._liveWaiting and reply.exists():
            settings = pglSerialize.load(reply)
            reply.unlink(missing_ok=True)
            self.dialog.liveReply(settings)
        elif close.exists() or os.getppid() != self.parentID:
            self.timer.stop()
            if self.dialog._liveWaiting: self.dialog.liveReply(None)
            else: self.dialog.reject()


# ========================================================================
def main():
    """Open either a serialized settings dialog or a portable tool editor."""

    # a dialog open until Close (pglDialogs.liveDialog): --live inFile outFile channelDirectory [width]
    if len(sys.argv) > 4 and sys.argv[1] == "--live":
        desktopApp = _pglDesktopApp.current()
        if desktopApp is not None:
            desktopApp.prepare()
            desktopApp.apply(QApplication(sys.argv), secondary=True)
        return runDialog(sys.argv[2], sys.argv[3], int(sys.argv[5]) if len(sys.argv) > 5 else None, live=sys.argv[4])
    # settings shown for viewing only (pglDialogs.traitsDialog(readOnly=True)): --read-only inFile [width]
    if len(sys.argv) > 1 and sys.argv[1] == "--read-only": return runReadOnly(*sys.argv[2:])
    # the keyboard access steps (pglDialogs.accessibilityDialog): exits 0 once given and continued, 1 if cancelled
    if len(sys.argv) > 1 and sys.argv[1] == "--accessibility": return runAccessibility(atStart="--at-start" in sys.argv[2:])
    # an upload to the database in its own window (pglLauncher.startUpload): --upload argumentsFile
    if len(sys.argv) > 2 and sys.argv[1] == "--upload": return runUpload(sys.argv[2])
    # the oscilloscope window (pglOscilloscope): --oscilloscope configJSON
    if len(sys.argv) > 2 and sys.argv[1] == "--oscilloscope":
        from pgl.pglOscilloscope import _runOscilloscopeWindow
        return _runOscilloscopeWindow(sys.argv[2])

    toolMode = len(sys.argv) > 1 and sys.argv[1] == "--tool-schema"
    arguments = sys.argv[2:] if toolMode else sys.argv[1:]

    if len(arguments) not in (2, 3):
        raise ValueError("Expected input filename, output filename, and optional width.")

    inFile, outFile = arguments[:2]
    requestedWidth = int(arguments[2]) if len(arguments) == 3 else None
    if requestedWidth is not None and requestedWidth <= 0:
        raise ValueError("Dialog width must be positive.")

    # opened by an app such as PGL Launcher: show its name and icon rather than Python's
    desktopApp = _pglDesktopApp.current()
    if desktopApp is not None:
        desktopApp.prepare()
        desktopApp.apply(QApplication(sys.argv), secondary=True)
    return runDialog(inFile, outFile, requestedWidth, toolMode=toolMode)


# =====================================================================
def readOnlyWindow(settings, requestedWidth=None):
    """A window showing settings for viewing only (as the database viewer's Settings view does), with a Close button."""
    # its class's dialog title, else what it is and its name (e.g. "pglSettings: 7T")
    name = getattr(settings, "name", "")
    title = getattr(settings, "dialogTitle", None) or (f"{type(settings).__name__}: {name}" if isinstance(name, str) and name else type(settings).__name__)
    window = QWidget()
    window.setWindowTitle(f"{title} (read only)")
    window.setAttribute(Qt.WA_DeleteOnClose)
    layout = QVBoxLayout(window)
    form = _pglTraitsDialog(settings, title=title, readOnly=True)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setWidget(form)
    layout.addWidget(scroll)
    buttons = QHBoxLayout()
    buttons.addStretch(1)
    close = QPushButton("Close")
    close.setDefault(True)
    close.clicked.connect(window.close)
    buttons.addWidget(close)
    layout.addLayout(buttons)

    # big enough for the form, within the screen
    hint = form.sizeHint()
    screen = window.screen() or QApplication.primaryScreen()
    available = screen.availableGeometry() if screen is not None else QRect(0, 0, 1600, 1000)
    width = max(int(requestedWidth), hint.width()) if requestedWidth else hint.width()
    window.resize(min(width + 40, available.width() - 80), min(hint.height() + 70, available.height() - 80))
    return window


# =====================================================================
def runReadOnly(inFile, requestedWidth=None):
    """Show the settings saved in inFile for viewing only, until the window is closed (removing inFile's directory once read)."""
    import shutil
    settings = pglSerialize.load(inFile)
    if Path(inFile).parent.name.startswith("pglReadOnlyDialog_"): shutil.rmtree(Path(inFile).parent, ignore_errors=True)
    desktopApp = _pglDesktopApp.current()
    if desktopApp is not None: desktopApp.prepare()
    app = QApplication.instance() or QApplication(sys.argv)
    if desktopApp is not None: desktopApp.apply(app, secondary=True)
    window = readOnlyWindow(settings, int(requestedWidth) if requestedWidth else None)
    window.show()
    window.raise_()
    app.exec()
    return 0


# =====================================================================
def runUpload(argumentsFile):
    """Upload runs to the database in a progress window (pglLauncher.startUpload), until the window is closed."""
    import json
    import os
    import matplotlib
    # loading sessions may draw: no windows of its own
    matplotlib.use("Agg")
    from pgl.pglDialog import _pglProgressWindow
    from pgl.pglSettings import pglLauncher
    with open(argumentsFile, encoding="utf-8") as file: arguments = json.load(file)
    os.remove(argumentsFile)
    desktopApp = _pglDesktopApp.current()
    if desktopApp is not None: desktopApp.prepare()
    app = QApplication.instance() or QApplication(sys.argv)
    if desktopApp is not None: desktopApp.apply(app, secondary=True)
    nSessions = len(arguments["sessionPaths"]) if arguments.get("sessionPaths") is not None else None
    what = f"{nSessions} session{'s' if nSessions != 1 else ''}" if nSessions is not None else "new runs"
    database = f" ({arguments['databaseName']})" if arguments.get("databaseName") else ""
    window = _pglProgressWindow("Upload to database", f"Uploading {what} to the database{database}", pglLauncher.uploadWork(arguments), geometryKey="pglUploadWindow")
    window.show()
    window.raise_()
    window.start()
    app.exec()
    return 0


# =====================================================================
def runAccessibility(atStart=False):
    """Show the keyboard access steps (pglDialogs.accessibilityDialog) until closed: 0 if the permission was given and the user continued, else 1."""
    from pgl.pglDialog import _pglAccessibilityDialog
    desktopApp = _pglDesktopApp.current()
    if desktopApp is not None: desktopApp.prepare()
    app = QApplication.instance() or QApplication(sys.argv)
    if desktopApp is not None: desktopApp.apply(app, secondary=True)
    dialog = _pglAccessibilityDialog(atStart=atStart)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return 0 if dialog.exec() == QDialog.Accepted else 1


# =====================================================================
def runDialog(inFile, outFile, requestedWidth=None, *, toolMode=False, live=None):
    """Show the dialog for the settings saved in inFile, saving the edited settings to outFile.

    Returns 0 (OK: outFile written), 1 (Cancel) or 2 (the remote display
    failed). Runs in this process, creating the QApplication if there is
    none: main() for pglDialogs.traitsDialog's own process, or a desktop app
    such as PGL Launcher, which shows its dialogs itself.

    live: a dialog open until Close (pglDialogs.liveDialog), whose buttons
    ask the caller what to show next: the directory of its link with the
    caller's process (_LiveChannel), or in this process, a function called
    with the settings as a button is pressed, giving the settings to show
    next or None to close. On Close, the settings as they are then are saved
    to outFile and it returns 0.
    """
    document = None

    if toolMode:
        

        document = pglToolDialog.validate(
            json.loads(Path(inFile).read_text(encoding="utf-8"))
        )
        settings = pglToolDialog.build(document)
        title = f"{document['label']} — installation settings"
    else:
        settings = pglSerialize.load(inFile)
        # settings classes can name their dialog window (class attribute dialogTitle)
        title = getattr(settings, "dialogTitle", None) or "Settings"

    app = QApplication.instance() or QApplication(sys.argv)
    dlg = _pglTraitsDialog(settings, title=title)
    # modal, so the windows behind it (a desktop app's, e.g. the database viewer's) take no clicks while it is open: otherwise the same
    # plan could be opened for editing again over it, and one of the two saves be refused. It showed itself as it was made, and Qt sets
    # a window's modality only as it is shown, so it is hidden first (exec shows it again, where it was)
    if dlg.isVisible(): dlg.hide()
    dlg.setWindowModality(Qt.ApplicationModal)

    if requestedWidth is not None:
        screen = dlg.screen() or app.primaryScreen()

        if screen is not None:
            available = screen.availableGeometry()
            frameWidth = max(0, dlg.frameGeometry().width() - dlg.width())
            maxWidth = max(1, available.width() - frameWidth - 40)
            dlg.setMinimumWidth(min(dlg.minimumWidth(), maxWidth))
            targetWidth = min(max(requestedWidth, dlg.minimumWidth()), maxWidth)
            dlg.resize(targetWidth, dlg.height())

            dialogRect = dlg.frameGeometry()
            dialogRect.moveCenter(available.center())
            dlg.move(dialogRect.topLeft())
        else:
            dlg.resize(max(requestedWidth, dlg.minimumWidth()), dlg.height())

    # a live dialog: its buttons ask the caller (in another process through files, or in this one directly) what to show next
    if callable(live):
        # =====================================================================
        def askCaller(settings):
            # as the caller's process gets them: saved and loaded again (without the dialog's own state)
            request = Path(outFile).parent / "request.json"
            settings.save(request)
            shown = pglSerialize.load(request)
            request.unlink(missing_ok=True)
            dlg.liveReply(live(shown))
        dlg.liveHandler = askCaller
    elif live is not None: dlg.liveHandler = _LiveChannel(dlg, live)

    bridgeDirectory = os.environ.get("PGL_DIALOG_FRAME_DIRECTORY")
    bridge = _TraitsDisplayBridge(app, dlg, Path(bridgeDirectory)) if bridgeDirectory else None

    # a settings class with dialogPositionKey reopens its dialog where it was last moved
    # to (kept with QSettings), as long as that spot is still on a screen
    positionKey = None if toolMode or bridge is not None else getattr(settings, "dialogPositionKey", None)
    positions = QSettings("pgl", "pglDialogPositions") if positionKey else None
    if positions is not None:
        try:
            x, y = (int(value) for value in str(positions.value(positionKey, "")).split(","))
            frame = dlg.frameGeometry()
            frame.moveTopLeft(QPoint(x, y))
            # the title bar and the middle must both be on a screen, so it can be moved back
            if app.screenAt(frame.center()) is not None and app.screenAt(frame.topLeft() + QPoint(40, 10)) is not None:
                dlg.move(x, y)
                dlg.keepPosition = True
        except ValueError:
            pass

    while True:
        result = dlg.exec()
        if positions is not None:
            positions.setValue(positionKey, f"{dlg.pos().x()},{dlg.pos().y()}")
            positions.sync()
        if bridge is not None and bridge.failed:
            return 2
        # a live dialog ends only with Close: what it shows then goes back to the caller
        if live is not None:
            dlg.settings.save(outFile)
            return 0
        if result != QDialog.Accepted:
            return 1

        if not toolMode:
            dlg.settings.save(outFile)
            return 0

        try:
            # Duplicate names or invalid defaults must not be silently saved.
            edited = pglToolDialog.extract(document, dlg.settings)
        except (TypeError, ValueError) as error:
            QMessageBox.warning(dlg, "Invalid tool configuration", str(error))
            continue

        Path(outFile).write_text(
            json.dumps(edited, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        historyPath = Path(outFile).parent / "validation-history.json"
        with historyPath.open("x", encoding="utf-8") as target:
            json.dump(
                {
                    "schemaVersion": 1,
                    "records": getattr(dlg.settings, "_toolValidationRecords", []),
                },
                target, ensure_ascii=False, indent=2, allow_nan=False,
            )
        return 0


if __name__ == "__main__":
    try:
        exitCode = main()
    except Exception:
        import traceback

        traceback.print_exc()
        exitCode = 2

    sys.exit(exitCode)
