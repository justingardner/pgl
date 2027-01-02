################################################################
#   filename: pglTraitsDialog.py
#    purpose: PySide6 dialog for editing pglSettings traits
#         by: JLG
#       date: Jul 17, 2026
################################################################

#############
# Import
#############
import copy
from unicodedata import name
import uuid
from PySide6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox, QComboBox,
    QSlider, QPushButton, QWidget, QScrollArea, QDialogButtonBox, QAbstractSpinBox,
    QStylePainter, QStyleOptionComboBox, QStyle, QMessageBox, QSizePolicy, QListView,
    QGraphicsDropShadowEffect, QToolTip, QButtonGroup, QFrame, QSplitter, QSplitterHandle, QToolButton, QPlainTextEdit,
    QTreeWidget, QTreeWidgetItem, QRadioButton
)
from PySide6.QtCore import Qt, QCoreApplication, QTimer, Signal, QObject, QEvent, QSettings
import html
from PySide6.QtGui import QColor, QFontMetrics, QIcon, QPainter, QPixmap, QStandardItemModel
from PySide6.QtCore import QPoint, QPropertyAnimation, QEasingCurve

from traitlets import (
    HasTraits, Float, Int, List, Unicode, Bool, Tuple, TraitType, Enum
)

from .pglSerialize import pglSerialize
import os, sys, subprocess, tempfile, threading
from pathlib import Path
from IPython.display import HTML, display
from collections import OrderedDict
import ipywidgets as widgets
from traitlets import HasTraits, Float, Int, List, TraitError, Unicode, Dict, default, link, Bool, TraitType, Instance
from functools import partial
import math
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from .pglMessages import pglMessages
import traceback
import re
from copy import deepcopy

#####################################################################
# Text sizes: no text in PGL's windows is smaller than the general settings' Minimum text size
#####################################################################
# the minimum (pixels) once read, when, and how often it is read again (its file may change: pgl.generalSettings())
_pglTextMinimum = {"size": None, "checked": 0.0}
_PGL_TEXT_MINIMUM_SECONDS = 2.0


def _pglMinimumTextSize():
    """The smallest text PGL's windows show, in pixels: the general settings' minimumTextSize (pgl.generalSettings(), saved in
    ~/.pgl/general.json; pglGeneralSettings), read again at most every _PGL_TEXT_MINIMUM_SECONDS. Everything that sizes text reads it
    here, through _pglTextSize and _pglTextSizes."""
    import time
    now = time.monotonic()
    if _pglTextMinimum["size"] is None or now - _pglTextMinimum["checked"] > _PGL_TEXT_MINIMUM_SECONDS:
        _pglTextMinimum["checked"] = now
        try:
            from .pglSettings import pglSettingsManager
            with pglMessages.collectWarnings(): _pglTextMinimum["size"] = int(pglSettingsManager.getGeneralSettings().minimumTextSize)
        except Exception:
            if _pglTextMinimum["size"] is None:
                from .pglSettings import pglGeneralSettings
                _pglTextMinimum["size"] = int(pglGeneralSettings.minimumTextSize.default_value)
    return _pglTextMinimum["size"]


def _pglTextSize(size):
    """A text size (pixels, or points, which PGL's windows draw at the same size) raised to the minimum (_pglMinimumTextSize)."""
    return max(size, _pglMinimumTextSize())


def _pglTextSizes(styleSheet):
    """A style sheet (or HTML) with each font size given in pixels raised to the minimum (_pglMinimumTextSize)."""
    minimum = _pglMinimumTextSize()
    return re.sub(r"(font-size:\s*)(\d+(?:\.\d+)?)px", lambda match: f"{match.group(1)}{max(float(match.group(2)), minimum):g}px", styleSheet)


#####################################################################
# Wrapping layout for compact trait controls
#####################################################################
from PySide6.QtWidgets import QLayout, QSpacerItem
from PySide6.QtCore import QRect, QSize


class _pglTraitFlowLayout(QLayout):
    """Wrap compact trait controls with centered alignment and accurate height."""

    def __init__(self, parent=None, spacing=12):
        super().__init__(parent)
        self._items = []

        # Small vertical allowance prevents controls touching adjacent rows.
        self.setContentsMargins(0, 3, 0, 3)
        self.setSpacing(spacing)

    def addItem(self, item):
        self._items.append(item)
        self.invalidate()

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        if not 0 <= index < len(self._items): return None
        item = self._items.pop(index)
        self.invalidate()
        return item

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._arrange(QRect(0, 0, width, 0), measureOnly=True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, measureOnly=False)

    def _stretches(self, item):
        widget = item.widget()
        return widget is not None and bool(widget.property("pglStretch"))

    def _itemMetrics(self, item):
        """Return the allocated control size and font-aware separation."""
        widget = item.widget()
        size = item.sizeHint().expandedTo(item.minimumSize())
        if widget is not None:
            # Read widths from the widget itself; the item's cached hints can
            # lag a later text or style change and let the line overflow.
            minimumWidth = max(widget.minimumWidth(), widget.minimumSizeHint().width())
            # Stretchable items wrap at their minimum width and grow in _arrange.
            width = minimumWidth if self._stretches(item) else max(minimumWidth, widget.sizeHint().width())
            size = QSize(width, size.height())

        characterGap = (
            max(1, widget.fontMetrics().horizontalAdvance("  "))
            if widget is not None else 8
        )
        gap = max(0, self.spacing(), characterGap)

        if isinstance(widget, QCheckBox):
            # Reserve explicit space after the checkbox description.
            labelPadding = max(1, widget.fontMetrics().horizontalAdvance(" "))
            size = QSize(size.width() + labelPadding, size.height())

        return size, gap

    def minimumSize(self):
        """
        Permit wrapping while reserving enough width for an indivisible item.

        The inline text/controller pair remains one indivisible item.
        """
        size = QSize(0, 0)

        for item in self._items:
            if item.isEmpty(): continue
            itemSize, _ = self._itemMetrics(item)
            size = size.expandedTo(itemSize)

        margins = self.contentsMargins()
        return size + QSize(
            margins.left() + margins.right(),
            margins.top() + margins.bottom(),
        )

    def lineWidth(self):
        """The width that puts all its controls on one line (no wrapping): theirs, the gaps between them and the margins."""
        width, previousGap = 0, 0
        for item in self._items:
            if item.isEmpty(): continue
            size, gap = self._itemMetrics(item)
            if width: width += max(previousGap, gap)
            width += size.width()
            previousGap = gap
        margins = self.contentsMargins()
        return width + margins.left() + margins.right()

    def sizeHint(self):
        """
        Report at least the natural height of the tallest control.

        Width remains compact; heightForWidth supplies the wrapped height
        once the form assigns the actual available width.
        """
        return self.minimumSize()

    def _arrange(self, rect, measureOnly):
        """
        Measure and place exactly the same wrapped lines.

        Controls on each line are vertically centered relative to the tallest
        item, including an inline text/checkbox container.
        """
        margins = self.contentsMargins()
        availableWidth = max(
            0, rect.width() - margins.left() - margins.right()
        )

        lines = []
        line = []
        lineWidth = 0
        lineHeight = 0
        lineGap = 0
        previousGap = 0

        for item in self._items:
            if item.isEmpty(): continue

            size, gap = self._itemMetrics(item)
            beforeGap = max(previousGap, gap) if line else 0
            proposedWidth = lineWidth + beforeGap + size.width()

            if line and proposedWidth > availableWidth:
                lines.append((line, lineHeight, lineGap))
                line = []
                lineWidth = 0
                lineHeight = 0
                lineGap = 0
                previousGap = 0
                beforeGap = 0

            offsetX = lineWidth + beforeGap
            line.append((item, size, offsetX))
            lineWidth = offsetX + size.width()
            lineHeight = max(lineHeight, size.height())
            lineGap = max(lineGap, gap)
            previousGap = gap

        if line:
            lines.append((line, lineHeight, lineGap))

        y = rect.y() + margins.top()
        previousLineGap = 0

        for lineIndex, (line, lineHeight, lineGap) in enumerate(lines):
            if lineIndex:
                y += max(previousLineGap, lineGap)

            if not measureOnly:
                # Share the spare width on this line among stretchable items,
                # up to each item's maximum width.
                widths = [size.width() for _, size, _ in line]
                gaps = [offsetX - (line[index - 1][2] + widths[index - 1]) if index else offsetX for index, (_, _, offsetX) in enumerate(line)]
                spare = availableWidth - (line[-1][2] + widths[-1])
                growing = [index for index, (item, _, _) in enumerate(line) if self._stretches(item)]
                while spare > 0 and growing:
                    share = max(1, spare // len(growing))
                    stillGrowing = []
                    for index in growing:
                        add = min(share, spare, line[index][0].maximumSize().width() - widths[index])
                        widths[index] += max(0, add)
                        spare -= max(0, add)
                        if add >= share: stillGrowing.append(index)
                        if spare <= 0: break
                    growing = stillGrowing

                offsetX = 0
                for index, (item, size, _) in enumerate(line):
                    offsetX += gaps[index]
                    # Center short checkboxes beside the taller inline pair.
                    itemY = y + (lineHeight - size.height()) // 2
                    item.setGeometry(QRect(
                        rect.x() + margins.left() + offsetX,
                        itemY,
                        widths[index],
                        size.height(),
                    ))
                    offsetX += widths[index]

            y += lineHeight
            previousLineGap = lineGap

        return y - rect.y() + margins.bottom()


#####################################################################
# Show plain-text help tooltips as wrapped boxes
#####################################################################
class _pglToolTipFilter(QObject):
    """
    Qt shows a plain-text tooltip on one line, however long it is, but word wraps
    a rich-text one. This application event filter converts the plain-text tooltips
    of widgets in one window to rich text when they are shown, so trait help appears
    as a wrapped box. Line breaks in the help text are kept. The tooltip font and
    colors come from the QToolTip rule in the window's stylesheet.
    """
    # ================================================================
    def __init__(self, window):
        super().__init__(window)
        self.window = window

    # ================================================================
    def eventFilter(self, watched, event):
        if event.type() != QEvent.ToolTip or not isinstance(watched, QWidget): return False
        if watched.window() is not self.window: return False
        text = watched.toolTip()
        if not text or text.lstrip().startswith("<"): return False
        # paragraphs separated by blank lines, single line breaks kept
        paragraphs = [html.escape(paragraph).replace("\n", "<br>") for paragraph in text.split("\n\n")]
        QToolTip.showText(event.globalPos(), "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs), watched)
        return True


#####################################################################
# Preserve per-trait visibility after several controls share a form row
#####################################################################
class _pglCompactTraitGroup:
    """Manage individual controls without hiding their neighboring traits."""

    def __init__(self, formLayout, container, entries, units=None):
        self.formLayout = formLayout
        self.container = container
        self.entries = entries
        # (unitWidget, entries) for controls wrapped with an inline label or
        # their controlling Boolean; the unit shows while any entry is visible
        self.units = units or []
        self.visibility = {
            id(entry["widget"]): bool(entry["trait"].metadata.get("visible", True))
            for entry in entries
        }

    def setVisible(self, widget, visible):
        self.visibility[id(widget)] = bool(visible)
        self.refresh()

    def refresh(self):
        for entry in self.entries:
            widget = entry["widget"]
            widget.setVisible(self.visibility[id(widget)])

        for unitWidget, unitEntries in self.units:
            unitWidget.setVisible(any(
                self.visibility[id(entry["widget"])]
                for entry in unitEntries
            ))

        self.formLayout.setRowVisible(
            self.container, any(self.visibility.values())
        )
        self.container.layout().invalidate()
        self.container.updateGeometry()


#####################################################################
# Grey an inline label together with its control
#####################################################################
def _pglSetStyleProperty(widget, name, value):
    """Set a dynamic property used by the stylesheet (e.g. QPushButton[needsValue="true"]) and restyle the widget"""
    if widget.property(name) == value: return
    widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class _pglButtonCheckSignal(QObject):
    """Brings the result of a button check from its background thread to the dialog (see _runButtonCheck)"""
    finished = Signal(object, int, object)


#####################################################################
# A window showing what a settings method (an action button's runFunction) prints
#####################################################################
class _pglThreadOutput:
    """Stands in for sys.stdout or sys.stderr: what a thread registered with route() writes goes to
    its function; what other threads write goes where it went before. Installed once (see install)."""
    _lock = threading.Lock()
    _routes = {}

    # ================================================================
    def __init__(self, original):
        self.original = original

    # ================================================================
    def write(self, text):
        route = self._routes.get(threading.get_ident())
        if route is None: return self.original.write(text)
        route(text)
        return len(text)

    # ================================================================
    def flush(self):
        if self._routes.get(threading.get_ident()) is None: self.original.flush()

    # ================================================================
    def __getattr__(self, name):
        return getattr(self.original, name)

    # ================================================================
    @classmethod
    def install(cls):
        with cls._lock:
            if not isinstance(sys.stdout, cls): sys.stdout = cls(sys.stdout)
            if not isinstance(sys.stderr, cls): sys.stderr = cls(sys.stderr)

    # ================================================================
    @classmethod
    def route(cls, function):
        """Send what this thread prints to function (None: as before)."""
        if function is None: cls._routes.pop(threading.get_ident(), None)
        else: cls._routes[threading.get_ident()] = function


# ================================================================
def _pglTextColumns(view, width=None):
    """(columns, wideColumns) for pglMessages.setThreadWidth: how many columns of view's font fit across view (a QPlainTextEdit or
    QTextEdit; or width pixels, e.g. while it is hidden), room for its scroll bar always kept so it does not change as the bar comes
    and goes, and how many columns an emoji takes in that font, so what a thread prints into it does not wrap."""
    metrics = view.fontMetrics()
    columnWidth = max(metrics.horizontalAdvance("0" * 10) / 10, 1)
    wideColumns = max(metrics.horizontalAdvance(symbol * 10) / 10 for symbol in ("❌", "⚠️", "✅")) / columnWidth
    room = (view.contentsRect().width() if width is None else width) - view.verticalScrollBar().sizeHint().width() - 2 * view.document().documentMargin() - 4
    return max(int(room // columnWidth), 20), round(wideColumns, 3)


# ================================================================
def _pglSlideWindow(window, targetX, holder, onFinished=None):
    """Slide window sideways (animated, 250 ms) so its left edge is at targetX, kept on its screen: how a settings dialog moves
    over to make room for a window beside it (_PlotWindow, _pglRunOutputDialog) and back. holder owns the animation. Returns
    the animation, or None if the window is already there (onFinished is then not called)."""
    screenRect, rect = window.screen().availableGeometry(), window.frameGeometry()
    targetX = max(screenRect.left(), min(targetX, screenRect.right() - rect.width() + 1))
    shiftX = targetX - rect.left()
    if not shiftX: return None
    animation = QPropertyAnimation(window, b"pos", holder)
    animation.setDuration(250)
    animation.setStartValue(window.pos())
    animation.setEndValue(window.pos() + QPoint(shiftX, 0))
    animation.setEasingCurve(QEasingCurve.InOutCubic)
    if onFinished is not None: animation.finished.connect(onFinished)
    animation.start()
    return animation


class _pglAttentionBox(QObject):
    """
    Shows pglMessages.attention (something someone must do now, e.g. approve a Duo push on their phone) as a dialog in front of
    window, from any thread: handler is what pglMessages.setAttentionHandler takes, in the thread that does the work. The dialog
    says text large and bold, and that it closes by itself, which it does when attention's block ends (or it can be dismissed).
    Made in the GUI thread. The run output window (_pglRunOutputDialog: Verify, Setup, Store in keychain) and the database
    viewer's starting of runs (pglDatabaseViewer.startRun) show it the same way.
    """
    shown = Signal(str, object)
    ended = Signal(object)
    # the text's size (points; the line under it 8 smaller) and color
    FONT_SIZE, COLOR = 22, "#3fb950"

    # ================================================================
    def __init__(self, window, title, onTop=None):
        """window: the window it is in front of; title: its title; onTop: a function saying whether it stays on top of other windows (None: no)."""
        super().__init__(window)
        self.window, self.title, self.onTop = window, title, onTop or (lambda: False)
        self.shown.connect(self._show)
        self.ended.connect(self._end)

    # ================================================================
    def handler(self, text):
        """pglMessages.attention in a thread: show text, returning the function that closes it (None if the window is gone)."""
        token = {}
        if not self._emit(self.shown, text, token): return None
        return lambda: self._emit(self.ended, token)

    # ================================================================
    def _emit(self, signal, *values):
        """Emit from the thread, unless the window is gone."""
        try:
            import shiboken6
            if not shiboken6.isValid(self): return False
        except ImportError:
            pass
        try:
            signal.emit(*values)
            return True
        except RuntimeError:
            return False

    # ================================================================
    def _show(self, text, token):
        import html
        box = QMessageBox(self.window)
        box.setWindowTitle(self.title)
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(f"<p style='font-size: {self.FONT_SIZE}pt; font-weight: bold; color: {self.COLOR};'>{html.escape(text)}</p>"
                    f"<p style='font-size: {self.FONT_SIZE - 8}pt;'>This closes by itself when it is done.</p>")
        box.setStandardButtons(QMessageBox.StandardButton.Close)
        box.button(QMessageBox.StandardButton.Close).setText("Dismiss")
        box.setWindowModality(Qt.WindowModality.NonModal)
        if self.onTop(): box.setWindowFlags(box.windowFlags() | Qt.WindowStaysOnTopHint)
        box.show()
        box.raise_()
        token["box"] = box

    # ================================================================
    def _end(self, token):
        box = token.get("box")
        if box is not None and box.isVisible(): box.done(0)


class _pglRunOutputDialog(QDialog):
    """
    Runs function(ask=...) in a background thread and shows what it prints as it goes (what an
    action button with runFunction metadata runs, e.g. a runner's Verify or Setup). ask(question)
    asks a yes/no question in a message box (from the thread, which waits for the answer);
    ask(question, folder) offers folder in a field that can be changed (e.g. where to install
    Miniforge), returning the folder chosen or None. The
    line at the bottom says when it is done: a True result is "done", False "did not succeed";
    an exception is shown with its traceback. Closing the window while it runs stops showing
    its output only (the thread goes on until the program ends).

    Like a display's plot (_PlotWindow), it opens beside the dialog it was opened from: the dialog
    slides to the right edge of the screen and this window fills the screen to its left, as tall
    as the dialog and level with it; the
    dialog slides back to the middle when the last such window closes.

    notice: shown above the output in bold green while it runs (e.g. "Check Duo on your phone").
    A function that returns {"headline": text, "level": "ok", "warning" or "critical"} has its headline (e.g. a one-line summary of what
    it found) shown in the notice's place once done, bold green, yellow for a warning, or red when critical.
    resultLabels (ok, failed): the line at the bottom says ok in bold green when function returns
    anything but False, failed in bold red when it returns False or raises an error marked
    rejected (error.rejected, e.g. a password refused), and that it did not finish (in red) for
    other errors, which are shown as their message rather than a traceback. onFinished(ok) is
    called (in the GUI) when it is done.

    closeAsks False: closing the window while it runs just stops showing it, without asking (e.g. Setup, which runs in a process of
    its own and which pressing Setup again shows).

    closeCancels: closing the window while it runs cancels it, without asking (e.g. Check load): onFinished(None) is called at
    once (so the button that opened it can be pressed again), and what the function prints or returns from then on is ignored (it
    cannot be stopped mid-call, so it ends on its own, e.g. when its SSH command times out).

    What the function prints is as wide as the output (pglMessages.setThreadWidth), so lines and
    the rules around warnings do not wrap, and is colored: problems (✗ lines, warnings) red, minor
    warnings yellow, what is fine (✓ lines) green; the rules themselves and the callers' names are
    left out. Something someone must do now (pglMessages.attention, e.g. approve a Duo push) comes
    up as a dialog in front, which closes by itself when it is done (or can be dismissed).
    """
    # the output's and status line's font size (points), and the colors of a result and of the output's lines
    FONT_SIZE = 14
    # (minor warnings, and a headline's warning, in yellow readable on the dark gray)
    OK_COLOR, FAILED_COLOR, MINOR_COLOR, QUIET_COLOR, TEXT_COLOR = "#3fb950", "#f85149", "#e3b341", "#8b9099", "#d6d9de"
    WARNING_COLOR = MINOR_COLOR
    # rows of one symbol pglMessages prints around a warning or emphasized message (pglMessages.rule), and the color of what is inside
    RULES = (("❌", FAILED_COLOR), ("⚠️", MINOR_COLOR), ("✅", OK_COLOR), ("+=", None), ("=", None))
    printed = Signal(str)
    fixShown = Signal(str, str, str, object)
    asked = Signal(str, object)
    finished = Signal(object, str)

    # ================================================================
    def __init__(self, parent, title, function, notice=None, resultLabels=None, onFinished=None, closeCancels=False, closeAsks=True, windowTitle=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QPlainTextEdit
        from PySide6.QtGui import QFontDatabase
        # windowTitle: its title bar's (and its questions'), e.g. "Setup: luxardo"; title (e.g. "Setup") is what its messages call it
        self.windowName = windowTitle or title
        self.setWindowTitle(self.windowName)
        self.resize(760, 480)
        self.setStyleSheet(parent.styleSheet() if parent is not None else "")
        layout = QVBoxLayout(self)
        self.notice = QLabel(notice or "")
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet(f"font-size: {self.FONT_SIZE + 4}pt; font-weight: bold; color: {self.OK_COLOR};")
        self.notice.setVisible(bool(notice))
        layout.addWidget(self.notice)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setPointSize(_pglTextSize(self.FONT_SIZE))
        self.output.setFont(font)
        self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.output.setStyleSheet(f"QPlainTextEdit {{ background-color: #26282c; color: {self.TEXT_COLOR}; border: 1px solid #3a3d42; }}")
        layout.addWidget(self.output, 1)
        row = QHBoxLayout()
        self.status = QLabel(f"{title} …")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"font-size: {self.FONT_SIZE}pt;")
        row.addWidget(self.status, 1)
        # the output as plain text on the clipboard (e.g. to paste into a message)
        self.copyButton = QPushButton("Copy output")
        self.copyButton.setAutoDefault(False)
        self.copyButton.setToolTip("Copy everything shown above to the clipboard, as plain text")
        self.copyButton.clicked.connect(self._copyOutput)
        row.addWidget(self.copyButton)
        # Dismiss when closing it only stops showing it (closeAsks False, e.g. Setup, which goes on in a process of its own): it is just a message
        # replaced: closed because another such window opens from the same dialog (see _pglTraitsDialog's run buttons), so the dialog stays beside it
        self.replaced = False
        self.closeButton = QPushButton("Close" if closeAsks else "Dismiss")
        if not closeAsks: self.closeButton.setToolTip(f"Stop showing this window. {title} goes on in a process of its own; its button shows this window again while it runs")
        self.closeButton.setAutoDefault(False)
        self.closeButton.clicked.connect(self.close)
        row.addWidget(self.closeButton)
        layout.addLayout(row)
        self.title, self.running, self.placed, self.ownerAnimations = title, True, False, []
        self.resultLabels, self.onFinished, self.rejected = resultLabels, onFinished, False
        self.closeCancels, self.cancelled, self.closeAsks = closeCancels, False, closeAsks
        # the output's width in its font's columns, and an emoji's (for pglMessages), and the output not yet colored (a line not ended)
        self.columns, self.pending, self.block, self.started, self.function = (100, 2.0), "", None, False, function
        # a settings dialog stays on top of other windows, so this window must too, or it opens hidden behind it
        self.onTop = parent is not None and bool(parent.window().windowFlags() & Qt.WindowStaysOnTopHint)
        if self.onTop: self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.printed.connect(self._append)
        self.asked.connect(self._ask)
        self.finished.connect(self._done)
        # pglMessages.attention in the thread: a dialog in front (_pglAttentionBox)
        self.attention = _pglAttentionBox(self, title, onTop=lambda: self.onTop)
        self.fixShown.connect(self._showFix)
        self.fixes = []
        _pglThreadOutput.install()

    # ================================================================
    def _copyOutput(self):
        """Put the output (and the line saying how it ended) on the clipboard as plain text; the button says Copied for a moment."""
        text = self.output.toPlainText().rstrip()
        if not self.running and self.status.text(): text += "\n" + self.status.text()
        QApplication.clipboard().setText(text + "\n")
        self.copyButton.setText("Copied")
        QTimer.singleShot(1500, self, lambda: self.copyButton.setText("Copy output"))

    # ================================================================
    def _start(self):
        """Run the function in a thread, printing at the output's width (once the window is placed, so its width is known)."""
        if self.started: return
        self.started = True
        function = self.function

        def work():
            _pglThreadOutput.route(self._emitPrinted)
            # warnings without the caller's name, which this window leaves out, and not broken into lines (the output wraps them to its
            # own width, so a sentence is never cut short when the window is resized or the output copied)
            pglMessages.setThreadWidth(lambda: self.columns, callerNames=False, wrap=False)
            pglMessages.setAttentionHandler(self.attention.handler)
            pglMessages.setFixHandler(self._fixFromThread)
            try:
                result, problem = function(ask=self._askFromThread), ""
            except Exception as error:
                # with result labels, the error's message (the result line says what it means); else its traceback
                self.rejected = bool(getattr(error, "rejected", False))
                result, problem = None, (str(error) or type(error).__name__) if self.resultLabels else traceback.format_exc()
            finally:
                _pglThreadOutput.route(None)
                pglMessages.setThreadWidth(None)
                pglMessages.setAttentionHandler(None)
                pglMessages.setFixHandler(None)
            self._emit(self.finished, result, problem)

        threading.Thread(target=work, name=f"pglRunOutput:{self.title}", daemon=True).start()

    # ================================================================
    def _measureColumns(self):
        """The output's width in columns of its font (room for the scroll bar always kept, so it does not change as the bar comes and
        goes), and how many columns an emoji takes in it, for what the thread prints (pglMessages.setThreadWidth)."""
        self.columns = _pglTextColumns(self.output)

    # ================================================================
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._measureColumns()

    # ================================================================
    def showEvent(self, event):
        """The first time it shows: the dialog it was opened from slides to the right edge of the screen, and this window fills the
        screen to its left (as a display's plot does); then in front."""
        super().showEvent(event)
        if not self.placed:
            self.placed = True
            self._placeBeside(self.parentWidget())
            self.layout().activate()
            self._measureColumns()
            self._start()
        self.raise_()
        self.activateWindow()

    # ================================================================
    def _placeBeside(self, parent):
        """Slide parent's window to the right edge of its screen, and fill the screen to its left at that window's top and height (so
        the two show as one height), as wide as there is room but at most twice that window's width. A window that is itself beside
        another (a tool's dialog beside the External tools list: _pglTraitsDialog._openBeside) slides over with it, that one at the
        right edge and it to its left."""
        if parent is None: return
        owner = parent.window()
        screen = owner.screen() or self.screen()
        if screen is None: return
        gap, screenRect, ownerRect = 8, screen.availableGeometry(), owner.frameGeometry()
        # the windows to the right of this one, from the owner to the rightmost (the one it is beside, and so on)
        row = [owner]
        while isinstance(getattr(row[-1], "_besideOf", None), QWidget) and row[-1]._besideOf.isVisible(): row.append(row[-1]._besideOf)
        right = screenRect.right() + 1
        self.ownerAnimations = []
        for window in reversed(row):
            right -= window.frameGeometry().width()
            self.ownerAnimations.append(_pglSlideWindow(window, right, window))
            right -= gap
        ownerLeft = right + gap
        frameWidth, frameHeight = self.frameGeometry().width() - self.width(), self.frameGeometry().height() - self.height()
        width = min(max(0, ownerLeft - screenRect.left() - gap), 2 * ownerRect.width())
        minimum = self.minimumSizeHint().expandedTo(self.minimumSize())
        self.resize(max(minimum.width(), 400, width - frameWidth), max(minimum.height(), ownerRect.height() - frameHeight))
        self.move(max(screenRect.left(), ownerLeft - gap - self.frameGeometry().width()), ownerRect.top())

    # ================================================================
    def _question(self, text):
        """Ask a yes or no question in a message box in front of this window (kept on top like it). Returns whether the answer was yes."""
        box = QMessageBox(QMessageBox.Icon.Question, self.windowName, text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        if self.onTop: box.setWindowFlags(box.windowFlags() | Qt.WindowStaysOnTopHint)
        self.raise_()
        return box.exec() == QMessageBox.StandardButton.Yes

    # ================================================================
    def _emit(self, signal, *values):
        """Emit from the thread, unless the window is gone."""
        try:
            import shiboken6
            if not shiboken6.isValid(self): return False
        except ImportError:
            pass
        try:
            signal.emit(*values)
            return True
        except RuntimeError:
            return False

    # ================================================================
    def _emitPrinted(self, text):
        self._emit(self.printed, text)

    # ================================================================
    def _append(self, text):
        """Add what the thread printed, a line at a time once each line ends (see _appendLine); nothing once cancelled (closeCancels)."""
        if self.cancelled: return
        lines = (self.pending + text).split("\n")
        self.pending = lines.pop()
        for line in lines: self._appendLine(line)

    # ================================================================
    def _appendLine(self, line, color=None, bold=False):
        """Add a line in its color: a rule (a row of one symbol around a warning) is left out, starting or ending a block in its color;
        ✗ lines are red, ✓ lines green, – lines gray. The caller's name pglMessages starts a message with is left out."""
        from PySide6.QtGui import QTextCursor, QTextCharFormat, QColor, QFont
        stripped = line.strip()
        for unit, unitColor in self.RULES:
            if len(stripped) >= 2 * len(unit) and stripped.replace(unit, "") == "":
                self.block = None if self.block == unit else unit
                return
        if color is None:
            blockColor = dict(self.RULES).get(self.block)
            if blockColor is not None: color, bold = blockColor, blockColor == self.FAILED_COLOR
            elif stripped.startswith("✗"): color, bold = self.FAILED_COLOR, True
            elif stripped.startswith("✓"): color = self.OK_COLOR
            elif stripped.startswith("–"): color = self.QUIET_COLOR
            elif self.block is not None: bold = True
        line = re.sub(r"^\((?:[\w.:<>-]+)\) (?:⚠️ )?", "", line)
        textFormat = QTextCharFormat()
        textFormat.setForeground(QColor(color or self.TEXT_COLOR))
        if bold: textFormat.setFontWeight(QFont.Weight.Bold)
        cursor = self.output.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(line + "\n", textFormat)
        self.output.setTextCursor(cursor)
        self.output.ensureCursorVisible()

    # ================================================================
    def _fixFromThread(self, title, text, commands, actions):
        """pglMessages.fix in the thread: a dialog in front saying what happened and how to fix it (see _showFix)."""
        if not self._emit(self.fixShown, title, text, commands, actions): raise RuntimeError("The window is gone.")

    # ================================================================
    def _showFix(self, title, text, commands, actions):
        """A dialog in front (not blocking): title in bold red (what happened), text (what to do), the commands to run in a box with a
        button copying them, a button for each action ((label, function): called here, a warning shown if it fails), and Close."""
        from PySide6.QtWidgets import QPlainTextEdit
        from PySide6.QtGui import QFontDatabase
        dialog = QDialog(self)
        dialog.setWindowTitle(self.windowName)
        dialog.setStyleSheet(self.styleSheet())
        layout = QVBoxLayout(dialog)
        heading = QLabel(title)
        heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.setWordWrap(True)
        heading.setStyleSheet(f"font-size: {self.FONT_SIZE + 4}pt; font-weight: bold; color: {self.FAILED_COLOR};")
        layout.addWidget(heading)
        body = QLabel(text)
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setStyleSheet(f"font-size: {self.FONT_SIZE}pt;")
        layout.addWidget(body)
        row = QHBoxLayout()
        if commands:
            box = QPlainTextEdit(commands.rstrip())
            box.setReadOnly(True)
            font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
            font.setPointSize(_pglTextSize(self.FONT_SIZE - 1))
            box.setFont(font)
            box.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            box.setStyleSheet(f"QPlainTextEdit {{ background-color: #26282c; color: {self.TEXT_COLOR}; border: 1px solid #3a3d42; }}")
            lines = commands.rstrip().count("\n") + 1
            box.setMinimumHeight(min(lines, 16) * box.fontMetrics().lineSpacing() + 24)
            box.setMinimumWidth(min(max(len(line) for line in commands.splitlines()) + 4, 110) * box.fontMetrics().horizontalAdvance("M"))
            layout.addWidget(box, 1)
            copy = QPushButton("Copy commands")
            copy.setAutoDefault(False)

            def copyCommands():
                QApplication.clipboard().setText(commands.rstrip() + "\n")
                copy.setText("Copied")
                QTimer.singleShot(1500, copy, lambda: copy.setText("Copy commands"))
            copy.clicked.connect(copyCommands)
            row.addWidget(copy)
        for label, function in actions:
            button = QPushButton(label)
            button.setAutoDefault(False)

            def act(_checked=False, label=label, function=function):
                # an action opens something else (e.g. Terminal), which must be able to come in front of these windows
                self._stopStayingOnTop()
                try: function()
                except Exception as error: QMessageBox.warning(dialog, self.title, f"{label} did not work: {pglMessages.formatError(error)}")
            button.clicked.connect(act)
            row.addWidget(button)
        row.addStretch(1)
        close = QPushButton("Close")
        close.setAutoDefault(False)
        close.clicked.connect(dialog.close)
        row.addWidget(close)
        layout.addLayout(row)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        if self.onTop: dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowStaysOnTopHint)
        self.fixes.append(dialog)
        dialog.destroyed.connect(lambda *_: self.fixes.remove(dialog) if dialog in self.fixes else None)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    # ================================================================
    def _stopStayingOnTop(self):
        """Let other programs' windows (e.g. a Terminal an action opened) come in front: this window, the dialog it was opened from and
        its fix dialogs stop staying on top. Changed on their native windows, which hides none of them (as hiding the dialog, which runs
        modally, would close it)."""
        windows = [self, *self.fixes] + ([self.parentWidget().window()] if self.parentWidget() is not None else [])
        for window in windows:
            if window.windowHandle() is not None: window.windowHandle().setFlag(Qt.WindowStaysOnTopHint, False)
        self.onTop = False

    # ================================================================
    def _askFromThread(self, question, folder=None):
        """Ask question in the window and wait for the answer: yes or no (False if the window is gone); with folder, a folder offered in
        a field that can be changed, returning the folder chosen, or None if declined (or the window is gone)."""
        answer = {"event": threading.Event(), "yes": False, "folder": folder}
        if not self._emit(self.asked, question, answer): return None if folder is not None else False
        while not answer["event"].wait(0.5):
            try:
                import shiboken6
                if not shiboken6.isValid(self) or not self.isVisible(): return None if folder is not None else False
            except ImportError:
                pass
        if folder is not None:
            chosen = answer["folder"] if answer["yes"] else None
            print(f"{question} {chosen if chosen else '(declined)'}")
            return chosen
        print(f"{question} {'yes' if answer['yes'] else 'no'}")
        return answer["yes"]

    # ================================================================
    def _ask(self, question, answer):
        try:
            if answer.get("folder") is not None:
                chosen = self._folderQuestion(question, answer["folder"])
                answer["yes"], answer["folder"] = chosen is not None, chosen
            else: answer["yes"] = self._question(question)
        finally:
            answer["event"].set()

    # ================================================================
    def _folderQuestion(self, text, folder):
        """Ask text in a dialog in front of this window, with folder in a field that can be changed (e.g. where to install something).
        Returns the folder (as typed; blank is the one offered), or None if declined."""
        from PySide6.QtWidgets import QLineEdit
        dialog = QDialog(self)
        dialog.setWindowTitle(self.windowName)
        dialog.setStyleSheet(self.styleSheet())
        dialog.setPalette(_pglTraitsDialog._darkPalette())
        dialog.setMinimumWidth(560)
        layout = QVBoxLayout(dialog)
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setStyleSheet(f"font-size: {self.FONT_SIZE}pt; color: #eaecef;")
        layout.addWidget(label)
        field = QLineEdit(folder)
        field.setStyleSheet(f"QLineEdit {{ font-size: {self.FONT_SIZE}pt; background-color: #1e1f22; color: #eaecef; border: 1px solid #3a3d42; padding: 4px; }}")
        layout.addWidget(field)
        row = QHBoxLayout()
        row.addStretch(1)
        decline, accept = QPushButton("Don't install"), QPushButton("Install here")
        decline.setAutoDefault(False)
        accept.setDefault(True)
        decline.clicked.connect(dialog.reject)
        accept.clicked.connect(dialog.accept)
        row.addWidget(decline)
        row.addWidget(accept)
        layout.addLayout(row)
        if self.onTop: dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowStaysOnTopHint)
        # tall enough for the wrapped text at the dialog's width
        label.setMinimumWidth(540)
        label.setMinimumHeight(label.heightForWidth(540))
        dialog.adjustSize()
        self.raise_()
        if dialog.exec() != QDialog.DialogCode.Accepted: return None
        return field.text().strip() or folder

    # ================================================================
    def _done(self, result, problem):
        self.running = False
        # cancelled by closing the window (closeCancels): its button was given back then, and what it found is not wanted
        if self.cancelled: return
        if self.pending: self._append("\n")
        if self.resultLabels:
            # a result {"headline": text, "level": "ok", "warning" or "critical", "ok": bool} puts its headline in the line at the top once
            # done: green, yellow for a warning, red if critical
            headline = result.get("headline") if isinstance(result, dict) else None
            ok = not problem and (result.get("ok", True) if isinstance(result, dict) else result is not False)
            if problem: self._appendLine("\n" + problem, color=self.FAILED_COLOR, bold=True)
            text = self.resultLabels[0] if ok else self.resultLabels[1] if (self.rejected or not problem) else f"{self.title} did not finish: see above."
            self.status.setText(text)
            self.status.setStyleSheet(f"font-size: {self.FONT_SIZE + 4}pt; font-weight: bold; color: {self.OK_COLOR if ok else self.FAILED_COLOR};")
            if headline and not problem:
                self.notice.setText(str(headline))
                color = {"critical": self.FAILED_COLOR, "warning": self.WARNING_COLOR}.get(result.get("level"), self.OK_COLOR)
                self.notice.setStyleSheet(f"font-size: {self.FONT_SIZE + 4}pt; font-weight: bold; color: {color};")
                self.notice.setVisible(True)
            else: self.notice.setVisible(False)
            self.closeButton.setDefault(True)
            if self.onFinished is not None:
                try: self.onFinished(ok)
                except Exception as error: pglMessages.warning(f"Could not update the settings after {self.title} ({type(error).__name__}: {error}).", level=1)
            return
        if problem:
            self._append("\n" + problem)
            self.status.setText(f"{self.title} failed: see above.")
        elif result is False:
            self.status.setText(f"{self.title}: not ready (see above).")
        else:
            self.status.setText(f"{self.title}: done.")
        self.closeButton.setDefault(True)

    # ================================================================
    def closeEvent(self, event):
        if self.running and self.closeCancels and not self.cancelled:
            # cancelled: the button that opened it can be pressed again now; the function's result, when it comes, is ignored (_done)
            self.cancelled = True
            if self.onFinished is not None:
                try: self.onFinished(None)
                except Exception as error: pglMessages.warning(f"Could not update the settings after cancelling {self.title} ({type(error).__name__}: {error}).", level=1)
        elif self.running and not self.cancelled and self.closeAsks:
            if not self._question(f"{self.title} is still running. Close the window anyway? It goes on, but its output is no longer shown."):
                event.ignore()
                return
        super().closeEvent(event)
        # the last of these windows beside the dialog closed: the dialog slides back to the middle of the screen
        owner = self.parentWidget().window() if self.parentWidget() is not None else None
        if owner is not None and not self.replaced and owner.isVisible() and not any(window is not self and window.isVisible() for window in owner.findChildren(_pglRunOutputDialog)):
            # (a dialog beside another, e.g. a tool's beside the External tools list, goes back beside it: the two across the middle)
            besideOf = getattr(owner, "_besideOf", None)
            if isinstance(besideOf, _pglTraitsDialog) and besideOf.isVisible(): besideOf._arrangeBeside(owner, slide=True)
            else:
                screenRect = owner.screen().availableGeometry()
                _pglSlideWindow(owner, screenRect.left() + (screenRect.width() - owner.frameGeometry().width()) // 2, owner)


class _pglFocusHint(QObject):
    """A text field's gray hint (its pglHint property, see placeholderFunction): gone while the field has the focus, back when it
    loses it (if still empty). The hint is placeholder text, so it is never selected, copied or saved."""
    # ================================================================
    def eventFilter(self, edit, event):
        if event.type() == QEvent.Type.FocusIn: edit.setPlaceholderText("")
        elif event.type() == QEvent.Type.FocusOut: edit.setPlaceholderText(str(edit.property("pglHint") or ""))
        return False


class _pglEnabledMirror(QObject):
    """Keep a label's enabled state equal to its control's, e.g. under contingentOn."""
    # ================================================================
    def __init__(self, control, label):
        super().__init__(control)
        self.label = label
        label.setEnabled(control.isEnabled())
        control.installEventFilter(self)

    # ================================================================
    def eventFilter(self, watched, event):
        if event.type() == QEvent.EnabledChange: self.label.setEnabled(watched.isEnabled())
        return False


class _pglCompactRowLayout:
    """
    Adapt existing setRowVisible(widget, visible) calls for grouped controls.

    Other layout operations continue to use the original QFormLayout.
    """

    def __init__(self, formLayout, group):
        self.formLayout = formLayout
        self.group = group

    def setRowVisible(self, widget, visible):
        if id(widget) in self.group.visibility:
            self.group.setVisible(widget, visible)
        else:
            self.formLayout.setRowVisible(widget, visible)

    def __getattr__(self, name):
        return getattr(self.formLayout, name)

#######################################
# _pglTraitsDialog
# Actual code for the pglTraitsDialog, but this 
# gets run by pglTraitsDialogStandalone so that it avoids
# crashy-conflicty behavior with jupyter notebooks
#######################################
class _pglTraitsDialog(QDialog):
    """
    Puts up a PySide6 dialog to edit the traits of a settings class.

    Usage:
        newSettings = pglTraitsDialog(settings).run()
        if newSettings is not None:
            # user hit OK
        else:
            # user hit Cancel

    The settings passed in are copied. The copy has a field _dialog set to
    this dialog. When traits on the copy change (either from the dialog or
    programmatically), the settings can check if _dialog is not None and
    call the small trait API exposed here:

        _dialog.enable(traitName, isEnabled)
        _dialog.visible(traitName, isVisible)
        _dialog.set(traitName, value)

    Trait metadata fullWidth=True shows a control without its label, spanning the
    row at the height and font of the full width action buttons (isButton=True).
    An action button is as wide as the other controls (in their column, with
    nothing to its left) when the dialog has controls there, and spans the row
    when it has none (only buttons and full width controls, e.g. pgl.launcher());
    fieldWidth=True or False on the button says which instead.
    An action button with valueTrait="name" sets that trait (in the caller): it
    shows the trait's value once it has one, and until then is highlighted
    (green) as something still to do. A text trait with pattern=r"..." (a regular
    expression the whole text must match, with patternHint shown when it is
    empty) refuses characters that can't lead to a match and keeps the dialog
    from closing with OK until it matches. contingentOn="name" enables a control
    while that trait is True (Bool) or not empty (text or list), or, for a choice
    (Enum), while it is one of the control's contingentValues (a list; for a
    Boolean or text too, e.g. [False] to enable it while a Boolean is off); with
    contingentHide=True it is hidden, rather than gray, while not enabled.
    contingentOn can be a list of names, all of whose conditions must hold, with
    contingentValues a dict of lists by name (names not in it as above), and
    contingentHide a list of the names whose condition hides the control (the
    others gray it), e.g. contingentOn=["stanfordSignIn", "sharedLogin"],
    contingentValues={"stanfordSignIn": [False], "sharedLogin": [False]},
    contingentHide=["stanfordSignIn"]. A trait with editFunction="method" calls
    method(value) after it is edited in the dialog, and only then (not as settings are
    loaded or saved), e.g. a check that may put a tick box back. A text
    trait with choicesFunction="method" is a dropdown of method()'s choices (a list
    of values, or of (value, label) pairs), e.g. the names of settings profiles; a
    value not among them is shown too, marked not found. A trait with
    property="name" shows and edits that trait instead (e.g. the same value under
    another label, with contingentHide, and serialize=False so it is not saved
    twice). An edit that changes other traits (e.g. defaults filled in by an
    @observe of the settings) shows their new values; rows that contingentHide shows or
    hides refit the dialog's height. A text trait with a set button and
    buttonWindow=True runs its buttonFunction in a window beside the dialog (as
    Verify does), with the text of buttonNoticeFunction() above the output in bold
    green while it runs (e.g. "Check Duo on your phone") and buttonResultLabels
    (ok, failed) as its result, green or red (e.g. ["Password verified", "Password
    rejected"]). A text trait with placeholderFunction="method" shows method()'s
    text in gray while the field is empty and not being edited (e.g. "Password saved
    (Dec 29, 2026)"), asked again when a trait in placeholderOn changes. displayFormat
    (e.g. "Task: {}") is how a dropdown shows its choice (the list of choices is
    plain) and how a valueTrait button shows its value. A List dropdown with
    checkingFormat (e.g. "{} (checking status…)") shows its choice so while a
    button colored by its state for that choice (stateOn) is being checked. A choicesFunction dropdown
    with choicesOn=["trait", ...] is listed again when one of those traits changes. section="Title" on a trait
    starts a section: a header with the title and a thin line above it (an empty
    title adds only space). group="Title" on a trait starts a group: it and the
    traits after it, up to the next with group metadata (group="" ends one),
    in a rounded box with the title at its top. A settings class with
    dialogColumns = 2 sets its groups out in two columns, in order down each,
    a group never split between columns; rows before its first group go
    across the top. initialFocus=True gives a control the keyboard focus
    when the dialog opens. startText is what an empty text field starts with
    (e.g. "s", with the cursor after it). An action button with
    checkFunction="method" starts disabled (gray) while that method of the settings
    runs in a background thread, when the dialog opens and again whenever a trait
    named in checkOn (a list of trait names) changes. The method returns
    (isReady, label), (isReady, label, details) or (isReady, label, details,
    recheckSeconds), the last to run it again (quietly) after that long, e.g.
    while something it waits for is running: the button is enabled and
    highlighted (green) when isReady, the label is shown in the button with
    displayFormat (e.g. "Upload to database ({})"), so a gray button says why
    (e.g. "database unavailable"), and the details (or the label) are added to its
    tooltip. While the check runs the button shows "checking...". The method must
    not use Qt. disabledLabel is what a button shows while it is disabled (e.g. by
    contingentOn), to say why, e.g. "Run (subjectID not set)". An action button
    with runFunction="method" runs that method of the settings as method(ask=...)
    in a window showing what it prints, leaving the dialog open; ask(question) asks
    yes or no there, and a False result is shown as not ready (closeAsks=False:
    closing that window while it runs does not ask first, e.g. for something that
    goes on anyway). labelFunction="method" labels an action button as that method
    of the settings says, asked every few seconds (e.g. Setup says Show setup while
    one runs). titleFunction="method" titles a runFunction button's window as that
    method of the settings says, given the button's name (e.g. "Setup: luxardo").
    Only one such window is open at a time: pressing another of these buttons closes
    it first. An action button
    with clickFunction="method" calls that method of the settings (with no
    arguments) and leaves the dialog open, e.g. to open another dialog from it
    (if it returns True, it changed the settings, which are then shown again).
    With opensBeside=True too, the method returns settings to show in a dialog
    beside this one, as wide as it, on its left (this one sliding over; one at
    a time: another such button replaces it), e.g. a tool's dialog from the
    External tools list; closed, this one slides back (_openBeside).
    Settings with okButtonLabel (e.g. "Run") show it on the OK button. A Float
    with stepButtons=False is a compact field (like backgroundColor's R, G and B)
    without the --, -, + and ++ buttons beside it, so several fit on one row
    (sameRow); decimals=n shows it with n decimals (default 1). A List of
    numbers with textList=True is typed as text, e.g. "4, 5, 6" (blank: None,
    shown as its patternHint). A List of numbers with dimensions=["width",
    "height"] is shown on one line, a field for each, with a link button:
    while linked (linked=True, the default, starts it so) changing one changes
    the others to keep their proportions; a blank field is None when its items
    allow it (shown as patternHint, else "auto"). itemColors
    (a dict of each choice of an Enum or List dropdown to a color, e.g.
    {"red": "#e5534b"}) shows a swatch of its color beside each choice, and
    beside the one chosen. A text trait with isColor=True holds a color as
    "#rrggbb": a button in that color, showing it, which opens a color picker.

    A text trait that allows None with commandFunction="method" is a command line
    (e.g. the program an action runs): a box showing method()'s command line, the
    one the options make, which follows the options as they change, and a Free
    edit check box. Checked, the box is editable text, the trait holds it, and the
    traits named in commandFrom (a list, the options the command is made from) are
    grayed; unchecked, the edits are dropped, the trait is None and the box shows
    method()'s command again.

    A text trait with lines=N (and none of the metadata above) is a box N lines
    tall to type text in, wrapped to its width (e.g. notes).

    A text trait with statusFunction="method" is a read-only status box (lines=3
    lines tall by default): method() runs in a background thread when the dialog
    opens, again whenever a trait named in statusOn changes, and after a button
    with runFunction or clickFunction finishes; the box shows what it returns
    (text), "Checking..." while it runs. The method must not use Qt. An action
    button with stateFunction="method" is colored by what method() returns, run
    the same way (again when a trait in stateOn changes): "good" a muted green,
    "partial" a muted yellow, "none" gray, or (state, details), details added to
    its tooltip; it stays enabled.

    readOnly=True shows the settings for viewing only, as a widget to put in
    another window (e.g. the database viewer's view of a saved run): every
    control is disabled (their help still shows on hover), the form is not
    in its own scroll area, there are no OK/Cancel buttons, and no button
    checks are run. Fields the settings were saved without (their
    _pglMissingFields, see pglSerialize.updateTraitsFromDict) are left blank
    while they hold their defaults, as they were not set.
    """
    # height of full width controls: action buttons (a run button is double) and fullWidth=True traits
    fullWidthHeight = 40

    def __init__(self, settings, parent=None, title="Settings", readOnly=False):
        super().__init__(parent)

        try:
            self.readOnly = readOnly
            if readOnly: self.setWindowFlags(Qt.Widget)
            # Original settings remain untouched until the caller accepts edits.
            self.settings = copy.deepcopy(settings)
            self.settings._dialog = self

            self.traitWidgets = {}
            self._contingentFields = []
            self._contingentWarnings = set()
            # whether each contingentHide row is shown, to refit the dialog when that changes; fields with gray hints (placeholderFunction)
            self._contingentShown = {}
            self._placeholderFields = []
            self._compactGroups = []
            # text fields with a pattern (see _addText) and buttons showing a value (see _addActionButton)
            self._patternFields = []
            self._valueButtons = []
            # buttons enabled by a check run in a background thread (see _addActionButton, _runButtonCheck)
            self._checkButtons = []
            # buttons with disabledLabel metadata, shown while they are disabled (see _refreshContingencies)
            self._disabledLabelButtons = []
            # buttons whose label a method of the settings gives (labelFunction metadata, see _refreshButtonLabels)
            self._labelButtons = []
            # buttons at the bottom left (settings.buttons) enabled by a check of the settings (see _refreshCustomButtons)
            self._customButtonChecks = []
            self._checkSignal = _pglButtonCheckSignal()
            self._checkSignal.finished.connect(self._onButtonCheck)
            # command lines (commandFunction metadata, see _addCommandLine), refreshed with every change
            self._commandLines = []
            # status boxes (statusFunction metadata, see _addStatusBox) and buttons colored by a state (stateFunction metadata, see
            # _addActionButton), filled by checks run in background threads (_runStatusBox)
            self._statusBoxes = []
            # what those checks must have someone do now (pglMessages.attention, e.g. approve a Duo push as they log in), shown in front of
            # this dialog (made in the GUI thread as the first check starts); the dialog shown beside this one (_openBeside) and its slide
            self._statusAttention, self._besideDialog, self._besideAnimation = None, None, None
            # the control with initialFocus=True metadata, focused when the dialog opens (see showEvent)
            self._initialFocusWidget = None

            self._updatingWidget = False
            self.accepted_ = False
            # a live dialog (pglDialogs.liveDialog): called with the settings when a button is pressed, instead of closing (see
            # _sendToLiveHandler), and whether it is waiting for the answer (liveReply)
            self.liveHandler, self._liveWaiting = None, False

            self.setWindowTitle(title)
            self.setStyleSheet(self._darkStyle())
            # light text on dark for anything the style leaves to the palette, whatever the system's appearance
            self.setPalette(self._darkPalette())
            # wrap long help tooltips; the filter goes away with the dialog
            QApplication.instance().installEventFilter(_pglToolTipFilter(self))
            self._selectedSettings = {}

            self._buildUI()
            self._compactAllRows()
            self._refreshContingencies()
            # groups and columns (group, dialogColumns): the blocks into their columns, once their rows are as shown
            self._arrangeBlocks()
            if not readOnly:
                self._startButtonChecks()
                self._startStatusBoxes()

            # Scope this change to consolidated checkbox descriptions.
            # Indicator styling continues to come from the dialog stylesheet.
            for group in self._compactGroups:
                for entry in group.entries:
                    checkbox = entry["widget"]
                    if isinstance(checkbox, QCheckBox):
                        checkbox.setStyleSheet(
                            "QCheckBox { color: #ffffff; }"
                            "QCheckBox:disabled { color: #9aa0a6; }"
                        )

            if readOnly:
                self._blankMissingFields()
                # disabling the form disables every control in it, whatever enables them
                self._formWidget.setEnabled(False)
                return

            # First fit immediately, then repeat once Qt has resolved widget
            # geometry and the standalone launcher has applied any width.
            self._fitDialogToContents()
            QTimer.singleShot(0, self._fitDialogToContents)

        except Exception as error:
            pglMessages.warning(f"Error creating traitsDialog: {error}")
            raise



    # ================================================================
    def _blankMissingFields(self):
        """readOnly: blank the controls of fields the settings were saved without, while they hold their defaults (a value set since, e.g. from older fields, is shown)."""
        missing = pglSerialize.missingFields(self.settings)
        note = "Not saved with these settings (they were saved before this setting existed), so left blank."
        for traitName, entry in self.traitWidgets.get(("root",), {}).items():
            if traitName not in missing: continue
            try: isDefault = bool(getattr(self.settings, traitName) == self.settings.trait_defaults(traitName))
            except Exception: isDefault = True
            if not isDefault: continue
            widget = entry["widget"]
            # spin boxes and combo boxes are blanked as a whole, not through their own text fields
            owners = []
            for control in [widget] + widget.findChildren(QWidget):
                if any(owner.isAncestorOf(control) for owner in owners): continue
                if isinstance(control, QAbstractSpinBox):
                    control.setSpecialValueText(" ")
                    if isinstance(control, (QSpinBox, QDoubleSpinBox)): control.setValue(control.minimum())
                    owners.append(control)
                elif isinstance(control, QComboBox):
                    control.setCurrentIndex(-1)
                    if control.isEditable(): control.lineEdit().clear()
                    owners.append(control)
                elif isinstance(control, QLineEdit):
                    control.clear()
                    control.setPlaceholderText("")
                elif isinstance(control, QCheckBox):
                    # neither checked nor unchecked: an empty dashed box
                    control.setTristate(True)
                    control.setCheckState(Qt.PartiallyChecked)
                    control.setStyleSheet(control.styleSheet() + "QCheckBox::indicator:indeterminate { background-color: transparent; border: 1px dashed #8a8f98; }")
                control.setToolTip(f"{note}\n\n{control.toolTip()}" if control.toolTip() else note)
            if entry.get("label") is not None: entry["label"].setToolTip(f"{note}\n\n{entry['label'].toolTip()}" if entry["label"].toolTip() else note)

    #########################################
    # Public entry point
    #########################################
    def run(self):
        """
        Show the dialog modally. Returns the (copied) settings with any
        edits if the user hit OK, or None if they hit Cancel.
        """
        # make sure a QApplication exists
        app = QApplication.instance()
        ownApp = False
        if app is None:
            app = QApplication([])
            ownApp = True

        result = self.exec()

        if result == QDialog.Accepted:
            return self.settings
        return None

    #########################################
    # Small trait API for the settings object
    #########################################
    def enable(self, traitName, isEnabled=True, settingsKey=None):
        """Enable one control without disabling its grouped neighbors."""
        key = ("root",) if settingsKey is None else settingsKey
        entry = self.traitWidgets.get(key, {}).get(traitName)
        if entry is None: return
        entry["row"].setEnabled(bool(isEnabled))

    def visible(self, traitName, isVisible=True, settingsKey=None):
        """Show/hide one control, respecting compact shared rows."""
        key = ("root",) if settingsKey is None else settingsKey
        entry = self.traitWidgets.get(key, {}).get(traitName)
        if entry is None: return
        entry["layout"].setRowVisible(entry["widget"], bool(isVisible))
        if entry.get("sectionHeader") is not None: entry["layout"].setRowVisible(entry["sectionHeader"], bool(isVisible))

    def set(self, traitName, value, settingsKey=None):
        """Update a displayed control without committing another model edit."""
        key = ("root",) if settingsKey is None else settingsKey
        entry = self.traitWidgets.get(key, {}).get(traitName)
        if entry is None: return

        previousUpdating = self._updatingWidget
        self._updatingWidget = True
        try:
            entry["setter"](value)
        finally:
            self._updatingWidget = previousUpdating
            
    def _onPlotWindowClosed(self):
        """Reset plot controls when the separate window is closed."""

        self.plotCanvas.setVisible(False)
        self.plotButtonState = False
        self.settingsListPlotButtonState = False
        self.multiSelectPlotButtonState = False

        for state in self._selectedSettings.values():
            if "plotVisible" in state:
                state["plotVisible"] = False

        button = self._activePlotButton
        if button is not None:
            wasBlocked = button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(wasBlocked)

        self._activePlotButton = None

    # ================================================================
    def _closePlot(self):
        """Close the plot window as if its Display button were clicked again."""
        button = self._activePlotButton
        if button is not None and button.isCheckable() and button.isChecked(): button.setChecked(False)
        # plots without a checked button (or whose button did not close them) close the window directly
        if self.plotWindow.isVisible(): self.plotWindow.close()

    #########################################
    # UI construction
    #########################################
    def _buildUI(self):
        formWidget = QWidget()
        # drawn dark by the dialog's style (QWidget#traitForm), not by the system's appearance
        formWidget.setObjectName("traitForm")
        formWidget.setAttribute(Qt.WA_StyledBackground, True)
        self._formWidget = formWidget
        # groups (group metadata) and columns (dialogColumns): the rows go in blocks, each a form of its own (_startBlock),
        # set out in columns once built (_arrangeBlocks); otherwise one form, as always
        self._columns = max(1, int(getattr(self.settings, "dialogColumns", 1) or 1))
        self._blocks = []
        if self._columns > 1 or self._usesGroups(type(self.settings)):
            outer = QVBoxLayout(formWidget)
            outer.setContentsMargins(24, 16, 24, 16)
            outer.setSpacing(8)
            self._startBlock(None)
        else:
            self.formLayout = self._newFormLayout(formWidget)
            # give the form real breathing room
            self.formLayout.setContentsMargins(24, 16, 24, 16)

        for traitName, trait in self._getOrderedTraits().items():
            if traitName.startswith('_') and not trait.metadata.get("property", None) and trait.metadata.get("visible") is not True:
                continue
            self._addTraitWidget(traitName, trait)

        # Shared matplotlib figure, displayed in a separate window.
        self.plotWindow = _PlotWindow(self)
        self.figure = Figure(figsize=(10, 7), constrained_layout=True)
        self.plotAxis = self.figure.add_subplot(111)
        self.plotCanvas = _WindowFigureCanvas(self.figure, self.plotWindow)

        plotLayout = QVBoxLayout(self.plotWindow)
        plotLayout.setContentsMargins(0, 0, 0, 0)

        # buttons above the plot to switch what it shows, e.g. a calibration or its validations (see _setPlotViews)
        self.plotViewBar = QWidget()
        self.plotViewLayout = QHBoxLayout(self.plotViewBar)
        self.plotViewLayout.setContentsMargins(12, 8, 12, 4)
        self.plotViewButtons = QButtonGroup(self.plotViewBar)
        self.plotViewBar.setVisible(False)
        plotLayout.addWidget(self.plotViewBar)
        # the plot takes all the height the view and Close button bars do not need
        plotLayout.addWidget(self.plotCanvas, 1)

        # Close button below the plot: the same as clicking the plot's Display button again
        plotButtonBar = QWidget()
        plotButtonLayout = QHBoxLayout(plotButtonBar)
        plotButtonLayout.setContentsMargins(12, 4, 12, 8)
        plotButtonLayout.addStretch(1)
        plotCloseButton = QPushButton("Close")
        plotCloseButton.setAutoDefault(False)
        plotCloseButton.clicked.connect(self._closePlot)
        plotButtonLayout.addWidget(plotCloseButton)
        plotLayout.addWidget(plotButtonBar)

        self.plotCanvas.setVisible(False)
        self.finished.connect(lambda result: self._onPlotWindowClosed())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(formWidget)

        # Standard OK/Cancel buttons (right side), or just Close for settings with
        # dialogButtons = "close" (e.g. a launcher of action buttons, see _addActionButton)
        if getattr(self.settings, "dialogButtons", None) == "close":
            buttonBox = QDialogButtonBox(QDialogButtonBox.Close)
        else:
            buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            # okButtonLabel: what the OK button says (e.g. "Run")
            if getattr(self.settings, "okButtonLabel", None): buttonBox.button(QDialogButtonBox.Ok).setText(str(self.settings.okButtonLabel))
        buttonBox.accepted.connect(self._onOk)
        buttonBox.rejected.connect(self._onCancel)

        # Left-side custom actions: settings.buttons, a list of (label, callback name) or
        # (label, callback name, check name), or (label, callback name, check name, options: e.g. {"window": True}, below); None between entries starts a new group of
        # buttons, set off by a gap one button wide. A check is a method of the settings
        # returning whether the button is enabled, or (enabled, tooltip): it is run again
        # after every change in the dialog (_refreshCustomButtons), so e.g. a button for an
        # eye tracker's settings is gray until an eye tracker is chosen
        buttonGroups, buttonGaps = [QDialogButtonBox()], []
        for entry in getattr(self.settings, "buttons", []):
            if entry is None:
                if buttonGroups[-1].buttons(): buttonGroups.append(QDialogButtonBox())
                continue
            label, callbackName, checkName, options = (tuple(entry) + (None, None))[:4]
            button = QPushButton(label)
            if checkName: self._customButtonChecks.append({"button": button, "checkName": checkName})
            callback = getattr(self.settings, callbackName)
            # options {"window": True}: it runs in a window beside the dialog, as Verify does (_pglRunOutputDialog: what it prints shows
            # as it goes, and the dialog stays usable), with the text of options["notice"] (a method's name) in bold green while it
            # runs and options["resultLabels"] (ok, failed) when it ends; closing the window while it runs cancels it, giving the
            # button back at once (closeCancels)
            if (options or {}).get("window"):
                def runInWindow(checked=False, callback=callback, button=button, options=options, label=label):
                    try: notice = getattr(self.settings, options["notice"])() if options.get("notice") else None
                    except Exception: notice = None
                    button.setEnabled(False)
                    window = _pglRunOutputDialog(self, label, lambda ask: callback(), notice=notice, resultLabels=tuple(options.get("resultLabels") or ("Done", "Did not succeed")),
                                                 onFinished=lambda ok, button=button: button.setEnabled(True), closeCancels=True)
                    window.show()
                button.clicked.connect(runInWindow)
                buttonGroups[-1].addButton(button, QDialogButtonBox.ActionRole)
                continue
            def makeWrappedCallback(callback):
                def wrapped():
                    # a callback returns True when it changed the settings (e.g. reloaded their
                    # displays after editing them): show the current values again
                    if callback() is True: self._reshowSelections()
                    # raise the gui back up after we have run the callback
                    QTimer.singleShot(750, self.raiseAndActivate)
                return wrapped

            button.clicked.connect(makeWrappedCallback(callback))
            buttonGroups[-1].addButton(button, QDialogButtonBox.ActionRole)
        if len(buttonGroups) > 1 and not buttonGroups[-1].buttons(): buttonGroups.pop()
        if len(buttonGroups) == 1:
            customButtonBox = buttonGroups[0]
        else:
            customButtonBox = QWidget()
            groupsLayout = QHBoxLayout(customButtonBox)
            groupsLayout.setContentsMargins(0, 0, 0, 0)
            groupsLayout.setSpacing(0)
            for number, group in enumerate(buttonGroups):
                # a gap one button wide (the widest of the group before it) between groups: sized once the buttons have the dialog's style (below)
                if number:
                    gap = QSpacerItem(0, 0, QSizePolicy.Fixed, QSizePolicy.Minimum)
                    groupsLayout.addSpacerItem(gap)
                    buttonGaps.append((gap, buttonGroups[number - 1].buttons(), groupsLayout))
                groupsLayout.addWidget(group)
        # buttonsSpread (a settings class attribute): the custom buttons spread out evenly, the first at the left, each followed by the
        # same stretch, so e.g. a second one sits midway between the first and Cancel
        spread = bool(getattr(self.settings, "buttonsSpread", False))
        if spread:
            customButtonBox = QWidget()
            spreadLayout = QHBoxLayout(customButtonBox)
            spreadLayout.setContentsMargins(0, 0, 0, 0)
            for group in buttonGroups:
                for button in group.buttons():
                    spreadLayout.addWidget(button)
                    spreadLayout.addStretch(1)
            buttonGaps = []
        self._refreshCustomButtons()
            
        mainLayout = QVBoxLayout(self)
        mainLayout.setContentsMargins(0, 0, 0, 0)
        mainLayout.setSpacing(0)
        if self.readOnly:
            # for viewing in another window, which scrolls it: no scroll area, buttons, or window placement
            scroll.takeWidget()
            mainLayout.addWidget(formWidget)
            return
        mainLayout.addWidget(scroll)

        buttonBar = QWidget()
        buttonBar.setObjectName("buttonBar")

        bl = QHBoxLayout(buttonBar)
        bl.setContentsMargins(24, 8, 24, 8)

        # Left side (spread out up to OK/Cancel, with buttonsSpread)
        bl.addWidget(customButtonBox, 1 if spread else 0)

        # Push OK/Cancel to the right
        if not spread: bl.addStretch(1)

        # Right side
        bl.addWidget(buttonBox)

        mainLayout.addWidget(buttonBar)

        # the gaps between groups of custom buttons, one button wide now that the buttons have the dialog's style
        for gap, buttons, groupsLayout in buttonGaps:
            for button in buttons: button.ensurePolished()
            gap.changeSize(max(button.sizeHint().width() for button in buttons), 0, QSizePolicy.Fixed, QSizePolicy.Minimum)
            groupsLayout.invalidate()

        # Set overall dimensions
        self.setMinimumWidth(560)
        maxDialogHeight = 900

        # Height needed for the form contents
        formHeight = formWidget.sizeHint().height()

        # Add the button bar and layout margins
        buttonHeight = buttonBar.sizeHint().height()
        extra = mainLayout.contentsMargins().top() + mainLayout.contentsMargins().bottom()

        desiredHeight = formHeight + buttonHeight + extra

        self.resize(720, min(desiredHeight, maxDialogHeight))
        
        # in front of other windows, and staying in front of every program's unless the settings say not to (dialogStaysOnTop False,
        # e.g. the action runners': brought in front once, so other windows can come in front of it and of the logs it opens)
        staysOnTop = getattr(type(self.settings), "dialogStaysOnTop", True)
        if staysOnTop: self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.show()
        if not staysOnTop: pglDialogs._bringToFront(self)

        # Position half a dialog-width to the right of its normal centered position.
        screenRect = self.screen().availableGeometry()
        dialogRect = self.frameGeometry()

        #x = screenRect.left() + screenRect.width() // 2
        x = screenRect.left() + (screenRect.width() - dialogRect.width()) // 2
        y = screenRect.top() + (screenRect.height() - dialogRect.height()) // 2

        # Keep the dialog within the available screen area.
        x = max(screenRect.left(), min(x, screenRect.right() - dialogRect.width() + 1))
        y = max(screenRect.top(), min(y, screenRect.bottom() - dialogRect.height() + 1))

        self.move(x, y)        
    def _getOrderedTraits(self, obj=None):
        """Return traits in class definition order (like getOrderedTraits)."""
        if obj is None:
            obj = self.settings
        # settings order their own traits (pglTraitSettings._getOrderedTraits, with its firstTraits)
        if callable(getattr(obj, "_getOrderedTraits", None)): return obj._getOrderedTraits()
        from collections import OrderedDict
        ordered = OrderedDict()
        # walk the MRO so subclass traits keep their definition order
        for cls in reversed(type(obj).__mro__):
            for name, o in cls.__dict__.items():
                if isinstance(o, TraitType):
                    ordered[name] = o
        return ordered

    def _helpText(self, traitName, trait):
        return getattr(trait, 'help', "") or ""

    def _hasFieldControls(self, settingsObject=None):
        """Whether the settings shown (settingsObject, default the dialog's) have a control in the field column (beside its label): a visible
        trait that is not an action button or full width. Action buttons match those controls' width when there are some (_addActionButton)."""
        owner = self.settings if settingsObject is None else settingsObject
        if isinstance(owner, _RetargetableProxy): owner = object.__getattribute__(owner, "_target")
        if not hasattr(self, "_fieldControlsCache"): self._fieldControlsCache = {}
        cache = self._fieldControlsCache
        if id(owner) not in cache:
            try: traits = self._getOrderedTraits(owner)
            except Exception: traits = {}
            cache[id(owner)] = any(trait.metadata.get("visible", True) and not trait.metadata.get("isButton", False) and not trait.metadata.get("fullWidth", False)
                                   for trait in traits.values())
        return cache[id(owner)]

    #########################################
    # Widget factory per trait type
    #########################################
    def _addTraitWidget(self, traitName, trait, settingsObject=None, layout=None, settingsKey=None):

        # settingsObject is the object that owns this trait.
        # Defaults to the root dialog settings object.
        if settingsObject is None:
            settingsObject = self.settings
        helpText = self._helpText(traitName, trait)

        # Read the backing property when metadata specifies one.
        readName = trait.metadata.get("property", traitName)
        current = getattr(settingsObject, readName)
        dependentRows = ()

        # Explicit ordered choices take precedence over ordinary editors.
        if "stepValues" in trait.metadata:
            self._addStepValues(
                traitName, trait, current, helpText,
                settingsObject, layout, settingsKey,
            )

        # a full width action button (isButton=True)
        elif trait.metadata.get("isButton", False):
            self._addActionButton(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # a tuple
        elif isinstance(trait, Tuple):
            self._addTuple(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # a multi-select list (checkbox rows)
        elif isinstance(trait, List) and "settingsListKey" in trait.metadata and trait.metadata.get("multiSelect", False):
            if not current:
                # if empty list just move on
                return
            else:
                if trait.metadata.get("style") == "dropdown":
                    self._addMultiSelectDropdown(
                        traitName, trait, current, helpText,
                        settingsObject, layout, settingsKey,
                    )
                else:
                    self._addMultiSelectList(
                        traitName, trait, current, helpText,
                        settingsObject, layout, settingsKey,
                    )

        # a settings list
        elif isinstance(trait, List) and "settingsListKey" in trait.metadata:
            if not current:
                # if empty list just move on
                return
            else:
                dependentRows = self._addSettingsList(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # Float with finite min and max -> slider + spinbox.
        # Check both bounds for None before calling math.isfinite().
        elif (
            isinstance(trait, Float)
            and trait.min is not None
            and trait.max is not None
            and math.isfinite(trait.min)
            and math.isfinite(trait.max)
        ):
            self._addFloatRange(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # Float (min only or unbounded)
        elif isinstance(trait, Float):
            self._addFloat(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # Int
        elif isinstance(trait, Int):
            self._addInt(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # Bool
        elif isinstance(trait, Bool):
            self._addBool(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # RGB list
        elif isinstance(trait, List) and trait.metadata.get("isRGB", False):
            self._addRGB(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # a color as "#rrggbb" text: a swatch to click for a color picker (isColor)
        elif isinstance(trait, Unicode) and trait.metadata.get("isColor", False):
            self._addColor(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # a read-only status box filled by a check run in a background thread (statusFunction)
        elif isinstance(trait, Unicode) and trait.metadata.get("statusFunction"):
            self._addStatusBox(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # a command line that follows the options, or is edited freely (commandFunction)
        elif isinstance(trait, Unicode) and trait.metadata.get("commandFunction"):
            self._addCommandLine(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # text chosen from a dropdown of a method's choices (choicesFunction), e.g. settings profile names
        elif isinstance(trait, Unicode) and trait.metadata.get("choicesFunction"):
            self._addTextChoices(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # Unicode with button, including path fields with an action
        elif isinstance(trait, Unicode) and trait.metadata.get("hasSetButton", False):
            self._addTextWithSetButton(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # text typed in a box several lines tall (lines=N), e.g. notes
        elif isinstance(trait, Unicode) and trait.metadata.get("lines"):
            self._addTextBox(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # Unicode / Path
        elif isinstance(trait, Unicode):
            self._addText(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # Dimensions on one line (dimensions=["width", "height"]), linked to keep their proportions
        elif isinstance(trait, List) and trait.metadata.get("dimensions"):
            self._addDimensions(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # List of numbers typed as text (textList=True), e.g. scan indices "4, 5, 6"
        elif isinstance(trait, List) and trait.metadata.get("textList", False):
            self._addTextList(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # List with a plot button
        elif isinstance(trait, List) and trait.metadata.get("hasPlotButton", False):
            self._addListWithPlotButton(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # List -> dropdown
        elif isinstance(trait, List):
            self._addList(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # Enum
        elif isinstance(trait, Enum):
            self._addEnum(traitName, trait, current, helpText, settingsObject, layout, settingsKey)

        # the settings object each control edits, so a change an edit makes to its other traits is shown too (_commit)
        registered = self.traitWidgets.get(settingsKey if settingsKey is not None else ("root",), {}).get(traitName)
        if registered is not None: registered.setdefault("owner", settingsObject)

        # Register optional Boolean dependencies after the widget exists.
        if trait.metadata.get("contingentOn"):
            key = settingsKey if settingsKey is not None else ("root",)
            entry = self.traitWidgets.get(key, {}).get(traitName)

            # Some composite controls register their outer row at root.
            if entry is None:
                entry = self.traitWidgets.get(("root",), {}).get(traitName)

            if entry is not None:
                self._contingentFields.append({
                    "owner": settingsObject,
                    "traitName": traitName,
                    "widget": entry["row"],
                    "entry": entry,
                    "dependentRows": dependentRows,
                })
                self._refreshContingencies()
                
    
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Add step values -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addStepValues(self, traitName, trait, current, helpText,
                       settingsObject, layout=None, settingsKey=None):
        """
        Add an ordered, discrete selector for Int, Float, or Unicode.

        Metadata:
            stepValues: nonempty list/tuple of distinct values.

        -/+ move one position without wrapping.
        --/++ select the first/last position.
        Ordering comes from metadata, not numeric or alphabetical sorting.

        An existing value outside stepValues is displayed without changing
        the model. From that state, + selects first and - selects last.
        Endpoint buttons always select their corresponding endpoints.

        Metadata restricts GUI choices, not programmatic trait assignments.
        Ordinary trait/property validation still runs through _commit().
        """
        if not isinstance(trait, (Int, Float, Unicode)):
            raise TypeError(
                f"{traitName}: stepValues currently supports Int, Float, "
                "and Unicode traits."
            )

        rawValues = trait.metadata["stepValues"]
        if not isinstance(rawValues, (list, tuple)) or not rawValues:
            raise ValueError(
                f"{traitName}: stepValues must be a nonempty list or tuple."
            )

        values = []

        for value in rawValues:
            # Reject accidental booleans and lossy integer conversions.
            if isinstance(trait, Int):
                if type(value) is not int:
                    raise TypeError(
                        f"{traitName}: Int stepValues must contain Python ints."
                    )

            elif isinstance(trait, Float):
                if type(value) not in (int, float):
                    raise TypeError(
                        f"{traitName}: Float stepValues must contain numbers."
                    )
                try:
                    value = float(value)
                except (OverflowError, ValueError) as error:
                    raise ValueError(
                        f"{traitName}: stepValues contains an invalid float."
                    ) from error
                if not math.isfinite(value):
                    raise ValueError(
                        f"{traitName}: Float stepValues must be finite."
                    )

            else:
                if not isinstance(value, str):
                    raise TypeError(
                        f"{traitName}: Unicode stepValues must contain strings."
                    )

            # Check declared numeric bounds without assigning to the owner.
            # Custom validators and property setters run only on user edits.
            if isinstance(trait, (Int, Float)):
                minimum = getattr(trait, "min", None)
                maximum = getattr(trait, "max", None)
                if minimum is not None and value < minimum:
                    raise ValueError(
                        f"{traitName}: step value {value!r} is below min."
                    )
                if maximum is not None and value > maximum:
                    raise ValueError(
                        f"{traitName}: step value {value!r} is above max."
                    )

            if value in values:
                raise ValueError(
                    f"{traitName}: stepValues contains duplicate value {value!r}."
                )
            values.append(value)

        # Keep a private, stable sequence; never reorder trait metadata.
        values = tuple(values)
        readName = trait.metadata.get("property", traitName)

        row = QWidget()
        row.setToolTip(helpText)

        rowLayout = QHBoxLayout(row)
        rowLayout.setContentsMargins(0, 0, 0, 0)
        rowLayout.setSpacing(6)

        edit = QLineEdit()
        edit.setObjectName("stepValueDisplay")
        edit.setReadOnly(True)
        edit.setAlignment(Qt.AlignCenter)

        buttons = {}
        buttonDefinitions = (
            ("first", "--", "First value"),
            ("previous", "-", "Previous value"),
            ("next", "+", "Next value"),
            ("last", "++", "Last value"),
        )

        for action, label, tooltip in buttonDefinitions:
            button = QPushButton(label)
            button.setObjectName(f"stepValues{action.capitalize()}")
            button.setToolTip(tooltip)
            button.setAutoDefault(False)
            button.setDefault(False)

            # Override the dialog's ordinary 84px button minimum.
            button.setStyleSheet(
                "QPushButton { min-width: 28px; max-width: 28px; "
                "padding: 2px 4px; }"
            )
            button.setFixedWidth(40)

            if action in ("previous", "next"):
                button.setAutoRepeat(True)
                button.setAutoRepeatDelay(300)
                button.setAutoRepeatInterval(100)

            buttons[action] = button

        rowLayout.addWidget(buttons["first"])
        rowLayout.addWidget(buttons["previous"])
        rowLayout.addWidget(edit, 1)
        rowLayout.addWidget(buttons["next"])
        rowLayout.addWidget(buttons["last"])

        def valueIndex(value):
            try:
                return values.index(value)
            except ValueError:
                return -1

        def setter(value):
            """Refresh without committing, including during proxy retargeting."""
            index = valueIndex(value)
            wasBlocked = edit.blockSignals(True)
            try:
                edit.setText(str(value))
            finally:
                edit.blockSignals(wasBlocked)

            tooltip = helpText
            if index < 0:
                note = (
                    "Current value is not in stepValues. "
                    "+ selects the first value; - selects the last value."
                )
                tooltip = f"{helpText}\n\n{note}" if helpText else note
            edit.setToolTip(tooltip)

            # Child states remain independent of the row's enabled state,
            # so enable()/contingentOn still apply to the whole control.
            buttons["first"].setEnabled(index != 0)
            buttons["previous"].setEnabled(index != 0)
            buttons["next"].setEnabled(index != len(values) - 1)
            buttons["last"].setEnabled(index != len(values) - 1)

        def onAction(action, checked=False):
            if self._updatingWidget: return

            # Resolve the current model through the proxy at click time.
            # Do not capture the original profile or rely on stale text.
            actual = getattr(settingsObject, readName)
            index = valueIndex(actual)

            if action == "first":
                targetIndex = 0
            elif action == "last":
                targetIndex = len(values) - 1
            elif action == "previous":
                targetIndex = len(values) - 1 if index < 0 else max(0, index - 1)
            else:
                targetIndex = 0 if index < 0 else min(len(values) - 1, index + 1)

            try:
                if index != targetIndex:
                    self._commit(settingsObject, traitName, values[targetIndex])
            finally:
                # _commit() catches rejected assignments. Read back the model
                # so rejection or validator normalization cannot leave a
                # misleading value displayed.
                setter(getattr(settingsObject, readName))

        for action, button in buttons.items():
            button.clicked.connect(partial(onAction, action))

        setter(current)
        self._register(
            traitName, trait, row, setter, layout, settingsKey,
        )
        
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Multi-select list -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addMultiSelectList(self, traitName, trait, current, helpText,
                             settingsObject, layout=None, settingsKey=None):
        # get metadata settings
        keyTraitName = trait.metadata["settingsListKey"]
        hideKey = trait.metadata.get("hideKey", False)
        hideAll = trait.metadata.get("hideAll", False)
        maxRowsVisible = trait.metadata.get("maxRowsVisible", 5)
        plotButtonFunction = trait.metadata.get("buttonFunction", None)
        hasPlotButton = trait.metadata.get("hasPlotButton", None)

        if layout is None:
            layout = self.formLayout

        objectName = settingsObject.__class__.__name__ if not isinstance(settingsObject, _RetargetableProxy) else settingsObject.getClassName()
        settingsKey = (objectName, traitName)
        self.traitWidgets.setdefault(settingsKey, {})

        state = {"list": current, "focused": current[0], "key": settingsKey, "rows": {}, "plotVisible": False}
        self._selectedSettings[settingsKey] = state

        # Build the detail rows for whichever object currently has focus
        #--------------------
        def buildRows():
            for name, childTrait in self._getOrderedTraits(current[0]).items():
                if name.startswith("_") and not childTrait.metadata.get("property", None) and childTrait.metadata.get("visible") is not True:
                    continue
                if hideKey and name == keyTraitName:
                    continue
                if hideAll:
                    continue
                self._addTraitWidget(name, childTrait, proxy, layout, settingsKey)
                childNames.append(name)
                childTraits[name] = childTrait
        # Update the detail widgets from one object
        #------------------------------
        def updateFields(obj):
            self._updatingWidget = True
            try:
                for name in childNames:
                    # read what the underlying property is (usually the trait, but
                    # could be a property for lazy-loading)
                    childTrait = childTraits.get(name)
                    readName = name
                    if childTrait is not None: 
                        readName = childTrait.metadata.get("property", name)
                    value = getattr(obj, readName)
                    entry = self.traitWidgets[state["key"]].get(name)

                    if entry is not None and "setter" in entry:
                        entry["setter"](value)

                    if entry is not None:
                        visible = obj.trait_metadata(name, "visible", True)
                        entry["layout"].setRowVisible(entry["widget"], bool(visible))

                    nestedKey = (builtClassName, name)
                    nested = self._selectedSettings.get(nestedKey)
                    if nested is not None:
                        nested["retargetList"](value)
                        visible = obj.trait_metadata(name, "visible", True)
                        nested["setVisible"](bool(visible))
            except Exception as e:
                print(f"Error updating fields for {obj}: {e}")
                
            finally:
                self._updatingWidget = False

                # Proxies now point at the newly displayed settings objects.
                self._refreshContingencies()

        # Give a row the highlighted / non-highlighted look
        #------------------------------
        def styleRow(row, focused):
            row.setProperty("focused", focused)
            row.style().unpolish(row)
            row.style().polish(row)
            row.update()

        def updatePlot():
            obj = state["focused"]

            try:
                buttonFunction = getattr(obj, plotButtonFunction, None) if plotButtonFunction else None
                if not callable(buttonFunction):
                    pglMessages.warning(f"{obj.name} does not have function: {plotButtonFunction}")
                    state["plotVisible"] = False
                    self.plotCanvas.setVisible(False)
                    return

                self.figure.clear()
                self._setPlotViews()
                buttonFunction(self.figure)
                self.plotCanvas.setVisible(True)
                self.plotCanvas.draw_idle()
                state["plotVisible"] = True

            except Exception as e:
                state["plotVisible"] = False
                self.plotCanvas.setVisible(False)
                pglMessages.warning(f"Error calling plotButton function {plotButtonFunction}: {e}")
        
        # Set which object's details are shown below the scroll area
        #------------------------------
        def setFocus(obj):
            prev = state["focused"]
            prevEntry = state["rows"].get(id(prev))
            if prevEntry is not None:
                styleRow(prevEntry["row"], False)

            state["focused"] = obj
            entry = state["rows"].get(id(obj))
            if entry is not None:
                styleRow(entry["row"], True)

            proxy.retarget(obj)
            updateFields(obj)

            if hasPlotButton and state["plotVisible"] and hasattr(self, "plotCanvas"):
                updatePlot()
                
        # Keep a checkbox synced if isSelected changes from elsewhere
        # (e.g. select all / select none, or programmatic changes)
        #------------------------------
        def makeSelectedObserver(obj, checkbox):
            def onSelectedChanged(change):
                if self._updatingWidget:
                    return
                checkbox.blockSignals(True)
                checkbox.setChecked(change["new"])
                checkbox.blockSignals(False)
            return onSelectedChanged

        # Build one row widget for an object
        #------------------------------
        def buildRow(obj):
            row = _ClickableRow()
            row.setObjectName("multiSelectRow")
            row.setProperty("focused", False)

            h = QHBoxLayout(row)
            h.setContentsMargins(6, 4, 6, 4)

            label = QLabel(str(getattr(obj, keyTraitName)))
            #label.setObjectName("rowInternalLabel")
            label.setAttribute(Qt.WA_TransparentForMouseEvents)
            h.addWidget(label, 1)

            checkbox = QCheckBox()
            checkbox.setChecked(bool(getattr(obj, "isSelected", False)))
            h.addWidget(checkbox)

            def onCheckboxToggled(checked, obj=obj):
                self._updatingWidget = True
                try:
                    obj.isSelected = checked
                finally:
                    self._updatingWidget = False
            checkbox.toggled.connect(onCheckboxToggled)

            observer = makeSelectedObserver(obj, checkbox)
            obj.observe(observer, names="isSelected")

            row.clicked.connect(lambda obj=obj: setFocus(obj))

            state["rows"][id(obj)] = {"row": row, "checkbox": checkbox,
                                       "label": label, "observer": observer,
                                       "object": obj}
            return row

        # (Re)build the full stack of rows for the given list
        #------------------------------
        def rebuildRows(objList):
            for key, entry in list(state["rows"].items()):
                entry["object"].unobserve(entry["observer"], names="isSelected")
                entry["row"].setParent(None)
                entry["row"].deleteLater()
            state["rows"] = {}

            for obj in objList:
                addRowToLayout(buildRow(obj))
            applyScrollHeight()
        # Retarget this multi-select list to another backing list
        # (used when nested inside a settings list that changes)
        #----------------------------
        def retargetList(newList):
            state["list"] = newList
            rebuildRows(newList)
            setFocus(newList[0])

        # Show/hide everything, respecting nested visibility too
        #------------------------------
        def setVisible(visible):
            self._rowLayout(container, layout).setRowVisible(container, visible)

            obj = state["focused"]
            for name in childNames:
                childEntry = self.traitWidgets[settingsKey].get(name)
                if childEntry is not None:
                    ownVisible = obj.trait_metadata(name, "visible", True)
                    childEntry["layout"].setRowVisible(childEntry["widget"], visible and bool(ownVisible))

                nestedKey = (builtClassName, name)
                nested = self._selectedSettings.get(nestedKey)
                if nested is not None:
                    nested["setVisible"](visible)

        state["setVisible"] = setVisible
        state["retargetList"] = retargetList

        # --- build the widget tree ---
        container = QWidget()
        containerLayout = QVBoxLayout(container)
        containerLayout.setContentsMargins(10, 10, 10, 10)

        buttonRow = QWidget()
        buttonLayout = QHBoxLayout(buttonRow)
        buttonLayout.setContentsMargins(0, 0, 0, 0)


        def onSelectAll():
            # Match exact names using the list's display-key trait.
            ignoreNames = trait.metadata.get("selectAllIgnoreNames", [])
            if not isinstance(ignoreNames, (list, tuple)) or not all(isinstance(name, str) for name in ignoreNames):
                raise ValueError(f"{traitName}: selectAllIgnoreNames must be a list or tuple of strings.")
            ignoreNames = set(ignoreNames)

            # Use the current list after retargeting and clear ignored selections.
            for obj in state["list"]:
                obj.isSelected = str(getattr(obj, keyTraitName)) not in ignoreNames        
        selectAllButton = QPushButton("select all")
        selectAllButton.clicked.connect(onSelectAll)

        selectNoneButton = QPushButton("select none")
        def onSelectNone():
            for obj in state["list"]:
                obj.isSelected = False
        selectNoneButton.clicked.connect(onSelectNone)
        
        if hasPlotButton:
            plotButton = QPushButton(trait.metadata.get("buttonLabel", "display"))

            def onPlotButton():
                if state["plotVisible"]:
                    state["plotVisible"] = False
                    self.plotCanvas.setVisible(False)
                else:
                    updatePlot()

            buttonLayout.addWidget(plotButton)
            plotButton.clicked.connect(onPlotButton)

        buttonLayout.addWidget(selectNoneButton)
        buttonLayout.addWidget(selectAllButton)
        containerLayout.addWidget(buttonRow)

        scrollArea = QScrollArea()
        scrollArea.setObjectName("multiSelect")
        scrollArea.setWidgetResizable(True)

        rowsContainer = QWidget()
        rowsLayout = QVBoxLayout(rowsContainer)
        rowsLayout.setContentsMargins(0, 0, 0, 0)
        rowsLayout.setSpacing(2)
        rowsLayout.addStretch()  # keep rows packed at top as list grows/shrinks

        def addRowToLayout(row):
            rowsLayout.insertWidget(rowsLayout.count() - 1, row)

        # Size the scroll area to show ~maxRowsVisible rows, measured
        # from an actual built row rather than a guessed constant
        #------------------------------
        def applyScrollHeight():
            if not state["rows"]:
                return

            sampleRow = next(iter(state["rows"].values()))["row"]

            rowHeight = sampleRow.sizeHint().height()
            spacing = rowsLayout.spacing()

            margins = rowsLayout.contentsMargins()
            marginHeight = margins.top() + margins.bottom()

            total = (
                maxRowsVisible * rowHeight
                + (maxRowsVisible - 1) * spacing
                + marginHeight
            )

            scrollArea.setFixedHeight(total + 8)

        scrollArea.setWidget(rowsContainer)
        containerLayout.addWidget(scrollArea)

        self._register(traitName, trait, container, lambda v: None, layout)

        # _register() assumes single-row widgets (combo boxes, spin boxes) and
        # pins vertical size policy to Fixed with a 30px minimum. This container
        # is a multi-row scroll area + button row, so give it room to size to
        # its real content instead of being squeezed to the registration-time
        # sizeHint (which was computed before any rows existed).
        container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        container.setMinimumHeight(0)

        # set what the detail widgets are updating
        proxy = _RetargetableProxy(current[0])
        childNames = []
        childTraits = {}
        builtClassName = current[0].__class__.__name__

        if not childNames:
            buildRows()

        for obj in current:
            addRowToLayout(buildRow(obj))
        applyScrollHeight()

        setFocus(current[0])

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Setting list -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addSettingsList(self, traitName, trait, current, helpText,
                        settingsObject, layout=None, settingsKey=None):
        # get metadata settings
        keyTraitName = trait.metadata["settingsListKey"]
        hideKey = trait.metadata.get("hideKey", False)
        hideAll = trait.metadata.get("hideAll", False)
        highlightSelector = trait.metadata.get("highlightSelector", True)
        buttons = trait.metadata.get("buttons", False)
        setDefault = trait.metadata.get("setDefault", False)
        hasPlotButton = trait.metadata.get("hasPlotButton", False)
        plotButtonFunction = trait.metadata.get("buttonFunction", None)
        self.settingsListPlotButtonState = False 

        # Build widgets once
        #--------------------
        def buildRows():
            for name, childTrait in self._getOrderedTraits(current[0]).items():
                if name.startswith("_") and not childTrait.metadata.get("property", None) and childTrait.metadata.get("visible") is not True:
                    continue

                if hideKey and name == keyTraitName:
                    continue
                
                if hideAll:
                    continue

                self._addTraitWidget(name, childTrait, proxy, layout, settingsKey)
                childNames.append(name)
                childTraits[name]=childTrait

        # Commit current selection
        # this function will reorder the list so that the selection is at top
        #--------------------------
        def commitSelection(updateCombo=True):
            lst = state["list"]
            obj = state["object"]

            if len(lst) <= 1:
                return

            # make a sort key which sorts by numbers if they are in the name
            def naturalSortKey(s):
                return [int(chunk) if chunk.isdigit() else chunk.lower()
                for chunk in re.split(r'(\d+)', s)]

            # sort the remaining values
            remaining = [x for x in lst if x is not obj]
            remaining.sort(
                key=lambda x: naturalSortKey(str(getattr(x, keyTraitName)))
            )

            # make list with selected item at top with 
            # the remaining items alphabetically sorted afterwards
            lst[:] = [obj] + remaining

            # update selector order in combo
            if updateCombo:
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(
                    [str(getattr(x, keyTraitName)) for x in lst]
                )
                combo.setCurrentIndex(0)
                combo.blockSignals(False)
            
        # Retarget this settings list to another backing list
        # used for recursive calls such that if we change a setting list
        # and there is a subfield that is also a settings list,
        # that settings list will get retargeted to the appropriate
        # new settings from the parent settings list
        #----------------------------
        def retargetList(newList):

            # Save current selection before leaving
            commitSelection()
            state["list"] = newList
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(
                [str(getattr(x, keyTraitName)) for x in newList]
            )
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
            state["object"] = newList[0]
            proxy.retarget(state["object"])
            updateFields(state["object"])

        # Update widgets from one object
        #------------------------------
        def updateFields(obj):
            self._updatingWidget = True

            try:
                for name in childNames:
                    # read what the underlying property is (usually the trait, but
                    # could be a property for lazy-loading)
                    childTrait = childTraits.get(name)
                    readName = name
                    if childTrait is not None:
                        readName = childTrait.metadata.get("property", name)
                    value = getattr(obj, readName)
                    entry = self.traitWidgets[state["key"]].get(name)

                    # ordinary widget
                    if entry is not None and "setter" in entry:
                        entry["setter"](value)

                    # dynamic visibility based on obj's trait metadata
                    if entry is not None:
                        visible = obj.trait_metadata(name, "visible", True)
                        entry["layout"].setRowVisible(entry["widget"], bool(visible))
                    
                    # nested settings list
                    nestedKey = (builtClassName,name)
                    nested = self._selectedSettings.get(nestedKey)

                    if nested is not None:
                        nested["retargetList"](value)
                        visible = obj.trait_metadata(name, "visible", True)
                        nested["setVisible"](bool(visible))
            except Exception as e:
                print(f"Error updating fields for {obj}: {e}")

            finally:
                self._updatingWidget = False

                # Proxies now point at the newly displayed settings objects.
                self._refreshContingencies()

        # set visible turns on off the settings list and all its children and buttons
        #------------------------------
        def setVisible(visible):
            # hide/show the combo row itself
            self._rowLayout(combo, layout).setRowVisible(combo, visible)

            # hide/show the button row
            if buttons:
                newButton.setVisible(visible)
                copyButton.setVisible(visible)
                deleteButton.setVisible(visible)

            # hide/show all currently-built child rows, respecting their own metadata too
            obj = state["object"]
            for name in childNames:
                childEntry = self.traitWidgets[settingsKey].get(name)
                if childEntry is not None:
                    ownVisible = obj.trait_metadata(name, "visible", True)
                    childEntry["layout"].setRowVisible(childEntry["widget"], visible and bool(ownVisible))

                # recurse into any further-nested settings lists
                nestedKey = (builtClassName, name)
                nested = self._selectedSettings.get(nestedKey)
                if nested is not None:
                    nested["setVisible"](visible)

        # User changed combo selection
        #------------------------------
        def showSelection(index):

            # height of the form before, to refit the dialog if the new selection shows different rows
            heightBefore = self._formWidget.layout().totalSizeHint().height()

            # first commit selection order
            state["object"] = state["list"][index]
            commitSelection()
            obj = state["list"][0]
            state["object"] = obj

            # retarget and update all the fields
            proxy.retarget(obj)
            updateFields(obj)

            # refit the dialog height when the visible rows changed (e.g. the windowed display
            # shows window position and size, other displays show their display modes)
            self._formWidget.layout().invalidate()
            if self._formWidget.layout().totalSizeHint().height() != heightBefore: QTimer.singleShot(0, self._fitDialogToContents)
            # refresh plot if it's currently shown 
            if hasPlotButton and self.settingsListPlotButtonState:
                try:
                    buttonFunction = getattr(obj, plotButtonFunction, None)
                    if buttonFunction is not None:
                        self.figure.clear()
                        self._setPlotViews()
                        buttonFunction(self.figure)
                        self.plotCanvas.draw()
                except Exception as e:
                    pglMessages.warning(f"Error refreshing plot: {e}")
            #elif hasattr(self, "plotCanvas"):
            #    self.plotCanvas.setVisible(False)
            #    self.plotCanvas.draw()
                
            if setDefault:                
                # update the default checkbox state
                check.blockSignals(True)
                check.setChecked(obj.isDefault)
                check.blockSignals(False)
                     
        # Updates the selection combo when the keyTrait changes
        #------------------------------
        def keyChanged(change):
            if self._updatingWidget:
                return

            combo.setItemText(
                state["list"].index(change["owner"]),
                str(change["new"])
            )
        if layout is None:
            layout = self.formLayout

        # keep the state, with a key which is used by updateFields to
        # find settings list object which need to be recursed on
        # key is the class name and the traitname. Note that
        # we use _RetargetableProxy helper class because recursed
        # settings list will need to have what they are updating retargeted
        # if there is a parent change.
        objectName = settingsObject.__class__.__name__ if not isinstance(settingsObject, _RetargetableProxy) else settingsObject.getClassName()
        settingsKey = (objectName, traitName)
        self.traitWidgets.setdefault(settingsKey, {})
        state = {"list": current, "object": current[0], "key":settingsKey}
        self._selectedSettings[settingsKey] = state

        state["setVisible"] = setVisible

        # make sure the order of the list is selected on top
        # and the rest alphabetical
        commitSelection(updateCombo=False)
        
        # make the combo box which selects the list
        combo = CenteredComboBox()
        if highlightSelector: combo.setObjectName("settingsSelector")
        combo.addItems([str(getattr(x, keyTraitName)) for x in current])

         # add plot button
        if hasPlotButton:
            plotButton = QPushButton(trait.metadata.get("buttonLabel", "display"))

            def onPlotButton():
                try:
                    # act on the currently-selected object
                    obj = state["object"]
                    buttonFunction = getattr(obj, plotButtonFunction, None)
                    if buttonFunction is None:
                        print(f"{obj} does not have function: {plotButtonFunction}")
                        return
                    if not self.settingsListPlotButtonState:
                        self.plotCanvas.setVisible(True)
                        self.figure.clear()
                        self._setPlotViews()
                        buttonFunction(self.figure)
                        self.plotCanvas.draw()
                        self.settingsListPlotButtonState = True
                    else:
                        self.figure.clear()
                        self.plotCanvas.setVisible(False)
                        self.plotCanvas.draw()
                        self.settingsListPlotButtonState = False
                except Exception as e:
                    pglMessages.warning(f"Error calling plotButton function {plotButtonFunction}: {e}")

            plotButton.clicked.connect(onPlotButton)
            # combo + plot button in one row
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(combo, 1)
            h.addWidget(plotButton)
            self._register(traitName, trait, row, lambda v: None, layout)

        # add defaults checkbox if requested
        elif setDefault:
            # add a checkbox for setting defaults
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(combo, 1)
            
            label = QLabel("default:")
            label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            label.setObjectName("rowInternalLabel")
            h.addWidget(label)
            
            check = QCheckBox()
            check.setChecked(True) # fix, temp
            h.addWidget(check)

            def onSelectDefault(checked):
                check.blockSignals(True)
                if checked:
                    # set the current object as the default
                    for obj in current:
                        if obj is state["object"]:
                            obj.isDefault = True
                        else:
                            obj.isDefault = False
                else:
                    # if the unser unchecks the default, we will revert it back to checked, because there must always be a default
                    check.setChecked(True)
                check.blockSignals(False)
                
            # check whether there is only one default, and if so, check the box
            nSelected = sum(1 for obj in current if getattr(obj, "isDefault", False))
            if nSelected == 0:
                pglMessages.message("No default selected in settings list. Setting the first item as default.")
                # no selections, so set the current one to be selected
                state["object"].isDefault = True
            elif nSelected > 1:
                pglMessages.message("Multiple defaults selected in settings list. Setting the first item as default.")
                for obj in current:
                    if obj is state["object"]:
                        obj.isDefault = True
                    else:
                        obj.isDefault = False
            check.stateChanged.connect(onSelectDefault)     
                
            self._register(traitName, trait, row, lambda v: None, layout)
        else:
            # register the combo
            self._register(traitName, trait, combo, lambda v: None, layout)
        
        # if we have buttons add them here
        if buttons:
            # create the buttons
            # make a new settings
            newButton = QPushButton("new")
            def onNew():
                # make a new object of the same type as the first in the list
                newObj = current[0].__class__()
                # create a new UUID for it
                newObj.uuid = str(uuid.uuid4())
                # named New, or New 2, New 3, ... when that is taken
                taken = {str(getattr(obj, keyTraitName, "")) for obj in current}
                newName = next(name for name in ("New" if number == 1 else f"New {number}" for number in range(1, len(current) + 2)) if name not in taken)
                try: setattr(newObj, keyTraitName, newName)
                except Exception: pass
                current.append(newObj)
                newObj.observe(keyChanged, names=keyTraitName)
                retargetList(current)
                # show the new object in the list
                showSelection(current.index(newObj))
                updateDeleteButtonState()
            newButton.clicked.connect(onNew)
            
            # make a copy of current settings
            copyButton = QPushButton("copy")
            def onCopy():
                # make a copy of the current settings
                newObj = copy.deepcopy(current[combo.currentIndex()])
                # create a new UUID for it
                newObj.uuid = str(uuid.uuid4())
                # rename it
                newObjName = getattr(newObj, keyTraitName)
                newObjName += " copy"
                setattr(newObj, keyTraitName, newObjName)
                # Only one can be isDefault, so fix that if it is set
                if newObj.isDefault: newObj.isDefault = False
                # link it to changes in the combo
                newObj.observe(keyChanged, names=keyTraitName)
                # add it to the list
                current.append(newObj)
                retargetList(current)
                # show the new object in the list
                showSelection(current.index(newObj))
                updateDeleteButtonState()
            copyButton.clicked.connect(onCopy)
            
            # delete the current settings
            def updateDeleteButtonState():
                # delete button is only enabled if there is more than one item in the list
                deleteButton.setEnabled(len(current) > 1)
            deleteButton = QPushButton("delete")
            def onDelete():
                # do not allow deleting the last item in the list
                if len(current) <= 1: return
                # confirm delete
                itemName = getattr(current[combo.currentIndex()], keyTraitName)
                reply = QMessageBox.question(
                    self,
                    "Confirm Delete",
                    f"Are you sure you want to delete '{itemName}'?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No  # default button
                )
                if reply != QMessageBox.Yes:
                    return
                # if this is the default display, we will need to reassign
                wasDefault = getattr(current[combo.currentIndex()], "isDefault")
                # pop off the current item and retarget the list
                current.pop(combo.currentIndex())
                if current:
                    state["object"] = current[0]
                    # set the top object to default if we just deleted the last default
                    if wasDefault: current[0].isDefault = True
                retargetList(current)
                showSelection(0)
                updateDeleteButtonState()

            deleteButton.clicked.connect(onDelete)
            self.addButtonRow(None, [newButton, copyButton, deleteButton], displayName="")
                # if we have a plot button, add it
        
        # set what the widget is updating
        proxy = _RetargetableProxy(current[0])
        childNames = []
        childTraits={}
        
        state["retargetList"] = retargetList
        # shows the selection's values again (_reshowSelections)
        state["showSelection"] = showSelection

        # get the build class
        builtClassName = current[0].__class__.__name__
        
        # build the widgets
        if not childNames: buildRows()
        
        # observe any changes to keyTraitName, so that we can update the combo
        for obj in current:
            obj.observe(keyChanged, names=keyTraitName)

        # connect showObject to changes in the index
        combo.currentIndexChanged.connect(showSelection)

        # and show the first item in the list
        showSelection(0)
        return self.traitWidgets[settingsKey].values()
        
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- add multi select dropdown -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addMultiSelectDropdown(self, traitName, trait, current, helpText,
                            settingsObject, layout=None, settingsKey=None):
        if layout is None:
            layout = self.formLayout

        keyTraitName = trait.metadata["settingsListKey"]

        combo = CheckableComboBox()
        combo.setToolTip(helpText)

        # These are the objects currently represented by the dropdown,
        # not necessarily the objects present when it was first built.
        state = {
            "objects": [],
            "updating": False,
        }

        def setter(newList):
            """Retarget the dropdown and load each object's selection state."""
            wasUpdating = state["updating"]
            signalsBlocked = combo.blockSignals(True)
            state["updating"] = True

            try:
                # Copy the container, but retain the actual settings objects.
                state["objects"] = list(newList) if newList is not None else []

                combo.clear()

                for obj in state["objects"]:
                    combo.addItem(
                        str(getattr(obj, keyTraitName)),
                        checked=bool(getattr(obj, "isSelected", False)),
                    )
            finally:
                state["updating"] = wasUpdating
                combo.blockSignals(signalsBlocked)
                combo.update()

        def onSelectionChanged(_):
            if self._updatingWidget or state["updating"]:
                return

            # Snapshot before writing: trait observers may refresh widgets
            # synchronously while these assignments are taking place.
            changes = [
                (obj, combo.isItemChecked(row))
                for row, obj in enumerate(state["objects"])
            ]

            state["updating"] = True
            try:
                for obj, checked in changes:
                    if bool(getattr(obj, "isSelected", False)) != checked:
                        self._commit(obj, "isSelected", checked)
            finally:
                state["updating"] = False

        setter(current)
        combo.selectionChanged.connect(onSelectionChanged)

        self._register(
            traitName,
            trait,
            combo,
            setter,
            layout,
            settingsKey,
        )
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Float with min/max -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addFloatRange(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        step = getattr(trait, 'step', (trait.max - trait.min) / 100.0)

        spin = QDoubleSpinBox()
        spin.setMinimum(trait.min)
        spin.setMaximum(trait.max)
        spin.setSingleStep(step)
        toSpin, fromSpin = self._noneSpin(spin, trait, float)
        spin.setValue(toSpin(current))
        spin.setToolTip(helpText)

        slider = QSlider(Qt.Horizontal)
        # slider works in integer steps -> scale
        scale = max(1, int(round((trait.max - trait.min) / step)))
        slider.setMinimum(0)
        slider.setMaximum(scale)
        slider.setToolTip(helpText)

        def toSlider(v):
            return int(round((v - trait.min) / (trait.max - trait.min) * scale))

        def fromSlider(v):
            return trait.min + (v / scale) * (trait.max - trait.min)

        # None (allow_none) puts the slider at the trait's minimum; the spin box says None
        slider.setValue(toSlider(trait.min if current is None else float(current)))

        def onSpin(v):
            if self._updatingWidget:
                return
            self._updatingWidget = True
            slider.setValue(toSlider(max(v, trait.min)))
            self._updatingWidget = False
            self._commit(settingsObject, traitName, fromSpin(v))

        def onSlider(v):
            if self._updatingWidget:
                return
            fv = fromSlider(v)
            self._updatingWidget = True
            spin.setValue(fv)
            self._updatingWidget = False
            self._commit(settingsObject, traitName, fv)

        spin.valueChanged.connect(onSpin)
        slider.valueChanged.connect(onSlider)

        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(slider, 1)
        h.addWidget(spin)

        def setter(value):
            spin.setValue(toSpin(value))
            slider.setValue(toSlider(trait.min if value is None else float(value)))

        self._register(traitName, trait, row, setter, layout, settingsKey)

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Float -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addFloat(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        spin = QDoubleSpinBox()
        spin.setAlignment(Qt.AlignCenter) 
        spin.setButtonSymbols(QAbstractSpinBox.PlusMinus)
        spin.setDecimals(int(trait.metadata.get("decimals", 1)))
        if trait.min is not None:
            spin.setMinimum(trait.min)
        else:
            spin.setMinimum(-1e12)
        spin.setMaximum(trait.max if trait.max is not None else 1e12)
        spin.setSingleStep(getattr(trait, 'step', 0.1) or 0.1)
        toSpin, fromSpin = self._noneSpin(spin, trait, float)
        spin.setValue(toSpin(current))
        spin.setToolTip(helpText)

        def onChange(v):
            if not self._updatingWidget:
                self._commit(settingsObject, traitName, fromSpin(v))

        spin.valueChanged.connect(onChange)
        
        # wrap with - and + buttons, or (stepButtons=False) a compact field on its own
        row = self._wrapSpinDoubleStep(spin, bigStep = 1.0) if trait.metadata.get("stepButtons", True) else spin
        if row is spin: spin.setMaximumWidth(_pglTextSize(80))
        self._register(traitName, trait, row, lambda v: spin.setValue(toSpin(v)), layout, settingsKey)

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Int -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addInt(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        spin = QDoubleSpinBox()
        spin.setAlignment(Qt.AlignCenter) 
        spin.setDecimals(0)
        spin.setButtonSymbols(QAbstractSpinBox.PlusMinus)
        spin.setMinimum(trait.min if trait.min is not None else -2**53)
        spin.setMaximum(trait.max if trait.max is not None else 2**53)
        spin.setSingleStep(getattr(trait, 'step', 1) or 1)
        toSpin, fromSpin = self._noneSpin(spin, trait, int)
        spin.setValue(toSpin(current))
        spin.setToolTip(helpText)

        def onChange(v):
            if not self._updatingWidget:
                self._commit(settingsObject, traitName, fromSpin(v))

        spin.valueChanged.connect(onChange)
        
        # wrap with - and + buttons
        row = self._wrapSpinSingleStep(spin)
        self._register(traitName, trait, row, lambda v: spin.setValue(toSpin(v)), layout, settingsKey)

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Tuple -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addTuple(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)

        spins = []

        # get tuple Labels if it exits
        tupleLabels = trait.metadata.get("labels", None)
        
        # get the elementTraits, so we can get the type of each element
        tupleTraits = getattr(trait, "_traits", None)
        
        for i, value in enumerate(current):
            if tupleLabels is not None:
                label = QLabel(f"{tupleLabels[i]}:")
                label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                label.setObjectName("rowInternalLabel")
                h.addWidget(label)
            
            # Get the trait for this tuple element
            elementTrait = tupleTraits[i] if tupleTraits else None           

            if isinstance(elementTrait, Int):
                spin = QSpinBox()
                # set min and max
                spin.setMinimum(elementTrait.min if elementTrait.min is not None else -2**31)
                spin.setMaximum(elementTrait.max if elementTrait.max is not None else 2**31 - 1)
                # set value
                spin.setValue(int(value))

            else:
                spin = QDoubleSpinBox()
                spin.setDecimals(1)
                # set min and max
                spin.setMinimum(elementTrait.min if elementTrait.min is not None else -1e12)
                spin.setMaximum(elementTrait.max if elementTrait.max is not None else 1e12)
                # set value
                spin.setValue(float(value))

            spin.setAlignment(Qt.AlignCenter)
            self._hideSpinArrows(spin)

            spin.setSingleStep(getattr(trait, "step", 1) or 1)
            spin.setToolTip(helpText)

            spins.append(spin)
            h.addWidget(spin)

        def onChange(_):
            if not self._updatingWidget:
                if tupleTraits:
                    values = tuple(
                        int(spin.value()) if isinstance(elementTrait, Int)
                        else float(spin.value())
                        for spin, elementTrait in zip(spins, tupleTraits)
                    )
                else:
                    values = tuple(spin.value() for spin in spins)

                self._commit(settingsObject, traitName, values)

        for spin in spins:
            spin.valueChanged.connect(onChange)

        def setValue(values):
            self._updatingWidget = True
            try:
                for spin, value in zip(spins, values):
                    spin.setValue(value)
            finally:
                self._updatingWidget = False

        self._register(traitName, trait, row, setValue, layout, settingsKey)
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Bool -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addBool(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        check = QCheckBox()
        check.setChecked(bool(current))
        check.setToolTip(helpText)

        def onChange(state):
            if not self._updatingWidget:
                self._commit(settingsObject, traitName, check.isChecked())

        check.stateChanged.connect(onChange)
        self._register(traitName, trait, check, lambda v: check.setChecked(bool(v)), layout, settingsKey)

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Action button -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addActionButton(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        """
        Add a full width button labelled with the trait's traitDisplayName (or name),
        for a Bool trait with isButton=True (buttonStyle="run" for a double height
        green one, buttonStyle="field" for one the size and look of the other
        controls' buttons). Clicking sets the trait True and closes
        the dialog as if OK were pressed, so the caller (in its own process) can see
        which button was pressed and act on it, e.g. open another dialog and then
        reopen this one (see pglLauncher). With runFunction="method" it instead runs
        that method of the settings (of the profile shown, in a settings list) as
        method(ask=...), in a window that shows what it prints (_pglRunOutputDialog),
        and the dialog stays open. With clickFunction="method" it calls that method
        (no arguments) and the dialog stays open, e.g. to open another dialog.
        """
        button = QPushButton(trait.metadata.get("traitDisplayName", traitName))
        # buttonStyle "run": a double height green button for starting things
        isRun = trait.metadata.get("buttonStyle") == "run"
        button.setObjectName("runButton" if isRun else "actionButton")
        button.setToolTip(helpText)
        button.setCheckable(False)
        button.setAutoDefault(False)
        button.setDefault(False)

        # runFunction: run that method of the settings (the profile shown) in a window showing its output, leaving the dialog open
        runFunction = trait.metadata.get("runFunction")
        # clickFunction: call that method of the settings (e.g. to open another dialog), leaving the dialog open
        clickFunction = trait.metadata.get("clickFunction")

        def onClick():
            if clickFunction:
                owner = object.__getattribute__(settingsObject, "_target") if isinstance(settingsObject, _RetargetableProxy) else settingsObject
                method = getattr(owner, clickFunction, None)
                if not callable(method):
                    pglMessages.warning(f"Button {traitName}: clickFunction {clickFunction} is not a method of {type(owner).__name__}. Add that method, or remove clickFunction.")
                    return
                # opensBeside: it gives settings to show in a dialog beside this one
                if trait.metadata.get("opensBeside"):
                    shown = method()
                    if shown is not None: self._openBeside(shown)
                    return
                # True: it changed these settings (e.g. reloaded their presets after editing them): show them again
                if method() is True: self._reshowSelections()
                self._refreshContingencies()
                self._refreshStatusBoxes()
                return
            if runFunction:
                owner = object.__getattribute__(settingsObject, "_target") if isinstance(settingsObject, _RetargetableProxy) else settingsObject
                method = getattr(owner, runFunction, None)
                if not callable(method):
                    pglMessages.warning(f"Button {traitName}: runFunction {runFunction} is not a method of {type(owner).__name__}. Add that method, or remove runFunction.")
                    return
                # one such window at a time: pressing Setup closes Verify's window, and Verify Setup's (one still running asks first, unless
                # closing it only stops showing it, as for Setup; answered no, the new one does not open). Replaced, it leaves the dialog where it is
                for other in self.findChildren(_pglRunOutputDialog):
                    if not other.isVisible(): continue
                    other.replaced = True
                    if not other.close():
                        other.replaced = False
                        return
                # resultLabels (ok, failed): what the line at the bottom says, in green or red, when it is done
                labels = trait.metadata.get("resultLabels")
                # (called by the button's own name, whatever its label says now, e.g. Show setup; titleFunction: its window's title, naming
                # what it is for, e.g. "Setup: luxardo"; closeAsks False: closing it just stops showing it)
                name, windowTitle = trait.metadata.get("traitDisplayName", traitName), None
                titleMethod = getattr(owner, trait.metadata.get("titleFunction") or "", None)
                if callable(titleMethod):
                    try: windowTitle = titleMethod(name)
                    except Exception: windowTitle = None
                window = _pglRunOutputDialog(self, name, method, resultLabels=tuple(labels) if labels else None,
                                             closeAsks=bool(trait.metadata.get("closeAsks", True)), windowTitle=windowTitle)
                window.setAttribute(Qt.WA_DeleteOnClose)
                # what it did (e.g. installing something) can change what a status box shows, and a button's label
                window.finished.connect(lambda *values: (self._refreshStatusBoxes(), self._refreshButtonLabels()))
                window.show()
                if self._labelButtons: QTimer.singleShot(2000, self, self._refreshButtonLabels)
                return
            self._commit(settingsObject, traitName, True)
            self._onOk()

        button.clicked.connect(onClick)
        # fieldWidth: in the field column, as wide as the other controls, with nothing to its left; else across the row. By default
        # in the field column when the dialog has other controls there (_hasFieldControls), across the row in a dialog of buttons
        fieldWidth = trait.metadata.get("fieldWidth")
        fieldWidth = self._hasFieldControls(settingsObject) if fieldWidth is None else bool(fieldWidth)
        # buttonStyle "field": the size and look of the other controls' buttons (e.g. Store in keychain), with fieldWidth beside them
        if trait.metadata.get("buttonStyle") == "field": button.setObjectName("fieldButton")
        self._register(traitName, trait, button, lambda value: None, layout, settingsKey, fullWidth=not fieldWidth)
        if not fieldWidth: button.setMinimumHeight(2 * self.fullWidthHeight if isRun else self.fullWidthHeight)

        # valueTrait: a button that sets another trait shows that trait's value once it has
        # one, and until then is highlighted as something still to do (see _refreshValueButtons)
        valueTrait = trait.metadata.get("valueTrait")
        if valueTrait:
            self._valueButtons.append({"button": button, "owner": settingsObject, "valueTrait": valueTrait, "label": button.text(), "displayFormat": trait.metadata.get("displayFormat", "{}")})
            self._refreshValueButtons()

        # labelFunction: a method of the settings giving its label (e.g. Show setup while a Setup runs), asked every few seconds
        if trait.metadata.get("labelFunction"):
            self._labelButtons.append({"button": button, "owner": settingsObject, "labelFunction": trait.metadata["labelFunction"]})
            if getattr(self, "_labelTimer", None) is None:
                self._labelTimer = QTimer(self)
                self._labelTimer.timeout.connect(self._refreshButtonLabels)
                self._labelTimer.start(self.LABEL_SECONDS * 1000)
            QTimer.singleShot(0, self, self._refreshButtonLabels)

        # disabledLabel: shown while the button is disabled (e.g. by contingentOn), to say why
        if trait.metadata.get("disabledLabel"):
            self._disabledLabelButtons.append({"button": button, "label": button.text(), "disabledLabel": trait.metadata["disabledLabel"]})

        # checkFunction: enabled only once a check run in a background thread finds
        # something to do (see _startButtonChecks); until then it is gray
        checkFunction = trait.metadata.get("checkFunction")
        if checkFunction:
            button.setEnabled(False)
            self._checkButtons.append({"button": button, "owner": settingsObject, "checkFunction": checkFunction, "checkOn": list(trait.metadata.get("checkOn", [])), "label": button.text(), "help": helpText, "displayFormat": trait.metadata.get("displayFormat", "{}"), "generation": 0})

        # stateFunction: colored by what a check run in a background thread finds (see _runStatusBox), as status boxes are filled:
        # "good" a muted green, "partial" a muted yellow, "none" gray, else as other buttons; it stays enabled
        stateFunction = trait.metadata.get("stateFunction")
        if stateFunction:
            self._statusBoxes.append({"stateButton": button, "owner": settingsObject, "statusFunction": stateFunction, "statusOn": list(trait.metadata.get("stateOn", [])), "help": helpText, "generation": 0})

    # ================================================================
    # how often buttons with labelFunction metadata ask for their label (s)
    LABEL_SECONDS = 3

    def _refreshButtonLabels(self):
        """Label each button with labelFunction metadata as that method of its settings (the profile shown, in a settings list) says."""
        for entry in getattr(self, "_labelButtons", []):
            owner = entry["owner"]
            owner = object.__getattribute__(owner, "_target") if isinstance(owner, _RetargetableProxy) else owner
            method = getattr(owner, entry["labelFunction"], None)
            if not callable(method): continue
            try:
                label = method()
            except Exception:
                continue
            if isinstance(label, str) and label and entry["button"].text() != label: entry["button"].setText(label)

    # ================================================================
    def _startButtonChecks(self):
        """
        Run the checks of the buttons with checkFunction metadata, and run each
        again whenever one of the traits in its checkOn changes
        """
        for entry in self._checkButtons:
            names = [name for name in entry["checkOn"] if entry["owner"].has_trait(name)]
            if names: entry["owner"].observe(lambda change, entry=entry: self._runButtonCheck(entry), names=names)
            self._runButtonCheck(entry)

    # ================================================================
    def _runButtonCheck(self, entry, quiet=False):
        """
        Disable the button and run its check (a method of the settings returning
        (isReady, label), (isReady, label, details) or (isReady, label, details,
        recheckSeconds)) in a background thread; the result comes back to the
        main thread through a signal (_onButtonCheck). A newer check supersedes
        any still running. quiet: a recheck asked for by the last result, which
        leaves the button as it is (not "checking...") until the result comes.
        """
        import threading
        try:
            import shiboken6
            isValid = shiboken6.isValid
        except ImportError:
            isValid = lambda obj: True

        # the settings can outlive the dialog (they are returned), and still notify it
        button = entry["button"]
        if not isValid(button): return
        entry["generation"] += 1
        generation = entry["generation"]
        if not quiet:
            button.setEnabled(False)
            button.setText(entry["displayFormat"].format("checking..."))
            _pglSetStyleProperty(button, "needsValue", False)
            button.setToolTip(f"{entry['help']}\n\nChecking...")

        method = getattr(entry["owner"], entry["checkFunction"], None)
        if not callable(method):
            pglMessages.warning(f"Button check {entry['checkFunction']} is not a method of {type(entry['owner']).__name__}, so the button stays disabled. Add that method, or remove checkFunction.", level=1)
            return
        signal = self._checkSignal

        def check():
            try: result = method()
            except Exception as error: result = (False, f"Could not check: {type(error).__name__}: {error}")
            # the dialog may have closed while the check ran
            try:
                if isValid(signal): signal.finished.emit(entry, generation, result)
            except RuntimeError:
                pass

        threading.Thread(target=check, name=f"pglButtonCheck:{entry['checkFunction']}", daemon=True).start()

    # ================================================================
    def _onButtonCheck(self, entry, generation, result):
        """Show the result of a button check (in the main thread), unless a newer check has started"""
        # a text field's gray hint (placeholderFunction, see _refreshPlaceholders)
        if "placeholderField" in entry:
            field = entry["placeholderField"]
            if generation != field.get("generation"): return
            edit = field["edit"]
            try:
                edit.setProperty("pglHint", result)
                if not edit.hasFocus(): edit.setPlaceholderText(result)
            except RuntimeError:
                pass
            return
        if generation != entry["generation"]: return
        # a status box's text (see _runStatusBox)
        if "statusBox" in entry:
            entry["statusBox"].setPlainText(str(result))
            return
        # a button's color (stateFunction): state, or (state, details) with details added to its tooltip
        if "stateButton" in entry:
            entry["pending"] = False
            self._refreshCheckingCombos()
            state, details = (tuple(result) + ("",))[:2] if isinstance(result, (tuple, list)) else (result, "")
            _pglSetStyleProperty(entry["stateButton"], "buttonState", state if state in ("good", "partial", "none") else "")
            entry["stateButton"].setToolTip(f"{entry['help']}\n\n{details}" if details else entry["help"])
            return
        # (isReady, label) or (isReady, label, details)
        result = tuple(result) if isinstance(result, (tuple, list)) else (bool(result), "")
        isReady, label = (list(result) + [""])[:2]
        details = result[2] if len(result) > 2 and result[2] else label
        button = entry["button"]
        button.setEnabled(bool(isReady))
        _pglSetStyleProperty(button, "needsValue", bool(isReady))
        # the label says what is ready, or why the button is gray
        button.setText(entry["displayFormat"].format(label) if label else entry["label"])
        button.setToolTip(f"{entry['help']}\n\n{details}" if details else entry["help"])
        # run it again later, if asked (unless a newer check starts first, or the dialog closes)
        recheck = result[3] if len(result) > 3 else None
        if recheck:
            def again():
                try:
                    import shiboken6
                    if not shiboken6.isValid(button): return
                except ImportError:
                    pass
                if generation == entry["generation"]: self._runButtonCheck(entry, quiet=True)
            QTimer.singleShot(int(float(recheck) * 1000), again)

    # ================================================================
    def _refreshValueButtons(self):
        """
        Update the buttons with valueTrait metadata: the value of the trait they set
        once it has one (shown with displayFormat, e.g. "subjectID: {}"), else their
        label, highlighted (needsValue) while it is empty
        """
        for entry in self._valueButtons:
            value = getattr(entry["owner"], entry["valueTrait"], None)
            entry["button"].setText(entry["displayFormat"].format(value) if value else entry["label"])
            _pglSetStyleProperty(entry["button"], "needsValue", not value)

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Text / Path -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addText(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        """Add text, with the shared Browse control for isPath=True traits.

        Accepted paths use the ordinary text-change commit mechanism.
        Picker cancellation leaves the editor and settings copy unchanged.
        The enclosing dialog still controls whether edits are saved.
        """
        edit = QLineEdit(str(current) if current is not None else "")
        edit.setAlignment(Qt.AlignCenter)
        edit.setToolTip(helpText)
        # startText: text the field starts with when it is empty (e.g. "s" for an sNNNN ID),
        # shown before edits are committed, so the setting stays empty until typed into
        startText = trait.metadata.get("startText")
        if startText and not edit.text():
            edit.setText(str(startText))
            edit.setProperty("startText", str(startText))

        # a trait that allows None is None when the field is cleared (shown as a "None" placeholder)
        allowNone = bool(getattr(trait, "allow_none", False))
        if allowNone and not trait.metadata.get("patternHint"): edit.setPlaceholderText(str(trait.metadata.get("noneText", "None")))
        # placeholderFunction: gray text in the empty field (e.g. a cluster's partitions), gone while it has the focus
        if trait.metadata.get("placeholderFunction"):
            edit.installEventFilter(_pglFocusHint(edit))
            self._placeholderFields.append({"edit": edit, "owner": settingsObject, "function": trait.metadata["placeholderFunction"],
                                            "on": list(trait.metadata.get("placeholderOn") or []), "key": None})

        def onChange(text):
            if not self._updatingWidget:
                self._commit(settingsObject, traitName, None if allowNone and not text else text)

        edit.textChanged.connect(onChange)

        # pattern: a regular expression the whole text must match (e.g. r"s[0-9]{4}").
        # Characters that can't lead to a match are refused, text that does not match
        # yet is marked, and OK waits until it matches (see _onOk)
        pattern = trait.metadata.get("pattern")
        if pattern:
            import re
            from PySide6.QtGui import QRegularExpressionValidator
            from PySide6.QtCore import QRegularExpression
            # the validator anchors the expression, so partial input that could still match is allowed
            edit.setValidator(QRegularExpressionValidator(QRegularExpression(pattern), edit))
            hint = trait.metadata.get("patternHint")
            if hint: edit.setPlaceholderText(hint)
            def markInvalid():
                text = edit.text()
                _pglSetStyleProperty(edit, "invalid", bool(text) and re.fullmatch(pattern, text) is None)
            edit.textChanged.connect(lambda text: markInvalid())
            markInvalid()
            self._patternFields.append({"edit": edit, "pattern": pattern, "hint": hint, "traitName": traitName})

        def setter(value):
            # Retargeting a profile must not generate another edit/commit.
            wasBlocked = edit.blockSignals(True)
            try:
                edit.setText(str(value) if value is not None else "")
            finally:
                edit.blockSignals(wasBlocked)
            if pattern: markInvalid()

        if not trait.metadata.get("isPath", False):
            self._register(traitName, trait, edit, setter, layout, settingsKey)
            return

        browse = self._makePathBrowseButton(edit, traitName, trait)

        row = QWidget()
        rowLayout = QHBoxLayout(row)
        rowLayout.setContentsMargins(0, 0, 0, 0)
        rowLayout.setSpacing(6)
        rowLayout.addWidget(edit, 1)
        rowLayout.addWidget(browse)

        # Enabled/visible metadata applies to the entire row.
        self._register(traitName, trait, row, setter, layout, settingsKey)

    # ================================================================
    def _addTextBox(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        """Text typed in a box lines (metadata) lines tall, wrapped to its width (e.g. notes); a trait that allows None is None while it is empty."""
        box = QPlainTextEdit()
        box.setToolTip(helpText)
        box.setPlainText(str(current) if current is not None else "")
        box.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        box.setTabChangesFocus(True)
        lines = int(trait.metadata.get("lines", 3))
        box.setFixedHeight(int(box.fontMetrics().lineSpacing() * lines + 2 * box.document().documentMargin() + 10))
        box.setStyleSheet("QPlainTextEdit { background-color: #2b2d31; color: #eaecef; border: 1px solid #3a3d42; border-radius: 6px; }"
                          " QPlainTextEdit:disabled { background-color: #24272b; color: #9aa0a6; }")
        allowNone = bool(getattr(trait, "allow_none", False))

        def onChange():
            if not self._updatingWidget:
                text = box.toPlainText()
                self._commit(settingsObject, traitName, None if allowNone and not text else text)
        box.textChanged.connect(onChange)

        def setter(value):
            wasBlocked = box.blockSignals(True)
            try:
                if box.toPlainText() != (str(value) if value is not None else ""): box.setPlainText(str(value) if value is not None else "")
            finally:
                box.blockSignals(wasBlocked)
        self._register(traitName, trait, box, setter, layout, settingsKey, fullWidth=bool(trait.metadata.get("fullWidth", False)))

    # ================================================================
    def _addStatusBox(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        """A read-only status box (statusFunction metadata): lines (default 3) of text that statusFunction returns, run in a
        background thread (see _runStatusBox) when the dialog opens, when a trait in statusOn changes, and after a run or click
        button finishes."""
        box = QPlainTextEdit()
        box.setReadOnly(True)
        box.setToolTip(helpText)
        box.setPlainText(str(current or ""))
        box.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        lines = int(trait.metadata.get("lines", 3))
        box.setFixedHeight(int(box.fontMetrics().lineSpacing() * lines + 2 * box.document().documentMargin() + 10))
        box.setStyleSheet("QPlainTextEdit { background-color: #26282c; color: #d6d9de; border: 1px solid #3a3d42; border-radius: 6px; }")
        self._statusBoxes.append({"statusBox": box, "owner": settingsObject, "statusFunction": trait.metadata["statusFunction"], "statusOn": list(trait.metadata.get("statusOn", [])), "generation": 0})
        self._register(traitName, trait, box, lambda value: None, layout, settingsKey, fullWidth=bool(trait.metadata.get("fullWidth", False)))

    # ================================================================
    def _startStatusBoxes(self):
        """Fill the status boxes, and fill each again whenever a trait in its statusOn changes."""
        for entry in self._statusBoxes:
            names = [name for name in entry["statusOn"] if entry["owner"].has_trait(name)]
            if names: entry["owner"].observe(lambda change, entry=entry: self._runStatusBox(entry), names=names)
            self._runStatusBox(entry)

    # ================================================================
    def _refreshCheckingCombos(self):
        """Dropdowns with checkingFormat show it while a button colored by its state for their choice (stateOn naming it) is being checked."""
        for field in getattr(self, "_checkingCombos", []):
            busy = any(entry.get("pending") and entry["owner"] is field["owner"] and field["traitName"] in entry["statusOn"] for entry in self._statusBoxes)
            try:
                field["combo"].busyFormat = field["format"] if busy else None
                field["combo"].update()
            except RuntimeError:
                pass

    # ================================================================
    def _refreshStatusBoxes(self):
        """Fill every status box, and color every stateFunction button, again (after a run or click button)."""
        for entry in self._statusBoxes: self._runStatusBox(entry)

    # ================================================================
    def _openBeside(self, settings):
        """Show settings (what a clickFunction button with opensBeside=True gives, e.g. a tool's dialog from the External tools list) in a
        dialog beside this one: on its left, as wide as it, the two side by side across the middle of the screen (_arrangeBeside). One at
        a time: another replaces it, the two staying where they are. Closed, this one slides back to the middle, and its status boxes and
        colored buttons are checked again (what was done there can change them)."""
        import shiboken6
        previous = self._besideDialog
        if previous is not None and shiboken6.isValid(previous) and previous.isVisible():
            previous._besideReplaced = True
            previous.close()
        dialog = _pglTraitsDialog(settings, parent=self, title=getattr(settings, "dialogTitle", None) or "Settings")
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog._besideOf, dialog._besideReplaced = self, False
        dialog.finished.connect(lambda _result, dialog=dialog: self._besideClosed(dialog))
        self._besideDialog = dialog
        # placed once shown (showing a dialog first places it over this one), and again once it has fitted itself to its contents (which
        # keeps its place: keepPosition, not centering it)
        dialog.keepPosition = True
        dialog.show()
        self._arrangeBeside(dialog)
        QTimer.singleShot(0, self, lambda: shiboken6.isValid(dialog) and dialog.isVisible() and self._arrangeBeside(dialog))
        dialog.raise_(); dialog.activateWindow()

    # ================================================================
    def _arrangeBeside(self, dialog, slide=False):
        """Place dialog (_openBeside) on the left of this one, as wide as it and at its top, the two side by side across the middle of
        the screen (this one sliding over to make room). slide: dialog slides there too (it is back from the right edge, where a window
        of what one of its buttons runs put it: _pglRunOutputDialog), rather than being put there as it opens."""
        screen = self.screen() or dialog.screen()
        if screen is None: return
        gap, screenRect = 8, screen.availableGeometry()
        if not slide: dialog.resize(max(self.width(), dialog.minimumSizeHint().width()), dialog.height())
        width, ownWidth = dialog.frameGeometry().width(), self.frameGeometry().width()
        left = screenRect.left() + max(0, (screenRect.width() - width - gap - ownWidth) // 2)
        ownLeft = min(left + width + gap, screenRect.right() + 1 - ownWidth)
        self._besideAnimation = _pglSlideWindow(self, ownLeft, self)
        dialogLeft = max(screenRect.left(), ownLeft - gap - width)
        if slide: dialog._besideAnimation = _pglSlideWindow(dialog, dialogLeft, dialog)
        else: dialog.move(dialogLeft, self.frameGeometry().top())

    # ================================================================
    def _besideClosed(self, dialog):
        """The dialog beside this one (_openBeside) closed: unless another replaced it, this one slides back to the middle of the screen;
        its status boxes and colored buttons are checked again."""
        if self._besideDialog is dialog: self._besideDialog = None
        if getattr(dialog, "_besideReplaced", False): return
        if self.isVisible():
            screenRect = (self.screen() or dialog.screen()).availableGeometry()
            self._besideAnimation = _pglSlideWindow(self, screenRect.left() + (screenRect.width() - self.frameGeometry().width()) // 2, self)
        self._refreshStatusBoxes()

    # ================================================================
    def _runStatusBox(self, entry):
        """Run a status box's statusFunction (or a button's stateFunction) in a background thread; its text (or state) comes back
        through _onButtonCheck. A newer run supersedes one still running."""
        try:
            import shiboken6
            isValid = shiboken6.isValid
        except ImportError:
            isValid = lambda obj: True
        box = entry.get("statusBox") or entry["stateButton"]
        if not isValid(box): return
        entry["generation"] += 1
        generation = entry["generation"]
        method = getattr(entry["owner"], entry["statusFunction"], None)
        if "stateButton" in entry:
            # as other buttons while it is checked
            _pglSetStyleProperty(box, "buttonState", "")
            box.setToolTip(f"{entry['help']}\n\nChecking...")
            if not callable(method):
                pglMessages.warning(f"Button state {entry['statusFunction']} is not a method of {type(entry['owner']).__name__}. Add that method, or remove stateFunction.", level=1)
                return
        else:
            box.setPlainText("Checking...")
            if not callable(method):
                box.setPlainText(f"{entry['statusFunction']} is not a method of {type(entry['owner']).__name__}.")
                return
        signal = self._checkSignal
        if "stateButton" in entry:
            entry["pending"] = True
            self._refreshCheckingCombos()
        if self._statusAttention is None: self._statusAttention = _pglAttentionBox(self, self.windowTitle() or "Settings")
        attention = self._statusAttention

        def check():
            # a check that logs in (e.g. to Sherlock) says to approve Duo in a dialog in front of this one, as Verify's window does
            pglMessages.setAttentionHandler(attention.handler)
            try: result = method()
            except Exception as error: result = f"Could not check: {type(error).__name__}: {error}"
            finally: pglMessages.setAttentionHandler(None)
            try:
                if isValid(signal): signal.finished.emit(entry, generation, result)
            except RuntimeError:
                pass

        threading.Thread(target=check, name=f"pglStatusBox:{entry['statusFunction']}", daemon=True).start()

    # ================================================================
    def _addCommandLine(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        """A command line (commandFunction metadata): the command the options make, shown read-only and following them,
        or, with Free edit checked, text to edit (the trait holds it, and the options in commandFrom are grayed)."""
        from PySide6.QtGui import QFontDatabase

        function = getattr(settingsObject, trait.metadata["commandFunction"])
        box = QWidget()
        boxLayout = QVBoxLayout(box)
        boxLayout.setContentsMargins(0, 0, 0, 0)
        boxLayout.setSpacing(4)
        text = QPlainTextEdit()
        text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        text.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        text.setToolTip(helpText)
        lines = 3
        text.setFixedHeight(QFontMetrics(text.font()).lineSpacing() * lines + 16)
        freeEdit = QCheckBox("Free edit")
        freeEdit.setToolTip("Edit the command as text; the options it is made from are then not used. Unchecking drops the edits.")
        boxLayout.addWidget(text)
        boxLayout.addWidget(freeEdit)

        # ==========================================================
        def optionsCommand():
            try:
                return str(function())
            except Exception as error:
                return f"(no command: {error})"

        # ==========================================================
        def show(value):
            """Show value (None: the command the options make) without committing it."""
            free = value is not None
            shown = str(value) if free else optionsCommand()
            for widget in (text, freeEdit): widget.blockSignals(True)
            try:
                freeEdit.setChecked(free)
                text.setReadOnly(not free)
                # read-only: dimmed, as the options say what it is
                text.setStyleSheet("" if free else "QPlainTextEdit { color: #b8bcc2; background-color: #24272b; }")
                if text.toPlainText() != shown: text.setPlainText(shown)
            finally:
                for widget in (text, freeEdit): widget.blockSignals(False)

        # ==========================================================
        def onFreeEdit(checked):
            if self._updatingWidget: return
            # free edit starts from the command as the options make it; leaving it drops the edits
            self._commit(settingsObject, traitName, optionsCommand() if checked else None)
            show(getattr(settingsObject, traitName))

        # ==========================================================
        def onText():
            if self._updatingWidget or not freeEdit.isChecked(): return
            self._commit(settingsObject, traitName, text.toPlainText())

        freeEdit.toggled.connect(onFreeEdit)
        text.textChanged.connect(onText)
        show(current)
        key = ("root",) if settingsKey is None else settingsKey
        self._commandLines.append({"owner": settingsObject, "traitName": traitName, "options": list(trait.metadata.get("commandFrom") or []), "settingsKey": key, "show": show})
        self._register(traitName, trait, box, show, layout, settingsKey)

    # ================================================================
    def _refreshCommandLines(self, enabledByWidget):
        """Gray the options a freely edited command line is not made from (enabled again, as their contingencies say, when it is not),
        and show the command each other command line's options make."""
        for command in getattr(self, "_commandLines", []):
            owner = command["owner"]
            free = getattr(owner, command["traitName"]) is not None
            for name in command["options"]:
                entry = self.traitWidgets.get(command["settingsKey"], {}).get(name)
                if entry is None: continue
                widget = entry["row"]
                enabled = enabledByWidget.get(widget, entry["trait"] is None or bool(entry["trait"].metadata.get("enabled", True)))
                widget.setEnabled(enabled and not free)
                if entry.get("label") is not None: entry["label"].setEnabled(enabled and not free)
            if not free: command["show"](None)

    # ================================================================
    def _addTextList(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        """A List of numbers (textList=True; its items Int or Float) typed as text, separated by commas or spaces, e.g. "4, 5, 6". Blank is
        None when the trait allows it (else an empty list), with patternHint (else "None") shown while it is blank. Text that is not a
        list of numbers, or that the trait refuses (e.g. Int(min=0)), is marked and keeps the dialog from closing with OK."""
        import re
        from PySide6.QtCore import QRegularExpression
        from PySide6.QtGui import QRegularExpressionValidator
        isFloat = isinstance(getattr(trait, "_trait", None), Float)
        number = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?" if isFloat else r"-?\d+"
        pattern = rf"\s*(?:{number}\s*(?:,\s*|\s+))*(?:{number})?\s*"
        allowNone = bool(getattr(trait, "allow_none", False))

        def show(value):
            return ", ".join(str(item) for item in value) if value else ""

        def parse(text):
            """The value typed: a list of numbers, None (blank, when allowed); raises ValueError if it is not one the trait takes."""
            pieces = [piece for piece in re.split(r"[\s,]+", text.strip()) if piece]
            if re.fullmatch(pattern, text) is None: raise ValueError("not a list of numbers")
            value = [float(piece) if isFloat else int(piece) for piece in pieces] if pieces else (None if allowNone else [])
            trait.validate(settingsObject, value)
            return value

        def valid():
            try:
                parse(edit.text())
                return True
            except Exception:
                return False

        edit = QLineEdit(show(current))
        edit.setAlignment(Qt.AlignCenter)
        edit.setToolTip(helpText)
        edit.setValidator(QRegularExpressionValidator(QRegularExpression(pattern), edit))
        hint = trait.metadata.get("patternHint") or ("None" if allowNone else "")
        if hint: edit.setPlaceholderText(hint)

        def onChange(text):
            _pglSetStyleProperty(edit, "invalid", not valid())
            if self._updatingWidget or not valid(): return
            self._commit(settingsObject, traitName, parse(text))

        edit.textChanged.connect(onChange)
        self._patternFields.append({"edit": edit, "pattern": pattern, "hint": hint or "a list of numbers, e.g. 4, 5, 6", "traitName": traitName, "check": valid})

        def setter(value):
            wasBlocked = edit.blockSignals(True)
            try:
                edit.setText(show(value))
            finally:
                edit.blockSignals(wasBlocked)
            _pglSetStyleProperty(edit, "invalid", not valid())

        self._register(traitName, trait, edit, setter, layout, settingsKey)

    # ==============================================================
    def _addDimensions(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        """A List of dimensions (dimensions=["width", "height"], its items Int or Float) on one line: a field for each, labeled, and a
        link button. While linked (linked=True starts it so; the default), changing one changes the others to keep their proportions,
        those they had when linked, or when last set (Enter, or leaving the field) unlinked. A blank field is None when its items allow it (e.g. Int(allow_none=True):
        "auto", shown as patternHint), and all blank is None when the trait allows it. A value the trait refuses is marked and keeps
        the dialog from closing with OK."""
        from PySide6.QtGui import QDoubleValidator, QIntValidator
        from PySide6.QtWidgets import QToolButton

        labels = [str(label) for label in trait.metadata["dimensions"]]
        itemTrait = getattr(trait, "_trait", None)
        isFloat = isinstance(itemTrait, Float)
        itemNone = bool(getattr(itemTrait, "allow_none", False))
        allowNone = bool(getattr(trait, "allow_none", False))
        hint = trait.metadata.get("patternHint") or ("auto" if itemNone or allowNone else "")

        def show(value):
            return "" if value is None else (f"{value:g}" if isFloat else str(int(value)))

        def parse():
            """The value typed: one item per field (None for a blank one, when allowed), or None when all are blank and the trait allows
            it; raises ValueError if it is not one the trait takes."""
            items = []
            for edit in edits:
                text = edit.text().strip()
                if not text:
                    if not (itemNone or allowNone): raise ValueError(f"{labels[len(items)]} is blank")
                    items.append(None)
                else: items.append(float(text) if isFloat else int(text))
            if all(item is None for item in items) and allowNone: return None
            if any(item is None for item in items) and not itemNone: raise ValueError("leave all blank, or fill all")
            trait.validate(settingsObject, items)
            return items

        def valid():
            try:
                parse()
                return True
            except Exception:
                return False

        row = QWidget()
        rowLayout = QHBoxLayout(row)
        rowLayout.setContentsMargins(0, 0, 0, 0)
        rowLayout.setSpacing(6)
        edits = []
        values = list(current) if isinstance(current, (list, tuple)) else [None] * len(labels)
        values = (values + [None] * len(labels))[:len(labels)]
        for position, label in enumerate(labels):
            if position: rowLayout.addWidget(QLabel("×"))
            title = QLabel(label)
            title.setObjectName("traitLabel")
            rowLayout.addWidget(title)
            edit = QLineEdit(show(values[position]))
            edit.setAlignment(Qt.AlignCenter)
            edit.setToolTip(helpText)
            edit.setValidator(QDoubleValidator(0.0, 1e12, 6, edit) if isFloat else QIntValidator(0, 2**31 - 1, edit))
            if hint: edit.setPlaceholderText(hint)
            rowLayout.addWidget(edit, 1)
            edits.append(edit)

        linkButton = QToolButton()
        linkButton.setCheckable(True)
        linkButton.setChecked(bool(trait.metadata.get("linked", True)))
        linkButton.setAutoRaise(True)
        rowLayout.addWidget(linkButton)
        # the proportions kept while linked
        state = {"reference": list(values), "updating": False}

        def typedValues():
            items = []
            for edit in edits:
                try: items.append(float(edit.text()) if edit.text().strip() else None)
                except ValueError: items.append(None)
            return items

        def showLink():
            linked = linkButton.isChecked()
            linkButton.setText("🔗" if linked else "⛓️‍💥")
            linkButton.setToolTip(f"Linked: changing the {' or '.join(labels)} changes the other{'s' if len(labels) > 2 else ''} to keep the proportions (click to unlink)"
                            if linked else f"Not linked: the {' and '.join(labels)} change on their own (click to link them, keeping the proportions they have then)")

        def onLink(checked):
            if checked: state["reference"] = typedValues()
            showLink()

        def onEdit(position, text):
            if state["updating"]: return
            reference = state["reference"]
            typed = typedValues()[position]
            # while linked, the others follow the one changed, in the proportions kept (not those of each keystroke, nor a field
            # left blank while retyping it)
            if linkButton.isChecked() and typed and all(item for item in reference):
                state["updating"] = True
                try:
                    for other, edit in enumerate(edits):
                        if other == position: continue
                        scaled = reference[other] * typed / reference[position]
                        edit.setText(f"{scaled:.6g}" if isFloat else str(max(1, int(round(scaled)))))
                finally:
                    state["updating"] = False
            commit()

        def onFinished():
            # the proportions kept: as set unlinked, or, while linked, once every field is filled
            values = typedValues()
            if not linkButton.isChecked() or (not all(item for item in state["reference"]) and all(item for item in values)): state["reference"] = values

        def commit():
            for edit in edits: _pglSetStyleProperty(edit, "invalid", not valid())
            if self._updatingWidget or not valid(): return
            self._commit(settingsObject, traitName, parse())

        for position, edit in enumerate(edits):
            edit.textEdited.connect(partial(onEdit, position))
            edit.editingFinished.connect(onFinished)
        linkButton.toggled.connect(onLink)
        showLink()
        self._patternFields.append({"edit": edits[0], "pattern": None, "hint": f"a {' and '.join(labels)} it takes" + (f", or leave them blank ({hint})" if hint else ""), "traitName": traitName, "check": valid})

        def setter(value):
            items = list(value) if isinstance(value, (list, tuple)) else [None] * len(labels)
            items = (items + [None] * len(labels))[:len(labels)]
            state["updating"] = True
            try:
                for edit, item in zip(edits, items):
                    wasBlocked = edit.blockSignals(True)
                    try: edit.setText(show(item))
                    finally: edit.blockSignals(wasBlocked)
            finally:
                state["updating"] = False
            state["reference"] = [None if item is None else float(item) for item in items]
            for edit in edits: _pglSetStyleProperty(edit, "invalid", not valid())

        self._register(traitName, trait, row, setter, layout, settingsKey)

    def _makePathBrowseButton(self, edit, traitName, trait):
        """Create a Browse button using existing path trait metadata.

        Shared by ordinary path fields and text fields with an action button.

        Metadata:
            pathType: directory, file, or saveFile.
            pathFilter: optional file-filter string.
            selectApplicationBundle: select macOS .app directories.

        The picker only sets editor text. Existing textChanged handlers decide
        how to commit the value. Cancellation leaves the text unchanged.
        """
        import os
        from pathlib import Path

        from PySide6.QtWidgets import QFileDialog

        pathType = trait.metadata.get("pathType", "directory")
        if pathType not in ("directory", "file", "saveFile"):
            raise ValueError(f"{traitName}: pathType must be directory, file, or saveFile.")

        pathFilter = trait.metadata.get("pathFilter", "All files (*)")
        if not isinstance(pathFilter, str):
            raise TypeError(f"{traitName}: pathFilter must be a string.")

        browse = QPushButton("…")
        browse.setToolTip("Browse for a directory" if pathType == "directory" else "Browse for a file")
        browse.setAutoDefault(False)
        browse.setDefault(False)

        # Override the dialog-wide button minimum width for a compact picker.
        browse.setStyleSheet(
            "QPushButton { min-width: 28px; max-width: 28px; padding: 2px 4px; }"
        )
        browse.setFixedWidth(40)

        fieldLabel = trait.metadata.get("traitDisplayName", traitName)

        def initialLocation():
            """Start at the entered local path or its nearest existing parent."""
            text = edit.text().strip()

            # Filesystem pickers cannot browse fsspec URLs. Users can still
            # enter those manually in the ordinary text editor.
            if not text or "://" in text or "::" in text or "\x00" in text:
                return str(Path.home())

            path = Path(os.path.expandvars(text)).expanduser().absolute()

            if pathType == "saveFile" and path.parent.is_dir():
                return str(path)
            if pathType == "file" and path.is_file():
                return str(path)
            if path.is_dir():
                return str(path)

            parent = path.parent
            while not parent.is_dir():
                if parent == parent.parent:
                    return str(Path.home())
                parent = parent.parent

            return str(parent)

        def onBrowse(checked=False):
            if self._updatingWidget:
                return

            try:
                start = initialLocation()

                if pathType == "directory":
                    import sys

                    options = QFileDialog.Option.ShowDirsOnly
                    if (
                        sys.platform == "darwin"
                        and trait.metadata.get("selectApplicationBundle", False)
                    ):
                        # A MATLAB .app is an installation directory. The
                        # non-native directory picker allows selecting the
                        # bundle itself rather than launching the application.
                        options |= QFileDialog.Option.DontUseNativeDialog

                    selected = QFileDialog.getExistingDirectory(
                        self,
                        f"Select {fieldLabel}",
                        start,
                        options=options,
                    )
                elif pathType == "file":
                    selected, _ = QFileDialog.getOpenFileName(
                        self,
                        f"Select {fieldLabel}",
                        start,
                        pathFilter,
                    )
                else:
                    selected, _ = QFileDialog.getSaveFileName(
                        self,
                        f"Select {fieldLabel}",
                        start,
                        pathFilter,
                    )

                # Empty means Cancel: do not set text or commit anything.
                if selected:
                    edit.setText(selected)

            except Exception as error:
                message = QMessageBox(self)
                message.setIcon(QMessageBox.Icon.Warning)
                message.setWindowTitle("Path selection failed")
                message.setTextFormat(Qt.TextFormat.PlainText)
                message.setText(str(error))
                message.exec()

        browse.clicked.connect(onBrowse)

        return browse

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Enum -> dropdown -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addEnum(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        combo = CenteredComboBox()
        combo.displayFormat = trait.metadata.get("displayFormat", "{}")

        enumValues = list(trait.values)   # fixed allowed values, preserve original types

        # labels: each value as text, or from the trait's itemLabelsFunction (as for List)
        labels = self._itemLabels(settingsObject, traitName, trait, enumValues)
        # separatorsBefore metadata: the values that start a new group (e.g. an action collection's groups), each after a line
        separators = set(trait.metadata.get("separatorsBefore") or ())
        rows = []   # the combo's rows: each value, or None for a separator line
        for value, label in zip(enumValues, labels):
            if value in separators and rows:
                combo.insertSeparator(combo.count())
                rows.append(None)
            combo.addItem(label)
            rows.append(value)
        colors = trait.metadata.get("itemColors")
        if colors:
            for row, value in enumerate(rows):
                if value is not None and value in colors: combo.setItemIcon(row, self._colorSwatch(colors[value]))
        def rowOf(value): return rows.index(value) if value in rows else -1

        if current in enumValues:
            combo.setCurrentIndex(rowOf(current))
        elif enumValues:
            combo.setCurrentIndex(0)

        combo.setToolTip(helpText)

        combo.setMinimumWidth(280)
        combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        combo.view().setMinimumWidth(combo.sizeHint().width())
        combo.setMaxVisibleItems(12)

        def onChange(index):
            if self._updatingWidget:
                return
            if not 0 <= index < len(rows) or rows[index] is None: return

            selected = rows[index]

            self._commit(settingsObject, traitName, selected)

        combo.currentIndexChanged.connect(onChange)

        def setter(value):
            combo.blockSignals(True)

            if value in enumValues:
                combo.setCurrentIndex(rowOf(value))

            combo.blockSignals(False)

        self._register(traitName, trait, combo, setter, layout, settingsKey)
        
    # ================================================================
    def _pressOnChange(self, settingsObject, trait):
        """
        A dropdown with pressOnChange metadata (the name of a Bool button trait, e.g. pressOnChange="reopen"): choosing in it presses
        that button, as clicking it would, so the caller can show what the choice changes (e.g. pglLauncher's runs for another study):
        a live dialog (pglDialogs.liveDialog) asks its caller, another closes as if OK were pressed. Once the dropdown's popup has closed.
        """
        buttonName = trait.metadata.get("pressOnChange")
        if not buttonName: return
        self._commit(settingsObject, buttonName, True)
        QTimer.singleShot(0, self, self._onOk)

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Text chosen from a dropdown (choicesFunction) -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addTextChoices(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        """A text trait chosen from a dropdown: the choices of the settings' choicesFunction method (values, or (value, label)
        pairs). A value not among them (e.g. a profile since removed) is added, marked not found. choiceBrowse={"title", "directory",
        "filter", "tooltip"}: a … button beside it chooses a file (e.g. an application) as the value instead, which the choices then
        list (the choicesFunction lists the value chosen, with its label)."""
        functionName = trait.metadata["choicesFunction"]
        def listChoices():
            try:
                return [tuple(choice) if isinstance(choice, (tuple, list)) else (choice, str(choice)) for choice in getattr(settingsObject, functionName)()]
            except Exception as error:
                pglMessages.warning(f"Could not list the choices for {trait.metadata.get('traitDisplayName', traitName)} ({type(error).__name__}: {error}).", level=1)
                return []
        choices = listChoices()
        values = [value for value, _ in choices]
        combo = CenteredComboBox()
        combo.displayFormat = trait.metadata.get("displayFormat", "{}")
        def addValue(value, label):
            values.append(value)
            combo.addItem(label)
        for value, label in choices: combo.addItem(label)
        if current not in values: addValue(current, f"{current} (not found)" if current else "(none)")
        combo.setCurrentIndex(values.index(current))
        combo.setToolTip(helpText)
        combo.setMinimumWidth(280)
        combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        combo.setMaxVisibleItems(12)

        def onChange(index):
            if self._updatingWidget or not 0 <= index < len(values): return
            self._commit(settingsObject, traitName, values[index])
            self._pressOnChange(settingsObject, trait)
        combo.currentIndexChanged.connect(onChange)

        def setter(value):
            combo.blockSignals(True)
            if value not in values: addValue(value, f"{value} (not found)" if value else "(none)")
            combo.setCurrentIndex(values.index(value))
            combo.blockSignals(False)

        # choicesOn=["trait", ...]: listed again when one of those changes (e.g. the databases another computer can reach), or the
        # settings shown do (another profile of a settings list)
        if trait.metadata.get("choicesOn"):
            def refill():
                owner = settingsObject
                if isinstance(owner, _RetargetableProxy): owner = object.__getattribute__(owner, "_target")
                key = (id(owner),) + tuple(str(getattr(owner, name, "")) for name in trait.metadata["choicesOn"])
                if key == field["key"]: return
                field["key"] = key
                fresh = listChoices()
                combo.blockSignals(True)
                combo.clear()
                values[:] = []
                for value, label in fresh: addValue(value, label)
                value = getattr(settingsObject, trait.metadata.get("property", traitName), "")
                if value not in values: addValue(value, f"{value} (not found)" if value else "(none)")
                combo.setCurrentIndex(values.index(value))
                combo.blockSignals(False)
            field = {"refill": refill, "key": None}
            refill()
            self._choiceFields = getattr(self, "_choiceFields", []) + [field]

        # choiceBrowse: … chooses a file as the value; the choices are listed again, so it shows with its label
        browse = trait.metadata.get("choiceBrowse")
        widget = combo
        if browse:
            from PySide6.QtWidgets import QFileDialog
            widget = QWidget()
            row = QHBoxLayout(widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(combo, 1)
            button = QPushButton("…")
            button.setAutoDefault(False)
            # (narrow: the dialog's buttons otherwise have a minimum width)
            button.setStyleSheet("min-width: 36px; max-width: 36px; padding-left: 0px; padding-right: 0px;")
            button.setToolTip(browse.get("tooltip", "Choose a file"))
            row.addWidget(button)

            def choose():
                selected, _ = QFileDialog.getOpenFileName(self, browse.get("title", "Choose"), browse.get("directory", ""), browse.get("filter", ""))
                if not selected: return
                self._commit(settingsObject, traitName, selected)
                value = getattr(settingsObject, trait.metadata.get("property", traitName), "")
                combo.blockSignals(True)
                combo.clear()
                values[:] = []
                for choice, label in listChoices(): addValue(choice, label)
                if value not in values: addValue(value, f"{value} (not found)" if value else "(none)")
                combo.setCurrentIndex(values.index(value))
                combo.blockSignals(False)
            button.clicked.connect(choose)

        self._register(traitName, trait, widget, setter, layout, settingsKey)

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- List -> dropdown -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _itemLabels(self, settingsObject, traitName, trait, items):
        """
        Labels shown for the choices of a List trait. By default each item as text. A trait with
        itemLabelsFunction metadata names a method of the settings object, called as
        method(traitName, items), that returns one label per item (e.g. readable names for
        calibrations saved under date-stamped directories). The trait's values are unchanged.
        """
        labels = [str(item) for item in items]
        functionName = trait.metadata.get("itemLabelsFunction")
        method = getattr(settingsObject, functionName, None) if functionName else None
        if not callable(method): return labels
        try:
            result = [str(label) for label in method(traitName, list(items))]
        except Exception as error:
            pglMessages.warning(f"Could not make labels for the {traitName} choices: {error}", level=1)
            return labels
        if len(result) != len(labels):
            pglMessages.warning(f"{functionName} returned {len(result)} labels for {len(labels)} {traitName} choices; showing the choices as they are.", level=1)
            return labels
        return result

    # ================================================================
    @staticmethod
    def _fillCombo(combo, items, labels):
        """Fill a combo box with labels, keeping each item as its data (and as a tooltip when the label differs)."""
        combo.clear()
        for index, (item, label) in enumerate(zip(items, labels)):
            combo.addItem(label, item)
            if label != str(item): combo.setItemData(index, str(item), Qt.ToolTipRole)

    # ================================================================
    @staticmethod
    def _colorSwatch(color, size=14):
        """A small rounded square of color (a CSS color, e.g. "#e5534b"), drawn sharp on high-resolution screens."""
        scale = 2
        pixmap = QPixmap(size * scale, size * scale)
        pixmap.setDevicePixelRatio(scale)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QColor(color).lighter(140))
        painter.setBrush(QColor(color))
        painter.drawRoundedRect(1, 1, size - 2, size - 2, 3, 3)
        painter.end()
        return QIcon(pixmap)

    # ================================================================
    def _colorSwatches(self, combo, items, trait):
        """With itemColors metadata (each choice: its color), a swatch of its color beside each choice of combo."""
        colors = trait.metadata.get("itemColors")
        if not colors: return
        for index, item in enumerate(items):
            if item in colors: combo.setItemIcon(index, self._colorSwatch(colors[item]))

    # ================================================================
    def _addList(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        combo = CenteredComboBox()
        combo.displayFormat = trait.metadata.get("displayFormat", "{}")
        # checkingFormat: shown while a button colored by its state for this choice (stateOn) is being checked (see _refreshCheckingCombos)
        if trait.metadata.get("checkingFormat"):
            self._checkingCombos = getattr(self, "_checkingCombos", []) + [{"combo": combo, "owner": settingsObject, "traitName": traitName, "format": trait.metadata["checkingFormat"]}]

        options = list(current) if current else []
        comboValues = options.copy()   # preserve original types

        self._fillCombo(combo, comboValues, self._itemLabels(settingsObject, traitName, trait, comboValues))
        self._colorSwatches(combo, comboValues, trait)

        if comboValues:
            combo.setCurrentIndex(0)

        combo.setToolTip(helpText)

        combo.setMinimumWidth(280)
        combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        combo.view().setMinimumWidth(combo.sizeHint().width())
        combo.setMaxVisibleItems(12)

        def onChange(index):
            if self._updatingWidget:
                return

            # the value kept with the item (comboValues is reordered below, the items are not)
            selected = combo.itemData(index) if 0 <= index < combo.count() else None
            if selected is None or selected not in comboValues: return

            # move selected to top while preserving types
            newList = [selected] + [x for x in comboValues if x != selected]

            self._commit(settingsObject, traitName, newList)

            # update local ordering
            comboValues[:] = newList
            self._pressOnChange(settingsObject, trait)

        combo.currentIndexChanged.connect(onChange)

        def setter(value):
            nonlocal comboValues

            combo.blockSignals(True)

            comboValues = list(value) if value else []

            self._fillCombo(combo, comboValues, self._itemLabels(settingsObject, traitName, trait, comboValues))
            self._colorSwatches(combo, comboValues, trait)

            if comboValues:
                combo.setCurrentIndex(0)

            combo.blockSignals(False)

        self._register(traitName, trait, combo, setter, layout, settingsKey)
        
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- List with toggle plot button -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    plotButtonState = False
    _activePlotButton = None
    def _addListWithPlotButton(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        plotFunc = trait.metadata.get("buttonFunction", None)
        # optional function listing the views the selection can show (e.g. a calibration and its validations)
        viewsFunc = trait.metadata.get("viewsFunction", None)
        plotView = {"view": None}

        combo = CenteredComboBox()
        # each choice is shown by its label (see _itemLabels) and keeps its value as item data
        self._fillCombo(combo, list(current), self._itemLabels(settingsObject, traitName, trait, list(current)))
        combo.setToolTip(helpText)

        button = QPushButton(trait.metadata.get("buttonLabel", "Display"))
        button.setToolTip(helpText)
        button.setCheckable(True)

        def updatePlot():
            if plotFunc is None:
                return
            method = getattr(settingsObject, plotFunc, None)
            if method is None:
                return

            selected = combo.currentData()

            # view buttons above the plot, keeping the current view if this selection has it
            views = []
            viewsMethod = getattr(settingsObject, viewsFunc, None) if viewsFunc else None
            if viewsMethod is not None:
                try:
                    views = list(viewsMethod(selected) or [])
                except Exception as e:
                    pglMessages.warning(f"Could not get the plot views for {selected}: {e}", level=1)
            if plotView["view"] not in views: plotView["view"] = views[0] if views else None
            self._setPlotViews(views, plotView["view"], showView)

            self.figure.clear()
            shown = method(self.figure, selected, view=plotView["view"]) if plotView["view"] else method(self.figure, selected)
            if shown:
                self.plotCanvas.setVisible(True)
                self.plotButtonState = True
            else:
                self.plotCanvas.setVisible(False)
                self.plotButtonState = False
            self.plotCanvas.draw()

        def showView(view):
            plotView["view"] = view
            # redraw after the click is handled, since redrawing replaces the clicked button
            QTimer.singleShot(0, updatePlot)

        def onButtonToggled(checked):
            if checked:
                # Un-check the previously active button (if it's a different one)
                if self._activePlotButton is not None and self._activePlotButton is not button:
                    prev = self._activePlotButton
                    prev.blockSignals(True)     # avoid triggering its toggled handler
                    prev.setChecked(False)
                    prev.blockSignals(False)

                self._activePlotButton = button
                updatePlot()
            else:
                # Only clear state if THIS button is the active one
                if self._activePlotButton is button:
                    self._activePlotButton = None
                    self.plotButtonState = False
                    self._setPlotViews()
                    self.figure.clear()
                    self.plotCanvas.setVisible(False)
                    self.plotCanvas.draw()

        def onSelectionChanged(index):
            if self._updatingWidget or index < 0:
                return

            # Only refresh if this control already owns the displayed plot.
            refreshPlot = self._activePlotButton is button and button.isChecked() and self.plotWindow.isVisible()

            # Preserve the existing selected-first settings convention.
            selected = combo.itemData(index)
            opts = [combo.itemData(i) for i in range(combo.count())]
            newList = [selected] + [x for x in opts if x != selected]

            wasBlocked = combo.blockSignals(True)
            try:
                self._commit(settingsObject, traitName, newList)
            finally:
                combo.blockSignals(wasBlocked)

            if refreshPlot:
                updatePlot()     
        
        button.toggled.connect(onButtonToggled)
        combo.currentIndexChanged.connect(onSelectionChanged)
        # showPlot=True opens the plot with the dialog (once it is shown)
        if trait.metadata.get("showPlot", False): QTimer.singleShot(0, lambda: button.setChecked(True))

        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(combo, 1)
        h.addWidget(button)

        def setter(value):
            combo.blockSignals(True)
            self._fillCombo(combo, list(value), self._itemLabels(settingsObject, traitName, trait, list(value)))
            combo.blockSignals(False)

        self._register(traitName, trait, row, setter, layout, settingsKey)

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- Text with a set button -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addTextWithSetButton(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        """
        Add a Unicode editor with an action button.

        Normal input:
            Edits update the settings object.
            buttonFunction() returns the replacement string.

        Transient input:
            Edits remain exclusively in the widget.
            buttonFunction(text) returns the replacement string.
            Refreshing or changing profiles discards pending input.

        isPassword masks input but does not itself prevent persistence.

        isPath=True additionally displays the shared Browse button beside
        the action button. Both use the same text editor. A Browse selection
        follows the ordinary/transient text-change behavior above.
        """
        buttonFunc = trait.metadata.get("buttonFunction")
        transientInput = bool(trait.metadata.get("transientInput", False))
        isPassword = bool(trait.metadata.get("isPassword", False))
        writeName = trait.metadata.get("property", traitName)

        edit = QLineEdit()
        edit.setAlignment(Qt.AlignCenter)
        edit.setToolTip(helpText)

        if isPassword:
            edit.setEchoMode(QLineEdit.EchoMode.Password)
        # textReadOnly: the value is shown, and changed only by the button (e.g. a folder a dialog chooses)
        if trait.metadata.get("textReadOnly", False): edit.setReadOnly(True)

        # placeholderFunction: gray text in the empty field (e.g. "Password saved (Dec 29, 2026)"), gone while it has the focus
        if trait.metadata.get("placeholderFunction"):
            edit.installEventFilter(_pglFocusHint(edit))
            self._placeholderFields.append({"edit": edit, "owner": settingsObject, "function": trait.metadata["placeholderFunction"],
                                            "on": list(trait.metadata.get("placeholderOn") or []), "key": None})

        # Transient fields never populate from a stored settings value.
        if not transientInput:
            edit.setText(str(current) if current is not None else "")

        button = QPushButton(trait.metadata.get("buttonLabel", "Set"))
        button.setToolTip(helpText)

        # This is an action, not a toggle or an implicit Enter-key action.
        button.setCheckable(False)
        button.setAutoDefault(False)
        button.setDefault(False)

        def currentOwner():
            """Resolve the currently selected profile at action time."""
            if isinstance(settingsObject, _RetargetableProxy):
                return object.__getattribute__(settingsObject, "_target")
            return settingsObject

        def setEditorText(value):
            """Update the editor without triggering a settings assignment."""
            wasBlocked = edit.blockSignals(True)
            try:
                edit.setText(value)
            finally:
                edit.blockSignals(wasBlocked)

        def showError(error):
            """Display useful error details with the entered secret redacted."""
            details = str(error)

            if isPassword:
                password = edit.text()

                if password:
                    details = details.replace(password, "*********")
                else:
                    # Without the input, we cannot reliably redact it.
                    details = "Error details are unavailable for this password operation."

            message = QMessageBox(self)
            message.setIcon(QMessageBox.Icon.Warning)
            message.setWindowTitle("Setting action failed")
            message.setTextFormat(Qt.TextFormat.PlainText)
            message.setText(f"The operation could not be completed ({type(error).__name__}).")
            message.setInformativeText(details)
            message.setStandardButtons(QMessageBox.StandardButton.Ok)
            message.exec()
            
        def onChange(text):
            if self._updatingWidget or transientInput:
                return

            try:
                # Assign directly so failures do not pass through _commit(),
                # which prints exception messages and might expose input.
                setattr(currentOwner(), writeName, text)
            except Exception as error:
                showError(error)

        def onButtonClicked(checked=False):
            if self._updatingWidget:
                return

            owner = currentOwner()
            button.setEnabled(False)
            inWindow = False

            try:
                if not isinstance(buttonFunc, str) or not buttonFunc:
                    raise ValueError("Missing buttonFunction metadata.")

                method = getattr(owner, buttonFunc, None)

                if not callable(method):
                    raise TypeError("buttonFunction must name a callable method.")

                # buttonWindow: run it in a window beside the dialog (it can take a while, e.g. a login waiting for Duo)
                if trait.metadata.get("buttonWindow", False):
                    inWindow = True
                    self._runSetButtonInWindow(trait, owner, method, edit.text() if transientInput else None, transientInput, button)
                    return

                replacement = method(edit.text()) if transientInput else method()

                if not isinstance(replacement, str):
                    raise TypeError("The button callback must return a string.")

                if not transientInput:
                    setattr(owner, writeName, replacement)

                if currentOwner() is owner:
                    setEditorText(replacement)

            except Exception as error:
                # Redact using the input before clearing it.
                showError(error)

            finally:
                if isPassword:
                    setEditorText("")

                # a run in a window turns the button back on when it is done
                if not inWindow: button.setEnabled(True)

        def setter(value):
            # Used when refreshing fields or switching profiles.
            # Never carry pending transient input into another profile.
            text = "" if transientInput else (str(value) if value is not None else "")
            setEditorText(text)

        edit.textChanged.connect(onChange)
        button.clicked.connect(onButtonClicked)
        self._refreshPlaceholders()

        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        if trait.metadata.get("isPath", False):
            h.addWidget(self._makePathBrowseButton(edit, traitName, trait))
        h.addWidget(button)

        self._register(traitName, trait, row, setter, layout, settingsKey)


    # ================================================================
    def _runSetButtonInWindow(self, trait, owner, method, text, transientInput, button):
        """Run a set button's method (buttonWindow) in a window beside the dialog (_pglRunOutputDialog), with its notice
        (buttonNoticeFunction) and result labels (buttonResultLabels). Typed input is cleared from the field at once, kept only
        until the method has it, and never shown (an error message holding it is redacted)."""
        edits = [child for child in button.parentWidget().findChildren(QLineEdit)] if button.parentWidget() is not None else []
        if transientInput:
            for edit in edits:
                wasBlocked = edit.blockSignals(True)
                edit.clear()
                edit.blockSignals(wasBlocked)
        noticeFunction = trait.metadata.get("buttonNoticeFunction")
        try: notice = getattr(owner, noticeFunction)() if noticeFunction else None
        except Exception: notice = None
        held = [text]
        def run(ask):
            try:
                return method(held[0]) if transientInput else method()
            except Exception as error:
                # never show what was typed
                if held[0] and held[0] in str(error):
                    error = type(error)(str(error).replace(held[0], "*********"))
                # whatever went wrong, nothing was set (e.g. a password not saved): the failed label, below the message saying why
                try: error.rejected = True
                except AttributeError: pass
                raise error from None
            finally:
                held[0] = None
        def finished(ok):
            button.setEnabled(True)
            self._refreshPlaceholders(force=True)
        labels = trait.metadata.get("buttonResultLabels")
        button.setEnabled(False)
        window = _pglRunOutputDialog(self, button.text(), run, notice=notice, resultLabels=tuple(labels) if labels else ("Done", "Did not succeed"), onFinished=finished)
        window.show()

    # ================================================================
    def _refreshPlaceholders(self, force=False):
        """Ask each field with placeholderFunction for its gray text again, when a trait it depends on (placeholderOn) or the
        settings it shows (a settings list's selection) changed, or force. Shown while the field is empty and not being edited."""
        for field in getattr(self, "_placeholderFields", []):
            owner = field["owner"]
            if isinstance(owner, _RetargetableProxy): owner = object.__getattribute__(owner, "_target")
            key = (id(owner),) + tuple(str(getattr(owner, traitName, "")) for traitName in field["on"])
            if not force and key == field["key"]: continue
            field["key"] = key
            # asked in a background thread (a hint may need the network, e.g. a database's configuration, which must not stall the
            # dialog), shown by _onButtonCheck unless a newer one was asked for meanwhile
            field["generation"] = field.get("generation", 0) + 1
            method, generation, signal = getattr(owner, field["function"], None), field["generation"], self._checkSignal
            try: from shiboken6 import isValid
            except ImportError:
                def isValid(obj): return True

            def ask(method=method, field=field, generation=generation, signal=signal):
                try: hint = str(method() or "") if callable(method) else ""
                except Exception: hint = ""
                try:
                    if isValid(signal): signal.finished.emit({"placeholderField": field}, generation, hint)
                except RuntimeError:
                    pass
            threading.Thread(target=ask, name=f"pglHint:{field['function']}", daemon=True).start()

    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    # ----- RGB -----
    #-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-#-
    def _addColor(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        """A color as "#rrggbb" text (isColor metadata): a button filled with it, saying it, that opens a color picker."""
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog
        button = QPushButton()
        button.setAutoDefault(False)
        button.setToolTip(helpText)

        def show(value):
            color = QColor(str(value or ""))
            if not color.isValid(): color = QColor("#000000")
            # its name in black or white, whichever reads on it
            text = "#1e1f22" if color.lightnessF() > 0.6 else "#ffffff"
            button.setText(color.name())
            button.setStyleSheet(f"QPushButton {{ background-color: {color.name()}; color: {text}; border: 1px solid #3a3d42; border-radius: 6px; }}"
                                 f"QPushButton:hover {{ background-color: {color.lighter(115).name()}; }}")

        def choose():
            # Qt's own picker: the macOS one is a panel that can slip behind the dialog, leaving it waiting on it
            color = QColorDialog.getColor(QColor(button.text()), self, trait.metadata.get("traitDisplayName", traitName), QColorDialog.DontUseNativeDialog)
            if not color.isValid(): return
            show(color.name())
            self._commit(settingsObject, traitName, color.name())

        button.clicked.connect(choose)
        show(current)
        self._register(traitName, trait, button, show, layout, settingsKey)

    # ================================================================
    def _addRGB(self, traitName, trait, current, helpText, settingsObject, layout=None, settingsKey=None):
        rgb = list(current) if current else [0.0, 0.0, 0.0]
        boxes = []
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)

        for i, name in enumerate(("R", "G", "B")):
            h.addWidget(QLabel(name))
            spin = QDoubleSpinBox()
            spin.setMinimum(0.0)
            spin.setMaximum(1.0)
            spin.setSingleStep(0.01)
            spin.setValue(float(rgb[i]) if i < len(rgb) else 0.0)
            spin.setToolTip(f"{helpText} - {name}")
            h.addWidget(spin)
            boxes.append(spin)

        def onChange(_=None):
            if not self._updatingWidget:
                self._commit(settingsObject, traitName, [b.value() for b in boxes])

        for b in boxes:
            b.valueChanged.connect(onChange)

        def setter(value):
            for i, b in enumerate(boxes):
                if i < len(value):
                    b.setValue(float(value[i]))

        self._register(traitName, trait, row, setter, layout, settingsKey)
            
    #########################################
    # Groups and columns
    #########################################
    # ================================================================
    @staticmethod
    def _newFormLayout(parent=None):
        """A form as the dialog's rows use: labels right aligned beside their controls, which grow to fill the row."""
        form = QFormLayout(parent) if parent is not None else QFormLayout()
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(6)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.DontWrapRows)
        return form

    # ================================================================
    @classmethod
    def _usesGroups(cls, settingsClass, depth=2):
        """Whether a settings class, or one its settings lists hold (depth levels down), has traits with group metadata."""
        for klass in reversed(settingsClass.__mro__):
            for trait in klass.__dict__.values():
                if not isinstance(trait, TraitType): continue
                if trait.metadata.get("group") is not None: return True
                item = getattr(trait, "_trait", None)
                if depth > 0 and isinstance(trait, List) and isinstance(item, Instance) and isinstance(item.klass, type) and issubclass(item.klass, HasTraits):
                    if cls._usesGroups(item.klass, depth - 1): return True
        return False

    # ================================================================
    def _startBlock(self, title):
        """Start a block of rows: a group (title, from group metadata: a rounded box around its rows with the title at its top),
        or rows outside any group (title None, or an empty one: group="" ends a group). Rows go in its form from now on."""
        if title:
            block = QFrame()
            block.setObjectName("dialogGroup")
            outer = QVBoxLayout(block)
            outer.setContentsMargins(14, 6, 14, 8)
            outer.setSpacing(2)
            heading = QLabel(str(title))
            heading.setObjectName("groupTitle")
            outer.addWidget(heading)
        else:
            block = QWidget()
            block.setObjectName("dialogBlock")
            outer = QVBoxLayout(block)
            # its labels line up with those in the groups beside it
            outer.setContentsMargins(15, 0, 15, 0)
        form = self._newFormLayout()
        outer.addLayout(form)
        self._formWidget.layout().addWidget(block)
        self._blocks.append({"widget": block, "form": form, "group": bool(title)})
        self.formLayout = form

    # ================================================================
    def _rowLayout(self, widget, layout):
        """The form holding widget's row: layout, or the block's it went in (a trait with group metadata starts a block of its own,
        so a control's row can be in another form than the one it was asked for in)."""
        forms = [layout] + [block["form"] for block in (getattr(self, "_blocks", None) or [])]
        for form in forms:
            try:
                if form is not None and form.getWidgetPosition(widget)[0] >= 0: return form
            except Exception:
                pass
        return layout

    # ================================================================
    def _compactAllRows(self):
        """Put the controls asked to share rows on their rows (_compactTraitRows), in each block's form."""
        if not self._blocks:
            self._compactTraitRows()
            return
        current = self.formLayout
        try:
            for block in self._blocks:
                self.formLayout = block["form"]
                self._compactTraitRows()
        finally:
            self.formLayout = current

    # ================================================================
    def _arrangeBlocks(self):
        """Set the blocks out: those before the first group across the top (e.g. a settings list's selector), then the rest in
        columns (dialogColumns), in order down each column, each block whole (never split between columns), the columns as
        nearly the same height as they can be. In each column the labels share one width, so its controls line up."""
        if not self._blocks: return
        outer = self._formWidget.layout()
        blocks = [block for block in self._blocks if block["form"].rowCount() > 0]
        for block in self._blocks:
            if block not in blocks: block["widget"].hide()
        firstGroup = next((index for index, block in enumerate(blocks) if block["group"]), len(blocks))
        top, rest = blocks[:firstGroup], blocks[firstGroup:]
        for block in self._blocks: outer.removeWidget(block["widget"])
        for block in top: outer.addWidget(block["widget"])
        heights = [block["widget"].sizeHint().height() for block in rest]
        columns = self._splitColumns(heights, self._columns)
        row = QHBoxLayout()
        row.setSpacing(16)
        start = 0
        for count in columns:
            column = QVBoxLayout()
            column.setSpacing(8)
            members = rest[start:start + count]
            for block in members: column.addWidget(block["widget"])
            column.addStretch(1)
            row.addLayout(column, 1)
            self._alignLabels([block["form"] for block in members])
            start += count
        outer.addLayout(row)
        self._alignLabels([block["form"] for block in top])
        outer.addStretch(1)
        # the width the dialog opens at (_fitDialogToContents): every column as wide as the widest one needs to keep its
        # rows on one line (the columns share the width equally); narrower, the rows wrap
        widest = max([self._oneLineWidth(block) for block in rest] or [0])
        margins = outer.contentsMargins()
        self._preferredFormWidth = margins.left() + margins.right() + len(columns) * widest + max(0, len(columns) - 1) * row.spacing()
        self.formLayout = (top or rest or self._blocks)[-1]["form"]

    # ================================================================
    @staticmethod
    def _oneLineWidth(block):
        """How wide a block must be for each of its rows to fit on one line (a row of several controls not wrapping)."""
        form = block["form"]
        labelWidth, fieldWidth = 0, 0
        for row in range(form.rowCount()):
            label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            field = form.itemAt(row, QFormLayout.ItemRole.FieldRole) or form.itemAt(row, QFormLayout.ItemRole.SpanningRole)
            if label is not None and label.widget() is not None and not label.widget().isHidden():
                labelWidth = max(labelWidth, label.widget().minimumWidth(), label.widget().sizeHint().width())
            widget = field.widget() if field is not None else None
            if widget is None or widget.isHidden(): continue
            flow = widget.layout()
            width = flow.lineWidth() if isinstance(flow, _pglTraitFlowLayout) else widget.sizeHint().width()
            fieldWidth = max(fieldWidth, width)
        margins = block["widget"].layout().contentsMargins()
        # a few pixels to spare: the form's own rounding can leave a row a pixel or two short, and it would wrap
        return margins.left() + margins.right() + labelWidth + form.horizontalSpacing() + fieldWidth + 8

    # ================================================================
    @staticmethod
    def _splitColumns(heights, columns):
        """How many blocks (heights, in order) go in each of up to columns columns, so that the tallest column is as short as
        it can be (blocks stay in order and whole)."""
        count = len(heights)
        columns = max(1, min(columns, count))
        if columns == 1: return [count]
        best = None
        # every way of cutting the blocks into that many runs: few blocks, so all of them are tried
        from itertools import combinations
        for cuts in combinations(range(1, count), columns - 1):
            edges = (0,) + cuts + (count,)
            tallest = max(sum(heights[edges[i]:edges[i + 1]]) for i in range(columns))
            if best is None or tallest < best[0]: best = (tallest, [edges[i + 1] - edges[i] for i in range(columns)])
        return best[1]

    # ================================================================
    @staticmethod
    def _alignLabels(forms):
        """Give the labels of these forms (one column) one width, the widest's."""
        labels = []
        for form in forms:
            for row in range(form.rowCount()):
                item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
                if item is not None and item.widget() is not None: labels.append(item.widget())
        if not labels: return
        width = max(label.sizeHint().width() for label in labels)
        for label in labels: label.setMinimumWidth(width)

    #########################################
    # Helpers
    #########################################
    def _register(self, traitName, trait, widget, setter, layout=None, settingsKey=None, fullWidth=False):
        # fullWidth: no label; the widget spans the label and field columns. A trait asks
        # for it with fullWidth=True metadata (e.g. a dropdown shown like the action buttons)
        # group: this trait starts a group (a block of its own, see _startBlock); "" ends one
        blocks = getattr(self, "_blocks", None) or []
        if blocks and trait is not None and trait.metadata.get("group") is not None:
            self._startBlock(trait.metadata["group"])
        # in blocks, a row asked for in one of the blocks' forms (e.g. a settings list's, for its rows) goes in the current block
        if layout is None or any(layout is block["form"] for block in blocks):
            layout = self.formLayout
        if trait is not None and trait.metadata.get("fullWidth", False): fullWidth = True

        traitLabel = traitName
        if trait is not None and "traitDisplayName" in trait.metadata:
            traitLabel = trait.metadata["traitDisplayName"]

        label = None
        if not fullWidth:
            # an action button in the field column (fieldWidth) has its name on it, and nothing to its left
            label = QLabel("" if trait is not None and trait.metadata.get("isButton") else traitLabel)
            label.setObjectName("traitLabel")
            label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if trait is not None:
                label.setToolTip(self._helpText(traitName, trait))

        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        widget.setMinimumHeight(30)
        # full width controls match the action buttons: their height, and their font
        # (fullWidth property in the stylesheet)
        if fullWidth:
            widget.setMinimumHeight(self.fullWidthHeight)
            widget.setProperty("fullWidth", True)
            # a combo box sized to its contents does not grow with the row
            if isinstance(widget, QComboBox): widget.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)

        if settingsKey is None:
            settingsKey = ("root",)

        self.traitWidgets.setdefault(settingsKey, {})
        self.traitWidgets[settingsKey][traitName] = {
            "widget": widget,
            "row": widget,
            "label": label,
            "setter": setter,
            "layout": layout,
            "trait": trait,
            "traitName": traitName,
            "settingsKey": settingsKey,
        }

        # section: a titled header above the first trait of a section (see _addSectionHeader)
        sectionHeader = None
        if trait is not None and trait.metadata.get("section") is not None:
            sectionHeader = self._addSectionHeader(trait.metadata["section"], layout)
            self.traitWidgets[settingsKey][traitName]["sectionHeader"] = sectionHeader

        if fullWidth: layout.addRow(widget)
        else: layout.addRow(label, widget)

        # initialFocus: this control gets the keyboard focus when the dialog opens
        if trait is not None and trait.metadata.get("initialFocus", False): self._initialFocusWidget = widget

        # Keep hidden controls registered for later visibility changes.
        if trait is not None and not trait.metadata.get("visible", True):
            layout.setRowVisible(widget, False)
            if sectionHeader is not None: layout.setRowVisible(sectionHeader, False)

        if trait is not None:
            widget.setEnabled(bool(trait.metadata.get("enabled", True)))

    # ================================================================
    def _addSectionHeader(self, title, layout):
        """
        Add a section header row: the title, small and uppercase, and a thin line across
        the rest of the row, with space above it (none at the top of the dialog). An
        empty title adds only the space, e.g. to set a control apart from the section
        above it. Returns the header widget.
        """
        header = QWidget()
        header.setObjectName("sectionHeader")
        headerLayout = QHBoxLayout(header)
        # space above, unless this is the first row shown
        isFirst = not any(layout.isRowVisible(row) for row in range(layout.rowCount()))
        headerLayout.setContentsMargins(0, 0 if isFirst else 12, 0, 2)
        headerLayout.setSpacing(8)
        if title:
            label = QLabel(str(title).upper())
            label.setObjectName("sectionTitle")
            headerLayout.addWidget(label)
            line = QFrame()
            line.setObjectName("sectionLine")
            line.setFixedHeight(1)
            line.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            headerLayout.addWidget(line, 1, Qt.AlignVCenter)
        header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout.addRow(header)
        return header

    def addButtonRow(self, name, buttons, displayName=None, layout=None, settingsKey=None):
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        for b in buttons:
            h.addWidget(b)

        # fake a trait just to carry a display label, or pass None and rely on `name`
        self._register(displayName or name, None, row, lambda v: None, layout, settingsKey)
        
    def _commit(self, settingsObject, traitName, value):
        """Push a widget change into the settings copy, and show what it changed in the object's other traits (e.g.
        defaults its observers fill in when a choice changes)."""
        try: traits = settingsObject.traits()
        except Exception: traits = {}
        def nameOf(shownName, trait):
            # property="other": that trait is shown and edited instead (only another trait: a Python property may load data when read)
            other = trait.metadata.get("property") if trait is not None else None
            return other if other in traits else shownName
        others = [entry for entries in self.traitWidgets.values() for entry in entries.values()
                  if entry.get("owner") is settingsObject and entry["traitName"] != traitName and callable(entry.get("setter")) and entry["traitName"] in traits]
        def readOf(entry): return copy.copy(getattr(settingsObject, nameOf(entry["traitName"], entry.get("trait"))))
        before = {}
        for entry in others:
            try: before[id(entry)] = readOf(entry)
            except Exception: pass
        try:
            setattr(settingsObject, nameOf(traitName, traits.get(traitName)), value)
            # editFunction="method": called with the value after an edit made here, and only then (not as settings are loaded, copied
            # or saved, which set traits too), e.g. a check that a tick box's choice can work, which may put it back
            editFunction = traits[traitName].metadata.get("editFunction") if traitName in traits else None
            if editFunction: getattr(settingsObject, editFunction)(value)

        except Exception as error:
            # Keep the dialog alive on a bad value.
            print(f"(pglTraitsDialog:_commit) Could not set {traitName}: {error}")

        finally:
            for entry in others:
                if id(entry) not in before: continue
                try:
                    after = readOf(entry)
                    if bool(after == before[id(entry)]): continue
                except Exception:
                    continue
                previousUpdating = self._updatingWidget
                self._updatingWidget = True
                try: entry["setter"](after)
                except Exception: pass
                finally: self._updatingWidget = previousUpdating
            # the edited trait itself, when an observer changed it (e.g. a check that unticks the box it was ticked in, or puts a choice
            # back): shown once the widget's own signal is done, as a widget changed inside its own signal (a click's) can lose track of
            # its state (a QCheckBox then thinks it is still ticked, and the next click does not report a change)
            for entries in self.traitWidgets.values():
                for entry in entries.values():
                    if entry.get("owner") is not settingsObject or entry["traitName"] != traitName or not callable(entry.get("setter")): continue
                    try:
                        if bool(getattr(settingsObject, nameOf(traitName, entry.get("trait"))) == value): continue
                    except Exception:
                        continue

                    def showOwn(entry=entry):
                        # its value then (it may have changed again since)
                        try: after = getattr(settingsObject, nameOf(traitName, entry.get("trait")))
                        except Exception: return
                        previousUpdating = self._updatingWidget
                        self._updatingWidget = True
                        try: entry["setter"](after)
                        except Exception: pass
                        finally: self._updatingWidget = previousUpdating
                    QTimer.singleShot(0, self, showOwn)
            # Checkbox changes immediately update dependent fields.
            self._refreshContingencies()

    def _onOk(self):
        """Validate edits, reset invalid values to defaults, and accept."""
        # text fields with a pattern must match it before the dialog closes
        import re
        for field in self._patternFields:
            edit = field["edit"]
            if not edit.isVisibleTo(self) or not edit.isEnabled(): continue
            # a field's own check (e.g. a list of numbers the trait takes, _addTextList), else its pattern
            if (not field["check"]()) if field.get("check") else re.fullmatch(field["pattern"], edit.text()) is None:
                _pglSetStyleProperty(edit, "invalid", True)
                edit.setFocus()
                QToolTip.showText(edit.mapToGlobal(QPoint(0, edit.height())), f"Enter {field['hint'] or 'text matching ' + field['pattern']}", edit)
                return
        validator = getattr(self.settings, "validateSettings", None)
        if callable(validator): validator()

        # a live dialog (pglDialogs.liveDialog) stays open: its caller acts on the button pressed, and the dialog shows what it gives back
        if self.liveHandler is not None:
            self._sendToLiveHandler()
            return
        self.accepted_ = True
        self.accept()
        
    def _onCancel(self):
        self.accepted_ = False
        self.reject()

    # ================================================================
    def reject(self):
        """Close (Cancel, Close, Escape or the window's close box), except while a live dialog's caller is acting on a button (it answers first)."""
        if self._liveWaiting: return
        super().reject()

    ################################################################
    # Live dialog (pglDialogs.liveDialog): open until Close
    ################################################################
    def _sendToLiveHandler(self):
        """
        Give the settings, with the button pressed, to the live dialog's caller (liveHandler(settings)), graying the dialog (with a wait
        cursor) until it answers with liveReply: the settings to show next, or None to close. Once the click has been drawn.
        """
        self._liveWaiting = True
        self.setEnabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        # =====================================================================
        def send():
            try: self.liveHandler(self.settings)
            except Exception as error:
                pglMessages.warning(f"The dialog could not pass on the button pressed: {pglMessages.formatError(error)}")
                self.liveReply(None)
        QTimer.singleShot(0, self, send)

    # ================================================================
    def liveReply(self, settings):
        """The live dialog's caller has acted on the button pressed: show settings (the values it gives next), or close (None)."""
        if not self._liveWaiting: return
        self._liveWaiting = False
        QApplication.restoreOverrideCursor()
        self.setEnabled(True)
        if settings is None:
            self.accepted_ = False
            self.reject()
            return
        self.showSettings(settings)
        # back in front of any window the caller opened meanwhile (e.g. another dialog, or an experiment's log)
        self.raiseAndActivate()

    # ================================================================
    def showSettings(self, settings):
        """
        Show the values of settings (of the dialog's class) in its controls, as the settings the dialog edits: a live dialog shows
        what its caller gives back. Dropdowns list their choices again, rows are shown or grayed as their conditions now say, and
        button checks and status boxes run again.
        """
        entries = self.traitWidgets.get(("root",), {})
        previous = self._updatingWidget
        self._updatingWidget = True
        try:
            for name in settings.trait_names():
                if name.startswith("_") or not self.settings.has_trait(name): continue
                try:
                    value = copy.deepcopy(getattr(settings, name))
                    setattr(self.settings, name, value)
                except Exception as error:
                    pglMessages.warning(f"The dialog could not show {name}: {pglMessages.formatError(error)}", level=1)
                    continue
                entry = entries.get(name)
                if entry is not None and callable(entry.get("setter")):
                    try: entry["setter"](value)
                    except Exception as error: pglMessages.warning(f"The dialog could not show {name}: {pglMessages.formatError(error)}", level=1)
        finally: self._updatingWidget = previous
        # every dropdown with choicesOn lists its choices again (its choices may have changed with traits it does not name)
        for field in getattr(self, "_choiceFields", []): field["key"] = None
        self._refreshContingencies()
        for entry in self._checkButtons: self._runButtonCheck(entry)
        for entry in self._statusBoxes: self._runStatusBox(entry)

    #########################################
    # Style
    #########################################
    @staticmethod
    def _darkPalette():
        """The dialog's palette: white text on dark gray (what its style sheet does not color itself follows it)."""
        from PySide6.QtGui import QPalette
        palette = QPalette()
        for role, color in ((QPalette.Window, "#1e1f22"), (QPalette.WindowText, "#ffffff"), (QPalette.Base, "#2b2d31"), (QPalette.AlternateBase, "#26282c"),
                            (QPalette.Text, "#eaecef"), (QPalette.Button, "#34373c"), (QPalette.ButtonText, "#eaecef"), (QPalette.BrightText, "#ffffff"),
                            (QPalette.Highlight, "#3d6fd1"), (QPalette.HighlightedText, "#ffffff"), (QPalette.PlaceholderText, "#8a8f98"),
                            (QPalette.ToolTipBase, "#f5f5f7"), (QPalette.ToolTipText, "#1d1d1f"), (QPalette.Link, "#6aa0ff")):
            palette.setColor(role, QColor(color))
        for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
            palette.setColor(QPalette.Disabled, role, QColor("#9aa0a6"))
        return palette

    # =====================================================================
    @staticmethod
    def _darkStyle():
        return _pglTextSizes("""
        QDialog {
            background-color: #1e1f22;
        }

        QToolTip {
            background-color: #f5f5f7;
            color: #1d1d1f;
            border: 1px solid #b8bcc4;
            padding: 6px;
            font-size: 15px;
        }

        #buttonBar {
            background-color: #26282c;
            border-top: 1px solid #3a3d42;
        }

        QLabel {
            color: #d6d9de;
            font-size: 13px;
        }
        #traitLabel, #rowInternalLabel {
            color: #ffffff;
            font-weight: 600;
        }
        #traitLabel:disabled, #rowInternalLabel:disabled { color: #c4c8ce; }
        /* the form: dark whatever the system's appearance, so its white text reads */
        QWidget#traitForm { background-color: #1e1f22; }

        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
            background-color: #2b2d31;
            color: #eaecef;
            border: 1px solid #3a3d42;
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 13px;
            selection-background-color: #3d6fd1;
        }
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
            border: 1px solid #4a8cff;
            background-color: #303338;
        }
        QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
        QComboBox:disabled  {
            color: #9aa0a6;
            background-color: #232427;
        }
        QSpinBox::up-button, QDoubleSpinBox::up-button {
            subcontrol-origin: border;
            subcontrol-position: top right;
            width: 24px;
            border-left: 1px solid #3a3d42;
            border-top-right-radius: 6px;
            background-color: #34373c;
        }
        QSpinBox::down-button, QDoubleSpinBox::down-button {
            subcontrol-origin: border;
            subcontrol-position: bottom right;
            width: 24px;
            border-left: 1px solid #3a3d42;
            border-bottom-right-radius: 6px;
            background-color: #34373c;
        }
        QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
        QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
            background-color: #4a8cff;
        }
        /* Combo box */
        QComboBox::drop-down {
            subcontrol-origin: padding;
            subcontrol-position: center right;
            width: 26px;
            border-left: 0px solid #3a3d42;
        }
        QComboBox::down-arrow {
            width: 0px; height: 0px;
            image: none;
            border-left: 0px solid transparent;
            border-right: 0px solid transparent;
            border-top: 0px solid #d6d9de;
        }
        QComboBox QAbstractItemView {
            background-color: #2b2d31;
            color: #eaecef;
            border: 1px solid #3a3d42;
            border-radius: 6px;
            padding: 4px;
            outline: none;
            selection-background-color: #3d6fd1;
            selection-color: #ffffff;
        }
        QComboBox QAbstractItemView::item {
            min-height: 26px;
            padding: 2px 8px;
        }

        QComboBox#settingsSelector {
            background-color: #263b4d;
            color: #ffffff;
            font-weight: bold;
            border: 2px solid #4fa3d1;
            border-radius: 4px;
            padding: 4px 8px;
        }

        QComboBox#settingsSelector:hover {
            border: 2px solid #88c0d0;
            background-color: #434c5e;
        }

        QComboBox#settingsSelector:focus {
            border: 2px solid #8fbcbb;
        }
        
        /* Checkboxes */
        QCheckBox {
            color: #d6d9de;
            spacing: 8px;
            font-size: 13px;
        }
        QCheckBox::indicator {
            width: 18px; height: 18px;
            border: 1px solid #3a3d42;
            border-radius: 4px;
            background-color: #2b2d31;
        }
        QCheckBox::indicator:checked {
            background-color: #4a8cff;
            border: 1px solid #4a8cff;
        }
        /* disabled: grayed, checked or not, so a check that does nothing does not look on */
        QCheckBox:disabled { color: #9aa0a6; }
        QCheckBox::indicator:disabled {
            background-color: #232427;
            border: 1px solid #34373c;
        }
        QCheckBox::indicator:checked:disabled {
            background-color: #4a4d53;
            border: 1px solid #4a4d53;
        }

        /* Sliders */
        QSlider::groove:horizontal {
            height: 6px;
            background: #3a3d42;
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #4a8cff;
            width: 18px;
            height: 18px;
            margin: -7px 0;
            border-radius: 9px;
        }
        QSlider::handle:horizontal:hover {
            background: #6aa0ff;
        }
        QSlider::sub-page:horizontal {
            background: #3d6fd1;
            border-radius: 3px;
        }

        /* Scroll area */
        QScrollArea { background-color: #1e1f22; border: none; }
        QScrollBar:vertical {
            background: #1e1f22; width: 12px; margin: 0;
        }
        QScrollBar::handle:vertical {
            background: #3a3d42; border-radius: 6px; min-height: 30px;
        }
        QScrollBar::handle:vertical:hover { background: #4a4d53; }
        QScrollBar::add-line, QScrollBar::sub-line { height: 0; }

        /* Buttons */
        QPushButton {
            background-color: #34373c;
            color: #eaecef;
            border: 1px solid #3a3d42;
            border-radius: 6px;
            padding: 7px 20px;
            font-size: 13px;
            min-width: 84px;
        }
        QPushButton:hover { background-color: #3f4247; }
        QPushButton:default {
            background-color: #4a8cff;
            border: 1px solid #4a8cff;
            color: #ffffff;
        }
        QPushButton:default:hover { background-color: #5a97ff; }

        /* Plot view buttons: the view shown is highlighted */
        QPushButton#plotViewButton { min-width: 0px; padding: 5px 14px; }
        QPushButton#plotViewButton:checked {
            background-color: #4a8cff;
            border: 1px solid #4a8cff;
            color: #ffffff;
        }

        /* Full width action buttons (isButton=True traits) */
        QPushButton#actionButton { font-size: 15px; padding: 9px 20px; }
        /* Other full width controls (fullWidth=True traits) match them */
        QComboBox[fullWidth="true"] { font-size: 15px; }
        QPushButton#runButton {
            background-color: #2e9d4f;
            border: 1px solid #2e9d4f;
            color: #ffffff;
            font-size: 20px;
            font-weight: bold;
        }
        QPushButton#runButton:hover { background-color: #37b45c; }
        /* a disabled run button is gray like other disabled buttons */
        QPushButton#runButton:disabled {
            background-color: #2a2c30;
            border: 1px solid #2f3136;
            color: #6b6e73;
            font-weight: normal;
        }
        /* a button whose value is still to be set (valueTrait) is highlighted like run */
        QPushButton[needsValue="true"] {
            background-color: #2e9d4f;
            border: 1px solid #2e9d4f;
            color: #ffffff;
        }
        QPushButton[needsValue="true"]:hover { background-color: #37b45c; }
        /* a button colored by its state (stateFunction): muted, so it does not look like run */
        QPushButton[buttonState="good"] { background-color: #2b4433; border: 1px solid #3d6447; color: #cfe6d4; }
        QPushButton[buttonState="good"]:hover { background-color: #335040; }
        QPushButton[buttonState="partial"] { background-color: #463f26; border: 1px solid #685c33; color: #ebe0b6; }
        QPushButton[buttonState="partial"]:hover { background-color: #52492c; }
        QPushButton[buttonState="none"] { background-color: #2c2e32; border: 1px solid #383b40; color: #8d9198; }
        QPushButton[buttonState="none"]:hover { background-color: #34373c; }
        /* section headers (section metadata) */
        QLabel#sectionTitle {
            color: #6b7078;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 1px;
        }
        QFrame#sectionLine { background-color: #c8cacd; border: none; }
        /* groups (group metadata): a rounded box, a little lighter than the dialog, with its name at the top */
        QFrame#dialogGroup { background-color: #25272b; border: 1px solid #383b40; border-radius: 8px; }
        QLabel#groupTitle { color: #8b9099; font-size: 11px; font-weight: 700; letter-spacing: 1px; background: transparent; }
        /* text that does not match its pattern yet */
        QLineEdit[invalid="true"] { border: 1px solid #e5534b; }

        /* Spin box adjustment buttons */
        QPushButton#halfSizeButton {
            min-width: 36px;
            padding: 7px 20px;
        }
        QPushButton:disabled {
            background-color: #2a2c30;
            color: #9aa0a6;
            border: 1px solid #2f3136;
        }
        
        /* Multi Select Rows */
        QScrollArea#multiSelect {
            border: 1px solid #d0d0d0;
            border-radius: 8px;
            background: white;            
        }

        QWidget#multiSelectRow {
            border-radius: 4px;
            background-color: #1e1f22;
        }
        QWidget#multiSelectRow:hover {
           background-color: #292b2f;
        }
        QWidget#multiSelectRow[focused="true"] {
            background-color: #3a5f8f;
        }
        QWidget#multiSelectRow[focused="true"]:hover {
            background-color: #4a6fa0;
        }        """)
    # ================================================================
    def _noneSpin(self, spin, trait, cast):
        """A number field for a trait that allows None: None is the spin box's lowest value, shown as "None" (or the
        trait's noneText metadata, e.g. noneText="No timeout"), one step below the trait's minimum, so stepping down
        past the minimum reaches it. With no minimum it is the box's lowest value; typing None chooses it.

        Call after setting the box's range and step. Returns (toSpin, fromSpin): the setting as the box's value, and
        the box's value as the setting. Without allow_none they are plain conversions (cast).
        """
        if not getattr(trait, "allow_none", False): return cast, cast
        if trait.min is not None: spin.setMinimum(trait.min - spin.singleStep())
        spin.setSpecialValueText(str(trait.metadata.get("noneText", "None")))
        noneValue = spin.minimum()

        # Clearing the text chooses None. Qt would put the last number back when editing ends (blank text is not a
        # number), so note a cleared box as it is typed into and set None once editing ends (Return or leaving it).
        cleared = {"value": False}
        spin.lineEdit().textEdited.connect(lambda text: cleared.update(value=not text.strip()))
        def onEditingFinished():
            if not cleared["value"]: return
            cleared["value"] = False
            spin.setValue(noneValue)
        spin.editingFinished.connect(onEditingFinished)
        return (lambda value: noneValue if value is None else cast(value)), (lambda value: None if value <= noneValue else cast(value))

    # =====================================================================
    def _hideSpinArrows(self, spin):
        """Hide a spin box's arrow buttons while keeping its text area visible.

        With a style sheet, Qt 6.12 shrinks the text area of a NoButtons spin
        box to 1 pixel, so the value looks blank. Keep the arrows but give them
        no width or image instead; this renders the same on Qt 6.11 and 6.12.
        """
        spin.setButtonSymbols(QAbstractSpinBox.UpDownArrows)
        spin.setStyleSheet(
            "QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { width: 0px; border: none; background: transparent; }"
            "QAbstractSpinBox::up-arrow, QAbstractSpinBox::down-arrow { width: 0px; height: 0px; image: none; }"
        )

    # ================================================================
    def _wrapSpinSingleStep(self, spin):
        """Wrap a spinbox with a large - on the left and + on the right."""
        self._hideSpinArrows(spin)
        spin.setAlignment(Qt.AlignCenter)          # center the number between buttons

        minus = QPushButton("\u2212")              # real minus sign −
        plus  = QPushButton("+")
        for b in (minus, plus):
            b.setObjectName("stepButton")
            b.setFixedSize(40, 32)                 # large, square-ish
            b.setAutoRepeat(True)                  # hold to keep stepping
            b.setAutoRepeatDelay(300)
            b.setAutoRepeatInterval(60)

        minus.clicked.connect(spin.stepDown)
        plus.clicked.connect(spin.stepUp)

        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        h.addWidget(minus)                         # left
        h.addWidget(spin, 1)                       # middle, expands
        h.addWidget(plus)                          # right
        return row
    
    def _wrapSpinDoubleStep(self, spin, bigStep=None):
        self._hideSpinArrows(spin)
        if bigStep is None:
            bigStep = spin.singleStep() * 10

        minusBig = QPushButton("--")
        minus = QPushButton("-")
        plus = QPushButton("+")
        plusBig = QPushButton("++")
        
        minusBig.setObjectName("halfSizeButton")
        plusBig.setObjectName("halfSizeButton")
        minus.setObjectName("halfSizeButton")
        plus.setObjectName("halfSizeButton")

        # get natural size of a normal button
        normalWidth = minus.sizeHint().width()
        smallWidth = normalWidth // 2

        for button in (minusBig, minus, plus, plusBig):
            button.setFixedWidth(smallWidth)

        minus.clicked.connect(lambda: spin.setValue(spin.value() - spin.singleStep()))
        minusBig.clicked.connect(lambda: spin.setValue(spin.value() - bigStep))
        plus.clicked.connect(lambda: spin.setValue(spin.value() + spin.singleStep()))
        plusBig.clicked.connect(lambda: spin.setValue(spin.value() + bigStep))

        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)

        h.addWidget(minusBig)
        h.addWidget(minus)
        h.addWidget(spin, 1)
        h.addWidget(plus)
        h.addWidget(plusBig)

        return row

    def raiseAndActivate(self):
        self.show()
        self.raise_()
        self.activateWindow()

    # ================================================================
    def showEvent(self, event):
        """
        When the dialog opens, give the keyboard focus to the control with
        initialFocus=True metadata (its text selected, so typing replaces it)
        """
        super().showEvent(event)
        if self._initialFocusWidget is not None: QTimer.singleShot(0, self._focusInitialWidget)

    # ================================================================
    def _focusInitialWidget(self):
        """Focus the initialFocus control, activating the window so it gets the keys"""
        widget = self._initialFocusWidget
        if widget is None or not widget.isVisible(): return
        # a composite control (e.g. a path with a Browse button) focuses its text field
        edit = widget if isinstance(widget, QLineEdit) else widget.findChild(QLineEdit)
        self.raise_()
        self.activateWindow()
        (edit or widget).setFocus(Qt.OtherFocusReason)
        if edit is None: return
        # start text (startText metadata) is typed after; a value is selected, so typing replaces it
        if edit.property("startText") and edit.text() == edit.property("startText"): edit.end(False)
        else: edit.selectAll()


    ################################################################
    # Show each settings list's selection again
    ################################################################
    def _reshowSelections(self):
        """Show the selected settings' values again, after a button callback changed them
        (e.g. reloaded their displays from disk after they were edited in their own dialog).
        Nested lists (a settings' displays) follow their settings, which come first. A list
        of the dialog's own settings the callback replaced (e.g. presets reloaded from disk)
        is shown as it is now."""
        rootName = type(self.settings).__name__
        for state in list(self._selectedSettings.values()):
            key = state.get("key") or ()
            if len(key) == 2 and key[0] == rootName and self.settings.has_trait(key[1]) and state.get("retargetList") is not None:
                current = getattr(self.settings, key[1])
                if current and current is not state.get("list"):
                    state["retargetList"](current)
                    continue
            showSelection = state.get("showSelection")
            if showSelection is not None and state.get("list"): showSelection(0)

    ################################################################
    # Enable the buttons at the bottom left that have a check
    ################################################################
    def _refreshCustomButtons(self):
        """Enable each button of settings.buttons that names a check (a method of the settings returning
        whether it is enabled, or (enabled, tooltip)) as its check says now; a failed check leaves it enabled."""
        for entry in getattr(self, "_customButtonChecks", []):
            button = entry["button"]
            try:
                result = getattr(self.settings, entry["checkName"])()
            except Exception as error:
                result = (True, f"Could not check whether this applies: {type(error).__name__}: {error}")
            enabled, tooltip = (tuple(result) + ("",))[:2] if isinstance(result, (tuple, list)) else (bool(result), "")
            button.setEnabled(bool(enabled))
            button.setToolTip(str(tooltip or ""))

    ################################################################
    # Refresh Boolean-dependent fields
    ################################################################
    def _refreshContingencies(self):
        """
        Apply contingentOn metadata to registered fields.

        The controlling trait must be on the same settings object: a Boolean (enabled
        while True), text or a list (enabled while not empty), or a choice (an Enum:
        enabled while it is one of the field's contingentValues).
        Missing or invalid dependencies warn once per object/field and are
        ignored. Explicit enabled=False metadata always takes precedence.
        A dependent settings list also gates the editors for its selected item.
        """
        enabledByWidget = {}
        rowsChanged = False
        for field in self._contingentFields:
            owner = field["owner"]

            # Resolve the actual preset currently displayed by this proxy.
            if isinstance(owner, _RetargetableProxy):
                owner = object.__getattribute__(owner, "_target")

            traitName = field["traitName"]
            trait = owner.traits().get(traitName)
            if trait is None: continue

            # Start from the field's ordinary enabled setting.
            enabled = bool(trait.metadata.get("enabled", True))
            controllerNames = trait.metadata.get("contingentOn")
            hideOn = trait.metadata.get("contingentHide")
            # hidden: a condition that hides the row (contingentHide True: any; a list: those it names) is not met
            hidden = hideOn is True and not enabled
            problem = None

            if controllerNames:
                names = [controllerNames] if isinstance(controllerNames, str) else controllerNames
                values = trait.metadata.get("contingentValues")
                if not isinstance(names, (list, tuple)) or not names or not all(isinstance(name, str) for name in names):
                    problem = "contingentOn must name a Boolean, text, list or choice trait, or be a list of such names."
                else:
                    for controllerName in names:
                        # contingentValues: a list (for a single controller), or {controller name: list}
                        wanted = values.get(controllerName) if isinstance(values, dict) else values
                        met, problem = self._contingencyMet(owner, controllerName, wanted)
                        if problem is not None: break
                        if not met:
                            enabled = False
                            if hideOn is True or (isinstance(hideOn, (list, tuple)) and controllerName in hideOn): hidden = True

            if problem is not None:
                # Ignore the invalid dependency, preserving ordinary behavior.
                warningKey = (id(owner), traitName, problem)

                if warningKey not in self._contingentWarnings:
                    self._contingentWarnings.add(warningKey)
                    settingsName = getattr(owner, "name", type(owner).__name__)
                    pglMessages.warning(
                        f"{settingsName}.{traitName}: {problem} "
                        "Ignoring contingentOn."
                    )

            widget = field["widget"]
            enabledByWidget[widget] = enabledByWidget.get(widget, True) and enabled
            # contingentHide: hidden (with its section header) rather than gray while its condition is not met
            if hideOn and field.get("entry") is not None:
                entry, shown = field["entry"], not hidden
                if self._contingentShown.get(id(entry["widget"]), shown) != shown: rowsChanged = True
                self._contingentShown[id(entry["widget"])] = shown
                entry["layout"].setRowVisible(entry["widget"], shown)
                if entry.get("sectionHeader") is not None: entry["layout"].setRowVisible(entry["sectionHeader"], shown)
            for entry in field["dependentRows"]:
                widget = entry["row"]
                childEnabled = bool(entry["trait"].metadata.get("enabled", True))
                enabledByWidget[widget] = enabledByWidget.get(widget, True) and enabled and childEnabled

        for widget, enabled in enabledByWidget.items():
            widget.setEnabled(enabled)
        # command lines follow their options, and gray them while edited freely
        self._refreshCommandLines(enabledByWidget)

        # buttons that show the value they set follow edits too
        self._refreshValueButtons()
        # and so do the buttons at the bottom left with a check
        self._refreshCustomButtons()
        # buttons that say why they are disabled
        for entry in getattr(self, "_disabledLabelButtons", []):
            entry["button"].setText(entry["label"] if entry["button"].isEnabled() else entry["disabledLabel"])
        # and buttons whose label their settings give (e.g. another profile shown, or another computer)
        self._refreshButtonLabels()
        # dropdowns whose choices depend on what changed (choicesOn)
        for field in getattr(self, "_choiceFields", []): field["refill"]()
        # gray hints that depend on what changed
        self._refreshPlaceholders()
        # rows shown or hidden (e.g. another Runs on): fit the dialog's height to them, once the layout has them
        if rowsChanged and self.isVisible(): QTimer.singleShot(0, self._fitDialogToContents)

    # ================================================================
    @staticmethod
    def _contingencyMet(owner, controllerName, wanted):
        """(met, problem) for one contingentOn condition: controllerName's value is one of wanted (a list), or, with wanted None, a
        Boolean is True or text or a list is not empty (a choice, an Enum, needs wanted). problem: why the condition cannot be read."""
        controller = owner.traits().get(controllerName)
        if controller is None: return True, f"controlling trait '{controllerName}' does not exist."
        value = getattr(owner, controllerName)
        if wanted is not None and isinstance(controller, (Bool, Unicode, List, Enum)): return value in wanted, None
        if isinstance(controller, Bool): return bool(value), None
        # text or a list: met once it is not empty
        if isinstance(controller, (Unicode, List)): return len(value or "") > 0, None
        return True, f"controlling trait '{controllerName}' is not Boolean, text, a list or a choice (Enum, with contingentValues)."

    ################################################################
    # Compact rows explicitly started by existing layout metadata
    ################################################################
    def _compactTraitRows(self):
        """
        Leave ordinary controls on separate rows by default.

        Explicit group starters:
            rowLabel on a Boolean:
                Start a consolidated row containing this Boolean and
                subsequent consecutive Booleans in the same settings scope.

            inlineContingent=True on a plain text field:
                Pair it with its immediately following controlling Boolean.
                Subsequent consecutive Booleans may join the row.

            sameRow=True on a text field (also one with an action button,
            hasSetButton), number, dropdown or Boolean:
                Put the control on the previous control's row, which can be an
                ordinary row, a Boolean row or an inline pair. Text fields,
                numbers and dropdowns show their traitDisplayName (or name)
                to their left. The first control is also labeled when the row
                has its own rowLabel. An inlineContingent text field with
                sameRow joins together with its controlling Boolean.

        Group boundaries:
            A control that is not a Boolean and has no sameRow (Booleans
            join only rows started by rowLabel or an inline pair), a
            different settings scope, another explicit rowLabel,
            rowBreakBefore, or rowBreakAfter.

        Reuses existing controls, setters, and contingency registrations.
        No consolidate metadata is used.
        """
        form = self.formLayout

        # Match actual form rows to their existing registrations.
        entriesByWidget = {}
        for fields in self.traitWidgets.values():
            for entry in fields.values():
                if entry["layout"] is form:
                    entriesByWidget[id(entry["widget"])] = entry

        rows = []
        for rowIndex in range(form.rowCount()):
            fieldItem = form.itemAt(rowIndex, QFormLayout.ItemRole.FieldRole)
            widget = fieldItem.widget() if fieldItem is not None else None
            rows.append(
                entriesByWidget.get(id(widget))
                if widget is not None else None
            )

        def metadata(entry):
            trait = entry.get("trait") if entry else None
            return trait.metadata if trait is not None else {}

        def visible(entry):
            return entry is not None and bool(metadata(entry).get("visible", True))

        def boolean(entry):
            return visible(entry) and isinstance(entry.get("trait"), Bool)

        def sameScope(left, right):
            return (
                left is not None and right is not None
                and left["settingsKey"] == right["settingsKey"]
            )

        def sameRow(entry):
            return visible(entry) and bool(metadata(entry).get("sameRow", False))

        def inlineKind(entry):
            """How a control appears in a shared row, or None if it cannot share one."""
            trait, widget = entry.get("trait"), entry["widget"]
            # full width controls (action buttons, fullWidth=True) span the whole row
            if metadata(entry).get("fullWidth", False) or metadata(entry).get("isButton", False): return None
            if isinstance(trait, Bool): return "checkbox" if isinstance(widget, QCheckBox) else None
            # settings lists add dependent rows; paths and set buttons are composite editors
            if isinstance(trait, List) and "settingsListKey" in trait.metadata: return None
            # a text field with its action button (e.g. a password and Store in keychain) moves as one control
            if isinstance(trait, Unicode) and trait.metadata.get("hasSetButton", False) and not trait.metadata.get("isPath", False): return "labeled"
            if isinstance(trait, Unicode): return "labeled" if isinstance(widget, QLineEdit) else None
            # Floats with finite bounds use a slider and need the full row width
            if isinstance(trait, Float) and trait.min is not None and trait.max is not None and math.isfinite(trait.min) and math.isfinite(trait.max): return None
            if isinstance(trait, (Int, Float)) or isinstance(widget, QComboBox): return "labeled"
            return None

        warned = set()
        def warnOnce(entry, message):
            if entry["traitName"] in warned: return
            warned.add(entry["traitName"])
            pglMessages.warning(f"{entry['traitName']}: {message} Keeping ordinary layout.", level=1)

        # The unit (one control, or an inline text field and its controlling
        # Boolean) that starts at each row, or None if it cannot share a row.
        units = []
        for index, entry in enumerate(rows):
            unit = None
            if visible(entry):
                entryMetadata = metadata(entry)
                inlineText = isinstance(entry.get("trait"), Unicode) and isinstance(entry["widget"], QLineEdit) and entryMetadata.get("inlineContingent") is True
                if inlineText:
                    following = rows[index + 1] if index + 1 < len(rows) else None
                    if (
                        boolean(following)
                        and sameScope(entry, following)
                        and following["traitName"] == entryMetadata.get("contingentOn")
                        and not entryMetadata.get("rowBreakAfter", False)
                        and not metadata(following).get("rowBreakBefore", False)
                        and "rowLabel" not in metadata(following)
                    ):
                        unit = {"kind": "pair", "entries": [entry, following]}
                    else:
                        pglMessages.warning(
                            f"{entry['traitName']}: inlineContingent requires an "
                            "immediately following visible controlling Boolean "
                            "without an intervening row break. Keeping ordinary layout."
                        )
                else:
                    kind = inlineKind(entry)
                    if kind is not None: unit = {"kind": kind, "entries": [entry]}
            units.append(unit)

        plans = []
        index = 0

        while index < len(rows):
            first = rows[index]
            unit = units[index]

            # A sameRow control reaching here could not join the row before it.
            if sameRow(first):
                warnOnce(first, "sameRow needs a text field, number, dropdown or Boolean before it in the same section, without a row break, and the control itself must be one of these.")
            if unit is None:
                index += 1
                continue

            firstMetadata = metadata(first)
            # Existing behavior: Booleans join rows started by an inline pair or a rowLabel Boolean
            joinBooleans = unit["kind"] == "pair" or (unit["kind"] == "checkbox" and "rowLabel" in firstMetadata)
            members = [unit]
            hasSameRow = False
            nextIndex = index + len(unit["entries"])

            while nextIndex < len(rows):
                candidate = rows[nextIndex]

                if metadata(members[-1]["entries"][-1]).get("rowBreakAfter", False): break
                if not sameScope(first, candidate): break
                if metadata(candidate).get("rowBreakBefore", False): break
                if "rowLabel" in metadata(candidate): break

                if sameRow(candidate):
                    if units[nextIndex] is None: break
                    candidateUnit = units[nextIndex]
                    hasSameRow = True
                elif joinBooleans and boolean(candidate):
                    candidateUnit = {"kind": "checkbox", "entries": [candidate]}
                else:
                    break

                members.append(candidateUnit)
                nextIndex += len(candidateUnit["entries"])

            # A lone control without an explicit starter keeps its ordinary row.
            if len(members) == 1 and not joinBooleans:
                index += 1
                continue

            plans.append((members, hasSameRow))
            index = nextIndex

        for members, hasSameRow in plans:
            self._makeCompactTraitRow(members, hasSameRow)

    ################################################################
    # Build one grouped row from already-registered controls
    ################################################################
    def _makeCompactTraitRow(self, units, hasSameRow=False):
        """
        Move controls without replacing their signals or backing objects.

        units is a list of {"kind": "checkbox" | "pair" | "labeled", "entries": [...]}.
        Rows with sameRow members use narrower text fields and label each
        text field, number and dropdown after the first, to the left of the
        control; the first is also labeled when the row has its own rowLabel.
        Text fields, numbers and dropdowns stretch to fill each line.
        """
        form = self.formLayout
        entries = [entry for unit in units for entry in unit["entries"]]
        first = entries[0]
        trait = first["trait"]

        firstRow, role = form.getWidgetPosition(first["widget"])
        if firstRow < 0:
            raise RuntimeError("Could not locate a trait row for compact layout")

        # takeRow() removes layout items without deleting their widgets.
        for entry in entries:
            removed = form.takeRow(entry["widget"])
            if removed.fieldItem is None:
                raise RuntimeError(f"Could not remove row for {entry['traitName']}")

            oldLabel = entry.get("label")
            if oldLabel is not None:
                oldLabel.hide()
                oldLabel.deleteLater()

        container = QWidget()
        container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        flow = _pglTraitFlowLayout(container)

        def displayName(entry):
            return str(entry["trait"].metadata.get("traitDisplayName", entry["traitName"]))

        def addCheckbox(entry, layout):
            checkbox = entry["widget"]
            checkbox.setText(displayName(entry))
            checkbox.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
            layout.addWidget(checkbox)

        unitWidgets = []
        labelFirst = hasSameRow and "rowLabel" in trait.metadata
        for unitIndex, unit in enumerate(units):
            if unit["kind"] == "checkbox":
                addCheckbox(unit["entries"][0], flow)
                continue

            # A text field, number or dropdown, with its inline label and/or
            # its controlling Boolean, moves through the row as one item.
            unitWidget = QWidget()
            unitLayout = QHBoxLayout(unitWidget)
            unitLayout.setContentsMargins(0, 0, 0, 0)
            unitLayout.setSpacing(8)

            entry = unit["entries"][0]
            control = entry["widget"]
            # inline label to the left of the control, kept at its natural width
            if hasSameRow and (unitIndex > 0 or labelFirst):
                label = QLabel(displayName(entry))
                label.setToolTip(self._helpText(entry["traitName"], entry["trait"]))
                # match the checkbox descriptions beside it
                label.setStyleSheet("QLabel { color: #ffffff; } QLabel:disabled { color: #9aa0a6; }")
                label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                unitLayout.addWidget(label)
                _pglEnabledMirror(control, label)

            # Minimum widths decide where the row wraps; the flow layout then
            # stretches these units so each line fills the row.
            if isinstance(control, QLineEdit):
                control.setMinimumWidth(80 if hasSameRow else 160)
            elif isinstance(control, QComboBox):
                # drop the full-row minimum width; size to the choices
                control.setMinimumWidth(0)
            elif entry["trait"].metadata.get("hasSetButton", False):
                # a text field and its action button: keep the button's own width
                pass
            else:
                # number editors: narrow the step buttons, which the dialog
                # stylesheet otherwise widens for full rows
                control.setStyleSheet("QPushButton { min-width: 28px; max-width: 28px; padding: 2px 4px; }")
            control.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            unitLayout.addWidget(control, 1)
            unitWidget.setProperty("pglStretch", True)

            if unit["kind"] == "pair":
                addCheckbox(unit["entries"][1], unitLayout)

            flow.addWidget(unitWidget)
            unitWidgets.append((unitWidget, unit["entries"]))

        # Existing naming remains the fallback when no row label is supplied.
        rowLabelText = trait.metadata.get("rowLabel", displayName(first))
        rowLabel = QLabel(str(rowLabelText))
        rowLabel.setObjectName("traitLabel")
        rowLabel.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        rowLabel.setToolTip(self._helpText(first["traitName"], trait))

        form.insertRow(firstRow, rowLabel, container)

        group = _pglCompactTraitGroup(form, container, entries, units=unitWidgets)
        adapter = _pglCompactRowLayout(form, group)

        for entry in entries:
            # "row" remains the individual field. Contingencies must never
            # disable the shared container or the controlling checkbox.
            entry["row"] = entry["widget"]
            entry["label"] = None
            entry["layout"] = adapter
            entry["compactGroup"] = group

        self._compactGroups.append(group)
        group.refresh()
        
    ################################################################
    # Buttons above the plot to switch between views
    ################################################################
    def _setPlotViews(self, views=(), current=None, onChange=None):
        """
        Show a row of buttons above the plot, one per view (e.g. "calibration",
        "gamma 2.2 validation"), with current highlighted. onChange(view) is called
        when one is clicked. The row is hidden with fewer than two views.
        """
        # remove the previous buttons
        while self.plotViewLayout.count():
            widget = self.plotViewLayout.takeAt(0).widget()
            if widget is not None:
                self.plotViewButtons.removeButton(widget)
                widget.hide()
                widget.deleteLater()

        views = list(views)
        self.plotViewBar.setVisible(len(views) > 1)
        if len(views) < 2: return

        # centered row of exclusive, checkable buttons
        self.plotViewLayout.addStretch(1)
        for view in views:
            button = QPushButton(view[:1].upper() + view[1:])
            button.setObjectName("plotViewButton")
            button.setCheckable(True)
            button.setChecked(view == current)
            if onChange is not None: button.clicked.connect(lambda checked=False, view=view: onChange(view))
            self.plotViewButtons.addButton(button)
            self.plotViewLayout.addWidget(button)
        self.plotViewLayout.addStretch(1)

    ################################################################
    # Show all form rows unless limited by the available screen height
    ################################################################
    def _fitDialogToContents(self):
        """
        Fit the dialog to its current form contents and current width.

        No arbitrary height cap. The screen's available geometry limits the
        window, leaving a small margin around its frame.

        Called during initial construction and once after Qt resolves layout.
        Does not repeatedly override subsequent user resizing.
        """
        import math

        formWidget = self._formWidget
        formLayout = formWidget.layout()
        if formLayout is None: return

        # Find this form's scroll area, not a nested multi-select scroll area.
        scroll = formWidget.parentWidget()
        while scroll is not None and not isinstance(scroll, QScrollArea):
            scroll = scroll.parentWidget()
        if scroll is None: return

        mainLayout = self.layout()
        screen = self.screen() or QApplication.primaryScreen()
        if mainLayout is None or screen is None: return

        available = screen.availableGeometry()
        screenMargin = 12

        frameWidth = max(0, self.frameGeometry().width() - self.width())
        frameHeight = max(0, self.frameGeometry().height() - self.height())

        maxClientWidth = max(1, available.width() - 2 * screenMargin - frameWidth)
        maxClientHeight = max(1, available.height() - 2 * screenMargin - frameHeight)

        # Respect the existing/requested width unless it exceeds the screen.
        if self.minimumWidth() > maxClientWidth:
            self.setMinimumWidth(maxClientWidth)
        if self.minimumHeight() > maxClientHeight:
            self.setMinimumHeight(maxClientHeight)

        # Widen, never narrow, so the form's labels and fields fit without a
        # horizontal scrollbar. The current or requested width is a floor.
        # in columns (dialogColumns), wide enough for their rows on one line (_arrangeBlocks), if the screen allows
        contentWidth = max(formWidget.minimumSizeHint().width(), getattr(self, "_preferredFormWidth", 0)) + 2 * scroll.frameWidth()
        targetWidth = min(max(self.width(), contentWidth), maxClientWidth)
        self.resize(targetWidth, min(self.height(), maxClientHeight))

        mainLayout.invalidate()
        mainLayout.activate()

        # Determine the available form width without a vertical scrollbar.
        # If scrolling is needed, remeasure with space reserved for it.
        noScrollWidth = max(
            1,
            scroll.width() - 2 * scroll.frameWidth(),
        )

        def formHeightForWidth(width):
            formLayout.invalidate()
            if formLayout.hasHeightForWidth():
                height = formLayout.totalHeightForWidth(width)
            else:
                height = formLayout.totalSizeHint().height()

            if height < 0:
                height = formLayout.totalSizeHint().height()

            return max(formWidget.minimumHeight(), int(math.ceil(height)))

        # Account for everything outside the form's scroll viewport:
        # button bar, main-layout margins, spacing, and scroll-area frame.
        margins = mainLayout.contentsMargins()
        outsideHeight = margins.top() + margins.bottom()
        visibleItems = []

        for index in range(mainLayout.count()):
            item = mainLayout.itemAt(index)
            if item.isEmpty(): continue
            visibleItems.append(item)

            if item.widget() is not scroll:
                outsideHeight += max(
                    item.sizeHint().height(),
                    item.minimumSize().height(),
                )

        outsideHeight += max(0, len(visibleItems) - 1) * max(0, mainLayout.spacing())
        outsideHeight += 2 * scroll.frameWidth()

        desiredHeight = formHeightForWidth(noScrollWidth) + outsideHeight

        if desiredHeight > maxClientHeight:
            scrollbarWidth = scroll.verticalScrollBar().sizeHint().width()

            # A vertical scrollbar takes width from the form; make room for it.
            targetWidth = min(max(targetWidth, contentWidth + scrollbarWidth), maxClientWidth)
            desiredHeight = (
                formHeightForWidth(max(1, noScrollWidth - scrollbarWidth))
                + outsideHeight
            )

        targetHeight = min(
            maxClientHeight,
            max(self.minimumHeight(), desiredHeight),
        )
        self.resize(targetWidth, targetHeight)
        mainLayout.activate()

        # Keep the resized frame within the available desktop.
        # Center vertically so growing the window does not push its bottom
        # offscreen from the earlier, shorter window position. A dialog put back
        # where it was last moved to (keepPosition) stays there, within the screen.
        frame = self.frameGeometry()
        minX = available.left() + screenMargin
        maxX = available.right() - screenMargin - frame.width() + 1

        x = max(minX, min(frame.left(), maxX))
        if getattr(self, "keepPosition", False):
            y = max(available.top(), min(frame.top(), available.bottom() - frame.height() + 1))
        else:
            y = available.top() + max(0, (available.height() - frame.height()) // 2)
        self.move(x, y)
###########################################################################
# Retractable panes
###########################################################################
class _pglPaneHandle(QSplitterHandle):
    # =====================================================================
    def __init__(self, orientation, splitter):
        super().__init__(orientation, splitter)
        self.tabPressPosition = None

    # =====================================================================
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.splitter().rememberPaneSize()
            if self.tabAt(event.position().toPoint()) is not None:
                self.tabPressPosition = event.globalPosition().toPoint()
        super().mousePressEvent(event)

    # =====================================================================
    def tabAt(self, point):
        """This divider's arrow (its tab, or the one that fills the window with the pane) at point, if one is shown there. Only this
        divider's: each arrow's geometry is in its own divider, and the arrows of a splitter's two dividers sit at the same place in
        each, so another divider's would match a click on this one's (opening the other pane)."""
        return next((tab for tab in self.splitter().tabs() if tab.parentWidget() is self and tab.isVisible() and tab.geometry().contains(point)), None)

    # =====================================================================
    def mouseMoveEvent(self, event):
        if self.tabPressPosition is not None:
            distance = (event.globalPosition().toPoint() - self.tabPressPosition).manhattanLength()
            if distance < QApplication.startDragDistance():
                return
            self.tabPressPosition = None
        super().mouseMoveEvent(event)

    # =====================================================================
    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton and self.tabPressPosition is not None:
            self.tabPressPosition = None
            tab = self.tabAt(event.position().toPoint())
            if tab is not None: tab.click()


class _pglPaneSplitter(QSplitter):
    """A pane at the top or bottom (Qt.Vertical) or right (Qt.Horizontal) of a workspace, with an arrow on the divider
    that collapses and reopens it; drag the divider to resize. A pane that can cover the workspace has a second arrow
    beside it (above it on a vertical divider, to its left on a horizontal one), pointing at the workspace, that opens
    the pane over the whole workspace (fillPane), shown while the pane is open. From either end, collapsed or over the
    whole workspace, the one arrow shown opens the pane halfway; once it is open, the arrows take it to either end.

    bottom puts a Qt.Vertical pane below the workspace instead of above it.
    paneName names the pane in tooltips and saved preferences (default "top", "bottom" or "right").
    workspaceName names what is beside it (e.g. "the sessions"). workspaceCollapsible lets
    the pane be dragged over the whole workspace (default: True for a right or bottom pane).
    """
    # =====================================================================
    def __init__(self, orientation, pane, workspace, initialSize, *, bottom=False, paneName=None, workspaceName="the sessions", workspaceCollapsible=None):
        super().__init__(orientation)
        vertical = orientation == Qt.Vertical
        top = vertical and not bottom
        self.paneIndex = 0 if top else 1
        self.paneName = paneName or ("top" if top else "bottom" if vertical else "right")
        self.workspaceName = workspaceName
        self.openArrow = Qt.DownArrow if top else Qt.UpArrow if vertical else Qt.LeftArrow
        self.closeArrow = Qt.UpArrow if top else Qt.DownArrow if vertical else Qt.RightArrow
        # which way to drag the divider to hide the workspace
        self.hideDirection = "up" if vertical else "left"
        self.savedSize = initialSize

        self.addWidget(pane if top else workspace)
        self.addWidget(workspace if top else pane)
        # fully adjustable: the divider drags to any position, whatever the least size of what each side shows (it is clipped,
        # or wraps, below that); a minimum set this way, only along the divider, replaces the one their layouts would give
        for widget in (pane, workspace):
            if vertical: widget.setMinimumHeight(1)
            else: widget.setMinimumWidth(1)
        # a right or bottom pane can be pulled over the whole workspace, hiding it; the top pane cannot hide what is below it
        self.workspaceCollapsible = (not top) if workspaceCollapsible is None else workspaceCollapsible
        self.setCollapsible(1 - self.paneIndex, self.workspaceCollapsible)
        self.setStretchFactor(1 - self.paneIndex, 1)
        self.setHandleWidth(14)
        handle = self.handle(1)
        def arrow():
            tab = QToolButton(handle)
            tab.setObjectName("paneTab")
            tab.setAutoRaise(True)
            # The whole divider owns the drag gesture, including the arrow.
            tab.setAttribute(Qt.WA_TransparentForMouseEvents)
            tab.setFixedSize(36 if vertical else 14, 14 if vertical else 36)
            return tab
        self.tab = arrow()
        # the pane over the whole workspace: an arrow pointing at the workspace, before the first one (above it, or to its left)
        self.fillTab = arrow() if self.workspaceCollapsible else None
        layout = QHBoxLayout(handle) if vertical else QVBoxLayout(handle)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addStretch(1)
        if self.fillTab is not None:
            self.fillTab.setArrowType(Qt.UpArrow if bottom else Qt.LeftArrow)
            layout.addWidget(self.fillTab, alignment=Qt.AlignCenter)
            self.fillTab.clicked.connect(self.fillPane)
        layout.addWidget(self.tab, alignment=Qt.AlignCenter)
        layout.addStretch(1)
        self.tab.clicked.connect(self.togglePane)
        self.splitterMoved.connect(self.updateTab)

        sizes = [initialSize, 480] if top else [480 if vertical else 680, initialSize]
        self.setSizes(sizes)
        self.updateTab()

    # =====================================================================
    def tabs(self):
        """Its arrows: the one that collapses and reopens the pane, and the one that fills the window with it (if it has one)."""
        return [tab for tab in (self.fillTab, self.tab) if tab is not None]

    # =====================================================================
    def createHandle(self):
        return _pglPaneHandle(self.orientation(), self)

    # =====================================================================
    def rememberPaneSize(self):
        # not the size of a pane filling the window (the sessions hidden): reopening would hide them again
        size, workspaceSize = self.sizes()[self.paneIndex], self.sizes()[1 - self.paneIndex]
        if size > 0 and workspaceSize > 0:
            self.savedSize = size

    # =====================================================================
    def savePane(self, preferences, prefix=""):
        """Save where the divider is (and the size the pane reopens at) in preferences, under its paneName after prefix (e.g. "panes/studies/"
        for where it is in one view of the window)."""
        # Qt's splitter state alone does not record where our tab should reopen.
        self.rememberPaneSize()
        preferences.setValue(f"{prefix}{self.paneName}/sizes", self.sizes())
        preferences.setValue(f"{prefix}{self.paneName}/expandedSize", self.savedSize)

    # =====================================================================
    def restorePane(self, preferences, prefix=""):
        """Put the divider where savePane saved it (with the same prefix); returns whether there was one saved there (if not, it stays where it is)."""
        sizes = preferences.value(f"{prefix}{self.paneName}/sizes")
        if not isinstance(sizes, list) or len(sizes) != 2: return False
        try:
            sizes = [int(size) for size in sizes]
            expandedSize = int(preferences.value(f"{prefix}{self.paneName}/expandedSize", self.savedSize))
        except (TypeError, ValueError):
            return False
        if min(sizes) < 0 or sum(sizes) == 0 or expandedSize <= 0: return False
        self.savedSize = expandedSize
        self.setSizes(sizes)
        self.updateTab()
        return True

    # =====================================================================
    def togglePane(self):
        """The first arrow: collapse an open pane; from either end (collapsed, or over the whole workspace), open it halfway."""
        sizes = self.sizes()
        total = sum(sizes)
        if sizes[1 - self.paneIndex] and sizes[self.paneIndex]:
            self.rememberPaneSize()
            size = 0
        else:
            size = total // 2
        sizes[self.paneIndex] = size
        sizes[1 - self.paneIndex] = total - size
        self.setSizes(sizes)
        self.updateTab()

    # =====================================================================
    def fillPane(self):
        """Open the pane over the whole workspace (its first arrow then opens it halfway); a collapsed pane opens halfway."""
        sizes = self.sizes()
        if sizes[1 - self.paneIndex] == 0: return
        self.rememberPaneSize()
        total = sum(sizes)
        size = total if sizes[self.paneIndex] else total // 2
        sizes[self.paneIndex], sizes[1 - self.paneIndex] = size, total - size
        self.setSizes(sizes)
        self.updateTab()

    # =====================================================================
    def showPane(self, minimumSize=0):
        """Open the pane if it is collapsed, at least minimumSize wide (or tall); an open pane keeps the size it has."""
        sizes = self.sizes()
        if sizes[self.paneIndex] > 0: return
        total = sum(sizes)
        size = self.savedSize
        size = min(max(size, minimumSize), max(total - 160, 0))
        if size == sizes[self.paneIndex]: return
        sizes[self.paneIndex] = size
        sizes[1 - self.paneIndex] = total - size
        self.setSizes(sizes)
        self.rememberPaneSize()
        self.updateTab()

    # =====================================================================
    def updateTab(self):
        expanded = self.sizes()[self.paneIndex] > 0
        self.tab.setArrowType(self.closeArrow if expanded else self.openArrow)
        if self.sizes()[1 - self.paneIndex] == 0:
            # the pane fills the window; the arrow (pointing away from it) brings the sessions back, with the pane halfway
            label, tip = f"Show {self.workspaceName}", f"Drag to resize. Click the arrow to show {self.workspaceName} again, with the {self.paneName} pane halfway."
        else:
            action = "Collapse" if expanded else "Open"
            drag = f" Drag all the way {self.hideDirection} to hide {self.workspaceName}." if self.workspaceCollapsible else ""
            label, tip = f"{action} {self.paneName} pane", f"Drag to resize.{drag} Click the arrow to {'collapse' if expanded else 'open'} the {self.paneName} pane{'' if expanded else ' halfway'}."
        self.tab.setAccessibleName(label)
        if self.fillTab is not None:
            # shown while the pane is open and does not fill the window (collapsed, its one arrow opens it halfway)
            filled = self.sizes()[1 - self.paneIndex] == 0
            self.fillTab.setVisible(expanded and not filled)
            self.fillTab.setAccessibleName(f"Open the {self.paneName} pane over {self.workspaceName}")
            if expanded and not filled: tip += f" Click the {'up' if self.paneIndex == 1 and self.orientation() == Qt.Vertical else 'left'} arrow before it to open the {self.paneName} pane over {self.workspaceName}."
        self.handle(1).setToolTip(tip)



class _pglSidePanesSplitter(QSplitter):
    """A workspace between a pane on its left and one on its right (e.g. the volume viewer's ROI pane, its views and its
    header), each with arrows on its divider as _pglPaneSplitter's: one that collapses the pane and reopens it halfway,
    and, while the pane is open, one pointing at the workspace that opens the pane over it (fillPane). Drag a divider to
    resize; dragging a pane past the workspace shrinks the other pane to make room.

    paneNames names the two panes ({"left": ..., "right": ...}) in tooltips; workspaceName names what is between them;
    preferenceName is where the sizes are saved (savePane, restorePane). A pane may be hidden (setPaneAvailable).
    """
    SIDES = ("left", "right")

    # =====================================================================
    def __init__(self, left, workspace, right, initialSizes, *, paneNames=None, workspaceName="the views", preferenceName="panes"):
        super().__init__(Qt.Horizontal)
        self.panes, self.workspace = {"left": left, "right": right}, workspace
        self.paneNames = {"left": "left", "right": "right", **(paneNames or {})}
        self.workspaceName, self.preferenceName = workspaceName, preferenceName
        # where each pane reopens (its size when last open, not filling the window)
        self.savedSizes = {"left": initialSizes[0], "right": initialSizes[1]}
        self.available = {"left": True, "right": True}
        for widget in (left, workspace, right):
            self.addWidget(widget)
            # fully adjustable: the dividers drag to any position, whatever the least size of what each side shows
            widget.setMinimumWidth(1)
        for index in range(3): self.setCollapsible(index, True)
        self.setStretchFactor(1, 1)
        self.setHandleWidth(14)
        self.arrows = {}
        for side, handleIndex in (("left", 1), ("right", 2)):
            handle = self.handle(handleIndex)
            def arrow(handle=handle):
                tab = QToolButton(handle)
                tab.setObjectName("paneTab")
                tab.setAutoRaise(True)
                # the whole divider owns the drag gesture, including the arrows
                tab.setAttribute(Qt.WA_TransparentForMouseEvents)
                tab.setFixedSize(14, 36)
                return tab
            tab, fillTab = arrow(), arrow()
            # the arrow that opens the pane over the workspace points at the workspace
            fillTab.setArrowType(Qt.RightArrow if side == "left" else Qt.LeftArrow)
            layout = QVBoxLayout(handle)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(4)
            layout.addStretch(1)
            layout.addWidget(fillTab, alignment=Qt.AlignCenter)
            layout.addWidget(tab, alignment=Qt.AlignCenter)
            layout.addStretch(1)
            tab.clicked.connect(partial(self.togglePane, side))
            fillTab.clicked.connect(partial(self.fillPane, side))
            self.arrows[side] = (tab, fillTab)
        self.splitterMoved.connect(self.updateTabs)
        self.setSizes([initialSizes[0], 680, initialSizes[1]])
        self.updateTabs()

    # =====================================================================
    def createHandle(self):
        return _pglPaneHandle(self.orientation(), self)

    # =====================================================================
    def tabs(self):
        """Every arrow (the handles look up the one clicked)."""
        return [tab for pair in self.arrows.values() for tab in pair]

    # =====================================================================
    def index(self, side):
        return 0 if side == "left" else 2

    # =====================================================================
    def paneOpen(self, side):
        """Whether the pane on side is open."""
        return self.sizes()[self.index(side)] > 0

    # =====================================================================
    def setPaneAvailable(self, side, available):
        """Show or hide the pane on side with its divider (e.g. the ROI pane when there are no ROIs)."""
        self.available[side] = bool(available)
        handle = self.handle(1 if side == "left" else 2)
        handle.setVisible(self.available[side])
        if not self.available[side] and self.paneOpen(side):
            sizes = self.sizes()
            sizes[1] += sizes[self.index(side)]
            sizes[self.index(side)] = 0
            self.setSizes(sizes)
        self.panes[side].setVisible(self.available[side])
        self.updateTabs()

    # =====================================================================
    def rememberPaneSize(self):
        """Where each open pane reopens: its size now, unless it fills the window (reopening would hide the workspace again)."""
        sizes = self.sizes()
        for side in self.SIDES:
            if sizes[self.index(side)] > 0 and sizes[1] > 0: self.savedSizes[side] = sizes[self.index(side)]

    # =====================================================================
    def togglePane(self, side):
        """The pane's first arrow: collapse it when open; from either end (collapsed, or over the whole workspace), open it halfway
        (half of what it and the workspace share)."""
        sizes = self.sizes()
        index = self.index(side)
        if sizes[index] and sizes[1]:
            self.rememberPaneSize()
            sizes[1], sizes[index] = sizes[1] + sizes[index], 0
        else:
            shared = sizes[index] + sizes[1]
            sizes[index] = shared // 2
            sizes[1] = shared - sizes[index]
        self.setSizes(sizes)
        self.updateTabs()

    # =====================================================================
    def fillPane(self, side):
        """Open the pane over the whole workspace (its first arrow then opens it halfway); a collapsed pane opens halfway."""
        sizes = self.sizes()
        index = self.index(side)
        if sizes[1] == 0: return
        self.rememberPaneSize()
        shared = sizes[index] + sizes[1]
        sizes[index] = shared if sizes[index] else shared // 2
        sizes[1] = shared - sizes[index]
        self.setSizes(sizes)
        self.updateTabs()

    # =====================================================================
    def showPane(self, side, minimumSize=0):
        """Open the pane on side if it is collapsed, at least minimumSize wide (taken from the workspace); an open pane keeps its size."""
        sizes = self.sizes()
        index = self.index(side)
        if sizes[index] > 0 or not self.available[side]: return
        size = min(max(self.savedSizes[side], minimumSize), max(sizes[1] - 160, 0))
        if size <= 0: return
        sizes[index], sizes[1] = size, sizes[1] - size
        self.setSizes(sizes)
        self.rememberPaneSize()
        self.updateTabs()

    # =====================================================================
    def savePane(self, preferences):
        self.rememberPaneSize()
        preferences.setValue(f"{self.preferenceName}/sizes", self.sizes())
        preferences.setValue(f"{self.preferenceName}/expandedSizes", [self.savedSizes["left"], self.savedSizes["right"]])

    # =====================================================================
    def restorePane(self, preferences):
        sizes, expanded = preferences.value(f"{self.preferenceName}/sizes"), preferences.value(f"{self.preferenceName}/expandedSizes")
        if not isinstance(sizes, list) or len(sizes) != 3: return
        try:
            sizes = [int(size) for size in sizes]
            expanded = [int(size) for size in expanded] if isinstance(expanded, list) and len(expanded) == 2 else None
        except (TypeError, ValueError):
            return
        if min(sizes) < 0 or sum(sizes) == 0: return
        if expanded is not None and min(expanded) > 0: self.savedSizes = {"left": expanded[0], "right": expanded[1]}
        # a pane that is not available stays closed
        for side in self.SIDES:
            if not self.available[side]: sizes[1], sizes[self.index(side)] = sizes[1] + sizes[self.index(side)], 0
        self.setSizes(sizes)
        self.updateTabs()

    # =====================================================================
    def updateTabs(self, *args):
        sizes = self.sizes()
        for side in self.SIDES:
            tab, fillTab = self.arrows[side]
            index, name = self.index(side), self.paneNames[side]
            expanded, filled = sizes[index] > 0, sizes[1] == 0 and sizes[index] > 0
            # pointing the way the pane goes: toward its edge to collapse it, toward the workspace to open it
            closing = Qt.LeftArrow if side == "left" else Qt.RightArrow
            opening = Qt.RightArrow if side == "left" else Qt.LeftArrow
            tab.setArrowType(closing if expanded else opening)
            if filled:
                label, tip = f"Show {self.workspaceName}", f"Drag to resize. Click the arrow to show {self.workspaceName} again, with the {name} pane halfway."
            else:
                action = "Collapse" if expanded else "Open"
                label = f"{action} the {name} pane"
                tip = (f"Drag to resize (dragging past {self.workspaceName} shrinks the other pane). Click the arrow to {'collapse' if expanded else 'open'} the {name} pane"
                       f"{'' if expanded else ' halfway'}.")
            tab.setAccessibleName(label)
            fillTab.setVisible(expanded and not filled)
            fillTab.setAccessibleName(f"Open the {name} pane over {self.workspaceName}")
            if expanded and not filled: tip += f" Click the arrow pointing at {self.workspaceName} to open the {name} pane over them."
            self.handle(1 if side == "left" else 2).setToolTip(tip)


#####################################################################
# Helper class uses by settingsList which retargets fields
#####################################################################
class _RetargetableProxy:
    """Stands in for settingsObject; forwards get/set to whatever object it currently targets."""
    def __init__(self, target):
        object.__setattr__(self, "_target", target)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_target"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_target"), name, value)

    def retarget(self, newTarget):
        object.__setattr__(self, "_target", newTarget)
        
    def getClassName(self):
        return self._target.__class__.__name__
        
#####################################################################
# subclassed UI elements for customization
#####################################################################
class CenteredComboBox(QComboBox):
    # format of the choice shown when closed (e.g. "Task: {}"); the list of choices shows them plainly
    displayFormat = "{}"
    # while something the choice is for is being checked: the format shown instead (e.g. "{} (checking status…)", see checkingFormat)
    busyFormat = None

    def paintEvent(self, event):
        painter = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        painter.drawComplexControl(QStyle.CC_ComboBox, opt)
        # suppress the default left-aligned text and icon: both are drawn centered below
        # (the icon is the item's: opt.currentIcon is cleared in place, so a reference to it would be too)
        icon = self.itemIcon(self.currentIndex()) if self.currentIndex() >= 0 else QIcon()
        opt.currentText = ""
        opt.currentIcon = QIcon()
        painter.drawControl(QStyle.CE_ComboBoxLabel, opt)
        # a choice too long for the box is shortened with an ellipsis, keeping the rest of the format (e.g. its "  ▾")
        metrics = QFontMetrics(self.font())
        iconSize = self.iconSize()
        iconRoom = iconSize.width() + 6 if not icon.isNull() else 0
        shown = self.busyFormat or self.displayFormat
        room = self.width() - 12 - iconRoom - metrics.horizontalAdvance(shown.format(""))
        text = shown.format(metrics.elidedText(self.currentText(), Qt.ElideRight, max(room, 0)))
        if icon.isNull():
            painter.drawText(self.rect(), Qt.AlignCenter, text)
            return
        # the chosen item's icon (e.g. a color swatch, see itemColors) just left of the centered text
        textWidth = metrics.horizontalAdvance(text)
        left = max((self.width() - textWidth - iconRoom) // 2, 4)
        icon.paint(painter, QRect(left, (self.height() - iconSize.height()) // 2, iconSize.width(), iconSize.height()))
        painter.drawText(QRect(left + iconRoom, 0, textWidth + 2, self.height()), Qt.AlignLeft | Qt.AlignVCenter, text)

    def showPopup(self):
        # Qt (on macOS in particular) can size the list narrower than its items, cutting
        # them off (e.g. "lagavul"), especially with a large or bold style-sheet font:
        # widen it to fit the longest choice, plus room for the checkmark and margins
        metrics = QFontMetrics(self.view().font())
        widest = max((metrics.horizontalAdvance(self.itemText(index)) for index in range(self.count())), default=0)
        self.view().setMinimumWidth(max(self.width(), widest + 3 * metrics.height()))
        super().showPopup()

class ScrollableFigureCanvas(FigureCanvasQTAgg):
    def wheelEvent(self, event):
        # Allow Ctrl+wheel for matplotlib zoom if desired
        if event.modifiers() & Qt.ControlModifier:
            super().wheelEvent(event)
            return

        # Otherwise let the scroll area handle scrolling
        p = self.parent()
        while p is not None and not isinstance(p, QScrollArea):
            p = p.parent()

        if p is not None:
            QCoreApplication.sendEvent(p.verticalScrollBar(), event)
        else:
            super().wheelEvent(event)
            
class _ClickableRow(QWidget):
    clicked = Signal()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setAttribute(Qt.WA_StyledBackground, True)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QComboBox,
    QListView,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
)


class CheckableComboBox(QComboBox):
    selectionChanged = Signal(list)
    selectionClosed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)

        self._popupOpen = False
        self._pressedIndex = None

        self.setEditable(False)
        self.setView(QListView(self))
        self.setModel(QStandardItemModel(self))

        # Install these after setView()/setModel(), so our filters
        # receive events before the combo box's default handlers.
        self.view().installEventFilter(self)
        self.view().viewport().installEventFilter(self)

        self.model().itemChanged.connect(self._onItemChanged)

    def eventFilter(self, obj, event):
        eventType = event.type()

        if obj is self.view().viewport():
            if eventType in (
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonDblClick,
            ):
                if event.button() == Qt.MouseButton.LeftButton:
                    index = self.view().indexAt(
                        event.position().toPoint()
                    )

                    self._pressedIndex = (
                        index if index.isValid() else None
                    )

                    if index.isValid():
                        self.view().setCurrentIndex(index)

                    # Prevent Qt from treating this as a normal
                    # single-selection combo box click.
                    return True

            elif eventType == QEvent.Type.MouseButtonRelease:
                if event.button() == Qt.MouseButton.LeftButton:
                    index = self.view().indexAt(
                        event.position().toPoint()
                    )

                    if (
                        self._pressedIndex is not None
                        and index.isValid()
                        and index == self._pressedIndex
                    ):
                        self._toggleItem(index.row())

                    self._pressedIndex = None

                    # Consume release too, so the popup stays open.
                    return True

        if obj is self.view() or obj is self.view().viewport():
            if eventType == QEvent.Type.KeyPress:
                if event.key() == Qt.Key.Key_Space:
                    index = self.view().currentIndex()

                    if index.isValid() and not event.isAutoRepeat():
                        self._toggleItem(index.row())

                    return True

                if event.key() in (
                    Qt.Key.Key_Return,
                    Qt.Key.Key_Enter,
                    Qt.Key.Key_Escape,
                ):
                    self.hidePopup()
                    return True

        return super().eventFilter(obj, event)

    def paintEvent(self, event):
        """Draw the normal combo box with our selection summary."""
        option = QStyleOptionComboBox()
        self.initStyleOption(option)

        # what is selected, by name, shortened to fit (summaryText)
        width = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, option, QStyle.SubControl.SC_ComboBoxEditField, self).width()
        option.currentText = self.summaryText(self.checkedItems(), width)

        # Do not display the current item's icon in the summary.
        option.currentIcon = type(option.currentIcon)()

        painter = QStylePainter(self)
        painter.drawComplexControl(
            QStyle.ComplexControl.CC_ComboBox,
            option,
        )
        painter.drawControl(
            QStyle.ControlElement.CE_ComboBoxLabel,
            option,
        )

    # ================================================================
    def summaryText(self, names, width):
        """What the closed combo box shows for the names selected, in width pixels: "LabJack, DATAPixx", or when that
        does not fit, "2 selected: LabJack, ..." with as many names as fit (the first shortened if even it does not)."""
        if not names: return "None selected"
        metrics = self.fontMetrics()
        full = ", ".join(names)
        if metrics.horizontalAdvance(full) <= width: return full
        prefix = f"{len(names)} selected: "
        for shown in range(len(names) - 1, 0, -1):
            text = prefix + ", ".join(names[:shown]) + ", ..."
            if metrics.horizontalAdvance(text) <= width: return text
        # not even one name with the rest elided: the first, shortened (with the rest elided, if any)
        rest = ", ..." if len(names) > 1 else ""
        room = width - metrics.horizontalAdvance(prefix + rest)
        first = metrics.elidedText(names[0], Qt.TextElideMode.ElideRight, max(0, room))
        # too narrow for even a letter of it: just how many
        if len(first) < 2: return metrics.elidedText(f"{len(names)} selected", Qt.TextElideMode.ElideRight, width)
        return prefix + first + rest

    def showPopup(self):
        self._pressedIndex = None
        self.view().setMinimumWidth(self.width())

        super().showPopup()
        self._popupOpen = self.view().isVisible()

    def hidePopup(self):
        wasOpen = self._popupOpen
        self._popupOpen = False
        self._pressedIndex = None

        super().hidePopup()
        self.update()

        if wasOpen:
            self.selectionClosed.emit(len(self.checkedItems()))

    def addItem(self, text, userData=None, checked=False):
        item = QStandardItem(text)

        item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsUserCheckable
        )

        if userData is not None:
            item.setData(userData, Qt.ItemDataRole.UserRole)

        item.setCheckState(
            Qt.CheckState.Checked
            if checked
            else Qt.CheckState.Unchecked
        )

        self.model().appendRow(item)
        self.update()

    def addItems(self, texts, checked=False):
        for text in texts:
            self.addItem(text, checked=checked)

    def checkedItems(self):
        return [
            self.model().item(row).text()
            for row in range(self.model().rowCount())
            if self.isItemChecked(row)
        ]

    def checkedData(self):
        return [
            self.model().item(row).data(Qt.ItemDataRole.UserRole)
            for row in range(self.model().rowCount())
            if self.isItemChecked(row)
        ]

    def setItemChecked(self, index, checked=True):
        if not 0 <= index < self.model().rowCount():
            return

        item = self.model().item(index)
        item.setCheckState(
            Qt.CheckState.Checked
            if checked
            else Qt.CheckState.Unchecked
        )

        # itemChanged handles updating and emitting the signal.

    def isItemChecked(self, index):
        if not 0 <= index < self.model().rowCount():
            return False

        return (
            self.model().item(index).checkState()
            == Qt.CheckState.Checked
        )

    def _toggleItem(self, row):
        item = self.model().item(row)

        if item is not None and item.isEnabled() and item.isCheckable():
            self.setItemChecked(row, not self.isItemChecked(row))

    def _onItemChanged(self, item):
        self.update()
        self.selectionChanged.emit(self.checkedItems())

class _PlotWindow(QDialog):
    """Move the main dialog aside (to the right edge of the screen) first, then reveal the
    plot beside it, using the rest of the screen. When the plot closes, the main dialog
    moves back to the middle of the screen."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self._savedGeometry = None
        self._opening = False
        self._moveAnimation = None
        self.setWindowTitle("Plot")
        self.setWindowModality(Qt.NonModal)

    # ================================================================
    def _moveOwner(self, targetX, onFinished=None):
        """
        Slide the main dialog horizontally so its left edge is at targetX (kept on screen).
        Returns False if it is already there (onFinished is then not called).
        """
        if self._moveAnimation is not None: self._moveAnimation.stop()
        self._moveAnimation = _pglSlideWindow(self.owner, targetX, self, onFinished)
        return self._moveAnimation is not None

    # ================================================================
    def setVisible(self, visible):
        if not visible:
            # Cancel a pending opening.
            self._opening = False
            wasVisible = self.isVisible()
            if self._moveAnimation is not None:
                self._moveAnimation.stop()

            if wasVisible:
                self._savedGeometry = self.saveGeometry()

            super().setVisible(False)

            # the plot closed: move the main dialog back to the middle of the screen
            # (not while the main dialog itself is closing)
            if wasVisible and self.owner.isVisible():
                screenRect = self.owner.screen().availableGeometry()
                self._moveOwner(screenRect.left() + (screenRect.width() - self.owner.frameGeometry().width()) // 2)
            return

        if self.isVisible() or self._opening:
            return

        # move the main dialog to the right edge of the screen, then show the plot to its left
        self._opening = True
        screenRect = self.owner.screen().availableGeometry()
        if not self._moveOwner(screenRect.right() + 1 - self.owner.frameGeometry().width(), self._showInitially):
            self._showInitially()

    # ================================================================
    def _showInitially(self):
        if not self._opening:
            return

        self._opening = False

        # The movement has finished. Show and position before the next paint:
        # where it was last time (the main dialog is back where it was then), or beside the main dialog
        super().setVisible(True)
        if self._savedGeometry is not None: self.restoreGeometry(self._savedGeometry)
        else: self._placeInitially()
        self.raise_()
        self.activateWindow()

    # ================================================================
    def _placeInitially(self):
        gap = 8
        ownerRect = self.owner.frameGeometry()
        screenRect = self.owner.screen().availableGeometry()

        # the screen's height, and its width left of the main dialog (not wider than 1.6 times
        # the height, for large screens), whatever the size of the dialog (which can be one row)
        availableWidth = max(0, ownerRect.left() - screenRect.left() - gap)
        targetHeight = screenRect.height()
        targetWidth = min(availableWidth, int(1.6 * targetHeight))

        frameWidth = self.frameGeometry().width() - self.width()
        frameHeight = self.frameGeometry().height() - self.height()

        minSize = self.minimumSizeHint().expandedTo(self.minimumSize())
        clientWidth = max(1, minSize.width(), targetWidth - frameWidth)
        clientHeight = max(1, minSize.height(), targetHeight - frameHeight)
        self.resize(clientWidth, clientHeight)

        plotRect = self.frameGeometry()
        x = max(screenRect.left(), ownerRect.left() - gap - plotRect.width())
        y = max(screenRect.top(), screenRect.top() + (screenRect.height() - plotRect.height()) // 2)
        self.move(x, y)

    def closeEvent(self, event):
        self.owner._onPlotWindowClosed()
        event.accept()

    def reject(self):
        self.close()

class _WindowFigureCanvas(FigureCanvasQTAgg):
    """Make existing canvas visibility calls control its separate window."""

    def __init__(self, figure, plotWindow):
        self.plotWindow = None
        super().__init__(figure)
        self.plotWindow = plotWindow

    def setVisible(self, visible):
        super().setVisible(visible)

        if self.plotWindow is None:
            return

        self.plotWindow.setVisible(visible)

        if visible:
            self.plotWindow.raise_()
            self.plotWindow.activateWindow()
            
#####################################################################
# VS Code Remote SSH desktop dialogs
#####################################################################
class pglRemoteDialog:
    _requestMime = "application/vnd.pgl.dialog+json"
    _installDirectory = None

    # ========================================================================
    @staticmethod
    def _isRemote():
        import os

        authority = os.environ.get("VSCODE_CLI_AUTHORITY", "")
        if authority: return authority.startswith("ssh-remote+")
        if any(os.environ.get(name) for name in ("WSL_DISTRO_NAME", "REMOTE_CONTAINERS", "REMOTE_CONTAINERS_IPC", "CODESPACES")):
            return False

        # VS Code Server adds remote-cli to the extension host's PATH.
        return bool(os.environ.get("VSCODE_RECONNECTION_GRACE_TIME")) or any(
            Path(entry).name == "remote-cli" for entry in os.get_exec_path()
        )

    # ========================================================================
    @staticmethod
    def _extensionSource():
        installed = Path(__file__).resolve().parent / "vscodePglDialogs"
        if installed.is_dir(): return installed
        return installed.parent.parent / "extensions" / "vscode-pgl-dialogs"

    # ========================================================================
    @classmethod
    def _packageExtension(cls, directory, manifest):
        from xml.sax.saxutils import escape, quoteattr
        from zipfile import ZIP_DEFLATED, ZipFile

        source = cls._extensionSource()
        output = Path(directory) / f"{manifest['name']}-{manifest['version']}.vsix"
        vsixManifest = f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">
  <Metadata>
    <Identity Id={quoteattr(manifest['name'])} Version={quoteattr(manifest['version'])} Publisher={quoteattr(manifest['publisher'])} Language="en-US"/>
    <DisplayName>{escape(manifest['displayName'])}</DisplayName>
    <Description>{escape(manifest['description'])}</Description>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value={quoteattr(manifest['engines']['vscode'])}/>
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="ui"/>
      <Property Id="Microsoft.VisualStudio.Code.ExecutesCode" Value="true"/>
    </Properties>
  </Metadata>
  <Installation><InstallationTarget Id="Microsoft.VisualStudio.Code"/></Installation>
  <Dependencies/>
  <Assets><Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/></Assets>
</PackageManifest>"""
        contentTypes = """<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".js" ContentType="application/javascript"/>
  <Default Extension=".json" ContentType="application/json"/>
  <Default Extension=".py" ContentType="text/x-python"/>
  <Default Extension=".vsixmanifest" ContentType="text/xml"/>
</Types>"""
        with ZipFile(output, "w", compression=ZIP_DEFLATED) as package:
            package.writestr("extension.vsixmanifest", vsixManifest)
            package.writestr("[Content_Types].xml", contentTypes)
            package.write(source / "package.json", "extension/package.json")
            package.write(source / "extension.js", "extension/extension.js")
            package.writestr("extension/confirm.py", pglDialogs._confirmationScript())
            package.writestr("extension/selectItems.py", pglDialogs._selectionScript())
            package.writestr("extension/qtWindow.py", cls._desktopWindowScript())
        return output

    # ========================================================================
    @classmethod
    def install(cls):
        """Install PGL Dialogs locally, or prepare the package from Remote SSH."""
        import json
        import shutil

        try:
            manifest = json.loads((cls._extensionSource() / "package.json").read_text(encoding="utf-8"))
            if cls._isRemote():
                if cls._installDirectory is None: cls._installDirectory = tempfile.TemporaryDirectory(prefix="pgl-vscode-")
                package = cls._packageExtension(cls._installDirectory.name, manifest)
                pglMessages.message(
                    "In this VS Code window, open the Command Palette and choose Extensions: Install from VSIX...\n"
                    "Paste this path in the file picker and choose Install. VS Code installs PGL Dialogs on your desktop.\n\n"
                    f"{package}\n\n"
                    "Reload the window if VS Code prompts you, then rerun the dialog.",
                    format=False, wrapText=False,
                )
                return

            code = shutil.which("code")
            if code is None and sys.platform == "darwin":
                appCode = Path("/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code")
                if appCode.is_file(): code = str(appCode)
            if code is None:
                raise RuntimeError("VS Code's `code` command is unavailable. Install Visual Studio Code or add `code` to your PATH.")

            extensionID = f"{manifest['publisher']}.{manifest['name']}".lower()
            installed = subprocess.run([code, "--list-extensions", "--show-versions"], capture_output=True, text=True, check=True, timeout=30).stdout
            installedVersion = next((line.partition("@")[2] for line in installed.splitlines() if line.partition("@")[0].lower() == extensionID), "")
            installedRelease = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+.*)?", installedVersion)
            bundledRelease = tuple(map(int, manifest["version"].split(".")))
            if installedRelease and tuple(map(int, installedRelease.groups())) >= bundledRelease:
                pglMessages.message(f"PGL Dialogs {installedVersion} is already installed in VS Code.")
                return

            action = "Update" if installedVersion else "Install"
            if not pglDialogs.confirm(f"{action} PGL Dialogs in VS Code on this computer?", title=f"{action} PGL Dialogs", confirmButtonText=action):
                return
            with tempfile.TemporaryDirectory(prefix="pgl-vscode-") as directory:
                package = cls._packageExtension(directory, manifest)
                subprocess.run([code, "--install-extension", str(package)], capture_output=True, text=True, check=True, timeout=120)
            pglMessages.message("PGL Dialogs is installed. Reload the VS Code window if prompted, then rerun the dialog.")
        except Exception as error:
            details = (getattr(error, "stderr", "") or getattr(error, "stdout", "") or str(error)).strip()
            if isinstance(details, bytes): details = details.decode("utf-8", errors="replace")
            pglMessages.warning(f"Could not prepare or install PGL Dialogs. {details} Check that you have a complete PGL installation and can install extensions in VS Code.")

    # ========================================================================
    @classmethod
    def _requestDialog(cls, mode, requestText, *, resultKey="result", startProcess=None, onPoll=None):
        import hashlib
        import json
        import shutil
        import time
        from IPython import get_ipython

        if not getattr(get_ipython(), "kernel", None):
            raise RuntimeError("Open a notebook in VS Code Remote SSH to show the dialog on your desktop.")
        if sys.platform == "win32":
            raise RuntimeError("This pilot requires a Linux or macOS SSH host.")
        requestHash = hashlib.sha256(requestText.encode("utf-8")).hexdigest()
        frame = json.dumps({"version": 2, "mode": mode, "request": requestText}, ensure_ascii=False).encode("utf-8")
        if mode != "qtWindow": pglDialogs._announceDialog(requestText)
        if len(frame) > 64 * 1024: raise ValueError("The remote dialog is too large. Shorten the text or reduce the number of items.")

        requestID = uuid.uuid4().hex
        root = Path("/tmp") / f"pgl-dialog-{requestID}"
        root.mkdir(mode=0o700)
        process = None
        try:
            (root / "request.json").write_bytes(frame)
            responseFile = root / "response.json"
            display({"text/plain": "PGL desktop dialog", cls._requestMime: {"id": requestID}}, raw=True)
            deadline = time.monotonic() + 8
            opened = False
            while time.monotonic() < deadline:
                if onPoll is not None: onPoll()
                if process is not None and process.poll() is not None: return process.returncode
                try:
                    response = json.loads(responseFile.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    time.sleep(0.1)
                    continue
                if not isinstance(response, dict) or response.get("id") != requestID or response.get("requestHash") != requestHash:
                    raise ValueError("Invalid or mismatched desktop dialog response.")
                if response.get("status") == "done" and resultKey in response: return 1 if startProcess is not None else response[resultKey]
                if response.get("status") == "error":
                    raise RuntimeError(f"The desktop dialog could not be shown. {response.get('error', '')}")
                if response.get("status") != "open": raise ValueError("Unexpected desktop dialog response.")
                if not opened:
                    opened = True
                    deadline = time.monotonic() + 900
                    if startProcess is not None: process = startProcess(root)
                time.sleep(0.1)

            if opened: raise TimeoutError("The desktop dialog expired. Rerun the cell when you are ready to respond.")
            raise TimeoutError(
                "The PGL Dialogs extension in desktop VS Code did not respond.\n\n"
                "To install or update the extension, run these two lines in a notebook cell.\n\n"
                "from pgl import pglRemoteDialog\n"
                "pglRemoteDialog.install()\n\n"
                "Follow the install instructions it prints, then rerun the dialog.\n"
                "If the extension is up to date, check that it is enabled and reload your Remote SSH window."
            )
        finally:
            if process is not None:
                if process.poll() is None: process.kill()
                process.wait()
            shutil.rmtree(root, ignore_errors=True)

    # ========================================================================
    @classmethod
    def _runQtWindow(cls, command, title, *, environment=None, stdout=None, stderr=None, onPoll=None):
        import json
        import os

        def startProcess(root):
            screen = root / "screen.json"
            screen.write_text(json.dumps({"screens": [{"name": "PGL", "width": 1440, "height": 1000}]}), encoding="utf-8")
            childEnv = dict(os.environ if environment is None else environment)
            packageRoot = str(Path(__file__).resolve().parent.parent)
            pythonPath = childEnv.get("PYTHONPATH")
            childEnv["PYTHONPATH"] = os.pathsep.join((packageRoot, pythonPath)) if pythonPath else packageRoot
            childEnv.update(QT_QPA_PLATFORM=f"offscreen:configfile={screen}", PGL_DIALOG_FRAME_DIRECTORY=str(root))
            return subprocess.Popen(command, env=childEnv, stdout=stdout, stderr=stderr)

        return cls._requestDialog("qtWindow", json.dumps({"title": title}), startProcess=startProcess, onPoll=onPoll)

    # ========================================================================
    @staticmethod
    def _desktopWindowScript():
        return r'''
import base64
import json
from pathlib import Path
import sys

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, QTimer, Qt
from PySide6.QtGui import QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QLabel


class DialogWindow(QLabel):
    # ========================================================================
    def __init__(self, directory, title):
        super().__init__("Opening settings…")
        self.directory = directory
        self.frame = None
        self.frameTime = None
        self.origin = (0, 0)
        self.clipboardText = None
        self.input = []
        self.nextInput = 0
        self.unsent = False
        self.pendingMove = None
        self.setWindowTitle(title)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.resize(420, 120)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(40)

    # ========================================================================
    def _poll(self):
        try:
            self._readFrame()
            self._flushMove()
            if self.unsent:
                pending = self.directory / "input.tmp"
                pending.write_text(json.dumps(self.input), encoding="utf-8")
                pending.replace(self.directory / "input.json")
                self.unsent = False
        except Exception:
            import traceback

            traceback.print_exc()
            QApplication.exit(2)

    # ========================================================================
    def _readFrame(self):
        path = self.directory / "frame.json"
        try:
            frameTime = path.stat().st_mtime_ns
        except FileNotFoundError:
            return
        if self.frameTime == frameTime: return

        packet = json.loads(path.read_text(encoding="utf-8"))
        image = QPixmap()
        if not image.loadFromData(base64.b64decode(packet["image"]), "PNG"):
            raise ValueError("Could not read the Qt dialog frame.")
        self.frame = image
        self.frameTime = frameTime
        self.origin = tuple(packet["origin"])
        self.input = [item for item in self.input if item[0] > packet["ack"]]
        if packet["clipboard"] != self.clipboardText:
            self.clipboardText = packet["clipboard"]
            if self.clipboardText is not None: QApplication.clipboard().setText(self.clipboardText)

        available = self.screen().availableGeometry().size() - QSize(40, 70)
        desired = image.size()
        if desired.width() > available.width() or desired.height() > available.height():
            desired.scale(available, Qt.AspectRatioMode.KeepAspectRatio)
        if desired != self.size(): self.setFixedSize(desired)
        self.update()

    # ========================================================================
    def paintEvent(self, event):
        if self.frame is None:
            super().paintEvent(event)
            return
        painter = QPainter(self)
        painter.drawPixmap(self.rect(), self.frame)

    # ========================================================================
    def _queue(self, event):
        if len(self.input) >= 1024: return
        self.nextInput += 1
        self.input.append([self.nextInput, event])
        self.unsent = True

    # ========================================================================
    def _flushMove(self):
        if self.pendingMove is None: return
        self._queue(self.pendingMove)
        self.pendingMove = None

    # ========================================================================
    def event(self, event):
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and self.frame is not None:
            self._flushMove()
            press = event.type() == QEvent.Type.KeyPress
            paste = press and event.matches(QKeySequence.StandardKey.Paste)
            self._queue([
                "keyPress" if press else "keyRelease", event.key(), event.modifiers().value,
                event.text(), event.isAutoRepeat(), QApplication.clipboard().text()[:65536] if paste else None,
            ])
            return True
        return super().event(event)

    # ========================================================================
    def _pointer(self, kind, event, button, horizontal=0, vertical=0):
        if self.frame is None: return
        point = event.position()
        x = self.origin[0] + int(point.x() * self.frame.width() / self.width())
        y = self.origin[1] + int(point.y() * self.frame.height() / self.height())
        data = [kind, x, y, button, event.buttons().value, event.modifiers().value, horizontal, vertical]
        if kind == "move":
            self.pendingMove = data
        else:
            self._flushMove()
            self._queue(data)

    # ========================================================================
    def mousePressEvent(self, event):
        self._pointer("press", event, event.button().value)

    # ========================================================================
    def mouseReleaseEvent(self, event):
        self._pointer("release", event, event.button().value)

    # ========================================================================
    def mouseDoubleClickEvent(self, event):
        self._pointer("doubleClick", event, event.button().value)

    # ========================================================================
    def mouseMoveEvent(self, event):
        self._pointer("move", event, 0)

    # ========================================================================
    def wheelEvent(self, event):
        delta = event.angleDelta()
        self._pointer("wheel", event, 0, delta.x(), delta.y())


inputFile, outputFile = map(Path, sys.argv[1:])
app = QApplication([])
window = DialogWindow(inputFile.parent, json.loads(inputFile.read_text(encoding="utf-8"))["title"])
window.show()
window.raise_()
window.activateWindow()
exitCode = app.exec()
if exitCode == 0: outputFile.write_text("null", encoding="utf-8")
sys.exit(exitCode)
'''


#####################################################################
# Filename validation shared by the kernel and dialog processes
#####################################################################
# ========================================================================
def _pglFilenameProblem(text):
    """Return why text is not a portable filename, or None when it is.

    Self-contained (no imports or module globals) because confirm() copies
    this function's source into its dialog process for live checking.
    """
    if not isinstance(text, str) or not text.strip(): return "Enter a name."
    if text != text.strip(): return "Remove spaces from the start and end of the name."
    if text in (".", ".."): return f"{text!r} is not a usable name."
    if any(ord(character) < 32 or ord(character) == 127 for character in text): return "Remove control characters such as tabs or line breaks."
    bad = sorted({character for character in text if character in '/\\:*?"<>|'})
    if bad: return "Remove these characters: " + " ".join(bad)
    if text.endswith("."): return "Do not end the name with a period."
    if text.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{n}" for n in range(1, 10)), *(f"LPT{n}" for n in range(1, 10))}:
        return f"{text.split('.')[0]!r} is a reserved device name on Windows."
    if len(text.encode("utf-8")) > 255: return "Shorten the name to at most 255 bytes."
    return None


#####################################################################
# pglLogWindow: a separate window with a copy of printed output
#####################################################################
class _pglTeeStream:
    """
    A text stream that writes to the stream it wraps (e.g. the notebook cell) and
    puts a copy on a queue for pglLogWindow. Everything else (encoding, isatty,
    fileno...) comes from the wrapped stream.
    """
    def __init__(self, stream, queue, kind):
        self._stream, self._queue, self._kind = stream, queue, kind
        self._copying = True

    def write(self, text):
        written = self._stream.write(text)
        if self._copying and text: self._queue.put((self._kind, str(text)))
        return written

    def flush(self):
        return self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


class pglLogWindow:
    """
    A window that shows a copy of what is printed (stdout, and stderr in red)
    while it is running, e.g. while pgl.launcher() runs an experiment. Output still
    goes to the notebook cell as usual. The window is a separate process, so it
    stays responsive while the kernel is busy, and prints never wait for it: a
    background thread forwards them, so a slow or closed window can't hold up
    the experiment. It does not take the keyboard focus, stays on top of other
    windows until stop(), and stays open after stop() so the output can be read
    back; close it when done (its Close button, or close() from the code that opened it). Closing it during a run only
    closes the window: copying stops quietly and the run carries on. There is one
    log window at a time: opening one closes an earlier one, even from another
    kernel. It reopens where it was last moved and resized to (kept with
    QSettings), unless that screen is gone or is avoidScreen, the experiment's;
    otherwise it opens on a screen other than avoidScreen when there is one. Not
    shown over VS Code Remote SSH, where pgl's dialogs are relayed through the editor.
    While it is copying, pgl messages print at the window's width (pglMessages.lineLength,
    reported when it opens and again whenever it is resized): their text wraps to it and
    their rules (e.g. the ❌ around warnings) span it. Lines already printed stay as they are.

    showFigures (default False) shows in the window each matplotlib figure the run makes:
    when it is shown (plt.show()), and at stop() any it made but did not show. They go to
    the window rather than to windows of their own: with a backend that opens windows
    (e.g. macosx or qt), figures are not shown on the screen while it runs (interactive
    mode is off) and are closed once in the log. With the notebook's inline backend they
    also show in the notebook as usual.

    onCancel (a function, optional) adds a Cancel button: clicking it calls onCancel
    from a background thread (e.g. to set a flag the run checks), and the button then
    says Cancelling... until stop(). Without it, the window only has Close.

    An info bar at the top shows the run (setInfo, e.g. task and subject), its state
    with an elapsed clock and progress, and important messages from
    pglMessages.status (pglTask.status), which pglExperiment also posts (waiting for
    the trigger, running, trial n of N, finished).

    Usage:
        with pglLogWindow("pgl run: pglBarTask", avoidScreen="VIEWPixx3D") as log:
            log.setInfo(task="pglBarTask", subjectID="s0001")
            ... # prints show in the notebook and in the window
    """
    # ================================================================
    def __init__(self, title="pgl output", avoidScreen=None, onCancel=None, showFigures=False):
        self.title, self.avoidScreen, self.onCancel, self.showFigures = title, avoidScreen, onCancel, showFigures
        self._originalShow, self._shownFigures = None, None
        self._process, self._thread, self._streams = None, None, None
        # the window's process, kept after stop() so close() can close it
        self._windowProcess = None
        self._queue = None
        self._info = {}

    # ================================================================
    def setInfo(self, **fields):
        """
        Set what the info bar's first line shows about the run, e.g.
        setInfo(task="pglNSDMiniTask", subjectID="nsdmini0003", experiment="nsd-mini").
        A field set to None or "" is removed. Can be called before or after start().
        """
        for name, value in fields.items():
            if value is None or value == "": self._info.pop(name, None)
            else: self._info[name] = str(value)
        if self._queue is not None: self._queue.put(("info", dict(self._info)))

    # ================================================================
    def image(self, png):
        """
        Show an image (PNG bytes, drawn at 2x for sharpness) in the window's output,
        after what has been printed so far, e.g. a task's display() at the end of a run.
        Does nothing when the window is not open.
        """
        import base64
        if self._queue is not None: self._queue.put(("image", base64.b64encode(png).decode("ascii")))

    # ================================================================
    def figure(self, figure, dpi=200):
        """
        Show a matplotlib figure in the window's output (see image()).

        Example:
            from matplotlib.figure import Figure
            figure = Figure(figsize=(6, 4)); task.display(ax=figure.add_subplot())
            log.figure(figure)
        """
        import io
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
        self.image(buffer.getvalue())

    # ================================================================
    def _captureFigures(self):
        """
        showFigures: send each figure to the window when plt.show() is called (figures
        already open before start() are not sent)
        """
        import weakref
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return
        import matplotlib
        self._shownFigures = weakref.WeakSet(self._openFigures())
        # inline (notebook) figures are pictures in the cell; any other backend opens windows
        self._figuresInline = "inline" in str(matplotlib.get_backend()).lower()
        self._wasInteractive = plt.isinteractive()
        if not self._figuresInline: plt.ioff()
        self._originalShow = original = plt.show
        def show(*args, **kwargs):
            self._sendNewFigures()
            if self._figuresInline: return original(*args, **kwargs)
        show._pglLogWindow = self
        plt.show = show

    # ================================================================
    @staticmethod
    def _openFigures():
        """The open pyplot figures, oldest first"""
        from matplotlib._pylab_helpers import Gcf
        return [manager.canvas.figure for manager in Gcf.get_all_fig_managers()]

    # ================================================================
    def _sendNewFigures(self):
        """Send the open figures not sent yet to the window"""
        for figure in self._openFigures():
            if figure in self._shownFigures: continue
            self._shownFigures.add(figure)
            try: self.figure(figure)
            except Exception as error: pglMessages.warning(f"Could not show a figure in the log window: {pglMessages.formatError(error)}", level=1)
            # in the log rather than a window of its own
            if not self._figuresInline:
                import matplotlib.pyplot as plt
                plt.close(figure)

    # ================================================================
    def _onStatus(self, msg, level, key, emphasize=False):
        """
        pglMessages.status listener: pass the message on to the info bar
        """
        if self._queue is not None: self._queue.put(("status", {"text": msg, "level": int(level), "key": key, "emphasize": bool(emphasize)}))

    # ================================================================
    def start(self):
        """
        Open the window and start copying stdout and stderr to it

        Returns:
            bool: True if the window opened
        """
        import queue, threading
        if self._process is not None: return True
        if pglRemoteDialog._isRemote(): return False
        try:
            self._process = subprocess.Popen([sys.executable, "-c", self._windowScript(), self.title, self.avoidScreen or "", "1" if self.onCancel else "0", str(_pglMinimumTextSize())], stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError as error:
            pglMessages.warning(f"Could not open the log window ({error}). Output is shown only here.", level=1)
            self._process = None
            return False
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._forward, name="pglLogWindow", daemon=True)
        self._thread.start()
        # the window's width and the Cancel button's clicks come back on its stdout. Messages
        # print at the window's width while it is open: wait (briefly) for it, so they do from the start
        self._previousWidth = (pglMessages.lineLength, pglMessages.wideColumns)
        self._widthReported = threading.Event()
        threading.Thread(target=self._readWindow, args=(self._process,), name="pglLogWindowReader", daemon=True).start()
        self._widthReported.wait(timeout=3)
        if self._info: self._queue.put(("info", dict(self._info)))
        self._streams = (sys.stdout, sys.stderr)
        sys.stdout = _pglTeeStream(sys.stdout, self._queue, "out")
        sys.stderr = _pglTeeStream(sys.stderr, self._queue, "err")
        pglMessages._statusListeners.append(self._onStatus)
        if self.showFigures: self._captureFigures()
        return True

    # ================================================================
    def stop(self, message=None):
        """
        Stop copying (stdout and stderr go back to how they were) and show a last
        message in the window, which stays open until it is closed
        """
        if self._process is None: return
        # figures the run made but did not show, then plt.show as it was
        if self._originalShow is not None:
            self._sendNewFigures()
            import matplotlib.pyplot as plt
            if getattr(plt.show, "_pglLogWindow", None) is self: plt.show = self._originalShow
            if self._wasInteractive and not self._figuresInline: plt.ion()
            self._originalShow = None
        if self._onStatus in pglMessages._statusListeners: pglMessages._statusListeners.remove(self._onStatus)
        # messages print at the width they had before
        pglMessages.lineLength, pglMessages.wideColumns = self._previousWidth
        # put the streams back, unless something else replaced them in the meantime
        for name, original in zip(("stdout", "stderr"), self._streams):
            current = getattr(sys, name)
            if isinstance(current, _pglTeeStream):
                current._copying = False
                if current._queue is self._queue: setattr(sys, name, original)
        if message: self._queue.put(("note", message))
        self._queue.put(None)
        self._thread.join(timeout=2)
        self._windowProcess = self._process
        self._process, self._thread, self._streams = None, None, None

    # ================================================================
    def close(self):
        """
        Close the window (stopping first if it is still copying), e.g. when the dialog that
        opened it closes. Where it was is saved for next time. Does nothing if it was already closed.
        """
        import json
        if self._process is not None: self.stop()
        process, self._windowProcess = self._windowProcess, None
        if process is None or process.poll() is not None: return
        try:
            process.stdin.write((json.dumps({"kind": "quit", "text": ""}) + "\n").encode("utf-8"))
            process.stdin.flush()
            process.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass

    # ================================================================
    def __enter__(self):
        self.start()
        return self

    # ================================================================
    def __exit__(self, excType, excValue, tb):
        self.stop("Finished" if excType is None else f"Stopped by {excType.__name__}: {excValue}")
        return False

    # ================================================================
    def _readWindow(self, process):
        """
        Background thread, until the window closes: print at the window's width (columns N W:
        N columns, an emoji takes W) until stop(), and call onCancel when its Cancel button is clicked
        """
        for line in process.stdout:
            words = line.decode("utf-8", "replace").split()
            if words == ["cancel"] and self.onCancel:
                try: self.onCancel()
                except Exception as error: pglMessages.warning(f"Cancel failed: {pglMessages.formatError(error)}", level=1)
            elif len(words) == 3 and words[0] == "columns" and self._process is process:
                try: pglMessages.lineLength, pglMessages.wideColumns = int(words[1]), float(words[2])
                except ValueError: continue
                self._widthReported.set()
        self._widthReported.set()

    # ================================================================
    def _forward(self):
        """
        Background thread: send queued text to the window as JSON lines, a batch at
        a time, until stop() (None) or the window goes away
        """
        import json, queue
        process, pending, open_ = self._process, self._queue, True
        while True:
            item = pending.get()
            batch, finished = [item], item is None
            # gather whatever else is waiting, so a burst of prints is one write
            while not finished:
                try: item = pending.get_nowait()
                except queue.Empty: break
                batch.append(item)
                finished = item is None
            if open_:
                try:
                    # each entry is (kind, text) for output, or (kind, dict) for the info bar
                    process.stdin.write("".join(json.dumps({"kind": kind, "text": text}) + "\n" for kind, text in (entry for entry in batch if entry is not None)).encode("utf-8"))
                    process.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    # the window was closed: keep draining the queue without sending
                    open_ = False
            if finished: break
        # finished: the window says so, and stays open (stdin too, so close() can close it)
        if open_:
            try:
                process.stdin.write((json.dumps({"kind": "finished", "text": ""}) + "\n").encode("utf-8"))
                process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass

    # ================================================================
    @staticmethod
    def _windowScript():
        """
        The log window's program, run with python -c (arguments: title, screen to avoid)
        """
        return r"""
import getpass, html, itertools, json, os, re, sys, threading, time
from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontDatabase, QTextCharFormat, QTextCursor
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QPushButton, QTextEdit, QVBoxLayout, QWidget
from PySide6.QtGui import QImage, QTextDocument, QTextImageFormat
from PySide6.QtCore import QUrl
import base64

title, avoidScreen = sys.argv[1], sys.argv[2]
cancellable = len(sys.argv) > 3 and sys.argv[3] == "1"
# no text smaller than the general settings' minimum (pgl.generalSettings(); this program cannot read them itself)
minimumTextSize = float(sys.argv[4]) if len(sys.argv) > 4 else 0
def textSizes(styleSheet):
    return re.sub(r"(font-size:\s*)(\d+(?:\.\d+)?)px", lambda match: f"{match.group(1)}{max(float(match.group(2)), minimumTextSize):g}px", styleSheet)
app = QApplication([sys.argv[0]])
# opened by a desktop app (PGL Launcher, see _pglDesktopApp): no Dock icon of its own on macOS,
# since keeping that in the Dock would keep Python rather than the app
if os.environ.get("PGL_DESKTOP_APP") and sys.platform == "darwin":
    try:
        from AppKit import NSApplication, NSApplicationActivationPolicyAccessory
        NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    except ImportError:
        pass

# one log window at a time: an earlier one (an earlier run, maybe from another kernel)
# is asked to close, and saves where it was, before this one opens
serverName = "pglLogWindow-" + getpass.getuser()
previous = QLocalSocket()
previous.connectToServer(serverName)
if previous.waitForConnected(500):
    previous.write(b"close\n"); previous.flush()
    previous.waitForDisconnected(3000)
QLocalServer.removeServer(serverName)
server = QLocalServer()
server.listen(serverName)
def onCloseRequest():
    connection = server.nextPendingConnection()
    if connection is not None: connection.readyRead.connect(app.quit)
server.newConnection.connect(onCloseRequest)

# where the window was moved and resized to is remembered for next time
# (macOS: ~/Library/Preferences/com.pgl.pglLogWindow.plist)
settings = QSettings("pgl", "pglLogWindow")
saveTimer = QTimer(); saveTimer.setSingleShot(True); saveTimer.setInterval(500)
def saveGeometry():
    if window.isVisible() and not window.isMinimized():
        settings.setValue("geometry", window.saveGeometry()); settings.sync()
saveTimer.timeout.connect(saveGeometry)
app.aboutToQuit.connect(saveGeometry)
# the width is reported again a moment after the window is resized (see reportWidth)
widthTimer = QTimer(); widthTimer.setSingleShot(True); widthTimer.setInterval(200)

class LogWindow(QWidget):
    def moveEvent(self, event):
        saveTimer.start(); super().moveEvent(event)
    def resizeEvent(self, event):
        saveTimer.start(); widthTimer.start(); super().resizeEvent(event)

window = LogWindow()
window.setWindowTitle(title)
window.setStyleSheet(textSizes(
    "QWidget#logWindow { background-color: #1e1f22; }"
    "QTextEdit { background-color: #1e1f22; color: #eaecef; border: none; padding: 6px; }"
    "QWidget#buttonBar { background-color: #26282c; border-top: 1px solid #3a3d42; }"
    "QWidget#infoBar { background-color: #26282c; border-bottom: 1px solid #3a3d42; }"
    "QLabel#infoLine { color: #ffffff; font-size: 17px; font-weight: bold; }"
    "QLabel#stateLine { color: #eaecef; font-size: 14px; }"
    "QLabel#messages { font-size: 15px; }"
    "QPushButton { background-color: #4a8cff; border: 1px solid #4a8cff; color: #ffffff; border-radius: 6px; padding: 7px 20px; font-size: 13px; min-width: 84px; }"
    "QPushButton:hover { background-color: #5a97ff; }"
    "QPushButton#copyButton { background-color: #34373c; border: 1px solid #3a3d42; color: #eaecef; }"
    "QPushButton#copyButton:hover { background-color: #3f4247; }"
    "QPushButton#cancelButton { background-color: #34373c; border: 1px solid #e5534b; color: #ff7b72; }"
    "QPushButton#cancelButton:hover { background-color: #3f4247; }"
    "QPushButton#cancelButton:disabled { border-color: #3a3d42; color: #9aa0a6; }"
))
window.setObjectName("logWindow")
layout = QVBoxLayout(window)
layout.setContentsMargins(0, 0, 0, 0)
layout.setSpacing(0)

# info bar: the run, its state, and important messages (pglMessages.status)
infoBar = QWidget()
infoBar.setObjectName("infoBar")
infoLayout = QVBoxLayout(infoBar)
infoLayout.setContentsMargins(14, 10, 14, 10)
infoLayout.setSpacing(4)
infoLine, stateLine, messageLabel = QLabel(), QLabel(), QLabel()
infoLine.setObjectName("infoLine"); stateLine.setObjectName("stateLine"); messageLabel.setObjectName("messages")
messageLabel.setTextFormat(Qt.RichText); stateLine.setTextFormat(Qt.RichText)
for label in (infoLine, stateLine, messageLabel):
    label.setWordWrap(True)
    infoLayout.addWidget(label)
infoBar.setVisible(False)
layout.addWidget(infoBar)

# a QTextEdit rather than a QPlainTextEdit, so it can show images (e.g. a task's display() after a run)
view = QTextEdit()
view.setReadOnly(True)
view.setAcceptRichText(False)
view.document().setMaximumBlockCount(200000)
font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
font.setPointSize(int(max(12, minimumTextSize)))
view.setFont(font)
layout.addWidget(view, 1)

# Close only closes this window: the run carries on, with its output still in the notebook
buttonBar = QWidget()
buttonBar.setObjectName("buttonBar")
buttons = QHBoxLayout(buttonBar)
buttons.setContentsMargins(24, 8, 24, 8)
# Copy: the output (or the part selected) to the clipboard, e.g. to paste an error elsewhere
copyButton = QPushButton("Copy")
copyButton.setObjectName("copyButton")
copyButton.setToolTip("Copy the output to the clipboard (only the selected part, when some is selected)")
def onCopyClicked():
    cursor = view.textCursor()
    text = cursor.selectedText().replace("\u2029", "\n") if cursor.hasSelection() else view.toPlainText()
    # images are object placeholders in the text
    app.clipboard().setText(text.replace("\ufffc", ""))
    copyButton.setText("Copied")
    QTimer.singleShot(1500, lambda: copyButton.setText("Copy"))
copyButton.clicked.connect(onCopyClicked)
buttons.addWidget(copyButton)
buttons.addStretch(1)
# Cancel (when the caller can stop its run): tells the caller, which stops at its next check
cancelButton = QPushButton("Cancel")
cancelButton.setObjectName("cancelButton")
cancelButton.setToolTip("Stop the run. It stops at its next check, e.g. after the current measurement.")
def onCancelClicked():
    sys.stdout.write("cancel\n"); sys.stdout.flush()
    cancelButton.setEnabled(False); cancelButton.setText("Cancelling…")
cancelButton.clicked.connect(onCancelClicked)
cancelButton.setVisible(cancellable)
buttons.addWidget(cancelButton)
closeButton = QPushButton("Close")
closeButton.setToolTip("Close this window. A run still going carries on, with its output in the notebook.")
closeButton.clicked.connect(app.quit)
buttons.addWidget(closeButton)
layout.addWidget(buttonBar)

# do not take the keyboard from the experiment (clicks still work), and stay on top of
# other windows while the run is going (dropped when it finishes)
window.setAttribute(Qt.WA_ShowWithoutActivating)
window.setWindowFlag(Qt.WindowDoesNotAcceptFocus)
window.setWindowFlag(Qt.WindowStaysOnTopHint)

# where it was last time, unless that screen is gone or is now the experiment's;
# otherwise the top right of a screen other than the experiment's, when there is one
screens = app.screens()
isAvoided = lambda screen: bool(avoidScreen) and avoidScreen.lower() in screen.name().lower()
others = [screen for screen in screens if not isAvoided(screen)]
saved = settings.value("geometry")
restored = saved is not None and window.restoreGeometry(saved)
if restored:
    savedScreen = app.screenAt(window.geometry().center())
    restored = savedScreen is not None and not (isAvoided(savedScreen) and others)
if not restored:
    area = (others or screens)[0].availableGeometry()
    width, height = min(1000, area.width() - 40), min(700, area.height() - 40)
    window.resize(width, height)
    window.move(area.right() - width - 20, area.top() + 20)

baseColors = {"out": "#eaecef", "err": "#ff7b72", "note": "#7ee787"}

# ANSI colors in printed text (e.g. pglMessages highlight, white on green): SGR codes
# set the color; other escape sequences (cursor movement...) are dropped
ansiPattern = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])")
ansiPalette = ["#1e1f22", "#ff7b72", "#2e9d4f", "#f2cc60", "#4a8cff", "#d2a8ff", "#56d4dd", "#eaecef"]
ansiBright = ["#6e7681", "#ffa198", "#56d364", "#f8e3a1", "#79c0ff", "#e2c5ff", "#87e6ee", "#ffffff"]
ansiState = {}

def ansiFormat(kind):
    state = ansiState.setdefault(kind, {"fg": None, "bg": None, "bold": False})
    textFormat = QTextCharFormat()
    textFormat.setForeground(QColor(state["fg"] or baseColors.get(kind, baseColors["out"])))
    if state["bg"]: textFormat.setBackground(QColor(state["bg"]))
    if state["bold"]: textFormat.setFontWeight(700)
    return textFormat

def applyAnsi(kind, codes):
    state = ansiState.setdefault(kind, {"fg": None, "bg": None, "bold": False})
    for code in [int(part) for part in codes.split(";") if part.isdigit()] or [0]:
        if code == 0: state.update(fg=None, bg=None, bold=False)
        elif code == 1: state["bold"] = True
        elif code == 22: state["bold"] = False
        elif 30 <= code <= 37: state["fg"] = ansiPalette[code - 30]
        elif 90 <= code <= 97: state["fg"] = ansiBright[code - 90]
        elif code == 39: state["fg"] = None
        elif 40 <= code <= 47: state["bg"] = ansiPalette[code - 40]
        elif 100 <= code <= 107: state["bg"] = ansiBright[code - 100]
        elif code == 49: state["bg"] = None

def append(kind, text):
    bar = view.verticalScrollBar()
    atBottom = bar.value() >= bar.maximum() - 4
    cursor = QTextCursor(view.document())
    cursor.movePosition(QTextCursor.End)
    if kind == "note": text = ("" if view.document().isEmpty() else "\n") + "=== " + text + " ===\n"
    position = 0
    for match in ansiPattern.finditer(text):
        if match.start() > position: cursor.insertText(text[position:match.start()], ansiFormat(kind))
        if match.group(2) == "m": applyAnsi(kind, match.group(1))
        position = match.end()
    if position < len(text): cursor.insertText(text[position:], ansiFormat(kind))
    if atBottom: bar.setValue(bar.maximum())

imageCount = itertools.count()

# an image (PNG drawn at 2x) on lines of its own, no wider than the view
def appendImage(encoded):
    image = QImage.fromData(base64.b64decode(encoded))
    if image.isNull(): return
    bar = view.verticalScrollBar()
    atBottom = bar.value() >= bar.maximum() - 4
    name = f"pgl-image-{next(imageCount)}"
    view.document().addResource(QTextDocument.ImageResource, QUrl(name), image)
    imageFormat = QTextImageFormat()
    imageFormat.setName(name)
    width = min(image.width() / 2, max(view.viewport().width() - 30, 200))
    imageFormat.setWidth(width)
    imageFormat.setHeight(image.height() * width / image.width())
    cursor = QTextCursor(view.document())
    cursor.movePosition(QTextCursor.End)
    if not cursor.atBlockStart(): cursor.insertText("\n")
    cursor.insertImage(imageFormat)
    cursor.insertText("\n")
    if atBottom: bar.setValue(bar.maximum())

# info bar state
levelColors = {0: "#eaecef", 1: "#f2cc60", 2: "#ff7b72"}
run = {"info": {}, "state": ("", 0), "progress": "", "start": None, "elapsed": None}
rolling, keyed = [], {}
# arrival counter so messages in the same second keep their order
arrival = itertools.count()

def colored(text, level, emphasize=False):
    if emphasize: return f'<span style="background-color:#2e9d4f; color:#ffffff; font-weight:bold">&nbsp;{html.escape(text)}&nbsp;</span>'
    return f'<span style="color:{levelColors.get(level, levelColors[0])}">{html.escape(text)}</span>'

def formatElapsed(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"

def refresh():
    info = run["info"]
    # task and subject first, then the rest in the order they were set
    labels = {"task": "", "subjectID": "subject ", "experiment": "", "run": "", "settings": "settings "}
    names = [name for name in labels if name in info] + [name for name in info if name not in labels]
    infoLine.setText("     ".join(labels.get(name, f"{name} ") + info[name] for name in names))
    parts = []
    state, stateLevel = run["state"]
    if state: parts.append(colored(state, stateLevel))
    elapsed = run["elapsed"] if run["start"] is None else time.monotonic() - run["start"]
    if elapsed is not None: parts.append(colored(formatElapsed(elapsed), 0))
    if run["progress"]: parts.append(colored(run["progress"], 0))
    stateLine.setText(" &nbsp;·&nbsp; ".join(parts))
    # newest message on top
    entries = sorted(rolling + list(keyed.values()), reverse=True)
    messageLabel.setText("<br>".join(colored(f"{stamp}  {text}", level, emphasize) for _, stamp, text, level, emphasize in entries))
    for label, show in ((infoLine, bool(info)), (stateLine, bool(parts)), (messageLabel, bool(entries))):
        label.setVisible(show)
    infoBar.setVisible(bool(info or parts or entries))

def onInfo(fields):
    run["info"] = fields
    refresh()

def onStatus(message):
    text, level, key, emphasize = message.get("text"), message.get("level", 0), message.get("key"), bool(message.get("emphasize"))
    if key == "state":
        run["state"] = (text or "", level)
        # the elapsed clock runs while the state is Running
        if text == "Running" and run["start"] is None: run["start"] = time.monotonic()
        elif text != "Running" and run["start"] is not None:
            run["elapsed"], run["start"] = time.monotonic() - run["start"], None
    elif key == "progress":
        run["progress"] = text or ""
    elif key:
        if text is None: keyed.pop(key, None)
        else: keyed[key] = (next(arrival), time.strftime("%H:%M:%S"), text, level, emphasize)
    elif text is None:
        rolling.clear()
    else:
        rolling.append((next(arrival), time.strftime("%H:%M:%S"), text, level, emphasize))
        del rolling[:-3]
    refresh()

clock = QTimer()
clock.timeout.connect(lambda: refresh() if run["start"] is not None else None)
clock.start(1000)

class Reader(QObject):
    received = Signal(str, str)
    image = Signal(str)
    info = Signal(dict)
    status = Signal(dict)
    closed = Signal()
    quit = Signal()

reader = Reader()
reader.received.connect(append)
reader.image.connect(appendImage)
reader.info.connect(onInfo)
reader.status.connect(onStatus)
def onClosed():
    # the run is over: an ordinary window again, so others can go in front of it
    window.setWindowTitle(title + " (finished)")
    cancelButton.setVisible(False)
    if window.windowHandle() is not None: window.windowHandle().setFlag(Qt.WindowStaysOnTopHint, False)
reader.closed.connect(onClosed)
# close(): the dialog that opened the window closed
reader.quit.connect(app.quit)

def read():
    for line in sys.stdin.buffer:
        try:
            message = json.loads(line)
            if message["kind"] == "info": reader.info.emit(message["text"])
            elif message["kind"] == "status": reader.status.emit(message["text"])
            elif message["kind"] == "image": reader.image.emit(message["text"])
            elif message["kind"] == "finished": reader.closed.emit()
            elif message["kind"] == "quit": reader.quit.emit()
            else: reader.received.emit(message["kind"], message["text"])
        except (ValueError, KeyError):
            pass
    reader.closed.emit()

# the width of the view, in columns of its font, goes back to pgl (on stdout), which prints
# at that width while the window is open: messages wrap to it and rules (e.g. the ❌ around
# warnings) span it. Also how many columns an emoji takes in this font.
reported = {}
def reportWidth():
    metrics = view.fontMetrics()
    columnWidth = max(metrics.horizontalAdvance("0" * 10) / 10, 1)
    wideColumns = max(metrics.horizontalAdvance(symbol * 10) / 10 for symbol in ("❌", "⚠️", "✅")) / columnWidth
    # room for the scroll bar is always kept, so the width does not change as it comes and goes
    room = view.contentsRect().width() - view.verticalScrollBar().sizeHint().width() - 2 * view.document().documentMargin() - 4
    width = (max(int(room // columnWidth), 20), round(wideColumns, 3))
    if reported.get("width") == width: return
    reported["width"] = width
    try:
        sys.stdout.write(f"columns {width[0]} {width[1]}\n"); sys.stdout.flush()
    except (OSError, ValueError):
        pass
widthTimer.timeout.connect(reportWidth)

threading.Thread(target=read, daemon=True).start()
window.show()
QTimer.singleShot(0, reportWidth)
exitCode = app.exec()
# Leave without Python's shutdown: closed during a run, the reader thread is still
# blocked reading stdin, and finalizing would abort ("Python quit unexpectedly").
# The geometry was already saved (aboutToQuit); close the server to remove its socket.
server.close()
sys.stdout.flush()
os._exit(exitCode)
"""


#####################################################################
# pglTraitsDialog: what gets called by the user. This rund
# pglTraitsDialogStandalone which runs outside the jupyter notebook
# to avoid crashy-conflicty behavior.
#####################################################################
class _pglProgressStream:
    """sys.stdout or sys.stderr while a _pglProgressWindow's work runs: what is printed goes to the window (through its signal, so from any thread)."""
    def __init__(self, signal, kind):
        self.signal, self.kind = signal, kind

    def write(self, text):
        if text: self.signal.emit(self.kind, str(text))
        return len(text or "")

    def flush(self): pass

    def isatty(self): return False


class _pglProgressWindow(QWidget):
    """A window that shows the progress of work running in a background thread, without blocking other windows.

    A heading, a status line, a progress bar, the latest message printed, the
    whole log (Show details), and Cancel. work(progress, stopRequested) does the
    work: progress(start, end, status) begins a step spanning start to end of the
    bar (0 to 1) and shows status; percentages it prints (pglProgress, tqdm) move
    the bar within the step. progress(start, end, status, dismiss=True) begins a step
    whose stopping stops nothing that matters (e.g. waiting for GitHub, whose build
    goes on): Cancel says Dismiss and closes the window. stopRequested() is True once Cancel is pressed, and
    work stops at its next safe point. work returns (lines, outcome): lines are
    the summary shown when it ends, outcome "done", "stopped" or "failed".
    Everything printed while it runs is kept in the log (shown at once if it
    fails). Cancel becomes Dismiss when the work ends.

    geometryKey: where the window was moved and resized to, and whether its
    details were shown, are remembered under this name (QSettings), and it
    opens that way next time, unless that screen is gone.

    Example:
        window = _pglProgressWindow("Upload to database", "Uploading 2 sessions", work, geometryKey="pglUploadWindow")
        window.show()
    """
    output = Signal(str, str)
    ended = Signal(object)
    progressed = Signal(float, float, str, bool)
    # a progress bar printed by pglProgress ("  45% [####   ]") or tqdm (" 45%|####   |")
    PERCENT = re.compile(r"(\d{1,3})%\s*[\[|]")
    ANSI = re.compile(r"\x1b\[[0-9;]*m")

    # =====================================================================
    def __init__(self, title, heading, work, parent=None, geometryKey=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QProgressBar, QPlainTextEdit
        self.work = work
        self.step = (0.0, 1.0)
        self.stopping, self.running = False, False
        self.pending = ""
        self.setWindowTitle(title)
        self.setObjectName("progressWindow")
        self.setStyleSheet(_pglTextSizes("""
            QWidget#progressWindow { background-color: #1e1f22; }
            QLabel { color: #d6d9de; font-size: 13px; }
            QLabel#progressHeading { color: #ffffff; font-size: 16px; font-weight: bold; }
            QLabel#progressDetail { color: #9aa0a6; font-size: 12px; }
            QLabel#progressDone { color: #7ee787; font-weight: bold; }
            QLabel#progressStopped { color: #e3b341; font-weight: bold; }
            QLabel#progressFailed { color: #ff7b72; font-weight: bold; }
            QProgressBar { background-color: #2b2d31; border: 1px solid #3a3d42; border-radius: 5px; height: 12px; text-align: center; color: transparent; }
            QProgressBar::chunk { background-color: #2f6fec; border-radius: 4px; }
            QPlainTextEdit { background-color: #26282c; color: #d6d9de; border: 1px solid #3a3d42; font-family: Menlo, Monaco, monospace; font-size: 11px; }
            QPushButton { background-color: #34373c; color: #eaecef; border: 1px solid #6b7078; border-radius: 6px; padding: 5px 14px; font-size: 13px; }
            QPushButton:hover { background-color: #43464c; }
            QPushButton:disabled { color: #9aa0a6; border-color: #44474d; }
            QPushButton#progressLink { background: transparent; border: none; color: #79c0ff; padding: 0; }
        """))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(8)
        self.heading = QLabel(heading)
        self.heading.setObjectName("progressHeading")
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        self.status = QLabel("Starting…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        layout.addWidget(self.bar)
        self.detail = QLabel("")
        self.detail.setObjectName("progressDetail")
        self.detail.setMinimumWidth(10)
        self.detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(self.detail)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.summary.hide()
        layout.addWidget(self.summary)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        from PySide6.QtGui import QFontDatabase
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.log.setMinimumHeight(180)
        # what the work prints is as wide as the log (pglMessages.setThreadWidth; measured on the window while the log is hidden)
        self.columns = (100, 2.0)
        self.log.hide()
        layout.addWidget(self.log, stretch=1)
        buttons = QHBoxLayout()
        self.detailsButton = QPushButton("Show details")
        self.detailsButton.setObjectName("progressLink")
        self.detailsButton.setCursor(Qt.PointingHandCursor)
        self.detailsButton.clicked.connect(lambda: self.showDetails(self.log.isHidden()))
        buttons.addWidget(self.detailsButton)
        buttons.addStretch()
        self.cancelButton = QPushButton("Cancel")
        self.cancelButton.clicked.connect(self.cancelOrClose)
        buttons.addWidget(self.cancelButton)
        layout.addLayout(buttons)
        self.resize(560, 10)
        self.output.connect(self.received)
        self.ended.connect(self.finish)
        self.progressed.connect(self.setStep)
        # moves and resizes are saved half a second after they stop (and on close)
        self.settings = QSettings("pgl", geometryKey) if geometryKey else None
        self.saveTimer = QTimer(self)
        self.saveTimer.setSingleShot(True)
        self.saveTimer.setInterval(500)
        self.saveTimer.timeout.connect(self.rememberGeometry)
        self.restoreSavedGeometry()

    # =====================================================================
    def restoreSavedGeometry(self):
        """Open where the window was last moved and resized to (geometryKey), with its details shown if they were."""
        if self.settings is None: return
        saved = self.settings.value("geometry")
        if saved is None: return
        details = str(self.settings.value("details", False)).lower() == "true"
        before = self.saveGeometry()
        if details: self.showDetails(True)
        restored = self.restoreGeometry(saved)
        # the screen it was on is gone: the default size and place
        if not restored or QApplication.screenAt(self.geometry().center()) is None:
            if details: self.showDetails(False)
            self.restoreGeometry(before)

    # =====================================================================
    def rememberGeometry(self):
        """Remember where the window is and its size, with whether its details are shown, for next time (geometryKey)."""
        if self.settings is None or not self.isVisible() or self.isMinimized(): return
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("details", self.log.isVisible())
        self.settings.sync()

    # =====================================================================
    def moveEvent(self, event):
        if self.settings is not None: self.saveTimer.start()
        super().moveEvent(event)

    # =====================================================================
    def resizeEvent(self, event):
        if self.settings is not None: self.saveTimer.start()
        super().resizeEvent(event)
        self._measureColumns()

    # =====================================================================
    def _measureColumns(self):
        """The log's width in columns, for what the work prints (the window's, less its margins, while the log is hidden)."""
        margins = self.layout().contentsMargins() if self.layout() is not None else None
        self.columns = _pglTextColumns(self.log, None if self.log.isVisible() else self.width() - (margins.left() + margins.right() if margins else 0))

    # =====================================================================
    def start(self):
        """Run the work in a background thread, with what it prints shown here."""
        import threading
        self.running = True
        sys.stdout, sys.stderr = _pglProgressStream(self.output, "out"), _pglProgressStream(self.output, "err")
        self._measureColumns()

        def run():
            pglMessages.setThreadWidth(lambda: self.columns)
            try:
                result = self.work(lambda start, end, status, dismiss=False: self.progressed.emit(float(start), float(end), str(status), bool(dismiss)), lambda: self.stopping)
            except Exception as error:
                self.output.emit("err", "".join(traceback.format_exception(type(error), error, error.__traceback__)))
                result = ([f"Stopped by an error: {type(error).__name__}: {error}"], "failed")
            self.ended.emit(result)
        threading.Thread(target=run, name="pglProgressWindow", daemon=True).start()

    # =====================================================================
    def setStep(self, start, end, status, dismiss=False):
        """A step begins: the bar at start, status under it. dismiss: stopping it stops nothing that matters (e.g. waiting for GitHub
        to build something, which goes on): Cancel says Dismiss, and pressing it closes the window (the work stops at its next check)."""
        self.step, self.stepStatus = (start, end), status
        self.dismiss = dismiss
        if not self.stopping: self.cancelButton.setText("Dismiss" if dismiss else "Cancel")
        self.bar.setValue(int(round(1000 * start)))
        self.status.setText(status + (" (stopping after this step)" if self.stopping else ""))
        self.fitHeight()

    # =====================================================================
    # room left below the text when the window grows to fit it (fitHeight)
    FIT_MARGIN = 16

    def fitHeight(self):
        """Grow the window to show all its text as it wraps (a long status, the summary when it ends), never making it shorter."""
        layout = self.layout()
        if layout is None: return
        layout.activate()
        needed = (layout.totalHeightForWidth(self.width()) if layout.hasHeightForWidth() else layout.totalSizeHint().height()) + self.FIT_MARGIN
        if needed > self.height(): self.resize(self.width(), needed)

    # =====================================================================
    def received(self, kind, text):
        """Printed text: whole lines go in the log (not progress bars), the latest is shown under the bar, and percentages move the bar."""
        self.pending += self.ANSI.sub("", text)
        lines = self.pending.split("\n")
        self.pending = lines.pop()
        # a line being redrawn (\r) shows only what it was last drawn as
        for line in lines + [self.pending]:
            shown = line.split("\r")[-1].rstrip()
            if not shown.strip(): continue
            percent = self.PERCENT.search(shown)
            if percent:
                start, end = self.step
                self.bar.setValue(int(round(1000 * (start + (end - start) * min(int(percent.group(1)), 100) / 100))))
            self.detail.setText(self.detail.fontMetrics().elidedText(shown.strip(), Qt.ElideRight, max(self.detail.width(), 100)))
        for line in lines:
            shown = line.split("\r")[-1].rstrip()
            if shown.strip() and not self.PERCENT.search(shown): self.log.appendPlainText(shown)

    # =====================================================================
    def finish(self, result):
        """The work has ended: show its outcome and summary; Cancel becomes Dismiss (dismissed: the window closes)."""
        lines, outcome = result
        self.running = False
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        if getattr(self, "dismissed", False):
            for line in lines: pglMessages.print(line)
            self.close()
            return
        if self.pending.strip(): self.log.appendPlainText(self.pending.split("\r")[-1])
        self.pending = ""
        if outcome == "done": self.bar.setValue(1000)
        self.status.setObjectName({"done": "progressDone", "stopped": "progressStopped"}.get(outcome, "progressFailed"))
        self.status.setText({"done": "Finished", "stopped": "Stopped"}.get(outcome, "Finished with errors"))
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.detail.hide()
        self.summary.setText("\n".join(lines))
        self.summary.setVisible(bool(lines))
        if outcome == "failed": self.showDetails(True)
        self.fitHeight()
        self.cancelButton.setText("Dismiss")
        self.cancelButton.setEnabled(True)
        self.cancelButton.setDefault(True)
        # it has stopped: the window says so, so the note that it is waiting goes
        box, self.stoppingBox = getattr(self, "stoppingBox", None), None
        if box is not None:
            try: box.close()
            except RuntimeError: pass  # closed already
        self.raise_()

    # =====================================================================
    def showDetails(self, show):
        self.log.setVisible(show)
        self.detailsButton.setText("Hide details" if show else "Show details")
        # back to its compact height (the layout first takes the log out of its minimum size)
        if not show:
            self.layout().activate()
            self.resize(self.width(), self.minimumSizeHint().height())
        self.layout().activate()
        self._measureColumns()

    # =====================================================================
    def cancelOrClose(self):
        if not self.running: return self.close()
        self.stopping = True
        # a step that may be dismissed: the window goes now, and closes once the work has stopped (finish)
        if getattr(self, "dismiss", False):
            self.dismissed = True
            self.hide()
            return
        self.cancelButton.setText("Stopping…")
        self.cancelButton.setEnabled(False)
        self.status.setText(self.status.text() + " (stopping after this step)")
        # it stops only between steps: if still waiting a while later, say what for (showStoppingNote)
        QTimer.singleShot(self.STOPPING_NOTE_MS, self.showStoppingNote)

    # =====================================================================
    # how long after Cancel the work may still be finishing its step before a note says what it waits for
    STOPPING_NOTE_MS = 5_000

    def showStoppingNote(self):
        """Still stopping (Cancel pressed STOPPING_NOTE_MS ago): say what it waits for (e.g. a session being saved), in a
        note that does not block the window and closes when it has stopped (finish)."""
        if not self.running or not self.stopping or getattr(self, "stoppingBox", None) is not None: return
        step = (getattr(self, "stepStatus", "") or "").rstrip("…. ")
        box = QMessageBox(QMessageBox.Information, "Stopping", "Waiting for the current step to finish before stopping.", QMessageBox.Ok, self)
        box.setInformativeText((f"{step}.\n\n" if step else "") + "A step is never cut short, so nothing is left half done; nothing after it is done. "
                               "This window says when it has stopped.")
        box.setWindowModality(Qt.NonModal)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.show()
        self.stoppingBox = box

    # =====================================================================
    def closeEvent(self, event):
        # closing while it works asks it to stop, keeping the window to show where it stopped
        if self.running:
            self.cancelOrClose()
            event.ignore()
            return
        self.saveTimer.stop()
        self.rememberGeometry()
        super().closeEvent(event)


class _pglAccessibilityDialog(QDialog):
    """Explains that macOS has not given keyboard access, and walks the user through giving it (pglDialogs.accessibilityDialog).

    Like an installer's permission step: why it is needed, then three steps,
    open the settings, turn the app on, come back, with a status line that
    changes once the permission is given (checked every second), which
    enables Continue. Accepted with Continue, rejected with Cancel.

    atStart: asked as PGL Launcher opens, rather than for a run: Continue
    opens the launcher, and Not now opens it anyway (Run asks again).
    """
    CHECK_MS = 1000

    # =====================================================================
    def __init__(self, parent=None, atStart=False):
        super().__init__(parent)
        self.atStart = atStart
        import platform
        from .pglKeyboardMouse import pglKeyboardMouse
        self.keyboard = pglKeyboardMouse
        appName, self.appPath = pglKeyboardMouse.accessibilityApp()
        appName = appName or "the app you started pgl from"
        launcher = _pglDesktopApp.current()
        # System Settings from macOS 13 (Ventura); System Preferences before
        macVersion = platform.mac_ver()[0]
        major = int(macVersion.split(".")[0]) if macVersion[:1].isdigit() else 13
        settingsApp = "System Settings" if major >= 13 else "System Preferences"

        self.setWindowTitle("Keyboard access")
        self.setModal(True)
        self.setStyleSheet(_pglTextSizes("""
            QDialog { background-color: #1e1f22; }
            QLabel { color: #d6d9de; font-size: 13px; }
            QLabel#accessTitle { color: #ffffff; font-size: 19px; font-weight: bold; }
            QLabel#accessStepNumber { color: #ffffff; background-color: #4a8cff; border-radius: 12px; font-weight: bold; }
            QLabel#accessStepTitle { color: #ffffff; font-weight: bold; }
            QLabel#accessNote { color: #9aa0a6; font-size: 12px; }
            QLabel#accessWaiting { color: #e3b341; font-weight: bold; }
            QLabel#accessGranted { color: #7ee787; font-weight: bold; }
            QFrame#accessRule { background-color: #3a3d42; border: none; }
            QPushButton { background-color: #34373c; color: #eaecef; border: 1px solid #6b7078; border-radius: 6px; padding: 5px 14px; font-size: 13px; }
            QPushButton:hover { background-color: #43464c; }
            QPushButton:disabled { color: #9aa0a6; border-color: #44474d; }
            QPushButton#accessPrimary { background-color: #2f6fec; border-color: #2f6fec; color: #ffffff; }
            QPushButton#accessPrimary:hover { background-color: #4a8cff; }
            QPushButton#accessPrimary:disabled { background-color: #2b3a55; border-color: #2b3a55; color: #8a93a3; }
        """))

        outer = QHBoxLayout(self)
        outer.setContentsMargins(24, 22, 24, 18)
        outer.setSpacing(20)
        # the app's icon at the left, as an installer shows its own
        icon = QLabel()
        appIcon = (launcher or _pglDesktopApp.LAUNCHER).icon()
        if not appIcon.isNull(): icon.setPixmap(appIcon.pixmap(88, 88))
        icon.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        outer.addWidget(icon, alignment=Qt.AlignTop)

        column = QVBoxLayout()
        column.setSpacing(10)
        outer.addLayout(column, stretch=1)
        title = QLabel(f"Allow {appName} to read the keyboard")
        title.setObjectName("accessTitle")
        title.setWordWrap(True)
        column.addWidget(title)
        why = QLabel(f"PGL reads the subject's key presses with precise timing, and keeps the response keys from reaching "
                     f"other apps during a run. macOS allows that only for apps turned on under Privacy & Security ▸ "
                     f"Accessibility, and {appName} is not turned on yet" + (". Give the permission now, so runs can start." if atStart else ", so the run has not started."))
        why.setWordWrap(True)
        column.addWidget(why)
        column.addWidget(self.rule())

        # step 1: open the settings
        openButton = QPushButton(f"Open Accessibility Settings")
        openButton.clicked.connect(self.openSettings)
        column.addLayout(self.step(1, "Open the Accessibility settings",
                                   f"In {settingsApp}: Privacy & Security ▸ Accessibility. (You may also see a macOS dialog asking about "
                                   f"{appName}. Click Deny or Open System Settings, either is fine; it doesn't affect turning {appName} on.)", openButton))
        # step 2: turn the app on
        home = lambda path: str(path).replace(str(Path.home()), "~", 1)
        if launcher is not None:
            # the launcher's program is Python, which macOS checks too: both need to be on
            program = pglKeyboardMouse.accessibilityProgram()
            heading = f"Turn on {appName} (and {program}) in Accessibility settings"
            detail = f"Turn on the switches beside {appName} and {program}. You may need to enter your password."
            if self.appPath:
                detail += (f" If one is not in the list, click + and choose {Path(self.appPath).name} from {home(Path(self.appPath).parent)}, "
                           f"or for {program} press ⌘⇧G and enter {home(os.path.realpath(sys.executable))}.")
        else:
            heading = f"Turn on {appName} in Accessibility settings"
            detail = f"Turn on the switch beside {appName}. You may need to enter your password."
            if self.appPath: detail += f" If it is not in the list, click + and choose {Path(self.appPath).name}."
        column.addLayout(self.step(2, heading, detail))
        # step 3: come back
        self.status = QLabel()
        self.status.setWordWrap(True)
        column.addLayout(self.step(3, "Come back here", "This window notices when the permission is given, then Continue " + ("opens the launcher." if atStart else "starts the run."), None, self.status))
        column.addWidget(self.rule())

        buttons = QHBoxLayout()
        note = QLabel("The permission is asked for once per app.")
        note.setObjectName("accessNote")
        buttons.addWidget(note, stretch=1)
        cancel = QPushButton("Not now" if atStart else "Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.continueButton = QPushButton("Continue")
        self.continueButton.setObjectName("accessPrimary")
        self.continueButton.clicked.connect(self.accept)
        buttons.addWidget(self.continueButton)
        column.addLayout(buttons)

        self.setFixedWidth(620)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.check)
        self.timer.start(self.CHECK_MS)
        self.check()

    # =====================================================================
    @staticmethod
    def rule():
        line = QFrame()
        line.setObjectName("accessRule")
        line.setFixedHeight(1)
        return line

    # =====================================================================
    @staticmethod
    def step(number, heading, detail, button=None, status=None):
        """A numbered step: its number in a circle, a bold heading, the detail below, and a button (or a status line) under that."""
        row = QHBoxLayout()
        row.setSpacing(12)
        circle = QLabel(str(number))
        circle.setObjectName("accessStepNumber")
        circle.setFixedSize(24, 24)
        circle.setAlignment(Qt.AlignCenter)
        row.addWidget(circle, alignment=Qt.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(4)
        headingLabel = QLabel(heading)
        headingLabel.setObjectName("accessStepTitle")
        text.addWidget(headingLabel)
        detailLabel = QLabel(detail)
        detailLabel.setWordWrap(True)
        text.addWidget(detailLabel)
        if button is not None: text.addWidget(button, alignment=Qt.AlignLeft)
        if status is not None: text.addWidget(status)
        row.addLayout(text, stretch=1)
        return row

    # =====================================================================
    def openSettings(self):
        # listing the app under Accessibility first leaves only its switch to turn on
        self.keyboard.requestAccessibilityPermission()
        if not self.keyboard.openAccessibilitySettings():
            self.status.setText("Could not open the settings: open System Settings ▸ Privacy & Security ▸ Accessibility yourself.")

    # =====================================================================
    def check(self):
        """Show whether the permission has been given, enabling Continue once it has."""
        granted = self.keyboard.hasAccessibilityPermission()
        self.status.setObjectName("accessGranted" if granted else "accessWaiting")
        self.status.setText(f"✓ Permission given. Click Continue to {'open the launcher' if self.atStart else 'start the run'}." if granted else "Waiting for the permission…")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.continueButton.setEnabled(granted)
        if granted:
            self.timer.stop()
            self.continueButton.setDefault(True)
            # bring this window back in front of the settings
            self.raise_()
            self.activateWindow()


# ============================================================================
# Choosing a folder (pglDialogs.chooseFolder), perhaps on another computer
# ============================================================================
# how notices (pglDialogs.confirm's notices=) look, by level, on the dialogs' dark gray: red severe, yellow a warning, blue information,
# a note plain (the confirm program, a separate process, has its own copy)
_PGL_NOTICE_STYLES = {"severe": "color: #ff7b72; font-weight: bold;", "warning": "color: #e3b341; font-weight: bold;",
                      "info": "color: #79c0ff; font-weight: bold;", "note": "color: #eaecef;"}


def _pglFolderProblem(folder, folderState, where):
    """(problem, missing) for a folder chosen (see pglDialogs.chooseFolder's folderState): problem says why it cannot be used (None if it
    can), missing whether it has to be made first (which can be)."""
    try: state = folderState(folder)
    except Exception as error: return f"{folder} could not be looked at on {where}: {pglMessages.formatError(error)}", False
    user = state.get("user") or "you"
    if state.get("state") == "file": return f"{folder} is a file on {where}, not a folder: choose another.", False
    if state.get("state") == "folder": return (None if state.get("writable") else f"{user} may not write in {folder} on {where}: choose another."), False
    if not state.get("writable"): return f"{folder} does not exist on {where}, and {user} may not make it there (in {state.get('nearest') or 'the folder above it'}): choose another.", False
    return None, True


def _pglFolderStyle(dialog):
    """Light text on dark gray for the folder dialogs, whatever their parent's style or the system's appearance (as the settings
    dialog): every kind of text they show colored, grayed-out text still light enough to read."""
    dialog.setPalette(_pglTraitsDialog._darkPalette())
    dialog.setStyleSheet(_pglTextSizes("""
        QDialog { background-color: #1e1f22; }
        QLabel, QRadioButton, QCheckBox { color: #eaecef; font-size: 14px; background: transparent; }
        QRadioButton:disabled, QCheckBox:disabled, QLabel:disabled { color: #9aa0a6; }
        QCheckBox::indicator, QRadioButton::indicator { width: 16px; height: 16px; border: 1px solid #8a8f98; background-color: #2b2d31; }
        QCheckBox::indicator { border-radius: 4px; }
        QRadioButton::indicator { border-radius: 9px; }
        QCheckBox::indicator:checked { background-color: #4a8cff; border-color: #4a8cff; }
        QRadioButton::indicator:checked { background-color: qradialgradient(cx: 0.5, cy: 0.5, radius: 0.5, fx: 0.5, fy: 0.5, stop: 0 #ffffff, stop: 0.35 #ffffff, stop: 0.45 #4a8cff, stop: 1 #4a8cff); border-color: #4a8cff; }
        QCheckBox::indicator:disabled, QRadioButton::indicator:disabled { background-color: #232427; border-color: #4a4d53; }
        QCheckBox::indicator:checked:disabled { background-color: #4a4d53; border-color: #4a4d53; }
        QLineEdit { background-color: #2b2d31; color: #eaecef; border: 1px solid #3a3d42; border-radius: 6px; padding: 3px 8px; font-size: 14px; }
        QLineEdit:disabled { background-color: #26282c; color: #9aa0a6; }
        QPlainTextEdit, QTreeWidget { background-color: #2b2d31; color: #eaecef; border: 1px solid #3a3d42; border-radius: 6px; font-size: 14px; }
        QTreeWidget::item:selected { background-color: #3d6fd1; color: #ffffff; }
        QPushButton { background-color: #34373c; color: #eaecef; border: 1px solid #6b7078; border-radius: 6px; padding: 5px 16px; font-size: 14px; }
        QPushButton:hover { background-color: #43464c; }
        QPushButton:default { background-color: #2f6fec; border-color: #2f6fec; color: #ffffff; }
        QPushButton:disabled { color: #9aa0a6; border-color: #44474d; }
        QMessageBox QLabel { color: #eaecef; font-size: 15px; }
    """))


class _pglFolderBrowser(QDialog):
    """Find a folder by opening folders, perhaps on another computer: listFolders(path) gives the names of the folders in path, asked as
    each is opened. roots are the folders shown first (e.g. the home folder and /); the first is opened. path is the one chosen."""

    def __init__(self, title, listFolders, roots, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        _pglFolderStyle(self)
        self.listFolders, self.path = listFolders, ""
        layout = QVBoxLayout(self)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        layout.addWidget(self.tree, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Folder:"))
        self.edit = QLineEdit()
        row.addWidget(self.edit, 1)
        layout.addLayout(row)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel, choose = QPushButton("Cancel"), QPushButton("Choose")
        choose.setDefault(True)
        cancel.clicked.connect(self.reject)
        choose.clicked.connect(self._choose)
        buttons.addWidget(cancel)
        buttons.addWidget(choose)
        layout.addLayout(buttons)
        self.tree.itemExpanded.connect(self._open)
        self.tree.currentItemChanged.connect(lambda item, previous: item is not None and item.data(0, Qt.UserRole) and self.edit.setText(item.data(0, Qt.UserRole)))
        for index, root in enumerate(roots):
            item = self._item(root, root, None)
            if index == 0:
                item.setExpanded(True)
                self.tree.setCurrentItem(item)
        self.resize(560, 520)

    # ========================================================================
    def _item(self, label, path, parent):
        """A folder's row (path in its data), with a stand-in child so it can be opened before its folders are asked for."""
        item = QTreeWidgetItem([label])
        item.setData(0, Qt.UserRole, path)
        item.addChild(QTreeWidgetItem(["…"]))
        if parent is None: self.tree.addTopLevelItem(item)
        else: parent.addChild(item)
        return item

    # ========================================================================
    def _open(self, item):
        """Opening a folder asks for the folders in it (once)."""
        if item.data(0, Qt.UserRole + 1): return
        item.setData(0, Qt.UserRole + 1, True)
        item.takeChildren()
        path = item.data(0, Qt.UserRole)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try: names = self.listFolders(path)
        except Exception as error: names, problem = [], f"(could not look in it: {pglMessages.formatError(error)})"
        else: problem = None if names else "(no folders in it)"
        finally: QApplication.restoreOverrideCursor()
        for folderName in names: self._item(folderName, path.rstrip("/") + "/" + folderName, item)
        if problem:
            note = QTreeWidgetItem([problem])
            note.setFlags(Qt.ItemFlag.NoItemFlags)
            item.addChild(note)

    # ========================================================================
    def _choose(self):
        self.path = self.edit.text().strip().rstrip("/") or "/"
        self.accept()


class _pglFolderChooser(QDialog):
    """pglDialogs.chooseFolder's dialog: a choice of folders, another typed or found (Browse…), and a link to it in the home folder."""

    def __init__(self, title, summary, options, current, details, notices, listFolders, home, linkAt, insideHome, pathProblem, folderState=None, makeFolder=None, where="this computer", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        _pglFolderStyle(self)
        self.insideHome, self.pathProblem, self.listFolders, self.home, self.chosen = insideHome, pathProblem, listFolders, home, None
        self.folderState, self.makeFolder, self.where = folderState, makeFolder, where
        layout = QVBoxLayout(self)
        heading = QLabel(summary)
        heading.setWordWrap(True)
        heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.setStyleSheet(_pglTextSizes("color: #ffffff; font-size: 15px; font-weight: 600;"))
        layout.addWidget(heading)
        for text, level in notices or []:
            notice = QLabel(text)
            notice.setWordWrap(True)
            notice.setTextFormat(Qt.TextFormat.PlainText)
            notice.setStyleSheet(_pglTextSizes(_PGL_NOTICE_STYLES.get(level, _PGL_NOTICE_STYLES["warning"]) + " font-size: 15px;"))
            layout.addWidget(notice)
        self.group, self.radios = QButtonGroup(self), []
        for folder, label in options:
            radio = QRadioButton(label + ("  (now)" if folder == current else ""))
            radio.setChecked(folder == current)
            self.group.addButton(radio)
            self.radios.append((radio, folder))
            layout.addWidget(radio)
        other = QHBoxLayout()
        self.otherRadio = QRadioButton("Another folder:")
        self.group.addButton(self.otherRadio)
        self.otherEdit = QLineEdit()
        self.otherEdit.setPlaceholderText("a full path, e.g. /data/pgl")
        other.addWidget(self.otherRadio)
        other.addWidget(self.otherEdit, 1)
        if listFolders is not None:
            browse = QPushButton("Browse…")
            browse.setAutoDefault(False)
            browse.clicked.connect(self._browse)
            other.addWidget(browse)
        layout.addLayout(other)
        if not any(radio.isChecked() for radio, _ in self.radios):
            self.otherRadio.setChecked(True)
            self.otherEdit.setText(current)
        linkRow = QHBoxLayout()
        self.linkCheck = QCheckBox("Make a link to it in the home folder:")
        self.linkCheck.setChecked(bool(linkAt))
        self.linkEdit = QLineEdit(linkAt or "~/data/pgl")
        linkRow.addWidget(self.linkCheck)
        linkRow.addWidget(self.linkEdit, 1)
        layout.addLayout(linkRow)
        self.problem = QLabel("")
        self.problem.setStyleSheet(_pglTextSizes("color: #ff7b72; font-size: 14px; font-weight: 600;"))
        self.problem.setWordWrap(True)
        layout.addWidget(self.problem)
        if details:
            text = QPlainTextEdit(details)
            text.setReadOnly(True)
            text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
            text.setMinimumHeight(160)
            layout.addWidget(text, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel, use = QPushButton("Cancel"), QPushButton("Use this folder")
        use.setDefault(True)
        cancel.clicked.connect(self.reject)
        use.clicked.connect(self._use)
        buttons.addWidget(cancel)
        buttons.addWidget(use)
        layout.addLayout(buttons)
        self.group.buttonToggled.connect(lambda *args: self._refresh())
        self.otherEdit.textEdited.connect(lambda text: (self.otherRadio.setChecked(True), self._refresh()))
        self.linkCheck.toggled.connect(lambda *args: self._refresh())
        self._refresh()
        self.resize(720, 560)

    # ========================================================================
    def _folder(self):
        """The folder chosen now ("" the home folder's own choice)."""
        if self.otherRadio.isChecked(): return self.otherEdit.text().strip().rstrip("/")
        return next((folder for radio, folder in self.radios if radio.isChecked()), None)

    # ========================================================================
    def _refresh(self):
        """A link is offered only for a folder outside the home folder."""
        folder = self._folder()
        outside = folder is not None and folder != "" and not self.insideHome(folder)
        self.linkCheck.setText("Make a link to it in the home folder:" if outside or not folder else "No link needed: it is in the home folder")
        self.linkCheck.setEnabled(outside)
        self.linkEdit.setEnabled(outside and self.linkCheck.isChecked())
        self.problem.setText("")

    # ========================================================================
    def _browse(self):
        browser = _pglFolderBrowser(self.windowTitle() + ": find a folder", self.listFolders, [root for root in (self.home, "/") if root], parent=self)
        if browser.exec() == QDialog.DialogCode.Accepted and browser.path:
            self.otherEdit.setText(browser.path)
            self.otherRadio.setChecked(True)
            self._refresh()

    # ========================================================================
    def _use(self):
        folder = self._folder()
        if folder is None: return self.problem.setText("Choose a folder.")
        if self.otherRadio.isChecked() and self.pathProblem(folder): return self.problem.setText(self.pathProblem(folder))
        if self.otherRadio.isChecked() and self.folderState is not None and not self._folderReady(folder): return
        linkAt = self.linkEdit.text().strip().rstrip("/") if self.linkCheck.isEnabled() and self.linkCheck.isChecked() else ""
        if linkAt and self.pathProblem(linkAt): return self.problem.setText("The link: " + self.pathProblem(linkAt))
        self.chosen = (folder, linkAt)
        self.accept()

    # ========================================================================
    def _folderReady(self, folder):
        """Whether the folder typed or found can be used: a folder that can be written, or a missing one, made once asked (Make it).
        If not, it says why under the choices."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try: problem, missing = _pglFolderProblem(folder, self.folderState, self.where)
        finally: QApplication.restoreOverrideCursor()
        if problem:
            self.problem.setText(problem)
            return False
        if not missing: return True
        ask = QMessageBox(self)
        _pglFolderStyle(ask)
        ask.setWindowTitle(self.windowTitle())
        ask.setTextFormat(Qt.TextFormat.PlainText)
        ask.setText(f"{folder} does not exist on {self.where}. Make it?")
        make = ask.addButton("Make it", QMessageBox.ButtonRole.AcceptRole)
        ask.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        ask.setDefaultButton(make)
        ask.exec()
        if ask.clickedButton() is not make: return False
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try: self.makeFolder(folder)
        except Exception as error:
            self.problem.setText(f"{folder} could not be made on {self.where}: {pglMessages.formatError(error)}")
            return False
        finally: QApplication.restoreOverrideCursor()
        return True


class pglDialogs:
    # ========================================================================
    # ================================================================
    @staticmethod
    def _bringToFront(window):
        """Bring window in front of other windows, this program's and others' (e.g. the notebook it was opened from), without keeping
        it there: other windows come in front of it when they are activated. On macOS this program is made the active one."""
        window.raise_()
        window.activateWindow()
        if sys.platform == "darwin":
            try:
                from AppKit import NSApplication
                NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            except Exception:
                pass  # brought in front within this program only

    @staticmethod
    def _insideMirroredWindow():
        import os

        return bool(os.environ.get("PGL_DIALOG_FRAME_DIRECTORY")) and QApplication.instance() is not None

    # ========================================================================
    @staticmethod
    def _announceDialog(request, label="dialog"):
        """Print which window is waiting for an answer before it opens.

        request is the dialog's request (dict, JSON text, or JSON file path);
        its title names the window. A dialog hidden behind other windows or
        on another display is then obvious from the notebook output.
        """
        import json
        from .pglMessages import pglMessages

        title = None
        try:
            if isinstance(request, (str, Path)) and Path(request).is_file(): request = Path(request).read_text(encoding="utf-8")
            if isinstance(request, str): request = json.loads(request)
            if isinstance(request, dict) and isinstance(request.get("title"), str) and request["title"].strip(): title = request["title"]
        except (OSError, ValueError):
            pass
        pglMessages.message(f"Waiting for your answer in the '{title}' window." if title else f"Waiting for your answer in the {label.lower()} window.")

    # ========================================================================
    @staticmethod
    def _runDialogScript(script, inputFile, outputFile, label):
        if pglDialogs._insideMirroredWindow():
            # Use the same dialog within the existing Qt loop so callbacks can
            # open nested confirmations and pickers on the mirrored display.
            exec(compile(script, "<PGL Qt dialog>", "exec"), {
                "__name__": "_pglNestedDialog", "requestPath": inputFile, "responsePath": outputFile,
            })
            return
        pglDialogs._announceDialog(inputFile, label)
        result = subprocess.run(
            [sys.executable, "-c", script, str(inputFile), str(outputFile)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", check=False,
        )
        if result.returncode != 0:
            details = result.stderr.strip()[-4000:] or "No diagnostic output."
            raise RuntimeError(f"{label} exited with code {result.returncode}.\n{details}")

    # ========================================================================
    @staticmethod
    def traitsDialog(settings, width=None, readOnly=False):
        """
        Pops up a PySide6 dialog in a separate process, blocks until closed,
        and returns edited settings (OK) or None (Cancel).

        width optionally requests a dialog width in Qt logical pixels.
        None preserves the normal dialog width.
        The standalone process limits the requested width to the screen.

        readOnly=True shows the settings for viewing only (e.g. those saved with
        a run), in a window with a Close button. It returns None at once,
        leaving the window open. Fields the settings were loaded without are
        left blank (see pglSerialize.missingFields).

        Example:
            pglDialogs.traitsDialog(session.runs[0].settings, readOnly=True)
        """
        if width is not None and (type(width) is not int or width <= 0):
            raise ValueError("width must be a positive integer or None.")
        if readOnly: return pglDialogs._readOnlyDialog(settings, width)

        try:
            with tempfile.TemporaryDirectory() as tmpDirStr:
                tmpDir = Path(tmpDirStr)
                inFile = tmpDir / "in.json"
                outFile = tmpDir / "out.json"

                settings.save(inFile)

                # run, redirecting stderr because it produces meaningless messages from text handling
                scriptPath = Path(__file__).parent / "pglTraitsDialogStandalone.py"
                command = [sys.executable, str(scriptPath), str(inFile), str(outFile)]
                if width is not None: command.append(str(width))
                if _pglDesktopApp.dialogsInProcess and QApplication.instance() is not None:
                    # a desktop app (PGL Launcher) shows its dialogs itself, so they belong to its Dock icon
                    from .pglTraitsDialogStandalone import runDialog
                    exitCode = runDialog(inFile, outFile, width)
                elif pglRemoteDialog._isRemote():
                    errorPath = tmpDir / "stderr.log"
                    with errorPath.open("wb") as stderr:
                        exitCode = pglRemoteDialog._runQtWindow(command, "Settings", stderr=stderr)
                    if exitCode not in (0, 1):
                        with errorPath.open("rb") as stderr: detail = stderr.read(4000).decode("utf-8", errors="replace")
                        raise RuntimeError(f"The settings dialog exited with status {exitCode}. {detail.strip()}")
                    if exitCode == 0 and not outFile.exists(): raise RuntimeError("The settings dialog closed without returning settings.")
                else:
                    exitCode = subprocess.run(command, stderr=subprocess.DEVNULL).returncode

                if exitCode == 0 and outFile.exists():
                    # OK
                    return pglSerialize.load(outFile)
                else:
                    # Cancel
                    return None
        except Exception as e:
            pglMessages.warning(f"Error running traitsDialog: {e}")
            return None
        
    # ========================================================================
    @staticmethod
    def liveDialog(settings, onButton, width=None):
        """
        Show the dialog of settings until the user closes it, acting on its
        buttons as they are pressed: the dialog stays open, and shows what
        onButton gives back. Blocks until it is closed, and returns None.

        onButton(pressed) is called with the dialog's settings as they are
        when a button (a Bool trait with isButton=True) is pressed, that
        button True. It returns the settings to show next (e.g. with what
        the button changed, and no button pressed), or None to close the
        dialog. While it runs, the dialog is grayed. As the dialog is
        closed, onButton is called once more with its settings then, no
        button pressed (what it returns is not used), e.g. to keep what was
        chosen. width is as for traitsDialog. pgl.launcher() works this way.

        Example:
            def onButton(pressed):
                if pressed.run: runIt(pressed)
                return type(pressed)()
            pglDialogs.liveDialog(launcherSettings, onButton)
        """
        if width is not None and (type(width) is not int or width <= 0):
            pglMessages.warning(f"liveDialog could not open: width must be a positive whole number of pixels or None, not {width!r}.")
            return None
        try: pglDialogs._liveDialog(settings, onButton, width)
        except Exception as error: pglMessages.warning(f"The dialog could not stay open: {pglMessages.formatError(error)}")
        return None

    # ========================================================================
    @staticmethod
    def _liveDialog(settings, onButton, width):
        """liveDialog: in this process (a desktop app), in a process of its own linked through files (_LiveChannel), or remotely by opening again."""
        import time
        # a remote display mirrors one window per process: the dialog opens again after each button instead
        if pglRemoteDialog._isRemote() and not (_pglDesktopApp.dialogsInProcess and QApplication.instance() is not None):
            shown = settings
            while shown is not None:
                pressed = pglDialogs.traitsDialog(shown, width=width)
                if pressed is None: return
                shown = onButton(pressed)
            return
        with tempfile.TemporaryDirectory() as directoryName:
            directory = Path(directoryName)
            inFile, outFile = directory / "in.json", directory / "out.json"
            settings.save(inFile)
            # whether onButton closed the dialog (then it is not called again as the dialog closes)
            closed = False
            # =====================================================================
            def answer(pressed):
                nonlocal closed
                try: shown = onButton(pressed)
                except Exception as error:
                    pglMessages.warning(f"The dialog closed: acting on its button failed: {pglMessages.formatError(error)}")
                    shown = None
                closed = shown is None
                return shown
            if _pglDesktopApp.dialogsInProcess and QApplication.instance() is not None:
                # a desktop app (PGL Launcher) shows its dialogs itself, so they belong to its Dock icon
                from .pglTraitsDialogStandalone import runDialog
                runDialog(inFile, outFile, width, live=answer)
            else:
                scriptPath = Path(__file__).parent / "pglTraitsDialogStandalone.py"
                command = [sys.executable, str(scriptPath), "--live", str(inFile), str(outFile), str(directory)] + ([str(width)] if width is not None else [])
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                request = directory / "request.json"
                try:
                    while process.poll() is None:
                        if not request.exists():
                            time.sleep(0.05)
                            continue
                        pressed = pglSerialize.load(request)
                        request.unlink(missing_ok=True)
                        shown = answer(pressed)
                        # (saved whole: pglSerialize.save writes beside it, then renames, so the dialog never reads half of it)
                        if shown is None: (directory / "close").touch()
                        elif not shown.save(directory / "reply.json"): raise OSError(f"could not write {directory / 'reply.json'} (see the message above)")
                finally:
                    # (interrupted, e.g. the kernel: the dialog closes with its caller)
                    if process.poll() is None:
                        (directory / "close").touch()
                        try: process.wait(timeout=5)
                        except subprocess.TimeoutExpired: process.kill()
            # closed by the user: what it showed then
            if not closed and outFile.exists(): answer(pglSerialize.load(outFile))

    # ========================================================================
    @staticmethod
    def accessibilityDialog(atStart=False):
        """Walk the user through giving keyboard access (macOS Accessibility permission), as an installer does.

        atStart: asked as PGL Launcher opens (its wording says so), rather than for a run.

        Explains why pgl needs it, opens Privacy & Security > Accessibility,
        and waits for the app to be turned on. Returns True once the
        permission is given (and the user clicks Continue), False if they
        cancel. Returns True at once if the permission is already given or
        the system needs none (Windows, Linux).

        Example:
            if not pglDialogs.accessibilityDialog(): return
        """
        from .pglKeyboardMouse import pglKeyboardMouse
        if pglKeyboardMouse.hasAccessibilityPermission(): return True
        try:
            if _pglDesktopApp.dialogsInProcess and QApplication.instance() is not None:
                # a desktop app (PGL Launcher) shows its dialogs itself
                dialog = _pglAccessibilityDialog(atStart=atStart)
                dialog.raise_()
                return dialog.exec() == QDialog.Accepted and pglKeyboardMouse.hasAccessibilityPermission()
            if pglRemoteDialog._isRemote():
                pglMessages.warning("Keyboard input needs the Accessibility permission of the app pgl runs in. On the Mac, open System Settings > "
                                    "Privacy & Security > Accessibility, turn that app on, then try again.")
                return False
            # its own process, as the settings dialogs: macOS checks the permission of the same app
            scriptPath = Path(__file__).parent / "pglTraitsDialogStandalone.py"
            exitCode = subprocess.run([sys.executable, str(scriptPath), "--accessibility"] + (["--at-start"] if atStart else []), stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            return exitCode == 0 and pglKeyboardMouse.hasAccessibilityPermission()
        except Exception as error:
            pglMessages.warning(f"Could not show the keyboard access dialog ({error}). Open System Settings > Privacy & Security > Accessibility, "
                                "turn on the app pgl runs in, then try again.")
            return False

    # ========================================================================
    # windows opened in this process (by a desktop app), kept until closed
    _readOnlyWindows = []

    # ========================================================================
    @staticmethod
    def _readOnlyDialog(settings, width=None):
        """traitsDialog(readOnly=True): show settings for viewing only, without waiting for the window to close."""
        import json
        import shutil
        try:
            # saved without the fields it was loaded without, so the window's process sees them as missing too
            directory = Path(tempfile.mkdtemp(prefix="pglReadOnlyDialog_"))
            inFile = directory / "in.json"
            settings.save(inFile)
            missing = pglSerialize.missingFields(settings)
            if missing:
                data = json.loads(inFile.read_text(encoding="utf-8"))
                for name in missing: data.pop(name, None)
                inFile.write_text(json.dumps(data), encoding="utf-8")

            scriptPath = Path(__file__).parent / "pglTraitsDialogStandalone.py"
            command = [sys.executable, str(scriptPath), "--read-only", str(inFile)] + ([str(width)] if width is not None else [])
            if _pglDesktopApp.dialogsInProcess and QApplication.instance() is not None:
                # a desktop app (PGL Launcher) shows its windows itself
                from .pglTraitsDialogStandalone import readOnlyWindow
                window = readOnlyWindow(pglSerialize.load(inFile), width)
                shutil.rmtree(directory, ignore_errors=True)
                pglDialogs._readOnlyWindows.append(window)
                window.destroyed.connect(lambda *_: pglDialogs._readOnlyWindows.remove(window) if window in pglDialogs._readOnlyWindows else None)
                window.show()
            elif pglRemoteDialog._isRemote():
                # a mirrored window lasts as long as its process is followed
                try: pglRemoteDialog._runQtWindow(command, "Settings", stderr=subprocess.DEVNULL)
                finally: shutil.rmtree(directory, ignore_errors=True)
            else:
                # its process removes the directory once it has read the settings
                subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as error:
            pglMessages.warning(f"Could not show the settings: {error}")
        return None

    # ========================================================================
    @staticmethod
    def toolDialog(document, width=None, *, returnValidation=False):
        """Edit a tool schema using the existing standalone traits dialog.

        Validate uses settings.buttons and checks only the displayed profile.
        Opening the dialog does not probe.

        Default return: edited document, or None on Cancel.
        returnValidation=True: (edited document, validation records), or None.

        All dialog files/logs are retained. configure() publishes matching
        observations only after saving accepted configuration.
        """
        import json
        import os
        import time
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        if width is not None and (type(width) is not int or width <= 0):
            raise ValueError("width must be positive or None.")
        if type(returnValidation) is not bool:
            raise TypeError("returnValidation must be Boolean.")

        document = pglToolDialog.validate(document)
        root = Path(tempfile.mkdtemp(prefix="pgl-tool-dialog-"))
        inputPath = root / "in.json"
        outputPath = root / "out.json"
        historyPath = root / "validation-history.json"
        stdoutPath = root / "stdout.log"
        stderrPath = root / "stderr.log"

        inputPath.write_text(
            json.dumps(document, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        pglMessages.message(f"Tool dialog files retained at: {root}")

        script = Path(__file__).parent / "pglTraitsDialogStandalone.py"
        command = [
            sys.executable, str(script), "--tool-schema",
            str(inputPath), str(outputPath),
        ]
        if width is not None: command.append(str(width))

        progressPath = root / "progress.jsonl"
        progressPath.touch(exist_ok=False)
        environment = dict(os.environ)
        environment["PGL_TOOL_DIALOG_PROGRESS_FILE"] = str(progressPath)

        pending = b""

        def forwardProgress(reader, final=False):
            nonlocal pending
            # Bound each live pass so noisy output cannot monopolize polling.
            remaining = (
                max(0, progressPath.stat().st_size - reader.tell())
                if final else 65536
            )
            while remaining > 0:
                chunk = reader.read(min(65536, remaining))
                if not chunk: break
                remaining -= len(chunk)
                pending += chunk

                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if not line: continue
                    try:
                        event = json.loads(line)
                        if (
                            type(event) is not dict or set(event) != {"message"}
                            or not isinstance(event["message"], str)
                        ):
                            raise ValueError("Invalid progress event.")
                        pglMessages.print(event["message"], emphasize=True)
                    except Exception:
                        # UI reporting must not kill a dialog or validation.
                        # Original event bytes remain available for inspection.
                        pass

                if len(pending) > 1024 * 1024:
                    pending = b""

        desktop = pglRemoteDialog._isRemote()
        with stdoutPath.open("xb") as stdout, stderrPath.open("xb") as stderr:
            with progressPath.open("rb", buffering=0) as progressReader:
                if desktop:
                    try:
                        exitCode = pglRemoteDialog._runQtWindow(
                            command, f"{document['label']} — installation settings", environment=environment,
                            stdout=stdout, stderr=stderr, onPoll=lambda: forwardProgress(progressReader),
                        )
                    except Exception as error:
                        pglMessages.warning(f"Could not open the tool settings on your desktop. {error}")
                        return None
                    forwardProgress(progressReader, final=True)
                else:
                    process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=environment)
                    try:
                        while process.poll() is None:
                            forwardProgress(progressReader)
                            time.sleep(0.1)
                        forwardProgress(progressReader, final=True)
                    finally:
                        # As before, interruption stops/reaps the dialog child.
                        # A separately running validation descendant is not
                        # guaranteed to stop; its diagnostic files are retained.
                        if process.poll() is None: process.kill()
                        process.wait()
                    exitCode = process.returncode

        if exitCode == 1: return None
        if exitCode != 0:
            with stderrPath.open("rb") as source:
                source.seek(max(0, stderrPath.stat().st_size - 12000))
                details = source.read(12000).decode("utf-8", errors="replace")
            note = (
                f"Tool dialog failed. Retained files: {root}\n"
                + (details.strip() or "No child diagnostic.")
            )
            if desktop:
                pglMessages.warning(note)
                return None
            raise RuntimeError(note)

        def readResponse(path):
            with path.open("rb") as source:
                content = source.read(16 * 1024 * 1024 + 1)
            if len(content) > 16 * 1024 * 1024:
                raise ValueError(f"Dialog response exceeds 16 MiB: {path}")
            return json.loads(content)

        if not outputPath.is_file():
            raise RuntimeError(f"Dialog accepted without returning settings: {root}")

        edited = pglToolDialog.validate(readResponse(outputPath))
        for field in ("schemaVersion", "toolName", "label", "multipleInstallations", "fields"):
            if edited[field] != document[field]:
                raise ValueError(f"Tool dialog changed protected field {field!r}.")

        records = []
        if historyPath.exists():
            history = readResponse(historyPath)
            if (
                type(history) is not dict
                or set(history) != {"schemaVersion", "records"}
                or type(history["schemaVersion"]) is not int
                or history["schemaVersion"] != 1
                or type(history["records"]) is not list
            ):
                raise ValueError("Invalid dialog validation history.")
            records = history["records"]

        return (edited, records) if returnValidation else edited

    ################################################################
    # Display information and request explicit confirmation
    ################################################################
    # ========================================================================
    @staticmethod
    def validateFilename(text):
        """Return None when text is a portable filename, else what to fix.

        Rejects blank names, spaces at either end, "." and "..", control
        characters, / \\ : * ? " < > |, a trailing period, Windows device
        names such as CON or COM1, and names longer than 255 bytes.
        This is the default validator for textButton(); a custom validator
        can call it and then apply its own rules.
        """
        return _pglFilenameProblem(text)

    # ========================================================================
    @staticmethod
    def chooseFolder(title, summary, *, options, current="", details=None, notices=None, listFolders=None, home="", linkAt="~/data/pgl", folderState=None, makeFolder=None, where="this computer"):
        """Ask for a folder, perhaps on another computer, and whether to make a link to it in the home folder. Returns (folder,
        linkPath: "" for none), or None if cancelled.

        options lists folders to choose from as (folder, label) (label e.g. with its free space); the one equal to current is marked
        "(now)" and chosen to start. Another folder: any typed (a full path, ~ the home folder), or found with Browse…, shown when
        listFolders(path) gives the names of the folders in path (raising if it cannot), starting from home and /. A folder outside
        home (home: its full path) offers a link to it in the home folder, at linkAt (editable; a tick, on to start, makes it).
        notices: (text, level) lines in color under summary (see confirm), details: text below (e.g. what the computer has).
        A folder typed or found is checked when chosen, with folderState(path) ({"path", "state": "folder", "file" or "missing",
        "writable", "nearest", "user"}, as pglActionRunnerSSH._folderState): a file, or a folder that cannot be written, is refused,
        saying why; a missing one asks whether to make it, which makeFolder(path) does (raising, saying why, if it cannot). where
        names the computer in those messages.
        Without a Qt application (plain Python), it asks with confirm() instead: a button per option, or any folder typed, the link
        made at linkAt for a folder outside home.

        Example:
            chosen = pglDialogs.chooseFolder("Run folder", "Where should runs keep their files?", options=[("", "Home folder"), ("/mnt/HDD/gru/pgl", "/mnt/HDD/gru/pgl: 1.5 TB free")],
                                             listFolders=lambda path: [...], home="/home/gru")
        """
        def insideHome(folder):
            return folder in ("", "~") or folder.startswith("~/") or bool(home) and (folder == home or folder.startswith(home.rstrip("/") + "/"))

        def pathProblem(text):
            return None if text.strip().startswith(("/", "~")) else "Give a full path, starting with / (or ~ for the home folder)."
        app = QApplication.instance()
        if app is None:
            labels = {(label + "  (now)" if folder == current else label): folder for folder, label in options}
            result = pglDialogs.confirm(summary, title, details=details, notices=notices, confirmButtonText=None,
                                        additionalButtons=list(labels) + [pglDialogs.textButton("Another folder:", "", validator=pathProblem)])
            folder = result[1].strip().rstrip("/") if isinstance(result, tuple) else labels.get(result) if isinstance(result, str) else None
            if isinstance(result, tuple) and folderState is not None:
                problem, missing = _pglFolderProblem(folder, folderState, where)
                if problem: pglDialogs.alert(problem, title, copyText=None); return None
                if missing:
                    if not pglDialogs.confirm(f"{folder} does not exist on {where}. Make it?", title, confirmButtonText="Make it"): return None
                    try: makeFolder(folder)
                    except Exception as error: pglDialogs.alert(f"{folder} could not be made on {where}: {pglMessages.formatError(error)}", title, copyText=None); return None
            return None if folder is None else (folder, "" if insideHome(folder) or not linkAt else linkAt)
        dialog = _pglFolderChooser(title, summary, options, current, details, notices, listFolders, home, linkAt, insideHome, pathProblem, folderState, makeFolder, where,
                                   parent=app.activeModalWidget() or app.activeWindow())
        return dialog.chosen if dialog.exec() == QDialog.DialogCode.Accepted else None

    # ========================================================================
    @staticmethod
    def textButton(label, text="", *, validator=None, password=False):
        """Describe a confirm() button with an editable text field beside it.

        password=True hides what is typed (e.g. a sudo password, used once and never saved by the caller).

        Pass the result in confirm(additionalButtons=[...]). The field starts
        with text. Clicking the button, or pressing Return in the field,
        returns (label, enteredText) from confirm().

        validator takes the entered text and returns None to accept it or a
        message saying what to fix. None uses validateFilename(), which also
        runs live as the user types and disables the button while the text
        is invalid. A custom validator replaces that check; it runs in the
        kernel when the button is clicked, and the dialog reopens with the
        message if the text is rejected. Live, the field must be nonblank.

        Example:
            used = {"mriPipeline", "mriPipeline 2"}
            def checkName(name):
                return pglDialogs.validateFilename(name) or (f"{name!r} is already used." if name in used else None)
            result = pglDialogs.confirm(
                "A notebook named 'mriPipeline' is already saved.",
                confirmButtonText="Replace",
                additionalButtons=[pglDialogs.textButton("Save new notebook as:", "mriPipeline 3", validator=checkName)],
            )
            if result is True: ...                        # Replace
            elif isinstance(result, tuple): label, name = result
        """
        if not isinstance(label, str) or not label.strip() or "\x00" in label: raise ValueError("label must be a nonblank string without NUL.")
        if not isinstance(text, str) or "\x00" in text: raise ValueError("text must be a string without NUL.")
        if validator is not None and not callable(validator): raise TypeError("validator must be callable or None.")
        return {"label": label, "text": text, "validator": validator, "password": bool(password)}

    # ========================================================================
    @staticmethod
    def progress(title, heading, work, *, geometryKey=None):
        """Do work while a window shows its steps and progress, and wait until that window is closed.

        work(progress, stopRequested) does the work, as _pglProgressWindow runs it:
        progress(start, end, status) begins a step spanning start to end of the
        bar (0 to 1) and shows status (dismiss=True: a step, such as waiting for
        GitHub, that Dismiss leaves running and just closes the window); what it prints goes in the window's log
        (Show details); stopRequested() is True once Cancel is pressed, and work
        stops at its next safe point. work returns (lines, outcome): lines are
        the summary shown when it ends (e.g. what to do next), outcome "done",
        "stopped" or "failed". The window comes over the dialog in front (a
        settings dialog's button, e.g. Make container) and takes input until
        closed. Without a Qt application (plain Python) the work runs here,
        printing each step and the summary. Returns (lines, outcome).

        Example:
            lines, outcome = pglDialogs.progress("Make container", "Making the container 'PGL with Benson'", work)
        """
        app = QApplication.instance()
        if app is None:
            def printed(start, end, status, dismiss=False): pglMessages.print(status)
            try:
                lines, outcome = work(printed, lambda: False)
            except Exception as error:
                lines, outcome = [f"Stopped by an error: {pglMessages.formatError(error)}"], "failed"
            for line in lines: pglMessages.print(line)
            return lines, outcome
        from PySide6.QtCore import QEventLoop
        # over the dialog in front, as a window of its own that takes input (a dialog in front is modal); parented so quitting is safe
        parent = app.activeModalWidget() or app.activeWindow()
        window = _pglProgressWindow(title, heading, work, parent=parent, geometryKey=geometryKey)
        window.setWindowFlag(Qt.Window, True)
        window.setWindowModality(Qt.ApplicationModal)
        window.setAttribute(Qt.WA_DeleteOnClose)
        result = {"value": ([], "stopped")}
        window.ended.connect(lambda value: result.__setitem__("value", value))
        loop = QEventLoop()
        window.destroyed.connect(loop.quit)
        window.show()
        window.raise_()
        window.start()
        loop.exec()
        return result["value"]

    # ========================================================================
    @staticmethod
    def alert(summary, title="Warning", *, details=None, copyText="Copy", notices=None):
        """Show a message in a dialog with only an OK button, e.g. why an operation failed.

        summary: the message (a nonblank string)
        title: the window title
        details: optional longer text, shown in a scrollable box
        copyText: label of a button that copies details (or summary); None for no button

        Works like confirm() (a separate process; over VS Code Remote SSH the
        desktop dialog, which also shows Cancel). Returns nothing; a dialog that
        can't be shown warns and returns. The message should also be printed by
        the caller, so it stays in the notebook.

        Example:
            pglDialogs.alert("Raw session was not saved", details=warningText)
        """
        pglDialogs.confirm(summary, title, details=details, confirmButtonText="Ok", copyText=copyText, notices=notices, _alert=True)

    # ========================================================================
    @staticmethod
    def confirm(summary, title="Confirm", *, details=None, confirmButtonText="Ok", copyText=None, additionalButtons=None, notices=None, _alert=False):
        """Request confirmation in PySide6 or on the VS Code Remote SSH desktop.

        summary is required nonblank string.
        title is optional and defaults to "Confirm".
        details optionally adds a scrollable, read-only text area.
        confirmButtonText defaults to "Ok". None omits the confirm button,
        for dialogs whose actions are all additionalButtons (for example a
        single textButton beside Cancel); it requires additionalButtons.

        notices: lines shown under summary in color, as (text, level): level "severe" (red), "warning" (yellow), "info" (blue, e.g. how
        much room there is) or "note" (plain text, not bold; start its text with a newline for a blank line before it), e.g. that a disk is
        nearly full.

        copyText optionally enables a copy button with the supplied label.
        It copies details when supplied, otherwise summary.
        Text remains selectable without a copy button.

        additionalButtons optionally lists labels for more action buttons,
        shown between Cancel and the confirm button. Clicking one returns its
        label. Because a label is truthy, callers that pass additionalButtons
        should test the result with "is True" or == label, not plain if.
        An entry made with pglDialogs.textButton() is shown on its own row
        with an editable text field and returns (label, enteredText).
        Over VS Code Remote SSH, the installed desktop dialog shows only
        Cancel and the confirm button, so each additional button is then
        offered in turn as its own confirmation; a text button is offered
        with its starting text, which cannot be edited there.

        Returns True only after explicit confirmation, the label of the
        additional button clicked, or (label, enteredText) for a text button.
        Cancel, Escape, window closure, or dialog failure returns False.
        KeyboardInterrupt propagates without granting approval.

        All displayed content is plain text. This dialog does not execute
        commands or perform the operation being confirmed.

        Uses temporary JSON files for communication, matching traitsDialog's
        process isolation without creating Qt widgets in the caller.

        Examples:
            approved = pglDialogs.confirm(
                "Remove intermediate image attachments from this session?",
            )

            approved = pglDialogs.confirm(
                "Install AFNI",
                "Review the proposed changes before installing.",
                details=installationPlan,
                confirmButtonText="Install",
                copyText="Copy instructions",
            )

            result = pglDialogs.confirm(
                "An mrTools session already exists here.",
                details=comparison,
                confirmButtonText="Connect",
                additionalButtons=["Create new"],
            )
            if result is True: ...                # Connect
            elif result == "Create new": ...
        """
        import hashlib
        import inspect
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        from .pglMessages import pglMessages

        if confirmButtonText is None and not additionalButtons: raise ValueError("confirmButtonText=None requires additionalButtons.")
        for name, value in (("title", title), ("summary", summary), ("confirmButtonText", confirmButtonText)):
            if name == "confirmButtonText" and value is None: continue
            if not isinstance(value, str): raise TypeError(f"{name} must be a string.")
            if not value.strip(): raise ValueError(f"{name} must not be blank.")
            if "\x00" in value: raise ValueError(f"{name} must not contain NUL.")

        for name, value in (("details", details), ("copyText", copyText)):
            if value is None: continue
            if not isinstance(value, str): raise TypeError(f"{name} must be a string or None.")
            if not value.strip(): raise ValueError(f"{name} must be nonblank when supplied.")
            if "\x00" in value: raise ValueError(f"{name} must not contain NUL.")

        # Text buttons arrive as textButton() descriptions; plain ones as labels.
        textSpecs = None
        if additionalButtons is not None:
            if isinstance(additionalButtons, (str, dict)) or not isinstance(additionalButtons, (list, tuple)) or not additionalButtons:
                raise TypeError("additionalButtons must be a nonempty list of button labels or textButton() entries, or None.")
            textSpecs = [entry if isinstance(entry, dict) else None for entry in additionalButtons]
            for spec in textSpecs:
                if spec is not None and set(spec) != {"label", "text", "validator", "password"}: raise ValueError("Create text buttons with pglDialogs.textButton().")
                if spec is not None: pglDialogs.textButton(spec["label"], spec["text"], validator=spec["validator"], password=spec["password"])
            additionalButtons = [entry["label"] if isinstance(entry, dict) else entry for entry in additionalButtons]
            for label in additionalButtons:
                if not isinstance(label, str) or not label.strip() or "\x00" in label:
                    raise ValueError("Each additional button label must be a nonblank string without NUL.")
            reserved = ["Cancel"] + ([confirmButtonText] if confirmButtonText is not None else [])
            if len(set(additionalButtons + reserved)) != len(additionalButtons) + len(reserved):
                raise ValueError("Button labels must differ from each other, the confirm button, and Cancel.")
            if not any(textSpecs): textSpecs = None

        request = {
            "title": title,
            "summary": summary,
            "details": details,
            "confirmButtonText": confirmButtonText,
            "copyText": copyText,
            # the smallest text it shows (a separate program: it cannot read the general settings itself)
            "minimumTextSize": _pglMinimumTextSize(),
        }
        # Only present when used, so existing requests are unchanged.
        if additionalButtons is not None: request["additionalButtons"] = additionalButtons
        if notices: request["notices"] = [{"text": str(text), "level": level if level in _PGL_NOTICE_STYLES else "warning"} for text, level in notices]
        # The VS Code desktop dialog always shows Cancel, so it gets no alert key.
        if _alert and not (not pglDialogs._insideMirroredWindow() and pglRemoteDialog._isRemote()): request["alert"] = True
        # Text fields parallel additionalButtons; the dialog checks filenames
        # live only when the default validator applies.
        if textSpecs is not None:
            request["textFields"] = [
                None if spec is None else {"text": spec["text"], "liveFilenameCheck": spec["validator"] is None and not spec["password"], "error": None, "password": spec["password"]}
                for spec in textSpecs
            ]

        def validateText(index, text):
            """Apply a text button's validator in the kernel; return a message or None."""
            problem = (textSpecs[index]["validator"] or pglDialogs.validateFilename)(text)
            if problem is not None and not isinstance(problem, str): raise TypeError("A textButton validator must return None or a message string.")
            return problem

        # Bind the response to the complete request, including button labels.
        # Successful process exit alone is never interpreted as confirmation.
        requestText = json.dumps(request, ensure_ascii=False, sort_keys=True)
        if not pglDialogs._insideMirroredWindow() and pglRemoteDialog._isRemote() and additionalButtons is not None:
            # The installed desktop dialog has two buttons: ask in turn.
            if confirmButtonText is not None and pglDialogs.confirm(summary, title, details=details, confirmButtonText=confirmButtonText, copyText=copyText): return True
            if confirmButtonText is None: pglMessages.message(summary)
            for index, label in enumerate(additionalButtons):
                spec = textSpecs[index] if textSpecs is not None else None
                if spec is None:
                    if pglDialogs.confirm(f"{label} instead?", title, confirmButtonText=label): return label
                    continue
                problem = validateText(index, spec["text"])
                if problem is not None:
                    pglMessages.warning(f"Skipping {label!r}: {spec['text']!r} cannot be used. {problem}", level=1)
                    continue
                if pglDialogs.confirm(f"{label} {spec['text']}?", title, confirmButtonText=label): return label, spec["text"]
            return False
        if not pglDialogs._insideMirroredWindow() and pglRemoteDialog._isRemote():
            try:
                confirmed = pglRemoteDialog._requestDialog("confirm", requestText, resultKey="confirmed")
                if type(confirmed) is not bool: raise ValueError("Invalid desktop confirmation response.")
                return confirmed
            except Exception as error:
                pglMessages.warning(f"Confirmation was not obtained. {error}")
                return False
        # Qt lives entirely in the child process. User-supplied text enters
        # through JSON, never through Python source or shell interpolation.
        # Text fields get the filename rule's own source for live checking.
        dialogScript = pglDialogs._confirmationScript()
        if textSpecs is not None: dialogScript = inspect.getsource(_pglFilenameProblem) + dialogScript

        # A text entry rejected by its validator reopens the dialog with the
        # entered text and the validator's message.
        while True:
            requestText = json.dumps(request, ensure_ascii=False, sort_keys=True)
            requestHash = hashlib.sha256(requestText.encode("utf-8")).hexdigest()
            try:
                with tempfile.TemporaryDirectory(prefix="pgl-confirm-") as directory:
                    root = Path(directory)
                    inputFile = root / "request.json"
                    outputFile = root / "response.json"
                    inputFile.write_bytes(requestText.encode("utf-8"))

                    # There is no interaction timeout: users may need time to
                    # review or copy details. subprocess.run cleans up its
                    # child if execution is interrupted.
                    pglDialogs._runDialogScript(dialogScript, inputFile, outputFile, "Confirmation dialog")

                    if not outputFile.is_file():
                        raise RuntimeError("Dialog closed without a confirmation response.")

                    response = json.loads(outputFile.read_text(encoding="utf-8"))

                    additional = response.get("additionalButton") if isinstance(response, dict) else None
                    isText = additional is not None and type(additional) is int and textSpecs is not None and 0 <= additional < len(textSpecs) and textSpecs[additional] is not None
                    if (
                        not isinstance(response, dict)
                        or set(response) - {"additionalButton", "text"} != {"confirmed", "requestHash"}
                        or type(response["confirmed"]) is not bool
                        or response["requestHash"] != requestHash
                        or (additional is not None and (type(additional) is not int or not 0 <= additional < len(additionalButtons or [])))
                        or ("text" in response) != isText
                        or (isText and (not isinstance(response["text"], str) or "\x00" in response["text"]))
                    ):
                        raise ValueError("Invalid or mismatched confirmation response.")

            except Exception as error:
                # Fail closed. Never interpret a launch or decoding failure as
                # consent, and do not silently switch confirmation interfaces.
                pglMessages.warning(f"Confirmation was not obtained: {type(error).__name__}: {error}", level=1)
                return False

            if additional is None: return response["confirmed"]
            if not isText: return additionalButtons[additional]
            problem = validateText(additional, response["text"])
            if problem is None: return additionalButtons[additional], response["text"]
            request["textFields"][additional] = {**request["textFields"][additional], "text": response["text"], "error": problem}

    # ========================================================================
    @staticmethod
    def _confirmationScript():
        return r'''
import hashlib
import json
import re
import sys
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
    QPushButton, QVBoxLayout,
)

if __name__ == "__main__":
    requestPath, responsePath = map(Path, sys.argv[1:])
requestBytes = requestPath.read_bytes()
requestHash = hashlib.sha256(requestBytes).hexdigest()
request = json.loads(requestBytes)

# Create the application before constructing any widgets.
app = QApplication.instance() or QApplication([])
dialog = QDialog()
dialog.setWindowTitle(request["title"])
dialog.setSizeGripEnabled(True)
# no text smaller than the general settings' minimum (pgl.generalSettings(); sent with the request)
minimumTextSize = request.get("minimumTextSize") or 0
def textSizes(styleSheet):
    return re.sub(r"(font-size:\s*)(\d+(?:\.\d+)?)px", lambda match: f"{match.group(1)}{max(float(match.group(2)), minimumTextSize):g}px", styleSheet)

dialog.setStyleSheet(textSizes("""
    QDialog { background-color: #1e1f22; }
    QLabel { color: #d6d9de; font-size: 15px; }
    QPlainTextEdit {
        background-color: #2b2d31;
        color: #eaecef;
        font-size: 15px;
        border: 1px solid #3a3d42;
        border-radius: 6px;
        padding: 8px;
        selection-background-color: #3d6fd1;
    }
    QPushButton {
        background-color: #34373c;
        color: #eaecef;
        border: 1px solid #3a3d42;
        border-radius: 6px;
        padding: 7px 20px;
        min-width: 84px;
    }
    QPushButton:hover { background-color: #3f4247; }
    QPushButton:focus { border: 1px solid #4a8cff; }
    QPushButton:default { border: 2px solid #4a8cff; }
    QPushButton:disabled { color: #9aa0a6; }
    QLineEdit {
        background-color: #2b2d31;
        color: #eaecef;
        border: 1px solid #3a3d42;
        border-radius: 6px;
        padding: 6px 8px;
        selection-background-color: #3d6fd1;
    }
    QLineEdit:focus { border: 1px solid #4a8cff; }
    QLineEdit[invalid="true"] { border: 1px solid #e06c75; }
    QLabel#fieldError { color: #e06c75; font-size: 12px; }
"""))

layout = QVBoxLayout(dialog)
layout.setContentsMargins(20, 20, 20, 16)
layout.setSpacing(12)

summaryLabel = QLabel()
summaryLabel.setTextFormat(Qt.TextFormat.PlainText)
summaryLabel.setText(request["summary"])
summaryLabel.setWordWrap(True)
summaryLabel.setTextInteractionFlags(
    Qt.TextInteractionFlag.TextSelectableByMouse
    | Qt.TextInteractionFlag.TextSelectableByKeyboard
)
layout.addWidget(summaryLabel)

# notices: lines under the summary, red severe, yellow a warning, blue information, a note plain (as _PGL_NOTICE_STYLES)
noticeStyles = {"severe": "color: #ff7b72; font-weight: bold;", "warning": "color: #e3b341; font-weight: bold;",
                "info": "color: #79c0ff; font-weight: bold;", "note": "color: #eaecef;"}
for notice in request.get("notices") or []:
    noticeLabel = QLabel(notice["text"])
    noticeLabel.setTextFormat(Qt.TextFormat.PlainText)
    noticeLabel.setWordWrap(True)
    noticeLabel.setStyleSheet(textSizes(noticeStyles.get(notice["level"], noticeStyles["warning"]) + " font-size: 15px;"))
    layout.addWidget(noticeLabel)

# Detailed content is optional; ordinary confirmations remain compact.
hasDetails = request["details"] is not None

if hasDetails:
    detailsEditor = QPlainTextEdit()
    detailsEditor.setReadOnly(True)
    detailsEditor.setUndoRedoEnabled(False)
    # wrapped to the box's width (its lines and blank lines kept); details laid out in columns (spaces lining them up, e.g. a
    # table or commands) in a fixed-width font, so the columns still line up
    detailsEditor.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
    if re.search(r"\S {2,}\S", request["details"] or ""):
        fixedFont = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        fixedFont.setPixelSize(max(14, minimumTextSize))
        detailsEditor.setFont(fixedFont)
    detailsEditor.setPlainText(request["details"])
    layout.addWidget(detailsEditor, 1)

buttons = QHBoxLayout()
cancelButton = QPushButton("Cancel")
# The confirm button is omitted when every action is an additional button.
confirmButton = QPushButton(request["confirmButtonText"]) if request["confirmButtonText"] is not None else None

# Focusing another button must not silently make it the Enter-key default.
for button in (cancelButton, confirmButton):
    if button is None: continue
    button.setAutoDefault(False)
    button.setDefault(False)

# An alert (pglDialogs.alert) has only the confirm button, which is the default.
isAlert = request.get("alert", False) is True and confirmButton is not None
if isAlert: confirmButton.setDefault(True)
else: cancelButton.setDefault(True)

# Only show a copy button when the caller explicitly supplies its label.
if request["copyText"] is not None:
    copyButton = QPushButton(request["copyText"])
    copyButton.setAutoDefault(False)
    copyButton.setDefault(False)
    copyContent = request["details"] if hasDetails else request["summary"]
    copyButton.clicked.connect(lambda: app.clipboard().setText(copyContent))
    buttons.addWidget(copyButton)

cancelButton.clicked.connect(dialog.reject)
if confirmButton is not None: confirmButton.clicked.connect(dialog.accept)

buttons.addStretch(1)
if not isAlert: buttons.addWidget(cancelButton)
# Additional action buttons return result codes 2, 3, ... in list order.
# A button with a text field gets its own row above the main buttons;
# the text entered when it is clicked goes back with the response.
textFields = request.get("textFields") or []
enteredText = {}
firstField = None
returnFilters = []

class ReturnFilter(QObject):
    """Make Return in a text field press its own button only.

    QLineEdit passes Return on to the dialog, which would also press the
    default button (Cancel); consuming it here prevents that.
    """
    def __init__(self, action):
        super().__init__(dialog)
        self.action = action

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.action()
            return True
        return False

def addTextRow(label, field, code):
    """Add [button] [text field] with an error line beneath it."""
    row = QHBoxLayout()
    button = QPushButton(label)
    button.setAutoDefault(False)
    button.setDefault(False)
    edit = QLineEdit(field["text"])
    edit.setMinimumWidth(260)
    if field.get("password"): edit.setEchoMode(QLineEdit.EchoMode.Password)
    errorLabel = QLabel()
    errorLabel.setObjectName("fieldError")
    errorLabel.setTextFormat(Qt.TextFormat.PlainText)
    errorLabel.setWordWrap(True)
    row.addWidget(button)
    row.addWidget(edit, 1)
    layout.addLayout(row)
    layout.addWidget(errorLabel)

    def refresh(text, initialError=None):
        # Live checks: filename rules for the default validator, otherwise
        # just nonblank; a caller's own validator runs after the click.
        if field["liveFilenameCheck"]: problem = _pglFilenameProblem(text)
        else: problem = None if text.strip() else ("Enter the password." if field.get("password") else "Enter a name.")
        message = problem or initialError
        button.setEnabled(problem is None)
        edit.setProperty("invalid", message is not None)
        edit.style().unpolish(edit)
        edit.style().polish(edit)
        errorLabel.setText(message or "")
        errorLabel.setVisible(message is not None)

    def choose():
        if not button.isEnabled(): return
        enteredText[code] = edit.text()
        dialog.done(code)

    edit.textEdited.connect(lambda text: refresh(text))
    returnFilters.append(ReturnFilter(choose))
    edit.installEventFilter(returnFilters[-1])
    button.clicked.connect(choose)
    refresh(edit.text(), field.get("error"))
    return edit

for position, label in enumerate(request.get("additionalButtons") or []):
    field = textFields[position] if position < len(textFields) else None
    if field is not None:
        edit = addTextRow(label, field, position + 2)
        firstField = firstField or edit
        continue
    extraButton = QPushButton(label)
    extraButton.setAutoDefault(False)
    extraButton.setDefault(False)
    extraButton.clicked.connect(lambda checked=False, code=position + 2: dialog.done(code))
    buttons.addWidget(extraButton)
if confirmButton is not None: buttons.addWidget(confirmButton)
layout.addLayout(buttons)

# Without details, grow the height to fit the wrapped summary and fields.
dialog.resize(*((640, 380) if isAlert else (900, 650))) if hasDetails else dialog.resize(560, max(200, dialog.heightForWidth(560)))

# Keep the initial dialog within the available desktop area.
screen = app.primaryScreen()
if screen is not None:
    available = screen.availableGeometry()
    dialog.resize(
        min(dialog.width(), max(1, available.width() - 40)),
        min(dialog.height(), max(1, available.height() - 60)),
    )
    dialog.move(available.center() - dialog.rect().center())

(confirmButton if isAlert else cancelButton).setFocus()
# Started from a kernel, the dialog is a background app; bring it forward.
# Stay on top like the settings dialog, which may have opened it from a button.
dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
dialog.show()
dialog.raise_()
dialog.activateWindow()
# A field gets focus when it is the main action or was reopened after a
# rejected entry, so Return or typing goes straight to it.
if firstField is not None and (confirmButton is None or any(field and field.get("error") for field in textFields)):
    firstField.setFocus()
    firstField.selectAll()
resultCode = dialog.exec()
confirmed = resultCode == QDialog.DialogCode.Accepted

# Return explicit confirmation bound to the request that was displayed.
response = {"confirmed": confirmed, "requestHash": requestHash}
if resultCode >= 2: response["additionalButton"] = resultCode - 2
if resultCode in enteredText: response["text"] = enteredText[resultCode]
responsePath.write_text(json.dumps(response), encoding="utf-8")
'''

    ################################################################
    # Open a file in the editor running this kernel
    ################################################################
    # ========================================================================
    @staticmethod
    def _editorCommand():
        """Return the command-line launcher of the VS Code-family editor running this kernel, or None.

        Works for VS Code, Insiders, VSCodium, Cursor, Windsurf and similar
        forks, which all set VSCODE_PID for kernels they start and ship a
        launcher in their bin folder. Over Remote SSH the server's remote-cli
        launcher is used. Falls back to a launcher on PATH.
        """
        import os
        import shutil

        def pick(directory):
            """Prefer the editor's own launcher (cursor, codium...) over a generic 'code'."""
            try:
                names = sorted(entry.name for entry in Path(directory).iterdir() if entry.is_file() and os.access(entry, os.X_OK) and not any(word in entry.name for word in ("tunnel", "shim")))
            except OSError:
                return None
            names = [name for name in names if not name.endswith((".js", ".sh"))]
            specific = [name for name in names if name.split(".")[0] != "code"]
            chosen = (specific or names or [None])[0]
            return str(Path(directory) / chosen) if chosen else None

        if pglRemoteDialog._isRemote():
            for entry in os.get_exec_path():
                if Path(entry).name == "remote-cli" and (command := pick(entry)): return command

        pid = os.environ.get("VSCODE_PID")
        if pid and pid.isdigit():
            try:
                import psutil
                executable = Path(psutil.Process(int(pid)).exe())
            except Exception:
                executable = None
            # macOS: X.app/Contents/MacOS/Code -> Contents/Resources/app/bin;
            # Linux and Windows: <install>/code(.exe) -> <install>/bin.
            for ancestor in (executable.parents[:3] if executable else []):
                for folder in ("Resources/app/bin", "bin"):
                    if (ancestor / folder).is_dir() and (command := pick(ancestor / folder)): return command

        for name in ("code", "code-insiders", "cursor", "codium", "windsurf"):
            if command := shutil.which(name): return command
        # an app started from the Dock or Finder (e.g. the database viewer) may not have code on its PATH: VS Code's own copy of it on macOS
        if sys.platform == "darwin":
            for app in (Path("/Applications"), Path.home() / "Applications"):
                if (app / "Visual Studio Code.app/Contents/Resources/app/bin/code").is_file(): return str(app / "Visual Studio Code.app/Contents/Resources/app/bin/code")
        return None

    # ========================================================================
    # the code editors PGL knows: (macOS application, its name, its command line tool in the application (None: opened with
    # `open -a`), how that tool is given a line: "vscode" (-g file:line), "colon" (file:line), "jetbrains" (--line N file, through
    # `open -na`), or None (no line)); and the same tools found on PATH elsewhere (Linux, Windows): {command: (name, how)}
    CODE_EDITORS = (
        ("Visual Studio Code.app", "VS Code", "Contents/Resources/app/bin/code", "vscode"),
        ("Visual Studio Code - Insiders.app", "VS Code Insiders", "Contents/Resources/app/bin/code-insiders", "vscode"),
        ("Cursor.app", "Cursor", "Contents/Resources/app/bin/cursor", "vscode"),
        ("Windsurf.app", "Windsurf", "Contents/Resources/app/bin/windsurf", "vscode"),
        ("VSCodium.app", "VSCodium", "Contents/Resources/app/bin/codium", "vscode"),
        ("Positron.app", "Positron", None, None),
        ("PyCharm.app", "PyCharm", None, "jetbrains"),
        ("PyCharm CE.app", "PyCharm CE", None, "jetbrains"),
        ("PyCharm Professional Edition.app", "PyCharm", None, "jetbrains"),
        ("PyCharm Community Edition.app", "PyCharm CE", None, "jetbrains"),
        ("JupyterLab.app", "JupyterLab Desktop", None, None),
        ("Zed.app", "Zed", "Contents/MacOS/cli", "colon"),
        ("Sublime Text.app", "Sublime Text", "Contents/SharedSupport/bin/subl", "colon"),
        ("BBEdit.app", "BBEdit", None, None),
        ("Nova.app", "Nova", None, None),
        ("TextMate.app", "TextMate", None, None),
    )
    CODE_EDITOR_COMMANDS = {"code": ("VS Code", "vscode"), "code-insiders": ("VS Code Insiders", "vscode"), "cursor": ("Cursor", "vscode"),
                            "windsurf": ("Windsurf", "vscode"), "codium": ("VSCodium", "vscode"), "positron": ("Positron", "vscode"),
                            "pycharm": ("PyCharm", "jetbrains"), "pycharm-community": ("PyCharm CE", "jetbrains"), "zed": ("Zed", "colon"),
                            "subl": ("Sublime Text", "colon")}

    # ========================================================================
    @staticmethod
    def codeEditors():
        """The code editors installed here, as [(where it is, its name)]: on macOS the applications CODE_EDITORS lists, in
        /Applications or ~/Applications (where it is: the .app); elsewhere the command line tools CODE_EDITOR_COMMANDS lists, on
        PATH (where it is: the tool). In CODE_EDITORS' order, VS Code first. Any other application can be chosen too (the
        viewer settings' Code editor, …)."""
        import shutil
        found = []
        if sys.platform == "darwin":
            for bundle, editorName, _, _ in pglDialogs.CODE_EDITORS:
                for folder in (Path("/Applications"), Path.home() / "Applications"):
                    if (folder / bundle).is_dir() and editorName not in (known for _, known in found):
                        found.append((str(folder / bundle), editorName))
                        break
        else:
            for command, (editorName, _) in pglDialogs.CODE_EDITOR_COMMANDS.items():
                where = shutil.which(command)
                if where and editorName not in (known for _, known in found): found.append((where, editorName))
        return found

    # ========================================================================
    @staticmethod
    def defaultCodeEditor():
        """Where the code editor used when none is chosen is: VS Code when it is installed, else the first one found (codeEditors()); "" for none."""
        found = pglDialogs.codeEditors()
        return next((where for where, editorName in found if editorName == "VS Code"), found[0][0] if found else "")

    # ========================================================================
    @staticmethod
    def codeEditor():
        """Where the code editor chosen in the viewer settings is (pglDatabaseViewerSettings.codeEditor: an application, or a
        command line tool); defaultCodeEditor() if none is chosen."""
        from .pglSettings import pglSettingsManager
        try: chosen = pglSettingsManager.getDatabaseViewerSettings().codeEditor
        except Exception: chosen = ""
        return chosen or pglDialogs.defaultCodeEditor()

    # ========================================================================
    @staticmethod
    def codeEditorName(where=None):
        """The name of the code editor at where (None: the one chosen, codeEditor()), for buttons such as "Open in VS Code": its name in
        CODE_EDITORS (or CODE_EDITOR_COMMANDS), else its application's or file's name; "code editor" if there is none."""
        where = pglDialogs.codeEditor() if where is None else where
        if not where: return "code editor"
        path = Path(where)
        known = next((editorName for bundle, editorName, _, _ in pglDialogs.CODE_EDITORS if path.name == bundle), None)
        if known is None and path.stem in pglDialogs.CODE_EDITOR_COMMANDS: known = pglDialogs.CODE_EDITOR_COMMANDS[path.stem][0]
        return known or path.stem

    # ========================================================================
    @staticmethod
    def _codeEditorCommand(where, path, line=None):
        """The command that opens path (at line, where the editor can be told one) in the code editor at where (codeEditor()), and
        whether it returns once the editor has the file (so its exit status says whether it worked): (arguments, waits)."""
        editor = Path(where)
        style, tool = None, None
        if editor.suffix == ".app":
            entry = next((entry for entry in pglDialogs.CODE_EDITORS if entry[0] == editor.name), None)
            if entry is not None:
                style = entry[3]
                if entry[2] and (editor / entry[2]).is_file(): tool = str(editor / entry[2])
        else:
            style, tool = pglDialogs.CODE_EDITOR_COMMANDS.get(editor.stem, (None, None))[1], str(editor)
        line = int(line) if line else None
        if style == "vscode" and tool: return [tool, "--reuse-window", *(["-g", f"{path}:{line}"] if line else [str(path)])], True
        if style == "colon" and tool: return [tool, f"{path}:{line}" if line else str(path)], True
        if editor.suffix == ".app":
            if style == "jetbrains" and line: return ["open", "-na", str(editor), "--args", "--line", str(line), str(path)], True
            return ["open", "-a", str(editor), str(path)], True
        if style == "jetbrains" and line: return [str(editor), "--line", str(line), str(path)], False
        return [str(editor), str(path)], False

    # ========================================================================
    @staticmethod
    def _openInEditor(path, line=None, *, what="the notebook"):
        """Open path in the code editor chosen in the viewer settings (codeEditor(): VS Code unless another is chosen), at line if
        given and the editor can be told one. Over VS Code Remote SSH, in the VS Code running this kernel (on the computer the file is not on).

        Returns True when the editor accepted the file. Otherwise prints the
        path to open by hand and returns False. what names the file in what is said.
        """
        import os

        path = Path(path).resolve()
        if pglRemoteDialog._isRemote() and (command := pglDialogs._editorCommand()) is not None:
            arguments, waits, editorName = [command, "--reuse-window", *(["-g", f"{path}:{int(line)}"] if line else [str(path)])], True, "VS Code"
        else:
            where = pglDialogs.codeEditor()
            editorName = pglDialogs.codeEditorName(where)
            if not where:
                pglMessages.warning(f"No code editor was found to open {what}. Install one (e.g. VS Code), or choose one (Viewer settings in the database viewer: Code editor). Or open it yourself: {path}" + (f", line {line}" if line else ""), level=1)
                return False
            if not Path(where).exists():
                pglMessages.warning(f"The code editor chosen ({where}) is not there, so {what} was not opened. Choose another (Viewer settings in the database viewer: Code editor), or open it yourself: {path}", level=1)
                return False
            arguments, waits = pglDialogs._codeEditorCommand(where, path, line)

        # The launcher must start fresh rather than as the kernel's Electron
        # host, which ELECTRON_RUN_AS_NODE inherited from VS Code would cause.
        environment = {key: value for key, value in os.environ.items() if key != "ELECTRON_RUN_AS_NODE"}
        try:
            if not waits:
                subprocess.Popen(arguments, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                return True
            result = subprocess.run(arguments, env=environment, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as error:
            result = None
            reason = str(error)
        else:
            reason = (result.stderr or result.stdout).strip()[-500:]
        if result is None or result.returncode != 0:
            pglMessages.warning(f"{editorName} did not open {what} ({reason or 'no details'}). Open it yourself: {path}", level=1)
            return False
        return True

    ################################################################
    # Select a directory on the filesystem used by the kernel
    ################################################################
    # ========================================================================
    @staticmethod
    def selectDirectory(title="Select a directory", *, initialDirectory=None):
        """Return the chosen Path, or None on cancellation."""
        import json

        directory = Path.cwd() if initialDirectory is None else Path(initialDirectory).expanduser().resolve()
        while not directory.is_dir() and directory != directory.parent:
            directory = directory.parent

        script = r'''
import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog

if __name__ == "__main__":
    requestPath, responsePath = map(Path, sys.argv[1:])
request = json.loads(requestPath.read_text(encoding="utf-8"))
app = QApplication.instance() or QApplication([])
dialog = QFileDialog()
bridgeDirectory = os.environ.get("PGL_DIALOG_FRAME_DIRECTORY")
if bridgeDirectory: dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
dialog.setWindowTitle(request["title"])
dialog.setDirectory(request["directory"])
dialog.setFileMode(QFileDialog.FileMode.Directory)
dialog.setOption(QFileDialog.Option.ShowDirsOnly)
bridge = None
if bridgeDirectory and __name__ == "__main__":
    from pgl.pglTraitsDialogStandalone import _TraitsDisplayBridge
    bridge = _TraitsDisplayBridge(app, dialog, Path(bridgeDirectory))
# Started from a kernel, the dialog is a background app; bring it forward.
# Stay on top like the settings dialog, which may have opened it from a button.
dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
dialog.show()
dialog.raise_()
dialog.activateWindow()
accepted = dialog.exec() == QDialog.DialogCode.Accepted
if bridge is not None and bridge.failed:
    raise RuntimeError("The desktop directory picker could not be displayed.")
selected = dialog.selectedFiles()[0] if accepted else None
responsePath.write_text(json.dumps(selected), encoding="utf-8")
'''
        with tempfile.TemporaryDirectory(prefix="pgl-directory-") as temporary:
            root = Path(temporary)
            request, response = root / "request.json", root / "response.json"
            request.write_text(json.dumps({"title": title, "directory": str(directory)}), encoding="utf-8")
            if not pglDialogs._insideMirroredWindow() and pglRemoteDialog._isRemote():
                command = [sys.executable, "-c", script, str(request), str(response)]
                pglDialogs._announceDialog(request, "directory picker")
                with (root / "stderr.log").open("w+", encoding="utf-8") as stderr:
                    code = pglRemoteDialog._runQtWindow(command, title, stderr=stderr)
                    if code == 1 and not response.exists(): return None
                    if code != 0:
                        stderr.seek(0)
                        raise RuntimeError(f"Directory picker exited with status {code}. {stderr.read(4000).strip()}")
            else:
                pglDialogs._runDialogScript(script, request, response, "Directory picker")
            selected = json.loads(response.read_text(encoding="utf-8"))
            return None if selected is None else Path(selected)

    ################################################################
    # Select from a list of strings
    ################################################################
    # ========================================================================
    @staticmethod
    def selectItems(items, title="Select items"):
        """Display checkboxes and return zero-based selected positions.

        items is a nonempty list of strings. Duplicate labels are allowed.
        Nothing is selected initially; at least one selection is required.

        Returns selected indices in list order, or None on Cancel/failure.
        VS Code Remote SSH displays the picker on the desktop.
        On the same host, Qt runs in a separate process to avoid notebook conflicts.
        """
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        if not isinstance(items, list) or not items or not all(isinstance(item, str) for item in items):
            raise ValueError("items must be a nonempty list of strings.")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title must be a nonblank string.")

        request = {"title": title, "items": items}
        if not pglDialogs._insideMirroredWindow() and pglRemoteDialog._isRemote():
            try:
                selected = pglRemoteDialog._requestDialog("selectItems", json.dumps(request, ensure_ascii=False))
                return pglDialogs._validateSelection(selected, len(items))
            except Exception as error:
                pglMessages.warning(f"Selection was not obtained. {error}")
                return None

        # Pass display strings through JSON, not Python source interpolation.
        dialogScript = pglDialogs._selectionScript()

        try:
            with tempfile.TemporaryDirectory(prefix="pgl-select-") as directory:
                root = Path(directory)
                inputFile = root / "request.json"
                outputFile = root / "response.json"
                inputFile.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")

                # No interaction timeout: the user may need time to choose.
                pglDialogs._runDialogScript(dialogScript, inputFile, outputFile, "Selection dialog")
                if not outputFile.is_file(): raise RuntimeError("Selection dialog returned no response.")

                selected = json.loads(outputFile.read_text(encoding="utf-8"))
                return pglDialogs._validateSelection(selected, len(items))

        except Exception as error:
            pglMessages.warning(f"Selection was not obtained: {type(error).__name__}: {error}", level=1)
            return None

    # ========================================================================
    @staticmethod
    def chooseItem(items, title="Choose an item", selected=0):
        """Display a list and return the zero-based position of the one chosen.

        items is a nonempty list of strings. The item at position selected
        (default 0, the top) is highlighted so OK confirms it; double-click
        also chooses an item.

        Returns the chosen index, or None on Cancel/failure.
        """
        import json
        import tempfile
        from pathlib import Path

        if not isinstance(items, list) or not items or not all(isinstance(item, str) for item in items):
            raise ValueError("items must be a nonempty list of strings.")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title must be a nonblank string.")
        if type(selected) is not int or not 0 <= selected < len(items): selected = 0

        request = {"title": title, "items": items, "single": True, "selected": selected}
        try:
            if not pglDialogs._insideMirroredWindow() and pglRemoteDialog._isRemote():
                chosen = pglRemoteDialog._requestDialog("selectItems", json.dumps(request, ensure_ascii=False))
            else:
                with tempfile.TemporaryDirectory(prefix="pgl-choose-") as directory:
                    root = Path(directory)
                    inputFile = root / "request.json"
                    outputFile = root / "response.json"
                    inputFile.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
                    pglDialogs._runDialogScript(pglDialogs._selectionScript(), inputFile, outputFile, "Choice dialog")
                    if not outputFile.is_file(): raise RuntimeError("Choice dialog returned no response.")
                    chosen = json.loads(outputFile.read_text(encoding="utf-8"))
            chosen = pglDialogs._validateSelection(chosen, len(items))
        except Exception as error:
            pglMessages.warning(f"Choice was not obtained: {type(error).__name__}: {error}", level=1)
            return None

        # an older remote extension may not know single mode and allow several
        if chosen is None: return None
        return chosen[0]

    # ========================================================================
    @staticmethod
    def _selectionScript():
        return r'''
import json
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QHBoxLayout,
    QListWidget, QListWidgetItem, QPushButton, QVBoxLayout,
)

if __name__ == "__main__":
    requestPath, responsePath = map(Path, sys.argv[1:])
request = json.loads(requestPath.read_text(encoding="utf-8"))

app = QApplication.instance() or QApplication([])
dialog = QDialog()
dialog.setWindowTitle(request["title"])
dialog.setSizeGripEnabled(True)
dialog.setStyleSheet("""
    QDialog { background-color: #1e1f22; }
    QListWidget {
        background-color: #2b2d31;
        color: #eaecef;
        border: 1px solid #3a3d42;
        border-radius: 6px;
        padding: 6px;
    }
    QListWidget::item { padding: 6px; }
    QPushButton {
        background-color: #34373c;
        color: #eaecef;
        border: 1px solid #3a3d42;
        border-radius: 6px;
        padding: 7px 16px;
    }
    QPushButton:hover { background-color: #3f4247; }
    QPushButton:disabled { color: #9aa0a6; }
""")

layout = QVBoxLayout(dialog)
itemList = QListWidget()
layout.addWidget(itemList, 1)

# single mode chooses exactly one item by highlighting it (no checkboxes)
single = bool(request.get("single", False))
for label in request["items"]:
    item = QListWidgetItem(label)
    if single:
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
    else:
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Unchecked)
    itemList.addItem(item)

buttonRow = QHBoxLayout()
selectAllButton = QPushButton("Select all")
selectNoneButton = QPushButton("Select none")
buttonBox = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
okButton = buttonBox.button(QDialogButtonBox.StandardButton.Ok)

for button in [selectAllButton, selectNoneButton] + buttonBox.buttons():
    button.setAutoDefault(False)

def selectedIndices():
    if single: return [itemList.row(item) for item in itemList.selectedItems()]
    return [
        index for index in range(itemList.count())
        if itemList.item(index).checkState() == Qt.CheckState.Checked
    ]

def setSelection(checked):
    state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
    for index in range(itemList.count()):
        itemList.item(index).setCheckState(state)

selectAllButton.clicked.connect(lambda: setSelection(True))
selectNoneButton.clicked.connect(lambda: setSelection(False))
itemList.itemChanged.connect(lambda item: okButton.setEnabled(bool(selectedIndices())))
buttonBox.accepted.connect(dialog.accept)
buttonBox.rejected.connect(dialog.reject)
okButton.setEnabled(False)

if single:
    # highlight the suggested item so OK confirms it, double-click chooses
    itemList.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
    itemList.setStyleSheet("QListWidget::item:selected { background-color: #2f6f3e; color: #ffffff; }")
    itemList.itemSelectionChanged.connect(lambda: okButton.setEnabled(bool(selectedIndices())))
    itemList.itemDoubleClicked.connect(lambda item: dialog.accept())
    itemList.setCurrentRow(int(request.get("selected", 0)))
    okButton.setEnabled(bool(selectedIndices()))
    okButton.setDefault(True)
    selectAllButton.hide()
    selectNoneButton.hide()
buttonRow.addWidget(selectAllButton)
buttonRow.addWidget(selectNoneButton)
buttonRow.addStretch(1)
buttonRow.addWidget(buttonBox)
layout.addLayout(buttonRow)

dialog.resize(720, 450)
screen = app.primaryScreen()
if screen is not None:
    available = screen.availableGeometry()
    dialog.resize(min(dialog.width(), max(1, available.width() - 40)), min(dialog.height(), max(1, available.height() - 60)))
    dialog.move(available.center() - dialog.rect().center())

# Started from a kernel, the dialog is a background app; bring it forward.
# Stay on top like the settings dialog, which may have opened it from a button.
dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
dialog.show()
dialog.raise_()
dialog.activateWindow()
selection = selectedIndices() if dialog.exec() == QDialog.DialogCode.Accepted else None
responsePath.write_text(json.dumps(selection), encoding="utf-8")
'''

    # ========================================================================
    @staticmethod
    def _validateSelection(selected, itemCount):
        if selected is None: return None
        if (
            not isinstance(selected, list) or not selected
            or any(type(index) is not int or not 0 <= index < itemCount for index in selected)
            or len(set(selected)) != len(selected)
        ):
            raise ValueError("Invalid selection response.")
        return sorted(selected)
        
################################################################
#   pglToolDialog.py
#    purpose: Build existing PGL traits dialogs from tool field schemas
################################################################
class pglToolDialog:
    """Portable tool-editor schema backed by the existing traits GUI.

    JSON contains field descriptions and values, not executable class names.
    Only allowlisted field types are converted to traits.

    Runtime editor classes exist only within the current process. They never
    pass through pglSerialize or require public export registration.

    One editor handles one tool. Installation profiles share that tool's
    field layout, as required by the existing settings-list widget.
    """

    @staticmethod
    def validate(document):
        """Validate and copy a tool-editor document without opening a GUI."""
        import re
        from .pglSettings import pglTraitSettings

        if type(document) is not dict or set(document) != {
            "schemaVersion", "toolName", "label", "multipleInstallations",
            "fields", "profiles", "defaultInstallation",
        }:
            raise ValueError("Invalid tool-editor document fields.")

        if type(document["schemaVersion"]) is not int or document["schemaVersion"] != 1:
            raise ValueError("Unsupported tool-editor schema.")
        if type(document["multipleInstallations"]) is not bool:
            raise TypeError("multipleInstallations must be Boolean.")

        def requireText(value, label):
            if (
                not isinstance(value, str) or not value.strip()
                or any(character in value for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError(f"{label} must be a nonblank string without NUL or newlines.")

        requireText(document["toolName"], "toolName")
        requireText(document["label"], "label")

        fields = document["fields"]
        if type(fields) is not dict or not fields:
            raise ValueError("Tool fields must be a nonempty dictionary.")

        reserved = set(pglTraitSettings.class_traits()) | set(dir(pglTraitSettings))
        reserved |= {"profiles", "configNames"}

        def validateValue(value, definition, label):
            if definition["type"] == "bool":
                if type(value) is not bool:
                    raise TypeError(f"{label} must be Boolean.")
            else:
                if not isinstance(value, str):
                    raise TypeError(f"{label} must be a string.")
                if any(character in value for character in ("\x00", "\n", "\r")):
                    raise ValueError(f"{label} must not contain NUL or newlines.")

        for name, definition in fields.items():
            if (
                not isinstance(name, str)
                or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) is None
                or name in reserved
            ):
                raise ValueError(f"Invalid or reserved tool field name: {name!r}")

            requiredKeys = {"type", "default", "label", "help"}
            actionKeys = {"hasSetButton", "buttonLabel", "buttonFunction"}
            if (
                type(definition) is not dict
                or not requiredKeys <= set(definition)
                or set(definition) - requiredKeys - actionKeys
            ):
                raise ValueError(f"Invalid definition for tool field {name!r}.")
            suppliedActionKeys = set(definition) & actionKeys
            if suppliedActionKeys:
                if (
                    suppliedActionKeys != actionKeys
                    or definition["hasSetButton"] is not True
                    or definition["type"] not in ("text", "path")
                ):
                    raise ValueError(f"Invalid action-button metadata for {name!r}.")
                requireText(definition["buttonLabel"], "Button label")
                requireText(definition["buttonFunction"], "Button function")
                # Portable schemas select an explicitly supported action;
                # they cannot name an arbitrary method to execute.
                if (
                    document["toolName"], name, definition["buttonFunction"]
                ) != ("matlab", "executable", "discoverInstallation"):
                    raise ValueError("Unsupported tool-field action.")
            if definition["type"] not in ("text", "path", "bool"):
                raise ValueError(f"Unsupported tool field type: {definition['type']!r}")

            requireText(definition["label"], f"{name} label")
            if not isinstance(definition["help"], str):
                raise TypeError("Field help must be a string.")

            validateValue(definition["default"], definition, f"{name} default")

        profiles = document["profiles"]
        if type(profiles) is not list or not profiles:
            raise ValueError("Supply at least one installation profile.")
        if not document["multipleInstallations"] and len(profiles) != 1:
            raise ValueError("This tool supports only one configuration.")

        names = []
        for profile in profiles:
            if type(profile) is not dict or set(profile) != {"name", "values"}:
                raise ValueError("A profile requires name and values.")

            requireText(profile["name"], "Installation name")
            names.append(profile["name"])

            values = profile["values"]
            if type(values) is not dict or set(values) != set(fields):
                raise ValueError("Profile values must exactly match declared fields.")

            for name, definition in fields.items():
                validateValue(values[name], definition, name)

        if len(set(names)) != len(names):
            raise ValueError("Installation names must be unique.")

        defaultName = document["defaultInstallation"]
        if not isinstance(defaultName, str) or defaultName not in names:
            raise ValueError("defaultInstallation must identify one profile.")

        return deepcopy(document)

    @classmethod
    def build(cls, document):
        """Build the existing traits editor from a validated tool schema.

        Multiple installations:
            Show the installation selector, editable names, default checkbox,
            and New/Copy/Delete controls.

        Single configuration:
            Show configuration fields directly, without a profile selector,
            name, default checkbox, or profile-management controls.

        Runtime editor classes remain local to this process. Only the plain
        document returned by extract() crosses the process boundary.
        """
        from traitlets import Bool, Instance, List, Unicode

        from .pglSettings import pglTraitSettings

        document = cls.validate(document)
        multiple = document["multipleInstallations"]

        traits = {
            "__module__": __name__,
            "name": Unicode(
                "New installation",
                visible=multiple,
                enabled=multiple,
                help="Unique name for this installation profile.",
            ),
        }

        for name, definition in document["fields"].items():
            options = {
                "help": definition["help"],
                "traitDisplayName": definition["label"],
            }

            if definition["type"] == "bool":
                trait = Bool(definition["default"], **options)
            else:
                trait = Unicode(definition["default"], **options)
                if definition["type"] == "path":
                    matlabInstallation = (
                        document["toolName"] == "matlab" and name == "executable"
                    )
                    trait = trait.tag(
                        isPath=True,
                        pathType=(
                            "file" if name == "executable" and not matlabInstallation
                            else "directory"
                        ),
                        selectApplicationBundle=matlabInstallation,
                    )

            if definition.get("hasSetButton", False):
                trait = trait.tag(
                    hasSetButton=True,
                    buttonLabel=definition["buttonLabel"],
                    buttonFunction=definition["buttonFunction"],
                )

            # Advanced installation preference: retain the value without displaying it.
            if document["toolName"] == "glmsingle" and name == "editableInstall":
                trait = trait.tag(visible=False)

            traits[name] = trait

        # Build from allowlisted traits, not executable source or class names
        # supplied by the document.
        if document["toolName"] == "matlab":
            # A known callback, not a dynamic import/eval from schema data.
            def discoverInstallation(self):
                return cls._discoverMatlabInstallation(self)

            traits["discoverInstallation"] = discoverInstallation

        profileClass = type("pglToolProfileEditor", (pglTraitSettings,), traits)

        profiles = []
        for record in document["profiles"]:
            profile = profileClass()
            profile.name = record["name"]
            profile.isDefault = record["name"] == document["defaultInstallation"]

            for name, value in record["values"].items():
                setattr(profile, name, value)

            profiles.append(profile)

        if not multiple:
            # No List trait means no configuration-name selector is rendered.
            # Keep the internal name solely for document round-trip identity.
            return cls._attachValidationButton(document, profiles[0])

        profileTrait = List(
            Instance(profileClass),
            settingsListKey="name",
            buttons=True,
            setDefault=True,
            hideKey=False,
            traitDisplayName="Installation",
            help="Select the installation to edit. The default is explicitly marked.",
        )
        editorClass = type(
            "pglToolEditor",
            (pglTraitSettings,),
            {
                "__module__": __name__,
                "profiles": profileTrait,
            },
        )

        # Display the default first. Selecting a row for editing does not itself
        # change the explicitly marked default installation.
        profiles.sort(key=lambda profile: not profile.isDefault)
        editor = editorClass()
        editor.profiles = profiles
        return cls._attachValidationButton(document, editor)

    @classmethod
    def extract(cls, document, editor):
        """Return edited values without serializing runtime editor classes.

        Single-configuration tools retain their internal profile identity
        without displaying or editing that identity in the GUI.

        Multiple-installation tools return the edited profile names and require
        exactly one explicitly selected default.
        """
        document = cls.validate(document)

        if not document["multipleInstallations"]:
            originalName = document["profiles"][0]["name"]

            edited = {
                **document,
                "profiles": [{
                    "name": originalName,
                    "values": {
                        name: getattr(editor, name)
                        for name in document["fields"]
                    },
                }],
                "defaultInstallation": originalName,
            }
            return cls.validate(edited)

        profiles = list(editor.profiles)
        defaults = [profile.name for profile in profiles if profile.isDefault]

        if len(defaults) != 1:
            raise ValueError("Select exactly one default installation.")

        edited = {
            **document,
            "profiles": [
                {
                    "name": profile.name,
                    "values": {
                        name: getattr(profile, name)
                        for name in document["fields"]
                    },
                }
                for profile in profiles
            ],
            "defaultInstallation": defaults[0],
        }
        return cls.validate(edited)
    @classmethod
    def _selectedValidationDocument(cls, document, editor):
        """Snapshot only the currently displayed profile's edited values.

        The existing settings-list widget moves the displayed profile to
        profiles[0]. isDefault does not select what this button validates.

        Other profiles are neither read nor validated here.
        """
        if document["multipleInstallations"]:
            if not editor.profiles:
                raise ValueError("No displayed installation profile.")
            profile = editor.profiles[0]
            profileName = profile.name
        else:
            profile = editor
            profileName = document["profiles"][0]["name"]

        snapshot = {
            **document,
            "profiles": [{
                "name": profileName,
                "values": {
                    name: getattr(profile, name) for name in document["fields"]
                },
            }],
            # This is only the worker's one-profile snapshot. It does not
            # change the real editor's or saved configuration's default.
            "defaultInstallation": profileName,
        }
        return cls.validate(snapshot)

    @classmethod
    def _attachValidationButton(cls, document, editor):
        """Attach the ordinary settings.buttons callback; no GUI code here."""
        document = cls.validate(document)
        if document["toolName"] not in ("afni", "matlab", "glmsingle"):
            return editor

        def validateConfiguration(self):
            cls._validateEditor(document, self)

        type(editor).buttons = [("Validate", "validateConfiguration")]
        type(editor).validateConfiguration = validateConfiguration
        return editor

    @classmethod
    def _validateEditor(cls, document, editor):
        """Check only the displayed profile using a separate worker process.

        Follows the existing synchronous settings-button convention: the
        configuration dialog waits until completion. Worker logs are retained.

        Each probe has a 120-second subprocess deadline, not a hard deadline
        for all environment capture/hashing. MATLAB may execute startup code
        and check out a license. No dependency installation occurs.

        Records stay on the copied root editor. They are published only after
        OK saves matching profile names/values. Cancel publishes nothing.
        """
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        from .pglMessages import pglMessages

        workingDirectory = None
        owner = getattr(editor, "_dialog", None)

        try:
            snapshot = cls._selectedValidationDocument(document, editor)
            selected = snapshot["profiles"][0]
            workingDirectory = Path(tempfile.mkdtemp(prefix="pgl-tool-validation-"))
            requestPath = workingDirectory / "request.json"
            responsePath = workingDirectory / "response.json"

            requestPath.write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            pglMessages.print(
                f"Validating {snapshot['label']} / {selected['name']} only.\n"
                f"Retained diagnostics: {workingDirectory}"
            )

            workerCode = r"""
import importlib
import json
import sys
from pathlib import Path

packageDirectory = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(packageDirectory.parent))
module = importlib.import_module("pgl.pglExternalTools")
if Path(module.__file__).resolve() != packageDirectory / "pglExternalTools.py":
    raise RuntimeError("Validation worker imported a different PGL checkout.")

base = module.pglExternalTool
requestPath = Path(sys.argv[2])
responsePath = Path(sys.argv[3])
with requestPath.open("rb") as source:
    content = source.read(1024 * 1024 + 1)
if len(content) > 1024 * 1024:
    raise ValueError("Validation request exceeds 1 MiB.")
document = module._copyProvenance(json.loads(content))

if type(document) is not dict:
    raise ValueError("Invalid tool document.")
toolName = document.get("toolName")
if toolName not in ("afni", "matlab", "glmsingle"):
    raise ValueError("Unsupported validation adapter.")
adapter = base.registeredTools()[toolName]

profiles = document.get("profiles")
if type(profiles) is not list or len(profiles) != 1:
    raise ValueError("Validate must receive exactly one displayed profile.")
profile = profiles[0]
if type(profile) is not dict or set(profile) != {"name", "values"}:
    raise ValueError("Invalid validation profile.")
name = profile["name"]
if (
    not isinstance(name, str) or not name.strip()
    or any(character in name for character in ("\x00", "\n", "\r"))
):
    raise ValueError("Invalid profile name.")
values = profile["values"]
if type(values) is not dict or set(values) != set(adapter.configurationFields):
    raise ValueError("Invalid validation fields.")
adapter._settingsFromValues(values)
if document.get("defaultInstallation") != name:
    raise ValueError("Invalid one-profile validation snapshot.")

configPath = requestPath.parent / "worker-tools.json"
base._writeToolSettings(configPath, {
    "schemaVersion": 2,
    "tools": {
        toolName: {
            "defaultInstallation": name,
            "installations": {name: values},
        },
    },
})

# Even temporary adapter constructors use this explicit snapshot, never the
# ordinary tools.json. A blank field retains its requested discovery policy.
base._toolSettingsPath = staticmethod(
    lambda configFile=None: configPath if configFile is None
    else Path(configFile).expanduser().absolute()
)

if toolName == "matlab":
    requested = values["executable"]
    if requested.strip():
        base._printConfigurationProgress(
            "Validating MATLAB installation: " + requested
        )
    else:
        base._printConfigurationProgress("Discovering MATLAB for validation…")

    try:
        resolved = adapter._findExecutable(requested if requested.strip() else None)
    except Exception as error:
        base._printConfigurationProgress(
            "MATLAB executable could not be resolved: "
            + type(error).__name__ + ": " + str(error)
        )
    else:
        base._printConfigurationProgress(
            "Validating MATLAB executable: " + str(resolved)
        )
else:
    base._printConfigurationProgress(
        "Validating " + (adapter.toolLabel or toolName)
        + " configuration: " + name
        + "\\n" + json.dumps(values, ensure_ascii=False)
    )

adapter.validate(
    timeout=120.0,
    cacheDirectory=requestPath.parent / "probe-logs",
    configFile=configPath,
    printOutput=False,
)

cachePath = configPath.with_name("worker-tools.status.json")
cache = json.loads(cachePath.read_text(encoding="utf-8"))
record = {
    "toolName": toolName,
    "installation": name,
    **cache["tools"][toolName][name],
}
with responsePath.open("x", encoding="utf-8") as target:
    json.dump(
        {"schemaVersion": 1, "records": [record]},
        target, ensure_ascii=False, indent=2, allow_nan=False,
    )
"""
            stdoutPath = workingDirectory / "stdout.log"
            stderrPath = workingDirectory / "stderr.log"
            with stdoutPath.open("xb") as stdout, stderrPath.open("xb") as stderr:
                result = subprocess.run(
                    [
                        sys.executable, "-c", workerCode,
                        str(Path(__file__).resolve().parent),
                        str(requestPath), str(responsePath),
                    ],
                    cwd=str(workingDirectory),
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    check=False,
                )

            if result.returncode != 0:
                with stderrPath.open("rb") as source:
                    source.seek(max(0, stderrPath.stat().st_size - 8000))
                    details = source.read(8000).decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"Validation worker exited with code {result.returncode}.\n"
                    + (details.strip() or "See retained worker logs.")
                )

            with responsePath.open("rb") as source:
                content = source.read(16 * 1024 * 1024 + 1)
            if len(content) > 16 * 1024 * 1024:
                raise ValueError("Validation response exceeds 16 MiB.")
            response = json.loads(content)
            if (
                type(response) is not dict
                or set(response) != {"schemaVersion", "records"}
                or type(response["schemaVersion"]) is not int
                or response["schemaVersion"] != 1
                or type(response["records"]) is not list
                or len(response["records"]) != 1
            ):
                raise ValueError("Expected exactly one validation result.")

            record = response["records"][0]
            if (
                record["toolName"] != snapshot["toolName"]
                or record["installation"] != selected["name"]
                or record["context"]["configuration"] != selected["values"]
            ):
                raise ValueError("Validation result does not match the displayed snapshot.")

            report = record["report"]
            lines = [f"{record['installation']}: {report['status']}"]
            if report["version"]: lines.append(f"Version: {report['version']}")
            if report["location"]: lines.append(f"Location: {report['location']}")
            if report["diagnostic"]: lines.append(report["diagnostic"])

            editor._toolValidationRecords = [
                *getattr(editor, "_toolValidationRecords", []), record,
            ]

            headline = (
                "Displayed configuration passed validation."
                if report["available"] is True else
                "Displayed configuration did not pass validation."
            )
            details = (
                "\n".join(lines)
                + f"\n\nRetained diagnostics: {workingDirectory}\n\n"
                "Other profiles were not checked.\n"
                "OK publishes this result only if the saved name and values match.\n"
                "Cancel leaves saved settings/status unchanged."
            )
            pglMessages.print(headline + "\n" + details)

            message = QMessageBox(owner)
            message.setWindowTitle("Tool validation")
            message.setTextFormat(Qt.TextFormat.PlainText)
            message.setIcon(
                QMessageBox.Icon.Information if report["available"] is True
                else QMessageBox.Icon.Warning
            )
            message.setText(headline)
            message.setInformativeText(details)
            message.exec()

        except Exception as error:
            location = str(workingDirectory) if workingDirectory is not None else "(none created)"
            details = (
                f"{type(error).__name__}: {error}\n\n"
                f"Retained diagnostics: {location}"
            )
            pglMessages.warning(f"Tool validation could not be completed:\n{details}")
            message = QMessageBox(owner)
            message.setWindowTitle("Tool validation failed")
            message.setTextFormat(Qt.TextFormat.PlainText)
            message.setIcon(QMessageBox.Icon.Warning)
            message.setText("Tool validation could not be completed.")
            message.setInformativeText(details)
            message.exec()

    @staticmethod
    def _matlabInstallationSuggestion(location):
        """Convert a resolved macOS bundle executable to its installation.

        Preserve other executable locations, including unusual layouts.
        This is a display suggestion, not a runtime availability check.
        """
        from pathlib import Path

        if not isinstance(location, str) or not location.strip():
            return None

        path = Path(location)
        if not path.is_absolute():
            return None

        if (
            path.name == "matlab"
            and path.parent.name == "bin"
            and path.parent.parent.name.lower().endswith(".app")
        ):
            return str(path.parent.parent)

        return str(path)

    @classmethod
    def _fillMatlabInstallation(cls, document, editor, record):
        """Fill only the displayed blank MATLAB field after successful discovery.

        Returns True when the editor and visible widget were updated.
        The caller must then validate the explicit selection. The automatic
        discovery report is not relabeled as an explicit-configuration check.

        Does not save settings, change defaults, or access other profiles.
        """
        if document["toolName"] != "matlab":
            return False
        if record["toolName"] != "matlab":
            return False
        if record["report"]["available"] is not True:
            return False

        checkedValues = record["context"]["configuration"]
        checkedExecutable = checkedValues.get("executable")
        if not isinstance(checkedExecutable, str) or checkedExecutable.strip():
            return False

        if document["multipleInstallations"]:
            if not editor.profiles: return False
            profile = editor.profiles[0]
            profileName = profile.name
        else:
            profile = editor
            profileName = document["profiles"][0]["name"]

        if profileName != record["installation"]:
            return False

        currentValues = {
            name: getattr(profile, name) for name in document["fields"]
        }
        if currentValues != checkedValues:
            return False

        suggestion = cls._matlabInstallationSuggestion(record["report"]["location"])
        if suggestion is None: return False

        # The existing text widget setter blocks edit signals. Locate the
        # displayed field before changing the model so failures cannot quietly
        # leave the text showing a different value from the actual settings.
        setter = None
        owner = getattr(editor, "_dialog", None)
        if owner is not None:
            if document["multipleInstallations"]:
                matchingStates = [
                    state for state in owner._selectedSettings.values()
                    if state.get("object") is profile
                ]
                if len(matchingStates) != 1:
                    raise RuntimeError("Could not identify the displayed MATLAB profile widget.")
                widgetKey = matchingStates[0]["key"]
            else:
                widgetKey = ("root",)

            entry = owner.traitWidgets.get(widgetKey, {}).get("executable")
            if entry is None or not callable(entry.get("setter")):
                raise RuntimeError("Could not identify the MATLAB installation editor.")
            setter = entry["setter"]

        previous = profile.executable
        profile.executable = suggestion
        try:
            if setter is not None: setter(suggestion)
        except Exception:
            profile.executable = previous
            raise

        return True

    @staticmethod
    def _discoverMatlabInstallation(profile):
        """Return a discovered installation for the existing text-action setter.

        No MATLAB process is started. Cancel/no candidates/error preserves the
        previous value. Multiple candidates require an explicit single choice.
        """
        from .pglExternalTools import pglMATLAB

        previous = profile.executable
        pglMATLAB._printConfigurationProgress("Discovering MATLAB installations…")

        try:
            candidates = pglMATLAB._discoverInstallations()
            if not candidates:
                pglMATLAB._printConfigurationProgress(
                    "No MATLAB installation found. The field was left unchanged."
                )
                pglMessages.warning(
                    "No MATLAB installation found on PATH or in /Applications. "
                    "Use Browse or enter the installation path."
                )
                return previous

            if len(candidates) == 1:
                selected = candidates[0]
            else:
                indices = pglDialogs.selectItems(
                    candidates, title="Choose one MATLAB installation",
                )
                if indices is None:
                    pglMATLAB._printConfigurationProgress(
                        "MATLAB discovery selection cancelled; field unchanged."
                    )
                    return previous
                if len(indices) != 1:
                    pglMATLAB._printConfigurationProgress(
                        "Select exactly one MATLAB installation; field unchanged."
                    )
                    pglMessages.warning("Please click Discover again and select exactly one installation.")
                    return previous
                selected = candidates[indices[0]]

            pglMATLAB._printConfigurationProgress(
                f"Discovered MATLAB installation: {selected}\n"
                "The displayed field was selected; runtime validation has not run."
            )
            return selected

        except Exception as error:
            pglMATLAB._printConfigurationProgress(
                f"MATLAB discovery failed: {type(error).__name__}: {error}\n"
                "The installation field was left unchanged."
            )
            return previous
    
    
    


################################################################
# pgl programs as desktop applications
################################################################
class _pglDesktopApp:
    """A pgl program as a desktop application: its name and icon, and a launcher to open it.

    The apps are DATABASE (PGL Database, the database viewer) and LAUNCHER
    (PGL Launcher, pgl.launcher()). Each is a command (pglDatabase, pglLauncher;
    see pyproject.toml), and installLaunchers() adds an application for each
    to open from the Finder, Start menu or desktop (install.py runs it); PGL
    Launcher only on macOS, since runs need mglMetal (installableApps()).

    The icon shows on the app's windows, its Dock icon (macOS), taskbar
    button (Windows) and window list entry (Linux). The images in pgl/icons
    (<iconName>_16.png to _1024.png) are the sizes Qt chooses from, so small
    icons use the simplified artwork drawn for them; <iconName>.icns, .ico and
    .svg are for the launchers. PGL Launcher shows its dialogs in its own
    process (dialogsInProcess), so they belong to its Dock icon; windows it
    opens in other processes (e.g. the output log of a run) take its name and
    icon from the environment (current()).
    """
    ICON_DIRECTORY = Path(__file__).resolve().parent / "icons"
    SIZES = (16, 20, 22, 24, 32, 40, 48, 64, 96, 128, 256, 512, 1024)
    ENVIRONMENT_KEY = "PGL_DESKTOP_APP"
    # set by a desktop app that shows pglDialogs.traitsDialog dialogs in its own process (PGL Launcher)
    dialogsInProcess = False

    # =====================================================================
    def __init__(self, command, name, iconName, entry, comment):
        self.command, self.name, self.iconName, self.entry, self.comment = command, name, iconName, entry, comment
        self.identifier = f"pgl.{command}"

    # =====================================================================
    @classmethod
    def apps(cls):
        return (cls.DATABASE, cls.LAUNCHER)

    # =====================================================================
    @classmethod
    def current(cls):
        """The app this process belongs to (named in the environment by a background app, see markEnvironment), or None."""
        command = os.environ.get(cls.ENVIRONMENT_KEY)
        return next((app for app in cls.apps() if app.command == command), None)

    # =====================================================================
    def markEnvironment(self):
        """Name this app in the environment, so the windows it opens in other processes show its name and icon."""
        os.environ[self.ENVIRONMENT_KEY] = self.command

    # =====================================================================
    def start(self):
        """The QApplication of the app's own process, with its name and icon (call before any other Qt use)."""
        self.prepare()
        app = QApplication.instance() or QApplication(sys.argv)
        self.apply(app)
        self.refreshLauncherIcon()
        return app

    ################################################################
    # Name and icon
    ################################################################
    # =====================================================================
    def prepare(self):
        """Before the QApplication is created: name the process, so the Dock and taskbar show the app rather than Python.

        On Windows, a process of its own (AppUserModelID) keeps the taskbar
        from grouping the app with python.exe and showing its icon. On macOS,
        the Dock and menu bar show this name instead of "Python".
        """
        try:
            if sys.platform == "win32":
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(self.identifier)
            elif sys.platform == "darwin":
                from Foundation import NSBundle
                info = NSBundle.mainBundle().localizedInfoDictionary() or NSBundle.mainBundle().infoDictionary()
                if info is not None: info["CFBundleName"] = self.name
        except Exception:
            pass  # only the name shown beside the icon (e.g. pyobjc is not installed)

    # =====================================================================
    def icon(self):
        """The icon at every size there is an image for (an empty QIcon if none are installed)."""
        from PySide6.QtGui import QIcon
        icon = QIcon()
        for size in self.SIZES:
            path = self.ICON_DIRECTORY / f"{self.iconName}_{size}.png"
            if path.is_file(): icon.addFile(str(path))
        return icon

    # =====================================================================
    def apply(self, app, *, secondary=False):
        """Give the application (and so every window it opens) the app's icon.

        secondary: a window the app opens in another process. On macOS it gets
        no Dock icon of its own, since keeping that in the Dock would keep
        Python rather than the app.
        """
        if secondary and sys.platform == "darwin":
            try:
                from AppKit import NSApplication, NSApplicationActivationPolicyAccessory
                NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)
            except ImportError:
                pass  # without pyobjc it shows a Dock icon of its own (with the app's icon)
        icon = self.icon()
        if icon.isNull():
            pglMessages.warning(f"The {self.name} icons are missing from {self.ICON_DIRECTORY}, so it shows the default icon. Reinstall pgl to restore them.", level=1)
            return
        app.setWindowIcon(icon)
        # Linux desktops that match windows to the installed desktop entry (e.g. under Wayland) use its icon
        if sys.platform.startswith("linux"): app.setDesktopFileName(self.command)

    ################################################################
    # Launchers
    ################################################################
    # =====================================================================
    @classmethod
    def installableApps(cls):
        """The apps installLaunchers() adds: both on macOS; elsewhere only PGL Database, since runs need mglMetal (macOS only)."""
        return cls.apps() if sys.platform == "darwin" else (cls.DATABASE,)

    # =====================================================================
    @classmethod
    def installLaunchers(cls):
        """Add the launchers for this user (PGL Database, and PGL Launcher on macOS); returns True if all were installed."""
        return all([app.installLauncher() is not None for app in cls.installableApps()])

    # =====================================================================
    def launchArguments(self):
        """The arguments after this Python that start the app: -c "from <module> import <function>; <function>()"."""
        module, function = self.entry.split(":")
        return ["-c", f"from {module} import {function}; {function}()"]

    # =====================================================================
    def installLauncher(self):
        """Add the app's launcher for this user, starting it with this Python; returns where, or None after a warning.

        macOS: ~/Applications/<name>.app. Windows: a Start menu shortcut.
        Linux: a desktop entry (<command>.desktop) and the icons, under
        ~/.local/share. Installing again replaces the launcher.
        """
        try:
            if sys.platform == "darwin": where = self._installMacApp()
            elif sys.platform == "win32": where = self._installWindowsShortcut()
            else: where = self._installDesktopEntry()
        except (OSError, subprocess.CalledProcessError) as error:
            detail = getattr(error, "stderr", None) or error
            pglMessages.warning(f"Could not install the {self.name} launcher: {detail}. The {self.command} command still opens it.")
            return None
        if where is not None: pglMessages.message(f"Installed {self.name}: {where}")
        return where

    # =====================================================================
    def refreshLauncherIcon(self):
        """Give an installed launcher the icon pgl now has, if it has an older one; returns True if it was updated.

        The launcher keeps a copy of the icon from when it was installed, which
        the Dock (an app kept in it, while not running), Finder and the desktop
        menus show; the app's windows use pgl/icons directly. Called as the app
        starts (start()), so new icons reach the launcher without installing it
        again. Updated in place, so an app kept in the Dock stays there.
        Windows shortcuts use pgl/icons directly, so need nothing.
        """
        import filecmp
        import shutil
        try:
            if sys.platform == "darwin":
                import plistlib
                app = Path.home() / "Applications" / f"{self.name}.app"
                icns = app / "Contents" / "Resources" / f"{self.iconName}.icns"
                source = self.ICON_DIRECTORY / f"{self.iconName}.icns"
                if not icns.is_file() or not source.is_file() or filecmp.cmp(icns, source, shallow=False): return False
                with open(app / "Contents" / "Info.plist", "rb") as handle:
                    if plistlib.load(handle).get("CFBundleIdentifier") != self.identifier: return False
                shutil.copy2(source, icns)
                self._setMacIcon(app, icns)
                return True
            if sys.platform.startswith("linux"):
                data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
                installed = data / "icons" / "hicolor" / "256x256" / "apps" / f"{self.iconName}.png"
                entry = data / "applications" / f"{self.command}.desktop"
                if not entry.is_file() or not installed.is_file() or filecmp.cmp(installed, self.ICON_DIRECTORY / f"{self.iconName}_256.png", shallow=False): return False
                self._installDesktopEntry()
                return True
        except (OSError, ValueError) as error:
            pglMessages.warning(f"Could not update the {self.name} launcher's icon ({error}). Installing the launchers again updates it.", level=1)
        return False

    # =====================================================================
    @staticmethod
    def _setMacIcon(app, icns):
        """Show icns as the app's icon in the Finder and Dock, and tell Launch Services about it."""
        # macOS 26 and later draw an app's own icon on a gray rounded plate unless it fills a rounded square;
        # the same icon set as the bundle's custom icon (as Finder's Get Info does) shows as drawn, with its transparency
        try:
            from AppKit import NSImage, NSWorkspace
            image = NSImage.alloc().initWithContentsOfFile_(str(icns))
            if image is not None: NSWorkspace.sharedWorkspace().setIcon_forFile_options_(image, str(app), 0)
        except ImportError:
            pass  # without pyobjc the launcher keeps its own icon (on the plate)
        # a newer modification time makes the Finder and Dock read the icon again
        os.utime(app)
        # tell Launch Services about it, so the Finder and Spotlight show its icon and name now
        register = Path("/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister")
        if register.exists(): subprocess.run([str(register), "-f", str(app)], capture_output=True)

    # =====================================================================
    def _installMacApp(self):
        """~/Applications/<name>.app: an app bundle whose program starts the app with this Python."""
        import plistlib
        import shlex
        import shutil
        app = Path.home() / "Applications" / f"{self.name}.app"
        contents = app / "Contents"
        if app.exists():
            # replace only an earlier launcher, never another app of the same name
            try:
                with open(contents / "Info.plist", "rb") as handle: identifier = plistlib.load(handle).get("CFBundleIdentifier")
            except (OSError, plistlib.InvalidFileException):
                identifier = None
            if identifier != self.identifier:
                pglMessages.warning(f"{app} is not a {self.name} launcher, so it was left alone. Move or rename it, then install the launcher again.")
                return None
            shutil.rmtree(app)
        (contents / "MacOS").mkdir(parents=True)
        (contents / "Resources").mkdir()
        icns = contents / "Resources" / f"{self.iconName}.icns"
        shutil.copy2(self.ICON_DIRECTORY / f"{self.iconName}.icns", icns)
        info = {"CFBundleName": self.name, "CFBundleDisplayName": self.name, "CFBundleIdentifier": self.identifier,
                "CFBundleExecutable": self.command, "CFBundleIconFile": icns.name, "CFBundlePackageType": "APPL",
                "CFBundleShortVersionString": "1.0", "NSHighResolutionCapable": True}
        with open(contents / "Info.plist", "wb") as handle: plistlib.dump(info, handle)
        program = contents / "MacOS" / self.command
        program.write_text(f'#!/bin/sh\nexec {shlex.join([sys.executable, *self.launchArguments()])} "$@"\n', encoding="utf-8")
        program.chmod(0o755)
        self._setMacIcon(app, icns)
        return app

    # =====================================================================
    def _installWindowsShortcut(self):
        """A Start menu shortcut, <name>, that starts the app with this Python (pythonw.exe: no console window)."""
        programs = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        programs.mkdir(parents=True, exist_ok=True)
        shortcut = programs / f"{self.name}.lnk"
        pythonw = Path(sys.executable).with_name("pythonw.exe")
        # the values go through the environment, so no quoting can break the script
        script = ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:PGL_SHORTCUT); $s.TargetPath = $env:PGL_TARGET; "
                  "$s.Arguments = $env:PGL_ARGUMENTS; $s.IconLocation = $env:PGL_ICON; $s.WorkingDirectory = $env:USERPROFILE; "
                  "$s.Description = $env:PGL_COMMENT; $s.Save()")
        environment = {**os.environ, "PGL_SHORTCUT": str(shortcut), "PGL_TARGET": str(pythonw if pythonw.is_file() else Path(sys.executable)),
                       "PGL_ARGUMENTS": subprocess.list2cmdline(self.launchArguments()), "PGL_ICON": str(self.ICON_DIRECTORY / f"{self.iconName}.ico"), "PGL_COMMENT": self.comment}
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], env=environment, check=True, capture_output=True, text=True)
        return shortcut

    # =====================================================================
    def _installDesktopEntry(self):
        """~/.local/share/applications/<command>.desktop, with the icons in ~/.local/share/icons/hicolor (Icon=<iconName>)."""
        import shutil
        data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
        icons = data / "icons" / "hicolor"
        for size in self.SIZES:
            target = icons / f"{size}x{size}" / "apps" / f"{self.iconName}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.ICON_DIRECTORY / f"{self.iconName}_{size}.png", target)
        (icons / "scalable" / "apps").mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.ICON_DIRECTORY / f"{self.iconName}.svg", icons / "scalable" / "apps" / f"{self.iconName}.svg")
        entry = data / "applications" / f"{self.command}.desktop"
        entry.parent.mkdir(parents=True, exist_ok=True)
        # each Exec argument quoted, escaping ", `, $ and \ (Desktop Entry Specification)
        command = " ".join('"' + re.sub(r'(["`$\\])', r"\\\1", argument) + '"' for argument in [sys.executable, *self.launchArguments()])
        entry.write_text("[Desktop Entry]\nType=Application\n"
                         f"Name={self.name}\nComment={self.comment}\nExec={command}\n"
                         f"Icon={self.iconName}\nTerminal=false\nCategories=Science;Education;\n", encoding="utf-8")
        # refresh the menus' caches where these tools are installed (desktops also notice on their own)
        for refresh in (["update-desktop-database", str(entry.parent)], ["gtk-update-icon-cache", "-q", "-t", str(icons)]):
            if shutil.which(refresh[0]): subprocess.run(refresh, capture_output=True)
        return entry


_pglDesktopApp.DATABASE = _pglDesktopApp("pglDatabase", "PGL Database", "pgl", "pgl.pglDatabaseViewer:main", "Browse PGL databases")
_pglDesktopApp.LAUNCHER = _pglDesktopApp("pglLauncher", "PGL Launcher", "pgl-display", "pgl.pglSettings:main", "Run PGL experiments and edit their settings")
