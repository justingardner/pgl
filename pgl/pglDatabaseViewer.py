################################################################
#   filename: pglDatabaseViewer.py
#    purpose: Interactive viewer for PGL databases
#         by: JLG
#       date: 12/23/2026
################################################################

from contextlib import contextmanager
from functools import partial
from html import escape
from io import StringIO
from itertools import count
import os
from queue import PriorityQueue
import re
from pathlib import Path
import subprocess
import sys
from threading import Lock, Thread, local

from datetime import datetime

from PySide6.QtCore import QByteArray, QPointF, QRectF, QSettings, Qt, QSignalBlocker, Signal, Slot, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QScrollArea, QStackedWidget, QGraphicsItem, QGraphicsObject, QGraphicsPathItem, QGraphicsPolygonItem, QGraphicsScene,
    QGraphicsSimpleTextItem, QGraphicsView, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox,
    QPushButton, QSizePolicy, QSplitter, QSplitterHandle, QToolButton, QVBoxLayout, QWidget,
)

from .pglDatabase import pglDatabase
from .pglDialog import CenteredComboBox, _pglTraitsDialog
from .pglMessages import pglMessages
from .pglPostgres import pglPostgres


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
            tab = self.splitter().tab
            if tab.geometry().contains(event.position().toPoint()):
                self.tabPressPosition = event.globalPosition().toPoint()
        super().mousePressEvent(event)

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
            tab = self.splitter().tab
            if tab.geometry().contains(event.position().toPoint()):
                tab.click()


class _pglPaneSplitter(QSplitter):
    # =====================================================================
    def __init__(self, orientation, pane, workspace, initialSize):
        super().__init__(orientation)
        top = orientation == Qt.Vertical
        self.paneIndex = 0 if top else 1
        self.paneName = "top" if top else "right"
        self.openArrow = Qt.DownArrow if top else Qt.LeftArrow
        self.closeArrow = Qt.UpArrow if top else Qt.RightArrow
        self.savedSize = initialSize

        self.addWidget(pane if top else workspace)
        self.addWidget(workspace if top else pane)
        self.setCollapsible(1 - self.paneIndex, False)
        self.setStretchFactor(1 - self.paneIndex, 1)
        self.setHandleWidth(14)
        handle = self.handle(1)
        self.tab = QToolButton(handle)
        self.tab.setAutoRaise(True)
        # The whole divider owns the drag gesture, including the arrow.
        self.tab.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.tab.setFixedSize(36 if top else 14, 14 if top else 36)
        layout = QHBoxLayout(handle)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tab, alignment=Qt.AlignCenter)
        self.tab.clicked.connect(self.togglePane)
        self.splitterMoved.connect(self.updateTab)

        sizes = [initialSize, 480] if top else [680, initialSize]
        self.setSizes(sizes)
        self.updateTab()

    # =====================================================================
    def createHandle(self):
        return _pglPaneHandle(self.orientation(), self)

    # =====================================================================
    def rememberPaneSize(self):
        size = self.sizes()[self.paneIndex]
        if size > 0:
            self.savedSize = size

    # =====================================================================
    def savePane(self, preferences):
        # Qt's splitter state alone does not record where our tab should reopen.
        self.rememberPaneSize()
        preferences.setValue(f"{self.paneName}/sizes", self.sizes())
        preferences.setValue(f"{self.paneName}/expandedSize", self.savedSize)

    # =====================================================================
    def restorePane(self, preferences):
        sizes = preferences.value(f"{self.paneName}/sizes")
        if not isinstance(sizes, list) or len(sizes) != 2: return
        try:
            sizes = [int(size) for size in sizes]
            expandedSize = int(preferences.value(f"{self.paneName}/expandedSize", self.savedSize))
        except (TypeError, ValueError):
            return
        if min(sizes) < 0 or sum(sizes) == 0 or expandedSize <= 0: return
        self.savedSize = expandedSize
        self.setSizes(sizes)
        self.updateTab()

    # =====================================================================
    def togglePane(self):
        sizes = self.sizes()
        total = sum(sizes)
        if sizes[self.paneIndex]:
            self.rememberPaneSize()
            size = 0
        else:
            size = min(self.savedSize, total)
        sizes[self.paneIndex] = size
        sizes[1 - self.paneIndex] = total - size
        self.setSizes(sizes)
        self.updateTab()

    # =====================================================================
    def showPane(self, minimumSize=0):
        """Open the pane if it is collapsed, at least minimumSize wide (or tall)."""
        sizes = self.sizes()
        total = sum(sizes)
        size = sizes[self.paneIndex] or self.savedSize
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
        action = "Collapse" if expanded else "Open"
        label = f"{action} {self.paneName} pane"
        self.tab.setAccessibleName(label)
        self.handle(1).setToolTip(f"Drag to resize. Click the arrow to {action.lower()} the {self.paneName} pane.")


###########################################################################
# Background session access
###########################################################################
class _pglThreadOutput:
    """Stands in for sys.stdout or sys.stderr so one thread's printing can be
    captured (e.g. run.print() on the session worker) while other threads keep
    printing normally. _stream is the original stream, which is also where
    pglMessages looks to decide whether output shows colors.
    """

    # =====================================================================
    def __init__(self, stream):
        self._stream = stream
        self._local = local()

    # =====================================================================
    @classmethod
    def install(cls):
        """Wrap sys.stdout and sys.stderr once."""
        for name in ("stdout", "stderr"):
            if not isinstance(getattr(sys, name), cls): setattr(sys, name, cls(getattr(sys, name)))

    # =====================================================================
    @staticmethod
    @contextmanager
    def capture(buffer):
        """Send this thread's printing (stdout and stderr) to buffer while active."""
        streams = [stream for stream in (sys.stdout, sys.stderr) if isinstance(stream, _pglThreadOutput)]
        previous = [getattr(stream._local, "buffer", None) for stream in streams]
        for stream in streams: stream._local.buffer = buffer
        try:
            yield buffer
        finally:
            for stream, earlier in zip(streams, previous): stream._local.buffer = earlier

    # =====================================================================
    def write(self, text):
        target = getattr(self._local, "buffer", None) or self._stream
        return target.write(text) if target is not None else len(text)

    # =====================================================================
    def flush(self):
        if self._stream is not None: self._stream.flush()

    # =====================================================================
    def isatty(self):
        return self._stream is not None and self._stream.isatty()

    # =====================================================================
    def __getattr__(self, name):
        return getattr(self._stream, name)


class _pglSessionLoadFailed(Exception):
    """A session could not be loaded; the message says why."""


class _pglSessionWorker:
    """One background thread that runs jobs reading sessions, one at a time.

    Sessions load their contents lazily, and two threads must not load the
    same contents at once, so every read of a session (loading, run
    summaries, display() and print()) runs on one of these (see
    _pglSessionWorkers). Jobs run in priority order, so a clicked run is
    shown before the remaining run summaries.
    """
    SHOW, LOAD, TIMES, TASKS = range(4)

    # =====================================================================
    def __init__(self):
        self.jobs = PriorityQueue()
        self.order = count()
        self.thread = None

    # =====================================================================
    def submit(self, priority, job):
        """Run job() on the worker thread, after any jobs of higher priority (lower number)."""
        self.jobs.put((priority, next(self.order), job))
        if self.thread is None:
            self.thread = Thread(target=self.work, name="pglDatabaseSessionWorker", daemon=True)
            self.thread.start()

    # =====================================================================
    def work(self):
        while True:
            _, _, job = self.jobs.get()
            try:
                job()
            except RuntimeError:
                pass  # The viewer closed while a job was running.
            except Exception as error:
                pglMessages.warning(f"Database viewer background job failed: {pglMessages.formatError(error)}", level=1)


# =========================================================================
class _pglSessionWorkers:
    """A few _pglSessionWorker threads, so that different sessions load side by side.

    A session load cannot be interrupted, and on a distant server takes
    seconds; with one thread, clicking a second session would wait for the
    first. All the jobs of one session run on one thread at a time (sessions
    load lazily and are not safe to read from two threads): a session's jobs
    go to the thread already running its jobs, otherwise to the least busy.
    """

    # =====================================================================
    def __init__(self, count=3):
        self.workers = [_pglSessionWorker() for _ in range(count)]
        self.pending = [0] * count
        self.assigned = {}      # sessionID: (worker index, jobs not yet finished)
        self.lock = Lock()

    # =====================================================================
    def submit(self, sessionID, priority, job):
        """Run job() (which reads only this session) after the session's earlier jobs of the same or higher priority."""
        with self.lock:
            index, outstanding = self.assigned.get(sessionID, (None, 0))
            if index is None: index = min(range(len(self.workers)), key=lambda worker: self.pending[worker])
            self.assigned[sessionID] = (index, outstanding + 1)
            self.pending[index] += 1
        self.workers[index].submit(priority, partial(self.run, sessionID, index, job))

    # =====================================================================
    def run(self, sessionID, index, job):
        try:
            job()
        finally:
            with self.lock:
                self.pending[index] -= 1
                _, outstanding = self.assigned[sessionID]
                if outstanding > 1: self.assigned[sessionID] = (index, outstanding - 1)
                else: del self.assigned[sessionID]


# =========================================================================
def _pglScrollingCanvas(figure):
    """A matplotlib canvas for figure that passes the scroll wheel on, so the pane around it scrolls."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

    class Canvas(FigureCanvasQTAgg):
        def wheelEvent(self, event):
            event.ignore()

    return Canvas(figure)


###########################################################################
# Session graph: a rounded box per raw session and checkpoint
###########################################################################
class _pglBox(QGraphicsObject):
    """A selectable rounded box with a bold title, a detail line, and a dim
    label at the top right. key identifies what the box stands for (a
    sessionID or a run index), so operations on selected boxes know what
    they refer to.
    """
    WIDTH, HEIGHT, RADIUS = 200, 54, 10
    COLORS = ("#273a2e", "#4f8a5b")  # (fill, border)

    # =====================================================================
    def __init__(self, key, title, detail, label, tooltip):
        super().__init__()
        self.key, self.title, self.detail, self.label = key, title, detail, label
        self.hovered = False
        self.setFlags(QGraphicsItem.ItemIsSelectable | QGraphicsItem.ItemIsFocusable)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tooltip)

    # =====================================================================
    @staticmethod
    def formatTime(moment):
        """e.g. "Dec 11, 2026  20:14"; times keep the zone they were recorded in."""
        if moment is None: return "Unknown date"
        return f"{moment:%b} {moment.day}, {moment.year}  {moment:%H:%M}"

    # =====================================================================
    def boundingRect(self):
        return QRectF(-2, -2, self.WIDTH + 4, self.HEIGHT + 4)

    # =====================================================================
    def paint(self, painter, option, widget=None):
        fill, border = self.COLORS
        fillColor = QColor(fill).lighter(125 if self.hovered else 100)
        if self.isSelected(): fillColor = QColor(fill).lighter(150)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#4a8cff") if self.isSelected() else QColor(border), 2.5 if self.isSelected() else 1.2))
        painter.setBrush(QBrush(fillColor))
        painter.drawRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), self.RADIUS, self.RADIUS)

        # title, details, and the label, dim at the right
        titleFont = QFont(painter.font()); titleFont.setPixelSize(13); titleFont.setBold(True)
        detailFont = QFont(painter.font()); detailFont.setPixelSize(12); detailFont.setBold(False)
        labelWidth = QFontMetrics(detailFont).horizontalAdvance(self.label)
        painter.setFont(titleFont); painter.setPen(QColor("#eaecef"))
        title = QFontMetrics(titleFont).elidedText(self.title, Qt.ElideRight, self.WIDTH - 28 - labelWidth)
        painter.drawText(QRectF(12, 8, self.WIDTH - 24, 18), Qt.AlignLeft | Qt.AlignVCenter, title)
        painter.setFont(detailFont); painter.setPen(QColor("#b4b9c0"))
        detail = QFontMetrics(detailFont).elidedText(self.detail, Qt.ElideRight, self.WIDTH - 24)
        painter.drawText(QRectF(12, 29, self.WIDTH - 24, 17), Qt.AlignLeft | Qt.AlignVCenter, detail)
        painter.setPen(QColor("#7d838c"))
        painter.drawText(QRectF(12, 8, self.WIDTH - 24, 18), Qt.AlignRight | Qt.AlignVCenter, self.label)

    # =====================================================================
    def hoverEnterEvent(self, event):
        self.hovered = True; self.update(); super().hoverEnterEvent(event)

    # =====================================================================
    def hoverLeaveEvent(self, event):
        self.hovered = False; self.update(); super().hoverLeaveEvent(event)


class _pglCheckpointBox(_pglBox):
    """A raw session (blue) or derived checkpoint (green).

    record is one entry of pglDatabase._readExperimentSessions (sessionID,
    origin, acquiredAt, createdAt, checkpointName, runs, ...).
    """
    RAWCOLORS = ("#27354a", "#4a6fa5")

    # =====================================================================
    def __init__(self, record):
        self.record = record
        self.sessionID = record["sessionID"]
        if record["origin"] == "raw": self.COLORS = self.RAWCOLORS
        title, detail = self.describe(record)
        super().__init__(self.sessionID, title, detail, str(self.sessionID), self.tooltip(record))

    # =====================================================================
    @classmethod
    def describe(cls, record):
        """The box's two lines of text."""
        runs = record["runs"]
        if runs: contents = f"{runs} run{'s' if runs != 1 else ''}"
        else: contents = ", ".join(name.upper() if name in ("mri", "meg", "eeg") else name for name in record["modalities"]) or "no runs"
        if record["origin"] == "raw":
            subjects = ", ".join(record["subjects"]) or "Unknown subject"
            return cls.formatTime(record["acquiredAt"]), f"{subjects} · {contents}"
        created = record["createdAt"].astimezone() if record["createdAt"] is not None else None
        return record["checkpointName"] or "Checkpoint", f"{cls.formatTime(created)} · {contents}"

    # =====================================================================
    @classmethod
    def tooltip(cls, record):
        kind = "Raw session" if record["origin"] == "raw" else f"Checkpoint derived from {record['parentID']}"
        lines = [f"{kind} {record['sessionID']}", "Subject: " + ", ".join(record["subjects"])]
        if record["origin"] == "derived" and record["checkpointName"]: lines.append(f"Name: {record['checkpointName']}")
        lines.append(f"Acquired: {cls.formatTime(record['acquiredAt'])}")
        if record["origin"] == "derived" and record["createdAt"] is not None: lines.append(f"Saved: {cls.formatTime(record['createdAt'].astimezone())}")
        lines.append("Click for its details; double-click to show its runs")
        return "\n".join(lines)


class _pglRunBox(_pglBox):
    """One behavioral run of a loaded session.

    record is one entry of pglDatabaseViewer.runRecord (runIndex, stage,
    taskName, taskNames, nTrials, startDateTime, duration). It fills in by
    stage: "loading", then "times" (start, duration, task names), then
    "done" (main task and its trials).
    """
    WIDTH = 300
    COLORS = ("#2b3340", "#6b7a90")

    # =====================================================================
    def __init__(self, record):
        self.record = record
        self.runIndex = record["runIndex"]
        stage = record["stage"]
        if stage == "loading":
            super().__init__(self.runIndex, "Loading…", "", f"run {self.runIndex}", f"Run {self.runIndex}: loading")
            return
        start, trials = record["startDateTime"], record["nTrials"]
        if trials is not None: trialText = f"{trials} trial{'s' if trials != 1 else ''}"
        else: trialText = "… trials" if stage != "done" else "trials unknown"
        detail = f"{start:%H:%M}" if start is not None else "Unknown start"
        detail += f" · {trialText} · {record['duration'] or 'unknown duration'}"
        taskNames = record["taskNames"]
        title = record["taskName"] or (taskNames[0] if len(taskNames) == 1 else f"{len(taskNames)} tasks" if taskNames else "No task")
        lines = [f"Run {self.runIndex}", f"Started: {self.formatTime(start)}", f"Duration: {record['duration'] or 'Unknown'}"]
        if stage == "done": lines.append(f"Main task: {record['taskName'] or 'None'}" + (f" ({trialText})" if record["taskName"] else ""))
        else: lines.append("Finding the main task…")
        if len(record["taskNames"]) > 1: lines.append("All tasks: " + ", ".join(record["taskNames"]))
        super().__init__(self.runIndex, title, detail, f"run {self.runIndex}", "\n".join(lines))


class _pglBackBox(_pglBox):
    """The first row of the run view: click to go back up to all sessions."""
    WIDTH, HEIGHT = 300, 34
    COLORS = ("#26282c", "#5a5f67")

    # =====================================================================
    def __init__(self, text="All sessions", tooltip="Back to all sessions"):
        super().__init__(None, text, "", "", tooltip)
        # a button, not something to select and operate on
        self.setFlags(QGraphicsItem.ItemIsFocusable)

    # =====================================================================
    def paint(self, painter, option, widget=None):
        fill, border = self.COLORS
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#8b9099") if self.hovered else QColor(border), 1.2))
        painter.setBrush(QBrush(QColor(fill).lighter(140 if self.hovered else 100)))
        painter.drawRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), self.RADIUS, self.RADIUS)

        # a back-up arrow (↰): up from the bottom, then left to an arrowhead
        color = QColor("#eaecef")
        middle = self.HEIGHT / 2
        arrow = QPainterPath(QPointF(24, middle + 7))
        arrow.lineTo(24, middle - 2); arrow.lineTo(15, middle - 2)
        painter.setPen(QPen(color, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)); painter.setBrush(Qt.NoBrush)
        painter.drawPath(arrow)
        painter.setPen(Qt.NoPen); painter.setBrush(color)
        painter.drawPolygon(QPolygonF([QPointF(10, middle - 2), QPointF(16, middle - 6.5), QPointF(16, middle + 2.5)]))

        font = QFont(painter.font()); font.setPixelSize(13); font.setBold(True)
        painter.setFont(font); painter.setPen(color)
        painter.drawText(QRectF(36, 0, self.WIDTH - 48, self.HEIGHT), Qt.AlignLeft | Qt.AlignVCenter, self.title)


class _pglSessionGraph(QGraphicsView):
    """Raw sessions and their checkpoints, like pglDatabase.print() but as boxes,
    or the runs of one session.

    setSessions: each raw session starts a row; the checkpoints derived from
    it follow to the right, with arrows from each to the next. A checkpoint
    with several checkpoints derived from it branches to new rows below.
    setRuns: one row per run. Boxes can be selected (click, Cmd-click, or
    drag a rectangle); selectionChanged sends the selected boxes' keys
    (sessionIDs or run indices). A plain click on a session also sends
    sessionClicked, and double-clicking it sends sessionActivated, each with
    its sessionID. The run view starts with an
    "All sessions" box; clicking it sends backRequested. Clicking a run
    sends runClicked with its index.
    """
    selectionChanged = Signal(list)
    sessionClicked = Signal(object)
    sessionActivated = Signal(object)
    backRequested = Signal()
    runClicked = Signal(int)
    HGAP, VGAP, ROOTGAP, MARGIN = 44, 10, 12, 18

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setBackgroundBrush(QColor("#1e1f22"))
        self.boxes = {}
        # quiets selectionChanged while setSessions rebuilds the boxes; blocking all
        # scene signals instead would keep the scrollbars from following the scene size
        self.redrawing = False
        # a method rather than a lambda, so Qt drops the connection when the view is deleted
        self.scene().selectionChanged.connect(self.sceneSelectionChanged)

    # =====================================================================
    def sceneSelectionChanged(self):
        if not self.redrawing: self.selectionChanged.emit(self.selectedKeys())

    # =====================================================================
    def selectedKeys(self):
        return sorted(box.key for box in self.scene().selectedItems() if isinstance(box, _pglBox))

    # =====================================================================
    def selectedSessionIDs(self):
        return sorted(box.sessionID for box in self.scene().selectedItems() if isinstance(box, _pglCheckpointBox))

    # =====================================================================
    def selectedRunIndices(self):
        return sorted(box.runIndex for box in self.scene().selectedItems() if isinstance(box, _pglRunBox))

    # =====================================================================
    def mousePressEvent(self, event):
        item = self.itemAt(event.position().toPoint())
        if event.button() == Qt.LeftButton and isinstance(item, _pglBackBox):
            self.backRequested.emit()
            return
        super().mousePressEvent(event)
        box = self.itemAt(event.position().toPoint())
        if event.button() != Qt.LeftButton: return
        if isinstance(box, _pglRunBox): self.runClicked.emit(box.runIndex)
        # a plain click selects a session and shows its details; Cmd-click adds to the selection
        elif isinstance(box, _pglCheckpointBox) and event.modifiers() == Qt.NoModifier: self.sessionClicked.emit(box.sessionID)

    # =====================================================================
    def mouseDoubleClickEvent(self, event):
        box = self.itemAt(event.position().toPoint())
        if isinstance(box, _pglCheckpointBox): self.sessionActivated.emit(box.sessionID)
        else: super().mouseDoubleClickEvent(event)

    # =====================================================================
    def showMessage(self, text):
        """Clear the boxes and show text instead (e.g. "Loading sessions…")."""
        self.scene().clear()
        self.boxes = {}
        if text:
            item = QGraphicsSimpleTextItem(text)
            item.setBrush(QColor("#9aa0a6"))
            item.setPos(self.MARGIN, self.MARGIN)
            self.scene().addItem(item)
        self.fitScene()

    # =====================================================================
    def fitScene(self):
        """Scroll over the drawing plus a margin, keeping the origin at the top left."""
        bounds = self.scene().itemsBoundingRect()
        self.scene().setSceneRect(QRectF(0, 0, bounds.right() + self.MARGIN, bounds.bottom() + self.MARGIN))

    # =====================================================================
    def setSessions(self, records):
        """Draw records (from pglDatabase._readExperimentSessions), keeping the selection where possible."""
        selected = set(self.selectedSessionIDs())
        self.redrawing = True
        try:
            self.showMessage("" if records else "No sessions")
            if not records: return
            byID = {record["sessionID"]: record for record in records}
            children = {sessionID: [] for sessionID in byID}
            # a checkpoint whose parent is not shown starts its own row
            roots = []
            for record in records:
                if record["parentID"] in byID: children[record["parentID"]].append(record["sessionID"])
                else: roots.append(record["sessionID"])

            # columns follow derivation; the first child stays on its parent's row
            positions = {}
            def place(sessionID, column, row, rootIndex):
                positions[sessionID] = (column, row, rootIndex)
                lastRow = row
                for index, childID in enumerate(sorted(children[sessionID])):
                    lastRow = place(childID, column + 1, row if index == 0 else lastRow + 1, rootIndex)
                return lastRow
            row = 0
            for rootIndex, rootID in enumerate(roots):
                row = place(rootID, 0, row, rootIndex) + 1

            width, height = _pglCheckpointBox.WIDTH, _pglCheckpointBox.HEIGHT
            for sessionID, (column, row, rootIndex) in positions.items():
                box = _pglCheckpointBox(byID[sessionID])
                box.setPos(self.MARGIN + column * (width + self.HGAP), self.MARGIN + row * (height + self.VGAP) + rootIndex * self.ROOTGAP)
                box.setSelected(sessionID in selected)
                self.scene().addItem(box)
                self.boxes[sessionID] = box

            # arrows from each checkpoint to those derived from it, behind the boxes
            pen = QPen(QColor("#8b9099"), 1.4)
            for parentID, childIDs in children.items():
                for childID in childIDs:
                    parent, child = self.boxes[parentID].pos(), self.boxes[childID].pos()
                    start = QPointF(parent.x() + width, parent.y() + height / 2)
                    end = QPointF(child.x() - 2, child.y() + height / 2)
                    path = QPainterPath(start)
                    if abs(start.y() - end.y()) > 1:
                        elbow = start.x() + self.HGAP / 2
                        path.lineTo(elbow, start.y()); path.lineTo(elbow, end.y())
                    path.lineTo(end.x() - 6, end.y())
                    line = QGraphicsPathItem(path)
                    line.setPen(pen); line.setZValue(-1)
                    self.scene().addItem(line)
                    head = QGraphicsPolygonItem(QPolygonF([end, QPointF(end.x() - 7, end.y() - 4), QPointF(end.x() - 7, end.y() + 4)]))
                    head.setPen(QPen(Qt.NoPen)); head.setBrush(QColor("#8b9099")); head.setZValue(-1)
                    self.scene().addItem(head)
            self.fitScene()
        finally:
            self.redrawing = False
        self.selectionChanged.emit(self.selectedKeys())

    # =====================================================================
    def updateRun(self, record):
        """Redraw one run's box with newer details, keeping its place and selection."""
        old = self.boxes.get(record["runIndex"])
        if old is None or not isinstance(old, _pglRunBox): return
        box = _pglRunBox(record)
        box.setPos(old.pos())
        self.redrawing = True
        try:
            selected = old.isSelected()
            self.scene().removeItem(old)
            self.scene().addItem(box)
            box.setSelected(selected)
            self.boxes[box.runIndex] = box
        finally:
            self.redrawing = False

    # =====================================================================
    def setRuns(self, records):
        """Draw the runs of one session (from pglDatabaseViewer.runRecord), one per row."""
        self.redrawing = True
        try:
            self.showMessage("")
            back = _pglBackBox()
            back.setPos(self.MARGIN, self.MARGIN)
            self.scene().addItem(back)
            top = self.MARGIN + back.HEIGHT + self.VGAP
            if not records:
                note = QGraphicsSimpleTextItem("This session has no behavioral runs")
                note.setBrush(QColor("#9aa0a6"))
                note.setPos(self.MARGIN, top + 4)
                self.scene().addItem(note)
            for row, record in enumerate(records):
                box = _pglRunBox(record)
                box.setPos(self.MARGIN, top + row * (box.HEIGHT + self.VGAP))
                self.scene().addItem(box)
                self.boxes[box.runIndex] = box
            self.fitScene()
        finally:
            self.redrawing = False
        self.selectionChanged.emit(self.selectedKeys())


###########################################################################
# Database viewer
###########################################################################
class pglDatabaseViewer(QDialog):
    statusReady = Signal(int, str, bool, object)
    sessionsReady = Signal(int, str, object, str)
    runsReady = Signal(int, object, object, str)
    runUpdated = Signal(int, object, object)
    runShown = Signal(int, object, object)
    # the views of a session and of a run offered in the right pane (label, mode); the first is the default
    SESSION_VIEWS = (("Summary", "summary"), ("session.print()", "print"), ("session.display()", "display"))
    RUN_VIEWS = (("Summary", "summary"), ("run.print()", "print"), ("run.display()", "display"))
    # how long a session's summary must stay shown before the session loads in the background
    PRELOAD_DELAY_MS = 1000

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PGL Database Viewer")
        self.resize(960, 640)
        self.setStyleSheet(_pglTraitsDialog._darkStyle() + """
            QWidget#databasePane { background-color: #26282c; }
            QWidget#databaseWorkspace { background-color: #1e1f22; }
            QLabel#paneTitle { color: #ffffff; font-size: 14px; font-weight: bold; }
            QLabel#paneMessage { color: #9aa0a6; }
            QScrollArea#runDisplay { background-color: #1e1f22; border: 1px solid #3a3d42; }
            QWidget#runDetails { background-color: #1e1f22; }
            QLabel#runPrint { color: #eaecef; }
            QLabel#runProblem { color: #ff7b72; }
            QWidget#infoBar { background-color: #26282c; border-bottom: 1px solid #3a3d42; }
            QComboBox#databaseSelector {
                color: #ffffff; font-size: 17px; font-weight: bold;
                background-color: transparent; border: 1px solid transparent; padding: 2px 4px;
            }
            QComboBox#databaseSelector:hover { background-color: #34373c; }
            QComboBox#databaseSelector:focus { border-color: #4a8cff; }
            QComboBox#experimentSelector, QComboBox#subjectSelector {
                color: #ffffff; font-size: 15px; font-weight: bold;
                background-color: transparent; border: 1px solid transparent; padding: 0px 4px;
                max-height: 20px;
            }
            QComboBox#experimentSelector:hover, QComboBox#subjectSelector:hover { background-color: #34373c; }
            QComboBox#experimentSelector:focus, QComboBox#subjectSelector:focus { border-color: #4a8cff; }
            QComboBox#viewSelector {
                color: #eaecef; font-size: 13px; background-color: #34373c;
                border: 1px solid #6b7078; border-radius: 4px; padding: 1px 6px;
            }
            QComboBox#viewSelector:focus { border-color: #4a8cff; }
            QLabel#stateLine { color: #eaecef; font-size: 14px; }
            QSplitter::handle { background-color: #3a3d42; }
            QSplitter::handle:hover { background-color: #4a4d53; }
            QToolButton {
                background-color: #34373c; color: #eaecef;
                border: 1px solid #6b7078; border-radius: 4px; padding: 0;
            }
            QToolButton:focus { border-color: #4a8cff; }
        """)

        self.topPane = QWidget()
        self.topPane.setObjectName("databasePane")
        topLayout = QVBoxLayout(self.topPane)
        topLayout.setContentsMargins(0, 0, 0, 0)
        infoBar = QWidget()
        infoBar.setObjectName("infoBar")
        infoLayout = QHBoxLayout(infoBar)
        infoLayout.setContentsMargins(14, 6, 14, 6)
        infoLayout.setSpacing(12)
        self.databaseSelector = CenteredComboBox()
        self.databaseSelector.setObjectName("databaseSelector")
        self.databaseSelector.setAccessibleName("Database")
        self.databaseSelector.displayFormat = "{}  ▾"
        self.databaseSelector.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.statusLabel = QLabel()
        self.statusLabel.setObjectName("stateLine")
        self.statusLabel.setTextFormat(Qt.RichText)
        self.statusLabel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        infoLayout.addWidget(self.databaseSelector)
        infoLayout.addWidget(self.statusLabel, stretch=1)
        self.startButton = QPushButton("Start postgres")
        self.startButton.setAutoDefault(False)
        self.startButton.clicked.connect(self.startPostgres)
        infoLayout.addWidget(self.startButton)
        self.startButton.hide()
        # shown when the database has migrations this PGL needs that are not applied
        self.updateSchemaButton = QPushButton("Update schema")
        self.updateSchemaButton.setAutoDefault(False)
        self.updateSchemaButton.setToolTip("Apply the pending database migrations (needs the PostgreSQL administrator password)")
        self.updateSchemaButton.clicked.connect(self.updateSchema)
        infoLayout.addWidget(self.updateSchemaButton)
        self.updateSchemaButton.hide()
        # shown when the status check failed (e.g. the host is not reachable)
        self.retryButton = QPushButton("Retry")
        self.retryButton.setAutoDefault(False)
        self.retryButton.setToolTip("Check the database status again")
        self.retryButton.clicked.connect(lambda: self.refreshStatus())
        infoLayout.addWidget(self.retryButton)
        self.retryButton.hide()
        topLayout.addWidget(infoBar)

        # second line, when connected: the experiments in the database and a summary of the selected one
        self.experimentBar = QWidget()
        self.experimentBar.setObjectName("infoBar")
        experimentLayout = QHBoxLayout(self.experimentBar)
        experimentLayout.setContentsMargins(14, 1, 14, 3)
        experimentLayout.setSpacing(12)
        self.experimentSelector = CenteredComboBox()
        self.experimentSelector.setObjectName("experimentSelector")
        self.experimentSelector.setAccessibleName("Experiment")
        self.experimentSelector.displayFormat = "{}  ▾"
        self.experimentSelector.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.experimentSelector.currentIndexChanged.connect(self.showExperiment)
        # subjects of the selected experiment: All, then each subjectID with its number of raw sessions
        self.subjectSelector = CenteredComboBox()
        self.subjectSelector.setObjectName("subjectSelector")
        self.subjectSelector.setAccessibleName("Subject")
        self.subjectSelector.displayFormat = "{}  ▾"
        self.subjectSelector.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.subjectSelector.currentIndexChanged.connect(self.showSubject)
        experimentLayout.addWidget(self.experimentSelector)
        experimentLayout.addWidget(self.subjectSelector)
        experimentLayout.addStretch(1)
        topLayout.addWidget(self.experimentBar)
        self.experimentBar.hide()
        self.experiments = {}
        self.rightPane = QWidget()
        self.rightPane.setObjectName("databasePane")
        # the clicked run: its display(), with its print() below
        paneLayout = QVBoxLayout(self.rightPane)
        paneLayout.setContentsMargins(10, 8, 10, 10)
        paneLayout.setSpacing(6)
        self.paneTitle = QLabel()
        self.paneTitle.setObjectName("paneTitle")
        self.paneTitle.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        # what a clicked session or run shows: an overview from the database (quick), or its print() or display()
        titleRow = QHBoxLayout()
        titleRow.setContentsMargins(0, 0, 0, 0)
        titleRow.addWidget(self.paneTitle, stretch=1)
        for attribute, name, views in (("sessionViewSelector", "Session view", self.SESSION_VIEWS), ("runViewSelector", "Run view", self.RUN_VIEWS)):
            selector = CenteredComboBox()
            selector.setObjectName("viewSelector")
            selector.setAccessibleName(name)
            selector.displayFormat = "{}  ▾"
            selector.setSizeAdjustPolicy(QComboBox.AdjustToContents)
            selector.setToolTip("Summary reads only the database, so it shows at once; print() and display() load the session")
            for label, mode in views: selector.addItem(label, mode)
            titleRow.addWidget(selector)
            selector.hide()
            setattr(self, attribute, selector)
        self.paneStack = QStackedWidget()
        self.paneMessage = QLabel()
        self.paneMessage.setObjectName("paneMessage")
        self.paneMessage.setWordWrap(True)
        self.paneMessage.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        # the clicked run: its display() plot, then what its print() prints, scrolling together
        self.runDisplay = QScrollArea()
        self.runDisplay.setObjectName("runDisplay")
        self.runDisplay.setWidgetResizable(True)
        self.runDisplay.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for widget in (self.paneMessage, self.runDisplay): self.paneStack.addWidget(widget)
        paneLayout.addLayout(titleRow)
        paneLayout.addWidget(self.paneStack, stretch=1)
        self.showPaneMessage("")
        self.workspace = QWidget()
        self.workspace.setObjectName("databaseWorkspace")
        self.workspace.setMinimumSize(160, 100)
        workspaceLayout = QVBoxLayout(self.workspace)
        workspaceLayout.setContentsMargins(0, 0, 0, 0)
        self.sessionGraph = _pglSessionGraph()
        self.sessionGraph.selectionChanged.connect(self.selectSessions)
        self.sessionGraph.sessionActivated.connect(self.openSession)
        self.sessionGraph.sessionClicked.connect(self.showSession)
        self.sessionGraph.backRequested.connect(lambda: self.showCheckpoint(None))
        self.sessionGraph.runClicked.connect(self.showRun)
        workspaceLayout.addWidget(self.sessionGraph)
        # sessions of each experiment of the connected database, read once (cleared on each status check)
        self.connectedPostgres = None
        self.sessionCache = {}
        self.sessionGeneration = 0
        self.selectedSessionIDs = []
        # each session's run details, by sessionID (cleared on each status check), and the
        # session whose runs are shown: the worker reads runs only for that session
        self.runCache = {}
        self.runSession = None
        self.selectedRunIndices = []
        # sessions being loaded, each run's plot and printout once made, and the run the pane shows
        self.loadingSessions = set()
        self.runViews = {}
        self.shownRun = None
        # session reads happen on one background thread; capture its printing per thread
        self.sessionWorkers = _pglSessionWorkers()
        # display() draws with matplotlib, which is not safe on two threads at once
        self.displayLock = Lock()
        self.workerLock = Lock()
        # sessions loaded ahead (preloadSessionJob) load one at a time
        self.preloadLock = Lock()
        _pglThreadOutput.install()
        # loaded sessions and the run summaries read so far, used only on the worker
        # thread, for the status check (generation) they belong to
        self.workerSessions = {}
        self.workerSummaries = {}
        self.workerGeneration = None
        # records run summaries in the database, so slow connections do not hold up the session worker
        self.summaryWriter = _pglSessionWorker()
        self.rightSplitter = _pglPaneSplitter(Qt.Horizontal, self.rightPane, self.workspace, 240)
        self.topSplitter = _pglPaneSplitter(Qt.Vertical, self.topPane, self.rightSplitter, 140)

        self.statusGeneration = 0
        self.statusReady.connect(self.showStatus, Qt.QueuedConnection)
        self.runsReady.connect(self.receiveRuns, Qt.QueuedConnection)
        self.runUpdated.connect(self.receiveRunUpdate, Qt.QueuedConnection)
        self.runShown.connect(self.receiveView, Qt.QueuedConnection)
        self.sessionsReady.connect(self.receiveSessions, Qt.QueuedConnection)
        self.databaseSelector.currentIndexChanged.connect(self.refreshStatus)
        settingsButton = QPushButton("Settings")
        settingsButton.clicked.connect(self.editSettings)
        closeButton = QPushButton("Close")
        closeButton.clicked.connect(self.close)

        buttonBar = QWidget()
        buttonBar.setObjectName("buttonBar")
        controls = QHBoxLayout(buttonBar)
        controls.setContentsMargins(24, 8, 24, 8)
        controls.addWidget(settingsButton)
        controls.addStretch()
        controls.addWidget(closeButton)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.topSplitter, stretch=1)
        layout.addWidget(buttonBar)
        self.preferences = QSettings("pgl", "pglDatabaseViewer")
        geometry = self.preferences.value("geometry")
        if isinstance(geometry, QByteArray): self.restoreGeometry(geometry)
        self.topSplitter.restorePane(self.preferences)
        self.rightSplitter.restorePane(self.preferences)
        # the session and run views chosen last time
        for selector, preference, runView in ((self.sessionViewSelector, "sessionView", False), (self.runViewSelector, "runView", True)):
            viewIndex = selector.findData(self.preferences.value(preference))
            if viewIndex >= 0: selector.setCurrentIndex(viewIndex)
            selector.currentIndexChanged.connect(partial(lambda runView, index: self.changeView(runView), runView))
        self.finished.connect(self.saveLayout)
        self.refreshDatabases()

    # =====================================================================
    def saveLayout(self):
        self.preferences.setValue("geometry", self.saveGeometry())
        self.topSplitter.savePane(self.preferences)
        self.rightSplitter.savePane(self.preferences)
        self.preferences.sync()
        if self.preferences.status() != QSettings.NoError:
            pglMessages.warning("Could not save database viewer preferences. Check access to the user preferences directory.")

    # =====================================================================
    def refreshDatabases(self):
        selectedID = self.databaseSelector.currentData() or self.preferences.value("databaseID")
        profiles = pglDatabase.getSettings(returnSettingsList=True)
        with QSignalBlocker(self.databaseSelector):
            self.databaseSelector.clear()
            for profile in profiles:
                self.databaseSelector.addItem(profile.name, profile.uuid)
            selectedIndex = self.databaseSelector.findData(selectedID)
            if selectedIndex >= 0:
                self.databaseSelector.setCurrentIndex(selectedIndex)
        self.refreshStatus()

    # =====================================================================
    def refreshStatus(self, *, startTarget=None, migrateTarget=None, password=None):
        self.statusGeneration += 1
        generation = self.statusGeneration
        name = self.databaseSelector.currentText()
        selectedID = self.databaseSelector.currentData()
        if selectedID and selectedID != self.preferences.value("databaseID"):
            self.preferences.setValue("databaseID", selectedID)
        if not name:
            self.showStatus(generation, "No database selected", False)
            return
        self.showStatus(generation, "Starting PostgreSQL…" if startTarget is not None else "Updating schema…" if migrateTarget is not None else "Checking status…", False)

        # =================================================================
        def check():
            try:
                if migrateTarget is not None:
                    detail, failed, action = self.updatePostgresSchema(name, migrateTarget, password)
                else:
                    detail, failed, action = self.checkPostgres(name, startTarget)
            except Exception as error:
                detail = f"Could not check database status: {error}"
                pglMessages.warning(detail)
                failed, action = True, None
            try:
                self.statusReady.emit(generation, detail, failed, action)
            except RuntimeError:
                pass  # The viewer closed while the database was responding.

        Thread(target=check, name="pglDatabaseStatus", daemon=True).start()

    # =====================================================================
    @staticmethod
    def checkPostgres(name, startTarget):
        with pglMessages.collectWarnings() as warnings:
            postgres = startTarget if startTarget is not None else pglPostgres.fromSettings(settingsName=name)
            if postgres is None:
                return (warnings[-1] if warnings else "Database configuration unavailable."), True, None

            startError = None
            if startTarget is not None:
                try:
                    started = (postgres._sshServiceStatus(start=True) if postgres.connectionTransport == "ssh"
                               else pglDatabase.postgresStart(postgres=postgres))
                    if not started: startError = warnings[-1] if warnings else "PostgreSQL startup failed."
                except Exception as error:
                    startError = f"Could not start PostgreSQL: {error}"
                    pglMessages.warning(startError)

            try:
                summary = pglDatabase._checkStatus(postgres=postgres)
            except Exception as error:
                pglMessages.warning(f"Could not check database status: {error}")
                summary = None
            if summary:
                try:
                    experiments = pglDatabase._readExperimentSummaries(postgres)
                except Exception as error:
                    pglMessages.warning(f"Could not read the experiments: {pglMessages.formatError(error)}")
                    experiments = None
                return summary, False, ("connected", postgres, experiments)
            detail = startError or (warnings[-1] if warnings else "Database status could not be verified.")
            # pending migrations can be applied from here (Update schema)
            if detail.startswith("Schema is not up to date"):
                pending = [line.strip() for line in detail.splitlines()[1:] if line.startswith("    ")]
                return detail, True, ("migrate", postgres, pending)
            try:
                running = (postgres._sshServiceStatus() if postgres.connectionTransport == "ssh"
                           else pglDatabase.postgresStatus(postgres=postgres))
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                return f"{detail}\nProcess status unavailable: {error}", True, None
            if running is False:
                host = f" on {postgres.sshHost}" if postgres.connectionTransport == "ssh" else ""
                return startError or f"PostgreSQL is stopped{host}.", True, ("start", postgres)
            return detail, True, None

    # =====================================================================
    @classmethod
    def updatePostgresSchema(cls, name, postgres, password):
        """Apply pending migrations (in the status thread), then check the status again."""
        with pglMessages.collectWarnings() as warnings:
            try:
                applied = pglDatabase.applyMigrations(postgres=postgres, password=password)
            except Exception as error:
                pglMessages.warning(f"Could not update the schema: {pglMessages.formatError(error)}")
                applied = False
        if not applied:
            reason = warnings[-1] if warnings else "The schema was not updated."
            detail, failed, action = cls.checkPostgres(name, None)
            return f"Schema update failed: {reason}", True, action
        return cls.checkPostgres(name, None)

    # =====================================================================
    def startPostgres(self):
        if self.action is not None and self.action[0] == "start":
            self.refreshStatus(startTarget=self.action[1])

    # =====================================================================
    def updateSchema(self):
        """Confirm, get the administrator password, then apply the pending migrations."""
        if self.action is None or self.action[0] != "migrate": return
        _, postgres, pending = self.action
        overSSH = postgres.connectionTransport == "ssh"
        where = f"{postgres.databaseName} on {postgres.sshHost}" if overSSH else postgres.databaseName
        confirm = QMessageBox(QMessageBox.Question, "Update schema", f"Apply {len(pending) or 'the pending'} migration{'s' if len(pending) != 1 else ''} to {where}?", QMessageBox.Cancel | QMessageBox.Ok, self)
        confirm.setInformativeText("\n".join(pending) + "\n\nMigrations change the database schema and cannot be undone. Everyone using this database then needs a PGL that includes them.")
        confirm.setDefaultButton(QMessageBox.Cancel)
        if confirm.exec() != QMessageBox.Ok: return
        # the saved administrator password, or ask for it here (the status thread can't prompt)
        password = postgres._readSavedPassword(postgres.adminUser, local=not overSSH)
        if password is None:
            password, accepted = QInputDialog.getText(self, "Administrator password", f"PostgreSQL password for {postgres.adminUser}" + (f" on {postgres.sshHost}" if overSSH else "") + ":", QLineEdit.Password)
            if not accepted or not password: return
        self.refreshStatus(migrateTarget=postgres, password=password)

    # =====================================================================
    @Slot(int, str, bool, object)
    def showStatus(self, generation, detail, failed, action=None):
        # A slow check can finish after a profile change or a Settings edit.
        # action: ("start", postgres) when PostgreSQL is stopped, ("migrate",
        # postgres, pending migration names) when the schema is not up to date
        if generation != self.statusGeneration: return
        self.action = action
        kind = action[0] if action is not None else None
        self.startButton.setVisible(kind == "start")
        self.connectedPostgres = action[1] if kind == "connected" else None
        self.sessionCache = {}
        self.runCache = {}
        self.loadingSessions = set()
        self.runViews = {}
        self.shownRun = None
        self.sessionGeneration += 1
        self.showPaneMessage("")
        if kind != "connected":
            self.sessionGraph.showMessage("")
        self.showExperiments(action[2] if kind == "connected" else None)
        self.updateSchemaButton.setVisible(kind == "migrate")
        self.retryButton.setVisible(failed and kind != "start")
        state, separator, details = detail.splitlines()[0].partition(" · ")
        stateText = '<span style="color: #7ee787">Connected</span>' if state == "Connected" and not failed else escape(state)
        self.statusLabel.setText(stateText + separator + escape(details))
        self.statusLabel.setToolTip(detail)
        self.statusLabel.setStyleSheet("color: #ff7b72;" if failed else "")

    # =====================================================================
    def fitTopPane(self):
        """Make the top pane exactly as tall as its lines (one or two), so it has no empty space."""
        height = self.topPane.layout().sizeHint().height()
        self.topPane.setMaximumHeight(height)
        self.topSplitter.savedSize = height
        sizes = self.topSplitter.sizes()
        if sizes[0] > 0: self.topSplitter.setSizes([height, sum(sizes) - height])

    # =====================================================================
    def showExperiments(self, experiments):
        """Fill the experiment line (hidden unless connected), selecting the experiment last chosen for this database."""
        self.experiments = experiments or {}
        self.experimentBar.setVisible(experiments is not None)
        self.fitTopPane()
        if experiments is None: return
        names = sorted(experiments, key=lambda name: (name == "Unknown", name.casefold(), name))
        remembered = self.preferences.value(f"experiment/{self.databaseSelector.currentData()}")
        with QSignalBlocker(self.experimentSelector):
            self.experimentSelector.clear()
            self.experimentSelector.addItems(names)
            if remembered in names: self.experimentSelector.setCurrentIndex(names.index(remembered))
        self.experimentSelector.setVisible(bool(names))
        self.subjectSelector.setVisible(bool(names))
        self.showExperiment(remember=False)

    # =====================================================================
    def showExperiment(self, index=None, *, remember=True):
        """List the subjects of the selected experiment, and remember the experiment for this database."""
        name = self.experimentSelector.currentText()
        if not name:
            self.sessionGraph.showMessage("No experiments in this database")
            return
        databaseID = self.databaseSelector.currentData()
        if remember: self.preferences.setValue(f"experiment/{databaseID}", name)
        counts = self.experiments.get(name, {})
        bySubject = counts.get("bySubject", {})
        subjects = sorted(bySubject, key=lambda subject: (subject == "Unknown", subject.casefold(), subject))
        remembered = self.preferences.value(f"subject/{databaseID}/{name}")
        with QSignalBlocker(self.subjectSelector):
            self.subjectSelector.clear()
            self.subjectSelector.addItem(f"All (n={counts.get('subjects', 0)})", None)
            for subject in subjects:
                self.subjectSelector.addItem(f"{subject} (n={bySubject[subject]['rawSessions']})", subject)
            index = self.subjectSelector.findData(remembered) if remembered else 0
            self.subjectSelector.setCurrentIndex(max(index, 0))
        self.showSubject(remember=False)

    # =====================================================================
    def showSubject(self, index=None, *, remember=True):
        """Draw the sessions of the selected experiment and subject, and remember the subject for this database and experiment."""
        name = self.experimentSelector.currentText()
        if not name: return
        subject = self.subjectSelector.currentData()
        if remember: self.preferences.setValue(f"subject/{self.databaseSelector.currentData()}/{name}", subject or "")
        self.loadSessions()

    # =====================================================================
    def loadSessions(self):
        """Draw the sessions of the selected experiment and subject, reading the experiment once."""
        experiment = self.experimentSelector.currentText()
        if self.connectedPostgres is None or not experiment:
            self.sessionGraph.showMessage("")
            return
        if experiment in self.sessionCache:
            self.drawSessions()
            return
        self.sessionGraph.showMessage("Loading sessions…")
        generation, postgres = self.sessionGeneration, self.connectedPostgres

        # =================================================================
        def read():
            with pglMessages.collectWarnings() as warnings:
                try:
                    records, error = pglDatabase._readExperimentSessions(postgres, experiment), ""
                    if records is None: error = warnings[-1] if warnings else "The connection was cancelled."
                except Exception as exception:
                    records, error = None, f"Could not read the sessions: {pglMessages.formatError(exception)}"
                    pglMessages.warning(error)
            try:
                self.sessionsReady.emit(generation, experiment, records, error)
            except RuntimeError:
                pass  # The viewer closed while the database was responding.

        Thread(target=read, name="pglDatabaseSessions", daemon=True).start()

    # =====================================================================
    @Slot(int, str, object, str)
    def receiveSessions(self, generation, experiment, records, error):
        # A slow read can finish after a database change or a new status check.
        if generation != self.sessionGeneration: return
        if records is None:
            if experiment == self.experimentSelector.currentText(): self.sessionGraph.showMessage(error)
            return
        self.sessionCache[experiment] = records
        if experiment == self.experimentSelector.currentText(): self.drawSessions()

    # =====================================================================
    def subjectSessions(self):
        """The cached sessions of the selected experiment, for the selected subject (or all)."""
        records = self.sessionCache.get(self.experimentSelector.currentText(), [])
        subject = self.subjectSelector.currentData()
        if subject is not None: records = [record for record in records if subject in record["subjects"]]
        return records

    # =====================================================================
    def checkpointKey(self):
        """Where the open session is remembered: per database, experiment, and subject."""
        return f"checkpoint/{self.databaseSelector.currentData()}/{self.experimentSelector.currentText()}/{self.subjectSelector.currentData() or ''}"

    # =====================================================================
    def drawSessions(self):
        """Draw the sessions, or reopen the session that was open last time."""
        remembered = self.preferences.value(self.checkpointKey())
        sessionID = next((record["sessionID"] for record in self.subjectSessions() if str(record["sessionID"]) == remembered), None)
        self.showCheckpoint(sessionID, remember=False)

    # =====================================================================
    def showCheckpoint(self, sessionID, *, remember=True):
        """Draw all the sessions (sessionID None), or the runs of one; remember which."""
        if remember: self.preferences.setValue(self.checkpointKey(), "" if sessionID is None else str(sessionID))
        # opening the session whose details are shown keeps them shown
        keepDetails = sessionID is not None and self.shownRun is not None and self.shownRun[:2] == (sessionID, None)
        if not keepDetails: self.shownRun = None
        # leaving a session whose runs are still being read: stop reading them (the worker
        # skips its jobs); coming back reads on from the summaries recorded so far
        previous, self.runSession = self.runSession, sessionID
        if previous is not None and previous != sessionID and any(record["stage"] != "done" for record in self.runCache.get(previous, [])):
            self.runCache.pop(previous, None)
            self.loadingSessions.discard(previous)
        if not keepDetails: self.showPaneMessage("" if sessionID is None else "Click a run to show it.")
        if sessionID is None: self.sessionGraph.setSessions(self.subjectSessions())
        else: self.loadRuns(sessionID)

    # =====================================================================
    def openSession(self, sessionID):
        """Show the runs of a double-clicked session."""
        self.showCheckpoint(sessionID)

    # =====================================================================
    def loadRuns(self, sessionID):
        """Draw the session's runs, reading their details in the background the first time.

        Runs summarized in the database (session_run_summary) show from one
        query, without loading the session. Otherwise the session loads and
        its run boxes fill in as each run is read (first its start time and
        duration, then its main task); those summaries are then recorded so
        the next time is fast.
        """
        if sessionID in self.runCache:
            self.sessionGraph.setRuns(self.runCache[sessionID])
            return
        # the number of runs, from the catalog: their boxes show at once, and it says whether every run has a summary
        runCount = next((record["runs"] for record in self.sessionCache.get(self.experimentSelector.currentText(), []) if record["sessionID"] == sessionID), None)
        if runCount is None:
            self.sessionGraph.showMessage("Loading session…")
        else:
            self.runCache[sessionID] = [self.runRecord(runIndex) for runIndex in range(runCount)]
            self.sessionGraph.setRuns(self.runCache[sessionID])
        if sessionID in self.loadingSessions: return
        self.loadingSessions.add(sessionID)
        args = (self.sessionGeneration, sessionID, self.databaseSelector.currentText() or None, self.connectedPostgres, runCount)
        Thread(target=self.readRunSummariesJob, args=args, name="pglDatabaseRunSummaries", daemon=True).start()

    # =====================================================================
    @staticmethod
    def runRecord(runIndex):
        """A run's details before any are read."""
        return {"runIndex": runIndex, "stage": "loading", "taskName": None, "taskNames": [], "nTrials": None, "startDateTime": None, "duration": None}

    # =====================================================================
    @staticmethod
    def summaryRecord(runIndex, summary):
        """A run's details from its summary (pglDatabase._runSummary or _readRunSummaries)."""
        from .pglTimestamp import pglTimestamp
        start = None
        if summary["startDateTime"]:
            try: start = datetime.fromisoformat(summary["startDateTime"])
            except ValueError: pass
        duration = pglTimestamp.formatDuration(summary["durationSeconds"]) if summary["durationSeconds"] else None
        return {"runIndex": runIndex, "stage": "done", "taskName": summary["mainTask"], "taskNames": list(summary["taskNames"]),
                "nTrials": summary["nTrials"], "startDateTime": start, "duration": duration}

    # =====================================================================
    def workerSession(self, generation, sessionID, settingsName):
        """Worker: the session, loaded the first time it is needed. Raises _pglSessionLoadFailed with why it could not load."""
        with self.workerLock:
            if generation != self.workerGeneration: self.workerSessions, self.workerSummaries, self.workerGeneration = {}, {}, generation
            loaded = self.workerSessions.get(sessionID)
        if loaded is not None: return loaded
        with pglMessages.collectWarnings() as warnings:
            try:
                session = pglDatabase.loadSession(sessionID, settingsName=settingsName)
            except Exception as error:
                raise _pglSessionLoadFailed(f"Could not load session {sessionID}: {pglMessages.formatError(error)}") from error
        if session is None: raise _pglSessionLoadFailed(warnings[-1] if warnings else f"Could not load session {sessionID}.")
        with self.workerLock:
            if generation == self.workerGeneration: self.workerSessions[sessionID] = session
        return session

    # =====================================================================
    def readRunSummariesJob(self, generation, sessionID, settingsName, postgres, runCount):
        """Thread: the run details from their summaries; runs without one need the session (loadRunsJob).

        Reads only the database, on its own thread, so the run boxes fill in
        even while the session is still loading on its worker (e.g. loaded
        ahead after a single click, see showSession).
        """
        if generation != self.sessionGeneration or sessionID != self.runSession: return
        summaries = {}
        try:
            summaries = pglDatabase._readRunSummaries(postgres, sessionID) or {}
        except Exception as error:
            pglMessages.warning(f"Could not read the run summaries of session {sessionID}: {pglMessages.formatError(error)}", level=1)
        try:
            if runCount is not None and all(runIndex in summaries for runIndex in range(runCount)):
                self.runsReady.emit(generation, sessionID, [self.summaryRecord(runIndex, summaries[runIndex]) for runIndex in range(runCount)], "")
                # load the session anyway, while nothing else is waiting, so clicking a run is quick
                self.sessionWorkers.submit(sessionID, _pglSessionWorker.TASKS, partial(self.preloadSessionJob, generation, sessionID, settingsName))
            else:
                self.sessionWorkers.submit(sessionID, _pglSessionWorker.LOAD, partial(self.loadRunsJob, generation, sessionID, settingsName, postgres, summaries))
        except RuntimeError:
            pass  # The viewer closed while the database was responding.

    # =====================================================================
    def loadRunsJob(self, generation, sessionID, settingsName, postgres, summaries):
        """Worker: load the session for the runs without a summary, and queue reads of their details."""
        if generation != self.sessionGeneration or sessionID != self.runSession: return
        try:
            session = self.workerSession(generation, sessionID, settingsName)
        except _pglSessionLoadFailed as failure:
            self.runsReady.emit(generation, sessionID, None, str(failure))
            return
        self.workerSummaries.setdefault(sessionID, {}).update(summaries)
        records = [self.summaryRecord(runIndex, summaries[runIndex]) if runIndex in summaries else self.runRecord(runIndex) for runIndex in range(len(session.runs or []))]
        self.runsReady.emit(generation, sessionID, [dict(record) for record in records], "")
        # quick details for every run first, then each run's tasks (the slow part over SSH)
        missing = [record for record in records if record["stage"] != "done"]
        for record in missing: self.sessionWorkers.submit(sessionID, _pglSessionWorker.TIMES, partial(self.readRunTimesJob, generation, session, record))
        for record in missing: self.sessionWorkers.submit(sessionID, _pglSessionWorker.TASKS, partial(self.readRunTaskJob, generation, session, record, postgres))

    # =====================================================================
    def preloadSessionJob(self, generation, sessionID, settingsName):
        """Worker: load a session ahead of a click on one of its runs, or a double-click on it (which report any failure).

        One at a time: over a slow link, several loads at once take all of its
        bandwidth and the quick database reads (summaries) time out. Skipped
        if the user has moved on to another session before its turn comes.
        """
        def wanted(): return generation == self.sessionGeneration and (sessionID == self.runSession or (self.shownRun is not None and self.shownRun[0] == sessionID))
        if not wanted(): return
        with self.preloadLock:
            if not wanted(): return
            try:
                self.workerSession(generation, sessionID, settingsName)
            except _pglSessionLoadFailed:
                pass

    # =====================================================================
    def readRunTimesJob(self, generation, session, record):
        """Worker: a run's start time, duration, and task names (its data and experiment settings)."""
        from .pglTimestamp import pglTimestamp
        if generation != self.sessionGeneration or session.sessionID != self.runSession: return
        # already summarized, e.g. when it was clicked
        if record["runIndex"] in self.workerSummaries.get(session.sessionID, {}): return
        run = session.runs[record["runIndex"]]
        try:
            data = run.data
            if data is not None and data.startDateTime: record["startDateTime"] = datetime.fromisoformat(data.startDateTime)
            seconds = run.experimentDuration()
            if seconds: record["duration"] = pglTimestamp.formatDuration(seconds)
            if run.experimentSettings is not None: record["taskNames"] = list(run.experimentSettings.tasks)
        except Exception as error:
            pglMessages.warning(f"Could not read run {record['runIndex']} of session {session.sessionID}: {pglMessages.formatError(error)}", level=1)
        record["stage"] = "times"
        self.runUpdated.emit(generation, session.sessionID, dict(record))

    # =====================================================================
    def readRunTaskJob(self, generation, session, record, postgres):
        """Worker: a run's full summary, including its main task (loads the run's tasks)."""
        if generation != self.sessionGeneration or session.sessionID != self.runSession: return
        runIndex = record["runIndex"]
        if runIndex in self.workerSummaries.get(session.sessionID, {}): return
        try:
            summary = pglDatabase._runSummary(session.runs[runIndex])
        except Exception as error:
            pglMessages.warning(f"Could not read the tasks of run {runIndex} of session {session.sessionID}: {pglMessages.formatError(error)}", level=1)
            record["stage"] = "done"
            self.runUpdated.emit(generation, session.sessionID, dict(record))
            return
        self.runSummarized(generation, session.sessionID, runIndex, summary, postgres)

    # =====================================================================
    def runSummarized(self, generation, sessionID, runIndex, summary, postgres):
        """Worker: a run's summary is read: show it in its box and record it in the database."""
        self.workerSummaries.setdefault(sessionID, {})[runIndex] = summary
        self.runUpdated.emit(generation, sessionID, self.summaryRecord(runIndex, summary))
        if postgres is not None: self.summaryWriter.submit(0, partial(self.recordSummaryJob, postgres, sessionID, runIndex, summary))

    # =====================================================================
    @staticmethod
    def recordSummaryJob(postgres, sessionID, runIndex, summary):
        """Writer: remember a run's summary in the database, so next time the session's runs show from one query."""
        try:
            pglDatabase._recordRunSummaries(postgres, sessionID, {runIndex: summary})
        except Exception as error:
            pglMessages.warning(f"Could not record the summary of run {runIndex} of session {sessionID}: {pglMessages.formatError(error)}", level=1)

    # =====================================================================
    @Slot(int, object, object, str)
    def receiveRuns(self, generation, sessionID, records, error):
        # A slow load can finish after a database change or a new status check.
        if generation != self.sessionGeneration: return
        self.loadingSessions.discard(sessionID)
        current = self.runSession == sessionID
        if records is None:
            if current: self.sessionGraph.showMessage(error)
            return
        # runs of a session left meanwhile are not read further, so do not keep them as if they were
        if not current and any(record["stage"] != "done" for record in records): return
        # Placeholder boxes may already show, some of them further along (e.g. a clicked run): fill them in place.
        shown = self.runCache.get(sessionID)
        if shown is not None and len(shown) == len(records):
            stages = {"loading": 0, "times": 1, "done": 2}
            for runIndex, record in enumerate(records):
                if stages[record["stage"]] <= stages[shown[runIndex]["stage"]]: continue
                shown[runIndex] = record
                if current: self.sessionGraph.updateRun(record)
            return
        self.runCache[sessionID] = records
        if current: self.sessionGraph.setRuns(records)

    # =====================================================================
    @Slot(int, object, object)
    def receiveRunUpdate(self, generation, sessionID, record):
        """Newer details for one run: keep them and redraw its box if shown."""
        if generation != self.sessionGeneration: return
        records = self.runCache.get(sessionID)
        if records is None: return
        records[record["runIndex"]] = record
        if self.runSession == sessionID: self.sessionGraph.updateRun(record)

    # =====================================================================
    def showPaneMessage(self, text, title="", *, selector=None):
        """Show text (or nothing) in the right pane instead of a view, with a view dropdown (selector) beside the title."""
        self.setPaneTitle(title, selector=selector)
        self.paneMessage.setText(text)
        self.paneStack.setCurrentWidget(self.paneMessage)

    # =====================================================================
    def setPaneTitle(self, title, *, selector=None):
        """Title the right pane, with a view dropdown (the session's or the run's) beside it, or none."""
        self.paneTitle.setText(title)
        self.paneTitle.setVisible(bool(title))
        for dropdown in (self.sessionViewSelector, self.runViewSelector): dropdown.setVisible(dropdown is selector)

    # =====================================================================
    @staticmethod
    def ansiToHtml(text):
        """Printed text as HTML, keeping the ANSI bold and colors that print() uses (e.g. red warnings)."""
        colors = {"31": "#ff7b72", "32": "#7ee787", "33": "#e3b341", "34": "#79c0ff", "35": "#d2a8ff", "36": "#76e3ea", "97": "#ffffff"}
        backgrounds = {"41": "#8e1519", "42": "#1f6f33", "43": "#7d5e00", "44": "#1f4a8a"}
        html, style = [], {}
        for index, part in enumerate(re.split(r"\x1b\[([0-9;]*)m", text)):
            if index % 2 == 0:
                if not part: continue
                css = "; ".join(f"{name}: {value}" for name, value in style.items())
                html.append(f'<span style="{css}">{escape(part)}</span>' if css else escape(part))
                continue
            for code in part.split(";") or ["0"]:
                if code in ("", "0"): style = {}
                elif code == "1": style["font-weight"] = "bold"
                elif code == "22": style.pop("font-weight", None)
                elif code in colors: style["color"] = colors[code]
                elif code == "39": style.pop("color", None)
                elif code in backgrounds: style["background-color"] = backgrounds[code]
                elif code == "49": style.pop("background-color", None)
        return '<pre style="font-family: Menlo, Monaco, monospace; font-size: 12px; white-space: pre-wrap;">' + "".join(html) + "</pre>"

    # =====================================================================
    def viewSelector(self, runIndex):
        """The dropdown choosing how a session (runIndex None) or a run is shown."""
        return self.sessionViewSelector if runIndex is None else self.runViewSelector

    # =====================================================================
    def showRun(self, runIndex):
        """Show the clicked run in the right pane, as the run view dropdown selects."""
        if not 0 <= runIndex < len(self.runCache.get(self.runSession) or []): return
        self.showView(self.runSession, runIndex)

    # =====================================================================
    def showSession(self, sessionID):
        """Show the clicked session in the right pane, as the session view dropdown selects."""
        self.showView(sessionID, None)

    # =====================================================================
    def showView(self, sessionID, runIndex):
        """Show a session (runIndex None) or one of its runs in the right pane, as its dropdown selects.

        Summary reads only the database, on its own thread, so it is not held
        up by a session that is loading; the session then loads in the
        background, so print() or display() (or a double-click) is quicker.
        print() and display() load the session.
        """
        self.rightSplitter.showPane(minimumSize=620)
        mode = self.viewSelector(runIndex).currentData()
        key = self.shownRun = (sessionID, runIndex, mode)
        view = self.runViews.get(key)
        if view is not None:
            self.displayView(key, view)
            return
        title = f"Session {sessionID}" if runIndex is None else f"Session {sessionID} · run {runIndex}"
        what = "summary" if mode == "summary" else f"{mode}()"
        self.showPaneMessage(f"Loading {'session' if runIndex is None else 'run'} {what}…", title, selector=self.viewSelector(runIndex))
        # no wait cursor: on macOS, Qt 6.11 crashes (segfault in QImage::toCGImage) setting Qt.WaitCursor as an override cursor
        settingsName = self.databaseSelector.currentText() or None
        if mode == "summary":
            Thread(target=self.makeSummaryViewJob, args=(self.sessionGeneration, key, self.connectedPostgres), name="pglDatabaseSummary", daemon=True).start()
            # load the session ahead only if it is still shown a moment later, not for each session clicked past
            QTimer.singleShot(self.PRELOAD_DELAY_MS, partial(self.preloadIfShown, self.sessionGeneration, sessionID, settingsName))
        else:
            self.sessionWorkers.submit(sessionID, _pglSessionWorker.SHOW, partial(self.makeViewJob, self.sessionGeneration, key, settingsName, self.connectedPostgres))

    # =====================================================================
    def preloadIfShown(self, generation, sessionID, settingsName):
        """Load a session ahead (preloadSessionJob) if it, or one of its runs, is still shown."""
        if generation != self.sessionGeneration or self.shownRun is None or self.shownRun[0] != sessionID: return
        self.sessionWorkers.submit(sessionID, _pglSessionWorker.TASKS, partial(self.preloadSessionJob, generation, sessionID, settingsName))

    # =====================================================================
    def changeView(self, runView):
        """A view dropdown changed (the run one, or the session one): remember it and show the shown session or run that way."""
        selector = self.runViewSelector if runView else self.sessionViewSelector
        self.preferences.setValue("runView" if runView else "sessionView", selector.currentData())
        if self.shownRun is not None and (self.shownRun[1] is not None) == runView: self.showView(*self.shownRun[:2])

    # =====================================================================
    def makeSummaryViewJob(self, generation, key, postgres):
        """Thread: capture a session's or run's overview printed from the database (pglDatabase._printSessionOverview, _printRunOverview)."""
        sessionID, runIndex, _ = key
        output, problem = StringIO(), ""
        try:
            with pglMessages.collectWarnings() as warnings, _pglThreadOutput.capture(output):
                printed = postgres is not None and (pglDatabase._printSessionOverview(postgres, sessionID) if runIndex is None else pglDatabase._printRunOverview(postgres, sessionID, runIndex))
                if not printed: problem = warnings[-1] if warnings else f"Could not read session {sessionID} from the database."
        except Exception as error:
            problem = f"Could not read session {sessionID}: {pglMessages.formatError(error)}"
        try:
            self.runShown.emit(generation, key, {"figures": [], "problem": problem, "printed": output.getvalue()})
        except RuntimeError:
            pass  # The viewer closed while the database was responding.

    # =====================================================================
    def makeViewJob(self, generation, key, settingsName, postgres):
        """Worker: capture what a session's or run's print() prints, or draw its display() (loading the session if needed)."""
        sessionID, runIndex, mode = key
        # skipped if another session, run or view was chosen meanwhile; choosing this one again resubmits it
        if generation != self.sessionGeneration or self.shownRun != key: return
        try:
            session = self.workerSession(generation, sessionID, settingsName)
        except _pglSessionLoadFailed as failure:
            self.runShown.emit(generation, key, {"figures": [], "problem": str(failure), "printed": ""})
            return
        target = session if runIndex is None else session.runs[runIndex]
        name = f"session {sessionID}" if runIndex is None else f"run {runIndex}"
        output, figures, problems = StringIO(), [], []
        if mode == "print":
            try:
                with _pglThreadOutput.capture(output):
                    target.print()
            except Exception as error:
                output.write(f"\n\x1b[31mCould not print {name}: {pglMessages.formatError(error)}\x1b[0m\n")
        else:
            # session.display() draws each run's display() in a window of its own; here they go in the pane, one below the other
            runs = list(enumerate(session.runs or [])) if runIndex is None else [(runIndex, target)]
            for index, run in runs:
                if self.shownRun != key: return
                figure, nRows, problem = self.drawRun(run, index)
                if figure is not None:
                    if runIndex is None: figure.suptitle(f"Run {index}")
                    figures.append((figure, nRows))
                if problem: problems.append(problem)
            if not runs: problems.append("No runs have been loaded.")
        self.runShown.emit(generation, key, {"figures": figures, "problem": "\n".join(problems), "printed": output.getvalue()})

        # the run is loaded now, so its box can fill in at once (unless it already has)
        if runIndex is not None and runIndex not in self.workerSummaries.get(sessionID, {}) and self.runCache.get(sessionID, [{}] * (runIndex + 1))[runIndex].get("stage") != "done":
            try:
                self.runSummarized(generation, sessionID, runIndex, pglDatabase._runSummary(target), postgres)
            except Exception as error:
                pglMessages.warning(f"Could not summarize run {runIndex} of session {sessionID}: {pglMessages.formatError(error)}", level=1)

    # =====================================================================
    def drawRun(self, run, runIndex):
        """Worker: draw run.display() into a new figure (one panel for the experiment and one per task).

        Returns (figure, nRows, problem): figure None, with why, if it could not be drawn.
        """
        from matplotlib.figure import Figure
        figure, problem, nRows = None, "", 1
        try:
            with pglMessages.collectWarnings() as warnings:
                nRows = len(run.tasks or []) + 1
                figure = Figure(figsize=(6, 2.6 * nRows))
                with self.displayLock: shown = run.display(fig=figure)
                if shown is None:
                    figure, problem = None, warnings[-1] if warnings else f"Could not display run {runIndex}."
        except Exception as error:
            figure, problem = None, f"Could not display run {runIndex}: {pglMessages.formatError(error)}"
        return figure, nRows, problem

    # =====================================================================
    @Slot(int, object, object)
    def receiveView(self, generation, key, view):
        """A session's or run's view (key: sessionID, runIndex or None, mode) is ready: keep it and show it if it is still wanted."""
        if generation != self.sessionGeneration: return
        self.runViews[key] = view
        if self.shownRun == key: self.displayView(key, view)

    # =====================================================================
    def displayView(self, key, view):
        """Put a session's or run's view (its plots, then what it printed) in the right pane."""
        sessionID, runIndex, _ = key
        # a new page for each view; the scroll area deletes the previous one
        details = QWidget()
        details.setObjectName("runDetails")
        layout = QVBoxLayout(details)
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(6)
        for figure, nRows in view["figures"]:
            canvas = _pglScrollingCanvas(figure)
            canvas.setMinimumHeight(int(260 * nRows))
            layout.addWidget(canvas)
        if view["problem"]:
            note = QLabel(view["problem"])
            note.setObjectName("runProblem")
            note.setWordWrap(True)
            layout.addWidget(note)
        printed = QLabel()
        printed.setObjectName("runPrint")
        printed.setTextFormat(Qt.RichText)
        if view["printed"].strip() or not (view["problem"] or view["figures"]): printed.setText(self.ansiToHtml(view["printed"].rstrip() or "(nothing printed)"))
        printed.setWordWrap(True)
        printed.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        printed.setTextInteractionFlags(Qt.TextSelectableByMouse)
        printed.setContentsMargins(8, 0, 8, 0)
        layout.addWidget(printed)
        layout.addStretch()
        self.runDisplay.setWidget(details)
        self.runDisplay.verticalScrollBar().setValue(0)
        self.setPaneTitle(f"Session {sessionID}" if runIndex is None else f"Session {sessionID} · run {runIndex}", selector=self.viewSelector(runIndex))
        self.paneStack.setCurrentWidget(self.runDisplay)

    # =====================================================================
    def selectSessions(self, keys):
        """The boxes selected in the session graph, for operations on them."""
        self.selectedSessionIDs = self.sessionGraph.selectedSessionIDs()
        self.selectedRunIndices = self.sessionGraph.selectedRunIndices()

    # =====================================================================
    def editSettings(self):
        try:
            # open the settings on the database selected here
            pglDatabase.settings(settingsName=self.databaseSelector.currentText() or None)
            self.refreshDatabases()
        except Exception as error:
            pglMessages.warning(f"Could not update the database viewer settings: {error}")

    # =====================================================================
    @staticmethod
    def openViewer():
        """Wait for the viewer without starting a Qt event loop in the caller."""
        # A notebook can import this checkout through sys.path. Use the same
        # checkout in the child while preserving the notebook's working directory.
        environment = os.environ.copy()
        packageRoot = str(Path(__file__).resolve().parent.parent)
        pythonPath = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = os.pathsep.join((packageRoot, pythonPath)) if pythonPath else packageRoot
        try:
            result = subprocess.run([sys.executable, "-m", "pgl.pglDatabaseViewer"], env=environment,
                                    stderr=subprocess.PIPE, text=True, errors="replace")
        except OSError as error:
            pglMessages.warning(f"Could not start the database viewer: {error}")
            return
        if result.returncode:
            pglMessages.warning(f"Database viewer exited with status {result.returncode}. {result.stderr.strip()[-4000:]}")


if __name__ == "__main__":
    # A crash in Qt (e.g. a segfault) then prints the Python traceback to
    # stderr, which openViewer includes in its warning
    import faulthandler
    faulthandler.enable()
    # The viewer has no terminal, so a terminal password prompt would wait
    # forever: cancel it instead (the viewer asks for passwords itself)
    pglPostgres._askPassword = staticmethod(lambda prompt, *, confirm=False: None)
    app = QApplication(sys.argv)
    viewer = pglDatabaseViewer()
    viewer.finished.connect(app.quit)
    viewer.show()
    sys.exit(app.exec())
