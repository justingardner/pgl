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
import json
import math
import os
import socket
from queue import PriorityQueue
import re
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from threading import Event, Lock, Thread, local

from datetime import datetime

from PySide6.QtCore import QByteArray, QPoint, QPointF, QRectF, QRegularExpression, QSettings, QSize, Qt, QSignalBlocker, Signal, Slot, QTimer
from PySide6.QtGui import QBrush, QColor, QCursor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPalette, QPen, QIntValidator, QPixmap, QPolygonF, QRegularExpressionValidator, QTextDocument
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFrame, QGridLayout, QScrollArea, QStackedWidget, QGraphicsItem, QGraphicsLineItem, QGraphicsObject, QGraphicsPathItem, QGraphicsPolygonItem, QGraphicsRectItem, QGraphicsScene,
    QGraphicsSimpleTextItem, QGraphicsView, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox,
    QMenu, QProgressDialog, QPushButton, QSizePolicy, QSplitter, QToolButton, QVBoxLayout, QWidget,
)

from .pglDatabase import pglDatabase
from .pglDialog import CenteredComboBox, _pglPaneSplitter, _pglTextSize, _pglTextSizes, _pglTraitsDialog
from .pglMessages import pglMessages
from .pglPostgres import pglPostgres
from .pglSerialize import pglSerialize
from .pglProgress import _pglNetworkActivity, _pglStage
from .pglStorage import _pglCache
from .pglStanfordLoginService import pglStanfordSignIn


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
            if cls.within(getattr(sys, name)) is None: setattr(sys, name, cls(getattr(sys, name)))

    # =====================================================================
    @classmethod
    def within(cls, stream):
        """The _pglThreadOutput a stream is, or passes what it is given on to (e.g. a progress bar's wrapper, _pglBarOutput, put
        in front of it while a session loads with a bar on another thread); None if none."""
        for _ in range(8):
            if stream is None or isinstance(stream, cls): return stream
            # the stream a wrapper passes on to: _pglBarOutput's stream, pglDialog's thread router's original, a log window's _stream
            stream = next((vars(stream)[name] for name in ("stream", "original", "_stream") if name in vars(stream)), None) if hasattr(stream, "__dict__") else None
        return None

    # =====================================================================
    @staticmethod
    @contextmanager
    def capture(buffer):
        """Send this thread's printing (stdout and stderr) to buffer while active (also while other wrappers stand in front of
        sys.stdout's and sys.stderr's _pglThreadOutput: what this thread prints reaches it through them)."""
        streams = [stream for stream in (_pglThreadOutput.within(sys.stdout), _pglThreadOutput.within(sys.stderr)) if stream is not None]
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
# Movie player: a stimulus movie in place, with what each frame shows
###########################################################################
class _pglMovieFrames:
    """A movie's frames, decoded by an FFmpeg process at the movie's size (RGB), read in order from a frame on; reading another
    frame restarts it there (quick, as the movie has a keyframe every second). The most recent frames are kept, so stepping
    back is instant."""
    KEEP_BYTES = 96 * 1024 * 1024

    def __init__(self, path, width, height, fps, frameCount):
        from collections import OrderedDict
        from .pglCommandReplayer import pglCommandReplayer
        self.path, self.width, self.height, self.fps, self.frameCount = str(path), int(width), int(height), float(fps), int(frameCount)
        self.ffmpeg = pglCommandReplayer._ffmpegPath()
        self.frameBytes = self.width * self.height * 3
        self.kept, self.keep = OrderedDict(), max(8, self.KEEP_BYTES // max(1, self.frameBytes))
        self.process, self.nextIndex = None, None

    # =====================================================================
    def frame(self, index):
        """Frame index's RGB bytes, or None (past the end, or not decoded)."""
        if not 0 <= index < self.frameCount: return None
        if index in self.kept:
            self.kept.move_to_end(index)
            return self.kept[index]
        if self.process is None or self.nextIndex != index: self.start(index)
        data = self.process.stdout.read(self.frameBytes) if self.process is not None else b""
        if len(data) != self.frameBytes:
            self.stop()
            return None
        self.nextIndex = index + 1
        self.kept[index] = data
        while len(self.kept) > self.keep: self.kept.popitem(last=False)
        return data

    # =====================================================================
    def start(self, index):
        """(Re)start decoding at frame index: seeking to just before its time, so the first frame decoded is it."""
        import subprocess
        self.stop()
        if self.ffmpeg is None: raise RuntimeError("FFmpeg was not found with this Python or on PATH; it is needed to play movies (conda install ffmpeg).")
        seconds = max(0.0, (index - 0.25) / self.fps)
        command = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{seconds:.6f}", "-i", self.path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=self.frameBytes)
        self.nextIndex = index

    # =====================================================================
    def stop(self):
        """Stop decoding (the frames kept stay)."""
        process, self.process, self.nextIndex = self.process, None, None
        if process is None: return
        try:
            process.kill()
            process.stdout.close()
            process.wait(timeout=5)
        except Exception:
            pass


# =========================================================================
class _pglMoviePlayer(QWidget):
    """A stimulus movie (pglActions.makeStimulusMovie) played in place: the movie, a position slider, step back, play, pause,
    stop and step forward, and for the frame shown its time in the movie, the time in the experiment (from the start of the first
    task), and for each task the trial and segment shown, with the time into each (from the run's timeline)."""

    def __init__(self, block, parent=None):
        super().__init__(parent)
        from .pglActions import pglActions
        self.timeline, self.title = block["timeline"], block.get("title") or "Movie"
        movie = self.timeline["movie"]
        self.fps, self.frameCount = float(movie["fps"]), int(movie["frameCount"])
        self.frames = _pglMovieFrames(block["path"], movie["widthPixels"], movie["heightPixels"], self.fps, self.frameCount)
        self.timelineAt = pglActions.makeStimulusMovie.timelineAt
        self.index, self.image = 0, None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(6)

        self.screen = QLabel()
        self.screen.setAlignment(Qt.AlignCenter)
        self.screen.setMinimumHeight(120)
        self.screen.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.screen.setStyleSheet("background-color: black;")
        layout.addWidget(self.screen)

        from PySide6.QtWidgets import QSlider
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, max(0, self.frameCount - 1))
        self.slider.setToolTip("Drag to a frame")
        self.slider.valueChanged.connect(self.onSlider)
        layout.addWidget(self.slider)

        controls = QHBoxLayout()
        controls.setSpacing(4)
        self.buttons = {}
        for name, text, tip, slot in (("back", "⏮", "Step back one frame", partial(self.step, -1)), ("play", "▶", "Play", self.play), ("pause", "⏸", "Pause", self.pause),
                                      ("stop", "⏹", "Stop, back at the start", self.stop), ("forward", "⏭", "Step forward one frame", partial(self.step, 1))):
            button = QToolButton()
            button.setText(text)
            button.setToolTip(tip)
            button.setAutoRaise(False)
            button.setMinimumWidth(34)
            button.clicked.connect(slot)
            controls.addWidget(button)
            self.buttons[name] = button
        # what is shown, in a fixed-width font and with numbers padded to fixed widths (formats), so the lines keep their length as it plays
        fixedFont = QFont(["Menlo", "Monaco", "monospace"])
        fixedFont.setPixelSize(_pglTextSize(12))
        self.formats = self.fixedFormats()
        self.clock = QLabel()
        self.clock.setObjectName("factLabel")
        self.clock.setFont(fixedFont)
        controls.addWidget(self.clock, 1)
        layout.addLayout(controls)
        # what the frame shows: the experiment time, then a line per task with buttons at its end to go back or forward by trial
        shownGrid = QGridLayout()
        shownGrid.setContentsMargins(0, 0, 0, 0)
        shownGrid.setHorizontalSpacing(4)
        shownGrid.setVerticalSpacing(2)
        def shownLabel():
            label = QLabel()
            label.setObjectName("factValue")
            label.setFont(fixedFont)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            return label
        self.experimentLabel = shownLabel()
        shownGrid.addWidget(self.experimentLabel, 0, 0)
        self.taskRows = []
        for row, task in enumerate(self.timeline.get("tasks") or [], 1):
            taskRow = {"taskName": task["taskName"], "label": shownLabel(), "starts": self.trialStarts(task)}
            shownGrid.addWidget(taskRow["label"], row, 0)
            for column, (direction, text) in enumerate(((-1, "◀"), (1, "▶")), 1):
                button = QToolButton()
                button.setText(text)
                button.setAutoRaise(False)
                button.clicked.connect(partial(self.jumpTrial, row - 1, direction))
                shownGrid.addWidget(button, row, column)
                taskRow["back" if direction < 0 else "forward"] = button
            self.taskRows.append(taskRow)
        shownGrid.setColumnStretch(3, 1)
        layout.addLayout(shownGrid)

        self.timer = QTimer(self)
        self.timer.setInterval(max(1, int(round(1000 / self.fps))))
        self.timer.timeout.connect(self.tick)
        # the decoder stops with the player (the pane replaces its page with each view)
        frames = self.frames
        self.destroyed.connect(lambda *_: frames.stop())
        self.showFrame(0)

    # =====================================================================
    def fixedFormats(self):
        """The widths that keep each line under the movie one length as it plays, from the timeline: the frame count, the
        longest time (with room for a sign, as the movie can start before the first task), the longest task name, and
        each task's largest trial and segment numbers."""
        movie = self.timeline["movie"]
        duration = self.frameCount / self.fps
        start = float(movie.get("startTime") or 0.0) - float(self.timeline.get("timeOrigin") or 0.0)
        longest = max(abs(start), abs(start + duration), duration)
        tasks = {}
        for task in self.timeline.get("tasks") or []:
            trials = [int(trialNum) for trialNum, _ in task.get("trials") or []] or [0]
            segments = [int(segmentNum) for _, segmentNum, _ in task.get("segments") or []]
            tasks[task["taskName"]] = {"trial": len(str(max(trials))), "segment": len(str(max(segments))) if segments else 0}
        return {"frame": len(f"{self.frameCount:,}"), "seconds": len(f"{duration:.2f}"), "time": len(f"{-longest:.3f}"),
                "name": max((len(name) for name in tasks), default=0), "tasks": tasks}

    # =====================================================================
    def describe(self, index):
        """What is said under the movie for frame index: where in the movie; what it shows (experiment time; each task's
        trial and segment), with numbers padded to fixed widths (fixedFormats) so the lines keep their length."""
        formats = self.formats
        shown = self.timelineAt(self.timeline, index)
        movie = f"Frame {index + 1:>{formats['frame']},} of {self.frameCount:,} · {index / self.fps:>{formats['seconds']}.2f} s of {self.frameCount / self.fps:.2f} s"
        timeWidth = formats["time"]
        lines = [f"{'Experiment time':<{formats['name'] + 1}} {shown['experimentTime']:>{timeWidth}.3f} s"]
        for task in shown["tasks"]:
            widths = formats["tasks"].get(task["taskName"], {"trial": 1, "segment": 1})
            # the line as long as it is with a trial and segment, so "before its first trial" does not shorten it
            full = len(f"trial {0:>{widths['trial']}}, {0:>{timeWidth}.3f} s in") + (len(f" · segment {0:>{widths['segment']}}, {0:>{timeWidth}.3f} s in") if widths["segment"] else 0)
            if task["trialNum"] is None: what = "before its first trial"
            else:
                what = f"trial {task['trialNum']:>{widths['trial']}}, {task['trialTime']:>{timeWidth}.3f} s in"
                if task["segmentNum"] is not None: what += f" · segment {task['segmentNum']:>{max(1, widths['segment'])}}, {task['segmentTime']:>{timeWidth}.3f} s in"
            lines.append(f"{task['taskName'] + ':':<{formats['name'] + 1}} {what:<{full}}")
        return movie, "\n".join(lines)

    # =====================================================================
    def trialStarts(self, task):
        """The frames where each of task's trials starts in the movie: [(frame, trialNum)], in order, for the trials that start
        before its end. A frame is the first whose time (as timelineAt reckons it) is at or after the trial's start, and a
        trial that started before the movie did starts at its first frame."""
        import math
        movie = self.timeline["movie"]
        offset = float(movie["startTime"]) - float(self.timeline["timeOrigin"])
        def timeAt(frame): return movie["startTime"] + frame / movie["fps"] - self.timeline["timeOrigin"]
        starts = []
        for trialNum, start in task.get("trials") or []:
            frame = max(0, math.ceil((start - offset) * self.fps - 1e-6))
            while frame < self.frameCount and timeAt(frame) < start: frame += 1  # rounding: the first frame timelineAt places in it
            if frame >= self.frameCount: break
            if starts and starts[-1][0] == frame: starts[-1] = (frame, trialNum)  # trials starting within one frame: the later one is shown
            else: starts.append((frame, trialNum))
        return starts

    # =====================================================================
    def trialTarget(self, taskIndex, direction):
        """Where going back (-1) or forward (+1) by trial in task taskIndex goes from the frame shown: (frame, trialNum), or None.
        Back goes to the start of the trial shown, or, at its start, to the previous trial's."""
        starts = self.taskRows[taskIndex]["starts"]
        if direction > 0: return next(((frame, trialNum) for frame, trialNum in starts if frame > self.index), None)
        return next(((frame, trialNum) for frame, trialNum in reversed(starts) if frame < self.index), None)

    # =====================================================================
    def jumpTrial(self, taskIndex, direction):
        """Go back or forward by trial in a task (trialTarget); playing goes on from there."""
        target = self.trialTarget(taskIndex, direction)
        if target is not None: self.showFrame(target[0])

    # =====================================================================
    def updateTrialButtons(self):
        """Each task's back and forward buttons: grayed out where there is no trial to go to, else saying which trial."""
        for taskIndex, taskRow in enumerate(self.taskRows):
            for direction, name in ((-1, "back"), (1, "forward")):
                target, button = self.trialTarget(taskIndex, direction), taskRow[name]
                button.setEnabled(target is not None)
                if target is None: button.setToolTip(f"No {'earlier' if direction < 0 else 'later'} {taskRow['taskName']} trial in the movie")
                else: button.setToolTip(f"{'Back' if direction < 0 else 'Forward'} to the start of {taskRow['taskName']} trial {target[1]}")

    # =====================================================================
    def shownText(self):
        """What is said under the movie about the frame shown, as text: the experiment time, then a line per task."""
        return "\n".join([self.experimentLabel.text()] + [taskRow["label"].text() for taskRow in self.taskRows])

    # =====================================================================
    def showFrame(self, index):
        """Show frame index (clipped to the movie); returns whether it was shown."""
        index = min(max(0, int(index)), max(0, self.frameCount - 1))
        try:
            data = self.frames.frame(index)
        except Exception as error:
            self.pause()
            self.experimentLabel.setText(f"Could not play the movie: {pglMessages.formatError(error)}")
            return False
        if data is None:
            self.pause()
            return False
        self.index = index
        self.image = QImage(data, self.frames.width, self.frames.height, self.frames.width * 3, QImage.Format_RGB888).copy()
        self.drawImage()
        with QSignalBlocker(self.slider): self.slider.setValue(index)
        movie, shown = self.describe(index)
        self.clock.setText(movie)
        lines = shown.split("\n")
        self.experimentLabel.setText(lines[0])
        for taskRow, line in zip(self.taskRows, lines[1:]): taskRow["label"].setText(line)
        self.updateTrialButtons()
        return True

    # =====================================================================
    def drawImage(self):
        """The frame, scaled to the player's width (at most twice its size), keeping its shape."""
        if self.image is None: return
        width = max(1, min(self.screen.width() - 4, 2 * self.image.width()))
        pixmap = QPixmap.fromImage(self.image).scaledToWidth(width, Qt.SmoothTransformation)
        self.screen.setPixmap(pixmap)
        self.screen.setMinimumHeight(min(pixmap.height(), 720))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.drawImage()

    # =====================================================================
    def play(self):
        if self.index >= self.frameCount - 1: self.showFrame(0)
        self.timer.start()

    def pause(self):
        self.timer.stop()

    def stop(self):
        self.timer.stop()
        self.showFrame(0)

    def step(self, frames):
        self.timer.stop()
        self.showFrame(self.index + frames)

    def tick(self):
        if self.index >= self.frameCount - 1 or not self.showFrame(self.index + 1): self.timer.stop()

    def onSlider(self, value):
        if value != self.index: self.showFrame(value)

    def hideEvent(self, event):
        # out of sight: stop playing and decoding
        self.timer.stop()
        self.frames.stop()
        super().hideEvent(event)


# =========================================================================
class _pglShownMoviePlayer(QWidget):
    """The movie frames a run showed, frame by frame: a trial slider, a movie slider when the trial showed more than one movie,
    a frame slider with steps back and forward, the frame, and under it, in a fixed-width font, which movie frame it is, when it
    was shown (from the start of its trial and segment, of the experiment, and on the experiment's clock) and for how long.

    block (see pglDatabaseViewer.runShownMovieBlocks, productShownMovieBlocks): rows, one per frame shown, in the order shown
    (run.getMovieShowings' columns); and the frames, either decoded from the movie files (files: {(runIndex, movieFile): (path,
    width, height, fps, frameCount)}) or read from an extractMovieFrames matrix (matrix: its DataArray, frame by y, x, channel)."""
    NAME_WIDTH = 7

    def __init__(self, block, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QSlider
        self.rows, self.files, self.matrix = block["rows"], block.get("files") or {}, block.get("matrix")
        self.decoders, self.image, self.shown = {}, None, None
        # trials in the order shown, each with its movies (showings) in order, each with its rows (frames shown)
        trials = {}
        for position, row in enumerate(self.rows):
            showings = trials.setdefault((row.get("runIndex"), row["trialNum"]), {})
            showings.setdefault(row["showing"], []).append(position)
        self.trials = [(key, list(showings.values())) for key, showings in trials.items()]
        self.manyRuns = len({row.get("runIndex") for row in self.rows}) > 1
        self.formats = self.fixedFormats()

        fixedFont = QFont(["Menlo", "Monaco", "monospace"])
        fixedFont.setPixelSize(_pglTextSize(12))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(6)
        # a slider for each of trial, movie and frame, with steps back and forward and what it is at
        sliders = QGridLayout()
        sliders.setContentsMargins(0, 0, 0, 0)
        sliders.setHorizontalSpacing(6)
        sliders.setVerticalSpacing(4)
        self.sliders = {}
        for row, (name, title, tip) in enumerate((("trial", "Trial", "trial"), ("movie", "Movie", "movie of the trial"), ("frame", "Frame", "frame"))):
            label = QLabel(title)
            label.setObjectName("factLabel")
            slider = QSlider(Qt.Horizontal)
            slider.setToolTip(f"Drag to a {tip}; the arrow keys step one at a time")
            slider.valueChanged.connect(partial(self.onSlider, name))
            parts = {"label": label, "slider": slider}
            for column, (direction, text) in enumerate(((-1, "◀"), (1, "▶")), 2):
                button = QToolButton()
                button.setText(text)
                button.setAutoRaise(False)
                button.setToolTip(f"{'Back' if direction < 0 else 'Forward'} one {tip}")
                button.clicked.connect(partial(self.step, name, direction))
                sliders.addWidget(button, row, column)
                parts["back" if direction < 0 else "forward"] = button
            value = QLabel()
            value.setObjectName("factValue")
            value.setFont(fixedFont)
            sliders.addWidget(label, row, 0)
            sliders.addWidget(slider, row, 1)
            sliders.addWidget(value, row, 4)
            parts["value"] = value
            self.sliders[name] = parts
        sliders.setColumnStretch(1, 1)
        layout.addLayout(sliders)

        self.screen = QLabel()
        self.screen.setAlignment(Qt.AlignCenter)
        self.screen.setMinimumHeight(120)
        self.screen.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.screen.setStyleSheet("background-color: black;")
        layout.addWidget(self.screen)
        self.facts = QLabel()
        self.facts.setObjectName("factValue")
        self.facts.setFont(fixedFont)
        self.facts.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.facts.setContentsMargins(4, 0, 4, 0)
        layout.addWidget(self.facts)

        # the decoders stop with the player (the pane replaces its page with each view)
        decoders = self.decoders
        self.destroyed.connect(lambda *_: [decoder.stop() for decoder in decoders.values()])
        self.sliders["trial"]["slider"].setRange(0, max(0, len(self.trials) - 1))
        self.chooseTrial(0)

    # =====================================================================
    @staticmethod
    def missing(value):
        """Whether a row's value is not known (None, NaN, or pandas' NA)."""
        try: return value is None or bool(value != value)
        except (TypeError, ValueError): return True

    # =====================================================================
    def fixedFormats(self):
        """The widths that keep each line under the frame one length from frame to frame: of the trial, segment and frame numbers,
        and of the times."""
        def width(name, format="{}"):
            values = [format.format(row[name]) for row in self.rows if not self.missing(row.get(name))]
            return max((len(value) for value in values), default=1)
        times = max(width(name, "{:.3f}") for name in ("trialTime", "segmentTime", "experimentTime"))
        frames = max(width("movieFrame"), width("frameCount"))
        return {"trial": width("trialNum"), "segment": width("segmentNum"), "frame": frames, "time": times, "getSecs": width("getSecs", "{:.4f}"),
                "refreshes": width("refreshes"), "milliseconds": max((len(f"{row['durationSeconds'] * 1000:.1f}") for row in self.rows if not self.missing(row.get("durationSeconds"))), default=1), "trials": len(str(len(self.trials)))}

    # =====================================================================
    def trialText(self, position):
        """What the trial slider is at: e.g. "3 of 12 (trial 2)", with its run if the frames are from several."""
        (runIndex, trialNum), _ = self.trials[position]
        what = "before the first trial" if self.missing(trialNum) else f"trial {trialNum:>{self.formats['trial']}}"
        return f"{position + 1:>{self.formats['trials']}} of {len(self.trials)}: " + (f"run {runIndex}, " if self.manyRuns else "") + what

    # =====================================================================
    def describe(self, row, showingPosition, showings):
        """What is said under the frame (row: its table row), each value at a fixed width (fixedFormats) so the lines keep their length."""
        formats, name = self.formats, self.NAME_WIDTH + 4
        def seconds(value): return f"{value:>{formats['time']}.3f} s"
        frameCount = "?" if self.missing(row.get("frameCount")) else f"{int(row['frameCount']):<{formats['frame']}}"
        lines = [f"{'Movie frame':<{name}} {int(row['movieFrame']):>{formats['frame']}} of {frameCount} (from 0) · {row['movieName']}" + (f" (movie {showingPosition + 1} of {showings} in the trial)" if showings > 1 else "")]
        if self.missing(row.get("trialNum")): lines.append(f"{'Trial':<{name}} before the first trial")
        else: lines.append(f"{'Trial':<{name}} {seconds(row['trialTime'])} from its start (trial {int(row['trialNum']):>{formats['trial']}})")
        if not self.missing(row.get("segmentNum")): lines.append(f"{'Segment':<{name}} {seconds(row['segmentTime'])} from its start (segment {int(row['segmentNum']):>{formats['segment']}})")
        if not self.missing(row.get("experimentTime")): lines.append(f"{'Experiment':<{name}} {seconds(row['experimentTime'])} from the start of the first task")
        if not self.missing(row.get("getSecs")): lines.append(f"{'getSecs':<{name}} {row['getSecs']:>{formats['getSecs']}.4f} s" + ("" if row.get("timeMeasured") in (True, 1) else " (predicted: not measured)"))
        shown = []
        if not self.missing(row.get("refreshes")): shown.append(f"{int(row['refreshes']):>{formats['refreshes']}} refreshes")
        if not self.missing(row.get("durationSeconds")): shown.append(f"{row['durationSeconds'] * 1000:>{formats['milliseconds']}.1f} ms")
        if not self.missing(row.get("displayFrames")): shown.append(f"{int(row['displayFrames'])} drawn")
        if shown: lines.append(f"{'Shown for':<{name}} " + " · ".join(shown))
        if self.manyRuns: lines.insert(0, f"{'Run':<{name}} {row.get('runIndex')}")
        return "\n".join(lines)

    # =====================================================================
    def frameImage(self, row, position):
        """The frame of row (the position'th) as a QImage, or None if it cannot be read."""
        import numpy as np
        if self.matrix is not None:
            width, height = int(row["frameWidthPixels"]), int(row["frameHeightPixels"])
            values = np.ascontiguousarray(np.asarray(self.matrix.isel(frame=position).values)[:height, :width], dtype=np.uint8)
            return QImage(values.data, width, height, width * 3, QImage.Format_RGB888).copy()
        key = (row.get("runIndex"), row["movieFile"])
        if key not in self.files: return None
        if key not in self.decoders:
            path, width, height, fps, frameCount = self.files[key]
            self.decoders[key] = _pglMovieFrames(path, width, height, fps, frameCount)
        decoder = self.decoders[key]
        data = decoder.frame(int(row["movieFrame"]))
        return None if data is None else QImage(data, decoder.width, decoder.height, decoder.width * 3, QImage.Format_RGB888).copy()

    # =====================================================================
    def chooseTrial(self, position):
        """Show the first frame of the first movie of the trial at position."""
        self.setSlider("trial", position, len(self.trials), self.trialText(position) if self.trials else "")
        self.chooseMovie(0)

    def chooseMovie(self, position):
        """Show the first frame of the movie at position in the trial shown."""
        showings = self.trials[self.sliders["trial"]["slider"].value()][1] if self.trials else []
        # the movie slider only for trials that showed more than one movie
        for part in ("label", "slider", "back", "forward", "value"): self.sliders["movie"][part].setVisible(len(showings) > 1)
        if not showings: return
        first = self.rows[showings[position][0]]
        self.setSlider("movie", position, len(showings), f"{position + 1} of {len(showings)}: {first['movieName']}")
        self.chooseFrame(0)

    def chooseFrame(self, position):
        """Show the frame at position in the movie shown."""
        trial, movie = self.sliders["trial"]["slider"].value(), self.sliders["movie"]["slider"].value()
        showings = self.trials[trial][1]
        rows = showings[movie]
        position = min(max(0, position), len(rows) - 1)
        rowIndex = rows[position]
        row = self.rows[rowIndex]
        self.setSlider("frame", position, len(rows), f"{position + 1:>{len(str(len(rows)))}} of {len(rows)} shown")
        try:
            self.image = self.frameImage(row, rowIndex)
        except Exception as error:
            self.image = None
            self.facts.setText(f"Could not read the frame: {pglMessages.formatError(error)}")
            self.drawImage()
            return
        self.shown = rowIndex
        self.drawImage()
        self.facts.setText(self.describe(row, movie, len(showings)) + ("" if self.image is not None else "\n(the frame could not be read from the movie)"))

    # =====================================================================
    def setSlider(self, name, position, count, text):
        """Put a slider at position of count, saying text, without showing anything again; its steps grayed out at the ends."""
        parts = self.sliders[name]
        with QSignalBlocker(parts["slider"]):
            parts["slider"].setRange(0, max(0, count - 1))
            parts["slider"].setValue(position)
        parts["back"].setEnabled(position > 0)
        parts["forward"].setEnabled(position < count - 1)
        parts["value"].setText(text)

    def onSlider(self, name, value):
        {"trial": self.chooseTrial, "movie": self.chooseMovie, "frame": self.chooseFrame}[name](value)

    def step(self, name, direction):
        slider = self.sliders[name]["slider"]
        value = min(max(slider.minimum(), slider.value() + direction), slider.maximum())
        if value != slider.value(): slider.setValue(value)

    # =====================================================================
    def drawImage(self):
        """The frame, scaled to the player's width (at most three times its size), keeping its shape."""
        if self.image is None:
            self.screen.clear()
            return
        width = max(1, min(self.screen.width() - 4, 3 * self.image.width()))
        pixmap = QPixmap.fromImage(self.image).scaledToWidth(width, Qt.SmoothTransformation)
        self.screen.setPixmap(pixmap)
        self.screen.setMinimumHeight(min(pixmap.height(), 720))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.drawImage()

    def hideEvent(self, event):
        # out of sight: stop decoding (the frames decoded stay)
        for decoder in self.decoders.values(): decoder.stop()
        super().hideEvent(event)


###########################################################################
# Frame timeline: when frames were drawn, movies played, and frames were late
###########################################################################
class _pglFrameTimeline(QWidget):
    """A run's frames over time, one row per trial of its main task (from the trial's start to the next one's), on one time
    scale so the same moment of each trial lines up: white where pgl drew a frame (each flush), blue while the renderer
    played a movie, red where a frame was shown later than planned and orange where macOS reported no presentation time for
    one (both marked wider than a frame lasts, so they can be seen; red on top), and dark where nothing was drawn (the screen did not change). Segment starts are ticked, with their numbers, above each
    row; hovering says what happened there. Frames before the first trial get a row of their own; a run without trials
    is cut into rows of a round length.

    block (see pglDatabaseViewer.runFrameTimelineBlock): duration (s), frames (when each of pgl's frames was shown, s
    from the first), late ([(time, ms late)] of pgl's frames), movies ([(start, end, name)]: playbacks), movieLate
    ([(time, ms late)] of new movie frames), noTime (when frames with no presentation time were planned), trials ([(trialNum, time)]), segments ([(trialNum, segmentNum, time)])
    and taskName."""
    COLORS = {"empty": "#34363b", "frame": "#e6e6e6", "movie": "#4a8cff", "late": "#ff4d4d", "noTime": "#ff9f1a"}
    ROW_SECONDS = (1, 2, 5, 10, 15, 20, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200)
    MAX_ROWS, LANE, BAR, GAP, LATE_WIDTH, LEGEND = 8, 13, 16, 7, 3, 22
    LEGEND_ITEMS = (("frame", "pgl drew a frame"), ("movie", "a movie playing"), ("late", "later than planned"), ("noTime", "no presentation time reported"), ("empty", "nothing drawn (no change)"))

    def __init__(self, block, parent=None):
        super().__init__(parent)
        import numpy as np
        self.duration = max(float(block["duration"]), 1e-3)
        self.frames = np.asarray(block["frames"], dtype=float)
        self.late = np.asarray(block["late"], dtype=float).reshape(-1, 2)
        self.movies = list(block["movies"])
        self.movieLate = np.asarray(block["movieLate"], dtype=float).reshape(-1, 2)
        self.noTime = np.asarray(block.get("noTime", []), dtype=float)
        self.trials = sorted(block.get("trials") or [], key=lambda item: item[1])
        self.segments = list(block.get("segments") or [])
        self.taskName = block.get("taskName")
        self.rows = block.get("rows") or self.makeRows()
        self.font = QFont(["Menlo", "Monaco", "monospace"])
        self.font.setPixelSize(_pglTextSize(10))
        self.label = max(QFontMetrics(self.font).horizontalAdvance(row["label"]) for row in self.rows) + 12
        self.columns = None
        self.setMouseTracking(True)
        self.setMinimumWidth(self.label + 200)
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setFixedHeight(self.heightForWidth(760))

    # =====================================================================
    def makeRows(self):
        """The rows, when the block does not have them (run.getFrameTimeline does): [{label, start, end, trialNum}], one per trial (with a row before the first if frames were drawn then), or
        rows of a round length (as few as fit the run in MAX_ROWS) when the run has no trials."""
        if self.trials:
            rows = []
            first = self.trials[0][1]
            if first > 0.05: rows.append({"label": "start", "start": 0.0, "end": first, "trialNum": None})
            for index, (trialNum, start) in enumerate(self.trials):
                end = self.trials[index + 1][1] if index + 1 < len(self.trials) else self.duration
                rows.append({"label": f"trial {trialNum}", "start": start, "end": max(end, start + 1e-3), "trialNum": trialNum})
            return rows
        seconds = next((value for value in self.ROW_SECONDS if self.duration / value <= self.MAX_ROWS), self.duration / self.MAX_ROWS)
        count = max(int(-(-self.duration // seconds)), 1)
        return [{"label": self.clock(index * seconds) if seconds >= 5 else f"{index * seconds:g} s", "start": index * seconds,
                 "end": min((index + 1) * seconds, self.duration), "trialNum": None} for index in range(count)]

    # =====================================================================
    def legendPlaces(self, width):
        """Where each legend item goes at a width: [(x, line)], wrapping to more lines when they do not fit."""
        metrics = QFontMetrics(self.font)
        places, x, line = [], float(self.label), 0
        for _, text in self.LEGEND_ITEMS:
            itemWidth = 14 + metrics.horizontalAdvance(text)
            if x > self.label and x + itemWidth > width: x, line = float(self.label), line + 1
            places.append((x, line))
            x += itemWidth + 16
        return places

    # =====================================================================
    def hasHeightForWidth(self):
        return True

    # =====================================================================
    def heightForWidth(self, width):
        lines = self.legendPlaces(width)[-1][1] + 1
        return self.rowTop(len(self.rows)) + 6 + lines * (self.LEGEND - 6)

    # =====================================================================
    def sizeHint(self):
        return QSize(760, self.heightForWidth(760))

    # =====================================================================
    def barWidth(self):
        return max(self.width() - self.label - 10, 50)

    # =====================================================================
    def columnState(self):
        """What happened in each pixel column of each row: frames drawn, movie playing, and the most a pgl or movie frame there
        was late (ms; 0 if none), with the seconds per column (the longest row fills the width). Recomputed when the width changes."""
        import numpy as np
        width = self.barWidth()
        if self.columns is not None and self.columns[0] == width: return self.columns[1]
        secondsPerColumn = max(row["end"] - row["start"] for row in self.rows) / width
        rows = []
        for row in self.rows:
            used = max(int(np.ceil((row["end"] - row["start"]) / secondsPerColumn)), 1)
            def column(times, row=row, used=used): return np.clip(((np.asarray(times, dtype=float) - row["start"]) / secondsPerColumn).astype(np.int64), 0, used - 1)
            def inside(times, row=row): return (times >= row["start"]) & (times < row["end"])
            frames = np.bincount(column(self.frames[inside(self.frames)]), minlength=used)
            movie = np.zeros(used, dtype=bool)
            for start, end, _ in self.movies:
                if end >= row["start"] and start < row["end"]: movie[column([max(start, row["start"])])[0]:column([min(end, row["end"])])[0] + 1] = True
            late = np.zeros(used)
            for times in (self.late, self.movieLate):
                chosen = times[inside(times[:, 0])] if len(times) else times
                if len(chosen): np.maximum.at(late, column(chosen[:, 0]), chosen[:, 1])
            noTime = np.zeros(used, dtype=bool)
            noTime[column(self.noTime[inside(self.noTime)])] = True
            rows.append({"used": used, "frames": frames, "movie": movie, "late": late, "noTime": noTime})
        state = {"rows": rows, "secondsPerColumn": secondsPerColumn}
        self.columns = (width, state)
        return state

    # =====================================================================
    def rowTop(self, row):
        return row * (self.LANE + self.BAR + self.GAP)

    # =====================================================================
    @staticmethod
    def clock(seconds):
        """A time in the run as m:ss."""
        return f"{int(seconds // 60)}:{int(seconds % 60):02d}"

    # =====================================================================
    def paintEvent(self, event):
        import numpy as np
        state = self.columnState()
        painter = QPainter(self)
        painter.setFont(self.font)
        metrics = QFontMetrics(self.font)
        colors = {name: QColor(value) for name, value in self.COLORS.items()}
        # labels and ticks in the pane's text color, a little dimmed
        colors["text"] = self.palette().color(QPalette.WindowText)
        colors["text"].setAlphaF(0.75)
        # only the rows in sight are drawn (a run can have many trials)
        visible = event.rect()
        for index, (row, columns) in enumerate(zip(self.rows, state["rows"])):
            top = self.rowTop(index)
            if top > visible.bottom() or top + self.LANE + self.BAR < visible.top(): continue
            barTop, used = top + self.LANE, columns["used"]
            painter.setPen(colors["text"])
            painter.drawText(QRectF(0, barTop, self.label - 6, self.BAR), Qt.AlignRight | Qt.AlignVCenter, row["label"])
            painter.fillRect(QRectF(self.label, barTop, used, self.BAR), colors["empty"])
            kinds = np.where(columns["frames"] > 0, 2, np.where(columns["movie"], 1, 0))
            # runs of columns of one kind, as one rectangle each
            edges = np.flatnonzero(np.diff(kinds)) + 1
            for start, end in zip(np.r_[0, edges], np.r_[edges, used]):
                if kinds[start]: painter.fillRect(QRectF(self.label + start, barTop, end - start, self.BAR), colors["frame" if kinds[start] == 2 else "movie"])
            # frames with no presentation time, then late frames on top, wide enough to see
            for column in np.flatnonzero(columns["noTime"]):
                painter.fillRect(QRectF(self.label + column - (self.LATE_WIDTH - 1) / 2, barTop, self.LATE_WIDTH, self.BAR), colors["noTime"])
            for column in np.flatnonzero(columns["late"] > 0):
                painter.fillRect(QRectF(self.label + column - (self.LATE_WIDTH - 1) / 2, barTop, self.LATE_WIDTH, self.BAR), colors["late"])
            # segment starts (trial rows), else trial starts: a tick, numbered where there is room
            if row["trialNum"] is not None: marks = [(str(segmentNum), start) for trialNum, segmentNum, start in self.segments if trialNum == row["trialNum"] and segmentNum > 0]
            else: marks = [(str(trialNum), start) for trialNum, start in self.trials]
            lastLabel = -1e9
            painter.setPen(colors["text"])
            for text, start in sorted(marks, key=lambda item: item[1]):
                if not row["start"] <= start < row["end"]: continue
                x = self.label + (start - row["start"]) / state["secondsPerColumn"]
                painter.drawLine(QPointF(x, barTop - 4), QPointF(x, barTop - 1))
                if x - lastLabel >= metrics.horizontalAdvance(text) + 6:
                    painter.drawText(QPointF(x + 2, barTop - 3), text)
                    lastLabel = x + metrics.horizontalAdvance(text)
        # what the colors mean (and the segment ticks)
        for (name, text), (x, line) in zip(self.LEGEND_ITEMS, self.legendPlaces(self.width())):
            top = self.rowTop(len(self.rows)) + 2 + line * (self.LEGEND - 6)
            painter.fillRect(QRectF(x, top + 3, 10, 10), colors[name])
            painter.setPen(QColor(self.COLORS["empty"])); painter.drawRect(QRectF(x, top + 3, 10, 10))
            painter.setPen(colors["text"])
            painter.drawText(QPointF(x + 14, top + 12), text)
        painter.end()

    # =====================================================================
    def describeAt(self, position):
        """What happened at a point of the widget, as lines of text: when (in the trial and segment, and in the run), and the
        frames drawn, movie playing, late frames and frames with no presentation time there. None off the bars."""
        import numpy as np
        index = int(position.y() // (self.LANE + self.BAR + self.GAP))
        x = position.x() - self.label
        state = self.columnState()
        if not 0 <= index < len(self.rows) or not 0 <= x < state["rows"][index]["used"]: return None
        row, spc = self.rows[index], state["secondsPerColumn"]
        center = row["start"] + x * spc
        if center > row["end"]: return None
        when = f"{self.clock(center)} into the run ({center:.2f} s)"
        if row["trialNum"] is not None:
            segment = next((item for item in sorted((item for item in self.segments if item[0] == row["trialNum"]), key=lambda item: item[2], reverse=True) if item[2] <= center), None)
            when = f"Trial {row['trialNum']}" + (f" of {self.taskName}" if self.taskName else "") + f", {center - row['start']:.2f} s in" + (f"; segment {segment[1]}, {center - segment[2]:.2f} s in" if segment else "") + f"\n{when}"
        lines = [when]
        drawn = int(np.sum(np.abs(self.frames - center) <= spc / 2))
        playing = next((name for start, end, name in self.movies if start <= center <= end), None)
        if drawn: lines.append(f"{drawn} frame{'s' if drawn != 1 else ''} drawn by pgl here")
        if playing: lines.append(f"Movie playing: {playing}")
        # a few columns either side, as the late and no-time marks are wider than a column
        reach = (self.LATE_WIDTH / 2 + 1) * spc
        missing = int(np.sum(np.abs(self.noTime - center) <= reach))
        if not drawn and not playing and not missing: lines.append("No frame drawn here: the screen did not change")
        for label, times in (("frame", self.late), ("movie frame", self.movieLate)):
            near = times[np.abs(times[:, 0] - center) <= reach] if len(times) else times
            if len(near): lines.append(f"{len(near)} {label}{'s' if len(near) != 1 else ''} later than planned, by " + ", ".join(f"{ms:.1f}" for ms in near[:6, 1]) + (" ..." if len(near) > 6 else "") + " ms")
        if missing: lines.append(f"{missing} frame{'s' if missing != 1 else ''} with no presentation time reported by macOS")
        return lines

    # =====================================================================
    def mouseMoveEvent(self, event):
        """Say what happened under the pointer (describeAt), in a tooltip."""
        from PySide6.QtWidgets import QToolTip
        lines = self.describeAt(event.position())
        if lines is None: QToolTip.hideText()
        else: QToolTip.showText(event.globalPosition().toPoint(), "\n".join(lines), self)

    # =====================================================================
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.columns = None
        # the legend may need another line (or one fewer) at this width
        height = self.heightForWidth(self.width())
        if height != self.height(): self.setFixedHeight(height)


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
    LABELCOLOR = "#7d838c"  # the label at the top right
    # a deleted session's box: a dotted border, and the whole box paler
    faded = False
    # a box filled in bands, left to right, of equal width: their (fill, border) colors (e.g. a block's run plans); None for one fill
    stripes = None
    STRIPEBORDER = "#c9ced6"
    # something being dragged would drop here (_pglCatalogGraph): a highlighted border
    dropTarget = False
    # room kept free at the right of the title and detail lines (e.g. for a study plan's count of sessions, _pglPlanBox)
    rightInset = 0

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
    def tinted(color):
        """(fill, border) of a box in color (e.g. "#4a6fa5"): the color as its border, filled with a dark tint of it; None for no color."""
        if not color or not QColor(color).isValid(): return None
        border, background, tint = QColor(color), QColor("#1e1f22"), 0.28
        fill = QColor(*(round(back * (1 - tint) + front * tint) for back, front in zip(background.getRgb()[:3], border.getRgb()[:3])))
        return fill.name(), border.name()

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
        if self.faded: painter.setOpacity(0.6)
        pen = self.borderPen(border)
        if self.stripes:
            # equal bands, each in its color (lighter when hovered or selected, as one fill is), inside one rounded border
            outline = QPainterPath()
            outline.addRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), self.RADIUS, self.RADIUS)
            painter.save()
            painter.setClipPath(outline, Qt.IntersectClip)
            painter.setPen(Qt.NoPen)
            for index, (stripeFill, _) in enumerate(self.stripes):
                left, right = self.WIDTH * index / len(self.stripes), self.WIDTH * (index + 1) / len(self.stripes)
                painter.setBrush(QBrush(QColor(stripeFill).lighter(150 if self.isSelected() else 125 if self.hovered else 100)))
                painter.drawRect(QRectF(left, 0, right - left, self.HEIGHT))
            painter.restore()
            if not self.isSelected(): pen.setColor(QColor(self.STRIPEBORDER))
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
        else:
            painter.setPen(pen)
            painter.setBrush(QBrush(fillColor))
        painter.drawRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), self.RADIUS, self.RADIUS)

        # title, details, and the label, dim at the right
        titleFont = QFont(painter.font()); titleFont.setPixelSize(_pglTextSize(13)); titleFont.setBold(True)
        detailFont = QFont(painter.font()); detailFont.setPixelSize(_pglTextSize(12)); detailFont.setBold(False)
        labelWidth = QFontMetrics(detailFont).horizontalAdvance(self.label)
        painter.setFont(titleFont); painter.setPen(QColor("#eaecef"))
        title = QFontMetrics(titleFont).elidedText(self.title, Qt.ElideRight, self.WIDTH - 28 - labelWidth - self.rightInset)
        painter.drawText(QRectF(12, 8, self.WIDTH - 24, 18), Qt.AlignLeft | Qt.AlignVCenter, title)
        painter.setFont(detailFont); painter.setPen(QColor("#b4b9c0"))
        detail = QFontMetrics(detailFont).elidedText(self.detail, Qt.ElideRight, self.WIDTH - 24 - self.rightInset)
        painter.drawText(QRectF(12, 29, self.WIDTH - 24, 17), Qt.AlignLeft | Qt.AlignVCenter, detail)
        painter.setPen(QColor(self.LABELCOLOR))
        painter.drawText(QRectF(12, 8, self.WIDTH - 24 - self.rightInset, 18), Qt.AlignRight | Qt.AlignVCenter, self.label)
        if self.dropTarget: self.paintDropTarget(painter)

    # =====================================================================
    def borderPen(self, border):
        """The box's outline: its border color (blue and thicker when selected), dotted when faded."""
        pen = QPen(QColor("#4a8cff") if self.isSelected() else QColor(border), 2.5 if self.isSelected() else 1.2)
        if self.faded: pen.setStyle(Qt.DotLine); pen.setWidthF(pen.widthF() + 0.6)
        return pen

    # =====================================================================
    def paintDropTarget(self, painter):
        """The highlighted border of a box something would drop on."""
        painter.setOpacity(1)
        painter.setPen(QPen(QColor("#4a8cff"), 3)); painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), self.RADIUS, self.RADIUS)

    # =====================================================================
    def hoverEnterEvent(self, event):
        self.hovered = True; self.update(); super().hoverEnterEvent(event)

    # =====================================================================
    def hoverLeaveEvent(self, event):
        self.hovered = False; self.update(); super().hoverLeaveEvent(event)


class _pglCheckpointBox(_pglBox):
    """A raw session (blue) or derived checkpoint (green); dashed, titled "In progress: <name>", if it was saved with actions
    waiting to run (a pipeline run part way: see pglActionRunner), and red if no run is at work on it any more (stopped: its
    run failed, was cancelled or was lost), so they wait until it is continued (Continue running) or run; then titled
    "Cancelled: <name>" or "Failed: <name>" if that is how the run that saved it ended. A configured checkpoint (Configure in
    Apply pipeline…, or session.configure() then saved: steps waiting, none run, and no run stopped on it) stays green, titled
    "Configure: <name>"; clicking it shows its steps in its History view, to change their settings, and Run… runs them.

    record is one entry of pglDatabase._readExperimentSessions (sessionID,
    origin, acquiredAt, createdAt, checkpointName, runs, pending, ...).
    stopped: whether its actions waiting to run have no run at work on them.
    ending: how the run that saved it ended ("cancelled", "failed"), or None.
    endedRun: that run's record (its error goes in the tooltip), or None.
    """
    RAWCOLORS = ("#27354a", "#4a6fa5")
    STOPPEDCOLORS = ("#3d2626", "#d0605a")
    # the mark at the left of the box for its latest QA flag (record["qa"]; cleared flags show none): each person's own colors
    # (Viewer settings: pglDatabaseViewerSettings), set as the viewer opens
    QA_COLORS = {}
    QA_WIDTH = 6
    # a folded corner at the bottom right of a checkpoint with notes that have text (record["notesWithText"]; a QA flag without a
    # comment has none): its size and color
    NOTE_CORNER, NOTE_COLOR = 12, "#c9ced6"
    # the QA mark and notes corner of a box without a QA flag or notes, drawn faintly, to show they can be clicked (a white tint)
    EMPTY_MARK_COLOR = (255, 255, 255, 50)

    # =====================================================================
    def __init__(self, record, stopped=False, ending=None, endedRun=None, working=False, configured=False):
        self.record = record
        self.sessionID = record["sessionID"]
        if record["origin"] == "raw": self.COLORS = self.RAWCOLORS
        self.faded = bool(record.get("deleted"))
        self.pending = bool(record.get("pending"))
        # configured (Configure in Apply pipeline…): its steps wait to be run, so it is not drawn as stopped (red)
        self.configured = self.pending and bool(configured) and not self.faded
        self.stopped = self.pending and bool(stopped) and not self.faded and not self.configured
        # a run is at work on it: its dashed outline moves, as the run's box's does (_pglSessionGraph.animateRuns)
        self.working = self.pending and bool(working) and not self.faded and not self.stopped
        if self.stopped: self.COLORS = self.STOPPEDCOLORS
        self.ending = ending if self.stopped else None
        title, detail = self.describe(record, self.ending, configured=self.configured)
        tooltip = self.tooltip(record)
        if self.configured: tooltip += "\nConfigured, not run yet: click it to see its steps in its History view and change their settings; Run… (there, or in its menu) runs them."
        if self.stopped and self.ending and endedRun is not None:
            error = (endedRun.get("error") or "").strip()
            tooltip += f"\nRun {endedRun['runID']} {self.ending}" + (f": {error.splitlines()[0]}" if error else "")
        if self.stopped: tooltip += "\nStopped: no run is at work on it. Right-click it to continue running it (or show the run that stopped); its History view edits the steps waiting."
        qa = record.get("qa")
        if qa and qa["state"] != "cleared":
            when = self.formatTime(qa["setAt"].astimezone()) if qa.get("setAt") is not None else "?"
            tooltip += "\n" + pglDatabase.QA_LABELS.get(qa["state"], f"QA {qa['state']}") + (f" — {qa['comment']}" if qa.get("comment") else "") + f" ({qa.get('setBy')}, {when})"
        notes = int(record.get("notesWithText") or 0)
        if notes: tooltip += f"\n{notes} note{'s' if notes != 1 else ''}: click the folded corner to see them"
        if record.get("metadataEdited"): tooltip += "\nIts metadata was edited: right-click it and choose Show metadata edits"
        super().__init__(self.sessionID, title, detail, str(self.sessionID), tooltip)
        # the tooltip over the box as a whole; over its QA mark and its notes corner, theirs (hoverMoveEvent)
        self.boxTooltip, self.region = tooltip, None

    # =====================================================================
    def qaColor(self):
        """The color of its QA mark, or None when it has none (no QA flag, or a state without a color, such as cleared)."""
        qa = self.record.get("qa")
        return self.QA_COLORS.get(qa["state"]) if qa else None

    # =====================================================================
    def regionAt(self, position):
        """What is under position (in the box's coordinates): "qa" over its left edge, where its QA mark is drawn, "notes" over its bottom
        right corner, where its notes corner is drawn (each a little larger than drawn, to be easy to point at, and there whether or
        not the box has a QA flag or notes), else None."""
        if position.x() <= self.QA_WIDTH + 4: return "qa"
        reach = self.NOTE_CORNER + 6
        if position.x() >= self.WIDTH - reach and position.y() >= self.HEIGHT - reach: return "notes"
        return None

    # =====================================================================
    def regionTooltip(self, region):
        """The tooltip over region: its QA flag, its latest note, or the box's own."""
        if region == "qa" and self.qaColor() is None:
            qa = self.record.get("qa")
            return ("No QA flags yet" if not qa else "Its QA flags were cleared") + "\nClick to see its QA, and to set a QA first pass, issue, complete or clear"
        if region == "qa":
            qa = self.record["qa"]
            when = self.formatTime(qa["setAt"].astimezone()) if qa.get("setAt") is not None else "?"
            return (pglDatabase.QA_LABELS.get(qa["state"], f"QA {qa['state']}") + (f": {qa['comment']}" if qa.get("comment") else "") + f"\nSet by {qa.get('setBy') or '?'}, {when}"
                    + "\nClick to see its QA flags or change them; they are among its notes too")
        if region == "notes" and not self.record.get("notesWithText"):
            lineage = int(self.record.get("lineageNotes") or 0)
            if lineage: return f"No notes on it; {lineage} in its lineage\nClick to see them (All notes)"
            return "Undelete the session to add a note" if self.record.get("deleted") else "No notes on it\nClick to add one"
        if region == "notes":
            note, count = self.record.get("latestNote"), int(self.record.get("notesWithText") or 0)
            if note is None: return f"{count} note{'s' if count != 1 else ''}\nClick to see them"
            when = self.formatTime(note["writtenAt"].astimezone()) if note.get("writtenAt") is not None else "?"
            text = note["text"] if len(note["text"]) <= 600 else note["text"][:600].rstrip() + "…"
            heading = ("Latest note" if count == 1 else f"Latest of {count} notes") + (f" ({pglDatabase.QA_LABELS.get(note['qa'], note['qa'])})" if note.get("qa") else "")
            return f"{heading}, by {note.get('writtenBy') or '?'}, {when}:\n{text}\n\nClick to see all its notes"
        return self.boxTooltip

    # =====================================================================
    def hoverMoveEvent(self, event):
        """Moving over the box: its QA mark and notes corner have tooltips of their own, shown at once when moving between them."""
        region = self.regionAt(event.pos())
        if region != self.region:
            self.region = region
            self.setToolTip(self.regionTooltip(region))
            from PySide6.QtWidgets import QToolTip
            if QToolTip.isVisible(): QToolTip.showText(event.screenPos(), self.toolTip())
        super().hoverMoveEvent(event)

    # =====================================================================
    def hoverLeaveEvent(self, event):
        if self.region is not None:
            self.region = None
            self.setToolTip(self.boxTooltip)
        super().hoverLeaveEvent(event)

    # =====================================================================
    def paint(self, painter, option, widget=None):
        """The box, with a mark at its left in the color of its latest QA flag, and a folded corner at its bottom right if it has notes
        with text; without them, each drawn faintly (they can be clicked to set its QA, or to see its lineage's notes or add one; a deleted
        session's corner only when its lineage has notes)."""
        super().paint(painter, option, widget)
        color = self.qaColor()
        notes = bool(self.record.get("notesWithText"))
        faint = QColor(*self.EMPTY_MARK_COLOR)
        outline = QPainterPath()
        outline.addRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), self.RADIUS, self.RADIUS)
        painter.save()
        painter.setClipPath(outline, Qt.IntersectClip)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(color) if color is not None else faint))
        painter.drawRect(QRectF(0, 0, self.QA_WIDTH, self.HEIGHT))
        if notes or not self.faded or self.record.get("lineageNotes"):
            corner = self.NOTE_CORNER
            painter.setBrush(QBrush(QColor(self.NOTE_COLOR) if notes else faint))
            painter.drawPolygon(QPolygonF([QPointF(self.WIDTH - corner, self.HEIGHT), QPointF(self.WIDTH, self.HEIGHT - corner), QPointF(self.WIDTH, self.HEIGHT)]))
        painter.restore()

    # =====================================================================
    def borderPen(self, border):
        """Dashed if actions wait to run in it (a checkpoint in progress), the dashes moving while a run is at work on it."""
        pen = super().borderPen(border)
        if self.pending and not self.faded:
            pen.setStyle(Qt.CustomDashLine)
            pen.setDashPattern([4.0, 3.0])
            pen.setWidthF(max(pen.widthF(), 1.8))
            if self.working: pen.setDashOffset(-_pglActionRunBox.phase)
        return pen

    # =====================================================================
    @classmethod
    def describe(cls, record, ending=None, configured=False):
        """The box's two lines of text (ending: how the run that saved it ended, for a checkpoint in progress no run is at work on;
        configured: its steps waiting were configured, not left by a run)."""
        runs = record["runs"]
        if runs: contents = f"{runs} run{'s' if runs != 1 else ''}"
        else: contents = ", ".join(name.upper() if name in ("mri", "meg", "eeg") else name for name in record["modalities"]) or "no runs"
        if record["origin"] == "raw":
            subjects = ", ".join(record["subjects"]) or "Unknown subject"
            # its name, when one was given it (raw sessions are saved without one: Edit metadata names them), else when it was acquired
            return record["checkpointName"] or cls.formatTime(record["acquiredAt"]), f"{subjects} · {contents}"
        created = record["createdAt"].astimezone() if record["createdAt"] is not None else None
        pending = record.get("pending")
        if pending:
            # as much of the name as fits after it (the box elides the rest)
            count, total = pending.get("count") or 0, pending.get("stepCount")
            if configured: return f"Configure: {record['checkpointName'] or 'checkpoint'}", f"{cls.formatTime(created)} · {count} step{'s' if count != 1 else ''} configured"
            word = {"cancelled": "Cancelled", "failed": "Failed"}.get(ending, "In progress")
            return f"{word}: {record['checkpointName'] or 'checkpoint'}", f"{cls.formatTime(created)} · {count}/{total} left" if total else f"{cls.formatTime(created)} · {count} left"
        return record["checkpointName"] or "Checkpoint", f"{cls.formatTime(created)} · {contents}"

    # =====================================================================
    @staticmethod
    def pendingText(pending):
        """e.g. "2 of 6 steps to run": what a checkpoint saved with actions waiting to run has left."""
        count, total = pending.get("count") or 0, pending.get("stepCount")
        return f"{count} of {total} steps to run" if total else f"{count} step{'s' if count != 1 else ''} to run"

    # =====================================================================
    @classmethod
    def tooltip(cls, record):
        kind = "Raw session" if record["origin"] == "raw" else f"Checkpoint derived from {record['parentID']}"
        lines = [f"{kind} {record['sessionID']}", "Subject: " + ", ".join(record["subjects"])]
        if record["checkpointName"]: lines.append(f"Name: {record['checkpointName']}")
        lines.append(f"Acquired: {cls.formatTime(record['acquiredAt'])}")
        if record["origin"] == "derived" and record["createdAt"] is not None: lines.append(f"Saved: {cls.formatTime(record['createdAt'].astimezone())}")
        pending = record.get("pending")
        if pending:
            source = f" of pipeline {pending['pipelineName']!r}" if pending.get("pipelineName") and pending["pipelineName"] != "Configured actions" else ""
            lines.append(f"In progress: {cls.pendingText(pending)}{source}, next {pending.get('next')}")
        if record.get("deleted"):
            lines[0] = "Deleted: " + lines[0][0].lower() + lines[0][1:]
            lines.append(cls.deletionText(record))
            lines.append("Double-click to undelete it")
        else:
            lines.append("Click for its details; double-click to show its runs")
        return "\n".join(lines)

    # =====================================================================
    @classmethod
    def deletionText(cls, record):
        """e.g. "Deleted by jlg, Dec 23, 2026  14:02" (who, if recorded)."""
        when = cls.formatTime(record["deletedAt"].astimezone()) if record.get("deletedAt") is not None else "at an unknown time"
        return f"Deleted by {record['deletedBy']}, {when}" if record.get("deletedBy") else f"Deleted {when}"


class _pglActionRunBox(_pglBox):
    """A pipeline running on a session (pglActionRunner), after its input session: a dashed outline that moves while it
    runs, titled e.g. "Running: GLM Single", with the step running and for how long; red if it failed or was lost. A
    cancelled run is not drawn: the checkpoint it saved last is titled "Cancelled: <name>" instead.

    record is one of pglActionRunner._readRuns's records, with readAt (time.monotonic() when it was read), so the
    times shown count on between reads.
    """
    ACTIVECOLORS = ("#2f3036", "#e0b050")
    FAILEDCOLORS = ("#3d2626", "#d0605a")
    CANCELLEDCOLORS = ("#2c2e33", "#8b9099")
    # preparing: a run being started here that is not recorded yet (the viewer's own record of it, until the run's is read: startRun)
    ACTIVE = ("preparing", "starting", "running", "cancelling", "silent")
    # the word a run's title starts with, for its condition (starting: recorded, its process being prepared and started)
    WORDS = {"preparing": "Preparing", "starting": "Preparing", "running": "Running", "silent": "Running", "cancelling": "Cancelling", "succeeded": "Done",
             "failed": "Failed", "cancelled": "Cancelled", "lost": "Lost"}
    # how far the outline's dashes have moved (in pen widths), shared by every running box (_pglSessionGraph.animateRuns)
    phase = 0.0

    # =====================================================================
    def __init__(self, record):
        super().__init__(("run", record["runID"]), "", "", "", "")
        # a run's box is not selected with the sessions: what is done with selected sessions does not apply to it
        self.setFlag(QGraphicsItem.ItemIsSelectable, False)
        self.setRecord(record)

    # =====================================================================
    def setRecord(self, record):
        """Show newer details of the run."""
        self.record, self.runID = record, record["runID"]
        condition = record["condition"]
        self.COLORS = self.ACTIVECOLORS if condition in self.ACTIVE else self.CANCELLEDCOLORS if condition == "cancelled" else self.FAILEDCOLORS
        # as much of the name as fits after it (the box elides the rest)
        self.title = f"{self.conditionWord(condition)}: {record['pipelineName']}"
        self.label = self.stepText(record) or condition
        self.detail = self.describe(record)
        self.setToolTip(self.tooltip(record))
        self.update()

    # =====================================================================
    @classmethod
    def conditionWord(cls, condition):
        """e.g. "Running": what a run's title starts with."""
        return cls.WORDS.get(condition, str(condition).capitalize())

    # =====================================================================
    @property
    def animating(self):
        return self.record["condition"] in ("preparing", "starting", "running", "cancelling")

    # =====================================================================
    @staticmethod
    def stepText(record):
        """e.g. "3/6": the step running (or where it stopped), of how many; "" before its first step."""
        if record["stepIndex"] is None or not record["stepCount"]: return ""
        return f"{record['stepIndex'] + 1}/{record['stepCount']}"

    # =====================================================================
    @staticmethod
    def since(record, key):
        """A duration from the record (runSeconds, stepSeconds, silenceSeconds), counted on since it was read while the run goes on."""
        seconds = record.get(key)
        if seconds is None: return None
        if record["condition"] in _pglActionRunBox.ACTIVE: seconds += time.monotonic() - record.get("readAt", time.monotonic())
        return seconds

    # =====================================================================
    @classmethod
    def describe(cls, record):
        """The box's detail line."""
        condition, duration = record["condition"], _pglActionBox.shortDuration
        step = record["stepName"]
        # preparing, starting: what is being done to start it, if anything is said (e.g. a computer prepared for its first run there)
        if condition in ("preparing", "starting"): return record.get("progressText") or "Preparing…"
        if condition == "running":
            if step is None: return f"{record['progressText'] or 'Running'} · {duration(cls.since(record, 'runSeconds'))}"
            return f"{step} · {duration(cls.since(record, 'stepSeconds'))}"
        if condition == "cancelling": return f"Cancelling… · {step or ''}".rstrip(" ·")
        if condition == "silent": return f"Not responding · last heard {duration(cls.since(record, 'silenceSeconds'))} ago"
        if condition == "cancelled": return f"Cancelled at {step}" if step else "Cancelled"
        if condition == "lost": return "Lost: its process ended"
        return f"Failed at {step}" if step else "Failed"

    # =====================================================================
    @staticmethod
    def runnerName(record):
        """The action runner a run runs on, by its name (as the run recorded it: pglActionRunner.runnerName, in its configuration;
        or, while being started here, startRun's); for a run that recorded none, its kind (This computer, Sherlock, or the computer)."""
        if record.get("runnerName"): return record["runnerName"]
        try: configuration = json.loads(record.get("configurationJSON") or "{}")
        except (TypeError, ValueError): configuration = {}
        if configuration.get("runnerName"): return configuration["runnerName"]
        kind = configuration.get("runner") or record.get("runner")
        return {"local": "This computer", "sherlock": "Sherlock"}.get(kind) or configuration.get("host") or kind or "this computer"

    # =====================================================================
    @classmethod
    def tooltip(cls, record):
        if record["runID"] < 0:
            # not recorded yet (see _pglDatabaseViewer.startRun)
            lines = [f"Pipeline {record['pipelineName']!r} on checkpoint {record['inputSessionID']}, on {record.get('runnerName') or 'this computer'}"]
            lines.append(f"Did not start: {record['error'].splitlines()[0]}" if record.get("error") else "Preparing to start it")
            lines.append("Click for its details")
            return "\n".join(lines)
        lines = [f"Run {record['runID']}: pipeline {record['pipelineName']!r} on checkpoint {record['inputSessionID']}",
                 f"Saves its result as checkpoint {record['checkpointName']!r}"]
        if record.get("resultSessionID") is not None:
            lines.append(f"Checkpoint {record['resultSessionID']} holds what is done" + (" so far" if record["condition"] in cls.ACTIVE else ", with the rest waiting to run"))
        if record["host"]: lines.append(f"Running on {cls.runnerName(record)} ({record['host']}, process {record['pid']})")
        if record["error"]: lines.append(record["error"].splitlines()[0])
        if record.get("note"): lines.append(record["note"].splitlines()[0])
        lines.append("Click for its details" + (" and Cancel run…" if record["condition"] in cls.ACTIVE else ""))
        return "\n".join(lines)

    # =====================================================================
    def borderPen(self, border):
        """Dashed: moving round the box while the run goes on (phase), still once it has ended."""
        pen = QPen(QColor(border), 1.8)
        pen.setStyle(Qt.CustomDashLine)
        pen.setDashPattern([4.0, 3.0])
        if self.animating: pen.setDashOffset(-_pglActionRunBox.phase)
        return pen

    # =====================================================================
    def paint(self, painter, option, widget=None):
        # the times count on between reads
        if self.record["condition"] in self.ACTIVE: self.detail = self.describe(self.record)
        super().paint(painter, option, widget)


class _pglOrphanBox(_pglBox):
    """An orphaned save (Show orphaned saves): one that reserved a checkpoint and uploaded into its folder, then never finished
    (pglDatabase._readOrphanedSaves). Drawn after the checkpoint it was saving from (a derived save), else as a row of its own;
    dashed, orange, titled e.g. "Orphaned: preprocessed". Clicking it shows its details (_pglOrphanView), with Clean up….

    record is one of pglDatabase._readOrphanedSaves's records.
    """
    COLORS = ("#33291f", "#d08a4a")
    KINDS = {"derived": "checkpoint", "raw_mri": "raw MRI session", "raw_behavior": "raw behavioral session", "raw_mne": "raw MEG/EEG session"}

    # =====================================================================
    def __init__(self, record):
        self.record, self.sessionID = record, record["sessionID"]
        super().__init__(("orphan", record["sessionID"]), self.title(record), self.describe(record), str(record["sessionID"]), self.tooltip(record))
        # not selected with the sessions: what is done with selected sessions does not apply to it
        self.setFlag(QGraphicsItem.ItemIsSelectable, False)

    # =====================================================================
    @classmethod
    def what(cls, record):
        """What it was saving: its checkpoint's name, else its kind (e.g. "raw MRI session")."""
        return record["origin"].get("checkpointName") or cls.KINDS.get(record["operation"], "checkpoint")

    # =====================================================================
    @classmethod
    def title(cls, record):
        return f"Orphaned: {cls.what(record)}"

    # =====================================================================
    @staticmethod
    def since(seconds):
        """e.g. "41 min 37 s", "2 h 55 min", "19 days"."""
        if seconds is not None and seconds >= 2 * 86400: return f"{seconds / 86400:.0f} days"
        return _pglActionBox.shortDuration(seconds)

    # =====================================================================
    @classmethod
    def stateText(cls, record):
        """e.g. "Silent 3 h 2 min", or "Stopped" (it stopped itself, or its cleanup was started)."""
        if record["state"] == "silent": return f"Silent {cls.since(record['silenceSeconds'])}"
        return "Stopped"

    # =====================================================================
    @staticmethod
    def usageText(record, *, files=True):
        """How much storage it uses (measured: viewer.measureOrphans), e.g. "251.8 MiB in 835 files", or files=False for its box,
        rounded to fit: "252 MiB"; "" until measured."""
        usage = record.get("usage")
        if not isinstance(usage, dict) or "bytes" not in usage: return ""
        size = pglDatabase._formatBytes(usage["bytes"])
        if files: return f"{size} in {usage['files']:,} file{'s' if usage['files'] != 1 else ''}"
        number, unit = size.split(" ")
        return size if unit == "B" or float(number.replace(",", "")) < 10 else f"{float(number.replace(',', '')):,.0f} {unit}"

    # =====================================================================
    @classmethod
    def describe(cls, record):
        who = record["origin"].get("username") or record["startedBy"]
        return " · ".join(part for part in (cls.stateText(record), cls.usageText(record, files=False), who) if part)

    # =====================================================================
    @classmethod
    def tooltip(cls, record):
        lines = [f"An unfinished save of checkpoint {record['sessionID']} ({cls.what(record)})"]
        if record["operation"] == "derived" and record["parentSessionID"] is not None: lines.append(f"Saving from checkpoint {record['parentSessionID']}")
        origin = record["origin"]
        if origin.get("host"): lines.append(f"Started by {origin.get('username') or record['startedBy']} on {origin['host']}" + (f" (run {origin['runID']})" if origin.get("runID") else ""))
        if record["state"] == "silent": lines.append(f"No word from it for {cls.since(record['silenceSeconds'])}: its process was stopped, or its computer lost power or its network")
        else: lines.append("It stopped before it finished" + (" (its cleanup was started)" if record.get("abandonedAt") else ""))
        if not origin: lines.append("Saved before saves recorded their experiment, so it shows with every experiment")
        if cls.usageText(record): lines.append(f"Uses {cls.usageText(record)} of storage")
        lines.append("Click for its details and Clean up…")
        return "\n".join(lines)

    # =====================================================================
    def borderPen(self, border):
        """Dashed, still (an upload that stopped)."""
        pen = super().borderPen(border)
        if not self.isSelected():
            pen.setStyle(Qt.CustomDashLine)
            pen.setDashPattern([3.0, 3.0])
            pen.setWidthF(1.8)
        return pen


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

        font = QFont(painter.font()); font.setPixelSize(_pglTextSize(13)); font.setBold(True)
        painter.setFont(font); painter.setPen(color)
        title = QFontMetrics(font).elidedText(self.title, Qt.ElideRight, self.WIDTH - 48)
        painter.drawText(QRectF(36, 0, self.WIDTH - 48, self.HEIGHT), Qt.AlignLeft | Qt.AlignVCenter, title)


class _pglScanBox(_pglBox):
    """One MRI scan of a loaded session.

    record is one entry of pglDatabaseViewer.scanRecords (scanIndex, name,
    fileName, series, acquiredAt, nVolumes, trSeconds, dims, runIndex: the
    run it is matched to, or None). zone is the time zone to show its
    acquisition time in (the runs'), else this computer's. role is
    "alignment" for the session's alignment scan (pglMRI.getAlignmentScan),
    "canonical" for the scan a canonical session's anatomy was made from
    (pglMRI.getCanonicalScan), else None: these are magenta (the alignment
    scan) and a lighter blue-violet (the canonical scan), and say so at the
    top right.
    """
    WIDTH = 330
    COLORS = ("#332b45", "#7a64a8")
    # each role's (fill, border) and label color
    ROLECOLORS = {"alignment": ("#4a2748", "#e07ad6", "#f4bdee"), "canonical": ("#343a66", "#a3acf2", "#c4caf8")}
    ROLETEXT = {"alignment": ("alignment scan", "The session's alignment scan (pglActionsMRI.mriSetAlignmentScan)"),
                "canonical": ("canonical", "The scan this canonical session's anatomy was reconstructed from (pglMRI.getCanonicalSession)")}

    # =====================================================================
    def __init__(self, record, zone=None, role=None):
        record = dict(record)
        if record["acquiredAt"] is not None: record["acquiredAt"] = record["acquiredAt"].astimezone(zone)
        self.record = record
        self.scanIndex = record["scanIndex"]
        parts = []
        if record["nVolumes"]: parts.append(f"{record['nVolumes']} volume{'s' if record['nVolumes'] != 1 else ''}")
        elif record["dims"]: parts.append("×".join(str(size) for size in record["dims"]))
        if record["trSeconds"]: parts.append(f"TR {record['trSeconds']:g} s")
        if record["acquiredAt"] is not None: parts.insert(0, f"{record['acquiredAt']:%H:%M}")
        detail = " · ".join(parts) or "MRI scan"
        lines = [f"MRI scan {self.scanIndex}: {record['name']}", detail]
        self.role = role
        label = f"scan {self.scanIndex}"
        if role is not None:
            fill, border, self.LABELCOLOR = self.ROLECOLORS[role]
            self.COLORS = (fill, border)
            label = f"{self.ROLETEXT[role][0]} {self.scanIndex}"
            lines.insert(1, self.ROLETEXT[role][1])
        if record["series"] is not None: lines.append(f"Series {record['series']}")
        if record["fileName"] != record["name"]: lines.append(f"File: {record['fileName']}")
        if record["acquiredAt"] is not None: lines.append(f"Acquired: {self.formatTime(record['acquiredAt'])}")
        lines.append(f"Matched to run {record['runIndex']}" if record["runIndex"] is not None else "Not matched to a run")
        lines.append("Double-click to view the images (with any other selected scans)")
        super().__init__(("scan", self.scanIndex), record["name"], detail, label, "\n".join(lines))


class _pglMenuBox(_pglBox):
    """A header button over a column that offers choices from a menu (e.g. All / Matched scans)."""
    HEIGHT = 34
    COLORS = ("#26282c", "#5a5f67")

    # =====================================================================
    def __init__(self, width, text, tooltip):
        self.WIDTH = width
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
        font = QFont(painter.font()); font.setPixelSize(_pglTextSize(13)); font.setBold(True)
        painter.setFont(font); painter.setPen(QColor("#eaecef"))
        painter.drawText(QRectF(14, 0, self.WIDTH - 40, self.HEIGHT), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        # a small down-pointing triangle at the right
        middle, right = self.HEIGHT / 2, self.WIDTH - 16
        painter.setPen(Qt.NoPen); painter.setBrush(QColor("#b4b9c0"))
        painter.drawPolygon(QPolygonF([QPointF(right - 5, middle - 2.5), QPointF(right + 5, middle - 2.5), QPointF(right, middle + 3.5)]))


class _pglPinnedBand(QGraphicsRectItem):
    """The band of background behind the items pinned to the top of a view (_pglPinnedTop): the boxes scrolling under it are
    hidden, and neither clicked nor hovered through it."""

    # =====================================================================
    def __init__(self, brush):
        super().__init__()
        self.setPen(QPen(Qt.NoPen))
        self.setBrush(brush)
        self.setAcceptHoverEvents(True)

    # =====================================================================
    def mousePressEvent(self, event):
        event.accept()


class _pglPinnedTop:
    """For a view of boxes that scroll (a QGraphicsView): items pinned to its top (pinTop), such as the box going back up, a
    column's dropdown, or Save and Revert, stay in view at the top while the boxes scroll beneath them, over a band of the
    background. The view calls initPinned() once, clearPinned() before clearing its scene, and contentBounds() to size it."""
    PINNEDZ = 50

    # =====================================================================
    def initPinned(self):
        # the items pinned, each with its place (y) at the top of the drawing; the band behind them, and its height
        self.pinned, self.pinnedBand, self.pinnedBottom = [], None, 0.0
        # the band's width (None: across the drawing), for items pinned over one column (a pipeline's steps)
        self.pinnedWidth = None
        self.verticalScrollBar().valueChanged.connect(self.placePinned)
        # what is drawn (e.g. ("runs", sessionID)), and where each drawing was last scrolled to (keepScroll)
        self.drawnWhat, self.scrollPlaces = None, {}

    # =====================================================================
    def keepScroll(self, what):
        """Before drawing what (e.g. ("sessions", database, experiment, subject), ("runs", sessionID)): note where the view is scrolled
        for the drawing it shows now, and return where it was last scrolled for what (restoreScroll goes back there), so new state of
        the same thing (or coming back to it) does not jump back to the top; None for what was not drawn before (or None)."""
        if self.drawnWhat is not None:
            self.scrollPlaces.pop(self.drawnWhat, None)
            self.scrollPlaces[self.drawnWhat] = (self.horizontalScrollBar().value(), self.verticalScrollBar().value())
            # the last few drawings
            for old in list(self.scrollPlaces)[:-50]: self.scrollPlaces.pop(old, None)
        self.drawnWhat = what
        return None if what is None else self.scrollPlaces.get(what)

    # =====================================================================
    def restoreScroll(self, place):
        """Scroll to place (keepScroll), or as near as the new drawing allows; again once the scroll bars have their new ranges."""
        if place is None: return
        def scroll():
            self.horizontalScrollBar().setValue(place[0]); self.verticalScrollBar().setValue(place[1])
        scroll()
        QTimer.singleShot(0, self, scroll)

    # =====================================================================
    def clearPinned(self):
        """Forget the items pinned (before the scene is cleared, which deletes them)."""
        self.pinned, self.pinnedBand, self.pinnedBottom, self.pinnedWidth = [], None, 0.0, None

    # =====================================================================
    def pinTop(self, items, gap=None):
        """Pin items, already in the scene at their places in the top rows, to the top of the view (gap: the background below
        the lowest, else the view's VGAP)."""
        items = [item for item in items if item is not None]
        if not items: return
        for item in items:
            self.pinned.append((item, item.pos().y()))
            item.setZValue(self.PINNEDZ + 1)
        bottom = max(item.pos().y() + item.boundingRect().height() for item in items) + (self.VGAP if gap is None else gap)
        self.pinnedBottom = max(self.pinnedBottom, bottom)
        if self.pinnedBand is None:
            self.pinnedBand = _pglPinnedBand(self.backgroundBrush())
            self.pinnedBand.setZValue(self.PINNEDZ)
            self.scene().addItem(self.pinnedBand)
        self.placePinned()

    # =====================================================================
    def placePinned(self, *_):
        """Put the pinned items at the top of the view as it is scrolled now, with the band behind them."""
        self.placePinnedAt(max(0.0, self.mapToScene(0, 0).y()))

    # =====================================================================
    def placePinnedAt(self, offset):
        if not self.pinned: return
        for item, y in self.pinned: item.setY(y + offset)
        width = self.pinnedWidth or max(self.scene().sceneRect().right(), self.mapToScene(self.viewport().rect().topRight()).x())
        self.pinnedBand.setRect(0, offset, width, self.pinnedBottom)
        # only once something has scrolled under it (at the top it would clip the first row's edge)
        self.pinnedBand.setVisible(offset > 0)

    # =====================================================================
    def contentBounds(self):
        """The drawing's bounds with the pinned items at their places at its top (not where scrolling has moved them), and without the band."""
        offset = self.pinned[0][0].pos().y() - self.pinned[0][1] if self.pinned else 0.0
        self.placePinnedAt(0.0)
        # without the band, which spans the scene, so would widen it each time: emptied while measured (itemsBoundingRect counts
        # hidden items too). Not by going through scene().items(): wrapping the plain items Python has let go of (the arrows,
        # frames) deletes them once the wrappers go
        band = self.pinnedBand
        if band is not None: band.setRect(QRectF())
        bounds = self.scene().itemsBoundingRect()
        self.placePinnedAt(offset)
        return bounds

    # =====================================================================
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.placePinned()


class _pglSessionGraph(_pglPinnedTop, QGraphicsView):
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
    sends runClicked with its index. A session with MRI scans shows them in
    a second column, headed by a menu choosing all scans, only those
    matched to runs, or the alignment scan (scanMode, one of scanModes(),
    the choices session.mri.print(show=...) takes); choosing sends scanModeChanged. Clicking a
    scan sends scanClicked with its index; double-clicking one sends
    scansActivated with it and any other selected scans. The up and down
    arrows move the selection to the previous or next scan, run or session,
    as clicking it would (stepSelection).
    """
    selectionChanged = Signal(list)
    sessionClicked = Signal(object)
    # a pipeline run's box clicked: its record (the right pane shows the summary of the checkpoint it saved last)
    actionRunClicked = Signal(object)
    sessionActivated = Signal(object)
    # a session's box right-clicked (or Control-clicked, or two-finger clicked): its record, and where to put its menu
    sessionMenuRequested = Signal(object, QPoint)
    # a click on a session box's notes corner (its notes, or a new one), or its QA mark (its QA): its record
    sessionNotesRequested = Signal(object)
    sessionQARequested = Signal(object)
    # a pipeline run's box (pglActionRunner) double-clicked, or right-clicked: its record (and where to put its menu)
    actionRunActivated = Signal(object)
    actionRunMenuRequested = Signal(object, QPoint)
    # an orphaned save's box clicked (or double-clicked), or right-clicked: its record (and where to put its menu)
    orphanClicked = Signal(object)
    orphanMenuRequested = Signal(object, QPoint)
    backRequested = Signal()
    runClicked = Signal(int)
    scanClicked = Signal(int)
    scansActivated = Signal(list)
    scanModeChanged = Signal(str)
    HGAP, VGAP, ROOTGAP, MARGIN = 44, 10, 12, 18
    # the boxes the up and down arrows step between, each kind among its own (stepSelection)
    STEP_KINDS = (_pglScanBox, _pglRunBox, _pglCheckpointBox)
    # how often a running run's outline moves (its times count on with it)
    RUN_ANIMATION_MS = 90

    # =====================================================================
    @staticmethod
    def scanModes():
        """The scans column's choices, (mode, header text): pglMRI.SCAN_SETS, the ones session.mri.print(show=...) takes."""
        from .pglMRI import pglMRI
        return pglMRI.SCAN_SETS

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
        # which scans the run view shows ("all" or "matched"), and what it last drew, to redraw on a change
        self.scanMode = "all"
        self.shownRuns = None
        # the sessions last drawn (setSessions), and the pipeline runs drawn after their input sessions (setActionRuns),
        # whose running boxes' outlines move (animateRuns)
        self.shownSessions, self.actionRuns = None, []
        # whether the runs have been read (until then no checkpoint is drawn as stopped)
        self.actionRunsRead = False
        # the orphaned saves to draw with the sessions shown: orphanProvider(records) gives them (Show orphaned saves), else none
        self.orphanProvider, self.orphans = None, []
        self.runAnimation = QTimer(self)
        self.runAnimation.setInterval(self.RUN_ANIMATION_MS)
        self.runAnimation.timeout.connect(self.animateRuns)
        # quiets selectionChanged while setSessions rebuilds the boxes; blocking all
        # scene signals instead would keep the scrollbars from following the scene size
        self.redrawing = False
        # the scans selected when the mouse was last pressed: the first click of a double-click may reduce the selection to one
        self.scansAtPress, self.lastPress = [], 0.0
        # the key of the box last clicked or stepped to, which the up and down arrows step from (stepSelection)
        self.stepFrom = None
        # a method rather than a lambda, so Qt drops the connection when the view is deleted
        self.scene().selectionChanged.connect(self.sceneSelectionChanged)
        # the top row of a session's runs (All sessions, and the scans column's menu) stays in view as they scroll
        self.initPinned()

    # =====================================================================
    def sceneSelectionChanged(self):
        if not self.redrawing: self.selectionChanged.emit(self.selectedKeys())

    # =====================================================================
    def selectedKeys(self):
        return sorted((box.key for box in self.scene().selectedItems() if isinstance(box, _pglBox)), key=str)

    # =====================================================================
    def selectedSessionIDs(self):
        return sorted(box.sessionID for box in self.scene().selectedItems() if isinstance(box, _pglCheckpointBox))

    # =====================================================================
    def selectedRunIndices(self):
        return sorted(box.runIndex for box in self.scene().selectedItems() if isinstance(box, _pglRunBox))

    # =====================================================================
    def selectedScanIndices(self):
        return sorted(box.scanIndex for box in self.scene().selectedItems() if isinstance(box, _pglScanBox))

    # =====================================================================
    def mousePressEvent(self, event):
        item = self.itemAt(event.position().toPoint())
        if event.button() == Qt.LeftButton and isinstance(item, _pglBackBox):
            self.backRequested.emit()
            return
        if event.button() == Qt.LeftButton and isinstance(item, _pglMenuBox):
            self.chooseScanMode(item)
            return
        # a session box's notes corner or QA mark: its notes or QA (leaving the selection as it is), once the click is over
        region = self.boxRegion(item, event)
        if event.button() == Qt.LeftButton and region is not None:
            record, signal = item.record, self.sessionNotesRequested if region == "notes" else self.sessionQARequested
            QTimer.singleShot(0, self, lambda: signal.emit(record))
            return
        # not on the second press of a double-click, by which time the first click has left one scan selected
        if event.timestamp() - self.lastPress > QApplication.doubleClickInterval(): self.scansAtPress = self.selectedScanIndices()
        self.lastPress = event.timestamp()
        super().mousePressEvent(event)
        box = self.itemAt(event.position().toPoint())
        if event.button() != Qt.LeftButton: return
        # the box the up and down arrows step from (stepSelection)
        if isinstance(box, self.STEP_KINDS): self.stepFrom = box.key
        if isinstance(box, _pglRunBox): self.runClicked.emit(box.runIndex)
        elif isinstance(box, _pglScanBox): self.scanClicked.emit(box.scanIndex)
        # a plain click selects a session and shows its details; Cmd-click adds to the selection
        elif isinstance(box, _pglCheckpointBox) and event.modifiers() == Qt.NoModifier: self.sessionClicked.emit(box.sessionID)
        elif isinstance(box, _pglActionRunBox) and event.modifiers() == Qt.NoModifier: self.actionRunClicked.emit(box.record)
        elif isinstance(box, _pglOrphanBox) and event.modifiers() == Qt.NoModifier: self.orphanClicked.emit(box.record)

    # =====================================================================
    def contextMenuEvent(self, event):
        """A right-click (Control-click, two-finger click) on a session's box: ask for its menu (sessionMenuRequested)."""
        box = self.itemAt(event.pos())
        if isinstance(box, _pglCheckpointBox):
            self.sessionMenuRequested.emit(box.record, event.globalPos())
            event.accept()
            return
        if isinstance(box, _pglActionRunBox):
            self.actionRunMenuRequested.emit(box.record, event.globalPos())
            event.accept()
            return
        if isinstance(box, _pglOrphanBox):
            self.orphanMenuRequested.emit(box.record, event.globalPos())
            event.accept()
            return
        super().contextMenuEvent(event)

    # =====================================================================
    def boxRegion(self, item, event):
        """What of item a mouse event is on: "notes" (a session box's notes corner), "qa" (its QA mark), else None."""
        return item.regionAt(item.mapFromScene(self.mapToScene(event.position().toPoint()))) if isinstance(item, _pglCheckpointBox) else None

    # =====================================================================
    def mouseDoubleClickEvent(self, event):
        box = self.itemAt(event.position().toPoint())
        # a double-click on the notes corner or QA mark shows them once (its first click did), and does not open the session
        if self.boxRegion(box, event) is not None: return
        if isinstance(box, _pglCheckpointBox): self.sessionActivated.emit(box.sessionID)
        elif isinstance(box, _pglActionRunBox): self.actionRunActivated.emit(box.record)
        elif isinstance(box, _pglOrphanBox): self.orphanClicked.emit(box.record)
        elif isinstance(box, _pglScanBox) and event.button() == Qt.LeftButton:
            # the double-clicked scan, with the others that were selected with it
            scans = self.scansAtPress if box.scanIndex in self.scansAtPress else [box.scanIndex]
            # the first click changed the selection (a plain click keeps only this scan, Cmd-click deselects it): select the scans opened again
            self.selectScans(scans)
            self.scansActivated.emit(list(scans))
        else: super().mouseDoubleClickEvent(event)

    # =====================================================================
    def keyPressEvent(self, event):
        """The up and down arrows move the selection to the previous or next box of its kind (scan, run or session: stepSelection)
        rather than scrolling; with nothing of those selected, they scroll as before."""
        step = {Qt.Key_Up: -1, Qt.Key_Down: 1}.get(event.key())
        if step is not None and not (event.modifiers() & ~Qt.KeypadModifier) and self.stepSelection(step):
            event.accept()
            return
        super().keyPressEvent(event)

    # =====================================================================
    def stepSelection(self, step):
        """Select the box of the same kind above (step -1) or below (step 1) the one last clicked (or stepped to), as clicking it
        would: the previous or next scan or run of a session, or the session in the row above or below (in the nearest column,
        so a checkpoint steps to the one beside it in that row). Scrolls it into view. False when no scan, run or session is selected."""
        selected = [box for box in self.scene().selectedItems() if isinstance(box, self.STEP_KINDS)]
        if not selected: return False
        current = self.boxes.get(self.stepFrom) if self.stepFrom is not None else None
        if current is None or current not in selected:
            # from the selected box furthest in that direction
            current = (max if step > 0 else min)(selected, key=lambda box: (box.pos().y(), box.pos().x()))
        kind = next(kind for kind in self.STEP_KINDS if isinstance(current, kind))
        here = current.pos()
        # the nearest row in that direction, then the nearest column in it
        candidates = [box for box in self.boxes.values() if isinstance(box, kind) and (box.pos().y() - here.y()) * step > 1]
        if not candidates: return True
        target = min(candidates, key=lambda box: (abs(box.pos().y() - here.y()), abs(box.pos().x() - here.x())))
        self.redrawing = True
        try:
            self.scene().clearSelection()
            target.setSelected(True)
        finally:
            self.redrawing = False
        self.stepFrom = target.key
        self.revealBox(target)
        self.selectionChanged.emit(self.selectedKeys())
        if isinstance(target, _pglScanBox): self.scanClicked.emit(target.scanIndex)
        elif isinstance(target, _pglRunBox): self.runClicked.emit(target.runIndex)
        else: self.sessionClicked.emit(target.sessionID)
        return True

    # =====================================================================
    def revealBox(self, box):
        """Scroll so box shows, below the items pinned to the top (pinTop), with a little room around it."""
        self.ensureVisible(box, 8, self.VGAP)
        top = self.mapFromScene(box.sceneBoundingRect().topLeft()).y()
        covered = self.pinnedBottom * self.transform().m22() + self.VGAP
        if top < covered:
            bar = self.verticalScrollBar()
            bar.setValue(bar.value() - int(covered - top))

    # =====================================================================
    def selectScans(self, scanIndices):
        """Select these scans and no others (other kinds of boxes keep their selection)."""
        self.redrawing = True
        try:
            for item in self.scene().items():
                if isinstance(item, _pglScanBox): item.setSelected(item.scanIndex in scanIndices)
        finally:
            self.redrawing = False
        self.selectionChanged.emit(self.selectedKeys())

    # =====================================================================
    def showMessage(self, text):
        """Clear the boxes and show text instead (e.g. "Loading sessions…")."""
        if text: self.keepScroll(None)
        self.clearPinned()
        self.scene().clear()
        self.boxes = {}
        self.runAnimation.stop()
        if text:
            item = QGraphicsSimpleTextItem(text)
            item.setBrush(QColor("#9aa0a6"))
            item.setPos(self.MARGIN, self.MARGIN)
            self.scene().addItem(item)
        self.fitScene()

    # =====================================================================
    def fitScene(self):
        """Scroll over the drawing plus a margin, keeping the origin at the top left."""
        bounds = self.contentBounds()
        self.scene().setSceneRect(QRectF(0, 0, bounds.right() + self.MARGIN, bounds.bottom() + self.MARGIN))
        self.placePinned()

    # =====================================================================
    def setSessions(self, records, what=None):
        """Draw records (from pglDatabase._readExperimentSessions), keeping the selection where possible, with the
        pipeline runs (setActionRuns) after their input sessions. what names them (e.g. ("sessions", database, experiment,
        subject)): drawn again, they stay scrolled where they were (keepScroll)."""
        scrollPlace = self.keepScroll(what)
        self.shownRuns = None
        self.shownSessions = records
        selected = set(self.selectedSessionIDs())
        self.redrawing = True
        try:
            # orphaned saves (Show orphaned saves): after the checkpoint each saves from, else rows of their own below the sessions
            self.orphans = list(self.orphanProvider(records)) if self.orphanProvider is not None else []
            self.showMessage("" if records or self.orphans else "No sessions")
            if not records and not self.orphans: return
            byID = {record["sessionID"]: record for record in records}
            children = {sessionID: [] for sessionID in byID}
            # a checkpoint whose parent is not shown starts its own row
            roots = []
            for record in records:
                if record["parentID"] in byID: children[record["parentID"]].append(record["sessionID"])
                else: roots.append(record["sessionID"])

            # pipeline runs come after the checkpoint they saved last (else their input session), as if derived from it
            runsByInput = {}
            for run in self.drawnRuns(byID):
                anchor = self.runAnchor(run, byID)
                if anchor is not None: runsByInput.setdefault(anchor, []).append(run)
            runRecords = {("run", run["runID"]): run for runs in runsByInput.values() for run in runs}
            orphansByParent, orphanRoots = {}, []
            for orphan in self.orphans:
                if orphan.get("parentSessionID") in byID: orphansByParent.setdefault(orphan["parentSessionID"], []).append(orphan)
                else: orphanRoots.append(orphan)
            orphanRecords = {("orphan", orphan["sessionID"]): orphan for orphan in self.orphans}

            # columns follow derivation; the first child stays on its parent's row
            positions = {}
            def place(sessionID, column, row, rootIndex):
                positions[sessionID] = (column, row, rootIndex)
                lastRow = row
                childKeys = sorted(children[sessionID]) + [("run", run["runID"]) for run in sorted(runsByInput.get(sessionID, []), key=lambda run: run["runID"])]
                childKeys += [("orphan", orphan["sessionID"]) for orphan in sorted(orphansByParent.get(sessionID, []), key=lambda orphan: orphan["sessionID"])]
                for index, childKey in enumerate(childKeys):
                    childRow = row if index == 0 else lastRow + 1
                    if childKey in runRecords or childKey in orphanRecords:
                        positions[childKey] = (column + 1, childRow, rootIndex)
                        lastRow = childRow
                    else:
                        lastRow = place(childKey, column + 1, childRow, rootIndex)
                return lastRow
            row = 0
            for rootIndex, rootID in enumerate(roots):
                row = place(rootID, 0, row, rootIndex) + 1
            for index, orphan in enumerate(sorted(orphanRoots, key=lambda orphan: orphan["sessionID"])):
                positions[("orphan", orphan["sessionID"])] = (0, row + index, len(roots))

            width, height = _pglCheckpointBox.WIDTH, _pglCheckpointBox.HEIGHT
            for key, (column, row, rootIndex) in positions.items():
                if key in orphanRecords: box = _pglOrphanBox(orphanRecords[key])
                elif key in runRecords: box = _pglActionRunBox(runRecords[key])
                else: box = _pglCheckpointBox(byID[key], stopped=self.isStopped(byID[key]), ending=self.endingOf(byID[key]), endedRun=self.endedRun(byID[key]), working=self.isWorkedOn(byID[key]),
                                                configured=self.isConfigured(byID[key]))
                box.setPos(self.MARGIN + column * (width + self.HGAP), self.MARGIN + row * (height + self.VGAP) + rootIndex * self.ROOTGAP)
                if key not in runRecords and key not in orphanRecords: box.setSelected(key in selected)
                self.scene().addItem(box)
                self.boxes[key] = box

            # arrows from each checkpoint to those derived from it, behind the boxes; dotted and paler to a deleted one,
            # dashed to a pipeline run (in its box's color)
            links = [(parentID, childID) for parentID, childIDs in children.items() for childID in childIDs]
            links += [(self.runAnchor(run, byID), key) for key, run in runRecords.items()]
            links += [(orphan["parentSessionID"], ("orphan", orphan["sessionID"])) for orphans in orphansByParent.values() for orphan in orphans]
            for parentID, childID in links:
                if childID in runRecords or childID in orphanRecords:
                    color = QColor(self.boxes[childID].COLORS[1])
                    pen = QPen(color, 1.4, Qt.DashLine)
                else:
                    deleted = bool(byID[childID].get("deleted"))
                    color = QColor("#8b9099") if not deleted else QColor("#5d6168")
                    pen = QPen(color, 1.4 if not deleted else 1.6, Qt.DotLine if deleted else Qt.SolidLine)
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
                head.setPen(QPen(Qt.NoPen)); head.setBrush(color); head.setZValue(-1)
                self.scene().addItem(head)
            self.fitScene()
            self.restoreScroll(scrollPlace)
            self.animateWhileRunning()
        finally:
            self.redrawing = False
        self.selectionChanged.emit(self.selectedKeys())

    # =====================================================================
    def redrawOrphans(self):
        """Draw the sessions again with the orphaned saves as they are now (orphanProvider), if the sessions are drawn."""
        if self.shownRuns is None and self.shownSessions is not None: self.setSessions(self.shownSessions, what=self.drawnWhat)

    # =====================================================================
    def setActionRuns(self, runs):
        """The pipeline runs to draw after their input sessions (pglActionRunner._readRuns records): redrawn if they come
        or go (or move), else their boxes show the newer details."""
        drawn = {key: box for key, box in self.boxes.items() if isinstance(box, _pglActionRunBox)}
        self.actionRuns, self.actionRunsRead = list(runs), True
        if self.shownRuns is not None or self.shownSessions is None: return
        byID = {record["sessionID"]: record for record in self.shownSessions}
        wanted = {("run", run["runID"]): run for run in self.drawnRuns(byID) if self.runAnchor(run, byID) is not None}
        # a box's colors, and its arrow's, follow its condition: a change of condition redraws too, as does a move to a newer checkpoint,
        # and a checkpoint with actions waiting that a run starts or stops working on (red when stopped)
        stoppedChanged = any((box.stopped or box.configured, box.ending) != (self.isStopped(box.record), self.endingOf(box.record) if self.isStopped(box.record) else None)
                             for box in self.boxes.values() if isinstance(box, _pglCheckpointBox))
        if stoppedChanged or set(wanted) != set(drawn) or any((self.runAnchor(drawn[key].record, byID), drawn[key].record["condition"]) != (self.runAnchor(run, byID), run["condition"]) for key, run in wanted.items()):
            self.setSessions(self.shownSessions, what=self.drawnWhat)
            return
        for key, run in wanted.items(): drawn[key].setRecord(run)
        for box in self.boxes.values():
            if isinstance(box, _pglCheckpointBox): box.working = box.pending and not box.faded and not box.stopped and self.isWorkedOn(box.record)
        self.animateWhileRunning()

    # =====================================================================
    def workedOn(self):
        """The checkpoints runs are at work on (not ended or lost): saving into them (their result so far), or running the steps waiting
        on them (resumed: their input)."""
        sessionIDs = set()
        for run in self.actionRuns:
            if run["condition"] not in _pglActionRunBox.ACTIVE: continue
            if run.get("resultSessionID") is not None: sessionIDs.add(run["resultSessionID"])
            if self.resumed(run): sessionIDs.add(run["inputSessionID"])
        return sessionIDs

    # =====================================================================
    def drawnRuns(self, byID):
        """The runs drawn as boxes (byID: the sessions shown, by sessionID): those at work, and those that failed (or were lost), so
        that what made them fail can be read in their details, until dismissed (Dismiss this message; the checkpoint it left
        with steps waiting still says "Failed: <name>" then, see endedRun, and its menu brings them back: restoreActionRun). Not those cancelled
        (the checkpoint a cancelled run saved last says so instead), nor those that failed on a checkpoint no longer there
        (continued, so replaced, or deleted). A checkpoint a failed run left with steps waiting says so too (red, "Failed: <name>"),
        and Continue running goes on from it."""
        def drawn(run):
            # dismissed (Dismiss this message): read only so that the checkpoint it left says how it ended (endedRun)
            if run.get("dismissed") or run["condition"] == "cancelled": return False
            if run["condition"] not in ("failed", "lost"): return True
            home = run.get("resultSessionID") if run.get("resultSessionID") is not None else (run["inputSessionID"] if self.resumed(run) else None)
            return home is None or (home in byID and not byID[home].get("deleted"))
        return [run for run in self.actionRuns if drawn(run)]

    # =====================================================================
    def endingOf(self, record):
        """How the newest run that ended on a checkpoint (endedRun) ended: "cancelled", "failed" (or lost), or None."""
        run = self.endedRun(record)
        if run is None: return None
        return "cancelled" if run["condition"] == "cancelled" else "failed"

    # =====================================================================
    def endedRun(self, record):
        """The newest run that ended on a checkpoint (that saved it last, or ran the steps waiting on it without saving another):
        cancelled, failed or lost; None if there is none (or it was removed)."""
        sessionID, newest = record["sessionID"], None
        for run in self.actionRuns:
            if run["condition"] not in ("cancelled", "failed", "lost"): continue
            if run.get("resultSessionID") == sessionID or (run.get("resultSessionID") is None and run["inputSessionID"] == sessionID and _pglSessionGraph.resumed(run)):
                if newest is None or run["runID"] > newest["runID"]: newest = run
        return newest

    # =====================================================================
    @staticmethod
    def resumed(run):
        """Whether a run runs the steps waiting on its input (resume) rather than a pipeline."""
        try: return bool(json.loads(run.get("configurationJSON") or "{}").get("resume"))
        except (TypeError, ValueError): return False

    # =====================================================================
    def isStopped(self, record):
        """Whether a checkpoint's actions waiting to run have no run at work on them (once the runs are read)."""
        return bool(record.get("pending")) and not record.get("deleted") and self.actionRunsRead and record["sessionID"] not in self.workedOn()

    # =====================================================================
    def isConfigured(self, record):
        """Whether a checkpoint's steps waiting were configured rather than left by a run (Configure in Apply pipeline…, or session.configure()
        then saved): none of them has run, no run is at work on them, and no run stopped on it."""
        pending = record.get("pending") or {}
        return bool(pending) and pending.get("count") == pending.get("stepCount") and self.isStopped(record) and self.endedRun(record) is None

    # =====================================================================
    def isWorkedOn(self, record):
        """Whether a run is at work on a checkpoint's actions waiting to run (once the runs are read): its outline moves."""
        return bool(record.get("pending")) and not record.get("deleted") and self.actionRunsRead and record["sessionID"] in self.workedOn()

    # =====================================================================
    @staticmethod
    def runAnchor(run, byID):
        """The shown session a run's box comes after: the checkpoint it saved last (pglActionRunner saves one after each step), else
        its input session; None if neither is shown."""
        if run.get("resultSessionID") in byID: return run["resultSessionID"]
        return run["inputSessionID"] if run["inputSessionID"] in byID else None

    # =====================================================================
    def animateWhileRunning(self):
        """Move the outlines of running runs' boxes, and of the checkpoints they are at work on (only while there are some)."""
        running = any((isinstance(box, _pglActionRunBox) and box.animating) or (isinstance(box, _pglCheckpointBox) and box.working) for box in self.boxes.values())
        if running and not self.runAnimation.isActive(): self.runAnimation.start()
        elif not running: self.runAnimation.stop()

    # =====================================================================
    def animateRuns(self):
        """One step of the running boxes' moving outlines (and their times), and of the checkpoints runs are at work on."""
        _pglActionRunBox.phase = (_pglActionRunBox.phase + 0.35) % 7.0
        for box in self.boxes.values():
            if (isinstance(box, _pglActionRunBox) and box.animating) or (isinstance(box, _pglCheckpointBox) and box.working): box.update()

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
    def chooseScanMode(self, header):
        """Offer all or matched scans, or the alignment scan when the session has one, from a menu under the scans column header."""
        menu = QMenu(self)
        scans = (self.shownRuns or (None, None))[1] or {}
        for mode, text in self.scanModes():
            if mode == "alignmentScan" and scans.get("alignmentScan") is None and self.scanMode != "alignmentScan": continue
            action = menu.addAction(text)
            action.setCheckable(True); action.setChecked(mode == self.scanMode)
            action.setData(mode)
        corner = self.mapToGlobal(self.mapFromScene(header.mapToScene(QPointF(0, header.HEIGHT + 2))))
        chosen = menu.exec(corner)
        if chosen is None or chosen.data() == self.scanMode: return
        self.scanMode = chosen.data()
        if self.shownRuns is not None: self.setRuns(*self.shownRuns, what=self.drawnWhat)
        self.scanModeChanged.emit(self.scanMode)

    # =====================================================================
    @staticmethod
    def scanRows(nRuns, scans, matches, mode, alignmentScan=None):
        """Lay out runs and scans in rows: a list of (runIndex or None, scanIndex or None, linked).

        A matched run and scan share a row (linked). When matches keep both in
        order, unmatched runs and scans fill rows between them in acquisition
        order; otherwise each column simply lists its own (and the links are
        drawn across rows). mode "matched" leaves out unmatched scans; mode
        "alignmentScan" shows only the alignment scan (alignmentScan, or none).
        """
        pairs = sorted(matches)
        scanIndices = [scan["scanIndex"] for scan in scans]
        if mode == "matched": scanIndices = [index for index in scanIndices if any(index == scan for scan, _ in pairs)]
        if mode == "alignmentScan":
            scanIndices = [index for index in scanIndices if index == alignmentScan]
            pairs = [pair for pair in pairs if pair[0] == alignmentScan]
        runsInOrder = [run for _, run in pairs]
        oneToOne = len(set(runsInOrder)) == len(runsInOrder) and len({scan for scan, _ in pairs}) == len(pairs)
        if not pairs or not oneToOne or runsInOrder != sorted(runsInOrder):
            count = max(nRuns, len(scanIndices))
            return [(row if row < nRuns else None, scanIndices[row] if row < len(scanIndices) else None, False) for row in range(count)]

        rows, nextRun, nextScan = [], 0, 0
        def fill(runs, scansBefore):
            for row in range(max(len(runs), len(scansBefore))):
                rows.append((runs[row] if row < len(runs) else None, scansBefore[row] if row < len(scansBefore) else None, False))
        for scanIndex, runIndex in pairs:
            fill(list(range(nextRun, runIndex)), [index for index in scanIndices if nextScan <= index < scanIndex])
            rows.append((runIndex, scanIndex, True))
            nextRun, nextScan = runIndex + 1, scanIndex + 1
        fill(list(range(nextRun, nRuns)), [index for index in scanIndices if index >= nextScan])
        return rows

    # =====================================================================
    def setRuns(self, records, scans=None, what=None):
        """Draw the runs of one session (from pglDatabaseViewer.runRecord), one per row.

        scans (from pglDatabaseViewer.scanColumn) adds a column of the session's
        MRI scans: None for a session without scans; {"state": "loading"} while
        they are read; else {"state": "done", "scans": [...], "matches":
        [(scanIndex, runIndex)], "note": text to show instead, or "",
        "alignmentScan": the alignment scan's index or None, "canonicalScan":
        the scan a canonical session's anatomy was made from or None,
        "alignmentKnown": whether both have been read}.
        Matched runs and scans share a row inside a frame, with a two-headed
        arrow between them. what names them (e.g. ("runs", sessionID)): drawn
        again, they stay scrolled where they were (keepScroll).
        """
        place = self.keepScroll(what)
        self.shownRuns = (records, scans)
        self.redrawing = True
        try:
            self.showMessage("")
            back = _pglBackBox()
            back.setPos(self.MARGIN, self.MARGIN)
            self.scene().addItem(back)
            top = self.MARGIN + back.HEIGHT + self.VGAP
            header = None
            runWidth, scanWidth, height = _pglRunBox.WIDTH, _pglScanBox.WIDTH, _pglRunBox.HEIGHT
            scanLeft = self.MARGIN + runWidth + self.HGAP
            # matched rows are framed, so leave room between rows for the frames
            gap = self.VGAP + (6 if scans is not None else 0)

            if scans is not None:
                header = _pglMenuBox(scanWidth, dict(self.scanModes())[self.scanMode], "Show all of the session's MRI scans, only those matched to runs, or its alignment scan (pglActionsMRI.mriSetAlignmentScan)")
                header.setPos(scanLeft, self.MARGIN)
                self.scene().addItem(header)
            # the top row stays in view as the runs and scans scroll
            self.pinTop([back, header], gap=self.VGAP - 2)

            if scans is None or scans["state"] != "done" or scans["note"]:
                rows = [(row, None, False) for row in range(len(records))]
                if scans is not None:
                    note = QGraphicsSimpleTextItem("Loading scans…" if scans["state"] != "done" else scans["note"])
                    note.setBrush(QColor("#9aa0a6"))
                    note.setPos(scanLeft + 4, top + 4)
                    self.scene().addItem(note)
            else:
                rows = self.scanRows(len(records), scans["scans"], scans["matches"], self.scanMode, scans.get("alignmentScan"))
                missing = None
                if self.scanMode == "matched" and not scans["matches"]: missing = "No scans are matched to runs"
                elif self.scanMode == "alignmentScan" and scans.get("alignmentScan") is None:
                    missing = "Finding the alignment scan…" if not scans.get("alignmentKnown") else "This session has no alignment scan"
                if missing:
                    note = QGraphicsSimpleTextItem(missing)
                    note.setBrush(QColor("#9aa0a6"))
                    note.setPos(scanLeft + 4, top + 4)
                    self.scene().addItem(note)

            if not records:
                note = QGraphicsSimpleTextItem("This session has no behavioral runs")
                note.setBrush(QColor("#9aa0a6"))
                note.setPos(self.MARGIN, top + 4)
                self.scene().addItem(note)

            scanByIndex = {scan["scanIndex"]: scan for scan in (scans or {}).get("scans", [])}
            # scan times show in the runs' time zone (the rig's), so they line up with the runs' start times
            zone = next((record["startDateTime"].tzinfo for record in records if record["startDateTime"] is not None), None)
            for row, (runIndex, scanIndex, linked) in enumerate(rows):
                y = top + row * (height + gap)
                if runIndex is not None and runIndex < len(records):
                    box = _pglRunBox(records[runIndex])
                    box.setPos(self.MARGIN, y)
                    self.scene().addItem(box)
                    self.boxes[box.runIndex] = box
                if scanIndex is not None:
                    # the canonical scan is named so even when it is also the alignment scan
                    role = "canonical" if scanIndex == scans.get("canonicalScan") else "alignment" if scanIndex == scans.get("alignmentScan") else None
                    box = _pglScanBox(scanByIndex[scanIndex], zone, role)
                    box.setPos(scanLeft, y)
                    self.scene().addItem(box)
                    self.boxes[box.key] = box
                if linked: self.drawLink(QRectF(self.MARGIN, y, scanLeft + scanWidth - self.MARGIN, height), self.MARGIN + runWidth, scanLeft)

            # matches that could not share a row: a curved two-headed arrow between the boxes
            if scans is not None and scans["state"] == "done" and not any(linked for _, _, linked in rows):
                for scanIndex, runIndex in scans["matches"]:
                    run, scan = self.boxes.get(runIndex), self.boxes.get(("scan", scanIndex))
                    if run is not None and scan is not None: self.drawCurvedLink(run, scan)
            self.fitScene()
            self.restoreScroll(place)
        finally:
            self.redrawing = False
        self.selectionChanged.emit(self.selectedKeys())

    # =====================================================================
    def drawLink(self, rect, runRight, scanLeft):
        """A matched run and scan on one row: a soft frame around both, and a two-headed arrow between them."""
        frame = QGraphicsPathItem()
        path = QPainterPath()
        path.addRoundedRect(rect.adjusted(-5, -5, 5, 5), 14, 14)
        frame.setPath(path)
        frame.setPen(QPen(QColor(122, 150, 214, 150), 1.2))
        frame.setBrush(QColor(90, 120, 190, 38))
        frame.setZValue(-2)
        self.scene().addItem(frame)
        middle = rect.center().y()
        self.drawArrow(QPointF(runRight + 5, middle), QPointF(scanLeft - 5, middle))

    # =====================================================================
    def drawCurvedLink(self, run, scan):
        """A matched run and scan on different rows: a curved two-headed arrow from one to the other."""
        start = QPointF(run.pos().x() + run.WIDTH + 4, run.pos().y() + run.HEIGHT / 2)
        end = QPointF(scan.pos().x() - 4, scan.pos().y() + scan.HEIGHT / 2)
        self.drawArrow(start, end, curved=True)

    # =====================================================================
    def drawArrow(self, start, end, *, curved=False):
        """A two-headed arrow from start to end (left to right), straight or as a gentle S curve."""
        color = QColor("#8fb0f0")
        path = QPainterPath(QPointF(start.x() + 6, start.y()))
        if curved:
            middle = (start.x() + end.x()) / 2
            path.cubicTo(QPointF(middle, start.y()), QPointF(middle, end.y()), QPointF(end.x() - 6, end.y()))
        else:
            path.lineTo(end.x() - 6, end.y())
        line = QGraphicsPathItem(path)
        line.setPen(QPen(color, 1.6, Qt.SolidLine, Qt.RoundCap))
        line.setZValue(-1)
        self.scene().addItem(line)
        for tip, direction in ((start, -1), (end, 1)):
            back = tip.x() - direction * 7
            head = QGraphicsPolygonItem(QPolygonF([tip, QPointF(back, tip.y() - 4), QPointF(back, tip.y() + 4)]))
            head.setPen(QPen(Qt.NoPen)); head.setBrush(color); head.setZValue(-1)
            self.scene().addItem(head)


###########################################################################
# History graph: a box per action, in the order run, with its products beside it
###########################################################################
class _pglActionBox(_pglBox):
    """One action of a session's history, in its action collection's color (pglActionCollection.color; red if it did not succeed).

    record is one entry of pglDatabaseViewer.historyEntries (index, name,
    succeeded, status, runAt, duration, color, tooltip, products, logs).
    """
    WIDTH = 280
    COLORS = ("#27354a", "#4a6fa5")
    FAILEDCOLORS = ("#3d2626", "#b5534f")

    # =====================================================================
    def __init__(self, record):
        self.record = record
        self.actionIndex = record["index"]
        self.COLORS = self.FAILEDCOLORS if not record["succeeded"] else self.tinted(record.get("color")) or self.COLORS
        parts = [self.formatTime(record["runAt"]), self.shortDuration(record["duration"])]
        if not record["succeeded"]: parts.insert(0, record["status"])
        super().__init__(("action", self.actionIndex), record["name"], " · ".join(part for part in parts if part), f"#{self.actionIndex}", record["tooltip"])

    # =====================================================================
    @staticmethod
    def shortDuration(seconds):
        """e.g. "275 ms", "12.3 s", "41 min 37 s", "2 h 55 min" (None: "")."""
        if seconds is None: return ""
        if seconds < 1: return f"{seconds * 1000:.0f} ms"
        if seconds < 60: return f"{seconds:.1f} s"
        minutes, secs = divmod(round(seconds), 60)
        if minutes < 60: return f"{minutes} min {secs} s"
        hours, minutes = divmod(minutes, 60)
        return f"{hours} h {minutes} min"


class _pglPendingActionBox(_pglBox):
    """An action waiting to run in a checkpoint saved part way (a pipeline run that stopped, see pglActionRunner): dashed, in its
    action collection's color, after the actions that ran.

    record is one entry of pglDatabaseViewer.historyEntries with pending (step, name, detail, color, tooltip).
    """
    WIDTH = 280
    COLORS = ("#26282c", "#7d838c")

    # =====================================================================
    def __init__(self, record):
        self.record, self.step = record, record["index"]
        self.COLORS = self.tinted(record.get("color")) or self.COLORS
        super().__init__(("pending", self.step), record["name"], record["detail"], f"step {self.step + 1}", record["tooltip"])

    # =====================================================================
    def borderPen(self, border):
        pen = super().borderPen(border)
        pen.setStyle(Qt.CustomDashLine)
        pen.setDashPattern([4.0, 3.0])
        return pen


class _pglProductBox(_pglBox):
    """A product an action made (purple; dotted if it was not committed), titled by what it holds (its label, e.g. "Brain mask
    (automask)", see pglDerivedProduct.describeRecord), with what it holds below (e.g. "12 scans · 13 figures").

    record is one of its action's products in pglDatabaseViewer.historyEntries
    (productID, name, label, kind, committed, notebook, detail, tooltip, ...).
    """
    WIDTH = 250
    COLORS = ("#332b45", "#7a64a8")

    # =====================================================================
    def __init__(self, record, actionIndex):
        self.record, self.actionIndex = record, actionIndex
        self.faded = not record["committed"]
        super().__init__(("product", actionIndex, record["productID"]), record.get("label") or record["name"], record["detail"], "", record["tooltip"])


class _pglLogsBox(_pglBox):
    """The logs an action saved: its output and that of the commands it ran (gray)."""
    WIDTH = 250
    COLORS = ("#2b2d31", "#5a5f67")

    # =====================================================================
    def __init__(self, count, actionIndex):
        self.actionIndex = actionIndex
        super().__init__(("logs", actionIndex), "Logs", f"{count} saved log{'s' if count != 1 else ''} (stdout, stderr)", "",
                         f"The output #{actionIndex} saved (its own, and that of any commands it ran)\nClick for its action's details; double-click to show the logs")


class _pglHistoryGraph(_pglPinnedTop, QGraphicsView):
    """A session's history: its actions top to bottom in the order they ran,
    with arrows down from each to the next, and the products each made (and
    its command logs) in boxes to its right.

    Double-clicking an action sends actionActivated with its history index,
    a product productActivated with (index, productID), and the logs
    logsActivated with the index. Hovering a box shows its details, and
    clicking it sends boxClicked with its key (("action", index), ("product",
    index, productID) or ("logs", index)).

    A checkpoint with actions waiting to run (a pipeline run part way) shows
    them after those that ran, with Save and Revert above them all (setHistory
    with edits), which send buttonPressed("save") and buttonPressed("revert").
    Double-clicking one sends pendingActivated with its step, to change its
    settings, and a right-click pendingMenuRequested(step, where).
    """
    boxClicked = Signal(object)
    actionActivated = Signal(int)
    productActivated = Signal(int, str)
    logsActivated = Signal(int)
    pendingActivated = Signal(int)
    pendingMenuRequested = Signal(int, QPoint)
    buttonPressed = Signal(str)
    HGAP, VGAP, STEP, MARGIN = 40, 8, 26, 18

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setBackgroundBrush(QColor("#1e1f22"))
        # Save and Revert, and a list's back box, heading and dropdown, stay in view as the boxes scroll (pinTop)
        self.initPinned()

    # =====================================================================
    def mousePressEvent(self, event):
        item = self.itemAt(event.position().toPoint())
        if event.button() == Qt.LeftButton and isinstance(item, _pglButtonBox):
            if item.enabled: self.buttonPressed.emit(item.action)
            return
        super().mousePressEvent(event)
        box = self.itemAt(event.position().toPoint())
        if event.button() == Qt.LeftButton and isinstance(box, (_pglActionBox, _pglPendingActionBox, _pglProductBox, _pglLogsBox)): self.boxClicked.emit(box.key)

    # =====================================================================
    def contextMenuEvent(self, event):
        """A right-click (Control-click, two-finger click) on an action waiting to run: ask for its menu (pendingMenuRequested)."""
        box = self.itemAt(event.pos())
        if isinstance(box, _pglPendingActionBox):
            box.scene().clearSelection(); box.setSelected(True)
            self.pendingMenuRequested.emit(box.step, event.globalPos())
            event.accept()
            return
        super().contextMenuEvent(event)

    # =====================================================================
    def mouseDoubleClickEvent(self, event):
        box = self.itemAt(event.position().toPoint())
        if event.button() != Qt.LeftButton or not isinstance(box, _pglBox):
            super().mouseDoubleClickEvent(event)
            return
        if isinstance(box, _pglActionBox): self.actionActivated.emit(box.actionIndex)
        elif isinstance(box, _pglPendingActionBox): self.pendingActivated.emit(box.step)
        elif isinstance(box, _pglProductBox): self.productActivated.emit(box.actionIndex, box.record["productID"])
        elif isinstance(box, _pglLogsBox): self.logsActivated.emit(box.actionIndex)

    # =====================================================================
    def showMessage(self, text):
        """Clear the boxes and show text instead (e.g. "Loading the history…")."""
        if text: self.keepScroll(None)
        self.clearPinned()
        self.scene().clear()
        if text:
            item = QGraphicsSimpleTextItem(text)
            item.setBrush(QColor("#9aa0a6"))
            item.setPos(self.MARGIN, self.MARGIN)
            self.scene().addItem(item)
        self.fitScene()

    # =====================================================================
    def fitScene(self):
        """Scroll over the drawing plus a margin, keeping the origin at the top left."""
        bounds = self.contentBounds()
        self.scene().setSceneRect(QRectF(0, 0, bounds.right() + self.MARGIN, bounds.bottom() + self.MARGIN))
        self.placePinned()

    # =====================================================================
    def addArrow(self, points, color, width=1.4, parent=None):
        """A line through points (behind the boxes) with an arrowhead at the last, pointing along the last segment; in parent's
        coordinates, as its child, if given (e.g. a pipeline's steps column)."""
        path = QPainterPath(points[0])
        for point in points[1:-1]: path.lineTo(point)
        tip, before = points[-1], points[-2]
        # stop the line short of the tip, so the arrowhead ends it
        dx, dy = tip.x() - before.x(), tip.y() - before.y()
        length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        ux, uy = dx / length, dy / length
        path.lineTo(tip.x() - 6 * ux, tip.y() - 6 * uy)
        line = QGraphicsPathItem(path)
        line.setPen(QPen(color, width)); line.setZValue(-1)
        if parent is not None: line.setParentItem(parent)
        else: self.scene().addItem(line)
        back = QPointF(tip.x() - 7 * ux, tip.y() - 7 * uy)
        head = QGraphicsPolygonItem(QPolygonF([tip, QPointF(back.x() - 4 * uy, back.y() + 4 * ux), QPointF(back.x() + 4 * uy, back.y() - 4 * ux)]))
        head.setPen(QPen(Qt.NoPen)); head.setBrush(color); head.setZValue(-1)
        if parent is not None: head.setParentItem(parent)
        else: self.scene().addItem(head)

    # =====================================================================
    def setHistory(self, entries, edits=None, selected=None, what=None):
        """Draw entries (pglDatabaseViewer.historyEntries). edits, for a checkpoint with actions waiting to run: Save and Revert above
        them, as for a pipeline: (changed: whether they were changed here, enabled: whether they can be changed, tooltip when not).
        selected: the key of a box to select (e.g. ("pending", step)). what names them (e.g. ("history", sessionID)): drawn again,
        they stay scrolled where they were (keepScroll)."""
        place = self.keepScroll(what) if entries else None
        self.showMessage("" if entries else "This session has no history.")
        if not entries: return
        height = _pglBox.HEIGHT
        left, right = self.MARGIN, self.MARGIN + _pglActionBox.WIDTH + self.HGAP
        y, previous = self.MARGIN, None
        if edits is not None:
            changed, enabled, why = edits[:3]
            # Run…: the steps waiting run (as Continue running… in the checkpoint's menu), when no run is at work on it
            runnable = edits[3] if len(edits) > 3 else None
            what, count = "the steps waiting to run", 2 if runnable is None else 3
            half = (_pglActionBox.WIDTH - self.VGAP * (count - 1)) / count
            buttons = [_pglButtonBox("save", "Save", f"Save {what} as changed here" if changed else why or f"{what.capitalize()} are as saved", half, enabled=changed, highlighted=changed),
                       _pglButtonBox("revert", "Revert", f"Go back to {what} as saved" if changed else why or f"{what.capitalize()} are as saved", half, enabled=changed)]
            if runnable is not None:
                buttons.append(_pglButtonBox("run", "Run…", (f"Run {what}, choosing where" + (" (the changes are saved first, or dropped)" if changed else "")) if runnable else why or "They cannot be run now",
                                             half, enabled=runnable, highlighted=runnable and not changed))
            for index, button in enumerate(buttons):
                button.setPos(left + index * (half + self.VGAP), y)
                self.scene().addItem(button)
            self.pinTop(buttons)
            y += _pglButtonBox.HEIGHT + self.VGAP + 6
        for entry in entries:
            # actions waiting to run (a checkpoint saved part way) come after those that ran
            pending = bool(entry.get("pending"))
            action = _pglPendingActionBox(entry) if pending else _pglActionBox(entry)
            action.setPos(left, y)
            self.scene().addItem(action)
            if selected is not None and action.key == selected: action.setSelected(True)
            # down from the action before (time runs downward)
            if previous is not None:
                x = left + _pglActionBox.WIDTH / 2
                self.addArrow([QPointF(x, previous.y() + height), QPointF(x, y - 1)], QColor("#6b7078" if pending else "#8b9099"))
            boxes = [] if pending else [_pglProductBox(product, entry["index"]) for product in entry["products"]]
            if not pending and entry["logs"]: boxes.append(_pglLogsBox(entry["logs"], entry["index"]))
            # its products to the right, one below the other, each joined to it
            start = QPointF(left + _pglActionBox.WIDTH, y + height / 2)
            for row, box in enumerate(boxes):
                box.setPos(right, y + row * (height + self.VGAP))
                self.scene().addItem(box)
                end = QPointF(right - 1, box.y() + height / 2)
                middle = start.x() + self.HGAP / 2
                points = [start, end] if row == 0 else [start, QPointF(middle, start.y()), QPointF(middle, end.y()), end]
                self.addArrow(points, QColor("#6f6590"), 1.2)
            previous = action
            y += max(1, len(boxes)) * (height + self.VGAP) - self.VGAP + self.STEP
        self.fitScene()
        self.restoreScroll(place)


###########################################################################
# Catalog graph: a box per plan or pipeline, or the members of one
###########################################################################
class _pglPlanBox(_pglBox):
    """A run, session or study plan (record: one of pglDatabase.getPlans).

    position is its place in the plan shown above it (None at the top
    level), so the same plan held twice is two boxes. count is how many
    sessions of it its study plan asks for (a session plan in a study plan;
    None otherwise): a loop arrow at the top right with the number in it,
    which _pglCatalogGraph lets you click to type another. A run plan beside
    a session plan in a study plan has one too: how many times a subject
    runs it in that session plan's sessions (its sessions times the runs that
    use it in each); for a block random run plan, as blocks (see
    blockText). Typing a number in either makes it the session plan's target
    (pglStudyPlan.setSessionTarget): countKey says which ((position of the
    session plan, its name, the run plan's name or None)); the one that is
    the target (countTarget) has a solid loop, the others a dotted one.
    """
    WIDTH = 320
    KINDCOLORS = {"study": ("#203a3f", "#3f8a95"), "session": ("#27354a", "#4a6fa5"), "run": ("#2b3340", "#6b7a90")}
    # what double-clicking a plan shows, by kind, and the kind of plans each kind holds
    OPENS = {"study": "its session plans", "session": "its run plans"}
    MEMBERKINDS = {"study": "session", "session": "run"}
    # the loop showing count: its gap from the box's edges (it fills the rest of its height), and its number's text size
    COUNTMARGIN, COUNTTEXT = 4, 16

    # =====================================================================
    @staticmethod
    def planColors(color):
        """(fill, border) of a box in color (a pglPlan.PLAN_COLORS name): the color as its border, filled with a dark tint of it. None for no color."""
        from .pglPlan import PLAN_COLORS
        return _pglBox.tinted(PLAN_COLORS[color]) if color in PLAN_COLORS else None

    # =====================================================================
    @classmethod
    def blockStripes(cls, record, colors):
        """A block random run plan's bands: one per run plan, in its color (colors: the name of each of its run plans: its pglPlan.PLAN_COLORS name). None for other plans."""
        if not record.get("block"): return None
        return [cls.planColors(colors.get(name)) or cls.KINDCOLORS["run"] for name in record["members"]] or [cls.KINDCOLORS["run"]]

    # =====================================================================
    @staticmethod
    def blockDetail(record):
        """A block random run plan's detail line."""
        nMembers = len(record["members"])
        return f"Block random · {nMembers} run plan{'s' if nMembers != 1 else ''}" + (f": {', '.join(record['members'])}" if record["members"] else "")

    # =====================================================================
    def __init__(self, record, position=None, *, draggable=False, colors=None, count=None, countEditable=True, nSessions=None):
        # draggable: one of a session plan's run plans, to drag into its run order (they have no order of their own, so no number)
        # colors: the color of each run plan, by name, for a block's bands
        # count: how many sessions of it its study plan asks for (a session plan in a study plan), or how many times its runs are run in
        # them (a run plan beside one: not editable, countEditable False); None otherwise. nSessions: a study plan's sessions in all, for its detail
        self.record, self.position, self.draggable, self.count, self.countEditable, self.countHovered = record, position, draggable, count, countEditable, False
        # the loop's width, if not the one that fits any session count (setCountWidth), and its text, if not the count's (countText)
        self.countWidth, self.countLabel = None, None
        # what typing in it sets (countKey), whether it is what sets the session plan's sessions now (countTarget), the number its field
        # starts with (countEditValue, count if None), and the most it takes (countMaximum)
        self.countKey, self.countTarget, self.countEditValue, self.countMaximum = None, False, None, None
        if count is not None: self.rightInset = self.countRect().width() + self.COUNTMARGIN
        self.planID, kind = record["planID"], record["kind"]
        # its color (a run or session plan's choice), else its kind's; a block's bands are its run plans' colors
        self.COLORS = self.planColors(record.get("color")) or self.KINDCOLORS[kind]
        self.stripes = self.blockStripes(record, colors or {})
        members = record["members"]
        if record.get("block"): detail = self.blockDetail(record)
        elif kind == "run": detail = f"{record['taskName'] or 'No task'} · {record['settingsName'] or 'no settings'}"
        else:
            memberKind = "session" if kind == "study" else "run"
            detail = f"{len(members)} {memberKind} plan{'s' if len(members) != 1 else ''}"
            if kind == "session": detail += f" · {record['nRunsPerSession']} run{'s' if record['nRunsPerSession'] != 1 else ''} per session"
            if kind == "study" and members and nSessions is not None: detail += f" · {nSessions} session{'s' if nSessions != 1 else ''}"
            if record["description"]: detail += f" · {record['description']}"
        lines = [f"{'Block random run' if record.get('block') else kind.capitalize()} plan {record['name']}"]
        if record["description"]: lines.append(record["description"])
        if record.get("block"): lines.append("Its runs are chosen from: " + (", ".join(members) or "none yet"))
        if kind == "run": lines += [f"Task: {record['taskName'] or 'none'}", f"Settings: {record['settingsName'] or 'none'}"]
        if record["usedBy"]: lines.append("Used in: " + ", ".join(record["usedBy"]))
        lines.append(f"Updated by {record['updatedBy']}, {self.formatTime(record['updatedAt'].astimezone() if record['updatedAt'] else None)}")
        lines.append("Click for its settings" + (f"; double-click to show {self.OPENS[kind]}" if kind in self.OPENS else ""))
        if draggable: lines.append("Drag it onto a run of the run order")
        if count is not None and countEditable: lines.append(f"A subject runs {count} session{'s' if count != 1 else ''} of it: click the number at the top right to change it")
        label = str(position + 1) if position is not None and not draggable else ""
        super().__init__(("plan", self.planID, position), record["name"], detail, label, "\n".join(lines))
        if count is not None: self.setAcceptHoverEvents(True)

    # =====================================================================
    @classmethod
    def countWidthFor(cls, texts):
        """How wide a count's loop is to fit the widest of texts: the box's height (less its margins), or wider (an oval) for longer text."""
        metrics = QFontMetrics(cls.countFont())
        return max([cls.HEIGHT - 2 * cls.COUNTMARGIN] + [metrics.horizontalAdvance(text) + 24 for text in texts])

    # =====================================================================
    def countRect(self):
        """Where the loop showing count is, in the box's coordinates: at the top right, the box's height (less its margins), and as wide as
        countWidth, else as any session count needs (so the session plans' loops line up)."""
        from .pglPlan import pglStudyPlan
        width = self.countWidth or self.countWidthFor([self.countText(pglStudyPlan.MAX_SESSION_COUNT)])
        height = self.HEIGHT - 2 * self.COUNTMARGIN
        return QRectF(self.WIDTH - self.COUNTMARGIN - width, self.COUNTMARGIN, width, height)

    # =====================================================================
    def setCountWidth(self, width, boxWidth):
        """Make the count's loop width wide, at the right of the box, now boxWidth wide (its title and detail keep the rest)."""
        self.WIDTH = boxWidth
        self.countWidth = width
        self.rightInset = width + self.COUNTMARGIN

    # =====================================================================
    @staticmethod
    def countText(count):
        """How a count shows: with an x after it (e.g. 12x, 120x)."""
        return f"{count}x"

    # =====================================================================
    def shownCount(self):
        """The text in the count's loop: countLabel if set (e.g. a block random run plan's blocks), else the count (countText)."""
        return self.countLabel or self.countText(self.count)

    # =====================================================================
    @staticmethod
    def blockText(runs, size):
        """runs of a block random run plan choosing among size run plans, as blocks (a block runs each of them once): e.g. 13 blocks, or the rest
        as a reduced fraction, 13 1/4 blocks."""
        from fractions import Fraction
        blocks = Fraction(runs, size)
        whole, rest = divmod(blocks, 1)
        number = " ".join(part for part in (str(whole) if whole or not rest else "", f"{rest.numerator}/{rest.denominator}" if rest else "") if part)
        return f"{number} block{'s' if blocks > 1 else ''}"

    # =====================================================================
    @classmethod
    def countFont(cls):
        """The font of the count's number."""
        font = QFont(); font.setPixelSize(_pglTextSize(cls.COUNTTEXT)); font.setBold(True)
        return font

    # =====================================================================
    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        if self.count is not None: self.paintCount(painter)

    # =====================================================================
    def paintCount(self, painter):
        """count in a loop arrow pointing back round to where it starts, at the top right; lit when the mouse is over it."""
        circle = self.countRect().adjusted(3, 3, -3, -3)
        painter.setOpacity(1)
        if self.countHovered:
            painter.setPen(Qt.NoPen); painter.setBrush(QColor(255, 255, 255, 45))
            painter.drawEllipse(circle.adjusted(-2, -2, 2, 2))
        color = QColor("#ffffff") if self.countHovered else QColor("#d7dbe0")
        pen = QPen(color, 2); pen.setCapStyle(Qt.RoundCap)
        # solid: what sets the session plan's sessions (its target); dotted: worked out from it (a study plan's counts all have countKey)
        if self.countKey is not None and not self.countTarget: pen.setDashPattern([0.1, 2.4])
        painter.setPen(pen); painter.setBrush(Qt.NoBrush)
        # anticlockwise from 100 degrees round to 30 (Qt's angles: anticlockwise from 3 o'clock), leaving a gap at the top right
        start, sweep = 100, 290
        arc = QPainterPath()
        arc.arcMoveTo(circle, start)
        arc.arcTo(circle, start, sweep)
        painter.drawPath(arc)
        # its head, at the end, pointing on round the loop the way it was going (its direction there: Qt's angles, y up)
        end, angle, size = arc.currentPosition(), math.radians(arc.angleAtPercent(1)), 6
        along, across = QPointF(math.cos(angle), -math.sin(angle)), QPointF(math.sin(angle), math.cos(angle))
        painter.setPen(Qt.NoPen); painter.setBrush(color)
        painter.drawPolygon(QPolygonF([end + along * size, end + across * size * 0.75, end - across * size * 0.75]))
        painter.setFont(self.countFont()); painter.setPen(color)
        painter.drawText(circle, Qt.AlignCenter, self.shownCount())

    # =====================================================================
    def hoverMoveEvent(self, event):
        """Light the count's loop while the mouse is over it (where clicking types a new count)."""
        over = self.count is not None and self.countEditable and self.countRect().contains(event.pos())
        if over != self.countHovered:
            self.countHovered = over
            self.setCursor(Qt.IBeamCursor if over else Qt.PointingHandCursor)
            self.update()
        super().hoverMoveEvent(event)

    # =====================================================================
    def hoverLeaveEvent(self, event):
        if self.countHovered:
            self.countHovered = False
            self.setCursor(Qt.PointingHandCursor)
        super().hoverLeaveEvent(event)


class _pglPaneScrollArea(QScrollArea):
    """A scroll area of the viewer's right pane, whose page is replaced at
    each click: the page it had is deleted with Python's garbage collector
    off. Shiboken lets go of Python's interpreter lock while it deletes each
    Qt object, so another thread (e.g. one reading plans) can run Python
    midway; a garbage collection there walks the wrappers being torn down and
    crashes the viewer (a segmentation fault in SbkObject_tp_traverse).
    """

    # =====================================================================
    def setWidget(self, widget):
        # setWidget deletes the page it had (as Qt's does), with no garbage collection in any thread meanwhile
        import gc
        collecting = gc.isenabled()
        gc.disable()
        try:
            super().setWidget(widget)
        finally:
            if collecting: gc.enable()


class _pglCountEditor(QLineEdit):
    """A whole number typed in place over a box (e.g. how many sessions of a session plan its study plan asks for), from
    1 to most. Enter, or clicking elsewhere, sends finished(the number); Escape, or leaving it without a number in range,
    finished(None). Its border is red while what is typed is not a number in range."""
    finished = Signal(object)
    STYLE = "QLineEdit {{ color: #eaecef; background-color: #2b2d31; border: 2px solid {border}; border-radius: 6px; font-size: 16px; font-weight: bold; padding: 0px 2px; }}"

    # =====================================================================
    def __init__(self, value, most, parent):
        super().__init__(str(value), parent)
        self.done = False
        self.setValidator(QIntValidator(1, most, self))
        self.setAlignment(Qt.AlignCenter)
        self.setToolTip(f"A whole number from 1 to {most}: Enter saves it, Escape leaves it as it was")
        self.returnPressed.connect(self.accept)
        self.textChanged.connect(self.showValid)
        self.showValid()

    # =====================================================================
    def showValid(self):
        """A blue border while what is typed is a number in range, red while it is not."""
        self.setStyleSheet(_pglTextSizes(self.STYLE.format(border="#4a8cff" if self.hasAcceptableInput() else "#e06c75")))

    # =====================================================================
    def accept(self):
        self.finish(int(self.text()) if self.hasAcceptableInput() else None)

    # =====================================================================
    def finish(self, value):
        """Send finished once (Enter and then losing focus would otherwise send it twice)."""
        if self.done: return
        self.done = True
        self.finished.emit(value)

    # =====================================================================
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.finish(None)
            return
        super().keyPressEvent(event)

    # =====================================================================
    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.accept()


class _pglPipelineBox(_pglBox):
    """A saved pipeline (record: one of pglDatabase._readPipelines), in pipelines' color (pglPipeline.color).
    draggable: one to drag into the steps of the pipeline being edited, as a step that runs it as saved then (pglPipelineReference).
    """
    WIDTH = 320

    # =====================================================================
    def __init__(self, record, *, draggable=False):
        from .pglPipeline import pglPipeline
        self.record, self.draggable = record, draggable
        self.COLORS = self.tinted(pglPipeline.color)
        updated = self.formatTime(record["updatedAt"].astimezone() if record["updatedAt"] else None)
        lines = [f"Pipeline {record['name']}"] + ([record["description"]] if record["description"] else [])
        lines.append(f"Updated by {record['updatedBy']}, {updated}")
        lines.append("Click for its details; drag it into the pipeline's steps to run it there, as it is saved when the pipeline runs" if draggable
                     else "Click for its details; double-click to show its steps")
        super().__init__(("pipeline", record["pipelineID"]), record["name"], record["description"] or f"Updated {updated}", f"#{record['pipelineID']}", "\n".join(lines))


class _pglStepBox(_pglBox):
    """One step of a pipeline (record: pglDatabaseViewer.pipelineSteps: index, name, className, detail, color), in its action
    collection's color (pglActionCollection.color; pipelines' for one that runs a saved pipeline).
    draggable: one of the steps of the pipeline being edited, to drag to another place in it.
    """
    WIDTH = 320
    COLORS = ("#27354a", "#4a6fa5")

    # =====================================================================
    def __init__(self, record, *, draggable=False):
        self.record, self.index, self.draggable = record, record["index"], draggable
        self.COLORS = self.tinted(record.get("color")) or self.COLORS
        tooltip = f"Step {record['index']}: {record['name']} ({record['className']})\n{record['detail']}\nClick for its settings"
        if draggable: tooltip += "; double-click to edit them\nDrag it onto another step to move it there"
        super().__init__(("step", record["index"]), record["name"], record["detail"], f"step {record['index']}", tooltip)


class _pglActionClassBox(_pglBox):
    """An action of an action collection (record: collection, name, description, actionClass, color), to drag into a pipeline as a
    new step, in its collection's color (pglActionCollection.color)."""
    WIDTH = 320
    COLORS = ("#2f2b45", "#7d6bb0")

    # =====================================================================
    def __init__(self, record):
        self.record = record
        self.COLORS = self.tinted(record.get("color")) or self.COLORS
        tooltip = f"{record['collection']}.{record['name']}\n{record['description']}\nClick for its settings; drag it into the pipeline's steps to add it"
        super().__init__(("actionClass", record["collection"], record["name"]), record["name"], record["description"], "", tooltip)


class _pglSlotBox(_pglBox):
    """One run of a session plan's run order: the run plan chosen for it
    (record, one of pglDatabase.getPlans), or none yet (record None), drawn
    dashed. A run plan dragged over it highlights it (dropTarget).

    adds: the dotted box after the last run (key ("addRun",), index the
    number of runs), to click for another run or drop a run plan (or a run)
    on to add it at the end.
    """
    WIDTH = 320

    # =====================================================================
    def __init__(self, index, record, *, colors=None, empty=None, adds=False):
        # colors: the color of each run plan, by name, for a block's bands; empty: (title, detail, label, tooltip) of an empty
        # box that is not a run (e.g. the place for a pipeline's next step)
        self.index, self.record, self.adds = index, record, adds
        label = f"run {index + 1}"
        if adds:
            super().__init__(("addRun",), "+ Add a run", "Click, or drop a run plan here", "",
                             f"Add run {index + 1} at the end of the run order\nClick for an empty run, or drop a run plan (or a run) here")
            return
        if record is None:
            super().__init__(("slot", index), *(empty or (f"Run {index + 1}", "Not chosen yet", label, f"Run {index + 1}: not chosen yet\nDrag one of the run plans onto it")))
            return
        self.COLORS = _pglPlanBox.planColors(record.get("color")) or _pglPlanBox.KINDCOLORS["run"]
        self.stripes = _pglPlanBox.blockStripes(record, colors or {})
        detail = _pglPlanBox.blockDetail(record) if record.get("block") else f"{record['taskName'] or 'No task'} · {record['settingsName'] or 'no settings'}"
        super().__init__(("slot", index), record["name"], detail, label,
                         f"Run {index + 1}: {record['name']}\nDrag it onto another run to swap them, or off the run order to clear it\nClick for its settings")

    # =====================================================================
    def paint(self, painter, option, widget=None):
        rect = QRectF(0, 0, self.WIDTH, self.HEIGHT)
        if self.record is not None:
            super().paint(painter, option, widget)
        else:
            # an empty run: a dashed outline (blue when selected), its number and a dim note (the box adding a run: dotted)
            painter.setRenderHint(QPainter.Antialiasing)
            selected = self.isSelected() and not self.adds
            painter.setPen(QPen(QColor("#4a8cff") if selected else QColor("#9aa0a6") if self.hovered else QColor("#6b7078"), 2 if selected else 1.4, Qt.DotLine if self.adds else Qt.DashLine))
            painter.setBrush(QBrush(QColor("#1e1f22").lighter(160 if self.hovered or selected else 100)))
            painter.drawRoundedRect(rect, self.RADIUS, self.RADIUS)
            titleFont = QFont(painter.font()); titleFont.setPixelSize(_pglTextSize(13)); titleFont.setBold(True)
            detailFont = QFont(painter.font()); detailFont.setPixelSize(_pglTextSize(12)); detailFont.setBold(False)
            painter.setFont(titleFont); painter.setPen(QColor("#9aa0a6"))
            painter.drawText(QRectF(12, 8, self.WIDTH - 24, 18), Qt.AlignLeft | Qt.AlignVCenter, self.title)
            painter.setFont(detailFont); painter.setPen(QColor("#7d838c"))
            painter.drawText(QRectF(12, 29, self.WIDTH - 24, 17), Qt.AlignLeft | Qt.AlignVCenter, self.detail)
            if self.dropTarget: self.paintDropTarget(painter)


class _pglButtonBox(_pglBox):
    """A button drawn with the boxes (e.g. a session plan's Save and Revert):
    green when highlighted (something to do), dim and inert when not enabled.
    action names it for _pglCatalogGraph.buttonPressed.
    """
    HEIGHT = 30
    COLORS = ("#34373c", "#6b7078")
    GREEN = ("#238636", "#2ea043")

    # =====================================================================
    def __init__(self, action, text, tooltip, width, *, enabled=True, highlighted=False):
        self.action, self.enabled, self.highlighted, self.WIDTH = action, enabled, highlighted, width
        super().__init__(None, text, "", "", tooltip)
        # a button, not something to select and operate on
        self.setFlags(QGraphicsItem.ItemIsFocusable)
        if not enabled: self.setCursor(Qt.ArrowCursor)

    # =====================================================================
    def paint(self, painter, option, widget=None):
        fill, border = self.GREEN if self.highlighted and self.enabled else self.COLORS
        painter.setRenderHint(QPainter.Antialiasing)
        if not self.enabled: painter.setOpacity(0.45)
        hovered = self.hovered and self.enabled
        painter.setPen(QPen(QColor(border).lighter(130 if hovered else 100), 1.2))
        painter.setBrush(QBrush(QColor(fill).lighter(120 if hovered else 100)))
        painter.drawRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), 6, 6)
        font = QFont(painter.font()); font.setPixelSize(_pglTextSize(13)); font.setBold(True)
        painter.setFont(font); painter.setPen(QColor("#ffffff"))
        painter.drawText(QRectF(0, 0, self.WIDTH, self.HEIGHT), Qt.AlignCenter, self.title)


class _pglAddBox(_pglBox):
    """A dashed box to click to add something (e.g. New study plan)."""
    WIDTH = 320
    HEIGHT = 40
    COLORS = ("#1e1f22", "#6b7078")

    # =====================================================================
    def __init__(self, text, tooltip):
        super().__init__(None, text, "", "", tooltip)
        # a button, not something to select and operate on
        self.setFlags(QGraphicsItem.ItemIsFocusable)

    # =====================================================================
    def paint(self, painter, option, widget=None):
        fill, border = self.COLORS
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor("#eaecef") if self.hovered else QColor("#b4b9c0")
        painter.setPen(QPen(QColor("#9aa0a6") if self.hovered else QColor(border), 1.4, Qt.DashLine))
        painter.setBrush(QBrush(QColor(fill).lighter(160 if self.hovered else 100)))
        painter.drawRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), self.RADIUS, self.RADIUS)
        # a plus, then the text
        middle = self.HEIGHT / 2
        painter.setPen(QPen(color, 1.8, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(QPointF(14, middle), QPointF(24, middle))
        painter.drawLine(QPointF(19, middle - 5), QPointF(19, middle + 5))
        font = QFont(painter.font()); font.setPixelSize(_pglTextSize(13)); font.setBold(True)
        painter.setFont(font); painter.setPen(color)
        painter.drawText(QRectF(34, 0, self.WIDTH - 46, self.HEIGHT), Qt.AlignLeft | Qt.AlignVCenter, self.title)


class _pglStudyBox(_pglBox):
    """A study (record: one of pglDatabase.getStudies): its name, its study plan and how many of its subjects are enrolled."""
    WIDTH = 320
    COLORS = _pglBox.tinted("#b083f0")

    # =====================================================================
    def __init__(self, record):
        self.record = record
        enrolled, target = len(record["subjects"]), record["targetSubjects"]
        detail = f"{record['studyPlan']} · {enrolled} of {target} subject{'s' if target != 1 else ''} enrolled"
        from .pglSettings import pglSubjectID
        form = pglSubjectID.formatText(record["subjectIDPrefix"], record["subjectIDDigits"])
        lines = [f"Study {record['name']}", f"Study plan: {record['studyPlan']}", f"Subjects: {enrolled} of {target} enrolled", f"Subject IDs: {form}"]
        if record["notes"]: lines.append(f"Notes: {record['notes']}")
        lines.append(f"Made by {record['createdBy']}, {self.formatTime(record['createdAt'].astimezone() if record['createdAt'] else None)}")
        lines.append("Click for its details; double-click to open it and enroll subjects")
        super().__init__(("study", record["studyID"]), record["name"], detail, "", "\n".join(lines))


class _pglSubjectPuck(_pglBox):
    """A subject of a study (_pglCatalogGraph.setPucks): one enrolled (subject: a
    getStudies subject record) is a solid puck with a white border showing their
    subjectID in bold; a place for one not enrolled yet (subject None, index its
    place) is dashed and says + Enroll subject, and clicking it enrolls one.
    """
    WIDTH, HEIGHT = 170, 56
    # the fill of an enrolled subject's puck: a calm green, under white text
    ENROLLED = "#1f7a4f"

    # =====================================================================
    def __init__(self, studyID, subject, index=None, form=""):
        # form: the form of the study's subject IDs, e.g. sNNNN
        self.subject = subject
        if subject is None:
            super().__init__(("enroll", studyID, index), "+ Enroll subject", "", "", "Not enrolled yet: click to enroll a subject (asks for their subject ID" + (f", {form}" if form else "") + ")")
            # a button, not something to select and operate on
            self.setFlags(QGraphicsItem.ItemIsFocusable)
            return
        when = self.formatTime(subject["enrolledAt"].astimezone() if subject["enrolledAt"] else None)
        super().__init__(("subject", studyID, subject["subjectID"]), subject["subjectID"], "", "", f"Subject {subject['subjectID']}\nEnrolled by {subject['enrolledBy']}, {when}")

    # =====================================================================
    def paint(self, painter, option, widget=None):
        rect, radius = QRectF(1, 1, self.WIDTH - 2, self.HEIGHT - 2), (self.HEIGHT - 2) / 2
        painter.setRenderHint(QPainter.Antialiasing)
        font = QFont(painter.font()); font.setBold(True)
        if self.subject is None:
            # dashed, with a dim + Enroll subject (brighter when hovered)
            painter.setPen(QPen(QColor("#9aa0a6") if self.hovered else QColor("#6b7078"), 1.4, Qt.DashLine))
            painter.setBrush(QBrush(QColor("#1e1f22").lighter(160 if self.hovered else 100)))
            painter.drawRoundedRect(rect, radius, radius)
            font.setPixelSize(_pglTextSize(13))
            painter.setFont(font); painter.setPen(QColor("#eaecef") if self.hovered else QColor("#b4b9c0"))
        else:
            # solid, with a white border (blue and thicker when selected) and the subjectID in bold
            painter.setPen(QPen(QColor("#4a8cff"), 3) if self.isSelected() else QPen(QColor("#ffffff"), 2))
            painter.setBrush(QBrush(QColor(self.ENROLLED).lighter(140 if self.isSelected() else 120 if self.hovered else 100)))
            painter.drawRoundedRect(rect, radius, radius)
            font.setPixelSize(_pglTextSize(15))
            painter.setFont(font); painter.setPen(QColor("#ffffff"))
        title = QFontMetrics(font).elidedText(self.title, Qt.ElideRight, int(self.WIDTH - 24))
        painter.drawText(QRectF(12, 0, self.WIDTH - 24, self.HEIGHT), Qt.AlignCenter, title)


class _pglPlannedSessionBox(_pglBox):
    """One session a study's subject is to run (pglDatabaseViewer.plannedSessions): its session plan (record, a getPlans record), in its color;
    number, its place among all the subject's sessions (from 1); repeat, which of its session plan's sessions it is, of count.
    key ("plannedSession", studyID, subjectID, number - 1): clicking it shows its session plan, double-clicking opens the subject's sessions."""
    WIDTH, HEIGHT = 170, 56

    # =====================================================================
    def __init__(self, studyID, subjectID, record, number, total, repeat, count):
        self.record, self.number = record, number
        self.COLORS = _pglPlanBox.planColors(record.get("color")) or _pglPlanBox.KINDCOLORS["session"]
        runs = record["nRunsPerSession"]
        detail = (f"{repeat} of {count}" if count > 1 else "once") + f" · {runs} run{'s' if runs != 1 else ''}"
        tooltip = (f"Session {number} of {total} for subject {subjectID}: {record['name']}" + (f", {repeat} of its {count}" if count > 1 else "")
                   + f"\n{runs} run{'s' if runs != 1 else ''}\nClick for the session plan; double-click to show the subject's sessions with their runs")
        super().__init__(("plannedSession", studyID, subjectID, number - 1), record["name"], detail, f"#{number}", tooltip)


class _pglGapTarget(QGraphicsObject):
    """The gap between two of a pipeline's steps (its arrow), to drop an action or step on: it goes in between,
    at index (that of the step below). Invisible, except its arrow drawn highlighted while a drag would drop there."""
    # =====================================================================
    def __init__(self, index, width, height):
        super().__init__()
        self.index, self.width, self.height, self.dropTarget = index, width, height, False
        self.setAcceptedMouseButtons(Qt.NoButton)
        # over the box being dragged (z 10), so its highlight shows through it
        self.setZValue(11)

    # =====================================================================
    def boundingRect(self):
        return QRectF(0, 0, self.width, self.height)

    # =====================================================================
    def paint(self, painter, option, widget=None):
        if not self.dropTarget: return
        # the arrow, blue and thicker, with a line across the column where the drop goes
        painter.setRenderHint(QPainter.Antialiasing)
        color, middle = QColor("#4a8cff"), self.width / 2
        painter.setPen(QPen(color, 3, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(QPointF(middle, 1), QPointF(middle, self.height - 7))
        painter.drawLine(QPointF(4, self.height / 2 - 2), QPointF(self.width - 4, self.height / 2 - 2))
        painter.setPen(Qt.NoPen); painter.setBrush(color)
        painter.drawPolygon(QPolygonF([QPointF(middle, self.height), QPointF(middle - 6, self.height - 9), QPointF(middle + 6, self.height - 9)]))


class _pglCatalogGraph(_pglHistoryGraph):
    """Plans or pipelines as a column of boxes (setBoxes), or the members of
    one (a session plan's run plans, a pipeline's steps) with arrows down
    from each to the next, under a box to go back up.

    Clicking a box sends boxClicked with its key, and double-clicking it
    boxActivated. Clicking the back box sends backRequested, and the dashed
    box addRequested.

    setSessionPlan draws a session plan: its run plans, and beside them its
    run order, a box per run. Dragging a run plan onto a run sends
    slotDropped(("member", its name), run index); dragging a run onto
    another sends slotDropped(("slot", its index), the other's index), and
    off the run order slotCleared(its index). Its Save and Revert buttons
    above the runs send buttonPressed("save") and buttonPressed("revert").

    setPipeline draws a pipeline being edited (its actions can also be
    saved pipelines, to drag in as steps that run them: ("pipeline",
    pipelineID) as the source sent): its steps in the first
    column, ending with a dashed box, under the back box and Save and Revert
    (scrolled up and down on their own); and beside them the actions of an
    action collection (chosen in a dropdown, which sends menuChosen(its
    choice)), which do not scroll up and down but fill as many columns as
    the view's height needs (again as it is resized), scrolled left and right
    behind the steps' column. Dragging
    an action onto a step or the dashed box sends slotDropped(("action",
    (collection, name)), that step's index), and a step onto another
    slotDropped(("step", its index), the other's index). Dropping either on
    the arrow between two steps sends gapDropped(source, the index of the step
    below), to put it between them; a step dropped off the steps sends
    slotCleared(its index), to take it out. Save and Revert are as for a
    session plan.

    A right-click (Control-click, two-finger click) on a saved pipeline's box,
    or on a run of a session plan's run order, sends boxMenuRequested(its
    key, where), for its context menu.

    A session plan's run order scrolls up and down on its own (setColumns
    with scrollKey), apart from its run plans: with the wheel over it, or by
    dragging a box near its top or bottom edge.

    Clicking the count at the top right of a session plan in a study plan
    (_pglPlanBox.count) puts a field over it to type another
    (_pglCountEditor); so does a run plan's beside it. A new number sends
    countChanged(the box's countKey, it).
    """
    countChanged = Signal(object, int)
    boxClicked = Signal(object)
    boxActivated = Signal(object)
    backRequested = Signal()
    addRequested = Signal()
    slotDropped = Signal(object, int)
    slotCleared = Signal(int)
    gapDropped = Signal(object, int)
    buttonPressed = Signal(str)
    menuChosen = Signal(object)
    boxMenuRequested = Signal(object, QPoint)
    # a session plan's two columns (its run plans, and its run order): the width of their boxes, and the gap between them
    SESSIONWIDTH, COLUMNGAP = 240, 40
    # from a box to its branches (setBoxes): the gap the arrows cross
    BRANCHGAP = 56

    # =====================================================================
    def __init__(self):
        super().__init__()
        # a drag: what is dragged (("member", name) or ("slot", index)), its box, where the press was,
        # the copy of it following the mouse (once it moves far enough), and the run it would drop on
        self.dragSource, self.dragItem, self.dragStart, self.dragGhost, self.dragOffset, self.dropSlot = None, None, None, None, None, None
        # the kinds of box a drag can drop on (a session plan's runs; a pipeline's steps and the box after them)
        self.dropTypes = ()
        # a pipeline being edited (setPipeline): its steps' column and the actions' columns, laid out again as the view is resized
        self.flow = None
        self.horizontalScrollBar().valueChanged.connect(self.placeFlow)
        self.verticalScrollBar().valueChanged.connect(self.placeFlow)
        # a study's subjects (setPucks): their pucks; and the column at the left holding them (or a subject), kept in view as the view
        # scrolls left and right over their sessions (keepLeft)
        self.pucks, self.leftColumn = None, None
        self.horizontalScrollBar().valueChanged.connect(self.placeLeft)
        self.verticalScrollBar().valueChanged.connect(self.placeLeft)
        # the field typing a session plan's count of sessions (editCount), while it is open; closed if the view scrolls
        self.countEditor = None
        self.horizontalScrollBar().valueChanged.connect(self.closeCountEditor)
        self.verticalScrollBar().valueChanged.connect(self.closeCountEditor)
        # a session plan's run order, scrolled on its own (setColumns with scrollKey): its frame and the rest (placeOrder), where each
        # run order was scrolled to (by its scrollKey, kept as it is drawn again), and the timer scrolling it while a drag is near its edge
        self.order = None
        self.orderScrolls = {}
        self.horizontalScrollBar().valueChanged.connect(self.placeOrder)
        self.verticalScrollBar().valueChanged.connect(self.placeOrder)
        self.dragScrollSpeed = 0
        self.dragScrollTimer = QTimer(self)
        self.dragScrollTimer.setInterval(40)
        self.dragScrollTimer.timeout.connect(self.dragScrollStep)

    # =====================================================================
    def contextMenuEvent(self, event):
        """A right-click on a saved pipeline's box, or on a run of a session plan's run order (selecting it, as a click does), not
        during a drag: ask for its menu (boxMenuRequested)."""
        box = self.itemAt(event.pos())
        if isinstance(box, _pglPipelineBox) and not box.draggable and self.dragSource is None:
            self.boxMenuRequested.emit(box.key, event.globalPos())
            event.accept()
            return
        if isinstance(box, _pglSlotBox) and box.key is not None and box.key[0] == "slot" and self.order is not None and self.dragSource is None:
            if not box.isSelected():
                box.scene().clearSelection(); box.setSelected(True)
                self.boxClicked.emit(box.key)
            self.boxMenuRequested.emit(box.key, event.globalPos())
            event.accept()
            return
        super().contextMenuEvent(event)

    # =====================================================================
    def showMessage(self, text):
        """Clear the boxes (ending any drag: the boxes it was of are gone) and show text instead."""
        if self.dragGhost is not None: QApplication.restoreOverrideCursor()
        self.dragSource, self.dragItem, self.dragGhost, self.dropSlot = None, None, None, None
        self.flow, self.pucks, self.order, self.leftColumn = None, None, None, None
        self.dragScrollTimer.stop()
        self.closeCountEditor()
        super().showMessage(text)

    # =====================================================================
    def editCount(self, box):
        """A field over a count (box: its _pglPlanBox: a session plan's sessions, or a run plan's runs or blocks in them), to type another (1 to
        box.countMaximum, else pglStudyPlan.MAX_SESSION_COUNT)."""
        from .pglPlan import pglStudyPlan
        self.closeCountEditor()
        value, most = box.countEditValue if box.countEditValue is not None else box.count, box.countMaximum or pglStudyPlan.MAX_SESSION_COUNT
        editor = _pglCountEditor(value, most, self.viewport())
        area = self.mapFromScene(box.mapToScene(box.countRect())).boundingRect()
        width = max(area.width() + 10, editor.fontMetrics().horizontalAdvance(str(most)) + 24)
        height = max(area.height(), editor.sizeHint().height())
        editor.setGeometry(round(area.center().x() - width / 2), round(area.center().y() - height / 2), round(width), round(height))
        editor.finished.connect(partial(self.countEdited, editor, box.countKey if box.countKey is not None else box.key, value))
        self.countEditor = editor
        editor.show()
        editor.setFocus(Qt.MouseFocusReason)
        editor.selectAll()

    # =====================================================================
    def countEdited(self, editor, key, old, value):
        """The count field closed: send countChanged if a different number was typed."""
        if self.countEditor is editor: self.countEditor = None
        editor.hide()
        editor.deleteLater()
        if value is not None and value != old: self.countChanged.emit(key, value)

    # =====================================================================
    def closeCountEditor(self, *_):
        """Close the count field if it is open, keeping what it had (e.g. the view scrolled or was drawn again)."""
        if self.countEditor is not None: self.countEditor.finish(None)

    # =====================================================================
    @staticmethod
    def dragSourceOf(item):
        """What dragging item drags: ("member", name) for a session plan's run plan, ("slot", index) for a run that has one,
        ("action", (collection, name)) for an action of a collection, ("pipeline", pipelineID) for a saved pipeline to run as a step,
        ("step", index) for a step of a pipeline being edited; else None."""
        if isinstance(item, _pglPlanBox) and item.draggable: return ("member", item.record["name"])
        if isinstance(item, _pglSlotBox) and item.record is not None: return ("slot", item.index)
        if isinstance(item, _pglActionClassBox): return ("action", (item.record["collection"], item.record["name"]))
        if isinstance(item, _pglPipelineBox) and item.draggable: return ("pipeline", item.record["pipelineID"])
        if isinstance(item, _pglStepBox) and item.draggable: return ("step", item.index)
        return None

    # =====================================================================
    @staticmethod
    def ghostOf(item):
        """A copy of a box being dragged, to follow the mouse."""
        ghost = type(item)(item.record) if isinstance(item, (_pglActionClassBox, _pglStepBox, _pglPipelineBox)) else _pglPlanBox(item.record)
        ghost.WIDTH, ghost.stripes = item.WIDTH, item.stripes
        return ghost

    # =====================================================================
    def setDropSlot(self, slot):
        """Highlight the run a drag would drop on (None: none)."""
        if slot is self.dropSlot: return
        for box, on in ((self.dropSlot, False), (slot, True)):
            if box is not None: box.dropTarget = on; box.update()
        self.dropSlot = slot

    # =====================================================================
    def mousePressEvent(self, event):
        item = self.itemAt(event.position().toPoint())
        if event.button() == Qt.LeftButton and isinstance(item, _pglBackBox):
            self.backRequested.emit()
            return
        if event.button() == Qt.LeftButton and isinstance(item, _pglAddBox):
            self.addRequested.emit()
            return
        if event.button() == Qt.LeftButton and isinstance(item, _pglButtonBox):
            if item.enabled: self.buttonPressed.emit(item.action)
            return
        if event.button() == Qt.LeftButton and isinstance(item, _pglMenuBox):
            self.chooseFromMenu(item)
            return
        if event.button() == Qt.LeftButton and isinstance(item, _pglPlanBox) and item.count is not None and item.countEditable and item.countRect().contains(item.mapFromScene(self.mapToScene(event.position().toPoint()))):
            self.editCount(item)
            return
        source = self.dragSourceOf(item) if event.button() == Qt.LeftButton else None
        self.dragSource, self.dragItem, self.dragStart = source, item if source else None, event.position().toPoint()
        QGraphicsView.mousePressEvent(self, event)
        box = self.itemAt(event.position().toPoint())
        if event.button() == Qt.LeftButton and isinstance(box, _pglBox) and box.key is not None: self.boxClicked.emit(box.key)

    # =====================================================================
    def mouseMoveEvent(self, event):
        if self.dragSource is not None and event.buttons() & Qt.LeftButton:
            position = event.position().toPoint()
            if self.dragGhost is None and (position - self.dragStart).manhattanLength() >= QApplication.startDragDistance():
                # a see-through copy of the box follows the mouse
                self.dragGhost = self.ghostOf(self.dragItem)
                self.dragGhost.setFlag(QGraphicsItem.ItemIsSelectable, False)
                self.dragGhost.setAcceptHoverEvents(False)
                self.dragGhost.setOpacity(0.75)
                self.dragGhost.setZValue(_pglPinnedTop.PINNEDZ + 10)
                self.dragOffset = self.mapToScene(self.dragStart) - self.dragItem.scenePos()
                self.scene().addItem(self.dragGhost)
                QApplication.setOverrideCursor(Qt.ClosedHandCursor)
            if self.dragGhost is not None:
                scenePosition = self.mapToScene(position)
                self.dragGhost.setPos(scenePosition - self.dragOffset)
                self.setDropSlot(self.dropSlotAt(scenePosition))
                # near the top or bottom edge of a run order scrolled on its own: scrolled (dragScrollStep), else the view is
                self.dragScrollSpeed = self.orderEdgeSpeed(position)
                if self.dragScrollSpeed:
                    if not self.dragScrollTimer.isActive(): self.dragScrollTimer.start()
                else:
                    self.dragScrollTimer.stop()
                    self.ensureVisible(QRectF(scenePosition, scenePosition), 20, 20)
                return
        QGraphicsView.mouseMoveEvent(self, event)

    # =====================================================================
    def dropSlotAt(self, scenePosition):
        """The box a drag would drop on at scenePosition (one of dropTypes, not the ghost), or None."""
        return next((item for item in self.scene().items(scenePosition) if self.dropTypes and isinstance(item, self.dropTypes) and item is not self.dragGhost), None)

    # =====================================================================
    def orderEdgeSpeed(self, position):
        """How fast to scroll a run order scrolled on its own (setColumns with scrollKey) while a drag is at position (in the
        view): up (negative) near its top edge, down near its bottom, faster nearer; 0 elsewhere, or if it does not scroll."""
        order, zone = self.order, 36
        if order is None or order["maximum"] <= 0: return 0
        x = self.mapToScene(position).x()
        if not order["left"] <= x <= order["right"]: return 0
        height, y = self.viewport().height(), position.y()
        if y > height - zone: return round(4 + 14 * min(1.0, (y - height + zone) / zone)) if order["scroll"] < order["maximum"] else 0
        if order["top"] <= y < order["top"] + zone: return -round(4 + 14 * min(1.0, (order["top"] + zone - y) / zone)) if order["scroll"] > 0 else 0
        return 0

    # =====================================================================
    def dragScrollStep(self):
        """While a drag is near a run order's edge: scroll it a step, and find the box the drag would now drop on."""
        if self.dragGhost is None or not self.dragScrollSpeed or self.order is None:
            self.dragScrollTimer.stop()
            return
        self.scrollOrder(self.order["scroll"] + self.dragScrollSpeed)
        position = self.viewport().mapFromGlobal(QCursor.pos())
        self.dragScrollSpeed = self.orderEdgeSpeed(position)
        self.setDropSlot(self.dropSlotAt(self.mapToScene(position)))
        if not self.dragScrollSpeed: self.dragScrollTimer.stop()

    # =====================================================================
    def scrollOrder(self, value):
        """Scroll a run order scrolled on its own (setColumns with scrollKey) to value (clamped to how far it can go), keeping it for
        when it is drawn again."""
        order = self.order
        if order is None: return
        order["scroll"] = min(max(0.0, float(value)), order["maximum"])
        self.orderScrolls[order["key"]] = order["scroll"]
        self.closeCountEditor()
        self.placeOrder()

    # =====================================================================
    def scrollOrderToEnd(self):
        """Scroll a run order scrolled on its own to its end (e.g. to show a run just added)."""
        if self.order is not None: self.scrollOrder(self.order["maximum"])

    # =====================================================================
    def placeOrder(self, *_):
        """Keep a run order scrolled on its own in view as the view scrolls (over the run plans beside it), in its frame below the
        top rows that hides what it scrolls out of, scrolled to where it was; with a bar at its right showing where."""
        order = self.order
        if order is None: return
        scrollY = max(0.0, self.mapToScene(0, 0).y())
        height, top = self.viewport().height(), order["top"]
        order["maximum"] = max(0.0, order["bottom"] + self.MARGIN - height)
        order["scroll"] = min(max(0.0, order["scroll"]), order["maximum"])
        order["frame"].setPos(0, scrollY)
        order["frame"].setRect(order["left"], top, order["right"] - order["left"], max(0.0, height - top))
        order["content"].setPos(0, -order["scroll"])
        bar = order["bar"]
        bar.setVisible(order["maximum"] > 0)
        if order["maximum"] > 0:
            track = max(1.0, height - top - 8)
            length = max(24.0, track * (height - top) / (order["bottom"] + self.MARGIN - top))
            bar.setRect(order["right"] - 7, top + 4 + (track - length) * order["scroll"] / order["maximum"], 4, length)

    # =====================================================================
    def wheelEvent(self, event):
        """The wheel over a run order scrolled on its own scrolls it (if it is longer than the view), not the view."""
        order = self.order
        if order is not None and order["maximum"] > 0:
            x = self.mapToScene(event.position().toPoint()).x()
            delta = event.pixelDelta().y() or event.angleDelta().y() / 2
            if order["left"] <= x <= order["right"] and delta:
                self.scrollOrder(order["scroll"] - delta)
                event.accept()
                return
        super().wheelEvent(event)

    # =====================================================================
    def mouseReleaseEvent(self, event):
        self.dragScrollTimer.stop()
        source, ghost = self.dragSource, self.dragGhost
        self.dragSource, self.dragItem, self.dragGhost = None, None, None
        if ghost is None or event.button() != Qt.LeftButton:
            QGraphicsView.mouseReleaseEvent(self, event)
            return
        # a drop: on a run, or off the run order (clearing a run dragged from it)
        target = self.dropSlot
        self.setDropSlot(None)
        self.scene().removeItem(ghost)
        QApplication.restoreOverrideCursor()
        if isinstance(target, _pglGapTarget): self.gapDropped.emit(source, target.index)
        elif target is not None:
            if source not in (("slot", target.index), ("step", target.index)): self.slotDropped.emit(source, target.index)
        elif source[0] in ("slot", "step"): self.slotCleared.emit(source[1])

    # =====================================================================
    def chooseFromMenu(self, box):
        """A dropdown box (e.g. a pipeline's action collection): its choices (box.choices: (text, value), or None for a line between
        them) in a menu below it; the one chosen is sent with menuChosen."""
        menu = QMenu(self)
        for choice in box.choices:
            if choice is None:
                menu.addSeparator()
                continue
            text, value = choice
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(value == box.current)
            action.setData(value)
        chosen = menu.exec(self.mapToGlobal(self.mapFromScene(box.mapToScene(QPointF(0, box.HEIGHT)))))
        if chosen is not None and chosen.data() != box.current: self.menuChosen.emit(chosen.data())

    # =====================================================================
    def mouseDoubleClickEvent(self, event):
        box = self.itemAt(event.position().toPoint())
        if event.button() == Qt.LeftButton and isinstance(box, _pglBox) and box.key is not None: self.boxActivated.emit(box.key)
        else: QGraphicsView.mouseDoubleClickEvent(self, event)

    # =====================================================================
    def setSessionPlan(self, members, slots, *, back, heading, add, membersHeading, orderHeading, changed=False, selected=None, scrollKey=None):
        """A session plan: its run plans (members, _pglPlanBox to drag) in a column
        under the back box (back: (text, tooltip)) and heading, ending with the
        dashed box (add: (text, tooltip)); and beside them its run order, a box per
        run (slots, _pglSlotBox, ending with the dotted one adding a run), with
        arrows from each to the next, scrolling on its own (kept where it was
        scrolled to for scrollKey, e.g. the session plan's planID). Save (green)
        and Revert, beside the back box, are enabled once the run order is
        changed (changed). Selects the box whose key is selected.
        """
        self.setColumns(members, slots, back=back, heading=heading, leftHeading=membersHeading, rightHeading=orderHeading, add=add,
                        changed=changed, what="the run order", selected=selected, scrollKey=scrollKey)
        self.dropTypes = (_pglSlotBox,)

    # =====================================================================
    def setPipeline(self, actions, steps, *, back, heading, menu, actionsHeading, stepsHeading, changed=False, selected=None):
        """A pipeline being edited. The first column: the back box (back: (text,
        tooltip)), the heading (the pipeline's name) and the steps' heading under
        it, Save (green, once changed) and Revert, and the pipeline's steps (steps: _pglStepBox, then a dashed _pglSlotBox
        for the next) with arrows from each to the next; it scrolls up and down,
        its top rows staying in view. Beside it: a dropdown (menu: (text,
        tooltip, choices as (text, value), the value chosen)) over the actions of
        the collection chosen (actions: _pglActionClassBox, or text for a group's
        heading), to drag into the steps. They do not scroll up and down, but run
        on into further columns where the view is too short (laid out again as it
        is resized: flowActions), and scroll left and right behind the first
        column. Selects the box whose key is selected.
        """
        self.showMessage("")
        width, x = self.SESSIONWIDTH, self.MARGIN
        # the steps' column: kept at the left as the view scrolls left and right (placeFlow), over the actions scrolled behind it
        column = QGraphicsRectItem()
        column.setPen(QPen(Qt.NoPen))
        column.setZValue(2)
        self.scene().addItem(column)
        # the actions: in a frame kept in view (placeFlow) right of the steps' column, which hides (and stops clicks and hovers on)
        # what scrolls out of it; inside it, the actions scroll left and right, but not up and down
        frame = QGraphicsRectItem()
        frame.setPen(QPen(Qt.NoPen))
        frame.setFlag(QGraphicsItem.ItemClipsChildrenToShape)
        self.scene().addItem(frame)
        content = QGraphicsRectItem(frame)
        content.setPen(QPen(Qt.NoPen))
        # a line between the steps' column and the actions, kept in view with the frame
        divider = QGraphicsLineItem(frame)
        divider.setPen(QPen(QColor("#3a3d42"), 1))

        def addText(text, color, left, top, parent, elide=None):
            item = QGraphicsSimpleTextItem(text, parent)
            item.setBrush(QColor(color))
            if elide is not None:
                shown = QFontMetrics(item.font()).elidedText(text, Qt.ElideRight, int(elide))
                if shown != text: item.setText(shown); item.setToolTip(text)
            item.setPos(left + 2, top)
            return item

        # the first column's top rows, staying in view as its steps scroll: the back box, the pipeline's name, the steps' heading,
        # and Save and Revert
        y = self.MARGIN
        backBox = _pglBackBox(*back)
        backBox.WIDTH = width
        backBox.setParentItem(column); backBox.setPos(x, y)
        y += backBox.HEIGHT + self.VGAP + 4
        title = addText(heading, "#eaecef", x, y, column, elide=width - 4)
        y += title.boundingRect().height() + 2
        stepsTitle = addText(stepsHeading, "#9aa0a6", x, y, column, elide=width - 4)
        y += stepsTitle.boundingRect().height() + self.VGAP
        half, what = (width - self.VGAP) / 2, "the pipeline"
        buttons = (_pglButtonBox("save", "Save", f"Save {what} in the database" if changed else f"{what.capitalize()} is saved", half, enabled=changed, highlighted=changed),
                   _pglButtonBox("revert", "Revert", f"Go back to {what} as saved" if changed else f"{what.capitalize()} is as saved", half, enabled=changed))
        for index, button in enumerate(buttons):
            button.HEIGHT = backBox.HEIGHT
            button.setParentItem(column); button.setPos(x + index * (half + self.VGAP), y)
        y += backBox.HEIGHT + self.VGAP + 4
        pinned = [backBox, title, stepsTitle, *buttons]

        # the steps: down from each to the next, with a _pglGapTarget over each arrow (at the index of the step below)
        previous = None
        for box in steps:
            box.WIDTH = width
            box.setParentItem(column); box.setPos(x, y)
            if box.key is not None and box.key == selected: box.setSelected(True)
            if previous is not None:
                middle = x + width / 2
                self.addArrow([QPointF(middle, previous.y() + previous.HEIGHT), QPointF(middle, y - 1)], QColor("#8b9099"), parent=column)
                gap = _pglGapTarget(box.index, width, y - previous.y() - previous.HEIGHT)
                gap.setParentItem(column); gap.setPos(x, previous.y() + previous.HEIGHT)
            previous = box
            y += box.HEIGHT + self.STEP
        stepsBottom = y

        # the actions' heading and dropdown, at the top of the second column
        left = x + width + self.COLUMNGAP
        top = self.MARGIN
        item = addText(actionsHeading, "#9aa0a6", left, top, content, elide=width - 4)
        top += item.boundingRect().height() + self.VGAP
        menuBox = _pglMenuBox(width, menu[0], menu[1])
        menuBox.choices, menuBox.current = menu[2], menu[3]
        menuBox.setParentItem(content); menuBox.setPos(left, top)
        top += menuBox.HEIGHT + self.VGAP + 4
        # the actions, and each group's heading (with a line above it, but for the first in a column)
        pieces = []
        for piece in actions:
            if isinstance(piece, str):
                line = QGraphicsLineItem(0, 0, width, 0, content)
                line.setPen(QPen(QColor("#5f6368"), 1)); line.setZValue(-1)
                pieces.append(("heading", addText(piece, "#9aa0a6", 0, 0, content), line))
                continue
            piece.WIDTH = width
            piece.setParentItem(content)
            if piece.key is not None and piece.key == selected: piece.setSelected(True)
            pieces.append(("box", piece, None))
        self.flow = dict(column=column, frame=frame, content=content, divider=divider, pieces=pieces, left=left, top=top,
                         frameLeft=x + width + self.COLUMNGAP / 2, stepsBottom=stepsBottom, right=left + width, height=None)
        self.pinTop(pinned)
        # the band behind the pinned rows covers the steps' column only, moving with it
        self.pinnedWidth = self.flow["frameLeft"]
        self.pinnedBand.setParentItem(column)
        self.dropTypes = (_pglSlotBox, _pglStepBox, _pglGapTarget)
        self.flowActions()

    # =====================================================================
    def flowActions(self):
        """Lay out a pipeline's actions (setPipeline) top to bottom in columns as tall as the view, starting another where the
        next would not fit (a group's heading with at least its first action), then size the drawing to them and the steps."""
        flow = self.flow
        height = self.viewport().height()
        flow["height"] = height
        bottom = max(height - self.MARGIN, flow["top"] + 1)
        x, y, columnTop = flow["left"], flow["top"], flow["top"]
        for index, (kind, item, line) in enumerate(flow["pieces"]):
            if kind == "heading":
                below = flow["pieces"][index + 1][1] if index + 1 < len(flow["pieces"]) and flow["pieces"][index + 1][0] == "box" else None
                need = 8 + item.boundingRect().height() + 2 + self.VGAP + (below.HEIGHT if below is not None else 0)
                if y + need > bottom and y > columnTop: x, y = x + self.SESSIONWIDTH + self.HGAP / 2, columnTop
                # a line between groups, but none above a group heading a column
                line.setVisible(y > columnTop)
                if y > columnTop:
                    line.setPos(x, y + 3)
                    y += 8
                item.setPos(x + 2, y + 2)
                y += 2 + item.boundingRect().height() + self.VGAP
                continue
            if y + item.HEIGHT > bottom and y > columnTop: x, y = x + self.SESSIONWIDTH + self.HGAP / 2, columnTop
            item.setPos(x, y)
            y += item.HEIGHT + self.VGAP
        flow["right"] = x + self.SESSIONWIDTH
        self.fitScene()

    # =====================================================================
    def fitScene(self):
        """For a pipeline being edited: scroll left and right over the actions' columns, and up and down over the steps. For a run
        order scrolled on its own: up and down over the column beside it only."""
        if self.order is not None:
            self.scene().setSceneRect(QRectF(0, 0, self.order["right"] + self.MARGIN / 2, self.order["leftBottom"] + self.MARGIN))
            self.placePinned()
            self.placeOrder()
            return
        if self.leftColumn is not None:
            # measured without the column kept at the left, which spans the view
            self.leftColumn.setRect(QRectF())
            super().fitScene()
            self.placeLeft()
            return
        if self.flow is None: return super().fitScene()
        self.scene().setSceneRect(QRectF(0, 0, self.flow["right"] + self.MARGIN, self.flow["stepsBottom"] + self.MARGIN))
        self.placePinned()
        self.placeFlow()

    # =====================================================================
    def placeFlow(self, *_):
        """Keep a pipeline's steps' column at the left as the view scrolls left and right, and its actions at the top as it scrolls
        up and down, in the frame right of the steps that hides those scrolled behind them."""
        flow = self.flow
        if flow is None: return
        corner = self.mapToScene(0, 0)
        scrollX, scrollY = max(0.0, corner.x()), max(0.0, corner.y())
        viewport = self.viewport().size()
        sceneHeight = max(self.scene().sceneRect().height(), viewport.height())
        flow["column"].setX(scrollX)
        flow["column"].setRect(0, 0, flow["frameLeft"], sceneHeight)
        flow["frame"].setPos(scrollX, scrollY)
        flow["frame"].setRect(flow["frameLeft"], 0, max(0, viewport.width() - flow["frameLeft"]), viewport.height())
        flow["content"].setPos(-scrollX, 0)
        flow["divider"].setLine(flow["frameLeft"] + 0.5, 0, flow["frameLeft"] + 0.5, viewport.height())

    # =====================================================================
    def resizeEvent(self, event):
        """A pipeline's actions fill columns as tall as the view: laid out again when it changes. A run order scrolled on its own
        fills the view's height."""
        super().resizeEvent(event)
        self.placeOrder()
        if self.flow is None: return
        if self.viewport().height() != self.flow["height"]: self.flowActions()
        else: self.placeFlow()

    # =====================================================================
    def setColumns(self, left, right, *, back, heading, leftHeading, rightHeading, add=None, changed=False, what="the changes", selected=None, scrollKey=None):
        """Two columns under a back box and heading: boxes to drag (left; text
        there is a group's heading), ending with a dashed box (add: (text,
        tooltip)) if given; and beside them the boxes they are dragged onto
        (right), with arrows from each to the next. Save (green) and Revert,
        beside the back box, are enabled once what they save is changed.

        With scrollKey, the right column scrolls up and down on its own, apart
        from the left (placeOrder), and is kept where it was scrolled to when
        drawn again with the same scrollKey.
        """
        self.showMessage("")
        x, y = self.MARGIN, self.MARGIN
        rightX = x + self.SESSIONWIDTH + self.COLUMNGAP
        # the top row: the back box over the left column, and Save and Revert (half as wide each) over the right one
        backBox = _pglBackBox(*back)
        backBox.WIDTH = self.SESSIONWIDTH
        backBox.setPos(x, y)
        self.scene().addItem(backBox)
        half = (self.SESSIONWIDTH - self.VGAP) / 2
        buttons = (_pglButtonBox("save", "Save", f"Save {what} in the database" if changed else f"{what.capitalize()} is saved", half, enabled=changed, highlighted=changed),
                   _pglButtonBox("revert", "Revert", f"Go back to {what} as saved" if changed else f"{what.capitalize()} is as saved", half, enabled=changed))
        for index, button in enumerate(buttons):
            button.HEIGHT = backBox.HEIGHT
            button.setPos(rightX + index * (half + self.VGAP), y)
            self.scene().addItem(button)
        y += backBox.HEIGHT + self.VGAP + 4
        # the top rows (back, Save and Revert, the headings, and a column's dropdown) stay in view as the columns scroll
        pinned = [backBox, *buttons]

        def addText(text, color, left, top):
            item = QGraphicsSimpleTextItem(text)
            item.setBrush(QColor(color))
            item.setPos(left + 2, top)
            self.scene().addItem(item)
            pinned.append(item)
            return top + item.boundingRect().height() + self.VGAP
        y = addText(heading, "#eaecef", x, y)
        top = y
        # narrower boxes than elsewhere, so both columns fit beside the right pane
        for box in list(left) + list(right):
            if isinstance(box, _pglBox): box.WIDTH = self.SESSIONWIDTH

        # the left column: no order of its own, so no arrows
        y = addText(leftHeading, "#9aa0a6", x, top)
        sequence = list(left)
        if add is not None:
            addBox = _pglAddBox(*add)
            addBox.WIDTH = self.SESSIONWIDTH
            sequence.append(addBox)
        firstHeading = True
        if sequence and isinstance(sequence[0], _pglMenuBox): pinned.append(sequence[0])
        for box in sequence:
            if isinstance(box, str):
                # a line between groups, then the group's heading
                if not firstHeading:
                    line = self.scene().addLine(x, y + 3, x + self.SESSIONWIDTH, y + 3, QPen(QColor("#5f6368"), 1))
                    line.setZValue(-1)
                    y += 8
                firstHeading = False
                y = addText(box, "#9aa0a6", x, y + 2)
                pinned.pop()  # a group's heading scrolls with its group
                continue
            box.setPos(x, y)
            self.scene().addItem(box)
            if box.key is not None and box.key == selected: box.setSelected(True)
            y += box.HEIGHT + self.VGAP

        leftBottom = y
        # the right column: down from each box to the next; with scrollKey, in a frame kept in view (placeOrder), which hides (and stops
        # clicks and hovers on) what scrolls out of it, with a bar at its right showing where it is scrolled to
        y, previous, content = addText(rightHeading, "#9aa0a6", rightX, top), None, None
        if scrollKey is not None:
            frame = QGraphicsRectItem()
            frame.setPen(QPen(Qt.NoPen))
            frame.setFlag(QGraphicsItem.ItemClipsChildrenToShape)
            self.scene().addItem(frame)
            content = QGraphicsRectItem(frame)
            content.setPen(QPen(Qt.NoPen))
            bar = QGraphicsRectItem(frame)
            bar.setPen(QPen(Qt.NoPen)); bar.setBrush(QColor("#6b7078")); bar.setZValue(1)
        for box in right:
            box.setPos(rightX, y)
            if content is not None: box.setParentItem(content)
            else: self.scene().addItem(box)
            if box.key == selected: box.setSelected(True)
            if previous is not None:
                middle = rightX + box.WIDTH / 2
                self.addArrow([QPointF(middle, previous.y() + previous.HEIGHT), QPointF(middle, y - 1)], QColor("#8b9099"), parent=content)
            previous = box
            y += box.HEIGHT + self.STEP
        self.pinTop(pinned)
        if content is not None:
            # a little above the first box, so its selection outline shows
            self.order = dict(key=scrollKey, frame=frame, content=content, bar=bar, top=self.pinnedBottom - 2, bottom=y - self.STEP,
                              left=rightX - self.COLUMNGAP / 2, right=rightX + self.SESSIONWIDTH + self.MARGIN, leftBottom=max(leftBottom, self.pinnedBottom),
                              scroll=self.orderScrolls.get(scrollKey, 0.0), maximum=0.0)
        self.fitScene()

    # =====================================================================
    def setBoxes(self, boxes, *, back=None, heading=None, add=None, addFirst=False, chained=False, selected=None, message=None, branches=None):
        """Draw boxes top to bottom: under a back box (back: (text, tooltip)) and a
        heading, with a dashed box (add: (text, tooltip)) first or last, and
        arrows from each box to the next if chained. Selects the box whose key is
        selected; message is shown where the boxes would be (e.g. "Loading…").

        branches (one list of boxes per box, e.g. the run plans a study plan's
        session plan runs) are drawn in a column to the right of their box, with
        an arrow from it to each; the box is centered up and down on them.
        """
        self.showMessage("")
        self.dropTypes = ()
        x, y = self.MARGIN, self.MARGIN
        # the back box and heading stay in view as the boxes scroll
        pinned = []
        if back is not None:
            backBox = _pglBackBox(*back)
            backBox.setPos(x, y)
            self.scene().addItem(backBox)
            pinned.append(backBox)
            y += backBox.HEIGHT + self.VGAP + 4
        for text, color in ((heading, "#eaecef"), (message, "#9aa0a6")):
            if not text: continue
            item = QGraphicsSimpleTextItem(text)
            item.setBrush(QColor(color))
            item.setPos(x + 2, y)
            self.scene().addItem(item)
            if text is heading: pinned.append(item)
            y += item.boundingRect().height() + self.VGAP
        self.pinTop(pinned)
        addBox = _pglAddBox(*add) if add is not None else None
        sequence = list(boxes)
        branchOf = {id(box): list(held) for box, held in zip(boxes, branches or [])}
        if addBox is not None: sequence.insert(0 if addFirst else len(sequence), addBox)
        previous = None
        for box in sequence:
            # its branches' column, and the box centered on it
            held = branchOf.get(id(box), [])
            heldHeight = sum(item.HEIGHT for item in held) + self.VGAP * max(0, len(held) - 1)
            group = max(box.HEIGHT, heldHeight)
            boxY = y + (group - box.HEIGHT) / 2
            box.setPos(x, boxY)
            self.scene().addItem(box)
            if box.key is not None and box.key == selected: box.setSelected(True)
            # down from the box before (the members' order)
            if chained and previous is not None and box is not addBox and previous is not addBox:
                middle = x + box.WIDTH / 2
                self.addArrow([QPointF(middle, previous.y() + previous.HEIGHT), QPointF(middle, boxY - 1)], QColor("#8b9099"))
            # out of its right side, then up or down and in to each branch
            start, left, heldY = QPointF(x + box.WIDTH, boxY + box.HEIGHT / 2), x + box.WIDTH + self.BRANCHGAP, y + (group - heldHeight) / 2
            elbow = start.x() + self.BRANCHGAP / 2
            for item in held:
                item.setPos(left, heldY)
                self.scene().addItem(item)
                if item.key is not None and item.key == selected: item.setSelected(True)
                middle = heldY + item.HEIGHT / 2
                self.addArrow([start, QPointF(elbow, start.y()), QPointF(elbow, middle), QPointF(left - 1, middle)], QColor("#8b9099"))
                heldY += item.HEIGHT + self.VGAP
            previous = box
            y += group + (self.STEP if chained else self.VGAP)
        self.fitScene()


    # =====================================================================
    def setPucks(self, pucks, *, back, heading, selected=None, sessions=None):
        """A study's subjects: a puck each (pucks, _pglSubjectPuck), one per row down the first column, under the back
        box (back: (text, tooltip)) and heading. sessions (one list of boxes per puck, e.g. _pglPlannedSessionBox): to the
        right of its puck, left to right with arrows from each to the next; the pucks stay in view as the view scrolls
        left and right over them (keepLeft). Selects the box whose key is selected."""
        self.setBoxes([], back=back, heading=heading)
        self.pucks = dict(items=list(pucks))
        y, gap, arrow = self.contentBounds().bottom() + self.VGAP + 6, 10, QColor("#8b9099")
        left = self.MARGIN + _pglSubjectPuck.WIDTH + self.BRANCHGAP / 2
        for puck, row in zip(self.pucks["items"], list(sessions or []) + [[]] * len(self.pucks["items"])):
            self.scene().addItem(puck)
            height = max([_pglSubjectPuck.HEIGHT] + [box.HEIGHT for box in row])
            puck.setPos(self.MARGIN, y + (height - _pglSubjectPuck.HEIGHT) / 2)
            if puck.key is not None and puck.key == selected: puck.setSelected(True)
            x, start = left, QPointF(self.MARGIN + _pglSubjectPuck.WIDTH, y + height / 2)
            for box in row:
                box.setPos(x, y + (height - box.HEIGHT) / 2)
                self.scene().addItem(box)
                if box.key is not None and box.key == selected: box.setSelected(True)
                self.addArrow([start, QPointF(x - 1, start.y())], arrow)
                start, x = QPointF(x + box.WIDTH, start.y()), x + box.WIDTH + self.BRANCHGAP / 2
            y += height + gap
        if sessions: self.keepLeft(self.pucks["items"], self.MARGIN + _pglSubjectPuck.WIDTH + 6)
        self.fitScene()

    # =====================================================================
    def setSubjectSessions(self, puck, columns, *, back, heading, selected=None):
        """A study's subject and their sessions: the subject's puck (puck, _pglSubjectPuck) at the top left, under the back
        box (back: (text, tooltip)) and heading, and a column per session (columns: (its box, its runs' boxes)) to its
        right, left to right with arrows from each session to the next, its runs down from it in order. The puck stays in
        view as the view scrolls left and right (keepLeft). Selects the boxes whose key is selected."""
        self.setBoxes([], back=back, heading=heading)
        top, arrow = self.contentBounds().bottom() + self.VGAP + 6, QColor("#8b9099")
        self.scene().addItem(puck)
        puck.setPos(self.MARGIN, top)
        if puck.key is not None and puck.key == selected: puck.setSelected(True)
        width = self.SESSIONWIDTH
        x, start = self.MARGIN + _pglSubjectPuck.WIDTH + self.BRANCHGAP / 2, QPointF(self.MARGIN + _pglSubjectPuck.WIDTH, top + _pglSubjectPuck.HEIGHT / 2)
        for box, runs in columns:
            for item in [box] + list(runs): item.WIDTH = width
            box.setPos(x, top + (_pglSubjectPuck.HEIGHT - box.HEIGHT) / 2)
            self.scene().addItem(box)
            if box.key is not None and box.key == selected: box.setSelected(True)
            self.addArrow([start, QPointF(x - 1, start.y())], arrow)
            start = QPointF(x + width, start.y())
            # its runs, down from it
            previous, y, middle = box, box.y() + box.HEIGHT + self.STEP, x + width / 2
            for run in runs:
                run.setPos(x, y)
                self.scene().addItem(run)
                if run.key is not None and run.key == selected: run.setSelected(True)
                self.addArrow([QPointF(middle, previous.y() + previous.HEIGHT), QPointF(middle, y - 1)], arrow)
                previous, y = run, y + run.HEIGHT + self.STEP
            x += width + self.BRANCHGAP / 2
        self.keepLeft([puck], self.MARGIN + _pglSubjectPuck.WIDTH + 6)
        self.fitScene()

    # =====================================================================
    def keepLeft(self, items, width):
        """Keep items (already in the scene, e.g. a study's subjects) at the left of the view as it scrolls left and right, in a column width wide
        (placeLeft) whose background hides what scrolls under it; they scroll up and down with the rest. So too the top rows pinned (the back
        box and heading)."""
        column = QGraphicsRectItem()
        column.setPen(QPen(Qt.NoPen))
        column.setBrush(self.backgroundBrush())
        column.setZValue(2)
        self.scene().addItem(column)
        for item in items: item.setParentItem(column)
        self.leftColumn, self.leftColumnWidth = column, width
        self.leftPinned = [(item, item.x()) for item, _ in self.pinned]
        self.placeLeft()

    # =====================================================================
    def placeLeft(self, *_):
        """Put the column kept at the left (keepLeft) at the left of the view as it is scrolled now, as tall as the view."""
        column = self.leftColumn
        if column is None: return
        corner = self.mapToScene(0, 0)
        column.setX(max(0.0, corner.x()))
        column.setRect(0, max(0.0, corner.y()), self.leftColumnWidth, self.viewport().height())
        for item, x in self.leftPinned: item.setX(x + max(0.0, corner.x()))


###########################################################################
# Stimulus viewer: the image each trial of a task showed
###########################################################################
class _pglStimulusViewer(QWidget):
    """The images a task's stimulus database (task.stimulusDatabase) showed, trial by trial, as the volume viewer steps through frames.

    A slider (with a play button, the trial number and a speed) chooses the
    trial; its image is shown above two lines (fixed width, so they keep
    still from trial to trial) saying which image it is, from where, which
    showing of it this was, and when the trial was completed. Left and
    right arrows step, and space plays. Images load on a thread of their
    own: the chosen trial's first, then the next few, then all the others
    in the order they were shown (up to BACKGROUND_BYTES of them); each is
    kept once loaded.
    """
    imageLoaded = Signal(int, object, str)
    # largest width and height the images are shown at
    IMAGE_SIZE = 440
    # trials loaded ahead of the one shown
    PREFETCH = 6
    # images loaded in the background (before they are needed) stop at about this much memory
    BACKGROUND_BYTES = 1536 * 1024 * 1024
    RATES = (("1 / s", 1000), ("2 / s", 500), ("4 / s", 250), ("8 / s", 125))

    # =====================================================================
    def __init__(self, database, trials, zone=None, parent=None):
        from .pglVolumeViewer import _pglSliderRow
        super().__init__(parent)
        self.database, self.trials, self.zone = database, trials, zone
        # loaded images, why others could not be, and what each image is (size, mode, format, color tags)
        self.pixmaps, self.problems, self.info = {}, {}, {}
        self.setFocusPolicy(Qt.StrongFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(6)
        self.image = QLabel()
        self.image.setObjectName("stimulusImage")
        self.image.setFixedSize(self.IMAGE_SIZE, self.IMAGE_SIZE)
        self.image.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.image, alignment=Qt.AlignLeft)
        # two lines in a fixed width font, each field as wide as its widest in the run
        self.caption = QLabel()
        self.caption.setObjectName("runPrint")
        self.caption.setTextFormat(Qt.PlainText)
        self.caption.setTextInteractionFlags(Qt.TextSelectableByMouse)
        font = QFont(["Menlo", "Monaco", "monospace"])
        font.setPixelSize(_pglTextSize(12))
        self.caption.setFont(font)
        shown = [trial for trial in trials if not trial["blank"]]
        self.widths = {"trial": len(str(max((trial["trialNum"] for trial in trials), default=0))),
                       "name": max((len(trial["name"]) for trial in shown), default=0),
                       "number": len(str(max((trial["stimulusNum"] for trial in shown), default=0))),
                       "source": max((len(trial.get("source") or "") for trial in shown), default=0),
                       "count": len(str(max((trial.get("presentation", (1, 1))[1] for trial in shown), default=1))),
                       "elapsed": len(f"{max((trial['elapsed'] or 0 for trial in trials), default=0):.1f}")}
        layout.addWidget(self.caption)
        self.rate = QComboBox()
        for label, interval in self.RATES: self.rate.addItem(label, interval)
        self.rate.setCurrentIndex(1)
        self.rate.setToolTip("Trials shown per second while playing")
        self.rate.currentIndexChanged.connect(lambda index: self.timer.setInterval(self.rate.currentData()))
        self.slider = _pglSliderRow("Trial", play=True, extra=self.rate)
        self.slider.label.setFixedWidth(60)
        # "of 120" needs less room than the volume viewer keeps for scan names
        self.slider.ofLabel.setFixedWidth(self.slider.ofLabel.fontMetrics().horizontalAdvance(f"of {len(trials)}") + 12)
        self.slider.valueChanged.connect(self.showTrial)
        self.slider.playToggled.connect(self.play)
        layout.addWidget(self.slider)
        # how many of the images have loaded (they go on loading in the background)
        self.order = list(dict.fromkeys(trial["stimulusNum"] for trial in shown))
        self.loadStatus = QLabel()
        self.loadStatus.setObjectName("sliderEnd")
        layout.addWidget(self.loadStatus)
        self.timer = QTimer(self)
        self.timer.setInterval(self.rate.currentData())
        self.timer.timeout.connect(self.step)
        # the image thread: the stimulus numbers wanted, the most wanted last (it outlives this widget only until it next wakes)
        self.wanted, self.wantedLock, self.wake, self.closed = [], Lock(), Event(), {"closed": False}
        closed, wake = self.closed, self.wake
        self.destroyed.connect(lambda *_: (closed.update(closed=True), wake.set()))
        self.imageLoaded.connect(self.receiveImage, Qt.QueuedConnection)
        self.slider.setState(0, len(trials), of=f"of {len(trials)}")
        self.showTrial(0)
        self.updateLoadStatus()
        self.wake.set()
        Thread(target=self.loadImages, name="pglStimulusImages", daemon=True).start()

    # =====================================================================
    def loadImages(self):
        """Thread: load the wanted images (the most recently wanted first), and otherwise the rest in the order they were shown, sending each as a QImage (imageLoaded)."""
        done, loadedBytes = set(), 0
        while True:
            if self.closed["closed"]: return
            with self.wantedLock:
                number = None
                while self.wanted and number is None:
                    candidate = self.wanted.pop()
                    if candidate not in done: number = candidate
                # nothing wanted now: the next image not yet loaded, while there is memory for it
                if number is None and loadedBytes < self.BACKGROUND_BYTES: number = next((candidate for candidate in self.order if candidate not in done), None)
                if number is None: self.wake.clear()
            if number is None:
                self.wake.wait()
                continue
            done.add(number)
            image, info, problem = None, None, ""
            try:
                # loading an image prints where it is read from: keep that out of the viewer's output
                stimulus = self.database.stimuli[number]
                with _pglThreadOutput.capture(StringIO()):
                    original = stimulus.img
                info = self.imageInfo(stimulus, original)
                picture = original.convert("RGBA")
                image = QImage(picture.tobytes("raw", "RGBA"), picture.width, picture.height, 4 * picture.width, QImage.Format_RGBA8888).copy()
                loadedBytes += 4 * picture.width * picture.height
            except Exception as error:
                problem = f"Could not load image {number}: {pglMessages.formatError(error)}"
            if self.closed["closed"]: return
            try:
                self.imageLoaded.emit(number, (image, info), problem)
            except RuntimeError:
                return  # the viewer has closed

    # =====================================================================
    def want(self, trialIndex):
        """Ask the image thread for a trial's image and the next few (the trial's first)."""
        numbers = []
        for index in list(range(trialIndex + self.PREFETCH, trialIndex, -1)) + [trialIndex]:
            if 0 <= index < len(self.trials) and not self.trials[index]["blank"]: numbers.append(self.trials[index]["stimulusNum"])
        numbers = [number for number in numbers if number not in self.pixmaps and number not in self.problems]
        if not numbers: return
        with self.wantedLock:
            self.wanted = [number for number in self.wanted if number not in numbers] + numbers
            self.wake.set()

    # =====================================================================
    @Slot(int, object, str)
    def receiveImage(self, number, loaded, problem):
        """An image has loaded (loaded: (QImage, its info)): keep it, and show it if its trial is shown."""
        image, info = loaded
        if info is not None: self.info[number] = info
        if image is not None: self.pixmaps[number] = QPixmap.fromImage(image)
        else: self.problems[number] = problem
        self.updateLoadStatus()
        trial = self.trials[self.slider.slider.value()]
        if not trial["blank"] and trial["stimulusNum"] == number: self.showTrial(self.slider.slider.value())

    # =====================================================================
    # bits per channel of PIL image modes
    MODE_BITS = {"1": 1, "L": 8, "LA": 8, "P": 8, "PA": 8, "RGB": 8, "RGBA": 8, "RGBX": 8, "CMYK": 8, "YCbCr": 8, "LAB": 8, "HSV": 8, "I;16": 16, "I;16B": 16, "I;16L": 16, "I": 32, "F": 32}

    # =====================================================================
    @classmethod
    def imageInfo(cls, stimulus, picture):
        """Thread: what an image is, as a line (fixed width fields): its size, mode and bits, file format and size, and the color tags it carries."""
        size = f"{picture.width:>5} x {picture.height:<5}"
        bits = cls.MODE_BITS.get(picture.mode)
        mode = f"{picture.mode} {bits}-bit" if bits else picture.mode
        fileText = picture.format or "image"
        try:
            if stimulus.filesystem is not None and stimulus.filename: fileText += f" {_pglCache.formatBytes(stimulus.filesystem.size(stimulus.filename))}"
        except Exception:
            pass
        # its color: an embedded ICC profile, else PNG sRGB, gamma or chromaticity tags, else none
        info, tags = picture.info or {}, []
        if info.get("icc_profile"):
            try:
                from io import BytesIO
                from PIL import ImageCms
                description = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(info["icc_profile"]))).strip()
                tags.append(f"ICC profile {description!r}")
            except Exception:
                tags.append("an ICC profile (unreadable)")
        if "srgb" in info: tags.append("sRGB tag")
        # a PNG gAMA chunk stores the inverse of the decoding gamma (0.45455 for 2.2)
        if info.get("gamma"): tags.append(f"gamma {1 / info['gamma']:.2f} (gAMA {info['gamma']:.5g})")
        if info.get("chromaticity"): tags.append("chromaticity tag")
        color = ", ".join(tag for tag in tags if tag) or "no color profile or tags (untagged)"
        return f"Image {size} · {mode:<11} · {fileText:<12} · {color}"

    # =====================================================================
    def updateLoadStatus(self):
        """Say how many of the images have loaded, and how many could not be."""
        text = f"Images loaded: {len(self.pixmaps)} of {len(self.order)}"
        if self.problems: text += f" ({len(self.problems)} could not be loaded)"
        self.loadStatus.setText(text)

    # =====================================================================
    def showTrial(self, index):
        """Show a trial: its image (or that it was blank) and what it was."""
        if not 0 <= index < len(self.trials): return
        trial = self.trials[index]
        if trial["blank"]:
            self.image.setPixmap(QPixmap())
            self.image.setText("Blank trial\n(no image)")
        elif trial["stimulusNum"] in self.pixmaps:
            self.image.setPixmap(self.pixmaps[trial["stimulusNum"]].scaled(self.IMAGE_SIZE, self.IMAGE_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.image.setPixmap(QPixmap())
            self.image.setText(self.problems.get(trial["stimulusNum"], "Loading the image…"))
        self.caption.setText(self.describe(trial))
        self.want(index)

    # =====================================================================
    def describe(self, trial):
        """Two lines, each field padded to its widest in the run: what a trial showed (and which showing of it), and when it was completed."""
        widths = self.widths
        first = f"Trial {trial['trialNum']:>{widths['trial']}} of {len(self.trials)} · "
        # what it showed: the image, its number in the run's stimuli, and where it came from
        imageWidth = widths["name"] + len(" · image ") + widths["number"] + (len(" · ") + widths["source"] if widths["source"] else 0)
        presentationWidth = len("Presentation ") + 2 * widths["count"] + len(" of ")
        if trial["blank"]:
            first += f"{'Blank (no image)':<{imageWidth}}"
            second = f"{'Blank trial':<{presentationWidth}}"
        else:
            what = f"{trial['name']:<{widths['name']}} · image {trial['stimulusNum']:>{widths['number']}}"
            if widths["source"]: what += f" · {trial.get('source') or '':<{widths['source']}}"
            first += what
            showing, count = trial.get("presentation", (1, 1))
            presentation = f"Presentation {showing:>{widths['count']}} of {count}"
            second = f"{presentation:<{presentationWidth}}"
        second += f" · {trial['status']}"
        if trial["completedAt"]:
            try:
                completed = datetime.fromisoformat(trial["completedAt"])
                completed = completed.astimezone(self.zone) if self.zone is not None else completed.astimezone()
                second += f" at {completed:%H:%M:%S}.{completed.microsecond // 10000:02d}"
                if trial.get("elapsed") is not None: second += f", {trial['elapsed']:>{widths['elapsed']}.1f} s after the first trial"
            except ValueError:
                second += f" at {trial['completedAt']}"
        # what the image itself is, once it has loaded
        if trial["blank"]: third = ""
        else: third = self.info.get(trial["stimulusNum"]) or ("Image " + self.problems.get(trial["stimulusNum"], "loading…"))
        return f"{first}\n{second}\n{third}"

    # =====================================================================
    def step(self):
        """Playing: the next trial, stopping at the last."""
        index = self.slider.slider.value() + 1
        if index >= len(self.trials):
            self.play(False)
            return
        self.slider.slider.setValue(index)

    # =====================================================================
    def play(self, playing):
        """Start or stop stepping through the trials (from the first if at the last)."""
        self.slider.setPlaying(playing)
        if not playing:
            self.timer.stop()
            return
        if self.slider.slider.value() >= len(self.trials) - 1: self.slider.slider.setValue(0)
        self.timer.start()

    # =====================================================================
    def keyPressEvent(self, event):
        """Left and right arrows step through the trials; space plays."""
        if event.key() in (Qt.Key_Left, Qt.Key_Right):
            self.play(False)
            self.slider.slider.setValue(self.slider.slider.value() + (1 if event.key() == Qt.Key_Right else -1))
        elif event.key() == Qt.Key_Space:
            self.play(not self.timer.isActive())
        else:
            super().keyPressEvent(event)


###########################################################################
# Database viewer
###########################################################################
class _pglNewPipelineDialog(QDialog):
    """A new pipeline's name and description (OK once it has a name), under a note saying what it is for."""
    NOTE = "A pipeline is a recipe of configured actions, run on a session in order. Name it here, then drag actions into its steps."

    # =====================================================================
    def __init__(self, parent=None, *, name="", description="", title="New pipeline", note=None):
        from PySide6.QtWidgets import QDialogButtonBox, QFormLayout, QPlainTextEdit
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        note = QLabel(note or self.NOTE)
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.nameField = QLineEdit(name)
        self.nameField.setPlaceholderText("unique among the pipelines")
        self.descriptionField = QPlainTextEdit(description)
        self.descriptionField.setPlaceholderText("what it is for")
        self.descriptionField.setFixedHeight(70)
        form.addRow("Name", self.nameField)
        form.addRow("Description", self.descriptionField)
        layout.addLayout(form)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.nameField.textChanged.connect(self.updateButtons)
        self.updateButtons()

    # =====================================================================
    def updateButtons(self, *_):
        from PySide6.QtWidgets import QDialogButtonBox
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(bool(self.nameField.text().strip()))

    # =====================================================================
    def values(self):
        """(name, description) as entered, without surrounding spaces (description None if blank)."""
        return self.nameField.text().strip(), self.descriptionField.toPlainText().strip() or None


class _pglNewNotebookDialog(QDialog):
    """Edit in … (a session's menu): a green Edit in <code editor> button; where the notebook goes (useSessionCache, checked: the session's
    cache folder's notebooks/; else the folder in notebookLocation, chosen with …); and a row per notebook topic (pglSession.notebookTopics),
    each with a Help checkbox at its left (the topic's commands), the topic's button (light while either box is checked, dark while
    neither is; clicking it checks both or neither) and an Import checkbox at its right (what it imports). choices() and destination()
    say what was chosen, for pglSession.newNotebook."""
    GREEN = ("#238636", "#2ea043")
    # the usual palette: the dark background, the light text, and the borders
    DARK, LIGHT, BORDER = "#1e1f22", "#eaecef", "#3a3d42"

    # =====================================================================
    def __init__(self, sessionID, editorName, location, parent=None):
        from .pglSession import pglSession
        super().__init__(parent)
        self.setWindowTitle(f"New notebook for session {sessionID}")
        self.setMinimumWidth(460)
        self.editorName = editorName
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        self.editButton = QPushButton(f"Edit in {editorName}")
        self.editButton.setStyleSheet(_pglTextSizes(f"QPushButton {{ background-color: {self.GREEN[0]}; border: 1px solid {self.GREEN[1]}; color: #ffffff; border-radius: 6px; padding: 8px 20px; font-size: 13px; font-weight: bold; }}"
                                      f"QPushButton:hover {{ background-color: {self.GREEN[1]}; }} QPushButton:disabled {{ background-color: #2c2e32; border-color: #383b40; color: #8d9198; }}"))
        self.editButton.setDefault(True)
        self.editButton.clicked.connect(self.accept)
        layout.addWidget(self.editButton)

        # where it goes: the session's cache folder, else notebookLocation (its folder typed, or chosen with …)
        self.cacheBox = QCheckBox("useSessionCache")
        self.cacheBox.setChecked(True)
        self.cacheBox.setToolTip("Put the notebook in the session's cache folder (notebooks/), kept until the cache is cleared; uncheck to put it in notebookLocation")
        layout.addWidget(self.cacheBox)
        row = QHBoxLayout()
        self.locationLabel = QLabel("notebookLocation")
        self.locationField = QLineEdit(str(location or ""))
        self.locationField.setToolTip("The folder the notebook goes in when useSessionCache is unchecked")
        self.browseButton = QPushButton("…")
        self.browseButton.setFixedWidth(32)
        self.browseButton.setToolTip("Choose the folder")
        self.browseButton.clicked.connect(self.browse)
        row.addWidget(self.locationLabel)
        row.addWidget(self.locationField, 1)
        row.addWidget(self.browseButton)
        layout.addLayout(row)
        self.cacheBox.toggled.connect(self.syncLocation)
        self.locationField.textChanged.connect(self.syncLocation)

        # Help | the topic | Import, a row per topic
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setColumnStretch(1, 1)
        for column, text in ((0, "Help"), (2, "Import")):
            header = QLabel(text)
            header.setStyleSheet("color: #9aa0a6;")
            grid.addWidget(header, 0, column, Qt.AlignCenter)
        self.rows = []
        for number, (topic, label) in enumerate(pglSession.notebookTopics(), start=1):
            helpBox, importBox, topicButton = QCheckBox(), QCheckBox(), QPushButton(label)
            helpBox.setChecked(True); importBox.setChecked(True)
            what = label[0].lower() + label[1:]
            helpBox.setToolTip(f"List the commands to {what}, one per line, ready to copy into a cell")
            importBox.setToolTip(f"Import what is used to {what}")
            topicButton.setToolTip(f"Check or uncheck both Help and Import for {what}")
            topicButton.clicked.connect(lambda checked=False, helpBox=helpBox, importBox=importBox: self.toggleTopic(helpBox, importBox))
            for box in (helpBox, importBox): box.toggled.connect(lambda checked=False, button=topicButton, helpBox=helpBox, importBox=importBox: self.syncTopic(button, helpBox, importBox))
            grid.addWidget(helpBox, number, 0, Qt.AlignCenter)
            grid.addWidget(topicButton, number, 1)
            grid.addWidget(importBox, number, 2, Qt.AlignCenter)
            self.rows.append((topic, helpBox, importBox))
            self.syncTopic(topicButton, helpBox, importBox)
        layout.addLayout(grid)
        self.syncLocation()

    # =====================================================================
    def syncTopic(self, button, helpBox, importBox):
        """A topic's button: light (light background, dark text) while its Help or Import box is checked, dark while neither is."""
        on = helpBox.isChecked() or importBox.isChecked()
        background, text = (self.LIGHT, self.DARK) if on else (self.DARK, self.LIGHT)
        button.setStyleSheet(f"QPushButton {{ background-color: {background}; color: {text}; border: 1px solid {self.BORDER}; border-radius: 6px; padding: 5px 12px; }}")

    # =====================================================================
    def toggleTopic(self, helpBox, importBox):
        """The topic's button: uncheck both its boxes when either is checked, else check both."""
        on = not (helpBox.isChecked() or importBox.isChecked())
        helpBox.setChecked(on)
        importBox.setChecked(on)

    # =====================================================================
    def browse(self):
        """…: choose notebookLocation's folder."""
        from PySide6.QtWidgets import QFileDialog
        start = str(Path(self.locationField.text().strip() or "~").expanduser())
        chosen = QFileDialog.getExistingDirectory(self, "Choose the notebook's folder", start)
        if chosen: self.locationField.setText(chosen)

    # =====================================================================
    def syncLocation(self, *args):
        """notebookLocation is used (and editable) only while useSessionCache is unchecked; the green button needs a folder then."""
        useCache = self.cacheBox.isChecked()
        for widget in (self.locationLabel, self.locationField, self.browseButton): widget.setEnabled(not useCache)
        folder = self.locationField.text().strip()
        self.editButton.setEnabled(useCache or bool(folder))
        self.editButton.setToolTip(f"Write the notebook in the session's cache folder (notebooks/) and open it in {self.editorName}" if useCache else
                                   f"Write the notebook in {folder} and open it in {self.editorName}" if folder else "Type or choose notebookLocation's folder first")

    # =====================================================================
    def choices(self):
        """(imports, help): the topics whose Import and Help boxes are checked."""
        return [topic for topic, _, importBox in self.rows if importBox.isChecked()], [topic for topic, helpBox, _ in self.rows if helpBox.isChecked()]

    # =====================================================================
    def destination(self):
        """Where the notebook goes: None for the session's cache folder (useSessionCache), else notebookLocation's folder (a Path)."""
        if self.cacheBox.isChecked(): return None
        return Path(self.locationField.text().strip()).expanduser()


###########################################################################
# Accounts (pglAccounts.py): the Accounts page and its dialogs
###########################################################################
class _pglAccountDialog(QDialog):
    """A new account's name, display name, email and groups, or an existing one's (its name fixed)."""

    # =====================================================================
    def __init__(self, parent, groups, *, account=None, defaultGroups=()):
        from PySide6.QtWidgets import QDialogButtonBox, QFormLayout
        super().__init__(parent)
        self.setWindowTitle("New account" if account is None else f"Account {account['name']}")
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        shared = account is not None and account["shared"]
        note = QLabel("The account name is what its owner puts in the account field of their database settings: a SUNet ID, for example "
                      "(1 to 30 lower-case letters, digits, dots, dashes or underscores, starting with a letter). It gets a temporary password "
                      "to pass on, and is asked to choose its own when it first logs in." if account is None else
                      "The shared login: everyone who leaves the account field of their database settings empty. Its groups say what they may do." if shared else
                      "What the account is called, and the groups that say what it may do.")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.nameField = QLineEdit("" if account is None else account["name"])
        self.nameField.setPlaceholderText("e.g. jdoe")
        self.nameField.setReadOnly(account is not None)
        self.displayField = QLineEdit("" if account is None else account["displayName"])
        self.displayField.setPlaceholderText("e.g. Jane Doe")
        self.emailField = QLineEdit("" if account is None else account["email"])
        self.emailField.setPlaceholderText("e.g. jdoe@stanford.edu")
        form.addRow("Account", self.nameField)
        if not shared:
            form.addRow("Name", self.displayField)
            form.addRow("Email", self.emailField)
        groupBox = QWidget()
        groupLayout = QVBoxLayout(groupBox)
        groupLayout.setContentsMargins(0, 0, 0, 0)
        chosen = set(account["groups"]) if account is not None else set(defaultGroups)
        self.groupBoxes = []
        for group in groups:
            box = QCheckBox(group["name"])
            box.setChecked(group["name"] in chosen)
            box.setToolTip(group["description"] + (": " if group["description"] else "") + (", ".join(group["permissions"]) or "no permissions"))
            groupLayout.addWidget(box)
            self.groupBoxes.append(box)
        form.addRow("Groups", groupBox)
        layout.addLayout(form)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.nameField.textChanged.connect(self.updateButtons)
        self.updateButtons()

    # =====================================================================
    def updateButtons(self, *_):
        from PySide6.QtWidgets import QDialogButtonBox
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(bool(re.fullmatch(r"[a-z][a-z0-9_.-]{0,29}", self.nameField.text().strip())) or self.nameField.isReadOnly())

    # =====================================================================
    def values(self):
        """(name, displayName, email, groups) as entered (displayName and email None if blank)."""
        return (self.nameField.text().strip(), self.displayField.text().strip() or None, self.emailField.text().strip() or None,
                [box.text() for box in self.groupBoxes if box.isChecked()])


###########################################################################
class _pglNewPasswordDialog(QDialog):
    """A new password, entered twice (OK once both match)."""

    # =====================================================================
    def __init__(self, parent, note, *, title="Choose your password"):
        from PySide6.QtWidgets import QDialogButtonBox, QFormLayout
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(420)
        layout = QVBoxLayout(self)
        label = QLabel(note)
        label.setWordWrap(True)
        layout.addWidget(label)
        form = QFormLayout()
        self.passwordField, self.confirmField = QLineEdit(), QLineEdit()
        for field in (self.passwordField, self.confirmField): field.setEchoMode(QLineEdit.Password)
        form.addRow("New password", self.passwordField)
        form.addRow("Again", self.confirmField)
        layout.addLayout(form)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        for field in (self.passwordField, self.confirmField): field.textChanged.connect(self.updateButtons)
        self.updateButtons()

    # =====================================================================
    def updateButtons(self, *_):
        from PySide6.QtWidgets import QDialogButtonBox
        password = self.passwordField.text()
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(bool(password) and password == self.confirmField.text() and not any(character in password for character in "\r\n\x00"))

    # =====================================================================
    def password(self):
        return self.passwordField.text()


###########################################################################
class _pglAccountsPage(QWidget):
    """Accounts (in the workspace, Accounts in the view dropdown): who is logged in, the database's accounts and its groups,
    with buttons to change them (pglAccounts.py). Changes are made by the viewer (pglDatabaseViewer.accountsChange), with this
    login if it has the accounts permission, else with the database administrator login."""
    ACCOUNT_COLUMNS = ("Account", "Name", "Email", "Groups", "Status", "Last seen")

    # =====================================================================
    def __init__(self, viewer):
        from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget
        super().__init__()
        self.viewer = viewer
        self.accounts, self.groups, self.myAccount = [], [], None
        # while the tables are filled, their check boxes changing is not a change made here
        self.filling = False
        self.setObjectName("accountsPage")
        self.setStyleSheet(_pglTextSizes("""
            QWidget#accountsPage { background-color: #1e1f22; }
            QLabel#accountsHeading { color: #ffffff; font-weight: bold; font-size: 14px; }
            QLabel#accountsNote { color: #9aa0a6; }
            QTableWidget { background-color: #1e1f22; alternate-background-color: #24262a; color: #eaecef; gridline-color: #3a3d42; border: 1px solid #3a3d42; }
            QTableWidget::item:selected { background-color: #2f4a7a; }
            QHeaderView::section { background-color: #26282c; color: #b4b9c0; border: none; border-right: 1px solid #3a3d42; padding: 4px; }
            QPushButton { min-width: 0px; padding: 5px 12px; }
        """))
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        self.stack = QStackedWidget()
        outer.addWidget(self.stack)
        self.message = QLabel()
        self.message.setObjectName("accountsNote")
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignCenter)
        self.stack.addWidget(self.message)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.stack.addWidget(content)

        # who is logged in
        meRow = QHBoxLayout()
        self.meLabel = QLabel()
        self.meLabel.setTextFormat(Qt.RichText)
        self.meLabel.setWordWrap(True)
        meRow.addWidget(self.meLabel, 1)
        self.passwordButton = QPushButton("Change my password…")
        self.passwordButton.setToolTip("Choose a new password for the account you are logged in with (saved in the keychain)")
        self.passwordButton.clicked.connect(viewer.changeMyPassword)
        meRow.addWidget(self.passwordButton)
        # signed in with Stanford (the database profile's stanfordSignIn): end the sign-in
        self.signOutButton = QPushButton("Sign out")
        self.signOutButton.setToolTip("End your Stanford sign-in to this database: it can no longer log in, and you sign in again to use the database")
        self.signOutButton.clicked.connect(viewer.signOut)
        meRow.addWidget(self.signOutButton)
        layout.addLayout(meRow)
        self.adminNote = QLabel("This login cannot change accounts (it does not have the accounts permission): changes here use the database administrator login, and ask for its password.")
        self.adminNote.setObjectName("accountsNote")
        self.adminNote.setWordWrap(True)
        layout.addWidget(self.adminNote)

        # accounts
        heading = QLabel("Accounts")
        heading.setObjectName("accountsHeading")
        layout.addWidget(heading)
        self.accountTable = QTableWidget(0, len(self.ACCOUNT_COLUMNS))
        self.accountTable.setHorizontalHeaderLabels(self.ACCOUNT_COLUMNS)
        self.groupTable = QTableWidget(0, 0)
        for table in (self.accountTable, self.groupTable):
            table.setSelectionBehavior(QAbstractItemView.SelectRows)
            table.setSelectionMode(QAbstractItemView.SingleSelection)
            table.setEditTriggers(QAbstractItemView.NoEditTriggers)
            table.setAlternatingRowColors(True)
            table.verticalHeader().setVisible(False)
            table.horizontalHeader().setStretchLastSection(True)
            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            table.itemSelectionChanged.connect(self.updateButtons)
        self.accountTable.itemDoubleClicked.connect(lambda *_: self.editAccount())
        layout.addWidget(self.accountTable, 3)
        accountButtons = QHBoxLayout()
        self.newAccountButton = QPushButton("New account…")
        self.newAccountButton.clicked.connect(self.newAccount)
        self.editAccountButton = QPushButton("Edit…")
        self.editAccountButton.setToolTip("Change the account's name, email and groups (or double-click it)")
        self.editAccountButton.clicked.connect(self.editAccount)
        self.resetButton = QPushButton("Reset password…")
        self.resetButton.setToolTip("Give the account a new temporary password to pass on; it is asked to choose its own when it next logs in")
        self.resetButton.clicked.connect(self.resetPassword)
        self.enableButton = QPushButton("Disable")
        self.enableButton.clicked.connect(self.toggleEnabled)
        for button in (self.newAccountButton, self.editAccountButton, self.resetButton, self.enableButton): accountButtons.addWidget(button)
        accountButtons.addStretch(1)
        layout.addLayout(accountButtons)

        # signing in with Stanford (pglStanfordLoginService.py)
        heading = QLabel("Signing in with Stanford")
        heading.setObjectName("accountsHeading")
        layout.addWidget(heading)
        signInNote = QLabel("With this on, people whose database settings say Sign in with SUNet ID log in with their SUNet ID and Duo, in the browser, "
                            "instead of a password (each sign-in lasts 12 hours). Their account is the one linked to their SUNet ID, else the one named by it. "
                            "The database's login service must be set up on its server (pglStanfordLoginService).")
        signInNote.setObjectName("accountsNote")
        signInNote.setWordWrap(True)
        layout.addWidget(signInNote)
        signInRow = QHBoxLayout()
        self.signInBox = QCheckBox("People may sign in with their SUNet ID")
        self.createAccountsBox = QCheckBox("A first sign-in creates the account")
        self.createAccountsBox.setToolTip("Someone signing in with no account here gets one, named by their SUNet ID, in the group new accounts join (admins raise its permissions)")
        self.workgroupsField = QLineEdit()
        self.workgroupsField.setPlaceholderText("Stanford workgroups a person must be in (comma-separated; empty: anyone with a SUNet ID)")
        self.workgroupsField.setToolTip("e.g. psych:gardnerlab. Only workgroups Stanford releases to the sign-in count (registered with the eduperson_entitlement scope).")
        self.signInApplyButton = QPushButton("Apply")
        self.signInApplyButton.setToolTip("Change how people sign in to this database")
        self.signInApplyButton.clicked.connect(self.applySignIn)
        for widget in (self.signInBox, self.createAccountsBox): widget.toggled.connect(self.updateSignInButton)
        self.workgroupsField.textChanged.connect(self.updateSignInButton)
        signInRow.addWidget(self.signInBox)
        signInRow.addWidget(self.createAccountsBox)
        signInRow.addWidget(self.workgroupsField, 1)
        signInRow.addWidget(self.signInApplyButton)
        layout.addLayout(signInRow)
        self.signInSettings = None
        self.setSignIn(None)

        # groups
        heading = QLabel("Groups")
        heading.setObjectName("accountsHeading")
        layout.addWidget(heading)
        groupNote = QLabel("A group's accounts may do what its permissions allow (hover over a permission to see what). Check or uncheck one to change it.")
        groupNote.setObjectName("accountsNote")
        groupNote.setWordWrap(True)
        layout.addWidget(groupNote)
        self.groupColumns = ["Group", "Description", *pglDatabase.PERMISSIONS, "Accounts", "New accounts"]
        self.groupTable.setColumnCount(len(self.groupColumns))
        self.groupTable.setHorizontalHeaderLabels(self.groupColumns)
        for column, permission in enumerate(pglDatabase.PERMISSIONS, start=2):
            self.groupTable.horizontalHeaderItem(column).setToolTip(pglDatabase.PERMISSION_DESCRIPTIONS[permission])
        self.groupTable.itemChanged.connect(self.permissionToggled)
        layout.addWidget(self.groupTable, 2)
        groupButtons = QHBoxLayout()
        self.newGroupButton = QPushButton("New group…")
        self.newGroupButton.clicked.connect(self.newGroup)
        self.deleteGroupButton = QPushButton("Delete group…")
        self.deleteGroupButton.clicked.connect(self.deleteGroup)
        self.defaultGroupButton = QPushButton("New accounts join it")
        self.defaultGroupButton.setToolTip("Make the selected group the one new accounts join when none is chosen")
        self.defaultGroupButton.clicked.connect(self.makeDefault)
        for button in (self.newGroupButton, self.deleteGroupButton, self.defaultGroupButton): groupButtons.addWidget(button)
        groupButtons.addStretch(1)
        layout.addLayout(groupButtons)
        self.showMessage("")

    # =====================================================================
    def showMessage(self, text):
        """Show text in place of the tables (e.g. while they are read)."""
        self.message.setText(text)
        self.stack.setCurrentWidget(self.message)

    # =====================================================================
    def setContents(self, accounts, groups, myAccount):
        """Fill the page: the accounts and groups read (pglDatabase.getAccounts, getGroups), and the login's account (or None)."""
        from PySide6.QtWidgets import QTableWidgetItem
        self.accounts, self.groups, self.myAccount = accounts, groups, myAccount
        selectedAccount, selectedGroup = self.selectedAccount(), self.selectedGroup()
        self.filling = True
        try:
            # who is logged in
            if myAccount is None:
                self.meLabel.setText("Logged in with a login that is not an account here (e.g. the database administrator's).")
            else:
                who = "the shared login" if myAccount["shared"] else f"<b>{escape(myAccount['name'])}</b>" + (f" ({escape(myAccount['displayName'])})" if myAccount["displayName"] else "")
                myGroups = ", ".join(myAccount["groups"]) or "no groups"
                signIn = self.viewer.stanfordSignIn()
                until = f" · signed in with SUNet ID until {datetime.fromtimestamp(signIn['expiresAt']).strftime('%H:%M')}" if signIn is not None else ""
                self.meLabel.setText(f"Logged in as {who} · {escape(myGroups)} · may: {escape(', '.join(myAccount['permissions']) or 'nothing')}{until}")
            signedIn = self.viewer.stanfordSignIn() is not None
            # a sign-in has no password of its own to change
            self.passwordButton.setVisible(myAccount is not None and not myAccount["runLogin"] and not signedIn and (not myAccount["shared"] or "accounts" in myAccount["permissions"]))
            self.signOutButton.setVisible(signedIn)
            self.adminNote.setVisible(not self.canManage())

            self.accountTable.setRowCount(len(accounts))
            for row, account in enumerate(accounts):
                if account["shared"]: status = "Shared login · " + ("on" if account["enabled"] else "off")
                else: status = ("Active" if account["enabled"] else "Disabled") + (" · temporary password" if account["mustChangePassword"] and account["enabled"] else "")
                lastSeen = _pglBox.formatTime(account["lastSeen"].astimezone()) if account["lastSeen"] is not None else ""
                values = (account["name"], "Shared login" if account["shared"] else account["displayName"], account["email"], ", ".join(account["groups"]), status, lastSeen)
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if not account["enabled"]: item.setForeground(QColor("#7d838c"))
                    item.setToolTip(f"{account['name']}: may {', '.join(account['permissions']) or 'nothing'}" + (f"\nCreated by {account['createdBy']}" if account["createdBy"] else ""))
                    self.accountTable.setItem(row, column, item)
                if account["name"] == selectedAccount: self.accountTable.selectRow(row)

            self.groupTable.setRowCount(len(groups))
            for row, group in enumerate(groups):
                for column, name in enumerate(self.groupColumns):
                    if name in pglDatabase.PERMISSIONS:
                        item = QTableWidgetItem()
                        item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                        item.setCheckState(Qt.Checked if name in group["permissions"] else Qt.Unchecked)
                        item.setToolTip(pglDatabase.PERMISSION_DESCRIPTIONS[name])
                        item.setData(Qt.UserRole, (group["name"], name))
                    else:
                        value = {"Group": group["name"], "Description": group["description"], "Accounts": str(len(group["members"])), "New accounts": "✓" if group["isDefault"] else ""}[name]
                        item = QTableWidgetItem(value)
                        if name == "Accounts": item.setToolTip(", ".join(group["members"]) or "No accounts")
                        if name == "New accounts" and group["isDefault"]: item.setToolTip("New accounts join this group when none is chosen")
                    self.groupTable.setItem(row, column, item)
                if group["name"] == selectedGroup: self.groupTable.selectRow(row)
        finally:
            self.filling = False
        self.stack.setCurrentIndex(1)
        self.updateButtons()

    # =====================================================================
    def canManage(self):
        """Whether this login has the accounts permission (else changes use the database administrator login)."""
        return self.myAccount is not None and "accounts" in self.myAccount["permissions"]

    # =====================================================================
    def setSignIn(self, settings):
        """Show how people sign in (pglDatabase.getStanfordSignIn: enabled, createAccounts, workgroups), or None if not read."""
        self.signInSettings = settings
        with QSignalBlocker(self.signInBox), QSignalBlocker(self.createAccountsBox), QSignalBlocker(self.workgroupsField):
            self.signInBox.setChecked(bool(settings and settings["enabled"]))
            self.createAccountsBox.setChecked(bool(settings is None or settings["createAccounts"]))
            self.workgroupsField.setText(", ".join(settings["workgroups"]) if settings else "")
        for widget in (self.signInBox, self.createAccountsBox, self.workgroupsField): widget.setEnabled(settings is not None)
        self.updateSignInButton()

    # =====================================================================
    def signInChoices(self):
        """The sign-in choices as shown: (enabled, createAccounts, workgroups)."""
        workgroups = sorted({name.strip() for name in self.workgroupsField.text().split(",") if name.strip()})
        return self.signInBox.isChecked(), self.createAccountsBox.isChecked(), workgroups

    # =====================================================================
    def updateSignInButton(self, *_):
        settings = self.signInSettings
        current = (settings["enabled"], settings["createAccounts"], sorted(settings["workgroups"])) if settings else None
        self.createAccountsBox.setEnabled(settings is not None and self.signInBox.isChecked())
        self.workgroupsField.setEnabled(settings is not None and self.signInBox.isChecked())
        self.signInApplyButton.setEnabled(settings is not None and self.signInChoices() != current)

    # =====================================================================
    def applySignIn(self):
        enabled, createAccounts, workgroups = self.signInChoices()
        self.viewer.accountsChange(lambda postgres, admin: pglDatabase._setStanfordSignIn(enabled, createAccounts=createAccounts, workgroups=workgroups, postgres=postgres, adminPassword=admin, askAdministrator=False))

    # =====================================================================
    def selectedAccount(self):
        row = self.accountTable.currentRow() if self.accountTable.selectedItems() else -1
        return self.accounts[row]["name"] if 0 <= row < len(self.accounts) else None

    # =====================================================================
    def selectedGroup(self):
        row = self.groupTable.currentRow() if self.groupTable.selectedItems() else -1
        return self.groups[row]["name"] if 0 <= row < len(self.groups) else None

    # =====================================================================
    def account(self, name):
        return next((account for account in self.accounts if account["name"] == name), None)

    # =====================================================================
    def updateButtons(self):
        account = self.account(self.selectedAccount())
        for button in (self.editAccountButton, self.resetButton, self.enableButton): button.setEnabled(account is not None)
        if account is not None and account["shared"]: self.enableButton.setText("Turn off shared login…" if account["enabled"] else "Turn on shared login")
        else: self.enableButton.setText("Enable" if account is not None and not account["enabled"] else "Disable…")
        group = next((group for group in self.groups if group["name"] == self.selectedGroup()), None)
        self.deleteGroupButton.setEnabled(group is not None and not group["isDefault"])
        self.defaultGroupButton.setEnabled(group is not None and not group["isDefault"])

    # =====================================================================
    def defaultGroups(self):
        return [group["name"] for group in self.groups if group["isDefault"]]

    # =====================================================================
    def newAccount(self):
        dialog = _pglAccountDialog(self, self.groups, defaultGroups=self.defaultGroups())
        if dialog.exec() != QDialog.Accepted: return
        name, displayName, email, groups = dialog.values()
        password = self.viewer.accountsChange(lambda postgres, admin: pglDatabase._createAccount(name, displayName=displayName, email=email, groups=groups, postgres=postgres, adminPassword=admin, askAdministrator=False))
        if password: self.viewer.showTemporaryPassword(f"Account {name} created", f"Pass this temporary password on to the owner of {name}. They put {name} in the account field of their database settings and this password in its password field, then choose their own when they first log in.", password)

    # =====================================================================
    def editAccount(self):
        account = self.account(self.selectedAccount())
        if account is None: return
        dialog = _pglAccountDialog(self, self.groups, account=account)
        if dialog.exec() != QDialog.Accepted: return
        name, displayName, email, groups = dialog.values()
        def change(postgres, admin):
            if not account["shared"] and (displayName or "", email or "") != (account["displayName"], account["email"]):
                if not pglDatabase._updateAccount(name, displayName=displayName, email=email, postgres=postgres, adminPassword=admin, askAdministrator=False): return False
            if sorted(groups) != sorted(account["groups"]):
                return pglDatabase._setAccountGroups(name, groups, postgres=postgres, adminPassword=admin, askAdministrator=False)
            return True
        self.viewer.accountsChange(change)

    # =====================================================================
    def resetPassword(self):
        account = self.account(self.selectedAccount())
        if account is None: return
        text = (f"Give the shared login {account['name']} a new password? Everyone using it then needs the new one." if account["shared"] else
                f"Give {account['name']} a new temporary password? Their present one stops working; they choose their own when they next log in.")
        if QMessageBox.question(self, "Reset password", text, QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Ok: return
        password = self.viewer.accountsChange(lambda postgres, admin: pglDatabase._resetAccountPassword(account["name"], postgres=postgres, adminPassword=admin, askAdministrator=False))
        if password: self.viewer.showTemporaryPassword(f"New password for {account['name']}", "Pass this password on: everyone using the shared login needs it." if account["shared"] else
                                                      f"Pass this temporary password on to the owner of {account['name']}; they choose their own when they next log in.", password)

    # =====================================================================
    def toggleEnabled(self):
        account = self.account(self.selectedAccount())
        if account is None: return
        enable = not account["enabled"]
        if not enable:
            text = (f"Turn off the shared login {account['name']}? Everyone then logs in with their own account; those using it are disconnected." if account["shared"] else
                    f"Disable {account['name']}? It can no longer log in, and its open connections and runs' logins end now. What it saved stays.")
            if QMessageBox.question(self, "Disable", text, QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Ok: return
        self.viewer.accountsChange(lambda postgres, admin: pglDatabase._setAccountEnabled(account["name"], enable, postgres=postgres, adminPassword=admin, askAdministrator=False))

    # =====================================================================
    def newGroup(self):
        dialog = _pglNewPipelineDialog(self, title="New group", note="A group gives its accounts permissions: check them in the group's row once it is made.")
        dialog.nameField.setPlaceholderText("unique among the groups")
        if dialog.exec() != QDialog.Accepted: return
        name, description = dialog.values()
        self.viewer.accountsChange(lambda postgres, admin: pglDatabase._createGroup(name, ["view"], description=description, postgres=postgres, adminPassword=admin, askAdministrator=False))

    # =====================================================================
    def deleteGroup(self):
        name = self.selectedGroup()
        if name is None: return
        if QMessageBox.question(self, "Delete group", f"Delete the group {name}? Its accounts leave it.", QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Ok: return
        self.viewer.accountsChange(lambda postgres, admin: pglDatabase._deleteGroup(name, postgres=postgres, adminPassword=admin, askAdministrator=False))

    # =====================================================================
    def makeDefault(self):
        name = self.selectedGroup()
        if name is None: return
        self.viewer.accountsChange(lambda postgres, admin: pglDatabase._setDefaultGroup(name, postgres=postgres, adminPassword=admin, askAdministrator=False))

    # =====================================================================
    def permissionToggled(self, item):
        """A permission's check box in a group's row: give the group that permission, or take it away."""
        if self.filling: return
        found = item.data(Qt.UserRole)
        if not found: return
        name, permission = found
        group = next((group for group in self.groups if group["name"] == name), None)
        if group is None: return
        permissions = set(group["permissions"])
        if item.checkState() == Qt.Checked: permissions.add(permission)
        else: permissions.discard(permission)
        if not self.viewer.accountsChange(lambda postgres, admin: pglDatabase._setGroupPermissions(name, sorted(permissions), postgres=postgres, adminPassword=admin, askAdministrator=False)):
            # not changed: back as it was
            self.filling = True
            try: item.setCheckState(Qt.Checked if permission in group["permissions"] else Qt.Unchecked)
            finally: self.filling = False


###########################################################################
# the look of the session metadata, notes and QA dialogs (over PGL's dark dialog style): light text on the dark dialog, grayed text
# still readable, and a QA state's button colored when it is the current one, even when it cannot be pressed
_SESSION_HISTORY_STYLE = """
    QLabel { color: #eaecef; background-color: #1e1f22; }
    QLabel#historyHint { color: #9aa0a6; background-color: #1e1f22; font-size: 12px; }
    QLabel#historyHeading { color: #ffffff; background-color: #1e1f22; font-weight: bold; }
    QPlainTextEdit { color: #eaecef; background-color: #2b2d31; border: 1px solid #3a3d42; border-radius: 6px; font-size: 13px; }
    QCheckBox { color: #eaecef; background-color: #1e1f22; }
    QPushButton:disabled { color: #9aa0a6; }
    QPushButton[buttonState="good"]:disabled { background-color: #2b4433; border: 1px solid #3d6447; color: #a9c9b1; }
"""


###########################################################################
class _pglSessionMetadataDialog(QDialog):
    """
    Edit metadata… (a session's menu): a checkpoint's name and its session's experiment name and subject ID, as text fields
    (several experiment names or subject IDs separated by commas), filled from pglDatabase.getSessionMetadata.

    submit(checkpointName, experimentName, subjectID) is called with what was entered when OK is pressed (confirming and making the
    edit: pglDatabaseViewer.submitSessionMetadata), and the dialog closes only if it returns True.
    """

    # =====================================================================
    def __init__(self, parent, sessionID, metadata, submit):
        from PySide6.QtWidgets import QDialogButtonBox, QFormLayout
        super().__init__(parent)
        self.submit = submit
        self.setWindowTitle(f"Edit metadata of checkpoint {sessionID}")
        self.setMinimumWidth(520)
        self.setPalette(_pglTraitsDialog._darkPalette())
        self.setStyleSheet(_pglTraitsDialog._darkStyle() + _pglTextSizes(_SESSION_HISTORY_STYLE))
        layout = QVBoxLayout(self)
        note = QLabel("The checkpoint name is this checkpoint's alone. The experiment name and subject ID belong to its session: an edit "
                      "changes them for its raw session and every checkpoint derived from it. Saved files keep their values; each edit "
                      "is kept with who made it and when, and can be reverted.", self)
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        unknown = pglDatabase.UNKNOWN_LABEL
        self.fields = {}
        for field in pglDatabase.METADATA_FIELDS:
            value = metadata[field] if field == "checkpointName" else ", ".join(metadata[field])
            line = QLineEdit(value or "", self)
            if field == "checkpointName": line.setPlaceholderText("No name")
            self.fields[field] = line
            form.addRow(pglDatabase.METADATA_LABELS[field], line)
            if field == "checkpointName": continue
            # how several values are taken: one for all runs, or as many as now, one for one
            current = metadata[field]
            name = pglDatabase._metadataLabel(field)
            hint = (f"One {name}, which every run gets, or {len(current)} separated by commas, which replace {', '.join(current)} one for one. "
                    if len(current) > 1 else f"Every run gets this {name}. ") + f"{unknown} for none."
            hintLabel = QLabel(hint, self)
            hintLabel.setObjectName("historyHint")
            hintLabel.setWordWrap(True)
            form.addRow("", hintLabel)
        layout.addLayout(form)
        if metadata.get("edits"):
            edited = QLabel("Edited before: Show metadata edits (in the checkpoint's menu) has every edit, and puts back the originals.", self)
            edited.setObjectName("historyHint")
            edited.setWordWrap(True)
            layout.addWidget(edited)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        buttons.button(QDialogButtonBox.Ok).setToolTip("Show the changes and ask before making them")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    # =====================================================================
    def accept(self):
        """OK: confirm and make the edit (submit), closing only once it is made or nothing changed."""
        if self.submit(*(self.fields[field].text() for field in pglDatabase.METADATA_FIELDS)): super().accept()


###########################################################################
class _pglMetadataEditsDialog(QDialog):
    """
    Show metadata edits… (a session's menu): a checkpoint's name, experiment name and subject ID now and originally, and every edit of
    them (pglDatabase.getSessionMetadata), with Revert to original… (revert: confirms and reverts, True if it did).

    read() reads the metadata again (after a revert), returning getSessionMetadata's dict or None.
    """

    # =====================================================================
    def __init__(self, parent, sessionID, metadata, read, revert, *, canRevert=True, revertTip=""):
        from PySide6.QtWidgets import QDialogButtonBox, QPlainTextEdit
        super().__init__(parent)
        self.read, self.revert, self.canRevert, self.revertTip = read, revert, canRevert, revertTip
        self.setWindowTitle(f"Metadata edits of checkpoint {sessionID}")
        self.resize(640, 420)
        self.setPalette(_pglTraitsDialog._darkPalette())
        self.setStyleSheet(_pglTraitsDialog._darkStyle() + _pglTextSizes(_SESSION_HISTORY_STYLE))
        layout = QVBoxLayout(self)
        # now, and originally (where it differs)
        self.values = QGridLayout()
        self.values.setColumnStretch(1, 1)
        self.valueLabels = {}
        for row, field in enumerate(pglDatabase.METADATA_FIELDS):
            name = QLabel(pglDatabase.METADATA_LABELS[field], self)
            name.setObjectName("historyHeading")
            value = QLabel(self)
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.values.addWidget(name, row, 0)
            self.values.addWidget(value, row, 1)
            self.valueLabels[field] = value
        layout.addLayout(self.values)
        layout.addSpacing(8)
        heading = QLabel("Edits, oldest first", self)
        heading.setObjectName("historyHeading")
        layout.addWidget(heading)
        self.history = QPlainTextEdit(self)
        self.history.setReadOnly(True)
        layout.addWidget(self.history, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        self.revertButton = buttons.addButton("Revert to original…", QDialogButtonBox.ActionRole)
        self.revertButton.clicked.connect(self.revertClicked)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.fill(metadata)

    # =====================================================================
    def fill(self, metadata):
        """Show metadata (getSessionMetadata's dict)."""
        original = metadata["original"]
        for field, label in self.valueLabels.items():
            now = metadata[field] if field == "checkpointName" else ", ".join(metadata[field])
            was = original[field] if field == "checkpointName" else ", ".join(original[field])
            label.setText((now or "(none)") + ("" if now == was else f"   (originally {was or '(none)'})"))
        lines = []
        for edit in metadata["edits"]:
            what = f"{pglDatabase.METADATA_LABELS[edit['field']]}: {edit['before'] or '(none)'} → {edit['after'] or '(none)'}"
            lines.append(" · ".join([pglDatabase._noteTime(edit["editedAt"]), edit["editedBy"] or "?", what + (" (put back the original)" if edit["reverted"] else ""), f"from checkpoint {edit['sessionID']}"]))
        self.history.setPlainText("\n".join(lines) if lines else "No edits.")
        self.revertButton.setEnabled(self.canRevert and metadata["edited"])
        self.revertButton.setToolTip(self.revertTip if not self.canRevert else "Put back the original name, experiment name and subject ID, after asking (kept as another edit)"
                                     if metadata["edited"] else "Nothing differs from the original")

    # =====================================================================
    def revertClicked(self):
        """Revert to original…: confirm and revert (revert), then show the metadata as it is now."""
        if not self.revert(): return
        metadata = self.read()
        if metadata is not None: self.fill(metadata)


###########################################################################
class _pglSessionNotesDialog(QDialog):
    """
    See notes (a click on a session box's notes corner): a checkpoint's notes, QA flags among them, one at a time with arrows and "Note k of N", each with who
    wrote it and when, opening at the newest. All notes also shows those on the other checkpoints of its session, each naming the
    checkpoint it is on; allNotes: open with it ticked (notes then holds them all).

    read(allNotes) reads them (pglDatabase.getSessionNotes), returning a list or None if they could not be read. New note… calls
    add() (asking for the note and adding it: pglDatabaseViewer.addSessionNote), and when it returns True the notes are read again,
    showing the newest; without add (None) it is disabled, with addTip saying why. Delete note… calls delete(note) for the note shown
    (asking first and deleting it: pglDatabaseViewer.deleteSessionNote), and when it returns True the notes are read again;
    canDelete(note) gives (whether this login may delete it, the button's tooltip).
    """

    # =====================================================================
    def __init__(self, parent, sessionID, notes, read, *, allNotes=False, add=None, addTip="", delete=None, canDelete=None):
        from PySide6.QtWidgets import QDialogButtonBox, QPlainTextEdit
        super().__init__(parent)
        self.sessionID, self.read, self.add, self.notes, self.index = sessionID, read, add, list(notes), len(notes) - 1
        self.delete, self.canDelete = delete, canDelete
        self.setWindowTitle(f"Notes on checkpoint {sessionID}")
        self.resize(560, 360)
        self.setPalette(_pglTraitsDialog._darkPalette())
        self.setStyleSheet(_pglTraitsDialog._darkStyle() + _pglTextSizes(_SESSION_HISTORY_STYLE))
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.previousButton = QPushButton("◀", self)
        self.previousButton.setToolTip("The note before")
        self.previousButton.clicked.connect(lambda: self.step(-1))
        self.position = QLabel(self)
        self.position.setObjectName("historyHeading")
        self.nextButton = QPushButton("▶", self)
        self.nextButton.setToolTip("The note after")
        self.nextButton.clicked.connect(lambda: self.step(1))
        for button in (self.previousButton, self.nextButton): button.setFixedWidth(_pglTextSize(44))
        self.allNotes = QCheckBox("All notes", self)
        self.allNotes.setToolTip("Also the notes on the other checkpoints of its lineage: its raw session and the checkpoints derived from it")
        with QSignalBlocker(self.allNotes): self.allNotes.setChecked(bool(allNotes))
        self.allNotes.toggled.connect(self.allNotesToggled)
        top.addWidget(self.previousButton)
        top.addWidget(self.position)
        top.addWidget(self.nextButton)
        top.addStretch(1)
        top.addWidget(self.allNotes)
        layout.addLayout(top)
        self.byline = QLabel(self)
        self.byline.setObjectName("historyHint")
        self.byline.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.byline)
        self.body = QPlainTextEdit(self)
        self.body.setReadOnly(True)
        layout.addWidget(self.body, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        newNote = buttons.addButton("New note…", QDialogButtonBox.ActionRole)
        newNote.setEnabled(add is not None)
        newNote.setToolTip(f"Write a note on checkpoint {sessionID}, kept with your name and the time" if add is not None else addTip)
        newNote.clicked.connect(self.newNote)
        self.deleteButton = buttons.addButton("Delete note…", QDialogButtonBox.ActionRole)
        self.deleteButton.clicked.connect(self.deleteNote)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.showNote()

    # =====================================================================
    def newNote(self):
        """New note…: the note asked for and added (add), then the notes read again, showing the newest."""
        if not self.add(): return
        notes = self.read(self.allNotes.isChecked())
        if notes is None: return
        self.notes, self.index = list(notes), len(notes) - 1
        self.showNote()

    # =====================================================================
    def deleteNote(self):
        """Delete note…: the note shown deleted after asking (delete), then the notes read again, showing the one now in its place."""
        if not self.notes or self.delete is None or not self.delete(self.notes[self.index]): return
        notes = self.read(self.allNotes.isChecked())
        if notes is None: return
        self.notes, self.index = list(notes), min(self.index, len(notes) - 1)
        self.showNote()

    # =====================================================================
    def step(self, by):
        """The arrows: the note before (by -1) or after (by 1)."""
        self.index = max(0, min(len(self.notes) - 1, self.index + by))
        self.showNote()

    # =====================================================================
    def allNotesToggled(self, checked):
        """All notes: read the notes again, this checkpoint's or its whole session's, and show the newest."""
        notes = self.read(checked)
        if notes is None:
            with QSignalBlocker(self.allNotes): self.allNotes.setChecked(not checked)
            return
        self.notes, self.index = list(notes), len(notes) - 1
        self.showNote()

    # =====================================================================
    def showNote(self):
        """The note at self.index: its number, who wrote it and when (and its QA flag, and its checkpoint if another), and its text."""
        count = len(self.notes)
        self.previousButton.setEnabled(self.index > 0)
        self.nextButton.setEnabled(self.index < count - 1)
        # Delete note…: for the note shown, when this login may delete it
        allowed, tip = (self.canDelete(self.notes[self.index]) if self.canDelete is not None else (True, "")) if count and self.delete is not None else (False, "No note to delete")
        self.deleteButton.setEnabled(allowed)
        self.deleteButton.setToolTip(tip)
        if not count:
            self.position.setText("No notes")
            self.byline.setText("")
            self.body.setPlainText("")
            return
        note = self.notes[self.index]
        self.position.setText(f"Note {self.index + 1} of {count}")
        parts = [f"Written by {note['writtenBy'] or '?'}", pglDatabase._noteTime(note["writtenAt"])]
        if note["qa"]: parts.insert(0, pglDatabase.QA_LABELS.get(note["qa"], f"QA {note['qa']}"))
        # with all notes, each names the checkpoint it is on
        if self.allNotes.isChecked() or note["sessionID"] != self.sessionID: parts.append(f"on checkpoint {note['sessionID']}")
        self.byline.setText(" · ".join(parts))
        self.body.setPlainText(note["text"] or "(no text)")


###########################################################################
class _pglSessionQADialog(QDialog):
    """
    QA (a click on a session box's QA mark, at its left edge): a checkpoint's QA flags at the top, one at a time with arrows and "QA flag
    k of N" (who set each, when, and its comment), opening at the latest; below, a full width button for each QA state
    (pglDatabase.QA_STATES, named by QA_LABELS), the state of the flag shown colored (its QA state then: the current one at the
    latest), each enabled when this login has the permission it needs (QA_PERMISSIONS).

    choose(state) is called when a button is pressed (asking for the flag's note, then adding it: pglDatabaseViewer.setSessionQA), and
    the dialog closes when it returns True.
    """

    # =====================================================================
    def __init__(self, parent, sessionID, flags, choose, *, permissions=None, deleted=False):
        from PySide6.QtWidgets import QDialogButtonBox, QPlainTextEdit
        super().__init__(parent)
        self.flags, self.index, self.choose = list(flags), len(flags) - 1, choose
        self.setWindowTitle(f"QA of checkpoint {sessionID}")
        self.resize(520, 440)
        self.setPalette(_pglTraitsDialog._darkPalette())
        self.setStyleSheet(_pglTraitsDialog._darkStyle() + _pglTextSizes(_SESSION_HISTORY_STYLE))
        layout = QVBoxLayout(self)
        # its QA flags, one at a time
        top = QHBoxLayout()
        self.previousButton = QPushButton("◀", self)
        self.previousButton.setToolTip("The QA flag before")
        self.previousButton.clicked.connect(lambda: self.step(-1))
        self.position = QLabel(self)
        self.position.setObjectName("historyHeading")
        self.nextButton = QPushButton("▶", self)
        self.nextButton.setToolTip("The QA flag after")
        self.nextButton.clicked.connect(lambda: self.step(1))
        top.addWidget(self.previousButton)
        top.addWidget(self.position)
        top.addWidget(self.nextButton)
        top.addStretch(1)
        layout.addLayout(top)
        self.byline = QLabel(self)
        self.byline.setObjectName("historyHint")
        self.byline.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.byline)
        self.body = QPlainTextEdit(self)
        self.body.setReadOnly(True)
        layout.addWidget(self.body, 1)
        # a button for each QA state; the state of the flag shown is colored as the external tools' installed ones are (showFlag)
        self.stateButtons = {}
        for state in pglDatabase.QA_STATES:
            permission = pglDatabase.QA_PERMISSIONS[state]
            allowed = permissions is not None and permission in permissions
            button = QPushButton(pglDatabase.QA_LABELS[state], self)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            button.setEnabled(allowed and not deleted)
            button.setToolTip("Undelete the session first" if deleted else f"Needs the {permission} permission (Accounts)" if not allowed else
                              f"Flag the checkpoint {pglDatabase.QA_LABELS[state]}, with a note")
            button.clicked.connect(lambda _=False, state=state: self.chosen(state))
            layout.addWidget(button)
            self.stateButtons[state] = button
        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.showFlag()

    # =====================================================================
    def step(self, by):
        """The arrows: the QA flag before (by -1) or after (by 1)."""
        self.index = max(0, min(len(self.flags) - 1, self.index + by))
        self.showFlag()

    # =====================================================================
    def chosen(self, state):
        """A QA state's button: its note asked for and the flag added (choose), closing once it is."""
        if self.choose(state): self.accept()

    # =====================================================================
    def showFlag(self):
        """The QA flag at self.index: its number, state, who set it and when, and its comment."""
        from .pglDialog import _pglSetStyleProperty
        count = len(self.flags)
        self.previousButton.setEnabled(self.index > 0)
        self.nextButton.setEnabled(self.index < count - 1)
        # the QA state when the flag shown was set (its own): "(now)" at the latest flag, "(then)" at an earlier one
        shown = self.flags[self.index]["qa"] if count else None
        for state, button in self.stateButtons.items():
            _pglSetStyleProperty(button, "buttonState", "good" if state == shown else "")
            button.setText(pglDatabase.QA_LABELS[state] + ("" if state != shown else "  (now)" if self.index == count - 1 else "  (then)"))
        if not count:
            self.position.setText("No QA flags yet")
            self.byline.setText("")
            self.body.setPlainText("")
            return
        flag = self.flags[self.index]
        self.position.setText(f"QA flag {self.index + 1} of {count}")
        self.byline.setText(" · ".join([pglDatabase.QA_LABELS.get(flag["qa"], flag["qa"]), f"Set by {flag['writtenBy'] or '?'}", pglDatabase._noteTime(flag["writtenAt"])]))
        self.body.setPlainText(flag["text"] or "(no comment)")


###########################################################################
class _pglImportPlansDialog(QDialog):
    """
    Choose plans of another study plan to copy into one: the study
    plan (a dropdown), then any number of its session plans, or of its run
    plans (with blocks), as checkboxes. chosen() gives the planIDs checked.
    """
    # =====================================================================
    def __init__(self, records, studyPlanID, kind, parent=None):
        # records: pglDatabase.getPlans records; studyPlanID: the study plan to copy into; kind: "session" or "run"
        from PySide6.QtWidgets import QDialogButtonBox, QListWidget
        super().__init__(parent)
        self.records, self.kind = records, kind
        target = next(record for record in records if record["planID"] == studyPlanID)
        self.setWindowTitle(f"Import {kind} plans")
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        brought = "A session plan's run plans are copied with it." if kind == "session" else "A block's run plans are copied with it."
        note = QLabel(f"Copy {kind} plans of another study plan into {target['name']!r}. The copies belong to {target['name']!r}: "
                      f"changing them does not change the originals, nor the originals the copies. {brought}")
        note.setWordWrap(True)
        layout.addWidget(note)
        row = QHBoxLayout()
        row.addWidget(QLabel("Study plan:"))
        self.studyPlans = QComboBox()
        for record in records:
            if record["kind"] == "study" and record["planID"] != studyPlanID: self.studyPlans.addItem(record["name"], record["planID"])
        row.addWidget(self.studyPlans, 1)
        layout.addLayout(row)
        layout.addWidget(QLabel(f"{kind.capitalize()} plans to import:"))
        self.plans = QListWidget()
        self.plans.setMinimumHeight(220)
        layout.addWidget(self.plans, 1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Import")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.studyPlans.currentIndexChanged.connect(self.fill)
        self.plans.itemChanged.connect(self.updateButtons)
        self.fill()

    # =====================================================================
    def fill(self):
        """The chosen study plan's session or run plans, unchecked."""
        from PySide6.QtWidgets import QListWidgetItem
        from .pglPlan import PLAN_COLORS
        self.plans.clear()
        sourceID = self.studyPlans.currentData()
        shown = [record for record in self.records if record["kind"] == self.kind and record["studyPlanID"] == sourceID]
        for record in shown:
            if record["block"]: detail = _pglPlanBox.blockDetail(record)
            elif self.kind == "run": detail = f"{record['taskName'] or 'no task'} · {record['settingsName'] or 'no settings'}"
            else: detail = f"{record['nRunsPerSession']} run{'s' if record['nRunsPerSession'] != 1 else ''} per session · run plans: {', '.join(record['members']) or 'none'}"
            item = QListWidgetItem(f"{record['name']}  —  {detail}")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            item.setData(Qt.UserRole, record["planID"])
            item.setToolTip(record["description"] or record["name"])
            if record.get("color") in PLAN_COLORS: item.setIcon(_pglTraitsDialog._colorSwatch(PLAN_COLORS[record["color"]]))
            self.plans.addItem(item)
        if not shown:
            item = QListWidgetItem(f"{self.studyPlans.currentText()!r} has no {self.kind} plans.")
            item.setFlags(Qt.NoItemFlags)
            self.plans.addItem(item)
        self.updateButtons()

    # =====================================================================
    def chosen(self):
        """The planIDs of the plans checked, in the order listed."""
        return [self.plans.item(row).data(Qt.UserRole) for row in range(self.plans.count()) if self.plans.item(row).checkState() == Qt.Checked]

    # =====================================================================
    def updateButtons(self, *_):
        from PySide6.QtWidgets import QDialogButtonBox
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(bool(self.chosen()))


###########################################################################
class _pglApplyPipelineDialog(QDialog):
    """
    Apply pipeline… (a session's menu): which saved pipeline to run on the
    session, the name of the checkpoint its result is saved as, filled in
    with the pipeline's name whenever one is chosen (and editable), and where
    it runs: this computer, or the database's server when the database is
    reached over SSH (pglActionRunnerSSH, with this computer's latest commit).
    Configure, left of Run, saves the checkpoint with the pipeline's steps
    waiting to run instead (configureChosen), to change their settings first.
    The pipelines are read on a thread as it opens. values() gives
    (pipelineID, pipeline name, checkpoint name, host: None for this computer).
    """
    pipelinesRead = Signal(object, str)

    # =====================================================================
    def __init__(self, parent, sessionID, postgres):
        from PySide6.QtWidgets import QFormLayout, QListWidget
        super().__init__(parent)
        self.setWindowTitle("Apply pipeline")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        note = QLabel(f"Run a saved pipeline on session {sessionID}. It runs in a process of its own, which goes on if the viewer is closed, "
                      f"and its result is saved as a new checkpoint after session {sessionID}. Meanwhile it shows as a box after the session; "
                      "double-click that for its steps, or to cancel it.\n\nConfigure saves the new checkpoint with the pipeline's steps waiting to run instead, "
                      "shown as Configure: <name>: click it to change their settings, then Run… runs them.")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addWidget(QLabel("Pipeline:"))
        self.pipelines = QListWidget()
        self.pipelines.setMinimumHeight(200)
        self.pipelines.addItem("Loading the pipelines…")
        self.pipelines.item(0).setFlags(Qt.NoItemFlags)
        layout.addWidget(self.pipelines, 1)
        form = QFormLayout()
        self.nameField = QLineEdit()
        self.nameField.setPlaceholderText("the new checkpoint's name")
        form.addRow("Checkpoint name", self.nameField)
        self.runOn = self.runOnChoice(postgres)
        form.addRow("Run on", self.runOn)
        layout.addLayout(form)
        # Cancel at the left edge; Configure, then Run (the default) at the right edge,
        # laid out by hand since QDialogButtonBox reorders buttons by platform.
        # Both accept: configureChosen says which
        self.configureChosen = False
        cancelButton = QPushButton("Cancel")
        cancelButton.setAutoDefault(False)
        cancelButton.clicked.connect(self.reject)
        self.configureButton = QPushButton("Configure")
        self.configureButton.setAutoDefault(False)
        self.configureButton.setToolTip("Save the new checkpoint with the pipeline's steps waiting to run, to change their settings before running them")
        self.configureButton.clicked.connect(lambda: (setattr(self, "configureChosen", True), self.accept()))
        self.runButton = QPushButton("Run")
        self.runButton.setDefault(True)
        self.runButton.clicked.connect(self.accept)
        buttonRow = QHBoxLayout()
        buttonRow.addWidget(cancelButton)
        buttonRow.addStretch(1)
        buttonRow.addWidget(self.configureButton)
        buttonRow.addWidget(self.runButton)
        layout.addLayout(buttonRow)
        self.pipelines.currentItemChanged.connect(self.choosePipeline)
        self.pipelines.itemDoubleClicked.connect(lambda item: self.accept() if self.runButton.isEnabled() else None)
        self.nameField.textChanged.connect(self.updateButtons)
        self.pipelinesRead.connect(self.fill)
        self.updateButtons()

        def read():
            try:
                records, problem = pglDatabase._readPipelines(postgres), ""
            except Exception as error:
                records, problem = None, pglMessages.formatError(error)
            try:
                self.pipelinesRead.emit(records, problem)
            except RuntimeError:
                pass  # The dialog closed meanwhile.
        Thread(target=read, name="pglApplyPipelines", daemon=True).start()

    # =====================================================================
    @staticmethod
    def runOnChoice(postgres):
        """Where a run runs, as a dropdown; its data: action runner settings (pglActionRunnerSettings). Always this computer and, for a
        database reached over SSH, its server (needing no settings: runs there use this database's settings and SSH login), then the
        other places saved with pgl.actionRunnerSettings() (e.g. Sherlock). The default saved there is chosen first."""
        from .pglSettings import pglSettingsManager
        from .pglActionRunner import pglActionRunnerSettings
        runOn = QComboBox()
        try:
            saved = pglSettingsManager.getActionRunnerSettings(returnSettingsList=True) or []
        except Exception as error:
            pglMessages.warning(f"Could not read the action runner settings: {pglMessages.formatError(error)}. Runs run on this computer or the database's server.", level=1)
            saved = []
        server = postgres.sshHost if postgres.connectionTransport == "ssh" and postgres.sshHost else None
        # this computer (its saved settings, e.g. with Run in a container, else its own environment), and the database's server: from the
        # database's own settings, so saved ones of those kinds are not listed again
        local = next((choice for choice in saved if choice.runsOn == choice.LOCAL), None) or pglActionRunnerSettings(name="This computer", runsOn=pglActionRunnerSettings.LOCAL)
        isAutomatic = lambda choice: choice is local or (choice.runsOn == choice.LOCAL and not choice.runInContainer) or (choice.runsOn == choice.SSH and not choice.host.strip())
        choices = [local]
        if server: choices.append(pglActionRunnerSettings(name=f"{server} (the database's server)", runsOn=pglActionRunnerSettings.SSH))
        choices += [choice for choice in saved if not isAutomatic(choice)]
        for choice in choices:
            if choice.runsOn == choice.LOCAL and choice.runInContainer: where = f"On this computer, in the {choice.container} container, in a process of its own (it goes on if the viewer is closed, not if this computer sleeps)."
            elif choice.runsOn == choice.LOCAL: where = "On this computer, in a process of its own (it goes on if the viewer is closed, not if this computer sleeps)."
            elif choice.runsOn == choice.SHERLOCK: where = f"On Sherlock ({choice.runnerHost()}), as a Slurm batch job (partition {choice.partition or 'normal'}, up to {choice.timeLimit})."
            elif choice.runsOn == choice.SLURM: where = f"On the Slurm cluster at {choice.runnerHost(warn=False) or choice.host}, as a batch job (partition {choice.partition or 'its default'}, up to {choice.timeLimit})."
            elif not choice.host.strip(): where = f"On {server}, the database's server, over SSH with this database's login: it goes on even if this computer sleeps or is closed."
            else: where = f"On {choice.runnerHost()}, over SSH: it goes on even if this computer sleeps or is closed."
            runOn.addItem(choice.name, choice)
            runOn.setItemData(runOn.count() - 1, where, Qt.ToolTipRole)
        # the default saved: the database's server when that is it (and there is one), else that place when it is listed, else this computer
        default = saved[0] if saved else None
        if default is not None and isAutomatic(default): runOn.setCurrentIndex(1 if server and default.runsOn == default.SSH else 0)
        elif default is not None: runOn.setCurrentIndex(next((index for index, choice in enumerate(choices) if choice is default), 0))
        runOn.setToolTip("Where the run runs: this computer, the database's server (for a database reached over SSH), or other places saved with "
                         "pgl.actionRunnerSettings() (which also has Verify and Setup for each). A run elsewhere runs this computer's latest commit "
                         "of PGL (not changes that are not committed).")
        return runOn

    # =====================================================================
    @Slot(object, str)
    def fill(self, records, problem):
        """The saved pipelines, by name, with their descriptions."""
        from PySide6.QtWidgets import QListWidgetItem
        self.pipelines.clear()
        if not records:
            item = QListWidgetItem(f"Could not read the pipelines: {problem}" if records is None else "There are no saved pipelines. Save one from a session's menu, or make one in the Pipelines view.")
            item.setFlags(Qt.NoItemFlags)
            self.pipelines.addItem(item)
            return
        for record in records:
            item = QListWidgetItem(f"{record['name']}  —  {record['description']}" if record["description"] else record["name"])
            item.setData(Qt.UserRole, (record["pipelineID"], record["name"]))
            item.setToolTip(f"Pipeline {record['pipelineID']}, updated by {record['updatedBy']}")
            self.pipelines.addItem(item)

    # =====================================================================
    def choosePipeline(self, item, previous=None):
        """A pipeline chosen: the checkpoint is named after it (the name can be changed)."""
        chosen = item.data(Qt.UserRole) if item is not None else None
        if chosen is not None: self.nameField.setText(chosen[1])
        self.updateButtons()

    # =====================================================================
    def updateButtons(self, *_):
        item = self.pipelines.currentItem()
        ready = item is not None and item.data(Qt.UserRole) is not None and bool(self.nameField.text().strip())
        self.runButton.setEnabled(ready)
        self.configureButton.setEnabled(ready)

    # =====================================================================
    def values(self):
        """(pipelineID, pipeline name, checkpoint name, where it runs: action runner settings, or None for this computer)."""
        pipelineID, name = self.pipelines.currentItem().data(Qt.UserRole)
        return pipelineID, name, self.nameField.text().strip(), self.runOn.currentData()


###########################################################################
class _pglContinueRunDialog(QDialog):
    """
    Continue running… (the menu of a checkpoint with actions waiting to run): what will run, and where (as for Apply pipeline);
    Run… for a configured checkpoint (Configure in Apply pipeline…). values() gives where it runs: action runner settings, or
    None for this computer.
    """

    # =====================================================================
    def __init__(self, parent, record, postgres, configured=False):
        from PySide6.QtWidgets import QDialogButtonBox, QFormLayout
        super().__init__(parent)
        self.setWindowTitle("Run" if configured else "Continue running")
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        pending, sessionID = record["pending"], record["sessionID"]
        source = f" of pipeline {pending['pipelineName']!r}" if pending.get("pipelineName") and pending["pipelineName"] != "Configured actions" else ""
        if configured:
            text = (f"Run the {_pglCheckpointBox.pendingText(pending)}{source} configured on checkpoint {sessionID}. It runs in a process of its own, which "
                    f"goes on if the viewer is closed, saving a checkpoint after each step; once it has saved one, checkpoint {sessionID} is replaced by it "
                    f"(cancelling with Abandon keeps checkpoint {sessionID} as it is).")
        else:
            text = (f"Run the {_pglCheckpointBox.pendingText(pending)}{source} waiting on checkpoint {sessionID}, from {pending.get('next')}. It runs in a "
                    "process of its own, which goes on if the viewer is closed, saving a checkpoint after each step as the run that stopped did. "
                    f"Once it has saved one, checkpoint {sessionID} is replaced by it (cancelling with Abandon keeps checkpoint {sessionID} as it is).")
        note = QLabel(text)
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.runOn = _pglApplyPipelineDialog.runOnChoice(postgres)
        form.addRow("Run on", self.runOn)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Run")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    # =====================================================================
    def values(self):
        """Where it runs: action runner settings (pglActionRunnerSettings), or None for this computer."""
        return self.runOn.currentData()


###########################################################################
def _pglApplyActionSettings(collections, collection=None, action=None, configure=None, groupStarts=None):
    """
    Apply action… (a session's menu): the settings pglTraitsDialog shows to choose an action and set it up. collections:
    {collection name: [(action name, action class), ...]}, as the action collections list them (pglActionCollection);
    groupStarts: {collection name: the actions that begin each of its groups (_actionHeader_ markers)}, each shown after a
    line in the dropdown.
    The dialog has the action collection at the top, then that collection's actions (a dropdown for each collection,
    only the chosen collection's shown), Configure…, which opens the chosen action's own settings in their dialog
    (configure(action, title, parent), returning the settings changed, or None), and Run and Cancel. collection and
    action are chosen first (e.g. those applied last). The settings returned give the chosen action, as configured,
    as a pipeline of that one step (pipeline()).
    """
    from traitlets import Bool, Enum, HasTraits, observe
    names = list(collections)
    if collection not in names: collection = names[0]

    # =====================================================================
    def actionTrait(name):
        """The trait holding the action chosen in a collection."""
        return f"action{name[:1].upper()}{name[1:]}"

    # =====================================================================
    def initialize(self, **kwargs):
        HasTraits.__init__(self, **kwargs)
        # the steps configured here, by (collection, action name): a pipeline of the one step, with the settings set with Configure…
        self._configured = {}

    # =====================================================================
    def chosen(self):
        """(collection, action name, action class) chosen."""
        name = getattr(self, actionTrait(self.collection))
        return self.collection, name, dict(self._collections[self.collection])[name]

    # =====================================================================
    def pipeline(self):
        """The action chosen, as a pipeline of that one step (named after it): as set with Configure…, else with its defaults."""
        from .pglPipeline import pglActionStatus, pglPipeline
        collection, name, actionClass = self.chosen()
        configured = self._configured.get((collection, name))
        if configured is not None: return configured
        # the action as made, with its settings' defaults (as a new pipeline step: its configure, which may ask for things, is not called)
        step = actionClass()
        step.status = pglActionStatus.CONFIGURED
        return pglPipeline([step], name=name)

    # =====================================================================
    def configureAction(self):
        """Configure…: the chosen action's settings in their dialog; those changed are kept for Run (and for Configure… again)."""
        collection, name, _ = self.chosen()
        pipeline = self.pipeline()
        changes = self._configureFunction(pipeline.actions[0], f"{collection}.{name}", getattr(self, "_dialog", None))
        if not changes: return
        try:
            pipeline.configure(0, **changes)
        except Exception as error:
            pglMessages.warning(f"The settings of {name} were not changed: {pglMessages.formatError(error)}")
            return
        self._configured[(collection, name)] = pipeline

    # =====================================================================
    @observe("collection")
    def collectionChanged(self, change):
        """Show the actions of the collection chosen."""
        dialog = getattr(self, "_dialog", None)
        if dialog is None: return
        for name in self._collections: dialog.visible(actionTrait(name), name == change["new"])

    body = {"okButtonLabel": "Run", "_collections": collections, "_configureFunction": staticmethod(configure or (lambda action, title, parent: None)),
            "__init__": initialize, "chosen": chosen, "pipeline": pipeline, "configureAction": configureAction, "collectionChanged": collectionChanged}
    body["collection"] = Enum(names, default_value=collection, traitDisplayName="Action collection", help="The collection of actions to choose from (pglActions, pglActionsMRI, ...)")
    for name in names:
        actions = [actionName for actionName, _ in collections[name]]
        body[actionTrait(name)] = Enum(actions, default_value=action if name == collection and action in actions else actions[0], traitDisplayName="Action",
                                       visible=name == collection, separatorsBefore=list((groupStarts or {}).get(name, [])), help=f"The action of {name} to apply to the session")
    body["configure"] = Bool(False, isButton=True, clickFunction="configureAction", traitDisplayName="Configure…",
                             help="Set the chosen action's settings (else it runs with its defaults)")
    return type("pglApplyActionSettings", (HasTraits,), body)()


###########################################################################
class _pglRunOnDialog(QDialog):
    """
    Where a run runs (as for Apply pipeline) and the name of the checkpoint its result is saved as: after Run in
    Apply action…. values() gives (checkpoint name, where it runs: action runner settings, or None for this computer).
    """

    # =====================================================================
    def __init__(self, parent, title, note, checkpointName, postgres):
        from PySide6.QtWidgets import QDialogButtonBox, QFormLayout
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        label = QLabel(note)
        label.setWordWrap(True)
        layout.addWidget(label)
        form = QFormLayout()
        self.nameField = QLineEdit(checkpointName)
        self.nameField.setPlaceholderText("the new checkpoint's name")
        form.addRow("Checkpoint name", self.nameField)
        self.runOn = _pglApplyPipelineDialog.runOnChoice(postgres)
        form.addRow("Run on", self.runOn)
        layout.addLayout(form)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Run")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.nameField.textChanged.connect(lambda text: self.buttons.button(QDialogButtonBox.Ok).setEnabled(bool(text.strip())))

    # =====================================================================
    def values(self):
        """(checkpoint name, where it runs: action runner settings, or None for this computer)."""
        return self.nameField.text().strip(), self.runOn.currentData()


###########################################################################
class _pglActionRunView(QWidget):
    """
    A pipeline run's details, shown in the right pane when its box is clicked:
    where it runs, its steps (done, running, still to do), what it is doing,
    how it ended, and the end of its log (read where it runs), with Cancel run…
    while it runs and, once it has ended, Dismiss this message at the bottom
    (a failed run's box stays until then: see _pglSessionGraph.drawnRuns). It shows the run as the viewer last
    read it (setRecord), with its times counting on in between.
    """
    cancelRequested = Signal(int)
    dismissRequested = Signal(int)
    # the end of a run's log, read on a thread (it may be on another computer): runID, text (None if it could not be read)
    logRead = Signal(int, object)
    # once a run has ended: its box and these details go, for everyone (the run stays recorded in the database)
    DISMISSTEXT = "Dismiss this message"
    DISMISSTIP = ("Hide this run's box and its messages, for everyone (the run stays recorded in the database; a failed run's messages "
                  "come back with Show run … again in the menu of the checkpoint it left)")
    STEPMARKS = {"pending": ("·", "#7d838c"), "running": ("▶", "#e0b050"), "SUCCESS": ("✓", "#7ee787"), "FAILED": ("✗", "#ff7b72"),
                 "INTERRUPTED": ("■", "#8b9099"), "SKIPPED": ("–", "#8b9099")}
    # how much of a run's log is read: all of it (up to FULLLOGBYTES, from its end) once the run has ended, read once; the end of
    # it (RUNNINGLOGBYTES) each time a run still going is read again
    FULLLOGBYTES = 8 * 1024 * 1024
    # the color of a run's error, its heading and the state of a run that did not succeed
    ERRORCOLOR = "#f85149"
    RUNNINGLOGBYTES = 256 * 1024

    # =====================================================================
    def __init__(self, parent=None, record=None):
        from PySide6.QtWidgets import QFormLayout, QPlainTextEdit
        super().__init__(parent)
        self.record = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        # something said when it started (e.g. that it runs code not committed), instead of a dialog
        self.noteLabel = QLabel()
        self.noteLabel.setWordWrap(True)
        self.noteLabel.setStyleSheet("color: #e0b050;")
        layout.addWidget(self.noteLabel)
        form = QFormLayout()
        self.stateLabel, self.whereLabel, self.machineLabel, self.timeLabel = QLabel(), QLabel(), QLabel(), QLabel()
        for label in (self.stateLabel, self.whereLabel, self.machineLabel, self.timeLabel): label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.machineLabel.setWordWrap(True)
        form.addRow("State", self.stateLabel)
        form.addRow("Running on", self.whereLabel)
        # the computer it runs on (processor, CPUs, memory, GPUs; a Slurm job's share of its node), as its process recorded it (pglActionRunner._machineText)
        form.addRow("Machine", self.machineLabel)
        form.addRow("Time", self.timeLabel)
        self.form = form
        layout.addLayout(form)
        layout.addWidget(QLabel("Steps:"))
        self.stepsLabel = QLabel()
        self.stepsLabel.setTextFormat(Qt.RichText)
        layout.addWidget(self.stepsLabel)
        self.progressLabel = QLabel()
        self.progressLabel.setWordWrap(True)
        self.progressLabel.setStyleSheet("color: #b4b9c0;")
        layout.addWidget(self.progressLabel)
        # why it stopped (its error): under a red heading, in a box with a red border, so it is not missed
        self.errorHeading = QLabel()
        self.errorHeading.setStyleSheet(f"color: {self.ERRORCOLOR}; font-weight: bold;")
        layout.addWidget(self.errorHeading)
        self.errorText = QPlainTextEdit()
        self.errorText.setReadOnly(True)
        self.errorText.setFixedHeight(90)
        # its text and background from the palette, as the log's: a fixed light text color could not be read on a light background
        self.errorText.setStyleSheet(f"QPlainTextEdit {{ border: 1px solid {self.ERRORCOLOR}; border-radius: 4px; }}")
        layout.addWidget(self.errorText)
        self.logHeading = QLabel()
        layout.addWidget(self.logHeading)
        self.logText = QPlainTextEdit()
        self.logText.setReadOnly(True)
        self.logText.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.logText.setStyleSheet(_pglTextSizes("font-family: Menlo, monospace; font-size: 11px;"))
        self.logText.setMinimumHeight(140)
        layout.addWidget(self.logText, 1)
        # without a log, the details stay at the top (see showLog)
        layout.addStretch(0)
        self.boxLayout = layout
        # Copy buffer copies what is shown, its log in full (copiedText)
        self.setProperty("copyText", self.copiedText)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancelButton = QPushButton("Cancel run…")
        self.cancelButton.setToolTip("Stop the run: keep what it has done, or abandon it")
        self.dismissButton = QPushButton(self.DISMISSTEXT)
        self.dismissButton.setToolTip(self.DISMISSTIP)
        for button in (self.cancelButton, self.dismissButton):
            button.setAutoDefault(False)
            button.setMinimumWidth(button.fontMetrics().horizontalAdvance(button.text()) + 40)
            buttons.addWidget(button)
        self.cancelButton.clicked.connect(lambda: self.record is not None and self.cancelRequested.emit(self.record["runID"]))
        self.dismissButton.clicked.connect(lambda: self.record is not None and self.dismissRequested.emit(self.record["runID"]))
        layout.addLayout(buttons)
        # the times count on between reads
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self.showTimes)
        self.clock.start()
        self.readingLog = False
        # when what the log shows was read (or stored), and whether the run had ended then (see showLogHeading); None: not shown
        self.logReadAt = None
        # what is shown: (runID, logFileID) of a whole log read once the run had ended, so it is not read again
        self.fullLog = None
        # the database the runs are in (the viewer's connection: set by it), to read logs stored there (migration 0034); stored
        # logs read, by file ID (a stored copy never changes), so one is not read again
        self.postgresProvider = lambda: None
        self.storedLogs = {}
        self.logRead.connect(self.showLog)
        if record is not None: self.setRecord(record)

    # =====================================================================
    @staticmethod
    def title(record, font=None, width=None):
        """e.g. "Running: GLM Single", the pipeline's name elided to fit width (pixels, in font) when given."""
        prefix = _pglActionRunBox.conditionWord(record["condition"]) + ": "
        name = record["pipelineName"] or "pipeline"
        if font is not None and width is not None:
            metrics = QFontMetrics(font)
            name = metrics.elidedText(name, Qt.ElideRight, max(40, width - metrics.horizontalAdvance(prefix)))
        return prefix + name

    # =====================================================================
    def setRecord(self, record):
        """Show the run as last read."""
        self.record = record
        condition = record["condition"]
        self.heading.setText(f"<b>Pipeline {escape(record['pipelineName'])}</b> on checkpoint {record['inputSessionID']}, saved as "
                             f"checkpoint {escape(repr(record['checkpointName']))}" + (f" ({record['resultSessionID']})" if record["resultSessionID"] is not None else ""))
        states = {"preparing": "Preparing: recording the run and setting it up to start", "starting": "Preparing: its process is being prepared and started", "running": "Running", "cancelling": "Cancelling (it stops at its next report)", "silent": "Not responding",
                  "succeeded": "Succeeded", "failed": "Failed", "cancelled": "Cancelled", "lost": "Lost: its process ended without saying how"}
        self.stateLabel.setText(states.get(condition, condition))
        stopped = condition in ("failed", "lost")
        self.stateLabel.setStyleSheet(f"color: {self.ERRORCOLOR}; font-weight: bold;" if stopped else "")
        runnerName = _pglActionRunBox.runnerName(record)
        self.whereLabel.setText(f"{runnerName} ({record['host']}, process {record['pid']})" + (f" · pgl {record['pglVersion']}" if record["pglVersion"] else "") if record["host"] else
                                f"{runnerName}, not started yet")
        from .pglActionRunner import pglActionRunner
        machine = pglActionRunner._machineText(record) if record["runID"] >= 0 else ""
        self.machineLabel.setText(machine)
        self.form.setRowVisible(self.machineLabel, bool(machine))
        self.noteLabel.setText(record.get("note") or "")
        self.noteLabel.setVisible(bool(record.get("note")))
        lines = []
        for step in record["steps"]:
            mark, color = self.STEPMARKS.get(step["state"], ("?", "#b4b9c0"))
            seconds = _pglActionRunBox.since(record, "stepSeconds") if step["state"] == "running" else step.get("seconds")
            time = f" — {_pglActionBox.shortDuration(seconds)}" if seconds is not None else ""
            lines.append(f'<span style="color: {color}">{mark}</span>&nbsp;&nbsp;{step["index"] + 1}. {escape(step["name"])}<span style="color: #7d838c">{time}</span>')
        self.stepsLabel.setText("<br>".join(lines) or '<span style="color: #7d838c">Not known yet: the run reports its steps once it has loaded its pipeline.</span>')
        self.progressLabel.setText(record["progressText"] or "")
        self.progressLabel.setVisible(bool(record["progressText"]) and condition in _pglActionRunBox.ACTIVE)
        # its error, begun with a capital letter (some are said mid-sentence elsewhere)
        error = record["error"] or ""
        self.errorText.setPlainText(error[:1].upper() + error[1:])
        # taller for a reason with Slurm's account and its log's end (pglActionRunnerSherlock._lostDetails)
        self.errorText.setFixedHeight(90 if error.count("\n") < 3 else 220)
        self.errorText.setVisible(bool(error))
        self.errorHeading.setText("Why it failed:" if stopped else "Why it stopped:" if condition == "cancelled" else "Problem:")
        self.errorHeading.setVisible(bool(error))
        # while it runs: Cancel run…; once it has ended, or while it is only being started here (not recorded yet): Dismiss this message
        ended = condition in ("succeeded", "failed", "cancelled", "lost") or record["runID"] < 0
        self.cancelButton.setVisible(not ended)
        self.cancelButton.setEnabled(condition in ("starting", "running", "silent"))
        self.dismissButton.setVisible(ended)
        if record["runID"] < 0: self.dismissButton.setToolTip("Stop showing this box and its message (the run was not recorded)")
        else: self.dismissButton.setToolTip(self.DISMISSTIP)
        self.readLog(record)
        self.showTimes()

    # =====================================================================
    def copiedText(self):
        """What Copy buffer copies: the run's details as shown (heading, state, where, time, steps, what it is doing, its error), then
        its log as read, all of it (not only what is scrolled to)."""
        if self.record is None: return ""
        labelText = pglDatabaseViewer.labelText
        parts = [labelText(self.heading)]
        if self.noteLabel.isVisibleTo(self) and self.noteLabel.text(): parts.append(labelText(self.noteLabel))
        parts.append("\n".join(f"{name}: {labelText(label)}" for name, label in (("State", self.stateLabel), ("Running on", self.whereLabel), ("Machine", self.machineLabel), ("Time", self.timeLabel)) if label.text()))
        parts.append("Steps:\n" + labelText(self.stepsLabel).replace("\u00a0", " "))
        if self.progressLabel.isVisibleTo(self) and self.progressLabel.text(): parts.append(labelText(self.progressLabel))
        if self.errorText.isVisibleTo(self) and self.errorText.toPlainText(): parts.append(self.errorHeading.text() + "\n" + self.errorText.toPlainText())
        if self.logText.isVisibleTo(self): parts.append(labelText(self.logHeading) + "\n" + self.logText.toPlainText())
        return "\n\n".join(part.strip("\n") for part in parts if part and part.strip())

    # =====================================================================
    def showTimes(self):
        record = self.record
        if record is None: return
        self.showLogHeading()
        seconds = _pglActionRunBox.since(record, "runSeconds")
        text = f"{_pglActionBox.shortDuration(seconds)} so far" if record["condition"] in _pglActionRunBox.ACTIVE else _pglActionBox.shortDuration(seconds)
        if record["condition"] == "silent": text += f"; last heard from {_pglActionBox.shortDuration(_pglActionRunBox.since(record, 'silenceSeconds'))} ago"
        self.timeLabel.setText(text or "–")

    # =====================================================================
    def showLogHeading(self):
        """The log's heading: "Log: read 35 s ago", how old what is shown is (logReadAt), and while the run goes on that it is read
        again every 1–2 minutes (its stored copy is updated about once a minute, and the runs are read about once a minute, out of step)."""
        if self.logReadAt is None: return self.logHeading.setText("")
        readAt, ended = self.logReadAt
        seconds = max(0.0, time.time() - readAt)
        age = f"{seconds:.0f} s" if seconds < 60 else _pglActionBox.shortDuration(seconds)
        self.logHeading.setText(f"Log: read {age} ago" + ("" if ended else " (updates expected every 1–2 min)"))

    # =====================================================================
    @staticmethod
    def logLocation(record):
        """Where the run's log is (pglActionRunner._logLocation of its kind of runner: e.g. a Sherlock job's, before the run started in it), or None."""
        from .pglActionRunner import pglActionRunner
        return pglActionRunner._runners.get(record["runner"], pglActionRunner)._logLocation(record)

    # =====================================================================
    def readLog(self, record):
        """Read the run's log on a thread (showLog), one read at a time, from where it is fullest: the file it is written to, on this
        computer; else the copy stored in the database (pglActionRunner keeps one up to date while the run goes on, and stores the
        whole log as it ends: migration 0034), from any computer; else the file, on the computer it runs on (pglActionRunnerSSH, over
        SSH). Once the run has ended, all of it (a file up to FULLLOGBYTES), read once; while it goes on, the stored copy whenever a
        newer one is stored, or the file's end (RUNNINGLOGBYTES)."""
        if self.readingLog or not self.logLocation(record):
            if not self.logLocation(record): self.showLog(record["runID"], None, reading=False)
            return
        ended = record["condition"] not in _pglActionRunBox.ACTIVE
        if ended and self.fullLog == (record["runID"], record.get("logFileID")): return
        self.readingLog = True
        runID, maxBytes, postgres = record["runID"], self.FULLLOGBYTES if ended else self.RUNNINGLOGBYTES, self.postgresProvider()
        storedLogs = self.storedLogs

        def read():
            from .pglActionRunner import pglActionRunner
            from .pglDatabase import pglDatabase
            runner = pglActionRunner._runners.get(record["runner"], pglActionRunner)
            result = None

            def fromFile():
                text = runner._readLog(record, maxBytes=maxBytes)
                return None if text is None else (text, maxBytes, ended, None)

            try:
                # written here: the file, as it is now
                if record.get("host") == socket.gethostname(): result = fromFile()
                # stored in the database: whole, as of when it was stored
                if result is None and record.get("logFileID") is not None and postgres is not None:
                    text = storedLogs.get(record["logFileID"])
                    if text is None:
                        text = pglDatabase._readActionRunLog(postgres, record)
                        if text is not None:
                            # the few read last (each is a whole log)
                            while len(storedLogs) >= 4: storedLogs.pop(next(iter(storedLogs)))
                            storedLogs[record["logFileID"]] = text
                    if text is not None: result = (text, None, ended, record.get("logStoredAt") or True)
            except Exception:
                result = None
            try:
                # else the file, where it is written (over SSH for a run elsewhere)
                if result is None: result = fromFile()
            except Exception:
                result = None
            try:
                self.logRead.emit(runID, result)
            except RuntimeError:
                pass  # The window closed meanwhile.
        Thread(target=read, name="pglActionRunLog", daemon=True).start()

    # =====================================================================
    @Slot(int, object)
    def showLog(self, runID, read, reading=True):
        """The run's log (readLog: (text, the most read from a file or None for a stored copy, whether the run had ended, when the
        stored copy was stored), or None), shown if it could be read: scrolled to its last message, and scrollable up through the
        rest. Read again while the run goes on, it stays where it was scrolled to, unless that was the end."""
        if reading: self.readingLog = False
        if self.record is None or runID != self.record["runID"]: return
        text, maxBytes, ended, storedAt = read if read is not None else (None, 0, False, None)
        log, whole = self.logLines(text, maxBytes)
        if log is not None and ended and whole: self.fullLog = (runID, self.record.get("logFileID") if storedAt else None)
        where = os.path.basename(self.logLocation(self.record) or "") + (f" on {self.record['host']}" if self.record["runner"] != "local" else "")
        # the heading says how old what is shown is (showLogHeading, each second): a stored copy's age is from when it was stored
        self.logReadAt = (storedAt.timestamp() if hasattr(storedAt, "timestamp") else time.time(), ended) if log is not None else None
        if storedAt:
            when = storedAt.astimezone().strftime("%Y-%m-%d %H:%M:%S") if hasattr(storedAt, "astimezone") else ""
            detail = f"The copy of its log stored in the database{' at ' + when if when else ''}{'' if ended else ' (stored again about once a minute while it runs)'}"
        else:
            detail = f"Its log ({where})" if whole else f"The end of its log ({where}; the last {maxBytes // 1024:,} KB)"
        self.showLogHeading()
        self.logHeading.setToolTip(f"{detail}, scrolled to its last message.\n{self.logLocation(self.record) or ''}".rstrip())
        self.logHeading.setVisible(log is not None)
        self.logText.setVisible(log is not None)
        self.boxLayout.setStretch(self.boxLayout.count() - 1, 0 if log is not None else 1)
        if log is not None and log != self.logText.toPlainText():
            bar = self.logText.verticalScrollBar()
            atEnd, position = bar.value() >= bar.maximum() - 2 or not self.logText.toPlainText(), bar.value()
            self.logText.setPlainText(log)
            bar.setValue(bar.maximum() if atEnd else min(position, bar.maximum()))

    # =====================================================================
    @staticmethod
    def logLines(text, maxBytes):
        """A log as read (_readLog: at most maxBytes from its end) as shown, and whether it is all of it; (None, False) if not read.
        It is shown as a terminal shows it (terminalText): a progress bar that rewrites its line shows as that line, as it is now.
        Read from part way, the first, partial, line is left out."""
        if text is None: return None, False
        # a stored copy (maxBytes None) is the whole log
        whole = maxBytes is None or len(text.encode("utf-8", errors="replace")) < maxBytes
        if not whole and "\n" in text: text = text.split("\n", 1)[1]
        # ending with its last message, not the blank line after it
        return _pglActionRunView.terminalText(text).rstrip("\n"), whole

    # =====================================================================
    # terminal output: an escape sequence (CSI: its numbers and final letter; OSC, e.g. a window title; or another), a control
    # character the text is moved by, or a run of plain text
    TERMINALTOKENS = re.compile(r"\x1b\[([0-9;?]*)[ -/]*([@-~])|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|\x1b.?|([\r\n\b])|([^\x1b\r\n\b]+)", re.S)

    @staticmethod
    def terminalText(text):
        """Text written to a terminal as the terminal shows it: a carriage return goes back to the start of the line, and what follows
        writes over it (progress bars redraw their line so); backspace goes back a character; the escape sequences that move
        about and erase (cursor up, down, forward, back, to a column; erase in line) do so; others (colors) are left out."""
        if not any(mark in text for mark in ("\r", "\b", "\x1b")): return text
        lines, row, column = [""], 0, 0
        for match in _pglActionRunView.TERMINALTOKENS.finditer(text):
            numbers, final, control, plain = match.group(1), match.group(2), match.group(3), match.group(4)
            if plain is not None:
                line = lines[row].ljust(column)
                lines[row] = line[:column] + plain + line[column + len(plain):]
                column += len(plain)
            elif control == "\n":
                row, column = row + 1, 0
                if row == len(lines): lines.append("")
            elif control == "\r": column = 0
            elif control == "\b": column = max(0, column - 1)
            elif final is not None:
                count = int((numbers or "").split(";")[0] or 0) if (numbers or "").split(";")[0].isdigit() else 0
                if final == "K":
                    # erase in line: to its end (0), from its start (1), all of it (2)
                    lines[row] = lines[row][:column] if count == 0 else " " * column + lines[row][column:] if count == 1 else ""
                elif final == "A": row = max(0, row - max(count, 1))
                elif final == "B":
                    row += max(count, 1)
                    while row >= len(lines): lines.append("")
                elif final == "C": column += max(count, 1)
                elif final == "D": column = max(0, column - max(count, 1))
                elif final == "G": column = max(count, 1) - 1
        # a bar's padding is not kept
        return "\n".join(line.rstrip() for line in lines)


###########################################################################
class _pglOrphanView(QWidget):
    """
    An orphaned save's details, shown in the right pane when its box is
    clicked: what it was saving and from where, who started it, on which
    computer and in which run, when it was last heard from, and its folder;
    with Clean up… (pglDatabase.cleanUpOrphanedSave: stop it, delete its
    files, record that).
    """
    cleanUpRequested = Signal(int)

    # =====================================================================
    def __init__(self, parent=None):
        from PySide6.QtWidgets import QFormLayout
        super().__init__(parent)
        self.record = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        form = QFormLayout()
        self.labels = {}
        for name in ("State", "Saving", "Started", "On", "Last heard", "Folder", "Storage", "Cleanup"):
            label = QLabel()
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.labels[name] = label
            form.addRow(name, label)
        layout.addLayout(form)
        self.explanation = QLabel()
        self.explanation.setWordWrap(True)
        self.explanation.setStyleSheet("color: #b4b9c0;")
        layout.addWidget(self.explanation)
        layout.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cleanUpButton = QPushButton("Clean up…")
        self.cleanUpButton.setToolTip("Stop this save and delete the files it uploaded (needs the remove permission)")
        self.cleanUpButton.setAutoDefault(False)
        self.cleanUpButton.setMinimumWidth(self.cleanUpButton.fontMetrics().horizontalAdvance(self.cleanUpButton.text()) + 40)
        self.cleanUpButton.clicked.connect(lambda: self.record is not None and self.cleanUpRequested.emit(self.record["sessionID"]))
        buttons.addWidget(self.cleanUpButton)
        layout.addLayout(buttons)

    # =====================================================================
    def setRecord(self, record, *, cleaning=False):
        """Show the orphaned save as last read; cleaning: its cleanup is under way (Clean up… is off meanwhile), or what it is doing now (text)."""
        self.record = record
        origin, since, formatTime = record["origin"], _pglOrphanBox.since, _pglBox.formatTime
        self.heading.setText(f"<b>An unfinished save of checkpoint {record['sessionID']}</b> ({escape(_pglOrphanBox.what(record))})")
        if record["state"] == "silent": state = "Silent: no word from it while it uploaded"
        elif record.get("abandonedAt") is not None: state = f"Stopped for cleanup by {record['abandonedBy']}, {formatTime(record['abandonedAt'].astimezone())}; its files are not all deleted yet"
        else: state = "Stopped: it ended before it finished" + (f" ({record['failureCode'].replace('_', ' ')})" if record.get("failureCode") else "")
        self.labels["State"].setText(state)
        kind = _pglOrphanBox.KINDS.get(record["operation"], record["operation"] or "a checkpoint")
        saving = f"A {kind} derived from checkpoint {record['parentSessionID']}" if record["operation"] == "derived" else f"A {kind}"
        if origin.get("experiment"): saving += f" · {origin['experiment']}" + (f" / {', '.join(origin['subjects'])}" if origin.get("subjects") else "")
        self.labels["Saving"].setText(saving)
        self.labels["Started"].setText(f"{formatTime(record['startedAt'].astimezone()) if record.get('startedAt') is not None else 'Unknown date'} by {origin.get('username') or record['startedBy'] or 'unknown'}")
        where = f"{origin['host']}, process {origin['pid']}" if origin.get("host") else "Not recorded (saved before saves recorded it)"
        if origin.get("runID"): where += f" · pipeline run {origin['runID']}"
        self.labels["On"].setText(where)
        self.labels["Last heard"].setText(f"{since(record['silenceSeconds'])} ago ({formatTime(record['lastHeardAt'].astimezone())})" if record.get("lastHeardAt") is not None else "–")
        self.labels["Folder"].setText(f"{record['root'].rstrip('/')}/{record['folder']}")
        usage = record.get("usage")
        self.labels["Storage"].setText(_pglOrphanBox.usageText(record) or (f"Could not be measured: {usage['error']}" if isinstance(usage, dict) else "Measuring…"))
        self.labels["Cleanup"].setText(f"Under way: {cleaning}" if isinstance(cleaning, str) else "Under way…" if cleaning else "Not started" if record.get("abandonedAt") is None else "Started; Clean up… finishes it")
        self.explanation.setText(
            "It reserved this checkpoint and uploaded into its folder, but never registered it, so nothing refers to these files. "
            "Saves report every 30 s while they upload: one silent for 10 minutes or more was stopped (its process killed, or its "
            "computer lost power or its network). Clean up… deletes its files; if it does somehow still run, its save then fails. "
            "The checkpoint ID is not used again. New matrices a derived save uploaded (in matrices/) are deleted by storage "
            "cleanup, pglDatabase.cleanUp().")
        self.cleanUpButton.setEnabled(not cleaning)


class _pglLeftElidedLabel(QLabel):
    """A one-line label that, when its text is too long, cuts it at the left with "…", keeping the end (e.g. the round trip) in view."""
    # =====================================================================
    def paintEvent(self, event):
        painter = QPainter(self)
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.ElideLeft, rect.width())
        self.style().drawItemText(painter, rect, int(self.alignment()), self.palette(), self.isEnabled(), text, QPalette.WindowText)


class _pglLineagePage(QWidget):
    """A right-pane page about a session and its lineage (the Cache and Storage views).

    A heading, then one row per group of sessions (the session, those
    downstream of it, its raw session's whole lineage) with values in
    columns and a button, a line about the whole cache or database with
    its own buttons, and the details below, between rule lines.

    groups: the rows' keys. columns: the values' column names (None: one
    column without a name). buttonText and pressed (called with a row's
    key): the rows' buttons. wholeButtons: the buttons beside the whole line.
    """

    # =====================================================================
    def __init__(self, groups, *, columns=None, buttonText, pressed, wholeButtons=()):
        super().__init__()
        self.setObjectName("cachePage")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.heading = QLabel(); self.heading.setObjectName("cacheHeading")
        layout.addWidget(self.heading)
        layout.addWidget(self.rule())
        grid = QGridLayout()
        grid.setContentsMargins(0, 2, 0, 2); grid.setHorizontalSpacing(14); grid.setVerticalSpacing(4)
        first = 0
        if columns:
            for column, name in enumerate(columns):
                label = QLabel(name); label.setObjectName("cacheNote"); label.setAlignment(Qt.AlignRight | Qt.AlignBottom)
                grid.addWidget(label, 0, column + 1)
            first = 1
        self.rows = {}
        for row, key in enumerate(groups):
            title = QLabel(); title.setObjectName("cacheGroup"); title.setWordWrap(True)
            values = [QLabel() for _ in (columns or [None])]
            button = QPushButton(buttonText[key] if isinstance(buttonText, dict) else buttonText); button.setAutoDefault(False); button.setEnabled(False)
            button.clicked.connect(partial(pressed, key))
            grid.addWidget(title, first + row, 0)
            for column, value in enumerate(values):
                value.setObjectName("cacheBytes"); value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                grid.addWidget(value, first + row, column + 1)
            grid.addWidget(button, first + row, len(values) + 1)
            self.rows[key] = (title, values, button)
        grid.setColumnStretch(0, 1)
        layout.addLayout(grid)
        layout.addWidget(self.rule())
        whole = QHBoxLayout()
        self.wholeNote = QLabel(); self.wholeNote.setObjectName("cacheNote"); self.wholeNote.setWordWrap(True)
        whole.addWidget(self.wholeNote, stretch=1)
        for button in wholeButtons: whole.addWidget(button)
        layout.addLayout(whole)
        # a heavier line between the header and the details below
        layout.addWidget(self.rule(2))
        self.text = QLabel()
        self.text.setObjectName("runPrint")
        self.text.setTextFormat(Qt.RichText)
        self.text.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        details = QWidget()
        details.setObjectName("runDetails")
        QVBoxLayout(details).addWidget(self.text)
        scroll = QScrollArea()
        scroll.setObjectName("runDisplay")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(details)
        layout.addWidget(scroll, stretch=1)

    # =====================================================================
    @staticmethod
    def rule(height=1):
        line = QFrame(); line.setObjectName("cacheRule"); line.setFixedHeight(height)
        return line

    # =====================================================================
    @staticmethod
    def groupTitle(name, detail):
        """A row's title: its name in bold, a detail in gray below."""
        return f'<b>{escape(name)}</b><br><span style="color: #9aa0a6;">{escape(detail)}</span>'

    # =====================================================================
    def clearRows(self):
        for title, values, button in self.rows.values():
            for value in values: value.setText("")
            button.setEnabled(False)


###########################################################################
class pglDatabaseViewer(QDialog):
    statusReady = Signal(int, str, bool, object)
    # what a slow status step (a schema update) is doing now, e.g. waiting for a database lock: (its status generation, text)
    statusStage = Signal(int, str)
    sessionsReady = Signal(int, str, object, str)
    # a session ID searched for (findSession, on a thread): generation, the sessionID, _findViewerSession's result (None if not read), what went wrong ("" if nothing)
    sessionFound = Signal(int, object, object, str)
    # the experiments read again after sessions were deleted or undeleted: (its read's number, (session generation, _readExperimentSummaries or None))
    experimentsRead = Signal(int, object)
    # a deletion group restored: (generation, its top-level session, whether it changed, problems)
    sessionsUndeleted = Signal(int, int, object, object)
    # orphaned saves read (readOrphanedSaves): generation, their records (None if the database keeps none), what went wrong ("" if nothing)
    orphansRead = Signal(int, object, str)
    # an orphaned save cleaned up (cleanUpOrphan, on a thread): generation, its sessionID, the summary (None if not), warnings
    orphanCleaned = Signal(int, int, object, object)
    # what an orphaned save's cleanup is doing now (_pglStage, on its thread): generation, its sessionID, e.g. "Deleted 200 of 835 files"
    orphanCleanupStage = Signal(int, int, str)
    # how much storage an orphaned save uses (measureOrphans, on a thread): generation, its sessionID, {"files", "bytes"} or {"error"}
    orphanMeasured = Signal(int, int, object)
    runsReady = Signal(int, object, object, str)
    runUpdated = Signal(int, object, object)
    runShown = Signal(int, object, object)
    # the Recording section a run's Summary ends with, once its session is loaded: (generation, key of the Summary view, blocks)
    runRecordingReady = Signal(int, object, object)
    # the optional views a run has, once its session is loaded: (generation, (sessionID, runIndex), set of modes)
    runModesKnown = Signal(int, object, object)
    # a session's history read for the History view: (generation, sessionID, (historyEntries or None, problem))
    historyRead = Signal(int, object, object)
    # something double-clicked in the History view, ready to show: (generation, (sessionID, target), view)
    historyOutputReady = Signal(int, object, object)
    # one place in what is being shown filled (a figure drawn): (generation, (sessionID, target), its place, its blocks)
    historyPartReady = Signal(int, object, object, object)
    # a product opened in an outside viewer (openProductIn, on a worker): (generation, its button's target, what went wrong or "")
    productOpened = Signal(int, object, str)
    scansReady = Signal(int, object, object)
    alignmentScanReady = Signal(int, object, object, bool)
    scanMatchesKnown = Signal(int, object, object)
    volumesFetched = Signal(int, object, object)
    # a volume viewer request moving on to its next scan: (request number, position among its scans, scan name)
    volumeScanStarted = Signal(int, int, str)
    cacheRead = Signal(int, object, object, object)
    storageRead = Signal(int, int, object, object)
    storageDeleted = Signal(int, object, object)
    # plans or pipelines read for the catalog views: (generation, ("list", view, read number, records, problem) or ("item", key, plan or pipeline, problem))
    catalogRead = Signal(int, object)
    # the accounts and groups read for the Accounts page: (generation, (accounts, groups, myAccount, sign-in settings, problem))
    accountsRead = Signal(int, object)
    # a Stanford sign-in finished (signInWithStanford): generation, whether signed in, why not
    signInFinished = Signal(int, bool, str)
    # a session's recorded pipeline, extracted and saved on its worker (Save pipeline… in its menu): generation, the request
    # (with the saved pipelineID, or why the save failed), the pipeline (None if not extracted), why it was not
    pipelineExtracted = Signal(int, object, object, str)
    # pipeline runs read (readActionRuns): generation, the runs to show (None if not read), the other runs whose windows are open, why they were not read
    actionRunsRead = Signal(int, object, object, str)
    # a run started, cancelled or dismissed on a thread: generation, what did not happen, and why ("" if it did)
    actionRunRequestDone = Signal(int, str, str)
    # a run started here (startRun): recorded (generation, its box's token, runID), and done starting (generation, token, runID or None, problem, note)
    actionRunRecorded = Signal(int, int, int)
    actionRunStartDone = Signal(int, int, object, str, str)
    # Configure in Apply pipeline… saved its checkpoint on a thread: generation, the session, the new checkpoint (None if not saved), why not
    pipelineConfigured = Signal(int, object, object, str)
    # Retry after the connection was lost (reconnect): status generation, the status summary ("" if not connected), why not
    reconnectDone = Signal(int, object)
    # the views of a session and of a run offered in the right pane (label, mode); the first is the default.
    # Cache shows what the local cache keeps for the session and its lineage, with buttons to clear it;
    # Storage what the database stores for them, with buttons to delete those sessions
    # the Cache view's groups of sessions: the session, those downstream of it, and every session from its raw session
    CACHE_GROUPS = ("session", "downstream", "lineage")
    # each dropdown: the viewer's own views (read from the database and cache), then, after a separator (None), what PGL functions print or display
    SESSION_VIEWS = (("Summary", "summary"), ("History", "historyGraph"), ("Cache", "cache"), ("Storage", "storage"), None,
                     ("session.print()", "print"), ("session.display()", "display"), ("session.history()", "history"),
                     ("session.history(showProducts=True)", "historyProducts"),
                     ("session.mri.print()", "mri"), ("session.printScanRunMatches()", "matches"), ("session.displayScanRunMapping()", "mapping"))
    RUN_VIEWS = (("Summary", "summary"), None, ("Task code", "code"), None, ("Recording", "recording"), ("Stimuli", "stimuli"), ("Eye tracking", "eye"), None, ("Settings", "settings"), ("Calibrations", "calibrations"),
                 None, ("Storage", "storage"), ("Cache", "cache"), None, ("run.print()", "print"), ("run.display()", "display"))
    # the run views a run may not have (the others always apply): its dropdown lists them only if it has them, once its session is loaded (runViewModes)
    OPTIONAL_RUN_VIEWS = ("code", "recording", "stimuli", "eye", "calibrations")
    SCAN_VIEWS = (("Summary", "summary"), ("Cache", "cache"), ("Storage", "storage"), None, ("mri.print()", "print"), ("mri.printDicom()", "dicom"))
    # what the workspace shows, chosen at the right of the second line: (label, view)
    # (label, view), with None for a line between them
    CATALOG_VIEWS = (("Sessions", "sessions"), None, ("Pipelines", "pipelines"), None, ("Studies", "studies"), ("Study plans", "plans"), None, ("Accounts", "accounts"))
    # how long a session's summary must stay shown before the session loads in the background
    PRELOAD_DELAY_MS = 1000
    # how often the network activity at the right of the info bar updates
    NETWORK_POLL_MS = 250
    # how often the pipeline runs are read (each read is a database query, so seldom): while runs are active, otherwise
    # (to show runs started elsewhere), and once more a little after a run is started, cancelled or dismissed here
    ACTION_RUN_POLL_MS, ACTION_RUN_IDLE_POLL_MS, ACTION_RUN_FOLLOWUP_MS = 60_000, 120_000, 8_000
    # while a run is being started (Preparing: what it does to start is shown as it goes)
    ACTION_RUN_STARTING_POLL_MS = 5_000
    # the network activity pane's width when first shown (room for a download line)
    NETWORK_PANE_WIDTH = 560

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PGL Database Viewer")
        self.resize(960, 640)
        # light text on dark for anything its style leaves to the palette, whatever the system's appearance
        self.setPalette(_pglTraitsDialog._darkPalette())
        self.setStyleSheet(_pglTraitsDialog._darkStyle() + _pglTextSizes("""
            QWidget#databasePane { background-color: #26282c; }
            QWidget#databaseWorkspace { background-color: #1e1f22; }
            QLabel#paneTitle { color: #ffffff; font-size: 14px; font-weight: bold; }
            QLabel#paneMessage { color: #9aa0a6; }
            QScrollArea#runDisplay { background-color: #1e1f22; border: 1px solid #3a3d42; }
            QWidget#runDetails { background-color: #1e1f22; }
            QLabel#runPrint { color: #eaecef; }
            QScrollArea#runPrintScroll, QScrollArea#runPrintScroll > QWidget, QScrollArea#runPrintScroll > QWidget > QLabel { background: transparent; }
            QLabel#runProblem { color: #ff7b72; }
            QLabel#stimulusImage { background-color: #2b2d31; border: 1px solid #3a3d42; color: #9aa0a6; }
            QWidget#cachePage QPushButton { min-width: 0px; padding: 5px 12px; }
            QLabel#cacheHeading { color: #ffffff; font-weight: bold; }
            QLabel#detailsHeader { color: #ffffff; font-weight: bold; font-size: 13px; letter-spacing: 0.5px; }
            QLabel#detailsSubheader { color: #eaecef; font-weight: bold; }
            QLabel#factLabel { color: #9aa0a6; }
            QLabel#factValue { color: #eaecef; }
            QLabel#codeValue { color: #eaecef; font-family: Menlo, Monaco, monospace; font-size: 12px; }
            QPushButton#productButton { min-width: 0px; padding: 4px 12px; text-align: left; }
            QLabel#cacheGroup { color: #eaecef; }
            QLabel#cacheNote { color: #9aa0a6; }
            QLabel#cacheBytes { color: #eaecef; font-family: Menlo, Monaco, monospace; }
            QFrame#cacheRule { background-color: #4a4d53; border: none; }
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
            QCheckBox#showDeleted { color: #c8ccd2; font-size: 13px; }
            QLineEdit#sessionSearch {
                color: #eaecef; font-size: 13px; background-color: #2b2d31;
                border: 1px solid #6b7078; border-radius: 4px; padding: 1px 6px; max-height: 20px;
            }
            QLineEdit#sessionSearch:focus { border-color: #4a8cff; }
            QPushButton#sessionSearchButton {
                color: #eaecef; font-size: 13px; background-color: #34373c;
                border: 1px solid #6b7078; border-radius: 4px; padding: 1px 8px; max-height: 20px; min-width: 0px;
            }
            QPushButton#sessionSearchButton:hover { background-color: #3d4046; }
            QPushButton#sessionSearchButton:disabled { color: #7d828a; }
            QLabel#networkLine { color: #a8adb5; }
            QSplitter#statusSplitter::handle { background-color: transparent; }
            QSplitter#statusSplitter::handle:hover { background-color: #34373c; }
            QSplitter::handle { background-color: #3a3d42; }
            QSplitter::handle:hover { background-color: #4a4d53; }
            QToolButton {
                background-color: #34373c; color: #eaecef;
                border: 1px solid #6b7078; border-radius: 4px; padding: 0;
            }
            QToolButton:focus { border-color: #4a8cff; }
            QToolButton#copyBuffer { padding: 1px 8px; font-size: 13px; }
            QToolButton#copyBuffer:hover { background-color: #43464c; }
        """))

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
        # network activity at the right: what is being downloaded, and the link's round trip and speed (updateNetwork)
        self.networkLabel = _pglLeftElidedLabel()
        self.networkLabel.setObjectName("networkLine")
        self.networkLabel.setContentsMargins(10, 0, 0, 0)  # space after the divider's arrow
        self.networkLabel.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        networkFont = QFont(self.networkLabel.font())
        networkFont.setPixelSize(_pglTextSize(13))
        try:
            networkFont.setFeature(QFont.Tag("tnum"), 1)  # same-width digits, so changing numbers stay in place
        except (AttributeError, TypeError):
            pass
        self.networkLabel.setFont(networkFont)
        # the divider's width sets the label's: text too long for it is cut at the left, so the round trip stays at the far right
        self.networkLabel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        # the network activity is a pane beside the status, with an arrow to close it (its updates can distract) or drag to resize
        self.statusSplitter = _pglPaneSplitter(Qt.Horizontal, self.networkLabel, self.statusLabel, self.NETWORK_PANE_WIDTH,
                                               paneName="network activity", workspaceName="the database status", workspaceCollapsible=False)
        self.statusSplitter.setObjectName("statusSplitter")
        self.statusSplitter.tab.setFixedSize(14, 20)  # short enough for the one-line bar
        infoLayout.addWidget(self.databaseSelector)
        infoLayout.addWidget(self.statusSplitter, stretch=1)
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
        # shown when the database profile signs in with Stanford and is not signed in
        self.signInButton = QPushButton("Sign in with SUNet ID")
        self.signInButton.setAutoDefault(False)
        self.signInButton.setToolTip("Sign in with your SUNet ID and Duo, in your browser")
        self.signInButton.clicked.connect(self.signInWithStanford)
        infoLayout.addWidget(self.signInButton)
        self.signInButton.hide()
        # shown when the status check failed (e.g. the host is not reachable)
        self.retryButton = QPushButton("Retry")
        self.retryButton.setAutoDefault(False)
        self.retryButton.setToolTip("Check the database status again")
        self.retryButton.clicked.connect(self.retry)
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
        # the controls for sessions, hidden while the workspace shows pipelines or plans
        self.sessionControls = QWidget()
        sessionLayout = QHBoxLayout(self.sessionControls)
        sessionLayout.setContentsMargins(0, 0, 0, 0)
        sessionLayout.setSpacing(12)
        sessionLayout.addWidget(self.experimentSelector)
        sessionLayout.addWidget(self.subjectSelector)
        sessionLayout.addStretch(1)
        # a session ID to open (findSession), centered between the subject dropdown and the check boxes
        self.sessionSearch = QLineEdit()
        self.sessionSearch.setObjectName("sessionSearch")
        self.sessionSearch.setAccessibleName("Session ID")
        self.sessionSearch.setPlaceholderText("Session ID")
        self.sessionSearch.setFixedWidth(110)
        # digits only (a pasted ID with anything else is not taken)
        self.sessionSearch.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d{1,18}"), self.sessionSearch))
        self.sessionSearch.setToolTip("Type a session ID and press Return or Go to open that session, in whichever experiment it is")
        self.sessionSearch.returnPressed.connect(self.findSession)
        searchLayout = QHBoxLayout()
        searchLayout.setSpacing(4)
        searchLayout.addWidget(self.sessionSearch)
        self.sessionSearchButton = QPushButton("Go")
        self.sessionSearchButton.setObjectName("sessionSearchButton")
        self.sessionSearchButton.setAutoDefault(False)
        self.sessionSearchButton.setToolTip("Open the session with this ID")
        self.sessionSearchButton.clicked.connect(self.findSession)
        searchLayout.addWidget(self.sessionSearchButton)
        sessionLayout.addLayout(searchLayout)
        sessionLayout.addStretch(1)
        # deleted sessions, drawn dotted, to undelete (double-click)
        self.showDeletedBox = QCheckBox("Show deleted sessions")
        self.showDeletedBox.setObjectName("showDeleted")
        self.showDeletedBox.setToolTip("Also show deleted sessions, drawn with dotted borders; double-click one to undelete it")
        self.showDeletedBox.toggled.connect(self.showDeletedChanged)
        sessionLayout.addWidget(self.showDeletedBox)
        # saves that never finished, to clean up (for accounts with the remove permission: updateOrphanControls)
        self.showOrphanedBox = QCheckBox("Show orphaned saves")
        self.showOrphanedBox.setObjectName("showDeleted")
        self.showOrphanedBox.setToolTip("Also show saves that never finished (their process was stopped, or their computer lost power or its network), "
                                        "drawn dashed in orange; click one for its details and Clean up…")
        self.showOrphanedBox.toggled.connect(self.showOrphanedChanged)
        self.showOrphanedBox.hide()
        sessionLayout.addWidget(self.showOrphanedBox)
        experimentLayout.addWidget(self.sessionControls, 1)
        # keeps the view dropdown at the right while the session controls are hidden
        experimentLayout.addStretch(0)
        # what the workspace shows: sessions, pipelines, studies, study plans or accounts
        self.catalogSelector = CenteredComboBox()
        self.catalogSelector.setObjectName("viewSelector")
        self.catalogSelector.setAccessibleName("Show")
        self.catalogSelector.displayFormat = "{}  ▾"
        self.catalogSelector.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.catalogSelector.setToolTip("Show the database's sessions, its saved pipelines, its studies (the subjects enrolled in each), its study plans (what the launcher runs), or its accounts")
        for view in self.CATALOG_VIEWS:
            if view is None: self.catalogSelector.insertSeparator(self.catalogSelector.count())
            else: self.catalogSelector.addItem(*view)
        experimentLayout.addWidget(self.catalogSelector)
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
        # copies the text the pane shows (see copyBuffer)
        self.copyBufferButton = QToolButton()
        self.copyBufferButton.setObjectName("copyBuffer")
        self.copyBufferButton.setText("Copy buffer")
        self.copyBufferButton.setToolTip("Copy the text shown in this pane to the clipboard")
        self.copyBufferButton.setCursor(Qt.PointingHandCursor)
        self.copyBufferButton.clicked.connect(self.copyBuffer)
        # as wide as its widest label, so "Copied" does not move the dropdown beside it
        self.copyBufferButton.setText("Nothing to copy")
        self.copyBufferButton.setFixedWidth(self.copyBufferButton.sizeHint().width())
        self.copyBufferButton.setText("Copy buffer")
        titleRow.addWidget(self.copyBufferButton)
        for attribute, name, views in (("sessionViewSelector", "Session view", self.SESSION_VIEWS), ("runViewSelector", "Run view", self.RUN_VIEWS), ("scanViewSelector", "Scan view", self.SCAN_VIEWS)):
            selector = CenteredComboBox()
            selector.setObjectName("viewSelector")
            selector.setAccessibleName(name)
            selector.displayFormat = "{}  ▾"
            selector.setSizeAdjustPolicy(QComboBox.AdjustToContents)
            selector.setToolTip("Summary reads only the database, so it shows at once; print() and display() load the session")
            for view in views:
                if view is None: selector.insertSeparator(selector.count())
                else: selector.addItem(*view)
            titleRow.addWidget(selector)
            selector.hide()
            setattr(self, attribute, selector)
        self.paneStack = QStackedWidget()
        self.paneMessage = QLabel()
        self.paneMessage.setObjectName("paneMessage")
        self.paneMessage.setWordWrap(True)
        self.paneMessage.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        # the clicked run: its display() plot, then what its print() prints, scrolling together
        self.runDisplay = _pglPaneScrollArea()
        self.runDisplay.setObjectName("runDisplay")
        self.runDisplay.setWidgetResizable(True)
        self.runDisplay.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # the Cache view: what the local cache keeps for the session, those downstream of it and its raw session's whole lineage, each with a button to clear it
        self.clearCacheButton = QPushButton("Clear all")
        self.clearCacheButton.setAutoDefault(False)
        self.clearCacheButton.setToolTip("Remove everything in the cache folder (every database and session); files are downloaded again when next needed")
        self.clearCacheButton.clicked.connect(self.clearAllCache)
        self.cacheSettingsButton = QPushButton("Settings…")
        self.cacheSettingsButton.setAutoDefault(False)
        self.cacheSettingsButton.setToolTip("The database settings, where the cache's limits per session and in total are set (the least recently used files are removed first)")
        self.cacheSettingsButton.clicked.connect(self.editSettings)
        self.cachePage = _pglLineagePage(self.CACHE_GROUPS, buttonText="Clear", pressed=self.clearCacheGroup, wholeButtons=(self.clearCacheButton, self.cacheSettingsButton))
        self.cacheHeading, self.wholeCacheNote, self.cacheText = self.cachePage.heading, self.cachePage.wholeNote, self.cachePage.text
        self.cacheGroupRows = {key: (title, values[0], button) for key, (title, values, button) in self.cachePage.rows.items()}
        # the Storage view: what the database stores for them, each with a button to delete those sessions
        self.storagePage = _pglLineagePage(self.CACHE_GROUPS, columns=("Total", "Unique"), pressed=self.deleteStorageGroup,
                                           buttonText={"session": "Delete session…", "downstream": "Delete downstream…", "lineage": "Delete lineage…"})
        self.storageShown, self.storagePlan = None, None
        # the session the Cache view shows, and the cache areas of each of its groups (to clear)
        self.cacheShown, self.cacheGroupAreas, self.cacheGroupUnsaved = None, {}, {}
        # the History view: the session's actions and their products, with what a double-click shows below
        self.historyGraph = _pglHistoryGraph()
        self.historyGraph.boxClicked.connect(self.showHistoryDetails)
        self.historyGraph.actionActivated.connect(lambda index: self.showHistoryOutput(("action", index)))
        self.historyGraph.productActivated.connect(lambda index, productID: self.showHistoryOutput(("product", index, productID)))
        self.historyGraph.logsActivated.connect(lambda index: self.showHistoryOutput(("logs", index)))
        self.historyGraph.pendingActivated.connect(self.editPendingStep)
        self.historyGraph.pendingMenuRequested.connect(self.pendingMenu)
        self.historyGraph.buttonPressed.connect(self.pendingButton)
        self.historyOutput = _pglPaneScrollArea()
        self.historyOutput.setObjectName("runDisplay")
        self.historyOutput.setWidgetResizable(True)
        self.historyOutput.setFrameShape(QFrame.NoFrame)
        # the details below the history, with an arrow to close and reopen them, or drag them up over the whole history
        self.historyPage = _pglPaneSplitter(Qt.Vertical, self.historyOutput, self.historyGraph, 300, bottom=True, paneName="details", workspaceName="the history")
        self.historyPage.setObjectName("historySplitter")
        # its details start collapsed (down), opening at 300 when asked for; after that, where it was left (saved with the layout)
        self.historyPage.setSizes([780, 0]); self.historyPage.updateTab()
        # the session the History view shows, and what was double-clicked in it (see showHistoryOutput)
        self.historyShown, self.historyTarget = None, None
        # a pipeline run's details (its box clicked)
        self.actionRunPage = _pglActionRunView()
        self.actionRunPage.postgresProvider = lambda: self.connectedPostgres
        self.actionRunPage.setContentsMargins(8, 8, 8, 8)
        self.actionRunPage.cancelRequested.connect(self.cancelActionRun)
        self.actionRunPage.dismissRequested.connect(self.dismissActionRun)
        # an orphaned save's details (its box clicked), with Clean up…
        self.orphanPage = _pglOrphanView()
        self.orphanPage.setContentsMargins(8, 8, 8, 8)
        self.orphanPage.cleanUpRequested.connect(self.cleanUpOrphan)
        for widget in (self.paneMessage, self.runDisplay, self.cachePage, self.storagePage, self.historyPage, self.actionRunPage, self.orphanPage): self.paneStack.addWidget(widget)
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
        self.sessionGraph.actionRunClicked.connect(self.showActionRunSession)
        self.sessionGraph.sessionMenuRequested.connect(self.sessionMenu)
        self.sessionGraph.sessionNotesRequested.connect(self.sessionNotesCornerClicked)
        self.sessionGraph.sessionQARequested.connect(self.showSessionQA)
        self.sessionGraph.actionRunActivated.connect(self.showActionRunSession)
        self.sessionGraph.actionRunMenuRequested.connect(self.actionRunMenu)
        self.sessionGraph.orphanClicked.connect(self.showOrphan)
        self.sessionGraph.orphanMenuRequested.connect(self.orphanMenu)
        self.sessionGraph.orphanProvider = self.graphOrphans
        self.pipelineExtracted.connect(self.receiveSessionPipeline)
        self.sessionGraph.backRequested.connect(lambda: self.showCheckpoint(None))
        self.sessionGraph.runClicked.connect(self.showRun)
        self.sessionGraph.scanClicked.connect(self.showScan)
        self.sessionGraph.scansActivated.connect(self.openScans)
        self.sessionGraph.scanModeChanged.connect(lambda mode: self.preferences.setValue("scanMode", mode))
        # plans and pipelines (the catalog views), in place of the sessions
        self.catalogGraph = _pglCatalogGraph()
        self.catalogGraph.boxClicked.connect(self.catalogBoxClicked)
        self.catalogGraph.boxActivated.connect(self.catalogBoxActivated)
        self.catalogGraph.backRequested.connect(self.catalogBack)
        self.catalogGraph.addRequested.connect(self.catalogAdd)
        self.catalogGraph.slotDropped.connect(self.orderDropped)
        self.catalogGraph.slotCleared.connect(self.orderCleared)
        self.catalogGraph.buttonPressed.connect(self.orderButton)
        self.catalogGraph.menuChosen.connect(self.chooseCollection)
        self.catalogGraph.gapDropped.connect(self.pipelineInserted)
        self.catalogGraph.boxMenuRequested.connect(self.catalogMenu)
        self.catalogGraph.countChanged.connect(self.setSessionCount)
        self.workspaceStack = QStackedWidget()
        self.workspaceStack.addWidget(self.sessionGraph)
        self.workspaceStack.addWidget(self.catalogGraph)
        # the database's accounts and groups (Accounts in the view dropdown)
        self.accountsPage = _pglAccountsPage(self)
        self.workspaceStack.addWidget(self.accountsPage)
        workspaceLayout.addWidget(self.workspaceStack)
        # the catalog view shown ("sessions", "pipelines" or "plans"); the plans and pipelines read (lists of records, None until read);
        # the experiment and session plans opened (planIDs, outermost first), and the pipeline opened (its ID, or None);
        # what the right pane shows (a box's key); and each plan or pipeline loaded, by ("plan", planID) or ("pipeline", pipelineID): (it, problem)
        self.catalogView = "sessions"
        self.planRecords, self.pipelineRecords = None, None
        self.planPath, self.pipelineOpen = [], None
        # the studies read (records, None until read), the study opened (its ID, or None for all of them), and the subject of it opened
        # (their subjectID, or None for all of them)
        self.studyRecords, self.studyOpen, self.subjectOpen = None, None, None
        self.catalogShown = None
        self.catalogItems = {}
        # plans and pipelines being loaded, and how many times those loaded were dropped (a load from before is then ignored)
        self.catalogLoading, self.catalogEpoch = set(), 0
        # the number of the latest read of the plans or pipelines, and the box to select once it is drawn
        self.catalogReads, self.catalogSelection = 0, None
        # session plans' run orders changed here and not saved yet, by planID: the planID of each run's run plan, None for
        # none (IDs, so a rename meanwhile keeps them); saved, or not, on leaving the session plan (confirmLeaveSession);
        # the database they are of; and the database selector's choice, to go back to if leaving is cancelled
        self.orderEdits, self.catalogDatabase, self.databaseIndex = {}, None, -1
        # pipelines changed here and not saved yet, by pipelineID: the changed copy; saved, or not, on leaving it (confirmLeaveSession)
        self.pipelineEdits = {}
        # the steps waiting to run on checkpoints whose History view was shown, as read (pendingStepsOf), and those changed here and
        # not saved yet, by sessionID: the changed queue; saved, or not, on leaving its History view (confirmLeavePending)
        self.pendingSteps, self.pendingEdits = {}, {}
        # the action collections (found once), and the one whose actions a pipeline shows to add (remembered)
        self.actionCollectionsFound, self.actionCollection = None, "pglActions"
        # sessions of each experiment of the connected database, read once (cleared on each status check)
        self.connectedPostgres = None
        # sessionCache holds the sessions that are not deleted; sessionRecords every one read, deleted ones included (in the order to draw them)
        self.sessionCache, self.sessionRecords = {}, {}
        self.sessionGeneration = 0
        self.experimentsGeneration = 0
        self.selectedSessionIDs = []
        # each session's run details, by sessionID (cleared on each status check), and the
        # session whose runs are shown: the worker reads runs only for that session
        self.runCache = {}
        self.runSession = None
        # each MRI session's scans and their matches to runs, by sessionID (see scanColumn, scanState)
        self.scanCache = {}
        self.loadingScans = set()
        # each MRI session's alignment scan (index or None), read from the session once it is loaded (readAlignmentScanJob), and those being read
        self.alignmentScanCache, self.loadingAlignmentScans = {}, set()
        # whether each MRI session matches any scan to a run: True, False, or None if not known (see sessionViewProblem),
        # and the sessions whose state is being read
        self.scanMatchState = {}
        self.readingScanMatches = set()
        self.selectedRunIndices = []
        # sessions being loaded, each run's plot and printout once made, and the run the pane shows
        self.loadingSessions = set()
        self.runViews = {}
        # the optional views each run has ((sessionID, runIndex): set of modes, see runViewModes), once its session is loaded
        self.runModes = {}
        self.shownRun = None
        # the task last chosen in the Task code view, shown for other runs that have it
        self.codeTaskName = None
        # and in the Stimuli view
        self.stimulusTaskName = None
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
        self.statusStage.connect(self.showStatusStage, Qt.QueuedConnection)
        self.reconnectDone.connect(self.receiveReconnect, Qt.QueuedConnection)
        # a lost connection (connectionFailures): when the viewer connected (failures before it do not count), the server and
        # why while it is lost (else None), the status bar's text while connected (to show again once it is back), and what
        # the right pane last showed read from the database (sessionID, runIndex, mode), shown again when a read fails because the connection is lost
        self.connectedAt, self.lostConnection, self.connectedStatus, self.displayedKey = None, None, ("", ""), None
        # a database problem found while connected (showDatabaseProblem), when the status was last checked, and the status action while connected
        self.databaseProblem, self.statusCheckedAt, self.connectedAction = None, time.time(), None
        self.runsReady.connect(self.receiveRuns, Qt.QueuedConnection)
        self.runUpdated.connect(self.receiveRunUpdate, Qt.QueuedConnection)
        self.runShown.connect(self.receiveView, Qt.QueuedConnection)
        self.runRecordingReady.connect(self.receiveRunRecording, Qt.QueuedConnection)
        self.runModesKnown.connect(self.receiveRunModes, Qt.QueuedConnection)
        self.historyRead.connect(self.receiveHistory, Qt.QueuedConnection)
        self.historyOutputReady.connect(self.receiveHistoryOutput, Qt.QueuedConnection)
        self.productOpened.connect(self.receiveProductOpened, Qt.QueuedConnection)
        # the buttons of products being opened in an outside viewer, by target (openProductIn)
        self.openingProducts = {}
        self.historyPartReady.connect(self.receiveHistoryPart, Qt.QueuedConnection)
        self.scansReady.connect(self.receiveScans, Qt.QueuedConnection)
        self.alignmentScanReady.connect(self.receiveAlignmentScan, Qt.QueuedConnection)
        self.volumesFetched.connect(self.showVolumes, Qt.QueuedConnection)
        self.volumeScanStarted.connect(self.showVolumeScan, Qt.QueuedConnection)
        self.cacheRead.connect(self.receiveCache, Qt.QueuedConnection)
        self.storageRead.connect(self.receiveStorage, Qt.QueuedConnection)
        self.storageDeleted.connect(self.storageSessionsDeleted, Qt.QueuedConnection)
        self.catalogRead.connect(self.receiveCatalog, Qt.QueuedConnection)
        self.accountsRead.connect(self.receiveAccounts, Qt.QueuedConnection)
        self.signInFinished.connect(self.receiveSignIn, Qt.QueuedConnection)
        # whether a Stanford sign-in is waiting for the browser
        self.signingIn = False
        # the connected login's account (pglDatabase._myAccount; None for a login that is not an account, or a database without accounts),
        # and the database administrator's password once entered here for changing accounts (this login lacking the accounts permission)
        self.myAccount, self.accountsAdmin = None, None
        # scans being fetched for the volume viewer: request number: (progress dialog, sessionID); a canceled request is removed
        self.volumeRequests = {}
        # pipelines being extracted from a session and saved (Save pipeline…): their requests, whose progress window shows the stage
        self.pipelineSaves = []
        # pipeline runs (Apply pipeline…), drawn after their input sessions: those last read, the active ones (runID: input sessionID), whether a
        # read is under way (and whether another was asked for meanwhile), the experiments whose sessions are to be read again because runs on
        # them ended, and each open run window by runID. They are read at most once a minute while runs are active (readActionRuns).
        self.actionRunRecords, self.activeRuns, self.staleExperiments = [], {}, set()
        # the checkpoint each run shown saved last (it saves one after each step), to read the sessions again when it changes
        self.runResults = {}
        self.readingActionRuns, self.actionRunsReadAgain, self.actionRunDatabase = False, False, None
        # runs being started here, shown at once as "Preparing: <name>" boxes until their own records are read (startRun): by token (a
        # negative number, their box's runID); and what was said when each run started (e.g. code not committed), by runID, for its details
        self.preparingRuns, self.preparingCount, self.runNotes = {}, 0, {}
        # a checkpoint Configure saved (configurePipeline), selected and shown once the sessions are read again; the view chosen before a
        # configured checkpoint was clicked (showSession switches to its History view), back for the next session clicked
        self.showAfterReload, self.viewBeforeConfigured = None, None
        self.pipelineConfigured.connect(self.receivePipelineConfigured, Qt.QueuedConnection)
        self.actionRunTimer = QTimer(self)
        self.actionRunTimer.setSingleShot(True)
        self.actionRunTimer.timeout.connect(self.readActionRuns)
        self.actionRunsRead.connect(self.receiveActionRuns, Qt.QueuedConnection)
        self.actionRunRequestDone.connect(self.receiveActionRunRequest, Qt.QueuedConnection)
        self.actionRunRecorded.connect(self.receiveActionRunRecorded, Qt.QueuedConnection)
        self.actionRunStartDone.connect(self.receiveActionRunStart, Qt.QueuedConnection)
        self.volumeRequestNumbers = count()
        # poll the network activity recorder: transfers report their bytes without calling back here, so polling costs them nothing
        self.action = None
        self.networkTimer = QTimer(self)
        self.networkTimer.setInterval(self.NETWORK_POLL_MS)
        self.networkTimer.timeout.connect(self.updateNetwork)
        self.networkTimer.start()
        self.scanMatchesKnown.connect(self.receiveScanMatchState, Qt.QueuedConnection)
        self.sessionsReady.connect(self.receiveSessions, Qt.QueuedConnection)
        self.sessionFound.connect(self.receiveFoundSession, Qt.QueuedConnection)
        self.experimentsRead.connect(self.receiveExperiments, Qt.QueuedConnection)
        self.sessionsUndeleted.connect(self.sessionsRestored, Qt.QueuedConnection)
        self.orphansRead.connect(self.receiveOrphanedSaves, Qt.QueuedConnection)
        self.orphanCleaned.connect(self.orphanCleanedUp, Qt.QueuedConnection)
        self.orphanCleanupStage.connect(self.orphanCleanupProgress, Qt.QueuedConnection)
        self.orphanMeasured.connect(self.receiveOrphanUsage, Qt.QueuedConnection)
        # the orphaned saves as last read (None: not read, or the database keeps none), when, whether a read is under way, and those being cleaned up
        # ({sessionID: what its cleanup is doing now, or True})
        self.orphanedSaves, self.orphansReadAt, self.readingOrphans, self.cleaningOrphans = None, 0.0, False, {}
        self.rereadOrphans = False
        # how much storage each orphaned save uses, once measured ({sessionID: {"files", "bytes"}, or {"error"}}; None while measuring)
        self.orphanUsage = {}
        self.databaseSelector.currentIndexChanged.connect(self.databaseChanged)
        settingsButton = QPushButton("Database settings")
        settingsButton.setToolTip("The settings of the database chosen at the top: where it is, how it is reached, its cache folder and limits")
        settingsButton.clicked.connect(self.editSettings)
        # how the viewer looks for you (pgl.databaseViewerSettings()): the QA marks' colors
        viewerSettingsButton = QPushButton("Viewer settings")
        viewerSettingsButton.setToolTip("How the viewer looks and works for you: the colors of the QA marks on session boxes, and the code editor code and notebooks open in")
        viewerSettingsButton.clicked.connect(self.editViewerSettings)
        # the external tools (pgl.externalTools()) and the action runners (pgl.actionRunnerSettings()), as a notebook opens them
        toolsButton = QPushButton("External tools")
        toolsButton.setToolTip("PGL's external tools (FreeSurfer, AFNI, MATLAB, ...): their status on each action runner, and Install, Configure and Verify there")
        toolsButton.clicked.connect(self.editExternalTools)
        runnersButton = QPushButton("Action runners")
        runnersButton.setToolTip("Where pipeline runs run (this computer, another computer over SSH, Sherlock or another Slurm cluster): edit them, add new ones, Verify and Setup")
        runnersButton.clicked.connect(self.editActionRunners)
        closeButton = QPushButton("Close")
        closeButton.clicked.connect(self.close)

        buttonBar = QWidget()
        buttonBar.setObjectName("buttonBar")
        # slim, as the two rows at the top: compact buttons (on this bar only, not the dialogs it opens)
        buttonBar.setStyleSheet("QPushButton { padding: 3px 12px; min-width: 0px; }")
        controls = QHBoxLayout(buttonBar)
        controls.setContentsMargins(14, 4, 14, 4)
        controls.addWidget(settingsButton)
        controls.addWidget(viewerSettingsButton)
        controls.addWidget(toolsButton)
        controls.addWidget(runnersButton)
        controls.addStretch()
        controls.addWidget(closeButton)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.topSplitter, stretch=1)
        layout.addWidget(buttonBar)
        self.preferences = QSettings("pgl", "pglDatabaseViewer")
        self.actionCollection = self.preferences.value("actionCollection", "pglActions") or "pglActions"
        # the colors of the QA marks on session boxes (Viewer settings)
        _pglCheckpointBox.QA_COLORS = self.qaColors()
        geometry = self.preferences.value("geometry")
        if isinstance(geometry, QByteArray): self.restoreGeometry(geometry)
        self.topSplitter.restorePane(self.preferences)
        self.rightSplitter.restorePane(self.preferences)
        self.statusSplitter.restorePane(self.preferences)
        self.historyPage.restorePane(self.preferences)
        # the scans shown beside the runs (all, or only those matched to runs), and the session and run views, chosen last time
        if self.preferences.value("scanMode") in dict(_pglSessionGraph.scanModes()): self.sessionGraph.scanMode = self.preferences.value("scanMode")
        with QSignalBlocker(self.showDeletedBox): self.showDeletedBox.setChecked(self.preferences.value("showDeleted") in (True, "true"))
        with QSignalBlocker(self.showOrphanedBox): self.showOrphanedBox.setChecked(self.preferences.value("showOrphaned") in (True, "true"))
        # the catalog view chosen last time
        catalogIndex = self.catalogSelector.findData(self.preferences.value("catalogView"))
        if catalogIndex >= 0: self.catalogSelector.setCurrentIndex(catalogIndex)
        self.changeCatalogView(remember=False)
        self.catalogSelector.currentIndexChanged.connect(lambda index: self.changeCatalogView())
        for kind in ("session", "run", "scan"):
            selector = self.viewSelector(kind)
            viewIndex = selector.findData(self.preferences.value(f"{kind}View"))
            if viewIndex >= 0: selector.setCurrentIndex(viewIndex)
            selector.currentIndexChanged.connect(partial(lambda kind, index: self.changeView(kind), kind))
        self.finished.connect(self.saveLayout)
        self.refreshDatabases()

    # =====================================================================
    def saveLayout(self):
        self.preferences.setValue("geometry", self.saveGeometry())
        self.topSplitter.savePane(self.preferences)
        self.rightSplitter.savePane(self.preferences)
        self.statusSplitter.savePane(self.preferences)
        self.historyPage.savePane(self.preferences)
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
        self.databaseIndex = self.databaseSelector.currentIndex()
        self.refreshStatus()

    # =====================================================================
    def databaseChanged(self, index):
        """Another database chosen: first offer to save a session plan's run order changed here (Cancel keeps the database shown)."""
        if self.orderEdits or self.pipelineEdits or self.pendingEdits:
            # ask (and save) with the database the changes are of selected
            with QSignalBlocker(self.databaseSelector): self.databaseSelector.setCurrentIndex(self.databaseIndex)
            if not self.confirmLeaveSession(): return
            with QSignalBlocker(self.databaseSelector): self.databaseSelector.setCurrentIndex(index)
        self.databaseIndex = index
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
            def stage(text):
                """What the schema update is doing now (_pglStage), for the status bar."""
                try: self.statusStage.emit(generation, f"Updating schema: {text}")
                except RuntimeError: pass  # the viewer closed meanwhile
            try:
                if migrateTarget is not None:
                    with _pglStage.listen(stage): detail, failed, action = self.updatePostgresSchema(name, migrateTarget, password)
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
                # who is logged in (and that they use the database, for the Accounts page's last seen)
                account = None
                try:
                    with postgres.connect() as connection:
                        if connection is not None:
                            account = pglDatabase._myAccount(connection, postgres)
                            pglDatabase._noteSeen(connection, postgres)
                except Exception:
                    pass
                if account is not None:
                    first, newline, rest = summary.partition("\n")
                    who = "shared login" if account["shared"] else account["name"]
                    summary = f"{first} · {who} ({', '.join(account['groups']) or 'no groups'}){newline}{rest}"
                return summary, False, ("connected", postgres, experiments, account)
            detail = startError or (warnings[-1] if warnings else "Database status could not be verified.")
            # pending migrations can be applied from here (Update schema) by an admin; others are told whom to ask
            if detail.startswith("Schema is not up to date"):
                pending = [line.strip() for line in detail.splitlines()[1:] if line.startswith("    ")]
                admins = pglDatabaseViewer.migrationAdmins(postgres)
                if admins is None: return detail, True, ("migrate", postgres, pending)
                return pglDatabaseViewer.askAdminText(postgres, pending, admins), True, None
            # signing in with Stanford (the profile's stanfordSignIn): not signed in, or the sign-in refused (Sign in with SUNet ID)
            if getattr(postgres, "_stanfordSignIn", False) and pglStanfordSignIn.cached(postgres) is None:
                reason = re.sub(r"^\(.*?\)\s*", "", detail).strip()
                return ("Not signed in · sign in with your SUNet ID to use this database" if reason.startswith("Not signed in") else reason), True, ("signIn", postgres)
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
    @staticmethod
    def migrationAdmins(postgres):
        """Who may apply a database's pending migrations (in the status thread): None if this person may (Update schema): the database
        administrator's password is saved here (e.g. they made the database), or their account is an admin's (the accounts
        permission), or the database has no accounts to tell (the administrator's password, asked for, decides). Otherwise the
        admins to ask (pglAccounts._admins; empty if there are none)."""
        try:
            if postgres._readSavedPassword(postgres.adminUser, local=postgres.connectionTransport != "ssh") is not None: return None
            with postgres.connect() as connection:
                if connection is None: return None
                account = pglDatabase._myAccount(connection, postgres)
                if account is None or "accounts" in account["permissions"]: return None
                return pglDatabase._admins(connection, postgres)
        except Exception:
            return None  # not known: Update schema is offered, and the administrator's password still decides

    # =====================================================================
    @staticmethod
    def askAdminText(postgres, pending, admins):
        """The status for a schema behind this PGL, for someone who is not an admin: whom to ask to apply its migrations (first line,
        shown in the status bar), then the migrations and the admins in full (its tooltip)."""
        count = len(pending)
        def contact(admin): return f"{admin['displayName'] or admin['name']}" + (f" ({admin['email']})" if admin["email"] else "")
        if not admins: who = f"whoever administers this database (its PostgreSQL administrator, {postgres.adminUser})"
        elif len(admins) <= 2: who = " or ".join(contact(admin) for admin in admins)
        else: who = f"{contact(admins[0])}, {contact(admins[1])} or another admin"
        lines = [f"Schema is not up to date · {count or 'some'} migration{'s' if count != 1 else ''} to apply: ask {who}"]
        lines += [f"    {name}" for name in pending]
        lines.append("Only an admin of this database can apply its migrations (Update schema in the database viewer). "
                     "Until they do, this PGL cannot use it: it needs those changes to the database.")
        if len(admins) > 2: lines.append("Its admins: " + "; ".join(contact(admin) for admin in admins))
        return "\n".join(lines)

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
    def updateNetwork(self):
        """Show network activity at the right of the info bar (polled): a download in progress with its
        bytes, percent and speed, or a database query or login with how long it has taken so far; otherwise the last measured download speed. The database link's round trip
        always comes last, so it stays at the far right whatever else is shown."""
        snapshot = _pglNetworkActivity.snapshot()
        formatBytes = _pglNetworkActivity.formatBytes
        self.checkConnection(self.connectionFailures(snapshot))
        self.checkDatabaseProblems(snapshot)
        postgres = self.action[1] if self.action is not None and len(self.action) > 1 and isinstance(self.action[1], pglPostgres) else None
        host = postgres._networkHost if postgres is not None else None
        roundTrip = snapshot["roundTrips"].get(host) if host is not None else None
        roundTripText = None if roundTrip is None else ("round trip <1 ms" if roundTrip < 0.0005 else f"round trip {roundTrip * 1000:.0f} ms")
        transfers = snapshot["transfers"]
        activity = ""
        if transfers:
            # the oldest transfer, with a count of any others alongside
            transfer = transfers[0]
            done, total = transfer["done"], transfer["total"]
            if total: amount = f"{formatBytes(done)} / {formatBytes(total)} ({100 * done / total:.0f}%)"
            elif done: amount = f"{formatBytes(done)} received"
            else: amount = f"{time.monotonic() - transfer['started']:.1f} s"  # a wait, or a query whose result has not arrived: how long so far
            activity = f"{transfer['description']} — {amount}"
            if len(transfers) > 1: activity += f" (+{len(transfers) - 1} more)"
            parts = [activity]
            if transfer["rate"]: parts.append(f"{formatBytes(transfer['rate'])}/s")
            if roundTripText: parts.append(roundTripText)
        else:
            parts = []
            # this server's last measured download speed, else the latest measured anywhere (e.g. storage reached under another name)
            speeds = snapshot["speeds"]
            speed = speeds.get((host, "download")) if host is not None else None
            if speed is None and postgres is not None and postgres.connectionTransport == "ssh":
                speed = next((rate for (_, direction), rate in reversed(speeds.items()) if direction == "download"), None)
            if speed is not None: parts.append(f"download {formatBytes(speed)}/s")
            if roundTripText: parts.append(roundTripText)
        text = "  ·  ".join(parts)
        if text != self.networkLabel.text():
            self.networkLabel.setText(text)
            self.networkLabel.setToolTip("Network activity. The round trip is timed on a one-query exchange with the database when it connects;"
                                         " the download speed is measured on file transfers from the server." if text else "")
        # volume viewer requests waiting on their files show the download too
        for progress, _ in list(self.volumeRequests.values()):
            label = progress.property("baseText") + (f"\n{activity}" if activity else "")
            if progress.labelText() != label: progress.setLabelText(label)
            if transfers and transfers[0]["total"]:
                progress.setRange(0, 1000)
                progress.setValue(round(1000 * transfers[0]["done"] / transfers[0]["total"]))
            elif progress.maximum() != 0:
                progress.setRange(0, 0)
        # so do pipelines being saved, with what they are doing (and for how long): reading a history is not a transfer
        for request in self.pipelineSaves: self.showPipelineSaveStage(request, activity)

    # =====================================================================
    def showStatusStage(self, generation, text):
        """The status bar's text while a status step is under way (statusStage): what it is doing, or what it waits for."""
        if generation != self.statusGeneration: return
        self.statusLabel.setText(self.statusText(text, False))
        self.statusLabel.setToolTip(text)

    # =====================================================================
    def showStatus(self, generation, detail, failed, action=None):
        # A slow check can finish after a profile change or a Settings edit.
        # action: ("start", postgres) when PostgreSQL is stopped, ("migrate",
        # postgres, pending migration names) when the schema is not up to date
        # and this person may apply them (an admin: see migrationAdmins)
        if generation != self.statusGeneration: return
        self.action = action
        kind = action[0] if action is not None else None
        self.startButton.setVisible(kind == "start")
        self.connectedPostgres = action[1] if kind == "connected" else None
        self.connectedAt = time.time() if kind == "connected" else None
        self.myAccount = action[3] if kind == "connected" and len(action) > 3 else None
        if self.databaseName() != getattr(self, "accountsDatabase", None): self.accountsAdmin, self.accountsDatabase = None, self.databaseName()
        self.lostConnection, self.displayedKey = None, None
        # a database problem found while connected (showDatabaseProblem), and when the status was last checked (problems before then are known)
        self.databaseProblem, self.statusCheckedAt = None, time.time()
        self.retryButton.setEnabled(True)
        self.sessionCache, self.sessionRecords = {}, {}
        self.runCache = {}
        self.loadingSessions = set()
        self.scanCache = {}
        self.loadingScans = set()
        # each MRI session's alignment scan (index or None), read from the session once it is loaded (readAlignmentScanJob), and those being read
        self.alignmentScanCache, self.loadingAlignmentScans = {}, set()
        # whether each MRI session matches any scan to a run: True, False, or None if not known (see sessionViewProblem),
        # and the sessions whose state is being read
        self.scanMatchState = {}
        self.readingScanMatches = set()
        self.runViews = {}
        # the optional views each run has ((sessionID, runIndex): set of modes, see runViewModes), once its session is loaded
        self.runModes = {}
        self.historyData, self.historyOutputs = {}, {}
        # History outputs being made ((generation, sessionID, target): showHistoryOutput), and for each session the target whose
        # output was abandoned because it was no longer shown (made again if the History view comes back to it: showHistory)
        self.historyLoading, self.historyAbandoned = set(), {}
        # the places already filled in each History output being made ((generation, sessionID, target): {place: blocks}), kept if it is
        # abandoned so they are not drawn again, and the page now shown filling ({"key": that, "slots": {place: its widget}}, or None)
        self.historyParts, self.historyLive = {}, None
        self.pendingSteps, self.pendingEdits = {}, {}
        self.shownRun = None
        # plans and pipelines are read again; what was opened stays open, unless it belonged to another database (its IDs could be another's):
        # then what was open in this one last time (restoreCatalogOpen)
        self.planRecords, self.pipelineRecords, self.studyRecords, self.catalogShown = None, None, None, None
        if self.databaseName() != self.catalogDatabase:
            self.orderEdits, self.pipelineEdits = {}, {}
            self.catalogDatabase = self.databaseName()
            self.restoreCatalogOpen()
        self.forgetCatalogItems()
        self.sessionGeneration += 1
        # the pipeline runs are read again (now, if connected); windows on another database's runs close
        self.actionRunRecords, self.activeRuns, self.staleExperiments, self.runResults = [], {}, set(), {}
        self.readingActionRuns, self.actionRunsReadAgain = False, False
        self.preparingRuns, self.runNotes = {}, {}
        self.actionRunTimer.stop()
        self.sessionGraph.setActionRuns([])
        # the orphaned saves are read again (now, if connected and shown)
        self.orphanedSaves, self.orphansReadAt, self.readingOrphans, self.cleaningOrphans = None, 0.0, False, {}
        self.rereadOrphans = False
        # how much storage each orphaned save uses, once measured ({sessionID: {"files", "bytes"}, or {"error"}}; None while measuring)
        self.orphanUsage = {}
        self.updateOrphanControls()
        if self.databaseName() != self.actionRunDatabase:
            self.actionRunPage.record = None
            self.actionRunDatabase = self.databaseName()
        self.showPaneMessage("")
        if kind != "connected":
            self.sessionGraph.showMessage("")
            self.catalogGraph.showMessage("")
            # not another database's (or a login's that is gone) accounts
            self.accountsPage.accounts, self.accountsPage.myAccount = [], None
            self.accountsPage.showMessage("Not connected to a database.")
        self.showExperiments(action[2] if kind == "connected" else None)
        if kind == "connected":
            self.loadCatalog()
            self.readActionRuns()
            if self.orphansShown(): self.readOrphanedSaves()
            if self.catalogView == "accounts": self.loadAccounts()
            # an admin chose this account's password: choose one's own now
            if self.myAccount is not None and self.myAccount["mustChangePassword"] and not self.myAccount["runLogin"]: QTimer.singleShot(300, self.askNewPassword)
        self.updateSchemaButton.setVisible(kind == "migrate")
        self.signInButton.setVisible(kind == "signIn")
        self.retryButton.setVisible(failed and kind not in ("start", "signIn"))
        self.retryButton.setToolTip("Check the database status again")
        self.statusLabel.setText(self.statusText(detail, failed))
        self.statusLabel.setToolTip(detail)
        self.statusLabel.setStyleSheet("color: #ff7b72;" if failed else "")
        if kind == "connected": self.connectedStatus, self.connectedAction = (self.statusLabel.text(), detail), action

    # =====================================================================
    @staticmethod
    def statusText(detail, failed):
        """The status bar's text for a status (its first line), with Connected in green."""
        state, separator, details = detail.splitlines()[0].partition(" · ")
        stateText = '<span style="color: #7ee787">Connected</span>' if state == "Connected" and not failed else escape(state)
        return stateText + separator + escape(details)

    ################################################################
    # Lost connection: say so, keep what is shown, and reconnect
    ################################################################
    # =====================================================================
    def connectionFailures(self, snapshot=None):
        """The servers whose connection failed or dropped since the viewer connected and has not worked since
        (_pglNetworkActivity.recordFailure): {host: {"error", "time"}}. Empty when not connected."""
        if self.connectedPostgres is None or self.connectedAt is None: return {}
        failures = (snapshot or _pglNetworkActivity.snapshot())["failures"]
        return {host: failure for host, failure in failures.items() if failure["time"] >= self.connectedAt}

    # =====================================================================
    def checkConnection(self, failures=None):
        """Whether the connection is lost (connectionFailures), saying so in the status bar with Retry, or that it is back.

        Polled (updateNetwork), and asked by reads that failed: while the
        connection is lost they keep what is shown instead of replacing it
        with why they failed, and what they read is not remembered.
        """
        if failures is None: failures = self.connectionFailures()
        if failures:
            host, failure = max(failures.items(), key=lambda item: item[1]["time"])
            if self.lostConnection != (host, failure["error"]): self.showConnectionLost(host, failure["error"], failure["time"])
            return True
        # the database reached, but refusing what is asked (e.g. its schema is older than this PGL): said, with what to do, until Retry finds it fixed
        if self.databaseProblem is not None:
            if self.lostConnection is not None:
                self.lostConnection = None
                self.showDatabaseProblem(self.databaseProblem, self.action)
            return True
        if self.lostConnection is not None: self.showConnectionBack()
        return False

    # =====================================================================
    def showConnectionLost(self, host, error, when):
        """The status bar says the connection to host was lost (and why), with Retry; what is shown stays."""
        self.lostConnection = (host, error)
        since = datetime.fromtimestamp(when).strftime("%H:%M:%S")
        self.statusLabel.setText(escape(f"Connection lost · {host}: {error}" if host else f"Connection lost · {error}"))
        self.statusLabel.setStyleSheet("color: #ff7b72;")
        self.statusLabel.setToolTip(f"The connection to {host or 'the database'} failed at {since}:\n{error}\n\n"
                                    "What is shown was read before and stays shown, but nothing new can be read until the connection is back.\n"
                                    "The viewer notices when a later read works; click Retry to try now.")
        self.retryButton.setToolTip("Connect to the database again, keeping what is shown")
        self.retryButton.setVisible(True)

    # =====================================================================
    def checkDatabaseProblems(self, snapshot):
        """A database problem that is not the network's, recorded since the status was last checked (_pglNetworkActivity.recordProblem:
        e.g. a table missing, as when the schema is older than this PGL, or a password rejected): check the status again
        (reconnect), which says what it is in the status bar, with what to do (Update schema, Start, Retry), as when connecting."""
        if self.connectedPostgres is None or self.lostConnection is not None or self.databaseProblem is not None or not self.retryButton.isEnabled(): return
        host = self.connectedPostgres._networkHost
        problem = snapshot.get("problems", {}).get(host)
        if problem is None or problem["time"] <= self.statusCheckedAt: return
        self.reconnect()

    # =====================================================================
    def showDatabaseProblem(self, detail, action):
        """The database is reached but is not usable as it is (its status checked while connected: e.g. the schema is not up to date,
        PostgreSQL stopped, or the password rejected): the status bar says so as when connecting, with its button (action: as checkPostgres
        gives it: ("migrate", ...) Update schema, ("start", ...) Start, else Retry); what is shown stays."""
        self.databaseProblem, self.action = detail, action
        kind = action[0] if action is not None else None
        self.startButton.setVisible(kind == "start")
        self.updateSchemaButton.setVisible(kind == "migrate")
        self.signInButton.setVisible(kind == "signIn")
        self.retryButton.setVisible(kind not in ("start", "signIn"))
        self.retryButton.setToolTip("Check the database status again, keeping what is shown")
        self.statusLabel.setText(self.statusText(detail, True))
        self.statusLabel.setToolTip(detail + "\n\nWhat is shown was read before and stays shown, but nothing new can be read until this is fixed.")
        self.statusLabel.setStyleSheet("color: #ff7b72;")

    # =====================================================================
    def showConnectionBack(self):
        """The connection works again: the status bar as it was while connected, and what could not be read meanwhile read now."""
        self.lostConnection, self.databaseProblem = None, None
        if self.connectedAction is not None: self.action = self.connectedAction
        self.startButton.hide(); self.updateSchemaButton.hide(); self.signInButton.hide()
        text, tooltip = self.connectedStatus
        self.statusLabel.setText(text)
        self.statusLabel.setToolTip(tooltip)
        self.statusLabel.setStyleSheet("")
        self.retryButton.hide()
        self.retryButton.setToolTip("Check the database status again")
        # the view asked for that could not be read (the pane went back to what it showed before, or says why)
        if self.shownRun is not None and self.shownRun != self.displayedKey: self.showView(*self.shownRun[:2])
        # sessions or runs that could not be read
        experiment = self.experimentSelector.currentText()
        if self.runSession is None and self.catalogView == "sessions" and experiment:
            if experiment in self.staleExperiments: self.reloadSessions()
            elif experiment not in self.sessionCache: self.loadSessions()
        elif self.runSession is not None and self.runSession not in self.runCache and self.runSession not in self.loadingSessions:
            self.loadRuns(self.runSession)
        if self.catalogView in ("plans", "pipelines", "studies") and self.catalogRecords(self.catalogView) is None: self.loadCatalog(self.catalogShown)

    # =====================================================================
    def retry(self):
        """Retry: reconnect, keeping what is shown, if the connection was lost; otherwise check the database status again."""
        if (self.lostConnection is not None or self.databaseProblem is not None) and self.connectedPostgres is not None: self.reconnect()
        else: self.refreshStatus()

    # =====================================================================
    def reconnect(self):
        """Check the database status again on a thread (receiveReconnect), as when connecting (checkPostgres), without forgetting what has
        been read or clearing what is shown."""
        generation, name = self.statusGeneration, self.databaseSelector.currentText()
        self.retryButton.setEnabled(False)
        self.statusLabel.setText(escape("Reconnecting…" if self.lostConnection is not None else "Checking status…"))
        self.statusLabel.setStyleSheet("")
        self.statusCheckedAt = time.time()

        def check():
            # whether the network failed while checking (so the connection is lost), or the database answered with a problem of its own
            mark = _pglNetworkActivity.failureMark()
            try:
                detail, failed, action = self.checkPostgres(name, None)
            except Exception as error:
                detail, failed, action = f"Could not check database status: {pglMessages.formatError(error)}", True, None
            try:
                self.reconnectDone.emit(generation, (detail, failed, action, _pglNetworkActivity.failedSince(mark)))
            except RuntimeError:
                pass  # The viewer closed while the database was responding.
        Thread(target=check, name="pglDatabaseReconnect", daemon=True).start()

    # =====================================================================
    @Slot(int, object)
    def receiveReconnect(self, generation, result):
        """The status checked again (reconnect): connected, with what could not be read read now; still lost and why; or reached but
        not usable as it is (showDatabaseProblem: e.g. the schema not up to date, with Update schema)."""
        if generation != self.statusGeneration or self.connectedPostgres is None: return
        detail, failed, action, networkFailed = result
        self.retryButton.setEnabled(True)
        self.statusCheckedAt = time.time()
        if not failed and action is not None and action[0] == "connected":
            # failures before now no longer count (a server that still fails reports again when next used)
            self.connectedAt = time.time()
            self.connectedStatus = (self.statusText(detail, False), detail)
            self.lostConnection = ("", "")  # so showConnectionBack runs even if the poll already saw no failure
            self.databaseProblem = None
            self.checkConnection()
            return
        if action is not None or not networkFailed:
            # reached, but not usable as it is (or not reached, for a reason that is not the network's): said as when connecting;
            # the failures until now (e.g. connections refused by a stopped PostgreSQL) are what it explains
            self.lostConnection, self.connectedAt = None, time.time()
            self.showDatabaseProblem(detail, action)
            return
        # recorded as the connection's failure, so the status bar (checkConnection, polled) says why
        reason = next((line for line in detail.splitlines() if line.strip() and not line.startswith("Could not complete")), detail.strip())
        _pglNetworkActivity.recordFailure(self.connectedPostgres._networkHost, reason)
        self.checkConnection()

    # =====================================================================
    def keepShownView(self, key, problem):
        """A read for the right pane (key: sessionID, runIndex, mode) failed while the connection is lost: show again what it showed before, if
        that is at hand without reading the database, else say why it is not shown. Returns False (doing nothing) if the connection is not lost."""
        if not self.checkConnection(): return False
        if self.shownRun != key: return True
        previous = self.displayedKey
        if previous is not None and previous != key and self.viewAtHand(previous):
            sessionID, runIndex, mode = previous
            selector = self.viewSelector(runIndex)
            index = selector.findData(mode)
            if index >= 0 and selector.currentIndex() != index:
                with QSignalBlocker(selector): selector.setCurrentIndex(index)
                self.preferences.setValue(f"{self.viewKind(runIndex)}View", mode)
            box = self.sessionGraph.boxes.get(sessionID if runIndex is None else runIndex)
            if box is not None and (runIndex is None) == (self.runSession is None):
                with QSignalBlocker(self.sessionGraph.scene()):
                    self.sessionGraph.scene().clearSelection()
                    box.setSelected(True)
            self.showView(sessionID, runIndex)
            return True
        message = f"Not read: the connection to {self.lostConnection[0] or 'the database'} was lost. It is read when the connection is back (or click Retry)."
        if key[2] == "historyGraph": self.historyGraph.showMessage(message)
        elif key[2] == "storage": self.storagePage.text.setText(self.ansiToHtml(message))
        else: self.showPaneMessage(message, self.viewTitle(key[0], key[1]), selector=self.viewSelector(key[1]))
        return True

    # =====================================================================
    def viewAtHand(self, key):
        """Whether a right-pane view (sessionID, runIndex, mode) can be shown without reading the database."""
        sessionID, runIndex, mode = key
        if mode == "historyGraph": return sessionID in self.historyData
        if mode == "cache": return True
        if mode == "storage": return False
        return key in self.runViews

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
        self.fillExperiments(self.preferences.value(f"experiment/{self.databaseSelector.currentData()}"))
        self.showExperiment(remember=False)

    # =====================================================================
    def listed(self, counts):
        """Whether to list an experiment or subject with these counts (_readExperimentSummaries): one whose sessions are all deleted only while Show deleted sessions is set."""
        return bool(counts.get("rawSessions")) or not counts.get("deletedRawSessions") or self.showDeletedBox.isChecked()

    # =====================================================================
    def fillExperiments(self, selected):
        """List the experiments in the experiment dropdown, selecting selected if listed (else the first); returns whether it is."""
        names = sorted((name for name, counts in self.experiments.items() if self.listed(counts)), key=lambda name: (name == "Unknown", name.casefold(), name))
        with QSignalBlocker(self.experimentSelector):
            self.experimentSelector.clear()
            self.experimentSelector.addItems(names)
            if selected in names: self.experimentSelector.setCurrentIndex(names.index(selected))
        self.experimentSelector.setVisible(bool(names))
        self.subjectSelector.setVisible(bool(names))
        return selected in names

    # =====================================================================
    def fillSubjects(self, selected):
        """List the selected experiment's subjects in the subject dropdown, with their raw sessions (and deleted ones, if shown), selecting selected if listed (else All); returns whether it is."""
        counts = self.experiments.get(self.experimentSelector.currentText(), {})
        bySubject = {subject: entry for subject, entry in counts.get("bySubject", {}).items() if self.listed(entry)}
        subjects = sorted(bySubject, key=lambda subject: (subject == "Unknown", subject.casefold(), subject))
        showDeleted = self.showDeletedBox.isChecked()
        # subjects whose sessions are all deleted count when shown ("Unknown" stands for sessions without a subject, which are not counted)
        nSubjects = counts.get("subjects", 0) + sum(1 for subject, entry in bySubject.items() if not entry["rawSessions"] and subject != "Unknown")
        with QSignalBlocker(self.subjectSelector):
            self.subjectSelector.clear()
            self.subjectSelector.addItem(f"All (n={nSubjects})", None)
            for subject in subjects:
                entry = bySubject[subject]
                deleted = f", {entry['deletedRawSessions']} deleted" if showDeleted and entry.get("deletedRawSessions") else ""
                self.subjectSelector.addItem(f"{subject} (n={entry['rawSessions']}{deleted})", subject)
            index = self.subjectSelector.findData(selected) if selected else 0
            self.subjectSelector.setCurrentIndex(max(index, 0))
        return index >= 0

    # =====================================================================
    def showExperiment(self, index=None, *, remember=True):
        """List the subjects of the selected experiment, and remember the experiment for this database."""
        name = self.experimentSelector.currentText()
        if not name:
            self.sessionGraph.showMessage("No experiments in this database")
            return
        databaseID = self.databaseSelector.currentData()
        if remember: self.preferences.setValue(f"experiment/{databaseID}", name)
        self.fillSubjects(self.preferences.value(f"subject/{databaseID}/{name}"))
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
    def loadSessions(self, *, reload=False):
        """Draw the sessions of the selected experiment and subject, reading the experiment once (again if reload)."""
        experiment = self.experimentSelector.currentText()
        if self.connectedPostgres is None or not experiment:
            self.sessionGraph.showMessage("")
            return
        if experiment in self.sessionCache and not reload:
            self.drawSessions()
            return
        # read again (reload): the sessions read before stay drawn until the new ones arrive
        if experiment not in self.sessionCache: self.sessionGraph.showMessage("Loading sessions…")
        generation, postgres = self.sessionGeneration, self.connectedPostgres

        # =================================================================
        def read():
            with pglMessages.collectWarnings() as warnings:
                try:
                    records, error = pglDatabase._readExperimentSessions(postgres, experiment, includeDeleted=True), ""
                    # each record carries its checkpoint's QA state (its latest QA flag), for its box's mark, and its count of notes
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
            if self.checkConnection():
                # the sessions read before stay drawn (reloadSessions keeps them until new ones arrive), and are read again when the connection is back
                if experiment in self.sessionCache: self.staleExperiments.add(experiment)
                elif experiment == self.experimentSelector.currentText():
                    self.sessionGraph.showMessage(f"The sessions were not read: the connection to {self.lostConnection[0] or 'the database'} was lost. They are read when it is back (or click Retry).")
                return
            if experiment == self.experimentSelector.currentText(): self.sessionGraph.showMessage(error)
            return
        reread = experiment in self.sessionCache
        self.sessionRecords[experiment] = records
        self.sessionCache[experiment] = [record for record in records if not record.get("deleted") and not record.get("onlyWithDeleted")]
        if experiment != self.experimentSelector.currentText(): return
        if reread and self.runSession is None:
            # read again (reloadSessions) while drawn: redrawn in place, the session shown in the right pane staying selected and shown
            self.sessionGraph.setSessions(self.subjectSessions(), what=self.sessionsDrawn())
            shown = self.shownRun[0] if self.shownRun is not None and self.shownRun[1] is None else None
            box = self.sessionGraph.boxes.get(shown)
            if box is not None: box.setSelected(True)
            elif shown is not None:
                # no longer drawn (e.g. a pipeline run's earlier checkpoint, removed when it saved the next)
                self.shownRun = None
                self.showPaneMessage("")
        else: self.drawSessions()
        # a checkpoint Configure just saved (configurePipeline): selected and shown, in its History view (showSession)
        configured, self.showAfterReload = self.showAfterReload, None
        box = self.sessionGraph.boxes.get(configured) if configured is not None else None
        if box is not None:
            self.sessionGraph.scene().clearSelection()
            box.setSelected(True)
            self.sessionGraph.revealBox(box)
            self.showSession(configured)

    # =====================================================================
    def subjectSessions(self, *, includeDeleted=None):
        """The cached sessions of the selected experiment, for the selected subject (or all); deleted ones too if includeDeleted (by default, as Show deleted sessions is set)."""
        if includeDeleted is None: includeDeleted = self.showDeletedBox.isChecked()
        experiment = self.experimentSelector.currentText()
        records = self.sessionRecords.get(experiment, []) if includeDeleted else self.sessionCache.get(experiment, [])
        subject = self.subjectSelector.currentData()
        if subject is not None: records = [record for record in records if subject in record["subjects"]]
        return records

    # =====================================================================
    def sessionsDrawn(self):
        """What the session graph draws as the sessions: those of the database, experiment and subject selected (where it stays scrolled)."""
        return ("sessions", self.databaseSelector.currentData(), self.experimentSelector.currentText(), self.subjectSelector.currentData())

    # =====================================================================
    def checkpointKey(self):
        """Where the open session is remembered: per database, experiment, and subject."""
        return f"checkpoint/{self.databaseSelector.currentData()}/{self.experimentSelector.currentText()}/{self.subjectSelector.currentData() or ''}"

    # =====================================================================
    def drawSessions(self):
        """Draw the sessions, or reopen the session that was open last time."""
        remembered = self.preferences.value(self.checkpointKey())
        sessionID = next((record["sessionID"] for record in self.subjectSessions(includeDeleted=False) if str(record["sessionID"]) == remembered), None)
        self.showCheckpoint(sessionID, remember=False)

    # =====================================================================
    def showCheckpoint(self, sessionID, *, remember=True):
        """Draw all the sessions (sessionID None), or the runs of one; remember which."""
        if remember: self.preferences.setValue(self.checkpointKey(), "" if sessionID is None else str(sessionID))
        # opening the session whose details are shown keeps them shown
        keepDetails = sessionID is not None and self.shownRun is not None and self.shownRun[:2] == (sessionID, None)
        # leaving the History view of a checkpoint whose steps waiting were changed here: save them first, or not (Cancel stays)
        if not keepDetails and self.pendingEdits and not self.confirmLeavePending(): return
        if not keepDetails: self.shownRun = None
        # leaving a session whose runs are still being read: stop reading them (the worker
        # skips its jobs); coming back reads on from the summaries recorded so far
        previous, self.runSession = self.runSession, sessionID
        if previous is not None and previous != sessionID and any(record["stage"] != "done" for record in self.runCache.get(previous, [])):
            self.runCache.pop(previous, None)
            self.loadingSessions.discard(previous)
        if not keepDetails: self.showPaneMessage("" if sessionID is None else "Click a run to show it.")
        if sessionID is None and self.experimentSelector.currentText() in self.staleExperiments: self.reloadSessions()
        elif sessionID is None: self.sessionGraph.setSessions(self.subjectSessions(), what=self.sessionsDrawn())
        else: self.loadRuns(sessionID)

    # =====================================================================
    def findSession(self):
        """Open the session whose ID is typed in the session ID box, in whichever experiment it is (read on a thread: receiveFoundSession)."""
        # the box takes only digits
        text = self.sessionSearch.text()
        if not text or self.connectedPostgres is None: return
        sessionID = int(text)
        generation, postgres, preferred = self.sessionGeneration, self.connectedPostgres, self.experimentSelector.currentText() or None
        self.sessionSearchButton.setEnabled(False)

        # =================================================================
        def read():
            with pglMessages.collectWarnings() as warnings:
                try:
                    result, error = pglDatabase._findViewerSession(postgres, sessionID, preferredExperiment=preferred), ""
                    if result is None: error = warnings[-1] if warnings else "The connection was cancelled."
                except Exception as exception:
                    result, error = None, f"Could not look for session {sessionID}: {pglMessages.formatError(exception)}"
                    pglMessages.warning(error)
            try:
                self.sessionFound.emit(generation, sessionID, result, error)
            except RuntimeError:
                pass  # The viewer closed while the database was responding.

        Thread(target=read, name="pglDatabaseFindSession", daemon=True).start()

    # =====================================================================
    @Slot(int, object, object, str)
    def receiveFoundSession(self, generation, sessionID, result, error):
        """Open the session searched for (findSession), or say why not: it does not exist, is deleted, or is not drawn."""
        self.sessionSearchButton.setEnabled(True)
        # a slow read can finish after a database change
        if generation != self.sessionGeneration: return
        if result is None:
            QMessageBox.warning(self, "Find session", error or f"Could not look for session {sessionID}.")
            return
        if not result["found"]:
            reason = result.get("reason")
            QMessageBox.information(self, "Find session", f"Session {sessionID} does not exist." if not reason else f"Session {sessionID} is not shown in the viewer: {reason}.")
            return
        experiment, record = result["experiment"], result["record"]
        if record.get("deleted"):
            QMessageBox.information(self, "Find session", f"Session {sessionID} is deleted. {_pglCheckpointBox.deletionText(record)}.\n\n"
                                    f"Check Show deleted sessions and choose experiment {experiment} to see it; double-click it there to undelete it.")
            return
        databaseID = self.databaseSelector.currentData()
        # its experiment, if another is selected
        if experiment != self.experimentSelector.currentText():
            index = self.experimentSelector.findText(experiment)
            if index < 0:
                QMessageBox.information(self, "Find session", f"Session {sessionID} is in experiment {experiment}, which the experiment dropdown does not list yet. Click Retry to read the experiments again.")
                return
            with QSignalBlocker(self.experimentSelector): self.experimentSelector.setCurrentIndex(index)
            self.preferences.setValue(f"experiment/{databaseID}", experiment)
            self.fillSubjects(self.preferences.value(f"subject/{databaseID}/{experiment}"))
        # All subjects, if the subject selected would hide it
        subject = self.subjectSelector.currentData()
        if subject is not None and subject not in record["subjects"]:
            with QSignalBlocker(self.subjectSelector): self.subjectSelector.setCurrentIndex(0)
            self.preferences.setValue(f"subject/{databaseID}/{experiment}", "")
        # opened as the session open last time is (drawSessions), once the experiment's sessions are read (again, if read before it was saved)
        self.preferences.setValue(self.checkpointKey(), str(sessionID))
        if all(cached["sessionID"] != sessionID for cached in self.sessionCache.get(experiment, [])): self.sessionCache.pop(experiment, None)
        self.sessionSearch.clear()
        self.loadSessions()

    # =====================================================================
    def openSession(self, sessionID):
        """Show the runs of a double-clicked session, or offer to undelete a deleted one."""
        record = self.deletedRecord(sessionID)
        if record is not None: self.askUndelete(record)
        else: self.showCheckpoint(sessionID)

    # =====================================================================
    def deletedRecord(self, sessionID):
        """The record of a deleted session the viewer has read, else None."""
        return next((record for records in self.sessionRecords.values() for record in records if record["sessionID"] == sessionID and record.get("deleted")), None)

    # =====================================================================
    def showDeletedChanged(self, checked):
        """Show or hide the deleted sessions; remembered for next time."""
        self.preferences.setValue("showDeleted", bool(checked))
        if self.connectedPostgres is None: return
        # experiments and subjects whose sessions are all deleted come and go: if the one selected goes, show the one selected instead
        if not self.fillExperiments(self.experimentSelector.currentText()):
            self.showExperiment(remember=False)
            return
        if not self.fillSubjects(self.subjectSelector.currentData()):
            self.showSubject(remember=False)
            return
        if self.runSession is not None: return
        # hiding them: a deleted session whose details are shown goes too
        if not checked and self.shownRun is not None and self.deletedRecord(self.shownRun[0]) is not None:
            self.shownRun = None
            self.showPaneMessage("")
        self.sessionGraph.setSessions(self.subjectSessions(), what=self.sessionsDrawn())

    # =====================================================================
    # Orphaned saves (Show orphaned saves): saves that never finished, to clean up
    # =====================================================================
    ORPHAN_POLL_SECONDS = 60

    # =====================================================================
    def mayCleanUpOrphans(self):
        """Whether this login may clean up orphaned saves (the remove permission), so Show orphaned saves is offered."""
        return self.connectedPostgres is not None and self.myAccount is not None and "remove" in (self.myAccount.get("permissions") or [])

    # =====================================================================
    def orphansShown(self):
        """Whether orphaned saves are drawn: Show orphaned saves is set, and offered."""
        return self.showOrphanedBox.isChecked() and self.mayCleanUpOrphans()

    # =====================================================================
    def updateOrphanControls(self):
        """Offer Show orphaned saves to logins with the remove permission (hidden for others), and say if the database keeps no record of them."""
        self.showOrphanedBox.setVisible(self.mayCleanUpOrphans())
        available = self.orphanedSaves is not None or self.orphansReadAt == 0.0
        self.showOrphanedBox.setEnabled(available)
        if not available: self.showOrphanedBox.setToolTip("This database keeps no record of orphaned saves yet: update its schema (migration 0031_orphaned_saves)")

    # =====================================================================
    def showOrphanedChanged(self, checked):
        """Show or hide the orphaned saves; remembered for next time."""
        self.preferences.setValue("showOrphaned", bool(checked))
        if checked and self.mayCleanUpOrphans(): self.readOrphanedSaves()
        else:
            if self.paneStack.currentWidget() is self.orphanPage: self.showPaneMessage("")
            self.sessionGraph.redrawOrphans()

    # =====================================================================
    def readOrphanedSaves(self):
        """Read the orphaned saves on a thread (pglDatabase._readOrphanedSaves), then draw them (receiveOrphanedSaves). One read at a time:
        asked during one (e.g. after a cleanup, while a poll reads), it reads again once that one is in, so the newer state is drawn."""
        postgres = self.connectedPostgres
        if postgres is None: return
        if self.readingOrphans:
            self.rereadOrphans = True
            return
        self.readingOrphans, generation = True, self.sessionGeneration

        def read():
            try:
                records, problem = pglDatabase._readOrphanedSaves(postgres), ""
            except Exception as error:
                records, problem = None, pglMessages.formatError(error)
            try:
                self.orphansRead.emit(generation, records, problem)
            except RuntimeError:
                pass  # The viewer closed while the database was responding.
        Thread(target=read, name="pglOrphanedSaves", daemon=True).start()

    # =====================================================================
    @Slot(int, object, str)
    def receiveOrphanedSaves(self, generation, records, problem):
        """Draw the orphaned saves read, and update the one whose details are shown. A read that failed is tried again with the runs' next."""
        if generation != self.sessionGeneration: return
        self.readingOrphans = False
        # asked again meanwhile: this read may be older than what was asked about (e.g. a cleanup), so read again and draw that
        if self.rereadOrphans:
            self.rereadOrphans = False
            self.readOrphanedSaves()
            return
        if problem: return
        self.orphanedSaves, self.orphansReadAt = records, time.time()
        self.measureOrphans()
        self.updateOrphanControls()
        shown = self.orphanPage.record if self.paneStack.currentWidget() is self.orphanPage else None
        if shown is not None:
            current = next((record for record in records or [] if record["sessionID"] == shown["sessionID"]), None)
            if current is not None: self.orphanPage.setRecord(current, cleaning=self.cleaningOrphans.get(current["sessionID"], False))
            elif shown["sessionID"] not in self.cleaningOrphans: self.showPaneMessage(f"The save of checkpoint {shown['sessionID']} is no longer orphaned (it was cleaned up, or it finished).")
        self.sessionGraph.redrawOrphans()

    # =====================================================================
    def measureOrphans(self):
        """Give each orphaned save read how much storage it uses (its "usage", shown on its box and in its details), measuring on a thread
        (pglDatabase._measureOrphanedSave) those not measured yet, or whose measuring failed. Each is measured once, and again after a cleanup."""
        postgres, generation = self.connectedPostgres, self.sessionGeneration
        for record in self.orphanedSaves or []: record["usage"] = self.orphanUsage.get(record["sessionID"])
        pending = [dict(record) for record in self.orphanedSaves or [] if record["sessionID"] not in self.orphanUsage or "error" in (self.orphanUsage[record["sessionID"]] or {})]
        if postgres is None or not pending: return
        for record in pending: self.orphanUsage[record["sessionID"]] = None

        def measure():
            for record in pending:
                try:
                    usage = pglDatabase._measureOrphanedSave(postgres, record)
                except Exception as error:
                    usage = {"error": pglMessages.formatError(error)}
                try:
                    self.orphanMeasured.emit(generation, record["sessionID"], usage)
                except RuntimeError:
                    return  # The viewer closed while the storage was responding.
        Thread(target=measure, name="pglMeasureOrphanedSaves", daemon=True).start()

    # =====================================================================
    @Slot(int, int, object)
    def receiveOrphanUsage(self, generation, sessionID, usage):
        """How much storage an orphaned save uses (measureOrphans): on its box, and in its details if shown."""
        if generation != self.sessionGeneration or sessionID not in self.orphanUsage: return
        self.orphanUsage[sessionID] = usage
        record = next((orphan for orphan in self.orphanedSaves or [] if orphan["sessionID"] == sessionID), None)
        if record is None: return
        record["usage"] = usage
        shown = self.orphanPage.record
        if self.paneStack.currentWidget() is self.orphanPage and shown is not None and shown["sessionID"] == sessionID:
            self.orphanPage.setRecord(record, cleaning=self.cleaningOrphans.get(sessionID, False))
        self.sessionGraph.redrawOrphans()

    # =====================================================================
    def graphOrphans(self, records):
        """The orphaned saves to draw with records (the sessions drawn): a derived save after a checkpoint of this experiment it saves from
        (for the subject shown), a raw one with this experiment (and subject), and one whose experiment is not known (saved before saves
        recorded it) with every experiment. None while Show orphaned saves is off."""
        if not self.orphansShown() or not self.orphanedSaves: return []
        experiment, subject = self.experimentSelector.currentText(), self.subjectSelector.currentData()
        known = {record["sessionID"]: record for record in self.sessionRecords.get(experiment, [])}
        shown = []
        for orphan in self.orphanedSaves:
            origin, parent = orphan["origin"], known.get(orphan.get("parentSessionID"))
            # saving from a checkpoint of this experiment: with it, for its subjects
            if parent is not None:
                if subject is None or subject in parent["subjects"]: shown.append(orphan)
            # else where it said it was saving, if it said
            elif origin.get("experiment"):
                if origin["experiment"] == experiment and (subject is None or subject in (origin.get("subjects") or [])): shown.append(orphan)
            else: shown.append(orphan)
        return shown

    # =====================================================================
    def showOrphan(self, record):
        """An orphaned save's box clicked: its details in the right pane (_pglOrphanView), with Clean up…."""
        if self.pendingEdits and not self.confirmLeavePending():
            self.returnToPendingEdits()
            return
        self.sessionGraph.scene().clearSelection()
        self.rightSplitter.showPane(minimumSize=620)
        self.shownRun = None
        self.orphanPage.setRecord(record, cleaning=self.cleaningOrphans.get(record["sessionID"], False))
        self.setPaneTitle(f"Orphaned save {record['sessionID']}")
        self.paneStack.setCurrentWidget(self.orphanPage)

    # =====================================================================
    def orphanMenu(self, record, position):
        """An orphaned save's menu (right-click its box)."""
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        details = menu.addAction("Show details")
        cleanUp = menu.addAction("Clean up…")
        cleanUp.setToolTip("Stop this save and delete the files it uploaded")
        cleanUp.setEnabled(record["sessionID"] not in self.cleaningOrphans)
        chosen = menu.exec(position)
        if chosen is details: self.showOrphan(record)
        elif chosen is not None and chosen is cleanUp: self.cleanUpOrphan(record["sessionID"])

    # =====================================================================
    def cleanUpOrphan(self, sessionID):
        """Clean up… (an orphaned save's details or menu): after asking, stop it and delete what it uploaded, on a thread
        (pglDatabase.cleanUpOrphanedSave), then say how it went (orphanCleanedUp)."""
        record = next((orphan for orphan in self.orphanedSaves or [] if orphan["sessionID"] == sessionID), None)
        if record is None or sessionID in self.cleaningOrphans: return
        where = f"{record['root'].rstrip('/')}/{record['folder']}"
        usage = _pglOrphanBox.usageText(record)
        text = [f"Its files in {where}{f' ({usage})' if usage else ''} are deleted. Nothing refers to them: it never registered the checkpoint."]
        if record["state"] == "silent": text.append(f"It has not been heard from for {_pglOrphanBox.since(record['silenceSeconds'])}. If it does somehow still run, its save fails.")
        text.append(f"Checkpoint ID {sessionID} is not used again.")
        box = QMessageBox(QMessageBox.Question, "Clean up orphaned save", f"Clean up the unfinished save of checkpoint {sessionID} ({_pglOrphanBox.what(record)})?", QMessageBox.Yes | QMessageBox.Cancel, self)
        box.setInformativeText("\n\n".join(text))
        button = box.button(QMessageBox.Yes)
        button.setText("Clean up")
        button.setMinimumWidth(button.fontMetrics().horizontalAdvance(button.text()) + 40)
        box.setDefaultButton(QMessageBox.Cancel)
        if box.exec() != QMessageBox.Yes: return
        settingsName, generation = self.databaseSelector.currentText() or None, self.sessionGeneration
        self.cleaningOrphans[sessionID] = True
        if self.paneStack.currentWidget() is self.orphanPage and self.orphanPage.record is not None and self.orphanPage.record["sessionID"] == sessionID: self.orphanPage.setRecord(record, cleaning=True)

        def stage(text):
            try:
                self.orphanCleanupStage.emit(generation, sessionID, text)
            except RuntimeError:
                pass  # The viewer closed meanwhile.

        def job():
            with _pglStage.listen(stage), pglMessages.collectWarnings() as warnings:
                try:
                    summary = pglDatabase.cleanUpOrphanedSave(sessionID, settingsName=settingsName)
                except Exception as error:
                    summary = None
                    pglMessages.warning(f"Could not clean up the save of checkpoint {sessionID}: {pglMessages.formatError(error)}")
            try:
                self.orphanCleaned.emit(generation, sessionID, summary, list(warnings))
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        Thread(target=job, name="pglCleanUpOrphanedSave", daemon=True).start()

    # =====================================================================
    @Slot(int, int, str)
    def orphanCleanupProgress(self, generation, sessionID, text):
        """What an orphaned save's cleanup is doing now (cleanUpOrphan): shown in its details while they are shown."""
        if generation != self.sessionGeneration or sessionID not in self.cleaningOrphans: return
        self.cleaningOrphans[sessionID] = text
        record = self.orphanPage.record
        if self.paneStack.currentWidget() is self.orphanPage and record is not None and record["sessionID"] == sessionID: self.orphanPage.setRecord(record, cleaning=text)

    # =====================================================================
    @Slot(int, int, object, object)
    def orphanCleanedUp(self, generation, sessionID, summary, problems):
        """An orphaned save cleaned up (cleanUpOrphan): say how it went, and read the orphaned saves again."""
        if generation != self.sessionGeneration: return
        self.cleaningOrphans.pop(sessionID, None)
        self.orphanUsage.pop(sessionID, None)
        if summary is None:
            QMessageBox.warning(self, "Clean up orphaned save", f"The save of checkpoint {sessionID} was not cleaned up.\n\n" + "\n\n".join(re.sub(r"^\(.*?\)\s*", "", problem) for problem in problems))
        elif self.paneStack.currentWidget() is self.orphanPage and self.orphanPage.record is not None and self.orphanPage.record["sessionID"] == sessionID:
            self.showPaneMessage(f"Cleaned up the save of checkpoint {sessionID}: deleted {summary['removedFiles']:,} files ({pglDatabase._formatBytes(summary['removedBytes'])}).")
        self.readOrphanedSaves()

    # =====================================================================
    def askUndelete(self, record):
        """Offer to undelete a double-clicked deleted session: the whole deletion group it went with, through its top-level session."""
        sessionID, top = record["sessionID"], record["deletionTop"] or record["sessionID"]
        group = sorted({other["sessionID"] for records in self.sessionRecords.values() for other in records if other.get("deletionTop") == top} | {sessionID, top})
        others = [number for number in group if number != sessionID]
        listed = lambda numbers: ("session " if len(numbers) == 1 else "sessions ") + ", ".join(map(str, numbers))
        text = [f"{_pglCheckpointBox.deletionText(record)}."]
        if top != sessionID:
            text.append(f"It was deleted together with session {top}, and sessions deleted together are undeleted together: undeleting it also undeletes {listed(others)}.")
        elif others:
            text.append(f"Undeleting it also undeletes the sessions deleted with it: {listed(others)}.")
        text.append("Undeleted sessions show in lists and can be loaded again.")
        box = QMessageBox(QMessageBox.Question, "Undelete session", f"Undelete session {sessionID}?", QMessageBox.Yes | QMessageBox.Cancel, self)
        box.setInformativeText("\n\n".join(text))
        button = box.button(QMessageBox.Yes)
        button.setText("Undelete" if len(group) == 1 else f"Undelete {len(group)} sessions")
        # macOS message box buttons keep a fixed width that cuts off longer text
        button.setMinimumWidth(button.fontMetrics().horizontalAdvance(button.text()) + 40)
        box.setDefaultButton(QMessageBox.Cancel)
        if box.exec() != QMessageBox.Yes: return
        settingsName, generation = self.databaseSelector.currentText() or None, self.sessionGeneration

        def job():
            with pglMessages.collectWarnings() as warnings:
                try:
                    changed = pglDatabase.undeleteSession(top, settingsName=settingsName)
                except Exception as error:
                    changed = None
                    pglMessages.warning(f"Could not undelete session {top}: {pglMessages.formatError(error)}")
            try:
                self.sessionsUndeleted.emit(generation, top, changed, list(warnings))
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        self.sessionGraph.setCursor(Qt.WaitCursor)
        Thread(target=job, name="pglUndeleteSession", daemon=True).start()

    # =====================================================================
    def reloadExperiments(self):
        """After sessions were deleted or undeleted: read the experiments (their counts, and which have sessions that are not deleted) and their sessions again."""
        self.sessionCache, self.sessionRecords, self.runCache = {}, {}, {}
        self.experimentsGeneration += 1
        generation, sessionGeneration, postgres = self.experimentsGeneration, self.sessionGeneration, self.connectedPostgres
        self.sessionGraph.showMessage("Loading sessions…")

        def read():
            try:
                experiments = pglDatabase._readExperimentSummaries(postgres)
            except Exception as error:
                pglMessages.warning(f"Could not read the experiments: {pglMessages.formatError(error)}")
                experiments = None
            try:
                self.experimentsRead.emit(generation, (sessionGeneration, experiments))
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        Thread(target=read, name="pglDatabaseExperiments", daemon=True).start()

    # =====================================================================
    @Slot(int, object)
    def receiveExperiments(self, generation, result):
        """The experiments read again (reloadExperiments): list them, keeping the selection where possible, and draw the sessions."""
        sessionGeneration, experiments = result
        # only the latest read, and only if the database has not changed since
        if generation != self.experimentsGeneration or sessionGeneration != self.sessionGeneration: return
        if experiments is not None: self.experiments = experiments
        if not self.fillExperiments(self.experimentSelector.currentText()) or experiments is None:
            self.showExperiment(remember=False)
            return
        self.fillSubjects(self.subjectSelector.currentData())
        self.showSubject(remember=False)

    # =====================================================================
    @Slot(int, int, object, object)
    def sessionsRestored(self, generation, top, changed, problems):
        """A deletion group undeleted (or not): read the experiment's sessions again, so they show restored, or say why not."""
        self.sessionGraph.unsetCursor()
        if generation != self.sessionGeneration: return
        if changed:
            self.reloadExperiments()
        else:
            QMessageBox.warning(self, "Undelete session", "Nothing was undeleted.\n\n" + "\n\n".join(problems or ["The database made no change."]))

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
            self.sessionGraph.setRuns(self.runCache[sessionID], self.scanColumn(sessionID), what=("runs", sessionID))
            self.loadScans(sessionID)
            return
        # the number of runs, from the catalog: their boxes show at once, and it says whether every run has a summary
        runCount = next((record["runs"] for record in self.sessionCache.get(self.experimentSelector.currentText(), []) if record["sessionID"] == sessionID), None)
        if runCount is None:
            self.sessionGraph.showMessage("Loading session…")
        else:
            self.runCache[sessionID] = [self.runRecord(runIndex) for runIndex in range(runCount)]
            self.sessionGraph.setRuns(self.runCache[sessionID], self.scanColumn(sessionID), what=("runs", sessionID))
        self.loadScans(sessionID)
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
    def hasScans(self, sessionID):
        """Whether the catalog lists MRI for this session (so its runs show its scans beside them)."""
        record = next((record for record in self.sessionCache.get(self.experimentSelector.currentText(), []) if record["sessionID"] == sessionID), None)
        return record is not None and "mri" in record["modalities"]

    # =====================================================================
    def scanColumn(self, sessionID):
        """The scans column of a session's run view (see _pglSessionGraph.setRuns): None without MRI."""
        if sessionID in self.scanCache:
            # with its alignment and canonical scans, once read from the loaded session
            roles = self.alignmentScanCache.get(sessionID) or {}
            return {**self.scanCache[sessionID], "alignmentScan": roles.get("alignment"), "canonicalScan": roles.get("canonical"), "alignmentKnown": sessionID in self.alignmentScanCache}
        return {"state": "loading"} if self.hasScans(sessionID) else None

    # =====================================================================
    def loadScans(self, sessionID):
        """Read the session's scans and their matches to runs in the background, once.

        Scans summarized in the database (session_scan_summary) show from one
        query; otherwise the session loads (scanRecords), and their summaries
        are then recorded so the next time is fast.
        """
        self.loadAlignmentScan(sessionID)
        if not self.hasScans(sessionID) or sessionID in self.scanCache or sessionID in self.loadingScans: return
        self.loadingScans.add(sessionID)
        args = (self.sessionGeneration, sessionID, self.databaseSelector.currentText() or None, self.connectedPostgres)
        Thread(target=self.readScanSummariesJob, args=args, name="pglDatabaseScanSummaries", daemon=True).start()

    # =====================================================================
    def loadAlignmentScan(self, sessionID, shown=True):
        """Read the session's alignment and canonical scans (pglMRI.getAlignmentScan, getCanonicalScan) on its worker, once (shown False: for a
        session whose runs are not shown, asked for by its menu): they are not in the scan summaries, so it waits
        for the session to load (as it does anyway, ahead of a click on a run)."""
        if not self.hasScans(sessionID) or sessionID in self.alignmentScanCache or sessionID in self.loadingAlignmentScans: return
        self.loadingAlignmentScans.add(sessionID)
        self.sessionWorkers.submit(sessionID, _pglSessionWorker.TASKS, partial(self.readAlignmentScanJob, self.sessionGeneration, sessionID, self.databaseSelector.currentText() or None, shown))

    # =====================================================================
    def readAlignmentScanJob(self, generation, sessionID, settingsName, shown=True):
        """Worker: the session's alignment and canonical scans ({alignment, canonical}: indices or None), for receiveAlignmentScan; skipped if
        the session is no longer shown (unless shown is False: asked for by its menu)."""
        found, roles = False, None
        try:
            if generation == self.sessionGeneration and (sessionID == self.runSession or not shown):
                # loaded one at a time, as sessions loaded ahead are (preloadSessionJob)
                with self.preloadLock: session = self.workerSession(generation, sessionID, settingsName)
                mri = session.mri
                roles, found = {"alignment": mri.getAlignmentScan() if mri is not None else None, "canonical": mri.getCanonicalScan() if mri is not None else None}, True
        except _pglSessionLoadFailed:
            pass
        try:
            self.alignmentScanReady.emit(generation, sessionID, roles, found)
        except RuntimeError:
            pass  # The viewer closed while the session loaded.

    # =====================================================================
    @Slot(int, object, object, bool)
    def receiveAlignmentScan(self, generation, sessionID, roles, found):
        """A session's alignment and canonical scans are read (found; roles as readAlignmentScanJob gives), or were not (read again next time it is shown): keep them and redraw its runs if shown."""
        if generation != self.sessionGeneration: return
        self.loadingAlignmentScans.discard(sessionID)
        if not found: return
        self.alignmentScanCache[sessionID] = roles
        if self.runSession == sessionID and sessionID in self.runCache and sessionID in self.scanCache: self.sessionGraph.setRuns(self.runCache[sessionID], self.scanColumn(sessionID), what=("runs", sessionID))

    # =====================================================================
    @staticmethod
    def scanState(summaries, note="", resolved=True):
        """The scans column's state (see _pglSessionGraph.setRuns) from scan summaries {scanIndex: pglDatabase._scanSummary()}.

        resolved is False when the scan/run matches could not be resolved (the scans then show unmatched).
        """
        scans = [{"scanIndex": scanIndex, "name": summary["name"], "fileName": summary["fileName"], "series": summary["seriesNumber"],
                  "acquiredAt": summary["acquiredAt"], "nVolumes": summary["nVolumes"], "trSeconds": summary["trSeconds"],
                  "dims": list(summary["dims"]), "runIndex": summary["runIndex"]} for scanIndex, summary in sorted(summaries.items())]
        matches = [(scan["scanIndex"], scan["runIndex"]) for scan in scans if scan["runIndex"] is not None]
        return {"state": "done", "scans": scans, "matches": matches, "summaries": summaries, "resolved": resolved, "note": note or ("" if scans else "This session has no MRI scans")}

    # =====================================================================
    def readScanSummariesJob(self, generation, sessionID, settingsName, postgres):
        """Thread: the scans from their summaries in the database; without them, load the session (readScansJob)."""
        if generation != self.sessionGeneration: return
        summaries = {}
        try:
            summaries = (pglDatabase._readScanSummaries(postgres, sessionID) or {}) if postgres is not None else {}
        except Exception as error:
            pglMessages.warning(f"Could not read the scan summaries of session {sessionID}: {pglMessages.formatError(error)}", level=1)
        try:
            # summaries are recorded for all of a checkpoint's scans at once, so any means all
            if summaries: self.scansReady.emit(generation, sessionID, self.scanState(summaries))
            else: self.sessionWorkers.submit(sessionID, _pglSessionWorker.LOAD, partial(self.readScansJob, generation, sessionID, settingsName, postgres))
        except RuntimeError:
            pass  # The viewer closed while the database was responding.

    # =====================================================================
    @staticmethod
    def scanRecords(session):
        """A loaded session's MRI scan summaries {scanIndex: pglDatabase._scanSummary()}, and whether to record them.

        Uses the scans' stored metadata (not their image files) and
        getScanRunMatches(). If the matches cannot be resolved, the scans show
        unmatched and are not recorded (rows are write-once).
        """
        scans = list(session.mri.scans) if session.mri is not None else []
        matches, resolved = [], True
        if scans and session.scanRunCorrespondence is not None:
            try:
                matches = session.getScanRunMatches()
            except Exception as error:
                resolved = False
                pglMessages.warning(f"Could not match the scans of session {session.sessionID} to its runs: {pglMessages.formatError(error)}", level=1)
        runOf = {scanIndex: runIndex for scanIndex, runIndex in matches}
        summaries = {}
        for scanIndex, scan in enumerate(scans):
            try:
                summaries[scanIndex] = pglDatabase._scanSummary(scan, runOf.get(scanIndex))
            except Exception as error:
                resolved = False
                pglMessages.warning(f"Could not summarize scan {scanIndex} of session {session.sessionID}: {pglMessages.formatError(error)}", level=1)
                fileName = " ".join((scan.name or "").split()) or f"Scan {scanIndex}"
                summaries[scanIndex] = {"name": fileName, "fileName": fileName, "seriesNumber": None, "acquiredAt": None, "dims": [], "nVolumes": None,
                                        "trSeconds": None, "runIndex": runOf.get(scanIndex), "parameters": {}}
        return summaries, resolved

    # =====================================================================
    def readScansJob(self, generation, sessionID, settingsName, postgres):
        """Worker: the session's scans and matches (loading the session if needed), for receiveScans; then record their summaries."""
        if generation != self.sessionGeneration: return
        try:
            session = self.workerSession(generation, sessionID, settingsName)
            summaries, resolved = self.scanRecords(session)
            self.scansReady.emit(generation, sessionID, self.scanState(summaries, resolved=resolved))
            if summaries and resolved and postgres is not None: self.summaryWriter.submit(0, partial(self.recordScanSummariesJob, postgres, sessionID, summaries))
        except _pglSessionLoadFailed as failure:
            self.scansReady.emit(generation, sessionID, {"state": "done", "scans": [], "matches": [], "summaries": {}, "note": str(failure)})

    # =====================================================================
    @staticmethod
    def recordScanSummariesJob(postgres, sessionID, summaries):
        """Writer: remember a session's scan summaries in the database, so next time its scans show from one query."""
        try:
            pglDatabase._recordScanSummaries(postgres, sessionID, summaries)
        except Exception as error:
            pglMessages.warning(f"Could not record the scan summaries of session {sessionID}: {pglMessages.formatError(error)}", level=1)

    # =====================================================================
    @Slot(int, object, object)
    def receiveScans(self, generation, sessionID, state):
        """A session's scans are read: keep them and redraw its runs if shown."""
        if generation != self.sessionGeneration: return
        self.loadingScans.discard(sessionID)
        # not read because the connection is lost: not kept, so they are read again next time
        if state.get("note") and not state.get("scans") and self.checkConnection(): return
        self.scanCache[sessionID] = state
        if state.get("resolved") and state["scans"]: self.receiveScanMatchState(generation, sessionID, bool(state["matches"]))
        if self.runSession == sessionID and sessionID in self.runCache: self.sessionGraph.setRuns(self.runCache[sessionID], self.scanColumn(sessionID), what=("runs", sessionID))

    # =====================================================================
    @Slot(int, object, object, str)
    def receiveRuns(self, generation, sessionID, records, error):
        # A slow load can finish after a database change or a new status check.
        if generation != self.sessionGeneration: return
        self.loadingSessions.discard(sessionID)
        current = self.runSession == sessionID
        if records is None:
            if self.checkConnection():
                # the run boxes drawn so far stay; their details are read again when the connection is back (showConnectionBack)
                shown = self.runCache.pop(sessionID, None)
                if current and not shown:
                    self.sessionGraph.showMessage(f"The session was not read: the connection to {self.lostConnection[0] or 'the database'} was lost. It is read when it is back (or click Retry).")
                return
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
        if current: self.sessionGraph.setRuns(records, self.scanColumn(sessionID), what=("runs", sessionID))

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
    def copyBuffer(self):
        """Copy the text in the right pane's buffer to the clipboard: what was printed (or the code), as plain text, without headings or plots."""
        text = self.paneText(self.paneStack.currentWidget())
        QApplication.clipboard().setText(text)
        self.copyBufferButton.setText("Copied" if text.strip() else "Nothing to copy")
        QTimer.singleShot(1500, self.copyBufferButton, lambda: self.copyBufferButton.setText("Copy buffer"))

    # =====================================================================
    @classmethod
    def paneText(cls, root):
        """The printed text on a page (its visible runPrint and runProblem labels), top to bottom; headings and other labels are left out.

        A widget with a "copyText" property holding a function gives its own
        text instead (code without line numbers, settings dialogs as print()
        shows them). A property, not an attribute: Qt can drop the Python
        object of a plain widget, and an attribute set on it with it.
        """
        def ownText(widget):
            own = widget.property("copyText")
            return own if callable(own) else None

        if ownText(root): return ownText(root)()
        if isinstance(root, QLabel): return cls.labelText(root)
        found = []

        def collect(widget):
            for child in widget.children():
                if not isinstance(child, QWidget) or child.isHidden(): continue
                if ownText(child): text = ownText(child)()
                elif isinstance(child, QLabel):
                    if child.objectName() not in ("runPrint", "runProblem") or child.property("copySkip"): continue
                    text = cls.labelText(child)
                else:
                    collect(child)
                    continue
                if text and text.strip():
                    where = child.mapTo(root, QPoint(0, 0))
                    found.append((where.y(), where.x(), text.strip("\n")))
        collect(root)
        return "\n\n".join(text for _, _, text in sorted(found, key=lambda item: item[:2]))

    # =====================================================================
    @staticmethod
    def printedText(settings):
        """What settings.print() prints, for copying."""
        from contextlib import redirect_stdout
        buffer = StringIO()
        try:
            with redirect_stdout(buffer): settings.print()
        except Exception as error:
            return f"(could not print the settings: {error})"
        return buffer.getvalue()

    # =====================================================================
    @staticmethod
    def labelText(label):
        """A label's text as plain text (rich text converted; ANSI codes removed)."""
        text = label.text()
        if label.textFormat() == Qt.RichText or (label.textFormat() == Qt.AutoText and text.lstrip().startswith("<")):
            document = QTextDocument()
            document.setHtml(text)
            text = document.toPlainText()
        return re.sub(r"\x1b\[[0-9;]*m", "", text)

    # =====================================================================
    def setPaneTitle(self, title, *, selector=None):
        """Title the right pane, with a view dropdown (the session's or the run's) beside it, or none."""
        self.paneTitle.setText(title)
        self.paneTitle.setVisible(bool(title))
        self.copyBufferButton.setVisible(bool(title))
        for dropdown in (self.sessionViewSelector, self.runViewSelector, self.scanViewSelector): dropdown.setVisible(dropdown is selector)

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
        return _pglTextSizes('<pre style="font-family: Menlo, Monaco, monospace; font-size: 12px; white-space: pre-wrap;">') + "".join(html) + "</pre>"

    # =====================================================================
    @staticmethod
    def viewKind(runIndex):
        """What a view's runIndex shows: "session" (None), "scan" (("scan", scanIndex)) or "run" (its index)."""
        return "session" if runIndex is None else "scan" if isinstance(runIndex, tuple) else "run"

    # =====================================================================
    @classmethod
    def viewTitle(cls, sessionID, runIndex):
        """The right pane's title for a session, run or scan (see viewKind)."""
        kind = cls.viewKind(runIndex)
        if kind == "session": return f"Session {sessionID}"
        return f"Session {sessionID} · scan {runIndex[1]}" if kind == "scan" else f"Session {sessionID} · run {runIndex}"

    # =====================================================================
    @staticmethod
    def withoutProgress(text):
        """Printed text without progress bars (pglProgress, tqdm): the pane shows only the finished printout."""
        bar = re.compile(r"^[\s█▏▎▍▌▋▊▉]*\d{1,3}% \[[^\]]*\]")
        lines = (line.rstrip("\r").split("\r")[-1] for line in text.split("\n"))
        return "\n".join(line for line in lines if not bar.match(line))

    # =====================================================================
    def viewSelector(self, runIndex):
        """The dropdown choosing how a session, run or scan is shown, for a view's runIndex or its kind (see viewKind)."""
        kind = runIndex if runIndex in ("session", "run", "scan") else self.viewKind(runIndex)
        return {"session": self.sessionViewSelector, "run": self.runViewSelector, "scan": self.scanViewSelector}[kind]

    # =====================================================================
    def showRun(self, runIndex):
        """Show the clicked run in the right pane, as the run view dropdown selects."""
        if not 0 <= runIndex < len(self.runCache.get(self.runSession) or []): return
        self.showView(self.runSession, runIndex)

    # =====================================================================
    def showScan(self, scanIndex):
        """Show the clicked MRI scan's parameters in the right pane, as the scan view dropdown selects."""
        state = self.scanCache.get(self.runSession)
        if state is None or not any(scan["scanIndex"] == scanIndex for scan in state.get("scans", [])): return
        self.showView(self.runSession, ("scan", scanIndex))

    # =====================================================================
    def openScans(self, scanIndices, sessionID=None):
        """Open MRI scans in the volume viewer (double-clicked, or from a session's menu), retrieving their files in the background:
        of sessionID, else the session whose runs are shown."""
        if sessionID is None: sessionID = self.runSession
        state = self.scanCache.get(sessionID) or {}
        records = {scan["scanIndex"]: scan for scan in state.get("scans", [])}
        scanIndices = [scanIndex for scanIndex in scanIndices if scanIndex in records]
        if not scanIndices: return
        names = [f"Scan {scanIndex}: {records[scanIndex]['name']}" for scanIndex in scanIndices]
        number = next(self.volumeRequestNumbers)
        what = f"MRI scan {scanIndices[0]}" if len(scanIndices) == 1 else f"{len(scanIndices)} MRI scans"
        progress = self.progressWindow(f"Opening {what} of session {sessionID} in the volume viewer…\nRetrieving and unpacking the images", "Volume viewer")
        progress.setProperty("baseText", progress.labelText())  # updateNetwork adds the download in progress below it
        progress.setProperty("openingText", f"Opening {what} of session {sessionID} in the volume viewer…")  # showVolumeScan adds the scan being retrieved
        progress.setProperty("scanCount", len(scanIndices))
        progress.canceled.connect(lambda: self.volumeRequests.pop(number, None))
        self.volumeRequests[number] = (progress, sessionID)
        progress.show()
        settingsName = self.databaseSelector.currentText() or None
        self.sessionWorkers.submit(sessionID, _pglSessionWorker.SHOW, partial(self.openScansJob, self.sessionGeneration, number, sessionID, scanIndices, names, settingsName))

    # =====================================================================
    def openScansJob(self, generation, number, sessionID, scanIndices, names, settingsName):
        """Worker: the session's scans; their files are then retrieved on a thread of their own (fetchVolumesJob), so the session's other jobs need not wait."""
        if number not in self.volumeRequests: return
        try:
            session = self.workerSession(generation, sessionID, settingsName)
            mri = session.mri
            if mri is None or not list(mri.scans): raise _pglSessionLoadFailed(f"Session {sessionID} has no MRI scans.")
        except _pglSessionLoadFailed as failure:
            self.volumesFetched.emit(number, None, str(failure))
            return
        Thread(target=self.fetchVolumesJob, args=(number, mri, scanIndices, names), name="pglVolumeFetch", daemon=True).start()

    # =====================================================================
    def fetchVolumesJob(self, number, mri, scanIndices, names):
        """Thread: each scan's acquisition, from the session cache (downloaded if needed, and unpacked while it downloads, so its frames read quickly)."""
        items = []
        try:
            for position, (scanIndex, name) in enumerate(zip(scanIndices, names), start=1):
                if number not in self.volumeRequests: return
                if len(scanIndices) > 1: self.volumeScanStarted.emit(number, position, name)
                try:
                    # the same as session.mri.display() opens (its current data, its other stages for the Data dropdown, name and transforms: pglMRI._viewerItem)
                    items.append(mri._viewerItem(scanIndex))
                except Exception as error:
                    self.volumesFetched.emit(number, None, f"Could not open MRI scan {scanIndex}: {pglMessages.formatError(error)}")
                    return
            # and the session's ROIs, as session.mri.display() offers them (pglMRI._viewerROIs)
            with pglMessages.collectWarnings(): rois = mri._viewerROIs()
            # and the canonical anatomy's surfaces (pglMRI._viewerSurfaces)
            with pglMessages.collectWarnings(): surfaces = mri._viewerSurfaces()
            # and the products' maps, each read when chosen (pglMRI._viewerOverlays)
            with pglMessages.collectWarnings(): overlays = mri._viewerOverlays()
            self.volumesFetched.emit(number, {"items": items, "rois": rois, "surfaces": surfaces, "overlays": overlays}, "")
        except RuntimeError:
            pass  # The viewer closed while the files were being retrieved.

    # =====================================================================
    @Slot(int, int, str)
    def showVolumeScan(self, number, position, name):
        """Say in a volume viewer request's progress dialog which of its scans is being retrieved."""
        request = self.volumeRequests.get(number)
        if request is None: return
        progress = request[0]
        base = f"{progress.property('openingText')}\n{name} ({position} of {progress.property('scanCount')})\nRetrieving and unpacking the images"
        progress.setProperty("baseText", base)
        progress.setLabelText(base)  # updateNetwork adds the download in progress below it at its next poll

    # =====================================================================
    @Slot(int, object, object)
    def showVolumes(self, number, items, problem):
        """Open the volume viewer on the retrieved scans (unless canceled meanwhile)."""
        request = self.volumeRequests.pop(number, None)
        if request is None: return
        progress, sessionID = request
        progress.close()
        if not problem:
            from .pglMRI import pglMRI
            try:
                # opened as session.mri.display() opens them (here, with Qt running, in this process)
                pglMRI._openViewerItems(items["items"], items["rois"], surfaces=items["surfaces"], overlays=items["overlays"], title=f"Session {sessionID}: " + ", ".join(item["name"] for item in items["items"]))
                return
            except Exception as error:
                problem = f"Could not read the scan images: {pglMessages.formatError(error)}"
        pglMessages.warning(problem)
        QMessageBox.warning(self, "Volume viewer", problem)

    # =====================================================================
    def showSession(self, sessionID):
        """Show the clicked session in the right pane, as the session view dropdown selects; a configured checkpoint (Configure in Apply
        pipeline…) in its History view, where its steps' settings are changed, the view chosen before coming back for the next session."""
        selector = self.sessionViewSelector
        record = next((record for record in self.sessionGraph.shownSessions or [] if record["sessionID"] == sessionID), None)
        configured = record is not None and self.sessionGraph.isConfigured(record)
        history = selector.findData("historyGraph")
        if configured and selector.currentData() != "historyGraph" and history >= 0:
            self.viewBeforeConfigured = selector.currentData()
            with QSignalBlocker(selector): selector.setCurrentIndex(history)
        elif not configured and self.viewBeforeConfigured is not None:
            before = selector.findData(self.viewBeforeConfigured)
            if selector.currentData() == "historyGraph" and before >= 0:
                with QSignalBlocker(selector): selector.setCurrentIndex(before)
            self.viewBeforeConfigured = None
        self.showView(sessionID, None)

    # =====================================================================
    def showActionRunSession(self, record):
        """A run's box clicked or double-clicked (or Show details in its menu): its details in the right pane (_pglActionRunView), titled e.g. "Running: GLM Single", kept up to date
        as the runs are read again (receiveActionRuns)."""
        # leaving the History view of a checkpoint whose steps waiting were changed here: save them first, or not (Cancel stays on it)
        if self.pendingEdits and not self.confirmLeavePending():
            self.returnToPendingEdits()
            return
        self.sessionGraph.scene().clearSelection()
        self.rightSplitter.showPane(minimumSize=620)
        # no session view is shown (the run's is not one: see actionRunPage)
        self.shownRun = None
        self.actionRunPage.setRecord(record)
        self.showActionRunTitle()
        self.paneStack.setCurrentWidget(self.actionRunPage)

    # =====================================================================
    def showActionRunTitle(self):
        """Title the right pane for the run shown there: e.g. "Running: GLM Single", as much of the name as fits."""
        record = self.actionRunPage.record
        if record is not None: self.setPaneTitle(_pglActionRunView.title(record, self.paneTitle.font(), max(200, self.paneStack.width() - 140)))

    # =====================================================================
    def showView(self, sessionID, runIndex):
        """Show a session (runIndex None), one of its runs, or one of its MRI scans (("scan", scanIndex)) in the right pane, as its dropdown selects.

        Summary reads only the database, on its own thread, so it is not held
        up by a session that is loading; the session then loads in the
        background, so print() or display() (or a double-click) is quicker.
        print() and display() load the session. A scan's summary uses the
        summary already read for the scans column.
        """
        mode = self.viewSelector(runIndex).currentData()
        # a run: the view last chosen if it has it, else its Summary; its dropdown lists only the views it has
        if self.viewKind(runIndex) == "run": mode = self.runViewFor(sessionID, runIndex)
        # leaving the History view of a checkpoint whose steps waiting were changed here: save them first, or not (Cancel stays on it)
        if self.pendingEdits and (sessionID, runIndex, mode) != (next(iter(self.pendingEdits)), None, "historyGraph") and not self.confirmLeavePending():
            self.returnToPendingEdits()
            return
        self.rightSplitter.showPane(minimumSize=620)
        key = self.shownRun = (sessionID, runIndex, mode)
        deleted = self.deletedRecord(sessionID) if runIndex is None else None
        if deleted is not None:
            self.showPaneMessage(f"Session {sessionID} is deleted. {_pglCheckpointBox.deletionText(deleted)}.\n\nDouble-click it to undelete it.", f"Session {sessionID}")
            return
        if mode == "cache":
            self.showCache(sessionID, runIndex)
            return
        if mode == "storage":
            self.showStorage(sessionID, runIndex)
            return
        if mode == "historyGraph":
            self.showHistory(sessionID)
            return
        if runIndex is None:
            self.updateSessionViews(sessionID)
            problem = self.sessionViewProblem(sessionID, mode)
            if problem:
                self.showPaneMessage(problem, self.viewTitle(sessionID, None), selector=self.sessionViewSelector)
                return
            # the scan/run match views wait for the quick check of whether there are any, rather than loading the session for nothing
            if mode in ("matches", "mapping") and sessionID in self.readingScanMatches:
                self.showPaneMessage("Checking for scan/run matches…", self.viewTitle(sessionID, None), selector=self.sessionViewSelector)
                return
        view = self.runViews.get(key)
        if view is not None:
            self.displayView(key, view)
            return
        what = {"summary": "summary", "settings": "settings", "code": "task code", "stimuli": "stimuli", "calibrations": "calibrations", "recording": "recording", "eye": "eye tracking"}.get(mode, f"{mode}()")
        self.showPaneMessage(f"Loading {self.viewKind(runIndex)} {what}…", self.viewTitle(sessionID, runIndex), selector=self.viewSelector(runIndex))
        # no wait cursor: on macOS, Qt 6.11 crashes (segfault in QImage::toCGImage) setting Qt.WaitCursor as an override cursor
        settingsName = self.databaseSelector.currentText() or None
        if mode == "summary":
            scan = None
            if self.viewKind(runIndex) == "scan":
                # the summary read for the scans column, with times in the runs' time zone as the scan boxes show them
                zone = next((record["startDateTime"].tzinfo for record in self.runCache.get(sessionID, []) if record["startDateTime"] is not None), None)
                scan = ((self.scanCache.get(sessionID) or {}).get("summaries", {}).get(runIndex[1]), zone)
            Thread(target=self.makeSummaryViewJob, args=(self.sessionGeneration, key, self.connectedPostgres, scan), name="pglDatabaseSummary", daemon=True).start()
            # load the session ahead only if it is still shown a moment later, not for each session clicked past
            QTimer.singleShot(self.PRELOAD_DELAY_MS, partial(self.preloadIfShown, self.sessionGeneration, sessionID, settingsName))
        else:
            self.sessionWorkers.submit(sessionID, _pglSessionWorker.SHOW, partial(self.makeViewJob, self.sessionGeneration, key, settingsName, self.connectedPostgres))

    # =====================================================================
    def showHistory(self, sessionID):
        """The History view: the session's actions in the order they ran, with the products each made (reading its history the first time)."""
        self.setPaneTitle(self.viewTitle(sessionID, None), selector=self.sessionViewSelector)
        self.paneStack.setCurrentWidget(self.historyPage)
        if self.historyShown != sessionID:
            self.historyShown, self.historyTarget = sessionID, None
            # the details pane stays where it was left (open or collapsed): showing another session does not move it
            self.historyOutput.setWidget(self.viewPage({"figures": [], "problem": "", "printed": "Click an action or a product for its details, with buttons that show its figures. Double-click one to show its details with all its figures. Notebooks open in your browser."}))
        if self.historyData.get(sessionID) is not None:
            self.drawHistory(sessionID)
            # back to what was shown below it: an output made while away is shown; one abandoned on leaving is made again
            target = self.historyTarget
            if target is not None and target[0] != "details":
                if (sessionID, target) in self.historyOutputs or self.historyAbandoned.get(sessionID) == target: self.showHistoryOutput(target)
            return
        self.historyGraph.showMessage("Loading the history…")
        settingsName = self.databaseSelector.currentText() or None
        self.sessionWorkers.submit(sessionID, _pglSessionWorker.SHOW, partial(self.makeHistoryJob, self.sessionGeneration, sessionID, settingsName))

    # =====================================================================
    def makeHistoryJob(self, generation, sessionID, settingsName):
        """Worker: the session's history for the History view (loading the session if needed)."""
        if generation != self.sessionGeneration or self.shownRun != (sessionID, None, "historyGraph"): return
        try:
            session = self.workerSession(generation, sessionID, settingsName)
            entries = self.historyEntries(session)
            # the steps waiting, to change them here: without them (e.g. their read failed) the history still shows, not changeable
            try: steps = self.pendingStepsOf(session, sessionID)
            except Exception: steps = None
            result = (entries, "", steps)
        except _pglSessionLoadFailed as failure:
            result = (None, str(failure), None)
        except Exception as error:
            result = (None, f"Could not read the history of session {sessionID}: {pglMessages.formatError(error)}", None)
        try:
            self.historyRead.emit(generation, sessionID, result)
        except RuntimeError:
            pass  # The viewer closed meanwhile.

    # =====================================================================
    def pendingStepsOf(self, session, sessionID):
        """Worker: the actions waiting to run on a loaded checkpoint, for changing them in the History view: {session, queue (a copy of
        its queue), start (its first step not run), hash (of them as the database has them now: pglDatabase._pendingHash)}, or None."""
        from .pglPipeline import pglPipeline
        pending = session._pendingActions() if hasattr(session, "_pendingActions") else None
        postgres = self.connectedPostgres
        if pending is None or postgres is None: return None
        queue, first = pending
        checkpoint = pglDatabase._readPendingCheckpoint(postgres, sessionID)
        if checkpoint is None or checkpoint["pending"] is None: return None
        copy = pglPipeline.fromJSON(queue.toJSON(strict=True))
        return {"session": session, "queue": copy, "start": first, "hash": checkpoint["pendingHash"]}

    # =====================================================================
    @staticmethod
    def historyPrinted(call):
        """What call() prints."""
        output = StringIO()
        try:
            with _pglThreadOutput.capture(output): call()
        except Exception as error:
            output.write(f"\n{pglMessages.formatError(error)}")
        return output.getvalue()

    # =====================================================================
    @staticmethod
    def historyTooltip(printout):
        """A printout, without colors or header lines, as a tooltip (at most 45 lines)."""
        lines = [line for line in re.sub(r"\x1b\[[0-9;]*m", "", printout).strip("\n").splitlines() if not line.startswith("====")]
        if len(lines) > 45: lines = lines[:45] + ["…"]
        return _pglTextSizes("<pre style='font-size: 11px;'>") + escape("\n".join(lines)) + "</pre>"

    # =====================================================================
    @classmethod
    def pendingEntries(cls, session, queue, first):
        """What the History view draws for each action waiting to run (queue: a pglPipeline whose steps from first have not run)."""
        from .pglPipeline import pglActionCollection, pglPipeline
        entries = []
        source = f" of pipeline {queue.name!r}" if queue.name != "Configured actions" else ""
        for step in range(first, len(queue.actions)):
            action = queue.actions[step]
            settings = {name: getattr(action, name) for name in pglPipeline._configurationNames(action)}
            heading = f"Step {step + 1} of {len(queue.actions)}{source}: {action.name} (waiting to run)"
            printout = cls.historyPrinted(lambda settings=settings, heading=heading: (pglMessages.print(heading), pglMessages.print("Settings:"), session._printSettingsSummary(settings)))
            entries.append({"pending": True, "index": step, "name": action.name, "heading": heading, "detail": "Waiting to run", "printout": printout,
                            "color": pglActionCollection._colorOf(type(action).__module__, type(action).__qualname__),
                            "tooltip": cls.historyTooltip(printout) + "Click for these details; double-click to change its settings; right-click to remove it. "
                                       "Run… above them (or in the checkpoint's menu) runs them."})
        return entries

    # =====================================================================
    @classmethod
    def historyEntries(cls, session):
        """Worker: what the History view draws for each action of session.actionHistory, from its recorded metadata (no payloads).

        Returns a list of dict: index, name, succeeded, status, runAt
        (datetime or None), duration (seconds or None), facts (what is
        recorded about it: pglActionHistory.describe), actionCode and
        actionSettings (to show its parameters in its dialog), settingsPrinted
        (them printed, if not), tooltip, logs (number of saved logs) and
        products (for each: productID, name, label, kind, committed, notebook,
        detail (the line its box shows), facts, images ((role, title) of its
        figures), special (it has a display of its own: a plot), tooltip).
        """
        from copy import deepcopy
        from datetime import datetime
        from .pglPipeline import pglActionCollection, pglDerivedProduct
        printed = cls.historyPrinted
        def rows(facts): return "\n".join(f"{label}: {value}" for label, value in facts)

        entries = []
        for index, entry in enumerate(session.actionHistory):
            try: runAt = datetime.fromisoformat(entry.runDateTime) if entry.runDateTime else None
            except ValueError: runAt = None
            status = getattr(entry.actionStatus, "name", str(entry.actionStatus))
            # counted from history, without reading the file the external commands' log records may be in
            logs = sum(counts["count"] for counts in entry._logTally().values()) if hasattr(entry, "_logTally") else 0
            products = []
            for record in entry.actionProducts:
                committed = record.get("recordStatus") == "committed"
                name, kind = record.get("name") or "(unnamed)", record.get("kind") or "unspecified"
                product = None
                if committed:
                    with _pglThreadOutput.capture(StringIO()): product = session.getProduct(productID=record["productID"])
                # what it holds, from what was saved (pglDerivedProduct.describeRecord)
                # what it holds: from what was saved, and what its session adds (its inputs, its scans, how to get it: pglDerivedProduct.describe)
                described = None
                if product is not None:
                    try:
                        with pglMessages.collectWarnings(): described = product.describe()
                    except Exception:
                        described = None
                if described is None: described = pglDerivedProduct.describeRecord(record, getattr(session, "derivedFiles", None))
                notebook = kind == "notebook"
                # a display of its own (a plot, not its saved figures): see pglAction.displayProduct
                special = kind in ("rigidMotion", "runAlignment") or kind in pglDerivedProduct._displayAdapters
                # outside viewers it opens in (e.g. Freeview), as product.openIn opens them
                viewers = []
                if product is not None:
                    with pglMessages.collectWarnings(): viewers = product.viewers()
                shown = product is not None and (notebook or special or bool(described["images"]) or bool(described.get("movies")))
                what = "Click for its details and figures; double-click to open it in your browser" if notebook else "Click for its details and figures; double-click to show them all" if shown else "Click for its details"
                products.append({"productID": record.get("productID") or "", "name": name, "label": described["label"], "kind": kind, "committed": product is not None, "notebook": notebook,
                                 "detail": " · ".join(described["contents"]) or kind, "facts": described["facts"], "images": described["images"] if product is not None else [],
                                 "movies": described.get("movies", []) if product is not None else [],
                                 "special": special and product is not None, "displayable": shown, "viewers": viewers,
                                 "madeFrom": described.get("madeFrom", []), "scans": described.get("scans", []), "use": described.get("use", []),
                                 "tooltip": _pglTextSizes(f"<b>{escape(described['label'])}</b><pre style='font-size: 11px;'>{escape(rows(described['facts']))}</pre>{what}")})
            facts = entry.describe(session=session)
            code = entry.actionCode or {}
            entries.append({"index": index, "name": entry.actionName or "(unnamed action)", "succeeded": status == "SUCCESS", "status": status,
                            "color": pglActionCollection._colorOf(code.get("module"), code.get("qualname")),
                            "runAt": runAt, "duration": entry.runDuration if status == "SUCCESS" or entry.runDuration else None, "facts": facts,
                            "actionCode": deepcopy(entry.actionCode), "actionSettings": deepcopy(entry.actionSettings),
                            "settingsPrinted": printed(lambda: session._printSettingsSummary(entry.actionSettings, emptyText="(No saved parameters)")),
                            "tooltip": _pglTextSizes(f"<b>#{index} {escape(entry.actionName or '')}</b><pre style='font-size: 11px;'>{escape(rows(facts))}</pre>Click for its details, parameters and products; double-click to show them with its products' figures"),
                            "logs": logs, "products": products})

        # actions waiting to run (a checkpoint saved part way, e.g. a pipeline run that failed or was cancelled), after those that ran
        pending = session._pendingActions()
        if pending is not None: entries += cls.pendingEntries(session, *pending)
        return entries

    # =====================================================================
    @Slot(int, object, object)
    def receiveHistory(self, generation, sessionID, result):
        """A session's history is read: draw it if the History view still shows that session."""
        if generation != self.sessionGeneration: return
        entries, problem, steps = result
        key = (sessionID, None, "historyGraph")
        if entries is None and self.keepShownView(key, problem): return
        if entries is not None:
            self.historyData[sessionID] = entries
            # the steps waiting, as saved (changes made here, not saved yet, stay on top of them)
            if steps is not None: self.pendingSteps[sessionID] = steps
            else: self.pendingSteps.pop(sessionID, None)
        if self.shownRun != key: return
        if entries is None: self.historyGraph.showMessage(problem)
        else: self.drawHistory(sessionID)

    # =====================================================================
    def showHistoryDetails(self, key):
        """Show below the history the details of a clicked action or product (historyActionBlocks, historyProductBlocks), with buttons
        that show its products' figures (showHistoryOutput); clicked logs (("logs", index)) show the logs themselves."""
        if key[0] == "logs":
            self.showHistoryOutput(key)
            return
        entries = self.historyEntriesShown(self.historyShown) or []
        if key[0] == "code":
            # an action's code as it ran: back to its details, a button to copy it, then the code
            entry = next((entry for entry in entries if not entry.get("pending") and entry["index"] == key[1]), None)
            source = ((entry or {}).get("actionCode") or {}).get("source")
            if not isinstance(source, str): return
            self.historyTarget = ("details", key)
            self.historyPage.showPane(minimumSize=160)
            code = entry["actionCode"]
            blocks = [{"type": "buttons", "rows": [("◀  Action details", "", "", "Back to the action's details", ("details", "action", key[1])),
                                                    ("Copy code", "", "", "Copy the code to the clipboard", ("copy", source))], "columns": 2},
                      {"type": "facts", "rows": [("Code", f"{code.get('module')}.{code.get('qualname')}" + (f", version {code['version']}" if code.get("version") else "")),
                                                 ("Recorded", "when it ran, as inspect.getsource read it" if code.get("captureMethod") == "inspect.getsource" else "when it ran")]},
                      {"type": "code", "source": source}]
            self.historyOutput.setWidget(self.viewPage({"heading": f"#{key[1]} {entry['name']}: code", "blocks": blocks}))
            return
        # an action waiting to run (("pending", step)) is numbered by its step, not by its place in history
        entry = next((entry for entry in entries if bool(entry.get("pending")) == (key[0] == "pending") and entry["index"] == key[1]), None)
        if entry is None: return
        # a display still on its way (a double-click) then no longer replaces these details
        self.historyTarget = ("details", key)
        self.historyPage.showPane(minimumSize=160)
        if key[0] == "pending":
            self.historyOutput.setWidget(self.viewPage({"heading": entry["heading"], "figures": [], "problem": "", "printed": entry["printout"]}))
            return
        if key[0] == "product":
            product = next((product for product in entry["products"] if product["productID"] == key[2]), None)
            if product is None: return
            view = {"heading": product["label"], "blocks": self.historyProductBlocks(entry, product, buttons=True)}
        else:
            view = {"heading": f"#{entry['index']} {entry['name']}", "blocks": self.historyActionBlocks(self.historyShown, entry)}
        self.historyOutput.setWidget(self.viewPage(view))

    # =====================================================================
    def historyActionBlocks(self, sessionID, entry, *, figures=None):
        """An action's details as blocks (see historyBlocks): what is recorded about it, its parameters (in its dialog), then its products,
        each a button that shows it (or, figures given {productID: blocks}, each product's figures under its heading), and its logs."""
        blocks = []
        # its code, as recorded when it ran (actionCode): a button that shows it (showHistoryDetails(("code", index)))
        code = entry.get("actionCode") or {}
        if isinstance(code.get("source"), str) and code["source"].strip():
            blocks.append({"type": "buttons", "rows": [("Show code", "", f"{code.get('module')}.{code.get('qualname')}, as it ran", "Show the action's code as it was when it ran, to read or copy",
                                                        ("details", "code", entry["index"]))]})
        blocks += [{"type": "header", "text": "Action"}, {"type": "facts", "rows": entry["facts"]},
                   {"type": "header", "text": "Parameters"}, {"type": "settings", "make": partial(self.historySettingsWidget, sessionID, entry["index"])}]
        if entry["products"]:
            blocks.append({"type": "header", "text": "Products"})
            if figures is None:
                # each a button to its details, with a button for each of its figures (("details", ...): showHistoryDetails), so nothing is
                # fetched until a figure is asked for (double-clicking the action shows them all); one no longer here, its name
                blocks.append({"type": "buttons", "rows": [(product["label"] if product["committed"] else None, product["label"], product["detail"], product["tooltip"],
                                                            ("details", "product", entry["index"], product["productID"]))
                                                           for product in entry["products"]]})
            else:
                for product in entry["products"]:
                    blocks.append({"type": "subheader", "text": product["label"], "detail": product["detail"]})
                    blocks.extend(figures.get(product["productID"], []))
        if entry["logs"]:
            blocks.append({"type": "header", "text": "Logs"})
            blocks.append({"type": "buttons", "rows": [("Show logs", "Logs", f"{entry['logs']} saved: its output, and that of the commands it ran", "Show the end of each log", ("logs", entry["index"]))]})
        return blocks

    # =====================================================================
    def historyProductBlocks(self, entry, product, *, buttons=False):
        """A product's details as blocks: what made it and what is recorded about it; buttons: then a button for each of its figures (and its
        own display, a plot, or a notebook to open), each shown with these details above it (showHistoryOutput)."""
        made = [("Made by", f"#{entry['index']} {entry['name']}" + (f", {entry['runAt'].astimezone().strftime('%b %d, %Y at %H:%M')}" if entry.get("runAt") else ""))]
        blocks = [{"type": "header", "text": "Product"}, {"type": "facts", "rows": made + product["facts"]}]
        # what it was made from, the scans it concerns and how to get it in code (pglDerivedProduct.describe)
        if product.get("madeFrom"): blocks += [{"type": "header", "text": "Made from"}, {"type": "facts", "rows": product["madeFrom"]}]
        if product.get("scans"):
            blocks.append({"type": "header", "text": "Scans"})
            for title, facts in product["scans"]: blocks += [{"type": "subheader", "text": title}] + ([{"type": "facts", "rows": facts}] if facts else [])
        if product.get("use"): blocks += [{"type": "header", "text": "In code"}, {"type": "facts", "rows": product["use"], "code": True}]
        # outside viewers it opens in (product.viewers, opened as product.openIn opens them)
        if buttons and product.get("viewers"):
            rows = [(f"Open in {viewer}", viewer, "Retrieves its files and opens them there", f"Open {product['label']} in {viewer}", ("openIn", entry["index"], product["productID"], viewer)) for viewer in product["viewers"]]
            blocks += [{"type": "header", "text": "Open in"}, {"type": "buttons", "rows": rows, "columns": 1}]
        if not buttons or not product["displayable"]: return blocks
        target = ("product", entry["index"], product["productID"])
        rows = []
        if product["notebook"]: rows.append(("Open in browser", "Notebook", "Opens the notebook as it was saved", "Open the saved notebook in your browser", target))
        if product["special"]: rows.append(("Plot", "Plot", "Its plot, drawn from what was saved", "Draw its plot", target))
        images = product["images"]
        if len(images) > 1 and not product["special"]: rows.append(("Show all", "All figures", f"{len(images)} figures, one below the other", "Show every figure", target))
        rows += [(title, title, "", f"Show {role}", target + (role,)) for role, title in images]
        if rows or not product.get("movies"): blocks += [{"type": "header", "text": "Figures" if images else "Display"}, {"type": "buttons", "rows": rows, "columns": 3 if len(images) > 6 else 1}]
        # its movies (e.g. a stimulus movie of each run): each played in place
        movies = product.get("movies") or []
        if movies: blocks += [{"type": "header", "text": "Movies"}, {"type": "buttons", "rows": [(title, title, "", f"Play {title} here", target + (role,)) for role, title in movies], "columns": 3 if len(movies) > 6 else 1}]
        return blocks

    # =====================================================================
    @staticmethod
    def historyMovieRole(product, target):
        """The movie a History target plays (product: as historyEntries describes it): the one it names, or for the product itself
        the first of a product holding movies and no figures; else None."""
        movies = [role for role, _ in product.get("movies") or []]
        if not movies or target[0] != "product": return None
        if len(target) > 3: return target[3] if target[3] in movies else None
        return movies[0] if not product.get("images") else None

    # =====================================================================
    @staticmethod
    def historyMovieBlocks(product, role, title=None):
        """Worker: blocks playing a product's movie (role) in place: the movie and, for a stimulus movie, its run's timeline
        (pglActions.makeStimulusMovie), which says what each frame shows; the files are fetched into the cache. Extracted movie frames
        (pglActions.extractMovieFrames: its matrix, role "frames") are shown frame by frame (productShownMovieBlocks)."""
        if product.kind == "movieFrames": return pglDatabaseViewer.productShownMovieBlocks(product, title)
        record = next((item for item in product.metadata.get("runs") or [] if item.get("movieRole") == role), None)
        if record is None or not record.get("timelineRole"): raise ValueError(f"{role} has no timeline saved with it, so it cannot be played here.")
        path = product.getFile(role=role)
        timelinePath = product.getFile(role=record["timelineRole"])
        if path is None or timelinePath is None: raise ValueError(f"The movie {role} or its timeline could not be retrieved.")
        timeline = json.loads(Path(timelinePath).read_text())
        title = title or role
        facts = [("Movie", f"{record['widthPixels']}×{record['heightPixels']} at {record['fps']:g} fps, {record['durationSeconds']:.1f} s ({record['frameCount']:,} frames)"),
                 ("Display", f"{record['displayWidthPixels']}×{record['displayHeightPixels']}" + (f" at {record['refreshRate']:g} Hz" if record.get("refreshRate") else "")),
                 *((f"Task {task['taskName']}", f"{task['nTrials']} trials, {task['nSegments']} segments") for task in record.get("tasks") or [])]
        return [{"type": "header", "text": title}, {"type": "facts", "rows": facts}, {"type": "movie", "path": str(path), "timeline": timeline, "title": title}]

    # =====================================================================
    @staticmethod
    def shownMovieRows(table):
        """Worker: the rows of a table of movie frames shown (run.getMovieShowings, or an extractMovieFrames matrix's frame coordinates)
        as plain dicts for _pglShownMoviePlayer, with missing values None (the matrix's -1 whole numbers and empty text)."""
        import pandas as pd
        whole = ("trialNum", "segmentNum", "stimulusNum", "refreshes", "frameCount", "movieFrame", "displayFrames", "showing", "runIndex", "frameWidthPixels", "frameHeightPixels")
        rows = []
        for record in table.to_dict("records"):
            row = {}
            for name, value in record.items():
                if value is pd.NA or (isinstance(value, float) and value != value) or value == "" or (name in whole and isinstance(value, (int, float)) and value == -1): value = None
                elif hasattr(value, "item"): value = value.item()
                row[name] = value
            rows.append(row)
        return rows

    # =====================================================================
    @classmethod
    def runShownMovieBlocks(cls, run, runIndex):
        """Worker: blocks showing the movies a run showed, frame by frame (_pglShownMoviePlayer), from its recording
        (run.getMovieShowings) and the movies saved with it (run.getMovieFile, fetched into the cache); [] if it showed none."""
        table = run.getMovieShowings()
        if table is None or not len(table): return []
        files, missing = {}, []
        for movieFile, rows in table.groupby("movieFile", sort=False):
            first = rows.iloc[0]
            path = run.getMovieFile(first)
            if path is None or any(first[name] is None or first[name] != first[name] for name in ("widthPixels", "heightPixels", "fps")):
                missing.append(str(first["movieName"]))
                continue
            frameCount = first["frameCount"] if first["frameCount"] == first["frameCount"] and first["frameCount"] is not None else int(rows["movieFrame"].max()) + 1
            files[(None, movieFile)] = (str(path), int(first["widthPixels"]), int(first["heightPixels"]), float(first["fps"]), int(frameCount))
        rows = cls.shownMovieRows(table)
        for row in rows: row["runIndex"] = None
        nTrials = len({row["trialNum"] for row in rows if row["trialNum"] is not None})
        movies = table["movieFile"].nunique()
        facts = [("Frames shown", f"{len(rows):,}, from {table['showing'].nunique()} showings of {movies} movie{'s' if movies != 1 else ''}, in {nTrials} trial{'s' if nTrials != 1 else ''}" + (f" of {rows[0]['taskName']}" if rows[0].get("taskName") else "")),
                 ("Times", "from the start of the trial and segment, of the experiment (its first task, with the display delay), and on the experiment's clock (getSecs)")]
        if missing: facts.append(("Not shown here", f"{', '.join(missing)}: not saved with the run, nor on this computer"))
        return [{"type": "header", "text": f"Movies of run {runIndex}"}, {"type": "facts", "rows": facts}, {"type": "shownMovies", "rows": rows, "files": files}]

    # =====================================================================
    @classmethod
    def productShownMovieBlocks(cls, product, title=None):
        """Worker: blocks showing an extractMovieFrames product's frames one by one (_pglShownMoviePlayer), read from its matrix."""
        import numpy as np
        import pandas as pd
        matrix = product.getMatrix("frames")
        if matrix is None: raise ValueError("Its matrix of frames could not be read (see the warning).")
        data = matrix.requireData()
        table = pd.DataFrame({name: np.asarray(coordinate.values) for name, coordinate in data.coords.items() if coordinate.dims == ("frame",) and name != "frame"})
        metadata = product.metadata
        facts = [("Frames", f"{data.sizes['frame']:,}, {metadata.get('frameWidthPixels')}×{metadata.get('frameHeightPixels')} pixels (RGB), resampled by {metadata.get('resample')}"),
                 *((f"Run {item['runIndex']}", f"{item['nFrames']:,} frames from {item['nShowings']} showings in {item['nTrials']} trials" + (f" of {item['taskName']}" if item.get("taskName") else "")) for item in metadata.get("runs") or [])]
        return [{"type": "header", "text": title or product.label}, {"type": "facts", "rows": facts}, {"type": "shownMovies", "rows": cls.shownMovieRows(table), "matrix": data}]

    # =====================================================================
    @staticmethod
    def runProducts(session, runIndex, kind):
        """The session's current committed products of kind (e.g. "stimulusMovie") that cover a run, newest first: [(product, its record for the run)]."""
        from .pglPipeline import pglActionStatus
        found, names = [], set()
        for entry in reversed(session.actionHistory or []):
            if entry.actionStatus != pglActionStatus.SUCCESS: continue
            for record in entry.actionProducts:
                if record.get("kind") != kind or record.get("recordStatus") != "committed" or record.get("name") in names: continue
                names.add(record.get("name"))
                runRecord = next((item for item in (record.get("metadata") or {}).get("runs") or [] if isinstance(item, dict) and item.get("runIndex") == runIndex), None)
                if runRecord is None: continue
                with pglMessages.collectWarnings(): product = session.getProduct(productID=record["productID"])
                if product is not None: found.append((product, runRecord))
        return found

    # =====================================================================
    @classmethod
    def runRecordingBlocks(cls, session, runIndex, *, full):
        """Worker: what a run's recording (recording.h5) holds, as blocks: its frame times, display commands and movies, with buttons
        to the views that show more (Recording, Movies). full (the Recording view) reads the file if what it
        holds was not kept with the run (runs saved before it was), and lists the movies; else (the end of the Summary) it is not read,
        and what is not known is left out."""
        def plural(count, word): return f"{count:,} {word}{'' if count == 1 else 's'}"
        run = session.runs[runIndex]
        summary = run.recordingSummary(read=full)
        blocks = [{"type": "header", "text": "Recording"}]
        if summary is None: return blocks + [{"type": "facts", "rows": [("Recording", "None saved with this run (recording.h5)")]}]
        facts = [("File", "recording.h5" + (f", {summary['sizeBytes'] / 1024**2:.1f} MB" if summary.get("sizeBytes") else "") + (f" ({summary['saveStatus']})" if summary.get("saveStatus") not in (None, "complete") else ""))]
        known = summary["contentsKnown"]
        # the Recording view reads the file when the run does not say what it holds: not known then means it was not found
        if full and not known: facts[0] = ("File", facts[0][1] + ": not found with this run")
        # late: shown later than macOS planned when the frame was drawn, so gaps a task planned (drawing only when something changes) are not counted
        def lateText(count, longest): return "none later than planned" if count == 0 else f"{count:,} later than planned (longest {longest:.1f} ms late)"
        times = summary.get("frameTimes") or {}
        movies = summary.get("movies") or {}
        if times:
            text = f"{plural(times['frames'], 'frame')} drawn"
            if times.get("measured") is False: text += " (predicted times only: not measured)"
            elif times.get("lateFrames") is not None: text += "; " + lateText(times["lateFrames"], times["longestLateMs"])
            if times.get("noTimeReported"): text += f"; no presentation time reported for {times['noTimeReported']:,}"
            facts.append(("Frame times", text))
        if movies.get("playbackMovieFrames"):
            text = f"{plural(movies['playbackFrames'], 'frame')} drawn by the renderer while movies played, {movies['playbackMovieFrames']:,} with a new movie frame"
            if movies.get("lateMovieFrames") is not None: text += "; of those, " + lateText(movies["lateMovieFrames"], movies["longestLateMovieMs"])
            facts.append(("Movie frame times", text))
        commands = summary.get("displayCommands")
        if known: facts.append(("Display commands", f"{plural(commands['commands'], 'command')} over {plural(commands['frames'], 'frame')} ({commands['commandsPerFrame']:.1f} per frame): the display can be replayed (makeStimulusMovie)" if commands else "Not recorded (recordDisplayCommands was off), so the display cannot be replayed"))
        files = movies.get("files") or []
        if known: facts.append(("Movies", "None shown" if not (movies.get("playbacks") or movies.get("draws")) else ", ".join(part for part in (plural(movies["playbacks"], "playback") if movies.get("playbacks") else "", f"{plural(movies['draws'], 'movie')} drawn by tasks" if movies.get("draws") else "") if part) + f", from {plural(len(files), 'file')}"))
        stimulusMovies = cls.runProducts(session, runIndex, "stimulusMovie")
        frameProducts = cls.runProducts(session, runIndex, "movieFrames")
        if stimulusMovies: facts.append(("Stimulus movie", ", ".join(f"{product.label} ({product.name}): {record['widthPixels']}×{record['heightPixels']} at {record['fps']:g} fps; played in the History view" for product, record in stimulusMovies)))
        if frameProducts: facts.append(("Frames extracted", ", ".join(f"{product.label} ({product.name}): {record['nFrames']:,} frames; shown in the History view" for product, record in frameProducts)))
        blocks.append({"type": "facts", "rows": facts})
        if full and (times or movies.get("playbacks")):
            # the timeline reads the file's frame times: if that fails, the facts are still shown
            try: timeline, problem = cls.runFrameTimelineBlock(run), None
            except Exception as error: timeline, problem = None, f"Could not draw the frame timeline: {pglMessages.formatError(error)}"
            if timeline is not None: blocks += [{"type": "subheader", "text": "Frame timeline", "detail": "hover for details"}, timeline]
            if problem: blocks.append({"type": "problem", "text": problem})
        if full and files:
            rows = [(Path(str(item.get("filename") or "")).name or "(unnamed)", f"{item.get('widthPixels')}×{item.get('heightPixels')}" + (f", {item['fps']:g} fps" if item.get("fps") else "") + (f", {item['durationSeconds']:.2f} s" if item.get("durationSeconds") else "") + (f"; shown {plural(item['times'], 'time')}" if item.get("times") else "")) for item in files]
            blocks += [{"type": "subheader", "text": "Movie files", "detail": "as played"}, {"type": "facts", "rows": rows}]
        buttons = [] if full else [("Recording", "Recording", "What the recording holds: frame times, display commands and the movies shown", "Show the Recording view", ("runView", "recording"))]
        if (not known and not full) or files: buttons.append(("Movies", "Movies", "Frame by frame, by trial and movie, with when each frame was shown and for how long", "Show the movies in the Stimuli view", ("runView", "stimuli")))
        if buttons: blocks.append({"type": "buttons", "rows": buttons})
        return blocks

    # =====================================================================
    @staticmethod
    def runFrameTimelineBlock(run):
        """Worker: a run's frames over time (run.getFrameTimeline), as a block for _pglFrameTimeline; None if it has no frame times."""
        timeline = run.getFrameTimeline()
        return None if timeline is None else {"type": "frameTimeline", **timeline}

    # =====================================================================
    LOG_LINES = 200  # the end of each log the History view shows (session.getLogs(tail=))

    @classmethod
    def historyLogBlocks(cls, logs):
        """An action's logs (session.getLogs) as blocks: how many there are, then its console output and each command it ran, with its
        command line and the end of each log that has something in it (empty ones are named, not shown)."""
        def size(value): return f"{value:,} bytes" if type(value) is int else "size not recorded"
        if not logs: return [{"type": "header", "text": "Logs"}, {"type": "text", "text": "This action saved no logs."}]
        commands = {}
        for log in logs: commands.setdefault(log["invocationID"] if log["source"] != "console" else "console", []).append(log)
        total = sum(log["sizeBytes"] or 0 for log in logs)
        empty = [log for log in logs if log["lines"] == 0]
        facts = [("Logs", f"{len(logs)} ({size(total)}): its console output and that of {len(commands) - ('console' in commands)} commands"),
                 ("Shown", f"the last {cls.LOG_LINES} lines of each"), ("In code", "session.getLogs(index), or session.history(index, showLogs=True)")]
        if empty: facts.insert(1, ("Empty", f"{len(empty)}, named below without contents"))
        blocks = [{"type": "header", "text": "Logs"}, {"type": "facts", "rows": facts}]
        for key, group in commands.items():
            first = group[0]
            status = {"success": "succeeded", "failed": "failed"}.get(first["status"], first["status"] or "")
            blocks.append({"type": "header", "text": "Console output" if key == "console" else first["source"] + (f" — {status}" if status else "")})
            if first["command"]: blocks.append({"type": "facts", "rows": [("Command", first["command"])], "code": True})
            for log in group:
                if log["problem"]:
                    blocks += [{"type": "subheader", "text": log["stream"], "detail": f"{size(log['sizeBytes'])}: can't be shown ({log['problem']})"}]
                elif log["lines"] == 0:
                    blocks += [{"type": "subheader", "text": log["stream"], "detail": "empty"}]
                else:
                    shown = f"last {cls.LOG_LINES} of {log['lines']:,} lines" if log["lines"] > cls.LOG_LINES else f"{log['lines']:,} line{'s' if log['lines'] != 1 else ''}"
                    blocks += [{"type": "subheader", "text": log["stream"], "detail": f"{size(log['sizeBytes'])}, {shown}"}, {"type": "text", "text": log["text"]}]
        return blocks

    # =====================================================================
    def historySettingsWidget(self, sessionID, index, parent):
        """An action's parameters as it ran with them, in its settings dialog (read-only), as a pipeline step's are shown; the recorded
        settings printed instead if its action cannot be made here (e.g. not installed). Made on the GUI thread, once per action."""
        from .pglPipeline import pglPipeline
        entry = next((entry for entry in self.historyData.get(sessionID) or [] if not entry.get("pending") and entry["index"] == index), None)
        if entry is None: return None
        code, settings = entry["actionCode"] or {}, entry["actionSettings"] or {}
        action = None
        if code.get("module") and code.get("qualname") and settings and "pipelineExecutionVersion" not in settings:
            try:
                with pglMessages.collectWarnings():
                    actionClass = pglPipeline._resolveActionClass(code["module"], code["qualname"])
                    if actionClass is not None:
                        action = actionClass()
                        action.configureTraits(**{name: value for name, value in settings.items() if name in set(pglPipeline._configurationNames(action))})
            except Exception:
                action = None
        if action is not None and pglPipeline._configurationNames(action):
            try: return self.stepDialog(action, parent=parent, title=entry["name"], readOnly=True)
            except Exception: pass
        text = QLabel(self.ansiToHtml(self.withoutProgress(entry["settingsPrinted"]).strip("\n") or "(No saved parameters)"))
        text.setObjectName("runPrint")
        text.setTextFormat(Qt.RichText)
        text.setWordWrap(True)
        text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        text.setContentsMargins(8, 0, 8, 0)
        return text

    # =====================================================================
    def historyBlocks(self, blocks, layout, parent):
        """Lay out a view's blocks (viewPage): {"type": "header"} a title over a rule; "subheader" (with detail) a smaller one; "facts" rows
        of label and value (code: values in a fixed-width font); "code" Python source, highlighted; "settings" a widget made then (make(parent)); "buttons" rows of (button text, or None for none, name, detail,
        tooltip, target), each button showing its target (showHistoryOutput; ("details", ...): showHistoryDetails; ("copy", text) copies text; ("runView", mode)
        shows the run in that view), in columns (default 1: each with its detail beside it); "figures" [(figure, rows)]; "movie" a stimulus movie played in
        place (_pglMoviePlayer); "shownMovies" the movie frames a run showed, frame by frame (_pglShownMoviePlayer); "frameTimeline" when a run's frames
        were drawn, movies played and frames were late (_pglFrameTimeline); "text" printed text (ANSI colors)."""
        from PySide6.QtWidgets import QGridLayout
        for block in blocks:
            kind = block["type"]
            if kind == "header":
                title = QLabel(block["text"])
                title.setObjectName("detailsHeader")
                title.setContentsMargins(8, 12, 8, 0)
                layout.addWidget(title)
                rule = QFrame()
                rule.setObjectName("cacheRule")
                rule.setFixedHeight(1)
                layout.addWidget(rule)
            elif kind == "subheader":
                title = QLabel(f"{escape(block['text'])}" + (f"&nbsp;&nbsp;<span style='color: #9aa0a6; font-weight: normal;'>{escape(block['detail'])}</span>" if block.get("detail") else ""))
                title.setObjectName("detailsSubheader")
                title.setTextFormat(Qt.RichText)
                title.setContentsMargins(8, 8, 8, 0)
                layout.addWidget(title)
            elif kind == "facts":
                # in the page before its labels go in, so they belong to the page, not (in Python) to the grid; see _pglPaneScrollArea
                grid = QGridLayout()
                layout.addLayout(grid)
                grid.setContentsMargins(12, 2, 8, 2)
                grid.setHorizontalSpacing(14)
                grid.setVerticalSpacing(3)
                for row, (label, value) in enumerate(block["rows"]):
                    name = QLabel(label)
                    name.setObjectName("factLabel")
                    name.setAlignment(Qt.AlignLeft | Qt.AlignTop)
                    text = QLabel(str(value))
                    text.setObjectName("codeValue" if block.get("code") else "factValue")
                    text.setWordWrap(True)
                    text.setTextInteractionFlags(Qt.TextSelectableByMouse)
                    grid.addWidget(name, row, 0)
                    grid.addWidget(text, row, 1)
                grid.setColumnStretch(1, 1)
            elif kind == "code":
                # Python, highlighted with line numbers (as Task code shows it); Copy buffer copies it without the numbers
                code = QLabel(self.codeHtml(block["source"]))
                code.setObjectName("runPrint")
                code.setTextFormat(Qt.RichText)
                code.setAlignment(Qt.AlignLeft | Qt.AlignTop)
                code.setTextInteractionFlags(Qt.TextSelectableByMouse)
                code.setContentsMargins(8, 4, 8, 0)
                code.setProperty("copyText", partial(str, block["source"]))
                layout.addWidget(code)
            elif kind == "settings":
                try:
                    widget = block["make"](parent)
                except Exception as error:
                    widget = QLabel(f"Could not show the parameters: {pglMessages.formatError(error)}")
                    widget.setObjectName("runProblem")
                    widget.setWordWrap(True)
                if widget is not None: layout.addWidget(widget)
            elif kind == "buttons":
                columns = block.get("columns", 1)
                # in the page before its buttons go in (as a facts block's grid)
                grid = QGridLayout()
                layout.addLayout(grid)
                grid.setContentsMargins(12, 4, 8, 4)
                grid.setHorizontalSpacing(10)
                grid.setVerticalSpacing(5)
                for number, (text, name, detail, tooltip, target) in enumerate(block["rows"]):
                    row, column = divmod(number, columns) if columns > 1 else (number, 0)
                    if text is None:
                        # not something that can be shown: its name, as a button's would be
                        button = QLabel(name)
                        button.setObjectName("factValue")
                    else:
                        button = QPushButton(text)
                        button.setObjectName("productButton")
                        button.setAutoDefault(False)
                        if target[0] == "copy": button.clicked.connect(partial(self.copyText, button, target[1]))
                        elif target[0] == "runView": button.clicked.connect(partial(self.chooseRunView, target[1]))
                        elif target[0] == "openIn": button.clicked.connect(partial(self.openProductIn, button, target))
                        else: button.clicked.connect(partial(self.showHistoryDetails, target[1:]) if target[0] == "details" else partial(self.showHistoryOutput, target))
                    button.setToolTip(tooltip)
                    if columns > 1:
                        grid.addWidget(button, row, column)
                        continue
                    grid.addWidget(button, row, 0, Qt.AlignLeft)
                    note = QLabel(detail)
                    note.setObjectName("factLabel")
                    note.setWordWrap(True)
                    grid.addWidget(note, row, 1)
                grid.setColumnStretch(columns if columns > 1 else 1, 1)
            elif kind == "figures":
                for figure, nRows in block["figures"]:
                    canvas = _pglScrollingCanvas(figure)
                    canvas.setMinimumHeight(int(260 * nRows))
                    layout.addWidget(canvas)
            elif kind == "movie":
                layout.addWidget(_pglMoviePlayer(block, parent))
            elif kind == "shownMovies":
                layout.addWidget(_pglShownMoviePlayer(block, parent))
            elif kind == "frameTimeline":
                layout.addWidget(_pglFrameTimeline(block, parent))
            elif kind == "problem":
                note = QLabel(block["text"])
                note.setObjectName("runProblem")
                note.setWordWrap(True)
                note.setContentsMargins(8, 0, 8, 0)
                layout.addWidget(note)
            elif kind == "slot":
                # a place filled later (fillHistorySlot: a figure as it is drawn), meanwhile saying what it waits for; its widget kept in block["into"]
                holder = QWidget(parent)
                holderLayout = QVBoxLayout(holder)
                holderLayout.setContentsMargins(0, 0, 0, 0)
                holderLayout.setSpacing(6)
                if block.get("text"): self.historyBlocks([{"type": "text", "text": block["text"]}], holderLayout, holder)
                if block.get("into") is not None: block["into"][block["id"]] = holder
                layout.addWidget(holder)
            elif kind == "text":
                text = QLabel(self.ansiToHtml(self.withoutProgress(block["text"]).strip("\n")))
                text.setObjectName("runPrint")
                text.setTextFormat(Qt.RichText)
                text.setWordWrap(True)
                text.setTextInteractionFlags(Qt.TextSelectableByMouse)
                text.setContentsMargins(8, 0, 8, 0)
                layout.addWidget(text)

    ################################################################
    # Actions waiting to run on a checkpoint: changed in its History view
    ################################################################
    # A checkpoint saved part way through a pipeline run (pglActionRunner) keeps the steps it did not run (meta.pgl_pending).
    # Its History view shows them after those that ran, with Save and Revert above them all, as in a pipeline: double-clicking
    # one changes its settings (its dialog), and its menu removes it. The changes are kept here (pendingEdits) until Save, or
    # leaving the History view asks to save them (confirmLeavePending). They can be changed only while no run is at work on
    # the checkpoint; Continue running (its menu) runs them. A pipeline's steps in full are changed in the Pipelines view.

    # =====================================================================
    def historyEntriesShown(self, sessionID):
        """What the History view draws for a session: its history as read, with the steps waiting to run as changed here (pendingEdits)."""
        entries = self.historyData.get(sessionID)
        steps, edited = self.pendingSteps.get(sessionID), self.pendingEdits.get(sessionID)
        if entries is None or steps is None or edited is None: return entries
        return [entry for entry in entries if not entry.get("pending")] + self.pendingEntries(steps["session"], edited, steps["start"])

    # =====================================================================
    def drawHistory(self, sessionID, selected=None):
        """Draw a session's history as read (historyEntriesShown), with Save and Revert for the steps waiting to run on it, if any."""
        steps = self.pendingSteps.get(sessionID)
        edits = None
        if steps is not None:
            editable, why = self.pendingEditable(sessionID)
            edits = (sessionID in self.pendingEdits, editable, why, editable and self.connectedPostgres is not None)
        self.historyGraph.setHistory(self.historyEntriesShown(sessionID), edits, selected, what=("history", sessionID))
        self.displayedKey = (sessionID, None, "historyGraph")

    # =====================================================================
    def pendingEditable(self, sessionID):
        """Whether the steps waiting on a checkpoint can be changed here, and why not: not while a run is at work on it."""
        record = next((record for record in self.sessionGraph.shownSessions or [] if record["sessionID"] == sessionID), None)
        if record is not None and record.get("pending") and not self.sessionGraph.isStopped(record):
            return False, "A run is at work on this checkpoint: its steps waiting can be changed once it stops"
        return True, None

    # =====================================================================
    def pendingQueue(self, sessionID):
        """The steps waiting on a checkpoint as shown: changed here, else as read (a pglPipeline whose steps from pendingSteps' start wait)."""
        edited = self.pendingEdits.get(sessionID)
        if edited is not None: return edited
        steps = self.pendingSteps.get(sessionID)
        return steps["queue"] if steps is not None else None

    # =====================================================================
    def changePending(self, sessionID, change, selected=None):
        """Change the steps waiting on a checkpoint (change(queue), which may raise to refuse it, with why), not saved until Save or leaving
        its History view; then redraw it, selecting and showing selected."""
        from .pglPipeline import pglPipeline
        editable, why = self.pendingEditable(sessionID)
        if not editable:
            QMessageBox.information(self, "Steps waiting to run", why + ".")
            return False
        queue = self.pendingQueue(sessionID)
        if queue is None: return False
        if sessionID not in self.pendingEdits: queue = pglPipeline.fromJSON(queue.toJSON(strict=True))
        try:
            change(queue)
        except Exception as error:
            QMessageBox.warning(self, "Steps waiting to run", f"The steps were not changed: {pglMessages.formatError(error)}")
            return False
        self.pendingEdits[sessionID] = queue
        self.drawHistory(sessionID, selected)
        if selected is not None: self.showHistoryDetails(selected)
        return True

    # =====================================================================
    def editPendingStep(self, step):
        """A step waiting to run double-clicked: its settings in its dialog (read only while a run is at work on the checkpoint)."""
        from .pglPipeline import pglPipeline
        sessionID = self.historyShown
        queue = self.pendingQueue(sessionID)
        if queue is None or not 0 <= step < len(queue.actions): return
        action = queue.actions[step]
        editable, _ = self.pendingEditable(sessionID)
        dialog = self.stepDialog(action, parent=self, title=f"Step {step + 1}: {action.name or type(action).__name__}", readOnly=not editable)
        if dialog.exec() != QDialog.Accepted or not editable: return
        edited = dialog.settings

        def differs(first, second):
            try:
                return not bool(first == second)
            except Exception:
                return True  # e.g. arrays, which do not compare to one truth value
        changes = {name: getattr(edited, name) for name in pglPipeline._configurationNames(action) if differs(getattr(edited, name), getattr(action, name))}
        if changes: self.changePending(sessionID, lambda queue: queue.configure(step, **changes), ("pending", step))

    # =====================================================================
    def removePendingStep(self, step):
        """Take a step waiting to run out (not saved until Save); with none left, the checkpoint is a plain one once saved."""
        sessionID, steps = self.historyShown, self.pendingSteps.get(self.historyShown)
        queue = self.pendingQueue(sessionID)
        if queue is None or steps is None or not steps["start"] <= step < len(queue.actions): return
        remaining = len(queue.actions) - 1
        self.changePending(sessionID, lambda queue: queue.delete(step), ("pending", min(step, remaining - 1)) if remaining > steps["start"] else None)

    # =====================================================================
    def pendingMenu(self, step, position):
        """A step waiting to run's menu (right-click on its box): change its settings, or remove it."""
        editable, why = self.pendingEditable(self.historyShown)
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        change = menu.addAction("Change settings…" if editable else "Show settings…")
        remove = menu.addAction("Remove step")
        remove.setToolTip("Take it out of the steps waiting to run (saved with Save)" if editable else why)
        remove.setEnabled(editable)
        chosen = menu.exec(position)
        if chosen is change: self.editPendingStep(step)
        elif chosen is remove: self.removePendingStep(step)

    # =====================================================================
    def pendingButton(self, action):
        """Save (the steps waiting as changed here, staying on the history), Revert (drop the changes made here), or Run… (run them)."""
        sessionID = self.historyShown
        if action == "run":
            # as Continue running… (Run… for a configured checkpoint) in its menu: changes made here are saved first, or dropped
            record = next((record for record in self.sessionGraph.shownSessions or [] if record["sessionID"] == sessionID), None)
            if record is not None and record.get("pending"): self.continueRun(record)
            return
        if sessionID not in self.pendingEdits: return
        if action == "save":
            if not self.savePendingEdits(sessionID): return
        else: self.pendingEdits.pop(sessionID, None)
        self.drawHistory(sessionID)

    # =====================================================================
    def savePendingEdits(self, sessionID):
        """Save the steps waiting on a checkpoint as changed here (pglDatabase._setPendingActions: one short transaction, refused if they were
        changed elsewhere meanwhile or a run is at work on it); returns whether they were saved (if not, a warning box says why)."""
        from .pglActionRunner import pglActionRunner
        from .pglPipeline import pglActionable
        queue, steps, postgres = self.pendingEdits.get(sessionID), self.pendingSteps.get(sessionID), self.connectedPostgres
        if queue is None or steps is None: return True
        record = pglActionable._pendingRecordOf(queue, steps["start"])
        try:
            with self.busy():
                if postgres is None: raise ValueError("the database is not connected")
                pglDatabase._setPendingActions(postgres, sessionID, record, expectedHash=steps["hash"], activeSeconds=pglActionRunner.SILENT_SECONDS)
                checkpoint = pglDatabase._readPendingCheckpoint(postgres, sessionID)
        except Exception as error:
            QMessageBox.warning(self, "Save steps waiting", f"The steps waiting to run on checkpoint {sessionID} were not saved: {pglMessages.formatError(error)}.")
            return False
        # as saved now: the history shows them, and the loaded checkpoint runs them (session.run())
        self.pendingEdits.pop(sessionID, None)
        session = steps["session"]
        if record is None:
            session._configuredPipeline = None
            self.pendingSteps.pop(sessionID, None)
        else:
            session._restorePending(record)
            steps.update(queue=queue, hash=checkpoint["pendingHash"] if checkpoint is not None else None)
        entries = self.historyData.get(sessionID)
        if entries is not None: self.historyData[sessionID] = [entry for entry in entries if not entry.get("pending")] + (self.pendingEntries(session, queue, steps["start"]) if record else [])
        # its box says what is left (or is a plain checkpoint now)
        if self.runSession is None and self.catalogView == "sessions": self.reloadSessions()
        return True

    # =====================================================================
    def confirmLeavePending(self):
        """Before leaving the History view of a checkpoint whose steps waiting were changed here: ask to save them. Returns whether to go on."""
        if not self.pendingEdits: return True
        sessionID = next(iter(self.pendingEdits))
        answer = self.askSave("Save steps waiting", f"Save the changes to the steps waiting to run on checkpoint {sessionID}?",
                              "They were made here and are not saved yet. Don't Save drops them; Cancel stays on its history.")
        if answer is None: return False
        if answer == "save": return self.savePendingEdits(sessionID)
        self.pendingEdits.pop(sessionID, None)
        return True

    # =====================================================================
    def returnToPendingEdits(self):
        """Leaving was cancelled (confirmLeavePending): back to the History view of the checkpoint whose steps waiting were changed here."""
        if not self.pendingEdits: return
        sessionID = next(iter(self.pendingEdits))
        box = self.sessionGraph.boxes.get(sessionID)
        if box is not None:
            self.sessionGraph.scene().clearSelection()
            box.setSelected(True)
        selector = self.sessionViewSelector
        index = selector.findData("historyGraph")
        if index >= 0 and selector.currentIndex() != index:
            with QSignalBlocker(selector): selector.setCurrentIndex(index)
        self.shownRun = (sessionID, None, "historyGraph")
        self.showHistory(sessionID)

    # =====================================================================
    def showHistoryOutput(self, target):
        """Show below the history what was double-clicked, or a button in the details asked for: an action (("action", index)): its details,
        parameters and its products' figures; a product (("product", index, productID)): its details, then all its figures (or its plot; a
        notebook opens in the browser); one of its figures (("product", index, productID, role)): its details, then that figure; or the
        logs (("logs", index)). Figures are shown one by one as they are drawn, those whose files are at hand first (historyOutputLayout)."""
        sessionID = self.historyShown
        if sessionID is None: return
        self.historyTarget = target
        self.historyAbandoned.pop(sessionID, None)
        self.historyPage.showPane(minimumSize=160)
        view = self.historyOutputs.get((sessionID, target))
        if view is not None:
            self.historyLive = None
            self.historyOutput.setWidget(self.viewPage(view))
            return
        # the details above the figures, from the history as read (the figures are drawn by the worker)
        entry = next((entry for entry in self.historyData.get(sessionID) or [] if not entry.get("pending") and entry["index"] == target[1]), None)
        product = next((product for product in entry["products"] if product["productID"] == target[2]), None) if entry is not None and target[0] == "product" else None
        loading = (self.sessionGeneration, sessionID, target)
        layout = self.historyOutputLayout(sessionID, target, entry, product)
        self.historyLive = None
        if layout is not None:
            # the page, with a place for each figure: those already drawn (e.g. before the History view was left) in theirs
            heading, blocks = layout
            parts, slots = self.historyParts.get(loading, {}), {}
            shown = []
            for block in blocks:
                if block["type"] != "slot": shown.append(block)
                elif block["id"] in parts: shown += parts[block["id"]]
                else: shown.append({**block, "into": slots})
            self.historyOutput.setWidget(self.viewPage({"heading": heading, "blocks": shown}))
            self.historyLive = {"key": loading, "slots": slots}
        else:
            what = {"action": "action", "product": "figure" if len(target) > 3 else "product", "logs": "logs"}[target[0]]
            # a movie (one of its own, or the first of a product of movies): played under the product's details, with a button per movie
            movie = product is not None and self.historyMovieRole(product, target) is not None
            if movie: what = "movie"
            # one of its figures: just it, under a button back to the product (its details and all its figures); else the details above them
            if product is not None and len(target) > 3 and not movie:
                lead = [{"type": "buttons", "rows": [("◀  All figures", "", "", f"Back to {product['label']}: its details and all its figures", ("details", "product", target[1], target[2]))]}]
            else: lead = self.historyProductBlocks(entry, product, buttons=movie) if product is not None else []
            if lead: self.historyOutput.setWidget(self.viewPage({"heading": product["label"] if len(target) == 3 or movie else "", "blocks": lead + [{"type": "text", "text": f"Loading the {what}…"}]}))
            else: self.historyOutput.setWidget(self.viewPage({"figures": [], "problem": "", "printed": f"Loading the {what}…"}))
            layout = ("", lead)
        # already being made (asked for again before it was ready): it is shown when ready (receiveHistoryPart, receiveHistoryOutput)
        if loading in self.historyLoading: return
        self.historyLoading.add(loading)
        settingsName = self.databaseSelector.currentText() or None
        self.sessionWorkers.submit(sessionID, _pglSessionWorker.SHOW, partial(self.makeHistoryOutputJob, self.sessionGeneration, sessionID, target, settingsName,
                                                                               shownEntry=entry, layout=layout, done=dict(self.historyParts.get(loading, {}))))

    # =====================================================================
    @staticmethod
    def historyFigureSlots(product):
        """The places a product's figures are drawn in, one at a time (product: as historyEntries describes it): (productID, role) for
        each of its saved figures, or (productID, None) for its own display (a plot), or all it has when it lists none."""
        if product.get("special") or not product.get("images"): return [((product["productID"], None), "Drawing its display…")]
        return [((product["productID"], role), f"Loading {title}…") for role, title in product["images"]]

    # =====================================================================
    def historyOutputLayout(self, sessionID, target, entry, product):
        """What showHistoryOutput shows of an action with its products' figures, or of a product with all its figures, as (heading,
        blocks), with a place ({"type": "slot", "id": place}) for each figure (historyFigureSlots) and one at the end ("end") for what
        went wrong or was printed; makeHistoryOutputJob fills them one by one. None for anything else (shown when all is ready)."""
        if entry is None: return None
        if target[0] == "action":
            figures = {}
            for shown in entry["products"]:
                if not shown.get("displayable"): continue
                # a notebook only opens in the browser, and movies are played one at a time: said
                if shown["kind"] == "notebook": figures[shown["productID"]] = [{"type": "text", "text": "A notebook: click it in the history, then Open in browser."}]
                elif shown.get("movies") and not shown.get("images"):
                    figures[shown["productID"]] = [{"type": "text", "text": f"{len(shown['movies'])} movie{'s' if len(shown['movies']) > 1 else ''}: click the product in the history, then a movie, to play it here."}]
                else: figures[shown["productID"]] = [{"type": "slot", "id": place, "text": text} for place, text in self.historyFigureSlots(shown)]
            return f"#{entry['index']} {entry['name']}", self.historyActionBlocks(sessionID, entry, figures=figures) + [{"type": "slot", "id": "end", "text": ""}]
        if target[0] != "product" or product is None or len(target) > 3 or product["notebook"] or self.historyMovieRole(product, target) is not None: return None
        blocks = self.historyProductBlocks(entry, product) + [{"type": "header", "text": "Figures" if product["images"] and not product["special"] else "Display"}]
        return product["label"], blocks + [{"type": "slot", "id": place, "text": text} for place, text in self.historyFigureSlots(product)] + [{"type": "slot", "id": "end", "text": ""}]

    # =====================================================================
    def makeHistoryOutputJob(self, generation, sessionID, target, settingsName, *, shownEntry=None, layout=("", []), done=None):
        """Worker: what showHistoryOutput shows for target, as a view (heading, blocks; problem, printed; notebook: whether it opened one).
        shownEntry: the target's action as the History view read it (historyEntries). layout: (heading, blocks) as historyOutputLayout
        made it, each figure drawn into its place and sent as it is drawn (historyPartReady: those whose files are at hand first), and done
        those already drawn; else (heading, the blocks above what is shown when ready)."""
        import warnings
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        class Abandoned(Exception):
            """No longer shown: stop before fetching more (see wanted)."""

        def wanted():
            """Whether the History view still shows target (else what is fetched next would not be seen: a job for another target waits behind this one)."""
            return generation == self.sessionGeneration and (self.historyShown, self.historyTarget) == (sessionID, target) and self.shownRun == (sessionID, None, "historyGraph")

        def stillWanted():
            if not wanted(): raise Abandoned()

        def send(signal, *values):
            try: signal.emit(generation, (sessionID, target), *values)
            except RuntimeError: pass  # The viewer closed meanwhile.

        # abandoned: said, so it is made again if asked for (receiveHistoryOutput)
        if not wanted(): return send(self.historyOutputReady, None)
        heading, layoutBlocks = layout
        places = [block["id"] for block in layoutBlocks if block["type"] == "slot" and block["id"] != "end"]
        output, figures, problems, notebook = StringIO(), [], [], False
        blocks = [] if places else list(layoutBlocks)
        # the products as the History view read them: their labels, figures and whether they display
        shownProducts = {product["productID"]: product for product in (shownEntry or {}).get("products", [])}

        def collect(result):
            """The matplotlib figures in what a display returned (a figure, a list of them, or something else)."""
            if isinstance(result, Figure): return [result]
            if isinstance(result, (list, tuple)): return [figure for item in result for figure in collect(item)]
            return []

        def display(product, productID, role=None):
            """Draw a product's figures into the pane (pyplot here draws without windows: see main): its own display (a plot), else its saved
            figures (role's, or all of them), returned as [(figure, rows)] and kept in figures."""
            special = shownProducts.get(productID, {}).get("special")
            # without "FigureCanvasAgg is non-interactive, and thus cannot be shown", or "More than 20 figures have been opened" (the pane keeps them, not pyplot)
            with self.displayLock, warnings.catch_warnings(), matplotlib.rc_context({"figure.max_open_warning": 0}):
                warnings.simplefilter("ignore", UserWarning)
                if special and role is None: drawn = collect(product.display())
                else: drawn = collect(product.displayArtifacts(role=role, show=False))
                for figure in drawn: plt.close(figure)  # the pane keeps the figure; pyplot need not
            # the pane's width, and a height to keep each figure's shape
            sized = [(figure, max(0.8, 2.3 * figure.get_figheight() / figure.get_figwidth())) for figure in drawn]
            figures.extend(sized)
            return sized

        try:
            session = self.workerSession(generation, sessionID, settingsName)
            index = target[1]
            entry = session.actionHistory[index]
            with _pglThreadOutput.capture(output), pglMessages.collectWarnings() as warned:
                if places:
                    # each figure drawn into its place and sent at once, those whose files are already here (cached) first; one already drawn kept
                    filled, placeWarnings, products = dict(done or {}), [], {}
                    def productOf(productID):
                        if productID not in products: products[productID] = session.getProduct(productID=productID)
                        return products[productID]
                    def atHand(place):
                        productID, role = place
                        return role is not None and productOf(productID) is not None and productOf(productID)._isFileLocal(role)
                    for place in sorted((place for place in places if place not in filled), key=lambda place: not atHand(place)):
                        stillWanted()
                        productID, role = place
                        with pglMessages.collectWarnings() as placeWarned:
                            drawn, failed = [], []
                            try:
                                product = productOf(productID)
                                if product is None: raise ValueError("The product could not be found in this session.")
                                drawn = display(product, productID, role)
                            except Exception as error:
                                failed.append(f"Could not show it: {pglMessages.formatError(error)}")
                        placeWarnings += placeWarned
                        said = list(placeWarned) + failed
                        filled[place] = ([{"type": "figures", "figures": drawn}] if drawn else []) + ([{"type": "problem", "text": "\n".join(said)}] if said else [])
                        if not filled[place]: filled[place] = [{"type": "text", "text": "(nothing to show)"}]
                        send(self.historyPartReady, place, filled[place])
                    for block in layoutBlocks:
                        if block["type"] != "slot": blocks.append(block)
                        else: blocks += filled.get(block["id"], [])
                elif target[0] == "logs":
                    heading = f"#{index} {entry.actionName}: logs"
                    blocks = self.historyLogBlocks(session.getLogs(index, tail=self.LOG_LINES) or [])
                elif target[0] == "product":
                    product = session.getProduct(productID=target[2])
                    if product is None: raise ValueError("The product could not be found in this session.")
                    # one figure: just it (its title is drawn on it), under the button back (lead)
                    heading = product.label if len(target) == 3 else ""
                    movieRole = self.historyMovieRole(shownProducts.get(target[2], {}), target)
                    if movieRole is not None:
                        heading = product.label
                        blocks += self.historyMovieBlocks(product, movieRole, dict(shownProducts[target[2]].get("movies") or []).get(movieRole))
                    elif product.kind == "notebook":
                        notebook = True
                        product.display()
                        print(f"Opened the notebook {product.name} in your browser.")
                    else:
                        blocks.append({"type": "figures", "figures": display(product, target[2], target[3] if len(target) > 3 else None)})
                elif shownEntry is not None:
                    heading = f"#{index} {entry.actionName}"
                    blocks = self.historyActionBlocks(sessionID, shownEntry, figures={})
            # what went wrong in a place is said there
            problems.extend(warning for warning in warned if not places or warning not in placeWarnings)
        except Abandoned:
            return send(self.historyOutputReady, None)
        except _pglSessionLoadFailed as failure:
            heading, problems = "", [str(failure)]
        except Exception as error:
            problems.append(f"Could not show it: {pglMessages.formatError(error)}")
        if not blocks: view = {"heading": "" if problems else heading, "figures": figures, "problem": "\n".join(problems), "printed": output.getvalue(), "notebook": notebook}
        # the figures are in the blocks; what was printed (e.g. a note from the display) after them
        else: view = {"heading": heading, "blocks": blocks, "problem": "\n".join(problems), "printed": self.withoutProgress(output.getvalue()) if not notebook else output.getvalue(), "notebook": notebook}
        send(self.historyOutputReady, view)

    # =====================================================================
    def historyLiveSlot(self, generation, key, place):
        """The widget of a place on the History output page now shown filling (historyLive) for key, or None."""
        live = self.historyLive
        if live is None or live["key"] != (generation, *key) or (self.historyShown, self.historyTarget) != key: return None
        return live["slots"].get(place)

    # =====================================================================
    def fillHistorySlot(self, holder, blocks):
        """Put blocks in place of what a place on a History output page shows (historyBlocks: "slot")."""
        try:
            layout = holder.layout()
            while layout.count():
                item = layout.takeAt(0)
                if item.widget() is not None: item.widget().deleteLater()
            self.historyBlocks(blocks, layout, holder)
        except RuntimeError:
            pass  # its page was replaced meanwhile

    # =====================================================================
    @Slot(int, object, object, object)
    def receiveHistoryPart(self, generation, key, place, blocks):
        """A figure of a History output being made is drawn: kept (to show again), and put in its place if its page is shown."""
        if generation != self.sessionGeneration: return
        self.historyParts.setdefault((generation, *key), {})[place] = blocks
        holder = self.historyLiveSlot(generation, key, place)
        if holder is not None: self.fillHistorySlot(holder, blocks)

    # =====================================================================
    @Slot(int, object, object)
    def receiveHistoryOutput(self, generation, key, view):
        """What was double-clicked in the History view is ready: show it if it is still wanted (kept to show again, unless it opened a notebook).
        On a page filled as it was drawn (historyLive), only what went wrong or was printed is added at its end, so it does not move.
        view None: it was abandoned, no longer shown (makeHistoryOutputJob): made again now if shown again meanwhile, else when the
        History view comes back to it (showHistory); the figures drawn are kept, not drawn again."""
        self.historyLoading.discard((generation, *key))
        if generation != self.sessionGeneration: return
        sessionID, target = key
        if view is None:
            if (self.historyShown, self.historyTarget) != key: return
            if self.shownRun == (sessionID, None, "historyGraph"): self.showHistoryOutput(target)
            else: self.historyAbandoned[sessionID] = target
            return
        self.historyParts.pop((generation, *key), None)
        if not view.get("notebook"): self.historyOutputs[key] = view
        if (self.historyShown, self.historyTarget) != key or self.shownRun is None or self.shownRun[2] != "historyGraph": return
        end = self.historyLiveSlot(generation, key, "end")
        if end is None:
            self.historyLive = None
            self.historyOutput.setWidget(self.viewPage(view))
            return
        printed = self.withoutProgress(view.get("printed", "")).strip("\n")
        self.fillHistorySlot(end, ([{"type": "problem", "text": view["problem"]}] if view.get("problem") else []) + ([{"type": "text", "text": printed}] if printed.strip() else []))
        self.historyLive = None

    # =====================================================================
    def cacheFolder(self):
        """The selected database's local cache (_pglCache), or None."""
        settings = pglDatabase.getSettings(settingsName=self.databaseSelector.currentText() or None)
        return _pglCache.at(settings.cacheDir) if settings is not None and settings.cacheDir else None

    # =====================================================================
    def sessionCacheArea(self, sessionID):
        """The cache area of a session of the connected database, or None."""
        if self.connectedPostgres is None or sessionID is None: return None
        return _pglCache.sessionArea(pglDatabase._mneCacheContext(self.connectedPostgres, sessionID, self.cacheFolder())["namespace"], sessionID)

    # =====================================================================
    def showCache(self, sessionID, runIndex):
        """The Cache view: what the local cache keeps for the session, the sessions downstream of it and its raw session's lineage (read on a thread), with buttons to clear each."""
        if runIndex is None: self.updateSessionViews(sessionID)
        self.setPaneTitle("Cache", selector=self.viewSelector(runIndex))
        self.paneStack.setCurrentWidget(self.cachePage)
        self.cacheShown, self.cacheGroupAreas, self.cacheGroupUnsaved = sessionID, {}, {}
        self.cacheHeading.setText(f"Cache used by session {sessionID} and its lineage")
        for title, size, button in self.cacheGroupRows.values(): size.setText(""); button.setEnabled(False)
        self.clearCacheButton.setEnabled(False)
        cache = self.cacheFolder()
        if cache is None:
            self.wholeCacheNote.setText("")
            self.cacheText.setText(self.ansiToHtml("The database settings have no local cache folder (cacheDir)."))
            return
        if not self.cacheText.text(): self.cacheText.setText(self.ansiToHtml("Reading the cache…"))
        Thread(target=self.readCacheJob, args=(self.sessionGeneration, sessionID, cache), name="pglCacheSummary", daemon=True).start()

    # =====================================================================
    def readCacheJob(self, generation, sessionID, cache):
        """Thread: what the cache holds (cache.summary())."""
        try:
            cache.waitForBackground()
            summary, problem = cache.summary(), None
        except Exception as error:
            summary, problem = None, f"Could not read the cache in {cache.root}: {pglMessages.formatError(error)}"
        try:
            self.cacheRead.emit(generation, sessionID, summary, problem)
        except RuntimeError:
            pass  # The viewer closed while the cache was being read.

    # =====================================================================
    def sessionLineage(self, sessionID):
        """From the sessions the viewer has read (each one's parent): (the raw session sessionID comes from, whether it is known to be raw, the sessions downstream of sessionID, every session from the raw one).

        The raw session is the first one up the chain of parents (an earlier
        one may not be read yet, e.g. in another experiment: then the earliest read).
        """
        records = {record["sessionID"]: record for records in self.sessionCache.values() for record in records}
        raw, seen = sessionID, {sessionID}
        while raw in records and records[raw]["origin"] != "raw" and records[raw]["parentID"] in records and records[raw]["parentID"] not in seen:
            raw = records[raw]["parentID"]
            seen.add(raw)
        children = {}
        for record in records.values(): children.setdefault(record["parentID"], []).append(record["sessionID"])

        def downstreamOf(root):
            found, stack = set(), list(children.get(root, []))
            while stack:
                child = stack.pop()
                if child in found or child == root: continue
                found.add(child)
                stack.extend(children.get(child, []))
            return found
        isRaw = raw in records and records[raw]["origin"] == "raw"
        return raw, isRaw, sorted(downstreamOf(sessionID)), sorted({raw} | downstreamOf(raw))

    # =====================================================================
    @Slot(int, object, object, object)
    def receiveCache(self, generation, sessionID, summary, problem):
        """Show what the cache keeps for the session, the sessions downstream of it and its raw session's lineage, if the Cache view still shows that session."""
        if self.shownRun is None or self.shownRun[2] != "cache" or self.cacheShown != sessionID: return
        self.clearCacheButton.setEnabled(summary is not None)
        if summary is None:
            self.cacheText.setText(self.ansiToHtml(problem))
            return
        self.displayedKey = self.shownRun
        self.wholeCacheNote.setText(f"Whole cache, all databases: {_pglCache.formatBytes(summary['diskBytes'])}")
        self.wholeCacheNote.setToolTip(f"The cache folder {summary['root']}, with every database and session\n"
                                       f"Limits: {_pglCache.limitsText(summary['limits'])} (Settings… changes them in the database settings)")
        database = self.databaseSelector.currentText()
        sessions = {entry["area"]: entry for entry in summary["areas"] if entry["kind"] == "session"}
        # the connected database's folder in the cache (else its sessions are found by the database name they were labeled with)
        shownArea = self.sessionCacheArea(sessionID)
        namespace = shownArea.split("/")[0] if shownArea else None

        def entryOf(number):
            if namespace is not None: return sessions.get(_pglCache.sessionArea(namespace, number))
            return next((entry for entry in sessions.values() if int(entry["area"].rsplit("session", 1)[1]) == number and (entry.get("label") or {}).get("database") == database), None)
        raw, isRaw, downstream, lineage = self.sessionLineage(sessionID)
        members = {"session": [sessionID], "downstream": downstream, "lineage": lineage}
        entries = {number: entryOf(number) for number in lineage + [sessionID]}
        # work made from each session and never saved (in use, or orphaned when its process ended), kept in the session's folder
        unsavedBy = {}
        for entry in summary["areas"]:
            if entry["kind"] == "unsaved" and entry.get("origin"): unsavedBy.setdefault(entry["origin"], []).append(entry)
        def areaOfNumber(number):
            if namespace is not None: return _pglCache.sessionArea(namespace, number)
            return entries[number]["area"] if entries[number] is not None else None
        unsaved = {number: unsavedBy.get(areaOfNumber(number), []) for number in entries}
        def present(number): return entries[number] is not None or bool(unsaved[number])
        def sizeOf(number): return (entries[number]["bytes"] if entries[number] is not None else 0) + sum(entry["bytes"] for entry in unsaved[number])
        self.cacheGroupAreas = {key: [areaOfNumber(number) for number in numbers if present(number)] for key, numbers in members.items()}
        self.cacheGroupUnsaved = {key: [entry for number in numbers for entry in unsaved[number]] for key, numbers in members.items()}
        totals = {key: sum(sizeOf(number) for number in numbers if present(number)) for key, numbers in members.items()}

        def count(numbers): return f"{len(numbers)} session{'s' if len(numbers) != 1 else ''}"
        rawText = f"raw session {raw}" if isRaw else f"session {raw} (the earliest read)"
        title = _pglLineagePage.groupTitle
        titles = {"session": title("This session", f"session {sessionID} alone"),
                  "downstream": title("Downstream", f"{count(downstream)} derived from session {sessionID}" if downstream else f"none derived from session {sessionID}"),
                  "lineage": title("Whole lineage", f"{count(lineage)} from {rawText}, including the above")}
        for key, (title, size, button) in self.cacheGroupRows.items():
            title.setText(titles[key])
            size.setText(_pglCache.formatBytes(totals[key]))
            button.setEnabled(bool(self.cacheGroupAreas[key]))
            button.setToolTip(f"Remove the cache folders of {count(self.cacheGroupAreas[key])} ({_pglCache.formatBytes(totals[key])}), with everything in them" if self.cacheGroupAreas[key] else "Nothing in the cache")

        # the details: the session, those downstream, and the rest of the lineage, each session listed once with its files
        known = {record["sessionID"]: (experiment, record) for experiment, records in self.sessionCache.items() for record in records}
        databases = {namespace: database} if namespace else {}

        def sessionTitle(number, entry):
            title = _pglCache.areaTitle(entry, databases=databases)
            if number in known: title += f" · {known[number][0]} · {', '.join(known[number][1]['subjects'] or [])}"
            return title
        width = _pglCache.areaColumnWidth([entry for entry in entries.values() if entry is not None] + [entry for listed in unsaved.values() for entry in listed], items=True)

        def sessionLines(number):
            """A session's files, then the unsaved work made from it (indented below it)."""
            entry = entries[number]
            if entry is not None: lines = _pglCache.areaLines(entry, title=sessionTitle(number, entry), width=width, items=True, indent="    ")
            else: lines = [f"    {sessionTitle(number, {'area': areaOfNumber(number), 'kind': 'session', 'label': {}})} — no files of its own cached"]
            for work in unsaved[number]: lines += _pglCache.areaLines(work, title=_pglCache.areaTitle(work), width=width, items=True, indent="        ")
            return lines
        rest = [number for number in lineage if number != sessionID and number not in downstream]
        sections = ((f"This session: session {sessionID}", [sessionID]), (f"Downstream of session {sessionID}", downstream),
                    (f"The rest of the lineage from {rawText} (upstream and other branches)", rest))
        line = "─" * 56
        blocks = []
        for heading, numbers in sections:
            cached = [number for number in numbers if present(number)]
            # each section between rules, then its sessions (a blank line between them)
            parts = [["\x1b[1m" + line, f"{heading} — {_pglCache.formatBytes(sum(sizeOf(number) for number in cached))}", line + "\x1b[0m"]]
            if not numbers: parts.append(["    No sessions."])
            parts += [sessionLines(number) for number in cached]
            empty = [str(number) for number in numbers if not present(number)]
            if empty: parts.append([f"    Nothing in the cache for session{'s' if len(empty) != 1 else ''} {', '.join(empty)}."])
            blocks.append("\n".join(parts[0]) + "\n" + "\n\n".join("\n".join(part) for part in parts[1:]))
        self.cacheText.setText(self.ansiToHtml("\n\n".join(blocks)))

    # =====================================================================
    def clearCacheGroup(self, key):
        """Clear one group of the Cache view (the session, those downstream of it, or the whole lineage): remove their cache folders, after asking."""
        cache, areas = self.cacheFolder(), self.cacheGroupAreas.get(key) or []
        if cache is None or not areas: return
        numbers = ", ".join(str(int(area.rsplit("session", 1)[1])) for area in areas)
        what = {"session": f"session {self.cacheShown}'s cache folder", "downstream": f"the cache folders of the sessions downstream of session {self.cacheShown}",
                "lineage": f"the cache folders of every session in session {self.cacheShown}'s lineage"}[key]
        work = self.cacheGroupUnsaved.get(key) or []
        inUse = sum(entry.get("state") == "inUse" for entry in work)
        workText = ""
        if work:
            workText = (f"\n\nThis includes {len(work)} folder{'s' if len(work) != 1 else ''} of work made from them and never saved"
                        + (f"; {inUse} still in use by a running process {'is' if inUse == 1 else 'are'} kept." if inUse else "."))
        notebooks = self.cacheNotebooksText([cache.path(area) for area in areas])
        answer = QMessageBox.question(self, "Clear cache", f"Remove {what}, with everything in them?\n\nSessions: {numbers}{workText}\n\nTheir files are downloaded again when next needed.{notebooks}")
        if answer != QMessageBox.Yes: return
        self.runCacheClear(cache, areas)

    # =====================================================================
    def clearAllCache(self):
        """Clear all: remove everything in the cache folder, after asking."""
        cache = self.cacheFolder()
        if cache is None: return
        notebooks = self.cacheNotebooksText(sorted(cache.root.glob("*/sessions/session*")))
        answer = QMessageBox.question(self, "Clear cache", f"Remove everything in the cache folder (every database and session)?\n\n{cache.root}\n\nFiles are downloaded again when next needed.{notebooks}")
        if answer != QMessageBox.Yes: return
        self.runCacheClear(cache, None)

    # =====================================================================
    @staticmethod
    def cacheNotebooksText(sessionFolders):
        """For Clear cache's question: a paragraph saying how many notebooks (notebooks/*.ipynb, pglSession.newNotebook) the session
        folders hold, which clearing deletes for good; "" if none."""
        count = sum(1 for folder in sessionFolders for _ in folder.glob("notebooks/*.ipynb"))
        if not count: return ""
        return (f"\n\nThis deletes {count} notebook{'s' if count != 1 else ''} started for these sessions (Edit in …), which cannot be downloaded again. "
                "Only what was archived with session.saveNotebook() is kept.")

    # =====================================================================
    def showStorage(self, sessionID, runIndex):
        """The Storage view: what the database stores for the session, the sessions downstream of it and its raw session's lineage (read on a thread from the catalog, no payloads), with buttons to delete each."""
        if runIndex is None: self.updateSessionViews(sessionID)
        self.setPaneTitle("Storage", selector=self.viewSelector(runIndex))
        self.paneStack.setCurrentWidget(self.storagePage)
        page = self.storagePage
        self.storageShown, self.storagePlan = sessionID, None
        page.heading.setText(f"Stored in {self.databaseSelector.currentText()} for session {sessionID} and its lineage")
        page.clearRows()
        page.wholeNote.setText("")
        postgres = self.connectedPostgres
        if postgres is None:
            page.text.setText(self.ansiToHtml("Not connected to a database."))
            return
        page.text.setText(self.ansiToHtml("Reading the database…"))
        raw, isRaw, downstream, lineage = self.sessionLineage(sessionID)
        generation = self.sessionGeneration

        def read():
            with pglMessages.collectWarnings() as warnings:
                try:
                    result = pglDatabase._readSessionStorage(postgres, set(lineage) | {sessionID})
                    problem = None if result is not None else (warnings[-1] if warnings else "The connection was cancelled.")
                except Exception as error:
                    result, problem = None, f"Could not read what the database stores: {pglMessages.formatError(error)}"
            try:
                self.storageRead.emit(generation, sessionID, result, problem)
            except RuntimeError:
                pass  # The viewer closed while the database was responding.
        Thread(target=read, name="pglDatabaseStorage", daemon=True).start()

    # =====================================================================
    @Slot(int, int, object, object)
    def receiveStorage(self, generation, sessionID, result, problem):
        """Show what the database stores for the session and its lineage, if the Storage view still shows that session."""
        if generation != self.sessionGeneration or self.shownRun is None or self.shownRun[2] != "storage" or self.storageShown != sessionID: return
        page = self.storagePage
        if result is None:
            if not self.keepShownView(self.shownRun, problem): page.text.setText(self.ansiToHtml(problem))
            return
        self.displayedKey = self.shownRun
        formatBytes = _pglCache.formatBytes
        files, newFiles, sizes, users = result["files"], result["newFiles"], result["sizes"], result["users"]
        raw, isRaw, downstream, lineage = self.sessionLineage(sessionID)
        members = {"session": [sessionID], "downstream": downstream, "lineage": lineage}

        def linkedFiles(numbers): return {fileID for number in numbers for fileID in files.get(number, [])}
        def uniqueFiles(numbers):
            group = set(numbers)
            return {fileID for fileID in linkedFiles(numbers) if set(users.get(fileID, [])) <= group}
        def total(fileIDs): return sum(sizes.get(fileID, 0) for fileID in fileIDs)
        def count(numbers): return f"{len(numbers)} session{'s' if len(numbers) != 1 else ''}"
        rawText = f"raw session {raw}" if isRaw else f"session {raw} (the earliest read)"

        # the header: each group's total and unique files, and a button to delete its sessions
        title = _pglLineagePage.groupTitle
        titles = {"session": title("This session", f"session {sessionID} alone"),
                  "downstream": title("Downstream", f"{count(downstream)} derived from session {sessionID}" if downstream else f"none derived from session {sessionID}"),
                  "lineage": title("Whole lineage", f"{count(lineage)} from {rawText}, including the above")}
        # what each button deletes: (session, with its downstream sessions) for each deletion, and every session that goes
        records = {record["sessionID"]: record for records in self.sessionCache.values() for record in records}
        children = [number for number in downstream if records.get(number, {}).get("parentID") == sessionID]
        self.storagePlan = {"session": ([(sessionID, bool(downstream))], [sessionID] + downstream),
                            "downstream": ([(child, True) for child in children], downstream),
                            "lineage": ([(raw, True)], lineage)}
        tips = {"session": f"Delete session {sessionID}" + (f" and the {count(downstream)} downstream of it (a session cannot be deleted while sessions derived from it remain)" if downstream else ""),
                "downstream": f"Delete the {count(downstream)} downstream of session {sessionID}, keeping it",
                "lineage": f"Delete all {count(lineage)} from {rawText}"}
        for key, (titleLabel, (linkedLabel, uniqueLabel), button) in page.rows.items():
            numbers = members[key]
            titleLabel.setText(titles[key])
            linkedLabel.setText(formatBytes(total(linkedFiles(numbers))))
            linkedLabel.setToolTip(f"Every file these sessions link, counted once ({len(linkedFiles(numbers)):,} files); derived sessions link most of their parent's files")
            uniqueLabel.setText(formatBytes(total(uniqueFiles(numbers))))
            uniqueLabel.setToolTip(f"Unique files, used by no session outside these ({len(uniqueFiles(numbers)):,}): what permanently removing these sessions, once deleted, would free")
            button.setEnabled(bool(numbers))
            button.setToolTip(tips[key] if numbers else "No sessions")
        database = result["database"]
        page.wholeNote.setText(f"Whole database: {formatBytes(database['sizeBytes'])} in {database['fileCount']:,} files")
        page.wholeNote.setToolTip("Every file stored in the database (not deleted), for every session")

        # the details: the session, those downstream, and the rest of the lineage, each session listed once with the files new in it
        known = {record["sessionID"]: (experiment, record) for experiment, records in self.sessionCache.items() for record in records}
        rest = [number for number in lineage if number != sessionID and number not in downstream]
        sections = ((f"This session: session {sessionID}", [sessionID]), (f"Downstream of session {sessionID}", downstream),
                    (f"The rest of the lineage from {rawText} (upstream and other branches)", rest))
        sessionBlocks = {number: self.storageSessionLines(number, known.get(number), files, newFiles, sizes, users) for number in set(lineage) | {sessionID}}
        # one column width for every session, so their sizes line up
        width = max([len(name) for block in sessionBlocks.values() for name in block[1]] + [len(item) - 3 for block in sessionBlocks.values() for _, _, items in block[1].values() for item, _ in items] + [len("Session metadata")])
        line = "─" * 56
        blocks = []
        for heading, numbers in sections:
            parts = [["\x1b[1m" + line, f"{heading} — {formatBytes(total(linkedFiles(numbers)))} total, {formatBytes(total(uniqueFiles(numbers)))} unique", line + "\x1b[0m"]]
            if not numbers: parts.append(["    No sessions."])
            parts += [self.storageSessionText(sessionBlocks[number], width) for number in numbers]
            blocks.append("\n".join(parts[0]) + "\n" + "\n\n".join("\n".join(part) for part in parts[1:]))
        page.text.setText(self.ansiToHtml("\n\n".join(blocks)))

    # =====================================================================
    @staticmethod
    def storageSessionLines(number, known, files, newFiles, sizes, users):
        """One session's part of the Storage details: (its heading lines, {kind: [count, bytes, [[item, bytes]]]}) for the files new in it (not linked by its parent)."""
        formatBytes = _pglCache.formatBytes
        # each file once (the same content can be linked under two names)
        linked = sorted(set(files.get(number, [])))
        new = newFiles.get(number, [])
        newIDs = {record["fileID"] for record in new}
        own = [fileID for fileID in linked if users.get(fileID, []) == [number]]
        experiment, record = known if known else (None, {})
        parentID = record.get("parentID")
        name = record.get("checkpointName") or ("raw" if record.get("origin") == "raw" else None)
        title = f"Session {number}" + (f" ({name})" if name else "") + (f" · {experiment}" if experiment else "") + (f" · {', '.join(record['subjects'])}" if record.get("subjects") else "")
        heading = [f"    {title} — links {len(linked):,} distinct files ({formatBytes(sum(sizes.get(fileID, 0) for fileID in linked))})",
                   f"        new in it: {len(newIDs):,} ({formatBytes(sum(sizes.get(fileID, 0) for fileID in newIDs))}) · unique: {len(own):,} ({formatBytes(sum(sizes.get(fileID, 0) for fileID in own))})"]
        carried = [fileID for fileID in linked if fileID not in newIDs]
        if parentID is not None and carried: heading.append(f"        carried over from session {parentID}: {len(carried):,} ({formatBytes(sum(sizes.get(fileID, 0) for fileID in carried))})")

        # the new files by kind, each run, scan or recording as one item (each derived or other file alone); long hashes shortened
        def kindOf(path):
            parts = path.split("/")
            if path in ("manifest.json", "history.json"): return "Session metadata", path
            if parts[0] == "runs" and len(parts) > 2: return "Behavioral runs", "/".join(parts[:2])
            if parts[:2] == ["mri", "scans"] and len(parts) > 3: return "MRI scans", "/".join(parts[:3])
            if parts[0] == "mri": return "MRI metadata", path
            if parts[0] == "mne" and len(parts) > 2: return "MEG/EEG recordings", "/".join(parts[:2])
            if parts[0] == "derived": return "Derived files", re.sub(r"[0-9a-f]{16,}", lambda match: match.group()[:8] + "…", path)
            return "Other files", path
        kinds = {}
        for entry in new:
            kind, item = kindOf(entry["name"])
            size = sizes.get(entry["fileID"], 0)
            counts = kinds.setdefault(kind, [0, 0, {}])
            counts[0] += 1; counts[1] += size
            counts[2][item] = counts[2].get(item, 0) + size
        return heading, {kind: [fileCount, size, sorted(items.items())] for kind, (fileCount, size, items) in kinds.items()}

    # =====================================================================
    @staticmethod
    def storageSessionText(block, width):
        """Lines for one session's part of the Storage details (from storageSessionLines), its kinds' column width lined up with the others'."""
        formatBytes = _pglCache.formatBytes
        heading, kinds = block
        lines = list(heading)
        order = ["Session metadata", "Behavioral runs", "MRI metadata", "MRI scans", "MEG/EEG recordings", "Derived files", "Other files"]
        # kinds and their items, each size in the same column
        width = max([width] + [len(item) - 3 for _, _, items in kinds.values() for item, _ in items])
        for kind in sorted(kinds, key=lambda name: order.index(name) if name in order else len(order)):
            fileCount, size, items = kinds[kind]
            lines.append(f"        {kind:<{width}}  {fileCount:>5}  {formatBytes(size):>9}")
            if len(items) > 1 or items[0][0] != kind:
                for item, itemSize in items: lines.append(f"            {item:<{width + 3}}  {formatBytes(itemSize):>9}")
        return lines

    # =====================================================================
    def deleteStorageGroup(self, key):
        """Delete one group of the Storage view (the session, those downstream of it, or the whole lineage), after asking; nothing is removed from storage."""
        if self.storagePlan is None or self.connectedPostgres is None: return
        deletions, sessions = self.storagePlan[key]
        if not deletions or not sessions: return
        what = {"session": f"session {self.storageShown}" + (f" and the {len(sessions) - 1} session{'s' if len(sessions) != 2 else ''} downstream of it" if len(sessions) > 1 else ""),
                "downstream": f"the {len(sessions)} session{'s' if len(sessions) != 1 else ''} downstream of session {self.storageShown}",
                "lineage": f"all {len(sessions)} session{'s' if len(sessions) != 1 else ''} of session {self.storageShown}'s lineage"}[key]
        if not self.confirmDeleteSessions(what, deletions, sessions): return
        for title, values, button in self.storagePage.rows.values(): button.setEnabled(False)
        self.storagePage.text.setText(self.ansiToHtml("Deleting…"))
        self.deleteSessions(deletions, sessions)

    # =====================================================================
    def deleteSessionFromMenu(self, record):
        """Delete… (a session's menu, for logins with the remove permission): the session, with the sessions downstream of it (a session
        cannot be deleted while sessions derived from it remain), after asking; nothing is removed from storage."""
        sessionID = record["sessionID"]
        if self.connectedPostgres is None: return
        # changes made here and not saved would go with it
        if sessionID in self.pendingEdits and not self.confirmLeavePending(): return
        _, _, downstream, _ = self.sessionLineage(sessionID)
        what = f"session {sessionID}" + (f" and the {len(downstream)} session{'s' if len(downstream) != 1 else ''} downstream of it" if downstream else "")
        deletions, sessions = [(sessionID, bool(downstream))], [sessionID] + downstream
        if not self.confirmDeleteSessions(what, deletions, sessions): return
        self.deleteSessions(deletions, sessions)

    # =====================================================================
    def confirmDeleteSessions(self, what, deletions, sessions):
        """Ask before deleting sessions (what: e.g. "session 12 and the 2 sessions downstream of it"; deletions: (session, with its
        downstream sessions) for each deletion; sessions: every session that goes). True if the answer was Delete."""
        database = self.databaseSelector.currentText()
        restore = ", ".join(f"pglDatabase.undeleteSession({target})" for target, _ in deletions)
        box = QMessageBox(QMessageBox.Warning, "Delete sessions",
                          f"Delete {what} from the database {database}?\n\nSessions: {', '.join(str(number) for number in sorted(sessions))}", parent=self)
        box.setInformativeText(
            "Deleting only marks these sessions as deleted: they stop appearing in lists and cannot be loaded, but their files stay in the "
            f"database's storage, and they can be undeleted ({restore}) until they are cleared.\n\n"
            "Clearing deleted sessions removes their files from storage for good. It is a separate step, taken by those allowed to "
            "remove data from the database (pglDatabase.cleanStorage(removeDeleted=True)), and cannot be undone.")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Cancel)
        box.button(QMessageBox.Yes).setText("Delete")
        return box.exec() == QMessageBox.Yes

    # =====================================================================
    def deleteSessions(self, deletions, sessions):
        """Delete sessions, after confirmDeleteSessions, on a thread (pglDatabase._changeSessionDeletionState for each deletion, refusing
        any session not among those asked about), then read them again (storageSessionsDeleted)."""
        approved = set(sessions)
        settingsName, generation = self.databaseSelector.currentText() or None, self.sessionGeneration

        def job():
            outcomes, problems = [], []
            with pglMessages.collectWarnings() as warnings:
                for target, withDownstream in deletions:
                    # the database's own list of what goes, checked against the sessions approved here (a session derived in an experiment not read here is not deleted unasked)
                    def confirm(sessionID, candidates, databaseLabel=None):
                        unasked = sorted(candidate["session_id"] for candidate in candidates if candidate["session_id"] not in approved)
                        if unasked: problems.append(f"Session {sessionID} has downstream sessions not shown here ({', '.join(map(str, unasked))}); nothing was deleted from it.")
                        return not unasked
                    try:
                        changed = pglDatabase._changeSessionDeletionState(target, deleted=True, deleteDownstreamSessions=withDownstream, settingsName=settingsName, confirm=confirm)
                    except Exception as error:
                        changed = None
                        problems.append(f"Could not delete session {target}: {pglMessages.formatError(error)}")
                    outcomes.append((target, changed))
            try:
                self.storageDeleted.emit(generation, outcomes, problems + list(warnings))
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        Thread(target=job, name="pglDeleteSessions", daemon=True).start()

    # =====================================================================
    @Slot(int, object, object)
    def storageSessionsDeleted(self, generation, outcomes, problems):
        """Sessions deleted (the Storage view, or Delete… in a session's menu): read the experiment's sessions again, so they show gone, and say what went wrong, if anything."""
        if generation != self.sessionGeneration: return
        deleted = [target for target, changed in outcomes if changed]
        if problems or not deleted:
            QMessageBox.warning(self, "Delete sessions", ("Deleted: " + ", ".join(map(str, deleted)) + "\n\n" if deleted else "Nothing was deleted.\n\n") + "\n\n".join(problems or ["The database made no change."]))
        if deleted:
            # the sessions are read again (lineages may cross experiments), and the graph redrawn without the deleted ones
            self.reloadExperiments()
        elif self.shownRun is not None and self.shownRun[2] == "storage":
            self.showStorage(self.storageShown, self.shownRun[1])

    # =====================================================================
    def runCacheClear(self, cache, areas):
        """Clear the cache (areas, or all) on a thread, then show it again."""
        for button in [row[2] for row in self.cacheGroupRows.values()] + [self.clearCacheButton]: button.setEnabled(False)
        self.cacheText.setText(self.ansiToHtml("Clearing…"))
        sessionID = self.cacheShown
        def job():
            try:
                freed = cache.clear(areas)
                pglMessages.message(f"Cleared {_pglCache.formatBytes(freed)} from the cache in {cache.root}.")
            except Exception as error:
                pglMessages.warning(f"Could not clear the cache in {cache.root}: {pglMessages.formatError(error)}")
            self.readCacheJob(self.sessionGeneration, sessionID, cache)
        Thread(target=job, name="pglCacheClear", daemon=True).start()

    # =====================================================================
    def sessionViewProblem(self, sessionID, mode):
        """Why a session view does not apply to this session (its dropdown item is grayed out), or "".

        session.mri.print() needs MRI scans; session.printScanRunMatches()
        and displayScanRunMapping() need scans matched to runs, which shows
        as soon as that is known.
        """
        if mode not in ("mri", "matches", "mapping"): return ""
        if not self.hasScans(sessionID): return f"Session {sessionID} has no MRI scans."
        if mode in ("matches", "mapping") and self.scanMatchState.get(sessionID) is False: return f"Session {sessionID} has no scans matched to runs."
        return ""

    # =====================================================================
    def updateSessionViews(self, sessionID):
        """Gray out the session views that do not apply to this session, and find out (once) whether its scans match runs."""
        model = self.sessionViewSelector.model()
        for index in range(self.sessionViewSelector.count()):
            if self.sessionViewSelector.itemData(index) is None: continue  # the separator
            model.item(index).setEnabled(not self.sessionViewProblem(sessionID, self.sessionViewSelector.itemData(index)))
        if self.hasScans(sessionID) and sessionID not in self.scanMatchState and sessionID not in self.readingScanMatches and self.connectedPostgres is not None:
            self.readingScanMatches.add(sessionID)
            Thread(target=self.readScanMatchStateJob, args=(self.sessionGeneration, sessionID, self.connectedPostgres), name="pglDatabaseScanMatches", daemon=True).start()

    # =====================================================================
    def readScanMatchStateJob(self, generation, sessionID, postgres):
        """Thread: whether the session's recorded scan summaries match any scan to a run (None if not recorded yet)."""
        try:
            state = pglDatabase._readScanMatchState(postgres, sessionID)
        except Exception as error:
            pglMessages.warning(f"Could not read the scan/run matches of session {sessionID}: {pglMessages.formatError(error)}", level=1)
            state = None
        try:
            self.scanMatchesKnown.emit(generation, sessionID, state)
        except RuntimeError:
            pass  # The viewer closed while the database was responding.

    # =====================================================================
    @Slot(int, object, object)
    def receiveScanMatchState(self, generation, sessionID, state):
        """Whether a session's scans match runs is known (state None: still unknown): update its dropdown if it is shown."""
        if generation != self.sessionGeneration: return
        waiting = sessionID in self.readingScanMatches
        self.readingScanMatches.discard(sessionID)
        # a read that found no summaries does not undo what the loaded session showed
        if state is not None or self.scanMatchState.get(sessionID) is None: self.scanMatchState[sessionID] = state
        if self.shownRun is None or self.shownRun[:2] != (sessionID, None): return
        self.updateSessionViews(sessionID)
        # a scan/run match view waiting for this, or one that no longer applies (there are no matches): show it now
        mode = self.shownRun[2]
        if (waiting and mode in ("matches", "mapping")) or self.sessionViewProblem(sessionID, mode): self.showView(sessionID, None)

    # =====================================================================
    def preloadIfShown(self, generation, sessionID, settingsName):
        """Load a session ahead (preloadSessionJob) if it, or one of its runs, is still shown."""
        if generation != self.sessionGeneration or self.shownRun is None or self.shownRun[0] != sessionID: return
        self.sessionWorkers.submit(sessionID, _pglSessionWorker.TASKS, partial(self.preloadSessionJob, generation, sessionID, settingsName))
        # a run's Summary: then its Recording section (read from the loaded session, as the database does not keep it)
        key = self.shownRun
        if self.viewKind(key[1]) == "run" and key[2] == "summary": self.sessionWorkers.submit(sessionID, _pglSessionWorker.TASKS, partial(self.makeRunRecordingJob, generation, key, settingsName))

    # =====================================================================
    def makeRunRecordingJob(self, generation, key, settingsName):
        """Worker: the Recording section a run's Summary ends with (runRecordingBlocks), from its session, loaded ahead (preloadIfShown)."""
        sessionID, runIndex, _ = key
        if generation != self.sessionGeneration or self.shownRun != key: return
        try:
            session = self.workerSession(generation, sessionID, settingsName)
            with pglMessages.collectWarnings(), _pglThreadOutput.capture(StringIO()):
                blocks = self.runRecordingBlocks(session, runIndex, full=False)
        except Exception:
            return  # the session could not be loaded or read: the views that need it say why
        if (sessionID, runIndex) not in self.runModes: self.emitRunModes(generation, session, sessionID, runIndex)
        try:
            self.runRecordingReady.emit(generation, key, blocks)
        except RuntimeError:
            pass  # The viewer closed meanwhile.

    # =====================================================================
    @Slot(int, object, object)
    def receiveRunRecording(self, generation, key, blocks):
        """A run Summary's Recording section is ready: kept with the Summary (after what it prints), and shown if it is."""
        if generation != self.sessionGeneration: return
        self.runViews[(*key, "recording")] = blocks
        view = self.runViews.get(key)
        if view is None or view.get("problem"): return
        self.runViews[key] = view = {**view, "after": blocks}
        if self.shownRun == key and self.displayedKey == key:
            scrolled = self.runDisplay.verticalScrollBar().value()
            self.displayView(key, view)
            self.runDisplay.verticalScrollBar().setValue(scrolled)

    # =====================================================================
    @staticmethod
    def runViewModes(run):
        """Worker: which of the optional run views (OPTIONAL_RUN_VIEWS) a loaded run has: "code" if code was saved for one of its
        tasks, "stimuli" if one has a stimulus database or its recording showed movies (or does not say: runs saved before it was
        summarized), "recording" if it has a recording, "eye" if it has an eye tracker's recording, and "calibrations" if display
        calibrations were chosen for it."""
        modes, tasks = set(), list(run.tasks or [])
        with pglMessages.collectWarnings(), _pglThreadOutput.capture(StringIO()):
            for task in tasks:
                try:
                    if task.getSource() is not None:
                        modes.add("code")
                        break
                except Exception:
                    continue
            if any(getattr(task, "stimulusDatabase", None) is not None for task in tasks): modes.add("stimuli")
            if run._eyeTrackerFile() is not None: modes.add("eye")
            summary = run.recordingSummary(read=False)
            if summary is not None:
                modes.add("recording")
                movies = summary.get("movies") or {}
                if not summary.get("contentsKnown") or movies.get("files") or movies.get("playbacks") or movies.get("draws"): modes.add("stimuli")
            try:
                if any(name and name != "None" for name in (getattr(run._getSavedState(), "calibrations", None) or {}).values()): modes.add("calibrations")
            except Exception:
                modes.add("calibrations")  # not known: listed, and its view says
        return modes

    # =====================================================================
    def emitRunModes(self, generation, session, sessionID, runIndex):
        """Worker: send which optional views a loaded run has (runViewModes) to receiveRunModes."""
        try:
            modes = self.runViewModes(session.runs[runIndex])
        except Exception:
            return  # not known: its dropdown keeps listing every view
        try:
            self.runModesKnown.emit(generation, (sessionID, runIndex), modes)
        except RuntimeError:
            pass  # The viewer closed meanwhile.

    # =====================================================================
    @Slot(int, object, object)
    def receiveRunModes(self, generation, key, modes):
        """The optional views a run has are known: its dropdown lists only those (if it is shown), and a view it does not have gives way to its Summary."""
        if generation != self.sessionGeneration: return
        self.runModes[key] = set(modes)
        shown = self.shownRun
        if shown is None or shown[:2] != key: return
        if shown[2] in self.OPTIONAL_RUN_VIEWS and shown[2] not in modes: self.showView(*key)
        else: self.updateRunViews(*key)

    # =====================================================================
    def updateRunViews(self, sessionID, runIndex):
        """List in the run view dropdown only the views the run has (runModes: until its session is loaded, every view), with a separator
        only between groups that each list something."""
        selector, modes = self.runViewSelector, self.runModes.get((sessionID, runIndex))
        view, model = selector.view(), selector.model()
        # the groups between separators: (the separator's row, or None for the first; the rows of its views)
        groups, separator, rows = [], None, []
        for row in range(selector.count()):
            if selector.itemData(row) is None:
                groups.append((separator, rows))
                separator, rows = row, []
            else: rows.append(row)
        groups.append((separator, rows))
        listedBefore = False
        for separator, rows in groups:
            listed = 0
            for row in rows:
                hidden = modes is not None and selector.itemData(row) in self.OPTIONAL_RUN_VIEWS and selector.itemData(row) not in modes
                view.setRowHidden(row, hidden)
                model.item(row).setEnabled(not hidden)
                listed += not hidden
            if separator is not None: view.setRowHidden(separator, not (listed and listedBefore))
            listedBefore = listedBefore or bool(listed)

    # =====================================================================
    def runViewFor(self, sessionID, runIndex):
        """The view to show a run in: the one last chosen, or its Summary if the run does not have that one (runModes). The dropdown
        lists the run's views (updateRunViews) and is set to it, without changing the choice remembered."""
        wanted = self.preferences.value("runView") or self.runViewSelector.currentData() or "summary"
        # the Movies view is now part of Stimuli
        if wanted == "movies": wanted = "stimuli"
        modes = self.runModes.get((sessionID, runIndex))
        mode = "summary" if modes is not None and wanted in self.OPTIONAL_RUN_VIEWS and wanted not in modes else wanted
        self.updateRunViews(sessionID, runIndex)
        index = self.runViewSelector.findData(mode)
        if index < 0: mode, index = "summary", self.runViewSelector.findData("summary")
        with QSignalBlocker(self.runViewSelector): self.runViewSelector.setCurrentIndex(index)
        return mode

    # =====================================================================
    def chooseRunView(self, mode):
        """Show the shown run in another view (a button's ("runView", mode)): its dropdown set to it (changeView shows it)."""
        index = self.runViewSelector.findData(mode)
        if index >= 0 and self.runViewSelector.currentIndex() != index: self.runViewSelector.setCurrentIndex(index)

    # =====================================================================
    def changeView(self, kind):
        """A view dropdown changed (kind "session", "run" or "scan"): remember it and show the shown session, run or scan that way."""
        self.preferences.setValue(f"{kind}View", self.viewSelector(kind).currentData())
        if self.shownRun is not None and self.viewKind(self.shownRun[1]) == kind: self.showView(*self.shownRun[:2])

    # =====================================================================
    def makeSummaryViewJob(self, generation, key, postgres, scan=None):
        """Thread: capture a session's, run's or scan's overview printed from the database.

        Uses pglDatabase._printSessionOverview, _printRunOverview or
        _printScanOverview; for a scan, scan is (its summary already at hand
        or None, the time zone to show its time in).
        """
        sessionID, runIndex, _ = key
        kind = self.viewKind(runIndex)
        output, problem = StringIO(), ""
        try:
            with pglMessages.collectWarnings() as warnings, _pglThreadOutput.capture(output):
                if kind == "scan":
                    scanSummary, zone = scan
                    printed = (postgres is not None or scanSummary is not None) and pglDatabase._printScanOverview(postgres, sessionID, runIndex[1], summary=scanSummary, zone=zone)
                    if not printed and not warnings: problem = f"Scan {runIndex[1]} of session {sessionID} has no summary yet."
                else:
                    printed = postgres is not None and (pglDatabase._printSessionOverview(postgres, sessionID) if runIndex is None else pglDatabase._printRunOverview(postgres, sessionID, runIndex))
                    if printed and runIndex is None: pglDatabase._printNotesSummary(postgres, sessionID)
                if not printed and not problem: problem = warnings[-1] if warnings else f"Could not read session {sessionID} from the database."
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
        kind = self.viewKind(runIndex)
        output, figures, problems = StringIO(), [], []
        # the run's optional views, so its dropdown lists only those it has
        if kind == "run" and (sessionID, runIndex) not in self.runModes: self.emitRunModes(generation, session, sessionID, runIndex)
        if kind == "scan":
            # every parameter the scan's metadata records, or its recorded DICOM header, without reading its image file
            try:
                with _pglThreadOutput.capture(output):
                    if mode == "dicom": session.mri.printDicom(runIndex[1])
                    else: session.mri.print(scanNum=runIndex[1], verbose=True, readHeaders=False)
            except Exception as error:
                output.write(f"\n\x1b[31mCould not print scan {runIndex[1]}: {pglMessages.formatError(error)}\x1b[0m\n")
            self.runShown.emit(generation, key, {"figures": [], "problem": "", "printed": output.getvalue()})
            return
        if kind == "session" and mode == "mapping":
            # the scan/run timelines, drawn into the pane rather than a window of their own (from the scans' stored metadata)
            from matplotlib.figure import Figure
            figure, problem = Figure(figsize=(9, 10)), ""
            try:
                with _pglThreadOutput.capture(output), self.displayLock:
                    session.displayScanRunMapping(fig=figure, readHeaders=False)
            except Exception as error:
                figure, problem = None, f"Could not display the scan/run matches of session {sessionID}: {pglMessages.formatError(error)}"
            self.runShown.emit(generation, key, {"figures": [(figure, 4)] if figure is not None else [], "problem": problem, "printed": output.getvalue()})
            return
        if kind == "session" and mode in ("history", "historyProducts"):
            # the actions that made this checkpoint, from its saved history (with the products each made)
            try:
                with _pglThreadOutput.capture(output):
                    session.history(showProducts=mode == "historyProducts")
            except Exception as error:
                output.write(f"\n\x1b[31mCould not print the history of session {sessionID}: {pglMessages.formatError(error)}\x1b[0m\n")
            self.runShown.emit(generation, key, {"figures": [], "problem": "", "printed": output.getvalue()})
            return
        if kind == "session" and mode in ("mri", "matches"):
            # the session's MRI scans (without opening their files), or how its scans match its runs
            try:
                with _pglThreadOutput.capture(output):
                    if session.mri is None or not session.mri.scans: print(f"Session {sessionID} has no MRI scans.")
                    elif mode == "mri": session.mri.print(readHeaders=False)
                    else: session.printScanRunMatches()
            except Exception as error:
                output.write(f"\n\x1b[31mCould not print the MRI scans of session {sessionID}: {pglMessages.formatError(error)}\x1b[0m\n")
            self.runShown.emit(generation, key, {"figures": [], "problem": "", "printed": output.getvalue()})
            return
        target = session if runIndex is None else session.runs[runIndex]
        name = f"session {sessionID}" if runIndex is None else f"run {runIndex}"
        if kind == "run" and mode == "settings":
            # the settings saved with the run, shown in their dialogs (built on the GUI thread, see viewPage)
            try:
                sections, problem = self.runSettings(target), ""
            except Exception as error:
                sections, problem = [], f"Could not read the settings of run {runIndex}: {pglMessages.formatError(error)}"
            if not sections and not problem: problem = f"Run {runIndex} has no saved settings."
            self.runShown.emit(generation, key, {"figures": [], "problem": problem, "printed": "", "settings": sections})
            return
        if kind == "run" and mode == "code":
            # the code of each of its tasks, as saved with the run (shown one at a time, see viewPage)
            try:
                tasks, problem = self.runTaskCode(target), ""
            except Exception as error:
                tasks, problem = [], f"Could not read the task code of run {runIndex}: {pglMessages.formatError(error)}"
            if not tasks and not problem: problem = f"Run {runIndex} has no tasks."
            self.runShown.emit(generation, key, {"figures": [], "problem": problem, "printed": "", "code": tasks})
            return
        if kind == "run" and mode == "calibrations":
            # the display calibrations saved with the run: a summary, then each one's printout and plots
            try:
                sections, problem = self.runCalibrations(target, runIndex), ""
            except Exception as error:
                sections, problem = [], f"Could not read the calibrations of run {runIndex}: {pglMessages.formatError(error)}"
            self.runShown.emit(generation, key, {"figures": [], "problem": problem, "printed": "", "sections": sections})
            return
        if kind == "run" and mode == "stimuli":
            # the images each task with a stimulus database showed, trial by trial (see stimulusPage)
            # times in the run's own time zone (from when it started), as the run boxes show them
            started = getattr(getattr(target, "data", None), "startDateTime", None)
            if isinstance(started, str):
                try: started = datetime.fromisoformat(started)
                except ValueError: started = None
            zone = started.tzinfo if isinstance(started, datetime) and started.tzinfo is not None else next((record["startDateTime"].tzinfo for record in self.runCache.get(sessionID, []) if record.get("startDateTime") is not None), None)
            problems = []
            try:
                tasks = self.runStimuli(target)
            except Exception as error:
                tasks = []
                problems.append(f"Could not read the image stimuli of run {runIndex}: {pglMessages.formatError(error)}")
            # the movies, from the recording (it says which were shown, when, and for how long), below the images
            movies, movieDatabases = [], target._movieDatabases()
            summary = target.recordingSummary(read=False)
            shown = (summary or {}).get("movies") or {}
            if summary is not None and (not summary.get("contentsKnown") or shown.get("files") or shown.get("playbacks") or shown.get("draws")):
                try:
                    with pglMessages.collectWarnings() as warned, _pglThreadOutput.capture(output): movies = self.runShownMovieBlocks(target, runIndex)
                    if not movies and movieDatabases: problems.append(" ".join(str(warning) for warning in warned) or f"Run {runIndex}'s recording shows no movies.")
                except Exception as error:
                    problems.append(f"Could not show the movies of run {runIndex}: {pglMessages.formatError(error)}")
            elif movieDatabases: problems.append(f"Run {runIndex} showed movies ({', '.join(task.settings.taskName for task, _ in movieDatabases)}), but has no recording (recording.h5) to say which frames were shown when, so they cannot be shown frame by frame.")
            if not tasks and not movies and not problems: problems.append(f"None of run {runIndex}'s tasks saved a stimulus database (task.stimulusDatabase), and its recording shows no movies, so there are no stimuli to show.")
            view = {"figures": [], "problem": " ".join(problems), "printed": "", "stimuli": tasks, "zone": zone}
            # with images, the movies go below them; else they are the view
            view.update({"after": movies} if tasks else {"blocks": movies})
            self.runShown.emit(generation, key, view)
            return
        if kind == "run" and mode == "eye":
            # the run's eye tracking: what was recorded, and the standard plots of its events (session.eye)
            blocks, problem = [], ""
            try:
                with pglMessages.collectWarnings(), _pglThreadOutput.capture(output): blocks = self.runEyeBlocks(session, runIndex)
            except Exception as error:
                problem = f"Could not show the eye tracking of run {runIndex}: {pglMessages.formatError(error)}"
            self.runShown.emit(generation, key, {"figures": [], "problem": problem, "printed": "", "blocks": blocks})
            return
        if kind == "run" and mode == "recording":
            # what the run's recording holds
            blocks, problem = [], ""
            try:
                with pglMessages.collectWarnings(), _pglThreadOutput.capture(output): blocks = self.runRecordingBlocks(session, runIndex, full=True)
            except Exception as error:
                problem = f"Could not show the recording of run {runIndex}: {pglMessages.formatError(error)}"
            self.runShown.emit(generation, key, {"figures": [], "problem": problem, "printed": "", "blocks": blocks})
            return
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
    @staticmethod
    def runSettings(run):
        """Worker: the settings saved with a run, as [(heading, settings)] for the Settings view: its experiment's, PGL's, the display it ran on, and each task's settings and parameters.

        Reads them here, off the GUI thread, since the run loads them when first used.
        A task's parameters keep their values outside their traits, so each is
        what its print() prints (a str) rather than its settings.
        """
        from .pglSettings import pglTraitSettings
        sections = []
        for heading, settings in run._settingsSections():
            if isinstance(settings, pglTraitSettings):
                sections.append((heading, settings))
                continue
            output = StringIO()
            try:
                with _pglThreadOutput.capture(output): settings.print()
            except Exception as error:
                output.write(f"Could not print it: {pglMessages.formatError(error)}")
            sections.append((heading, output.getvalue()))
        return sections

    # =====================================================================
    @staticmethod
    def runTaskCode(run):
        """Worker: each of a run's tasks with the code saved for it, as [{"name", "main", "source" (None if none was saved), "note" (why not), "classLine"}] for the Task code view.

        The code is checked against the SHA-256 recorded when it was saved (as
        task.printSource does). classLine is the line number (from 1) where the
        task's class is defined in it, or None if it cannot be found.
        """
        tasks = []
        for index, task in enumerate(run.tasks or []):
            settings = getattr(task, "settings", None)
            entry = {"name": getattr(settings, "taskName", "") or f"Task {index}", "main": bool(getattr(settings, "isMainTask", False)), "source": None, "note": "", "classLine": None}
            with pglMessages.collectWarnings() as warnings, _pglThreadOutput.capture(StringIO()):
                try:
                    info = task.getSource()
                    if info is not None: entry["source"], entry["classLine"] = info["source"], info["classLine"]
                except Exception as error:
                    entry["note"] = f"Could not read the code saved for {entry['name']}: {pglMessages.formatError(error)}"
            if entry["source"] is None and not entry["note"]:
                entry["note"] = f"No code was saved for {entry['name']} with this run (runs saved before PGL kept task code have none)." if not warnings or "No saved task source" in warnings[-1] else warnings[-1]
            tasks.append(entry)
        return tasks

    # =====================================================================
    def scrollToCodeLine(self, code, line, nLines, attempts=5):
        """Scroll the pane so a line of the code shown in code (a QLabel of nLines lines) is at its top (as far as the code goes), once its page is laid out."""
        try:
            page = self.runDisplay.widget()
            if page is None or not page.isAncestorOf(code): return
        except RuntimeError:
            return  # the page has been replaced
        bar = self.runDisplay.verticalScrollBar()
        margins = code.contentsMargins()
        textHeight = code.height() - margins.top() - margins.bottom()
        if (bar.maximum() == 0 or textHeight <= 0) and attempts > 0:
            QTimer.singleShot(50, partial(self.scrollToCodeLine, code, line, nLines, attempts - 1))
            return
        lineHeight = textHeight / max(nLines, 1)
        # the line's top, with a little space above it (the scroll bar stops at the end of the code)
        y = code.mapTo(page, QPoint(0, 0)).y() + margins.top() + (line - 1) * lineHeight
        bar.setValue(int(y - 6))

    # =====================================================================
    def runEyeBlocks(self, session, runIndex):
        """Worker: a run's eye tracking (session.eye), as blocks for its Eye tracking view: what was recorded and where its events
        come from (pglEye.getInfo, infoLines), then the standard plots of its events (pglEye.summaryFigure)."""
        import warnings
        import matplotlib
        import matplotlib.pyplot as plt

        eye = session.eye
        if eye is None or runIndex not in eye.getRuns(): return [{"type": "problem", "text": f"Run {runIndex} has no eye tracking."}]
        info = eye.getInfo(runIndex)
        blocks = [{"type": "header", "text": "Eye tracking"}, {"type": "facts", "rows": [(label, str(value)) for label, value in eye.infoLines(info) if label != "Run"]}]
        with self.displayLock, warnings.catch_warnings(), matplotlib.rc_context({"figure.max_open_warning": 0}):
            warnings.simplefilter("ignore", UserWarning)
            figure = plt.figure(figsize=(8, 25))
            try:
                # one plot below another, readable at any width of the pane
                eye.summaryFigure(runIndex, fig=figure, columns=1)
            finally:
                plt.close(figure)  # the pane keeps it; pyplot need not
        if not info["eventCounts"]: return blocks + [{"type": "problem", "text": f"Run {runIndex} has no eye-movement events: {info['events']['description']}."}]
        blocks += [{"type": "header", "text": "Events"}, {"type": "figures", "figures": [(figure, 9.0)]}]
        return blocks

    # =====================================================================
    def runCalibrations(self, run, runIndex):
        """Worker: the display calibrations saved with a run (in its calibrations/ folder), as sections for the Calibrations view.

        Returns [{"heading", "printed", "figures" [(figure, nRows)], "problem"}]:
        first a summary (run.getDisplayCalibrations().print()), then each
        calibration's print() and display(), with a section for each further
        view it lists in getDisplayViews() (gamma validations, bit depth,
        channel curves, color and image validations): what
        pglDisplayCalibrations.print(verbose=True) and display() show, with
        headings.
        """
        import warnings
        import matplotlib
        import matplotlib.pyplot as plt

        types = (("luminance", "Luminance calibration"), ("spectrum", "Spectral calibration"), ("temporal", "Temporal calibration"))
        output = StringIO()
        with _pglThreadOutput.capture(output), pglMessages.collectWarnings():
            calibrations = run.getDisplayCalibrations()
            loaded = {"luminance": calibrations.luminance, "spectrum": calibrations.spectrum, "temporal": calibrations.temporal}
        chosen = calibrations.names
        if not any(loaded.values()):
            selected = ", ".join(f"{calibrationType} {name}" for calibrationType, name in chosen.items())
            why = f"Its state names {selected}, but no copies are in its calibrations/ folder." if selected else "Its display had no calibrations selected, or it was saved before PGL kept a copy of them with each run (December 12, 2026)."
            return [{"heading": "", "printed": "", "figures": [], "problem": f"Run {runIndex} saved no display calibrations. {why}"}]

        # the summary: which calibration of each type the run used, how drawn colors convert, and the conversions available
        summary = StringIO()
        with _pglThreadOutput.capture(summary), pglMessages.collectWarnings():
            try:
                calibrations.print()
            except Exception as error:
                print(f"Could not summarize the calibrations: {pglMessages.formatError(error)}")
        sections = [{"heading": "Summary", "printed": summary.getvalue(), "figures": [], "problem": ""}]

        # each calibration: what it prints, then its plots, then each further view it has (validations, bit depth, channel curves)
        def draw(calibration, view):
            # its plots for one view, with what drawing them prints (pyplot here draws without windows: see main)
            printed, figures, problem = StringIO(), [], ""
            with _pglThreadOutput.capture(printed), pglMessages.collectWarnings():
                try:
                    with self.displayLock, warnings.catch_warnings(), matplotlib.rc_context({"figure.max_open_warning": 0}):
                        warnings.simplefilter("ignore", UserWarning)
                        before = set(plt.get_fignums())
                        figure = plt.figure(figsize=(10, 6))
                        if view is None: calibration.display(fig=figure)
                        else: calibration.display(fig=figure, view=view)
                        drawn = [figure] + [plt.figure(number) for number in plt.get_fignums() if number not in before and plt.figure(number) is not figure]
                        for each in drawn: plt.close(each)  # the pane keeps them; pyplot need not
                    figures = [(each, max(0.8, 2.3 * each.get_figheight() / each.get_figwidth())) for each in drawn if each.axes]
                except Exception as error:
                    problem = f"Could not plot it: {pglMessages.formatError(error)}"
            return printed.getvalue(), figures, problem

        for calibrationType, label in types:
            calibration = loaded[calibrationType]
            if calibration is None: continue
            name = chosen.get(calibrationType)
            heading = f"{label}: {name}" if name else label
            printed, problem = StringIO(), ""
            with _pglThreadOutput.capture(printed), pglMessages.collectWarnings():
                try: calibration.print()
                except Exception as error: problem = f"Could not print it: {pglMessages.formatError(error)}"
            try:
                views = list(calibration.getDisplayViews()) if hasattr(calibration, "getDisplayViews") else []
            except Exception as error:
                views, problem = [], (problem + "\n" if problem else "") + f"Could not list its views: {pglMessages.formatError(error)}"
            # the calibration itself, then (e.g.) "gamma 2.2 validation", "bit depth", "color validation" under headings of their own
            drawnPrinted, figures, drawProblem = draw(calibration, None)
            # a temporal calibration's display() repeats the timing report its print() showed
            if calibrationType == "temporal": drawnPrinted = ""
            sections.append({"heading": heading, "printed": printed.getvalue() + drawnPrinted, "figures": figures, "problem": "\n".join(text for text in (problem, drawProblem) if text)})
            for view in views:
                if view == "calibration": continue
                drawnPrinted, figures, drawProblem = draw(calibration, view)
                sections.append({"heading": f"{heading}, {view}", "printed": drawnPrinted, "figures": figures, "problem": drawProblem})
        return sections

    # =====================================================================
    @staticmethod
    def runStimuli(run):
        """Worker: each of a run's tasks with a stimulus database (task.stimulusDatabase), for the Stimuli view.

        Movie databases (pglMovieDatabase) are left out: the Stimuli view shows their movies frame by frame from
        the recording (runShownMovieBlocks).

        Returns [{"name", "main", "database", "header" (what print() would
        say about it), "trials" [{"trialNum", "stimulusNum", "blank", "name",
        "source", "status", "completedAt", "elapsed", "presentation" (this
        trial's showing of its stimulus and how many times the run showed
        it: (1, 2), ...)}]}]. Reads the first image (for its size); the
        viewer loads the rest.
        """
        from .pglImage import pglMovieDatabase
        tasks = []
        for index, task in enumerate(run.tasks or []):
            database = getattr(task, "stimulusDatabase", None)
            if database is None or isinstance(database, pglMovieDatabase): continue
            settings = getattr(task, "settings", None)
            name = getattr(settings, "taskName", "") or f"Task {index}"
            main = bool(getattr(settings, "isMainTask", False))
            trials = list(database.trials or [])

            def sourceOf(stimulus):
                """Where a stimulus came from, e.g. "imgBrick 134" (its dataset and index in the original file)."""
                info = dict(getattr(stimulus, "sourceInfo", None) or {})
                if info.get("datasetPath") is not None and info.get("imageIndex") is not None: return f"{info['datasetPath']} {info['imageIndex']}"
                if info.get("filename"): return os.path.basename(str(info["filename"]))
                return ""

            times = database._completionTimes()
            first = next((time for time in times if time is not None), None)
            records = [{"trialNum": trial.trialNum, "stimulusNum": trial.stimulusNum, "blank": trial.isBlank,
                        "name": "" if trial.isBlank or trial.stimulus is None else trial.stimulus.name,
                        "source": "" if trial.isBlank or trial.stimulus is None else sourceOf(trial.stimulus),
                        "status": trial.status, "completedAt": trial.completedAt,
                        "elapsed": (time - first).total_seconds() if time is not None and first is not None else None}
                       for trial, time in zip(trials, times)]
            # which showing of its stimulus each trial was, of how many
            for record, presentation in zip(records, database._presentations()):
                if presentation is not None: record["presentation"] = presentation

            # the header: the task, then what the database's print() shows (what was saved, how the trials used it, where the images came from)
            with _pglThreadOutput.capture(StringIO()): lines = [("Task", f"{name} (main task)" if main else name)] + database._summaryLines()
            # how PGL was set to convert the images' colors to the display (settings saved with the run)
            runSettings = getattr(run, "settings", None)
            if runSettings is not None:
                names = ("colorManagement", "imageColorProfile", "imageGamma")
                missing = [name for name in names if name in pglSerialize.missingFields(runSettings)]
                if len(missing) == len(names): lines.append(("Shown with", "color settings not recorded (the run was saved before PGL had colorManagement, imageColorProfile and imageGamma)"))
                else: lines.append(("Shown with", ", ".join(f"{name} {'not recorded' if name in missing else getattr(runSettings, name, '?')}" for name in names)))
            width = max(len(label) for label, _ in lines)
            header = "\n".join(f"  {label:<{width}} : {text}" for label, text in lines)
            tasks.append({"name": name, "main": main, "database": database, "header": header, "trials": records})
        return tasks

    # =====================================================================
    def addTaskChooser(self, layout, tasks, remembered, what, show):
        """Add a dropdown of a view's tasks to a page's layout (a heading if there is only one), calling show(index) when one is chosen.

        Returns the index to show first: the task last chosen in this view
        (the viewer attribute named by remembered) if the run has one of that
        name, else its main task, else its first.
        """
        names = [entry["name"] for entry in tasks]
        chosen = names.index(getattr(self, remembered)) if getattr(self, remembered) in names else next((index for index, entry in enumerate(tasks) if entry["main"]), 0)
        if len(tasks) > 1:
            row = QHBoxLayout()
            row.setContentsMargins(8, 6, 8, 0)
            label = QLabel("Task")
            label.setObjectName("runPrint")
            label.setProperty("copySkip", True)
            row.addWidget(label)
            selector = QComboBox()
            for entry in tasks: selector.addItem(f"{entry['name']} (main task)" if entry["main"] else entry["name"])
            selector.setCurrentIndex(chosen)
            selector.setToolTip(f"The task whose {what} is shown")
            def choose(index):
                if index < 0: return
                setattr(self, remembered, names[index])
                show(index)
            selector.currentIndexChanged.connect(choose)
            row.addWidget(selector)
            row.addStretch()
            layout.addLayout(row)
        else:
            heading = QLabel(f"{tasks[0]['name']} (main task)" if tasks[0]["main"] else tasks[0]["name"])
            heading.setObjectName("cacheHeading")
            heading.setContentsMargins(8, 6, 8, 0)
            layout.addWidget(heading)
        return chosen

    # =====================================================================
    def stimulusPage(self, tasks, layout, zone):
        """Add the Stimuli view's contents to a page's layout: a dropdown of the tasks (if more than one has stimuli), the chosen task's header, then its trials' images."""
        holder = QWidget()
        holderLayout = QVBoxLayout(holder)
        holderLayout.setContentsMargins(0, 0, 0, 0)
        holderLayout.setSpacing(6)

        def show(index):
            # a new header and viewer for the task (the old ones go, and their image thread with them)
            while holderLayout.count():
                widget = holderLayout.takeAt(0).widget()
                if widget is not None: widget.deleteLater()
            entry = tasks[index]
            header = QLabel(self.ansiToHtml(entry["header"]))
            header.setObjectName("runPrint")
            header.setTextFormat(Qt.RichText)
            header.setTextInteractionFlags(Qt.TextSelectableByMouse)
            header.setContentsMargins(8, 0, 8, 0)
            holderLayout.addWidget(header)
            if entry["trials"]: holderLayout.addWidget(_pglStimulusViewer(entry["database"], entry["trials"], zone))
            else:
                note = QLabel("No trials were recorded for these stimuli.")
                note.setObjectName("runProblem")
                note.setContentsMargins(8, 0, 8, 0)
                holderLayout.addWidget(note)

        chosen = self.addTaskChooser(layout, tasks, "stimulusTaskName", "stimuli", show)
        layout.addWidget(holder)
        show(chosen)

    # =====================================================================
    @staticmethod
    def codeHtml(source, firstLine=1):
        """Python source as rich text: highlighted (pygments, github-dark), with line numbers (from firstLine: e.g. where it is in its file)."""
        from pygments import highlight
        from pygments.formatters import HtmlFormatter
        from pygments.lexers import PythonLexer
        # the formatter closes each line's spans before its newline, so numbers can go in front of each line
        formatted = highlight(source, PythonLexer(stripnl=False), HtmlFormatter(noclasses=True, nobackground=True, nowrap=True, style="github-dark"))
        lines = formatted.rstrip("\n").split("\n")
        width = len(str(len(lines) + firstLine - 1))
        numbered = "\n".join(f'<span style="color: #6e7681;">{number:>{width}}</span>   {line}' for number, line in enumerate(lines, start=firstLine))
        return _pglTextSizes(f'<pre style="font-family: Menlo, Monaco, monospace; font-size: 12px;">{numbered}</pre>')

    # =====================================================================
    def openProductIn(self, button, target):
        """A product's Open in button (("openIn", index, productID, viewer)): open it there with product.openIn, on the session's worker
        (retrieving its files may take a while); the button says so meanwhile, and what went wrong is shown (receiveProductOpened)."""
        sessionID = self.historyShown
        if sessionID is None or target in self.openingProducts: return
        self.openingProducts[target] = (button, button.text())
        button.setText(f"Opening in {target[3]}…")
        button.setEnabled(False)
        settingsName = self.databaseSelector.currentText() or None
        self.sessionWorkers.submit(sessionID, _pglSessionWorker.SHOW, partial(self.openProductJob, self.sessionGeneration, sessionID, target, settingsName))

    # =====================================================================
    def openProductJob(self, generation, sessionID, target, settingsName):
        """Worker: open the product in the viewer target names (product.openIn), then say what went wrong ("" if nothing) to receiveProductOpened."""
        problem = ""
        try:
            session = self.workerSession(generation, sessionID, settingsName)
            with pglMessages.collectWarnings() as warnings:
                product = session.getProduct(productID=target[2])
                opened = product.openIn(target[3]) if product is not None else None
            if opened is None: problem = "\n\n".join(warnings) or f"The product did not open in {target[3]}."
        except Exception as error:
            problem = pglMessages.formatError(error)
        try: self.productOpened.emit(generation, target, problem)
        except RuntimeError: pass  # The viewer closed meanwhile.

    # =====================================================================
    def receiveProductOpened(self, generation, target, problem):
        """A product opened in an outside viewer (openProductJob): its button as it was, and what went wrong, if anything."""
        button, text = self.openingProducts.pop(target, (None, None))
        try:
            if button is not None:
                button.setText(text)
                button.setEnabled(True)
        except RuntimeError:
            pass  # its page was replaced meanwhile
        if problem and generation == self.sessionGeneration: QMessageBox.warning(self, f"Open in {target[3]}", problem)

    # =====================================================================
    def copyText(self, button, text):
        """Copy text to the clipboard, saying so on the button that asked for a moment."""
        QApplication.clipboard().setText(text)
        original = button.text()
        button.setText("Copied")
        QTimer.singleShot(1500, button, lambda: button.setText(original))

    # =====================================================================
    def codePage(self, tasks, layout):
        """Add the Task code view's contents to a page's layout: a dropdown of the tasks (if there is more than one), then the chosen task's code, highlighted.

        Shows the task last chosen here if the run has one of that name, else its main task, else its first.
        """
        code = QLabel()
        code.setObjectName("runPrint")
        code.setTextFormat(Qt.RichText)
        code.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        code.setTextInteractionFlags(Qt.TextSelectableByMouse)
        code.setContentsMargins(8, 4, 8, 0)
        pages = {}
        # Copy buffer copies the code shown (without the line numbers)
        shown = {"text": ""}
        code.setProperty("copyText", lambda: shown["text"])

        def show(index):
            entry = tasks[index]
            shown["text"] = entry["source"] if entry["source"] is not None else entry["note"]
            if index not in pages:
                if entry["source"] is None:
                    pages[index] = f'<p style="color: #ff7b72;">{escape(entry["note"])}</p>'
                else:
                    pages[index] = self.codeHtml(entry["source"])
            code.setText(pages[index])
            # the task's class at the top of the pane
            if entry["source"] is not None and entry.get("classLine"):
                QTimer.singleShot(0, partial(self.scrollToCodeLine, code, entry["classLine"], len(entry["source"].rstrip("\n").split("\n"))))

        chosen = self.addTaskChooser(layout, tasks, "codeTaskName", "code", show)
        show(chosen)
        layout.addWidget(code)
        # the pane widens to show about 100 columns of code (see displayView)
        font = QFont(["Menlo", "Monaco", "monospace"])
        font.setPixelSize(_pglTextSize(12))
        return QFontMetrics(font).horizontalAdvance("0" * 106) + 16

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
        # not read because the connection is lost: not kept (it is read again when asked for), and the pane keeps what it showed
        if view.get("problem") and self.keepShownView(key, view["problem"]): return
        # a run Summary whose Recording section is already made (receiveRunRecording): it ends with it
        if key[2] == "summary" and (*key, "recording") in self.runViews and not view.get("problem"): view = {**view, "after": self.runViews[(*key, "recording")]}
        self.runViews[key] = view
        if self.shownRun == key: self.displayView(key, view)

    # =====================================================================
    def displayView(self, key, view):
        """Put a session's or run's view (its plots, then what it printed) in the right pane."""
        sessionID, runIndex, _ = key
        self.displayedKey = key
        page = self.viewPage(view)
        # settings dialogs need their width: the pane widens to fit them (if there is room), else they scroll sideways
        dialogs = bool(view.get("settings") or view.get("stimuli"))
        # code keeps its lines whole, scrolling sideways when they are wider than the pane
        self.runDisplay.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded if dialogs or view.get("code") else Qt.ScrollBarAlwaysOff)
        self.runDisplay.setWidget(page)
        self.runDisplay.verticalScrollBar().setValue(0)
        self.setPaneTitle(self.viewTitle(sessionID, runIndex), selector=self.viewSelector(runIndex))
        self.paneStack.setCurrentWidget(self.runDisplay)
        if dialogs: self.widenPane(page.minimumSizeHint().width() + self.runDisplay.verticalScrollBar().sizeHint().width() - self.runDisplay.viewport().width())
        # code (its longest line) and calibration plots (legible width) ask for a width of their own
        elif page.property("wantedWidth"): self.widenPane(page.property("wantedWidth") + self.runDisplay.verticalScrollBar().sizeHint().width() - self.runDisplay.viewport().width())

    # =====================================================================
    def widenPane(self, extra, keep=160):
        """Widen the open right pane by extra pixels, as far as the workspace beside it can give (keeping keep pixels for it)."""
        splitter = self.rightSplitter
        sizes, pane = splitter.sizes(), splitter.paneIndex
        if extra <= 0 or sizes[pane] == 0: return
        extra = min(extra, max(sizes[1 - pane] - keep, 0))
        if extra <= 0: return
        sizes[pane] += extra
        sizes[1 - pane] -= extra
        splitter.setSizes(sizes)
        splitter.rememberPaneSize()
        splitter.updateTab()

    # =====================================================================
    def viewPage(self, view):
        """A page showing a view (see makeViewJob): its plots, any problem, then what it printed, under its heading if it has one.

        A new page for each view; the scroll area showing it deletes the previous one.
        """
        details = QWidget()
        details.setObjectName("runDetails")
        layout = QVBoxLayout(details)
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(6)
        if view.get("heading"):
            heading = QLabel(view["heading"])
            heading.setObjectName("cacheHeading")
            heading.setWordWrap(True)
            heading.setContentsMargins(8, 6, 8, 0)
            layout.addWidget(heading)
        if view.get("blocks"): self.historyBlocks(view["blocks"], layout, details)
        if view.get("code"): details.setProperty("wantedWidth", self.codePage(view["code"], layout))
        if view.get("sections"): details.setProperty("wantedWidth", 820)
        if view.get("stimuli"): self.stimulusPage(view["stimuli"], layout, view.get("zone"))
        for section in view.get("sections", []):
            # a heading, what was printed, then its plots
            if section["heading"]:
                title = QLabel(section["heading"])
                title.setObjectName("cacheHeading")
                title.setContentsMargins(8, 10, 8, 0)
                layout.addWidget(title)
            if section["problem"]:
                note = QLabel(section["problem"])
                note.setObjectName("runProblem")
                note.setWordWrap(True)
                note.setContentsMargins(8, 0, 8, 0)
                layout.addWidget(note)
            text = self.withoutProgress(section["printed"]).strip("\n")
            if text.strip():
                printedSection = QLabel(self.ansiToHtml(text))
                printedSection.setObjectName("runPrint")
                printedSection.setTextFormat(Qt.RichText)
                printedSection.setTextInteractionFlags(Qt.TextSelectableByMouse)
                printedSection.setContentsMargins(8, 0, 8, 0)
                # tables (e.g. color validations) keep their lines whole, scrolling sideways on their own so the plots keep the pane's width
                sideways = QScrollArea()
                sideways.setObjectName("runPrintScroll")
                sideways.setFrameShape(QFrame.NoFrame)
                sideways.setWidget(printedSection)
                sideways.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
                sideways.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                printedSection.adjustSize()
                sideways.setFixedHeight(printedSection.height() + sideways.horizontalScrollBar().sizeHint().height())
                layout.addWidget(sideways)
            for figure, nRows in section["figures"]:
                canvas = _pglScrollingCanvas(figure)
                canvas.setMinimumHeight(int(260 * nRows))
                layout.addWidget(canvas)
        for heading, settings in view.get("settings", []):
            # each in its dialog, as it was set, but read-only
            title = QLabel(heading)
            title.setObjectName("cacheHeading")
            title.setContentsMargins(8, 10, 8, 0)
            layout.addWidget(title)
            try:
                if isinstance(settings, str):
                    text = QLabel(self.ansiToHtml(self.withoutProgress(settings).strip("\n") or "(nothing printed)"))
                    text.setObjectName("runPrint")
                    text.setTextFormat(Qt.RichText)
                    text.setWordWrap(True)
                    text.setTextInteractionFlags(Qt.TextSelectableByMouse)
                    text.setContentsMargins(8, 0, 8, 0)
                    layout.addWidget(text)
                else:
                    dialog = _pglTraitsDialog(settings, parent=details, title=heading, readOnly=True)
                    # Copy buffer copies the settings as print() shows them, not the dialog's labels
                    dialog.setProperty("copyText", partial(self.printedText, settings))
                    layout.addWidget(dialog)
            except Exception as error:
                note = QLabel(f"Could not show {heading}: {pglMessages.formatError(error)}")
                note.setObjectName("runProblem")
                note.setWordWrap(True)
                layout.addWidget(note)
        for figure, nRows in view.get("figures", []):
            canvas = _pglScrollingCanvas(figure)
            canvas.setMinimumHeight(int(260 * nRows))
            layout.addWidget(canvas)
        if view.get("problem"):
            note = QLabel(view["problem"])
            note.setObjectName("runProblem")
            note.setWordWrap(True)
            layout.addWidget(note)
        printed = QLabel()
        printed.setObjectName("runPrint")
        printed.setTextFormat(Qt.RichText)
        text = self.withoutProgress(view.get("printed", "")).strip("\n")
        if text.strip() or not (view.get("problem") or view.get("figures") or view.get("settings") or view.get("code") or view.get("stimuli") or view.get("sections") or view.get("blocks")): printed.setText(self.ansiToHtml(text.rstrip() or "(nothing printed)"))
        printed.setWordWrap(True)
        printed.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        printed.setTextInteractionFlags(Qt.TextSelectableByMouse)
        printed.setContentsMargins(8, 0, 8, 0)
        layout.addWidget(printed)
        if view.get("after"): self.historyBlocks(view["after"], layout, details)
        layout.addStretch()
        return details

    ###########################################################################
    # Catalog views: the database's saved pipelines and study plans
    ###########################################################################
    # =====================================================================
    def databaseName(self):
        """The name of the database settings selected (the settingsName for pglDatabase calls), or None."""
        return self.databaseSelector.currentText() or None

    # =====================================================================
    @contextmanager
    def busy(self):
        """A wait cursor while the database is changed here, on the GUI thread (a plan or pipeline saved)."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            yield
        finally:
            QApplication.restoreOverrideCursor()

    # =====================================================================
    def changeCatalogView(self, *, remember=True):
        """Show what the view dropdown selects in the workspace: the sessions, or the saved pipelines or study plans (read again)."""
        view = self.catalogSelector.currentData() or "sessions"
        if view != self.catalogView and not self.confirmLeaveSession():
            with QSignalBlocker(self.catalogSelector): self.catalogSelector.setCurrentIndex(self.catalogSelector.findData(self.catalogView))
            return
        self.catalogView = view
        if remember: self.preferences.setValue("catalogView", view)
        sessions = view == "sessions"
        self.sessionControls.setVisible(sessions)
        self.workspaceStack.setCurrentWidget(self.sessionGraph if sessions else self.accountsPage if view == "accounts" else self.catalogGraph)
        # the right pane starts empty: what it showed belongs to the other view
        self.shownRun, self.catalogShown = None, None
        self.showPaneMessage("")
        if sessions: return
        if view == "accounts":
            self.showPaneMessage("\n\n".join(f"{permission}: {text}." for permission, text in pglDatabase.PERMISSION_DESCRIPTIONS.items()), "Permissions")
            self.loadAccounts()
            return
        # open where it was last time in this database (a study plan's session plans, a session plan's runs, a study, a pipeline)
        self.restoreCatalogOpen()
        self.loadCatalog()

    # =====================================================================
    def catalogOpenKey(self):
        """The preference remembering what is open in the catalog views of the database selected (None with none selected)."""
        return f"catalogOpen/{self.databaseName()}" if self.databaseName() else None

    # =====================================================================
    def rememberCatalogOpen(self):
        """Remember what is open in the catalog views (the plans opened, the pipeline and the study), so the viewer reopens there."""
        key = self.catalogOpenKey()
        if key is None: return
        self.preferences.setValue(key, json.dumps(dict(plans=[list(entry) for entry in self.planPath], pipelines=self.pipelineOpen, studies=self.studyOpen, subject=self.subjectOpen)))

    # =====================================================================
    def restoreCatalogOpen(self):
        """Open what was open in the catalog views last time in this database (rememberCatalogOpen); what is gone since is left shut when they are read (receiveCatalog)."""
        key = self.catalogOpenKey()
        try: remembered = json.loads(self.preferences.value(key) or "{}") if key else {}
        except (TypeError, ValueError): remembered = {}
        remembered = remembered if isinstance(remembered, dict) else {}
        def whole(value): return value if type(value) is int else None
        path = remembered.get("plans") if isinstance(remembered.get("plans"), list) else []
        self.planPath = [(entry[0], whole(entry[1])) for entry in path if isinstance(entry, list) and len(entry) == 2 and whole(entry[0]) is not None]
        self.pipelineOpen, self.studyOpen = whole(remembered.get("pipelines")), whole(remembered.get("studies"))
        self.subjectOpen = remembered.get("subject") if isinstance(remembered.get("subject"), str) and self.studyOpen is not None else None

    ################################################################
    # Accounts (the Accounts page, pglAccounts.py)
    ################################################################
    # =====================================================================
    def loadAccounts(self):
        """Read the accounts and groups on a thread, then show them on the Accounts page (receiveAccounts)."""
        postgres = self.connectedPostgres
        if postgres is None:
            self.accountsPage.showMessage("Not connected to a database.")
            return
        if not self.accountsPage.accounts: self.accountsPage.showMessage("Loading the accounts…")
        generation = self.sessionGeneration

        def read():
            with pglMessages.collectWarnings() as warnings:
                try:
                    accounts, groups = pglDatabase.getAccounts(postgres=postgres), pglDatabase.getGroups(postgres=postgres)
                    signIn = pglDatabase.getStanfordSignIn(postgres=postgres)
                    myAccount = None
                    with postgres.connect() as connection:
                        if connection is not None: myAccount = pglDatabase._myAccount(connection, postgres)
                except Exception as error:
                    accounts, groups, myAccount, signIn = None, None, None, None
                    pglMessages.warning(f"Could not read the accounts: {pglMessages.formatError(error)}")
            problem = None if accounts is not None and groups is not None else (warnings[-1] if warnings else "Could not read the accounts.")
            try:
                self.accountsRead.emit(generation, (accounts, groups, myAccount, signIn, problem))
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        Thread(target=read, name="pglDatabaseAccounts", daemon=True).start()

    # =====================================================================
    @Slot(int, object)
    def receiveAccounts(self, generation, result):
        if generation != self.sessionGeneration: return
        accounts, groups, myAccount, signIn, problem = result
        if problem is not None:
            # while the connection is lost, what is shown stays
            if self.checkConnection() and self.accountsPage.accounts: return
            self.accountsPage.showMessage(re.sub(r"^\(.*?\)\s*", "", problem))
            return
        self.myAccount = myAccount
        self.accountsPage.setContents(accounts, groups, myAccount)
        self.accountsPage.setSignIn(signIn)
        self.updateOrphanControls()

    # =====================================================================
    def accountsAdminPassword(self):
        """The database administrator's password, for changes this login may not make: entered here once (for this database), else saved, else asked for. None if cancelled."""
        postgres = self.connectedPostgres
        if self.accountsAdmin is not None: return self.accountsAdmin
        overSSH = postgres.connectionTransport == "ssh"
        password = postgres._readSavedPassword(postgres.adminUser, local=not overSSH)
        if password is None:
            password, accepted = QInputDialog.getText(self, "Administrator password", "This login cannot change accounts. To change them with the database administrator login, enter the "
                                                      f"PostgreSQL password for {postgres.adminUser}" + (f" on {postgres.sshHost}" if overSSH else "") + ":", QLineEdit.Password)
            if not accepted or not password: return None
        self.accountsAdmin = password
        return password

    # =====================================================================
    def accountsChange(self, change):
        """Make a change to accounts or groups: change(postgres, adminPassword) (adminPassword None: with this login), on the GUI thread with a
        wait cursor; then read them again. Says why if it failed. Returns what change returns."""
        postgres = self.connectedPostgres
        if postgres is None: return None
        admin = None
        if not self.accountsPage.canManage():
            admin = self.accountsAdminPassword()
            if admin is None: return None
        with pglMessages.collectWarnings() as warnings, self.busy():
            try: result = change(postgres, admin)
            except Exception as error:
                result = None
                pglMessages.warning(pglMessages.formatError(error))
        if not result:
            if admin is not None and any("password authentication failed" in warning.lower() for warning in warnings): self.accountsAdmin = None
            if warnings: QMessageBox.warning(self, "Accounts", "\n\n".join(re.sub(r"^\(.*?\)\s*", "", warning) for warning in warnings))
        self.loadAccounts()
        return result

    # =====================================================================
    def showTemporaryPassword(self, title, text, password):
        """Show a password to pass on, selectable, with a button that copies it."""
        box = QMessageBox(QMessageBox.Information, title, text, QMessageBox.Ok, self)
        box.setInformativeText(password)
        box.setTextInteractionFlags(Qt.TextSelectableByMouse)
        copy = box.addButton("Copy password", QMessageBox.ActionRole)
        copy.clicked.disconnect()
        copy.clicked.connect(lambda: QApplication.clipboard().setText(password))
        box.exec()

    # =====================================================================
    def changeMyPassword(self, *, note=None):
        """Change my password… (the Accounts page), or after logging in with a temporary one: a new password for this login's account, saved in the keychain."""
        postgres = self.connectedPostgres
        if postgres is None: return False
        dialog = _pglNewPasswordDialog(self, note or f"A new password for the account you are logged in with ({postgres.loginUser}). It is saved in this computer's keychain.")
        if dialog.exec() != QDialog.Accepted: return False
        with pglMessages.collectWarnings() as warnings, self.busy():
            changed = pglDatabase._changePassword(dialog.password(), postgres=postgres)
        if not changed:
            QMessageBox.warning(self, "Password", "\n\n".join(re.sub(r"^\(.*?\)\s*", "", warning) for warning in warnings) or "The password was not changed.")
            return False
        QMessageBox.information(self, "Password", "Your password was changed, and saved in this computer's keychain.")
        if self.myAccount is not None: self.myAccount["mustChangePassword"] = False
        if self.catalogView == "accounts": self.loadAccounts()
        return True

    # =====================================================================
    def askNewPassword(self):
        """After logging in with a password an admin chose: choose one's own."""
        if self.myAccount is None or not self.myAccount["mustChangePassword"]: return
        self.changeMyPassword(note=f"You logged in to the account {self.myAccount['name']} with a temporary password an admin gave you. Choose your own now (it is saved in this computer's keychain).")

    # =====================================================================
    def stanfordSignIn(self):
        """The connected database's Stanford sign-in ({login, account, expiresAt, ...}), or None if it is not signed in with Stanford."""
        postgres = self.connectedPostgres
        if postgres is None or not getattr(postgres, "_stanfordSignIn", False): return None
        return pglStanfordSignIn.cached(postgres)

    # =====================================================================
    def signInWithStanford(self):
        """Sign in with SUNet ID (the status bar's button): the browser opens Stanford's sign-in page, and the status bar waits
        (its button then cancels); once signed in, the database status is checked again."""
        if self.signingIn:
            pglStanfordSignIn.cancel()
            return
        if self.action is None or self.action[0] != "signIn": return
        postgres, generation = self.action[1], self.statusGeneration
        self.signingIn = True
        self.signInButton.setText("Cancel sign-in")
        self.signInButton.setToolTip("Stop waiting for the sign-in in the browser")
        self.retryButton.hide()
        self.statusLabel.setText(escape("Signing in with Stanford · finish in your browser"))
        self.statusLabel.setToolTip("Stanford's sign-in page opened in your browser. Sign in there with your SUNet ID and Duo.")
        self.statusLabel.setStyleSheet("")

        def signIn():
            with pglMessages.collectWarnings() as warnings:
                try: record = pglStanfordSignIn.signIn(postgres)
                except Exception as error:
                    record = None
                    pglMessages.warning(f"Could not sign in with your SUNet ID: {pglMessages.formatError(error)}")
            try:
                self.signInFinished.emit(generation, record is not None, re.sub(r"^\(.*?\)\s*", "", warnings[-1]).strip() if warnings else "")
            except RuntimeError:
                pass  # the viewer closed meanwhile
        Thread(target=signIn, name="pglStanfordSignIn", daemon=True).start()

    # =====================================================================
    @Slot(int, bool, str)
    def receiveSignIn(self, generation, signedIn, problem):
        self.signingIn = False
        self.signInButton.setText("Sign in with SUNet ID")
        self.signInButton.setToolTip("Sign in with your SUNet ID and Duo, in your browser")
        if generation != self.statusGeneration: return
        if signedIn:
            self.refreshStatus()
            return
        text = problem or "Not signed in."
        self.statusLabel.setText(escape(f"Not signed in · {text}"))
        self.statusLabel.setToolTip(text)
        self.statusLabel.setStyleSheet("color: #ff7b72;")

    # =====================================================================
    def signOut(self):
        """Sign out (the Accounts page): the Stanford sign-in ends, and the database status is checked again (it asks to sign in)."""
        postgres = self.connectedPostgres
        if postgres is None: return
        with pglMessages.collectWarnings() as warnings, self.busy():
            pglDatabase.signOut(postgres=postgres)
        if any(warning for warning in warnings): pglMessages.message("\n".join(warnings))
        self.refreshStatus()

    # =====================================================================
    def qaColors(self):
        """The QA marks' colors (pglDatabaseViewerSettings.qaColors: Viewer settings). Those chosen in the viewer before they moved
        there (its preferences' qaColors) are saved there once, and dropped from the preferences."""
        from .pglSettings import pglSettingsManager
        settings = pglSettingsManager.getDatabaseViewerSettings()
        earlier = self.preferences.value("qaColors")
        if earlier:
            try:
                saved = json.loads(earlier)
                if not settings.saveDir().is_file():
                    for state, name in (("done", "qaFirstPassColor"), ("issue", "qaIssueColor"), ("passed", "qaCompleteColor")):
                        if isinstance(saved.get(state), str): setattr(settings, name, saved[state])
                    settings.save()
            except (TypeError, ValueError, AttributeError, OSError):
                pass
            self.preferences.remove("qaColors")
        return settings.qaColors()

    # =====================================================================
    def editViewerSettings(self):
        """Viewer settings (the button at the bottom): how the viewer looks for you (pgl.databaseViewerSettings(), as a notebook
        edits them), then the session boxes redrawn with the QA colors chosen."""
        from .pglSettings import pglSettingsManager
        try:
            settings = pglSettingsManager.databaseViewerSettings()
        except Exception as error:
            QMessageBox.warning(self, "Viewer settings", f"The viewer settings could not be edited: {pglMessages.formatError(error)}")
            return
        if settings is None: return
        _pglCheckpointBox.QA_COLORS = settings.qaColors()
        self.sessionGraph.viewport().update()

    # =====================================================================
    def showSessionQA(self, record):
        """QA (a click on its box's QA mark): its QA flags, and a button for each QA state (_pglSessionQADialog)."""
        postgres, sessionID = self.connectedPostgres, record["sessionID"]
        if postgres is None: return
        with pglMessages.collectWarnings() as warnings, self.busy():
            notes = pglDatabase.getSessionNotes(sessionID, postgres=postgres)
        if warnings:
            QMessageBox.warning(self, "QA", self.warningText(warnings, f"The QA flags of checkpoint {sessionID} could not be read."))
            return
        permissions = self.myAccount["permissions"] if self.myAccount is not None else None
        self.runDialog(_pglSessionQADialog(self, sessionID, [note for note in notes if note["qa"]], lambda state: self.setSessionQA(record, state),
                                           permissions=permissions, deleted=bool(record.get("deleted"))))

    # =====================================================================
    def setSessionQA(self, record, state):
        """A QA state's button (showSessionQA): its note, in a dialog with OK and Cancel (needed for an issue), then the flag (a note
        with a QA state, on this checkpoint only: pglDatabase.addSessionNote) added on the GUI thread, and the sessions read again.
        True if it was added."""
        postgres = self.connectedPostgres
        if postgres is None: return False
        title = pglDatabase.QA_LABELS[state]
        prompts = {"issue": "What is the issue?", "cleared": "Why the earlier flags no longer apply (optional):"}
        while True:
            comment, accepted = QInputDialog.getMultiLineText(self, title, f"{title} for checkpoint {record['sessionID']}. {prompts.get(state, 'A note (optional):')}")
            if not accepted: return False
            if state != "issue" or comment.strip(): break
            QMessageBox.information(self, title, "Say what the issue is.")
        with pglMessages.collectWarnings() as warnings, self.busy():
            flagged = pglDatabase.addSessionNote(record["sessionID"], comment.strip(), qa=state, postgres=postgres)
        if not flagged:
            QMessageBox.warning(self, title, self.warningText(warnings, "The QA flag was not set."))
            return False
        self.reloadSessions()
        if self.shownRun is not None and self.shownRun[0] == record["sessionID"] and self.shownRun[1] is None: self.showView(record["sessionID"], None)
        return True

    # =====================================================================
    # A checkpoint's metadata (a session's menu) and notes and QA (its box's notes corner and QA mark): pglDatabase.getSessionMetadata, setSessionMetadata, revertSessionMetadata,
    # addSessionNote and getSessionNotes, as a notebook calls them
    # =====================================================================
    @staticmethod
    def runDialog(dialog):
        """Show a dialog (parented to the viewer) until it closes, then delete it, so none is left as the viewer's child for Python's
        exit to tear down after Qt has (which crashed PGL on quit). Returns its result."""
        try:
            return dialog.exec()
        finally:
            dialog.deleteLater()

    # =====================================================================
    @staticmethod
    def warningText(warnings, fallback):
        """The warnings collected, without the (caller) each starts with, for a message box; fallback if there were none."""
        return "\n\n".join(re.sub(r"^\(.*?\)\s*", "", warning) for warning in warnings) or fallback

    # =====================================================================
    def editSessionMetadata(self, record):
        """Edit metadata…: the checkpoint's name and its session's experiment name and subject ID in a dialog; OK confirms the changes
        (submitSessionMetadata) and makes them, then the sessions are read again."""
        postgres, sessionID = self.connectedPostgres, record["sessionID"]
        if postgres is None: return
        with pglMessages.collectWarnings() as warnings, self.busy():
            metadata = pglDatabase.getSessionMetadata(sessionID, postgres=postgres)
        if metadata is None:
            QMessageBox.warning(self, "Edit metadata", self.warningText(warnings, f"The metadata of checkpoint {sessionID} could not be read."))
            return
        changed = []

        # =================================================================
        def submit(*values):
            return self.submitSessionMetadata(postgres, sessionID, values, changed)

        self.runDialog(_pglSessionMetadataDialog(self, sessionID, metadata, submit))
        if changed: self.sessionMetadataChanged(record, changed)

    # =====================================================================
    def submitSessionMetadata(self, postgres, sessionID, values, changed):
        """Edit metadata…'s OK: the changes the values (checkpointName, experimentName, subjectID as entered) make, confirmed, then made
        (adding them to changed). True when the dialog may close (made, or nothing to change)."""
        checkpointName, experimentName, subjectID = values
        with pglMessages.collectWarnings() as warnings, self.busy():
            planned = pglDatabase.setSessionMetadata(sessionID, checkpointName=checkpointName, experimentName=experimentName, subjectID=subjectID, preview=True, postgres=postgres)
        if planned is None:
            QMessageBox.warning(self, "Edit metadata", self.warningText(warnings, f"The metadata of checkpoint {sessionID} was not edited."))
            return False
        if not planned: return True
        if not self.confirmMetadataChanges(sessionID, planned): return False
        with pglMessages.collectWarnings() as warnings, self.busy():
            made = pglDatabase.setSessionMetadata(sessionID, checkpointName=checkpointName, experimentName=experimentName, subjectID=subjectID, postgres=postgres)
        if made is None:
            QMessageBox.warning(self, "Edit metadata", self.warningText(warnings, f"The metadata of checkpoint {sessionID} was not edited."))
            return False
        changed.extend(made)
        return True

    # =====================================================================
    def confirmMetadataChanges(self, sessionID, changes, *, revert=False):
        """Ask before editing (or reverting) a checkpoint's metadata: changes as setSessionMetadata(preview=True) gives them. True for yes."""
        lines = []
        for change in changes:
            runs = change.get("runs")
            where = "" if not runs else f" (run{'s' if len(runs) != 1 else ''} {', '.join(str(run) for run in runs)})"
            lines.append(f"{change['label']}: {change['before'] or '(none)'} → {change['after'] or '(none)'}{where}")
        verb = "Revert" if revert else "Edit"
        box = QMessageBox(QMessageBox.Question, f"{verb} metadata", f"{verb} the metadata of checkpoint {sessionID}?\n\n" + "\n".join(lines), parent=self)
        details = []
        if any(change["field"] != "checkpointName" for change in changes):
            details.append("The experiment name and subject ID change for every checkpoint of this session: its raw session and the checkpoints derived from it.")
        moved = [change["after"] for change in changes if change["field"] == "experimentName"]
        if moved: details.append(f"The session is then listed under {moved[0]}.")
        details.append("Saved files keep their values. " + ("The revert is kept as another edit, so the history shows what happened." if revert else
                                                          "The edit is kept with who made it and when, and can be reverted (Show metadata edits)."))
        box.setInformativeText("\n\n".join(details))
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Cancel)
        box.button(QMessageBox.Yes).setText(verb)
        return box.exec() == QMessageBox.Yes

    # =====================================================================
    def showSessionMetadataEdits(self, record):
        """Show metadata edits…: the checkpoint's metadata now and originally and every edit of it, with Revert to original…"""
        postgres, sessionID = self.connectedPostgres, record["sessionID"]
        if postgres is None: return
        with pglMessages.collectWarnings() as warnings, self.busy():
            metadata = pglDatabase.getSessionMetadata(sessionID, postgres=postgres)
        if metadata is None:
            QMessageBox.warning(self, "Metadata edits", self.warningText(warnings, f"The metadata of checkpoint {sessionID} could not be read."))
            return
        permissions = self.myAccount["permissions"] if self.myAccount is not None else None
        canEdit, deleted = permissions is not None and "edit" in permissions, bool(record.get("deleted"))
        changed = []

        # =================================================================
        def read():
            with pglMessages.collectWarnings() as warnings, self.busy():
                metadata = pglDatabase.getSessionMetadata(sessionID, postgres=postgres)
            if metadata is None: QMessageBox.warning(self, "Metadata edits", self.warningText(warnings, f"The metadata of checkpoint {sessionID} could not be read."))
            return metadata

        # =================================================================
        def revert():
            with pglMessages.collectWarnings() as warnings, self.busy():
                planned = pglDatabase.revertSessionMetadata(sessionID, preview=True, postgres=postgres)
            if not planned:
                if planned is None: QMessageBox.warning(self, "Revert metadata", self.warningText(warnings, f"The metadata of checkpoint {sessionID} was not reverted."))
                return False
            if not self.confirmMetadataChanges(sessionID, planned, revert=True): return False
            with pglMessages.collectWarnings() as warnings, self.busy():
                made = pglDatabase.revertSessionMetadata(sessionID, postgres=postgres)
            if made is None:
                QMessageBox.warning(self, "Revert metadata", self.warningText(warnings, f"The metadata of checkpoint {sessionID} was not reverted."))
                return False
            changed.extend(made)
            return True

        self.runDialog(_pglMetadataEditsDialog(self, sessionID, metadata, read, revert, canRevert=canEdit and not deleted,
                                               revertTip="Undelete the session first" if deleted else "Needs the edit permission (Accounts)"))
        if changed: self.sessionMetadataChanged(record, changed)

    # =====================================================================
    def sessionMetadataChanged(self, record, changes):
        """After a checkpoint's metadata was edited or reverted: the experiments and sessions read again (an experiment name or subject
        ID changes every checkpoint of the session, and may move it to another experiment), or only the sessions after a rename."""
        if any(change["field"] != "checkpointName" for change in changes): self.reloadExperiments()
        else: self.reloadSessions()
        if self.shownRun is not None and self.shownRun[0] == record["sessionID"] and self.shownRun[1] is None: self.showView(record["sessionID"], None)

    # =====================================================================
    def addSessionNote(self, record):
        """Add note (a click on its box's notes corner, without notes in its lineage, or New note… in its notes): the note, written in a dialog, added to the checkpoint (with who wrote it and when), then the sessions read again.
        True if it was added."""
        postgres, sessionID = self.connectedPostgres, record["sessionID"]
        if postgres is None: return False
        while True:
            text, accepted = QInputDialog.getMultiLineText(self, "Add note", f"A note on checkpoint {sessionID}, kept with your name and the time (notes are not changed later):")
            if not accepted: return False
            if text.strip(): break
            QMessageBox.information(self, "Add note", "Write the note first.")
        with pglMessages.collectWarnings() as warnings, self.busy():
            added = pglDatabase.addSessionNote(sessionID, text.strip(), postgres=postgres)
        if not added:
            QMessageBox.warning(self, "Add note", self.warningText(warnings, f"The note was not added to checkpoint {sessionID}."))
            return False
        self.reloadSessions()
        if self.shownRun is not None and self.shownRun[0] == sessionID and self.shownRun[1] is None: self.showView(sessionID, None)
        return True

    # =====================================================================
    def sessionNotesCornerClicked(self, record):
        """A click on a session box's notes corner: its notes when it has any with text (the corner is drawn); else, when its lineage has
        notes, those with All notes ticked; else Add note…"""
        if record.get("notesWithText"): self.showSessionNotes(record)
        elif record.get("lineageNotes"): self.showSessionNotes(record, allNotes=True)
        elif not record.get("deleted"): self.addSessionNote(record)

    # =====================================================================
    def showSessionNotes(self, record, *, allNotes=None):
        """See notes (a click on its box's notes corner): the checkpoint's notes, one at a time with arrows (All notes: also those on the rest of its session)."""
        postgres, sessionID = self.connectedPostgres, record["sessionID"]
        if postgres is None: return

        # =================================================================
        def read(allNotes):
            with pglMessages.collectWarnings() as warnings, self.busy():
                notes = pglDatabase.getSessionNotes(sessionID, allNotes=allNotes, postgres=postgres)
            if warnings:
                QMessageBox.warning(self, "Notes", self.warningText(warnings, f"The notes on checkpoint {sessionID} could not be read."))
                return None
            return notes

        # its own notes; without any (or with allNotes), all those on its lineage
        if allNotes is None: allNotes = not int(record.get("notes") or 0)
        notes = read(allNotes)
        deleted = bool(record.get("deleted"))
        # who may delete a note: its author, or anyone with qaManage (pgl_delete_session_note decides; this only grays the button)
        permissions = self.myAccount["permissions"] if self.myAccount is not None else None
        manage, me = permissions is not None and "qaManage" in permissions, self.actingUsername()

        # =================================================================
        def canDelete(note):
            if note["writtenBy"] == me or manage: return True, "Delete this note, after asking: it leaves every list, but is kept in the database with who deleted it and when"
            return False, f"Only its author ({note['writtenBy'] or '?'}) or someone with the qaManage permission (Accounts) can delete it"

        if notes is not None: self.runDialog(_pglSessionNotesDialog(self, sessionID, notes, read, allNotes=allNotes, add=None if deleted else lambda: self.addSessionNote(record),
                                                                    addTip="Undelete the session first", delete=self.deleteSessionNote, canDelete=canDelete))

    # =====================================================================
    def actingUsername(self):
        """Who this login acts as: its account, or for the shared login the username in the database settings (as notes record it)."""
        account = self.myAccount
        if account is not None and not account.get("shared") and not account.get("runLogin"): return account.get("name")
        return pglDatabase._actingUsername(self.connectedPostgres) if self.connectedPostgres is not None else None

    # =====================================================================
    def deleteSessionNote(self, note):
        """Delete note…: the note deleted after asking (pglDatabase.deleteSessionNote), then the sessions read again. True if deleted."""
        postgres = self.connectedPostgres
        if postgres is None: return False
        what = pglDatabase.QA_LABELS.get(note["qa"], "QA flag") + " flag" if note["qa"] else "note"
        preview = (note["text"] or "(no text)").strip().splitlines()[0][:120]
        box = QMessageBox(QMessageBox.Question, "Delete note", f"Delete this {what} on checkpoint {note['sessionID']}?\n\n{note['writtenBy'] or '?'}, "
                          f"{pglDatabase._noteTime(note['writtenAt'])}: {preview}", parent=self)
        box.setInformativeText("It leaves every list, count and mark" + (", and the checkpoint's QA state becomes that of the flag before it" if note["qa"] else "")
                               + ". It stays in the database, with who deleted it and when.")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Cancel)
        box.button(QMessageBox.Yes).setText("Delete")
        if box.exec() != QMessageBox.Yes: return False
        with pglMessages.collectWarnings() as warnings, self.busy():
            deleted = pglDatabase.deleteSessionNote(note["noteID"], postgres=postgres)
        if not deleted:
            QMessageBox.warning(self, "Delete note", self.warningText(warnings, f"Note {note['noteID']} was not deleted."))
            return False
        self.reloadSessions()
        if self.shownRun is not None and self.shownRun[0] == note["sessionID"] and self.shownRun[1] is None: self.showView(note["sessionID"], None)
        return True

    # =====================================================================
    def loadCatalog(self, selected=None):
        """Read the plans, studies (with the plans) or pipelines (whichever the view shows) on a thread, then draw them (receiveCatalog), selecting selected (a box's key) and showing it in the right pane."""
        postgres = self.connectedPostgres
        if postgres is None or self.catalogView not in ("plans", "pipelines", "studies"): return
        self.catalogReads += 1
        generation, number, view = self.sessionGeneration, self.catalogReads, self.catalogView
        self.catalogSelection = selected
        if self.catalogRecords(view) is None: self.catalogGraph.showMessage(f"Loading the {self.CATALOG_NAMES[view]}…")

        def read():
            try:
                if view == "plans": records = pglDatabase._readPlans(postgres)
                elif view == "studies": records = dict(studies=pglDatabase._readStudies(postgres), plans=pglDatabase._readPlans(postgres))
                else: records = pglDatabase._readPipelines(postgres)
                problem = None
            except Exception as error:
                records, problem = None, pglMessages.formatError(error)
            try:
                self.catalogRead.emit(generation, ("list", view, number, records, problem))
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        Thread(target=read, name="pglDatabaseCatalog", daemon=True).start()

    # what each catalog view lists, for messages
    CATALOG_NAMES = {"plans": "study plans", "studies": "studies", "pipelines": "pipelines"}

    # =====================================================================
    def catalogRecords(self, view):
        """The records a catalog view ("plans", "studies" or "pipelines") shows, or None until they are read."""
        return {"plans": self.planRecords, "studies": self.studyRecords, "pipelines": self.pipelineRecords}.get(view)

    # =====================================================================
    def loadCatalogItem(self, key):
        """Load a plan (key ("plan", planID)) or pipeline (("pipeline", pipelineID)) on a thread, for the right pane and the steps (receiveCatalog)."""
        if key in self.catalogLoading: return
        self.catalogLoading.add(key)
        generation, epoch, postgres, settingsName = self.sessionGeneration, self.catalogEpoch, self.connectedPostgres, self.databaseName()

        def read():
            with pglMessages.collectWarnings() as warnings:
                try:
                    item = pglDatabase.loadPlan(key[1], postgres=postgres) if key[0] == "plan" else pglDatabase.loadPipeline(key[1], settingsName=settingsName)
                except Exception as error:
                    item = None
                    pglMessages.warning(f"Could not load it: {pglMessages.formatError(error)}")
            problem = None if item is not None else "\n\n".join(warnings) or "Could not load it."
            try:
                self.catalogRead.emit(generation, ("item", epoch, key, item, problem))
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        Thread(target=read, name="pglDatabaseCatalogItem", daemon=True).start()

    # =====================================================================
    def forgetCatalogItems(self):
        """Drop the plans and pipelines loaded (after a change), so they are loaded again; loads still running are ignored when they finish."""
        self.catalogItems, self.catalogLoading = {}, set()
        self.catalogEpoch += 1

    # =====================================================================
    @Slot(int, object)
    def receiveCatalog(self, generation, result):
        """Plans or pipelines read (loadCatalog), or one loaded (loadCatalogItem): draw them, or show it if it is still wanted."""
        if generation != self.sessionGeneration: return
        if result[0] == "list":
            _, view, number, records, problem = result
            if number != self.catalogReads or view != self.catalogView: return
            if records is None:
                # while the connection is lost, plans or pipelines already drawn stay
                lost = self.checkConnection()
                if not lost or self.catalogRecords(view) is None:
                    self.catalogGraph.showMessage(f"Could not read the {self.CATALOG_NAMES[view]}: " + (f"the connection to {self.lostConnection[0] or 'the database'} was lost. They are read when it is back (or click Retry)." if lost else problem))
                return
            selected = self.catalogSelection
            if view == "plans":
                self.planRecords = records
                self.checkPlanPath()
            elif view == "studies":
                self.studyRecords, self.planRecords = records["studies"], records["plans"]
                self.checkPlanPath()
                if self.studyRecord(self.studyOpen) is None: self.studyOpen = None
            else:
                self.pipelineRecords = records
                if self.pipelineRecord(self.pipelineOpen) is None: self.pipelineOpen = None
            self.drawCatalog(selected if selected is not None else self.catalogShown)
            if selected is not None: self.showCatalogDetails(selected)
            elif self.catalogShown is not None: self.showCatalogDetails(self.catalogShown)
            return
        _, epoch, key, item, problem = result
        if epoch != self.catalogEpoch: return
        self.catalogLoading.discard(key)
        # not loaded because the connection is lost: not kept, so it is loaded again when next shown
        if item is None and self.checkConnection(): return
        self.catalogItems[key] = (item, problem)
        if key[0] == "pipeline" and key[1] == self.pipelineOpen and self.catalogView == "pipelines": self.drawCatalog(self.catalogShown)
        shown = self.catalogShown
        # (a step that runs a saved pipeline shows its steps)
        if shown is not None and (tuple(shown[:2]) == key or (shown[0] == "step" and key[0] == "pipeline")): self.showCatalogDetails(shown)

    # =====================================================================
    def drawCatalog(self, selected=None):
        """Draw the plans or pipelines shown (at the level opened), selecting the box whose key is selected; remember what is open, to reopen there."""
        if self.catalogView == "plans": self.drawPlans(selected)
        elif self.catalogView == "pipelines": self.drawPipelines(selected)
        elif self.catalogView == "studies": self.drawStudies(selected)
        self.rememberCatalogOpen()

    # =====================================================================
    def planRecord(self, planID):
        """The plan's record (pglDatabase.getPlans), or None."""
        return next((record for record in self.planRecords or [] if record["planID"] == planID), None)

    # =====================================================================
    def openStudyPlanID(self):
        """The planID of the study plan open (its session plans, or one of them), or None at the top level."""
        return self.planPath[0][0] if self.planPath else None

    # =====================================================================
    def planRecordNamed(self, name, studyPlanID=None):
        """The session or run plan named name in a study plan (studyPlanID; the one open if None): its record, or None."""
        studyPlanID = self.openStudyPlanID() if studyPlanID is None else studyPlanID
        return next((record for record in self.planRecords or [] if record["name"] == name and record["kind"] != "study" and record["studyPlanID"] == studyPlanID), None)

    # =====================================================================
    def runColors(self, studyPlanID=None):
        """The color of each run plan of a study plan (the one open if None), by name: for blocks' bands."""
        studyPlanID = self.openStudyPlanID() if studyPlanID is None else studyPlanID
        return {record["name"]: record["color"] for record in self.planRecords or [] if record["kind"] == "run" and record["studyPlanID"] == studyPlanID}

    # =====================================================================
    def pipelineRecord(self, pipelineID):
        return next((record for record in self.pipelineRecords or [] if record["pipelineID"] == pipelineID), None)

    # =====================================================================
    def checkPlanPath(self):
        """Keep only the plans opened that still exist and still hold the next one opened."""
        path = []
        for planID, position in self.planPath:
            record = self.planRecord(planID)
            if record is None or record["kind"] == "run": break
            if path:
                parent = self.planRecord(path[-1][0])
                if position is None or position >= len(parent["members"]) or parent["members"][position] != record["name"]: break
            path.append((planID, position))
        self.planPath = path

    # =====================================================================
    def drawPlans(self, selected=None):
        """The study plans, under a dashed New study plan box; or the session plans of the study plan opened, or the run plans of the session plan opened, in order."""
        if not self.planPath:
            boxes = [_pglPlanBox(record, nSessions=sum(self.sessionCountsShown(record)[0])) for record in self.planRecords or [] if record["kind"] == "study"]
            self.catalogGraph.setBoxes(boxes, add=("New study plan", "Make a new study plan: the session plans a subject runs, in order"), addFirst=True, selected=selected)
            return
        parent = self.planRecord(self.planPath[-1][0])
        if parent is None or parent["kind"] not in _pglPlanBox.MEMBERKINDS:
            # opened before the plans were read (and gone since): the study plans
            self.planPath = []
            self.drawPlans(selected)
            return
        memberKind = _pglPlanBox.MEMBERKINDS[parent["kind"]]
        if len(self.planPath) == 1: back = ("All study plans", "Back to all the study plans")
        else: back = (f"Study plan {self.planRecord(self.planPath[0][0])['name']}", "Back to its session plans")
        if parent["kind"] == "session":
            # its run plans (to drag), and beside them its run order: a box per run
            colors = self.runColors()
            members = [_pglPlanBox(self.planRecordNamed(name), position, draggable=True, colors=colors) for position, name in enumerate(parent["members"])]
            order = self.sessionOrder(parent)
            slots = [_pglSlotBox(index, self.planRecordNamed(name) if name else None, colors=colors) for index, name in enumerate(order)]
            # then the dotted box adding a run
            slots.append(_pglSlotBox(len(order), None, adds=True))
            changed = parent["planID"] in self.orderEdits
            unsaved = "  (changed, not saved)" if changed else ""
            self.catalogGraph.setSessionPlan(members, slots, back=back, heading=f"Session plan {parent['name']}", selected=selected, changed=changed, scrollKey=parent["planID"],
                                             add=("Add run plan", "Add a run plan to choose runs from: a new one, a block random one, one already saved, or one imported from another study plan"),
                                             membersHeading="Run plans: drag them onto the runs", orderHeading=f"Run order: {len(order)} run{'s' if len(order) != 1 else ''}{unsaved}")
            return
        # a study plan's session plans, each with how many sessions of it a subject runs (from its target: see sessionCountsShown), and arrows to
        # the run plans its runs use, with how many times each is run
        if parent["kind"] == "study":
            counts, targets = self.sessionCountsShown(parent)
            boxes, branches = [], []
            for position, name in enumerate(parent["members"]):
                box = _pglPlanBox(self.planRecordNamed(name), position, count=counts[position])
                box.countKey, box.countTarget = (position, name, None), not targets[position]
                if targets[position]: box.setToolTip(box.toolTip() + f"\nIts sessions are set by {targets[position]['runPlan']!r}: {self.targetText(targets[position])} wanted, rounded up to whole sessions")
                boxes.append(box)
                branches.append(self.sessionRunBoxes(box.record, counts[position], position, targets[position]))
        else: boxes, branches, counts = [_pglPlanBox(self.planRecordNamed(name), position) for position, name in enumerate(parent["members"])], None, []
        if branches:
            # each run plan's loop as wide as its text needs, at the right of boxes all as wide as the widest needs (beside room for their names), so they line up
            runBoxes = [box for held in branches for box in held]
            boxWidth = _pglCatalogGraph.SESSIONWIDTH + _pglPlanBox.COUNTMARGIN + _pglPlanBox.countWidthFor([box.shownCount() for box in runBoxes])
            for box in runBoxes: box.setCountWidth(_pglPlanBox.countWidthFor([box.shownCount()]), boxWidth)
        heading = f"{parent['kind'].capitalize()} plan {parent['name']}: its {memberKind} plans, in order"
        if parent["kind"] == "study" and counts: heading += f" · {sum(counts)} session{'s' if sum(counts) != 1 else ''} in all"
        self.catalogGraph.setBoxes(boxes, back=back, heading=heading, branches=branches,
                                   add=(f"Add {memberKind} plan", f"Add a {memberKind} plan at the end: a new one, one already saved, or one imported from another study plan"), chained=True, selected=selected)

    # =====================================================================
    def sessionRunBoxes(self, record, sessions, position, target):
        """A box for each run plan a session plan's runs use (record: its getPlans record; position: its place in the study plan), in the order they first
        run, each once (runs without one left out), with how many times a subject runs it: sessions (how many sessions of the session plan there are)
        times the runs that use it in each. Typing a number in one makes it the session plan's target (target: its target now, {} for its sessions).
        Clicking one shows the run plan, double-clicking edits it, as clicking a run of the session plan's run order does."""
        if record is None or record["kind"] != "session": return []
        import math
        from collections import Counter
        from .pglPlan import pglStudyPlan
        colors, boxes, order = self.runColors(), [], [name for name in self.sessionOrder(record) if name]
        runs = Counter(order)
        for name in dict.fromkeys(order):
            runPlan = self.planRecordNamed(name)
            if runPlan is None: continue
            count = (sessions or 1) * runs[name]
            box = _pglPlanBox(runPlan, colors=colors, count=count)
            box.countKey, box.countTarget, box.countMaximum = (position, record["name"], name), target.get("runPlan") == name, pglStudyPlan.MAX_TARGET_COUNT
            tip = f"\nA subject runs it {count} time{'s' if count != 1 else ''} in {record['name']!r}: {runs[name]} run{'s' if runs[name] != 1 else ''} in each of its {sessions or 1} session{'s' if (sessions or 1) != 1 else ''}"
            size = len(runPlan["members"]) if runPlan["block"] and runPlan["members"] else None
            if size:
                # a block random run plan: its runs as blocks (a block runs each of its run plans once), typed as whole blocks
                box.countLabel, box.countEditValue = _pglPlanBox.blockText(count, size), math.ceil(count / size)
                tip += f"; {box.countLabel}, a block being a run of each of its {size} run plan{'s' if size != 1 else ''}"
            if box.countTarget:
                box.countEditValue = target["count"]
                tip += f"\nIt sets how many sessions there are: {self.targetText(target)} wanted, rounded up to whole sessions"
            else: tip += f"\nClick the number to type how many {'blocks' if size else 'runs'} of it you want: the sessions are worked out from it"
            box.setToolTip(box.toolTip() + tip)
            boxes.append(box)
        return boxes

    # =====================================================================
    def sessionCountsShown(self, record):
        """How many sessions of each session plan of a study plan (record: its getPlans record) a subject runs, worked out from each target with the
        run orders as shown here (pglStudyPlan.deriveSessionCounts, as getSessionCounts does), and its targets: (counts, targets)."""
        from .pglPlan import pglStudyPlan
        runOrders = [self.sessionOrder(session) if session is not None else [] for session in (self.planRecordNamed(name, record["planID"]) for name in record["members"])]
        counts = pglStudyPlan.deriveSessionCounts(record["sessionCounts"], record["sessionTargets"], len(record["members"]), runOrders, self.blockSizes(record["planID"]))
        targets = pglStudyPlan.alignedTargets(record["sessionTargets"], len(record["members"]))
        # a target run plan no longer in its run order sets nothing: the sessions are as they were set
        for position, target in enumerate(targets):
            if target and target["runPlan"] not in runOrders[position]: targets[position] = {}
        return counts, targets

    # =====================================================================
    def blockSizes(self, studyPlanID=None):
        """How many run plans each block random run plan of a study plan (the one open if None) chooses among, by name."""
        studyPlanID = self.openStudyPlanID() if studyPlanID is None else studyPlanID
        return {record["name"]: len(record["members"]) for record in self.planRecords or [] if record["kind"] == "run" and record["block"] and record["studyPlanID"] == studyPlanID}

    # =====================================================================
    def targetText(self, target):
        """A run plan target's count, e.g. "30 runs" or "12 blocks"."""
        unit = "block" if target["runPlan"] in self.blockSizes() else "run"
        return f"{target['count']} {unit}{'s' if target['count'] != 1 else ''}"

    # =====================================================================
    def drawPipelines(self, selected=None):
        """The saved pipelines, under a dashed New pipeline box; or the pipeline opened (loaded first), to edit: the actions of an action collection, and beside them its steps."""
        if self.pipelineOpen is None:
            boxes = [_pglPipelineBox(record) for record in self.pipelineRecords or []]
            self.catalogGraph.setBoxes(boxes, add=("New pipeline", "Make a new pipeline: name it, then drag actions into its steps"), addFirst=True, selected=selected)
            return
        record = self.pipelineRecord(self.pipelineOpen)
        back, heading = ("All pipelines", "Back to all the pipelines"), f"Pipeline {record['name']}"
        pipeline = self.workingPipeline()
        if pipeline is None:
            item = self.catalogItems.get(("pipeline", self.pipelineOpen))
            if item is None: self.loadCatalogItem(("pipeline", self.pipelineOpen))
            self.catalogGraph.setBoxes([], back=back, heading=heading, message="Loading the pipeline…" if item is None else item[1])
            return
        steps = self.pipelineSteps(pipeline)
        nextStep = _pglSlotBox(len(steps), None, empty=(f"Step {len(steps)}", "Drag an action here to add it", f"step {len(steps)}",
                                                        "The pipeline's next step: drag an action onto it"))
        collections = self.actionCollections()
        collection = self.actionCollection if self.actionCollection in collections or self.actionCollection == self.PIPELINES else next(iter(collections), None)
        changed = self.pipelineOpen in self.pipelineEdits
        unsaved = "  (changed, not saved)" if changed else ""
        # the action collections, then (below a line) the saved pipelines, which run as steps as they are saved when the pipeline runs
        choices = [(name, name) for name in collections] + [None, ("Pipelines", self.PIPELINES)]
        if collection == self.PIPELINES:
            # all but the one being edited (a pipeline cannot run itself)
            boxes = [_pglPipelineBox(other, draggable=True) for other in self.pipelineRecords or [] if other["pipelineID"] != self.pipelineOpen]
            menu, actionsHeading = ("Pipelines", "Choose the action collection to add actions from, or Pipelines to add saved pipelines", choices, collection), "Pipelines: drag them into the steps"
        else:
            boxes = self.collectionBoxes(collection)
            menu = (collection or "No action collections", "Choose the action collection to add actions from, or Pipelines to add saved pipelines", choices, collection)
            actionsHeading = "Actions: drag them into the steps"
        self.catalogGraph.setPipeline(boxes, [_pglStepBox(step, draggable=True) for step in steps] + [nextStep], back=back, heading=heading,
                                      menu=menu, actionsHeading=actionsHeading, stepsHeading=f"Steps: {len(steps)}{unsaved}", changed=changed, selected=selected)

    # the action collection dropdown's choice that shows the saved pipelines instead of a collection's actions
    PIPELINES = ":pipelines"

    # =====================================================================
    def actionCollections(self):
        """The action collections (pglActionCollection._collections), by name: found once."""
        if self.actionCollectionsFound is None:
            from .pglPipeline import pglActionCollection
            with self.busy(): self.actionCollectionsFound = pglActionCollection._collections()
        return self.actionCollectionsFound

    # =====================================================================
    def collectionActions(self, collection):
        """The actions of a collection (by name), in its groups: [(group heading or None, [record: collection, name, description, actionClass])]."""
        import inspect
        collectionClass = self.actionCollections().get(collection)
        if collectionClass is None: return []
        groups = []
        for header, actions in collectionClass._actionGroups():
            records = []
            for name, actionClass in actions:
                description = " ".join(inspect.cleandoc(actionClass.__doc__ or "").split("\n\n", 1)[0].split()) or "No description"
                records.append(dict(collection=collection, name=name, description=description, actionClass=actionClass, color=collectionClass.color))
            groups.append((header, records))
        return groups

    # =====================================================================
    def collectionBoxes(self, collection):
        """A box per action of a collection, with its groups' headings (text) before their actions."""
        items = []
        for header, records in self.collectionActions(collection):
            if header: items.append(header)
            items += [_pglActionClassBox(record) for record in records]
        return items

    # =====================================================================
    def collectionAction(self, collection, name):
        """The record (collectionActions) of a collection's action, or None."""
        return next((record for _, records in self.collectionActions(collection) for record in records if record["name"] == name), None)

    # =====================================================================
    def chooseCollection(self, collection):
        """The action collection dropdown: show its actions, or the saved pipelines (PIPELINES) (remembered for next time)."""
        self.actionCollection = collection
        self.preferences.setValue("actionCollection", collection)
        if self.catalogView == "pipelines" and self.pipelineOpen is not None: self.drawPipelines(self.catalogShown)

    # =====================================================================
    def workingPipeline(self):
        """The pipeline open as shown: with the changes made here (not saved yet), else as loaded; None if it is not loaded."""
        if self.pipelineOpen is None: return None
        edited = self.pipelineEdits.get(self.pipelineOpen)
        if edited is not None: return edited
        return self.catalogItems.get(("pipeline", self.pipelineOpen), (None, None))[0]

    # =====================================================================
    def editablePipeline(self):
        """The pipeline open, to change: the copy with the changes made here (a copy of it as loaded, for the first change); None if it is not loaded."""
        from .pglPipeline import pglPipeline
        edited = self.pipelineEdits.get(self.pipelineOpen)
        if edited is not None: return edited
        loaded = self.catalogItems.get(("pipeline", self.pipelineOpen), (None, None))[0]
        if loaded is None: return None
        copy = pglPipeline.fromJSON(loaded.toJSON(strict=True))
        # it saves as the pipeline loaded (refused if someone changed that meanwhile)
        copy.pipelineID = loaded.pipelineID
        if getattr(loaded, "_catalogReference", None) is not None: copy._catalogReference = dict(loaded._catalogReference)
        return copy

    # =====================================================================
    def changePipeline(self, change, selected=None):
        """Change the pipeline open (change(pipeline), which may raise to refuse it, with why), not saved until Save or leaving it; then redraw it, selecting and showing selected."""
        pipeline = self.editablePipeline()
        if pipeline is None: return False
        try:
            change(pipeline)
        except Exception as error:
            QMessageBox.warning(self, "Pipeline", f"The pipeline was not changed: {pglMessages.formatError(error)}")
            return False
        self.pipelineEdits[self.pipelineOpen] = pipeline
        self.drawPipelines(selected)
        if selected is not None: self.showCatalogDetails(selected)
        elif self.catalogShown is not None: self.showCatalogDetails(self.catalogShown)
        return True

    # =====================================================================
    def pipelineDropped(self, source, index):
        """An action dropped on a step (source ("action", (collection, name))), or a saved pipeline (("pipeline", pipelineID)): a new step there (insertNewStep); or on the box after the steps: the last step. A step dropped on another (("step", its index)): moved to its place."""
        pipeline = self.workingPipeline()
        if pipeline is None: return
        nSteps = len(pipeline.actions)
        index = min(index, nSteps)
        if source[0] in ("action", "pipeline"):
            self.insertNewStep(source, index)
            return
        moving = source[1]
        if moving == index or (moving == nSteps - 1 and index == nSteps): return
        target = min(index, nSteps - 1)

        def change(pipeline):
            # to the place of the step it was dropped on (or last)
            if moving < target: pipeline.move(moving, after=target)
            else: pipeline.move(moving, before=target)
        self.changePipeline(change, ("step", target))

    # =====================================================================
    def pipelineInserted(self, source, position):
        """An action (source ("action", (collection, name))), saved pipeline (("pipeline", pipelineID)) or step (("step", its index)) dropped on the arrow above step position (the number of steps: the box after them): put there, between the steps either side."""
        pipeline = self.workingPipeline()
        if pipeline is None: return
        nSteps = len(pipeline.actions)
        position = min(position, nSteps)
        if source[0] in ("action", "pipeline"):
            self.insertNewStep(source, position)
            return
        moving = source[1]
        # just above or below itself: where it is already
        if position in (moving, moving + 1): return

        def change(pipeline):
            if position < len(pipeline.actions): pipeline.move(moving, before=position)
            else: pipeline.move(moving, after=len(pipeline.actions) - 1)
        self.changePipeline(change, ("step", position - 1 if moving < position else position))

    # =====================================================================
    def insertNewStep(self, source, position):
        """A new step at position (the number of steps: last) of the pipeline open: an action of a collection (source ("action",
        (collection, name))), with its settings' defaults (its configure, which may ask for things, is not called); or a saved
        pipeline (("pipeline", pipelineID)), as a step that runs it as it is saved when the pipeline runs (pglPipelineReference)."""
        from .pglPipeline import pglActionStatus, pglPipelineReference
        if source[0] == "pipeline":
            if source[1] == self.pipelineOpen: return

            def make(): return pglPipelineReference(pipelineID=source[1])
        else:
            record = self.collectionAction(*source[1])
            if record is None: return

            def make():
                step = record["actionClass"]()
                step.status = pglActionStatus.CONFIGURED
                return step

        def change(pipeline):
            if position < len(pipeline.actions): pipeline.insert(make(), before=position)
            else: pipeline.insert(make())
        self.changePipeline(change, ("step", position))

    # =====================================================================
    def moveStep(self, index, offset):
        """Move a step of the pipeline open up (offset -1) or down (+1)."""
        pipeline = self.workingPipeline()
        if pipeline is None or not 0 <= index + offset < len(pipeline.actions): return
        self.changePipeline(lambda pipeline: pipeline.move(index, after=index + offset) if offset > 0 else pipeline.move(index, before=index + offset), ("step", index + offset))

    # =====================================================================
    def removeStep(self, index):
        """Take a step out of the pipeline open (not saved until Save)."""
        pipeline = self.workingPipeline()
        if pipeline is None or not 0 <= index < len(pipeline.actions): return
        remaining = len(pipeline.actions) - 1
        self.changePipeline(lambda pipeline: pipeline.delete(index), ("step", min(index, remaining - 1)) if remaining else None)
        if not remaining:
            self.catalogShown = None
            self.showPaneMessage("")

    # =====================================================================
    def savePipelineEdits(self):
        """Save the pipeline open as changed here; returns whether it was saved (if not, a warning box says why)."""
        pipeline = self.pipelineEdits.get(self.pipelineOpen)
        if pipeline is None: return True
        with self.busy(), pglMessages.collectWarnings() as warnings:
            pipelineID = pipeline.savePipeline(settingsName=self.databaseName())
        if pipelineID is None:
            QMessageBox.warning(self, "Save pipeline", f"{pipeline.name!r} was not saved.\n\n" + "\n\n".join(warnings))
            return False
        # as saved now: what further changes start from; the list is read again (who changed it, when)
        self.pipelineEdits.pop(self.pipelineOpen, None)
        self.catalogItems[("pipeline", pipelineID)] = (pipeline, None)
        self.loadCatalog(self.catalogShown)
        return True

    # =====================================================================
    def pipelineButton(self, action):
        """The pipeline's Save (save it, staying on it) or Revert (drop the changes made here)."""
        if self.pipelineOpen not in self.pipelineEdits: return
        if action == "save":
            if not self.savePipelineEdits(): return
        else: self.pipelineEdits.pop(self.pipelineOpen, None)
        shown = self.catalogShown
        pipeline = self.workingPipeline()
        if shown is not None and shown[0] == "step" and (pipeline is None or shown[1] >= len(pipeline.actions)): shown = None
        self.drawPipelines(shown)
        if shown is not None: self.showCatalogDetails(shown)
        else:
            self.catalogShown = None
            self.showPaneMessage("")

    # =====================================================================
    def newPipeline(self):
        """The New pipeline box: its name and description in a dialog, then saved (with no steps) and opened, to drag actions into."""
        from .pglPipeline import pglPipeline
        name, description = "", None
        while True:
            dialog = _pglNewPipelineDialog(self, name=name, description=description or "")
            if dialog.exec() != QDialog.Accepted: return
            name, description = dialog.values()
            with self.busy(), pglMessages.collectWarnings() as warnings:
                try:
                    pipeline = pglPipeline(name=name, description=description)
                    pipelineID = pipeline.savePipeline(settingsName=self.databaseName())
                except Exception as error:
                    pipelineID = None
                    pglMessages.warning(pglMessages.formatError(error))
            if pipelineID is not None: break
            answer = QMessageBox.warning(self, "New pipeline", "The pipeline was not saved.\n\n" + "\n\n".join(warnings) + "\n\nChange it?", QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes)
            if answer != QMessageBox.Yes: return
        self.catalogItems[("pipeline", pipelineID)] = (pipeline, None)
        self.pipelineOpen = pipelineID
        self.loadCatalog(("pipeline", pipelineID))

    # =====================================================================
    def pipelineSteps(self, pipeline):
        """Each step of a pipeline, for its box: index, name, className, detail (how many settings it has, a nested pipeline's steps,
        or the saved pipeline it runs), color (its action collection's: pglActionCollection._colorOf)."""
        from .pglPipeline import pglActionCollection, pglPipeline, pglPipelineReference
        steps = []
        for index, action in enumerate(pipeline.actions):
            className, name = type(action).__name__, action.name or type(action).__name__
            if isinstance(action, pglPipelineReference):
                saved = self.pipelineRecord(action.pipelineID)
                name = f"Pipeline {saved['name']}" if saved is not None else f"Pipeline {action.pipelineID}"
                detail = f"Saved pipeline #{action.pipelineID} · runs as saved then" if saved is not None else f"Saved pipeline #{action.pipelineID} · not in the database"
            elif isinstance(action, pglPipeline): detail = f"Pipeline · {len(action.actions)} step{'s' if len(action.actions) != 1 else ''}"
            else:
                nSettings = len(pglPipeline._configurationNames(action))
                detail = f"{nSettings} setting{'s' if nSettings != 1 else ''}" if nSettings else "No settings"
            color = pglActionCollection._colorOf(type(action).__module__, type(action).__qualname__)
            steps.append(dict(index=index, name=name, className=className, detail=detail, color=color))
        return steps

    # =====================================================================
    def catalogBoxClicked(self, key):
        if key[0] == "enroll":
            # a dashed puck: enroll a subject, once the click is over
            QTimer.singleShot(0, partial(self.enrollStudySubject, key[1]))
            return
        if key[0] == "addRun":
            # the dotted box after a session plan's runs: another run, once the click is over
            QTimer.singleShot(0, self.addSessionRun)
            return
        self.showCatalogDetails(key)

    # =====================================================================
    def catalogBoxActivated(self, key):
        """Double-click: open a study plan (its session plans), a session plan (its run plans) or a pipeline (to edit it); edit a run plan (or a run's) or a pipeline's step."""
        if key[0] == "plan":
            record = self.planRecord(key[1])
            if record is None: return
            if record["kind"] == "run":
                self.editPlan(key)
                return
            self.planPath.append((key[1], key[2]))
            self.drawCatalog()
            self.showCatalogDetails(key)
        elif key[0] == "slot" and self.catalogView == "plans":
            # a run: its run plan, as one of the session plan's (so a clone takes its place there)
            record = self.openSessionRecord()
            name = self.sessionOrder(record)[key[1]] if record is not None else ""
            runPlan = self.planRecordNamed(name) if name else None
            if runPlan is not None and name in record["members"]: self.editPlan(("plan", runPlan["planID"], record["members"].index(name)))
        elif key[0] == "step" and self.pipelineOpen is not None:
            self.editStep(key[1])
        elif key[0] == "pipeline" and self.pipelineOpen is None:
            self.pipelineOpen = key[1]
            self.drawCatalog()
            self.showCatalogDetails(key)
        elif key[0] == "study" and self.studyOpen is None:
            self.studyOpen = key[1]
            self.drawCatalog()
            self.showCatalogDetails(key)
        elif key[0] in ("subject", "plannedSession") and self.studyOpen == key[1] and self.subjectOpen is None:
            # a subject (or one of their sessions): only them, with their sessions' runs
            self.subjectOpen = key[2]
            self.drawCatalog(key)
            self.showCatalogDetails(key)

    # =====================================================================
    def catalogBack(self):
        """Back up a level, selecting (and showing) the plan or pipeline that was open."""
        if not self.confirmLeaveSession(): return
        if self.catalogView == "plans" and self.planPath:
            planID, position = self.planPath.pop()
            key = ("plan", planID, position)
        elif self.catalogView == "pipelines" and self.pipelineOpen is not None:
            key = ("pipeline", self.pipelineOpen)
            self.pipelineOpen = None
        elif self.catalogView == "studies" and self.subjectOpen is not None:
            key = ("subject", self.studyOpen, self.subjectOpen)
            self.subjectOpen = None
        elif self.catalogView == "studies" and self.studyOpen is not None:
            key = ("study", self.studyOpen)
            self.studyOpen = None
        else: return
        self.drawCatalog(key)
        self.showCatalogDetails(key)

    # =====================================================================
    def catalogAdd(self):
        """
        The dashed box: make a new study plan; or add a session or run
        plan at the end of the plan opened: a new one, one of its experiment
        plan's already saved, or copies of plans imported from another
        study plan. A session plan with run plans can also get a new
        block random run plan.
        """
        from .pglPlan import pglBlockRandomRunPlan
        if self.catalogView == "pipelines":
            if self.pipelineOpen is None: self.newPipeline()
            return
        if self.catalogView == "studies":
            if self.studyOpen is None: self.newStudy()
            return
        if self.catalogView != "plans": return
        if not self.planPath:
            plan = self.newPlan("study")
            if plan is not None: self.afterPlanChange(("plan", plan.planID, None))
            return
        parentID, studyPlanID = self.planPath[-1][0], self.openStudyPlanID()
        parentRecord, studyPlan = self.planRecord(parentID), self.planRecord(studyPlanID)
        memberKind = _pglPlanBox.MEMBERKINDS[parentRecord["kind"]]
        newChoice, blockChoice, importChoice = f"New {memberKind} plan…", "New block random run plan…", "Import from another study plan…"
        choices = [newChoice]
        # a block chooses among the session plan's ordinary run plans, so it needs some
        ordinary = self.blockChoices(parentRecord)
        if parentRecord["kind"] == "session" and ordinary: choices.append(blockChoice)
        if any(record["kind"] == "study" and record["planID"] != studyPlanID for record in self.planRecords or []): choices.append(importChoice)
        choices += [record["name"] for record in self.planRecords or [] if record["kind"] == memberKind and record["studyPlanID"] == studyPlanID]
        choice, accepted = QInputDialog.getItem(self, f"Add {memberKind} plan", f"Add to {parentRecord['kind']} plan {parentRecord['name']!r} (at the end):", choices, 0, False)
        if not accepted: return
        if choice == importChoice:
            self.importPlans(parentRecord, memberKind)
            return
        if parentRecord["kind"] == "session" and choice in parentRecord["members"]:
            # a session plan's run plans are the runs' choices, each listed once
            QMessageBox.information(self, "Add run plan", f"{choice!r} is already one of the run plans of {parentRecord['name']!r}, so it was not added again.\n\n"
                                    "Each run plan is listed once, and can be used for any number of runs: drag it onto each run that uses it.")
            return
        # a new session plan's sessions, as its dialog set them (one already saved: 1)
        nSessions = 1
        if choice in (newChoice, blockChoice):
            if choice == blockChoice:
                edit = lambda plan: plan.edit(ordinary)
                plan = self.saveEditedPlan(edit(pglBlockRandomRunPlan(studyPlan=studyPlan["name"])), "New block random run plan", edit=edit)
            else: plan = self.newPlan(memberKind, studyPlan["name"])
            if plan is None: return
            choice, memberID, nSessions = plan.name, plan.planID, getattr(plan, "nSessions", 1)
        else:
            chosen = self.planRecordNamed(choice)
            if chosen is None: return
            memberID = chosen["planID"]
        parent = self.loadPlanNow(parentID)
        if parent is None: return
        if parent.kind == "study":
            parent.addSessionPlan(choice, nSessions)
        else: setattr(parent, parent.memberTrait, parent.getMembers() + [choice])
        members = parent.getMembers()
        if self.saveMembers(parent, f"Add {memberKind} plan"): self.afterPlanChange(("plan", memberID, len(members) - 1))

    # =====================================================================
    def blockChoices(self, parentRecord, record=None):
        """The run plans a block can choose among: the ordinary run plans (not blocks) of the session plan it is in (parentRecord), or of its study plan (record's) if it is not in one shown."""
        if parentRecord is not None and parentRecord["kind"] == "session": names, studyPlanID = parentRecord["members"], parentRecord["studyPlanID"]
        elif record is not None: names, studyPlanID = None, record["studyPlanID"]
        else: return []
        runs = [plan for plan in self.planRecords or [] if plan["kind"] == "run" and not plan["block"] and plan["studyPlanID"] == studyPlanID]
        if names is None: return [plan["name"] for plan in runs]
        ordinary = {plan["name"] for plan in runs}
        return [name for name in names if name in ordinary]

    # =====================================================================
    def importPlans(self, parentRecord, kind):
        """
        Copy session plans (kind "session") or run plans ("run", blocks with
        their run plans) of another study plan into the one open, chosen
        in a dialog, and add the copies to parentRecord's plan. A copy whose
        name the study plan has already asks for another name; Cancel
        there leaves that plan out (and the plans that need it).
        """
        studyPlanID = self.openStudyPlanID()
        studyPlan = self.planRecord(studyPlanID)
        dialog = _pglImportPlansDialog(self.planRecords or [], studyPlanID, kind, self)
        if dialog.exec() != QDialog.Accepted: return
        chosen = dialog.chosen()
        if not chosen: return
        byID = {record["planID"]: record for record in self.planRecords or []}
        sourceID = byID[chosen[0]]["studyPlanID"]
        source = self.planRecord(sourceID)["name"]
        held = lambda record: [member for member in (self.planRecordNamed(name, sourceID) for name in record["members"]) if member is not None]
        # the plans copied: those chosen and those they hold (a session plan's run plans, a block's), each after those it holds
        copied, seen = [], set()
        def visit(record):
            if record["planID"] in seen: return
            seen.add(record["planID"])
            for member in held(record): visit(member)
            copied.append(record)
        for planID in chosen: visit(byID[planID])
        # their names: one the study plan has already asks for another (Cancel leaves it out, and the plans that hold it)
        taken = {record["name"] for record in self.planRecords or [] if record["kind"] != "study" and record["studyPlanID"] == studyPlanID}
        names, skipped, notes = {}, set(), []
        for record in copied:
            kindName = "block random run" if record["block"] else record["kind"]
            missing = [member["name"] for member in held(record) if member["planID"] in skipped]
            if missing:
                skipped.add(record["planID"])
                notes.append(f"The {kindName} plan {record['name']!r} was not imported: it needs {', '.join(repr(name) for name in missing)}, which {'was' if len(missing) == 1 else 'were'} not.")
                continue
            name = record["name"]
            while name in taken:
                answer, accepted = QInputDialog.getText(self, "Name taken", f"Study plan {studyPlan['name']!r} already has a plan named {name!r}.\n\n"
                                                        f"Give the copy of the {kindName} plan {record['name']!r} (from {source!r}) another name, or Cancel to not import it:",
                                                        QLineEdit.Normal, self.freeName(f"{record['name']} ({source})", taken))
                if not accepted:
                    name = None
                    break
                name = answer.strip() or name
            if name is None:
                skipped.add(record["planID"])
                continue
            taken.add(name)
            names[record["planID"]] = name
        chosen = [planID for planID in chosen if planID not in skipped]
        if not chosen:
            QMessageBox.information(self, f"Import {kind} plans", "Nothing was imported." + ("\n\n" + "\n".join(notes) if notes else ""))
            return
        with self.busy(), pglMessages.collectWarnings() as warnings:
            copies = pglDatabase.copyPlans(chosen, studyPlanID, names={planID: name for planID, name in names.items() if name != byID[planID]["name"]},
                                           settingsName=self.databaseName(), postgres=self.connectedPostgres)
        if copies is None:
            QMessageBox.warning(self, f"Import {kind} plans", "The plans were not imported.\n\n" + "\n\n".join(warnings))
            self.afterPlanChange(None)
            return
        # the copies in the plan open: a study plan's session plans (at the end), or a session plan's run plans (a block's with it)
        added = [names[planID] for planID in chosen]
        if kind == "run":
            for planID in chosen:
                added += [names[member["planID"]] for member in held(byID[planID])]
        parent = self.loadPlanNow(parentRecord["planID"])
        if parent is not None:
            members = parent.getMembers()
            members += [name for name in dict.fromkeys(added) if kind == "session" or name not in members]
            setattr(parent, parent.memberTrait, members)
            self.saveMembers(parent, f"Import {kind} plans")
        if notes: QMessageBox.information(self, f"Import {kind} plans", "\n\n".join(notes))
        self.afterPlanChange(None)

    # =====================================================================
    @staticmethod
    def freeName(name, taken):
        """name, or with " 2" (then " 3", …) added, so it is not one of taken."""
        candidate, number = name, 2
        while candidate in taken:
            candidate, number = f"{name} {number}", number + 1
        return candidate

    # =====================================================================
    def newPlan(self, kind, studyPlanName=None):
        """Make a plan of this kind (a session or run plan in the study plan named studyPlanName) in its dialog and save it (asking again while the save fails); returns it, or None."""
        plan = pglDatabase._planClasses()[kind]()
        if kind != "study": plan.studyPlan = studyPlanName
        return self.saveEditedPlan(plan.edit(), f"New {kind} plan")

    # =====================================================================
    def loadPlanNow(self, planID):
        """Load a plan to change it (as it is in the database now); None, with a warning box, if it can't be."""
        with self.busy(), pglMessages.collectWarnings() as warnings:
            plan = pglDatabase.loadPlan(planID, postgres=self.connectedPostgres)
        if plan is None: QMessageBox.warning(self, "Plans", "The plan could not be loaded.\n\n" + "\n\n".join(warnings))
        return plan

    # =====================================================================
    def saveEditedPlan(self, plan, title, *, edit=None):
        """Save an edited plan (None: cancelled). While the save fails (e.g. the name is taken), say why and offer to edit it again (with edit(plan), default plan.edit()), keeping the edits. Returns the plan saved, or None."""
        while plan is not None:
            with self.busy(), pglMessages.collectWarnings() as warnings:
                planID = pglDatabase.savePlan(plan, settingsName=self.databaseName(), postgres=self.connectedPostgres)
            if planID is not None: return plan
            answer = QMessageBox.warning(self, title, "The plan was not saved.\n\n" + "\n\n".join(warnings) + "\n\nEdit it again?", QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes)
            if answer != QMessageBox.Yes: return None
            plan = edit(plan) if edit is not None else plan.edit()
        return None

    # =====================================================================
    def saveMembers(self, parent, title):
        """Save a plan whose members were changed here; says why in a warning box if it could not be."""
        with self.busy(), pglMessages.collectWarnings() as warnings:
            planID = pglDatabase.savePlan(parent, settingsName=self.databaseName(), postgres=self.connectedPostgres)
        if planID is None: QMessageBox.warning(self, title, f"{parent.name!r} was not saved.\n\n" + "\n\n".join(warnings))
        return planID is not None

    # =====================================================================
    def afterPlanChange(self, selected=None):
        """A plan was saved or deleted: read the plans again and show selected (a box's key)."""
        self.forgetCatalogItems()
        self.loadCatalog(selected)

    # =====================================================================
    def planUses(self, record):
        """How many times plans of its study plan hold the plan of record (twice in one study plan counts twice)."""
        if record["kind"] == "study": return 0
        scope = lambda plan: plan["planID"] if plan["kind"] == "study" else plan["studyPlanID"]
        return sum(plan["members"].count(record["name"]) for plan in self.planRecords or [] if scope(plan) == record["studyPlanID"])

    # =====================================================================
    def uniquePlanName(self, name, studyPlanID=None):
        """name with " copy" (then " copy 2", …) added, so no plan has it where names are unique: a study plan (studyPlanID), or among study plans (None)."""
        if studyPlanID is None: names = {record["name"] for record in self.planRecords or [] if record["kind"] == "study"}
        else: names = {record["name"] for record in self.planRecords or [] if record["kind"] != "study" and record["studyPlanID"] == studyPlanID}
        candidate, number = f"{name} copy", 2
        while candidate in names:
            candidate, number = f"{name} copy {number}", number + 1
        return candidate

    # =====================================================================
    def planParent(self, key):
        """The planID of the plan holding the plan of key (("plan", planID, position)) at that position, or None at the top level."""
        _, planID, position = key
        if position is None: return None
        entries = [entry[0] for entry in self.planPath]
        if (planID, position) in self.planPath:
            index = self.planPath.index((planID, position))
            return entries[index - 1] if index > 0 else None
        return entries[-1] if entries else None

    # =====================================================================
    def editPlan(self, key):
        """Edit a plan in its dialog and save it. A plan used more than once asks first: OK edits it everywhere it is used; Clone edits a copy, put in place of this one."""
        _, planID, position = key
        record = self.planRecord(planID)
        if record is None: return
        # loaded by the click before, unless it is still loading (then now)
        plan = self.catalogItems.get(("plan", planID), (None, None))[0] or self.loadPlanNow(planID)
        if plan is None: return
        uses, parentID = self.planUses(record), self.planParent(key)
        parentRecord = self.planRecord(parentID) if parentID is not None else None
        answer = self.askSharedEdit(record, uses, parentRecord) if uses > 1 else "ok"
        if answer is None: return
        cloning = answer == "clone"
        if cloning: plan = plan.clone(self.uniquePlanName(plan.name, record["studyPlanID"]))
        # a session plan in the study plan open: its dialog's sessions start as shown (the study plan keeps them)
        startSessions = None
        if record["kind"] == "session" and parentRecord is not None and parentRecord["kind"] == "study" and position is not None and position < len(parentRecord["members"]):
            startSessions = plan.nSessions = self.sessionCountsShown(parentRecord)[0][position]
        # a block chooses among the run plans there are now (of the session plan it was clicked in)
        edit = (lambda edited: edited.edit(self.blockChoices(parentRecord, record))) if record["block"] else (lambda edited: edited.edit())
        saved = self.saveEditedPlan(edit(plan), f"Clone {record['kind']} plan" if cloning else f"Edit {record['kind']} plan", edit=edit)
        if saved is None: return
        if cloning and parentRecord is not None:
            # the copy in place of this one, in the plan it was clicked in
            parent = self.loadPlanNow(parentID)
            if parent is None: return
            members = parent.getMembers()
            if position < len(members) and members[position] == record["name"]:
                members[position] = saved.name
                setattr(parent, parent.memberTrait, members)
                if parent.orderTrait:
                    # a session plan's runs that used it use the copy (as saved, and as changed here)
                    setattr(parent, parent.orderTrait, [saved.name if run == record["name"] else run for run in getattr(parent, parent.orderTrait)])
                    if parentID in self.orderEdits: self.orderEdits[parentID] = [saved.planID if memberID == planID else memberID for memberID in self.orderEdits[parentID]]
                if not self.saveMembers(parent, "Clone plan"): return
        if startSessions is not None and saved.nSessions != startSessions:
            # other sessions typed in its dialog: they set its sessions now (as typing them on its loop does)
            parent = self.loadPlanNow(parentID)
            if parent is not None and position < len(parent.sessionPlans) and parent.sessionPlans[position] == saved.name:
                try: parent.setSessionTarget(position, saved.nSessions)
                except ValueError as error: QMessageBox.warning(self, "Sessions of a session plan", str(error))
                else: self.saveMembers(parent, "Sessions of a session plan")
        self.afterPlanChange(("plan", saved.planID, position))

    # =====================================================================
    def sessionOrder(self, record, saved=False):
        """A session plan's run order as shown: its changes made here (which may add or remove runs), else (or if saved) as saved, nRunsPerSession
        runs; a run plan's name per run ("" for none), each one of its run plans."""
        edits = None if saved else self.orderEdits.get(record["planID"])
        if edits is None: order, size = record["order"], record["nRunsPerSession"]
        else: order, size = [self.planRecord(planID)["name"] if planID is not None and self.planRecord(planID) is not None else "" for planID in edits], len(edits)
        return [name if name in record["members"] else "" for name in (list(order) + [""] * size)[:size]]

    # =====================================================================
    def setSessionOrder(self, record, order):
        """Change the run order shown for a session plan (not saved until it is left), and redraw it."""
        if order == self.sessionOrder(record, saved=True): self.orderEdits.pop(record["planID"], None)
        else: self.orderEdits[record["planID"]] = [self.planRecordNamed(name)["planID"] if name else None for name in order]
        self.drawPlans(self.catalogShown)
        if self.catalogShown is not None and (self.catalogShown[0] == "slot" or (self.catalogShown[0] == "plan" and self.catalogShown[1] == record["planID"])): self.showCatalogDetails(self.catalogShown)

    # =====================================================================
    def addSessionRun(self):
        """Another run at the end of the session plan open's run order (not chosen yet), shown and scrolled to."""
        record = self.openSessionRecord()
        if record is None: return
        order = self.sessionOrder(record) + [""]
        self.catalogShown = ("slot", len(order) - 1)
        self.setSessionOrder(record, order)
        self.catalogGraph.scrollOrderToEnd()

    # =====================================================================
    def removeSessionRun(self, index):
        """Take run index out of the session plan open's run order (keeping at least one run)."""
        record = self.openSessionRecord()
        if record is None: return
        order = self.sessionOrder(record)
        if not 0 <= index < len(order) or len(order) <= 1: return
        del order[index]
        self.catalogShown = None
        self.showPaneMessage("")
        self.setSessionOrder(record, order)

    # =====================================================================
    def openSessionRecord(self):
        """The session plan open (its record), or None."""
        record = self.planRecord(self.planPath[-1][0]) if self.catalogView == "plans" and self.planPath else None
        return record if record is not None and record["kind"] == "session" else None

    # =====================================================================
    def orderDropped(self, source, slot):
        """A run plan dropped on a run (source ("member", name)), or a run on another (("slot", index)): put it there, or swap the two. In a pipeline: pipelineDropped."""
        if self.catalogView == "pipelines":
            self.pipelineDropped(source, slot)
            return
        record = self.openSessionRecord()
        if record is None: return
        order = self.sessionOrder(record)
        if slot >= len(order):
            # on the box after the runs: a run plan added as another run, or a run moved to the end
            order.append(source[1] if source[0] == "member" else order.pop(source[1]))
        elif source[0] == "member": order[slot] = source[1]
        else: order[source[1]], order[slot] = order[slot], order[source[1]]
        self.setSessionOrder(record, order)

    # =====================================================================
    def orderCleared(self, slot):
        """A run dragged off the run order: it has no run plan now. A pipeline's step dragged off its steps: taken out."""
        if self.catalogView == "pipelines":
            self.removeStep(slot)
            return
        record = self.openSessionRecord()
        if record is None: return
        order = self.sessionOrder(record)
        order[slot] = ""
        self.setSessionOrder(record, order)

    # =====================================================================
    def askSaveOrder(self, record):
        """Leaving a session plan whose run order was changed here: "save", "discard" (Don't Save) or None (Cancel: stay)."""
        return self.askSave("Save session plan", f"Save the run order of session plan {record['name']!r}?",
                            "It was changed here and is not saved yet. Don't Save drops the changes; Cancel stays on the session plan.")

    # =====================================================================
    def askSave(self, title, question, detail):
        """Leaving something changed here and not saved: "save", "discard" (Don't Save) or None (Cancel: stay)."""
        box = QMessageBox(QMessageBox.Question, title, question, QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, self)
        box.setInformativeText(detail)
        box.button(QMessageBox.Discard).setText("Don't Save")
        box.setDefaultButton(QMessageBox.Save)
        box.exec()
        clicked = box.clickedButton()
        if clicked is box.button(QMessageBox.Save): return "save"
        return "discard" if clicked is box.button(QMessageBox.Discard) else None

    # =====================================================================
    def progressWindow(self, text, title):
        """A busy window for slow work the viewer goes on with meanwhile: Cancel, kept open until the caller closes it. It is a
        tool window of the viewer, so it stays above the viewer when you click there (on macOS a floating panel, hidden while
        another app is in front) rather than going behind it as a plain non-modal window does."""
        progress = QProgressDialog(text, "Cancel", 0, 0, self)
        progress.setWindowTitle(title)
        progress.setWindowFlags((progress.windowFlags() & ~Qt.WindowType_Mask) | Qt.Tool)
        progress.setWindowModality(Qt.NonModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False); progress.setAutoReset(False)
        return progress

    # =====================================================================
    def confirmLeaveSession(self):
        """Before leaving the session plan or pipeline open (back, another view or database, closing): if its run order (or steps) was changed here, ask to save it. Returns whether to go on.
        So too the steps waiting to run on a checkpoint, changed in its History view (confirmLeavePending)."""
        if self.pendingEdits and not self.confirmLeavePending(): return False
        if self.catalogView == "pipelines" and self.pipelineOpen in self.pipelineEdits:
            answer = self.askSave("Save pipeline", f"Save the changes to pipeline {self.pipelineEdits[self.pipelineOpen].name!r}?",
                                  "They were made here and are not saved yet. Don't Save drops them; Cancel stays on the pipeline.")
            if answer is None: return False
            if answer == "save": return self.savePipelineEdits()
            self.pipelineEdits.pop(self.pipelineOpen, None)
            return True
        record = self.openSessionRecord()
        if record is None or record["planID"] not in self.orderEdits: return True
        answer = self.askSaveOrder(record)
        if answer is None: return False
        if answer == "save": return self.saveSessionOrder(record)
        self.orderEdits.pop(record["planID"], None)
        return True

    # =====================================================================
    def saveSessionOrder(self, record):
        """Save a session plan's run order as changed here; returns whether it was saved (if not, a warning box says why)."""
        plan = self.loadPlanNow(record["planID"])
        if plan is None: return False
        # runs added or removed here change how many it has
        plan.runOrder = self.sessionOrder(record)
        plan.nRunsPerSession = len(plan.runOrder)
        if not self.saveMembers(plan, "Save session plan"): return False
        self.orderEdits.pop(record["planID"], None)
        # shown as saved at once; the plans are read again for the rest (who changed it, when)
        record["order"], record["nRunsPerSession"] = plan.getRunOrder(), plan.nRunsPerSession
        self.forgetCatalogItems()
        self.loadCatalog()
        return True

    # =====================================================================
    def orderButton(self, action):
        """The run order's Save (save it, staying on the session plan) or Revert (drop the changes made here); a pipeline's (pipelineButton)."""
        if self.catalogView == "pipelines":
            self.pipelineButton(action)
            return
        record = self.openSessionRecord()
        if record is None or record["planID"] not in self.orderEdits: return
        if action == "save":
            if not self.saveSessionOrder(record): return
        else: self.orderEdits.pop(record["planID"], None)
        self.drawPlans(self.catalogShown)
        if self.catalogShown is not None and (self.catalogShown[0] == "slot" or (self.catalogShown[0] == "plan" and self.catalogShown[1] == record["planID"])): self.showCatalogDetails(self.catalogShown)

    # =====================================================================
    def done(self, result):
        """Closing the viewer: first offer to save a session plan's run order changed here (Cancel keeps it open)."""
        if not self.confirmLeaveSession(): return
        super().done(result)

    # =====================================================================
    def askSharedEdit(self, record, uses, parentRecord):
        """Before editing a plan used more than once: "ok" (edit it everywhere it is used), "clone" (edit a copy, in place of this one in parentRecord's plan) or None (Cancel)."""
        where = ", ".join(repr(name) for name in record["usedBy"])
        box = QMessageBox(QMessageBox.Warning, "Edit shared plan", f"{record['name']!r} is used {uses} times, in {where}.", QMessageBox.Ok | QMessageBox.Cancel, self)
        box.setInformativeText("OK edits it, changing it everywhere it is used. Clone edits a copy instead" + (f", put in place of this one in {parentRecord['name']!r}" if parentRecord else "") + "; the others keep the original.")
        cloneButton = box.addButton("Clone", QMessageBox.ActionRole)
        box.setDefaultButton(QMessageBox.Cancel)
        box.exec()
        if box.clickedButton() is cloneButton: return "clone"
        return "ok" if box.clickedButton() is box.button(QMessageBox.Ok) else None

    # =====================================================================
    def movePlanMember(self, key, offset):
        """Move a plan up (offset -1) or down (+1) in the plan holding it."""
        _, planID, position = key
        parent = self.loadPlanNow(self.planParent(key))
        if parent is None: return
        members, target = parent.getMembers(), position + offset
        if not 0 <= target < len(members) or members[position] != self.planRecord(planID)["name"]: return
        if parent.kind == "study":
            # a session plan's count of sessions, and what sets it, move with it
            parent.moveSessionPlan(position, target)
        else:
            members[position], members[target] = members[target], members[position]
            setattr(parent, parent.memberTrait, members)
        if self.saveMembers(parent, "Move plan"): self.afterPlanChange(("plan", planID, target))

    # =====================================================================
    def setSessionCount(self, countKey, count):
        """A count typed on a session plan in the study plan open, or on a run plan beside it (countKey: (position of the session plan, its name, the run
        plan's name or None)): make it the session plan's target (pglStudyPlan.setSessionTarget), its sessions worked out from it, and save the study plan."""
        position, sessionName, runName = countKey
        parent = self.loadPlanNow(self.openStudyPlanID())
        if parent is None or parent.kind != "study": return
        if position >= len(parent.sessionPlans) or parent.sessionPlans[position] != sessionName: return
        session = self.planRecordNamed(sessionName)
        if session is None: return
        runOrders = [self.sessionOrder(record) if record is not None else [] for record in (self.planRecordNamed(name) for name in parent.sessionPlans)]
        try:
            # the others as shown now (worked out from their targets), then this one's new target
            parent.sessionCounts = parent.getSessionCounts(runOrders, self.blockSizes())
            parent.setSessionTarget(position, count, runPlan=runName, runOrder=runOrders[position], blockSize=self.blockSizes().get(runName))
        except ValueError as error:
            QMessageBox.warning(self, "Sessions of a session plan", str(error))
            return
        if self.saveMembers(parent, "Sessions of a session plan"): self.afterPlanChange(("plan", session["planID"], position))

    # =====================================================================
    def removePlanMember(self, key):
        """Take a plan out of the plan holding it (at this position); the plan itself is kept."""
        _, planID, position = key
        parent = self.loadPlanNow(self.planParent(key))
        if parent is None: return
        members = parent.getMembers()
        if position >= len(members) or members[position] != self.planRecord(planID)["name"]: return
        if parent.kind == "study":
            # a session plan's count of sessions, and what sets it, go with it
            name = parent.removeSessionPlan(position)
            members = parent.getMembers()
        else:
            name = members.pop(position)
            setattr(parent, parent.memberTrait, members)
        if parent.orderTrait and name not in members:
            # the runs that used it are not chosen any more (saved, and changed here)
            setattr(parent, parent.orderTrait, ["" if run == name else run for run in getattr(parent, parent.orderTrait)])
            if parent.planID in self.orderEdits: self.orderEdits[parent.planID] = [None if memberID == planID else memberID for memberID in self.orderEdits[parent.planID]]
        if self.saveMembers(parent, "Remove plan"): self.afterPlanChange(None)

    # =====================================================================
    def deletePlanRecord(self, key):
        """Delete a plan that no plan holds, after asking."""
        record = self.planRecord(key[1])
        if record is None: return
        box = QMessageBox(QMessageBox.Warning, "Delete plan", f"Delete the {record['kind']} plan {record['name']!r}?", QMessageBox.Yes | QMessageBox.Cancel, self)
        inside = sum(plan["kind"] != "study" and plan["studyPlanID"] == record["planID"] for plan in self.planRecords or [])
        if record["kind"] == "study":
            # the studies following it go with it, unless one has sessions
            with self.busy(), pglMessages.collectWarnings() as warnings:
                studies = pglDatabase.getStudies(studyPlan=record["planUUID"], postgres=self.connectedPostgres)
            if studies is None:
                QMessageBox.warning(self, "Delete plan", "The plan was not deleted: the studies following it could not be read.\n\n" + "\n\n".join(warnings))
                return
            withSessions = [study["name"] for study in studies if study["sessions"]]
            if withSessions:
                QMessageBox.warning(self, "Delete plan", f"Study plan {record['name']!r} can't be deleted: {'study' if len(withSessions) == 1 else 'studies'} "
                                    f"{', '.join(repr(name) for name in withSessions)} following it {'has' if len(withSessions) == 1 else 'have'} sessions.\n\n"
                                    "A study plan can't be deleted while a study following it has sessions.")
                return
            text = "It is removed from the database" + (f", with the {inside} session and run plan{'s' if inside != 1 else ''} in it" if inside else "") + "."
            if studies:
                names = ", ".join(f"{study['name']!r} ({len(study['subjects'])} subject{'s' if len(study['subjects']) != 1 else ''} enrolled)" for study in studies)
                text += (f"\n\nThe {'study' if len(studies) == 1 else f'{len(studies)} studies'} following it {'is' if len(studies) == 1 else 'are'} deleted too: {names}. "
                         "The subjects, and any sessions, stay in the database.")
            box.setInformativeText(text)
        else: box.setInformativeText("It is removed from the database. The plans it holds are kept." if record["members"] else "It is removed from the database.")
        box.button(QMessageBox.Yes).setText("Delete")
        box.setDefaultButton(QMessageBox.Cancel)
        if box.exec() != QMessageBox.Yes: return
        with self.busy(), pglMessages.collectWarnings() as warnings:
            deleted = pglDatabase.deletePlan(record["planID"], postgres=self.connectedPostgres)
        if not deleted:
            QMessageBox.warning(self, "Delete plan", "The plan was not deleted.\n\n" + "\n\n".join(warnings))
            return
        self.catalogShown = None
        self.showPaneMessage("")
        self.afterPlanChange(None)

    ################################################################
    # Studies (the Studies view; pglStudy, pglStudy.py)
    ################################################################
    # =====================================================================
    def studyRecord(self, studyID):
        """The study's record (pglDatabase.getStudies), or None."""
        return next((record for record in self.studyRecords or [] if record["studyID"] == studyID), None)

    # =====================================================================
    def drawStudies(self, selected=None):
        """The studies, under a dashed New study box; or the study opened: a back box to all the studies, and a puck per
        subject: those enrolled, each with the sessions they are to run to its right (plannedSessions), then a dashed one for
        each more its target asks for; or the subject opened: their sessions left to right, each with its runs down from it."""
        record = self.studyRecord(self.studyOpen) if self.studyOpen is not None else None
        if record is None:
            self.studyOpen, self.subjectOpen = None, None
            boxes = [_pglStudyBox(study) for study in self.studyRecords or []]
            self.catalogGraph.setBoxes(boxes, add=("New study", "Make a new study: its name, the study plan it follows, how many subjects it aims for, and notes"), addFirst=True, selected=selected)
            return
        enrolled = record["subjects"]
        sessions = self.plannedSessions(record)
        subject = next((subject for subject in enrolled if subject["subjectID"] == self.subjectOpen), None)
        if subject is not None:
            # one subject: each of their sessions, with its runs down from it
            columns = [(self.plannedSessionBox(record, subject["subjectID"], sessions, index), self.plannedRunBoxes(record, session))
                       for index, (session, _, _) in enumerate(sessions)]
            heading = f"Subject {subject['subjectID']} · study {record['name']} · {len(sessions)} session{'s' if len(sessions) != 1 else ''}"
            self.catalogGraph.setSubjectSessions(_pglSubjectPuck(record["studyID"], subject), columns, back=(f"Study {record['name']}", "Back to all the study's subjects"),
                                                 heading=heading, selected=selected)
            return
        self.subjectOpen = None
        pucks = [_pglSubjectPuck(record["studyID"], subject) for subject in enrolled]
        rows = [[self.plannedSessionBox(record, subject["subjectID"], sessions, index) for index in range(len(sessions))] for subject in enrolled]
        from .pglSettings import pglSubjectID
        form = pglSubjectID.formatText(record["subjectIDPrefix"], record["subjectIDDigits"])
        pucks += [_pglSubjectPuck(record["studyID"], None, index, form) for index in range(len(enrolled), record["targetSubjects"])]
        heading = f"Study {record['name']} · study plan: {record['studyPlan']} · {len(enrolled)} of {record['targetSubjects']} subjects enrolled"
        if sessions: heading += f" · {len(sessions)} session{'s' if len(sessions) != 1 else ''} each"
        self.catalogGraph.setPucks(pucks, back=("All studies", "Back to all the studies"), heading=heading, selected=selected, sessions=rows)

    # =====================================================================
    def plannedSessions(self, study):
        """The sessions each subject of a study (study: its getStudies record) is to run, in order: (session plan record, which of its sessions
        (from 1), how many it has) each; as many of each of its study plan's session plans as it asks for (sessionCountsShown), in the order
        pglStudy.getPlannedSessions gives them (pglStudyPlan.sessionSequence), with the run orders as shown here."""
        from .pglPlan import pglStudyPlan
        plan = self.planRecord(study["studyPlanID"])
        if plan is None or plan["kind"] != "study": return []
        counts, _ = self.sessionCountsShown(plan)
        records = [self.planRecordNamed(name, plan["planID"]) for name in plan["members"]]
        return [(records[position], repeat, nRepeats) for position, repeat, nRepeats in pglStudyPlan.sessionSequence(counts) if records[position] is not None]

    # =====================================================================
    @staticmethod
    def plannedSessionBox(study, subjectID, sessions, index):
        """The box of a study's subject's session (index, of sessions: plannedSessions)."""
        record, repeat, nSessions = sessions[index]
        return _pglPlannedSessionBox(study["studyID"], subjectID, record, index + 1, len(sessions), repeat, nSessions)

    # =====================================================================
    def plannedRunBoxes(self, study, record):
        """A box for each run of a session plan (record) of a study's study plan, in its run order: its run plan (a block random one in bands),
        or a dashed box for a run not chosen yet."""
        colors, boxes = self.runColors(study["studyPlanID"]), []
        for index, name in enumerate(self.sessionOrder(record)):
            runPlan = self.planRecordNamed(name, study["studyPlanID"]) if name else None
            if runPlan is None:
                box = _pglSlotBox(index, None)
                # not a run of a run order being edited: nothing to click or drop on
                box.key = None
                box.setToolTip(f"Run {index + 1}: not chosen yet in session plan {record['name']!r}")
            else:
                box = _pglPlanBox(runPlan, colors=colors)
                box.label = f"run {index + 1}"
            boxes.append(box)
        return boxes

    # =====================================================================
    def afterStudyChange(self, selected=None):
        """A study was saved, changed or deleted: read the studies again and show selected (a box's key)."""
        self.loadCatalog(selected)

    # =====================================================================
    def newStudy(self):
        """New study: make a study in its dialog (pglStudy.edit, offering the study plans) and save it (pglDatabase.saveStudy),
        offering to edit it again while the save fails; then open it, to enroll its subjects."""
        from .pglStudy import pglStudy
        studyPlans = [record["name"] for record in self.planRecords or [] if record["kind"] == "study"]
        if not studyPlans:
            QMessageBox.information(self, "New study", "There are no study plans to run a study from.\n\nMake one in Study plans (the view dropdown), then make the study.")
            return
        study = pglStudy().edit(studyPlans)
        while study is not None:
            with self.busy(), pglMessages.collectWarnings() as warnings:
                studyID = pglDatabase.saveStudy(study, postgres=self.connectedPostgres)
            if studyID is not None:
                self.studyOpen = studyID
                self.afterStudyChange(("study", studyID))
                return
            answer = QMessageBox.warning(self, "New study", "\n\n".join(warnings) + "\n\nEdit it again?", QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes)
            if answer != QMessageBox.Yes: return
            study = study.edit(studyPlans)

    # =====================================================================
    def enrollStudySubject(self, studyID):
        """A dashed puck: ask for the subject's ID (the Subject ID dialog) and enroll them in the study (pglDatabase.enrollSubject), asking again while it fails."""
        if self.studyRecord(studyID) is None: return
        while True:
            with pglMessages.collectWarnings() as warnings:
                enrolled = pglDatabase.enrollSubject(studyID, postgres=self.connectedPostgres)
            if enrolled is not None:
                self.afterStudyChange(("subject", studyID, enrolled))
                return
            # cancelled
            if not warnings: return
            answer = QMessageBox.warning(self, "Enroll subject", "\n\n".join(warnings) + "\n\nEnter another subject ID?", QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes)
            if answer != QMessageBox.Yes: return

    # =====================================================================
    def showStudyDetails(self, key):
        """A study in the right pane: what it prints (pglStudy.summaryRows, as pglStudy.print does), its values wrapped to the pane, with Edit… and Delete…
        Copy buffer copies what print() shows, less its header."""
        from .pglStudy import pglStudy
        record = self.studyRecord(key[1])
        if record is None:
            self.showPaneMessage("")
            return
        editTip = "Edit the study: its name, study plan, target number of subjects, subject ID form and notes"
        if record["subjects"]: editTip += f". Its target can't be fewer than the {len(record['subjects'])} enrolled, and its subject ID form is fixed now that subjects are"
        if record["sessions"]: editTip += ". Its study plan is fixed now that it has sessions"
        page, layout = self.catalogPage([("Edit…", editTip, partial(self.editStudyRecord, key[1]), True),
                                         ("Delete…", "Delete the study from the database: its enrolled subjects and list of sessions go with it; the sessions stay", partial(self.deleteStudyRecord, key[1]), True)])
        rows = pglStudy.fromRecord(record).summaryRows()
        holder = QWidget(page)
        holderLayout = QVBoxLayout(holder)
        holderLayout.setContentsMargins(0, 0, 0, 0)
        holderLayout.setSpacing(6)
        self.historyBlocks([{"type": "header", "text": "Study"}, {"type": "facts", "rows": rows}], holderLayout, holder)
        holder.setProperty("copyText", partial(str, "\n".join(f"{label}: {value}" for label, value in rows)))
        layout.addWidget(holder)
        self.showCatalogPage(f"Study {record['name']}", page)

    # =====================================================================
    def showSubjectDetails(self, key):
        """An enrolled subject in the right pane: who enrolled them in the study, and when."""
        _, studyID, subjectID = key
        record = self.studyRecord(studyID)
        subject = next((subject for subject in record["subjects"] if subject["subjectID"] == subjectID), None) if record is not None else None
        if subject is None:
            self.showPaneMessage("")
            return
        when = _pglBox.formatTime(subject["enrolledAt"].astimezone() if subject["enrolledAt"] else None)
        self.showPaneMessage(f"Enrolled in study {record['name']} by {subject['enrolledBy']}, {when}.", f"Subject {subjectID}")

    # =====================================================================
    def editStudyRecord(self, studyID):
        """Edit…: change a study in its dialog (pglStudy.edit, which keeps what its subjects and sessions need) and save it (pglDatabase.saveStudy),
        offering to edit it again while the save fails."""
        from .pglStudy import pglStudy
        record = self.studyRecord(studyID)
        if record is None: return
        studyPlans = [plan["name"] for plan in self.planRecords or [] if plan["kind"] == "study"]
        study = pglStudy.fromRecord(record).edit(studyPlans)
        while study is not None:
            with self.busy(), pglMessages.collectWarnings() as warnings:
                saved = pglDatabase.saveStudy(study, postgres=self.connectedPostgres)
            if saved is not None:
                # shown again as it is now (its box, or its subjects if it is open, redrawn)
                self.afterStudyChange(("study", studyID))
                return
            answer = QMessageBox.warning(self, "Edit study", "\n\n".join(warnings) + "\n\nEdit it again?", QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes)
            if answer != QMessageBox.Yes: return
            study = study.edit(studyPlans)

    # =====================================================================
    def deleteStudyRecord(self, studyID):
        """Delete a study, after asking (pglDatabase.deleteStudy)."""
        record = self.studyRecord(studyID)
        if record is None: return
        box = QMessageBox(QMessageBox.Warning, "Delete study", f"Delete the study {record['name']!r}?", QMessageBox.Yes | QMessageBox.Cancel, self)
        nSubjects, nSessions = len(record["subjects"]), len(record["sessions"])
        box.setInformativeText(f"It is removed from the database, with its {nSubjects} enrolled subject{'s' if nSubjects != 1 else ''} and its list of {nSessions} session{'s' if nSessions != 1 else ''}. "
                               f"The sessions themselves, the subjects and its study plan {record['studyPlan']!r} stay in the database.")
        box.button(QMessageBox.Yes).setText("Delete")
        box.setDefaultButton(QMessageBox.Cancel)
        if box.exec() != QMessageBox.Yes: return
        with self.busy(), pglMessages.collectWarnings() as warnings:
            deleted = pglDatabase.deleteStudy(studyID, postgres=self.connectedPostgres)
        if not deleted:
            QMessageBox.warning(self, "Delete study", "\n\n".join(warnings))
            return
        if self.studyOpen == studyID: self.studyOpen = None
        self.catalogShown = None
        self.showPaneMessage("")
        self.afterStudyChange(None)

    # =====================================================================
    def catalogPage(self, buttons):
        """A right-pane page for a plan, pipeline or step, starting with a row of buttons ((text, tooltip, pressed, enabled)); returns (page, its layout)."""
        page = QWidget()
        page.setObjectName("runDetails")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(6)
        if buttons:
            row = QHBoxLayout()
            row.setContentsMargins(8, 6, 8, 4)
            for text, tooltip, pressed, enabled in buttons:
                button = QPushButton(text)
                button.setAutoDefault(False)
                button.setToolTip(tooltip)
                button.setEnabled(enabled)
                button.clicked.connect(pressed)
                row.addWidget(button)
            row.addStretch(1)
            layout.addLayout(row)
        return page, layout

    # =====================================================================
    @staticmethod
    def addPaneText(layout, text, *, heading=None, problem=False):
        """Text in a catalog page (copied by Copy buffer), under a heading if given."""
        if heading:
            title = QLabel(heading)
            title.setObjectName("cacheHeading")
            title.setContentsMargins(8, 10, 8, 0)
            layout.addWidget(title)
        label = QLabel(text)
        label.setObjectName("runProblem" if problem else "runPrint")
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setContentsMargins(8, 0, 8, 0)
        layout.addWidget(label)

    # =====================================================================
    def showCatalogPage(self, title, page, *, dialogs=False):
        """Put a catalog page in the right pane (opening it), widened for its settings dialog (dialogs) if there is room."""
        page.layout().addStretch(1)
        self.runDisplay.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded if dialogs else Qt.ScrollBarAlwaysOff)
        self.runDisplay.setWidget(page)
        self.runDisplay.verticalScrollBar().setValue(0)
        self.setPaneTitle(title)
        self.paneStack.setCurrentWidget(self.runDisplay)
        self.rightSplitter.showPane(minimumSize=620)
        # widened for a settings dialog only as far as the plans or pipelines drawn beside it still fit
        if dialogs: self.widenPane(page.minimumSizeHint().width() + self.runDisplay.verticalScrollBar().sizeHint().width() - self.runDisplay.viewport().width(),
                                   keep=max(160, int(self.catalogGraph.sceneRect().width()) + 4))

    # =====================================================================
    def showCatalogDetails(self, key):
        """Show a plan, pipeline or pipeline step (a box's key) in the right pane."""
        self.catalogShown = key
        if key[0] == "plan": self.showPlanDetails(key)
        elif key[0] == "pipeline": self.showPipelineDetails(key)
        elif key[0] == "step": self.showStepDetails(key)
        elif key[0] == "actionClass": self.showActionClassDetails(key)
        elif key[0] == "study": self.showStudyDetails(key)
        elif key[0] == "subject": self.showSubjectDetails(key)
        elif key[0] == "slot": self.showRunDetails(key)
        elif key[0] == "plannedSession": self.showPlannedSessionDetails(key)

    # =====================================================================
    def showPlannedSessionDetails(self, key):
        """One of the sessions a study's subject is to run (key ("plannedSession", studyID, subjectID, its index)): its session plan."""
        _, studyID, subjectID, index = key
        study = self.studyRecord(studyID)
        sessions = self.plannedSessions(study) if study is not None else []
        if index >= len(sessions):
            self.catalogShown = None
            self.showPaneMessage("")
            return
        record = sessions[index][0]
        self.showPlanDetails(("plan", record["planID"], None), title=f"Session {index + 1} of {subjectID}: {record['name']}")

    # =====================================================================
    def showRunDetails(self, key):
        """A run of the session plan open (key ("slot", index)): its run plan's settings, or a note that it has none, with Remove run.
        In a pipeline, the box after its steps: how to add one."""
        if self.catalogView == "pipelines":
            self.catalogShown = None
            self.showPaneMessage("Drag an action from the left onto this box to add it as the pipeline's next step, or onto a step to put it there.", f"Step {key[1]}")
            return
        record = self.openSessionRecord()
        order = self.sessionOrder(record) if record is not None else []
        index = key[1]
        if index >= len(order):
            self.catalogShown = None
            self.showPaneMessage("")
            return
        remove = ("Remove run", f"Take run {index + 1} out of the run order (Save keeps the change)" if len(order) > 1 else "A session plan needs at least one run",
                  partial(self.removeSessionRun, index), len(order) > 1)
        runPlan = self.planRecordNamed(order[index]) if order[index] else None
        if runPlan is not None:
            self.showPlanDetails(("plan", runPlan["planID"], None), extraButtons=[remove], title=f"Run {index + 1}: {runPlan['name']}")
            return
        page, layout = self.catalogPage([remove])
        self.addPaneText(layout, f"Run {index + 1} of {record['name']!r} has no run plan yet: drag one of its run plans onto it.")
        self.showCatalogPage(f"Run {index + 1}", page)

    # =====================================================================
    def showPlanDetails(self, key, *, extraButtons=(), title=None):
        """A plan's settings (read-only, with Edit… to change them), the plans it holds, and where it is used; with buttons to move it in or remove it from the plan holding it
        (and extraButtons after them, as for catalogPage). title: the pane's title, if not the plan's kind and name."""
        _, planID, position = key
        record = self.planRecord(planID)
        if record is None:
            self.showPaneMessage("")
            return
        kind = record["kind"]
        kindName = "block random run" if record["block"] else kind
        item = self.catalogItems.get(("plan", planID))
        if item is None: self.loadCatalogItem(("plan", planID))
        plan, problem = item if item is not None else (None, None)
        buttons = [("Edit…", f"Change the {kind} plan's settings", partial(self.editPlan, key), plan is not None)]
        parentID = self.planParent(key)
        parentRecord = self.planRecord(parentID) if parentID is not None else None
        if parentRecord is not None and parentRecord["kind"] == "session":
            buttons.append(("Remove", f"Take it out of {parentRecord['name']!r}'s run plans (the plan itself is kept; runs that use it are cleared)", partial(self.removePlanMember, key), True))
        elif parentRecord is not None:
            nMembers = len(parentRecord["members"])
            buttons += [("Move up", f"Move it earlier in {parentRecord['name']!r}", partial(self.movePlanMember, key, -1), position > 0),
                        ("Move down", f"Move it later in {parentRecord['name']!r}", partial(self.movePlanMember, key, 1), position < nMembers - 1),
                        ("Remove", f"Take it out of {parentRecord['name']!r} (the plan itself is kept)", partial(self.removePlanMember, key), True)]
        if not record["usedBy"]: buttons.append(("Delete…", "Delete the plan from the database", partial(self.deletePlanRecord, key), True))
        buttons += list(extraButtons)
        page, layout = self.catalogPage(buttons)
        if item is None: self.addPaneText(layout, "Loading the plan…")
        elif plan is None: self.addPaneText(layout, problem, problem=True)
        else:
            try:
                dialog = _pglTraitsDialog(plan, parent=page, title=plan.dialogTitle, readOnly=True)
                dialog.setProperty("copyText", partial(self.printedText, plan))
                layout.addWidget(dialog)
            except Exception as error:
                self.addPaneText(layout, f"Could not show its settings: {pglMessages.formatError(error)}", problem=True)
            if kind == "run":
                parameters = self.printedText(plan.taskParameters).strip("\n") if plan.taskParameters is not None else f"The defaults of {plan.taskName or 'its task'} (Edit… sets them)"
                self.addPaneText(layout, parameters, heading="Task parameters")
        memberKind = _pglPlanBox.MEMBERKINDS.get(kind)
        if record["block"]:
            self.addPaneText(layout, "\n".join(record["members"]) or "None yet: Edit… chooses them.", heading="Run plans in the block")
        if kind == "session":
            blocks = {plan["name"]: plan["members"] for plan in self.planRecords or [] if plan["block"] and plan["studyPlanID"] == record["studyPlanID"]}
            runPlans = [name + (f" (block random: {', '.join(blocks[name])})" if name in blocks else "") for name in record["members"]]
            self.addPaneText(layout, "\n".join(runPlans) or "None yet: double-click it, then Add run plan.", heading="Run plans")
            order = "\n".join(f"{number}. {name or '(not chosen yet)'}" for number, name in enumerate(self.sessionOrder(record), 1))
            self.addPaneText(layout, order + ("\n\nChanged here, not saved yet: saving is offered on leaving the session plan." if planID in self.orderEdits else ""), heading="Run order")
        elif memberKind:
            members = "\n".join(f"{number}. {name}" for number, name in enumerate(record["members"], 1)) or f"None yet: double-click it, then Add {memberKind} plan."
            self.addPaneText(layout, members, heading=f"{memberKind.capitalize()} plans")
        if kind != "study":
            uses = self.planUses(record)
            usedIn = ", ".join(record["usedBy"]) + (f" ({uses} times)" if uses > len(record["usedBy"]) else "") if record["usedBy"] else f"Not in any {'session' if kind == 'run' else 'study'} plan."
            self.addPaneText(layout, usedIn, heading="Used in")
            self.addPaneText(layout, record["studyPlan"], heading="Study plan")
        self.addPaneText(layout, self.catalogDates(record), heading="Saved")
        self.showCatalogPage(title or f"{kindName.capitalize()} plan: {record['name']}", page, dialogs=plan is not None)

    # =====================================================================
    @staticmethod
    def catalogDates(record):
        """Who made a plan or pipeline and when, and who last changed it."""
        when = lambda moment: _pglBox.formatTime(moment.astimezone() if moment is not None else None)
        return f"Created by {record['createdBy']}, {when(record['createdAt'])}\nUpdated by {record['updatedBy']}, {when(record['updatedAt'])}"

    # =====================================================================
    def showPipelineDetails(self, key):
        """A pipeline's description and steps (double-click it to show them as boxes, each with its settings)."""
        record = self.pipelineRecord(key[1])
        if record is None:
            self.showPaneMessage("")
            return
        item = self.catalogItems.get(key)
        if item is None: self.loadCatalogItem(key)
        opened = self.pipelineOpen == key[1]
        remove = ("Remove pipeline…", "Delete the pipeline from the database (also in its right-click menu)", partial(self.removePipeline, key[1]), True)
        page, layout = self.catalogPage([remove] if opened else [("Edit steps", "Open it to edit its steps (or double-click it)", partial(self.catalogBoxActivated, key), True), remove])
        if record["description"]: self.addPaneText(layout, record["description"], heading="Description")
        pipeline = self.workingPipeline() if opened else (item[0] if item is not None else None)
        if item is None and pipeline is None: self.addPaneText(layout, "Loading the pipeline…", heading="Steps")
        elif pipeline is None: self.addPaneText(layout, item[1], heading="Steps", problem=True)
        else:
            steps = self.pipelineSteps(pipeline)
            text = "\n".join(f"{step['index']}. {step['name']}" + (f" ({step['className']})" if step["className"] != step["name"] else "") + f" · {step['detail']}" for step in steps) or "No steps yet."
            if opened and key[1] in self.pipelineEdits: text += "\n\nChanged here, not saved yet: Save saves it (saving is offered on leaving it too)."
            self.addPaneText(layout, text, heading="Steps")
        self.addPaneText(layout, self.catalogDates(record), heading="Saved")
        self.showCatalogPage(f"Pipeline: {record['name']}", page)

    # =====================================================================
    def catalogMenu(self, key, position):
        """The right-click menu of a saved pipeline's box (key ("pipeline", pipelineID)) or a run of the session plan open (("slot", index)), at position (global)."""
        if key[0] == "slot" and self.catalogView == "plans":
            record = self.openSessionRecord()
            order = self.sessionOrder(record) if record is not None else []
            if key[1] >= len(order): return
            menu = QMenu(self)
            action = menu.addAction("Remove run", partial(self.removeSessionRun, key[1]))
            action.setEnabled(len(order) > 1)
            action.setToolTip(f"Take run {key[1] + 1} out of the run order (Save keeps the change)" if len(order) > 1 else "A session plan needs at least one run")
            menu.setToolTipsVisible(True)
            menu.exec(position)
            return
        if key[0] != "pipeline" or self.pipelineRecord(key[1]) is None: return
        menu = QMenu(self)
        menu.addAction("Edit steps", partial(self.catalogBoxActivated, key)).setToolTip("Open it to edit its steps (or double-click it)")
        menu.addSeparator()
        menu.addAction("Remove pipeline…", partial(self.removePipeline, key[1])).setToolTip("Delete the pipeline from the database")
        menu.setToolTipsVisible(True)
        menu.exec(position)

    # =====================================================================
    def removePipeline(self, pipelineID):
        """Delete a saved pipeline from the database, after asking. If it is open, it is closed (with any changes made here)."""
        record = self.pipelineRecord(pipelineID)
        if record is None: return
        box = QMessageBox(QMessageBox.Warning, "Remove pipeline", f"Remove pipeline {record['name']!r} from the database?", QMessageBox.Yes | QMessageBox.Cancel, self)
        unsaved = " The changes made to it here, not saved yet, are dropped too." if pipelineID in self.pipelineEdits else ""
        box.setInformativeText("It is deleted for everyone using this database. Sessions run with it keep their own copy of its steps in their history." + unsaved)
        box.button(QMessageBox.Yes).setText("Remove")
        box.setDefaultButton(QMessageBox.Cancel)
        if box.exec() != QMessageBox.Yes: return
        with self.busy(), pglMessages.collectWarnings() as warnings:
            deleted = pglDatabase.deletePipeline(pipelineID, postgres=self.connectedPostgres)
        if not deleted:
            QMessageBox.warning(self, "Remove pipeline", "The pipeline was not removed.\n\n" + "\n\n".join(warnings))
            return
        self.pipelineEdits.pop(pipelineID, None)
        if self.pipelineOpen == pipelineID: self.pipelineOpen = None
        self.pipelineRecords = None
        self.catalogShown = None
        self.showPaneMessage("")
        self.forgetCatalogItems()
        self.loadCatalog()

    # =====================================================================
    @staticmethod
    def stepDialog(action, *, parent=None, title="Step", readOnly=False):
        """The settings dialog of a pipeline step, showing only its configuration (pglPipeline._configurationNames), not the bookkeeping every action has."""
        from .pglPipeline import pglPipeline
        names = set(pglPipeline._configurationNames(action))
        dialog = _pglTraitsDialog(action, parent=parent, title=title, readOnly=readOnly)
        for name in list(dialog.traitWidgets.get(("root",), {})):
            if name not in names: dialog.visible(name, False)
        return dialog

    # =====================================================================
    def openPipelineStep(self, index):
        """The opened pipeline (as changed here, if it was) and its step at index, or (None, None) if they are not loaded."""
        pipeline = self.workingPipeline()
        if pipeline is None or not 0 <= index < len(pipeline.actions): return None, None
        return pipeline, pipeline.actions[index]

    # =====================================================================
    def showStepDetails(self, key):
        """A pipeline step's settings (read-only), with Edit… to change them."""
        from .pglPipeline import pglPipeline, pglPipelineReference
        index = key[1]
        pipeline, action = self.openPipelineStep(index)
        if action is None:
            self.showPaneMessage("")
            return
        if isinstance(action, pglPipelineReference):
            self.showReferenceStepDetails(pipeline, index, action)
            return
        name = action.name or type(action).__name__
        nested = isinstance(action, pglPipeline)
        settings = [] if nested else pglPipeline._configurationNames(action)
        last = len(pipeline.actions) - 1
        page, layout = self.catalogPage([("Show code", "Show the step's code, from the file it is in here" if not nested else "A pipeline of its own: show its steps' code",
                                          partial(self.showActionCode, key, type(action)), not nested),
                                         ("Edit…", "Change the step's settings (or double-click it); Save saves them in the pipeline", partial(self.editStep, index), bool(settings)),
                                         ("Move up", "Make it the step before", partial(self.moveStep, index, -1), index > 0),
                                         ("Move down", "Make it the step after", partial(self.moveStep, index, 1), index < last),
                                         ("Remove", "Take it out of the pipeline (Revert brings it back, until Save)", partial(self.removeStep, index), True)])
        # what it is, as the History view shows an action that ran (historyBlocks): what it does, its code, where it is, what it makes and uses
        self.historyBlocks([{"type": "header", "text": "Action"}, {"type": "facts", "rows": self.stepFacts(pipeline, index, action)},
                            {"type": "header", "text": "Parameters"}], layout, page)
        if nested: self.addPaneText(layout, "A pipeline of its own: change its steps in code with pipeline.get(step).configure(childStep, …).")
        elif not settings: self.addPaneText(layout, "This step has no settings.")
        else:
            try:
                dialog = self.stepDialog(action, parent=page, title=name, readOnly=True)
                dialog.setProperty("copyText", partial(self.stepText, action))
                layout.addWidget(dialog)
            except Exception as error:
                self.addPaneText(layout, f"Could not show its settings: {pglMessages.formatError(error)}", problem=True)
        self.showCatalogPage(f"Step {index}: {name}", page, dialogs=bool(settings))

    # =====================================================================
    def showReferenceStepDetails(self, pipeline, index, action):
        """A step that runs a saved pipeline (pglPipelineReference): which, and its steps as saved now (loaded if they are not), which
        it runs as they are saved when the pipeline runs."""
        last = len(pipeline.actions) - 1
        saved = self.pipelineRecord(action.pipelineID)
        name = saved["name"] if saved is not None else f"{action.pipelineID}"
        page, layout = self.catalogPage([("Move up", "Make it the step before", partial(self.moveStep, index, -1), index > 0),
                                         ("Move down", "Make it the step after", partial(self.moveStep, index, 1), index < last),
                                         ("Remove", "Take it out of the pipeline (Revert brings it back, until Save)", partial(self.removeStep, index), True)])
        facts = [("Runs", f"Saved pipeline {name} (#{action.pipelineID}), as it is saved when this pipeline runs: its steps run in this step's place, "
                          "each recorded in the session's history as an action of its own")]
        self.historyBlocks([{"type": "header", "text": "Step"}, {"type": "facts", "rows": facts + [fact for fact in self.stepFacts(pipeline, index, action) if fact[0] == "Step"]}], layout, page)
        if saved is None:
            self.addPaneText(layout, f"Pipeline #{action.pipelineID} is not in the database (it may have been deleted): running this pipeline stops at this step.", heading="Its steps", problem=True)
        else:
            item = self.catalogItems.get(("pipeline", action.pipelineID))
            if item is None: self.loadCatalogItem(("pipeline", action.pipelineID))
            if item is None: text = "Loading the pipeline…"
            elif item[0] is None: text = item[1]
            else: text = "\n".join(f"{step['index']}. {step['name']} · {step['detail']}" for step in self.pipelineSteps(item[0])) or "No steps yet."
            self.addPaneText(layout, text, heading="Its steps, as saved now", problem=item is not None and item[0] is None)
        self.showCatalogPage(f"Step {index}: pipeline {name}", page)

    # =====================================================================
    @staticmethod
    def stepFacts(pipeline, index, action):
        """What a pipeline step is, as [(label, value)]: what it does (its documentation's first paragraph), its code, its place in the
        pipeline, the products it makes (its outputName and outputLabel) and those it uses (its product selectors)."""
        import inspect
        from .pglPipeline import pglProductSelector
        facts = []
        doc = inspect.getdoc(type(action)) or ""
        purpose = " ".join(doc.strip().split("\n\n")[0].split())
        if purpose: facts.append(("Does", purpose))
        version = getattr(action, "version", None)
        facts.append(("Action", f"{type(action).__module__}.{type(action).__qualname__}" + (f", version {version}" if version else "")))
        def stepName(step): return step.name or type(step).__name__
        steps = pipeline.actions
        where = f"{index + 1} of {len(steps)}"
        if index > 0: where += f", after #{index - 1} {stepName(steps[index - 1])}"
        if index < len(steps) - 1: where += f", before #{index + 1} {stepName(steps[index + 1])}"
        facts.append(("Step", where))
        # the products it makes: its outputName (with its label), and its corrected images if it applies them itself (deferApply=False)
        traits = action.trait_names() if hasattr(action, "trait_names") else []
        made = []
        for nameTrait, labelTrait in (("outputName", "outputLabel"), ("correctedOutputName", "correctedOutputLabel")):
            if nameTrait not in traits or not getattr(action, nameTrait): continue
            if nameTrait == "correctedOutputName" and getattr(action, "deferApply", False): continue
            label = getattr(action, labelTrait, "") if labelTrait in traits else ""
            made.append(f"{label} ({getattr(action, nameTrait)})" if label else str(getattr(action, nameTrait)))
        if made: facts.append(("Makes", "; ".join(made)))
        used = [f"{selector.productName or selector.productID}" + (f" ({selector.kind})" if selector.kind else "") + f", its {name}"
                for name in traits if isinstance(selector := getattr(action, name, None), pglProductSelector)]
        if used: facts.append(("Uses", "; ".join(used)))
        return facts

    # =====================================================================
    @staticmethod
    def stepText(action):
        """A step's settings as name = value lines, for copying."""
        from .pglPipeline import pglPipeline
        return "\n".join(f"{name} = {getattr(action, name)!r}" for name in pglPipeline._configurationNames(action))

    # =====================================================================
    def editStep(self, index):
        """Change a pipeline step's settings in its dialog (pipeline.configure), not saved until Save or leaving the pipeline."""
        from .pglPipeline import pglPipeline, pglPipelineReference
        pipeline, action = self.openPipelineStep(index)
        if action is None or isinstance(action, pglPipelineReference): return
        names = pglPipeline._configurationNames(action)
        dialog = self.stepDialog(action, parent=self, title=f"Step {index}: {action.name or type(action).__name__}")
        if dialog.exec() != QDialog.Accepted: return
        edited = dialog.settings

        def differs(first, second):
            try:
                return not bool(first == second)
            except Exception:
                return True  # e.g. arrays, which do not compare to one truth value
        changes = {name: getattr(edited, name) for name in names if differs(getattr(edited, name), getattr(action, name))}
        if not changes: return
        self.changePipeline(lambda pipeline: pipeline.configure(index, **changes), ("step", index))

    # =====================================================================
    def showActionClassDetails(self, key):
        """An action of a collection: what it does and its settings' defaults, with a button to add it as the pipeline's last step."""
        import inspect
        from .pglPipeline import pglPipeline
        _, collection, name = key
        record = self.collectionAction(collection, name)
        if record is None:
            self.showPaneMessage("")
            return
        pipeline = self.workingPipeline()
        nSteps = len(pipeline.actions) if pipeline is not None else 0
        page, layout = self.catalogPage([("Show code", "Show the action's code, from the file it is in here", partial(self.showActionCode, key, record["actionClass"]), True),
                                         ("Add as last step", "Add it at the end of the pipeline's steps (or drag it there, or onto a step)",
                                          partial(self.pipelineDropped, ("action", (collection, name)), nSteps), pipeline is not None)])
        self.addPaneText(layout, inspect.cleandoc(record["actionClass"].__doc__ or "") or "No description.", heading="What it does")
        settings = False
        try:
            action = record["actionClass"]()
            settings = bool(pglPipeline._configurationNames(action))
            if settings:
                self.addPaneText(layout, "A new step starts with these; Edit… on the step changes them.", heading="Settings (defaults)")
                dialog = self.stepDialog(action, parent=page, title=name, readOnly=True)
                dialog.setProperty("copyText", partial(self.stepText, action))
                layout.addWidget(dialog)
            else: self.addPaneText(layout, "It has no settings.", heading="Settings")
        except Exception as error:
            self.addPaneText(layout, f"Could not show its settings: {pglMessages.formatError(error)}", problem=True)
        self.showCatalogPage(f"Action: {collection}.{name}", page, dialogs=settings)

    # =====================================================================
    @staticmethod
    def actionSource(actionClass):
        """An action class's code as it is here: {"name": module.qualname, "source", "path", "line": where it starts in path};
        source None, with "note" saying why, if it cannot be read."""
        import inspect
        name = f"{actionClass.__module__}.{actionClass.__qualname__}"
        try:
            lines, line = inspect.getsourcelines(actionClass)
            return dict(name=name, source="".join(lines), path=inspect.getsourcefile(actionClass), line=line)
        except (OSError, TypeError) as error:
            return dict(name=name, source=None, path=None, line=None, note=f"The code of {name} could not be read: {error}")

    # =====================================================================
    def showActionCode(self, key, actionClass):
        """Show code (an action of a collection, or a pipeline step, in the Pipelines view): the action's code as it is here, with its
        line numbers in its file, under Summary (back to its details, key), Copy code and Open in <code editor> (its file, at its first
        line, in the code editor chosen in the viewer settings: pglDialogs.codeEditorName)."""
        from .pglDialog import pglDialogs
        code = self.actionSource(actionClass)
        source, path, line = code["source"], code["path"], code["line"]
        page, layout = self.catalogPage([("◀  Summary", "Back to what the action is and its settings", partial(self.showCatalogDetails, key), True)])
        row = layout.itemAt(0).layout()
        # Copy code and Open in <code editor>, after Summary
        copyButton = QPushButton("Copy code")
        copyButton.setAutoDefault(False)
        copyButton.setToolTip("Copy the action's code to the clipboard")
        copyButton.setEnabled(source is not None)
        copyButton.clicked.connect(lambda: self.copyText(copyButton, source))
        row.insertWidget(1, copyButton)
        editor = pglDialogs.codeEditorName()
        openButton = QPushButton(f"Open in {editor}")
        openButton.setAutoDefault(False)
        openButton.setToolTip(f"Open {path} in {editor}, at line {line} (Viewer settings: Code editor chooses the editor)" if path else "Its file is not known")
        openButton.setEnabled(bool(path))
        openButton.clicked.connect(partial(self.openInEditor, path, line, f"the code of {code['name']}"))
        row.insertWidget(2, openButton)
        self.historyBlocks([{"type": "header", "text": "Code"},
                            {"type": "facts", "rows": [("Code", code["name"]), ("File", f"{path}, line {line}" if path else "not known")], "code": True}], layout, page)
        if source is None: self.addPaneText(layout, code["note"], problem=True)
        else:
            view = QLabel(self.codeHtml(source, line))
            view.setObjectName("runPrint")
            view.setTextFormat(Qt.RichText)
            view.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            view.setTextInteractionFlags(Qt.TextSelectableByMouse)
            view.setContentsMargins(8, 4, 8, 0)
            # Copy buffer copies the code (without the line numbers)
            view.setProperty("copyText", partial(str, source))
            layout.addWidget(view)
        self.showCatalogPage(f"Code: {code['name']}", page)
        # long lines scroll sideways (the pane is not widened for them)
        self.runDisplay.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

    # =====================================================================
    def openInEditor(self, path, line, what):
        """Open a file at a line in the code editor chosen in the viewer settings (pglDialogs._openInEditor, as a notebook opens one); a
        box says why if it could not be opened (e.g. the editor is not installed)."""
        from .pglDialog import pglDialogs
        editor = pglDialogs.codeEditorName()
        with pglMessages.collectWarnings() as warnings, self.busy():
            opened = pglDialogs._openInEditor(path, line, what=what)
        if not opened: QMessageBox.warning(self, f"Open in {editor}", re.sub(r"^\(.*?\)\s*", "", warnings[-1]) if warnings else f"{editor} did not open {path}.")

    # =====================================================================
    def newNotebook(self, record):
        """Edit in … (a session's menu): ask what the notebook starts with (_pglNewNotebookDialog), then write it in the session's cache
        folder (pglDatabase.getSessionCacheFolder, with the open connection) and open it in the code editor, as pglSession.newNotebook does
        from a notebook; a box says why if it could not."""
        from .pglDialog import pglDialogs
        from .pglSession import pglSession
        editor, sessionID = pglDialogs.codeEditorName(), record["sessionID"]
        dialog = _pglNewNotebookDialog(sessionID, editor, self.notebookLocation(), self)
        if dialog.exec() != QDialog.Accepted: return
        imports, helpTopics = dialog.choices()
        chosen = dialog.destination()
        # a folder chosen is offered first next time
        if chosen is not None: self.preferences.setValue("notebookLocation", dialog.locationField.text().strip())
        with pglMessages.collectWarnings() as warnings, self.busy():
            if chosen is None:
                folder = pglDatabase.getSessionCacheFolder(sessionID, settingsName=self.databaseSelector.currentText() or None, postgres=self.connectedPostgres)
                chosen = None if folder is None else folder / "notebooks"
            path = pglSession.newNotebook(sessionID, imports=imports, help=helpTopics, destination=chosen) if chosen is not None else None
        if path is None or warnings:
            QMessageBox.warning(self, f"Edit in {editor}", re.sub(r"^\(.*?\)\s*", "", warnings[-1]) if warnings else f"Could not write a notebook for session {sessionID}.")

    # =====================================================================
    def notebookLocation(self):
        """The folder the Edit in … dialog offers for notebookLocation: the one used last (remembered in the viewer's preferences), else
        the default PGL settings' dataPath (pglSettingsManager.getSettings())."""
        remembered = self.preferences.value("notebookLocation")
        if remembered: return str(remembered)
        from .pglSettings import pglSettingsManager
        try:
            settings = pglSettingsManager.getSettings()
        except Exception as error:
            pglMessages.warning(f"The default settings' data folder is not offered for notebooks: {pglMessages.formatError(error)}", level=1)
            return ""
        return str(getattr(settings, "dataPath", "") or "")

    # =====================================================================
    def sessionMenu(self, record, position):
        """A session's menu (right-click on its box): what can be done with it."""
        from .pglDialog import pglDialogs
        deleted = bool(record.get("deleted"))
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        # first, Edit in <code editor>…, set apart: a new notebook that loads the session, opened in the code editor (newNotebook)
        editNotebook = menu.addAction(f"Edit in {pglDialogs.codeEditorName()}…")
        editNotebook.setToolTip("Start a notebook that loads the session, with the imports and help you choose, and open it in the code editor chosen in the Viewer settings"
                                if not deleted else "Undelete the session first")
        editNotebook.setEnabled(not deleted)
        menu.addSeparator()
        applyPipeline = menu.addAction("Apply pipeline…")
        applyPipeline.setToolTip("Run a saved pipeline on the session, saving the result as a new checkpoint" if not deleted else "Undelete the session first")
        applyPipeline.setEnabled(not deleted and self.connectedPostgres is not None)
        savePipeline = menu.addAction("Save pipeline…")
        savePipeline.setToolTip("Save the actions in the session's history as a pipeline, to run on other sessions" if not deleted else "Undelete the session first")
        savePipeline.setEnabled(not deleted)
        # a checkpoint with actions waiting to run, which no run is at work on (red): run them
        continueRun = None
        if record.get("pending"):
            stopped = self.sessionGraph.isStopped(record)
            continueRun = menu.addAction("Run…" if self.sessionGraph.isConfigured(record) else "Continue running…")
            continueRun.setToolTip(f"Run the {_pglCheckpointBox.pendingText(record['pending'])} waiting on it, from {record['pending'].get('next')}" if stopped
                                   else "Undelete the session first" if deleted else "A run is at work on it")
            continueRun.setEnabled(stopped and self.connectedPostgres is not None)
        # the run that stopped on it (its box is not drawn: this checkpoint says how it ended), for its error and log
        endedRun = self.sessionGraph.endedRun(record) if record.get("pending") and self.sessionGraph.isStopped(record) else None
        showRun = None
        # dismissed (Dismiss this message) after it failed: its box and messages come back, for everyone (restoreActionRun)
        restore = endedRun is not None and endedRun.get("dismissed") and endedRun["condition"] == "failed"
        if endedRun is not None:
            showRun = menu.addAction(f"Show run {endedRun['runID']}'s messages again" if restore else f"Show run {endedRun['runID']}")
            showRun.setToolTip(f"Bring back run {endedRun['runID']}'s box, with its error and log, for everyone (it was dismissed)" if restore
                               else f"How run {endedRun['runID']} ended, with its error and log")
            showRun.setEnabled(not restore or self.connectedPostgres is not None)
        # its MRI scans in the volume viewer, set apart: those linked to runs, all of them, the alignment scan (each when there is one)
        scanChoices = self.sessionScanChoices(record)
        scanActions = {}
        if scanChoices is not None:
            menu.addSeparator()
            if not scanChoices:
                reading = menu.addAction("Reading the session's scans…")
                reading.setEnabled(False); reading.setToolTip("Right-click again in a moment to view them")
            for text, tip, scanIndices in scanChoices:
                action = menu.addAction(text); action.setToolTip(tip)
                action.setEnabled(scanIndices is not None)
                if scanIndices is not None: scanActions[action] = scanIndices
        # Apply action…, set apart: one action from PGL's action collections, run on the session as a pipeline is
        menu.addSeparator()
        applyAction = menu.addAction("Apply action…")
        applyAction.setToolTip("Choose an action from an action collection, configure it and run it on the session, saving the result as a new checkpoint"
                               if not deleted else "Undelete the session first")
        applyAction.setEnabled(not deleted and self.connectedPostgres is not None)
        menu.addSeparator()
        permissions = self.myAccount["permissions"] if self.myAccount is not None else None
        # Delete… (Undelete… once deleted), set apart, for logins with the remove permission
        deleteSession = undeleteSession = None
        if permissions is not None and "remove" in permissions:
            menu.addSeparator()
            if deleted:
                undeleteSession = menu.addAction("Undelete…")
                undeleteSession.setToolTip("Undelete the session (with the sessions deleted together with it), after asking")
                undeleteSession.setEnabled(self.connectedPostgres is not None)
            else:
                _, _, downstream, _ = self.sessionLineage(record["sessionID"])
                busy = bool(record.get("pending")) and not self.sessionGraph.isStopped(record)
                deleteSession = menu.addAction("Delete…")
                deleteSession.setToolTip("A run is at work on it" if busy else "Delete the session, after asking: it stops appearing in lists, its files stay until cleared, and it can be undeleted"
                                         + (f" (with the {len(downstream)} session{'s' if len(downstream) != 1 else ''} downstream of it, which go too)" if downstream else ""))
                deleteSession.setEnabled(not busy and self.connectedPostgres is not None)
        # its metadata (the checkpoint's name, its session's experiment name and subject ID: pglAccounts.py), set apart; its notes and QA
        # are reached from its box instead (its notes corner and QA mark)
        menu.addSeparator()
        connected = self.connectedPostgres is not None
        canEdit = permissions is not None and "edit" in permissions
        editMetadata = menu.addAction("Edit metadata…")
        editMetadata.setEnabled(connected and canEdit and not deleted)
        editMetadata.setToolTip("Undelete the session first" if deleted else "Needs the edit permission (Accounts)" if not canEdit else
                                "Edit the checkpoint's name, or its session's experiment name or subject ID (for every checkpoint of the session), after asking")
        showEdits = menu.addAction("Show metadata edits…")
        showEdits.setEnabled(connected and bool(record.get("metadataEdited")))
        showEdits.setToolTip("Every edit of the checkpoint's name, experiment name and subject ID, with who made it and when; and a revert to the originals"
                             if record.get("metadataEdited") else "Its metadata was never edited")
        chosen = menu.exec(position)
        if chosen is savePipeline: self.saveSessionPipeline(record)
        elif chosen is applyPipeline: self.applyPipeline(record)
        elif chosen is applyAction: self.applyAction(record)
        elif chosen is editNotebook: self.newNotebook(record)
        elif chosen is not None and chosen is continueRun: self.continueRun(record)
        elif chosen is not None and chosen is showRun and restore: self.restoreActionRun(endedRun)
        elif chosen is not None and chosen is showRun: self.showActionRunSession(endedRun)
        elif chosen is not None and chosen is deleteSession: self.deleteSessionFromMenu(record)
        elif chosen is not None and chosen is undeleteSession: self.askUndelete(record)
        elif chosen is editMetadata: self.editSessionMetadata(record)
        elif chosen is showEdits: self.showSessionMetadataEdits(record)
        elif chosen in scanActions: self.openScans(scanActions[chosen], sessionID=record["sessionID"])

    # =====================================================================
    def sessionScanChoices(self, record):
        """A session's scans its menu offers to view: None for a session without MRI; [] while its scans are read (started here);
        else [(text, tooltip, scanIndices: None while not known)], each only when there is one: "View linked scans" (those matched
        to runs), "View all scans" and "View alignment scan" (pglMRI.getAlignmentScan, read from the loaded session, started here)."""
        sessionID = record["sessionID"]
        if "mri" not in (record.get("modalities") or ()) or record.get("deleted"): return None
        state = self.scanCache.get(sessionID)
        if state is None or state.get("state") != "done":
            # the alignment scan first: loadScans would ask for it only for the session whose runs are shown
            self.loadAlignmentScan(sessionID, shown=False)
            self.loadScans(sessionID)
            return []
        self.loadAlignmentScan(sessionID, shown=False)
        scans = [scan["scanIndex"] for scan in state.get("scans", [])]
        linked = sorted({scanIndex for scanIndex, _ in state.get("matches", [])})
        choices = []
        if linked: choices.append(("View linked scans", f"Open the {len(linked)} scan{'s' if len(linked) != 1 else ''} linked to runs in the volume viewer", linked))
        if scans: choices.append(("View all scans", f"Open all {len(scans)} of the session's MRI scans in the volume viewer", scans))
        if sessionID not in self.alignmentScanCache: choices.append(("View alignment scan", "Finding the alignment scan: right-click again in a moment", None))
        elif (self.alignmentScanCache[sessionID] or {}).get("alignment") is not None:
            index = self.alignmentScanCache[sessionID]["alignment"]
            choices.append(("View alignment scan", f"Open the alignment scan (scan {index}) in the volume viewer", [index]))
        return choices

    # =====================================================================
    def applyPipeline(self, record):
        """Apply pipeline… (a session's menu): the pipeline and the new checkpoint's name in a dialog, then the run started in a
        process of its own (pglActionRunnerLocal.start, on a thread), which shows as a box after the session (readActionRuns)."""
        sessionID, postgres = record["sessionID"], self.connectedPostgres
        if postgres is None: return
        dialog = _pglApplyPipelineDialog(self, sessionID, postgres)
        if dialog.exec() != QDialog.Accepted: return
        pipelineID, name, checkpointName, runner = dialog.values()
        if dialog.configureChosen:
            self.configurePipeline(sessionID, pipelineID, name, checkpointName)
            return
        self.startRun(dict(pipeline=pipelineID, sessionID=sessionID, checkpointName=checkpointName), runner, f"Pipeline {name!r}", f"session {sessionID}", name=name, checkpointName=checkpointName)

    # =====================================================================
    def configurePipeline(self, sessionID, pipelineID, name, checkpointName):
        """Configure (Apply pipeline…): a new checkpoint after the session, named checkpointName, with the pipeline's steps waiting to
        run, saved on a thread as a notebook would (session.configure(pipeline), pglDatabase.saveSession). Once saved it is selected
        and shown in its History view (receivePipelineConfigured), where its steps' settings are changed; Run… runs them."""
        from .pglPipeline import pglPipeline
        generation, settingsName = self.sessionGeneration, self.databaseName()
        self.showPaneMessage(f"Configuring pipeline {name!r} on session {sessionID}: saving checkpoint {checkpointName!r}…", f"Session {sessionID}")

        def save():
            newID = None
            with pglMessages.collectWarnings() as warnings:
                try:
                    pipeline = pglPipeline.loadPipeline(pipelineID, settingsName=settingsName)
                    session = pglDatabase.loadSession(sessionID, settingsName=settingsName) if pipeline is not None else None
                    queued = session.configure(pipeline, settingsName=settingsName) if session is not None else None
                    if queued is not None: newID = pglDatabase.saveSession(session, checkpointName=checkpointName, settingsName=settingsName)
                except Exception as error:
                    pglMessages.warning(pglMessages.formatError(error))
            said = "\n\n".join(re.sub(r"^\(.*?\)\s*", "", warning) for warning in warnings)
            try:
                self.pipelineConfigured.emit(generation, sessionID, newID, said or "It could not be saved.")
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        Thread(target=save, name="pglConfigurePipeline", daemon=True).start()

    # =====================================================================
    @Slot(int, object, object, str)
    def receivePipelineConfigured(self, generation, sessionID, newID, problem):
        """Configure saved its checkpoint (configurePipeline), or did not (problem says why): the sessions read again, the new one then
        selected and shown in its History view (receiveSessions)."""
        if generation != self.sessionGeneration: return
        if newID is None:
            self.showPaneMessage("")
            self.warnWhenFree("Configure pipeline", f"The pipeline was not configured on session {sessionID}.\n\n{problem}")
            return
        self.showAfterReload = newID
        self.reloadSessions()

    # =====================================================================
    def applyAction(self, record):
        """Apply action… (a session's menu): an action chosen from the action collections and configured, in pglTraitsDialog, then where
        it runs and the new checkpoint's name (as for Apply pipeline), then a run of it, as a pipeline of that one step not saved (its
        recipe goes with the run, see pglActionRunner), started as Apply pipeline starts one (startRun)."""
        sessionID, postgres = record["sessionID"], self.connectedPostgres
        if postgres is None: return
        collections, groupStarts = {}, {}
        for collection, collectionClass in self.actionCollections().items():
            groups = [group for _, group in collectionClass._actionGroups() if group]
            actions = [(name, actionClass) for group in groups for name, actionClass in group]
            if actions: collections[collection], groupStarts[collection] = actions, [group[0][0] for group in groups[1:]]
        if not collections:
            QMessageBox.information(self, "Apply action", "No action collections were found (pglActionCollection).")
            return
        # those applied last are chosen first
        collection = self.preferences.value("applyActionCollection", self.actionCollection)
        settings = _pglApplyActionSettings(collections, collection, self.preferences.value("applyAction"), self.configureAppliedAction, groupStarts)
        dialog = _pglTraitsDialog(settings, parent=self, title=f"Apply action to session {sessionID}")
        if dialog.exec() != QDialog.Accepted: return
        chosen = dialog.settings
        collection, name, _ = chosen.chosen()
        self.preferences.setValue("applyActionCollection", collection)
        self.preferences.setValue("applyAction", name)
        pipeline = chosen.pipeline()
        where = _pglRunOnDialog(self, "Run action", f"Run {collection}.{name} on session {sessionID}. It runs in a process of its own, which goes on if the "
                                f"viewer is closed, and its result is saved as a new checkpoint after session {sessionID}. Meanwhile it shows as a box "
                                "after the session; double-click that for what it is doing, or to cancel it.", name, postgres)
        if where.exec() != QDialog.Accepted: return
        checkpointName, runner = where.values()
        self.startRun(dict(pipeline=pipeline, sessionID=sessionID, checkpointName=checkpointName), runner, f"Action {name!r}", f"session {sessionID}",
                      name=name, checkpointName=checkpointName)

    # =====================================================================
    def configureAppliedAction(self, action, title, parent=None):
        """Configure… in Apply action…: the action's settings in its dialog (as a pipeline step's); returns those changed, or None."""
        from .pglPipeline import pglPipeline
        names = pglPipeline._configurationNames(action)
        if not names:
            QMessageBox.information(parent or self, title, f"{title} has no settings: it runs as it is.")
            return None
        dialog = self.stepDialog(action, parent=parent or self, title=title)
        if dialog.exec() != QDialog.Accepted: return None
        edited = dialog.settings

        def differs(first, second):
            try:
                return not bool(first == second)
            except Exception:
                return True  # e.g. arrays, which do not compare to one truth value
        return {name: getattr(edited, name) for name in names if differs(getattr(edited, name), getattr(action, name))}

    # =====================================================================
    def continueRun(self, record):
        """Continue running… (the menu of a checkpoint with actions waiting to run, which no run is at work on): where to run them, in a
        dialog, then a run of them started (pglActionRunner with resume=True, on a thread), saving checkpoints that replace this one."""
        sessionID, postgres = record["sessionID"], self.connectedPostgres
        if postgres is None: return
        # it runs them as saved: changes made here are saved first, or dropped
        if sessionID in self.pendingEdits and not self.confirmLeavePending(): return
        dialog = _pglContinueRunDialog(self, record, postgres, configured=self.sessionGraph.isConfigured(record))
        if dialog.exec() != QDialog.Accepted: return
        pipelineName = (record.get("pending") or {}).get("pipelineName") or "the steps waiting"
        self.startRun(dict(sessionID=sessionID, resume=True), dialog.values(), f"The steps waiting on checkpoint {sessionID}", None, name=pipelineName, checkpointName=record.get("checkpointName"))

    # =====================================================================
    def startRun(self, settings, runner, what, where, *, name=None, checkpointName=None):
        """Start a run (a pglActionRunner made with settings) where runner (pglActionRunnerSettings; None: this computer) says, on a thread.
        It shows at once as a box, "Preparing: <name>" (name: the pipeline's), the viewer's own record of it until the run's own is read,
        which is as soon as the runner has recorded it (actionRunRecorded), then every few seconds while it starts. Nothing pops up: if it
        does not start, its box says so (red, the reason in its details); what was said when it started (e.g. that it runs code not
        committed) is in its details. Only something to do now pops up: approving a Duo push, when starting it logs in to Sherlock
        (pglMessages.attention, shown as Verify and Setup show it: _pglAttentionBox). what, where: what it runs and on what (None:
        what says), for what is said if it does not start."""
        from .pglDialog import _pglAttentionBox
        generation, settingsName = self.sessionGeneration, self.databaseName()
        attention = _pglAttentionBox(self, f"Starting {name or what}")
        runnerName = runner.name if runner is not None else "this computer"
        self.preparingCount += 1
        token = -self.preparingCount
        self.preparingRuns[token] = {
            "runID": token, "condition": "preparing", "state": "preparing", "runner": "local" if runner is None else None, "runnerName": runnerName,
            "pipelineName": name or what, "checkpointName": checkpointName or name or "checkpoint", "inputSessionID": settings["sessionID"], "resultSessionID": None,
            "configurationJSON": json.dumps({"resume": True}) if settings.get("resume") else "{}", "cancelRequested": False,
            "stepIndex": None, "stepCount": None, "stepName": None, "steps": [], "progressText": f"Preparing to start it on {runnerName}…",
            "host": None, "pid": None, "pglVersion": None, "logPath": None, "error": None, "runSeconds": 0.0, "stepSeconds": None, "silenceSeconds": None,
            "readAt": time.monotonic(), "recordedRunID": None,
        }
        self.drawActionRuns()

        def recorded(runID):
            try:
                self.actionRunRecorded.emit(generation, token, runID)
            except RuntimeError:
                pass  # The viewer closed meanwhile.

        def start():
            from .pglActionRunner import pglActionRunnerLocal
            pglMessages.setAttentionHandler(attention.handler)
            with pglMessages.collectWarnings() as warnings:
                try:
                    started = pglActionRunnerLocal(settingsName=settingsName, **settings) if runner is None else runner.runner(settingsName=settingsName, **settings)
                    started._onRecorded = recorded
                    runID = started.start()
                except Exception as error:
                    runID = None
                    pglMessages.warning(pglMessages.formatError(error))
                finally:
                    pglMessages.setAttentionHandler(None)
            # said without the "(pglActionRunner:start)" each warning begins with; the warning that code changed here is not committed
            # (pglActionRunnerSSH.UNCOMMITTED_WARNING) is never why a run did not start, so it is left out then, and put in the details of one that did
            from .pglActionRunner import pglActionRunnerSSH
            said = [re.sub(r"^\(.*?\)\s*", "", warning) for warning in warnings]
            uncommitted = [warning for warning in said if pglActionRunnerSSH.UNCOMMITTED_WARNING in warning]
            if runID is None:
                problem, note = "\n\n".join(warning for warning in said if warning not in uncommitted) or "The run could not be started.", ""
            else:
                problem, note = "", "\n\n".join(uncommitted)
            try:
                self.actionRunStartDone.emit(generation, token, runID, problem, note)
            except RuntimeError:
                pass  # The viewer closed meanwhile (the run, if it started, goes on).
        Thread(target=start, name="pglStartRun", daemon=True).start()

    # =====================================================================
    def drawActionRuns(self):
        """Draw the runs last read, with the runs being started here whose own records are not among them yet (startRun)."""
        readIDs = {record["runID"] for record in self.actionRunRecords}
        preparing = [record for record in self.preparingRuns.values() if record["recordedRunID"] not in readIDs]
        self.sessionGraph.setActionRuns(self.actionRunRecords + preparing)

    # =====================================================================
    @Slot(int, int, int)
    def receiveActionRunRecorded(self, generation, token, runID):
        """A run being started here is recorded (startRun): read the runs now, so its own record (what it does to start) replaces its box."""
        if generation != self.sessionGeneration or token not in self.preparingRuns: return
        self.preparingRuns[token]["recordedRunID"] = runID
        self.readActionRuns()

    # =====================================================================
    @Slot(int, int, object, str, str)
    def receiveActionRunStart(self, generation, token, runID, problem, note):
        """A run being started here has started (its process is running), or not (problem): its box says so; nothing pops up."""
        if generation != self.sessionGeneration: return
        record = self.preparingRuns.get(token)
        if runID is not None:
            if note: self.runNotes[runID] = note
            if record is not None: record["recordedRunID"] = runID
        elif record is not None:
            if record["recordedRunID"] is not None:
                # recorded, so its own record says how it ended (the runner records why it did not start)
                pass
            else:
                record.update(condition="failed", state="failed", error=problem, progressText=None)
                record["runSeconds"] = time.monotonic() - record["readAt"]
                self.drawActionRuns()
                if self.shownActionRecord() is not None and self.shownActionRecord()["runID"] == token:
                    self.actionRunPage.setRecord(record)
                    self.showActionRunTitle()
        self.readActionRuns()
        QTimer.singleShot(self.ACTION_RUN_FOLLOWUP_MS, self, self.readActionRuns)

    # =====================================================================
    def warnWhenFree(self, title, text):
        """A warning in a dialog, once no other dialog or menu is open: one opened over another (e.g. a color picker)
        can leave that one behind the window, still holding the viewer, so that every click on it is refused."""
        if QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None:
            QTimer.singleShot(500, self, lambda: self.warnWhenFree(title, text))
            return
        QMessageBox.warning(self, title, text)

    # =====================================================================
    def shownActionRecord(self):
        """The run (or run being started) whose details are in the right pane, or None."""
        return self.actionRunPage.record if self.paneStack.currentWidget() is self.actionRunPage else None

    # =====================================================================
    def readActionRuns(self):
        """Read the pipeline runs to show (pglActionRunner._readRuns) on a thread, then draw them (receiveActionRuns): those not
        dismissed that have not succeeded (and those dismissed that ended on a checkpoint with steps waiting, which says how they
        ended), and those whose windows are open. One read at a time: one query (two with a window
        open on a run no longer shown), every ACTION_RUN_POLL_MS while runs are active, else every ACTION_RUN_IDLE_POLL_MS (runs
        started elsewhere), and after a run is started, cancelled or dismissed here."""
        postgres = self.connectedPostgres
        if postgres is None: return
        if self.readingActionRuns:
            self.actionRunsReadAgain = True
            return
        self.readingActionRuns = True
        self.actionRunTimer.stop()
        generation, windowIDs = self.sessionGeneration, [self.shownActionRunID()] if self.shownActionRunID() is not None else []
        # runs started here and recorded since: read even if not shown (one that succeeded before it was read is not), so their
        # "Preparing" boxes go (receiveActionRuns)
        windowIDs += [record["recordedRunID"] for record in self.preparingRuns.values() if record["recordedRunID"] is not None]

        def read():
            from .pglActionRunner import pglActionRunner
            others = []
            try:
                records, problem = pglActionRunner._readRuns(postgres), ""
                if records is None: problem = "The connection was cancelled."
                missing = sorted({runID for runID in windowIDs if records is not None and runID not in {record["runID"] for record in records}})
                if missing: others = pglActionRunner._readRuns(postgres, runIDs=missing, shown=False) or []
            except Exception as error:
                records, problem = None, pglMessages.formatError(error)
            try:
                self.actionRunsRead.emit(generation, records, others, problem)
            except RuntimeError:
                pass  # The viewer closed while the database was responding.
        Thread(target=read, name="pglActionRuns", daemon=True).start()

    # =====================================================================
    @Slot(int, object, object, str)
    def receiveActionRuns(self, generation, records, others, problem):
        """Draw the runs read (readActionRuns), update their windows, read the sessions again where runs have ended
        (to show the checkpoints they saved), and read the runs again in a while. Runs that could not be read are
        read again then too (nothing is said: the next read may well work)."""
        if generation != self.sessionGeneration: return
        self.readingActionRuns = False
        if records is not None:
            # the times shown count on from now (_pglActionRunBox.since)
            now = time.monotonic()
            for record in records + others: record["readAt"] = now
            active = {record["runID"]: record["inputSessionID"] for record in records if record["condition"] in _pglActionRunBox.ACTIVE}
            ended = {inputID for runID, inputID in self.activeRuns.items() if runID not in active}
            # a run that saved a newer checkpoint (one is saved after each step, and the one before removed): read its sessions again
            results = {record["runID"]: record["resultSessionID"] for record in records}
            ended |= {record["inputSessionID"] for record in records if record["runID"] in self.runResults and self.runResults[record["runID"]] != results[record["runID"]]}
            # what was said when each started here (e.g. code not committed), in its details
            for record in records + others:
                if record["runID"] in self.runNotes: record["note"] = self.runNotes[record["runID"]]
            self.actionRunRecords, self.activeRuns, self.runResults = records, active, results
            byID = {record["runID"]: record for record in records + others}
            # runs being started here whose own records are read now: those replace their boxes (and their details, if shown)
            shown = self.actionRunPage.record
            for token, preparing in list(self.preparingRuns.items()):
                if preparing["recordedRunID"] not in byID: continue
                del self.preparingRuns[token]
                if shown is not None and shown["runID"] == token: shown = byID[preparing["recordedRunID"]]
            self.drawActionRuns()
            if ended: self.refreshAfterRuns(ended)
            # the run shown in the right pane
            if self.paneStack.currentWidget() is self.actionRunPage and shown is not None and shown["runID"] in byID:
                self.actionRunPage.setRecord(byID[shown["runID"]])
                self.showActionRunTitle()
        # orphaned saves change seldom: read again with the runs about once a minute while shown
        if self.orphansShown() and time.time() - self.orphansReadAt > self.ORPHAN_POLL_SECONDS: self.readOrphanedSaves()
        if self.actionRunsReadAgain:
            self.actionRunsReadAgain = False
            self.readActionRuns()
            return
        # quickly while a run is being started (what it does to start is shown as it goes), else once a minute while runs are active
        starting = any(record["condition"] == "starting" for record in self.actionRunRecords) or any(record["condition"] == "preparing" for record in self.preparingRuns.values())
        self.actionRunTimer.start(self.ACTION_RUN_STARTING_POLL_MS if starting else self.ACTION_RUN_POLL_MS if self.activeRuns else self.ACTION_RUN_IDLE_POLL_MS)

    # =====================================================================
    def refreshAfterRuns(self, inputIDs):
        """Runs on these sessions ended: their experiments' sessions are read again, now if the sessions are drawn, else when they next are (showCheckpoint)."""
        self.staleExperiments |= {experiment for experiment, records in self.sessionRecords.items() if any(record["sessionID"] in inputIDs for record in records)}
        if self.runSession is None and self.catalogView == "sessions" and self.experimentSelector.currentText() in self.staleExperiments: self.reloadSessions()

    # =====================================================================
    def reloadSessions(self):
        """Read the selected experiment's sessions again, and draw them."""
        experiment = self.experimentSelector.currentText()
        self.staleExperiments.discard(experiment)
        self.loadSessions(reload=True)

    # =====================================================================
    @Slot(int, str, str)
    def receiveActionRunRequest(self, generation, failure, problem):
        """A run started, cancelled or dismissed (on a thread): say why if it was not, and show the runs as they are now, and again in a
        little while (a started run has its process by then; a cancelled one has stopped)."""
        if generation != self.sessionGeneration: return
        if problem: self.warnWhenFree("Pipeline run", f"{failure}.\n\n{problem}")
        self.readActionRuns()
        QTimer.singleShot(self.ACTION_RUN_FOLLOWUP_MS, self, self.readActionRuns)

    # =====================================================================
    def shownActionRunID(self):
        """The run whose details are in the right pane, or None."""
        record = self.actionRunPage.record
        # not a run being started here that is not recorded yet (startRun)
        return record["runID"] if record is not None and record["runID"] >= 0 and self.paneStack.currentWidget() is self.actionRunPage else None

    # =====================================================================
    def actionRunRecord(self, runID):
        """A run as last read (shown, or in the right pane), or None."""
        record = next((record for record in self.actionRunRecords if record["runID"] == runID), None)
        if record is None and self.shownActionRunID() == runID: record = self.actionRunPage.record
        return record

    # =====================================================================
    def actionRunMenu(self, record, position):
        """A run's menu (right-click its box)."""
        condition = record["condition"]
        menu = QMenu(self)
        details = menu.addAction("Show details")
        cancel = menu.addAction("Cancel run…")
        cancel.setEnabled(condition in ("starting", "running", "silent"))
        dismiss = menu.addAction("Dismiss")
        # a run being started here that is not recorded yet (startRun: a negative runID) just stops being shown
        dismiss.setToolTip("Stop showing this box (the run was not recorded)" if record["runID"] < 0 else _pglActionRunView.DISMISSTIP)
        dismiss.setEnabled(condition in ("succeeded", "failed", "cancelled", "lost") or record["runID"] < 0)
        chosen = menu.exec(position)
        if chosen is details: self.showActionRunSession(record)
        elif chosen is cancel: self.cancelActionRun(record["runID"])
        elif chosen is dismiss: self.dismissActionRun(record["runID"])

    # =====================================================================
    def cancelActionRun(self, runID):
        """Cancel run… (a run's details or menu): stop it, keeping what it has done (Save: the checkpoint it saved after its last step
        done, with the rest waiting to run in it) or not (Abandon: that checkpoint is removed too), asked on a thread
        (pglActionRunner.cancelRun). A run on this computer is interrupted at once (though not while it saves a checkpoint);
        elsewhere it stops at its next report (within a minute)."""
        record, postgres = self.actionRunRecord(runID), self.connectedPostgres
        if record is None or postgres is None: return
        kept = f"checkpoint {record['resultSessionID']}" if record.get("resultSessionID") is not None else "the checkpoint it has saved"
        confirm = QMessageBox(QMessageBox.Question, "Cancel run", f"Stop pipeline {record['pipelineName']!r} on session {record['inputSessionID']}?\n\n"
                              f"The step it is on is interrupted. Save keeps {kept}, with what is done and the steps not done waiting to run in it. "
                              "Abandon removes it too.", QMessageBox.NoButton, self)
        save = confirm.addButton("Stop and save", QMessageBox.AcceptRole)
        abandon = confirm.addButton("Stop and abandon", QMessageBox.DestructiveRole)
        keep = confirm.addButton("Keep running", QMessageBox.RejectRole)
        # wide enough for their text (macOS message boxes size buttons for short words)
        for button in (save, abandon, keep): button.setMinimumWidth(button.fontMetrics().horizontalAdvance(button.text()) + 40)
        confirm.setDefaultButton(keep)
        confirm.exec()
        if confirm.clickedButton() not in (save, abandon): return
        abandoned = confirm.clickedButton() is abandon
        generation, inputID = self.sessionGeneration, record["inputSessionID"]

        def cancel():
            from .pglActionRunner import pglActionRunner
            with pglMessages.collectWarnings() as warnings:
                asked = pglActionRunner.cancelRun(runID, abandon=abandoned, postgres=postgres)
            problem = "" if asked else "\n\n".join(warnings) or "It had already ended."
            try:
                self.actionRunRequestDone.emit(generation, f"Run {runID} was not cancelled", problem)
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        Thread(target=cancel, name="pglCancelActionRun", daemon=True).start()
        # an abandoned run is no longer shown, and removes its checkpoint as it stops: show the sessions without it once it has
        if abandoned: QTimer.singleShot(self.ACTION_RUN_FOLLOWUP_MS, self, lambda: generation == self.sessionGeneration and self.refreshAfterRuns({inputID}))

    # =====================================================================
    def dismissActionRun(self, runID):
        """Dismiss this message (an ended run's details or menu): stop showing it, for everyone (it stays recorded), and its details. A run
        that did not start here and was never recorded (startRun: a negative runID) just stops being shown."""
        if runID < 0:
            if self.shownActionRecord() is not None and self.shownActionRecord()["runID"] == runID: self.showPaneMessage("")
            self.preparingRuns.pop(runID, None)
            self.drawActionRuns()
            return
        postgres = self.connectedPostgres
        if postgres is None: return
        if self.shownActionRunID() == runID: self.showPaneMessage("")
        generation = self.sessionGeneration

        def dismiss():
            try:
                problem = "" if pglDatabase._dismissActionRun(postgres, runID) else "The connection was cancelled."
            except Exception as error:
                problem = pglMessages.formatError(error)
            try:
                self.actionRunRequestDone.emit(generation, f"Run {runID} was not dismissed", problem)
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        Thread(target=dismiss, name="pglDismissActionRun", daemon=True).start()

    # =====================================================================
    def restoreActionRun(self, record):
        """Show run …'s messages again (the menu of the checkpoint a failed run left, once dismissed): its box comes back, for everyone,
        with its details shown in the right pane (as when it is clicked); undone on a thread, then the runs are read again."""
        postgres = self.connectedPostgres
        if postgres is None: return
        runID, generation = record["runID"], self.sessionGeneration
        self.showActionRunSession(dict(record, dismissed=False))

        def restore():
            try:
                problem = "" if pglDatabase._dismissActionRun(postgres, runID, dismissed=False) else "The connection was cancelled."
            except Exception as error:
                problem = pglMessages.formatError(error)
            try:
                self.actionRunRequestDone.emit(generation, f"Run {runID}'s messages were not brought back", problem)
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        Thread(target=restore, name="pglRestoreActionRun", daemon=True).start()

    # =====================================================================
    def saveSessionPipeline(self, record):
        """Save pipeline… (a session's menu): its name and description in a dialog, then the session's recorded pipeline (session.getPipeline), extracted and saved on its worker (receiveSessionPipeline)."""
        sessionID = record["sessionID"]
        dialog = _pglNewPipelineDialog(self, title="Save pipeline", note=f"Save the actions in the history of session {sessionID} as a pipeline: a recipe of the same actions, "
                                       "with the same settings, to run on other sessions. It is saved in the database's Pipelines.")
        if dialog.exec() != QDialog.Accepted: return
        name, description = dialog.values()
        request = dict(sessionID=sessionID, name=name, description=description, database=self.databaseName(), notes=[])
        self.startPipelineSave(request, f"Saving pipeline {name!r} from session {sessionID}…", f"Waiting for the other reads of session {sessionID} to finish")
        generation, settingsName = self.sessionGeneration, request["database"]

        def extract():
            # the session as recorded (loaded once, as for its runs), then its history as a recipe, saved
            stage = partial(self.setPipelineSaveStage, request)
            pipeline, problem = None, ""
            try:
                if not request["cancelled"]:
                    with _pglStage.listen(stage), pglMessages.collectWarnings() as warnings:
                        try:
                            stage(f"Loading session {sessionID} from the database")
                            session = self.workerSession(generation, sessionID, settingsName)
                            stage(f"Reading the history of session {sessionID}")
                            pipeline = session.getPipeline(name=name, settingsName=settingsName)
                            problem = "" if pipeline is not None else "\n\n".join(warnings) or "Its history could not be read as a pipeline."
                        except _pglSessionLoadFailed as failure:
                            problem = str(failure)
                    # what was said meanwhile (e.g. that an action's code changed since it ran), to pass on
                    request["notes"] = list(warnings) if pipeline is not None else []
                    # saved here too, so a distant database does not hold up the viewer (unless it was reconnected meanwhile)
                    if pipeline is not None and pipeline.actions and generation == self.sessionGeneration:
                        stage("Preparing the pipeline to save")
                        pipeline.description = description
                        self.savePipelineJob(request, pipeline)
            except BaseException as error:
                # whatever went wrong is said, with where, so the window never waits on a job that has ended
                pipeline, problem = None, f"{pglMessages.formatError(error)}\n\n{''.join(traceback.format_exception(type(error), error, error.__traceback__)[-4:])}"
            try:
                self.pipelineExtracted.emit(generation, request, pipeline, problem)
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        self.sessionWorkers.submit(sessionID, _pglSessionWorker.LOAD, extract)

    # =====================================================================
    def startPipelineSave(self, request, text, stage):
        """A progress window for a pipeline being saved (Save pipeline…), showing its stage until receiveSessionPipeline; Cancel closes it and marks the request (showPipelineSaveStage)."""
        request.update(cancelled=False, started=time.monotonic(), stage=(stage, time.monotonic()))
        # a window saying it is under way until it is done (loading the session and reading its history can take a minute
        # from a distant database); Cancel drops the result. The viewer can be used meanwhile
        progress = self.progressWindow(text, "Save pipeline")
        progress.setProperty("baseText", text)
        request["progress"] = progress
        progress.canceled.connect(partial(self.cancelPipelineSave, request, progress))
        self.pipelineSaves.append(request)
        self.showPipelineSaveStage(request, "")
        progress.show()

    # =====================================================================
    @staticmethod
    def setPipelineSaveStage(request, text):
        """Worker: what a pipeline being saved is doing now (_pglStage); its progress window shows it on the next network poll."""
        request["stage"] = (text, time.monotonic())

    # =====================================================================
    def showPipelineSaveStage(self, request, activity):
        """A pipeline save's progress window: what it is doing and for how long, and any network transfer under way. Cancel
        closes it at once; the worker sees request["cancelled"] and does not save, and receiveSessionPipeline says nothing."""
        progress = request.get("progress")
        if progress is None: return
        if progress.wasCanceled(): return self.cancelPipelineSave(request, progress)
        stage, since = request["stage"]
        now = time.monotonic()
        label = (f"{progress.property('baseText')}\n\n{stage} — {now - since:.0f} s\n"
                 f"{activity or 'Working here (no database reads now)'}\n\nElapsed {now - request['started']:.0f} s")
        if progress.labelText() != label: progress.setLabelText(label)

    # =====================================================================
    def cancelPipelineSave(self, request, progress):
        """Cancel in a pipeline save's progress window: closed at once; the worker does not save, and nothing is said (receiveSessionPipeline)."""
        # only while it is still the request's window (closing it when done also says canceled)
        if request.get("progress") is not progress: return
        request["cancelled"] = True
        request.pop("progress", None)
        progress.close()

    # =====================================================================
    def savePipelineJob(self, request, pipeline):
        """Worker: save the pipeline extracted (receiveSessionPipeline says how it went); request gets its pipelineID, or why not."""
        if request["cancelled"]: return
        self.setPipelineSaveStage(request, f"Saving pipeline {pipeline.name!r} to the database")
        with pglMessages.collectWarnings() as warnings:
            try:
                request["pipelineID"] = pipeline.savePipeline(settingsName=request["database"])
            except Exception as error:
                request["pipelineID"] = None
                pglMessages.warning(f"Could not save the pipeline. {pglMessages.formatError(error)}", level=1)
        request["saveProblem"] = "\n\n".join(warnings) or "The database did not say why."

    # =====================================================================
    @Slot(int, object, object, str)
    def receiveSessionPipeline(self, generation, request, pipeline, problem):
        """A session's pipeline extracted and saved (saveSessionPipeline): say how it went; a name already taken asks for another."""
        progress = request.pop("progress", None)
        if request in self.pipelineSaves: self.pipelineSaves.remove(request)
        # read before closing the window: closing a progress window counts as Cancel
        cancelled = request["cancelled"] or (progress is not None and progress.wasCanceled())
        if progress is not None: progress.close()
        sessionID = request["sessionID"]
        # a pipeline saved before Cancel was pressed is still said to be saved
        if cancelled and request.get("pipelineID") is None: return
        if generation != self.sessionGeneration or self.databaseName() != request["database"]:
            QMessageBox.warning(self, "Save pipeline", f"Pipeline {request['name']!r} from session {sessionID} was not saved: the database was changed or "
                                "reconnected while its history was read. Save it again from the session's menu.")
            return
        if pipeline is None:
            QMessageBox.warning(self, "Save pipeline", f"Session {sessionID}'s pipeline was not saved: its history could not be read as one.\n\n{problem}")
            return
        if not pipeline.actions:
            QMessageBox.information(self, "Save pipeline", f"Session {sessionID} has no actions in its history, so there is no pipeline to save.")
            return
        pipelineID = request.get("pipelineID")
        if pipelineID is None:
            # e.g. the name is taken: another name, saved again (on a thread, as before)
            answer = QMessageBox.warning(self, "Save pipeline", f"The pipeline was not saved.\n\n{request.get('saveProblem', '')}\n\nChange it?", QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes)
            if answer != QMessageBox.Yes: return
            while True:
                dialog = _pglNewPipelineDialog(self, name=pipeline.name, description=pipeline.description or "", title="Save pipeline",
                                               note=f"Save the actions in the history of session {sessionID} as a pipeline, under another name.")
                if dialog.exec() != QDialog.Accepted: return
                try:
                    pipeline.name, pipeline.description = dialog.values()
                    break
                except Exception as error:
                    QMessageBox.warning(self, "Save pipeline", f"That name can't be used: {pglMessages.formatError(error)}")
            request.update(name=pipeline.name, pipelineID=None)
            self.startPipelineSave(request, f"Saving pipeline {pipeline.name!r} from session {sessionID}…", f"Saving pipeline {pipeline.name!r} to the database")

            def save():
                self.savePipelineJob(request, pipeline)
                try:
                    self.pipelineExtracted.emit(generation, request, pipeline, "")
                except RuntimeError:
                    pass  # The viewer closed meanwhile.
            Thread(target=save, name="pglSavePipeline", daemon=True).start()
            return
        # the pipelines are read again (now, if they are shown)
        self.pipelineRecords = None
        if self.catalogView == "pipelines" and self.pipelineOpen is None: self.loadCatalog(("pipeline", pipelineID))
        nSteps = len(pipeline.actions)
        notes = "\n\nNotes from reading its history:\n" + "\n".join(f"• {note}" for note in request["notes"]) if request["notes"] else ""
        QMessageBox.information(self, "Save pipeline", f"Saved pipeline {pipeline.name!r} ({nSteps} step{'s' if nSteps != 1 else ''}) from session {sessionID} "
                                f"in {time.monotonic() - request['started']:.0f} s.\n\nIt is in the Pipelines view.{notes}")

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
    def editExternalTools(self):
        """External tools: pgl.externalTools()."""
        from .pglSettings import pglSettingsManager
        try:
            pglSettingsManager.externalTools()
        except Exception as error:
            pglMessages.warning(f"Could not show the external tools: {pglMessages.formatError(error)}")

    # =====================================================================
    def editActionRunners(self):
        """Action runners: pgl.actionRunnerSettings() (edit them, add new ones)."""
        from .pglSettings import pglSettingsManager
        try:
            pglSettingsManager.actionRunnerSettings()
        except Exception as error:
            pglMessages.warning(f"Could not show the action runners: {pglMessages.formatError(error)}")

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


###########################################################################
# =====================================================================
def _pglDatabaseViewerStacksPath():
    """Where a stuck viewer writes its threads' stacks (kill -USR1 <pid>, see main): ~/.cache/pgl/databaseViewerStacks.txt."""
    try:
        return Path.home() / ".cache" / "pgl" / "databaseViewerStacks.txt"
    except RuntimeError:
        return None


# =========================================================================
def main():
    """The pglDatabase command, the PGL Database app (and python -m pgl.pglDatabaseViewer): open the database viewer."""
    from .pglDialog import _pglDesktopApp
    # Started from a launcher there may be no terminal (on Windows, no stdout or stderr at all)
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None: setattr(sys, name, open(os.devnull, "w"))
    # A crash in Qt (e.g. a segfault) then prints the Python traceback to
    # stderr, which openViewer includes in its warning
    import faulthandler
    faulthandler.enable()
    # if the viewer seems stuck, `kill -USR1 <pid>` writes every thread's Python stack to this file (the viewer keeps running)
    stacksPath = _pglDatabaseViewerStacksPath()
    if stacksPath is not None and hasattr(faulthandler, "register") and hasattr(signal, "SIGUSR1"):
        try:
            stacksPath.parent.mkdir(parents=True, exist_ok=True)
            faulthandler.register(signal.SIGUSR1, file=stacksPath.open("a", encoding="utf-8"), all_threads=True)
        except OSError:
            pass
    # The viewer has no terminal, so a terminal password prompt would wait
    # forever: cancel it instead (the viewer asks for passwords itself)
    pglPostgres._askPassword = staticmethod(lambda prompt, *, confirm=False: None)
    # nor open the browser to sign in with Stanford unasked (the status bar's Sign in with SUNet ID does)
    pglStanfordSignIn.interactive = False
    # Figures go in the viewer's panes: pyplot (e.g. a saved product's display) draws without windows of its own
    import matplotlib
    matplotlib.use("Agg")
    _pglDesktopApp.DATABASE.prepare()
    # dialogs (e.g. editing a plan) open in the viewer's own process, as in PGL Launcher, so the viewer keeps updating meanwhile
    _pglDesktopApp.dialogsInProcess = True
    app = QApplication(sys.argv)
    _pglDesktopApp.DATABASE.apply(app)
    _pglDesktopApp.DATABASE.refreshLauncherIcon()
    viewer = pglDatabaseViewer()
    # queued: closing the window on Cmd-Q (macOS terminating the application) and quitting from within that ends the process at once
    # (exit), before Python tidies up, so windows still open (a volume viewer) are deleted after Qt has gone, crashing on quitting
    viewer.finished.connect(app.quit, Qt.QueuedConnection)
    viewer.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
