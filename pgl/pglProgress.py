################################################################
#   filename: pglProgress.py
#    purpose: Progress bar for PGL
#         by: JLG
#       date: October 24, 2026
################################################################
################################################################
#   filename: pglSaveProgress.py
#    purpose: Shared progress display for checkpoint publication
################################################################

from .pglActionProgress import borrowProgress
from contextlib import contextmanager
import math
import threading
import time

from .pglMessages import pglMessages


class _pglBarOutput:
    """While a progress bar is drawn in a terminal (or a log): sys.stdout and sys.stderr, so that what is printed goes on lines
    of its own above the bar, as tqdm.write does, rather than after the bar on its line: each line printed clears the bar,
    is written, and the bar is drawn again below it. Text not ended by a newline yet is held until its line ends (or the bar
    closes). Only what the bar's own thread prints: other threads' printing goes straight on (it may be routed elsewhere, e.g.
    to a pane of the database viewer, _pglThreadOutput, where the bar is not). Output written to the file descriptors directly
    (e.g. a subprocess's, such as AFNI's) is not seen."""
    _lock = threading.RLock()
    # the root progress whose bar is drawn, its thread, and the streams it replaced ([stdout, stderr] wrappers)
    _owner, _thread, _wrappers = None, None, []

    # =====================================================================
    def __init__(self, stream):
        self.stream, self.held, self.active = stream, "", True

    # =====================================================================
    @classmethod
    def install(cls, progress):
        """Route printing around progress's bar (one bar at a time: another's stays as it is)."""
        import sys
        with cls._lock:
            if cls._owner is not None: return
            cls._owner, cls._thread = progress, threading.get_ident()
            cls._wrappers = [cls(sys.stdout), cls(sys.stderr)]
            sys.stdout, sys.stderr = cls._wrappers

    # =====================================================================
    @classmethod
    def remove(cls, progress):
        """Print straight to the streams again, once progress's bar is gone, with what was held; a stream replaced meanwhile
        (e.g. redirected and not put back) is left as it is, its wrapper passing everything straight on."""
        import sys
        with cls._lock:
            if cls._owner is not progress: return
            for wrapper in cls._wrappers:
                wrapper.active = False
                if wrapper.held:
                    held, wrapper.held = wrapper.held, ""
                    try:
                        wrapper.stream.write(held)
                        wrapper.stream.flush()
                    except Exception:
                        pass
            if sys.stdout is cls._wrappers[0]: sys.stdout = cls._wrappers[0].stream
            if sys.stderr is cls._wrappers[1]: sys.stderr = cls._wrappers[1].stream
            cls._owner, cls._thread, cls._wrappers = None, None, []

    # =====================================================================
    def write(self, text):
        with _pglBarOutput._lock:
            owner = _pglBarOutput._owner
            bar = owner._bar if owner is not None else None
            if not self.active or bar is None or not text or threading.get_ident() != _pglBarOutput._thread: return self.stream.write(text)
            self.held += text
            if "\n" not in self.held: return len(text)
            lines, _, self.held = self.held.rpartition("\n")
            try:
                bar.clear()
                self.stream.write(lines + "\n")
                self.stream.flush()
                bar.refresh()
            except Exception:
                # a rendering failure must not lose what was printed
                self.stream.write(lines + "\n")
            return len(text)

    # =====================================================================
    def flush(self):
        try: self.stream.flush()
        except Exception: pass

    # =====================================================================
    def __getattr__(self, name):
        # everything else (encoding, fileno, isatty, buffer, ...) as the stream has it
        return getattr(self.stream, name)


class pglProgress:
    """One tqdm display with weighted child progress sections.

    Fractions are between zero and one.
    Child sections share the root display and never create additional bars.

    Rendering errors disable progress reporting without failing publication.
    Completion must be reported explicitly after commit and resource cleanup.

    Updates run synchronously in the caller's thread. No background timer or
    network activity is introduced.
    """

    def __init__(self, description="Progress"):
        """Create one fixed-width bar followed by single-line status text.

        Notebook:
            One graphical bar at the left.
            Percentage, timing, and description at the right.
            Long text is clipped with an ellipsis rather than wrapping.

        Terminal:
            One fixed-width text bar with output constrained to terminal width.

        Rendering setup failures do not prevent saving.
        """
        # Nested helpers share the active action display.
        if borrowProgress(self, description): return
        self._root = self
        self._start = 0.0
        self._end = 1.0
        self._label = ""
        self._fraction = 0.0
        self._description = description
        self._lastRendered = 0.0
        self._closed = False
        self._finished = False
        self._bar = None

        try:
            from tqdm.auto import tqdm
            from tqdm.notebook import tqdm_notebook

            notebookDisplay = issubclass(tqdm, tqdm_notebook)

            if notebookDisplay:
                # A bare {bar} becomes the notebook's graphical widget.
                # Do not add character-bar width or decorative pipe symbols.
                barFormat = "{bar} {percentage:3.0f}% [{elapsed:>8}<{remaining:>8}] {desc}"
                self._bar = tqdm(total=100, desc=description, unit="%", mininterval=0.2, leave=True, bar_format=barFormat)
            else:
                import shutil

                terminalWidth = max(40, shutil.get_terminal_size(fallback=(100, 24)).columns - 1)
                barFormat = "{bar:20} {percentage:3.0f}% [{elapsed}<{remaining}] {desc}"
                self._bar = tqdm(total=100, desc=description, unit="%", mininterval=0.2, leave=True, dynamic_ncols=False, ncols=terminalWidth, bar_format=barFormat)

        except Exception as error:
            pglMessages.warning(f"Progress display unavailable ({type(error).__name__}); saving will continue without a waitbar.", level=0)
            return

        if not notebookDisplay:
            # what is printed meanwhile goes on lines of its own above the bar (_pglBarOutput), not after it
            _pglBarOutput.install(self)
            return

        try:
            from IPython.display import HTML, display

            container = self._bar.container
            leftText, barWidget, rightText = container.children

            container.add_class("pgl-progress-single-line")
            container.layout.display = "flex"
            container.layout.flex_flow = "row nowrap"
            container.layout.align_items = "center"
            container.layout.width = "100%"
            container.layout.max_width = "100%"
            container.layout.overflow = "hidden"

            # Nothing precedes {bar}, so this widget is unnecessary.
            leftText.layout.display = "none"

            barWidget.layout.flex = "0 0 240px"
            barWidget.layout.width = "240px"
            barWidget.layout.min_width = "240px"
            barWidget.layout.max_width = "240px"
            barWidget.layout.margin = "0 8px 0 0"

            rightText.add_class("pgl-progress-status")
            rightText.layout.flex = "1 1 0%"
            rightText.layout.min_width = "0px"
            rightText.layout.overflow = "hidden"
            rightText.layout.margin = "0"

            # Apply clipping to both the widget and its inner HTML content.
            # Scoped classes avoid changing other notebook widgets.
            display(HTML("""
                <style>
                    .pgl-progress-single-line {
                        flex-wrap: nowrap !important;
                        overflow: hidden !important;
                    }

                    .pgl-progress-single-line .pgl-progress-status,
                    .pgl-progress-single-line .pgl-progress-status .widget-html-content {
                        white-space: nowrap !important;
                        overflow: hidden !important;
                        text-overflow: ellipsis !important;
                        min-width: 0 !important;
                    }

                    .pgl-progress-single-line .pgl-progress-status .widget-html-content {
                        display: block !important;
                        width: 100% !important;
                        font-variant-numeric: tabular-nums;
                    }
                </style>
            """))

            self._bar.refresh()

        except Exception as error:
            pglMessages.warning(f"Could not customize notebook progress layout ({type(error).__name__}); using tqdm's default display.", level=0)
            
    def section(self, start, end, label=None):
        """Return a weighted subsection of this progress range."""
        if not 0 <= start <= end <= 1:
            raise ValueError("Progress section must satisfy 0 <= start <= end <= 1.")

        child = object.__new__(type(self))
        child._root = self._root
        child._start = self._start + (self._end - self._start) * start
        child._end = self._start + (self._end - self._start) * end
        child._label = self._label if label is None else label
        return child

    def __call__(self, fraction=None, description=None):
        """Update progress; None leaves the percentage unchanged.

        Phase changes render immediately. Repeated byte updates are throttled.
        Progress never moves backward and remains below 100% until finish().
        """
        root = self._root

        if root._closed:
            return

        if fraction is not None:
            if not isinstance(fraction, (int, float)) or not math.isfinite(fraction):
                raise ValueError("Progress fraction must be finite.")

            fraction = min(1.0, max(0.0, fraction))
            overall = self._start + (self._end - self._start) * fraction
            root._fraction = max(root._fraction, min(overall, 0.99))

        if description is not None:
            text = str(description)
            phase = text.split(" — ", 1)[0]
            text = f"{self._label}: {text}" if self._label else text
            phaseKey = (self._label, phase)
        else:
            text = root._description
            phaseKey = getattr(root, "_phaseKey", None)

        phaseChanged = phaseKey != getattr(root, "_phaseKey", None)
        root._phaseKey = phaseKey
        root._description = text
        now = time.monotonic()
        # a runner reporting what its run is doing (pglActionRunner) gets every update; it throttles them itself
        _pglRunActivity.emit({"kind": "progress", "fraction": root._fraction, "text": text})

        if root._bar is None or (not phaseChanged and now - root._lastRendered < 0.2):
            return

        try:
            root._bar.set_description_str(text, refresh=False)
            root._bar.n = root._fraction * 100
            root._bar.refresh()
            root._lastRendered = now
        except Exception as error:
            root._disableDisplay(error)

    def _disableDisplay(self, error):
        """Stop rendering without replacing a scientific or SQL outcome."""
        bar = self._bar
        self._bar = None
        _pglBarOutput.remove(self)

        if bar is not None:
            try:
                bar.close()
            except Exception:
                pass

        pglMessages.warning(f"Progress display failed ({type(error).__name__}); the operation will continue.", level=0)

    @staticmethod
    def computeArray(values, progress=None, description="Reading"):
        """A numpy array of values (a numpy, dask or xarray array), computed with progress (callable(fraction, description), e.g.
        a pglProgress) told the share of its dask tasks done (e.g. chunks read from storage) as they finish. Only this compute
        reports to progress: the callback is given to it alone, not installed for every dask compute (other threads' included)."""
        import numpy as np

        data = getattr(values, "data", values) if not isinstance(values, np.ndarray) else values
        if progress is None or not hasattr(data, "dask"): return np.asarray(data)
        import dask
        from dask.callbacks import Callback

        class report(Callback):
            def _start_state(self, dsk, state):
                self.total = max(1, sum(len(state[key]) for key in ("ready", "waiting", "running", "finished")))
                progress(0.0, description)

            def _posttask(self, key, result, dsk, state, workerID):
                progress(len(state["finished"]) / self.total, description)

        return np.asarray(dask.compute(data, callbacks=[report()._callback])[0])

    @staticmethod
    def fileSections(records, progress=None):
        """Yield each record with a byte-weighted child section.

        Zero-byte files receive one unit of weight.
        Successful completion of an iteration advances its entire section,
        including work skipped through verified reuse.

        Exceptions do not mark the current file complete.
        """
        records = list(records)
        weights = [max(1, record["size_bytes"]) for record in records]
        total = sum(weights)
        completed = 0

        for index, (record, weight) in enumerate(zip(records, weights)):
            child = None

            if progress is not None:
                label = f"File {index + 1}/{len(records)} {record['name']}"
                child = progress.section(completed / total, (completed + weight) / total, label=label)
                child(0, "Preparing file")

            yield record, child

            if child is not None:
                child(1, "File processed")

            completed += weight

        if progress is not None and not records:
            progress(1, "No files to process")

    def finish(self, description):
        """Complete this progress scope without completing its parent.

        Root:
            Explicitly mark the whole operation successfully complete.

        Child section:
            Advance to this section's endpoint and update its description.
            Never mark the entire operation complete.

        Only the root owner may report overall success after commitment and
        cleanup. Completing a helper is not completion of the enclosing action.
        """
        root = self._root

        if root._closed:
            return

        if self is not root:
            self(1.0, description)
            return

        root._finished = True
        root._fraction = 1.0
        root._description = str(description)

        if root._bar is not None:
            try:
                root._bar.set_description_str(root._description, refresh=False)
                root._bar.n = 100
                root._bar.refresh()
            except Exception as error:
                root._disableDisplay(error)
                
    def close(self, outcome=None):
        """Close only a display owned by this scope.

        Child sections borrow the root display. Closing a child must not close
        the parent's display or invent an overall success/failure outcome.

        The root owner is responsible for closing the display after handling
        the actual operation outcome.
        """
        root = self._root

        if self is not root or root._closed:
            return

        root._closed = True
        bar = root._bar
        root._bar = None

        if bar is None:
            return

        try:
            if outcome is not None and not root._finished:
                bar.set_description_str(f"{outcome} — {root._description}", refresh=False)

            bar.n = root._fraction * 100
            bar.refresh()
            bar.close()
        except Exception:
            # A rendering/close failure must not replace the scientific error.
            pass
        finally:
            # printing goes straight on again (after the bar's last line), with anything held for a line not ended yet
            _pglBarOutput.remove(root)

    def __enter__(self): return self

    def __exit__(self, exceptionType, exception, traceback):
        """Release this scope without closing a borrowed parent display.

        Exceptions propagate unchanged. A child helper cannot decide whether
        its parent recovers, fails, or continues with another operation.
        """
        if self is not self._root:
            return False

        if exceptionType is None:
            outcome = None if self._finished else "Not completed"
        elif issubclass(exceptionType, KeyboardInterrupt):
            outcome = "Interrupted"
        else:
            outcome = "Failed"

        self.close(outcome)
        return False

################################################################
# Network activity: transfers in progress, round trips and speeds
################################################################
class _pglNetworkActivity:
    """What PGL is sending or receiving over the network, for status displays (e.g. the database viewer).

    Transfers (SFTP reads and writes, batched reads) report their bytes as they
    arrive; database queries report while they run and count their result's
    bytes when it has arrived; connection setup reports as a timed wait
    (direction "wait"). Database connections also report the time of a query
    that takes one network round trip. Recording is a lock and a clock reading per piece of
    data, so it does not slow transfers. Displays poll snapshot() on their own
    schedule; nothing here calls back into them.

    Speeds and round trips are kept per server (host name). A finished
    transfer updates its server's download or upload speed only when it was
    large enough to measure bandwidth rather than latency.

    Connections that fail (a server that cannot be reached, or a link that
    drops while in use) are kept per server too, until a later connection to
    that server succeeds, so a display can say the connection was lost.

    So are database problems that are not the network's (recordProblem): the
    server reached, but refusing what PGL asks of it, e.g. a schema older than
    this PGL (a table or column missing) or a password rejected. A connection
    working does not clear them; a display that has checked the database's
    status since a problem's time knows what to say about it.
    """
    _lock = threading.Lock()
    _transfers = {}
    _nextToken = 0
    roundTrips = {}         # host: seconds
    speeds = {}             # (host, "download" or "upload"): bytes per second
    failures = {}           # host: {"error": why, "time": when (time.time())}, until a connection to it succeeds
    failureCount = 0        # failures recorded so far (failureMark), so work can tell whether one happened while it ran
    problems = {}           # host: {"kind": "schema" or "password", "error": why, "time": when (time.time())}, the latest of each server
    # transfers smaller than this mostly measure latency, so they do not set the speed
    MEASURE_MIN_BYTES = 256 * 1024
    # the live speed is measured between pieces of data arriving over about this many recent seconds,
    # once they span at least RATE_MIN_SECONDS; with no data for STALL_SECONDS it falls toward zero
    WINDOW_SECONDS = 3.0
    RATE_MIN_SECONDS = 0.5
    STALL_SECONDS = 3.0
    # a wait on the main thread lasting this long prints what it is waiting for (see waiting())
    NOTICE_SECONDS = 2.0

    # =====================================================================
    @classmethod
    def start(cls, description, host, *, totalBytes=None, direction="download"):
        """Begin a transfer; returns its token for advance() and finish()."""
        now = time.monotonic()
        with cls._lock:
            cls._nextToken += 1
            token = cls._nextToken
            cls._transfers[token] = {"description": str(description), "host": host or "", "direction": direction, "done": 0,
                                     "total": totalBytes, "started": now, "firstData": None, "firstBytes": 0, "samples": []}
        return token

    # =====================================================================
    @classmethod
    def advance(cls, token, nBytes, *, totalBytes=None):
        """Count bytes moved (and the total, once it is known)."""
        if not nBytes and totalBytes is None: return
        now = time.monotonic()
        with cls._lock:
            transfer = cls._transfers.get(token)
            if transfer is None: return
            if totalBytes is not None: transfer["total"] = totalBytes
            if not nBytes: return
            if transfer["firstData"] is None: transfer["firstData"], transfer["firstBytes"] = now, nBytes
            transfer["done"] += nBytes
            samples = transfer["samples"]
            samples.append((now, transfer["done"]))
            # keep about one window of samples, and at least two
            while len(samples) > 2 and now - samples[1][0] > cls.WINDOW_SECONDS: samples.pop(0)

    # =====================================================================
    @classmethod
    def finish(cls, token):
        """End a transfer; a large enough one sets its server's speed."""
        now = time.monotonic()
        with cls._lock:
            transfer = cls._transfers.pop(token, None)
            if transfer is None or transfer["done"] < cls.MEASURE_MIN_BYTES: return
            # from the first data to the end: the wait for the first piece is latency, not bandwidth
            if transfer["firstData"] is not None and now - transfer["firstData"] > 0.05:
                rate = (transfer["done"] - transfer["firstBytes"]) / (now - transfer["firstData"])
            else:
                rate = transfer["done"] / max(now - transfer["started"], 1e-6)
            cls.speeds[(transfer["host"], transfer["direction"])] = rate

    # =====================================================================
    @classmethod
    @contextmanager
    def waiting(cls, description, host, timeoutSeconds=None):
        """Report a network wait that moves no counted data (e.g. logging in to a server) while the block runs.

        On the main thread, where someone is usually waiting at a prompt, a wait
        lasting NOTICE_SECONDS prints what it is waiting for and, given
        timeoutSeconds, how long it waits for a response. Waits that finish sooner
        print nothing. Worker threads (e.g. the database viewer's) show waits
        in their own displays instead.
        """
        token = cls.start(description, host, direction="wait")
        notice = None
        if threading.current_thread() is threading.main_thread():
            limit = f" (times out after {timeoutSeconds:g} s without a response)" if timeoutSeconds else ""
            notice = threading.Timer(cls.NOTICE_SECONDS, lambda: print(f"⏳ {description}...{limit}", flush=True))
            notice.daemon = True
            notice.start()
        try:
            yield
        finally:
            if notice is not None: notice.cancel()
            cls.finish(token)

    # =====================================================================
    @classmethod
    def recordRoundTrip(cls, host, seconds):
        """The time of one network round trip to a server (e.g. a one-query exchange with its database)."""
        with cls._lock:
            cls.roundTrips[host or ""] = float(seconds)

    # =====================================================================
    @classmethod
    def recordFailure(cls, host, error):
        """A connection to a server that failed or dropped (error: the exception, or why), kept until recordConnected(host)."""
        text = error if isinstance(error, str) else (str(error).strip().splitlines() or [type(error).__name__])[0]
        with cls._lock:
            cls.failures[host or ""] = {"error": text, "time": time.time()}
            cls.failureCount += 1

    # =====================================================================
    @classmethod
    def recordProblem(cls, host, kind, error):
        """A database server reached but refusing what was asked (kind: "schema" for a table, column or function missing or access
        refused, as when its schema is older than this PGL's; "password" for a rejected password); error: the exception, or why."""
        text = error if isinstance(error, str) else (str(error).strip().splitlines() or [type(error).__name__])[0]
        with cls._lock:
            cls.problems[host or ""] = {"kind": kind, "error": text, "time": time.time()}

    # =====================================================================
    @classmethod
    def failureMark(cls):
        """A mark to compare with later (failedSince): whether a connection failed after it, even if a later one worked."""
        with cls._lock: return cls.failureCount

    # =====================================================================
    @classmethod
    def failedSince(cls, mark):
        """Whether a connection failed or dropped after failureMark() returned mark."""
        with cls._lock: return cls.failureCount > mark

    # =====================================================================
    @classmethod
    def lastFailure(cls):
        """The most recent failure still standing, as (host, error), or None."""
        with cls._lock:
            if not cls.failures: return None
            host, failure = max(cls.failures.items(), key=lambda item: item[1]["time"])
            return host, failure["error"]

    # =====================================================================
    @classmethod
    def recordConnected(cls, host):
        """A connection to a server that succeeded, so an earlier failure no longer stands."""
        with cls._lock:
            cls.failures.pop(host or "", None)

    # =====================================================================
    @classmethod
    def snapshot(cls):
        """Transfers in progress (oldest first, each with its live speed), the recorded round trips and speeds, and the servers whose last connection failed."""
        now = time.monotonic()
        with cls._lock:
            transfers = []
            for transfer in cls._transfers.values():
                rate = None
                samples = transfer["samples"]
                if len(samples) >= 2:
                    (t0, d0), (t1, d1) = samples[0], samples[-1]
                    # between arrivals, so the speed holds steady between pieces; a stalled transfer slows toward zero
                    if now - t1 > cls.STALL_SECONDS: rate = (d1 - d0) / (now - t0)
                    elif t1 - t0 >= cls.RATE_MIN_SECONDS: rate = (d1 - d0) / (t1 - t0)
                transfers.append({key: transfer[key] for key in ("description", "host", "direction", "done", "total", "started")} | {"rate": rate})
            return {"transfers": transfers, "roundTrips": dict(cls.roundTrips), "speeds": dict(cls.speeds),
                    "failures": {host: dict(failure) for host, failure in cls.failures.items()},
                    "problems": {host: dict(problem) for host, problem in cls.problems.items()}}

    # =====================================================================
    @staticmethod
    def formatBytes(count):
        """A byte count for people: 950 B, 12.3 KB, 4.5 MB, 1.20 GB."""
        for unit, size in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
            if count >= size: return f"{count / size:.2f} {unit}" if unit == "GB" else f"{count / size:.1f} {unit}"
        return f"{int(count)} B"


# =========================================================================
class _pglStage:
    """What slow work on this thread is doing now, for a window that shows it (e.g. the database viewer's Save pipeline).

    Long steps that are not network transfers (rebuilding a history, checking
    it, restoring actions) report a short phrase with report(); a caller that
    shows progress wraps the work in listen(callback), and its callback gets
    each phrase. Listeners are per thread, so work on other threads is not
    shown. With no listener, report() costs a lookup and does nothing.
    """
    _listeners = threading.local()

    # =====================================================================
    @classmethod
    @contextmanager
    def listen(cls, callback):
        """While active, callback(text) gets each stage this thread reports."""
        stack = getattr(cls._listeners, "stack", None)
        if stack is None: stack = cls._listeners.stack = []
        stack.append(callback)
        try: yield
        finally:
            # this listener, by identity (list.remove compares by value, as pglMessages.collectWarnings explains)
            for index in range(len(stack) - 1, -1, -1):
                if stack[index] is callback:
                    del stack[index]
                    break

    # =====================================================================
    @classmethod
    def report(cls, text):
        """Tell this thread's listeners what the work is doing now, e.g. "Reading the history of checkpoint 25 (2 of 4)"."""
        for callback in list(getattr(cls._listeners, "stack", None) or []):
            try:
                callback(str(text))
            except Exception:
                pass  # a display problem must never stop the work
        _pglRunActivity.emit({"kind": "stage", "text": str(text)})


# =========================================================================
class _pglRunActivity:
    """What a run is doing, for a runner that reports it (pglActionRunner): its pipeline's steps starting and
    ending, progress (pglProgress updates) and stages (_pglStage).

    Events are dicts with a "kind": "step" (owner, index, first, last, name and state: "started", or the step's
    ending status, e.g. "SUCCESS"), "progress" (fraction, text) or "stage" (text). Listeners are for the whole
    process, since a run's work can report from other threads; with none, emit() costs a check of an empty list.
    """
    _listeners = []
    _lock = threading.Lock()

    # =====================================================================
    @classmethod
    @contextmanager
    def listen(cls, callback):
        """While active, callback(event) gets every event this process emits."""
        with cls._lock: cls._listeners = cls._listeners + [callback]
        try: yield
        finally:
            with cls._lock: cls._listeners = [listener for listener in cls._listeners if listener is not callback]

    # =====================================================================
    @classmethod
    def emit(cls, event):
        """Pass an event to every listener."""
        for callback in cls._listeners:
            try:
                callback(event)
            except Exception:
                pass  # reporting must never stop the work
