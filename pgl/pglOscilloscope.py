################################################################
#   filename: pglOscilloscope.py
#    purpose: Live view of analog inputs, like an oscilloscope, for any
#             pglAnalogInputDevice (e.g. to check a photodiode amplifier)
#         by: JLG
#       date: Dec 27, 2026
################################################################

###########
# Import
##########
import html
import json
import math
import subprocess
import sys
import threading
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QApplication, QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from .pglMessages import pglMessages
from .pglDialog import _pglTextSize, _pglTextSizes


################################################################################################
# pglOscilloscope: streams from the device and sends frames to the window
################################################################################################
class pglOscilloscope:
    """
    Watch analog inputs live, like an oscilloscope, e.g. to check a photodiode amplifier's
    gain, offset, noise and whether it clips.

    Works with any pglAnalogInputDevice, through its public calls: getAnalogInputCapabilities
    (channels, input ranges, top scan rate), startAnalogRead (duration=None streams until
    stopped), getAnalogReadLatest (the newest scans), getAnalogReadStatus and stopAnalogRead.

    run() opens a window with the latest traces, updated about 30 times a second, until it is
    closed (or the kernel is interrupted). The vertical scale is the device's full input range
    (±voltageRange), so a trace at the plot's edge is clipping at the input. In the window:
        - channel buttons turn each trace on or off (only channels that are on are streamed)
        - Input: single-ended (each channel against GND) or differential (each even channel
          minus the next odd one), on devices that read differential inputs
        - a slider sets the time span (10 divisions)
        - menus set the input range and scan rate (either restarts the stream)
        - a trigger (rising or falling, on any channel that is on), with its level on the
          vertical slider beside the plot, aligns all traces on that channel crossing the
          level, 10% of the span after the left edge. When no trigger comes for a while, the
          live input is shown again (auto mode).
        - Pause holds the frame
    Below the plot are each channel's min, max, mean, peak to peak and SD over the frame.
    Nothing is saved.

    Usage:
        pglOscilloscope(labJack, "AIN0", timeSpan=0.05).run()
        labJack.oscilloscope("AIN0")             # the same, from the device
        calibration.oscilloscope()               # the photodiode on a pglDisplayCalibration's device
    """
    TIME_SPANS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
    FRAME_INTERVAL = 1 / 30
    # frames are reduced to at most this many min/max pairs per channel
    MAX_BINS = 2000
    # channel buttons shown by default (the device's first ones)
    N_CHANNEL_BUTTONS = 4

    # ================================================================
    def __init__(self, device, channels="AIN0", *, timeSpan=0.1, voltageRange=10.0, scanRate=10000.0, trigger=None, triggerLevel=0.0, differential=False):
        """
        Args:
            device: a pglAnalogInputDevice (e.g. pglLabJack)
            channels: analog input(s) shown at first (e.g. "AIN0" or ["AIN0", "AIN1"]); default "AIN0"
            timeSpan: initial time across the plot in seconds (default 0.1), set to the nearest of 1, 2, 5 steps from 1 ms to 10 s
            voltageRange: initial input range in volts (default 10, i.e. ±10 V); one of the device's ranges
            scanRate: initial samples/s per channel (default 10000)
            trigger: None (free running), "rising" or "falling", at first on the first channel
            triggerLevel: trigger level in volts (default 0)
            differential: False (default) reads each channel against GND; True reads each even
                channel minus the next odd one (AIN0 as AIN0−AIN1), e.g. with an amplifier's output
                on AIN0 and its BNC shield on AIN1, so noise common to both (ground-loop hum) cancels.
                For devices whose capabilities report "differential".
        """
        self.device = device
        self.differential = bool(differential)
        self.channels = [channels] if isinstance(channels, (str, int)) else list(channels)
        self.channels = [f"AIN{channel}" if isinstance(channel, int) else str(channel) for channel in self.channels]
        self.timeSpan, self.voltageRange, self.scanRate = timeSpan, voltageRange, scanRate
        self.trigger = "off" if trigger in (None, False, "off") else trigger
        self.triggerLevel = triggerLevel

    # ================================================================
    def _check(self):
        """
        Check the settings against what the device can do. Returns its capabilities, or None (after a warning)
        """
        from numbers import Real
        device = self.device
        try: capabilities = dict(device.getAnalogInputCapabilities())
        except (AttributeError, NotImplementedError):
            pglMessages.warning(f"pglOscilloscope needs an analog input device that reports its capabilities (getAnalogInputCapabilities); "
                                f"{type(device).__name__} does not.")
            return None
        ranges = [float(value) for value in capabilities.get("voltageRanges") or []]
        maxRate = float(capabilities.get("maxAggregateScanRate") or 0)
        if not self.channels or len(self.channels) > 8:
            pglMessages.warning("pglOscilloscope: give 1 to 8 analog channels, e.g. channels=\"AIN0\" or [\"AIN0\", \"AIN1\"].")
            return None
        if not ranges or self.voltageRange not in ranges:
            pglMessages.warning(f"pglOscilloscope: voltageRange must be one of {', '.join(f'{value:g}' for value in ranges)} (volts), not {self.voltageRange}.")
            return None
        if self.trigger not in ("off", "rising", "falling"):
            pglMessages.warning(f"pglOscilloscope: trigger must be None, \"rising\" or \"falling\", not {self.trigger!r}.")
            return None
        for name in ("timeSpan", "scanRate", "triggerLevel"):
            value = getattr(self, name)
            if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value) or (name != "triggerLevel" and value <= 0):
                pglMessages.warning(f"pglOscilloscope: {name} must be a {'positive ' if name != 'triggerLevel' else ''}number, not {value!r}.")
                return None
        if maxRate and float(self.scanRate) * len(self.channels) > maxRate:
            pglMessages.warning(f"pglOscilloscope: {self.scanRate:g} samples/s on {len(self.channels)} channel(s) is more than the device's {maxRate:g} "
                                "samples/s in all. Lower scanRate or use fewer channels.")
            return None
        if self.differential and not capabilities.get("differential"):
            pglMessages.warning(f"pglOscilloscope: {type(device).__name__} does not read differential inputs. Use differential=False.")
            return None
        if device.getAnalogReadStatus().get("running"):
            pglMessages.warning("pglOscilloscope: the device is already streaming. Wait for that acquisition to finish, or stop it, then try again.")
            return None
        capabilities["voltageRanges"], capabilities["maxAggregateScanRate"] = ranges, maxRate
        return capabilities

    # ================================================================
    def run(self):
        """
        Open the window and stream until it is closed (or the kernel is interrupted)
        """
        capabilities = self._check()
        if capabilities is None: return
        self.state = {"timeSpan": min(self.TIME_SPANS, key=lambda span: abs(np.log(span / float(self.timeSpan)))), "voltageRange": float(self.voltageRange),
                      "scanRate": float(self.scanRate), "trigger": self.trigger, "triggerLevel": float(self.triggerLevel),
                      "channels": list(self.channels), "triggerChannel": self.channels[0], "differential": self.differential}

        # start streaming first, so a setting the device refuses is reported here, without a window
        self.streaming, self.actualRate = False, None
        try: self._startStream()
        except Exception as error:
            pglMessages.warning(f"pglOscilloscope could not start streaming {', '.join(self.channels)}{' (differential)' if self.differential else ''} on the ±{self.voltageRange:g} V range at "
                                f"{self.scanRate:g} samples/s: {error}")
            return

        # the channel buttons: the device's first channels, then any other channel asked for
        deviceChannels = list(capabilities.get("channels") or [])
        buttons = deviceChannels[:self.N_CHANNEL_BUTTONS] + [channel for channel in self.channels if channel not in deviceChannels[:self.N_CHANNEL_BUTTONS]]
        name = getattr(self.device, "deviceDescription", None) or type(self.device).__name__
        self.window = _pglOscilloscopeWindowProcess(title=f"Oscilloscope: {name}", availableChannels=buttons, voltageRanges=capabilities["voltageRanges"],
                                                    maxAggregateScanRate=capabilities["maxAggregateScanRate"], differentialAvailable=bool(capabilities.get("differential")), **self.state)
        if not self.window.start():
            self._stopStream()
            return
        pglMessages.message("Showing the oscilloscope window. Close it to continue.")

        # keep a device's retained buffer bounded by restarting the stream (when it says how much it can hold)
        self.maxRetainedSamples = capabilities.get("maxRetainedSamples")
        self.restartNeeded, self.nextAttempt, self.carry = False, 0.0, None
        self.heldFrame, self.heldTime = None, 0.0
        try:
            while self.window.isOpen():
                frameStart = time.monotonic()
                self._applyControls()
                if self.restartNeeded and frameStart >= self.nextAttempt: self._restart(frameStart)
                if self.streaming and not self._showFrame(frameStart): break
                time.sleep(max(0.0, self.FRAME_INTERVAL - (time.monotonic() - frameStart)))
        except KeyboardInterrupt:
            pass
        finally:
            self._stopStream()
            self.window.close()

    # ================================================================
    def _startStream(self):
        state = self.state
        rate = state["scanRate"]
        self.actualRate = float(self.device.startAnalogRead(duration=None, channels=state["channels"], scanRate=rate,
                                                            scansPerRead=max(1, int(rate / 50)), voltageRange=state["voltageRange"], differential=state["differential"]))
        self.streaming = True

    # ================================================================
    def _stopStream(self):
        if not self.streaming and not self.device.getAnalogReadStatus().get("running"): return
        try: self.device.stopAnalogRead(waitToFinish=False, doNotTruncate=True)
        except Exception as error:
            if getattr(self, "window", None) is not None: self.window.sendStatus(f"Could not stop the stream cleanly: {error}", 1)
        self.streaming = False

    # ================================================================
    def _restart(self, now):
        """Restart the stream with the current channels, range and rate (after a control change or an error); with no channels on, just stop it"""
        state = self.state
        self._stopStream()
        if not state["channels"]:
            self.restartNeeded = False
            self.window.sendStatus("No channels selected: the stream is stopped. Turn a channel on to start it again.")
            return
        try:
            self.window.sendStatus(f"Starting the stream: {self._channelText()}, ±{state['voltageRange']:g} V at {state['scanRate']:g} samples/s…")
            self._startStream()
            self.restartNeeded = False
        except Exception as error:
            # e.g. a rate the range can not reach: shown in the window, tried again in a second
            self.window.sendStatus(f"Could not start the stream: {error}. Try another range or scan rate.", 2)
            self.nextAttempt = now + 1.0

    # ================================================================
    def _channelText(self):
        """The streamed channels as measured, e.g. "AIN0, AIN2" or "AIN0−AIN1 (differential)" """
        state = self.state
        if not state["differential"]: return ", ".join(state["channels"])
        names = [f"{channel}−AIN{int(channel[3:]) + 1}" if channel[3:].isdigit() else channel for channel in state["channels"]]
        return ", ".join(names) + " (differential)"

    # ================================================================
    def _applyControls(self):
        """Control changes made in the window"""
        state = self.state
        for control in self.window.getControls():
            for name in ("voltageRange", "scanRate"):
                if name in control and float(control[name]) != state[name]:
                    state[name] = float(control[name])
                    self.restartNeeded, self.carry, self.heldFrame = True, None, None
            if "differential" in control and bool(control["differential"]) != state["differential"]:
                state["differential"] = bool(control["differential"])
                self.restartNeeded, self.carry, self.heldFrame = True, None, None
            if "channels" in control and list(control["channels"]) != state["channels"]:
                state["channels"] = [str(channel) for channel in control["channels"]]
                self.restartNeeded, self.carry, self.heldFrame = True, None, None
            if control.get("triggerChannel") in state["channels"]: state["triggerChannel"], self.heldFrame = control["triggerChannel"], None
            if "timeSpan" in control: state["timeSpan"], self.heldFrame = float(control["timeSpan"]), None
            if "trigger" in control: state["trigger"], self.heldFrame = control["trigger"], None
            if "triggerLevel" in control: state["triggerLevel"], self.heldFrame = float(control["triggerLevel"]), None

    # ================================================================
    def _showFrame(self, now):
        """
        Send the newest frame (triggered, held or live) to the window. Returns False once the window has closed.
        """
        state, rate = self.state, self.actualRate
        channels = state["channels"]
        spanScans = max(2, int(round(state["timeSpan"] * rate)))
        latest = self.device.getAnalogReadLatest(2 * spanScans if state["trigger"] != "off" else spanScans)
        values = np.asarray(latest["data"], dtype=float).reshape(-1, len(channels))
        # after a restart for the buffer's size, the previous stream's tail fills the frame until the new one has enough
        if self.carry is not None and len(values) < 2 * spanScans: values = np.concatenate((self.carry[-(2 * spanScans - len(values)):], values))
        else: self.carry = None

        # the stream stopped by itself (an error or a dropped connection): restart in a second
        if not latest.get("running", True):
            error = self.device.getAnalogReadStatus().get("error")
            self._stopStream()
            self.restartNeeded, self.nextAttempt = True, now + 1.0
            return self.window.sendStatus(f"The stream stopped{f': {error}' if error else ''}. Restarting…", 2) or self.window.isOpen()

        status, statusLevel, triggered = f"Streaming {self._channelText()} on the ±{state['voltageRange']:g} V range at {rate:,.0f} samples/s.", 0, False
        if state["trigger"] != "off":
            found = self._findTrigger(values, spanScans, channels.index(state["triggerChannel"]) if state["triggerChannel"] in channels else 0)
            if found is not None:
                index, pre, post = found
                segment = values[index - pre:index + post]
                self.heldFrame, self.heldTime = ((np.arange(len(segment)) - pre) / rate, segment), now
            if self.heldFrame is not None and now - self.heldTime < max(0.5, 2 * state["timeSpan"]):
                # triggered, or the last triggered frame held for a while
                (times, segment), triggered = self.heldFrame, True
                if found is None: status = "Waiting for the trigger…"
            else:
                # auto: no trigger for a while, so the live input
                segment = values[-spanScans:]
                times = (np.arange(len(segment)) - (len(segment) - 1)) / rate
                direction = "upward" if state["trigger"] == "rising" else "downward"
                status, statusLevel = f"No trigger: {state['triggerChannel']} does not cross {state['triggerLevel']:g} V {direction}. Showing the live input.", 1
        else:
            segment = values[-spanScans:]
            times = (np.arange(len(segment)) - (len(segment) - 1)) / rate
        if not len(times): return True

        sent = self.window.sendFrame(*self._decimate(times, segment), channels=channels, triggered=triggered, stats=self._statistics(segment),
                                     scanRate=rate, status=status, statusLevel=statusLevel)
        # restart before the buffer grows too large, keeping its tail to fill the frame meanwhile
        if sent and self.maxRetainedSamples and latest["scanCount"] * len(channels) > max(self.maxRetainedSamples, 4 * spanScans * len(channels)):
            self.carry = np.asarray(self.device.getAnalogReadLatest(2 * spanScans)["data"], dtype=float).reshape(-1, len(channels))
            self._stopStream()
            try: self._startStream()
            except Exception as error:
                self.restartNeeded, self.nextAttempt = True, now + 1.0
                self.window.sendStatus(f"Could not restart the stream: {error}.", 2)
        return sent

    # ================================================================
    def _findTrigger(self, values, spanScans, channelIndex):
        """The latest crossing of the trigger level on the trigger channel with a whole frame around it: (index, pre, post), or None"""
        pre = int(round(0.1 * spanScans))
        post = spanScans - pre
        signal = values[:, channelIndex]
        before, after = signal[:-1], signal[1:]
        level = self.state["triggerLevel"]
        crossing = (before < level) & (after >= level) if self.state["trigger"] == "rising" else (before > level) & (after <= level)
        crossings = np.flatnonzero(crossing) + 1
        crossings = crossings[(crossings >= pre) & (crossings + post <= len(signal))]
        return (int(crossings[-1]), pre, post) if crossings.size else None

    # ================================================================
    def _decimate(self, times, values):
        """At most MAX_BINS min/max pairs, so peaks and spikes stay visible however long the span"""
        n, maxBins = len(times), self.MAX_BINS
        if n <= 2 * maxBins: return times, values
        binSize = int(np.ceil(n / maxBins))
        nBins = int(np.ceil(n / binSize))
        padded = np.full((nBins * binSize, values.shape[1]), np.nan)
        padded[:n] = values
        padded = padded.reshape(nBins, binSize, values.shape[1])
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            low, high = np.nanmin(padded, axis=1), np.nanmax(padded, axis=1)
        return np.repeat(times[::binSize][:nBins], 2), np.stack((low, high), axis=1).reshape(2 * nBins, values.shape[1])

    # ================================================================
    def _statistics(self, values):
        """Each channel's min, max, mean, peak to peak and SD over the frame, and whether it reaches the input range"""
        stats = []
        for index in range(values.shape[1]):
            column = values[:, index]
            column = column[np.isfinite(column)]
            if not column.size: stats.append({}); continue
            low, high = float(column.min()), float(column.max())
            stats.append({"min": low, "max": high, "mean": float(column.mean()), "peakToPeak": high - low, "sd": float(column.std()),
                          "clipped": bool(max(abs(low), abs(high)) >= 0.98 * self.state["voltageRange"])})
        return stats


################################################################################################
# The kernel's link to the window, which is its own process
################################################################################################
class _pglOscilloscopeWindowProcess:
    """
    The window runs as its own process, as the log window does, so it stays responsive while
    the kernel reads the stream: frames go to it as JSON lines on its stdin, and the controls
    changed in it come back as JSON lines on its stdout. Closing the window ends its process,
    which isOpen() then reports. Not shown over VS Code Remote SSH, where the device and the
    window would be on different computers.
    """
    # ================================================================
    def __init__(self, title="Oscilloscope", **config):
        self.config = dict(config, title=title)
        self._process, self._thread, self._controls = None, None, None

    # ================================================================
    def start(self):
        """
        Open the window. Returns True if it opened.
        """
        import queue
        from .pglDialog import pglRemoteDialog
        if self._process is not None: return True
        if pglRemoteDialog._isRemote():
            pglMessages.warning("The oscilloscope window can not open over VS Code Remote SSH, since it must run on the computer the device is "
                                "connected to. Run it from a notebook on that computer.")
            return False
        scriptPath = Path(__file__).parent / "pglTraitsDialogStandalone.py"
        try:
            self._process = subprocess.Popen([sys.executable, str(scriptPath), "--oscilloscope", json.dumps(self.config)],
                                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError as error:
            pglMessages.warning(f"Could not open the oscilloscope window ({error}).")
            self._process = None
            return False
        self._controls = queue.Queue()
        self._thread = threading.Thread(target=self._readControls, name="pglOscilloscopeControls", daemon=True)
        self._thread.start()
        return True

    # ================================================================
    def _readControls(self):
        """Background thread: queue each control change the window sends, until it closes"""
        for line in self._process.stdout:
            try: control = json.loads(line)
            except ValueError: continue
            if isinstance(control, dict): self._controls.put(control)

    # ================================================================
    def isOpen(self):
        """Whether the window is still open"""
        return self._process is not None and self._process.poll() is None

    # ================================================================
    def getControls(self):
        """
        Control changes made in the window since the last call, oldest first, e.g.
        [{"timeSpan": 0.2}, {"voltageRange": 1.0}, {"channels": ["AIN0", "AIN1"], "scanRate": 50000.0},
         {"trigger": "rising", "triggerLevel": 0.5, "triggerChannel": "AIN0"}]
        """
        import queue
        controls = []
        while self._controls is not None:
            try: controls.append(self._controls.get_nowait())
            except queue.Empty: break
        return controls

    # ================================================================
    def send(self, message):
        """Send one message (a JSON-serializable dict with a "kind") to the window. Returns False once the window has closed."""
        if not self.isOpen(): return False
        try:
            self._process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            self._process.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    # ================================================================
    def sendFrame(self, times, values, *, channels=None, triggered=None, stats=None, scanRate=None, status=None, statusLevel=0):
        """
        Show a frame: times (seconds, n) and values (volts, n x channels, named by channels), sent as
        float32. times are relative to the trigger when triggered, else to the latest sample. stats are
        per channel dicts (min, max, mean, peakToPeak, sd, clipped) of the undecimated data.
        """
        import base64
        values = np.asarray(values, dtype="<f4").reshape(len(times), -1)
        return self.send({"kind": "frame", "times": base64.b64encode(np.asarray(times, dtype="<f4").tobytes()).decode("ascii"),
                          "values": [base64.b64encode(np.ascontiguousarray(values[:, index]).tobytes()).decode("ascii") for index in range(values.shape[1])],
                          "channels": list(channels) if channels is not None else None, "triggered": triggered, "stats": stats or [],
                          "scanRate": scanRate, "status": status, "statusLevel": int(statusLevel)})

    # ================================================================
    def sendStatus(self, text, level=0):
        """Show a status line in the window (level 0 note, 1 warning, 2 error)"""
        return self.send({"kind": "status", "text": str(text), "level": int(level)})

    # ================================================================
    def close(self):
        """Close the window (if still open) and end its process"""
        if self._process is None: return
        try: self._process.stdin.close()
        except (BrokenPipeError, OSError, ValueError): pass
        try: self._process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try: self._process.wait(timeout=2)
            except subprocess.TimeoutExpired: self._process.kill()
        self._process = None


################################################################################################
# The window (its own process): traces, readout and controls
################################################################################################
class _pglOscilloscopeDialog(QWidget):
    """
    Live traces sent by the kernel (pglOscilloscope). Frames come as JSON lines on stdin, and
    control changes go back as JSON lines on stdout. See pglOscilloscope for what it shows.
    """
    SCAN_RATES = (1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 50000.0, 100000.0)
    # each channel keeps its color, by its place in the channel buttons
    COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#7f7f7f")
    # pgl's dark palette around a white plot (as on pgl's other windows)
    BACKGROUND, PANEL, BORDER, BUTTON, HOVER = "#1e1f22", "#2b2d31", "#3a3d42", "#34373c", "#3f4247"
    TEXT, MUTED, ACCENT, WARNING, ERROR = "#eaecef", "#9aa0a6", "#4a8cff", "#e3b341", "#ff7b72"
    # on the white plot
    INK, GRID, LIMIT = "#2b2b2b", "#c8c8c8", "#d62728"
    # trigger level slider steps across ±range
    LEVEL_STEPS = 1000
    DRAW_MS = 33

    # =====================================================================
    class _Reader(QObject):
        """Reads the kernel's messages on a background thread and hands them to the window"""
        received = Signal(object)
        finished = Signal()

        def run(self):
            for line in sys.stdin.buffer:
                try: message = json.loads(line)
                except ValueError: continue
                self.received.emit(message)
            self.finished.emit()

    # =====================================================================
    def __init__(self, config):
        super().__init__()
        # the channel buttons, and those shown (streamed)
        self.channels = list(config.get("channels") or ["AIN0"])
        self.allChannels = list(config.get("availableChannels") or self.channels)
        self.allChannels += [channel for channel in self.channels if channel not in self.allChannels]
        self.channels = [channel for channel in self.allChannels if channel in self.channels]
        self.triggerChannel = config.get("triggerChannel") if config.get("triggerChannel") in self.channels else self.channels[0]
        self.voltageRanges = [float(value) for value in config.get("voltageRanges") or (10.0,)]
        self.maxAggregateScanRate = float(config.get("maxAggregateScanRate") or 100000.0)
        self.timeSpan = min(pglOscilloscope.TIME_SPANS, key=lambda span: abs(math.log(span / float(config.get("timeSpan", 0.1)))))
        self.voltageRange = float(config.get("voltageRange", self.voltageRanges[0]))
        self.scanRate = float(config.get("scanRate", 10000.0))
        self.trigger = config.get("trigger") or "off"
        self.triggerLevel = float(config.get("triggerLevel", 0.0))
        self.differentialAvailable = bool(config.get("differentialAvailable"))
        self.differential = bool(config.get("differential")) and self.differentialAvailable
        self.frame, self.newFrame, self.paused, self.triggeredView = None, False, False, False

        self.setWindowTitle(config.get("title") or "Oscilloscope")
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setStyleSheet(_pglTextSizes(f"""
            QWidget {{ background: {self.BACKGROUND}; color: {self.TEXT}; font-size: 13px; }}
            QLabel#muted {{ color: {self.MUTED}; }}
            QComboBox, QPushButton {{ padding: 4px 12px; border: 1px solid {self.BORDER}; border-radius: 6px; background: {self.BUTTON}; color: {self.TEXT}; }}
            QComboBox:hover, QPushButton:hover {{ background: {self.HOVER}; }}
            QComboBox:disabled, QPushButton:disabled {{ color: #6b7078; background: {self.PANEL}; }}
            QComboBox QAbstractItemView {{ background: {self.PANEL}; color: {self.TEXT}; border: 1px solid {self.BORDER}; selection-background-color: {self.ACCENT}; }}
            QPushButton:checked {{ background: {self.ACCENT}; border-color: {self.ACCENT}; color: white; }}
            QPushButton#segmentLeft {{ border-top-right-radius: 0px; border-bottom-right-radius: 0px; padding: 4px 10px; }}
            QPushButton#segmentRight {{ border-top-left-radius: 0px; border-bottom-left-radius: 0px; border-left: none; padding: 4px 10px; }}
            QSlider {{ background: transparent; }}
            QSlider::groove:horizontal {{ height: 4px; background: {self.BORDER}; border-radius: 2px; }}
            QSlider::sub-page:horizontal {{ background: {self.ACCENT}; border-radius: 2px; }}
            QSlider::groove:vertical {{ width: 4px; background: {self.BORDER}; border-radius: 2px; }}
            QSlider::handle {{ background: {self.TEXT}; border: 1px solid #6b7078; border-radius: 7px; width: 14px; height: 14px; margin: -6px; }}
            QSlider::handle:disabled {{ background: #6b7078; border-color: {self.BORDER}; }}
            QToolTip {{ background: {self.PANEL}; color: {self.TEXT}; border: 1px solid {self.BORDER}; }}
        """))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        # ---- the traces, with the trigger level slider beside them
        self.figure = Figure(figsize=(9, 4.6), facecolor=self.BACKGROUND)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(480, 260)
        self.axes = self.figure.add_subplot()
        self._styleAxes()
        self.lines = {channel: self.axes.plot([], [], color=self._color(channel), linewidth=1.1, zorder=3)[0] for channel in self.allChannels}
        self.zeroLine = self.axes.axhline(0, color="#a8a8a8", linewidth=0.8, zorder=1)
        self.rangeLines = [self.axes.axhline(sign * self.voltageRange, color=self.LIMIT, linewidth=0.7, linestyle=(0, (4, 4)), alpha=0.6, zorder=1) for sign in (-1, 1)]
        self.triggerLine = self.axes.axhline(self.triggerLevel, linewidth=0.9, linestyle=(0, (2, 3)), zorder=2)
        self.triggerMarker, = self.axes.plot([1.0], [self.triggerLevel], marker="<", markersize=9, clip_on=False, zorder=4, transform=self.axes.get_yaxis_transform())
        self.triggerTime = self.axes.axvline(0, color="#8a8a8a", linewidth=0.8, linestyle=(0, (2, 3)), zorder=2)
        # shown in place of traces when every channel is off
        self.emptyText = self.axes.text(0.5, 0.5, "No channels selected", transform=self.axes.transAxes, ha="center", va="center",
                                        fontsize=14, color="#9a9a9a", zorder=5, visible=False, bbox=dict(facecolor="white", edgecolor="none", pad=8))
        plotRow = QHBoxLayout()
        plotRow.setSpacing(4)
        plotRow.addWidget(self.canvas, 1)
        self.levelColumn = QVBoxLayout()
        self.levelColumn.setSpacing(0)
        self.levelSlider = QSlider(Qt.Vertical)
        self.levelSlider.setRange(-self.LEVEL_STEPS, self.LEVEL_STEPS)
        self.levelSlider.setToolTip("Trigger level")
        self.levelSlider.valueChanged.connect(self._onLevelSlider)
        self.levelColumn.addWidget(self.levelSlider, 1, Qt.AlignHCenter)
        self.levelWidget = QWidget()
        self.levelWidget.setLayout(self.levelColumn)
        self.levelWidget.setFixedWidth(28)
        plotRow.addWidget(self.levelWidget)
        layout.addLayout(plotRow, 1)
        self.canvas.mpl_connect("draw_event", lambda event: self._alignLevelSlider())

        # ---- the measurements, then what the stream is doing
        self.readout = QLabel()
        self.readout.setTextFormat(Qt.RichText)
        self.readout.setTextInteractionFlags(Qt.TextSelectableByMouse)
        fixed = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        fixed.setPointSizeF(_pglTextSize(max(10.0, fixed.pointSizeF() - 1)))
        self.readout.setFont(fixed)
        layout.addWidget(self.readout)
        self.status = QLabel("Starting the stream…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(self._rule())

        # ---- the channel buttons, as on an oscilloscope: each turns its trace on or off
        channelRow = QHBoxLayout()
        channelRow.setSpacing(6)
        channelRow.addWidget(self._label("Channels"))
        self.channelButtons = {}
        for channel in self.allChannels:
            button = QPushButton(channel)
            button.setCheckable(True)
            button.setChecked(channel in self.channels)
            button.setToolTip(f"Show or hide {channel}")
            color = self._color(channel)
            button.setStyleSheet(f"QPushButton {{ padding: 4px 14px; border: 1.5px solid {color}; border-radius: 12px; color: {self.TEXT}; background: transparent; }}"
                                 f"QPushButton:hover {{ background: {self.HOVER}; }}"
                                 f"QPushButton:checked {{ background: {color}; border-color: {color}; color: white; font-weight: 600; }}")
            button.toggled.connect(partial(self._onChannel, channel))
            channelRow.addWidget(button)
            self.channelButtons[channel] = button
        channelRow.addStretch(1)
        # single-ended (each channel against GND) or differential (even channel minus the next odd one)
        self.modeButtons = {}
        if self.differentialAvailable:
            channelRow.addWidget(self._label("Input"))
            channelRow.addSpacing(4)
            segment = QHBoxLayout()
            segment.setSpacing(0)
            for mode, label, name in ((False, "Single-ended", "segmentLeft"), (True, "Differential", "segmentRight")):
                button = QPushButton(label)
                button.setObjectName(name)
                button.setCheckable(True)
                button.setChecked(mode == self.differential)
                button.setToolTip("Each channel against GND" if not mode else "Each even channel minus the next odd one (AIN0−AIN1, AIN2−AIN3): "
                                  "put the signal's ground (e.g. its BNC shield) on the odd input, so noise common to both cancels")
                button.clicked.connect(partial(self._onInputMode, mode))
                segment.addWidget(button)
                self.modeButtons[mode] = button
            channelRow.addLayout(segment)
        layout.addLayout(channelRow)

        # ---- time span, range, scan rate, trigger
        controls = QHBoxLayout()
        controls.setSpacing(8)
        controls.addWidget(self._label("Time span"))
        self.spanSlider = QSlider(Qt.Horizontal)
        self.spanSlider.setRange(0, len(pglOscilloscope.TIME_SPANS) - 1)
        self.spanSlider.setPageStep(1)
        self.spanSlider.setMinimumWidth(160)
        self.spanSlider.setValue(pglOscilloscope.TIME_SPANS.index(self.timeSpan))
        self.spanSlider.valueChanged.connect(self._onTimeSpan)
        controls.addWidget(self.spanSlider, 1)
        self.spanLabel = QLabel()
        self.spanLabel.setMinimumWidth(self.spanLabel.fontMetrics().horizontalAdvance("500 ms · 50 ms/div") + 8)
        controls.addWidget(self.spanLabel)
        controls.addWidget(self._rule(vertical=True))

        controls.addWidget(self._label("Range"))
        self.rangeCombo = QComboBox()
        for value in self.voltageRanges: self.rangeCombo.addItem(f"±{value:g} V", value)
        if self.voltageRange in self.voltageRanges: self.rangeCombo.setCurrentIndex(self.voltageRanges.index(self.voltageRange))
        self.rangeCombo.currentIndexChanged.connect(self._onRange)
        controls.addWidget(self.rangeCombo)
        controls.addWidget(self._label("Scan rate"))
        self.rateCombo = QComboBox()
        self._fillRates()
        self.rateCombo.currentIndexChanged.connect(self._onRate)
        controls.addWidget(self.rateCombo)
        controls.addWidget(self._rule(vertical=True))

        controls.addWidget(self._label("Trigger"))
        self.triggerCombo = QComboBox()
        for label in ("Off", "Rising", "Falling"): self.triggerCombo.addItem(label, label.lower())
        self.triggerCombo.setCurrentIndex(("off", "rising", "falling").index(self.trigger))
        self.triggerCombo.currentIndexChanged.connect(self._sendTrigger)
        controls.addWidget(self.triggerCombo)
        controls.addWidget(self._label("on"))
        self.triggerSourceCombo = QComboBox()
        self.triggerSourceCombo.setToolTip("The channel the trigger watches; all traces are aligned on it")
        self._fillTriggerSources()
        self.triggerSourceCombo.currentIndexChanged.connect(self._sendTrigger)
        controls.addWidget(self.triggerSourceCombo)
        self.levelLabel = QLabel()
        self.levelLabel.setMinimumWidth(self.levelLabel.fontMetrics().horizontalAdvance("at −10.00 V") + 6)
        controls.addWidget(self.levelLabel)
        controls.addWidget(self._rule(vertical=True))

        self.pauseButton = QPushButton("Pause")
        self.pauseButton.setCheckable(True)
        self.pauseButton.toggled.connect(self._onPause)
        controls.addWidget(self.pauseButton)
        closeButton = QPushButton("Close")
        closeButton.clicked.connect(self.close)
        controls.addWidget(closeButton)
        layout.addLayout(controls)

        self._showChannelButtons()
        self._setLevelSlider()
        self._updateTriggerControls()
        self._updateAxes()

        # remembered where it was moved and resized to
        self.settings = QSettings("pgl", "pglOscilloscope")
        geometry = self.settings.value("geometry")
        if geometry is None or not self.restoreGeometry(geometry): self.resize(1150, 680)

        # messages from the kernel, drawn at most every DRAW_MS
        self.reader = self._Reader()
        self.reader.received.connect(self._onMessage)
        self.reader.finished.connect(self.close)
        self.readerThread = threading.Thread(target=self.reader.run, name="pglOscilloscopeReader", daemon=True)
        self.readerThread.start()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._draw)
        self.timer.start(self.DRAW_MS)

    # =====================================================================
    def _label(self, text):
        label = QLabel(text)
        label.setObjectName("muted")
        return label

    # =====================================================================
    def _rule(self, vertical=False):
        """A thin line between groups of controls"""
        rule = QFrame()
        rule.setFrameShape(QFrame.VLine if vertical else QFrame.HLine)
        rule.setStyleSheet(f"color: {self.BORDER}; background: {self.BORDER};")
        rule.setFixedWidth(1) if vertical else rule.setFixedHeight(1)
        return rule

    # =====================================================================
    def _styleAxes(self):
        """A white screen with light dotted divisions, its scales in the window's text colors"""
        axes = self.axes
        axes.set_facecolor("white")
        for spine in axes.spines.values(): spine.set_color(self.BORDER)
        axes.tick_params(colors=self.MUTED, labelcolor=self.MUTED, labelsize=9, length=0, pad=6)
        axes.xaxis.label.set_color(self.TEXT)
        axes.yaxis.label.set_color(self.TEXT)
        axes.grid(True, color=self.GRID, linewidth=0.8, linestyle=(0, (1, 3)))
        axes.set_axisbelow(True)

    # =====================================================================
    def _name(self, channel):
        """A channel as measured: AIN0, or AIN0−AIN1 when differential"""
        if self.differential and self._pairable(channel): return f"{channel}−AIN{int(channel[3:]) + 1}"
        return channel

    # =====================================================================
    @staticmethod
    def _pairable(channel):
        """Whether a channel can be read differentially (an even AIN channel)"""
        return channel.startswith("AIN") and channel[3:].isdigit() and int(channel[3:]) % 2 == 0

    # =====================================================================
    def _showChannelButtons(self):
        """In differential mode only the even channels have buttons, named for their pairs"""
        for channel, button in self.channelButtons.items():
            button.setVisible(not self.differential or self._pairable(channel))
            button.setText(self._name(channel))
            button.blockSignals(True)
            button.setChecked(channel in self.channels)
            button.blockSignals(False)

    # =====================================================================
    def _onInputMode(self, differential):
        """Switch between single-ended and differential: the kernel restarts the stream"""
        for mode, button in self.modeButtons.items(): button.setChecked(mode == differential)
        if differential == self.differential: return
        self.differential = differential
        if differential:
            channels = [channel for channel in self.channels if self._pairable(channel)]
            self.channels = channels
        self._showChannelButtons()
        self._fillRates()
        self._fillTriggerSources()
        self._updateTriggerControls()
        self._updateAxes()
        self.frame = None
        self._send(differential=self.differential, channels=self.channels, scanRate=self.scanRate, triggerChannel=self.triggerChannel)

    # =====================================================================
    def _color(self, channel):
        """Each channel keeps its color, whichever others are shown"""
        return self.COLORS[self.allChannels.index(channel) % len(self.COLORS)]

    # =====================================================================
    @staticmethod
    def _rateText(rate):
        return f"{rate / 1000:g} kHz" if rate >= 1000 else f"{rate:g} Hz"

    # =====================================================================
    @staticmethod
    def _timeText(seconds):
        return f"{seconds * 1000:g} ms" if seconds < 1 else f"{seconds:g} s"

    # =====================================================================
    def _volts(self, value, signed=True):
        """A voltage at a resolution to match the range: V on ±1 V and up, mV below"""
        scale, unit, decimals = (1.0, "V", 3 if self.voltageRange >= 10 else 4) if self.voltageRange >= 1 else (1000.0, "mV", 2 if self.voltageRange >= 0.1 else 3)
        return "–" if value is None else f"{value * scale:{'+' if signed else ''}.{decimals}f} {unit}"

    # =====================================================================
    def _send(self, **control):
        """Tell the kernel about a control change"""
        try:
            sys.stdout.write(json.dumps(control) + "\n")
            sys.stdout.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    # =====================================================================
    def _fillRates(self):
        """The scan rates the shown channels can reach together, keeping the current one when it still fits"""
        limit = self.maxAggregateScanRate / max(1, len(self.channels))
        rates = [rate for rate in self.SCAN_RATES if rate <= limit] or [min(self.SCAN_RATES[0], limit)]
        if self.scanRate <= limit and self.scanRate not in rates: rates = sorted(set(rates) | {self.scanRate})
        if self.scanRate not in rates: self.scanRate = rates[-1]
        self.rateCombo.blockSignals(True)
        self.rateCombo.clear()
        for value in rates: self.rateCombo.addItem(self._rateText(value), value)
        self.rateCombo.setCurrentIndex(rates.index(self.scanRate))
        self.rateCombo.blockSignals(False)

    # =====================================================================
    def _fillTriggerSources(self):
        """The shown channels, for the trigger to watch"""
        # with no channels on, the trigger keeps its channel for when one comes back
        if self.channels and self.triggerChannel not in self.channels: self.triggerChannel = self.channels[0]
        self.triggerSourceCombo.blockSignals(True)
        self.triggerSourceCombo.clear()
        for channel in self.channels: self.triggerSourceCombo.addItem(self._name(channel), channel)
        if self.triggerChannel in self.channels: self.triggerSourceCombo.setCurrentIndex(self.channels.index(self.triggerChannel))
        self.triggerSourceCombo.blockSignals(False)

    # =====================================================================
    def _onChannel(self, channel, shown):
        """Turn a channel's trace on or off (the kernel restarts the stream with those shown, or stops it when none are)"""
        self.channels = [name for name in self.allChannels if (name in self.channels or name == channel) and (shown or name != channel)]
        self._fillRates()
        self._fillTriggerSources()
        self._updateTriggerControls()
        self._updateAxes()
        self.frame = None
        self._send(channels=self.channels, scanRate=self.scanRate, triggerChannel=self.triggerChannel)

    # =====================================================================
    def _onTimeSpan(self, index):
        self.timeSpan = pglOscilloscope.TIME_SPANS[index]
        self._updateAxes()
        self._send(timeSpan=self.timeSpan)

    # =====================================================================
    def _onRange(self, index):
        """A new range: the plot's scale, and the trigger level kept within it"""
        self.voltageRange = float(self.rangeCombo.itemData(index))
        self.triggerLevel = min(max(self.triggerLevel, -self.voltageRange), self.voltageRange)
        self._setLevelSlider()
        self._updateTriggerControls()
        self._updateAxes()
        self.frame = None
        self._send(voltageRange=self.voltageRange, triggerLevel=self.triggerLevel)

    # =====================================================================
    def _onRate(self, index):
        self.scanRate = float(self.rateCombo.itemData(index))
        self.frame = None
        self._send(scanRate=self.scanRate)

    # =====================================================================
    def _onLevelSlider(self, value):
        """Moving the trigger level: the line follows, and the kernel triggers on the new level"""
        self.triggerLevel = value / self.LEVEL_STEPS * self.voltageRange
        self._sendTrigger()

    # =====================================================================
    def _sendTrigger(self, *args):
        self.trigger = self.triggerCombo.currentData()
        self.triggerChannel = self.triggerSourceCombo.currentData() or self.channels[0]
        self._updateTriggerControls()
        self._send(trigger=self.trigger, triggerLevel=self.triggerLevel, triggerChannel=self.triggerChannel)

    # =====================================================================
    def _onPause(self, paused):
        self.paused = paused
        self.pauseButton.setText("Run" if paused else "Pause")

    # =====================================================================
    def _setLevelSlider(self):
        self.levelSlider.blockSignals(True)
        self.levelSlider.setValue(int(round(self.triggerLevel / self.voltageRange * self.LEVEL_STEPS)))
        self.levelSlider.blockSignals(False)

    # =====================================================================
    def _updateTriggerControls(self):
        """The trigger line, marker and level in the trigger channel's color, shown when the trigger is on"""
        on = self.trigger != "off" and bool(self.channels)
        color = self._color(self.triggerChannel)
        for widget in (self.triggerSourceCombo, self.levelSlider, self.levelLabel): widget.setEnabled(on)
        self.levelLabel.setText(f"at {self._volts(self.triggerLevel, signed=False) if self.triggerLevel >= 0 else self._volts(self.triggerLevel)}")
        self.levelLabel.setStyleSheet(f"color: {self.TEXT if on else '#6b7078'};")
        self.triggerLine.set_color(color)
        self.triggerLine.set_ydata([self.triggerLevel] * 2)
        self.triggerMarker.set_color(color)
        self.triggerMarker.set_ydata([self.triggerLevel])
        for artist in (self.triggerLine, self.triggerMarker): artist.set_visible(on)
        self.triggerTime.set_visible(on and self.triggeredView)
        self.newFrame = True

    # =====================================================================
    def _alignLevelSlider(self):
        """Line the trigger level slider up with the plot's ±range, so its handle sits at the level it sets"""
        bounds = self.axes.get_window_extent()
        ratio = self.canvas.devicePixelRatioF() or 1.0
        height = self.canvas.height()
        low, high = self.axes.get_ylim()
        def pixelsFromTop(volts): return height - (bounds.y0 + (volts - low) / (high - low) * bounds.height) / ratio
        # the handle's center travels between its half-heights from the ends
        handle = 7
        top, bottom = int(round(pixelsFromTop(self.voltageRange) - handle)), int(round(height - pixelsFromTop(-self.voltageRange) - handle))
        margins = self.levelColumn.contentsMargins()
        if (margins.top(), margins.bottom()) != (max(0, top), max(0, bottom)): self.levelColumn.setContentsMargins(0, max(0, top), 0, max(0, bottom))

    # =====================================================================
    def _xScale(self):
        """Time axis units: ms below 1 s, else s"""
        return (1000.0, "ms") if self.timeSpan < 1 else (1.0, "s")

    # =====================================================================
    def _updateAxes(self, triggered=None):
        """Scales, divisions and labels for the time span, range and trigger"""
        scale, unit = self._xScale()
        if triggered is not None: self.triggeredView = bool(triggered)
        if self.trigger == "off": self.triggeredView = False
        span = self.timeSpan * scale
        start = -0.1 * span if self.triggeredView else -span
        axes = self.axes
        axes.set_xlim(start, start + span)
        axes.xaxis.set_major_locator(MultipleLocator(span / 10))
        axes.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        axes.set_xlabel(f"Time from trigger ({unit})" if self.triggeredView else f"Time from now ({unit})")
        # the full input range fills the plot, with a little room to see a trace sitting on the limit
        axes.set_ylim(-1.06 * self.voltageRange, 1.06 * self.voltageRange)
        axes.yaxis.set_major_locator(MultipleLocator(self.voltageRange / 4))
        axes.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        axes.set_ylabel("Differential input (V)" if self.differential else "Analog input (V)")
        for sign, line in zip((-1, 1), self.rangeLines): line.set_ydata([sign * self.voltageRange] * 2)
        self.triggerTime.set_visible(self.trigger != "off" and self.triggeredView)
        self.spanLabel.setText(f"{self._timeText(self.timeSpan)} · {self._timeText(self.timeSpan / 10)}/div")
        self.figure.tight_layout(pad=0.6)
        self.newFrame = True

    # =====================================================================
    def _onMessage(self, message):
        import base64
        kind = message.get("kind")
        if kind == "status":
            self._setStatus(message.get("text", ""), message.get("level", 0))
        elif kind == "frame":
            if not self.paused:
                times = np.frombuffer(base64.b64decode(message["times"]), dtype="<f4")
                values = [np.frombuffer(base64.b64decode(text), dtype="<f4") for text in message.get("values", [])]
                self.frame = dict(message, times=times, values=values)
                self.newFrame = True
                if message.get("status") is not None: self._setStatus(message["status"], message.get("statusLevel", 0))

    # =====================================================================
    def _setStatus(self, text, level=0):
        color = {1: self.WARNING, 2: self.ERROR}.get(int(level), self.MUTED)
        self.status.setStyleSheet(f"color: {color};")
        self.status.setText(text)

    # =====================================================================
    def _draw(self):
        """Draw the newest frame, if there is one since the last draw"""
        if not self.newFrame: return
        self.newFrame = False
        self.emptyText.set_visible(not self.channels)
        frame = self.frame if self.channels else None
        if not self.channels: self.readout.setText("")
        if frame is not None:
            triggered = bool(frame.get("triggered"))
            if triggered != self.triggeredView: self._updateAxes(triggered)
            scale, unit = self._xScale()
            frameChannels = frame.get("channels") or self.channels
            for channel, line in self.lines.items():
                index = frameChannels.index(channel) if channel in frameChannels and channel in self.channels else None
                values = frame["values"][index] if index is not None and index < len(frame["values"]) else []
                line.set_data(frame["times"] * scale if len(values) else [], values)
            self._showReadout(frameChannels, frame.get("stats") or [], frame.get("scanRate"))
        else:
            for line in self.lines.values(): line.set_data([], [])
        self.canvas.draw_idle()

    # =====================================================================
    def _showReadout(self, frameChannels, stats, scanRate):
        """Each shown channel's measurements over the frame, with a warning when it reaches the input range"""
        rows = []
        for index, channel in enumerate(frameChannels):
            if channel not in self.channels or index >= len(stats) or not stats[index]: continue
            stat = stats[index]
            fields = [("min", self._volts(stat.get("min"))), ("max", self._volts(stat.get("max"))), ("mean", self._volts(stat.get("mean"))),
                      ("p-p", self._volts(stat.get("peakToPeak"), False)), ("SD", self._volts(stat.get("sd"), False))]
            row = f"<span style='color:{self._color(channel)}'>●</span> <b>{html.escape(self._name(channel))}</b>" + "".join(
                f"&nbsp;&nbsp;&nbsp;<span style='color:{self.MUTED}'>{name}</span> {value.replace(' ', '&nbsp;')}" for name, value in fields)
            if stat.get("clipped"): row += f"&nbsp;&nbsp;&nbsp;<span style='color:{self.ERROR}'><b>clipping at ±{self.voltageRange:g} V</b></span>"
            rows.append(row)
        self.readout.setText("<br>".join(rows))

    # =====================================================================
    def closeEvent(self, event):
        self.timer.stop()
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.sync()
        super().closeEvent(event)
        QApplication.instance().quit()


# =====================================================================
def _runOscilloscopeWindow(configText):
    """The window's process (pglTraitsDialogStandalone --oscilloscope): show frames from the kernel until the window or the kernel closes it"""
    import os
    from .pglDialog import _pglDesktopApp
    desktopApp = _pglDesktopApp.current()
    if desktopApp is not None: desktopApp.prepare()
    app = QApplication.instance() or QApplication(sys.argv)
    if desktopApp is not None: desktopApp.apply(app, secondary=True)
    window = _pglOscilloscopeDialog(json.loads(configText))
    window.show()
    window.raise_()
    window.activateWindow()
    app.exec()
    # the thread reading the kernel's frames may still be waiting on stdin: exit without joining it
    sys.stdout.flush()
    os._exit(0)
