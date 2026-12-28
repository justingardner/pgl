################################################################
#   filename: pglPresentationLog.py
#    purpose: Low-overhead in-memory capture of flush results.
#             Packing, analysis, and saving happen after capture.
#         by: JLG
#       date: Oct 25, 2026
################################################################

#############
# Imports
#############
import math
import numpy as np


class pglPresentationLog:
    """Preallocated storage for existing renderer flush results.

    Host timestamps are assumed to use the getSecs() clock in seconds.
    Missing result fields become NaN; renderer sentinel values are preserved.
    commandIndices contains -1 when command recording was not active.

    A flush's reply carries its frame number and the time the system intended
    to show it (presentationTarget), so drawablePresented starts as that target.
    The frame's measured presentation time arrives with a later reply; those
    times are collected with addMeasured() as they arrive, and resolveMeasured()
    (called when the recording stops) puts them in presentationMeasured and
    drawablePresented. presentationMeasured stays NaN for a frame whose measured
    time never arrived, and is 0 for a frame macOS did not show.
    """

    fieldNames = (
        "drawablePresented",
        "processedTime",
        "drawableAcquired",
        "success",
        "commandCode",
        "frameNumber",
        "presentationTarget",
        "presentationMeasured",
    )

    def __init__(self, estimatedDuration, frameRate):
        """Allocate using estimated duration in seconds and display frame rate."""
        if isinstance(estimatedDuration, (bool, np.bool_)): raise ValueError("estimatedDuration must be a positive number of seconds.")
        if isinstance(frameRate, (bool, np.bool_)): raise ValueError("frameRate must be a positive number.")

        estimatedDuration = float(estimatedDuration)
        frameRate = float(frameRate)

        if not math.isfinite(estimatedDuration) or estimatedDuration <= 0: raise ValueError("estimatedDuration must be finite and positive.")
        if not math.isfinite(frameRate) or frameRate <= 0: raise ValueError("frameRate must be finite and positive.")

        estimatedFrames = estimatedDuration * frameRate
        if not math.isfinite(estimatedFrames): raise ValueError("Estimated frame capacity is too large.")

        self.estimatedDuration = estimatedDuration
        self.frameRate = frameRate
        self.capacity = max(1, math.ceil(estimatedFrames))
        self.count = 0
        self.growthCount = 0

        # Only populated rows are exported; every appended row is assigned.
        self._values = np.empty((self.capacity, len(self.fieldNames)), dtype=np.float64)
        self._commandIndices = np.empty(self.capacity, dtype=np.int64)

        # measured presentation times as they arrive: (frame number, time) pairs
        self._measuredFrames = np.empty(self.capacity, dtype=np.int64)
        self._measuredTimes = np.empty(self.capacity, dtype=np.float64)
        self.measuredCount = 0
        self.measuredResolved = False

    def append(self, commandResults, commandIndex=-1):
        """Retain one flush result without socket operations or clock calls."""
        if self.count >= self.capacity:
            # Count growth rather than printing during presentation.
            capacity = self.capacity * 2
            values = np.empty((capacity, len(self.fieldNames)), dtype=np.float64)
            commandIndices = np.empty(capacity, dtype=np.int64)

            values[:self.count] = self._values[:self.count]
            commandIndices[:self.count] = self._commandIndices[:self.count]

            self._values = values
            self._commandIndices = commandIndices
            self.capacity = capacity
            self.growthCount += 1

        row = self._values[self.count]
        if commandResults is None:
            row.fill(np.nan)
        else:
            for index, name in enumerate(self.fieldNames):
                value = commandResults.get(name)
                row[index] = np.nan if value is None else value

        self._commandIndices[self.count] = commandIndex
        self.count += 1

    # ================================================================
    def addMeasured(self, frameNumbers, times):
        """Keep measured presentation times (frame number, time) as they arrive from mglMetal."""
        n = len(frameNumbers)
        if not n: return
        if self.measuredCount + n > len(self._measuredFrames):
            capacity = max(2 * len(self._measuredFrames), self.measuredCount + n)
            frames, values = np.empty(capacity, dtype=np.int64), np.empty(capacity, dtype=np.float64)
            frames[:self.measuredCount], values[:self.measuredCount] = self._measuredFrames[:self.measuredCount], self._measuredTimes[:self.measuredCount]
            self._measuredFrames, self._measuredTimes = frames, values
        self._measuredFrames[self.measuredCount:self.measuredCount + n] = frameNumbers
        self._measuredTimes[self.measuredCount:self.measuredCount + n] = times
        self.measuredCount += n

    # ================================================================
    def getMeasured(self, frameNumbers):
        """Measured presentation time of each frame number (NaN if it has not arrived, 0 if not shown)."""
        frameNumbers = np.atleast_1d(np.asarray(frameNumbers, dtype=np.int64))
        times = np.full(frameNumbers.shape, np.nan)
        if not self.measuredCount: return times
        frames = self._measuredFrames[:self.measuredCount]
        order = np.argsort(frames, kind="stable")
        sortedFrames = frames[order]
        # the latest report of a frame wins
        positions = np.clip(np.searchsorted(sortedFrames, frameNumbers, side="right") - 1, 0, len(sortedFrames) - 1)
        found = (sortedFrames[positions] == frameNumbers) & (frameNumbers > 0)
        times[found] = self._measuredTimes[:self.measuredCount][order][positions[found]]
        return times

    # ================================================================
    def missingMeasured(self):
        """Frame numbers of logged flushes whose measured presentation time has not arrived."""
        frames = self._values[:self.count, self.fieldNames.index("frameNumber")]
        frames = frames[np.isfinite(frames) & (frames > 0)].astype(np.int64)
        return frames[np.isnan(self.getMeasured(frames))]

    # ================================================================
    def resolveMeasured(self):
        """Put the measured presentation times in presentationMeasured and drawablePresented.

        drawablePresented becomes the measured time where it arrived (0 for a frame
        macOS did not show), and stays the target where it did not.
        """
        frameColumn, measuredColumn = self.fieldNames.index("frameNumber"), self.fieldNames.index("presentationMeasured")
        presentedColumn = self.fieldNames.index("drawablePresented")
        frames = self._values[:self.count, frameColumn]
        usable = np.isfinite(frames) & (frames > 0)
        measured = np.full(self.count, np.nan)
        measured[usable] = self.getMeasured(frames[usable].astype(np.int64))
        self._values[:self.count, measuredColumn] = measured
        known = np.isfinite(measured)
        self._values[:self.count, presentedColumn][known] = measured[known]
        self.measuredResolved = True

    # ================================================================
    @staticmethod
    def lateBy(predicted, measured, frameRate):
        """How much later than planned each frame was shown (seconds): an array, one per frame.

        A frame is late when the measured interval from the previous shown frame exceeds
        the predicted interval between the same two frames by more than half the minimum
        frame time (1 / frameRate), as summarizeTiming counts lateFrames. Gaps that were
        planned (a task that draws only when something changes) are not late. 0 for a frame
        on time, NaN for one with no measured time (not shown, or none arrived) and for the
        first shown frame.
        """
        predicted = np.asarray(predicted, dtype=np.float64)
        measured = np.asarray(measured, dtype=np.float64)
        late = np.full(len(measured), np.nan)
        shown = np.flatnonzero(np.isfinite(predicted) & (predicted > 0) & np.isfinite(measured) & (measured > 0))
        if len(shown) < 2 or not frameRate: return late
        excess = np.diff(measured[shown]) - np.diff(predicted[shown])
        late[shown[1:]] = np.where(excess > 0.5 / float(frameRate), excess, 0.0)
        return late

    # ================================================================
    @staticmethod
    def summarizeTiming(predicted, measured, frameRate, consecutive=True):
        """How the run's frames were shown, and how measured times compare with predicted ones.

        Frame drops come only from what macOS measured, reported as two counts:
          - notShown: frames macOS reports as never shown (measured time 0), because a
            newer frame replaced them before the display refreshed
          - lateFrames: frames shown later than macOS planned, so the previous frame stayed
            on screen too long. Each measured interval between consecutive shown frames is
            compared with the predicted interval between the same frames; a frame is late
            when it exceeds it by more than half the minimum frame time (1 / frameRate).
            Comparing intervals, not times, ignores the constant latency between predicted
            and measured times (one refresh full screen), and ignores frame-rate changes that
            macOS planned (a 16.7 ms interval after an 8.3 ms one on a variable-rate display
            is not late if it was predicted).
        The measured frame intervals (min, median, max) show any change in frame rate.

        Args:
            predicted: predicted presentation time of each frame (presentationTarget), seconds
            measured: measured presentation time of each frame (NaN if it never arrived, 0 if not shown)
            frameRate: the display's highest frame rate, whose frame time sets the tolerance
            consecutive: True when the frames are consecutive flushes, so their intervals can
                be compared; False (e.g. only trial and segment starts) skips lateFrames

        Returns:
            dict: counts of frames (measured, notShown, missing), lateFrames, lateMaxSeconds
                (the most a frame was late, None if none was) and the measured frame
                intervals (None without consecutive flushes), and the error measured minus
                predicted (min, max, mean, median, SD in seconds).
        """
        predicted = np.asarray(predicted, dtype=np.float64)
        measured = np.asarray(measured, dtype=np.float64)
        usable = np.isfinite(predicted) & (predicted > 0)
        shown = usable & np.isfinite(measured) & (measured > 0)
        errors = measured[shown] - predicted[shown]
        frameTime = 1.0 / float(frameRate) if frameRate else None
        def stat(function, values): return float(function(values)) if len(values) else None
        # late frames: measured interval longer than the predicted interval between the same frames
        lateFrames, lateMax, intervals = None, None, np.array([])
        if consecutive and frameTime:
            intervals = np.diff(measured[shown])
            late = pglPresentationLog.lateBy(predicted, measured, frameRate)
            lateFrames = int(np.sum(late > 0))
            lateMax = float(np.max(late[late > 0])) if lateFrames else None
        return {
            "frames": int(np.sum(usable)),
            "measured": int(np.sum(shown)),
            "notShown": int(np.sum(usable & (measured == 0))),
            "missing": int(np.sum(usable & ~np.isfinite(measured))),
            "lateFrames": lateFrames,
            "lateMaxSeconds": lateMax,
            "frameIntervalMinSeconds": stat(np.min, intervals),
            "frameIntervalMedianSeconds": stat(np.median, intervals),
            "frameIntervalMaxSeconds": stat(np.max, intervals),
            "errorMinSeconds": stat(np.min, errors),
            "errorMaxSeconds": stat(np.max, errors),
            "errorMeanSeconds": stat(np.mean, errors),
            "errorMedianSeconds": stat(np.median, errors),
            "errorSDSeconds": float(np.std(errors, ddof=1)) if len(errors) > 1 else None,
            "frameTimeSeconds": frameTime,
        }

    # ================================================================
    @staticmethod
    def describeTiming(summary):
        """One line describing a summarizeTiming() result, for messages."""
        if not summary or not summary.get("frames"): return "no presented frames"
        text = f"{summary['measured']} of {summary['frames']} frames measured"
        if summary.get("missing"): text += f", {summary['missing']} without a measured time"
        text += f"; frames never shown: {summary['notShown']}"
        if summary.get("lateFrames") is not None: text += f"; frames later than planned: {summary['lateFrames']}"
        if summary.get("frameIntervalMedianSeconds") is not None:
            text += (f"; frame interval: median {summary['frameIntervalMedianSeconds'] * 1000:.3f} ms, "
                     f"min {summary['frameIntervalMinSeconds'] * 1000:.3f} ms, max {summary['frameIntervalMaxSeconds'] * 1000:.3f} ms")
        if summary.get("errorMinSeconds") is not None:
            sd = summary["errorSDSeconds"]
            text += (f"; measured minus predicted: median {summary['errorMedianSeconds'] * 1000:+.3f} ms, min {summary['errorMinSeconds'] * 1000:+.3f} ms, "
                     f"max {summary['errorMaxSeconds'] * 1000:+.3f} ms" + (f", SD {sd * 1000:.3f} ms" if sd is not None else ""))
        return text

    # ================================================================
    def getData(self):
        """Return populated arrays detached from the recording buffers."""
        data = {
            name: self._values[:self.count, index].copy()
            for index, name in enumerate(self.fieldNames)
        }
        data.update({
            "commandIndices": self._commandIndices[:self.count].copy(),
            "count": self.count,
            "capacity": self.capacity,
            "growthCount": self.growthCount,
            "estimatedDuration": self.estimatedDuration,
            "allocationFrameRate": self.frameRate,
            "timestampUnits": "seconds",
            "clockBasis": "assumedSameAsGetSecs",
            # measured: drawablePresented holds the measured presentation time where it arrived
            "drawablePresentedSource": "measuredWhereAvailableElseTarget" if self.measuredResolved else "target",
        })
        if self.measuredResolved:
            data["presentationTiming"] = self.summarizeTiming(data["presentationTarget"], data["presentationMeasured"], self.frameRate)
        return data