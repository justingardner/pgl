################################################################
#   filename: pglActionsEye.py
#    purpose: actions on the eye tracking of a session's runs (session.eye)
#         by: JLG
#       date: Dec 30, 2026
################################################################
import numpy as np
import pandas as pd
from traitlets import Bool, Enum, Float, Int, List, Unicode
from .pglMessages import pglMessages
from .pglPipeline import pglAction, pglActionCollection
from .pglSession import pglSession

class pglActionsEye(pglActionCollection):
    """Actions on the eye tracking of a session's runs (session.eye)."""

    # the color the viewers draw its actions in (orange; pglActionCollection.color)
    color = "#c4743a"

    # for printing
    _actionHeader_events = "Eye-movement events"

    #+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+
    # eyeREMoDNaV
    #+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+
    class eyeREMoDNaV(pglAction):
        """Mark eye-movement events in each run's gaze with REMoDNaV, saved as a product that session.eye then uses for events.

        REMoDNaV (Dar, Wagner & Hanke, 2021; pglREMoDNaV) finds saccades with adaptive velocity thresholds, and marks fixations,
        smooth pursuit and post-saccadic oscillations (high and low velocity) between them. It is run on one eye's gaze (eye:
        "auto" the one recorded, or the one less often lost; "left", "right", or "average" of both) put on a regular grid of
        times. REMoDNaV marks no blinks (lost samples are left out); the tracker's blinks are added (includeTrackerBlinks).

        The product (outputName, default "eyeEvents"; kind eyeEvents) holds each run's events in PGL's form (run{NN}_events.tsv,
        pglEyeEvents.COLUMNS: times on the experiment's clock, positions in degrees) and REMoDNaV's own output (run{NN}_remodnav.tsv).
        session.eye.getEvents then uses the newest such product covering a run (source="tracker" still gives the tracker's).
        Running again with the same outputName replaces the earlier product; history keeps the earlier version.

        The settings are REMoDNaV's, with its defaults (durations in seconds, velocities in degrees per second).

        Usage:
            session.configure(pglActionsEye.eyeREMoDNaV)
            session = session.run()
            session.eye.getEvents(0, "saccade")
        """
        EXTERNAL_TOOLS = ("remodnav",)

        runIndices = List(Int(min=0), default_value=None, allow_none=True, textList=True, patternHint="blank: every run with eye tracking", help="Zero-based runs to mark; None marks every run with eye tracking.")
        eye = Enum(["auto", "left", "right", "average"], default_value="auto", help="The eye whose gaze is classified: auto (the one recorded, or with both, the one less often lost), left, right, or the average of both.")
        includeTrackerBlinks = Bool(True, help="Add the tracker's blinks (REMoDNaV marks none) to the events.")
        noiseFactor = Float(5.0, min=0.1, help="REMoDNaV noise_factor: the adaptive saccade velocity threshold, in median absolute deviations of the velocity above its median.")
        startVelocityThreshold = Float(300.0, min=1.0, help="REMoDNaV velthresh_startvelocity: the velocity threshold (deg/s) its adaptive search starts from.")
        pursuitVelocityThreshold = Float(2.0, min=0.0, help="REMoDNaV pursuit_velthresh: drift faster than this (deg/s, after low-pass filtering) is smooth pursuit, slower is fixation.")
        lowpassCutoffFrequency = Float(4.0, min=0.1, help="REMoDNaV lowpass_cutoff_freq: low-pass filter (Hz) used to tell pursuit from fixation.")
        minSaccadeDuration = Float(0.01, min=0.0, help="REMoDNaV min_saccade_duration (s).")
        minIntersaccadeDuration = Float(0.04, min=0.0, help="REMoDNaV min_intersaccade_duration (s): shortest interval between saccades searched for further saccades.")
        maxPSODuration = Float(0.04, min=0.0, help="REMoDNaV max_pso_duration (s): longest post-saccadic oscillation.")
        minFixationDuration = Float(0.04, min=0.0, help="REMoDNaV min_fixation_duration (s).")
        minPursuitDuration = Float(0.04, min=0.0, help="REMoDNaV min_pursuit_duration (s).")
        minBlinkDuration = Float(0.02, min=0.0, help="REMoDNaV min_blink_duration (s): lost-signal gaps at least this long are widened by dilateNaN.")
        dilateNaN = Float(0.01, min=0.0, help="REMoDNaV dilate_nan (s): how far each long gap is widened on both sides.")
        medianFilterLength = Float(0.05, min=0.0, help="REMoDNaV median_filter_length (s).")
        savgolLength = Float(0.019, min=0.0, help="REMoDNaV savgol_length (s): Savitzky-Golay filter used to compute velocity.")
        maxVelocity = Float(1000.0, min=1.0, help="REMoDNaV max_vel (deg/s): faster velocities are artifacts, replaced by the previous one.")
        outputName = Unicode("eyeEvents", help="Name of the eye-events product.")
        outputLabel = Unicode("Eye events (REMoDNaV)", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"

        ################################################################
        # Configure: only the choices; the runs are read when it runs
        ################################################################
        def configure(self, *, session=None, **kwargs):
            self.configureTraits(**kwargs)
            self._validateOptions()
            super().configure(session=session)

        # ==============================================================
        def _validateOptions(self):
            """Validate again at execution because traits can be edited later."""
            if self.runIndices is not None:
                if not self.runIndices: raise ValueError("runIndices must not be empty; use None for every run with eye tracking.")
                if len(set(self.runIndices)) != len(self.runIndices): raise ValueError("runIndices must not contain duplicates.")
            if not self.outputName.strip() or any(character in self.outputName for character in ("\x00", "\n", "\r", "/")):
                raise ValueError("outputName must be nonblank and contain no slashes, NULs, or newlines.")

        # ==============================================================
        def _settings(self):
            """REMoDNaV's settings from the traits: (classifier, preprocessing), as pglREMoDNaV.classify takes them."""
            classifier = {"noise_factor": self.noiseFactor, "velthresh_startvelocity": self.startVelocityThreshold, "pursuit_velthresh": self.pursuitVelocityThreshold,
                          "lowpass_cutoff_freq": self.lowpassCutoffFrequency, "min_saccade_duration": self.minSaccadeDuration, "min_intersaccade_duration": self.minIntersaccadeDuration,
                          "max_pso_duration": self.maxPSODuration, "min_fixation_duration": self.minFixationDuration, "min_pursuit_duration": self.minPursuitDuration}
            preprocessing = {"min_blink_duration": self.minBlinkDuration, "dilate_nan": self.dilateNaN, "median_filter_length": self.medianFilterLength,
                             "savgol_length": self.savgolLength, "max_vel": self.maxVelocity}
            return classifier, preprocessing

        ################################################################
        # REMoDNaV's events in PGL's form
        ################################################################
        @staticmethod
        def standardEvents(remodnavFile, recording, grid, x, y, eye, runIndex):
            """REMoDNaV's events (its .tsv, onsets on the tracker's clock) as PGL's event table (pglEyeEvents.table): types, times
            on the experiment's clock (recording.toGetSecs), and each event's mean position (and pupil, for one eye) from the gaze."""
            from .pglEyeTracker import pglEyeEvents

            table = pd.read_csv(remodnavFile, sep="\t")
            starts, ends = table["onset"].to_numpy(dtype=float), (table["onset"] + table["duration"]).to_numpy(dtype=float)
            pupil = recording.samples[f"pupil{eye.capitalize()}"].to_numpy(dtype=float) if eye in recording.eyes else None
            sampleTimes = recording.samples["trackerTime"].to_numpy(dtype=float)
            means = []
            for start, end in zip(starts, ends):
                first, last = np.searchsorted(grid, start - 1e-9), np.searchsorted(grid, end + 1e-9)
                inside = slice(first, max(last, first + 1))
                meanPupil = np.nan
                if pupil is not None:
                    span = slice(np.searchsorted(sampleTimes, start - 1e-9), max(np.searchsorted(sampleTimes, end + 1e-9), np.searchsorted(sampleTimes, start - 1e-9) + 1))
                    if np.isfinite(pupil[span]).any(): meanPupil = float(np.nanmean(pupil[span]))
                meanX = float(np.nanmean(x[inside])) if np.isfinite(x[inside]).any() else np.nan
                meanY = float(np.nanmean(y[inside])) if np.isfinite(y[inside]).any() else np.nan
                means.append((meanX, meanY, meanPupil))
            means = np.array(means, dtype=float).reshape(-1, 3)
            return pglEyeEvents.table({
                "runIndex": runIndex, "type": [pglEyeEvents.typeOf("REMoDNaV", label) for label in table["label"]], "label": table["label"], "detector": "REMoDNaV", "eye": eye,
                "getSecs": recording.toGetSecs(starts), "endSecs": recording.toGetSecs(ends), "duration": table["duration"],
                "startX": table["start_x"], "startY": table["start_y"], "endX": table["end_x"], "endY": table["end_y"], "amplitude": table["amp"],
                "peakVelocity": table["peak_vel"], "meanVelocity": table["avg_vel"], "medianVelocity": table["med_vel"],
                "meanX": means[:, 0], "meanY": means[:, 1], "meanPupil": means[:, 2], "withBlink": False})

        ################################################################
        # Mark each run's events, then attach them and register the product
        ################################################################
        def _run(self, session: pglSession) -> pglSession:
            import shutil
            from importlib import metadata

            from .pglEyeTracker import pglEye, pglEyeEvents
            from .pglExternalTools import pglExternalTool, pglREMoDNaV
            from .pglPipeline import pglActionStatus

            self._validateOptions()
            if not isinstance(session, pglSession): raise TypeError("eyeREMoDNaV requires a pglSession.")
            eyeData = session.eye
            if eyeData is None: raise ValueError(f"No run of this session has eye tracking (a run keeps its tracker's recording as one of {', '.join(session.runs[0]._eyeTrackerFiles) if session.runs else 'its files'}).")
            withEye = eyeData.getRuns()
            indices = withEye if self.runIndices is None else list(self.runIndices)
            missing = [index for index in indices if index not in withEye]
            if missing: raise ValueError(f"Runs {missing} have no eye tracking. Runs with eye tracking: {withEye}.")
            try:
                version = metadata.version("remodnav")
            except metadata.PackageNotFoundError:
                raise RuntimeError("REMoDNaV is not installed in this Python. Install it with pglREMoDNaV().install(), then check it with pglREMoDNaV.validate().") from None
            classifier, preprocessing = self._settings()
            tool = pglREMoDNaV()

            # made for this session before it is saved: in its working folder in the cache (pglSession._workingFolder)
            workspace = session._workingFolder("eyeEvents")
            records, paths = [], []
            try:
                for position, runIndex in enumerate(indices):
                    pglMessages.message(f"REMoDNaV {position + 1}/{len(indices)}: run {runIndex}")
                    recording = eyeData.getRecording(runIndex)
                    rate = recording.info.get("sampleRate")
                    if not rate: raise ValueError(f"Run {runIndex}: its sample rate is not known, so REMoDNaV cannot be run on it.")
                    grid, x, y, eye = recording.regularGaze(None if self.eye == "auto" else self.eye)
                    remodnavFile = workspace / f"run{runIndex:02d}_remodnav.tsv"
                    if tool.classify(x, y, rate, timeOffset=float(grid[0]), classifier=classifier, preprocessing=preprocessing, outputFile=remodnavFile) is None:
                        raise RuntimeError(f"Run {runIndex}: REMoDNaV failed (see the warning above).")
                    events = self.standardEvents(remodnavFile, recording, grid, x, y, eye, runIndex)
                    blinks = 0
                    if self.includeTrackerBlinks:
                        trackerBlinks = recording.events[(recording.events["type"] == "blink") & ((recording.events["eye"] == eye) | (eye == "average"))].copy()
                        trackerBlinks["runIndex"] = runIndex
                        blinks = len(trackerBlinks)
                        if blinks: events = pglEyeEvents.table(pd.concat([events, trackerBlinks], ignore_index=True))
                    eventsFile = workspace / f"run{runIndex:02d}_events.tsv"
                    events.to_csv(eventsFile, sep="\t", index=False)
                    counts = {kind: int(count) for kind, count in events["type"].value_counts().items()}
                    lost = float(np.mean(~np.isfinite(x)))
                    records.append({"runIndex": runIndex, "eye": eye, "sampleRate": float(rate), "nSamples": int(len(grid)), "lostFraction": lost, "tracker": recording.info.get("tracker"),
                                    "trackerBlinks": blinks, "counts": counts, "eventsRole": f"run{runIndex:02d}_events.tsv", "remodnavRole": f"run{runIndex:02d}_remodnav.tsv"})
                    paths += [(f"run{runIndex:02d}_events.tsv", eventsFile, runIndex), (f"run{runIndex:02d}_remodnav.tsv", remodnavFile, runIndex)]
                    pglMessages.message(f"Run {runIndex} ({eye} eye, {rate:g} Hz, {lost * 100:.0f}% lost): " + ", ".join(f"{count:,} {kind}" for kind, count in counts.items()))

                # attach the files, keeping extensions at the end of versioned names
                files = {}
                for role, path, runIndex in paths:
                    baseName = f"{self.outputName}_{role[:-4]}"
                    attachmentName, suffix = f"{baseName}.tsv", 2
                    while attachmentName in session.derivedFiles:
                        attachmentName, suffix = f"{baseName}_v{suffix}.tsv", suffix + 1
                    identity = pglExternalTool._fileIdentity(path)
                    session.addDerivedFile(attachmentName, path, runIndex=runIndex, mediaType="text/tab-separated-values")
                    if any(session.derivedFiles[attachmentName][key] != identity[key] for key in ("sha256", "size_bytes")): raise ValueError("An eye-events file changed while it was attached.")
                    files[role] = attachmentName
            except BaseException:
                shutil.rmtree(workspace, ignore_errors=True)
                raise

            # running again with the same name replaces the earlier product
            previous = next((record["productID"] for entry in reversed(session.actionHistory) if entry.actionStatus == pglActionStatus.SUCCESS for record in entry.actionProducts
                             if record.get("name") == self.outputName and record.get("kind") == pglEye.PRODUCT_KIND and record.get("recordStatus") == "committed"), None)
            self.registerProduct(self.outputName, pglEye.PRODUCT_KIND, session=session, files=files, supersedesProductID=previous, label=self.outputLabel, metadata={
                "schemaVersion": 1, "operation": "eyeEvents", "detector": "REMoDNaV", "detectorVersion": version, "settings": {"classifier": classifier, "preprocessing": preprocessing},
                "eyeChoice": self.eye, "includeTrackerBlinks": self.includeTrackerBlinks, "nRuns": len(records), "runs": records,
                "description": "Eye-movement events (fixations, saccades, smooth pursuit, post-saccadic oscillations) marked by REMoDNaV in each run's gaze, with the tracker's blinks."})
            return session

        ################################################################
        # Show a run's events
        ################################################################
        @classmethod
        def displayProduct(cls, product, *, run=None, cacheDirectory=None):
            """Show a run's standard eye-movement plots from this product (run: its index; default the first): amplitudes, directions,
            fixation durations, the main sequence and saccade durations (pglEye.summaryFigure)."""
            import matplotlib.pyplot as plt

            records = product.metadata.get("runs") or []
            if not records: return pglMessages.warning("This eye-events product has no runs.", level=1)
            record = next((item for item in records if item["runIndex"] == run), records[0])
            try:
                session = product._requireOwner()
            except RuntimeError as error:
                return pglMessages.warning(str(error), level=1)
            if session.eye is None: return pglMessages.warning("The session of this product has no eye tracking.", level=1)
            pglMessages.print(f"Run {record['runIndex']}: {record['eye']} eye at {record['sampleRate']:g} Hz: " + ", ".join(f"{count:,} {kind}" for kind, count in record["counts"].items()))
            session.eye.summaryFigure(record["runIndex"], source=product.productID)
            plt.show()
            return None
