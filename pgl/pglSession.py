################################################################
#   filename: pglSession.py
#    purpose: Classes which abstracts runs and sessions,
#             providing methods for accessing, loading and saving
#             behavioral, MRI, MEG, eyetracking and other data
#         by: JLG
#       date: Sept 12, 2026
################################################################

##############
# Imports
##############
import numpy as np
from .pglExperiment import pglExperimentData, pglExperimentBase, pglExperimentSettings, pglTaskBase, pglEventTrial
from traitlets import HasTraits, Float, Int, Any, List, Tuple, TraitError, Unicode, Dict, default, link, Bool, TraitType, Instance, observe
from traitlets import validate
from fsspec import AbstractFileSystem
from .pglSettings import pglSettings, pglSettingsManager, pglTraitSettings
from .pglPipeline import pglActionable
from .pglMessages import pglMessages, pglHelp
from types import SimpleNamespace
import pandas as pd
from .pglExperiment import pglTask
try:
    import mne
except ImportError:
    mne = None
from .pglStorage import pglStorage
from pathlib import Path
from .pglData import pglEpochsDataMatrix
import posixpath
import shutil
import matplotlib.pyplot as plt
from traitlets import observe
from .pglLazyLoad import pglLazyLoad, pglFsspecBacking
from .pglMRI import pglMRI

##################################
# pglRun
##################################
class pglRun(pglLazyLoad, pglExperimentBase, pglHelp):
    """One behavioral run: its experiment settings, events, and tasks.

    Help order: Information, Tasks, Volumes, Recording, Save

    Get a run from a session, for example run = session.runs[0].
    """


    filesystem = Instance(AbstractFileSystem, allow_none=True, help="Filesystem for serialization").tag(serialize=False)
    fullDataPath = Unicode(allow_none=True, default_value="", help="Full path to data", visible=False)
    filesystemPrefix = Unicode(allow_none=True, default_value="", help="Filesystem protocol prefix", visible=False)

    experimentSettings = Instance(pglExperimentSettings, allow_none=True, default_value=None, help="Experiment settings").tag(lazyload=True)
    settings = Instance(pglSettings, allow_none=True, default_value=None, help="Settings used for this run").tag(lazyload=True, loader="_loadSettings")
    data = Instance(pglExperimentData, allow_none=True, default_value=None, help="Experiment data").tag(lazyload=True)
    tasks = List(Instance(pglTaskBase), allow_none=True, default_value=None, help="Tasks from experiment").tag(lazyload=True, loader="_loadTasks")

    _taskCache = Dict(default_value={}, help="Tasks loaded individually by index").tag(serialize=False)

    @property
    def _tasks(self):
        """Nonloading compatibility access for pglExperimentBase.load()."""
        return self._trait_values.get("tasks")

    @_tasks.setter
    def _tasks(self, value):
        self.tasks = value

    @observe("tasks")
    def _tasksChanged(self, change):
        # The resolved list already contains the cached task objects.
        # Once a list is assigned, it becomes the authoritative collection.
        self._taskCache = {}
        
    def getTask(self, taskName='', taskID=None):
        '''
        Tasks #3: Return the named task, or by default the task with the most trials.

        If taskName is not set, get the task that has the largest number of trials run, preferring
        tasks in which settings.nTrials has been set (i.e. that have been set to run nTrials and have completed those trials)

        taskName is one of the names getTaskNames lists, or a task's own name (settings.taskName).

        Example:
            task = session.runs[0].getTask()   # the task with the most trials
        '''
        if taskName == '':
            hasNTrialsSet = False
            task = None

            # for each task 
            for t in self.tasks:
                # for the first task, select it
                if task is None:
                    task = t
                    hasNTrialsSet = t.settings.nTrials != np.inf
                    continue
                # if all the previous tasks have not had infinite trails set
                if not hasNTrialsSet:
                    # then either the task has more trials than the last one, or it has a finite number of trials set
                    if t.settings.nTrials != np.inf or t.data.nTrials > task.data.nTrials:
                        task = t
                        hasNTrialsSet = t.settings.nTrials != np.inf
                # only tasks that have nTrials set and have larger number of trials
                elif t.settings.nTrials != np.inf and t.data.nTrials > task.data.nTrials:
                    task = t
        else:
            # named task asked for, so try to find it 
            # by the name getTaskNames lists (the experiment's), or the task's own (settings.taskName)
            savedNames = list(getattr(self.experimentSettings, "tasks", None) or [])
            def names(iTask, t):
                return {savedNames[iTask] if iTask < len(savedNames) else None, getattr(getattr(t, "settings", None), "taskName", None), getattr(t, "taskName", None)}
            matchingTasks = [(iTask, t) for iTask, t in enumerate(self.tasks) if taskName in names(iTask, t)]

            # no match
            if not matchingTasks:
                pglMessages.warning(f"No task matches taskName '{taskName}'")
                return None

            #single match just return it
            if len(matchingTasks) == 1:
                task = matchingTasks[0][1]
                
            # muultiple matches, see if taskID is se
            elif taskID is None:
                pglMessages.warning(f"Multiple tasks match taskName '{taskName}'; specify taskID")
                return None
            else:
                task = next((t for iTask, t in matchingTasks if iTask == taskID), None)
                if task is None:
                    pglMessages.warning(f"No task matches taskName '{taskName}' and taskID {taskID}")
                    return None
        return task

    def getTaskAt(self, taskIndex):
        """Tasks: Load one task without resolving the full tasks field.

        Example:
            task = session.runs[0].getTaskAt(0)
        """
        if not isinstance(taskIndex, int):
            raise TypeError(f"taskIndex must be an int, got {type(taskIndex).__name__}")

        # Inspect pending status and stored values without accessing self.tasks.
        if not self.lazyIsPending("tasks"):
            tasks = self._trait_values.get("tasks")
            if tasks is None: raise ValueError("Tasks are None and have no deferred backing")
            return tasks[taskIndex]

        experimentSettings = self.experimentSettings
        if experimentSettings is None: raise ValueError("Cannot load tasks without experiment settings")

        taskNames = experimentSettings.tasks
        if taskIndex < 0: taskIndex += len(taskNames)
        if taskIndex < 0 or taskIndex >= len(taskNames):
            raise IndexError(f"Task index {taskIndex} is outside 0 to {len(taskNames) - 1}")

        if taskIndex not in self._taskCache:
            # Use the explicitly attached task backing, not inferred source fields.
            backing = self._lazyRuntime().pending["tasks"]
            taskName = taskNames[taskIndex]
            taskDirectory = pglTaskBase.getTaskDirectoryName(taskID=taskIndex, taskName=taskName)
            taskPath = posixpath.join(backing.path, taskDirectory)

            pglMessages.message(f"Loading task {taskIndex}: {taskPath}", messageType="detailed")
            task = pglTaskBase.load(dataPath=taskPath, filesystem=backing.fs)

            if task is None:
                raise RuntimeError(f"Could not load task {taskIndex} ({taskName!r}) from {taskPath!r}")

            # The legacy task loader can return an object with missing components.
            if task.settings is None or task.state is None or task.data is None:
                raise RuntimeError(f"Task {taskIndex} has missing settings/state/data: {taskPath!r}")

            self._taskCache[taskIndex] = task

        return self._taskCache[taskIndex]

    def __init__(self, fullDataPath=None, filesystem=None, filesystemPrefix=None):
        """Initialize in memory, then attach backing only for an explicit source."""
        super().__init__()

        if fullDataPath is None:
            self.filesystem = filesystem
            self.fullDataPath = ""
            self.filesystemPrefix = filesystemPrefix or ""
            return

        self.filesystem, self.fullDataPath, self.filesystemPrefix = pglStorage.validateFilesystem(
            filesystem=filesystem,
            dataPath=fullDataPath,
            filesystemPrefix=filesystemPrefix,
        )
        if self.filesystem is None: raise ValueError(f"Could not resolve run source: {fullDataPath!r}")

        # Replace only the initialization values on this newly constructed run.
        for name in ("experimentSettings", "settings", "data"):
            backing = pglFsspecBacking(self.filesystem, posixpath.join(self.fullDataPath, f"{name}.json"))
            self.lazyBind(name, backing, replace=True)

        # Tasks are backed by a directory/bundle rather than a single JSON file.
        self.lazyBind("tasks", pglFsspecBacking(self.filesystem, self.fullDataPath), replace=True)
             
    def _loadSettings(self, backing):
        """Preserve settings restoration without refreshing machine configuration."""
        settings = pglSettings.load(filename=backing.path, filesystem=backing.fs, refresh=False)
        if settings is None: raise RuntimeError(f"Could not load run settings from {backing.path!r}")
        return settings

    def _loadTasks(self, backing):
        """Resolve all tasks using the same objects loaded individually."""
        experimentSettings = self.experimentSettings
        if experimentSettings is None: raise ValueError("Cannot load tasks without experiment settings")
        return [self.getTaskAt(index) for index in range(len(experimentSettings.tasks))]
                
    def getTaskNames(self):
        '''
        Tasks #1: Return the run's task names from its experiment settings.

        Example:
            session.runs[0].getTaskNames()
        '''
        return(", ".join(self.experimentSettings.tasks))

    # ================================================================
    def hasTask(self, taskName):
        '''
        Tasks #2: Whether one of the run's tasks (in any of its phases) is
        taskName: a name getTaskNames lists (its save name, e.g.
        barMappingTask), the task's own name (e.g. "Bar Mapping Task"), or
        its class name (e.g. pglBarTask, when this computer has the class),
        ignoring case. Reads only the run's experiment settings.

        Example:
            session.runs[0].hasTask("pglBarTask")
        '''
        return self.taskIn(taskName, getattr(self.experimentSettings, "tasks", None) or [])

    # ================================================================
    @staticmethod
    def taskIn(taskName, savedNames):
        '''
        Tasks: Whether taskName (a save name, a task's own name or its class
        name, as hasTask takes) is one of savedNames (the names a run's
        experiment settings list, as getTaskNames gives them and run
        summaries record), ignoring case. hasTask asks this of a run.

        Example:
            pglRun.taskIn("pglBarTask", ["barMappingTask"])
        '''
        from .pglStorage import pglStorage
        saved = {name.casefold() for name in savedNames or [] if isinstance(name, str)}
        names = {taskName, pglStorage.makeCamelCaseName(taskName)}
        taskClass = pglTask.getSubclasses().get(taskName)
        if taskClass is not None:
            readable = taskClass.getTaskName()
            names |= {readable, pglStorage.makeCamelCaseName(readable)}
        return any(name and name.casefold() in saved for name in names)

    # ================================================================
    def printSource(self, taskName=None):
        """
        Tasks: Print and return the code saved for one of the run's tasks (task.printSource): the main task by default.

        Args:
            taskName (str, optional): the task's name (see getTaskNames); None for the main task (getMainTask)

        Example:
            session.runs[0].printSource()
        """
        task = self._sourceTask(taskName)
        return task.printSource() if task is not None else None

    # ================================================================
    def openSource(self, taskName=None):
        """
        Tasks: Open the code saved for one of the run's tasks in an editor, at its class (task.openSource): the main task by default.

        Args:
            taskName (str, optional): the task's name (see getTaskNames); None for the main task (getMainTask)

        Example:
            session.runs[0].openSource()
        """
        task = self._sourceTask(taskName)
        return task.openSource() if task is not None else None

    # ================================================================
    def _sourceTask(self, taskName):
        '''
        The task printSource and openSource show: the one named, else the main task (None after a warning)
        '''
        task = self.getTask(taskName) if taskName else self.getMainTask()
        # (getTask has said why a named task was not found)
        if task is None and not taskName: pglMessages.warning(f"Could not choose a main task to show the code of. Pass taskName= with one of: {self.getTaskNames()}.")
        return task

    # ================================================================
    def printSettings(self, dialog=False):
        """
        Information: Print the settings saved with the run: its experiment's, PGL's, the
        display it ran on, and each task's settings and parameters.

        Fields the run was saved without (e.g. added to PGL later) hold their
        defaults; each section lists them as not saved (see
        pglSerialize.missingFields).

        Args:
            dialog (bool): show the settings in their dialogs instead, read only
                (pglDialogs.traitsDialog(readOnly=True)), one window each; task
                parameters are printed

        Example:
            session.runs[0].printSettings()
            session.runs[0].printSettings(dialog=True)
        """
        from .pglSerialize import pglSerialize
        if dialog: from .pglDialog import pglDialogs
        for heading, settings in self._settingsSections():
            if dialog and isinstance(settings, pglTraitSettings):
                pglDialogs.traitsDialog(settings, readOnly=True)
                continue
            pglMessages.printHeader(heading)
            settings.print()
            missing = sorted(pglSerialize.missingFields(settings))
            if missing: pglMessages.print(f"Not saved with the run (defaults shown): {', '.join(missing)}")

    # ================================================================
    def _settingsSections(self):
        '''
        The settings saved with the run, as [(heading, settings)]: its experiment's,
        PGL's, the display it ran on (the first of its displays), then each task's
        settings and parameters (a parameter is its pglParameter, whose values are
        outside its traits). Used by printSettings and the database viewer's
        Settings view.
        '''
        sections = []
        if isinstance(self.experimentSettings, pglTraitSettings): sections.append(("Experiment settings", self.experimentSettings))
        settings = self.settings
        if isinstance(settings, pglTraitSettings):
            sections.append((f"PGL settings: {settings.name}" if getattr(settings, "name", "") else "PGL settings", settings))
            displays = getattr(settings, "displays", None) or []
            if displays and isinstance(displays[0], pglTraitSettings): sections.append((f"Display settings: {displays[0].name}", displays[0]))
        for task in self.tasks or []:
            taskSettings = getattr(task, "settings", None)
            taskName = getattr(taskSettings, "taskName", "") or "task"
            if isinstance(taskSettings, pglTraitSettings): sections.append((f"Task settings: {taskName}", taskSettings))
            for parameter in getattr(task, "parameters", None) or []:
                parameterName = getattr(getattr(parameter, "settings", None), "name", "") or type(parameter).__name__
                sections.append((f"{taskName} parameter: {parameterName}", parameter))
        return sections

    # ================================================================
    def display(self, fig=None):
        """
        Information #2: Plot the run's event timeline, with one panel per task.

        If fig is provided, replace its contents with the run plots.

        Example:
            session.runs[0].display()
        """
        try:
            nTasks = len(self.tasks)
            nRows = nTasks + 1

            if fig is None:
                fig = plt.figure(
                    figsize=(12, 4 * nRows),
                    constrained_layout=True,
                )
            else:
                fig.clear()
                fig.set_layout_engine("constrained")

            axes = fig.subplots(nRows, 1, squeeze=False)[:, 0]

            # Display experiment
            self.data.display(ax=axes[0])

            # Display tasks
            for iTask, task in enumerate(self.tasks):
                task.display(ax=axes[iTask + 1])

            return fig

        except Exception as e:
            pglMessages.warning(f"error: {e}")

    #=================================================================
    #=================================================================
    # Recording: what was presented, and the movies shown
    #=================================================================
    #=================================================================

    # ================================================================
    def _recordingFile(self):
        """The run's recording.h5 as a local file (a Path: for a database run, its verified copy in the session cache), or None if it has none."""
        return self._localFile("recording.h5")

    # ================================================================
    def _localFile(self, name):
        """One of the run's files (name, in its data folder) as a local file: a Path (for a database run, its verified copy in the
        session cache; on another filesystem, a copy in a temporary folder), or None if the run has no such file."""
        if self.filesystem is None or not self.fullDataPath: return None
        path = posixpath.join(self.fullDataPath, name)
        if not self.filesystem.isfile(path): return None
        localFile = getattr(self.filesystem, "localFile", None)
        if callable(localFile): return Path(localFile(path))
        protocol = self.filesystem.protocol
        if ("file" in protocol) if isinstance(protocol, (tuple, list)) else protocol == "file": return Path(self.filesystem._strip_protocol(path))
        # another filesystem: a copy in a temporary folder, named by where it came from
        import hashlib
        import tempfile
        local = Path(tempfile.gettempdir()) / "pglRecordings" / (hashlib.sha256(f"{self.filesystemPrefix}{path}".encode()).hexdigest()[:24] + posixpath.splitext(name)[1])
        if not local.is_file():
            local.parent.mkdir(parents=True, exist_ok=True)
            partial = local.with_suffix(".partial")
            with self.filesystem.open(path, "rb") as source, open(partial, "wb") as target: shutil.copyfileobj(source, target, 1024 * 1024)
            partial.replace(local)
        return local

    # ================================================================
    def getRecording(self, commands=True):
        """
        Recording #1: The run's recording (recording.h5, pglRecordingFile.load): when each frame was presented, the
        display commands (if recorded) and the timing of the movies shown. None if the run has no recording.

        Args:
            commands (bool): False leaves out the display commands (much quicker when only the timing is wanted)

        Example:
            recording = session.runs[0].getRecording(commands=False)
            recording["presentations"]["presentationMeasured"]
        """
        from .pglRecordingFile import pglRecordingFile
        path = self._recordingFile()
        if path is None:
            pglMessages.warning("This run has no recording (recording.h5).", level=1)
            return None
        return pglRecordingFile.load(path, commands=commands)

    # ================================================================
    def recordingSummary(self, read=True):
        """
        Recording #2: What the run's recording holds, as a small dict: its reference (filename, saveStatus,
        recordingId), frameTimes (frames drawn, how many were shown later than planned, and how many have no
        presentation time), displayCommands (commands, per frame) and movies (playbacks, draws, the renderer's
        frames and how many new movie frames were late, and the files played), as pglRecordingFile.summarize
        reports them. Runs saved since this summary was kept with them answer without reading the file; for
        earlier ones, read=True reads it (read=False leaves contents out, or keeps what was saved). None if the
        run has no recording.

        Example:
            session.runs[0].recordingSummary()
        """
        from .pglRecordingFile import pglRecordingFile
        reference = dict(getattr(self.data, "recording", None) or {}) if self.data is not None else {}
        if not reference: return None
        contents = reference.pop("contents", None)
        # summaries saved before late frames were counted (frame times without lateFrames) are read again
        stale = isinstance(contents, dict) and isinstance(contents.get("frameTimes"), dict) and "lateFrames" not in contents["frameTimes"]
        if (contents is None or stale) and read:
            path = self._recordingFile()
            contents = pglRecordingFile.summarize(path) if path is not None else contents
        reference.update(contents or {})
        reference["contentsKnown"] = contents is not None
        return reference

    # ================================================================
    def _movieDatabases(self):
        """The run's tasks that show movies from a movie database (task.stimulusDatabase a pglMovieDatabase): [(task, database)]."""
        from .pglImage import pglMovieDatabase
        return [(task, task.stimulusDatabase) for task in (self.tasks or []) if isinstance(getattr(task, "stimulusDatabase", None), pglMovieDatabase)]

    # ================================================================
    def _trialStarts(self, taskNames):
        """For each named task with trials: (taskName, [(trialNum, onset)], [(trialNum, segmentNum, onset)]), onsets on the
        recording's clock (pgl.getSecs: run.getTrialsInfo's onset timestamps), and the time origin (the start of the first)."""
        import contextlib
        import io
        import math
        found = []
        # the counts of trials each segment omits are printed for each segment asked for: not wanted here
        with contextlib.redirect_stdout(io.StringIO()), pglMessages.collectWarnings():
            for name in taskNames:
                info = self.getTrialsInfo(taskName=name, groupAll=True, includeBlank=True)
                if info is None or not info.nTrialsTotal: continue
                def starts(result): return [(int(trial), float(stamp)) for group in range(result.nGroups) for trial, stamp in zip(result.trialNums[group], result.onsetTimestamps[group]) if math.isfinite(stamp)]
                segments = []
                # segments in turn, until one no trial has (a cap keeps a malformed recording from looping on)
                for segmentNum in range(256):
                    result = self.getTrialsInfo(taskName=name, segmentNum=segmentNum, groupAll=True, includeBlank=True)
                    if result is None or not result.nTrialsTotal: break
                    segments += [(trial, segmentNum, start) for trial, start in starts(result)]
                found.append((info.taskName, float(info.timeOrigin), sorted(starts(info), key=lambda item: item[1]), sorted(segments, key=lambda item: (item[2], item[1]))))
        origin = min((item[1] for item in found), default=None)
        return [(name, trials, segments) for name, _, trials, segments in found], origin

    # ================================================================
    def getMovieShowings(self, taskName=None, displayDelay=None):
        """
        Recording #3: Each movie frame the run showed, one row per frame, in the order shown (a pandas DataFrame).

        From the movies' timing in the run's recording (always recorded) and its trials and segments. Columns:
            showing: the movie's showing in the run (from 0); kind: "playback" (played by the renderer) or "draw" (by the task)
            movieName, movieFile (as it was played), stimulusNum and stimulusId (in the task's movie database, if it has one)
            movieFrame (from 0) and movieTime (s into the movie)
            getSecs: when it appeared, on the experiment's clock (pgl.getSecs), as the renderer reported it, to compare with
                other recorded events; timeMeasured: False where only the predicted time is known
            experimentTime (s from the start of the first task), taskName, trialNum, trialTime (s into the trial),
                segmentNum, segmentTime (s into the segment); experimentTime adds the display delay (the display's
                calibrated delay, displayDelaySeconds), as trial and segment times compare like with like
            displayFrames (drawn frames that showed it), durationSeconds (until the next frame), refreshes (display
                refreshes it was up for)
            widthPixels, heightPixels, fps, frameCount, movieDurationSeconds, codec, pixelFormat, colorPrimaries,
                colorTransfer, colorMatrix, colorRange (from the movie file), colorSpace (how pgl showed its values),
                and where it was placed (positionX, positionY, displayWidth, displayHeight, in degrees)

        Args:
            taskName (str, optional): the task whose trials and segments label the frames. None: the task with the
                movie database, else the main task
            displayDelay (float, optional): seconds from presentation to the display; None uses the recording's

        Example:
            frames = session.runs[0].getMovieShowings()
            frames[["trialNum", "movieFrame", "trialTime", "durationSeconds"]]
        """
        from bisect import bisect_right
        from .pglRecordingFile import pglRecordingFile

        recording = self.getRecording(commands=False)
        if recording is None: return None
        rows = pglRecordingFile.movieShowings(recording)
        delay = pglRecordingFile.getDisplayDelay(recording, displayDelay)
        refresh = (recording.get("metadata") or {}).get("allocationFrameRate")
        refresh = float(refresh) if isinstance(refresh, (int, float)) and refresh and np.isfinite(refresh) else None

        # the task labelling the frames, and the start of the first task (for experiment time)
        databases = self._movieDatabases()
        if taskName is None:
            task = databases[0][0] if databases else self.getMainTask()
            taskName = task.settings.taskName if task is not None else None
        allNames = [str(name) for name in (getattr(self.experimentSettings, "tasks", None) or [])]
        timelines, origin = self._trialStarts(allNames)
        timeline = next((item for item in timelines if item[0] == taskName), None)
        if timeline is None and taskName is not None:
            named = self._trialStarts([taskName])[0]
            timeline = named[0] if named else None
        trialOnsets = [start for _, start in timeline[1]] if timeline else []
        segmentOnsets = [start for _, _, start in timeline[2]] if timeline else []

        # what is known about each movie: its stimulus in the movie database, and what its file says
        known = {}
        def aboutMovie(metadata):
            filename = str(metadata.get("filename") or "")
            if filename in known: return known[filename]
            stimulus, stimulusNum = None, None
            for _, database in databases:
                stimulus = database.findStimulus(filename=filename)
                if stimulus is not None:
                    stimulusNum = database.stimuli.index(stimulus)
                    break
            info = dict(stimulus.movieInfo) if stimulus is not None and stimulus.movieInfo else {}
            if stimulus is not None and not info:
                try: info = stimulus.info()
                except Exception: info = {}
            colorSpace = metadata.get("colorSpace") or {}
            position = metadata.get("positionParameters") or {}
            known[filename] = {
                "movieName": stimulus.name if stimulus is not None else os.path.basename(filename), "movieFile": filename,
                "stimulusNum": stimulusNum, "stimulusId": stimulus.stimulusId if stimulus is not None else None,
                "widthPixels": info.get("widthPixels") or metadata.get("widthPixels"), "heightPixels": info.get("heightPixels") or metadata.get("heightPixels"),
                "fps": info.get("fps") or metadata.get("sourceFrameRate"), "frameCount": info.get("frameCount") or metadata.get("totalFrames"),
                "movieDurationSeconds": info.get("durationSeconds") or metadata.get("duration"), "codec": info.get("codec"), "pixelFormat": info.get("pixelFormat"),
                "colorPrimaries": info.get("colorPrimaries") or (metadata.get("colorTags") or {}).get("colorPrimaries"),
                "colorTransfer": info.get("colorTransfer") or (metadata.get("colorTags") or {}).get("transferFunction"),
                "colorMatrix": info.get("colorSpace") or (metadata.get("colorTags") or {}).get("yCbCrMatrix"), "colorRange": info.get("colorRange"),
                "colorSpace": colorSpace.get("name") if isinstance(colorSpace, dict) else None,
                "positionX": position.get("x"), "positionY": position.get("y"), "displayWidth": position.get("displayWidth"), "displayHeight": position.get("displayHeight"),
            }
            # untagged values (empty) are not known
            known[filename] = {key: (None if value == "" else value) for key, value in known[filename].items()}
            return known[filename]

        table = []
        for row in rows:
            shown = row["presentedTime"]
            trial = segment = None
            if np.isfinite(shown) and timeline:
                position = bisect_right(trialOnsets, shown) - 1
                if position >= 0: trial = timeline[1][position]
                position = bisect_right(segmentOnsets, shown) - 1
                if position >= 0 and trial is not None and timeline[2][position][0] == trial[0]: segment = timeline[2][position]
            duration = row["durationSeconds"]
            table.append({
                "showing": row["showing"], "kind": row["kind"], **aboutMovie(row["metadata"]), "movieFrame": row["movieFrame"], "movieTime": row["movieTime"],
                "getSecs": shown, "timeMeasured": row["timeMeasured"],
                "experimentTime": shown + delay - origin if origin is not None and np.isfinite(shown) else None,
                "taskName": taskName, "trialNum": trial[0] if trial else None, "trialTime": shown - trial[1] if trial else None,
                "segmentNum": segment[1] if segment else None, "segmentTime": shown - segment[2] if segment else None,
                "displayFrames": row["displayFrames"], "durationSeconds": duration,
                "refreshes": int(round(duration * refresh)) if refresh and duration is not None else None,
                "displayDelaySeconds": delay,
            })
        columns = ["showing", "kind", "movieName", "movieFile", "stimulusNum", "stimulusId", "movieFrame", "movieTime", "getSecs", "timeMeasured", "experimentTime",
                   "taskName", "trialNum", "trialTime", "segmentNum", "segmentTime", "displayFrames", "durationSeconds", "refreshes", "displayDelaySeconds",
                   "widthPixels", "heightPixels", "fps", "frameCount", "movieDurationSeconds", "codec", "pixelFormat", "colorPrimaries", "colorTransfer",
                   "colorMatrix", "colorRange", "colorSpace", "positionX", "positionY", "displayWidth", "displayHeight"]
        frame = pd.DataFrame(table, columns=columns)
        # whole numbers stay whole where some are missing (e.g. frames before the first trial)
        for name in ("stimulusNum", "movieFrame", "trialNum", "segmentNum", "refreshes", "widthPixels", "heightPixels", "frameCount"): frame[name] = frame[name].astype("Int64")
        return frame

    # ================================================================
    def getMovieFile(self, movie):
        """
        Recording #4: A movie the run showed, as a local file (a Path): the copy saved with the run (its movie database,
        downloaded to the session cache if needed), else the file it was played from, if it is on this computer.

        Args:
            movie: a row of getMovieShowings(), a movie's filename (as played) or name, or a stimulus number in the
                task's movie database

        Example:
            frames = session.runs[0].getMovieShowings()
            session.runs[0].getMovieFile(frames.iloc[0])
        """
        filename = name = stimulusNum = None
        if hasattr(movie, "get") and not isinstance(movie, str):
            filename, name, stimulusNum = movie.get("movieFile"), movie.get("movieName"), movie.get("stimulusNum")
            stimulusNum = None if stimulusNum is None or pd.isna(stimulusNum) else int(stimulusNum)
        elif isinstance(movie, (int, np.integer)) and not isinstance(movie, bool): stimulusNum = int(movie)
        else: filename = name = str(movie)
        for _, database in self._movieDatabases():
            stimulus = database.stimuli[stimulusNum] if stimulusNum is not None and filename is None and 0 <= stimulusNum < len(database.stimuli) else database.findStimulus(filename=filename, name=name)
            if stimulus is not None: return stimulus.localFile()
        if filename and Path(filename).expanduser().is_file(): return Path(filename).expanduser()
        pglMessages.warning(f"The movie {filename or name or stimulusNum} was not saved with this run (its task has no movie database) and is not on this computer.")
        return None

    # ================================================================
    def getFrameTimeline(self):
        """
        Recording #5: The run's frames over time, as a dict: when pgl drew each frame, when the renderer played each movie,
        which frames were shown later than planned (pglPresentationLog.lateBy: pgl's frames, and new movie frames), which had
        no presentation time reported by macOS, and when the main task's trials and segments started. What the database
        viewer's Recording view and plotFrameTimeline() draw. None if the run has no recording, or it has no frame times.

        Returns:
            dict: origin (pgl.getSecs of the first frame; every other time is in seconds from it), duration, frames (when each of
            pgl's frames was shown), late and movieLate ([(time, ms late)]), noTime (when each frame with no presentation time
            was planned), movies ([(start, end, name)]), trials ([(trialNum, start)]), segments ([(trialNum, segmentNum, start)]),
            taskName (the task whose trials they are), frameRate (the display's), and rows ([{label, start, end, trialNum}]:
            one per trial, with one before the first if frames were drawn then; without trials, rows of a round length)

        Example:
            timeline = session.runs[0].getFrameTimeline()
            len(timeline["late"]), len(timeline["noTime"])
        """
        from .pglPresentationLog import pglPresentationLog
        recording = self.getRecording(commands=False)
        if recording is None: return None
        presentations = recording.get("presentations") or {}
        playbacks = recording.get("moviePlaybacks") or []
        frameRate = presentations.get("allocationFrameRate") or (presentations.get("metadata") or {}).get("allocationFrameRate")

        def times(measured, planned):
            """When each frame was shown: the measured time, else the planned one (NaN if neither)."""
            measured = np.asarray(measured, dtype=float) if measured is not None else np.full(len(planned), np.nan)
            planned = np.asarray(planned, dtype=float)
            return np.where(np.isfinite(measured) & (measured > 0), measured, np.where(np.isfinite(planned) & (planned > 0), planned, np.nan))

        def lateTimes(planned, measured, among=None):
            """[(time, ms late)] of the frames shown later than planned (among: a mask of the frames that count)."""
            if not frameRate or planned is None or measured is None: return np.zeros((0, 2))
            late = pglPresentationLog.lateBy(planned, measured, frameRate)
            chosen = np.isfinite(late) & (late > 0) & (among if among is not None else True)
            return np.column_stack([np.asarray(measured, dtype=float)[chosen], late[chosen] * 1000])

        def unreported(measured, planned):
            """When the frames macOS gave no presentation time for were planned to be shown."""
            if measured is None or planned is None: return np.zeros(0)
            measured, planned = np.asarray(measured, dtype=float), np.asarray(planned, dtype=float)
            return planned[~(np.isfinite(measured) & (measured > 0)) & np.isfinite(planned) & (planned > 0)]

        planned, measured = presentations.get("presentationTarget"), presentations.get("presentationMeasured")
        frames = times(measured, planned) if planned is not None else np.zeros(0)
        late = lateTimes(planned, measured)
        noTime = [unreported(measured, planned)]
        spans, movieLate = [], []
        for playback in playbacks:
            presented, target = playback.get("presentedTimes"), playback.get("targetPresentationTimestamps")
            if presented is None: continue
            shown = times(presented, target if target is not None else np.full(len(presented), np.nan))
            if not np.isfinite(shown).any(): continue
            name = Path(str((playback.get("metadata") or {}).get("filename") or "")).name or "movie"
            spans.append((float(np.nanmin(shown)), float(np.nanmax(shown)), name))
            movieTimes = playback.get("movieTimes")
            movieLate.append(lateTimes(target, presented, np.asarray(movieTimes, dtype=float) >= 0 if movieTimes is not None else None))
            noTime.append(unreported(presented, target))
        frames = frames[np.isfinite(frames)]
        movieLate = np.concatenate(movieLate) if movieLate else np.zeros((0, 2))
        starts = [value for value in (frames.min() if len(frames) else None, min((span[0] for span in spans), default=None)) if value is not None]
        if not starts: return None
        origin = float(min(starts))
        duration = float(max([frames.max() if len(frames) else origin] + [span[1] for span in spans]) - origin)

        # the main task's trial starts (else the first task with trials), on the same clock
        trials, segments, taskName = [], [], None
        try:
            with pglMessages.collectWarnings():
                found, _ = self._trialStarts([task.settings.taskName for task in self.tasks or []])
            mainNames = {task.settings.taskName for task in self.tasks or [] if getattr(task.settings, "isMainTask", False)}
            chosen = next((item for item in found if item[0] in mainNames and item[1]), next((item for item in found if item[1]), None))
            if chosen is not None:
                taskName, trials = chosen[0], [(int(trialNum), float(start - origin)) for trialNum, start in chosen[1]]
                segments = [(int(trialNum), int(segmentNum), float(start - origin)) for trialNum, segmentNum, start in chosen[2]]
        except Exception:
            trials, segments = [], []

        # the rows: one per trial (from its start to the next one's), else of a round length (at most 8)
        trials.sort(key=lambda item: item[1])
        rows = []
        if trials:
            if trials[0][1] > 0.05: rows.append({"label": "start", "start": 0.0, "end": trials[0][1], "trialNum": None})
            for index, (trialNum, start) in enumerate(trials):
                end = trials[index + 1][1] if index + 1 < len(trials) else duration
                rows.append({"label": f"trial {trialNum}", "start": start, "end": max(end, start + 1e-3), "trialNum": trialNum})
        else:
            length = next((value for value in (1, 2, 5, 10, 15, 20, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200) if duration / value <= 8), max(duration, 1e-3) / 8)
            for index in range(max(int(np.ceil(duration / length)), 1)):
                start = index * length
                rows.append({"label": f"{int(start // 60)}:{int(start % 60):02d}" if length >= 5 else f"{start:g} s", "start": start, "end": min(start + length, max(duration, 1e-3)), "trialNum": None})
        def shift(array): return np.column_stack([array[:, 0] - origin, array[:, 1]]) if len(array) else np.zeros((0, 2))
        return {"origin": origin, "duration": duration, "frames": frames - origin, "late": shift(late), "movieLate": shift(movieLate),
                "noTime": np.concatenate(noTime) - origin, "movies": [(start - origin, stop - origin, name) for start, stop, name in spans],
                "trials": trials, "segments": segments, "taskName": taskName, "frameRate": float(frameRate) if frameRate else None, "rows": rows}

    # ================================================================
    def plotFrameTimeline(self, ax=None, marks=None, timeline=None):
        """
        Recording #6: Plot the run's frames over time (getFrameTimeline), one row per trial of its main task on one time scale,
        as the database viewer's Recording view shows them: white where pgl drew a frame, blue while the renderer played a
        movie, red where a frame was shown later than planned, orange where macOS reported no presentation time, and dark
        where nothing was drawn. Segment starts are ticked above each row.

        Args:
            ax (matplotlib Axes, optional): where to plot; None makes a figure sized to the rows
            marks (list, optional): more to mark above the rows: [(time, color, label)], time on pgl.getSecs (e.g. frames a
                photodiode showed at another time than recorded); each label once in the legend
            timeline (dict, optional): getFrameTimeline()'s result, if already read

        Returns:
            matplotlib Figure, or None if the run has no frame times

        Example:
            session.runs[0].plotFrameTimeline()
        """
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        timeline = timeline if timeline is not None else self.getFrameTimeline()
        if timeline is None:
            pglMessages.warning("This run's recording has no frame times to plot.", level=1)
            return None
        rows = timeline["rows"]
        if ax is None:
            # rows, plus room above for the title and below for the axis label and legend (inches)
            figureHeight = 0.32 * len(rows) + 0.5 + 1.3
            figure, ax = plt.subplots(figsize=(11, figureHeight))
            figure.subplots_adjust(left=0.08, right=0.98, top=1 - 0.5 / figureHeight, bottom=1.3 / figureHeight)
        colors = {"empty": "#34363b", "frame": "#e6e6e6", "movie": "#4a8cff", "late": "#ff4d4d", "noTime": "#ff9f1a"}
        frames, late, movieLate, noTime = timeline["frames"], timeline["late"], timeline["movieLate"], timeline["noTime"]
        lateTimes = np.concatenate([late[:, 0], movieLate[:, 0]]) if len(late) or len(movieLate) else np.zeros(0)
        marks = [(markTime - timeline["origin"], color, label) for markTime, color, label in (marks or [])]
        refresh = 1.0 / timeline["frameRate"] if timeline.get("frameRate") else 0.0
        height = 0.6
        for index, row in enumerate(rows):
            y, start, end = -index, row["start"], row["end"]
            def inside(times): return np.asarray(times)[(np.asarray(times) >= start) & (np.asarray(times) < end)] - start
            ax.broken_barh([(0, end - start)], (y - height / 2, height), facecolors=colors["empty"])
            spans = [(max(movieStart, start) - start, min(movieEnd, end) - max(movieStart, start)) for movieStart, movieEnd, _ in timeline["movies"] if movieEnd >= start and movieStart < end]
            if spans: ax.broken_barh(spans, (y - height / 2, height), facecolors=colors["movie"])
            shown = inside(frames)
            if len(shown): ax.broken_barh([(frameTime, max(refresh, 1e-4)) for frameTime in shown], (y - height / 2, height), facecolors=colors["frame"])
            for times, color in ((noTime, colors["noTime"]), (lateTimes, colors["late"])):
                chosen = inside(times)
                if len(chosen): ax.vlines(chosen, y - height / 2, y + height / 2, colors=color, linewidth=1.6)
            for markTime, color, _ in marks:
                if start <= markTime < end: ax.plot(markTime - start, y + height / 2 + 0.12, marker="v", markersize=4, color=color, linestyle="none")
            if row["trialNum"] is not None:
                ticks = [segmentStart - start for trialNum, segmentNum, segmentStart in timeline["segments"] if trialNum == row["trialNum"] and segmentNum > 0]
                ax.vlines(ticks, y + height / 2, y + height / 2 + 0.08, colors="#8b9099", linewidth=0.8)
        ax.set_yticks([-index for index in range(len(rows))], [row["label"] for row in rows], fontsize=8)
        ax.set_ylim(-len(rows) + 0.4, 0.75)
        ax.set_xlim(0, max(row["end"] - row["start"] for row in rows))
        ax.set_xlabel("Time from the start of the trial (s)" if timeline["trials"] else "Time from the start of the row (s)")
        ax.set_title("Frame timeline" + (f": {timeline['taskName']}, one row per trial" if timeline["taskName"] else ""))
        for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
        handles = [Patch(facecolor=colors[name], edgecolor="#34363b", label=label) for name, label in (("frame", "pgl drew a frame"), ("movie", "a movie playing"), ("late", "later than planned"), ("noTime", "no presentation time reported"), ("empty", "nothing drawn (no change)"))]
        labelled = {}
        for _, color, label in marks: labelled.setdefault(label, color)
        handles += [Line2D([], [], marker="v", color=color, linestyle="none", label=label) for label, color in labelled.items()]
        # under the axis label, at a fixed distance whatever the axes' height
        from matplotlib.transforms import offset_copy
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0), bbox_transform=offset_copy(ax.transAxes, ax.figure, y=-32, units="points"), ncol=min(len(handles), 4), fontsize=8, frameon=False)
        return ax.figure

    #=================================================================
    #=================================================================
    # Save
    #=================================================================
    #=================================================================
    def saveDerivedRun(self, dataPath, filesystem=None, filesystemPrefix=None):
        """Save: Export current behavioral contents to a fresh directory.

        Preserves cached edits and the existing behavioral bundle layout.
        Reads acquisition state only for export when self.state is None.
        All required save failures propagate.

        Not atomic: failed exports may leave partial destination files.
        Carries the run's calibrations, pgl.json and recording.h5 forward.
        Does not copy other acquisition artifacts or register a checkpoint.

        Example:
            session.runs[0].saveDerivedRun("/tmp/run0")
        """
        from .pglSerialize import pglSerialize

        components = {
            "experimentSettings": self.experimentSettings,
            "settings": self.settings,
            "data": self.data,
        }
        for name, component in components.items():
            if component is None: raise ValueError(f"Cannot save run: missing {name}")

        # Preserve state for export without installing it on the analysis run.
        state = self.state
        if state is None:
            if self.filesystem is None or not self.fullDataPath:
                raise ValueError("Cannot save run: state is missing and there is no source")

            statePath = posixpath.join(self.fullDataPath, "state.json")
            with self.filesystem.open(statePath, "rb") as fileHandle:
                state = pglSerialize.fromJSON(fileHandle.read(), filename=statePath)

        if state is None: raise ValueError("Cannot save run: experiment state is missing")
        components["state"] = state

        for name, component in components.items():
            if not callable(getattr(component, "saveStrict", None)):
                raise TypeError(f"Cannot save run {name}: no saveStrict() method")

        taskValues = self.tasks
        if taskValues is None: raise ValueError("Cannot save run: tasks are missing")
        tasks = list(taskValues)
        experimentSettings = components["experimentSettings"]

        if len(tasks) != len(experimentSettings.tasks):
            raise ValueError("Task count does not match experiment settings")

        for index, task in enumerate(tasks):
            if task is None: raise ValueError(f"Cannot save run: task {index} is missing")
            if not callable(getattr(task, "saveBundleStrict", None)):
                raise TypeError(f"Cannot save task {index}: no saveBundleStrict() method")

            expected = pglTaskBase.getTaskDirectoryName(taskID=index, taskName=experimentSettings.tasks[index])
            actual = task._getTaskDirectoryName()
            if actual != expected:
                raise ValueError(f"Task {index} directory mismatch: {actual!r} != {expected!r}")

        filesystem, destination, _ = pglStorage.validateFilesystem(
            filesystem=filesystem,
            dataPath=dataPath,
            filesystemPrefix=filesystemPrefix,
            requireExists=False,
        )
        if filesystem is None: raise ValueError("Could not resolve destination filesystem")
        if filesystem.exists(destination): raise FileExistsError(f"Derived run destination already exists: {destination}")

        filesystem.makedirs(destination, exist_ok=False)

        for name in ("experimentSettings", "settings", "state", "data"):
            components[name].saveStrict(filename=posixpath.join(destination, f"{name}.json"), filesystem=filesystem)

        for task in tasks:
            task.saveBundleStrict(dataPath=destination, filesystem=filesystem)

        # Carry the display calibrations, PGL state and display-command recording saved with the run forward unchanged.
        self._copyCalibrations(filesystem, destination)
        self._copyAcquisitionFiles(filesystem, destination)

        return destination

    # the files a run's eye tracker saves (pglExperiment: the tracker's name, lowercase, with its extension), read by session.eye (pglEye)
    _eyeTrackerFiles = ("eyelink.edf", "testeyetracker.npz", "trackpixx.csv")

    # files saved with a run at acquisition that derived checkpoints carry forward unchanged: the PGL state (screen
    # settings), the display-command recording used to make stimulus movies, and the eye tracker's recording
    _acquisitionFiles = ("pgl.json", "recording.h5") + _eyeTrackerFiles

    # ================================================================
    def getScreen(self):
        """
        Information: The screen the run was shown on, from its saved PGL state (pgl.json), as a dict: widthPixels, heightPixels,
        widthDegrees, heightDegrees, frameRate (Hz). None if the run has no saved state.

        Example:
            session.runs[0].getScreen()["widthDegrees"]
        """
        import json
        if self.filesystem is None or not self.fullDataPath: return None
        path = posixpath.join(self.fullDataPath, "pgl.json")
        try:
            if not self.filesystem.isfile(path): return None
            with self.filesystem.open(path, "r") as stream: state = json.load(stream)
            return {"widthPixels": float(state["screenWidthPixels"]), "heightPixels": float(state["screenHeightPixels"]), "widthDegrees": float(state["screenWidthDegrees"]),
                    "heightDegrees": float(state["screenHeightDegrees"]), "frameRate": float(state["frameRate"]) if state.get("frameRate") else None}
        except (OSError, KeyError, TypeError, ValueError):
            return None

    # ================================================================
    def _eyeTrackerFile(self):
        """The name of the run's eye-tracker recording (one of _eyeTrackerFiles, in its data folder), or None if it has none."""
        if self.filesystem is None or not self.fullDataPath: return None
        for name in self._eyeTrackerFiles:
            try:
                if self.filesystem.isfile(posixpath.join(self.fullDataPath, name)): return name
            except Exception:
                return None
        return None

    # ================================================================
    def _copyAcquisitionFiles(self, filesystem, destination):
        '''
        Copy the run's saved acquisition files (_acquisitionFiles), those it has, to destination
        '''
        if self.filesystem is None or not self.fullDataPath: return
        for fileName in self._acquisitionFiles:
            source = posixpath.join(self.fullDataPath, fileName)
            if not self.filesystem.isfile(source): continue
            with self.filesystem.open(source, "rb") as sourceFile, filesystem.open(posixpath.join(destination, fileName), "xb") as targetFile:
                shutil.copyfileobj(sourceFile, targetFile, 1024 * 1024)

    # ================================================================
    def _copyCalibrations(self, filesystem, destination):
        '''
        Copy the run's saved calibrations folder (calibrations/<type>), if any, to destination
        '''
        if self.filesystem is None or not self.fullDataPath: return
        source = posixpath.join(self.fullDataPath, "calibrations")
        if not self.filesystem.isdir(source): return

        walkRoot = None
        for current, _, fileNames in self.filesystem.walk(source, detail=False, on_error="raise"):
            # walk returns the root first, in the filesystem's own path form
            if walkRoot is None: walkRoot = current
            relative = posixpath.relpath(current, walkRoot)
            target = posixpath.join(destination, "calibrations") if relative == "." else posixpath.join(destination, "calibrations", relative)
            filesystem.makedirs(target, exist_ok=True)
            for fileName in fileNames:
                with self.filesystem.open(posixpath.join(current, fileName), "rb") as sourceFile, filesystem.open(posixpath.join(target, fileName), "wb") as targetFile:
                    shutil.copyfileobj(sourceFile, targetFile)
    
class pglMNEBundleBacking:
    """Deferred FIF bundle with a caller-owned fallback cache.

    directLocalPolicy:
        "materialize":
            Always use verified materialization.

        "immutable":
            Permit verified direct-local access when layout is suitable.
            The caller/storage owner guarantees that all source files and
            their resolved paths remain available and unchanged while MNE
            or any derived reader uses them.

    Construction performs no storage access.

    _localEntrypoint and _localStrategy are diagnostic results of successful
    reader initialization, not substitutes for verification on a new load.
    Reader caching remains the responsibility of pglLazyLoad/getRawAt().
    """

    def __init__(
        self,
        filesystem,
        bundle,
        cacheDirectory,
        *,
        directLocalPolicy="materialize",
    ):
        from copy import deepcopy

        if directLocalPolicy not in ("materialize", "immutable"):
            raise ValueError(
                "directLocalPolicy must be 'materialize' or 'immutable'"
            )

        if cacheDirectory is None or not str(cacheDirectory).strip():
            raise ValueError("An explicit caller-owned cacheDirectory is required")

        self.fs = filesystem
        self.bundle = deepcopy(bundle)
        self.cacheDirectory = str(cacheDirectory)
        self.directLocalPolicy = directLocalPolicy
        self._localEntrypoint = None
        self._localStrategy = None
           
################################################################
# filename: pglMNECache.py
# purpose: Session-owned FIF cache with cross-session hard links
################################################################

import errno
import hashlib
import json
import os
import posixpath
import re
import shutil
import stat
import tempfile
import time

from contextlib import contextmanager
from pathlib import Path


class pglMNECache:
    """Session-owned verified FIF cache.

    Payload files exist only in session/unregistered bundle directories.
    Other bundles can hard-link identical verified files.

    Cache manifests contain identities, not payload copies or hard links.
    No automatic cleanup or eviction is implemented.

    Callers must keep cached files immutable and available while readers use
    them. The cache must not be writable by untrusted users/processes.
    """

    manifestName = ".pgl-cache.json"

    @staticmethod
    def _identity(path):
        """Hash a regular file without following a leaf symlink."""
        path = Path(path)
        if path.is_symlink(): raise ValueError(f"Cache file must not be a symlink: {path}")

        digest, size = hashlib.sha256(), 0

        with path.open("rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode): raise ValueError(f"Cache path is not a regular file: {path}")

            while True:
                block = source.read(1024 * 1024)
                if not block: break
                digest.update(block)
                size += len(block)

        return {"sha256": digest.hexdigest(), "size_bytes": size}

    @classmethod
    def _verify(cls, path, identity):
        expected = {key: identity[key] for key in ("sha256", "size_bytes")}
        if cls._identity(path) != expected: raise ValueError(f"Cached FIF integrity mismatch: {path}")

    @staticmethod
    @contextmanager
    def _namespaceLock(path, timeout=600):
        """Coordinate cooperating cache writers across processes.

        The persistent lock file contains no payload data.
        Do not delete it while loaders may be running.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a+b")
        acquired = False

        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()

                def acquire():
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

                def release():
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

            else:
                import fcntl

                def acquire():
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

                def release():
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

            deadline = time.monotonic() + timeout

            while True:
                try:
                    acquire()
                    acquired = True
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK): raise
                    if time.monotonic() >= deadline: raise TimeoutError(f"Timed out waiting for cache lock: {path}") from error
                    time.sleep(0.05)

            yield

        finally:
            try:
                if acquired: release()
            finally:
                handle.close()

    @classmethod
    def _validateManifest(cls, manifest):
        """Validate the small local cache manifest."""
        if not isinstance(manifest, dict) or set(manifest) != {"version", "kind", "entrypoint", "files"}:
            raise ValueError("Invalid cache manifest fields.")

        if manifest["version"] != 1 or manifest["kind"] not in ("raw", "epochs"): raise ValueError("Unsupported cache manifest.")
        if not isinstance(manifest["files"], list) or not manifest["files"]: raise ValueError("Missing cache file identities.")

        def validateName(name):
            if not isinstance(name, str) or not name: raise ValueError("Invalid cache filename.")
            if any(part in ("", ".", "..") or re.fullmatch(r"[A-Za-z0-9_.-]+", part) is None for part in name.split("/")):
                raise ValueError(f"Unsafe cache filename: {name!r}")
            if name.split("/")[0] == cls.manifestName: raise ValueError("Reserved cache manifest filename.")

        validateName(manifest["entrypoint"])
        names = set()

        for record in manifest["files"]:
            if not isinstance(record, dict) or set(record) != {"name", "sha256", "size_bytes"}: raise ValueError("Invalid cache identity.")
            validateName(record["name"])
            if record["name"] in names: raise ValueError("Duplicate cache filename.")
            names.add(record["name"])

            if not isinstance(record["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None: raise ValueError("Invalid cache SHA-256.")
            if type(record["size_bytes"]) is not int or not 0 <= record["size_bytes"] <= 9223372036854775807: raise ValueError("Invalid cache file size.")

        if manifest["entrypoint"] not in names: raise ValueError("Cache entrypoint is not listed.")
        return manifest

    @classmethod
    def _readManifest(cls, path):
        """Read bounded metadata; cached file bytes are verified separately."""
        if path.is_symlink(): raise ValueError(f"Cache manifest must not be a symlink: {path}")

        limit = 16 * 1024 * 1024
        with path.open("rb") as source: content = source.read(limit + 1)
        if len(content) > limit: raise ValueError("Cache manifest exceeds size limit.")
        return cls._validateManifest(json.loads(content))

    @classmethod
    def _candidateFiles(cls, namespaceRoot):
        """Build an in-memory lookup from published bundle manifests.

        No persistent central index or canonical payload directory is needed.
        Incomplete staging directories are excluded.
        """
        manifests = list(namespaceRoot.glob(f"sessions/session*/mne/*/{cls.manifestName}"))
        manifests.extend(namespaceRoot.glob(f"unregistered/*/{cls.manifestName}"))
        candidates = {}

        for path in sorted(manifests):
            if path.parent.name.startswith("."): continue
            manifest = cls._readManifest(path)

            for record in manifest["files"]:
                identity = (record["sha256"], record["size_bytes"])
                candidate = path.parent.joinpath(*record["name"].split("/"))
                candidates.setdefault(identity, []).append(candidate)

        return candidates

    @classmethod
    def _linkOrCopy(cls, source, target, identity):
        """Link a verified cached file; copy when hard links are unsupported."""
        unsupported = {
            errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK, errno.ENOSYS,
            getattr(errno, "ENOTSUP", errno.EINVAL),
            getattr(errno, "EOPNOTSUPP", errno.EINVAL),
        }

        try:
            os.link(source, target)
        except OSError as error:
            if error.errno not in unsupported and getattr(error, "winerror", None) not in (1, 17, 50): raise

            with source.open("rb") as incoming, target.open("xb") as outgoing:
                while True:
                    block = incoming.read(1024 * 1024)
                    if not block: break
                    if outgoing.write(block) != len(block): raise OSError(f"Incomplete cache copy: {target}")

        cls._verify(target, identity)

    @classmethod
    def _download(cls, filesystem, sourcePath, targetPath, identity):
        """Copy source bytes into the private bundle and verify them."""
        digest, size = hashlib.sha256(), 0

        with filesystem.open(sourcePath, "rb") as source, targetPath.open("xb") as target:
            while True:
                block = source.read(1024 * 1024)
                if not block: break
                size += len(block)
                if size > identity["size_bytes"]: raise ValueError(f"FIF payload exceeds recorded size: {sourcePath}")
                digest.update(block)
                if target.write(block) != len(block): raise OSError(f"Incomplete FIF cache write: {sourcePath}")

            target.flush()
            os.fsync(target.fileno())

        if size != identity["size_bytes"] or digest.hexdigest() != identity["sha256"]:
            raise ValueError(f"FIF payload integrity mismatch: {sourcePath}")

        cls._verify(targetPath, identity)

    @classmethod
    def materialize(cls, backing):
        """Publish or reuse a complete verified session-specific FIF bundle.

        Caller must validate the FIF resource description before invoking this.
        Existing published bundles are never silently replaced or repaired.
        """
        validator = getattr(backing.fs, "validateBundleIdentities", None)
        if callable(validator): validator(backing.bundle["root"], backing.bundle["files"])

        # A database checkpoint: the bundle's files in the session cache, laid out as in
        # the checkpoint (or in place in local storage), each verified when it was added
        localBundle = getattr(backing.fs, "localBundle", None)
        if callable(localBundle):
            try:
                return str(localBundle(backing.bundle["root"], backing.bundle["files"], backing.bundle["entrypoint"]))
            except ValueError:
                pass  # no session cache: build a bundle below

        manifest = {
            "version": 1,
            "kind": backing.bundle["kind"],
            "entrypoint": backing.bundle["entrypoint"],
            "files": sorted([dict(record) for record in backing.bundle["files"]], key=lambda record: record["name"]),
        }
        cls._validateManifest(manifest)
        manifestBytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        fingerprint = hashlib.sha256(manifestBytes).hexdigest()
        context = getattr(backing.fs, "mneCacheContext", None)

        if context is None:
            namespace = "standalone"
        else:
            if not isinstance(context, dict) or set(context) != {"namespace", "sessionID"}: raise ValueError("Invalid MNE cache context.")
            namespace, sessionID = context["namespace"], context["sessionID"]
            if not isinstance(namespace, str) or re.fullmatch(r"[A-Za-z0-9_-]+", namespace) is None: raise ValueError("Invalid cache namespace.")
            if type(sessionID) is not int or not 0 <= sessionID <= 9223372036854775807: raise ValueError("Invalid cache session ID.")

        namespaceRoot = Path(backing.cacheDirectory).expanduser().resolve() / namespace

        if context is None:
            destination = namespaceRoot / "unregistered" / f"{manifest['kind']}-{fingerprint}"
        else:
            resourceID = posixpath.basename(backing.bundle["root"].rstrip("/"))
            if re.fullmatch(r"r[0-9]{6}", resourceID) is None: resourceID = f"{manifest['kind']}-{fingerprint}"
            destination = namespaceRoot / "sessions" / f"session{sessionID:06d}" / "mne" / resourceID

        with cls._namespaceLock(namespaceRoot / ".cache.lock"):
            if os.path.lexists(destination):
                if destination.is_symlink() or not destination.is_dir(): raise ValueError(f"Invalid cache bundle directory: {destination}")
                if cls._readManifest(destination / cls.manifestName) != manifest: raise ValueError(f"Existing cache bundle has different identities: {destination}")

                for record in manifest["files"]: cls._verify(destination.joinpath(*record["name"].split("/")), record)
                return str(destination.joinpath(*manifest["entrypoint"].split("/")))

            candidates = cls._candidateFiles(namespaceRoot)
            destination.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".building-", dir=str(destination.parent)))

            try:
                for record in manifest["files"]:
                    target = staging.joinpath(*record["name"].split("/"))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    identity = (record["sha256"], record["size_bytes"])
                    reused = False

                    for candidate in candidates.get(identity, []):
                        # Stale metadata can point to a removed file. A present
                        # but corrupt candidate raises instead of hiding damage.
                        if not os.path.lexists(candidate): continue
                        cls._verify(candidate, record)
                        cls._linkOrCopy(candidate, target, record)
                        reused = True
                        break

                    if not reused:
                        sourcePath = posixpath.join(backing.bundle["root"], record["name"])
                        cls._download(backing.fs, sourcePath, target, record)

                    candidates.setdefault(identity, []).append(target)

                with (staging / cls.manifestName).open("xb") as target:
                    if target.write(manifestBytes) != len(manifestBytes): raise OSError("Incomplete cache manifest write.")
                    target.flush()
                    os.fsync(target.fileno())

                # Cooperating processes hold the namespace lock. Publishing
                # occurs only after every payload and the manifest are ready.
                if os.path.lexists(destination): raise FileExistsError(destination)
                staging.rename(destination)

            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise

        return str(destination.joinpath(*manifest["entrypoint"].split("/")))     
##################################
# pglMNE
##################################
class pglMNE(pglLazyLoad, pglActionable, pglHelp):
    """MEG/EEG recordings of a session and their MNE processing state.

    Help order: Data, Sensors, Report, History and products, Actions, Storage

    Reach it through a session, for example session.mne.
    """

    
    raws = List(Any(), help="Ordered Raw recordings", lazyload=True, loader="_loadRaws", serialize=False)
    _rawCache = Dict(default_value={}, help="Individually resolved Raw recordings").tag(serialize=False)
    _raw = Any(allow_none=True, default_value=None, help="Current single or combined Raw", lazyload=True, loader="_loadRaw", writer="_saveRaw")
    rawReferenceTime = Float(allow_none=True, default_value=None, help='reference time for the raw to compare to session reference time')
    rawFilenames = List(Unicode(allow_none=True), help="filenames of raw (if they exist)")
    rawFilesystemPrefix = List(Unicode(allow_none=True), help="filenames of raw (if they exist)", serialize=False)
    events = Instance(np.ndarray, default_value=None, allow_none=True, help="Canonical events array", lazyload=True, loader="_loadEvents", writer="_saveEvents")
    eventsID = Instance(pd.DataFrame, default_value=None, allow_none=True, help="Event labeling metadata", lazyload=True, loader="_loadEventsID", writer="_saveEventsID")
    epochs = Any(default_value=None, allow_none=True, help="MNE Epochs with event metadata", lazyload=True, loader="_loadEpochs", writer="_saveEpochs")
    evoked = Any(default_value=None, allow_none=True, help="Current MNE Evoked", lazyload=True, loader="_loadEvoked", writer="_saveEvoked")
    ica = Any(default_value=None, allow_none=True, help="Current MNE ICA", lazyload=True, loader="_loadICA", writer="_saveICA")
    report = Any(default_value=None, allow_none=True, help="Analysis report", lazyload=True, loader="_loadReport", writer="_saveReport")
    derivedParameters = Dict(default_value={}, help="Derived parameters from the raw data that can be used to pass parameters from one action to another")
    
    def __init__(self):
        super().__init__()
        if mne is None:
            pglMessages.warning("mne library is not available. Need to add to environment")
            return
        
        # init reprot
        self.report = mne.Report(title="MNE analysis report", verbose=False)
        
    def add(self, data, filename: str = None, filesystemPrefix: str = None):
        '''
        Data: Add MNE data, such as a Raw recording or Epochs, to this session's MEG/EEG data.

        Example:
            session.mne.add(raw)   # an mne.io.Raw recording
        '''
        import mne
        # save either raw or epochs
        if isinstance(data, mne.io.BaseRaw):
            self.raws.append(data)
            self.rawFilenames.append(filename)
            self.rawFilesystemPrefix.append(filesystemPrefix)
            # this means that our rawAll object is no longer valid
    
    @observe("raws")
    def _rawsChanged(self, change):
        # Once assigned/resolved, the list holds the authoritative objects.
        self._rawCache = {}

    def getRawAt(self, index):
        """Data: Resolve one recording, preserving duplicate-reference identity.

        Example:
            raw = session.mne.getRawAt(0)
        """
        if type(index) is not int: raise TypeError("Raw index must be an integer")
        if not self.lazyIsPending("raws"): return self.raws[index]

        backing = self._lazyRuntime().pending["raws"]
        if not isinstance(backing, pglMNERawsBacking):
            raise TypeError("raws requires pglMNERawsBacking")

        count = len(backing.backings)
        if index < 0: index += count
        if index < 0 or index >= count: raise IndexError("Raw index is out of range")

        if index not in self._rawCache:
            reference = backing.backings[index]

            # Duplicate list entries point to the same backing object.
            for cachedIndex, raw in list(self._rawCache.items()):
                if backing.backings[cachedIndex] is reference:
                    self._rawCache[index] = raw
                    return raw

            import mne
            raw = pglMNEIO.loadRaw(reference)
            if not isinstance(raw, mne.io.BaseRaw):
                raise TypeError("Raw loader did not return an MNE BaseRaw")
            self._rawCache[index] = raw

        return self._rawCache[index]

    def _loadRaws(self, backing):
        """Resolve the collection, reusing individually loaded Raw objects."""
        if not isinstance(backing, pglMNERawsBacking):
            raise TypeError("raws requires pglMNERawsBacking")
        return [self.getRawAt(index) for index in range(len(backing.backings))]
    
    @property
    def raw(self):
        """Data: Return current Raw, or resolve only the sole recording in raws.

        Example:
            raw = session.mne.raw
        """
        raw = self._raw
        if raw is not None: return raw

        if self.lazyIsPending("raws"):
            backing = self._lazyRuntime().pending["raws"]
            if not isinstance(backing, pglMNERawsBacking):
                raise TypeError("raws requires pglMNERawsBacking")
            count = len(backing.backings)
        else:
            count = len(self.raws)

        if count == 1:
            self._raw = self.getRawAt(0)
            return self._raw

        if count:
            pglMessages.warning("There are multiple raws, run pglActions.mneConcatenate first")
        else:
            pglMessages.warning("No raws have been loaded")

        return None

    @raw.setter
    def raw(self, value):
        """Replace current Raw and cancel any pending current-Raw backing."""
        import mne

        if value is not None and not isinstance(value, mne.io.BaseRaw):
            raise TypeError(f"raw must be an mne.io.BaseRaw, got {type(value).__name__}")
        self._raw = value

    def _loadEvents(self, backing):
        return pglMNEIO.loadEvents(backing)

    def _saveEvents(self, value, destination):
        return pglMNEIO.saveEvents(value, destination.path, filesystem=destination.fs)

    def _loadEventsID(self, backing):
        return pglMNEIO.loadEventsID(backing)

    def _saveEventsID(self, value, destination):
        return pglMNEIO.saveEventsID(value, destination.path, filesystem=destination.fs)

    def _loadRaw(self, backing):
        if isinstance(backing, pglMNERawAliasBacking):
            return self.getRawAt(backing.index)
        return pglMNEIO.loadRaw(backing)
    def _loadEpochs(self, backing):
        return pglMNEIO.loadEpochs(backing)

    def _saveRaw(self, value, destination):
        return pglMNEIO.saveRaw(value, destination.path, filesystem=destination.fs)

    def _saveEpochs(self, value, destination):
        return pglMNEIO.saveEpochs(value, destination.path, filesystem=destination.fs)
        
    def _loadEvoked(self, backing):
        return pglMNEIO.loadEvoked(backing)

    def _saveEvoked(self, value, destination):
        return pglMNEIO.saveEvoked(value, destination.path, filesystem=destination.fs)

    def _loadICA(self, backing):
        return pglMNEIO.loadICA(backing)

    def _saveICA(self, value, destination):
        return pglMNEIO.saveICA(value, destination.path, filesystem=destination.fs)

    def _loadReport(self, backing):
        return pglMNEIO.loadReport(backing)

    def _saveReport(self, value, destination):
        return pglMNEIO.saveReport(value, destination.path, filesystem=destination.fs)
        
    def saveBundle(self, dataPath, filesystem=None):
        """Storage: Save the MEG/EEG recordings and metadata to a bundle directory.

        Used by pglDatabase when saving checkpoints; use session.saveSession() instead.
        """
        return pglMNEBundle.save(self, dataPath, filesystem=filesystem)

    @classmethod
    def loadBundle(cls, dataPath, filesystem=None, *, cacheDirectory, directLocalPolicy="materialize", verbose=False):
        """Storage: Restore MEG/EEG data from a bundle directory.

        Used by pglDatabase when loading checkpoints; use pglDatabase.loadSession() instead.
        """
        return pglMNEBundle.load(dataPath, filesystem=filesystem, cacheDirectory=cacheDirectory, directLocalPolicy=directLocalPolicy, verbose=verbose)
    
    def validatePicks(self, picks=None):
        """Sensors: Validate a single MNE selector or choose a plotting type automatically.

        None selects the first usable channel type in this order:
        mag, grad, eeg. Automatic selection excludes channels marked bad.

        Explicit strings retain the existing behavior:
        - Exact channel names take precedence over channel-type selectors.
        - Available channel-type selectors are accepted.
        - Partial sensor names are resolved through lookupSensor().

        Uses Raw channel metadata, without requesting numerical data.
        Resolving a deferred Raw field may still invoke its storage loader.

        Returns the resolved selector. Raises ValueError when unavailable.

        Example:
            picks = session.mne.validatePicks("mag")
        """
        import mne

        if picks is not None and (not isinstance(picks, str) or not picks.strip()):
            raise ValueError("picks must be a non-empty string, or None for automatic selection.")

        raw = self.raw

        if raw is None:
            raise ValueError("Cannot validate picks: no Raw object is available.")

        availableTypes = raw.get_channel_types(unique=True, only_data_chs=False)

        if picks is None:
            # Prefer magnetometers for the OPM workflow, then gradiometers,
            # then EEG. Do not automatically select auxiliary channels.
            for channelType in ("mag", "grad", "eeg"):
                megType = channelType if channelType in ("mag", "grad") else False
                channelIndices = mne.pick_types(raw.info, meg=megType, eeg=channelType == "eeg", exclude="bads")

                if len(channelIndices):
                    pglMessages.message(f"Automatically selected {channelType!r} channels.")
                    return channelType

            raise ValueError(f"No usable mag, grad, or eeg channels are available for automatic selection. Channels marked bad are excluded. Recorded channel types: {', '.join(availableTypes) or '(none)'}.")

        picks = picks.strip()

        # Preserve exact-name precedence, even if a channel's name happens to
        # overlap with a selector such as "mag" or "eeg".
        if picks in raw.ch_names:
            return picks

        if picks.lower() in availableTypes:
            return picks.lower()

        sensorName = self.lookupSensor(picks)

        if sensorName is not None:
            return sensorName

        raise ValueError(f"Invalid picks value {picks!r}. Available channel types: {', '.join(availableTypes)}. Use a full channel name, a resolvable partial sensor name, or None for automatic selection.")
    
    def isSensor(self, name):
        '''
        Sensors: Return True if the name matches one of the recording's sensors.

        Example:
            session.mne.isSensor("MEG0111")
        '''
        if self.lookupSensor(name, verbose=False) is not None:
            return True
        return False
        
    def validateSensors(self, names, *, checkEpochs=False, picks=None, excludeBads=True):
        """Sensors: Resolve sensor names and validate their availability.

        names accepts a string, a list/tuple of strings, or None.
        None and an empty collection return an empty list.

        Exact Raw channel names take precedence. Other names are resolved
        through lookupSensor(), using unique case-insensitive prefixes.

        checkEpochs=False validates against Raw.
        checkEpochs=True additionally requires each resolved sensor in Epochs.

        picks optionally restricts sensors to a channel type, such as mag,
        grad, or eeg. None means no channel-type restriction.
        excludeBads=True rejects sensors marked bad in the validation object.

        Returns unique full channel names in requested order.
        Raises ValueError for invalid selections.

        Reads channel metadata only, although resolving a deferred Raw or
        Epochs object may invoke its existing storage loader.

        Example:
            names = session.mne.validateSensors(["MEG0111", "MEG0112"])
        """
        if type(checkEpochs) is not bool or type(excludeBads) is not bool:
            raise ValueError("checkEpochs and excludeBads must be booleans.")

        if picks is not None:
            if not isinstance(picks, str) or not picks.strip():
                raise ValueError("picks must be a channel-type string or None.")

            picks = picks.strip().lower()

        if names is None:
            return []

        if isinstance(names, str):
            requestedNames = [names]
        elif isinstance(names, (list, tuple)):
            requestedNames = list(names)
        else:
            raise ValueError("Sensor names must be a string, a list/tuple of strings, or None.")

        if not requestedNames:
            return []

        raw = self.raw

        if raw is None:
            raise ValueError("Cannot validate sensors: no Raw object is available.")

        # Resolve Epochs only when explicitly requested.
        target = self.epochs if checkEpochs else raw
        targetName = "epochs" if checkEpochs else "raw"

        if target is None:
            raise ValueError(f"Cannot validate sensors: no {targetName} object is available.")

        rawNames = set(raw.ch_names)
        targetNames = set(target.ch_names)
        channelTypes = dict(zip(target.ch_names, target.get_channel_types()))
        availableTypes = sorted(set(channelTypes.values()))
        badNames = set(target.info["bads"])

        if picks is not None and picks not in availableTypes:
            raise ValueError(f"Channel type {picks!r} is not available in {targetName}. Available types: {', '.join(availableTypes) or '(none)'}.")

        resolvedNames = []
        invalidNames = []

        for name in requestedNames:
            if not isinstance(name, str) or not name.strip():
                invalidNames.append(f"{name!r}: expected a nonempty sensor name")
                continue

            requestedName = name.strip()

            # Preserve exact-name precedence. Prefix matching and ambiguity
            # handling remain centralized in lookupSensor().
            resolvedName = requestedName if requestedName in rawNames else self.lookupSensor(requestedName, verbose=False)

            if resolvedName is None:
                invalidNames.append(f"{requestedName!r}: no unique matching sensor")
                continue

            if resolvedName not in targetNames:
                invalidNames.append(f"{requestedName!r}: resolves to {resolvedName!r}, which is absent from {targetName}")
                continue

            if excludeBads and resolvedName in badNames:
                invalidNames.append(f"{resolvedName!r}: marked bad in {targetName}")
                continue

            if picks is not None and channelTypes[resolvedName] != picks:
                invalidNames.append(f"{resolvedName!r}: channel type is {channelTypes[resolvedName]!r}, not {picks!r}")
                continue

            # Deduplicate resolved names, not the original requests.
            if resolvedName not in resolvedNames:
                resolvedNames.append(resolvedName)

        if invalidNames:
            raise ValueError("Invalid sensor selection: " + "; ".join(invalidNames))

        return resolvedNames
    
    def lookupSensor(self, name, verbose=True):
        '''
        Sensors: Return the full sensor name matching a partial name, or None.
        
        Args:
            name (str): A parital name of a sensor like R401
            
        Returns:
            str of full name of sensor or None if no match, or no unique match

        Example:
            session.mne.lookupSensor("R401")
        '''

        if self.raw is None:
            pglMessages.warning(f"No raw is loaded")
            return None
        
        matchingChannels = [
            channelName
            for channelName in self.raw.ch_names
            if channelName.lower().startswith(name.lower())
        ]

        if not matchingChannels:
            if verbose: pglMessages.warning(f"no matching sensor to: {name}")
            return None

        if len(matchingChannels) > 1:
            if verbose: pglMessages.warning(f"Multiple channels start with {name!r}: {matchingChannels}")
            return None

        # return the match
        return(matchingChannels[0])
    
    def getDataMatrix(self, verbose=True, dropBadData=True):
        """Data: Return epochs as a pglEpochsDataMatrix, or None if import fails.

        Example:
            matrix = session.mne.getDataMatrix()
        """
        import mne

        if self.epochs is None:
            pglMessages.warning("Cannot create data matrix: no epochs have been loaded or created.")
            return None

        if not isinstance(self.epochs, mne.BaseEpochs):
            pglMessages.warning(f"Cannot create data matrix: expected MNE Epochs, got {type(self.epochs).__name__}.")
            return None

        if len(self.epochs.events) == 0:
            pglMessages.warning("Cannot create data matrix: no epochs are available.")
            return None

        try:
            epochs = self.epochs

            if not epochs.preload:
                # Load a copy to leave the source unchanged and defer threshold
                # rejection so fromEpochs can label bad trials before removing them.
                epochs = epochs.copy()
                rejectCriteria = epochs.reject
                flatCriteria = epochs.flat
                epochs.reject = None
                epochs.flat = None
                epochs.load_data(verbose=False)
                epochs.reject = rejectCriteria
                epochs.flat = flatCriteria

            return pglEpochsDataMatrix.fromEpochs(epochs, verbose=verbose, dropBadData=dropBadData)

        except (ValueError, TypeError, RuntimeError, OSError) as error:
            pglMessages.warning(f"Cannot create data matrix: {error}")
            return None

    def displayReport(self):
        """Report: Save the current report as temporary HTML and open it in a browser.

        Returns the HTML Path, or None if no report is attached.
        Resolves a lazily backed report when necessary.

        The temporary directory is retained so the browser can read/reload it.
        Each call creates a new directory; successful exports are not
        automatically removed by this method.

        Example:
            session.mne.displayReport()
        """
        import shutil
        from pathlib import Path
        from tempfile import mkdtemp

        report = self.report

        if report is None:
            pglMessages.warning("No MNE report is attached to this session.")
            return None

        directory = Path(mkdtemp(prefix="pgl-mne-report-"))
        filename = directory / "report.html"

        try:
            report.save(str(filename), overwrite=False, open_browser=True)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise

        return filename
    
################################################################
#   filename: pglMNEBundle.py
#    purpose: Save and lazily restore a complete pglMNE bundle
################################################################

import hashlib
import json
import math
import posixpath
import re
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fsspec.core import url_to_fs
from traitlets import HasTraits

from .pglLazyLoad import pglFsspecBacking
from .pglSerialize import pglSerialize, pglShouldReadTraitForSerialize


class pglMNEVerifiedBacking:
    """Single-payload backing with verification at field resolution."""

    def __init__(self, filesystem, path, identity):
        self.fs = filesystem
        self.path = path
        self.identity = dict(identity)

    @contextmanager
    def open(self, mode="rb", **kwargs):
        if mode != "rb": raise ValueError("Verified payload backing supports rb only")

        # Underlying checkpoint-filesystem verification remains active.
        with self.fs.open(self.path, "rb") as source:
            content = source.read(self.identity["size_bytes"] + 1)

        actual = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        }
        expected = {key: self.identity[key] for key in actual}
        if actual != expected: raise ValueError(f"Payload integrity mismatch: {self.path}")

        with BytesIO(content) as stream:
            yield stream


class pglMNEBundle:
    """Object-bundle persistence; no database registration or atomic publication."""

    contract = "pgl.mne.bundle.v1"
    fields = ("epochs", "events", "eventsID", "evoked", "ica", "report")
    formats = {
        "raw": "fif",
        "epochs": "fif",
        "events": "npy",
        "eventsID": "parquet",
        "evoked": "fif",
        "ica": "fif",
        "report": "hdf5",
    }

    @classmethod
    def _metadataNames(cls, obj):
        payloadNames = {"raws", "_raw", *cls.fields}
        return sorted(
            name for name, trait in obj.traits().items()
            if name not in payloadNames and trait.metadata.get("serialize", True) is not False
        )

    @classmethod
    def _checkMetadata(cls, value, active=None):
        """Reject unsupported metadata and cycles before using the PGL encoder."""
        if active is None: active = set()

        if isinstance(value, (Enum, Exception, datetime, Path)): return
        if value is None or isinstance(value, (str, bool, int)): return
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(float(value)): raise ValueError("Nonfinite metadata numbers are not supported")
            return
        if isinstance(value, np.integer): return
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biufUS":
                raise TypeError(f"Unsupported metadata array dtype: {value.dtype}")
            if value.dtype.kind == "f" and not np.isfinite(value).all():
                raise ValueError("Nonfinite metadata arrays are not supported")
            return

        identity = id(value)
        if identity in active: raise ValueError("Circular metadata cannot be preserved")
        active.add(identity)

        try:
            if isinstance(value, pglSerialize):
                children = value.toJSONdict()
            elif isinstance(value, HasTraits):
                children = {
                    name: getattr(value, name)
                    for name in value.traits()
                    if pglShouldReadTraitForSerialize(value, name)
                }
            elif isinstance(value, SimpleNamespace):
                children = vars(value)
            elif isinstance(value, dict):
                children = value
            elif isinstance(value, (list, tuple)):
                for child in value: cls._checkMetadata(child, active)
                return
            else:
                raise TypeError(f"Unsupported metadata type: {type(value).__name__}")

            for name, child in children.items():
                if not isinstance(name, str): raise TypeError("Metadata dictionary keys must be strings")
                cls._checkMetadata(child, active)
        finally:
            active.remove(identity)

    @classmethod
    def _encodeMetadata(cls, metadata):
        value = SimpleNamespace(**metadata)
        cls._checkMetadata(value)
        text = pglSerialize.toJSON(value)

        # Detect dropped fields or permissive restoration changing the record.
        restored = pglSerialize.fromJSON(text)
        if not isinstance(restored, SimpleNamespace):
            raise ValueError("Metadata did not restore as a namespace")
        cls._checkMetadata(restored)
        if pglSerialize.toJSON(restored) != text:
            raise ValueError("Metadata did not survive its PGL codec round trip")

        return text

    @staticmethod
    def _validatePath(name):
        if not isinstance(name, str) or not name:
            raise ValueError("Missing bundle path")
        if any(
            part in ("", ".", "..") or re.fullmatch(r"[A-Za-z0-9_.-]+", part) is None
            for part in name.split("/")
        ):
            raise ValueError(f"Unsafe bundle path: {name!r}")

    @classmethod
    def _validateDescriptor(cls, descriptor):
        expectedFields = {"contract", "metadata", "raws", "currentRaw", "fields", "resources"}
        if not isinstance(descriptor, dict) or set(descriptor) != expectedFields:
            raise ValueError("Invalid MNE bundle descriptor fields")
        if descriptor["contract"] != cls.contract: raise ValueError("Unsupported MNE bundle contract")
        if not isinstance(descriptor["metadata"], str): raise ValueError("Invalid metadata record")
        if not isinstance(descriptor["raws"], list): raise ValueError("Invalid Raw references")
        if not isinstance(descriptor["fields"], dict) or set(descriptor["fields"]) != set(cls.fields):
            raise ValueError("Invalid analysis-field references")
        if not isinstance(descriptor["resources"], dict): raise ValueError("Invalid resource table")

        resources = descriptor["resources"]
        used = set()

        def checkReference(reference, kind, allowNone=False):
            if reference is None and allowNone: return
            if not isinstance(reference, str) or reference not in resources:
                raise ValueError("Unknown resource reference")
            if resources[reference]["kind"] != kind:
                raise ValueError(f"Resource kind mismatch: {reference}")
            used.add(reference)

        for resourceID, resource in resources.items():
            if not isinstance(resourceID, str) or re.fullmatch(r"r[0-9]{6}", resourceID) is None:
                raise ValueError("Invalid resource ID")
            if not isinstance(resource, dict) or set(resource) != {"kind", "format", "root", "entrypoint", "files"}:
                raise ValueError("Invalid resource record")

            kind = resource["kind"]
            if kind not in cls.formats or resource["format"] != cls.formats[kind]:
                raise ValueError("Invalid resource format")
            if resource["root"] != f"objects/{resourceID}":
                raise ValueError("Invalid resource root")

            cls._validatePath(resource["entrypoint"])
            records = resource["files"]
            if not isinstance(records, list) or not records:
                raise ValueError("Missing resource files")

            names = []
            for record in records:
                if not isinstance(record, dict) or set(record) != {"name", "sha256", "size_bytes"}:
                    raise ValueError("Invalid file identity")
                cls._validatePath(record["name"])
                if not isinstance(record["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None:
                    raise ValueError("Invalid SHA256")
                if type(record["size_bytes"]) is not int or not 0 <= record["size_bytes"] <= 9223372036854775807:
                    raise ValueError("Invalid file size")
                names.append(record["name"])

            if names != sorted(set(names)): raise ValueError("Resource files must be unique and sorted")
            if resource["entrypoint"] not in names: raise ValueError("Missing entrypoint")
            if kind not in ("raw", "epochs") and names != [resource["entrypoint"]]:
                raise ValueError("Expected a single-file analysis resource")

        for reference in descriptor["raws"]: checkReference(reference, "raw")
        checkReference(descriptor["currentRaw"], "raw", allowNone=True)
        for name, reference in descriptor["fields"].items():
            checkReference(reference, name, allowNone=True)
        if used != set(resources): raise ValueError("Unreferenced resources in descriptor")

    @classmethod
    def save(cls, obj, dataPath, filesystem=None):
        """Save current contents; write descriptor last. Partial output may remain."""
        import mne

        if type(obj) is not pglMNE:
            raise TypeError("This bundle contract supports pglMNE, not subclasses")
        if dataPath is None or not str(dataPath).strip():
            raise ValueError("A destination is required")

        if filesystem is None: filesystem, destination = url_to_fs(str(dataPath))
        else: destination = str(dataPath)
        if filesystem.exists(destination): raise FileExistsError(destination)

        metadata = {name: getattr(obj, name) for name in cls._metadataNames(obj)}
        metadataText = cls._encodeMetadata(metadata)

        # Do not use obj.raw: its convenience fallback can create an alias.
        raws = list(obj.raws)
        currentRaw = obj._raw
        values = {name: getattr(obj, name) for name in cls.fields}

        for raw in raws + ([] if currentRaw is None else [currentRaw]):
            if not isinstance(raw, mne.io.BaseRaw):
                raise TypeError("Raw references must contain BaseRaw objects")

        descriptor = {
            "contract": cls.contract,
            "metadata": metadataText,
            "raws": [],
            "currentRaw": None,
            "fields": {},
            "resources": {},
        }
        rawIDs = {}

        filesystem.makedirs(destination, exist_ok=False)
        filesystem.makedirs(posixpath.join(destination, "objects"), exist_ok=True)

        def saveResource(kind, value):
            resourceID = f"r{len(descriptor['resources']):06d}"
            relativeRoot = f"objects/{resourceID}"
            target = posixpath.join(destination, relativeRoot)

            if kind == "raw":
                bundle = pglMNEIO.saveRaw(value, target, filesystem=filesystem)
            else:
                bundle = obj.lazySaveField(kind, pglFsspecBacking(filesystem, target))

            descriptor["resources"][resourceID] = {**bundle, "root": relativeRoot}
            return resourceID

        def saveRawReference(raw):
            if id(raw) not in rawIDs: rawIDs[id(raw)] = saveResource("raw", raw)
            return rawIDs[id(raw)]

        descriptor["raws"] = [saveRawReference(raw) for raw in raws]
        if currentRaw is not None:
            descriptor["currentRaw"] = saveRawReference(currentRaw)

        for name, value in values.items():
            descriptor["fields"][name] = None if value is None else saveResource(name, value)

        cls._validateDescriptor(descriptor)
        content = json.dumps(descriptor, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
        path = posixpath.join(destination, "mne.json")

        with filesystem.open(path, "xb") as target:
            if target.write(content) != len(content):
                raise OSError("Incomplete MNE descriptor write")

        with filesystem.open(path, "rb") as stored:
            if stored.read(len(content) + 1) != content:
                raise ValueError("MNE descriptor verification failed")

        return destination, descriptor

    @classmethod
    def load(cls, dataPath, filesystem=None, *, cacheDirectory, directLocalPolicy="materialize", maxDescriptorBytes=16 * 1024 * 1024, verbose=False):
        """Restore metadata/backing, using current defaults for missing metadata fields."""
        if directLocalPolicy not in ("materialize", "immutable"):
            raise ValueError("directLocalPolicy must be 'materialize' or 'immutable'")

        if cacheDirectory is None or not str(cacheDirectory).strip():
            raise ValueError("An explicit caller-owned cache directory is required")

        if type(maxDescriptorBytes) is not int or maxDescriptorBytes <= 0:
            raise ValueError("Invalid descriptor size limit")

        if filesystem is None:
            filesystem, root = url_to_fs(str(dataPath))
        else:
            root = str(dataPath)

        with filesystem.open(posixpath.join(root, "mne.json"), "rb") as source:
            content = source.read(maxDescriptorBytes + 1)

        if len(content) > maxDescriptorBytes:
            raise ValueError("MNE descriptor exceeds size limit")

        descriptor = json.loads(content)
        cls._validateDescriptor(descriptor)

        # ------------------------------------------------------------------
        # Restore and verify the serialized metadata before applying defaults.
        # ------------------------------------------------------------------
        metadata = pglSerialize.fromJSON(descriptor["metadata"])

        if not isinstance(metadata, SimpleNamespace):
            raise ValueError("Invalid metadata namespace")

        savedMetadata = vars(metadata)

        if cls._encodeMetadata(savedMetadata) != descriptor["metadata"]:
            raise ValueError("Metadata restoration changed its encoded contents")

        # ------------------------------------------------------------------
        # Permit missing fields, but reject unknown saved fields.
        # ------------------------------------------------------------------
        obj = pglMNE()

        supportedNames = set(cls._metadataNames(obj))
        savedNames = set(savedMetadata)

        missingNames = supportedNames - savedNames
        unknownNames = savedNames - supportedNames

        if unknownNames:
            raise ValueError(f"Checkpoint contains unsupported pglMNE metadata fields: {sorted(unknownNames)}. An explicit schema migration is required.")

        # Assignment errors propagate rather than being logged and ignored.
        for name, value in savedMetadata.items():
            obj.set_trait(name, value)

        # Access missing fields to initialize any lazy trait defaults.
        # Do not replace saved values, including explicitly saved None values.
        for name in sorted(missingNames):
            getattr(obj, name)

            if verbose:
                pglMessages.message(f"pglMNE checkpoint is missing metadata field {name!r}; adding it using the current class default.")

        # Verify only saved fields: the newly defaulted fields were not part
        # of the original serialized metadata.
        restoredMetadata = {name: getattr(obj, name) for name in savedMetadata}

        if cls._encodeMetadata(restoredMetadata) != descriptor["metadata"]:
            raise ValueError("Metadata assignment changed stored values")

        # ------------------------------------------------------------------
        # Restore lazy payload backings without reading analysis payloads.
        # ------------------------------------------------------------------
        obj.raws = []
        obj._raw = None

        for name in cls.fields:
            obj.set_trait(name, None)

        backings = {}

        for resourceID, resource in descriptor["resources"].items():
            resourceRoot = posixpath.join(root, resource["root"])

            if resource["kind"] in ("raw", "epochs"):
                backings[resourceID] = pglMNEBundleBacking(filesystem, {**resource, "root": resourceRoot}, cacheDirectory, directLocalPolicy=directLocalPolicy)
            else:
                backings[resourceID] = pglMNEVerifiedBacking(filesystem, posixpath.join(resourceRoot, resource["entrypoint"]), resource["files"][0])

        rawReferences = descriptor["raws"]
        obj.lazyBind("raws", pglMNERawsBacking([backings[key] for key in rawReferences]), replace=True)

        current = descriptor["currentRaw"]

        if current is not None:
            backing = pglMNERawAliasBacking(rawReferences.index(current)) if current in rawReferences else backings[current]
            obj.lazyBind("_raw", backing, replace=True)

        for name, reference in descriptor["fields"].items():
            if reference is not None:
                obj.lazyBind(name, backings[reference], replace=True)

        return obj
                                                                                 
################################################################
#   filename: pglMNEIO.py
#    purpose: Format-specific MNE bundle I/O through fsspec
################################################################

import hashlib
import posixpath
from pathlib import Path
from tempfile import TemporaryDirectory

from fsspec.core import url_to_fs


class pglMNEIO:
    """Standalone FIF bundle writers, not checkpoint registration."""

    @staticmethod
    def _fileIdentity(fileHandle):
        digest = hashlib.sha256()
        size = 0

        while True:
            block = fileHandle.read(1024 * 1024)
            if not block: break
            digest.update(block)
            size += len(block)

        return {"sha256": digest.hexdigest(), "size_bytes": size}

    @classmethod
    def saveRaw(cls, raw, dataPath, filesystem=None, *, splitSize="2GB", bufferSizeSec=1.0):
        """Save a copy of current Raw contents as a verified FIF bundle."""
        import mne

        if not isinstance(raw, mne.io.BaseRaw): raise TypeError("raw must be an MNE BaseRaw")

        return cls._saveFif(
            raw,
            dataPath,
            filesystem,
            kind="raw",
            entrypoint="data_raw.fif",
            saveOptions={"split_size": splitSize, "buffer_size_sec": bufferSizeSec},
        )

    @classmethod
    def saveEpochs(cls, epochs, dataPath, filesystem=None, *, splitSize="2GB"):
        """Save a copy of current Epochs contents as a verified FIF bundle."""
        import mne

        if not isinstance(epochs, mne.BaseEpochs): raise TypeError("epochs must be an MNE BaseEpochs")

        return cls._saveFif(
            epochs,
            dataPath,
            filesystem,
            kind="epochs",
            entrypoint="data-epo.fif",
            saveOptions={"split_size": splitSize},
        )

    @classmethod
    def _saveFif(cls, value, dataPath, filesystem, *, kind, entrypoint, saveOptions):
        """Stage locally, transfer all files, and verify stored bytes.

        Returns a resource description with relative filenames.
        Failed transfers may leave partial destination output.
        """
        if dataPath is None or not str(dataPath).strip():
            raise ValueError("A destination directory is required")

        if filesystem is None:
            filesystem, destination = url_to_fs(str(dataPath))
        else:
            destination = str(dataPath)

        if filesystem.exists(destination):
            raise FileExistsError(f"MNE bundle destination already exists: {destination}")

        with TemporaryDirectory(prefix="pgl-mne-write-") as temporaryDirectory:
            localRoot = Path(temporaryDirectory)
            localEntry = localRoot / entrypoint

            # Protect the caller from save-time modifications.
            # For preloaded objects, copy() may duplicate data in RAM.
            working = value.copy()
            working.save(str(localEntry), fmt="double", overwrite=False, verbose=False, **saveOptions)

            if not localEntry.is_file():
                raise RuntimeError(f"MNE did not create the expected entrypoint: {entrypoint}")

            localFiles = sorted(path for path in localRoot.rglob("*") if path.is_file())
            records = []

            for localPath in localFiles:
                if localPath.is_symlink(): raise ValueError("Unexpected symlink in staged MNE bundle")
                with localPath.open("rb") as fileHandle: identity = cls._fileIdentity(fileHandle)
                records.append({"name": localPath.relative_to(localRoot).as_posix(), **identity})

            # MNE encoding must succeed before creating remote output.
            filesystem.makedirs(destination, exist_ok=False)

            for record in records:
                localPath = localRoot / record["name"]
                targetPath = posixpath.join(destination, record["name"])
                parentPath = posixpath.dirname(targetPath)
                if parentPath != destination: filesystem.makedirs(parentPath, exist_ok=True)

                with localPath.open("rb") as source, filesystem.open(targetPath, "xb") as target:
                    while True:
                        block = source.read(1024 * 1024)
                        if not block: break
                        if target.write(block) != len(block):
                            raise OSError(f"Incomplete MNE payload write: {targetPath}")

                with filesystem.open(targetPath, "rb") as stored:
                    actual = cls._fileIdentity(stored)

                expected = {key: record[key] for key in ("sha256", "size_bytes")}
                if actual != expected:
                    raise ValueError(f"MNE payload verification failed: {targetPath}")

        return {
            "kind": kind,
            "format": "fif",
            "root": destination,
            "entrypoint": entrypoint,
            "files": records,
        }
        
    @staticmethod
    def _validateFifBundle(backing):
        """Validate the resource description without accessing storage."""
        import re

        bundle = backing.bundle

        if bundle.get("format") != "fif":
            raise ValueError("Expected FIF format")
        if bundle.get("kind") not in ("raw", "epochs"):
            raise ValueError("Unknown FIF bundle kind")

        root = bundle.get("root")
        records = bundle.get("files")
        entrypoint = bundle.get("entrypoint")

        if not isinstance(root, str) or not root:
            raise ValueError("Missing bundle root")
        if not isinstance(records, list) or not records:
            raise ValueError("Missing bundle files")

        def validateName(name):
            if not isinstance(name, str) or not name:
                raise ValueError("Invalid bundle filename")

            if any(
                part in ("", ".", "..")
                or re.fullmatch(r"[A-Za-z0-9_.-]+", part) is None
                for part in name.split("/")
            ):
                raise ValueError(f"Unsafe bundle filename: {name!r}")

        validateName(entrypoint)
        names = set()

        for record in records:
            if not isinstance(record, dict):
                raise ValueError("Invalid FIF file record")

            name = record.get("name")
            validateName(name)

            if name in names:
                raise ValueError(f"Duplicate bundle filename: {name!r}")
            names.add(name)

            size = record.get("size_bytes")
            digest = record.get("sha256")

            if type(size) is not int or not 0 <= size <= 9223372036854775807:
                raise ValueError(f"Invalid bundle file size: {name!r}")

            if (
                not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            ):
                raise ValueError(f"Invalid bundle SHA256: {name!r}")

        if entrypoint not in names:
            raise ValueError("Entrypoint is not listed in bundle files")

        return bundle

    @staticmethod
    def _localBundlePaths(backing):
        """Resolve eligible local paths without reading payload bytes."""
        from pathlib import Path
        from fsspec.implementations.local import LocalFileSystem

        resolver = getattr(backing.fs, "localBundlePaths", None)
        if callable(resolver):
            return resolver(backing.bundle["root"], backing.bundle["files"])

        # Explicit support for ordinary local fsspec storage.
        # Other wrappers must provide their own identity-aware resolver.
        if type(backing.fs) is not LocalFileSystem:
            return None

        paths = {}

        for record in backing.bundle["files"]:
            source = Path(
                backing.fs._strip_protocol(
                    posixpath.join(backing.bundle["root"], record["name"])
                )
            ).expanduser()

            if source.is_symlink():
                return None

            source = source.resolve()
            if not source.is_file():
                return None

            paths[record["name"]] = source

        return paths

    @classmethod
    def _verifyLocalFifFiles(cls, backing, paths):
        """Hash actual local files without making a temporary payload copy."""
        import stat

        for record in backing.bundle["files"]:
            path = paths[record["name"]]

            with path.open("rb") as source:
                import os
                details = os.fstat(source.fileno())

                if not stat.S_ISREG(details.st_mode):
                    raise ValueError(f"FIF payload is not a regular file: {path}")

                if details.st_size != record["size_bytes"]:
                    raise ValueError(f"FIF payload size mismatch: {path}")

                actual = cls._fileIdentity(source)

            expected = {
                key: record[key]
                for key in ("sha256", "size_bytes")
            }
            if actual != expected:
                raise ValueError(f"FIF payload integrity mismatch: {path}")

    @staticmethod
    def _directFifLayoutCompatible(backing, paths):
        """Audit forward split references after all bundle files are verified.

        MNE follows NEXT references from the entrypoint. PREV references may
        contain obsolete absolute staging paths and are not traversal targets.
        Conservatively supports flat bundles with relative NEXT filenames.
        """
        import numpy as np
        import posixpath

        try:
            from mne._fiff.open import fiff_open
            from mne._fiff.tree import dir_tree_find
            from mne._fiff.tag import read_tag
            from mne._fiff.constants import FIFF
        except ImportError:
            try:
                from mne.io.open import fiff_open
                from mne.io.tree import dir_tree_find
                from mne.io.tag import read_tag
                from mne.io.constants import FIFF
            except ImportError:
                return False

        names = set(paths)
        if any("/" in name for name in names): return False
        if len({path.parent for path in paths.values()}) != 1: return False
        if any(path.name != name for name, path in paths.items()): return False

        nextFiles = {}

        for name, path in paths.items():
            fid, tree, _ = fiff_open(path, preload=False, verbose=False)
            successors = []

            with fid:
                for node in dir_tree_find(tree, FIFF.FIFFB_REF):
                    role, referenceName = None, None

                    for entry in node.get("directory") or ():
                        if entry.kind == FIFF.FIFF_REF_ROLE: role = int(np.asarray(read_tag(fid, entry.pos).data).item())
                        elif entry.kind == FIFF.FIFF_REF_FILE_NAME: referenceName = read_tag(fid, entry.pos).data

                    # Backward references are not followed from the entrypoint.
                    if role == FIFF.FIFFV_ROLE_PREV_FILE: continue
                    if role != FIFF.FIFFV_ROLE_NEXT_FILE: return False

                    # Every forward target must be a verified sibling file.
                    if not isinstance(referenceName, str): return False
                    if posixpath.basename(referenceName) != referenceName or "\\" in referenceName or referenceName not in names: return False
                    successors.append(referenceName)

            if len(successors) > 1: return False
            nextFiles[name] = successors[0] if successors else None

        # Reject cycles and bundles with members outside the forward chain.
        visited, current = set(), backing.bundle["entrypoint"]

        while current is not None:
            if current in visited: return False
            visited.add(current)
            current = nextFiles[current]

        return visited == names

    @classmethod
    def _resolveFifBundle(cls, backing):
        """Return (entrypoint, strategy); publish neither as a cached reader."""
        cls._validateFifBundle(backing)

        if backing.directLocalPolicy == "immutable":
            paths = cls._localBundlePaths(backing)

            if paths is not None:
                # Integrity failure is NOT an eligibility failure.
                # In particular, do not catch it and materialize instead.
                cls._verifyLocalFifFiles(backing, paths)

                if cls._directFifLayoutCompatible(backing, paths):
                    return (
                        str(paths[backing.bundle["entrypoint"]]),
                        "direct-local",
                    )

        return cls._materializeFifBundle(backing), "materialized"

    @classmethod
    def _localFifPath(cls, backing):
        """Resolve an explicit local reference or a verified FIF bundle."""
        if isinstance(backing, pglMNEBundleBacking):
            return cls._resolveFifBundle(backing)[0]

        protocols = backing.fs.protocol
        protocols = (
            {protocols} if isinstance(protocols, str) else set(protocols)
        )
        if not protocols.intersection({"file", "local"}):
            raise NotImplementedError(
                "Remote FIF requires pglMNEBundleBacking "
                "with an explicit local cache"
            )

        return str(backing.fs._strip_protocol(backing.path))

    @classmethod
    def _loadFif(cls, backing, *, kind):
        """Verify first; record successful initialization only after MNE opens."""
        import mne

        isBundle = isinstance(backing, pglMNEBundleBacking)

        if isBundle:
            # A previous resolved filename is not proof of present integrity.
            # Normal repeated field access is cached by the lazy-load owner.
            backing._localEntrypoint = None
            backing._localStrategy = None

            if backing.bundle.get("kind") != kind:
                raise ValueError(f"Expected a {kind} FIF bundle")

            path, strategy = cls._resolveFifBundle(backing)
        else:
            path = cls._localFifPath(backing)
            strategy = None

        if kind == "raw":
            value = mne.io.read_raw_fif(
                path,
                preload=False,
                on_split_missing="raise",
                verbose=False,
            )
        else:
            value = mne.read_epochs(path, preload=False, verbose=False)

        if isBundle:
            backing._localEntrypoint = path
            backing._localStrategy = strategy

        return value

    @classmethod
    def loadRaw(cls, backing):
        return cls._loadFif(backing, kind="raw")

    @classmethod
    def loadEpochs(cls, backing):
        return cls._loadFif(backing, kind="epochs")

    @classmethod
    def _materializeFifBundle(cls, backing):
        """Create a verified bundle using shared cached objects and hard links.

        Original storage payloads are never hard-linked into this cache.
        Successful cache objects and bundles remain caller-owned.
        """
        from .pglSession import pglMNECache

        cls._validateFifBundle(backing)
        return pglMNECache.materialize(backing)

    @classmethod
    def _saveBytesBundle(cls, content, dataPath, filesystem, *, kind, formatName, entrypoint):
        """Write and verify one encoded payload in a fresh bundle directory."""
        import hashlib
        import posixpath
        from fsspec.core import url_to_fs

        if dataPath is None or not str(dataPath).strip():
            raise ValueError("A destination directory is required")

        if filesystem is None:
            filesystem, destination = url_to_fs(str(dataPath))
        else:
            destination = str(dataPath)

        if filesystem.exists(destination):
            raise FileExistsError(f"Bundle destination already exists: {destination}")

        identity = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        }

        filesystem.makedirs(destination, exist_ok=False)
        targetPath = posixpath.join(destination, entrypoint)

        with filesystem.open(targetPath, "xb") as target:
            if target.write(content) != len(content):
                raise OSError(f"Incomplete payload write: {targetPath}")

        with filesystem.open(targetPath, "rb") as stored:
            if cls._fileIdentity(stored) != identity:
                raise ValueError(f"Payload verification failed: {targetPath}")

        return {
            "kind": kind,
            "format": formatName,
            "root": destination,
            "entrypoint": entrypoint,
            "files": [{"name": entrypoint, **identity}],
        }

    @staticmethod
    def _validateEvents(events):
        import numpy as np

        if not isinstance(events, np.ndarray):
            raise TypeError("events must be a NumPy array")
        if events.ndim != 2 or events.shape[1] != 3:
            raise ValueError("events must have shape (nEvents, 3)")
        if events.dtype.kind not in ("i", "u"):
            raise TypeError("events must have an integer dtype")

    @classmethod
    def saveEvents(cls, events, dataPath, filesystem=None):
        """Preserve the canonical integer events array without pickle."""
        from io import BytesIO
        import numpy as np

        cls._validateEvents(events)
        buffer = BytesIO()
        np.save(buffer, events, allow_pickle=False)

        return cls._saveBytesBundle(
            buffer.getvalue(), dataPath, filesystem,
            kind="events", formatName="npy", entrypoint="events.npy",
        )

    @classmethod
    def loadEvents(cls, backing):
        """Read through the supplied filesystem, including its integrity checks."""
        from io import BytesIO
        import numpy as np

        with backing.open("rb") as source: content = source.read()
        events = np.load(BytesIO(content), allow_pickle=False)
        cls._validateEvents(events)
        return events

    @staticmethod
    def _eventsIDDtypeRecord(dtype):
        """Record string/object representation; leave other dtypes to Parquet."""
        import numpy as np
        import pandas as pd

        if isinstance(dtype, pd.StringDtype):
            missingValue = dtype.na_value

            if missingValue is pd.NA:
                missingKind = "pd.NA"
            elif isinstance(missingValue, (float, np.floating)) and np.isnan(missingValue):
                missingKind = "nan"
            else:
                raise ValueError("Unsupported eventsID string missing-value representation")

            return {"kind": "string", "storage": dtype.storage, "na_value": missingKind}

        if pd.api.types.is_object_dtype(dtype):
            return {"kind": "object"}

        return {"kind": "native"}

    @staticmethod
    def _eventsIDDtypeFromRecord(record):
        """Decode a restricted dtype record without importing arbitrary types."""
        import numpy as np
        import pandas as pd

        if not isinstance(record, dict):
            raise ValueError("Invalid eventsID dtype metadata")

        if record == {"kind": "native"}:
            return None

        if record == {"kind": "object"}:
            return np.dtype("object")

        if set(record) != {"kind", "storage", "na_value"} or record["kind"] != "string":
            raise ValueError("Unsupported eventsID dtype metadata")

        if not isinstance(record["storage"], str):
            raise ValueError("Invalid eventsID string storage metadata")

        if record["na_value"] not in ("nan", "pd.NA"):
            raise ValueError("Unsupported eventsID string missing-value representation")

        missingValue = np.nan if record["na_value"] == "nan" else pd.NA
        return pd.StringDtype(storage=record["storage"], na_value=missingValue)

    @classmethod
    def _decodeEventsID(cls, content):
        """Decode eventsID and restore explicit per-column and axis dtypes.

        New files record object/StringDtype distinctions independently for
        every data column, the row index, and the column-name index.

        Other dtype representations remain governed by pandas/Parquet and
        must pass strict save-time roundtrip validation.
        """
        import json
        import pandas as pd
        import pyarrow.parquet as pq
        from io import BytesIO

        parquetMetadata = pq.read_schema(BytesIO(content)).metadata or {}
        encodedSchema = parquetMetadata.get(b"pgl.eventsID.schema.v2")

        if encodedSchema is None:
            # Compatibility with the earlier column-index-only metadata.
            legacyMetadata = parquetMetadata.get(b"pgl.eventsID.columns.v1")

            if legacyMetadata is None:
                return pd.read_parquet(BytesIO(content), engine="pyarrow")

            specification = json.loads(legacyMetadata.decode("utf-8"))
            columnsDtype = cls._eventsIDDtypeFromRecord(specification)

            if columnsDtype is None:
                raise ValueError("Invalid legacy eventsID column-index metadata")

            with pd.option_context("future.infer_string", False):
                restored = pd.read_parquet(BytesIO(content), engine="pyarrow")
                restored.columns = pd.Index(restored.columns.tolist(), dtype=columnsDtype, name=restored.columns.name)

            return restored

        schema = json.loads(encodedSchema.decode("utf-8"))

        if not isinstance(schema, dict) or set(schema) != {"version", "data", "index", "columns"}:
            raise ValueError("Invalid eventsID schema metadata")

        if type(schema["version"]) is not int or schema["version"] != 2:
            raise ValueError("Unsupported eventsID schema version")

        if not isinstance(schema["data"], list):
            raise ValueError("Invalid eventsID data-column metadata")

        dataDtypes = [cls._eventsIDDtypeFromRecord(record) for record in schema["data"]]
        indexDtype = cls._eventsIDDtypeFromRecord(schema["index"])
        columnsDtype = cls._eventsIDDtypeFromRecord(schema["columns"])

        with pd.option_context("future.infer_string", False):
            restored = pd.read_parquet(BytesIO(content), engine="pyarrow")

            if isinstance(restored.index, pd.MultiIndex) or isinstance(restored.columns, pd.MultiIndex):
                raise ValueError("eventsID schema v2 does not support MultiIndex axes")

            if len(dataDtypes) != len(restored.columns):
                raise ValueError("eventsID schema does not match the number of data columns")

            # Positional replacement avoids ambiguity and installs the actual
            # restored dtype rather than assigning into an existing dtype.
            for position, dtype in enumerate(dataDtypes):
                if dtype is not None:
                    restored.isetitem(position, restored.iloc[:, position].astype(dtype))

            if indexDtype is not None:
                restored.index = pd.Index(restored.index.tolist(), dtype=indexDtype, name=restored.index.name)

            if columnsDtype is not None:
                restored.columns = pd.Index(restored.columns.tolist(), dtype=columnsDtype, name=restored.columns.name)

        return restored

    @classmethod
    def saveEventsID(cls, eventsID, dataPath, filesystem=None):
        """Save eventsID with explicit string/object dtype metadata.

        Records dtype distinctions for data columns and both axes.
        Does not modify the caller's DataFrame.

        Other representations must survive the native Parquet roundtrip.
        Rejects unsupported/lossy results before writing the payload bundle.
        """
        import json
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq
        from io import BytesIO

        if not isinstance(eventsID, pd.DataFrame):
            raise TypeError("eventsID must be a pandas DataFrame")

        if isinstance(eventsID.index, pd.MultiIndex) or isinstance(eventsID.columns, pd.MultiIndex):
            raise ValueError("eventsID schema v2 does not support MultiIndex axes")

        if not eventsID.columns.is_unique or not all(isinstance(name, str) for name in eventsID.columns):
            raise ValueError("eventsID requires unique string column names")

        if eventsID.attrs:
            raise ValueError("eventsID.attrs persistence is not implemented; refusing to omit it")

        schema = {
            "version": 2,
            "data": [cls._eventsIDDtypeRecord(dtype) for dtype in eventsID.dtypes],
            "index": cls._eventsIDDtypeRecord(eventsID.index.dtype),
            "columns": cls._eventsIDDtypeRecord(eventsID.columns.dtype),
        }

        # Keep pandas' metadata for native dtypes and index reconstruction.
        # Add the explicit string/object distinctions pandas may otherwise infer.
        table = pa.Table.from_pandas(eventsID, preserve_index=None)
        metadata = dict(table.schema.metadata or {})
        metadata[b"pgl.eventsID.schema.v2"] = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
        table = table.replace_schema_metadata(metadata)

        buffer = BytesIO()
        pq.write_table(table, buffer, compression="snappy")
        content = buffer.getvalue()

        # Validate using precisely the same decoder as normal loading.
        restored = cls._decodeEventsID(content)

        try:
            pd.testing.assert_frame_equal(eventsID, restored, check_dtype=True, check_index_type=True, check_column_type=True, check_exact=True, check_categorical=True, check_flags=True)
        except AssertionError as error:
            raise ValueError(f"eventsID cannot be preserved exactly by this Parquet codec: {error}") from error

        return cls._saveBytesBundle(content, dataPath, filesystem, kind="eventsID", formatName="parquet", entrypoint="eventsID.parquet")

    @classmethod
    def loadEventsID(cls, backing):
        """Read verified eventsID bytes and restore the recorded schema."""
        with backing.open("rb") as source:
            content = source.read()

        return cls._decodeEventsID(content)
    
    @classmethod
    def _saveAnalysisObject(cls, value, dataPath, filesystem, *, kind):
        """Encode a copied MNE analysis object, then write a verified bundle."""
        from copy import deepcopy
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import mne

        specifications = {
            "evoked": (mne.Evoked, "data-ave.fif", "fif"),
            "ica": (mne.preprocessing.ICA, "data-ica.fif", "fif"),
            "report": (mne.Report, "report.h5", "hdf5"),
        }
        if kind not in specifications: raise ValueError(f"Unknown MNE analysis kind: {kind}")

        expectedClass, filename, formatName = specifications[kind]
        if not isinstance(value, expectedClass):
            raise TypeError(f"{kind} must be an instance of {expectedClass.__name__}")

        with TemporaryDirectory(prefix="pgl-mne-analysis-write-") as directory:
            path = Path(directory) / filename
            working = deepcopy(value) if kind == "report" else value.copy()

            if kind == "evoked":
                mne.write_evokeds(str(path), working, overwrite=False, verbose=False)
            elif kind == "ica":
                working.save(str(path), overwrite=False, verbose=False)
            else:
                working.save(str(path), overwrite=False, open_browser=False, verbose=False)

            if not path.is_file(): raise RuntimeError(f"MNE did not create {filename}")
            content = path.read_bytes()

        return cls._saveBytesBundle(
            content, dataPath, filesystem,
            kind=kind, formatName=formatName, entrypoint=filename,
        )

    @staticmethod
    def _loadAnalysisObject(backing, *, kind):
        """Read through backing storage, then eagerly reconstruct a native object."""
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import mne

        filenames = {
            "evoked": "data-ave.fif",
            "ica": "data-ica.fif",
            "report": "report.h5",
        }
        if kind not in filenames: raise ValueError(f"Unknown MNE analysis kind: {kind}")

        with backing.open("rb") as source: content = source.read()

        with TemporaryDirectory(prefix="pgl-mne-analysis-read-") as directory:
            path = Path(directory) / filenames[kind]
            path.write_bytes(content)

            if kind == "evoked":
                values = mne.read_evokeds(str(path), condition=None, proj=False, verbose=False)
                if len(values) != 1: raise ValueError("Expected exactly one Evoked object")
                return values[0]

            if kind == "ica":
                return mne.preprocessing.read_ica(str(path), verbose=False)

            return mne.open_report(str(path))

    @classmethod
    def saveEvoked(cls, value, dataPath, filesystem=None):
        return cls._saveAnalysisObject(value, dataPath, filesystem, kind="evoked")

    @classmethod
    def loadEvoked(cls, backing):
        return cls._loadAnalysisObject(backing, kind="evoked")

    @classmethod
    def saveICA(cls, value, dataPath, filesystem=None):
        return cls._saveAnalysisObject(value, dataPath, filesystem, kind="ica")

    @classmethod
    def loadICA(cls, backing):
        return cls._loadAnalysisObject(backing, kind="ica")

    @classmethod
    def saveReport(cls, value, dataPath, filesystem=None):
        return cls._saveAnalysisObject(value, dataPath, filesystem, kind="report")

    @classmethod
    def loadReport(cls, backing):
        return cls._loadAnalysisObject(backing, kind="report")

class pglMNERawsBacking:
    """Ordered backing references for individual Raw objects; opens nothing."""

    def __init__(self, backings):
        self.backings = tuple(backings)


class pglMNERawAliasBacking:
    """The current Raw refers to an entry in the owner's raws collection."""

    def __init__(self, index):
        if type(index) is not int or index < 0:
            raise ValueError("Raw alias index must be a nonnegative integer")
        self.index = index

##################################
# pglSession
##################################
class pglSession(pglActionable, pglHelp):
    """A working session: behavioral runs, MRI or MEG/EEG data, and its history.

    Help order: Load, Save, Information, Behavior, Actions, History and products,
    Scan/run matching, Attachments, Figures

    Load one with pglDatabase.loadSession(sessionID), or import behavioral
    data with pglActions.loadSession.
    """


    filesystem = Instance(AbstractFileSystem, allow_none=True, serialize=False, help="Filesystem for serialization")
    filesystemPrefix = Unicode(allow_none=True, default_value="", help="Filesystem protocol prefix", visible=False)
    sessionID = Int(default_value=None, allow_none=True, help="Most recently loaded or successfully saved database checkpoint ID", serialize=False)
    # Saved source identity is separate from the history baseline: raw saves
    # bind a checkpoint without asserting a new working-history boundary.
    _checkpointBinding = Dict(default_value={}, help="Storage-managed saved-checkpoint identity; not a dirty-state detector").tag(serialize=False)
    description = Unicode(default_value=None, allow_none=True, help="Checkpoint description carried forward by saveSession; an empty string clears it.", serialize=False)
    checkpointName = Unicode(default_value=None, allow_none=True, help="Short checkpoint label carried forward by saveSession; an empty string clears it.", serialize=False)
    checkpointSavedDateTime = Unicode(default_value=None, allow_none=True, help="Recorded checkpoint completion time as an ISO timestamp").tag(serialize=False)
    checkpointSavedTimezone = Unicode(default_value=None, allow_none=True, help="IANA timezone recorded by the checkpoint publisher; None means not recorded").tag(serialize=False)
    checkpointSavedBy = Unicode(default_value=None, allow_none=True, help="Database username associated with the checkpoint creator").tag(serialize=False)
    runs = List(Instance(pglRun), allow_none=True, help="List of behavioral runs")
    mne = Instance(pglMNE, allow_none=True, help="MEG/EEG data")
    mri = Instance(pglMRI, allow_none=True, default_value=None, help="MRI data", serialize=False)
    dataMatrices = Dict(default_value={}, help="Named scientific matrices owned by this working session; persisted explicitly through session checkpoint integration", serialize=False)
    derivedFiles = Dict(default_value={}, help="Named derived file attachments; persisted explicitly through session checkpoint integration", serialize=False)
    # Persisted explicitly through saveScanRunMatches(), not session checkpoints.
    scanRunCorrespondence = Dict(default_value=None,allow_none=True,help="Validated MRI scan UUID ↔ behavioral data UUID correspondence; None means not configured.",serialize=False)
    
    selectedFilesystem = Instance(AbstractFileSystem,allow_none=True,default_value=None,help="Filesystem used to load the selected behavioral runs", serialize=False)
  
    # Explicit labels apply only when there are no behavioral runs.
    # Checkpoint persistence will handle these explicitly rather than relying
    # on generic session serialization.
    _experimentName = Unicode(default_value=None, allow_none=True, help="Explicit experiment name for a session without behavioral runs").tag(serialize=False)
    _subjectID = Unicode(default_value=None, allow_none=True, help="Explicit subject ID for a session without behavioral runs").tag(serialize=False)

    def __init__(self, filesystem=None, filesystemPrefix="", runList=None):
        """Initialize a session and optionally attach behavioral run sources."""
        super().__init__()

        self.filesystem = filesystem
        self.filesystemPrefix = filesystemPrefix

        for runPath in (() if runList is None else runList):
            self.runs.append(pglRun(fullDataPath=runPath, filesystem=filesystem, filesystemPrefix=filesystemPrefix))

    @staticmethod
    def _normalizeSessionLabel(value, fieldName):
        """Normalize unset labels without concealing malformed values.

        None and whitespace-only strings mean unset.
        Nonempty strings retain their original contents.
        """
        if value is None:
            return None

        if not isinstance(value, str):
            raise TypeError(f"{fieldName} must be a string or None.")

        if any(character in value for character in ("\x00", "\n", "\r")):
            raise ValueError(f"{fieldName} must not contain NUL or newline characters.")

        return value if value.strip() else None

    def getSessionLabels(self, *, acquisition=False):
        """Information: Return experiment/subject labels without discarding run associations.

        Returns a new list of dictionaries:
            runIndex: behavioral run index, or None for an MNE-only session
            experimentName: string or None
            subjectID: string or None

        With behavioral runs:
            acquisition=False reads current run.experimentSettings.
            acquisition=True reads each saved experimentSettings.json through
            the run's filesystem, without replacing cached in-memory settings.

        Without behavioral runs:
            Reads the explicitly assigned session labels.

        Missing label fields become None. Unreadable/malformed settings and
        invalid label values raise; they are not treated as merely unset.

        Example:
            for label in session.getSessionLabels():
                print(label["runIndex"], label["subjectID"])
        """
        import json
        import posixpath

        if type(acquisition) is not bool:
            raise ValueError("acquisition must be a boolean.")

        runs = list(self.runs or [])

        if not runs:
            return [{"runIndex": None, "experimentName": self._normalizeSessionLabel(self._experimentName, "experimentName"), "subjectID": self._normalizeSessionLabel(self._subjectID, "subjectID")}]

        records = []

        for index, run in enumerate(runs):
            if acquisition:
                if run.filesystem is None or not run.fullDataPath:
                    raise ValueError(f"Run {index} has no saved acquisition source from which to read labels.")

                settingsPath = posixpath.join(run.fullDataPath, "experimentSettings.json")

                with run.filesystem.open(settingsPath, "rt", encoding="utf-8") as source:
                    settings = json.load(source)

                if not isinstance(settings, dict):
                    raise ValueError(f"Saved experiment settings must contain a JSON object: {settingsPath}")

                experimentName = settings.get("experimentName")
                subjectID = settings.get("subjectID")
            else:
                settings = run.experimentSettings

                if settings is None:
                    raise ValueError(f"Run {index} has no experimentSettings.")

                experimentName = getattr(settings, "experimentName", None)
                subjectID = getattr(settings, "subjectID", None)

            records.append({
                "runIndex": index,
                "experimentName": self._normalizeSessionLabel(experimentName, f"run {index} experimentName"),
                "subjectID": self._normalizeSessionLabel(subjectID, f"run {index} subjectID"),
            })

        return records

    @property
    def experimentName(self):
        """Information: Return the shared behavioral experiment name or explicit session name.

        Returns None if unset or if behavioral runs do not all agree.
        Use getSessionLabels() to inspect individual runs.

        Example:
            session.experimentName
        """
        if not self.runs:
            return self._experimentName

        values = {record["experimentName"] for record in self.getSessionLabels()}
        return next(iter(values)) if len(values) == 1 else None

    @experimentName.setter
    def experimentName(self, value):
        if self.runs:
            raise ValueError("For a behavioral session, experimentName is derived from each run.experimentSettings.experimentName. Set it there instead; saveRawSession() uses the saved acquisition settings.")

        self._experimentName = self._normalizeSessionLabel(value, "experimentName")

    @property
    def subjectID(self):
        """Information: Return the shared behavioral subject ID or explicit session subject.

        Returns None if unset or if behavioral runs do not all agree.
        Use getSessionLabels() to inspect individual runs.

        Example:
            session.subjectID   # None when runs disagree; see getSessionLabels()
        """
        if not self.runs:
            return self._subjectID

        values = {record["subjectID"] for record in self.getSessionLabels()}
        return next(iter(values)) if len(values) == 1 else None

    @subjectID.setter
    def subjectID(self, value):
        if self.runs:
            raise ValueError("For a behavioral session, subjectID is derived from each run.experimentSettings.subjectID. Set it there instead; saveRawSession() uses the saved acquisition settings.")

        self._subjectID = self._normalizeSessionLabel(value, "subjectID")

    # ==========================================================================
    def _applyLabelEdits(self, corrected, recorded):
        """Give a loaded session the experiment and subject its metadata edits make (pglDatabase.setSessionMetadata): each run's
        experimentSettings (or, without runs, the session's own labels) take the corrected value (corrected: the labels as the
        database corrects them, pgl_session_labels) where it differs from the one recorded (recorded), so everything that reads
        them (getSessionLabels, experimentName, subjectID, getBehaviorData, exports, a checkpoint saved from it) sees it. Only runs
        that differ are touched (their settings are read then). A saved behavioral matrix, which copies the old labels, is dropped,
        to be rebuilt when next asked for. Returns the run indices changed (None for a session without runs)."""
        if not isinstance(corrected, list) or not isinstance(recorded, list): return []
        before = {label.get("runIndex"): label for label in recorded if isinstance(label, dict)}
        runs = list(self.runs or [])
        changed = []
        for label in corrected:
            if not isinstance(label, dict): continue
            runIndex, old = label.get("runIndex"), before.get(label.get("runIndex"), {})
            fields = {field: label.get(field) for field in ("experimentName", "subjectID") if label.get(field) != old.get(field)}
            if not fields: continue
            if runIndex is None:
                if runs: continue
                for field, value in fields.items(): setattr(self, f"_{field}", self._normalizeSessionLabel(value, field))
            elif isinstance(runIndex, int) and 0 <= runIndex < len(runs) and runs[runIndex].experimentSettings is not None:
                for field, value in fields.items(): setattr(runs[runIndex].experimentSettings, field, value)
            else:
                continue
            changed.append(runIndex)
        if changed and "behavior" in (self.dataMatrices or {}):
            self.dataMatrices = {name: matrix for name, matrix in self.dataMatrices.items() if name != "behavior"}
        return changed

    @property
    def eye(self):
        """Information: The eye tracking of the session's runs (pglEye: traces and events by run, trial, segment or time, and their
        plots), or None when no run has eye tracking.

        Example:
            session.eye.print()
            saccades = session.eye.getEvents(0, "saccade")
        """
        from .pglEyeTracker import pglEye
        if not any(run._eyeTrackerFile() is not None for run in self.runs or []): return None
        eye = self.__dict__.get("_eyeData")
        if eye is None:
            eye = pglEye(self)
            self.__dict__["_eyeData"] = eye
        return eye

    # ================================================================
    def add(self, data):
        """Attachments: Attach supported modality contents independently of behavior.

        Example:
            from pgl.pglMRI import pglMRI
            session.add(pglMRI())
        """
        if isinstance(data, pglMNE):
            self.mne = data
        elif isinstance(data, pglMRI):
            self.mri = data
        else:
            pglMessages.warning(f"Unknown data type: {type(data).__name__}")

    def get(self, dataName):
        """Attachments: Return attached modality contents or the current MNE Raw.

        Example:
            raw = session.get("mneRaw")
        """
        if dataName.lower() == "mneraw":
            contents = self.get("mne")
            return contents.raw if contents is not None else None

        if dataName.lower() == "mne":
            if self.mne is not None:
                return self.mne

            pglMessages.warning("No mne data loaded", level=1)
            return None

        if dataName.lower() == "mri":
            if self.mri is not None:
                return self.mri

            pglMessages.warning("No MRI data loaded", level=1)
            return None

        if dataName.lower() == "eye":
            if self.eye is not None:
                return self.eye

            pglMessages.warning("No run has eye tracking", level=1)
            return None

        pglMessages.warning(f"Unknown data type: {dataName}")
        return None

    # +++++++++++++++++++++++++ saveRawSession ++++++++++++++++++++++++++++++
    def saveRawSession(self, *, settings=None, settingsName=None, backendID=None, storageOptions=None, sslRootCert=None, allowMissingMetadata=False, lockTimeoutSeconds=30.0, ioTimeoutSeconds=60, connectTimeoutSeconds=10, showDialog=True):
        """Save #2: Publish this session as a parentless acquisition checkpoint.

        Supports behavioral-only, MNE-only, and mixed sessions.

        Behavioral files/labels come from saved acquisition sources.
        MNE contents are serialized from their current state.
        Attached derived matrices are omitted without changing attachments.

        Missing labels warn and cancel unless allowMissingMetadata=True.
        Malformed settings and integrity errors are not bypassed.

        Runtime timeout options:
            lockTimeoutSeconds:
                Maximum contention wait for each advisory-lock acquisition.
                Does not set PostgreSQL's general SQL lock_timeout.
            ioTimeoutSeconds:
                Channel I/O timeout for PGL-owned inferred SFTP access.
                Does not limit total upload duration or change caller-owned
                source filesystems or explicit-URL backend configuration.
            connectTimeoutSeconds:
                PostgreSQL and PGL-owned SSH connection/setup timeout.
                Does not control remote configuration-file discovery.

        Defaults are 30, 60, and 10 seconds respectively.
        Overrides are not saved to PostgreSQL configuration.

        showDialog=True (default) also shows why a failed save failed in a
        dialog with an OK button; use False in scripts.

        Returns a completed/reused checkpoint ID, or None for rejection,
        cancellation, unavailable configuration, or handled operational failure.

        The database coordinator binds self.sessionID and saved source identity
        only after successful publication and connection cleanup.
        Deferred acquisition readers then use the checkpoint. Loaded data and
        working attachments are preserved.
        Does not bind a new history baseline or clear action history.

        SQL writes are transactional; payload writes are not.
        Failed saves can leave unregistered files.

        Example:
            session = pglActions.loadSession.execute()
            session.saveRawSession()
        """
        from .pglDatabase import pglDatabase

        if type(allowMissingMetadata) is not bool:
            raise ValueError("allowMissingMetadata must be a boolean.")

        sessionID = pglDatabase.saveRawSession(self, settings=settings, settingsName=settingsName, backendID=backendID, storageOptions=storageOptions, sslRootCert=sslRootCert, allowMissingMetadata=allowMissingMetadata, lockTimeoutSeconds=lockTimeoutSeconds, ioTimeoutSeconds=ioTimeoutSeconds, connectTimeoutSeconds=connectTimeoutSeconds, showDialog=showDialog)

        # Identity assignment belongs to the database coordinator, which
        # has the verified schema UUID and resolved source configuration.
        return sessionID

    # +++++++++++++++++++++++++ updateRawSession ++++++++++++++++++++++++++++
    def updateRawSession(self, *, replaces=None, settings=None, settingsName=None, backendID=None, storageOptions=None, sslRootCert=None, allowMissingMetadata=False, lockTimeoutSeconds=30.0, ioTimeoutSeconds=60, connectTimeoutSeconds=10, showDialog=True):
        """Save #3: Save this session, which gained runs or scans, as a new version of its raw checkpoint.

        The new raw checkpoint holds everything in the one it replaces plus
        the additions. Listings show the session by its latest version;
        earlier versions stay available for checkpoints derived from them.

        replaces defaults to the checkpoint this session was loaded from or
        saved to. Pass replaces=sessionID for a session loaded from disk.
        Other options (including showDialog) are as in saveRawSession().

        Returns the new checkpoint ID, the existing ID when nothing is new,
        or None when refused or not saved.

        Example:
            session = pglActions.loadSession.execute(fullDataPath=runPaths)
            session.updateRawSession(replaces=12)
        """
        from .pglDatabase import pglDatabase

        return pglDatabase.updateRawSession(self, replaces=replaces, settings=settings, settingsName=settingsName, backendID=backendID, storageOptions=storageOptions, sslRootCert=sslRootCert, allowMissingMetadata=allowMissingMetadata, lockTimeoutSeconds=lockTimeoutSeconds, ioTimeoutSeconds=ioTimeoutSeconds, connectTimeoutSeconds=connectTimeoutSeconds, showDialog=showDialog)

    def info(self):
        """Information #2: Return a dictionary describing the current working session.

        Includes checkpoint annotations and cached publication metadata.
        Does not query the database; publication metadata is restored by the
        database loader/save coordinator.

        Acquisition time is the earliest available run.data.startDateTime.
        Each run retains its own timestamp. Times are ISO-formatted strings,
        or None when unavailable.

        Resolves behavioral experimentSettings and data, which may load
        behavioral events. Does not load tasks, MNE/MRI payloads, or derived
        products. Does not resolve scan/run correspondence.

        Invalid acquisition timestamps raise. Mixing timezone-aware and
        timezone-naive acquisition timestamps raises rather than guessing
        their order. Naive timestamps are compared as recorded local times.

        Acquisition dates for MNE/MRI-only sessions are not extracted here.
        Returns new dictionaries/lists, not references to session collections.

        Example:
            information = session.info()
            information["runs"]
        """
        runs = list(self.runs or [])
        labels = self.getSessionLabels()

        runInformation = []
        acquisitionTimes = []

        for record in labels:
            runIndex = record["runIndex"]
            if runIndex is None: continue

            run = runs[runIndex]
            data = run.data
            startDateTime = data.startDateTime if data is not None else None
            acquisitionTime = self._parseStartDateTime(startDateTime, f"Run {runIndex}")
            if acquisitionTime is not None: acquisitionTimes.append(acquisitionTime)

            runInformation.append({
                **record,
                "fullDataPath": run.fullDataPath,
                "filesystemPrefix": run.filesystemPrefix,
                "acquisitionDateTime": acquisitionTime.isoformat() if acquisitionTime is not None else None,
            })

        acquisitionTime = self._earliestAcquisitionTime(acquisitionTimes)
        info = self._summaryInfo(labels, acquisitionTime.isoformat() if acquisitionTime is not None else None)
        info["runs"] = runInformation
        return info

    # ++++++++++++++++++++++++++++ _summaryInfo +++++++++++++++++++++++++++++
    def _summaryInfo(self, labels, acquisitionDateTime):
        """Build the info() dictionary from already-known labels and time.

        labels uses getSessionLabels() records. acquisitionDateTime is an ISO
        string or None. Touches no behavioral run contents, so loaders can
        build a header from verified checkpoint metadata. "runs" is empty;
        info() fills in per-run details.
        """
        protocol = getattr(self.filesystem, "protocol", None)
        if isinstance(protocol, (tuple, list)): protocol = list(protocol)

        # Preserve first-occurrence order and missing labels.
        experimentNames = list(dict.fromkeys(record["experimentName"] for record in labels))
        subjectIDs = list(dict.fromkeys(record["subjectID"] for record in labels))

        # A session without a checkpoint ID must not report stale attribution
        # if the caller has explicitly cleared its identity.
        hasCheckpoint = self.sessionID is not None

        return {
            "sessionID": self.sessionID,
            "checkpointName": self.checkpointName,
            "description": self.description,
            "checkpointSavedDateTime": self.checkpointSavedDateTime if hasCheckpoint else None,
            "checkpointSavedTimezone": self.checkpointSavedTimezone if hasCheckpoint else None,
            "checkpointSavedBy": self.checkpointSavedBy if hasCheckpoint else None,
            "acquisitionDateTime": acquisitionDateTime,
            "experimentName": experimentNames[0] if len(experimentNames) == 1 else None,
            "subjectID": subjectIDs[0] if len(subjectIDs) == 1 else None,
            "experimentNames": experimentNames,
            "subjectIDs": subjectIDs,
            "nRuns": len(self.runs or []),
            "runs": [],
            "filesystemProtocol": protocol,
            "filesystemPrefix": self.filesystemPrefix,
            "hasMNE": self.mne is not None,
            "hasMRI": self.mri is not None,
            "nScans": len(self.mri.scans) if self.mri is not None else 0,
            # the canonical session and the alignment scan, and what set each (pglMRI.getAnatomySummary)
            "anatomy": self.mri.getAnatomySummary() if self.mri is not None else None,
            "dataMatrixNames": list(self.dataMatrices),
            "derivedFileNames": list(self.derivedFiles),
            # Configured does not mean resolved or verified against the
            # current collections.
            "hasScanRunCorrespondence": self.scanRunCorrespondence is not None,
        }
        
    # ++++++++++++++++++++++++ _parseStartDateTime ++++++++++++++++++++++++++
    @staticmethod
    def _parseStartDateTime(startDateTime, label):
        """Parse a recorded behavioral startDateTime, or return None if unset.

        Shared by info() and checkpoint acquisition metadata so both apply
        the same rules. label prefixes error messages (e.g. "Run 3").
        Non-string or invalid ISO values raise; blank strings are unset.
        """
        from datetime import datetime

        if startDateTime is None: return None

        if not isinstance(startDateTime, str):
            raise TypeError(f"{label}: startDateTime must be an ISO-formatted string.")

        dateText = startDateTime.strip()
        if not dateText: return None

        # Support the ISO UTC suffix on older Python versions too.
        if dateText.endswith("Z"): dateText = dateText[:-1] + "+00:00"

        try:
            return datetime.fromisoformat(dateText)
        except ValueError as error:
            raise ValueError(f"{label}: invalid ISO startDateTime {startDateTime!r}.") from error

    # ++++++++++++++++++++++ _earliestAcquisitionTime +++++++++++++++++++++++
    @staticmethod
    def _earliestAcquisitionTime(acquisitionTimes):
        """Return the earliest parsed acquisition time, or None if none.

        Mixing timezone-aware and naive values raises rather than guessing
        their order.
        """
        if not acquisitionTimes: return None

        # Do not silently interpret missing timezone information as UTC.
        timezoneStates = {value.utcoffset() is not None for value in acquisitionTimes}

        if len(timezoneStates) > 1:
            raise ValueError("Cannot determine session acquisition time: behavioral startDateTime values mix timestamps with and without timezones.")

        return min(acquisitionTimes)

    @staticmethod
    def _formatAcquisitionDateTime(value):
        """Format acquisition time with its offset and a likely abbreviation.

        An offset cannot uniquely identify a geographic timezone, so inferred
        abbreviations are explicitly marked 'likely'.

        Prefer the caller's local abbreviation when its offset matches at the
        acquisition instant. Otherwise use common regional conventions.

        Preserves the recorded clock time and offset. Naive timestamps remain
        timezone unspecified. Does not modify stored acquisition metadata.
        """
        from datetime import datetime

        if value is None: return "Unknown"

        dateText = value[:-1] + "+00:00" if value.endswith("Z") else value
        dateTime = datetime.fromisoformat(dateText)
        offset = dateTime.utcoffset()

        if offset is None:
            timezoneText = "(timezone unspecified)"
        elif offset.total_seconds() == 0:
            timezoneText = "UTC"
        else:
            totalSeconds = offset.total_seconds()
            hours, remainder = divmod(abs(totalSeconds), 3600)
            minutes, seconds = divmod(remainder, 60)
            sign = "+" if totalSeconds > 0 else "-"
            timezoneText = f"UTC{sign}{int(hours)}:{int(minutes):02d}"
            if seconds: timezoneText += f":{seconds:09.6f}".rstrip("0").rstrip(".")

            abbreviation = None

            # Local context is a useful guess, but is not acquisition provenance.
            localTime = dateTime.astimezone()
            localName = localTime.tzname() or ""

            if localTime.utcoffset() == offset and localName.isalpha() and localName not in ("UTC", "GMT"):
                abbreviation = localName

            if abbreviation is None:
                from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

                # Preference order is intentionally heuristic. Named zones
                # supply date-appropriate daylight-saving abbreviations.
                candidateZones = (
                    "America/Los_Angeles",
                    "America/Denver",
                    "America/Chicago",
                    "America/New_York",
                    "America/Halifax",
                    "America/St_Johns",
                    "America/Anchorage",
                    "Pacific/Honolulu",
                    "Europe/London",
                    "Europe/Paris",
                    "Europe/Helsinki",
                    "Asia/Kolkata",
                    "Asia/Tokyo",
                    "Australia/Sydney",
                    "Australia/Adelaide",
                    "Australia/Perth",
                    "Pacific/Auckland",
                )

                for zoneName in candidateZones:
                    try:
                        candidateTime = dateTime.astimezone(ZoneInfo(zoneName))
                    except ZoneInfoNotFoundError:
                        continue

                    candidateName = candidateTime.tzname() or ""

                    if candidateTime.utcoffset() == offset and candidateName.isalpha():
                        abbreviation = candidateName
                        break

            if abbreviation is not None: timezoneText += f" ({abbreviation})"

        # Avoid platform-specific strftime flags for unpadded day/hour.
        dateText = f"{dateTime.strftime('%B')} {dateTime.day}, {dateTime.year}"
        timeText = dateTime.strftime("%I:%M %p").lstrip("0")
        return f"{dateText} at {timeText} {timezoneText}"
    
    def print(self, verbose=False, *, runNum=None, headerOnly=False):
        """Information #1: Print the session overview and selected behavioral runs.

        Includes checkpoint name, completion time, and recorded creator.
        Saved timestamps use the recorded publisher timezone when available;
        otherwise they use the local timezone of the running Python process.

        Acquisition timestamps retain their recorded timezone information.

        runNum=None prints all runs.
        runNum=0 selects the first run.
        Negative indices count from the end: -1 selects the last run.

        Run headings use zero-based collection indices.
        Invalid run selections warn and return without printing the overview.

        Uses info(), resolving behavioral settings/data even for headerOnly.
        Individual run printing may load additional behavioral contents.
        Does not query the database or load MNE/MRI payloads.
        Does not modify timestamps or stored timezone metadata.

        Example:
            session.print()
            session.print(runNum=0, verbose=True)   # trial-by-trial detail for run 0
        """
        runs = self.runs or []

        # Validate and normalize before gathering or displaying information.
        if runNum is not None:
            if type(runNum) is not int:
                pglMessages.warning("runNum must be an integer or None.", level=1)
                return

            runCount = len(runs)
            if not -runCount <= runNum < runCount:
                validRange = f"-{runCount} through {runCount - 1}" if runCount else "(session has no runs)"
                pglMessages.warning(f"runNum {runNum} is outside this session's runs. Valid indices: {validRange}.", level=1)
                return
            if runNum < 0: runNum += runCount

        self._printHeader(self.info())
        if headerOnly: return

        # Preserve original run numbering when displaying only one run.
        selectedRuns = enumerate(runs) if runNum is None else [(runNum, runs[runNum])]

        for index, run in selectedRuns:
            pglMessages.print()
            pglMessages.printHeader(f"Run {index}", fillChar="-")
            run.print(verbose=verbose)

    # +++++++++++++++++++++++++++++ _printHeader ++++++++++++++++++++++++++++
    def _printHeader(self, sessionInfo):
        """Print the session overview block from an info()-style dictionary.

        Used by print() and by loadSession, which supplies a summary built
        from checkpoint metadata so loading need not read behavioral runs.
        Adds what only the session knows (its mrTools export and saved
        notebooks) and prints with _printOverview.
        """
        # Latest mrTools export, found the way openMLR() finds it, without a picker.
        mlrExport = None
        if getattr(self, "mri", None) is not None:
            try:
                mlrExport = next(iter(self.mri._candidateMLRDirectories()), None)
            except (TypeError, ValueError, OSError):
                mlrExport = None
        if mlrExport is not None:
            mlrExport = Path(mlrExport).expanduser()
            mlrExport = str(mlrExport) + ("" if (mlrExport / "mrSession.mat").is_file() else " (not found)")

        # Saved notebook names in first-saved order; (n=) counts saves sharing a name.
        notebookCounts = {}
        for item in self._savedNotebooks(): notebookCounts[item["name"]] = notebookCounts.get(item["name"], 0) + 1

        self._printOverview(sessionInfo, mlrExport="None" if mlrExport is None else mlrExport, notebookCounts=notebookCounts)

    # +++++++++++++++++++++++++++++ _printOverview ++++++++++++++++++++++++++
    @staticmethod
    def _printOverview(sessionInfo, *, mlrExport=None, notebookCounts=None):
        """Print the session overview block (the top of print()) from an info()-style dictionary.

        Needs no session, so pglDatabase can print it from the catalog alone
        (_printSessionOverview). mlrExport (text) and notebookCounts ({name:
        count}) come from a loaded session; None leaves that line out.
        """
        from datetime import datetime
        from zoneinfo import ZoneInfo

        # Escape control characters for display, not in the returned info.
        def displayText(value):
            return str(value).replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")

        def displayLabels(values):
            return ", ".join(displayText(value) if value is not None else "Unknown" for value in values) or "Unknown"

        def displayDate(value, *, checkpoint=False, timezoneName=None):
            if value is None: return "Unknown"

            dateText = value[:-1] + "+00:00" if value.endswith("Z") else value
            dateTime = datetime.fromisoformat(dateText)

            if checkpoint:
                if dateTime.utcoffset() is None:
                    raise ValueError("Checkpoint completion time must include timezone information.")

                if timezoneName is None:
                    # No recorded publisher timezone: display in the caller's
                    # local timezone without inventing saved provenance.
                    dateTime = dateTime.astimezone()
                    timezoneText = dateTime.tzname()
                else:
                    dateTime = dateTime.astimezone(ZoneInfo(timezoneName))
                    timezoneText = f"{dateTime.tzname()} ({timezoneName})"
            else:
                # Acquisition-local context is exactly what was recorded.
                timezoneText = dateTime.tzname() if dateTime.utcoffset() is not None else "(timezone unspecified)"

            # Avoid platform-specific strftime flags for unpadded day/hour.
            dateText = f"{dateTime.strftime('%B')} {dateTime.day}, {dateTime.year}"
            timeText = dateTime.strftime("%I:%M %p").lstrip("0")
            return f"{dateText} at {timeText} {timezoneText}"

        sessionID = sessionInfo["sessionID"]
        checkpointName = sessionInfo["checkpointName"]
        information = {}

        information["Acquired"] = pglSession._formatAcquisitionDateTime(sessionInfo["acquisitionDateTime"])
        information["Experiment"] = displayLabels(sessionInfo["experimentNames"])
        information["Subject"] = displayLabels(sessionInfo["subjectIDs"])
        information["Runs"] = sessionInfo["nRuns"]
        information["MEG/EEG data"] = "Attached" if sessionInfo["hasMNE"] else "None"
        information["MRI data"] = ("Attached" if sessionInfo["nScans"] is None else f"{sessionInfo['nScans']} scans") if sessionInfo["hasMRI"] else "None"
        # an MRI session: its canonical session and alignment scan, each with what set it
        if sessionInfo["hasMRI"] and "anatomy" in sessionInfo:
            from .pglMRI import pglMRI
            information.update(pglMRI._anatomySummaryLines(sessionInfo["anatomy"], sessionInfo.get("sessionID")))
        if mlrExport is not None: information["mlrExport"] = mlrExport
        if notebookCounts is not None: information["Notebooks"] = displayText(", ".join(name + (f" (n={count})" if count > 1 else "") for name, count in notebookCounts.items())) if notebookCounts else "None"

        information["Checkpoint"] = displayText(checkpointName) if checkpointName is not None and checkpointName.strip() else "Not set"

        if sessionInfo["description"] is not None and sessionInfo["description"].strip():
            information["Description"] = displayText(sessionInfo["description"])


        if sessionID is None:
            information["Checkpoint saved"] = "Not saved"
            information["Saved by"] = "Not saved"
        else:
            information["Checkpoint saved"] = displayDate(
                sessionInfo["checkpointSavedDateTime"],
                checkpoint=True,
                timezoneName=sessionInfo["checkpointSavedTimezone"],
            )
            savedBy = sessionInfo["checkpointSavedBy"]
            information["Saved by"] = displayText(savedBy) if savedBy else "Unknown"


        pglMessages.printHeader(f"Session {sessionID if sessionID is not None else 'Not set'}")
        labelWidth = max(len(label) for label in information)

        for label, value in information.items():
            pglMessages.print(f"  {label:<{labelWidth}} : {value}")

        pglMessages.printHeader()

    def printDatabase(
        self, *, details=False, measureMatrixBundles=False,
        storageOptionsByBackend=None, sslRootCert=None,
    ):
        """Information: Print storage associated with this session's saved checkpoint.

        Default output summarizes files by run/category and file type.
        details=True additionally lists individual files and storage locations.
        measureMatrixBundles=True reads/hashes matrix bundles to measure them.

        All inspection and printing is delegated to pglDatabase.

        Example:
            session.printDatabase()
            session.printDatabase(details=True)
        """
        from .pglDatabase import pglDatabase

        return pglDatabase.printSessionDatabase(
            self,
            details=details,
            measureMatrixBundles=measureMatrixBundles,
            storageOptionsByBackend=storageOptionsByBackend,
            sslRootCert=sslRootCert,
        )
    ################################################################
    # Display behavioral runs or the committed products of a history entry
    ################################################################
    def display(self, actionIndex=None, *, actionName=None, actionNum=None, **options):
        """Information #3: Display behavior by default, or the products of an action.

        A zero-based or negative index uses the same numbering as history().
        An action name selects its most recent execution. Pass product display
        options such as openBrowser=False when selecting an action.

        Example:
            session.display()                        # behavioral plots
            session.display(5)                       # products of history() entry 5
            session.display(actionName="GLMsingle")  # products of its latest run
        """
        supplied = sum(value is not None for value in (actionIndex, actionName, actionNum))
        if supplied > 1:
            pglMessages.warning("Choose one action index or action name to display.")
            return []
        if supplied:
            selection = actionIndex if actionIndex is not None else actionName if actionName is not None else actionNum
            return self._displayHistoryProducts(selection, **options)
        if options:
            pglMessages.warning("Select an action to use product display options.")
            return []

        if not self.runs:
            pglMessages.warning("No runs have been loaded.")
            return []

        figures = []

        for index, run in enumerate(self.runs):
            figure = run.display()

            if figure is not None:
                figure.suptitle(f"Run {index + 1}")
                figures.append(figure)

        return figures

    ################################################################
    # Resolve display products by the exact execution recorded in history
    ################################################################
    def _displayHistoryProducts(self, selection, **options):
        from .pglPipeline import pglActionStatus

        if type(selection) is int and -len(self.actionHistory) <= selection < len(self.actionHistory):
            entry = self.actionHistory[selection]
        elif isinstance(selection, str) and selection.strip():
            entry = next((action for action in reversed(self.actionHistory) if action.actionName.casefold() == selection.casefold()), None)
        else:
            entry = None
        if entry is None:
            pglMessages.warning(f"No action matches {selection!r}. Use session.history() to find an action index or name.")
            return []

        results = []
        if entry.actionStatus == pglActionStatus.SUCCESS:
            for record in entry.actionProducts:
                if record.get("recordStatus") != "committed": continue
                product = self.getProduct(productID=record["productID"])
                if product is None: continue
                displayed = product.display(**options)
                if displayed is not None and (not isinstance(displayed, list) or displayed):
                    results.append(displayed)
        if not results: pglMessages.message(f"No products to display for {entry.actionName}.")
        return results
    
    ################################################################
    # Display the saved MRI scan/run correspondence
    ################################################################
    def displayScanRunMapping(self, fig=None, **plotOptions):
        """Scan/run matching #3: Plot saved scan/run matches using current collection indices.

        Defaults to recorded UTC alignment and continuous matched-scan zoom.
        Additional options are passed to pglScanTimelinePlot. fig draws into
        an existing matplotlib Figure (e.g. one embedded in a window) instead
        of showing a new pyplot window.

        Examples:
            session.displayScanRunMapping()
            session.displayScanRunMapping(alignmentMode="first")
            session.displayScanRunMapping(
                alignmentMode="first",
                showTrialSegments=True,
                showBehaviorVolumes=False,
            )

        Returns the plot object for saving, inspection, and offset access.
        Does not modify correspondence or scientific timestamps.
        """
        from .pglPlots import pglScanTimelinePlot

        if self.mri is None or not self.mri.scans:
            raise ValueError("Scan/run mapping display requires MRI scans.")

        # Resolve saved acquisition identities against the current collections.
        # Missing or ambiguous matches are rejected rather than silently skipped.
        matches = self.getScanRunMatches()
        if not matches:
            raise ValueError("No scan/run matches are configured for display.")

        reserved = {"pglRuns", "pglScans", "proposedMatch"}
        if reserved.intersection(plotOptions):
            raise ValueError("Runs, scans, and correspondence are supplied by the session.")

        # Clock alignment shows recorded differences without fitting them away.
        options = {"alignmentMode": "first", "zoom": True, **plotOptions}
        plot = pglScanTimelinePlot(
            pglRuns=self.runs,
            pglScans=self.mri.scans,
            proposedMatch=matches,
            fig=fig,
            **options,
        )
        if fig is None: plot.show()
        return plot

    ################################################################
    # Identify a completed local derived file
    ################################################################
    @staticmethod
    def _derivedFileIdentity(filename):
        """Hash a regular local file without loading its contents into RAM.

        Leaf symlinks are rejected. Callers must keep registered files
        unchanged and available until checkpoint publication completes.

        This is an integrity check, not protection against concurrent writers.
        """
        import hashlib
        import os
        import stat
        from pathlib import Path

        path = Path(filename).expanduser().absolute()
        if path.is_symlink(): raise ValueError(f"Derived file must not be a symlink: {path}")

        digest = hashlib.sha256()
        size = 0

        with path.open("rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise ValueError(f"Derived file must be a regular file: {path}")

            while True:
                block = source.read(1024 * 1024)
                if not block: break
                digest.update(block)
                size += len(block)

        return {"sha256": digest.hexdigest(), "size_bytes": size}

    ################################################################
    # The session's working folder in the cache
    ################################################################
    @staticmethod
    def _ignoredCacheDirectory(cacheDirectory):
        """cacheDirectory given to a method that runs an action (saveNotebook, exportBIDS): no longer used, as actions keep their
        files in the session's working folder in the cache (see _workingFolder); a note says so."""
        if cacheDirectory is not None:
            pglMessages.warning(f"cacheDirectory={cacheDirectory!r} is no longer used: actions keep their files in the session's cache (cacheDir in the database settings).", level=1)

    # ================================================================
    def _workingFolder(self, name):
        """A new folder of its own for files an action makes for this session (name says what, e.g. "steadyState"), in the
        session's working folder in the cache: one unsaved area (_pglCache.newUnsavedArea) for everything made for the checkpoint
        this session will be saved as. For a session loaded from (or saved to) a database it is inside that session's own
        folder, <cacheDir>/<database>/sessions/session000005/unsaved/1, so work never saved is found and cleared with the
        session it came from; else <cacheDir>/newSessions/newSession-1. The cache is the one the session was loaded through,
        else the default database settings' cacheDir. When the session is saved, the files saved with it are linked into its checkpoint's
        folder (pglDatabase._cacheSavedLocalFiles) and the area is removed once this process ends; work after that goes in a
        new working folder, named for the checkpoint saved. The folder returned (a Path, name-<random>) is the caller's alone,
        so it may remove it. Raises ValueError if there is no usable cache (cacheDir in the database settings)."""
        import re
        import tempfile
        cache, area = self._workingArea()
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name or "").strip("_-") or "work"
        return Path(tempfile.mkdtemp(prefix=f"{safe}-", dir=cache.path(area)))

    # ================================================================
    def _workingArea(self):
        """The session's working folder (see _workingFolder): (_pglCache, area), made the first time it is asked for, and again
        once the session is saved (or loaded) as another checkpoint, or the folder is gone."""
        from .pglStorage import _pglCache
        target = getattr(getattr(self, "filesystem", None), "_fileCache", None)
        if target is not None:
            cache, sessionArea = target
            database = sessionArea.split("/")[0]
        else:
            from .pglDatabase import pglDatabase
            with pglMessages.collectWarnings():
                settings = pglDatabase.getSettings()
            try:
                cache = _pglCache.at(pglDatabase._resolveCacheDirectory(settings=settings)) if settings is not None else None
            except ValueError:
                cache = None
            database = None
        if cache is None:
            raise ValueError("There is no cache folder for this session's files. Set cacheDir in the database settings (pgl.databaseSettings()) to a local folder.")
        key = (str(cache.root), self.sessionID)
        working = getattr(self, "_workingCacheArea", None)
        if working is not None and working[0] == key and cache.path(working[1]).is_dir(): return cache, working[1]
        if self.sessionID is None: area, _ = cache.newUnsavedArea("files made for a new session", name="newSession")
        elif database is None: area, _ = cache.newUnsavedArea(f"files made for the checkpoint after session {self.sessionID}", name=f"fromSession{self.sessionID:06d}")
        else: area, _ = cache.newUnsavedArea(f"files made for the checkpoint after session {self.sessionID}", sessionArea=_pglCache.sessionArea(database, self.sessionID))
        self._workingCacheArea = (key, area)
        return cache, area

    ################################################################
    # Register a completed derived file
    ################################################################
    def addDerivedFile(self, name, filename, *, runIndex=None, mediaType="application/octet-stream", overwrite=False):
        """Attachments: Attach a completed local file without copying or uploading it.

        name is a session-wide logical attachment name, not a filesystem path.
        runIndex optionally associates the attachment with a behavioral run.

        Actions should generate files in the managed local cache and register
        them only after generation and cleanup have succeeded.

        Existing attachments are preserved on validation failure.
        Action settings belong to action history, not this attachment record.

        Returns the registered local Path.

        Example:
            session.addDerivedFile("notes", "results/notes.txt", mediaType="text/plain")
        """
        from pathlib import Path

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Derived file name must be a nonblank string.")
        if any(character in name for character in ("\x00", "\n", "\r")):
            raise ValueError("Derived file name must not contain NUL or newline characters.")
        if type(overwrite) is not bool: raise TypeError("overwrite must be Boolean.")

        if runIndex is not None:
            if type(runIndex) is not int: raise TypeError("runIndex must be an integer or None.")
            if not 0 <= runIndex < len(self.runs or []): raise ValueError("runIndex is outside this session's runs.")

        if not isinstance(mediaType, str) or not mediaType.strip():
            raise ValueError("mediaType must be a nonblank string.")
        if any(character in mediaType for character in ("\x00", "\n", "\r")):
            raise ValueError("mediaType must not contain NUL or newline characters.")

        if name in self.derivedFiles and not overwrite:
            raise ValueError(f"Derived file {name!r} is already attached; use overwrite=True to replace it.")

        path = Path(filename).expanduser().absolute()
        identity = self._derivedFileIdentity(path)

        # Local paths are runtime access information, not portable database
        # references. Checkpoint integration will serialize a separate record.
        attachment = {
            "version": 1,
            "runIndex": runIndex,
            "filename": path.name,
            "mediaType": mediaType,
            **identity,
            "localPath": str(path),
        }

        # Replace the dictionary so trait observers can see the attachment.
        # Register only after all validation and hashing have succeeded.
        self.derivedFiles = {**self.derivedFiles, name: attachment}
        return path

    ################################################################
    # Resolve a registered derived file
    ################################################################
    def getDerivedFile(self, name, *, cacheDirectory=None, progress=None):
        """Attachments: Return a verified local Path, or None for an unknown attachment.

        Delegates local verification and deferred checkpoint retrieval to
        pglDatabase. Never generates missing derived content.

        cacheDirectory optionally overrides the restored local cache location.
        Missing or corrupt registered payloads raise.

        progress: optional callable(fraction, description), e.g. a pglProgress,
        told how much of the file has arrived while it downloads (not called
        for a file that is already local).

        Example:
            path = session.getDerivedFile("notes")
        """
        from .pglDatabase import pglDatabase

        return pglDatabase.getSessionDerivedFile(self, name, cacheDirectory=cacheDirectory, progress=progress)
    
    # +++++++++++++++++++++++++++ loadSession +++++++++++++++++++++++++++++++
    @classmethod
    def loadSession(cls, sessionID, *, settings=None, settingsName=None, storageOptionsByBackend=None, sslRootCert=None, includeDeleted=False, cacheDirectory=None, directLocalPolicy="materialize"):
        """Load: Load a completed database checkpoint as a working session.

        User-facing convenience wrapper for pglDatabase.loadSession().
        The database layer resolves registered locations, verifies checkpoint
        metadata, restores annotations and products, and binds the saved
        history baseline.

        Returns:
            A restored pglSession, or None for invalid arguments, unavailable
            configuration, connection cancellation, an unknown/hidden
            checkpoint, or handled database errors.

        Manifest, payload-integrity, and contract errors propagate.
        Other connection errors may also propagate.

        Behavioral files, MNE scientific contents, and registered matrix
        storage remain deferred. Scan/run endpoints are checked when matches
        are resolved. No SQL connection is retained.

        Example:
            session = pglDatabase.loadSession(136)   # the usual way
            session = pglSession.loadSession(136)

        cacheDirectory overrides settings.cacheDir for MNE checkpoints.
        The cache belongs to the computer running this loader.

        directLocalPolicy="immutable" permits eligible direct-local access
        only when the caller guarantees that source files and paths remain
        unchanged and available while readers use them.

        includeDeleted=True permits inspection without restoring the
        checkpoint or its lifecycle protection.

        This wrapper does not construct subclasses through cls; reconstruction
        follows the saved contracts implemented by pglDatabase.

        Example:
            session = pglSession.loadSession(42, settingsName="desktop")
        """
        from .pglDatabase import pglDatabase

        return pglDatabase.loadSession(sessionID, settings=settings, settingsName=settingsName, storageOptionsByBackend=storageOptionsByBackend, sslRootCert=sslRootCert, includeDeleted=includeDeleted, cacheDirectory=cacheDirectory, directLocalPolicy=directLocalPolicy)
    
    # +++++++++++++++++++++++++++ saveSession +++++++++++++++++++++++++++++++
    def saveSession(self, checkpointName=None, *, parentSessionID=None, settings=None, settingsName=None, backendID=None, description=None, ingestMethod="manual", storageOptions=None, sslRootCert=None, lockTimeoutSeconds=30.0, ioTimeoutSeconds=60, connectTimeoutSeconds=10):
        """Save #1: Publish current contents as a derived database checkpoint.

        checkpointName may be given positionally: saveSession("aligned").
        None parentSessionID uses self.sessionID.
        None annotations retain their working values; blank strings clear them.

        Runtime timeout overrides are not saved to configuration:
            lockTimeoutSeconds: each explicitly managed lock acquisition.
            ioTimeoutSeconds: PGL-owned inferred SFTP channel I/O.
            connectTimeoutSeconds: PostgreSQL and PGL-owned SSH setup.

        These are not total-save or SQL-statement deadlines. They do not alter
        caller-owned source filesystems or explicit-URL backend options.

        Returns a new/reused checkpoint ID, or None for rejection, cancellation,
        unavailable configuration, or handled operational failure.

        After commit and connection cleanup, the identity, annotations, baseline,
        and deferred readers switch to the saved checkpoint. Loaded data,
        working matrices, and action history remain attached.

        Payload writes are not transactional. Failed saves may leave files.
        Integrity/programming errors and KeyboardInterrupt propagate.
        Concurrent working-object mutation is unsupported.

        Example:
            session.saveSession()            # new checkpoint from the loaded one
            session.saveSession("aligned")   # with a checkpoint name
        """
        from .pglDatabase import pglDatabase

        return pglDatabase.saveSession(self, parentSessionID=parentSessionID, settings=settings, settingsName=settingsName, backendID=backendID, checkpointName=checkpointName, description=description, ingestMethod=ingestMethod, storageOptions=storageOptions, sslRootCert=sslRootCert, lockTimeoutSeconds=lockTimeoutSeconds, ioTimeoutSeconds=ioTimeoutSeconds, connectTimeoutSeconds=connectTimeoutSeconds)
    
    # +++++++++++++++++++++++++++ saveNotebook +++++++++++++++++++++++++++++++
    def saveNotebook(self, checkpointName=None, *, notebookFile="", outputName="", confirm=True, saveSession=True, cacheDirectory=None):
        """Archive the calling notebook as a product in this session's history.

        checkpointName names the database checkpoint published afterwards and
        may be given positionally: saveNotebook("GLMsingle analysis").

        Save the .ipynb in the editor first. Nothing is archived when the file
        is identical to a notebook already saved. Otherwise a dialog confirms
        the save, says how long ago the file was saved if that was more than
        five minutes ago, and lets you edit the notebook's name, which defaults
        to outputName or the file's name; confirm=False saves without asking.
        Every save is kept; notebooks with the same name open by their number
        from printNotebooks(), and by name the newest. Pass notebookFile to override
        discovery, or set saveSession=False to defer database publication.
        Returns this session on successful archival.

        Example:
            session.saveNotebook()                      # archive and publish a checkpoint
            session.saveNotebook("GLMsingle analysis")  # with a checkpoint name
            session.saveNotebook(confirm=False)         # save without the dialog
            session.printNotebooks()                    # list saved notebooks by number
            session.displayNotebook()                   # view the latest saved notebook
        """
        from .pglActions import pglActions

        if checkpointName is not None and not isinstance(checkpointName, str):
            pglMessages.warning("checkpointName must be a string, for example session.saveNotebook('GLMsingle analysis').")
            return None

        self._ignoredCacheDirectory(cacheDirectory)
        return pglActions.saveNotebook.execute(session=self, checkpointName=checkpointName or "", notebookFile=notebookFile, outputName=outputName, confirm=bool(confirm), saveSession=saveSession)

    # +++++++++++++++++++++++++++++++++ setQA +++++++++++++++++++++++++++++++++
    def setQA(self, state, comment=""):
        """Flag this session's quality assurance (QA) in its database.

        state is "firstPass" (the first look) or "issue" (a problem, said in
        comment), which need the qa permission, or "complete" (the final
        sign-off) or "cleared" (earlier flags no longer apply), which need
        qaManage (pglDatabase.QA_STATES). A flag is a
        note (see addNote) on the checkpoint this session was loaded from or
        saved to, and only that checkpoint: its QA state is its latest flag,
        which the database viewer colors it by. Returns True if it was
        flagged.

        Example:
            session.setQA("issue", "Run 3 has no eye data")
            session.setQA("complete")
        """
        from .pglDatabase import pglDatabase
        return pglDatabase._setQA(self, state, comment)

    # +++++++++++++++++++++++++++++++++ getQA +++++++++++++++++++++++++++++++++
    def getQA(self):
        """The QA flags of the checkpoint this session was loaded from or saved to (see setQA).

        Returns:
            dict: state (the latest flag's: "done", "issue", "passed",
            "cleared", or None if it has none), comment, setBy, setAt, and
            history (every flag, oldest first: dicts of state, comment,
            setBy, setAt and sessionID, the checkpoint flagged). None if they
            could not be read (with a warning).

        Example:
            print(session.getQA()["state"])
        """
        from .pglDatabase import pglDatabase
        return pglDatabase._getQA(self)

    # +++++++++++++++++++++++++++++++++ addNote +++++++++++++++++++++++++++++++
    def addNote(self, text, *, qa=None):
        """Add a note to the checkpoint this session was loaded from or saved to, recorded with who wrote it and when.

        Notes are kept as written; anyone who can view the database can add
        one. qa makes it a QA flag (see setQA). Returns True if it was added.

        Example:
            session.addNote("Run 3 has no eye data")
        """
        from .pglDatabase import pglDatabase
        postgres, reference = pglDatabase._sessionPostgres(self, "add a note to the session")
        if postgres is None: return False
        return pglDatabase.addSessionNote(reference["sessionID"], text, qa=qa, postgres=postgres)

    # +++++++++++++++++++++++++++++++++ getNotes ++++++++++++++++++++++++++++++
    def getNotes(self, *, allNotes=False):
        """The notes on the checkpoint this session was loaded from or saved to, QA flags among them, oldest first.

        allNotes: also those on the other checkpoints of this session (its
        raw session and those derived from it). Returns a list of dicts
        (noteID, sessionID, text, qa, writtenBy, writtenAt), as
        pglDatabase.getSessionNotes does; empty if they could not be read.

        Example:
            for note in session.getNotes(): print(note["writtenBy"], note["text"])
        """
        from .pglDatabase import pglDatabase
        postgres, reference = pglDatabase._sessionPostgres(self, "read the session's notes")
        if postgres is None: return []
        return pglDatabase.getSessionNotes(reference["sessionID"], allNotes=allNotes, postgres=postgres)

    # ++++++++++++++++++++++++++++++++ deleteNote +++++++++++++++++++++++++++++
    def deleteNote(self, noteID):
        """Delete a note (a QA flag among them) by its noteID (see getNotes), as pglDatabase.deleteSessionNote does.

        Its author may delete it; anyone else needs the qaManage permission.
        It is kept in the database with who deleted it and when, but leaves
        every list. Returns True if it was deleted.

        Example:
            session.deleteNote(session.getNotes()[-1]["noteID"])
        """
        from .pglDatabase import pglDatabase
        postgres, _ = pglDatabase._sessionPostgres(self, "delete the note")
        if postgres is None: return False
        return pglDatabase.deleteSessionNote(noteID, postgres=postgres)

    # ++++++++++++++++++++++++++++++++ printNotes +++++++++++++++++++++++++++++
    def printNotes(self, *, allNotes=False):
        """Print the notes on the checkpoint this session was loaded from or saved to (see getNotes), each with who wrote it and when.

        Example:
            session.printNotes(allNotes=True)
        """
        from .pglDatabase import pglDatabase
        postgres, reference = pglDatabase._sessionPostgres(self, "read the session's notes")
        if postgres is None: return
        pglDatabase.printSessionNotes(reference["sessionID"], allNotes=allNotes, postgres=postgres)

    # +++++++++++++++++++++++++++++++ getMetadata +++++++++++++++++++++++++++++
    def getMetadata(self):
        """The checkpoint name, experiment names and subject IDs of this session as its database has them, and their edits.

        Returns a dict as pglDatabase.getSessionMetadata does (checkpointName,
        experimentName, subjectID, labels, original, edited, edits), or None
        if it could not be read.

        Example:
            print(session.getMetadata()["edits"])
        """
        from .pglDatabase import pglDatabase
        postgres, reference = pglDatabase._sessionPostgres(self, "read the session's metadata")
        if postgres is None: return None
        return pglDatabase.getSessionMetadata(reference["sessionID"], postgres=postgres)

    # +++++++++++++++++++++++++++++++ setMetadata +++++++++++++++++++++++++++++
    def setMetadata(self, *, checkpointName=None, experimentName=None, subjectID=None, preview=False):
        """Edit the name of the checkpoint this session was loaded from or saved to, or its experiment name or subject ID.

        The experiment name and subject ID change for every checkpoint of
        this session (its raw session and those derived from it), and in
        this session as loaded. Edits are kept with who made them and when;
        saved files are not changed. Needs the edit permission. Takes values
        as pglDatabase.setSessionMetadata does: one, which every run gets,
        or as many as there are now, which replace those one for one.
        Returns the changes made (empty if none; None if they could not be).

        Example:
            session.setMetadata(subjectID="s0005")
        """
        from .pglDatabase import pglDatabase
        postgres, reference = pglDatabase._sessionPostgres(self, "edit the session's metadata")
        if postgres is None: return None
        changes = pglDatabase.setSessionMetadata(reference["sessionID"], checkpointName=checkpointName, experimentName=experimentName, subjectID=subjectID, preview=preview, postgres=postgres)
        if not preview: pglDatabase._sessionMetadataEdited(self, changes)
        return changes

    # ++++++++++++++++++++++++++++++ revertMetadata +++++++++++++++++++++++++++
    def revertMetadata(self, *, fields=None, preview=False):
        """Put back the original checkpoint name, experiment name and subject ID of this session (see setMetadata).

        The revert is kept as another edit. fields: only these
        ("checkpointName", "experimentName", "subjectID"); None for all.
        Returns the changes made (empty if none; None if they could not be).

        Example:
            session.revertMetadata(fields="subjectID")
        """
        from .pglDatabase import pglDatabase
        postgres, reference = pglDatabase._sessionPostgres(self, "revert the session's metadata")
        if postgres is None: return None
        changes = pglDatabase.revertSessionMetadata(reference["sessionID"], fields=fields, preview=preview, postgres=postgres)
        if not preview: pglDatabase._sessionMetadataEdited(self, changes)
        return changes

    # +++++++++++++++++++++++++++++ exportBIDS +++++++++++++++++++++++++++++++
    def exportBIDS(self, destination, *, subjectLabel=None, sessionLabel=None, anatomy=True, fieldMaps=True, derivatives=False, authors=None, license=None, scanIndices=None, segmentNum=0, cacheDirectory=None):
        """Save #4: Export this session's MRI scans and trial events as a BIDS dataset.

        destination is the BIDS dataset folder, created if missing (its
        parent must exist). Writes sub-<subject>/ses-<session>/ with func/
        (matched runs, without removed steady-state volumes, and their
        events.tsv), anat/ and fmap/, adding to a dataset already there.
        An existing folder for this subject and session is never replaced.
        derivatives=True also writes the motion-corrected images and motion
        parameters to derivatives/pgl. authors (list of names) and license
        (for example "CC0") go into dataset_description.json. Labels default
        to the subject ID and the acquisition date. Recorded in the session
        history.

        See help(pglActionsMRI.exportBIDS) for every option.

        Example:
            session.exportBIDS("~/data/bids/nsd-mini")
            session.exportBIDS("~/data/bids/nsd-mini", derivatives=True)
            session.exportBIDS("~/data/bids/nsd-mini", authors=["Ada Lovelace", "Alan Turing"], license="CC0")
        """
        from .pglActionsMRI import pglActionsMRI

        self._ignoredCacheDirectory(cacheDirectory)
        return pglActionsMRI.exportBIDS.execute(session=self, destination=str(destination), subjectLabel=subjectLabel, sessionLabel=sessionLabel, anatomy=anatomy, fieldMaps=fieldMaps, derivatives=derivatives, authors=list(authors) if authors is not None else None, license=license, scanIndices=scanIndices, segmentNum=segmentNum)

    # +++++++++++++++++++++++++++ printNotebooks +++++++++++++++++++++++++++++
    def printNotebooks(self, verbose=False):
        """History and products: List notebooks archived by saveNotebook().

        Each line shows the number displayNotebook() and runNotebook() accept,
        the notebook's name, when and by whom it was archived, and its
        sections and figures. Numbers count from 0 in save order. Every save is listed;
        notebooks that share a name are told apart by number.

        verbose=True adds indented lines with the environment it was saved
        in: OS and Python, the conda environment, and the PGL commit with a
        hash of any local changes.

        Example:
            session.printNotebooks()
            session.printNotebooks(verbose=True)
            session.displayNotebook(1)
        """
        notebooks = self._savedNotebooks()
        if not notebooks:
            pglMessages.message("No notebooks have been saved in this session. Archive the current notebook with session.saveNotebook().")
            return
        self._printNotebookList(notebooks, verbose=bool(verbose))

    # ++++++++++++++++++++++++++ displayNotebook +++++++++++++++++++++++++++++
    def displayNotebook(self, notebook=None, *, openBrowser=True, cacheDirectory=None):
        """History and products: View a notebook archived by saveNotebook().

        With no argument, open the most recently saved notebook. Pass a number
        from the list of saved notebooks, or a notebook's name, to open that
        one instead; session.printNotebooks() lists them. A selection that
        matches nothing prints the numbered list.
        Numbers count from 0 in save order; -1 is the latest. A name opens the
        newest notebook with that name; use a number for the others.

        Returns the viewer ({"url", "close"}), or None when nothing is shown.

        Example:
            session.displayNotebook()               # latest saved notebook
            session.displayNotebook(0)              # by number from the list
            session.displayNotebook("mriPipeline")  # by name
        """
        selected = self._selectNotebook(notebook)
        if selected is None: return None
        product = self.getProduct(productID=selected["productID"])
        if product is None: return None
        return product.display(openBrowser=openBrowser, cacheDirectory=cacheDirectory)

    # +++++++++++++++++++++++++++ runNotebook ++++++++++++++++++++++++++++++++
    def runNotebook(self, notebook=None, *, destination=None, openEditor=True, cacheDirectory=None):
        """History and products: Open a saved notebook in your code editor to run or edit it.

        Selects a notebook like displayNotebook(): the latest with no argument,
        or by number from session.printNotebooks() or by name. Writes it as a
        regular .ipynb, with its saved outputs, and opens it in the code editor
        chosen in the viewer settings (Code editor: VS Code unless another is
        chosen; pglDialogs._openInEditor).

        destination is a folder or .ipynb path; by default the file goes in
        the current folder as "<name> (session <ID>, notebook <number>).ipynb".
        If that file already exists it is opened as it is, including any
        edits; delete it or pass another destination for a fresh copy.
        openEditor=False only writes the file.

        Returns the notebook's Path, or None when nothing was written.

        Example:
            session.runNotebook()                  # latest saved notebook
            session.runNotebook(0)                 # by number from the list
            session.runNotebook("mriPipeline")     # by name
        """
        from .pglDialog import pglDialogs

        selected = self._selectNotebook(notebook)
        if selected is None: return None
        product = self.getProduct(productID=selected["productID"])
        if product is None: return None

        filename = f"{selected['name']} (session {self.sessionID}, notebook {selected['number']}).ipynb"
        if pglDialogs.validateFilename(filename) is not None: filename = f"notebook (session {self.sessionID}, notebook {selected['number']}).ipynb"
        try:
            path = Path.cwd() / filename if destination is None else Path(destination).expanduser()
            if path.is_dir(): path = path / filename
            if path.suffix.lower() != ".ipynb": raise ValueError("Use a folder or a path ending in .ipynb.")
        except (OSError, TypeError, ValueError) as error:
            pglMessages.warning(f"Cannot write the notebook to {destination!r}. {error}")
            return None

        if path.exists():
            pglMessages.message(f"Opening the existing copy {path} as it is. Delete it, or pass destination=, to write a fresh copy of the saved notebook.")
        else:
            path = product.exportNotebook(path, cacheDirectory=cacheDirectory)
            if path is None: return None
            pglMessages.message(f"Wrote notebook {selected['number']} ({selected['name']!r}) to {path}.")

        if openEditor: pglDialogs._openInEditor(path)
        return Path(path)

    # ++++++++++++++++++++++++++++ newNotebook +++++++++++++++++++++++++++++++
    # what a new notebook (newNotebook) can start with, by topic: the imports its import cell adds, its help
    # (command, what it does), ending with where to read more, and the name its saveNotebook cell gives the checkpoint. The viewer's Edit in … dialog offers each as a row.
    _NOTEBOOK_TOPICS = {
        "bold": {
            "label": "Analyze BOLD images",
            "checkpointName": "BOLD analysis",
            "imports": ["import numpy as np", "import matplotlib.pyplot as plt", "from pgl import pglActionsMRI"],
            # the commands, in sections (title, [(command, what it does)])
            "help": [
                ("Scans", [
                    ("session.mri.print()", "List the scans matched to runs (print(\"all\"): every scan; print(\"alignmentScan\"): the alignment scan)"),
                    ("session.mri.display()", "Look at the alignment anatomy in the volume viewer, with the ROIs and overlays"),
                    ("session.mri.scans[scanNum].print()", "What a scan is, and what you can do with it"),
                    ("session.mri.scans[scanNum].display()", "Look at a scan in the volume viewer"),
                    ("session.mri.printSidecar(scanNum)", "A scan's acquisition parameters (its sidecar)")]),
                ("Scan voxel data", [
                    ("data = session.mri.getDataMatrix(scanNum)", "A scan's data (voxel × volume; an anatomy is one volume), as processed so far"),
                    ('data = session.mri.getDataMatrix(scanNum, source="raw")', "The data as acquired"),
                    ("discarded = session.mri.getDiscardedVolumes(scanNum)", "Volumes removed from the start of a scan")]),
                ("Scan transforms", [
                    ("session.mri.printTransforms(scanNum)", "All of a scan's transforms: its qform and sform, and to each space"),
                    ('xform = session.mri.getTransform(scanNum, "qform")', "One of them, by name: qform, sform, or a from2to such as scan2canonical"),
                    ("xform.print()", "What the transform is, and what you can do with it")]),
                ("Behavior", [
                    ("session.getScanRunMatches()", "Which behavior run each scan is"),
                    ("session.getBehaviorTable()", "The trials of the behavior runs")]),
                ("ROIs", [
                    ("session.mri.printROIs()", "The ROIs, by group (an atlas's by area and hemisphere)"),
                    ('roi = session.mri.getROI("benson", "V1")', "An ROI, by group and name (from printROIs)"),
                    ("roi.print()", "What the ROI is, and what you can do with it"),
                    ("mask = roi.getMask(scanNum)", "Boolean volume the size of the scan, True in the ROI's voxels"),
                    ("session.mri.getDataMatrix(scanNum).data.isel(voxel=mask.reshape(-1))", "The scan's data in the ROI's voxels"),
                    ("roi.display()", "Show the ROI in the volume viewer")]),
                ("Overlays", [
                    ("session.mri.printOverlays()", "The overlays (R², ncsnr, polar angle, …), by the product holding them"),
                    ('overlay = session.mri.getOverlay("GLMsingle", "typea.onoffR2")', "An overlay, by product and name (from printOverlays)"),
                    ("overlay.print()", "What the overlay is, and what you can do with it"),
                    ("overlay.getScanData(scanNum)", "Its value at each voxel of a scan"),
                    ("overlay.getScanData(scanNum)[mask]", "Its values in the ROI's voxels (mask from roi.getMask)"),
                    ("overlay.display()", "Show the overlay in the volume viewer")]),
                ("History and products", [
                    ("session.history()", "The actions that made this checkpoint, numbered"),
                    ("session.history(actionNum, showProducts=True)", "One action in detail, with its products' numbered files and matrices"),
                    ("session.printProducts(actionNum)", "The products one action made (printProducts(): every action's)"),
                    ('product = session.getProduct("GLMsingle")', "A product, by name (getProduct(actionNum): one an action made)"),
                    ("product.print()", "What it holds (its matrices and files), and what you can do with it"),
                    ('product.getMatrix("typed.betasmd")', "One of its matrices (pglDataMatrix), by name or number"),
                    ("product.getFile(0)", "One of its files, retrieved: its local path"),
                    ("product.display()", "Show it, as the action that made it draws it")]),
                ("Actions", [
                    ("pglActionsMRI.print()", "Actions that process MRI images (motion correction, GLMsingle, …)")]),
            ],
            "more": "help(session.mri.getDataMatrix)",
        },
    }

    @classmethod
    def notebookTopics(cls):
        """History and products: What a new notebook can start with (newNotebook's imports= and help=): [(topic, label)], e.g.
        ("bold", "Analyze BOLD images")."""
        return [(topic, entry["label"]) for topic, entry in cls._NOTEBOOK_TOPICS.items()]

    @classmethod
    def newNotebook(cls, sessionID, *, imports=(), help=(), destination=None, openEditor=True, settingsName=None):
        """History and products: Start a notebook for analyzing a session and open it in your code editor.

        The notebook imports PGL (and, for each topic in imports, what that
        kind of analysis uses), loads the session, lists the commands for
        each topic in help (one per line, ready to copy into a cell), and ends
        by archiving itself with session.saveNotebook(). Topics:
        pglSession.notebookTopics(), e.g. "bold" (Analyze BOLD images). The
        database viewer's Edit in … item on a session's menu writes the same
        notebook.

        destination is a folder or .ipynb path; by default the file goes in
        the session's cache folder (pglDatabase.getSessionCacheFolder) under
        notebooks/, as "Session <ID>.ipynb", numbered so an existing notebook
        is never replaced. openEditor=False only writes it. settingsName: the
        database settings, for the cache folder.

        Returns the notebook's Path, or None when nothing was written.

        Example:
            pglSession.newNotebook(42, imports=["bold"], help=["bold"])
        """
        from .pglDatabase import pglDatabase
        from .pglDialog import pglDialogs

        imports, helpTopics = [imports] if isinstance(imports, str) else list(imports), [help] if isinstance(help, str) else list(help)
        unknown = [topic for topic in imports + helpTopics if topic not in cls._NOTEBOOK_TOPICS]
        if unknown:
            pglMessages.warning(f"There is no notebook topic {unknown[0]!r}. The topics: {', '.join(cls._NOTEBOOK_TOPICS)}.")
            return None
        try:
            sessionID = int(sessionID)
        except (TypeError, ValueError):
            pglMessages.warning(f"{sessionID!r} is not a session ID. Pass the session's number, e.g. pglSession.newNotebook(42).")
            return None
        if destination is None:
            folder = pglDatabase.getSessionCacheFolder(sessionID, settingsName=settingsName)
            if folder is None: return None
            destination = folder / "notebooks"
        try:
            folder = Path(destination).expanduser()
            if folder.suffix.lower() == ".ipynb": path = folder
            else:
                # Session 42.ipynb, then Session 42 (2).ipynb, ...: never write over a notebook someone may have worked in
                path = folder / f"Session {sessionID}.ipynb"
                number = 2
                while path.exists(): path, number = folder / f"Session {sessionID} ({number}).ipynb", number + 1
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cls._notebookContents(sessionID, imports, helpTopics), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        except (OSError, TypeError, ValueError) as error:
            pglMessages.warning(f"Cannot write the notebook to {str(destination)!r}. {error} Pass another destination=.")
            return None
        pglMessages.message(f"Wrote a notebook for session {sessionID} to {path}.")
        if openEditor: pglDialogs._openInEditor(path)
        return path

    # ++++++++++++++++++++++++++ _notebookContents +++++++++++++++++++++++++++
    @classmethod
    def _notebookContents(cls, sessionID, imports, helpTopics):
        """newNotebook's notebook (nbformat 4): Imports, Load session, Help (the commands of each help topic), Notebook code (an empty code
        cell), Save notebook; sections in the ---/title/--- style."""
        import uuid
        # every cell has its own id (nbformat 4.5)
        def markdown(text): return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": text.splitlines(keepends=True)}
        def code(text): return {"cell_type": "code", "execution_count": None, "id": uuid.uuid4().hex[:8], "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}
        def raw(text): return {"cell_type": "raw", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": text.splitlines(keepends=True)}
        def section(title): return markdown(f"---\n\n{title}\n\n---")

        importLines = ["from pgl import pglDatabase"]
        for topic in imports:
            importLines += [line for line in cls._NOTEBOOK_TOPICS[topic]["imports"] if line not in importLines]
        cells = [section("Imports"), code("\n".join(importLines)), section("Load session"), code(f"sessionID = {sessionID}\nsession = pglDatabase.loadSession(sessionID)")]
        # the help: a raw cell (not run, and its text can be selected and copied in any editor), a command per line with what it
        # does as a comment (lined up in each section), so a copied line runs as it is; in sections, each under a comment of its title,
        # a blank line between
        if helpTopics: cells.append(section("Help"))
        for topic in helpTopics:
            entry = cls._NOTEBOOK_TOPICS[topic]
            lines = [f"# {entry['label']}. More on any command: {entry['more']}"]
            for title, rows in entry["help"]: lines += ["", f"# {title}"] + pglHelp.commandLines(rows)
            cells.append(raw("\n".join(lines)))
        # where the analysis goes: an empty code cell, so cells added after it are code (editors such as VS Code give a new cell the type of
        # the one above it, which after the help would be raw)
        cells += [section("Notebook code"), code("")]
        # archive the notebook and publish a checkpoint, named for what the notebook is for (the topics chosen) or "Analysis"
        topics = list(dict.fromkeys(imports + helpTopics))
        checkpointName = ", ".join(cls._NOTEBOOK_TOPICS[topic]["checkpointName"] for topic in topics) or "Analysis"
        cells += [section("Save notebook"), code(f"session.saveNotebook(checkpointName={json.dumps(checkpointName, ensure_ascii=False)})")]
        return {"cells": cells, "metadata": {"kernelspec": {"display_name": "pgl", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}

    # +++++++++++++++++++++++++++ _selectNotebook ++++++++++++++++++++++++++++
    def _selectNotebook(self, notebook):
        """Pick a saved notebook by number, name, or latest; message and None if none matches.

        Shared by displayNotebook() and runNotebook(). The returned entry from
        _savedNotebooks() gains its list "number".
        """
        notebooks = self._savedNotebooks()
        if not notebooks:
            pglMessages.message("No notebooks have been saved in this session. Archive the current notebook with session.saveNotebook().")
            return None

        # Select by number, by name, or the latest when no argument is given.
        number = None
        if notebook is None:
            number = len(notebooks) - 1
        elif type(notebook) is int and -len(notebooks) <= notebook < len(notebooks):
            number = notebook % len(notebooks)
        elif isinstance(notebook, str) and notebook.strip():
            number = next((index for index in reversed(range(len(notebooks))) if notebooks[index]["name"].casefold() == notebook.strip().casefold()), None)

        if number is None:
            pglMessages.message(f"No saved notebook matches {notebook!r}.")
            self._printNotebookList(notebooks)
            return None
        return {**notebooks[number], "number": number}

    # ++++++++++++++++++++++++++ _savedNotebooks +++++++++++++++++++++++++++++
    def _savedNotebooks(self):
        """Return every saved notebook product from history, oldest first.

        Used by displayNotebook() and printNotebooks(). Only committed products
        of kind "notebook" from successful actions are included. updatedBy is
        the list position of the version that updated (superseded) an entry,
        or None for the newest version of each name. operatingSystem and
        python come from the saving action's recorded environment.
        """
        from .pglPipeline import pglActionStatus

        records = [
            (index, entry, record)
            for index, entry in enumerate(self.actionHistory) if entry.actionStatus == pglActionStatus.SUCCESS
            for record in entry.actionProducts if record.get("recordStatus") == "committed" and record.get("kind") == "notebook"
        ]

        notebooks = [
            {"historyIndex": index, "name": record.get("name") or "", "productID": record.get("productID"), "savedAt": entry.runDateTime, "metadata": record.get("metadata") or {}, "updatedBy": None,
             "operatingSystem": (entry.actionEnvironment or {}).get("operatingSystem") or {}, "python": (entry.actionEnvironment or {}).get("python") or {}}
            for index, entry, record in records
        ]

        # An update is recorded on the newer product's revision metadata.
        position = {item["productID"]: number for number, item in enumerate(notebooks)}
        for number, item in enumerate(notebooks):
            older = ((item["metadata"].get("_productRevision") or {}).get("supersedesProductID"))
            if older in position: notebooks[position[older]]["updatedBy"] = number
        return notebooks

    # ++++++++++++++++++++++++ _printNotebookList ++++++++++++++++++++++++++++
    def _printNotebookList(self, notebooks, verbose=False):
        """Print saved notebooks with the numbers displayNotebook() accepts; verbose adds their environment."""
        from datetime import datetime

        pglMessages.print("Saved notebooks (view one with session.displayNotebook(number), or run it in your code editor with session.runNotebook(number)):")
        width = max(len(item["name"]) for item in notebooks)

        for number, item in enumerate(notebooks):
            metadata = item["metadata"]
            contents = ", ".join(f"{metadata[key]} {label}" for key, label in (("nSections", "sections"), ("nFigures", "figures")) if isinstance(metadata.get(key), int))

            # History records ISO timestamps; show them as a readable local time.
            try:
                savedAt = datetime.fromisoformat(item["savedAt"]).strftime("%b %d, %Y %H:%M")
            except (TypeError, ValueError):
                savedAt = item["savedAt"] or "at an unrecorded time"

            updated = f"; updated by {item['updatedBy']}" if item["updatedBy"] is not None else ""
            savedBy = f" by {metadata['savedBy']}" if isinstance(metadata.get("savedBy"), str) and metadata["savedBy"] else ""
            pglMessages.print(f"  {number:>2}  {item['name']:<{width}}  saved {savedAt}{savedBy} (history entry {item['historyIndex']})" + (f", {contents}" if contents else "") + updated)
            if verbose:
                for line in self._notebookEnvironmentLines(item): pglMessages.print(f"        {line}")

    # +++++++++++++++++++++ _notebookEnvironmentLines +++++++++++++++++++++++
    def _notebookEnvironmentLines(self, item):
        """Describe where a saved notebook was archived, one short line per part.

        Shared by printNotebooks(verbose=True) and the notebook viewer.
        Notebooks saved before environments were recorded still show OS and
        Python, which every action's history records.
        """
        lines = []
        system, python = item.get("operatingSystem") or {}, item.get("python") or {}
        if system or python:
            osText = f"macOS {system['macOSVersion']}" if system.get("macOSVersion") else " ".join(str(system[key]) for key in ("system", "release") if system.get(key))
            if system.get("machine"): osText += f" ({system['machine']})"
            pythonText = f"Python {str(python['version']).split()[0]}" if python.get("version") else ""
            lines.append("; ".join(part for part in (osText.strip(), pythonText) if part))

        environment = item["metadata"].get("environment")
        if not isinstance(environment, dict):
            lines.append("Conda environment and PGL checkout were not recorded for this save.")
            return lines

        conda = environment.get("conda")
        if isinstance(conda, dict):
            listHash = f" (package list {conda['packagesSha256'][:8]})" if conda.get("packagesSha256") else ""
            lines.append(f"Conda: {conda.get('name', '?')}, {conda.get('nPackages', '?')} packages{listHash}")
        else:
            lines.append("Conda: not a conda environment")

        repo = environment.get("pgl") or {}
        if repo.get("error"):
            lines.append(f"PGL: checkout not recorded ({repo['error']})")
        else:
            commit = str(repo.get("commit") or "unknown")
            changes = f"local changes in {repo.get('nChangedFiles')} files (hash {repo['localChangesSha256'][:8]})" if repo.get("localChangesSha256") else "no local changes"
            lines.append(f"PGL {repo.get('version', '?')}: commit {commit[:10]} on {repo.get('branch', '?')}, {changes}")
        return lines

    # +++++++++++++++++++++++++++ getPipeline +++++++++++++++++++++++++++++++
    def getPipeline(self, name=None, *, currentCheckpointOnly=False, compatibility="loose", skipMissingActions=False, settings=None, settingsName=None, storageOptionsByBackend=None, sslRootCert=None):
        """History and products: Extract the full recorded recipe, including the raw import actions.

        User-facing convenience wrapper for pglDatabase.getSessionPipeline().

        With a saved checkpoint baseline:
            replayInput identifies the recorded raw checkpoint. Set
            currentCheckpointOnly=True to extract only actions saved at this
            checkpoint and record its parent as the input, if any.
            Pass a session explicitly when the first selected step requires one.

        Without a saved checkpoint baseline:
            Extract the full working history.

        Loose compatibility uses current defaults for added settings.
        Strict compatibility requires the recorded settings to match.
        skipMissingActions=True omits unavailable actions with a warning.

        Returns:
            An extracted pipeline, or None when configuration/connection is
            unavailable or extraction is refused through a handled warning.
            Invalid ancestry, unsupported replay contracts, and metadata
            errors propagate.

        May read SQL metadata and archived manifest/history files.
        Does not load scientific payload arrays, modify session history,
        save a recipe, or execute actions.

        Example:
            pipeline = session.getPipeline(name="preprocessing")
            checkpointPipeline = session.getPipeline(currentCheckpointOnly=True)
        """
        from .pglDatabase import pglDatabase

        return pglDatabase.getSessionPipeline(self, name=name, currentCheckpointOnly=currentCheckpointOnly, compatibility=compatibility, skipMissingActions=skipMissingActions, settings=settings, settingsName=settingsName, storageOptionsByBackend=storageOptionsByBackend, sslRootCert=sslRootCert)
        
    def exportFig(self, fig, filename=None, *, filesystem=None, storageOptions=None, dpi=100, overwrite=True):
        """Figures: Export a figure or open it in the browser.

        With no filename, render a temporary PNG and open it in the browser,
        including when called from Jupyter. No inline image is displayed.

        Filenames support local paths, ~, and fsspec URLs.
        Failures warn and return None rather than failing the analysis.

        Filesystem and rendering operations are delegated to pglStorage.

        Example:
            session.exportFig(fig, "figures/motion.png")
        """
        from .pglStorage import pglStorage

        return pglStorage.exportFig(fig, filename, filesystem=filesystem, storageOptions=storageOptions, dpi=dpi, overwrite=overwrite)
    
    def exportFigRows(self, filename=None, *, filesystem=None, storageOptions=None, dpi=100, overwrite=True, maxPixels=100_000_000):
        """Figures: Collect figure rows for a single PNG through pglStorage.

        add(fig) renders a row without retaining the figure.
        finish() explicitly saves the combined image.
        close() removes temporary files without saving unfinished output.

        None disables export. Export errors warn without failing analysis.

        Example:
            rows = session.exportFigRows("figures/runs.png")
            rows.add(fig)
            rows.finish()
        """
        from .pglStorage import pglStorage

        return pglStorage.exportFigRows(filename, filesystem=filesystem, storageOptions=storageOptions, dpi=dpi, overwrite=overwrite, maxPixels=maxPixels)
    
    # +++++++++++++++++++++++++ getBehaviorData +++++++++++++++++++++++++++++
    def getBehaviorData(self):
        """Behavior #2: Return or construct this session's comprehensive behavioral matrix.

        Called directly by users and internally by getBehaviorTable().

        First access reads behavioral sources, constructs a pglDataMatrix,
        validates its behavioral contract, and attaches it under
        self.dataMatrices["behavior"].

        Subsequent access validates and returns the existing attachment.
        An invalid attachment raises rather than being silently replaced.
        Source or code changes do not automatically rebuild an existing matrix.

        Returns:
            The session-owned behavioral pglDataMatrix.

        Extraction or validation failures propagate. A failed initial
        construction does not replace the session's attachment dictionary.

        Does not access MNE payloads or publish database/Zarr records.
        saveSession() explicitly persists attached matrices through
        pglDatabase; saveRawSession() omits them.

        Example:
            behavior = session.getBehaviorData()
        """
        from .pglBehavior import pglBehavior
        from .pglData import pglDataMatrix

        matrixName = "behavior"

        if matrixName in self.dataMatrices:
            matrix = self.dataMatrices[matrixName]

            if not isinstance(matrix, pglDataMatrix):
                raise TypeError(f"dataMatrices[{matrixName!r}] must be a pglDataMatrix.")

            pglBehavior._requireBehaviorData(matrix)
            return matrix

        # Construct and validate completely before installing the attachment.
        matrix = pglBehavior.extractSession(self, name=matrixName)
        pglBehavior._requireBehaviorData(matrix)

        # Assign a new dictionary so trait observers can see the attachment.
        # The matrix itself is not copied.
        self.dataMatrices = {**self.dataMatrices, matrixName: matrix}

        return matrix

    def getBehaviorTable(self, taskName=None,**options):
        """Behavior #1: Return behavioral trials as an independent pandas DataFrame.

        Obtains the session-owned behavioral matrix internally. If absent,
        constructs and attaches it; otherwise reuses the existing matrix.
        Users do not need to call getBehaviorData() first.

        Returns None with a pglMessages.warning for invalid table requests,
        missing/ambiguous task selections, unavailable requested columns,
        and unimplemented projection features.

        Source-extraction failures, malformed scientific data, and unexpected
        implementation errors still propagate.

        Each row represents a selected recorded trial START. Unanswered and
        incomplete trials are retained. The DataFrame index preserves source
        matrix trial IDs; sourceTrialNum contains the recorded trial number.

        Task selection
        --------------
        taskName : str, optional
            Exact match against recorded taskSaveName, not the human-readable
            taskName. Example: "memoryDescriptionTask".
        taskIndex : int, optional
            Zero-based task index, resolved independently within each run.
        taskSelection : "all", optional
            Include trials from all tasks.

        Specify at most one task-selection option. Without one, each run
        must contain exactly one task. Missing or ambiguous matches produce
        a warning and return None; no partial table is returned.
        Automatic main-task resolution is not yet implemented.

        Response summaries
        ------------------
        responsePolicy : {"first", "last"}, default "first"
            Select the summary response by RECORDED EVENT ORDER, not sorted
            timestamp order. responseCount always counts all accepted
            response events associated with the trial, not physical keys.
        includeAllResponses : bool, default False
            Add response1, responseType1, responseTime1, etc., while retaining
            the ordinary summary columns. All times use the same reference.

        Response timing
        ---------------
        responseReference : {"trial", "segment", "trigger"}, default "trial"
            responseTime = response timestamp - reference timestamp, seconds.

            "trial":
                Use the recorded trial START timestamp.
            "segment":
                Require exactly one associated task-scoped segment boundary.
            "trigger":
                Require exactly one eligible associated task-scoped event
                with the requested recorded trigger name.

        segmentNum : int, required for segment timing
            Recorder's ZERO-BASED segment number. segmentNum=1 means the
            second segment; segmentNum=2 means the third.
        segmentBoundary : {"start", "end"}, default "start"
            Use an actually recorded boundary. Segment END events are not
            inferred from the next boundary.
        triggerName : str, required for trigger timing
            Exact recorded trigger name.
        requireTriggerSent : bool, default True
            Trigger timing requires recorded triggerSent=True.
            With False, failed or unspecified attempts also become eligible;
            multiple eligible attempts make the reference ambiguous.

        segmentNum and a nondefault segmentBoundary require segment timing.
        triggerName and requireTriggerSent=False require trigger timing.
        Invalid combinations warn and return None.

        Missing or ambiguous recorded references produce missing responseTime,
        not missing responses. The table is still returned with diagnostics.
        Nonfinite/missing timestamps also produce missing latency.
        Negative offsets are preserved and diagnosed, never clipped.

        Recorded order and timestamp order can differ: a response may be
        appended after a segment transition while carrying an earlier input
        timestamp. A segment START is not automatically verified stimulus
        onset. Timestamps are compared only within the associated trial;
        no run-level temporal trigger association is performed.

        Timing details are available in:
            trials.attrs["viewSpecification"]
            trials.attrs["responseTimingDiagnostics"]
            trials.attrs["responseTimingReferences"]

        Display and column selection
        ----------------------------
        includeAllColumns : bool, default False
            Show internal indices, taskSaveName, and unsupported field markers.
            Also enables numbered response expansion, even if
            includeAllResponses=False was supplied.

            Defaults hide runIndex, taskIndex, taskSaveName,
            trialStartEventIndex, responseEventIndex and numbered variants,
            and fields marked extractionStatus="unsupported".

            This means all available TRIAL TABLE columns, not raw event rows,
            configuration export, or unimplemented trigger expansion.
        columns : list[str] or tuple[str], optional
            Return exactly these columns in the requested order. Explicit
            selection can expose otherwise hidden or absent parameter fields.
            Unknown or duplicate column names warn and return None.
            Requesting numbered response columns enables response expansion.
            Numbered columns exist only up to the maximum recorded response
            count among the selected trials.

        Automatically returned parameters must be present in at least one
        selected trial. Parameters belonging only to other tasks are omitted,
        even with includeAllColumns=True. Current encoding treats recorded
        None and absence alike; recorded floating NaNs remain present.

        Fixed-length vectors become zero-based ComponentN columns. Missing
        integer/Boolean/string values use pandas nullable representations.
        Absent floating values appear as NaN; ordinary pandas float columns
        do not distinguish them from recorded NaNs. The comprehensive matrix's
        presence masks preserve that distinction.

        Unsupported markers identify an encoding limitation, not preserved
        original scientific values. Column metadata is stored in:
            trials.attrs["columnMetadata"]

        Current feature limits
        ----------------------
        includeTriggers : bool, default True
            Wide trigger-column expansion is not implemented. If trigger
            records are detected anywhere in the comprehensive matrix,
            this request warns and returns None.

            Use includeTriggers=False to generate a table without wide
            trigger columns. Trigger timing references STILL WORK with
            includeTriggers=False; source trigger records are not removed.
        includeConfiguration : bool, default False
            Configuration projection is not implemented.
            True produces a warning and returns None.

        Examples
        --------
        trials = session.getBehaviorTable(taskName="memoryDescriptionTask")

        # Relative to recorded segment 1 START, not verified visual onset.
        trials = session.getBehaviorTable(taskName="memoryDescriptionTask", responseReference="segment", segmentNum=1)

        # Trigger reference without the unimplemented wide trigger columns.
        trials = session.getBehaviorTable(taskName="memoryDescriptionTask", responseReference="trigger", triggerName="stimulusOnset", includeTriggers=False)

        trials = session.getBehaviorTable(taskName="memoryDescriptionTask", includeAllColumns=True)
        trials = session.getBehaviorTable(taskName="memoryDescriptionTask", columns=["runName", "sourceTrialNum", "responseTime"])

        # Check for a rejected request before using the result.
        if trials is not None:
            print(trials.head())

        Side effects and persistence
        ----------------------------
        First access may read behavioral sources and attach a working matrix,
        even if subsequent table-option validation rejects the request.
        Existing attachments are validated rather than silently replaced.
        They are not automatically rebuilt after source or code changes.

        Projection may materialize matrix arrays. Editing the returned
        DataFrame does not modify the source matrix.

        Does not automatically save database records or Zarr payloads.
        Use session.saveSession() to persist attached matrices explicitly.
        """
        from .pglBehavior import pglBehavior

        return pglBehavior.getBehaviorTable(self.getBehaviorData(), taskName=taskName, **options)
    
    ################################################################
    # Display an existing stimulus movie
    ################################################################
    def displayStimulus(self, runIndex=0, *, cacheDirectory=None):
        """Information #4: Open a registered stimulus movie in the OS default application.

        runIndex is a zero-based behavioral run index.
        Saved movies are retrieved into the local cache when necessary.

        Missing attachments warn and return None. Missing or corrupt
        registered payloads raise through getDerivedFile(); they are never
        silently regenerated.

        Returns the local movie Path after a successful launch request.
        Does not generate movies or save a database checkpoint.

        Example:
            session.displayStimulus(0)
        """
        import os
        import subprocess
        import sys

        if type(runIndex) is not int:
            raise TypeError("runIndex must be an integer.")
        if not 0 <= runIndex < len(self.runs or []):
            raise ValueError("runIndex is outside this session's runs.")

        name = f"stimulusMovie.run{runIndex:06d}"
        moviePath = self.getDerivedFile(name, cacheDirectory=cacheDirectory)

        if moviePath is None:
            pglMessages.warning(
                f"No stimulus movie is attached for run {runIndex}. "
                "Run pglActions.makeStimulusMovie first "
                f"(configure runIndices=[{runIndex}], or None for all runs)."
            )
            return None

        # Pass the filename directly, without shell interpolation.
        # Cache files remain available after the external application opens.
        filename = str(moviePath)

        if sys.platform == "darwin":
            subprocess.run(["open", filename], check=True)
        elif os.name == "nt":
            os.startfile(filename)
        elif sys.platform.startswith("linux"):
            subprocess.run(["xdg-open", filename], check=True)
        else:
            raise NotImplementedError(f"Default movie launching is unsupported on {sys.platform!r}.")

        return moviePath
    
    ################################################################
    # Validate a portable scan/run correspondence record
    ################################################################
    @staticmethod
    def _validateScanRunCorrespondence(record):
        """Return an independent validated correspondence record.

        UUIDs identify acquisitions, not exact scientific content revisions.
        This checks the portable schema only; resolution checks the session.
        """
        from uuid import UUID

        if type(record) is not dict or set(record) != {"schemaVersion", "pairs"}:
            raise ValueError("Scan/run correspondence requires schemaVersion and pairs.")
        if type(record["schemaVersion"]) is not int or record["schemaVersion"] != 1:
            raise ValueError("Unsupported scan/run correspondence schemaVersion.")
        if type(record["pairs"]) is not list:
            raise TypeError("Scan/run correspondence pairs must be a list.")

        pairs = []
        usedScans, usedBehavior = set(), set()

        for position, pair in enumerate(record["pairs"]):
            if type(pair) is not dict or set(pair) != {"scanUUID", "behaviorDataUUID"}:
                raise ValueError(f"Correspondence pair {position}: invalid fields.")

            for name in ("scanUUID", "behaviorDataUUID"):
                value = pair[name]
                if not isinstance(value, str):
                    raise TypeError(f"Correspondence pair {position}: {name} must be a UUID string.")

                try:
                    canonical = str(UUID(value))
                except (ValueError, AttributeError):
                    raise ValueError(f"Correspondence pair {position}: invalid {name}.") from None

                if canonical != value:
                    raise ValueError(f"Correspondence pair {position}: {name} must use canonical lowercase UUID formatting.")

            scanUUID, behaviorUUID = pair["scanUUID"], pair["behaviorDataUUID"]
            if scanUUID in usedScans:
                raise ValueError(f"Correspondence pair {position}: MRI scan identity is repeated.")
            if behaviorUUID in usedBehavior:
                raise ValueError(f"Correspondence pair {position}: behavioral data identity is repeated.")

            usedScans.add(scanUUID)
            usedBehavior.add(behaviorUUID)
            pairs.append({"scanUUID": scanUUID, "behaviorDataUUID": behaviorUUID})

        return {"schemaVersion": 1, "pairs": pairs}

    ################################################################
    # Verify that a behavioral identity exists in its saved data file
    ################################################################
    @staticmethod
    def _requireSavedBehaviorIdentity(run, runIndex, expectedUUID):
        """Verify a matched run's UUID against its backing data.json.

        Reads saved behavioral JSON, not task files or MRI voxel data.
        Does not compare scientific contents: repaired working data may differ.

        Missing legacy identities require an explicit migration. Never invent
        an identity or rewrite the acquisition file during matching.
        """
        import json
        import posixpath
        from uuid import UUID

        if run.filesystem is None or not run.fullDataPath:
            raise ValueError(
                f"Run {runIndex}: matching currently requires a file-backed run "
                "with a UUID recorded in data.json."
            )

        path = posixpath.join(run.fullDataPath, "data.json")

        def uniqueKeys(pairs):
            result = {}
            for key, value in pairs:
                if key in result: raise ValueError(f"Run {runIndex}: duplicate JSON key {key!r} in data.json.")
                result[key] = value
            return result

        # A checkpoint filesystem verifies source bytes when opened.
        # Ordinary filesystems retain their existing access behavior.
        with run.filesystem.open(path, "rt", encoding="utf-8") as source:
            document = json.load(source, object_pairs_hook=uniqueKeys)

        if not isinstance(document, dict):
            raise ValueError(f"Run {runIndex}: data.json must contain a JSON object.")

        savedUUID = document.get("uuid")
        if not isinstance(savedUUID, str) or not savedUUID:
            raise ValueError(
                f"Run {runIndex}: data.json has no saved UUID. "
                "An explicit identity migration is required before durable matching; "
                "the acquisition file was not modified."
            )

        try:
            canonical = str(UUID(savedUUID))
        except (ValueError, AttributeError):
            raise ValueError(f"Run {runIndex}: data.json contains an invalid UUID.") from None

        if canonical != savedUUID:
            raise ValueError(f"Run {runIndex}: saved UUID is not in canonical lowercase format.")
        if savedUUID != expectedUUID:
            raise ValueError(
                f"Run {runIndex}: current behavioral data UUID differs from data.json. "
                "Refusing to attach a correspondence to an unverified acquisition identity."
            )

    ################################################################
    # Resolve portable identities against current session collections
    ################################################################
    def _resolveScanRunCorrespondence(self, record):
        """Return current zero-based (scanIndex, runIndex) pairs.

        Resolves identities afresh so collection reordering is safe.
        Missing or ambiguous matched identities raise rather than disappear.

        May load behavioral data to inspect UUIDs. Does not load tasks, MRI
        headers, or voxel arrays. Matched behavioral identities are checked
        against saved data.json on every resolution.

        Concurrent collection/data mutation is unsupported.
        """
        record = self._validateScanRunCorrespondence(record)
        if not record["pairs"]: return []

        runs = list(self.runs or [])
        scans = list(self.mri.scans) if self.mri is not None else []

        scanPositions, behaviorPositions = {}, {}

        for index, scan in enumerate(scans):
            identifier = scan.uuid
            if isinstance(identifier, str) and identifier:
                scanPositions.setdefault(identifier, []).append(index)

        for index, run in enumerate(runs):
            data = run.data
            if data is None:
                raise ValueError(f"Run {index}: behavioral data is unavailable; correspondence cannot be resolved safely.")

            identifier = data.uuid
            if isinstance(identifier, str) and identifier:
                behaviorPositions.setdefault(identifier, []).append(index)

        resolved = []

        for position, pair in enumerate(record["pairs"]):
            scanMatches = scanPositions.get(pair["scanUUID"], [])
            runMatches = behaviorPositions.get(pair["behaviorDataUUID"], [])

            if not scanMatches:
                raise ValueError(f"Correspondence pair {position}: matched MRI scan {pair['scanUUID']} is absent.")
            if len(scanMatches) != 1:
                raise ValueError(f"Correspondence pair {position}: MRI identity occurs at multiple indices {scanMatches}.")

            if not runMatches:
                raise ValueError(f"Correspondence pair {position}: matched behavioral data {pair['behaviorDataUUID']} is absent.")
            if len(runMatches) != 1:
                raise ValueError(f"Correspondence pair {position}: behavioral identity occurs at multiple run indices {runMatches}.")

            scanIndex, runIndex = scanMatches[0], runMatches[0]
            self._requireSavedBehaviorIdentity(runs[runIndex], runIndex, pair["behaviorDataUUID"])
            resolved.append((scanIndex, runIndex))

        return resolved

    ################################################################
    # Set scan/run matches using simple current collection indices
    ################################################################
    def setScanRunMatches(self, matches, *, verbose=True):
        """Scan/run matching #1: Replace scan/run correspondence after validating every pair.

        matches:
            One (scanIndex, runIndex) tuple, or a list/tuple of pairs.
            All indices are zero-based. An empty collection explicitly clears
            matches while retaining a configured correspondence record.

        Each scan/run may appear once. Unmatched acquisitions are permitted.
        Stores scan.uuid and run.data.uuid, never authoritative indices.

        Returns the resolved list of index pairs.
        Validation failure leaves the previous correspondence unchanged.

        Changes working metadata only. Use saveSession() to preserve it with
        session contents. Does not establish volume correspondence or clock alignment.

        Example:
            session.setScanRunMatches([(4, 0), (5, 1)])   # (scanIndex, runIndex) pairs
        """
        import numpy as np
        from numbers import Integral

        if type(verbose) is not bool: raise TypeError("verbose must be Boolean.")

        def isIndex(value):
            return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))

        if isinstance(matches, tuple) and len(matches) == 2 and all(isIndex(value) for value in matches):
            matches = [matches]
        if not isinstance(matches, (list, tuple)):
            raise TypeError("matches must be a (scanIndex, runIndex) tuple or a list/tuple of pairs.")

        runs = list(self.runs or [])
        scans = list(self.mri.scans) if self.mri is not None else []
        requested = []
        usedScans, usedRuns = set(), set()

        # Validate all index selections before loading behavioral data.
        for position, pair in enumerate(matches):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"Match {position}: expected (scanIndex, runIndex).")
            if not all(isIndex(value) for value in pair):
                raise TypeError(f"Match {position}: indices must be integers, not Boolean.")

            scanIndex, runIndex = map(int, pair)
            if not 0 <= scanIndex < len(scans): raise IndexError(f"Invalid MRI scan index: {scanIndex}")
            if not 0 <= runIndex < len(runs): raise IndexError(f"Invalid behavioral run index: {runIndex}")
            if scanIndex in usedScans: raise ValueError(f"MRI scan {scanIndex} appears in more than one match.")
            if runIndex in usedRuns: raise ValueError(f"Behavioral run {runIndex} appears in more than one match.")

            usedScans.add(scanIndex)
            usedRuns.add(runIndex)
            requested.append((scanIndex, runIndex))

        pairs = []

        for scanIndex, runIndex in requested:
            data = runs[runIndex].data
            if data is None: raise ValueError(f"Run {runIndex}: behavioral data is unavailable.")

            pairs.append({
                "scanUUID": scans[scanIndex].uuid,
                "behaviorDataUUID": data.uuid,
            })

        record = self._validateScanRunCorrespondence({"schemaVersion": 1, "pairs": pairs})
        resolved = self._resolveScanRunCorrespondence(record)

        if resolved != requested:
            raise ValueError("Session collections changed while preparing correspondence.")

        # Install once, after schema, uniqueness, and saved identity checks.
        self.scanRunCorrespondence = record

        if verbose:
            self.printScanRunMatches()
            pglMessages.message("Correspondence updated in memory. Use saveSession() to preserve matches with the session's MRI, behavioral contents, and derived products.")

        return list(resolved)

    ################################################################
    # Get current index pairs from the stored correspondence
    ################################################################
    def getScanRunMatches(self):
        """Scan/run matching #4: Return a new list of current (scanIndex, runIndex) tuples.

        Raises if correspondence is unset, invalid, missing an endpoint, or
        ambiguous. An explicitly configured empty correspondence returns [].

        Does not infer matches or modify stored correspondence.

        Example:
            matches = session.getScanRunMatches()
        """
        if self.scanRunCorrespondence is None:
            raise ValueError("Scan/run correspondence is not configured. Use setScanRunMatches().")

        return self._resolveScanRunCorrespondence(self.scanRunCorrespondence)

    ################################################################
    # Print resolved pairs and unmatched acquisition indices
    ################################################################
    def printScanRunMatches(self):
        """Scan/run matching #2: Report correspondence without reading MRI headers or task data.

        Example:
            session.printScanRunMatches()
        """
        if self.scanRunCorrespondence is None:
            pglMessages.message("Scan/run correspondence is not configured.")
            return

        matches = self.getScanRunMatches()
        runs = list(self.runs or [])
        scans = list(self.mri.scans) if self.mri is not None else []
        matchedScans = {scanIndex for scanIndex, _ in matches}
        matchedRuns = {runIndex for _, runIndex in matches}

        def displayIndices(indices):
            return ", ".join(str(index) for index in indices) or "(none)"

        pglMessages.message(f"Scan/run correspondence: {len(matches)} matched pairs; indices are zero-based.")

        for scanIndex, runIndex in matches:
            name = " ".join((scans[scanIndex].name or "unnamed").split())
            pglMessages.message(f"  MRI scan {scanIndex} ({name}) ↔ behavioral run {runIndex}")

        unmatchedScans = [index for index in range(len(scans)) if index not in matchedScans]
        unmatchedRuns = [index for index in range(len(runs)) if index not in matchedRuns]

        pglMessages.message(f"  Unmatched MRI scans: {displayIndices(unmatchedScans)}")
        pglMessages.message(f"  Unmatched behavioral runs: {displayIndices(unmatchedRuns)}")
        pglMessages.message("  These are acquisition matches only; volume correspondence and clock alignment are separate.")

    ################################################################
    # Save correspondence as a standalone portable JSON document
    ################################################################
    def saveScanRunMatches(self, filename, *, filesystem=None):
        """Scan/run matching: Save validated correspondence without overwriting an existing file.

        filename supports a local path or an fsspec URL. An explicit filesystem
        may be supplied. Local ~ is expanded.

        Validates against the current session before writing.
        Writes UUID pairs only—not indices, paths, data, or action history.
        Reads the destination back to verify exact bytes.

        Returns the destination path in the resolved filesystem.
        Does not publish a database checkpoint or modify acquisition files.

        Failed writes may leave a partial destination. No automatic deletion
        or overwrite occurs. The supplied filesystem remains caller-owned.

        Example:
            session.saveScanRunMatches("scanRunMatches.json")
        """
        import json
        import os
        import posixpath
        from pathlib import Path
        from fsspec import AbstractFileSystem
        from fsspec.core import url_to_fs
        from fsspec.implementations.local import LocalFileSystem

        if self.scanRunCorrespondence is None:
            raise ValueError("No correspondence to save. Use setScanRunMatches() first.")

        record = self._validateScanRunCorrespondence(self.scanRunCorrespondence)
        self._resolveScanRunCorrespondence(record)

        pathText = os.fspath(filename)
        if not isinstance(pathText, str) or not pathText.strip():
            raise ValueError("filename must be a nonempty path.")
        if any(character in pathText for character in ("\x00", "\n", "\r")):
            raise ValueError("filename must not contain NUL or newlines.")
        if filesystem is not None and not isinstance(filesystem, AbstractFileSystem):
            raise TypeError("filesystem must be an fsspec filesystem.")

        if filesystem is None:
            if "://" not in pathText and "::" not in pathText:
                pathText = str(Path(pathText).expanduser().absolute())
            filesystem, destination = url_to_fs(pathText)
        else:
            destination = filesystem._strip_protocol(pathText)
            if isinstance(filesystem, LocalFileSystem):
                destination = str(Path(destination).expanduser().absolute())

        if filesystem.exists(destination):
            raise FileExistsError(f"Correspondence destination already exists: {destination}")
        if isinstance(filesystem, LocalFileSystem) and os.path.lexists(destination):
            raise FileExistsError(f"Correspondence destination already exists: {destination}")

        content = (json.dumps(record, sort_keys=True, indent=4, allow_nan=False) + "\n").encode("utf-8")
        if len(content) > 16 * 1024 * 1024:
            raise ValueError("Correspondence exceeds the supported 16 MiB document size.")

        parent = posixpath.dirname(destination)
        if parent: filesystem.makedirs(parent, exist_ok=True)

        # Exclusive creation prevents deliberate replacement of an existing file.
        with filesystem.open(destination, "xb") as target:
            if target.write(content) != len(content):
                raise OSError("Incomplete scan/run correspondence write.")

        with filesystem.open(destination, "rb") as source:
            if source.read(len(content) + 1) != content:
                raise ValueError("Saved scan/run correspondence failed byte verification.")

        pglMessages.message(f"Saved {len(record['pairs'])} scan/run matches to {destination}. This is a correspondence document, not a session checkpoint.")
        return destination

    ################################################################
    # Load and resolve a standalone correspondence document
    ################################################################
    def loadScanRunMatches(self, filename, *, filesystem=None, verbose=True):
        """Scan/run matching: Replace correspondence from JSON after complete validation.

        Resolves UUIDs against the current scan/run collections, allowing
        reordering but rejecting absent or ambiguous matched identities.

        Verifies matched behavioral UUIDs against saved data.json.
        Does not guess matches, create identities, or load scientific MRI data.

        Returns the resolved list of current index pairs.
        Read/validation failure leaves existing correspondence unchanged.

        Example:
            session.loadScanRunMatches("scanRunMatches.json")
        """
        import json
        import os
        from pathlib import Path
        from fsspec import AbstractFileSystem
        from fsspec.core import url_to_fs
        from fsspec.implementations.local import LocalFileSystem

        if type(verbose) is not bool: raise TypeError("verbose must be Boolean.")

        pathText = os.fspath(filename)
        if not isinstance(pathText, str) or not pathText.strip():
            raise ValueError("filename must be a nonempty path.")
        if any(character in pathText for character in ("\x00", "\n", "\r")):
            raise ValueError("filename must not contain NUL or newlines.")
        if filesystem is not None and not isinstance(filesystem, AbstractFileSystem):
            raise TypeError("filesystem must be an fsspec filesystem.")

        if filesystem is None:
            if "://" not in pathText and "::" not in pathText:
                pathText = str(Path(pathText).expanduser().absolute())
            filesystem, sourcePath = url_to_fs(pathText)
        else:
            sourcePath = filesystem._strip_protocol(pathText)
            if isinstance(filesystem, LocalFileSystem):
                sourcePath = str(Path(sourcePath).expanduser().absolute())

        limit = 16 * 1024 * 1024
        with filesystem.open(sourcePath, "rb") as source:
            content = source.read(limit + 1)
        if len(content) > limit:
            raise ValueError("Correspondence exceeds the supported 16 MiB document size.")

        def uniqueKeys(pairs):
            result = {}
            for key, value in pairs:
                if key in result: raise ValueError(f"Duplicate correspondence JSON key: {key!r}")
                result[key] = value
            return result

        def rejectConstant(value):
            raise ValueError(f"Nonfinite JSON constant is not permitted: {value}")

        document = json.loads(
            content.decode("utf-8"),
            object_pairs_hook=uniqueKeys,
            parse_constant=rejectConstant,
        )
        record = self._validateScanRunCorrespondence(document)
        resolved = self._resolveScanRunCorrespondence(record)

        # The old correspondence remains intact until every check succeeds.
        self.scanRunCorrespondence = record

        if verbose:
            pglMessages.message(f"Loaded scan/run correspondence from {sourcePath}.")
            self.printScanRunMatches()

        return list(resolved)
    
    @validate("mri")
    def _validateMRIOwner(self, proposal):
        """Reject sharing an MRI collection before changing the attachment.

        Type/None validation is supplied by the existing Instance trait.
        Does not load MRI arrays or inspect scientific metadata.
        """
        mri = proposal["value"]

        if mri is not None:
            owner = mri._getSession(required=False)
            if owner is not None and owner is not self:
                raise ValueError(
                    "This MRI collection already belongs to another live session. "
                    "Load a separate session, or explicitly detach it from its "
                    "current owner before transferring it."
                )

        return mri

    @observe("mri")
    def _mriOwnerChanged(self, change):
        """Maintain the MRI runtime owner after a validated attachment change.

        Covers session.add(mri), direct assignment, and checkpoint restoration.
        Does not copy history, transfer resources, or modify payloads.
        """
        previous = change["old"]
        current = change["new"]

        if current is previous: return

        # Initial trait notifications can have an undefined old value.
        if isinstance(previous, pglMRI):
            previous._unbindSession(self)

        if current is not None:
            current._bindSession(self)
            
    def export(
        self, databaseName, *, confirm=True,
        sourceStorageOptionsByBackend=None, destinationStorageOptions=None,
        sourceSSLRootCert=None, destinationSSLRootCert=None,
        lockTimeoutSeconds=30.0, ioTimeoutSeconds=60, connectTimeoutSeconds=10,
    ):
        """Save #3: Export the selected saved checkpoint to a named database profile.

        Typical use:
            result = session.export(databaseName="labArchive")

        Exports saved contents and required ancestry—not unsaved working edits.
        Does not save the working session or switch its source binding.

        confirm=True (default) asks before a new export; confirm=False prints
        the plan and proceeds without the dialog.

        Existing verified exports return without republishing. Partial exports
        and catalog conflicts are reported without overwrite or automatic reuse.

        New exports may commit destination checkpoints and immutable mappings.
        Failures propagate with exportOutcome information where available.
        An uncertain commit must be inspected before retrying; a confirmed
        commit is not undone by a later verification or cleanup failure.

        Payloads and diagnostics are never automatically deleted.
        Advanced runtime options are optional; ordinary profile defaults apply.

        Example:
            session.export("lab")   # a database profile name from pglDatabase.settings()
        """
        from .pglDatabase import pglDatabase

        return pglDatabase.exportSession(
            self, databaseName=databaseName, confirm=confirm,
            sourceStorageOptionsByBackend=sourceStorageOptionsByBackend,
            destinationStorageOptions=destinationStorageOptions,
            sourceSSLRootCert=sourceSSLRootCert,
            destinationSSLRootCert=destinationSSLRootCert,
            lockTimeoutSeconds=lockTimeoutSeconds,
            ioTimeoutSeconds=ioTimeoutSeconds,
            connectTimeoutSeconds=connectTimeoutSeconds,
        )
