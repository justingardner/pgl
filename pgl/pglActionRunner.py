################################################################
#   filename: pglActionRunner.py
#    purpose: Run a saved pipeline on a session, here or in a
#             process of its own, with what it is doing recorded
#             in the database (action_runs, migration 0027)
#         by: JLG
#       date: December 25, 2026
################################################################

import getpass
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from types import SimpleNamespace

from traitlets import Bool, Enum, HasTraits, Instance, Int, List, Unicode, Union, default, observe

from .pglMessages import pglMessages
from .pglSettings import pglTraitSettings
from .pglProgress import _pglNetworkActivity, _pglRunActivity


class _pglStartProblem(Exception):
    """A run could not be prepared to start (e.g. its code could not be sent, or its environment made): why, said to whoever started it."""


###########################################################################
class _pglImageNameError(ValueError):
    """The container image of a commit could not be named (pglActionRunnerSherlock._image): said as it is, not as SSH failing."""


class _pglStartCancelled(Exception):
    """A run was cancelled while it was prepared to start."""


class _pglRunFailed(Exception):
    """A run could not go on; the message says why (recorded as the run's error)."""


###########################################################################
###########################################################################
# Runners: what to run, starting it, and following it
###########################################################################
###########################################################################
class pglActionRunner(HasTraits):
    """Run a saved pipeline on a session and save the result as a new checkpoint, with what the run
    is doing recorded in the database, so it can be followed and cancelled from anywhere (the
    database viewer shows it as a box after the checkpoint it has saved so far).

    A checkpoint is saved as the run starts and after each step, with the steps still to run waiting
    in it, and the one saved before is then removed. So when a step fails, or the run is cancelled
    or its process dies, the checkpoint saved last holds what was done: load it and session.run()
    runs the rest, or continue the run (resume=True, Continue running in the database viewer),
    which runs the steps waiting in it and, once it has saved a checkpoint of its own, removes it.
    Cancel can instead abandon the run, removing the checkpoints it saved too.

    The run is the same wherever it runs (run()). Subclasses say where its process runs:
    pglActionRunnerLocal on this computer, pglActionRunnerSSH on another one reached over SSH
    (e.g. the database's server). A subclass supplies _launch(), which starts
    `python -m pgl.pglActionRunner run <runID>` there, and says how to tell whether that process
    is alive (_alive) and how to interrupt it at once (_interrupt). Cancel itself goes through the
    database, which the run reads with each heartbeat, so it works wherever the run is.

    A run outlasts network outages: when loading, a step, a save or recording how it ended fails
    while a connection failed or dropped, it waits for the database to answer again, as long as
    that takes, and tries again (a step from the checkpoint saved before it, since a step that
    failed part way may have changed the session). On macOS it keeps the computer from sleeping
    while it runs (caffeinate), except when the lid is closed, which sleeps it anyway: it goes on
    when the computer wakes.

    Example:
        runner = pglActionRunnerLocal(pipeline="GLM Pipeline", sessionID=31, settingsName="lagavulin")
        runner.start()            # in a process of its own, which goes on if this Python quits
        runner.status()           # its record: condition ("running", ...), step, progress, ...
        runner.cancel()           # keeps the checkpoint it saved last; cancel(abandon=True) removes it
        runner.wait()             # the sessionID of the checkpoint it saved last, or None

        pglActionRunnerLocal(pipeline="GLM Pipeline", sessionID=31).run()   # here, until done
        pglActionRunnerLocal(sessionID=58, resume=True).start()             # the steps waiting on checkpoint 58
        pglActionRunnerLocal(pipeline=pglPipeline([mriMotionCorrectAFNI()]), sessionID=31).start()   # one not saved
    """
    pipeline = Union([Int(min=0), Unicode()], default_value=None, allow_none=True, help="The saved pipeline to run: its name or ID (or, given as a pglPipeline, one not saved: see recipe)")
    recipe = Unicode(default_value=None, allow_none=True, help="A pipeline not saved to run instead (its recipe, pglPipeline.toJSON), recorded with the run; supply it as pipeline=")
    sessionID = Int(default_value=None, allow_none=True, min=0, help="The checkpoint to run it on")
    checkpointName = Unicode(default_value=None, allow_none=True, help="Name of the checkpoint the result is saved as; None uses the pipeline's name (resuming: the checkpoint's)")
    resume = Bool(False, help="Run the steps waiting to run on the checkpoint (sessionID), from a run that stopped part way, instead of a pipeline")
    settingsName = Unicode(default_value=None, allow_none=True, help="Database settings to use; None uses the default")
    runnerName = Unicode(default_value=None, allow_none=True, help="The name of the action runner settings it was made from (pglActionRunnerSettings.runner() sets it), recorded with the run so the database viewer can say where it runs; None for a runner made directly")
    runID = Int(default_value=None, allow_none=True, help="The run, once started (its row in action_runs)")

    # what kind of runner this is, as recorded (action_runs.runner); subclasses set it
    RUNNER = None
    # A database round trip can take 150-250 ms and many runs and viewers share the database, so a run reports
    # rarely: its progress with its heartbeat, once a minute, and a step starting or ending soon after (at most every
    # STEP_SECONDS). A cancel request is read with each report (a run here is interrupted at once, see _interrupt).
    HEARTBEAT_SECONDS = 60.0
    # while a run is prepared to start (_startingReport): how often its record gets the latest line of output
    STARTING_REPORT_SECONDS = 5.0
    STEP_SECONDS = 10.0
    # a running run silent for this long (three missed heartbeats) is not responding; one not started by START_SECONDS (its kind's) is lost
    SILENT_SECONDS = 3 * HEARTBEAT_SECONDS + 15
    START_SECONDS = 240.0
    ENDED = ("succeeded", "failed", "cancelled")
    # conditions of a run still at work (see _condition): a silent one may yet report again
    ACTIVE = ("starting", "running", "cancelling", "silent")
    # runner kinds: their classes (filled in as subclasses are defined)
    _runners = {}
    # called with the runID once start() has recorded the run, before its process is prepared (e.g. the viewer shows its box then); None: nothing
    _onRecorded = None

    # =====================================================================
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.RUNNER: pglActionRunner._runners[cls.RUNNER] = cls

    # =====================================================================
    def __init__(self, pipeline=None, sessionID=None, **kwargs):
        # a pipeline not saved (e.g. one action, Apply action… in the database viewer): its recipe goes with the run
        from .pglPipeline import pglPipeline
        if isinstance(pipeline, pglPipeline): pipeline, kwargs["recipe"] = None, pipeline._recipeOnly().toJSON(strict=True)
        super().__init__(pipeline=pipeline, sessionID=sessionID, **kwargs)

    # =====================================================================
    # Running
    # =====================================================================
    def start(self):
        """Start the run in a process of its own and return its runID at once, or None if it could not start (a
        warning says why). The process goes on if this Python, or the database viewer, quits."""
        runID = self._record()
        if runID is None: return None
        # whoever started it can show it now, before the slower part (its process prepared and started): e.g. the viewer's box
        if callable(self._onRecorded):
            try: self._onRecorded(runID)
            except Exception: pass
        try:
            self._beforeLaunch(runID)
            self._launch(runID)
        except _pglStartCancelled:
            self._endLost(runID, "It was cancelled before it started.")
            pglMessages.warning(f"Run {runID} was cancelled before it started.", level=1)
            return None
        except _pglStartProblem as problem:
            self._endLost(runID, str(problem))
            pglMessages.warning(f"Run {runID} did not start: {problem}")
            return None
        except Exception as error:
            reason = f"Its process could not be started: {pglMessages.formatError(error)}"
            self._endLost(runID, reason)
            pglMessages.warning(f"Run {runID} did not start. {reason}")
            return None
        return runID

    # =====================================================================
    def _beforeLaunch(self, runID):
        """What a kind of runner does once the run is recorded, before its process starts (e.g. send its code there, make its
        environment), saying what it does with _startingReport. Raises _pglStartProblem (why) if it cannot."""

    # =====================================================================
    @contextmanager
    def _startingReport(self, runID):
        """While a recorded run is prepared, before its process starts: gives report(text), which says what is being done, here and in the
        run's record (the database viewer shows it in the run's box), with a heartbeat meanwhile so the run is not taken for lost however
        long that takes. report(text, line=True): a line of output from it (sent at most every few seconds, not printed here). report raises
        _pglStartCancelled once the run is cancelled."""
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        try:
            postgres = pglPostgres.fromSettings(settings=pglDatabase.getSettings(settingsName=self.settingsName))
        except Exception:
            postgres = None
        state = {"text": None, "said": None, "sent": None, "cancelled": False}
        lock, stop = threading.Lock(), threading.Event()

        def send():
            if postgres is None: return
            with lock:
                try:
                    with postgres.connect() as connection:
                        if connection is None: return
                        if pglDatabase._reportActionRun(connection, postgres, runID, {"progressText": state["text"]}): state["cancelled"] = True
                    state["sent"] = time.monotonic()
                except Exception:
                    pass  # a missed heartbeat; the next one tries again

        def beat():
            while not stop.wait(min(self.HEARTBEAT_SECONDS, 15.0)): send()

        def report(text, *, line=False):
            if state["cancelled"]: raise _pglStartCancelled()
            state["text"] = str(text)[:500]
            if not line and text != state["said"]:
                pglMessages.print(text)
                state["said"] = text
            if not line or state["sent"] is None or time.monotonic() - state["sent"] > self.STARTING_REPORT_SECONDS: send()
            if state["cancelled"]: raise _pglStartCancelled()

        thread = threading.Thread(target=beat, name=f"pglActionRun{runID}Starting", daemon=True)
        thread.start()
        try:
            yield report
        finally:
            stop.set()

    # =====================================================================
    def run(self):
        """Run here, until it is done, recorded as start() records it (so it can be followed from the viewer meanwhile).
        Returns the sessionID of the checkpoint saved, or None (a warning says why)."""
        runID = self._record()
        if runID is None: return None
        return type(self)._execute(runID, settingsName=self.settingsName)

    # =====================================================================
    def status(self):
        """The run's record as the database has it now (see _readRuns), or None if it has not started or cannot be read."""
        if self.runID is None:
            pglMessages.warning("This runner has not started a run. Call start() or run() first.", level=1)
            return None
        records = self.getRuns(settingsName=self.settingsName, runIDs=[self.runID])
        return records[0] if records else None

    # =====================================================================
    def cancel(self, abandon=False):
        """Ask the run to stop. It stops at once where it can be interrupted directly, else with its next heartbeat. Returns whether it was asked.
        The checkpoint it saved last is kept (with the steps not run waiting in it), unless abandon, when it is removed."""
        if self.runID is None:
            pglMessages.warning("This runner has not started a run.", level=1)
            return False
        return self.cancelRun(self.runID, settingsName=self.settingsName, abandon=abandon)

    # =====================================================================
    def wait(self, timeout=None, interval=2.0):
        """Wait for the run to end (or timeout seconds). Returns the sessionID of the checkpoint it saved, or None."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            record = self.status()
            if record is None: return None
            if record["condition"] in self.ENDED + ("lost",): return record["resultSessionID"]
            if deadline is not None and time.monotonic() >= deadline: return None
            time.sleep(interval)

    # =====================================================================
    # Runs in the database
    # =====================================================================
    @classmethod
    def getRuns(cls, settingsName=None, *, runIDs=None, shown=True, settings=None):
        """Runs recorded in the database, newest first: those given (runIDs), else those to show (not dismissed and not
        succeeded; shown=False for all). Each is a record (see _readRuns). Returns [] if the database cannot be read."""
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        try:
            postgres = pglPostgres.fromSettings(settings=pglDatabase.getSettings(settingsName=settingsName, settings=settings))
            if postgres is None: return []
            return cls._readRuns(postgres, runIDs=runIDs, shown=shown) or []
        except Exception as error:
            pglMessages.warning(f"Could not read the action runs: {pglMessages.formatError(error)}", level=1)
            return []

    # =====================================================================
    @classmethod
    def fromRunID(cls, runID, settingsName=None):
        """The runner of a recorded run, to follow or cancel it (of the kind that started it). None if there is no such run."""
        records = cls.getRuns(settingsName=settingsName, runIDs=[runID])
        if not records:
            pglMessages.warning(f"There is no action run {runID} in this database.", level=1)
            return None
        record = records[0]
        runnerClass = cls._runners.get(record["runner"], pglActionRunner)
        configuration = json.loads(record["configurationJSON"] or "{}")
        return runnerClass(pipeline=record["pipelineID"], sessionID=record["inputSessionID"], checkpointName=record["checkpointName"], resume=bool(configuration.get("resume")),
                           recipe=configuration.get("recipe") if record["pipelineID"] is None and not configuration.get("resume") else None,
                           settingsName=configuration.get("settingsName", settingsName), runID=runID)

    # =====================================================================
    @classmethod
    def cancelRun(cls, runID, settingsName=None, *, abandon=False, postgres=None):
        """Ask a recorded run to stop (see cancel()). Returns whether it was asked. The checkpoint it saved last (after its last
        step done, with the rest waiting to run in it) is kept, unless abandon, when the run removes it as it stops."""
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        try:
            if postgres is None: postgres = pglPostgres.fromSettings(settings=pglDatabase.getSettings(settingsName=settingsName))
            if postgres is None: return False
            state = pglDatabase._requestActionRunCancel(postgres, runID, abandon=abandon)
            if state is None:
                pglMessages.warning(f"There is no action run {runID} in this database.", level=1)
                return False
            if state in cls.ENDED: return False
            # where the process can be interrupted directly, it stops now rather than at its next heartbeat
            records = pglDatabase._readActionRuns(postgres, runIDs=[runID]) or []
            if records: cls._runners.get(records[0]["runner"], pglActionRunner)._interrupt(records[0])
            return True
        except Exception as error:
            pglMessages.warning(f"Could not cancel run {runID}: {pglMessages.formatError(error)}")
            return False

    # =====================================================================
    @classmethod
    def _readRuns(cls, postgres, *, runIDs=None, shown=True):
        """Runs (pglDatabase._readActionRuns records), each with its condition: starting, running, cancelling, silent (not
        responding: no heartbeat for SILENT_SECONDS), lost (its process is gone, or it never started), or how it ended
        (succeeded, failed, cancelled), and steps: the steps it has reported (stepsJSON, decoded). A run found lost here,
        whose process is known to be gone, is recorded as failed. None if the connection was cancelled."""
        from .pglDatabase import pglDatabase
        records = pglDatabase._readActionRuns(postgres, runIDs=runIDs, shown=shown)
        if records is None: return None
        for record in records:
            try: record["steps"] = json.loads(record["stepsJSON"]) if record["stepsJSON"] else []
            except ValueError: record["steps"] = []
            record["condition"] = cls._condition(record)
            if record["condition"] == "lost" and record["state"] not in cls.ENDED:
                # recorded, so that everyone sees how it ended, and it can be dismissed
                reason = cls._lostReason(record)
                try:
                    pglDatabase._endLostActionRun(postgres, record["runID"], reason)
                    record["state"], record["error"] = "failed", reason
                except Exception:
                    pass
        return records

    # =====================================================================
    @classmethod
    def _condition(cls, record):
        """What a run is doing, from its record and, where it can be checked, its process."""
        state = record["state"]
        if state in cls.ENDED: return state
        runnerClass = cls._runners.get(record["runner"], pglActionRunner)
        alive = runnerClass._alive(record)
        # why it is lost, for _lostReason: its process ended (or, not started, ended before the run started in it), or it never started
        if alive is False:
            record["lostBecause"] = "ended"
            return "lost"
        silence = record["silenceSeconds"] or 0
        # not started yet: its process alive (e.g. a batch job waiting in its queue), or within its kind's START_SECONDS
        if state == "starting":
            if alive or silence <= runnerClass.START_SECONDS: return "starting"
            record["lostBecause"] = "timeout"
            return "lost"
        if silence > cls.SILENT_SECONDS: return "silent"
        return "cancelling" if record["cancelRequested"] else "running"

    # =====================================================================
    @classmethod
    def _lostReason(cls, record):
        """Why a lost run failed, recorded with it (_readRuns): its process never started, or ended without saying how the run ended,
        then what its kind of runner can find out about how its process ended (_lostDetails: e.g. Slurm's account and its log's end)."""
        if record["state"] == "starting" and record.get("cancelRequested"): return "It was cancelled before it started."
        runnerClass = cls._runners.get(record["runner"], pglActionRunner)
        if record["state"] == "starting" and record.get("lostBecause") != "ended":
            # being prepared (e.g. its environment made) by the program that started it, which then went silent: most likely it closed
            stage = str(record.get("progressText") or "").strip()
            if stage: return (f"Preparing it stopped: the program preparing it (e.g. the database viewer, if it was closed) was not heard from for "
                              f"{runnerClass._durationText(runnerClass.START_SECONDS)}. It was then at: {stage}. Start it again.")
            return f"Its process did not start within {runnerClass._durationText(runnerClass.START_SECONDS)}."
        if record["state"] == "starting": reason = runnerClass._endedBeforeStart(record)
        else: reason = "Its process ended without saying how the run ended (it may have crashed, or been stopped)."
        try:
            details = runnerClass._lostDetails(record)
        except Exception:
            details = ""
        return reason + (f"\n\n{details}" if details else "")

    # =====================================================================
    @classmethod
    def _lostDetails(cls, record):
        """What can be found out about how a lost run's process ended, asked once, as the run is recorded as failed (_lostReason); ""
        when nothing can be (here: nothing; pglActionRunnerSherlock asks Slurm and reads its log's end)."""
        return ""

    # =====================================================================
    @classmethod
    def _endedBeforeStart(cls, record):
        """Why a run is lost whose process ended before the run started in it (_lostReason); kinds of runner say more (Sherlock: its log)."""
        return "Its process ended before the run started in it (it may have failed as it started). Its log may say why."

    # =====================================================================
    @staticmethod
    def _durationText(seconds):
        """A length of time in words, in its largest whole unit that fits (3 days, 4 min, 30 s)."""
        for unit, size in (("day", 86400), ("hour", 3600), ("min", 60)):
            if seconds >= size and seconds % size == 0: return f"{seconds / size:.0f} {unit}" + ("s" if unit != "min" and seconds != size else "")
        return f"{seconds:.0f} s"

    # =====================================================================
    @classmethod
    def _logLocation(cls, record):
        """Where the run's log is, on the computer it runs on: the path its process recorded as it started (logPath), else None
        (kinds of runner that know it sooner say: pglActionRunnerSherlock)."""
        return record.get("logPath")

    # =====================================================================
    # Where the process runs: subclasses
    # =====================================================================
    def _launch(self, runID):
        """Start `python -m pgl.pglActionRunner run <runID>` where this kind of runner runs it. Raises if it cannot."""
        raise NotImplementedError(f"{type(self).__name__} cannot start a run in a process of its own. Use pglActionRunnerLocal.")

    # =====================================================================
    @classmethod
    def _alive(cls, record):
        """Whether the run's process is alive: True, False, or None if that cannot be told from here (then only its heartbeat says)."""
        return None

    # =====================================================================
    @classmethod
    def _interrupt(cls, record):
        """Interrupt the run's process at once, if it can be from here. Returns whether it was."""
        return False

    # =====================================================================
    @classmethod
    def _readLog(cls, record, maxBytes=16000):
        """The end of the run's log (at most maxBytes of it, as text; all of it when it is shorter), if it can be read from here; else None.
        Here: a log on this computer (subclasses that run elsewhere read theirs there)."""
        if not record.get("logPath") or record.get("host") != socket.gethostname(): return None
        try:
            with open(record["logPath"], "rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - maxBytes))
                return log.read().decode("utf-8", errors="replace")
        except OSError:
            return None

    # =====================================================================
    # Recording a run (start, run)
    # =====================================================================
    def _record(self):
        """The run's row (state 'starting'), with the pipeline as it is now; returns its runID, or None (a warning says why)."""
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        if self.runID is not None:
            pglMessages.warning(f"This runner already started run {self.runID}. Make another runner to run again.")
            return None
        if self.sessionID is None or (self.pipeline is None and self.recipe is None) != self.resume or (self.pipeline is not None and self.recipe is not None):
            pglMessages.warning("Supply the pipeline to run (its name or ID, or a pglPipeline) and the sessionID to run it on, or the sessionID of a checkpoint with steps waiting to run and resume=True.")
            return None
        if not self.RUNNER:
            pglMessages.warning(f"{type(self).__name__} is not a kind of runner that can run. Use pglActionRunnerLocal.")
            return None
        try:
            profile = pglDatabase.getSettings(settingsName=self.settingsName)
            if profile is None: return None
            postgres = pglPostgres.fromSettings(settings=profile)
            if postgres is None: return None
            if self.resume:
                # the steps waiting on the checkpoint, as they are now (the run refuses them if they change before it starts)
                checkpoint = pglDatabase._readPendingCheckpoint(postgres, self.sessionID)
                if checkpoint is None or checkpoint["pending"] is None or checkpoint["deleted"] or not checkpoint["complete"]:
                    pglMessages.warning(f"The run did not start: checkpoint {self.sessionID} has no steps waiting to run.")
                    return None
                busy = self._workingOn(postgres, self.sessionID)
                if busy is not None:
                    pglMessages.warning(f"The run did not start: run {busy} is at work on checkpoint {self.sessionID}. Wait for it to end, or cancel it first.")
                    return None
                summary = checkpoint["pending"].get("summary") or {}
                pipeline, first = checkpoint["pending"].get("recipe"), checkpoint["pending"].get("start", 0)
                pipelineID, pipelineName, recipeHash = None, summary.get("pipelineName") or "Configured actions", checkpoint["pendingHash"]
                checkpointName = self.checkpointName or checkpoint["checkpointName"] or pipelineName
            elif self.recipe is not None:
                # a pipeline not saved: its recipe is recorded with the run (_configuration), and its hash checked when it runs
                pipeline, first = self._recipePipeline(self.recipe), 0
                if pipeline is None: return None
                pipelineID, pipelineName, recipeHash = None, pipeline.name or self._recipeName(pipeline), self._recipeHash(self.recipe)
                checkpointName = self.checkpointName or pipelineName
            else:
                with pglMessages.collectWarnings() as warnings:
                    pipeline, first = pglDatabase.loadPipeline(self.pipeline, settings=profile), 0
                if pipeline is None:
                    pglMessages.warning(f"The run did not start: pipeline {self.pipeline!r} could not be loaded. " + (warnings[-1] if warnings else ""))
                    return None
                reference = pipeline._catalogReference
                pipelineID, pipelineName, recipeHash = reference["pipelineID"], pipeline.name, reference["recipeHash"]
                checkpointName = self.checkpointName or pipeline.name
            # its steps' external tools, where runs come with theirs (a Sherlock container): refused now, not once Slurm runs it
            problem = self._toolProblem(pipeline, first, profile)
            if problem is not None:
                pglMessages.warning(f"The run did not start: {problem}")
                return None
            # the run's own settings: what its process needs, and where it runs (lightweight, JSON)
            configuration = json.dumps(self._configuration(profile))
            runID = pglDatabase._createActionRun(postgres, kind="pipeline", runner=self.RUNNER, inputSessionID=self.sessionID, pipelineID=pipelineID,
                                                 pipelineName=pipelineName, recipeHash=recipeHash, checkpointName=checkpointName,
                                                 configurationJSON=configuration, username=profile.creatorName())
        except Exception as error:
            pglMessages.warning(f"The run did not start: {pglMessages.formatError(error)}")
            return None
        if runID is None: return None
        self.runID, self.settingsName = runID, profile.name
        return runID

    # =====================================================================
    def _configuration(self, profile):
        """What is recorded about how and where the run runs (action_runs.configuration_json); subclasses add theirs."""
        configuration = {"version": 1, "runner": self.RUNNER, "settingsName": profile.name}
        if self.runnerName: configuration["runnerName"] = self.runnerName
        if self.resume: configuration["resume"] = True
        if self.recipe is not None: configuration["recipe"] = self.recipe
        return configuration

    # =====================================================================
    # External tools the run needs
    # =====================================================================
    def _toolProblem(self, pipeline, first, profile):
        """Why the run cannot run where it would: steps of pipeline (a pglPipeline, or its recipe) from first run external tools
        (pglAction.EXTERNAL_TOOLS) that are not there (_toolsThere), with what to do (_missingToolsAdvice). None if they all are, or if this
        kind of runner does not know before a run starts (one that installs tools: each step checks its own as it runs). Steps that
        run a saved pipeline are checked by that pipeline's steps as saved now; one that cannot be loaded is the problem then."""
        there = self._toolsThere()
        if there is None or pipeline is None: return None
        tools, place = there
        from .pglPipeline import pglPipeline
        try:
            with pglMessages.collectWarnings():
                if not isinstance(pipeline, pglPipeline): pipeline = pglPipeline.fromJSON(pipeline)
                if pipeline is None: return None
                if pipeline._hasReferences():
                    try: pipeline, first = pipeline._expandReferences(first, settings=profile), 0
                    except ValueError as error: return str(error)
                needed = pipeline._externalTools(first)
        except Exception:
            return None   # the run itself says what is wrong with its steps
        missing = [tool for tool in needed if tool not in tools]
        if not missing: return None
        labels = self._toolLabels(missing)
        parts = [f"{label} (run by {self._joinWords(needed[tool])})" for tool, label in zip(missing, labels)]
        return f"{place}, which does not have {self._joinWords(parts, 'or')}.{self._missingToolsAdvice(list(needed), missing)}"

    # =====================================================================
    def _toolsThere(self):
        """The external tools where runs run, if known before a run starts: (tool names, a sentence's start naming the action runner
        and where it runs them, e.g. "The action runner 'Sherlock' runs pipelines on Sherlock in the container 'PGL'"), else None
        (here: runners that install tools, which each step checks as it runs). pglActionRunnerSherlock: its container's."""
        return None

    # =====================================================================
    def _missingToolsAdvice(self, needed, missing):
        """What to do when tools the run needs (needed: all its steps', tool names) are not where it runs (missing), as a sentence
        that follows _toolProblem's (with a leading space), or ""."""
        return ""

    # =====================================================================
    @staticmethod
    def _toolLabels(names):
        """External tools' names as they are shown (pglExternalTool.toolLabel; e.g. "freesurfer": "FreeSurfer"), in their order."""
        try:
            from .pglExternalTools import pglExternalTool
            registry = pglExternalTool.registeredTools()
        except Exception:
            registry = {}
        return [getattr(registry.get(name), "toolLabel", None) or name for name in names]

    # =====================================================================
    @staticmethod
    def _joinWords(words, conjunction="and"):
        """Words joined as a list in a sentence: "a", "a and b", "a, b and c" (or another conjunction, e.g. "or")."""
        words = list(words)
        return f" {conjunction} ".join(words) if len(words) < 3 else ", ".join(words[:-1]) + f" {conjunction} " + words[-1]

    # =====================================================================
    @classmethod
    def _recordMachine(cls, record):
        """The computer a run runs on, as its process recorded it as it started (pglExternalTools._machine; in its configuration), or {}."""
        machine = cls._recordConfiguration(record).get("machine")
        return machine if isinstance(machine, dict) else {}

    # =====================================================================
    @classmethod
    def _machineText(cls, record):
        """The computer a run runs on in a line (pglExternalTools._machineText), or "" if it is not recorded."""
        from .pglExternalTools import _machineText
        return _machineText(cls._recordMachine(record))

    # =====================================================================
    @staticmethod
    def _recipeHash(recipe):
        """The hash recorded for a pipeline not saved (action_runs.recipe_hash): of its recipe, as recorded."""
        import hashlib
        return hashlib.sha256(recipe.encode("utf-8")).hexdigest()

    # =====================================================================
    @staticmethod
    def _recipeName(pipeline):
        """What a pipeline not saved and not named is called: its one action's name, else its steps'."""
        names = [action.name or type(action).__name__ for action in pipeline.actions]
        return names[0] if len(names) == 1 else ", ".join(names) or "Configured actions"

    # =====================================================================
    @staticmethod
    def _recipePipeline(recipe):
        """A pipeline not saved, from its recipe; None (a warning says why) if it cannot be made."""
        from .pglPipeline import pglPipeline
        try:
            with pglMessages.collectWarnings() as warnings:
                pipeline = pglPipeline.fromJSON(recipe)
        except Exception as error:
            pipeline, warnings = None, [pglMessages.formatError(error)]
        if pipeline is None or not pipeline.actions:
            pglMessages.warning("The pipeline to run could not be made from its recipe" + (f": {warnings[-1]}" if warnings else " (it has no steps)."))
            return None
        return pipeline

    # =====================================================================
    @classmethod
    def _workingOn(cls, postgres, sessionID):
        """The runID of a run at work on a checkpoint (not ended or lost: saving into it, or running the steps waiting on it), or None."""
        for record in cls._readRuns(postgres) or []:
            if record["condition"] in cls.ACTIVE and sessionID in (record["resultSessionID"], record["inputSessionID"]): return record["runID"]
        return None

    # =====================================================================
    @staticmethod
    def _recordConfiguration(record):
        """A run record's configuration (_configuration), decoded; {} if it has none."""
        try:
            return json.loads(record.get("configurationJSON") or "{}")
        except ValueError:
            return {}

    # =====================================================================
    def _endLost(self, runID, reason):
        """A run whose process could not start: recorded as failed, with why."""
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        try:
            postgres = pglPostgres.fromSettings(settings=pglDatabase.getSettings(settingsName=self.settingsName))
            if postgres is not None: pglDatabase._endLostActionRun(postgres, runID, reason)
        except Exception:
            pass

    # =====================================================================
    # The run itself, in its process
    # =====================================================================
    @classmethod
    def _execute(cls, runID, *, settingsName=None, settings=None, logPath=None):
        """Run a recorded run in this process: claim it, run its pipeline on its input, save the result as a checkpoint,
        reporting meanwhile and recording how it ended. Returns the sessionID saved, or None."""
        from .pglDatabase import pglDatabase
        from .pglPipeline import pglPipeline
        from .pglPostgres import pglPostgres

        profile = pglDatabase.getSettings(settingsName=settingsName, settings=settings)
        postgres = pglPostgres.fromSettings(settings=profile) if profile is not None else None
        if postgres is None:
            pglMessages.warning(f"Run {runID} could not run: the database settings {settingsName!r} could not be read.")
            return None
        reporter = _pglRunReporter(postgres, runID, stepInterval=cls.STEP_SECONDS, heartbeat=cls.HEARTBEAT_SECONDS)
        # the run's saves record it (pglDatabase._saveOrigin), so one that never finishes names its run
        os.environ["PGL_ACTION_RUN_ID"] = str(runID)
        try:
            from .pglExternalTools import _machine
            claim = lambda: reporter.claim(host=socket.gethostname(), pid=os.getpid(), processStartedAt=cls._processStartTime(os.getpid()), pglVersion=cls._pglVersion(), logPath=logPath, machine=_machine() or None)
            record = reporter.persist("starting", claim, isFailure=lambda record: False)
        except Exception as error:
            pglMessages.warning(f"Run {runID} could not run: {pglMessages.formatError(error)}")
            return None
        if record is None:
            pglMessages.warning(f"Run {runID} is not waiting to start (it has started already, or ended).")
            return None
        # a copy of its log in the database's storage, kept up to date as it goes (the last copy is stored as it ends, below)
        logStore = _pglRunLogStore(postgres, runID, logPath, interval=cls.HEARTBEAT_SECONDS)
        logStore.start()
        # its actions' history records who started it (the creator name of the settings it was started with, handed to it here), not this
        # process's login, and the kind of runner that ran it (pglExternalTools._ranByAndOn)
        if profile.creatorName(): os.environ["PGL_RAN_BY"] = profile.creatorName()
        if record.get("runner"): os.environ["PGL_RUNNER"] = str(record["runner"])
        pglMessages.message(f"Run {runID}: pipeline {record['pipelineName']!r} on checkpoint {record['inputSessionID']}, saved as {record['checkpointName']!r}.")
        machine = cls._machineText(record)
        if machine: pglMessages.print(f"Running on {socket.gethostname()}: {machine}")

        # The pipeline's steps are queued on the input session (session.configure's queue) and run one at a time, each recorded as
        # its own action. A checkpoint is saved at the start, with every step waiting to run in it, and again after each step, with
        # those still to run; once one is saved, the one before it is deleted and removed (_discardCheckpoint). So if a step fails,
        # the run is cancelled or its process dies, the last checkpoint saved holds what was done, with the rest waiting in it to
        # run again (session.run()). A run abandoned when cancelled removes it too.
        # Resumed (Continue running): the steps waiting on the input checkpoint are run instead, from the first not run, saved as
        # its siblings (with its parent as theirs, like the run that saved it); once the run ends having saved one of its own, which
        # holds all it held, the input is removed too. Abandoned, it keeps the input, as it was.
        inputSessionID = record["inputSessionID"]
        resume = bool(cls._recordConfiguration(record).get("resume"))
        parentSessionID, replaced = inputSessionID, [inputSessionID] if resume else []
        state, error = "failed", None
        saved, leftover = [], []   # the checkpoint saved last (this run's result so far), and earlier ones not yet removed
        previousHandler = reporter.holdInterrupts()
        keepAwake = cls._keepAwake()
        try:
            with pglMessages.collectWarnings() as warnings:
                def said(prefix, since=0):
                    """prefix, with the last three warnings said since warnings[since] (a failed step: those said while it ran, not by earlier steps)."""
                    recent = warnings[since:][-3:]
                    return prefix + ("\n\n" + "\n\n".join(recent) if recent else "")

                def discard(sessionIDs):
                    """Remove checkpoints this run saved that it no longer needs; those that cannot be removed now are tried again later."""
                    for sessionID in sessionIDs:
                        if sessionID == inputSessionID or sessionID in saved: continue
                        removed = reporter.persist(f"removing checkpoint {sessionID}", lambda: pglDatabase._discardCheckpoint(sessionID, settings=profile), isFailure=lambda removed: not removed, ending=True)
                        if not removed and sessionID not in leftover: leftover.append(sessionID)
                        elif sessionID in leftover: leftover.remove(sessionID)

                def expand(pipeline, start):
                    """Steps from start that run a saved pipeline (pglPipelineReference): replaced by its steps as saved now, so each
                    runs, is counted and is recorded in history as an action of its own."""
                    if not pipeline._hasReferences(): return
                    reporter.stage(f"Loading the pipelines {pipeline.name!r} runs")
                    try:
                        reporter.persist(f"loading the pipelines {pipeline.name!r} runs", lambda: pipeline._expandQueuedReferences(start, settings=profile))
                    except ValueError as problem:
                        raise _pglRunFailed(said(str(problem)))

                def latest():
                    """The checkpoint holding what is done so far: the one saved last, else (resumed) the input."""
                    return saved[-1] if saved else inputSessionID

                def save(working, last=False):
                    """Save the working session (with the steps still to run waiting in it), then remove the checkpoint saved before."""
                    with reporter.uninterrupted(actAfter=not last):
                        reporter.stage(f"Saving checkpoint {checkpointName!r}")
                        sessionID = reporter.persist(f"saving checkpoint {checkpointName!r}", lambda: pglDatabase.saveSession(working, parentSessionID=parentSessionID, checkpointName=checkpointName, settings=profile))
                        if sessionID is None: raise _pglRunFailed(said(f"Checkpoint {checkpointName!r} could not be saved" + (f"; checkpoint {latest()} holds what was done before." if saved or resume else ".")))
                        previous = saved[:] + leftover[:]
                        saved[:] = [sessionID]
                        # the run's record names the new checkpoint before the one it replaces is removed, so a run stopped
                        # in between never names a removed checkpoint
                        reporter.persist(f"recording checkpoint {sessionID}", lambda: reporter.report(resultSessionID=sessionID), isFailure=lambda done: not done, ending=True)
                        discard(previous)

                if reporter.cancelRequested: raise KeyboardInterrupt
                if resume:
                    # the steps waiting on the input checkpoint, as they were when the run was started
                    reporter.stage(f"Reading checkpoint {inputSessionID}")
                    checkpoint = reporter.persist(f"reading checkpoint {inputSessionID}", lambda: pglDatabase._readPendingCheckpoint(postgres, inputSessionID))
                    if checkpoint is None or checkpoint["pending"] is None or checkpoint["deleted"]:
                        raise _pglRunFailed(said(f"Checkpoint {inputSessionID} has no steps waiting to run (they were run or removed, or it was deleted)."))
                    if checkpoint["pendingHash"] != record["recipeHash"]:
                        raise _pglRunFailed(f"The steps waiting to run on checkpoint {inputSessionID} were changed after this run was started. Continue running it again to run them as they are now.")
                    parentSessionID = checkpoint["parentSessionID"]
                reporter.stage(f"Loading checkpoint {inputSessionID}" if resume else f"Loading pipeline {record['pipelineName']!r}")
                if resume:
                    session = reporter.persist(f"loading checkpoint {inputSessionID}", lambda: pglDatabase.loadSession(inputSessionID, settings=profile))
                    if session is None: raise _pglRunFailed(said(f"Checkpoint {inputSessionID} could not be loaded."))
                    pending = session._pendingActions()
                    if pending is None: raise _pglRunFailed(said(f"The steps waiting to run on checkpoint {inputSessionID} could not be restored."))
                    pipeline, first = pending
                    expand(pipeline, first)
                    checkpointName = record["checkpointName"] or checkpoint["checkpointName"] or pipeline.name
                    reporter.begin(pipeline, done=first)
                else:
                    recipe = cls._recordConfiguration(record).get("recipe") if record["pipelineID"] is None else None
                    if recipe is not None:
                        # a pipeline not saved: made from the recipe recorded with the run
                        if cls._recipeHash(recipe) != record["recipeHash"]: raise _pglRunFailed(f"The recipe recorded with run {runID} does not match its hash.")
                        pipeline = cls._recipePipeline(recipe)
                        if pipeline is None: raise _pglRunFailed(said(f"Pipeline {record['pipelineName']!r} could not be made from the recipe recorded with the run."))
                        if not pipeline.name: pipeline.name = record["pipelineName"]
                    else:
                        pipeline = reporter.persist(f"loading pipeline {record['pipelineName']!r}", lambda: pglPipeline.loadPipeline(record["pipelineID"], settings=profile))
                        if pipeline is None: raise _pglRunFailed(said(f"Pipeline {record['pipelineName']!r} could not be loaded (it may have been deleted)."))
                        if pipeline._catalogReference["recipeHash"] != record["recipeHash"]:
                            raise _pglRunFailed(f"Pipeline {record['pipelineName']!r} was changed after this run was started. Start it again to run the pipeline as it is now.")
                    expand(pipeline, 0)
                    checkpointName = record["checkpointName"] or pipeline.name
                    reporter.begin(pipeline)
                    reporter.stage(f"Loading checkpoint {inputSessionID}")
                    session = reporter.persist(f"loading checkpoint {inputSessionID}", lambda: pglDatabase.loadSession(inputSessionID, settings=profile))
                    if session is None: raise _pglRunFailed(said(f"Checkpoint {inputSessionID} could not be loaded."))
                    if session._pendingActions() is not None:
                        pglMessages.warning(f"Checkpoint {inputSessionID} has actions waiting to run; this run runs pipeline {pipeline.name!r} instead, and its checkpoints do not keep them.", level=1)
                        session._configuredPipeline = None
                    # the pipeline's steps, queued on the session as session.configure(pipeline) queues them (the Configure of Apply pipeline…);
                    # the queue is a copy, whose steps the run follows
                    queued = session.configure(pipeline, settings=profile)
                    if queued is None: raise _pglRunFailed(said(f"Pipeline {pipeline.name!r} could not be queued on checkpoint {inputSessionID}."))
                    pipeline, first = queued, 0
                    reporter.begin(pipeline)
                    save(session)
                working = session
                with _pglRunActivity.listen(reporter.event), _pglRunActivity.listen(logStore.event):
                    for index in range(first, len(pipeline.actions)):
                        action = pipeline.actions[index]
                        attempts = 0
                        while True:
                            mark, begun = _pglNetworkActivity.failureMark(), len(warnings)
                            result = working._runQueue(count=1)
                            if result is not None and getattr(pipeline, "_configuredCompleted", 0) == index + 1: break
                            if not _pglNetworkActivity.failedSince(mark):
                                raise _pglRunFailed(said(f"Step {index + 1} ({action.name}) did not complete. Checkpoint {latest()} holds the steps before it, with it and those after it waiting to run.", since=begun))
                            # failed while the network did: once it is back, run the step again on the checkpoint saved before it
                            # (a step that failed part way may have changed the session)
                            attempts += 1
                            what = f"running step {index + 1} ({action.name})"
                            reporter.awaitNetwork(what, attempts)
                            before = latest()
                            working = reporter.persist(f"loading checkpoint {before}", lambda: pglDatabase.loadSession(before, settings=profile))
                            if working is None: raise _pglRunFailed(said(f"Checkpoint {before} could not be loaded to run step {index + 1} ({action.name}) again after the network failed."))
                            working._configuredPipeline, pipeline._configuredCompleted, pipeline._configuredWorking = pipeline, index, working
                        working = result
                        save(working, last=index == len(pipeline.actions) - 1)
                state = "succeeded"
        except KeyboardInterrupt:
            # cancelled if asked (Cancel can interrupt before the reporter has read the request: finish() asks the database), else stopped
            state, error = "interrupted", None
        except _pglRunFailed as failure:
            error = str(failure)
        except BaseException as exception:
            error = f"{pglMessages.formatError(exception)}\n\n{''.join(traceback.format_exception(type(exception), exception, exception.__traceback__)[-4:])}"
        finally:
            # a cancel that arrives as the run ends must not stop its ending from being recorded, nor the removal of what was abandoned
            for _ in range(3):
                try:
                    with reporter.uninterrupted(actAfter=False):
                        if state == "interrupted" and saved and reporter.abandoned():
                            pglMessages.message(f"Run {runID} was abandoned: removing checkpoint {saved[0]}.")
                            abandoned, saved[:] = saved[:], []
                            for sessionID in abandoned + leftover:
                                if sessionID != inputSessionID: reporter.persist(f"removing checkpoint {sessionID}", lambda: pglDatabase._discardCheckpoint(sessionID, settings=profile), isFailure=lambda removed: not removed, ending=True)
                            leftover.clear()
                        else:
                            if leftover: discard(leftover[:])
                            # resumed: the input is replaced by the checkpoint saved last, which holds all it held (once only)
                            if saved and replaced:
                                removed = reporter.persist(f"removing checkpoint {inputSessionID}", lambda: pglDatabase._discardCheckpoint(inputSessionID, settings=profile), isFailure=lambda removed: not removed, ending=True)
                                replaced.clear()
                                if not removed: leftover.append(inputSessionID)
                        reporter.finish(state, resultSessionID=saved[-1] if saved else None, error=error)
                    break
                except KeyboardInterrupt:
                    continue
            reporter.releaseInterrupts(previousHandler)
            if keepAwake is not None: keepAwake.terminate()
        if leftover: pglMessages.warning(f"Run {runID} could not remove the checkpoints it saved before its last: {', '.join(map(str, leftover))}. Delete them with pglDatabase.deleteSession().", level=1)
        resultSessionID = saved[-1] if saved else None
        if state == "interrupted": state = "cancelled" if reporter.cancelRequested else "failed"
        if error: pglMessages.warning(f"Run {runID} {state}: {error}")
        else: pglMessages.message(f"Run {runID} {state}" + (f": checkpoint {resultSessionID}" + (" holds what was done, with the rest waiting to run." if state != "succeeded" else " saved.") if resultSessionID is not None else "."))
        # the whole log, with how the run ended, stored as the last copy (before the run's login ends: see _main)
        logStore.finish()
        return resultSessionID if state == "succeeded" else None

    # =====================================================================
    @staticmethod
    def _keepAwake():
        """On macOS, keep the computer from sleeping while this process runs (caffeinate: idle sleep, and system sleep on
        power); returns the caffeinate process (to stop when done), or None. Closing a laptop's lid sleeps it anyway."""
        if sys.platform != "darwin" or not os.path.exists("/usr/bin/caffeinate"): return None
        try:
            return subprocess.Popen(["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as error:
            pglMessages.warning(f"Could not keep the computer awake during the run (caffeinate: {error}); it pauses if the computer sleeps.", level=1)
            return None

    # =====================================================================
    @staticmethod
    def _processStartTime(pid):
        """When a process started (seconds since the epoch), to tell it from a later one given the same pid; None if unknown."""
        try:
            import psutil
            return psutil.Process(pid).create_time()
        except Exception:
            return None

    # =====================================================================
    @staticmethod
    def _pglVersion():
        """pgl's version and, for a git checkout, its commit, e.g. "1.0.0 (3613c90)", so a runner elsewhere running other code shows."""
        from . import __version__
        try:
            commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
            if commit.returncode == 0 and commit.stdout.strip(): return f"{__version__} ({commit.stdout.strip()})"
        except Exception:
            pass
        return __version__

    # =====================================================================
    # The process's command line: python -m pgl.pglActionRunner run <runID>
    # =====================================================================
    @classmethod
    def _main(cls, argv=None):
        """Run a recorded run (python -m pgl.pglActionRunner run <runID> [--settingsName NAME] [--log PATH]); the exit status says whether it succeeded."""
        import argparse
        parser = argparse.ArgumentParser(prog="python -m pgl.pglActionRunner", description="Run an action run recorded in the database (started by pglActionRunner.start()).")
        commands = parser.add_subparsers(dest="command", required=True)
        runCommand = commands.add_parser("run", help="run a recorded run")
        runCommand.add_argument("runID", type=int)
        runCommand.add_argument("--settingsName", default=None)
        runCommand.add_argument("--log", default=None, help="where this process's output goes (recorded with the run)")
        connectionHelp = ("-: read how to reach the database from standard input (one line of JSON, see pglActionRunner._connectionFor), instead of a settings profile here; "
                          "or a file it is in (read, then deleted: a Sherlock batch job's)")
        runCommand.add_argument("--connection", default=None, help=connectionHelp)
        launchCommand = commands.add_parser("launch", help="start a recorded run in a process of its own on this computer, as pglActionRunnerLocal.start() does (pglActionRunnerSSH starts runs this way)")
        launchCommand.add_argument("runID", type=int)
        launchCommand.add_argument("--settingsName", default=None)
        launchCommand.add_argument("--connection", default=None, help=connectionHelp)
        checkCommand = commands.add_parser("check", help="check this computer is ready for runs (database, tools), writing what was found as JSON (pglActionRunnerSSH.verify)")
        checkCommand.add_argument("--settingsName", default=None)
        checkCommand.add_argument("--connection", default=None, help=connectionHelp)
        checkCommand.add_argument("--out", required=True, help="where to write what was found (JSON)")
        checkCommand.add_argument("--detach", action="store_true", help="check in a process of its own (on macOS, in the desktop session, where the keychain is)")
        setupCommand = commands.add_parser("setup", help="set up where runs run, as pglActionRunnerSettings.setup() does, in this process (it starts this)")
        setupCommand.add_argument("stem", help="the Setup's files, without their endings (see pglActionRunnerSettings._setupFiles)")
        arguments = parser.parse_args(argv)
        connection = sys.stdin.readline() if getattr(arguments, "connection", None) == "-" else cls._takeConnectionFile(arguments.connection) if getattr(arguments, "connection", None) else None
        if arguments.command == "launch":
            return 0 if pglActionRunnerLocal._startHere(arguments.runID, arguments.settingsName, connection=connection) else 1
        if arguments.command == "check" and arguments.detach:
            command = [sys.executable, "-m", "pgl.pglActionRunner", "check", "--out", arguments.out] + (["--settingsName", arguments.settingsName] if arguments.settingsName else [])
            logPath = Path(arguments.out).with_suffix(".log")
            pglActionRunnerLocal._startDetached(command, logPath, dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg"))
            return 0
        # no terminal and no windows: a password prompt would wait forever (the password comes from the keychain), and figures are not shown
        from .pglPostgres import pglPostgres
        pglPostgres._askPassword = staticmethod(lambda prompt, *, confirm=False: None)
        os.environ.setdefault("MPLBACKEND", "Agg")
        try:
            import matplotlib
            matplotlib.use("Agg")
        except Exception:
            pass
        if arguments.command == "setup": return pglActionRunnerSettings._runSetupProcess(arguments.stem)
        settings = cls._receiveConnection(connection) if connection else None
        if arguments.command == "check":
            found = cls._checkHere(arguments.settingsName, settings=settings)
            temporary = Path(arguments.out).with_suffix(".partial")
            temporary.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(found, default=str), encoding="utf-8")
            temporary.replace(arguments.out)
            return 0
        # Cancel arrives as an interrupt (see _pglRunReporter)
        if hasattr(signal, "SIGINT"): signal.signal(signal.SIGINT, signal.default_int_handler)
        mark = cls._markInUse()
        try:
            resultSessionID = cls._execute(arguments.runID, settingsName=arguments.settingsName, settings=settings, logPath=arguments.log)
        finally:
            # its marks: the checkout and environment it uses, and (Sherlock) the container image, made as it was submitted
            for used in (mark, Path(os.environ["PGL_RUNNER_IMAGE_MARK"]) if os.environ.get("PGL_RUNNER_IMAGE_MARK") else None):
                if used is None: continue
                try: used.unlink()
                except OSError: pass
            # the run's own login ends with it
            if pglPostgres._suppliedLogin and settings is not None:
                from .pglDatabase import pglDatabase
                postgres = pglPostgres.fromSettings(settings=settings)
                if postgres is not None: pglDatabase._endRunLogin(postgres)
        return 0 if resultSessionID is not None else 1

    # =====================================================================
    @staticmethod
    def _takeConnectionFile(path):
        """How to reach the database, from a file a batch job was given (see pglActionRunnerSherlock._launch), which is then deleted. None if it is not there."""
        try:
            file = Path(path)
            text = file.read_text(encoding="utf-8").splitlines()[0]
        except (OSError, IndexError):
            return None
        try: file.unlink()
        except OSError: pass
        return text

    # =====================================================================
    @staticmethod
    def _markInUse():
        """A run started by a runner elsewhere (pglActionRunnerSSH, Sherlock: PGL_RUNNER_INUSE set) marks the checkout and environment it
        uses while it runs (inuse/<host>-<pid>: "<commit> <environment>"), so clean-up there leaves them. Returns the mark, or None."""
        directory = os.environ.get("PGL_RUNNER_INUSE")
        if not directory: return None
        try:
            mark = Path(directory) / f"{socket.gethostname()}-{os.getpid()}"
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.write_text(f"{os.environ.get('PGL_RUNNER_COMMIT', '')} {os.environ.get('PGL_RUNNER_ENVIRONMENT', '')}\n", encoding="utf-8")
            return mark
        except OSError:
            return None

    # =====================================================================
    @classmethod
    def _connectionFor(cls, host, settingsName, *, runID=None, requireRunLogin=False):
        """How a run (or check) on host reaches the database, handed to it (one line of JSON, read with _receiveConnection), so that
        it needs no settings profile, keychain or desktop login there: this computer's settings profile settingsName (with the user
        name of whoever started it), its databasePath made local when host is the database's server (which then reaches the database
        and its files directly), and a login. For run runID that is a login of its own (pglAccounts._createRunLogin), acting as the
        account that started it, which ends with the run; for a check, or on a database without run logins (requireRunLogin: raise
        instead), the database password saved here, if any. Raises if the profile cannot be read."""
        from urllib.parse import unquote, urlsplit
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        profile = pglDatabase.getSettings(settingsName=settingsName)
        if profile is None: raise RuntimeError(f"The database settings {settingsName or '(default)'!r} could not be read here.")
        postgres = pglPostgres.fromSettings(settings=profile)
        if postgres is None: raise RuntimeError(f"The database configuration of settings {profile.name!r} could not be read.")
        data = dict(profile.toJSONdict(), username=profile.creatorName(), password="", sshPassword="")
        # a run is handed a login, so it does not sign in with Stanford itself (and a PGL there that predates signing in can read the settings)
        data.pop("stanfordSignIn", None)
        location, name = urlsplit(str(profile.databasePath).strip()), str(host).rpartition("@")[2].lower()
        servers = {(location.hostname or "").lower(), (postgres.sshHost or "").lower() if postgres.connectionTransport == "ssh" else ""} - {""}
        if location.scheme in ("ssh", "sftp") and name in servers: data["databasePath"] = unquote(location.path)
        login = pglDatabase._createRunLogin(postgres, runID) if runID is not None else None
        if login is not None:
            return json.dumps({"settings": data, "user": login[0], "password": login[1], "login": login[0]})
        if requireRunLogin:
            raise RuntimeError("this database has no run logins yet, which a run that waits in a queue needs (it is given a login of its own rather than your password): "
                               "apply its pending migrations (Update schema in the database viewer) and start the run again")
        # signed in with Stanford: the sign-in's login (until it expires)
        if getattr(postgres, "_stanfordSignIn", False):
            from .pglStanfordLoginService import pglStanfordSignIn
            signIn = pglStanfordSignIn.cached(postgres)
            if signIn is None: raise RuntimeError("you are not signed in with your SUNet ID: sign in (Sign in with SUNet ID in the database viewer) and try again")
            return json.dumps({"settings": data, "user": signIn["login"], "password": signIn["password"], "login": signIn["login"]})
        return json.dumps({"settings": data, "user": postgres.loginUser, "password": postgres._readSavedPassword(postgres.loginUser)})

    # =====================================================================
    @classmethod
    def _receiveConnection(cls, text):
        """The database settings a run (or check) was handed (see _connectionFor), its password kept in this process's memory only."""
        from .pglDatabase import pglDatabaseSettings
        from .pglPostgres import pglPostgres
        data = json.loads(text)
        # the cache where the runner puts it, given as PGL_RUNNER_CACHE_DIR (pglActionRunnerSherlock: scratch, not the small home folder)
        if os.environ.get("PGL_RUNNER_CACHE_DIR", "").strip(): data["settings"]["cacheDir"] = os.environ["PGL_RUNNER_CACHE_DIR"].strip()
        if data.get("user") and data.get("password"): pglPostgres._suppliedPasswords[data["user"]] = data["password"]
        # a run's own login (see pglAccounts._createRunLogin), used instead of the settings' account
        if data.get("login"): pglPostgres._suppliedLogin = data["login"]
        return pglDatabaseSettings.fromJSONdict(data["settings"])

    # =====================================================================
    @classmethod
    def _checkHere(cls, settingsName, *, settings=None):
        """Whether this computer is ready for runs (python -m pgl.pglActionRunner check): its PGL, its settings profile (local or
        not) and database connection, and its external tools, checked afresh. A JSON-ready dict (pglActionRunnerSSH.verify shows it)."""
        import platform
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        found = {"pglVersion": cls._pglVersion(), "python": platform.python_version(), "executable": sys.executable, "host": socket.gethostname()}
        with pglMessages.collectWarnings() as warnings:
            try:
                profile = settings if settings is not None else pglDatabase.getSettings(settingsName=settingsName)
                postgres = pglPostgres.fromSettings(settings=profile) if profile is not None else None
                if profile is None:
                    found["database"] = {"ok": False, "detail": warnings[-1] if warnings else f"There is no settings profile {settingsName!r} on this computer."}
                elif postgres is None:
                    found["database"] = {"ok": False, "detail": warnings[-1] if warnings else f"The database configuration of profile {profile.name!r} could not be read."}
                else:
                    summary = pglDatabase._checkStatus(postgres=postgres)
                    local = postgres.connectionTransport == "direct" and not getattr(postgres, "_configurationLoadedRemotely", False)
                    found["database"] = {"ok": bool(summary), "detail": summary or (warnings[-1] if warnings else "The database did not respond."),
                                         "profile": profile.name, "databasePath": str(profile.databasePath), "local": local}
            except Exception as error:
                found["database"] = {"ok": False, "detail": pglMessages.formatError(error)}
            try:
                from .pglExternalTools import pglExternalTool
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    pglExternalTool.validate(timeout=90.0, printOutput=False)
                fields = ("toolName", "label", "installation", "isDefault", "status", "available", "version", "location", "diagnostic")
                found["tools"] = [{field: report.get(field) for field in fields} for report in pglExternalTool.getToolReports()]
            except Exception as error:
                found["tools"], found["toolsProblem"] = [], pglMessages.formatError(error)
        return found


###########################################################################
# A run on this computer
###########################################################################
class pglActionRunnerLocal(pglActionRunner):
    """Run a saved pipeline on a session in a process on this computer (see pglActionRunner).

    start() starts `python -m pgl.pglActionRunner run <runID>` with this Python, so that it goes on
    when the program that started it quits. Its output goes to ~/.cache/pgl/actionRuns/run<runID>.log.
    Whether it is alive is checked by its pid and start time; Cancel interrupts it at once.

    On macOS a process of its own session is not enough: when an app quits (the database viewer,
    or VS Code running a notebook's kernel), macOS stops every process the app started, however
    it was started (SIGTERM, to the run and to its tools and workers). So there the run starts as
    an app of its own, through LaunchServices: PGL Run (~/.cache/pgl/PGL Run.app, made as needed),
    a background app (no Dock icon) that runs the command it is given (_launchMacApp).
    """
    RUNNER = "local"
    # the app runs start in on macOS (see _macRunApp)
    MACAPP_IDENTIFIER = "pgl.pglActionRun"
    # what not to pass on to it: names of the app that started the run, set by macOS for that app
    MACAPP_SKIPPED = ("__CFBundleIdentifier", "XPC_SERVICE_NAME", "XPC_FLAGS", "PGL_DESKTOP_APP")

    # =====================================================================
    def _launch(self, runID):
        return self._startHere(runID, self.settingsName, raiseErrors=True)

    # =====================================================================
    @staticmethod
    def _runFolderEnvironment():
        """Where a run here keeps its data cache and temporary files once the Run folder is moved off the home folder (the runner folder,
        ~/.pgl/runner, a link to it: pglActionRunnerSSH._moveRunFolder): PGL_RUNNER_CACHE_DIR and TMPDIR in it ({} while it is not)."""
        runner = Path.home() / pglActionRunnerSSH.REMOTE_HOME
        if not runner.is_symlink(): return {}
        environment = {"PGL_RUNNER_CACHE_DIR": str(runner / "cache"), "TMPDIR": str(runner / "tmp")}
        for folder in environment.values(): Path(folder).mkdir(parents=True, exist_ok=True)
        return environment

    # =====================================================================
    @classmethod
    def _startHere(cls, runID, settingsName, *, raiseErrors=False, connection=None):
        """Start a recorded run in a process of its own on this computer (python -m pgl.pglActionRunner launch, which
        pglActionRunnerSSH uses on the computer it runs on, handing it connection: how to reach the database, passed on to the
        run on its standard input). Returns whether it started; raises instead if raiseErrors."""
        try:
            logPath = cls._logPath(runID)
            logPath.parent.mkdir(parents=True, exist_ok=True)
            command = cls._command(runID, settingsName, logPath) + (["--connection", "-"] if connection else [])
            cls._startDetached(command, logPath, dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg", **cls._runFolderEnvironment()), what=f"Run {runID}", stdinText=connection)
            return True
        except Exception as error:
            if raiseErrors: raise
            pglMessages.warning(f"Run {runID} did not start: {pglMessages.formatError(error)}")
            return False

    # =====================================================================
    @classmethod
    def _startDetached(cls, command, logPath, environment, *, what="The command", stdinText=None):
        """Start command in a process of its own that goes on when this program quits, its output to logPath: on macOS
        as PGL Run (an app of its own, in the desktop session), else (or if that fails) as a process in a session of its own.
        With stdinText (given to it on its standard input, e.g. a run started over SSH handed how to reach the database), always
        as a process of its own: it needs no desktop session (an SSH session ending does not stop it)."""
        if sys.platform == "darwin" and stdinText is None:
            try:
                return cls._launchMacApp(command, logPath, environment)
            except Exception as error:
                pglMessages.warning(f"{what} could not start as an app of its own ({pglMessages.formatError(error)}), so it was started from this program "
                                    "instead. It stops if this program (e.g. the database viewer, or the editor running this notebook) quits.", level=1)
        with open(logPath, "ab") as log:
            options = dict(start_new_session=True) if os.name == "posix" else dict(creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL if stdinText is None else subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                       cwd=str(Path.home()), env=environment, close_fds=True, **options)
        if stdinText is not None:
            # handed over through a pipe, never a file; the process reads it as it starts
            try:
                process.stdin.write(stdinText.encode("utf-8") if stdinText.endswith("\n") else (stdinText + "\n").encode("utf-8"))
            finally:
                process.stdin.close()
        # reaped when it ends, so that while this program lives it does not linger as a zombie
        threading.Thread(target=process.wait, name="pglActionRunProcess", daemon=True).start()
        return process

    # =====================================================================
    @classmethod
    def _launchMacApp(cls, command, logPath, environment):
        """Start command as PGL Run, an app of its own (macOS), with this environment, its output to logPath. Raises if it did not start."""
        environmentArguments = [argument for name, value in environment.items() if name not in cls.MACAPP_SKIPPED for argument in ("--env", f"{name}={value}")]
        # -n: a new instance for each run; -g: in the background; LaunchServices connects its output to the log (its errors too: see _macRunApp)
        arguments = ["/usr/bin/open", "-n", "-g", "--stdin", os.devnull, "--stdout", str(logPath), *environmentArguments, str(cls._macRunApp()), "--args", *command]
        result = subprocess.run(arguments, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        if result.returncode != 0: raise RuntimeError((result.stderr or result.stdout).strip() or f"open exited with status {result.returncode}")

    # =====================================================================
    @classmethod
    def _macRunApp(cls):
        """PGL Run (~/.cache/pgl/PGL Run.app): a background app that runs, from the home folder, the command it is given (its errors with its output); made, or remade, if it is not as it should be."""
        import plistlib
        app = Path.home() / ".cache" / "pgl" / "PGL Run.app"
        info = {"CFBundleName": "PGL Run", "CFBundleDisplayName": "PGL Run", "CFBundleIdentifier": cls.MACAPP_IDENTIFIER, "CFBundleExecutable": "pglActionRun",
                "CFBundlePackageType": "APPL", "CFBundleShortVersionString": "1.0", "LSBackgroundOnly": True}
        program = '#!/bin/sh\n# PGL Run: runs a pipeline run (pglActionRunnerLocal) as an app of its own, so that it goes on when the app that started it quits\ncd "$HOME" || exit 1\nexec "$@" 2>&1\n'
        infoPath, programPath = app / "Contents" / "Info.plist", app / "Contents" / "MacOS" / "pglActionRun"
        try:
            with open(infoPath, "rb") as handle: current = plistlib.load(handle) == info and programPath.read_text(encoding="utf-8") == program and os.access(programPath, os.X_OK)
        except (OSError, ValueError, plistlib.InvalidFileException):
            current = False
        if not current:
            programPath.parent.mkdir(parents=True, exist_ok=True)
            with open(infoPath, "wb") as handle: plistlib.dump(info, handle)
            programPath.write_text(program, encoding="utf-8")
            programPath.chmod(0o755)
        return app

    # =====================================================================
    @classmethod
    def _command(cls, runID, settingsName, logPath):
        """The run's command line (tests replace it, to run the same process with their own settings)."""
        command = [sys.executable, "-m", "pgl.pglActionRunner", "run", str(runID), "--log", str(logPath)]
        if settingsName: command += ["--settingsName", settingsName]
        return command

    # =====================================================================
    @staticmethod
    def _logPath(runID):
        return Path.home() / ".cache" / "pgl" / "actionRuns" / f"run{runID}.log"

    # =====================================================================
    @classmethod
    def _process(cls, record):
        """The run's process (psutil), if it runs on this computer and is still the one that claimed the run; else None."""
        if record.get("host") != socket.gethostname() or record.get("pid") is None: return None
        try:
            import psutil
            process = psutil.Process(record["pid"])
            if process.status() == psutil.STATUS_ZOMBIE: return None
            started = record.get("processStartedAt")
            if started is not None and abs(process.create_time() - started) > 1.0: return None
            return process
        except Exception:
            return None

    # =====================================================================
    @classmethod
    def _alive(cls, record):
        # started elsewhere, or not yet claimed by its process: only the heartbeat can say
        if record.get("host") != socket.gethostname() or record.get("pid") is None: return None
        return cls._process(record) is not None

    # =====================================================================
    @classmethod
    def _interrupt(cls, record):
        process = cls._process(record)
        if process is None or not hasattr(signal, "SIGINT"): return False
        try:
            os.kill(process.pid, signal.SIGINT)
            return True
        except OSError:
            return False


    # =====================================================================
    # Checking and setting up this computer
    # =====================================================================
    @classmethod
    def verify(cls, settingsName=None):
        """Check this computer is ready for runs and print what was found, with what to do about anything missing: its settings
        profile (settingsName, None: the default) and the database it reaches, and the external tools runs use (AFNI, MATLAB,
        GLMsingle, dcm2niix). Returns whether it is ready."""
        settingsName = pglActionRunnerSSH._profileName(settingsName)
        pglMessages.print(f"Checking this computer for runs (settings {settingsName!r}; external tools can take a minute) …")
        checks = pglActionRunnerSSH._foundChecks("this computer", settingsName, {}, cls._checkHere(settingsName))
        for check in checks: pglActionRunnerSSH._printCheck(*check)
        ready = all(ok is not False for ok, *_ in checks)
        pglMessages.print("This computer is ready for runs." if ready else "This computer is not ready for runs: see above. Setup installs the tools it can.")
        return ready

    # =====================================================================
    @classmethod
    def setup(cls, settingsName=None, *, ask=True):
        """Install, into this Python's environment, the external tools runs use that are missing and can be installed without anyone's
        help (dcm2niix, GLMsingle, the MATLAB Engine; AFNI from conda-forge), without asking (pressing Setup is asking; ask is accepted,
        as before, but not used). Then verify(). Returns whether it is ready."""
        settingsName = pglActionRunnerSSH._profileName(settingsName)
        pglMessages.print("Checking the tools on this computer …")
        found = cls._checkHere(settingsName)
        conda = os.environ.get("CONDA_EXE") or shutil.which("conda") or shutil.which("mamba")
        for tool in found.get("tools", []):
            if tool.get("available") or not tool.get("isDefault"): continue
            install = pglActionRunnerSSH._toolInstaller(tool["toolName"], {})
            if install is None:
                pglMessages.print(f"  {tool['label']} is not available: {tool.get('diagnostic') or tool.get('status')}. {pglActionRunnerSSH._toolAdvice(tool['toolName'], {})}")
                continue
            pglMessages.print(f"{tool['label']} is not available here: installing it into this Python's environment ({sys.prefix}).")
            environment = dict(os.environ, PYTHONUNBUFFERED="1", **({"CONDA_EXE": conda} if conda else {}))
            process = subprocess.Popen([sys.executable, "-c", install[1]], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=environment)
            for line in process.stdout: pglMessages.print(f"  {line.rstrip()}")
            code = process.wait()
            # a failure as a warning (red in a window), what happened on its own line
            if code == 0: pglMessages.print(f"Installing {tool['label']}: done.")
            else: pglMessages.warning(f"Installing {tool['label']} failed (exit status {code}).\n\nIts output above says why.")
        return cls.verify(settingsName)


###########################################################################
# A run on another computer, over SSH
###########################################################################
class pglActionRunnerSSH(pglActionRunner):
    """Run a saved pipeline on a session on another computer reached over SSH (e.g. lagavulin, the database's server),
    so it goes on whatever happens to this one (closed, asleep, off the network). See pglActionRunner.

    The run uses this computer's latest commit of PGL (HEAD), never uncommitted changes: start() sends the commit to the
    other computer (git push over SSH, so it need not be on GitHub) and runs it there from a checkout of that commit, in
    an environment made for runs, both under ~/.pgl/runner there (REMOTE_HOME). It warns about code here with changes not
    committed, since the run does not have them. The run is handed how to reach the database as it starts (_connectionFor:
    this computer's settings profile, with the database password saved here, sent over the SSH connection and kept in the
    run's memory only), so it needs no settings profile, keychain or desktop login there; on the database's server it reaches
    the database and its files directly. It runs as a process of its own, which goes on when the SSH connection ends.

    verify() checks the other computer is ready (SSH, conda, the checkout, the environment, the database as runs reach it,
    external tools) and says what is missing; setup() makes or updates what it can, asking first.

    Example:
        pglActionRunnerSSH.verify("lagavulin.stanford.edu", settingsName="lagavulin")
        pglActionRunnerSSH.setup("lagavulin.stanford.edu", settingsName="lagavulin")
        runner = pglActionRunnerSSH(pipeline="GLM Pipeline", sessionID=31, settingsName="lagavulin")   # host: the database's SSH server
        runner.start()            # sends the latest commit if needed, then starts the run there
    """
    RUNNER = "ssh"
    host = Unicode(default_value=None, allow_none=True, help="The computer to run on, reached over SSH (user@host allowed); None: the database's SSH server")
    # under the other computer's home folder: the repository commits are sent to (pgl.git), a checkout of each (code/<commit>),
    # the environment runs use (env, recording the environment definition it was made from in env/.pglEnvironment), and logs
    REMOTE_HOME = ".pgl/runner"
    # checkouts kept besides the newest KEEP_CHECKOUTS: those used in the last KEEP_DAYS (a run touches its checkout as it starts)
    KEEP_CHECKOUTS = 8
    KEEP_DAYS = 7
    SSH_TIMEOUT_SECONDS = 30
    # logins with a password (saved in the keychain, see _pglSSHLogin): whether this kind of runner always needs one, and has Duo (answered with a push)
    PASSWORD_REQUIRED = False
    DUO = False
    # logins that answer Duo, besides every login of a kind of runner with DUO (a Slurm cluster's, when its settings tick Duo: noteDuo)
    _duoLogins = set()
    # whether runs (and checks) are handed how to reach the database as they start (_connectionFor), rather than using a settings
    # profile of the same name there: they start at once, while the program starting them can hand it over
    HANDS_CONNECTION = True
    # whether the first run with an environment definition makes its environment (else Setup must)
    AUTO_ENVIRONMENT = True
    # whether external tools can be installed there (installTool, Setup); else they come with what runs run in (Sherlock's containers)
    INSTALLS_TOOLS = True
    # how long verify() waits for the check in the desktop session (it validates external tools, which can take a while)
    CHECK_SECONDS = 300
    # files whose uncommitted changes start() warns about: code the run would use (not notebooks or documents)
    CODE_SUFFIXES = (".py", ".pyx", ".c", ".cpp", ".h", ".m", ".yml", ".yaml", ".toml", ".cfg", ".sql")
    # what the environment is made from: its definition in a commit (install.py renders it from this file)
    ENVIRONMENT_DEFINITION = "scripts/makeEnvironments.py"
    # the commit a run started here runs (set by start())
    _commit = None

    # =====================================================================
    # Running
    # =====================================================================
    def start(self):
        """Start the run there: once it is recorded (the database viewer shows its box), send this computer's latest commit if the other
        computer does not have it, make its checkout and (the first run with its environment definition there, AUTO_ENVIRONMENT) its
        environment, saying meanwhile what is being done (here and in the run's box), then start its process. Returns its runID once it
        has started, or None if it could not start (a warning says why). Cancelling it meanwhile stops that."""
        host = self._resolveHost(self.host, self.settingsName)
        if host is None: return None
        commit = self._localCommit(warn=True)
        if commit is None: return None
        self.host, self._commit = host, commit
        return super().start()

    # =====================================================================
    def run(self):
        """Start the run on the other computer, then wait here until it ends. Returns the sessionID of the checkpoint saved, or None."""
        if self.start() is None: return None
        return self.wait()

    # =====================================================================
    def _configuration(self, profile):
        return {**super()._configuration(profile), "host": self.host, "commit": self._commit}

    # =====================================================================
    def _beforeLaunch(self, runID):
        """Ready the other computer for the run (see start), saying what is being done. Raises _pglStartProblem (why) if it cannot."""
        host, commit = self.host, self._commit
        with self._startingReport(runID) as report:
            report(f"Preparing {host}: checking what it has")
            try:
                facts = self._remoteFacts(host, commit, **self._runOptions())
            except _pglImageNameError as error:
                raise _pglStartProblem(str(error))
            except Exception as error:
                raise _pglStartProblem(f"{host} could not be reached over SSH: {pglMessages.formatError(error).rstrip('.')}. {self._sshAdvice(host)}")
            if not (facts.get("commit") and facts.get("checkout")): report(f"Preparing {host}: sending commit {commit[:7]} and making its checkout")
            problem = self._readyCommit(host, commit, facts)
            if problem is not None: raise _pglStartProblem(problem)
            facts = self._remoteFacts(host, commit, **self._runOptions())
            if not facts.get("env"):
                if not self.AUTO_ENVIRONMENT: raise _pglStartProblem(self._environmentProblem(commit, facts))
                if not facts.get("condaModern"):
                    raise _pglStartProblem(f"The runs' environment cannot be made on {host}: {self._condaProblem(host, facts)} Press Setup (in the runner's settings), which installs Miniforge there (asking first).")
                stage = f"Preparing {host}: making the runs' Python environment (the first run there with this environment definition; it takes 10-30 minutes)"
                report(stage)
                code = self._remoteJob(host, self._environmentScript(commit), [commit, self._environmentStamp(commit)], "Making the environment",
                                       onOutput=lambda line: report(f"{stage} — {line}", line=True), onPoll=lambda: report(stage, line=True))
                if code != 0:
                    raise _pglStartProblem(f"The runs' environment could not be made on {host}" + (f" (exit status {code})" if code is not None else "") +
                                           f": see its log in ~/{self.REMOTE_HOME}/jobs there, or run Setup (in the runner's settings) to see what happens.")
                # the checkout's native extensions (macOS) are built with the environment's Python
                report(f"Preparing {host}: building PGL's native extensions")
                self._readyCommit(host, commit, self._remoteFacts(host, commit), rebuild=True)
            report(f"Starting on {host}")

    # =====================================================================
    def _runOptions(self):
        """What this run's checks there are also given (see verify()'s options): none here; pglActionRunnerSherlock: its container."""
        return {}

    # =====================================================================
    def _launch(self, runID):
        """Start the run on the other computer (python -m pgl.pglActionRunner launch there, from the commit's checkout, with the runs' environment)."""
        if self.HANDS_CONNECTION:
            # how to reach the database, in the script itself (sent over the SSH connection), piped to the run: never in a file or on a command line
            script = self._codePrelude(self._commit) + f'''
cd "$runner/code/$1" || exit 3
touch "$runner/code/$1" "$env"
export PGL_RUNNER_INUSE="$runner/inuse" PGL_RUNNER_COMMIT="$1" PGL_RUNNER_ENVIRONMENT="$envName"
# the runner folder moved off the home folder (Run folder): the data cache goes there too
[ -L "$runner" ] && export PGL_RUNNER_CACHE_DIR="$runner/cache"
connection={shlex.quote(self._connectionFor(self.host, self.settingsName, runID=runID))}
printf '%s\\n' "$connection" | PYTHONPATH="$PWD" PATH="$env/bin:$PATH" "$env/bin/python" -m pgl.pglActionRunner launch "$2" --connection -
'''
        else:
            script = self._codePrelude(self._commit) + '''
cd "$runner/code/$1" || exit 3
touch "$runner/code/$1" "$env"
export PGL_RUNNER_INUSE="$runner/inuse" PGL_RUNNER_COMMIT="$1" PGL_RUNNER_ENVIRONMENT="$envName"
# the runner folder moved off the home folder (Run folder): the data cache goes there too
[ -L "$runner" ] && export PGL_RUNNER_CACHE_DIR="$runner/cache"
PYTHONPATH="$PWD" PATH="$env/bin:$PATH" exec "$env/bin/python" -m pgl.pglActionRunner launch "$2" --settingsName "$3"
'''
        result = self._remote(self.host, script, [self._commit, str(runID), self.settingsName or ""], timeout=120)
        if result.returncode != 0:
            raise RuntimeError(f"it did not start on {self.host}: {(result.stderr or result.stdout).strip() or f'exit status {result.returncode}'}")

    # =====================================================================
    @classmethod
    def _alive(cls, record):
        """Whether the run's process is alive on its computer (asked over SSH); None if it has not started, or the computer cannot be reached."""
        host = cls._recordConfiguration(record).get("host")
        if not host or record.get("pid") is None: return None
        try:
            result = cls._remote(host, 'ps -p "$1" -o command= || true', [str(record["pid"])], timeout=20, interactive=False)
        except Exception:
            return None
        if result.returncode != 0: return None
        # gone, or the pid now belongs to another program (a wrong False would record a live run as failed, so only a clear no is False)
        command = result.stdout.strip()
        return bool(command) and f" run {record['runID']} --log " in f"{command} "

    # =====================================================================
    @classmethod
    def _interrupt(cls, record):
        """Interrupt the run's process on its computer (over SSH), if it is still the run's."""
        host = cls._recordConfiguration(record).get("host")
        if not host or record.get("pid") is None: return False
        script = 'case "$(ps -p "$1" -o command= 2>/dev/null) " in *" run $2 --log "*) kill -INT "$1" && echo interrupted;; esac'
        try:
            result = cls._remote(host, script, [str(record["pid"]), str(record["runID"])], timeout=20)
        except Exception:
            return False
        return "interrupted" in result.stdout

    # =====================================================================
    @classmethod
    def _readLog(cls, record, maxBytes=16000):
        """The end of the run's log, read on its computer over SSH; None if it cannot be."""
        host, location = cls._recordConfiguration(record).get("host"), cls._logLocation(record)
        if not host or not location: return None
        try:
            # (a relative location is in the home folder there, where the command runs)
            result = cls._remote(host, 'tail -c "$1" "$2"', [str(int(maxBytes)), location], timeout=20, interactive=False, raw=True)
        except Exception:
            return None
        return result.stdout if result.returncode == 0 else None

    # =====================================================================
    # Checking and setting up the other computer
    # =====================================================================
    @classmethod
    def verify(cls, host=None, settingsName=None, **options):
        """Check the other computer is ready for runs and print what was found, with what to do about anything missing:
        SSH, the desktop login (macOS), conda, this computer's latest commit and its checkout there, the runs' environment,
        and, checked there in the desktop session: the settings profile of the same name, the database, and external
        tools (AFNI, MATLAB, GLMsingle, dcm2niix). options: what a kind of runner also checks (pglActionRunnerSherlock:
        partition and container). Returns whether it is ready."""
        host = cls._resolveHost(host, settingsName)
        if host is None: return False
        commit = cls._localCommit(warn=True)
        if commit is None: return False
        settingsName = cls._profileName(settingsName)
        pglMessages.print(f"Checking {host} for runs (settings {settingsName!r}, commit {commit[:7]}):")
        try:
            facts = cls._remoteFacts(host, commit, **options)
        except _pglImageNameError as error:
            cls._printCheck(False, "Container", str(error), None)
            return False
        except Exception as error:
            cls._printCheck(False, "SSH", f"{host} could not be reached: {pglMessages.formatError(error)}", cls._sshAdvice(host))
            return False
        checks = cls._shellChecks(host, commit, facts, **options)
        found = None
        if all(ok for ok, *_ in checks if ok is not None) and facts.get("env") and facts.get("checkout"):
            pglMessages.print(f"  … checking the database and tools on {host}" + (" in the desktop session" if facts.get("os") == "Darwin" else "") + " (external tools can take a minute)")
            found = cls._remoteCheck(host, commit, settingsName, **options)
        checks += cls._foundChecks(host, settingsName, facts, found)
        for check in checks: cls._printCheck(*check)
        ready = all(ok is not False for ok, *_ in checks) and found is not None
        if ready: pglMessages.print(f"{host} is ready for runs.")
        else:
            # why, in red: the first thing that failed (✗), else why its database and tools were not checked
            failed = [(what, detail) for ok, what, detail, _ in checks if ok is False]
            why = f"{failed[0][0]}: {failed[0][1]}" if failed else cls._uncheckedReason(facts)
            others = ("\n\nAlso not ready (see ✗ above): " + ", ".join(what for what, _ in failed[1:]) + ".") if len(failed) > 1 else ""
            pglMessages.warning(f"{host} is not ready for runs: {why}.{others}\n\nSetup (in the runner's settings, or {cls.__name__}.setup({host!r}, settingsName={settingsName!r})) fixes what it can.")
        cls._offerFixes(host, found)
        return ready

    # =====================================================================
    # Fixes Verify offers for what must be fixed by hand (pglMessages.fix: what happened, what to do, the commands, and buttons)
    # =====================================================================
    # the place's name in a fix's buttons (None: its host name), and what a fix of the SSH key adds for this kind of runner
    PLACE_NAME = None
    KEY_NOTE = ""
    # the key runs log in to the database's server with, made for them (no passphrase: a batch job cannot type one)
    RUNS_KEY = "~/.ssh/pgl_runs"

    @classmethod
    def _offerFixes(cls, host, found):
        """Offer the fix of what the check there found that must be fixed by hand: the database's server refusing runs' SSH login."""
        detail = ((found or {}).get("database") or {}).get("detail") or ""
        match = re.search(r"Permission denied reading PostgreSQL configuration: ((?:ssh|sftp)://\S+)", detail)
        if match: cls._offerKeyFix(host, match.group(1))

    # =====================================================================
    @classmethod
    def _offerKeyFix(cls, host, location):
        """The database's files are on its server (location: ssh://server/path), which refused the login of runs on host: offer the
        commands making host an SSH key the server accepts (RUNS_KEY), for the user this computer logs in there as, and, on macOS, a
        button logging in to host in Terminal with them (_openTerminal)."""
        from urllib.parse import unquote, urlsplit
        url = urlsplit(location)
        server = url.hostname or location
        user = unquote(url.username) if url.username else cls._serverUser(server)
        place = cls.PLACE_NAME or host.rpartition("@")[2]
        key = cls.RUNS_KEY
        commands = (f"# 1. a key for runs, without a passphrase (a batch job cannot type one); made once\n"
                    f"mkdir -p ~/.ssh && chmod 700 ~/.ssh\n"
                    f"[ -f {key} ] || ssh-keygen -q -t ed25519 -N \"\" -C \"PGL runs on {place}\" -f {key}\n"
                    f"# 2. add it on {server}: asks once for {user}'s password there\n"
                    f"echo \">>> Next: the password of {user} on {server} (your password there, not on {place})\"\n"
                    f"ssh-copy-id -i {key}.pub {user}@{server}\n"
                    f"# 3. runs log in to {server} as {user}, with that key\n"
                    f"grep -qx \"Host {server}\" ~/.ssh/config 2>/dev/null || printf '\\nHost {server}\\n    User {user}\\n    IdentityFile {key}\\n' >> ~/.ssh/config\n"
                    f"chmod 600 ~/.ssh/config\n"
                    f"# 4. check: prints \"{server}: OK\" without asking for anything\n"
                    f"ssh -o BatchMode=yes {server} true && echo \"{server}: OK\"\n")
        title = f"Runs on {place} cannot log in to {server}, where the database's files are"
        text = (f"The check ran on {place} the way runs do, and {server} refused its SSH login. Runs read the database's settings and files "
                f"on {server} over SSH, logging in by themselves, with no password or Duo to answer: so {place} needs an SSH key that "
                f"{server} accepts for {user}.\n\n"
                f"To fix it, log in to {place} in a terminal and run the commands below, once (step 2 asks for {user}'s password on {server}). "
                + (cls.KEY_NOTE + " " if cls.KEY_NOTE else "") + "Then press Verify again.\n\n"
                f"Keep in mind that anyone who can log in to your account on {place} can then log in to {server} as {user}.")
        actions = [(f"Log in to {place} in Terminal", lambda: cls._openTerminal(host, title, commands))] if sys.platform == "darwin" else []
        pglMessages.fix(title, text, commands, actions)

    # =====================================================================
    @classmethod
    def _databaseServer(cls, host, settingsName):
        """Where runs on host read the database's files over SSH, logging in by themselves: (server, user, location: its ssh:// URL), from
        the settings profile settingsName; None when they do not (its files are not on another computer reached over SSH, or host is
        that computer, where runs read them directly)."""
        from urllib.parse import unquote, urlsplit
        from .pglDatabase import pglDatabase
        profile = pglDatabase.getSettings(settingsName=settingsName)
        location = str(getattr(profile, "databasePath", "") or "").strip() if profile is not None else ""
        url = urlsplit(location)
        if url.scheme not in ("ssh", "sftp") or not url.hostname: return None
        if url.hostname.lower() == str(host).rpartition("@")[2].lower(): return None
        return url.hostname, unquote(url.username) if url.username else cls._serverUser(url.hostname), location

    # =====================================================================
    @classmethod
    def _databaseKeyWorks(cls, host, server):
        """Whether runs on host can log in to server by themselves (ssh there with nothing to type, as runs do); None if host cannot be asked.
        The server's host key is accepted the first time (runs cannot answer that question either)."""
        try:
            result = cls._remote(host, 'ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new "$1" true </dev/null >/dev/null 2>&1 && echo works', [server], timeout=60)
        except Exception:
            return None
        return "works" in result.stdout

    # =====================================================================
    @classmethod
    def _readyDatabaseKey(cls, host, settingsName):
        """Let runs on host log in by themselves to the server the database's files are on (_databaseServer), unless they can: make them
        a key there without a passphrase (RUNS_KEY), add it to the server's ~/.ssh/authorized_keys through this computer's own login there
        (so no password is typed), and have host's ssh use it for the server (~/.ssh/config there). If this computer cannot log in there
        by itself, says how to do it by hand (_offerKeyFix). Returns whether runs can log in there now."""
        found = cls._databaseServer(host, settingsName)
        if found is None: return True
        server, user, location = found
        place = cls.PLACE_NAME or host.rpartition("@")[2]
        if cls._databaseKeyWorks(host, server): return True
        pglMessages.print(f"  Letting runs on {place} log in to {server} (where the database's files are) as {user}, with a key made for them …")
        key = cls.RUNS_KEY
        made = cls._remote(host, f'mkdir -p ~/.ssh && chmod 700 ~/.ssh && {{ [ -f {key} ] || ssh-keygen -q -t ed25519 -N "" -C "PGL runs on $(hostname)" -f {key}; }} && cat {key}.pub', timeout=60)
        publicKey = made.stdout.strip().splitlines()[-1] if made.returncode == 0 and made.stdout.strip() else ""
        if not publicKey.startswith("ssh-"):
            pglMessages.warning(f"A key for runs could not be made on {place}: {(made.stderr or made.stdout).strip() or f'exit status {made.returncode}'}")
            return False
        try:
            added = cls._remote(f"{user}@{server}", 'mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && '
                                '{ grep -qxF "$1" ~/.ssh/authorized_keys || printf "%s\\n" "$1" >> ~/.ssh/authorized_keys; } && echo added', [publicKey], timeout=60, interactive=False)
            ok = "added" in added.stdout
        except Exception:
            ok = False
        if not ok:
            pglMessages.warning(f"Runs on {place} cannot log in to {server} yet: this computer could not add their key there by itself.\n\nThe commands below do it by hand, once.")
            cls._offerKeyFix(host, location)
            return False
        configured = cls._remote(host, f'grep -qx "Host {server}" ~/.ssh/config 2>/dev/null || printf "\\nHost {server}\\n    User {user}\\n    IdentityFile {key}\\n" >> ~/.ssh/config; chmod 600 ~/.ssh/config', timeout=60)
        if configured.returncode == 0 and cls._databaseKeyWorks(host, server):
            pglMessages.print(f"  Runs on {place} log in to {server} as {user} now (key {key} there, added to {server}'s ~/.ssh/authorized_keys).")
            return True
        pglMessages.warning(f"Runs on {place} still cannot log in to {server}, although their key was added there.\n\n{place}'s ~/.ssh/config may already say how to log in to {server} "
                            f"(a Host {server} entry): give it User {user} and IdentityFile {key}, or use the commands below.")
        cls._offerKeyFix(host, location)
        return False

    # =====================================================================
    @staticmethod
    def _serverUser(server):
        """The user this computer logs in to server as over SSH (its ssh configuration's User, from ssh -G), else this computer's user name."""
        import getpass
        try:
            result = subprocess.run([shutil.which("ssh") or "ssh", "-G", server], capture_output=True, text=True, timeout=15, check=False)
            for line in result.stdout.splitlines():
                key, _, value = line.partition(" ")
                if key == "user" and value.strip(): return value.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return getpass.getuser()

    # =====================================================================
    @classmethod
    def _openTerminal(cls, host, title, commands):
        """Open Terminal (macOS) logged in to host (through its shared connection if it is open; else logging in there, password and
        Duo answered in Terminal), showing title and commands and offering to run them, then leaving a shell there. The script is sent
        encoded (base64), so any login shell there (bash, tcsh) runs it, and removes itself as it starts."""
        import base64
        import tempfile
        user, _, name = host.rpartition("@")
        place = cls.PLACE_NAME or name
        try:
            command, name = cls._sshCommand(host, interactive=False)
            login = f"Logging in to {place} ({name}) as {user or 'you'}, through the connection already open."
        except Exception:
            command = [shutil.which("ssh") or "ssh"] + (["-l", user] if user else [])
            login = (f"Logging in to {place} ({name}) as {user or 'you'}.\n"
                     f">>> When it asks for a password: {user + chr(39) + 's' if user else 'your'} password on {place}" + (", then approve Duo." if cls._usesDuo(host) else "."))
        delimiter = "PGL_FIX_END"
        if delimiter in title + commands: raise ValueError(f"A fix must not contain {delimiter}.")
        remote = ('rm -f "$0"\nclear\n'
                  f"cat <<'{delimiter}'\n{title}\n\nThe commands that fix it:\n\n{commands.rstrip()}\n\n{delimiter}\n"
                  "printf 'Run them now? [y/N] '\nread answer\n"
                  'case "$answer" in [yY]*)\n    commands="$(mktemp)"\n'
                  f"    cat > \"$commands\" <<'{delimiter}'\n{commands.rstrip()}\n{delimiter}\n"
                  '    echo; bash -v "$commands"; rm -f "$commands";;\nesac\n'
                  f"echo; echo {shlex.quote('This is a shell on ' + host + ': type exit to close it.')}\nexec bash -l\n")
        encoded = base64.b64encode(remote.encode()).decode()
        run = f"mkdir -p ~/{cls.REMOTE_HOME} && echo {encoded} | base64 --decode > ~/{cls.REMOTE_HOME}/fix.sh && exec bash ~/{cls.REMOTE_HOME}/fix.sh"
        script = ('#!/bin/sh\nrm -f "$0"\nclear\n' + "".join(f"echo {shlex.quote(line)}\n" for line in login.splitlines())
                  + "exec " + shlex.join(command + ["-t", name, run]) + "\n")
        handle, path = tempfile.mkstemp(prefix="pglFix-", suffix=".command")
        with os.fdopen(handle, "w") as file: file.write(script)
        os.chmod(path, 0o700)
        subprocess.run(["open", "-a", "Terminal", path], check=True, timeout=30)

    # =====================================================================
    @classmethod
    def _sshAdvice(cls, host):
        """What to do when host cannot be reached over SSH."""
        login = cls._login(host)
        if cls.PASSWORD_REQUIRED or cls._hasPassword(login):
            return f"Check the password saved for {login} (the runner's settings: Password, Store in keychain)" + (" and approve the Duo push" if cls._usesDuo(host) else "") + ", and that " + host.rpartition("@")[2] + " can be reached from here."
        return f"Check that `ssh {host}` works from a terminal without a password prompt (an SSH key), or store its password in the runner's settings (pgl.actionRunnerSettings())."

    # =====================================================================
    @classmethod
    def setup(cls, host=None, settingsName=None, *, ask=True, condaPrefix=None, databaseKey=False, **options):
        """Make or update, on the other computer, what runs need, without asking (pressing Setup is asking for each of these), except
        Miniforge, installed (in condaPrefix, else a folder ask(question, folder) chooses: see _askFolder) when it has no conda 23.10 or
        newer (an older one's solver can take hours on the runs' environment); then the
        repository and this computer's latest commit (sent over SSH) with its checkout, the runs' environment for the commit's
        environment definition (python install.py --prefix ~/.pgl/runner/envs/<its name> --no-editable there, which takes a while;
        the first run makes it too, for a kind of runner with AUTO_ENVIRONMENT), and missing external tools that can be installed without anyone at
        that computer (dcm2niix, GLMsingle, the MATLAB Engine; AFNI from conda-forge). Then verify(), with options. Returns whether it is ready."""
        host = cls._resolveHost(host, settingsName)
        if host is None: return False
        commit = cls._localCommit(warn=True)
        if commit is None: return False
        settingsName = cls._profileName(settingsName)
        try:
            facts = cls._remoteFacts(host, commit)
        except Exception as error:
            pglMessages.warning(f"{host} could not be reached over SSH: {pglMessages.formatError(error)}. {cls._sshAdvice(host)}")
            return False
        if not facts.get("condaModern") and not facts.get("env"):
            if condaPrefix is None: condaPrefix = cls._askMiniforge(ask, host, facts)
            if not condaPrefix:
                pglMessages.warning(f"Miniforge was not installed on {host}, so the runs' environment cannot be made there.\n\n{cls._condaProblem(host, facts)} "
                                    "Press Setup again to install Miniforge (it asks where).")
                return cls.verify(host, settingsName, **options)
            pglMessages.print(f"Installing Miniforge on {host} in {condaPrefix} (no administrator password needed).")
            if cls._remoteJob(host, cls._miniforgeScript(), [condaPrefix], "Installing Miniforge") != 0: return False
            facts = cls._remoteFacts(host, commit)
        if not (facts.get("commit") and facts.get("checkout")):
            pglMessages.print(f"Sending commit {commit[:7]} to {host} and making its checkout in {cls._runnerPath(facts, 'code')} …")
            problem = cls._readyCommit(host, commit, facts)
            if problem is not None:
                pglMessages.warning(problem)
                return False
            facts = cls._remoteFacts(host, commit)
        # with databaseKey (asked first: see pglActionRunnerSettings._setupQuestions), runs there may log in to the database's server
        if databaseKey: cls._readyDatabaseKey(host, settingsName)
        wanted = cls._environmentStamp(commit)
        if not facts.get("env"):
            pglMessages.print(f"Making the runs' environment on {host} in {cls._runnerPath(facts, 'envs/' + cls._environmentName(commit))} (a few GB; this takes 10-30 minutes).")
            if cls._remoteJob(host, cls._environmentScript(commit), [commit, wanted], "Making the environment", resume={"rebuild": commit}) != 0: return False
            # the checkout's native extensions (macOS) are built with the environment's Python
            cls._readyCommit(host, commit, cls._remoteFacts(host, commit), rebuild=True)
        pglMessages.print(f"Checking the database and tools on {host} …")
        found = cls._remoteCheck(host, commit, settingsName)
        for tool in (found or {}).get("tools", []):
            if tool.get("available") or not tool.get("isDefault") or tool.get("status") == "Not supported": continue
            install = cls._toolInstaller(tool["toolName"], facts)
            if install is None:
                why = str(tool.get("diagnostic") or tool.get("status") or "not found").strip().splitlines()[0].rstrip(".:")
                pglMessages.print(f"  {tool['label']} is not available on {host}: {why}. {cls._toolAdvice(tool['toolName'], facts)}")
                continue
            description, code = install
            pglMessages.print(f"{tool['label']} is not available on {host}: {description[0].lower() + description[1:]}.")
            cls._remoteJob(host, cls._toolScript(commit), [commit, code], f"Installing {tool['label']}")
        return cls.verify(host, settingsName, **options)

    # =====================================================================
    # where Miniforge goes unless another folder is chosen (its own installer's default)
    MINIFORGE_FOLDER = "~/miniforge3"

    @classmethod
    def _condaProblem(cls, host, facts):
        """Why the runs' environment cannot be made with the conda there (facts, from _remoteFacts): there is none, or it is too old."""
        if not facts.get("conda"): return f"{host} has no conda."
        return (f"Its conda ({facts.get('condaVersion') or 'version unknown'}, {facts['conda']}) is older than {cls.CONDA_MODERN[0]}.{cls.CONDA_MODERN[1]}, "
                "whose solver can take hours on the runs' environment.")

    # =====================================================================
    @classmethod
    def _askMiniforge(cls, ask, host, facts):
        """Ask whether to install Miniforge on host, and where (see _askFolder). The folder (as typed, ~ for the home folder), or None."""
        question = (f"Install Miniforge on {host}?\n\n{cls._condaProblem(host, facts)} Miniforge is a current conda (about 500 MB, no administrator "
                    "password needed), used only to make the runs' environment; nothing else there changes. It goes in this folder:")
        return cls._askFolder(ask, question, cls.MINIFORGE_FOLDER)

    # =====================================================================
    @staticmethod
    def _askFolder(ask, question, folder):
        """Ask question, offering folder, which can be changed: ask a function (e.g. a window's, ask(question, folder), returning the
        folder or None; one taking only the question is asked yes or no, for folder), True (at the keyboard) or False (folder, without
        asking). Returns the folder chosen, or None if declined."""
        if callable(ask):
            try:
                answer = ask(question, folder)
            except TypeError:
                answer = ask(question)
            if answer is True: return folder
            return str(answer).strip() or None if isinstance(answer, str) else None
        if ask is False:
            pglMessages.print(f"{question} {folder}")
            return folder
        try:
            reply = input(f"{question}\nFolder [{folder}] (n: do not install): ").strip()
        except EOFError:
            return None
        if reply.lower() in ("n", "no"): return None
        return reply or folder

    # =====================================================================
    # This computer's commit
    # =====================================================================
    # when the uncommitted files were last warned about, by (commit, files); and the words that warning is told apart by (the database
    # viewer keeps it out of why a run did not start, which it never is, and puts it in the details of one that did)
    _uncommittedWarned = {}
    UNCOMMITTED_WARNING = "has PGL files that are not yet committed to the repository"
    # what that means for runs ({commit}: the commit they use)
    UNCOMMITTED_NOTE = ("Runs on other computers use the last commit ({commit}), so they do not have these changes. "
                        "If these are required to run the actions in this pipeline, you will need to commit and push the changes to the PGL GitHub repository.")

    @classmethod
    def _localCommit(cls, *, warn=False):
        """This checkout's latest commit (HEAD); with warn, warns about code with changes not committed (the run does not have them). None if PGL is not a git checkout here."""
        root = Path(__file__).resolve().parents[1]
        try:
            commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30, check=True).stdout.strip()
            status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"], capture_output=True, text=True, timeout=60, check=True).stdout
        except (OSError, subprocess.SubprocessError) as error:
            pglMessages.warning(f"Runs on another computer use this computer's latest commit of PGL, but PGL here ({root}) is not a git checkout that could be read: {error}")
            return None
        if warn:
            changed = [line[3:].strip().strip('"') for line in status.splitlines() if line[3:].strip().strip('"').endswith(cls.CODE_SUFFIXES)]
            listed = ", ".join(changed)
            # once for a setup and the verify it ends with (the same files and commit, within a few minutes)
            if changed and time.monotonic() - pglActionRunnerSSH._uncommittedWarned.get((commit, listed), -1e9) > 300:
                pglActionRunnerSSH._uncommittedWarned[(commit, listed)] = time.monotonic()
                # the files, comma separated, set apart by a blank line before and after
                pglMessages.warning(f"The computer you are working on ({socket.gethostname()}) {cls.UNCOMMITTED_WARNING}:\n\n{listed}\n\n" + cls.UNCOMMITTED_NOTE.format(commit=commit[:7]), level=1)
        return commit

    # =====================================================================
    @classmethod
    def _environmentStamp(cls, commit):
        """What the runs' environment is made from at commit: the git object of its definition (a change to it means another environment)."""
        if commit in pglActionRunnerSSH._environmentStamps: return pglActionRunnerSSH._environmentStamps[commit]
        root = Path(__file__).resolve().parents[1]
        try:
            stamp = subprocess.run(["git", "-C", str(root), "rev-parse", f"{commit}:{cls.ENVIRONMENT_DEFINITION}"], capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
        pglActionRunnerSSH._environmentStamps[commit] = stamp
        return stamp

    # =====================================================================
    @classmethod
    def _environmentProblem(cls, commit, facts):
        """Why the runs' environment there cannot run commit (with what to do), or None."""
        host = facts["host"]
        if not facts.get("env"):
            return (f"There is no environment on {host} yet for the environment definition of commit {commit[:7]} ({cls._runnerPath(facts, 'envs/' + cls._environmentName(commit))}). "
                    f"Make it from the runner's Setup (from Action Runner settings), or with {cls.__name__}.setup({host!r}).")
        return None

    # =====================================================================
    # The other computer
    # =====================================================================
    # shell definitions every remote script starts with
    _remotePrelude = 'runner="$HOME/' + REMOTE_HOME + '"\n'
    # Several people may use one login there (a shared account), so what runs use is never changed under them: each environment
    # definition has an environment of its own (envs/<its name>), made once and not updated; a run marks what it uses (inuse/<host>-<pid>:
    # "<commit> <environment>"), which clean-up leaves; and changes are made holding a lock (a directory: mkdir is atomic), which says who
    # holds it and is taken over once that process is gone (on another computer, e.g. another Sherlock login node: after a day).
    _lockShell = r'''
pgl_stale() {
    owner="$(cat "$1/owner" 2>/dev/null)"; pid="${owner%% *}"; rest="${owner#* }"; lockHost="${rest%% *}"
    if [ -z "$owner" ]; then [ -n "$(find "$1" -maxdepth 0 -mmin +2 2>/dev/null)" ]; return; fi
    if [ "$lockHost" = "$(hostname)" ]; then ! kill -0 "$pid" 2>/dev/null; return; fi
    [ -n "$(find "$1" -maxdepth 0 -mmin +1440 2>/dev/null)" ]
}
pgl_held() {
    echo "$$ $(hostname) $2" > "$1/owner"
    pgl_locks="$pgl_locks $1"
    trap 'for pgl_lock in $pgl_locks; do rm -rf "$pgl_lock"; done' EXIT INT TERM HUP
}
pgl_lock() {
    waited=0
    while ! mkdir "$1" 2>/dev/null; do
        if pgl_stale "$1"; then rm -rf "$1"; continue; fi
        if [ "$waited" -eq 0 ]; then echo "Waiting: $(cut -d' ' -f3- "$1/owner" 2>/dev/null || echo 'someone else is preparing runs here') …"; fi
        waited=$((waited + 5))
        if [ "$waited" -gt "${3:-7200}" ]; then echo "Gave up waiting after ${3:-7200} s: $(cut -d' ' -f3- "$1/owner" 2>/dev/null)"; exit 75; fi
        sleep 5
    done
    pgl_held "$1" "$2"
}
pgl_trylock() {
    mkdir "$1" 2>/dev/null || { pgl_stale "$1" && rm -rf "$1" && mkdir "$1" 2>/dev/null; } || return 1
    pgl_held "$1" "$2"
}
'''
    # The conda runs' environments are made with: the one Setup installed (Miniforge, in the folder chosen then, recorded in the runner
    # folder's conda file), else the first of those on the path and in the usual places that is 23.10 or newer (whose solver, libmamba,
    # makes the environment in minutes; older conda's can take hours), else the first found (conda: its path; pgl_conda fails if it is
    # older, or there is none).
    CONDA_MODERN = (23, 10)
    _condaShell = r"""
pgl_modern() { "$1" --version 2>/dev/null | head -1 | awk -v major=%d -v minor=%d '{split($2, v, "."); exit !((v[1] + 0 > major) || (v[1] + 0 == major && v[2] + 0 >= minor))}'; }
pgl_conda() {
    conda=""; pgl_old=""
    for candidate in "$(cat "$runner/conda" 2>/dev/null)" "$(command -v conda)" "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" /opt/homebrew/bin/conda /usr/local/bin/conda; do
        [ -n "$candidate" ] && [ -x "$candidate" ] || continue
        if pgl_modern "$candidate"; then conda="$candidate"; return 0; fi
        [ -n "$pgl_old" ] || pgl_old="$candidate"
    done
    conda="$pgl_old"
    return 1
}
""" % CONDA_MODERN

    # environments kept besides those in use or used in the last KEEP_DAYS: the newest KEEP_ENVIRONMENTS
    KEEP_ENVIRONMENTS = 2
    _environmentStamps = {}

    # =====================================================================
    @classmethod
    def _codePrelude(cls, commit, **options):
        """The shell definitions of a script that uses commit's checkout and environment: runner, the lock functions, envName and env
        (envs/<the environment definition's name>, see _environmentName), and pgl_python, which runs the environment's Python with the
        checkout in the current folder as PGL. options: verify()'s (pglActionRunnerSherlock: container, which its pgl_python runs in)."""
        return cls._remotePrelude + cls._lockShell + cls._condaShell + f'envName="{cls._environmentName(commit)}"\nenv="$runner/envs/$envName"\nmkdir -p "$runner/envs" "$runner/inuse"\n' + \
            'pgl_python() { PYTHONPATH="$PWD" PATH="$env/bin:$PATH" "$env/bin/python" "$@"; }\n'

    # =====================================================================
    @classmethod
    def _environmentName(cls, commit):
        """The name of the environment commit's runs use (envs/<name> there): its definition's git object, shortened."""
        return (cls._environmentStamp(commit) or "unversioned")[:12]

    # =====================================================================
    # A computer's system, for running in a container (Run in a container, in the runner settings)
    # =====================================================================
    # free space (GB) under which the folder containers and run data go in is short (a yellow warning) or too short (red): a container
    # with FreeSurfer is about 10 GB, and sessions' data come on top
    DISK_WARNING_GB, DISK_SEVERE_GB = 50, 15
    # free space (GB) on the system's disk (where /usr is) under which installing Apptainer (about 100 MB, and apt's own room) may fail
    SYSTEM_DISK_SEVERE_GB = 5
    # what a computer must be for runs there to run in a container: Linux, on the processors PGL's images are built for
    CONTAINER_SYSTEMS, CONTAINER_MACHINES = ("Linux",), ("x86_64", "amd64")
    # the system, as KEY=value lines: the folders asked about ($1, $2, ...) as their nearest existing folder's free space and whether
    # it can be written; each disk as mount|size|free|a folder there you can write ("" if none)
    _surveyScript = r"""
echo "system=$(uname -s)"; echo "machine=$(uname -m)"; echo "home=$HOME"; echo "user=$(id -un)"; echo "groups=$(id -Gn)"
echo "homeMount=$(df -P -k "$HOME" 2>/dev/null | awk 'NR == 2 {print $6}')"
if [ -r /etc/os-release ]; then . /etc/os-release; echo "distro=$PRETTY_NAME"; echo "distroID=$ID"; echo "distroLike=$ID_LIKE"; fi
command -v lscpu >/dev/null 2>&1 && echo "cpu=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -n 1)"
if [ "$(uname -s)" = Darwin ]; then
    echo "distro=macOS $(sw_vers -productVersion 2>/dev/null)"; echo "cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)"; echo "memory=$(sysctl -n hw.memsize 2>/dev/null)"
    system_profiler SPDisplaysDataType 2>/dev/null | sed -n 's/^ *Chipset Model: *//p' | sed 's/^/gpu=/'
fi
echo "cores=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)"
[ -r /proc/meminfo ] && echo "memory=$(awk '/^MemTotal/ {printf "%.0f", $2 * 1024}' /proc/meminfo)"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/gpu=/'
for name in apptainer singularity docker podman; do
    where="$(command -v "$name" 2>/dev/null)" && echo "runtime=$name|$where|$("$name" --version 2>/dev/null | head -n 1)"
done
sudo -n true 2>/dev/null && echo "sudoWithoutPassword=1"
for name in apt-get dnf yum zypper; do command -v "$name" >/dev/null 2>&1 && { echo "packager=$name"; break; }; done
df -P -k 2>/dev/null | awk 'NR > 1 && $1 ~ /^\// {print $6 "|" $2 * 1024 "|" $4 * 1024}' | while IFS='|' read -r mount size free; do
    case "$mount" in /boot*|/snap/*|/efi*|/dev|/private/*|/Volumes/Recovery|/tmp|/tmp/*|/var/tmp|/var/tmp/*|/run|/run/*) continue;; /System/Volumes/Data) ;; /System/Volumes/*) continue;; esac
    writable=""
    if [ -w "$mount" ]; then writable="$mount"; elif [ -d "$mount/$(id -un)" ] && [ -w "$mount/$(id -un)" ]; then writable="$mount/$(id -un)"; fi
    echo "disk=$mount|$size|$free|$writable"
done
# the home folder and the places a cluster gives (Sherlock and others: the group's home, Oak, scratch), which are network disks df
# does not list above: name|folder|size|free|writable|mount
for name in HOME GROUP_HOME OAK SCRATCH; do
    eval "dir=\${$name:-}"
    { [ -n "$dir" ] && [ -d "$dir" ]; } || continue
    w=0; [ -w "$dir" ] && w=1
    df -P -k "$dir" 2>/dev/null | awk -v n="$name" -v d="$dir" -v w="$w" 'NR == 2 {printf "place=%s|%s|%.0f|%.0f|%s|%s\n", n, d, $2 * 1024, $4 * 1024, w, $6}'
done
for folder in "$@"; do
    case "$folder" in "~"|"~/"*) path="$HOME${folder#\~}";; *) path="$folder";; esac
    existing="$path"; while [ ! -d "$existing" ]; do existing="$(dirname "$existing")"; done
    canWrite=0; [ -w "$existing" ] && canWrite=1
    echo "folder=$folder|$(df -P -k "$existing" | awk 'NR == 2 {print $4 * 1024}')|$canWrite"
done
""" + 'runner="$HOME/' + REMOTE_HOME + '"; [ -L "$runner" ] && echo "runFolder=$(readlink -f "$runner")"\n'
    # what surveys found, by computer (None: this one), for the Run folder dropdown
    _surveys = {}

    @classmethod
    def _systemSurvey(cls, host=None, folders=(), *, interactive=True):
        """What host (user@host; None: this computer) is, for running in a container: {"system", "machine" (uname), "distro",
        "distroID", "distroLike", "cpu", "cores", "memory" (bytes), "gpus" (names and memory), "runtimes" ({name: (where, version)}:
        apptainer, singularity, docker, podman), "home", "user", "groups", "canInstall" (in a group that may use sudo, or sudo without
        a password), "packager" (apt-get, dnf, yum or zypper), "disks" ([{mount, size, free, writable: a folder there you can write}]),
        "homeMount" (the disk the home folder is on), "folders" ({folder: (free bytes, writable)}: those asked about; ~ is the home folder),
        "runFolder" (where runs keep their files, _moveRunFolder: the folder ~/.pgl/runner points to, "" while it is in the home folder),
        "places" ({name: {path, size, free, writable, mount}}: the home folder and those a cluster gives, $GROUP_HOME, $OAK and $SCRATCH,
        whose disks are in "disks" too, with "place" naming them)}. Over SSH as a run's logins go (interactive: with the saved
        password if there is one). Raises OSError (or subprocess's) if it cannot be asked, with ssh's own words."""
        if host is None: result = subprocess.run(["/bin/sh", "-s", "--", *folders], input=cls._surveyScript, capture_output=True, text=True, timeout=60)
        else: result = cls._remote(host, cls._surveyScript, list(folders), timeout=60, interactive=interactive)
        if result.returncode != 0 and "system=" not in result.stdout: raise OSError((result.stderr or result.stdout).strip() or f"exit status {result.returncode}")
        survey = {"gpus": [], "runtimes": {}, "disks": [], "folders": {}, "places": {}}
        for line in result.stdout.splitlines():
            key, _, value = line.partition("=")
            if key == "gpu": survey["gpus"].append(value.strip())
            elif key == "runtime":
                name, where, version = (value.split("|") + ["", ""])[:3]
                survey["runtimes"][name] = (where, version.strip())
            elif key == "disk":
                mount, size, free, writable = (value.split("|") + ["", "", ""])[:4]
                survey["disks"].append({"mount": mount, "size": int(float(size or 0)), "free": int(float(free or 0)), "writable": writable})
            elif key == "place":
                name, where, size, free, writable, mount = (value.split("|") + [""] * 5)[:6]
                survey["places"][name] = {"path": where, "size": int(float(size or 0)), "free": int(float(free or 0)), "writable": writable == "1", "mount": mount}
            elif key == "folder":
                folder, free, writable = (value.split("|") + ["", ""])[:3]
                survey["folders"][folder] = (int(float(free or 0)), writable == "1")
            elif key in ("cores", "memory"): survey[key] = int(value) if value.strip().isdigit() else None
            elif key: survey[key] = value.strip()
        survey.setdefault("runFolder", "")
        # the places' disks (network disks, not listed above), so the free space of folders on them is known (_diskOf)
        for name, place in survey["places"].items():
            if place["mount"] and not any(disk["mount"] == place["mount"] for disk in survey["disks"]):
                survey["disks"].append({"mount": place["mount"], "size": place["size"], "free": place["free"], "writable": "", "place": name})
        survey["canInstall"] = bool(survey.get("sudoWithoutPassword")) or bool({"sudo", "admin", "wheel"} & set(survey.get("groups", "").split()))
        cls._surveys[host] = survey
        return survey

    # =====================================================================
    @classmethod
    def _shell(cls, host, script, arguments=(), *, timeout=None):
        """Run a shell script (/bin/sh) with arguments on host (user@host, over SSH as _remote does), or on this computer when host is None
        (for what works the same on both, e.g. moving the Run folder). Returns the subprocess.CompletedProcess (text)."""
        if host is not None: return cls._remote(host, script, list(arguments), timeout=timeout)
        return subprocess.run(["/bin/sh", "-s", "--", *arguments], input=script, capture_output=True, text=True, errors="replace", timeout=timeout or cls.SSH_TIMEOUT_SECONDS, check=False)

    # =====================================================================
    # how busy a computer is now, as KEY=value lines: CPU busy (% over a second), load averages, memory, each GPU, the busiest
    # processes (user|CPU %|memory %|command), who is logged in; Linux or macOS
    _loadScript = r"""
if [ "$(uname -s)" = Darwin ]; then
    echo "load=$(sysctl -n vm.loadavg | awk '{print $2, $3, $4}')"
    echo "cpuBusy=$(top -l 2 -n 0 -s 1 | awk '/CPU usage/ {u = $3; s = $5} END {gsub("%", "", u); gsub("%", "", s); printf "%.0f", u + s}')"
    echo "memoryTotal=$(sysctl -n hw.memsize)"
    vm_stat | awk -v size="$(pagesize)" '{sub(/[.]$/, "", $NF)} /Pages free/ {f = $NF} /Pages inactive/ {i = $NF} /Pages speculative/ {s = $NF} /Pages purgeable/ {p = $NF} END {printf "memoryAvailable=%.0f\n", (f + i + s + p) * size}'
    ps -Ao user=,pcpu=,pmem=,comm= -r | head -n 5 | awk '{c = $0; for (k = 1; k <= 3; k++) sub(/^ *[^ ]+ +/, "", c); n = split(c, a, "/"); print "process=" $1 "|" $2 "|" $3 "|" a[n]}'
else
    echo "load=$(cut -d ' ' -f 1-3 /proc/loadavg)"
    # (whole numbers printed in full; a bare > in awk's printf would write to a file)
    a="$(awk '/^cpu / {printf "%.0f %.0f\n", $2 + $3 + $4 + $5 + $6 + $7 + $8 + $9, $5 + $6}' /proc/stat)"; sleep 1
    b="$(awk '/^cpu / {printf "%.0f %.0f\n", $2 + $3 + $4 + $5 + $6 + $7 + $8 + $9, $5 + $6}' /proc/stat)"
    echo "$a $b" | awk '{t = $3 - $1; i = $4 - $2; busy = 0; if (t > 0) busy = 100 * (t - i) / t; printf "cpuBusy=%.0f\n", busy}'
    awk '/^MemTotal/ {t = $2} /^MemAvailable/ {a = $2} END {printf "memoryTotal=%.0f\nmemoryAvailable=%.0f\n", t * 1024, a * 1024}' /proc/meminfo
    top -b -n 2 -d 0.5 -w 200 2>/dev/null | awk '/^ *PID/ {frame++; next} frame == 2 && NF >= 12 && count < 5 {print "process=" $2 "|" $9 "|" $10 "|" $12; count++}'
fi
echo "cores=$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | sed 's/^/gpuLoad=/'
echo "users=$(who 2>/dev/null | awk '{print $1}' | sort -u | tr '\n' ' ')"
exit 0
"""

    @classmethod
    def _systemLoad(cls, host=None):
        """How busy host (user@host; None: this computer) is now: {"cpuBusy" (% over a second), "load" (1, 5, 15 minute averages),
        "cores", "memoryTotal", "memoryAvailable" (bytes), "gpus" ([(index, name, busy %, memory used, memory total (MiB))]),
        "processes" ([(user, CPU %, memory %, command)], busiest first), "users" (logged in)}. Raises OSError if it cannot be asked."""
        result = cls._shell(host, cls._loadScript, timeout=60)
        if "cpuBusy=" not in result.stdout: raise OSError((result.stderr or "").strip() or f"exit status {result.returncode}")
        load = {"gpus": [], "processes": []}
        for line in result.stdout.splitlines():
            key, _, value = line.partition("=")
            if key == "gpuLoad": load["gpus"].append(tuple(part.strip() for part in value.split(",")))
            elif key == "process": load["processes"].append(tuple(value.split("|", 3)))
            elif key in ("cpuBusy", "cores", "memoryTotal", "memoryAvailable"): load[key] = float(value) if re.fullmatch(r"[0-9.]+", value.strip()) else None
            elif key: load[key] = value.strip()
        return load

    # =====================================================================
    @classmethod
    def _loadReport(cls, survey, load, name):
        """What Check load shows for name (a computer): (summary, details, notices). details: the system (as _surveyText: system,
        processor, GPUs, memory), a blank line, how busy its CPU, memory and GPUs are, the busiest processes and who is logged in, then
        the free space where runs keep their files (the Run folder). notices: a busy CPU, little memory or a short disk, yellow or red."""
        size, notices = cls._bytesText, []
        system = [line for line in cls._surveyText(survey, name) if line.split(":")[0] in ("Computer", "System", "Processor", "GPUs", "Memory")]
        busy, cores = load.get("cpuBusy"), load.get("cores")
        lines = [f"CPU: {busy:.0f}% busy over the last second" + (f" (load {load['load']} over 1, 5 and 15 minutes, on {cores:.0f} cores)" if load.get("load") and cores else "")] if busy is not None else ["CPU: ?"]
        total, available = load.get("memoryTotal"), load.get("memoryAvailable")
        used = (total - available) / total * 100 if total and available is not None else None
        if used is not None: lines.append(f"Memory: {size(total - available)} in use of {size(total)} ({used:.0f}%; {size(available)} available)")
        for gpu in load["gpus"]:
            index, gpuName, gpuBusy, memoryUsed, memoryTotal = (tuple(gpu) + ("",) * 5)[:5]
            try: lines.append(f"GPU {index} ({gpuName}): {float(gpuBusy):.0f}% busy, {float(memoryUsed) / 1024:.1f} GB of {float(memoryTotal) / 1024:.0f} GB memory in use")
            except ValueError: lines.append(f"GPU {index} ({gpuName}): {gpuBusy}% busy")
        if load["processes"]:
            lines.append("Busiest now:")
            for process in load["processes"]:
                user, cpu, memory, command = (tuple(process) + ("",) * 4)[:4]
                if command: lines.append(f"  {command} ({user}): {cpu}% CPU, {memory}% memory")
        if load.get("users"): lines.append(f"Logged in: {', '.join(load['users'].split())}")
        folder = survey.get("runFolder") or f"~/{cls.REMOTE_HOME}"
        disk = cls._diskOf(survey, survey.get("runFolder", ""))
        space = [f"Run folder ({folder}): {size(disk['free'])} free of {size(disk['size'])} on {disk['mount']}"] if disk else []
        if busy is not None and busy >= 90: notices.append((f"Its CPU is {busy:.0f}% busy: runs there now will be slow.", "severe"))
        elif busy is not None and busy >= 60: notices.append((f"Its CPU is {busy:.0f}% busy: runs there now may be slow.", "warning"))
        if used is not None and used >= 90: notices.append((f"{used:.0f}% of its memory is in use ({size(available)} available): runs there now may fail for lack of memory.", "severe"))
        elif used is not None and used >= 75: notices.append((f"{used:.0f}% of its memory is in use ({size(available)} available).", "warning"))
        if disk:
            notice = cls._diskNotice(disk["free"], f"The Run folder ({folder})")
            if notice: notices.append(notice)
            if (notice is None or notice[1] != "severe") and disk["size"] and disk["free"] / disk["size"] < 0.1:
                notices.append((f"The Run folder's disk ({disk['mount']}) is {100 - disk['free'] / disk['size'] * 100:.0f}% full.", "severe"))
        summary = f"{name}: CPU {busy:.0f}% busy" if busy is not None else f"{name}"
        if used is not None: summary += f", memory {used:.0f}% in use"
        if disk: summary += f", {size(disk['free'])} free in the Run folder"
        return summary + ".", "\n".join(system + [""] + lines + ([""] + space if space else [])), notices

    # =====================================================================
    @staticmethod
    def _bytesText(size):
        """size (bytes) in words: e.g. 1.4 TB, 62 GB, 512 MB."""
        for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6)):
            if size >= scale: return f"{size / scale:.1f} {unit}" if size < 10 * scale else f"{size / scale:.0f} {unit}"
        return f"{size} bytes"

    # =====================================================================
    # a cluster's Run folder keeps only PGL's code and logs (about 1 GB; the cache and containers go elsewhere): too little room below these
    CLUSTER_DISK_WARNING_GB, CLUSTER_DISK_SEVERE_GB = 5, 2

    @classmethod
    def _diskNotice(cls, free, where, cluster=False):
        """A notice ((text, level), see pglDialogs.confirm) when free bytes in where are short for containers and run data, else None.
        cluster: for a cluster's Run folder, which keeps only PGL's code and logs."""
        gigabytes = free / 1e9
        if cluster:
            if gigabytes < cls.CLUSTER_DISK_SEVERE_GB: return f"{where} has only {cls._bytesText(free)} free: too little for PGL's code and runs' logs (about 1 GB). Choose another Run folder, or free space there.", "severe"
            if gigabytes < cls.CLUSTER_DISK_WARNING_GB: return f"{where} has only {cls._bytesText(free)} free: enough for PGL's code and runs' logs (about 1 GB) for now, but little room to spare. The group's home would be safer.", "warning"
            return None
        if gigabytes < cls.DISK_SEVERE_GB: return f"{where} has only {cls._bytesText(free)} free: too little for a container (about 10 GB with FreeSurfer) and sessions' data. Choose another Run folder, or free space there.", "severe"
        if gigabytes < cls.DISK_WARNING_GB: return f"{where} has {cls._bytesText(free)} free: enough for a container, but sessions' data may fill it. A Run folder on a larger disk would be safer.", "warning"
        return None

    # =====================================================================
    @staticmethod
    def _diskOf(survey, folder):
        """The disk ({mount, size, free, writable}) folder (a path there, ~ the home folder; "" the home folder) is on, as survey found
        them, or None."""
        home = survey.get("home", "")
        path = home if folder in ("", "~") else home + folder[1:] if folder.startswith("~/") else folder
        disks = [disk for disk in survey["disks"] if path == disk["mount"] or path.startswith(disk["mount"].rstrip("/") + "/")]
        best = max(disks, key=lambda disk: len(disk["mount"])) if disks else None
        # in the home folder: the disk df says it is on (macOS: /System/Volumes/Data, not /), unless one is mounted inside it
        homeDisk = next((disk for disk in survey["disks"] if disk["mount"] == survey.get("homeMount")), None)
        if home and homeDisk and (path == home or path.startswith(home.rstrip("/") + "/")) and (best is None or len(best["mount"]) <= len(home)): return homeDisk
        return best

    # =====================================================================
    @classmethod
    def _diskFree(cls, survey, folder):
        """The free bytes on the disk folder is on (see _diskOf), or None."""
        disk = cls._diskOf(survey, folder)
        return disk["free"] if disk else None

    # =====================================================================
    # the places a cluster gives that runs' files can go in (all its nodes see them, and they are not purged): name, what it is
    CLUSTER_PLACES = (("GROUP_HOME", "the group's home: shared with your group, never purged"), ("OAK", "Oak: your group's long-term storage"))

    @classmethod
    def _runFolderOptions(cls, survey, cluster=False):
        """Where runs there could keep their files, from survey: [(folder, label)], the home folder ("", ~/.pgl/runner) first, then a
        folder of the account's own (<disk>/<user>/pgl) on each other disk of 10 GB or more it can write in, then the folder in use
        now if it is none of those, each with its free space. cluster (a Slurm cluster's login node): instead of its disks (which its
        compute nodes may not see, e.g. /lscratch), <place>/<user>/pgl in each of CLUSTER_PLACES it has; never scratch, whose purge
        (Sherlock: files unchanged for 90 days) would break PGL's code."""
        size, user = cls._bytesText, survey.get("user", "")
        free = cls._diskFree(survey, "")
        options = [("", f"Home folder (~/{cls.REMOTE_HOME})" + (f": {size(free)} free" if free is not None else ""))]
        for name, what in (cls.CLUSTER_PLACES if cluster else ()):
            place = survey.get("places", {}).get(name)
            if place and place["writable"]:
                folder = f"{place['path'].rstrip('/')}/{user}/pgl"
                options.append((folder, f"{folder} ({what}): {size(place['free'])} free of {size(place['size'])}"))
        for disk in ([] if cluster else survey["disks"]):
            if disk["mount"] == survey.get("homeMount") or not disk["writable"] or disk["size"] < 10e9: continue
            # a folder of its own on a disk others share, e.g. /mnt/HDD/gru/pgl
            base = disk["writable"] if disk["writable"].rstrip("/").endswith("/" + user) else f"{disk['writable'].rstrip('/')}/{user}"
            options.append((f"{base}/pgl", f"{base}/pgl: {size(disk['free'])} free of {size(disk['size'])}"))
        current = survey.get("runFolder", "")
        if current and current not in (folder for folder, _ in options):
            free = cls._diskFree(survey, current)
            options.append((current, current + (f": {size(free)} free" if free is not None else "")))
        return options

    # =====================================================================
    # moves the runner folder (~/.pgl/runner) to $1 ("" back to the home folder), leaving ~/.pgl/runner a link to it, so every path
    # runs use (environments, whose own paths are written into them, the checkout, logs) stays the same; refused while a run runs
    _moveRunFolderScript = 'runner="$HOME/' + REMOTE_HOME + '"; new="$1"; link="$2"\n' + r"""
case "$new" in "~") new="";; "~/"*) new="$HOME/${new#\~/}";; esac
case "$link" in "~/"*) link="$HOME/${link#\~/}";; esac
# without trailing slashes (/mnt/HDD/x/ is /mnt/HDD/x)
while [ "${new%/}" != "$new" ] && [ "$new" != "/" ]; do new="${new%/}"; done
if [ -n "$link" ] && [ -e "$link" ] && [ ! -L "$link" ]; then echo "$link is there already (and is not a link): choose another place for the link, or none." >&2; exit 4; fi
if pgrep -u "$(id -u)" -f "pgl[.]pglActionRunner launch" >/dev/null 2>&1; then echo "A PGL run is running there now: choose the folder again once it ends." >&2; exit 3; fi
# (a cluster: runs are batch jobs, waiting or running on other nodes, which use these files)
if command -v squeue >/dev/null 2>&1 && squeue -h -u "$(id -un)" -o %j 2>/dev/null | grep -q '^pgl-'; then echo "You have PGL jobs in Slurm (waiting or running), which use these files: choose the folder again once they end (squeue -u $(id -un) lists them)." >&2; exit 3; fi
old=""; if [ -L "$runner" ]; then old="$(readlink -f "$runner")"; elif [ -d "$runner" ]; then old="$runner"; fi
move() { for f in "$1"/* "$1"/.[!.]* "$1"/..?*; do { [ -e "$f" ] || [ -L "$f" ]; } || continue; mv "$f" "$2"/ || return 1; done; }
# links in the home folder to the folder before (e.g. ~/data/pgl) point to the new one
relink() { [ -n "$old" ] && find "$HOME" -maxdepth 3 -type l 2>/dev/null | while read -r l; do [ "$l" != "$runner" ] && [ "$(readlink "$l")" = "$old" ] && ln -sfn "$1" "$l" && echo "$l points there now."; done; }
# inside the folder in use, not that folder itself (choosing it again keeps it, making the link if asked)
inside() { [ "$1" = "$old" ] && return 1; case "$1/" in "$old"/*) [ -n "$old" ] && { echo "$1 is inside the folder runs use now ($old): choose one outside it." >&2; return 0; };; esac; return 1; }
if [ -z "$new" ] || [ "$new" = "$runner" ]; then
    [ -L "$runner" ] || { echo "runFolder="; exit 0; }
    rm "$runner" && mkdir -p "$runner" || exit 4
    if [ -d "$old" ]; then echo "Moving what is in $old to $runner"; move "$old" "$runner" || exit 5; rmdir "$old" 2>/dev/null; fi
    relink "$runner"
    echo "runFolder="
    exit 0
fi
case "$new" in /*) ;; *) echo "$new is not a full path." >&2; exit 4;; esac
inside "$new" && exit 4
mkdir -p "$new" 2>/dev/null || { echo "$new could not be made: $(id -un) may not write in $(dirname "$new")." >&2; exit 4; }
new="$(cd "$new" && pwd -P)"
makeLink() { [ -z "$link" ] && return 0; mkdir -p "$(dirname "$link")" && ln -sfn "$new" "$link" && echo "$link points there too."; }
# already there (e.g. ~/data/pgl, a link to the folder in use)
[ "$new" = "$old" ] && { makeLink; echo "runFolder=$([ "$new" = "$runner" ] || echo "$new")"; exit 0; }
inside "$new" && exit 4
if [ -n "$(ls -A "$new" 2>/dev/null)" ] && [ ! -d "$new/pgl.git" ]; then echo "$new has other files in it: choose an empty folder (or a new one)." >&2; exit 4; fi
if [ -n "$old" ] && [ -d "$old" ]; then echo "Moving what is in $old to $new"; move "$old" "$new" || exit 5; [ "$old" != "$runner" ] && rmdir "$old" 2>/dev/null; fi
[ -L "$runner" ] && rm "$runner"; [ -d "$runner" ] && rmdir "$runner"
mkdir -p "$(dirname "$runner")" && ln -s "$new" "$runner" || exit 6
echo "Runs keep their files in $new ($runner points there)."
relink "$new"
makeLink || exit 7
echo "runFolder=$new"
"""

    @classmethod
    def _moveRunFolder(cls, host, folder, link=""):
        """Make runs on host (None: this computer) (user@host) keep their files in folder there ("" or ~: the home folder, ~/.pgl/runner itself), moving what is
        there now: ~/.pgl/runner becomes a link to it. link: also a link to it there for people to use (e.g. ~/data/pgl; "" none).
        Refused (a nonzero returncode, stderr says why) while a run runs there, for a folder that has other files in it, or a link
        where something else is. Its output ends with runFolder=<where they are> (its full path, links followed; "" the home folder),
        as _systemSurvey reads it. Returns the subprocess.CompletedProcess."""
        return cls._shell(host, cls._moveRunFolderScript, [folder, link], timeout=3600)

    # =====================================================================
    # what a path is there: a folder, a file or missing, whether it (or, missing, the nearest folder above it) can be written
    _folderStateScript = r"""p="$1"; case "$p" in "~") p="$HOME";; "~/"*) p="$HOME/${p#\~/}";; esac
echo "path=$p"; echo "user=$(id -un)"
if [ -e "$p" ]; then
    if [ -d "$p" ]; then echo "state=folder"; else echo "state=file"; fi
    [ -w "$p" ] && echo "writable=1"
else
    echo "state=missing"; e="$p"; while [ ! -d "$e" ]; do e="$(dirname "$e")"; done
    echo "nearest=$e"; [ -w "$e" ] && echo "writable=1"
fi
exit 0
"""

    @classmethod
    def _folderState(cls, host, path):
        """What path (~ the home folder) is on host (None: this computer): {"path" (~ expanded), "user", "state" ("folder", "file" or "missing"), "writable"
        (it, or, missing, "nearest": the nearest folder above it that exists, can be written)}. Raises OSError if it cannot be asked."""
        result = cls._shell(host, cls._folderStateScript, [path], timeout=30)
        if result.returncode != 0 or "state=" not in result.stdout: raise OSError((result.stderr or "").strip() or f"{path} could not be looked at")
        state = {"writable": False}
        for line in result.stdout.splitlines():
            key, _, value = line.partition("=")
            if key: state[key] = value == "1" if key == "writable" else value
        return state

    # =====================================================================
    @classmethod
    def _makeFolder(cls, host, path):
        """Make the folder path (~ the home folder) on host (None: this computer), and the folders above it as needed. Raises OSError, saying why, if it cannot."""
        script = 'p="$1"; case "$p" in "~") p="$HOME";; "~/"*) p="$HOME/${p#\\~/}";; esac\nmkdir -p "$p"'
        result = cls._shell(host, script, [path], timeout=30)
        if result.returncode != 0: raise OSError((result.stderr or "").strip().replace("mkdir: ", "") or f"{path} could not be made")

    # =====================================================================
    @classmethod
    def _listFolders(cls, host, path):
        """The names of the folders in path (~ the home folder) on host (None: this computer), sorted, hidden ones left out (for finding a folder there)."""
        script = 'p="$1"; case "$p" in "~") p="$HOME";; "~/"*) p="$HOME/${p#\\~/}";; esac\ncd "$p" || exit 1\nfor d in */; do [ -d "$d" ] && printf "%s\\n" "${d%/}"; done | head -n 2000'
        result = cls._shell(host, script, [path], timeout=30)
        if result.returncode != 0: raise OSError((result.stderr or "").strip() or f"{path} could not be read")
        return sorted((name for name in result.stdout.splitlines() if name and name != "*"), key=str.lower)

    # =====================================================================
    @classmethod
    def _surveyText(cls, survey, name):
        """What survey (_systemSurvey) found on name (a computer), as lines to show."""
        user, groups = survey.get("user", ""), set(survey.get("groups", "").split())

        def usable(runtime):
            # Docker works only for root and the docker group (which amounts to root there), so PGL does not use it
            if runtime == "docker" and user != "root" and "docker" not in groups: return f", which {user} may not use (not in the docker group)"
            return ", not used: PGL uses Apptainer" if runtime in ("docker", "podman") else ""
        runtimes = ", ".join(f"{runtime} ({version or where}){usable(runtime)}" for runtime, (where, version) in survey["runtimes"].items()) or "none"
        lines = [f"Computer: {name}", f"System: {survey.get('distro') or survey.get('system', '?')} ({survey.get('system', '?')}, {survey.get('machine', '?')})",
                 f"Processor: {survey.get('cpu') or '?'}" + (f", {survey['cores']} cores" if survey.get("cores") else ""),
                 f"GPUs: {'; '.join(survey['gpus']) or 'none found (no nvidia-smi)'}",
                 f"Memory: {cls._bytesText(survey['memory']) if survey.get('memory') else '?'}",
                 f"Container programs: {runtimes}",
                 f"Can install software: {'yes (' + survey.get('user', '') + ' may use sudo)' if survey['canInstall'] else 'no (' + survey.get('user', '') + ' may not use sudo)'}"]
        disks = [disk for disk in survey["disks"] if disk["size"] >= 10e9]
        if disks:
            lines.append("Disks:")
            lines += [f"  {disk['mount']}: {cls._bytesText(disk['free'])} free of {cls._bytesText(disk['size'])}"
                      + (f" (your home folder, {survey.get('home', '~')}, is here)" if disk["mount"] == survey.get("homeMount") else
                         f" (${disk['place']}, {survey['places'][disk['place']]['path']}, is here)" if disk.get("place") else "" if disk["writable"] else " (you cannot write there)") for disk in disks]
        return lines

    # =====================================================================
    @staticmethod
    def _apptainerCommands(survey):
        """The commands (each run with sudo) that install Apptainer on a computer of survey's kind, from its own packages, or None
        when PGL knows none for it (then: apptainer.org's installation guide)."""
        distro = f"{survey.get('distroID', '')} {survey.get('distroLike', '')}"
        packager = survey.get("packager")
        if packager == "apt-get" and "ubuntu" in distro:
            return ["apt-get update", "apt-get install -y software-properties-common", "add-apt-repository -y ppa:apptainer/ppa", "apt-get update", "apt-get install -y apptainer"]
        if packager in ("dnf", "yum") and "fedora" in survey.get("distroID", ""): return [f"{packager} install -y apptainer"]
        if packager in ("dnf", "yum"): return [f"{packager} install -y epel-release", f"{packager} install -y apptainer"]
        return None

    # =====================================================================
    # the line the install prints as it begins each command: PGL-STEP <i>/<n>: <command>
    INSTALL_STEP = re.compile(r"PGL-STEP (\d+)/(\d+): (.*)")

    @classmethod
    def _installApptainer(cls, host, password, commands, onLine=None):
        """Run commands (_apptainerCommands) with sudo on host (None: this computer), password given to sudo once (never saved or shown),
        one after another, each begun with a line PGL-STEP <i>/<n>: <command> (INSTALL_STEP). onLine(line): called with each line printed
        (theirs and sudo's) as it comes, so a window can show the install as it goes. Returns subprocess.CompletedProcess (stdout: all
        that was printed; stderr: ""), or, after 30 minutes, one with returncode -9 (stopped)."""
        steps = "".join(f"echo {shlex.quote(f'PGL-STEP {index}/{len(commands)}: sudo {command}')}; {command} || exit $?\n" for index, command in enumerate(commands, 1))
        steps = "export DEBIAN_FRONTEND=noninteractive\n" + steps
        if host is None: command, script = ["sudo", "-S", "-p", "", "/bin/sh", "-c", steps], password + "\n"
        else:
            # the password reaches sudo through a here-document, read by the shell itself (so no process's arguments show it)
            command, name = cls._sshCommand(host)
            command, script = command + [name, "/bin/sh -s"], f"sudo -S -p '' /bin/sh -c {shlex.quote(steps)} <<'PGL_SUDO_PASSWORD'\n{password}\nPGL_SUDO_PASSWORD\n"
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
        timer = threading.Timer(1800, process.kill)
        timer.start()
        lines = []
        try:
            process.stdin.write(script)
            process.stdin.close()
            script = None
            for line in process.stdout:
                lines.append(line)
                if onLine is not None: onLine(line.rstrip("\n").split("\r")[-1])
            process.wait()
        finally:
            timer.cancel()
        return cls._windowsChecked(host, subprocess.CompletedProcess(command, process.returncode, "".join(lines), ""))

    # =====================================================================
    @classmethod
    def _resolveHost(cls, host, settingsName, *, warn=True):
        """The computer to run on: host, else the database's SSH server (settings profile settingsName). None if neither (a warning says
        why, unless warn is False)."""
        if host: return host
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        profile = pglDatabase.getSettings(settingsName=settingsName)
        postgres = pglPostgres.fromSettings(settings=profile) if profile is not None else None
        if postgres is not None and postgres.connectionTransport == "ssh" and postgres.sshHost:
            return f"{postgres.sshUser}@{postgres.sshHost}" if postgres.sshUser else postgres.sshHost
        if warn: pglMessages.warning("Say which computer to run on (host=...): the database is not reached over SSH, so its server cannot be assumed.")
        return None

    # =====================================================================
    @staticmethod
    def _profileName(settingsName):
        """The settings profile's name (the default profile's if None): the other computer needs a profile of this name."""
        from .pglDatabase import pglDatabase
        profile = pglDatabase.getSettings(settingsName=settingsName)
        return profile.name if profile is not None else settingsName

    # =====================================================================
    @classmethod
    def _remote(cls, host, script, arguments=(), *, timeout=None, interactive=True, raw=False):
        """Run a shell script on host (/bin/sh, whatever the login shell), with arguments ($1, $2, ...), over a shared SSH connection
        (see _sshCommand). interactive False: never log in with a password (and Duo) for it, raising instead when that is needed
        (for checks made in the background, e.g. whether a run is alive). Returns the subprocess.CompletedProcess (text; bytes that
        are not UTF-8, e.g. a character cut in two by tail -c, read as \ufffd rather than failing the whole read). raw: its output
        exactly as written, carriage returns kept (as a log's progress bars write them), not made newlines."""
        command, name = cls._sshCommand(host, interactive=interactive)
        command += [name, "/bin/sh -s -- " + shlex.join(arguments)]
        if not raw: return cls._windowsChecked(host, subprocess.run(command, input=script, capture_output=True, text=True, errors="replace", timeout=timeout or cls.SSH_TIMEOUT_SECONDS, check=False))
        result = subprocess.run(command, input=script.encode(), capture_output=True, timeout=timeout or cls.SSH_TIMEOUT_SECONDS, check=False)
        return cls._windowsChecked(host, subprocess.CompletedProcess(result.args, result.returncode, result.stdout.decode("utf-8", errors="replace"), result.stderr.decode("utf-8", errors="replace")))

    # =====================================================================
    # what Windows' SSH server (its shell cmd or PowerShell) says when asked to run /bin/sh, which it does not have
    WINDOWS_SAYS = re.compile(r"is not recognized as (an internal or external command|the name of a cmdlet)|CommandNotFoundException", re.IGNORECASE)

    @classmethod
    def _windowsMessage(cls, host):
        """Why runs cannot run on host, a Windows computer: (headline, details)."""
        return (f"{host} runs Windows, and runs over SSH need a Linux or macOS computer.",
                "PGL runs its steps there as shell scripts (/bin/sh), which Windows does not have: its SSH server opens cmd or PowerShell. "
                "Choose a Linux or macOS computer, or, on that computer, make SSH logins open WSL's Linux shell (its DefaultShell set to "
                "C:\\Windows\\System32\\bash.exe), so runs there run in Linux.")

    @classmethod
    def _windowsChecked(cls, host, result):
        """result (a subprocess.CompletedProcess from host), with its error replaced by _windowsMessage when it failed because host runs
        Windows, so whatever reports it says so."""
        if result.returncode == 0 or not cls.WINDOWS_SAYS.search(f"{result.stderr}\n{result.stdout}"): return result
        headline, details = cls._windowsMessage(host)
        return subprocess.CompletedProcess(result.args, result.returncode, result.stdout, f"{headline}\n\n{details}")

    @classmethod
    def _isWindows(cls, host):
        """Whether host (user@host, logged in to) runs Windows, by asking it to run a shell script that does nothing."""
        result = cls._remote(host, "exit 0", timeout=30)
        return result.returncode != 0 and result.stderr.startswith(cls._windowsMessage(host)[0])

    # =====================================================================
    @classmethod
    def _sshCommand(cls, host, *, interactive=True):
        """ssh and its options to reach host, and the host name to give it: (command, name). A login with a password (saved in the
        keychain, see storePassword; always, for a kind of runner that needs one) goes through its shared connection (_passwordConnection);
        others (SSH keys) through the connection shared with the database's (pglPostgresTransport._sshMaster)."""
        from .pglPostgres import pglPostgresTransport
        ssh = shutil.which("ssh")
        if ssh is None: raise RuntimeError("OpenSSH (ssh) was not found on this computer.")
        user, _, name = host.rpartition("@")
        controlPath = cls._passwordConnection(host, interactive=interactive)
        if controlPath is not None: return [ssh, "-S", controlPath, "-o", "ControlMaster=no"] + (["-l", user] if user else []), name
        server = SimpleNamespace(sshHost=name, sshPort=22, sshUser=user, connectTimeoutSeconds=cls.SSH_TIMEOUT_SECONDS)
        master = pglPostgresTransport._sshMaster(ssh, server) if pglPostgresTransport._sshControlMasterSupported() else None
        return [ssh] + (["-S", master["controlPath"]] if master else ["-o", "BatchMode=yes", "-o", f"ConnectTimeout={cls.SSH_TIMEOUT_SECONDS}"]) + (["-l", user] if user else []), name

    # =====================================================================
    @classmethod
    def _gitSSHCommand(cls, host):
        """The ssh command git uses to send commits to host (GIT_SSH_COMMAND): through its password login's shared connection, else with keys."""
        controlPath = cls._passwordConnection(host)
        if controlPath is None: return "ssh -o BatchMode=yes"
        return shlex.join([shutil.which("ssh") or "ssh", "-S", controlPath, "-o", "ControlMaster=no"])

    # =====================================================================
    # Logging in with a password (and Duo)
    # =====================================================================
    @staticmethod
    def _login(host):
        """user@host for host (this computer's user name when it names none): who logs in, and how its password is found in the keychain."""
        import getpass
        user, _, name = host.rpartition("@")
        return f"{user or getpass.getuser()}@{name}"

    # =====================================================================
    @classmethod
    def _passwordStore(cls):
        """The keychain (the OS credential store pglPostgres uses), or None."""
        from .pglPostgres import _pglSSHLogin
        return _pglSSHLogin.store()

    # =====================================================================
    @classmethod
    def _hasPassword(cls, login):
        """Whether a password is saved in the keychain for login (user@host) (see _pglSSHLogin)."""
        from .pglPostgres import _pglSSHLogin
        return _pglSSHLogin.hasPassword(login)

    # =====================================================================
    @classmethod
    def _usesDuo(cls, host):
        """Whether logging in to host asks for Duo (a push to approve): every login of a kind of runner with DUO (Sherlock), and those
        noteDuo has been told of (a Slurm cluster whose settings tick Duo). It says to approve it, and waits longer for the login."""
        return cls.DUO or cls._login(host) in pglActionRunnerSSH._duoLogins

    # =====================================================================
    @staticmethod
    def noteDuo(host, duo=True):
        """Say whether logging in to host (user@host) asks for Duo (_usesDuo), as a Slurm cluster's settings do (Duo)."""
        login = pglActionRunnerSSH._login(host)
        if duo: pglActionRunnerSSH._duoLogins.add(login)
        else: pglActionRunnerSSH._duoLogins.discard(login)

    # =====================================================================
    @classmethod
    def storePassword(cls, host, password):
        """Log in to host (user@host) with password, and Duo if it asks (a push: approve it on your phone), and once that works save the
        password in the keychain for that login, where logins from runs started here (and the database, if its server is that
        computer) find it. The connection made stays open for 12 hours, shared by every program here. Raises (saving nothing) if
        the login fails. See _pglSSHLogin."""
        from .pglPostgres import _pglSSHLogin
        _pglSSHLogin.storePassword(cls._login(host), password, duo=cls._usesDuo(host))

    # =====================================================================
    @classmethod
    def _passwordConnection(cls, host, *, interactive=True):
        """The control socket of the shared SSH connection of host's login, made (with the saved password, and Duo) if it is not open
        and interactive; None if the login does not use a password (no password saved, and this kind of runner needs none). Raises if a
        connection is needed and cannot be made (or, not interactive, is not open). See _pglSSHLogin.connection."""
        from .pglPostgres import _pglSSHLogin
        return _pglSSHLogin.connection(cls._login(host), required=cls.PASSWORD_REQUIRED, duo=cls._usesDuo(host), interactive=interactive, where="the runner's settings (pgl.actionRunnerSettings())")

    # =====================================================================
    @classmethod
    def _remoteFacts(cls, host, commit, **options):
        """What the other computer has, in one SSH exchange: its system, desktop login, conda, git, compiler, free space, and
        the runner's repository, commit, checkout and environment. A dict (raises if it cannot be reached). options: verify()'s."""
        script = cls._codePrelude(commit, **options) + r'''
commit="$1"
echo "os=$(uname -s)"; echo "arch=$(uname -m)"; echo "user=$(id -un)"
if [ "$(uname -s)" = Darwin ]; then echo "macos=$(sw_vers -productVersion)"; echo "console=$(stat -f %Su /dev/console)"; fi
# conda: the one runs' environments are made with (pgl_conda), its version, and whether it is new enough (condaModern)
pgl_conda && echo condaModern=yes
echo "conda=$conda"; [ -n "$conda" ] && echo "condaVersion=$("$conda" --version 2>/dev/null | head -1 | awk '{print $2}')"
echo "git=$(command -v git)"
if command -v xcrun >/dev/null 2>&1; then xcrun --find clang >/dev/null 2>&1 && echo compiler=yes; elif command -v cc >/dev/null 2>&1; then echo compiler=yes; fi
# the Run folder: where ~/.pgl/runner points, when it was moved (pglActionRunnerSettings' Run folder), and the space there
[ -L "$runner" ] && echo "runFolder=$(readlink -f "$runner")"
space="$runner"; [ -d "$space" ] || space="$HOME"
echo "freeKB=$(df -Pk "$space/." | tail -1 | awk '{print $4}')"
[ -d "$runner/pgl.git" ] && echo repo=yes
[ -d "$runner/pgl.git" ] && git --git-dir="$runner/pgl.git" cat-file -e "$commit^{commit}" 2>/dev/null && echo commit=yes
[ -f "$runner/code/$commit/pgl/__init__.py" ] && echo checkout=yes
[ -x "$env/bin/python" ] && [ -f "$env/.pglEnvironment" ] && echo env=yes && echo "envStamp=$(cat "$env/.pglEnvironment")"
exit 0
'''
        result = cls._remote(host, script, [commit])
        if result.returncode != 0: raise RuntimeError((result.stderr or result.stdout).strip() or f"ssh exited with status {result.returncode}")
        facts = {"host": host}
        for line in result.stdout.splitlines():
            key, separator, value = line.partition("=")
            if separator: facts[key.strip()] = value.strip()
        return facts

    # =====================================================================
    @classmethod
    def _runnerPath(cls, facts, part=""):
        """Where runs' files (part: one of them, e.g. "code") are there, as messages name it: the Run folder ~/.pgl/runner points to, when it
        was moved (facts' runFolder, from _remoteFacts), else ~/.pgl/runner."""
        folder = facts.get("runFolder") or f"~/{cls.REMOTE_HOME}"
        return f"{folder}/{part}" if part else folder

    # =====================================================================
    @classmethod
    def _readyCommit(cls, host, commit, facts, *, rebuild=False):
        """Send commit to the other computer's runner repository (git push over SSH) if it does not have it, and make its checkout,
        building its native extensions on macOS; old checkouts are removed (see KEEP_CHECKOUTS). Returns None, or why not."""
        if not facts.get("git"): return f"{host} has no git. Install it there (macOS: xcode-select --install; Linux: the system's package manager)."
        if not facts.get("commit"):
            result = cls._remote(host, cls._remotePrelude + 'mkdir -p "$runner" && { [ -d "$runner/pgl.git" ] || git init -q --bare "$runner/pgl.git"; }')
            if result.returncode != 0: return f"The runner repository could not be made on {host}: {(result.stderr or result.stdout).strip()}"
            root = Path(__file__).resolve().parents[1]
            try:
                pushed = subprocess.run(["git", "-C", str(root), "push", "--quiet", cls._pushTarget(host), f"{commit}:refs/runs/{commit}"], capture_output=True, text=True, timeout=600,
                                        env=dict(os.environ, GIT_SSH_COMMAND=cls._gitSSHCommand(host)))
            except (OSError, subprocess.SubprocessError) as error:
                return f"Commit {commit[:7]} could not be sent to {host}: {error}"
            if pushed.returncode != 0: return f"Commit {commit[:7]} could not be sent to {host}: {(pushed.stderr or pushed.stdout).strip()}"
        script = cls._codePrelude(commit) + r'''
commit="$1"; rebuild="$2"; keep="$3"; days="$4"; keepEnvironments="$5"
code="$runner/code/$commit"
pgl_lock "$runner/.lock-code" "making the checkout of commit $(echo "$commit" | cut -c1-7) ($(date '+%Y-%m-%d %H:%M'))" 600
if [ ! -f "$code/pgl/__init__.py" ]; then
    mkdir -p "$runner/code"
    # a clone sharing the repository's objects (nothing copied), a git checkout so runs can record their commit; made aside, then
    # moved into place, so a stopped clone leaves no part made checkout. Not git worktree, which old git (Sherlock's 1.8) lacks
    rm -rf "$code".part.*
    git clone --quiet --shared --no-checkout "$runner/pgl.git" "$code.part.$$" || exit 4
    (cd "$code.part.$$" && git checkout --quiet --detach "$commit") || { rm -rf "$code.part.$$"; exit 4; }
    rm -rf "$code"
    mv "$code.part.$$" "$code" || exit 4
    rebuild=yes
fi
touch "$code"
# native extensions (macOS), built with the runs' environment once it exists; runs rarely need them, so a failure is reported, not fatal
if [ "$(uname -s)" = Darwin ] && [ "$rebuild" = yes ] && [ -x "$env/bin/python" ] && [ -f "$env/.pglEnvironment" ]; then
    (cd "$code" && PGL_BUILD_NATIVE=1 "$env/bin/python" setup.py --quiet build_ext --inplace > "$code/.nativeBuild.log" 2>&1) || echo "native=failed"
fi
# what runs use now, from their marks: a mark of a process gone (on this computer) is removed; one from another computer counts for 14 days
inuse=" "
for mark in "$runner/inuse"/*; do
    [ -f "$mark" ] || continue
    name="$(basename "$mark")"; markHost="${name%-*}"; markPid="${name##*-}"
    if [ "$markHost" = "$(hostname)" ] && ! kill -0 "$markPid" 2>/dev/null; then rm -f "$mark"; continue; fi
    if [ "$markHost" != "$(hostname)" ] && [ -n "$(find "$mark" -mtime +14)" ]; then rm -f "$mark"; continue; fi
    inuse="$inuse$(cat "$mark") "
done
# old checkouts: beyond the newest $keep, those not used in $days days, unless a run uses them
ls -1t "$runner/code" | tail -n +$((keep + 1)) | while read old; do
    case "$inuse" in *" $old "*) continue;; esac
    [ -n "$(find "$runner/code/$old" -maxdepth 0 -mtime +"$days")" ] && rm -rf "$runner/code/$old"
done
# the records of checkouts made as worktrees by earlier versions, where git has them
git --git-dir="$runner/pgl.git" worktree prune 2>/dev/null
# old environments: beyond the newest $keepEnvironments, those not used in $days days, unless a run uses them or one is being made
# (its lock is held); environments left part made (their making failed or was stopped) too
for old in $(ls -1t "$runner/envs" 2>/dev/null); do
    [ -d "$runner/envs/$old" ] || continue
    case "$inuse" in *" $old "*) continue;; esac
    (
        # a lock of its own, released as this subshell ends (not the code lock this script holds)
        pgl_locks=""
        pgl_trylock "$runner/envs/.lock-$old" "removing the old environment $old" || exit 0
        if [ ! -f "$runner/envs/$old/.pglEnvironment" ]; then rm -rf "$runner/envs/$old"; exit 0; fi
        newer="$(ls -1t "$runner/envs" | grep -v '^\.' | grep -n -x "$old" | cut -d: -f1)"
        [ "${newer:-0}" -gt "$keepEnvironments" ] && [ -n "$(find "$runner/envs/$old" -maxdepth 0 -mtime +"$days")" ] && rm -rf "$runner/envs/$old"
        exit 0
    )
done
exit 0
'''
        result = cls._remote(host, script, [commit, "yes" if rebuild else "no", str(cls.KEEP_CHECKOUTS), str(cls.KEEP_DAYS), str(cls.KEEP_ENVIRONMENTS)], timeout=900)
        if result.returncode != 0: return f"The checkout of commit {commit[:7]} could not be made on {host}: {(result.stderr or result.stdout).strip()}"
        if "native=failed" in result.stdout:
            pglMessages.warning(f"PGL's native extensions (macOS display and timing code) did not build in the checkout on {host} (see ~/{cls.REMOTE_HOME}/code/{commit}/.nativeBuild.log there). "
                                "Runs rarely need them; install Apple's command-line tools there (xcode-select --install) if one does.", level=1)
        return None

    # =====================================================================
    @classmethod
    def _pushTarget(cls, host):
        """Where commits are sent (git push): the runner repository on host, over SSH."""
        return f"{host}:{cls.REMOTE_HOME}/pgl.git"

    # =====================================================================
    @classmethod
    def _remoteCheck(cls, host, commit, settingsName, *, timeout=None, **options):
        """Check the database and tools on the other computer the way runs see them (python -m pgl.pglActionRunner check there:
        handed how to reach the database, as runs are, or, for a kind of runner that is not, in the desktop session on macOS),
        waiting for what it finds (a dict), or None if it did not answer in time. options: verify()'s."""
        token = f"{os.getpid()}-{int(time.time() * 1000)}"
        if cls.HANDS_CONNECTION:
            try:
                connection = cls._connectionFor(host, settingsName)
            except Exception as error:
                pglMessages.warning(f"The check could not start on {host}: {pglMessages.formatError(error)}")
                return None
            script = cls._codePrelude(commit, **options) + f'''
cd "$runner/code/$1" || exit 3
mkdir -p "$runner/checks"
connection={shlex.quote(connection)}
printf '%s\\n' "$connection" | pgl_python -m pgl.pglActionRunner check --connection - --out "$runner/checks/$3.json" > "$runner/checks/$3.log" 2>&1
status=$?
[ -f "$runner/checks/$3.json" ] && cat "$runner/checks/$3.json"
[ -f "$runner/checks/$3.json" ] || tail -c 3000 "$runner/checks/$3.log" >&2
rm -f "$runner/checks/$3.json" "$runner/checks/$3.log"
exit $status
'''
            try:
                result = cls._remote(host, script, [commit, "", token], timeout=timeout or cls.CHECK_SECONDS)
            except subprocess.TimeoutExpired:
                pglMessages.warning(f"The check on {host} did not finish in {timeout or cls.CHECK_SECONDS:.0f} s.")
                return None
            try:
                return json.loads(result.stdout)
            except ValueError:
                pglMessages.warning(f"The check on {host} failed: {(result.stderr or result.stdout).strip()[-2000:] or f'exit status {result.returncode}'}")
                return None
        script = cls._codePrelude(commit) + r'''
cd "$runner/code/$1" || exit 3
mkdir -p "$runner/checks"
PYTHONPATH="$PWD" PATH="$env/bin:$PATH" "$env/bin/python" -m pgl.pglActionRunner check --detach --settingsName "$2" --out "$runner/checks/$3.json"
'''
        result = cls._remote(host, script, [commit, settingsName or "", token], timeout=120)
        if result.returncode != 0:
            pglMessages.warning(f"The check could not start on {host}: {(result.stderr or result.stdout).strip()}")
            return None
        deadline = time.monotonic() + (timeout or cls.CHECK_SECONDS)
        reader = cls._remotePrelude + 'f="$runner/checks/$1.json"; if [ -f "$f" ]; then cat "$f"; rm -f "$f" "$runner/checks/$1.log"; fi'
        while time.monotonic() < deadline:
            time.sleep(3)
            try:
                answer = cls._remote(host, reader, [token])
            except Exception:
                continue
            if answer.returncode == 0 and answer.stdout.strip():
                try:
                    return json.loads(answer.stdout)
                except ValueError:
                    return None
        log = cls._remote(host, cls._remotePrelude + 'tail -c 3000 "$runner/checks/$1.log" 2>/dev/null', [token]).stdout.strip()
        pglMessages.warning(f"The check on {host} did not finish in {timeout or cls.CHECK_SECONDS:.0f} s." + (f" Its output so far:\n{log}" if log else
                            " On macOS it starts in the desktop session: is someone logged in there?"))
        return None

    # =====================================================================
    @classmethod
    def _remoteJob(cls, host, script, arguments, label, *, onOutput=None, onPoll=None, resume=None):
        """Run a long script on the other computer in a process of its own (it goes on if this connection drops), showing its output
        here as it goes (and giving each line to onOutput; onPoll is called each time it is asked after, and may raise to stop following
        it); returns its exit status (None if this stopped following it, e.g. Ctrl-C: it goes on there). In a Setup, the job is noted
        (_noteSetupJob, with resume: what to do once it ends), so the next Setup follows it if this one is killed while it goes on."""
        token = f"{os.getpid()}-{int(time.time() * 1000)}"
        delimiter = "PGL_JOB_SCRIPT_END"
        if delimiter in script: raise ValueError(f"A job script must not contain {delimiter}.")
        # the job's script is written there (a here-document), then run by a process of its own that records its exit status
        start = cls._remotePrelude + 'mkdir -p "$runner/jobs"; job="$runner/jobs/$1"; shift\n' + \
                f"cat > \"$job.sh\" <<'{delimiter}'\n{script}\n{delimiter}\n" + \
                'nohup /bin/sh -c \'/bin/sh "$0.sh" "$@" > "$0.log" 2>&1; echo $? > "$0.status"\' "$job" "$@" < /dev/null > /dev/null 2>&1 &\necho "started $!"\n'
        result = cls._remote(host, start, [token, *arguments], timeout=120)
        if "started" not in result.stdout:
            pglMessages.warning(f"{label} could not start on {host}: {(result.stderr or result.stdout).strip()}")
            return None
        pid = result.stdout.split("started", 1)[1].split()[0] if result.stdout.split("started", 1)[1].split() else ""
        cls._noteSetupJob({"kind": "ssh", "host": host, "token": token, "pid": pid, "label": label, **(resume or {})})
        pglMessages.print(f"{label} on {host} (its log: ~/{cls.REMOTE_HOME}/jobs/{token}.log there) …")
        return cls._followRemoteJob(host, token, pid, label, onOutput=onOutput, onPoll=onPoll)

    # =====================================================================
    @classmethod
    def _followRemoteJob(cls, host, token, pid, label, *, onOutput=None, onPoll=None):
        """Follow a job _remoteJob started (its log from the start, its process pid there), until it ends: see _remoteJob."""
        jobs = f"{cls.REMOTE_HOME}/jobs"
        # the log's last lines, shown again with a failure so why is right there
        import collections
        tail = collections.deque(maxlen=cls.FAILED_LOG_LINES)
        # whether its process is still there is asked before its exit status, which it records before it ends (so one that ended is
        # never taken for one that stopped without finishing)
        offset = 0
        reader = cls._remotePrelude + 'job="$runner/jobs/$1"; [ -n "$3" ] && kill -0 "$3" 2>/dev/null && echo RUNNING; echo "--pgl-state--"; cat "$job.status" 2>/dev/null; echo "--pgl--"; tail -c +"$2" "$job.log" 2>/dev/null; true'
        try:
            while True:
                time.sleep(5)
                if onPoll is not None: onPoll()
                try:
                    answer = cls._remote(host, reader, [token, str(offset + 1), pid or ""], timeout=60)
                except Exception:
                    continue  # the connection dropped: the job goes on there; ask again
                if answer.returncode != 0 or "--pgl--" not in answer.stdout: continue  # not answered: ask again
                head, _, output = answer.stdout.partition("--pgl--\n")
                state, _, status = head.partition("--pgl-state--\n")
                if output:
                    offset += len(output.encode("utf-8"))
                    for line in output.splitlines(): pglMessages.print(f"  {host}: {line.rstrip()}")
                    lines = [line.strip() for line in output.splitlines() if line.strip()]
                    tail.extend(line.split("\r")[-1].rstrip() for line in output.splitlines() if line.strip())
                    if lines and onOutput is not None: onOutput(lines[-1])
                if status.strip():
                    code = int(status.strip()) if status.strip().lstrip("-").isdigit() else 1
                    cls._noteSetupJob(None)
                    # a failure as a warning (red in a window), what happened on its own line
                    if code == 0: pglMessages.print(f"{label} on {host}: done.")
                    else: pglMessages.warning(f"{label} on {host} failed (exit status {code}).\n\n" + cls._logEnd(tail, f"~/{jobs}/{token}.log", host))
                    return code
                if pid and "RUNNING" not in state:
                    cls._noteSetupJob(None)
                    pglMessages.warning(f"{label} on {host} stopped without finishing (it was killed, or {host} restarted).\n\n" + cls._logEnd(tail, f"~/{jobs}/{token}.log", host))
                    return 1
        except KeyboardInterrupt:
            pglMessages.print(f"Stopped following it here; it goes on on {host} (log ~/{jobs}/{token}.log). Run setup() again once it has finished.")
            return None

    # =====================================================================
    # Setup's status file, in the process Setup runs in (pglActionRunnerSettings._runSetupProcess); None elsewhere
    _setupStatusPath = None

    @classmethod
    def _noteSetupJob(cls, note):
        """In a Setup's process, record the job on the other computer it now waits for (note: what _followNotedJob needs to follow it),
        or that it waits for none (None), in its status file, so the next Setup follows that job if this one dies while it goes on."""
        path = pglActionRunnerSSH._setupStatusPath
        if path is None: return
        status = pglActionRunnerSettings._readSetupStatus(path)
        status["remoteJob"] = note
        pglActionRunnerSettings._writeSetupStatus(path, status)

    # =====================================================================
    @classmethod
    def _followNotedJob(cls, note):
        """Follow a job the last Setup noted (_noteSetupJob) and was killed while it went on, until it ends, then do what was to follow it
        (note's rebuild: the checkout's native extensions, once the environment is made). Returns its exit status."""
        host, label = note.get("host"), note.get("label") or "A job"
        pglMessages.print(f"The last Setup stopped while {label[0].lower() + label[1:]} was going on on {host}: following it until it ends …")
        code = cls._followRemoteJob(host, note.get("token"), note.get("pid") or "", label)
        if code == 0 and note.get("rebuild"):
            commit = note["rebuild"]
            cls._readyCommit(host, commit, cls._remoteFacts(host, commit), rebuild=True)
        return code

    # =====================================================================
    # how many of a failed job's last log lines its warning shows again
    FAILED_LOG_LINES = 15

    @staticmethod
    def _logEnd(lines, log, host):
        """What a failed job's warning says after what happened: its log's last lines (lines), then where the whole log is (log, on host)."""
        lines = [line for line in lines if line.strip()]
        return ("Its log ends:\n" + "\n".join(f"    {line}" for line in lines) + "\n\n" if lines else "Its log is empty. ") + f"The whole log is {log} on {host}."

    # =====================================================================
    @classmethod
    def _environmentScript(cls, commit):
        """Make the environment for commit's environment definition (envs/<its name>), from the checkout of commit $1, recording definition
        $2 once it is made. Holding that environment's lock: someone else making it meanwhile is waited for, and their environment used.
        One left part made (its making failed or was stopped) is made afresh."""
        return cls._codePrelude(commit) + r'''
commit="$1"; stamp="$2"
pgl_lock "$runner/envs/.lock-$envName" "making the runs' environment $envName ($(date '+%Y-%m-%d %H:%M'))"
if [ -x "$env/bin/python" ] && [ -f "$env/.pglEnvironment" ]; then echo "The environment $envName is there (made meanwhile)."; exit 0; fi
rm -rf "$env"
if ! pgl_conda; then
    [ -n "$conda" ] || { echo "conda was not found: Setup installs Miniforge (asking first)."; exit 2; }
    echo "conda $("$conda" --version 2>/dev/null | head -1 | awk '{print $2}') ($conda) is older than 23.10: its solver can take hours on the runs' environment. Setup installs Miniforge (asking first)."
    exit 2
fi
base="$("$conda" info --base)" || exit 2
export CONDA_EXE="$conda"
cd "$runner/code/$commit" || exit 3
# -S: without the base environment's site-packages (install.py needs only Python's own modules), where a package of the same name
# as PGL's scripts folder (Anaconda's base has one) would be imported instead of it
"$base/bin/python" -S install.py --prefix "$env" --no-editable || exit $?
echo "$stamp" > "$env/.pglEnvironment"
'''

    # =====================================================================
    @classmethod
    def _miniforgeScript(cls):
        """Install Miniforge in folder $1 (~ for the home folder; no administrator password needed), unless one is there already, and
        record its conda as the one runs' environments are made with (the runner folder's conda file, see _condaShell)."""
        return cls._remotePrelude + r'''
case "$1" in "~") prefix="$HOME" ;; "~/"*) prefix="$HOME/${1#\~/}" ;; *) prefix="$1" ;; esac
if [ ! -x "$prefix/bin/conda" ]; then
    if [ -d "$prefix" ] && [ -n "$(ls -A "$prefix" 2>/dev/null)" ]; then echo "$prefix is not empty and has no conda in it: choose a new or empty folder."; exit 2; fi
    mkdir -p "$(dirname "$prefix")" || exit 2
    installer="Miniforge3-$(uname)-$(uname -m).sh"
    cd "${TMPDIR:-/tmp}" || exit 2
    echo "Downloading $installer …"
    curl -fsSL -o "$installer" "https://github.com/conda-forge/miniforge/releases/latest/download/$installer" || exit 2
    /bin/sh "$installer" -b -p "$prefix" || exit $?
    rm -f "$installer"
else
    echo "$prefix has conda already: using it."
fi
mkdir -p "$runner" && echo "$prefix/bin/conda" > "$runner/conda"
echo "Runs' environments there are made with $("$prefix/bin/conda" --version) ($prefix)."
'''

    # =====================================================================
    @classmethod
    def _toolScript(cls, commit):
        """Run Python code $2 (installing a tool) with commit's environment, from the checkout of commit $1, holding that environment's lock."""
        return cls._codePrelude(commit) + r'''
pgl_lock "$runner/envs/.lock-$envName" "installing a tool into the runs' environment $envName ($(date '+%Y-%m-%d %H:%M'))"
pgl_conda
export CONDA_EXE="$conda"
cd "$runner/code/$1" || exit 3
PYTHONPATH="$PWD" PATH="$env/bin:$PATH" "$env/bin/python" -c "$2"
'''

    # =====================================================================
    @classmethod
    def _toolInstaller(cls, toolName, facts):
        """How setup() can install a missing tool there without anyone at that computer: (what it does, Python code), or None."""
        prefix = cls._runnerPath(facts, "envs/…")
        confirmed = "import builtins; builtins.input = lambda prompt='': (print(prompt + 'y'), 'y')[1]; "
        if toolName == "dcm2niix": return (f"Install it from conda-forge into the runs' environment ({prefix})", confirmed + "from pgl.pglExternalTools import pglDcm2niix; pglDcm2niix().install()")
        if toolName == "glmsingle": return (f"Install it (from its GitHub repository) into the runs' environment ({prefix})", confirmed + "from pgl.pglExternalTools import pglGLMsingle; pglGLMsingle().install()")
        if toolName == "remodnav": return (f"Install it with pip into the runs' environment ({prefix})", confirmed + "from pgl.pglExternalTools import pglREMoDNaV; pglREMoDNaV().install()")
        if toolName == "afni":
            return (f"Install AFNI from conda-forge into the runs' environment ({prefix}; its command-line programs, without the reboot its own installer asks for, "
                    "though conda-forge's version can lag AFNI's releases)",
                    "import subprocess, sys, os; sys.exit(subprocess.call([os.environ['CONDA_EXE'], 'install', '--yes', '--prefix', sys.prefix, '-c', 'conda-forge', 'afni']))")
        if toolName == "matlab": return ("Install the MATLAB Engine for Python from the MATLAB there into the runs' environment", confirmed + "from pgl.pglExternalTools import pglMATLAB; pglMATLAB().install()")
        return None

    # =====================================================================
    @staticmethod
    def _toolAdvice(toolName, facts):
        """What to do about a missing tool setup() cannot install."""
        if toolName == "matlab": return "MATLAB itself must be installed there (with its license); then run setup() again for the MATLAB Engine."
        return "Install it there, then run verify() again."

    # =====================================================================
    @staticmethod
    def _confirm(ask, question):
        """Ask before a change (ask False: yes; a function: ask(question), e.g. a window's yes or no)."""
        if callable(ask): return bool(ask(question))
        if not ask:
            pglMessages.print(f"{question} yes")
            return True
        try:
            return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            return False

    # =====================================================================
    # External tools there (pglActionRunnerSettings.toolReports, verifyTool, installTool and configureTool)
    # =====================================================================
    @classmethod
    def _toolTarget(cls, host, settingsName, **options):
        """(host, commit, facts) when the other computer has this computer's latest commit and its runs' environment, where its external
        tools are checked, configured and installed; raises ValueError saying what to do otherwise. options: verify()'s."""
        host = cls._resolveHost(host, settingsName)
        if host is None: raise ValueError("Say which computer the runner runs on (Computer, in Action runners).")
        commit = cls._localCommit()
        if commit is None: raise ValueError("PGL here is not a git checkout, so the code the tools are checked with cannot be sent there.")
        facts = cls._remoteFacts(host, commit, **options)
        if not (facts.get("checkout") and facts.get("env")):
            raise ValueError(f"{host} does not have this computer's commit {commit[:7]} and its runs' environment yet: Setup (in Action runners) makes them.")
        return host, commit, facts

    # =====================================================================
    @classmethod
    def _toolPython(cls, host, commit, code, *, timeout=600, **options):
        """Run Python code on the other computer with commit's checkout and runs' environment (options: verify()'s). Returns (exit status, what it printed)."""
        script = cls._codePrelude(commit, **options) + 'cd "$runner/code/$1" || exit 3\npgl_python -c "$2"\n'
        result = cls._remote(host, script, [commit, code], timeout=timeout)
        return result.returncode, (result.stdout or "") + (result.stderr or "")

    # =====================================================================
    @classmethod
    def _toolJSON(cls, host, commit, code, **options):
        """The value Python code prints there as a line "PGLJSON <json>" (see _toolPython); raises RuntimeError if it prints none."""
        status, output = cls._toolPython(host, commit, code, timeout=120, **options)
        for line in output.splitlines():
            if line.startswith("PGLJSON "): return json.loads(line[len("PGLJSON "):])
        raise RuntimeError(output.strip()[-1500:] or f"exit status {status}")

    # =====================================================================
    @classmethod
    def _shellChecks(cls, host, commit, facts, **options):
        """verify()'s checks from the facts read over SSH: (ok True/False/None (not checked), what, found, what to do). options: verify()'s."""
        system = f"macOS {facts.get('macos')}" if facts.get("os") == "Darwin" else facts.get("os", "?")
        checks = [(True, "SSH", f"{system} ({facts.get('arch')}), user {facts.get('user')}", None)]
        # runs handed how to reach the database need no desktop session (the keychain); others start there on macOS
        if facts.get("os") == "Darwin" and not cls.HANDS_CONNECTION:
            console = facts.get("console")
            loggedIn = console == facts.get("user")
            checks.append((loggedIn, "Desktop login", f"{console} is logged in at the screen (runs start there, where they can read the database password from the keychain)" if loggedIn else
                           f"{facts.get('user')} is not logged in at the screen ({console or 'nobody'} is)", None if loggedIn else f"Log in as {facts.get('user')} at {host}'s screen (runs start in that desktop session)."))
        sent = bool(facts.get("commit") and facts.get("checkout"))
        checks.append((sent, "Runner checkout", f"commit {commit[:7]} in {cls._runnerPath(facts, 'code')}" if sent else f"commit {commit[:7]} is not there yet", None if sent else "setup() (or starting a run) sends it."))
        checks += cls._environmentChecks(host, commit, facts, **options)
        if facts.get("os") == "Darwin" and not facts.get("compiler"):
            checks.append((None, "Compiler", "Apple's command-line tools are not installed (PGL's native extensions will not build; runs rarely need them)", "xcode-select --install there"))
        return checks

    # =====================================================================
    @classmethod
    def _environmentChecks(cls, host, commit, facts, **options):
        """verify()'s checks of what runs run with there: conda, the runs' environment, and the space for it and the cache."""
        # conda: needed (23.10 or newer) only to make the runs' environment, so not a failure once that is made
        modern, made = bool(facts.get("condaModern")), bool(facts.get("env"))
        if modern: checks = [(True, "Conda", f"{facts['conda']} ({facts.get('condaVersion') or 'version unknown'})", None)]
        else: checks = [(None if made else False, "Conda", cls._condaProblem(host, facts).rstrip("."), "Setup installs Miniforge (asking first), to make the next environment with.")]
        where = cls._runnerPath(facts, "envs/" + cls._environmentName(commit))
        if facts.get("env"): checks.append((True, "Runner environment", f"{where} (for commit {commit[:7]}'s environment definition)", None))
        elif cls.AUTO_ENVIRONMENT: checks.append((None, "Runner environment", f"not made yet ({where}, for commit {commit[:7]}'s environment definition)", "The first run makes it (10-30 minutes, shown in its box), or Setup does now."))
        else: checks.append((False, "Runner environment", f"not made ({where}, for commit {commit[:7]}'s environment definition)", "setup() makes it."))
        free = int(facts.get("freeKB") or 0) / 1e6
        checks.append((free > 20 or None, "Disk", f"{free:.0f} GB free in {cls._runnerPath(facts)}", None if free > 20 else "Little space for the cache and environment: choose a Run folder on a larger disk (in the runner's settings)."))
        return checks

    # =====================================================================
    @classmethod
    def _uncheckedReason(cls, facts):
        """Why verify() could not check the database and tools there (they are checked with what runs run in, from PGL's checkout): what
        runs run in is not there yet, the checkout is not, the checks above did not pass, or the check did not answer in time."""
        if not facts.get("checkout"): return "PGL's checkout of this commit is not there yet"
        if not facts.get("env"): return cls._missingEnvironmentWords(facts)
        return "fix what is marked ✗ above first, or the check there did not answer in time"

    # =====================================================================
    @classmethod
    def _missingEnvironmentWords(cls, facts):
        """What is missing when what runs run in is not there (pglActionRunnerSlurm: its container)."""
        return "the runs' environment is not made yet"

    # =====================================================================
    @classmethod
    def _foundChecks(cls, host, settingsName, facts, found):
        """verify()'s checks from what the check there found (database, tools); when it found nothing, why (_uncheckedReason)."""
        if found is None: return [(None, "Database and tools", f"not checked: {cls._uncheckedReason(facts)}", None)]
        checks = []
        database = found.get("database", {})
        where = (" (local: this is the database's server)" if database.get("local") else " (over the network)") if database.get("ok") else ""
        detail = database.get("detail") or ""
        if database.get("ok"): advice = None
        elif re.search(r"pending migration|schema is not up to date|migrations are incompatible", detail, re.IGNORECASE):
            # reached, but the runner's commit and the database's schema differ: one of them is behind the other
            advice = ("Apply the database's pending migrations (Update schema in the database viewer)" if "not up to date" in detail.lower() else
                      "Commit the PGL with the database's migrations here and run setup() again, so the runner's checkout has them")
        elif re.search(r"Permission denied reading PostgreSQL configuration: (ssh|sftp)://", detail):
            # the database's files are on its server, read over SSH: from there, as this computer's user, with nothing typed
            from urllib.parse import urlsplit
            server = urlsplit(re.search(r"(ssh|sftp)://\S+", detail).group(0)).hostname or "the database's server"
            advice = (f"Runs on {host} read the database's files on {server} over SSH, logging in there by themselves (no password or Duo to answer): "
                      f"that needs an SSH key on {host} that {server} accepts (its public key in ~/.ssh/authorized_keys on {server}).")
        elif re.search(r"SSH tunnel failed|SSH exited", detail):
            # the database's files were read, but the tunnel to its PostgreSQL server was not made
            advice = f"Runs on {host} could not open the SSH tunnel to the database's server: the message says why."
        elif cls.HANDS_CONNECTION:
            advice = (f"Runs on {host} reach the database with this computer's settings {settingsName!r} and the database password saved here: check that "
                      f"this computer reaches it (pglDatabase.status(settingsName={settingsName!r})), with the password stored (database settings: password, Store in keychain).")
        else: advice = f"Make a settings profile named {settingsName!r} on {host} (pglDatabase settings there) that reaches the database, with its password saved in that computer's keychain."
        # the first line, and the cause on the next when the first only says the check failed (e.g. "... Migration status is unknown.")
        lines = [line.strip() for line in detail.splitlines() if line.strip()]
        shown = (lines[0] + (f" {lines[1]}" if len(lines) > 1 and "is unknown" in lines[0] else "")) if lines else "not checked"
        checks.append((bool(database.get("ok")), f"Database (profile {settingsName!r})", shown + where, advice))
        if found.get("toolsProblem"): checks.append((False, "External tools", found["toolsProblem"], None))
        for tool in found.get("tools", []):
            name = tool["label"] + (f" ({tool['installation']})" if tool.get("installation") not in (None, "default") else "")
            detail = " ".join(str(part) for part in (tool.get("status"), tool.get("version"), f"at {tool['location']}" if tool.get("location") else None) if part) if tool.get("available") else (tool.get("diagnostic") or tool.get("status") or "not available")
            # one line: a first line ending in ':' (e.g. "Checked:") with what it lists after it
            lines = [line.strip() for line in str(detail).splitlines() if line.strip()] or ["not available"]
            detail = f"{lines[0]} {', '.join(lines[1:4])}" if lines[0].endswith(":") and len(lines) > 1 else lines[0]
            # a tool PGL does not run on this kind of computer (e.g. FastSurfer, Apple-silicon Macs only) is not counted, nor fixed
            unsupported = not tool.get("available") and tool.get("status") == "Not supported"
            fix = None if tool.get("available") or unsupported else ("setup() can install it." if cls._toolInstaller(tool["toolName"], facts) else cls._toolAdvice(tool["toolName"], facts))
            # only a tool's default installation counts toward being ready
            ok = None if unsupported else bool(tool.get("available")) if tool.get("isDefault") else (True if tool.get("available") else None)
            checks.append((ok, name, detail, fix))
        checks.append((True, "PGL there", f"{found.get('pglVersion')}, Python {found.get('python')}", None))
        return checks

    # =====================================================================
    @staticmethod
    def _printCheck(ok, what, found, fix):
        mark = {True: "✓", False: "✗", None: "–"}[ok]
        pglMessages.print(f"  {mark} {what}: {found}" + (f"  → {fix}" if fix and ok is not True else ""))


###########################################################################
# Runs in a container on another computer: what the Slurm runners and the SSH container runner share
###########################################################################
class pglActionRunnerContainer(pglActionRunnerSSH):
    """What the runners whose runs run in a container (Apptainer) on another computer share (pglActionRunnerSlurm and Sherlock: as Slurm
    batch jobs; pglActionRunnerSSHContainer: started over SSH): the containers (containers(), container/containers.json), their images
    (built and published by GitHub, .github/workflows/runnerImages.yml; setup() downloads the one chosen, _pullImage), Python in them
    (_containerShell), the checks of Apptainer, the container and its tools (verify()), tools coming only with the container (nothing is
    installed there), FreeSurfer's license, and removing images no container uses now. As with pglActionRunnerSSH, runs use this
    computer's latest commit of PGL, sent there and checked out under ~/.pgl/runner, which the container's Python runs."""
    # (not a kind of runner of its own: those are its subclasses)
    RUNNER = ""
    # the container is downloaded with Setup, not by the first run; tools come with it
    AUTO_ENVIRONMENT = False
    INSTALLS_TOOLS = False
    # the containers runs run in (Container, in the runner's settings) are listed in CONTAINERS_FILE (containers()), each with its image
    # (container/Dockerfile, named by scripts/makeEnvironments.py's runnerImages()) and the external tools it has besides those of PGL's
    # environment, which every container has (ENVIRONMENT_TOOLS); tools a container lacks are not checked as needed. A run whose steps
    # run a tool its container lacks (pglAction.EXTERNAL_TOOLS) does not start (_toolProblem)
    CONTAINERS_FILE = "container/containers.json"
    ENVIRONMENT_TOOLS = ("dcm2niix", "glmsingle", "remodnav")
    # those of images built before CONTAINERS_FILE (named by scripts/makeEnvironments.py's runnerImages() as they were then)
    LEGACY_ENVIRONMENT_TOOLS = ("dcm2niix", "glmsingle")
    DEFAULT_CONTAINER = "PGL"
    # where the images are published (.github/workflows/runnerImages.yml): each as a Docker image (<tag>) and as the Apptainer image
    # made from it (<tag> + SIF_TAG_SUFFIX, an ORAS artifact), which Setup downloads (made on a cluster, they need mksquashfs, which crashes on Sherlock).
    # The workflow publishes to the registry of the GitHub account the repository is in, so a fork builds into its own: images are
    # downloaded from the registry of this checkout's GitHub remote, else (and for images it has not built) PGL's own (registries())
    IMAGE_REGISTRY = "ghcr.io/justingardner"
    SIF_TAG_SUFFIX = "-sif"
    container = Unicode(DEFAULT_CONTAINER, help="The container the run runs in, as containers() names them: PGL (with AFNI), PGL with FreeSurfer, or one made with Make container")
    # registries(), once worked out; the registry each image was found in, by (name, tag) (see _imageRegistry)
    _registries = None
    # the GitHub repository (owner/name) this checkout's remote is, once worked out ("" when it is not on GitHub; see _githubRepository)
    _repository = None
    # the workflow that builds the images (in the repository's Actions), and how many of its latest runs _imageBuild looks through
    IMAGE_WORKFLOW = "runnerImages.yml"
    BUILD_RUNS = 20
    _imageRegistries = {}
    # the tools of each container's image, by commit (see _imageTools)
    _imageToolsByCommit = {}
    # images no container uses now are removed by Setup unless a run is using them (_removeUnusedImages): each run marks its image in
    # use from when it is started (a Slurm job: submitted) until it ends (a file in <images>/.using), and a mark older than USING_DAYS
    # (a run killed before it could remove it) no longer counts
    USING_DAYS = 10
    # the cluster's name in what runs say ("": its login node's host name; for runs started over SSH, the computer's)
    CLUSTER = ""
    # what to do when Apptainer is not there
    APPTAINER_ADVICE = "Ask the computer's administrators to install Apptainer (or Singularity), or tick Run in a container in the runner's settings, which offers to install it."
    # image tags by commit (see _image)
    _imageTags = {}

    # =====================================================================
    @classmethod
    def _clusterName(cls, host=None):
        """The cluster's name in what runs say: CLUSTER (Sherlock), else its login node's host name (host's), else "the cluster"."""
        return cls.CLUSTER or (str(host).rpartition("@")[2] if host else "") or "the cluster"

    # =====================================================================
    def _runOptions(self):
        return {"container": self.container}

    # =====================================================================
    def _toolsThere(self):
        """The tools of the container the run runs in, as its image for the run's commit was built (_imageTools)."""
        tools = self._imageTools(self._commit, self.container) if self._commit else self.containerTools(self.container)
        return tools, f"The action runner {self.runnerName or self.PLACE_NAME!r} runs pipelines on {self._clusterName(self.host)} in the container {self.container!r}"

    # =====================================================================
    def _missingToolsAdvice(self, needed, missing):
        """Where to go: Action runners, to set up an action runner whose container has the tools the run needs that not every container
        has (naming those that do), or, for a tool no container can have (one container/Dockerfile cannot install: MATLAB, which is
        licensed), one that runs on another computer."""
        where = "In Action runners (in the database viewer, or pgl.actionRunnerSettings())"
        try: installable = set(self._environmentDefinition().RUNNER_TOOLS) | set(self.ENVIRONMENT_TOOLS)
        except Exception: installable = None
        impossible = [tool for tool in missing if installable is not None and tool not in installable]
        if impossible:
            licensed = " (MATLAB is licensed)" if "matlab" in impossible else ""
            return f" {self._joinWords(self._toolLabels(impossible))} cannot be put in a PGL container{licensed}. {where}, choose or set up an action runner on another computer, such as this one."
        wanted = [tool for tool in needed if tool not in self.ENVIRONMENT_TOOLS]
        having = [name for name, entry in self.containers().items() if set(needed) <= set(entry["tools"])]
        named = f" ({self._joinWords(repr(name) for name in having)} {'does' if len(having) == 1 else 'do'})" if having else ""
        return f" {where}, set up an action runner whose container has {self._joinWords(self._toolLabels(wanted))}{named}."

    # =====================================================================
    # The containers
    # =====================================================================
    # Python in the container (image: its file), with the checkout in the current folder as PGL. Apptainer is found on the path, else
    # Singularity, else loaded as an environment module (module load apptainer, or singularity). The cluster's environment is left out
    # (--cleanenv: its modules' variables would reach the container's programs) but for what runs use, given with APPTAINERENV_; the
    # home folder is there (Apptainer binds it), and scratch, the group's home, Oak and the job's local scratch are bound in.
    # pgl_exec_python replaces the shell (a batch job's: Slurm's signals then reach the run).
    _containerShell = r'''
apptainer="$(command -v apptainer || command -v singularity)"
if [ -z "$apptainer" ] && command -v module >/dev/null 2>&1; then
    module load apptainer >/dev/null 2>&1 || module load singularity >/dev/null 2>&1
    apptainer="$(command -v apptainer || command -v singularity)"
fi
pgl_container() {
    [ -n "$apptainer" ] || { echo "Apptainer was not found on $(hostname) (runs there run in a container): neither apptainer nor singularity is on the path, nor loaded with module load." >&2; exit 2; }
    [ -f "$image" ] || { echo "The container $image is not there: run Setup (in the runner's settings)." >&2; exit 6; }
    APPTAINER_BIND=""
    # (the Run folder too, where ~/.pgl/runner points when it was moved: the home folder is bound, but not what a link in it points to)
    runFolder=""; [ -L "${runner:-}" ] && runFolder="$(readlink -f "$runner")"
    for dir in "$SCRATCH" "$GROUP_HOME" "$OAK" "$L_SCRATCH_JOB" "$runFolder"; do
        [ -n "$dir" ] && [ -d "$dir" ] && APPTAINER_BIND="$APPTAINER_BIND${APPTAINER_BIND:+,}$dir"
    done
    export APPTAINER_BIND APPTAINERENV_PYTHONPATH="$PWD" APPTAINERENV_PYTHONUNBUFFERED=1 APPTAINERENV_PGL_RUNNER_CACHE_DIR="${SCRATCH:+$SCRATCH/pgl/cache}"
    [ -n "$SCRATCH" ] || APPTAINERENV_PGL_RUNNER_CACHE_DIR="$runner/cache"
    for name in SCRATCH GROUP_HOME OAK L_SCRATCH_JOB SLURM_JOB_ID SLURM_CPUS_PER_TASK SLURM_MEM_PER_NODE SLURMD_NODENAME SLURM_JOB_PARTITION SLURM_GPUS_ON_NODE SLURM_JOB_GPUS \
            CUDA_VISIBLE_DEVICES PGL_NODE_FEATURES PGL_GPUS PGL_RUNNER_INUSE PGL_RUNNER_COMMIT PGL_RUNNER_ENVIRONMENT PGL_RUNNER_IMAGE_MARK; do
        eval "value=\${$name:-}"
        [ -n "$value" ] && export "APPTAINERENV_$name=$value"
    done
    [ -n "$L_SCRATCH_JOB" ] && export APPTAINERENV_TMPDIR="$L_SCRATCH_JOB"
    # Apptainer's underlay, not its overlay: Sherlock's overlay (others' too) is fuse-overlayfs, which holds a file open for each file the container
    # opens, and on the login nodes (256 open files a user's process) importing PGL runs it out ("Too many open files"). Given as a
    # variable (the flag is deprecated): an Apptainer without it ignores the variable
    export APPTAINER_UNDERLAY=1
    # on a login node (no Slurm job), one thread for numerical libraries, which otherwise start one for each of its 128 CPUs
    if [ -z "$SLURM_JOB_ID" ]; then export APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_OMP_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1; fi
    # Singularity (not Apptainer) reads SINGULARITY_ and SINGULARITYENV_ variables instead: the same, under its names
    case "$("$apptainer" --version 2>/dev/null)" in
        apptainer*) ;;
        *) for name in $(env | sed -n 's/^APPTAINER\([A-Za-z0-9_]*\)=.*/\1/p'); do eval "export SINGULARITY$name=\"\$APPTAINER$name\""; done;;
    esac
    return 0
}
pgl_python() { pgl_container && "$apptainer" exec --cleanenv "$image" /opt/pgl/bin/python "$@"; }
pgl_exec_python() { pgl_container && exec "$apptainer" exec --cleanenv "$image" /opt/pgl/bin/python "$@"; }
'''

    # =====================================================================
    @classmethod
    def _codePrelude(cls, commit, container=None, **options):
        """pglActionRunnerSSH's, with the container's image: images (the folder images are kept in on the cluster: the group's home,
        else scratch, else the Run folder), imageName and image (its file), and pgl_python running Python in it (_containerShell)."""
        name, tag = cls._image(commit, container)
        return super()._codePrelude(commit) + 'images="${GROUP_HOME:+$GROUP_HOME/pgl/images}"; [ -n "$images" ] || images="${SCRATCH:+$SCRATCH/pgl/images}"; [ -n "$images" ] || images="$runner/images"\n' + f'imageName="{name}-{tag}"\n' + 'image="$images/$imageName.sif"\nenvName="$imageName"\n' + cls._containerShell

    # =====================================================================
    @classmethod
    def containers(cls):
        """The containers runs can run in, as CONTAINERS_FILE in this checkout lists them, in its order: {name: {"image", "label" (in its
        images' tags; "" for none), "tools": the external tools it has (ENVIRONMENT_TOOLS, then those it lists)}}. The Make container
        button in the runner settings (pglActionRunnerSettingsList.makeContainer) adds to it."""
        try: entries = json.loads((Path(__file__).resolve().parents[1] / cls.CONTAINERS_FILE).read_text(encoding="utf-8"))["containers"]
        except (OSError, ValueError, KeyError, TypeError): entries = []
        containers = {}
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("name") or not entry.get("image"): continue
            containers[entry["name"]] = {"image": entry["image"], "label": entry.get("label", ""), "tools": cls.ENVIRONMENT_TOOLS + tuple(tool for tool in entry.get("tools", []) if tool not in cls.ENVIRONMENT_TOOLS)}
        return containers or {cls.DEFAULT_CONTAINER: {"image": "pgl-runner", "label": "", "tools": cls.ENVIRONMENT_TOOLS + ("afni",)}}

    # =====================================================================
    @classmethod
    def containerTools(cls, container=None):
        """The external tools container (a name containers() lists; None: DEFAULT_CONTAINER) has; only PGL's environment's if it is not listed."""
        return cls.containers().get(container or cls.DEFAULT_CONTAINER, {}).get("tools", cls.ENVIRONMENT_TOOLS)

    # =====================================================================
    @classmethod
    def _imageTools(cls, commit, container=None):
        """The external tools the container's image for commit has, as it was built (an image built before container/containers.json has
        no REMoDNaV: LEGACY_ENVIRONMENT_TOOLS); containerTools(container) if the image cannot be named."""
        try: cls._image(commit, container)
        except ValueError: return cls.containerTools(container)
        return pglActionRunnerContainer._imageToolsByCommit[commit].get(container or cls.DEFAULT_CONTAINER, cls.containerTools(container))

    # =====================================================================
    @classmethod
    def _environmentDefinition(cls):
        """This checkout's ENVIRONMENT_DEFINITION (scripts/makeEnvironments.py), loaded as a module: what names the images
        (runnerImages()) and the tools container/Dockerfile can install (RUNNER_TOOLS)."""
        import importlib.util
        spec = importlib.util.spec_from_file_location("_pglEnvironmentDefinition", Path(__file__).resolve().parents[1] / cls.ENVIRONMENT_DEFINITION)
        definition = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(definition)
        return definition

    # =====================================================================
    @classmethod
    def _image(cls, commit, container=None):
        """(name, tag) of the image of container (a name containers() lists; None: DEFAULT_CONTAINER) for commit: named as the workflow
        that builds the images names them (scripts/makeEnvironments.py's runnerImages(), from CONTAINERS_FILE at commit). Raises
        _pglImageNameError (a ValueError) if it cannot be named (e.g. a container added since commit)."""
        container = container or cls.DEFAULT_CONTAINER
        tags = pglActionRunnerContainer._imageTags.get(commit)
        if tags is None:
            root = Path(__file__).resolve().parents[1]
            try: images = cls._environmentDefinition().runnerImages(commit, root=root)
            except (ValueError, OSError, ImportError, AttributeError, SyntaxError) as error: raise _pglImageNameError(str(error)) from error
            tags = pglActionRunnerContainer._imageTags[commit] = {image["container"]: (image["image"], image["tag"]) for image in images}
            pglActionRunnerContainer._imageToolsByCommit[commit] = {image["container"]: (cls.LEGACY_ENVIRONMENT_TOOLS if image.get("legacy") else cls.ENVIRONMENT_TOOLS) + tuple(image["tools"]) for image in images}
        if container not in tags:
            raise _pglImageNameError(f"Commit {commit[:7]} has no container {container!r} ({cls.CONTAINERS_FILE} there lists {', '.join(map(repr, tags)) or 'none'})"
                             + (": commit and push it (Make container offers to), and GitHub builds it." if container in cls.containers() else "."))
        return tags[container]

    # =====================================================================
    @classmethod
    def registries(cls):
        """The registries images are downloaded from, in the order they are tried: that of the GitHub account this checkout's remote is in
        (the one its branch pushes to, else origin; e.g. ghcr.io/alice for github.com/alice/pgl), where the workflow builds them when
        that is a fork, then PGL's own (IMAGE_REGISTRY), whose images a fork can use too (tags name what an image is built from, so the
        same files give the same tag). Just IMAGE_REGISTRY when the remote is not on GitHub."""
        if pglActionRunnerContainer._registries is None:
            repository = cls._githubRepository()
            own = f"ghcr.io/{repository.split('/')[0].lower()}" if repository else None
            pglActionRunnerContainer._registries = list(dict.fromkeys([registry for registry in (own, cls.IMAGE_REGISTRY) if registry]))
        return pglActionRunnerContainer._registries

    # =====================================================================
    @classmethod
    def _githubRepository(cls):
        """owner/name of the GitHub repository this checkout's remote is (the one its branch pushes to, else origin; e.g. alice/pgl), or
        None when it is not on GitHub. Where the images are built (IMAGE_WORKFLOW) and published (registries())."""
        if pglActionRunnerContainer._repository is None:
            root = Path(__file__).resolve().parents[1]

            def git(*arguments):
                try: return subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True, timeout=15).stdout.strip()
                except (OSError, subprocess.TimeoutExpired): return ""

            upstream = git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
            remote = upstream.split("/", 1)[0] if "/" in upstream else "origin"
            match = re.search(r"github\.com[:/]+([A-Za-z0-9-]+)/([A-Za-z0-9._-]+?)(?:\.git)?/?$", git("remote", "get-url", remote))
            pglActionRunnerContainer._repository = f"{match.group(1)}/{match.group(2)}" if match else ""
        return pglActionRunnerContainer._repository or None

    # =====================================================================
    @classmethod
    def _imageRegistry(cls, commit, container=None):
        """The registry the container's image for commit is downloaded from: the first of registries() that has it (asked over HTTPS;
        remembered once found), else the first (where it is built once the commit is pushed)."""
        name, tag = cls._image(commit, container)
        registries = cls.registries()
        found = pglActionRunnerContainer._imageRegistries.get((name, tag))
        if found is not None: return found
        for registry in registries:
            if cls._publishedAt(f"{registry}/{name}:{tag}{cls.SIF_TAG_SUFFIX}") is True:
                pglActionRunnerContainer._imageRegistries[(name, tag)] = registry
                return registry
        return registries[0]

    # =====================================================================
    @classmethod
    def _imageReference(cls, commit, container=None):
        """Where the Apptainer image of the container for commit is published (downloaded with oras://): registry/name:tag-sif, in the
        registry _imageRegistry() chooses."""
        name, tag = cls._image(commit, container)
        return f"{cls._imageRegistry(commit, container)}/{name}:{tag}{cls.SIF_TAG_SUFFIX}"

    # =====================================================================
    @classmethod
    def _imagePublished(cls, commit, container=None):
        """Whether the container's image for commit (_imageReference) can be downloaded without logging in (True), cannot (False: not
        built yet, or its package is not public), or None if that cannot be told from here (e.g. no network)."""
        return cls._publishedAt(cls._imageReference(commit, container))

    # =====================================================================
    @staticmethod
    def _publishedAt(reference):
        """Whether the image at reference (registry/name:tag) can be downloaded without logging in (True), cannot (False), or None if
        that cannot be told from here. Asked of the registry over HTTPS."""
        import urllib.error
        import urllib.request
        repository, _, tag = reference.rpartition(":")
        registry, _, path = repository.partition("/")
        accept = ("application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, "
                  "application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json")
        try:
            with urllib.request.urlopen(f"https://{registry}/token?scope=repository:{path}:pull", timeout=15) as response: token = json.load(response)["token"]
            request = urllib.request.Request(f"https://{registry}/v2/{path}/manifests/{tag}", method="HEAD", headers={"Authorization": f"Bearer {token}", "Accept": accept})
            with urllib.request.urlopen(request, timeout=15): return True
        except urllib.error.HTTPError as error:
            return False if error.code in (401, 403, 404) else None
        except (OSError, ValueError, KeyError):
            return None

    # =====================================================================
    @staticmethod
    def _githubJSON(path):
        """GitHub's API answer to path (e.g. repos/alice/pgl/actions/runs), asked without logging in. Raises OSError or ValueError."""
        import urllib.request
        request = urllib.request.Request(f"https://api.github.com/{path}", headers={"Accept": "application/vnd.github+json", "User-Agent": "pgl"})
        with urllib.request.urlopen(request, timeout=15) as response: return json.load(response)

    # =====================================================================
    @classmethod
    def _imageBuild(cls, commit, container=None, since=None):
        """GitHub's latest build of the container's image for commit: the newest run of the workflow that builds the images
        (IMAGE_WORKFLOW, in _githubRepository()) at a commit that names that image as commit does (so that run built it, or is building
        it), started (or last started again) after since (a time.time(); None: any). A dict: "state" ("queued", "building", "failed", "cancelled" or "built"),
        "url" (the run's page), "minutes" (how long it has run, or ran), "step" (the step that failed, when it failed), "commit" (the
        run's). None when there is none, or it cannot be told from here (no network, not on GitHub, GitHub's hourly limit on questions
        asked without logging in). Never raises."""
        from datetime import datetime, timezone
        try:
            repository = cls._githubRepository()
            if repository is None: return None
            image = cls._image(commit, container)
            runs = cls._githubJSON(f"repos/{repository}/actions/workflows/{cls.IMAGE_WORKFLOW}/runs?per_page={cls.BUILD_RUNS}")["workflow_runs"]
            definition, root = cls._environmentDefinition(), Path(__file__).resolve().parents[1]

            def when(text): return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()

            for run in runs:
                if since is not None and when(run.get("run_started_at") or run["created_at"]) < since - 60: continue
                # the images that run's commit names (skipped: a commit not in this checkout, or one whose images cannot be named now)
                try: named = {(each["image"], each["tag"]) for each in definition.runnerImages(run["head_sha"], root=root)}
                except (ValueError, OSError): continue
                if image not in named: continue
                started = when(run.get("run_started_at") or run["created_at"])
                ended = when(run["updated_at"]) if run["status"] == "completed" else time.time()
                build = {"url": run["html_url"], "minutes": max(0, int((ended - started) / 60)), "step": None, "commit": run["head_sha"]}
                if run["status"] != "completed": build["state"] = "building" if run["status"] == "in_progress" else "queued"
                elif run["conclusion"] == "success": build["state"] = "built"
                elif run["conclusion"] in ("cancelled", "skipped"): build["state"] = "cancelled"
                else:
                    build["state"] = "failed"
                    try: build["step"] = next((step["name"] for job in cls._githubJSON(run["jobs_url"].split("api.github.com/", 1)[1])["jobs"]
                                               for step in job["steps"] if step.get("conclusion") == "failure"), None)
                    except (OSError, ValueError, KeyError, IndexError): pass
                return build
            return None
        except Exception:
            return None

    # =====================================================================
    @classmethod
    def _unpublishedReason(cls, commit, container=None, build=False):
        """Why the container's image for commit cannot be downloaded, as (what happened: one short line, the details and what to do),
        from GitHub's latest build of it (_imageBuild; build: that, when already asked)."""
        container = container or cls.DEFAULT_CONTAINER
        reference = cls._imageReference(commit, container)
        build = cls._imageBuild(commit, container) if build is False else build
        state = build and build["state"]
        page = f" {build['url']}" if build else ""
        if state == "failed":
            step = f" at its step {build['step']!r}" if build["step"] else ""
            return (f"GitHub could not build the {container} container: its build failed{step}.",
                    f"The build of commit {build['commit'][:7]} stopped after {build['minutes']} min; its log says why:{page}. "
                    f"Once the fix is pushed, GitHub builds it again; then run Setup again. ({reference})")
        if state == "building":
            return (f"GitHub is still building the {container} container ({build['minutes']} min so far).",
                    f"It takes about an hour, longer with FreeSurfer. Run Setup again once it is done:{page}")
        if state == "queued":
            return (f"GitHub's build of the {container} container has not started yet: it is waiting its turn.",
                    f"It then takes about an hour, longer with FreeSurfer. Run Setup again once it is done:{page}")
        if state == "cancelled":
            return (f"GitHub's build of the {container} container was cancelled.",
                    f"Run it again (Re-run jobs, on its page:{page}), then run Setup again.")
        if state == "built":
            return (f"GitHub built the {container} container, but it cannot be downloaded: its package is not public.",
                    "On GitHub, open the package (the repository's Packages), Package settings, Change visibility: Public. "
                    f"Once per package. Then run Setup again. ({reference})")
        registries = cls.registries()
        where = f" (looked for in {' and '.join(registries)})" if len(registries) > 1 else ""
        return (f"The {container} container for commit {commit[:7]} has not been built.",
                f"GitHub builds it (the Runner images workflow, in the repository's Actions) once the commit is pushed to GitHub; with FreeSurfer "
                f"that takes an hour or more. In a fork of PGL, turn on Actions in it first (its Actions tab), once. After a container's first build, "
                f"make its package public, once (on GitHub: the package's settings, Change visibility). Then run Setup again. ({reference}{where})")

    # =====================================================================
    @classmethod
    def _unpublishedAdvice(cls, commit, container=None):
        """What to do when the container's image for commit cannot be downloaded: what happened on its own line, then the details."""
        happened, details = cls._unpublishedReason(commit, container)
        return f"{happened}\n\n{details}"

    # =====================================================================
    @classmethod
    def _pullScript(cls, commit, container=None):
        """The job that downloads the container's image for commit ($1: where it is published) into the images folder, holding a lock
        on it (someone downloading it meanwhile is waited for, and their image used), with Apptainer's working files in the job's local
        scratch and its cache in scratch (removed after). Images no container uses now are removed by setup() (_removeUnusedImages)."""
        return cls._codePrelude(commit, container=container) + r'''
reference="$1"
umask 002
mkdir -p "$images" || exit 2
pgl_lock "$images/.lock-$imageName" "downloading the container $imageName ($(date '+%Y-%m-%d %H:%M'))"
if [ -f "$image" ]; then echo "The container is there: $image (downloaded meanwhile)."; exit 0; fi
[ -n "$apptainer" ] || { echo "Apptainer was not found."; exit 2; }
# Apptainer's working files: in scratch, else the Run folder (chosen to have room), not the home folder
work="${SCRATCH:+$SCRATCH/pgl}"; [ -n "$work" ] || work="$runner"
export APPTAINER_TMPDIR="${L_SCRATCH_JOB:-$work/apptainer-tmp}" APPTAINER_CACHEDIR="$work/apptainer-cache-${SLURM_JOB_ID:-$$}"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
echo "Downloading $reference into $image (on $(hostname)) ..."
part="$images/$imageName.download.sif"
"$apptainer" pull --force "$part" "oras://$reference"
status=$?
# once more, should the download have been cut off
if [ "$status" -ne 0 ]; then echo "Trying once more (exit status $status) ..."; "$apptainer" pull --force "$part" "oras://$reference"; status=$?; fi
rm -rf "$APPTAINER_CACHEDIR"
if [ "$status" -ne 0 ]; then rm -f "$part"; echo "The download failed (exit status $status)."; exit 3; fi
mv -f "$part" "$image" && chmod g+r "$image"
echo "Downloaded: $image ($(du -h "$image" | cut -f1))"
exit 0
'''

    # =====================================================================
    # Setting up where runs run
    # =====================================================================
    @classmethod
    def setup(cls, host=None, settingsName=None, *, ask=True, container=None, databaseKey=False, **options):
        """Make or update there what runs need, without asking (each step is needed for runs, and nothing is installed there: tools come
        with the container; ask is accepted, as the other runners' setup() takes it, but not used): this computer's latest commit (sent
        over SSH) with its checkout; with databaseKey, an SSH key there that the database's server accepts (_readyDatabaseKey); the
        container runs run in (container: a name containers() lists), downloaded (_pullImage) into the images folder; and, for the
        container with FreeSurfer, your FreeSurfer license, copied from this computer. Then verify(), with options. Returns whether it is ready."""
        host = cls._resolveHost(host, settingsName)
        if host is None: return False
        commit = cls._localCommit(warn=True)
        if commit is None: return False
        settingsName = cls._profileName(settingsName)
        container = container or cls.DEFAULT_CONTAINER

        def again():
            return cls.verify(host, settingsName, container=container, **options)

        try:
            facts = cls._remoteFacts(host, commit, container=container)
        except _pglImageNameError as error:
            pglMessages.warning(str(error))
            return False
        except Exception as error:
            pglMessages.warning(f"{host} could not be reached over SSH: {pglMessages.formatError(error)}. {cls._sshAdvice(host)}")
            return False
        if not (facts.get("commit") and facts.get("checkout")):
            pglMessages.print(f"  Sending PGL (commit {commit[:7]}) to {cls._clusterName(host)}, where runs use it ({cls._runnerPath(facts, 'code')}) …")
            problem = cls._readyCommit(host, commit, facts)
            if problem is not None:
                pglMessages.warning(problem)
                return False
        if databaseKey: cls._readyDatabaseKey(host, settingsName)
        if not facts.get("image"):
            if not facts.get("apptainer"):
                pglMessages.warning(f"Apptainer was not found on {host}, so the container cannot be downloaded.\n\nNeither apptainer nor singularity is on the path there, "
                                    f"nor loaded with module load apptainer. {cls.APPTAINER_ADVICE}")
                return again()
            if cls._imagePublished(commit, container) is False:
                pglMessages.warning(cls._unpublishedAdvice(commit, container))
                return again()
            code = cls._pullImage(host, commit, container, facts, **options)
            if code is None: return False
            if code != 0:
                pglMessages.warning(f"The {container} container could not be downloaded on {host}: see the output above.")
                return False
        if "freesurfer" in cls.containerTools(container) and not facts.get("fsLicense"): cls._copyFreeSurferLicense(host)
        cls._removeUnusedImages(host, commit, facts)
        return again()

    # =====================================================================
    @classmethod
    def _pullImage(cls, host, commit, container, facts, **options):
        """Download the container's image (_pullScript) there, as a job of its own (_remoteJob). Returns its exit status (None: not followed to its end)."""
        pglMessages.print(f"  The {container} container goes in {facts.get('images')} on {cls._clusterName(host)}: downloading it takes a few minutes, longer with FreeSurfer.")
        return cls._remoteJob(host, cls._pullScript(commit, container), [cls._imageReference(commit, container)], f"Downloading the {container} container")

    # =====================================================================
    # Images no container uses now
    # =====================================================================
    # the name of an image file setup() downloads: <image>-<tag>.sif (the tag's last part a 12-digit hash), so nothing else is removed
    IMAGE_FILE = re.compile(r"pgl-runner[a-z0-9-]*-[0-9a-f]{12}\.sif")

    @classmethod
    def _unusedImages(cls, commit, facts):
        """The image files in the images folder on the cluster (facts' imageFiles, from _remoteFacts) that no container uses at commit:
        older images of the containers in container/containers.json (each is a new image when what it is built from changes) and
        images of containers no longer listed. [(file name, bytes, when modified: seconds since 1970)], oldest first; [] if it cannot be told."""
        try:
            cls._image(commit)
            current = {f"{name}-{tag}.sif" for name, tag in pglActionRunnerContainer._imageTags[commit].values()}
        except ValueError:
            return []
        unused = []
        for entry in facts.get("imageFiles", "").split():
            name, _, rest = entry.partition(":")
            size, _, modified = rest.partition(":")
            if cls.IMAGE_FILE.fullmatch(name) and name not in current and size.isdigit() and modified.isdigit(): unused.append((name, int(size), int(modified)))
        return sorted(unused, key=lambda item: item[2])

    # =====================================================================
    @classmethod
    def _removeUnusedImages(cls, host, commit, facts):
        """Remove the images no container uses now (_unusedImages) that no run is using, without asking: a run marks its image in use
        from when it is submitted (waiting in the queue too) until it ends, with a file <image>--<job> in <images>/.using (the run
        removes it: PGL_RUNNER_IMAGE_MARK); a mark older than USING_DAYS no longer counts (a job killed before it could remove it, or
        a run of a commit from before runs removed them), and is removed. Not while you have PGL jobs
        in Slurm without a mark (submitted before runs made them), as one may need an older image. Says what it removed."""
        unused = cls._unusedImages(commit, facts)
        if not unused: return
        marked = {entry.split("--", 1)[1] for entry in facts.get("imageUsing", "").split() if "--" in entry}
        known, unmarked = cls._unmarkedRuns(host, marked)
        if not known or unmarked:
            pglMessages.print(f"  {len(unused)} container image(s) no container uses now are kept for now: " + (f"your PGL runs {', '.join(unmarked)} may use one" if unmarked else "it could not be asked whether your runs use one") + ". Setup removes them once they have ended.")
            return
        script = cls._codePrelude(commit) + f"days={cls.USING_DAYS}\n" + r'''
cd "$images" || exit 2
find .using -type f -mtime +"$days" -delete 2>/dev/null
for f in "$@"; do
    if [ -n "$(find .using -type f -name "${f%.sif}--*" 2>/dev/null | head -n 1)" ]; then echo "using $f"
    elif rm -f -- "$f"; then echo "removed $f"; fi
done
'''
        result = cls._remote(host, script, [name for name, _, _ in unused])
        sizes = {name: size for name, size, _ in unused}
        removed = [line.split(" ", 1)[1] for line in result.stdout.splitlines() if line.startswith("removed ")]
        using = [line.split(" ", 1)[1] for line in result.stdout.splitlines() if line.startswith("using ")]
        if removed: pglMessages.print(f"  Removed {len(removed)} container image(s) no container uses now ({sum(sizes.get(name, 0) for name in removed) / 1e9:.1f} GB): {', '.join(removed)}.")
        if using: pglMessages.print(f"  Kept {', '.join(using)}: a run (yours or a groupmate's) is using it.")
        if len(removed) + len(using) < len(unused): pglMessages.print(f"  Some could not be removed: {(result.stderr or '').strip() or 'no details'}")

    # =====================================================================
    @classmethod
    def _unmarkedRuns(cls, host, marked):
        """(whether it could be told, the runs there that may use an image without having marked it (see _removeUnusedImages)): none
        here, as every run marks its image; pglActionRunnerSlurm: PGL jobs in Slurm submitted before runs made marks."""
        return True, []

    # =====================================================================
    @classmethod
    def _copyFreeSurferLicense(cls, host):
        """Copy this computer's FreeSurfer license (pglFreeSurfer's license file) to the cluster, where runs read it (pglFreeSurfer.defaultLicenseFile there)."""
        from .pglExternalTools import pglFreeSurfer
        local = pglFreeSurfer().licenseFile()
        if not local.is_file():
            pglMessages.print(f"  FreeSurfer needs its license on {cls._clusterName(host)} ({pglFreeSurfer.defaultLicenseFile}), and this computer has none to copy ({local}). "
                              "Register for one (free: surfer.nmr.mgh.harvard.edu/registration.html) and put it there.")
            return
        target = '"$HOME/' + pglFreeSurfer.defaultLicenseFile.removeprefix("~/") + '"'
        script = f"license={shlex.quote(local.read_text(encoding='utf-8', errors='replace'))}\ntarget={target}\n" + 'mkdir -p "$(dirname "$target")" && (umask 077 && printf "%s" "$license" > "$target") && echo copied\n'
        result = cls._remote(host, script)
        if "copied" in result.stdout: pglMessages.print(f"  Copied your FreeSurfer license to {pglFreeSurfer.defaultLicenseFile} on {cls._clusterName(host)}.")
        else: pglMessages.warning(f"Your FreeSurfer license could not be copied to {cls._clusterName(host)}: {(result.stderr or result.stdout).strip()}")

    # =====================================================================
    @classmethod
    def _remoteFacts(cls, host, commit, container=None, **options):
        """pglActionRunnerSSH's facts, and the container's: Apptainer, the images folder, whether the container's image is there (as env:
        what runs run with), and (for FreeSurfer) whether its license is there; and what a kind of runner adds (_moreFactsScript, _moreFacts:
        pglActionRunnerSlurm, the partitions)."""
        from .pglExternalTools import pglFreeSurfer
        container = container or cls.DEFAULT_CONTAINER
        facts = super()._remoteFacts(host, commit)
        license = '"$HOME/' + pglFreeSurfer.defaultLicenseFile.removeprefix("~/") + '"'
        script = cls._codePrelude(commit, container=container) + f"license={license}\n" + cls._moreFactsScript(host) + r'''
echo "apptainer=$apptainer"
echo "images=$images"
[ -f "$image" ] && echo image=yes
[ -f "$license" ] && echo fsLicense=yes
# the images there (name:bytes:modified), for _unusedImages
echo "imageFiles=$(cd "$images" 2>/dev/null && for f in *.sif; do [ -f "$f" ] && [ "${f%.download.sif}" = "$f" ] && stat -c '%n:%s:%Y' "$f"; done | tr '\n' ' ')"
# and the marks of runs using them (<image>--<job>, see _removeUnusedImages)
echo "imageUsing=$(ls "$images/.using" 2>/dev/null | tr '\n' ' ')"
exit 0
'''
        result = cls._remote(host, script)
        facts.pop("env", None)
        for line in result.stdout.splitlines():
            key, separator, value = line.partition("=")
            if separator: facts[key.strip()] = value.strip()
        cls._moreFacts(host, facts)
        facts["container"] = container
        facts["containerTools"] = list(cls._imageTools(commit, container))
        if facts.get("image"): facts["env"] = "yes"
        return facts

    # =====================================================================
    @classmethod
    def _moreFactsScript(cls, host):
        """Shell lines printing KEY=value facts a kind of runner adds to _remoteFacts' (none here)."""
        return ""

    # =====================================================================
    @classmethod
    def _moreFacts(cls, host, facts):
        """Complete facts with what a kind of runner adds (none here)."""

    # =====================================================================
    @classmethod
    def _missingEnvironmentWords(cls, facts):
        return f"the {facts.get('container') or cls.DEFAULT_CONTAINER} container is not there yet"

    # =====================================================================
    @classmethod
    def _environmentProblem(cls, commit, facts):
        """Why runs of commit cannot run on the cluster yet (its container's image is not there), with what to do; or None."""
        if facts.get("env"): return None
        container = facts.get("container")
        return f"The {container} container for commit {commit[:7]} is not there yet ({cls._imageReference(commit, container)}). Setup downloads it (in the action runner's settings)."

    # =====================================================================
    @classmethod
    def _environmentChecks(cls, host, commit, facts, container=None, **options):
        """verify()'s checks of what runs run in on the cluster: Apptainer, the container's image, and (with FreeSurfer) its license."""
        from .pglExternalTools import pglFreeSurfer
        container = container or cls.DEFAULT_CONTAINER
        checks = [(bool(facts.get("apptainer")), "Apptainer", facts.get("apptainer") or "not found", None if facts.get("apptainer") else cls.APPTAINER_ADVICE)]
        reference = cls._imageReference(commit, container)
        if facts.get("image"): checks.append((True, "Container", f"{container} ({reference}) in {facts.get('images')}", None))
        else:
            if cls._imagePublished(commit, container) is False: checks.append((False, "Container", *cls._unpublishedReason(commit, container)))
            else: checks.append((False, "Container", f"{container} ({reference}) is not on {cls._clusterName(host)} yet", "Setup downloads it (a few minutes, longer with FreeSurfer)."))
        unused = cls._unusedImages(commit, facts)
        if unused:
            checks.append((None, "Old images", f"{len(unused)} container image(s) no container uses now ({sum(size for _, size, _ in unused) / 1e9:.1f} GB) in {facts.get('images')}", "Setup removes those no run is using."))
        if "freesurfer" in cls.containerTools(container) and not facts.get("fsLicense"):
            checks.append((None, "FreeSurfer license", f"{pglFreeSurfer.defaultLicenseFile} is not on {cls._clusterName(host)}", "Setup copies yours there (or set FreeSurfer's license in External tools)."))
        return checks

    # =====================================================================
    @classmethod
    def _foundChecks(cls, host, settingsName, facts, found):
        """pglActionRunnerSSH's, with the tools the container does not have (containerTools) not counted as needed."""
        container = facts.get("container") or cls.DEFAULT_CONTAINER
        has = facts.get("containerTools") or cls.containerTools(container)
        labels = {tool["label"]: tool["toolName"] for tool in (found or {}).get("tools", [])}
        checks = []
        for ok, what, detail, fix in super()._foundChecks(host, settingsName, facts, found):
            toolName = next((name for label, name in labels.items() if what == label or what.startswith(f"{label} (")), None)
            if ok is False and toolName is not None and toolName not in has:
                other = next((name for name, entry in cls.containers().items() if toolName in entry["tools"] and name != container), None)
                if toolName in cls.ENVIRONMENT_TOOLS: other = None
                ok, fix = None, f"Not in the {container} container" + (f": choose {other} (Container, in the runner's settings) for it." if other else
                                                                         " (built before it was part of PGL's environment: containers built from a newer commit have it)." if toolName in cls.ENVIRONMENT_TOOLS else ".")
            checks.append((ok, what, detail, fix))
        return checks

    # =====================================================================
    @staticmethod
    def _toolInstaller(toolName, facts):
        """Tools are not installed on the cluster: they come with the container."""
        return None

    # =====================================================================
    @classmethod
    def _toolAdvice(cls, toolName, facts):
        container = facts.get("container") or cls.DEFAULT_CONTAINER
        if toolName in (facts.get("containerTools") or cls.containerTools(container)):
            return "It is in the container but did not work there: see why above" + (" (FreeSurfer needs its license there: Setup copies yours)" if toolName == "freesurfer" else "") + "."
        if toolName in cls.ENVIRONMENT_TOOLS:
            return (f"This {container} container was built before it was part of PGL's environment. Containers built from a newer commit have it "
                    "(GitHub builds them once that commit is pushed; then Setup).")
        other = next((name for name, entry in cls.containers().items() if toolName in entry["tools"]), None)
        if other: return f"It is in the {other} container: choose it (Container, in the runner's settings), then Setup."
        if toolName == "matlab": return f"It is not in PGL's containers ({', '.join(cls.containers())}): MATLAB is licensed. Runs that need it run elsewhere."
        return f"It is not in PGL's containers ({', '.join(cls.containers())}): make one with it (Make container, in the action runner settings), or run elsewhere."




###########################################################################
# A run on a Slurm cluster, as a batch job in a container
###########################################################################
class pglActionRunnerSlurm(pglActionRunnerContainer):
    """Run a saved pipeline on a session on a Slurm cluster, as a batch job in a container (see pglActionRunner and pglActionRunnerSSH);
    pglActionRunnerSherlock is this with Stanford's Sherlock filled in.

    The cluster is reached over SSH at its login node (host), with an SSH key or a password stored in the runner's settings
    (pgl.actionRunnerSettings(), Runs on: Slurm, Password: Store in keychain), which logs in once and saves it in this computer's
    keychain; with Duo ticked there (noteDuo), logins say to approve its push. A login's connection stays open for 12 hours (see
    _pglSSHLogin), shared by every program here. Checks made in the background (whether a run is alive, its log) never log in: they
    say nothing until a connection is open.

    Runs run in a container (Apptainer, or Singularity, found on the login node's path or with `module load apptainer`), so nothing is
    installed on the cluster: PGL's environment for runs (with dcm2niix, GLMsingle and REMoDNaV) and the external tools
    container/containers.json lists for it: AFNI ("PGL"), AFNI and FreeSurfer ("PGL with FreeSurfer"), or those of a container made with
    the runner settings' Make container (containers(); container/Dockerfile). MATLAB is in none. A run whose steps run a tool its
    container does not have (pglAction.EXTERNAL_TOOLS) does not start, saying which container has it. GitHub builds them when what they
    are built from changes and publishes them (.github/workflows/runnerImages.yml); setup() downloads the one chosen, as a Slurm batch job
    (login nodes are not for heavy work), or on the login node itself (loginPull, for clusters whose compute nodes cannot reach the
    internet), into $GROUP_HOME/pgl/images (shared with your group), else $SCRATCH/pgl/images, else ~/pgl/images. As with
    pglActionRunnerSSH, the run uses this computer's latest commit of PGL, sent to the cluster and checked out under ~/.pgl/runner, which
    the container's Python runs. start() submits the run as a batch job (sbatch, with partition (empty: the cluster's default),
    timeLimit, cpus, memory, and account and qos when given), which runs `python -m pgl.pglActionRunner run <runID>` in the container on
    a compute node once Slurm starts it; until then the run is starting, for up to START_SECONDS. Cancel cancels a job still waiting,
    and interrupts one running. Its output goes to ~/.pgl/runner/logs there, and its cache to $SCRATCH/pgl/cache (~/pgl/cache without
    $SCRATCH). Slurm is asked about jobs at most once a minute (SLURM_CHECK_SECONDS).

    The run needs no settings profile or saved password on the cluster. As it is submitted, it is handed this computer's settings
    settingsName and a login of its own for the run (pglAccounts._createRunLogin: it acts as your database account, so what it saves
    is recorded as yours, and it ends with the run), in a file in ~/.pgl/runner/logins that only you can read, which the job reads
    and deletes as it starts. The database must accept connections from the cluster's compute nodes (verify() checks it from a login
    node). FreeSurfer's license is read from ~/.pgl/freesurfer/license.txt on the cluster (setup() copies yours there).

    Example:
        pglActionRunnerSlurm.verify("jdoe@login.cluster.example.edu", settingsName="lagavulin", container="PGL with FreeSurfer")
        pglActionRunnerSlurm.setup("jdoe@login.cluster.example.edu", settingsName="lagavulin", container="PGL with FreeSurfer", account="mylab")
        pglActionRunnerSlurm(pipeline="GLM Pipeline", sessionID=31, host="jdoe@login.cluster.example.edu", settingsName="lagavulin", account="mylab").start()
    """
    RUNNER = "slurm"
    # the login node runs go through when none is given ("": one must be; Sherlock's is filled in)
    HOST = ""
    # the cluster's name in what runs say ("": its login node's host name), and what verify() reminds of about data there (None: nothing)
    CLUSTER = ""
    DATA_NOTE = None
    # a batch job starts when Slurm starts it, perhaps days on: it is handed how to reach the database in a file only its owner can read,
    # with a login of its own (pglAccounts._createRunLogin) that ends with the run, never the password of whoever started it
    HANDS_CONNECTION = True
    # a batch job can wait in Slurm's queue for a long time before it starts
    START_SECONDS = 3 * 24 * 3600.0
    # Slurm job states (squeue %T) of a job waiting or running
    SLURM_ACTIVE = ("PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESIZING", "SIGNALING", "STAGE_OUT", "STOPPED")
    # clusters ask that Slurm be asked about jobs at most once a minute (Sherlock does): runs' states come from one listing of your jobs, kept this long
    SLURM_CHECK_SECONDS = 60.0
    # how Slurm says a job ended (sacct's State), in words, for a lost run's reason (_lostDetails), with as many of its log's last lines
    SLURM_ENDS = {"FAILED": "failed", "CANCELLED": "was cancelled", "TIMEOUT": "reached its time limit", "OUT_OF_MEMORY": "ran out of memory",
                  "NODE_FAIL": "stopped when its compute node failed", "PREEMPTED": "was preempted (stopped for a job with priority)",
                  "BOOT_FAIL": "could not start on its compute node", "DEADLINE": "reached its deadline", "COMPLETED": "completed"}
    # and what to do about it, where the runner's settings can
    SLURM_FIXES = {"TIMEOUT": "Give runs more time with Time limit, in the runner's settings.", "OUT_OF_MEMORY": "Give runs more with Memory, in the runner's settings."}
    LOST_LOG_LINES = 15
    # a job missing from a listing is gone only if the listing was made this long after its run's record last changed (just before it was
    # submitted), so a job submitted since (e.g. by another program) is not taken for gone
    SUBMIT_SECONDS = 180.0
    # where the SSH key runs use belongs (pglActionRunnerSSH._offerKeyFix)
    KEY_NOTE = ("Log in to the cluster itself, not into the container: the container runs run in uses your home folder on the cluster, so the "
                "key and SSH settings made there are the ones runs use.")
    # the Slurm job that downloads an image (Setup): its limits
    PULL_TIME, PULL_CPUS, PULL_MEMORY = "2:00:00", 4, "16G"
    partition = Unicode("", help="Slurm partition the job runs in (e.g. normal, or your group's); empty: the cluster's default")
    account = Unicode("", help="Slurm account the job is charged to (sbatch --account); empty: your default")
    qos = Unicode("", help="Slurm quality of service for the job (sbatch --qos); empty: the partition's default")
    timeLimit = Unicode("12:00:00", help="Longest the job may run (Slurm --time, e.g. 2:00:00, or 1-00:00:00 for a day); Slurm stops it then")
    cpus = Int(4, min=1, help="CPUs for the job (Slurm --cpus-per-task)")
    memory = Unicode("32G", help="Memory for the job (Slurm --mem, e.g. 16G)")
    duo = Bool(False, help="Whether logging in to the cluster asks for Duo (noteDuo): logins then say to approve its push")
    # names the run's batch job (with its runID), set by start()
    _jobToken = None
    # Slurm's listings of your jobs by host, (states by job name or None, when listed), and their lock; the partitions you can use by
    # host, ({"partitions": their names, "defaultPartition": the cluster's default}, when listed), asked of Slurm at most every PARTITION_SECONDS
    _slurmListings = {}
    _slurmLock = threading.Lock()
    _partitions = {}
    PARTITION_SECONDS = 3600.0

    # =====================================================================
    @observe("duo", "host")
    def _noteDuo(self, change):
        """A run made with duo says so for its login (noteDuo), so logging in for it says to approve the push."""
        if self.host: self.noteDuo(self.host, self.duo or self.DUO)

    # =====================================================================
    def start(self):
        """Send this computer's latest commit to the cluster if it does not have it, then submit the run as a batch job. Returns its runID at once,
        or None if it could not start (a warning says why); it is starting until Slurm runs the job."""
        import uuid
        self._jobToken = uuid.uuid4().hex[:8]
        return super().start()

    # =====================================================================
    def _configuration(self, profile):
        return {**super()._configuration(profile), "job": self._jobToken, "container": self.container,
                "slurm": {"partition": self.partition, "time": self.timeLimit, "cpus": self.cpus, "memory": self.memory, "account": self.account, "qos": self.qos}}

    # =====================================================================
    @classmethod
    def _resolveHost(cls, host, settingsName, *, warn=True):
        """The cluster's login node: host, else HOST (as this computer's user name). None if neither (a warning says so, unless warn is False)."""
        if host: return host
        if cls.HOST: return cls._login(cls.HOST)
        if warn: pglMessages.warning("Say which computer to run on: the cluster's login node (Computer, in the runner's settings, or host=...).")
        return None

    # =====================================================================
    @staticmethod
    def _jobName(record):
        """The name of a run's batch job (pgl-run<runID>-<token>), or None if it has none."""
        token = pglActionRunner._recordConfiguration(record).get("job")
        return f"pgl-run{record['runID']}-{token}" if token else None

    # =====================================================================
    @classmethod
    def _logLocation(cls, record):
        """Where the run's log is on the cluster: the path its process recorded as it started, else, once the run has ended (a job that
        failed before the run started in it, whose log says why), its batch job's (_jobLog). Not before: the cluster's login nodes are
        not asked over and over for the log of a job still waiting."""
        if record.get("logPath"): return record["logPath"]
        return cls._jobLog(record) if record.get("state") in cls.ENDED else None

    # =====================================================================
    @classmethod
    def _jobLog(cls, record):
        """The run's batch job's output on the cluster, relative to the home folder (_launch's ~/.pgl/runner/logs/run<runID>-<token>.log),
        which Slurm writes from the moment the job starts; None for a run with no job."""
        token = cls._recordConfiguration(record).get("job")
        return f"{cls.REMOTE_HOME}/logs/run{record['runID']}-{token}.log" if token else None

    # =====================================================================
    @classmethod
    def _lostDetails(cls, record):
        """How a lost run's batch job ended, asked of the cluster once, as the run is recorded as failed (_lostReason), over a connection
        already open (never logging in for it): Slurm's account of the job (sacct, from the last two weeks: its state, exit code and
        signal, and how long it ran; SLURM_ENDS) and the last LOST_LOG_LINES lines of its log. "" if the cluster cannot be asked."""
        host, name = cls._recordConfiguration(record).get("host"), cls._jobName(record)
        log = record.get("logPath") or cls._jobLog(record) or ""
        if not host or not name: return ""
        script = r'''
sacct -n -X -P -u "$(id -un)" --name="$1" -S "$(date -d '14 days ago' +%Y-%m-%d)" -o JobID,State,ExitCode,Elapsed 2>/dev/null | tail -n 1
echo "--pgl--"
[ -n "$2" ] && tail -c 8000 "$2" 2>/dev/null
exit 0
'''
        try:
            result = cls._remote(host, script, [name, log], timeout=30, interactive=False)
        except Exception:
            return ""
        account, _, tail = result.stdout.partition("--pgl--\n")
        parts, fields = [], account.strip().split("|")
        if len(fields) >= 4 and fields[0]:
            jobID, state, exitCode, elapsed = fields[:4]
            # e.g. "CANCELLED by 12345"; ExitCode is code:signal
            word = (state.split() or [""])[0]
            code, _, signal = exitCode.partition(":")
            notes = ([f"exit code {code}"] if code not in ("", "0") else []) + ([f"signal {signal}"] if signal not in ("", "0") else [])
            parts.append(f"Slurm: job {jobID} {cls.SLURM_ENDS.get(word, word.lower() or 'ended')}" + (f" after {elapsed}" if elapsed else "") + (f" ({', '.join(notes)})" if notes else "") + "."
                         + (f" {cls.SLURM_FIXES[word]}" if word in cls.SLURM_FIXES else ""))
        # progress bars rewrite their line (carriage returns): their last state
        lines = [line for line in (line.split("\r")[-1].rstrip() for line in tail.split("\n")) if line.strip()][-cls.LOST_LOG_LINES:]
        if lines: parts.append("Its log ends:\n" + "\n".join(lines))
        return "\n\n".join(parts)

    # =====================================================================
    @classmethod
    def _endedBeforeStart(cls, record):
        """Why a run is lost whose batch job ended before the run started in it: the job's log says."""
        location = cls._jobLog(record)
        where = f" Its log on {cls._clusterName(cls._recordConfiguration(record).get('host'))} says why: {location if location.startswith('/') else '~/' + location} (shown under Log here)." if location else ""
        return f"Its Slurm job ended before the run started in it: the job failed as it started, or was cancelled or stopped by Slurm.{where}"

    # =====================================================================
    def _launch(self, runID):
        """Submit the run as a batch job (sbatch): its script runs python -m pgl.pglActionRunner run in the container, from the commit's
        checkout, its output to ~/.pgl/runner/logs/run<runID>-<token>.log. How it reaches the database, with the run's own login, is in
        ~/.pgl/runner/logins/run<runID>-<token>.json (only its owner can read it), which the job deletes as it starts."""
        connection = self._connectionFor(self.host, self.settingsName, runID=runID, requireRunLogin=True)
        script = self._codePrelude(self._commit, container=self.container) + f"\nconnection={shlex.quote(connection)}\n" + r'''
commit="$1"; runID="$2"; job="pgl-run$2-$3"
cd "$runner/code/$commit" || exit 3
[ -f "$image" ] || { echo "The container $imageName is not on this cluster ($images): run Setup (in the runner's settings)."; exit 6; }
touch "$runner/code/$commit"
mkdir -p "$runner/logs"
# the run's login (sent in this script over SSH, never on a command line); files of jobs that never started are deleted after their logins expire
mkdir -p "$runner/logins" && chmod 700 "$runner/logins"
find "$runner/logins" -type f -mtime +15 -delete 2>/dev/null
login="$runner/logins/run$runID-$3.json"
(umask 077 && printf '%s\n' "$connection" > "$login") || exit 4
# the batch script (the same for every run: written whole, then moved into place, as others may submit meanwhile)
cat > "$runner/slurmRun.sh.$$" <<'PGL_RUN_END'
#!/bin/sh
# a pipeline run on a Slurm cluster (pglActionRunnerSlurm), as a batch job in its container: runner commit runID log settingsName image connectionFile
runner="$1"; image="$6"
cd "$1/code/$2" || exit 3
# marks the image used; not in scratch, where that would hold off its purge
case "$image" in "${SCRATCH:-/nonexistent}"/*) ;; *) touch "$image" 2>/dev/null;; esac
# the mark that the image is in use, made as the run was submitted, which the run removes as it ends (see _removeUnusedImages)
export PGL_RUNNER_INUSE="$1/inuse" PGL_RUNNER_COMMIT="$2" PGL_RUNNER_ENVIRONMENT="$(basename "$6" .sif)" PGL_RUNNER_IMAGE_MARK="$8"
# the node as Slurm and the GPUs' driver describe it (their programs are not in the container), for the run's record (pglExternalTools._machine)
[ -n "$SLURMD_NODENAME" ] && export PGL_NODE_FEATURES="$(scontrol show node "$SLURMD_NODENAME" -o 2>/dev/null | tr ' ' '\n' | sed -n 's/^ActiveFeatures=//p')"
[ -n "$CUDA_VISIBLE_DEVICES" ] && command -v nvidia-smi >/dev/null 2>&1 && export PGL_GPUS="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | paste -sd ';' -)"
''' + self._containerShell + r'''
pgl_exec_python -m pgl.pglActionRunner run "$3" --log "$4" ${5:+--settingsName "$5"} ${7:+--connection "$7"}
PGL_RUN_END
chmod +x "$runner/slurmRun.sh.$$" && mv -f "$runner/slurmRun.sh.$$" "$runner/slurmRun.sh"
log="$runner/logs/run$runID-$3.log"
# the image is in use from now until the job ends (waiting in the queue too), so Setup does not remove it (_removeUnusedImages)
using="$images/.using/$imageName--$job"
(umask 002 && mkdir -p "$images/.using" && touch "$using") || using=""
# partition, account and QOS only when given (else the cluster's defaults)
sbatch --parsable --job-name="$job" ${4:+--partition="$4"} ${9:+--account="$9"} ${10:+--qos="${10}"} --time="$5" --cpus-per-task="$6" --mem="$7" --output="$log" --open-mode=append --chdir="$HOME" \
    "$runner/slurmRun.sh" "$runner" "$commit" "$runID" "$log" "$8" "$image" "$login" "$using" || { rm -f "$login" ${using:+"$using"}; exit 5; }
'''
        result = self._remote(self.host, script, [self._commit, str(runID), self._jobToken, self.partition, self.timeLimit, str(self.cpus), self.memory, self.settingsName or "", self.account, self.qos], timeout=120)
        if result.returncode != 0:
            raise RuntimeError(f"Slurm did not take the job on {self.host}: {(result.stderr or result.stdout).strip() or f'exit status {result.returncode}'}")
        # the next look at the run lists the jobs afresh, with this one
        with self._slurmLock: self._slurmListings.pop(self.host, None)
        jobID = result.stdout.strip().split(";")[0]
        pglMessages.print(f"Run {runID} is Slurm job {jobID} on {self._clusterName(self.host)} (partition {self.partition or 'the default'}, container {self.container}); it starts when Slurm runs it.")

    # =====================================================================
    @classmethod
    def _slurmJobs(cls, host):
        """Your batch jobs on the cluster: (their states by job name, or None if Slurm could not be asked over a connection already open;
        when they were listed, time.monotonic()). One squeue serves every run for SLURM_CHECK_SECONDS, so Slurm is asked at most once a minute."""
        with cls._slurmLock:
            listing = cls._slurmListings.get(host)
            if listing is not None and time.monotonic() - listing[1] < cls.SLURM_CHECK_SECONDS: return listing
            try:
                result = cls._remote(host, 'squeue -h -u "$(id -un)" -o "%j %T"', timeout=20, interactive=False)
                states = dict(line.split(None, 1) for line in result.stdout.splitlines() if len(line.split()) == 2) if result.returncode == 0 else None
            except Exception:
                states = None
            listing = (states, time.monotonic())
            cls._slurmListings[host] = listing
            return listing

    # =====================================================================
    @classmethod
    def _alive(cls, record):
        """Whether the run's batch job is waiting or running, from Slurm's latest listing of your jobs (_slurmJobs); None if that cannot be told."""
        host, name = cls._recordConfiguration(record).get("host"), cls._jobName(record)
        if not host or not name: return None
        states, listedAt = cls._slurmJobs(host)
        if states is None: return None
        # an ended job can stay listed a little while (e.g. CANCELLED, COMPLETED, TIMEOUT): only waiting and running ones are alive
        if name in states: return states[name].strip() in cls.SLURM_ACTIVE
        # not listed: gone, unless it may have been submitted after the listing was made
        if (record.get("silenceSeconds") or 0) - (time.monotonic() - listedAt) < cls.SUBMIT_SECONDS: return None
        return False

    # =====================================================================
    @classmethod
    def _interrupt(cls, record):
        """Cancel the run's batch job if it is still waiting, or interrupt it (SIGINT, as Cancel does elsewhere) if it runs."""
        host, name = cls._recordConfiguration(record).get("host"), cls._jobName(record)
        if not host or not name: return False
        script = r'''
user="$(id -un)"
case "$(squeue -h -u "$user" -n "$1" -o %T)" in
    "") ;;
    PENDING|CONFIGURING) scancel --user="$user" --name="$1" && echo cancelled;;
    *) scancel --batch --signal=INT --user="$user" --name="$1" && echo interrupted;;
esac
'''
        try:
            result = cls._remote(host, script, [name], timeout=30)
        except Exception:
            return False
        with cls._slurmLock: cls._slurmListings.pop(host, None)
        return "cancelled" in result.stdout or "interrupted" in result.stdout

    # =====================================================================
    @classmethod
    def _slurmJob(cls, host, script, arguments, label, *, partition, time, cpus, memory, account="", qos="", onLogin=False):
        """Run a long script on the cluster as a Slurm batch job (login nodes are not for heavy work; partition, account and qos: ""
        for the cluster's defaults), showing its output here as it goes, read once a minute (SLURM_CHECK_SECONDS) with the job's state;
        returns its exit status (None if this stopped following it, e.g. Ctrl-C: it goes on there). onLogin: run it on the login node
        instead, in the background (for a download, on a cluster whose compute nodes cannot reach the internet)."""
        import time as clock
        token = f"setup-{os.getpid()}-{int(clock.time() * 1000)}"
        delimiter = "PGL_JOB_SCRIPT_END"
        if delimiter in script: raise ValueError(f"A job script must not contain {delimiter}.")
        # the job's script, and a batch script running it that records its exit status (a job stopped by Slurm records none)
        start = cls._remotePrelude + 'mkdir -p "$runner/jobs"; job="$runner/jobs/$1"; shift; partition="$1"; time="$2"; cpus="$3"; memory="$4"; account="$5"; qos="$6"; login="$7"; shift 7\n' + \
            f"cat > \"$job.sh\" <<'{delimiter}'\n{script}\n{delimiter}\n" + r'''
printf '#!/bin/sh\n/bin/sh "%s.sh" "$@"\necho $? > "%s.status"\n' "$job" "$job" > "$job.batch"
# on the login node: in the background, its process ID standing for the job's
if [ -n "$login" ]; then nohup /bin/sh "$job.batch" "$@" > "$job.log" 2>&1 < /dev/null & echo "$!"; exit 0; fi
sbatch --parsable --job-name="pgl-$(basename "$job")" ${partition:+--partition="$partition"} ${account:+--account="$account"} ${qos:+--qos="$qos"} \
    --time="$time" --cpus-per-task="$cpus" --mem="$memory" --output="$job.log" --chdir="$HOME" "$job.batch" "$@"
'''
        result = cls._remote(host, start, [token, partition or "", time, str(cpus), memory, account or "", qos or "", "yes" if onLogin else "", *arguments], timeout=120)
        jobID = result.stdout.strip().split(";")[0]
        if result.returncode != 0 or not jobID.isdigit():
            pglMessages.warning(f"{label} could not be {'started on the login node' if onLogin else 'submitted to Slurm'} on {host}: {(result.stderr or result.stdout).strip() or f'exit status {result.returncode}'}")
            return None
        log, place = f"~/{cls.REMOTE_HOME}/jobs/{token}.log", cls._clusterName(host)
        what = f"process {jobID} on the login node" if onLogin else f"Slurm job {jobID}"
        cls._noteSetupJob({"kind": "slurm", "host": host, "token": token, "jobID": jobID, "onLogin": bool(onLogin), "label": label})
        pglMessages.print(f"{label}: " + (f"{what}" if onLogin else f"{what} (partition {partition or 'the default'}, at most {time})") + f"; its log is {log} on {place}. Checking on it once a minute …")
        return cls._followSlurmJob(host, token, jobID, label, onLogin=onLogin)

    # =====================================================================
    @classmethod
    def _followSlurmJob(cls, host, token, jobID, label, *, onLogin=False):
        """Follow a job _slurmJob started (its log from the start), until it ends: see _slurmJob."""
        import time as clock
        log, place = f"~/{cls.REMOTE_HOME}/jobs/{token}.log", cls._clusterName(host)
        what = f"process {jobID} on the login node" if onLogin else f"Slurm job {jobID}"
        # the job's state: Slurm's, or (on the login node) RUNNING while its process is
        state = 'kill -0 "$2" 2>/dev/null && echo RUNNING' if onLogin else 'squeue -h -j "$2" -o %T 2>/dev/null'
        # (its state asked before its exit status, which is recorded before it ends, so one that ended is never taken for one that stopped)
        reader = cls._remotePrelude + f'job="$runner/jobs/$1"; {state}; echo "--pgl-state--"; cat "$job.status" 2>/dev/null; echo "--pgl--"; tail -c +"$3" "$job.log" 2>/dev/null; true'
        offset, said = 0, None
        # the log's last lines, shown again with a failure so why is right there
        import collections
        tail = collections.deque(maxlen=cls.FAILED_LOG_LINES)
        try:
            while True:
                clock.sleep(cls.SLURM_CHECK_SECONDS)
                try:
                    answer = cls._remote(host, reader, [token, jobID, str(offset + 1)], timeout=60)
                except Exception:
                    continue  # the connection dropped: the job goes on there; ask again
                if answer.returncode != 0 or "--pgl--" not in answer.stdout: continue  # not answered: ask again
                head, _, output = answer.stdout.partition("--pgl--\n")
                state, _, status = head.partition("--pgl-state--\n")
                status, state = status.strip(), state.strip()
                if output:
                    offset += len(output.encode("utf-8"))
                    # progress bars rewrite their line (carriage returns): their last state
                    for line in output.splitlines():
                        line = line.split("\r")[-1].rstrip()
                        if line: pglMessages.print(f"  {line}")
                        if line: tail.append(line)
                if state and state != said:
                    pglMessages.print(f"  ({what}: {'waiting in the queue' if state == 'PENDING' else state.lower()})")
                    said = state
                if status:
                    code = int(status) if status.lstrip("-").isdigit() else 1
                    cls._noteSetupJob(None)
                    # a failure as a warning (red in a window), what happened on its own line
                    if code == 0: pglMessages.print(f"{label}: done.")
                    else: pglMessages.warning(f"{label} failed (exit status {code}).\n\n" + cls._logEnd(tail, log, place))
                    return code
                if not state:
                    cls._noteSetupJob(None)
                    pglMessages.print(f"{label}: {what} ended without finishing (" + ("stopped or killed" if onLogin else "stopped at its time limit, cancelled, or failed") + f"): see {log} on {place}.")
                    return 1
        except KeyboardInterrupt:
            pglMessages.print(f"Stopped following it here; {what} goes on on {place} (log {log}). Run Setup again once it has finished.")
            return None

    # =====================================================================
    @classmethod
    def _followNotedJob(cls, note):
        """Follow a job the last Setup noted (_noteSetupJob) and was killed while it went on (a Slurm job, or a download on the login
        node), until it ends. Returns its exit status."""
        if note.get("kind") != "slurm": return super()._followNotedJob(note)
        host, label = note.get("host"), note.get("label") or "A job"
        pglMessages.print(f"The last Setup stopped while {label[0].lower() + label[1:]} was going on on {cls._clusterName(host)}: following it until it ends …")
        return cls._followSlurmJob(host, note.get("token"), note.get("jobID"), label, onLogin=bool(note.get("onLogin")))

    # =====================================================================
    # Setting up the cluster
    # =====================================================================
    @classmethod
    def setup(cls, host=None, settingsName=None, *, ask=True, partition=None, container=None, account="", qos="", loginPull=False, **options):
        """pglActionRunnerContainer's setup(), the container downloaded as a Slurm batch job in partition (with account and qos when
        given; login nodes are not for heavy work), or on the login node with loginPull (for a cluster whose compute nodes cannot reach
        the internet), into the group's home (shared with the group), else scratch, else the Run folder. Returns whether it is ready."""
        return super().setup(host, settingsName, ask=ask, container=container, partition=partition or cls.partition.default_value, account=account, qos=qos,
                             loginPull=loginPull, **options)

    # =====================================================================
    @classmethod
    def _pullImage(cls, host, commit, container, facts, *, partition="", account="", qos="", loginPull=False, **options):
        """Download the container's image (_pullScript) as a Slurm batch job, or on the login node with loginPull. Returns its exit status (None: not followed to its end)."""
        pglMessages.print(f"  The {container} container goes in {facts.get('images')} on {cls._clusterName(host)}: downloading it takes a few minutes, longer with FreeSurfer"
                          + (", on the login node." if loginPull else "."))
        return cls._slurmJob(host, cls._pullScript(commit, container), [cls._imageReference(commit, container)], f"Downloading the {container} container",
                             partition=partition, time=cls.PULL_TIME, cpus=cls.PULL_CPUS, memory=cls.PULL_MEMORY, account=account, qos=qos, onLogin=loginPull)

    # =====================================================================
    @classmethod
    def _unmarkedRuns(cls, host, marked):
        """PGL jobs waiting or running in Slurm without a mark that their image is in use (submitted before runs made them), as one may
        need an older image: (whether Slurm could be asked, their names)."""
        states, _ = cls._slurmJobs(host)
        if states is None: return False, []
        return True, sorted(name for name, state in states.items() if name.startswith("pgl-run") and state.strip() in cls.SLURM_ACTIVE and name not in marked)

    # =====================================================================
    @classmethod
    def _moreFactsScript(cls, host):
        """Whether sbatch is there, and (at most every PARTITION_SECONDS) the partitions this user can use and the cluster's default."""
        known = cls._partitions.get(host)
        script = "command -v sbatch >/dev/null 2>&1 && echo slurm=yes\n"
        if known is not None and time.monotonic() - known[1] < cls.PARTITION_SECONDS: return script
        return script + 'echo "partitions=$(sinfo -h -o %R 2>/dev/null | sort -u | tr "\\n" " ")"\n' + 'echo "defaultPartition=$(sinfo -h -o %P 2>/dev/null | sed -n "s/[*]$//p" | head -n 1)"\n'

    # =====================================================================
    @classmethod
    def _moreFacts(cls, host, facts):
        """The partitions: as just listed (kept for PARTITION_SECONDS), else as listed before."""
        if facts.get("partitions", "").strip(): cls._partitions[host] = ({"partitions": facts["partitions"], "defaultPartition": facts.get("defaultPartition", "")}, time.monotonic())
        else:
            known = cls._partitions.get(host)
            if known is not None: facts.update(known[0])

    # =====================================================================
    # how busy a partition is (Slurm; "": the cluster's default), your jobs, and the space where the runner keeps things (scratch: the
    # cache; the group's home or scratch: images; home: the runner folder), and quotas where the cluster says them (Sherlock's sh_quota),
    # as KEY=value lines
    _loadScript = r"""p="$1"
[ -n "$p" ] || p="$(sinfo -h -o %P 2>/dev/null | sed -n 's/[*]$//p' | head -n 1)"
echo "partition=$p"
echo "cpus=$(sinfo -p "$p" -h -o %C 2>/dev/null | head -n 1)"
echo "nodes=$(sinfo -p "$p" -h -o '%D %t' 2>/dev/null | awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')"
echo "running=$(squeue -p "$p" -h -t R 2>/dev/null | wc -l | tr -d ' ')"; echo "waiting=$(squeue -p "$p" -h -t PD 2>/dev/null | wc -l | tr -d ' ')"
squeue -u "$(id -un)" -h -o '%i|%T|%M|%P|%j' 2>/dev/null | head -n 10 | sed 's/^/job=/'
space() { [ -n "$2" ] && df -P -k "$2" 2>/dev/null | awk -v l="$1" -v d="$2" 'NR == 2 {print "space=" l "|" d "|" $2 * 1024 "|" $4 * 1024}'; }
runFolder="$HOME/.pgl/runner"; [ -L "$runFolder" ] && runFolder="$(readlink -f "$runFolder")"; [ -d "$runFolder" ] || runFolder="$HOME"
space "scratch: the data cache" "$SCRATCH"; space "the group's home: containers" "$GROUP_HOME"; space "the Run folder: PGL's code and logs" "$runFolder"
command -v sh_quota >/dev/null 2>&1 && sh_quota 2>/dev/null | sed 's/^/quota=/'
exit 0
"""

    @classmethod
    def _slurmLoad(cls, host, partition=""):
        """How busy partition ("": the cluster's default) is on the cluster (host, its login node, as a run logs in), with your jobs and the
        space where the runner keeps things: (summary, details, notices) as pglActionRunnerSSH._loadReport gives them. Raises OSError if
        it cannot be asked."""
        result = cls._remote(host, cls._loadScript, [partition or ""], timeout=60)
        if "partition=" not in result.stdout: raise OSError((result.stderr or "").strip() or f"exit status {result.returncode}")
        facts, jobs, spaces, quota = {}, [], [], []
        for line in result.stdout.splitlines():
            key, _, value = line.partition("=")
            if key == "job": jobs.append(value.split("|"))
            elif key == "space": spaces.append(value.split("|"))
            # sh_quota colours its bars with terminal codes (ESC[1m, ESC[38;5;2m, ...) even when not printing to a terminal
            elif key == "quota": quota.append(re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", value))
            elif key: facts[key] = value.strip()
        size, notices, lines = cls._bytesText, [], []
        partition, place = facts.get("partition") or partition or "?", cls._clusterName(host)
        allocated, idle, other, total = ([int(part) for part in facts.get("cpus", "").split("/")] + [0, 0, 0, 0])[:4] if re.fullmatch(r"\d+/\d+/\d+/\d+", facts.get("cpus", "")) else (None,) * 4
        if total: lines.append(f"CPUs: {allocated} of {total} in use ({allocated / total * 100:.0f}%), {idle} idle")
        if facts.get("nodes"): lines.append(f"Nodes: {facts['nodes']}")
        lines.append(f"Jobs: {facts.get('running', '?')} running, {facts.get('waiting', '?')} waiting")
        lines.append("Your jobs: " + ("none" if not jobs else ""))
        lines += [f"  {job[0]} {job[4] if len(job) > 4 else ''}: {job[1].lower() if len(job) > 1 else ''} for {job[2] if len(job) > 2 else '?'} ({job[3] if len(job) > 3 else ''})" for job in jobs]
        space = []
        for entry in spaces:
            label, where, whole, free = (entry + ["", "", "", ""])[:4]
            try: space.append(f"{where} ({label}): {size(float(free))} free of {size(float(whole))}")
            except ValueError: pass
        # the heading only above lines with something in them (sh_quota can print only blank lines, as it did on Sherlock)
        quota = [line for line in quota if line.strip()]
        if quota: space += ["Quotas (sh_quota):"] + [f"  {line}" for line in quota]
        if total and idle == 0: notices.append((f"Every CPU in {partition} is in use, so a run there now will wait in the queue until some are free.", "warning"))
        summary = f"{place}, partition {partition}: " + (f"{allocated / total * 100:.0f}% of its CPUs in use, " if total else "") + f"{facts.get('waiting', '?')} jobs waiting" + \
                  (": a run now would be queued." if total and idle == 0 else ".")
        details = "\n".join([f"Computer: {host} ({place}: runs go to compute nodes of {partition} through Slurm, not to this login node)", ""] + lines + ([""] + space if space else []))
        return summary, details, notices

    # =====================================================================
    @classmethod
    def _shellChecks(cls, host, commit, facts, partition=None, account="", qos="", **options):
        """pglActionRunnerSSH's checks, and Slurm's (the partition, when given; else the cluster's default), and DATA_NOTE (Sherlock: not
        for high-risk data)."""
        checks = super()._shellChecks(host, commit, facts, **options)
        partitions, default = facts.get("partitions", "").split(), facts.get("defaultPartition", "")
        extra = "".join(f", {label} {value}" for label, value in (("account", account), ("QOS", qos)) if value)
        if not facts.get("slurm"): checks.append((False, "Slurm", "sbatch was not found", f"Runs on a Slurm cluster are Slurm batch jobs: is {host.rpartition('@')[2]} one's login node?"))
        elif partition and partition not in partitions:
            checks.append((False, "Slurm", f"there is no partition {partition!r} for you (yours: {', '.join(partitions) or 'none found'})", "Choose one of those (Partition, in the runner's settings)."))
        elif partition: checks.append((True, "Slurm", f"partition {partition}{extra}", None))
        else: checks.append((True, "Slurm", (f"the default partition, {default}" if default else "the default partition") + extra + (f" (yours: {', '.join(partitions)})" if partitions else ""), None))
        if cls.DATA_NOTE: checks.append((None, "Data", *cls.DATA_NOTE))
        return checks

###########################################################################
# A run on Stanford's Sherlock cluster: the Slurm runner, with Sherlock filled in
###########################################################################
class pglActionRunnerSherlock(pglActionRunnerSlurm):
    """Run a saved pipeline on a session on Stanford's Sherlock cluster: pglActionRunnerSlurm, with Sherlock's login nodes, its Duo, its
    normal partition and its quotas (sh_quota) filled in, so its settings show only the partition, time limit, CPUs, memory and container.

    Sherlock is reached over SSH with a SUNet ID and password, and Duo. Store the password in the runner's settings
    (pgl.actionRunnerSettings(), Runs on: Sherlock, Password: Store in keychain), which logs in once (approve the Duo push on your
    phone) and saves it in this computer's keychain. Later logins use it, with a Duo push each time; a login's connection stays open
    for 12 hours, so a day's work needs one push. Containers go in your group's home ($GROUP_HOME/pgl/images, shared with your group),
    the data cache in $SCRATCH/pgl/cache. Sherlock is not approved for high-risk data (PHI): run only on de-identified data.

    Example:
        pglActionRunnerSherlock.verify("jdoe@login.sherlock.stanford.edu", settingsName="lagavulin", partition="normal", container="PGL with FreeSurfer")
        pglActionRunnerSherlock.setup("jdoe@login.sherlock.stanford.edu", settingsName="lagavulin", container="PGL with FreeSurfer")
        pglActionRunnerSherlock(pipeline="GLM Pipeline", sessionID=31, host="jdoe@login.sherlock.stanford.edu", settingsName="lagavulin", timeLimit="4:00:00").start()
    """
    RUNNER = "sherlock"
    HOST = "login.sherlock.stanford.edu"
    PASSWORD_REQUIRED = True
    DUO = True
    CLUSTER = "Sherlock"
    # in a fix's buttons
    PLACE_NAME = "Sherlock"
    KEY_NOTE = ("Log in to Sherlock itself, not into the container: the container runs run in uses your home folder on Sherlock, so the "
                "key and SSH settings made there are the ones runs use.")
    DATA_NOTE = ("Sherlock is not approved for high-risk data (PHI)", "Run only on de-identified data.")
    partition = Unicode("normal", help="Slurm partition the job runs in (e.g. normal, or your group's)")


###########################################################################
# A run on another computer reached over SSH, in a container
###########################################################################
class pglActionRunnerSSHContainer(pglActionRunnerContainer):
    """Run a saved pipeline on a session on another computer reached over SSH (as pglActionRunnerSSH does), in a container (Apptainer;
    Linux), so nothing but Apptainer is installed there: the runner settings' Run in a container, for SSH. What runs need there is what
    a Slurm cluster's runs need (pglActionRunnerContainer): this computer's latest commit with its checkout, and the container chosen
    (containers()), which setup() downloads into the Run folder (~/.pgl/runner/images) as a job of its own there; tools come only with
    the container. start() starts the run at once, as a process of its own there (nohup, so it goes on when the SSH connection ends):
    the container, whose Python runs `python -m pgl.pglActionRunner run <runID>` from the commit's checkout, handed how to reach the
    database (with a login of its own for the run, pglAccounts._createRunLogin) in a file only you can read, which it deletes as it
    starts. Its output goes to ~/.pgl/runner/logs/run<runID>.log there; whether it is alive and Cancel go by its process, as for
    pglActionRunnerSSH.

    Example:
        pglActionRunnerSSHContainer.setup("gru@luxardo.stanford.edu", settingsName="lagavulin", container="PGL with FreeSurfer")
        pglActionRunnerSSHContainer(pipeline="GLM Pipeline", sessionID=31, host="gru@luxardo.stanford.edu", settingsName="lagavulin", container="PGL").start()
    """
    RUNNER = "sshContainer"

    # =====================================================================
    def _configuration(self, profile):
        return {**super()._configuration(profile), "container": self.container}

    # =====================================================================
    def _runOptions(self):
        return {"container": self.container}

    # =====================================================================
    def _launch(self, runID):
        """Start the run there in its container, as a process of its own (nohup): runner/containerRun.sh runs Python in the container
        (_containerShell) from the commit's checkout, its output to ~/.pgl/runner/logs/run<runID>.log, handed how to reach the database in
        ~/.pgl/runner/logins/run<runID>.json (only its owner can read it), which the run deletes as it starts. Its image is marked in use
        until it ends (see _removeUnusedImages)."""
        connection = self._connectionFor(self.host, self.settingsName, runID=runID, requireRunLogin=True)
        script = self._codePrelude(self._commit, container=self.container) + f"\nconnection={shlex.quote(connection)}\n" + r"""
commit="$1"; runID="$2"; settingsName="$3"
cd "$runner/code/$commit" || exit 3
[ -n "$apptainer" ] || { echo "Apptainer was not found on $(hostname): run Setup (in the runner's settings)."; exit 2; }
[ -f "$image" ] || { echo "The container $imageName is not there ($images): run Setup (in the runner's settings)."; exit 6; }
touch "$runner/code/$commit"
mkdir -p "$runner/logs"
# the run's login (sent in this script over SSH, never on a command line); files of runs that never started are deleted after their logins expire
mkdir -p "$runner/logins" && chmod 700 "$runner/logins"
find "$runner/logins" -type f -mtime +15 -delete 2>/dev/null
login="$runner/logins/run$runID.json"
(umask 077 && printf '%s\n' "$connection" > "$login") || exit 4
# the image is in use from now until the run ends, so Setup does not remove it (_removeUnusedImages)
using="$images/.using/$imageName--run$runID"
(umask 002 && mkdir -p "$images/.using" && touch "$using") || using=""
export PGL_RUNNER_INUSE="$runner/inuse" PGL_RUNNER_COMMIT="$commit" PGL_RUNNER_ENVIRONMENT="$imageName" PGL_RUNNER_IMAGE_MARK="$using"
# the script that runs a run in its container (the same for every run: written whole, then moved into place, as others may start runs meanwhile)
cat > "$runner/containerRun.sh.$$" <<'PGL_RUN_END'
#!/bin/sh
# a pipeline run on another computer in its container (pglActionRunnerSSHContainer): runner image, then the run's arguments
runner="$1"; image="$2"; shift 2
cd "$runner/code/$PGL_RUNNER_COMMIT" || exit 3
""" + self._containerShell + r"""
pgl_exec_python -m pgl.pglActionRunner run "$@"
PGL_RUN_END
chmod +x "$runner/containerRun.sh.$$" && mv -f "$runner/containerRun.sh.$$" "$runner/containerRun.sh"
log="$runner/logs/run$runID.log"
nohup /bin/sh "$runner/containerRun.sh" "$runner" "$image" "$runID" --log "$log" ${settingsName:+--settingsName "$settingsName"} --connection "$login" > "$log" 2>&1 < /dev/null &
echo "started $!"
"""
        result = self._remote(self.host, script, [self._commit, str(runID), self.settingsName or ""], timeout=120)
        if result.returncode != 0 or "started" not in result.stdout:
            raise RuntimeError(f"it did not start on {self.host}: {(result.stderr or result.stdout).strip() or f'exit status {result.returncode}'}")
        pglMessages.print(f"Run {runID} started on {self.host} in the container {self.container}.")


###########################################################################
# A run on this computer, in a container
###########################################################################
class pglActionRunnerLocalContainer(pglActionRunnerSSHContainer):
    """Run a saved pipeline on a session on this computer in a container (Apptainer), so nothing but Apptainer is installed here: the
    runner settings' Run in a container, for This computer. Linux on x86-64 only (Apptainer runs only on Linux, and PGL's containers are
    built for x86-64). Everything is as for pglActionRunnerSSHContainer, with this computer as the other one: its shell scripts run here
    (/bin/sh) rather than over SSH, and commits go to the runner repository in ~/.pgl/runner (git push to a folder). So runs use this
    computer's latest commit (its checkout in ~/.pgl/runner/code), setup() downloads the container chosen into ~/.pgl/runner/images, and
    a run is a process of its own (nohup), handed how to reach the database, its output in ~/.pgl/runner/logs/run<runID>.log. Whether it
    is alive, Cancel and its log are asked here, and only here: another computer showing the run goes by its heartbeat and stored log.

    Example:
        pglActionRunnerLocalContainer.setup(settingsName="lagavulin", container="PGL")
        pglActionRunnerLocalContainer(pipeline="GLM Pipeline", sessionID=31, settingsName="lagavulin", container="PGL").start()
    """
    RUNNER = "localContainer"
    UNCOMMITTED_NOTE = ("Runs in a container here use the last commit ({commit}), from a checkout of their own, so they do not have these changes. "
                        "If these are required to run the actions in this pipeline, commit them.")
    # its run box and Verify name it so (its host name is what its runs record as their host)
    PLACE_NAME = "this computer"

    # =====================================================================
    @staticmethod
    def _here():
        """This computer's name, as runs record it (socket.gethostname()): the host this runner runs on, whose scripts run here."""
        return socket.gethostname()

    # =====================================================================
    @classmethod
    def _resolveHost(cls, host, settingsName, *, warn=True):
        """This computer (_here), if it can run containers (Linux on x86-64); else None, saying why (unless warn is False)."""
        import platform
        system, machine = platform.system(), platform.machine().lower()
        if system in cls.CONTAINER_SYSTEMS and machine in cls.CONTAINER_MACHINES: return cls._here()
        if warn:
            what = f"it runs {'macOS' if system == 'Darwin' else system}" if system not in cls.CONTAINER_SYSTEMS else f"it has {machine} processors, and PGL's containers are built for x86-64 only"
            pglMessages.warning(f"Runs on this computer cannot run in a container: {what}.\n\nContainers (Apptainer) run only on Linux computers with Intel or AMD processors. "
                                "Untick Run in a container (in the runner's settings) to run in this computer's own environment, or run on a Linux computer reached over SSH.")
        return None

    # =====================================================================
    @classmethod
    def _remote(cls, host, script, arguments=(), *, timeout=None, interactive=True, raw=False):
        """Run a shell script with arguments here (/bin/sh, from the home folder, in a session of its own so what it leaves running goes on
        when this program quits) when host is this computer, as pglActionRunnerSSH runs it over SSH on another; else over SSH (e.g. adding
        a key on the database's server). The environment is this program's, without its Python's and conda's settings (PYTHONPATH,
        CONDA_PREFIX, ...), as a login over SSH would not have them."""
        if host != cls._here(): return super()._remote(host, script, arguments, timeout=timeout, interactive=interactive, raw=raw)
        environment = {name: value for name, value in os.environ.items() if not name.startswith(("PYTHON", "CONDA_", "_CE_")) and name not in ("VIRTUAL_ENV", "MPLBACKEND")}
        result = subprocess.run(["/bin/sh", "-s", "--", *arguments], input=script.encode(), capture_output=True, cwd=str(Path.home()), env=environment,
                                start_new_session=True, timeout=timeout or cls.SSH_TIMEOUT_SECONDS, check=False)
        stdout, stderr = result.stdout.decode("utf-8", errors="replace"), result.stderr.decode("utf-8", errors="replace")
        # (as over SSH without raw: carriage returns, e.g. progress bars, as new lines)
        if not raw: stdout, stderr = stdout.replace("\r\n", "\n").replace("\r", "\n"), stderr.replace("\r\n", "\n").replace("\r", "\n")
        return subprocess.CompletedProcess(result.args, result.returncode, stdout, stderr)

    # =====================================================================
    @classmethod
    def _pushTarget(cls, host):
        """Where commits are sent (git push): the runner repository in this computer's ~/.pgl/runner."""
        return str(Path.home() / cls.REMOTE_HOME / "pgl.git")

    # =====================================================================
    @classmethod
    def _shellChecks(cls, host, commit, facts, **options):
        """pglActionRunnerSSH's, the first naming this computer's system rather than an SSH login."""
        checks = super()._shellChecks(host, commit, facts, **options)
        return [(ok, "System" if what == "SSH" else what, found, fix) for ok, what, found, fix in checks]

    # =====================================================================
    # Whether a run is alive, Cancel and its log: only on this computer (another computer showing the run goes by its heartbeat)
    # =====================================================================
    @classmethod
    def _alive(cls, record):
        if cls._recordConfiguration(record).get("host") != cls._here(): return None
        return super()._alive(record)

    # =====================================================================
    @classmethod
    def _interrupt(cls, record):
        if cls._recordConfiguration(record).get("host") != cls._here(): return False
        return super()._interrupt(record)

    # =====================================================================
    @classmethod
    def _readLog(cls, record, maxBytes=16000):
        if cls._recordConfiguration(record).get("host") != cls._here(): return None
        return super()._readLog(record, maxBytes)


###########################################################################
# Where runs run: runner settings (pgl.actionRunnerSettings())
###########################################################################
class pglActionRunnerSettings(pglTraitSettings):
    """Settings for one place pipeline runs run: this computer, another computer reached over SSH (e.g. the database's server),
    Stanford's Sherlock cluster, or another Slurm cluster. Edit them with pgl.actionRunnerSettings(), which saves them in ~/.pgl/actionRunners; the database
    viewer's Run on lists them, the default first. runner() makes the runner they describe:

        pgl.getActionRunnerSettings("Sherlock").runner(pipeline="GLM Pipeline", sessionID=31, settingsName="lagavulin").start()

    A computer reached without an SSH key (Sherlock always) needs its login password: Store in keychain logs in with it (approving
    Duo, for Sherlock or a Slurm cluster with Duo ticked) and saves it in this computer's keychain, never in these settings. Verify checks the place is ready for
    runs, and Setup makes or installs what is missing there (in a process of its own, which pressing Setup again shows), each in a window that shows what they find.
    """
    # its dialog comes in front but does not stay there (nor do the logs and prompts opened from it), so other windows can be brought
    # in front of them (_pglTraitsDialog)
    dialogStaysOnTop = False
    LOCAL, SSH, SHERLOCK, SLURM = "This computer", "SSH", "Sherlock", "Slurm"
    REMOTE, CLUSTERS = [SSH, SHERLOCK, SLURM], [SHERLOCK, SLURM]
    name = Unicode("This computer", traitDisplayName="Name", help="Name of these runner settings, as the database viewer's Run on lists them")
    runsOn = Enum([LOCAL, SSH, SHERLOCK, SLURM], default_value=LOCAL, traitDisplayName="Runs on", help="Where runs run: this computer (a process of its own, which goes on if the program that started it quits), another computer reached over SSH (e.g. the database's server, where runs go on whatever happens to this computer), Stanford's Sherlock cluster, or another Slurm cluster (both as Slurm batch jobs in a container)")
    # each field shows only for the places it applies to (contingentHide): Computer and Password for SSH and the clusters, Login name for
    # SSH and Slurm, SUNet ID (the same login name, under Sherlock's name for it) for Sherlock, the Slurm fields for both clusters, and
    # Duo, Account, QOS and where containers are downloaded for Slurm (Sherlock's are filled in: pglActionRunnerSherlock)
    host = Unicode("", traitDisplayName="Computer", contingentOn="runsOn", contingentValues=REMOTE, contingentHide=True, help="The computer runs run on, reached over SSH: a host name, or user@host. Empty: for SSH, the database's server (its SSH server); for Sherlock, login.sherlock.stanford.edu (filled in when Sherlock is chosen). For Slurm, the cluster's login node (required)")
    username = Unicode("", traitDisplayName="Login name", contingentOn="runsOn", contingentValues=[SSH, SLURM], contingentHide=True, help="Who logs in there. Empty: the user in Computer, if it names one, else your user name on this computer")
    sunetID = Unicode("", property="username", serialize=False, traitDisplayName="SUNet ID", contingentOn="runsOn", contingentValues=[SHERLOCK], contingentHide=True, help="Your SUNet ID, the name you log in to Sherlock with (the part of your Stanford email before the @). Filled in with your user name on this computer when Sherlock is chosen; change it if your SUNet ID is different")
    # Store in keychain logs in in a window beside the dialog (buttonWindow; Duo comes up as a dialog there, see pglMessages.attention), saying whether the password worked; the empty field says when one was saved (placeholderFunction)
    password = Unicode("", traitDisplayName="Password", hasSetButton=True, buttonFunction="storePassword", buttonLabel="Store in keychain", isPassword=True, transientInput=True, buttonWindow=True, buttonNoticeFunction="passwordNotice", buttonResultLabels=["Password verified and saved", "Password not saved"], placeholderFunction="passwordHint", placeholderOn=["runsOn", "host", "username", "databaseSettings"], contingentOn="runsOn", contingentValues=REMOTE, contingentHide=True, help="The login password (Sherlock: your SUNet password), for a computer reached without an SSH key. Store in keychain logs in with it (for Sherlock, or Slurm with Duo ticked, approve the Duo push on your phone) and, once that works, saves it in this computer's keychain; it is never saved in these settings. Unsubmitted input is discarded. Cancel does not undo a successful keychain write.")
    duo = Bool(False, traitDisplayName="Duo", contingentOn="runsOn", contingentValues=[SLURM], contingentHide=True, help="Tick if logging in to the cluster asks for Duo (a push to approve on your phone): logins then say to approve it, and wait for it")
    container = Unicode(pglActionRunnerSlurm.DEFAULT_CONTAINER, choicesFunction="containerChoices", traitDisplayName="Container", contingentOn="runsOn", contingentValues=CLUSTERS, contingentHide=True, help="What runs on the cluster run in, so nothing is installed there: PGL's environment (with dcm2niix, GLMsingle and REMoDNaV) and AFNI (PGL), the same with FreeSurfer (PGL with FreeSurfer, a larger download), or one made with Make container (container/containers.json lists them). MATLAB is in none. Setup downloads the one chosen")
    # Run in a container, for this computer or another over SSH (Sherlock's runs always do): ticking it in the dialog (editFunction, not
    # as settings are loaded or saved) checks that computer is Linux with Apptainer (checkContainer), saying what to do if not; then the
    # Container (the same setting as Sherlock's) and where it is kept
    runInContainer = Bool(False, traitDisplayName="Run in a container", editFunction="checkContainer", contingentOn="runsOn", contingentValues=[LOCAL, SSH], contingentHide=True, help="Run in a container (PGL's environment and the external tools of the Container chosen, as runs on Sherlock do), so nothing but Apptainer is installed there. Linux only: ticking it checks that the computer runs Linux with Apptainer, and says what to do if not")
    runContainer = Unicode("", property="container", serialize=False, choicesFunction="containerChoices", traitDisplayName="Container", contingentOn=["runsOn", "runInContainer"], contingentValues={"runsOn": [LOCAL, SSH]}, contingentHide=["runsOn", "runInContainer"], help="What runs run in there: PGL's environment and the external tools this container has (container/containers.json lists them; Make container makes more). Setup downloads it")
    # where runs keep their files there (code, environments or containers, logs, data cache): what ~/.pgl/runner is there, read by asking
    # (not saved here); choosing another folder moves them (pglActionRunnerSSH._moveRunFolder)
    runFolder = Unicode("", serialize=False, hasSetButton=True, buttonFunction="chooseRunFolder", buttonLabel="Choose…", textReadOnly=True, placeholderFunction="runFolderHint", placeholderOn=["runsOn", "host", "username"], traitDisplayName="Run folder", contingentOn="runsOn", contingentValues=[LOCAL, SSH, SHERLOCK, SLURM], contingentHide=True, help="Where runs keep their files on the computer they run on: over SSH, PGL's code, the runs' environment or container (about 10 GB with FreeSurfer), logs and the data cache; on this computer, the data cache and temporary files; on a cluster, PGL's code and logs (the data cache goes in scratch, containers in the group's home). On a cluster it offers the group's home and Oak, never scratch, whose purge would break PGL's code. Choose… looks at that computer's disks and asks: the home folder (~/.pgl/runner), a folder on a larger disk, or any folder found with Browse…, with a link to it in the home folder (e.g. ~/data/pgl). What is there now moves, and ~/.pgl/runner then points to it")
    # Partition's gray text names the cluster's default and the others, once Verify or Check load has asked Slurm (partitionHint)
    partition = Unicode("", section="Slurm", traitDisplayName="Partition", placeholderFunction="partitionHint", placeholderOn=["runsOn", "host", "username"], contingentOn="runsOn", contingentValues=CLUSTERS, contingentHide=True, help="Slurm partition runs' batch jobs run in (e.g. normal, or your group's). Empty: the cluster's default. Verify lists the partitions you can use")
    account = Unicode("", traitDisplayName="Account", contingentOn="runsOn", contingentValues=[SLURM], contingentHide=True, help="The Slurm account runs' batch jobs are charged to (sbatch --account), on clusters that ask for one. Empty: your default")
    qos = Unicode("", traitDisplayName="QOS", contingentOn="runsOn", contingentValues=[SLURM], contingentHide=True, help="The Slurm quality of service for runs' batch jobs (sbatch --qos), on clusters that use them. Empty: the partition's default")
    timeLimit = Unicode("12:00:00", traitDisplayName="Time limit", pattern=r"([0-9]+-)?[0-9]{1,3}(:[0-9]{2}){0,2}", patternHint="a time like 2:00:00, or 1-00:00:00 for a day", contingentOn="runsOn", contingentValues=CLUSTERS, contingentHide=True, help="Longest a run's batch job may run (Slurm --time, e.g. 2:00:00, or 1-00:00:00 for a day); Slurm stops it then")
    cpus = Int(4, min=1, traitDisplayName="CPUs", contingentOn="runsOn", contingentValues=CLUSTERS, contingentHide=True, help="CPUs for a run's batch job (Slurm --cpus-per-task)")
    memory = Unicode("32G", traitDisplayName="Memory", pattern=r"[0-9]+[KMGT]?", patternHint="an amount like 32G", contingentOn="runsOn", contingentValues=CLUSTERS, contingentHide=True, help="Memory for a run's batch job (Slurm --mem, e.g. 16G)")
    loginPull = Bool(False, traitDisplayName="Download containers on the login node", contingentOn="runsOn", contingentValues=[SLURM], contingentHide=True, help="Setup downloads the container on the login node instead of in a batch job: for clusters whose compute nodes cannot reach the internet. Leave it off where they can, as login nodes are not for heavy work")
    # the database Verify and Setup check with (and, for SSH with no computer given, whose server runs run on); runs use the database they are started from
    databaseSettings = Unicode("", section="Verify and Setup", choicesFunction="databaseSettingsChoices", choicesOn=["runsOn"], traitDisplayName="Database", help="The database Verify and Setup check runs can reach from there: its server and files (and, for Sherlock, that a run can log in to it). For another computer or a cluster, only a database reached over SSH (databasePath ssh://...) can be reached, so only those are listed. For SSH with no Computer given, runs run on this database's server. Runs themselves always use the database they are started from")
    verifyButton = Bool(False, isButton=True, fieldWidth=True, buttonStyle="field", runFunction="verify", titleFunction="runWindowTitle", resultLabels=["Ready for runs", "Not ready for runs: press Setup to fix what it can"], traitDisplayName="Verify", help="Check this place is ready for runs, in a window that shows what it finds and what to do about anything missing")
    setupButton = Bool(False, isButton=True, fieldWidth=True, buttonStyle="field", runFunction="setup", titleFunction="runWindowTitle", resultLabels=["Ready for runs", "Still not ready for runs: see the red lines above"], labelFunction="setupButtonLabel", closeAsks=False, traitDisplayName="Setup", help="Make or install what runs need there, then Verify, in a window that shows what it does. It runs in a process of its own, so closing the window or the database viewer does not stop it; while it runs, this button says Show setup and shows it again")

    # =====================================================================
    @classmethod
    def starters(cls):
        """The settings there are before any are saved: this computer (the default), and the server of each database reached over SSH,
        named after the database (e.g. lagavulin)."""
        return [cls(name="This computer", runsOn=cls.LOCAL, isDefault=True)] + [cls(name=name, runsOn=cls.SSH, databaseSettings=name) for name in cls._databaseNames(sshOnly=True)]

    # =====================================================================
    @observe("runsOn")
    def _fillDefaults(self, change):
        """Choosing Sherlock fills in what is empty: its login computer, your user name on this computer as your SUNet ID (to change if
        yours differs), and its normal partition. Leaving Sherlock clears its login computer, which another place would not use."""
        # a database runs there can reach (another computer or a cluster: only one reached over SSH)
        names = self.databaseSettingsChoices()
        if names and self.databaseSettings not in names: self.databaseSettings = names[0]
        if change["new"] == self.SHERLOCK:
            if not self.host.strip(): self.host = pglActionRunnerSherlock.HOST
            if not self.username.strip(): self.username = getpass.getuser()
            if not self.partition.strip(): self.partition = pglActionRunnerSherlock.partition.default_value
        elif change["old"] == self.SHERLOCK and self.host.strip() == pglActionRunnerSherlock.HOST:
            self.host = ""

    # =====================================================================
    # Run in a container: checking the computer when it is ticked, and where the container is kept
    # =====================================================================
    def checkContainer(self, ticked):
        """Ticking Run in a container in the dialog (its editFunction) checks the computer can run one (_containerChecked); if not, it
        says why and is unticked. Only then: settings loaded or saved with it ticked (their traits set one by one, Runs on perhaps
        after it) are not checked."""
        if ticked and not self._containerChecked(): self.runInContainer = False

    # =====================================================================
    def runFolderHint(self):
        """The Run folder's gray text while PGL has not looked where runs keep their files there (in the home folder, unless moved)."""
        return f"~/{pglActionRunnerSSH.REMOTE_HOME} (unless moved: Choose… looks)"

    # =====================================================================
    def chooseRunFolder(self):
        """Choose where runs there keep their files (Run folder's Choose…): it looks at that computer, asks (_chooseRunFolder), and moves
        them (_applyRunFolder). Returns the Run folder as it is then ("" the home folder)."""
        host = self.runnerHost(self._checkWith(), warn=False)
        if not host and self.runsOn != self.LOCAL:
            from .pglDialog import pglDialogs
            pglDialogs.alert("Say which computer runs run on first (Computer), then choose its Run folder.", "Run folder", copyText=None)
            return self.runFolder
        survey = self._surveyFor(host, "Run folder")
        if survey is None: return self.runFolder
        current = survey.get("runFolder", "")
        chosen = self._chooseRunFolder(host, survey)
        if chosen is None: return current
        folder, link = chosen
        if folder == current and not link: return current
        moved = self._applyRunFolder(host, folder, link)
        return moved if moved is not None else pglActionRunnerSSH._surveys.get(host, survey).get("runFolder", "")

    # =====================================================================
    def partitionHint(self):
        """Partition's gray text: the cluster's default partition and the others you can use, once Verify or Check load has asked Slurm
        (pglActionRunnerSlurm._partitions; never asked here, so the dialog does not log in)."""
        host = self.runnerHost(self._checkWith(), warn=False) if self.runsOn in self.CLUSTERS else None
        known = pglActionRunnerSlurm._partitions.get(host) if host else None
        if not known: return "The cluster's default (Verify lists the partitions)"
        default, others = known[0].get("defaultPartition", ""), [name for name in known[0].get("partitions", "").split() if name != known[0].get("defaultPartition", "")]
        return "The cluster's default" + (f", {default}" if default else "") + (f" (also: {', '.join(others)})" if others else "")

    # =====================================================================
    def checkLoadNotice(self):
        """What Check load's window says (in bold green) while it asks."""
        if self.runsOn in self.CLUSTERS:
            host = self.runnerHost(self._checkWith(), warn=False)
            duo = ", and approve the Duo push if it asks" if self.runsOn == self.SHERLOCK or self.duo else ""
            return f"Acquiring state information from {self.runnerClass()._clusterName(host)} ({self.partition or 'its default partition'}): logging in{duo} …"
        host = None if self.runsOn == self.LOCAL else self.runnerHost(self._checkWith(), warn=False)
        return f"Acquiring state information from {host or 'this computer'} …"

    # =====================================================================
    def checkLoad(self):
        """Print how busy the computer runs run on is, each part as soon as it is known: what it is (system, processor, GPUs, memory),
        then how busy its CPU, memory and GPUs are now, the busiest processes and who is logged in, then the free space in the Run
        folder; a busy CPU, little memory or a short disk as a warning (red, or orange when it may just be slow). For a Slurm cluster: how busy
        the partition chosen is (its CPUs and jobs, as Slurm says), your jobs, and the space where the runner keeps things. Check load
        (in pgl.actionRunnerSettings()) runs it in a window beside the dialog. Returns the one-line summary (e.g. "luxardo: CPU 3% busy,
        memory 7% in use, 1.5 TB free in the Run folder."), or None if it could not be asked."""
        found = self._checkLoad()
        return found[0] if found else None

    # =====================================================================
    def _checkLoad(self, summaryPrinted=True):
        """checkLoad's work: (summary, level: "critical" when the CPU, memory or disk is short enough for a red warning, "warning" for a
        yellow one, else "ok"), or None if it could not be
        asked. summaryPrinted False: the summary is not printed at the end (Check load's window shows it in its top line instead)."""
        ssh = pglActionRunnerSSH
        if self.runsOn in self.CLUSTERS:
            host, runnerClass = self.runnerHost(self._checkWith(), warn=False), self.runnerClass()
            if not host:
                pglMessages.warning("Say which computer runs run on first (Computer: the cluster's login node), then check its load.")
                return None
            place, partition = runnerClass._clusterName(host), self.partition or "its default partition"
            pglMessages.print(f"Asking {place} ({host}) how busy {partition} is …")
            try: summary, details, notices = runnerClass._slurmLoad(host, self.partition)
            except Exception as error:
                pglMessages.warning(f"PGL could not ask {place} how busy {partition} is.\n\n{pglMessages.formatError(error)}\n\nStore your password first (Password: Store in keychain), then try again.")
                return None
            pglMessages.print(f"\n{details}" + (f"\n\n{summary}" if summaryPrinted else ""))
            self._printNotices(notices)
            return summary, self._noticesLevel(notices)
        host = None if self.runsOn == self.LOCAL else self.runnerHost(self._checkWith(), warn=False)
        name = host or "this computer"
        if self.runsOn == self.SSH and not host:
            pglMessages.warning("Say which computer runs run on first (Computer), then check its load.")
            return None
        try: survey = ssh._systemSurvey(host)
        except Exception as error:
            headline, details = self._lookProblem(host, error)
            pglMessages.warning(f"{headline}\n\n{details}")
            return None
        system = [line for line in ssh._surveyText(survey, name) if line.split(":")[0] in ("Computer", "System", "Processor", "GPUs", "Memory")]
        pglMessages.print("\n".join(system) + "\n\nAsking how busy it is now …")
        try: load = ssh._systemLoad(host)
        except Exception as error:
            pglMessages.warning(f"PGL could not ask {name} how busy it is.\n\n{pglMessages.formatError(error)}")
            return None
        summary, details, notices = ssh._loadReport(survey, load, name)
        pglMessages.print(details.split("\n\n", 1)[1] + (f"\n\n{summary}" if summaryPrinted else ""))
        self._printNotices(notices)
        return summary, self._noticesLevel(notices)

    # =====================================================================
    @staticmethod
    def _noticesLevel(notices):
        """How serious notices ((text, level)) are together: "critical" (any severe), "warning" (any warning) or "ok"."""
        levels = {level for _, level in notices}
        return "critical" if "severe" in levels else "warning" if "warning" in levels else "ok"

    # =====================================================================
    @staticmethod
    def _printNotices(notices):
        """Print notices ((text, level), as pglDialogs.confirm takes them) as warnings: severe red, the others orange (minor)."""
        for text, level in notices: pglMessages.warning(text, level=2 if level == "severe" else 1)

    # =====================================================================
    @staticmethod
    def _lookProblem(host, error):
        """Why PGL could not look at host (None: this computer), from the error: (headline, details): it runs Windows, PGL could not log
        in (store the password first), or the computer could not be reached."""
        said = pglMessages.formatError(error)
        if host is None: return "PGL could not look at this computer.", said
        headline, details = pglActionRunnerSSH._windowsMessage(host)
        if headline in said: return headline, details
        if re.search(r"Permission denied|password|keychain|Authentication", said, re.IGNORECASE):
            return f"PGL has to log in to {host} to look at it, and it could not.", f"{said}\n\nStore its password first (Password: Store in keychain), or set up an SSH key for it, then try again."
        return f"{host} could not be reached, so PGL cannot look at it.", f"{said}\n\nCheck the computer's name and that it is on and reachable, then try again."

    # =====================================================================
    def _surveyFor(self, host, title):
        """What host is (pglActionRunnerSSH._systemSurvey, asked now), or None after a dialog saying why it could not be asked
        (_lookProblem: it runs Windows, PGL could not log in, or the computer could not be reached)."""
        from .pglDialog import pglDialogs
        try: return pglActionRunnerSSH._systemSurvey(host)
        except Exception as error:
            headline, details = self._lookProblem(host, error)
            pglDialogs.alert(headline, title, details=details, copyText=None)
            return None

    # =====================================================================
    def _chooseRunFolder(self, host, survey):
        """Ask where runs on host should keep their files (pglDialogs.chooseFolder): the home folder or a folder on each larger disk, with
        its free space (_runFolderOptions), or any folder found on host (Browse…), and a link to it in the home folder (~/data/pgl to
        start). Returns (folder, link) ("" the home folder; "" no link), or None if cancelled."""
        from .pglDialog import pglDialogs
        ssh, name, cluster = pglActionRunnerSSH, host or "this computer", self.runsOn in self.CLUSTERS
        current = survey.get("runFolder", "")
        free = ssh._diskFree(survey, current)
        notices = [notice for notice in [ssh._diskNotice(free, f"The folder runs use now ({current or '~/' + ssh.REMOTE_HOME})", cluster=cluster) if free is not None else None] if notice]
        kept = ("their data cache and temporary files (and, in a container, the container: about 10 GB with FreeSurfer)" if host is None else
                "PGL's code (about 1 GB) and logs (the data cache goes in scratch, and containers in the group's home, where the cluster has them)" if cluster else
                "PGL's code, their environment or container (about 10 GB with FreeSurfer), logs and the data cache")
        details = (f"Runs keep {kept} in this folder. Choosing another moves what is there now (if anything), and ~/{ssh.REMOTE_HOME} then points to it. "
                   + ("Only folders every node sees are offered: the home folder, the group's home and Oak. Not scratch: files unchanged there for "
                      "a while (Sherlock: 90 days) are deleted, which would break PGL's code. " if cluster else
                      "(Apptainer itself, when installed, is in the system's own folders.)" if survey.get("system") in ssh.CONTAINER_SYSTEMS else "")
                   + "\n\n" + "\n".join(ssh._surveyText(survey, name)))
        return pglDialogs.chooseFolder("Run folder", f"Where should runs on {name} keep their files?", options=ssh._runFolderOptions(survey, cluster=cluster), current=current,
                                       details=details, notices=notices, listFolders=lambda path: ssh._listFolders(host, path), home=survey.get("home", ""),
                                       folderState=lambda path: ssh._folderState(host, path), makeFolder=lambda path: ssh._makeFolder(host, path), where=name)

    # =====================================================================
    def _applyRunFolder(self, host, folder, link=""):
        """Move runs' files on host to folder (pglActionRunnerSSH._moveRunFolder), in a window that shows it; then look again, to check
        they are where the move says. Returns where they are now (its full path, ~ and links followed; "" the home folder), or None if
        they were not moved."""
        from .pglDialog import pglDialogs
        ssh, shown, name = pglActionRunnerSSH, folder or f"~/{pglActionRunnerSSH.REMOTE_HOME}", host or "this computer"
        moved = {}

        def work(progress, stopRequested):
            progress(0.0, 0.9, f"Moving runs' files on {name} to {shown}")
            done = ssh._moveRunFolder(host, folder, link)
            said = [line for line in done.stdout.splitlines() if not line.startswith("runFolder=")]
            if said: print("\n".join(said))
            ended = [line.partition("=")[2] for line in done.stdout.splitlines() if line.startswith("runFolder=")]
            if done.returncode != 0 or not ended:
                return [f"Runs' files on {name} were not moved to {shown}: {(done.stderr or done.stdout).strip() or f'exit status {done.returncode}'}"], "failed"
            progress(0.9, 1.0, f"Checking {name} again")
            again = ssh._systemSurvey(host).get("runFolder", "")
            if again != ended[-1]: return [f"Runs on {name} keep their files in {again or '~/' + ssh.REMOTE_HOME}, not {ended[-1] or '~/' + ssh.REMOTE_HOME}, after the move."], "failed"
            moved["folder"] = again
            return [f"Runs on {name} now keep their files in {again or '~/' + ssh.REMOTE_HOME}" + (f" ({shown} points there)" if folder and again != folder else "") + "."], "done"
        lines, outcome = pglDialogs.progress("Run folder", f"Moving runs' files on {name}", work, geometryKey="pglRunFolderWindow")
        return moved.get("folder") if outcome == "done" else None

    # =====================================================================
    def _containerChecked(self):
        """Whether runs where these settings say can run in a container: the computer is Linux on x86-64 with Apptainer (asked over SSH, as
        runs log in). If not, a dialog says why and what to do: store the password first (when PGL cannot log in), or install Apptainer,
        with all that was found (the system, processor, GPUs, memory, disks) and, where the account may use sudo, Install Apptainer.
        Then it asks where runs there keep their files (Run folder), the disks' free space shown, a short one in yellow or red."""
        from .pglDialog import pglDialogs
        import platform
        ssh, title = pglActionRunnerSSH, "Run in a container"
        if self.runsOn == self.LOCAL:
            system = platform.system()
            if system not in ssh.CONTAINER_SYSTEMS:
                pglDialogs.alert(f"Runs on this computer cannot run in a container: containers run only on Linux, and this computer runs {'macOS' if system == 'Darwin' else system}.", title,
                                 details="Containers (Apptainer) run Linux programs on a Linux computer. Runs on this computer use its own environment instead; a Linux computer reached over SSH can run them in a container.", copyText=None)
                return False
            host, name = None, "this computer"
            try: survey = ssh._systemSurvey(None)
            except Exception as error:
                pglDialogs.alert("PGL could not look at this computer to check it can run containers.", title, details=pglMessages.formatError(error), copyText=None)
                return False
        else:
            host = self.runnerHost(self._checkWith(), warn=False)
            if not host:
                pglDialogs.alert("Say which computer runs run on first (Computer), then tick Run in a container again.", title, copyText=None)
                return False
            name = host
            survey = self._surveyFor(host, title)
            if survey is None: return False
        found = "\n".join(ssh._surveyText(survey, name))
        if survey.get("system") not in ssh.CONTAINER_SYSTEMS:
            pglDialogs.alert(f"{name} runs {survey.get('distro') or survey.get('system')}, not Linux, so runs there cannot run in a container.", title, details=found, copyText=None)
            return False
        if survey.get("machine") not in ssh.CONTAINER_MACHINES:
            pglDialogs.alert(f"{name} has {survey.get('machine')} processors, and PGL's containers are built for x86-64 (Intel and AMD) only, so runs there cannot run in a container.", title, details=found, copyText=None)
            return False
        if "apptainer" not in survey["runtimes"]:
            if not self._offerApptainer(host, name, survey): return False
            survey = ssh._surveys.get(host, survey)
        # where runs there keep the container and their files
        chosen = self._chooseRunFolder(host, survey)
        if chosen is None: return False
        folder, link = chosen
        if folder != survey.get("runFolder", "") or link:
            folder = self._applyRunFolder(host, folder, link)
            if folder is None: return False
        self.runFolder = folder
        return True

    # =====================================================================
    def _offerApptainer(self, host, name, survey):
        """Say that host (name) has no Apptainer, with what was found and the commands that install it, and, when its account may use sudo,
        Install Apptainer (asking for the sudo password, given to sudo once and never saved), in a window that shows it working, then
        check again. Returns whether Apptainer is there now."""
        from .pglDialog import pglDialogs
        ssh, title = pglActionRunnerSSH, "Run in a container"
        commands = ssh._apptainerCommands(survey)
        found = "\n".join(ssh._surveyText(survey, name))
        user = survey.get("user", "the account")
        if commands: how = "To install it, an administrator there runs:\n" + "\n".join(f"    sudo {command}" for command in commands)
        else: how = "To install it, follow apptainer.org's guide for this system: https://apptainer.org/docs/admin/main/installation.html"
        if commands and survey["canInstall"]: how += f"\n\nInstall Apptainer does that now: type {user}'s sudo password on {name}. It is given to sudo once and never saved."
        elif commands: how += f"\n\n{user} may not use sudo there, so ask an administrator."
        happened = f"{name} runs Linux but has no Apptainer, which runs containers, so runs there cannot run in a container yet."
        details = f"{found}\n\n{how}"
        system = ssh._diskOf(survey, "/usr")
        if system is None: notices = [("Apptainer itself goes in the system's own folders (about 100 MB).", "info")]
        elif system["free"] < ssh.SYSTEM_DISK_SEVERE_GB * 1e9:
            notices = [(f"Apptainer itself goes in the system's own folders (about 100 MB), on {system['mount']}, which has only {ssh._bytesText(system['free'])} free: "
                        "too little to install it safely. Free space there first.", "severe")]
        else: notices = [(f"Apptainer itself goes in the system's own folders (about 100 MB), on {system['mount']}: {ssh._bytesText(system['free'])} free.", "info")]
        notices.append(("\nThe container itself (about 10 GB with FreeSurfer) and runs' files go in the Run folder, set in the action runner's settings (asked next).", "note"))
        if not (commands and survey["canInstall"]):
            pglDialogs.alert(happened, title, details=details, notices=notices, copyText="Copy")
            return False
        result = pglDialogs.confirm(happened, title, details=details, notices=notices, confirmButtonText=None,
                                    additionalButtons=[pglDialogs.textButton("Install Apptainer, with sudo password:", "", password=True, validator=lambda text: None if text else "Enter the password.")])
        if not isinstance(result, tuple): return False
        password = result[1]

        def work(progress, stopRequested):
            progress(0.0, 0.05, f"Running the install on {name} with sudo ({len(commands)} commands, a minute or two) …")
            print(f"Installing Apptainer on {name}, with sudo:\n" + "\n".join(f"    sudo {command}" for command in commands) + "\n")

            # each command a step of the bar, with what it prints in the log (and its latest line under the bar) as it comes
            def onLine(line):
                step = ssh.INSTALL_STEP.fullmatch(line.strip())
                if step:
                    index, count = int(step.group(1)), int(step.group(2))
                    progress(0.05 + 0.85 * (index - 1) / count, 0.05 + 0.85 * index / count, f"Installing Apptainer on {name}: step {index} of {count}, {step.group(3)}")
                elif line.strip(): print(line)
            done = ssh._installApptainer(host, password, commands, onLine=onLine)
            if done.returncode != 0:
                said = done.stdout + done.stderr
                wrong = "incorrect password" in said or "Sorry, try again" in said or "no password was provided" in said
                return [f"Apptainer was not installed on {name}: {'the sudo password was not accepted' if wrong else 'the install failed (Show details says why)'}."], "failed"
            progress(0.9, 1.0, f"Checking {name} again")
            again = ssh._systemSurvey(host)
            if "apptainer" not in again["runtimes"]: return [f"The install finished, but {name} still has no Apptainer (Show details says what it did)."], "failed"
            return [f"Apptainer is installed on {name} ({again['runtimes']['apptainer'][1]}): runs there can run in a container."], "done"
        lines, outcome = pglDialogs.progress(title, f"Installing Apptainer on {name}", work, geometryKey="pglInstallApptainerWindow")
        return outcome == "done"

    # =====================================================================
    @staticmethod
    def _databaseNames(sshOnly=False):
        """The names of the saved database settings, the default first; sshOnly: only those reached over SSH (databasePath ssh:// or
        sftp://), the only ones another computer or a cluster can reach. Read from the settings alone, without connecting."""
        from .pglDatabase import pglDatabase, pglDatabaseSettings
        try:
            # none saved: getSettings would make and save a default, which a dialog listing them should not
            if not any(Path(pglDatabase.getSettingsDir()).glob("*.json")): return []
            with pglMessages.collectWarnings(quiet=True):
                profiles = pglDatabase.getSettings(returnSettingsList=True) or []
        except Exception:
            profiles = []
        profiles = [profile for profile in profiles if getattr(profile, "name", "")]
        if sshOnly: profiles = [profile for profile in profiles if pglDatabaseSettings._sshLocation(profile.databasePath) is not None]
        return [profile.name for profile in sorted(profiles, key=lambda profile: not getattr(profile, "isDefault", False))]

    # =====================================================================
    def containerChoices(self):
        """The containers runs can run in (pglActionRunnerSlurm.containers()), for the dialog's dropdown."""
        return list(pglActionRunnerSlurm.containers())

    # =====================================================================
    def databaseSettingsChoices(self):
        """The databases Verify and Setup can check with, for the dialog's dropdown: for another computer or a cluster, those reached over
        SSH; for this computer, all of them (the default first)."""
        return self._databaseNames(sshOnly=self.runsOn != self.LOCAL)

    # =====================================================================
    @default("databaseSettings")
    def _defaultDatabaseSettings(self):
        names = self.databaseSettingsChoices()
        return names[0] if names else ""

    # =====================================================================
    def runnerClass(self):
        """The kind of runner these settings describe."""
        # (with Run in a container: in the container, pglActionRunnerLocalContainer here, pglActionRunnerSSHContainer over SSH)
        if self.runsOn == self.LOCAL and self.runInContainer: return pglActionRunnerLocalContainer
        if self.runsOn == self.SSH and self.runInContainer: return pglActionRunnerSSHContainer
        return {self.LOCAL: pglActionRunnerLocal, self.SSH: pglActionRunnerSSH, self.SHERLOCK: pglActionRunnerSherlock, self.SLURM: pglActionRunnerSlurm}[self.runsOn]

    # =====================================================================
    def runWindowTitle(self, action):
        """The title of Verify's or Setup's window (action: "Verify" or "Setup"), naming these settings, and this computer when runs run
        here, e.g. "Setup: luxardo" or "Verify: clunker (this computer)"."""
        name = self.name.strip() or "runner"
        if self.runsOn != self.LOCAL: return f"{action}: {name}"
        return f"{action}: this computer" if name.lower() == "this computer" else f"{action}: {name} (this computer)"

    # =====================================================================
    def _inOwnEnvironment(self):
        """Whether runs run on this computer in its own environment (This computer without Run in a container: pglActionRunnerLocal), so
        its checks, Setup and tools are this program's own, not those of a checkout and container (asked as another computer's are)."""
        return self.runnerClass() is pglActionRunnerLocal

    # =====================================================================
    def runnerHost(self, settingsName=None, *, warn=True):
        """The computer runs run on (user@host, as given), or None: this computer, or (SSH, no computer given) the database's server,
        which the runner finds from its database settings (settingsName); for Slurm, None until Computer names its login node. warn
        False: no warning when that server is not known. For Slurm, it also says whether logging in there asks for Duo (noteDuo), so
        every login made from these settings (Store in keychain, Verify, Check load, runs) says to approve it."""
        if self.runsOn == self.LOCAL: return None
        host, user = self.host.strip(), self.username.strip()
        if not host and self.runsOn == self.SHERLOCK: host = pglActionRunnerSherlock.HOST
        if not host and self.runsOn == self.SSH: host = pglActionRunnerSSH._resolveHost(None, settingsName, warn=warn)
        if host and user and "@" not in host: host = f"{user}@{host}"
        if host and self.runsOn == self.SLURM: pglActionRunnerSSH.noteDuo(host, self.duo)
        # (Sherlock always asks for Duo: said for its login too, for what logs in as pglActionRunnerSSH, e.g. Run folder's look there)
        if host and self.runsOn == self.SHERLOCK: pglActionRunnerSSH.noteDuo(host, True)
        return host or None

    # =====================================================================
    def runner(self, **traits):
        """A runner (not started) for runs where these settings say, with traits (pipeline, sessionID, settingsName, ...), e.g.
        runner(pipeline="GLM Pipeline", sessionID=31).start(). The run records these settings' name (runnerName)."""
        options = {"runnerName": self.name}
        # (SSH with no computer given: the server of this runner's database)
        if self.runsOn != self.LOCAL: options["host"] = self.runnerHost(self._checkWith())
        if self.runsOn in self.CLUSTERS: options.update(partition=self.partition, timeLimit=self.timeLimit, cpus=self.cpus, memory=self.memory, container=self.container)
        if self.runsOn in (self.LOCAL, self.SSH) and self.runInContainer: options["container"] = self.container
        if self.runsOn == self.SLURM: options.update(account=self.account, qos=self.qos, duo=self.duo)
        return self.runnerClass()(**{**options, **traits})

    # =====================================================================
    def _checkOptions(self):
        """What the runner's verify() and setup() also take (and its tool calls, the container): for a cluster, the partition and
        container; for Slurm, also the account, QOS and whether containers are downloaded on the login node."""
        if self.runsOn == self.SLURM: return {"partition": self.partition, "container": self.container, "account": self.account, "qos": self.qos, "loginPull": self.loginPull}
        if self.runsOn in (self.LOCAL, self.SSH) and self.runInContainer: return {"container": self.container}
        return {"partition": self.partition, "container": self.container} if self.runsOn == self.SHERLOCK else {}

    # =====================================================================
    def _toolOptions(self):
        """What the runner's tool calls also take: for a cluster, the container (whose tools they are)."""
        return {"container": self.container} if self.runsOn in self.CLUSTERS or self.runInContainer and self.runsOn in (self.LOCAL, self.SSH) else {}

    # =====================================================================
    def _checkWith(self):
        """The database settings Verify and Setup check with (None: the default)."""
        return self.databaseSettings.strip() or None

    # =====================================================================
    def verify(self, ask=None):
        """Check where runs run is ready for them, printing what was found (see the runner's verify()). Returns whether it is ready."""
        settingsName = self._checkWith()
        if self._inOwnEnvironment(): return pglActionRunnerLocal.verify(settingsName)
        return self.runnerClass().verify(self.runnerHost(settingsName), settingsName, **self._checkOptions())

    ################################################################
    # Setup, in a process of its own: it goes on when the window showing it, the database viewer or the notebook that started it
    # closes, and pressing Setup (or setup()) again shows it rather than starting another. Its files, in ~/.pgl/setup, are named for
    # where it sets up (_setupFiles): its output (.log), its status (.json: state, when it started, whether it ended ready, and the job
    # on the other computer it waits for, if any), the settings it was started with (.settings.json), and a lock (.lock) the process
    # holds while it lives, which the system lets go of however it ends (killed, crashed, the computer restarted), so a Setup that
    # died is never taken for one still running.
    ################################################################
    # how long a Setup just started may take to hold its lock before it is taken to have failed to start, and how often its output is read
    SETUP_START_SECONDS, SETUP_READ_SECONDS = 60, 1.0
    # lines its output marks something someone must do now with (pglMessages.attention, e.g. approve a Duo push), and its end
    SETUP_ATTENTION, SETUP_ATTENTION_END = "PGL-ATTENTION: ", "PGL-ATTENTION-END"
    # starting Setups one at a time in this program, so two presses do not both start one
    _setupStarting = threading.Lock()

    # =====================================================================
    def setup(self, ask=True):
        """Make or install what runs need where they run, without asking (pressing Setup is asking), then verify (see the runner's
        setup()), in a process of its own, printing its output as it goes. Before it starts, what needs permission is asked with ask
        (a function such as a window's ask(question, folder), True at the keyboard, False: yes): Miniforge, over SSH, when that computer
        has no conda new enough to make the runs' environment, with the folder it goes in (see pglActionRunnerSSH._askFolder). A Setup already running
        for the same place is shown (its output from its start), not started again. It goes on if this stops following it (Ctrl-C, or
        closing the window showing it, or the database viewer). Returns whether it is ready (None if this stopped following it)."""
        try:
            files = self._startSetup(ask)
            if files is False: return False
            if files is None:
                # (no computer to set up: the runner's setup() says why)
                settingsName = self._checkWith()
                return self.runnerClass().setup(self.runnerHost(settingsName), settingsName, **self._checkOptions())
            return self._followSetup(files)
        except KeyboardInterrupt:
            pglMessages.print("\nStopped following Setup here; it goes on. setup() (or Setup in the runner's settings) shows it again.")
            return None
        except Exception as error:
            pglMessages.warning(f"Setup could not be started or followed: {pglMessages.formatError(error)}")
            return False

    # =====================================================================
    def setupRunning(self):
        """Whether a Setup (setup()) is running for the place these settings run on, e.g. one started earlier from the database viewer."""
        try:
            # (its files worked out again only when what names them changes: the Setup button asks every few seconds)
            key = (self.runsOn, self.host, self.username, self.databaseSettings)
            cached = self.__dict__.get("_setupFilesCache")
            if cached is None or cached[0] != key:
                cached = (key, self._setupFiles(warn=False))
                self.__dict__["_setupFilesCache"] = cached
            files = cached[1]
            return files is not None and self._setupState(files)[0] in ("running", "starting")
        except Exception:
            return False

    # =====================================================================
    def setupButtonLabel(self):
        """The Setup button's label (its labelFunction): Show setup while a Setup is running for this place, which pressing it shows."""
        return "Show setup" if self.setupRunning() else "Setup"

    # =====================================================================
    def _setupFiles(self, *, warn=True):
        """The files of the Setup for the place these settings run on (see above), named for the kind of runner and its computer (this
        computer's name for runs here): {"stem", "output", "status", "settings", "lock", "where"}. None when it has no computer (SSH with
        no database server known, Slurm with no login node given)."""
        host = self.runnerHost(self._checkWith(), warn=warn) if self.runsOn != self.LOCAL else None
        if self.runsOn != self.LOCAL and not host: return None
        where = host or "this computer"
        stem = pglActionRunnerSettings._setupFolder() / re.sub(r"[^A-Za-z0-9@._-]+", "-", f"{self.runsOn}-{host or socket.gethostname()}")
        return dict(pglActionRunnerSettings._setupPaths(stem), where=where)

    # =====================================================================
    @staticmethod
    def _setupFolder():
        return Path.home() / ".pgl" / "setup"

    # =====================================================================
    @staticmethod
    def _setupPaths(stem):
        """A Setup's files from their common stem (see _setupFiles)."""
        stem = Path(stem)
        return {"stem": stem, "output": stem.with_name(stem.name + ".log"), "status": stem.with_name(stem.name + ".json"),
                "settings": stem.with_name(stem.name + ".settings.json"), "lock": stem.with_name(stem.name + ".lock")}

    # =====================================================================
    @staticmethod
    def _readSetupStatus(path):
        """A Setup's status (a dict; {} if there is none, or it cannot be read)."""
        try:
            status = json.loads(Path(path).read_text(encoding="utf-8"))
            return status if isinstance(status, dict) else {}
        except (OSError, ValueError):
            return {}

    # =====================================================================
    @staticmethod
    def _writeSetupStatus(path, status):
        """Write a Setup's status whole (a file beside it, then renamed over it), so it is never read half written."""
        path = Path(path)
        temporary = path.with_name(path.name + f".{os.getpid()}.partial")
        temporary.write_text(json.dumps(status, default=str), encoding="utf-8")
        temporary.replace(path)

    # =====================================================================
    @staticmethod
    def _setupLockHeld(files, status):
        """Whether a Setup's process is alive: it holds its lock (or, where there are no such locks, its process is there)."""
        try:
            import fcntl
        except ImportError:
            try:
                import psutil
                return bool(status.get("pid")) and psutil.pid_exists(int(status["pid"]))
            except Exception:
                return False
        try:
            with open(files["lock"], "a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    return True
                fcntl.flock(handle, fcntl.LOCK_UN)
                return False
        except OSError:
            return False

    # =====================================================================
    @classmethod
    def _setupState(cls, files):
        """(state, status) of a Setup: "running" (its process holds its lock), "starting" (just started, its process not yet there),
        "finished" (it ended, its status saying how), "died" (it stopped without ending: killed, crashed, the computer restarted, or its
        process never started), or None (there has been none)."""
        status = cls._readSetupStatus(files["status"])
        if not status: return None, status
        if cls._setupLockHeld(files, status): return "running", status
        if status.get("state") == "finished": return "finished", status
        if status.get("state") == "starting" and time.time() - float(status.get("startedAt") or 0) < cls.SETUP_START_SECONDS: return "starting", status
        return "died", status

    # =====================================================================
    def _startSetup(self, ask=True):
        """Start a Setup in a process of its own (python -m pgl.pglActionRunner setup, see _runSetupProcess), with these settings as they
        are now (saved or not), unless one is running for the same place; first asking with ask what needs permission (_setupQuestions).
        Returns its files (_setupFiles); None if it has no computer; False if what it needs was declined."""
        with pglActionRunnerSettings._setupStarting:
            files = self._setupFiles()
            if files is None: return None
            state, status = self._setupState(files)
            if state in ("running", "starting"):
                started = time.strftime("%H:%M", time.localtime(float(status.get("startedAt") or time.time())))
                pglMessages.print(f"Setup is already running for {files['where']} (since {started}): what it has done so far, then as it goes.\n")
                return files
            options = self._setupQuestions(files["where"], ask)
            if options is None:
                pglMessages.warning("Setup did not start: Miniforge was declined.\n\nThe runs' environment cannot be made there without a conda 23.10 or newer. Press Setup again to install Miniforge (it asks where).")
                return False
            files["stem"].parent.mkdir(parents=True, exist_ok=True)
            files["settings"].write_text(self.toJSON(), encoding="utf-8")
            files["output"].write_text("", encoding="utf-8")
            # a job on the other computer the last Setup waited for when it died: this one follows it first
            job = status.get("remoteJob") if state == "died" else None
            self._writeSetupStatus(files["status"], {"state": "starting", "startedAt": time.time(), "runner": self.name, "runsOn": self.runsOn, "where": files["where"], "remoteJob": job, "options": options})
            command = [sys.executable, "-m", "pgl.pglActionRunner", "setup", str(files["stem"])]
            pglActionRunnerLocal._startDetached(command, files["output"], dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg"), what="Setup")
            pglMessages.print("Setup runs in a process of its own, so it goes on if what shows it closes (this window, the database viewer, a notebook); pressing Setup (or setup()) again shows it.\n")
            return files

    # =====================================================================
    def _setupQuestions(self, host, ask):
        """What a Setup on another computer needs permission for, asked (with ask) before its process starts, which cannot ask: letting
        runs there log in by themselves to the server the database's files are on (a key made for them, added there; see
        pglActionRunnerSSH._readyDatabaseKey), when they cannot yet; and, over SSH without a container, Miniforge, when host has no conda
        new enough to make the runs' environment (and it is not made yet), and where it goes. The options the process is given
        ({"databaseKey": True, "condaPrefix": folder}, or fewer), or None if Miniforge was declined. When host cannot be asked now, {} (the process says why)."""
        if self.runsOn == self.LOCAL: return {}
        runnerClass, options = self.runnerClass(), {}
        commit = runnerClass._localCommit()
        if commit is None: return {}
        pglMessages.print(f"Checking what {host} has …")
        server = runnerClass._databaseServer(host, self._checkWith())
        if server is not None and runnerClass._databaseKeyWorks(host, server[0]) is False:
            place, (name, user, _) = runnerClass.PLACE_NAME or host.rpartition("@")[2], server
            question = (f"Let runs on {place} log in to {name} as {user}?\n\nRuns there read the database's files on {name} over SSH, logging in by themselves "
                        f"(no one is there to type a password), so they need a key: Setup makes one on {place} ({runnerClass.RUNS_KEY}, without a passphrase) and adds it "
                        f"on {name} through this computer's own login there, so no password is asked for.\n\nAnyone who can log in as {host.rpartition('@')[0] or 'you'} on {place} "
                        f"can then log in to {name} as {user}.")
            if pglActionRunnerSSH._confirm(ask, question): options["databaseKey"] = True
        if self.runsOn != self.SSH or self.runInContainer: return options
        try:
            facts = runnerClass._remoteFacts(host, commit)
        except Exception:
            return options
        if facts.get("condaModern") or facts.get("env"): return options
        folder = runnerClass._askMiniforge(ask, host, facts)
        return {**options, "condaPrefix": folder} if folder else None

    # =====================================================================
    def _followSetup(self, files):
        """Print a Setup's output, from its start, as it goes, until it ends: its marks of something someone must do now (Duo) become
        pglMessages.attention (shown in front, in a window), unless that already ended. Returns whether it ended ready (False if it died)."""
        offset, pending, attention = 0, "", None

        def show(text):
            nonlocal pending, attention
            lines = (pending + text).split("\n")
            pending = lines.pop()
            for index, line in enumerate(lines):
                if line.startswith(self.SETUP_ATTENTION):
                    message = line[len(self.SETUP_ATTENTION):]
                    # one already ended (its end read with it, e.g. its output read again from the start): just said
                    if self.SETUP_ATTENTION_END in lines[index + 1:]: print(message, flush=True)
                    elif attention is None:
                        attention = pglMessages.attention(message)
                        attention.__enter__()
                elif line == self.SETUP_ATTENTION_END:
                    if attention is not None: attention.__exit__(None, None, None)
                    attention = None
                else: print(line, flush=True)

        def read():
            nonlocal offset
            try:
                with open(files["output"], "rb") as handle:
                    handle.seek(offset)
                    data = handle.read()
            except OSError:
                return
            offset += len(data)
            if data: show(data.decode("utf-8", errors="replace"))

        try:
            while True:
                # how it is, then what it printed (so nothing printed before it ended is missed)
                state, status = self._setupState(files)
                read()
                if state == "finished":
                    if pending: show("\n")
                    return bool(status.get("ready"))
                if state in ("died", None):
                    if pending: show("\n")
                    started = status.get("state") == "running"
                    if started: pglMessages.warning("Setup stopped without finishing (it was killed or crashed).\n\nPress Setup to start it again: it picks up where it stopped"
                                                    + (", following what it was waiting for there first." if status.get("remoteJob") else "."))
                    else: pglMessages.warning("Setup did not start.\n\nWhat it printed above says why, if anything. Press Setup to try again.")
                    return False
                time.sleep(self.SETUP_READ_SECONDS)
        finally:
            if attention is not None: attention.__exit__(None, None, None)

    # =====================================================================
    @classmethod
    def _runSetupProcess(cls, stem):
        """What the process a Setup runs in does (python -m pgl.pglActionRunner setup <stem>): hold its lock (or end at once, if another
        Setup holds it), follow the job on the other computer the last Setup died waiting for (if any), then set up with the settings it
        was started with (_setupHere), recording in its status how it ended. Returns the exit status."""
        files = cls._setupPaths(stem)
        handle = open(files["lock"], "a")
        try:
            import fcntl
        except ImportError:
            fcntl = None
        if fcntl is not None:
            # (a moment, while a program checking whether a Setup runs holds it to find out)
            for attempt in range(50):
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                return 0
        status = cls._readSetupStatus(files["status"])
        status.update(state="running", pid=os.getpid())
        cls._writeSetupStatus(files["status"], status)
        pglActionRunnerSSH._setupStatusPath = files["status"]
        # warnings without the caller's name and not broken into lines (the window showing it wraps them); something to do now (Duo) marked
        pglMessages.setThreadWidth(lambda: (100, 2.0), callerNames=False, wrap=False)

        def attention(text):
            sys.stdout.write(f"{cls.SETUP_ATTENTION}{' '.join(str(text).split())}\n")
            sys.stdout.flush()
            return lambda: (sys.stdout.write(f"{cls.SETUP_ATTENTION_END}\n"), sys.stdout.flush())
        pglMessages.setAttentionHandler(attention)
        ready = False
        try:
            settings = cls.fromJSON(files["settings"].read_text(encoding="utf-8"))
            if status.get("remoteJob"): settings.runnerClass()._followNotedJob(status["remoteJob"])
            ready = bool(settings._setupHere(**(status.get("options") or {})))
        except Exception:
            pglMessages.warning(f"Setup failed with an error.\n\n{traceback.format_exc()}")
        finally:
            status = cls._readSetupStatus(files["status"])
            status.update(state="finished", finishedAt=time.time(), ready=ready)
            cls._writeSetupStatus(files["status"], status)
            sys.stdout.flush()
        return 0 if ready else 1

    # =====================================================================
    def _setupHere(self, condaPrefix=None, databaseKey=False):
        """Set up, in this process (what Setup's process does; see setup()): the runner's setup(), then its verify(), with what was asked
        before it started (databaseKey: let runs log in to the database's server; condaPrefix: where Miniforge goes, over SSH without a
        container). Nothing is asked here (no one can answer): what needs permission and was not given it is not done. Returns whether it is ready."""
        settingsName = self._checkWith()
        if self._inOwnEnvironment(): return pglActionRunnerLocal.setup(settingsName)
        options = {"databaseKey": bool(databaseKey)}
        if self.runnerClass() is pglActionRunnerSSH: options["condaPrefix"] = condaPrefix
        return self.runnerClass().setup(self.runnerHost(settingsName), settingsName, ask=lambda *question: None, **options, **self._checkOptions())

    ################################################################
    # External tools where runs run: their status, verify, install and configure (pgl.externalTools() and the database viewer's
    # External tools call these, as a notebook does)
    ################################################################
    @staticmethod
    def _toolClass(toolName):
        """The external tool (a pglExternalTool subclass) named toolName (e.g. "freesurfer"); ValueError if PGL has none of that name."""
        from .pglExternalTools import pglExternalTool
        tools = pglExternalTool.registeredTools()
        if toolName not in tools: raise ValueError(f"PGL has no external tool {toolName!r}; it has {', '.join(tools)}.")
        return tools[toolName]

    # =====================================================================
    def _toolTarget(self):
        """(host, commit, facts) of a runner on another computer (see pglActionRunnerSSH._toolTarget)."""
        return self.runnerClass()._toolTarget(self.runnerHost(self._checkWith()), self._checkWith(), **self._toolOptions())

    # =====================================================================
    def toolReports(self, toolName):
        """The saved status of each installation of an external tool where runs run (pglExternalTool.status there, without launching
        it): a list of report dicts (available, status, version, location, diagnostic, isDefault, checkedAt, ...); [] when none is configured.
        On another computer, read over SSH with the runs' environment there (Setup makes it). Raises if it cannot be read."""
        toolClass = self._toolClass(toolName)
        if self._inOwnEnvironment(): return toolClass.status(printOutput=False)
        host, commit, _ = self._toolTarget()
        code = ("import json; from pgl.pglExternalTools import pglExternalTool; tool = pglExternalTool.registeredTools().get(" + repr(toolName) + "); "
                "print('PGLJSON ' + json.dumps(None if tool is None else tool.status(printOutput=False), default=str))")
        reports = self.runnerClass()._toolJSON(host, commit, code, **self._toolOptions())
        if reports is None: raise ValueError(f"PGL on {host} (commit {commit[:7]}) has no external tool {toolName!r}: commit the code that adds it here, then Setup sends it.")
        return reports

    # =====================================================================
    @staticmethod
    def _toolState(reports):
        """A tool's state from its reports (toolReports), as the External tools list colors it, with a few words saying so: ("good", ...)
        installed and verified (its default installation was checked and is available); ("partial", ...) installed but not verified
        (found before, but needing a recheck since something changed, or with its folders set but not found available or not checked);
        ("none", ...) not installed (nothing says it is: none set up, or only the default, which looks on the PATH, not found or not checked)."""
        report = next((report for report in reports if report.get("isDefault")), reports[0] if reports else None)
        if report is None: return "none", "Not installed (Install installs it; Verify looks for it)"
        if report.get("available"): return "good", "Installed and verified" + (f": version {report['version']}" if report.get("version") else "")
        status = report.get("status") or "Not checked"
        if status == "Needs recheck" or any(value not in (None, "", [], {}) for value in (report.get("configuration") or {}).values()):
            return "partial", f"Installed, not verified ({status}): Verify checks it"
        return "none", f"Not installed ({status}; Install installs it, Verify looks for it)"

    # =====================================================================
    def toolStates(self):
        """The state of each of PGL's external tools where runs run (_toolState of its toolReports): {toolName: (state, details)},
        read in one go (one SSH call on another computer). Raises if they cannot be read."""
        from .pglExternalTools import pglExternalTool
        tools = pglExternalTool.registeredTools()
        # in a container: what the container has, with no login (checking that they work there is Verify's)
        if self._toolsInContainer():
            has = self.runnerClass().containerTools(self.container)
            return {name: self._containerToolState(name, has) for name in tools}
        if self._inOwnEnvironment():
            states = {}
            for name, tool in tools.items():
                try: states[name] = self._toolState(tool.status(printOutput=False))
                except Exception as error: states[name] = ("", f"Could not read its status: {pglMessages.formatError(error)}")
            return states
        host, commit, _ = self._toolTarget()
        code = ("import json; from pgl.pglExternalTools import pglExternalTool; "
                "print('PGLJSON ' + json.dumps({name: tool.status(printOutput=False) for name, tool in pglExternalTool.registeredTools().items()}, default=str))")
        reports = self.runnerClass()._toolJSON(host, commit, code, **self._toolOptions()) or {}
        missing = f"PGL on {host} (commit {commit[:7]}) does not have it yet: commit the code that adds it here, then Setup sends it"
        return {name: self._toolState(reports[name]) if name in reports else ("none", missing) for name in tools}

    # =====================================================================
    def _toolsInContainer(self):
        """Whether runs run in a container (Sherlock, Slurm, or Run in a container), whose external tools come with it: then what it has
        is read from the containers' listing here (containerTools), with no login, and nothing is installed or configured there."""
        return not self._inOwnEnvironment() and not self.runnerClass().INSTALLS_TOOLS

    # =====================================================================
    def _containerToolState(self, toolName, has=None):
        """A tool's state on a runner whose tools come with its container (_toolsInContainer), as the External tools list colors it:
        ("good", ...) in the container chosen, ("none", ...) not, with what to do (_toolAdvice)."""
        runnerClass = self.runnerClass()
        if has is None: has = runnerClass.containerTools(self.container)
        if toolName in has: return "good", f"In the {self.container} container (Verify checks that it runs there)"
        return "none", f"Not in the {self.container} container. " + runnerClass._toolAdvice(toolName, {"container": self.container})

    # =====================================================================
    def toolStatusText(self, toolName):
        """A few lines saying an external tool's status where runs run (toolReports): its default installation's status, version and
        location; on a runner whose tools come with its container (_toolsInContainer), whether the container has it, with no login."""
        from datetime import datetime
        if self._toolsInContainer():
            label, runnerClass = self._toolClass(toolName).toolLabel or toolName, self.runnerClass()
            if toolName in runnerClass.containerTools(self.container):
                return (f"{label} on {self.name}: in the {self.container} container.\n\n"
                        f"Runs there use the container's {label}, so nothing is installed there. Verify logs in and checks that it runs.")
            return f"{label} on {self.name}: not in the {self.container} container.\n\n" + runnerClass._toolAdvice(toolName, {"container": self.container})
        try:
            reports = self.toolReports(toolName)
        except Exception as error:
            return f"Could not read its status on {self.name}: {pglMessages.formatError(error)}"
        label = self._toolClass(toolName).toolLabel or toolName
        report = next((report for report in reports if report.get("isDefault")), reports[0] if reports else None)
        if report is None: return f"{label} is not configured on {self.name}.\nVerify looks for it; Install installs it."
        checked = report.get("checkedAt")
        try: checked = datetime.fromisoformat(str(checked)).astimezone().strftime("%b %d, %Y %H:%M") if checked else None
        except ValueError: pass
        first = f"{label} on {self.name}: {report.get('status') or ('Available' if report.get('available') else 'Not available')}" + (f" (checked {checked})" if checked else " (not checked yet: Verify checks it)")
        lines = [first]
        if report.get("version"): lines.append(f"Version: {report['version']}")
        if report.get("location"): lines.append(f"Location: {report['location']}")
        if not report.get("available") and report.get("diagnostic"): lines.append(str(report["diagnostic"]).splitlines()[0])
        others = len(reports) - 1
        if others > 0: lines.append(f"(and {others} other installation{'s' if others > 1 else ''})")
        return "\n".join(lines)

    # =====================================================================
    def verifyTool(self, toolName, ask=None):
        """Check an external tool where runs run (pglExternalTool.validate there, which launches it and saves what it finds), printing
        what it finds. Returns whether its default installation is available."""
        toolClass = self._toolClass(toolName)
        label = toolClass.toolLabel or toolName
        if self._inOwnEnvironment():
            pglMessages.print(f"Checking {label} on this computer …")
            toolClass.validate(verbose=True)
            return any(report.get("available") and report.get("isDefault") for report in toolClass.status(printOutput=False))
        host, commit, _ = self._toolTarget()
        pglMessages.print(f"Checking {label} on {host} …")
        code = ("import sys; from pgl.pglExternalTools import pglExternalTool; tool = pglExternalTool.registeredTools().get(" + repr(toolName) + "); "
                "sys.exit(3) if tool is None else tool.validate(verbose=True); "
                "sys.exit(0 if any(report.get('available') and report.get('isDefault') for report in tool.status(printOutput=False)) else 1)")
        status, output = self.runnerClass()._toolPython(host, commit, code, **self._toolOptions())
        for line in output.rstrip().splitlines(): pglMessages.print(f"  {line}")
        if status == 3: pglMessages.print(f"PGL on {host} (commit {commit[:7]}) has no external tool {toolName!r}: commit the code that adds it here, then Setup sends it.")
        return status == 0

    # =====================================================================
    def installTool(self, toolName, ask=True):
        """Install an external tool where runs run, without asking first (asking to install it is the yes). Here, the tool's own
        install(), whose own questions, if it asks any, are asked with ask (True at the keyboard, False answers yes, a function asks
        ask(question)); on another computer, the way Setup installs it (into the runs' environment there,
        or the tool's own install() run there), showing its output. Then verify it. Returns whether its default installation is available."""
        toolClass = self._toolClass(toolName)
        label = toolClass.toolLabel or toolName
        if self._inOwnEnvironment():
            pglMessages.print(f"Installing {label} on this computer …")
            self._installHere(toolClass, ask)
            return self.verifyTool(toolName)
        runnerClass = self.runnerClass()
        # (said with no login: the container's tools are listed here)
        if self._toolsInContainer():
            where = self.runnerHost(self._checkWith(), warn=False) or self.name
            pglMessages.warning(f"{label} was not installed on {where}: tools there come with the {self.container} container.\n\n"
                                + (f"It is in that container already; Verify checks that it runs there." if toolName in runnerClass.containerTools(self.container)
                                   else runnerClass._toolAdvice(toolName, {"container": self.container})))
            return False
        host, commit, facts = self._toolTarget()
        install = runnerClass._toolInstaller(toolName, facts)
        if install is None:
            # the tool's own install(), answering yes to the questions it asks (they were asked here, once)
            install = (f"Run {label}'s own installer there", "import builtins; builtins.input = lambda prompt='': (print(prompt + 'y'), 'y')[1]; "
                       "from pgl.pglExternalTools import pglExternalTool; pglExternalTool.registeredTools()[" + repr(toolName) + "]().install()")
        description, code = install
        pglMessages.print(f"Installing {label} on {host}: {description[0].lower() + description[1:]}.")
        runnerClass._remoteJob(host, runnerClass._toolScript(commit), [commit, code], f"Installing {label}")
        return self.verifyTool(toolName)

    # =====================================================================
    @staticmethod
    def _installHere(toolClass, ask):
        """Run a tool's install() on this computer, asking its questions with ask (as installTool does) rather than at the keyboard."""
        import builtins
        import inspect
        tool = toolClass()
        options = {"confirm": False} if "confirm" in inspect.signature(tool.install).parameters else {}
        original = builtins.input
        if callable(ask) or ask is False:
            builtins.input = lambda prompt="": "y" if pglActionRunnerSSH._confirm(ask, str(prompt).strip()) else "n"
        try:
            tool.install(**options)
        finally:
            builtins.input = original

    # =====================================================================
    def configureTool(self, toolName):
        """Edit an external tool's settings where runs run (its installations and their folders) in the tool's settings dialog
        (pglExternalTool.configure). On another computer, a copy of its tool settings is edited here and written back there (paths are
        that computer's). Returns whether they changed."""
        import tempfile
        toolClass = self._toolClass(toolName)
        if self._inOwnEnvironment():
            before = toolClass._readToolSettings(toolClass._toolSettingsPath())
            toolClass.configure()
            return toolClass._readToolSettings(toolClass._toolSettingsPath()) != before
        # (said with no login: a container's tools are set up as it is built)
        if self._toolsInContainer():
            label = toolClass.toolLabel or toolName
            pglMessages.warning(f"{label} has no settings to configure on {self.name}: tools there come with the {self.container} container, set up as it is built.\n\n"
                                "Verify checks that it runs there; Container, in the runner's settings, chooses another container.")
            return False
        host, commit, _ = self._toolTarget()
        runnerClass = self.runnerClass()
        code = "import json; from pgl.pglExternalTools import pglExternalTool as tool; print('PGLJSON ' + json.dumps(tool._readToolSettings(tool._toolSettingsPath()), default=str))"
        document = runnerClass._toolJSON(host, commit, code, **self._toolOptions())
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "tools.json"
            copy.write_text(json.dumps(document, indent=4), encoding="utf-8")
            toolClass.configure(configFile=copy)
            edited = json.loads(copy.read_text(encoding="utf-8"))
        if edited == document: return False
        code = ("import json; from pgl.pglExternalTools import pglExternalTool as tool; tool._writeToolSettings(tool._toolSettingsPath(), json.loads(" + repr(json.dumps(edited)) + ")); "
                "print('PGLJSON true')")
        runnerClass._toolJSON(host, commit, code, **self._toolOptions())
        pglMessages.message(f"Saved {toolClass.toolLabel or toolName}'s settings on {host}.")
        return True

    # =====================================================================
    def storePassword(self, password):
        """Log in where runs run with password (and Duo, for Sherlock) and, once that works, save it in the keychain (see
        pglActionRunnerSSH.storePassword). Called by the dialog with what was typed; returns "" to clear it. Raises if it fails."""
        if self.runsOn == self.LOCAL: raise ValueError("Runs on this computer need no password.")
        runnerClass = self.runnerClass()
        host = runnerClass._resolveHost(self.runnerHost(self._checkWith()), self._checkWith())
        if host is None: raise ValueError("Say which computer runs run on first (Computer), or use database settings that reach the database over SSH.")
        try:
            runnerClass.storePassword(host, password)
        finally:
            password = None
        # logged in: a Windows computer cannot run runs, so say so now
        try: windows = runnerClass._isWindows(host)
        except Exception: windows = False
        if windows:
            from .pglDialog import pglDialogs
            headline, details = runnerClass._windowsMessage(host)
            pglMessages.warning(f"{headline}\n\n{details}")
            pglDialogs.alert(f"The password works, but {headline[0].lower() + headline[1:]}", "Runs over SSH", details=details, copyText=None)
        return ""

    # =====================================================================
    def passwordNotice(self):
        """What Store in keychain's window says while it checks the password."""
        try:
            runnerClass = self.runnerClass()
            host = runnerClass._resolveHost(self.runnerHost(self._checkWith(), warn=False), self._checkWith(), warn=False)
            login = runnerClass._login(host) if host else None
        except Exception:
            login = None
        duo = " (approve the Duo push on your phone)" if self.runsOn == self.SHERLOCK or (self.runsOn == self.SLURM and self.duo) else ""
        return f"Verifying the password: logging in to {login} with it{duo} …" if login else "Verifying the password …"

    # =====================================================================
    def passwordHint(self):
        """What the empty Password field says: "Password saved (date)" when the keychain has a password for this login, else ""."""
        from .pglPostgres import _pglSSHLogin
        if self.runsOn == self.LOCAL: return ""
        try:
            # quietly: a computer not known yet (e.g. SSH to a database not reached over SSH) just has no hint
            runnerClass = self.runnerClass()
            host = runnerClass._resolveHost(self.runnerHost(self._checkWith(), warn=False), self._checkWith(), warn=False)
            when = _pglSSHLogin.savedWhen(runnerClass._login(host)) if host else None
        except Exception:
            return ""
        from .pglPostgres import _keychainSavedText
        return _keychainSavedText(when)

    # =====================================================================
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        """Save these settings, in ~/.pgl/actionRunners (saveDir()) when filename is omitted."""
        if filename is None: filename = self.saveDir()
        return super().save(filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix)

    # =====================================================================
    def saveDir(self):
        from .pglSettings import pglSettingsManager
        from .pglStorage import pglStorage
        return pglSettingsManager.getActionRunnerSettingsDir() / f"{pglStorage.makeValidFilename(self.name)}.json"


###########################################################################
class pglActionRunnerSettingsList(pglTraitSettings):
    """The runner settings, as pgl.actionRunnerSettings() edits them (add, copy, remove, and the default)."""
    # its dialog comes in front but does not stay there (nor do the logs and prompts of Setup and Verify opened from it), so other
    # windows can be brought in front of them (_pglTraitsDialog)
    dialogStaysOnTop = False
    settingsList = List(Instance(pglActionRunnerSettings), buttons=True, setDefault=True, settingsListKey="name", traitDisplayName="Choose action runner", help="Where pipeline runs run: add, copy, remove and edit them. The default is the one Run on chooses first.")

    # Check load: how busy the computer the chosen runner runs on is (checkLoad, in a window beside the dialog); Make container: a
    # container for runs on Sherlock or Slurm with the external tools chosen (makeContainer)
    buttons = [("Check load", "checkLoad", None, {"window": True, "notice": "checkLoadNotice", "resultLabels": ("Done", "Could not check the load")}), ("Make container", "makeContainer")]
    # Check load at the left, Make container midway between it and Cancel
    buttonsSpread = True

    # =====================================================================
    def __init__(self, settingsList=None):
        super().__init__()
        self.settingsList = list(settingsList) if settingsList else pglActionRunnerSettings.starters()

    # =====================================================================
    def checkLoad(self):
        """How busy the computer the chosen action runner (the one shown) runs on is (pglActionRunnerSettings.checkLoad), printed: Check
        load runs it in a window beside the dialog, whose top line then says it in one line: green, yellow for a warning (e.g. a run
        would wait in the cluster's queue), red if the CPU, memory or disk is critical. Returns {"headline", "level"} for that window, or
        False if it could not be asked."""
        found = self.settingsList[0]._checkLoad(summaryPrinted=False) if self.settingsList else None
        return {"headline": found[0], "level": found[1]} if found else False

    # =====================================================================
    def checkLoadNotice(self):
        """What Check load's window says while it asks (pglActionRunnerSettings.checkLoadNotice)."""
        return self.settingsList[0].checkLoadNotice() if self.settingsList else None

    # =====================================================================
    # Make container
    # =====================================================================
    def makeContainer(self):
        """Make a container runs on Sherlock or Slurm can run in, or rebuild or change an existing one, as chosen in a dialog (pglContainerSettings:
        a new container with its name, or an existing one, with the external tools in it; a problem with the choices is said, and the
        dialog opens again as chosen). First, this checkout must be able to push to its GitHub repository (_pushRefused says what to do
        when it cannot). A new container, or an existing one with other tools: a plan lists the steps, those done here and those left
        to you; once confirmed, a window (pglDialogs.progress) shows each being done: the container is added to (or changed in)
        container/containers.json in this checkout of PGL, that file alone is committed and pushed to GitHub, which builds the container
        (.github/workflows/runnerImages.yml, about an hour; longer with FreeSurfer), and the window waits for the build (closing it
        stops only the waiting). An existing container with the same tools is rebuilt (_rebuildContainer). Then, in Action runners, set
        up an action runner for Sherlock or Slurm with it as its Container and press Setup, which downloads it. Returns True when the containers
        changed (so the dialog lists the new one), else None."""
        from .pglDialog import pglDialogs
        sherlock = pglActionRunnerSherlock
        root = Path(__file__).resolve().parents[1]
        # GitHub builds a container once it is pushed: without permission to push there is nothing Make container can do
        refused = self._pushRefused(root)
        if refused is not None:
            happened, details = refused
            pglMessages.warning(f"{happened}\n\n{details}")
            pglDialogs.alert(happened, "Make container", details=details, copyText=None)
            return None
        chosen = pglContainerSettings()
        while True:
            chosen = pglDialogs.traitsDialog(chosen)
            if chosen is None: return None
            tools = [toolName for toolName in pglContainerSettings.installableTools() if getattr(chosen, f"{toolName}Tool", False)]
            containers = sherlock.containers()
            existing = chosen.make == pglContainerSettings.EXISTING
            name = chosen.existing if existing else " ".join(chosen.name.split())
            if existing and name not in containers: problem = "Choose the container to rebuild or change."
            elif existing and set(containers[name]["tools"]) | set(sherlock.ENVIRONMENT_TOOLS) == set(tools) | set(sherlock.ENVIRONMENT_TOOLS):
                # the same tools: rebuild it (commit and push it, wait for its build, or run its build again)
                return self._rebuildContainer(root, name, tools)
            else: problem = self._containerProblem(name, tools, replacing=name if existing else None)
            if problem is None: break
            pglMessages.warning(f"The container was not made: {problem}")
            pglDialogs.alert("The container was not made", "Make container", details=f"{problem}\n\nMake container opens again with your choices, to change them.", copyText=None)
        replacing = name if existing else None
        plan = self._containerPlan(root, name, tools, replacing=replacing)
        if pglDialogs.confirm(f"{'Change' if replacing else 'Make'} the container {name!r}?", "Make container", details=plan["text"], confirmButtonText=plan["button"]) is not True:
            pglMessages.print(f"The container {name!r} was not {'changed' if replacing else 'made'}.")
            return None
        pglDialogs.progress("Make container", f"{'Changing' if replacing else 'Making'} the container {name!r}", lambda progress, stopRequested: self._makeContainerWork(root, name, tools, plan, progress, stopRequested),
                            geometryKey="pglMakeContainerWindow")
        return True if plan["added"] else None

    # =====================================================================
    # what rebuilding a container offers, by where it is (_containerState): the button beside Cancel
    REBUILD_ACTIONS = {"uncommitted": "Commit and push", "unpushed": "Push", "building": "Wait for the build", "queued": "Wait for the build",
                       "failed": "Run the build again", "cancelled": "Run the build again"}

    def _rebuildContainer(self, root, name, tools):
        """Rebuild the existing container name (its tools unchanged), by where it is (_containerState): what happened is said with what
        can be done next beside Cancel (REBUILD_ACTIONS: commit and push it, push it, wait for GitHub's build, or run a failed or
        cancelled build again), which a window (pglDialogs.progress) then does, waiting for the build; built, or with nothing to do,
        it only says so. Returns None (the containers listed do not change)."""
        from .pglDialog import pglDialogs
        state, happened, details, build = self._containerState(root, name)
        pglMessages.print(f"\n{happened}\n\n{details}")
        button = self.REBUILD_ACTIONS.get(state)
        if button is None:
            pglDialogs.alert(happened, "Make container", details=details, copyText=None)
            return None
        if pglDialogs.confirm(happened, "Make container", details=details, confirmButtonText=button) is not True:
            pglMessages.print(f"The container {name!r} was not rebuilt.")
            return None
        plan = self._containerPlan(root, name, tools, replacing=name)
        if state in ("uncommitted", "unpushed") and not plan["push"]:
            happened = f"The container {name!r} cannot be {'committed and pushed' if state == 'uncommitted' else 'pushed'} from here: {plan['reason']}."
            pglMessages.warning(happened)
            pglDialogs.alert(happened, "Make container", copyText=None)
            return None
        since = None
        if state in ("failed", "cancelled"):
            since = time.time()
            problem = self._rerunBuild(build)
            if problem is not None:
                happened = "GitHub's build could not be started again from here."
                details = f"{problem}\n\nOpen the build's page and press Re-run jobs there: {build['url']}"
                pglMessages.warning(f"{happened}\n\n{details}")
                pglDialogs.alert(happened, "Make container", details=details, copyText=None)
                return None
            pglMessages.print(f"GitHub is building the container {name!r} again ({build['url']}).")
        pglDialogs.progress("Make container", f"Rebuilding the container {name!r}", lambda progress, stopRequested: self._makeContainerWork(root, name, tools, plan, progress, stopRequested, change=False, since=since),
                            geometryKey="pglMakeContainerWindow")
        return None

    # =====================================================================
    @staticmethod
    def _rerunBuild(build):
        """Run GitHub's failed or cancelled build (_imageBuild's) again, with GitHub's command-line tool (gh run rerun, which needs its
        login: gh auth login). Returns None once it is started, else why not."""
        runID = build["url"].rstrip("/").rsplit("/", 1)[-1]
        repository = pglActionRunnerSherlock._githubRepository()
        if shutil.which("gh") is None: return "GitHub's command-line tool (gh) is not installed here."
        try: result = subprocess.run(["gh", "run", "rerun", runID, "--repo", repository], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as error: return f"gh run rerun did not finish: {pglMessages.formatError(error)}"
        if result.returncode == 0: return None
        return f"gh run rerun said: {(result.stderr or result.stdout).strip() or f'exit status {result.returncode}'} (gh auth login logs it in)."

    # =====================================================================
    @staticmethod
    def _containerProblem(name, tools, replacing=None):
        """Why a container named name with tools (tool names) cannot be made, or None if it can; replacing: the existing container it
        replaces (the user agreed), else a container of that name already is the problem."""
        sherlock = pglActionRunnerSherlock
        containers = sherlock.containers()
        if not name: return "Give it a name, e.g. PGL with eye tracking."
        same = next((other for other in containers if other.casefold() == name.casefold()), None)
        if same is not None and same != replacing: return f"There is a container named {same!r} already: choose another name, or choose An existing container to rebuild or change it."
        twin = next((other for other, entry in containers.items() if other != replacing and set(entry["tools"]) == set(sherlock.ENVIRONMENT_TOOLS) | set(tools)), None)
        if twin is not None: return f"The container {twin!r} has those tools already: in Action runners, choose it as an action runner's Container instead."
        if "neuropythy" in tools and "freesurfer" not in tools: return "Neuropythy needs FreeSurfer (it carries atlases from FreeSurfer's fsaverage): choose FreeSurfer too."
        return None

    # =====================================================================
    @staticmethod
    def _git(root, *arguments, timeout=60):
        """git in root, never asking for a password (there is no terminal to type it in): it fails instead, saying why."""
        environment = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        environment.setdefault("GIT_SSH_COMMAND", "ssh -o BatchMode=yes")
        try: return subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True, timeout=timeout, env=environment)
        except (OSError, subprocess.TimeoutExpired) as error: return subprocess.CompletedProcess(arguments, 1, "", pglMessages.formatError(error))

    # =====================================================================
    @classmethod
    def _workflowURL(cls, root):
        """The page of the workflow that builds the containers (Runner images, in the GitHub repository's Actions), or None if the
        checkout's remote is not on GitHub."""
        repository = pglActionRunnerSherlock._githubRepository()
        return f"https://github.com/{repository}/actions/workflows/{pglActionRunnerSherlock.IMAGE_WORKFLOW}" if repository else None

    # =====================================================================
    @classmethod
    def _containerState(cls, root, name):
        """Where the container name (listed in CONTAINERS_FILE in this checkout, root) is, as (state, what happened: one short line, the
        details and what to do, GitHub's build of it or None): state "uncommitted" (changed here, not committed), "unpushed" (committed,
        not pushed), "published" (built: set up an action runner with it), "unnamed" (its image cannot be named), or that of GitHub's
        build of it (_imageBuild: "failed", "building", "queued", "cancelled", "built" but not public), or "unbuilt" (no build of it)."""
        sherlock = pglActionRunnerSherlock
        relative = sherlock.CONTAINERS_FILE
        tools = pglActionRunner._joinWords(pglActionRunner._toolLabels([tool for tool in sherlock.containers()[name]["tools"] if tool not in sherlock.ENVIRONMENT_TOOLS])) or "no other external tools"
        listed = f"{relative} in this checkout ({root}) lists the container {name!r} with {tools}."
        # its entry in that file here, as last committed, and on GitHub (the branch this checkout pushes to)
        def entry(revision=None):
            try: text = (root / relative).read_text(encoding="utf-8") if revision is None else cls._git(root, "show", f"{revision}:{relative}").stdout
            except OSError: return None
            try: return next((each for each in json.loads(text)["containers"] if each.get("name") == name), None)
            except (ValueError, KeyError, TypeError): return None

        here, committed = entry(), entry("HEAD")
        if here != committed:
            return ("uncommitted", f"The container {name!r} is changed here but not committed, so GitHub has not built it.",
                    f"{listed} GitHub builds it once that file is committed and pushed: Commit and push does that, then waits for the build.", None)
        if committed != entry("@{u}"):
            return ("unpushed", f"The container {name!r} is committed here but not pushed, so GitHub has not built it.",
                    f"{listed} GitHub builds it once it is pushed: Push does that, then waits for the build.", None)
        commit = cls._git(root, "rev-parse", "HEAD").stdout.strip()
        try: published = sherlock._imagePublished(commit, name)
        except ValueError as error: return "unnamed", f"The container {name!r} cannot be named for commit {commit[:7]}.", str(error), None
        if published is True:
            return ("published", f"The container {name!r} is built, with those tools: there is nothing to rebuild.",
                    f"{listed} In Action runners, choose it as a Sherlock or Slurm action runner's Container and press Setup, which downloads it.", None)
        build = sherlock._imageBuild(commit, name)
        happened, details = sherlock._unpublishedReason(commit, name, build=build)
        return (build["state"] if build else "unbuilt"), happened, f"{listed} {details}", build

    # =====================================================================
    @classmethod
    def _pushRefused(cls, root):
        """Why this checkout (root) cannot push to the GitHub repository its branch pushes to, as (what happened: one short line, the
        details and the choices: a fork of PGL, or asking the repository's owner), or None if it can (or cannot be asked here: no
        branch that pushes, which Make container's plan says). Asked with git push --dry-run, which uses the login a push would use,
        is refused without permission to push, and pushes nothing."""
        upstream = cls._git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}").stdout.strip()
        if "/" not in upstream: return None
        remote, branch = upstream.split("/", 1)
        tried = cls._git(root, "push", "--dry-run", "--quiet", remote, f"HEAD:refs/heads/{branch}", timeout=60)
        if tried.returncode == 0: return None
        said = (tried.stderr or tried.stdout).strip()
        # behind or diverged: allowed to push, which the plan deals with (pull first)
        if "rejected" in said and ("non-fast-forward" in said or "fetch first" in said): return None
        url = cls._git(root, "remote", "get-url", remote).stdout.strip()
        repository = pglActionRunnerSherlock._githubRepository() or url
        owner = repository.split("/")[0] if "/" in repository else "its owner"
        loggedOut = any(text in said for text in ("could not read Username", "terminal prompts disabled", "Authentication failed", "Permission denied (publickey)"))
        happened = (f"Git is not logged in to GitHub here, so it cannot push to {repository} to make a container."
                    if loggedOut else f"You do not have permission to push to {repository}, so you cannot make a container there.")
        lines = [f"GitHub builds a container once it is committed and pushed to PGL's repository, so Make container needs to push to {repository} "
                 f"(the {remote} remote of this checkout, {root}). Git said: {said.splitlines()[-1] if said else 'nothing'}", ""]
        if loggedOut: lines += [f"If you can push there, push once from a terminal (git -C {root} push), which logs git in, then press Make container again.", "", "If you cannot:"]
        else: lines.append("Your choices:")
        lines += [f"1. Make your own copy of PGL on GitHub (a fork: Fork, on github.com/{repository}), point this checkout at it "
                  f"(git -C {root} remote set-url {remote} https://github.com/<your account>/pgl.git), and turn on Actions in it (its Actions tab). "
                  "Make container then makes containers there, and clusters download them from your fork.",
                  f"2. Ask the owner of {repository} ({owner} on GitHub) to give you permission to push to it, or to make the container for you."]
        return happened, "\n".join(lines)

    # =====================================================================
    @classmethod
    def _containerPlan(cls, root, name, tools, replacing=None):
        """The steps of making the container (replacing: the existing one it replaces, of the same name), as Make container's plan shows
        them: {"text", "button" (its confirm button), "replacing", "push"
        (whether it is committed and pushed here: this checkout is on a branch that pushes to GitHub and is not behind it),
        "reason" (why not), "branch", "upstream", "url" (the workflow's page), "added" (set once it is added)}."""
        sherlock = pglActionRunnerSherlock
        relative = sherlock.CONTAINERS_FILE
        labels = pglActionRunner._joinWords(pglActionRunner._toolLabels(tools)) or "no other external tools"
        environment = pglActionRunner._joinWords(pglActionRunner._toolLabels(sherlock.ENVIRONMENT_TOOLS))
        branch = cls._git(root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        upstream = cls._git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}").stdout.strip()
        plan = {"push": False, "reason": None, "branch": branch, "upstream": upstream, "url": cls._workflowURL(root), "added": False, "replacing": replacing}
        notes = []
        if not branch or branch == "HEAD" or not upstream:
            plan["reason"] = f"this checkout ({root}) is not on a branch that pushes to GitHub"
            first = "Switch this checkout to a branch that pushes to GitHub, then commit that file and push it"
        else:
            fetched = cls._git(root, "fetch", "--quiet", timeout=120)
            behind = cls._git(root, "rev-list", "--count", "HEAD..@{u}").stdout.strip()
            ahead = cls._git(root, "rev-list", "--count", "@{u}..HEAD").stdout.strip()
            if fetched.returncode == 0 and behind not in ("", "0"):
                plan["reason"] = f"this checkout is {behind} commit(s) behind {upstream}"
                first = f"Pull what is on GitHub first (git -C {root} pull), then commit that file and push it"
            else:
                plan["push"] = True
                if ahead not in ("", "0"): notes.append(f"This checkout has {ahead} other commit(s) not on GitHub yet: pushing sends them too.")
                if fetched.returncode != 0: notes.append(f"GitHub could not be reached to compare ({(fetched.stderr or '').strip()}): pushing may fail.")
        long = ", longer with FreeSurfer" if "freesurfer" in tools else ""
        build = f"GitHub builds it (the Runner images workflow{': ' + plan['url'] if plan['url'] else ''}): about an hour{long}."
        yours = [f"In Action runners, set up an action runner for Sherlock or Slurm (or edit one) with Container {name!r}.",
                 "Press Setup on it, which downloads the container to the cluster (Setup says if the build is not done yet)."]
        if replacing:
            current = pglActionRunner._joinWords(pglActionRunner._toolLabels([tool for tool in sherlock.containers()[replacing]["tools"] if tool not in sherlock.ENVIRONMENT_TOOLS])) or "no other external tools"
            yours = [f"Press Setup on each Sherlock or Slurm action runner with Container {name!r}, which downloads the new one (runs with them cannot start until then)."]
        add = f"Replace it in {relative} in this checkout of PGL ({root}); it has {current} now." if replacing else f"Add it to {relative} in this checkout of PGL ({root})."
        if plan["push"]:
            here = [add,
                    f"Commit only that file on {branch} and push it to GitHub ({upstream}).",
                    f"Wait while {build} Dismiss there closes that window: the build goes on."]
        else:
            here = [add]
            yours = [f"{first} (git -C {root} commit --only {relative} && git -C {root} push). It is not done here: {plan['reason']}.",
                     f"Wait while {build}"] + yours

        def numbered(steps, start): return "\n".join(f"{number}. {step}" for number, step in enumerate(steps, start))
        plan["text"] = (f"The container {name!r} will have {labels}, besides PGL's environment ({environment}), which every container has.\n\n"
                        f"Done here, in a window that shows each step:\n{numbered(here, 1)}\n\nThen, yourself:\n{numbered(yours, len(here) + 1)}"
                        + ("\n\n" + "\n".join(notes) if notes else ""))
        plan["button"] = ("Replace container" if replacing else "Make container") if plan["push"] else ("Replace in the file" if replacing else "Add container")
        plan["after"] = ([f"In Action runners (in the database viewer, or pgl.actionRunnerSettings()), press Setup on each Sherlock or Slurm action runner with Container {name!r}, which downloads the new one."]
                         if replacing else
                         [f"In Action runners (in the database viewer, or pgl.actionRunnerSettings()), set up an action runner for Sherlock or Slurm (or edit one) with Container {name!r}.",
                          "Then press Setup on it, which downloads the container to the cluster."])
        return plan

    # =====================================================================
    # how often, and how long at most, Make container's window asks whether GitHub has built the container
    BUILD_CHECK_SECONDS = 60
    BUILD_WAIT_HOURS = 4
    # and how often it asks GitHub how the build is going (GitHub answers 60 questions an hour asked without logging in)
    BUILD_STATE_SECONDS = 300

    def _makeContainerWork(self, root, name, tools, plan, progress, stopRequested, change=True, since=None):
        """Make container's steps, as its window (pglDialogs.progress) runs them: add the container to CONTAINERS_FILE (change; False to
        rebuild it as listed); then, if the plan says so, commit that file alone and push it (each only if not done yet), and wait for
        GitHub to build it (asking the registry every BUILD_CHECK_SECONDS, at most BUILD_WAIT_HOURS; Dismiss closes the window, the build going on),
        stopping if GitHub's build of it started after since (a time.time(); None: the push, if pushed now, else any) fails. Returns
        (lines: what happened and what to do next, outcome)."""
        sherlock = pglActionRunnerSherlock
        relative = sherlock.CONTAINERS_FILE
        path = root / relative
        after = plan["after"]
        url = f" ({plan['url']})" if plan["url"] else ""
        toolText = ", ".join(tools) or "no tools besides PGL's environment"
        replacing = plan.get("replacing")
        # add it to (or change it in) that file, unless it is rebuilt as listed
        if change:
            progress(0.0, 0.05, f"{'Replacing' if replacing else 'Adding'} {name!r} in {relative}")
            try:
                listing = json.loads(path.read_text(encoding="utf-8"))
                existing = next((entry for entry in listing["containers"] if entry.get("name") == replacing), None) if replacing else None
                # a container replaced keeps its image and label (what its images are named by), with the tools chosen
                if existing is not None: existing["tools"] = tools
                else: listing["containers"].append({"name": name, "image": "pgl-runner", "label": re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")[:40] or "custom", "tools": tools})
                path.write_text(json.dumps(listing, indent=2) + "\n", encoding="utf-8")
            except (OSError, ValueError, KeyError, AttributeError) as error:
                return [f"The container was not made: {path} could not be read and changed ({pglMessages.formatError(error)}). Is this a checkout of PGL's repository?"], "failed"
            plan["added"] = True
            pglMessages.print(f"{'Replaced' if replacing else 'Added'} the container {name!r} ({toolText}) in {path}.")
        manual = f"git -C {root} commit --only {relative} && git -C {root} push"
        # commit that file, if it is changed here
        if self._git(root, "status", "--porcelain", "--", relative).stdout.strip():
            if not plan["push"]:
                return [f"{name!r} is {'changed' if replacing else 'added'} in {relative}, but it was not committed: {plan['reason']}.", f"Next, commit and push it ({manual}); GitHub then builds it{url}.", *after], "done"
            progress(0.05, 0.1, f"Committing {relative}")
            committed = self._git(root, "commit", "--only", "-m", f"Runner containers: {name} ({toolText}), {'replaced' if replacing else 'made'} with Make container", "--", relative)
            if committed.returncode != 0:
                return [f"{relative} could not be committed: {(committed.stderr or committed.stdout).strip()}", f"Commit and push it yourself ({manual}); GitHub then builds it{url}.", *after], "failed"
            pglMessages.print(f"Committed {relative} as {self._git(root, 'rev-parse', '--short', 'HEAD').stdout.strip()}.")
        commit = self._git(root, "rev-parse", "HEAD").stdout.strip()
        # and push it, if that commit is not on GitHub yet
        pushedAt = None
        if self._git(root, "rev-list", "@{u}..HEAD", "--", relative).stdout.strip():
            if not plan["push"]:
                return [f"{name!r} is committed, but it was not pushed: {plan['reason']}.", f"Next, push it (git -C {root} push); GitHub then builds it{url}.", *after], "done"
            progress(0.1, 0.15, f"Pushing commit {commit[:7]} to {plan['upstream']}")
            pushed = self._git(root, "push", timeout=180)
            if pushed.returncode != 0:
                return [f"Commit {commit[:7]} (the container {name!r}) was made, but could not be pushed to {plan['upstream']}: {(pushed.stderr or pushed.stdout).strip()}",
                        f"Push it (git -C {root} push); GitHub then builds it{url}.", *after], "failed"
            pushedAt = time.time()
            pglMessages.print(f"Pushed commit {commit[:7]} to {plan['upstream']}: GitHub is building the container{url}.")
        since = since if since is not None else pushedAt
        expected = 120.0 if "freesurfer" in tools else 60.0
        waiting = f"Waiting for GitHub to build it (about {'two hours' if expected > 60 else 'an hour'}; Dismiss closes this window, the build goes on)"
        started, asked = time.monotonic(), None
        while True:
            # GitHub's build of it (the run started by this push, or run again): a failed or cancelled one ends the waiting, saying so
            if asked is None or time.monotonic() - asked >= self.BUILD_STATE_SECONDS:
                asked = time.monotonic()
                build = sherlock._imageBuild(commit, name, since=since)
                if build is not None and build["state"] in ("failed", "cancelled"):
                    happened, details = sherlock._unpublishedReason(commit, name, build=build)
                    pglMessages.warning(f"{happened}\n\n{details}")
                    return [happened, "", details], "failed"
            try: published = sherlock._imagePublished(commit, name)
            except Exception as error: published, why = None, pglMessages.formatError(error)
            else: why = "the registry could not be asked"
            minutes = (time.monotonic() - started) / 60.0
            if published is True: break
            fraction = 0.15 + 0.8 * min(minutes / expected, 1.0)
            progress(fraction, fraction, f"{waiting}: {int(minutes)} min so far", dismiss=True)
            pglMessages.print(f"{int(minutes)} min: not built yet" + (f" ({why})" if published is None else ""))
            if minutes > 60.0 * self.BUILD_WAIT_HOURS:
                return [f"GitHub has not finished building {name!r} after {self.BUILD_WAIT_HOURS} hours: the Runner images workflow{url} says why.", "Once it is built:", *after], "failed"
            for _ in range(self.BUILD_CHECK_SECONDS):
                if stopRequested():
                    return [f"Stopped waiting. GitHub goes on building {name!r} (the Runner images workflow{url}).", "Once it is built:", *after], "stopped"
                time.sleep(1)
        pglMessages.print(f"The container {name!r} is built.")
        return [f"The container {name!r} is built.", "Next:", *after], "done"


###########################################################################
# External tools: a dialog for each, on any action runner, and one listing them
###########################################################################
class pglExternalToolSettings(pglTraitSettings):
    """One external tool on one action runner (chosen in the External tools list): its status there, and Install, Configure and
    Verify, which call the runner settings' installTool, configureTool and verifyTool (as a notebook does). pgl.externalTools() and
    the database viewer's External tools open it (pglExternalToolSettings.open("freesurfer", "lagavulin") opens one)."""
    toolName = Unicode("", visible=False, help="The tool (its pglExternalTool toolName)")
    runnerName = Unicode("", visible=False, help="The action runner it is installed, configured and verified on ("": the default)")
    status = Unicode("", statusFunction="statusText", fullWidth=True, traitDisplayName="Status", help="The tool's saved status on that action runner (read there; Verify checks it again)")
    installButton = Bool(False, isButton=True, runFunction="install", traitDisplayName="Install", help="Install the tool on that action runner (asking first), in a window showing what it does, then verify it")
    configureButton = Bool(False, isButton=True, clickFunction="configure", traitDisplayName="Configure", help="Edit the tool's settings on that action runner: its installations and their folders")
    verifyButton = Bool(False, isButton=True, runFunction="verify", traitDisplayName="Verify", help="Check the tool on that action runner (launching it) and save what it finds, in a window showing what it finds")
    okButtonLabel = "Done"

    # =====================================================================
    @property
    def dialogTitle(self):
        """The dialog window's title: the tool's name and the action runner."""
        try: label = pglActionRunnerSettings._toolClass(self.toolName).toolLabel or self.toolName
        except ValueError: label = "External tool"
        return f"{label} on {self.runnerName}" if self.runnerName else label

    # =====================================================================
    @classmethod
    def open(cls, toolName, runnerName=None):
        """Show the dialog for the tool named toolName (e.g. "freesurfer") on the action runner runnerName (None: the default)."""
        from .pglDialog import pglDialogs
        pglActionRunnerSettings._toolClass(toolName)
        pglDialogs.traitsDialog(cls(toolName=toolName, runnerName=_externalToolsRunner(runnerName).name))

    # =====================================================================
    def _runnerSettings(self):
        return _externalToolsRunner(self.runnerName or None)

    # =====================================================================
    def statusText(self):
        return self._runnerSettings().toolStatusText(self.toolName)

    # =====================================================================
    def install(self, ask=True):
        return self._runnerSettings().installTool(self.toolName, ask=ask)

    # =====================================================================
    def verify(self, ask=None):
        return self._runnerSettings().verifyTool(self.toolName)

    # =====================================================================
    def configure(self):
        self._runnerSettings().configureTool(self.toolName)


# =========================================================================
def _externalToolsRunner(runnerName=None):
    """The action runner settings named runnerName (None: the default), for the External tools dialogs; ValueError if there are none."""
    from .pglSettings import pglSettingsManager
    settings = pglSettingsManager.getActionRunnerSettings(runnerName)
    if settings is None: raise ValueError(f"There is no action runner {runnerName!r} (Action runners edits them).")
    return settings


# =========================================================================
class _pglExternalToolsListBase(pglTraitSettings):
    """What the External tools list (pglExternalToolsList, made from this by _externalToolsListClass) does: the action runner chosen at
    its top, each tool's state there (colors its button), and each tool's dialog on that runner."""
    # each tool's state, read once for all the buttons (toolStates) and kept STATESECONDS: (runnerName, time.monotonic(), states)
    STATESECONDS = 5.0
    _statesLock = threading.Lock()

    # =====================================================================
    @classmethod
    def open(cls, runnerName=None):
        """Show the list, on the action runner runnerName (None: the default) first."""
        from .pglDialog import pglDialogs
        from .pglSettings import pglSettingsManager
        names = [settings.name for settings in pglSettingsManager.getActionRunnerSettings(returnSettingsList=True)]
        first = _externalToolsRunner(runnerName).name
        pglDialogs.traitsDialog(pglExternalToolsList(runner=[first] + [name for name in names if name != first]))

    # =====================================================================
    def _runnerName(self):
        """The action runner chosen (None: the default)."""
        return self.runner[0] if self.runner else None

    # =====================================================================
    def _toolStates(self):
        """Each tool's state on the action runner chosen (pglActionRunnerSettings.toolStates), read once for the buttons asking together."""
        with self._statesLock:
            runnerName, cached = self._runnerName(), getattr(self, "_statesRead", None)
            if cached is not None and cached[0] == runnerName and time.monotonic() - cached[1] < self.STATESECONDS: return cached[2]
            try: states = _externalToolsRunner(runnerName).toolStates()
            except Exception as error: states = {"": ("", f"Could not read the tools' status on {runnerName or 'the default action runner'}: {pglMessages.formatError(error)}")}
            self._statesRead = (runnerName, time.monotonic(), states)
            return states

    # =====================================================================
    def _toolStateOf(self, toolName):
        states = self._toolStates()
        return states.get(toolName, states.get("", ("", "")))

    # =====================================================================
    def _openTool(self, toolName):
        """A tool's dialog on the action runner chosen, for the list's button to show beside the list (its opensBeside); the states are
        read again when it closes (the list's buttons are colored again then, and what was done in it can change them)."""
        with self._statesLock: self._statesRead = None
        return pglExternalToolSettings(toolName=toolName, runnerName=_externalToolsRunner(self._runnerName()).name)


# =========================================================================
def _externalToolsListClass():
    """The class of the dialog listing PGL's external tools (pglExternalToolsList): the action runner at its top, and a full width
    button for each tool registered (pglExternalTool.registeredTools), colored by its state there (green installed and verified,
    yellow installed but not verified, gray not installed), opening its pglExternalToolSettings on that runner. Made once, as this
    module is imported, so the dialog's own process (pglDialogs.traitsDialog) makes the same class."""
    from .pglExternalTools import pglExternalTool
    namespace = {"__module__": __name__, "__qualname__": "pglExternalToolsList", "okButtonLabel": "Done", "dialogTitle": "External tools",
                 "__doc__": "PGL's external tools on an action runner, a button for each, colored by its state there: it opens the tool's dialog (status, Install, Configure, Verify). pgl.externalTools() shows it.",
                 "runner": List(Unicode(), default_value=[], fullWidth=True, checkingFormat="{} (checking status…)", traitDisplayName="Action runner", help="Where the tools are installed, configured and verified: one of the action runners (this computer, another computer over SSH, or a Slurm cluster such as Sherlock; Action runners in the database viewer edits them)")}
    for name, tool in pglExternalTool.registeredTools().items():
        label = tool.toolLabel or name
        namespace[f"{name}Button"] = Bool(False, isButton=True, clickFunction=f"open_{name}", opensBeside=True, stateFunction=f"state_{name}", stateOn=["runner"], traitDisplayName=label,
                                          help=f"{label} on the action runner chosen: its status, and Install, Configure and Verify there, in a dialog beside this one. Green: installed and verified "
                                               "(on a runner whose tools come with its container, such as Sherlock: in that container); yellow: installed but not verified; gray: not installed")
        namespace[f"open_{name}"] = (lambda self, name=name: self._openTool(name))
        namespace[f"state_{name}"] = (lambda self, name=name: self._toolStateOf(name))
    return type("pglExternalToolsList", (_pglExternalToolsListBase,), namespace)


pglExternalToolsList = _externalToolsListClass()


# =========================================================================
def _containerSettingsClass():
    """The class of Make container's dialog (pglContainerSettings, see pglActionRunnerSettingsList.makeContainer): a new container with
    its name, or an existing one (choosing it checks its tools), and a check for each external tool registered (pglExternalTool.registeredTools). Those of PGL's environment, which every container
    has, are checked and cannot be changed; those container/Dockerfile cannot install (MATLAB, which is licensed, and FastSurfer, which
    PGL runs only on Apple-silicon Macs) cannot be chosen. Made once, as this module is imported, so the dialog's own process makes the
    same class."""
    from .pglExternalTools import pglExternalTool
    sherlock = pglActionRunnerSherlock
    # why a tool cannot be chosen (the rest container/Dockerfile cannot install)
    unavailable = {"matlab": "MATLAB is licensed, so it is in no container", "fastsurfer": "PGL runs FastSurfer only on Apple-silicon Macs (FreeSurfer runs everywhere)"}
    notes = {"freesurfer": " A larger container (about 10 GB more). Runs read its license on the cluster (Setup copies yours).",
             "neuropythy": " It needs FreeSurfer (its fsaverage): choose FreeSurfer too.", "afni": " AFNI's own build for Rocky Linux 8."}
    # (none, where PGL is not a checkout of its repository: there is no Dockerfile to build from)
    try: installable = tuple(sherlock._environmentDefinition().RUNNER_TOOLS)
    except (OSError, ImportError, AttributeError, SyntaxError): installable = ()
    # the tools, in three sections: those to choose from; those every container has (checked, fixed); those none can have
    tools = pglExternalTool.registeredTools()
    chosen = [name for name in tools if name in installable and name not in sherlock.ENVIRONMENT_TOOLS]
    always = [name for name in tools if name in sherlock.ENVIRONMENT_TOOLS]
    never = [name for name in tools if name not in chosen and name not in always]
    # a new container, or an existing one (rebuilt with the same tools, or changed)
    NEW, EXISTING = "A new container", "An existing container"

    def existingChoices(self):
        """The containers there are (pglActionRunnerSherlock.containers()), for the dialog's dropdown."""
        return list(sherlock.containers())

    def showTools(self, change):
        """Choosing an existing container checks the tools it has (to change them, or rebuild it as it is)."""
        if self.make != EXISTING: return
        containers = sherlock.containers()
        if self.existing not in containers:
            if not containers: return
            self.existing = next(iter(containers))
        for toolName in chosen: setattr(self, f"{toolName}Tool", toolName in containers[self.existing]["tools"])

    namespace = {"__module__": __name__, "__qualname__": "pglContainerSettings", "okButtonLabel": "Continue", "dialogTitle": "Make container",
                 "__doc__": "Make container's choices: a new container with its name, or an existing one, and the external tools in it (see pglActionRunnerSettingsList.makeContainer).",
                 "NEW": NEW, "EXISTING": EXISTING, "firstTraits": ("make",),
                 "make": Enum([NEW, EXISTING], default_value=NEW, traitDisplayName="Make", help="A new container, with a name you give it; or an existing one, to rebuild it (with the same tools) or change its tools"),
                 "name": Unicode("", traitDisplayName="Name", contingentOn="make", contingentValues=[NEW], contingentHide=True, help="The new container's name, as an action runner's Container lists it (for Sherlock and Slurm), e.g. PGL with eye tracking"),
                 "existing": Unicode("", choicesFunction="existingChoices", traitDisplayName="Container", contingentOn="make", contingentValues=[EXISTING], contingentHide=True,
                                     help="The container to rebuild (keep its tools) or change (check other tools)"),
                 "existingChoices": existingChoices, "_showTools": observe("make", "existing")(showTools),
                 # the first container, so its dropdown has nothing to show as (none)
                 "_existingDefault": default("existing")(lambda self: next(iter(sherlock.containers()), "")),
                 "installableTools": classmethod(lambda cls: installable)}
    for names, section in ((chosen, "External tools"), (always, "In every container (PGL's environment)"), (never, "Not available")):
        for number, toolName in enumerate(names):
            label = tools[toolName].toolLabel or toolName
            heading = {"section": section} if number == 0 else {}
            if toolName in always: trait = Bool(True, enabled=False, traitDisplayName=label, help=f"{label} is part of PGL's environment, which every container has", **heading)
            elif toolName in chosen: trait = Bool(toolName == "afni", traitDisplayName=label, help=f"Put {label} in the container.{notes.get(toolName, '')}", **heading)
            else: trait = Bool(False, enabled=False, traitDisplayName=label, help=unavailable.get(toolName, f"container/Dockerfile cannot install {label} yet"), **heading)
            namespace[f"{toolName}Tool"] = trait
    return type("pglContainerSettings", (pglTraitSettings,), namespace)


pglContainerSettings = _containerSettingsClass()


###########################################################################
# Reporting what a run is doing, from its process
###########################################################################
class _pglRunLogStore:
    """Keeps a copy of a run's log in the database's storage, so the database viewer shows it from any computer
    (pglDatabase._storeActionRunLog, migration 0034): from a thread of its own while the run goes on, about every
    interval seconds when the log has changed, but never sooner than PACING times as long as the last copy took to store
    after it (so it takes little of a slow link), and soon after a step ends; then once more, from the run's own thread,
    as it ends (finish). A database without migration 0034 stores nothing. Nothing here prints (the log would record it),
    and a copy that cannot be stored is tried again later; the copy stored before stays meanwhile."""

    PACING = 10.0
    # a step ending asks for a copy at least this soon (still paced)
    STEP_SECONDS = 10.0
    # the last copy, as the run ends: how long each try may take, and how many tries
    FINAL_SECONDS = 120.0
    FINAL_TRIES = 2

    # =====================================================================
    def __init__(self, postgres, runID, logPath, *, interval):
        self.postgres, self.runID, self.logPath, self.interval = postgres, runID, logPath, interval
        self.store, self.access, self.prepared = None, None, False
        self.lock, self.wake, self.stopping, self.soon = threading.Lock(), threading.Event(), False, False
        self.thread, self.lastError, self.stored = None, None, 0

    # =====================================================================
    def start(self):
        """Start keeping copies (if the run writes a log)."""
        if not self.logPath: return
        self.thread = threading.Thread(target=self.work, name=f"pglActionRun{self.runID}Log", daemon=True)
        self.thread.start()

    # =====================================================================
    def event(self, event):
        """A _pglRunActivity event: a step ending asks for a copy soon."""
        if event.get("kind") == "step" and event.get("state") != "started":
            with self.lock: self.soon = True
            self.wake.set()

    # =====================================================================
    def snapshot(self):
        """The log as written so far (what is buffered flushed first); None if it cannot be read."""
        for stream in (sys.stdout, sys.stderr):
            try: stream.flush()
            except Exception: pass
        try:
            with open(self.logPath, "rb") as log:
                return log.read(os.path.getsize(self.logPath))
        except OSError:
            return None

    # =====================================================================
    def storeNow(self):
        """Store a copy if the log changed; returns whether one was stored. Raises on errors."""
        from .pglDatabase import pglDatabase, pglDatabaseAccess
        if not self.prepared:
            self.store = pglDatabase._prepareActionRunLogStore(self.postgres, self.runID)
            self.prepared = True
        if self.store is None: return False
        content = self.snapshot()
        if content is None: return False
        if self.access is None: self.access = pglDatabaseAccess(self.postgres)
        try:
            stored = pglDatabase._storeActionRunLog(self.postgres, self.store, self.access, content)
        except Exception:
            # storage reached afresh next time
            self.closeAccess()
            raise
        if stored: self.stored += 1
        return stored

    # =====================================================================
    def closeAccess(self):
        access, self.access = self.access, None
        if access is not None:
            try: access.close()
            except Exception: pass

    # =====================================================================
    def work(self):
        # the next copy is due interval seconds after the last one was stored (the first: after the run started), or after a
        # step ends, STEP_SECONDS; either way, at least PACING times as long as storing the last one took
        lastEnd, took = time.monotonic(), 0.0
        while not self.stopping:
            with self.lock: soon = self.soon
            paced = max(self.STEP_SECONDS, self.PACING * took)
            wait = lastEnd + (paced if soon else max(self.interval, paced)) - time.monotonic()
            if wait > 0:
                # woken early by a step ending (or stopping): work out the wait again
                self.wake.wait(wait)
                self.wake.clear()
                continue
            with self.lock: self.soon = False
            started = time.monotonic()
            try:
                self.storeNow()
                self.lastError = None
            except Exception as error:
                self.lastError = error
            lastEnd = time.monotonic()
            took = lastEnd - started
            # a database with nowhere to point a run at its log (before migration 0034): nothing more to do
            if self.prepared and self.store is None: break

    # =====================================================================
    def finish(self):
        """Stop the thread, then store the last copy (the whole log as the run ends), tried FINAL_TRIES times; a copy that cannot
        be stored is left as the one stored before. Says so (level 1) only if no copy could be stored at all."""
        self.stopping = True
        self.wake.set()
        if self.thread is not None: self.thread.join(timeout=self.FINAL_SECONDS)
        if not self.logPath or (self.thread is not None and self.thread.is_alive()): return
        error = None
        for attempt in range(self.FINAL_TRIES):
            try:
                self.storeNow()
                error = None
                break
            except Exception as exception:
                error = exception
                if attempt + 1 < self.FINAL_TRIES: time.sleep(2)
        self.closeAccess()
        if error is not None and not self.stored:
            pglMessages.warning(f"Run {self.runID}'s log could not be kept in the database (it is still at {self.logPath}): {pglMessages.formatError(error)}", level=1)


# =========================================================================
class _pglRunReporter:
    """Keeps a run's row up to date from its process: claims it, then from a thread of its own reports what the run is
    doing (its steps, progress and stages, from _pglRunActivity) over one connection (reopened if it drops). Progress
    goes with the heartbeat (every heartbeat seconds); a step starting or ending, or a stage (loading, saving), goes
    sooner, but at most every stepInterval seconds. Updates in between replace each other, so the database sees one
    small UPDATE per report however busy the run is. A cancel request read with a report interrupts the run's main
    thread (KeyboardInterrupt), so its actions end as they do on Ctrl-C."""

    # =====================================================================
    def __init__(self, postgres, runID, *, stepInterval, heartbeat):
        self.postgres, self.runID, self.stepInterval, self.heartbeat = postgres, runID, stepInterval, heartbeat
        self.connectionContext, self.connection = None, None
        self.pending, self.lock, self.wake, self.stopping, self.urgent = {}, threading.Lock(), threading.Event(), False, False
        self.thread, self.pipeline, self.steps, self.stepStarted = None, None, [], None
        self.cancelRequested = False
        self.interruptible = True
        # interrupts held back while saving or removing a checkpoint (uninterrupted), and whether one came meanwhile
        self.holding, self.heldInterrupt = 0, False

    # =====================================================================
    def connect(self):
        if self.connection is not None: return self.connection
        self.connectionContext = self.postgres.connect()
        self.connection = self.connectionContext.__enter__()
        if self.connection is None:
            self.connectionContext = None
            raise RuntimeError("The database connection was refused (no saved password?).")
        return self.connection

    # =====================================================================
    def disconnect(self):
        context, self.connectionContext, self.connection = self.connectionContext, None, None
        if context is not None:
            try: context.__exit__(None, None, None)
            except Exception: pass

    # =====================================================================
    def claim(self, **where):
        """Take the run ('starting' to 'running'); returns its record, or None. Starts reporting."""
        from .pglDatabase import pglDatabase
        record = pglDatabase._claimActionRun(self.connect(), self.postgres, self.runID, **where)
        if record is None:
            self.disconnect()
            return None
        self.cancelRequested = bool(record["cancelRequested"])
        self.thread = threading.Thread(target=self.work, name=f"pglActionRun{self.runID}Reporter", daemon=True)
        self.thread.start()
        return record

    # =====================================================================
    def begin(self, pipeline, done=0):
        """The pipeline about to run: its steps, all to do but the first done (resumed: those an earlier run did)."""
        self.pipeline = pipeline
        self.steps = [{"index": index, "name": action.name, "state": "SUCCESS" if index < done else "pending", "seconds": None} for index, action in enumerate(pipeline.actions)]
        self.send(stepCount=len(self.steps), stepsJSON=json.dumps(self.steps), urgent=True)

    # =====================================================================
    def stage(self, text):
        """What the run is doing outside its steps (loading the pipeline, saving the checkpoint)."""
        self.send(progressText=str(text), urgent=True)

    # =====================================================================
    def event(self, event):
        """A _pglRunActivity event: this run's pipeline's steps (not those of pipelines nested in it), progress and stages."""
        kind = event.get("kind")
        if kind == "step":
            if event.get("owner") is not self.pipeline: return
            # the step's place in the pipeline (its steps run one at a time, so not counted from the first run by this call)
            position = event["index"]
            if not 0 <= position < len(self.steps): return
            step = self.steps[position]
            if event["state"] == "started":
                step["state"], self.stepStarted = "running", time.monotonic()
                self.send(stepIndex=position, stepName=event["name"], stepStartedAt="now", stepsJSON=json.dumps(self.steps), progressText=f"{event['name']} — starting", urgent=True)
            else:
                step["state"] = event["state"]
                if self.stepStarted is not None: step["seconds"] = round(time.monotonic() - self.stepStarted, 1)
                self.send(stepsJSON=json.dumps(self.steps), urgent=True)
        elif kind == "progress":
            fraction = event.get("fraction")
            self.send(progressText=event.get("text"), **({"progressFraction": min(1.0, max(0.0, float(fraction)))} if fraction is not None else {}))
        elif kind == "stage":
            self.send(progressText=event.get("text"))

    # =====================================================================
    def report(self, **fields):
        """Write fields to the run's record now, over a short connection of its own (the reporting thread keeps its own);
        True once written. For what must be recorded before the run goes on, e.g. the checkpoint that now holds its work,
        before the one it replaces is removed. Raises if the database cannot be reached (persist tries again)."""
        from .pglDatabase import pglDatabase
        with self.postgres.connect() as connection:
            if connection is None: raise RuntimeError("The database connection was refused (no saved password?).")
            pglDatabase._reportActionRun(connection, self.postgres, self.runID, fields)
        with self.lock:
            for key in fields: self.pending.pop(key, None)
        return True

    # =====================================================================
    def send(self, urgent=False, **fields):
        """Queue fields to report: with the next heartbeat, or if urgent (a step, a stage) within stepInterval seconds of the last report."""
        with self.lock:
            self.pending.update(fields)
            if urgent and not self.urgent:
                self.urgent = True
                self.wake.set()

    # =====================================================================
    def work(self):
        from .pglDatabase import pglDatabase
        # claiming the run was its first heartbeat
        lastSent = time.monotonic()
        while not self.stopping:
            with self.lock: urgent = self.urgent
            wait = lastSent + (self.stepInterval if urgent else self.heartbeat) - time.monotonic()
            if wait > 0:
                # woken early by an urgent change (or stopping): work out the wait again
                self.wake.wait(wait)
                self.wake.clear()
                continue
            with self.lock: fields, self.pending, self.urgent = self.pending, {}, False
            try:
                cancel = pglDatabase._reportActionRun(self.connect(), self.postgres, self.runID, fields)
                lastSent = time.monotonic()
            except Exception:
                # sent again with the next report, over a new connection (a heartbeat later, not at once)
                with self.lock: self.pending = {**fields, **self.pending}
                self.disconnect()
                lastSent = time.monotonic()
                continue
            if cancel and not self.cancelRequested:
                self.cancelRequested = True
                self.interruptMain()

    # =====================================================================
    def holdInterrupts(self):
        """In the main thread, take over interrupts (Ctrl-C, and Cancel, which arrives as one), so uninterrupted() can hold them back.
        Returns what handled them before (for releaseInterrupts), or None if they were not taken over."""
        if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGINT"): return None
        def interrupted(signum, frame):
            if self.holding:
                self.heldInterrupt = True
                return
            raise KeyboardInterrupt
        return signal.signal(signal.SIGINT, interrupted)

    # =====================================================================
    def releaseInterrupts(self, previous):
        """Give interrupts back to what handled them before holdInterrupts()."""
        if previous is not None: signal.signal(signal.SIGINT, previous)

    # =====================================================================
    @contextmanager
    def uninterrupted(self, actAfter=True):
        """Hold back interrupts (Cancel, Ctrl-C) while saving or removing a checkpoint, which must not stop half way. One that
        came meanwhile (or a cancel request read meanwhile) interrupts as soon as it is done, if actAfter; else it is dropped."""
        self.holding += 1
        try:
            yield
        finally:
            self.holding -= 1
        if self.holding == 0 and self.heldInterrupt:
            self.heldInterrupt = False
            if actAfter: raise KeyboardInterrupt
        if self.holding == 0 and actAfter and self.cancelRequested: raise KeyboardInterrupt

    # =====================================================================
    def abandoned(self):
        """Whether the run was cancelled with Abandon (pglDatabase._actionRunAbandoned): what it saved is to be removed."""
        from .pglDatabase import pglDatabase
        def ask():
            try:
                return pglDatabase._actionRunAbandoned(self.connect(), self.postgres, self.runID)
            except Exception:
                self.disconnect()
                raise
        try:
            return self.persist("reading whether the run was abandoned", ask, isFailure=lambda abandoned: False, ending=True)
        except Exception:
            return False

    # =====================================================================
    def interruptMain(self):
        """Stop the run's main thread as Ctrl-C does (its actions record the interruption); while a checkpoint is being saved or
        removed, as soon as that is done (uninterrupted)."""
        if not self.interruptible: return
        if self.holding:
            self.heldInterrupt = True
            return
        if os.name == "posix": os.kill(os.getpid(), signal.SIGINT)
        else:
            import _thread
            _thread.interrupt_main()

    # =====================================================================
    def finish(self, state, *, resultSessionID=None, error=None):
        """Stop reporting, and record how the run ended with its last report. An "interrupted" run ended as cancelled if
        it was asked to cancel (by the time it stopped), else as failed."""
        from .pglDatabase import pglDatabase
        self.interruptible = False
        self.stopping = True
        self.wake.set()
        if self.thread is not None: self.thread.join(timeout=30)
        with self.lock: fields, self.pending = self.pending, {}
        if self.steps: fields["stepsJSON"] = json.dumps(self.steps)
        def record():
            nonlocal state, error
            try:
                if state == "interrupted":
                    if not self.cancelRequested: self.cancelRequested = pglDatabase._reportActionRun(self.connect(), self.postgres, self.runID, {})
                    state, error = ("cancelled", None) if self.cancelRequested else ("failed", "Interrupted (not by Cancel).")
                pglDatabase._finishActionRun(self.connect(), self.postgres, self.runID, state, resultSessionID=resultSessionID, error=error, fields=fields)
            except Exception:
                self.disconnect()
                raise
        # tried a few times; while the network is down, as long as it takes (persist)
        try:
            for attempt in range(3):
                try:
                    self.persist(f"recording how the run ended ({state})", record, isFailure=lambda value: False, ending=True)
                    return
                except Exception as exception:
                    if attempt == 2: pglMessages.warning(f"Could not record how run {self.runID} ended ({state}): {pglMessages.formatError(exception)}")
                    else: time.sleep(2)
        finally:
            self.disconnect()

    ################################################################
    # Network outages: wait for the network to come back, then try again
    ################################################################
    # how long to wait before trying again after a network failure (doubling each time, up to the most), and how often to say it is still waiting
    NETWORK_RETRY_SECONDS = 10.0
    NETWORK_RETRY_MAX_SECONDS = 60.0
    NETWORK_NOTICE_SECONDS = 600.0

    # =====================================================================
    def persist(self, what, operation, *, isFailure=lambda value: value is None, ending=False):
        """operation(), tried again for as long as it takes when it fails while a connection failed or dropped
        (_pglNetworkActivity.failedSince): it raised, or returned a failure (isFailure, e.g. None from a load or save that
        warned). Waits for the network between tries (awaitNetwork). A failure with no network failure meanwhile is
        returned (or raised) as usual. what says what is being done ("saving checkpoint 'X'"), for the log."""
        attempts = 0
        while True:
            mark = _pglNetworkActivity.failureMark()
            try:
                value = operation()
            except (KeyboardInterrupt, _pglRunFailed):
                raise
            except Exception:
                if not _pglNetworkActivity.failedSince(mark): raise
            else:
                if not isFailure(value) or not _pglNetworkActivity.failedSince(mark): return value
            attempts += 1
            self.awaitNetwork(what, attempts, ending=ending)

    # =====================================================================
    def awaitNetwork(self, what, attempts, *, ending=False):
        """Wait until the database answers again, after what failed attempts times in a row because the network did:
        a while first (NETWORK_RETRY_SECONDS, doubling with each failure in a row), then checking until it answers, less
        often as the wait goes on (up to every NETWORK_RETRY_MAX_SECONDS). Ctrl-C stops the wait, and so does Cancel
        (read once the network is back), unless the run is ending (ending), when it waits to record how it ended."""
        lost = _pglNetworkActivity.lastFailure()
        reason = f" ({lost[0]}: {lost[1]})" if lost else ""
        pglMessages.message(f"Run {self.runID}: the network failed while {what}{reason}. Trying again once it is back (attempt {attempts + 1}).")
        self.stage(f"Waiting for the network to come back ({what})")
        started = time.monotonic()
        notice = started + self.NETWORK_NOTICE_SECONDS
        delay = min(self.NETWORK_RETRY_SECONDS * 2 ** (attempts - 1), self.NETWORK_RETRY_MAX_SECONDS)
        while True:
            self.sleep(delay, ending=ending)
            if self.networkAnswers(): break
            delay = min(delay * 2, self.NETWORK_RETRY_MAX_SECONDS)
            if time.monotonic() >= notice:
                pglMessages.message(f"Run {self.runID}: still waiting for the network ({(time.monotonic() - started) / 60:.0f} min so far), to go on {what}.")
                notice += self.NETWORK_NOTICE_SECONDS
        pglMessages.message(f"Run {self.runID}: the network is back after {(time.monotonic() - started) / 60:.1f} min; {what} again.")

    # =====================================================================
    def sleep(self, seconds, *, ending=False):
        """Wait, stopping (KeyboardInterrupt) for Ctrl-C or a cancel request, even one held back while saving (uninterrupted); if ending, only for Ctrl-C."""
        end = time.monotonic() + seconds
        while True:
            if self.heldInterrupt or (self.cancelRequested and not ending):
                self.heldInterrupt = False
                raise KeyboardInterrupt
            left = end - time.monotonic()
            if left <= 0: return
            time.sleep(min(left, 1.0))

    # =====================================================================
    def networkAnswers(self):
        """Whether the database answers (a connection and one query, which also clears its recorded failure)."""
        try:
            with self.postgres.connect() as connection:
                # no connection without a network problem (e.g. no saved password): the next try says what is wrong
                if connection is not None: connection.execute("SELECT 1")
            return True
        except KeyboardInterrupt:
            raise
        except Exception:
            return False


# =========================================================================
if __name__ == "__main__":
    # run as the package's module (not this __main__ copy), so its classes are the ones the rest of pgl uses
    from pgl.pglActionRunner import pglActionRunner as _runner
    sys.exit(_runner._main())
