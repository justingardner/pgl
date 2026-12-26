################################################################
#   filename: pglActionRunner.py
#    purpose: Run a saved pipeline on a session, here or in a
#             process of its own, with what it is doing recorded
#             in the database (action_runs, migration 0027)
#         by: JLG
#       date: December 25, 2026
################################################################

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

from traitlets import Bool, HasTraits, Int, Unicode, Union

from .pglMessages import pglMessages
from .pglProgress import _pglNetworkActivity, _pglRunActivity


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
    """
    pipeline = Union([Int(min=0), Unicode()], default_value=None, allow_none=True, help="The saved pipeline to run: its name or ID")
    sessionID = Int(default_value=None, allow_none=True, min=0, help="The checkpoint to run it on")
    checkpointName = Unicode(default_value=None, allow_none=True, help="Name of the checkpoint the result is saved as; None uses the pipeline's name (resuming: the checkpoint's)")
    resume = Bool(False, help="Run the steps waiting to run on the checkpoint (sessionID), from a run that stopped part way, instead of a pipeline")
    settingsName = Unicode(default_value=None, allow_none=True, help="Database settings to use; None uses the default")
    runID = Int(default_value=None, allow_none=True, help="The run, once started (its row in action_runs)")

    # what kind of runner this is, as recorded (action_runs.runner); subclasses set it
    RUNNER = None
    # A database round trip can take 150-250 ms and many runs and viewers share the database, so a run reports
    # rarely: its progress with its heartbeat, once a minute, and a step starting or ending soon after (at most every
    # STEP_SECONDS). A cancel request is read with each report (a run here is interrupted at once, see _interrupt).
    HEARTBEAT_SECONDS = 60.0
    STEP_SECONDS = 10.0
    # a running run silent for this long (three missed heartbeats) is not responding; one not started by START_SECONDS is lost
    SILENT_SECONDS = 3 * HEARTBEAT_SECONDS + 15
    START_SECONDS = 240.0
    ENDED = ("succeeded", "failed", "cancelled")
    # conditions of a run still at work (see _condition): a silent one may yet report again
    ACTIVE = ("starting", "running", "cancelling", "silent")
    # runner kinds: their classes (filled in as subclasses are defined)
    _runners = {}

    # =====================================================================
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.RUNNER: pglActionRunner._runners[cls.RUNNER] = cls

    # =====================================================================
    def __init__(self, pipeline=None, sessionID=None, **kwargs):
        super().__init__(pipeline=pipeline, sessionID=sessionID, **kwargs)

    # =====================================================================
    # Running
    # =====================================================================
    def start(self):
        """Start the run in a process of its own and return its runID at once, or None if it could not start (a
        warning says why). The process goes on if this Python, or the database viewer, quits."""
        runID = self._record()
        if runID is None: return None
        try:
            self._launch(runID)
        except Exception as error:
            reason = f"Its process could not be started: {pglMessages.formatError(error)}"
            self._endLost(runID, reason)
            pglMessages.warning(f"Run {runID} did not start. {reason}")
            return None
        return runID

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
        alive = cls._runners.get(record["runner"], pglActionRunner)._alive(record)
        if alive is False: return "lost"
        silence = record["silenceSeconds"] or 0
        if state == "starting": return "lost" if silence > cls.START_SECONDS else "starting"
        if silence > cls.SILENT_SECONDS: return "silent"
        return "cancelling" if record["cancelRequested"] else "running"

    # =====================================================================
    @classmethod
    def _lostReason(cls, record):
        if record["state"] == "starting": return f"Its process did not start within {cls.START_SECONDS:.0f} s."
        return "Its process ended without saying how the run ended (it may have crashed, or been stopped)."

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
        """The end of the run's log (at most maxBytes of it, as text), if it can be read from here; else None.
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
        if self.sessionID is None or (self.pipeline is None) != self.resume:
            pglMessages.warning("Supply the pipeline to run (its name or ID) and the sessionID to run it on, or the sessionID of a checkpoint with steps waiting to run and resume=True.")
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
                pipelineID, pipelineName, recipeHash = None, summary.get("pipelineName") or "Configured actions", checkpoint["pendingHash"]
                checkpointName = self.checkpointName or checkpoint["checkpointName"] or pipelineName
            else:
                with pglMessages.collectWarnings() as warnings:
                    pipeline = pglDatabase.loadPipeline(self.pipeline, settings=profile)
                if pipeline is None:
                    pglMessages.warning(f"The run did not start: pipeline {self.pipeline!r} could not be loaded. " + (warnings[-1] if warnings else ""))
                    return None
                reference = pipeline._catalogReference
                pipelineID, pipelineName, recipeHash = reference["pipelineID"], pipeline.name, reference["recipeHash"]
                checkpointName = self.checkpointName or pipeline.name
            # the run's own settings: what its process needs, and where it runs (lightweight, JSON)
            configuration = json.dumps(self._configuration(profile))
            runID = pglDatabase._createActionRun(postgres, kind="pipeline", runner=self.RUNNER, inputSessionID=self.sessionID, pipelineID=pipelineID,
                                                 pipelineName=pipelineName, recipeHash=recipeHash, checkpointName=checkpointName,
                                                 configurationJSON=configuration, username=profile.username)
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
        if self.resume: configuration["resume"] = True
        return configuration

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
        try:
            claim = lambda: reporter.claim(host=socket.gethostname(), pid=os.getpid(), processStartedAt=cls._processStartTime(os.getpid()), pglVersion=cls._pglVersion(), logPath=logPath)
            record = reporter.persist("starting", claim, isFailure=lambda record: False)
        except Exception as error:
            pglMessages.warning(f"Run {runID} could not run: {pglMessages.formatError(error)}")
            return None
        if record is None:
            pglMessages.warning(f"Run {runID} is not waiting to start (it has started already, or ended).")
            return None
        pglMessages.message(f"Run {runID}: pipeline {record['pipelineName']!r} on checkpoint {record['inputSessionID']}, saved as {record['checkpointName']!r}.")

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
                def said(prefix):
                    return prefix + ("\n\n" + "\n\n".join(warnings[-3:]) if warnings else "")

                def discard(sessionIDs):
                    """Remove checkpoints this run saved that it no longer needs; those that cannot be removed now are tried again later."""
                    for sessionID in sessionIDs:
                        if sessionID == inputSessionID or sessionID in saved: continue
                        removed = reporter.persist(f"removing checkpoint {sessionID}", lambda: pglDatabase._discardCheckpoint(sessionID, settings=profile), isFailure=lambda removed: not removed, ending=True)
                        if not removed and sessionID not in leftover: leftover.append(sessionID)
                        elif sessionID in leftover: leftover.remove(sessionID)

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
                        reporter.send(resultSessionID=sessionID, urgent=True)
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
                    checkpointName = record["checkpointName"] or checkpoint["checkpointName"] or pipeline.name
                    reporter.begin(pipeline, done=first)
                else:
                    pipeline = reporter.persist(f"loading pipeline {record['pipelineName']!r}", lambda: pglPipeline.loadPipeline(record["pipelineID"], settings=profile))
                    if pipeline is None: raise _pglRunFailed(said(f"Pipeline {record['pipelineName']!r} could not be loaded (it may have been deleted)."))
                    if pipeline._catalogReference["recipeHash"] != record["recipeHash"]:
                        raise _pglRunFailed(f"Pipeline {record['pipelineName']!r} was changed after this run was started. Start it again to run the pipeline as it is now.")
                    checkpointName = record["checkpointName"] or pipeline.name
                    reporter.begin(pipeline)
                    reporter.stage(f"Loading checkpoint {inputSessionID}")
                    session = reporter.persist(f"loading checkpoint {inputSessionID}", lambda: pglDatabase.loadSession(inputSessionID, settings=profile))
                    if session is None: raise _pglRunFailed(said(f"Checkpoint {inputSessionID} could not be loaded."))
                    if session._pendingActions() is not None:
                        pglMessages.warning(f"Checkpoint {inputSessionID} has actions waiting to run; this run runs pipeline {pipeline.name!r} instead, and its checkpoints do not keep them.", level=1)
                    # the pipeline's steps, queued on the session
                    session._configuredPipeline, pipeline._configuredCompleted, first = pipeline, 0, 0
                    save(session)
                working = session
                with _pglRunActivity.listen(reporter.event):
                    for index in range(first, len(pipeline.actions)):
                        action = pipeline.actions[index]
                        attempts = 0
                        while True:
                            mark = _pglNetworkActivity.failureMark()
                            result = working._runQueue(count=1)
                            if result is not None and getattr(pipeline, "_configuredCompleted", 0) == index + 1: break
                            if not _pglNetworkActivity.failedSince(mark):
                                raise _pglRunFailed(said(f"Step {index + 1} ({action.name}) did not complete. Checkpoint {latest()} holds the steps before it, with it and those after it waiting to run."))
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
        launchCommand = commands.add_parser("launch", help="start a recorded run in a process of its own on this computer, as pglActionRunnerLocal.start() does (pglActionRunnerSSH starts runs this way)")
        launchCommand.add_argument("runID", type=int)
        launchCommand.add_argument("--settingsName", default=None)
        checkCommand = commands.add_parser("check", help="check this computer is ready for runs (database, tools), writing what was found as JSON (pglActionRunnerSSH.verify)")
        checkCommand.add_argument("--settingsName", default=None)
        checkCommand.add_argument("--out", required=True, help="where to write what was found (JSON)")
        checkCommand.add_argument("--detach", action="store_true", help="check in a process of its own (on macOS, in the desktop session, where the keychain is)")
        arguments = parser.parse_args(argv)
        if arguments.command == "launch":
            return 0 if pglActionRunnerLocal._startHere(arguments.runID, arguments.settingsName) else 1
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
        if arguments.command == "check":
            found = cls._checkHere(arguments.settingsName)
            temporary = Path(arguments.out).with_suffix(".partial")
            temporary.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(found, default=str), encoding="utf-8")
            temporary.replace(arguments.out)
            return 0
        # Cancel arrives as an interrupt (see _pglRunReporter)
        if hasattr(signal, "SIGINT"): signal.signal(signal.SIGINT, signal.default_int_handler)
        resultSessionID = cls._execute(arguments.runID, settingsName=arguments.settingsName, logPath=arguments.log)
        return 0 if resultSessionID is not None else 1

    # =====================================================================
    @classmethod
    def _checkHere(cls, settingsName):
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
                profile = pglDatabase.getSettings(settingsName=settingsName)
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
    @classmethod
    def _startHere(cls, runID, settingsName, *, raiseErrors=False):
        """Start a recorded run in a process of its own on this computer (python -m pgl.pglActionRunner launch, which
        pglActionRunnerSSH uses on the computer it runs on). Returns whether it started; raises instead if raiseErrors."""
        try:
            logPath = cls._logPath(runID)
            logPath.parent.mkdir(parents=True, exist_ok=True)
            cls._startDetached(cls._command(runID, settingsName, logPath), logPath, dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg"), what=f"Run {runID}")
            return True
        except Exception as error:
            if raiseErrors: raise
            pglMessages.warning(f"Run {runID} did not start: {pglMessages.formatError(error)}")
            return False

    # =====================================================================
    @classmethod
    def _startDetached(cls, command, logPath, environment, *, what="The command"):
        """Start command in a process of its own that goes on when this program quits, its output to logPath: on macOS
        as PGL Run (an app of its own, in the desktop session), else (or if that fails) as a process in a session of its own."""
        if sys.platform == "darwin":
            try:
                return cls._launchMacApp(command, logPath, environment)
            except Exception as error:
                pglMessages.warning(f"{what} could not start as an app of its own ({pglMessages.formatError(error)}), so it was started from this program "
                                    "instead. It stops if this program (e.g. the database viewer, or the editor running this notebook) quits.", level=1)
        with open(logPath, "ab") as log:
            options = dict(start_new_session=True) if os.name == "posix" else dict(creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       cwd=str(Path.home()), env=environment, close_fds=True, **options)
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


###########################################################################
# A run on another computer, over SSH
###########################################################################
class pglActionRunnerSSH(pglActionRunner):
    """Run a saved pipeline on a session on another computer reached over SSH (e.g. lagavulin, the database's server),
    so it goes on whatever happens to this one (closed, asleep, off the network). See pglActionRunner.

    The run uses this computer's latest commit of PGL (HEAD), never uncommitted changes: start() sends the commit to the
    other computer (git push over SSH, so it need not be on GitHub) and runs it there from a checkout of that commit, in
    an environment made for runs, both under ~/.pgl/runner there (REMOTE_HOME). It warns about code here with changes not
    committed, since the run does not have them. There, the run reads the database and storage with that computer's
    settings profile of the same name (on the database's server they are local, with no SSH). On macOS the run starts
    in the desktop session (as PGL Run, see pglActionRunnerLocal), where it can read the database password from the
    keychain, so someone must be logged in at that computer.

    verify() checks the other computer is ready (SSH, desktop login, conda, the checkout, the environment, the settings
    profile and database, external tools) and says what is missing; setup() makes or updates what it can, asking first.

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
    # how long verify() waits for the check in the desktop session (it validates external tools, which can take a while)
    CHECK_SECONDS = 300
    # files whose uncommitted changes start() warns about: code the run would use (not notebooks or documents)
    CODE_SUFFIXES = (".py", ".pyx", ".c", ".cpp", ".h", ".m", ".yml", ".yaml", ".toml", ".cfg")
    # what the environment is made from: its definition in a commit (install.py renders it from this file)
    ENVIRONMENT_DEFINITION = "scripts/makeEnvironments.py"
    # the commit a run started here runs (set by start())
    _commit = None

    # =====================================================================
    # Running
    # =====================================================================
    def start(self):
        """Send this computer's latest commit to the other computer if it does not have it, then start the run there.
        Returns its runID at once, or None if it could not start (a warning says why)."""
        target = self._prepare()
        if target is None: return None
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
    def _prepare(self):
        """Ready the other computer for a run of this computer's latest commit: the commit sent, its checkout made, the
        environment checked. Returns (host, commit), or None (a warning says why)."""
        host = self._resolveHost(self.host, self.settingsName)
        if host is None: return None
        commit = self._localCommit(warn=True)
        if commit is None: return None
        try:
            facts = self._remoteFacts(host, commit)
            problem = self._readyCommit(host, commit, facts)
            if problem is None:
                facts = self._remoteFacts(host, commit)
                problem = self._environmentProblem(commit, facts)
        except Exception as error:
            problem = f"{host} could not be reached over SSH: {pglMessages.formatError(error)}"
        if problem is not None:
            pglMessages.warning(f"The run did not start: {problem}")
            return None
        self.host, self._commit = host, commit
        return host, commit

    # =====================================================================
    def _launch(self, runID):
        """Start the run on the other computer (python -m pgl.pglActionRunner launch there, from the commit's checkout, with the runs' environment)."""
        script = self._remotePrelude + '''
cd "$runner/code/$1" || exit 3
touch "$runner/code/$1"
PYTHONPATH="$PWD" PATH="$runner/env/bin:$PATH" exec "$runner/env/bin/python" -m pgl.pglActionRunner launch "$2" --settingsName "$3"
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
            result = cls._remote(host, 'ps -p "$1" -o command= || true', [str(record["pid"])], timeout=20)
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
        host = cls._recordConfiguration(record).get("host")
        if not host or not record.get("logPath"): return None
        try:
            result = cls._remote(host, 'tail -c "$1" "$2"', [str(int(maxBytes)), record["logPath"]], timeout=20)
        except Exception:
            return None
        return result.stdout if result.returncode == 0 else None

    # =====================================================================
    # Checking and setting up the other computer
    # =====================================================================
    @classmethod
    def verify(cls, host=None, settingsName=None):
        """Check the other computer is ready for runs and print what was found, with what to do about anything missing:
        SSH, the desktop login (macOS), conda, this computer's latest commit and its checkout there, the runs' environment,
        and, checked there in the desktop session: the settings profile of the same name, the database, and external
        tools (AFNI, MATLAB, GLMsingle, dcm2niix). Returns whether it is ready."""
        host = cls._resolveHost(host, settingsName)
        if host is None: return False
        commit = cls._localCommit(warn=True)
        if commit is None: return False
        settingsName = cls._profileName(settingsName)
        pglMessages.print(f"Checking {host} for runs (settings {settingsName!r}, commit {commit[:7]}):")
        try:
            facts = cls._remoteFacts(host, commit)
        except Exception as error:
            cls._printCheck(False, "SSH", f"{host} could not be reached: {pglMessages.formatError(error)}", "Check that `ssh " + host + "` works from a terminal without a password prompt (an SSH key).")
            return False
        checks = cls._shellChecks(host, commit, facts)
        found = None
        if all(ok for ok, *_ in checks if ok is not None) and facts.get("env") and facts.get("checkout"):
            pglMessages.print(f"  … checking the database and tools on {host}" + (" in the desktop session" if facts.get("os") == "Darwin" else "") + " (external tools can take a minute)")
            found = cls._remoteCheck(host, commit, settingsName)
        checks += cls._foundChecks(host, settingsName, facts, found)
        for check in checks: cls._printCheck(*check)
        ready = all(ok is not False for ok, *_ in checks) and found is not None
        pglMessages.print(f"{host} is ready for runs." if ready else f"{host} is not ready for runs: see above. pglActionRunnerSSH.setup({host!r}, settingsName={settingsName!r}) fixes what it can.")
        return ready

    # =====================================================================
    @classmethod
    def setup(cls, host=None, settingsName=None, *, ask=True):
        """Make or update, on the other computer, what runs need, asking before each change (unless ask=False): the
        repository and this computer's latest commit (sent over SSH) with its checkout, the runs' environment (made, or
        updated when the commit's environment definition changed: python install.py --prefix ~/.pgl/runner/env
        --no-editable there, which takes a while), and missing external tools that can be installed without anyone at
        that computer (dcm2niix, GLMsingle, the MATLAB Engine; AFNI from conda-forge). Then verify(). Returns whether it is ready."""
        host = cls._resolveHost(host, settingsName)
        if host is None: return False
        commit = cls._localCommit(warn=True)
        if commit is None: return False
        settingsName = cls._profileName(settingsName)
        try:
            facts = cls._remoteFacts(host, commit)
        except Exception as error:
            pglMessages.warning(f"{host} could not be reached over SSH: {pglMessages.formatError(error)}. Check that `ssh {host}` works from a terminal without a password prompt (an SSH key).")
            return False
        if not facts.get("conda"):
            if not cls._confirm(ask, f"{host} has no conda. Install Miniforge in ~/miniforge3 there (no administrator password needed)?"): return cls.verify(host, settingsName)
            if cls._remoteJob(host, cls._miniforgeScript(), [], "Installing Miniforge") != 0: return False
            facts = cls._remoteFacts(host, commit)
        if not (facts.get("commit") and facts.get("checkout")):
            if not cls._confirm(ask, f"Send commit {commit[:7]} to {host} and make its checkout in ~/{cls.REMOTE_HOME}/code?"): return cls.verify(host, settingsName)
            problem = cls._readyCommit(host, commit, facts)
            if problem is not None:
                pglMessages.warning(problem)
                return False
            facts = cls._remoteFacts(host, commit)
        wanted = cls._environmentStamp(commit)
        if not facts.get("env") or facts.get("envStamp") != wanted:
            update = bool(facts.get("env"))
            question = (f"Update the runs' environment on {host} (commit {commit[:7]} changed its definition)?" if update else
                        f"Make the runs' environment on {host} (~/{cls.REMOTE_HOME}/env, a few GB; this takes 10-30 minutes)?")
            if not cls._confirm(ask, question): return cls.verify(host, settingsName)
            if cls._remoteJob(host, cls._environmentScript(), [commit, wanted, "update" if update else "create"], "Updating the environment" if update else "Making the environment") != 0: return False
            # the checkout's native extensions (macOS) are built with the environment's Python
            cls._readyCommit(host, commit, cls._remoteFacts(host, commit), rebuild=True)
        pglMessages.print(f"Checking the database and tools on {host} …")
        found = cls._remoteCheck(host, commit, settingsName)
        for tool in (found or {}).get("tools", []):
            if tool.get("available") or not tool.get("isDefault"): continue
            install = cls._toolInstaller(tool["toolName"], facts)
            if install is None:
                pglMessages.print(f"  {tool['label']} is not available on {host}: {tool.get('diagnostic') or tool.get('status')}. {cls._toolAdvice(tool['toolName'], facts)}")
                continue
            description, code = install
            if not cls._confirm(ask, f"{tool['label']} is not available on {host}. {description}?"): continue
            cls._remoteJob(host, cls._toolScript(), [commit, code], f"Installing {tool['label']}")
        return cls.verify(host, settingsName)

    # =====================================================================
    # This computer's commit
    # =====================================================================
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
            if changed:
                shown = ", ".join(changed[:8]) + (f", and {len(changed) - 8} more" if len(changed) > 8 else "")
                pglMessages.warning(f"These code files have changes that are not committed, so runs on another computer do not have them (they run commit {commit[:7]}): {shown}. "
                                    "Commit them first if the run needs them.", level=1)
        return commit

    # =====================================================================
    @classmethod
    def _environmentStamp(cls, commit):
        """What the runs' environment is made from at commit: the git object of its definition (a change to it means the environment needs updating)."""
        root = Path(__file__).resolve().parents[1]
        try:
            return subprocess.run(["git", "-C", str(root), "rev-parse", f"{commit}:{cls.ENVIRONMENT_DEFINITION}"], capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    # =====================================================================
    @classmethod
    def _environmentProblem(cls, commit, facts):
        """Why the runs' environment there cannot run commit (with what to do), or None."""
        host = facts["host"]
        if not facts.get("env"): return f"there is no environment for runs on {host} yet. Make it with pglActionRunnerSSH.setup({host!r})."
        if facts.get("envStamp") != cls._environmentStamp(commit):
            return f"commit {commit[:7]} changed the environment runs need, so the one on {host} needs updating first. Update it with pglActionRunnerSSH.setup({host!r})."
        return None

    # =====================================================================
    # The other computer
    # =====================================================================
    # shell definitions every remote script starts with
    _remotePrelude = 'runner="$HOME/' + REMOTE_HOME + '"\n'

    # =====================================================================
    @classmethod
    def _resolveHost(cls, host, settingsName):
        """The computer to run on: host, else the database's SSH server (settings profile settingsName). None if neither (a warning says why)."""
        if host: return host
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        profile = pglDatabase.getSettings(settingsName=settingsName)
        postgres = pglPostgres.fromSettings(settings=profile) if profile is not None else None
        if postgres is not None and postgres.connectionTransport == "ssh" and postgres.sshHost:
            return f"{postgres.sshUser}@{postgres.sshHost}" if postgres.sshUser else postgres.sshHost
        pglMessages.warning("Say which computer to run on (host=...): the database is not reached over SSH, so its server cannot be assumed.")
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
    def _remote(cls, host, script, arguments=(), *, timeout=None):
        """Run a shell script on host (/bin/sh, whatever the login shell), with arguments ($1, $2, ...), over the SSH connection shared with
        the database's (pglPostgresTransport._sshMaster). Returns the subprocess.CompletedProcess (text)."""
        from .pglPostgres import pglPostgresTransport
        ssh = shutil.which("ssh")
        if ssh is None: raise RuntimeError("OpenSSH (ssh) was not found on this computer.")
        user, _, name = host.rpartition("@")
        server = SimpleNamespace(sshHost=name, sshPort=22, sshUser=user, connectTimeoutSeconds=cls.SSH_TIMEOUT_SECONDS)
        master = pglPostgresTransport._sshMaster(ssh, server) if pglPostgresTransport._sshControlMasterSupported() else None
        command = [ssh] + (["-S", master["controlPath"]] if master else ["-o", "BatchMode=yes", "-o", f"ConnectTimeout={cls.SSH_TIMEOUT_SECONDS}"]) + (["-l", user] if user else [])
        command += [name, "/bin/sh -s -- " + shlex.join(arguments)]
        return subprocess.run(command, input=script, capture_output=True, text=True, timeout=timeout or cls.SSH_TIMEOUT_SECONDS, check=False)

    # =====================================================================
    @classmethod
    def _remoteFacts(cls, host, commit):
        """What the other computer has, in one SSH exchange: its system, desktop login, conda, git, compiler, free space, and
        the runner's repository, commit, checkout and environment. A dict (raises if it cannot be reached)."""
        script = cls._remotePrelude + r'''
commit="$1"
echo "os=$(uname -s)"; echo "arch=$(uname -m)"; echo "user=$(id -un)"
if [ "$(uname -s)" = Darwin ]; then echo "macos=$(sw_vers -productVersion)"; echo "console=$(stat -f %Su /dev/console)"; fi
conda="$(command -v conda || command -v mamba)"
for candidate in "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" /opt/homebrew/bin/conda /usr/local/bin/conda; do
    [ -z "$conda" ] && [ -x "$candidate" ] && conda="$candidate"
done
echo "conda=$conda"; echo "git=$(command -v git)"
if command -v xcrun >/dev/null 2>&1; then xcrun --find clang >/dev/null 2>&1 && echo compiler=yes; elif command -v cc >/dev/null 2>&1; then echo compiler=yes; fi
echo "freeKB=$(df -k "$HOME" | tail -1 | awk '{print $4}')"
[ -d "$runner/pgl.git" ] && echo repo=yes
[ -d "$runner/pgl.git" ] && git --git-dir="$runner/pgl.git" cat-file -e "$commit^{commit}" 2>/dev/null && echo commit=yes
[ -f "$runner/code/$commit/pgl/__init__.py" ] && echo checkout=yes
[ -x "$runner/env/bin/python" ] && echo env=yes
[ -f "$runner/env/.pglEnvironment" ] && echo "envStamp=$(cat "$runner/env/.pglEnvironment")"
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
                                        env=dict(os.environ, GIT_SSH_COMMAND="ssh -o BatchMode=yes"))
            except (OSError, subprocess.SubprocessError) as error:
                return f"Commit {commit[:7]} could not be sent to {host}: {error}"
            if pushed.returncode != 0: return f"Commit {commit[:7]} could not be sent to {host}: {(pushed.stderr or pushed.stdout).strip()}"
        script = cls._remotePrelude + r'''
commit="$1"; rebuild="$2"; keep="$3"; days="$4"
code="$runner/code/$commit"
if [ ! -f "$code/pgl/__init__.py" ]; then
    mkdir -p "$runner/code"
    git --git-dir="$runner/pgl.git" worktree prune
    git --git-dir="$runner/pgl.git" worktree add --quiet --detach "$code" "$commit" || exit 4
    rebuild=yes
fi
touch "$code"
# native extensions (macOS), built with the runs' environment once it exists; runs rarely need them, so a failure is reported, not fatal
if [ "$(uname -s)" = Darwin ] && [ "$rebuild" = yes ] && [ -x "$runner/env/bin/python" ]; then
    (cd "$code" && PGL_BUILD_NATIVE=1 "$runner/env/bin/python" setup.py --quiet build_ext --inplace > "$code/.nativeBuild.log" 2>&1) || echo "native=failed"
fi
# old checkouts: beyond the newest $keep, those not used in $days days
ls -1t "$runner/code" | tail -n +$((keep + 1)) | while read old; do
    [ -n "$(find "$runner/code/$old" -maxdepth 0 -mtime +"$days")" ] && rm -rf "$runner/code/$old"
done
git --git-dir="$runner/pgl.git" worktree prune
exit 0
'''
        result = cls._remote(host, script, [commit, "yes" if rebuild else "no", str(cls.KEEP_CHECKOUTS), str(cls.KEEP_DAYS)], timeout=900)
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
    def _remoteCheck(cls, host, commit, settingsName, *, timeout=None):
        """Check the database and tools on the other computer the way runs see them (python -m pgl.pglActionRunner check there, in
        the desktop session on macOS), waiting for what it finds (a dict), or None if it did not answer in time."""
        token = f"{os.getpid()}-{int(time.time() * 1000)}"
        script = cls._remotePrelude + r'''
cd "$runner/code/$1" || exit 3
mkdir -p "$runner/checks"
PYTHONPATH="$PWD" PATH="$runner/env/bin:$PATH" "$runner/env/bin/python" -m pgl.pglActionRunner check --detach --settingsName "$2" --out "$runner/checks/$3.json"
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
    def _remoteJob(cls, host, script, arguments, label):
        """Run a long script on the other computer in a process of its own (it goes on if this connection drops), showing its output
        here as it goes; returns its exit status (None if this stopped following it, e.g. Ctrl-C: it goes on there)."""
        token = f"{os.getpid()}-{int(time.time() * 1000)}"
        jobs = f"{cls.REMOTE_HOME}/jobs"
        delimiter = "PGL_JOB_SCRIPT_END"
        if delimiter in script: raise ValueError(f"A job script must not contain {delimiter}.")
        # the job's script is written there (a here-document), then run by a process of its own that records its exit status
        start = cls._remotePrelude + 'mkdir -p "$runner/jobs"; job="$runner/jobs/$1"; shift\n' + \
                f"cat > \"$job.sh\" <<'{delimiter}'\n{script}\n{delimiter}\n" + \
                'nohup /bin/sh -c \'/bin/sh "$0.sh" "$@" > "$0.log" 2>&1; echo $? > "$0.status"\' "$job" "$@" < /dev/null > /dev/null 2>&1 &\necho started\n'
        result = cls._remote(host, start, [token, *arguments], timeout=120)
        if "started" not in result.stdout:
            pglMessages.warning(f"{label} could not start on {host}: {(result.stderr or result.stdout).strip()}")
            return None
        pglMessages.print(f"{label} on {host} (its log: ~/{jobs}/{token}.log there) …")
        offset, reader = 0, cls._remotePrelude + 'job="$runner/jobs/$1"; cat "$job.status" 2>/dev/null; echo "--pgl--"; tail -c +"$2" "$job.log" 2>/dev/null'
        try:
            while True:
                time.sleep(5)
                try:
                    answer = cls._remote(host, reader, [token, str(offset + 1)], timeout=60)
                except Exception:
                    continue  # the connection dropped: the job goes on there; ask again
                status, _, output = answer.stdout.partition("--pgl--\n")
                if output:
                    offset += len(output.encode("utf-8"))
                    for line in output.splitlines(): pglMessages.print(f"  {host}: {line.rstrip()}")
                if status.strip():
                    code = int(status.strip())
                    pglMessages.print(f"{label} on {host}: " + ("done." if code == 0 else f"failed (exit status {code}); see the output above."))
                    return code
        except KeyboardInterrupt:
            pglMessages.print(f"Stopped following it here; it goes on on {host} (log ~/{jobs}/{token}.log). Run setup() again once it has finished.")
            return None

    # =====================================================================
    @classmethod
    def _environmentScript(cls):
        """Make ($3 create) or update ($3 update) the runs' environment from the checkout of commit $1, recording definition $2 once it is made."""
        return cls._remotePrelude + r'''
commit="$1"; stamp="$2"; how="$3"
conda="$(command -v conda || command -v mamba)"
for candidate in "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" /opt/homebrew/bin/conda /usr/local/bin/conda; do
    [ -z "$conda" ] && [ -x "$candidate" ] && conda="$candidate"
done
[ -n "$conda" ] || { echo "conda was not found"; exit 2; }
base="$("$conda" info --base)" || exit 2
export CONDA_EXE="$conda"
cd "$runner/code/$commit" || exit 3
rm -f "$runner/env/.pglEnvironment"
if [ "$how" = update ]; then update=--update; else update=; fi
"$base/bin/python" install.py --prefix "$runner/env" --no-editable $update || exit $?
echo "$stamp" > "$runner/env/.pglEnvironment"
'''

    # =====================================================================
    @staticmethod
    def _miniforgeScript():
        """Install Miniforge in ~/miniforge3 (no administrator password needed)."""
        return r'''
installer="Miniforge3-$(uname)-$(uname -m).sh"
cd "${TMPDIR:-/tmp}" || exit 2
curl -fsSL -o "$installer" "https://github.com/conda-forge/miniforge/releases/latest/download/$installer" || exit 2
/bin/sh "$installer" -b -p "$HOME/miniforge3" || exit $?
rm -f "$installer"
'''

    # =====================================================================
    @classmethod
    def _toolScript(cls):
        """Run Python code $2 (installing a tool) with the runs' environment, from the checkout of commit $1."""
        return cls._remotePrelude + r'''
conda="$(command -v conda || command -v mamba)"
for candidate in "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" /opt/homebrew/bin/conda /usr/local/bin/conda; do
    [ -z "$conda" ] && [ -x "$candidate" ] && conda="$candidate"
done
export CONDA_EXE="$conda"
cd "$runner/code/$1" || exit 3
PYTHONPATH="$PWD" PATH="$runner/env/bin:$PATH" "$runner/env/bin/python" -c "$2"
'''

    # =====================================================================
    @classmethod
    def _toolInstaller(cls, toolName, facts):
        """How setup() can install a missing tool there without anyone at that computer: (what it does, Python code), or None."""
        prefix = f"~/{cls.REMOTE_HOME}/env"
        confirmed = "import builtins; builtins.input = lambda prompt='': (print(prompt + 'y'), 'y')[1]; "
        if toolName == "dcm2niix": return (f"Install it from conda-forge into the runs' environment ({prefix})", confirmed + "from pgl.pglExternalTools import pglDcm2niix; pglDcm2niix().install()")
        if toolName == "glmsingle": return (f"Install it (from its GitHub repository) into the runs' environment ({prefix})", confirmed + "from pgl.pglExternalTools import pglGLMsingle; pglGLMsingle().install()")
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
        """Ask before a change (ask False: yes)."""
        if not ask:
            pglMessages.print(f"{question} yes")
            return True
        try:
            return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            return False

    # =====================================================================
    @classmethod
    def _shellChecks(cls, host, commit, facts):
        """verify()'s checks from the facts read over SSH: (ok True/False/None (not checked), what, found, what to do)."""
        system = f"macOS {facts.get('macos')}" if facts.get("os") == "Darwin" else facts.get("os", "?")
        checks = [(True, "SSH", f"{system} ({facts.get('arch')}), user {facts.get('user')}", None)]
        if facts.get("os") == "Darwin":
            console = facts.get("console")
            loggedIn = console == facts.get("user")
            checks.append((loggedIn, "Desktop login", f"{console} is logged in at the screen (runs start there, where they can read the database password from the keychain)" if loggedIn else
                           f"{facts.get('user')} is not logged in at the screen ({console or 'nobody'} is)", None if loggedIn else f"Log in as {facts.get('user')} at {host}'s screen (runs start in that desktop session)."))
        checks.append((bool(facts.get("conda")), "Conda", facts.get("conda") or "not found", None if facts.get("conda") else "setup() installs Miniforge."))
        sent = bool(facts.get("commit") and facts.get("checkout"))
        checks.append((sent, "Runner checkout", f"commit {commit[:7]} in ~/{cls.REMOTE_HOME}/code" if sent else f"commit {commit[:7]} is not there yet", None if sent else "setup() (or starting a run) sends it."))
        if not facts.get("env"):
            checks.append((False, "Runner environment", f"not made (~/{cls.REMOTE_HOME}/env)", "setup() makes it."))
        else:
            current = facts.get("envStamp") == cls._environmentStamp(commit)
            checks.append((current, "Runner environment", f"~/{cls.REMOTE_HOME}/env" + ("" if current else f" (made for another environment definition than commit {commit[:7]}'s)"), None if current else "setup() updates it."))
        free = int(facts.get("freeKB") or 0) / 1e6
        checks.append((free > 20 or None, "Disk", f"{free:.0f} GB free", None if free > 20 else "Little space for the cache and environment."))
        if facts.get("os") == "Darwin" and not facts.get("compiler"):
            checks.append((None, "Compiler", "Apple's command-line tools are not installed (PGL's native extensions will not build; runs rarely need them)", "xcode-select --install there"))
        return checks

    # =====================================================================
    @classmethod
    def _foundChecks(cls, host, settingsName, facts, found):
        """verify()'s checks from what the check there found (database, tools)."""
        if found is None: return [(None, "Database and tools", "not checked (see above)", None)]
        checks = []
        database = found.get("database", {})
        where = (" (local: this is the database's server)" if database.get("local") else " (over the network)") if database.get("ok") else ""
        detail = database.get("detail") or ""
        if database.get("ok"): advice = None
        elif re.search(r"migration|schema is not up to date", detail, re.IGNORECASE):
            # reached, but the runner's commit and the database's schema differ: one of them is behind the other
            advice = ("Apply the database's pending migrations (Update schema in the database viewer)" if "not up to date" in detail.lower() else
                      "Commit the PGL with the database's migrations here and run setup() again, so the runner's checkout has them")
        else: advice = f"Make a settings profile named {settingsName!r} on {host} (pglDatabase settings there) that reaches the database, with its password saved in that computer's keychain."
        checks.append((bool(database.get("ok")), f"Database (profile {settingsName!r})", detail.splitlines()[0] + where if detail else "not checked", advice))
        if found.get("toolsProblem"): checks.append((False, "External tools", found["toolsProblem"], None))
        for tool in found.get("tools", []):
            name = tool["label"] + (f" ({tool['installation']})" if tool.get("installation") not in (None, "default") else "")
            detail = " ".join(str(part) for part in (tool.get("status"), tool.get("version"), f"at {tool['location']}" if tool.get("location") else None) if part) if tool.get("available") else (tool.get("diagnostic") or tool.get("status") or "not available")
            fix = None if tool.get("available") else ("setup() can install it." if cls._toolInstaller(tool["toolName"], facts) else cls._toolAdvice(tool["toolName"], facts))
            # only a tool's default installation counts toward being ready
            checks.append((bool(tool.get("available")) if tool.get("isDefault") else (True if tool.get("available") else None), name, str(detail).splitlines()[0], fix))
        checks.append((True, "PGL there", f"{found.get('pglVersion')}, Python {found.get('python')}", None))
        return checks

    # =====================================================================
    @staticmethod
    def _printCheck(ok, what, found, fix):
        mark = {True: "✓", False: "✗", None: "–"}[ok]
        pglMessages.print(f"  {mark} {what}: {found}" + (f"  → {fix}" if fix and ok is not True else ""))


###########################################################################
# Reporting what a run is doing, from its process
###########################################################################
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
