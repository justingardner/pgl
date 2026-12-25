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
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from traitlets import HasTraits, Int, Unicode, Union

from .pglMessages import pglMessages
from .pglProgress import _pglRunActivity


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
    database viewer shows it as a box after its input session).

    The run is the same wherever it runs (run()). Subclasses say where its process runs:
    pglActionRunnerLocal on this computer. A subclass supplies _launch(), which starts
    `python -m pgl.pglActionRunner run <runID>` there, and says how to tell whether that process
    is alive (_alive) and how to interrupt it at once (_interrupt). Cancel itself goes through the
    database, which the run reads with each heartbeat, so it works wherever the run is.

    Example:
        runner = pglActionRunnerLocal(pipeline="GLM Pipeline", sessionID=31, settingsName="lagavulin")
        runner.start()            # in a process of its own, which goes on if this Python quits
        runner.status()           # its record: condition ("running", ...), step, progress, ...
        runner.cancel()
        runner.wait()             # the sessionID of the checkpoint it saved, or None

        pglActionRunnerLocal(pipeline="GLM Pipeline", sessionID=31).run()   # here, until done
    """
    pipeline = Union([Int(min=0), Unicode()], default_value=None, allow_none=True, help="The saved pipeline to run: its name or ID")
    sessionID = Int(default_value=None, allow_none=True, min=0, help="The checkpoint to run it on")
    checkpointName = Unicode(default_value=None, allow_none=True, help="Name of the checkpoint the result is saved as; None uses the pipeline's name")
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
    def cancel(self):
        """Ask the run to stop. It stops at once where it can be interrupted directly, else with its next heartbeat. Returns whether it was asked."""
        if self.runID is None:
            pglMessages.warning("This runner has not started a run.", level=1)
            return False
        return self.cancelRun(self.runID, settingsName=self.settingsName)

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
        return runnerClass(pipeline=record["pipelineID"], sessionID=record["inputSessionID"], checkpointName=record["checkpointName"],
                           settingsName=configuration.get("settingsName", settingsName), runID=runID)

    # =====================================================================
    @classmethod
    def cancelRun(cls, runID, settingsName=None, *, postgres=None):
        """Ask a recorded run to stop (see cancel()). Returns whether it was asked."""
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        try:
            if postgres is None: postgres = pglPostgres.fromSettings(settings=pglDatabase.getSettings(settingsName=settingsName))
            if postgres is None: return False
            state = pglDatabase._requestActionRunCancel(postgres, runID)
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
    # Recording a run (start, run)
    # =====================================================================
    def _record(self):
        """The run's row (state 'starting'), with the pipeline as it is now; returns its runID, or None (a warning says why)."""
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        if self.runID is not None:
            pglMessages.warning(f"This runner already started run {self.runID}. Make another runner to run again.")
            return None
        if self.pipeline is None or self.sessionID is None:
            pglMessages.warning("Supply the pipeline to run (its name or ID) and the sessionID to run it on.")
            return None
        if not self.RUNNER:
            pglMessages.warning(f"{type(self).__name__} is not a kind of runner that can run. Use pglActionRunnerLocal.")
            return None
        try:
            profile = pglDatabase.getSettings(settingsName=self.settingsName)
            if profile is None: return None
            postgres = pglPostgres.fromSettings(settings=profile)
            if postgres is None: return None
            with pglMessages.collectWarnings() as warnings:
                pipeline = pglDatabase.loadPipeline(self.pipeline, settings=profile)
            if pipeline is None:
                pglMessages.warning(f"The run did not start: pipeline {self.pipeline!r} could not be loaded. " + (warnings[-1] if warnings else ""))
                return None
            reference = pipeline._catalogReference
            # the run's own settings: what its process needs (lightweight, JSON)
            configuration = json.dumps({"version": 1, "runner": self.RUNNER, "settingsName": profile.name})
            runID = pglDatabase._createActionRun(postgres, kind="pipeline", runner=self.RUNNER, inputSessionID=self.sessionID, pipelineID=reference["pipelineID"],
                                                 pipelineName=pipeline.name, recipeHash=reference["recipeHash"], checkpointName=self.checkpointName or pipeline.name,
                                                 configurationJSON=configuration, username=profile.username)
        except Exception as error:
            pglMessages.warning(f"The run did not start: {pglMessages.formatError(error)}")
            return None
        if runID is None: return None
        self.runID, self.settingsName = runID, profile.name
        return runID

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
            record = reporter.claim(host=socket.gethostname(), pid=os.getpid(), processStartedAt=cls._processStartTime(os.getpid()), pglVersion=cls._pglVersion(), logPath=logPath)
        except Exception as error:
            pglMessages.warning(f"Run {runID} could not run: {pglMessages.formatError(error)}")
            return None
        if record is None:
            pglMessages.warning(f"Run {runID} is not waiting to start (it has started already, or ended).")
            return None
        pglMessages.message(f"Run {runID}: pipeline {record['pipelineName']!r} on checkpoint {record['inputSessionID']}, saved as {record['checkpointName']!r}.")

        state, resultSessionID, error = "failed", None, None
        try:
            with pglMessages.collectWarnings() as warnings:
                def said(prefix):
                    return prefix + ("\n\n" + "\n\n".join(warnings[-3:]) if warnings else "")
                if reporter.cancelRequested: raise KeyboardInterrupt
                reporter.stage(f"Loading pipeline {record['pipelineName']!r}")
                pipeline = pglPipeline.loadPipeline(record["pipelineID"], settings=profile)
                if pipeline is None: raise _pglRunFailed(said(f"Pipeline {record['pipelineName']!r} could not be loaded (it may have been deleted)."))
                if pipeline._catalogReference["recipeHash"] != record["recipeHash"]:
                    raise _pglRunFailed(f"Pipeline {record['pipelineName']!r} was changed after this run was started. Start it again to run the pipeline as it is now.")
                reporter.begin(pipeline)
                with _pglRunActivity.listen(reporter.event):
                    result = pipeline.run(sessionID=record["inputSessionID"], settings=profile)
                if result is None: raise _pglRunFailed(said("The pipeline did not complete."))
                reporter.stage(f"Saving checkpoint {record['checkpointName']!r}")
                resultSessionID = pglDatabase.saveSession(result, checkpointName=record["checkpointName"], settings=profile)
                if resultSessionID is None: raise _pglRunFailed(said("The pipeline ran, but its result was not saved as a checkpoint."))
                state = "succeeded"
        except KeyboardInterrupt:
            # cancelled if asked (Cancel can interrupt before the reporter has read the request: finish() asks the database), else stopped
            state, error = "interrupted", None
        except _pglRunFailed as failure:
            error = str(failure)
        except BaseException as exception:
            error = f"{pglMessages.formatError(exception)}\n\n{''.join(traceback.format_exception(type(exception), exception, exception.__traceback__)[-4:])}"
        finally:
            # a cancel that arrives as the run ends must not stop its ending from being recorded
            for _ in range(3):
                try:
                    reporter.finish(state, resultSessionID=resultSessionID, error=error)
                    break
                except KeyboardInterrupt:
                    continue
        if state == "interrupted": state = "cancelled" if reporter.cancelRequested else "failed"
        if error: pglMessages.warning(f"Run {runID} {state}: {error}")
        else: pglMessages.message(f"Run {runID} {state}" + (f": saved checkpoint {resultSessionID}." if resultSessionID is not None else "."))
        return resultSessionID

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
        arguments = parser.parse_args(argv)
        # no terminal and no windows: a password prompt would wait forever (the password comes from the keychain), and figures are not shown
        from .pglPostgres import pglPostgres
        pglPostgres._askPassword = staticmethod(lambda prompt, *, confirm=False: None)
        os.environ.setdefault("MPLBACKEND", "Agg")
        try:
            import matplotlib
            matplotlib.use("Agg")
        except Exception:
            pass
        # Cancel arrives as an interrupt (see _pglRunReporter)
        if hasattr(signal, "SIGINT"): signal.signal(signal.SIGINT, signal.default_int_handler)
        resultSessionID = cls._execute(arguments.runID, settingsName=arguments.settingsName, logPath=arguments.log)
        return 0 if resultSessionID is not None else 1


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
        logPath = self._logPath(runID)
        logPath.parent.mkdir(parents=True, exist_ok=True)
        environment = dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
        command = self._command(runID, self.settingsName, logPath)
        if sys.platform == "darwin":
            try:
                return self._launchMacApp(command, logPath, environment)
            except Exception as error:
                pglMessages.warning(f"Run {runID} could not start as an app of its own ({pglMessages.formatError(error)}), so it was started from this program "
                                    "instead. It stops if this program (e.g. the database viewer, or the editor running this notebook) quits.", level=1)
        with open(logPath, "ab") as log:
            options = dict(start_new_session=True) if os.name == "posix" else dict(creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       cwd=str(Path.home()), env=environment, close_fds=True, **options)
        # reaped when it ends, so that while this program lives it does not linger as a zombie
        threading.Thread(target=process.wait, name=f"pglActionRun{runID}", daemon=True).start()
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
    def begin(self, pipeline):
        """The pipeline about to run: its steps, all to do."""
        self.pipeline = pipeline
        self.steps = [{"index": index, "name": action.name, "state": "pending", "seconds": None} for index, action in enumerate(pipeline.actions)]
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
            position = event["index"] - event["first"]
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
    def interruptMain(self):
        """Stop the run's main thread as Ctrl-C does (its actions record the interruption)."""
        if not self.interruptible: return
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
        try:
            for attempt in range(3):
                try:
                    if state == "interrupted":
                        if not self.cancelRequested: self.cancelRequested = pglDatabase._reportActionRun(self.connect(), self.postgres, self.runID, {})
                        state, error = ("cancelled", None) if self.cancelRequested else ("failed", "Interrupted (not by Cancel).")
                    pglDatabase._finishActionRun(self.connect(), self.postgres, self.runID, state, resultSessionID=resultSessionID, error=error, fields=fields)
                    return
                except Exception as exception:
                    self.disconnect()
                    if attempt == 2: pglMessages.warning(f"Could not record how run {self.runID} ended ({state}): {pglMessages.formatError(exception)}")
                    else: time.sleep(2)
        finally:
            self.disconnect()


# =========================================================================
if __name__ == "__main__":
    # run as the package's module (not this __main__ copy), so its classes are the ones the rest of pgl uses
    from pgl.pglActionRunner import pglActionRunner as _runner
    sys.exit(_runner._main())
