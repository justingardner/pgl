################################################################
#   filename: pglPipeline.py
#    purpose: Pipeline 
#         by: JLG
#       date: Aug 1, 2026
################################################################

#############
# Import
#############
from .pglActionProgress import actionProgress, operationProgress, currentProgress, progressCall, statusOutput, noProgressBar, daskProgress
from .pglMessages import pglMessages, pglHelp
from .pglProgress import _pglRunActivity, _pglStage
from .pglSettings import pglTraitSettings
from datetime import datetime
from traitlets import HasTraits, Float, Int, List, Tuple, TraitError, Unicode, Dict, default, link, Bool, TraitType, Instance
from enum import Enum, auto
from pathlib import Path
from typing import Annotated
from .pglTimestamp import pglTimestamp
from datetime import datetime
import inspect
from copy import deepcopy
from contextvars import ContextVar
from uuid import uuid4
from .pglSerialize import pglSerialize

# Track the active execution, not the action instance. ContextVar keeps
# independent execution contexts separate and supports nested action calls.
_activeActionID = ContextVar("pglActiveActionID", default=None)

class pglActionConsoleCapture:
    """Tee Python console output to live streams and persistent local files.

    Files are flushed on every write. Original streams are never closed.

    Nested actions on the same thread are supported: child output also passes
    through the parent's tee. Concurrent action capture on different threads
    is rejected because Python stream redirection is process-global.

    Unrelated background-thread output may appear in the transcript.

    Does not intercept native file-descriptor writes, rich notebook display()
    output, or handlers holding previously cached stream references.
    External-command logging remains the responsibility of tool adapters.
    """

    from threading import RLock

    _captureLock = RLock()

    class _Tee:
        """A text stream forwarding output without owning the live stream."""

        def __init__(self, display, logfile):
            from threading import RLock

            self.display = display
            self.logfile = logfile
            self.captureErrors = []
            self._lock = RLock()

        def _recordError(self, error):
            message = f"{type(error).__name__}: {error}"
            if message not in self.captureErrors: self.captureErrors.append(message)

        def write(self, text):
            if not isinstance(text, str):
                raise TypeError("Action console capture expects text.")

            with self._lock:
                # Keep diagnostic files useful even if the display later fails.
                # Disk errors do not silently masquerade as complete capture.
                try:
                    written = self.logfile.write(text)
                    if written != len(text):
                        raise OSError("Incomplete action transcript write.")
                    self.logfile.flush()
                except Exception as error:
                    self._recordError(error)

                if self.display is not None:
                    self.display.write(text)
                    self.display.flush()

            return len(text)

        def flush(self):
            with self._lock:
                try:
                    self.logfile.flush()
                except Exception as error:
                    self._recordError(error)

                if self.display is not None:
                    self.display.flush()

        def isatty(self):
            return bool(self.display is not None and getattr(self.display, "isatty", lambda: False)())

        def writable(self):
            return True

        def fileno(self):
            from io import UnsupportedOperation

            # Exposing a descriptor would let callers bypass Python capture.
            raise UnsupportedOperation("Action console tee has no file descriptor.")

        @property
        def encoding(self):
            return getattr(self.display, "encoding", None) or "utf-8"

        @property
        def errors(self):
            return getattr(self.display, "errors", None) or "replace"

        @property
        def closed(self):
            return self.logfile.closed

    def __init__(self, folder=None):
        # where the transcripts are written: the action run's log folder (pglAction._logFolder), else a new temporary folder
        self.folder = folder
        self.directory = None
        self.paths = {}
        self.streams = {}
        self._stack = None
        self._locked = False

    def __enter__(self):
        import os
        import sys
        import tempfile
        from contextlib import ExitStack, redirect_stderr, redirect_stdout
        from pathlib import Path

        if not self._captureLock.acquire(blocking=False):
            raise RuntimeError(
                "Another thread is running an action with console capture. "
                "Run actions serially or in separate processes."
            )
        self._locked = True
        stack = ExitStack()

        try:
            if self.folder is None:
                self.directory = Path(tempfile.mkdtemp(prefix="pgl-action-logs-"))
            else:
                self.directory = Path(os.fspath(self.folder)).expanduser().absolute()
                self.directory.mkdir(parents=True, exist_ok=True)
            self.paths = {
                "stdout": self.directory / "stdout.log",
                "stderr": self.directory / "stderr.log",
            }

            stdoutFile = stack.enter_context(self.paths["stdout"].open("x", encoding="utf-8"))
            stderrFile = stack.enter_context(self.paths["stderr"].open("x", encoding="utf-8"))

            self.streams = {
                "stdout": self._Tee(sys.stdout, stdoutFile),
                "stderr": self._Tee(sys.stderr, stderrFile),
            }

            # ExitStack restores streams before closing their transcript files.
            stack.enter_context(redirect_stdout(self.streams["stdout"]))
            stack.enter_context(redirect_stderr(self.streams["stderr"]))

            self._stack = stack
            return self

        except BaseException:
            try:
                stack.close()
            finally:
                self._captureLock.release()
                self._locked = False
            raise

    def __exit__(self, exceptionType, exceptionValue, traceback):
        try:
            for stream in self.streams.values():
                try:
                    stream.flush()
                except Exception as error:
                    stream._recordError(error)

            try:
                self._stack.close()
            except Exception as error:
                # Preserve the original scientific exception/outcome. Stream
                # restoration callbacks still run through ExitStack.
                for stream in self.streams.values():
                    stream._recordError(error)
        finally:
            if self._locked:
                self._captureLock.release()
                self._locked = False

        return False

    @property
    def captureErrors(self):
        return {
            name: list(stream.captureErrors)
            for name, stream in self.streams.items()
        }

########################
# action status
########################
class pglActionStatus(Enum):
    INITIALIZED = auto()
    VALIDATED = auto()
    CONFIGURED = auto()
    RUNNING = auto()
    SUCCESS = auto()
    FAILED = auto()
    SKIPPED = auto()
    
class pglActionHistory(pglTraitSettings):
    """Record one action attempt, its configuration, source, and execution identity.

    Configuration and source are captured before scientific execution.
    update() changes only execution outcome and timing.

    Legacy entries retain absent identity/source fields when reserialized.
    """

    actionID = Unicode(default_value=None, allow_none=True, help="UUID identifying this execution attempt")
    parentActionID = Unicode(default_value=None, allow_none=True, help="UUID of the containing action execution")
    actionName = Unicode(help="Name of action")
    actionVersion = Unicode(help="Version of action")
    actionStatus = Instance(pglActionStatus, help="Status of action")
    actionError = Instance(Exception, allow_none=True, default_value=None, help="Error raised while running this action")
    actionSettings = Dict(default_value={}, help="Snapshot of the action's configuration traits")
    actionCode = Dict(default_value={}, help="Versioned action class identity and inspect source snapshot; empty for legacy history")
    runDateTime = Unicode(help="Date and time when the action was run")
    startTime = Float(help="Start time of the action in seconds")
    endTime = Float(help="End time of the action in seconds")
    runDuration = Float(help="Time taken to run the action in seconds")
    actionInput = Dict(default_value={}, help="Explicit input provenance when recorded; empty for legacy or unspecified inputs")
    actionEnvironment = Dict(default_value={}, help="Runtime environment captured for this execution; empty when not recorded")
    actionInvocations = List(Dict(), help="External-tool invocation attempts recorded during this execution")
    actionLogs = Dict(default_value={}, help="Archived command logs indexed by invocation ID and stdout/stderr")
    actionInvocationFile = Dict(default_value={}, help="The attached file holding this execution's external-command records and their log references, with a summary of them; empty when they are inline (actionInvocations, actionLogs)")
    actionApplication = Dict(default_value={}, help="Preparation/application outcome for this execution; empty for ordinary or legacy actions")
    actionProducts = List(Dict(), help="Products recorded by this execution, with committed/uncommitted outcome")
    actionProductInputs = List(Dict(), help="Explicit product selectors and references to the exact committed products resolved during execution")

    def __init__(self, action=None):
        """Create an execution snapshot, or an empty restoration instance."""
        super().__init__()
        self.actionStatus = pglActionStatus.INITIALIZED

        # Restoration must not fabricate execution identity or input provenance.
        if action is None:
            return

        self.actionID = str(uuid4())
        self.parentActionID = _activeActionID.get()
        self.runDateTime = datetime.now().astimezone().isoformat()
        self.actionName = action.name
        self.actionStatus = action.status
        self.actionVersion = action.version
        self.actionSettings = action._captureHistorySettings()

        # Prepared by pipeline.run(). Ordinary actions retain an empty record.
        # A supplied working object must not be described as an unchanged
        # checkpoint merely because it still has a sessionID.
        self.actionInput = deepcopy(getattr(action, "_pipelineExecutionInput", {}))
        self.actionCode = self.captureActionCode(action)

        self.startTime = pglTimestamp.getSecs()
        self.endTime = self.startTime
        self.runDuration = 0.0

    @staticmethod
    def captureActionCode(action):
        """Capture inspect source and class identity without executing source.

        The hash identifies the exact captured UTF-8 source text, not the
        complete runtime environment or all inherited/imported code.
        """
        import hashlib
        import inspect

        actionClass = type(action)
        snapshot = {
            "version": 1,
            "module": actionClass.__module__,
            "qualname": actionClass.__qualname__,
            "captureMethod": "inspect.getsource",
            "status": "unavailable",
            "source": None,
            "sha256": None,
            "error": None,
        }

        try:
            source = inspect.getsource(actionClass)

            if not isinstance(source, str) or not source.strip():
                raise ValueError("inspect returned no usable class source.")

            snapshot["source"] = source
            snapshot["sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
            snapshot["status"] = "captured"

        except Exception as error:
            # Notebook/generated classes may have no retrievable source.
            # Keep the class identity and an explicit diagnostic.
            snapshot["error"] = f"{type(error).__name__}: {error}"

        return snapshot

    def update(self, action):
        """Finalize outcome, timing, application, and scientific product records.

        Configuration and source snapshots remain unchanged.
        Resolved dependencies are retained even when execution later fails.
        Products from unsuccessful executions remain uncommitted.

        This is metadata finalization, not scientific or filesystem rollback.
        """
        from .pglExternalTools import getExecutionRecorder

        self.actionStatus = action.status
        self.actionError = action.error
        self.endTime = pglTimestamp.getSecs()
        self.runDuration = self.endTime - self.startTime

        application = getattr(action, "_executionApplication", None)
        if application is not None:
            self.actionApplication = deepcopy(application)

        recorder = getExecutionRecorder()
        if recorder is not None and recorder.actionID == self.actionID:
            self.actionProductInputs = recorder.exportProductInputs()
            outcome = "committed" if action.status == pglActionStatus.SUCCESS else "uncommitted"
            self.actionProducts = [
                {**record, "recordStatus": outcome}
                for record in recorder.exportProducts()
            ]
            
    def toJSONdict(self, type="all"):
        """Preserve absent optional fields in previously saved history.

        New provenance fields must not appear in legacy history merely
        because the installed class now declares them.
        """
        data = super().toJSONdict(type=type)
        originalFields = getattr(self, "_originalHistoryFields", None)

        collectionFields = {
            "actionCode", "actionInput", "actionEnvironment",
            "actionInvocations", "actionApplication", "actionProducts",
            "actionProductInputs", "actionLogs", "actionInvocationFile",
        }

        for name in (
            "actionID", "parentActionID", "actionCode", "actionInput",
            "actionEnvironment", "actionInvocations", "actionApplication",
            "actionProducts", "actionProductInputs", "actionLogs", "actionInvocationFile",
        ):
            value = data.get(name)
            empty = not value if name in collectionFields else value is None

            if empty and (originalFields is None or name not in originalFields):
                data.pop(name, None)

        return data
        
    @classmethod
    def fromJSONdict(cls, data, type="all", filename=None):
        """Restore history without creating new execution provenance."""
        # Validate only the new representation. Legacy records retain
        # their original fields and are never assigned inferred identities.
        inputRecord = data.get("actionInput", {})
        if isinstance(inputRecord, dict) and inputRecord.get("kind") == "actionInputs":
            cls.validateActionInputs(inputRecord)

        obj = cls()
        obj.updateTraitsFromDict(data, filename=filename)

        # Runtime-only bookkeeping preserves explicitly present null/empty
        # fields as well as older documents where those fields were absent.
        obj._originalHistoryFields = frozenset(data)
        return obj

    def __repr__(self):
        """Return a short status description."""
        return f"{self.actionName} status: {self.actionStatus.name}"

    def toString(self):
        """Return a readable execution description."""
        if self.actionStatus.value > pglActionStatus.CONFIGURED.value:
            runDateTime = datetime.fromisoformat(self.runDateTime).strftime("%H:%M:%S %m/%d/%Y")
            return f"{self.actionName} ran at {runDateTime} with status: {self.actionStatus.name} duration: {pglTimestamp.formatDuration(self.runDuration)}"

        return f"{self.actionName} status: {self.actionStatus.name}"

    def print(self):
        """Print the execution description without displaying full source."""
        pglMessages.print(self.toString())

    # ============================================================
    def describe(self, session=None):
        """What is recorded about this execution, readably, for listings such as the database viewer's: [(label, value)] —
        its outcome, what it does (its documentation's first line), when it ran and for how long, the pipeline it ran in, its
        code, who ran it and on which computer, its system, the checkpoint and products it used, whether it applied what it
        estimated, the commands it ran and its logs. session: the one whose history it is, to name the products it used by
        their labels and the actions that made them (optional). Reads history only."""
        facts = [("Status", {"SUCCESS": "Succeeded", "FAILED": "Failed", "INTERRUPTED": "Interrupted", "SKIPPED": "Skipped"}.get(self.actionStatus.name, self.actionStatus.name.capitalize()))]
        if self.actionStatus != pglActionStatus.SUCCESS and self.actionError is not None: facts.append(("Error", str(self.actionError).strip().splitlines()[0][:300] if str(self.actionError).strip() else type(self.actionError).__name__))
        purpose = self._purpose()
        if purpose: facts.append(("Does", purpose))
        if self.runDateTime:
            try: facts.append(("Ran", datetime.fromisoformat(self.runDateTime).astimezone().strftime("%b %d, %Y at %H:%M:%S")))
            except ValueError: facts.append(("Ran", self.runDateTime))
        if self.actionStatus.value > pglActionStatus.CONFIGURED.value and self.runDuration: facts.append(("Took", pglTimestamp.formatDuration(self.runDuration)))
        catalog = self.actionSettings.get("pipelineCatalog") if isinstance(self.actionSettings, dict) else None
        if isinstance(catalog, dict) and catalog.get("name"):
            facts.append(("Pipeline", f"{catalog['name']} (pipeline {catalog.get('pipelineID')})" + (", edited before it ran" if catalog.get("recipeHash") != catalog.get("executedRecipeHash") else "")))
        code = self.actionCode if isinstance(self.actionCode, dict) else {}
        if code.get("module") and code.get("qualname"):
            facts.append(("Action", f"{code['module']}.{code['qualname']}" + (f", version {self.actionVersion}" if self.actionVersion else "") + (", its source recorded" if code.get("status") == "captured" else "")))
        environment = self.actionEnvironment if isinstance(self.actionEnvironment, dict) else {}
        system, python = environment.get("operatingSystem") or {}, environment.get("python") or {}
        parts = []
        if system.get("macOSVersion"): parts.append(f"macOS {system['macOSVersion']}")
        elif system.get("system"): parts.append(f"{system['system']} {system.get('release') or ''}".strip())
        if system.get("machine"): parts[-1:] = [f"{parts[-1]} ({system['machine']})"] if parts else [system["machine"]]
        if python.get("version"): parts.append(f"Python {str(python['version']).split()[0]}")
        # who ran it and where (recorded since Dec 2026: pglExternalTools._ranByAndOn)
        ranBy, ranOn = environment.get("ranBy") or {}, environment.get("ranOn") or {}
        if ranBy.get("username"): facts.append(("Ran by", str(ranBy["username"])))
        if ranOn.get("hostname"): facts.append(("Ran on", str(ranOn["hostname"]).split(".")[0] + (f" ({ranOn['runner']} runner)" if ranOn.get("runner") else "")))
        # the computer's processor, CPUs, memory and GPUs (a Slurm job's share of its node; recorded since Dec 2026: pglExternalTools._machine)
        if ranOn.get("machine"):
            from .pglExternalTools import _machineText
            if _machineText(ranOn["machine"], withOS=False): facts.append(("Machine", _machineText(ranOn["machine"], withOS=False)))
        if parts: facts.append(("System", ", ".join(parts)))
        # what it started from and used
        inputs = self.actionInput.get("inputs") if isinstance(self.actionInput, dict) else None
        checkpoints = [item["checkpoint"] for item in inputs or [] if isinstance(item, dict) and isinstance(item.get("checkpoint"), dict) and item["checkpoint"].get("sessionID") is not None]
        if checkpoints: facts.append(("Started from", ", ".join(f"checkpoint {item['sessionID']}" + (f" ({item['databaseName']})" if item.get("databaseName") else "") for item in checkpoints)))
        made = {record.get("productID"): (index, entry, record) for index, entry in enumerate(getattr(session, "actionHistory", None) or []) for record in entry.actionProducts if isinstance(record, dict)}
        used = []
        for item in self.actionProductInputs:
            product = item.get("product") if isinstance(item, dict) else None
            if not isinstance(product, dict) or product.get("productID") in (record.get("productID") for record in self.actionProducts): continue
            found = made.get(product.get("productID"))
            text = f"{pglDerivedProduct.describeRecord(found[2])['label']} ({product.get('name')}, from #{found[0]} {found[1].actionName})" if found else f"{product.get('name')} ({product.get('kind')})"
            if text not in used: used.append(text)
        if used: facts.append(("Used", "; ".join(used)))
        application = self.actionApplication if isinstance(self.actionApplication, dict) else {}
        if application.get("applicationStatus"):
            status = application["applicationStatus"]
            facts.append(("Applied", {"pending": "no: it only estimated; a later action applies it" if application.get("deferApply") else "not yet", "applied": "yes"}.get(status, str(status))))
        # the commands it ran: summarized in history when moved to their file, else counted here
        summary = self.actionInvocationFile.get("programs") if self.actionInvocationFile else (pglActionable._invocationGroups(self.actionInvocations)["programs"] if self.actionInvocations else None)
        if summary:
            text = ", ".join(f"{label} ×{group['runs']}" + (f" ({group['failed']} failed)" if group.get("failed") else "") for label, group in list(summary.items())[:6])
            facts.append(("Commands", text + (f", +{len(summary) - 6} more" if len(summary) > 6 else "")))
        tally = self._logTally()
        total = sum(counts["count"] for counts in tally.values())
        if total:
            archived = sum(counts["archived"] for counts in tally.values())
            facts.append(("Logs", f"{total} saved (stdout and stderr)" + (f", {total - archived} not archived" if archived < total else "")))
        products = [record for record in self.actionProducts if isinstance(record, dict)]
        if products: facts.append(("Products", str(len(products))))
        return facts
        
    # ============================================================
    def _purpose(self):
        """The first sentence of the action's documentation, from the source recorded with it (actionCode), or None."""
        import ast
        import textwrap
        code = self.actionCode if isinstance(self.actionCode, dict) else {}
        source, name = code.get("source"), str(code.get("qualname") or "").split(".")[-1]
        if not isinstance(source, str) or not name: return None
        try: tree = ast.parse(textwrap.dedent(source))
        except (SyntaxError, ValueError): return None
        node = next((node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == name), None)
        text = ast.get_docstring(node) if node is not None else None
        if not text: return None
        first = " ".join(text.strip().split("\n\n")[0].split())
        return first if len(first) <= 240 else first[:237] + "…"

    ################################################################
    # Preserve command logs and attach them to a history recipient
    ################################################################
    def _preserveLogs(self, owner, *, folder=None):
        """Copy command logs into the action run's log folder (pglAction._logFolder: the session cache) and attach their files.

        Invocation provenance remains unchanged. actionLogs supplies separate
        attachment references and records unavailable archives explicitly.

        Called after command execution and invocation finalization.
        Multiple history recipients reuse the same archived bytes.

        Ordinary archival errors warn without changing scientific status.
        Objects without the attachment interface retain local archive references.
        """
        import hashlib
        import os
        import shutil
        import tempfile
        from pathlib import Path

        from .pglExternalTools import pglExternalTool

        logs = deepcopy(self.actionLogs)
        canAttach = callable(getattr(owner, "addDerivedFile", None)) and hasattr(owner, "derivedFiles")

        def archiveRoot():
            """The run's log folder, else a new temporary folder (once)."""
            nonlocal folder
            if folder is None: folder = tempfile.mkdtemp(prefix="pgl-action-logs-")
            return Path(os.fspath(folder)).expanduser().absolute()

        for invocation in self.actionInvocations:
            invocationID = invocation.get("invocationID")
            invocationResult = invocation.get("result")
            if not isinstance(invocationID, str) or not isinstance(invocationResult, dict): continue

            # Generic command records contain their own logs. Enclosing
            # scientific records need not duplicate their child log files.
            commandLogs = invocationResult.get("logs")
            if not isinstance(commandLogs, dict): continue

            streamRecords = logs.setdefault(invocationID, {})

            for stream in ("stdout", "stderr"):
                original = commandLogs.get(stream)
                if not isinstance(original, dict): continue

                attachmentName = f"action.{self.actionID}.invocation.{invocationID}.{stream}"
                previous = streamRecords.get(stream, {})
                record = {
                    "attachmentName": attachmentName,
                    "originalPath": original.get("localPath"),
                    "archiveStatus": "unavailable",
                }
                streamRecords[stream] = record

                try:
                    # Another recipient may already have archived these bytes.
                    sourceText = previous.get("localPath") if previous.get("archiveStatus") == "archived" else original.get("localPath")
                    if not isinstance(sourceText, str) or not sourceText:
                        raise ValueError("The invocation has no usable log path.")

                    source = Path(sourceText)
                    identity = pglExternalTool._fileIdentity(source)

                    # Compare with execution-time identity when it was captured.
                    for key in ("sha256", "size_bytes"):
                        if key in original and identity[key] != original[key]:
                            raise ValueError("Log bytes differ from their execution-time identity.")

                    root = archiveRoot()
                    root.mkdir(parents=True, exist_ok=True)

                    # Hashing the logical name avoids interpreting identifiers
                    # as directory components. Include content identity too.
                    nameHash = hashlib.sha256(attachmentName.encode("utf-8")).hexdigest()
                    destination = root / f"{nameHash}-{identity['sha256']}.log"

                    if destination.exists():
                        if pglExternalTool._fileIdentity(destination) != identity:
                            raise ValueError("An existing archived log has a different identity.")
                    else:
                        # Publish only a complete, verified copy. An interrupted
                        # copy must not look like an archived log.
                        temporaryPath = None
                        try:
                            with tempfile.NamedTemporaryFile(prefix=".pgl-log-", dir=root, delete=False) as temporary:
                                temporaryPath = Path(temporary.name)
                                with source.open("rb") as handle: shutil.copyfileobj(handle, temporary)
                                temporary.flush()
                                os.fsync(temporary.fileno())

                            if pglExternalTool._fileIdentity(temporaryPath) != identity:
                                raise ValueError("Log changed while being archived.")

                            os.replace(temporaryPath, destination)
                        finally:
                            if temporaryPath is not None: temporaryPath.unlink(missing_ok=True)

                    record.update({
                        **identity,
                        "localPath": str(destination),
                        "archiveStatus": "archived",
                    })

                    # An archived file and an attachment are distinct:
                    # history can be shared by several scientific recipients.
                    if canAttach:
                        attachment = owner.derivedFiles.get(attachmentName)
                        if attachment is None:
                            owner.addDerivedFile(attachmentName, destination, mediaType="text/plain")
                            attachment = owner.derivedFiles[attachmentName]

                        if any(attachment.get(key) != identity[key] for key in ("sha256", "size_bytes")):
                            raise ValueError("The log attachment has a different identity.")

                except Exception as error:
                    # If copying succeeded but attachment failed, preserve that
                    # distinction and the path to the successfully archived file.
                    record["error"] = f"{type(error).__name__}: {error}"
                    pglMessages.warning(
                        f"Could not fully preserve {stream} for invocation {invocationID}: {error}",
                        level=1,
                    )

        self.actionLogs = logs
        
    def _preserveConsoleLogs(self, capture, owners):
        """Record and attach closed Python stdout/stderr transcripts.

        Uses the existing actionLogs layout, so history(showLogs=True) works
        without a separate viewer or fabricated external-command invocation.

        Called only after capture exits: file identities must describe closed,
        finalized files, not transcripts still receiving output.

        Local files remain available even when attachment fails. Incomplete
        capture is recorded explicitly rather than labeled fully archived.

        Does not alter scientific outcome, products, or failure flags.
        Does not replace existing external-command log records.
        """
        from copy import deepcopy
        from pathlib import Path

        from .pglExternalTools import pglExternalTool

        logs = deepcopy(self.actionLogs)
        consoleKey = f"action:{self.actionID}:console"

        if consoleKey in logs:
            raise ValueError("Python console logs are already finalized for this execution.")

        captureErrors = capture.captureErrors
        streams = {}
        owners = list(owners)

        # Readable attachment names; execution identity stays in consoleKey.
        import re
        actionLabel = re.sub(r"[^A-Za-z0-9_-]+", "_", self.actionName or "action").strip("_") or "action"
        usedNames = {
            name for owner in owners
            for name in getattr(owner, "derivedFiles", {})
        }
        for logStreams in logs.values():
            if not isinstance(logStreams, dict): continue
            for logRecord in logStreams.values():
                if isinstance(logRecord, dict) and logRecord.get("attachmentName"):
                    usedNames.add(logRecord["attachmentName"])

        for stream in ("stdout", "stderr"):
            baseName = f"{actionLabel}_{stream}"
            attachmentName = f"{baseName}.log"
            suffix = 2
            while attachmentName in usedNames:
                attachmentName = f"{baseName}_v{suffix}.log"
                suffix += 1
            usedNames.add(attachmentName)
            record = {
                "attachmentName": attachmentName,
                "displayName": attachmentName,
                "archiveStatus": "unavailable",
            }
            streams[stream] = record

            try:
                path = Path(capture.paths[stream])
                record["originalPath"] = str(path)
                record["localPath"] = str(path)

                identity = pglExternalTool._fileIdentity(path)
                record.update(identity)

                errors = list(captureErrors.get(stream, []))
                if not errors:
                    record["archiveStatus"] = "archived"

                # Each owner receives its own attachment record referencing
                # the same immutable finalized transcript.
                for owner in owners:
                    if not callable(getattr(owner, "addDerivedFile", None)): continue
                    if not hasattr(owner, "derivedFiles"): continue

                    try:
                        attachment = owner.derivedFiles.get(attachmentName)
                        if attachment is None:
                            owner.addDerivedFile(attachmentName, path, mediaType="text/plain")
                            attachment = owner.derivedFiles.get(attachmentName)

                        if attachment is None or any(
                            attachment.get(key) != value for key, value in identity.items()
                        ):
                            raise ValueError("Console attachment identity differs from its transcript.")

                    except Exception as error:
                        errors.append(f"Attachment to {type(owner).__name__}: {type(error).__name__}: {error}")

                if errors:
                    record["error"] = "; ".join(errors)

            except Exception as error:
                record["error"] = f"{type(error).__name__}: {error}"

        logs[consoleKey] = streams
        self.actionLogs = logs

        # These warnings happen after transcript closure. They cannot safely be
        # appended to files whose identities have already been registered.
        for stream, record in streams.items():
            if record.get("error"):
                pglMessages.warning(
                    f"Action {self.actionID} {stream} log preservation: {record['error']}",
                    level=1,
                )


    ################################################################
    # External-command records in an attached file, not in history
    ################################################################
    # +++++++++++++++++++++++ _archiveExecutionRecords +++++++++++++++++++++++
    def _archiveExecutionRecords(self, owners, *, folder=None):
        """Move this execution's external-command records out of history, into an attached file.

        Each command an action runs (an AFNI program, a version check, a header
        lookup) is recorded in full: executable, arguments, input and output
        identities, logs. Kept in history, they make it megabytes, read and
        hashed whole whenever the history is. So once they are final (after
        the console logs are attached), the invocations and command-log
        references go to action.<actionID>.invocations.json, attached to each
        owner that takes derived files (as the logs themselves are), and
        history keeps actionInvocationFile: the file's identity and a summary
        (programs run, failures, time, versions, log counts) for listings.
        _executionRecords reads them back.

        Nothing moves if there are no command records, or no owner takes
        attachments, or attaching fails (with a warning): they stay inline.
        """
        import hashlib
        import json
        import os
        import tempfile
        from pathlib import Path

        if self.actionInvocationFile or not self.actionInvocations: return
        attachable = [owner for owner in owners if callable(getattr(owner, "addDerivedFile", None)) and hasattr(owner, "derivedFiles")]
        if not attachable: return

        consoleKey = f"action:{self.actionID}:console"
        commandLogs = {key: value for key, value in self.actionLogs.items() if key != consoleKey}
        document = {"version": 1, "actionID": self.actionID, "invocations": self.actionInvocations, "commandLogs": commandLogs}
        content = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        digest = hashlib.sha256(content).hexdigest()
        attachmentName = f"action.{self.actionID}.invocations.json"

        # kept with the command logs, in the run's log folder (see _preserveLogs), named by attachment and content
        root = Path(os.fspath(folder)).expanduser().absolute() if folder is not None else Path(tempfile.mkdtemp(prefix="pgl-action-logs-"))
        root.mkdir(parents=True, exist_ok=True)
        destination = root / f"{hashlib.sha256(attachmentName.encode('utf-8')).hexdigest()}-{digest}.json"
        if not destination.exists():
            temporaryPath = None
            try:
                with tempfile.NamedTemporaryFile(prefix=".pgl-invocations-", dir=root, delete=False) as temporary:
                    temporaryPath = Path(temporary.name)
                    temporary.write(content)
                    temporary.flush()
                    os.fsync(temporary.fileno())
                os.replace(temporaryPath, destination)
            finally:
                if temporaryPath is not None: temporaryPath.unlink(missing_ok=True)

        for owner in attachable:
            attachment = owner.derivedFiles.get(attachmentName)
            if attachment is None:
                owner.addDerivedFile(attachmentName, destination, mediaType="application/json")
                attachment = owner.derivedFiles[attachmentName]
            if attachment.get("sha256") != digest or attachment.get("size_bytes") != len(content):
                raise ValueError(f"The attachment {attachmentName} has a different identity.")

        summary = pglActionable._invocationGroups(self.actionInvocations)
        self.actionInvocationFile = {
            "version": 1, "attachmentName": attachmentName, "sha256": digest, "size_bytes": len(content), "localPath": str(destination),
            "invocations": len(self.actionInvocations), "programs": summary["programs"], "directories": summary["directories"], "versions": summary["versions"],
            "logs": self._tallyLogs(commandLogs),
        }
        self.actionInvocations = []
        self.actionLogs = {key: value for key, value in self.actionLogs.items() if key == consoleKey}

    # ++++++++++++++++++++++++++ _executionRecords +++++++++++++++++++++++++++
    def _executionRecords(self, owner=None):
        """This execution's external-command records in full: (invocations, logs by invocation ID).

        Inline ones as they are; ones moved to an attached file
        (_archiveExecutionRecords) read from owner's attachment (a session
        whose history this is), or else from where it was archived on this
        computer, checked against the identity recorded. If the file can't be
        read here, invocations is None and logs holds only those in history.
        """
        import hashlib
        import json
        from pathlib import Path

        record = self.actionInvocationFile
        if not record: return list(self.actionInvocations), dict(self.actionLogs)
        content = None
        getFile = getattr(owner, "getDerivedFile", None)
        if callable(getFile) and record.get("attachmentName") in getattr(owner, "derivedFiles", {}):
            try: content = Path(getFile(record["attachmentName"])).read_bytes()
            except Exception: content = None
        if content is None and record.get("localPath"):
            try: content = Path(record["localPath"]).read_bytes()
            except OSError: content = None
        if content is None or hashlib.sha256(content).hexdigest() != record.get("sha256"): return None, dict(self.actionLogs)
        document = json.loads(content.decode("utf-8"))
        return list(document["invocations"]), {**document["commandLogs"], **self.actionLogs}

    # +++++++++++++++++++++++++++++ _tallyLogs ++++++++++++++++++++++++++++++
    @staticmethod
    def _tallyLogs(logs):
        """For each stream (stdout, stderr): how many logs are referenced, how many were archived, and their bytes."""
        tally = {}
        for streams in logs.values():
            if not isinstance(streams, dict): continue
            for stream in ("stdout", "stderr"):
                record = streams.get(stream)
                if not isinstance(record, dict): continue
                counts = tally.setdefault(stream, {"count": 0, "archived": 0, "bytes": 0})
                counts["count"] += 1
                counts["archived"] += record.get("archiveStatus") == "archived"
                counts["bytes"] += record.get("size_bytes") or 0
        return tally

    # +++++++++++++++++++++++++++++ _logTally +++++++++++++++++++++++++++++++
    def _logTally(self):
        """The logs of this execution, counted by stream (_tallyLogs): those in history and those in its invocations file, without reading the file."""
        tally = self._tallyLogs(self.actionLogs)
        for stream, counts in (self.actionInvocationFile.get("logs") or {}).items():
            total = tally.setdefault(stream, {"count": 0, "archived": 0, "bytes": 0})
            for key in total: total[key] += counts.get(key, 0)
        return tally

    @staticmethod
    def captureActionInputs(args, kwargs, *, replayInput=None):
        """Capture supplied working inputs before scientific execution.

        Inspect direct arguments and built-in list/tuple/dict containers.
        Do not traverse arbitrary objects, resolve payloads, or read defaults.

        Saved references come only from storage-established session binding.
        They identify a saved source, not the complete current working state.

        String dictionary keys retain their existing path representation.
        Other dictionary keys use {"mappingKey": key}; the existing PGL codec
        preserves supported key types, including tuples.

        Configuration-only dictionaries impose no key-serialization requirement.
        A key on a path to a scientific input must be supported by the PGL codec.

        Cyclic container back-references are skipped on the active traversal path.
        Shared containers reached through separate argument paths are inspected
        separately. This records finite simple paths, not infinite cyclic paths.

        Pipeline replay metadata remains separate inside actionInput.
        Does not modify arguments, history, or database preferences.
        """
        from .pglDatabase import pglDatabase
        from .pglSession import pglSession

        inputs = []
        activeContainers = set()

        def visit(value, path):
            if isinstance(value, pglActionable) and not isinstance(value, pglAction):
                reference = (
                    pglDatabase._getBoundCheckpointReference(value)
                    if isinstance(value, pglSession) else None
                )
                inputs.append({
                    "path": deepcopy(path),
                    "objectClass": f"{type(value).__module__}.{type(value).__qualname__}",
                    "state": "workingObject",
                    "checkpoint": reference,
                })
                return

            # Do not invoke custom collection iteration or inspect arbitrary
            # attributes merely to discover provenance.
            if type(value) not in (list, tuple, dict): return

            identity = id(value)
            if identity in activeContainers: return

            activeContainers.add(identity)
            try:
                if type(value) is dict:
                    for key, child in value.items():
                        component = key if type(key) is str else {"mappingKey": key}
                        visit(child, [*path, component])
                else:
                    for index, child in enumerate(value):
                        visit(child, [*path, index])
            finally:
                activeContainers.remove(identity)

        for index, value in enumerate(args):
            visit(value, ["args", index])
        for name, value in kwargs.items():
            visit(value, ["kwargs", name])

        record = {
            "version": 2,
            "kind": "actionInputs",
            "inputs": inputs,
            "replayInput": deepcopy({} if replayInput is None else replayInput),
        }
        pglActionHistory.validateActionInputs(record)
        return record

    @staticmethod
    def validateActionInputs(record):
        """Validate new input provenance without connecting or changing records.

        Legacy string-keyed paths remain valid. Typed mapping-key components
        delegate key validation and encoding to the existing PGL codec.

        The PGL serializer—not plain json.dumps—is the persistence contract for
        records containing tuple keys. Do not coerce keys into display strings.

        Legacy actionInput records remain governed by their existing contracts.
        """
        import json
        from types import SimpleNamespace
        from uuid import UUID

        from .pglDatabase import pglDatabase
        from .pglSerialize import pglSerialize, _pglValidateMappingKey

        if type(record) is not dict or set(record) != {"version", "kind", "inputs", "replayInput"}:
            raise ValueError("Invalid action-input provenance fields.")
        if type(record["version"]) is not int or record["version"] != 2 or record["kind"] != "actionInputs":
            raise ValueError("Unsupported action-input provenance version or kind.")
        if type(record["inputs"]) is not list:
            raise ValueError("Action inputs must be a list.")

        seenPaths = set()
        for item in record["inputs"]:
            if type(item) is not dict or set(item) != {"path", "objectClass", "state", "checkpoint"}:
                raise ValueError("Invalid working-input provenance fields.")
            if item["state"] != "workingObject":
                raise ValueError("Action inputs must describe working objects.")

            path = item["path"]
            if type(path) is not list or len(path) < 2:
                raise ValueError("Action input requires an argument path.")
            if path[0] == "args":
                if type(path[1]) is not int or path[1] < 0:
                    raise ValueError("Invalid positional argument path.")
            elif path[0] == "kwargs":
                if type(path[1]) is not str:
                    raise ValueError("Invalid keyword argument path.")
            else:
                raise ValueError("Unknown action argument path root.")

            for position, component in enumerate(path[2:], start=2):
                if type(component) is str: continue
                if type(component) is int and component >= 0: continue

                if type(component) is not dict or set(component) != {"mappingKey"}:
                    raise ValueError("Unsupported action argument path component.")

                key = component["mappingKey"]
                if type(key) is str:
                    raise ValueError("String mapping keys must use the existing direct path representation.")

                _pglValidateMappingKey(key, f"actionInput.path[{position}].mappingKey")

            # Encode through the shared codec so typed keys cannot collide with
            # string keys or sequence indices. No arbitrary scientific values
            # are serialized here.
            encodedPath = pglSerialize.toJSON(SimpleNamespace(path=path), strict=True)
            pathKey = json.dumps(json.loads(encodedPath), sort_keys=True, separators=(",", ":"), allow_nan=False)
            if pathKey in seenPaths:
                raise ValueError("Duplicate action input argument path.")
            seenPaths.add(pathKey)

            if not isinstance(item["objectClass"], str) or not item["objectClass"].strip():
                raise ValueError("Action input requires an object class label.")

            reference = item["checkpoint"]
            if reference is None: continue
            if type(reference) is not dict or set(reference) != {"databaseID", "sessionID", "databaseName"}:
                raise ValueError("Invalid action checkpoint reference.")

            sessionID = reference["sessionID"]
            if type(sessionID) is not int or not 0 <= sessionID <= 9223372036854775807:
                raise ValueError("Action checkpoint sessionID must be a nonnegative PostgreSQL bigint.")

            databaseID = reference["databaseID"]
            if not isinstance(databaseID, str):
                raise ValueError("Action checkpoint databaseID must be a UUID string.")
            try:
                parsed = UUID(databaseID)
            except (ValueError, AttributeError):
                raise ValueError("Invalid action checkpoint databaseID.") from None
            if str(parsed) != databaseID or parsed.int == 0:
                raise ValueError("Action checkpoint databaseID must be canonical and nonzero.")

            label = reference["databaseName"]
            if (
                not isinstance(label, str) or not label.strip()
                or any(character in label for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("Invalid action checkpoint databaseName label.")

        replay = record["replayInput"]
        if type(replay) is not dict:
            raise ValueError("Pipeline replay input must be a dictionary.")

        if replay:
            if replay == {"version": 1, "kind": "workingObject"}:
                if type(replay["version"]) is not int:
                    raise ValueError("Invalid working-object replay input version.")
            else:
                pglDatabase._validatePipelineReplayInput(replay)

        return record

    @staticmethod
    def getRecordedReplayInput(record):
        """Read pipeline replay metadata without rewriting historical records.

        Legacy histories store replay metadata directly in actionInput.
        New histories preserve it inside the version-2 actionInputs record.
        Ordinary working-source references are never promoted to replay inputs.
        """
        if type(record) is not dict:
            raise ValueError("Action input must be a dictionary.")

        if record.get("kind") == "actionInputs":
            pglActionHistory.validateActionInputs(record)
            return deepcopy(record["replayInput"])

        return deepcopy(record)

           

########################
# class pglActionable
########################
class pglActionable(pglTraitSettings):
    """Scientific object carrying history and runtime checkpoint state."""

    actionHistory = List(Instance(pglActionHistory), help="History of actions that have been run")
    _failedActionIDs = List(Unicode(), help="Failed executions that may have modified this working object").tag(serialize=False)
    _checkpointBaseline = Dict(default_value={}, help="Storage-managed checkpoint identity and history boundary").tag(serialize=False)

    ################################################################
    # Configure and run actions on the working object
    ################################################################
    def configure(self, action, **kwargs):
        """Actions #1: Configure and append a replayable action, or append a configured instance.

        The action must accept the working object as its sole required execution
        input. Returns the queued action, or None if configuration failed or
        was cancelled. The queue lives on the working object in memory.

        A pipeline (pglPipeline, e.g. from pglPipeline.loadPipeline) queues each
        of its steps as a step of its own, with the saved pipelines it runs
        replaced by their steps as saved now (loaded from the database that
        settings or settingsName name; the default one if neither), as a run of
        it does. With nothing else waiting, the queue takes the pipeline's name.
        Returns the queue (a pglPipeline). Saving the session then keeps them
        waiting to run (pglDatabase.saveSession), e.g. to change their settings
        before running them.

        Example:
            session.configure(pglActionsMRI.matchScansToRuns)
            session.configure(pglActionsFixes.fixVolumeTimes, maxStd=3.0)
            session = session.run()
            session.configure(pglPipeline.loadPipeline("FreeSurfer"))
        """
        try:
            if isinstance(action, pglPipeline):
                unknown = set(kwargs) - {"settings", "settingsName"}
                if unknown: raise TypeError(f"A pipeline is queued as it is saved: change its steps' settings after queuing them, not with {', '.join(sorted(unknown))}.")
                return self._appendConfiguredPipeline(action, **kwargs)
            if isinstance(action, type) and issubclass(action, pglAction):
                action = action()
                if "session" in action._getKeywordNames(action.configure):
                    kwargs["session"] = self
                if action._configureStandalone(**kwargs) is False or not action.isConfigured():
                    return None
            elif kwargs:
                raise TypeError("Pass settings with an action class, or pass an already configured action.")

            return self._appendConfiguredAction(action)
        except Exception as error:
            pglMessages.warning(f"Could not add a configured action: {error}")
            return None

    # ==============================================================
    def _appendConfiguredPipeline(self, pipeline, *, settings=None, settingsName=None):
        """configure() with a pipeline: its steps queued, saved pipelines it runs replaced by theirs; returns the queue."""
        # a copy (its name and catalog identity kept), so running the queue leaves the pipeline given as it was
        steps = pipeline._expandReferences(settings=settings, settingsName=settingsName)
        steps._checkPipelineRunInputs(steps.name or "The pipeline")
        queue = getattr(self, "_configuredPipeline", None)
        if queue is not None and getattr(queue, "_configuredRunInProgress", False):
            raise RuntimeError("Wait for the current session run to finish before configuring another action.")
        # nothing waiting: the pipeline is the queue; else its steps go after those waiting
        if queue is None or getattr(queue, "_configuredCompleted", 0) >= len(queue.actions):
            steps._configuredCompleted = 0
            self._configuredPipeline = steps
            return steps
        queue.insert(steps, expand=True)
        return queue

    # ==============================================================
    def _appendConfiguredAction(self, action):
        """Store an independent, replayable step in configuration order."""
        if not isinstance(action, pglAction):
            raise TypeError("Choose a PGL action that runs with session=...")

        action._checkPipelineRunInputs(action.name)

        pipeline = getattr(self, "_configuredPipeline", None)
        if pipeline is None:
            pipeline = pglPipeline(name="Configured actions")
        if getattr(pipeline, "_configuredRunInProgress", False):
            raise RuntimeError("Wait for the current session run to finish before configuring another action.")

        pipeline.insert(action)
        self._configuredPipeline = pipeline
        return pipeline.actions[-1]

    # ==============================================================
    def run(self, *, rerun=False, compatibility="loose"):
        """Actions #2: Run queued actions in order, starting at the first incomplete step.

        Each step records its own execution in the working object's history.
        Returns the resulting working object, or None on failure. Steps that
        succeeded before a failure are skipped on the next call. A failed step
        may have changed the working object. Use rerun=True to run the whole
        queue again on the current working object.

        Example:
            session.configure(pglActionsFixes.fixVolumeTimes)
            newSession = session.run()
            if newSession: session = newSession
        """
        return self._runQueue(rerun=rerun, compatibility=compatibility)

    # ==============================================================
    def _runQueue(self, *, rerun=False, compatibility="loose", count=None):
        """run(), running at most count steps (None: all that are left). pglActionRunner runs a pipeline one step at a
        time with count=1, saving a checkpoint after each."""
        pipeline = getattr(self, "_configuredPipeline", None)
        if pipeline is None:
            pglMessages.message("No actions are configured. Use session.configure(Action, ...) to add an action.")
            return self
        if getattr(pipeline, "_configuredRunInProgress", False):
            pglMessages.warning("The configured actions are already running.")
            return None

        working = getattr(pipeline, "_configuredWorking", self)
        start = 0 if rerun else getattr(pipeline, "_configuredCompleted", 0)
        # steps that run a saved pipeline (pglPipelineReference): replaced by its steps as saved now (from the default database),
        # each run and recorded as an action of its own
        try:
            pipeline._expandQueuedReferences(start)
        except ValueError as error:
            pglMessages.warning(f"The configured actions did not run. {error}")
            return None
        if start == len(pipeline.actions):
            pglMessages.message("All configured actions have already run. Configure another action or use run(rerun=True).")
            return working
        end = None if count is None else min(start + count, len(pipeline.actions)) - 1

        pipeline._configuredRunInProgress = True
        try:
            return pipeline._runConfigured(working, start, compatibility=compatibility, end=end)
        except Exception as error:
            pglMessages.warning(f"Could not run the configured actions: {error}")
            return None
        finally:
            pipeline._configuredRunInProgress = False

    ################################################################
    # Actions waiting to run: kept with a saved checkpoint
    ################################################################
    # A checkpoint saved with configured actions that have not run yet keeps them (saveSession stores
    # _pendingRecord() in the checkpoint's meta.pgl_pending, and loadSession restores it with
    # _restorePending), so session.run() continues where it stopped: after a pipeline run that failed
    # or was cancelled part way (pglActionRunner saves a checkpoint after each step), or one saved on purpose.

    # ==============================================================
    def _pendingActions(self):
        """The configured actions that have not run on this object yet, as (queue, first): the queue (a pglPipeline)
        and the index of its first step not run. None if there are none, or if they now run on another object (an
        action returned a new working object, which holds them)."""
        pipeline = getattr(self, "_configuredPipeline", None)
        if pipeline is None or getattr(pipeline, "_configuredWorking", self) is not self: return None
        first = getattr(pipeline, "_configuredCompleted", 0)
        return (pipeline, first) if first < len(pipeline.actions) else None

    # ==============================================================
    def _pendingRecord(self):
        """What a saved checkpoint keeps of the actions waiting to run (meta.pgl_pending), or None if there are none:
        version, recipe (the queue's recipe JSON, all its steps), start (its first step not run), and summary (what
        the database viewer reads without loading the session: count waiting, next (its name), stepCount, pipelineName)."""
        pending = self._pendingActions()
        return None if pending is None else self._pendingRecordOf(*pending)

    # ==============================================================
    @staticmethod
    def _pendingRecordOf(pipeline, first):
        """_pendingRecord for a queue (a pglPipeline) whose steps from first have not run, or None if there are none (e.g. the database
        viewer's History view, saving the steps waiting on a checkpoint as changed there)."""
        if first >= len(pipeline.actions): return None
        summary = {"count": len(pipeline.actions) - first, "next": pipeline.actions[first].name, "stepCount": len(pipeline.actions), "pipelineName": pipeline.name}
        return {"version": 1, "recipe": pipeline.toJSON(strict=True), "start": first, "summary": summary}

    # ==============================================================
    def _restorePending(self, record):
        """Queue again the actions a loaded checkpoint kept waiting to run (_pendingRecord), so run() continues with them.
        A record that cannot be restored (e.g. an action no longer installed) warns and leaves nothing queued."""
        if not record: return
        try:
            if not isinstance(record, dict) or record.get("version") != 1: raise ValueError("its record is not one this version of PGL reads")
            pipeline = pglPipeline.fromJSON(record["recipe"], strict=True, compatibility="loose")
            start = record.get("start")
            if pipeline is None: raise ValueError("its recipe could not be read")
            if type(start) is not int or not 0 <= start < len(pipeline.actions): raise ValueError(f"its first step waiting ({start!r}) is not one of its {len(pipeline.actions)} steps")
        except Exception as error:
            pglMessages.warning(f"The actions waiting to run on this checkpoint could not be restored ({error}), so none are queued. Configure them again with session.configure().", level=1)
            return
        pipeline._configuredCompleted = start
        self._configuredPipeline = pipeline

    # ==============================================================
    def _printPendingActions(self):
        """history(): the configured actions waiting to run, if any."""
        pending = self._pendingActions()
        if pending is None: return
        pipeline, first = pending
        source = "" if pipeline.name == "Configured actions" else f" (pipeline {pipeline.name!r})"
        pglMessages.printHeader("waiting to run")
        for index in range(first, len(pipeline.actions)):
            pglMessages.print(f"step {index + 1} of {len(pipeline.actions)}{source}: {pipeline.actions[index].name}")
        pglMessages.print("Run them with session.run().")

    # ==============================================================
    def _recordFailedAction(self, actionID):
        """Remember a failed attempt without changing scientific history.

        Later successful actions do not clear an earlier failure.
        """
        if not isinstance(actionID, str) or not actionID:
            raise ValueError("A failed action must have a nonempty execution ID.")

        if actionID not in self._failedActionIDs:
            self._failedActionIDs = [*self._failedActionIDs, actionID]

    def history(self, actionIndex=None, *, verbose=False, showProducts=False, showLogs=False, tail=None, cacheDirectory=None):
        """History and products #1: List history or inspect one action and its saved command logs.

        history():
            Numbered action list with archived-log counts.

        history(showProducts=True):
            Include aligned product-kind summaries beneath each action.

        history(verbose=True):
            Include bounded configuration settings for each action and
            technical product-summary metadata when showProducts=True.

        history(index):
            One action in detail: its configuration, the products it
            consumed (input products) and made (output products), external
            commands, and log files. Negative indices count from the end,
            just like a Python list: history(-1) selects the last action;
            history(-2) the preceding one. The displayed history index
            remains nonnegative.

        history(index, showProducts=True):
            Also list each output product's numbered files and matrices, the
            same numbers product.getFile(i), product.display(i), and
            product.getMatrix(i) take. verbose=True adds IDs, hashes, paths,
            and the remaining recorded metadata.

        history(index, showLogs=True, tail=None):
            Retrieve and print logs. tail optionally limits each log to its
            final N lines. None prints the complete contents.

        Legacy history(True/False) remains a positional verbose setting.
        Listing and product summaries read history metadata only.
        No session/run overview is printed.
        Only showLogs requests log payload retrieval.

        Example:
            session.history()                      # every action
            session.history(3, verbose=True)       # one action in detail
            session.history(5, showProducts=True)  # with its files and matrices
            session.history(3, showLogs=True)      # with its command logs
        """
        from collections import deque
        from pathlib import Path

        # Preserve the previous history(verbose) positional calling convention.
        if type(actionIndex) is bool:
            verbose = verbose or actionIndex
            actionIndex = None

        if actionIndex is not None and type(actionIndex) is not int:
            raise TypeError("actionIndex must be an integer or None.")
        if any(type(value) is not bool for value in (verbose, showProducts, showLogs)):
            raise TypeError("verbose, showProducts, and showLogs must be Boolean.")
        if tail is not None and (type(tail) is not int or tail <= 0):
            raise ValueError("tail must be a positive integer or None.")
        if showLogs and actionIndex is None:
            raise ValueError("Select a history index when requesting log contents.")

        # Accept Python-style negative indexing, then normalize for display.
        # Out-of-bounds selection warns and returns without printing history.
        if actionIndex is not None:
            historyCount = len(self.actionHistory)
            if not -historyCount <= actionIndex < historyCount:
                validRange = f"-{historyCount} through {historyCount - 1}" if historyCount else "(history is empty)"
                pglMessages.warning(f"actionIndex {actionIndex} is outside this object's history. Valid indices: {validRange}.", level=1)
                return
            if actionIndex < 0: actionIndex += historyCount
            
        pglMessages.printHeader("action history")

        if self._failedActionIDs:
            pglMessages.warning(
                "This working object has failed action attempts and is blocked from checkpoint saving. "
                "Reload a saved checkpoint before continuing with a saveable analysis.",
                level=2,
            )

        if not self.actionHistory:
            pglMessages.message(f"{type(self).__name__} has no history")
            if actionIndex is None: self._printPendingActions()
            return

        widths = self._productSummaryWidths() if showProducts else None

        if actionIndex is None:
            for index, entry in enumerate(self.actionHistory):
                pglMessages.print(self._historyActionLine(index, entry))
                if showProducts: self._printProductRows(entry, widths=widths, verbose=verbose)
                if verbose: self._printSettingsSummary(entry.actionSettings, emptyText="(No saved configuration parameters)")
            self._printPendingActions()
            return

        # One action in detail. The output products section below covers
        # what the per-action summary rows would show.
        entry = self.actionHistory[actionIndex]
        pglMessages.print(self._historyActionLine(actionIndex, entry))
        # when it ran, how long it took, who ran it, and the computer it ran on (as the database viewer's History view shows them: describe)
        try: facts = dict(entry.describe(session=self))
        except Exception: facts = {}
        for label in ("Ran", "Took", "Ran by", "Ran on", "Machine", "System"):
            if facts.get(label): pglMessages.print(f"    {label}: {facts[label]}")
        if verbose:
            pglMessages.print(f"    Execution ID: {entry.actionID}")
            if entry.parentActionID: pglMessages.print(f"    Parent execution: {entry.parentActionID}")
        if entry.actionError is not None: pglMessages.print(f"    Error: {entry.actionError}")

        pglMessages.printHeader("configuration")
        self._printSettingsSummary(entry.actionSettings, emptyText="(No saved configuration parameters)")

        if entry.actionApplication:
            pglMessages.printHeader("application")
            for key, value in entry.actionApplication.items():
                if key != "schemaVersion": pglMessages.print(f"    {key} = {self._productDisplayText(value, 160)}")

        # Products the action consumed, each resolved from a selector
        pglMessages.printHeader("input products")
        if entry.actionProductInputs:
            # A product chosen two ways (by name, then by its exact ID) is one input.
            groups = {}
            for productInput in entry.actionProductInputs:
                key = ((productInput.get("product") or {}).get("productID"), repr(productInput.get("checkpoint")))
                groups.setdefault(key, []).append(productInput)
            for productInputs in groups.values(): self._printInputProduct(productInputs, verbose=verbose)
        else:
            pglMessages.print("(None)")

        # Products the action made
        pglMessages.printHeader("output products")
        if entry.actionProducts:
            for record in entry.actionProducts: self._printOutputProduct(entry, record, listContents=showProducts, verbose=verbose)
            if not showProducts: pglMessages.print(f"List files and matrices: session.history({actionIndex}, showProducts=True)")
        else:
            pglMessages.print("(None)")

        pglMessages.printHeader("external commands")
        # kept in an attached file (actionInvocationFile) once the action finished; history has their summary
        moved = entry.actionInvocationFile
        invocations, logs = entry._executionRecords(self)
        if not entry.actionInvocations and not moved:
            pglMessages.print("(None)")
        elif verbose and invocations is not None:
            # Every invocation with its full command. Invocation IDs remain
            # the authoritative association between commands and log files.
            for invocation in invocations:
                label, command = self._invocationCommand(invocation)
                pglMessages.print(f"    {label} — {invocation.get('status', 'unknown')} | {invocation.get('invocationID', '(unknown)')}")
                if command: pglMessages.print(f"        {command}")
        elif invocations is None:
            self._printInvocationSummary(moved)
            pglMessages.print(f"    (Their full records and their logs, in {moved['attachmentName']}, can't be read here.)")
        else:
            self._printInvocationSummary(self._invocationGroups(invocations))
            pglMessages.print(f"Every command in full: session.history({actionIndex}, verbose=True)")

        pglMessages.printHeader("log files")
        records = list(self._historyLogRecords(entry, logs))
        if not records:
            pglMessages.print("(No archived logs; older history may contain only original paths in actionInvocations.)")
            return

        attachments = getattr(self, "derivedFiles", {})
        getFile = getattr(self, "getDerivedFile", None)

        # Label each log by the program that wrote it; console logs first.
        programs = {invocation.get("invocationID"): self._invocationCommand(invocation)[0] for invocation in invocations or []}
        def logSource(invocationID): return "console" if str(invocationID).endswith(":console") else programs.get(invocationID, str(invocationID))
        records.sort(key=lambda item: logSource(item[0]) != "console")

        # Default: console logs one per line, command logs grouped by program.
        if not verbose and not showLogs:
            grouped = {}
            for invocationID, stream, record in records:
                source = logSource(invocationID)
                if source != "console":
                    grouped.setdefault(source, []).append(record)
                    continue
                size = record.get("size_bytes")
                sizeText = f"{size:,} bytes" if type(size) is int else "size not recorded"
                state = record.get("archiveStatus", "unknown") + ("" if record.get("attachmentName") in attachments else ", not attached here")
                pglMessages.print(f"    console {stream}: {record.get('attachmentName')} | {sizeText} | {state}")
            if grouped:
                sourceWidth = max(len(source) for source in grouped)
                for source, group in grouped.items():
                    archivedCount = sum(1 for record in group if record.get("archiveStatus") == "archived")
                    missing = sum(1 for record in group if record.get("attachmentName") not in attachments)
                    state = "all archived" if archivedCount == len(group) else f"{archivedCount} of {len(group)} archived"
                    if missing: state += f", {missing} not attached here"
                    totalBytes = sum(record.get("size_bytes") or 0 for record in group)
                    pglMessages.print(f"    {source:<{sourceWidth}}  {len(group):>4} logs | {totalBytes:,} bytes | {state}")
                pglMessages.print(f"Every log file: session.history({actionIndex}, verbose=True)")
            if any(record.get("archiveStatus") == "archived" for _, _, record in records):
                pglMessages.print(f"Show contents: session.history({actionIndex}, showLogs=True), or add tail=50 for the last lines")
            return

        # archived logs this object has no attachment for (e.g. a raw checkpoint: saveRawSession keeps the acquisition, not the
        # logs of the action that loaded it): each says so on its line, and one note says why, rather than a warning for each
        unattached = []
        for invocationID, stream, record in records:
            attachmentName = record.get("attachmentName")
            attachment = attachments.get(attachmentName)
            archived = record.get("archiveStatus") == "archived"

            # One line per log: source, file, size, and whether it is here.
            source = logSource(invocationID)
            size = record.get("size_bytes")
            sizeText = f"{size:,} bytes" if type(size) is int else "size not recorded"
            state = record.get("archiveStatus", "unknown") + ("" if attachment is not None else ", not attached here")
            pglMessages.print(f"    {source} {stream}: {attachmentName} | {sizeText} | {state}")
            if verbose:
                pglMessages.print(f"        Invocation: {invocationID}")
                if record.get("originalPath"): pglMessages.print(f"        Original path: {record['originalPath']}")
                if record.get("localPath") and record.get("localPath") != record.get("originalPath"):
                    pglMessages.print(f"        Archived from: {record['localPath']}")
            if record.get("error"): pglMessages.print(f"        Archival diagnostic: {record['error']}")

            if not showLogs: continue

            if not archived:
                pglMessages.print("    Log contents unavailable: archival did not complete.")
                continue
            if callable(getFile) and attachment is None:
                unattached.append(record)
                continue

            try:
                path = self._logPath(record, cacheDirectory=cacheDirectory)
                pglMessages.printHeader(f"{source} {stream}")

                if record.get("size_bytes") == 0:
                    pglMessages.print("(Empty log)")
                    continue

                # Stream full logs line by line; retain only the requested tail.
                with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
                    lines = handle if tail is None else deque(handle, maxlen=tail)
                    for line in lines:
                        pglMessages.print(line.rstrip("\r\n"))

            except Exception as error:
                pglMessages.warning(
                    f"Could not display {stream} for invocation {invocationID}: {error}",
                    level=1,
                )

        if unattached:
            # where they were archived: the log archive (actionLogs) if one is there, else the folder of the first
            paths = [Path(record["localPath"]) for record in unattached if record.get("localPath")]
            where = next((path for path in paths if path.parent.name == "actionLogs"), paths[0] if paths else None)
            pglMessages.print(f"Contents of {len(unattached)} log{'s' if len(unattached) != 1 else ''} not shown: they are not attached here. "
                              "A raw checkpoint (saveRawSession) keeps the acquisition, not the logs of the action that loaded it."
                              + (f" They were archived on the computer that ran the action (e.g. {Path(where).parent})." if where else ""))

        if not showLogs and any(record.get("archiveStatus") == "archived" for _, _, record in records):
            pglMessages.print(f"Show contents: session.history({actionIndex}, showLogs=True), or add tail=50 for the last lines")

    # ==============================================================
    def getLogs(self, actionIndex, *, tail=None, cacheDirectory=None):
        """The logs of one action in history (by its zero-based index), for reading or display: its console output first, then
        each command it ran, in order. Returns a list of dicts, one per log:
            source: "console", or the program that wrote it (e.g. "3dvolreg"); stream: "stdout" or "stderr"
            invocationID: the command's (None for the console); command: its full command line, if recorded
            status: how the command ended (e.g. "success"), if recorded; sizeBytes: the log's size
            text: its contents (the last tail lines, if tail is given), or None if they cannot be read here
            lines: how many lines it has (None if unread); problem: why it cannot be read, else None
        Returns None after a warning for an invalid actionIndex. Use history(actionIndex, showLogs=True) to print them."""
        from collections import deque
        from numbers import Integral

        if not isinstance(actionIndex, Integral) or isinstance(actionIndex, bool) or not 0 <= actionIndex < len(self.actionHistory):
            pglMessages.warning(f"There is no action {actionIndex!r} in this history: choose one from 0 to {len(self.actionHistory) - 1} (session.history()).")
            return None
        entry = self.actionHistory[actionIndex]
        invocations, logs = entry._executionRecords(self)
        commands = {invocation.get("invocationID"): (*self._invocationCommand(invocation), invocation.get("status")) for invocation in invocations or []}
        records = list(self._historyLogRecords(entry, logs))
        records.sort(key=lambda item: not str(item[0]).endswith(":console"))
        result = []
        for invocationID, stream, record in records:
            console = str(invocationID).endswith(":console")
            label, command, status = commands.get(invocationID, (str(invocationID), None, None))
            item = {"source": "console" if console else label, "stream": stream, "invocationID": None if console else invocationID, "command": command,
                    "status": status, "sizeBytes": record.get("size_bytes"), "text": None, "lines": None, "problem": None}
            if record.get("archiveStatus") != "archived": item["problem"] = "it was not archived" + (f": {record['error']}" if record.get("error") else "")
            elif record.get("size_bytes") == 0: item.update(text="", lines=0)
            else:
                try:
                    with Path(self._logPath(record, cacheDirectory=cacheDirectory)).open("r", encoding="utf-8", errors="replace") as handle:
                        count, kept = 0, deque(maxlen=tail)
                        for line in handle:
                            count += 1
                            kept.append(line.rstrip("\r\n"))
                    item.update(text="\n".join(kept), lines=count)
                except Exception as error:
                    item["problem"] = str(error)
            result.append(item)
        return result

    # ==============================================================
    def _logPath(self, record, *, cacheDirectory=None):
        """A recorded log's file, checked against its recorded identity: this object's attachment (a session), else the local archive
        (an action object carrying history but no attachments). Raises if it is absent or differs."""
        getFile = getattr(self, "getDerivedFile", None)
        if callable(getFile):
            # Never silently substitute a stale filesystem path for a missing attachment on a session.
            attachment = getattr(self, "derivedFiles", {}).get(record.get("attachmentName"))
            if attachment is None: raise ValueError("The log attachment is absent from this object.")
            if any(attachment.get(key) != record.get(key) for key in ("sha256", "size_bytes")): raise ValueError("The attachment identity differs from action history.")
            path = getFile(record["attachmentName"], cacheDirectory=cacheDirectory)
            if path is None: raise ValueError("The log attachment could not be retrieved.")
            return path
        from .pglExternalTools import pglExternalTool
        path = Path(record["localPath"])
        if pglExternalTool._fileIdentity(path) != {key: record[key] for key in ("sha256", "size_bytes")}: raise ValueError("The local archive identity differs from history.")
        return path

    # ==============================================================
    def _productGetCommand(self, record):
        """Return the simplest getProduct call that selects exactly this product.

        The name alone when it resolves to this product (the current
        version). When the name is ambiguous, such as an earlier version a
        rerun replaced, the name with its history entry's actionNum. The
        exact productID only if neither selects it.
        """
        name, productID = record.get("name"), record.get("productID")
        try:
            if name and pglProductSelector(name)._resolve(self).productID == productID:
                return f"session.getProduct({name!r})"
        except Exception:
            pass

        # The entry that made this product, if the name is unique there.
        for index, entry in enumerate(self.actionHistory):
            if not any(other.get("productID") == productID for other in entry.actionProducts): continue
            try:
                if name and self._getProductFromAction(name, index).productID == productID:
                    return f"session.getProduct({name!r}, actionNum={index})"
            except Exception:
                pass
            break
        return f"session.getProduct(productID={productID!r})"

    # ==============================================================
    @staticmethod
    def _invocationCommand(invocation):
        """Return (label, full command line or None) for one recorded invocation.

        The label is the executable's name, or the recorded operation for a
        step that ran other commands.
        """
        import shlex
        from pathlib import Path

        result = invocation.get("result") if isinstance(invocation.get("result"), dict) else {}
        specification = invocation.get("specification", invocation)
        if not isinstance(specification, dict): specification = {}
        executable = result.get("resolvedExecutable") or specification.get("requestedExecutable")
        label = Path(str(executable)).name if executable else specification.get("operation") or invocation.get("operation") or "step"
        arguments = specification.get("arguments")
        command = shlex.join([str(executable), *map(str, arguments)]) if executable and isinstance(arguments, (list, tuple)) else None
        return label, command

    # ==============================================================
    @staticmethod
    def _invocationGroups(invocations):
        """The invocations summarized by program or step (label, see _invocationCommand): {"programs": {label: runs, failed,
        seconds, example (one full command)}, "directories" the programs ran from, "versions" they reported}. Kept in
        pglActionHistory.actionInvocationFile when the invocations themselves are moved to a file."""
        from pathlib import Path

        programs, directories, versions = {}, set(), set()
        for invocation in invocations:
            label, command = pglActionable._invocationCommand(invocation)
            group = programs.setdefault(label, {"runs": 0, "failed": 0, "seconds": 0.0, "example": None})
            group["runs"] += 1
            group["failed"] += invocation.get("status") != "success"
            group["seconds"] += invocation.get("durationSeconds") or 0
            if group["example"] is None and command: group["example"] = command
            result = invocation.get("result") if isinstance(invocation.get("result"), dict) else {}
            if result.get("resolvedExecutable"): directories.add(str(Path(result["resolvedExecutable"]).parent))
            if result.get("reportedVersion"): versions.add(str(result["reportedVersion"]))
        return {"programs": programs, "directories": sorted(directories), "versions": sorted(versions)}

    # ==============================================================
    def _printInvocationSummary(self, summary):
        """Print one line per program or step: runs, failures, time, and an example (summary: _invocationGroups)."""
        import re

        programs = summary["programs"]
        labelWidth = max(len(label) for label in programs)
        for label, group in programs.items():
            runs, failed = group["runs"], group["failed"]
            outcome = "all succeeded" if not failed else f"{failed} failed"
            line = f"    {label:<{labelWidth}}  {runs:>4} run{'s' if runs != 1 else ' '}  {outcome}, {pglTimestamp.formatDuration(group['seconds'])}"

            # One example command, with paths shortened to their file names.
            example = group.get("example")
            if example:
                example = re.sub(r"(?:/[^\s/']+)+/([^\s/']+)", r"\1", example)
                line += f"  e.g. {self._productDisplayText(example, 90)}"
            pglMessages.print(line)

        if summary["directories"]: pglMessages.print(f"    Programs from: {', '.join(summary['directories'])}")
        if summary["versions"]: pglMessages.print(f"    Reported version: {'; '.join(summary['versions'])}")

    # ==============================================================
    def _printInputProduct(self, productInputs, *, verbose=False):
        """Print one consumed product: what it is, what made it, and how it was chosen.

        productInputs are the recorded inputs that resolved to the same
        product through the same checkpoint. Reads the recorded selectors,
        product reference, and checkpoint only.
        """
        text = self._productDisplayText
        product = productInputs[0].get("product") or {}
        checkpoint = productInputs[0].get("checkpoint")

        pglMessages.print(f"    {text(product.get('name') or '(unnamed)')} [{text(product.get('kind') or 'unspecified')}]")

        # The producing action, found by its execution ID in this history.
        producerID = product.get("producerActionID")
        producerIndex = next((index for index, candidate in enumerate(self.actionHistory) if producerID and candidate.actionID == producerID), None)
        madeBy = "an action not in this history" if producerIndex is None else f"history entry {producerIndex} ({self.actionHistory[producerIndex].actionName})"
        pglMessages.print(f"        Made by: {madeBy}")

        # The selectors the action used (a name or an exact product ID).
        chosen = []
        for productInput in productInputs:
            selector = productInput.get("selector") or {}
            kindText = f", kind {selector['kind']!r}" if selector.get("kind") else ""
            if selector.get("productID"): description = "exact product ID"
            elif selector.get("productName"): description = f"name {selector['productName']!r}{kindText}"
            else: description = "not recorded"
            if description not in chosen: chosen.append(description)
        pglMessages.print(f"        Selected by: {', then '.join(chosen)}")

        # The saved checkpoint the product was read through, if any.
        if isinstance(checkpoint, dict):
            pglMessages.print(f"        Read from: saved session {checkpoint.get('sessionID')} in the {checkpoint.get('databaseName')} database")
        else:
            pglMessages.print("        Read from: an unsaved working session")

        if verbose:
            pglMessages.print(f"        Product ID: {product.get('productID')}")
            pglMessages.print(f"        Producer action ID: {producerID}")
            if product.get("sha256"): pglMessages.print(f"        Record SHA-256: {product['sha256']}")

    # ==============================================================
    def _printOutputProduct(self, entry, record, *, listContents=False, verbose=False):
        """Print one product an action made, with how to get and inspect it.

        listContents=True lists numbered files and matrices in the order
        product.getFile(i), product.display(i), and product.getMatrix(i) use.
        Reads recorded metadata and attachment presence only.
        """
        from collections import Counter
        from pathlib import Path

        text = self._productDisplayText
        metadata = record.get("metadata") or {}
        artifacts = record.get("artifacts") or {}
        status = record.get("recordStatus") or "unspecified"
        productID = record.get("productID")
        committed = entry.actionStatus == pglActionStatus.SUCCESS and status == "committed" and isinstance(productID, str) and bool(productID.strip())

        heading = f"    {text(record.get('name') or '(unnamed)')} [{text(record.get('kind') or 'unspecified')}]"
        pglMessages.print(heading if committed else f"{heading} | {text(status)}, not selectable")

        # Short scalar descriptions, in the same order as product.print().
        usefulKeys = (
            "backend", "operation", "description", "summary",
            "nScans", "nRuns", "nConditions", "nTrials", "nVolumes", "nMatrices", "nTransforms",
            "units", "coordinateSystem",
        )
        details = [f"{key}={text(metadata[key], 90)}" for key in usefulKeys if type(metadata.get(key)) in (str, bool, int, float)]
        if details: pglMessages.print(f"        {'; '.join(details)}")

        # File and matrix counts, noting anything no longer attached here.
        derivedFiles = getattr(self, "derivedFiles", {})
        mri = getattr(self, "mri", None)
        attachedMatrices = {**getattr(self, "dataMatrices", {}), **getattr(mri, "dataMatrices", {})}
        matrices = sorted(
            (item for item in metadata.get("matrices", []) if isinstance(item, dict) and "matrixUUID" in item and "role" in item),
            key=lambda item: item["role"],
        )
        filesGone = sum(1 for artifact in artifacts.values() if artifact.get("attachmentName") not in derivedFiles)
        matricesGone = sum(1 for item in matrices if item.get("matrixName") not in attachedMatrices)
        fileTypes = Counter(Path(role).suffix.lstrip(".").lower() or "other" for role in artifacts)
        # Break down by type only when some files have an extension.
        typeText = ", ".join(f"{count} {suffix}" for suffix, count in fileTypes.most_common()) if set(fileTypes) - {"other"} else ""
        contents = [f"{len(artifacts)} files" + (f" ({typeText})" if typeText else "")]
        if filesGone: contents[-1] += f", {filesGone} not attached here"
        if matrices: contents.append(f"{len(matrices)} matrices" + (f", {matricesGone} not attached here" if matricesGone else ""))
        pglMessages.print(f"        Contents: {'; '.join(contents)}")

        # Replacement relationships recorded through supersedesProductID.
        supersedesID = (metadata.get("_productRevision") or {}).get("supersedesProductID")
        for index, candidate in enumerate(self.actionHistory):
            for other in candidate.actionProducts:
                if other.get("recordStatus") != "committed": continue
                if supersedesID and other.get("productID") == supersedesID:
                    pglMessages.print(f"        Replaces: {text(other.get('name'))} from history entry {index}")
                if productID and ((other.get("metadata") or {}).get("_productRevision") or {}).get("supersedesProductID") == productID:
                    released = " Its released files and matrices are no longer available." if filesGone or matricesGone else ""
                    pglMessages.print(f"        Superseded by: {text(other.get('name'))} from history entry {index}.{released}")

        # How to get the product.
        if committed:
            pglMessages.print(f"        Get: product = {self._productGetCommand(record)}")

        if verbose:
            pglMessages.print(f"        Product ID: {productID}")
            pglMessages.print(f"        Status: {text(status)}")
            # Remaining metadata, with nested records shown by size only.
            for key in sorted(set(metadata) - set(usefulKeys)):
                if key.startswith("_") or key == "matrices": continue
                value = metadata[key]
                valueText = f"{len(value)} items" if isinstance(value, (list, tuple, dict)) else text(value, 100)
                pglMessages.print(f"        {text(key, 40)}: {valueText}")

        if not listContents: return

        # Numbered files: images can be shown, any file can be fetched.
        if artifacts:
            pglMessages.print("        Files:")
            for index, role in enumerate(sorted(artifacts)):
                artifact = artifacts[role]
                note = "" if artifact.get("attachmentName") in derivedFiles else "  (not attached here)"
                pglMessages.print(f"        {index:>5}  {text(role)}{note}")
                if verbose:
                    size = artifact.get("size_bytes")
                    pglMessages.print(f"               {size:,} bytes | {text(artifact.get('attachmentName'))} | SHA-256 {artifact.get('sha256')}" if type(size) is int else f"               {text(artifact.get('attachmentName'))}")

        # Numbered matrices with their recorded shape and type.
        if matrices:
            pglMessages.print("        Matrices:")
            for index, item in enumerate(matrices):
                shape = item.get("shape")
                description = [f"{tuple(shape)}" if shape is not None else "", str(item.get("dtype") or "")]
                if item.get("matrixName") not in attachedMatrices: description.append("(not attached here)")
                pglMessages.print(f"        {index:>5}  {text(item['role']):<24} {' '.join(part for part in description if part)}")
                if verbose: pglMessages.print(f"               {text(item.get('matrixName'))} | UUID {item.get('matrixUUID')}")

    ################################################################
    # Find a committed named scientific product
    ################################################################
    def getProduct(self, name=None, *, productID=None, actionNum=None):
        """History and products #2: Get a committed product by name, kind, history index, or exact ID.

        Integer:
            Zero-based actionHistory index. Select from that execution's products.

        String:
            Exact product names take precedence and retain existing explicit
            supersession semantics. Otherwise interpret the string as a kind.

        Multiple candidates:
            Open the existing item-selection dialog and require one selection.
            Cancellation returns None.

        Explicit productID:
            Resolve that exact product without a dialog.

        actionNum:
            With a name (or kind), select the product of that name made by
            history entry actionNum. Use it when the name alone is
            ambiguous, such as an earlier version a rerun replaced.
            Negative numbers count from the end, as in history().

        Does not load payloads, rerun producers, or record scientific consumption.
        Scientific actions should continue using pglProductSelector directly.

        Example:
            motion = session.getProduct("motion")   # by product name
            product = session.getProduct(5)         # from history() entry 5
            old = session.getProduct("GLMsingle", actionNum=5)   # that entry's version
        """
        from numbers import Integral

        try:
            if productID is not None:
                if name is not None or actionNum is not None: raise ValueError("Supply either productID alone, or a name with an optional actionNum.")
                return pglProductSelector(productID=productID)._resolve(self)

            if actionNum is not None: return self._getProductFromAction(name, actionNum)

            if isinstance(name, bool):
                raise TypeError("Supply a product name, kind, or integer history index—not a Boolean.")

            historyIndex = None
            if isinstance(name, Integral):
                historyIndex = int(name)
                if not 0 <= historyIndex < len(self.actionHistory):
                    raise ValueError(f"History index {historyIndex} is outside this object's action history.")
            elif not isinstance(name, str) or not name.strip():
                raise ValueError("Supply a product name, kind, integer history index, or productID.")

            candidates = [
                (index, entry, record)
                for index, entry in enumerate(self.actionHistory)
                if entry.actionStatus == pglActionStatus.SUCCESS
                for record in entry.actionProducts
                if record.get("recordStatus") == "committed"
            ]

            if historyIndex is not None:
                candidates = [item for item in candidates if item[0] == historyIndex]
                selectionLabel = f"action {historyIndex}"
            else:
                # Preserve established name/supersession semantics rather than
                # interpreting an existing name as a kind.
                if any(record.get("name") == name for _, _, record in candidates):
                    return pglProductSelector(name)._resolve(self)

                candidates = [item for item in candidates if item[2].get("kind") == name]
                selectionLabel = f"kind {name!r}"

            matches = []
            seenIDs = set()
            for index, entry, record in candidates:
                identifier = record.get("productID")
                if not isinstance(identifier, str) or not identifier.strip():
                    raise ValueError("A matching committed product lacks its productID.")
                if identifier in seenIDs: continue
                seenIDs.add(identifier)
                matches.append((index, entry, record))

            if not matches:
                if historyIndex is not None:
                    raise ValueError(f"Action history entry {historyIndex} has no committed products from a successful execution.")
                raise ValueError(f"No committed product has name or kind {name!r}.")

            if len(matches) == 1:
                selected = matches[0][2]
            else:
                from .pglDialog import pglDialogs

                labels = []
                for index, entry, record in matches:
                    productName = " ".join(str(record.get("name") or "(unnamed)").split())
                    kind = " ".join(str(record.get("kind") or "unspecified").split())
                    actionName = " ".join(str(entry.actionName).split())
                    dateTime = " ".join(str(entry.runDateTime).split())
                    labels.append(f"{productName} [{kind}] — action {index}: {actionName} — {dateTime}")

                positions = pglDialogs.selectItems(labels, title=f"Select one product — {selectionLabel}")
                if positions is None or len(positions) == 0: return None
                if len(positions) != 1:
                    pglMessages.warning("Select exactly one product.", level=1)
                    return None

                selected = matches[positions[0]][2]

            # Exact-ID resolution retains ordinary provenance checks and owner binding.
            return pglProductSelector(productID=selected["productID"])._resolve(self)

        except Exception as error:
            pglMessages.warning(f"Derived product was not selected: {error}")
            return None

    # ==============================================================
    def _getProductFromAction(self, name, actionNum):
        """Return the committed product named (or of kind) name from one history entry.

        Raises ValueError with what that entry made when nothing matches.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("actionNum selects within one history entry; also supply the product name, e.g. getProduct('motion', actionNum=3).")
        if type(actionNum) is not int:
            raise TypeError("actionNum must be an integer history index.")
        count = len(self.actionHistory)
        if not -count <= actionNum < count:
            raise ValueError(f"actionNum {actionNum} is outside this object's history (0-{count - 1}).")
        if actionNum < 0: actionNum += count

        entry = self.actionHistory[actionNum]
        if entry.actionStatus != pglActionStatus.SUCCESS:
            raise ValueError(f"History entry {actionNum} ({entry.actionName}) did not succeed, so it has no usable products.")
        records = [record for record in entry.actionProducts if record.get("recordStatus") == "committed"]

        # A name takes precedence over a kind, as in getProduct(name).
        matches = [record for record in records if record.get("name") == name] or [record for record in records if record.get("kind") == name]
        if len(matches) != 1:
            made = ", ".join(f"{record.get('name')} [{record.get('kind')}]" for record in records) or "no committed products"
            problem = "no product" if not matches else f"{len(matches)} products"
            raise ValueError(f"History entry {actionNum} ({entry.actionName}) made {problem} named or of kind {name!r}. It made: {made}.")
        return pglProductSelector(productID=matches[0]["productID"])._resolve(self)

    def getPipeline(self, name=None, *, compatibility="loose", skipMissingActions=False):
        """History and products: Extract an independent recipe from this object's recorded history.

        Does not edit history, load checkpoints, or execute actions.
        Extraction does not establish a default replay input.
        """
        return pglPipeline.fromHistory(self, name=name, compatibility=compatibility, skipMissingActions=skipMissingActions)
    
    ################################################################
    # Shared history/product presentation
    ################################################################
    @staticmethod
    def _productDisplayText(value, limit=120):
        """Keep metadata on one display line without printing large values."""
        text = " ".join(str(value).split())
        return text if len(text) <= limit else text[:limit - 3] + "..."

    @staticmethod
    def _historyLogRecords(entry, logs=None):
        """Yield recorded log references without opening their files: those in history (entry.actionLogs), or logs (all of
        them, see pglActionHistory._executionRecords). Logs of external commands moved to an attached file are not in history."""
        for invocationID, streams in (entry.actionLogs if logs is None else logs).items():
            for stream in ("stdout", "stderr"):
                record = streams.get(stream)
                if isinstance(record, dict): yield invocationID, stream, record

    def _printSettingsSummary(self, settings, *, indent="    ", emptyText="(No configuration parameters)"):
        """Print bounded configuration summaries without expanding huge records.

        Shared by history() and pglPipeline.print(). Named record lists show
        counts and a few names, not their nested source metadata. Other values
        use depth-limited representations. Settings remain unchanged.
        """
        from itertools import islice
        from reprlib import Repr

        formatter = Repr()
        formatter.maxlevel = 2
        formatter.maxlist = 4
        formatter.maxtuple = 4
        formatter.maxdict = 3
        formatter.maxset = 4
        formatter.maxfrozenset = 4
        formatter.maxstring = 100
        formatter.maxother = 100
        formatter.maxlong = 40

        if not settings:
            pglMessages.print(f"{indent}{emptyText}")
            return

        for name, value in sorted(settings.items()):
            if isinstance(value, (list, tuple)) and value and all(isinstance(item, dict) for item in value):
                # Scan selectors carry complete source snapshots for replay.
                # Print only their readable labels, never those snapshots.
                labels = []
                for item in value[:3]:
                    label = item.get("name") or item.get("label")
                    labels.append(self._productDisplayText(label, 70) if isinstance(label, str) else "(unnamed record)")

                valueText = f"{len(value)} record(s); names=" + ", ".join(labels)
                if len(value) > 3: valueText += f", +{len(value) - 3} more"

            elif isinstance(value, dict):
                # A shallow key inventory avoids exposing large nested
                # records merely to explain what a setting contains.
                keys = [self._productDisplayText(key, 40) for key in islice(value, 4)]
                valueText = f"{len(value)} field(s); keys=" + ", ".join(keys) if value else "{}"
                if len(value) > 4: valueText += f", +{len(value) - 4} more"

            elif (
                isinstance(value, (list, tuple)) and len(value) > 4
                and all(item is None or type(item) in (int, float, bool, str) for item in value)
                and len(repr(value)) <= 160
            ):
                # Short lists of plain values, such as scan indices, in full.
                valueText = repr(value)

            else:
                valueText = formatter.repr(value)
                if isinstance(value, (list, tuple, set, frozenset)) and len(value) > 4:
                    valueText = f"{len(value)} items; {valueText}"

            # Keep every setting on one bounded line, including strings.
            pglMessages.print(f"{indent}{name} = {self._productDisplayText(valueText, 240)}")

    # +++++++++++++++++++++++++ _historyActionLine ++++++++++++++++++++++++++
    def _historyActionLine(self, index, entry):
        """Use exactly the same execution line in history and product views."""
        tally = entry._logTally()
        total = sum(counts["count"] for counts in tally.values())
        archivedCount = sum(counts["archived"] for counts in tally.values())
        unavailableCount = total - archivedCount
        suffix = f" | {archivedCount} archived log(s)" if total else ""
        if unavailableCount: suffix += f", {unavailableCount} unavailable"
        catalog = entry.actionSettings.get("pipelineCatalog")
        if entry.actionSettings.get("pipelineExecutionVersion") == 2 and isinstance(catalog, dict):
            suffix += f" | catalog [{catalog['pipelineID']}] {catalog['name']}"
            if catalog["recipeHash"] != catalog["executedRecipeHash"]: suffix += " (edited before run)"
        return f"{index}: {entry.toString()}{suffix}"

    def _productSummaryRows(self, entry, *, verbose=False):
        """Summarize products with human-readable information first.

        Normal output:
            Names, backend, operation, descriptive scalar metadata, and
            explicitly recorded scientific counts.

        verbose=True:
            Append record-status counts, artifact-role counts, and remaining
            metadata. Large metadata values are bounded for display.

        Uncommitted/unspecified outcomes and unavailable logs remain visible
        regardless of verbosity.

        Counts describe recorded products and artifact references, not
        inferred numbers of scientific arrays. No payloads are accessed.
        """
        from collections import Counter

        if type(verbose) is not bool:
            raise TypeError("verbose must be Boolean.")

        groups = {}
        for product in entry.actionProducts:
            kind = self._productDisplayText(product.get("kind") or "unspecified")
            groups.setdefault(kind, []).append(product)

        # Deliberately prioritize meaningful fields rather than printing
        # arbitrary metadata keys in alphabetical order.
        usefulKeys = (
            "backend", "operation", "description", "summary",
            "nScans", "nRuns", "nVolumes", "nMatrices", "nTransforms",
            "units", "coordinateSystem",
        )
        rows = []

        def summarizeValues(values, *, limit=90):
            """Show distinct recorded values without expanding large collections."""
            texts = list(dict.fromkeys(self._productDisplayText(value, limit) for value in values))
            text = ", ".join(texts[:3])
            if len(texts) > 3: text += f", +{len(texts) - 3} more"
            return text

        for kind, products in groups.items():
            names = [product.get("name") or "(unnamed)" for product in products]
            details = [f"names={summarizeValues(names, limit=50)}"]
            metadataRecords = [product.get("metadata", {}) for product in products]
            displayedKeys = set()

            for key in usefulKeys:
                values = [metadata[key] for metadata in metadataRecords if key in metadata and metadata[key] is not None]
                if not values: continue

                # Ordinary output stays compact and avoids expanding nested
                # records, arrays, identities, and other machine metadata.
                if not all(type(value) in (str, bool, int, float) for value in values): continue

                valueText = summarizeValues(values)
                if len(values) != len(products): valueText += f" ({len(values)}/{len(products)} records)"
                details.append(f"{key}={valueText}")
                displayedKeys.add(key)

            statuses = Counter(product.get("recordStatus") or "unspecified" for product in products)

            # Never conceal unsuccessful or incompletely recorded outcomes.
            exceptionalStatuses = {status: count for status, count in statuses.items() if status != "committed"}
            if exceptionalStatuses:
                details.append("status: " + ", ".join(f"{self._productDisplayText(status)}={count}" for status, count in exceptionalStatuses.items()))

            if entry.actionStatus != pglActionStatus.SUCCESS and statuses.get("committed"):
                details.append("WARNING: committed records belong to a non-successful action")

            if verbose:
                details.append("records: " + ", ".join(f"{self._productDisplayText(status)}={count}" for status, count in statuses.items()))

                # Count files by type rather than naming every file.
                from pathlib import Path
                fileTypes = Counter(Path(role).suffix.lstrip(".").lower() or "other" for product in products for role in product.get("artifacts", {}))
                if fileTypes:
                    typeText = ", ".join(f"{count} {suffix}" for suffix, count in fileTypes.most_common())
                    details.append(f"files: {typeText}" if set(fileTypes) - {"other"} else f"files: {sum(fileTypes.values())}")

                # Remaining metadata belongs at the end, and only in the
                # explicitly requested technical view. Nested records show
                # their size; history(index, verbose=True) has the rest.
                remainingKeys = set().union(*(set(metadata) for metadata in metadataRecords)) - displayedKeys
                for key in sorted(remainingKeys):
                    if key.startswith("_"): continue
                    values = [metadata[key] for metadata in metadataRecords if key in metadata]
                    values = [f"{len(value)} items" if isinstance(value, (list, tuple, dict)) else value for value in values]
                    details.append(f"{self._productDisplayText(key, 40)}={summarizeValues(values)}")

            rows.append((kind, len(products), "; ".join(details)))

        tally = entry._logTally()
        total = sum(counts["count"] for counts in tally.values())
        if total:
            archivedCount = sum(counts["archived"] for counts in tally.values())
            unavailableCount = total - archivedCount

            details = [", ".join(f"{stream}={counts['count']}" for stream, counts in tally.items())]
            if unavailableCount: details.append(f"unavailable={unavailableCount}")
            if verbose: details.append(f"archived={archivedCount}")

            rows.append(("logs", total, "; ".join(details)))

        return rows

    def _productSummaryWidths(self):
        """Calculate shared column widths across this object's entire history."""
        rows = [row for entry in self.actionHistory for row in self._productSummaryRows(entry)]
        kindWidth = max([len("Kind"), *(len(kind) for kind, _, _ in rows)])
        countWidth = max([1, *(len(str(count)) for _, count, _ in rows)])
        return kindWidth, countWidth

    def _printProductRows(self, entry, *, widths, details=False, verbose=False):
        """Print readable recorded products without opening scientific payloads.

        Exact-ID retrieval commands preserve historical product selection.
        UUIDs remain available for identity, not as primary artifact labels.
        """
        import mimetypes
        from pathlib import Path

        if type(verbose) is not bool or type(details) is not bool:
            raise TypeError("verbose and details must be Boolean.")

        kindWidth, countWidth = widths
        rows = self._productSummaryRows(entry, verbose=verbose)
        for kind, count, description in rows:
            pglMessages.print(f"    {kind:<{kindWidth}}  {count:>{countWidth}}  {description}")

        if not details:
            if rows:
                indices = [index for index, candidate in enumerate(self.actionHistory) if candidate is entry]
                if len(indices) == 1: pglMessages.print(f"    Inspect/get: session.printDataProducts({indices[0]})")
            return

        derivedFiles = getattr(self, "derivedFiles", {})
        imageExtensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        imageTypes = {"image/png", "image/jpeg", "image/tiff", "image/bmp"}

        for product in entry.actionProducts:
            name = self._productDisplayText(product.get("name") or "(unnamed)")
            kind = self._productDisplayText(product.get("kind") or "unspecified")
            status = self._productDisplayText(product.get("recordStatus") or "unspecified")
            identifier = product.get("productID")
            committed = entry.actionStatus == pglActionStatus.SUCCESS and product.get("recordStatus") == "committed"
            canSelect = committed and isinstance(identifier, str) and bool(identifier.strip())
            metadata = product.get("metadata", {})

            pglMessages.print(f"        {name} [{kind}] | {status}")
            if canSelect:
                pglMessages.print(f"            Get: product = {self._productGetCommand(product)}")
                pglMessages.print("            Display: product.display()")
            else:
                pglMessages.print("            Get: unavailable — no committed selectable record")

            labels = {
                item["role"]: item["relativePath"]
                for item in metadata.get("supportArtifacts", [])
                if isinstance(item, dict) and "role" in item and "relativePath" in item
            }

            for role, artifact in product.get("artifacts", {}).items():
                attachmentName = artifact.get("attachmentName") or ""
                attachment = derivedFiles.get(attachmentName) or {}
                label = labels.get(role, role)
                recordedType = artifact.get("mediaType") or attachment.get("mediaType")
                inferredType = mimetypes.guess_type(str(label))[0]
                typeText = recordedType or (f"{inferredType} (inferred)" if inferredType else "type not recorded")
                size = artifact.get("size_bytes")
                sizeText = f"{size:,} bytes" if type(size) is int else "size not recorded"
                pglMessages.print(f"            {self._productDisplayText(label)} | {typeText} | {sizeText}")

                if canSelect:
                    pglMessages.print(f"                File: product.getFile(role={role!r})")
                    mediaType = str(recordedType or "").split(";", 1)[0].strip().lower()
                    extension = Path(str(label)).suffix.lower() or Path(attachmentName).suffix.lower()
                    if mediaType in imageTypes or (mediaType in ("", "application/octet-stream") and extension in imageExtensions):
                        pglMessages.print(f"                Show: product.displayArtifacts(role={role!r})")

                if verbose:
                    pglMessages.print(f"                Role: {role}")
                    pglMessages.print(f"                Attachment: {self._productDisplayText(attachmentName)}")

            # MRI-owned analysis matrices and declared replacement matrices.
            matrices = metadata.get("matrices", [])
            replacements = metadata.get("imageReplacements", {})
            if isinstance(replacements, dict): matrices = [*matrices, *replacements.get("stages", [])]

            mri = getattr(self, "mri", None)
            mriMatrices = getattr(mri, "dataMatrices", {})
            sessionMatrices = getattr(self, "dataMatrices", {})
            for declaration in matrices:
                if not isinstance(declaration, dict) or not declaration.get("matrixName"): continue
                matrixName = declaration["matrixName"]
                shape = declaration.get("shape")
                dimensions = declaration.get("dimensions")
                dtype = declaration.get("dtype")
                retained = matrixName in mriMatrices or matrixName in sessionMatrices
                description = []
                if shape is not None: description.append(f"shape={tuple(shape)}")
                if dimensions is not None: description.append(f"dimensions={tuple(dimensions)}")
                if dtype is not None: description.append(f"dtype={dtype}")
                description.append("attached" if retained else "not attached here")
                pglMessages.print(f"            {self._productDisplayText(matrixName)} | matrix | {'; '.join(description)}")
                if retained:
                    container = "session.mri.dataMatrices" if matrixName in mriMatrices else "session.dataMatrices"
                    pglMessages.print(f"                Matrix: {container}[{matrixName!r}]")
                if verbose: pglMessages.print(f"                UUID: {declaration.get('matrixUUID', '(not recorded)')}")

        # Log records retain their execution/invocation identities independently.
        # Those of external commands may be in an attached file (actionInvocationFile): read with them.
        for invocationID, stream, record in self._historyLogRecords(entry, entry._executionRecords(self)[1]):
            attachmentName = record.get("attachmentName")
            status = self._productDisplayText(record.get("archiveStatus") or "unspecified")
            label = record.get("displayName") or attachmentName or f"{entry.actionName}_{stream}.log"
            pglMessages.print(f"        {self._productDisplayText(label)} | text/plain | {status}")
            if record.get("archiveStatus") == "archived" and isinstance(attachmentName, str) and attachmentName:
                pglMessages.print(f"            File: session.getDerivedFile({attachmentName!r})")
            if verbose: pglMessages.print(f"            Invocation: {self._productDisplayText(invocationID)}")

    def _printRecordedProducts(self, actionIndex=None, *, details=False):
        """Print only producing executions, retaining original history indices."""
        if actionIndex is not None:
            if type(actionIndex) is not int: raise TypeError("actionIndex must be an integer or None.")
            if not 0 <= actionIndex < len(self.actionHistory): raise ValueError("actionIndex is outside this object's history.")

        pglMessages.printHeader("data products" if details else "products")
        pglMessages.print("Recorded outputs: product counts are records; artifact counts are file references.")

        if self._failedActionIDs:
            pglMessages.warning("This working object contains failed action attempts; uncommitted outputs are not usable committed products.", level=2)

        widths = self._productSummaryWidths()
        entries = enumerate(self.actionHistory) if actionIndex is None else [(actionIndex, self.actionHistory[actionIndex])]
        printed = False

        for index, entry in entries:
            if not self._productSummaryRows(entry): continue
            if printed: pglMessages.print()
            pglMessages.print(self._historyActionLine(index, entry))
            self._printProductRows(entry, widths=widths, details=details)
            printed = True

        if not printed:
            pglMessages.print("(No recorded products or command logs)")

    def printProducts(self, actionIndex=None):
        """History and products: Print producing actions with one aligned summary per product kind.

        Uses the same action lines and indices as history().
        Includes recorded command logs and explicitly labels product outcomes.

        Historical versions remain visible. This is not a current-attachment
        inventory, and missing provenance is never inferred from filenames.
        Reads history metadata only; does not retrieve or verify payload bytes.

        Example:
            session.printProducts()
            session.printProducts(5)
        """
        self._printRecordedProducts(actionIndex, details=False)

    def printDataProducts(self, actionIndex=None):
        """History and products: Print product summaries plus individual names, IDs, and artifact roles.

        Optionally select one zero-based history index.
        Includes recorded log attachment names without opening their files.
        Products and attachments without recorded history are not inferred.

        Example:
            session.printDataProducts()
        """
        self._printRecordedProducts(actionIndex, details=True)
    
################################################################
# Portable scientific-product selector
################################################################
class pglProductSelector(pglSerialize):
    """Explicit, portable dependency on a named or pinned product.

    Name selection:
        Resolves the named committed product in the execution's input object.

    Pinned selection:
        Resolves an exact product UUID. Useful for deliberate reuse, but that
        UUID must exist in the input supplied during replay.

    kind:
        Optional expected semantic product type.

    Construction does not search history or access payloads.
    A missing product is diagnosed only when explicitly resolved.

    Examples:
        pglProductSelector("motion", kind="rigidMotion")
        pglProductSelector(productID=identifier, kind="rigidMotion")
    """

    def __init__(self, name=None, *, productID=None, kind=None):
        self.productName = name
        self.productID = productID
        self.kind = kind
        self._validate()

    def _validate(self):
        """Require one explicit selection mode and portable string values."""
        if (self.productName is None) == (self.productID is None):
            raise ValueError("Supply exactly one product name or productID.")

        for field, value in (
            ("productName", self.productName),
            ("productID", self.productID),
            ("kind", self.kind),
        ):
            if value is None: continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a nonblank string or None.")
            if any(character in value for character in ("\x00", "\n", "\r")):
                raise ValueError(f"{field} must not contain NUL or newlines.")

    def toJSONdict(self, type="all"):
        """Serialize intent, never resolved runtime objects."""
        self._validate()
        return {
            "schemaVersion": 1,
            "productName": self.productName,
            "productID": self.productID,
            "kind": self.kind,
        }

    @classmethod
    def fromJSONdict(cls, data, type="all", filename=None):
        """Restore selection intent without accessing scientific products."""
        import builtins

        expected = {"schemaVersion", "productName", "productID", "kind"}
        if not isinstance(data, dict) or set(data) != expected:
            raise ValueError("Invalid product-selector fields.")

        # The serializer's type argument shadows Python's built-in type().
        # Require an actual integer, not Boolean True.
        if builtins.type(data["schemaVersion"]) is not int or data["schemaVersion"] != 1:
            raise ValueError("Unsupported product-selector version.")

        return cls(
            data["productName"],
            productID=data["productID"],
            kind=data["kind"],
        )

    # ================================================================
    def print(self):
        """Print the product it selects (by name or pinned productID, and the kind expected), then how to use it."""
        selection = f"the product named {self.productName!r}" if self.productName is not None else f"product {self.productID} (pinned)"
        pglMessages.print(f"pglProductSelector: {selection}" + (f" of kind {self.kind!r}" if self.kind else ""))
        pglHelp.printCommands([("selector.resolve(session)", "The product it selects (pglDerivedProduct), recorded as an input when an action runs"),
                               ("session.getProduct(name)", "The same product, for looking at it (records nothing)")], more="pglProductSelector")

    def resolve(self, owner):
        """Resolve a product and record its consuming owner's saved source.

        Reads product/history metadata only, not payload files.

        Inside an action:
            Records the selector, exact product record, and optional
            database-qualified checkpoint of the supplied session owner.
            Failures raise internally so scientific execution stops.

        Outside an action:
            Returns the product for inspection without recording consumption.
            Ordinary failures warn and return None.

        The owner checkpoint identifies the saved source beneath its working
        state. It does not establish that this product was saved there.
        Unbound owners have no checkpoint reference; defaults are never used
        to infer their database.

        Original product metadata and historical producer references remain
        unchanged. No producer is automatically run or payload regenerated.
        """
        from .pglExternalTools import getExecutionRecorder

        recorder = getExecutionRecorder()

        try:
            product = self._resolve(owner)

            if recorder is not None and recorder.actionID is not None:
                from .pglDatabase import pglDatabase
                from .pglSession import pglSession

                checkpoint = (
                    pglDatabase._getBoundCheckpointReference(owner)
                    if isinstance(owner, pglSession) else None
                )
                recorder.recordProductInput(
                    self.toJSONdict(),
                    product.record,
                    checkpoint=checkpoint,
                )

            return product

        except Exception as error:
            if recorder is not None and recorder.actionID is not None:
                raise

            pglMessages.warning(f"Product dependency could not be resolved: {error}")
            return None

    def _resolve(self, owner):
        """Resolve committed metadata by exact ID or explicit named version.

        Named versions must form one complete, unbranched supersession chain.
        No timestamp, history-order, or newest-product heuristic is used.

        Pinned IDs continue to resolve historical versions unchanged.
        """
        self._validate()
        if not isinstance(owner, pglActionable):
            raise TypeError("Product resolution requires an object carrying PGL history.")

        matches = []

        for entry in owner.actionHistory:
            if entry.actionStatus != pglActionStatus.SUCCESS: continue

            for record in entry.actionProducts:
                if record.get("recordStatus") != "committed": continue

                selected = (
                    record.get("name") == self.productName
                    if self.productName is not None else
                    record.get("productID") == self.productID
                )
                if not selected: continue

                if record.get("producerActionID") != entry.actionID:
                    raise ValueError("Product producer link disagrees with its history entry.")

                matches.append(record)

        label = self.productName if self.productName is not None else self.productID

        if not matches:
            raise ValueError(
                f"Required product {label!r} is unavailable. Run its producing "
                "action first or explicitly select a different input."
            )

        if self.productID is not None:
            # Pinned selection never follows a supersession link.
            if len(matches) != 1:
                raise ValueError(f"Product ID {label!r} occurs more than once in history.")
            record = matches[0]

        else:
            recordsByID = {}
            for candidate in matches:
                identifier = candidate.get("productID")
                if not isinstance(identifier, str) or not identifier.strip():
                    raise ValueError(f"Product {label!r} has an invalid product ID.")
                if identifier in recordsByID:
                    raise ValueError(f"Product ID {identifier!r} occurs more than once in history.")
                recordsByID[identifier] = candidate

            predecessors = {}
            successors = {}

            for identifier, candidate in recordsByID.items():
                revision = candidate.get("metadata", {}).get("_productRevision")
                if revision is None: continue

                if (
                    not isinstance(revision, dict)
                    or set(revision) != {"schemaVersion", "supersedesProductID"}
                    or type(revision["schemaVersion"]) is not int
                    or revision["schemaVersion"] != 1
                ):
                    raise ValueError(f"Product {identifier!r} has invalid revision metadata.")

                previousID = revision["supersedesProductID"]
                if not isinstance(previousID, str) or not previousID.strip():
                    raise ValueError("A superseded product ID must be a nonblank string.")
                if previousID == identifier:
                    raise ValueError("A product cannot supersede itself.")
                if previousID not in recordsByID:
                    raise ValueError(
                        f"Product {identifier!r} supersedes an unavailable committed "
                        f"version of {label!r}: {previousID!r}."
                    )

                previous = recordsByID[previousID]
                if candidate.get("kind") != previous.get("kind"):
                    raise ValueError("Product versions must retain the same semantic kind.")
                if previousID not in candidate.get("inputProductIDs", []):
                    raise ValueError("A superseded version must be recorded as an input product.")
                if previousID in successors:
                    raise ValueError(
                        f"Product {label!r} has competing replacement versions. "
                        "Select an explicit productID."
                    )

                predecessors[identifier] = previousID
                successors[previousID] = identifier

            # A current version is one that no other committed version replaces.
            currentIDs = set(recordsByID) - set(successors)
            if len(currentIDs) != 1:
                identities = ", ".join(recordsByID)
                raise ValueError(
                    f"Product {label!r} is ambiguous or has a cyclic version chain. "
                    f"Select an explicit productID: {identities}"
                )

            currentID = next(iter(currentIDs))
            visited = set()
            identifier = currentID

            while identifier is not None:
                if identifier in visited:
                    raise ValueError(f"Product {label!r} has a cyclic version chain.")
                visited.add(identifier)
                identifier = predecessors.get(identifier)

            # Reject unrelated duplicate names and disconnected version cycles.
            if visited != set(recordsByID):
                raise ValueError(
                    f"Product {label!r} contains unrelated or disconnected versions. "
                    "Select an explicit productID."
                )

            record = recordsByID[currentID]

        # Kind is validation, never a hidden tiebreaker between duplicate names.
        if self.kind is not None and record.get("kind") != self.kind:
            raise ValueError(
                f"Product {label!r} has kind {record.get('kind')!r}; "
                f"expected {self.kind!r}."
            )

        return pglDerivedProduct(record, owner=owner)

    def __repr__(self):
        selection = f"name={self.productName!r}" if self.productName is not None else f"productID={self.productID!r}"
        return f"pglProductSelector({selection}, kind={self.kind!r})"


################################################################
# Recorded derived-product view
################################################################
class pglDerivedProduct:
    """Independent product metadata with a weak runtime owner reference.

    Persisted provenance remains in the owning object's action history.
    This view does not serialize its owner or keep the session alive.

    The view remains pinned to its original product ID and record, not
    whichever product later happens to have the same logical name.

    A remembered sessionID is only a candidate checkpoint for reloading.
    It does not establish that unsaved working products exist there.

    Payload access remains through session.getDerivedFile(), including its
    integrity checks and deferred storage retrieval.
    """
    # Runtime display adapters are not part of serialized product metadata.
    _displayAdapters = {}
    
    def __init__(self, record, *, owner=None):
        self._record = deepcopy(record)
        self._ownerReference = None
        self._lastSessionID = None
        if owner is not None: self._bindOwner(owner)

    @property
    def productID(self): return self._record["productID"]

    @property
    def name(self): return self._record["name"]

    @property
    def kind(self): return self._record["kind"]

    @property
    def producerActionID(self): return self._record["producerActionID"]

    @property
    def metadata(self): return deepcopy(self._record["metadata"])

    @property
    def artifacts(self): return deepcopy(self._record["artifacts"])

    @property
    def record(self): return deepcopy(self._record)

    ################################################################
    # Bind runtime access without retaining the owning session
    ################################################################
    def _bindOwner(self, owner):
        """Bind a weak reference and refresh the last-known checkpoint ID."""
        import weakref

        if not isinstance(owner, pglActionable):
            raise TypeError("Product owner must carry PGL action history.")

        self._ownerReference = weakref.ref(owner)
        self._rememberCheckpoint(owner)

    def _rememberCheckpoint(self, owner):
        """Remember runtime checkpoint identity without claiming membership."""
        identifier = getattr(owner, "sessionID", None)
        if type(identifier) is int and 0 <= identifier <= 9223372036854775807:
            self._lastSessionID = identifier

    @property
    def lastKnownSessionID(self):
        """Return the last observed checkpoint ID, not verified product storage.

        Refreshes from a live owner. If that owner was saved and released
        without this view being accessed again, the remembered ID may be older.
        """
        owner = self._ownerReference() if self._ownerReference is not None else None
        if owner is not None: self._rememberCheckpoint(owner)
        return self._lastSessionID

    ################################################################
    # Resolve runtime ownership
    ################################################################
    def _requireOwner(self, owner=None):
        """Return an explicit or live owner, without automatically loading one."""
        if owner is None and self._ownerReference is not None:
            owner = self._ownerReference()

        if owner is not None:
            if not isinstance(owner, pglActionable):
                raise TypeError("Product owner must carry PGL action history.")
            self._rememberCheckpoint(owner)
            return owner

        if self._lastSessionID is None:
            raise RuntimeError(
                "The owning session is no longer available or was not bound. "
                "No checkpoint ID is known. Retrieve this product from a live "
                "session; unsaved results cannot be restored from the database."
            )

        raise RuntimeError(
            "The owning session is no longer available. "
            f"Its last known checkpoint was session {self._lastSessionID}.\n"
            "To explicitly reload and verify this product, use:\n"
            "    session = product.reloadSession()\n"
            "Or load the checkpoint directly with:\n"
            f"    session = pglDatabase.loadSession({self._lastSessionID})\n"
            "The product may be absent if it was created after that checkpoint."
        )

    ################################################################
    # Verify the exact product/producer relationship
    ################################################################
    def _findProducingAction(self, owner):
        """Resolve provenance by execution and product identity, never by name."""
        matches = [
            entry for entry in owner.actionHistory
            if entry.actionID == self.producerActionID
        ]
        if len(matches) != 1:
            raise ValueError("Producing execution is missing or ambiguous in this object's history.")

        entry = matches[0]
        records = [
            record for record in entry.actionProducts
            if record.get("productID") == self.productID
        ]
        if len(records) != 1 or records[0] != self._record:
            raise ValueError("Product metadata does not match the producing execution's record.")

        return entry

    ################################################################
    # Find the recorded producing execution
    ################################################################
    def getProducingAction(self, owner=None):
        """Return the producing history entry using the bound owner by default.

        An explicit owner remains supported for compatibility.
        Does not reconstruct an action or execute scientific code.

        Missing ownership or inconsistent provenance warns and returns None.
        """
        try:
            owner = self._requireOwner(owner)
            return self._findProducingAction(owner)

        except Exception as error:
            pglMessages.warning(f"Product producer could not be resolved: {error}")
            return None

    ################################################################
    # Resolve a declared payload through its existing attachment
    ################################################################
    def getFile(self, session=None, role=None, *, cacheDirectory=None, progress=None):
        """Return a verified local artifact path using the bound session.

        Preferred:
            product.getFile("matrices")
            product.getFile(role="matrices")

        Existing explicit-session calls remain supported:
            product.getFile(session, "matrices")

        Accepts a role, a recorded relative path, or a zero-based index
        from listArtifacts(). Checks producer correspondence and attachment identity before
        delegating byte verification/retrieval to getDerivedFile().

        Never reloads a session, regenerates a payload, or substitutes another
        product automatically. Ordinary failures warn and return None.

        progress: optional callable(fraction, description), e.g. a pglProgress,
        told how much of the file has arrived while it downloads.
        """
        from numbers import Integral

        try:
            # Preserve the previous (session, role) interface while allowing
            # the normal single-argument call to specify only the artifact role.
            if isinstance(session, (str, Integral)) and role is None:
                role, session = session, None
            return self._getFile(self._artifactRole(role), session, cacheDirectory=cacheDirectory, progress=progress)

        except Exception as error:
            pglMessages.warning(f"Product file could not be resolved: {error}")
            return None

    # ================================================================
    def listArtifacts(self):
        """Return file roles in zero-based selection order without opening files."""
        return sorted(self._record["artifacts"])

    ################################################################
    # Describe a product readably, from what was saved
    ################################################################
    # what each kind of product holds, for its label when it records none (metadata["label"])
    IMAGE_TYPES = {"image/png", "image/jpeg", "image/tiff", "image/bmp"}
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    # ================================================================
    @property
    def label(self):
        """Its readable title, as its action recorded it (its outputLabel, e.g. "Brain mask"), else its name: see describeRecord."""
        return self.describeRecord(self._record)["label"]

    # ================================================================
    @classmethod
    def _isImage(cls, role, artifact, attachment=None, label=None):
        """Whether an artifact is a raster image display() can show: by its recorded media type, else its file name."""
        mediaType = str(artifact.get("mediaType") or (attachment or {}).get("mediaType") or "").split(";", 1)[0].strip().lower()
        extension = Path(label or role).suffix.lower() or Path(artifact.get("attachmentName", "")).suffix.lower()
        return mediaType in cls.IMAGE_TYPES or (mediaType in ("", "application/octet-stream") and extension in cls.IMAGE_EXTENSIONS)

    # ================================================================
    @classmethod
    def _isMovie(cls, role, artifact, attachment=None):
        """Whether an artifact is a movie (an MP4, e.g. a stimulus movie's): by its recorded media type, else its file name."""
        mediaType = str(artifact.get("mediaType") or (attachment or {}).get("mediaType") or "").split(";", 1)[0].strip().lower()
        extension = Path(role).suffix.lower() or Path(artifact.get("attachmentName", "")).suffix.lower()
        return mediaType.startswith("video/") or (mediaType in ("", "application/octet-stream") and extension in (".mp4", ".m4v", ".mov"))

    # ================================================================
    @classmethod
    def describeRecord(cls, record, attachments=None):
        """A product's description from its saved record (also for products saved before labels were recorded), for listings
        such as the database viewer's. Returns a dict:
            label: its title as the producing action recorded it (its outputLabel, e.g. "Brain mask"), else its name
            contents: short parts for one line, e.g. ["12 scans", "13 figures"]
            facts: [(label, value)]: what it is and what was recorded about it, most useful first
            images: [(role, title)]: its saved raster images, which display(role) shows one at a time
            movies: [(role, title)]: its saved movies (e.g. a stimulus movie of each run), which the database viewer plays
            files: its other file roles; matrices: its matrix roles
        attachments: the owner's derivedFiles, for media types the record lacks (optional). Reads metadata only."""
        metadata, artifacts = record.get("metadata") or {}, record.get("artifacts") or {}
        kind, name = record.get("kind") or "unspecified", record.get("name") or "(unnamed)"
        def plural(count, word): return f"{count} {word}{'' if count == 1 else 's'}"
        def number(key): return metadata.get(key) if type(metadata.get(key)) is int else None
        scans = [item for item in metadata.get("scans", []) if isinstance(item, dict)] if isinstance(metadata.get("scans"), list) else []
        # an image product's scans: one replacement image each
        stages = [item for item in (metadata.get("imageReplacements") or {}).get("stages", []) if isinstance(item, dict)] if isinstance(metadata.get("imageReplacements"), dict) else []
        nScans = len(scans) or len(stages) or number("nScans")

        # its images, titled by the scans they show where recorded (e.g. a brain mask's figure of each scan)
        paths = {item["role"]: item["relativePath"] for item in metadata.get("supportArtifacts", []) if isinstance(item, dict) and "role" in item and "relativePath" in item}
        titles = {}
        for item in scans + ([metadata["maskSource"]] if isinstance(metadata.get("maskSource"), dict) else []):
            if isinstance(item.get("figureRole"), str):
                scanName = str(item.get("name") or "").split(": ")[0]
                titles[item["figureRole"]] = (f"Scan {item['scanIndex']}" if "scanIndex" in item else "Scan") + (f": {scanName}" if scanName else "") + (" (mask source)" if item is metadata.get("maskSource") else "")
        # its movies (e.g. a stimulus movie's of each run, titled by the run)
        for item in metadata.get("runs", []) if isinstance(metadata.get("runs"), list) else []:
            if isinstance(item, dict) and isinstance(item.get("movieRole"), str):
                titles[item["movieRole"]] = (f"Run {item['runIndex']}" if "runIndex" in item else "Movie") + (f": {item['name']}" if item.get("name") and item.get("name") != f"Run {item.get('runIndex')}" else "")
        images, movies, files = [], [], []
        for role in sorted(artifacts):
            artifact = artifacts[role] if isinstance(artifacts[role], dict) else {}
            attachment = (attachments or {}).get(artifact.get("attachmentName")) if attachments else None
            if cls._isImage(role, artifact, attachment, paths.get(role)): images.append((role, titles.get(role) or Path(paths.get(role, role)).name))
            elif cls._isMovie(role, artifact, attachment): movies.append((role, titles.get(role) or Path(role).name))
            else: files.append(role)
        matrices = sorted(item["role"] for item in metadata.get("matrices", []) if isinstance(item, dict) and "role" in item)

        # its title: as its action recorded it (pglAction.registerProduct: the action's outputLabel), else its name
        label = record["label"].strip() if isinstance(record.get("label"), str) and record["label"].strip() else name

        # one line of what it holds, from what was saved with it
        contents = []
        if isinstance(metadata.get("method"), str) and metadata["method"].strip(): contents.append(metadata["method"])
        if kind == "volumeDiscard" and number("nVolumes"): contents.append(f"first {plural(metadata['nVolumes'], 'volume')}")
        if kind == "notebook":
            if number("nSections"): contents.append(plural(metadata["nSections"], "section"))
            if number("nFigures"): contents.append(plural(metadata["nFigures"], "figure"))
        else:
            if nScans: contents.append(plural(nScans, "scan"))
            elif isinstance(metadata.get("volumeDiscards"), list) and metadata["volumeDiscards"]: contents.append(plural(len(metadata["volumeDiscards"]), "run"))
            elif number("nRuns"): contents.append(plural(metadata["nRuns"], "run"))
            if number("nConditions"): contents.append(plural(metadata["nConditions"], "condition"))
            if images: contents.append(plural(len(images), "figure"))
            if movies: contents.append(plural(len(movies), "movie"))
            if files: contents.append(plural(len(files), "file"))
            if matrices: contents.append(plural(len(matrices), "matrix") if len(matrices) == 1 else f"{len(matrices)} matrices")
        status = record.get("recordStatus") or "unspecified"
        if status != "committed": contents.append(status.replace("_", " "))
        # extracted movie frames (pglActions.extractMovieFrames): its matrix of frames is shown like a movie, frame by frame
        if kind == "movieFrames" and "frames" in matrices: movies.append(("frames", "Frames shown, by trial"))

        # what it is, then what was recorded about it
        facts = [("Name", f"{name} (session.getProduct({name!r}))"), ("Kind", kind)]
        if isinstance(metadata.get("description"), str): facts.append(("Description", metadata["description"]))
        for key, title in (("operation", "Operation"), ("backend", "Done with"), ("tool", "Tool"), ("method", "Method"), ("dilate", "Dilated by (voxels)"), ("nVolumes", "Volumes removed"),
                           ("nRuns", "Runs"), ("nConditions", "Conditions"), ("nTrials", "Trials"), ("filename", "File"), ("savedBy", "Saved by"), ("units", "Units"), ("coordinateSystem", "Coordinates")):
            value = metadata.get(key)
            if isinstance(value, dict) and key == "tool": value = " ".join(str(value[part]) for part in ("name", "version") if value.get(part))
            if isinstance(value, (str, int, float)) and not isinstance(value, bool) and str(value).strip(): facts.append((title, str(value)))
        if nScans: facts.append(("Scans", ", ".join(str(item.get("name") or item.get("scanIndex")).split(": ")[0] for item in scans) if scans else str(nScans)))
        if images: facts.append(("Figures", str(len(images))))
        if movies: facts.append(("Movies", ", ".join(title for _, title in movies)))
        if files: facts.append(("Other files", ", ".join(files)))
        # its matrices, with the size each was saved with
        declared = {item["role"]: item for item in metadata.get("matrices", []) if isinstance(item, dict) and "role" in item}
        def matrixText(role):
            item = declared.get(role, {})
            size = " × ".join(str(value) for value in item["shape"]) if isinstance(item.get("shape"), list) else ""
            return role + (f" ({size}" + (f", {item['dtype']}" if item.get("dtype") else "") + ")" if size else "")
        if matrices: facts.append(("Matrices", ", ".join(matrixText(role) for role in matrices)))
        if stages: facts.append(("Images", f"{plural(len(stages), 'corrected image')}, one per scan, saved as matrices"))
        sampling = metadata.get("sampling") if isinstance(metadata.get("sampling"), dict) else {}
        if sampling.get("implementation"):
            facts.append(("Resampling", ", ".join(part for part in (f"spline order {sampling['order']}" if type(sampling.get("order")) is int else "", str(sampling["implementation"]), f"{sampling['outputDtype']} output" if sampling.get("outputDtype") else "") if part)))
        if metadata.get("outputGrid") == "originalAcquisition": facts.append(("Output grid", "each scan's own acquisition grid"))
        if status != "committed": facts.append(("Status", status.replace("_", " ")))
        return {"label": label, "contents": contents, "facts": facts, "images": images, "movies": movies, "files": files, "matrices": matrices}

    # ================================================================
    def describe(self):
        """What is known about this product, readably, for listings such as the database viewer's. Returns describeRecord's dict
        (label, contents, facts, images, files, matrices) with what its session adds:
            madeFrom: [(label, detail)]: the products it was made from (e.g. ("Head motion estimates", "motion, made by #0 ..."))
            scans: [(title, facts)]: each scan it concerns (e.g. "Scan 3: bold run 2"), with its image's size, voxel size and TR
                from its stored header, and what this product records about it (its reference volume, mask, matrix, ...)
            use: [(what, code)]: how to get it and its contents in code
        Reads recorded metadata and stored scan headers (a local scan's file header if none is stored); never loads image data."""
        from numbers import Integral

        described = self.describeRecord(self._record, getattr(self._owner(), "derivedFiles", None))
        owner, metadata, name = self._owner(), self._record.get("metadata") or {}, self.name
        madeFrom, scanFacts, use = [], [], [("Get it", f"product = session.getProduct({name!r})")]
        described.update(madeFrom=madeFrom, scans=scanFacts, use=use)

        # the products it was made from, as their actions labeled them
        if owner is not None:
            made = {record.get("productID"): (index, entry, record) for index, entry in enumerate(owner.actionHistory) for record in entry.actionProducts if isinstance(record, dict)}
            for productID in self._record.get("inputProductIDs") or []:
                if productID in made:
                    index, entry, record = made[productID]
                    madeFrom.append((self.describeRecord(record)["label"], f"{record.get('name')}, made by #{index} {entry.actionName}"))
                else: madeFrom.append(("(not in this session's history)", str(productID)))

        # the scans it concerns: what it recorded about each, by scan
        scans = list(getattr(getattr(owner, "mri", None), "scans", None) or [])
        byUUID = {getattr(scan, "uuid", None): index for index, scan in enumerate(scans)}
        recorded = {}
        replacements = (metadata.get("imageReplacements") or {}).get("stages", []) if isinstance(metadata.get("imageReplacements"), dict) else []
        for key, items in (("maskSource", [metadata.get("maskSource")]), ("scans", metadata.get("scans")), ("sources", metadata.get("sources")), ("images", replacements),
                           ("volumeDiscards", metadata.get("volumeDiscards")), ("inputs", metadata.get("inputs"))):
            for item in items if isinstance(items, list) else []:
                if not isinstance(item, dict): continue
                index = byUUID.get(item.get("scanUUID"), item.get("scanIndex") if isinstance(item.get("scanIndex"), Integral) and not isinstance(item.get("scanIndex"), bool) else None)
                if index is None: continue
                entry = recorded.setdefault(int(index), {})
                if key == "maskSource": entry["maskSource"] = True
                else: entry.update({field: value for field, value in item.items() if field not in entry})
        def numbers(values, unit=""):
            return " × ".join(f"{value:g}" if isinstance(value, float) else str(value) for value in values) + unit
        for index in sorted(recorded):
            item, facts = recorded[index], []
            scan = scans[index] if 0 <= index < len(scans) else None
            scanName = str(getattr(scan, "name", "") or item.get("name") or "").split(": ")[0].replace("\n", " ")
            title = f"Scan {index}" + (f": {scanName}" if scanName else "")
            # its image, from its stored header (a local file's header if none is stored)
            summary = {}
            if scan is not None:
                try:
                    with pglMessages.collectWarnings():
                        summary = scan.getScanSummary(readHeaders=False)
                        if summary.get("scanDims") is None and getattr(scan, "localPath", None) and Path(scan.localPath).is_file(): summary = scan.getScanSummary()
                except Exception:
                    summary = {}
            dims = summary.get("scanDims") or (item.get("spatialShape") + [item["nVolumes"]] if isinstance(item.get("spatialShape"), list) and isinstance(item.get("nVolumes"), int) else None)
            volumes = next((item[key] for key in ("nVolumesAfter", "volumeCount", "nVolumes") if type(item.get(key)) is int), dims[3] if dims else None)
            if dims: facts.append(("Image", f"{numbers(dims[:3])} voxels" + (f", {volumes} volumes" if volumes and volumes > 1 else "")))
            if summary.get("voxelDims"): facts.append(("Voxel size", numbers(summary["voxelDims"], " mm" if summary.get("spatialUnits") == "mm" else "")))
            if summary.get("trSeconds"): facts.append(("TR", f"{summary['trSeconds']:g} s"))
            try: removed = owner.mri.getDiscardedVolumes(index) if scan is not None else None
            except Exception: removed = None
            if removed: facts.append(("Removed volumes", f"{len(removed)} (acquisition volumes {', '.join(str(value) for value in removed[:8])}{', …' if len(removed) > 8 else ''}), left out of its data"))
            # what this product records about it
            if type(item.get("runIndex")) is int: facts.append(("Run", str(item["runIndex"])))
            if item.get("maskSource"): facts.append(("Mask", "made in this scan"))
            if type(item.get("voxelCount")) is int: facts.append(("Voxels in mask", f"{item['voxelCount']:,}" + (f" ({item['fraction']:.1%} of the volume)" if isinstance(item.get("fraction"), float) else "")))
            if type(item.get("referenceVolumeIndex")) is int and "isReference" not in item: facts.append(("Reference volume", str(item["referenceVolumeIndex"])))
            if item.get("isReference") is True: facts.append(("Alignment", "the reference run, which the others are aligned to"))
            elif type(item.get("commonReferenceScanIndex")) is int: facts.append(("Aligned to", f"scan {item['commonReferenceScanIndex']}, volume {item.get('commonReferenceVolumeIndex')}"))
            if isinstance(item.get("removedVolumeIndices"), list): facts.append(("Volumes removed", ", ".join(str(value) for value in item["removedVolumeIndices"]) or "none"))
            if type(item.get("nVolumesBefore")) is int and type(item.get("nVolumesAfter")) is int: facts.append(("Volumes kept", f"{item['nVolumesAfter']} of {item['nVolumesBefore']}"))
            if isinstance(item.get("matrixName"), str): facts.append(("Saved as", f"matrix {item['matrixName']}"))
            # the image it was made from: the original acquisition, or a product's (e.g. motion-corrected images)
            for key, label in (("inputStageID", "Corrected from"), ("sourceStageID", "Image used")):
                if not isinstance(item.get(key), str) or (key == "sourceStageID" and "inputStageID" in item): continue
                source = item[key]
                if source.startswith("acquisition:"): source = "the original acquisition"
                elif source.startswith("product:") and owner is not None:
                    found = made.get(source.split(":")[1])
                    if found is not None: source = f"{self.describeRecord(found[2])['label']} ({found[2].get('name')}, from #{found[0]} {found[1].actionName})"
                facts.append((label, source))
            scanFacts.append((title, facts))
        # each scan is described below its facts: not listed among them too
        if scanFacts: described["facts"] = [(label, value) for label, value in described["facts"] if label != "Scans"]

        # how to get it and what it holds in code
        if described["images"] or described.get("movies") or self.kind in ("rigidMotion", "runAlignment") or self.kind in type(self)._displayAdapters: use.append(("Show it", "product.display()"))
        if self.kind == "notebook": use.append(("Open it", "product.display()"))
        if described["files"] or described["images"]:
            roles = self.listArtifacts()
            use.append(("Get a file", f"product.getFile({roles[0]!r})" + (f"   # {len(roles)} files: product.listArtifacts()" if len(roles) > 1 else "")))
        if described["matrices"]: use.append(("Get a matrix", f"product.getMatrix({described['matrices'][0]!r})" + (f"   # {len(described['matrices'])}: product.listMatrices()" if len(described["matrices"]) > 1 else "")))
        if replacements and recorded: use.append(("Get an image", f"session.mri.getDataMatrix({min(recorded)})   # the scan's current image"))
        use.append(("Everything recorded", "product.print(verbose=True)"))
        return described

    # ================================================================
    def _owner(self):
        """The owning session, if it is still available (not loaded again)."""
        return self._ownerReference() if self._ownerReference is not None else None

    # ================================================================
    def _artifactRole(self, selection):
        """Resolve a file role, display path, or stable zero-based position."""
        from numbers import Integral

        roles = self._record["artifacts"]
        if isinstance(selection, Integral) and not isinstance(selection, bool):
            if 0 <= selection < len(roles): return self.listArtifacts()[selection]
        elif isinstance(selection, str):
            if selection in roles: return selection
            for artifact in self._record["metadata"].get("supportArtifacts", []):
                if isinstance(artifact, dict) and artifact.get("relativePath") == selection and artifact.get("role") in roles:
                    return artifact["role"]
        raise ValueError(f"Unknown artifact {selection!r} in {self.name!r}. Use listArtifacts() for available roles.")

    # ================================================================
    def _isFileLocal(self, role, session=None):
        """Whether getFile(role) needs no download: already cached or on this computer (the viewer shows such files first). False when unsure."""
        from .pglDatabase import pglDatabase
        try:
            session = self._requireOwner(session)
            artifact = self._record["artifacts"][self._artifactRole(role)]
            return pglDatabase._sessionDerivedFileIsLocal(session, artifact["attachmentName"])
        except Exception:
            return False

    # ================================================================
    def _getFile(self, role, session=None, *, cacheDirectory=None, progress=None):
        """Resolve an attachment with its recorded identity or raise one error."""
        session = self._requireOwner(session)
        self._findProducingAction(session)
        artifact = self._record["artifacts"][role]
        attachment = session.derivedFiles.get(artifact["attachmentName"])
        if attachment is None:
            superseded = self._supersededText(session)
            if superseded is not None: raise ValueError(f"File {role!r} was released because {superseded}")
            raise ValueError("The product payload is not attached; it may have been discarded.")
        if any(attachment.get(field) != artifact[field] for field in ("sha256", "size_bytes")):
            raise ValueError("The attachment identity differs from the recorded product.")
        path = session.getDerivedFile(artifact["attachmentName"], cacheDirectory=cacheDirectory, progress=progress)
        if path is None: raise ValueError("The registered product payload is unavailable.")
        return path

    # ================================================================
    def _supersession(self, owner=None):
        """Return the products this one replaces and is replaced by.

        Each is None or (historyIndex, record), found in the owner's committed
        history through the recorded supersedesProductID.
        """
        if owner is None: owner = self._ownerReference() if self._ownerReference is not None else None
        if owner is None: return None, None
        supersedesID = (self._record.get("metadata", {}).get("_productRevision") or {}).get("supersedesProductID")
        supersedes = supersededBy = None
        for index, entry in enumerate(owner.actionHistory):
            for record in entry.actionProducts:
                if record.get("recordStatus") != "committed": continue
                if supersedesID is not None and record.get("productID") == supersedesID: supersedes = (index, record)
                revision = record.get("metadata", {}).get("_productRevision") or {}
                if revision.get("supersedesProductID") == self.productID: supersededBy = (index, record)
        return supersedes, supersededBy

    # ================================================================
    def _supersededText(self, owner=None):
        """Name the product that superseded this one, or return None."""
        _, supersededBy = self._supersession(owner)
        if supersededBy is None: return None
        index, record = supersededBy
        return (f"this product was superseded by history entry {index} (product {record['productID']}). "
                f"Use session.getProduct({record['name']!r}) for the current product.")

    # ================================================================
    def listMatrices(self):
        """Return the recorded roles of matrix outputs (MRI or session) without loading them."""
        return sorted(item["role"] for item in self._record["metadata"].get("matrices", [])
                      if isinstance(item, dict) and "matrixUUID" in item and "role" in item)

    # ================================================================
    def getMatrix(self, role, progress=None):
        """Return a verified matrix attachment (MRI or session) by role or zero-based index. Its values stay lazy; one not read
        before on this computer is downloaded into the cache as it opens. progress: optional callable(fraction, description),
        e.g. a pglProgress, told how much of that download has arrived."""
        from numbers import Integral

        try:
            if isinstance(role, Integral) and not isinstance(role, bool):
                roles = self.listMatrices()
                if 0 <= role < len(roles): role = roles[role]
            return self._getMatrix(role, progress=progress)
        except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
            pglMessages.warning(f"Product matrix could not be resolved: {error}")
            return None

    # ================================================================
    def _getMatrix(self, role, progress=None):
        """Resolve a recorded matrix (MRI or session) using its UUID, provenance, and schema."""
        owner = self._requireOwner()
        self._findProducingAction(owner)
        declared = next(
            (item for item in self._record["metadata"].get("matrices", [])
             if isinstance(item, dict) and item.get("role") == role and "matrixUUID" in item),
            None,
        )
        # MRI-owned matrices, then the session's own (e.g. extractMovieFrames')
        mri = getattr(owner, "mri", None)
        collections = [getattr(mri, "dataMatrices", None), getattr(owner, "dataMatrices", None)]
        matrix = None if declared is None else next((collection[declared["matrixName"]] for collection in collections if isinstance(collection, dict) and declared["matrixName"] in collection), None)
        if matrix is None:
            superseded = self._supersededText(owner)
            if superseded is not None: raise ValueError(f"Matrix {role!r} was released because {superseded}")
            raise ValueError(f"Matrix {role!r} is unavailable. Use listMatrices() or reload the checkpoint containing it.")
        from .pglDatabase import pglDatabase
        # a matrix read for the first time on this computer is downloaded into the cache as it opens (_downloadMatrixBundle)
        with pglDatabase._reportingMatrixDownloads(progress): data = matrix.requireData()
        if (
            matrix.uuid != declared["matrixUUID"] or matrix.provenance.get("productID") != self.productID
            or matrix.provenance.get("outputRole") != role or list(data.dims) != declared["dimensions"]
            or list(data.shape) != declared["shape"] or str(data.dtype) != declared["dtype"]
        ):
            raise ValueError(f"Matrix {role!r} disagrees with the recorded output.")
        return matrix

    ################################################################
    # Maps a product holds that viewers draw over scans (overlays)
    ################################################################
    # the overlays each kind of product holds, for products registered without overlays= (declareOverlays): {kind: declare(record)}
    _overlayDeclarations = {}
    # whether PGL's action modules, which declare their kinds' overlays as they load, have been loaded for _declaredOverlays
    _overlayModulesLoaded = False
    # the transforms an overlay can be placed by (from its voxels to a space getTransform knows; AGENTS.md's overlay space)
    OVERLAY_TRANSFORMS = ("overlay2scan", "overlay2orig", "overlay2canonical")
    # what an overlay declaration leaves out: name (role), label (name), colormap, range and cutoff
    OVERLAY_DEFAULTS = {"colormap": "hot", "range": None, "cutoff": None, "shape": None}

    # ================================================================
    @classmethod
    def declareOverlays(cls, kind, declare):
        """Say which overlays products of kind hold, for products registered before their action declared them: declare(record)
        gives the list (listOverlays' form; registerOverlay's defaults apply) for a product record ({kind, metadata, artifacts}),
        or [] for one with none. listOverlays uses it when a product's metadata has no overlays. Called by the module of the action
        that makes the kind, e.g. pglActionsMRI for GLMsingleAnalysis; new products record theirs with registerOverlay."""
        if not isinstance(kind, str) or not callable(declare): raise TypeError("declareOverlays takes a product kind and a function of a product record.")
        cls._overlayDeclarations[kind] = declare

    # ================================================================
    @classmethod
    def _declaredOverlays(cls, record):
        """The overlays declareOverlays gives for a product record, [] when its kind declares none. PGL's action modules are loaded
        the first time a kind has no declaration (pglActionCollection._collections): each declares its kinds' overlays as it loads,
        so whether a caller imported them (e.g. pglActionsMRI for GLMsingle's) does not change what listOverlays gives."""
        if record.get("kind") not in cls._overlayDeclarations and not pglDerivedProduct._overlayModulesLoaded:
            pglDerivedProduct._overlayModulesLoaded = True
            pglActionCollection._collections()
        declare = cls._overlayDeclarations.get(record.get("kind"))
        return list(declare(record) or []) if declare is not None else []

    # ================================================================
    @classmethod
    def _checkOverlays(cls, overlays, *, roles):
        """Overlay declarations checked, with defaults filled in (listOverlays' form); roles: the product's matrix and file roles.
        Only role and transform are required. ValueError says what is wrong."""
        import math

        import numpy as np
        from matplotlib import colormaps

        if overlays is None: return []
        if not isinstance(overlays, (list, tuple)): raise TypeError("overlays must be a list of overlay declarations.")
        checked = []
        for given in overlays:
            if not isinstance(given, dict): raise TypeError("Each overlay must be a dictionary.")
            overlay = {**cls.OVERLAY_DEFAULTS, **{key: value for key, value in given.items() if value is not None}}
            role = overlay.get("role")
            if role not in roles: raise ValueError(f"Overlay {role!r} is not one of the product's matrices or files.")
            overlay["name"] = overlay.get("name") or str(role)
            overlay["label"] = overlay.get("label") or overlay["name"]
            for key in ("name", "label"):
                if not isinstance(overlay[key], str) or not overlay[key].strip(): raise ValueError(f"Overlay {role!r}: {key} must be text.")
            if overlay["colormap"] not in colormaps: raise ValueError(f"Overlay {role!r} names colormap {overlay['colormap']!r}, which matplotlib does not have.")
            value = overlay["range"]
            if value is not None and (not isinstance(value, (list, tuple)) or len(value) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value) or value[0] >= value[1]):
                raise ValueError(f"Overlay {role!r}: range must be None or [low, high] with low below high.")
            if overlay["cutoff"] is not None and (not isinstance(overlay["cutoff"], (int, float)) or not math.isfinite(overlay["cutoff"])): raise ValueError(f"Overlay {role!r}: cutoff must be None or a number.")
            if overlay["shape"] is not None and (not isinstance(overlay["shape"], (list, tuple)) or len(overlay["shape"]) != 3 or not all(isinstance(n, int) and n > 0 for n in overlay["shape"])):
                raise ValueError(f"Overlay {role!r}: shape must be None or three voxel counts.")
            transform = overlay.get("transform")
            if not isinstance(transform, dict) or transform.get("name") not in cls.OVERLAY_TRANSFORMS: raise ValueError(f"Overlay {role!r}: transform must name one of {', '.join(cls.OVERLAY_TRANSFORMS)}.")
            matrix = np.asarray(transform.get("matrix"), dtype=float)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:3, :3])) < 1e-9 or not np.allclose(matrix[3], [0, 0, 0, 1]):
                raise ValueError(f"Overlay {role!r}: its transform's matrix must be an invertible 4×4 affine.")
            if transform["name"] == "overlay2scan" and not (isinstance(transform.get("scanUUID"), str) and (transform.get("scanIndex") is None or type(transform["scanIndex"]) is int)):
                raise ValueError(f"Overlay {role!r}: overlay2scan names its scan (scanUUID, and scanIndex as it was when made).")
            if transform["name"] != "overlay2scan" and not isinstance(transform.get("anatomyProductID"), str): raise ValueError(f"Overlay {role!r}: {transform['name']} names the canonical anatomy (anatomyProductID) it is on.")
            checked.append(deepcopy({key: overlay.get(key) for key in ("role", "name", "label", "colormap", "range", "cutoff", "transform", "shape")}))
        if len({overlay["role"] for overlay in checked}) != len(checked): raise ValueError("Each overlay must name a different role.")
        return checked

    # ================================================================
    def listOverlays(self):
        """The maps it holds that viewers draw over scans, without loading them: [{role (the matrix or file holding it), name (for
        menus, e.g. "Type D R²"), label (for its colorbar: the quantity and its units), colormap (a matplotlib name), range ([low,
        high] it is colored over, or None for its values'), cutoff (values below it are hidden by default, or None), transform (the
        one recorded, from its voxels to a space: {name: "overlay2scan", matrix, scanIndex (as it was when made), scanUUID (the scan,
        found by it)}, or {name: "overlay2orig" or "overlay2canonical", matrix, anatomyProductID}), shape (its voxel grid, or None:
        the scan's for overlay2scan, else its file's)}]. As its action registered them (registerOverlay), else as its kind declares
        them (declareOverlays) for products registered before it did. getOverlay reads one and places it."""
        declared = self._record["metadata"].get("overlays")
        return deepcopy(declared) if declared is not None else self._checkOverlays(self._declaredOverlays(self._record), roles={item["role"] for item in self._declaredOverlays(self._record)})

    # ================================================================
    def getOverlay(self, role, progress=None):
        """One of its overlays (listOverlays) by role, read and placed: {role, name, label, colormap, range, cutoff, transform,
        shape, data (float32, x by y by z, with frames last when it has several, e.g. one per run), frameNames (a name for each frame,
        or None), scanIndex (the scan overlay2scan names, as it is now; None for the others), spaces ({space: overlay2space}, its
        recorded transform composed with the session's (pglMRI.getTransform): scanner and canonical through overlay2scan's scan,
        canonical through orig2canonical for overlay2orig, canonical itself for overlay2canonical)}. None, with a warning saying
        why, when it cannot be read. progress: optional callable(fraction, description), e.g. a pglProgress, told how much has been
        read while it is (a matrix's download into the cache, the first time, and its chunks, or a file's download)."""
        try:
            return self._getOverlay(role, progress=progress)
        except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
            pglMessages.warning(f"Overlay {role!r} of {self.name!r} could not be read: {pglMessages.formatError(error)}")
            return None

    # ================================================================
    def _getOverlay(self, role, progress=None):
        import numpy as np
        from .pglProgress import pglProgress

        overlay = next((item for item in self.listOverlays() if item["role"] == role), None)
        if overlay is None: raise ValueError(f"It has no overlay {role!r}: listOverlays() gives those it has.")
        owner = self._requireOwner()
        mri = getattr(owner, "mri", None)
        if mri is None: raise ValueError(f"Session {getattr(owner, 'sessionID', None)} has no MRI data to place it in.")
        frameNames = None
        if role in self.listMatrices():
            values = self._getMatrix(role, progress=progress).requireData()
            if values.dims[0] != "voxel" or len(values.dims) > 2: raise ValueError(f"Matrix {role!r} has dimensions {values.dims}, not voxels (and frames).")
            if len(values.dims) == 2 and values.dims[1] in values.coords: frameNames = [str(value) for value in np.asarray(values.coords[values.dims[1]].values)]
            data = pglProgress.computeArray(values, progress, f"Reading {role}")
        elif role in self.listArtifacts():
            import nibabel

            # only its values: where it is comes from the session's transforms, not the file's header
            data = np.asarray(nibabel.load(str(self._getFile(role, progress=progress))).dataobj)
        else:
            raise ValueError(f"It has no matrix or file {role!r}.")
        transform = overlay["transform"]
        overlay2space = np.asarray(transform["matrix"], dtype=float)
        scanIndex = None
        if transform["name"] == "overlay2scan":
            scanIndex = next((index for index, scan in enumerate(mri.scans) if scan.uuid == transform["scanUUID"]), None)
            if scanIndex is None: raise ValueError(f"Scan {transform.get('scanIndex')}, whose voxels it is placed by, is no longer in the session.")
            shape = overlay["shape"]
            if shape is None:
                dims = mri.scans[scanIndex].getScanSummary(readHeaders=False).get("scanDims")
                if dims is None: raise ValueError(f"Scan {scanIndex}'s voxel grid is not known.")
                shape = dims[:3]
            shape = tuple(int(size) for size in shape)
            if data.ndim >= 3 and tuple(data.shape[:3]) == shape: data = data.reshape((-1,) + data.shape[3:], order="C")
            if data.shape[0] != int(np.prod(shape)): raise ValueError(f"It has {data.shape[0]:,} voxels, not the {int(np.prod(shape)):,} of its grid {shape}.")
            data = data.reshape(shape + data.shape[1:], order="C")
            scan2scanner, scan2canonical = mri._getTransform("scan2scanner", scanIndex), mri._getTransform("scan2canonical", scanIndex)
            spaces = {"scanner": None if scan2scanner is None else scan2scanner @ overlay2space, "canonical": None if scan2canonical is None else scan2canonical @ overlay2space}
        else:
            if mri._canonicalProductIDs().get("anatomy") != transform["anatomyProductID"]: raise ValueError(f"It is on another canonical anatomy than the one session {getattr(owner, 'sessionID', None)} is in.")
            if data.ndim not in (3, 4): raise ValueError(f"It has {data.ndim} dimensions, not 3 (or 4 with frames).")
            if overlay["shape"] is not None and tuple(data.shape[:3]) != tuple(overlay["shape"]): raise ValueError(f"It has shape {data.shape[:3]}, not the {tuple(overlay['shape'])} recorded.")
            orig2canonical = mri._getTransform("orig2canonical") if transform["name"] == "overlay2orig" else np.eye(4)
            spaces = {"canonical": None if orig2canonical is None else orig2canonical @ overlay2space}
        spaces = {space: np.asarray(matrix, dtype=float) for space, matrix in spaces.items() if matrix is not None}
        if not spaces: raise ValueError("Its voxels cannot be placed: the scan has no qform and is not placed in the canonical anatomy.")
        if data.ndim == 4 and data.shape[3] == 1: data, frameNames = data[..., 0], None
        return {**overlay, "data": np.asarray(data, dtype=np.float32), "frameNames": frameNames, "scanIndex": scanIndex, "spaces": spaces}

    ################################################################
    # Explicitly reload and verify the owning checkpoint
    ################################################################
    def reloadSession(self, sessionID=None, **loadOptions):
        """Load a checkpoint and rebind only if this exact product is present.

        sessionID:
            None uses lastKnownSessionID.
            An explicit ID allows selecting a later checkpoint that contains
            the product when the remembered checkpoint predates its creation.

        loadOptions:
            Forwarded to pglDatabase.loadSession(), for example settingsName,
            cacheDirectory, or storageOptionsByBackend.

        Returns the loaded session after exact product-record verification.
        The caller must retain it because this view holds only a weak reference:

            session = product.reloadSession(settingsName="desktop")

        Missing products, changed records, and ordinary load failures warn and
        return None without replacing the existing owner reference.

        Does not search checkpoint ancestry, select a same-named replacement,
        rerun estimation, or materialize the product payload.
        """
        try:
            identifier = self.lastKnownSessionID if sessionID is None else sessionID
            if type(identifier) is not int or not 0 <= identifier <= 9223372036854775807:
                raise ValueError("No usable checkpoint ID is known. Supply sessionID explicitly.")

            from .pglDatabase import pglDatabase

            session = pglDatabase.loadSession(identifier, **loadOptions)
            if session is None:
                pglMessages.warning(f"Product session was not reloaded: checkpoint {identifier} could not be loaded.")
                return None

            # Use the raising metadata resolver to avoid duplicate warnings.
            # Product names are not sufficiently precise for rebinding.
            try:
                restored = pglProductSelector(productID=self.productID)._resolve(session)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Checkpoint {identifier} does not expose this exact committed "
                    f"product ({self.productID}). It may have been created after "
                    "that checkpoint or never saved. No replacement was selected."
                ) from error

            if restored.record != self._record:
                raise ValueError(
                    f"Checkpoint {identifier} contains a different record for "
                    "this product ID. Refusing to rebind."
                )

            self._findProducingAction(session)
            self._bindOwner(session)

            # The requested checkpoint ID remains known even if a loader or
            # test double does not populate session.sessionID.
            self._lastSessionID = identifier
            return session

        except Exception as error:
            pglMessages.warning(f"Product session was not reloaded: {type(error).__name__}: {error}")
            return None
        
    ################################################################
    # Restore an archived analysis notebook to an editable Jupyter file
    ################################################################
    def exportNotebook(self, destination, *, cacheDirectory=None):
        """Write a notebook product to a new .ipynb file and return its path."""
        from .pglActions import pglActions

        try:
            if self.kind != "notebook": raise ValueError("Select a product created by saveNotebook.")
            return pglActions.saveNotebook._exportNotebook(self._requireOwner(), self, destination, cacheDirectory)
        except Exception as error:
            pglMessages.warning(f"Could not export the notebook. {error}")
            return None

    ################################################################
    # Keep the verified session available to a notebook product viewer
    ################################################################
    def _displayNotebook(self, *, openBrowser=True, cacheDirectory=None):
        from .pglActions import pglActions

        return pglActions.saveNotebook._openViewer(
            self._requireOwner(), self, openBrowser=openBrowser, cacheDirectory=cacheDirectory,
        )

    ################################################################
    # Display a recorded scientific product
    ################################################################
    def display(self, selection=None, /, **options):
        """Display a saved product using registered, action-specific, or default code.

        Precedence:
            Explicit runtime kind adapter.
            Installed producing action's displayProduct class method.
            Base action display (existing motion adapters or generic saved images).

        Resolves classes through the existing trusted action resolver. Saved source
        text is never executed and no action instance is constructed.

        Legacy history without class identity uses the generic/base implementation.
        A positional file name or index is equivalent to the role keyword.
        """
        import inspect

        try:
            if selection is not None:
                if "role" in options: raise ValueError("Supply one display selection.")
                options["role"] = selection
            adapter = type(self)._displayAdapters.get(self.kind)
            if adapter is None: adapter = self._producingActionClass().displayProduct

            try:
                inspect.signature(adapter).bind(self, **options)
            except TypeError as error:
                raise ValueError(f"Invalid display options for {self.kind!r}: {error}") from error

            return adapter(self, **options)

        except Exception as error:
            pglMessages.warning(f"Product display stopped: {type(error).__name__}: {error}")
            return None
        
        
    # ================================================================
    def _producingActionClass(self):
        """The installed class of the action that made this product (resolved by the trusted action resolver; saved source is
        never run), or pglAction when it is unavailable."""
        entry = self._findProducingAction(self._requireOwner())
        code = entry.actionCode
        if isinstance(code, dict) and code.get("module") and code.get("qualname"):
            resolved = pglPipeline._resolveActionClass(code["module"], code["qualname"])
            if resolved is not None: return resolved
            pglMessages.warning("Producing action class unavailable; using the default product display.", level=1)
        return pglAction

    ################################################################
    # Open a product in an outside viewer (e.g. Freeview)
    ################################################################
    def viewers(self):
        """The outside viewers this product opens in (e.g. ["Freeview"] for FreeSurfer products), from its producing action's
        productViewers class method; [] when there are none. Open one with openIn(name)."""
        try:
            return list(self._producingActionClass().productViewers(self))
        except Exception as error:
            pglMessages.warning(f"The viewers of product {self.name!r} are unknown: {type(error).__name__}: {error}", level=1)
            return []

    # ================================================================
    def openIn(self, viewer=None, *, cacheDirectory=None):
        """Open the product in an outside viewer, one of viewers() (None: the first), using its producing action's openProduct class
        method; it retrieves the files the viewer needs. Returns what that returns (e.g. the viewer's process), or None with a warning."""
        try:
            viewers = self.viewers()
            if not viewers: raise ValueError(f"product {self.name!r} ({self.kind}) has no outside viewer.")
            if viewer is None: viewer = viewers[0]
            if viewer not in viewers: raise ValueError(f"{viewer!r} is not one of its viewers ({', '.join(viewers)}).")
            return self._producingActionClass().openProduct(self, viewer, session=self._requireOwner(), cacheDirectory=cacheDirectory)
        except Exception as error:
            pglMessages.warning(f"Product {self.name!r} did not open: {type(error).__name__}: {error}")
            return None

    ################################################################
    # Print the product summary and its numbered outputs
    ################################################################
    def print(self, verbose=False):
        """Print the producing action and readable product information.

        Uses the owner's history line when the owner is still available.
        File numbers match getFile() and display(), and matrix numbers match
        getMatrix(). Both lists start at zero.
        Reads recorded metadata only; never retrieves scientific payloads.

        verbose=True adds provenance IDs, attachment names, and hashes.
        """
        if type(verbose) is not bool: raise TypeError("verbose must be Boolean.")

        record = self._record
        metadata = record.get("metadata", {})
        artifacts = record.get("artifacts", {})
        text = pglActionable._productDisplayText

        pglMessages.printHeader(f"Product: {text(self.name)}")

        # Show the same producing-action line used by session.history().
        # Do not automatically reload a released owner merely for printing.
        owner = self._ownerReference() if self._ownerReference is not None else None

        if owner is None:
            pglMessages.print("Producing action: history unavailable because the owning object is no longer available.")
        else:
            try:
                entry = self._findProducingAction(owner)
                indices = [index for index, candidate in enumerate(owner.actionHistory) if candidate is entry]
                if len(indices) != 1: raise ValueError("Producing history entry is ambiguous.")
                pglMessages.print(owner._historyActionLine(indices[0], entry))
            except (ValueError, KeyError) as error:
                pglMessages.print(f"Producing action: could not verify history — {text(error)}")

        pglMessages.print()

        information = {
            "Name": self.name,
            "Kind": self.kind,
        }

        # Put useful scientific descriptions before technical provenance.
        usefulKeys = (
            "backend", "operation", "description", "summary",
            "nScans", "nRuns", "nVolumes", "nMatrices", "nTransforms",
            "units", "coordinateSystem",
        )
        for key in usefulKeys:
            if key in metadata: information[key] = metadata[key]

        # Always expose an unsuccessful or unspecified product outcome.
        status = record.get("recordStatus", "unspecified")
        if verbose or status != "committed": information["Status"] = status

        information["Artifact files"] = len(artifacts)

        if verbose:
            information["Product ID"] = self.productID
            information["Producer action ID"] = self.producerActionID

            for key, value in metadata.items():
                if key not in usefulKeys: information[f"metadata.{key}"] = value

            if record.get("inputProductIDs"): information["Input product IDs"] = record["inputProductIDs"]
            if record.get("invocationIDs"): information["Invocation IDs"] = record["invocationIDs"]

            # Replacement relationships recorded through supersedesProductID.
            if owner is not None:
                supersedes, supersededBy = self._supersession(owner)
                if supersedes is not None:
                    information["Supersedes"] = f"history entry {supersedes[0]}, product {supersedes[1]['productID']} ({supersedes[1]['name']})"
                if supersededBy is not None:
                    information["Superseded by"] = f"history entry {supersededBy[0]}, product {supersededBy[1]['productID']} ({supersededBy[1]['name']})"

        labelWidth = max(len(label) for label in information)

        for label, value in information.items():
            pglMessages.print(f"    {label:<{labelWidth}} : {text(value, 240)}")

        # A superseded product may keep only its history record.
        released = None
        if owner is not None and self._supersession(owner)[1] is not None:
            mri = getattr(owner, "mri", None)
            attachedMatrices = {**getattr(owner, "dataMatrices", {}), **({} if mri is None else mri.dataMatrices)}
            filesGone = sum(1 for artifact in artifacts.values() if artifact.get("attachmentName") not in getattr(owner, "derivedFiles", {}))
            matricesGone = sum(1 for item in metadata.get("matrices", []) if isinstance(item, dict) and item.get("matrixName") not in attachedMatrices)
            if filesGone or matricesGone:
                counts = " and ".join(text for text in (f"{matricesGone} matrices" if matricesGone else "", f"{filesGone} files" if filesGone else "") if text)
                released = f"Released: {counts} are no longer available because {self._supersededText(owner)}"

        if released is not None:
            pglMessages.print()
            pglMessages.print(released)

        if artifacts:
            pglMessages.print()
            pglMessages.printHeader("Files")
            pglMessages.print("Use product.getFile(index) for any file or product.display(index) for an image.")
            for index, role in enumerate(self.listArtifacts()):
                pglMessages.print(f"    {index:>3}  {text(role)}")
                if verbose:
                    artifact = artifacts[role]
                    size = artifact.get("size_bytes")
                    sizeText = f"{size:,} bytes" if type(size) is int else "size not recorded"
                    pglMessages.print(f"        Size: {sizeText}")
                    pglMessages.print(f"        Attachment: {text(artifact.get('attachmentName'))}")
                    pglMessages.print(f"        SHA-256: {text(artifact.get('sha256'))}")

        matrixRoles = self.listMatrices()
        if matrixRoles:
            pglMessages.print()
            pglMessages.printHeader("Matrices")
            pglMessages.print("Use product.getMatrix(index) to retrieve a matrix.")
            for index, role in enumerate(matrixRoles):
                pglMessages.print(f"    {index:>3}  {text(role)}")

        # what can be done with it: what it holds (matrices, files, overlays) and where it came from
        uses = []
        if matrixRoles: uses += [("product.listMatrices()", "Its matrices' roles"), (f'product.getMatrix("{matrixRoles[0]}")', "A matrix, by role or number (pglDataMatrix)")]
        if artifacts: uses += [("product.getFile(0)", "A file's local path, by number or role"), ("product.display()", "Show its images and figures")]
        if self.listOverlays(): uses += [("product.listOverlays()", "The maps it holds that viewers draw over scans"), ("product.getOverlay(role)", "A map, read and placed in the session's spaces")]
        uses += [("product.getProducingAction()", "The history entry of the action that made it"), ("product.metadata", "What the action recorded about it")]
        pglMessages.print()
        pglHelp.printCommands(uses, more="product.getMatrix")
        
    ################################################################
    # Register a display implementation for a scientific product kind
    ################################################################
    @classmethod
    def registerDisplayAdapter(cls, kind, adapter, *, overwrite=False):
        """Register a trusted runtime display function for a product kind.

        The adapter is called as:
            adapter(product, **options)

        The product carries its weak owner reference. The adapter handles
        kind-specific validation, verified payload access, and presentation.

        Built-in displays for rigidMotion and runAlignment need no explicit
        registration. Replacing either requires overwrite=True, as does
        replacing an existing custom registration.

        Registration does not execute the adapter or access scientific data.
        Functions are runtime configuration, never serialized into products.

        Returns True on registration.
        Invalid registrations warn at the default level and return False.
        """
        import inspect

        try:
            if (
                not isinstance(kind, str)
                or not kind.strip()
                or any(character in kind for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("Product kind must be a nonblank string without NUL or newlines.")

            if not callable(adapter):
                raise TypeError("Display adapter must be callable.")

            if type(overwrite) is not bool:
                raise TypeError("overwrite must be Boolean.")

            existing = cls._displayAdapters
            if (kind in existing or kind in ("rigidMotion", "runAlignment")) and not overwrite:
                raise ValueError(
                    f"A display adapter already exists for {kind!r}; "
                    "use overwrite=True to replace it."
                )

            # Verify that the callable exposes an inspectable signature.
            # Its actual options are checked by display() before invocation.
            inspect.signature(adapter)

            cls._displayAdapters = {**existing, kind: adapter}
            return True

        except Exception as error:
            pglMessages.warning(
                f"Display adapter was not registered: "
                f"{type(error).__name__}: {error}"
            )
            return False

    # ================================================================
    def displayArtifacts(self, role=None, *, cacheDirectory=None, show=True):
        """Display saved raster images through verified artifact retrieval.

        With role=None, displays all supported image artifacts.
        A role, recorded relative path, or index from listArtifacts() selects one image.
        Unsupported files remain retrievable
        through getFile(); they are never executed or unpickled for display.

        Returns Matplotlib figures. show=False leaves presentation to the caller.
        """
        from pathlib import Path
        import matplotlib.image as mpimg
        import matplotlib.pyplot as plt

        if type(show) is not bool: raise TypeError("show must be Boolean.")
        owner = self._requireOwner()
        self._findProducingAction(owner)
        artifacts = self._record.get("artifacts", {})
        labels = {
            item["role"]: item["relativePath"]
            for item in self.metadata.get("supportArtifacts", [])
            if isinstance(item, dict) and "role" in item and "relativePath" in item
        }
        if role is not None: role = self._artifactRole(role)

        selected = []
        for artifactRole, artifact in artifacts.items():
            if role is not None and artifactRole != role: continue
            attachment = owner.derivedFiles.get(artifact.get("attachmentName", "")) or {}
            label = labels.get(artifactRole, artifactRole)

            # Recorded media type is authoritative when specific; filename fallback
            # supports attachments with missing or generic binary media types.
            supported = self._isImage(artifactRole, artifact, attachment, label)
            if supported: selected.append((artifactRole, label))
            elif role is not None: raise ValueError(f"{role!r} is not a supported raster image; use getFile().")

        if not selected:
            pglMessages.message(f"Product {self.name!r} has no supported saved image artifacts.")
            return []

        # titled as listings show them (e.g. "Brain mask (automask) — Scan 3: bold run 2"): see describeRecord
        described = self.describeRecord(self._record, owner.derivedFiles)
        titles = dict(described["images"])
        figures = []
        for artifactRole, label in selected:
            figure = None
            try:
                path = self._getFile(artifactRole, owner, cacheDirectory=cacheDirectory)
                image = mpimg.imread(path)
                height, width = image.shape[:2]
                figure, axis = plt.subplots(figsize=(10, max(2, min(14, 10 * height / width))))
                axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
                axis.set_axis_off()
                axis.set_title(f"{described['label']} — {titles.get(artifactRole) or Path(label).name}")
                figure.tight_layout()
                if show: plt.show(block=False)
                figures.append(figure)
            except Exception as error:
                if figure is not None: plt.close(figure)
                pglMessages.warning(
                    f"Could not display {label!r}: {error}",
                    level=2 if len(selected) == 1 else 1,
                )

        return figures
 
########################
# class pglAction
########################
class pglAction(pglActionable):
    name = Unicode("", help="Name of action")
    status = Instance(pglActionStatus, help="action status")
    error = Instance(Exception, allow_none=True, default_value=None, help="error")
    keepIntermediates = Bool(False, help="Keep superseded MRI image attachments after this action. False releases unpinned intermediates for scans replaced by this execution; files and existing checkpoints are not deleted.")
    # settings older versions of actions recorded that no action keeps any more, dropped when a recorded recipe or history is
    # restored: cacheDirectory (actions use the session's working folder in the cache, pglSession._workingFolder)
    _retiredSettings = ("cacheDirectory",)
    # the external tools the action runs (pglExternalTool.toolName: "afni", "freesurfer", ...; see pglExternalTool.registeredTools()),
    # which a run is checked for as it starts where runs come with their tools (a Sherlock container, pglActionRunner._toolProblem);
    # an action whose tools depend on its settings overrides _externalTools()
    EXTERNAL_TOOLS = ()
    # settings for the action, required to be a pglTraitSettings. Subclass should override this
    #settings = Instance(pglTraitSettings, allow_none=True, default_value=None, help='Settings for this action')
    version = Unicode("", help='Verion of pglAction')
    
    # init action
    #-----------------
    def __init__(self, **kwargs):
        """Initialize action state and apply explicitly supplied configuration.

        Empty construction does not call configure(), because subclasses may
        perform interactive selection there. This also keeps construction
        suitable for metadata deserialization.
        """
        super().__init__()

        self.name = type(self).__name__
        self.status = pglActionStatus.INITIALIZED
        self.version = "0.0"
        self.error = None

        # Explicit constructor configuration follows the same path as an
        # ordinary configure() call, including subclass-specific behavior.
        if kwargs:
            self.configure(**kwargs)
            
    # configure
    ################################
    def configure(self, *, session=None, **kwargs) -> None:
        """Configure traits and queue this action when a working object is supplied."""

        # set traitlets
        self.configureTraits(**kwargs)     
        
        # set status
        self.status = pglActionStatus.CONFIGURED

        if session is not None and not getattr(self, "_standaloneConfiguration", False):
            try:
                if not isinstance(session, pglActionable) or isinstance(session, pglAction):
                    raise TypeError("Supply a scientific PGL working object as session.")
                session._appendConfiguredAction(self)
            except Exception as error:
                self.status = pglActionStatus.INITIALIZED
                pglMessages.warning(f"Could not queue {self.name}: {error}")

    # ==============================================================
    def _externalTools(self):
        """The external tools this action runs, as configured (tool names): EXTERNAL_TOOLS unless the action overrides it."""
        return tuple(type(self).EXTERNAL_TOOLS)

    # ==============================================================
    def _configureStandalone(self, **kwargs):
        """Configure without adding a step to the session's queue."""
        self._standaloneConfiguration = True
        try:
            return self.configure(**kwargs)
        finally:
            self._standaloneConfiguration = False

    # ==============================================================
    @classmethod
    def execute(cls, *args, **kwargs):
        """Route configuration and execution arguments with explicit validation.

        Scientific inputs come from _run() for ordinary actions and
        _estimate() for deferred actions.

        Names accepted by both configuration and execution are passed to both,
        preserving existing behavior for settings such as deferApply.
        """
        action = cls()

        configureNames = cls._getKeywordNames(action.configure) | set(action.traits())
        runNames = action._getRunKeywordNames()
        validNames = configureNames | runNames

        if args:
            pglMessages.warning(
                f"{cls.__name__}.execute() requires keyword arguments, but received "
                f"{len(args)} positional argument(s). Pass arguments as name=value."
            )
            action.printConfiguration()
            pglMessages.print(f"Accepted execute arguments: {', '.join(sorted(validNames)) or '(none)'}")
            return None

        unknownNames = set(kwargs) - validNames
        if unknownNames:
            pglMessages.warning(
                f"{cls.__name__}.execute() got unknown argument(s): "
                f"{', '.join(sorted(unknownNames))}. Argument names are case-sensitive."
            )
            action.printConfiguration()
            pglMessages.print(f"Accepted execute arguments: {', '.join(sorted(validNames)) or '(none)'}")
            return None

        configureArgs = {name: value for name, value in kwargs.items() if name in configureNames}
        runArgs = {name: value for name, value in kwargs.items() if name in runNames}

        action._configureStandalone(**configureArgs)
        return action.run(**runArgs)

    @staticmethod
    def _getKeywordNames(method):
        """Return explicitly declared parameters accepting keyword arguments."""
        return {
            name
            for name, parameter in inspect.signature(method).parameters.items()
            if parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
                
    def configureTraits(self, **kwargs) -> None:
        validTraits = self.traits()

        unknownKeys = set(kwargs) - set(validTraits)
        if unknownKeys:
            unknownText = ", ".join(sorted(unknownKeys))
            errorMessage = f"{type(self).__name__}.configure() got unknown trait argument(s): {unknownText}"
            pglMessages.warning(errorMessage)
            raise TypeError(errorMessage)

        for name, value in kwargs.items():
            self.set_trait(name, value)
        
    def isConfigured(self):
        '''
        check whether the action is configured or not
        '''
        return self.status.value >= pglActionStatus.CONFIGURED.value

    # =====================================================================
    def _logFolder(self, sessions):
        """Where one run of this action keeps its logs (console transcripts, command logs, the commands run): a folder in the
        working folder of the session it runs on (pglSession._workingFolder), so they are listed and cleared with the cache's
        other files. When the session is saved, its logs are saved with it and linked into its checkpoint's folder in the
        cache. None (a temporary folder is used) if it runs on no session or the session has no usable cache."""
        from .pglSession import pglSession
        session = next((session for session in sessions if isinstance(session, pglSession)), None)
        if session is None: return None
        try:
            return session._workingFolder(f"logs-{self.name}") / "logs"
        except Exception as error:
            pglMessages.warning(f"Could not make a folder for the logs of {self.name} in the session's cache ({error}); they go in a temporary folder.", level=1)
            return None

    @actionProgress
    def run(self, *args, **kwargs):
        """Execute with provenance, live console output, and saved transcripts.

        Python stdout/stderr are displayed live and flushed to separate local
        files throughout execution, finalization, retention, and presentation.

        Closed transcripts are recorded in actionLogs and attached to history
        recipients supporting derived files. External-command logs retain their
        existing independent capture and archival mechanism.

        Successful actions attach history to their returned actionable.
        Failed actions attach history to directly supplied actionables and any
        actionable result returned before failure. Failure marks these objects
        unsafe for checkpoint saving; later success does not clear that state.

        Nested actions have separate recorders and transcripts. Child console
        output also appears in the parent's transcript. Concurrent action
        capture on different threads is rejected.

        Ordinary scientific exceptions warn and return None. Interruptions are
        recorded and propagated. Unexpected failures print live tracebacks.
        External-tool setup failures report the status and recovery commands.

        Log setup failure prevents scientific execution. Archival failures
        warn without replacing the scientific outcome. Files remain local for
        diagnosis; partial capture is identified explicitly.

        Scientific mutations are not rolled back. Python capture does not
        intercept native file-descriptor writes or rich notebook display().
        """
        import traceback

        from .pglExternalTools import pglExecutionRecorder, pglToolExecutionError, pglToolSetupError

        if getattr(self, "_executionInProgress", False):
            pglMessages.warning(
                f"Action {self.name} is already running. Use a separate action instance for another execution."
            )
            return None

        if not self.isConfigured():
            pglMessages.warning(f"Action {self.name} is not yet configured.")
            return None

        inputActionables = []

        # Inspect direct arguments only. Discovering recipients must not load
        # scientific fields, tasks, arrays, or deferred storage.
        for value in (*args, *kwargs.values()):
            if isinstance(value, pglActionable) and value is not self and all(value is not existing for existing in inputActionables):
                inputActionables.append(value)

        previousStatus = self.status
        previousError = self.error
        self._executionInProgress = True

        entry = None
        result = None
        contextToken = None
        logRecipients = []
        # this run's logs (console transcripts, command logs, the commands run) go in one folder of the session cache
        logFolder = self._logFolder(inputActionables)
        capture = pglActionConsoleCapture(logFolder)

        def appendEntry(owner):
            """Preserve external logs and attach this exact history object."""
            if owner is not self and all(owner is not existing for existing in logRecipients):
                logRecipients.append(owner)

                try:
                    entry._preserveLogs(owner, folder=logFolder)
                except Exception as error:
                    pglMessages.warning(
                        f"Could not preserve all external-command logs for action {self.name}: {error}",
                        level=1,
                    )

            # Settings equality can compare UUIDs. History attachment requires
            # object identity, not equality with a different execution snapshot.
            if owner is not self and all(existing is not entry for existing in owner.actionHistory):
                owner.actionHistory.append(entry)

        try:
            with capture:
                print(f"Action console logs: {capture.directory}", flush=True)

                self.error = None
                self.status = pglActionStatus.RUNNING

                try:
                    # Capture input bindings before scientific execution.
                    # No settings/default-database lookup is performed.
                    inputRecord = pglActionHistory.captureActionInputs(args, kwargs, replayInput=getattr(self, "_pipelineExecutionInput", {}))
                    entry = pglActionHistory(self)
                    entry.actionInput = inputRecord
                    recorder = pglExecutionRecorder(actionID=entry.actionID)
                    entry.actionEnvironment = recorder.exportEnvironment()
                    self.actionHistory.append(entry)

                except Exception as error:
                    self.status = previousStatus
                    self.error = previousError
                    traceback.print_exc()
                    pglMessages.warning(
                        f"Action {self.name} was not started: could not capture execution provenance: {error}"
                    )
                    return None

                except BaseException:
                    self.status = previousStatus
                    self.error = previousError
                    traceback.print_exc()
                    raise

                contextToken = _activeActionID.set(entry.actionID)

                with recorder.activate():
                    try:
                        result = self._run(*args, **kwargs)
                        recorder.requireComplete()

                        if self.status == pglActionStatus.FAILED or self.error is not None:
                            self.status = pglActionStatus.FAILED

                            if self.error is None:
                                self.error = RuntimeError(
                                    f"Action {self.name} reported failure without an error description."
                                )

                        elif self.status == pglActionStatus.SKIPPED:
                            pass

                        elif result is None:
                            self.error = RuntimeError(
                                f"Action {self.name} returned None without reporting failure or an explicit skip."
                            )
                            self.status = pglActionStatus.FAILED
                            pglMessages.warning(str(self.error))

                        else:
                            self.status = pglActionStatus.SUCCESS

                    except (KeyboardInterrupt, SystemExit) as error:
                        self.error = RuntimeError(
                            f"{type(error).__name__}: action execution was interrupted."
                        )
                        self.status = pglActionStatus.FAILED
                        traceback.print_exc()
                        raise

                    except Exception as error:
                        self.error = error
                        self.status = pglActionStatus.FAILED

                        setupError = error
                        while isinstance(setupError, pglToolExecutionError):
                            setupError = setupError.__cause__
                        if isinstance(setupError, pglToolSetupError):
                            self.error = setupError
                            pglMessages.warning(f"Action {self.name} stopped. {setupError}", wrapText=False)
                        else:
                            # Handle a closed SFTP source without a live traceback.
                            # Keep asyncssh optional for installations which do not use it.
                            try:
                                from asyncssh.sftp import SFTPNoConnection
                            except ImportError:
                                closedSFTP = False
                            else:
                                closedSFTP = isinstance(error, SFTPNoConnection)

                            if closedSFTP:
                                pglMessages.warning(
                                    f"Action {self.name} could not complete: a required "
                                    "remote file connection is no longer open. "
                                    "Restore access and reconnect the source, or reload the "
                                    "saved session after preserving any unsaved work. "
                                    "Then retry the action. "
                                    "The action remains marked failed; any changes made "
                                    "before the failure were not automatically rolled back.",
                                    level=0,
                                )
                            else:
                                traceback.print_exc()
                                pglMessages.warning(f"Error running action {self.name}: {error}")

                    finally:
                        # Finalize tool provenance and product commitment using
                        # the original runner's scientific outcome rules.
                        recorder.close()
                        entry.actionEnvironment = recorder.exportEnvironment()
                        entry.actionInvocations = recorder.exportInvocations()

                        if self.status == pglActionStatus.FAILED:
                            for owner in inputActionables:
                                owner._recordFailedAction(entry.actionID)

                            if isinstance(result, pglActionable) and result is not self:
                                result._recordFailedAction(entry.actionID)

                        entry.update(self)

                        if self.status == pglActionStatus.SUCCESS and isinstance(result, pglActionable):
                            for owner in inputActionables:
                                for failedActionID in owner._failedActionIDs:
                                    result._recordFailedAction(failedActionID)

                            appendEntry(result)

                        else:
                            for owner in inputActionables:
                                appendEntry(owner)

                            if isinstance(result, pglActionable):
                                appendEntry(result)

                        # Preserve external-command logs even without a session.
                        if not logRecipients:
                            try:
                                entry._preserveLogs(self, folder=logFolder)
                            except Exception as error:
                                pglMessages.warning(f"Could not preserve action logs: {error}", level=1)

                if self.status == pglActionStatus.FAILED:
                    return None

                if self.status == pglActionStatus.SUCCESS:
                    if not isinstance(result, pglActionable):
                        pglMessages.warning(
                            f"Action {self.name} returned type {type(result).__name__}; "
                            "execution history is retained on the action and directly supplied input actionables.",
                            level=1,
                        )

                    # Preserve the existing retention lifecycle. This runs
                    # outside this execution's recorder, but inside its tee.
                    self._finalizeImageRetention(result)

                    try:
                        self._afterSuccess(result)
                    except Exception as error:
                        traceback.print_exc()
                        pglMessages.warning(
                            f"Action {self.name} succeeded, but presenting its results failed: "
                            f"{type(error).__name__}: {error}",
                            level=1,
                        )

                return result

        finally:
            # The capture context has exited: original streams are restored
            # and files are closed before identities are calculated.
            try:
                if entry is not None and capture.paths:
                    owners = []

                    for owner in [self, *inputActionables, *logRecipients, result]:
                        if not isinstance(owner, pglActionable): continue
                        if any(owner is existing for existing in owners): continue
                        if not any(existing is entry for existing in owner.actionHistory): continue
                        owners.append(owner)

                    try:
                        entry._preserveConsoleLogs(capture, owners)
                    except Exception as error:
                        pglMessages.warning(
                            f"Could not attach Python console logs for action {self.name}: "
                            f"{type(error).__name__}: {error}. "
                            f"Local transcripts remain at {capture.directory}.",
                            level=1,
                        )

                    # the external-command records, now final, go to an attached file rather than history
                    try:
                        entry._archiveExecutionRecords(owners, folder=logFolder)
                    except Exception as error:
                        pglMessages.warning(f"Could not move the external-command records of action {self.name} out of its history; they stay in it. {type(error).__name__}: {error}", level=1)

            finally:
                if contextToken is not None:
                    _activeActionID.reset(contextToken)

                self._executionInProgress = False
    
    def _run(self):
        '''
        Subclass overrides this function to implement the action. 
        '''
        pass
    
    def setError(self, errorString: str | None = None, e: Exception | None = None) -> None:
        # set error status
        self.status = pglActionStatus.FAILED
        
        # store the exception
        if errorString:self.error = Exception(errorString)
        if e: self.error = e
        
        # warn if both are set
        if errorString and e:
            pglMessages.warning("Both errorString and exception passed, only keeping exception", level=1)
            
        # print the error message
        pglMessages.warning(f"{self.error}",callerNameDepth=2)

    def print(self, verbose=False):
        """Print action status and optionally its configuration parameters."""
        pglMessages.print(f"Action: {self.name} status: {self.status.name}")
        if verbose:
            self.printConfiguration()
   
    def printConfiguration(self, frameworkTraits=False):
        """Print configuration traits, configure arguments, and run arguments.

        Deferred-action run arguments include scientific inputs declared by
        _estimate(), not the internal _apply() hook.
        """
        traits = self.traits()
        baseTraitNames = set(pglAction.class_traits())
        configureParameters = inspect.signature(self.configure).parameters
        runNames = self._getRunKeywordNames()

        pglMessages.printHeader("Configuration parameters")

        # Show action-specific traits, excluding framework bookkeeping.
        configurationTraits = {name: trait for name, trait in traits.items() if name not in baseTraitNames}
        for name, trait in sorted(configurationTraits.items()):
            pglMessages.print(f"{name} = {getattr(self, name)!r} | {trait.help}")

        # Also show explicitly declared configure arguments.
        explicitNames = self._getKeywordNames(self.configure)
        for name in sorted(explicitNames - set(configurationTraits)):
            parameter = configureParameters[name]
            valueText = "required" if parameter.default is inspect.Parameter.empty else repr(parameter.default)
            pglMessages.print(f"{name} = {valueText}")

        if not configurationTraits and not explicitNames:
            pglMessages.print("(No action-specific configuration parameters)")

        if runNames:
            pglMessages.printHeader("Run arguments")
            for name in sorted(runNames):
                pglMessages.print(name)

        # These remain accepted by the existing configureTraits implementation.
        if frameworkTraits:
            frameworkNames = set(traits) & baseTraitNames
            if frameworkNames:
                pglMessages.printHeader("Framework traits")
                for name in sorted(frameworkNames):
                    pglMessages.print(f"{name}: {traits[name].help}")
    
    def _captureHistorySettings(self):
        """Capture ordinary action configuration independently of runtime state.

        Pipelines override this to record their prepared execution recipe.
        Capturing ordinary defaults here is intentional provenance behavior.
        """
        frameworkTraits = set(pglAction.class_traits())
        configurationNames = [name for name, trait in self.traits().items() if name not in frameworkTraits and trait.metadata.get("serialize", True)]
        return deepcopy({name: getattr(self, name) for name in sorted(configurationNames)})

    # ==============================================================
    def _recipeDefaults(self, missing):
        """Provide values for settings added since a recipe was recorded."""
        return {name: getattr(self, name) for name in missing}

    def _normalizedRecipeSettings(self, settings):
        """Recorded settings as this action keeps them, for restoring a recipe or history: (settings, note or None).

        An action whose installed version deliberately stores a setting
        differently (e.g. leaving out data it no longer keeps) returns the
        settings in that form and a note saying what changed; restoration then
        accepts the difference and shows the note. Any other change made while
        restoring is still refused. The default changes nothing.
        """
        return settings, None

    ################################################################
    # Discover public execution arguments
    ################################################################
    def _checkPipelineRunInputs(self, path):
        """Verify that a recipe can call this action with only a session."""
        runMethod = self._estimate if isinstance(self, pglDeferredAction) else self._run
        try:
            inspect.signature(self.run).bind(session=None)
            inspect.signature(runMethod).bind(session=None)
        except TypeError as error:
            raise _pglPipelineInputError(
                f"{path} cannot replay with session=... alone: {error}. "
                "Run this action directly with its required inputs, or select a range that excludes it."
            ) from error

    # ==============================================================
    def _canStartWithoutSession(self):
        """Check whether the scientific entry point accepts an empty session."""
        runMethod = self._estimate if isinstance(self, pglDeferredAction) else self._run
        sessionParameter = inspect.signature(runMethod).parameters.get("session")
        return sessionParameter is not None and sessionParameter.default is None

    # ==============================================================
    def _getRunKeywordNames(self):
        """Return explicitly declared execution arguments.

        Ordinary actions declare scientific inputs in _run().
        Deferred actions declare them in _estimate(); their _run() method
        coordinates preparation and application through generic forwarding.

        _apply() is an internal hook, not an additional public input interface.
        """
        methods = [self.run, self._run]

        if isinstance(self, pglDeferredAction):
            methods.append(self._estimate)

        return set().union(*(self._getKeywordNames(method) for method in methods))
    
    ################################################################
    # Register this execution's named scientific product
    ################################################################
    def registerOverlay(self, role, *, session, scan=None, space=None, transform=None, shape=None, anatomyProductID=None, name=None, label=None, colormap=None, range=None, cutoff=None):
        """Declare a map of the product about to be registered that viewers can draw over scans (an overlay): registerProduct
        keeps it with the product whose matrices or files include role. Call it in _run, before that registerProduct.

        role: the matrix (metadata's matrices) or file holding the map: one value per voxel (C order) of a grid of shape, with
        frames (e.g. one per run) along a second dimension; or a NIfTI/MGH file of the grid.
        scan: the zero-based scan whose voxels it is placed by, for a map on a scan's voxels (e.g. a fit's grid); or
        space: "orig" (the voxels of the canonical anatomy's orig.mgz, e.g. FreeSurfer's or the Benson atlas's volumes) or
        "canonical" (mm in the canonical anatomy). Give one.
        transform: from the map's voxels to that space (overlay2scan, overlay2orig or overlay2canonical); None: the identity
        (the map is on the scan's or orig.mgz's own voxels).
        shape: the map's voxel grid (x, y, z); None: the scan's own for overlay2scan (as when transform is the identity), else
        the file's.
        anatomyProductID: for orig and canonical, the canonical anatomy it is on; None: the one the session is in.
        name (for menus; default role), label (for its colorbar: the quantity and its units, e.g. "Variance explained\n(R², %)";
        default name), colormap (a matplotlib name; default "hot"), range ([low, high] colored; default None: its values' 0.5th
        to 99.5th percentiles), cutoff (values below it hidden by default; default None).

        Returns the declaration (listOverlays' form). Where the map is shown follows the session's transforms when it is read
        (pglMRI.getTransform), so a scan's later setSform reaches it; only the transform from the map to that scan is recorded.

        Example:
            self.registerOverlay("ncsnr", session=session, scan=fitScan, label="Noise-ceiling signal-to-noise\n(ncsnr, ratio)")
            self.registerProduct("ncsnr", "ncsnr", session=session, metadata={..., "matrices": [declaration]})
        """
        import numpy as np

        mri = getattr(session, "mri", None)
        if mri is None: raise ValueError("Overlays are placed in a session's MRI data, and this session has none.")
        if (scan is None) == (space is None): raise ValueError("Give registerOverlay either scan (a scan index) or space (orig or canonical).")
        matrix = np.eye(4) if transform is None else np.asarray(transform, dtype=float)
        if scan is not None:
            if type(scan) is not int or not 0 <= scan < len(mri.scans): raise ValueError(f"scan must be a scan of the session (0 through {len(mri.scans) - 1}).")
            if shape is None and not np.allclose(matrix, np.eye(4)): raise ValueError("Give the map's shape when it is not on the scan's own voxels.")
            placement = {"name": "overlay2scan", "matrix": matrix.tolist(), "scanIndex": scan, "scanUUID": mri.scans[scan].uuid}
        else:
            if space not in ("orig", "canonical"): raise ValueError("space must be orig or canonical (or give scan).")
            anatomy = anatomyProductID or mri._canonicalProductIDs().get("anatomy")
            if anatomy is None: raise ValueError(f"The session is in no canonical anatomy, so a map in {space} space cannot be placed: give anatomyProductID.")
            placement = {"name": f"overlay2{space}", "matrix": matrix.tolist(), "anatomyProductID": anatomy}
        declaration = {"role": role, "name": name, "label": label, "colormap": colormap, "range": None if range is None else [float(value) for value in range],
                       "cutoff": None if cutoff is None else float(cutoff), "transform": placement, "shape": None if shape is None else [int(size) for size in shape]}
        declaration = pglDerivedProduct._checkOverlays([declaration], roles={role})[0]
        self._pendingOverlays = [overlay for overlay in getattr(self, "_pendingOverlays", []) if overlay["role"] != role] + [declaration]
        return deepcopy(declaration)

    def registerProduct(self, name, kind, *, session, files=None, inputProductIDs=None, metadata=None, invocationIDs=None, supersedesProductID=None, productID=None, label=None, overlays=None):
        """Register an output using already attached session payloads.

        Called inside scientific execution after output validation/attachment.

        files maps artifact roles to session.derivedFiles attachment names.
        Input file identities are copied from registered attachment records.
        This method does not rehash files.

        supersedesProductID:
            Optional exact ID of the current committed version of this name.
            Registers a replacement without modifying the historical product.
            The replacement becomes current only if this action succeeds.

        A replacement must retain the previous product's name and kind.
        Its predecessor is automatically recorded as an exact dependency.

        productID:
            Optional preallocated canonical UUID for complete metadata/payload
            preparation before registration. None generates a fresh UUID.
            Must not occur in destination history, including failed attempts.

        label:
            A readable title of what it holds, shown in listings such as the
            database viewer's history. None: the action's outputLabel trait,
            if it has one (settable, like outputName, which stays the name
            session.getProduct() selects it by).

        overlays:
            The maps it holds that viewers can draw over scans
            (pglDerivedProduct.listOverlays has their form), usually made
            with registerOverlay before this call: each names one of its
            matrices (metadata's matrices) or files by role, and the
            transform from its voxels to a scan's, orig.mgz's or canonical
            space. None: those registerOverlay made for its roles, else
            those declared for its kind (pglDerivedProduct.declareOverlays).
            Kept in its metadata's overlays.

        Named product supersession is distinct from an MRI image replacement.
        Image replacement associations are declared explicitly in metadata.

        This method does not merge scientific records or request confirmation.
        The owning scientific action must prepare the complete replacement.
        """
        from uuid import UUID, uuid4

        from .pglExternalTools import getExecutionRecorder

        recorder = getExecutionRecorder()

        if (
            not getattr(self, "_executionInProgress", False)
            or recorder is None
            or not self.actionHistory
            or recorder.actionID != self.actionHistory[-1].actionID
        ):
            raise RuntimeError("registerProduct() must be called by its owning action during execution.")

        if not isinstance(session, pglActionable) or not hasattr(session, "derivedFiles"):
            raise TypeError("Product payloads require a session with derivedFiles.")

        # Allocate before validation so the same identity is checked against
        # history and passed unchanged to the execution recorder.
        if productID is None:
            productID = str(uuid4())
        else:
            if not isinstance(productID, str):
                raise TypeError("productID must be a canonical UUID string or None.")
            try:
                canonicalID = str(UUID(productID))
            except (ValueError, AttributeError):
                raise ValueError("productID must be a canonical UUID string.") from None
            if canonicalID != productID:
                raise ValueError("productID must use canonical lowercase UUID formatting.")

        if any(
            record.get("productID") == productID
            for entry in session.actionHistory
            for record in entry.actionProducts
        ):
            raise ValueError("productID already occurs in destination history.")

        # Include previous attempts made by a reused action instance.
        if any(
            record.get("productID") == productID
            for entry in self.actionHistory
            for record in entry.actionProducts
        ):
            raise ValueError("productID already occurs in this action's history.")

        files = {} if files is None else files
        metadata = {} if metadata is None else deepcopy(metadata)
        inputProductIDs = [] if inputProductIDs is None else deepcopy(inputProductIDs)

        if type(files) is not dict:
            raise TypeError("files must map artifact roles to attachment names.")
        if type(metadata) is not dict:
            raise TypeError("metadata must be a dictionary.")
        if type(inputProductIDs) is not list:
            raise TypeError("inputProductIDs must be a list.")
        if any(not isinstance(identifier, str) or not identifier.strip() for identifier in inputProductIDs):
            raise ValueError("Input product identities must be nonblank strings.")
        if len(set(inputProductIDs)) != len(inputProductIDs):
            raise ValueError("Input product identities must not contain duplicates.")
        if productID in inputProductIDs:
            raise ValueError("A product cannot identify itself as an upstream input.")

        # Revision links are framework-owned. Callers supply the predecessor
        # through supersedesProductID, not through arbitrary metadata.
        if "_productRevision" in metadata:
            raise ValueError("Use supersedesProductID rather than supplying _productRevision metadata.")

        existing = [
            record
            for entry in session.actionHistory
            if entry.actionStatus == pglActionStatus.SUCCESS
            for record in entry.actionProducts
            if record.get("recordStatus") == "committed"
            and record.get("name") == name
        ]

        previousSelector = None

        if supersedesProductID is None:
            if existing:
                raise ValueError(
                    f"Product {name!r} already exists. Explicitly supersede its "
                    "current version or choose another outputName."
                )

        else:
            if not isinstance(supersedesProductID, str) or not supersedesProductID.strip():
                raise ValueError("supersedesProductID must be a nonblank string or None.")

            # Resolve the current named version, not just any historical record.
            current = pglProductSelector(name, kind=kind)._resolve(session)
            if current.productID != supersedesProductID:
                raise ValueError(
                    f"Product {name!r} has changed or the supplied predecessor is "
                    "not its current committed version."
                )

            previousSelector = pglProductSelector(productID=supersedesProductID, kind=kind)
            metadata["_productRevision"] = {
                "schemaVersion": 1,
                "supersedesProductID": supersedesProductID,
            }
            if supersedesProductID not in inputProductIDs:
                inputProductIDs.append(supersedesProductID)

        artifacts = {}

        for role, attachmentName in files.items():
            if not isinstance(role, str) or not role.strip():
                raise ValueError("Artifact roles must be nonblank strings.")
            if not isinstance(attachmentName, str) or not attachmentName.strip():
                raise ValueError("Artifact names must be nonblank strings.")

            attachment = session.derivedFiles.get(attachmentName)
            if attachment is None:
                raise ValueError(f"Product attachment {attachmentName!r} is not registered.")

            artifacts[role] = {
                "attachmentName": attachmentName,
                "sha256": attachment["sha256"],
                "size_bytes": attachment["size_bytes"],
            }

        # the maps it holds that viewers draw over scans: as given, else as its kind declares them
        if "overlays" in metadata: raise ValueError("Give overlays with overlays=, not in metadata.")
        roles = set(artifacts) | {item.get("role") for item in metadata.get("matrices", []) if isinstance(item, dict)}
        if overlays is None:
            pending = getattr(self, "_pendingOverlays", [])
            overlays = [overlay for overlay in pending if overlay["role"] in roles]
            self._pendingOverlays = [overlay for overlay in pending if overlay["role"] not in roles]
            if not overlays: overlays = pglDerivedProduct._declaredOverlays({"kind": kind, "metadata": metadata, "artifacts": artifacts})
        overlays = pglDerivedProduct._checkOverlays(overlays, roles=roles)
        if overlays: metadata["overlays"] = overlays

        # Record the exact predecessor as consumed, preserving dependency
        # provenance even if later scientific execution fails.
        if previousSelector is not None: previousSelector.resolve(session)

        return recorder.registerProduct(
            name,
            kind,
            artifacts=artifacts,
            inputProductIDs=inputProductIDs,
            metadata=metadata,
            invocationIDs=invocationIDs,
            productID=productID,
            label=label if label is not None else (getattr(self, "outputLabel", None) or None),
        )
        
    ################################################################
    # Optional presentation after successful execution
    ################################################################
    def _afterSuccess(self, result):
        """Perform optional presentation after history/products are committed.

        Called only when scientific execution completed successfully.
        Ordinary actions need not override this hook.

        Use for plots or presentation of already-validated results.
        Do not perform scientific processing, register products, mutate
        scientific contents, or launch recorded tool commands here.

        Scientific validation belongs inside _run()/_estimate()/_apply().
        Ordinary hook errors warn at level=1 without changing scientific
        SUCCESS. KeyboardInterrupt/SystemExit still propagate.

        The hook's return value is ignored.
        """
        pass
    
    def _finalizeImageRetention(self, result):
        """Release eligible image attachments after successful history commit.

        Separate from _afterSuccess(), which is presentation-only.

        Acts only when this execution committed image replacement declarations.
        Limits cleanup to acquisitions replaced by THIS execution. Historical
        stages of other scans are protected for this call.

        keepIntermediates=True skips automatic release. Persistent stage pins
        always remain protected by the MRI retention implementation.

        Scientific success is not revoked by an ordinary retention failure.
        Validation failures leave attachments unchanged and produce a warning.
        Unexpected observer errors during assignment may occur after attachment
        replacement; no general rollback of observer side effects is claimed.

        Does not delete files, close readers, mutate historical products, or
        alter saved checkpoints. Nested execution defers cleanup rather than
        releasing data while an enclosing action remains active.
        """
        from .pglExternalTools import getExecutionRecorder
        from .pglSession import pglSession

        if self.status != pglActionStatus.SUCCESS or self.keepIntermediates:
            return
        if not self.actionHistory:
            return

        entry = self.actionHistory[-1]
        replacementProducts = [
            record
            for record in entry.actionProducts
            if record.get("recordStatus") == "committed"
            and "imageReplacements" in record.get("metadata", {})
        ]
        if not replacementProducts:
            return

        try:
            if not isinstance(result, pglSession) or result.mri is None:
                raise ValueError("Image replacement actions must return their owning MRI session.")

            if all(existing is not entry for existing in result.actionHistory):
                raise ValueError("The producing execution has not been attached to the returned session.")

            # An enclosing recorder means this is a nested action. Its caller
            # may still need older arrays or may fail; do not clean up early.
            if getExecutionRecorder() is not None:
                pglMessages.warning(
                    "Automatic image retention was deferred because an enclosing "
                    "action is still executing. Intermediates remain attached.",
                    level=1,
                )
                return

            mri = result.mri
            if mri._getSession() is not result:
                raise ValueError("MRI ownership differs from the returned session.")

            # Reuse complete committed-declaration validation before reading
            # stage associations or deciding which attachments may be released.
            stages, bindings = mri._getCommittedImageStages()
            productIDs = {record["productID"] for record in replacementProducts}
            affectedScans = {
                stage["scanUUID"]
                for stage in stages
                if bindings[stage["stageID"]]["productID"] in productIDs
            }

            if not affectedScans:
                raise ValueError("Committed replacement products declare no resolvable image stages.")

            # The public retention operation spans the MRI collection. Protect
            # attached historical stages belonging to unaffected acquisitions.
            # Already-released stages must not be passed as requested keep IDs.
            keepStageIDs = [
                stage["stageID"]
                for stage in stages
                if stage["scanUUID"] not in affectedScans
                and stage["matrixName"] in mri.dataMatrices
            ]

            released = mri.releaseImageIntermediates(keepStageIDs=keepStageIDs)
            count = len(released["releaseMatrixNames"])

            if count:
                statusOutput(
                    f"Released {count} superseded MRI image attachment(s). "
                    "Pinned stages, current images, cache files, and saved checkpoints are preserved."
                )

        except Exception as error:
            pglMessages.warning(
                f"Action {self.name} succeeded, but automatic image retention "
                f"could not complete: {type(error).__name__}: {error}. "
                "Inspect MRI attachments before saving; no payload files were deleted.",
                level=1,
            )

    @classmethod
    def displayProduct(cls, product, **options):
        """Default saved-product presentation; subclasses may extend with super().

        Uses installed display code, never executes saved source, and does not
        instantiate/configure actions or run scientific processing.
        """
        if product.kind in ("rigidMotion", "runAlignment") and "role" not in options:
            from .pglMRI import pglMRITransforms
            adapter = {
                "rigidMotion": pglMRITransforms.displayMotionProduct,
                "runAlignment": pglMRITransforms.displayRunAlignmentProduct,
            }[product.kind]
            return adapter(product, **options)

        return product.displayArtifacts(**options)

    # ==============================================================
    @classmethod
    def productViewers(cls, product):
        """The outside viewers a product of this action opens in (pglDerivedProduct.viewers); none by default."""
        return []

    # ==============================================================
    @classmethod
    def openProduct(cls, product, viewer, *, session, cacheDirectory=None):
        """Open product (of session) in viewer, one of productViewers(product) (pglDerivedProduct.openIn)."""
        raise ValueError(f"{cls.__name__} has no outside viewer.")

########################
# class pglDeferredAction
########################
class pglDeferredAction(pglAction):
    """Action with distinct preparation and application phases.

    Subclasses implement:
        _estimate(...):
            Prepare or estimate operations, register their products, and
            return the scientific working object.

        _apply(prepared):
            Apply this execution's explicitly identified operations and
            return the resulting scientific working object.

    Subclasses should not override _run(): it coordinates these phases.

    Default behavior estimates and applies.
    deferApply=True estimates/registers without application.

    Deferral is a persistent action-specific setting, so pipeline copies,
    serialization, and history extraction retain it through existing code.

    A run-time override is captured as the effective configuration for that
    execution, then the action's configured default is restored.

    No MRI-specific behavior is implemented here. Subclasses are responsible
    for explicit product dependencies, geometry validation, and output
    publication. Application must never search for arbitrary pending products.

    This base does not implement a public apply() operation. Applying products
    later belongs to a separate recorded action with explicit inputs.
    """

    deferApply = Bool(False, help="Prepare operations without applying them; False prepares and applies.")

    ################################################################
    # Run using the effective application policy
    ################################################################
    def run(self, *args, deferApply=None, **kwargs):
        """Prepare and optionally apply, using the ordinary action runner.

        deferApply=None uses the configured trait value.
        An explicit Boolean overrides it for this execution only.

        The effective value is present before history captures actionSettings.
        Restoring the configured default afterward does not modify history.

        Invalid overrides warn and return None before scientific execution.
        Ordinary scientific exceptions are handled by pglAction.run().
        KeyboardInterrupt and SystemExit propagate after bookkeeping.
        """
        if getattr(self, "_executionInProgress", False):
            pglMessages.warning(
                f"Action {self.name} is already running. Use another action instance."
            )
            return None

        if deferApply is not None and type(deferApply) is not bool:
            pglMessages.warning("deferApply must be True, False, or None.")
            return None

        configuredDefault = self.deferApply
        self.__dict__.pop("_executionApplication", None)

        try:
            if deferApply is not None:
                self.deferApply = deferApply

            return super().run(*args, **kwargs)

        finally:
            # The history entry has its own configuration/outcome snapshots.
            # Runtime phase state must not leak into the next attempt.
            self.__dict__.pop("_executionApplication", None)
            self.deferApply = configuredDefault

    ################################################################
    # Coordinate preparation and application
    ################################################################
    def _run(self, *args, **kwargs):
        """Run the two phases without creating nested action executions."""
        self._executionApplication = {
            "schemaVersion": 1,
            "deferApply": self.deferApply,
            "preparationStatus": "running",
            "applicationStatus": "notStarted",
        }

        try:
            prepared = self._estimate(*args, **kwargs)
        except BaseException:
            self._executionApplication["preparationStatus"] = "failed"
            raise

        if self.status == pglActionStatus.FAILED or self.error is not None:
            self._executionApplication["preparationStatus"] = "failed"
            return prepared

        if self.status == pglActionStatus.SKIPPED:
            self._executionApplication["preparationStatus"] = "skipped"
            return prepared

        if not isinstance(prepared, pglActionable) or isinstance(prepared, pglAction):
            self._executionApplication["preparationStatus"] = "failed"
            raise TypeError("_estimate() must return a scientific pglActionable, not an action or None.")

        self._executionApplication["preparationStatus"] = "success"

        if self.deferApply:
            self._executionApplication["applicationStatus"] = "pending"
            return prepared

        self._executionApplication["applicationStatus"] = "running"

        try:
            applied = self._apply(prepared)
        except BaseException:
            self._executionApplication["applicationStatus"] = "failed"
            raise

        if self.status == pglActionStatus.FAILED or self.error is not None:
            self._executionApplication["applicationStatus"] = "failed"
            return applied

        if self.status == pglActionStatus.SKIPPED:
            self._executionApplication["applicationStatus"] = "skipped"
            return applied

        if not isinstance(applied, pglActionable) or isinstance(applied, pglAction):
            self._executionApplication["applicationStatus"] = "failed"
            raise TypeError("_apply() must return a scientific pglActionable, not an action or None.")

        self._executionApplication["applicationStatus"] = "applied"
        return applied

    ################################################################
    # Scientific preparation hook
    ################################################################
    def _estimate(self, *args, **kwargs):
        """Subclasses estimate/register operations and return a working object."""
        raise NotImplementedError(f"{type(self).__name__} must implement _estimate().")

    ################################################################
    # Scientific application hook
    ################################################################
    def _apply(self, prepared):
        """Subclasses apply explicitly identified operations to prepared."""
        raise NotImplementedError(f"{type(self).__name__} must implement _apply().")
                    
class pglActionCollection:
    """Container for nested action classes, with discoverable help.

    color is the color the viewers draw its actions' boxes (pucks) in: the
    border, filled with a dark tint of it. A collection sets its own (e.g.
    color = "#3a9e8f"); else it is this default purple.
    """
    color = "#7d6bb0"

    # ==============================================================
    @staticmethod
    def _colorOf(module, qualname):
        """The color of an action's boxes, from its class's module and qualified name (as history records them:
        pglActionHistory.actionCode): its collection's color; pipelines' (pglPipeline.color) for a pipeline, or a step running
        a saved one (pglPipelineReference); else the default (pglActionCollection.color). Of modules not imported yet, only PGL's
        own action modules (pglActions*) are imported, as recipes do (pglPipeline._resolveActionClass)."""
        import sys
        from importlib import import_module
        if isinstance(module, str) and module not in sys.modules and module.rpartition(".")[0] == __package__ and module.rpartition(".")[2].startswith("pglActions"):
            try:
                import_module(module)
            except Exception:
                pass  # drawn in the default color
        owner = sys.modules.get(module) if isinstance(module, str) else None
        for part in (qualname or "").split("."):
            owner = vars(owner).get(part) if owner is not None and hasattr(owner, "__dict__") else None
            if not isinstance(owner, type): continue
            if issubclass(owner, pglActionCollection): return owner.color
            if issubclass(owner, (pglPipeline, pglPipelineReference)): return pglPipeline.color
        # recorded when it was not in a collection (an action since moved into one): the module's collection that has it now
        module = sys.modules.get(module) if isinstance(module, str) else None
        name = (qualname or "").rpartition(".")[2]
        for value in vars(module).values() if module is not None else ():
            if isinstance(value, type) and issubclass(value, pglActionCollection) and isinstance(vars(value).get(name), type) and issubclass(vars(value)[name], pglAction): return value.color
        return pglActionCollection.color
    # ==============================================================
    @classmethod
    def _actionGroups(cls):
        """The collection's actions, in the order defined, grouped under their headers (_actionHeader_ markers): [(header or None, [(name, actionClass), ...]), ...]."""
        import inspect

        # Collect inherited definitions first, then apply subclass overrides.
        members = {}
        for base in reversed(cls.__mro__):
            for name, value in vars(base).items():
                if name in members:
                    del members[name]
                members[name] = value

        # Header markers divide subsequent actions into groups.
        groups = []
        groupHeader = None
        groupActions = []

        for name, value in members.items():
            if name.startswith("_actionHeader_") and isinstance(value, str):
                if groupActions:
                    groups.append((groupHeader, groupActions))
                groupHeader = value
                groupActions = []
            elif inspect.isclass(value) and issubclass(value, pglAction) and value is not pglAction:
                groupActions.append((name, value))

        if groupActions:
            groups.append((groupHeader, groupActions))
        return groups

    # ==============================================================
    @staticmethod
    def _collections():
        """Every action collection: PGL's (its pglActions* modules, imported here) and any others already imported, by class name."""
        import importlib

        for path in sorted(Path(__file__).parent.glob("pglActions*.py")):
            try:
                importlib.import_module(f"{__package__}.{path.stem}")
            except Exception as error:
                pglMessages.warning(f"Could not load the actions in {path.stem}: {error}", level=1)
        found, pending = {}, list(pglActionCollection.__subclasses__())
        while pending:
            collection = pending.pop()
            found.setdefault(collection.__name__, collection)
            pending.extend(collection.__subclasses__())
        return dict(sorted(found.items(), key=lambda item: item[0].casefold()))

    @classmethod
    def help(cls, *args, **kwargs):
        """Alias for print(), forwarding all arguments unchanged."""
        return cls.print(*args, **kwargs)
    
    @classmethod
    def print(cls, actionName=None, verbose=False, alphabetical=False):
        """Print grouped actions, or full information for one named action."""
        import inspect

        if actionName is not None and not isinstance(actionName, str):
            pglMessages.warning("actionName must be a string or None.", level=2)
            return

        frameworkTraits = set(pglAction.class_traits())
        groups = cls._actionGroups()

        # Selecting an action always enables full information.
        if actionName is not None:
            availableNames = [name for _, actions in groups for name, _ in actions]
            if actionName not in availableNames:
                pglMessages.warning(f"No action named {actionName!r} in {cls.__name__}. Available actions: {', '.join(availableNames) or '(none)'}.", level=2)
                return

            groups = [(header, [(name, actionClass) for name, actionClass in actions if name == actionName]) for header, actions in groups]
            groups = [(header, actions) for header, actions in groups if actions]
            verbose = True

        if not groups:
            pglMessages.print("No actions defined.")
            return

        for groupHeader, actions in groups:
            if groupHeader is not None:
                pglMessages.printHeader(groupHeader)

            if alphabetical:
                actions = sorted(actions, key=lambda item: item[0])

            for actionIndex, (name, actionClass) in enumerate(actions):
                documentation = inspect.cleandoc(actionClass.__doc__ or "")
                description = " ".join(documentation.split("\n\n", 1)[0].split()) or "No description available."

                if verbose and actionIndex:
                    pglMessages.print()

                if actionName is not None:
                    pglMessages.print(f"{name}:")
                    for line in (documentation or "No description available.").splitlines():
                        pglMessages.print(f"  {line}")
                else:
                    pglMessages.print(f"{name}: {description}")

                if not verbose:
                    continue

                configurationTraits = {traitName: trait for traitName, trait in actionClass.class_traits().items() if traitName not in frameworkTraits}

                if configurationTraits:
                    pglMessages.print("  Configuration traits:")
                    for traitName, trait in sorted(configurationTraits.items()):
                        defaultText = repr(trait.default_value)
                        helpText = trait.help or "No help available."
                        pglMessages.print(f"    {traitName} ({type(trait).__name__}, default={defaultText}): {helpText}")

                hasArguments = False
                seenRunArguments = set()

                for methodName in ("configure", "run", "_estimate" if issubclass(actionClass, pglDeferredAction) else "_run"):
                    method = getattr(actionClass, methodName)
                    arguments = []

                    for parameterName, parameter in inspect.signature(method).parameters.items():
                        if parameterName in ("self", "cls"):
                            continue
                        if parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                            continue

                        if methodName in ("run", "_run"):
                            if parameterName in seenRunArguments:
                                continue
                            seenRunArguments.add(parameterName)

                        valueText = "required" if parameter.default is inspect.Parameter.empty else f"default={parameter.default!r}"
                        annotationText = "" if parameter.annotation is inspect.Parameter.empty else f", type={inspect.formatannotation(parameter.annotation)}"
                        positionalText = ", positional-only" if parameter.kind is inspect.Parameter.POSITIONAL_ONLY else ""
                        arguments.append(f"    {parameterName}: {valueText}{annotationText}{positionalText}")

                    if arguments:
                        hasArguments = True
                        heading = "Configure arguments" if methodName == "configure" else "Run arguments"
                        pglMessages.print(f"  {heading}:")
                        for argument in arguments:
                            pglMessages.print(argument)

                if not configurationTraits and not hasArguments:
                    pglMessages.print("  No action-specific parameters.")
                    
########################
# Pipeline recipe metadata
########################
class _pglPipelineInputError(TypeError):
    """A selected action requires execution inputs beyond a session."""


class _pglPipelineDocument(pglSerialize):
    """Round-trip recipe metadata before applying action compatibility rules."""

    # ==============================================================
    @classmethod
    def fromJSONdict(cls, data, type="all", filename=None):
        document = cls()
        document.data = data
        return document

    # ==============================================================
    def toJSONdict(self, type="all"):
        return self.data


########################
# pglPipeline
########################
class pglPipeline(pglAction):
    """An editable recipe containing independently configured actions.

    Step numbers are zero-based current positions.
    Step keys are stable identities retained when steps move or are configured.

    Nested pipelines are single steps unless insertion explicitly requests
    expansion. Editing never runs actions or calls interactive configuration.

    Execution, history extraction, and persistence are connected separately.
    """

    actions = List(Instance(pglAction), help="Ordered configured actions")
    stepKeys = List(Unicode(), help="Stable identities corresponding to actions")
    description = Unicode(default_value=None, allow_none=True, help="Description of this recipe")
    pipelineID = Int(default_value=None, allow_none=True, help="Stable ID in the database pipeline catalog").tag(serialize=False)
    stepSources = Dict(default_value={}, help="Original execution identity and source snapshot keyed by recipe step key")
    replayInput = Dict(default_value={}, help="Recorded checkpoint input and its history boundary")
    # the color the viewers draw pipelines' boxes in, and steps that run a saved pipeline (pglPipelineReference)
    color = "#cdaa3c"

    def __init__(self, actions=None, *, name=None, description=None):
        """Construct a recipe, copying supplied actions without execution."""
        super().__init__()

        if name is not None:
            self._validatePipelineName(name)
            self.name = name

        if description is not None and (not isinstance(description, str) or "\x00" in description):
            raise ValueError("description must be a string without NUL, or None.")

        self.description = description

        if actions is not None:
            if not isinstance(actions, (list, tuple)):
                raise TypeError("actions must be a list or tuple of configured actions.")

            # Build the entire collection before installing anything.
            copies = [self._copyConfiguredAction(action) for action in actions]
            self.actions = copies
            self.stepKeys = [str(uuid4()) for action in copies]

        self.status = pglActionStatus.CONFIGURED

    @staticmethod
    def _validatePipelineName(name):
        """Require a usable display name."""
        if not isinstance(name, str) or not name.strip() or "\x00" in name:
            raise ValueError("Pipeline name must be a nonempty string without NUL.")

    @staticmethod
    def _configurationNames(action):
        """Return persistent action-specific configuration trait names.

        Framework bookkeeping and explicitly nonserialized runtime traits are
        not scientific configuration. Dynamic configuration defaults are
        deliberately captured when constructing a configured recipe.
        """
        frameworkNames = set(pglAction.class_traits())
        return sorted(name for name, trait in action.traits().items() if name not in frameworkNames and trait.metadata.get("serialize", True))

    # ==============================================================
    @staticmethod
    def _validateCompatibility(compatibility, skipMissingActions=False):
        if compatibility not in ("loose", "strict"):
            raise ValueError("compatibility must be 'loose' or 'strict'.")
        if type(skipMissingActions) is not bool:
            raise TypeError("skipMissingActions must be a boolean.")

    # ==============================================================
    @classmethod
    def _restoreActionSettings(cls, action, settings, *, compatibility, path):
        """Fill newly added settings in loose mode and validate recorded values. Retired settings (pglAction._retiredSettings)
        recorded by older versions, which the action no longer has, are dropped."""
        expected = set(cls._configurationNames(action))
        retired = set(getattr(action, "_retiredSettings", ())) & (settings.keys() - expected)
        if retired: settings = {name: value for name, value in settings.items() if name not in retired}
        missing = sorted(expected - settings.keys())
        unknown = sorted(settings.keys() - expected)
        if unknown or (missing and compatibility == "strict"):
            raise ValueError(f"{path}: action settings differ. Missing={missing}, removed or unsupported={unknown}. Edit the recipe or use a compatible action version.")
        try:
            action.configureTraits(**deepcopy(settings))
            if missing:
                action.configureTraits(**action._recipeDefaults(missing))
        except Exception as error:
            raise ValueError(f"{path}: could not restore recorded settings: {error}") from error
        restored = {name: getattr(action, name) for name in settings}
        # as the installed action keeps them (e.g. loadFlywheel keeps only file pins): that difference is expected
        normalized, note = action._normalizedRecipeSettings(deepcopy(settings))
        if cls._metadataText(restored) != cls._metadataText(normalized):
            raise ValueError(f"{path}: installed action changed the supplied settings during restoration.")
        if note and cls._metadataText(normalized) != cls._metadataText(settings): pglMessages.warning(f"{path}: {note}", level=1)
        if missing:
            defaults = ", ".join(f"{name}={getattr(action, name)!r}" for name in missing)
            pglMessages.warning(f"{path}: using current defaults for added settings ({defaults}).", level=1)
            action._defaultedRecipeSettings = set(missing)

    # ==============================================================
    @staticmethod
    def _metadataText(value):
        """Compare settings through the shared strict metadata representation."""
        import json
        from types import SimpleNamespace

        encoded = pglSerialize.toJSON(SimpleNamespace(value=value), strict=True)
        return json.dumps(json.loads(encoded), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def _copyConfiguredAction(cls, action, activeObjects=None):
        """Copy configuration into a fresh action without interactive configure.

        Nested recipes receive fresh step keys while retaining independently
        copied associations with the historical executions they came from.
        """
        if not isinstance(action, pglAction):
            raise TypeError("Pipeline steps must be pglAction instances.")

        activeObjects = set() if activeObjects is None else activeObjects
        objectID = id(action)

        if objectID in activeObjects:
            raise ValueError("A pipeline cannot contain a recursive action structure.")

        activeObjects.add(objectID)

        try:
            if isinstance(action, pglPipeline):
                if type(action) is not pglPipeline:
                    raise TypeError("Pipeline subclass copying requires an explicit recipe adapter.")

                action._validateStructure()
                copied = pglPipeline(name=action.name, description=action.description)
                copied.version = action.version
                copied.actions = [cls._copyConfiguredAction(child, activeObjects) for child in action.actions]
                copied.stepKeys = [str(uuid4()) for child in copied.actions]
                copied.stepSources = {newKey: deepcopy(action.stepSources[oldKey]) for oldKey, newKey in zip(action.stepKeys, copied.stepKeys) if oldKey in action.stepSources}
                copied._compatibility = getattr(action, "_compatibility", "loose")
                return copied

            if action.status not in (pglActionStatus.CONFIGURED, pglActionStatus.SUCCESS, pglActionStatus.FAILED, pglActionStatus.SKIPPED):
                raise ValueError(f"Action {action.name!r} must be configured and not running before it can be inserted.")

            settings = deepcopy({name: getattr(action, name) for name in cls._configurationNames(action)})
            copied = type(action)()
            copied.configureTraits(**settings)
            copied.name = action.name
            copied.version = action.version
            copied.error = None
            copied.actionHistory = []
            copied._failedActionIDs = []
            copied._checkpointBaseline = {}
            copied.status = pglActionStatus.CONFIGURED
            copied._defaultedRecipeSettings = getattr(action, "_defaultedRecipeSettings", set()).copy()
            return copied

        finally:
            activeObjects.remove(objectID)

    def _validateStructure(self):
        """Validate recipe bookkeeping without inspecting scientific payloads."""
        if len(self.actions) != len(self.stepKeys):
            raise ValueError("Pipeline action/step-key counts differ. Use the editing methods rather than directly changing the action list.")

        if any(not isinstance(key, str) or not key for key in self.stepKeys):
            raise ValueError("Pipeline step keys must be nonempty strings.")

        if len(set(self.stepKeys)) != len(self.stepKeys):
            raise ValueError("Pipeline step keys must be unique within a pipeline.")

        if set(self.stepSources) - set(self.stepKeys):
            raise ValueError("Pipeline source metadata refers to nonexistent steps.")
    
    def _requireEditable(self):
        """Do not edit a recipe while that pipeline is executing."""
        if getattr(self, "_executionInProgress", False):
            raise RuntimeError("Cannot edit a pipeline while it is running.")

        self._validateStructure()

    def _resolveStep(self, selector):
        """Resolve a current position or unique exact action name."""
        self._validateStructure()

        if type(selector) is int:
            if not 0 <= selector < len(self.actions):
                raise IndexError(f"Pipeline step {selector} is out of range; this pipeline has {len(self.actions)} steps.")

            return selector

        if not isinstance(selector, str):
            raise TypeError("An action selector must be a zero-based integer or an action name.")

        matches = [index for index, action in enumerate(self.actions) if action.name == selector]

        if not matches:
            available = ", ".join(f"[{index}] {action.name}" for index, action in enumerate(self.actions))
            raise ValueError(f"No action named {selector!r}. Available steps: {available or '(none)'}.")

        if len(matches) > 1:
            available = ", ".join(f"[{index}] {self.actions[index].name}" for index in matches)
            raise ValueError(f"Action name {selector!r} is ambiguous: {available}. Use the displayed step number.")

        return matches[0]

    def get(self, selector):
        """Return a step belonging to this working pipeline.

        Nested edits through this object change this pipeline's nested recipe,
        not the original pipeline from which it was copied.
        """
        return self.actions[self._resolveStep(selector)]

    def configure(self, selector=None, **kwargs):
        """Edit one step's configuration without executing custom configure().

        pipeline.configure() marks this recipe configured.
        pipeline.configure(selector, **settings) updates a selected step.

        Only declared persistent action-specific traits can be changed here.
        Interactive configure arguments are not replayable configuration;
        their resulting trait values must be edited instead.

        Configure nested children through pipeline.get(selector).configure(...).
        """
        self._requireEditable()

        if selector is None:
            if kwargs:
                raise TypeError("Specify an action number or name when editing step configuration.")

            self.status = pglActionStatus.CONFIGURED
            return self

        index = self._resolveStep(selector)
        action = self.actions[index]

        if isinstance(action, pglPipeline):
            raise TypeError("Configure a nested pipeline's steps through pipeline.get(selector).configure(childSelector, **settings).")

        validNames = set(self._configurationNames(action))
        unknownNames = set(kwargs) - validNames

        if unknownNames:
            raise TypeError(f"Unknown or nonpersistent configuration for {action.name!r}: {', '.join(sorted(unknownNames))}. Available settings: {', '.join(sorted(validNames)) or '(none)'}.")

        if not kwargs:
            return self

        # Validate on an independent candidate. A trait validation failure must
        # not leave half the requested settings installed on the current step.
        candidate = self._copyConfiguredAction(action)
        candidate.configureTraits(**deepcopy(kwargs))
        candidate._defaultedRecipeSettings.difference_update(kwargs)
        candidate.status = pglActionStatus.CONFIGURED

        actions = list(self.actions)
        actions[index] = candidate
        self.actions = actions

        # The configured step keeps its identity and position.
        self.status = pglActionStatus.CONFIGURED
        return self

    def insert(self, action, *, before=None, after=None, expand=False):
        """Insert independent configured copies, retaining source associations.

        Nested pipelines remain one step unless expand=True.
        Expansion copies immediate children only.
        """
        self._requireEditable()

        if type(expand) is not bool:
            raise ValueError("expand must be a boolean.")

        if before is not None and after is not None:
            raise ValueError("Supply before or after, not both.")

        if action is self:
            raise ValueError("A pipeline cannot insert itself.")

        if before is not None:
            destination = self._resolveStep(before)
        elif after is not None:
            destination = self._resolveStep(after) + 1
        else:
            destination = len(self.actions)

        if expand:
            if not isinstance(action, pglPipeline):
                raise TypeError("expand=True requires a pipeline.")

            action._validateStructure()
            sources = list(action.actions)
        else:
            sources = [action]

        copies = [self._copyConfiguredAction(source) for source in sources]

        if not copies:
            return self

        keys = [str(uuid4()) for copied in copies]
        sourceMetadata = dict(self.stepSources)

        if expand:
            for oldKey, newKey in zip(action.stepKeys, keys):
                if oldKey in action.stepSources:
                    sourceMetadata[newKey] = deepcopy(action.stepSources[oldKey])

        self.actions = [*self.actions[:destination], *copies, *self.actions[destination:]]
        self.stepKeys = [*self.stepKeys[:destination], *keys, *self.stepKeys[destination:]]
        self.stepSources = sourceMetadata
        self.status = pglActionStatus.CONFIGURED
        return self

    def delete(self, selector):
        """Remove a working-recipe step and its source association."""
        self._requireEditable()
        index = self._resolveStep(selector)
        removedKey = self.stepKeys[index]

        self.actions = [*self.actions[:index], *self.actions[index + 1:]]
        self.stepKeys = [*self.stepKeys[:index], *self.stepKeys[index + 1:]]
        self.stepSources = {key: value for key, value in self.stepSources.items() if key != removedKey}
        self.status = pglActionStatus.CONFIGURED
        return self

    def move(self, selector, *, before=None, after=None):
        """Move a step while retaining its identity and configured object.

        Resolve both selectors against the original list before removing
        anything. Moving relative to itself is a no-op.
        """
        self._requireEditable()

        if (before is None) == (after is None):
            raise ValueError("Supply exactly one of before or after.")

        source = self._resolveStep(selector)
        target = self._resolveStep(before if before is not None else after)

        if source == target:
            return self

        pairs = list(zip(self.actions, self.stepKeys))
        moving = pairs.pop(source)

        # Removing a preceding source shifts the original target left.
        targetAfterRemoval = target - 1 if source < target else target
        destination = targetAfterRemoval if before is not None else targetAfterRemoval + 1
        pairs.insert(destination, moving)

        self.actions = [action for action, key in pairs]
        self.stepKeys = [key for action, key in pairs]
        self.status = pglActionStatus.CONFIGURED
        return self

    # ++++++++++++++++++++++++++++++ print ++++++++++++++++++++++++++++++++++
    def print(self, actionIndex=None, *, verbose=False):
        """List recipe steps or inspect one step, like history().

        print():
            Numbered step list, including nested pipelines. Numbers are
            local to each pipeline level.

        print(verbose=True):
            Include bounded configuration settings for each step.

        print(index):
            Detailed step information: step key, action class, configuration,
            and the steps of a nested pipeline.
            Negative indices count from the end, just like a Python list:
            print(-1) selects the last step. The displayed index is nonnegative.

        Legacy print(True/False) remains a positional verbose setting.
        """
        # Preserve the previous print(verbose) positional calling convention.
        if type(actionIndex) is bool:
            verbose = verbose or actionIndex
            actionIndex = None

        if type(verbose) is not bool:
            pglMessages.warning("verbose must be Boolean.", level=1)
            return
        if actionIndex is not None and type(actionIndex) is not int:
            pglMessages.warning("actionIndex must be an integer or None.", level=1)
            return

        self._validateStructure()

        # Accept Python-style negative indexing, then normalize for display.
        # Out-of-bounds selection warns and returns without printing.
        if actionIndex is not None:
            stepCount = len(self.actions)
            if not -stepCount <= actionIndex < stepCount:
                validRange = f"-{stepCount} through {stepCount - 1}" if stepCount else "(pipeline has no steps)"
                pglMessages.warning(f"actionIndex {actionIndex} is outside this pipeline's steps. Valid indices: {validRange}.", level=1)
                return
            if actionIndex < 0: actionIndex += stepCount

        pglMessages.printHeader("pipeline recipe")
        pglMessages.print(f"Name: {self.name}")
        if self.pipelineID is not None: pglMessages.print(f"Saved pipeline ID: {self.pipelineID} (working recipe may contain edits)")
        if self.description: pglMessages.print(f"Description: {self.description}")

        def stepLine(index, action, indent):
            suffix = f" [pipeline, {len(action.actions)} step(s)]" if isinstance(action, pglPipeline) else ""
            return f"{indent}{index}: {action.name}{suffix}"

        def stepSettings(action):
            return {name: getattr(action, name) for name in self._configurationNames(action)}

        def printSteps(pipeline, indent, activeObjects):
            objectID = id(pipeline)
            if objectID in activeObjects: raise ValueError("Cannot print a recursive pipeline structure.")
            activeObjects.add(objectID)

            try:
                pipeline._validateStructure()
                if not pipeline.actions: pglMessages.print(f"{indent}(no steps)")

                for index, action in enumerate(pipeline.actions):
                    pglMessages.print(stepLine(index, action, indent))
                    if isinstance(action, pglPipeline): printSteps(action, indent + "    ", activeObjects)
                    elif verbose: self._printSettingsSummary(stepSettings(action), indent=indent + "    ")
            finally:
                activeObjects.remove(objectID)

        if actionIndex is None:
            pglMessages.print(f"Steps: {len(self.actions)}")
            printSteps(self, "", set())
            return

        # Detailed view of one step, with sections like history(index).
        action = self.actions[actionIndex]
        pglMessages.print(stepLine(actionIndex, action, ""))
        pglMessages.print(f"Step key: {self.stepKeys[actionIndex]}")
        pglMessages.print(f"Action class: {type(action).__module__}.{type(action).__qualname__}")

        if isinstance(action, pglPipeline):
            pglMessages.printHeader("steps")
            printSteps(action, "", {id(self)})
        else:
            pglMessages.printHeader("configuration")
            self._printSettingsSummary(stepSettings(action))

    # +++++++++++++++++++++++++++++++ run +++++++++++++++++++++++++++++++++++
    def run(self, *, session=None, sessionID=None, start=None, end=None, compatibility=None, allowCodeMismatch=None, settings=None, settingsName=None, storageOptionsByBackend=None, sslRootCert=None, cacheDirectory=None, directLocalPolicy="materialize"):
        """Run selected recipe steps on a working object or saved checkpoint.

        User-facing pipeline execution coordinator. Prepares an independent
        recipe snapshot, resolves its input, then invokes pglAction.run()
        for execution identity, history recording, and failure bookkeeping.

        Input selection:
            session supplies an existing scientific working object.
            sessionID loads an exact active checkpoint through pglDatabase.
            With neither, the first selected action must create a session.
            replayInput records checkpoint provenance for callers to inspect.

        start/end select an inclusive range of top-level steps. The default
        start is step 0. Recipe and selection validation occur before checkpoint
        loading. Each selected action must accept session=... as its only
        required input. Nested pipelines receive the current working object.

        Database loading options apply only to checkpoint inputs.
        Resolving a checkpoint reads metadata and establishes lazy payload
        backings; selected actions may subsequently load scientific arrays.

        Loose compatibility allows added settings and warns about changed
        source. Strict compatibility requires exact settings and matching
        recorded source. An explicit allowCodeMismatch overrides source
        checking only. Omitted compatibility uses the recipe's extraction mode.

        Returns:
            The resulting scientific actionable on success.
            None if the first step requires an omitted session, a selected
            step requires additional execution inputs, input loading returns
            no session, or an action fails.

        Preparation, input-validation, and source-mismatch errors propagate.
        Scientific mutations are not rolled back.
        No session or dataset checkpoint is saved automatically.

        Usage:
            result = pipeline.run(sessionID=42, settingsName="desktop")
            result = pipeline.run(session=workingSession)
            result = pipeline.run()
        """
        from .pglDatabase import pglDatabase

        if getattr(self, "_executionInProgress", False) or getattr(self, "_pipelineExecutionPrepared", False):
            raise RuntimeError("This pipeline is already preparing or executing a run.")

        # steps that run a saved pipeline (pglPipelineReference): replaced by its steps as saved now, so each of them runs (and is
        # recorded in history) as one of this pipeline's; start and end select from the steps as they are before that
        if self._hasReferences():
            first, last = self._resolveRunRange(start, end)
            database = dict(settings=settings, settingsName=settingsName, sslRootCert=sslRootCert)
            try:
                expanded = self._expandReferences(first, last, **database)
            except ValueError as error:
                pglMessages.warning(f"Pipeline {self.name!r} did not start. {error}")
                return None
            return expanded.run(session=session, sessionID=sessionID, compatibility=compatibility, allowCodeMismatch=allowCodeMismatch, storageOptionsByBackend=storageOptionsByBackend,
                                cacheDirectory=cacheDirectory, directLocalPolicy=directLocalPolicy, **database)

        if session is not None and sessionID is not None:
            raise ValueError("Supply session or sessionID, not both.")

        if compatibility is None:
            compatibility = getattr(self, "_compatibility", "loose")
        self._validateCompatibility(compatibility)
        if allowCodeMismatch is None:
            allowCodeMismatch = compatibility == "loose"
        elif type(allowCodeMismatch) is not bool:
            raise ValueError("allowCodeMismatch must be a boolean or None.")

        first, last = self._resolveRunRange(start, end)

        if sessionID is not None:
            if type(sessionID) is not int or not 0 <= sessionID <= 9223372036854775807:
                raise ValueError("sessionID must be a nonnegative PostgreSQL bigint.")

            if directLocalPolicy not in ("materialize", "immutable"):
                raise ValueError("directLocalPolicy must be 'materialize' or 'immutable'.")

            if _activeActionID.get() is not None:
                raise ValueError("Nested pipeline execution cannot load a checkpoint.")

        else:
            if session is None:
                firstAction = self.actions[first]
                if not firstAction._canStartWithoutSession():
                    pglMessages.warning(f"Pipeline {self.name!r} requires a session for step [{first}] {firstAction.name}. Pass session=session to pipeline.run().")
                    return None
            elif not isinstance(session, pglActionable) or isinstance(session, pglAction):
                raise TypeError("session must be a scientific pglActionable object, not an action.")

            databaseOptions = (settings, settingsName, storageOptionsByBackend, sslRootCert, cacheDirectory)

            if any(value is not None for value in databaseOptions) or directLocalPolicy != "materialize":
                raise ValueError("Database loading options require sessionID.")

        self._pipelineExecutionPrepared = True

        try:
            recipeJSON, executionRecipe = self._prepareExecutionRecipe(first, last, compatibility=compatibility, allowCodeMismatch=allowCodeMismatch)

            if sessionID is not None:
                pglMessages.message(f"Pipeline {self.name!r}: loading input checkpoint {sessionID}...")
                session, inputRecord = pglDatabase._loadPipelineInput(sessionID, settings=settings, settingsName=settingsName, storageOptionsByBackend=storageOptionsByBackend, sslRootCert=sslRootCert, cacheDirectory=cacheDirectory, directLocalPolicy=directLocalPolicy)

                if session is None:
                    pglMessages.warning(f"Pipeline {self.name!r} was not run: input checkpoint {sessionID} could not be loaded.", level=2)
                    return None

                pglDatabase._validatePipelineReplayInput(inputRecord)
                inputLabel = f"checkpoint {sessionID}"

            elif session is not None:
                inputRecord = {"version": 1, "kind": "workingObject"}
                inputLabel = "the supplied working object"
            else:
                inputRecord = {}
                inputLabel = "a new session"

            snapshot = {
                "pipelineExecutionVersion": 2,
                "recipeJSON": recipeJSON,
                "selection": {"start": first, "end": last, "stepKeys": list(executionRecipe.stepKeys[first:last + 1])},
                "compatibility": compatibility,
                "allowCodeMismatch": allowCodeMismatch,
                "inputMode": "providedObject",
            }

            catalog = getattr(self, "_catalogReference", None)
            if catalog is not None:
                import hashlib
                executedHash = hashlib.sha256(recipeJSON.encode("utf-8")).hexdigest()
                snapshot["pipelineCatalog"] = {**catalog, "executedRecipeHash": executedHash}

            self._pipelineExecutionRecipe = executionRecipe
            self._pipelineExecutionSnapshot = snapshot
            self._pipelineExecutionInput = inputRecord
            self.status = pglActionStatus.CONFIGURED

            pglMessages.message(f"Running pipeline {self.name!r}: steps [{first}] through [{last}] on {inputLabel}.")
            return super().run(session=session)

        except _pglPipelineInputError as error:
            pglMessages.warning(f"Pipeline {self.name!r} did not start. {error}")
            return None

        finally:
            self.__dict__.pop("_pipelineExecutionRecipe", None)
            self.__dict__.pop("_pipelineExecutionSnapshot", None)
            self.__dict__.pop("_pipelineExecutionInput", None)
            self._pipelineExecutionPrepared = False

    # ==============================================================
    def _hasReferences(self):
        """Whether a step (or a step of a pipeline within it) runs a saved pipeline (pglPipelineReference)."""
        return any(isinstance(action, pglPipelineReference) or (isinstance(action, pglPipeline) and action._hasReferences()) for action in self.actions)

    # ==============================================================
    def _externalTools(self, first=0):
        """The external tools this pipeline's steps from first run, as {toolName: [the names of the steps that run it]}, in the order
        they are first run (pipelines within it by their steps). Steps that run a saved pipeline (pglPipelineReference) are not
        known until they are expanded (_expandReferences), so expand them first."""
        tools = {}
        for action in self.actions[first:]:
            if isinstance(action, pglPipeline): steps = action._externalTools().items()
            elif isinstance(action, pglAction): steps = [(tool, [action.name]) for tool in action._externalTools()]
            else: steps = []
            for tool, names in steps:
                listed = tools.setdefault(tool, [])
                listed.extend(name for name in names if name not in listed)
        return tools

    # ==============================================================
    def _expandReferences(self, first=0, last=None, *, settings=None, settingsName=None, sslRootCert=None):
        """A copy of this pipeline's steps first through last (inclusive; None: the last) in which each step that runs a saved
        pipeline (pglPipelineReference) is replaced by that pipeline's steps as saved now, loaded from the database (settings,
        settingsName, sslRootCert), and theirs likewise; pipelines within it keep their place, with theirs replaced. The copy keeps
        this pipeline's name, catalog identity and compatibility. Raises ValueError for a saved pipeline that cannot be loaded, is
        in another database than this one, or runs itself (directly or through others)."""
        last = len(self.actions) - 1 if last is None else last
        copy = pglPipeline.fromJSON(self.toJSON(strict=True), strict=True, compatibility=getattr(self, "_compatibility", "loose"))
        if copy is None: raise ValueError(f"Pipeline {self.name!r} could not be copied to run.")
        copy.actions, copy.stepKeys = copy.actions[first:last + 1], copy.stepKeys[first:last + 1]
        copy.stepSources = {key: value for key, value in copy.stepSources.items() if key in copy.stepKeys}
        copy.pipelineID = self.pipelineID
        catalog = getattr(self, "_catalogReference", None)
        if catalog is not None: copy._catalogReference = dict(catalog)
        copy._expandQueuedReferences(0, settings=settings, settingsName=settingsName, sslRootCert=sslRootCert)
        return copy

    # ==============================================================
    def _expandQueuedReferences(self, start=0, *, settings=None, settingsName=None, sslRootCert=None, _chain=None):
        """In place: each step from start that runs a saved pipeline (pglPipelineReference) replaced by that pipeline's steps as
        saved now (each a new step), theirs likewise; pipelines within it keep their place, with theirs replaced. For a queue of
        configured actions (session.run(), pglActionRunner) or a copy made to run (_expandReferences). Raises ValueError as
        _expandReferences does."""
        from .pglDatabase import pglDatabase
        if not self._hasReferences(): return self
        catalog = getattr(self, "_catalogReference", None) or {}
        chain = list(_chain) if _chain is not None else ([self.pipelineID] if self.pipelineID is not None else [])
        actions, keys = list(self.actions[:start]), list(self.stepKeys[:start])
        sources = {key: value for key, value in self.stepSources.items() if key in keys}
        for action, key in zip(self.actions[start:], self.stepKeys[start:]):
            if isinstance(action, pglPipelineReference):
                pipelineID = action.pipelineID
                if pipelineID in chain:
                    raise ValueError(f"Pipeline {self.name!r} runs saved pipeline {pipelineID}, which runs it in turn: a pipeline cannot run itself.")
                saved = pglDatabase.loadPipeline(pipelineID, settings=settings, settingsName=settingsName, sslRootCert=sslRootCert, compatibility=getattr(self, "_compatibility", "loose"))
                if saved is None: raise ValueError(f"Saved pipeline {pipelineID}, which pipeline {self.name!r} runs, could not be loaded (it may have been deleted).")
                databaseID = catalog.get("databaseID")
                if databaseID is not None and saved._catalogReference.get("databaseID") != databaseID:
                    raise ValueError(f"Pipeline {self.name!r} runs saved pipeline {pipelineID} of its own database, but that was loaded from another. Load both from the same database.")
                saved._expandQueuedReferences(0, settings=settings, settingsName=settingsName, sslRootCert=sslRootCert, _chain=chain + [pipelineID])
                for child, childKey in zip(saved.actions, saved.stepKeys):
                    newKey = str(uuid4())
                    actions.append(child); keys.append(newKey)
                    if childKey in saved.stepSources: sources[newKey] = deepcopy(saved.stepSources[childKey])
                continue
            if isinstance(action, pglPipeline):
                action._expandQueuedReferences(0, settings=settings, settingsName=settingsName, sslRootCert=sslRootCert, _chain=chain)
            actions.append(action); keys.append(key)
            if key in self.stepSources: sources[key] = self.stepSources[key]
        self.actions, self.stepKeys, self.stepSources = actions, keys, sources
        return self

    # ==============================================================
    def _canStartWithoutSession(self):
        """Follow the first step of a nested recipe."""
        return bool(self.actions) and self.actions[0]._canStartWithoutSession()

    # ==============================================================
    def _prepareExecutionRecipe(self, first, last, *, compatibility, allowCodeMismatch):
        """Snapshot the editable recipe and verify the selected actions."""
        self._checkExecutionSteps(first, last, compatibility=compatibility, allowCodeMismatch=allowCodeMismatch)
        recipeJSON = self.toJSON(strict=True)
        recipe = pglPipeline.fromJSON(recipeJSON, strict=True, compatibility=compatibility)
        return recipeJSON, recipe

    # ==============================================================
    def _runConfigured(self, session, start, *, compatibility, end=None):
        """Run session-queued steps as ordinary recorded actions (start through end, inclusive; end None runs to the last)."""
        self._validateCompatibility(compatibility)
        first, last = self._resolveRunRange(start, end)
        _, recipe = self._prepareExecutionRecipe(first, last, compatibility=compatibility, allowCodeMismatch=compatibility == "loose")
        self._configuredCompleted = first
        return self._runSteps(session, recipe, first, last, compatibility=compatibility, allowCodeMismatch=compatibility == "loose", configured=True)

    # ==============================================================
    def _run(self, session):
        """Execute the prepared selection, stopping at the first failed step.

        Called only by the ordinary action runner after run() preparation.
        Each child uses that same runner and records this execution as parent.
        """
        recipe = getattr(self, "_pipelineExecutionRecipe", None)
        snapshot = getattr(self, "_pipelineExecutionSnapshot", None)

        if recipe is None or snapshot is None:
            raise RuntimeError("Pipeline execution resources are missing.")

        selection = snapshot["selection"]
        return self._runSteps(session, recipe, selection["start"], selection["end"], compatibility=snapshot["compatibility"], allowCodeMismatch=snapshot["allowCodeMismatch"])

    # ==============================================================
    def _runSteps(self, session, recipe, first, last, *, compatibility, allowCodeMismatch, configured=False):
        """Execute a prepared recipe range and pass each result to the next step."""
        from .pglExternalTools import pglToolSetupError

        label = "Configured action" if configured else f"Pipeline {self.name!r}"
        reportFailure = pglMessages.warning if configured else self.setError
        working = session

        for index in range(first, last + 1):
            action = recipe.actions[index]
            pglMessages.message(f"{label}: [{index}] {action.name}")
            # for a runner reporting what the run is doing (pglActionRunner): this step started, then how it ended
            _pglRunActivity.emit({"kind": "step", "owner": self, "index": index, "first": first, "last": last, "name": action.name, "state": "started"})

            try:
                if isinstance(action, pglPipeline):
                    result = action.run(session=working, compatibility=compatibility, allowCodeMismatch=allowCodeMismatch)
                else:
                    result = action.run(session=working)
            except BaseException as error:
                _pglRunActivity.emit({"kind": "step", "owner": self, "index": index, "first": first, "last": last, "name": action.name, "state": "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"})
                raise
            _pglRunActivity.emit({"kind": "step", "owner": self, "index": index, "first": first, "last": last, "name": action.name, "state": action.status.name})

            if action.status == pglActionStatus.FAILED:
                if isinstance(action.error, pglToolSetupError):
                    if not configured:
                        self.error = action.error
                        self.status = pglActionStatus.FAILED
                else:
                    reportFailure(f"{label} step [{index}] {action.name} failed: {action.error}")
                return None

            # Skipped steps have no universal output contract yet. Refuse to
            # assume they left a suitable scientific state for later steps.
            if action.status != pglActionStatus.SUCCESS:
                reportFailure(f"{label} step [{index}] {action.name} did not complete successfully. Status is {action.status.name}.")
                return None

            if not isinstance(result, pglActionable) or isinstance(result, pglAction):
                reportFailure(f"{label} step [{index}] {action.name} did not return a scientific actionable.")
                return None

            if configured:
                self._configuredCompleted = index + 1
                if result is not working:
                    self._configuredWorking = result
                    if getattr(result, "_configuredPipeline", None) is None:
                        result._configuredPipeline = self

            working = result

        return working
            
    # ==============================================================
    def savePipeline(self, name=None, *, settings=None, settingsName=None, sslRootCert=None):
        """Publish this recipe and return its stable ID. A different name creates a separate entry."""
        from .pglDatabase import pglDatabase

        return pglDatabase.savePipeline(self, name=name, settings=settings, settingsName=settingsName, sslRootCert=sslRootCert)

    # ==============================================================
    @classmethod
    def loadPipeline(cls, selector=None, *, settings=None, settingsName=None, sslRootCert=None, compatibility="loose"):
        """Load the current recipe by name or numeric ID. With no selector, choose from the catalog."""
        from .pglDatabase import pglDatabase

        return pglDatabase.loadPipeline(selector, settings=settings, settingsName=settingsName, sslRootCert=sslRootCert, compatibility=compatibility)

    save = savePipeline
    load = loadPipeline

    # ++++++++++++++++++++++++++ _resolveActionClass +++++++++++++++++++++++++
    @staticmethod
    def _resolveActionClass(moduleName, qualname, *, skipMissing=False):
        """Resolve a recorded action identity, loading built-in actions on demand.

        Called by recipe restoration, history extraction, and serialization.

        Already-loaded modules:
            Resolve the exact recorded class, including nested action classes.

        Unloaded modules:
            Automatically import immediate pglActions* modules within this
            pipeline module's package. No per-module registry is required.
            External action packages must be explicitly imported by the caller.

        Only ordinary module/class namespaces are traversed. Class aliases,
        mismatched identities, and objects that are not pglAction classes
        are rejected.

        Imports execute installed module initialization code. This policy
        trusts the installed PGL package and Python import environment; it
        is not a sandbox. Saved source text is never executed.

        Does not instantiate actions, configure them, or call scientific run
        methods. Resolution and import errors emit a pglMessages.warning
        and return None. Callers must handle None before instantiating an action.

        Examples:
            # Public usage: required built-in action modules load automatically.
            pipeline = session.getPipeline(name="reprocessing")
            if pipeline is not None:
                pipeline.print(verbose=True)

            # Serialized recipe restoration uses the same resolver.
            restored = pglPipeline.fromJSON(recipeJSON)

            # External actions require an explicit trusted import first.
            import myLab.actions
            restored = pglPipeline.fromJSON(recipeJSON)
        """
        import sys
        from importlib import import_module
        from types import ModuleType

        try:
            if not isinstance(moduleName, str) or not moduleName or not isinstance(qualname, str) or not qualname:
                raise ValueError("Action identity requires a module and qualified class name.")

            moduleParts = moduleName.split(".")
            classParts = qualname.split(".")

            # Validate the complete identity before triggering any import.
            # Locally defined classes containing <locals> are not addressable.
            if any(not part.isidentifier() for part in moduleParts):
                raise ValueError(f"Invalid action module name: {moduleName!r}.")

            if any(not part.isidentifier() for part in classParts):
                raise ValueError(f"Action class is not addressable through its module: {moduleName}.{qualname}")

            current = sys.modules.get(moduleName)

            if current is None:
                parentPackage, _, moduleLeaf = moduleName.rpartition(".")

                # Trust the installed package's existing action-module convention,
                # not arbitrary packages named by serialized history.
                # Exact parent matching excludes similarly named external packages
                # and nested modules outside this convention.
                isBuiltinActionModule = (
                    bool(__package__)
                    and parentPackage == __package__
                    and moduleLeaf.startswith("pglActions")
                )

                if not isBuiltinActionModule:
                    raise LookupError(
                        f"Action module {moduleName!r} is not loaded and is outside "
                        "the built-in action-module namespace. Import the trusted "
                        "action package before loading this pipeline."
                    )

                # Import failures are reported by the warning handler below.
                current = import_module(moduleName)

            if not isinstance(current, ModuleType):
                raise TypeError(f"Action module {moduleName!r} is not a Python module.")

            # Resolve nested collection/action classes without invoking dynamic
            # attribute lookup or falling back to display-name searches.
            for index, part in enumerate(classParts):
                if index and not isinstance(current, type):
                    raise ValueError(f"Action class is not addressable through its module: {moduleName}.{qualname}")

                current = vars(current).get(part)

                if current is None:
                    raise LookupError(f"Action class is unavailable: {moduleName}.{qualname}")

            if not isinstance(current, type) or not issubclass(current, pglAction):
                raise TypeError(f"{moduleName}.{qualname} is not a pglAction class.")

            if current.__module__ != moduleName or current.__qualname__ != qualname:
                raise ValueError(f"Installed action identity does not match {moduleName}.{qualname}.")

            return current

        except Exception as error:
            # Fail gracefully without swallowing KeyboardInterrupt or SystemExit.
            if skipMissing:
                if isinstance(error, (LookupError, ImportError)):
                    return None
                raise
            pglMessages.warning(
                f"Could not resolve action {moduleName!r}.{qualname!r}: "
                f"{type(error).__name__}: {error}. Returning None."
            )
            return None

    def _toRecipeRecord(self, activeObjects=None):
        """Select recipe metadata without encoding individual setting values.

        Child actions are represented by class identity and configuration,
        never by their complete runtime objects.

        pglSerialize handles the resulting values recursively.
        """
        if type(self) is not pglPipeline:
            raise TypeError("Pipeline subclasses require an explicit recipe adapter.")

        activeObjects = set() if activeObjects is None else activeObjects
        objectID = id(self)

        if objectID in activeObjects:
            raise ValueError("Cannot serialize a recursive pipeline.")

        if getattr(self, "_executionInProgress", False):
            raise RuntimeError("Cannot serialize a pipeline while it is running.")

        self._validateStructure()
        self._validatePipelineName(self.name)
        activeObjects.add(objectID)

        try:
            steps = []

            for index, (action, stepKey) in enumerate(zip(self.actions, self.stepKeys)):
                path = f"pipeline[{index}]({action.name})"

                if getattr(action, "_executionInProgress", False):
                    raise RuntimeError(f"{path}: cannot serialize a running action.")

                if isinstance(action, pglPipeline):
                    steps.append({"stepKey": stepKey, "stepType": "pipeline", "recipe": action._toRecipeRecord(activeObjects)})
                    continue

                if action.status not in (pglActionStatus.CONFIGURED, pglActionStatus.SUCCESS, pglActionStatus.FAILED, pglActionStatus.SKIPPED):
                    raise ValueError(f"{path}: action must be configured before its recipe can be saved.")

                actionClass = type(action)
                resolvedClass = self._resolveActionClass(actionClass.__module__, actionClass.__qualname__)

                if resolvedClass is not actionClass:
                    raise ValueError(f"{path}: action belongs to a stale or replaced class definition.")

                # Capture configuration defaults, but exclude framework traits,
                # execution history, and explicitly nonpersistent fields.
                settings = {name: getattr(action, name) for name in self._configurationNames(action)}
                steps.append({"stepKey": stepKey, "stepType": "action", "module": actionClass.__module__, "qualname": actionClass.__qualname__, "name": action.name, "version": action.version, "settings": settings})

            return {"recipeVersion": 1, "name": self.name, "description": self.description, "version": self.version, "steps": steps}

        finally:
            activeObjects.remove(objectID)

    @classmethod
    def _fromRecipeRecord(cls, record, *, compatibility, skipMissingActions, pipelines, path="root"):
        """Restore a recipe whose setting values were decoded by pglSerialize.

        Construct fresh actions and assign configuration traits directly.
        Do not call interactive configure() methods or scientific _run().

        Strict pglSerialize restoration verifies that the resulting recipe
        re-encodes without changing or dropping serialized metadata.
        """
        expectedFields = {"recipeVersion", "name", "description", "version", "steps"}

        if not isinstance(record, dict) or set(record) != expectedFields:
            raise ValueError("Invalid pipeline recipe fields.")

        if type(record["recipeVersion"]) is not int or record["recipeVersion"] != 1:
            raise ValueError("Unsupported pipeline recipe version.")

        cls._validatePipelineName(record["name"])

        if record["description"] is not None and (not isinstance(record["description"], str) or "\x00" in record["description"]):
            raise ValueError("Invalid pipeline description.")

        if not isinstance(record["version"], str) or not isinstance(record["steps"], list):
            raise ValueError("Invalid pipeline version or step collection.")

        actions = []
        stepKeys = []
        recordedKeys = []
        skippedIdentities = {}

        for index, step in enumerate(record["steps"]):
            stepPath = f"{path}/{index}"

            if not isinstance(step, dict) or step.get("stepType") not in ("action", "pipeline"):
                raise ValueError(f"{stepPath}: invalid step record.")

            stepKey = step.get("stepKey")

            if not isinstance(stepKey, str) or not stepKey or stepKey in recordedKeys:
                raise ValueError(f"{stepPath}: missing or duplicate step key.")
            recordedKeys.append(stepKey)

            if step["stepType"] == "pipeline":
                if set(step) != {"stepKey", "stepType", "recipe"}:
                    raise ValueError(f"{stepPath}: invalid nested pipeline fields.")

                action = cls._fromRecipeRecord(step["recipe"], compatibility=compatibility, skipMissingActions=skipMissingActions, pipelines=pipelines, path=stepPath)
                if skipMissingActions and not action.actions and action._recordedStepKeys:
                    skippedIdentities[stepKey] = (cls.__module__, cls.__qualname__, action.name, action.version)
                    continue

            else:
                expectedStepFields = {"stepKey", "stepType", "module", "qualname", "name", "version", "settings"}

                if set(step) != expectedStepFields or not isinstance(step["settings"], dict):
                    raise ValueError(f"{stepPath}: invalid action fields.")

                if not isinstance(step["name"], str) or not isinstance(step["version"], str):
                    raise ValueError(f"{stepPath}: invalid action name or version.")

                actionClass = cls._resolveActionClass(step["module"], step["qualname"], skipMissing=skipMissingActions)
                if actionClass is None:
                    identity = f"{step['module']}.{step['qualname']}"
                    if skipMissingActions:
                        skippedIdentities[stepKey] = (step["module"], step["qualname"], step["name"], step["version"])
                        pglMessages.warning(f"{stepPath} ({step['name']}): skipping unavailable action {identity}. Review downstream inputs before replay.", level=1)
                        continue
                    raise ValueError(f"{stepPath} ({step['name']}): action {identity} is unavailable. Install the action or load with skipMissingActions=True.")

                if issubclass(actionClass, pglPipeline):
                    raise ValueError(f"{stepPath}: pipeline actions must use nested recipe records.")

                # Empty construction avoids the kwargs-driven configure() path.
                # Action constructors must themselves remain lightweight.
                action = actionClass()
                cls._restoreActionSettings(action, step["settings"], compatibility=compatibility, path=f"{stepPath} ({step['name']})")

                action.name = step["name"]
                action.version = step["version"]
                action.error = None
                action.actionHistory = []
                action._failedActionIDs = []
                action._checkpointBaseline = {}
                action.status = pglActionStatus.CONFIGURED

            actions.append(action)
            stepKeys.append(stepKey)

        restored = pglPipeline(name=record["name"], description=record["description"])
        restored.version = record["version"]

        # Install directly: the public constructor copies inserted actions and
        # assigns new keys, whereas restoration must preserve recorded keys.
        restored.actions = actions
        restored.stepKeys = stepKeys
        restored._recordedStepKeys = recordedKeys
        restored._skippedRecipeIdentities = skippedIdentities
        restored._compatibility = compatibility
        restored.status = pglActionStatus.CONFIGURED
        restored._validateStructure()
        pipelines[path] = restored
        return restored
    
    # +++++++++++++++++++++++++++ toJSONdict ++++++++++++++++++++++++++++++++
    def toJSONdict(self, type="all"):
        """Build the recipe document used by pglSerialize.

        Called during recipe serialization and execution-snapshot preparation.
        Includes recipe configuration, historical source associations, and an
        optional top-level checkpoint replay input.

        pglSerialize handles recursive encoding of the returned values.
        Database-specific replay metadata is structurally validated through
        pglDatabase without connecting to PostgreSQL or reading payloads.

        Nested execution receives its parent's working object. Only the
        top-level recipe's replayInput is included in this document.

        Returns a new document without modifying the recipe or its history.
        Structural and serialization-preparation errors propagate.
        """
        from .pglDatabase import pglDatabase

        recipe = self._toRecipeRecord()
        sources = {}

        # +++++++++++++++++++++++++++ collect +++++++++++++++++++++++++++++++
        def collect(pipeline, path):
            """Copy source associations for each nested recipe location."""
            if pipeline.stepSources:
                sources[path] = deepcopy(pipeline.stepSources)

            for index, action in enumerate(pipeline.actions):
                if isinstance(action, pglPipeline):
                    collect(action, f"{path}/{index}")

        collect(self, "root")
        document = {"recipe": recipe}

        if sources:
            document["sourceMetadataVersion"] = 1
            document["stepSourcesByPipeline"] = sources

        if self.replayInput:
            pglDatabase._validatePipelineReplayInput(self.replayInput)
            document["replayInput"] = deepcopy(self.replayInput)

        return document

    # +++++++++++++++++++++++++++ _recipeOnly +++++++++++++++++++++++++++++++
    def _recipeOnly(self):
        """An independent copy with only the recipe (its steps and their settings): without the provenance a pipeline
        extracted from a session's history carries (stepSources, the original executions and their source code; and
        replayInput, the checkpoint it came from), in nested pipelines too. pglDatabase.savePipeline saves this: the
        provenance stays in the session's history, where it was recorded."""
        copied = type(self).fromJSON(self.toJSON(strict=True))

        def strip(pipeline):
            pipeline.stepSources, pipeline.replayInput = {}, {}
            for action in pipeline.actions:
                if isinstance(action, pglPipeline): strip(action)
        strip(copied)
        return copied

    # ++++++++++++++++++++++++++ fromJSONdict +++++++++++++++++++++++++++++++
    @classmethod
    def fromJSONdict(cls, data, type="all", filename=None, *, compatibility="loose", skipMissingActions=False):
        """Restore a recipe document and optional checkpoint replay metadata.

        Called by pglSerialize after decoding the document's values.
        Delegates recipe/source restoration to _fromRecipeDocument() and
        checkpoint-input structure validation to pglDatabase.

        Does not load the referenced checkpoint, verify current database
        availability, execute scientific actions, or connect to PostgreSQL.

        Returns a reconstructed pipeline with an independent replay-input
        record. Invalid documents and restoration errors propagate.
        """
        from .pglDatabase import pglDatabase

        cls._validateCompatibility(compatibility, skipMissingActions)
        if not isinstance(data, dict):
            raise ValueError("Invalid serialized pipeline document.")

        document = dict(data)
        hasReplayInput = "replayInput" in document
        replayInput = document.pop("replayInput", None)

        if hasReplayInput:
            pglDatabase._validatePipelineReplayInput(replayInput)

        restored = cls._fromRecipeDocument(document, compatibility=compatibility, skipMissingActions=skipMissingActions)

        if hasReplayInput:
            restored.replayInput = deepcopy(replayInput)

        return restored

    @classmethod
    def _fromRecipeDocument(cls, data, *, compatibility, skipMissingActions):
        """Restore recipe structure and optional historical source associations."""
        if not isinstance(data, dict):
            raise ValueError("Invalid serialized pipeline document.")

        legacy = set(data) == {"recipe"}
        expectedFields = {"recipe", "sourceMetadataVersion", "stepSourcesByPipeline"}

        if not legacy and set(data) != expectedFields:
            raise ValueError("Invalid serialized pipeline fields.")

        if not legacy and (data["sourceMetadataVersion"].__class__ is not int or data["sourceMetadataVersion"] != 1):
            raise ValueError("Unsupported pipeline source metadata version.")

        pipelines = {}
        restored = cls._fromRecipeRecord(data["recipe"], compatibility=compatibility, skipMissingActions=skipMissingActions, pipelines=pipelines)

        if legacy:
            return restored

        sources = data["stepSourcesByPipeline"]

        if not isinstance(sources, dict) or not sources:
            raise ValueError("Pipeline source metadata must be a nonempty mapping.")

        for path, records in sources.items():
            if path not in pipelines or not isinstance(records, dict) or not records:
                raise ValueError(f"Invalid source metadata for pipeline path {path!r}.")

            pipeline = pipelines[path]
            for key, record in records.items():
                if key not in pipeline._recordedStepKeys:
                    raise ValueError(f"Source metadata refers to an unrecorded step {key!r}.")
                if not isinstance(record, dict) or set(record) != {"historyIndex", "actionID", "actionCode", "actionSettings"}:
                    raise ValueError(f"Invalid source metadata for step {key!r}.")

                if record["historyIndex"].__class__ is not int or record["historyIndex"] < 0:
                    raise ValueError(f"Invalid source history index for step {key!r}.")

                if record["actionID"] is not None and not isinstance(record["actionID"], str):
                    raise ValueError(f"Invalid source execution ID for step {key!r}.")

                if not isinstance(record["actionCode"], dict) or not isinstance(record["actionSettings"], dict):
                    raise ValueError(f"Invalid source configuration or code record for step {key!r}.")

            pipeline.stepSources = {key: deepcopy(records[key]) for key in pipeline.stepKeys if key in records}
            pipeline._validateStructure()

        return restored

    def toJSON(self, type="all", filename=None, *, strict=True):
        """Delegate recipe encoding to pglSerialize, strictly by default."""
        return super().toJSON(type=type, filename=filename, strict=strict)

    @classmethod
    def fromJSON(cls, jsonString, filename=None, loadAsClass=None, *, strict=True, compatibility="loose", skipMissingActions=False):
        """Decode a recipe, then apply action compatibility independently of JSON validation."""
        import json

        cls._validateCompatibility(compatibility, skipMissingActions)
        if type(strict) is not bool:
            raise TypeError("strict must be a boolean.")
        envelope = json.loads(jsonString)
        if not isinstance(envelope, dict) or "__class__" not in envelope or (envelope["__class__"] != cls.__name__ and loadAsClass is not cls):
            raise TypeError("Serialized document did not restore a pipeline.")
        if strict:
            # Verify the original wire document before any defaults or skips
            # change the working recipe.
            document = pglSerialize.fromJSON(jsonString, filename=filename, loadAsClass=_pglPipelineDocument, strict=True).data
        else:
            del envelope["__class__"]
            document = pglSerialize.fromJSON(json.dumps(envelope), filename=filename)
        return cls.fromJSONdict(document, filename=filename, compatibility=compatibility, skipMissingActions=skipMissingActions)
    
    # +++++++++++++++++++++++++++ fromHistory +++++++++++++++++++++++++++++++
    @classmethod
    def fromHistory(cls, actionable, *, name=None, compatibility="loose", skipMissingActions=False, _includeCheckpointHistory=False):
        """Extract an independent recipe and any recorded checkpoint input.

        Called by pglActionable.getPipeline() and the database extraction
        coordinator when no saved checkpoint baseline is available.

        Finds the earliest successful top-level pipeline execution carrying
        explicit checkpoint-input metadata. Verifies the corresponding
        in-memory history prefix against its recorded fingerprints before
        setting the input. The database coordinator can retain the prefix in
        the extracted recipe for inspection.

        Histories without this evidence remain extractable but have no default
        replay input. A checkpoint is never inferred from sessionID alone.

        Uses pglDatabase for checkpoint-input structure validation and the
        checkpoint history encoding contract. Does not query PostgreSQL,
        read archived checkpoint files, or verify current source availability.

        Returns:
            An independent pglPipeline, possibly with replayInput attached.
            None on extraction or provenance-validation failure, with an
            informative pglMessages.warning.

        Does not modify source history, copy scientific payloads, or execute
        actions. KeyboardInterrupt and SystemExit propagate.

        Pass sessionID explicitly to load a checkpoint during replay.
        """
        import hashlib
        import json

        from .pglDatabase import pglDatabase

        pipelineName = "extracted-pipeline" if name is None else name

        try:
            if not isinstance(actionable, pglActionable):
                raise TypeError("Pipeline extraction requires a pglActionable object.")

            history = list(actionable.actionHistory)
            candidates = []

            for index, entry in enumerate(history):
                if entry.parentActionID is not None or entry.actionStatus != pglActionStatus.SUCCESS:
                    continue

                replayInput = pglActionHistory.getRecordedReplayInput(entry.actionInput)
                if replayInput.get("kind") == "checkpoint":
                    candidates.append((index, entry))

            if not candidates:
                pipeline = cls._fromHistoryRecipe(actionable, name=name, compatibility=compatibility, skipMissingActions=skipMissingActions)

                # The extractor has already emitted the failure warning.
                if pipeline is None:
                    return None

                pglMessages.message("Pipeline extracted from working history.")
                return pipeline

            sourceIndex, sourceEntry = candidates[0]
            inputRecord = pglActionHistory.getRecordedReplayInput(sourceEntry.actionInput)
            pglDatabase._validatePipelineReplayInput(inputRecord)
            boundary = inputRecord["historyCount"]

            if boundary > sourceIndex:
                raise ValueError("Recorded replay boundary lies after the execution that supplied it.")

            # Checkpoint inputs are currently recorded by pipeline executions.
            # Reject another class rather than inferring its replay semantics.
            code = sourceEntry.actionCode

            if not isinstance(code, dict) or not code.get("module") or not code.get("qualname"):
                raise ValueError("Checkpoint-backed execution has no recorded action class identity.")

            actionClass = cls._resolveActionClass(code["module"], code["qualname"])

            if actionClass is None:
                raise ValueError(
                    f"history[{sourceIndex}]({sourceEntry.actionName}): could not "
                    "resolve the checkpoint-backed execution class. "
                    "See the preceding resolver warning for details."
                )

            if actionClass is not pglPipeline:
                raise ValueError("Automatic replay input extraction currently requires a recorded pglPipeline execution.")

            for index, expectedHash in enumerate(inputRecord["historyHashes"]):
                document = json.loads(history[index].toJSON())
                actualHash = hashlib.sha256(pglDatabase.encodeRawManifest(document)).hexdigest()

                if actualHash != expectedHash:
                    raise ValueError(f"History entry {index} does not match the recorded checkpoint input. Cannot safely exclude the checkpoint history prefix.")

            if _includeCheckpointHistory:
                pipeline = cls._fromHistoryRecipe(actionable, name=name, compatibility=compatibility, skipMissingActions=skipMissingActions, replayBoundary=boundary)
                if pipeline is not None:
                    pipeline.replayInput = inputRecord
                    pglMessages.message(f"Pipeline extracted from full history. Recorded replay input: checkpoint {inputRecord['sessionID']}.")
                return pipeline

            # Use a lightweight history view rather than copying scientific data.
            # The extractor reads historical entries without editing them.
            view = pglActionable()
            view.actionHistory = list(history[boundary:])
            view._failedActionIDs = list(actionable._failedActionIDs)
            pipeline = cls._fromHistoryRecipe(view, name=name, compatibility=compatibility, skipMissingActions=skipMissingActions)

            # Do not attach replay metadata or traverse a failed extraction.
            # The extractor has already emitted the failure warning.
            if pipeline is None:
                return None

            # ++++++++++++++++++++ restoreHistoryIndices +++++++++++++++++++++++
            def restoreHistoryIndices(recipe):
                """Translate extracted suffix indices back to full-history positions."""
                for record in recipe.stepSources.values():
                    record["historyIndex"] += boundary

                for action in recipe.actions:
                    if isinstance(action, pglPipeline):
                        restoreHistoryIndices(action)

            restoreHistoryIndices(pipeline)
            pipeline.replayInput = inputRecord

            pglMessages.message(f"Pipeline recorded input: checkpoint {inputRecord['sessionID']}; excluded {boundary} history entries already represented by that checkpoint.")
            return pipeline

        except Exception as error:
            # Do not return a recipe whose replay provenance failed validation.
            pglMessages.warning(
                f"Cannot extract pipeline {pipelineName!r}: "
                f"{type(error).__name__}: {error} "
                "No pipeline was returned; source history was not modified. Returning None.",
                level=2,
            )
            return None
    
    # +++++++++++++++++++++++++ _fromHistoryRecipe ++++++++++++++++++++++++++
    @classmethod
    def _fromHistoryRecipe(cls, actionable, *, name=None, compatibility="loose", skipMissingActions=False, replayBoundary=0):
        """Extract successful execution trees into an independent recipe.

        Pipeline executions become nested recipe steps. Their recorded
        selection determines which steps are retained, and child history
        verifies what actually executed.

        Failed/skipped top-level attempts are omitted with their descendants.
        Missing parents, duplicate IDs, cycles, and inconsistent successful
        execution records are rejected rather than guessed.

        Loose extraction fills added settings with current defaults and warns.
        Unknown settings and invalid recorded values stop extraction. Unavailable
        actions stop extraction unless skipMissingActions is explicitly enabled.

        Does not modify history, load checkpoints, or establish a replay input.
        KeyboardInterrupt and SystemExit propagate.
        """
        pipelineName = "extracted-pipeline" if name is None else name

        try:
            cls._validateCompatibility(compatibility, skipMissingActions)
            if not isinstance(actionable, pglActionable):
                raise TypeError("Pipeline extraction requires a pglActionable object.")

            history = list(actionable.actionHistory)

            if any(entry.actionStatus == pglActionStatus.RUNNING for entry in history):
                raise ValueError("Cannot extract a pipeline while its history contains running actions.")

            cls._validatePipelineName(pipelineName)

            # Index executions before following parent relationships. Children
            # normally appear before their parents because history records completion.
            indexByID = {}

            for index, entry in enumerate(history):
                actionID = entry.actionID

                if actionID is None:
                    continue

                if not isinstance(actionID, str) or not actionID:
                    raise ValueError(f"history[{index}]: invalid execution ID.")

                if actionID in indexByID:
                    raise ValueError(f"history[{index}]: duplicate execution ID {actionID!r}.")

                indexByID[actionID] = index

            childrenByIndex = {index: [] for index in range(len(history))}
            parentByIndex = {}
            roots = []

            for index, entry in enumerate(history):
                parentID = entry.parentActionID

                if parentID is None:
                    roots.append(index)
                    continue

                if not isinstance(parentID, str) or parentID not in indexByID:
                    raise ValueError(f"history[{index}]: parent execution {parentID!r} is missing; cannot reconstruct the execution tree.")

                parentIndex = indexByID[parentID]

                if parentIndex == index:
                    raise ValueError(f"history[{index}]: an execution cannot be its own parent.")
                if (index < replayBoundary) != (parentIndex < replayBoundary):
                    raise ValueError(f"history[{index}]: the replay checkpoint splits this execution tree.")

                parentByIndex[index] = parentIndex
                childrenByIndex[parentIndex].append(index)

            # Check all records, including failed branches, before extraction.
            # Do not allow an orphaned cycle to disappear merely because it has no root.
            finished = set()

            for startIndex in range(len(history)):
                current = startIndex
                chain = set()

                while current not in finished:
                    if current in chain:
                        raise ValueError("Action history contains a cycle in execution ancestry.")

                    chain.add(current)

                    if current not in parentByIndex:
                        break

                    current = parentByIndex[current]

                finished.update(chain)

            def sourceRecord(index):
                """Preserve original provenance independently of editable settings."""
                entry = history[index]
                return {"historyIndex": index, "actionID": entry.actionID, "actionCode": deepcopy(entry.actionCode), "actionSettings": deepcopy(entry.actionSettings)}

            def resolveClass(index):
                """Resolve an action class or stop extraction with history context."""
                entry = history[index]
                code = entry.actionCode
                path = f"history[{index}]({entry.actionName})"

                if not isinstance(code, dict) or not code.get("module") or not code.get("qualname"):
                    if skipMissingActions:
                        pglMessages.warning(f"{path}: skipping action with no recorded class identity. Review downstream inputs before replay.", level=1)
                        return None
                    raise ValueError(f"{path}: this legacy entry has no recorded action class identity. It cannot be reconstructed safely from its display name alone.")

                actionClass = cls._resolveActionClass(code["module"], code["qualname"], skipMissing=skipMissingActions)

                # The resolver warns and returns None on failure. Do not pass
                # that result to issubclass() or attempt to instantiate it.
                if actionClass is None:
                    if skipMissingActions:
                        pglMessages.warning(f"{path}: skipping unavailable action {code['module']}.{code['qualname']}. Review downstream inputs before replay.", level=1)
                        return None
                    raise ValueError(
                        f"{path}: could not resolve recorded action class "
                        f"{code['module']}.{code['qualname']}. "
                        "Install the action or extract with skipMissingActions=True."
                    )

                return actionClass

            def restoreOrdinaryAction(index, actionClass):
                """Restore recorded traits without interactive configuration."""
                entry = history[index]
                path = f"history[{index}]({entry.actionName})"

                if childrenByIndex[index]:
                    raise ValueError(f"{path}: this ordinary action contains child executions. An explicit extraction adapter is needed; refusing to flatten them.")

                action = actionClass()
                cls._restoreActionSettings(action, entry.actionSettings, compatibility=compatibility, path=path)

                action.name = entry.actionName
                action.version = entry.actionVersion
                action.status = pglActionStatus.CONFIGURED
                action.error = None
                action.actionHistory = []
                action._failedActionIDs = []
                action._checkpointBaseline = {}

                currentCode = pglActionHistory.captureActionCode(action)
                recordedCode = entry.actionCode

                if recordedCode.get("status") == "captured" and currentCode.get("status") == "captured" and recordedCode.get("sha256") != currentCode.get("sha256"):
                    pglMessages.warning(f"{path}: installed source differs from recorded source.", level=1)

                return action

            def restorePipeline(index):
                """Rebuild only the recorded selection and verify its child runs."""
                entry = history[index]
                path = f"history[{index}]({entry.actionName})"
                snapshot = entry.actionSettings
                expectedFields = {"pipelineExecutionVersion", "recipeJSON", "selection", "allowCodeMismatch", "inputMode"}

                if set(snapshot) - {"compatibility", "pipelineCatalog"} != expectedFields or type(snapshot["pipelineExecutionVersion"]) is not int or snapshot["pipelineExecutionVersion"] != 2:
                    raise ValueError(f"{path}: unsupported pipeline execution snapshot; expected version 2 with recipeJSON.")

                if not isinstance(snapshot["recipeJSON"], str) or type(snapshot["allowCodeMismatch"]) is not bool:
                    raise ValueError(f"{path}: malformed pipeline execution snapshot.")
                if "compatibility" in snapshot:
                    cls._validateCompatibility(snapshot["compatibility"])

                if snapshot["inputMode"] != "providedObject":
                    raise ValueError(f"{path}: unsupported recorded pipeline input mode.")

                selection = snapshot["selection"]

                if not isinstance(selection, dict) or set(selection) != {"start", "end", "stepKeys"}:
                    raise ValueError(f"{path}: invalid recorded selection.")

                first = selection["start"]
                last = selection["end"]

                try:
                    recorded = pglPipeline.fromJSON(snapshot["recipeJSON"], strict=True, compatibility=compatibility, skipMissingActions=skipMissingActions)
                except Exception as error:
                    raise ValueError(f"{path}: could not restore the recorded pipeline recipe: {error}") from error

                if recorded is None:
                    raise ValueError(f"{path}: restoration of the recorded pipeline recipe returned None.")

                if type(first) is not int or type(last) is not int or not 0 <= first <= last < len(recorded._recordedStepKeys):
                    raise ValueError(f"{path}: recorded selection is outside the recipe.")

                selectedKeys = recorded._recordedStepKeys[first:last + 1]

                if selection["stepKeys"] != selectedKeys:
                    raise ValueError(f"{path}: selected step identities differ from the recorded recipe.")

                if recorded.name != entry.actionName or recorded.version != entry.actionVersion:
                    raise ValueError(f"{path}: pipeline identity differs from its execution history.")

                childIndices = childrenByIndex[index]

                if len(childIndices) != len(selectedKeys):
                    raise ValueError(f"{path}: successful pipeline has {len(childIndices)} child records but its selection contains {len(selectedKeys)} steps.")

                restoredActions = []
                restoredSources = {}
                expectedActions = dict(zip(recorded.stepKeys, recorded.actions))

                # The current runner is sequential. Direct children therefore have
                # the same completion order as their selected recipe steps.
                for offset, childIndex in enumerate(childIndices):
                    childEntry = history[childIndex]
                    stepKey = selectedKeys[offset]
                    expectedAction = expectedActions.get(stepKey)

                    if childEntry.actionStatus != pglActionStatus.SUCCESS:
                        raise ValueError(f"{path}: successful pipeline contains a non-successful child at history[{childIndex}].")

                    actualAction = restoreExecution(childIndex)
                    if actualAction is None and expectedAction is None:
                        childCode = childEntry.actionCode
                        childIdentity = (childCode.get("module"), childCode.get("qualname"), childEntry.actionName, childEntry.actionVersion)
                        if childIdentity != recorded._skippedRecipeIdentities[stepKey]:
                            raise ValueError(f"{path}: skipped child history[{childIndex}] differs from the recorded step identity.")
                        continue
                    if actualAction is None or expectedAction is None:
                        raise ValueError(f"{path}: availability of child history[{childIndex}] differs from the recorded recipe.")

                    if type(actualAction) is not type(expectedAction) or actualAction.name != expectedAction.name or actualAction.version != expectedAction.version:
                        raise ValueError(f"{path}: child history[{childIndex}] differs from selected step {first + offset}.")

                    if isinstance(actualAction, pglPipeline):
                        # The current runner executes nested pipelines in full.
                        # A partial or changed child recipe must not pass silently.
                        actualSettings = actualAction._toRecipeRecord()
                        expectedSettings = expectedAction._toRecipeRecord()
                    else:
                        defaulted = getattr(expectedAction, "_defaultedRecipeSettings", set())
                        expectedSettings = {field: getattr(expectedAction, field) for field in cls._configurationNames(expectedAction) if field not in defaulted}
                        actualSettings = childEntry.actionSettings

                    if cls._metadataText(actualSettings) != cls._metadataText(expectedSettings):
                        raise ValueError(f"{path}: child history[{childIndex}] configuration differs from the selected recipe step.")

                    restoredActions.append(actualAction)
                    restoredSources[stepKey] = sourceRecord(childIndex)

                if skipMissingActions and not restoredActions:
                    return None

                extracted = pglPipeline(name=recorded.name, description=recorded.description)
                extracted.version = recorded.version
                extracted.actions = restoredActions
                extracted.stepKeys = list(restoredSources)
                extracted.stepSources = restoredSources
                extracted._compatibility = compatibility
                extracted._validateStructure()
                return extracted

            def restoreExecution(index):
                """Dispatch by recorded class identity, never by display name."""
                actionClass = resolveClass(index)
                if actionClass is None:
                    return None

                if issubclass(actionClass, pglPipeline):
                    if actionClass is not pglPipeline:
                        raise TypeError(f"history[{index}]: pipeline subclasses require an explicit extraction adapter.")

                    return restorePipeline(index)

                return restoreOrdinaryAction(index, actionClass)

            actions = []
            stepKeys = []
            stepSources = {}
            omitted = []

            # Only root executions become top-level recipe steps. Descendants are
            # incorporated by restorePipeline(), never appended a second time.
            for number, index in enumerate(roots, 1):
                entry = history[index]

                if entry.actionStatus != pglActionStatus.SUCCESS:
                    omitted.append((index, entry.actionName, entry.actionStatus.name))
                    continue

                # for a window showing progress (e.g. the database viewer's Save pipeline)
                _pglStage.report(f"Rebuilding step {number} of {len(roots)} from the history: {entry.actionName}")
                action = restoreExecution(index)
                if action is None:
                    continue
                stepKey = str(uuid4())
                actions.append(action)
                stepKeys.append(stepKey)
                stepSources[stepKey] = sourceRecord(index)

            pipeline = cls(name=pipelineName)
            pipeline.actions = actions
            pipeline.stepKeys = stepKeys
            pipeline.stepSources = stepSources
            pipeline._compatibility = compatibility
            pipeline._validateStructure()

            if omitted:
                details = ", ".join(f"[{index}] {actionName}: {status}" for index, actionName, status in omitted)
                pglMessages.warning(f"Extraction omitted non-successful top-level attempts and their child executions: {details}. Partial effects from those attempts are not reproduced.", level=2)

            if actionable._failedActionIDs:
                pglMessages.warning("The source working object contains unresolved failed attempts. Run the edited recipe on a clean input, not the failed working object.", level=2)

            return pipeline

        except Exception as error:
            # Stop the entire extraction; never return a partially restored recipe.
            # KeyboardInterrupt and SystemExit are intentionally not caught.
            pglMessages.warning(
                f"Cannot extract pipeline {pipelineName!r}: "
                f"{type(error).__name__}: {error} "
                "No pipeline was returned; source history was not modified. Returning None.",
                level=2,
            )
            return None
    
    def _resolveRunRange(self, start=None, end=None):
        """Resolve an inclusive top-level range before any scientific execution."""
        self._validateStructure()

        if not self.actions:
            raise ValueError("Cannot run an empty pipeline.")

        first = 0 if start is None else self._resolveStep(start)
        last = len(self.actions) - 1 if end is None else self._resolveStep(end)

        if first > last:
            raise ValueError(f"Pipeline start [{first}] is after end [{last}].")

        return first, last
    
    def _checkExecutionSteps(self, first, last, *, compatibility, allowCodeMismatch, path="pipeline"):
        """Check required inputs and source expectations for selected recipe steps.

        This compares inspect snapshots, not complete dependency environments.
        Unselected steps are not checked for execution compatibility.
        """
        import hashlib

        self._validateStructure()

        for index in range(first, last + 1):
            action = self.actions[index]
            stepKey = self.stepKeys[index]
            stepPath = f"{path}[{index}]({action.name})"
            if not isinstance(action, pglPipeline):
                action._checkPipelineRunInputs(stepPath)
            source = self.stepSources.get(stepKey)
            if compatibility == "strict" and getattr(action, "_defaultedRecipeSettings", None):
                added = ", ".join(sorted(action._defaultedRecipeSettings))
                raise ValueError(f"{stepPath}: strict replay requires explicit settings for {added}. Configure them or use compatibility='loose'.")

            if source is not None:
                recorded = source.get("actionCode")

                if not isinstance(recorded, dict):
                    raise ValueError(f"{stepPath}: malformed recorded code metadata.")

                if recorded.get("module") != type(action).__module__ or recorded.get("qualname") != type(action).__qualname__:
                    raise ValueError(f"{stepPath}: action class differs from its historical source association.")

                if recorded.get("status") == "captured":
                    sourceText = recorded.get("source")
                    expectedHash = recorded.get("sha256")

                    if not isinstance(sourceText, str) or not isinstance(expectedHash, str) or hashlib.sha256(sourceText.encode("utf-8")).hexdigest() != expectedHash:
                        raise ValueError(f"{stepPath}: recorded source snapshot has an invalid hash.")

                    installed = pglActionHistory.captureActionCode(action)
                    matches = installed.get("status") == "captured" and installed.get("sha256") == expectedHash

                    if not matches:
                        reason = "installed source differs" if installed.get("status") == "captured" else "installed source cannot be inspected"

                        if not allowCodeMismatch:
                            raise ValueError(f"{stepPath}: {reason}. Use matching source or select compatibility='loose' after review.")

                        pglMessages.warning(f"{stepPath}: {reason}. Replaying with the currently installed action.", level=1)

                else:
                    pglMessages.warning(f"{stepPath}: historical source was unavailable; code equivalence cannot be verified.", level=0)

            if isinstance(action, pglPipeline):
                if not action.actions:
                    raise ValueError(f"{stepPath}: nested pipeline is empty.")

                action._checkExecutionSteps(0, len(action.actions) - 1, compatibility=compatibility, allowCodeMismatch=allowCodeMismatch, path=stepPath)
                
    def _captureHistorySettings(self):
        """Return the prepared recipe and selection for this execution.

        Preparation happens before the ordinary action runner marks this
        pipeline running. No live child action objects enter parent history.
        """
        snapshot = getattr(self, "_pipelineExecutionSnapshot", None)

        if snapshot is None:
            raise RuntimeError("Pipeline execution was not prepared through pipeline.run().")

        return deepcopy(snapshot)


###########################################################################
# A pipeline step that runs a saved pipeline
###########################################################################
class pglPipelineReference(pglAction):
    """A pipeline step that runs a saved pipeline (by its pipelineID) as it is
    saved when the pipeline runs, not as it was when the step was added.

    Running a pipeline (pipeline.run(), session.run(), or a run started
    from the database viewer) replaces this step with the saved pipeline's
    steps, loaded then (and any of theirs likewise), so each runs and is
    recorded in the session's history as an action of its own.

    Example:
        pipeline.insert(pglPipelineReference(pipelineID=12))
    """
    pipelineID = Int(default_value=None, allow_none=True, help="The saved pipeline it runs (its ID in the database's pipelines)")

    # ==============================================================
    def configure(self, *, session=None, **kwargs) -> None:
        """Choose the saved pipeline (pipelineID=); the step is named for it (e.g. "pipeline 12")."""
        if kwargs.get("pipelineID") is not None: self.name = f"pipeline {kwargs['pipelineID']}"
        super().configure(session=session, **kwargs)

    # ==============================================================
    def print(self, verbose=False):
        pglMessages.print(f"pglPipelineReference: runs saved pipeline {self.pipelineID} as it is saved when the pipeline runs")

    # ==============================================================
    def _run(self, session):
        """Run on its own (not as a step of a pipeline being run, which runs the saved pipeline's steps in its place): the saved
        pipeline, loaded from the default database, as a pipeline within this action."""
        if self.pipelineID is None: raise ValueError("Choose the saved pipeline to run (pipelineID).")
        saved = pglPipeline.loadPipeline(self.pipelineID)
        if saved is None: raise ValueError(f"Saved pipeline {self.pipelineID} could not be loaded.")
        result = saved.run(session=session)
        if result is None: raise RuntimeError(f"Saved pipeline {self.pipelineID} ({saved.name!r}) did not complete: {saved.error}")
        return result
