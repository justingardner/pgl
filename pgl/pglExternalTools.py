################################################################
#   filename: pglExternalTools.py
#    purpose: External-tool execution context and provenance
#         by: JLG
#       date: Nov 15, 2026
################################################################

#############
# Imports
#############
from .pglActionProgress import actionProgress, operationProgress, currentProgress, progressCall, statusOutput, noProgressBar, daskProgress
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime, timezone
import math
import time
from uuid import uuid4


# Track execution ownership without passing a recorder through every call.
# Nested actions temporarily replace this value and then restore their parent.
_activeExecutionRecorder = ContextVar("pglActiveExecutionRecorder", default=None)


################################################################
# Get the current execution recorder
################################################################
def getExecutionRecorder(): return _activeExecutionRecorder.get()


################################################################
# Validate and copy portable provenance
################################################################
def _copyProvenance(value):
    """Return independent JSON-compatible metadata without coercing values.

    Accepts built-in dictionaries, lists, strings, finite numbers, Booleans,
    and None. Rejects cycles, non-string keys, and arbitrary runtime objects.

    Validation happens before records are installed in a recorder.
    """
    active = set()

    def validate(item):
        if item is None or type(item) in (str, bool, int): return

        if type(item) is float:
            if not math.isfinite(item): raise ValueError("Provenance numbers must be finite.")
            return

        if type(item) not in (dict, list):
            raise TypeError(f"Unsupported provenance type: {type(item).__name__}.")

        identity = id(item)
        if identity in active: raise ValueError("Provenance must not contain circular references.")

        active.add(identity)

        try:
            if type(item) is dict:
                for key, child in item.items():
                    if type(key) is not str: raise TypeError("Provenance dictionary keys must be strings.")
                    validate(child)
            else:
                for child in item: validate(child)
        finally:
            active.remove(identity)

    validate(value)
    return deepcopy(value)


################################################################
# Capture baseline runtime information
################################################################
def getRuntimeEnvironment():
    """Capture baseline runtime metadata without launching external tools.

    Reads OS information and installed Python distribution metadata, and
    who ran it and where (ranBy, ranOn: _ranByAndOn). Does not import those
    distributions, inspect credentials, dump environment variables, or
    create files.

    Installed distribution versions are an inventory, not proof of which
    packages were imported or of their exact source contents.

    Tool builds, effective tool environments, containers, GPU libraries,
    and source-control state require additional capture in later adapters.
    Their absence is explicitly recorded rather than inferred.

    Every call takes a fresh snapshot. No process-wide inventory cache hides
    packages installed or changed between executions.
    """
    import importlib.metadata
    import platform
    import struct
    import sys

    environment = {
        "schemaVersion": 1,
        "capturedAt": datetime.now(timezone.utc).isoformat(),
        "operatingSystem": {},
        "python": {
            "version": sys.version,
            "implementation": sys.implementation.name,
            "cacheTag": sys.implementation.cache_tag,
            "pointerBits": struct.calcsize("P") * 8,
        },
        "packages": {
            "status": "captured",
            "distributions": [],
            "errors": [],
        },
        "notCaptured": [
            "External executable identities and builds",
            "Effective external-tool environment and execution controls",
            "Container image identity",
            "GPU and numerical backend runtime details",
            "Source-control revision and local modifications",
        ],
    }

    # who ran it and where (the computer's name is recorded there, not in operatingSystem)
    environment.update(_ranByAndOn())

    try:
        system = platform.uname()
        environment["operatingSystem"] = {
            "status": "captured",
            "system": system.system,
            "release": system.release,
            "version": system.version,
            "machine": system.machine,
        }

        if system.system == "Darwin":
            environment["operatingSystem"]["macOSVersion"] = platform.mac_ver()[0]

        if system.system == "Linux":
            try:
                release = platform.freedesktop_os_release()
                environment["operatingSystem"]["distribution"] = {
                    key: release[key]
                    for key in ("ID", "ID_LIKE", "NAME", "VERSION_ID", "VERSION", "PRETTY_NAME")
                    if key in release
                }
            except Exception as error:
                environment["operatingSystem"]["distribution"] = {
                    "status": "unavailable",
                    "errorType": type(error).__name__,
                }

    except Exception as error:
        environment["operatingSystem"] = {
            "status": "unavailable",
            "errorType": type(error).__name__,
        }

    packages = environment["packages"]

    try:
        for distribution in importlib.metadata.distributions():
            try:
                name = distribution.metadata.get("Name")
                version = distribution.version

                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Distribution has no usable name.")
                if not isinstance(version, str) or not version.strip():
                    raise ValueError("Distribution has no usable version.")

                # Retain repeated distribution records rather than silently
                # selecting one of several installations with the same name.
                packages["distributions"].append({"name": name, "version": version})

            except Exception as error:
                packages["errors"].append({
                    "errorType": type(error).__name__,
                    "description": "Could not identify an installed distribution.",
                })

    except Exception as error:
        packages["status"] = "partial" if packages["distributions"] else "unavailable"
        packages["errors"].append({
            "errorType": type(error).__name__,
            "description": "Could not complete the installed distribution inventory.",
        })

    if packages["errors"] and packages["status"] == "captured":
        packages["status"] = "partial"

    packages["distributions"].sort(key=lambda item: (item["name"].casefold(), item["version"]))
    return _copyProvenance(environment)


# ================================================================
def _ranByAndOn():
    """Who ran an execution and where, for its history: {"ranBy": {"username", "from"}, "ranOn": {"hostname", "runner"}}.

    username: whoever started a run (pglActionRunner sets PGL_RAN_BY to the creator name of the settings it was started with), else the
    creator name of the database settings (pglDatabaseSettings.creatorName(): the account, else the database creator name), else the OS login; from: which
    ("run", "settings" or "login"). hostname: the computer's name; runner: the kind of runner that ran it (PGL_RUNNER), or None."""
    import getpass
    import os
    import socket
    from .pglMessages import pglMessages

    username, source = os.environ.get("PGL_RAN_BY") or None, "run"
    if username is None:
        try:
            from .pglDatabase import pglDatabase
            with pglMessages.collectWarnings(): settings = pglDatabase.getSettings()
            username, source = (str(settings.creatorName()).strip() or None) if settings is not None else None, "settings"
        except Exception:
            username = None
    if username is None:
        try: username, source = getpass.getuser(), "login"
        except Exception: username, source = None, None
    try: hostname = socket.gethostname() or None
    except Exception: hostname = None
    return {"ranBy": {"username": username, "from": source}, "ranOn": {"hostname": hostname, "runner": os.environ.get("PGL_RUNNER") or None, "machine": _machine()}}


# the computer this process runs on (_machine), measured once
_machineMeasured = None


def _machine():
    """The computer this process runs on, measured once a process, for each execution's history (ranOn, _ranByAndOn) and its run's
    record (pglActionRunner): {"os": its operating system and version, "cpu": the processor's model, "cpus": the computer's CPUs, "cpusUsable": those this process may use
    (fewer in a Slurm job), "memoryGB": the computer's memory, "gpus": the NVIDIA GPUs it may use (their names), "slurm": for a Slurm
    batch job, {"jobID", "node", "partition", "cpus", "memoryGB" (asked of Slurm), "gpus" (their count), "features" (the node's, as
    Slurm lists them, e.g. CPU_GEN:SKX)}}. What cannot be found is left out. A Sherlock run's container gets Slurm's variables and the
    node's features and GPUs from its batch job (pglActionRunnerSherlock._containerShell), since Slurm's programs are not in it."""
    global _machineMeasured
    if _machineMeasured is None:
        try: _machineMeasured = _measureMachine()
        except Exception: _machineMeasured = {}
    return dict(_machineMeasured)


def _measureMachine():
    """_machine's measurement (may raise)."""
    import os
    import platform
    import shutil
    import subprocess

    def sysctl(name):
        try: return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip() or None
        except (OSError, subprocess.SubprocessError): return None

    def number(text, kind=int):
        try: return kind(text)
        except (TypeError, ValueError): return None

    machine = {}
    if platform.system() == "Darwin":
        machine["os"] = f"macOS {platform.mac_ver()[0]}".strip()
        machine["cpu"] = sysctl("machdep.cpu.brand_string")
        memory = number(sysctl("hw.memsize"))
        if memory: machine["memoryGB"] = round(memory / 2**30, 1)
    else:
        # the distribution (in a container, the container's) and the kernel (the computer's)
        try: release = dict(line.split("=", 1) for line in open("/etc/os-release", encoding="utf-8", errors="replace").read().splitlines() if "=" in line)
        except OSError: release = {}
        name = release.get("PRETTY_NAME", "").strip().strip('"')
        machine["os"] = (f"{name} ({platform.system()} {platform.release()})" if name else f"{platform.system()} {platform.release()}").strip() or None
        try: cpuinfo = open("/proc/cpuinfo", encoding="utf-8", errors="replace").read()
        except OSError: cpuinfo = ""
        model = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.split(":", 1)[0].strip() in ("model name", "Model") and ":" in line), None)
        machine["cpu"] = " ".join(model.split()) if model else None
        try: meminfo = open("/proc/meminfo", encoding="utf-8", errors="replace").read()
        except OSError: meminfo = ""
        total = next((number(line.split()[1]) for line in meminfo.splitlines() if line.startswith("MemTotal:") and len(line.split()) > 1), None)
        if total: machine["memoryGB"] = round(total / 2**20, 1)
    machine["cpu"] = machine.get("cpu") or platform.processor() or None
    machine["cpus"] = os.cpu_count()
    if hasattr(os, "sched_getaffinity"): machine["cpusUsable"] = len(os.sched_getaffinity(0))
    # GPUs: as the batch job found them (PGL_GPUS: "name, memory; ..."), else nvidia-smi here
    listed = os.environ.get("PGL_GPUS")
    if listed is None and shutil.which("nvidia-smi"):
        try: listed = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip().replace("\n", ";")
        except (OSError, subprocess.SubprocessError): listed = None
    gpus = [entry.split(",")[0].strip() for entry in (listed or "").split(";") if entry.strip()]
    if gpus: machine["gpus"] = gpus
    if os.environ.get("SLURM_JOB_ID"):
        memory = number(os.environ.get("SLURM_MEM_PER_NODE"))
        jobGPUs = os.environ.get("SLURM_GPUS_ON_NODE") or (str(len(os.environ["SLURM_JOB_GPUS"].split(","))) if os.environ.get("SLURM_JOB_GPUS") else None)
        slurm = {"jobID": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"), "partition": os.environ.get("SLURM_JOB_PARTITION"),
                 "cpus": number(os.environ.get("SLURM_CPUS_PER_TASK")), "memoryGB": round(memory / 1024, 1) if memory else None, "gpus": number(jobGPUs),
                 "features": [feature for feature in (os.environ.get("PGL_NODE_FEATURES") or "").split(",") if feature and feature != "(null)"]}
        machine["slurm"] = {key: value for key, value in slurm.items() if value not in (None, [], "")}
    return {key: value for key, value in machine.items() if value not in (None, [], {})}


def _machineText(machine, withOS=True):
    """A computer's measurement (_machine) in a line: e.g. "Rocky Linux 8.10 (Linux 4.18.0); Intel Xeon Gold 5118 CPU @ 2.30GHz; 4 of 24
    CPUs; 32 GB of 191.9 GB memory; 1 GPU (Tesla V100-PCIE-32GB); Slurm job 123 on sh03-01n12, partition normal". withOS=False leaves the
    operating system out (an action's history shows it with Python, as System). "" for none."""
    if not isinstance(machine, dict) or not machine: return ""
    slurm = machine.get("slurm") or {}

    def size(value): return f"{value:g} GB"

    parts = [machine["os"]] if withOS and machine.get("os") else []
    if machine.get("cpu"): parts.append(machine["cpu"])
    used, total = slurm.get("cpus") or machine.get("cpusUsable"), machine.get("cpus")
    if total: parts.append(f"{used} of {total} CPUs" if used and used != total else f"{total} CPUs")
    usedMemory, totalMemory = slurm.get("memoryGB"), machine.get("memoryGB")
    if totalMemory: parts.append(f"{size(usedMemory)} of {size(totalMemory)} memory" if usedMemory and usedMemory != totalMemory else f"{size(totalMemory)} memory")
    gpus = machine.get("gpus") or []
    if gpus: parts.append(f"{len(gpus)} GPU{'s' if len(gpus) != 1 else ''} ({', '.join(sorted(set(gpus)))})")
    elif slurm.get("gpus"): parts.append(f"{slurm['gpus']} GPU{'s' if slurm['gpus'] != 1 else ''}")
    if slurm.get("jobID"):
        parts.append(f"Slurm job {slurm['jobID']}" + (f" on {slurm['node']}" if slurm.get("node") else "") + (f", partition {slurm['partition']}" if slurm.get("partition") else ""))
    return "; ".join(parts)


################################################################
# Execution recorder
################################################################
class pglExecutionRecorder:
    """Collect portable provenance for one action or standalone execution.

    actionID:
        UUID of the owning action execution, or None for standalone use.

    Construction captures baseline environment information unless an explicit
    environment snapshot is supplied.

    activate() installs this recorder only for the enclosed execution context.
    close() freezes recording and marks unfinished invocations incomplete.

    Records are private. Export methods return independent copies so callers
    cannot accidentally mutate execution provenance through returned values.

    This initial implementation records invocation metadata only. It does not
    execute commands, publish files, or implement the artifact registry.

    Concurrent mutation of one recorder is unsupported. Worker threads and
    processes will need explicit execution-context/record-merging support.
    """

    def __init__(self, actionID=None, *, environment=None):
        if actionID is not None:
            if not isinstance(actionID, str) or not actionID.strip():
                raise ValueError("actionID must be a nonblank string or None.")

        snapshot = getRuntimeEnvironment() if environment is None else _copyProvenance(environment)
        if type(snapshot) is not dict: raise TypeError("environment must be a dictionary.")

        self._actionID = actionID
        self._environment = snapshot
        self._invocations = []
        self._openInvocations = {}
        self._active = False
        self._closed = False

    @property
    def actionID(self): return self._actionID

    @property
    def isClosed(self): return self._closed

    ################################################################
    # Activate recording for this execution context
    ################################################################
    @contextmanager
    def activate(self):
        """Activate this recorder and restore the previous one on every exit."""
        self._requireOpen()
        if self._active: raise RuntimeError("This recorder is already active.")

        token = _activeExecutionRecorder.set(self)
        self._active = True

        try:
            yield self
        finally:
            try:
                _activeExecutionRecorder.reset(token)
            finally:
                self._active = False

    def _requireOpen(self):
        if self._closed: raise RuntimeError("This execution recorder is closed.")

    ################################################################
    # Begin an invocation before attempting execution
    ################################################################
    def beginInvocation(self, specification):
        """Record an invocation attempt and return its UUID.

        specification is a JSON-compatible dictionary prepared by a tool
        adapter. It will describe executable identity, parameters, arguments,
        declared inputs/outputs, and relevant effective environment.

        The caller must redact secrets before supplying metadata. This generic
        recorder cannot infer which arbitrary argument values are sensitive.
        """
        self._requireOpen()
        specification = _copyProvenance(specification)
        if type(specification) is not dict: raise TypeError("specification must be a dictionary.")

        invocationID = str(uuid4())
        record = {
            "schemaVersion": 1,
            "invocationID": invocationID,
            "actionID": self._actionID,
            "specification": specification,
            "status": "running",
            "startedAt": datetime.now(timezone.utc).isoformat(),
            "endedAt": None,
            "durationSeconds": None,
            "result": {},
            "error": None,
        }

        self._invocations.append(record)
        self._openInvocations[invocationID] = (record, time.perf_counter())
        return invocationID

    ################################################################
    # Complete an invocation
    ################################################################
    def finishInvocation(self, invocationID, *, status="success", result=None, error=None):
        """Finalize one attempt after execution and output validation.

        status is success, failed, or interrupted.
        result holds portable execution/output details.
        error is an explicitly prepared, JSON-compatible diagnostic dictionary.

        Tool adapters decide whether a result is successful. A subprocess
        exiting zero alone does not establish scientific output validity.
        """
        self._requireOpen()

        if status not in ("success", "failed", "interrupted"):
            raise ValueError("Invocation status must be success, failed, or interrupted.")

        if not isinstance(invocationID, str) or invocationID not in self._openInvocations:
            raise ValueError("Invocation is unknown or has already been finalized.")

        result = {} if result is None else _copyProvenance(result)
        error = None if error is None else _copyProvenance(error)

        if type(result) is not dict: raise TypeError("result must be a dictionary.")
        if error is not None and type(error) is not dict: raise TypeError("error must be a dictionary or None.")
        if status == "success" and error is not None:
            raise ValueError("A successful invocation must not have an error record.")

        record, started = self._openInvocations[invocationID]
        record.update({
            "status": status,
            "endedAt": datetime.now(timezone.utc).isoformat(),
            "durationSeconds": max(0.0, time.perf_counter() - started),
            "result": result,
            "error": error,
        })
        del self._openInvocations[invocationID]

    ################################################################
    # Validate completion before reporting action success
    ################################################################
    def requireComplete(self):
        """Reject an execution that left tool attempts without outcomes."""
        self._requireOpen()
        if self._openInvocations:
            raise RuntimeError(f"{len(self._openInvocations)} tool invocation(s) were not finalized.")

    ################################################################
    # Freeze recording
    ################################################################
    def close(self):
        """Freeze records, retaining unfinished attempts as incomplete.

        Incomplete means no verified outcome was supplied. It does not claim
        that an external process was stopped or that its files were removed.
        """
        if self._closed: return

        for record, started in self._openInvocations.values():
            record.update({
                "status": "incomplete",
                "endedAt": datetime.now(timezone.utc).isoformat(),
                "durationSeconds": max(0.0, time.perf_counter() - started),
                "error": {
                    "kind": "missingOutcome",
                    "message": "Recording ended before this invocation supplied a verified outcome.",
                },
            })

        self._openInvocations.clear()
        self._closed = True

    ################################################################
    # Export independent metadata snapshots
    ################################################################
    def exportEnvironment(self): return deepcopy(self._environment)

    def exportInvocations(self): return deepcopy(self._invocations)
    
    ################################################################
    # Register a named scientific output
    ################################################################
    def registerProduct(self, name, kind, *, artifacts=None, inputProductIDs=None, metadata=None, invocationIDs=None, productID=None, label=None):
        """Record a named product produced by this execution.

        Does not copy files, attach payloads, or establish scientific validity.

        artifacts:
            Named references to files already attached to the working session.
            Each entry contains attachmentName, sha256, and size_bytes.

        inputProductIDs:
            Exact upstream product identities consumed to produce this product.

        metadata:
            Portable scientific associations such as scan UUIDs, original
            volume indices, reference identities, and transform conventions.

        invocationIDs:
            Producing tool invocations from this recorder. None selects all
            successful invocations recorded so far. Supply an explicit list
            when a product uses only a subset.

        productID:
            Optional preallocated canonical UUID. Allows metadata and payloads
            to identify their producing product before registration.
            None generates a new UUID as before.

            This recorder checks uniqueness within its execution. The owning
            action checks for collisions in the destination session history.

        label:
            Optional readable title of what it holds (e.g. "Head motion
            estimates"), for listings such as the database viewer's history.
            Recorded as the record's "label"; name stays the selector.

        Returns an independent product record. Metadata is copied at
        registration; editing the returned record does not update provenance.

        Action completion determines whether the recorded product is committed
        or uncommitted. A successful subprocess alone does not commit a product.
        """
        import re
        from uuid import UUID, uuid4

        self._requireOpen()

        if self._actionID is None:
            raise ValueError("Scientific product registration requires an action execution.")

        for fieldName, value in (("name", name), ("kind", kind)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Product {fieldName} must be a nonblank string.")
            if any(character in value for character in ("\x00", "\n", "\r")):
                raise ValueError(f"Product {fieldName} must not contain NUL or newlines.")

        products = getattr(self, "_products", [])
        if any(record["name"] == name for record in products):
            raise ValueError(f"This execution already registered product {name!r}.")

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

        if any(record["productID"] == productID for record in products):
            raise ValueError("This execution already registered the supplied productID.")
        if label is not None and (not isinstance(label, str) or any(character in label for character in ("\x00", "\n", "\r"))):
            raise ValueError("A product label must be a one-line string.")

        artifacts = {} if artifacts is None else _copyProvenance(artifacts)
        metadata = {} if metadata is None else _copyProvenance(metadata)
        inputProductIDs = [] if inputProductIDs is None else _copyProvenance(inputProductIDs)

        if type(artifacts) is not dict or type(metadata) is not dict:
            raise TypeError("artifacts and metadata must be dictionaries.")
        if type(inputProductIDs) is not list:
            raise TypeError("inputProductIDs must be a list.")

        for identifier in inputProductIDs:
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError("Input product identities must be nonblank strings.")
        if len(set(inputProductIDs)) != len(inputProductIDs):
            raise ValueError("Input product identities must not contain duplicates.")
        if productID in inputProductIDs:
            raise ValueError("A product cannot identify itself as an upstream input.")

        for role, artifact in artifacts.items():
            if not isinstance(role, str) or not role.strip():
                raise ValueError("Artifact roles must be nonblank strings.")
            if type(artifact) is not dict or set(artifact) != {"attachmentName", "sha256", "size_bytes"}:
                raise ValueError("Artifact references require attachmentName, sha256, and size_bytes.")

            attachmentName = artifact["attachmentName"]
            if not isinstance(attachmentName, str) or not attachmentName.strip():
                raise ValueError("Artifact attachmentName must be nonblank.")
            if not isinstance(artifact["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"]) is None:
                raise ValueError("Artifact identity requires a lowercase SHA-256.")
            if type(artifact["size_bytes"]) is not int or artifact["size_bytes"] < 0:
                raise ValueError("Artifact size_bytes must be a nonnegative integer.")

        successfulInvocations = {
            record["invocationID"]
            for record in self._invocations
            if record["status"] == "success"
        }

        if invocationIDs is None:
            invocationIDs = [
                record["invocationID"]
                for record in self._invocations
                if record["status"] == "success"
            ]
        else:
            invocationIDs = _copyProvenance(invocationIDs)
            if type(invocationIDs) is not list:
                raise TypeError("invocationIDs must be a list or None.")
            if any(not isinstance(identifier, str) for identifier in invocationIDs):
                raise ValueError("Invocation identities must be strings.")
            if len(set(invocationIDs)) != len(invocationIDs):
                raise ValueError("Invocation identities must not contain duplicates.")
            if set(invocationIDs) - successfulInvocations:
                raise ValueError("Producing invocations must be successful calls from this execution.")

        record = {
            "schemaVersion": 1,
            "productID": productID,
            "name": name,
            "kind": kind,
            "producerActionID": self._actionID,
            "producerInvocationIDs": list(invocationIDs),
            "inputProductIDs": inputProductIDs,
            "artifacts": artifacts,
            "metadata": metadata,
        }
        if label is not None and label.strip(): record["label"] = label.strip()

        self._products = [*products, record]
        return deepcopy(record)

    ################################################################
    # Export product metadata independently of payloads
    ################################################################
    def exportProducts(self):
        """Return independent product records, including before finalization."""
        return deepcopy(getattr(self, "_products", []))
    
    ################################################################
    # Record an explicitly resolved scientific dependency
    ################################################################
    def recordProductInput(self, selector, product, *, checkpoint=None):
        """Record exact product consumption and optional saved-owner identity.

        Called by product-selector resolution inside an action.

        checkpoint:
            Optional database-qualified saved checkpoint of the supplied
            working session owner. Its presence does not prove that an
            unsaved product already exists in that checkpoint.

            None means no qualified saved-owner reference was established.
            Never infer identity from current database settings.

        New records use schemaVersion=3 and keep history lightweight: the
        product is recorded as a reference (identity fields plus the SHA-256
        of its canonical record, productRecordHash) rather than a copy, since
        the full record already lives in the producing action's history.
        Earlier schemaVersion 1/2 records carrying full copies are not
        rewritten.

        Repeated identical consumption is deduplicated. Consumption through
        different checkpoint identities remains distinct, including equal
        numeric session IDs in different databases.

        Does not read payloads, connect to SQL, or establish scientific validity.
        """
        from uuid import UUID

        self._requireOpen()
        if self._actionID is None:
            raise ValueError("Product consumption recording requires an action execution.")

        selector = _copyProvenance(selector)
        product = _copyProvenance(product)
        checkpoint = None if checkpoint is None else _copyProvenance(checkpoint)

        if type(selector) is not dict or type(product) is not dict:
            raise TypeError("Product selection and record must be dictionaries.")
        if product.get("recordStatus") != "committed":
            raise ValueError("Only committed products can be consumed.")

        for field in ("productID", "producerActionID", "name", "kind"):
            if not isinstance(product.get(field), str) or not product[field].strip():
                raise ValueError(f"Consumed product has no usable {field}.")

        if checkpoint is not None:
            if type(checkpoint) is not dict or set(checkpoint) != {"databaseID", "sessionID", "databaseName"}:
                raise ValueError("Invalid consumed-product checkpoint reference.")

            sessionID = checkpoint["sessionID"]
            if type(sessionID) is not int or not 0 <= sessionID <= 9223372036854775807:
                raise ValueError("Consumed-product sessionID must be a nonnegative PostgreSQL bigint.")

            databaseID = checkpoint["databaseID"]
            if not isinstance(databaseID, str):
                raise ValueError("Consumed-product databaseID must be a canonical UUID string.")

            try:
                parsedID = UUID(databaseID)
            except (ValueError, AttributeError):
                raise ValueError("Invalid consumed-product databaseID.") from None

            if str(parsedID) != databaseID or parsedID.int == 0:
                raise ValueError("Consumed-product databaseID must be canonical and nonzero.")

            databaseName = checkpoint["databaseName"]
            if (
                not isinstance(databaseName, str) or not databaseName.strip()
                or any(character in databaseName for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("Consumed-product databaseName must be a nonblank profile label without NUL or newlines.")

        reference = {field: product[field] for field in ("productID", "producerActionID", "name", "kind", "recordStatus")}
        reference["sha256"] = self.productRecordHash(product)
        record = {
            "schemaVersion": 3,
            "selector": selector,
            "product": reference,
            "checkpoint": checkpoint,
        }
        inputs = getattr(self, "_productInputs", [])

        # Preserve the existing selector/product distinctions and additionally
        # distinguish the saved owner through which consumption occurred.
        if record not in inputs:
            self._productInputs = [*inputs, record]

    ################################################################
    # Identify a product record without copying it
    ################################################################
    @staticmethod
    def productRecordHash(product):
        """Return the SHA-256 of a product record's canonical JSON encoding.

        Product records are JSON-compatible (_copyProvenance), so the same
        record restored from saved history hashes identically. Session export
        uses this to match recorded consumption to the producer's record.
        """
        import hashlib
        import json

        encoded = json.dumps(product, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    ################################################################
    # Export resolved product dependencies
    ################################################################
    def exportProductInputs(self):
        """Return independent input records without reading payloads."""
        return deepcopy(getattr(self, "_productInputs", []))
    
################################################################
# External-tool execution result
################################################################
class pglToolResult:
    """One external-command result with its execution provenance.

    Log files remain available after execution, including failed execution.
    The caller owns their retention until managed artifact integration exists.

    provenance returns an independent snapshot. Local paths are diagnostic
    runtime locations, not portable checkpoint payload references.
    """

    def __init__(self, invocationID, *, logDirectory=None):
        self.invocationID = invocationID
        self.returnCode = None
        self.status = "running"
        self.logDirectory = logDirectory
        self.stdoutPath = None
        self.stderrPath = None
        self._provenance = {}

    @property
    def provenance(self): return deepcopy(self._provenance)

    def print(self):
        """Print a short execution summary without dumping command output."""
        from .pglMessages import pglMessages

        pglMessages.print(f"Tool execution: {self.status}, return code: {self.returnCode}")
        if self.stdoutPath is not None: pglMessages.print(f"stdout: {self.stdoutPath}")
        if self.stderrPath is not None: pglMessages.print(f"stderr: {self.stderrPath}")

    def saveProvenance(self, filename):
        """Write provenance to a new JSON file without overwriting."""
        import json
        from pathlib import Path

        path = Path(filename).expanduser().absolute()
        content = json.dumps(self._provenance, sort_keys=True, indent=2, allow_nan=False)

        with path.open("x", encoding="utf-8") as target:
            target.write(content)

        return path
    
    @property
    def outputs(self):
        """Return independent declared output records, or an empty dictionary."""
        invocation = self._provenance.get("invocation", {})
        return deepcopy(invocation.get("result", {}).get("outputs", {}))


################################################################
# External-tool execution error
################################################################
class pglToolExecutionError(RuntimeError):
    """Execution failure carrying the failed result and retained log paths."""

    def __init__(self, message, result):
        super().__init__(message)
        self.result = result


################################################################
# Report an external-tool prerequisite failure at the action boundary
################################################################
class pglToolSetupError(RuntimeError):
    """A tool could not be located, configured, or verified for execution."""


################################################################
# Shared external-tool runner
################################################################
class pglExternalTool:
    """Execute external commands with automatic execution provenance.

    executable:
        Optional default command name or executable path.

    directory:
        Optional explicit installation executable directory. Bare command
        names are resolved only within this directory when it is supplied.

    Package adapters will add version probes, command definitions, scientific
    output validation, and installation procedures.

    This base runner does not:
        Interpret arbitrary arguments as scientific inputs/outputs.
        Validate scientific results.
        Install missing tools.
        Execute through a shell.
        Register logs or outputs as session-derived artifacts.

    Commands and log contents may contain sensitive information. Do not pass
    credentials in arguments. Package adapters must implement redaction before
    supporting commands with sensitive parameters.

    Concurrent commands must not share one active recorder. Parallel execution
    requires explicit per-execution contexts and record aggregation.
    """

    # Record only relevant, explicitly selected environment controls.
    # Never dump the complete environment, PATH, or authentication variables.
    recordedEnvironmentNames = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
        "LANG",
        "LC_ALL",
        "LC_NUMERIC",
    )
    # Subclasses opt into automatic registration by declaring toolName.
    # Intermediate adapter bases can omit it.
    toolName = None
    toolLabel = None
    multipleInstallations = True
    resolvedLocationField = None

    configurationFields = {
        "directory": {
            "type": "path",
            "default": "",
            "label": "Executable directory",
            "help": "Directory containing the executables. Leave blank for automatic discovery.",
        },
    }
    _toolRegistry = {}

    def __init_subclass__(cls, **kwargs):
        """Register a named adapter when its module is imported.

        Does not instantiate the tool, discover executables, or install anything.
        Intermediate subclasses must declare their own toolName to register.

        Reloading the same module/class replaces its previous class object.
        A different class attempting to use that name is rejected.
        """
        import re

        super().__init_subclass__(**kwargs)
        name = cls.__dict__.get("toolName")
        if name is None: return

        if not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_-]*", name) is None:
            raise ValueError("toolName must be a lowercase identifier such as 'afni' or 'glmsingle'.")

        previous = pglExternalTool._toolRegistry.get(name)
        if previous is not None and previous is not cls:
            previousIdentity = (previous.__module__, previous.__qualname__)
            currentIdentity = (cls.__module__, cls.__qualname__)
            if previousIdentity != currentIdentity:
                raise ValueError(f"Tool name {name!r} is already registered by another adapter.")

        pglExternalTool._toolRegistry[name] = cls

    @classmethod
    def registeredTools(cls):
        """Return registered adapter classes without probing installations."""
        if cls is pglExternalTool:
            return dict(sorted(pglExternalTool._toolRegistry.items()))

        name = cls.__dict__.get("toolName")
        if name is None or pglExternalTool._toolRegistry.get(name) is not cls:
            raise ValueError("This adapter is not registered under its own toolName.")

        return {name: cls}


    @staticmethod
    def _toolSettingsPath(configFile=None):
        """Resolve configuration without reading tool payloads.

        Explicit configFile bypasses ordinary user-settings discovery.
        This also permits isolated tests without touching user profiles.
        """
        from pathlib import Path

        if configFile is not None:
            return Path(configFile).expanduser().absolute()

        from .pglSettings import pglSettingsManager

        directory = pglSettingsManager.getPGLSettingsDir()
        if directory is None:
            raise OSError("Could not access the PGL settings directory.")

        return Path(directory) / "tools.json"

    @staticmethod
    def _writeToolSettings(path, document):
        """Atomically replace configuration after complete JSON encoding.

        Does not install tools, modify scientific settings, or delete entries.
        Concurrent configuration writers are unsupported.
        """
        import json
        import os
        import tempfile

        document = _copyProvenance(document)
        content = (
            json.dumps(document, sort_keys=True, indent=4, ensure_ascii=False, allow_nan=False)
            + "\n"
        ).encode("utf-8")
        if len(content) > 1024 * 1024:
            raise ValueError("Tool settings exceed the supported 1 MiB size.")

        path.parent.mkdir(parents=True, exist_ok=True)
        temporaryPath = None

        try:
            with tempfile.NamedTemporaryFile(
                prefix=".tools-",
                suffix=".json",
                dir=path.parent,
                delete=False,
            ) as target:
                from pathlib import Path

                temporaryPath = Path(target.name)
                if target.write(content) != len(content):
                    raise OSError("Incomplete tool-settings write.")
                target.flush()
                os.fsync(target.fileno())

            os.replace(temporaryPath, path)
            temporaryPath = None
        finally:
            if temporaryPath is not None: temporaryPath.unlink(missing_ok=True)

    @staticmethod
    def _readToolSettings(path):
        """Read tool configuration, migrating legacy entries in memory.

        V1:
            tools[toolName] = configuration values

        V2:
            tools[toolName] = {
                "defaultInstallation": profile name,
                "installations": {profile name: configuration values},
            }

        Reading never rewrites an existing file. V1 entries become a profile
        named "default", preserving every saved configuration field.

        Unknown tool entries and unknown configuration fields are preserved.
        Malformed documents raise instead of being replaced with defaults.
        """
        import json

        if not path.exists():
            return {"schemaVersion": 2, "tools": {}}

        def uniqueKeys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate tool-settings key: {key!r}")
                result[key] = value
            return result

        def rejectConstant(value):
            raise ValueError(f"Nonfinite tool-settings value: {value}")

        with path.open("rb") as source:
            content = source.read(1024 * 1024 + 1)
        if len(content) > 1024 * 1024:
            raise ValueError("Tool settings exceed 1 MiB.")

        document = _copyProvenance(json.loads(
            content,
            object_pairs_hook=uniqueKeys,
            parse_constant=rejectConstant,
        ))

        if (
            type(document) is not dict
            or set(document) != {"schemaVersion", "tools"}
            or type(document["schemaVersion"]) is not int
            or document["schemaVersion"] not in (1, 2)
            or type(document["tools"]) is not dict
        ):
            raise ValueError("Unsupported tool-settings document.")

        def requireName(value, label):
            if (
                not isinstance(value, str) or not value.strip()
                or any(character in value for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError(f"{label} must be a nonblank name without NUL or newlines.")

        tools = {}

        for toolName, entry in document["tools"].items():
            requireName(toolName, "Tool name")
            if type(entry) is not dict:
                raise ValueError("Tool configuration entries must be dictionaries.")

            if document["schemaVersion"] == 1:
                entry = {
                    "defaultInstallation": "default",
                    "installations": {"default": entry},
                }

            if set(entry) != {"defaultInstallation", "installations"}:
                raise ValueError(f"Invalid installation-profile record for {toolName!r}.")

            installations = entry["installations"]
            if type(installations) is not dict or not installations:
                raise ValueError(f"Tool {toolName!r} requires at least one installation profile.")

            for profileName, values in installations.items():
                requireName(profileName, "Installation name")
                if type(values) is not dict:
                    raise ValueError("Installation values must be dictionaries.")

            defaultName = entry["defaultInstallation"]
            requireName(defaultName, "Default installation")
            if defaultName not in installations:
                raise ValueError("Default installation does not identify a saved profile.")

            tools[toolName] = entry

        return {"schemaVersion": 2, "tools": tools}

    @classmethod
    def _settingsFromValues(cls, values):
        """Validate adapter-declared fields without constructing GUI classes.

        Returns a lightweight namespace for compatibility with adapter checks.
        Its configNames identifies only supported fields. Unknown saved fields
        remain in storage but are not treated as executable configuration.

        No Qt imports, tool probes, or optional package imports occur here.
        """
        import re
        from types import SimpleNamespace

        if type(values) is not dict:
            raise TypeError("Tool configuration must be a dictionary.")

        fields = cls.configurationFields
        if type(fields) is not dict or not fields:
            raise ValueError("configurationFields must be a nonempty dictionary.")
        if type(cls.multipleInstallations) is not bool:
            raise TypeError("multipleInstallations must be Boolean.")

        resolved = {}

        for name, definition in fields.items():
            if (
                not isinstance(name, str)
                or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) is None
                or name in ("name", "toolName", "configNames")
            ):
                raise ValueError(f"Invalid configuration field: {name!r}")

            requiredKeys = {"type", "default", "label", "help"}
            actionKeys = {"hasSetButton", "buttonLabel", "buttonFunction"}
            if (
                type(definition) is not dict
                or not requiredKeys <= set(definition)
                or set(definition) - requiredKeys - actionKeys
            ):
                raise ValueError(f"Invalid configuration definition for {name!r}.")
            suppliedActionKeys = set(definition) & actionKeys
            if suppliedActionKeys:
                if (
                    suppliedActionKeys != actionKeys
                    or definition["hasSetButton"] is not True
                    or definition["type"] not in ("text", "path")
                    or not isinstance(definition["buttonLabel"], str)
                    or not definition["buttonLabel"].strip()
                    or any(character in definition["buttonLabel"] for character in ("\x00", "\n", "\r"))
                    or not isinstance(definition["buttonFunction"], str)
                    or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", definition["buttonFunction"]) is None
                ):
                    raise ValueError(f"Invalid action-button metadata for {name!r}.")
            if definition["type"] not in ("text", "path", "bool"):
                raise ValueError(f"Unsupported configuration type for {name!r}.")
            if not isinstance(definition["label"], str) or not definition["label"].strip():
                raise ValueError("Configuration labels must be nonblank strings.")
            if not isinstance(definition["help"], str):
                raise ValueError("Configuration help must be a string.")

            # Validate defaults as well as supplied values.
            for value in (definition["default"], values.get(name, definition["default"])):
                if definition["type"] == "bool":
                    if type(value) is not bool:
                        raise TypeError(f"{name} must be Boolean.")
                elif (
                    not isinstance(value, str)
                    or any(character in value for character in ("\x00", "\n", "\r"))
                ):
                    raise ValueError(f"{name} must be a string without NUL or newlines.")

            resolved[name] = values.get(name, definition["default"])

        return SimpleNamespace(
            name=cls.toolLabel or cls.toolName,
            toolName=cls.toolName,
            configNames=tuple(fields),
            **resolved,
        )

    @classmethod
    def _getInstallationProfiles(cls, document):
        """Return saved profiles or a virtual default without writing settings."""
        cls.registeredTools()
        if cls is pglExternalTool:
            raise ValueError("Select a tool adapter.")

        entry = document["tools"].get(cls.toolName)
        if entry is None:
            entry = {
                "defaultInstallation": "default",
                "installations": {"default": {}},
            }

        if not cls.multipleInstallations and len(entry["installations"]) != 1:
            raise ValueError(f"{cls.toolLabel or cls.toolName} supports only one configuration.")

        return _copyProvenance(entry)

    @classmethod
    def getConfiguration(cls, *, installation=None, configFile=None):
        """Return supported fields from the selected installation profile.

        installation=None selects the saved default, or the virtual automatic
        default when no configuration has been saved.

        An unknown explicit profile raises. Never silently selects another
        installation or rewrites preferences.
        """
        document = cls._readToolSettings(cls._toolSettingsPath(configFile))
        entry = cls._getInstallationProfiles(document)

        if installation is not None and (not isinstance(installation, str) or not installation.strip()):
            raise ValueError("installation must be a nonblank profile name or None.")

        selected = entry["defaultInstallation"] if installation is None else installation
        if selected not in entry["installations"]:
            raise ValueError(f"Unknown installation {selected!r} for {cls.toolName!r}.")

        settings = cls._settingsFromValues(entry["installations"][selected])
        return _copyProvenance({
            name: getattr(settings, name)
            for name in settings.configNames
        })

    @classmethod
    def configure(cls, *, configFile=None):
        """Edit tool profiles using the existing schema-driven PGL dialog.

        Top-level call:
            Select registered tools, then edit their configurations.

        Subclass call:
            Edit only that tool.

        Existing nonblank values always take precedence. When the adapter
        declares resolvedLocationField, a blank field can be prefilled from
        that profile's matching, successful cached validation.

        Prefilling does not run probes or save settings. All edits are saved
        together only after every dialog is accepted. Cancel changes nothing.

        A discovered path accepted with OK becomes an explicit configuration.
        That configuration change can invalidate its previous status cache;
        validate() establishes a fresh check for the explicit selection.

        Unknown fields survive for profiles retaining their names. Renaming
        profiles while removing profiles with unknown fields is refused rather
        than guessing how to transfer unsupported configuration.

        Opening the dialog does not launch tools. Its explicit Validate
        button checks only the currently displayed profile and can launch
        tools. No software is installed or repaired.
        """
        from copy import deepcopy

        from .pglDialog import pglDialogs, pglToolDialog
        from .pglMessages import pglMessages

        adapters = cls.registeredTools()
        if not adapters:
            pglMessages.warning("No tool adapters are registered.", level=1)
            return None

        path = cls._toolSettingsPath(configFile)
        original = cls._readToolSettings(path)
        updated = deepcopy(original)
        dialogValidationRecords = []
        selectedNames = list(adapters)

        if cls is pglExternalTool:
            labels = [
                f"{adapter.toolLabel or name} [{name}]"
                for name, adapter in adapters.items()
            ]
            selected = pglDialogs.selectItems(labels, title="Choose tools to configure")
            if selected is None: return None
            selectedNames = [selectedNames[index] for index in selected]

        for toolName in selectedNames:
            adapter = adapters[toolName]
            entry = adapter._getInstallationProfiles(original)
            fields = deepcopy(adapter.configurationFields)
            locationField = adapter.resolvedLocationField

            if locationField is not None:
                if (
                    not isinstance(locationField, str)
                    or locationField not in fields
                    or fields[locationField]["type"] != "path"
                ):
                    raise ValueError(
                        f"{toolName}: resolvedLocationField must identify a declared path field."
                    )

            profiles = []
            for profileName, values in entry["installations"].items():
                settings = adapter._settingsFromValues(values)
                profiles.append({
                    "name": profileName,
                    "values": {
                        name: getattr(settings, name)
                        for name in settings.configNames
                    },
                })

            # Read cached observations only when they could supply a blank
            # location. getToolReports() performs no tool probes.
            needsSuggestion = (
                toolName != "matlab"
                and locationField is not None
                and any(not profile["values"][locationField].strip() for profile in profiles)
            )

            if needsSuggestion:
                reports = adapter.getToolReports(configFile=path)
                reportsByProfile = {
                    report["installation"]: report
                    for report in reports
                }

                for profile in profiles:
                    if profile["values"][locationField].strip(): continue

                    report = reportsByProfile.get(profile["name"])
                    if report is None: continue
                    if report["reportSource"] != "cached" or report["available"] is not True:
                        continue

                    location = report.get("location")
                    if not isinstance(location, str) or not location.strip():
                        continue

                    # This changes only the document passed to the dialog.
                    # The original settings and status cache remain untouched.
                    suggestion = (
                        pglToolDialog._matlabInstallationSuggestion(location)
                        if toolName == "matlab" else location
                    )
                    if suggestion is not None:
                        profile["values"][locationField] = suggestion

                fields[locationField]["help"] += (
                    " A matching previous successful check may supply a suggested "
                    "path. OK saves the displayed path; clear it to retain "
                    "automatic discovery. Cancel saves nothing."
                )

            request = {
                "schemaVersion": 1,
                "toolName": toolName,
                "label": adapter.toolLabel or toolName,
                "multipleInstallations": adapter.multipleInstallations,
                "fields": fields,
                "profiles": profiles,
                "defaultInstallation": entry["defaultInstallation"],
            }
            response = pglDialogs.toolDialog(request, returnValidation=True)
            if response is None: return None
            edited, validationRecords = response
            dialogValidationRecords.extend(validationRecords)

            # Validate again at the configuration boundary. The dialog edits
            # profiles/values, not the adapter's identity or schema.
            edited = pglToolDialog.validate(edited)
            for field in ("schemaVersion", "toolName", "label", "multipleInstallations", "fields"):
                if edited[field] != request[field]:
                    raise ValueError(f"Tool dialog changed protected field {field!r}.")

            newProfiles = {}
            editedNames = {profile["name"] for profile in edited["profiles"]}
            oldNames = set(entry["installations"])

            removedWithUnknown = [
                name for name in oldNames - editedNames
                if set(entry["installations"][name]) - set(fields)
            ]
            if removedWithUnknown and editedNames - oldNames:
                raise ValueError(
                    "Cannot safely rename/copy profiles while removing profiles "
                    f"with unsupported fields: {removedWithUnknown}. "
                    "Keep their names, or delete them in a separate edit."
                )

            for profile in edited["profiles"]:
                adapter._settingsFromValues(profile["values"])
                previous = entry["installations"].get(profile["name"], {})
                newProfiles[profile["name"]] = {
                    **previous,
                    **profile["values"],
                }

            updated["tools"][toolName] = {
                "defaultInstallation": edited["defaultInstallation"],
                "installations": newProfiles,
            }

        if cls._readToolSettings(path) != original:
            raise ValueError("Tool configuration changed while editing. Reopen the dialog.")

        cls._writeToolSettings(path, updated)
        pglMessages.message(f"Saved tool installation profiles: {path}")

        if dialogValidationRecords:
            try:
                count = cls._acceptDialogValidations(
                    dialogValidationRecords, configFile=path,
                )
                pglMessages.message(
                    f"Published {count} validation result(s) matching saved profiles."
                )
            except Exception as error:
                # Settings have already been saved; this is not a rollback.
                pglMessages.warning(
                    "Configuration was saved, but validation results were not "
                    f"published: {type(error).__name__}: {error}. "
                    "Dialog diagnostics were retained."
                )

        return deepcopy(updated["tools"])
    
    @classmethod
    def validate(cls, *, verbose=False, timeout=10.0, cacheDirectory=None, configFile=None, printOutput=True):
        """Freshly validate configured installations and retain their reports.

        On an adapter, validates every configured profile for that tool.
        On pglExternalTool, validates all registered adapters and profiles.

        Returns True only when at least one report exists and all fresh
        reports establish availability. Failed checks replace previous
        observations; older full diagnostic reports remain retained.

        printOutput=False suppresses the shared summary, not any output
        emitted by an adapter's existing probe implementation.

        Does not install, repair, change configuration, or change defaults.
        Probes can execute programs/import packages. MATLAB validation can
        run startup code and check out a license.

        Invalid arguments and configuration/report-storage failures raise.
        KeyboardInterrupt and SystemExit propagate.
        """
        if type(verbose) is not bool:
            raise TypeError("verbose must be Boolean.")
        if type(printOutput) is not bool:
            raise TypeError("printOutput must be Boolean.")

        reports = cls._collectToolReports(
            validate=True,
            timeout=timeout,
            cacheDirectory=cacheDirectory,
            configFile=configFile,
        )

        if printOutput:
            cls._printToolReports(reports, verbose=verbose, configFile=configFile)

        return bool(reports) and all(
            report["reportSource"] == "fresh" and report["available"] is True
            for report in reports
        )
    

    def __init__(self, executable=None, *, directory=None, installation=None):
        """Select executable configuration without launching or installing tools.

        Selection:
            Explicit executable path or directory.
            Explicit named installation.
            Saved default installation.
            Automatic discovery when no path is configured.

        Named installation and explicit path selection cannot be combined.
        Existing instances retain their selection after settings are edited.
        """
        import os
        from pathlib import Path

        if executable is not None:
            executable = os.fspath(executable)
            if not isinstance(executable, str) or not executable.strip() or "\x00" in executable:
                raise ValueError("executable must be a nonblank command or path without NUL.")

        explicitExecutable = False
        if executable is not None:
            expanded = os.path.expanduser(executable)
            explicitExecutable = os.path.isabs(expanded) or bool(os.path.dirname(expanded))

        if installation is not None:
            if not isinstance(installation, str) or not installation.strip():
                raise ValueError("installation must be a nonblank profile name.")
            if directory is not None or explicitExecutable:
                raise ValueError("Select an installation profile or an explicit path, not both.")

        self.configurationSource = "automatic"
        self.installation = None

        adapter = type(self)
        toolName = adapter.__dict__.get("toolName")
        registered = toolName is not None and pglExternalTool._toolRegistry.get(toolName) is adapter

        if installation is not None and not registered:
            raise ValueError("Named installations require a registered tool adapter.")

        if directory is None and not explicitExecutable and registered:
            document = adapter._readToolSettings(adapter._toolSettingsPath())
            entry = adapter._getInstallationProfiles(document)
            selected = entry["defaultInstallation"] if installation is None else installation

            if selected not in entry["installations"]:
                raise ValueError(f"Unknown installation {selected!r} for {toolName!r}.")

            settings = adapter._settingsFromValues(entry["installations"][selected])
            self.installation = selected

            savedDirectory = getattr(settings, "directory", "")
            if savedDirectory.strip():
                directory = savedDirectory
                self.configurationSource = "profile" if installation is not None else "saved"
            elif installation is not None:
                self.configurationSource = "profile"

        if directory is not None:
            directory = os.fspath(directory)
            if (
                not isinstance(directory, str) or not directory.strip()
                or any(character in directory for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("directory must be a nonblank local path without NUL or newlines.")

            directory = str(Path(directory).expanduser().absolute())
            if self.configurationSource == "automatic":
                self.configurationSource = "explicit"

        if explicitExecutable:
            self.configurationSource = "explicit"

        self.executable = executable
        self.directory = directory
        
    ################################################################
    # Identify executable or log bytes
    ################################################################
    @staticmethod
    def _fileIdentity(filename, *, showProgress=None):
        """Hash a regular local file without loading its contents into RAM.

        showProgress:
            None: report automatically for files of at least 16 MiB, in text
                only when hashing takes 10 seconds or more (so routine checks
                of large scans print nothing; a slow one is not taken for a hang).
            True: report regardless of file size, start to end.
            False: remain quiet.

        Reporting includes:
            Start and completion messages (None: once 10 seconds have passed).
            Byte-level progress through pglProgress.
            Text updates every 10 seconds, captured by the action console tee.

        Existing callers require no changes. Small transform/log files remain
        quiet by default; large acquisition checks become visible.

        Reads the complete file in 1 MiB blocks. Does not modify the source.
        Detects size/mtime changes during hashing, but does not provide a
        filesystem snapshot or protection against all concurrent modification.
        """
        import hashlib
        import os
        import stat
        import time
        from contextlib import ExitStack
        from pathlib import Path

        from .pglProgress import pglProgress

        if showProgress is not None and type(showProgress) is not bool:
            raise TypeError("showProgress must be Boolean or None.")

        path = Path(filename)
        digest = hashlib.sha256()
        size = 0

        # Open first so file validation and size describe the actual handle.
        with path.open("rb") as source:
            before = os.fstat(source.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Expected a regular file.")

            expectedSize = before.st_size
            report = expectedSize >= 16 * 1024 * 1024 if showProgress is None else showProgress
            # automatic: reporting (its heading, the bar and the text) starts only once hashing has taken TEXTSECONDS
            TEXTSECONDS = 10
            label = str(path).replace("\r", "\\r").replace("\n", "\\n")
            started = time.monotonic()
            lastBarUpdate = started
            lastTextUpdate = started

            with ExitStack() as resources:
                progress = None

                def begin():
                    # Plain text is intentional: notebook widgets alone do not
                    # become part of the saved Python stdout transcript.
                    statusOutput(
                        f"Verifying SHA-256: {label}\n"
                        f"  Reading {expectedSize / (1024 ** 2):,.1f} MiB",
                        flush=True,
                    )
                    bar = resources.enter_context(
                        pglProgress(f"Hashing {path.name}")
                    )
                    bar(0, "Reading file bytes for SHA-256 verification")
                    return bar

                if report and showProgress is True: progress = begin()

                while True:
                    block = source.read(1024 * 1024)
                    if not block: break

                    digest.update(block)
                    size += len(block)

                    if size > expectedSize:
                        raise ValueError(f"File grew during hashing: {label}")

                    if report:
                        now = time.monotonic()
                        if progress is None:
                            if now - started < TEXTSECONDS: continue
                            progress, lastTextUpdate = begin(), now

                        # Limit UI updates; keep hashing independent of display
                        # refresh speed and avoid flooding the notebook.
                        if now - lastBarUpdate >= 0.5:
                            progress(
                                size / max(expectedSize, 1),
                                f"Hashed {size / (1024 ** 2):,.1f} / "
                                f"{expectedSize / (1024 ** 2):,.1f} MiB",
                            )
                            lastBarUpdate = now

                        if now - lastTextUpdate >= TEXTSECONDS:
                            elapsed = now - started
                            percent = 100 * size / max(expectedSize, 1)
                            rate = size / (1024 ** 2) / max(elapsed, 0.001)
                            statusOutput(
                                f"  SHA-256 {percent:5.1f}%: "
                                f"{size / (1024 ** 2):,.1f} / "
                                f"{expectedSize / (1024 ** 2):,.1f} MiB; "
                                f"{elapsed:,.1f}s elapsed; {rate:,.1f} MiB/s",
                                flush=True,
                            )
                            lastTextUpdate = now

                after = os.fstat(source.fileno())
                if (
                    size != expectedSize
                    or after.st_size != expectedSize
                    or after.st_mtime_ns != before.st_mtime_ns
                ):
                    raise ValueError(f"File changed during hashing: {label}")

                if progress is not None:
                    elapsed = time.monotonic() - started
                    progress.finish(f"SHA-256 complete — {size / (1024 ** 2):,.1f} MiB")
                    statusOutput(
                        f"SHA-256 complete: {path.name} — "
                        f"{size / (1024 ** 2):,.1f} MiB in {elapsed:,.1f}s",
                        flush=True,
                    )

        return {"sha256": digest.hexdigest(), "size_bytes": size}

    ################################################################
    # Explain setup failures and resolve the actual executable
    ################################################################
    @classmethod
    def _setupError(cls, status, detail, *, commands=None, label=None):
        """Build one warning with copyable commands on separate lines."""
        adapter = cls.__name__
        if commands is None:
            commands = (f"{adapter}.configure()", f"{adapter}.validate(timeout=120)")
        if cls.toolName is not None:
            commands = (f"from pgl.pglExternalTools import {adapter}", *commands)
        tool = label or cls.toolLabel or adapter
        commandText = "\n".join(commands)
        return pglToolSetupError(f"{tool} status: {status}. {detail}\n\nRun the following before retrying:\n{commandText}")

    # ========================================================================
    def _commandSetupError(self, commandName, status, error):
        """Explain failure to resolve or launch a command."""
        if self.toolName is not None:
            return self._setupError(status, str(error))
        return self._setupError(
            status,
            f"{error} Check the installation and correct the configured path or PATH.",
            commands=("import shutil", f"print(shutil.which({commandName!r}))"),
            label=commandName,
        )

    # ========================================================================
    def _resolveExecutable(self, commandName, environment):
        """Resolve without silently falling back from an explicit installation."""
        import os
        import shutil
        import sys
        from pathlib import Path

        expanded = os.path.expanduser(commandName)
        containsPath = os.path.isabs(expanded) or bool(os.path.dirname(expanded))

        if containsPath:
            candidate = str(Path(expanded).absolute())
            resolved = shutil.which(candidate)
        elif self.directory is not None:
            candidate = str(Path(self.directory) / expanded)
            resolved = shutil.which(candidate)
        else:
            resolved = shutil.which(expanded, path=environment.get("PATH", os.defpath))

        if resolved is None:
            location = f" in {self.directory!r}" if self.directory is not None and not containsPath else ""
            raise FileNotFoundError(f"Executable {commandName!r} was not found or is not executable{location}.")

        executable = Path(resolved).absolute()
        # Python locates its environment relative to the invoked path. A venv
        # interpreter may be a link to the base interpreter outside the venv.
        activePython = containsPath and os.path.normcase(str(executable)) == os.path.normcase(os.path.abspath(sys.executable))
        resolved = executable if activePython else executable.resolve()

        # Windows command scripts need shell semantics. Do not silently invoke
        # a command processor when the public contract promises shell=False.
        if os.name == "nt" and resolved.suffix.lower() in (".bat", ".cmd"):
            raise ValueError("Windows batch files require an explicit, separately supported shell adapter.")

        return resolved

    ################################################################
    # Run a command with user-facing failure handling
    ################################################################
    def runCommand(self, commandName=None, *, arguments=None, cwd=None, timeout=None, environment=None, cacheDirectory=None):
        """Execute a command, warning instead of raising for freeform failures.

        Returns:
            pglToolResult on success.
            None on an ordinary failure outside an action.

        Inside an action:
            Propagates failures internally to pglAction.run(), which warns,
            marks the action failed, and returns None. This immediately stops
            the scientific action rather than continuing after a failed tool.

        Outside an action:
            Warns and returns None. Subsequent caller statements are not
            automatically stopped; callers should check the returned value.

        lastResult:
            Retains the most recent successful or failed pglToolResult.
            None when validation/preparation failed before a result existed.
            Replaced at the start of each call; use action history or retain
            results explicitly when inspecting multiple executions.

        KeyboardInterrupt and SystemExit propagate intentionally.

        Arguments:
            commandName: executable name/path; None uses the configured one.
            arguments: argument list, never a shell command string.
            cwd: working directory; None uses the current directory.
            timeout: subprocess timeout in seconds; None disables the limit.
            environment: explicit string environment overrides.
            cacheDirectory: optional parent directory for retained logs.

        Generic command success does not establish scientific output validity.
        This wrapper does not install tools or generate missing dependencies.

        Examples:
            result = tool.runCommand(arguments=["--version"])
            if result is not None:
                result.print()

            # After a failed freeform call:
            if tool.lastResult is not None:
                tool.lastResult.print()
        """
        from .pglMessages import pglMessages

        self.lastResult = None

        try:
            self.lastResult = self._runCommand(
                commandName,
                arguments=arguments,
                cwd=cwd,
                timeout=timeout,
                environment=environment,
                cacheDirectory=cacheDirectory,
            )
            return self.lastResult

        except Exception as error:
            if isinstance(error, pglToolExecutionError):
                self.lastResult = error.result

            recorder = getExecutionRecorder()

            # Stop _run() immediately. The owning action runner emits the
            # warning and performs its existing failure/history bookkeeping.
            # Do not warn here as well, producing duplicate diagnostics.
            if recorder is not None and recorder.actionID is not None:
                raise

            # Freeform use has no action boundary to catch the exception.
            # Retain the failed result and logs, but return without a traceback.
            pglMessages.warning(
                f"External command was not completed: "
                f"{type(error).__name__}: {error}",
            )
            return None

    ################################################################
    # Execute one command
    ################################################################
    def _runCommand(self, commandName=None, *, arguments=None, cwd=None, timeout=None, environment=None, cacheDirectory=None, streamOutput=False):
        """Execute a command and automatically retain its provenance.

        commandName:
            Command name/path; None uses this instance's executable.

        arguments:
            List/tuple of strings or path-like arguments, excluding the
            executable. No shell parsing, wildcard expansion, or quoting
            removal is performed.

        cwd:
            Working directory; None uses the caller's current directory.

        timeout:
            Maximum subprocess execution time in seconds; None has no limit.
            Does not limit environment capture, executable hashing, or log
            hashing. Process creation itself may not be interruptible.

        environment:
            Explicit string environment overrides. Effective values of only
            the allowlisted variables enter provenance.

        cacheDirectory:
            Optional local parent directory for retained execution logs.
            None uses the OS temporary directory. Successful and failed logs
            are retained; no automatic cache eviction is performed.

        streamOutput:
            Display newly written stdout/stderr while the command runs.
            Complete original bytes remain in separate retained log files.
            Output is displayed as written; no percentage or ETA is inferred.
            Ordering between stdout and stderr is not guaranteed.
            Child-side buffering can delay visible output.

        Returns:
            pglToolResult on zero exit status.

        Raises:
            pglToolExecutionError on launch failure, timeout, or nonzero exit.
            The exception carries the failed result.
            KeyboardInterrupt/SystemExit are recorded and propagated.

        A zero exit status is command success, not scientific validation.

        Timeout/interruption cleanup stops and waits for the direct child.
        Descendant-process cleanup is not guaranteed by this initial runner;
        adapters launching process trees need an explicit lifecycle strategy.
        """
        import codecs
        import math
        import os
        import subprocess
        import sys
        import tempfile
        import time
        from contextlib import ExitStack
        from pathlib import Path

        commandName = self.executable if commandName is None else commandName
        if commandName is None: raise ValueError("Supply commandName or configure a default executable.")

        commandName = os.fspath(commandName)
        if not isinstance(commandName, str) or not commandName.strip() or "\x00" in commandName:
            raise ValueError("commandName must be a nonblank string without NUL.")

        if arguments is None: arguments = []
        if not isinstance(arguments, (list, tuple)):
            raise TypeError("arguments must be a list or tuple, not a shell command string.")

        argumentList = []
        for argument in arguments:
            value = os.fspath(argument) if isinstance(argument, os.PathLike) else argument
            if not isinstance(value, str) or "\x00" in value:
                raise TypeError("Each argument must be a string or path-like value without NUL.")
            argumentList.append(value)

        if timeout is not None:
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("timeout must be positive and finite, or None.")
        if type(streamOutput) is not bool:
            raise TypeError("streamOutput must be Boolean.")

        if environment is None: environment = {}
        if type(environment) is not dict: raise TypeError("environment must be a dictionary or None.")

        for name, value in environment.items():
            if not isinstance(name, str) or not name or "=" in name or "\x00" in name:
                raise ValueError("Environment variable names must be nonempty strings without '=' or NUL.")
            if not isinstance(value, str) or "\x00" in value:
                raise ValueError("Environment variable values must be strings without NUL.")

        effectiveEnvironment = dict(os.environ)
        effectiveEnvironment.update(environment)
        workingDirectory = Path.cwd() if cwd is None else Path(cwd).expanduser().absolute()

        cacheRoot = None
        if cacheDirectory is not None:
            cacheText = os.fspath(cacheDirectory)
            if (
                not isinstance(cacheText, str)
                or not cacheText.strip()
                or "://" in cacheText
                or "::" in cacheText
                or any(character in cacheText for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("cacheDirectory must be an ordinary local path.")
            cacheRoot = Path(cacheText).expanduser().absolute()

        specification = {
            "adapter": f"{type(self).__module__}.{type(self).__qualname__}",
            "requestedExecutable": commandName,
            "installationDirectory": self.directory,
            "arguments": argumentList,
            "workingDirectory": str(workingDirectory),
            "timeoutSeconds": timeout,
            "streamOutput": streamOutput,
            "environment": {
                name: effectiveEnvironment[name]
                for name in self.recordedEnvironmentNames
                if name in effectiveEnvironment
            },
            "unrecordedEnvironmentOverrideNames": sorted(
                name for name in environment if name not in self.recordedEnvironmentNames
            ),
            "dependencyCapture": {
                "status": "incomplete",
                "reason": "Generic command: scientific inputs, outputs, implicit resources, and tool build are not yet interpreted.",
            },
            "processCleanupScope": "directChild",
        }

        # Freeform calls retain equivalent provenance without fabricating an
        # action execution or installing a lasting active context.
        recorder = getExecutionRecorder()
        standalone = recorder is None
        if standalone: recorder = pglExecutionRecorder()

        invocationID = recorder.beginInvocation(specification)
        result = pglToolResult(invocationID)
        executionDetails = {
            "resolvedExecutable": None,
            "executableIdentity": None,
            "returnCode": None,
            "logs": {},
        }
        executionError = None
        failureRecord = None

        try:
            if not workingDirectory.is_dir():
                raise NotADirectoryError(f"Working directory is unavailable: {workingDirectory}")

            # Resolve and identify before launch. This identifies the executable
            # file, not all its shared libraries or script dependencies.
            try:
                executable = self._resolveExecutable(commandName, effectiveEnvironment)
            except FileNotFoundError as error:
                raise self._commandSetupError(commandName, "Executable unavailable", error) from error
            executionDetails["resolvedExecutable"] = str(executable)
            executionDetails["executableIdentity"] = self._fileIdentity(executable)

            # logs go in the cache's toolLogs/ (kept a week, see _pglCache), else a temporary folder
            if cacheRoot is not None: (cacheRoot / "toolLogs").mkdir(parents=True, exist_ok=True)

            logDirectory = Path(tempfile.mkdtemp(
                prefix="pgl-tool-",
                dir=None if cacheRoot is None else str(cacheRoot / "toolLogs"),
            ))
            result.logDirectory = logDirectory
            result.stdoutPath = logDirectory / "stdout.log"
            result.stderrPath = logDirectory / "stderr.log"

            # Both streams remain file-backed. Live display reads those files
            # without replacing or modifying the recorded bytes.
            with ExitStack() as stack:
                stdout = stack.enter_context(result.stdoutPath.open("xb"))
                stderr = stack.enter_context(result.stderrPath.open("xb"))
                readers = []

                if streamOutput:
                    for path, destination in (
                        (result.stdoutPath, sys.stdout),
                        (result.stderrPath, sys.stderr),
                    ):
                        readers.append({
                            "file": stack.enter_context(path.open("rb", buffering=0)),
                            "decoder": codecs.getincrementaldecoder("utf-8")(errors="replace"),
                            "destination": destination,
                            "displayFailed": False,
                        })

                def displayText(reader, text):
                    """Do not fail a scientific command because display broke."""
                    if not text or reader["displayFailed"]: return

                    try:
                        reader["destination"].write(text)
                        reader["destination"].flush()
                    except Exception as error:
                        reader["displayFailed"] = True
                        executionDetails.setdefault("displayErrors", []).append({
                            "errorType": type(error).__name__,
                            "message": str(error),
                        })

                def displayAvailable(final=False):
                    """Read bounded chunks, including partial lines and UTF-8."""
                    for reader in readers:
                        handle = reader["file"]

                        # During execution, bound each pass so noisy output
                        # cannot indefinitely delay timeout/cancellation checks.
                        # At completion, drain the bytes currently in the file.
                        remaining = (
                            max(0, os.fstat(handle.fileno()).st_size - handle.tell())
                            if final else 65536
                        )

                        while remaining > 0:
                            chunk = handle.read(min(65536, remaining))
                            if not chunk: break
                            remaining -= len(chunk)
                            displayText(reader, reader["decoder"].decode(chunk))

                        if final:
                            displayText(reader, reader["decoder"].decode(b"", final=True))

                # stdin is closed so unattended tools cannot hang on a hidden
                # prompt; interactive tools need a separate adapter.
                command = [str(executable), *argumentList]
                try:
                    process = subprocess.Popen(
                        command,
                        cwd=str(workingDirectory),
                        env=effectiveEnvironment,
                        stdin=subprocess.DEVNULL,
                        stdout=stdout,
                        stderr=stderr,
                        shell=False,
                    )
                except OSError as error:
                    raise self._commandSetupError(commandName, "Executable could not start", error) from error

                try:
                    if streamOutput:
                        deadline = None if timeout is None else time.monotonic() + timeout

                        while process.poll() is None:
                            if deadline is not None and time.monotonic() >= deadline:
                                raise subprocess.TimeoutExpired(command, timeout)

                            displayAvailable()
                            delay = 0.1 if deadline is None else min(0.1, max(0.0, deadline - time.monotonic()))
                            time.sleep(delay)

                        displayAvailable(final=True)

                    else:
                        process.wait(timeout=timeout)

                finally:
                    # Always stop and reap the direct child before closing or
                    # hashing its logs, including on timeout or interruption.
                    try:
                        if process.poll() is None: process.kill()
                    finally:
                        process.wait()
                        result.returnCode = process.returncode
                        executionDetails["returnCode"] = process.returncode

            if result.returnCode != 0:
                raise RuntimeError(f"Command exited with return code {result.returnCode}.")

            result.status = "success"

        except BaseException as error:
            executionError = error
            result.status = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
            failureRecord = {
                "errorType": type(error).__name__,
                "message": str(error),
                "timedOut": isinstance(error, subprocess.TimeoutExpired),
            }

        finally:
            # Logs survive scientific failure. If hashing a log fails, retain
            # its diagnostic path and explicitly report unavailable identity.
            for name, path in (("stdout", result.stdoutPath), ("stderr", result.stderrPath)):
                if path is None: continue

                record = {"localPath": str(path)}
                try:
                    record.update(self._fileIdentity(path))
                    record["identityStatus"] = "captured"
                except Exception as error:
                    record["identityStatus"] = "unavailable"
                    record["errorType"] = type(error).__name__

                    if executionError is None:
                        executionError = error
                        result.status = "failed"
                        failureRecord = {
                            "errorType": type(error).__name__,
                            "message": "Could not establish the identity of an execution log.",
                            "timedOut": False,
                        }

                executionDetails["logs"][name] = record

            recorder.finishInvocation(
                invocationID,
                status=result.status,
                result=executionDetails,
                error=failureRecord,
            )

            if standalone: recorder.close()

            # A result contains only this invocation, not unrelated calls made
            # by the same action. Action history receives the complete list.
            invocation = next(
                record for record in recorder.exportInvocations()
                if record["invocationID"] == invocationID
            )
            result._provenance = {
                "schemaVersion": 1,
                "environment": recorder.exportEnvironment(),
                "invocation": invocation,
            }

        if executionError is not None:
            if not isinstance(executionError, Exception):
                raise executionError

            logHint = f" Logs: {result.logDirectory}" if result.logDirectory is not None else ""
            raise pglToolExecutionError(
                f"{commandName!r} failed: {failureRecord['message']}{logHint}",
                result,
            ) from executionError

        return result
    
    @classmethod
    def _validateConfiguration(cls, *, configuration=None, timeout=10.0, cacheDirectory=None):
        """Return the common installation-status report.

        Subclasses override this method using their existing discovery and
        validation mechanisms. The base implementation does not run commands
        or assume that a configured path establishes availability.

        configuration:
            Optional explicit configuration dictionary supplied by the shared
            printer/dialog. None reads this adapter's saved configuration.

        Status reports contain:
            toolName, label, status, available, version, location,
            diagnostic, details.

        available=None means availability was not established.
        No status operation may automatically install or update software.
        """
        configuration = cls.getConfiguration() if configuration is None else _copyProvenance(configuration)
        cls._settingsFromValues(configuration)

        return {
            "toolName": cls.toolName,
            "label": cls.toolLabel or cls.toolName,
            "status": "Check unsupported",
            "available": None,
            "version": None,
            "location": None,
            "diagnostic": "This adapter has not implemented installation-status checking.",
            "details": {},
        }
    
    # ========================================================================
    @classmethod
    def _cachedValidationIsCurrent(cls, report):
        """Allow an adapter to detect a stale observation without running its probe."""
        return True

    # ========================================================================
    @classmethod
    def _collectToolReports(cls, *, validate=False, timeout=10.0, cacheDirectory=None, configFile=None):
        """Return one report per installation of each registered tool.

        validate=False reads cached observations without probing.
        validate=True checks every profile and replaces its saved observation,
        including failed checks.

        Configuration selects installations; status records observations.
        Neither checking nor printing installs tools or changes the default.

        Status-cache v2:
            tools[toolName][installationName] = {
                context, checkedAt, report,
            }

        Legacy v1 status caches are not reused because they did not explicitly
        identify installation profiles. Reading never rewrites them; fresh
        validation writes v2.

        Unknown tool entries in a v2 cache are preserved.
        Concurrent configuration/status writers are unsupported.
        """
        import json
        import math
        import sys
        from copy import deepcopy
        from datetime import datetime, timezone

        if type(validate) is not bool:
            raise TypeError("validate must be Boolean.")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite.")

        adapters = cls.registeredTools()
        configPath = cls._toolSettingsPath(configFile)
        statusPath = configPath.with_name(f"{configPath.stem}.status.json")
        configurationDocument = cls._readToolSettings(configPath)
        statusDocument = {"schemaVersion": 2, "tools": {}}

        def uniqueKeys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate tool status-cache key: {key!r}")
                result[key] = value
            return result

        def rejectConstant(value):
            raise ValueError(f"Nonfinite tool status-cache value: {value}")

        if statusPath.exists():
            with statusPath.open("rb") as source:
                content = source.read(1024 * 1024 + 1)
            if len(content) > 1024 * 1024:
                raise ValueError("Tool status cache exceeds 1 MiB.")

            previous = _copyProvenance(json.loads(
                content,
                object_pairs_hook=uniqueKeys,
                parse_constant=rejectConstant,
            ))

            if (
                type(previous) is not dict
                or set(previous) != {"schemaVersion", "tools"}
                or type(previous["schemaVersion"]) is not int
                or previous["schemaVersion"] not in (1, 2)
                or type(previous["tools"]) is not dict
            ):
                raise ValueError("Invalid tool status cache.")

            if previous["schemaVersion"] == 2:
                statusDocument = previous

        reportFields = {
            "toolName", "label", "status", "available",
            "version", "location", "diagnostic", "details",
        }

        def validateReport(report, toolName):
            """Reject malformed adapter reports before caching them."""
            report = _copyProvenance(report)

            if type(report) is not dict or set(report) != reportFields:
                raise ValueError("Invalid tool status-report fields.")
            if report["toolName"] != toolName:
                raise ValueError("Status report identifies a different tool.")
            if report["available"] is not None and type(report["available"]) is not bool:
                raise ValueError("available must be Boolean or None.")

            for field in ("label", "status"):
                if not isinstance(report[field], str) or not report[field].strip():
                    raise ValueError(f"{field} must be a nonblank string.")

            for field in ("version", "location", "diagnostic"):
                if report[field] is not None and not isinstance(report[field], str):
                    raise ValueError(f"{field} must be a string or None.")

            if type(report["details"]) is not dict:
                raise ValueError("Status details must be a dictionary.")

            return report

        reports = []

        for toolName, adapter in adapters.items():
            entry = adapter._getInstallationProfiles(configurationDocument)
            cachedProfiles = statusDocument["tools"].get(toolName, {})

            if type(cachedProfiles) is not dict:
                raise ValueError(f"Invalid status-cache profile mapping for {toolName!r}.")

            # Work on a copy; publication occurs only after all checks finish.
            cachedProfiles = deepcopy(cachedProfiles)

            for profileName, values in entry["installations"].items():
                # Validate THIS profile's values, not its enclosing container.
                settings = adapter._settingsFromValues(values)
                configuration = _copyProvenance({
                    field: getattr(settings, field)
                    for field in settings.configNames
                })

                context = {
                    "configuration": configuration,
                    "adapter": f"{adapter.__module__}.{adapter.__qualname__}",
                    "pythonExecutable": sys.executable,
                }
                emptyReport = {
                    "toolName": toolName,
                    "label": adapter.toolLabel or toolName,
                    "status": "Not checked",
                    "available": None,
                    "version": None,
                    "location": None,
                    "diagnostic": None,
                    "details": {},
                }
                checkedAt = None
                reportSource = "none"

                if validate:
                    try:
                        checked = adapter._validateConfiguration(
                            configuration=deepcopy(configuration),
                            timeout=timeout,
                            cacheDirectory=cacheDirectory,
                        )
                        report = validateReport(checked, toolName)

                    except Exception as error:
                        # A failed fresh check replaces an older success.
                        report = {
                            **emptyReport,
                            "status": "Check failed",
                            "diagnostic": f"{type(error).__name__}: {error}",
                        }

                    checkedAt = datetime.now(timezone.utc).isoformat()
                    reportSource = "fresh"
                    # Keep the summary compact without discarding full
                    # probe provenance or replacing older diagnostic reports.
                    retainedPath = cls._retainValidationReport(
                        configPath.parent / f"{configPath.stem}.validation",
                        {
                            "schemaVersion": 1,
                            "toolName": toolName,
                            "installation": profileName,
                            "context": context,
                            "checkedAt": checkedAt,
                            "report": report,
                        },
                    )
                    report = {
                        **report,
                        "details": {
                            **report["details"],
                            "validationReportPath": str(retainedPath),
                        },
                    }
                    cachedProfiles[profileName] = {
                        "context": context,
                        "checkedAt": checkedAt,
                        "report": {
                            **report,
                            "details": {"validationReportPath": str(retainedPath)},
                        },
                    }

                else:
                    cached = cachedProfiles.get(profileName)

                    if cached is None:
                        report = emptyReport
                    else:
                        if (
                            type(cached) is not dict
                            or set(cached) != {"context", "checkedAt", "report"}
                            or type(cached["context"]) is not dict
                            or not isinstance(cached["checkedAt"], str)
                        ):
                            raise ValueError(
                                f"Invalid cached status for {toolName!r}/{profileName!r}."
                            )

                        previousReport = validateReport(cached["report"], toolName)

                        if cached["context"] == context and adapter._cachedValidationIsCurrent(previousReport):
                            report = previousReport
                            checkedAt = cached["checkedAt"]
                            reportSource = "cached"
                        else:
                            report = {
                                **emptyReport,
                                "status": "Needs recheck",
                                "diagnostic": "Configuration, adapter, or Python environment changed.",
                            }
                            reportSource = "stale"

                reports.append({
                    **report,
                    "installation": profileName,
                    "isDefault": profileName == entry["defaultInstallation"],
                    "configuration": configuration,
                    "checkedAt": checkedAt,
                    "reportSource": reportSource,
                })

            if validate:
                statusDocument["tools"][toolName] = cachedProfiles

        if validate:
            if cls._readToolSettings(configPath) != configurationDocument:
                raise ValueError("Configuration changed during validation; status was not saved.")
            cls._writeToolSettings(statusPath, statusDocument)

        return _copyProvenance(reports)

    @classmethod
    def _printToolReports(cls, reports, *, verbose=False, configFile=None):
        """Format supplied observations without running tool checks.

        Used by validate() for fresh reports and status()/print() for saved
        observations. This method never invokes an adapter probe.
        """
        import builtins

        if type(verbose) is not bool:
            raise TypeError("verbose must be Boolean.")

        path = cls._toolSettingsPath(configFile)

        def line(value, limit=80):
            text = " ".join(str(value).split())
            return text if len(text) <= limit else text[:limit - 1] + "…"

        headings = ("Tool", "Installation", "Status", "Check", "Version", "Location")
        rows = [
            (
                line(report["label"], 20),
                line(report["installation"] + (" *" if report["isDefault"] else ""), 24),
                line(report["status"], 24),
                report["reportSource"],
                line(report["version"] or "—", 40),
                line(report["location"] or "—", 100),
            )
            for report in reports
        ]

        builtins.print(f"\nTool configuration: {path}")
        builtins.print("* = default installation; cached = previous check, not fresh validation.")

        if rows:
            widths = [max(len(headings[index]), *(len(row[index]) for row in rows)) for index in range(5)]
            builtins.print()
            builtins.print("  ".join(headings[index].ljust(widths[index]) for index in range(5)) + "  " + headings[5])
            for row in rows:
                builtins.print("  ".join(row[index].ljust(widths[index]) for index in range(5)) + "  " + row[5])
        else:
            builtins.print("No registered tool adapters.")

        for report in reports:
            label = f"{report['label']} / {report['installation']}"
            if report["diagnostic"]:
                builtins.print(f"\n{label}: {line(report['diagnostic'], 1000)}")

            if verbose:
                builtins.print(f"\n{label}")
                builtins.print(f"  Checked: {report['checkedAt'] or 'Not checked'}")
                for field, value in report["configuration"].items():
                    automatic = value is None or isinstance(value, str) and not value.strip()
                    builtins.print(f"  {field}: {'Automatic/default' if automatic else repr(value)}")
                if report["version"]:
                    builtins.print(f"  Full reported version: {line(report['version'], 2000)}")
                if report["location"]:
                    builtins.print(f"  Location: {line(report['location'], 2000)}")
                retainedReport = report["details"].get("validationReportPath")
                if retainedReport:
                    builtins.print(f"  Full validation report: {line(retainedReport, 2000)}")

        if cls is pglExternalTool:
            document = cls._readToolSettings(path)
            unknown = sorted(set(document["tools"]) - set(cls.registeredTools()))
            if unknown:
                builtins.print("\nSaved configuration without a loaded adapter:")
                for name in unknown: builtins.print(f"  {name}")

        return reports

    @classmethod
    def getToolReports(cls, *, configFile=None):
        """Return saved installation observations without probing or writing.

        Missing observations are not interpreted as unavailable.
        Configuration changes make previous observations stale.
        """
        return cls._collectToolReports(validate=False, configFile=configFile)

    @classmethod
    def status(cls, *, verbose=False, configFile=None, printOutput=True):
        """Print and return saved installation status without launching tools.

        Reports identify each saved profile, observed version/location, check
        time, and whether its validation remains applicable to configuration.

        These are installation observations, not live process inspections.
        Persistent-session adapters can add separately labeled runtime state.
        """
        if type(verbose) is not bool:
            raise TypeError("verbose must be Boolean.")
        if type(printOutput) is not bool:
            raise TypeError("printOutput must be Boolean.")

        reports = cls.getToolReports(configFile=configFile)
        if printOutput:
            cls._printToolReports(reports, verbose=verbose, configFile=configFile)
        return reports

    @classmethod
    def print(cls, *, verbose=False, configFile=None):
        """Print saved tool/profile observations; use validate() to recheck."""
        return cls.status(verbose=verbose, configFile=configFile)

    @staticmethod
    def _retainValidationReport(directory, record):
        """Retain a complete validation record in a new, uniquely named file.

        No automatic deletion or replacement of prior reports occurs.
        Storage errors propagate rather than silently dropping diagnostics.
        """
        import json
        import os
        from pathlib import Path
        from uuid import uuid4

        record = _copyProvenance(record)
        content = (
            json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n"
        ).encode("utf-8")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"validation-{uuid4().hex}.json"

        # An interrupted/failed write is retained for diagnosis, but its path
        # is not installed in the summary cache unless this write completes.
        with path.open("xb") as target:
            if target.write(content) != len(content):
                raise OSError(f"Incomplete validation-report write: {path}")
            target.flush()
            os.fsync(target.fileno())

        return path
    
    @classmethod
    def printInstallationNotice(cls):
        """Display post-installation instructions before installation starts.

        Shared by tool installers. Does not validate, install, or modify settings.
        The reminder applies after successful installation, not cancellation.
        """
        from .pglMessages import pglMessages

        className = cls.__name__
        command = (
            f"from {cls.__module__} import {className}\n"
            f"{className}.validate(timeout=120)"
        )

        pglMessages.print(
            f"\nIMPORTANT — AFTER INSTALLING {cls.toolLabel or className}\n\n"
            "After installation completes successfully:\n"
            "  1. Restart your notebook kernel.\n"
            "  2. Run the following command to validate the installation "
            "and refresh its saved status:\n\n"
            f"{command}\n",
            emphasize=True,
        )

    @classmethod
    def _acceptDialogValidations(cls, records, *, configFile=None):
        """Publish explicit dialog checks matching the saved profile values.

        Does not probe tools or change configuration.
        Unchecked profiles keep their existing observations.
        Full reports/logs stay in retained worker directories.
        Last matching attempt wins, including a failed check.

        Concurrent writers are unsupported; detected changes abort publication.
        """
        import json
        import sys
        from datetime import datetime
        from pathlib import Path

        records = _copyProvenance(records)
        if type(records) is not list:
            raise TypeError("Validation records must be a list.")
        if not records: return 0

        configPath = cls._toolSettingsPath(configFile)
        configurationDocument = cls._readToolSettings(configPath)
        statusPath = configPath.with_name(f"{configPath.stem}.status.json")

        def readStatusBytes():
            if not statusPath.exists(): return None
            with statusPath.open("rb") as source:
                content = source.read(1024 * 1024 + 1)
            if len(content) > 1024 * 1024:
                raise ValueError("Tool status cache exceeds 1 MiB.")
            return content

        def uniqueKeys(pairs):
            result = {}
            for key, value in pairs:
                if key in result: raise ValueError(f"Duplicate status key: {key!r}")
                result[key] = value
            return result

        def rejectConstant(value):
            raise ValueError(f"Nonfinite status value: {value}")

        oldBytes = readStatusBytes()
        statusDocument = {"schemaVersion": 2, "tools": {}}
        if oldBytes is not None:
            previous = _copyProvenance(json.loads(
                oldBytes, object_pairs_hook=uniqueKeys,
                parse_constant=rejectConstant,
            ))
            if (
                type(previous) is not dict
                or set(previous) != {"schemaVersion", "tools"}
                or type(previous["schemaVersion"]) is not int
                or previous["schemaVersion"] not in (1, 2)
                or type(previous["tools"]) is not dict
            ):
                raise ValueError("Invalid tool status cache.")
            if previous["schemaVersion"] == 2: statusDocument = previous

        adapters = cls.registeredTools()
        reportFields = {
            "toolName", "label", "status", "available",
            "version", "location", "diagnostic", "details",
        }
        accepted = {}

        for record in records:
            if type(record) is not dict or set(record) != {
                "toolName", "installation", "context", "checkedAt", "report",
            }:
                raise ValueError("Invalid dialog validation record.")

            toolName = record["toolName"]
            profileName = record["installation"]
            if not isinstance(toolName, str) or toolName not in adapters:
                raise ValueError("Validation identifies an unexpected adapter.")
            if not isinstance(profileName, str) or not profileName.strip():
                raise ValueError("Invalid validation profile name.")

            context = record["context"]
            if (
                type(context) is not dict
                or set(context) != {"configuration", "adapter", "pythonExecutable"}
                or type(context["configuration"]) is not dict
                or not isinstance(context["adapter"], str)
                or not isinstance(context["pythonExecutable"], str)
            ):
                raise ValueError("Invalid validation context.")

            checkedAt = record["checkedAt"]
            if not isinstance(checkedAt, str):
                raise ValueError("Invalid validation timestamp.")
            if datetime.fromisoformat(checkedAt).tzinfo is None:
                raise ValueError("Validation timestamp must include a timezone.")

            report = record["report"]
            if type(report) is not dict or set(report) != reportFields:
                raise ValueError("Invalid validation report fields.")
            if report["toolName"] != toolName:
                raise ValueError("Validation report identifies another tool.")
            if report["available"] is not None and type(report["available"]) is not bool:
                raise ValueError("available must be Boolean or None.")
            for name in ("label", "status"):
                if not isinstance(report[name], str) or not report[name].strip():
                    raise ValueError(f"Invalid report {name}.")
            for name in ("version", "location", "diagnostic"):
                if report[name] is not None and not isinstance(report[name], str):
                    raise ValueError(f"Invalid report {name}.")
            if type(report["details"]) is not dict:
                raise ValueError("Invalid validation details.")

            reportPath = report["details"].get("validationReportPath")
            if (
                not isinstance(reportPath, str) or not reportPath.strip()
                or not Path(reportPath).is_absolute()
            ):
                raise ValueError("Missing absolute retained-report path.")

            adapter = adapters[toolName]
            entry = adapter._getInstallationProfiles(configurationDocument)
            if profileName not in entry["installations"]: continue

            settings = adapter._settingsFromValues(entry["installations"][profileName])
            expectedContext = {
                "configuration": {
                    name: getattr(settings, name) for name in settings.configNames
                },
                "adapter": f"{adapter.__module__}.{adapter.__qualname__}",
                "pythonExecutable": sys.executable,
            }
            if context != expectedContext: continue

            accepted[(toolName, profileName)] = {
                "context": context,
                "checkedAt": checkedAt,
                "report": {
                    **report,
                    "details": {"validationReportPath": reportPath},
                },
            }

        if not accepted: return 0

        for (toolName, profileName), record in accepted.items():
            profiles = statusDocument["tools"].setdefault(toolName, {})
            if type(profiles) is not dict:
                raise ValueError("Invalid existing status-profile mapping.")
            profiles[profileName] = record

        if cls._readToolSettings(configPath) != configurationDocument:
            raise ValueError("Configuration changed before publishing validation.")
        if readStatusBytes() != oldBytes:
            raise ValueError("Status cache changed before publishing validation.")

        cls._writeToolSettings(statusPath, statusDocument)
        return len(accepted)

    @staticmethod
    def _printConfigurationProgress(message):
        """Print emphasized progress or forward it from a tool-dialog child.

        The parent supplies the event filename only to its child environment.
        Messages are plain JSON data. Raw probe logs remain separate.
        """
        import json
        import os

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Progress message must be a nonblank string.")

        eventPath = os.environ.get("PGL_TOOL_DIALOG_PROGRESS_FILE")
        if eventPath:
            payload = json.dumps({"message": message}, ensure_ascii=False) + "\n"
            with open(eventPath, "a", encoding="utf-8") as target:
                target.write(payload)
                target.flush()
        else:
            from .pglMessages import pglMessages

            pglMessages.print(message, emphasize=True)
    
    
    
    
################################################################
# dcm2niix
################################################################
class pglDcm2niix(pglExternalTool):
    """Configure, install, and validate the dcm2niix converter.

    The installer adds dcm2niix from conda-forge to the active Conda
    environment. Existing installations can instead be selected by directory.
    """

    toolName = "dcm2niix"
    toolLabel = "dcm2niix"
    multipleInstallations = True
    resolvedLocationField = "directory"
    installationURL = "https://github.com/rordenlab/dcm2niix"

    configurationFields = {
        "directory": {
            "type": "path",
            "default": "",
            "label": "Executable directory",
            "help": (
                "Directory containing dcm2niix. Leave blank to search PATH. "
                "Install adds dcm2niix from conda-forge to the active Conda "
                "environment and records that environment's executable directory."
            ),
        },
    }

    def __init__(self, *, directory=None, installation=None):
        super().__init__(
            executable="dcm2niix",
            directory=directory,
            installation=installation,
        )
        self.lastResult = None
        self.lastAvailability = None

    @classmethod
    def _validateConfiguration(cls, *, configuration=None, timeout=10.0, cacheDirectory=None):
        """Run dcm2niix help and report its version and resolved location."""
        import math
        import os
        import re

        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite.")

        configuration = cls.getConfiguration() if configuration is None else _copyProvenance(configuration)
        settings = cls._settingsFromValues(configuration)
        report = {
            "toolName": cls.toolName,
            "label": cls.toolLabel,
            "status": "Unavailable",
            "available": False,
            "version": None,
            "location": None,
            "diagnostic": None,
            "details": {},
        }
        result = None

        try:
            resolver = pglExternalTool(
                executable="dcm2niix",
                directory=settings.directory.strip() or None,
            )
            executable = resolver._resolveExecutable("dcm2niix", dict(os.environ))
            report["location"] = str(executable)

            runner = pglExternalTool(executable=str(executable))
            result = runner._runCommand(
                arguments=["-h"],
                timeout=timeout,
                cacheDirectory=cacheDirectory,
            )

            output = bytearray()
            for outputPath in (result.stdoutPath, result.stderrPath):
                if outputPath is None:
                    continue
                with outputPath.open("rb") as source:
                    remaining = 1024 * 1024 + 1 - len(output)
                    if remaining <= 0:
                        break
                    output.extend(source.read(remaining))
            if len(output) > 1024 * 1024:
                raise ValueError("dcm2niix validation output exceeds 1 MiB.")

            text = output.decode("utf-8", errors="replace")
            match = re.search(
                r"\bdcm2niix\s+version\s+(v?[0-9][A-Za-z0-9._+-]*)",
                text,
                flags=re.IGNORECASE,
            )
            if match is None:
                raise ValueError("dcm2niix exited without reporting its version.")

            report.update({
                "status": "Available",
                "available": True,
                "version": match.group(1),
                "details": {"probe": result.provenance},
            })

        except Exception as error:
            if isinstance(error, pglToolExecutionError):
                result = error.result

            report["status"] = "Check failed"
            report["diagnostic"] = f"{type(error).__name__}: {error}"
            if result is not None:
                report["details"] = {"probe": result.provenance}

        return _copyProvenance(report)

    def checkAvailable(self, *, timeout=10.0, cacheDirectory=None):
        """Check the selected dcm2niix installation without changing settings."""
        self.lastAvailability = type(self)._validateConfiguration(
            configuration={"directory": self.directory or ""},
            timeout=timeout,
            cacheDirectory=cacheDirectory,
        )
        return self.lastAvailability["available"] is True

    # ========================================================================
    def _conversionSetupError(self):
        """Explain why the selected converter cannot be used."""
        report = self.lastAvailability
        if report["location"] is not None:
            return self._setupError("Not verified", report["diagnostic"], commands=("pglDcm2niix.validate(timeout=120)",))
        if self.directory:
            return self._setupError("Configured executable unavailable", report["diagnostic"])
        return self._setupError(
            "Executable not found",
            report["diagnostic"],
            commands=("pglDcm2niix().install()", "pglDcm2niix.validate(timeout=120)"),
        )

    def install(self, *, timeout=None, cacheDirectory=None):
        """Install dcm2niix from conda-forge into the active Conda environment.

        Requires a Conda-managed environment and an available conda executable.
        The installation is confirmed before package changes. Conda is asked
        to freeze existing packages while adding dcm2niix and its dependencies.

        The selected tool profile is updated to use the installed executable
        directory after a successful install and version check.
        """
        import math
        import os
        import shlex
        import sys
        from copy import deepcopy
        from pathlib import Path

        from .pglDialog import pglDialogs
        from .pglMessages import pglMessages

        recorder = getExecutionRecorder()
        if recorder is not None and recorder.actionID is not None:
            raise RuntimeError("Install dcm2niix before starting scientific actions.")
        if timeout is not None and (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be positive and finite, or None.")

        self.printInstallationNotice()

        prefix = Path(sys.prefix).expanduser().resolve()
        if not (prefix / "conda-meta").is_dir():
            pglMessages.warning(
                "Automatic dcm2niix installation requires a Conda environment. "
                "Install it with your system package manager, then configure its "
                "executable directory and run pglDcm2niix.validate().",
                level=0,
            )
            return None

        executableDirectory = (
            prefix / "Library" / "bin" if os.name == "nt" else prefix / "bin"
        )
        if self.directory and Path(self.directory).expanduser().resolve() != executableDirectory:
            pglMessages.warning(
                "This tool profile points to a different executable directory. "
                "Select the active Conda environment's executable directory "
                "before installing into that environment.",
                level=0,
            )
            return None

        settingsPath = type(self)._toolSettingsPath()
        originalSettings = type(self)._readToolSettings(settingsPath)
        entry = type(self)._getInstallationProfiles(originalSettings)
        profileName = self.installation or entry["defaultInstallation"]
        if profileName not in entry["installations"]:
            raise ValueError("The selected dcm2niix installation profile no longer exists.")
        savedDirectory = entry["installations"][profileName].get("directory", "")
        if (
            savedDirectory.strip()
            and Path(savedDirectory).expanduser().resolve() != executableDirectory
        ):
            pglMessages.warning(
                "The selected tool profile is configured for a different dcm2niix "
                "installation. Choose another profile or configure the active "
                "Conda environment's executable directory before installing.",
                level=0,
            )
            return None

        condaCommand = os.environ.get("CONDA_EXE", "conda")
        condaResolver = pglExternalTool(executable=condaCommand)
        try:
            condaExecutable = condaResolver._resolveExecutable(
                condaCommand,
                dict(os.environ),
            )
        except (FileNotFoundError, ValueError) as error:
            pglMessages.warning(
                f"Could not locate conda: {error}",
                level=0,
            )
            return None

        arguments = [
            "install",
            "--yes",
            "--prefix", str(prefix),
            "--channel", "conda-forge",
            "--override-channels",
            "--freeze-installed",
            "dcm2niix",
        ]
        details = (
            f"Package: conda-forge::dcm2niix\n"
            f"Environment: {prefix}\n"
            f"Executable directory to save: {executableDirectory}\n\n"
            "Conda will add dcm2niix and any required dependencies to this "
            "environment. --freeze-installed asks Conda not to upgrade existing "
            "packages. Network access is required.\n\n"
            f"Command:\n{shlex.join([str(condaExecutable), *arguments])}\n\n"
            "After installation, restart the notebook kernel and run "
            "pglDcm2niix.validate() to refresh the saved verification status."
        )
        if not pglDialogs.confirm(
            "Install dcm2niix?",
            title="Install dcm2niix",
            details=details,
            confirmButtonText="Install",
        ):
            return None

        runner = pglExternalTool(executable=str(condaExecutable))
        result = runner.runCommand(
            arguments=arguments,
            timeout=timeout,
            cacheDirectory=cacheDirectory,
        )
        if result is None:
            return None

        report = type(self)._validateConfiguration(
            configuration={"directory": str(executableDirectory)},
            timeout=30.0,
            cacheDirectory=cacheDirectory,
        )
        if report["available"] is not True:
            pglMessages.warning(
                "Conda completed, but dcm2niix could not be verified: "
                f"{report['diagnostic']}",
                level=0,
            )
            return None

        if type(self)._readToolSettings(settingsPath) != originalSettings:
            raise RuntimeError(
                "Tool settings changed during dcm2niix installation. "
                "The package was installed and verified, but its location "
                "was not saved."
            )

        updatedSettings = deepcopy(originalSettings)
        updatedEntry = type(self)._getInstallationProfiles(updatedSettings)
        updatedEntry["installations"][profileName] = {
            **updatedEntry["installations"][profileName],
            "directory": str(executableDirectory),
        }
        updatedSettings["tools"][type(self).toolName] = updatedEntry
        type(self)._writeToolSettings(settingsPath, updatedSettings)

        self.directory = str(executableDirectory)
        self.lastResult = result
        self.lastAvailability = report
        pglMessages.message(
            f"Installed and verified dcm2niix {report['version']} at {report['location']}."
        )
        return result


################################################################
# AFNI tools
################################################################
class pglAFNI(pglExternalTool):
    """AFNI command access and installation diagnostics.

    directory:
        Optional directory containing AFNI executables.
        When omitted, the initial AFNI executable is discovered through PATH.

    Availability checks:
        Launch afni -ver to identify the installation.
        Optionally launch a requested command with -help.
        Require the requested command to come from the same executable
        directory as the identified AFNI installation.

    Checks establish executable availability, not scientific correctness or
    completeness of every optional AFNI dependency.

    Typed motion commands resolve and verify their selected AFNI installation.
    """
    toolName = "afni"
    toolLabel = "AFNI"
    multipleInstallations = False
    installationURL = "https://afni.nimh.nih.gov/pub/dist/doc/htmldoc/background_install/main_toc.html"
    # programs PGL's AFNI actions run (mriEstimateMotionAFNI and the alignments): an installation without them is a partial AFNI (e.g.
    # conda-forge's afni package, about 70 of AFNI's programs), which checkAvailable reports as not available
    requiredPrograms = ("3dvolreg", "3dAllineate", "3dAttribute")
    resolvedLocationField = "directory"
    

    def __init__(self, *, directory=None, installation=None):
        """Select an AFNI installation without probing or advancing setup."""
        super().__init__(
            executable="afni",
            directory=directory,
            installation=installation,
        )
        self.lastResult = None
        self.lastAvailability = None
    ################################################################
    # Check availability, including managed installation progress
    ################################################################
    def checkAvailable(self, commandName=None, *, timeout=10.0, cacheDirectory=None, installPath="~/proj/afni"):
        """Check the selected installation without advancing setup.

        Incomplete managed setup warns with continuation instructions and
        returns False. Finding another AFNI on PATH cannot hide that state.

        Verified managed setup is probed at installPath/abin.
        When no state exists, an existing installPath/abin directory is checked
        before falling back to ordinary PATH discovery.

        An explicitly configured directory outside installPath/abin checks
        that separate installation without consulting this root's state.

        The check does not modify the instance's executable directory,
        install files, mark verification complete, or run installation stages.
        """
        from pathlib import Path

        from .pglMessages import pglMessages

        self.lastResult = None
        self.lastAvailability = None

        try:
            installation = pglAFNIInstallation(installPath)
            managedDirectory = installation.root / "abin"
            explicitDirectory = None if self.directory is None else Path(self.directory).expanduser().resolve()

            selectedManaged = explicitDirectory is None or explicitDirectory == managedDirectory.resolve()

            if not selectedManaged:
                return self._checkAvailable(
                    commandName,
                    timeout=timeout,
                    cacheDirectory=cacheDirectory,
                )

            state = installation.readState()

            if state is not None and state["status"] != "verified":
                message = installation.continuationMessage(state)
                self.lastAvailability = {
                    "schemaVersion": 1,
                    "tool": "AFNI",
                    "requestedCommand": commandName,
                    "available": False,
                    "installationStatus": state["status"],
                    "installPath": str(installation.root),
                    "error": {"message": message},
                }
                pglMessages.warning(message)
                return False

            # Existing managed content is not silently bypassed in favor of
            # another installation on PATH, even if its executable is missing.
            if state is not None or managedDirectory.exists():
                probe = pglAFNI(directory=str(managedDirectory))
                available = probe._checkAvailable(
                    commandName,
                    timeout=timeout,
                    cacheDirectory=cacheDirectory,
                )
                self.lastResult = probe.lastResult
                self.lastAvailability = deepcopy(probe.lastAvailability)

                if self.lastAvailability is not None:
                    self.lastAvailability["installPath"] = str(installation.root)
                    self.lastAvailability["installationStatus"] = None if state is None else state["status"]

                return available

            return self._checkAvailable(
                commandName,
                timeout=timeout,
                cacheDirectory=cacheDirectory,
            )

        except Exception as error:
            self.lastAvailability = {
                "schemaVersion": 1,
                "tool": "AFNI",
                "requestedCommand": commandName,
                "available": False,
                "error": {
                    "errorType": type(error).__name__,
                    "message": str(error),
                },
            }
            pglMessages.warning(f"AFNI availability could not be established: {type(error).__name__}: {error}")
            return False
    
    ################################################################
    # Check AFNI installation and optional command availability
    ################################################################
    def _checkAvailable(self, commandName=None, *, timeout=10.0, cacheDirectory=None):
        """Check AFNI without opening images or modifying its installation.

        None checks the installation using afni -ver.
        A command name, for example "3dvolreg", additionally runs -help.

        Returns True when the probes succeed.
        Ordinary failures warn at the default level and return False.
        KeyboardInterrupt and SystemExit propagate.

        lastAvailability records the outcome, reported version, executable
        directory, and probe provenance. lastResult holds the latest probe
        result, including a failed probe when available.

        Probe logs are retained through the shared runner. Inside an action,
        probes also enter its invocation history automatically.

        This is an explicit diagnostic method: failure returns False even
        inside an action. Scientific execution must not ignore that result.
        The typed motion commands also check the selected AFNI installation.

        No automatic installation or PATH/shell-profile modification occurs.

        Examples:
            afni = pglAFNI()
            available = afni.checkAvailable()
            available = afni.checkAvailable("3dvolreg")
        """
        import math
        import os
        import sys
        from pathlib import Path

        from .pglMessages import pglMessages

        self.lastResult = None
        self.lastAvailability = {
            "schemaVersion": 1,
            "tool": "AFNI",
            "requestedCommand": None,
            "available": False,
            "reportedVersion": None,
            "executableDirectory": None,
            "probes": [],
            "error": None,
        }

        def runProbe(executable, arguments):
            """Use the recording engine without duplicate public warnings."""
            try:
                result = self._runCommand(
                    executable,
                    arguments=arguments,
                    timeout=timeout,
                    cacheDirectory=cacheDirectory,
                )
            except pglToolExecutionError as error:
                self.lastResult = error.result
                self.lastAvailability["probes"].append(error.result.provenance)
                raise

            self.lastResult = result
            self.lastAvailability["probes"].append(result.provenance)
            return result

        def readProbeText(result, limit=16384):
            """Read bounded diagnostic text without loading arbitrary log sizes."""
            sections = []

            for path in (result.stdoutPath, result.stderrPath):
                if path is None: continue

                with path.open("rb") as source:
                    content = source.read(limit + 1)

                text = content[:limit].decode("utf-8", errors="replace").strip()
                if len(content) > limit: text += "\n[Diagnostic text truncated]"
                if text: sections.append(text)

            return "\n".join(sections)

        try:
            if commandName is not None:
                if not isinstance(commandName, str) or not commandName.strip():
                    raise ValueError("commandName must be a nonblank executable name or None.")

                # Package selection belongs to directory, not a second path
                # silently pointing to another installation.
                if (
                    commandName != commandName.strip()
                    or commandName.startswith("-")
                    or commandName in (".", "..")
                    or any(character in commandName for character in ("/", "\\", "\x00", "\n", "\r"))
                ):
                    raise ValueError("Supply an executable name such as '3dvolreg'; use directory to select an installation.")

                self.lastAvailability["requestedCommand"] = commandName

            if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("timeout must be positive and finite.")

            # Resolve once, then invoke the explicitly resolved executable.
            # Keep its invocation directory for sibling command discovery;
            # the base runner separately records the resolved target identity.
            effectiveEnvironment = dict(os.environ)

            if self.directory is not None:
                invocationDirectory = Path(self.directory)
                afniExecutable = self._resolveExecutable("afni", effectiveEnvironment)
            else:
                import shutil

                discovered = shutil.which("afni", path=effectiveEnvironment.get("PATH", os.defpath))
                if discovered is None:
                    # Route missing executable attempts through the recorder.
                    runProbe("afni", ["-ver"])
                    raise RuntimeError("AFNI discovery returned inconsistent results.")

                invocationDirectory = Path(discovered).absolute().parent
                afniExecutable = self._resolveExecutable(str(Path(discovered).absolute()), effectiveEnvironment)

            self.lastAvailability["executableDirectory"] = str(invocationDirectory)

            versionResult = runProbe(str(afniExecutable), ["-ver"])
            versionText = readProbeText(versionResult)

            if not versionText:
                raise RuntimeError("AFNI exited successfully but returned no version information.")

            self.lastAvailability["reportedVersion"] = versionText

            # the whole of AFNI, not a part of it: the programs PGL's actions run, beside afni
            missing = [name for name in self.requiredPrograms if not os.access(invocationDirectory / name, os.X_OK)]
            if missing:
                raise RuntimeError(f"The AFNI in {invocationDirectory} is incomplete: it lacks {', '.join(missing)}, which PGL's AFNI actions run "
                                   "(a partial AFNI, e.g. conda-forge's afni package, has only some of AFNI's programs). Install AFNI's own binaries.")

            # Do not identify one AFNI installation and then quietly check a
            # command from a different installation farther down PATH.
            if commandName is not None and commandName != "afni":
                commandPath = invocationDirectory / commandName
                helpResult = runProbe(str(commandPath), ["-help"])

                if not readProbeText(helpResult):
                    raise RuntimeError(f"{commandName!r} exited successfully but returned no help information.")

            self.lastAvailability["available"] = True
            pglMessages.message(
                f"AFNI is available: {invocationDirectory}"
                + (f"\nCommand checked: {commandName}" if commandName is not None else "")
                + f"\n{versionText}"
            )
            return True

        except Exception as error:
            self.lastAvailability["error"] = {
                "errorType": type(error).__name__,
                "message": str(error),
            }

            details = str(error)

            # Include actual loader/library diagnostics, not just the exit
            # code. Preserve the complete logs for further inspection.
            if self.lastResult is not None and self.lastResult.status != "success":
                try:
                    probeText = readProbeText(self.lastResult, limit=4000)
                    if probeText: details += f"\n\nProbe output:\n{probeText}"
                except OSError:
                    details += "\nProbe logs could not be read."

            platformNote = ""
            if sys.platform == "win32":
                platformNote = (
                    "\n\nNative Windows execution is not an established AFNI "
                    "backend here. Use AFNI's supported Linux/WSL guidance. "
                    "This adapter does not translate Windows paths into WSL "
                    "paths or automatically launch commands through WSL."
                )

            pglMessages.warning(
                f"AFNI availability check failed.\n\n{details}\n\n"
                f"Official installation instructions:\n{self.installationURL}\n\n"
                "If AFNI is already installed, supply its executable directory:\n"
                "    afni = pglAFNI(directory='/path/to/afni/bin')\n"
                "    afni.checkAvailable()\n\n"
                "A launch failure can indicate missing system libraries or "
                "an incompatible executable architecture, even when the file exists."
                f"{platformNote}"
            )
            return False
        
    ################################################################
    # Describe the supported installation procedure
    ################################################################
    def installPlan(self, installPath="~/proj/afni"):
        """Print and return the AFNI installation plan without making changes.

        installPath is the installation root, not the executable directory.
        Defaults to ~/proj/afni.

        Returns a JSON-compatible plan dictionary, or None with a warning
        for unsupported platforms or invalid paths.

        Supports macOS 12+ on native Intel or Apple Silicon.
        Other platform adapters can be added without changing the public API.

        Does not download scripts, create directories, alter configuration,
        probe external commands, or request confirmation.

        Describes the complete procedure, not the current installation stage.
        The installation coordinator will resolve saved progress separately.

        The plan is descriptive, not an executable command specification.
        Exact staged scripts and their identities must be reviewed before
        execution is offered.

        Usage:
            plan = afni.installPlan()
            plan = afni.installPlan(installPath="~/tools/afni")
        """
        import os
        import platform
        from pathlib import Path

        from .pglMessages import pglMessages

        try:
            pathText = os.fspath(installPath)
            if not isinstance(pathText, str) or not pathText.strip():
                raise ValueError("installPath must be a nonblank local path.")

            if (
                "://" in pathText
                or "::" in pathText
                or any(character in pathText for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("installPath must be an ordinary local path without NUL or newlines.")

            # Expand and normalize without creating the destination.
            root = Path(pathText).expanduser().resolve()
            home = Path.home().resolve()

            if root == Path(root.anchor) or root == home:
                raise ValueError("Choose a dedicated installation directory, not the filesystem root or your home directory.")

            if root.exists() and not root.is_dir():
                raise ValueError(f"installPath exists but is not a directory: {root}")

            recipe = _getAFNIInstallationPlatform()
            system = recipe["system"]
            machine = recipe["machine"]
            macOSVersion = recipe["version"]

            executableDirectory = root / "abin"
            buildDirectory = root / "build"
            installationDirectory = root / "install"

            for directory in (executableDirectory, buildDirectory, installationDirectory):
                if directory.is_symlink():
                    raise ValueError(f"Installation subdirectories must not be symlinks: {directory}")
                if directory.exists() and not directory.is_dir():
                    raise ValueError(f"Installation subdirectory is occupied by a file: {directory}")

            # These are the official procedure sources supplied and reviewed.
            # Their mutable URLs do not establish a pinned installer identity.
            sourceRoot = "https://raw.githubusercontent.com/afni/afni/master/src/other_builds"
            scriptNames = (
                *recipe["adminScripts"],
                recipe["userWrapper"],
                "OS_notes.macos_12_b_user.tcsh",
            )

            sources = [
                {"filename": name, "url": f"{sourceRoot}/{name}"}
                for name in scriptNames
            ]

            sourceText = "\n".join(f"  {item['filename']}\n    {item['url']}" for item in sources)
            existingText = (
                "The executable directory already exists. Its contents must be "
                "inspected before installation is offered; this plan does not "
                "authorize overwriting them."
                if executableDirectory.exists()
                else "The executable directory does not currently exist."
            )

            details = f"""AFNI INSTALLATION PLAN
======================

Platform
--------
System: macOS {macOSVersion}
Architecture: {machine}
Installation procedure: official macOS {recipe["label"]} setup, with explicit
user-level destination adaptations.

Locations
---------
Installation root: {root}
AFNI executables and resources: {executableDirectory}
Build workspace and AFNI-managed backups: {buildDirectory}
Installation scripts, records, and logs: {installationDirectory}

{existingText}

STAGE 1 — ADMINISTRATOR SETUP
----------------------------
Run the official administrator scripts in Terminal, in this order:

  zsh {recipe["adminScripts"][0]}
  zsh {recipe["adminScripts"][1]}

The reviewed procedure:
- Runs the official Homebrew installer.
- Adds Homebrew initialization to shell startup files.
- Disables Homebrew analytics.
- Installs Python, compilers, and AFNI build dependencies through Homebrew.
- Installs XQuartz.
- Adds Homebrew Python paths to shell startup files.
- Downloads and installs R 4.5.2 system-wide.

Package managers and downloaded installers can make additional dependency
changes. Administrator passwords are entered directly in Terminal.
PGL does not collect passwords.

STAGE 2 — RESTART THE MAC
------------------------
The official procedure requires a reboot after administrator setup.
PGL will not restart the machine automatically.

After reboot, reopen Python or your notebook and call:

  afni = pglAFNI()
  afni.install()

For a nondefault installation root, pass the same installPath when resuming.

The installation coordinator will use its saved record to offer the next
stage. It must not silently repeat administrator setup or mistake a restarted
Python process for a rebooted computer.

STAGE 3 — USER INSTALLATION
--------------------------
Follow the official user-level setup, adapting destination references to
the locations above.

The reviewed procedure:
- Sets Terminal/XQuartz focus-following preferences.
- Bootstraps AFNI supporting scripts and atlases.
- Updates bash, zsh, and tcsh startup files and command completion.
- Builds package {recipe["package"]} using /usr/bin/gcc.
- Installs the build into the selected executable directory.
- Configures R_LIBS when unset and installs AFNI R packages.
- Adds /opt/X11/bin to shell paths when needed.
- Creates missing AFNI/SUMA user configuration.
- Generates AFNI command help information.

Destination adaptations:
- Bootstrap with -bindir pointing to the selected executable directory.
- Configure shell paths with init_user_dotfiles.py -dir_bin for that directory.
- Build with explicit -abin and -build_root destinations.
- Replace other hard-coded ~/abin references consistently.
- Resolve subsequent AFNI commands from this installation.

The exact adapted scripts must be shown before approval. They are derived
from the official procedure, not byte-for-byte official scripts.

Homebrew, XQuartz, system R, shell startup files, user configuration, and
R libraries retain their normal locations outside the installation root.
HOME is not changed and no hidden ~/abin symlink is created.

EXISTING INSTALLATIONS AND BACKUPS
---------------------------------
AFNI's builder can back up and replace an existing executable installation.
It can also remove older AFNI-managed backups.
Build workspaces may be updated or replaced on subsequent builds.
Repeating an installation stage requires renewed approval.

VERIFICATION
------------
Check AFNI's reported version and required command availability.
Run afni_system_check.py -check_all and retain its diagnostics.
Review its recommendations and separately test AFNI/SUMA GUI functionality.

A script exiting zero or printing "setup is complete" does not establish
that all dependencies and scientific commands work.

The running notebook does not inherit shell-profile changes automatically.
A new terminal/kernel may be required.

CONSENT AND RECOVERY
-------------------
This method only describes the procedure. Nothing has been installed.
Before execution, PGL will print and display the actual stage plan and ask
for confirmation.

Cancelling before launch makes no installation changes.
Cancelling after launch does not undo completed changes.
Installation is not a transaction.

Official scripts download additional scripts, packages, and source code.
Recording the initial script hashes does not pin all downstream downloads.

Optional Bootcamp data are not included.

OFFICIAL PROCEDURE SOURCES
--------------------------
{sourceText}

Installation documentation:
  {self.installationURL}
"""

            plan = {
                "schemaVersion": 1,
                "kind": "installationOverview",
                "tool": "AFNI",
                "platform": {
                    "system": system,
                    "machine": machine,
                    "version": macOSVersion,
                },
                "installPath": str(root),
                "executableDirectory": str(executableDirectory),
                "buildDirectory": str(buildDirectory),
                "installationDirectory": str(installationDirectory),
                "sources": sources,
                "details": details,
            }

        except (TypeError, ValueError, OSError, RuntimeError) as error:
            pglMessages.warning(f"AFNI installation plan was not created: {error}")
            return None

        pglMessages.print(details)
        return plan
    
    ################################################################
    # Start or resume a staged AFNI installation
    ################################################################
    def install(self, installPath="~/proj/afni", *, stage="auto"):
        """Start, resume, review, or check a managed AFNI installation.

        installPath:
            Installation root; defaults to ~/proj/afni.

        stage:
            auto: select from saved progress.
            admin: request initial administrator setup.
            user: request user setup, allowing separately installed
                prerequisites after explicit acknowledgment.

        Normal progression:
            administrator setup → reboot → user setup
            → diagnostic review → verified installation

        Returns:
            A stage/state dictionary when launch was requested or installation
            verification succeeded.
            None on cancellation, refusal, or ordinary failure.

        Terminal launch is not installation success.
        Failed/interrupted/uncertain stages require explicit recovery review;
        they are not silently retried.

        After successful verification, this instance uses installPath/abin.
        Existing scientific session data and action history are not modified.

        Ordinary failures warn without escaping to the caller.
        KeyboardInterrupt and SystemExit propagate.
        """
        from .pglMessages import pglMessages
        self.printInstallationNotice()
        try:
            installation = pglAFNIInstallation(installPath)
            decision = installation.getResumeStatus(stage=stage)
            nextStage = decision["nextStage"]

            if nextStage is None:
                state = installation.readState()
                message = installation.continuationMessage(state) if state is not None else decision["message"]
                pglMessages.warning(message)
                return None

            if nextStage == "admin":
                return installation.launchAdmin()

            if nextStage == "user":
                return installation.launchUser(stage=stage)

            if nextStage == "review":
                state = installation.reviewInstallation()
                if state is not None:
                    self.directory = str(installation.root / "abin")
                return state

            if nextStage == "check":
                if not self.checkAvailable(
                    "3dvolreg",
                    installPath=installation.root,
                ):
                    return None

                # Do not let an explicitly selected unrelated installation
                # stand in for verification of the requested installPath.
                target = str(installation.root / "abin")
                if self.directory is not None:
                    from pathlib import Path

                    if Path(self.directory).expanduser().resolve() != installation.root / "abin":
                        probe = pglAFNI(directory=target)
                        if not probe._checkAvailable("3dvolreg"): return None
                        self.lastResult = probe.lastResult
                        self.lastAvailability = deepcopy(probe.lastAvailability)

                self.directory = target
                pglMessages.message(f"AFNI is ready at {target}. No installation commands were run.")
                return installation.readState()

            raise ValueError(f"Unsupported installation continuation: {nextStage!r}")

        except Exception as error:
            pglMessages.warning(f"AFNI installation did not advance: {type(error).__name__}: {error}")
            return None
        
    ################################################################
    # Record AFNI motion execution without embedding scientific results
    ################################################################
    @staticmethod
    def _finishMotionInvocation(recorder, result, details, previousIDs, standalone, payloadKey, error):
        """Keep the full interpretation on the live result and reference outputs in history."""
        children = [record for record in recorder.exportInvocations() if record["invocationID"] not in previousIDs and record["invocationID"] != result.invocationID]
        recorded = {key: value for key, value in details.items() if key != payloadKey}
        recorded["childInvocationIDs"] = [record["invocationID"] for record in children]
        recorder.finishInvocation(result.invocationID, status=result.status, result=recorded, error=error)
        if standalone: recorder.close()

        invocation = next(record for record in recorder.exportInvocations() if record["invocationID"] == result.invocationID)
        invocation["result"] = {**details, "childInvocations": children}
        result._provenance = {"schemaVersion": 1, "environment": recorder.exportEnvironment(), "invocation": invocation}

    ################################################################
    # Estimate and interpret within-run rigid motion
    ################################################################
    def _motionExecutables(self, commandNames=("afni", "3dvolreg", "3dAttribute")):
        """Resolve AFNI commands, by default the motion commands, from one installation."""
        import os
        import shutil
        import sys
        from pathlib import Path

        managed = pglAFNIInstallation()
        managedDirectory = managed.root / "abin"
        selected = Path(self.directory).expanduser().resolve() if self.directory else None
        if selected is None or selected == managedDirectory.resolve():
            try:
                state = managed.readState()
            except (OSError, ValueError) as error:
                raise self._setupError("Installation status unreadable", str(error)) from error
            if state is not None and state["status"] != "verified":
                raise pglToolSetupError(managed.continuationMessage(state))
            if state is not None or managedDirectory.exists():
                selected = managedDirectory

        if selected is None:
            discovered = shutil.which("afni")
            if discovered is None:
                detail = "AFNI was not found on PATH."
                commands = ("pglAFNI.configure()", "pglAFNI.validate(timeout=120)")
                if sys.platform == "darwin":
                    commands = ("pglAFNI().install()", "pglAFNI.validate(timeout=120)")
                else:
                    detail += f" Install AFNI for this platform using {self.installationURL}."
                raise self._setupError("Executable not found", detail, commands=commands)
            selected = Path(discovered).absolute().parent

        try:
            environment = dict(os.environ)
            commands = {name: self._resolveExecutable(str(selected / name), environment) for name in commandNames}
        except FileNotFoundError as error:
            detail = f"{error} Check any afniDirectory override on this action."
            raise self._setupError("Configured installation incomplete", detail) from error
        return selected, commands

    # ========================================================================
    def _verifyMotionVersion(self, executable, logDirectory):
        """Verify the selected AFNI runtime using its version probe."""
        try:
            result = self._runCommand(str(executable), arguments=["-ver"], timeout=10.0, cacheDirectory=logDirectory)
            versionParts = []
            for path in (result.stdoutPath, result.stderrPath):
                with path.open("rb") as handle: content = handle.read(65537)
                if len(content) > 65536: raise ValueError("AFNI version output exceeds the supported size.")
                message = content.decode("utf-8", errors="replace").strip()
                if message: versionParts.append(message)
            if not versionParts: raise ValueError("AFNI returned no version information.")
        except (OSError, RuntimeError, ValueError) as error:
            raise self._setupError("Not verified", str(error), commands=("pglAFNI.validate(timeout=120)",)) from error
        return result, "\n".join(versionParts)

    # ========================================================================
    def volreg(self, inputImage, *, referenceVolume=0, twoPass=True, cacheDirectory=None, timeout=None, sourceStageID=None, physicalSpaceID=None):
        """Estimate within-run motion and interpret its native AFNI matrices.

        Uses the existing _volreg() execution engine, then reads AFNI geometry
        attributes and converts matrices to explicit voxel sampling maps.

        referenceVolume is a zero-based index in the supplied image.
        This wrapper processes all supplied volumes in their existing order.

        Initial interpretation support:
            4D NIfTI, millimeter spatial units, coded qform.
            This wrapper does not require qform and sform to agree.
            Reference and input share the same image grid.

        sourceStageID:
            Explicit image-stage identity supplied by a scientific action.
            None uses a content-based identity for standalone execution.

        physicalSpaceID:
            Explicit physical reference identity. None uses a source-specific
            identity rather than assuming unrelated scans share a frame.

        AFNI-native coordinates are interpreted through pglMRITransforms using
        AFNI's queried geometry attributes, not treated as qform coordinates.

        Always estimates with -prefix NULL. No corrected image is generated.

        Returns pglToolResult with native outputs and interpreted transforms
        under provenance["invocation"]["result"]["interpretation"].

        Freeform failures warn and return None. Within an action, failures
        propagate internally so scientific execution stops immediately.
        """
        from contextlib import nullcontext
        from pathlib import Path

        import nibabel as nib
        import numpy as np

        from .pglMessages import pglMessages
        from .pglMRI import pglMRITransforms

        self.lastResult = None
        recorder = getExecutionRecorder()
        standalone = recorder is None
        if standalone: recorder = pglExecutionRecorder()

        context = recorder.activate() if standalone else nullcontext()

        try:
            with context:
                source = Path(inputImage).expanduser().resolve()
                parameters = {
                    "referenceVolume": referenceVolume,
                    "twoPass": twoPass,
                    "timeout": timeout,
                    "sourceStageID": sourceStageID,
                    "physicalSpaceID": physicalSpaceID,
                }
                invocationID = recorder.beginInvocation({
                    "operation": "interpretedWithinRunMotion",
                    "adapter": "pgl.AFNI.3dvolreg.sharedGrid.v1",
                    "inputPath": str(source),
                    "parameters": parameters,
                })
                result = pglToolResult(invocationID)
                details = {"outputs": {}, "interpretation": None}
                errorRaised = None
                errorRecord = None
                previousIDs = {
                    record["invocationID"] for record in recorder.exportInvocations()
                }

                try:
                    identity = self._fileIdentity(source)
                    image = nib.load(source)

                    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
                        raise TypeError("Expected a single-file NIfTI image.")
                    if len(image.shape) != 4 or image.shape[3] < 2:
                        raise ValueError("Within-run motion requires at least two volumes.")
                    if image.header.get_xyzt_units()[0] != "mm":
                        raise ValueError("This initial AFNI interpretation adapter requires millimeter spatial units.")

                    qform, _ = image.get_qform(coded=True)
                    if qform is None:
                        raise ValueError("A coded acquisition qform is required by the current frame interpretation.")

                    # Do not compare qform with sform. They may describe
                    # different coordinate systems for the same voxel array.
                    # Preserve AFNI-native-frame interpretation below.
                    stageID = sourceStageID or f"image:{identity['sha256']}"
                    spaceID = physicalSpaceID or f"sourcePhysical:{identity['sha256']}"
                    details["sourceIdentity"] = identity
                    details["sourceStageID"] = stageID

                    native = self._volreg(
                        source,
                        referenceVolume=referenceVolume,
                        twoPass=twoPass,
                        cacheDirectory=cacheDirectory,
                        timeout=timeout,
                    )
                    result.returnCode = native.returnCode
                    result.logDirectory = native.logDirectory
                    result.stdoutPath = native.stdoutPath
                    result.stderrPath = native.stderrPath

                    nativeDetails = native.provenance["invocation"]["result"]
                    executableDirectory = Path(nativeDetails["executableDirectory"])
                    attributes = {}

                    # Query the same installation used for estimation.
                    for name, count in (
                        ("ORIENT_SPECIFIC", 3),
                        ("DELTA", 3),
                        ("ORIGIN", 3),
                        ("IJK_TO_DICOM_REAL", 12),
                    ):
                        query = self._runCommand(
                            executableDirectory / "3dAttribute",
                            arguments=[name, str(source)],
                            timeout=15,
                            cacheDirectory=result.logDirectory,
                        )
                        text = query.stdoutPath.read_text(encoding="utf-8", errors="replace")
                        values = np.array([float(value) for value in text.split()])
                        if values.shape != (count,) or not np.isfinite(values).all():
                            raise ValueError(f"Unexpected AFNI attribute {name}.")
                        attributes[name] = values.tolist()

                    rows = np.loadtxt(
                        native.outputs["matrices"]["localPath"],
                        comments="#",
                        ndmin=2,
                    )

                    # AFNI's native millimeter frame is not the voxel-index
                    # frame or simply the qform world frame. Keep the explicit
                    # frame conversion in pglMRITransforms.
                    interpretation = pglMRITransforms.interpretAFNIVolreg(
                        rows,
                        attributes=attributes,
                        geometryID=stageID,
                        physicalSpaceID=spaceID,
                        spatialShape=list(image.shape[:3]),
                        voxelToPhysicalMM=qform,
                        volumeIndices=list(range(image.shape[3])),
                        referenceVolumeIndex=referenceVolume,
                        afniVersion=nativeDetails["reportedVersion"],
                    )

                    if self._fileIdentity(source) != identity:
                        raise ValueError("Source bytes changed during motion estimation/interpretation.")

                    details.update({
                        "outputs": native.outputs,
                        "interpretation": interpretation,
                        "reportedVersion": nativeDetails["reportedVersion"],
                        "executableDirectory": str(executableDirectory),
                        "sourceUnchanged": True,
                    })
                    result.status = "success"

                except BaseException as error:
                    errorRaised = error
                    result.status = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
                    errorRecord = {"errorType": type(error).__name__, "message": str(error)}

                    if isinstance(error, pglToolExecutionError):
                        failed = error.result
                        result.returnCode = failed.returnCode
                        result.stdoutPath = failed.stdoutPath
                        result.stderrPath = failed.stderrPath
                        if result.logDirectory is None: result.logDirectory = failed.logDirectory

                finally:
                    self._finishMotionInvocation(recorder, result, details, previousIDs, standalone, "interpretation", errorRecord)
                    self.lastResult = result

                if errorRaised is not None:
                    if not isinstance(errorRaised, Exception): raise errorRaised
                    raise pglToolExecutionError(
                        f"AFNI motion estimation/interpretation failed: {errorRecord['message']}",
                        result,
                    ) from errorRaised

                return result

        except Exception as error:
            if isinstance(error, pglToolExecutionError):
                self.lastResult = error.result

            active = getExecutionRecorder()
            if active is not None and active.actionID is not None:
                raise

            pglMessages.warning(f"AFNI motion estimation stopped: {type(error).__name__}: {error}")
            return None

    ################################################################
    # Recorded motion-estimation implementation
    ################################################################
    def _volreg(self, inputImage, *, referenceVolume=0, twoPass=True, cacheDirectory=None, timeout=None):
        """Execute estimation and validate outputs before reporting success.

        Creates one enclosing scientific-tool invocation plus the ordinary
        version and subprocess invocation records.

        Displays AFNI's verbose estimation output while retaining full logs.
        This is native tool output, not an estimated percentage or ETA.

        Input/output hashes identify file bytes, not scientific correctness.
        Source mutation is checked before/after execution, but concurrent
        source/tool modification is unsupported.

        Header inspection remains lazy with respect to voxel arrays.
        The AFNI subprocess necessarily reads image data for estimation.
        """
        import math
        import os
        import tempfile
        from contextlib import nullcontext
        from pathlib import Path

        import nibabel as nib
        import numpy as np

        if type(referenceVolume) is not int or referenceVolume < 0:
            raise ValueError("referenceVolume must be a nonnegative integer.")
        if type(twoPass) is not bool:
            raise ValueError("twoPass must be True or False.")
        if timeout is not None:
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("timeout must be positive and finite, or None.")

        source = Path(inputImage).expanduser().resolve()
        if not source.is_file() or not source.name.lower().endswith((".nii", ".nii.gz")):
            raise ValueError("inputImage must be an existing local .nii or .nii.gz file.")

        # AFNI interprets selectors in dataset arguments. Reject ambiguous
        # literal filenames rather than silently treating them as selectors.
        if any(character in str(source) for character in ("[", "]", "<", ">", "\x00", "\n", "\r")):
            raise ValueError("The image path contains characters ambiguous in an AFNI dataset argument.")

        cacheRoot = None
        if cacheDirectory is not None:
            cacheText = os.fspath(cacheDirectory)
            if (
                not isinstance(cacheText, str) or not cacheText.strip()
                or "://" in cacheText or "::" in cacheText
                or any(character in cacheText for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("cacheDirectory must be an ordinary local path.")
            cacheRoot = Path(cacheText).expanduser().resolve()

        recorder = getExecutionRecorder()
        standalone = recorder is None
        if standalone: recorder = pglExecutionRecorder()

        # Standalone version/subprocess calls share this private context.
        # Within an action, retain the existing action recorder.
        context = recorder.activate() if standalone else nullcontext()

        with context:
            invocationID = recorder.beginInvocation({
                "adapter": f"{type(self).__module__}.{type(self).__qualname__}",
                "operation": "volreg",
                "parameters": {
                    "referenceVolume": referenceVolume,
                    "twoPass": twoPass,
                    "interpolation": "Fourier",
                    "writeCorrectedImage": False,
                    "verbose": True,
                },
                "inputPath": str(source),
                "timeoutSeconds": timeout,
                "dependencyCapture": {
                    "status": "declaredInputsAndOutputs",
                    "limitations": [
                        "Shared-library and implicit AFNI configuration contents are not captured.",
                        "Matrix interpretation/application is not implemented by this wrapper.",
                    ],
                },
            })

            result = pglToolResult(invocationID)
            details = {
                "inputs": {},
                "outputs": {},
                "childInvocationIDs": [],
                "reportedVersion": None,
                "workingDirectory": None,
                "sourceUnchanged": None,
            }
            executionError = None
            failureRecord = None

            try:
                # Hash before header inspection so metadata and estimation
                # are tied to an identified source, then check again afterward.
                sourceIdentity = self._fileIdentity(source)
                image = nib.load(str(source), mmap=True)

                if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
                    raise TypeError("Expected a single-file NIfTI image.")
                if len(image.shape) != 4 or image.shape[3] < 2:
                    raise ValueError("Motion estimation requires a 4D image with at least two volumes.")
                if referenceVolume >= image.shape[3]:
                    raise ValueError(f"referenceVolume is outside the supplied image's {image.shape[3]} volumes.")
                if image.get_data_dtype().kind not in "iuf":
                    raise ValueError("Motion estimation requires real-valued numerical image data.")

                volumeCount = int(image.shape[3])
                details["inputs"]["image"] = {
                    "localPath": str(source),
                    **sourceIdentity,
                    "shape": list(image.shape),
                    "referenceVolume": referenceVolume,
                }

                # No header normalization or assignment. AFNI-native frame
                # interpretation remains the responsibility of volreg().
                del image

                # Resolve and verify the same installation used for estimation.
                selectedDirectory, executables = self._motionExecutables()

                if cacheRoot is not None: cacheRoot.mkdir(parents=True, exist_ok=True)
                outputDirectory = Path(tempfile.mkdtemp(
                    prefix="pgl-volreg-",
                    dir=None if cacheRoot is None else str(cacheRoot),
                ))
                details["workingDirectory"] = str(outputDirectory)
                result.logDirectory = outputDirectory

                versionResult, versionText = self._verifyMotionVersion(executables["afni"], outputDirectory)
                details["childInvocationIDs"].append(versionResult.invocationID)
                details["reportedVersion"] = versionText
                details["executableDirectory"] = str(selectedDirectory)

                matrixPath = outputDirectory / "motion.aff12.1D"
                parameterPath = outputDirectory / "motion.1D"

                # Verbosity affects reporting, not the requested registration.
                arguments = ["-Fourier", "-verbose"]
                if twoPass: arguments.append("-twopass")
                arguments.extend([
                    "-base", f"{source}[{referenceVolume}]",
                    "-1Dfile", str(parameterPath),
                    "-1Dmatrix_save", str(matrixPath),
                    "-prefix", "NULL",
                    str(source),
                ])

                commandResult = self._runCommand(
                    str(executables["3dvolreg"]),
                    arguments=arguments,
                    cwd=outputDirectory,
                    timeout=timeout,
                    cacheDirectory=outputDirectory,
                    streamOutput=True,
                )
                details["childInvocationIDs"].append(commandResult.invocationID)
                result.returnCode = commandResult.returnCode
                result.stdoutPath = commandResult.stdoutPath
                result.stderrPath = commandResult.stderrPath

                # A successful process is not enough: require one finite row
                # per supplied volume and the declared AFNI output shapes.
                def validateOutput(path, columns):
                    if path.is_symlink() or not path.is_file():
                        raise ValueError(f"Expected a regular motion output: {path}")

                    values = np.loadtxt(path, comments="#", ndmin=2)
                    if values.shape != (volumeCount, columns) or not np.isfinite(values).all():
                        raise ValueError(
                            f"{path.name}: expected {volumeCount} finite rows with "
                            f"{columns} columns; found shape {values.shape}."
                        )

                    return {
                        "localPath": str(path),
                        **self._fileIdentity(path),
                        "rows": volumeCount,
                        "columns": columns,
                    }

                matrices = validateOutput(matrixPath, 12)
                parameters = validateOutput(parameterPath, 6)

                actualSourceIdentity = self._fileIdentity(source)
                details["sourceUnchanged"] = actualSourceIdentity == sourceIdentity
                if not details["sourceUnchanged"]:
                    raise ValueError("The source image changed during motion estimation.")

                # Publish declared outputs only after all validation succeeds.
                details["outputs"] = {
                    "matrices": {
                        **matrices,
                        "format": "AFNI aff12.1D",
                        "semantics": "Native 3dvolreg -1Dmatrix_save output; not converted.",
                    },
                    "motionParameters": {
                        **parameters,
                        "format": "AFNI 3dvolreg 1Dfile",
                        "columnsDescription": ["roll", "pitch", "yaw", "dS", "dL", "dP"],
                        "columnUnits": ["degree", "degree", "degree", "mm", "mm", "mm"],
                    },
                }
                result.status = "success"

            except BaseException as error:
                executionError = error
                result.status = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"

                if isinstance(error, pglToolExecutionError):
                    child = error.result
                    if child.invocationID not in details["childInvocationIDs"]:
                        details["childInvocationIDs"].append(child.invocationID)
                    result.returnCode = child.returnCode
                    result.stdoutPath = child.stdoutPath
                    result.stderrPath = child.stderrPath

                failureRecord = {
                    "errorType": type(error).__name__,
                    "message": str(error),
                }

            finally:
                # Child command records already appear in the recorder.
                # Expand them only for callers of this live tool result.
                children = set(details["childInvocationIDs"])
                childInvocations = [
                    record for record in recorder.exportInvocations()
                    if record["invocationID"] in children
                ]

                recorder.finishInvocation(
                    invocationID,
                    status=result.status,
                    result=details,
                    error=failureRecord,
                )
                if standalone: recorder.close()

                invocation = next(
                    record for record in recorder.exportInvocations()
                    if record["invocationID"] == invocationID
                )
                invocation["result"]["childInvocations"] = childInvocations
                result._provenance = {
                    "schemaVersion": 1,
                    "environment": recorder.exportEnvironment(),
                    "invocation": invocation,
                }

            if executionError is not None:
                if not isinstance(executionError, Exception): raise executionError

                location = f" Retained working files: {result.logDirectory}" if result.logDirectory is not None else ""
                raise pglToolExecutionError(
                    f"Motion estimation failed: {failureRecord['message']}{location}",
                    result,
                ) from executionError

            return result
        
    ################################################################
    # Estimate one fixed run-reference alignment
    ################################################################
    def alignRunReference(self, inputImage, referenceImage, *, inputVolume=0, referenceVolume=0, inputStageID=None, referenceStageID=None, physicalSpaceID=None, cacheDirectory=None, timeout=None):
        """Estimate one rigid mapping from a common reference to a run reference.

        inputImage/referenceImage:
            Explicit local NIfTI sources on matching acquisition grids.
            Acquisition-grid compatibility uses qform and spatial shape.
            This wrapper does not require qform and sform to agree.

        inputVolume/referenceVolume:
            Zero-based volume indices in the supplied files.
            A 3D image supports index zero only.

        Stage IDs:
            Explicit source-stage identities supplied by the owning action.
            Standalone calls default to content-based identities.

        physicalSpaceID:
            Shared coordinate reference established by the calling action.
            A standalone call uses the selected reference source as its anchor.

        Returns:
            pglToolResult with native matrix/motion-parameter outputs.
            provenance["invocation"]["result"]["alignment"] contains the
            native and voxel-coordinate reference-to-input sampling mappings.

        Runs 3dvolreg on one selected input volume with -prefix NULL.
        Does not resample images, choose scans, group runs, or register products.

        AFNI-native coordinate conversion remains delegated to
        pglMRITransforms using AFNI's queried geometry attributes.

        Freeform failures warn and return None.
        Inside an action, failures propagate internally to stop execution.
        KeyboardInterrupt/SystemExit propagate after recording.

        Initial support is the matching-grid, millimeter NIfTI case.
        Numerical grid agreement does not establish anatomical alignment.
        """
        import math
        import os
        import tempfile
        from contextlib import nullcontext
        from pathlib import Path

        import nibabel as nib
        import numpy as np

        from .pglMessages import pglMessages
        from .pglMRI import pglMRITransforms

        self.lastResult = None
        activeRecorder = getExecutionRecorder()
        recorder = activeRecorder
        standalone = recorder is None

        try:
            for name, index in (("inputVolume", inputVolume), ("referenceVolume", referenceVolume)):
                if type(index) is not int or index < 0:
                    raise ValueError(f"{name} must be a nonnegative integer.")

            if timeout is not None:
                if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                    raise ValueError("timeout must be positive and finite.")

            for name, value in (
                ("inputStageID", inputStageID),
                ("referenceStageID", referenceStageID),
                ("physicalSpaceID", physicalSpaceID),
            ):
                if value is not None and (
                    not isinstance(value, str) or not value.strip()
                    or any(character in value for character in ("\x00", "\n", "\r"))
                ):
                    raise ValueError(f"{name} must be a nonblank string or None.")

            def sourcePath(value):
                path = Path(value).expanduser().resolve()
                if not path.is_file() or not path.name.lower().endswith((".nii", ".nii.gz")):
                    raise ValueError("Alignment inputs must be existing local NIfTI files.")
                if any(character in str(path) for character in ("[", "]", "<", ">", "\x00", "\n", "\r")):
                    raise ValueError("An image path contains AFNI dataset-selector characters.")
                return path

            movingPath = sourcePath(inputImage)
            basePath = sourcePath(referenceImage)

            cacheRoot = None
            if cacheDirectory is not None:
                text = os.fspath(cacheDirectory)
                if (
                    not isinstance(text, str) or not text.strip()
                    or "://" in text or "::" in text
                    or any(character in text for character in ("\x00", "\n", "\r"))
                ):
                    raise ValueError("cacheDirectory must be an ordinary local path.")
                cacheRoot = Path(text).expanduser().resolve()

            if standalone: recorder = pglExecutionRecorder()

            with recorder.activate() if standalone else nullcontext():
                invocationID = recorder.beginInvocation({
                    "operation": "runReferenceAlignment",
                    "adapter": "pgl.AFNI.3dvolreg.crossRunSharedGrid.v1",
                    "inputPath": str(movingPath),
                    "referencePath": str(basePath),
                    "inputVolume": inputVolume,
                    "referenceVolume": referenceVolume,
                    "parameters": {
                        "twoPass": True,
                        "interpolation": "Fourier",
                        "writeCorrectedImage": False,
                    },
                    "timeoutSeconds": timeout,
                })
                previousIDs = {
                    record["invocationID"] for record in recorder.exportInvocations()
                }
                result = pglToolResult(invocationID)
                details = {"inputs": {}, "outputs": {}, "alignment": None}
                executionError = None
                failureRecord = None

                try:
                    def inspectSource(path, volume):
                        identity = self._fileIdentity(path)
                        image = nib.load(path)

                        if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
                            raise ValueError("Expected a single-file NIfTI image.")
                        if len(image.shape) not in (3, 4):
                            raise ValueError("Alignment sources must be 3D or 4D.")
                        count = image.shape[3] if len(image.shape) == 4 else 1
                        if volume >= count: raise ValueError(f"Reference volume is outside {path.name}.")
                        if image.header.get_xyzt_units()[0] != "mm":
                            raise ValueError("This adapter requires millimeter spatial units.")

                        qform, _ = image.get_qform(coded=True)
                        if qform is None: raise ValueError("Alignment requires a coded acquisition qform.")
                        qform = pglMRITransforms._matrix(qform, "acquisition qform")

                        shape = list(image.shape[:3])
                        corners = np.array([
                            [x, y, z, 1.0]
                            for x in (0, shape[0] - 1)
                            for y in (0, shape[1] - 1)
                            for z in (0, shape[2] - 1)
                        ]).T

                        # Compare acquisition prescriptions using qform.
                        # A separate sform mapping does not invalidate them.
                        spacing = np.asarray(image.header.get_zooms()[:3])
                        if not np.allclose(
                            spacing, np.linalg.norm(qform[:3, :3], axis=0),
                            rtol=0, atol=0.001,
                        ):
                            raise ValueError("Header voxel sizes disagree with qform.")

                        return identity, shape, qform, corners

                    movingIdentity, movingShape, movingAffine, movingCorners = inspectSource(movingPath, inputVolume)
                    baseIdentity, baseShape, baseAffine, baseCorners = inspectSource(basePath, referenceVolume)

                    gridError = float(np.linalg.norm(
                        ((movingAffine - baseAffine) @ baseCorners)[:3], axis=0,
                    ).max())
                    if movingShape != baseShape or gridError > 0.001:
                        raise ValueError(
                            "Cross-run estimation currently requires matching acquisition grids. "
                            "The action must group compatible runs before invoking this adapter."
                        )

                    movingStage = inputStageID or f"image:{movingIdentity['sha256']}"
                    baseStage = referenceStageID or f"image:{baseIdentity['sha256']}"
                    spaceID = physicalSpaceID or f"alignmentReference:{baseStage}"

                    details["inputs"] = {
                        "moving": {
                            "localPath": str(movingPath),
                            "sourceStageID": movingStage,
                            "volumeIndex": inputVolume,
                            **movingIdentity,
                        },
                        "reference": {
                            "localPath": str(basePath),
                            "sourceStageID": baseStage,
                            "volumeIndex": referenceVolume,
                            **baseIdentity,
                        },
                    }
                    details["gridComparisonErrorMM"] = gridError

                    _, executables = self._motionExecutables()

                    if cacheRoot is not None: cacheRoot.mkdir(parents=True, exist_ok=True)
                    outputDirectory = Path(tempfile.mkdtemp(
                        prefix="pgl-run-alignment-",
                        dir=None if cacheRoot is None else str(cacheRoot),
                    ))
                    result.logDirectory = outputDirectory
                    details["workingDirectory"] = str(outputDirectory)

                    _, version = self._verifyMotionVersion(executables["afni"], outputDirectory)
                    details["reportedVersion"] = version

                    def readAttributes(path):
                        attributes = {}
                        for name, count in (
                            ("ORIENT_SPECIFIC", 3), ("DELTA", 3),
                            ("ORIGIN", 3), ("IJK_TO_DICOM_REAL", 12),
                        ):
                            query = self._runCommand(
                                executables["3dAttribute"],
                                arguments=[name, str(path)],
                                timeout=15,
                                cacheDirectory=outputDirectory,
                            )
                            text = query.stdoutPath.read_text(encoding="utf-8", errors="replace")
                            values = np.array([float(value) for value in text.split()])
                            if values.shape != (count,) or not np.isfinite(values).all():
                                raise ValueError(f"Invalid AFNI attribute {name}.")
                            attributes[name] = values.tolist()
                        return attributes

                    # Reuse the tested frame construction through an identity
                    # mapping. These temporary identity transforms are not
                    # registration estimates or published products.
                    def makeFrames(path, shape, affine, stageID):
                        attributes = readAttributes(path)
                        identityRow = np.eye(4)[:3].reshape(1, 12)
                        interpreted = pglMRITransforms.interpretAFNIVolreg(
                            identityRow,
                            attributes=attributes,
                            geometryID=stageID,
                            physicalSpaceID=spaceID,
                            spatialShape=shape,
                            voxelToPhysicalMM=affine,
                            volumeIndices=[0],
                            referenceVolumeIndex=0,
                            afniVersion=version,
                        )
                        return {
                            "attributes": attributes,
                            "native": interpreted["nativeFrame"],
                            "voxel": interpreted["voxelFrame"],
                        }

                    movingFrames = makeFrames(movingPath, movingShape, movingAffine, movingStage)
                    baseFrames = makeFrames(basePath, baseShape, baseAffine, baseStage)

                    matrixPath = outputDirectory / "run-alignment.aff12.1D"
                    parameterPath = outputDirectory / "run-alignment.1D"

                    command = self._runCommand(
                        executables["3dvolreg"],
                        arguments=[
                            "-Fourier", "-twopass",
                            "-base", f"{basePath}[{referenceVolume}]",
                            "-1Dfile", str(parameterPath),
                            "-1Dmatrix_save", str(matrixPath),
                            "-prefix", "NULL",
                            f"{movingPath}[{inputVolume}]",
                        ],
                        cwd=outputDirectory,
                        timeout=timeout,
                        cacheDirectory=outputDirectory,
                    )
                    result.returnCode = command.returnCode
                    result.stdoutPath = command.stdoutPath
                    result.stderrPath = command.stderrPath

                    def readOutput(path, columns):
                        if path.is_symlink() or not path.is_file():
                            raise ValueError(f"Expected regular output file: {path}")
                        values = np.loadtxt(path, comments="#", ndmin=2)
                        if values.shape != (1, columns) or not np.isfinite(values).all():
                            raise ValueError(f"{path.name} must contain one finite row of {columns} values.")
                        return values, {
                            "localPath": str(path),
                            **self._fileIdentity(path),
                            "rows": 1,
                            "columns": columns,
                        }

                    rows, matrixOutput = readOutput(matrixPath, 12)
                    _, parameterOutput = readOutput(parameterPath, 6)
                    matrix = np.eye(4)
                    matrix[:3] = rows.reshape(3, 4)
                    linear = matrix[:3, :3]

                    if (
                        not np.allclose(linear.T @ linear, np.eye(3), rtol=0, atol=0.0001)
                        or abs(np.linalg.det(linear) - 1) > 0.0001
                    ):
                        raise ValueError("Cross-run output is not a rigid transformation.")

                    # Preserve the explicit conversion from AFNI-native
                    # reference-to-input coordinates to voxel sampling maps.
                    native = pglMRITransforms.makeTransform(
                        matrix,
                        domainFrame=baseFrames["native"],
                        codomainFrame=movingFrames["native"],
                        purpose="sampling",
                        interpretationStatus="validated",
                        adapter="pgl.AFNI.3dvolreg.crossRunSharedGrid.v1",
                    )
                    voxel = pglMRITransforms.convert(
                        native,
                        domainFrame=baseFrames["voxel"],
                        codomainFrame=movingFrames["voxel"],
                    )

                    for path, identity in ((movingPath, movingIdentity), (basePath, baseIdentity)):
                        if self._fileIdentity(path) != identity:
                            raise ValueError("An alignment source changed during execution.")

                    details["outputs"] = {
                        "matrices": {**matrixOutput, "format": "AFNI aff12.1D"},
                        "motionParameters": {**parameterOutput, "format": "AFNI 3dvolreg 1Dfile"},
                    }
                    details["alignment"] = {
                        "schemaVersion": 1,
                        "kind": "AFNIRunReferenceAlignment",
                        "adapter": "pgl.AFNI.3dvolreg.crossRunSharedGrid.v1",
                        "afniVersion": version,
                        "inputStageID": movingStage,
                        "referenceStageID": baseStage,
                        "inputVolume": inputVolume,
                        "referenceVolume": referenceVolume,
                        "inputAttributes": movingFrames["attributes"],
                        "referenceAttributes": baseFrames["attributes"],
                        "nativeTransform": native,
                        "voxelTransform": voxel,
                        "validationScope": (
                            "Matching acquisition grids. The existing adapter records "
                            "synthetic cross-run rotation/translation and composition "
                            "tests with AFNI 26.3.11 on macOS ARM. Those tests do not "
                            "establish coverage of differing qform/sform mappings. "
                            "Registration quality must be evaluated separately."
                        ),
                        "description": (
                            "One fixed alignment between run reference images. "
                            "For a voxel location in the common reference, the "
                            "converted matrix gives the sampling location in "
                            "this run's reference image. No images were corrected "
                            "or moved by generating this estimate."
                        ),
                    }
                    result.status = "success"

                except BaseException as error:
                    executionError = error
                    result.status = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
                    failureRecord = {"errorType": type(error).__name__, "message": str(error)}
                    if isinstance(error, pglToolExecutionError):
                        child = error.result
                        result.returnCode = child.returnCode
                        result.stderrPath = child.stderrPath
                        result.stdoutPath = child.stdoutPath
                        if result.logDirectory is None: result.logDirectory = child.logDirectory

                finally:
                    self._finishMotionInvocation(recorder, result, details, previousIDs, standalone, "alignment", failureRecord)
                    self.lastResult = result

                if executionError is not None:
                    if not isinstance(executionError, Exception): raise executionError
                    raise pglToolExecutionError(
                        f"Run-reference alignment failed: {failureRecord['message']}",
                        result,
                    ) from executionError

                return result

        except Exception as error:
            if isinstance(error, pglToolExecutionError): self.lastResult = error.result
            if activeRecorder is not None and activeRecorder.actionID is not None:
                raise
            pglMessages.warning(f"AFNI run-reference alignment stopped: {type(error).__name__}: {error}")
            return None
        
    ################################################################
    # Compute a brain mask from one 3D image
    ################################################################
    def brainMask(self, inputImage, *, method="automask", dilate=1, cacheDirectory=None, timeout=None):
        """Compute a binary brain mask on the grid of a 3D NIfTI image.

        method:
            "automask" (default): 3dAutomask, suited to mean EPI images.
                Keeps the scalp on a T1 image, which gives a generous mask.
            "skullstrip": 3dSkullStrip, then 3dmask_tool to binarize.
                Brain only, but slower. For an MP2RAGE, use the INV2 image.

        dilate:
            Number of voxels to grow the mask by. 0 leaves it unchanged.

        The output mask has the input's voxel grid. Callers keep using the
        input's own geometry; the output header is not reinterpreted.

        Returns pglToolResult with outputs["mask"] under
        provenance["invocation"]["result"]. Freeform failures warn and return
        None. Within an action, failures propagate so the action stops.
        """
        import math
        import os
        import tempfile
        from contextlib import nullcontext
        from pathlib import Path

        import nibabel as nib
        import numpy as np

        from .pglMessages import pglMessages

        self.lastResult = None
        activeRecorder = getExecutionRecorder()

        try:
            if method not in ("automask", "skullstrip"):
                raise ValueError("method must be 'automask' or 'skullstrip'.")
            if type(dilate) is not int or dilate < 0:
                raise ValueError("dilate must be a nonnegative integer.")
            if timeout is not None and (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0):
                raise ValueError("timeout must be positive and finite, or None.")

            source = Path(inputImage).expanduser().resolve()
            if not source.is_file() or not source.name.lower().endswith((".nii", ".nii.gz")):
                raise ValueError("inputImage must be an existing local .nii or .nii.gz file.")
            # AFNI interprets selectors in dataset arguments.
            if any(character in str(source) for character in ("[", "]", "<", ">", "\x00", "\n", "\r")):
                raise ValueError("The image path contains characters ambiguous in an AFNI dataset argument.")

            cacheRoot = None
            if cacheDirectory is not None:
                cacheText = os.fspath(cacheDirectory)
                if not isinstance(cacheText, str) or not cacheText.strip() or "://" in cacheText or any(character in cacheText for character in ("\x00", "\n", "\r")):
                    raise ValueError("cacheDirectory must be an ordinary local path.")
                cacheRoot = Path(cacheText).expanduser().resolve()

            recorder = activeRecorder
            standalone = recorder is None
            if standalone: recorder = pglExecutionRecorder()
            context = recorder.activate() if standalone else nullcontext()

            with context:
                invocationID = recorder.beginInvocation({
                    "adapter": f"{type(self).__module__}.{type(self).__qualname__}",
                    "operation": "brainMask",
                    "parameters": {"method": method, "dilate": dilate},
                    "inputPath": str(source),
                    "timeoutSeconds": timeout,
                })
                result = pglToolResult(invocationID)
                details = {"inputs": {}, "outputs": {}, "childInvocationIDs": [], "reportedVersion": None, "workingDirectory": None}
                executionError = None
                failureRecord = None

                try:
                    sourceIdentity = self._fileIdentity(source)
                    image = nib.load(str(source), mmap=True)
                    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)) or len(image.shape) != 3:
                        raise ValueError("A brain mask requires a single 3D NIfTI image.")
                    shape = tuple(int(size) for size in image.shape)
                    details["inputs"]["image"] = {"localPath": str(source), **sourceIdentity, "shape": list(shape)}
                    del image

                    names = ["afni", "3dAutomask"] if method == "automask" else ["afni", "3dSkullStrip", "3dmask_tool"]
                    selectedDirectory, executables = self._motionExecutables(tuple(names))

                    if cacheRoot is not None: cacheRoot.mkdir(parents=True, exist_ok=True)
                    outputDirectory = Path(tempfile.mkdtemp(prefix="pgl-brainmask-", dir=None if cacheRoot is None else str(cacheRoot)))
                    details["workingDirectory"] = str(outputDirectory)
                    result.logDirectory = outputDirectory

                    versionResult, versionText = self._verifyMotionVersion(executables["afni"], outputDirectory)
                    details["childInvocationIDs"].append(versionResult.invocationID)
                    details["reportedVersion"] = versionText
                    details["executableDirectory"] = str(selectedDirectory)

                    maskPath = outputDirectory / "mask.nii.gz"
                    steps = []
                    if method == "automask":
                        arguments = ["-prefix", str(maskPath)]
                        if dilate: arguments += ["-dilate", str(dilate)]
                        steps.append(("3dAutomask", arguments + [str(source)]))
                    else:
                        strippedPath = outputDirectory / "skullStripped.nii.gz"
                        steps.append(("3dSkullStrip", ["-input", str(source), "-prefix", str(strippedPath)]))
                        arguments = ["-input", str(strippedPath), "-prefix", str(maskPath)]
                        if dilate: arguments += ["-dilate_inputs", str(dilate)]
                        steps.append(("3dmask_tool", arguments))

                    for name, arguments in steps:
                        commandResult = self._runCommand(str(executables[name]), arguments=arguments, cwd=outputDirectory, timeout=timeout, cacheDirectory=outputDirectory, streamOutput=True)
                        details["childInvocationIDs"].append(commandResult.invocationID)
                        result.returnCode = commandResult.returnCode
                        result.stdoutPath = commandResult.stdoutPath
                        result.stderrPath = commandResult.stderrPath

                    # A successful process is not enough: require a mask on the input grid.
                    if maskPath.is_symlink() or not maskPath.is_file():
                        raise ValueError("AFNI did not write the expected mask image.")
                    values = np.asanyarray(nib.load(str(maskPath)).dataobj)
                    if values.ndim == 4 and values.shape[3] == 1: values = values[..., 0]
                    if tuple(values.shape) != shape or not np.isfinite(values).all():
                        raise ValueError(f"The AFNI mask has shape {values.shape}; expected the input grid {shape}.")
                    voxelCount = int(np.count_nonzero(values))
                    if voxelCount == 0: raise ValueError("The AFNI mask is empty. Check the input image.")

                    if self._fileIdentity(source) != sourceIdentity:
                        raise ValueError("The source image changed during mask estimation.")
                    details["outputs"] = {"mask": {"localPath": str(maskPath), **self._fileIdentity(maskPath), "shape": list(shape), "voxelCount": voxelCount}}
                    result.status = "success"

                except BaseException as error:
                    executionError = error
                    result.status = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
                    if isinstance(error, pglToolExecutionError):
                        child = error.result
                        if child.invocationID not in details["childInvocationIDs"]: details["childInvocationIDs"].append(child.invocationID)
                        result.returnCode = child.returnCode
                        result.stdoutPath = child.stdoutPath
                        result.stderrPath = child.stderrPath
                    failureRecord = {"errorType": type(error).__name__, "message": str(error)}

                finally:
                    children = set(details["childInvocationIDs"])
                    childInvocations = [record for record in recorder.exportInvocations() if record["invocationID"] in children]
                    recorder.finishInvocation(invocationID, status=result.status, result=details, error=failureRecord)
                    if standalone: recorder.close()
                    invocation = next(record for record in recorder.exportInvocations() if record["invocationID"] == invocationID)
                    invocation["result"]["childInvocations"] = childInvocations
                    result._provenance = {"schemaVersion": 1, "environment": recorder.exportEnvironment(), "invocation": invocation}
                    self.lastResult = result

                if executionError is not None:
                    if not isinstance(executionError, Exception): raise executionError
                    location = f" Retained working files: {result.logDirectory}" if result.logDirectory is not None else ""
                    raise pglToolExecutionError(f"Brain mask estimation failed: {failureRecord['message']}{location}", result) from executionError

                return result

        except Exception as error:
            if isinstance(error, pglToolExecutionError): self.lastResult = error.result
            if activeRecorder is not None and activeRecorder.actionID is not None:
                raise
            pglMessages.warning(f"AFNI brain mask stopped: {type(error).__name__}: {error}")
            return None

    ################################################################
    # Register an anatomy to a reference anatomy (rigid, 3dAllineate)
    ################################################################
    def alignToAnatomy(self, sourceImage, baseImage, *, cost="lpa", cacheDirectory=None, timeout=None):
        """Find the rigid alignment of a 3D image to a reference anatomy with AFNI 3dAllineate.

        sourceImage:
            The image to align, a 3D NIfTI whose header places it in its
            scanner space (e.g. a session's alignment scan).
        baseImage:
            The reference, a 3D NIfTI in its own scanner space (e.g. a
            FreeSurfer brainmask.mgz written as NIfTI). Its voxels outside
            the brain may be zero: the fit is weighted by the base's
            intensities (-autoweight), and the source's background is left
            out (-source_automask).
        cost:
            The 3dAllineate cost function: "lpa" (default; local Pearson
            correlation, absolute, for anatomies with different contrast,
            such as an MP2RAGE INV2 and a T1), "nmi" (normalized mutual
            information), "lpc", "ls" (least squares, same contrast) or "mi".

        Six parameters (shift and rotate), with 3dAllineate's coarse-then-fine
        search (-twopass). No image is resampled; only the matrix is kept.

        The result, under outputs["alignment"] of
        provenance["invocation"]["result"], holds source2base: the 4×4
        transform (millimeters, RAS) from the source's world coordinates to
        the base's, so the source's aligned sform is source2base · its qform. AFNI aligns
        an oblique image on its cardinal grid (IJK_TO_DICOM: the voxel axes
        turned onto the scanner axes), not where its header places it
        (IJK_TO_DICOM_REAL), and saves the matrix from base to source in
        DICOM (LPS) order. Both grids of each image are read with 3dAttribute,
        and the matrix converted to real coordinates and RAS:
        source2base = inv(F · Rs·inv(Cs) · M · Cb·inv(Rb) · F), with C the
        cardinal and R the real grid of the source (s) and base (b),
        M the saved matrix and F = diag(-1, -1, 1, 1).

        Returns pglToolResult. Freeform failures warn and return None. Within
        an action, failures propagate so the action stops.
        """
        import math
        import os
        import tempfile
        from contextlib import nullcontext
        from pathlib import Path

        import nibabel as nib
        import numpy as np

        from .pglMessages import pglMessages

        self.lastResult = None
        activeRecorder = getExecutionRecorder()

        try:
            if cost not in ("lpa", "nmi", "lpc", "ls", "mi"):
                raise ValueError("cost must be 'lpa', 'nmi', 'lpc', 'ls' or 'mi'.")
            if timeout is not None and (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0):
                raise ValueError("timeout must be positive and finite, or None.")

            images = {}
            for role, value in (("source", sourceImage), ("base", baseImage)):
                path = Path(value).expanduser().resolve()
                if not path.is_file() or not path.name.lower().endswith((".nii", ".nii.gz")):
                    raise ValueError(f"{role}Image must be an existing local .nii or .nii.gz file.")
                # AFNI interprets selectors in dataset arguments.
                if any(character in str(path) for character in ("[", "]", "<", ">", "\x00", "\n", "\r")):
                    raise ValueError(f"The {role} image path contains characters ambiguous in an AFNI dataset argument.")
                images[role] = path

            cacheRoot = None
            if cacheDirectory is not None:
                cacheText = os.fspath(cacheDirectory)
                if not isinstance(cacheText, str) or not cacheText.strip() or "://" in cacheText or any(character in cacheText for character in ("\x00", "\n", "\r")):
                    raise ValueError("cacheDirectory must be an ordinary local path.")
                cacheRoot = Path(cacheText).expanduser().resolve()

            recorder = activeRecorder
            standalone = recorder is None
            if standalone: recorder = pglExecutionRecorder()
            context = recorder.activate() if standalone else nullcontext()

            with context:
                invocationID = recorder.beginInvocation({
                    "adapter": f"{type(self).__module__}.{type(self).__qualname__}",
                    "operation": "alignToAnatomy",
                    "parameters": {"cost": cost, "warp": "shift_rotate"},
                    "sourcePath": str(images["source"]),
                    "basePath": str(images["base"]),
                    "timeoutSeconds": timeout,
                })
                result = pglToolResult(invocationID)
                details = {"inputs": {}, "outputs": {}, "childInvocationIDs": [], "reportedVersion": None, "workingDirectory": None}
                executionError = None
                failureRecord = None

                try:
                    identities = {}
                    for role, path in images.items():
                        identities[role] = self._fileIdentity(path)
                        image = nib.load(str(path), mmap=True)
                        if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)) or len(image.shape) != 3:
                            raise ValueError(f"The {role} image must be a single 3D NIfTI image.")
                        details["inputs"][role] = {"localPath": str(path), **identities[role], "shape": [int(size) for size in image.shape]}
                        del image

                    selectedDirectory, executables = self._motionExecutables(("afni", "3dAllineate", "3dAttribute"))
                    if cacheRoot is not None: cacheRoot.mkdir(parents=True, exist_ok=True)
                    outputDirectory = Path(tempfile.mkdtemp(prefix="pgl-align-anatomy-", dir=None if cacheRoot is None else str(cacheRoot)))
                    details["workingDirectory"] = str(outputDirectory)
                    result.logDirectory = outputDirectory

                    versionResult, versionText = self._verifyMotionVersion(executables["afni"], outputDirectory)
                    details["childInvocationIDs"].append(versionResult.invocationID)
                    details["reportedVersion"] = versionText
                    details["executableDirectory"] = str(selectedDirectory)

                    matrixPath = outputDirectory / "alignment.aff12.1D"
                    arguments = ["-base", str(images["base"]), "-source", str(images["source"]), "-prefix", "NULL", "-1Dmatrix_save", str(matrixPath),
                                 "-warp", "shift_rotate", "-cost", cost, "-twopass", "-autoweight", "-source_automask"]
                    commandResult = self._runCommand(str(executables["3dAllineate"]), arguments=arguments, cwd=outputDirectory, timeout=timeout, cacheDirectory=outputDirectory, streamOutput=True)
                    details["childInvocationIDs"].append(commandResult.invocationID)
                    result.returnCode = commandResult.returnCode
                    result.stdoutPath = commandResult.stdoutPath
                    result.stderrPath = commandResult.stderrPath

                    # A successful process is not enough: require one rigid matrix.
                    if matrixPath.is_symlink() or not matrixPath.is_file():
                        raise ValueError("3dAllineate did not write the expected matrix.")
                    rows = np.loadtxt(matrixPath, comments="#", ndmin=2)
                    if rows.shape != (1, 12) or not np.isfinite(rows).all():
                        raise ValueError("The 3dAllineate matrix file must hold one finite row of 12 values.")
                    native = np.eye(4)
                    native[:3] = rows.reshape(3, 4)

                    # Each image's cardinal grid (the one 3dAllineate aligned) and real grid (its header's), voxels to DICOM mm.
                    def grid(path, name):
                        query = self._runCommand(str(executables["3dAttribute"]), arguments=[name, str(path)], timeout=30, cacheDirectory=outputDirectory)
                        details["childInvocationIDs"].append(query.invocationID)
                        values = np.array([float(value) for value in query.stdoutPath.read_text(encoding="utf-8", errors="replace").split()])
                        if values.shape != (12,) or not np.isfinite(values).all(): raise ValueError(f"AFNI's {name} of {path.name} is not 12 finite values.")
                        matrix = np.eye(4)
                        matrix[:3] = values.reshape(3, 4)
                        return matrix
                    grids = {role: {"cardinal": grid(path, "IJK_TO_DICOM"), "real": grid(path, "IJK_TO_DICOM_REAL")} for role, path in images.items()}
                    # base2source on the real grids, in DICOM (LPS) order; then source2base in RAS
                    base2source = grids["source"]["real"] @ np.linalg.inv(grids["source"]["cardinal"]) @ native @ grids["base"]["cardinal"] @ np.linalg.inv(grids["base"]["real"])
                    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
                    source2base = np.linalg.inv(flip @ base2source @ flip)
                    rotation = source2base[:3, :3]
                    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or abs(np.linalg.det(rotation) - 1) > 1e-4:
                        raise ValueError("3dAllineate returned a matrix that is not a rigid transformation.")

                    for role, path in images.items():
                        if self._fileIdentity(path) != identities[role]:
                            raise ValueError(f"The {role} image changed during the alignment.")
                    details["outputs"] = {
                        "aff12": {"localPath": str(matrixPath), **self._fileIdentity(matrixPath), "format": "AFNI aff12.1D (base to source, DICOM order)"},
                        "alignment": {
                            "source2base": source2base.tolist(),
                            "afniBase2source": native.tolist(),
                            "grids": {role: {name: matrix.tolist() for name, matrix in value.items()} for role, value in grids.items()},
                            "convention": "source2base maps source world (RAS, mm) to base world: inv(F · Rs·inv(Cs) · M · Cb·inv(Rb) · F), M the saved 3dAllineate matrix (base to source, cardinal grids, DICOM order), "
                                          "C and R each image's cardinal (IJK_TO_DICOM) and real (IJK_TO_DICOM_REAL) grid, F = diag(-1, -1, 1, 1).",
                            "cost": cost,
                        },
                    }
                    result.status = "success"

                except BaseException as error:
                    executionError = error
                    result.status = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
                    if isinstance(error, pglToolExecutionError):
                        child = error.result
                        if child.invocationID not in details["childInvocationIDs"]: details["childInvocationIDs"].append(child.invocationID)
                        result.returnCode = child.returnCode
                        result.stdoutPath = child.stdoutPath
                        result.stderrPath = child.stderrPath
                    failureRecord = {"errorType": type(error).__name__, "message": str(error)}

                finally:
                    children = set(details["childInvocationIDs"])
                    childInvocations = [record for record in recorder.exportInvocations() if record["invocationID"] in children]
                    recorder.finishInvocation(invocationID, status=result.status, result=details, error=failureRecord)
                    if standalone: recorder.close()
                    invocation = next(record for record in recorder.exportInvocations() if record["invocationID"] == invocationID)
                    invocation["result"]["childInvocations"] = childInvocations
                    result._provenance = {"schemaVersion": 1, "environment": recorder.exportEnvironment(), "invocation": invocation}
                    self.lastResult = result

                if executionError is not None:
                    if not isinstance(executionError, Exception): raise executionError
                    location = f" Retained working files: {result.logDirectory}" if result.logDirectory is not None else ""
                    raise pglToolExecutionError(f"Alignment to the anatomy failed: {failureRecord['message']}{location}", result) from executionError

                return result

        except Exception as error:
            if isinstance(error, pglToolExecutionError): self.lastResult = error.result
            if activeRecorder is not None and activeRecorder.actionID is not None:
                raise
            pglMessages.warning(f"AFNI alignment to the anatomy stopped: {type(error).__name__}: {error}")
            return None

    ################################################################
    # Display an acquisition in an external viewer
    ################################################################
    def viewer(self, scanNum=0, *, backend="afni", afniDirectory=None, matlabExecutable=None, mlrDirectory=None, cacheDirectory=None):
        """Open a selected original acquisition in AFNI or MATLAB mlrVol.

        scanNum:
            Zero-based index in this MRI collection's scans.

        backend:
            "afni" (default) or "mlrVol", case-insensitive.

        afniDirectory:
            Optional AFNI executable directory.

        matlabExecutable:
            Optional full path to MATLAB's bin/matlab executable.

        mlrDirectory:
            Optional directory containing mlrVol.m.
            Other mrTools dependencies must be available through MATLAB setup.

        cacheDirectory:
            Optional cache override for acquisition retrieval and viewer files.

        Returns a launcher process, or None after a warning on failure.

        Does not access scan.data or implicitly select corrected-image products.
        mlrVol receives an independent copy because it supports editing/saving.
        Each MATLAB call starts a new desktop; existing sessions are not reused.
        """
        from pathlib import Path

        from .pglExternalTools import pglAFNI, pglMATLAB
        from .pglMessages import pglMessages

        try:
            if not isinstance(backend, str) or backend.lower() not in ("afni", "mlrvol"):
                raise ValueError("backend must be 'afni' or 'mlrVol'.")
            backendName = backend.lower()

            scans = list(self.scans)
            if not scans: raise ValueError("No MRI scans are attached.")
            if type(scanNum) is not int or not 0 <= scanNum < len(scans):
                raise ValueError(f"scanNum must be a zero-based integer between 0 and {len(scans) - 1}.")

            scan = scans[scanNum]

            # Prefer acquisition backing. Do not accidentally display an edited
            # working array in place of the original acquisition.
            if scan._backing is not None:
                cache = scan._cacheDirectory if cacheDirectory is None else cacheDirectory
                if cache is None or not str(cache).strip():
                    raise ValueError("A local cache directory is required to retrieve this acquisition.")

                source = Path(scan._backing.materialize(cache))

            elif scan.localPath:
                source = Path(scan.localPath).expanduser().absolute()

            else:
                raise ValueError(f"MRI scan {scanNum} has no acquisition source.")

            if not source.is_file():
                raise FileNotFoundError(f"MRI scan {scanNum}'s acquisition file is unavailable: {source}")

            scanName = scan.name.replace("\n", " ").replace("\r", " ")
            pglMessages.message(f"Opening MRI scan {scanNum} in {backend}: {scanName}")

            if backendName == "afni":
                afni = pglAFNI(directory=afniDirectory)
                return afni.viewer(source, cacheDirectory=cacheDirectory)

            return pglMATLAB.viewer(
                source,
                matlabExecutable=matlabExecutable,
                mlrDirectory=mlrDirectory,
                cacheDirectory=cacheDirectory,
            )

        except Exception as error:
            pglMessages.warning(f"MRI viewer could not be opened: {type(error).__name__}: {error}")
            return None
        
    @classmethod
    def _validateConfiguration(cls, *, configuration=None, timeout=10.0, cacheDirectory=None):
        """Adapt the existing AFNI availability check to the shared report.

        Preserves managed-installation checks, version probes, diagnostic logs,
        and failure handling. Does not install software or advance setup.

        A temporary adapter instance is used; existing scientific adapters are
        not reconfigured. Probe provenance remains available in report details.

        The existing AFNI checker may print diagnostics. Its output is not
        suppressed or redirected merely to make the summary table quieter.
        """
        import math
        from pathlib import Path

        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite.")

        configuration = cls.getConfiguration() if configuration is None else _copyProvenance(configuration)
        settings = cls._settingsFromValues(configuration)
        directory = settings.directory
        selectedDirectory = str(Path(directory).expanduser().absolute()) if directory.strip() else None

        probe = cls(directory=selectedDirectory)

        # A supplied configuration may intentionally request automatic discovery
        # even when the machine's default file contains another directory.
        # Override only this new probe instance, never saved settings.
        probe.directory = selectedDirectory
        probe.configurationSource = "saved" if selectedDirectory is not None else "automatic"

        available = bool(probe.checkAvailable(
            timeout=timeout,
            cacheDirectory=cacheDirectory,
        ))
        details = _copyProvenance(probe.lastAvailability or {})

        error = details.get("error")
        if isinstance(error, dict):
            diagnostic = error.get("message")
        elif error is None:
            diagnostic = None
        else:
            diagnostic = str(error)

        installationStatus = details.get("installationStatus")
        if available:
            status = "Available"
        elif installationStatus is not None and installationStatus != "verified":
            status = "Setup incomplete"
        else:
            status = "Unavailable"

        # Prefer the resolved directory reported by the actual probe.
        # A requested/configured path is not proof of resolution.
        location = details.get("executableDirectory")

        return {
            "toolName": cls.toolName,
            "label": cls.toolLabel or cls.toolName,
            "status": status,
            "available": available,
            "version": details.get("reportedVersion"),
            "location": location,
            "diagnostic": diagnostic,
            "details": details,
        }
    
################################################################
# AFNI installation state and administrator-stage launcher
################################################################

def _getAFNIInstallationPlatform():
    """Select the reviewed native macOS installation recipe.

    Supports macOS 12+ on native Intel x86_64 or Apple Silicon arm64.
    Rejects Rosetta execution rather than selecting an Intel installation
    from a translated Python process.

    Uses the official Homebrew prefix for the selected recipe. Does not
    select an unrelated Homebrew installation from PATH.

    Runs a read-only sysctl probe. Does not install or change settings.
    """
    import platform
    import subprocess

    system = platform.system()
    machine = platform.machine().lower()
    version = platform.mac_ver()[0]

    if system != "Darwin":
        raise ValueError(
            "Automated AFNI installation supports macOS only. "
            "For Windows, use AFNI's WSL/Linux installation instructions."
        )
    if machine not in ("arm64", "x86_64"):
        raise ValueError(f"Unsupported macOS architecture: {machine!r}.")

    try:
        majorVersion = int(version.split(".", 1)[0])
    except (AttributeError, ValueError):
        raise ValueError("Could not establish the macOS version.") from None
    if majorVersion < 12:
        raise ValueError("This installation procedure requires macOS 12 or newer.")

    # -i ignores an absent key: native Intel systems may not expose it.
    # A nonzero exit or unexpected output is not treated as native execution.
    probe = subprocess.run(
        ["/usr/sbin/sysctl", "-in", "sysctl.proc_translated"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    translated = probe.stdout.strip()
    if probe.returncode != 0 or translated not in ("", "0", "1"):
        raise RuntimeError("Could not establish whether Python is running under Rosetta.")
    if translated == "1":
        raise ValueError(
            "AFNI installation from a Rosetta-translated Python process is "
            "not supported. Restart with a native Apple Silicon Python "
            "environment before installing."
        )

    intel = machine == "x86_64"
    scriptArchitecture = "intel" if intel else "ARM"
    brewPrefix = "/usr/local" if intel else "/opt/homebrew"

    return {
        "system": system,
        "machine": machine,
        "version": version,
        "label": "Intel x86_64" if intel else "Apple Silicon",
        "brewPrefix": brewPrefix,
        "brewExecutable": brewPrefix + "/bin/brew",
        "package": "macos_12_x86_64" if intel else "macos_13_ARM",
        "adminScripts": [
            f"OS_notes.macos_12_{scriptArchitecture}_a_admin_pt1.zsh",
            f"OS_notes.macos_12_{scriptArchitecture}_a_admin_pt2.zsh",
        ],
        "userWrapper": f"OS_notes.macos_12_{scriptArchitecture}_b_user.tcsh",
    }


class pglAFNIInstallation:
    """Coordinate the supported macOS ARM administrator installation stage.

    Persistent records live under installPath/install.

    This initial coordinator:
        Reviews and launches the two official administrator scripts.
        Preserves the exact downloaded script bytes and their identities.
        Records progress and the boot identifier.
        Provides explicit instructions for rebooting and resuming.

    It does not:
        Run the user installation stage yet.
        Collect administrator passwords.
        Reboot the computer.
        Treat script completion as verified dependency installation.
        Automatically retry an interrupted or failed installation.

    State files are local installation bookkeeping, not scientific provenance.
    The installation directory must be trusted and user-owned.
    """

    scriptNames = (
        "OS_notes.macos_12_ARM_a_admin_pt1.zsh",
        "OS_notes.macos_12_ARM_a_admin_pt2.zsh",
    )
    sourceRoot = "https://raw.githubusercontent.com/afni/afni/master/src/other_builds"

    def __init__(self, installPath="~/proj/afni"):
        import os
        from pathlib import Path

        value = os.fspath(installPath)
        if (
            not isinstance(value, str)
            or not value.strip()
            or "://" in value
            or "::" in value
            or any(character in value for character in ("\x00", "\n", "\r"))
        ):
            raise ValueError("installPath must be an ordinary nonblank local path.")

        self.root = Path(value).expanduser().resolve()
        if self.root in (Path(self.root.anchor), Path.home().resolve()):
            raise ValueError("Use a dedicated installation directory.")

        self.directory = self.root / "install"
        self.statePath = self.directory / "state.json"

        for path in (self.root, self.directory):
            if path.is_symlink(): raise ValueError(f"Installation directory must not be a symlink: {path}")
            if path.exists() and not path.is_dir(): raise ValueError(f"Installation path is not a directory: {path}")

    ################################################################
    # Identify the current boot without changing system state
    ################################################################
    @staticmethod
    def getBootID():
        """Return macOS's boot-session UUID, or None when unavailable."""
        import platform
        import subprocess

        if platform.system() != "Darwin": return None

        try:
            result = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            value = result.stdout.strip()
            if result.returncode != 0 or not value: return None

            from uuid import UUID
            return str(UUID(value))

        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None

    ################################################################
    # Read existing state without creating installation files
    ################################################################
    def readState(self):
        """Read installation progress without accessing scientific payloads.

        Missing state returns None. Malformed or unreadable state raises
        rather than silently treating an existing installation as new.

        Recognizes administrator, user-installation, diagnostic-review, and
        verified states. A verified record is historical installation status,
        not proof that executables remain available today.
        """
        import json
        from pathlib import Path
        from uuid import UUID

        if self.statePath.is_symlink():
            raise ValueError("Installation state must not be a symlink.")
        if not self.statePath.exists(): return None

        def uniqueKeys(pairs):
            result = {}
            for key, value in pairs:
                if key in result: raise ValueError(f"Duplicate installation-state key: {key!r}")
                result[key] = value
            return result

        with self.statePath.open("rb") as source:
            content = source.read(1024 * 1024 + 1)

        if len(content) > 1024 * 1024:
            raise ValueError("Installation state exceeds its size limit.")

        state = json.loads(content, object_pairs_hook=uniqueKeys)

        if not isinstance(state, dict) or type(state.get("schemaVersion")) is not int or state["schemaVersion"] != 1:
            raise ValueError("Unsupported installation-state record.")

        if state.get("tool") != "AFNI" or state.get("installPath") != str(self.root):
            raise ValueError("Installation state does not belong to this installation.")

        allowed = {
            "launchPending", "adminRunning", "rebootPending",
            "failed", "interrupted",
            "userLaunchPending", "userRunning", "userFailed", "userInterrupted",
            "verificationPending", "verified",
        }
        if state.get("status") not in allowed:
            raise ValueError(f"Unknown installation status: {state.get('status')!r}.")

        identifier = state.get("installationID")
        if not isinstance(identifier, str):
            raise ValueError("Installation state has no execution identity.")

        try:
            if str(UUID(identifier)) != identifier:
                raise ValueError("Installation identity must use canonical UUID formatting.")
        except ValueError:
            raise ValueError("Invalid installation execution identity.") from None

        # The worker records this only after completing its probes.
        # Do not permit a restored record to redirect verification elsewhere.
        if state["status"] in ("verificationPending", "verified"):
            expectedDirectory = str(self.root / "abin")
            if state.get("executableDirectory") != expectedDirectory:
                raise ValueError("Installation executable directory differs from installPath/abin.")

            logValue = state.get("systemCheckLog")
            if not isinstance(logValue, str) or not logValue:
                raise ValueError("Completed user setup has no system-check log reference.")

            logPath = Path(logValue)
            if not logPath.is_absolute() or self.directory not in logPath.resolve().parents:
                raise ValueError("System-check log must be beneath the installation records directory.")

        return state

    ################################################################
    # Explain recorded installation progress
    ################################################################
    def continuationMessage(self, state):
        """Describe recorded status and the explicit continuation command.

        Does not advance installation or infer successful completion.
        Uses the default short command for the default installation root.
        """
        from pathlib import Path

        defaultRoot = (Path.home() / "proj" / "afni").resolve()
        resume = "afni.install()" if self.root == defaultRoot else f"afni.install(installPath={str(self.root)!r})"
        status = state["status"]

        if status in ("launchPending", "adminRunning", "userLaunchPending", "userRunning"):
            stageName = "user" if status.startswith("user") else "administrator"
            message = (
                f"AFNI {stageName} installation is pending or running in Terminal.\n"
                "Check that window before starting another installation. "
                "If it closed unexpectedly, completion is uncertain."
            )

        elif status == "rebootPending":
            previousBoot = state.get("completedBootID")
            currentBoot = self.getBootID()

            if previousBoot is not None and currentBoot is not None:
                rebootMessage = (
                    "Restart your Mac before continuing."
                    if previousBoot == currentBoot
                    else "A new boot session was detected; user setup is next."
                )
            else:
                rebootMessage = (
                    "PGL cannot verify the reboot. Confirm that you restarted "
                    "after administrator setup before continuing."
                )

            message = (
                "AFNI installation is incomplete: administrator scripts finished, "
                "but user setup has not run.\n"
                f"{rebootMessage}"
            )

        elif status in ("failed", "interrupted", "userFailed", "userInterrupted"):
            stageName = "user" if status.startswith("user") else "administrator"
            message = (
                f"AFNI {stageName} setup did not finish successfully "
                f"(status={status}).\n"
                f"Diagnostic: {state.get('error') or 'See the Terminal output.'}\n"
                "Completed changes were not rolled back. Automatic retry is "
                "disabled until the partial installation is reviewed."
            )

        elif status == "verificationPending":
            message = (
                "AFNI setup and executable probes completed, but diagnostic "
                "review is still pending.\n"
                f"System check: {state['systemCheckLog']}\n"
                "Reviewing diagnostics must not rerun the installation."
            )

        elif status == "verified":
            message = (
                "AFNI installation was previously verified and reviewed.\n"
                "Current executable availability still requires a fresh check."
            )

        else:
            raise ValueError(f"Unknown installation status: {status!r}.")

        return (
            f"{message}\n\n"
            "Continue or inspect installation status using:\n"
            "from pgl.pglExternalTools import pglAFNI\n"
            "afni = pglAFNI()\n"
            f"{resume}\n\n"
            f"Installation records: {self.directory}"
        )

    ################################################################
    # Launch the reviewed administrator scripts
    ################################################################
    def launchAdmin(self):
        """Download for review, request approval, then launch Terminal.

        Downloads are read-only network requests before confirmation.
        No installation directory is created until approval.

        Returns a launch-state dictionary, or None if the user cancels.
        Operational errors propagate to the public install() warning boundary.

        Script stdout/stderr and password prompts remain in Terminal.
        This version stores script identities and stage outcomes, but does not
        record a complete Terminal transcript or password input.

        Exact downloaded administrator scripts are retained and executed.
        Their downstream downloads are not pinned by these hashes.
        """
        import hashlib
        import json
        import os
        import platform
        import shlex
        import subprocess
        import sys
        import urllib.request
        from pathlib import Path
        from uuid import uuid4

        from .pglDialog import pglDialogs
        from .pglMessages import pglMessages

        recipe = _getAFNIInstallationPlatform()
        version = recipe["version"]

        if self.readState() is not None:
            raise ValueError("An installation record already exists. Review it before launching another installation.")

        scripts = []

        for name in recipe["adminScripts"]:
            url = f"{self.sourceRoot}/{name}"

            with urllib.request.urlopen(url, timeout=30) as response:
                content = response.read(2 * 1024 * 1024 + 1)

            if not content or len(content) > 2 * 1024 * 1024:
                raise ValueError(f"Unexpected installer script size: {name}")

            text = content.decode("utf-8")
            if "\x00" in text: raise ValueError(f"Installer contains NUL: {name}")

            scripts.append({
                "name": name,
                "url": url,
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
                "content": content,
                "text": text,
            })

        installationID = str(uuid4())
        stageDirectory = self.directory / installationID
        resume = f"afni.install(installPath={str(self.root)!r})"

        details = f"""AFNI ADMINISTRATOR INSTALLATION
================================

Platform: macOS {version}, {recipe["label"]}
Installation root: {self.root}
This stage's scripts and records: {stageDirectory}
Installer working directory: {Path.home()}

The following official scripts will run unchanged, in order, in Terminal:
  zsh {recipe["adminScripts"][0]}
  zsh {recipe["adminScripts"][1]}

Known effects from the reviewed procedure:
- Install/configure Homebrew and disable Homebrew analytics.
- Install Python, compilers, build libraries, and XQuartz.
- Modify shell startup files.
- Download and install system-wide R.
- Prompt for administrator authorization in Terminal.

The script bodies below are authoritative for this request.
They can download and run additional installers and change dependencies.
Their downstream downloads are not pinned by the displayed script hashes.

PGL will not collect passwords or reboot your Mac.
Terminal output is not captured as a transcript in this implementation.
Installation is not transactional; stopping does not undo completed changes.
A zero script exit status does not establish that every internal step worked.

AFTER BOTH SCRIPTS FINISH:
Review their Terminal output, restart your Mac, then reopen Python and run:
    from pgl.pglExternalTools import pglAFNI
    afni = pglAFNI()
    {resume}

No existing installation stage will be silently overwritten or retried.
"""

        for script in scripts:
            details += (
                f"\n\n{'=' * 72}\n"
                f"FILE: {script['name']}\n"
                f"SOURCE: {script['url']}\n"
                f"SHA-256: {script['sha256']}\n"
                f"{'=' * 72}\n\n{script['text']}"
            )

        pglMessages.print(details)

        if not pglDialogs.confirm(
            "Review the official scripts and system changes. Administrator setup requires a reboot afterward.",
            title="Install AFNI: administrator setup",
            details=details,
            confirmButtonText="Run in Terminal",
            copyText="Copy instructions",
        ):
            return None

        # An exclusive claim prevents two cooperating PGL callers from starting
        # installation after simultaneously reviewing the same empty state.
        self.directory.mkdir(parents=True, exist_ok=True)
        claimPath = self.directory / ".installation-claim"

        try:
            claimPath.mkdir()
        except FileExistsError:
            raise RuntimeError("Another installation has claimed this directory. Review its state before proceeding.") from None

        state = {
            "schemaVersion": 1,
            "tool": "AFNI",
            "installationID": installationID,
            "installPath": str(self.root),
            "status": "launchPending",
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "completedBootID": None,
            "scripts": [
                {key: script[key] for key in ("name", "url", "sha256", "size_bytes")}
                for script in scripts
            ],
            "steps": [],
            "error": None,
        }

        def writeState():
            """Publish current state atomically within the installation directory."""
            temporary = self.directory / f".state-{uuid4().hex}.json"
            try:
                with temporary.open("x", encoding="utf-8") as target:
                    json.dump(state, target, indent=2, sort_keys=True, allow_nan=False)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(temporary, self.statePath)
            finally:
                if temporary.exists(): temporary.unlink()

        try:
            # Recheck after obtaining the claim. Existing records are not
            # discarded merely because another caller started meanwhile.
            if self.readState() is not None:
                raise RuntimeError("Installation state changed while confirmation was open.")

            stageDirectory.mkdir()
            (stageDirectory / "approved-plan.txt").write_text(details, encoding="utf-8")

            for script in scripts:
                with (stageDirectory / script["name"]).open("xb") as target:
                    target.write(script["content"])

            # The launcher uses only the standard library and runs outside the
            # notebook. It verifies scripts before execution and writes state
            # even when the parent Python session is no longer present.
            launcher = r'''
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

statePath = Path(sys.argv[1])
stageDirectory = Path(sys.argv[2])
expectedID = sys.argv[3]
state = json.loads(statePath.read_text(encoding="utf-8"))

if state["installationID"] != expectedID or state["status"] != "launchPending":
    raise RuntimeError("Installation launch identity/status mismatch.")

def saveState():
    temporary = statePath.parent / (".state-" + uuid4().hex + ".json")
    try:
        with temporary.open("x", encoding="utf-8") as target:
            json.dump(state, target, sort_keys=True, indent=2, allow_nan=False)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, statePath)
    finally:
        if temporary.exists(): temporary.unlink()

def bootID():
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return str(UUID(result.stdout.strip()))
    except Exception:
        return None

exitCode = 1
try:
    state["status"] = "adminRunning"
    state["startedAt"] = datetime.now(timezone.utc).isoformat()
    saveState()

    for script in state["scripts"]:
        path = stageDirectory / script["name"]
        content = path.read_bytes()
        if len(content) != script["size_bytes"] or hashlib.sha256(content).hexdigest() != script["sha256"]:
            raise RuntimeError("Installer script changed after approval: " + script["name"])

        print("\n=== Running " + script["name"] + " ===\n", flush=True)
        completed = subprocess.run(
            ["/bin/zsh", str(path)],
            cwd=str(Path.home()),
            check=False,
        )
        state["steps"].append({
            "script": script["name"],
            "returnCode": completed.returncode,
            "endedAt": datetime.now(timezone.utc).isoformat(),
        })
        saveState()

        if completed.returncode != 0:
            raise RuntimeError(script["name"] + " exited with code " + str(completed.returncode))

    state["status"] = "rebootPending"
    state["completedBootID"] = bootID()
    state["endedAt"] = datetime.now(timezone.utc).isoformat()
    saveState()
    exitCode = 0

    print("\nAFNI administrator scripts have finished.")
    print("Review the output above: script completion does not verify every dependency.")
    print("\nRestart your Mac before continuing.")
    print("After restarting, reopen Python or your notebook and run:\n")
    print("    from pgl.pglExternalTools import pglAFNI")
    print("    afni = pglAFNI()")
    print("    afni.install(installPath=" + repr(state["installPath"]) + ")")

except BaseException as error:
    state["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
    state["error"] = type(error).__name__ + ": " + str(error)
    state["endedAt"] = datetime.now(timezone.utc).isoformat()
    saveState()
    print("\nAFNI setup did not finish: " + state["error"])
    print("Completed system changes have NOT been rolled back.")

print("\nInstallation state: " + str(statePath), flush=True)
try:
    input("\nPress Return to close this launcher...")
except (EOFError, KeyboardInterrupt):
    pass

sys.exit(exitCode)
'''
            launcherPath = stageDirectory / "run-admin.py"
            launcherPath.write_text(launcher, encoding="utf-8")

            # A .command file lets Terminal own the interactive terminal and
            # password prompts. Quoting protects paths containing spaces.
            commandPath = stageDirectory / "run-admin.command"
            command = [
                sys.executable,
                str(launcherPath),
                str(self.statePath),
                str(stageDirectory),
                installationID,
            ]
            commandPath.write_text(
                "#!/bin/zsh\nexec " + " ".join(shlex.quote(value) for value in command) + "\n",
                encoding="utf-8",
            )
            commandPath.chmod(0o700)
            writeState()

            result = subprocess.run(
                ["/usr/bin/open", "-a", "Terminal", str(commandPath)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip() or "Terminal launch was refused.")

        except BaseException as error:
            # Leave the claim in place: partial files or a launched Terminal
            # must not permit an accidental second installation.
            # Never overwrite progress written by a launcher that has started.
            existing = self.readState()
            if existing is None or (
                existing.get("installationID") == installationID
                and existing.get("status") == "launchPending"
            ):
                state["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
                state["error"] = f"{type(error).__name__}: {error}"
                writeState()
            raise

        pglMessages.message(
            "AFNI administrator installation was requested in Terminal.\n"
            "This is not confirmation that installation succeeded.\n"
            "Follow the Terminal prompts and reboot instructions."
        )
        return state
    
    ################################################################
    # Determine the next installation stage without changing state
    ################################################################
    def getResumeStatus(self, *, stage="auto"):
        """Return a read-only installation decision.

        stage:
            auto: select from recorded progress.
            admin: request initial administrator setup.
            user: request user setup, including separately installed prerequisites.

        nextStage:
            admin, user, review, check, or None.

        canOffer indicates that the coordinator may offer the next step.
        It is not permission to execute or approval of the installation.

        review displays diagnostics without reinstalling.
        check performs fresh executable checks without reinstalling.

        Failed, interrupted, and uncertain running stages require reviewed
        recovery. They are never silently retried or bypassed.
        """
        from uuid import UUID

        if stage not in ("auto", "admin", "user"):
            raise ValueError("stage must be 'auto', 'admin', or 'user'.")

        state = self.readState()
        decision = {
            "schemaVersion": 1,
            "installPath": str(self.root),
            "installationID": None if state is None else state["installationID"],
            "recordedStatus": None if state is None else state["status"],
            "status": None,
            "nextStage": None,
            "canOffer": False,
            "requiresPrerequisiteConfirmation": False,
            "requiresRebootConfirmation": False,
            "message": "",
        }

        def setDecision(status, message, *, nextStage=None, prerequisites=False, reboot=False):
            decision.update({
                "status": status,
                "nextStage": nextStage,
                "canOffer": nextStage is not None,
                "requiresPrerequisiteConfirmation": prerequisites,
                "requiresRebootConfirmation": reboot,
                "message": message,
            })
            return decision

        if state is None:
            if stage == "user":
                return setDecision(
                    "externalPrerequisites",
                    "No PGL administrator-stage record exists. Before user setup, "
                    "confirm that the official administrator prerequisites are "
                    "installed and any required restart has been completed.",
                    nextStage="user",
                    prerequisites=True,
                    reboot=True,
                )

            return setDecision(
                "newInstallation",
                "No installation record exists. Review and approve administrator "
                "setup before it is launched in Terminal.",
                nextStage="admin",
            )

        recordedStatus = state["status"]

        # A running record is not proof that its Terminal/process is still
        # alive. Uncertain completion must not trigger another installation.
        if recordedStatus in ("launchPending", "adminRunning", "userLaunchPending", "userRunning"):
            stageName = "user" if recordedStatus.startswith("user") else "administrator"
            return setDecision(
                "runningOrUncertain",
                f"AFNI {stageName} setup is recorded as pending or running. "
                "Check its Terminal window. If Terminal closed or the machine "
                "stopped unexpectedly, completion is uncertain. PGL will not "
                "launch another installer or skip ahead.",
            )

        if recordedStatus in ("failed", "interrupted", "userFailed", "userInterrupted"):
            stageName = "user" if recordedStatus.startswith("user") else "administrator"
            return setDecision(
                "recoveryRequired",
                f"AFNI {stageName} setup did not finish successfully "
                f"(status={recordedStatus}). Completed changes were not rolled "
                "back. Review the installation records and Terminal output "
                "before selecting a recovery procedure. Automatic retry is disabled.",
            )

        if recordedStatus == "verificationPending":
            return setDecision(
                "reviewRequired",
                "AFNI user setup and executable probes completed. Installation "
                "still requires review of the system-check diagnostics. "
                "Reviewing these results does not rerun installation.",
                nextStage="review",
            )

        if recordedStatus == "verified":
            return setDecision(
                "previouslyVerified",
                "This installation was previously verified and reviewed. "
                "Check current executable availability without reinstalling.",
                nextStage="check",
            )

        if recordedStatus != "rebootPending":
            raise ValueError(f"Unsupported resume status: {recordedStatus!r}.")

        if stage == "admin":
            return setDecision(
                "adminAlreadyCompleted",
                "The administrator scripts have finished. PGL will not repeat "
                "them implicitly. Restart if required, then use afni.install() "
                "to continue toward user setup.",
            )

        def normalizeBootID(value):
            if value is None: return None
            if not isinstance(value, str):
                raise ValueError("Boot identity must be a UUID string or None.")
            try:
                return str(UUID(value))
            except ValueError:
                raise ValueError("Invalid installation boot identity.") from None

        previousBoot = normalizeBootID(state.get("completedBootID"))
        currentBoot = normalizeBootID(self.getBootID())

        if previousBoot is not None and currentBoot is not None:
            if previousBoot == currentBoot:
                return setDecision(
                    "restartRequired",
                    "The Mac is still in the boot session in which administrator "
                    "setup finished. Restart your Mac, reopen Python or your "
                    "notebook, and run afni.install() again. Restarting Python "
                    "alone does not satisfy this requirement.",
                )

            return setDecision(
                "userStageReady",
                "A restart after administrator-script completion was detected. "
                "Confirm that the administrator prerequisites installed "
                "successfully before approving user setup. Reboot detection "
                "does not verify dependencies.",
                nextStage="user",
                prerequisites=True,
            )

        return setDecision(
            "restartUnverified",
            "PGL cannot verify the restart. Before approving user setup, "
            "confirm that administrator prerequisites were installed and "
            "the Mac was restarted afterward.",
            nextStage="user",
            prerequisites=True,
            reboot=True,
        )

    ################################################################
    # Prepare the official user script for this installation root
    ################################################################
    def prepareUserScript(self, sourceText):
        """Adapt AFNI installation destinations without executing the script.

        Identifies the bootstrap, shell-configuration, and build commands.
        Checks only the destination options needed for safe relocation.
        Comments, whitespace, and unrelated command options may change.

        Returns original/adapted identities, script text, and a reviewable diff.

        Does not download files, create directories, or execute commands.
        Preparation errors propagate to the installation coordinator, which
        warns and stops before offering execution.

        Installation paths remain restricted because the upstream procedure
        contains unquoted shell-path expressions. This is not a shell parser
        or a security audit of the official installer.
        """
        import difflib
        import hashlib
        import re
        import shlex

        if not isinstance(sourceText, str) or not sourceText.strip():
            raise ValueError("sourceText must contain the official user script.")
        if "\x00" in sourceText:
            raise ValueError("Installer text must not contain NUL.")

        executableDirectory = str(self.root / "abin")
        buildDirectory = str(self.root / "build")
        installationDirectory = str(self.directory)

        # Quoting our launcher alone cannot fix unquoted expressions inside
        # the upstream scripts and builder.
        if re.fullmatch(r"/[A-Za-z0-9_./-]+", str(self.root)) is None:
            raise ValueError(
                "This AFNI installation procedure currently requires a path "
                "without spaces or shell metacharacters."
            )

        # Normalize line endings for the generated Unix shell script.
        # sourceIdentity below still describes the exact supplied text.
        adapted = sourceText.replace("\r\n", "\n")
        if "\r" in adapted: raise ValueError("Unsupported carriage return in installer text.")

        # Relocate known home-relative destinations, including references in
        # conditions, commands, messages, and comments. Match whole path
        # components so names such as ~/abin_backup are not changed.
        for name, destination in (("abin", executableDirectory), ("afni_build", buildDirectory)):
            pattern = rf"(?:\$HOME/|\$\{{HOME\}}/|~/){name}(?![A-Za-z0-9_.-])"
            adapted = re.sub(pattern, lambda match: destination, adapted)

        # Group continued command lines while preserving their formatting.
        blocks = []
        pending = ""

        for line in adapted.splitlines(keepends=True):
            pending += line
            if line.rstrip("\n").endswith("\\"): continue
            blocks.append(pending)
            pending = ""

        if pending: blocks.append(pending)

        found = {"bootstrap": 0, "shellConfiguration": 0, "build": 0}
        preparedBlocks = []

        def requireOption(tokens, option, expected):
            """Require one unambiguous destination option on a relevant command."""
            positions = [index for index, token in enumerate(tokens) if token == option]
            if len(positions) != 1:
                raise ValueError(f"Cannot relocate installer: expected one {option} option on a relevant command.")

            index = positions[0]
            if index + 1 >= len(tokens) or tokens[index + 1] != expected:
                raise ValueError(f"Cannot relocate installer: {option} does not identify {expected!r}.")

        for block in blocks:
            stripped = block.lstrip()
            if not stripped or stripped.startswith("#"):
                preparedBlocks.append(block)
                continue

            # Only parse relevant simple commands. Leave the rest of the
            # official tcsh procedure unchanged.
            firstWord = stripped.split(None, 1)[0].strip("\"'")
            commandLeaf = firstWord.rsplit("/", 1)[-1]

            if commandLeaf not in ("tcsh", "init_user_dotfiles.py", "build_afni.py"):
                preparedBlocks.append(block)
                continue

            tokens = shlex.split(block.replace("\\\n", " "), comments=True, posix=True)
            if not tokens:
                preparedBlocks.append(block)
                continue

            if commandLeaf == "tcsh":
                isBootstrap = any(
                    token.rsplit("/", 1)[-1] == "@update.afni.binaries"
                    for token in tokens[1:]
                )
                if not isBootstrap:
                    preparedBlocks.append(block)
                    continue

                found["bootstrap"] += 1
                requireOption(tokens, "-bindir", executableDirectory)

            elif commandLeaf == "init_user_dotfiles.py":
                found["shellConfiguration"] += 1
                requireOption(tokens, "-dir_bin", executableDirectory)

                # Select this installation before invoking its helpers.
                # The official dotfile updates remain intact.
                indent = block[:len(block) - len(stripped)]
                setup = (
                    f"{indent}# Use this AFNI installation in the current installer shell.\n"
                    f"{indent}set path = ( {executableDirectory} $path )\n"
                    f"{indent}rehash\n"
                )

                block = re.sub(
                    r"^([ \t]*)\S+",
                    lambda match: f"{match.group(1)}{executableDirectory}/init_user_dotfiles.py",
                    block,
                    count=1,
                )
                block = setup + block

            else:
                found["build"] += 1
                requireOption(tokens, "-build_root", buildDirectory)

                # Preserve compiler/package/options supplied upstream.
                # Explicit -abin prevents PATH from selecting another target.
                if "-abin" in tokens:
                    requireOption(tokens, "-abin", executableDirectory)
                    installOption = ""
                else:
                    installOption = f" -abin {executableDirectory}"

                block = re.sub(
                    r"^([ \t]*)\S+",
                    lambda match: f"{match.group(1)}{executableDirectory}/build_afni.py{installOption}",
                    block,
                    count=1,
                )

            preparedBlocks.append(block)

        # Missing or duplicated essential commands make relocation ambiguous.
        # Do not impose conditions on comments or unrelated setup operations.
        for name, count in found.items():
            if count != 1:
                raise ValueError(
                    f"Cannot prepare AFNI user setup: found {count} {name} "
                    "commands; expected one. Review the installer structure."
                )

        adapted = "".join(preparedBlocks)

        def identity(text):
            content = text.encode("utf-8")
            return {"sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)}

        difference = "".join(difflib.unified_diff(
            sourceText.splitlines(keepends=True),
            adapted.splitlines(keepends=True),
            fromfile="official/OS_notes.macos_12_b_user.tcsh",
            tofile="prepared/OS_notes.macos_12_b_user.tcsh",
        ))

        return {
            "schemaVersion": 1,
            "tool": "AFNI",
            "kind": "preparedUserScript",
            "installPath": str(self.root),
            "executableDirectory": executableDirectory,
            "buildDirectory": buildDirectory,
            "installationDirectory": installationDirectory,
            "sourceFilename": "OS_notes.macos_12_b_user.tcsh",
            "sourceIdentity": identity(sourceText),
            "preparedIdentity": identity(adapted),
            "changes": [
                {
                    "kind": "destination",
                    "description": "Relocate official abin and build-root references.",
                    "executableDirectory": executableDirectory,
                    "buildDirectory": buildDirectory,
                },
                {
                    "kind": "executableSelection",
                    "description": "Select this installation for helper commands and explicitly invoke its builder.",
                    "destination": executableDirectory,
                },
                {
                    "kind": "destination",
                    "description": "Ensure the builder has an explicit -abin destination.",
                    "destination": executableDirectory,
                },
            ],
            "scriptText": adapted,
            "diff": difference,
            "executionRequirements": [
                "Display and approve the prepared script before execution.",
                "Verify staged bytes against preparedIdentity before launch.",
                "Use a separate stage working directory for downloads and logs.",
                "Preserve the official ARM wrapper's Homebrew initialization.",
                "Use an explicitly prepared build environment.",
                "Independently verify the selected installation after completion.",
            ],
        }
        
    ################################################################
    # Execute an approved user stage in the Terminal worker
    ################################################################
    @staticmethod
    def runUserStage(requestFilename):
        """Execute one staged, approved user installation request.

        Internal worker entry point, not a user-facing installation API.
        The coordinator must obtain approval and stage the request first.

        The request identifies:
            The installation state and execution UUID.
            The prepared script and its expected identity.
            The working and executable directories.
            Explicit environment removals and overrides.
            Whether prerequisite/reboot acknowledgment was obtained.

        Script output is inherited by Terminal. Verification output is saved
        in the stage directory. Administrator passwords are not collected.

        Returns:
            0 when the script and executable probes succeed. State becomes
              verificationPending, not verified.
            1 on ordinary failure, with diagnostics and preserved state.

        KeyboardInterrupt/SystemExit record interruption and propagate.
        No rollback or automatic retry is attempted.

        The request and installation directory are trusted local inputs.
        Hashes detect changed script bytes; they do not authenticate a request
        or protect against a malicious concurrent writer.
        """
        import hashlib
        import json
        import os
        import platform
        import subprocess
        from datetime import datetime, timezone
        from pathlib import Path
        from uuid import uuid4

        state = None
        statePath = None
        ownsState = False

        def readJSON(path):
            with path.open("r", encoding="utf-8") as source:
                value = json.load(source)
            if not isinstance(value, dict): raise ValueError("Expected a JSON object.")
            return value

        def saveState():
            """Publish only while the worker still owns this installation."""
            current = readJSON(statePath)
            if current.get("installationID") != state["installationID"]:
                raise RuntimeError("Installation ownership changed; state was not overwritten.")

            temporary = statePath.parent / f".state-{uuid4().hex}.json"

            try:
                with temporary.open("x", encoding="utf-8") as target:
                    json.dump(state, target, sort_keys=True, indent=2, allow_nan=False)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(temporary, statePath)
            finally:
                if temporary.exists(): temporary.unlink()

        def saveFailure(error):
            """Preserve the original failure even if state publication fails."""
            if not ownsState: return

            state["status"] = "userInterrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "userFailed"
            state["error"] = f"{type(error).__name__}: {error}"
            state["endedAt"] = datetime.now(timezone.utc).isoformat()

            try:
                saveState()
            except Exception as stateError:
                print(f"Could not save installation failure state: {stateError}", flush=True)

        try:
            requestPath = Path(requestFilename).expanduser().absolute()
            request = readJSON(requestPath)

            if request.get("schemaVersion") != 1:
                raise ValueError("Unsupported user-stage request version.")
            if request.get("approved") is not True:
                raise ValueError("User-stage request has not been approved.")
            if request.get("prerequisitesConfirmed") is not True:
                raise ValueError("Administrator prerequisites/reboot were not acknowledged.")

            recipe = _getAFNIInstallationPlatform()
            if request.get("platformRecipe") != recipe:
                raise ValueError(
                    "User-stage platform differs from the approved installation recipe."
                )

            statePath = Path(request["statePath"])
            state = readJSON(statePath)

            if (
                state.get("installationID") != request.get("installationID")
                or state.get("status") != "userLaunchPending"
                or state.get("tool") != "AFNI"
            ):
                raise ValueError("User-stage request does not match pending installation state.")

            ownsState = True

            root = Path(state["installPath"]).resolve()
            stageDirectory = Path(request["stageDirectory"]).resolve()
            executableDirectory = root / "abin"
            scriptPath = stageDirectory / "user-setup.tcsh"

            if root / "install" not in stageDirectory.parents:
                raise ValueError("User-stage directory must be beneath installPath/install.")
            if not stageDirectory.is_dir():
                raise ValueError("The staged working directory is unavailable.")
            if scriptPath.is_symlink():
                raise ValueError("The prepared installer must not be a symlink.")

            content = scriptPath.read_bytes()
            actualIdentity = {
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
            }
            if actualIdentity != request.get("scriptIdentity"):
                raise ValueError("User installer bytes changed after approval.")

            # These choices must appear in the approved plan. Do not silently
            # inherit a notebook's Conda/Python environment for compilation.
            removals = request.get("environmentRemove")
            overrides = request.get("environmentOverrides")

            if not isinstance(removals, list) or not isinstance(overrides, dict):
                raise ValueError("Missing explicit user-stage environment configuration.")
            if any(not isinstance(name, str) or not name or "\x00" in name for name in removals):
                raise ValueError("Invalid environment-removal name.")

            environment = dict(os.environ)
            for name in removals: environment.pop(name, None)

            for name, value in overrides.items():
                if (
                    not isinstance(name, str) or not name or "=" in name or "\x00" in name
                    or not isinstance(value, str) or "\x00" in value
                ):
                    raise ValueError("Invalid user-stage environment override.")
                environment[name] = value

            if not environment.get("PATH"):
                raise ValueError("The user-stage environment requires PATH.")

            state.update({
                "status": "userRunning",
                "startedAt": datetime.now(timezone.utc).isoformat(),
                "error": None,
                "userScriptIdentity": actualIdentity,
                "userStageDirectory": str(stageDirectory),
                "userSteps": [],
            })
            saveState()

            print("\n=== Running approved AFNI user setup ===", flush=True)
            print(f"Working directory: {stageDirectory}", flush=True)
            print(f"AFNI executable directory: {executableDirectory}", flush=True)

            # Matches the reviewed user wrapper's tcsh flags. Password/input
            # handling remains in Terminal, not the scientific command runner.
            completed = subprocess.run(
                ["/bin/tcsh", "-xef", str(scriptPath)],
                cwd=str(stageDirectory),
                env=environment,
                check=False,
            )

            state["userSteps"].append({
                "name": "userSetup",
                "returnCode": completed.returncode,
                "endedAt": datetime.now(timezone.utc).isoformat(),
            })
            saveState()

            if completed.returncode != 0:
                raise RuntimeError(f"AFNI user setup exited with code {completed.returncode}.")

            # Environment edits inside tcsh do not propagate back into Python.
            # Explicitly select the newly installed programs for verification.
            verificationEnvironment = dict(environment)
            verificationEnvironment["PATH"] = str(executableDirectory) + os.pathsep + environment["PATH"]

            probes = (
                ("afniVersion", "afni", ["-ver"], 30),
                ("motionCommand", "3dvolreg", ["-help"], 30),
                ("systemCheck", "afni_system_check.py", ["-check_all"], 300),
            )

            for name, command, arguments, timeout in probes:
                executable = executableDirectory / command
                logPath = stageDirectory / f"{name}.log"

                if not executable.is_file() or not os.access(executable, os.X_OK):
                    raise RuntimeError(f"Expected installed executable is unavailable: {executable}")

                print(f"\n=== Checking {command} ===", flush=True)

                with logPath.open("xb") as output:
                    completed = subprocess.run(
                        [str(executable), *arguments],
                        cwd=str(stageDirectory),
                        env=verificationEnvironment,
                        stdin=subprocess.DEVNULL,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        timeout=timeout,
                        check=False,
                    )

                state["userSteps"].append({
                    "name": name,
                    "returnCode": completed.returncode,
                    "logPath": str(logPath),
                    "endedAt": datetime.now(timezone.utc).isoformat(),
                })
                saveState()

                if completed.returncode != 0:
                    raise RuntimeError(
                        f"{command} verification exited with code {completed.returncode}. "
                        f"Read {logPath}"
                    )
                if logPath.stat().st_size == 0:
                    raise RuntimeError(f"{command} produced no verification output. Read {logPath}")

            state.update({
                "status": "verificationPending",
                "endedAt": datetime.now(timezone.utc).isoformat(),
                "executableDirectory": str(executableDirectory),
                "systemCheckLog": str(stageDirectory / "systemCheck.log"),
            })
            saveState()

            print("\nAFNI user setup and executable probes completed.", flush=True)
            print("Installation is awaiting diagnostic review—not yet marked verified.", flush=True)
            print(f"System check: {state['systemCheckLog']}", flush=True)
            print("Review its recommendations and test AFNI/SUMA GUI operation.", flush=True)
            print("\nThen reopen Python and run:", flush=True)
            print(f"    afni.install(installPath={str(root)!r})", flush=True)
            return 0

        except (KeyboardInterrupt, SystemExit) as error:
            saveFailure(error)
            raise

        except Exception as error:
            saveFailure(error)
            print(f"\nAFNI user setup stopped: {type(error).__name__}: {error}", flush=True)
            print("Completed changes have not been rolled back.", flush=True)
            return 1
        
    ################################################################
    # Prepare, confirm, and launch the user installation stage
    ################################################################
    def launchUser(self, *, stage="auto"):
        """Offer the user stage and launch its approved worker in Terminal.

        Downloads the official general user script for review, adapts its
        destination paths, and includes architecture-selected Homebrew setup.

        No installation directories are created until approval.
        Requests are recorded before Terminal launch.
        Terminal launch is not treated as installation completion.

        Returns the pending launch record, or None after cancellation/refusal.
        Operational errors propagate to the public install() warning boundary.

        This method does not retry failed or uncertain stages automatically.
        """
        import hashlib
        import inspect
        import json
        import os
        import platform
        import shlex
        import subprocess
        import sys
        import textwrap
        import urllib.request
        from pathlib import Path
        from uuid import uuid4

        from .pglDialog import pglDialogs
        from .pglMessages import pglMessages

        recipe = _getAFNIInstallationPlatform()

        decision = self.getResumeStatus(stage=stage)
        if decision["nextStage"] != "user":
            pglMessages.warning(decision["message"])
            return None

        originalState = self.readState()

        # Acknowledgment is explicit rather than hidden in a long script.
        acknowledgment = decision["message"]
        acknowledgment += "\n\nDid the required administrator setup finish successfully?"
        if decision["requiresRebootConfirmation"]:
            acknowledgment += "\nHave you also completed the required restart?"

        if not pglDialogs.confirm(
            acknowledgment,
            title="AFNI installation prerequisites",
            confirmButtonText="Prerequisites completed",
        ):
            return None

        sourceURL = f"{self.sourceRoot}/OS_notes.macos_12_b_user.tcsh"

        with urllib.request.urlopen(sourceURL, timeout=30) as response:
            sourceBytes = response.read(2 * 1024 * 1024 + 1)

        if not sourceBytes or len(sourceBytes) > 2 * 1024 * 1024:
            raise ValueError("Unexpected AFNI user-script download size.")

        sourceText = sourceBytes.decode("utf-8")
        prepared = self.prepareUserScript(sourceText)

        # Preserve the ARM wrapper's Homebrew startup-file setup. The general
        # script is fetched and reviewed above instead of downloaded again by
        # the official wrapper after confirmation.
        #
        # Always initialize this process's Homebrew environment: an existing
        # shellenv line does not prove this Terminal worker has evaluated it.
        brewSetup = r'''
# PGL launch preparation: retain the reviewed ARM Homebrew setup.
if ( ! -x /opt/homebrew/bin/brew ) then
    echo "** Homebrew is unavailable. Complete administrator setup first."
    exit 1
endif

set FOUND = 0
if ( -f "$HOME/.zshrc" ) then
    set FOUND = `grep shellenv "$HOME/.zshrc" | grep brew | wc -l`
endif

if ( ! $FOUND ) then
    echo "++ setup login shells with brew path"
    (echo; echo 'eval "$(/opt/homebrew/bin/brew shellenv)"')      >> $HOME/.zprofile
    (echo; echo 'eval "$(/opt/homebrew/bin/brew shellenv)"')      >> $HOME/.zshrc
    (echo; echo 'eval "$(/opt/homebrew/bin/brew shellenv bash)"') >> $HOME/.bashrc
    (echo; echo 'eval `/opt/homebrew/bin/brew shellenv tcsh`')    >> $HOME/.login
endif

eval `/opt/homebrew/bin/brew shellenv`
if ( $status ) then
    echo "** Could not initialize the Homebrew environment."
    exit 1
endif

'''
        brewSetup = brewSetup.replace("/opt/homebrew", recipe["brewPrefix"])
        scriptText = "#!/bin/tcsh\n" + brewSetup + prepared["scriptText"]
        scriptBytes = scriptText.encode("utf-8")
        scriptIdentity = {
            "sha256": hashlib.sha256(scriptBytes).hexdigest(),
            "size_bytes": len(scriptBytes),
        }

        # The worker itself needs only the standard library. Snapshot its
        # implementation so an installation never depends on later edits to
        # the loaded PGL package while its Terminal is running.
        workerSource = textwrap.dedent(inspect.getsource(type(self).runUserStage))
        workerLines = workerSource.splitlines(keepends=True)
        if workerLines and workerLines[0].strip() == "@staticmethod":
            workerLines.pop(0)
        workerSource = "".join(workerLines)

        if not workerSource.startswith("def runUserStage("):
            raise RuntimeError("Could not prepare the standalone user-stage worker.")

        platformSource = textwrap.dedent(
            inspect.getsource(_getAFNIInstallationPlatform)
        )
        workerSource = platformSource + "\n\n" + workerSource

        workerSource += r'''

if __name__ == "__main__":
    import sys

    exitCode = runUserStage(sys.argv[1])
    try:
        input("\nPress Return to close this launcher...")
    except (EOFError, KeyboardInterrupt):
        pass
    sys.exit(exitCode)
'''
        workerIdentity = hashlib.sha256(workerSource.encode("utf-8")).hexdigest()

        # Exclude notebook environment selection and common compiler overrides.
        # This is controlled preparation, not a claim of hermetic compilation.
        environmentRemove = sorted({
            name for name in os.environ
            if name.startswith(("CONDA_", "_CONDA_", "MAMBA_", "PYTHON"))
        } | {
            "VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT",
            "CC", "CXX", "FC", "F77", "CFLAGS", "CXXFLAGS", "FFLAGS",
            "CPPFLAGS", "LDFLAGS", "CPATH", "LIBRARY_PATH",
            "CMAKE_PREFIX_PATH", "PKG_CONFIG_PATH", "SDKROOT",
        })

        environmentOverrides = {
            "PATH": ":".join((
                recipe["brewPrefix"] + "/bin",
                recipe["brewPrefix"] + "/sbin",
                recipe["brewPrefix"] + "/opt/python/libexec/bin",
                "/Library/Frameworks/R.framework/Resources/bin",
                "/opt/X11/bin",
                "/usr/local/bin",
                "/usr/bin",
                "/bin",
                "/usr/sbin",
                "/sbin",
            )),
        }

        stageID = str(uuid4())
        installationID = str(uuid4()) if originalState is None else originalState["installationID"]
        stageDirectory = self.directory / stageID
        defaultRoot = (Path.home() / "proj" / "afni").resolve()
        resume = "afni.install()" if self.root == defaultRoot else f"afni.install(installPath={str(self.root)!r})"

        details = f"""AFNI USER INSTALLATION
======================

Platform: macOS {recipe["version"]}, {recipe["label"]}
Expected AFNI build package: {recipe["package"]}
Homebrew executable: {recipe["brewExecutable"]}

Installation root: {self.root}
Executables/resources: {self.root / 'abin'}
Build workspace/backups: {self.root / 'build'}
This stage's records/logs: {stageDirectory}

Official general user script:
{sourceURL}

Downloaded source SHA-256:
{hashlib.sha256(sourceBytes).hexdigest()}

Prepared executable script SHA-256:
{scriptIdentity['sha256']}

Standalone worker SHA-256:
{workerIdentity}

EXECUTION
---------
Run the prepared script with:
    /bin/tcsh -xef user-setup.tcsh

Terminal displays the installation output.
PGL does not collect passwords or reboot the machine.
The installer can download additional scripts, packages, and source code.
Those downstream downloads are not pinned by the hashes above.

The selected architecture's Homebrew startup setup is included below.
The downloaded general user script is staged now, not downloaded again
after approval.

The worker runs using:
    {sys.executable} -I

That Python runs bookkeeping only. AFNI commands and build scripts use:
    PATH={environmentOverrides['PATH']}

The following environment variables are removed from the worker's child
process environment:
    {', '.join(environmentRemove)}

The user's HOME and existing R_LIBS are not redirected.
Homebrew shellenv is evaluated in the installer shell.
This is not a fully isolated or hermetic build.

KNOWN EFFECTS
-------------
- Configure Homebrew startup initialization if absent.
- Change Terminal/XQuartz focus-following preferences.
- Bootstrap AFNI scripts/resources into the selected abin directory.
- Update shell startup files and command completion.
- Build AFNI using the official procedure and explicit destination options.
- Configure/install AFNI R packages.
- Create missing AFNI/SUMA configuration and command help.
- Potentially replace existing AFNI files and prune AFNI-managed backups.

The exact prepared script below is authoritative for this request.
Cancelling before launch makes no installation changes.
Stopping after launch does not roll back completed changes.

VERIFICATION
------------
The worker probes this installation's afni and 3dvolreg executables and runs
afni_system_check.py -check_all. Logs remain in this stage directory.

The official script also writes out.ASC.txt from its own shell environment.
That environment can differ from the worker's separate verification process.
Both reports will be shown during review.

Successful probes leave status verificationPending—not verified.
After reviewing the Terminal output, continue using:
    {resume}

No complete Terminal transcript is captured by this implementation.

DESTINATION DIFF
----------------
{prepared['diff']}

PREPARED SCRIPT
---------------
{scriptText}
"""

        pglMessages.print(details)

        if not pglDialogs.confirm(
            "Review the installation script, destinations, and environment before launching Terminal.",
            title="Install AFNI: user setup",
            details=details,
            confirmButtonText="Run in Terminal",
            copyText="Copy instructions",
        ):
            return None

        # A reboot or another installation process may have changed the
        # situation while the user was reviewing the plan.
        if self.readState() != originalState:
            raise RuntimeError("Installation state changed during review. Run afni.install() again.")

        refreshed = self.getResumeStatus(stage=stage)
        if refreshed["nextStage"] != "user":
            raise RuntimeError(refreshed["message"])

        self.directory.mkdir(parents=True, exist_ok=True)

        # Persistent stage claim prevents two cooperating launchers from
        # publishing/starting the same user stage. Recovery is explicit.
        claimPath = self.directory / ".user-stage-claim"
        try:
            claimPath.mkdir()
        except FileExistsError:
            raise RuntimeError("The user stage has already been claimed. Review its state before launching again.") from None

        state = deepcopy(originalState) if originalState is not None else {
            "schemaVersion": 1,
            "tool": "AFNI",
            "installationID": installationID,
            "installPath": str(self.root),
            "createdAt": datetime.now(timezone.utc).isoformat(),
        }

        state.update({
            "status": "userLaunchPending",
            "userStageID": stageID,
            "userStageDirectory": str(stageDirectory),
            "userScriptIdentity": scriptIdentity,
            "userSource": {
                "url": sourceURL,
                "sha256": hashlib.sha256(sourceBytes).hexdigest(),
                "size_bytes": len(sourceBytes),
            },
            "userWorkerSHA256": workerIdentity,
            "prerequisitesConfirmedAt": datetime.now(timezone.utc).isoformat(),
            "rebootConfirmationRequired": decision["requiresRebootConfirmation"],
            "error": None,
        })

        request = {
            "schemaVersion": 1,
            "approved": True,
            "platformRecipe": recipe,
            "prerequisitesConfirmed": True,
            "installationID": installationID,
            "statePath": str(self.statePath),
            "stageDirectory": str(stageDirectory),
            "scriptIdentity": scriptIdentity,
            "environmentRemove": environmentRemove,
            "environmentOverrides": environmentOverrides,
        }

        statePublished = False

        try:
            if self.readState() != originalState:
                raise RuntimeError("Installation state changed before staging.")

            stageDirectory.mkdir()

            with (stageDirectory / "official-user.tcsh").open("xb") as target:
                target.write(sourceBytes)
            with (stageDirectory / "user-setup.tcsh").open("xb") as target:
                target.write(scriptBytes)

            (stageDirectory / "approved-plan.txt").write_text(details, encoding="utf-8")
            (stageDirectory / "run-user.py").write_text(workerSource, encoding="utf-8")
            (stageDirectory / "request.json").write_text(
                json.dumps(request, sort_keys=True, indent=2, allow_nan=False),
                encoding="utf-8",
            )

            # Use -I so notebook PYTHONPATH/site customization does not affect
            # the standalone bookkeeping process.
            command = [
                sys.executable,
                "-I",
                str(stageDirectory / "run-user.py"),
                str(stageDirectory / "request.json"),
            ]
            commandPath = stageDirectory / "run-user.command"
            commandPath.write_text(
                "#!/bin/zsh\nexec " + " ".join(shlex.quote(value) for value in command) + "\n",
                encoding="utf-8",
            )
            commandPath.chmod(0o700)

            temporary = self.directory / f".state-{uuid4().hex}.json"
            try:
                with temporary.open("x", encoding="utf-8") as target:
                    json.dump(state, target, sort_keys=True, indent=2, allow_nan=False)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(temporary, self.statePath)
                statePublished = True
            finally:
                if temporary.exists(): temporary.unlink()

            result = subprocess.run(
                ["/usr/bin/open", "-a", "Terminal", str(commandPath)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )

            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip() or "Terminal launch was refused.")

        except BaseException:
            if statePublished:
                # Launch failure/timeout can be ambiguous. Do not race a
                # worker by overwriting its state or allowing a second launch.
                pglMessages.warning(
                    "The AFNI user-stage launch could not be confirmed. "
                    "Check Terminal and the saved installation state before "
                    "retrying. The pending record and staged files were retained."
                )
            else:
                # No launcher was invoked. Remove only our empty claim;
                # keep staged files for diagnosis without changing old state.
                claimPath.rmdir()
            raise

        pglMessages.message(
            "AFNI user setup was requested in Terminal.\n"
            "Follow its output. Launching Terminal does not mean installation succeeded.\n"
            f"When it finishes, run {resume} to review diagnostics."
        )
        return state
    
    ################################################################
    # Review completed installation diagnostics
    ################################################################
    def reviewInstallation(self):
        """Review reports and freshly probe the selected installation.

        Returns the updated installation record after explicit acceptance and
        successful probes. Cancellation/refusal returns None.

        Does not rerun the installer, modify shell configuration, or regenerate
        system-check reports.

        'verified' means executable probes passed and the user explicitly
        accepted the displayed diagnostics. It does not certify every optional
        dependency, GUI operation, or scientific result.
        """
        import hashlib
        import json
        import os
        from pathlib import Path
        from uuid import uuid4

        from .pglDialog import pglDialogs
        from .pglMessages import pglMessages

        state = self.readState()
        if state is None or state["status"] != "verificationPending":
            raise ValueError("Installation is not awaiting diagnostic review.")

        systemCheckPath = Path(state["systemCheckLog"])
        stageDirectory = systemCheckPath.parent
        reports = []
        sections = []

        for label, path, required in (
            ("Worker system check", systemCheckPath, True),
            ("Official script system check", stageDirectory / "out.ASC.txt", False),
        ):
            if not path.exists():
                if required: raise FileNotFoundError(f"Required verification report is missing: {path}")
                sections.append(f"{label}\nNot available: {path}\n")
                continue

            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Verification report must be a regular nonsymlink file: {path}")

            # Never accept a report after showing only an undisclosed prefix.
            with path.open("rb") as source:
                content = source.read(8 * 1024 * 1024 + 1)
            if len(content) > 8 * 1024 * 1024:
                raise ValueError(f"Report is too large for this review dialog. Inspect it separately: {path}")
            if not content:
                raise ValueError(f"Verification report is empty: {path}")

            reports.append({
                "label": label,
                "localPath": str(path),
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
            })
            sections.append(
                f"{label}\nFile: {path}\n{'-' * 72}\n"
                + content.decode("utf-8", errors="replace")
            )

        details = (
            "AFNI INSTALLATION REVIEW\n"
            "========================\n\n"
            f"Installation: {self.root}\n\n"
            "Read the recommendations in both reports, including 'Please Fix'.\n"
            "The reports may differ because the official script and worker\n"
            "verification run in different process environments.\n\n"
            "Resolve problems relevant to your intended use before accepting.\n"
            "Test AFNI/SUMA GUI functionality separately if you need those tools.\n\n"
            "Accepting records your diagnostic review. PGL will then freshly\n"
            "probe this installation's executables before marking it verified.\n"
            "No installer will run.\n\n"
            + "\n\n".join(sections)
        )

        pglMessages.print(details)

        if not pglDialogs.confirm(
            "Have you reviewed these diagnostics and resolved issues required for your intended use?",
            title="Review AFNI installation",
            details=details,
            confirmButtonText="Accept diagnostics",
            copyText="Copy reports",
        ):
            return None

        if self.readState() != state:
            raise RuntimeError("Installation state changed during diagnostic review.")

        # The user accepted these exact report bytes, not a report that changed
        # while the dialog was open.
        for record in reports:
            actual = pglExternalTool._fileIdentity(record["localPath"])
            expected = {key: record[key] for key in ("sha256", "size_bytes")}
            if actual != expected:
                raise ValueError("A verification report changed during review. Review the new report before accepting.")

        probe = pglAFNI(directory=str(self.root / "abin"))

        # Bypass the public pending-state guard: this is the coordinator's
        # explicit verification step, not an ordinary availability query.
        if not probe._checkAvailable("3dvolreg", cacheDirectory=stageDirectory):
            return None

        if self.readState() != state:
            raise RuntimeError("Installation state changed during executable verification.")

        updated = deepcopy(state)
        updated.update({
            "status": "verified",
            "verifiedAt": datetime.now(timezone.utc).isoformat(),
            "error": None,
            "verification": {
                "meaning": "Executable probes passed and the user accepted the diagnostic reports.",
                "reports": reports,
                "availability": deepcopy(probe.lastAvailability),
                "guiTests": "Not automatically verified by PGL.",
            },
        })

        temporary = self.directory / f".state-{uuid4().hex}.json"

        try:
            with temporary.open("x", encoding="utf-8") as target:
                json.dump(updated, target, sort_keys=True, indent=2, allow_nan=False)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary, self.statePath)
        finally:
            if temporary.exists(): temporary.unlink()

        pglMessages.message(
            f"AFNI executable checks passed and diagnostic review was recorded.\n"
            f"Executable directory: {self.root / 'abin'}"
        )
        return updated
    
################################################################
# MATLAB viewer access
################################################################
class pglMATLAB(pglExternalTool):
    """MATLAB installations, explicit validation, and the existing mlrVol viewer.

    Configuration supports named installation profiles with one saved default.

    Construction resolves the executable but does not launch MATLAB.
    validate() explicitly launches a short MATLAB batch command to establish
    runtime availability and report the actual version.

    The viewer remains a separate interactive operation, not a scientific
    batch invocation. It opens an independent copy of the supplied NIfTI.

    No automatic installation, license changes, PATH edits, or MATLAB startup
    edits are performed.
    """

    toolName = "matlab"
    toolLabel = "MATLAB"
    multipleInstallations = True
    resolvedLocationField = "executable"

    configurationFields = {
        "executable": {
            "type": "path",
            "default": "",
            "label": "MATLAB installation",
            "help": (
                "Choose a MATLAB .app installation on macOS, an installation "
                "root, or enter a full executable path. Discover finds local "
                "installations without launching MATLAB and lets you choose "
                "when several are found. Blank retains automatic discovery "
                "during validation. Validate checks only the displayed profile "
                "and may run startup code and check out a license."
            ),
            "hasSetButton": True,
            "buttonLabel": "Discover",
            "buttonFunction": "discoverInstallation",
        },
        "mglDirectory": {
            "type": "path",
            "default": "~/proj/mgl",
            "label": "mgl directory",
            "help": (
                "Local mgl checkout. New MATLAB sessions add genpath(directory) "
                "to their MATLAB path. Blank disables mgl path setup. "
                "Configuration and startup never download software."
            ),
        },
        "mrToolsDirectory": {
            "type": "path",
            "default": "~/proj/mrTools",
            "label": "mrTools directory",
            "help": (
                "Local mrTools checkout. New MATLAB sessions add genpath(directory) "
                "to their MATLAB path. Blank disables mrTools path setup. "
                "Configuration and startup never download software."
            ),
        },
    }

    @staticmethod
    def _findExecutable(executable=None):
        """Resolve MATLAB without launching it or changing configuration.

        An explicit installation root or executable is authoritative: an
        invalid path never falls back. On macOS, the .app bundle is
        the installation root. Existing executable paths remain valid.

        Automatic discovery:
            PATH first.
            If absent on macOS, /Applications/MATLAB*.app/bin/matlab.
            Multiple macOS candidates are rejected rather than version-sorted
            into an implicit selection.
        """
        import os
        import shutil
        import sys
        from pathlib import Path

        if executable is not None:
            text = os.fspath(executable)
            if (
                not isinstance(text, str) or not text.strip()
                or any(character in text for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("MATLAB executable must be a nonblank local path.")

            expanded = Path(text).expanduser()
            if not expanded.is_absolute():
                raise ValueError("Specify the full absolute path to the MATLAB installation or executable.")

            # A selected installation is authoritative. Do not fall
            # back to PATH if its executable is missing or unavailable.
            if expanded.is_dir():
                executableName = "matlab.exe" if sys.platform == "win32" else "matlab"
                candidate = expanded / "bin" / executableName
            else:
                # Preserve compatibility with explicitly configured executables.
                candidate = expanded

        else:
            discovered = shutil.which("matlab")
            candidate = Path(discovered).absolute() if discovered is not None else None

            if candidate is None and sys.platform == "darwin":
                candidates = [
                    path for path in sorted(Path("/Applications").glob("MATLAB*.app/bin/matlab"))
                    if path.is_file() and os.access(path, os.X_OK)
                ]

                if len(candidates) == 1:
                    candidate = candidates[0]
                elif len(candidates) > 1:
                    choices = "\n".join(str(path) for path in candidates)
                    raise ValueError(
                        "Multiple MATLAB installations were found. Configure a "
                        "profile with an explicit executable:\n" + choices
                    )

            if candidate is None:
                raise FileNotFoundError(
                    "MATLAB was not found. Configure its full executable path."
                )

        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise FileNotFoundError(f"MATLAB executable is unavailable: {candidate}")

        # Keep the invocation path, including a caller-selected symlink.
        # The command runner independently resolves and identifies its target.
        return candidate.absolute()

    def __init__(self, *, matlabExecutable=None, installation=None, mglDirectory=None, mrToolsDirectory=None):
        """Select an explicit executable, named profile, or saved default.

        Explicit executable and named installation are mutually exclusive.
        Does not launch MATLAB or establish license/runtime availability.

        Toolbox directories are captured from the selected profile. An explicit
        executable uses the saved default profile's toolbox preferences.
        Constructor directory overrides take precedence; "" disables a toolbox.
        Existing instances do not follow later configuration edits.
        """
        if matlabExecutable is not None and installation is not None:
            raise ValueError("Supply matlabExecutable or installation, not both.")

        if matlabExecutable is not None:
            selectedExecutable = matlabExecutable
            selectionSource = "explicit"
            selectedProfile = None

        else:
            configuration = type(self).getConfiguration(installation=installation)
            configured = configuration["executable"]
            selectedExecutable = configured if configured.strip() else None
            selectionSource = "profile" if installation is not None else ("saved" if selectedExecutable else "automatic")

            document = type(self)._readToolSettings(type(self)._toolSettingsPath())
            profiles = type(self)._getInstallationProfiles(document)
            selectedProfile = profiles["defaultInstallation"] if installation is None else installation

        # Resolve toolbox preferences without changing saved configuration.
        toolboxValues = (
            configuration if matlabExecutable is None
            else type(self).getConfiguration()
        )
        selectedToolboxes = {}
        import os

        for field, override in (
            ("mglDirectory", mglDirectory),
            ("mrToolsDirectory", mrToolsDirectory),
        ):
            value = toolboxValues[field] if override is None else os.fspath(override)
            if (
                not isinstance(value, str)
                or "://" in value or "::" in value
                or any(character in value for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError(f"{field} must be an ordinary local path or blank.")
            selectedToolboxes[field] = value

        try:
            executable = self._findExecutable(selectedExecutable)
        except (OSError, ValueError, TypeError) as error:
            status = "Configured executable unavailable" if selectedExecutable is not None else "Installation not configured"
            detail = str(error)
            if selectedExecutable is None:
                detail += " Install MATLAB from MathWorks if you do not have a licensed copy."
            raise self._setupError(status, detail) from error

        # Explicit executable path prevents the generic runner from applying
        # executable-directory defaults or resolving a different installation.
        super().__init__(executable=str(executable))
        self.configurationSource = selectionSource
        self.installation = selectedProfile
        self.lastResult = None
        self.mglDirectory = selectedToolboxes["mglDirectory"]
        self.mrToolsDirectory = selectedToolboxes["mrToolsDirectory"]

    # ========================================================================
    def _requireAvailable(self):
        """Verify the selected MATLAB has a working batch runtime."""
        report = self._validateConfiguration(configuration={"executable": self.executable}, timeout=120)
        if not report["available"]:
            detail = f"{report['diagnostic']} Check that this MATLAB installation can start and obtain a license."
            raise self._setupError("Not verified", detail, commands=("pglMATLAB.validate(timeout=120)",))

    # ========================================================================
    @classmethod
    def _validateConfiguration(cls, *, configuration=None, timeout=10.0, cacheDirectory=None):
        """Probe the selected MATLAB runtime and return a common tool report.

        Launches MATLAB with -batch and a fixed version-printing expression.
        This can initialize MATLAB, run startup.m, and check out a license.

        timeout is a subprocess deadline. MATLAB startup may need substantially
        longer than the generic 10-second tool default; explicitly request a
        suitable timeout when validating MATLAB installations.

        Probe stdout/stderr and executable identity use the existing command
        runner. No source paths are interpolated into MATLAB code.

        An executable that exists but cannot run is not reported as available.
        Missing configuration/runtime failures are returned as status records.
        KeyboardInterrupt and SystemExit propagate.
        """
        import math

        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite.")

        configuration = cls.getConfiguration() if configuration is None else _copyProvenance(configuration)
        settings = cls._settingsFromValues(configuration)

        report = {
            "toolName": cls.toolName,
            "label": cls.toolLabel,
            "status": "Unavailable",
            "available": False,
            "version": None,
            "location": None,
            "diagnostic": None,
            "details": {},
        }
        result = None

        try:
            configured = settings.executable
            executable = cls._findExecutable(configured if configured.strip() else None)
            report["location"] = str(executable)

            # Generic runner with an explicit path: do not consult another
            # profile or silently resolve another MATLAB during this probe.
            runner = pglExternalTool(executable=str(executable))
            result = runner._runCommand(
                arguments=[
                    "-batch",
                    "fprintf('PGL_MATLAB_VERSION:%s\\n',version); "
                    "fprintf('PGL_MATLAB_RELEASE:%s\\n',version('-release'));",
                ],
                timeout=timeout,
                cacheDirectory=cacheDirectory,
            )

            # Scan incrementally: startup messages may precede the markers.
            # Bound diagnostic processing rather than loading arbitrary logs.
            found = {}
            with result.stdoutPath.open("rb") as source:
                remaining = 4 * 1024 * 1024
                while remaining > 0:
                    line = source.readline(min(65536, remaining))
                    if not line: break
                    remaining -= len(line)
                    text = line.decode("utf-8", errors="replace").strip()

                    for marker, field in (
                        ("PGL_MATLAB_VERSION:", "version"),
                        ("PGL_MATLAB_RELEASE:", "release"),
                    ):
                        if text.startswith(marker):
                            value = text[len(marker):].strip()
                            if not value or field in found:
                                raise ValueError("MATLAB returned empty or repeated version markers.")
                            found[field] = value

            if set(found) != {"version", "release"}:
                raise ValueError("MATLAB exited successfully without the expected version report.")

            report["status"] = "Available"
            report["available"] = True
            report["version"] = f"{found['release']} — {found['version']}"
            report["details"] = {
                "release": found["release"],
                "version": found["version"],
                "probe": result.provenance,
            }

        except Exception as error:
            if isinstance(error, pglToolExecutionError):
                result = error.result

            report["diagnostic"] = f"{type(error).__name__}: {error}"
            if result is not None:
                report["details"] = {"probe": result.provenance}

        return _copyProvenance(report)


    def viewer(self, inputImage, *, mlrDirectory=None, cacheDirectory=None, timeout=None):
        """Open an independent NIfTI copy through this persistent Engine.

        Lazily starts MATLAB without desktop. Later calls reuse the session.
        When this Python kernel has no MATLAB Engine, mlrVol opens in its own
        MATLAB process (the configured executable) that exits when the window
        closes; the result then includes that process and its logPath.
        mlrDirectory optionally adds the directory containing mlrVol.m.
        Other mrTools dependencies must already be configured.

        Image copies and command logs are retained. No source file is edited.
        Returns a dictionary containing this tool and retained viewer paths,
        not a subprocess launcher. Errors propagate with diagnostics retained.

        timeout limits waiting for each Engine call, not image copying/startup.
        If a call times out, use waitForResult(); do not repeat viewer() blindly.
        """
        import shutil
        from pathlib import Path

        self._requireInteractiveContext()
        self._checkEngineTimeout(timeout)
        if self._sessionState()["pendingCall"] is not None:
            raise RuntimeError("A MATLAB call is pending; use waitForResult() first.")

        source = Path(inputImage).expanduser().resolve()
        if not source.is_file() or not source.name.lower().endswith((".nii", ".nii.gz")):
            raise ValueError("inputImage must be an existing local .nii or .nii.gz file.")

        mlrPath = None
        if mlrDirectory is not None:
            mlrPath = Path(mlrDirectory).expanduser().resolve()
            if not (mlrPath / "mlrVol.m").is_file():
                raise ValueError("mlrDirectory must contain mlrVol.m.")

        from .pglMessages import pglMessages

        # Without the MATLAB Engine in this kernel, run mlrVol in its own MATLAB.
        try:
            self.startSession(cacheDirectory=cacheDirectory)
            hasEngine = True
        except ModuleNotFoundError as error:
            if error.name not in ("matlab", "matlab.engine"): raise
            hasEngine = False

        directory = self._newMatlabDirectory("pgl-mlrvol-", cacheDirectory)
        viewerImage = directory / source.name

        pglMessages.message(
            f"Creating independent viewer copy: {viewerImage}\n"
            "The acquisition file will not be passed to mlrVol."
        )
        shutil.copyfile(source, viewerImage)

        if not hasEngine:
            pglMessages.message("This Python kernel has no MATLAB Engine. Opening mlrVol through the configured MATLAB executable.")
            result = self._launchMlrVol(viewerImage, mlrDirectory=mlrPath, timeout=120 if timeout is None else timeout)
            self.lastViewer = {"tool": self, "viewerImage": viewerImage, "workingDirectory": directory, **result}
            pglMessages.message(f"Opened mlrVol. Viewer copy retained: {viewerImage}")
            return dict(self.lastViewer)

        if mlrPath is not None:
            self.feval("addpath", str(mlrPath), nargout=0, timeout=timeout)
        implementation = self.feval("which", "mlrVol", nargout=1, timeout=timeout)
        if not implementation:
            raise RuntimeError(
                f"mlrVol is not on MATLAB's path. Viewer copy retained: {viewerImage}"
            )

        pglMessages.message(f"Using mlrVol: {implementation}")
        self.feval("mlrVol", str(viewerImage), nargout=0, timeout=timeout)
        self.feval("drawnow", nargout=0, timeout=timeout)

        self.lastViewer = {
            "tool": self,
            "viewerImage": viewerImage,
            "workingDirectory": directory,
            "mlrVol": implementation,
        }
        pglMessages.message(
            f"mlrVol call completed. Viewer copy retained: {viewerImage}"
        )
        return dict(self.lastViewer)

    @staticmethod
    def _discoverInstallations():
        """List usable local candidates without launching MATLAB.

        Search PATH and, on macOS, /Applications/MATLAB*.app.
        Preserve distinct installations; deduplicate identical resolved targets.
        Sorting is for presentation, never an implicit installation choice.
        """
        import os
        import shutil
        import sys
        from pathlib import Path

        candidates = []
        discovered = shutil.which("matlab")
        if discovered is not None:
            candidates.append(Path(discovered).absolute())
        if sys.platform == "darwin":
            candidates.extend(sorted(Path("/Applications").glob("MATLAB*.app/bin/matlab")))

        results = []
        seen = set()
        for candidate in candidates:
            if not candidate.is_file() or not os.access(candidate, os.X_OK):
                continue
            identity = str(candidate.resolve())
            if identity in seen: continue
            seen.add(identity)

            root = candidate.parent.parent
            location = (
                root if candidate.parent.name == "bin"
                and root.name.lower().endswith(".app")
                else candidate
            )
            results.append(str(location.absolute()))

        return sorted(results)

    @staticmethod
    def _inspectEngineInstallation(executable):
        """Inspect the supported bundled Engine recipe without executing it.

        Initial supported recipe: MATLAB R2025a / matlabengine 25.1.
        Checks Python version, native architecture, installation layout,
        and literal version declarations in the supplied setup.py.

        Does not import matlab.engine, run setup.py, launch MATLAB, install
        packages, or write files. Symlinked launchers outside the installation
        must be replaced by an explicit installation selection.
        """
        import ast
        import hashlib
        import platform
        import struct
        import sys
        import xml.etree.ElementTree as ET
        from pathlib import Path

        executable = Path(executable).expanduser().absolute()
        expectedName = "matlab.exe" if sys.platform == "win32" else "matlab"
        if executable.name != expectedName or executable.parent.name != "bin":
            raise ValueError(
                "Engine installation requires the MATLAB installation root "
                "or its bin/matlab executable, not an external launcher alias."
            )

        root = executable.parent.parent.resolve()
        if not executable.is_file():
            raise FileNotFoundError(executable)

        # Do not install against a root whose launcher redirects elsewhere.
        if executable.resolve() != (root / "bin" / expectedName).resolve():
            raise ValueError("MATLAB launcher does not belong to the selected root.")

        versionPath = root / "VersionInfo.xml"
        with versionPath.open("rb") as source:
            versionBytes = source.read(1024 * 1024 + 1)
        if len(versionBytes) > 1024 * 1024:
            raise ValueError("MATLAB version metadata exceeds 1 MiB.")
        versionInfo = ET.fromstring(versionBytes)
        release = (versionInfo.findtext("release") or "").strip()
        matlabVersion = (versionInfo.findtext("version") or "").strip()
        if release != "R2025a":
            raise ValueError(
                f"Bundled Engine installation currently supports the inspected "
                f"R2025a recipe only; selected release is {release!r}."
            )

        sourceDirectory = root / "extern" / "engines" / "python"
        setupPath = sourceDirectory / "setup.py"
        with setupPath.open("rb") as source:
            setupBytes = source.read(1024 * 1024 + 1)
        if len(setupBytes) > 1024 * 1024:
            raise ValueError("Engine setup.py exceeds 1 MiB.")
        setupTree = ast.parse(setupBytes, filename=str(setupPath))

        supportedDeclarations = [
            ast.literal_eval(node.value)
            for node in setupTree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "_supported_versions"
                for target in node.targets
            )
        ]
        if len(supportedDeclarations) != 1:
            raise ValueError("Could not identify the bundled Engine's supported Python versions.")

        supportedVersions = supportedDeclarations[0]
        if (
            type(supportedVersions) is not list
            or not all(isinstance(value, str) for value in supportedVersions)
        ):
            raise ValueError("Invalid bundled Python-version declaration.")

        setupCalls = [
            node for node in ast.walk(setupTree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "setup"
        ]
        if len(setupCalls) != 1:
            raise ValueError("Expected one bundled Engine setup() declaration.")

        literalMetadata = {}
        for keyword in setupCalls[0].keywords:
            if keyword.arg in ("name", "version"):
                literalMetadata[keyword.arg] = ast.literal_eval(keyword.value)
        if literalMetadata != {"name": "matlabengine", "version": "25.1"}:
            raise ValueError("Bundled Engine metadata differs from the inspected 25.1 recipe.")

        pythonVersion = f"{sys.version_info.major}.{sys.version_info.minor}"
        if pythonVersion not in supportedVersions:
            raise ValueError(
                f"Engine 25.1 supports Python {supportedVersions}; "
                f"this interpreter is Python {pythonVersion}."
            )
        if struct.calcsize("P") * 8 != 64:
            raise ValueError("This Engine installation requires 64-bit Python.")

        system = platform.system()
        machine = platform.machine().lower()
        architecture = {
            ("Darwin", "arm64"): "maca64",
            ("Darwin", "x86_64"): "maci64",
            ("Linux", "x86_64"): "glnxa64",
            ("Windows", "amd64"): "win64",
            ("Windows", "x86_64"): "win64",
        }.get((system, machine))
        if architecture is None:
            raise ValueError(f"Unsupported MATLAB/Python architecture: {system}/{machine}.")

        requiredDirectories = (
            root / "bin" / architecture,
            root / "extern" / "bin" / architecture,
            sourceDirectory / "dist" / "matlab" / "engine" / architecture,
        )
        for directory in requiredDirectories:
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Required {architecture} MATLAB/Engine directory is missing: {directory}"
                )

        if not (sourceDirectory / "pyproject.toml").is_file():
            raise FileNotFoundError("Bundled Engine pyproject.toml is missing.")

        return {
            "matlabRoot": str(root),
            "matlabRelease": release,
            "matlabVersion": matlabVersion,
            "engineVersion": "25.1",
            "sourceDirectory": str(sourceDirectory),
            "architecture": architecture,
            "pythonExecutable": sys.executable,
            "pythonVersion": pythonVersion,
            "setupSHA256": hashlib.sha256(setupBytes).hexdigest(),
            "versionInfoSHA256": hashlib.sha256(versionBytes).hexdigest(),
        }

    def install(self, *, timeout=None, cacheDirectory=None):
        """Install the selected MATLAB's bundled Engine into current Python.

        Initial support: the inspected R2025a/Engine 25.1 recipe.
        Existing Engine distributions are not replaced automatically.

        Uses pip against the original bundled source location because setup.py
        derives native-library paths from that location. Pip can create/update
        build and metadata files beneath the MATLAB installation.

        Explicit confirmation precedes filesystem/package changes.
        Uses --no-deps and --no-build-isolation: required pip/setuptools/wheel
        must already be installed. No automatic dependency repair, sudo,
        MATLAB installation, license changes, or startup edits.

        Retains PGL command logs, approval/inspection records, and pip's
        --no-clean build artifacts. No PGL automatic deletion occurs.

        After pip succeeds, a fresh Python process imports the Engine and
        checks its version and installation paths. It never starts MATLAB.
        Import success does not establish MATLAB runtime/license availability.

        Returns the pip result on successful installation and import check.
        Returns None on cancellation/refusal/ordinary failure.
        KeyboardInterrupt and SystemExit propagate.

        A pip failure is not a transaction rollback; inspect retained logs.
        Restart the notebook kernel after successful installation.
        """
        import importlib.metadata
        import json
        import math
        import os
        import re
        import shlex
        import sys
        import tempfile
        from pathlib import Path
        from uuid import uuid4

        from .pglDialog import pglDialogs
        from .pglMessages import pglMessages

        recorder = getExecutionRecorder()
        if recorder is not None and recorder.actionID is not None:
            raise RuntimeError("Install the MATLAB Engine before running scientific actions.")

        if timeout is not None and (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout) or timeout <= 0
        ):
            raise ValueError("timeout must be positive and finite, or None.")

        self.lastInstallationResults = []
        self.lastEngineInstallation = None
        self.lastResult = None
        workDirectory = None

        def installedEngines():
            records = []
            for distribution in importlib.metadata.distributions():
                name = distribution.metadata.get("Name", "")
                normalized = re.sub(r"[-_.]", "", name).lower()
                if normalized in ("matlabengine", "matlabengineforpython"):
                    records.append({"name": name, "version": distribution.version})
            return records

        try:
            plan = self._inspectEngineInstallation(self.executable)
            existing = installedEngines()
            if existing:
                pglMessages.warning(
                    "A MATLAB Engine distribution is already installed in this "
                    f"Python environment: {existing}\n"
                    "No packages were changed. Validate its compatibility before "
                    "deciding whether replacement is necessary."
                )
                return None

            # Do not offer to install into a kernel that already imported an
            # unregistered/manual Engine checkout.
            if any(
                name == "matlab.engine" or name.startswith("matlab.engine.")
                for name in sys.modules
            ):
                raise RuntimeError(
                    "MATLAB Engine code is already imported in this kernel. "
                    "Restart the kernel before installing."
                )

            prerequisites = {}
            for name in ("pip", "setuptools", "wheel"):
                try:
                    prerequisites[name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    raise RuntimeError(
                        f"Required build dependency {name!r} is not installed. "
                        "Install it explicitly in this Python environment first."
                    ) from None

            # The inspected pyproject.toml requires setuptools >= 42.
            match = re.match(r"(\d+)", prerequisites["setuptools"])
            if match is None or int(match.group(1)) < 42:
                raise RuntimeError("The bundled Engine requires setuptools >= 42.")

            cacheRoot = None
            if cacheDirectory is not None:
                value = os.fspath(cacheDirectory)
                if (
                    not isinstance(value, str) or not value.strip()
                    or "://" in value or "::" in value
                    or any(character in value for character in ("\x00", "\n", "\r"))
                ):
                    raise ValueError("cacheDirectory must be an ordinary local path.")
                cacheRoot = Path(value).expanduser().absolute()

            sourceDirectory = Path(plan["sourceDirectory"])
            pipArguments = [
                "-m", "pip", "--isolated", "install",
                "--no-index", "--no-deps", "--no-build-isolation",
                "--no-clean", "--disable-pip-version-check",
                str(sourceDirectory),
            ]
            commandText = shlex.join([sys.executable, *pipArguments])
            details = (
                f"MATLAB: {plan['matlabRoot']}\n"
                f"Release: {plan['matlabRelease']} ({plan['matlabVersion']})\n"
                f"Engine: {plan['engineVersion']}\n"
                f"Architecture: {plan['architecture']}\n\n"
                f"Python: {sys.executable}\n"
                f"Python version: {plan['pythonVersion']}\n"
                f"Build dependencies: {prerequisites}\n\n"
                f"Bundled source / working directory:\n{sourceDirectory}\n\n"
                f"Command:\n{commandText}\n\n"
                "This executes MathWorks' bundled setup/build code. Pip may "
                "create or update build and metadata files inside the selected "
                "MATLAB installation, and installs the Engine into the Python "
                "environment shown above.\n\n"
                "No network package downloads, dependency installation, sudo, "
                "MATLAB launch, or license changes are requested.\n\n"
                "After installation, a fresh Python process will import the "
                "Engine and inspect its installation paths without starting MATLAB.\n\n"
                "Installation is not transactional. On failure, inspect retained "
                "files/logs before retrying. Restart the notebook kernel afterward."
            )
            pglMessages.print(details)
            if not pglDialogs.confirm(
                "Install the bundled MATLAB Engine into this Python environment?",
                title="Install MATLAB Engine",
                details=details,
                confirmButtonText="Install Engine",
                copyText="Copy installation plan",
            ):
                return None

            # Recheck after approval, before pip can change the environment.
            if self._inspectEngineInstallation(self.executable) != plan:
                raise RuntimeError("MATLAB installation metadata changed during approval.")
            if installedEngines():
                raise RuntimeError("An Engine distribution appeared during approval; installation stopped.")

            if cacheRoot is not None: cacheRoot.mkdir(parents=True, exist_ok=True)
            workDirectory = Path(tempfile.mkdtemp(
                prefix="pgl-matlab-engine-install-",
                dir=None if cacheRoot is None else str(cacheRoot),
            ))
            (workDirectory / "approved-plan.txt").write_text(details, encoding="utf-8")
            (workDirectory / "inspection.json").write_text(
                json.dumps(plan, indent=2, allow_nan=False), encoding="utf-8",
            )
            self.lastEngineInstallation = {
                **plan,
                "status": "installing",
                "logDirectory": str(workDirectory),
            }

            runner = pglExternalTool(executable=sys.executable)

            def runStep(arguments, *, cwd, deadline):
                try:
                    result = runner._runCommand(
                        arguments=arguments,
                        cwd=cwd,
                        timeout=deadline,
                        cacheDirectory=workDirectory,
                        streamOutput=True,
                    )
                except pglToolExecutionError as error:
                    self.lastResult = error.result
                    self.lastInstallationResults.append(error.result)
                    raise
                self.lastResult = result
                self.lastInstallationResults.append(result)
                return result

            pglMessages.print(
                f"Installing MATLAB Engine {plan['engineVersion']} into {sys.executable}",
                emphasize=True,
            )
            pipResult = runStep(pipArguments, cwd=sourceDirectory, deadline=timeout)
            pipResult.saveProvenance(workDirectory / "pip-provenance.json")

            marker = "PGL_ENGINE_IMPORT_" + uuid4().hex + ":"
            importProbe = r"""
import importlib.metadata
import json
import sys
from pathlib import Path

expectedRoot = Path(sys.argv[1]).resolve()
expectedVersion = sys.argv[2]
expectedArchitecture = sys.argv[3]
marker = sys.argv[4]

import matlab.engine

actualVersion = importlib.metadata.version("matlabengine")
if actualVersion != expectedVersion:
    raise RuntimeError("Installed Engine version differs from the selected bundle.")

modulePath = Path(matlab.engine.__file__).resolve()
archPath = modulePath.parent / "_arch.txt"
lines = [
    line.strip() for line in archPath.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
if len(lines) != 4:
    raise RuntimeError("Unexpected installed Engine architecture metadata.")

expectedPaths = [
    expectedRoot / "bin" / expectedArchitecture,
    expectedRoot / "extern" / "engines" / "python" / "dist" / "matlab" / "engine" / expectedArchitecture,
    expectedRoot / "extern" / "bin" / expectedArchitecture,
]
if lines[0] != expectedArchitecture:
    raise RuntimeError("Installed Engine architecture differs from the plan.")
if [Path(value).resolve() for value in lines[1:]] != [
    value.resolve() for value in expectedPaths
]:
    raise RuntimeError("Installed Engine library paths identify another installation.")

record = {
    "engineVersion": actualVersion,
    "modulePath": str(modulePath),
    "architecture": lines[0],
    "matlabRoot": str(expectedRoot),
    "nativeModulePath": getattr(matlab.engine.pythonengine, "__file__", None),
    "matlabStarted": False,
}
print(marker + json.dumps(record, allow_nan=False), flush=True)
"""
            pglMessages.print(
                "Checking the installed Engine import without launching MATLAB…",
                emphasize=True,
            )
            probeResult = runStep(
                [
                    "-I", "-c", importProbe,
                    plan["matlabRoot"], plan["engineVersion"],
                    plan["architecture"], marker,
                ],
                cwd=workDirectory,
                deadline=60.0,
            )
            probeResult.saveProvenance(workDirectory / "import-provenance.json")

            with probeResult.stdoutPath.open("rb") as source:
                output = source.read(1024 * 1024 + 1)
            if len(output) > 1024 * 1024:
                raise ValueError("Engine import-check output exceeds 1 MiB.")
            reports = [
                line[len(marker):]
                for line in output.decode("utf-8", errors="replace").splitlines()
                if line.startswith(marker)
            ]
            if len(reports) != 1:
                raise ValueError("Engine import check did not return one identifiable report.")

            importReport = _copyProvenance(json.loads(reports[0]))
            if type(importReport) is not dict or importReport.get("matlabStarted") is not False:
                raise ValueError("Invalid Engine import-check report.")

            self.lastEngineInstallation.update({
                "status": "installedImportVerified",
                "importCheck": importReport,
            })
            (workDirectory / "result.json").write_text(
                json.dumps(self.lastEngineInstallation, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            pglMessages.print(
                "MATLAB Engine installation and isolated import check succeeded.\n"
                f"MATLAB: {plan['matlabRoot']}\n"
                f"Python: {sys.executable}\n"
                f"Retained diagnostics: {workDirectory}\n\n"
                "Restart the notebook kernel before using the Engine.\n"
                "MATLAB runtime/license availability was not tested by this install.",
                emphasize=True,
            )
            return pipResult

        except Exception as error:
            if self.lastEngineInstallation is not None:
                self.lastEngineInstallation.update({
                    "status": "failed",
                    "diagnostic": f"{type(error).__name__}: {error}",
                })
            location = str(workDirectory) if workDirectory is not None else "(no installation workspace created)"
            pglMessages.warning(
                f"MATLAB Engine installation was not completed: "
                f"{type(error).__name__}: {error}\n"
                f"Retained diagnostics: {location}\n"
                "No automatic cleanup or rollback was performed. "
                "If pip ran, inspect the environment before retrying."
            )
            return None

    def _sessionState(self):
        """Return instance-owned runtime state; construction remains non-launching."""
        state = self.__dict__.get("_matlabSession")
        if state is None:
            state = {
                "engine": None,
                "startupFuture": None,
                "pendingCall": None,
                "validated": False,
                "directory": None,
                "identity": None,
                "desktopRequested": False,
                "lastError": None,
            }
            self._matlabSession = state
        return state

    @staticmethod
    def _requireInteractiveContext():
        """Do not silently bypass scientific-action provenance."""
        recorder = getExecutionRecorder()
        if recorder is not None and recorder.actionID is not None:
            raise RuntimeError(
                "Interactive MATLAB Engine calls are not scientific-action "
                "adapters. Run them outside the recorded action."
            )

    @staticmethod
    def _checkEngineTimeout(timeout):
        import math

        if timeout is not None and (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout) or timeout <= 0
        ):
            raise ValueError("timeout must be positive and finite, or None.")

    @staticmethod
    def _newMatlabDirectory(prefix, cacheDirectory=None):
        """Create a retained local diagnostic directory."""
        import os
        import tempfile
        from pathlib import Path

        root = None
        if cacheDirectory is not None:
            text = os.fspath(cacheDirectory)
            if (
                not isinstance(text, str) or not text.strip()
                or "://" in text or "::" in text
                or any(character in text for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("cacheDirectory must be an ordinary local path.")
            root = Path(text).expanduser().absolute()
            root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(
            prefix=prefix, dir=None if root is None else str(root),
        ))

    def _loadSelectedEngine(self):
        """Import Engine lazily and reject a different bound installation.

        This initial implementation requires the installed Engine package to
        identify the selected MATLAB root. It never switches packages, edits
        PATH, or redirects another imported Engine to satisfy a profile.
        """
        import importlib
        import sys
        from pathlib import Path

        executable = Path(self.executable).expanduser().absolute()
        expectedName = "matlab.exe" if sys.platform == "win32" else "matlab"
        if executable.name != expectedName or executable.parent.name != "bin":
            raise ValueError(
                "Select the MATLAB installation or its bin/matlab executable "
                "for Engine use; external launcher aliases are unsupported."
            )
        selectedRoot = executable.parent.parent.resolve()
        engineModule = importlib.import_module("matlab.engine")

        archPath = Path(engineModule.__file__).resolve().parent / "_arch.txt"
        lines = [
            line.strip()
            for line in archPath.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(lines) != 4 or Path(lines[1]).resolve().parent.parent != selectedRoot:
            raise RuntimeError(
                "The installed Python Engine is bound to a different MATLAB "
                "installation. No MATLAB was started. Use a compatible Python "
                "environment; this method does not replace Engine packages."
            )
        return engineModule, selectedRoot

    def startSession(self, *, desktop=False, timeout=120.0, cacheDirectory=None):
        """Start or reuse this instance's Engine-owned MATLAB.

        Starts without the desktop by default; ordinary graphics remain usable.
        An already connected and initialized session is reused.
        Initial setup adds configured mgl/mrTools directories using genpath.
        Missing configured directories stop setup; the Engine remains retained
        for diagnostics and explicit shutdown.

        A startup timeout limits waiting, not the underlying launch. Its future
        remains retained. Call startSession() again to wait for that SAME launch.

        Failed/unresponsive sessions are not silently replaced.
        Closing Python can close Engine-owned MATLAB, including its desktop.
        """
        import json
        from uuid import uuid4

        self._requireInteractiveContext()
        self._checkEngineTimeout(timeout)
        if type(desktop) is not bool:
            raise TypeError("desktop must be Boolean.")

        state = self._sessionState()
        if state["pendingCall"] is not None:
            raise RuntimeError("A MATLAB call is pending. Use waitForResult() first.")

        if state["engine"] is None:
            if state["startupFuture"] is None:
                engineModule, selectedRoot = self._loadSelectedEngine()
                directory = self._newMatlabDirectory("pgl-matlab-session-", cacheDirectory)
                state["directory"] = directory
                state["selectedRoot"] = str(selectedRoot)
                state["desktopRequested"] = desktop
                (directory / "selection.json").write_text(
                    json.dumps({
                        "executable": self.executable,
                        "installation": self.installation,
                        "matlabRoot": str(selectedRoot),
                        "desktopRequested": desktop,
                    }, indent=2),
                    encoding="utf-8",
                )
                options = "-desktop" if desktop else "-nodesktop"
                state["startupFuture"] = engineModule.start_matlab(
                    options, background=True,
                )

            try:
                engine = state["startupFuture"].result(timeout=timeout)
                if engine is None:
                    raise RuntimeError(
                        "Engine startup returned no handle. Its future is retained; "
                        "do not assume the launch was cancelled."
                    )
                state["engine"] = engine
                state["startupFuture"] = None
            except BaseException as error:
                state["lastError"] = f"{type(error).__name__}: {error}"
                raise

        if not state["validated"]:
            # Use normal tracked calls for identity checks too. If one times
            # out, waitForResult() completes it before startSession() is retried.
            actualRoot = self._engineCall("matlabroot", (), {}, 1, timeout)
            from pathlib import Path

            if Path(actualRoot).resolve() != Path(state["selectedRoot"]).resolve():
                state["lastError"] = "Running MATLAB differs from the selected installation."
                raise RuntimeError(
                    state["lastError"] + " The handle is retained for explicit shutdown."
                )

            version = self._engineCall("version", (), {}, 1, timeout)
            release = self._engineCall("version", ("-release",), {}, 1, timeout)
            state["identity"] = {
                "matlabRoot": actualRoot,
                "version": version,
                "release": release,
            }
            toolboxReport = self._configureToolboxPaths(timeout=timeout)
            state["toolboxPaths"] = toolboxReport
            (state["directory"] / ("toolbox-paths-" + uuid4().hex + ".json")).write_text(
                json.dumps(toolboxReport, indent=2), encoding="utf-8",
            )
            state["validated"] = True
            state["lastError"] = None
            (state["directory"] / "identity.json").write_text(
                json.dumps(state["identity"], indent=2), encoding="utf-8",
            )

        if desktop and not state["desktopRequested"]:
            self.showDesktop(timeout=timeout)
        return self

    def _engineCall(self, functionName, arguments, keywords, nargout, timeout):
        """Submit one tracked call and wait without losing timed-out work.

        Arguments/results are not automatically serialized. stdout/stderr and
        command identity are retained; Engine output is buffered in StringIO
        while the call runs. Avoid using this interactive API for huge logs.
        """
        import io
        import json

        self._requireInteractiveContext()
        self._checkEngineTimeout(timeout)
        if not isinstance(functionName, str) or not functionName.strip():
            raise ValueError("functionName must be a nonblank string.")
        if type(nargout) is not int or nargout < 0:
            raise ValueError("nargout must be a nonnegative integer.")
        if any(key in keywords for key in ("background", "async", "stdout", "stderr")):
            raise ValueError(
                "Session calls manage their own futures and logs. "
                "Use timeout and waitForResult(), not Engine background/stream overrides."
            )

        state = self._sessionState()
        if state["engine"] is None:
            raise RuntimeError("Start the MATLAB session first.")
        if state["pendingCall"] is not None:
            raise RuntimeError(
                "A MATLAB call is still pending. Use waitForResult(); "
                "the previous command will not be submitted again."
            )

        directory = self._newMatlabDirectory("call-", state["directory"])
        stdout = io.StringIO()
        stderr = io.StringIO()
        metadata = {
            "function": functionName,
            "nargout": nargout,
            "status": "submitting",
            "argumentsRecorded": False,
        }
        (directory / "call.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8",
        )
        try:
            future = state["engine"].feval(
                functionName, *arguments, nargout=nargout, background=True,
                stdout=stdout, stderr=stderr, **keywords,
            )
        except BaseException as error:
            metadata.update({
                "status": "submissionFailed",
                "diagnostic": f"{type(error).__name__}: {error}",
            })
            (directory / "call.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8",
            )
            (directory / "stdout.log").write_text(stdout.getvalue(), encoding="utf-8")
            (directory / "stderr.log").write_text(stderr.getvalue(), encoding="utf-8")
            state["lastError"] = metadata["diagnostic"]
            raise

        state["pendingCall"] = {
            "future": future, "stdout": stdout, "stderr": stderr,
            "directory": directory, "metadata": metadata,
        }
        return self.waitForResult(timeout=timeout)

    def waitForResult(self, *, timeout=None):
        """Wait for the already submitted call; never resubmit it.

        Timeout/interruption preserves the future and captured output.
        A completed MATLAB error clears the pending call but not the session.
        No automatic restart, cancellation, or retry occurs.
        """
        import json

        self._requireInteractiveContext()
        self._checkEngineTimeout(timeout)
        state = self._sessionState()
        pending = state["pendingCall"]
        if pending is None:
            raise RuntimeError("No MATLAB call is pending.")

        metadata = pending["metadata"]
        try:
            result = pending["future"].result(timeout=timeout)
        except BaseException as error:
            metadata.update({
                "status": "waitingOrInterrupted",
                "diagnostic": f"{type(error).__name__}: {error}",
            })
            state["lastError"] = metadata["diagnostic"]
            # Only a completed ordinary exception establishes that this
            # invocation no longer needs waiting. Interrupts remain conservative.
            if isinstance(error, Exception):
                try:
                    done = pending["future"].done()
                except Exception:
                    done = False
                if done:
                    metadata["status"] = "failed"
                    state["pendingCall"] = None
            raise
        else:
            metadata["status"] = "success"
            metadata.pop("diagnostic", None)
            state["pendingCall"] = None
            state["lastError"] = None
            return result
        finally:
            directory = pending["directory"]
            (directory / "stdout.log").write_text(
                pending["stdout"].getvalue(), encoding="utf-8",
            )
            (directory / "stderr.log").write_text(
                pending["stderr"].getvalue(), encoding="utf-8",
            )
            (directory / "call.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8",
            )

    def feval(self, functionName, *arguments, nargout=1, timeout=None, **keywords):
        """Call a MATLAB function in this instance's persistent session.

        Lazily starts MATLAB when no session exists. MATLAB errors propagate.
        Use timeout followed by waitForResult() for a long-running call.
        After a timeout, do not resubmit the command.
        """
        self._requireInteractiveContext()
        state = self._sessionState()
        if state["pendingCall"] is not None:
            raise RuntimeError("A MATLAB call is pending; use waitForResult().")
        if not state["validated"]:
            self.startSession()
        return self._engineCall(functionName, arguments, keywords, nargout, timeout)

    def eval(self, code, *, nargout=0, timeout=None):
        """Evaluate explicitly supplied MATLAB code in the persistent session.

        This is an intentional code-execution interface. Do not interpolate
        untrusted filenames into code; pass values using feval() instead.
        """
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be a nonblank MATLAB expression.")
        return self.feval("eval", code, nargout=nargout, timeout=timeout)

    def showDesktop(self, *, timeout=60.0):
        """Open the desktop in the same Engine-owned MATLAB."""
        self._requireInteractiveContext()
        state = self._sessionState()
        if not state["validated"]:
            self.startSession()
        result = self._engineCall("desktop", (), {}, 0, timeout)
        state["desktopRequested"] = True
        return result

    def shutdown(self):
        """Explicitly close this instance's Engine-owned MATLAB.

        Refuses shutdown while a tracked call/startup is pending. Complete it
        first rather than silently discarding unknown work.
        No output/image/log files are deleted.

        This instance creates ordinary, unshared Engine sessions. Manually
        sharing or otherwise changing their lifecycle through eval/feval is
        outside this ownership contract.
        """
        self._requireInteractiveContext()
        state = self._sessionState()
        if state["startupFuture"] is not None or state["pendingCall"] is not None:
            raise RuntimeError(
                "MATLAB startup or a call is pending. Complete that operation "
                "before shutdown; no automatic cancellation was attempted."
            )
        if state["engine"] is None:
            return False

        # Retain the handle if shutdown fails; never claim a verified exit.
        state["engine"].quit()
        state["engine"] = None
        state["validated"] = False
        state["desktopRequested"] = False
        state["lastError"] = None
        return True

    def status(self=None, *, verbose=False, configFile=None, printOutput=True):
        """Report saved installation checks or this instance's session state.

        pglMATLAB.status(): saved profile observations, as before.
        matlab.status(): this object's selection and local session state.

        Does not launch MATLAB or send it a command. A retained Engine handle
        is not proof the process is currently responsive. Desktop reporting
        describes this wrapper's requests, not externally changed visibility.
        """
        if self is None:
            return pglExternalTool.status.__func__(
                pglMATLAB, verbose=verbose, configFile=configFile,
                printOutput=printOutput,
            )
        if configFile is not None:
            raise ValueError(
                "Instance status describes its existing selection; "
                "use pglMATLAB.status(configFile=...) for saved profiles."
            )
        if type(verbose) is not bool or type(printOutput) is not bool:
            raise TypeError("verbose and printOutput must be Boolean.")

        state = self._sessionState()
        sessionStatus = (
            "Startup pending" if state["startupFuture"] is not None else
            "Call pending" if state["pendingCall"] is not None else
            "Connected handle retained" if state["engine"] is not None else
            "No connected session"
        )
        report = {
            "toolName": "matlab",
            "installation": self.installation,
            "executable": self.executable,
            "session": sessionStatus,
            "identity": state["identity"],
            "identityChecked": state["validated"],
            "desktopRequested": state["desktopRequested"],
            "desktopVisibility": "Not inspected",
            "currentResponsiveness": "Not inspected",
            "toolboxConfiguration": {
                "mglDirectory": self.mglDirectory,
                "mrToolsDirectory": self.mrToolsDirectory,
            },
            "lastToolboxPathSetup": state.get("toolboxPaths"),
            "lastError": state["lastError"],
            "logDirectory": (
                None if state["directory"] is None else str(state["directory"])
            ),
        }
        if printOutput:
            from .pglMessages import pglMessages

            identity = state["identity"] or {}
            pglMessages.print(
                f"MATLAB: {self.executable}\n"
                f"Installation: {self.installation or '(explicit path)'}\n"
                f"Version: {identity.get('version', 'Not established')}\n"
                f"Session: {sessionStatus}\n"
                f"Desktop requested: {state['desktopRequested']}\n"
                "Current responsiveness/desktop visibility: not inspected"
            )
            if verbose:
                pglMessages.print(
                    f"Logs: {report['logDirectory']}\n"
                    f"Last error: {state['lastError']}\n"
                    f"mgl directory: {self.mglDirectory or '(disabled)'}\n"
                    f"mrTools directory: {self.mrToolsDirectory or '(disabled)'}\n"
                    f"Last toolbox setup: {state.get('toolboxPaths')}"
                )
        return _copyProvenance(report)

    ################################################################
    # Retain interactive MATLAB sessions by configuration and dataset
    ################################################################
    @classmethod
    def getViewerSession(cls, *, matlabExecutable=None, installation=None, sessionDirectory=None):
        """Return a retained convenience session for MRI/class-level use.

        Explicit instance users need not use this registry. Entries are keyed
        by the resolved invocation path and selected profile. Editing a profile
        to another executable does not silently reuse the previous MATLAB.
        A sessionDirectory isolates viewers with dataset-wide MATLAB state.
        """
        from pathlib import Path

        tool = cls(matlabExecutable=matlabExecutable, installation=installation)
        if sessionDirectory is not None:
            sessionDirectory = Path(sessionDirectory).expanduser().resolve()
        key = (
            str(tool.executable), tool.installation,
            tool.mglDirectory, tool.mrToolsDirectory, sessionDirectory,
        )
        sessions = cls.__dict__.get("_viewerSessions")
        if sessions is None:
            sessions = {}
            cls._viewerSessions = sessions
        if key not in sessions:
            sessions[key] = tool
        return sessions[key]

    ################################################################
    # Open a complete mrTools session with the selected MATLAB installation
    ################################################################
    def openMrLoadRet(self, sessionDirectory, *, timeout=None):
        """Open mrLoadRet without MATLAB Desktop, using Engine when installed."""
        from pathlib import Path

        from .pglMessages import pglMessages

        self._requireInteractiveContext()
        self._checkEngineTimeout(timeout)
        directory = Path(sessionDirectory).expanduser().resolve()
        if not (directory / "mrSession.mat").is_file():
            raise FileNotFoundError(f"Select a mrTools session folder containing mrSession.mat: {directory}")

        try:
            self.startSession(desktop=False, timeout=120 if timeout is None else timeout)
        except ModuleNotFoundError as error:
            if error.name not in ("matlab", "matlab.engine"): raise
            pglMessages.message("This Python kernel has no MATLAB Engine. Opening mrLoadRet through the configured MATLAB executable.")
            result = self._launchMrLoadRet(directory, timeout=120 if timeout is None else timeout)
        else:
            implementation = self.feval("which", "mrLoadRet", nargout=1, timeout=timeout)
            if not implementation:
                raise RuntimeError("mrLoadRet is not on MATLAB's path. Check the mrTools directory in PGL's MATLAB settings.")
            self.feval("cd", str(directory), nargout=0, timeout=timeout)
            if not self.eval("~isempty(mrLoadRet())", nargout=1, timeout=timeout):
                raise RuntimeError(f"mrLoadRet did not open the session at {directory}. Check MATLAB's output.")
            self.feval("drawnow", nargout=0, timeout=timeout)
            result = {"mrLoadRet": implementation}

        pglMessages.message(f"Opened mrLoadRet session at {directory}")
        return {"tool": self, "sessionDirectory": directory, **result}

    ################################################################
    # Launch mrLoadRet in a standalone MATLAB process
    ################################################################
    def _launchMrLoadRet(self, directory, *, timeout):
        body = r"""
cd(config.directory);
implementation = which('mrLoadRet');
assert(~isempty(implementation), 'Configure the mrTools directory in PGL MATLAB settings.');
view = mrLoadRet();
assert(~isempty(view), 'mrLoadRet did not open the selected session.');
window = viewGet(view, 'figNum');
"""
        result = self._launchViewerProcess("mrLoadRet", body, {"directory": str(directory)}, timeout=timeout)
        return {"mrLoadRet": result.pop("implementation"), **result}

    # ==============================================================
    def _launchMlrVol(self, image, *, mlrDirectory=None, timeout):
        body = r"""
if ~isempty(config.mlrDirectory), addpath(config.mlrDirectory); end
implementation = which('mlrVol');
assert(~isempty(implementation), 'mlrVol is not on MATLAB''s path. Configure the mrTools directory in PGL MATLAB settings.');
mlrVol(config.image);
% The newest mlrVol system holds the viewer window.
global gVol;
window = [];
for index = numel(gVol):-1:1
    if ~isempty(gVol{index}) && isfield(gVol{index}, 'fig') && ~isempty(gVol{index}.fig) && isgraphics(gVol{index}.fig(1)), window = gVol{index}.fig(1); break; end
end
"""
        config = {"image": str(image), "mlrDirectory": str(mlrDirectory) if mlrDirectory is not None else ""}
        result = self._launchViewerProcess("mlrVol", body, config, timeout=timeout)
        return {"mlrVol": result.pop("implementation"), **result}

    ################################################################
    # Run a MATLAB viewer in its own process until its window closes
    ################################################################
    def _launchViewerProcess(self, name, body, config, *, timeout):
        """Start MATLAB without desktop and wait until the viewer reports startup.

        body runs after the configured toolboxes are on the path, reads its
        settings from config, and must set implementation (the viewer's
        path) and window (its figure). The process stays alive until that
        window closes. Used when this Python kernel has no MATLAB Engine.
        """
        import json
        import os
        import subprocess
        import time

        toolboxes = self._resolvedToolboxPaths()
        working = self._newMatlabDirectory(f"pgl-{name.lower()}-")
        script = working / f"open{name[0].upper()}{name[1:]}.m"
        ready = working / "ready.txt"
        log = working / "matlab.log"
        (working / "viewer.json").write_text(json.dumps({
            **config, "toolboxes": [path for path in toolboxes.values() if path], "ready": str(ready),
        }), encoding="utf-8")
        script.write_text(r"""
config = jsondecode(fileread(fullfile(fileparts(mfilename('fullpath')), 'viewer.json')));
for index = 1:numel(config.toolboxes)
    addpath(genpath(config.toolboxes{index}));
end
""" + body + rf"""
assert(isscalar(window) && isgraphics(window), '{name} did not create a viewer window.');
drawnow;
signal = fopen(config.ready, 'w', 'n', 'UTF-8');
assert(signal ~= -1, 'Could not record the viewer startup result.');
fprintf(signal, '%s\n', implementation);
fclose(signal);
waitfor(window);
""", encoding="utf-8")
        environment = dict(os.environ, PGL_VIEWER_SCRIPT=str(script))
        # Keep the process alive while the graphical viewer is open.
        startupOptions = ["-nodesktop"]
        if os.name == "nt": startupOptions.append("-wait")
        command = [
            str(self.executable), *startupOptions, "-r",
            "try, run(getenv('PGL_VIEWER_SCRIPT')); catch err, disp(getReport(err)); exit(1); end; exit(0);",
        ]
        with log.open("wb") as output:
            process = subprocess.Popen(
                command, cwd=working, env=environment, stdin=subprocess.DEVNULL,
                stdout=output, stderr=subprocess.STDOUT, start_new_session=os.name == "posix",
            )

        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                if ready.is_file():
                    implementation = ready.read_text(encoding="utf-8")
                    if implementation.endswith("\n"):
                        return {"implementation": implementation.strip(), "process": process, "logPath": log}
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{name} did not report startup within {timeout:g} seconds. MATLAB log: {log}")
                time.sleep(0.1)
            raise RuntimeError(f"MATLAB exited with status {process.returncode} during {name} startup. See {log}")
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise

    ################################################################
    # Resolve configured toolbox directories for Engine and executable viewers
    ################################################################
    def _resolvedToolboxPaths(self):
        from pathlib import Path

        resolved = {}
        for label, configured in (("mgl", self.mglDirectory), ("mrTools", self.mrToolsDirectory)):
            if not configured.strip():
                resolved[label] = None
                continue
            directory = Path(configured).expanduser().resolve()
            if not directory.is_dir():
                raise FileNotFoundError(f"Configured {label} directory is unavailable: {directory}. Configure an existing checkout or clear the field.")
            resolved[label] = str(directory)
        return resolved

    ################################################################
    # Configure toolbox paths in an Engine session
    ################################################################
    def _configureToolboxPaths(self, *, timeout=60.0):
        """Configure this session using addpath(genpath(directory)).

        mgl is added first, then mrTools. MATLAB's default addpath behavior
        puts newly added entries at the front of its path.

        Blank disables a toolbox. A nonblank missing directory raises before
        any toolbox path is changed. No downloads, savepath, or startup edits.

        This is session setup, not proof every toolbox dependency works.
        If an Engine call fails partway through, the session and logs remain;
        successful earlier path changes are not rolled back.
        """
        resolved = self._resolvedToolboxPaths()

        report = {"directories": resolved, "mlrVol": None}
        for label, directory in resolved.items():
            if directory is None: continue
            pathText = self._engineCall("genpath", (directory,), {}, 1, timeout)
            if not isinstance(pathText, str) or not pathText.strip():
                raise RuntimeError(f"MATLAB genpath returned no usable path for {label}.")
            self._engineCall("addpath", (pathText,), {}, 0, timeout)

        # Observation only: a missing viewer does not prevent computations.
        report["mlrVol"] = self._engineCall("which", ("mlrVol",), {}, 1, timeout)
        return report
    
        
class pglGLMsingle(pglExternalTool):
    """GLMsingle in the active Python environment.

    Configuration, construction, and cached printing never install software.
    Explicit validation probes a fresh process using sys.executable.
    validate(repair=True) can repair an import failure in that interpreter.

    A source checkout is an installation input, never an implicit sys.path edit.
    Multiple Python environments or imported versions are not managed here.
    """

    toolName = "glmsingle"
    toolLabel = "GLMsingle"
    multipleInstallations = False
    resolvedLocationField = None

    # An installed package directory is not necessarily an installable checkout,
    # so do not prefill sourceDirectory from a discovered package location.
    configurationFields = {
        "sourceDirectory": {
            "type": "path",
            "default": "~/proj",
            "label": "Installation parent directory",
            "help": (
                "Choose the parent folder for installation. PGL downloads the "
                "official GitHub repository into a GLMsingle subfolder: selecting "
                "~/proj creates ~/proj/GLMsingle. Do not select the GLMsingle "
                "subfolder itself. Blank uses ~/proj. Other folders inside the "
                "parent are untouched. An existing GLMsingle checkout can be reused."
            ),
        },
        "editableInstall": {
            "type": "bool",
            "default": False,
            "label": "Editable installation",
            "help": (
                "Install against the downloaded GLMsingle checkout so subsequent "
                "source edits affect execution. Otherwise use a normal pip installation."
            ),
        },
    }

    officialSource = "git+https://github.com/cvnlab/GLMsingle.git"

    def __init__(self):
        """Create an adapter without importing GLMsingle or launching commands."""
        import sys

        super().__init__(executable=sys.executable)
        self.lastResult = None
        self.lastAvailability = None

    @classmethod
    def _settingsFromValues(cls, values):
        """Validate installation preferences without requiring an existing checkout."""
        return super()._settingsFromValues(values)

    # ========================================================================
    @classmethod
    def _cachedValidationIsCurrent(cls, report):
        """Check that the fitted API still resolves to the previously checked file."""
        from importlib.machinery import PathFinder
        from importlib.util import find_spec
        from pathlib import Path

        if not report["available"] and report["status"] != "Not installed":
            return True

        try:
            package = find_spec("glmsingle")
        except (ImportError, ValueError):
            return False
        if report["status"] == "Not installed":
            return package is None
        if package is None or package.submodule_search_locations is None:
            return False

        module = PathFinder.find_spec("glmsingle.glmsingle", package.submodule_search_locations)
        return bool(module and module.origin and report["location"] == str(Path(module.origin).resolve()) and Path(module.origin).is_file())

    # ========================================================================
    @staticmethod
    def _isSourceCheckout(directory):
        """Recognize a GLMsingle source tree with Python packaging metadata."""
        return (directory / "glmsingle" / "glmsingle.py").is_file() and any(
            (directory / name).is_file() for name in ("pyproject.toml", "setup.py")
        )

    # ========================================================================
    @staticmethod
    def _condaDependencyCommand():
        """Plan installation of the compiled dependencies in the active Conda prefix."""
        import os
        import shutil
        import sys
        from pathlib import Path

        prefix = Path(sys.prefix).resolve()
        metadata = prefix / "conda-meta"
        dependencies = ("numba", "llvmlite")
        if not metadata.is_dir() or all(any(metadata.glob(f"{name}-[0-9]*.json")) for name in dependencies):
            return None

        # A notebook kernel can use a Conda prefix without an activated shell.
        bases = (prefix, prefix.parent.parent)
        candidates = (os.environ.get("CONDA_EXE"), "conda", *(
            str(base / ("Scripts/conda.exe" if os.name == "nt" else "bin/conda"))
            for base in bases
        ))
        for candidate in candidates:
            if candidate and (conda := shutil.which(candidate)):
                return [conda, "install", "--yes", "--prefix", str(prefix), "--channel", "conda-forge", *dependencies]

        raise FileNotFoundError(
            "GLMsingle needs the compiled Numba dependencies in this Conda environment. "
            "Open a terminal with Conda available and run:\n\n"
            f'conda install --prefix "{prefix}" --channel conda-forge numba llvmlite'
        )

    # ========================================================================
    @staticmethod
    def _pipInstallArguments(source, *, editable=False):
        """Install the package without compiling Numba or LLVM bindings from source."""
        arguments = ["-m", "pip", "install", "--no-input", "--only-binary=numba,llvmlite"]
        if editable: arguments.append("-e")
        return [*arguments, source]

    # ========================================================================
    @staticmethod
    def _installationDiagnostic(error):
        """Include the failing command's final diagnostic lines in its warning."""
        if isinstance(error, pglToolExecutionError):
            for path in (error.result.stderrPath, error.result.stdoutPath):
                if path is None: continue
                try:
                    with path.open("rb") as stream:
                        size = stream.seek(0, 2)
                        stream.seek(max(0, size - 4096))
                        lines = stream.read(4096).decode("utf-8", errors="replace").strip().splitlines()
                except OSError:
                    continue
                if lines:
                    return f"{error}\n\n" + "\n".join(lines[-16:])
        return str(error)

    # ========================================================================
    @classmethod
    def validate(cls, *, verbose=False, timeout=10.0, cacheDirectory=None, configFile=None, printOutput=True, repair=False):
        """Probe this kernel's Python and optionally repair a GLMsingle import failure.

        repair=True authorizes pip to install from the configured GLMsingle
        checkout, if present, or from the official repository. The import
        is checked again in a fresh process after the installation attempt.
        """
        if type(repair) is not bool or type(verbose) is not bool or type(printOutput) is not bool:
            raise TypeError("repair, verbose, and printOutput must be Boolean.")

        options = dict(timeout=timeout, cacheDirectory=cacheDirectory, configFile=configFile)
        if not repair:
            return super().validate(verbose=verbose, printOutput=printOutput, **options)

        from pathlib import Path
        from .pglMessages import pglMessages

        reports = cls._collectToolReports(validate=True, **options)
        if any(report["status"] in ("Not installed", "Broken import") for report in reports):
            recorder = getExecutionRecorder()
            if recorder is not None and recorder.actionID is not None:
                raise RuntimeError("Repair GLMsingle before starting scientific actions.")

            settings = cls._settingsFromValues(reports[0]["configuration"])
            sourceDirectory = settings.sourceDirectory.strip() or "~/proj"
            destination = Path(sourceDirectory).expanduser().absolute() / "GLMsingle"
            useCheckout = cls._isSourceCheckout(destination)
            source = str(destination) if useCheckout else f"GLMsingle @ {cls.officialSource}"
            runner = cls()
            arguments = cls._pipInstallArguments(source, editable=useCheckout and settings.editableInstall)
            pglMessages.message(f"Repairing GLMsingle in {runner.executable} from {source}.")
            try:
                dependencyCommand = cls._condaDependencyCommand()
                if dependencyCommand is not None:
                    executable, *dependencyArguments = dependencyCommand
                    pglExternalTool(executable=executable)._runCommand(
                        arguments=dependencyArguments, timeout=timeout, cacheDirectory=cacheDirectory, streamOutput=True,
                    )
                runner._runCommand(arguments=arguments, timeout=timeout, cacheDirectory=cacheDirectory, streamOutput=True)
            except Exception as error:
                pglMessages.warning(f"GLMsingle repair failed: {cls._installationDiagnostic(error)}")

            reports = cls._collectToolReports(validate=True, **options)

        if printOutput:
            cls._printToolReports(reports, verbose=verbose, configFile=configFile)
        return bool(reports) and all(report["available"] is True for report in reports)

    # ========================================================================
    @classmethod
    def _validateConfiguration(cls, *, configuration=None, timeout=10.0, cacheDirectory=None):
        """Check GLMsingle in a fresh process using the active interpreter.

        Imports the fitting API but does not instantiate a model or fit data.
        Reports package location, distribution version when available, and the
        actual fit() signature.

        A fresh subprocess avoids importing or replacing GLMsingle in the
        notebook merely to inspect availability. The report describes a fresh
        process in this environment, not a previously cached notebook import.

        Importing package code is part of explicit validation. No installation,
        sys.path modification, or automatic dependency repair occurs.
        """
        import json
        import math
        import sys
        from uuid import uuid4

        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite.")

        configuration = cls.getConfiguration() if configuration is None else _copyProvenance(configuration)
        cls._settingsFromValues(configuration)

        report = {
            "toolName": cls.toolName,
            "label": cls.toolLabel,
            "status": "Unavailable",
            "available": False,
            "version": None,
            "location": None,
            "diagnostic": None,
            "details": {"pythonExecutable": sys.executable},
        }

        marker = f"PGL_GLMSINGLE_{uuid4().hex}:"

        # Fixed Python code; marker is supplied as an argument, not interpolated.
        probeCode = r'''
import importlib
import inspect
import json
import sys
from importlib import metadata
from pathlib import Path

record = {
    "status": "Unavailable",
    "available": False,
    "version": None,
    "location": None,
    "diagnostic": None,
    "fitSignature": None,
}

try:
    package = importlib.import_module("glmsingle")
    implementation = importlib.import_module("glmsingle.glmsingle")
    model = getattr(implementation, "GLM_single", None)

    if not inspect.isclass(model) or not callable(getattr(model, "fit", None)):
        raise TypeError("Expected glmsingle.glmsingle.GLM_single with a callable fit().")
    inspect.signature(model).bind(params={})
    inspect.signature(model.fit).bind(None, [], [], stimdur=1.0, tr=1.0, outputdir=None, figuredir=None)

    filename = getattr(implementation, "__file__", None)
    if filename:
        record["location"] = str(Path(filename).resolve())

    try:
        record["version"] = metadata.version("glmsingle")
    except metadata.PackageNotFoundError:
        value = getattr(package, "__version__", None)
        if isinstance(value, str):
            record["version"] = value

    record["fitSignature"] = str(inspect.signature(model.fit))
    record["available"] = True
    record["status"] = "Available"

except ModuleNotFoundError as error:
    record["status"] = "Not installed" if error.name == "glmsingle" else "Broken import"
    record["diagnostic"] = f"{type(error).__name__}: {error}"

except Exception as error:
    record["status"] = "Broken import"
    record["diagnostic"] = f"{type(error).__name__}: {error}"

print(sys.argv[1] + json.dumps(record, allow_nan=False), flush=True)
'''

        result = None

        try:
            runner = pglExternalTool(executable=sys.executable)
            result = runner._runCommand(
                arguments=["-c", probeCode, marker],
                timeout=timeout,
                cacheDirectory=cacheDirectory,
            )

            with result.stdoutPath.open("rb") as source:
                content = source.read(1024 * 1024 + 1)
            if len(content) > 1024 * 1024:
                raise ValueError("GLMsingle probe output exceeds 1 MiB.")

            matches = [
                line[len(marker):]
                for line in content.decode("utf-8", errors="replace").splitlines()
                if line.startswith(marker)
            ]
            if len(matches) != 1:
                raise ValueError("GLMsingle probe did not return one identifiable report.")

            checked = json.loads(matches[0])
            if (
                type(checked) is not dict
                or set(checked) != {
                    "status", "available", "version", "location",
                    "diagnostic", "fitSignature",
                }
                or type(checked["available"]) is not bool
            ):
                raise ValueError("Malformed GLMsingle probe report.")

            for field in ("status", "version", "location", "diagnostic", "fitSignature"):
                if checked[field] is not None and not isinstance(checked[field], str):
                    raise ValueError(f"Invalid GLMsingle probe field {field!r}.")

            report.update({
                key: checked[key]
                for key in ("status", "available", "version", "location", "diagnostic")
            })
            report["details"].update({
                "fitSignature": checked["fitSignature"],
                "probe": result.provenance,
            })

        except Exception as error:
            if isinstance(error, pglToolExecutionError):
                result = error.result

            report["status"] = "Check failed"
            report["available"] = False
            report["diagnostic"] = f"{type(error).__name__}: {error}"

            if result is not None:
                report["details"]["probe"] = result.provenance

        if report["status"] in ("Not installed", "Broken import"):
            report["diagnostic"] += (
                f"\nPython: {sys.executable}\n"
                "To repair this environment, run pglGLMsingle.validate(timeout=120, repair=True)."
            )
        return _copyProvenance(report)

    # ========================================================================
    def install(self, *, timeout=None, cacheDirectory=None):
        """Install GLMsingle into active Python, reusing an existing checkout.

        Uses the configured parent directory, defaulting to ~/proj, and creates
        a GLMsingle subfolder when a checkout is needed.
        Existing sibling files and directories are untouched.
        
        Steps:
            Confirm source, destination, interpreter, and commands.
            Clone the official repository when a source checkout is needed.
            Record the checked-out commit when available.
            Install that checkout using sys.executable -m pip.

        Existing nonempty directories are never overwritten, pulled, reset,
        or deleted. Failed clones/installations may leave files for diagnosis.

        Git and pip output is printed live and retained by the existing command
        runner. No shell commands or sys.path modifications are used.

        Cloning requires Git on PATH and network access. Package build code
        executes, and pip may download or change dependencies.

        Returns the pip command result, or None on cancellation or a handled
        command failure. Restart the kernel and validate afterward.
        """
        import math
        import os
        import shlex
        import shutil
        import sys
        from pathlib import Path

        from .pglDialog import pglDialogs
        from .pglMessages import pglMessages

        recorder = getExecutionRecorder()
        if recorder is not None and recorder.actionID is not None:
            raise RuntimeError("Install GLMsingle before starting scientific actions.")

        if timeout is not None and (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be positive and finite, or None.")

        settings = type(self)._settingsFromValues(type(self).getConfiguration())
        destinationText = settings.sourceDirectory.strip() or "~/proj"
        destination = Path(destinationText).expanduser().absolute() / "GLMsingle"
        
        if "://" in destinationText or "::" in destinationText:
            raise ValueError("The installation directory must be an ordinary local path.")

        def checkoutMode():
            """Select an existing checkout or an empty clone destination."""
            if destination.is_symlink():
                message = f"Installation cancelled: the destination is a symlink: {destination}"
            elif destination.exists() and not destination.is_dir():
                message = f"Installation cancelled: the destination is not a directory: {destination}"
            elif self._isSourceCheckout(destination):
                return "reuse"
            elif destination.exists() and any(destination.iterdir()):
                message = (
                    f"Installation cancelled: {destination} contains files but has no GLMsingle package.\n"
                    "Choose another installation parent or run pglGLMsingle.validate(timeout=120, repair=True)."
                )
            else:
                return "clone"

            pglMessages.warning(message)
            return None

        mode = checkoutMode()
        if mode is None: return None

        repository = self.officialSource.removeprefix("git+")

        # Resolve Git before requesting approval or creating directories.
        gitExecutable = shutil.which("git")
        if mode == "clone" and gitExecutable is None:
            pglMessages.warning("Git is required to download GLMsingle. Install Git or select an existing GLMsingle checkout.")
            return None
        gitRunner = pglExternalTool(executable=gitExecutable) if gitExecutable else None
        pythonRunner = pglExternalTool(executable=sys.executable)

        cloneArguments = ["clone", "--", repository, str(destination)]
        pipArguments = self._pipInstallArguments(str(destination), editable=settings.editableInstall)
        try:
            dependencyCommand = self._condaDependencyCommand()
        except FileNotFoundError as error:
            pglMessages.warning(str(error), wrapText=False)
            return None

        commands = [shlex.join([sys.executable, *pipArguments])]
        if dependencyCommand is not None:
            commands.insert(0, shlex.join(dependencyCommand))
        if mode == "clone":
            commands.insert(0, shlex.join([gitExecutable, *cloneArguments]))
        commandText = "\n".join(commands)
        details = (
            f"Repository:\n{repository}\n\n"
            f"Source directory ({mode}):\n{destination}\n\n"
            f"Python environment:\n{sys.executable}\n\n"
            f"Commands:\n{commandText}\n\n"
            "Pip executes package build code and may download or change "
            "dependencies. Existing nonempty directories will not be replaced.\n\n"
            "Restart the notebook kernel after installation."
        )

        if not pglDialogs.confirm(
            "Install GLMsingle?",
            title="Install GLMsingle",
            details=details,
            confirmButtonText="Install",
        ):
            return None

        self.lastResult = None
        self.lastInstallationResults = []
        self.lastInstallationCommit = None

        def runStep(runner, arguments, *, cwd=None):
            try:
                result = runner._runCommand(
                    arguments=arguments,
                    cwd=cwd,
                    timeout=timeout,
                    cacheDirectory=cacheDirectory,
                    streamOutput=True,
                )
            except pglToolExecutionError as error:
                self.lastResult = error.result
                self.lastInstallationResults.append(error.result)
                raise

            self.lastResult = result
            self.lastInstallationResults.append(result)
            return result

        try:
            # Recheck after the dialog, before modifying the filesystem.
            currentMode = checkoutMode()
            if currentMode is None: return None
            if currentMode != mode:
                raise ValueError("The GLMsingle source directory changed. Review the installation again.")

            if mode == "clone":
                destination.parent.mkdir(parents=True, exist_ok=True)
                pglMessages.message(f"Downloading GLMsingle into {destination}")
                runStep(gitRunner, cloneArguments)
            if not self._isSourceCheckout(destination):
                raise ValueError("The source directory does not contain a valid GLMsingle package.")

            if gitRunner is not None and (destination / ".git").exists():
                commitResult = runStep(gitRunner, ["rev-parse", "HEAD"], cwd=destination)
                self.lastInstallationCommit = commitResult.stdoutPath.read_text(encoding="utf-8").strip()

            if dependencyCommand is not None:
                executable, *dependencyArguments = dependencyCommand
                pglMessages.message("Installing GLMsingle's compiled dependencies with Conda.")
                runStep(pglExternalTool(executable=executable), dependencyArguments)

            pglMessages.message(f"Installing GLMsingle into {sys.executable}")
            result = runStep(pythonRunner, pipArguments)

            pglMessages.message(
                f"GLMsingle installation completed.\n"
                f"Checkout: {destination}\n"
                f"Commit: {self.lastInstallationCommit or '(unavailable)'}\n"
                f"Pip logs: {result.logDirectory}"
            )
            self.printInstallationNotice()
            return result

        except Exception as error:
            logDirectories = [
                str(result.logDirectory)
                for result in self.lastInstallationResults
                if result.logDirectory is not None
            ]
            logText = "\n".join(logDirectories) or "(No command logs were created.)"

            pglMessages.warning(
                f"GLMsingle installation did not complete: {self._installationDiagnostic(error)}\n"
                f"Command logs:\n{logText}\n"
                "Downloaded files, if any, were retained. Nothing was automatically deleted.",
            )
            return None


################################################################################
################################################################################
# Eye tracking: EyeLink's edf2asc and the REMoDNaV event detector
################################################################################
################################################################################

################################################################
# edf2asc: EyeLink .edf recordings to text
################################################################
class pglEdf2asc(pglExternalTool):
    """SR Research's edf2asc, which converts EyeLink recordings (.edf) to text (.asc), the standard way to read them outside
    SR Research's software; pglEyeRecording then reads the text.

    edf2asc comes with SR Research's free EyeLink Developers Kit (it needs a
    free account on SR Research's support forum to download), for macOS
    (Intel and Apple silicon), Linux and Windows. Its installers put it in
    /usr/local/bin (macOS) or /Applications/Eyelink/EDF_Access_API/Example,
    which are searched when no directory is chosen.

    Example:
        ascFile = pglEdf2asc().convert("run00000/eyelink.edf")
    """

    toolName = "edf2asc"
    toolLabel = "EyeLink edf2asc"
    multipleInstallations = True
    resolvedLocationField = "directory"
    installationURL = "https://www.sr-research.com/support/thread-13.html"

    configurationFields = {
        "directory": {
            "type": "path",
            "default": "",
            "label": "Executable directory",
            "help": (
                "Directory containing edf2asc (from SR Research's EyeLink Developers Kit). Leave blank to search PATH, "
                "/usr/local/bin and /Applications/Eyelink/EDF_Access_API/Example."
            ),
        },
    }

    # where the EyeLink Developers Kit puts edf2asc, searched after PATH
    KIT_DIRECTORIES = ("/usr/local/bin", "/Applications/Eyelink/EDF_Access_API/Example", "/Applications/EyeLink/EDF_Access_API/Example", "/usr/bin")

    # ========================================================================
    def __init__(self, *, directory=None, installation=None):
        super().__init__(executable="edf2asc", directory=directory, installation=installation)
        self.lastResult = None
        self.lastAvailability = None

    # ========================================================================
    @classmethod
    def _findExecutable(cls, directory):
        """edf2asc in directory, else on PATH, else where the Developers Kit installs it."""
        import os

        if directory: return pglExternalTool(executable="edf2asc", directory=directory)._resolveExecutable("edf2asc", dict(os.environ))
        try:
            return pglExternalTool(executable="edf2asc")._resolveExecutable("edf2asc", dict(os.environ))
        except FileNotFoundError:
            for candidate in cls.KIT_DIRECTORIES:
                try:
                    return pglExternalTool(executable="edf2asc", directory=candidate)._resolveExecutable("edf2asc", dict(os.environ))
                except FileNotFoundError:
                    continue
        raise FileNotFoundError(f"edf2asc was not found on PATH or in {', '.join(cls.KIT_DIRECTORIES)}. It comes with SR Research's EyeLink Developers Kit: {cls.installationURL}")

    # ========================================================================
    @classmethod
    def _validateConfiguration(cls, *, configuration=None, timeout=10.0, cacheDirectory=None):
        """Run edf2asc -h and report its version and location."""
        import math
        import re

        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0: raise ValueError("timeout must be positive and finite.")
        configuration = cls.getConfiguration() if configuration is None else _copyProvenance(configuration)
        settings = cls._settingsFromValues(configuration)
        report = {"toolName": cls.toolName, "label": cls.toolLabel, "status": "Unavailable", "available": False, "version": None, "location": None, "diagnostic": None, "details": {}}
        result = None
        try:
            executable = cls._findExecutable(settings.directory.strip() or None)
            report["location"] = str(executable)
            try:
                result = pglExternalTool(executable=str(executable))._runCommand(arguments=["-h"], timeout=timeout, cacheDirectory=cacheDirectory)
            except pglToolExecutionError as error:
                # edf2asc's exit status means nothing (it can be nonzero after printing its help): its output says
                if error.result is None or error.result.stdoutPath is None: raise
                result = error.result
            text = cls._output(result)
            match = re.search(r"EDF2ASC version\s+([0-9][0-9.]*)", text)
            if match is None: raise ValueError("edf2asc did not report its version.")
            report.update({"status": "Available", "available": True, "version": match.group(1), "details": {"probe": result.provenance}})
        except Exception as error:
            if isinstance(error, pglToolExecutionError): result = error.result
            report["status"] = "Check failed" if report["location"] else "Not installed"
            report["diagnostic"] = f"{type(error).__name__}: {error}"
            if result is not None: report["details"] = {"probe": result.provenance}
        return _copyProvenance(report)

    # ========================================================================
    @staticmethod
    def _output(result, limit=1024 * 1024):
        """A command's stdout and stderr, as text (up to limit bytes)."""
        output = bytearray()
        for path in (result.stdoutPath, result.stderrPath):
            if path is None: continue
            with path.open("rb") as source: output.extend(source.read(max(0, limit - len(output))))
        return output.decode("utf-8", errors="replace")

    # ========================================================================
    def checkAvailable(self, *, timeout=10.0, cacheDirectory=None):
        """Check the selected edf2asc installation without changing settings."""
        self.lastAvailability = type(self)._validateConfiguration(configuration={"directory": self.directory or ""}, timeout=timeout, cacheDirectory=cacheDirectory)
        return self.lastAvailability["available"] is True

    # ========================================================================
    def convert(self, edfFile, *, cacheDirectory=None, timeout=600.0):
        """Convert an EyeLink recording (.edf) to text (.asc) with edf2asc (samples and events, gaze in screen pixels; its standard
        output). The text is kept in a cache (named by the recording's contents), so a recording is converted once. Inside an
        action, the conversion is recorded with the action's other commands. Returns the .asc's path, or None after a warning."""
        import shutil
        import tempfile
        from pathlib import Path

        from .pglMessages import pglMessages

        edfFile = Path(edfFile).expanduser()
        if not edfFile.is_file():
            pglMessages.warning(f"{edfFile} is not a file.")
            return None
        identity = self._fileIdentity(str(edfFile), showProgress=False)
        cache = Path(tempfile.gettempdir()) / "pglEyelink"
        ascFile = cache / f"{identity['sha256'][:32]}.asc"
        if ascFile.is_file(): return ascFile
        try:
            executable = type(self)._findExecutable(self.directory)
        except FileNotFoundError as error:
            pglMessages.warning(f"{error}\nInstall the kit, or choose edf2asc's directory with pglExternalTool.configure() (or pglEdf2asc(directory=...)), then check with pglEdf2asc.validate().")
            return None
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as work:
            # edf2asc names its output after its input: a copy named simply, in a folder of its own
            source = Path(work) / "recording.edf"
            try:
                source.symlink_to(edfFile.resolve())
            except OSError:
                shutil.copyfile(edfFile, source)
            try:
                result = pglExternalTool(executable=str(executable))._runCommand(arguments=["-y", "-p", work, str(source)], timeout=timeout, cacheDirectory=cacheDirectory)
            except pglToolExecutionError as error:
                # edf2asc exits nonzero after converting successfully: its output and the file say whether it did
                result = error.result
                if result is None or result.stdoutPath is None:
                    pglMessages.warning(f"edf2asc could not convert {edfFile}: {error}")
                    return None
            self.lastResult = result
            output = Path(work) / "recording.asc"
            text = self._output(result)
            if "Converted successfully" not in text or not output.is_file():
                lines = [line.strip() for line in text.replace("\r", "\n").splitlines() if line.strip() and not line.startswith("Processed")]
                pglMessages.warning(f"edf2asc could not convert {edfFile}:\n" + "\n".join(lines[-6:]) + "\nThe file may be damaged: SR Research's edf2asc -failsafe can recover part of a damaged recording.")
                return None
            output.replace(ascFile)
        return ascFile

    # ========================================================================
    def install(self, *, timeout=None, cacheDirectory=None):
        """edf2asc cannot be installed by PGL: it comes with SR Research's EyeLink Developers Kit, downloaded (free) from SR Research's
        support forum with an account. This prints how; returns None."""
        from .pglMessages import pglMessages

        pglMessages.warning(
            "edf2asc comes with SR Research's EyeLink Developers Kit, which PGL cannot download for you (it needs a free SR Research "
            f"support account).\n  1. Sign in and download the Developers Kit for this computer: {self.installationURL}\n"
            "  2. Install it (on macOS it puts edf2asc in /usr/local/bin or /Applications/Eyelink/EDF_Access_API/Example).\n"
            "  3. Check it with pglEdf2asc.validate().", level=1)
        return None


################################################################
# REMoDNaV: eye-movement events from gaze
################################################################
class pglREMoDNaV(pglExternalTool):
    """REMoDNaV (Dar, Wagner & Hanke, 2021, Behavior Research Methods 53:399), which marks fixations, saccades, smooth pursuit and
    post-saccadic oscillations in gaze recordings with adaptive velocity thresholds, installed in the active Python.

    PGL runs its classifier in a fresh Python process (classify) rather than
    its command line, which loads data with a NumPy function NumPy 2 removed.
    pglActionsEye.eyeREMoDNaV runs it on a session's runs and saves the events.

    Example:
        pglREMoDNaV.validate()
    """

    toolName = "remodnav"
    toolLabel = "REMoDNaV"
    multipleInstallations = False
    resolvedLocationField = None
    installationURL = "https://github.com/psychoinformatics-de/remodnav"

    configurationFields = {
        "requirement": {
            "type": "text",
            "default": "remodnav==1.1.2",
            "label": "Package requirement",
            "help": "What install() asks pip for: remodnav==1.1.2 (the version PGL was checked with), or e.g. remodnav for the newest.",
        },
    }

    # the classifier's settings, with REMoDNaV's defaults (seconds, degrees per second, Hz)
    CLASSIFIER_DEFAULTS = {"pursuit_velthresh": 2.0, "noise_factor": 5.0, "velthresh_startvelocity": 300.0, "min_intersaccade_duration": 0.04, "min_saccade_duration": 0.01,
                           "max_initial_saccade_freq": 2.0, "saccade_context_window_length": 1.0, "max_pso_duration": 0.04, "min_fixation_duration": 0.04,
                           "min_pursuit_duration": 0.04, "lowpass_cutoff_freq": 4.0}
    PREPROCESSING_DEFAULTS = {"min_blink_duration": 0.02, "dilate_nan": 0.01, "median_filter_length": 0.05, "savgol_length": 0.019, "savgol_polyord": 2, "max_vel": 1000.0}

    # the classifier, run in a fresh Python: arguments are the input (.npz of x, y in degrees), the output (.tsv) and the settings (JSON)
    DRIVER = r'''
import json
import sys

import numpy as np
from remodnav.clf import EyegazeClassifier, events2bids_events_tsv

inputFile, outputFile, settings = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
with np.load(inputFile) as stored: x, y = stored["x"].astype(float), stored["y"].astype(float)
data = np.rec.fromarrays([x, y], names="x,y")
# positions are in degrees already, so one "pixel" is one degree
classifier = EyegazeClassifier(px2deg=1.0, sampling_rate=float(settings["samplingRate"]), **settings["classifier"])
preprocessed = classifier.preproc(data, **settings["preprocessing"])
events = classifier(preprocessed, classify_isp=True, sort_events=True)
events2bids_events_tsv(events, outputFile, tsoffset=float(settings["timeOffset"]))
print(f"REMoDNaV marked {len(events)} events in {len(x)} samples.", flush=True)
'''

    # ========================================================================
    def __init__(self):
        import sys

        super().__init__(executable=sys.executable)
        self.lastResult = None

    # ========================================================================
    @classmethod
    def _cachedValidationIsCurrent(cls, report):
        """Check that remodnav still resolves to the previously checked file."""
        from importlib.util import find_spec
        from pathlib import Path

        if not report["available"] and report["status"] != "Not installed": return True
        try:
            package = find_spec("remodnav")
        except (ImportError, ValueError):
            return False
        if report["status"] == "Not installed": return package is None
        return bool(package and package.origin and report["location"] == str(Path(package.origin).resolve()))

    # ========================================================================
    @classmethod
    def _validateConfiguration(cls, *, configuration=None, timeout=10.0, cacheDirectory=None):
        """Import REMoDNaV's classifier in a fresh process using the active Python, and report its version and location."""
        import json
        import math
        import sys
        from uuid import uuid4

        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0: raise ValueError("timeout must be positive and finite.")
        configuration = cls.getConfiguration() if configuration is None else _copyProvenance(configuration)
        cls._settingsFromValues(configuration)
        report = {"toolName": cls.toolName, "label": cls.toolLabel, "status": "Unavailable", "available": False, "version": None, "location": None, "diagnostic": None,
                  "details": {"pythonExecutable": sys.executable}}
        marker = f"PGL_REMODNAV_{uuid4().hex}:"
        probeCode = r'''
import inspect
import json
import sys
from importlib import metadata
from pathlib import Path

record = {"status": "Unavailable", "available": False, "version": None, "location": None, "diagnostic": None}
try:
    import remodnav
    from remodnav.clf import EyegazeClassifier, events2bids_events_tsv
    inspect.signature(EyegazeClassifier).bind(1.0, 1000.0, pursuit_velthresh=2.0)
    record["location"] = str(Path(remodnav.__file__).resolve())
    record["version"] = metadata.version("remodnav")
    record.update(status="Available", available=True)
except ModuleNotFoundError as error:
    record["status"] = "Not installed" if error.name == "remodnav" else "Broken import"
    record["diagnostic"] = f"{type(error).__name__}: {error}"
except Exception as error:
    record["status"] = "Broken import"
    record["diagnostic"] = f"{type(error).__name__}: {error}"
print(sys.argv[1] + json.dumps(record), flush=True)
'''
        result = None
        try:
            result = pglExternalTool(executable=sys.executable)._runCommand(arguments=["-c", probeCode, marker], timeout=timeout, cacheDirectory=cacheDirectory)
            with result.stdoutPath.open("rb") as source: content = source.read(1024 * 1024)
            matches = [line[len(marker):] for line in content.decode("utf-8", errors="replace").splitlines() if line.startswith(marker)]
            if len(matches) != 1: raise ValueError("The REMoDNaV probe did not return one identifiable report.")
            checked = json.loads(matches[0])
            report.update({key: checked.get(key) for key in ("status", "available", "version", "location", "diagnostic")})
            report["details"]["probe"] = result.provenance
        except Exception as error:
            if isinstance(error, pglToolExecutionError): result = error.result
            report.update(status="Check failed", available=False, diagnostic=f"{type(error).__name__}: {error}")
            if result is not None: report["details"]["probe"] = result.provenance
        if report["status"] in ("Not installed", "Broken import"):
            report["diagnostic"] = (report["diagnostic"] or "") + f"\nPython: {sys.executable}\nInstall it with pglREMoDNaV().install()."
        return _copyProvenance(report)

    # ========================================================================
    def install(self, *, timeout=None, cacheDirectory=None):
        """Install REMoDNaV into the active Python with pip (the configured requirement, by default remodnav==1.1.2), after asking.
        Returns pip's result, or None if cancelled or it failed. Not inside an action."""
        import sys

        from .pglDialog import pglDialogs
        from .pglMessages import pglMessages

        recorder = getExecutionRecorder()
        if recorder is not None and recorder.actionID is not None: raise RuntimeError("Install REMoDNaV before starting scientific actions.")
        settings = type(self)._settingsFromValues(type(self).getConfiguration())
        requirement = (settings.requirement or "").strip() or "remodnav==1.1.2"
        arguments = ["-m", "pip", "install", "--no-input", requirement]
        if not pglDialogs.confirm("Install REMoDNaV?", title="Install REMoDNaV", confirmButtonText="Install",
                                  details=f"Python: {sys.executable}\nCommand: {sys.executable} {' '.join(arguments)}\n\nPip may download or change dependencies."):
            return None
        try:
            result = self._runCommand(arguments=arguments, timeout=timeout, cacheDirectory=cacheDirectory, streamOutput=True)
        except Exception as error:
            pglMessages.warning(f"REMoDNaV installation did not complete: {error}")
            return None
        self.lastResult = result
        pglMessages.message("REMoDNaV installed. Check it with pglREMoDNaV.validate().")
        return result

    # ========================================================================
    def classify(self, x, y, sampleRate, *, timeOffset=0.0, classifier=None, preprocessing=None, outputFile=None, timeout=None, cacheDirectory=None):
        """Mark events in one eye's gaze with REMoDNaV, run in a fresh Python process (recorded inside an action).

        Args:
            x, y (arrays): gaze in degrees on a regular grid of times (NaN where lost)
            sampleRate (float): samples per second
            timeOffset (float): the time of the first sample (s): onsets are counted from it
            classifier, preprocessing (dict): REMoDNaV's settings, over CLASSIFIER_DEFAULTS and PREPROCESSING_DEFAULTS
            outputFile: where to write its events (.tsv, REMoDNaV's columns: onset, duration, label, start_x, start_y, end_x, end_y,
                amp, peak_vel, med_vel, avg_vel); None: a temporary file

        Returns the events file's path (a Path), or None after a warning.
        """
        import json
        import tempfile
        from pathlib import Path

        import numpy as np

        from .pglMessages import pglMessages

        unknown = set(classifier or {}) - set(self.CLASSIFIER_DEFAULTS) | set(preprocessing or {}) - set(self.PREPROCESSING_DEFAULTS)
        if unknown:
            pglMessages.warning(f"REMoDNaV has no setting {sorted(unknown)} (its settings: {sorted(self.CLASSIFIER_DEFAULTS) + sorted(self.PREPROCESSING_DEFAULTS)}).")
            return None
        settings = {"samplingRate": float(sampleRate), "timeOffset": float(timeOffset), "classifier": {**self.CLASSIFIER_DEFAULTS, **(classifier or {})},
                    "preprocessing": {**self.PREPROCESSING_DEFAULTS, **(preprocessing or {})}}
        # REMoDNaV's smoothing (Savitzky-Golay) fails when a lost sample is in its first or last window (after gaps are widened),
        # so the gaze kept starts and ends with tracked samples for longer than that, counting time from the first kept
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        tracked = np.r_[False, np.isfinite(x) & np.isfinite(y), False]
        runStarts, runEnds = np.flatnonzero(~tracked[:-1] & tracked[1:]), np.flatnonzero(tracked[:-1] & ~tracked[1:])
        edge = int(np.ceil((settings["preprocessing"]["savgol_length"] + 2 * settings["preprocessing"]["dilate_nan"]) * sampleRate)) + 2
        long = np.flatnonzero(runEnds - runStarts >= edge)
        if not len(long):
            pglMessages.warning(f"The gaze is never tracked for {edge / sampleRate * 1000:.0f} ms on end, which REMoDNaV needs to mark events.")
            return None
        first, last = runStarts[long[0]], runEnds[long[-1]]
        x, y = x[first:last], y[first:last]
        settings["timeOffset"] += first / float(sampleRate)
        work = Path(tempfile.mkdtemp(prefix="pglREMoDNaV"))
        inputFile = work / "gaze.npz"
        np.savez(inputFile, x=x, y=y)
        outputFile = Path(outputFile) if outputFile is not None else work / "events.tsv"
        try:
            self.lastResult = self._runCommand(arguments=["-c", self.DRIVER, str(inputFile), str(outputFile), json.dumps(settings)], timeout=timeout, cacheDirectory=cacheDirectory)
        except pglToolExecutionError as error:
            detail = ""
            if error.result is not None and error.result.stderrPath is not None:
                detail = "\n" + "\n".join(error.result.stderrPath.read_text(errors="replace").strip().splitlines()[-8:])
            pglMessages.warning(f"REMoDNaV failed: {error}{detail}\nCheck it with pglREMoDNaV.validate().")
            return None
        finally:
            inputFile.unlink(missing_ok=True)
        return outputFile


################################################################################
################################################################################
# FreeSurfer and FastSurfer: cortical surfaces and segmentations
################################################################################
################################################################################

# ============================================================================
def _getSurferPlatform():
    """The platform key the FreeSurfer/FastSurfer installers know: 'darwin_arm64', 'darwin_x86_64', 'linux_x86_64' or None."""
    import platform
    import sys

    machine = platform.machine().lower()
    if sys.platform == "darwin": return {"arm64": "darwin_arm64", "x86_64": "darwin_x86_64"}.get(machine)
    if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"): return "linux_x86_64"
    return None


################################################################
# Shared installation helpers (not registered as a tool itself)
################################################################
class _pglSurferTool(pglExternalTool):
    """Installation and license helpers shared by pglFreeSurfer and pglFastSurfer.

    Both install by unpacking the official package into a user folder (no
    administrator password, so the same steps work over ssh on a remote
    computer), both need the FreeSurfer license, and both run their commands
    with the environment their own setup script makes.
    """

    defaultLicenseFile = "~/.pgl/freesurfer/license.txt"
    registrationURL = "https://surfer.nmr.mgh.harvard.edu/registration.html"
    defaultInstallPath = None
    _environmentCache = {}

    # ========================================================================
    def __init__(self, *, directory=None, installation=None):
        """Select an installation without probing or installing anything."""
        super().__init__(executable=None, directory=directory, installation=installation)
        self.lastResult = None
        self.lastAvailability = None

    ################################################################
    # Command lines: options as text, and text as arguments
    ################################################################
    # the program a command line starts with, and the options that name its subject
    commandProgram = None
    subjectFlags = ()

    # ========================================================================
    @staticmethod
    def _joinCommand(words):
        """A command line from its words, quoting only those that need it (so placeholders such as {input} read as typed)."""
        import shlex

        return " ".join(shlex.quote(word) if not word or any(character.isspace() or character in "'\"\\" for character in word) else word for word in words)

    # ========================================================================
    @classmethod
    def _commandWords(cls, command):
        """The words of a command line (text), checked to start with the tool's program."""
        import shlex
        from pathlib import Path

        if not isinstance(command, str): raise ValueError(f"The {cls.toolLabel} command must be text.")
        try:
            words = shlex.split(command)
        except ValueError as error:
            raise ValueError(f"The {cls.toolLabel} command can't be read: {error}.") from error
        if not words or Path(words[0]).name != cls.commandProgram: raise ValueError(f"The {cls.toolLabel} command must start with {cls.commandProgram}.")
        return words

    # ========================================================================
    @classmethod
    def commandSubject(cls, command, subjectID=None):
        """The subject a command line names (the word after -s, --sid and the like), or None when it names none. A {subject}
        placeholder there is subjectID (None: "subject")."""
        words = cls._commandWords(command)
        for index, word in enumerate(words[:-1]):
            if word in cls.subjectFlags: return (subjectID or "subject") if words[index + 1] == "{subject}" else words[index + 1]
        return None

    # ========================================================================
    @classmethod
    def _commandArguments(cls, command, values):
        """The arguments of a command line (its words after the program), with each placeholder ({input}, {subjects}, ...) replaced by
        its value in values; placeholders that become empty are dropped. A placeholder with no value stops it."""
        import re

        arguments = []
        for word in cls._commandWords(command)[1:]:
            for name, value in values.items(): word = word.replace("{" + name + "}", str(value))
            unknown = re.search(r"\{[A-Za-z]+\}", word)
            if unknown: raise ValueError(f"The {cls.toolLabel} command has {unknown.group(0)}, which is not one of its placeholders ({', '.join('{' + name + '}' for name in values)}).")
            if word: arguments.append(word)
        return arguments

    ################################################################
    # Freeview: FreeSurfer's viewer
    ################################################################
    def freeview(self, volumes=(), surfaces=(), *, viewport=None):
        """Open Freeview (FreeSurfer's viewer) on volumes and surfaces, without waiting for it to close.

        volumes, surfaces: paths, or (path, options) with options in Freeview's
        own form, e.g. ("aseg.mgz", "colormap=lut:opacity=0.4") or
        ("lh.pial", "edgecolor=red"). Volumes are listed bottom layer first.
        viewport: "coronal", "axial", "sagittal" or "3d"; None is Freeview's own.
        Freeview comes from FreeSurfer (pglFreeSurfer), or from FastSurfer's
        pruned FreeSurfer when that has it. Returns the process, or None
        (with a warning) when Freeview is not installed or does not start.
        """
        import os
        import subprocess

        from .pglMessages import pglMessages

        try:
            program, environment = type(self)._freeviewProgram(self)
            arguments = [str(program)]
            for flag, layers in (("-v", volumes), ("-f", surfaces)):
                items = [layer if isinstance(layer, (tuple, list)) else (layer, "") for layer in layers]
                if items: arguments += [flag] + [str(path) + (f":{options}" if options else "") for path, options in items]
            if viewport is not None: arguments += ["-viewport", str(viewport)]
            return subprocess.Popen(arguments, env={**os.environ, **environment}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except (OSError, ValueError) as error:
            pglMessages.warning(f"Freeview did not open: {error}")
            return None

    # ========================================================================
    @staticmethod
    def _freeviewProgram(tool):
        """Freeview's program and environment: FreeSurfer's, else tool's own (FastSurfer's pruned FreeSurfer) when it has one."""
        for candidate in (pglFreeSurfer(), tool):
            home = candidate.home()
            if home is None: continue
            freesurferHome = home if isinstance(candidate, pglFreeSurfer) else home / "fs-pruned"
            for program in (freesurferHome / "Freeview.app" / "Contents" / "MacOS" / "freeview", freesurferHome / "bin" / "freeview"):
                if program.is_file(): return program, candidate.environment()
        raise ValueError("Freeview was not found. It comes with FreeSurfer: install it with pglFreeSurfer().install().")

    # ========================================================================
    @classmethod
    def _isHome(cls, path):
        """True when path is a complete installation folder (each subclass says what that means)."""
        raise NotImplementedError

    # ========================================================================
    @classmethod
    def _installedVersion(cls):
        """The version folder name a fresh installation uses."""
        raise NotImplementedError

    # ========================================================================
    @classmethod
    def _resolveHome(cls, directory=None):
        """The installation folder: the configured one, else the managed default, else (FreeSurfer) $FREESURFER_HOME; None when none is complete."""
        from pathlib import Path

        if directory is not None and str(directory).strip():
            path = Path(directory).expanduser().absolute()
            return path if cls._isHome(path) else None
        for candidate in cls._homeCandidates():
            if candidate is not None and cls._isHome(candidate): return candidate
        return None

    # ========================================================================
    @classmethod
    def _homeCandidates(cls):
        """Folders checked, in order, when no folder is configured."""
        from pathlib import Path

        return [Path(cls.defaultInstallPath).expanduser().absolute() / cls._installedVersion()]

    # ========================================================================
    @classmethod
    def _licensePath(cls, configured=""):
        """The license file to use: the configured one, else $FS_LICENSE, else the pgl default; the first that exists, or the first candidate."""
        import os
        from pathlib import Path

        candidates = [text for text in (configured.strip(), os.environ.get("FS_LICENSE", "").strip(), cls.defaultLicenseFile) if text]
        paths = [Path(text).expanduser().absolute() for text in candidates]
        return next((path for path in paths if path.is_file()), paths[0])

    # ========================================================================
    @classmethod
    def _checkLicense(cls, path):
        """(usable, problem) for a FreeSurfer license file; problem says what is wrong or None."""
        if not path.is_file():
            return False, (
                f"No FreeSurfer license at {path}. Register (free) at {cls.registrationURL}; "
                f"the license arrives by email. Save it as {path}."
            )
        try:
            if path.stat().st_size > 16 * 1024: return False, f"{path} is too large to be a FreeSurfer license."
            lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        except OSError as error:
            return False, f"Could not read the FreeSurfer license {path}: {error}"
        # FreeSurfer 6 and later need 4 values; a 3-line license (FreeSurfer 5.3 and earlier) is rejected when a run starts
        if len(lines) < 4:
            return False, (f"{path} is not a current FreeSurfer license: it has {len(lines)} line{'' if len(lines) == 1 else 's'} and FreeSurfer 6 and later "
                           f"need 4 (licenses issued for FreeSurfer 5.3 and earlier have 3). Register (free) at {cls.registrationURL} for a new one.")
        return True, None

    # ========================================================================
    @classmethod
    def _sourcedEnvironment(cls, script, variables, *, timeout=60):
        """The environment a setup script makes, as overrides for running commands.

        Sources script in a clean bash (no profile or rc files) with variables
        set, and keeps every variable it adds or changes. PATH keeps the
        caller's entries after the ones the script added. Cached per script
        and variables, since the script does not change once installed.
        """
        import os
        import subprocess

        key = (str(script), tuple(sorted(variables.items())))
        if key in cls._environmentCache: return dict(cls._environmentCache[key])

        cleanPath = "/usr/bin:/bin:/usr/sbin:/sbin"
        base = {"HOME": os.path.expanduser("~"), "PATH": cleanPath, "LANG": os.environ.get("LANG", "C.UTF-8"), **variables}
        code = 'source "$1" >/dev/null 2>&1; env -0'
        completed = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", code, "pglSetup", str(script)], env=base, capture_output=True, timeout=timeout, check=True)
        sourced = dict(item.split("=", 1) for item in completed.stdout.decode("utf-8", errors="replace").split("\0") if "=" in item)
        ignored = {"PWD", "OLDPWD", "SHLVL", "_"}
        overrides = {name: value for name, value in sourced.items() if base.get(name) != value and name not in ignored}
        added = [entry for entry in sourced.get("PATH", "").split(":") if entry and entry not in cleanPath.split(":")]
        overrides["PATH"] = ":".join(added + [os.environ.get("PATH", cleanPath)])
        environment = {**variables, **overrides}
        cls._environmentCache[key] = dict(environment)
        return environment

    # ========================================================================
    @staticmethod
    def _readText(result, limit=65536):
        """A command's stdout and stderr text (each up to limit bytes)."""
        parts = []
        for path in (result.stdoutPath, result.stderrPath):
            if path is None: continue
            try:
                with path.open("rb") as stream: parts.append(stream.read(limit).decode("utf-8", errors="replace"))
            except OSError:
                pass
        return "\n".join(part for part in parts if part.strip())

    # ========================================================================
    @staticmethod
    def _remoteSize(url, timeout=30):
        """The size in bytes the server reports for url (following redirects), or None."""
        import urllib.request

        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as response:
                length = response.headers.get("Content-Length")
                return int(length) if length is not None else None
        except (OSError, ValueError):
            return None

    # ========================================================================
    @staticmethod
    def _sha256(path):
        """The SHA-256 hex digest of a file, read in chunks."""
        import hashlib

        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""): digest.update(chunk)
        return digest.hexdigest()

    # ========================================================================
    @staticmethod
    def _freeBytes(path):
        """Free space on the filesystem that holds path (or its nearest existing parent)."""
        import shutil

        path = path.absolute()
        while not path.exists() and path != path.parent: path = path.parent
        return shutil.disk_usage(path).free

    # ========================================================================
    def _download(self, url, destination, *, size=None, sha256=None, timeout=None, cacheDirectory=None):
        """Download url to destination with curl, resuming a partial download.

        The file is written as destination.partial and renamed only after
        its size (and SHA-256, when known) match, so an interrupted download
        resumes next time and an incomplete file is never used. An existing
        destination that matches is reused without downloading.
        """
        from .pglMessages import pglMessages

        def matches(path):
            if size is not None and path.stat().st_size != size: return False
            return sha256 is None or self._sha256(path) == sha256

        if destination.is_file():
            if matches(destination): return destination
            destination.unlink()

        partial = destination.with_name(destination.name + ".partial")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not (partial.is_file() and size is not None and partial.stat().st_size == size):
            pglMessages.message(f"Downloading {url}\n  to {destination}" + (f" ({size / 1e9:.1f} GB)" if size else ""))
            curl = pglExternalTool(executable="curl")
            arguments = ["--fail", "--location", "--retry", "5", "--retry-delay", "10", "--continue-at", "-", "--progress-bar", "--output", str(partial), url]
            self.lastResult = curl._runCommand(arguments=arguments, timeout=timeout, cacheDirectory=cacheDirectory, streamOutput=True)

        if size is not None and partial.stat().st_size != size:
            raise ValueError(f"The download is {partial.stat().st_size} bytes; the server reports {size}. Run install() again to resume it.")
        if sha256 is not None:
            pglMessages.message("Checking the download's SHA-256")
            if self._sha256(partial) != sha256:
                partial.unlink()
                raise ValueError(f"The download from {url} does not match its published SHA-256, so it was deleted. Run install() again.")
        partial.replace(destination)
        return destination

    # ========================================================================
    def _expandPackage(self, package, staging, *, timeout=None, cacheDirectory=None):
        """Unpack a macOS .pkg (pkgutil --expand-full) or a Linux .rpm (bsdtar) into staging; returns the folder holding its files."""
        import shutil

        expanded = staging / "expanded"
        if package.suffix == ".pkg":
            self.lastResult = pglExternalTool(executable="/usr/sbin/pkgutil")._runCommand(arguments=["--expand-full", str(package), str(expanded)], timeout=timeout, cacheDirectory=cacheDirectory, streamOutput=True)
            return expanded
        bsdtar = shutil.which("bsdtar")
        if bsdtar is None: raise FileNotFoundError("Unpacking the FreeSurfer RPM needs bsdtar. Install it with: conda install -c conda-forge libarchive")
        expanded.mkdir(parents=True)
        self.lastResult = pglExternalTool(executable=bsdtar)._runCommand(arguments=["-x", "-f", str(package), "-C", str(expanded)], timeout=timeout, cacheDirectory=cacheDirectory, streamOutput=True)
        return expanded

    # ========================================================================
    def _saveDirectory(self, directory):
        """Save directory as this tool's installation folder in the tool settings."""
        from copy import deepcopy

        adapter = type(self)
        path = adapter._toolSettingsPath()
        document = deepcopy(adapter._readToolSettings(path))
        entry = adapter._getInstallationProfiles(document)
        profile = self.installation or entry["defaultInstallation"]
        entry["installations"][profile] = {**entry["installations"].get(profile, {}), "directory": str(directory)}
        document["tools"][adapter.toolName] = entry
        adapter._writeToolSettings(path, document)
        self.directory = str(directory)

    # ========================================================================
    @classmethod
    def _chooseInstallPath(cls, summary, details, installPath, *, confirm=True):
        """Confirm installing into installPath, or let the user type another folder; returns the folder or None (cancelled)."""
        from pathlib import Path

        from .pglDialog import pglDialogs

        if not confirm: return installPath

        def checkFolder(text):
            text = text.strip()
            if not text: return "Enter a folder."
            if "://" in text or "::" in text: return "Enter an ordinary local folder."
            path = Path(text).expanduser()
            if not path.is_absolute(): return "Enter a full path, such as ~/proj/freesurfer."
            if path.exists() and not path.is_dir(): return f"{path} is a file, not a folder."
            return None

        while True:
            result = pglDialogs.confirm(summary, title=f"Install {cls.toolLabel}", details=details(installPath), confirmButtonText="Install",
                                        additionalButtons=[pglDialogs.textButton("Install in another folder:", str(installPath), validator=checkFolder)])
            if result is True: return installPath
            if not isinstance(result, tuple): return None
            installPath = Path(result[1].strip()).expanduser().absolute()

    # ========================================================================
    @classmethod
    def _missingInstallationReport(cls, report, candidates):
        """Fill report for a tool that is not installed."""
        checked = "\n".join(f"  {path}" for path in candidates)
        report.update(status="Not installed", available=False, diagnostic=(
            f"{cls.toolLabel} was not found. Checked:\n{checked}\n"
            f"Install it with: from pgl.pglExternalTools import {cls.__name__}; {cls.__name__}().install()"))
        return report

    # ========================================================================
    def _checkReady(self):
        """(home, licenseFile) when installed and licensed; raises ValueError saying what to fix otherwise."""
        home = self.home()
        if home is None: raise ValueError(f"{self.toolLabel} is not installed. Install it with {type(self).__name__}().install(), then check it with {type(self).__name__}.validate().")
        licensePath = self.licenseFile()
        usable, problem = self._checkLicense(licensePath)
        if not usable: raise ValueError(problem)
        return home, licensePath

    # ========================================================================
    @staticmethod
    def _checkInputImage(inputImage):
        """The input as an absolute path to an existing NIfTI or MGZ file."""
        from pathlib import Path

        path = Path(inputImage).expanduser().absolute()
        if not path.is_file() or not path.name.lower().endswith((".nii", ".nii.gz", ".mgz")):
            raise ValueError(f"The input must be an existing .nii, .nii.gz or .mgz file: {path}")
        return path

    # ========================================================================
    def _stopBeforeRunning(self, label, error):
        """A problem found before running: raise within an action, otherwise warn and return None."""
        from .pglMessages import pglMessages

        recorder = getExecutionRecorder()
        if recorder is not None and recorder.actionID is not None: raise error
        pglMessages.warning(f"{label} did not start: {error}")
        return None

    # ========================================================================
    def _runReconstruction(self, executable, arguments, *, subjectDirectory, required, environment, timeout=None, cacheDirectory=None, label):
        """Run a reconstruction command, then require its essential outputs.

        Prints its output as it runs and keeps the full logs. Within an action,
        failures raise so the action stops; otherwise they warn and return None.
        """
        from .pglMessages import pglMessages

        self.lastResult = None
        recorder = getExecutionRecorder()
        try:
            if subjectDirectory.exists(): raise ValueError(f"{subjectDirectory} already exists; choose another subjectID or subjectsDirectory.")
            subjectDirectory.parent.mkdir(parents=True, exist_ok=True)
            result = pglExternalTool(executable=str(executable))._runCommand(arguments=arguments, environment=environment, timeout=timeout, cacheDirectory=cacheDirectory, streamOutput=True)
            self.lastResult = result
            missing = [name for name in required if not (subjectDirectory / name).exists()]
            if missing: raise ValueError(f"{label} finished but did not make: {', '.join(missing)}. See its log in {subjectDirectory / 'scripts'}.")
            return result
        except Exception as error:
            if isinstance(error, pglToolExecutionError): self.lastResult = error.result
            if recorder is not None and recorder.actionID is not None: raise
            pglMessages.warning(f"{label} stopped: {type(error).__name__}: {error}")
            return None

################################################################
# FreeSurfer
################################################################
class pglFreeSurfer(_pglSurferTool):
    """FreeSurfer: recon-all surfaces and segmentations, and its command-line tools.

    directory:
        FreeSurfer's home folder (FREESURFER_HOME), e.g. ~/proj/freesurfer/8.2.0.
        Blank checks ~/proj/freesurfer/8.2.0, then $FREESURFER_HOME.

    install() downloads the official package (about 11 GB; 18 GB installed)
    and unpacks it into a user folder, without an administrator password, then
    applies FreeSurfer's published patches for the release. FreeSurfer itself
    supports only its system installer; unpacking gives the same files.

    FreeSurfer needs a free license: register at
    https://surfer.nmr.mgh.harvard.edu/registration.html and save the emailed
    license.txt at ~/.pgl/freesurfer/license.txt (or set licenseFile).

    Commands run with the environment FreeSurfer's SetUpFreeSurfer.sh makes,
    plus FS_LICENSE; validation runs recon-all -version and reads a template
    volume with mri_info.
    """

    toolName = "freesurfer"
    toolLabel = "FreeSurfer"
    commandProgram = "recon-all"
    subjectFlags = ("-s", "-subjid", "--s")
    multipleInstallations = False
    resolvedLocationField = "directory"
    installationURL = "https://surfer.nmr.mgh.harvard.edu/fswiki/rel7downloads"

    configurationFields = {
        "directory": {
            "type": "path",
            "default": "",
            "label": "FreeSurfer home",
            "help": "FreeSurfer's home folder (FREESURFER_HOME), such as ~/proj/freesurfer/8.2.0. Blank checks ~/proj/freesurfer/8.2.0, then $FREESURFER_HOME.",
        },
        "licenseFile": {
            "type": "path",
            "default": "",
            "label": "License file",
            "help": "The FreeSurfer license.txt (free; register at surfer.nmr.mgh.harvard.edu/registration.html). Blank uses $FS_LICENSE, then ~/.pgl/freesurfer/license.txt.",
        },
    }

    version = "8.2.0"
    defaultInstallPath = "~/proj/freesurfer"
    downloadRoot = "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer"
    packageNames = {
        "darwin_arm64": "freesurfer-macOS-darwin_arm64-{version}.pkg",
        "darwin_x86_64": "freesurfer-macOS-darwin_x86_64-{version}.pkg",
        "linux_x86_64": "freesurfer-Rocky8-{version}-1.x86_64.rpm",
    }
    # Published patches for a release, by the platform names FreeSurfer's fs820_updates.sh uses.
    patchRoots = {"8.2.0": "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/.fs820_updates"}
    patchContexts = {"darwin_arm64": "darwin_arm64", "darwin_x86_64": "darwin_x86_64", "linux_x86_64": "rocky8_x86_64"}

    # ========================================================================
    @classmethod
    def _installedVersion(cls): return cls.version

    # ========================================================================
    @classmethod
    def _isHome(cls, path):
        """A FreeSurfer home folder has its build stamp, setup script and recon-all."""
        return all((path / name).is_file() for name in ("build-stamp.txt", "SetUpFreeSurfer.sh", "bin/recon-all"))

    # ========================================================================
    @classmethod
    def _homeCandidates(cls):
        """~/proj/freesurfer/<version>, then $FREESURFER_HOME."""
        import os
        from pathlib import Path

        candidates = super()._homeCandidates()
        if os.environ.get("FREESURFER_HOME", "").strip(): candidates.append(Path(os.environ["FREESURFER_HOME"]).expanduser().absolute())
        return candidates

    # ========================================================================
    def home(self):
        """This installation's FreeSurfer home folder, or None when it is not installed."""
        return type(self)._resolveHome(self.directory)

    # ========================================================================
    def licenseFile(self):
        """The license file this installation uses (it may not exist yet)."""
        settings = type(self)._settingsFromValues(type(self).getConfiguration(installation=self.installation))
        return type(self)._licensePath(settings.licenseFile)

    # ========================================================================
    def environment(self, subjectsDirectory=None):
        """The environment overrides for running FreeSurfer commands: SetUpFreeSurfer.sh's variables, FS_LICENSE and (optionally) SUBJECTS_DIR."""
        home = self.home()
        if home is None: raise FileNotFoundError("FreeSurfer is not installed. Run pglFreeSurfer().install().")
        environment = type(self)._sourcedEnvironment(home / "SetUpFreeSurfer.sh", {"FREESURFER_HOME": str(home)})
        environment["FS_LICENSE"] = str(self.licenseFile())
        if subjectsDirectory is not None: environment["SUBJECTS_DIR"] = str(subjectsDirectory)
        return environment

    # ========================================================================
    @classmethod
    def _validateConfiguration(cls, *, configuration=None, timeout=10.0, cacheDirectory=None):
        """Check FreeSurfer: find its home, run recon-all -version, read a template volume with mri_info, and check the license.

        Does not install anything or run a reconstruction.
        """
        import math

        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite.")
        configuration = cls.getConfiguration() if configuration is None else _copyProvenance(configuration)
        settings = cls._settingsFromValues(configuration)
        report = {"toolName": cls.toolName, "label": cls.toolLabel, "status": "Unavailable", "available": False, "version": None, "location": None, "diagnostic": None, "details": {"platform": _getSurferPlatform()}}

        directory = settings.directory.strip() or None
        home = cls._resolveHome(directory)
        if home is None:
            from pathlib import Path
            candidates = [Path(directory).expanduser().absolute()] if directory else cls._homeCandidates()
            return cls._missingInstallationReport(report, candidates)

        report["location"] = str(home)
        report["details"]["buildStamp"] = (home / "build-stamp.txt").read_text(encoding="utf-8", errors="replace").strip()
        licensePath = cls._licensePath(settings.licenseFile)
        report["details"]["licenseFile"] = str(licensePath)

        try:
            tool = cls(directory=str(home))
            environment = tool.environment()
            environment["FS_LICENSE"] = str(licensePath)
            probeTimeout = max(timeout, 60.0)
            result = pglExternalTool(executable=str(home / "bin" / "recon-all"))._runCommand(arguments=["-version"], environment=environment, timeout=probeTimeout, cacheDirectory=cacheDirectory)
            report["version"] = cls._readText(result).strip().splitlines()[-1].strip() if cls._readText(result).strip() else report["details"]["buildStamp"]
            report["details"]["versionProbe"] = result.provenance

            # Reading a template volume shows the binaries and their libraries load.
            template = home / "subjects" / "fsaverage" / "mri" / "orig.mgz"
            if template.is_file():
                result = pglExternalTool(executable=str(home / "bin" / "mri_info"))._runCommand(arguments=[str(template)], environment=environment, timeout=probeTimeout, cacheDirectory=cacheDirectory)
                text = cls._readText(result)
                if "256 x 256 x 256" not in text: raise ValueError(f"mri_info did not read the fsaverage template as expected:\n{text[-2000:]}")
                report["details"]["templateProbe"] = result.provenance
        except Exception as error:
            if isinstance(error, pglToolExecutionError): report["details"]["probe"] = error.result.provenance
            report.update(status="Check failed", diagnostic=f"{type(error).__name__}: {error}")
            if isinstance(error, pglToolExecutionError): report["diagnostic"] += "\n" + cls._readText(error.result)[-2000:]
            return _copyProvenance(report)

        usable, problem = cls._checkLicense(licensePath)
        if not usable:
            report.update(status="No license", diagnostic=problem)
            return _copyProvenance(report)
        report.update(status="Available", available=True)
        return _copyProvenance(report)

    # ========================================================================
    def install(self, installPath=None, *, confirm=True, keepDownload=False, timeout=None, cacheDirectory=None):
        """Download FreeSurfer and unpack it into a user folder, then patch, save and validate it.

        installPath:
            Parent folder; FreeSurfer goes in its <version> subfolder.
            None uses ~/proj/freesurfer (so ~/proj/freesurfer/8.2.0).
            The confirmation dialog offers to type another folder.

        confirm:
            False installs without asking, for scripted or remote setup.

        keepDownload:
            Keep the downloaded package (about 11 GB) after unpacking.

        The download resumes if interrupted, and is checked against the
        size the server reports (FreeSurfer publishes no checksums for its
        packages). An existing complete installation is reused: it is only
        patched, saved in the tool settings and validated. Nothing outside
        installPath is changed. Returns the validation report, or None when
        cancelled or stopped.
        """
        import os
        import shutil
        import uuid
        from pathlib import Path

        from .pglMessages import pglMessages

        recorder = getExecutionRecorder()
        if recorder is not None and recorder.actionID is not None:
            raise RuntimeError("Install FreeSurfer before starting scientific actions.")

        platformKey = _getSurferPlatform()
        if platformKey not in self.packageNames:
            pglMessages.warning(f"pgl can install FreeSurfer on macOS (Apple silicon or Intel) and x86_64 Linux, not on this computer. See {self.installationURL}.")
            return None
        packageName = self.packageNames[platformKey].format(version=self.version)
        url = f"{self.downloadRoot}/{self.version}/{packageName}"
        installPath = Path(installPath or self.defaultInstallPath).expanduser().absolute()

        size = self._remoteSize(url)
        licensePath = self.licenseFile()

        def details(parent):
            destination = parent / self.version
            needed = (size or 11e9) * 2.8
            lines = [
                f"Package: {url}",
                f"Size: {size / 1e9:.1f} GB download, about 18 GB installed" if size else "Size: about 11 GB download, about 18 GB installed",
                f"Install into: {destination}",
                f"Free space there: {self._freeBytes(parent) / 1e9:.0f} GB (needs about {needed / 1e9:.0f} GB while unpacking)",
                "",
                "The package is unpacked into this folder without an administrator password, then FreeSurfer's published patches for the release are applied.",
                "FreeSurfer officially supports only its system installer; unpacking installs the same files.",
                "",
                f"License: {licensePath}" + ("" if licensePath.is_file() else f" (not there yet: register at {self.registrationURL} and save the emailed license.txt there)"),
            ]
            return "\n".join(lines)

        if not self._isHome(installPath / self.version):
            installPath = self._chooseInstallPath(f"Install FreeSurfer {self.version}?", details, installPath, confirm=confirm)
            if installPath is None: return None
        destination = installPath / self.version
        downloads = installPath / "downloads"

        try:
            if not self._isHome(destination):
                if destination.exists() and any(destination.iterdir()):
                    pglMessages.warning(f"{destination} already has files but is not a complete FreeSurfer installation. Move it aside or choose another folder, then run install() again.")
                    return None
                needed = (size or 11e9) * 1.8 if (downloads / packageName).is_file() else (size or 11e9) * 2.8
                if self._freeBytes(installPath) < needed:
                    pglMessages.warning(f"Installing FreeSurfer needs about {needed / 1e9:.0f} GB free at {installPath}; there is {self._freeBytes(installPath) / 1e9:.0f} GB.")
                    return None

                package = self._download(url, downloads / packageName, size=size, timeout=timeout, cacheDirectory=cacheDirectory)

                # Unpack beside the destination, so moving it into place is a rename.
                staging = installPath / f".staging-{self.version}-{uuid.uuid4().hex[:8]}"
                staging.mkdir(parents=True)
                try:
                    pglMessages.message(f"Unpacking {package.name} (this takes several minutes)")
                    expanded = self._expandPackage(package, staging, timeout=timeout, cacheDirectory=cacheDirectory)
                    pattern = f"*/Payload/freesurfer/{self.version}" if package.suffix == ".pkg" else f"usr/local/freesurfer/{self.version}*"
                    found = [path for path in expanded.glob(pattern) if self._isHome(path)]
                    if len(found) != 1: raise ValueError(f"Could not find one FreeSurfer {self.version} folder in the unpacked package (found {len(found)}).")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists(): destination.rmdir()
                    os.rename(found[0], destination)
                finally:
                    shutil.rmtree(staging, ignore_errors=True)

                # curl does not quarantine downloads, but a package copied in from a browser download would be.
                if platformKey.startswith("darwin"): _subprocessQuiet(["/usr/bin/xattr", "-dr", "com.apple.quarantine", str(destination)])
                if not keepDownload: package.unlink(missing_ok=True)

            updated = self._applyPatches(destination, platformKey, timeout=timeout, cacheDirectory=cacheDirectory)
            self._saveDirectory(destination)
            type(self)._environmentCache.clear()
        except Exception as error:
            pglMessages.warning(f"FreeSurfer installation stopped: {type(error).__name__}: {error}\nA partial download is kept in {downloads} and resumes when you run install() again.")
            return None

        report = type(self)._validateConfiguration(configuration=type(self).getConfiguration(installation=self.installation), timeout=120.0, cacheDirectory=cacheDirectory)
        self.lastAvailability = report
        patched = f"\nPatched {len(updated)} file(s): " + ", ".join(updated) if updated else ""
        if report["available"]:
            pglMessages.message(f"FreeSurfer {self.version} is installed and validated at {destination}.{patched}")
        elif report["status"] == "No license":
            pglMessages.message(f"FreeSurfer {self.version} is installed at {destination}.{patched}\n{report['diagnostic']}\nThen check it with pglFreeSurfer.validate().")
        else:
            pglMessages.warning(f"FreeSurfer was installed at {destination} but did not validate: {report['diagnostic']}")
        return report

    # ========================================================================
    @classmethod
    def reconAllCommand(cls, *, subjectID=None, threads=None, highResolution=False, threeTesla=True, extraArguments=()):
        """recon-all's command line for these options (reconAll's), as text.

        Values decided where it runs are placeholders: {input} and {subjects}
        (the input image and subjects folder), {subject} (subjectID=None: the
        subjectID given to reconAll), {threads} (threads=None: every CPU thread
        there), {highResolution} (highResolution=None: -cm when the input
        voxels are smaller than 0.95 mm) and {threeTesla} (threeTesla=None:
        -3T when reconAll is told the scan is 3T). reconAll(command=...) runs
        such a command line, edited or not.
        """
        words = ["recon-all", "-s", "{subject}" if subjectID is None else str(subjectID), "-sd", "{subjects}", "-i", "{input}", "-all", "-threads", "{threads}" if threads is None else str(int(threads))]
        if highResolution is None: words.append("{highResolution}")
        elif highResolution: words.append("-cm")
        if threeTesla is None: words.append("{threeTesla}")
        elif threeTesla: words.append("-3T")
        return cls._joinCommand(words + [str(argument) for argument in extraArguments])

    # ========================================================================
    def reconAll(self, inputImage, *, subjectsDirectory, subjectID=None, threads=None, highResolution=False, threeTesla=True, extraArguments=(), command=None, timeout=None, cacheDirectory=None):
        """Run recon-all -all on one T1-weighted image, making subjectsDirectory/subjectID.

        subjectID:
            The subject folder's name (None: "subject"); a command's {subject} placeholder.
        threads:
            OpenMP threads for recon-all (-threads); None uses every CPU thread here (recon-all alone uses 1).
        highResolution:
            Keep sub-millimeter voxels (-cm, conform to the smallest voxel size)
            instead of resampling to 1 mm.
        threeTesla:
            Use the 3T atlas and N3 settings (-3T).
        extraArguments:
            More recon-all options, appended as given.
        command:
            A recon-all command line to run instead of the one these options
            make (reconAllCommand, whose placeholders it may use; {highResolution}
            is -cm when highResolution is True). The subject is the one it
            names with -s.

        Takes about 2 hours on one CPU with FreeSurfer 8 and needs about 24 GB
        of memory. Prints recon-all's output as it runs; its own log is
        subjectID/scripts/recon-all.log. Returns the pglToolResult, after
        checking that the white and pial surfaces and aseg were made. Within an
        action, failures raise; otherwise they warn and return None.
        """
        import os
        from pathlib import Path

        try:
            home, licensePath = self._checkReady()
            source = self._checkInputImage(inputImage)
            subjectsDirectory = Path(subjectsDirectory).expanduser().absolute()
            # the options make a command line (as the action dialogs show it), and that is what runs
            if command is None: command = type(self).reconAllCommand(subjectID=subjectID, threads=threads, highResolution=bool(highResolution), threeTesla=bool(threeTesla), extraArguments=extraArguments)
            subject = type(self).commandSubject(command, subjectID)
            if not subject: raise ValueError("The recon-all command must name its subject with -s.")
            arguments = type(self)._commandArguments(command, {"input": source, "subjects": subjectsDirectory, "subject": subject, "threads": os.cpu_count() or 1,
                                                               "highResolution": "-cm" if highResolution else "", "threeTesla": "-3T" if threeTesla else ""})
            subjectID = subject
            environment = self.environment(subjectsDirectory=subjectsDirectory)
            environment["FS_LICENSE"] = str(licensePath)
            required = ["mri/orig.mgz", "mri/aseg.mgz", "surf/lh.white", "surf/rh.white", "surf/lh.pial", "surf/rh.pial"]
            return self._runReconstruction(home / "bin" / "recon-all", arguments, subjectDirectory=subjectsDirectory / subjectID, required=required, environment=environment, timeout=timeout, cacheDirectory=cacheDirectory, label="recon-all")
        except (ValueError, OSError) as error:
            return self._stopBeforeRunning("recon-all", error)

    # ========================================================================
    def _applyPatches(self, home, platformKey, *, timeout=None, cacheDirectory=None):
        """Apply FreeSurfer's published patches for this release, as its fs8XX_updates.sh does, without its yes/no prompts.

        Reads the current patch archive's name from the release's update
        folder, downloads it, and for each file the archive lists for this
        platform: checks the file against the MD5 checksum the archive gives,
        and replaces the installed copy when it differs (or adds it when the
        archive marks it to force). Returns the relative paths replaced.
        """
        import hashlib
        import re
        import shutil
        import tarfile
        import tempfile
        import urllib.request
        from pathlib import Path

        from .pglMessages import pglMessages

        root = self.patchRoots.get(self.version)
        if root is None or not home.name.startswith(self.version): return []

        def md5(path):
            digest = hashlib.md5()
            with open(path, "rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""): digest.update(chunk)
            return digest.hexdigest()

        with urllib.request.urlopen(f"{root}/default", timeout=60) as response: name = response.read(256).decode("ascii", errors="replace").strip()
        if re.fullmatch(r"patch_data_\d{8}\.tgz", name) is None: raise ValueError(f"Unexpected FreeSurfer patch name {name!r}.")

        updated = []
        with tempfile.TemporaryDirectory(prefix="pgl-fspatch-") as working:
            working = Path(working)
            archive = self._download(f"{root}/{name}", working / name, size=self._remoteSize(f"{root}/{name}"), timeout=timeout, cacheDirectory=cacheDirectory)
            with tarfile.open(archive) as bundle: bundle.extractall(working, filter="data")
            patchDirectory = working / name.removesuffix(".tgz") / self.patchContexts[platformKey]
            if not patchDirectory.is_dir(): return []

            for checksumFile in sorted(patchDirectory.rglob("*.checksum")):
                patchFile = checksumFile.with_suffix("")
                relative = patchFile.relative_to(patchDirectory)
                expected = checksumFile.read_text(encoding="ascii", errors="replace").strip()
                if not patchFile.is_file() or md5(patchFile) != expected:
                    pglMessages.warning(f"Skipping FreeSurfer patch {relative}: it does not match its checksum.", level=1)
                    continue
                target = home / relative
                forced = Path(str(patchFile) + ".force").exists()
                if not target.exists() and not forced: continue
                if target.exists() and md5(target) == expected: continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink() or target.exists(): target.unlink()
                shutil.copy2(patchFile, target)
                if md5(target) != expected: raise ValueError(f"Patching {target} failed: its checksum does not match after copying.")
                updated.append(str(relative))
        return updated


# ============================================================================
def _subprocessQuiet(command):
    """Run a small housekeeping command, ignoring its output and failure."""
    import subprocess

    try:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600, check=False)
    except (OSError, subprocess.SubprocessError):
        pass


################################################################
# FastSurfer
################################################################
class pglFastSurfer(_pglSurferTool):
    """FastSurfer: fast deep-learning segmentation and FreeSurfer-compatible surfaces.

    directory:
        The FastSurfer folder (FASTSURFER_HOME), e.g. ~/proj/fastsurfer/2.6.1.
        Blank checks ~/proj/fastsurfer/2.6.1.

    pgl installs FastSurfer only on Apple-silicon Macs, from its macOS
    package, which bundles Python with PyTorch (using the GPU through MPS),
    the network checkpoints and a pruned FreeSurfer for the surface steps.
    Elsewhere, use pglFreeSurfer.

    install() downloads the package (about 0.8 GB; 2 GB installed), checks its
    published SHA-256, unpacks it into a user folder without an administrator
    password, and repeats the package's post-installation steps for that
    folder. The surface steps need the FreeSurfer license, the same file
    pglFreeSurfer uses (~/.pgl/freesurfer/license.txt by default).
    """

    toolName = "fastsurfer"
    toolLabel = "FastSurfer"
    commandProgram = "run_fastsurfer.sh"
    subjectFlags = ("--sid",)
    multipleInstallations = False
    resolvedLocationField = "directory"
    installationURL = "https://deep-mi.org/FastSurfer/stable/overview/install/MACOS.html"

    configurationFields = {
        "directory": {
            "type": "path",
            "default": "",
            "label": "FastSurfer folder",
            "help": "The FastSurfer folder (FASTSURFER_HOME), such as ~/proj/fastsurfer/2.6.1. Blank checks ~/proj/fastsurfer/2.6.1.",
        },
        "licenseFile": {
            "type": "path",
            "default": "",
            "label": "FreeSurfer license file",
            "help": "The FreeSurfer license.txt, needed for the surface steps. Blank uses FreeSurfer's license setting, $FS_LICENSE, then ~/.pgl/freesurfer/license.txt.",
        },
    }

    release = "2.6.1"
    defaultInstallPath = "~/proj/fastsurfer"
    packageURL = "https://github.com/Deep-MI/FastSurfer/releases/download/v{release}/FastSurfer-macos-darwin_arm64.pkg"
    packageSHA256 = "35c306712911e4a9b7cf777cda6e171f9e86a379d0dfafde3c1ba3b179055e5f"
    packageSize = 825129000
    # The package installs here; its scripts and python/bin entry points name this folder.
    packagedHomePrefix = "/Applications/FastSurfer"

    # ========================================================================
    @classmethod
    def _installedVersion(cls): return cls.release

    # ========================================================================
    @classmethod
    def _isHome(cls, path):
        """A FastSurfer folder has run_fastsurfer.sh, its bundled Python and the pruned FreeSurfer."""
        return (path / "run_fastsurfer.sh").is_file() and (path / "fs-pruned" / "SetUpFreeSurfer.sh").is_file() and any((path / "python" / "bin").glob("python3.*"))

    # ========================================================================
    def home(self):
        """This installation's FastSurfer folder, or None when it is not installed."""
        return type(self)._resolveHome(self.directory)

    # ========================================================================
    def licenseFile(self):
        """The license file: FastSurfer's own setting, else FreeSurfer's, else $FS_LICENSE or the pgl default."""
        settings = type(self)._settingsFromValues(type(self).getConfiguration(installation=self.installation))
        configured = settings.licenseFile.strip() or pglFreeSurfer._settingsFromValues(pglFreeSurfer.getConfiguration()).licenseFile
        return type(self)._licensePath(configured)

    # ========================================================================
    def environment(self, subjectsDirectory=None):
        """The environment for running FastSurfer, as its macos_setup_fastsurfer.sh makes it, for this folder.

        That script names the /Applications folder, so pgl builds the same
        environment: FASTSURFER_HOME, the bundled Python first on PATH,
        PYTHONPATH, and the pruned FreeSurfer's SetUpFreeSurfer.sh variables,
        plus FS_LICENSE and (optionally) SUBJECTS_DIR.
        """
        home = self.home()
        if home is None: raise FileNotFoundError("FastSurfer is not installed. Run pglFastSurfer().install().")
        environment = type(self)._sourcedEnvironment(home / "fs-pruned" / "SetUpFreeSurfer.sh", {"FREESURFER_HOME": str(home / "fs-pruned")})
        environment.update(FASTSURFER_HOME=str(home), PYTHONPATH=str(home), FS_LICENSE=str(self.licenseFile()))
        environment["PATH"] = ":".join([str(home / "python" / "bin"), str(home), environment["PATH"]])
        if subjectsDirectory is not None: environment["SUBJECTS_DIR"] = str(subjectsDirectory)
        return environment

    # ========================================================================
    @classmethod
    def _validateConfiguration(cls, *, configuration=None, timeout=10.0, cacheDirectory=None):
        """Check FastSurfer: find its folder, run run_fastsurfer.sh --version, check its Python and GPU, read a template with the pruned FreeSurfer, and check the license.

        Does not install anything or segment an image.
        """
        import math

        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite.")
        configuration = cls.getConfiguration() if configuration is None else _copyProvenance(configuration)
        settings = cls._settingsFromValues(configuration)
        report = {"toolName": cls.toolName, "label": cls.toolLabel, "status": "Unavailable", "available": False, "version": None, "location": None, "diagnostic": None, "details": {"platform": _getSurferPlatform()}}

        directory = settings.directory.strip() or None
        home = cls._resolveHome(directory)
        if home is None:
            if _getSurferPlatform() != "darwin_arm64":
                report.update(status="Not supported", diagnostic="pgl runs FastSurfer only on Apple-silicon Macs. Use pglFreeSurfer on this computer.")
                return report
            from pathlib import Path
            candidates = [Path(directory).expanduser().absolute()] if directory else cls._homeCandidates()
            return cls._missingInstallationReport(report, candidates)

        report["location"] = str(home)
        try:
            tool = cls(directory=str(home))
            licensePath = tool.licenseFile()
            report["details"]["licenseFile"] = str(licensePath)
            environment = tool.environment()
            probeTimeout = max(timeout, 120.0)

            result = pglExternalTool(executable="/bin/bash")._runCommand(arguments=[str(home / "run_fastsurfer.sh"), "--version"], environment=environment, timeout=probeTimeout, cacheDirectory=cacheDirectory)
            text = cls._readText(result).strip()
            report["version"] = text.splitlines()[0].strip() if text else None
            report["details"]["versionProbe"] = result.provenance

            # The bundled Python must import PyTorch; MPS is FastSurfer's GPU on a Mac.
            python = sorted((home / "python" / "bin").glob("python3.*"))[0]
            probe = "import torch, nibabel; print('torch', torch.__version__, 'mps', torch.backends.mps.is_available())"
            result = pglExternalTool(executable=str(python))._runCommand(arguments=["-s", "-c", probe], environment=environment, timeout=probeTimeout, cacheDirectory=cacheDirectory)
            report["details"]["python"] = cls._readText(result).strip()

            # The pruned FreeSurfer has no template volume, so read a small one written here.
            import tempfile
            from pathlib import Path
            import nibabel as nib
            import numpy as np
            with tempfile.TemporaryDirectory(prefix="pgl-fastsurfer-") as working:
                volume = Path(working) / "probe.nii.gz"
                nib.save(nib.Nifti1Image(np.zeros((7, 8, 9), np.uint8), np.diag([2.0, 2.0, 2.0, 1.0])), str(volume))
                result = pglExternalTool(executable=str(home / "fs-pruned" / "bin" / "mri_info"))._runCommand(arguments=[str(volume)], environment=environment, timeout=probeTimeout, cacheDirectory=cacheDirectory)
                if "7 x 8 x 9" not in cls._readText(result): raise ValueError("The pruned FreeSurfer's mri_info did not read a test volume as expected.")
        except Exception as error:
            report.update(status="Check failed", diagnostic=f"{type(error).__name__}: {error}")
            if isinstance(error, pglToolExecutionError): report["diagnostic"] += "\n" + cls._readText(error.result)[-2000:]
            return _copyProvenance(report)

        usable, problem = cls._checkLicense(licensePath)
        if not usable:
            report.update(status="No license", diagnostic=problem + "\nFastSurfer can segment without it (seg_only), but its surface steps need it.")
            return _copyProvenance(report)
        report.update(status="Available", available=True)
        return _copyProvenance(report)

    # ========================================================================
    def install(self, installPath=None, *, confirm=True, keepDownload=False, timeout=None, cacheDirectory=None):
        """Download FastSurfer's macOS package and unpack it into a user folder, then finish, save and validate it.

        installPath:
            Parent folder; FastSurfer goes in its <release> subfolder.
            None uses ~/proj/fastsurfer (so ~/proj/fastsurfer/2.6.1).
            The confirmation dialog offers to type another folder.

        confirm:
            False installs without asking, for scripted or remote setup.

        keepDownload:
            Keep the downloaded package after unpacking.

        After unpacking, repeats the package's post-installation steps for
        this folder: clears quarantine, points the bundled Python scripts at
        this folder, checks that Python imports its packages, precompiles it,
        and links the pruned FreeSurfer's unused programs as the package does.
        Returns the validation report, or None when cancelled or stopped.
        """
        import os
        import shutil
        import uuid
        from pathlib import Path

        from .pglMessages import pglMessages

        recorder = getExecutionRecorder()
        if recorder is not None and recorder.actionID is not None:
            raise RuntimeError("Install FastSurfer before starting scientific actions.")
        if _getSurferPlatform() != "darwin_arm64":
            pglMessages.warning("pgl installs FastSurfer only on Apple-silicon Macs. Use pglFreeSurfer on this computer.")
            return None

        url = self.packageURL.format(release=self.release)
        installPath = Path(installPath or self.defaultInstallPath).expanduser().absolute()
        licensePath = self.licenseFile()

        def details(parent):
            lines = [
                f"Package: {url}",
                f"Size: {self.packageSize / 1e9:.1f} GB download, about 2 GB installed (checked against its published SHA-256)",
                f"Install into: {parent / self.release}",
                f"Free space there: {self._freeBytes(parent) / 1e9:.0f} GB",
                "",
                "The package is unpacked into this folder without an administrator password, and its post-installation steps are repeated for that folder.",
                "",
                f"FreeSurfer license (for the surface steps): {licensePath}" + ("" if licensePath.is_file() else f" (not there yet: register at {self.registrationURL})"),
            ]
            return "\n".join(lines)

        if not self._isHome(installPath / self.release):
            installPath = self._chooseInstallPath(f"Install FastSurfer {self.release}?", details, installPath, confirm=confirm)
            if installPath is None: return None
        destination = installPath / self.release
        downloads = installPath / "downloads"

        try:
            if not self._isHome(destination):
                if destination.exists() and any(destination.iterdir()):
                    pglMessages.warning(f"{destination} already has files but is not a complete FastSurfer installation. Move it aside or choose another folder, then run install() again.")
                    return None
                if self._freeBytes(installPath) < 4e9:
                    pglMessages.warning(f"Installing FastSurfer needs about 4 GB free at {installPath}.")
                    return None
                package = self._download(url, downloads / Path(url).name, size=self.packageSize, sha256=self.packageSHA256, timeout=timeout, cacheDirectory=cacheDirectory)
                staging = installPath / f".staging-{self.release}-{uuid.uuid4().hex[:8]}"
                staging.mkdir(parents=True)
                try:
                    pglMessages.message(f"Unpacking {package.name}")
                    expanded = self._expandPackage(package, staging, timeout=timeout, cacheDirectory=cacheDirectory)
                    found = [path for path in expanded.glob("*/Payload/FastSurfer*") if path.is_dir() and self._isHome(path)]
                    if len(found) != 1: raise ValueError(f"Could not find one FastSurfer folder in the unpacked package (found {len(found)}).")
                    scripts = found[0].parent.parent / "Scripts"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists(): destination.rmdir()
                    os.rename(found[0], destination)
                    self._finishInstallation(destination, packagedHome=self.packagedHomePrefix + found[0].name.removeprefix("FastSurfer"), scripts=scripts, timeout=timeout, cacheDirectory=cacheDirectory)
                finally:
                    shutil.rmtree(staging, ignore_errors=True)
                if not keepDownload: package.unlink(missing_ok=True)
            self._saveDirectory(destination)
            type(self)._environmentCache.clear()
        except Exception as error:
            pglMessages.warning(f"FastSurfer installation stopped: {type(error).__name__}: {error}")
            return None

        report = type(self)._validateConfiguration(configuration=type(self).getConfiguration(installation=self.installation), timeout=120.0, cacheDirectory=cacheDirectory)
        self.lastAvailability = report
        if report["available"]:
            pglMessages.message(f"FastSurfer {self.release} is installed and validated at {destination}.\n{report['details'].get('python', '')}")
        elif report["status"] == "No license":
            pglMessages.message(f"FastSurfer {self.release} is installed at {destination}.\n{report['diagnostic']}\nThen check it with pglFastSurfer.validate().")
        else:
            pglMessages.warning(f"FastSurfer was installed at {destination} but did not validate: {report['diagnostic']}")
        return report

    # ========================================================================
    @classmethod
    def fastSurferCommand(cls, *, subjectID=None, threads=None, device="auto", highResolution=False, threeTesla=True, segmentationOnly=False, freesurferParcellation=True, license=True, extraArguments=()):
        """run_fastsurfer.sh's command line for these options (run's), as text.

        Values decided where it runs are placeholders: {input} and {subjects}
        (the input image and subjects folder), {subject} (subjectID=None: the
        subjectID given to run), {license} (the FreeSurfer license file;
        license=False leaves --fs_license out), {threads} (threads=None: every
        CPU thread there), {voxelSize} (highResolution=None: min when the input
        voxels are smaller than 0.95 mm, else 1) and {threeTesla}
        (threeTesla=None: --3T when run is told the scan is 3T). run(command=...)
        runs such a command line, edited or not.
        """
        if device not in ("auto", "mps", "cpu"): raise ValueError("device must be 'auto', 'mps' or 'cpu'.")
        words = ["run_fastsurfer.sh", "--t1", "{input}", "--sid", "{subject}" if subjectID is None else str(subjectID), "--sd", "{subjects}", "--device", device, "--vox_size", "{voxelSize}" if highResolution is None else ("min" if highResolution else "1")]
        if license: words += ["--fs_license", "{license}"]
        words += ["--threads", "{threads}" if threads is None else str(int(threads))]
        if threeTesla is None: words.append("{threeTesla}")
        elif threeTesla: words.append("--3T")
        if segmentationOnly: words.append("--seg_only")
        elif freesurferParcellation: words.append("--fsaparc")
        return cls._joinCommand(words + [str(argument) for argument in extraArguments])

    # ========================================================================
    def run(self, inputImage, *, subjectsDirectory, subjectID=None, threads=None, device="auto", highResolution=False, threeTesla=True, segmentationOnly=False, freesurferParcellation=True, extraArguments=(), command=None, timeout=None, cacheDirectory=None):
        """Run FastSurfer (run_fastsurfer.sh) on one T1-weighted image, making subjectsDirectory/subjectID.

        subjectID:
            The subject folder's name (None: "subject"); a command's {subject} placeholder.
        threads:
            Thread budget (--threads); None uses every CPU thread here (FastSurfer alone uses 1).
        device:
            "auto" (the Apple-silicon GPU through MPS when available), "mps" or "cpu".
        highResolution:
            Keep sub-millimeter voxels (--vox_size min) instead of 1 mm.
        threeTesla:
            Use the 3T atlas for the talairach registration (--3T).
        segmentationOnly:
            Only the segmentation (--seg_only): minutes, and no license needed.
        freesurferParcellation:
            Also make FreeSurfer's Desikan aparc and ribbon (--fsaparc), so
            the outputs have the same files as recon-all.
        extraArguments:
            More run_fastsurfer.sh options, appended as given.
        command:
            A run_fastsurfer.sh command line to run instead of the one these
            options make (fastSurferCommand, whose placeholders it may use;
            {voxelSize} is min when highResolution is True, else 1). The
            subject is the one it names with --sid; with --seg_only only the
            segmentation is checked.

        The surfaces need the FreeSurfer license; a full run takes roughly
        20-60 minutes. Returns the pglToolResult, after checking the
        segmentation (and surfaces) were made. Within an action, failures
        raise; otherwise they warn and return None.
        """
        import os
        from pathlib import Path

        try:
            if device not in ("auto", "mps", "cpu"): raise ValueError("device must be 'auto', 'mps' or 'cpu'.")
            if segmentationOnly:
                home = self.home()
                if home is None: raise ValueError("FastSurfer is not installed. Install it with pglFastSurfer().install().")
                licensePath = self.licenseFile()
            else:
                home, licensePath = self._checkReady()
            source = self._checkInputImage(inputImage)
            subjectsDirectory = Path(subjectsDirectory).expanduser().absolute()
            # the options make a command line (as the action dialogs show it), and that is what runs
            if command is None:
                command = type(self).fastSurferCommand(subjectID=subjectID, threads=threads, device=device, highResolution=bool(highResolution), threeTesla=bool(threeTesla), segmentationOnly=segmentationOnly,
                                                       freesurferParcellation=freesurferParcellation, license=licensePath.is_file(), extraArguments=extraArguments)
            else:
                segmentationOnly = "--seg_only" in type(self)._commandWords(command)
            subjectID = type(self).commandSubject(command, subjectID)
            if not subjectID: raise ValueError("The FastSurfer command must name its subject with --sid.")
            values = {"input": source, "subjects": subjectsDirectory, "subject": subjectID, "license": licensePath, "threads": os.cpu_count() or 1, "voxelSize": "min" if highResolution else "1",
                      "threeTesla": "--3T" if threeTesla else ""}
            arguments = [str(home / "run_fastsurfer.sh")] + type(self)._commandArguments(command, values)
            required = ["mri/orig.mgz", "mri/aparc.DKTatlas+aseg.deep.mgz"]
            if not segmentationOnly: required += ["mri/aseg.mgz", "surf/lh.white", "surf/rh.white", "surf/lh.pial", "surf/rh.pial"]
            return self._runReconstruction("/bin/bash", arguments, subjectDirectory=subjectsDirectory / subjectID, required=required, environment=self.environment(subjectsDirectory=subjectsDirectory), timeout=timeout, cacheDirectory=cacheDirectory, label="FastSurfer")
        except (ValueError, OSError) as error:
            return self._stopBeforeRunning("FastSurfer", error)

    # ========================================================================
    def _finishInstallation(self, home, *, packagedHome, scripts, timeout=None, cacheDirectory=None):
        """Repeat the package's postinstall script for home instead of its /Applications folder."""
        from .pglMessages import pglMessages

        _subprocessQuiet(["/usr/bin/xattr", "-dr", "com.apple.quarantine", str(home)])

        # Entry-point scripts in python/bin start with #!<packagedHome>/python/bin/python3.x.
        oldPrefix, newPrefix = f"#!{packagedHome}/".encode(), f"#!{home}/".encode()
        for path in (home / "python" / "bin").iterdir():
            if not path.is_file() or path.is_symlink(): continue
            with path.open("rb") as stream: first = stream.read(len(oldPrefix))
            if first != oldPrefix: continue
            content = path.read_bytes()
            path.write_bytes(newPrefix + content[len(oldPrefix):])

        python = sorted((home / "python" / "bin").glob("python3.*"))[0]
        runner = pglExternalTool(executable=str(python))
        runner._runCommand(arguments=["-s", "-c", "import torch, numpy, nibabel"], timeout=600, cacheDirectory=cacheDirectory)

        pglMessages.message("Precompiling FastSurfer's Python (a few minutes)")
        folders = [str(home / name) for name in ("python/lib", "FastSurferCNN", "CerebNet", "HypVINN", "CorpusCallosum", "recon_surf") if (home / name).exists()]
        try:
            runner._runCommand(arguments=["-s", "-m", "compileall", "-q", *folders], timeout=timeout, cacheDirectory=cacheDirectory)
        except pglToolExecutionError:
            pass  # As in the package: precompiling only saves startup time.

        freesurferHome = home / "fs-pruned"
        linkScript = scripts / "link_fs.sh"
        if linkScript.is_file():
            pglExternalTool(executable="/bin/bash")._runCommand(arguments=[str(linkScript), str(freesurferHome)], timeout=600, cacheDirectory=cacheDirectory)
        for link, target in ((freesurferHome / "bin" / "fspython", python), (freesurferHome / "bin" / "fs_time", home / "recon_surf" / "fs_time")):
            if link.is_symlink() or link.exists(): link.unlink()
            link.symlink_to(target)


################################################################
# Neuropythy: the Benson retinotopic atlas
################################################################
class pglNeuropythy(_pglSurferTool):
    """Neuropythy: anatomical atlases (the Benson retinotopy atlas) put on a FreeSurfer subject.

    directory:
        Neuropythy's folder, a Python environment of its own, e.g.
        ~/proj/neuropythy/0.13.0. Blank checks ~/proj/neuropythy/0.13.0, then
        /opt/neuropythy/0.13.0 (in PGL's runner containers).

    install() makes that environment (with this Python's venv, no
    administrator password) and installs neuropythy from PyPI into it.

    atlas() runs neuropythy's atlas command on a FreeSurfer subject folder
    (made by recon-all or FastSurfer): it carries an atlas on fsaverage onto
    the subject through its sphere.reg. The Benson atlas (benson14, version
    4.0, bundled with neuropythy; Benson & Winawer 2018) gives each vertex
    of visual cortex its visual area (varea: 1 V1, 2 V2, 3 V3, 4 hV4, 5 VO1,
    6 VO2, 7 LO1, 8 LO2, 9 TO1, 10 TO2, 11 V3b, 12 V3a), eccentricity
    (eccen, degrees), polar angle (angle, degrees) and pRF size (sigma,
    degrees), written as surf/lh.benson14_varea.mgz and the like (and, with
    volumeExport, mri/benson14_varea.mgz on the subject's grid). The
    fsaverage subject comes from FreeSurfer (pglFreeSurfer), which must be
    installed. No license is needed.
    """

    toolName = "neuropythy"
    toolLabel = "Neuropythy"
    multipleInstallations = False
    resolvedLocationField = "directory"
    installationURL = "https://github.com/noahbenson/neuropythy"
    commandProgram = "neuropythy"
    subjectFlags = ()

    configurationFields = {
        "directory": {
            "type": "path",
            "default": "",
            "label": "Neuropythy folder",
            "help": "Neuropythy's own Python environment, such as ~/proj/neuropythy/0.13.0. Blank checks ~/proj/neuropythy/0.13.0, then /opt/neuropythy/0.13.0 (in runner containers).",
        },
    }

    release = "0.13.0"
    defaultInstallPath = "~/proj/neuropythy"
    # where PGL's runner containers have it (container/Dockerfile), checked after defaultInstallPath
    containerInstallPath = "/opt/neuropythy"
    # the visual areas of the Benson atlas, by their varea number
    bensonAreas = {1: "V1", 2: "V2", 3: "V3", 4: "hV4", 5: "VO1", 6: "VO2", 7: "LO1", 8: "LO2", 9: "TO1", 10: "TO2", 11: "V3b", 12: "V3a"}

    # ========================================================================
    @classmethod
    def _installedVersion(cls): return cls.release

    # ========================================================================
    @classmethod
    def _homeCandidates(cls):
        """~/proj/neuropythy/<release>, then /opt/neuropythy/<release> (in PGL's runner containers)."""
        from pathlib import Path

        return super()._homeCandidates() + [Path(cls.containerInstallPath) / cls.release]

    # ========================================================================
    @classmethod
    def _isHome(cls, path):
        """A neuropythy folder is a Python environment with neuropythy installed."""
        return (path / "bin" / "python").is_file() and any((path / "lib").glob("python3.*/site-packages/neuropythy/__init__.py"))

    # ========================================================================
    def home(self):
        """This installation's folder, or None when it is not installed."""
        return type(self)._resolveHome(self.directory)

    # ========================================================================
    def licenseFile(self):
        """Neuropythy needs no license; FreeSurfer's (for fsaverage) is not needed either."""
        return None

    # ========================================================================
    def _checkReady(self):
        """(home, FreeSurfer's subjects folder, which holds fsaverage) when both are installed; raises ValueError saying what to fix otherwise."""
        home = self.home()
        if home is None: raise ValueError("Neuropythy is not installed. Install it with pglNeuropythy().install(), then check it with pglNeuropythy.validate().")
        freesurfer = pglFreeSurfer().home()
        if freesurfer is None or not (freesurfer / "subjects" / "fsaverage" / "surf" / "lh.sphere").is_file():
            raise ValueError("Neuropythy needs FreeSurfer's fsaverage subject. Install FreeSurfer with pglFreeSurfer().install().")
        return home, freesurfer / "subjects"

    # ========================================================================
    def environment(self, subjectsDirectory=None):
        """The environment for neuropythy: FreeSurfer's subjects folder (fsaverage) on its subject path, and no user site packages."""
        import os

        _, fsSubjects = self._checkReady()
        paths = [str(subjectsDirectory)] if subjectsDirectory is not None else []
        # neuropythy reads SUBJECTS_DIR as a list of folders to find subjects (and fsaverage) in
        environment = {"SUBJECTS_DIR": os.pathsep.join(paths + [str(fsSubjects)]), "FREESURFER_HOME": str(fsSubjects.parent), "PYTHONNOUSERSITE": "1"}
        # neuropythy keeps downloaded data here; it needs none for the bundled atlases
        environment["NPYTHY_DATA_CACHE_ROOT"] = str(self.home() / "cache")
        return environment

    # ========================================================================
    @classmethod
    def _validateConfiguration(cls, *, configuration=None, timeout=10.0, cacheDirectory=None):
        """Check neuropythy: find its folder, import it with its Python, and find the Benson atlas and FreeSurfer's fsaverage.

        Does not install anything or run an atlas.
        """
        import math

        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite.")
        configuration = cls.getConfiguration() if configuration is None else _copyProvenance(configuration)
        settings = cls._settingsFromValues(configuration)
        report = {"toolName": cls.toolName, "label": cls.toolLabel, "status": "Unavailable", "available": False, "version": None, "location": None, "diagnostic": None, "details": {}}

        directory = settings.directory.strip() or None
        home = cls._resolveHome(directory)
        if home is None:
            from pathlib import Path
            candidates = [Path(directory).expanduser().absolute()] if directory else cls._homeCandidates()
            return cls._missingInstallationReport(report, candidates)

        report["location"] = str(home)
        try:
            tool = cls(directory=str(home))
            environment = tool.environment()
            cls._checkEnvironment(home, cacheDirectory=cacheDirectory)
            probe = ("import os, neuropythy; from neuropythy.util import library_path; "
                     "atlas = os.path.join(library_path(), 'data', 'fsaverage', 'surf', 'lh.benson14_varea.v4_0.mgz'); "
                     "print(neuropythy.__version__); print(os.path.isfile(atlas))")
            result = pglExternalTool(executable=str(home / "bin" / "python"))._runCommand(arguments=["-s", "-c", probe], environment=environment, timeout=max(timeout, 120.0), cacheDirectory=cacheDirectory)
            lines = cls._readText(result).strip().splitlines()
            report["version"] = lines[0].strip() if lines else None
            report["details"]["fsaverage"] = environment["SUBJECTS_DIR"]
            if lines[-1:] != ["True"]: raise ValueError("neuropythy does not have the Benson atlas (benson14 version 4.0).")
        except Exception as error:
            report.update(status="Check failed", diagnostic=f"{type(error).__name__}: {error}")
            if isinstance(error, pglToolExecutionError): report["diagnostic"] += "\n" + cls._readText(error.result)[-2000:]
            return _copyProvenance(report)
        report.update(status="Available", available=True)
        return _copyProvenance(report)

    # ========================================================================
    def install(self, installPath=None, *, confirm=True, timeout=None, cacheDirectory=None):
        """Make a Python environment for neuropythy and install it there from PyPI, then save and validate it.

        installPath:
            Parent folder; neuropythy goes in its <release> subfolder.
            None uses ~/proj/neuropythy (so ~/proj/neuropythy/0.13.0).
            The confirmation dialog offers to type another folder.
        confirm:
            False installs without asking, for scripted or remote setup.

        Returns the validation report, or None when cancelled or stopped.
        """
        import shutil
        import sys
        from pathlib import Path

        from .pglMessages import pglMessages

        recorder = getExecutionRecorder()
        if recorder is not None and recorder.actionID is not None:
            raise RuntimeError("Install neuropythy before starting scientific actions.")
        installPath = Path(installPath or self.defaultInstallPath).expanduser().absolute()

        def details(parent):
            return "\n".join([
                f"Package: neuropythy {self.release} from PyPI, with its dependencies (about 260 MB installed)",
                f"Install into: {parent / self.release}, a Python environment of its own made with {sys.executable}",
                f"Free space there: {self._freeBytes(parent) / 1e9:.0f} GB",
                "",
                "No administrator password is needed. The Benson atlas comes with neuropythy; fsaverage comes from FreeSurfer, which must be installed too.",
            ])

        if not self._isHome(installPath / self.release):
            installPath = self._chooseInstallPath(f"Install neuropythy {self.release}?", details, installPath, confirm=confirm)
            if installPath is None: return None
        destination = installPath / self.release

        try:
            if not self._isHome(destination):
                if destination.exists() and any(destination.iterdir()):
                    pglMessages.warning(f"{destination} already has files but is not a neuropythy installation. Move it aside or choose another folder, then run install() again.")
                    return None
                installPath.mkdir(parents=True, exist_ok=True)
                try:
                    pglMessages.message(f"Making a Python environment at {destination}")
                    # made at its final path (a venv names its folder in its scripts), then filled; a failure removes it. Its Python is a
                    # copy (--copies), not a link: commands run through a link resolve to the base Python, which would install into its environment
                    pglExternalTool(executable=sys.executable)._runCommand(arguments=["-m", "venv", "--copies", str(destination)], timeout=timeout or 600, cacheDirectory=cacheDirectory)
                    python = destination / "bin" / "python"
                    self._checkEnvironment(destination, cacheDirectory=cacheDirectory)
                    pglMessages.message(f"Installing neuropythy {self.release} from PyPI")
                    for arguments in (["-m", "pip", "install", "--no-input", "--upgrade", "pip"], ["-m", "pip", "install", "--no-input", f"neuropythy=={self.release}"]):
                        pglExternalTool(executable=str(python))._runCommand(arguments=arguments, environment={"PYTHONNOUSERSITE": "1"}, timeout=timeout or 1800, cacheDirectory=cacheDirectory, streamOutput=True)
                    if not self._isHome(destination): raise ValueError("neuropythy did not install into the environment.")
                except Exception:
                    shutil.rmtree(destination, ignore_errors=True)
                    raise
            self._saveDirectory(destination)
        except Exception as error:
            pglMessages.warning(f"Neuropythy installation stopped: {type(error).__name__}: {self._installationDiagnostic(error)}")
            return None

        report = type(self)._validateConfiguration(configuration=type(self).getConfiguration(installation=self.installation), timeout=120.0, cacheDirectory=cacheDirectory)
        self.lastAvailability = report
        if report["available"]: pglMessages.message(f"Neuropythy {report['version']} is installed and validated at {destination}.")
        else: pglMessages.warning(f"Neuropythy was installed at {destination} but did not validate: {report['diagnostic']}")
        return report

    # ========================================================================
    @staticmethod
    def _checkEnvironment(home, *, cacheDirectory=None):
        """Raise ValueError unless home/bin/python, run as pgl runs commands, is the Python of the environment home (not another's)."""
        import os

        result = pglExternalTool(executable=str(home / "bin" / "python"))._runCommand(arguments=["-s", "-c", "import sys; print(sys.prefix)"], environment={"PYTHONNOUSERSITE": "1"}, timeout=60, cacheDirectory=cacheDirectory)
        prefix = pglNeuropythy._readText(result).strip().splitlines()[-1:]
        if [os.path.realpath(value) for value in prefix] != [os.path.realpath(home)]:
            raise ValueError(f"{home / 'bin' / 'python'} runs the Python of {prefix[0] if prefix else 'another environment'}, not of {home}; nothing was installed.")

    # ========================================================================
    @staticmethod
    def _installationDiagnostic(error):
        """The error, with the last lines of a failed command's output."""
        return pglGLMsingle._installationDiagnostic(error)

    ################################################################
    # Put atlases on a subject
    ################################################################
    @classmethod
    def atlasCommand(cls, *, atlases=("benson14",), volumeExport=True, extraArguments=()):
        """neuropythy's atlas command line for these options (atlas's), as text; {subject} stands for the subject folder.
        atlas(command=...) runs such a command line, edited or not."""
        words = ["neuropythy", "atlas", "{subject}", "--atlases=" + ",".join(atlases), "--verbose"]
        if volumeExport: words.append("--volume-export")
        return cls._joinCommand(words + [str(argument) for argument in extraArguments])

    # ========================================================================
    def atlas(self, subjectDirectory, *, atlases=("benson14",), volumeExport=True, extraArguments=(), command=None, timeout=None, cacheDirectory=None):
        """Put atlases (default: the Benson atlas, benson14) on the FreeSurfer subject in subjectDirectory, writing their files into it.

        Runs neuropythy's atlas command (atlasCommand) with neuropythy's own
        Python: surf/<hemi>.<atlas>_<quantity>.mgz for each atlas, and, with
        volumeExport, mri/<atlas>_<quantity>.mgz on the subject's grid.
        command: an atlas command line to run instead of the one these
        options make ({subject} is the subject folder). Existing atlas files
        are not overwritten, so run it on a copy of the subject folder.
        Takes a minute or two. Returns the pglToolResult, after checking each
        hemisphere's benson14_varea.mgz was made when the Benson atlas was
        asked for. Within an action, failures raise; otherwise they warn and
        return None.
        """
        from pathlib import Path

        from .pglMessages import pglMessages

        self.lastResult = None
        recorder = getExecutionRecorder()
        try:
            home, _ = self._checkReady()
            self._checkEnvironment(home, cacheDirectory=cacheDirectory)
            subjectDirectory = Path(subjectDirectory).expanduser().absolute()
            for role in ("surf/lh.sphere.reg", "surf/rh.sphere.reg", "surf/lh.white", "surf/rh.white"):
                if not (subjectDirectory / role).is_file(): raise ValueError(f"{subjectDirectory} is not a complete FreeSurfer subject: it has no {role}.")
            if command is None: command = type(self).atlasCommand(atlases=atlases, volumeExport=volumeExport, extraArguments=extraArguments)
            words = type(self)._commandWords(command)
            if words[1:2] != ["atlas"]: raise ValueError("The neuropythy command must be neuropythy atlas ….")
            arguments = ["-s", "-m", "neuropythy"] + type(self)._commandArguments(command, {"subject": subjectDirectory})
            result = pglExternalTool(executable=str(home / "bin" / "python"))._runCommand(arguments=arguments, environment=self.environment(subjectDirectory.parent), timeout=timeout, cacheDirectory=cacheDirectory, streamOutput=True)
            self.lastResult = result
            if "benson14" in command:
                missing = [role for role in ("surf/lh.benson14_varea.mgz", "surf/rh.benson14_varea.mgz") if not (subjectDirectory / role).is_file()]
                if missing: raise ValueError(f"neuropythy finished but did not make: {', '.join(missing)}.")
            return result
        except Exception as error:
            if isinstance(error, pglToolExecutionError): self.lastResult = error.result
            if recorder is not None and recorder.actionID is not None: raise
            pglMessages.warning(f"neuropythy atlas stopped: {type(error).__name__}: {error}")
            return None
