################################################################
#   filename: pglActions.py
#    purpose: actions
#         by: JLG
#       date: Sept 12, 2026
################################################################

from .pglMessages import pglMessages
from .pglActionProgress import actionProgress
from .pglSettings import pglTraitSettings
from pathlib import Path
from .pglExperiment import pglEventSegment
from .pglSettings import pglSettings
from .pglDialog import pglDialogs
from typing import Annotated
from .pglChoose import pglChoose
from .pglPipeline import pglAction
from .pglSession import pglSession, pglMNE
import numpy as np
from numbers import Integral
import matplotlib.pyplot as plt
from fsspec import AbstractFileSystem
from traitlets import Any, HasTraits, Enum, Float, Int, List, Tuple, TraitError, Unicode, Dict, default, link, Bool, TraitType, Instance, validate
import pandas as pd
from .pglExperiment import pglEventTrial, pglEventSegment
import matplotlib
from tqdm.auto import tqdm
from .pglSettings import pglImportSettings
from .pglPipeline import pglActionCollection

#################################
# Collection of predefined actions
#################################
class pglActions(pglActionCollection):
    # the color the viewers draw its actions in (blue: loading and other actions on any session; pglActionCollection.color)
    color = "#4a6fa5"

    #+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+
    # loadSession
    #+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+
    class loadSession(pglAction):
        # settings
        selectedPaths = List(Unicode(), help="Paths of runs selected for loading")
        filesystemPrefix = Unicode("", help="Filesystem prefix like ssh:// which can be set if the files are not local")
        sortByAcquisitionTime = Bool(True, help="Load runs in acquisition-time order, oldest first. If False, preserve the chooser's order.")
        
        ################################
        # configure
        ################################
        def configure(self, fullDataPath: str | list=None, settings: pglImportSettings=None, settingsName: str=None, experimentName: str=None, subjectID: str=None, sessionName: str=None, runName: str=None, filesystem: AbstractFileSystem=None, filesystemPrefix: str=None, dataPath: str=None, sortByAcquisitionTime: bool=True) -> None:
            """Choose valid runs and optionally sort oldest first.

            fullDataPath is the path of a run, or a list of run paths (e.g. all
            the runs of a session), to load without a dialog.

            Uses startDateTime when every selected run has a valid,
            timezone-aware timestamp. Otherwise uses startTime for the
            entire selection, assuming those values share a comparable clock.

            Equal timestamps preserve chooser order.
            sortByAcquisitionTime=False preserves chooser order without
            reading acquisition timestamps.
            """
            import json
            import math
            import posixpath
            from datetime import datetime, timezone
            from .pglPipeline import pglActionStatus

            # Clear previous configuration if this action instance is reused.
            self.status = pglActionStatus.INITIALIZED
            self.selectedPaths = []
            self.filesystemPrefix = ""
            self.selectedFilesystem = None

            if type(sortByAcquisitionTime) is not bool:
                raise ValueError("sortByAcquisitionTime must be True or False.")

            self.sortByAcquisitionTime = sortByAcquisitionTime

            filesystem, runList, filesystemPrefix = pglChoose.getSessionRuns(fullDataPath=fullDataPath, settings=settings, settingsName=settingsName, experimentName=experimentName, subjectID=subjectID, sessionName=sessionName, runName=runName, filesystem=filesystem, filesystemPrefix=filesystemPrefix, dataPath=dataPath)

            if filesystem is None:
                return

            requiredFiles = ("experimentSettings.json", "settings.json", "data.json", "state.json", "pgl.json")
            validPaths = []

            for runPath in runList:
                try:
                    if not filesystem.isdir(runPath):
                        pglMessages.warning(f"Skipping invalid run {runPath!r}: directory does not exist or is not a directory.", level=1)
                        continue

                    missingFiles = [filename for filename in requiredFiles if not filesystem.isfile(posixpath.join(runPath, filename))]

                    if missingFiles:
                        pglMessages.warning(f"Skipping incomplete run {runPath!r}: missing required files: {', '.join(missingFiles)}.", level=1)
                        continue

                except OSError as error:
                    pglMessages.warning(f"Skipping inaccessible run {runPath!r}: {error}", level=1)
                    continue

                validPaths.append(runPath)

            if not validPaths:
                pglMessages.warning("No valid run directories remain; session was not loaded.", level=1)
                return

            if self.sortByAcquisitionTime:
                runTimes = []

                for runPath in validPaths:
                    dataFile = posixpath.join(runPath, "data.json")

                    try:
                        # Read JSON without reconstructing experiment, event, task, or display objects.
                        with filesystem.open(dataFile, "rt", encoding="utf-8") as source:
                            document = json.load(source)

                        if not isinstance(document, dict):
                            raise ValueError("data.json must contain a JSON object.")

                    except (OSError, ValueError) as error:
                        pglMessages.warning(f"Cannot read acquisition metadata for {runPath!r}: {error} Session loading was not configured.", level=1)
                        return

                    acquiredAt = None
                    value = document.get("startDateTime")

                    if isinstance(value, str) and value.strip():
                        try:
                            parsed = datetime.fromisoformat(value.strip())

                            if parsed.tzinfo is not None and parsed.utcoffset() is not None:
                                acquiredAt = parsed.astimezone(timezone.utc)

                        except (ValueError, OverflowError):
                            pass

                    runTimes.append({"path": runPath, "startDateTime": acquiredAt, "startTime": document.get("startTime")})

                if all(record["startDateTime"] is not None for record in runTimes):
                    sortField = "startDateTime"
                else:
                    # Never mix calendar timestamps and getSecs() values within the same sort.
                    sortField = "startTime"

                    for record in runTimes:
                        value = record["startTime"]

                        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                            pglMessages.warning(f"Cannot order run {record['path']!r}: fallback startTime is missing or invalid. Session loading was not configured. Use sortByAcquisitionTime=False to preserve chooser order.", level=1)
                            return

                    pglMessages.warning("Some runs lack usable startDateTime values; sorting all selected runs by startTime instead. This assumes their startTime values share a comparable clock.", level=0)

                # Stable sorting preserves chooser order for equal times.
                runTimes.sort(key=lambda record: record[sortField])
                validPaths = [record["path"] for record in runTimes]

            # Record the actual loading order.
            # Record the actual loading order and source filesystem.
            self.selectedPaths = validPaths
            self.selectedFilesystem = filesystem
            self.filesystemPrefix = filesystemPrefix or ""
            super().configure()
            
        ################################
        # run
        ################################
        def _run(self, session=None):
            """Load behavioral runs into a new or existing session.

            Args:
                session (pglSession or None): Existing session to append to.
                    If None, create and return a new session.

            Returns:
                pglSession: The new session or the same supplied session.

            Existing runs retain their order. Incoming runs are appended in
            configured order. Repeated loading can append duplicate runs.

            MRI, MNE, checkpoint information, and other existing session
            contents are preserved.
            """
            from .pglSession import pglSession

            if session is not None and not isinstance(session, pglSession):
                raise TypeError("session must be a pglSession or None.")

            if not self.selectedPaths:
                raise ValueError("No runs selected. Configure loadSession before running it.")

            filesystem = getattr(self, "selectedFilesystem", None)
            if filesystem is None:
                from .pglStorage import pglStorage

                filesystem, _, _ = pglStorage.validateFilesystem(dataPath=self.selectedPaths[0], filesystemPrefix=self.filesystemPrefix)
                if filesystem is None:
                    raise ValueError("Could not open the recorded behavioral source. Check its availability or reconfigure loadSession.")

            # Construct all incoming run objects before changing an existing
            # session. Run contents remain lazy, as in normal session loading.
            incomingSession = pglSession(
                filesystem=filesystem,
                filesystemPrefix=self.filesystemPrefix,
                runList=self.selectedPaths
            )

            if session is None:
                return incomingSession

            # Each incoming run retains its own source filesystem.
            # Do not replace the existing session's filesystem or modalities.
            # Assign a new list so trait observers receive the change.
            session.runs = list(session.runs or []) + list(incomingSession.runs or [])

            return session
        
    ################################################################
    # Publish editable notebooks and browse their saved outputs
    ################################################################
    class saveNotebook(pglAction):
        """Archive the calling notebook and publish a session checkpoint.

        Save the .ipynb in the editor before running this action. By default,
        the action uses the kernel's notebook path and its `session` variable.
        checkpointName names the database checkpoint published afterwards.
        Set saveSession=False to keep the product in the working session.

        A notebook byte-for-byte identical to one already saved is not archived
        again. Otherwise a dialog confirms the save and lets the user edit the
        notebook's name; confirm=False saves without it. Every save is kept.
        Notebooks may share a name: displayNotebook(name) opens the newest, and
        the others open by their number from printNotebooks(). The name
        actually used is recorded in history.
        """

        notebookFile = Unicode("", isPath=True, pathType="file", help="Path to a saved .ipynb file. Defaults to the calling notebook.")
        outputName = Unicode("", help="Product title. Defaults to the notebook's filename stem.")
        outputLabel = Unicode("", help="Readable title of the product, shown in the database viewer's history. Blank uses \"Notebook\" and the notebook's file name.")
        confirm = Bool(True, help="Show a dialog to confirm the save and edit the notebook's name. False saves under outputName without asking.")
        checkpointName = Unicode("", help="Name of the database checkpoint published after archiving. Blank publishes it without a name.")
        saveSession = Bool(True, help="Publish a database checkpoint after recording the notebook product in session history.")

        _kind = "notebook"
        _mediaExtensions = {
            "application/json": "json", "application/pdf": "pdf",
            "image/png": "png", "image/jpeg": "jpg", "image/gif": "gif",
            "image/webp": "webp", "image/svg+xml": "svg",
        }

        # ================================================================
        def run(self, session=None):
            """Resolve notebook defaults and save after action history is complete."""
            import os

            try:
                from IPython import get_ipython
            except ImportError:
                shell = None
            else:
                shell = get_ipython()
            namespace = shell.user_ns if shell is not None else {}

            if session is None: session = namespace.get("session")
            if not isinstance(session, pglSession):
                pglMessages.warning("Load a PGL session into the notebook variable `session`, or pass session=yourSession.")
                return None

            configuredPath = self.notebookFile
            notebookPath = configuredPath or namespace.get("__vsc_ipynb_file__") or os.environ.get("JPY_SESSION_NAME")
            if not notebookPath:
                pglMessages.warning("Could not identify the calling notebook. Save it in your editor and pass the .ipynb path as notebookFile.")
                return None
            try:
                source = Path(notebookPath).expanduser().resolve()
                if source.suffix.lower() != ".ipynb" or not source.is_file():
                    raise ValueError("Save the notebook in your editor and use a .ipynb path accessible to this kernel.")
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                pglMessages.warning(f"Could not open notebook {notebookPath!r}. {error} You can pass the path as notebookFile.")
                return None

            name = self._resolveSaveName(session, source)
            if name is None: return None

            # Record the resolved path and name in history while keeping
            # automatic discovery and defaults for later runs of this action
            # instance.
            configuredName = self.outputName
            self.notebookFile, self.outputName = str(source), name
            try:
                result = super().run(session=session)
            finally:
                self.notebookFile, self.outputName = configuredPath, configuredName

            if result is None: return result
            if not self.saveSession:
                if self.checkpointName.strip():
                    pglMessages.warning(f"checkpointName {self.checkpointName!r} was not used because saveSession=False. Publish later with session.saveSession({self.checkpointName.strip()!r}).", level=1)
                return result
            try:
                if result.saveSession(self.checkpointName.strip() or None) is not None: return result
            except Exception as error:
                pglMessages.warning(f"The notebook was archived in the working session. Database publication did not finish cleanly ({type(error).__name__}: {error}). Check the database before retrying with session.saveSession().")
            else:
                pglMessages.warning("The notebook was archived in the working session. See the database message above for the publication outcome and recovery steps.")
            return result

        # ================================================================
        def _resolveSaveName(self, session, source):
            """Check the notebook against saved ones and return the name to use.

            Returns None, after a message, when the notebook is identical to a
            saved one or the user cancels. Otherwise confirms the save in a
            dialog where the name can be edited, or with confirm=False reports
            what is being saved, and returns the name.
            """
            import hashlib
            from datetime import datetime
            from time import time

            try:
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                secondsSinceSave = time() - source.stat().st_mtime
            except OSError as error:
                pglMessages.warning(f"Could not read notebook {str(source)!r}. {error}")
                return None

            saved = session._savedNotebooks()

            def savedAgo(item):
                """Describe how long ago a saved notebook was archived."""
                try:
                    return f"{self._describeAge((datetime.now().astimezone() - datetime.fromisoformat(item['savedAt'])).total_seconds())} ago"
                except (TypeError, ValueError):
                    return "at an unrecorded time"

            # A byte-identical file has nothing new to archive. Notebooks saved
            # before sourceSha256 was recorded never match.
            for number in reversed(range(len(saved))):
                if saved[number]["metadata"].get("sourceSha256") == digest:
                    pglMessages.message(
                        f"{source.name} (last saved in your editor {self._describeAge(secondsSinceSave)} ago) is identical to saved notebook {number}, "
                        f"{saved[number]['name']!r}, archived {savedAgo(saved[number])}. Nothing new was archived or published. "
                        f"View it with session.displayNotebook({number}). To include newer edits or outputs, save the notebook in your editor and rerun."
                    )
                    return None

            stale = f"{source.name} was last saved in your editor {self._describeAge(secondsSinceSave)} ago, so unsaved edits or outputs will not be included." if secondsSinceSave > 5 * 60 else None
            name = self.outputName.strip() or source.stem
            existing = next((number for number in reversed(range(len(saved))) if saved[number]["name"] == name), None)

            if not self.confirm:
                if stale: pglMessages.warning(stale + " To include them, save the notebook in your editor and rerun.", level=1)
                if existing is not None: pglMessages.message(f"A notebook named {name!r} was already saved {savedAgo(saved[existing])} (notebook {existing}). Both are kept; open others with that name by their number from session.printNotebooks().")
                return name

            # Notebook names may repeat (each save adds a version), but must not
            # take the name of another kind of product.
            otherNames = {record.get("name") for entry in session.actionHistory for record in entry.actionProducts if record.get("recordStatus") == "committed" and record.get("kind") != self._kind}

            def checkName(text):
                """A notebook name must be a valid filename not used by another kind of product."""
                return pglDialogs.validateFilename(text) or (f"{text!r} is already the name of a non-notebook product in this session. Choose another name." if text in otherNames else None)

            lines = [f"Save {source.name} to this session's history?"]
            if stale: lines.append(stale)
            if existing is not None:
                lines.append(f"A notebook named {name!r} was already saved {savedAgo(saved[existing])} (notebook {existing}). Both are kept. session.displayNotebook({name!r}) opens the newest; open others with that name by their number from session.printNotebooks().")
            if self.saveSession: lines.append("A database checkpoint is published afterwards" + (f" as {self.checkpointName.strip()!r}." if self.checkpointName.strip() else "."))

            answer = pglDialogs.confirm(
                "\n\n".join(lines),
                title="Save notebook",
                confirmButtonText=None,
                additionalButtons=[pglDialogs.textButton("Save as:", name, validator=checkName)],
            )
            if isinstance(answer, tuple): return answer[1]
            pglMessages.message("Notebook save cancelled; nothing was archived. Pass confirm=False to save without the dialog.")
            return None

        # ================================================================
        @staticmethod
        def _describeAge(seconds):
            """Describe a duration in its largest unit plus the next one when nonzero, e.g. "2 hours 5 minutes"."""
            seconds = max(0, int(seconds))
            units = (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1))
            for index, (unit, size) in enumerate(units):
                if seconds >= size or unit == "second": break

            def plural(count, unit): return f"{count} {unit}" + ("" if count == 1 else "s")

            count, remainder = divmod(seconds, size)
            text = plural(count, unit)
            if index + 1 < len(units) and remainder // units[index + 1][1]:
                text += " " + plural(remainder // units[index + 1][1], units[index + 1][0])
            return text

        # ================================================================
        def _run(self, session):
            import base64
            import hashlib
            import json
            import re
            import shutil

            from .pglPipeline import pglActionStatus

            workspace = None
            added = []
            published = False
            try:
                try:
                    import nbformat
                except ImportError as error:
                    raise RuntimeError("Install nbformat and nbconvert in the notebook kernel's PGL environment.") from error
                source = Path(self.notebookFile)
                name = self.outputName.strip() or source.stem
                if any(char in name for char in ("\x00", "\n", "\r")):
                    raise ValueError("Use a one-line outputName for the notebook.")

                # Hash the exact bytes archived so an identical later save can
                # be recognized without rebuilding the archive.
                sourceBytes = source.read_bytes()
                try:
                    notebook = nbformat.reads(sourceBytes.decode("utf-8"), as_version=4)
                    nbformat.validate(notebook)
                except (UnicodeDecodeError, nbformat.reader.NotJSONError, nbformat.validator.NotebookValidationError) as error:
                    raise ValueError(f"The saved notebook is invalid. Save it again in Jupyter or VS Code. {error}") from error
                previous = None
                if any(
                    record.get("name") == name and record.get("recordStatus") == "committed"
                    for entry in session.actionHistory if entry.actionStatus == pglActionStatus.SUCCESS
                    for record in entry.actionProducts
                ):
                    previous = session.getProduct(name)
                    if previous is None or previous.kind != self._kind:
                        raise ValueError(f"Choose an outputName reserved for this notebook. {name!r} is already in use.")

                # in the session's working folder in the cache: its files are linked into the checkpoint's
                # folder when the session is saved (see pglSession._workingFolder)
                workspace = session._workingFolder("notebook")
                pending, figures = {}, set()

                def store(content, mediaType="application/json"):
                    """Stage new content once and keep already registered attachments."""
                    digest = hashlib.sha256(content).hexdigest()
                    attachmentName = self._attachmentName(mediaType, digest)
                    reference = {"attachmentName": attachmentName, "sha256": digest, "size_bytes": len(content), "mediaType": mediaType}
                    existing = session.derivedFiles.get(attachmentName)
                    if existing is not None:
                        if any(existing[key] != reference[key] for key in ("sha256", "size_bytes", "mediaType")):
                            raise ValueError(f"Conflicting notebook attachment: {attachmentName}")
                    elif attachmentName not in pending:
                        path = workspace / attachmentName
                        path.write_bytes(content)
                        pending[attachmentName] = (path, mediaType)
                    return reference

                def storeJSON(value):
                    """Encode notebook structure independently of its binary media."""
                    return store(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))

                sections, cells = [], []
                title = "Introduction"
                starts = self._outline(notebook.cells)["starts"]
                for index, cell in enumerate(notebook.cells):
                    heading = starts.get(index)
                    if heading:
                        if cells: sections.append({"title": title, "cells": storeJSON(cells)})
                        title = heading[0] or "Section"
                        cells = []
                    for bundle in self._mediaBundles(cell):
                        for mediaType, value in list(bundle.items()):
                            if mediaType not in self._mediaExtensions or mediaType == "application/json": continue
                            if isinstance(value, list): value = "".join(value)
                            if mediaType == "image/svg+xml":
                                content = value.encode("utf-8")
                            else:
                                content = base64.b64decode("".join(value.split()), validate=True)
                            reference = store(content, mediaType)
                            bundle[mediaType] = {"notebookAsset": reference}
                            if mediaType.startswith("image/"): figures.add(reference["attachmentName"])
                    cells.append(cell)
                if cells or not sections: sections.append({"title": title, "cells": storeJSON(cells)})

                header = storeJSON({key: value for key, value in notebook.items() if key != "cells"})
                manifest = storeJSON({"schemaVersion": 1, "filename": source.name, "header": header, "sections": sections})

                # The environment summary goes in metadata; the full conda
                # package list is stored once per distinct environment.
                environment, condaList = self._environment()
                files = {"manifest": manifest["attachmentName"]}
                if condaList is not None:
                    condaReference = storeJSON(condaList)
                    environment["conda"]["packagesSha256"] = condaReference["sha256"]
                    files["condaPackages"] = condaReference["attachmentName"]

                for attachmentName, (path, mediaType) in pending.items():
                    session.addDerivedFile(attachmentName, path, mediaType=mediaType)
                    added.append(attachmentName)

                self.registerProduct(
                    name, self._kind, session=session, files=files, label=self.outputLabel.strip() or f"Notebook {source.name}",
                    supersedesProductID=previous.productID if previous is not None else None,
                    metadata={"filename": source.name, "sourceSha256": hashlib.sha256(sourceBytes).hexdigest(), "savedBy": self._savedBy(), "environment": environment, "nSections": len(sections), "nFigures": len(figures), "nCells": len(notebook.cells)},
                )
                published = True
                pglMessages.message(f"Archived {name!r} with {len(sections)} sections and {len(figures)} distinct figures.")
                return session
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                self.setError(errorString=f"Could not archive the notebook. {error}")
                return None
            finally:
                if not published:
                    if added:
                        session.derivedFiles = {name: record for name, record in session.derivedFiles.items() if name not in added}
                if workspace is not None and (not published or not added):
                    # nothing of it is attached to the session: its own folder goes
                    shutil.rmtree(workspace, ignore_errors=True)

        # ================================================================
        @classmethod
        def _attachmentName(cls, mediaType, digest):
            """Give identical notebook payloads a stable attachment identity."""
            return f"notebook-{digest}.{cls._mediaExtensions[mediaType]}"

        # ================================================================
        @staticmethod
        def _savedBy():
            """Name the person saving: the PGL database username, as checkpoints record it.

            Falls back to the operating-system login when settings are unavailable.
            """
            import getpass

            from .pglDatabase import pglDatabase

            try:
                settings = pglDatabase.getSettings()
                username = settings.creatorName() if settings is not None else ""
            except Exception:
                username = ""
            return username.strip() if isinstance(username, str) and username.strip() else getpass.getuser()

        # ================================================================
        @staticmethod
        def _environment():
            """Return (summary, condaPackages) describing where the notebook was saved.

            The summary records the PGL checkout (commit, branch, changed files
            and a hash of their contents) and the conda environment (name,
            path, package count). condaPackages is the sorted name-version-build
            list read from the environment's conda-meta folder (milliseconds,
            unlike running conda), or None outside conda. OS, Python, and
            Python packages are already in the action's history environment.
            """
            import sys

            from .pglInfo import pglInfo

            try:
                repo = pglInfo.getRepoState()
                changed = repo["changedFiles"]
                summary = {"pgl": {"version": repo["version"], "commit": repo["commit"], "branch": repo["branch"], "nChangedFiles": len(changed), "changedFiles": changed[:100], "localChangesSha256": repo["localChangesSha256"]}}
            except Exception as error:
                summary = {"pgl": {"error": f"{type(error).__name__}: {error}"}}

            meta = Path(sys.prefix) / "conda-meta"
            if not meta.is_dir(): return summary, None
            packages = sorted(entry.name[:-5] for entry in meta.glob("*.json"))
            # The base environment's folder is the conda install itself (it holds envs/).
            name = "base" if (Path(sys.prefix) / "envs").is_dir() else Path(sys.prefix).name
            summary["conda"] = {"name": name, "prefix": sys.prefix, "nPackages": len(packages)}
            return summary, packages

        # ================================================================
        @staticmethod
        def _markdownLines(cell):
            """Return a markdown cell's source lines, or None for other cells."""
            if cell.get("cell_type") != "markdown": return None
            source = cell.get("source", "")
            return ("".join(source) if isinstance(source, list) else source).strip("\r\n").splitlines()

        # ================================================================
        @staticmethod
        def _headingLevels(lines):
            """Levels of the "#" headings in markdown lines, skipping fenced code blocks."""
            import re

            levels, fence = [], None
            for line in lines:
                marker = re.match(r"^[ \t]{0,3}(`{3,}|~{3,})", line)
                if marker:
                    if fence is None: fence = marker[1][0]
                    elif marker[1][0] == fence: fence = None
                    continue
                heading = re.match(r"^[ \t]{0,3}(#{1,6})[ \t]+\S", line) if fence is None else None
                if heading: levels.append(len(heading[1]))
            return levels

        # ================================================================
        @classmethod
        def _outline(cls, cells):
            """Work out a notebook's title, sections, and subsection levels.

            Section rules, applied to the whole notebook:
              * Title: a "# Title" first line in the first markdown cell, when
                it is the notebook's only level-1 heading.
              * Sections: markdown cells that open with a horizontal rule and
                then a short one-line title (the ---/title/--- style). Without
                any of those, cells whose first line is a heading at the
                largest heading level used (fewest #s).
              * Subsections: the smaller headings, anywhere in markdown cells;
                the largest of them is depth 1, the next depth 2, and so on.

            Returns {"title", "titleCell", "titleRest", "starts", "depths"}:
            starts maps a cell index to (sectionTitle, remainingMarkdown), and
            depths maps a heading level to its subsection depth. Used when
            archiving and when viewing, so section counts and the viewer agree.
            """
            import re

            ruleLine = re.compile(r"\s*(-{3,}|\*{3,}|_{3,})\s*")
            headingLine = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)[ \t#]*$")
            lines = [cls._markdownLines(cell) for cell in cells]
            levels = [cls._headingLevels(cellLines) if cellLines else [] for cellLines in lines]

            # A lone level-1 heading opening the first markdown cell titles the page.
            title = titleCell = titleRest = None
            first = next((index for index, cellLines in enumerate(lines) if cellLines), None)
            if first is not None and sum(cellLevels.count(1) for cellLevels in levels) == 1:
                heading = headingLine.match(lines[first][0])
                if heading and len(heading[1]) == 1:
                    title, titleCell, titleRest = heading[2].strip(), first, "\n".join(lines[first][1:])
                    levels[first] = levels[first][1:]

            def ruleSection(cellLines):
                """(title, rest) for the ---/title/--- style; the title is one short line."""
                nonblank = [position for position, line in enumerate(cellLines) if line.strip()]
                if len(nonblank) < 2 or not ruleLine.fullmatch(cellLines[nonblank[0]]): return None
                titleLine = cellLines[nonblank[1]].strip()
                if ruleLine.fullmatch(titleLine) or re.match(r"[#>*\-|`<]", titleLine): return None
                if len(titleLine) > 80 or titleLine.endswith("."): return None
                body = cellLines[nonblank[1] + 1:]
                while body and not body[-1].strip(): body.pop()
                if body and ruleLine.fullmatch(body[-1]): body.pop()
                return titleLine, "\n".join(body)

            starts = {index: section for index, cellLines in enumerate(lines) if cellLines and index != titleCell and (section := ruleSection(cellLines))}
            used = sorted({level for cellLevels in levels for level in cellLevels})
            if not starts and used:
                top, used = used[0], used[1:]
                for index, cellLines in enumerate(lines):
                    heading = headingLine.match(cellLines[0]) if cellLines and index != titleCell else None
                    if heading and len(heading[1]) == top: starts[index] = (heading[2].strip(), "\n".join(cellLines[1:]))
            return {"title": title, "titleCell": titleCell, "titleRest": titleRest, "starts": starts, "depths": {level: depth for depth, level in enumerate(used, 1)}}

        # ================================================================
        @staticmethod
        def _mediaBundles(cell):
            """Yield the standard Jupyter output and Markdown attachment bundles."""
            for output in cell.get("outputs", []):
                if "data" in output: yield output["data"]
            yield from cell.get("attachments", {}).values()

        # ================================================================
        @classmethod
        def _readAttachment(cls, session, reference, cacheDirectory):
            """Read an exact notebook attachment through the session's file API."""
            import re

            digest = reference["sha256"]
            mediaType = reference["mediaType"]
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None or mediaType not in cls._mediaExtensions:
                raise ValueError("Invalid notebook attachment identity.")
            name = cls._attachmentName(mediaType, digest)
            record = session.derivedFiles.get(name)
            if reference["attachmentName"] != name or record is None or any(
                record[key] != reference[key] for key in ("sha256", "size_bytes", "mediaType")
            ):
                raise ValueError(f"Notebook attachment disagrees with the session record: {name}")
            path = session.getDerivedFile(name, cacheDirectory=cacheDirectory)
            if path is None: raise ValueError(f"Notebook attachment is unavailable: {name}")
            return path

        # ================================================================
        @staticmethod
        def _readManifest(product, cacheDirectory):
            """Read just the section index and notebook references."""
            import json

            path = product.getFile("manifest", cacheDirectory=cacheDirectory)
            if path is None: raise ValueError("The notebook manifest is unavailable.")
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("schemaVersion") != 1 or not isinstance(manifest.get("sections"), list) or not manifest["sections"]:
                raise ValueError("Unsupported notebook archive format.")
            return manifest

        # ================================================================
        @classmethod
        def _restoreMedia(cls, session, bundle, cacheDirectory):
            """Restore native Jupyter MIME data for the editor or Markdown rendering."""
            import base64

            for mediaType, value in bundle.items():
                if isinstance(value, dict) and "notebookAsset" in value and mediaType in cls._mediaExtensions and mediaType != "application/json":
                    reference = value["notebookAsset"]
                    if reference["mediaType"] != mediaType: raise ValueError("Notebook attachment MIME type mismatch.")
                    path = cls._readAttachment(session, reference, cacheDirectory)
                    if mediaType == "image/svg+xml":
                        bundle[mediaType] = path.read_text(encoding="utf-8")
                    else:
                        bundle[mediaType] = base64.b64encode(path.read_bytes()).decode("ascii")

        # ================================================================
        @classmethod
        def _exportNotebook(cls, session, product, destination, cacheDirectory):
            """Rebuild a standard, complete notebook without executing its cells."""
            import json
            import os
            from tempfile import NamedTemporaryFile

            try:
                import nbformat
            except ImportError as error:
                raise RuntimeError("Install nbformat in this PGL environment to export notebooks.") from error

            manifest = cls._readManifest(product, cacheDirectory)
            destination = Path(destination).expanduser()
            if destination.suffix.lower() != ".ipynb":
                raise ValueError("Specify a destination filename ending in .ipynb.")
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Notebook already exists: {destination}. Choose a new filename.")
            header = cls._readAttachment(session, manifest["header"], cacheDirectory)
            document = json.loads(header.read_text(encoding="utf-8"))
            document["cells"] = []
            for section in manifest["sections"]:
                path = cls._readAttachment(session, section["cells"], cacheDirectory)
                cells = json.loads(path.read_text(encoding="utf-8"))
                for cell in cells:
                    for bundle in cls._mediaBundles(cell):
                        cls._restoreMedia(session, bundle, cacheDirectory)
                document["cells"].extend(cells)
            notebook = nbformat.from_dict(document)
            nbformat.validate(notebook)

            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(prefix=".pgl-notebook-", dir=destination.parent, mode="w", encoding="utf-8", delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    nbformat.write(notebook, stream)
                    stream.close()
                    os.link(temporary, destination)
                finally:
                    temporary.unlink()
            return destination.resolve()

        # ================================================================
        @classmethod
        def displayProduct(cls, product, *, openBrowser=True, cacheDirectory=None):
            """Open a read-only browser viewer for this notebook product."""
            return product._displayNotebook(openBrowser=openBrowser, cacheDirectory=cacheDirectory)

        # ================================================================
        @classmethod
        def _openViewer(cls, session, product, *, openBrowser=True, cacheDirectory=None):
            """Write the notebook as a read-only web page in the session's cache, and open it in the browser.

            The page and its figures go in the session's cache folder, under
            derived/notebooks/<product>/ (see _pagePlace), so they are
            counted, limited and cleared with the session's other cached
            files, and the page keeps working after this process ends. A page
            already written is opened as it is. The page runs under a
            script-free Content-Security-Policy.

            Returns {"url": the page's file URL, "path": its Path, "close": a
            function kept for callers of the earlier loopback viewer, which
            does nothing}.
            """
            import json
            import os
            import shutil
            from datetime import datetime
            from functools import lru_cache
            from html import escape

            try:
                import nbformat
                from nbconvert import HTMLExporter
            except ImportError as error:
                raise RuntimeError("Install nbformat and nbconvert in this PGL environment to view notebooks.") from error

            import re

            import bleach
            from pygments.formatters import HtmlFormatter

            # where the page goes, and whether it is already there
            cache, area, folder = cls._pagePlace(session, product, cacheDirectory)
            pageName = (re.sub(r"[^A-Za-z0-9._-]+", "_", product.name).strip("._") or "notebook") + ".html"
            page = folder / pageName
            stamp = folder / ".pglNotebookPage"
            try: written = page.is_file() and stamp.read_text(encoding="utf-8") == cls._PAGE_VERSION
            except OSError: written = False
            if written:
                return cls._showPage(page, openBrowser)

            manifest = cls._readManifest(product, cacheDirectory)
            sections = manifest["sections"]
            title = escape(product.name)
            # figures sit beside the page, in assets/
            prefix = "assets"
            imageTypes = ("image/png", "image/jpeg", "image/gif", "image/webp", "image/svg+xml")

            # nbconvert's own sanitizer escapes ordinary markdown tags such as
            # <p>, <hr>, headings, and <img>, so they would show as raw text.
            # Render without it and clean the HTML with this allow-list instead.
            # The page also runs under a script-free Content-Security-Policy.
            allowedTags = {
                "a", "abbr", "b", "blockquote", "br", "caption", "code", "col", "colgroup", "dd", "del", "details", "div", "dl", "dt", "em",
                "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "img", "kbd", "li", "ol", "p", "pre", "s", "samp", "small", "span", "strong",
                "sub", "summary", "sup", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "u", "ul",
            }

            # ++++++++++++++++++++++ allowAttribute ++++++++++++++++++++++++
            def allowAttribute(tag, name, value):
                """Keep layout attributes, safe links, and this viewer's images."""
                if name in ("class", "id", "title"): return True
                if tag == "a" and name == "href": return not value.strip().lower().startswith(("javascript:", "vbscript:", "data:"))
                if tag == "img" and name == "src": return value.startswith(f"{prefix}/") or value.startswith("data:image/")
                if tag == "img" and name in ("alt", "loading", "width", "height"): return True
                return tag in ("td", "th") and name in ("colspan", "rowspan", "align")

            cleaner = bleach.Cleaner(tags=allowedTags, attributes=allowAttribute, protocols=["http", "https", "mailto", "data"], strip=True, strip_comments=True)
            exporter = HTMLExporter(template_name="basic", sanitize_html=False, exclude_input_prompt=True, exclude_output_prompt=True)

            # ++++++++++++++++++++++++ loadSection +++++++++++++++++++++++++
            @lru_cache(maxsize=None)
            def loadSection(index):
                """Read one archived section; point its figures at viewer asset URLs."""
                path = cls._readAttachment(session, sections[index]["cells"], cacheDirectory)
                cells = json.loads(path.read_text(encoding="utf-8"))
                assets = {}
                for cell in cells:
                    for bundle in cell.get("attachments", {}).values():
                        cls._restoreMedia(session, bundle, cacheDirectory)
                    for output in cell.get("outputs", []):
                        if "data" not in output: continue
                        data = output["data"]
                        reference = next((
                            data[mime]["notebookAsset"] for mime in imageTypes
                            if isinstance(data.get(mime), dict) and "notebookAsset" in data[mime]
                        ), None)
                        if reference is not None:
                            key = cls._attachmentName(reference["mediaType"], reference["sha256"])
                            assets[key] = reference
                            src = escape(f"{prefix}/{key}", quote=True)
                            output["data"] = {"text/html": f'<img src="{src}" alt="Notebook figure" loading="lazy">'}
                        else:
                            output["data"] = {mime: data[mime] for mime in ("text/html", "text/markdown", "text/plain") if mime in data}
                            if not output["data"]: output["data"] = {"text/plain": "This output is available in the editable notebook."}
                return cells, assets

            # ++++++++++++++++++++++++ renderCells +++++++++++++++++++++++++
            def renderCells(cells):
                """Render cells to cleaned HTML without computing anything."""
                if not cells: return ""
                notebook = nbformat.v4.new_notebook(cells=nbformat.from_dict(cells))
                body, _ = exporter.from_notebook_node(notebook)
                return cleaner.clean(body)

            # +++++++++++++++++++++++++ renderPage +++++++++++++++++++++++++
            @lru_cache(maxsize=1)
            def renderPage():
                """Render the whole notebook with a section sidebar and foldable sections."""
                cells = [cell for index in range(len(sections)) for cell in loadSection(index)[0]]
                outline = cls._outline(cells)

                # Group cells into top-level sections; the title cell's heading
                # becomes the page title and the rest of it stays as text.
                # A section is kept even when its heading is all it has; only
                # an empty Introduction is dropped.
                groups = [{"title": "Introduction", "cells": []}]
                for index, cell in enumerate(cells):
                    if index == outline["titleCell"]:
                        if outline["titleRest"].strip(): groups[-1]["cells"].append(nbformat.v4.new_markdown_cell(outline["titleRest"]))
                        continue
                    start = outline["starts"].get(index)
                    if start is None:
                        groups[-1]["cells"].append(cell)
                        continue
                    sectionTitle, remaining = start
                    groups.append({"title": sectionTitle, "cells": [nbformat.v4.new_markdown_cell(remaining)] if remaining.strip() else []})
                if not groups[0]["cells"] and len(groups) > 1: groups.pop(0)

                headingTag = re.compile(r"<h([1-6])[^>]*>(.*?)</h\1>", re.S)

                def anchorHeadings(html, number, subsections):
                    """Give markdown headings stable anchors and collect them as subsections."""
                    def replace(match):
                        level = int(match[1])
                        inner = re.sub(r'<a class="anchor-link"[^>]*>.*?</a>', "", match[2], flags=re.S)
                        anchor = f"section-{number}-{len(subsections)}"
                        subsections.append((outline["depths"].get(level, 1), anchor, re.sub(r"<[^>]+>", "", inner).strip()))
                        return f'<h{level} id="{anchor}">{inner}</h{level}>'
                    return headingTag.sub(replace, html)

                contents, entries = [], []
                for number, group in enumerate(groups):
                    anchor = f"section-{number}"
                    groupTitle = escape(group["title"])
                    # Cells render one at a time so only markdown headings,
                    # never headings inside code outputs, become subsections.
                    subsections, parts = [], []
                    for cell in group["cells"]:
                        html = renderCells([cell])
                        parts.append(anchorHeadings(html, number, subsections) if cell.get("cell_type") == "markdown" else html)
                    entries += [(0, anchor, groupTitle)] + subsections
                    contents.append(f'<section id="{anchor}"><details open><summary><h2>{groupTitle}</h2></summary>{"".join(parts)}</details></section>')
                pageTitle = escape(outline["title"]) if outline["title"] else title

                # Where it was saved: folded at the bottom of the sidebar.
                saved = next((item for item in session._savedNotebooks() if item["productID"] == product.productID), None)
                environmentPanel = ""
                if saved is not None:
                    by = saved["metadata"].get("savedBy")
                    try: when = datetime.fromisoformat(saved["savedAt"]).strftime("%b %d, %Y %H:%M")
                    except (TypeError, ValueError): when = saved["savedAt"] or "an unrecorded time"
                    lines = [f"Saved {when}" + (f" by {by}" if isinstance(by, str) and by else "")] + session._notebookEnvironmentLines(saved)
                    changed = ((saved["metadata"].get("environment") or {}).get("pgl") or {}).get("changedFiles") or []
                    changedList = f'<details><summary>Changed PGL files ({len(changed)})</summary><ul>{"".join(f"<li>{escape(str(name))}</li>" for name in changed)}</ul></details>' if changed else ""
                    environmentPanel = f'<details class="environment"><summary>Environment</summary><ul>{"".join(f"<li>{escape(line)}</li>" for line in lines)}</ul>{changedList}</details>'

                # Nest sidebar entries by depth. An entry with children folds,
                # starting closed; its link still jumps to the heading.
                root = {"children": []}
                stack = [(-1, root)]
                for depth, target, label in entries:
                    node = {"target": target, "label": label, "children": []}
                    while stack[-1][0] >= depth: stack.pop()
                    stack[-1][1]["children"].append(node)
                    stack.append((depth, node))

                def sidebar(nodes):
                    items = []
                    for node in nodes:
                        link = f'<a href="#{node["target"]}">{node["label"]}</a>'
                        if node["children"]: items.append(f'<li><details><summary>{link}</summary>{sidebar(node["children"])}</details></li>')
                        else: items.append(f'<li class="leaf">{link}</li>')
                    return f'<ol>{"".join(items)}</ol>'

                highlight = HtmlFormatter(style="default").get_style_defs(".highlight")
                page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file: data:; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{pageTitle}</title><style>
:root {{--text:#1d2630; --muted:#5b6876; --accent:#245278; --line:#d5dce3; --code:#f4f6f8; --panel:#fafbfc}}
* {{box-sizing:border-box}}
body {{margin:0; font:16px/1.6 -apple-system,BlinkMacSystemFont,"Helvetica Neue",system-ui,sans-serif; color:var(--text); background:#fff}}
.layout {{display:grid; grid-template-columns:16rem minmax(0,1fr); min-height:100vh}}
.toc {{position:sticky; top:0; align-self:start; height:100vh; overflow:auto; padding:1.5rem 1rem; background:var(--panel); border-right:1px solid var(--line)}}
.toc h1 {{font-size:1.05rem; margin:0 0 1rem; line-height:1.3}}
.toc ol {{list-style:none; margin:0; padding:0}}
.toc li a {{display:block; padding:.35rem .6rem; border-radius:6px; color:var(--text); text-decoration:none; font-size:.93rem}}
.toc li a:hover {{background:#e8eef4; color:var(--accent)}}
.toc summary {{display:flex; align-items:baseline; list-style:none}}
.toc summary::before {{content:"\\25B8"; flex:none; width:1.2rem; padding:.3rem 0; text-align:center; color:var(--muted); font-size:.95rem; cursor:pointer}}
.toc details[open] > summary::before {{content:"\\25BE"}}
.toc summary a {{flex:1}}
.toc li.leaf {{padding-left:1.2rem}}
.toc ol ol {{margin:0 0 .2rem .7rem}}
.toc ol ol a {{padding:.2rem .6rem; font-size:.86rem; color:var(--muted)}}
.toc .environment {{margin-top:1.5rem; padding-top:.8rem; border-top:1px solid var(--line); font-size:.82rem; color:var(--muted)}}
.toc .environment summary {{padding:.2rem 0; font-weight:600; cursor:pointer}}
.toc .environment ul {{margin:.3rem 0 .5rem 1.2rem; padding-left:.8rem; line-height:1.45}}
.toc .environment li {{margin:.2rem 0; overflow-wrap:anywhere}}
.toc .environment details details {{margin-left:1.2rem}}
main h1, main h2, main h3, main h4, main h5, main h6 {{scroll-margin-top:1rem}}
main {{padding:2rem 2.5rem 6rem; max-width:62rem}}
section {{scroll-margin-top:1rem; border-bottom:1px solid var(--line); padding:.5rem 0 1rem}}
summary {{cursor:pointer; list-style:none}} summary::-webkit-details-marker {{display:none}}
summary h2 {{display:inline-block; margin:.6rem 0; font-size:1.35rem; color:var(--accent)}}
summary h2::before {{content:"\\25BE"; display:inline-block; width:1.2rem; color:var(--muted); font-size:1rem}}
details:not([open]) summary h2::before {{content:"\\25B8"}}
.text_cell_render {{margin:.6rem 0}} .text_cell_render p {{margin:.5rem 0}}
.code_cell {{margin:.9rem 0}}
.input_area {{background:var(--code); border:1px solid var(--line); border-radius:8px; padding:.55rem .8rem; overflow:auto}}
.input_area pre {{margin:0; font:13.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}}
.output_area {{margin:.4rem 0 0 .2rem}}
.output_area pre {{margin:0; padding:.4rem .2rem; font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace; white-space:pre-wrap; color:#2b3540}}
img {{max-width:100%; height:auto; border-radius:4px}}
code {{font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.92em; background:var(--code); padding:.05rem .3rem; border-radius:4px}}
pre code {{background:none; padding:0}}
table {{border-collapse:collapse; margin:.5rem 0; font-size:.92rem}} td,th {{border:1px solid var(--line); padding:.3rem .55rem}} th {{background:var(--panel)}}
hr {{border:0; border-top:1px solid var(--line); margin:1rem 0}}
@media (max-width:52rem) {{.layout {{display:block}} .toc {{position:static; height:auto; border-right:0; border-bottom:1px solid var(--line)}} main {{padding:1.25rem}}}}
{highlight}
</style><div class="layout"><nav class="toc" aria-label="Sections"><h1>{pageTitle}</h1>{sidebar(root["children"])}{environmentPanel}</nav>
<main>{"".join(contents)}</main></div></html>"""
                return page.encode("utf-8")

            def place(relative, write=None, source=None):
                """Put one of the page's files in its folder: written by write(path), or linked (else copied) from source; indexed by the cache if there is one."""
                target = folder / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if cache is not None:
                    cacheRelative = f"{cls._cacheRelative(cache, folder)}/{relative}"
                    if source is not None and cache.link(source, cacheRelative, area=area, kind="derived") is not None: return
                    partial = cache.partialFile(cacheRelative)
                    try:
                        if source is not None: shutil.copyfile(source, partial)
                        else: write(partial)
                        cache.publish(partial, cacheRelative, area=area, kind="derived")
                    except BaseException:
                        partial.unlink(missing_ok=True)
                        raise
                    return
                partial = target.with_name(f".partial-{os.getpid()}-{target.name}")
                try:
                    if source is not None: shutil.copyfile(source, partial)
                    else: write(partial)
                    os.replace(partial, target)
                except BaseException:
                    partial.unlink(missing_ok=True)
                    raise

            # the figures, then the page, then the stamp saying it is complete
            for index in range(len(sections)):
                for key, reference in loadSection(index)[1].items():
                    place(f"{prefix}/{key}", source=cls._readAttachment(session, reference, cacheDirectory))
            html = renderPage()
            place(pageName, write=lambda path: path.write_bytes(html))
            place(stamp.name, write=lambda path: path.write_text(cls._PAGE_VERSION, encoding="utf-8"))
            return cls._showPage(page, openBrowser)

        # ================================================================
        # the version of the page _openViewer writes: a page written by an earlier version is written again
        _PAGE_VERSION = "1"

        # ================================================================
        @staticmethod
        def _showPage(page, openBrowser):
            """Open a written notebook page in the browser; returns what _openViewer returns."""
            import webbrowser

            url = page.resolve().as_uri()
            if openBrowser:
                try:
                    webbrowser.open(url, new=2)
                except (OSError, webbrowser.Error):
                    pass
            pglMessages.print(url)
            return {"url": url, "path": page, "close": lambda: None}

        # ================================================================
        @staticmethod
        def _cacheRelative(cache, folder):
            """folder's path within the cache, as the cache names files (with /)."""
            return folder.resolve().relative_to(cache.root).as_posix()

        # ================================================================
        @staticmethod
        def _pagePlace(session, product, cacheDirectory):
            """Where a notebook product's page goes: (_pglCache or None, its area or None, folder).

            In the cache folder of the session whose files hold the notebook
            (or of the unsaved session that made it): <area>/derived/notebooks/<product>.
            Otherwise in localFiles/notebooks/<product> of the database
            settings' cache, or failing that ~/.cache/pgl/notebooks/<product>.
            """
            from .pglDatabase import pglDatabase
            from .pglStorage import _pglCache

            name = (product.productID or product.name or "notebook")[:8]
            manifest = product.getFile("manifest", cacheDirectory=cacheDirectory)
            if manifest is not None:
                manifest = Path(manifest).resolve()
                for parent in manifest.parents:
                    if not (parent / _pglCache.INDEX_NAME).is_file(): continue
                    cache, parts = _pglCache.at(parent), manifest.relative_to(parent).parts
                    # an unsaved area first: one made from a session is inside that session's folder
                    area = cache.unsavedAreaOf(cache.root.joinpath(*parts)) if cache is not None else None
                    if area is None and len(parts) > 3 and parts[1] == "sessions": area = "/".join(parts[:3])
                    if area is None: break
                    if cache is not None: return cache, area, cache.path(f"{area}/derived/notebooks/{name}")
                    break
            try:
                settings = pglDatabase.getSettings()
            except Exception:
                settings = None
            directory = cacheDirectory or getattr(settings, "cacheDir", None)
            cache = _pglCache.at(directory) if directory else None
            if cache is not None: return cache, "localFiles", cache.path(f"localFiles/notebooks/{name}")
            return None, None, Path.home() / ".cache" / "pgl" / "notebooks" / name

    ################################################################
    # makeStimulusMovie
    ################################################################
    class makeStimulusMovie(pglAction):
        """Make a movie of what was on the display in each run, from its recorded display commands, saved as a product.

        Needs runs recorded with their display commands (the settings' recordDisplayCommands, in pgl.settings(), which saves recording.h5
        with each run). The commands are replayed in a hidden renderer (mglMetal, so the action runs on a Mac with a display; on
        other computers it stops at once and says so) and sampled at the movie's frame times; movies are previews, not lossless
        archives, nor a check of what physically appeared.

        movieSize (width, height in pixels) defaults to a quarter of the display's; one left blank keeps the display's shape.
        fps defaults to a quarter of the display's refresh rate. Frames are rendered at the display's size and scaled down,
        unless renderAtMovieSize=True (much faster, but sizes given in pixels, such as dots and line widths, look larger).

        The product (outputName, default "stimulusMovie") holds each run's movie and its timeline: when each trial and segment
        of each task (or of taskName's only) appeared, so the database viewer can show, for each frame, the time in the
        experiment (from the start of the first task), and for each task the trial and segment shown and the time into each.
        Running again with the same outputName replaces the earlier product; history keeps the earlier version.

        Usage:
            session.configure(pglActions.makeStimulusMovie)
            session = session.run()
            session.getProduct("stimulusMovie").display()
        """

        runIndices = List(Int(min=0), default_value=None, allow_none=True, textList=True, patternHint="blank: every run", help="Zero-based runs to make movies of; None makes one of every run.")
        movieSize = List(Int(min=16, allow_none=True), default_value=None, allow_none=True, minlen=2, maxlen=2, dimensions=["width", "height"], linked=True, patternHint="¼ of display", help="Movie width and height in pixels (rounded down to even numbers). Blank: a quarter of the display's; one blank keeps the display's shape.")
        fps = Float(default_value=None, allow_none=True, help="Movie frames per second. None: a quarter of the display's refresh rate.")
        sampling = Enum(["nearest", "previous"], default_value="nearest", help="Which recorded frame each movie frame shows: the nearest in time, or the last one before it.")
        allowAmbiguous = Bool(True, help="Accept frames without a recorded time (left out) and several frames at one time (the last is used), as recordings of experiments usually have; the counts are logged and kept. False stops instead.")
        renderAtMovieSize = Bool(False, help="Render frames at the movie's size: much faster, but sizes given in pixels (dots, line widths) look larger. False renders at the display's size and scales down.")
        taskName = Unicode(default_value=None, allow_none=True, help="Task whose trials and segments the timeline shows. None: every task of the run.")
        outputName = Unicode("stimulusMovie", help="Name of the stimulus-movie product.")
        outputLabel = Unicode("Stimulus movie", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")

        # settings older versions recorded: overwrite (a new product now replaces the earlier one), cacheDirectory
        _retiredSettings = ("cacheDirectory", "overwrite")

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "2.0"

        ################################################################
        # Configure generation settings
        ################################################################
        def configure(self, *, session=None, **kwargs):
            self.configureTraits(**kwargs)
            self._validateOptions()
            super().configure(session=session)

        # ==============================================================
        def _validateOptions(self):
            """Validate again at execution because traits can be edited later."""
            import math

            if self.fps is not None and (not math.isfinite(self.fps) or self.fps <= 0):
                raise ValueError("fps must be positive and finite, or None.")
            if self.runIndices is not None:
                if not self.runIndices: raise ValueError("runIndices must not be empty; use None for all runs.")
                if len(set(self.runIndices)) != len(self.runIndices): raise ValueError("runIndices must not contain duplicates.")
            if not self.outputName.strip() or any(character in self.outputName for character in ("\x00", "\n", "\r", "/")):
                raise ValueError("outputName must be nonblank and contain no slashes, NULs, or newlines.")

        ################################################################
        # Construct a closed renderer; recordingMovie owns open/close
        ################################################################
        @staticmethod
        def _createRenderer():
            from pgl import pgl
            return pgl()

        # ==============================================================
        @classmethod
        def _rendererProblem(cls):
            """Why display commands cannot be replayed on this computer, or None: replaying needs pgl's renderer, mglMetal, which runs
            only on macOS, with a display (a session at the Mac's screen, not only SSH) and the mglMetal application."""
            import os
            import platform
            import sys

            where = "Run it on a Mac: from the database viewer, Apply action… with Run on this computer, or a runner on a Mac logged in at its screen."
            if sys.platform != "darwin":
                return f"Stimulus movies are made by replaying the run's display commands in mglMetal, which runs only on macOS; this computer runs {platform.system() or sys.platform}. {where}"
            try:
                renderer = cls._createRenderer()
                displays, _ = renderer.getNumDisplaysAndDefault()
                application = renderer.getMetalAppName()
            except Exception as error:
                return f"pgl's renderer could not be set up here to replay the display commands: {pglMessages.formatError(error)}. {where}"
            if not displays:
                return f"This Mac has no display available to this session (e.g. it is reached only over SSH, with no one logged in at its screen), and mglMetal needs one to replay the display commands, even hidden. {where}"
            if not application or not os.path.exists(application):
                return f"The mglMetal application was not found{f' at {application}' if application else ''}, so the display commands cannot be replayed. Install pgl's mglMetal on this Mac, or {where[0].lower()}{where[1:]}"
            return None

        ################################################################
        # Materialize one recording through its existing filesystem
        ################################################################
        @staticmethod
        def _downloadRecording(run, sourcePath, destination, label):
            """Stream into private local staging before opening the HDF5 file.

            Uses the supplied run filesystem, retaining any verification
            implemented by that filesystem. Does not bypass it with a
            guessed local storage path.
            """
            from .pglProgress import pglProgress

            details = run.filesystem.info(sourcePath)
            size = details.get("size")
            totalBytes = int(size) if size is not None and size > 0 else None
            copiedBytes = 0

            with pglProgress(label) as progress:
                progress(0, "Downloading recording")

                with run.filesystem.open(sourcePath, "rb") as source, destination.open("xb") as target:
                    while True:
                        block = source.read(1024 * 1024)
                        if not block: break
                        if target.write(block) != len(block):
                            raise OSError(f"Incomplete recording write: {destination}")

                        copiedBytes += len(block)
                        fraction = None if totalBytes is None else min(copiedBytes / totalBytes, 0.99)
                        progress(fraction, f"Downloading recording — {copiedBytes / 1024**2:.1f} MiB")

                # Finish after both streams close, including any source-side
                # verification performed on close.
                if totalBytes is not None and copiedBytes != totalBytes:
                    raise ValueError(f"Recording size changed during download: {sourcePath}")

                progress.finish("Recording downloaded")

        ################################################################
        # The movie's size, rate and render scale for one recording
        ################################################################
        def _moviePlan(self, recording):
            """(width, height, fps, renderScale, display) for a recording: movieSize (a quarter of the display's when blank, one
            blank keeping the display's shape, rounded down to even), fps (a quarter of the refresh rate when None)."""
            import math

            metadata = recording.get("metadata") or {}
            screen = metadata.get("initialDisplay") or {}
            try:
                displayWidth, displayHeight = int(screen["screenWidth"]["pix"]), int(screen["screenHeight"]["pix"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("The recording does not say the display's size in pixels (initialDisplay), so the movie's size cannot be set.") from None
            refresh = metadata.get("allocationFrameRate")
            refresh = float(refresh) if isinstance(refresh, (int, float)) and math.isfinite(refresh) and refresh > 0 else None

            width, height = self.movieSize if self.movieSize is not None else (None, None)
            if width is None and height is None: width, height = displayWidth / 4, displayHeight / 4
            elif width is None: width = height * displayWidth / displayHeight
            elif height is None: height = width * displayHeight / displayWidth
            def even(value): return max(16, int(value) - int(value) % 2)
            width, height = even(width), even(height)

            if self.fps is not None: fps = float(self.fps)
            elif refresh is not None: fps = refresh / 4
            else: raise ValueError("The recording does not say the display's refresh rate, so the movie's frame rate cannot be set. Set fps.")
            renderScale = min(1.0, max(width / displayWidth, height / displayHeight)) if self.renderAtMovieSize else 1.0
            return width, height, fps, renderScale, {"widthPixels": displayWidth, "heightPixels": displayHeight, "refreshRate": refresh}

        ################################################################
        # When each trial and segment appeared, for the movie's frames
        ################################################################
        def _timeline(self, run, runIndex, movie, displayDelay):
            """The run's timeline for its movie (JSON): the movie's frame times, and for each task (taskName's, else every task with
            trials) when each trial and segment started, from its recorded events (run.getTrialsInfo), plus the display delay (when
            they appeared), in seconds from the start of the first task. Frame k shows the display at movie startTime + k / fps on
            the recording's clock (pgl.getSecs, as the events)."""
            import contextlib
            import io
            import math

            names = [self.taskName] if self.taskName else [str(name) for name in (getattr(getattr(run, "experimentSettings", None), "tasks", None) or [])]
            found, problems = [], []
            # the counts of trials each segment omits are printed for each segment asked for: not wanted in the log here
            with contextlib.redirect_stdout(io.StringIO()):
                for name in names:
                    with pglMessages.collectWarnings() as warned:
                        info = run.getTrialsInfo(taskName=name, groupAll=True, includeBlank=True)
                    if info is None or not info.nTrialsTotal:
                        problems.append(f"{name}: " + (" ".join(str(warning) for warning in warned) or "no trials"))
                        continue
                    segments = []
                    # segments in turn, until one no trial has (a cap keeps a malformed recording from looping on)
                    for segmentNum in range(256):
                        with pglMessages.collectWarnings():
                            result = run.getTrialsInfo(taskName=name, segmentNum=segmentNum, groupAll=True, includeBlank=True)
                        if result is None or not result.nTrialsTotal: break
                        segments.append((segmentNum, result))
                    found.append((info, segments))
            if not found:
                raise ValueError(f"Run {runIndex}: no task with trials was found{f' named {self.taskName!r}' if self.taskName else ''}, so the movie's trials cannot be labeled. {'; '.join(problems)}")
            origin = min(float(info.timeOrigin) for info, _ in found)

            def starts(result):
                return [(int(trial), float(stamp) + displayDelay - origin) for group in range(result.nGroups) for trial, stamp in zip(result.trialNums[group], result.onsetTimestamps[group]) if math.isfinite(stamp)]

            tasks = []
            for info, segments in found:
                trials = sorted(starts(info), key=lambda item: item[1])
                starting = sorted(((trial, segmentNum, start) for segmentNum, result in segments for trial, start in starts(result)), key=lambda item: (item[2], item[1]))
                tasks.append({"taskName": info.taskName, "trials": [list(item) for item in trials], "segments": [list(item) for item in starting]})
            return {"schemaVersion": 1, "runIndex": runIndex, "clock": "recording (pgl.getSecs), as the run's events", "timeOrigin": origin, "timeOriginMeaning": "start of the first task",
                    "displayDelaySeconds": displayDelay, "movie": {"startTime": movie["startTime"], "fps": movie["fps"], "frameCount": movie["frameCount"], "widthPixels": movie["widthPixels"], "heightPixels": movie["heightPixels"]},
                    "tasks": tasks, "times": "seconds from the start of the first task; trial and segment starts are their recorded times plus the display delay (when they appeared)"}

        # ==============================================================
        @staticmethod
        def timelineAt(timeline, frameIndex):
            """What frame frameIndex of a run's movie shows, from its timeline (makeStimulusMovie's): a dict of experimentTime (seconds
            from the start of the first task) and tasks: for each, its taskName, trialNum and trialTime (seconds into the trial),
            segmentNum and segmentTime, None before its first trial."""
            from bisect import bisect_right

            movie = timeline["movie"]
            time = movie["startTime"] + frameIndex / movie["fps"] - timeline["timeOrigin"]
            tasks = []
            for task in timeline.get("tasks") or []:
                shown = {"taskName": task["taskName"], "trialNum": None, "trialTime": None, "segmentNum": None, "segmentTime": None}
                trials, segments = task.get("trials") or [], task.get("segments") or []
                position = bisect_right([start for _, start in trials], time) - 1
                if position >= 0: shown.update(trialNum=trials[position][0], trialTime=time - trials[position][1])
                position = bisect_right([start for _, _, start in segments], time) - 1
                if position >= 0 and segments[position][0] == shown["trialNum"]: shown.update(segmentNum=segments[position][1], segmentTime=time - segments[position][2])
                tasks.append(shown)
            return {"frameIndex": frameIndex, "experimentTime": time, "tasks": tasks}

        ################################################################
        # Make the movies, then attach them and register the product
        ################################################################
        def _run(self, session: pglSession) -> pglSession:
            import json
            import posixpath
            import shutil
            import tempfile
            from pathlib import Path

            from .pglExternalTools import pglExternalTool
            from .pglPipeline import pglActionStatus
            from .pglRecordingFile import pglRecordingFile

            self._validateOptions()
            if not isinstance(session, pglSession): raise TypeError("makeStimulusMovie requires a pglSession.")
            runs = list(session.runs or [])
            if not runs: raise ValueError("The session has no behavioral runs.")
            indices = list(range(len(runs))) if self.runIndices is None else list(self.runIndices)
            if any(index >= len(runs) for index in indices): raise ValueError(f"runIndices is outside this session's {len(runs)} runs (0 through {len(runs) - 1}).")

            # this computer can replay display commands (a Mac with a display and mglMetal), before anything is downloaded
            problem = self._rendererProblem()
            if problem is not None: raise RuntimeError(problem)

            # every run's recording is there before any is replayed; one missing is not skipped or taken from another checkpoint
            jobs = []
            for runIndex in indices:
                run = runs[runIndex]
                if run.filesystem is None or run.fullDataPath is None: raise ValueError(f"Run {runIndex} has no files to read its recording from.")
                sourcePath = posixpath.join(run.fullDataPath, "recording.h5")
                if not run.filesystem.isfile(sourcePath):
                    raise ValueError(f"Run {runIndex} has no recording of its display commands (recording.h5). Record them when running the experiment: check display commands under Data and recording in pgl.settings() (recordDisplayCommands). "
                                     "If it was recorded, this checkpoint may have been derived before PGL kept recordings in derived checkpoints: apply the action to the raw checkpoint, or a checkpoint derived from it now.")
                jobs.append({"runIndex": runIndex, "run": run, "sourcePath": sourcePath, "name": str(getattr(getattr(run, "experimentSettings", None), "runName", "") or f"Run {runIndex}")})

            # made for this session before it is saved: in its working folder in the cache (pglSession._workingFolder)
            workspace = session._workingFolder("stimulusMovies")
            try:
                for position, job in enumerate(jobs):
                    runIndex = job["runIndex"]
                    label = f"Stimulus movie {position + 1}/{len(jobs)}: run {runIndex}"
                    pglMessages.message(label)
                    # one recording loaded at a time; each is removed once its movie is made
                    with tempfile.TemporaryDirectory(prefix=".recording-", dir=str(workspace)) as directory:
                        localRecording = Path(directory) / "recording.h5"
                        self._downloadRecording(job["run"], job["sourcePath"], localRecording, label)
                        recording = pglRecordingFile.load(localRecording)
                        try:
                            width, height, fps, renderScale, display = self._moviePlan(recording)
                            pglMessages.print(f"Run {runIndex}: {width}×{height} at {fps:g} fps (display {display['widthPixels']}×{display['heightPixels']}" + (f" at {display['refreshRate']:g} Hz" if display["refreshRate"] else "") + f"), rendered at {'the movie' if renderScale < 1 else 'the display'}'s size")
                            renderer = self._createRenderer()
                            moviePath = workspace / f"run{runIndex:02d}.mp4"
                            result = renderer.recordingMovie(recording, moviePath, fps=fps, sampling=self.sampling, allowAmbiguous=self.allowAmbiguous, overwrite=False, size=(width, height), renderScale=renderScale)
                            if renderer.isOpen() or renderer.renderTarget is not None: raise RuntimeError(f"Run {runIndex}: movie export left renderer resources active.")
                            if not moviePath.is_file() or moviePath.stat().st_size == 0: raise RuntimeError(f"Run {runIndex}: movie export produced no movie.")
                            displayDelay = pglRecordingFile.getDisplayDelay(recording)
                        finally:
                            # recordingMovie owns renderer cleanup
                            del recording
                    movie = {"startTime": float(result["timingPlan"]["startTime"]), "fps": float(result["fps"]), "frameCount": int(result["frameCount"]), "widthPixels": int(result["widthPixels"]), "heightPixels": int(result["heightPixels"])}
                    # recorded frames without a time (left out), and times with several frames (the last shown): said, and kept
                    ambiguity = {"untimedFrames": len(result["timingPlan"].get("excludedFrames") or []), "sharedTimes": len(result["timingPlan"].get("duplicateGroups") or [])}
                    if any(ambiguity.values()): pglMessages.print(f"Run {runIndex}: {ambiguity['untimedFrames']} recorded frames have no time (left out), and {ambiguity['sharedTimes']} times have several frames (the last is shown)")
                    timeline = self._timeline(job["run"], runIndex, movie, displayDelay)
                    timelinePath = workspace / f"run{runIndex:02d}_timeline.json"
                    timelinePath.write_text(json.dumps(timeline))
                    job.update(moviePath=moviePath, timelinePath=timelinePath, record={
                        "runIndex": runIndex, "name": job["name"], "movieRole": f"run{runIndex:02d}.mp4", "timelineRole": f"run{runIndex:02d}_timeline.json",
                        **movie, "durationSeconds": float(result["durationSeconds"]), "displayWidthPixels": display["widthPixels"], "displayHeightPixels": display["heightPixels"],
                        "refreshRate": display["refreshRate"], "renderScale": renderScale, "sampling": self.sampling, "displayDelaySeconds": displayDelay, **ambiguity,
                        "tasks": [{"taskName": task["taskName"], "nTrials": len(task["trials"]), "nSegments": len({segmentNum for _, segmentNum, _ in task["segments"]})} for task in timeline["tasks"]]})
                    pglMessages.message(f"Run {runIndex}: {movie['frameCount']:,} frames ({result['durationSeconds']:.1f} s); " + ", ".join(f"{task['taskName']}: {len(task['trials'])} trials" for task in timeline["tasks"]))

                # attach the files, keeping extensions at the end of versioned names
                files = {}
                for job in jobs:
                    for role, path, mediaType in ((job["record"]["movieRole"], job["moviePath"], "video/mp4"), (job["record"]["timelineRole"], job["timelinePath"], "application/json")):
                        extension = Path(role).suffix
                        baseName = f"{self.outputName}_{role[:-len(extension)]}"
                        attachmentName, suffix = f"{baseName}{extension}", 2
                        while attachmentName in session.derivedFiles:
                            attachmentName, suffix = f"{baseName}_v{suffix}{extension}", suffix + 1
                        identity = pglExternalTool._fileIdentity(path)
                        session.addDerivedFile(attachmentName, path, runIndex=job["runIndex"], mediaType=mediaType)
                        if any(session.derivedFiles[attachmentName][key] != identity[key] for key in ("sha256", "size_bytes")): raise ValueError("A stimulus-movie file changed while it was attached.")
                        files[role] = attachmentName
            except BaseException:
                shutil.rmtree(workspace, ignore_errors=True)
                raise

            # running again with the same name replaces the earlier product
            previous = next((record["productID"] for entry in reversed(session.actionHistory) if entry.actionStatus == pglActionStatus.SUCCESS for record in entry.actionProducts
                             if record.get("name") == self.outputName and record.get("kind") == "stimulusMovie" and record.get("recordStatus") == "committed"), None)
            self.registerProduct(self.outputName, "stimulusMovie", session=session, files=files, supersedesProductID=previous, metadata={
                "schemaVersion": 1, "operation": "stimulusMovie", "nRuns": len(jobs), "runs": [job["record"] for job in jobs],
                "description": "Movies of the display, replayed from each run's recorded display commands, with a timeline of its trials and segments."})
            return session

        ################################################################
        # Show a run's movie (in a notebook) or say where it is
        ################################################################
        @classmethod
        def displayProduct(cls, product, *, run=None, cacheDirectory=None):
            """Show a run's movie (run: its index; default the first) in a notebook; elsewhere, print where it is. The database viewer
            plays them in place, with the time, trial and segment of each frame."""
            records = product.metadata.get("runs") or []
            if not records: return pglMessages.warning("This stimulus-movie product has no movies.", level=1)
            record = next((item for item in records if item["runIndex"] == run), records[0])
            path = product.getFile(role=record["movieRole"], cacheDirectory=cacheDirectory)
            if path is None: return pglMessages.warning(f"The movie of run {record['runIndex']} could not be retrieved.")
            try:
                from IPython import get_ipython
                inNotebook = get_ipython() is not None and "IPKernelApp" in get_ipython().config
            except ImportError:
                inNotebook = False
            pglMessages.print(f"Run {record['runIndex']} ({record['name']}): {record['widthPixels']}×{record['heightPixels']}, {record['fps']:g} fps, {record['durationSeconds']:.1f} s: {path}")
            if not inNotebook: return path
            from IPython.display import Video, display
            display(Video(str(path), embed=False, width=min(960, 2 * record["widthPixels"])))
            return None

    ################################################################
    # extractMovieFrames
    ################################################################
    class extractMovieFrames(pglAction):
        """Grab every movie frame the runs showed, as RGB images in one data matrix, with when and where each was shown.

        One row (frame) per movie frame shown, in the order shown, from run.getMovieShowings(): the movie's timing is always
        recorded (recording.h5), and the movies themselves are saved with the run by the task's movie database
        (task.stimulusDatabase, a pglMovieDatabase) or, failing that, read from where they were played, if on this computer.
        A frame shown twice (in two showings) is a row each time.

        Frames are decoded from the movie files with FFmpeg and scaled down: by default to frameWidth=256 pixels wide, keeping
        the movie's shape. Set frameWidth and/or frameHeight (pixels; both: fit within, keeping the shape), or scale (a
        fraction of the movie's size, instead of both); all blank keeps each movie's size. Frames are never enlarged.
        resample chooses how pixels are combined ("area" averages, best for reducing). Movies of different sizes are
        placed at the top left of the largest frame, the rest black: frameWidthPixels and frameHeightPixels say each
        frame's own size. The RGB values are the movie's, converted from its YCbCr with its tagged matrix (BT.601 for
        untagged movies under 720 lines, else BT.709): what the movie file holds, not what the display measured.

        The product (outputName, default "movieFrames") holds the matrix "frames": values (frame, y, x, channel) uint8,
        channel R, G, B, and on the frame dimension the table's columns, among them runIndex, trialNum and trialTime (s
        into the trial), segmentNum and segmentTime, experimentTime (s from the start of the first task, with the
        display delay), getSecs (when it appeared on the experiment's clock, to compare with other recorded events),
        movieName, movieFrame, durationSeconds and refreshes it was shown for, and the movie's size, rate, codec and color
        tags. Missing whole numbers are -1, missing times NaN, missing text "". Before extracting, the action prints how
        much storage the matrix needs.

        Usage:
            session.configure(pglActions.extractMovieFrames)
            session = session.run()
            frames = session.getProduct("movieFrames").getMatrix("frames").data
            frames.sel(frame=frames.trialNum == 3)
        """

        runIndices = List(Int(min=0), default_value=None, allow_none=True, textList=True, patternHint="blank: every run with movies", help="Zero-based runs whose movie frames to extract; None: every run that showed movies.")
        taskName = Unicode(default_value=None, allow_none=True, help="Task whose trials and segments label the frames. None: the task with the movie database, else the main task.")
        frameWidth = Int(256, min=1, allow_none=True, help="Width of the extracted frames in pixels, keeping the movie's shape. None: from frameHeight, or the movie's.")
        frameHeight = Int(default_value=None, min=1, allow_none=True, help="Height of the extracted frames in pixels, keeping the movie's shape (with frameWidth: fit within both). None: from frameWidth, or the movie's.")
        scale = Float(default_value=None, allow_none=True, help="Size of the extracted frames as a fraction of the movie's (0 to 1), instead of frameWidth and frameHeight. None: use those.")
        resample = Enum(["area", "bilinear", "bicubic", "lanczos", "nearest"], default_value="area", help="How pixels are combined when frames are scaled down: area averages them (best for reducing).")
        outputName = Unicode("movieFrames", help="Name of the movie-frames product.")
        outputLabel = Unicode("Movie frames", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")

        # FFmpeg's names of the resampling methods
        _scaleFlags = {"area": "area", "bilinear": "bilinear", "bicubic": "bicubic", "lanczos": "lanczos", "nearest": "neighbor"}
        # FFmpeg's names of the YCbCr matrices, from those ffprobe reports
        _colorMatrices = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601", "bt601": "bt601", "fcc": "fcc", "smpte240m": "smpte240m", "bt2020nc": "bt2020", "bt2020c": "bt2020"}

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"

        ################################################################
        # Configure extraction settings
        ################################################################
        def configure(self, *, session=None, **kwargs):
            self.configureTraits(**kwargs)
            self._validateOptions()
            super().configure(session=session)

        # ==============================================================
        def _validateOptions(self):
            """Validate again at execution because traits can be edited later."""
            import math

            if self.scale is not None and (not math.isfinite(self.scale) or not 0 < self.scale <= 1):
                raise ValueError("scale must be more than 0 and at most 1, or None.")
            if self.runIndices is not None:
                if not self.runIndices: raise ValueError("runIndices must not be empty; use None for every run with movies.")
                if len(set(self.runIndices)) != len(self.runIndices): raise ValueError("runIndices must not contain duplicates.")
            if not self.outputName.strip() or any(character in self.outputName for character in ("\x00", "\n", "\r", "/")):
                raise ValueError("outputName must be nonblank and contain no slashes, NULs, or newlines.")

        # ==============================================================
        def frameSize(self, width, height):
            """The (width, height) in pixels frames of a movie width×height pixels are extracted at: scale, else within
            frameWidth and frameHeight keeping the movie's shape; never larger than the movie."""
            if self.scale is not None: factor = self.scale
            else:
                factors = [limit / size for limit, size in ((self.frameWidth, width), (self.frameHeight, height)) if limit is not None]
                factor = min(factors) if factors else 1.0
            factor = min(factor, 1.0)
            return max(1, int(round(width * factor))), max(1, int(round(height * factor)))

        ################################################################
        # Decode the frames wanted from one movie, scaled, into rows
        ################################################################
        def _decodeMovie(self, path, movie, size, wanted, frames, progress):
            """Decode the movie at path (movie: its row's facts) with FFmpeg at size, as 8-bit RGB, writing each decoded frame k
            into frames[row] for each row in wanted[k]. Returns (frames decoded, the YCbCr matrix used)."""
            import subprocess

            from .pglImage import pglMovieFile

            ffmpeg = pglMovieFile.toolPath("ffmpeg")
            if ffmpeg is None: raise RuntimeError("FFmpeg (ffmpeg) was not found, so the movies cannot be decoded. Install it in this Python environment (conda install ffmpeg) or with Homebrew.")
            width, height = size
            # the tagged YCbCr matrix, else the usual guess for an untagged movie by its size
            tagged = self._colorMatrices.get(str(movie.get("colorMatrix") or "").lower())
            matrix = tagged or ("bt709" if (movie.get("heightPixels") or 0) >= 720 else "bt601")
            scale = f"scale=w={width}:h={height}:flags={self._scaleFlags[self.resample]}+accurate_rnd+full_chroma_int:in_color_matrix={matrix}"
            command = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", scale, "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
            frameBytes, last = width * height * 3, max(wanted)
            decoded = 0
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                while decoded <= last:
                    block = process.stdout.read(frameBytes)
                    if len(block) < frameBytes: break
                    if decoded in wanted:
                        image = np.frombuffer(block, dtype=np.uint8).reshape(height, width, 3)
                        for row in wanted[decoded]: frames[row, :height, :width, :] = image
                    decoded += 1
                    if decoded % 30 == 0: progress(decoded)
            finally:
                # stopped once the last frame wanted is read
                if process.poll() is None: process.kill()
                _, problem = process.communicate()
            if decoded == 0: raise RuntimeError(f"FFmpeg decoded no frames from {path}: {problem.decode(errors='replace').strip()[-400:]}")
            return decoded, matrix

        ################################################################
        # Per-frame table columns as matrix coordinates
        ################################################################
        @staticmethod
        def _coordinate(values):
            """A table column as a portable array: whole numbers int64 (missing -1), true/false bool, numbers float64 (missing NaN), else text ("" missing)."""
            series = pd.Series(values)
            if pd.api.types.is_bool_dtype(series) and not series.isna().any(): return series.to_numpy(dtype=bool)
            if pd.api.types.is_integer_dtype(series): return series.astype("Int64").fillna(-1).to_numpy(dtype=np.int64)
            present = series.dropna()
            if len(present) and all(isinstance(value, (bool, np.bool_)) for value in present):
                return series.map({True: 1, False: 0}).fillna(-1).to_numpy(dtype=np.int64)
            if pd.api.types.is_numeric_dtype(series): return series.to_numpy(dtype=np.float64, na_value=np.nan)
            if len(present) and all(isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) for value in present):
                return pd.to_numeric(series).to_numpy(dtype=np.float64, na_value=np.nan)
            return np.asarray(["" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value) for value in series], dtype=str)

        ################################################################
        # Extract the frames, then attach the matrix and register the product
        ################################################################
        def _run(self, session: pglSession) -> pglSession:
            import shutil
            from uuid import uuid4

            import xarray as xr

            from .pglData import pglDataMatrix
            from .pglExternalTools import getExecutionRecorder
            from .pglPipeline import pglActionStatus
            from .pglProgress import pglProgress
            from .pglStorage import pglStorage

            self._validateOptions()
            if not isinstance(session, pglSession): raise TypeError("extractMovieFrames requires a pglSession.")
            runs = list(session.runs or [])
            if not runs: raise ValueError("The session has no behavioral runs.")
            indices = list(range(len(runs))) if self.runIndices is None else list(self.runIndices)
            if any(index >= len(runs) for index in indices): raise ValueError(f"runIndices is outside this session's {len(runs)} runs (0 through {len(runs) - 1}).")

            # the frames each run showed (from its recording, as it is now), and the file of each movie
            tables, movies, skipped = [], {}, []
            for runIndex in indices:
                run = runs[runIndex]
                with pglMessages.collectWarnings() as warned:
                    shown = run.getMovieShowings(taskName=self.taskName) if run.filesystem is not None else None
                if shown is None or not len(shown):
                    why = " ".join(str(warning) for warning in warned) or "it showed no movies"
                    if self.runIndices is not None: raise ValueError(f"Run {runIndex}: no movie frames to extract: {why}")
                    skipped.append(f"run {runIndex} ({why})")
                    continue
                shown.insert(0, "runIndex", runIndex)
                for movieFile, rows in shown.groupby("movieFile", sort=False):
                    first = rows.iloc[0]
                    path = run.getMovieFile(first)
                    if path is None: raise ValueError(f"Run {runIndex}: the movie {first['movieName']!r} it showed cannot be read (see the warning above), so its frames cannot be extracted.")
                    width, height = first["widthPixels"], first["heightPixels"]
                    if pd.isna(width) or pd.isna(height): raise ValueError(f"Run {runIndex}: the size of the movie {first['movieName']!r} is not known, so its frames cannot be scaled.")
                    movies[(runIndex, movieFile)] = {"path": path, "movie": first.to_dict(), "size": self.frameSize(int(width), int(height))}
                tables.append(shown)
            if not tables: raise ValueError("No run showed movies, so there are no frames to extract: " + "; ".join(skipped))
            if skipped: pglMessages.message("Runs without movie frames, left out: " + "; ".join(skipped))
            table = pd.concat(tables, ignore_index=True)
            if table["movieFrame"].isna().any(): raise ValueError("Some frames shown have no movie frame number in the recording, so they cannot be extracted.")

            # one frame size for all: the largest of each movie's
            frameWidth = max(item["size"][0] for item in movies.values())
            frameHeight = max(item["size"][1] for item in movies.values())
            table["frameWidthPixels"] = [movies[(runIndex, movieFile)]["size"][0] for runIndex, movieFile in zip(table["runIndex"], table["movieFile"])]
            table["frameHeightPixels"] = [movies[(runIndex, movieFile)]["size"][1] for runIndex, movieFile in zip(table["runIndex"], table["movieFile"])]

            # how much storage the frames need, said before they are extracted
            nFrames = len(table)
            matrixBytes = nFrames * frameHeight * frameWidth * 3
            def sizeText(count): return next(f"{count / scale:.1f} {unit}" for scale, unit in ((1024**3, "GB"), (1024**2, "MB"), (1024, "KB"), (1, "bytes")) if count >= scale or unit == "bytes")
            pglMessages.print()
            pglMessages.printHeader("STORAGE REQUIRED: extractMovieFrames")
            pglMessages.message(f"About {sizeText(matrixBytes)} for the movie-frames matrix", highlight=True)
            pglMessages.print(f"    Frames shown   : {nFrames:,} (from {len(movies)} movie files, in {len(tables)} runs)")
            pglMessages.print(f"    Frame size     : {frameWidth}×{frameHeight} pixels, RGB, 8 bits per channel ({sizeText(frameWidth * frameHeight * 3)} each)")
            pglMessages.print(f"    Matrix         : about {sizeText(matrixBytes)} uncompressed; saved compressed with the session's checkpoint, usually smaller")
            pglMessages.print(f"    While extracting: about {sizeText(2 * matrixBytes)} more in the session's working folder in the cache")
            pglMessages.printHeader()
            pglMessages.print()

            # decoded into a working file, then written as a chunked Zarr matrix that the session reads lazily
            workspace = session._workingFolder("movieFrames")
            try:
                frames = np.lib.format.open_memmap(workspace / "frames.npy", mode="w+", dtype=np.uint8, shape=(nFrames, frameHeight, frameWidth, 3))
                decodedOK = np.zeros(nFrames, dtype=bool)
                movieRecords = []
                with pglProgress("Extracting movie frames") as progress:
                    for position, ((runIndex, movieFile), item) in enumerate(movies.items()):
                        rows = table.index[(table["runIndex"] == runIndex) & (table["movieFile"] == movieFile)]
                        wanted = {}
                        for row in rows: wanted.setdefault(int(table.at[row, "movieFrame"]), []).append(int(row))
                        label = f"Movie {position + 1}/{len(movies)}: {item['movie']['movieName']}"
                        total = max(wanted) + 1
                        def report(count, label=label, total=total, position=position): progress((position + min(count / total, 1)) / len(movies), f"{label}, frame {count:,}/{total:,}")
                        report(0)
                        decoded, matrix = self._decodeMovie(item["path"], item["movie"], item["size"], wanted, frames, report)
                        decodedOK[[row for frame, frameRows in wanted.items() if frame < decoded for row in frameRows]] = True
                        movie = item["movie"]
                        movieRecords.append({
                            "runIndex": int(runIndex), "movieName": movie["movieName"], "movieFile": movieFile, "stimulusNum": None if pd.isna(movie["stimulusNum"]) else int(movie["stimulusNum"]),
                            "widthPixels": int(movie["widthPixels"]), "heightPixels": int(movie["heightPixels"]), "frameWidthPixels": item["size"][0], "frameHeightPixels": item["size"][1],
                            "fps": None if pd.isna(movie["fps"]) else float(movie["fps"]), "codec": movie["codec"], "pixelFormat": movie["pixelFormat"], "colorMatrixUsed": matrix,
                            "framesShown": len(rows), "framesDecoded": decoded})
                    progress.finish(f"Extracted {nFrames:,} frames")
                frames.flush()
                if not decodedOK.all():
                    pglMessages.warning(f"{int((~decodedOK).sum())} frames shown are past the end of their movie as decoded; they are left black (frameDecoded False).", level=1)
                table["frameDecoded"] = decodedOK

                # the matrix: frames by y, x and channel, each frame's facts on the frame dimension
                productID = str(uuid4())
                recorder = getExecutionRecorder()
                coordinates = {"frame": np.arange(nFrames, dtype=np.int64), "y": np.arange(frameHeight, dtype=np.int64), "x": np.arange(frameWidth, dtype=np.int64), "channel": np.asarray(["R", "G", "B"])}
                coordinates.update({name: ("frame", self._coordinate(table[name])) for name in table.columns})
                data = xr.DataArray(frames, dims=("frame", "y", "x", "channel"), coords=coordinates, attrs={
                    "description": "Each movie frame shown, in the order shown: 8-bit RGB from the movie file (not display-calibrated), scaled down; smaller frames at the top left.",
                    "missingValues": "whole numbers -1, times NaN, text empty", "resample": self.resample, "clock": "getSecs is the experiment's clock (pgl.getSecs); experimentTime is seconds from the start of the first task, with the display delay"})
                existing = set(session.dataMatrices) | set(getattr(getattr(session, "mri", None), "dataMatrices", None) or {})
                matrixName, suffix = self.outputName, 2
                while matrixName in existing: matrixName, suffix = f"{self.outputName}_v{suffix}", suffix + 1
                output = pglDataMatrix(data, name=matrixName)
                output.provenance = {"operation": "movieFrames", "productID": productID, "producerActionID": recorder.actionID if recorder is not None else None, "outputRole": "frames",
                                     "runIndices": sorted({int(index) for index in table["runIndex"]}), "frameWidthPixels": frameWidth, "frameHeightPixels": frameHeight, "resample": self.resample}
                # chunks of whole frames, about 4 MB each, so a frame is read on its own
                chunkFrames = int(max(1, min(nFrames, (4 * 1024**2) // max(1, frameWidth * frameHeight * 3))))
                with pglProgress("Writing the movie-frames matrix") as progress:
                    progress(0, "Writing")
                    savedPath = pglStorage.saveDataMatrix(output, str(workspace / "matrices"), chunks={"frame": chunkFrames})
                    progress.finish("Written")
                restored = pglStorage.loadDataMatrix(savedPath)
                stored = restored.requireData()
                if restored.uuid != output.uuid or stored.shape != data.shape or stored.dtype != data.dtype: raise ValueError("The movie-frames matrix changed when it was written.")
                del frames, data, output
                (workspace / "frames.npy").unlink()
            except BaseException:
                shutil.rmtree(workspace, ignore_errors=True)
                raise

            session.dataMatrices = {**session.dataMatrices, matrixName: restored}
            declaration = {"role": "frames", "matrixName": matrixName, "matrixUUID": restored.uuid, "dimensions": list(stored.dims), "shape": list(stored.shape), "dtype": str(stored.dtype)}

            # running again with the same name replaces the earlier product
            previous = next((record["productID"] for entry in reversed(session.actionHistory) if entry.actionStatus == pglActionStatus.SUCCESS for record in entry.actionProducts
                             if record.get("name") == self.outputName and record.get("kind") == "movieFrames" and record.get("recordStatus") == "committed"), None)
            runRecords = [{"runIndex": int(runIndex), "name": str(getattr(getattr(runs[runIndex], "experimentSettings", None), "runName", "") or f"Run {runIndex}"),
                           "taskName": str(rows["taskName"].iloc[0] or ""), "nFrames": len(rows), "nShowings": int(rows["showing"].nunique()),
                           "nTrials": int(rows["trialNum"].dropna().nunique())} for runIndex, rows in table.groupby("runIndex")]
            self.registerProduct(self.outputName, "movieFrames", session=session, productID=productID, supersedesProductID=previous, metadata={
                "schemaVersion": 1, "operation": "movieFrames", "matrices": [declaration], "nFrames": nFrames, "frameWidthPixels": frameWidth, "frameHeightPixels": frameHeight,
                "resample": self.resample, "matrixBytes": matrixBytes, "nRuns": len(runRecords), "runs": runRecords, "movies": movieRecords,
                "description": "Each movie frame shown (RGB), with when it was shown: its trial, segment and times, and what the movie is."})
            # the replaced product's frames are released, so the checkpoint does not save them twice (history keeps its record)
            if previous is not None:
                record = next(record for entry in session.actionHistory for record in entry.actionProducts if record.get("productID") == previous)
                released = [item["matrixName"] for item in (record.get("metadata") or {}).get("matrices", []) if isinstance(item, dict) and item.get("matrixName") in session.dataMatrices]
                if released:
                    session.dataMatrices = {name: matrix for name, matrix in session.dataMatrices.items() if name not in released}
                    pglMessages.message(f"Released the frames of the {self.outputName!r} product this replaces (matrix {', '.join(released)})")
            pglMessages.message(f"Extracted {nFrames:,} movie frames ({frameWidth}×{frameHeight}) from {len(movies)} movies into matrix {matrixName!r}")
            return session

        ################################################################
        # Show a frame (in a notebook) with when it was shown
        ################################################################
        @classmethod
        def displayProduct(cls, product, *, frame=0, cacheDirectory=None):
            """Show frame number frame (default the first) of the movie-frames matrix, with its trial, times and how long it
            was shown. The database viewer shows them one at a time, by trial, movie and frame."""
            matrix = product.getMatrix("frames")
            if matrix is None: return None
            data = matrix.requireData()
            if not 0 <= frame < data.sizes["frame"]: return pglMessages.warning(f"frame must be from 0 to {data.sizes['frame'] - 1}.")
            shown = data.isel(frame=frame)
            facts = {name: np.asarray(shown.coords[name].values).item() for name in ("runIndex", "trialNum", "trialTime", "segmentNum", "segmentTime", "experimentTime", "getSecs", "movieName", "movieFrame", "durationSeconds", "refreshes")}
            text = (f"Frame {frame} of {data.sizes['frame']}: run {facts['runIndex']}, trial {facts['trialNum']} at {facts['trialTime']:.3f} s, segment {facts['segmentNum']} at {facts['segmentTime']:.3f} s; "
                    f"{facts['movieName']} frame {facts['movieFrame']}, shown {facts['durationSeconds'] * 1000:.0f} ms ({facts['refreshes']} refreshes); experiment {facts['experimentTime']:.3f} s, getSecs {facts['getSecs']:.3f}")
            pglMessages.print(text)
            width, height = int(shown.coords["frameWidthPixels"].values), int(shown.coords["frameHeightPixels"].values)
            figure, axis = plt.subplots(figsize=(6, 6 * height / width))
            axis.imshow(np.asarray(shown.values)[:height, :width])
            axis.set_axis_off()
            axis.set_title(f"{facts['movieName']} frame {facts['movieFrame']} (trial {facts['trialNum']})")
            return figure

    #+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+
    # action stub
    #+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+#+
    class stub(pglAction):

        # parameters
                
        ################################
        # configure
        ################################
        def configure(self, *, session=None, **kwargs) -> None:

            # set parameters
            self.configureTraits(**kwargs)
                
            # we are now configured, so call super to set status
            super().configure(session=session)
            
        ################################
        # run
        ################################
        def _run(self, session: pglSession) -> pglSession:
            '''
            
            
            Returns:
                pglSession:  session
            '''
            # import mne
            import mne

            # check for mne session
            if session.mne is None or session.mne.raw is None:
                self.setError("session does not have raw mne loaded")
                return None

            # check for mne epochs
            if session.mne.epochs is None:
                self.setError("session does not have epochs created: run mneCreateEpochs")
                return None

            # and return
            return session
        
    ################################################################
    # Load a deferred Flywheel MRI session
    ################################################################
    class loadFlywheel(pglAction):
        """Choose Flywheel MRI files using a saved import-settings profile.

        By default, dicom=True selects DICOM files or archives, downloads
        them during execution, and converts each selected source with
        dcm2niix into NIfTI images and JSON sidecars.
        Failed conversions fall back to a matching NIfTI from the same
        Flywheel acquisition. Sources that cannot be loaded are skipped.
        Set dicom=False to select NIfTI files and attach their pinned sources
        without downloading image payloads.

        Use saveRawSession() later to stream acquisition bytes into storage.
        
        One selected Flywheel session returns one PGL session. Multiple
        selected Flywheel sessions return a list of separate PGL sessions in
        selection order. Supplying an existing session requires a single
        Flywheel session and an empty MRI attachment.
        
        Configuring records only which files to download: the settings name,
        labels, and for each scan its pin (Flywheel IDs, file name, version,
        size and hash). Running reads the acquisitions' and session's labels
        and times from Flywheel; scan parameters come from the images and the
        sidecars converted from their DICOM headers. Neither history nor the
        scans keep Flywheel's records, DICOM headers, or the participant's
        details (name, ID, birth date and the like: they are removed from
        the sidecars too). It never stores credentials, the SDK client, or
        caller-local cache configuration.

        Restored actions reconnect using their recorded import profile.
        Callers can also supply runtime access through
        run(flywheel=..., cacheDirectory=...).
        """

        settingsName = Unicode("", help="Resolved import-settings profile used to select Flywheel scans")
        selectedScans = List(Dict(), help="Ordered scan names and the Flywheel file each pins (pglFlywheel._scanPin: IDs, file name, version, size, hash)")
        experimentName = Unicode("", help="Explicit PGL experiment label")
        subjectID = Unicode("", help="Session subject label")
        dicom = Bool(True, help="Select DICOM files and convert them to NIfTI")
        showScanCounts = Bool(False, help="Show matching file counts in the session chooser. Fetches scan metadata for every session and can be slow.")

        # Runtime resources must not enter action history or pipeline recipes.
        _client = Any(default_value=None, allow_none=True).tag(serialize=False)

        # ====================================================================
        @validate("selectedScans")
        def _keepOnlyPins(self, proposal):
            """However they are set (configure, configureTraits, a recipe or history from before), the scans keep only their
            pins (pglFlywheel._scanPin): older configurations kept Flywheel's whole records, with DICOM headers."""
            return self._normalizedRecipeSettings({"selectedScans": proposal["value"]})[0]["selectedScans"]

        # ====================================================================
        def _normalizedRecipeSettings(self, settings):
            """Recorded selectedScans as they are kept now (_keepOnlyPins): only each scan's pin."""
            from .pglFlywheel import pglFlywheel
            scans = settings.get("selectedScans")
            if not isinstance(scans, list): return settings, None
            pinned = [{**record, "sourceMetadata": pglFlywheel._scanPin(record["sourceMetadata"])}
                      if isinstance(record, dict) and isinstance(record.get("sourceMetadata"), dict) and isinstance(record["sourceMetadata"].get("selection"), dict) else record
                      for record in scans]
            return {**settings, "selectedScans": pinned}, "selectedScans keep only the Flywheel file each scan loads (its pin); the Flywheel records recorded with them, with DICOM headers, are left out."

        # ====================================================================
        def _recipeDefaults(self, missing):
            """Recover NIfTI mode for recipes saved before DICOM support."""
            defaults = super()._recipeDefaults(missing)
            if "dicom" in defaults and self.selectedScans:
                try:
                    sourceNames = [scan["sourceMetadata"]["selection"]["fileName"] for scan in self.selectedScans]
                except (TypeError, KeyError):
                    return defaults
                if all(isinstance(name, str) and name.lower().endswith((".nii", ".nii.gz")) for name in sourceNames):
                    defaults["dicom"] = False
            return defaults

        # ====================================================================
        def configure(self, settingsName=None, *, experimentName=None, subjectID=None, showScanCounts=False, dicom=True, projectName=None, verbose=False):
            """Connect and choose scans using a saved import-settings profile.

            settingsName=None selects the default import-settings profile.
            The profile supplies the keychain identity; Flywheel files are kept
            in the database settings' cacheDir (the session cache).
            Successful configuration records the resolved profile name.

            showScanCounts=False keeps scan discovery lazy while browsing.
            True fetches acquisition/file metadata for every session in a
            browsed project to display matching file counts. This can be slow.
            By default, dicom=True selects DICOM files/archives for conversion
            during run. Set dicom=False to select existing NIfTIs directly.
            projectName selects the initial project by label or ID.
            verbose=True enables Flywheel project and session browsing messages.

            Cancel or invalid input leaves this action unconfigured.
            Configuration downloads no image or DICOM payload and creates no
            cache directory.

            experimentName is explicit; a Flywheel project is not automatically
            assumed to be a PGL experiment. Unset labels remain unset and are
            subject to the ordinary saveRawSession() metadata checks.
            """

            from .pglFlywheel import pglFlywheel
            from .pglPipeline import pglActionStatus
            from .pglSession import pglSession
            from .pglSettings import pglSettingsManager

            # Clear earlier configuration and runtime access before starting.
            # Cancellation must not leave an earlier selection ready to run.
            self.status = pglActionStatus.INITIALIZED
            self.error = None
            self.settingsName = ""
            self.selectedScans = []
            self.experimentName = ""
            self.subjectID = ""
            self.dicom = True
            self.showScanCounts = False
            self._client = None

            # Validate the browsing option before loading settings or connecting.
            if type(showScanCounts) is not bool:
                pglMessages.warning("Flywheel loading was not configured: showScanCounts must be Boolean.", level=1)
                return
            self.showScanCounts = showScanCounts
            if type(dicom) is not bool:
                pglMessages.warning("Flywheel loading was not configured: set dicom to True or False.")
                return
            self.dicom = dicom
            if type(verbose) is not bool:
                pglMessages.warning("Flywheel loading was not configured: set verbose to True or False.")
                return
            if projectName is not None and not isinstance(projectName, str):
                pglMessages.warning("Flywheel loading was not configured: set projectName to a Flywheel project label or ID, or None.")
                return

            # Validate the requested profile name before loading settings.
            if settingsName is not None:
                if not isinstance(settingsName, str) or not settingsName.strip():
                    pglMessages.warning("Flywheel loading was not configured: settingsName must be a nonempty string or None.", level=0)
                    return

            # Resolve the named profile, or the default when no name is given.
            importSettings = pglSettingsManager.getImportSettings(settingsName=settingsName)
            if importSettings is None: return

            # Validate the profile's cache path and explicit session labels
            # before connecting or opening the selection dialog.
            try:
                # the database settings' cacheDir (the session cache), as every session's files are
                cachePath = self._databaseCacheDirectory()
                experimentLabel = pglSession._normalizeSessionLabel(experimentName, "experimentName")
                subjectLabel = pglSession._normalizeSessionLabel(subjectID, "subjectID")

            except (TypeError, ValueError) as error:
                pglMessages.warning(f"Flywheel loading was not configured: {error}", level=0)
                return

            # Retrieve the keychain credential using exactly this profile.
            flywheel = pglFlywheel(settings=importSettings)
            if flywheel.fw is None: return

            # Browse and select scans. Keep an empty accepted selection
            # distinct from cancellation for the execution warning.
            selectedScans = flywheel.choose(showScanCounts=self.showScanCounts, dicom=self.dicom, projectName=projectName, verbose=verbose)
            if selectedScans is None: return
            if not selectedScans:
                self.error = ValueError("no scans were selected")
                return
            multipleSessions = len({(scan["projectID"], scan["sessionID"]) for scan in selectedScans}) > 1

            # Pin the selected file versions from each chosen session.
            # This reads metadata only, without creating the cache directory.
            if multipleSessions:
                mri = flywheel._pinSelectedMRI(selectedScans, cacheDirectory=cachePath, dicom=self.dicom)
            else:
                mri = flywheel.toMRI(cacheDirectory=cachePath, dicom=self.dicom)
            if mri is None: return

            # Use the Flywheel subject label unless explicitly overridden.
            if subjectID is None and not multipleSessions:
                subjects = {
                    pglSession._normalizeSessionLabel(scan.sourceMetadata["selection"]["subjectID"], "Flywheel subjectID")
                    for scan in mri.scans
                }
                if len(subjects) != 1:
                    pglMessages.warning("Flywheel loading was not configured: selected scans do not share one subject label.", level=0)
                    return
                subjectLabel = next(iter(subjects))

            # Retain which file each scan is (its pin), not the temporary MRI collection or anything read about it:
            # running reads labels and times again, and every execution constructs independent working scans.
            records = [{"name": scan.name, "sourceMetadata": pglFlywheel._scanPin(scan.sourceMetadata)} for scan in mri.scans]

            # Commit the resolved profile name and accepted scan configuration.
            self.settingsName = importSettings.name
            self.selectedScans = records
            self.experimentName = experimentLabel or ""
            self.subjectID = subjectLabel or ""

            # Keep the connected client and resolved cache path runtime-only.
            # Neither resource enters action history or pipeline recipes.
            self._client = flywheel.fw
            super().configure()

        # ====================================================================
        def run(self, *args, **kwargs):
            """Import one session or run separate, recorded imports for a batch."""
            if not self.isConfigured():
                if self.error is None: return super().run(*args, **kwargs)
                pglMessages.warning(f"Action {self.name} is not yet configured: {self.error}.")
                return None
            if getattr(self, "_executionInProgress", False): return super().run(*args, **kwargs)

            groups = {}
            try:
                for record in self.selectedScans:
                    selection = record["sourceMetadata"]["selection"]
                    groups.setdefault((selection["projectID"], selection["sessionID"]), []).append(record)
            except (TypeError, KeyError):
                return super().run(*args, **kwargs)
            if len(groups) <= 1: return super().run(*args, **kwargs)
            return self._runBatch(groups, args, kwargs)

        # ====================================================================
        @actionProgress
        def _runBatch(self, groups, args, kwargs):
            """Preserve independent action history and subject identity per session."""
            from .pglActionProgress import currentProgress, progressCall
            from .pglPipeline import pglActionStatus

            selections = [record["sourceMetadata"]["selection"] for group in groups.values() for record in group]
            subjects = {}
            try:
                for key, group in groups.items():
                    labels = {
                        pglSession._normalizeSessionLabel(record["sourceMetadata"]["selection"].get("subjectID"), "Flywheel subjectID")
                        for record in group
                    }
                    if len(labels) != 1: raise ValueError(f"Flywheel session {key[1]!r} has inconsistent subject labels. Refresh the selection and retry.")
                    subjects[key] = next(iter(labels))
                if self.subjectID and len({label for label in subjects.values() if label}) > 1:
                    raise ValueError("Omit subjectID= to preserve each subject's Flywheel ID when importing multiple subjects.")
            except (TypeError, ValueError) as error:
                self.setError(str(error))
                return None

            self._printMultiSessionSelection(selections)
            if (args and args[0] is not None) or kwargs.get("session") is not None:
                self.setError("Omit session= to import multiple Flywheel sessions into separate PGL sessions.")
                return None

            progress = currentProgress()
            totalScans = len(selections)
            completedScans = 0
            results = []
            self.status = pglActionStatus.RUNNING
            self.error = None
            self._executionInProgress = True
            try:
                for index, (key, group) in enumerate(groups.items(), start=1):
                    child = type(self)()
                    child.configureTraits(
                        settingsName=self.settingsName,
                        selectedScans=group,
                        experimentName=self.experimentName,
                        subjectID=self.subjectID or subjects[key] or "",
                        dicom=self.dicom,
                        showScanCounts=self.showScanCounts,
                    )
                    child.status = pglActionStatus.CONFIGURED
                    child.name = self.name
                    child.version = self.version
                    child.keepIntermediates = self.keepIntermediates
                    child._client = self._client
                    end = completedScans + len(group)
                    description = f"Flywheel session {index}/{len(groups)}"
                    try:
                        result = progressCall(progress, completedScans / totalScans, end / totalScans, description, child.run, *args, **kwargs)
                    except Exception as error:
                        pglMessages.warning(f"Could not import Flywheel session {key[1]!r}: {error}. Check the connection and cache settings before retrying.")
                        result = None
                    finally:
                        self.actionHistory.extend(child.actionHistory)
                    if result is not None: results.append(result)
                    completedScans = end
            except (KeyboardInterrupt, SystemExit) as error:
                self.status = pglActionStatus.FAILED
                self.error = RuntimeError(f"{type(error).__name__}: Flywheel import was interrupted.")
                raise
            finally:
                self._executionInProgress = False

            if not results:
                self.setError("No Flywheel sessions were imported. Check the session errors and retry.")
                return None
            self.status = pglActionStatus.SUCCESS
            pglMessages.print(f"Returned {len(results)} of {len(groups)} selected Flywheel sessions.")
            return results

        # ====================================================================
        @staticmethod
        def _databaseCacheDirectory(cacheDirectory=None):
            """The cache Flywheel files are kept in: cacheDirectory if given, else the database settings' cacheDir (the session
            cache), as a local path. Raises ValueError if there is none."""
            from .pglDatabase import pglDatabase
            settings = None
            if cacheDirectory is None:
                with pglMessages.collectWarnings():
                    settings = pglDatabase.getSettings()
                if settings is None: raise ValueError("There are no database settings, whose cacheDir holds the Flywheel files. Make them with pgl.databaseSettings().")
            return pglDatabase._resolveCacheDirectory(cacheDirectory, settings=settings)

        # ====================================================================
        def _run(self, session=None, *, flywheel=None, cacheDirectory=None):
            """Attach pinned, unopened MRI sources to a new or existing session.

            None session creates a new session with the configured labels.
            An existing session retains its labels and all other contents.
            Existing MRI data is never silently replaced or merged.

            Runtime overrides allow execution of a restored/copied action
            without repeating interactive selection or repinning files.

            NIfTI mode attaches the pinned source without downloading it.
            DICOM mode streams the pinned source during this call, verifies
            its recorded size/checksum, and converts it with dcm2niix.
            If a source fails, the action tries an existing NIfTI from its
            acquisition and skips the source if neither route succeeds.

            Attaching to an existing session does not establish temporal
            alignment between MRI scans and behavioral runs.
            """

            from .pglActionProgress import currentProgress
            from .pglFlywheel import pglFlywheel, pglFlywheelMRIBacking, pglFlywheelSession
            from .pglMRI import pglMRI, pglMRIScan
            from .pglSession import pglSession
            from .pglSettings import pglSettingsManager

            progress = currentProgress()
            if progress is not None: progress(0, "Preparing Flywheel scan sources")
            # a new session made here (for a DICOM conversion's working folder), labelled below
            madeSession = None

            if session is not None:
                if not isinstance(session, pglSession):
                    self.setError("session must be a pglSession or None.")
                    return None

                if session.mri is not None:
                    self.setError("The supplied session already has MRI data. loadFlywheel will not overwrite or merge it.")
                    return None

            # Use the configured runtime client unless explicitly overridden.
            client = self._client
            cacheValue = cacheDirectory
            if flywheel is not None:
                if not isinstance(flywheel, pglFlywheel) or flywheel.fw is None:
                    self.setError("Supply a working pglFlywheel instance.")
                    return None
                client = flywheel.fw
            elif client is None and self.settingsName:
                importSettings = pglSettingsManager.getImportSettings(settingsName=self.settingsName)
                if importSettings is not None:
                    client = pglFlywheel(settings=importSettings).fw

            if client is None:
                self.setError("Flywheel runtime access is missing. Check the recorded profile with importSettings(), or run loadFlywheel with an explicit Flywheel connection and cache directory.")
                return None

            try:
                # the cache: cacheDirectory if given, else the database settings' cacheDir (resolved, not created)
                cachePath = self._databaseCacheDirectory(cacheValue)
                if not self.selectedScans:
                    raise ValueError("No pinned scans are configured.")

                # Work with independent metadata copies on every execution (only pins: see _keepOnlyPins).
                records = [pglMRIScan._copyMetadata(record) for record in self.selectedScans]

                # Recheck persisted configuration, including recipes edited
                # through configureTraits() rather than configure().
                sessionKeys = set()
                for record in records:
                    if set(record) != {"name", "sourceMetadata"}:
                        raise ValueError("Invalid configured scan record.")

                    provenance = record["sourceMetadata"]
                    selection = provenance["selection"]
                    fileMetadata = provenance["file"]
                    sessionKeys.add((selection["projectID"], selection["sessionID"]))

                    if fileMetadata["name"] != selection["fileName"]:
                        raise ValueError("Pinned filename differs from selection metadata.")
                    if self.dicom:
                        fileType = selection.get("fileType", "")
                        isDicomType = (
                            isinstance(fileType, str)
                            and fileType.casefold() in {"dicom", "dicom-zip", "dcm"}
                        )
                        if (
                            fileType == "nifti"
                            or (
                                not isDicomType
                                and not pglFlywheelMRIBacking.isDicomFileName(selection["fileName"])
                            )
                        ):
                            raise ValueError("A non-DICOM source was configured for DICOM conversion.")

                # Each action execution attaches MRI from one source session.
                if len(sessionKeys) != 1:
                    raise ValueError("Use run() to import multiple Flywheel sessions into separate PGL sessions.")

                # what the pins don't hold, read from Flywheel now: the acquisitions' and the session's labels and times,
                # and the files' classification (scan parameters come from the images and their sidecars)
                if progress is not None: progress(0.01, "Reading Flywheel session and acquisition labels")
                records = self._describeSources(records, client)

                scanRange = progress.section(0.02, 0.95) if progress is not None else None
                if self.dicom:
                    provenance = records[0]["sourceMetadata"]
                    selection = provenance["selection"]
                    sessionMetadata = provenance.get("session", {})
                    projectName = selection.get("projectName") or selection["projectID"]
                    sessionLabel = sessionMetadata.get("label") or selection.get("sessionLabel") or selection.get("sessionName") or "unknown"
                    subjectID = selection.get("subjectID") or self.subjectID or "unknown"
                    savedBounds = selection.get("acquisitionTimeBounds")
                    bounds = pglFlywheelSession._acquisitionBounds(savedBounds) if isinstance(savedBounds, list) else ()
                    selectedOnly = not bounds
                    if selectedOnly:
                        bounds = pglFlywheelSession._acquisitionBounds(
                            record["sourceMetadata"].get("acquisition", {}).get("timestamp") for record in records
                        )
                    pglMessages.printHeader("Flywheel DICOM to NIfTI")
                    pglMessages.print(f"Project: {projectName}")
                    pglMessages.print(f"Session label: {sessionLabel}")
                    pglMessages.print(f"Session ID: {selection['sessionID']}")
                    pglMessages.print(f"Subject ID: {subjectID}")
                    acquired = pglFlywheelSession._localizeTimestamp(sessionMetadata.get("timestamp"), sessionMetadata.get("timezone"), selection["sessionID"])
                    acquisitionTime = pglFlywheelSession._formatAcquisitionTime(acquired) or selection.get("acquisitionTimeText")
                    if acquisitionTime: pglMessages.print(f"Acquisition time: {acquisitionTime}")
                    duration = self._formatSessionDuration(bounds, selectedOnly=selectedOnly)
                    pglMessages.print(f"Session duration: {duration}")
                    pglMessages.print(f"Selected DICOM files or archives: {len(records)}")
                    pglMessages.print()
                    # converted into the working folder of the session they are for (a new one is made here, see below)
                    if session is None: session = madeSession = pglSession()
                    mri = self._convertDicomSources(records, client, cachePath, workingFolder=session._workingFolder("dicomConversion"), progress=scanRange)
                    updatedDuration = self._formatSessionDuration(bounds, selectedOnly=selectedOnly, scans=mri.scans)
                    if updatedDuration != duration: pglMessages.print(f"Session duration: {updatedDuration}")
                else:
                    scans = []
                    for index, record in enumerate(records):
                        provenance = record["sourceMetadata"]
                        selection = provenance["selection"]
                        fileMetadata = provenance["file"]
                        if scanRange is not None: scanRange(index / len(records), f"Preparing NIfTI {index + 1}/{len(records)} — {selection['fileName']}")

                        fileType = selection.get("fileType")
                        if (
                            fileType != "nifti"
                            and not (
                                fileType is None
                                and isinstance(selection.get("fileName"), str)
                                and selection["fileName"].lower().endswith((".nii", ".nii.gz"))
                            )
                        ):
                            raise ValueError("A non-NIfTI source was configured for NIfTI loading.")

                        # Reconstruct the recorded source version without
                        # downloading NIfTI payloads.
                        backing = pglFlywheelMRIBacking(
                            client,
                            selection["acquisitionID"],
                            selection["fileName"],
                            version=fileMetadata["version"],
                            sizeBytes=fileMetadata["size"],
                            sourceHash=fileMetadata["hash"],
                        )

                        scan = pglMRIScan(name=record["name"], sourceMetadata=provenance)
                        if scan.attachBacking(backing, cacheDirectory=cachePath) is None:
                            raise ValueError("Could not attach the configured MRI source.")
                        scans.append(scan)

                    mri = pglMRI()
                    mri.scans = scans

                # Create a new acquisition session with the configured labels.
                # Existing session labels remain authoritative, including labels
                # derived from behavioral runs.
                creatingSession = session is None or session is madeSession
                if creatingSession:
                    if session is None: session = pglSession()
                    session.experimentName = self.experimentName
                    session.subjectID = self.subjectID

            except (TypeError, ValueError, KeyError) as error:
                self.setError(f"Flywheel session was not loaded: {error}")
                return None

            projectID, flywheelSessionID = next(iter(sessionKeys))
            if not mri.scans:
                if progress is not None: progress(0.98, "No Flywheel scans loaded")
                pglMessages.print("No Flywheel scans were loaded. The session has no attached MRI data.")
                return session

            if progress is not None: progress(0.98, f"Attaching {len(mri.scans)} MRI scan(s) to the session")
            destination = "a new session" if creatingSession else "the existing session"
            sourceKind = "NIfTI" if self.dicom else "deferred NIfTI"
            pglMessages.message(f"Attaching {len(mri.scans)} {sourceKind} scan(s) from Flywheel project {projectID!r}, session {flywheelSessionID!r}, to {destination}.")

            if not creatingSession:
                pglMessages.message(f"Preserving {len(session.runs or [])} behavioral run(s), existing labels, and other session contents. Scan-to-run alignment is not performed.")

            # Attach the deferred MRI collection and return the same supplied
            # session, or the new session created above.
            session.add(mri)
            return session

        # ====================================================================
        @staticmethod
        def _describeSources(records, client):
            """Each pinned scan record with its sourceMetadata (pglFlywheel._scanSource) from Flywheel as it is now: its
            acquisition's and session's labels and times, and its file's classification. Each session and acquisition is
            read once. A scan whose acquisition or session can't be read keeps just its pin (a warning says so)."""
            from .pglFlywheel import pglFlywheel

            sessions, acquisitions, unread, described = {}, {}, [], []

            def read(cache, identifier, method):
                if identifier not in cache:
                    try: cache[identifier] = method(identifier)
                    except Exception: cache[identifier] = None  # SDK errors can hold authenticated URLs: not shown
                return cache[identifier]

            for record in records:
                pin = record["sourceMetadata"]
                selection = pin["selection"]
                session = read(sessions, selection["sessionID"], client.get_session)
                acquisition = read(acquisitions, selection["acquisitionID"], client.get_acquisition)
                if session is None or acquisition is None: unread.append(selection["fileName"])
                file = dict(pin["file"])
                match = next((candidate for candidate in (getattr(acquisition, "files", None) or []) if getattr(candidate, "name", None) == file["name"]), None)
                if match is not None: file["classification"] = getattr(match, "classification", None)
                source = pglFlywheel._scanSource(selection, file, acquisition=acquisition, session=session, versionPinnedAt=pin.get("versionPinnedAt") or "toMRI")
                described.append({"name": record["name"], "sourceMetadata": source})
            if unread:
                pglMessages.warning(f"Could not read the Flywheel labels and acquisition times of {len(unread)} scan(s) ({', '.join(unread[:3])}{'…' if len(unread) > 3 else ''}). They are loaded without them; check the Flywheel connection to have them.", level=1)
            return described

        # ====================================================================
        def _printMultiSessionSelection(self, selectedScans):
            """Summarize a selection that spans multiple Flywheel sessions."""
            from .pglFlywheel import pglFlywheelSession

            grouped = {}
            for scan in selectedScans: grouped.setdefault((scan["projectID"], scan["sessionID"]), []).append(scan)
            sessions = [scans[0] for scans in grouped.values()]
            projects = dict.fromkeys(scan.get("projectName") or scan["projectID"] for scan in sessions)
            labels = [scan.get("sessionLabel") or scan.get("sessionName") or "unknown" for scan in sessions]
            subjects = dict.fromkeys(scan.get("subjectID") or "unknown" for scan in sessions)
            durations = []
            for scan in sessions:
                savedBounds = scan.get("acquisitionTimeBounds", [])
                bounds = pglFlywheelSession._acquisitionBounds(savedBounds) if isinstance(savedBounds, list) else ()
                durations.append(self._formatSessionDuration(bounds, selectedOnly=False))

            pglMessages.printHeader("Flywheel selection across sessions")
            pglMessages.print(f"Projects: {', '.join(projects)}")
            pglMessages.print(f"Session labels: {', '.join(labels)}")
            pglMessages.print(f"Session IDs: {', '.join(scan['sessionID'] for scan in sessions)}")
            pglMessages.print(f"Subject IDs: {', '.join(subjects)}")
            pglMessages.print(f"Acquisition times: {', '.join(scan.get('acquisitionTimeText') or 'unknown' for scan in sessions)}")
            pglMessages.print(f"Session durations: {', '.join(durations)}")
            counts = ", ".join(str(len(scans)) for scans in grouped.values())
            fileLabel = "DICOM files or archives" if self.dicom else "NIfTI files"
            pglMessages.print(f"Selected {fileLabel}: {counts} by session ({len(selectedScans)} total)")

        # ====================================================================
        @staticmethod
        def _formatSessionDuration(bounds, *, selectedOnly, scans=()):
            """Describe the recorded acquisition span and any known scan ends."""
            import math
            from datetime import timedelta

            from .pglFlywheel import pglFlywheelSession

            if not bounds: return "unknown"
            firstStart, lastStart = bounds
            latestEnd = lastStart
            haveFinalDuration = False
            for scan in scans:
                duration = scan.sidecar.get("AcquisitionDuration")
                acquisition = scan.sourceMetadata.get("acquisition", {})
                start = pglFlywheelSession._acquisitionBounds([acquisition.get("timestamp")])
                if not start or (start[0].tzinfo is None) != (firstStart.tzinfo is None): continue
                if not firstStart <= start[0] <= lastStart: continue
                try:
                    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0: continue
                    end = start[0] + timedelta(seconds=duration)
                except OverflowError:
                    continue
                latestEnd = max(latestEnd, end)
                if start[0] == lastStart: haveFinalDuration = True

            if latestEnd == firstStart: return "unknown"
            complete = haveFinalDuration and not selectedOnly
            elapsed = (latestEnd - firstStart).total_seconds()
            span = str(timedelta(seconds=round(elapsed) if complete else int(elapsed)))
            scope = "selected acquisitions only, " if selectedOnly else ""
            if complete: return f"about {span} (first acquisition start to final scan end)"
            endpoint = "including available scan durations" if latestEnd > lastStart else "first to last acquisition start"
            return f"at least {span} ({scope}{endpoint})"

        # ====================================================================
        def _externalTools(self):
            """dcm2niix, when it converts DICOM files (dicom); none when it downloads NIfTIs."""
            return ("dcm2niix",) if self.dicom else ()

        # ====================================================================
        def _convertDicomSources(self, records, client, cachePath, *, workingFolder, progress=None):
            """Convert DICOM sources or download their Flywheel NIfTI fallback, into workingFolder (the session's, pglSession._workingFolder);
            cachePath is the cache's root (for dcm2niix's logs, in its toolLogs)."""
            import re
            import shutil
            import stat
            import tempfile
            import zipfile
            from pathlib import Path, PurePosixPath

            from .pglExternalTools import pglDcm2niix
            from .pglFlywheel import pglFlywheelMRIBacking
            from .pglMRI import pglMRI, pglMRIScan

            cacheDirectory = Path(cachePath)
            cacheDirectory.mkdir(parents=True, exist_ok=True)
            if progress is not None: progress(0, "Checking dcm2niix availability")
            tool = pglDcm2niix()
            toolAvailable = tool.checkAvailable(cacheDirectory=cachePath)
            if not toolAvailable:
                pglMessages.warning(str(tool._conversionSetupError()), wrapText=False)

            # converted for a session not saved yet: in its working folder in the cache, whose files are
            # linked into the checkpoint's folder when it is saved (the DICOM downloads are removed as
            # soon as each is converted)
            conversionAreaPath = Path(workingFolder)
            publishedDirectory = conversionAreaPath / "derived" / "dicomConversions"

            def extractArchive(archivePath, destination):
                """Extract a ZIP without allowing paths or links outside it."""
                destination.mkdir(parents=True, exist_ok=False)
                with zipfile.ZipFile(archivePath) as archive:
                    for member in archive.infolist():
                        memberName = member.filename.replace("\\", "/")
                        memberPath = PurePosixPath(memberName)
                        if (
                            memberPath.is_absolute()
                            or any(part in ("..",) for part in memberPath.parts)
                            or (memberPath.parts and ":" in memberPath.parts[0])
                        ):
                            raise ValueError(f"Unsafe path in DICOM archive: {member.filename!r}.")
                        if not memberPath.parts:
                            if member.is_dir():
                                continue
                            raise ValueError(f"Invalid empty path in DICOM archive: {member.filename!r}.")

                        mode = member.external_attr >> 16
                        kind = stat.S_IFMT(mode)
                        if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                            raise ValueError(f"Unsupported special file in DICOM archive: {member.filename!r}.")
                        if stat.S_ISLNK(mode):
                            raise ValueError(f"Symbolic links are not allowed in DICOM archives: {member.filename!r}.")

                        target = destination.joinpath(*memberPath.parts)
                        if member.is_dir():
                            target.mkdir(parents=True, exist_ok=True)
                            continue

                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(member, "r") as source, target.open("xb") as output:
                            shutil.copyfileobj(source, output, length=1024 * 1024)

            # ================================================================
            def prepareDicomInput(sourcePath, sourceName, inputDirectory, scanProgress):
                """Expand an outer ZIP and any per-series ZIPs into one tree."""
                if sourceName.casefold().endswith(".zip") or zipfile.is_zipfile(sourcePath):
                    if scanProgress is not None: scanProgress(None, f"Extracting DICOM archive — {sourceName}")
                    extractArchive(sourcePath, inputDirectory)
                else:
                    if scanProgress is not None: scanProgress(None, f"Staging DICOM file — {sourceName}")
                    inputDirectory.mkdir(parents=True, exist_ok=False)
                    shutil.copyfile(sourcePath, inputDirectory / Path(sourceName).name)

                for _ in range(8):
                    nestedArchives = sorted(
                        path for path in inputDirectory.rglob("*")
                        if path.is_file() and path.suffix.casefold() == ".zip"
                    )
                    if not nestedArchives:
                        return

                    if scanProgress is not None: scanProgress(None, f"Extracting nested DICOM archives — {sourceName}")
                    for archivePath in nestedArchives:
                        nestedDirectory = archivePath.with_name(archivePath.name + ".contents")
                        extractArchive(archivePath, nestedDirectory)
                        archivePath.unlink()

                if any(
                    path.is_file() and path.suffix.casefold() == ".zip"
                    for path in inputDirectory.rglob("*")
                ):
                    raise ValueError("DICOM archives are nested too deeply to convert safely.")

            def fileStem(filename):
                for suffix in (".nii.gz", ".nii", ".zip", ".dcm", ".dicom", ".ima"):
                    if filename.casefold().endswith(suffix):
                        return filename[:-len(suffix)]
                return filename

            def cleanBaseName(filename):
                cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", fileStem(filename))
                cleaned = re.sub(r"_+", "_", cleaned).strip("_.")
                return cleaned or "dicom"

            # ================================================================
            def download(backing, destination, sizeBytes, scanProgress, description):
                downloaded = 0
                sizeMiB = sizeBytes / (1024 ** 2)
                if scanProgress is not None:
                    scanProgress(None, f"{description} — 0.0/{sizeMiB:,.1f} MiB — {backing.path}")

                with backing.open() as source, destination.open("xb") as target:
                    while block := source.read(1024 * 1024):
                        target.write(block)
                        downloaded += len(block)
                        if scanProgress is not None:
                            scanProgress(None, f"{description} — {downloaded / (1024 ** 2):,.1f}/{sizeMiB:,.1f} MiB — {backing.path}")

            def loadScan(niftiPath, provenance):
                scan = pglMRIScan(
                    name=niftiPath.name,
                    localPath=str(niftiPath),
                    sourceMetadata=provenance,
                )
                if scan.data is None:
                    raise ValueError(f"Could not open NIfTI header for {scan.name!r}.")
                return scan

            # ================================================================
            def convertSource(backing, provenance, sourceDirectory, outputDirectory, scanProgress):
                sourceName = backing.path
                sourcePath = sourceDirectory / sourceName
                download(backing, sourcePath, provenance["file"]["size"], scanProgress, "Downloading DICOM")

                inputDirectory = sourceDirectory / "dicom"
                prepareDicomInput(sourcePath, sourceName, inputDirectory, scanProgress)

                if scanProgress is not None: scanProgress(None, f"Running dcm2niix — {sourceName}")
                pglMessages.print(f"Converting Flywheel DICOM {sourceName!r} with dcm2niix.")
                result = tool.runCommand(
                    arguments=[
                        "-z", "y",
                        "-b", "y",
                        "-ba", "n",
                        "-w", "1",
                        "-f", f"{cleanBaseName(sourceName)}_%s",
                        "-o", str(outputDirectory),
                        str(inputDirectory),
                    ],
                    cacheDirectory=cachePath,
                )
                if result is None:
                    raise RuntimeError("dcm2niix did not run successfully.")

                if scanProgress is not None: scanProgress(None, f"Validating converted NIfTI — {sourceName}")
                niftiFiles = sorted(
                    path for path in outputDirectory.iterdir()
                    if path.is_file() and path.name.casefold().endswith((".nii", ".nii.gz"))
                )
                if not niftiFiles:
                    raise ValueError("dcm2niix did not produce a NIfTI file.")

                pairedSidecars = set()
                scans = []
                for niftiPath in niftiFiles:
                    sidecarPath = pglMRIScan._sidecarPath(niftiPath)
                    if not sidecarPath.is_file():
                        raise ValueError(f"dcm2niix did not create the JSON sidecar for {niftiPath.name!r}.")
                    # with -ba n, dcm2niix copies the participant's details from the DICOM header into the sidecar:
                    # they are removed before anything reads it
                    pglMRIScan._writeSidecar(niftiPath, pglMRI._withoutPersonalFields(pglMRIScan._readSidecar(niftiPath)))

                    scanProvenance = {
                        **provenance,
                        "conversion": {
                            "software": "dcm2niix",
                            "sourceFile": sourceName,
                            "outputFile": niftiPath.name,
                        },
                    }
                    scan = loadScan(niftiPath, scanProvenance)
                    pglMRIScan._writeSidecar(niftiPath, scan.sidecar)
                    scans.append(scan)
                    pairedSidecars.add(sidecarPath.name)

                jsonFiles = {
                    path.name for path in outputDirectory.iterdir()
                    if path.is_file() and path.suffix.casefold() == ".json"
                }
                if jsonFiles != pairedSidecars:
                    raise ValueError("dcm2niix produced unpaired JSON sidecars.")
                return scans

            # ================================================================
            def downloadFallback(provenance, outputDirectory, scanProgress):
                selection = provenance["selection"]
                acquisitionID = selection["acquisitionID"]
                if scanProgress is not None: scanProgress(None, f"Looking for a Flywheel NIfTI fallback — {selection['fileName']}")
                try:
                    acquisition = client.get_acquisition(acquisitionID)
                    files = list(acquisition.files or [])
                except Exception:
                    raise RuntimeError("Could not read Flywheel acquisition files.") from None

                candidates = [
                    file for file in files
                    if isinstance(getattr(file, "name", None), str)
                    and file.name.casefold().endswith((".nii", ".nii.gz"))
                ]
                if not candidates:
                    raise ValueError("No NIfTI file was found in this Flywheel acquisition.")

                sourceStem = fileStem(selection["fileName"]).casefold()
                matching = [
                    file for file in candidates
                    if fileStem(file.name).casefold() == sourceStem
                ]
                candidates = matching or candidates
                if len(candidates) != 1:
                    raise ValueError("Could not identify a unique NIfTI file in this Flywheel acquisition.")

                file = candidates[0]
                fileMetadata = {
                    "name": file.name,
                    "type": "nifti",
                    "version": getattr(file, "version", None),
                    "size": getattr(file, "size", None),
                    "hash": getattr(file, "hash", None),
                }
                backing = pglFlywheelMRIBacking(
                    client,
                    acquisitionID,
                    file.name,
                    version=fileMetadata["version"],
                    sizeBytes=fileMetadata["size"],
                    sourceHash=fileMetadata["hash"],
                )
                acquisitionLabel = provenance.get("acquisition", {}).get("label")
                fallbackProvenance = {
                    **provenance,
                    "selection": {
                        **selection,
                        "name": f"{acquisitionLabel}: {file.name}" if acquisitionLabel else file.name,
                        "fileName": file.name,
                        "fileType": "nifti",
                    },
                    "versionPinnedAt": "loadFlywheel",
                    "file": fileMetadata,
                    "fallback": {"selection": selection, "file": provenance["file"]},
                }
                pglMessages.print(f"Downloading existing Flywheel NIfTI {file.name!r} for {selection['fileName']!r}.")
                niftiPath = outputDirectory / file.name
                download(backing, niftiPath, fileMetadata["size"], scanProgress, "Downloading NIfTI fallback")
                if scanProgress is not None: scanProgress(None, f"Validating NIfTI fallback — {file.name}")
                return loadScan(niftiPath, fallbackProvenance)

            mri = pglMRI()
            scanCount = len(records)
            with tempfile.TemporaryDirectory(prefix=".pgl-dicom-", dir=str(conversionAreaPath)) as temporary:
                publishedDirectory.mkdir(parents=True)
                try:
                    for index, record in enumerate(records):
                        provenance = record["sourceMetadata"]
                        selection = provenance["selection"]
                        fileMetadata = provenance["file"]
                        sourceName = selection["fileName"]
                        if index: pglMessages.printHeader(fillChar="-")
                        # Advance the overall bar by scans processed. The
                        # download status shows bytes transferred per scan.
                        scanProgress = progress.section(index / scanCount, (index + 1) / scanCount, label=f"Scan {index + 1}/{scanCount}") if progress is not None else None
                        if scanProgress is not None: scanProgress(0, f"Preparing DICOM source — {sourceName}")

                        backing = pglFlywheelMRIBacking(
                            client,
                            selection["acquisitionID"],
                            sourceName,
                            version=fileMetadata["version"],
                            sizeBytes=fileMetadata["size"],
                            sourceHash=fileMetadata["hash"],
                            dicom=True,
                        )
                        sourceDirectory = Path(temporary) / f"source-{index:04d}"
                        sourceDirectory.mkdir()
                        outputDirectory = publishedDirectory / f"scan-{index:04d}"
                        outputDirectory.mkdir()
                        try:
                            if not toolAvailable:
                                raise RuntimeError("dcm2niix is unavailable.")
                            scans = convertSource(backing, provenance, sourceDirectory, outputDirectory, scanProgress)
                            # the downloaded DICOMs are not needed once converted
                            shutil.rmtree(sourceDirectory, ignore_errors=True)
                        except Exception as error:
                            shutil.rmtree(sourceDirectory, ignore_errors=True)
                            pglMessages.print(
                                f"DICOM import failed for {sourceName!r} ({error}). "
                                "Checking its Flywheel acquisition for an existing NIfTI."
                            )
                            shutil.rmtree(outputDirectory)
                            outputDirectory.mkdir()
                            try:
                                scan = downloadFallback(provenance, outputDirectory, scanProgress)
                            except Exception as fallbackError:
                                shutil.rmtree(outputDirectory)
                                pglMessages.message(f"Skipping Flywheel scan {sourceName!r}: {fallbackError}")
                                if scanProgress is not None: scanProgress(1, f"Skipped — {sourceName}")
                                continue
                            pglMessages.print(f"Loaded Flywheel NIfTI {scan.name!r} for {sourceName!r}.")
                            scans = [scan]
                        mri.scans = [*mri.scans, *scans]
                        if scanProgress is not None: scanProgress(1, f"Loaded — {sourceName}")
                except BaseException:
                    shutil.rmtree(conversionAreaPath, ignore_errors=True)
                    raise

            if not mri.scans:
                shutil.rmtree(conversionAreaPath, ignore_errors=True)

            if progress is not None: progress(1, "Summarizing imported MRI scans")
            pglMessages.printHeader("DICOM conversion results", fillChar="-")
            for scan in mri.scans:
                summary = scan.getScanSummary(readHeaders=False)
                tr = summary["trSeconds"]
                trText = "unknown" if tr is None else f"{tr:.6g}s"
                pglMessages.message(
                    f"{scan.name}: dims={summary['scanDims']}, voxelDims={summary['voxelDims']}mm, "
                    f"TR={trText}, qform_code={summary['qform_code']}, "
                    f"sform_code={summary['sform_code']}"
                )

            return mri
