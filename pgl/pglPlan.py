################################################################
#   filename: pglPlan.py
#    purpose: Run, session and study plans: what the launcher runs
#         by: JLG
#       date: December 24, 2026
################################################################

###########
# Import
##########
import math
from traitlets import Bool, Dict, Enum, Float, Instance, Int, List, Unicode
from .pglSettings import pglTraitSettings, pglTaskParameters, pglItem
from .pglMessages import pglMessages


#################################################################
#################################################################
# Plans
#################################################################
#################################################################

# the colors a session or run plan can be shown in (e.g. its box in the database viewer), in the
# order the dropdown lists them: warm (red, orange, yellow), cool (green, teal, blue), then purple,
# pink, brown and slate. Each reads well on a dark background, and is distinct from its neighbors
PLAN_COLORS = {
    "red": "#e5534b",
    "orange": "#f0883e",
    "yellow": "#e3b341",
    "green": "#57ab5a",
    "teal": "#39b5a8",
    "blue": "#539bf5",
    "indigo": "#7d83f0",
    "purple": "#b083f0",
    "pink": "#e275ad",
    "brown": "#b08463",
    "slate": "#8b97a8",
}

# =====================================================================
def _settingsNames():
    """The names of the pgl settings saved on this computer, for the plans' Settings to use dropdowns."""
    from .pglSettings import pglSettingsManager
    return [settings.name for settings in pglSettingsManager.getSettings(returnSettingsList=True) or []]


# the task classes loaded from run plans' private versions of their task code (_loadPrivateTask), by
# the SHA-256 of their task's name and code: (class or None, why it could not be loaded, warned yet)
_privateTasks = {}


# =====================================================================
def _loadPrivateTask(taskName, source):
    """
    The task class taskName defined by source (a run plan's private version of its task code), loaded as a
    module of its own (from a file named for its SHA-256, so inspect and source capture work as for any
    module), in the package of the task's own version so its relative imports work. Its module is marked
    _pglPrivateTaskModule, so pglTask.getSubclasses does not list it in place of the task's own class.
    Returns the _privateTasks entry: [class or None, why not, warned yet].
    """
    import hashlib
    import importlib.util
    import sys
    import tempfile
    from pathlib import Path
    from .pglExperiment import pglTask
    key = hashlib.sha256(f"{taskName}\0{source}".encode("utf-8")).hexdigest()
    if key in _privateTasks: return _privateTasks[key]
    # (a module that loads itself while loading finds this)
    entry = _privateTasks[key] = [None, "its code loads the plan's task while it loads.", False]
    own = pglTask.getSubclasses().get(taskName)
    package = own.__module__.rpartition(".")[0] if own is not None else "pgl"
    moduleName = (f"{package}." if package else "") + f"_pglRunPlanTask_{key[:16]}"
    try:
        path = Path(tempfile.gettempdir()) / "pglRunPlanTasks" / key[:16] / f"{taskName or 'task'}.py"
        if not path.is_file() or path.read_text(encoding="utf-8") != source:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(moduleName, path)
        module = importlib.util.module_from_spec(spec)
        module._pglPrivateTaskModule = True
        sys.modules[moduleName] = module
        spec.loader.exec_module(module)
    except Exception as error:
        sys.modules.pop(moduleName, None)
        entry[1] = pglMessages.formatError(error)
        return entry
    taskClass = module.__dict__.get(taskName)
    if not (isinstance(taskClass, type) and issubclass(taskClass, pglTask)):
        entry[1] = f"it defines no task class named {taskName}."
        return entry
    # what a run of it saves: the private version, said to be one
    snapshot = taskClass.__dict__.get("_taskClassSourceSnapshot") or {}
    if snapshot.get("metadata") is not None: snapshot["metadata"]["sourceScope"] = "runPlan"
    entry[0] = taskClass
    return entry


#################################################################
# pglPlan: what every plan has
#################################################################
class pglPlan(pglTraitSettings):
    """
    The parent of pglRunPlan, pglSessionPlan and pglStudyPlan: plans of
    what the launcher runs, saved in the database (pglDatabase.savePlan).

    A run plan says how to start one run: the task, its parameters and the
    settings to use (a block random run plan, pglBlockRandomRunPlan, lists
    run plans for a scheduler to choose among instead). A session plan lists
    the run plans its runs are chosen from, and the order of its runs (which
    run plan each run uses); a study plan lists session plans, in
    order.

    Session and run plans live in a study plan (studyPlan, its
    name): each is made in one and stays in it, and its name is unique within
    it (across its session and run plans), so other study plans can use
    the same names. Study plans' names are unique among study
    plans. Within a study plan, plans are shared: one run plan can be in
    several of its session plans, so editing it changes it in each of them
    (clone() makes a copy to change on its own). Plans of another study
    plan are copied in to use them (pglStudyPlan.importPlans), and the
    copies are independent of the originals. Unlike sessions, plans can be
    edited after they are saved.

    Example:
        studyPlan = pglStudyPlan(name="vwfa")
        studyPlan.savePlan()
        runPlan = pglRunPlan(name="bars left", studyPlan="vwfa", taskName="pglBarTask", settingsName="jinro")
        runPlan.savePlan()
        sessionPlan = pglSessionPlan(name="retinotopy", studyPlan="vwfa", nRunsPerSession=2, runPlans=["bars left"], runOrder=["bars left", "bars left"])
        sessionPlan.savePlan()
        studyPlan.sessionPlans = ["retinotopy"]
        studyPlan.savePlan()
    """
    # the kind of plan ("run", "session" or "study"), the trait listing the plans it holds, and their kind;
    # and the trait giving their order, if it is not memberTrait's (a session plan's runOrder, one per run)
    kind = None
    memberTrait = None
    memberKind = None
    orderTrait = None
    # the plan's ID in the database, set when it is saved or loaded (None until then). Not a trait: it is not
    # part of what the plan says (or of its JSON), and is not shown in its dialog. Likewise its UUID, which stays the
    # same whatever it is renamed to (a study refers to its study plan by it)
    planID = None
    planUUID = None

    name = Unicode("", help="Name of the plan: unique within its study plan (a session or run plan), or among study plans")
    description = Unicode("", help="What the plan is for")

    # =====================================================================
    @property
    def dialogTitle(self):
        """Window title of the dialog"""
        return f"{self.kind.capitalize()} plan" + (f": {self.name}" if self.name else "")

    # =====================================================================
    def validateName(self):
        """The plan's name without surrounding spaces; raises ValueError if it is blank."""
        name = (self.name or "").strip()
        if not name or "\x00" in name: raise ValueError(f"A {self.kind} plan needs a name.")
        self.name = name
        return name

    # =====================================================================
    @staticmethod
    def formatEstimate(estimate):
        """
        An estimated length (getEstimatedDuration) as text: e.g. "5 mins 24s";
        "about 6 mins (5 mins to 8 mins)" when it varies (a block random run
        plan's run plans take different times); "..., not counting 1 run of
        unknown length" for a session plan's runs that could not be
        estimated; "unknown" when none of it could.
        """
        from .pglTimestamp import pglTimestamp
        if not estimate or estimate.get("seconds") is None: return "unknown"
        # =====================================================================
        def text(seconds): return pglTimestamp.formatDuration(round(seconds))
        shown = text(estimate["seconds"])
        if round(estimate["shortest"]) != round(estimate["longest"]): shown = f"about {shown} ({text(estimate['shortest'])} to {text(estimate['longest'])})"
        unknown = estimate.get("unknownRuns") or 0
        return shown + (f", not counting {unknown} run{'s' if unknown != 1 else ''} of unknown length" if unknown else "")

    # =====================================================================
    @staticmethod
    def _estimate(seconds=None, shortest=None, longest=None, *, problem="", **more):
        """An estimated length (see getEstimatedDuration): seconds expected, the shortest and longest (seconds unless given), and what
        could not be estimated (problem)."""
        return dict(seconds=seconds, shortest=seconds if shortest is None else shortest, longest=seconds if longest is None else longest, problem=problem, **more)

    # =====================================================================
    def getMembers(self):
        """The names of the plans this plan holds (a session plan's run plans, a study plan's session plans, in order); [] for a run plan."""
        return list(getattr(self, self.memberTrait)) if self.memberTrait else []

    # =====================================================================
    def getOrder(self):
        """The order of the plans this plan holds, if it is kept apart from them (a session plan's run order, see pglSessionPlan.getRunOrder); None otherwise."""
        return None

    # =====================================================================
    def savePlan(self, *, settings=None, settingsName=None):
        """
        Save the plan in the database (see pglDatabase.savePlan): a new plan,
        or the one it was loaded from.

        Returns:
            int: its ID, or None if it was not saved (with a warning)
        """
        from .pglDatabase import pglDatabase
        return pglDatabase.savePlan(self, settings=settings, settingsName=settingsName)

    # =====================================================================
    @classmethod
    def loadPlan(cls, selector=None, *, studyPlan=None, settings=None, settingsName=None):
        """
        Load a plan of this kind from the database, by ID or name (a session
        or run plan's name in its study plan, studyPlan), or chosen
        from a list (selector None). See pglDatabase.loadPlan.

        Example:
            sessionPlan = pglSessionPlan.loadPlan("retinotopy", studyPlan="vwfa")
        """
        from .pglDatabase import pglDatabase
        return pglDatabase.loadPlan(selector, kind=cls.kind, studyPlan=studyPlan, settings=settings, settingsName=settingsName)

    # =====================================================================
    def loadMembers(self, *, settings=None, settingsName=None):
        """The plans this plan holds, loaded from the database, in order (None for one that could not be loaded)."""
        from .pglDatabase import pglDatabase
        scope = (self.planID or self.name) if self.kind == "study" else self.studyPlan
        return [pglDatabase.loadPlan(name, kind=self.memberKind, studyPlan=scope, settings=settings, settingsName=settingsName) for name in self.getMembers()]

    # =====================================================================
    def clone(self, name):
        """
        A copy of the plan under a new name, not yet saved: saving it makes a
        new plan (in the same study plan), so it can be changed without
        changing the plans that hold this one.
        """
        copy = type(self).fromJSON(self.toJSON())
        copy.name = name
        copy.planID, copy.planUUID = None, None
        if self.memberTrait: setattr(copy, self.memberTrait, self.getMembers())
        if self.orderTrait: setattr(copy, self.orderTrait, self.getOrder())
        return copy

    # =====================================================================
    def _keepIdentity(self, edited):
        """edited (a copy returned by a dialog) as this plan: its database ID, study plan, members and where it was loaded from."""
        edited.planID, edited.planUUID = self.planID, self.planUUID
        if self.kind != "study": edited.studyPlan = self.studyPlan
        if self.memberTrait: setattr(edited, self.memberTrait, self.getMembers())
        if self.orderTrait: setattr(edited, self.orderTrait, list(getattr(self, self.orderTrait)))
        if hasattr(self, "_catalogReference"): edited._catalogReference = self._catalogReference
        return edited

    # =====================================================================
    def edit(self):
        """
        Edit the plan in a dialog.

        Returns:
            pglPlan: the edited plan (as this one, so savePlan updates it), or None if cancelled
        """
        from .pglDialog import pglDialogs
        edited = pglDialogs.traitsDialog(self)
        return None if edited is None else self._keepIdentity(edited)


#################################################################
# pglRunPlan: how to start one run
#################################################################
class pglRunPlan(pglPlan):
    """
    How the launcher starts one run: the task (its class name), the
    arguments it is created with (taskParameters) and the settings it runs
    with (settingsName). Settings are saved on each computer, so a computer
    without the settings named asks for others (resolveSettingsName).

    Its match rules say which saved runs were run from it (matchesRun,
    getMatchingRuns): a run matches if one of its tasks (in any phase) is the
    plan's task, it is matched to an MRI scan if requiresMRI and to a MEG/EEG
    recording if requiresMNE, and its match code (matchCode, Python: the
    body of a function of run, scan and mne that returns True or False)
    returns True. testMatchCode tries the code on a saved run.

    Example:
        plan = pglRunPlan(name="bars left", taskName="pglBarTask", settingsName="jinro", requiresMRI=True)
        plan.matchCode = "return run.getTask().data.nTrials >= 40"
        plan.testMatchCode(92, 0)          # session 92's first run: True, False or the error
        plan = plan.edit()
    """
    kind = "run"

    studyPlan = Unicode("", visible=False, help="The name of the study plan the run plan is in (set when it is made, then kept)")
    color = Enum(list(PLAN_COLORS), default_value="slate", itemColors=PLAN_COLORS, help="The color the run plan is shown in (e.g. its box in the database viewer)")
    taskName = Unicode("", help="The task to run: the name of its class, e.g. pglBarTask (see pglTask.getSubclasses)")
    settingsName = Unicode("", choicesFunction="getSettingsChoices", traitDisplayName="Settings to use", help="The pgl settings the run uses (display, eye tracker, devices and keys): \"\" (Use session settings) for its session plan's. Settings are saved on each computer: on one without these, running the plan asks for others")
    taskParameters = Instance(pglTaskParameters, allow_none=True, visible=False, help="The arguments the task is created with (Task parameters); None for the task's defaults")
    taskSource = Unicode("", visible=False, help="The plan's private version of its task's code (the whole module), which it runs instead of the task's own version (in the PGL repo or its file); \"\" to run the task's own (setTaskSourceVersion)")
    # match rules: which saved runs were run from it (matchesRun)
    requiresMRI = Bool(False, traitDisplayName="Requires an MRI scan", help="A run matches only if it is matched to one of its session's MRI scans (session.getScanRunMatches), so the match code always gets its scan")
    requiresMNE = Bool(False, traitDisplayName="Requires an MNE recording", help="A run matches only if it has a MEG/EEG recording, so the match code always gets it (not yet paired run by run: for now, its session's MEG/EEG data, session.mne)")
    matchCode = Unicode("", visible=False, help="Python code saying whether a saved run matches the plan, once its task (and the scan or recording asked for) does: the body of a function of run (a pglRun), scan (its pglMRIScan, if requiresMRI, else None) and mne (its pglMNE, if requiresMNE, else None) that returns True or False, with numpy imported as np. Empty: every such run matches")

    # names the match code has, in the order they are passed to it
    MATCH_INPUTS = ("run", "scan", "mne")
    # what match code can check (getMatchHints, and the database viewer's Match code help): (input, what it is, its expression); {task} is the plan's task
    MATCH_HINTS = (
        ("run", "Its tasks (the names it saved them under)", "run.getTaskNames()"),
        ("run", "Whether it ran a task", "run.hasTask(\"{task}\")"),
        ("run", "Trials of its main task (the one with the most)", "run.getTask().data.nTrials"),
        ("run", "Trials its main task was set to run", "run.getTask().settings.nTrials"),
        ("run", "Its main task's own name", "run.getTask().settings.taskName"),
        ("run", "How long it ran (seconds)", "run.experimentDuration()"),
        ("run", "When it started", "run.data.startDateTime"),
        ("run", "Volume triggers it recorded", "run.data.getNumEvents(\"volumeTrigger\")"),
        ("run", "Volumes removed from its start", "run.getDiscardedVolumeCount()"),
        ("scan", "Its name (acquisition label)", "scan.name"),
        ("scan", "Dimensions (x, y, slices, volumes)", "np.array(scan.getScanSummary()[\"scanDims\"])"),
        ("scan", "Number of volumes", "scan.getScanSummary()[\"scanDims\"][3]"),
        ("scan", "Voxel size (mm)", "np.array(scan.getScanSummary()[\"voxelDims\"])"),
        ("scan", "Voxel volume (cubic mm)", "np.prod(scan.getScanSummary()[\"voxelDims\"])"),
        ("scan", "Slice width (mm, the voxel size across slices)", "scan.getScanSummary()[\"voxelDims\"][2]"),
        ("scan", "Field of view (mm)", "np.array(scan.getScanSummary()[\"fov\"])"),
        ("scan", "TR (seconds)", "scan.getScanSummary()[\"trSeconds\"]"),
        ("scan", "TE (seconds; None without a sidecar)", "scan.getSidecar().get(\"EchoTime\")"),
        ("scan", "Slice thickness as acquired (mm)", "scan.getSidecar().get(\"SliceThickness\")"),
        ("scan", "Flip angle (degrees)", "scan.getSidecar().get(\"FlipAngle\")"),
        ("scan", "Multiband factor", "scan.getSidecar().get(\"MultibandAccelerationFactor\")"),
        ("scan", "Field strength (tesla)", "scan.getFieldStrength()"),
        ("mne", "Sampling rate (Hz)", "mne.raw.info[\"sfreq\"]"),
        ("mne", "Number of channels", "len(mne.raw.ch_names)"),
        ("mne", "Duration (seconds)", "mne.raw.times[-1]"),
    )

    # =====================================================================
    def getTaskClass(self):
        """
        The task's class (a pglTask subclass): defined by the plan's private
        version of its code (taskSource) if it has one, else the task's own
        (pglTask.getSubclasses). None if this computer does not have it, or
        the private version does not load (with a warning, once).
        """
        from .pglExperiment import pglTask
        if not self.taskSource: return pglTask.getSubclasses().get(self.taskName)
        entry = _loadPrivateTask(self.taskName, self.taskSource)
        if entry[0] is None and not entry[2]:
            entry[2] = True
            pglMessages.warning(f"Run plan {self.name!r}'s private version of task {self.taskName} could not be loaded.\n\n{entry[1]}\n\nFix it in the Task code view (Edit in your code editor), or choose the task's own version there.")
        return entry[0]

    # =====================================================================
    def getTaskParameters(self):
        """
        The arguments the task is created with: taskParameters, or the task's
        defaults if they are not set (or are for another task). When the task
        on this computer takes other arguments than those saved (it gained or
        lost one since), its arguments now, with the saved values of those it
        still has. None if this computer does not have the task.
        """
        taskClass = self.getTaskClass()
        if taskClass is None: return None
        saved = self.taskParameters if self.taskParameters is not None and self.taskParameters.taskName == self.taskName else None
        current = pglTaskParameters(taskClass)
        if saved is None: return current
        if saved.fields == current.fields: return saved
        # the task's arguments changed (one added or removed, or its type or how its dialog shows it): its arguments now, keeping the
        # values saved for those it still has (as a Python value when it was typed as one and now is not, or the other way)
        import ast
        savedTypes = {field["name"]: field["type"] for field in saved.fields}
        for field in current.fields:
            name = field["name"]
            if name not in savedTypes or not saved.has_trait(name) or not current.has_trait(name): continue
            value = getattr(saved, name)
            try:
                if savedTypes[name] == "value" and field["type"] != "value":
                    try: value = ast.literal_eval(value.strip()) if value.strip() else ""
                    except (ValueError, SyntaxError): value = value.strip()
                    if field["type"] == "str" and value is None: value = ""
                elif savedTypes[name] != "value" and field["type"] == "value": value = repr(value)
                setattr(current, name, value)
            except Exception: pass  # it can't be kept as it is now: its default
        return current

    # =====================================================================
    def getMissingTaskParameters(self):
        """
        The required arguments of the plan's task (those with no default)
        that are not set in its task parameters (getTaskParameters), so the
        task can't run until Task parameters sets them. An empty list when
        all are set, or with no task or one this computer does not have.

        Example:
            missing = runPlan.getMissingTaskParameters()
            if missing: runPlan.editTaskParameters()
        """
        parameters = self.getTaskParameters()
        return parameters.getMissing() if parameters is not None else []

    # =====================================================================
    # its task's estimates (pglTask.estimateDuration), by task class, its private code and its arguments (making a task to ask can be slow)
    _estimates = {}

    # =====================================================================
    def getEstimatedDuration(self, runPlans=None, *, settings=None, settingsName=None):
        """
        How long a run of it is expected to take: its task's estimate with
        its task parameters (pglTask.estimateDuration), not counting the time
        between runs (see pglSessionPlan.getEstimatedDuration). runPlans,
        settings and settingsName are for a block random run plan (its run
        plans), and not used here.

        Returns:
            dict: seconds (None if it can't be estimated), shortest and longest (the same for a run plan; a block's
            vary) and problem (why it can't be estimated, or ""). pglPlan.formatEstimate shows it as text

        Example:
            runPlan.getEstimatedDuration()["seconds"]
            pglRunPlan.formatEstimate(runPlan.getEstimatedDuration())   # e.g. "6 mins"
        """
        try:
            return self._estimateRun()
        except Exception as error:
            pglMessages.warning(f"The length of run plan {self.name!r} could not be estimated.\n\n{pglMessages.formatError(error)}")
            return self._estimate(problem=f"it could not be estimated ({pglMessages.formatError(error)})")

    # =====================================================================
    def _estimateRun(self):
        """getEstimatedDuration for a run plan, raising when something unexpected goes wrong."""
        if not self.taskName: return self._estimate(problem="it has no task chosen")
        taskClass = self.getTaskClass()
        if taskClass is None: return self._estimate(problem=f"this computer does not have its task {self.taskName}")
        # the arguments set (a task may estimate its length without those still to set, e.g. its files)
        missing = self.getMissingTaskParameters()
        with pglMessages.collectWarnings(quiet=True): kwargs = self.getTaskParameters().getKwargs() or {}
        key = (id(taskClass), self.taskSource, repr(sorted(kwargs.items())))
        if key not in self._estimates: self._estimates[key] = taskClass.estimateDuration(**kwargs)
        seconds = self._estimates[key]
        if seconds is None and missing: return self._estimate(problem=f"its task parameters {', '.join(missing)} are not set")
        if seconds is None: return self._estimate(problem=f"its task {self.getTaskLabel()} can't estimate how long it takes")
        return self._estimate(float(seconds))

    # =====================================================================
    def editTaskParameters(self):
        """
        Edit the arguments the task is created with (getTaskParameters: those
        set, else the task's defaults) in a dialog, as Task parameters in its
        edit() dialog does, and set them in the plan (savePlan saves them).

        Required arguments not set yet (getMissingTaskParameters) are named
        in the dialog with "(required)".

        Returns:
            pglRunPlan: this plan, with its taskParameters changed; None if cancelled or this computer does not have the task

        Example:
            if runPlan.editTaskParameters() is not None: pglDatabase.savePlan(runPlan)
        """
        from .pglDialog import pglDialogs
        parameters = self.getTaskParameters()
        if parameters is None:
            pglMessages.warning(f"The parameters of run plan {self.name!r}'s task can't be edited: " + (f"this computer does not have the task {self.taskName}." if self.taskName else "it has no task chosen (Edit… chooses one)."))
            return None
        edited = pglDialogs.traitsDialog(parameters)
        if edited is None: return None
        self.taskParameters = edited
        return self

    # =====================================================================
    def getTaskSource(self):
        """
        The code of the plan's task that it runs: its private version
        (taskSource) if it has one, else the task's own version as this
        computer has it now (pglTask.getClassSource(fromFile=True): its file
        as saved). A dict with source, className, classLine, sourceFile (None
        for the private version) and sha256, and version ("private" or
        "file"). None, after a warning, with no task or one this computer
        does not have.

        Example:
            print(runPlan.getTaskSource()["source"])
        """
        import hashlib
        from .pglExperiment import pglTask
        if self.taskSource:
            return {"source": self.taskSource, "className": self.taskName, "classLine": pglTask._findClassLine(self.taskSource, self.taskName, ""), "sourceFile": None,
                    "sha256": hashlib.sha256(self.taskSource.encode("utf-8")).hexdigest(), "version": "private"}
        taskClass = self.getTaskClass()
        if taskClass is None:
            pglMessages.warning(f"Run plan {self.name!r} has no task code to show: " + (f"this computer does not have the task {self.taskName}." if self.taskName else "it has no task chosen."))
            return None
        info = taskClass.getClassSource(fromFile=True)
        return {**info, "version": "file"} if info is not None else None

    # =====================================================================
    def getTaskSourceVersion(self):
        """Which version of its task's code the plan runs: "private" (its own copy, taskSource) or "file" (the task's own, in the PGL repo or its file)."""
        return "private" if self.taskSource else "file"

    # =====================================================================
    def getTaskSourceChoices(self):
        """
        The versions of its task's code the plan can run, as (version, label):
        ("file", "PGL repo version") when the task's code is in the PGL repo,
        else ("file", "<its file> version"), then ("private", "Private
        version"): a copy kept in the plan.

        Example:
            runPlan.getTaskSourceChoices()
        """
        from pathlib import Path
        from .pglExperiment import pglTask
        import pgl as pglPackage
        own = pglTask.getSubclasses().get(self.taskName)
        snapshot = (own.__dict__.get("_taskClassSourceSnapshot") or {}) if own is not None else {}
        sourceFile = (snapshot.get("metadata") or {}).get("sourceFile")
        label = "The task's own version"
        if sourceFile:
            package = Path(pglPackage.__file__).resolve().parent
            # the repo: the folder holding the pgl package when it is a git checkout, else the package itself
            repo = package.parent if (package.parent / ".git").exists() else package
            label = "PGL repo version" if Path(sourceFile).resolve().is_relative_to(repo) else f"{Path(sourceFile).name} version"
        return [("file", label), ("private", "Private version")]

    # =====================================================================
    def setTaskSourceVersion(self, version):
        """
        Choose the version of its task's code the plan runs: "private" copies
        the task's own code into the plan (taskSource: edits to it stay in the
        plan; kept as it is if it already has one), "file" runs the task's own
        version again (its private version is dropped). savePlan saves it.

        Returns:
            pglRunPlan: this plan; None (after a warning) if the task's code can't be read to copy

        Example:
            runPlan.setTaskSourceVersion("private")
            pglDatabase.savePlan(runPlan)
        """
        if version not in ("private", "file"):
            pglMessages.warning(f"Could not choose the version of run plan {self.name!r}'s task code: {version!r} is not one.\n\nUse \"private\" or \"file\".")
            return None
        if version == "file":
            self.taskSource = ""
            return self
        if self.taskSource: return self
        info = self.getTaskSource()
        if info is None: return None
        self.taskSource = info["source"]
        return self

    # =====================================================================
    def getTaskSourcePath(self):
        """
        The file to edit the plan's task code in: the task's own file (its
        version in the PGL repo or elsewhere), or for its private version a
        copy of it in a temporary folder named for the plan (written from
        taskSource; edits saved there reach the plan only when taskSource is
        set from it, as the database viewer does when it sees them saved).
        None, after a warning, if there is none.

        Example:
            path = runPlan.getTaskSourcePath()
        """
        import tempfile
        from pathlib import Path
        info = self.getTaskSource()
        if info is None: return None
        if info["version"] == "file":
            if info["sourceFile"] and Path(info["sourceFile"]).is_file(): return Path(info["sourceFile"])
            pglMessages.warning(f"The code of task {self.taskName} has no file to edit (it was defined in {info['sourceFile'] or 'a notebook or interpreter'}).\n\nChoose Private version to keep a copy in the run plan, and edit that.")
            return None
        folder = "".join(character if character.isalnum() or character in "-_" else "_" for character in (self.planUUID or self.name or "runPlan"))
        path = Path(tempfile.gettempdir()) / "pglRunPlanSource" / folder / f"{self.taskName or 'task'}.py"
        try:
            if not path.is_file() or path.read_text(encoding="utf-8") != self.taskSource:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(self.taskSource, encoding="utf-8")
        except OSError as error:
            pglMessages.warning(f"Could not write run plan {self.name!r}'s private task code to edit.\n\n{path}: {error}")
            return None
        return path

    # =====================================================================
    def openTaskSource(self):
        """
        Open the plan's task code in the code editor chosen in the viewer
        settings (VS Code unless another is chosen), at its class: the file
        getTaskSourcePath gives (the task's own file, so edits change it, or
        a copy of the private version).

        Returns:
            Path: the file opened; None (after a warning) if it could not be

        Example:
            runPlan.openTaskSource()
        """
        from .pglDialog import pglDialogs
        path = self.getTaskSourcePath()
        if path is None: return None
        info = self.getTaskSource() or {}
        return path if pglDialogs._openInEditor(path, info.get("classLine") or 1, what=f"the code of task {self.taskName}") else None

    # =====================================================================
    def getSettingsChoices(self):
        """The Settings to use dropdown's choices: Use session settings (""), then the settings saved on this computer."""
        return [("", "Use session settings")] + [(name, name) for name in _settingsNames()]

    # =====================================================================
    def getSettingsName(self, sessionPlan=None, block=None):
        """
        The settings the plan runs with: settingsName, or (when it is "", Use
        session settings) those of block (the block random run plan it was
        chosen in, if it was), else of sessionPlan (a pglSessionPlan, the
        session plan the run is in); "" if none of them says.

        Example:
            runPlan.getSettingsName(sessionPlan)
        """
        if self.settingsName: return self.settingsName
        if block is not None and block.settingsName: return block.settingsName
        return getattr(sessionPlan, "settingsName", "") or ""

    # =====================================================================
    def resolveSettingsName(self, sessionPlan=None):
        """
        The settings to run the plan with on this computer: getSettingsName
        (its settingsName, or sessionPlan's settings for Use session settings)
        if it has them; otherwise a dialog says so and offers the settings it
        has (OK runs with the one chosen, Cancel does not run).

        Returns:
            str: the name of the settings to use, or None (cancelled, or no saved settings)
        """
        from .pglDialog import pglDialogs
        names = _settingsNames()
        settingsName = self.getSettingsName(sessionPlan)
        if settingsName in names: return settingsName
        where = f"Run plan {self.name!r}" + (f" (with the settings of session plan {sessionPlan.name!r})" if not self.settingsName and sessionPlan is not None else "")
        missing = f"{where} uses the settings {settingsName!r}, which are not on this computer." if settingsName else f"{where} does not say which settings to use."
        if not names:
            pglMessages.warning(f"{missing} There are no saved settings here either: make some with pgl.settings(), then run the plan again.")
            return None
        pglMessages.warning(f"{missing} Choose the settings to run it with instead.", level=1)
        chosen = pglDialogs.chooseItem(names, title=f"{missing} Choose settings to use instead, or Cancel")
        return None if chosen is None else names[chosen]

    # ++++++++++++++++++++++++++++++++ match rules ++++++++++++++++++++++++++++++
    # =====================================================================
    def getTaskLabel(self):
        """
        The plan's task as people read it: the task's own name, then its
        class name in parentheses, e.g. "NSD-mini (pglNSDMiniTask)" (just
        the class name when the task has no other name, or is not known
        here); "(no task chosen)" without one.

        Example:
            print(runPlan.getTaskLabel())
        """
        if not self.taskName: return "(no task chosen)"
        from .pglExperiment import pglTask
        taskClass = pglTask.getSubclasses().get(self.taskName)
        readable = taskClass.getTaskName() if taskClass is not None else ""
        return f"{readable} ({self.taskName})" if readable and readable != self.taskName else self.taskName

    # =====================================================================
    def matchesRun(self, session, runIndex):
        """
        Whether run runIndex (from 0) of session (a pglSession, or a
        sessionID to load) was run from this plan: one of its tasks is the
        plan's, it has the MRI scan and MEG/EEG recording the plan requires,
        and its match code returns True (testMatchCode tries the code alone).

        Returns:
            bool: whether it matches, or None (with a warning) if that can't be worked out (e.g. the match code fails)

        Example:
            plan.matchesRun(session, 0)
        """
        result = self._tryMatch(session, runIndex, None, checkTask=True)
        if result["error"]:
            pglMessages.warning(f"Could not tell whether run {runIndex} of session {result['sessionID']} matches run plan {self.name!r}.\n\n{result['error']}")
            return None
        return result["matched"]

    # =====================================================================
    def getMatchingRuns(self, session):
        """
        The runs of session (a pglSession, or a sessionID to load) that match
        this plan (matchesRun), by index (from 0).

        Returns:
            list of int: [] if none do, or (with a warning) if that can't be worked out

        Example:
            plan.getMatchingRuns(92)   # e.g. [0, 2]
        """
        try:
            session = self._matchSession(session)
        except Exception as error:
            pglMessages.warning(f"Could not find the runs that match run plan {self.name!r}.\n\n{pglMessages.formatError(error)}")
            return []
        matching = []
        for runIndex in range(len(session.runs or [])):
            matched = self.matchesRun(session, runIndex)
            if matched is None: return []
            if matched: matching.append(runIndex)
        return matching

    # =====================================================================
    def testMatchCode(self, session, runIndex, code=None):
        """
        Try the plan's match code on run runIndex (from 0) of session (a
        pglSession, or a sessionID to load): its match code, or code instead
        (e.g. code being written, to try before saving it), on any run with
        the scan or recording the plan requires (whatever its task, so code
        can be tried on runs it was not written for; matchesRun checks the
        task too). Runs the code with run (the pglRun), scan (the pglMRIScan it
        is matched to, if the plan requiresMRI, else None) and mne (the
        session's pglMNE, if it requiresMNE, else None): it must return True
        or False. Never raises: what went wrong is in error.

        Returns:
            dict: matched (True, False, or None if it could not tell), reason
            (why it does or doesn't match), ran (whether the code ran),
            returned (what it returned, as repr, if that was not True or
            False; else ""), output (what the code printed), error (the error
            or traceback, or "" if none), taskNote (that the run does not
            have the plan's task, so it would not match, whatever the code
            says; else ""), sessionID, runIndex

        Example:
            result = plan.testMatchCode(92, 0, code="return scan.getVolumeCount() > 100")
            print(result["matched"], result["reason"], result["error"])
        """
        return self._tryMatch(session, runIndex, code, checkTask=False)

    # =====================================================================
    def _tryMatch(self, session, runIndex, code, *, checkTask):
        """testMatchCode's result (with the run's task checked first if checkTask, as matchesRun does). Never raises."""
        result = dict(matched=None, reason="", ran=False, returned="", output="", error="", taskNote="", sessionID=getattr(session, "sessionID", session), runIndex=runIndex)
        try:
            session = self._matchSession(session)
            result["sessionID"] = session.sessionID
            self._testMatch(session, runIndex, self.matchCode if code is None else code, result, checkTask)
        except Exception as error:
            result["matched"], result["error"] = None, pglMessages.formatError(error)
        return result

    # =====================================================================
    def _matchSession(self, session):
        """session, or the session of that ID loaded from the database (the plan's). Raises if it can't be loaded."""
        from .pglSession import pglSession
        if isinstance(session, pglSession): return session
        from .pglDatabase import pglDatabase
        with pglMessages.collectWarnings() as warnings:
            loaded = pglDatabase.loadSession(int(session), settingsName=getattr(self, "_settingsName", None))
        if loaded is None: raise RuntimeError(warnings[-1] if warnings else f"Session {session} could not be loaded.")
        return loaded

    # =====================================================================
    def _matchInputs(self, session, runIndex):
        """What the match code gets for run runIndex of session: (run, scan, mne), with why a requirement is not met ("" if they all are). Raises if runIndex is not a run."""
        runs = list(session.runs or [])
        if type(runIndex) is not int or not 0 <= runIndex < len(runs):
            raise ValueError(f"Session {session.sessionID} has no run {runIndex!r}: its runs are 0 to {len(runs) - 1}." if runs else f"Session {session.sessionID} has no behavioral runs.")
        run, scan, mne, missing = runs[runIndex], None, None, ""
        # the scan only if the plan requires one, the recording likewise
        if self.requiresMRI and session.mri is not None and session.scanRunCorrespondence is not None:
            scanIndex = next((scanIndex for scanIndex, matchedRun in session.getScanRunMatches() if matchedRun == runIndex), None)
            if scanIndex is not None: scan = session.mri.scans[scanIndex]
        # not paired run by run yet: the session's MEG/EEG data
        if self.requiresMNE: mne = session.mne
        if self.requiresMRI and scan is None: missing = f"Run {runIndex} is not matched to an MRI scan, which run plan {self.name!r} requires."
        elif self.requiresMNE and mne is None: missing = f"Session {session.sessionID} has no MEG/EEG recording, which run plan {self.name!r} requires."
        return run, scan, mne, missing

    # =====================================================================
    def _testMatch(self, session, runIndex, code, result, checkTask):
        """_tryMatch's checks (the run's task only if checkTask), filling result. Raises when the code can't be run (e.g. it does not compile, or the run can't be read)."""
        run, scan, mne, missing = self._matchInputs(session, runIndex)
        if checkTask:
            if not self.taskName: raise ValueError(f"Run plan {self.name!r} has no task, so no run can match it.\n\nChoose its task (Edit…).")
            if not run.hasTask(self.taskName):
                result["matched"], result["reason"] = False, f"Run {runIndex} does not run {self.taskName} (its tasks: {run.getTaskNames() or 'none'})."
                return
        elif not self.taskName or not run.hasTask(self.taskName):
            # tried anyway (code can be tried on any run), saying it would not match
            result["taskNote"] = (f"Session {session.sessionID} run {runIndex} does not have task {self.getTaskLabel()}, so it would not match: its tasks are {run.getTaskNames() or 'none'}."
                                  if self.taskName else f"Run plan {self.name!r} has no task chosen, so no run would match it.")
        if missing:
            result["matched"], result["reason"] = False, missing
            return
        if not (code or "").strip():
            result["matched"], result["reason"] = True, "There is no match code, so every run of its task" + (" with what the plan requires" if self.requiresMRI or self.requiresMNE else "") + " matches."
            return
        function = self.compileMatchCode(code)
        import contextlib
        import io
        import traceback
        output = io.StringIO()
        result["ran"] = True
        try:
            # what the code prints is shown with its result (this swaps sys.stdout briefly, for the whole program)
            with contextlib.redirect_stdout(output):
                value = function(run, scan, mne)
        except Exception as error:
            result["output"] = output.getvalue()
            # the traceback from the code down, its lines numbered as written
            frames = traceback.extract_tb(error.__traceback__)[1:]
            result["error"] = "".join(traceback.format_list(frames)) + "".join(traceback.format_exception_only(type(error), error))
            return
        result["output"] = output.getvalue()
        if type(value).__name__ in ("bool", "bool_"):
            result["matched"] = bool(value)
            result["reason"] = f"The match code returned {bool(value)}."
        else:
            result["returned"] = repr(value)
            result["error"] = f"The match code returned {value!r}, not True or False." + ("\n\nEnd it with a return (e.g. return run.getTask().data.nTrials > 0)." if value is None else "")

    # =====================================================================
    def compileMatchCode(self, code=None):
        """
        The match code (matchCode, or code) as a function of run, scan and
        mne: its lines, as written, the body of def match(run, scan, mne),
        with numpy imported as np.
        Raises SyntaxError (with its line and column) if it does not compile.
        """
        import ast
        code = self.matchCode if code is None else code
        filename = f"<match code of run plan {self.name}>"
        # parsed as written (so errors point at its lines and columns), then made the body of match(run, scan, mne)
        module = ast.parse(code, filename)
        function = ast.parse(f"def match({', '.join(self.MATCH_INPUTS)}): pass").body[0]
        function.body = module.body or [ast.Pass()]
        module.body = [function]
        ast.fix_missing_locations(module)
        # its lines as written, for tracebacks
        import linecache
        linecache.cache[filename] = (len(code), None, [line + "\n" for line in code.splitlines()], filename)
        # numpy is there as np, for the code to use
        import numpy
        namespace = {"__builtins__": __builtins__, "__name__": "pglMatchCode", "np": numpy}
        exec(compile(module, filename, "exec"), namespace)
        return namespace["match"]

    # =====================================================================
    @classmethod
    def _hintText(cls, value):
        """A value as getMatchHints shows it: numbers plainly (6 significant digits, numpy scalars as numbers), lists of them likewise, the rest as repr."""
        if getattr(value, "ndim", None) == 0 and hasattr(value, "item"): value = value.item()
        if isinstance(value, float): return f"{value:.6g}"
        # a numpy array of numbers: array([1.38889, 1.38889, 1.4])
        if getattr(value, "ndim", None) == 1 and getattr(getattr(value, "dtype", None), "kind", "") in "iuf": return "array([" + ", ".join(cls._hintText(item) for item in value) + "])"
        if isinstance(value, (list, tuple)) and value and all(isinstance(item, (int, float)) or getattr(item, "ndim", None) == 0 for item in value):
            return "[" + ", ".join(cls._hintText(item) for item in value) + "]"
        return repr(value)

    # =====================================================================
    def getMatchHints(self, session=None, runIndex=None):
        """
        What the plan's match code can check (MATCH_HINTS): for run, and for
        scan and mne if the plan requires them (they are None otherwise). With
        session (a pglSession, or a sessionID to load) and runIndex, each
        with its value for that run (what testMatchCode would give the code).
        Never raises: a value that can't be read says why.

        Returns:
            list of dict: input ("run", "scan" or "mne"), what, expression,
            value (its repr, "" without a run, or "(error) ..." if it fails)

        Example:
            for hint in plan.getMatchHints(92, 0): print(hint["expression"], "=", hint["value"])
        """
        inputs = [name for name, used in (("run", True), ("scan", self.requiresMRI), ("mne", self.requiresMNE)) if used]
        hints = [dict(input=name, what=what, expression=expression.replace("{task}", self.taskName or "pglTask"), value="") for name, what, expression in self.MATCH_HINTS if name in inputs]
        if session is None or runIndex is None: return hints
        try:
            session = self._matchSession(session)
            run, scan, mne, missing = self._matchInputs(session, runIndex)
        except Exception as error:
            for hint in hints: hint["value"] = f"(error) {pglMessages.formatError(error)}"
            return hints
        import numpy
        values = dict(run=run, scan=scan, mne=mne)
        for hint in hints:
            if values[hint["input"]] is None:
                hint["value"] = f"(no {hint['input']}: {missing or 'none for this run'})"
                continue
            try:
                with pglMessages.collectWarnings():
                    hint["value"] = self._hintText(eval(hint["expression"], {"__builtins__": __builtins__, "np": numpy}, dict(values)))
            except Exception as error:
                hint["value"] = f"(error) {type(error).__name__}: {error}"
        return hints

    # =====================================================================
    def edit(self):
        """
        Edit the plan in a dialog: its name, description, task (from the
        tasks on this computer), the task's parameters (Task parameters) and
        settings (from those saved on this computer).

        Returns:
            pglRunPlan: the edited plan (as this one, so savePlan updates it), or None if cancelled
        """
        return self._editWith(pglRunPlanEditor.fromPlan(self))

    # =====================================================================
    def _editWith(self, editor):
        """Edit the plan in editor's dialog (a pglRunPlanEditor), with its Task parameters button; returns the plan edited (as this one), or None if cancelled."""
        from .pglDialog import pglDialogs
        while True:
            result = pglDialogs.traitsDialog(editor)
            if result is None: return None
            editor = result
            if not editor.editTaskParameters: break
            # Task parameters: edit those of the task chosen (its defaults for a new task), then back to the plan
            editor.editTaskParameters = False
            parameters = editor.parametersFor(editor.task[0] if editor.task else "")
            if parameters is None:
                pglMessages.warning(f"This computer does not have the task {editor.task[0] if editor.task else '(none)'}, so its parameters can't be edited here.", level=1)
                continue
            parameters = pglDialogs.traitsDialog(parameters)
            if parameters is not None: editor.parameters = parameters
        return self._keepIdentity(editor.toPlan(self))


#################################################################
# pglRunPlanEditor: the dialog for editing a run plan
#################################################################
class pglRunPlanEditor(pglTraitSettings):
    """
    The dialog pglRunPlan.edit shows: the task as a dropdown (the chosen one
    first, as in pgl.launcher()), a Task parameters button, and the settings
    as a dropdown (Use session settings first, then this computer's).
    """
    name = Unicode("", help="Name of the plan: unique within its study plan, across its session and run plans")
    description = Unicode("", help="What the plan is for")
    color = Enum(list(PLAN_COLORS), default_value="slate", itemColors=PLAN_COLORS, help="The color the run plan is shown in (e.g. its box in the database viewer)")
    task = List(Unicode(), default_value=[], itemLabelsFunction="getTaskLabels", traitDisplayName="Task", help="The task to run: the tasks on this computer (the chosen one first)")
    editTaskParameters = Bool(False, isButton=True, traitDisplayName="Task parameters", help="Set the arguments the task is created with (its __init__ parameters), starting from their defaults")
    settingsName = Unicode("", choicesFunction="getSettingsChoices", traitDisplayName="Settings to use", help="The pgl settings the run uses: Use session settings (its session plan's, the default), or one of those saved on this computer instead")
    requiresMRI = Bool(False, traitDisplayName="Requires an MRI scan", help="A run matches the plan only if it is matched to one of its session's MRI scans, so the match code always gets its scan")
    requiresMNE = Bool(False, traitDisplayName="Requires an MNE recording", help="A run matches the plan only if it has a MEG/EEG recording, so the match code always gets it (for now, its session's MEG/EEG data)")
    parameters = Instance(pglTaskParameters, allow_none=True, visible=False, help="The task parameters set so far")
    # edited in the database viewer's Match code panel (or set on the plan), kept as it is here
    matchCode = Unicode("", visible=False, help="The plan's match code, kept as it was")
    # chosen and edited in the database viewer's Task code view, kept as it is here (dropped if another task is chosen)
    taskSource = Unicode("", visible=False, help="The plan's private version of its task code, kept as it was")

    # =====================================================================
    @property
    def dialogTitle(self):
        return "Run plan" + (f": {self.name}" if self.name else "")

    # =====================================================================
    @classmethod
    def fromPlan(cls, plan):
        """The dialog's settings for plan, with this computer's tasks and settings to choose from."""
        from .pglExperiment import pglTask
        tasks = pglTask.getSubclasses()
        taskNames = sorted(tasks, key=lambda name: tasks[name].getTaskName().casefold())
        editor = cls()
        editor.name, editor.description, editor.color = plan.name, plan.description, plan.color
        editor.task = ([plan.taskName] if plan.taskName else []) + [name for name in taskNames if name != plan.taskName]
        editor.settingsName = plan.settingsName
        editor.parameters = plan.taskParameters
        editor.requiresMRI, editor.requiresMNE, editor.matchCode = plan.requiresMRI, plan.requiresMNE, plan.matchCode
        editor.taskSource = plan.taskSource
        return editor

    # =====================================================================
    def parametersFor(self, taskName):
        """The parameters of taskName: those set so far if they are its, else its defaults; None if this computer does not have it."""
        from .pglExperiment import pglTask
        taskClass = pglTask.getSubclasses().get(taskName)
        if taskClass is None: return None
        if self.parameters is not None and self.parameters.taskName == taskName: return self.parameters
        return pglTaskParameters(taskClass)

    # =====================================================================
    def toPlan(self, plan=None):
        """The run plan the dialog describes, edited from plan (the parameters only if they are the chosen task's; its private task code only if its task is kept)."""
        taskName = self.task[0] if self.task else ""
        parameters = self.parameters if self.parameters is not None and self.parameters.taskName == taskName else None
        taskSource = self.taskSource if plan is None or plan.taskName == taskName else ""
        return pglRunPlan(name=self.name, description=self.description, color=self.color, taskName=taskName, settingsName=self.settingsName, taskParameters=parameters,
                          requiresMRI=self.requiresMRI, requiresMNE=self.requiresMNE, matchCode=self.matchCode, taskSource=taskSource)

    # =====================================================================
    def getTaskLabels(self, traitName, taskNames):
        """Readable names of the task choices (as in pgl.launcher()); a task this computer does not have says so."""
        from .pglExperiment import pglTask
        tasks = pglTask.getSubclasses()
        labels = [tasks[name].getTaskName() if name in tasks else f"{name} (not on this computer)" for name in taskNames]
        return [f"{label} ({name})" if labels.count(label) > 1 and label != name else label for name, label in zip(taskNames, labels)]

    # =====================================================================
    def getSettingsChoices(self):
        """The Settings to use dropdown's choices, as the run plan's (pglRunPlan.getSettingsChoices)."""
        return pglRunPlan.getSettingsChoices(self)


#################################################################
# pglBlockRandomRunPlan: a block of run plans, for a scheduler to choose among
#################################################################
class pglBlockRandomRunPlan(pglRunPlan):
    """
    A block of a session's runs whose run plans are chosen at random from
    the run plans it lists (runPlans: ordinary run plans of its study
    plan, each listed once). Otherwise it is a run plan, with a task,
    parameters and settings. It has no color of its own: it is shown in its
    run plans' colors.

    Its runs are block randomized by its runner (getRunner), a
    pglParameter over its run plans: a subject's runs of it fall in blocks
    as long as its run plans, and each block runs each of them once, in an
    order drawn at random. Like a task's parameters, the runner's settings,
    state and data (with its random number generator's) are saved with
    each run it chose (pglExperiment.addBlockRunner), so the subject's next
    run of the block, in this session or a later one, continues its blocks
    (loadRunner). With a randomSeed the orders are the same every time;
    without one (None), the runner draws a seed and keeps it in its settings.

    Example:
        block = pglBlockRandomRunPlan(name="bars or wedges", studyPlan="vwfa", runPlans=["bars left", "wedges"], randomSeed=7)
        block.savePlan()
        runner = block.loadRunner("vw001", study="vwfa pilot", dataPaths=["~/data"])
        runner.get()["bars or wedges"]      # the run plan of the subject's next run of it, e.g. "wedges"
    """
    memberTrait = "runPlans"
    memberKind = "run"
    # the largest random seed its dialog takes
    MAX_RANDOM_SEED = 2**31 - 1
    # the folder of a run its runners are saved in (pglExperiment.save), each in a folder of its own name
    RUNNER_FOLDER = "blockRunners"

    color = Enum(list(PLAN_COLORS), default_value="slate", visible=False, help="Not used: a block is shown in the colors of its run plans")
    runPlans = List(Unicode(), visible=False, help="The names of the run plans the block's runs are chosen from, each listed once")
    # each run runs the task of the run plan chosen for it, so the block has none of its own
    taskName = Unicode("", visible=False, help="Not used: each run of the block runs the task of the run plan chosen for it")
    # a run matches a block when it matches one of its run plans (their rules), so it has none of its own
    requiresMRI = Bool(False, visible=False, help="Not used: a run matches a block when it matches one of its run plans")
    requiresMNE = Bool(False, visible=False, help="Not used: a run matches a block when it matches one of its run plans")
    randomSeed = Int(None, allow_none=True, min=0, max=MAX_RANDOM_SEED, noneText="Drawn for each subject", traitDisplayName="Random seed", help="The seed of the random orders its blocks run their run plans in: the same number gives every subject the same orders. None: a seed is drawn for each subject's first run of it, and saved with their runs (so their later runs continue the same orders)")

    # =====================================================================
    @property
    def dialogTitle(self):
        return "Block random run plan" + (f": {self.name}" if self.name else "")

    # ++++++++++++++++++++++++++++++ block randomization ++++++++++++++++++++++++++++
    # =====================================================================
    def getRunnerName(self):
        """The name of its runner (getRunner): its own name, with / (which can't be in a folder's name) as -. Its runner's folder in a run is named so."""
        return (self.name or "block").replace("/", "-").replace("\\", "-")

    # =====================================================================
    def getRunner(self, study=""):
        """
        A new runner for the block: a pglParameter named for it (getRunnerName)
        over its run plans (by name), block randomized: each block of runs runs
        every one of them once, in an order drawn at random, from randomSeed
        (None: the runner draws one, and keeps it in its settings). study (its
        name) says whose runner it is (in its description), so each study's
        runs continue their own blocks.

        Example:
            runner = block.getRunner("vwfa pilot")
            runner.get()[block.getRunnerName()]   # the run plan of its first run
        """
        from .pglParameter import pglParameter
        runner = pglParameter(self.getRunnerName(), self.getMembers(), description=self._runnerDescription(study), randomSeed=self.randomSeed)
        # (its blocks are of runs, not trials: not announced as trial blocks are)
        runner.setVerbose(False)
        return runner

    # =====================================================================
    def _runnerDescription(self, study):
        """Its runner's description, which says whose it is: the block, its study plan and the study."""
        return f"Block random run plan {self.name!r} of study plan {self.studyPlan!r}" + (f", in study {study!r}" if study else "")

    # =====================================================================
    def loadRunner(self, subjectID, study="", dataPaths=()):
        """
        The block's runner as subject subjectID's latest run of it left it,
        so their next run continues its blocks: from the newest of their runs
        saved under dataPaths (dataPath/experiment/subjectID/session/run, not
        the aborted ones in trash) holding its runner (in RUNNER_FOLDER, saved
        by pglExperiment.addBlockRunner), of this study and with the same run
        plans. A new one (getRunner) if there is none.

        Example:
            runner = block.loadRunner("vw001", study="vwfa pilot", dataPaths=["~/data"])
        """
        import glob
        from pathlib import Path
        from .pglParameter import pglParameter
        name, description, members = self.getRunnerName(), self._runnerDescription(study), sorted(self.getMembers())
        found = []
        for dataPath in dict.fromkeys(str(path) for path in dataPaths if path):
            root = Path(dataPath).expanduser()
            if not subjectID or not root.is_dir(): continue
            # dataPath/experiment/subjectID/session/run/blockRunners/<its name>: a run in trash is one folder deeper, so not among them
            pattern = str(root / "*" / glob.escape(subjectID) / "*" / "*" / self.RUNNER_FOLDER / glob.escape(name) / "state.json")
            for state in glob.glob(pattern):
                try: found.append((Path(state).stat().st_mtime, Path(state).parent))
                except OSError: pass
        for _, folder in sorted(found, reverse=True):
            with pglMessages.collectWarnings():
                runner = pglParameter.from_file(str(folder))
            settings = getattr(runner, "settings", None)
            if settings is None or settings.description != description or sorted(settings.validValues) != members: continue
            runner.setVerbose(False)
            return runner
        return self.getRunner(study)

    # =====================================================================
    def getEstimatedDuration(self, runPlans=None, *, settings=None, settingsName=None):
        """
        How long one of its runs is expected to take: the mean of its run
        plans' estimates (pglRunPlan.getEstimatedDuration), each run running
        one of them, with the shortest and longest. runPlans: its run plans
        by name, if already loaded (e.g. a session plan's); otherwise they
        are loaded from the database (settings, settingsName).

        Returns:
            dict: as pglRunPlan.getEstimatedDuration's, over its run plans that could be estimated (problem names the others)

        Example:
            pglPlan.formatEstimate(block.getEstimatedDuration())   # e.g. "about 6 mins (5 mins to 8 mins)"
        """
        try:
            names = self.getMembers()
            if not names: return self._estimate(problem="it has no run plans to choose among")
            runPlans = runPlans or {}
            plans = [runPlans.get(name) for name in names]
            if any(plan is None for plan in plans): plans = self.loadMembers(settings=settings, settingsName=settingsName)
            estimates = [(name, plan.getEstimatedDuration() if plan is not None else self._estimate(problem="it could not be loaded from the database")) for name, plan in zip(names, plans)]
            known = [estimate["seconds"] for _, estimate in estimates if estimate["seconds"] is not None]
            problem = "; ".join(f"run plan {name!r}: {estimate['problem']}" for name, estimate in estimates if estimate["seconds"] is None)
            if not known: return self._estimate(problem=problem)
            return self._estimate(sum(known) / len(known), min(known), max(known), problem=problem)
        except Exception as error:
            pglMessages.warning(f"The length of block random run plan {self.name!r} could not be estimated.\n\n{pglMessages.formatError(error)}")
            return self._estimate(problem=f"it could not be estimated ({pglMessages.formatError(error)})")

    # =====================================================================
    def _tryMatch(self, session, runIndex, code, *, checkTask):
        """
        As a run plan's, for a block: a run matches it when it matches one of
        its run plans (loaded from the database), by their rules (code is not
        used). reason says which, or why none.
        """
        result = dict(matched=None, reason="", ran=False, returned="", output="", error="", taskNote="", sessionID=getattr(session, "sessionID", session), runIndex=runIndex)
        try:
            session = self._matchSession(session)
            result["sessionID"] = session.sessionID
            members = self.loadMembers(settingsName=getattr(self, "_settingsName", None))
            missing = [name for name, plan in zip(self.getMembers(), members) if plan is None]
            if missing: raise RuntimeError(f"Run plan{'s' if len(missing) != 1 else ''} {', '.join(repr(name) for name in missing)} of block {self.name!r} could not be loaded.")
            reasons = []
            for plan in members:
                tried = plan._tryMatch(session, runIndex, None, checkTask=checkTask)
                if tried["error"]: raise RuntimeError(f"Run plan {plan.name!r} of the block: {tried['error']}")
                if tried["matched"]:
                    result.update(matched=True, reason=f"Run {runIndex} matches run plan {plan.name!r} of the block.", ran=tried["ran"], output=tried["output"])
                    return result
                reasons.append(f"{plan.name}: {tried['reason']}")
            result["matched"], result["reason"] = False, "It matches none of the block's run plans." + ("\n" + "\n".join(reasons) if reasons else " The block has none.")
        except Exception as error:
            result["matched"], result["error"] = None, pglMessages.formatError(error)
        return result

    # =====================================================================
    def edit(self, runPlanChoices=None):
        """
        Edit the block in a dialog: the run plans it chooses among (from
        runPlanChoices, e.g. the run plans of the session plan it is in;
        those it has now if None), and the settings every run plan has.

        Returns:
            pglBlockRandomRunPlan: the edited block (as this one, so savePlan updates it), or None if cancelled
        """
        return self._editWith(pglBlockRandomRunPlanEditor.fromPlan(self, runPlanChoices))

    # =====================================================================
    def _keepIdentity(self, edited):
        # its run plans are the dialog's (chosen there), not this plan's
        chosen = list(edited.runPlans) if isinstance(edited, pglBlockRandomRunPlan) else self.getMembers()
        edited = super()._keepIdentity(edited)
        edited.runPlans = chosen
        return edited


#################################################################
# pglBlockRandomRunPlanEditor: the dialog for editing a block random run plan
#################################################################
class pglBlockRandomRunPlanEditor(pglRunPlanEditor):
    """
    The dialog pglBlockRandomRunPlan.edit shows: a run plan's, with the run
    plans to choose among (checkboxes), and no color, task or task parameters
    (each run runs the task of the run plan chosen for it).
    """
    color = Enum(list(PLAN_COLORS), default_value="slate", visible=False, help="Not used: a block is shown in the colors of its run plans")
    task = List(Unicode(), default_value=[], visible=False, help="Not used: each run of the block runs the task of the run plan chosen for it")
    editTaskParameters = Bool(False, isButton=True, visible=False, help="Not used: each run of the block runs the task of the run plan chosen for it, with its parameters")
    runPlans = List(Instance(pglItem), default_value=[], settingsListKey="name", multiSelect=True, maxRowsVisible=8, traitDisplayName="Run plans in the block", help="The run plans the block's runs are chosen from (a scheduler chooses which each run uses)")
    requiresMRI = Bool(False, visible=False, help="Not used: a run matches a block when it matches one of its run plans")
    requiresMNE = Bool(False, visible=False, help="Not used: a run matches a block when it matches one of its run plans")
    randomSeed = Int(None, allow_none=True, min=0, max=pglBlockRandomRunPlan.MAX_RANDOM_SEED, noneText="Drawn for each subject", traitDisplayName="Random seed", help="The seed of the random orders its blocks run their run plans in: the same number gives every subject the same orders. None: a seed is drawn for each subject's first run of it, and saved with their runs (so their later runs continue the same orders)")

    # =====================================================================
    @property
    def dialogTitle(self):
        return "Block random run plan" + (f": {self.name}" if self.name else "")

    # =====================================================================
    @classmethod
    def fromPlan(cls, plan, runPlanChoices=None):
        """The dialog's settings for a block: its run plan choices (runPlanChoices, then any it has that are not among them), those it has checked, and its random seed."""
        editor = super().fromPlan(plan)
        choices = list(dict.fromkeys(list(runPlanChoices if runPlanChoices is not None else []) + list(plan.runPlans)))
        editor.runPlans = [pglItem(name=name, isSelected=name in plan.runPlans) for name in choices]
        editor.randomSeed = plan.randomSeed
        return editor

    # =====================================================================
    def toPlan(self, plan=None):
        """The block the dialog describes, edited from plan."""
        edited = super().toPlan(plan)
        return pglBlockRandomRunPlan(name=edited.name, description=edited.description, taskName=edited.taskName, settingsName=edited.settingsName,
                                     taskParameters=edited.taskParameters, runPlans=[item.name for item in self.runPlans if item.isSelected], randomSeed=self.randomSeed)


#################################################################
# pglSessionPlan: the run plans of a session
#################################################################
class pglSessionPlan(pglPlan):
    """
    The runs of a session: how many (nRunsPerSession), the run plans they are chosen
    from (runPlans, by name, each listed once, in no particular order), and the run order
    (runOrder: the run plan of each run, "" for one not chosen yet). A run plan
    can be used for several runs.

    nSessions is how many sessions of it a subject runs, as its dialog sets
    it: where it is added to its study plan (pglStudyPlan.addSessionPlan),
    and when the database viewer edits it there. The study plan keeps the
    count (pglStudyPlan.sessionCounts), so it is not saved with the session
    plan.

    Example:
        plan = pglSessionPlan(name="retinotopy", nRunsPerSession=3, runPlans=["bars left", "wedges"], runOrder=["bars left", "wedges", "bars left"])
        plan.savePlan()
    """
    kind = "session"
    memberTrait = "runPlans"
    memberKind = "run"
    orderTrait = "runOrder"

    studyPlan = Unicode("", visible=False, help="The name of the study plan the session plan is in (set when it is made, then kept)")
    color = Enum(list(PLAN_COLORS), default_value="blue", itemColors=PLAN_COLORS, help="The color the session plan is shown in (e.g. its box in the database viewer)")
    nRunsPerSession = Int(1, min=1, traitDisplayName="Runs per session", help="The number of runs in each session")
    nSessions = Int(1, min=1, max=999, traitDisplayName="Sessions", help="How many sessions of it a subject runs in its study plan (kept by the study plan: changing it here sets the sessions themselves as what sets that)")
    settingsName = Unicode("", choicesFunction="getSettingsChoices", traitDisplayName="Settings to use", help="The pgl settings its runs use (display, eye tracker, devices and keys), unless a run plan chooses others (run plans Use session settings by default). Settings are saved on each computer: on one without these, running asks for others")
    setupTime = Float(15, min=0, traitDisplayName="Setup time (min)", help="Minutes to set up before the first run (the subject, the equipment, calibrations), for the session's estimated length (getEstimatedDuration)")
    timeBetweenRuns = Float(2, min=0, traitDisplayName="Time between runs (min)", help="Minutes from the end of one run to the start of the next (e.g. starting it, a short rest), for the session's estimated length (getEstimatedDuration)")
    runPlans = List(Unicode(), visible=False, help="The names of the run plans the session's runs are chosen from, each listed once (in no particular order; runOrder says which each run uses)")
    runOrder = List(Unicode(), visible=False, help="The run plan of each run, in order: one of runPlans, or \"\" for a run not chosen yet (nRunsPerSession of them)")

    # =====================================================================
    def updateTraitsFromDict(self, data, filename=None, typeConverter=None):
        """As pglTraitSettings does, reading a session plan saved before nRuns was named nRunsPerSession (2027-01-01)."""
        if isinstance(data, dict) and "nRuns" in data:
            data = dict(data)
            legacy = data.pop("nRuns")
            data.setdefault("nRunsPerSession", legacy)
        return super().updateTraitsFromDict(data, filename=filename, typeConverter=typeConverter)

    # =====================================================================
    def getSettingsChoices(self):
        """The Settings to use dropdown's choices: none chosen (""), then the settings saved on this computer."""
        return [("", "None chosen")] + [(name, name) for name in _settingsNames()]

    # =====================================================================
    def getRunOrder(self):
        """The run plan of each run, nRunsPerSession of them ("" for a run not chosen yet): runOrder, with empty runs added or the extra ones left off."""
        return (list(self.runOrder) + [""] * self.nRunsPerSession)[:self.nRunsPerSession]

    # =====================================================================
    def getOrder(self):
        return self.getRunOrder()

    # =====================================================================
    def getEstimatedDuration(self, runPlans=None, *, settings=None, settingsName=None):
        """
        How long the session is expected to take: setupTime, then each run
        of its run order (its run plan's estimate, pglRunPlan.getEstimatedDuration;
        a block random run plan's, the mean of its run plans'), with
        timeBetweenRuns between one run and the next. runPlans: its run
        plans by name, if already loaded; otherwise they are loaded from the
        database (settings, settingsName).

        Returns:
            dict: seconds, shortest and longest (as pglRunPlan.getEstimatedDuration's), unknownRuns (how many runs
            could not be estimated: they count as nothing), problem (which), and runs (each run's estimate, in order)
            and setup and between (seconds). pglPlan.formatEstimate shows it as text

        Example:
            pglPlan.formatEstimate(sessionPlan.getEstimatedDuration())   # e.g. "1 hour 5 mins"
        """
        try:
            order = self.getRunOrder()
            if runPlans is None: runPlans = {name: plan for name, plan in zip(self.getMembers(), self.loadMembers(settings=settings, settingsName=settingsName)) if plan is not None}
            runs = []
            for name in order:
                if not name: runs.append(self._estimate(problem="no run plan chosen yet"))
                elif runPlans.get(name) is None: runs.append(self._estimate(problem=f"run plan {name!r} could not be loaded from the database"))
                else: runs.append(runPlans[name].getEstimatedDuration(runPlans=runPlans, settings=settings, settingsName=settingsName))
            setup, between = 60.0 * self.setupTime, 60.0 * self.timeBetweenRuns * max(0, len(order) - 1)
            known = [run for run in runs if run["seconds"] is not None]
            problem = "; ".join(f"run {index}: {run['problem']}" for index, run in enumerate(runs) if run["seconds"] is None)
            return self._estimate(setup + between + sum(run["seconds"] for run in known), setup + between + sum(run["shortest"] for run in known),
                                  setup + between + sum(run["longest"] for run in known), unknownRuns=len(runs) - len(known), problem=problem, runs=runs, setup=setup, between=between)
        except Exception as error:
            pglMessages.warning(f"The length of session plan {self.name!r} could not be estimated.\n\n{pglMessages.formatError(error)}")
            return self._estimate(problem=f"it could not be estimated ({pglMessages.formatError(error)})", unknownRuns=0, runs=[], setup=0.0, between=0.0)


#################################################################
# pglStudyPlan: the session plans of a study
#################################################################
class pglStudyPlan(pglPlan):
    """
    The sessions a subject runs in a study: session plans (by name), in order,
    and how many sessions of each (sessionCounts, 1 to MAX_SESSION_COUNT; 1
    for any not given). Studies (pglStudy) are run from a study plan: each
    enrolls its subjects, who run these sessions.

    How many sessions of a session plan can be asked for directly (its
    target is its sessions), or by how many runs of one of the run plans its
    run order uses (sessionTargets: {"runPlan": its name, "count": the runs
    wanted, or for a block random run plan the blocks}): then it has as many
    sessions as give that many, rounded up to whole sessions
    (sessionsForTarget). As run orders change, so do the sessions a target
    needs, so they are always worked out again (getSessionCounts), from the
    run orders as they are then; sessionCounts keeps the last worked out (or
    set) for each, which counts when its target run plan is no longer in its
    run order. setSessionTarget sets either kind; moveSessionPlan and
    removeSessionPlan keep the counts and targets with their session plans.

    Example:
        plan = pglStudyPlan(name="vwfa", sessionPlans=["localizers", "retinotopy"], sessionCounts=[1, 4])
        plan.setSessionTarget(1, 30, runPlan="wedges", runOrder=["wedges", "bars", "wedges"])   # 15 sessions
        plan.savePlan()
    """
    kind = "study"
    memberTrait = "sessionPlans"
    memberKind = "session"
    # the most sessions of one session plan (sessionCounts) a study plan can ask for, and the most runs (or blocks) of a run plan as a target
    MAX_SESSION_COUNT = 999
    MAX_TARGET_COUNT = 9999

    sessionPlans = List(Unicode(), visible=False, help="The names of the study plan's session plans, in order (session plans made in it)")
    sessionCounts = List(Int(), visible=False, help="How many sessions of each session plan a subject runs (one per sessionPlans, in the same order; 1 for any not given): as set, or as worked out from its target (sessionTargets)")
    sessionTargets = List(Dict(), visible=False, help="What sets how many sessions of each session plan a subject runs (one per sessionPlans, in the same order): {} its sessions themselves (sessionCounts, the default), or {\"runPlan\": a run plan its run order uses, \"count\": the runs of it wanted (blocks, for a block random run plan)}")

    # =====================================================================
    def getSessionCounts(self, runOrders=None, blockSizes=None, *, settings=None, settingsName=None):
        """
        How many sessions of each session plan a subject runs, one per
        sessionPlans, worked out from each target run plan still in its run
        order (see deriveSessionCounts), the others as set (sessionCounts).
        The run orders are runOrders (a run plan's name per run, one list per
        session plan; blockSizes: how many run plans each block random run
        plan chooses among, by name), or if not given, read from the database
        (a saved study plan; an unsaved one's are as set). [] (with a warning)
        if they can't be read.

        Example:
            vwfa = pglStudyPlan.loadPlan("vwfa")
            vwfa.getSessionCounts()   # e.g. [1, 15]
        """
        if runOrders is None and self.planID is not None:
            from .pglDatabase import pglDatabase
            records = pglDatabase.getPlans(studyPlan=self.planID, settings=settings, settingsName=settingsName or getattr(self, "_settingsName", None))
            if records is None: return []
            byName = {record["name"]: record for record in records}
            runOrders = [(byName[name]["order"] or []) if name in byName and byName[name]["kind"] == "session" else [] for name in self.sessionPlans]
            blockSizes = {record["name"]: len(record["members"]) for record in records if record["kind"] == "run" and record["block"]}
        return self.deriveSessionCounts(self.sessionCounts, self.sessionTargets, len(self.sessionPlans), runOrders, blockSizes)

    # =====================================================================
    def savedSessionCounts(self):
        """How many sessions of each session plan were last set or worked out (sessionCounts, 1 for any not given), one per sessionPlans: what counts when a
        session plan's target run plan is no longer in its run order. getSessionCounts works out what they are now."""
        return self.deriveSessionCounts(self.sessionCounts, None, len(self.sessionPlans))

    # =====================================================================
    def getSessionTargets(self):
        """What sets how many sessions of each session plan a subject runs, one per sessionPlans: sessionTargets ({} for its sessions themselves, for any not given)."""
        return self.alignedTargets(self.sessionTargets, len(self.sessionPlans))

    # =====================================================================
    @staticmethod
    def alignedTargets(targets, size):
        """targets (sessionTargets, or a getPlans record's), size of them: {} added for any not given or not a run plan's, the extra ones left off."""
        def usable(target):
            return isinstance(target, dict) and isinstance(target.get("runPlan"), str) and target["runPlan"] and type(target.get("count")) is int
        return [dict(target) if usable(target) else {} for target in (list(targets or []) + [{}] * size)[:size]]

    # =====================================================================
    @classmethod
    def deriveSessionCounts(cls, counts, targets, size, runOrders=None, blockSizes=None):
        """
        How many sessions of each of size session plans a subject runs:
        counts (sessionCounts, 1 for any not given), or with runOrders (one
        per session plan), for each targeting a run plan its run order still
        uses, as many as give its target's count (sessionsForTarget;
        blockSizes by name for block random run plans). The viewer and
        getSessionCounts both work them out here.
        """
        counts = [(count if type(count) is int and count >= 1 else 1) for count in (list(counts or []) + [1] * size)[:size]]
        if runOrders is None: return counts
        for position, target in enumerate(cls.alignedTargets(targets, size)):
            order = runOrders[position] if position < len(runOrders) else []
            runs = list(order or []).count(target.get("runPlan")) if target else 0
            if runs: counts[position] = cls.sessionsForTarget(target["count"], runs, (blockSizes or {}).get(target["runPlan"]))
        return counts

    # =====================================================================
    @staticmethod
    def sessionsForTarget(count, runsPerSession, blockSize=None):
        """How many sessions give at least count runs of a run plan a session runs runsPerSession times (count blocks of blockSize runs, for a block random
        run plan): rounded up to whole sessions, at least 1."""
        runs = count * (blockSize or 1)
        return max(1, math.ceil(runs / max(1, runsPerSession)))

    # =====================================================================
    @staticmethod
    def sessionSequence(counts):
        """
        The sessions a subject runs, in order, from how many of each session
        plan there are (counts, one per sessionPlans: getSessionCounts): a
        (position, repeat, nRepeats) per session, position the session plan's
        (from 0), repeat which of its sessions (from 1) of nRepeats.
        pglStudy.getPlannedSessions and the database viewer both list them here.

        Example:
            pglStudyPlan.sessionSequence([1, 2])   # [(0, 1, 1), (1, 1, 2), (1, 2, 2)]
        """
        return [(position, repeat, count) for position, count in enumerate(counts or []) for repeat in range(1, int(count) + 1)]

    # =====================================================================
    def setSessionTarget(self, position, count, *, runPlan=None, runOrder=None, blockSize=None):
        """
        Set how many sessions of the session plan at position (from 0) a
        subject runs: count sessions (runPlan None), or as many as give count
        runs of runPlan (count blocks, with blockSize the run plans it
        chooses among, for a block random run plan), which its run order
        (runOrder, a run plan's name per run) uses. Raises ValueError if that
        can't be done.
        """
        if not 0 <= position < len(self.sessionPlans): raise ValueError(f"Study plan {self.name!r} has no session plan {position + 1}.")
        if type(count) is not int or count < 1: raise ValueError(f"Give a whole number of at least 1, not {count!r}.")
        counts, targets = self.savedSessionCounts(), self.getSessionTargets()
        if runPlan is None:
            counts[position], targets[position] = count, {}
        else:
            runs = list(runOrder or []).count(runPlan)
            if not runs: raise ValueError(f"Session plan {self.sessionPlans[position]!r} has no runs of {runPlan!r}, so it can't set how many sessions there are.")
            sessions = self.sessionsForTarget(count, runs, blockSize)
            if sessions > self.MAX_SESSION_COUNT:
                wanted = f"{count} block{'s' if count != 1 else ''}" if blockSize else f"{count} run{'s' if count != 1 else ''}"
                raise ValueError(f"{wanted} of {runPlan!r} would need {sessions} sessions of {self.sessionPlans[position]!r}, more than the {self.MAX_SESSION_COUNT} a study plan can ask for.\n\nAsk for fewer.")
            counts[position], targets[position] = sessions, {"runPlan": runPlan, "count": count}
        self.sessionCounts, self.sessionTargets = counts, targets

    # =====================================================================
    def addSessionPlan(self, name, nSessions=1):
        """Add the session plan named name (or a pglSessionPlan, whose nSessions it takes) at the end, with nSessions sessions of it (the sessions themselves setting that)."""
        if isinstance(name, pglSessionPlan): name, nSessions = name.name, name.nSessions
        counts, targets = self.savedSessionCounts(), self.getSessionTargets()
        self.sessionPlans, self.sessionCounts, self.sessionTargets = list(self.sessionPlans) + [name], counts + [int(nSessions)], targets + [{}]

    # =====================================================================
    def moveSessionPlan(self, position, target):
        """Move the session plan at position to target (both from 0), with how many sessions of it there are and what sets that."""
        plans, counts, targets = list(self.sessionPlans), self.savedSessionCounts(), self.getSessionTargets()
        for values in (plans, counts, targets): values.insert(target, values.pop(position))
        self.sessionPlans, self.sessionCounts, self.sessionTargets = plans, counts, targets

    # =====================================================================
    def removeSessionPlan(self, position):
        """Take the session plan at position (from 0) out of the study plan, with how many sessions of it there are and what sets that; returns its name."""
        plans, counts, targets = list(self.sessionPlans), self.savedSessionCounts(), self.getSessionTargets()
        name = plans.pop(position)
        counts.pop(position)
        targets.pop(position)
        self.sessionPlans, self.sessionCounts, self.sessionTargets = plans, counts, targets
        return name

    # =====================================================================
    def importPlans(self, plans, *, names=None, settings=None, settingsName=None):
        """
        Copy session and run plans of another study plan into this one
        (saved), with the run plans the session plans hold: see
        pglDatabase.copyPlans. The copies are independent of the originals.
        Add them to sessionPlans (or a session plan's runPlans) to use them.

        Args:
            plans: the plans to copy: their IDs, getPlans records or loaded plans
            names (dict): planID of an original: name of its copy (for one whose name this plan already has)

        Returns:
            dict: planID of each original copied: planID of its copy; None if they were not copied (with a warning)

        Example:
            vwfa = pglStudyPlan.loadPlan("vwfa")
            vwfa.importPlans(pglDatabase.getPlans("session", studyPlan="pilot"))
        """
        from .pglDatabase import pglDatabase
        if self.planID is None:
            pglMessages.warning(f"Save study plan {self.name!r} first (savePlan), then import plans into it.")
            return None
        return pglDatabase.copyPlans(plans, self.planID, names=names, settings=settings, settingsName=settingsName)
