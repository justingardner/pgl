################################################################
#   filename: pglPlan.py
#    purpose: Run, session and experiment plans: what the launcher runs
#         by: JLG
#       date: December 24, 2026
################################################################

###########
# Import
##########
from traitlets import Bool, Enum, Instance, Int, List, Unicode
from .pglSettings import pglTraitSettings, pglTaskParameters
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

#################################################################
# pglPlan: what every plan has
#################################################################
class pglPlan(pglTraitSettings):
    """
    The parent of pglRunPlan, pglSessionPlan and pglExperimentPlan: plans of
    what the launcher runs, saved in the database (pglDatabase.savePlan).

    A run plan says how to start one run: the task, its parameters and the
    settings to use. A session plan lists run plans, in order, and an
    experiment plan lists session plans. Plans are shared: one run plan can
    be in several session plans, so editing it changes it in each of them
    (clone() makes a copy to change on its own). A session plan lists the run
    plans its runs are chosen from, and the order of its runs (which run plan
    each run uses). Unlike sessions, plans can
    be edited after they are saved. Every plan has a name, unique across all
    the plans in the database.

    Example:
        runPlan = pglRunPlan(name="bars left", taskName="pglBarTask", settingsName="jinro")
        runPlan.savePlan()
        sessionPlan = pglSessionPlan(name="retinotopy", nRuns=2, runPlans=["bars left"], runOrder=["bars left", "bars left"])
        sessionPlan.savePlan()
    """
    # the kind of plan ("run", "session" or "experiment"), the trait listing the plans it holds, and their kind;
    # and the trait giving their order, if it is not memberTrait's (a session plan's runOrder, one per run)
    kind = None
    memberTrait = None
    memberKind = None
    orderTrait = None
    # the plan's ID in the database, set when it is saved or loaded (None until then). Not a trait: it is not
    # part of what the plan says (or of its JSON), and is not shown in its dialog
    planID = None

    name = Unicode("", help="Name of the plan: unique across all the plans in the database (run, session and experiment plans)")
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
        if not name or "\x00" in name: raise ValueError(f"A {self.kind} plan needs a name (unique across all plans).")
        self.name = name
        return name

    # =====================================================================
    def getMembers(self):
        """The names of the plans this plan holds (a session plan's run plans, an experiment plan's session plans, in order); [] for a run plan."""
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
    def loadPlan(cls, selector=None, *, settings=None, settingsName=None):
        """
        Load a plan of this kind from the database, by name or ID, or chosen
        from a list (selector None). See pglDatabase.loadPlan.

        Example:
            sessionPlan = pglSessionPlan.loadPlan("retinotopy")
        """
        from .pglDatabase import pglDatabase
        return pglDatabase.loadPlan(selector, kind=cls.kind, settings=settings, settingsName=settingsName)

    # =====================================================================
    def loadMembers(self, *, settings=None, settingsName=None):
        """The plans this plan holds, loaded from the database, in order (None for one that could not be loaded)."""
        from .pglDatabase import pglDatabase
        return [pglDatabase.loadPlan(name, kind=self.memberKind, settings=settings, settingsName=settingsName) for name in self.getMembers()]

    # =====================================================================
    def clone(self, name):
        """
        A copy of the plan under a new name, not yet saved: saving it makes a
        new plan, so it can be changed without changing the plans that hold
        this one.
        """
        copy = type(self).fromJSON(self.toJSON())
        copy.name = name
        copy.planID = None
        if self.memberTrait: setattr(copy, self.memberTrait, self.getMembers())
        if self.orderTrait: setattr(copy, self.orderTrait, self.getOrder())
        return copy

    # =====================================================================
    def _keepIdentity(self, edited):
        """edited (a copy returned by a dialog) as this plan: its database ID, members and where it was loaded from."""
        edited.planID = self.planID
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

    Example:
        plan = pglRunPlan(name="bars left", taskName="pglBarTask", settingsName="jinro")
        plan = plan.edit()
    """
    kind = "run"

    color = Enum(list(PLAN_COLORS), default_value="slate", itemColors=PLAN_COLORS, help="The color the run plan is shown in (e.g. its box in the database viewer)")
    taskName = Unicode("", help="The task to run: the name of its class, e.g. pglBarTask (see pglTask.getSubclasses)")
    settingsName = Unicode("", help="The pgl settings the run uses (display, eye tracker, devices and keys). Settings are saved on each computer: on one without these, running the plan asks for others")
    taskParameters = Instance(pglTaskParameters, allow_none=True, visible=False, help="The arguments the task is created with (Task parameters); None for the task's defaults")

    # =====================================================================
    def getTaskClass(self):
        """The task's class (a pglTask subclass), or None if this computer does not have it."""
        from .pglExperiment import pglTask
        return pglTask.getSubclasses().get(self.taskName)

    # =====================================================================
    def getTaskParameters(self):
        """
        The arguments the task is created with: taskParameters, or the task's
        defaults if they are not set (or are for another task). None if this
        computer does not have the task.
        """
        taskClass = self.getTaskClass()
        if taskClass is None: return None
        if self.taskParameters is not None and self.taskParameters.taskName == self.taskName: return self.taskParameters
        return pglTaskParameters(taskClass)

    # =====================================================================
    def resolveSettingsName(self):
        """
        The settings to run the plan with on this computer: settingsName if it
        has them; otherwise a dialog says so and offers the settings it has
        (OK runs with the one chosen, Cancel does not run).

        Returns:
            str: the name of the settings to use, or None (cancelled, or no saved settings)
        """
        from .pglSettings import pglSettingsManager
        from .pglDialog import pglDialogs
        names = [settings.name for settings in pglSettingsManager.getSettings(returnSettingsList=True) or []]
        if self.settingsName in names: return self.settingsName
        missing = f"Run plan {self.name!r} uses the settings {self.settingsName!r}, which are not on this computer." if self.settingsName else f"Run plan {self.name!r} does not say which settings to use."
        if not names:
            pglMessages.warning(f"{missing} There are no saved settings here either: make some with pgl.settings(), then run the plan again.")
            return None
        pglMessages.warning(f"{missing} Choose the settings to run it with instead.", level=1)
        chosen = pglDialogs.chooseItem(names, title=f"{missing} Choose settings to use instead, or Cancel")
        return None if chosen is None else names[chosen]

    # =====================================================================
    def edit(self):
        """
        Edit the plan in a dialog: its name, description, task (from the
        tasks on this computer), the task's parameters (Task parameters) and
        settings (from those saved on this computer).

        Returns:
            pglRunPlan: the edited plan (as this one, so savePlan updates it), or None if cancelled
        """
        from .pglDialog import pglDialogs
        editor = pglRunPlanEditor.fromPlan(self)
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
        return self._keepIdentity(editor.toPlan())


#################################################################
# pglRunPlanEditor: the dialog for editing a run plan
#################################################################
class pglRunPlanEditor(pglTraitSettings):
    """
    The dialog pglRunPlan.edit shows: the task and settings as dropdowns (the
    chosen one first, as in pgl.launcher()), and a Task parameters button.
    """
    name = Unicode("", help="Name of the plan: unique across all the plans in the database (run, session and experiment plans)")
    description = Unicode("", help="What the plan is for")
    color = Enum(list(PLAN_COLORS), default_value="slate", itemColors=PLAN_COLORS, help="The color the run plan is shown in (e.g. its box in the database viewer)")
    task = List(Unicode(), default_value=[], fullWidth=True, displayFormat="Task: {}", itemLabelsFunction="getTaskLabels", traitDisplayName="Task", help="The task to run: the tasks on this computer (the chosen one first)")
    editTaskParameters = Bool(False, isButton=True, traitDisplayName="Task parameters", help="Set the arguments the task is created with (its __init__ parameters), starting from their defaults")
    settingsName = List(Unicode(), default_value=[], fullWidth=True, displayFormat="Settings: {}", itemLabelsFunction="getSettingsLabels", traitDisplayName="Settings to use", help="The pgl settings the run uses: those saved on this computer (the chosen one first)")
    parameters = Instance(pglTaskParameters, allow_none=True, visible=False, help="The task parameters set so far")

    # =====================================================================
    @property
    def dialogTitle(self):
        return "Run plan" + (f": {self.name}" if self.name else "")

    # =====================================================================
    @classmethod
    def fromPlan(cls, plan):
        """The dialog's settings for plan, with this computer's tasks and settings to choose from."""
        from .pglExperiment import pglTask
        from .pglSettings import pglSettingsManager
        tasks = pglTask.getSubclasses()
        taskNames = sorted(tasks, key=lambda name: tasks[name].getTaskName().casefold())
        settingsNames = [settings.name for settings in pglSettingsManager.getSettings(returnSettingsList=True) or []]
        editor = cls()
        editor.name, editor.description, editor.color = plan.name, plan.description, plan.color
        editor.task = ([plan.taskName] if plan.taskName else []) + [name for name in taskNames if name != plan.taskName]
        editor.settingsName = ([plan.settingsName] if plan.settingsName else []) + [name for name in settingsNames if name != plan.settingsName]
        editor.parameters = plan.taskParameters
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
    def toPlan(self):
        """The run plan the dialog describes (the parameters only if they are the chosen task's)."""
        taskName = self.task[0] if self.task else ""
        parameters = self.parameters if self.parameters is not None and self.parameters.taskName == taskName else None
        return pglRunPlan(name=self.name, description=self.description, color=self.color, taskName=taskName, settingsName=self.settingsName[0] if self.settingsName else "", taskParameters=parameters)

    # =====================================================================
    def getTaskLabels(self, traitName, taskNames):
        """Readable names of the task choices (as in pgl.launcher()); a task this computer does not have says so."""
        from .pglExperiment import pglTask
        tasks = pglTask.getSubclasses()
        labels = [tasks[name].getTaskName() if name in tasks else f"{name} (not on this computer)" for name in taskNames]
        return [f"{label} ({name})" if labels.count(label) > 1 and label != name else label for name, label in zip(taskNames, labels)]

    # =====================================================================
    def getSettingsLabels(self, traitName, settingsNames):
        """The settings choices; settings this computer does not have say so."""
        from .pglSettings import pglSettingsManager
        names = {settings.name for settings in pglSettingsManager.getSettings(returnSettingsList=True) or []}
        return [name if name in names else f"{name} (not on this computer)" for name in settingsNames]


#################################################################
# pglSessionPlan: the run plans of a session
#################################################################
class pglSessionPlan(pglPlan):
    """
    The runs of a session: how many (nRuns), the run plans they are chosen
    from (runPlans, by name, each listed once, in no particular order), and the run order
    (runOrder: the run plan of each run, "" for one not chosen yet). A run plan
    can be used for several runs.

    Example:
        plan = pglSessionPlan(name="retinotopy", nRuns=3, runPlans=["bars left", "wedges"], runOrder=["bars left", "wedges", "bars left"])
        plan.savePlan()
    """
    kind = "session"
    memberTrait = "runPlans"
    memberKind = "run"
    orderTrait = "runOrder"

    color = Enum(list(PLAN_COLORS), default_value="blue", itemColors=PLAN_COLORS, help="The color the session plan is shown in (e.g. its box in the database viewer)")
    nRuns = Int(1, min=1, help="The number of runs in the session")
    runPlans = List(Unicode(), visible=False, help="The names of the run plans the session's runs are chosen from, each listed once (in no particular order; runOrder says which each run uses)")
    runOrder = List(Unicode(), visible=False, help="The run plan of each run, in order: one of runPlans, or \"\" for a run not chosen yet (nRuns of them)")

    # =====================================================================
    def getRunOrder(self):
        """The run plan of each run, nRuns of them ("" for a run not chosen yet): runOrder, with empty runs added or the extra ones left off."""
        return (list(self.runOrder) + [""] * self.nRuns)[:self.nRuns]

    # =====================================================================
    def getOrder(self):
        return self.getRunOrder()


#################################################################
# pglExperimentPlan: the session plans of an experiment
#################################################################
class pglExperimentPlan(pglPlan):
    """
    The sessions a subject runs in an experiment: session plans (by name), in order.

    Example:
        plan = pglExperimentPlan(name="vwfa", sessionPlans=["localizers", "retinotopy"])
        plan.savePlan()
    """
    kind = "experiment"
    memberTrait = "sessionPlans"
    memberKind = "session"

    sessionPlans = List(Unicode(), visible=False, help="The names of the experiment's session plans, in order")
