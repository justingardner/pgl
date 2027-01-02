################################################################
#   filename: pglSettings.py
#    purpose: Provides settings management for pgl
#         by: JLG
#       date: Feb 6, 2026
################################################################

#############
# Import
#############
from curses import wrapper
from pathlib import Path
from IPython.display import display, HTML, clear_output
from fileinput import filename
from ipywidgets.widgets import widget
from traitlets import HasTraits, Float, Int, List, Tuple, TraitError, Unicode, Dict, default, link, Bool, TraitType, Instance, Enum, observe
from datetime import datetime   
import numpy as np
from .pglSerialize import pglSerialize
from .pglDialog import pglDialogs
from .pglStorage import pglStorage
from .pglInfo import pglInfo
import re
from collections import OrderedDict
from .pglMessages import pglMessages
import uuid
import posixpath
from os.path import exists, join
from copy import deepcopy
import getpass
from traitlets import default
import ast


#######################################
# Mixin class for pgl to provide settings management
#######################################
class pglSettingsManager:
    """
    Mixin class for pgl to provide settings management.
    """
    def __init__(self):   
        pass
    
    @classmethod
    def settings(cls, settings=None, settingsName=None):
        """
        Edit pgl settings without requiring an instance.

        Args:
            settings (pglSettings, optional): settings to show first (e.g. the ones
                selected in pgl.launcher()); added to the list if they are not saved.
            settingsName (str, optional): name of saved settings to show first, if
                settings is not given. With neither, the default settings are first.
        """
        # get settings list
        settingsList = cls.getSettings(returnSettingsList=True)

        # the settings asked for first (the others follow, default first)
        if settings is not None:
            if not cls._moveToTop(settingsList, settings): settingsList.insert(0, settings)
        elif settingsName is not None:
            if not cls._moveToTop(settingsList, name=settingsName): pglMessages.warning(f"There are no saved settings named {settingsName}, so the default settings are shown first.", level=1)

        # keep original
        original = pglSettingsList(settingsList)

        # bring up dialog
        modified = pglDialogs.traitsDialog(original)

        # and save
        cls._saveModifiedSettings(modified, original)

    # ========================================================================
    @classmethod
    def displaySettings(cls, settings=None, settingsName=None):
        """
        Edit display settings without requiring an instance.

        Args:
            settings (pglSettings, optional): settings whose display is shown first
                (e.g. the ones selected in pgl.launcher())
            settingsName (str, optional): name of saved settings whose display is
                shown first, if settings is not given
        """
        # get the display infos
        displays = cls.getDisplaySettings()
        if displays is None: return

        # the display of the settings asked for first
        if settings is None and settingsName is not None: settings = cls.getSettings(settingsName=settingsName)
        if settings is not None and settings.displays: cls._moveToTop(displays, settings.displays[0])
        original = pglDisplaySettingsList(displays)

        # display the settings
        modified = pglDialogs.traitsDialog(original)

        # a Calibrate button pressed (on the display it was pressed for), cleared so it is not saved
        launch = None
        if isinstance(modified, pglDisplaySettingsList):
            for display in modified.settingsList:
                for button, launcher in (("calibrateLuminanceSpectrum", cls.luminanceCalibrationLauncher), ("calibrateTemporal", cls.temporalCalibrationLauncher)):
                    if getattr(display, button, False):
                        launch = launch or (launcher, display.name)
                        setattr(display, button, False)

        # and save
        cls._saveModifiedSettings(modified, original)

        # Calibrate buttons: that calibration launcher for the display
        if launch is not None: launch[0](displayName=launch[1])

    # ========================================================================
    @staticmethod
    def _moveToTop(items, item=None, name=None):
        """
        Move the entry of items (a list of settings) that matches item (by uuid, or
        else name) or name to the front, so that a settings list dialog shows it
        first. Returns True if one matched (items unchanged otherwise).
        """
        uuid = getattr(item, "uuid", None) if item is not None else None
        if item is not None: name = getattr(item, "name", None)
        index = next((i for i, entry in enumerate(items) if uuid and getattr(entry, "uuid", None) == uuid), None)
        if index is None: index = next((i for i, entry in enumerate(items) if name is not None and getattr(entry, "name", None) == name), None)
        if index is None: return False
        items.insert(0, items.pop(index))
        return True

    # ========================================================================
    @classmethod
    def launcher(cls, taskName=None, settingsName=None, settings=None, subjectID=None, databaseName=None, study=None, **taskParameters):
        """
        Open a dialog to run an experiment: the sessions of a study, or one
        task. At the top is the study to run, one of the studies in the
        database chosen under Database (read as the launcher opens, logging
        in to it if need be). With a study, Set subjectID (an ID of the
        study's form, e.g. s0123) finds the subject's next session
        (pglStudy.getNextPlannedSession) and lists its runs
        (pglPlannedSession.getRuns) in the run dropdown, "Run 0: its run
        plan" and so on, starting at the first; a run of a block random run
        plan lists the run plan the block chose for it. The run shown sets
        Settings to use to its run plan's settings (or, when it uses its
        session's, its session plan's: pglPlannedRun.getSettingsName), and
        Run ("Run n: its run plan") runs it, then moves on to the next run.
        Another run can be chosen in the dropdown. A subject not enrolled in
        the study can be enrolled then. With No study, choose a task and its
        parameters to run instead.

        Buttons open the other pgl dialogs (settings, display settings, eye
        tracker and LabJack settings). Each dialog runs here, in this
        process, while the launcher stays open (grayed until it closes), and
        the launcher then shows what it changed, until Close is pressed. It remembers what was chosen (the study, task, settings and
        database, in ~/.pgl/launcher.json) for the next time it opens. Tasks
        are listed by their readable taskName, and each run is saved with the
        task as its experiment, under the camelCase taskName (e.g.
        dataPath/barMappingTask/s0123/...). Under Database are a chooser of
        the database to use, Database settings and Upload to database, which
        turns green when that task (and subject, if set) has runs that are
        not yet in the database (checked in the background) and saves them
        as raw sessions.

        Args:
            taskName (str or class, optional): the task to start with, by class name
                (e.g. "pglNSDMiniTask") or the class itself; it can still be changed
                in the dialog. Giving one starts with No study (unless study is given).
                None starts with the task chosen last.
            settingsName (str, optional): name of the saved settings to start with; it
                can still be changed in the dialog. None starts with those chosen last
                (or the default settings).
            settings (pglSettings, optional): settings to start with, superseding
                settingsName. They are used as they are (they need not be saved), until
                the Settings dialog saves settings of the same name.
            subjectID (str, optional): ID of the subject to run, of the study's form
                (e.g. s0123; without a study, sNNNN: the letter s and four digits). None
                leaves it to be set with the subjectID button, which Run waits for.
            databaseName (str, optional): name of the saved database settings to use
                (for the studies and uploads) to start with; it can still be changed in
                the dialog. None starts with the one chosen last (or the default).
            study (str, optional): name of the study to start with; "" starts with No
                study. None starts with the study chosen last (No study if taskName is given).
            **taskParameters: arguments for that task's __init__, which start its
                Task parameters (e.g. experimentFilePath="~/nsdmini"). They must be
                arguments of the task and of the right type.

        Example:
            pgl.launcher()
            pgl.launcher(study="vwfa pilot", subjectID="vw001")
            pgl.launcher("pglNSDMiniTask", experimentFilePath="/Users/justin/proj/nsdmini", tr=1.51)
            pgl.launcher("pglNSDMiniTask", settingsName="7t", subjectID="s0123")
        """
        steps = cls._launcherSteps(taskName, settingsName, settings, subjectID, databaseName, study, taskParameters)
        # (arguments that can't be used end it before the launcher opens, saying why)
        try: first = next(steps)
        except StopIteration: return
        # =====================================================================
        def onButton(pressed):
            # what the launcher shows next, or None (closed) once the steps end
            try: return steps.send(pressed)
            except StopIteration: return None
        pglDialogs.liveDialog(first, onButton, width=420)
        steps.close()

    # ========================================================================
    @classmethod
    def _launcherSteps(cls, taskName, settingsName, settings, subjectID, databaseName, study, taskParameters):
        """
        launcher(), a step for each button pressed: yields the launcher to show (pglLauncher), and is sent the launcher the dialog
        shows then, with the button pressed (none as it is closed, which ends it), until it ends (closing the dialog).
        """
        from .pglExperiment import pglTask
        tasks = pglTask.getSubclasses()
        # each task's parameters as last edited, by task name
        edited = {}
        # what was chosen the last time the launcher was open: study, task, settings and database
        remembered = pglLauncher.loadChoices()
        explicitTask = taskName is not None

        # the task to start with, and its parameters
        if taskName is not None:
            if isinstance(taskName, type):
                if not issubclass(taskName, pglTask):
                    pglMessages.warning(f"{taskName.__name__} is not a pglTask, so it can't be run. Pass a subclass of pglTask or its name.")
                    return
                tasks.setdefault(taskName.__name__, taskName)
                taskName = taskName.__name__
            elif not isinstance(taskName, str) or taskName not in tasks:
                # accept a name that differs only in case
                matches = [name for name in tasks if isinstance(taskName, str) and name.lower() == taskName.lower()]
                if len(matches) != 1:
                    import difflib
                    close = difflib.get_close_matches(str(taskName), list(tasks), n=3)
                    hint = f" Did you mean {', '.join(close)}?" if close else ""
                    pglMessages.warning(f"There is no task named {taskName}.{hint} Tasks: {', '.join(tasks)}. If it is defined in a notebook, run that cell first, or pass the class itself.")
                    return
                taskName = matches[0]
            if taskParameters:
                parameters = pglTaskParameters(tasks[taskName])
                if not parameters.setValues(**taskParameters): return
                edited[taskName] = parameters
        elif taskParameters:
            pglMessages.warning(f"Task parameters ({', '.join(taskParameters)}) need a task. Pass taskName, e.g. pgl.launcher(\"pglNSDMiniTask\", ...).")
            return
        # the task chosen last, if this computer still has it
        elif remembered.get("task") in tasks: taskName = remembered["task"]
        # tasks in order of their readable names (the one asked for first)
        taskNames = ([taskName] if taskName else []) + sorted((name for name in tasks if name != taskName), key=lambda name: tasks[name].getTaskName().casefold())
        # the study to start with ("" for No study): the one asked for, else the one chosen last (unless a task was asked for)
        chosenStudy = study if study is not None else ("" if explicitTask else str(remembered.get("study") or ""))

        # the subject to run (Run waits until it is set): checked against the study's form of subject IDs once the studies are read
        if subjectID is not None and not isinstance(subjectID, str):
            pglMessages.warning(f"subjectID must be text, e.g. \"s0123\", not {subjectID!r}.")
            return
        pendingSubjectID, subjectID = subjectID or "", ""

        # the settings to start with: the name of the settings chosen, or None to follow
        # the default settings. Settings passed in are used as they are (passedSettings)
        passedSettings, chosenSettings, dropPassedIfSaved = None, None, False

        # the database to use (for the studies and uploads): the name of the database settings chosen, or None to follow the default
        from .pglDatabase import pglDatabase
        chosenDatabase = None
        if databaseName is not None:
            databaseNames = [s.name for s in pglDatabase.getSettings(returnSettingsList=True) or []]
            if databaseName not in databaseNames:
                pglMessages.warning(f"There are no database settings named {databaseName}. Database settings: {', '.join(databaseNames) or '(none)'}. Pass one of those names, or set them up with pglDatabase.settings().")
                return
            chosenDatabase = databaseName
        # (the one chosen last counts only while it is still saved: see firstDatabase)
        elif remembered.get("databaseName"): chosenDatabase = remembered["databaseName"]
        if settings is not None or settingsName is not None:
            startSettings = cls.getSettings(settingsName=settingsName, settings=settings)
            if startSettings is None:
                pglMessages.warning(f"Could not get settings {settingsName}. Saved settings: {', '.join(s.name for s in cls.getSettings(returnSettingsList=True) or [])}. Pass one of those names, or a pglSettings.")
                return
            if settings is not None: passedSettings = startSettings
            chosenSettings = startSettings.name
        elif remembered.get("settingsName"): chosenSettings = remembered["settingsName"]

        # results of the upload check, kept from one launcher to the next (cleared after Run and Upload)
        uploadChecks = {}
        # an upload running in its own window: (process, the check's key), so its button waits for it
        upload = None
        from .pglStorage import pglStorage
        taskSaveNames = {name: pglStorage.makeCamelCaseName(taskClass.getTaskName()) for name, taskClass in tasks.items()}

        # the studies of the database chosen (pglDatabase.getStudies records; None if they could not be read), read as the launcher opens and
        # again when another database is chosen, and the database they are of (False until read)
        studyRecords, studiesFrom = None, False

        # =====================================================================
        def studyRecord(name):
            """The record of the study named name, among those read, or None."""
            return next((record for record in studyRecords or [] if record["name"] == name), None) if name else None

        # the subject's session in the study (a pglPlannedSession) and its runs (pglPlannedRun), the run the launcher is at (the next to run),
        # the run chosen in its dropdown instead (None: that one), the run whose settings Settings to use was last set to, and whether the
        # session needs to be found again (another study, database or subject)
        session, runs, nextRun, chosenRun, settingsFor, findSession = None, [], 0, None, None, False

        while True:
            # saved settings (default first), reloaded each time since the Settings dialog can change them
            settingsByName = {s.name: s for s in cls.getSettings(returnSettingsList=True) or []}
            if passedSettings is not None:
                # settings passed in give way to saved settings of the same name once the Settings dialog has run
                if dropPassedIfSaved and passedSettings.name in settingsByName: passedSettings = None
                else: settingsByName[passedSettings.name] = passedSettings
            dropPassedIfSaved = False

            # saved database settings (default first), reloaded each time since Database settings can change them
            databaseNames = [s.name for s in pglDatabase.getSettings(returnSettingsList=True) or []]
            firstDatabase = chosenDatabase if chosenDatabase in databaseNames else next(iter(databaseNames), None)
            databaseNames = ([firstDatabase] if firstDatabase is not None else []) + [name for name in databaseNames if name != firstDatabase]

            # the studies of the database (as the launcher opens, or another database is chosen): the subject's session is found again in it
            if studiesFrom is False or studiesFrom != firstDatabase:
                studyRecords, studiesFrom, findSession = pglLauncher.readStudies(firstDatabase), firstDatabase, True
            record = studyRecord(chosenStudy)
            if chosenStudy and record is None:
                if studyRecords is not None: pglMessages.warning(f"There is no study {chosenStudy!r} in database {firstDatabase}, so the launcher shows No study.\n\nChoose one of its studies at the top.", level=1)
                chosenStudy, findSession = "", True

            # a subjectID passed in: of the study's form of subject IDs (or sNNNN without a study)
            if pendingSubjectID is not None:
                prefix, digits = (record["subjectIDPrefix"], record["subjectIDDigits"]) if record is not None else (None, None)
                if pendingSubjectID and not pglSubjectID.isValid(pendingSubjectID, prefix, digits):
                    pglMessages.warning(f"{pglSubjectID.formatProblem(pendingSubjectID, prefix, digits)} Pass one like that, or leave it out to set it in the dialog.")
                    return
                subjectID, pendingSubjectID, findSession = pendingSubjectID, None, True

            # with a study and a subject: the subject's next session and its runs (found again for another study, database or subject); a
            # subject not enrolled in the study (or whose ID is not of its form) is dropped, saying so
            if findSession:
                session, runs, nextRun, chosenRun, settingsFor, findSession = None, [], 0, None, None, False
                if record is not None and subjectID:
                    found = pglLauncher.loadSubjectRuns(record, subjectID, databaseName=firstDatabase)
                    if found is None: subjectID = ""
                    else: session, runs = found

            # the run shown: the one chosen in its dropdown, else the next to run (the last once all have run). A run newly shown sets
            # Settings to use to the settings it runs with (pglPlannedRun.getSettingsName), which can still be changed there
            inStudy, shown = record is not None, None
            if inStudy and runs:
                shown = chosenRun if chosenRun is not None and chosenRun < len(runs) else min(nextRun, len(runs) - 1)
                # (a block's run shown takes the block's next choice, as it would when run: e.g. one chosen out of order)
                runs = session.getRuns(nextRun=shown) or runs
                if settingsFor != shown:
                    settingsFor = shown
                    wanted = runs[shown].getSettingsName()
                    if wanted in settingsByName: chosenSettings = wanted
                    elif wanted: pglMessages.warning(f"{runs[shown].getLabel()} runs with the settings {wanted!r}, which are not on this computer.\n\nChoose the settings to run it with in Settings to use (or make them with Settings).", level=1)

            firstSettings = chosenSettings if chosenSettings in settingsByName else next(iter(settingsByName), None)
            settingsNames = ([firstSettings] if firstSettings is not None else []) + [name for name in settingsByName if name != firstSettings]

            # while an upload runs, its button says so and follows it (checkUpload); once it has ended, check again
            if upload is not None and upload[0].poll() is not None:
                Path(upload[0].marker).unlink(missing_ok=True)
                uploadChecks.clear()
                upload = None

            # a fresh launcher each time (the dialog shows its values), so no button is pressed, keeping what was chosen
            launcher = pglLauncher()
            launcher.studyNames = [entry["name"] for entry in studyRecords or []]
            launcher.study = chosenStudy
            launcher.inStudy = inStudy
            launcher.runLabels = [run.getLabel() for run in runs]
            launcher.hasRuns = bool(runs)
            launcher.runChoice = str(shown) if shown is not None else ""
            # without a study, Run waits only for the subjectID; with one, also for runs to run
            launcher.runnable = bool(runs) or not inStudy
            # (in a study, the task of the run shown, whose runs Upload to database looks for)
            runTask = runs[shown].runPlan.taskName if shown is not None and runs[shown].runPlan is not None else None
            launcher.task = [runTask] + [name for name in taskNames if name != runTask] if runTask in tasks else taskNames
            launcher.settingsName = settingsNames
            launcher.databaseName = databaseNames
            launcher.subjectID = subjectID
            # where each settings saves runs, and the folder each task's runs are saved in, for the upload check
            launcher.dataPaths = {name: getattr(s, "dataPath", "") or "" for name, s in settingsByName.items()}
            launcher.taskSaveNames = taskSaveNames
            launcher.uploadChecks = dict(uploadChecks)
            if upload is not None: launcher.uploadMarker, launcher.uploadKey = upload[0].marker, upload[1]
            choice = yield launcher
            action = choice.getPressedButton() if isinstance(choice, pglLauncher) else None
            if isinstance(choice, pglLauncher):
                # keep the checks done in the dialog
                uploadChecks.update(choice.uploadChecks)
                # (the task dropdown is hidden in a study, where it is the run's)
                if choice.task and not inStudy: taskNames = list(choice.task)
                # a settings chosen in the dialog is kept; leaving the first one keeps following the default (or the run's)
                if choice.settingsName and choice.settingsName[0] != firstSettings: chosenSettings = choice.settingsName[0]
                # likewise the database (the studies are read from it when the launcher opens again)
                if choice.databaseName and choice.databaseName[0] != firstDatabase: chosenDatabase = choice.databaseName[0]
                # another study: the subject's session in it
                if choice.study != chosenStudy: chosenStudy, findSession = choice.study, True
                # another run chosen to run
                if inStudy and choice.runChoice.isdigit() and int(choice.runChoice) != shown: chosenRun = int(choice.runChoice)
                pglLauncher.saveChoices(study=chosenStudy, task=taskNames[0] if taskNames else "", settingsName=chosenSettings or "", databaseName=chosenDatabase or "")
            if action is None: return
            selectedSettings = settingsByName.get(choice.settingsName[0] if choice.settingsName else firstSettings)
            selectedDatabase = choice.databaseName[0] if choice.databaseName else firstDatabase

            # another study, run or database chosen: the launcher shows what they change
            if action == "reopen": continue

            # the subjectID dialog (of the study's form of subject IDs): Cancel keeps the subjectID as it was. With a study, the subject's
            # next session and its runs (a subject not enrolled in it can be enrolled)
            if action == "setSubjectID":
                editor = pglSubjectID(subjectIDPrefix=record["subjectIDPrefix"], subjectIDDigits=record["subjectIDDigits"]) if inStudy else pglSubjectID()
                editor.subjectID = subjectID
                result = pglDialogs.traitsDialog(editor, width=420)
                if result is None or not pglSubjectID.isValid(result.subjectID, editor.subjectIDPrefix, editor.subjectIDDigits): continue
                if not inStudy:
                    subjectID = result.subjectID
                    continue
                found = pglLauncher.loadSubjectRuns(record, result.subjectID, databaseName=selectedDatabase, askToEnroll=True)
                if found is not None:
                    subjectID, (session, runs) = result.subjectID, found
                    nextRun, chosenRun, settingsFor = 0, None, None
                continue

            # a run of the study's session: the one chosen, with its run plan's task and parameters; once it has run through (and was
            # saved, not as aborted), the launcher moves on to the next
            if action == "run" and inStudy:
                index = int(choice.runChoice) if choice.runChoice.isdigit() and int(choice.runChoice) < len(runs) else shown
                if not subjectID: pglMessages.warning("Set the subjectID (the subjectID button) before running.")
                elif index is None: pglMessages.warning(f"There is no run to run: the session of subject {subjectID} in study {chosenStudy!r} has none.\n\nAdd runs to its session plan's run order (in the database viewer's Study plans view).")
                else:
                    # the run as it is run: a block random run takes its block runner's next choice (given back if it does not run through)
                    run = session.beginRun(index)
                    problem = run.getProblem() if run is not None else "Could not start the run (see the message above)."
                    if problem:
                        pglMessages.warning(problem)
                        session.endRun(False)
                    else:
                        runPlan = run.runPlan
                        # (the block runner's settings, state and data are saved with the run, so the next session continues it)
                        finished = cls._runLauncherTask(runPlan.getTaskClass(), runPlan.getTaskParameters(), selectedSettings, subjectID, blockRunners=[run.runner] if run.runner is not None else [])
                        session.endRun(finished)
                        # the run may need uploading
                        uploadChecks.clear()
                        # the runs again, with this one done (and the block runs still to come previewed from the runner as it now is)
                        runs = session.getRuns()
                        if finished:
                            nextRun, chosenRun = index + 1, None
                            if nextRun >= len(runs): pglMessages.print(f"That was the last run of session {session.number} of {session.nSessions} ({session.sessionPlan.name}) for subject {subjectID}.")
                continue

            # task parameters and run, for the task chosen
            if action in ("taskParameters", "run"):
                if not taskNames:
                    pglMessages.warning("No tasks were found. Define a subclass of pglTask, then open pgl.launcher() again.")
                    continue
                taskClass = tasks[taskNames[0]]
                parameters = edited.get(taskClass.__name__) or pglTaskParameters(taskClass)
                if action == "taskParameters":
                    result = pglDialogs.traitsDialog(parameters)
                    if result is not None: edited[taskClass.__name__] = result
                elif not subjectID:
                    pglMessages.warning("Set the subjectID (the subjectID button) before running.")
                else:
                    cls._runLauncherTask(taskClass, parameters, selectedSettings, subjectID)
                    # the run may need uploading
                    uploadChecks.clear()
                continue
            # database settings and upload
            if action == "databaseSettings":
                # open the settings on the database chosen in the launcher
                pglDatabase.settings(settingsName=selectedDatabase)
                uploadChecks.clear()
                continue
            if action == "uploadToDatabase":
                folder = choice.getUploadFolder()
                if folder is None: pglMessages.warning("Choose a task and settings before uploading.")
                elif selectedDatabase is None: pglMessages.warning("There are no database settings to upload with. Set them up with Database settings.")
                else:
                    # with sessions from earlier days not yet uploaded, ask which to upload (today's checked)
                    sessions, nNew, label, details = pglLauncher.findRunsToUpload(folder, subjectID or None, databaseName=selectedDatabase)
                    chosen = list(sessions)
                    if not sessions:
                        pglMessages.message(f"Nothing to upload: {details}")
                        uploadChecks.clear()
                        continue
                    if any(not entry["today"] for entry in sessions.values()):
                        chosen = pglLauncher.chooseSessionsToUpload(folder, sessions)
                        if not chosen:
                            if chosen is not None: pglMessages.message("No sessions were chosen, so nothing was uploaded.")
                            continue
                    process = pglLauncher.startUpload(folder, subjectID or None, databaseName=selectedDatabase, sessionPaths=chosen)
                    if process is not None: upload = (process, f"{folder}|{subjectID}|{selectedDatabase}")
                uploadChecks.clear()
                continue
            method = getattr(cls, action, None)
            if not callable(method):
                pglMessages.warning(f"pglLauncher button {action} has no matching pglSettingsManager method. Add a method named {action}.")
                return
            # a dialog that works on one settings (e.g. eyeTrackerSettings) gets the selected settings
            import inspect
            if "settings" in inspect.signature(method).parameters: method(settings=selectedSettings)
            else: method()
            if action == "settings": dropPassedIfSaved = True

    # ========================================================================
    @classmethod
    def _runLauncherTask(cls, taskClass, parameters, settings=None, subjectID=None, blockRunners=()):
        """
        Run an experiment with one task, created with the arguments in parameters
        (pglTaskParameters), settings (pglSettings, the default settings if None)
        and subjectID (pglExperiment's default if None), for the Run button of
        pgl.launcher(). blockRunners (pglParameter) are saved with the run
        (pglExperiment.addBlockRunner). Returns whether it ran through: it ended
        without an error and was saved, and not as an aborted run (in trash).
        """
        kwargs = parameters.getKwargs() if parameters is not None else None
        if kwargs is None: return False
        from .pglExperiment import pglExperiment
        from ._graphics import pgl
        from .pglDialog import pglLogWindow
        from .pglKeyboardMouse import pglKeyboardMouse

        # keyboard input needs the Accessibility permission (macOS): without it, a dialog explains how to give it, before anything opens
        if not pglKeyboardMouse.ensureAccessibilityPermission():
            pglMessages.message(f"{taskClass.__name__} was not run: keyboard input needs the Accessibility permission.")
            return False

        p = pgl()
        log = None
        try:
            # the experiment is named after the task, so its data is saved under the task's camelCase name (e.g. barMappingTask)
            experimentName = taskClass.getTaskName()
            e = pglExperiment(p, settings=settings, experimentName=experimentName) if subjectID is None else pglExperiment(p, settings=settings, subjectID=subjectID, experimentName=experimentName)
            # a copy of the output in its own window, away from the experiment's screen
            displays = getattr(e.settings, "displays", None) or []
            log = pglLogWindow(f"pgl run: {taskClass.__name__}", avoidScreen=displays[0].name if displays else None)
            runSettings = getattr(e, "experimentSettings", None)
            log.setInfo(task=taskClass.__name__, subjectID=getattr(runSettings, "subjectID", None), experiment=getattr(runSettings, "experimentName", None), run=getattr(runSettings, "runName", None), settings=getattr(e.settings, "name", None))
            log.start()
            e.addTask(taskClass(p, **kwargs))
            for runner in blockRunners: e.addBlockRunner(runner)
            e.initScreen()
            # initScreen explains why when it can't start (e.g. a display or device missing, eye tracker settings that don't fit the screen)
            if not e.state.openScreen:
                if log is not None: log.stop("Run not started (see the message above)")
                return False
            e.run()
            # clean up windows in case the screen did not close properly
            if e.state.runFinishedWithError: p.cleanUp()
            # each task's display() (e.g. the calibration targets and where the gaze held) in the log
            if log is not None: cls._displayTasksInLog(e, log)
            if log is not None: log.stop("Run finished with an error" if e.state.runFinishedWithError else "Run finished")
            # saved whole, and not in trash (an aborted run, pglExperiment.isAbortedRun)
            savedTo = getattr(e, "fullDataPath", None)
            return bool(not e.state.runFinishedWithError and getattr(e.data, "saveStatus", "") == "complete" and savedTo and "trash" not in Path(savedTo).parts)
        except Exception as error:
            pglMessages.warning(f"Could not run {taskClass.__name__}: {pglMessages.formatError(error)}", wrapText=False)
            p.cleanUp()
            if log is not None: log.stop(f"Could not run {taskClass.__name__}: {pglMessages.formatError(error)}")
            return False
        except BaseException:
            # e.g. interrupting the kernel: put stdout back before passing it on
            if log is not None: log.stop("Run interrupted")
            raise

    # ========================================================================
    @classmethod
    def _displayTasksInLog(cls, e, log):
        """Draw each of the run's tasks (task.display) into the log window, without opening a figure window."""
        from matplotlib.figure import Figure
        for task in getattr(e, "tasks", None) or []:
            taskName = getattr(task.settings, "taskName", type(task).__name__)
            try:
                figure = Figure(figsize=(6.5, 4.5))
                task.display(ax=figure.add_subplot())
                if not figure.axes[0].has_data(): continue
                log.figure(figure)
            except Exception as error:
                pglMessages.warning(f"Could not show the display of task {taskName} in the log: {pglMessages.formatError(error)}", level=1)

    # ========================================================================
    @classmethod
    def importSettings(cls):
        """
        Edit import settings without requiring an instance.
        """
        # get settings list
        settingsList = cls.getImportSettings(returnSettingsList=True)

        # keep original
        original = pglImportSettingsList(settingsList)

        # bring up dialog
        modified = pglDialogs.traitsDialog(original)

        # and save
        cls._saveModifiedSettings(modified, original)

    @classmethod
    def eyeTrackerSettings(cls, eyeTracker=None, settings=None, settingsName=None):
        '''
        brings up dialog of settings for eye tracker
        
        Args:
            eyetracker (string): If set, brings up settings for particularl eye tracker (e.g. eyelink, trackPixx)
            settings (pglSettings): If set, brings up eyetracker settings for the eyetracker in settings
            settingsName (string): Name of settings, if set, gets corresponding settings and brings up eyetracker settings based on that one
        '''
        eyeTrackerSettings = cls.getEyeTrackerSettings(eyeTracker=eyeTracker, settings=settings, settingsName=settingsName)
        if eyeTrackerSettings is None: 
            pglMessages.message("No eye tracker for settings")
            return
        eyeTrackerSettings = pglDialogs.traitsDialog(eyeTrackerSettings)
        if eyeTrackerSettings is not None:
            # each eye tracker's settings are saved in their own file (e.g. eyelink.json)
            eyeTrackerSettings.save(filename=join(cls.getEyeTrackersDir(), cls._eyeTrackerSettingsFile(eyeTrackerSettings)))

    # the settings class of each eye tracker with settings, by lower-case name, and the file they are saved in
    @classmethod
    def _eyeTrackerSettingsClasses(cls):
        from .pglEyelink import pglEyelinkSettings
        from .pglEyeTracker import pglTestEyeTrackerSettings
        return {'eyelink': pglEyelinkSettings, 'testeyetracker': pglTestEyeTrackerSettings}

    @classmethod
    def _eyeTrackerSettingsFile(cls, eyeTrackerSettings):
        for name, settingsClass in cls._eyeTrackerSettingsClasses().items():
            if type(eyeTrackerSettings) is settingsClass: return f"{name}.json"
        return f"{type(eyeTrackerSettings).__name__}.json"
        
    @classmethod
    def getEyeTrackerSettings(cls, eyeTracker=None, settings=None, settingsName=None):
        '''
        get settings for eye tracker
        
        Args:
            eyetracker (string): If set, brings up settings for particularl eye tracker (e.g. eyelink, trackPixx)
            settings (pglSettings): If set, brings up eyetracker settings for the eyetracker in settings
            settingsName (string): Name of settings, if set, gets corresponding settings and brings up eyetracker settings based on that one
        
        Returns:
            pglEyeTrackerSettings
        '''
        # get eye tracker 
        if eyeTracker is None:
            settings = cls.getSettings(settingsName=settingsName, settings=settings)
            if settings is not None:
                eyeTracker = settings.eyetracker[0]
        
        if eyeTracker is None:
            pglMessages.message("No eye tracker to calibrate")
            return None
        settingsClass = cls._eyeTrackerSettingsClasses().get(eyeTracker.lower())
        if settingsClass is None: return None
        # saved settings, or the defaults
        dataPath = join(cls.getEyeTrackersDir(), f"{eyeTracker.lower()}.json")
        if exists(dataPath): return settingsClass.load(filename=dataPath)
        return settingsClass()
        
    # ========================================================================
    @classmethod
    def isShiftPressed(cls):
        """Check Shift on macOS or Windows; otherwise use normal save behavior."""
        import sys

        # macOS: read the current keyboard modifier flags.
        if sys.platform == "darwin":
            try:
                import Quartz
            except (ImportError, OSError) as error:
                pglMessages.warning(
                    f"Could not load Quartz to check Shift ({error}). Saving only changed settings. "
                    "Install pyobjc-framework-Quartz in the PGL Python environment to enable Shift detection.",
                    level=1,
                )
                return False
            # Headless sessions have no keyboard state to query through WindowServer.
            if not Quartz.CGMainDisplayID(): return False
            flags = Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateHIDSystemState)
            return bool(flags & Quartz.kCGEventFlagMaskShift)

        # Windows: the high bit indicates whether Shift is currently pressed.
        if sys.platform == "win32":
            import ctypes
            return bool(ctypes.windll.user32.GetAsyncKeyState(0x10) & 0x8000)

        # Other platforms: save only new or modified settings.
        return False    
    
    @classmethod
    def getImportSettingsDir(cls):
        """
        Get the directory where import settings are stored.

        Returns:
            Path: The directory path where import settings are stored.
        """
        # get the import settings directory
        importSettingsDir = cls.getPGLSettingsDir() / "importSettings"

        # check if it exists, create if not
        importSettingsDir.mkdir(parents=True, exist_ok=True)

        return importSettingsDir

    @classmethod
    def getImportSettings(cls, settingsName=None, settings=None, returnSettingsList=False):
        """
        Get import settings.

        If settings is supplied, return it unchanged.
        Otherwise, load the named settings or return the default settings.

        Args:
            settingsName (str): Name of the saved import settings to load.
            settings (pglImportSettings): Settings instance to use instead.
            returnSettingsList (bool): If True, ignore other arguments and
                return all settings with the default first.

        Returns:
            pglImportSettings, list[pglImportSettings], or None.
        """
        if not returnSettingsList:
            # explicitly supplied settings take precedence
            if settings is not None:
                if not isinstance(settings, pglImportSettings):
                    pglMessages.warning("Import settings must be pglImportSettings")
                    return None
                return settings

            # load a particular named configuration
            if settingsName is not None:
                settingsPath = cls.getImportSettingsDir() / f"{pglStorage.makeValidFilename(settingsName)}.json"

                if not settingsPath.is_file():
                    pglMessages.warning(f"Import settings file '{settingsPath}' not found.")
                    return None

                return pglImportSettings.load(filename=settingsPath)

        # load all saved import settings
        settingsList = []
        for settingsPath in sorted(cls.getImportSettingsDir().glob("*.json")):
            loadedSettings = pglImportSettings.load(filename=settingsPath)

            if loadedSettings is None:
                pglMessages.warning(f"Could not load import settings from '{settingsPath}'")
                continue

            settingsList.append(loadedSettings)

        # if no saved settings, make a default one
        if not settingsList:
            pglMessages.message("No saved import settings found, creating default settings.")
            defaultSettings = pglImportSettings()
            defaultSettings.isDefault = True
            defaultSettings.save()
            settingsList = [defaultSettings]
        else:
            # find the default settings
            defaultSettings = next((s for s in settingsList if s.isDefault), None)

            if defaultSettings is None:
                defaultSettings = settingsList[0]
                defaultSettings.isDefault = True
                defaultSettings.save()
                pglMessages.message(f"No default import settings found, using: {defaultSettings.name}")

            # put the default first
            settingsList.insert(0, settingsList.pop(settingsList.index(defaultSettings)))

            # keep only one default
            extraDefaults = [s for s in settingsList[1:] if s.isDefault]
            if extraDefaults:
                pglMessages.warning("Multiple default import settings found, keeping only the first one")
                for otherSettings in extraDefaults:
                    otherSettings.isDefault = False
                    otherSettings.save()

        return settingsList if returnSettingsList else settingsList[0]
    
    @classmethod
    def _saveModifiedSettings(cls, modifiedSettingsList, originalSettingsList):
        """
        Save new or modified settings and move deleted settings to trash.

        Display settings rename their containing directory so calibrations
        move with them. Other settings rename their individual JSON file.
        """
        # nothing to save if the user cancelled
        if modifiedSettingsList is None: return

        # save all settings if shift is pressed
        saveAll = cls.isShiftPressed()
        if saveAll:
            pglMessages.message("Shift key pressed, saving all settings")

        # save new or modified settings
        for modifiedSettings in modifiedSettingsList.settingsList:
            # match by settings identity
            matchingOriginalSettings = next(
                (
                    originalSettings
                    for originalSettings in originalSettingsList.settingsList
                    if originalSettings == modifiedSettings
                ),
                None,
            )

            # save new settings
            if matchingOriginalSettings is None:
                pglMessages.message(f"Saving new settings {modifiedSettings.name}")
                modifiedSettings.save()
                continue

            # skip unchanged settings unless saving all
            if not saveAll and matchingOriginalSettings.equals(modifiedSettings):
                continue

            # rename the saved file or display directory if the name changed
            if modifiedSettings.name != matchingOriginalSettings.name:
                oldPath = matchingOriginalSettings.saveDir()
                newPath = modifiedSettings.saveDir()

                # display directories also contain their calibrations
                if isinstance(modifiedSettings, pglDisplaySettings):
                    oldPath = oldPath.parent
                    newPath = newPath.parent

                if oldPath != newPath:
                    try:
                        # do not overwrite an existing destination
                        if newPath.exists():
                            raise FileExistsError(f"Destination already exists: {newPath}")

                        if oldPath.exists(): oldPath.rename(newPath)
                    except OSError as e:
                        pglMessages.warning(
                            f"Could not rename {oldPath.name} to {newPath.name}: {e}. "
                            f"Keeping {matchingOriginalSettings.name}"
                        )
                        modifiedSettings.name = matchingOriginalSettings.name

            # save modified settings
            modifiedSettings.save()

        # move deleted settings to trash
        for originalSettings in originalSettingsList.settingsList:
            if not any(
                modifiedSettings == originalSettings
                for modifiedSettings in modifiedSettingsList.settingsList
            ):
                pglMessages.message(f"Deleting settings {originalSettings.name}")
                cls.moveToTrash(originalSettings.saveDir())
    
    # ========================================================================
    @classmethod
    def getDisplaySettings(cls, displayName=None):
        '''
        Get all display settings, or the matching setting when displayName is given.

        Return None if a named display is missing or the macOS display bindings cannot load.
        '''
        try:
            import Quartz
            import CoreFoundation

            try:
                from ColorSync import CGDisplayCreateUUIDFromDisplayID
            except ImportError:
                # Some builds expose it under Quartz.
                from Quartz import CGDisplayCreateUUIDFromDisplayID
        except (ImportError, OSError) as error:
            pglMessages.warning(
                f"Could not load the macOS display bindings ({error}). On the Mac running PGL, install them in the Python environment used by PGL.\n"
                "python -m pip install pyobjc-framework-Quartz pyobjc-framework-Cocoa pyobjc-framework-ColorSync"
            )
            return None

        displays = []
            
        # first check saved displays
        displayDir = cls.getDisplayDir()
        for p in displayDir.rglob('display.json'):
            # load json settings
            displaySettings = pglDisplaySettings().load(p)
            # make sure displayName matches diectory
            if pglStorage.makeValidFilename(displaySettings.name) != str(p.parent.name):
                displaySettings.name = str(p.parent.name)
            # get the calibrations
            displaySettings.getCalibrations()
            # set the displayNum to -1, so that the next piece of code can find it
            displaySettings.currentDisplayNum = -1
            # and add to display list
            displays.append(displaySettings)
                
        maxDisplays = 16
        error, active, _ = Quartz.CGGetActiveDisplayList(maxDisplays, None, None)
        if error:
            pglMessages.warning(f"macOS could not enumerate active displays (CoreGraphics error {error}). Check the Mac's display connection and graphical login session, then retry.")
            return None

        # A headless session can still load saved and Windowed settings.
        currentDisplayMode = (0, 0, 0.0)
        
        for iDisplay, displayID in enumerate(active or ()):
            # initialize the displaySettings
            displaySettings = pglDisplaySettings()
            
            # get the current mode settings
            currentMode = Quartz.CGDisplayCopyDisplayMode(displayID)
            currentWidth = Quartz.CGDisplayModeGetWidth(currentMode)
            currentHeight = Quartz.CGDisplayModeGetHeight(currentMode)
            currentRefreshRate = Quartz.CGDisplayModeGetRefreshRate(currentMode)
            currentDisplayMode = (currentWidth, currentHeight, currentRefreshRate)
            displaySettings.currentDisplayMode = currentDisplayMode

            # get all supported modes
            modes = Quartz.CGDisplayCopyAllDisplayModes(displayID, None)
            displayModes = []

            for mode in modes:
                # get info about the mode
                w = Quartz.CGDisplayModeGetWidth(mode)
                h = Quartz.CGDisplayModeGetHeight(mode)
                refreshRate = Quartz.CGDisplayModeGetRefreshRate(mode)
                

                # make into a tuple
                pixelDims = (w, h)

                # See if we already have this resolution
                existingMode = next(
                    (m for m in displayModes if m.pixelDims == pixelDims),
                    None
                )

                if existingMode is not None:
                    # Add refresh rate if it is not already there
                    if refreshRate not in existingMode.refreshRate:
                        existingMode.refreshRate.append(refreshRate)
                else:
                    displayModeSettings = pglDisplayModeSettings()
                    displayModeSettings.modeName = f"{w} x {h}"
                    displayModeSettings.pixelDims = pixelDims
                    displayModeSettings.refreshRate = [refreshRate]
                    
                    # see if this mode matches current
                    if (w, h) == (currentWidth, currentHeight):
                        # put the current refresh rate at the top of the list
                        # making sure not to dupliacte it if it is already there
                        if currentRefreshRate in displayModeSettings.refreshRate:
                            displayModeSettings.refreshRate.remove(currentRefreshRate)
                        displayModeSettings.refreshRate.insert(0, currentRefreshRate)
                        # insert this mode at the top of the displayModes list
                        displayModes.insert(0, displayModeSettings)
                    else:
                        displayModes.append(displayModeSettings)

            displaySettings.displayModes = displayModes     
                   
            # get UUID
            uuidRef = CGDisplayCreateUUIDFromDisplayID(displayID)
            displaySettings.uuid = str(CoreFoundation.CFUUIDCreateString(None, uuidRef))
            
            # get other infor from quartz
            displaySettings.vendor        = Quartz.CGDisplayVendorNumber(displayID)
            displaySettings.model         = Quartz.CGDisplayModelNumber(displayID)
            displaySettings.serialNumber  = Quartz.CGDisplaySerialNumber(displayID)
            displaySettings.isMain        = Quartz.CGDisplayIsMain(displayID)
            displaySettings.isBuiltin     = Quartz.CGDisplayIsBuiltin(displayID)
            displaySettings.gammaTableSize = Quartz.CGDisplayGammaTableCapacity(displayID)
            
            # get display human readable name
            displaySettings.name = cls.getMatchingDisplayName(displayID)                    
            
            # get the luminance calibrations
            displaySettings.getCalibrations()
            
            # check if we already have it in our list
            matchingDisplays = [d for d in displays if displaySettings == d]

            if len(matchingDisplays) > 1:
                raise RuntimeError(
                    f"Found multiple displays with UUID {displaySettings.uuid}"
                )
            matchingDisplay = matchingDisplays[0] if matchingDisplays else None
            if matchingDisplay is not None:
                # if so, update a few fields to the settings found above
                matchingDisplay.isMain = displaySettings.isMain
                matchingDisplay.isBuiltin = displaySettings.isBuiltin
                # and set its current display num
                matchingDisplay.currentDisplayNum = iDisplay
                # and display mode
                matchingDisplay.currentDisplayMode = displaySettings.currentDisplayMode
                # and gamma table size
                matchingDisplay.gammaTableSize = displaySettings.gammaTableSize
            else:
                displaySettings.currentDisplayNum = iDisplay
                # append to our list of all displays
                displays.append(displaySettings)
                
        # see if we have a windowed display
        displaySettingsWindowed = next((d for d in displays if d.uuid == "windowed"), None)
        if displaySettingsWindowed is None:
            displaySettingsWindowed = pglDisplaySettingsWindowed()
            #displaySettingsWindowed = pglDisplaySettings()
            displaySettingsWindowed.name = "Windowed"
            displaySettingsWindowed.uuid = "windowed"
            displaySettingsWindowed.currentDisplayNum = 0
            displaySettingsWindowed.displayModes = [pglDisplayModeSettings(modeName="800 x 600", pixelDims=(800, 600), refreshRate=[60.0])]
            displays.append(displaySettingsWindowed)
        displaySettingsWindowed.currentDisplayNum = 0
        displaySettingsWindowed.currentDisplayMode = currentDisplayMode
        displaySettingsWindowed.luminanceCalibration = ['None']
        displaySettingsWindowed.temporalCalibration = ['None']
        displaySettingsWindowed.spectrumCalibration = ['None']
               
        if displayName is not None:
            # find the display with the matching displayName (compare using makeValidFilename to make case insenstive)
            return next(
                (d for d in displays if pglStorage.makeValidFilename(d.name) == pglStorage.makeValidFilename(displayName)),
                None
            )                
        return(displays)

    @classmethod
    def getMatchingDisplayName(cls, display):
        
        from AppKit import NSScreen
        displayName = None
        # get the display name from Appkit
        for screen in NSScreen.screens():
            # map back to a CGDirectDisplayID:
            if screen.deviceDescription()["NSScreenNumber"] == display:
                # localizedName is available on macOS 10.15+
                displayName = screen.localizedName()

        if displayName is not None:
            return displayName
        
        # if Appkit fails, then get through the system profiler info we have
        displayNames = cls.getDisplayNames(displayIndex=display)

        if len(displayNames) >= 1:
            return displayNames[0]
        else:
            return "Unknown display name"
    
    @classmethod
    def getDisplayNames(cls, displayIndex=None):
        '''
        Get display names
        '''

        displayNames = ['Windowed']

        # get names from gpuInfo
        if not getattr(cls, "gpuInfo", None):
            return displayNames

        for gpuData in cls.gpuInfo.values():
            displays = gpuData.get("Displays", [])
            for display in displays:
                displayType = display.get('Display Type', None)
                displayName = display.get('DisplayName', 'Unknown')
                if displayType is not None:
                    name = f"{displayName}: {displayType}"
                else:
                    name = f"{displayName}"
                if name:
                    displayNames.append(name)

        if displayIndex is not None:
            if displayIndex <= len(displayNames) and displayIndex > 0:
                # move the selected display to the top
                displayNames.insert(0, displayNames.pop(displayIndex))
            else:
                displayNames.insert(0, "Unknown Display")
        
        return displayNames    
    
    @classmethod
    def moveToTrash(cls, filepath):
        '''
        Move a file to the trash.
        '''
        try:
            # get trash directory
            trashDir = cls.getPGLSettingsDir() / "trash"
            if not trashDir.exists():
                trashDir.mkdir(parents=True, exist_ok=True)
            # create path to move to trash
            trashPath = trashDir / filepath.name
            # check if it exists, if so, add a timestamp to the name
            if trashPath.exists():
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                trashPath = trashDir / f"{filepath.stem}_{timestamp}{filepath.suffix}"  
            # move to trash
            filepath.rename(trashPath)
            pglMessages.message(f"Moved {filepath} to trash: {trashPath}")
        except Exception as e:
            pglMessages.warning(f"Error moving {filepath} to trash: {e}")
            return None
        
    @staticmethod       
    def getPGLSettingsDir():
        """
        Get the directory where settings are stored.

        Returns:
            str: The directory path where settings are stored.
        """
        # get the pglDir
        pglDir = Path.home() / ".pgl" 
        
        # check if it exists, create if not
        if not pglDir.exists():
            try:
                pglDir.mkdir(parents=True, exist_ok=True)
                display(HTML(f"<b>(pglSettings:onSave)</b> Created directory: {pglDir}"))
            except Exception as e:
                display(HTML(f"<b>(pglSettings:onSave)</b> Error creating directory {pglDir}: {e}"))
                return None

        return pglDir
    
    @classmethod
    def getSettingsDir(cls):
        """
        Get the directory where screen settings are stored.

        Returns:
            str: The directory path where settings are stored.
        """
        # get the settingsDir
        settingsDir = cls.getPGLSettingsDir() / "settings"
        
        # check if it exists, create if not
        if not settingsDir.exists():
            try:
                settingsDir.mkdir(parents=True, exist_ok=True)
                display(HTML(f"<b>(pglSettings:getSettingsDir)</b> Created directory: {settingsDir}"))
            except Exception as e:
                display(HTML(f"<b>(pglSettings:getSettingsDir)</b> Error creating directory {settingsDir}: {e}"))
                return None

        return settingsDir
    
    @classmethod
    def getCalibrations(cls, calibrationDir, oldCalibrations=None):
        '''
        Get all the calibrations in the calibrationDir. These will be labeled as YYYYMMDD or YYYYMMDD_HHMMSS
        
        Args:
            calibrationDir: Directory to search for calibrations under
            oldCalibrtions: List of old calibrations - if not None, will make sure the selected one
                is on top of the returned list
        '''
        # the calibrations saved in the directory, oldest first
        validCalibrations = ['None'] + [p.name for p in cls._listCalibrationDirs(calibrationDir)]
        hasLatest = False
        if len(validCalibrations) > 1:
            validCalibrations.append('Latest')
            hasLatest = True
            
        # check our existing calibrations list
        if oldCalibrations is not None:
            # get the top of the list (this is the user selected one)
            currentCalibration = oldCalibrations[0]

            # find it in the new list and put it on top
            if currentCalibration in validCalibrations:
                validCalibrations.remove(currentCalibration)
                validCalibrations.insert(0, currentCalibration)
            else:
                # not found, complain
                swapWith = "Latest" if hasLatest else "None"
                print(f"(pglSettingsManager:getCalibrations) Selected calibration {currentCalibration} not found anymore, defaulting to {swapWith}")
                validCalibrations.remove(swapWith)
                validCalibrations.insert(0,swapWith)
        
        return(validCalibrations)

    # ================================================================
    @staticmethod
    def _listCalibrationDirs(calibrationDir):
        '''
        Calibration directories (named YYYYMMDD or YYYYMMDD_HHMMSS) under calibrationDir that hold a
        saved calibration (calibration.json), sorted by name, i.e. oldest first
        '''
        if calibrationDir is None or not Path(calibrationDir).is_dir(): return []
        pattern = re.compile(r'^\d{8}(_.*)?$')
        matches = [p for p in Path(calibrationDir).rglob('*') if p.is_dir() and pattern.match(p.name) and (p / "calibration.json").is_file()]
        return sorted(matches, key=lambda p: p.name)

    # ================================================================
    @classmethod
    def setCalibrationToLatest(cls, displaySettings, calibrationType):
        '''
        Select "Latest" for one type of calibration of a display and save its display settings,
        so its newest calibration (e.g. one just made) is the one the display uses. The
        calibrations do this when they save a new calibration.

        Args:
            displaySettings (pglDisplaySettings or str): the display, or its name
            calibrationType (str): "luminance", "spectrum" or "temporal"

        Returns:
            bool: True if the display now uses its latest calibration of that type
        '''
        name = displaySettings if isinstance(displaySettings, str) else getattr(displaySettings, "name", None)
        display = cls.getDisplaySettings(name) if name else None
        if display is None:
            pglMessages.warning(f"Could not set display {name} to use its latest {calibrationType} calibration: its display settings were not found. Select it in pgl.displaySettings().", level=1)
            return False
        # the windowed display does not keep a calibration selection
        if getattr(display, "uuid", None) == "windowed": return False
        traitName = f"{calibrationType}Calibration"
        selection = list(getattr(display, traitName, None) or [])
        if "Latest" not in selection:
            pglMessages.warning(f"Display {name} has no saved {calibrationType} calibration, so it can not use its latest one.", level=1)
            return False
        if selection[0] == "Latest": return True
        setattr(display, traitName, ["Latest"] + [entry for entry in selection if entry != "Latest"])
        display.save()
        pglMessages.message(f"Display {name} now uses its latest {calibrationType} calibration (Latest in pgl.displaySettings()).")
        return True

    # ================================================================
    @classmethod
    def getLatestCalibration(cls, calibrationDir):
        '''
        Directory of the newest saved calibration under calibrationDir, or None if there is none.
        A calibration set to "Latest" uses this each time it is loaded, so it always gets the newest one.
        '''
        calibrations = cls._listCalibrationDirs(calibrationDir)
        return calibrations[-1] if calibrations else None

    # ================================================================
    @classmethod
    def getCalibrationLabel(cls, calibrationPath, detail="minute"):
        '''
        Readable name of a saved calibration from its directory name and the device that measured
        it, e.g. "Dec 20, 2026 (PR650)" or, with the time, "Dec 20, 2026 19:28 (PR650)" for
        20261220_192804 measured with the PR650. The rest of the directory name (microseconds,
        an identifier or a word such as "synthetic") is left out.

        Args:
            calibrationPath: directory of the calibration (named YYYYMMDD or YYYYMMDD_HHMMSS, then optional suffixes)
            detail: "date" for the date alone, "minute" (default) to add HH:MM, "second" to add HH:MM:SS
        '''
        calibrationPath = Path(calibrationPath)
        name = calibrationPath.name
        label = name
        try:
            date = datetime.strptime(name[:8], "%Y%m%d")
            label = f"{date:%b} {date.day}, {date:%Y}"
            rest = name[9:] if len(name) > 8 and name[8] == "_" else ""
            # the time, when the name has one and it is asked for
            try:
                time = datetime.strptime(rest[:6], "%H%M%S")
                if detail == "minute": label += f" {time:%H:%M}"
                elif detail == "second": label += f" {time:%H:%M:%S}"
            except ValueError:
                pass
        except ValueError:
            pass
        device = cls._getCalibrationDevice(calibrationPath / "calibration.json")
        return f"{label} ({device})" if device else label

    # cache of calibration file devices: path -> (modification time, device)
    _calibrationDevices = {}

    # ================================================================
    @classmethod
    def _getCalibrationDevice(cls, calibrationFile):
        '''
        Short name of the device that measured a saved calibration ("PR650", "Minolta CS-100A",
        or the input device of a temporal calibration), or None. Read from the top-level fields of
        calibration.json without parsing the whole file (temporal calibrations hold long traces),
        and cached until the file changes.
        '''
        try:
            modified = calibrationFile.stat().st_mtime_ns
        except OSError:
            return None
        cached = cls._calibrationDevices.get(str(calibrationFile))
        if cached is not None and cached[0] == modified: return cached[1]
        device = None
        # calibrations are saved indented by 4 spaces, so top-level fields start their line with 4 spaces.
        # Fields are saved alphabetically, so the first device field found is the one wanted (the
        # photometer, or a temporal calibration's analog input), and the rest of the file is not read
        field = re.compile(r'^ {4}"(?:deviceDescription|analogInputDescription|digitalIOdeviceDescription)": "((?:[^"\\]|\\.)*)"')
        try:
            with open(calibrationFile, errors="replace") as file:
                for line in file:
                    match = field.match(line)
                    if match:
                        device = match.group(1)
                        break
        except OSError:
            pass
        if device:
            # photometers by the name they are chosen by (e.g. PR650 for "PhotoResearch PR650")
            from .pglCalibration import pglLuminanceCalibrationDevice
            names = {deviceClass.description: deviceClass.settingsName for deviceClass in pglLuminanceCalibrationDevice.implementedDevices()}
            device = names.get(device, device)
        cls._calibrationDevices[str(calibrationFile)] = (modified, device)
        return device

    # ================================================================
    @classmethod
    def getCalibrationLabels(cls, calibrationDir, calibrations):
        '''
        Readable names for a list of calibration choices (directory names, "None" and "Latest"),
        e.g. for the settings dialog: the date and device, "Dec 20, 2026 (PR650)", adding the time
        ("Dec 20, 2026 19:28 (PR650)") only when two calibrations would otherwise read the same.
        "Latest" shows the calibration it currently means, e.g. "Latest: Dec 20, 2026 (PR650)",
        but stays "Latest" in the settings so that it always uses the newest calibration.
        '''
        # each calibration by its date and device, adding the time where two would read the same
        latest = cls.getLatestCalibration(calibrationDir) if "Latest" in calibrations else None
        latestName = Path(latest).name if latest is not None else None
        directories = [calibration for calibration in calibrations if calibration not in ("None", "Latest")]
        if latestName is not None and latestName not in directories: directories.append(latestName)
        names = {directory: cls.getCalibrationLabel(Path(calibrationDir) / directory, detail="date") for directory in directories}
        for detail in ("minute", "second"):
            values = list(names.values())
            names = {directory: cls.getCalibrationLabel(Path(calibrationDir) / directory, detail=detail) if values.count(label) > 1 else label for directory, label in names.items()}
        labels = []
        for calibration in calibrations:
            if calibration == "None": labels.append("None")
            elif calibration == "Latest": labels.append(f"Latest: {names[latestName]}" if latestName is not None else "Latest (none saved)")
            else: labels.append(names[calibration])
        return labels

    @classmethod
    def getDisplayTemporalCalibrationDir(cls, displaySettings=None, newCalibration=False):
        '''
        Get the directory where temporal calibrations live
        
        Args:
            displaySettings (default=None): pglDisplaySettings from which displayName and uuid will be used
                to find the matching directory. If not specified, will just return the top level displayDir
            makeDir (default=False): Set to True to create the directory if it does not already exist
        
        Returns:
            Path: The directory path where display luminance calibrations are stored        
        '''
        temporalCalibrationDir = cls.getDisplayDir(displaySettings) / "temporal"
        if newCalibration:
            temporalCalibrationDir = temporalCalibrationDir / datetime.now().strftime("%Y%m%d_%H%M%S")
       
        # check if it exists, create if not
        if newCalibration and not temporalCalibrationDir.exists():
            try:
                temporalCalibrationDir.mkdir(parents=True, exist_ok=True)
                pglMessages.message(f"Created directory: {temporalCalibrationDir}")
            except Exception as e:
                pglMessages.message(f"Error creating directory {temporalCalibrationDir}: {e}")
                return None
        return temporalCalibrationDir


    @classmethod
    def getDisplayLuminanceCalibrationDir(cls, displaySettings=None, newCalibration=False):
        '''
        Get the directory where luminance calibrations live
        
        Args:
            displaySettings (default=None): pglDisplaySettings from which displayName and uuid will be used
                to find the matching directory. If not specified, will just return the top level displayDir
            newCalibration (default=False): Set to True to also make a directory underneath with the data and time

        
        Returns:
            Path: The directory path where display luminance calibrations are stored        
        '''
        luminanceCalibrationDir = cls.getDisplayDir(displaySettings) / "luminance"
        if newCalibration:
            luminanceCalibrationDir = luminanceCalibrationDir / datetime.now().strftime("%Y%m%d_%H%M%S")
        # check if it exists, create if not
        if newCalibration and not luminanceCalibrationDir.exists():
            try:
                luminanceCalibrationDir.mkdir(parents=True, exist_ok=True)
                pglMessages.message(f"Created directory: {luminanceCalibrationDir}")
            except Exception as e:
                pglMessages.message(f"Error creating directory {luminanceCalibrationDir}: {e}")
                return None
        return luminanceCalibrationDir

    @classmethod
    def getDisplaySpectrumCalibrationDir(cls, displaySettings=None, newCalibration=False):
        '''
        Get the directory where spectral calibrations live

        Args:
            displaySettings (default=None): pglDisplaySettings from which displayName will be used
                to find the matching directory. If not specified, will just return the top level displayDir
            newCalibration (default=False): Set to True to also make a directory underneath with the date and time

        Returns:
            Path: The directory path where display spectral calibrations are stored
        '''
        spectrumCalibrationDir = cls.getDisplayDir(displaySettings) / "spectrum"
        if newCalibration:
            spectrumCalibrationDir = spectrumCalibrationDir / datetime.now().strftime("%Y%m%d_%H%M%S")
            try:
                spectrumCalibrationDir.mkdir(parents=True, exist_ok=True)
                pglMessages.message(f"Created directory: {spectrumCalibrationDir}")
            except Exception as e:
                pglMessages.warning(f"Could not create directory {spectrumCalibrationDir}: {e}. Check permissions on the PGL settings directory.")
                return None
        return spectrumCalibrationDir

    @classmethod
    def getDisplayDir(cls, displaySettings=None, makeDir=False):
        """
        Get the directory where display settings are saved
        
        Args:
            displaySettings (default=None): pglDisplaySettings from which displayName and uuid will be used
                to find the matching directory. If not specified, will just return the top level displayDir
            makeDir (default=False): Set to True to create the directory if it does not already exist
        
        Returns:
            Path: The directory path where display settings are stored
        """
        # get the main directory for displays
        displayDir = cls.getPGLSettingsDir() / "displays"
        
        # append display specific directory if displaySettings is passed in
        if displaySettings is not None:
            # get a valid filename for displayName
            displayName = pglStorage.makeValidFilename(displaySettings.name)
            # and append that if it is not empty
            if displayName != "":
                displayDir = displayDir / displayName
            else:
                display(HTML(f"<b>(pglScreenSettings:getDisplayDir)</b> No valid displayName found in displaySettings"))
                
        # check if it exists, create if not
        if makeDir and not displayDir.exists():
            try:
                displaysDir.mkdir(parents=True, exist_ok=True)
                display(HTML(f"<b>(pglScreenSettings:getDisplayDir)</b> Created directory: {displayDir}"))
            except Exception as e:
                display(HTML(f"<b>(pglScreenSettings:getDisplayDir)</b> Error creating directory {displayDir}: {e}"))
                return None

        return displayDir

    @classmethod
    def getEyeTrackersDir(cls):
        """
        Get the directory where eye tracker settings are stored

        Returns:
            str: The directory path where eye tracker settingss are stored
        """
        # get the eyeTrackersDir
        eyeTrackersDir = cls.getPGLSettingsDir() / "eyetrackers"
        
        # check if it exists, create if not
        if not eyeTrackersDir.exists():
            try:
                eyeTrackersDir.mkdir(parents=True, exist_ok=True)
                pglMessages.message(f"Created directory: {eyeTrackersDir}")
            except Exception as e:
                pglMessages.warning(f"Error creating directory {eyeTrackersDir}: {e}")
                return None

        return eyeTrackersDir

    @classmethod
    def getCalibrationsDir(cls):
        """
        Get the directory where screen calibrations are stored

        Returns:
            str: The directory path where calibrations are stored
        """
        # get the screenSetttingsDir
        calibrationsDir = cls.getPGLSettingsDir() / "calibrations"
        
        # check if it exists, create if not
        if not calibrationsDir.exists():
            try:
                calibrationsDir.mkdir(parents=True, exist_ok=True)
                display(HTML(f"<b>(pglScreenSettings:getCalibrationsDir)</b> Created directory: {calibrationsDir}"))
            except Exception as e:
                display(HTML(f"<b>(pglScreenSettings:getCalibrationsDir)</b> Error creating directory {calibrationsDir}: {e}"))
                return None

        return calibrationsDir
    
    @classmethod
    def getSettings(cls, settingsName=None, settings=None, displayName=None, displaySettings=None, returnSettingsList=False):
        """
        Load settings form directory returned by getSettingsDir()
        
        If you pass a settingsName, it will look for a file named {name}.json in that directory. 
        Note that the name will be converted by pglBase.makeValidFilename so will be lowercase with spaces replaced by _ etc
        
        If settings is set, it will return that settings structure, supersceding settingsName
        
        If displayName is set, will look for that display in the directory returned by getDisplayDir() and will set 
        the display field of the settings from above to that display. If there is no settings from above, it will
        create a default settings and add the display to that.
    
        Args:
            settingsName (str): The name of the settings to use. If not set (and settings not set), will use default settings
            settings (pglSettings): An instance of the pglSettings class. If set, will supersede settingsName.
            displayName (str): The name of the display to use. If set, will be incorporated into settings (and supersede any
                conflicting settings). If there is no settings/settingsName will use default settings
            displaySettings (pglDisplaySettings): The settings of the dispaly to use, will supersed the displayName if set and
                behave in a similar fashion
            returnSettingsList (bool): If true, ignores other arguments and returns a list of all settings

        Returns:
            An instance of pglSettings
        """
        if returnSettingsList:
            settings=None
            settingsName=None
            displaySettings=None
            displayName=None
            
        if settings is not None:
            if not isinstance(settings, pglSettings):
                pglMessages.warning("Settings must be pglSettings")
                return
        elif settingsName is not None:
            # get the settings directory and create the full path to the settings file
            settingsDir = cls.getSettingsDir()
            settingsPath = Path(settingsDir) / pglStorage.makeValidFilename(settingsName)
            settingsPath = settingsPath.with_suffix(".json")
        
            # see if the file exists
            if not settingsPath.exists():
                pglMessages.warning(f"Settings file '{settingsPath}' not found.")
                return None
            else:
                pglMessages.message(f"Loading settings from '{settingsPath}'.")
                settings = pglSettings.load(filename=settingsPath)
        else:
            # use a default settings if we are trying to just open a display
            if displaySettings is not None or displayName is not None:
                settings = pglSettings()
            else:
                # get settings dir
                settingsDir = cls.getSettingsDir()
                
                # load all the seettings in there
                settingsList = []
                for filename in Path(settingsDir).glob("*.json"):
                    settings = pglSettings.load(filename=filename)
                    settingsList.append(settings)
                # if no saved settings, make a default one
                if not settingsList:
                    pglMessages.message("No saved settings found, creating default settings.")
                    settings = pglSettings()
                    settings.isDefault = True
                    settings.save()
                    settingsList = [settings]
                else:
                    # count the number of settings that have isDefault set
                    nDefaultSettings = sum(1 for s in settingsList if s.isDefault)
                    # find the default settings
                    defaultSettings = next((s for s in settingsList if s.isDefault), None)
                    if defaultSettings is not None:
                        settings = defaultSettings
                        # put it on top of list
                        settingsList.insert(0, settingsList.pop(settingsList.index(defaultSettings)))
                        # if there is more than one, then warn user and reset them
                        if nDefaultSettings > 1:
                            pglMessages.warning(f"Found {nDefaultSettings} set to default, keeping only first one")
                            for s in settingsList[1:]:
                                if s.isDefault:
                                    s.isDefault = False
                                    # save changes
                                    s.save()
                    else:
                        # no default, set to first vailable
                        settings = settingsList[0]
                        settings.isDefault = True
                        settings.save()
                        pglMessages.message(f"No default settings found, using first available settings: {settings.name}.")
                if returnSettingsList: return settingsList

                            
        # validate displaySettings / displayName
        if displaySettings is not None:
            if not isinstance(displaySettings, pglDisplaySettings):
                pglMessages.warning("Display settings must be pgDisplaylSettings")
                return
        elif displayName is not None:
            displaySettings = cls.getDisplaySettings(displayName)
        
        # update displays
        if displaySettings is not None:
            settings.reloadDisplays(selected=displaySettings, overwrite=True)

        return(settings)
    
    ################################################################
    # getStencilSettingsDir
    ################################################################
    @classmethod
    def getStencilSettingsDir(cls):
        """Get the directory containing saved stencil presets."""
        stencilDir = cls.getPGLSettingsDir() / "stencils"
        stencilDir.mkdir(parents=True, exist_ok=True)
        return stencilDir

    ################################################################
    # getStencilSettings
    ################################################################
    @classmethod
    def getStencilSettings(cls, stencilName=None):
        """
        Load saved stencil presets.

        Args:
            stencilName (str or None): Load one named preset when supplied;
                otherwise return all presets.

        Returns:
            list, pglStencilSettings, or None: All presets, the named preset,
                or None when a requested preset cannot be loaded.
        """
        stencilDir = cls.getStencilSettingsDir()

        # Load one requested preset.
        if stencilName is not None:
            filename = stencilDir / f"{pglStorage.makeValidFilename(stencilName)}.json"

            if not filename.is_file():
                pglMessages.warning(f"Stencil preset '{stencilName}' was not found.")
                return None

            return pglStencilSettings.load(filename=filename)

        # Load all saved presets. An empty directory returns an empty list.
        settingsList = []
        for filename in sorted(stencilDir.glob("*.json")):
            settings = pglStencilSettings.load(filename=filename)

            if not isinstance(settings, pglStencilSettings):
                pglMessages.warning(f"Could not load stencil preset from '{filename}'.")
                continue

            settingsList.append(settings)

        return settingsList

    ################################################################
    # stencilSettings
    ################################################################
    @classmethod
    def stencilSettings(cls):
        """Edit named stencil presets using New, Copy, and Delete."""
        savedSettings = cls.getStencilSettings()
        original = pglStencilSettingsList(savedSettings)

        # The list editor requires one entry. When no presets exist, its
        # starter entry is only a draft and should not be saved on Cancel.
        modified = pglDialogs.traitsDialog(original)
        if modified is None: return

        # Preset names become filenames. Prevent duplicate destinations
        # from silently overwriting another preset.
        filenames = set()
        for settings in modified.settingsList:
            filename = pglStorage.makeValidFilename(settings.name)

            if not filename or filename.casefold() == "none":
                pglMessages.warning(
                    "Stencil presets need a nonempty filename-compatible name "
                    "other than 'None'. No presets were saved."
                )
                return

            if filename.casefold() in filenames:
                pglMessages.warning(
                    f"Stencil preset name '{settings.name}' conflicts with another "
                    "preset filename. Give each preset a distinct name. "
                    "No presets were saved."
                )
                return

            filenames.add(filename.casefold())

        # If the editor started with a draft, there were no original saved
        # entries. Mark it as new even if the user accepted it unchanged.
        if not savedSettings:
            original.settingsList = []

        cls._saveModifiedSettings(modified, original)
        
    ################################################################
    # LabJack preset storage
    ################################################################
    @classmethod
    def getLabJackSettingsDir(cls):
        """Get the directory containing named LabJack acquisition presets."""
        settingsDir = cls.getPGLSettingsDir() / "labjack"
        settingsDir.mkdir(parents=True, exist_ok=True)
        return settingsDir

    ################################################################
    # Load LabJack presets without automatically publishing changes
    ################################################################
    @classmethod
    def _loadLabJackPreset(cls, settingsPath):
        """Load one preset file, first rewriting fields saved by older PGL versions."""
        import json

        data = json.loads(settingsPath.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            migrated, changed = pglLabJackSettings.migrateLegacyFields(data)
            if changed:
                # Same layout as pglSerialize writes: sorted keys, 4-space indent.
                settingsPath.write_text(json.dumps(migrated, sort_keys=True, indent=4) + "\n", encoding="utf-8")
                pglMessages.message(f"Updated LabJack preset {settingsPath.name} to millisecond durations and current fields.")

        loaded = pglLabJackSettings.load(filename=settingsPath)
        if not isinstance(loaded, pglLabJackSettings):
            raise ValueError(f"Could not restore LabJack preset: {settingsPath}")
        return loaded

    # ========================================================================
    @classmethod
    def getLabJackSettings(cls, settingsName=None, settings=None, returnSettingsList=False):
        """
        Load LabJack acquisition presets.

        Explicit settings take precedence over settingsName.
        returnSettingsList=True returns all saved presets, default first.
        With no saved presets, the list is empty and default lookup returns None.

        Reads do not repair defaults or automatically save a new preset.
        Explicit named lookup remains possible if the overall default
        selection needs repair in the preset editor.
        """
        if not returnSettingsList:
            if settings is not None:
                if not isinstance(settings, pglLabJackSettings):
                    raise TypeError("settings must be pglLabJackSettings")
                settings.getDigitalReadConfig()
                return settings

            if settingsName is not None:
                if not isinstance(settingsName, str):
                    raise TypeError("settingsName must be a string")

                filename = pglStorage.makeValidFilename(settingsName)
                if not filename or filename.casefold() == "none":
                    raise ValueError("Supply a valid LabJack preset name")

                settingsPath = cls.getLabJackSettingsDir() / f"{filename}.json"
                if not settingsPath.is_file():
                    raise FileNotFoundError(f"LabJack preset not found: {settingsPath}")

                loaded = cls._loadLabJackPreset(settingsPath)
                loaded.getDigitalReadConfig()
                return loaded

        settingsList = []
        identities = set()

        for settingsPath in sorted(cls.getLabJackSettingsDir().glob("*.json")):
            loaded = cls._loadLabJackPreset(settingsPath)

            loaded.getDigitalReadConfig()
            if not loaded.uuid or loaded.uuid in identities:
                raise ValueError(f"Missing or duplicate LabJack preset UUID: {settingsPath}")

            identities.add(loaded.uuid)
            settingsList.append(loaded)

        if not settingsList:
            return [] if returnSettingsList else None

        defaults = [preset for preset in settingsList if preset.isDefault]

        if len(defaults) == 1:
            selectedDefault = defaults[0]
            settingsList = [selectedDefault] + [
                preset for preset in settingsList if preset is not selectedDefault
            ]
        else:
            message = (
                f"Expected one default LabJack preset; found {len(defaults)}. "
                "Use labJackSettings() to select a default."
            )
            if not returnSettingsList: raise ValueError(message)
            pglMessages.warning(message)

        return settingsList if returnSettingsList else settingsList[0]

    ################################################################
    # Edit named LabJack presets
    ################################################################
    @classmethod
    def labJackSettings(cls, settings=None, settingsName=None):
        """
        Edit named presets; Cancel leaves saved preset files unchanged.

        Args:
            settings (pglSettings, optional): settings whose LabJack preset is shown
                first (e.g. the ones selected in pgl.launcher())
            settingsName (str, optional): name of saved settings whose LabJack preset
                is shown first, if settings is not given
        """
        savedSettings = cls.getLabJackSettings(returnSettingsList=True)

        # the preset of the settings asked for first
        if settings is None and settingsName is not None: settings = cls.getSettings(settingsName=settingsName)
        if settings is not None and getattr(settings, "labJack", None): cls._moveToTop(savedSettings, settings.labJack[0])
        original = pglLabJackSettingsList(savedSettings)

        modified = pglDialogs.traitsDialog(original)
        if modified is None: return

        if not isinstance(modified, pglLabJackSettingsList):
            raise TypeError("LabJack editor returned an unexpected settings type")

        if not modified.settingsList:
            pglMessages.warning("At least one LabJack preset is required. No presets were saved.")
            return

        filenames = set()
        identities = set()

        try:
            for preset in modified.settingsList:
                preset.getDigitalReadConfig()

                filename = pglStorage.makeValidFilename(preset.name)
                if not filename or filename.casefold() == "none":
                    raise ValueError(
                        "Preset names must be filename-compatible and different from 'None'."
                    )
                if filename.casefold() in filenames:
                    raise ValueError(f"Conflicting preset filename for {preset.name!r}.")
                if not preset.uuid or preset.uuid in identities:
                    raise ValueError(f"Missing or duplicate preset identity for {preset.name!r}.")

                filenames.add(filename.casefold())
                identities.add(preset.uuid)

            if sum(preset.isDefault for preset in modified.settingsList) != 1:
                raise ValueError("Select exactly one default LabJack preset.")

        except (TypeError, ValueError) as error:
            pglMessages.warning(f"{error} No LabJack presets were saved.")
            return

        # A starter draft is new even if accepted without editing.
        if not savedSettings: original.settingsList = []

        # Use existing UUID-based save/rename/trash behavior.
        # Like the existing editors, this is not a multi-file transaction.
        cls._saveModifiedSettings(modified, original)

    ################################################################
    # DATAPixx settings storage
    ################################################################
    @classmethod
    def getDatapixxSettingsDir(cls):
        """Get the directory containing the named DATAPixx settings."""
        settingsDir = cls.getPGLSettingsDir() / "datapixx"
        settingsDir.mkdir(parents=True, exist_ok=True)
        return settingsDir

    # ========================================================================
    @classmethod
    def getDatapixxSettings(cls, settingsName=None, returnSettingsList=False):
        """
        Load the named DATAPixx settings: the default (or those named settingsName), or with
        returnSettingsList=True all of them, the default first. None (or an empty list) if
        none are saved. Reads never save or repair them; edit them with datapixxSettings().
        """
        settingsList, identities = [], set()
        for settingsPath in sorted(cls.getDatapixxSettingsDir().glob("*.json")):
            loaded = pglDatapixxSettings.load(filename=settingsPath)
            if not isinstance(loaded, pglDatapixxSettings) or not loaded.uuid or loaded.uuid in identities:
                pglMessages.warning(f"Skipping DATAPixx settings {settingsPath.name}: not DATAPixx settings, or a missing or duplicate UUID.", level=1)
                continue
            identities.add(loaded.uuid)
            settingsList.append(loaded)
        # the default first (else as sorted)
        settingsList.sort(key=lambda settings: not settings.isDefault)
        if returnSettingsList: return settingsList
        if settingsName is not None: return next((settings for settings in settingsList if settings.name == settingsName), None)
        return settingsList[0] if settingsList else None

    ################################################################
    # Edit the named DATAPixx settings
    ################################################################
    @classmethod
    def datapixxSettings(cls, settings=None, settingsName=None):
        """
        Add, copy, delete and edit the named DATAPixx settings; Cancel leaves them unchanged.

        Args:
            settings (pglSettings, optional): settings whose DATAPixx settings are shown
                first (e.g. the ones selected in pgl.settings())
            settingsName (str, optional): name of saved settings whose DATAPixx settings
                are shown first, if settings is not given
        """
        savedSettings = cls.getDatapixxSettings(returnSettingsList=True)

        # the DATAPixx settings of the settings asked for first
        if settings is None and settingsName is not None: settings = cls.getSettings(settingsName=settingsName)
        if settings is not None and getattr(settings, "datapixx", None): cls._moveToTop(savedSettings, settings.datapixx[0])
        original = pglDatapixxSettingsList(savedSettings)

        modified = pglDialogs.traitsDialog(original)
        if modified is None: return
        if not modified.settingsList:
            pglMessages.warning("At least one DATAPixx settings is required. Nothing was saved.")
            return

        # names become filenames: each must be one, and distinct
        filenames = set()
        for each in modified.settingsList:
            filename = pglStorage.makeValidFilename(each.name)
            if not filename or filename.casefold() == "none" or filename.casefold() in filenames:
                pglMessages.warning(f"DATAPixx settings {each.name!r}: give each a distinct name (it is its filename), other than 'None'. Nothing was saved.")
                return
            filenames.add(filename.casefold())
        if sum(each.isDefault for each in modified.settingsList) != 1:
            pglMessages.warning("Select exactly one default DATAPixx settings. Nothing was saved.")
            return

        # a starter draft is new even if accepted without editing
        if not savedSettings: original.settingsList = []
        cls._saveModifiedSettings(modified, original)

    ################################################################
    # Test volume triggers settings storage
    ################################################################
    @classmethod
    def getTestVolumeTriggersSettingsDir(cls):
        """Get the directory containing the named test volume triggers settings."""
        settingsDir = cls.getPGLSettingsDir() / "testVolumeTriggers"
        settingsDir.mkdir(parents=True, exist_ok=True)
        return settingsDir

    # ========================================================================
    @classmethod
    def getTestVolumeTriggersSettings(cls, settingsName=None, returnSettingsList=False):
        """
        Load the named test volume triggers settings (pglTestVolumeTriggersSettings): the default (or those named
        settingsName), or with returnSettingsList=True all of them, the default first. None (or an empty list) if none
        are saved. Reads never save or repair them; edit them with testVolumeTriggersSettings().
        """
        settingsList, identities = [], set()
        for settingsPath in sorted(cls.getTestVolumeTriggersSettingsDir().glob("*.json")):
            loaded = pglTestVolumeTriggersSettings.load(filename=settingsPath)
            if not isinstance(loaded, pglTestVolumeTriggersSettings) or not loaded.uuid or loaded.uuid in identities:
                pglMessages.warning(f"Skipping test volume triggers settings {settingsPath.name}: not test volume triggers settings, or a missing or duplicate UUID.", level=1)
                continue
            identities.add(loaded.uuid)
            settingsList.append(loaded)
        # the default first (else as sorted)
        settingsList.sort(key=lambda settings: not settings.isDefault)
        if returnSettingsList: return settingsList
        if settingsName is not None: return next((settings for settings in settingsList if settings.name == settingsName), None)
        return settingsList[0] if settingsList else None

    ################################################################
    # Edit the named test volume triggers settings
    ################################################################
    @classmethod
    def testVolumeTriggersSettings(cls, settings=None, settingsName=None):
        """
        Add, copy, delete and edit the named test volume triggers settings (the simulated scanner volume triggers of
        "Test volume triggers" under digitalIO: delay, TR and number of volumes), e.g. one for each kind of scan;
        Cancel leaves them unchanged.

        Args:
            settings (pglSettings, optional): settings whose test volume triggers settings are shown first (e.g. the
                ones selected in pgl.settings())
            settingsName (str, optional): name of saved settings whose test volume triggers settings are shown first,
                if settings is not given
        """
        savedSettings = cls.getTestVolumeTriggersSettings(returnSettingsList=True)

        # the test volume triggers settings of the settings asked for first
        if settings is None and settingsName is not None: settings = cls.getSettings(settingsName=settingsName)
        if settings is not None and getattr(settings, "testVolumeTriggers", None): cls._moveToTop(savedSettings, settings.testVolumeTriggers[0])
        original = pglTestVolumeTriggersSettingsList(savedSettings)

        modified = pglDialogs.traitsDialog(original)
        if modified is None: return
        if not modified.settingsList:
            pglMessages.warning("At least one test volume triggers settings is required. Nothing was saved.")
            return

        # names become filenames: each must be one, and distinct
        filenames = set()
        for each in modified.settingsList:
            filename = pglStorage.makeValidFilename(each.name)
            if not filename or filename.casefold() == "none" or filename.casefold() in filenames:
                pglMessages.warning(f"Test volume triggers settings {each.name!r}: give each a distinct name (it is its filename), other than 'None'. Nothing was saved.")
                return
            filenames.add(filename.casefold())
        if sum(each.isDefault for each in modified.settingsList) != 1:
            pglMessages.warning("Select exactly one default test volume triggers settings. Nothing was saved.")
            return

        # a starter draft is new even if accepted without editing
        if not savedSettings: original.settingsList = []
        cls._saveModifiedSettings(modified, original)

    ################################################################
    # Saved settings to choose from, the chosen one first
    ################################################################
    @staticmethod
    def _chosenFirst(available, chosen, kind):
        """available (saved settings, e.g. DATAPixx settings) with chosen first: its saved version, matched by
        UUID; one no longer saved is kept as it is (said), so settings that used it still do. None chosen: as they are."""
        if chosen is None: return list(available)
        matching = next((each for each in available if each.uuid == chosen.uuid), None)
        if matching is None and available: pglMessages.message(f"Keeping {kind} settings {chosen.name!r}: they are no longer among the saved {kind} settings.")
        chosen = matching if matching is not None else chosen
        return [chosen] + [each for each in available if each.uuid != chosen.uuid]


    ################################################################
    # Calibration device (photometer) settings
    ################################################################
    # ================================================================
    @classmethod
    def getCalibrationDeviceSettingsDir(cls):
        """Get the directory containing calibration device settings."""
        settingsDir = cls.getPGLSettingsDir() / "calibrationDevices"
        settingsDir.mkdir(parents=True, exist_ok=True)
        return settingsDir

    # ================================================================
    @classmethod
    def getCalibrationDeviceSettings(cls, settingsName=None, returnSettingsList=False):
        """
        Get calibration device settings, one per implemented device, with saved
        choices (port, default, measurement options, remote mode delay) applied.

        Args:
            settingsName: device name (e.g. "PR650" or "Minolta CS-100A"). None returns the default device.
            returnSettingsList: return all devices, default first

        Returns:
            pglCalibrationDeviceSettings (or a list), or None if settingsName is not an implemented device.
        """
        # devices that are implemented define the list; saved files only update them
        from .pglCalibration import pglLuminanceCalibrationDevice
        settingsList = [deviceClass.defaultSettings() for deviceClass in pglLuminanceCalibrationDevice.implementedDevices()]

        for settings in settingsList:
            settingsPath = settings.saveDir()
            if not settingsPath.is_file(): continue
            try:
                saved = pglCalibrationDeviceSettings.load(filename=settingsPath)
            except Exception as error:
                pglMessages.warning(f"Could not read calibration device settings {settingsPath} ({error}). Using defaults for {settings.name}.", level=1)
                continue
            if not isinstance(saved, pglCalibrationDeviceSettings): continue
            # keep the implemented identity, take the user's choices
            for traitName in ("uuid", "isDefault", "port", "portIdentity", "integrationTimeMs", "averageCount", "remoteModeDelay"):
                setattr(settings, traitName, getattr(saved, traitName))

        # make sure exactly one device is the default
        defaults = [settings for settings in settingsList if settings.isDefault]
        for settings in defaults[1:]: settings.isDefault = False
        if not defaults and settingsList: settingsList[0].isDefault = True
        settingsList.sort(key=lambda settings: not settings.isDefault)

        if returnSettingsList: return settingsList

        # default device
        if settingsName is None: return settingsList[0] if settingsList else None

        # named device, matched on name or description, ignoring case
        for settings in settingsList:
            if settingsName.casefold() in (settings.name.casefold(), settings.description.casefold()): return settings
        names = ", ".join(settings.name for settings in settingsList)
        pglMessages.warning(f"No calibration device named {settingsName!r}. Available devices: {names}")
        return None

    # ================================================================
    @classmethod
    def calibrationDeviceSettings(cls):
        """Edit calibration device settings (serial port, default device, measurement options). Cancel saves nothing."""
        original = pglCalibrationDeviceSettingsList(cls.getCalibrationDeviceSettings(returnSettingsList=True))
        modified = pglDialogs.traitsDialog(original)
        if modified is None: return
        if not isinstance(modified, pglCalibrationDeviceSettingsList):
            raise TypeError("Calibration device editor returned an unexpected settings type")

        # save any device whose settings changed
        for settings in modified.settingsList:
            match = next((o for o in original.settingsList if o.name == settings.name), None)
            if match is not None and match.equals(settings) and settings.saveDir().is_file(): continue
            pglMessages.message(f"Saving calibration device settings: {settings.name}")
            settings.save()

    ################################################################
    # Calibration settings and the calibration launcher
    ################################################################
    # ================================================================
    @classmethod
    def getCalibrationSettingsDir(cls):
        """Get the directory containing calibration settings (~/.pgl/calibrationSettings)."""
        settingsDir = cls.getPGLSettingsDir() / "calibrationSettings"
        settingsDir.mkdir(parents=True, exist_ok=True)
        return settingsDir

    # ================================================================
    @classmethod
    def getCalibrationSettings(cls, kind):
        """
        Get the settings a kind of calibration runs with in the calibration launchers: saved,
        or the defaults until they are saved.

        Args:
            kind (str): "luminance", "spectrum" or "temporal"

        Returns:
            pglLuminanceCalibrationSettings, pglSpectrumCalibrationSettings or pglTemporalCalibrationSettings, or None for another kind
        """
        settingsClass = {"luminance": pglLuminanceCalibrationSettings, "spectrum": pglSpectrumCalibrationSettings, "temporal": pglTemporalCalibrationSettings}.get(kind)
        if settingsClass is None:
            pglMessages.warning(f"There are no {kind!r} calibration settings. Use \"luminance\", \"spectrum\" or \"temporal\".")
            return None
        settings = settingsClass()
        path = settings.saveDir()
        if path.is_file():
            try:
                saved = settingsClass.load(filename=path)
                if isinstance(saved, settingsClass): settings = saved
            except Exception as error:
                pglMessages.warning(f"Could not read the {kind} calibration settings {path} ({error}). Using the defaults.", level=1)
        return settings

    # ================================================================
    @classmethod
    def _editCalibrationSettings(cls, kind):
        """Edit one kind of calibration settings in a dialog, and save them if they changed. Cancel saves nothing."""
        original = cls.getCalibrationSettings(kind)
        if original is None: return None
        modified = pglDialogs.traitsDialog(original)
        if modified is None: return None
        if not modified.equals(original) or not modified.saveDir().is_file():
            pglMessages.message(f"Saving {kind} calibration settings")
            modified.save()
        return modified

    # ================================================================
    @classmethod
    def getDatabaseViewerSettings(cls):
        """
        Get how the database viewer looks for you (pglDatabaseViewerSettings): saved, or the
        defaults until they are saved.
        """
        settings = pglDatabaseViewerSettings()
        path = settings.saveDir()
        if path.is_file():
            try:
                saved = pglDatabaseViewerSettings.load(filename=path)
                if isinstance(saved, pglDatabaseViewerSettings): settings = saved
            except Exception as error:
                pglMessages.warning(f"Could not read the database viewer settings {path} ({error}). Using the defaults.", level=1)
        return settings

    # ================================================================
    @classmethod
    def getGeneralSettings(cls):
        """
        Get PGL's general settings (pglGeneralSettings: e.g. minimumTextSize, the smallest text its windows show): saved, or the
        defaults until they are saved.
        """
        settings = pglGeneralSettings()
        path = settings.saveDir()
        if path.is_file():
            try:
                saved = pglGeneralSettings.load(filename=path)
                if isinstance(saved, pglGeneralSettings): settings = saved
            except Exception as error:
                pglMessages.warning(f"Could not read the general settings {path} ({error}). Using the defaults.", level=1)
        return settings

    # ================================================================
    @classmethod
    def generalSettings(cls):
        """
        Edit PGL's general settings (the smallest text its windows show, ...) and save them if they changed. Cancel saves
        nothing. Returns the settings (None if cancelled).
        """
        original = cls.getGeneralSettings()
        modified = pglDialogs.traitsDialog(original)
        if modified is None: return None
        if not modified.equals(original) or not modified.saveDir().is_file(): modified.save()
        return modified

    # ================================================================
    @classmethod
    def databaseViewerSettings(cls):
        """
        Edit how the database viewer looks for you (the colors of the QA marks on session boxes),
        as its Viewer settings button does, and save them if they changed. Cancel saves nothing.
        Returns the settings (None if cancelled).
        """
        original = cls.getDatabaseViewerSettings()
        modified = pglDialogs.traitsDialog(original)
        if modified is None: return None
        if not modified.equals(original) or not modified.saveDir().is_file(): modified.save()
        return modified

    # ================================================================
    @classmethod
    def luminanceCalibrationSettings(cls):
        """Edit how the luminance calibration runs in pgl.luminanceCalibrationLauncher(): gray levels, repeats and validations. Cancel saves nothing."""
        return cls._editCalibrationSettings("luminance")

    # ================================================================
    @classmethod
    def spectrumCalibrationSettings(cls):
        """Edit how the spectrum calibration runs in pgl.luminanceCalibrationLauncher(): channel ramps and color validations. Cancel saves nothing."""
        return cls._editCalibrationSettings("spectrum")

    # ================================================================
    @classmethod
    def temporalCalibrationSettings(cls):
        """Edit how the temporal calibration runs in pgl.temporalCalibrationLauncher(): photodiode input, scan rate, repeats and validations. Cancel saves nothing."""
        return cls._editCalibrationSettings("temporal")

    # ================================================================
    @classmethod
    def luminanceCalibrationLauncher(cls, displayName=None, device=None):
        """
        Open a dialog to run the luminance and spectrum calibrations of a display, like
        pgl.launcher() for experiments. At the top is the display to calibrate (each
        connected display of pgl.displaySettings()), then buttons for the luminance, spectrum
        and photometer settings. Choose the photometer or spectroradiometer and Connect it
        (green until connected), then run the luminance and spectrum calibration, the
        luminance calibration alone or the spectrum calibration alone (green once the device
        is connected). Each calibration runs here, in this process, with what it prints (and
        its plots) in a window that shows the calibration, display and device at the top and
        has a Cancel button (it stops after the current measurement). Once a calibration has
        been run, its Display button shows the display's latest one as Display settings does,
        with a button for each of its validations. The dialog reopens after each, until Close
        is pressed. Display settings (pgl.displaySettings()) opens it with its Calibrate
        luminance and spectrum button; pgl.temporalCalibrationLauncher() runs the temporal
        calibration.

        Calibrations open the display with the default PGL settings (pglSettings()) and that
        display's settings: its resolution and refresh rate, and are saved with the display
        (which then uses its latest calibration).

        Args:
            displayName (str, optional): the display to start with (e.g. "retina"); None starts
                with the first connected display (the windowed one only if no other is)
            device (str, optional): the device to start with (e.g. "PR650"); None starts with
                the default device of pgl.calibrationDeviceSettings()

        Returns:
            pglDisplayCalibration: the calibration object, with the device that was connected
            (still open), or None if the dialog could not open

        Example:
            c = pgl.luminanceCalibrationLauncher(displayName="retina")
        """
        from .pglCalibration import pglDisplayCalibration, pglLuminanceCalibrationDevice, pglLuminanceCalibrationDeviceDebug
        from ._graphics import pgl

        displayNames = cls._calibrationDisplayNames(displayName)
        if displayNames is None: return None
        chosenDisplay = displayName or displayNames[0]

        # the devices: each implemented one (the default first), and one that needs no hardware
        devices = {}
        deviceClasses = {deviceClass.__name__: deviceClass for deviceClass in pglLuminanceCalibrationDevice.implementedDevices()}
        for deviceSettings in cls.getCalibrationDeviceSettings(returnSettingsList=True) or []:
            deviceClass = deviceClasses.get(deviceSettings.deviceClass)
            devices[deviceSettings.name] = {"description": deviceSettings.description or deviceSettings.name,
                                            "kind": "spectroradiometer" if getattr(deviceClass, "supportsSpectrum", False) else "photometer",
                                            "chromaticity": bool(getattr(deviceClass, "supportsChromaticity", False))}
        simulated = pglLuminanceCalibrationLauncher.SIMULATED
        devices[simulated] = {"description": simulated, "kind": "simulated device", "chromaticity": True}
        if device is not None and device not in devices:
            pglMessages.warning(f"There is no calibration device named {device}. Devices: {', '.join(devices)}.")
            return None
        chosenDevice = device or next(iter(devices))

        calibration = pglDisplayCalibration(pgl())
        connectedDevice = None
        # the log window of the last calibration, closed with the dialog
        logs = []
        # the kinds of calibration run here for each display (their Display buttons turn green)
        calibrated = {}

        while True:
            # a fresh dialog each time, so no button starts pressed, keeping the choices made
            launcher = pglLuminanceCalibrationLauncher()
            launcher.display = [chosenDisplay] + [name for name in displayNames if name != chosenDisplay]
            launcher.device = [chosenDevice] + [name for name in devices if name != chosenDevice]
            launcher.devices = devices
            launcher.connectedDevice = connectedDevice or ""
            launcher.calibrated = {name: sorted(kinds) for name, kinds in calibrated.items()}
            choice = pglDialogs.traitsDialog(launcher, width=440)
            action = choice.getPressedButton() if isinstance(choice, pglLuminanceCalibrationLauncher) else None
            if action is None:
                for log in logs: log.close()
                return calibration
            if choice.display: chosenDisplay = choice.display[0]
            if choice.device: chosenDevice = choice.device[0]

            # settings dialogs
            if action in ("luminanceCalibrationSettings", "spectrumCalibrationSettings", "calibrationDeviceSettings"):
                getattr(cls, action)()
                continue

            # connect the device chosen (closing one connected before)
            if action == "connectDevice":
                previous = calibration.luminanceCalibrationDevice
                if previous is not None and hasattr(previous, "close"):
                    try: previous.close()
                    except Exception as error: pglMessages.warning(f"Could not close the {connectedDevice}: {pglMessages.formatError(error)}", level=1)
                connectedDevice = None
                deviceObject = pglLuminanceCalibrationDeviceDebug() if chosenDevice == simulated else chosenDevice
                if calibration.addLuminanceCalibrationDevice(deviceObject) and calibration.luminanceCalibrationDevice is not None:
                    connectedDevice = chosenDevice
                    pglMessages.message(f"Connected to {devices[chosenDevice]['description']}.")
                else:
                    pglMessages.warning(f"Could not connect to the {chosenDevice}. Check it is on and connected (and its serial port, with Photometer settings), then Connect again.")
                continue

            # the calibrations
            if action in ("runLuminanceSpectrum", "runLuminance", "runSpectrum"):
                if cls._runCalibration(action, calibration, chosenDisplay, devices[chosenDevice]["description"], logs):
                    kinds = {"runLuminanceSpectrum": ("luminance", "spectrum"), "runLuminance": ("luminance",), "runSpectrum": ("spectrum",)}[action]
                    calibrated.setdefault(chosenDisplay, set()).update(kinds)
                continue

            # the latest calibration of the display, with its validations
            if action in ("showLuminanceCalibration", "showSpectrumCalibration"):
                cls._showLatestCalibration("luminance" if action == "showLuminanceCalibration" else "spectrum", chosenDisplay)
                continue
            pglMessages.warning(f"pglLuminanceCalibrationLauncher button {action} does nothing. Handle it in pglSettingsManager.luminanceCalibrationLauncher.", level=1)

    # ================================================================
    @classmethod
    def temporalCalibrationLauncher(cls, displayName=None):
        """
        Open a dialog to run the temporal calibration of a display, like pgl.launcher() for
        experiments. At the top is the display to calibrate (each connected display of
        pgl.displaySettings()), then a button for the temporal calibration settings.
        Initialize LabJack (green until connected), then run the temporal calibration with its
        validations, or watch the photodiode amplifier with the Oscilloscope. The calibration
        and its validations run here, in this process, one after another on the same open
        screen, with what they print (and their plots) in a window that shows the
        calibration, display and LabJack at the top and has a Cancel button. Once a temporal
        calibration has been run, Display temporal calibration shows the display's latest one
        as Display settings does, with a button for each of its validations. The dialog
        reopens after each, until Close is pressed. Display settings (pgl.displaySettings())
        opens it with its Calibrate temporal button; pgl.luminanceCalibrationLauncher() runs
        the luminance and spectrum calibrations.

        Calibrations open the display with the default PGL settings (pglSettings()) and that
        display's settings: its resolution and refresh rate, and are saved with the display
        (which then uses its latest calibration).

        Args:
            displayName (str, optional): the display to start with (e.g. "retina"); None starts
                with the first connected display (the windowed one only if no other is)

        Returns:
            pglDisplayCalibration: the calibration object, with the LabJack if it was
            connected (still open), or None if the dialog could not open

        Example:
            c = pgl.temporalCalibrationLauncher(displayName="retina")
        """
        from .pglCalibration import pglDisplayCalibration
        from ._graphics import pgl

        displayNames = cls._calibrationDisplayNames(displayName)
        if displayNames is None: return None
        chosenDisplay = displayName or displayNames[0]

        calibration = pglDisplayCalibration(pgl())
        labJack = None
        # the log window of the last calibration or Initialize LabJack, closed with the dialog
        logs = []
        # the displays a temporal calibration was run for here (their Display button turns green)
        calibrated = {}

        while True:
            # a fresh dialog each time, so no button starts pressed, keeping the choices made
            launcher = pglTemporalCalibrationLauncher()
            launcher.display = [chosenDisplay] + [name for name in displayNames if name != chosenDisplay]
            launcher.labJack = (getattr(labJack, "deviceDescription", None) or "LabJack") if labJack is not None else ""
            launcher.calibrated = {name: sorted(kinds) for name, kinds in calibrated.items()}
            choice = pglDialogs.traitsDialog(launcher, width=440)
            action = choice.getPressedButton() if isinstance(choice, pglTemporalCalibrationLauncher) else None
            if action is None:
                for log in logs: log.close()
                return calibration
            if choice.display: chosenDisplay = choice.display[0]

            if action == "temporalCalibrationSettings":
                cls.temporalCalibrationSettings()
                continue

            # the LabJack: records the photodiode (and is the digital IO device) for temporal calibrations
            if action == "connectLabJack":
                labJack = cls._connectCalibrationLabJack(calibration, chosenDisplay, logs) or labJack
                continue
            if action == "oscilloscope":
                temporal = cls.getCalibrationSettings("temporal")
                calibration.oscilloscope(temporal.photodiodeChannel, voltageRange=temporal.voltageRange)
                continue

            if action == "runTemporal":
                if cls._runCalibration(action, calibration, chosenDisplay, launcher.labJack, logs):
                    calibrated.setdefault(chosenDisplay, set()).add("temporal")
                continue

            if action == "showTemporalCalibration":
                cls._showLatestCalibration("temporal", chosenDisplay)
                continue
            pglMessages.warning(f"pglTemporalCalibrationLauncher button {action} does nothing. Handle it in pglSettingsManager.temporalCalibrationLauncher.", level=1)

    # ================================================================
    @classmethod
    def _calibrationDisplayNames(cls, displayName=None):
        """
        The displays the calibration launchers offer: those connected, with the windowed one
        (always connected, a window on the main screen, so rarely the one to calibrate) last.
        None, after a warning, if displayName is not one of them or none is connected.
        """
        displays = cls.getDisplaySettings()
        if displays is None: return None
        connected = [display for display in displays if display.currentDisplayNum >= 0]
        displayNames = [display.name for display in connected if display.uuid != "windowed"] + [display.name for display in connected if display.uuid == "windowed"]
        if displayName is not None and displayName not in displayNames:
            pglMessages.warning(f"Display {displayName} is not connected, so it can not be calibrated. Connected displays: {', '.join(displayNames) or 'none'}.")
            return None
        if not displayNames:
            pglMessages.warning("No display is connected to calibrate. Check pgl.displaySettings().")
            return None
        return displayNames

    # ================================================================
    @classmethod
    def _connectCalibrationLabJack(cls, calibration, displayName=None, logs=None):
        """
        Initialize LabJack of pgl.temporalCalibrationLauncher(): connect a LabJack as the calibration's
        digital IO and analog input device, with what it prints in a log window (kept in logs,
        a list, in place of the earlier one, so the launcher can close it). Returns the
        LabJack, or None if it could not connect.
        """
        from .pglDialog import pglLogWindow
        from .pglLabJack import pglLabJack
        log = pglLogWindow("pgl calibration: Initialize LabJack", avoidScreen=displayName)
        if logs is not None: logs[:] = [log]
        log.setInfo(device="LabJack")
        log.start()
        pglMessages.status("Connecting", key="state")
        try:
            device = pglLabJack()
            if getattr(device, "h", None) is None:
                pglMessages.warning("Could not connect to a LabJack. Check its USB cable (and that no other program has it open), then Initialize LabJack again.")
                pglMessages.status("Not connected", level=2, key="state")
                log.stop("LabJack not connected")
                return None
            calibration.addDigitalIODevice(device)
            calibration.addAnalogInputDevice(device)
            description = getattr(device, "deviceDescription", None) or "LabJack"
            pglMessages.message(f"Connected to {description}.")
            log.setInfo(device=description)
            pglMessages.status("Connected", key="state")
            log.stop(f"{description} connected")
            return device
        except Exception as error:
            pglMessages.warning(f"Could not connect to a LabJack: {pglMessages.formatError(error)}. Check its USB cable (and that no other program has it open), then Initialize LabJack again.", wrapText=False)
            pglMessages.status("Failed", level=2, key="state")
            log.stop("LabJack not connected")
            return None
        except BaseException:
            log.stop("Interrupted")
            raise

    # ================================================================
    @classmethod
    def _calibrationSettings(cls, displayName):
        """The PGL settings calibrations of displayName open it with: the default settings, with that display (named after it)"""
        settings = cls.getSettings(displayName=displayName)
        if settings is not None: settings.name = displayName
        return settings

    # ================================================================
    @classmethod
    def _runCalibration(cls, action, calibration, displayName, deviceDescription=None, logs=None):
        """
        Run one calibration of a calibration launcher (action is its button) on displayName,
        with what it prints (and its plots) in a log window that shows the calibration at the
        top and has a Cancel button (kept in logs, a list, in place of the earlier one, so the
        launcher can close it)
        """
        from .pglDialog import pglLogWindow
        from .pglKeyboardMouse import pglKeyboardMouse
        titles = {"runLuminanceSpectrum": "Luminance and spectrum calibration", "runLuminance": "Luminance calibration", "runSpectrum": "Spectrum calibration", "runTemporal": "Temporal calibration"}
        title = titles[action]

        # the end key (escape) aborts calibrations, which needs the Accessibility permission (macOS)
        if not pglKeyboardMouse.ensureAccessibilityPermission():
            pglMessages.message(f"The {title.lower()} was not run: keyboard input needs the Accessibility permission.")
            return False

        settings = cls._calibrationSettings(displayName)
        if settings is None:
            pglMessages.warning(f"The {title.lower()} was not run: could not make settings for display {displayName}. Check it in pgl.displaySettings().")
            return False
        # hide the mouse while the screen is open, as the calibration's settings say (the
        # luminance calibration's for both), so it is not over what is measured
        kind = {"runLuminanceSpectrum": "luminance", "runLuminance": "luminance", "runSpectrum": "spectrum", "runTemporal": "temporal"}[action]
        settings.hideCursor = bool(cls.getCalibrationSettings(kind).hideMouse)
        calibration.clearCancel()
        # the calibration's and validations' plots show in the window too
        log = pglLogWindow(f"pgl calibration: {title} of {displayName}", avoidScreen=displayName, onCancel=calibration.requestCancel, showFigures=True)
        if logs is not None: logs[:] = [log]
        log.setInfo(calibration=title, display=displayName, device=deviceDescription)
        log.start()
        pglMessages.status("Running", key="state")
        try:
            if action in ("runLuminanceSpectrum", "runLuminance"):
                luminance = cls.getCalibrationSettings("luminance").getKwargs()
                spectrum = cls.getCalibrationSettings("spectrum")
                withSpectrum = action == "runLuminanceSpectrum"
                calibration.calibrateLuminance(settings, runSpectrum=withSpectrum, runColorValidation=withSpectrum and spectrum.runColorValidation,
                                               runImageValidation=withSpectrum and spectrum.runImageValidation, nChannelSteps=spectrum.nChannelSteps,
                                               nChannelRepeats=spectrum.nChannelRepeats, nRepeatsColorValidation=spectrum.nRepeats, **luminance)
            elif action == "runSpectrum":
                calibration.calibrateSpectrum(settings, **cls.getCalibrationSettings("spectrum").getKwargs())
            else:
                cls._runTemporalCalibration(calibration, settings, cls.getCalibrationSettings("temporal"))
            cancelled = calibration.cancelRequested or calibration.aborted
            pglMessages.status("Cancelled" if cancelled else "Finished", level=1 if cancelled else 0, key="state")
            log.stop(f"{title} cancelled" if cancelled else f"{title} finished")
            return not cancelled
        except Exception as error:
            pglMessages.warning(f"The {title.lower()} failed: {pglMessages.formatError(error)}", wrapText=False)
            calibration.pgl.cleanUp()
            pglMessages.status("Failed", level=2, key="state")
            log.stop(f"{title} failed: {pglMessages.formatError(error)}")
            return False
        except BaseException:
            # e.g. interrupting the kernel: put stdout back before passing it on
            log.stop(f"{title} interrupted")
            raise
        finally:
            calibration.clearCancel()

    # ================================================================
    @classmethod
    def _showLatestCalibration(cls, calibrationType, displayName):
        """
        Display buttons of the calibration launchers: show the latest calibration of one type
        ("luminance", "spectrum" or "temporal") of displayName as Display settings does, its
        plot opened with a button for each of its views (its validations), in a dialog that
        can choose another of the display's calibrations and changes nothing
        """
        display = cls.getDisplaySettings(displayName)
        calibrationDir = cls.getDisplayDir(display) / calibrationType if display is not None else None
        names = [path.name for path in cls._listCalibrationDirs(calibrationDir)]
        if not names:
            pglMessages.warning(f"Display {displayName} has no saved {calibrationType} calibration to show.", level=1)
            return
        viewer = pglCalibrationViewer()
        viewer.displayName, viewer.calibrationType = displayName, calibrationType
        # the latest first, then the earlier ones, newest first
        viewer.calibration = list(reversed(names))
        pglDialogs.traitsDialog(viewer, width=520)

    # ================================================================
    @classmethod
    def _runTemporalCalibration(cls, calibration, settingsName, temporal):
        """
        The temporal calibration with settingsName (a name or pglSettings), then (if it found
        the display delay and was not cancelled) the validations its settings ask for, of this
        calibration (whichever is selected for the display), all on one open screen
        (pglDisplayCalibration.keepScreenOpen), closed as soon as the last of them has
        measured (before its analysis), or at the end. Each plot is shown when it
        is made (so a log window with showFigures shows it in order).
        """
        # the calibration and its validations run on the same screen, closed once the last one has measured
        steps = 1 + int(bool(temporal.runFlashValidation)) + int(bool(temporal.runSinusoidValidation))
        with calibration.keepScreenOpen(steps=steps):
            cls._runTemporalCalibrationSteps(calibration, settingsName, temporal)

    # ================================================================
    @classmethod
    def _runTemporalCalibrationSteps(cls, calibration, settingsName, temporal):
        """The steps of _runTemporalCalibration, which keeps the screen open between them."""
        import matplotlib.pyplot as plt
        photodiode = {"photodiodeChannel": temporal.photodiodeChannel, "scanRate": temporal.scanRate, "voltageRange": temporal.voltageRange}
        data = calibration.calibrateTemporal(settingsName, numRepeats=temporal.numRepeats, **photodiode)
        if calibration.cancelRequested or calibration.aborted: return
        if getattr(data, "analysisStatus", None) != "complete":
            if temporal.runFlashValidation or temporal.runSinusoidValidation:
                pglMessages.warning("The temporal calibration did not find the display delay, so its validations were not run.", level=1)
            return
        # its plot (calibrateTemporal has printed its report)
        if getattr(data, "analysisMethod", None) == "photodiodeThresholdRelativeToDrawablePresented":
            data.plotPresentationLatency()
            plt.show()
        calibrationName = data.getCalibrationName()
        if calibrationName is None:
            if temporal.runFlashValidation or temporal.runSinusoidValidation:
                pglMessages.warning("The temporal calibration was not saved, so its validations were not run.", level=1)
            return
        if temporal.runFlashValidation:
            calibration.validateTemporal(settingsName, nTrials=temporal.flashTrials, temporalCalibration=calibrationName, **photodiode)
            plt.show()
            if calibration.cancelRequested or calibration.aborted: return
        if temporal.runSinusoidValidation:
            calibration.validateTemporalSinusoid(settingsName, nRepeats=temporal.sinusoidRepeats, temporalCalibration=calibrationName, **photodiode)
            plt.show()


    ################################################################
    # Action runner settings: where pipeline runs run
    ################################################################
    # ================================================================
    @classmethod
    def getActionRunnerSettingsDir(cls):
        """Get the directory containing action runner settings (~/.pgl/actionRunners)."""
        settingsDir = cls.getPGLSettingsDir() / "actionRunners"
        settingsDir.mkdir(parents=True, exist_ok=True)
        return settingsDir

    # ================================================================
    @classmethod
    def getActionRunnerSettings(cls, settingsName=None, returnSettingsList=False):
        """
        Get action runner settings (pglActionRunnerSettings): where pipeline runs run.

        Args:
            settingsName: the name of the settings (ignoring case). None returns the default.
            returnSettingsList: return all of them, the default first

        Before any are saved, these are this computer (the default) and the
        database's server over SSH (pglActionRunnerSettings.starters), not saved
        until pgl.actionRunnerSettings() saves them.

        Returns:
            pglActionRunnerSettings (or a list), or None if there are none of that name.
        """
        from .pglActionRunner import pglActionRunnerSettings
        settingsList = []
        for settingsPath in sorted(cls.getActionRunnerSettingsDir().glob("*.json")):
            try:
                loaded = pglActionRunnerSettings.load(filename=settingsPath)
            except Exception as error:
                pglMessages.warning(f"Could not read action runner settings {settingsPath} ({error}). They are left out.", level=1)
                continue
            if isinstance(loaded, pglActionRunnerSettings): settingsList.append(loaded)
        if not settingsList: settingsList = pglActionRunnerSettings.starters()

        # exactly one default, first
        defaults = [settings for settings in settingsList if settings.isDefault]
        for settings in defaults[1:]: settings.isDefault = False
        if not defaults: settingsList[0].isDefault = True
        settingsList.sort(key=lambda settings: not settings.isDefault)

        if returnSettingsList: return settingsList
        if settingsName is None: return settingsList[0]
        for settings in settingsList:
            if settings.name.casefold() == str(settingsName).casefold(): return settings
        names = ", ".join(settings.name for settings in settingsList)
        pglMessages.warning(f"There are no action runner settings named {settingsName!r}. There are: {names}. Make them with pgl.actionRunnerSettings().")
        return None

    # ================================================================
    @classmethod
    def externalTools(cls, toolName=None, runnerName=None):
        """
        Show PGL's external tools (FreeSurfer, AFNI, MATLAB, ...) on an action runner (this computer,
        another computer over SSH, Sherlock or another Slurm cluster; chosen at the top), a button for each, colored by its
        state there (green: installed and verified; yellow: installed but not verified; gray: not
        installed), which opens that tool's dialog: its status there, and Install, Configure and
        Verify. The database viewer's External tools button opens it.

        Args:
            toolName (str, optional): open that tool's dialog directly (e.g. "freesurfer")
            runnerName (str, optional): the action runner (None: the default)
        """
        from .pglActionRunner import pglExternalToolSettings, pglExternalToolsList
        if toolName is not None: return pglExternalToolSettings.open(toolName, runnerName)
        pglExternalToolsList.open(runnerName)

    # ================================================================
    @classmethod
    def actionRunnerSettings(cls, settingsName=None):
        """
        Edit where pipeline runs run (action runners: this computer, another computer
        over SSH, Sherlock or another Slurm cluster), with Verify and Setup for each. Add, copy and remove
        them, and choose the default (the one the database viewer's Run on chooses
        first). Saved in ~/.pgl/actionRunners; Cancel saves nothing (but a password
        stored in the keychain stays stored).

        Args:
            settingsName (str, optional): the settings shown first
        """
        from .pglActionRunner import pglActionRunnerSettingsList
        savedSettings = cls.getActionRunnerSettings(returnSettingsList=True)
        if settingsName is not None: cls._moveToTop(savedSettings, name=settingsName)
        original = pglActionRunnerSettingsList(savedSettings)
        modified = pglDialogs.traitsDialog(original)
        if modified is None: return
        if not isinstance(modified, pglActionRunnerSettingsList):
            raise TypeError("Action runner editor returned an unexpected settings type")
        if not modified.settingsList:
            pglMessages.warning("At least one action runner is needed. No action runner settings were saved.")
            return

        # names must make different files
        filenames = set()
        for settings in modified.settingsList:
            fileName = pglStorage.makeValidFilename(settings.name).casefold()
            if not fileName or fileName in filenames:
                pglMessages.warning(f"Action runner names must be different, and usable as file names ({settings.name!r} is not). No action runner settings were saved.")
                return
            filenames.add(fileName)
        if sum(settings.isDefault for settings in modified.settingsList) != 1:
            for settings in modified.settingsList: settings.isDefault = settings is modified.settingsList[0]

        # the starters are new until saved, even if accepted unchanged
        if not any(cls.getActionRunnerSettingsDir().glob("*.json")): original.settingsList = []
        cls._saveModifiedSettings(modified, original)

##################################################
# used for inheritence
##################################################
class pglTraitSettings(HasTraits, pglSerialize):
    
    # all trait setttings should have a name field and a uuid
    name = Unicode("default", help="", visible=False, enabled=False)
    uuid = Unicode("", help="Universal unique identifier for this setting", visible=False, enabled=False)
    isDefault = Bool(False, help="Whether this is the default settings", visible=False, enabled=False)
    isSelected = Bool(False, help="Whether this settings is selected when used for multi-selection", visible=False, enabled=False)
    pglVersion = Unicode("", help="version number of pgl", visible=False, enabled=False)
    github = Unicode("", help="github revision number", visible=False, enabled=False)
    version = Unicode("1.0", help="version number of this tratilet", visible=False, enabled=False)
    
    # old class names that are no longer being used, which if they were serialized
    # will now load back into this type
    _oldSerializationNames = ["pglSettingsEditable"]
    
    # default uuid
    @default("uuid")
    def _default_uuid(self):
        return str(uuid.uuid4())

    @default("pglVersion")
    def _default_pglVersion(self):
        return pglInfo.version()
    
    @default("github")
    def _default_github(self):
        return pglInfo.getRepoRevision()
    
    
    def __eq__(self, other):
        '''
        Define equality as when the two traitlet settings share the same uuid
        '''
        
        if not isinstance(other, pglTraitSettings):
            return NotImplemented

        return self.uuid == other.uuid
    
    # traits shown (and printed) first, before those in class definition order, e.g. ("make",) to put a choice above name
    firstTraits = ()

    def _getOrderedTraits(self):
        """Return traits in class definition order (base classes first), those named in firstTraits before them."""
        ordered = OrderedDict()

        # Walk MRO from base class to subclass
        for cls in reversed(type(self).__mro__):
            for name, obj in cls.__dict__.items():
                if isinstance(obj, TraitType):
                    ordered[name] = obj

        for name in reversed(type(self).firstTraits):
            if name in ordered: ordered.move_to_end(name, last=False)
        return ordered

    def print(self, all=False):
        """
        Print traitlet settings.

        Parameters
        ----------
        all : bool, default=False
            If True, print all traits, including traits inherited from
            pglTraitSettings. If False, only print traits defined by the
            child class.
        """
        print(f"{self.__class__.__name__}:")
        print("-" * 40)

        for name, trait in self._getOrderedTraits().items():

            # skip private/internal traits
            if name.startswith("_"):
                continue

            # Unless all=True, skip traits defined by pglTraitSettings
            if not all and name in pglTraitSettings.__dict__:
                continue

            label = trait.metadata.get("traitDisplayName", name)
            value = getattr(self, name)

            print(f"{label:<30} {value}")

    def equals(self, other):
        '''
        Check for all traitlet field match between two settings
        '''
        if not isinstance(other, self.__class__):
            return False

        for name in self._getOrderedTraits():
            if not self._valueEquals(getattr(self, name), getattr(other, name)):
                return False

        return True


    def _valueEquals(self, a, b):
        # same object or simple equality
        if a is b:
            return True

        # nested settings objects
        if hasattr(a, "equals") and hasattr(b, "equals"):
            return a.equals(b)

        # lists / tuples
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                return False

            return all(self._valueEquals(x, y) for x, y in zip(a, b))

        # dictionaries if you use them
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                return False

            return all(self._valueEquals(a[k], b[k]) for k in a)

        # numpy arrays
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            return np.array_equal(a, b)

        # fallback
        return a == b
    
    def extractAsDataFrameColumn(self):
        """Return named scalar components for behavioral extraction.

        Subclasses may return a dictionary whose keys are camelCaps component
        names and whose values are numeric, Boolean, string, or None.

        The default explicitly marks this object as unsupported.
        This is an analysis projection, not a serialization method.
        """
        return "unsupported"
    
    ################################################################
    # validateSettings
    ################################################################
    def validateSettings(self):
        """
        Validate traits using member-function callbacks named in metadata.

        Example:
            polygonCoordinates = Unicode(
                "",
                validate="validatePolygonCoordinates"
            )

        The callback receives the current value and returns True when valid,
        False otherwise. Invalid values are reset to their trait defaults.

        Visits all nested settings, including unselected list entries.

        Returns:
            bool: True if no values needed resetting, False otherwise.
        """
        visited = set()
        allValid = True

        def validateValue(value, path):
            nonlocal allValid

            # Traverse settings and containers, not arbitrary runtime attributes.
            if not isinstance(value, (HasTraits, list, tuple, dict)): return

            objectID = id(value)
            if objectID in visited: return
            visited.add(objectID)

            if isinstance(value, HasTraits):
                settingsName = getattr(value, "name", "")
                objectPath = f"{path} ({settingsName})" if settingsName else path

                # Preserve definition order where available.
                getOrderedTraits = getattr(value, "_getOrderedTraits", None)
                traits = getOrderedTraits() if callable(getOrderedTraits) else value.traits()

                for traitName, trait in traits.items():
                    fieldPath = f"{objectPath}.{traitName}"
                    callbackName = trait.metadata.get("validate")
                    traitValue = getattr(value, traitName)

                    if callbackName:
                        # A missing or failing callback is also a validation
                        # failure, but must not interrupt the dialog.
                        try:
                            callback = getattr(value, callbackName, None)
                            valid = callable(callback) and bool(callback(traitValue))
                        except Exception:
                            valid = False

                        if not valid:
                            allValid = False

                            try:
                                # Copy mutable defaults so settings do not share
                                # lists or nested default objects.
                                defaultValue = deepcopy(value.trait_defaults(traitName))
                                setattr(value, traitName, defaultValue)
                                pglMessages.warning(
                                    f"{fieldPath}: invalid value; reset to its default."
                                )
                            except Exception:
                                pglMessages.warning(
                                    f"{fieldPath}: invalid value; could not restore its default."
                                )

                    # Read again because validation may have reset the trait.
                    validateValue(getattr(value, traitName), fieldPath)

            elif isinstance(value, dict):
                for key, child in value.items():
                    validateValue(child, f"{path}[{key!r}]")

            else:
                for index, child in enumerate(value):
                    validateValue(child, f"{path}[{index}]")

        validateValue(self, type(self).__name__)
        return allValid

##################################################
# LabJack acquisition settings
##################################################
class pglLabJackSettings(pglTraitSettings):
    """Named T7 digital-trigger configuration, without live hardware state."""

    clockCalibrationDurationMs = Int(50, min=1, traitDisplayName="Clock calibration duration (ms)", help="Target duration in milliseconds for connection-startup clock observations. 50 ms is provisional. Quality checks may reject the collection; an in-flight native read is not interrupted at the target duration.")

    # ================================================================
    def getClockCalibrationConfig(self):
        """Validated constructor arguments in seconds; no mutation or profile writes."""
        value = self.clockCalibrationDurationMs
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError("clockCalibrationDurationMs must be a positive whole number of milliseconds.")
        return {"clockCalibrationDuration": int(value) / 1000.0}

    # ================================================================
    # Presets and runs saved before these fields were in milliseconds
    # store seconds under the old names, and may carry the removed
    # volume-trigger repair settings.
    _legacySecondsFields = {"clockCalibrationDuration": "clockCalibrationDurationMs", "streamRestartDelay": "streamRestartDelayMs"}
    _removedFields = ("repairMissingVolumeTriggers", "volumeTriggerMedianWindow", "volumeTriggerMinIntervals")

    @classmethod
    def migrateLegacyFields(cls, data):
        """Return (data, changed): old seconds fields as milliseconds, removed fields dropped."""
        migrated = dict(data)
        changed = False
        for oldName, newName in cls._legacySecondsFields.items():
            if oldName not in migrated: continue
            seconds = migrated.pop(oldName)
            changed = True
            if newName not in migrated and seconds is not None: migrated[newName] = int(round(float(seconds) * 1000))
        for oldName in cls._removedFields:
            if oldName in migrated:
                migrated.pop(oldName)
                changed = True
        return migrated, changed

    # ================================================================
    def updateTraitsFromDict(self, data, filename=None, typeConverter=None):
        """Restore settings, converting fields saved by older PGL versions."""
        if isinstance(data, dict): data, _ = self.migrateLegacyFields(data)
        return super().updateTraitsFromDict(data, filename=filename, typeConverter=typeConverter)


    name = Unicode("New LabJack", help="Name of this LabJack preset")
    volumeTriggerChannel = Unicode("FIO0", traitDisplayName="Volume trigger channel", help="Physical scanner-trigger input: FIO0–FIO7 or CIO0–CIO3, including corresponding DIO aliases. Counter verification currently supports CIO1 only.", validate="validateVolumeTriggerChannel")
    volumeTriggerEdge = List(Unicode(), default_value=["rising", "falling"], traitDisplayName="Volume trigger edge", help="Selected edge is first. Counter verification currently requires rising; falling remains available with verification disabled.", validate="validateVolumeTriggerEdge")
    scanRate = Int(30000, min=1, max=100000, traitDisplayName="Scan rate (Hz)", stepValues=[1000, 2000, 5000, 10000, 20000, 30000, 50000, 100000], help="Requested scans per second. T7 supports up to 100000 samples/s aggregate. Counter verification streams three addresses, limiting the scan rate to approximately 33333 scans/s; higher choices require verification disabled and a compatible stream configuration. The rate is never silently reduced.", validate="validateScanRate")
    scansPerRead = Int(1000, min=1, traitDisplayName="Scans per read", help="Scans returned per read. Nominal batch duration is scansPerRead / scanRate seconds.", validate="validateScansPerRead")
    streamBufferSizeBytes = Int(32768, min=4096, max=32768, traitDisplayName="Stream buffer (bytes)", stepValues=[4096, 8192, 16384, 32768], help="T7 device buffer: 4096, 8192, 16384, or 32768 bytes. More buffering does not fix sustained overload.", validate="validateStreamBufferSizeBytes")
    autoRestartOnStreamOverflow = Bool(True, traitDisplayName="Automatically restart stream", help="Restart after recognized returned stream-discontinuity markers. Preserve diagnostics and start a new timing segment. Currently does not recover native LJM read exceptions. Independent of counter verification.", validate="validateBoolean")
    maxStreamRestartAttempts = Int(3, min=1, traitDisplayName="Restart attempts per occurrence", help="Maximum restart attempts for each discontinuity. Retries require confirmed stopped-stream ownership; unsafe failures stop sooner.", validate="validateScansPerRead")
    streamRestartDelayMs = Int(50, min=0, traitDisplayName="Restart delay (ms)", help="Delay in milliseconds before each restart attempt. A stop or close request cancels recovery.", validate="validateStreamRestartDelay")
    verifyTriggerCounter = Bool(False, traitDisplayName="Time triggers with hardware counter", help="Count rising edges with the CIO1 hardware counter and time each trigger at the sample where the count rises, so pulses shorter than the sample interval (e.g. 10 us) are still caught and timed to one sample. Requires CIO1/rising and at most about 33333 scans/s (three stream addresses). Off: triggers come from sampled line states.", validate="validateBoolean")
    ################################################################
    # Canonical physical input naming
    ################################################################
    @staticmethod
    def normalizeVolumeTriggerChannel(value):
        """Return a supported canonical input name, or raise ValueError."""
        if not isinstance(value, str):
            raise ValueError("Volume trigger channel must be a physical pin name")

        match = re.fullmatch(r"(FIO|CIO|DIO)([0-9]+)", value.strip().upper())
        if match is None:
            raise ValueError(f"Invalid LabJack input name: {value!r}")

        group, index = match.group(1), int(match.group(2))

        if group == "FIO" and 0 <= index <= 7: return f"FIO{index}"
        if group == "CIO" and 0 <= index <= 3: return f"CIO{index}"
        if group == "DIO" and 0 <= index <= 7: return f"FIO{index}"
        if group == "DIO" and 16 <= index <= 19: return f"CIO{index - 16}"

        raise ValueError(
            f"Unsupported LabJack digital input: {value!r}. "
            "Use FIO0–FIO7 or CIO0–CIO3, or their supported DIO aliases."
        )

    ################################################################
    # Dialog validation callbacks
    ################################################################
    def validateVolumeTriggerChannel(self, value):
        try:
            self.normalizeVolumeTriggerChannel(value)
            return True
        except (TypeError, ValueError):
            return False

    def validateVolumeTriggerEdge(self, value):
        # The dialog keeps the selected edge first.
        return (
            isinstance(value, list)
            and 1 <= len(value) <= 2
            and all(isinstance(edge, str) and edge in ("rising", "falling") for edge in value)
            and len(set(value)) == len(value)
        )

    def validateScanRate(self, value):
        if isinstance(value, (bool, np.bool_)): return False
        try:
            return bool(np.isfinite(value) and 0 < value <= 100000)
        except (TypeError, ValueError):
            return False

    def validateScansPerRead(self, value):
        return (
            not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, np.integer))
            and value > 0
        )

    def validateStreamBufferSizeBytes(self, value):
        return (
            not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, np.integer))
            and value in (4096, 8192, 16384, 32768)
        )

    def validateBoolean(self, value):
        return type(value) is bool

    def validateStreamRestartDelay(self, value):
        # Whole milliseconds, zero or more.
        return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer)) and value >= 0

    ################################################################
    # Validate without silently resetting acquisition values
    ################################################################
    def getDigitalReadConfig(self):
        """
        Return independent, validated acquisition arguments.

        Individual setting validation is separate from the driver's combined
        hardware-capability validation. This permits editing/loading a preset
        without silently changing its source or disabling verification.

        startDigitalRead() rejects unsupported pin/edge/rate combinations
        before configuring hardware.
        """
        checks = (
            ("volumeTriggerChannel", self.validateVolumeTriggerChannel),
            ("volumeTriggerEdge", self.validateVolumeTriggerEdge),
            ("scanRate", self.validateScanRate),
            ("scansPerRead", self.validateScansPerRead),
            ("streamBufferSizeBytes", self.validateStreamBufferSizeBytes),
            ("verifyTriggerCounter", self.validateBoolean),
            ("autoRestartOnStreamOverflow", self.validateBoolean),
            ("maxStreamRestartAttempts", self.validateScansPerRead),
            ("streamRestartDelayMs", self.validateStreamRestartDelay),
        )

        for fieldName, validator in checks:
            value = getattr(self, fieldName)
            if not validator(value):
                raise ValueError(
                    f"LabJack preset {self.name!r}: invalid {fieldName}: {value!r}"
                )

        return {
            "channels": self.normalizeVolumeTriggerChannel(self.volumeTriggerChannel),
            "edge": self.volumeTriggerEdge[0],
            "scanRate": float(self.scanRate),
            "scansPerRead": int(self.scansPerRead),
            "streamBufferSizeBytes": int(self.streamBufferSizeBytes),
            "verifyTriggerCounter": self.verifyTriggerCounter,
            "autoRestartOnStreamOverflow": self.autoRestartOnStreamOverflow,
            "maxStreamRestartAttempts": int(self.maxStreamRestartAttempts),
            "streamRestartDelay": int(self.streamRestartDelayMs) / 1000.0,
        }

    ################################################################
    # Persistence
    ################################################################
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        """Save a validated preset using the existing JSON serializer."""
        self.getDigitalReadConfig()
        self.getClockCalibrationConfig()
        if filename is None: filename = self.saveDir()
        return super().save(
            filename=filename,
            filesystem=filesystem,
            filesystemPrefix=filesystemPrefix,
        )

    def saveDir(self):
        """Return the named preset's JSON path."""
        filename = pglStorage.makeValidFilename(self.name)
        if not filename or filename.casefold() == "none":
            raise ValueError("LabJack presets require a filename-compatible name other than 'None'")
        return pglSettingsManager.getLabJackSettingsDir() / f"{filename}.json"


    analogChannels = List(
        Unicode(), default_value=["AIN0", "AIN1", "AIN2"],
        help="Analog scan order used for temporal calibration; no channels are substituted."
    )
    analogScanRate = Float(
        1500.0, help="Requested analog scans per second; actual returned rate is retained."
    )
    analogScansPerRead = Int(
        1500, help="Analog scans returned per stream read."
    )
    analogVoltageRange = Float(
        10.0, help="Analog input range: 10, 1, 0.1, or 0.01 volts."
    )

    def getAnalogReadConfig(self):
        """Return validated analog options without changing or saving the preset."""
        channels = list(self.analogChannels)
        if (
            not channels
            or any(
                not isinstance(channel, str)
                or re.fullmatch(r"AIN[0-9]+", channel) is None
                for channel in channels
            )
            or len(channels) != len(set(channels))
        ):
            raise ValueError("analogChannels must contain distinct explicit AIN names.")

        rate = self.analogScanRate
        count = self.analogScansPerRead
        voltageRange = self.analogVoltageRange
        if isinstance(rate, (bool, np.bool_)) or not np.isfinite(rate) or rate <= 0:
            raise ValueError("analogScanRate must be positive and finite.")
        if (
            isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer)) or count <= 0
        ):
            raise ValueError("analogScansPerRead must be a positive integer.")
        if (
            isinstance(voltageRange, (bool, np.bool_))
            or voltageRange not in (10.0, 1.0, 0.1, 0.01)
        ):
            raise ValueError("Unsupported analogVoltageRange.")
        if len(channels) * rate > 100000:
            raise ValueError(
                "Analog request exceeds 100000 aggregate samples/s. "
                "The rate was not changed."
            )
        return {
            "channels": channels,
            "scanRate": float(rate),
            "scansPerRead": int(count),
            "voltageRange": float(voltageRange),
        }


##################################################
# LabJack preset editor
##################################################
class pglLabJackSettingsList(pglTraitSettings):
    settingsList = List(
        Instance(pglLabJackSettings),
        buttons=True,
        setDefault=True,
        settingsListKey="name",
        traitDisplayName="Choose LabJack preset",
        help=(
            "Add, copy, delete, and edit LabJack acquisition presets. "
            "The explicitly marked default is used when no preset is selected."
        ),
    )

    def __init__(self, settingsList=None):
        super().__init__()

        # Empty storage creates only an editor draft. Cancel must not save it.
        self.settingsList = (
            list(settingsList)
            if settingsList
            else [pglLabJackSettings(name="Default LabJack", isDefault=True)]
        )

##################################################
# DATAPixx settings
##################################################
class pglDatapixxSettings(pglTraitSettings):
    """Named DATAPixx settings, chosen in pgl.settings() (DigitalIO settings) and edited with pgl.datapixxSettings().
    None are needed yet beyond its name: settings the DATAPixx uses are added here."""
    name = Unicode("New DATAPixx", help="Name of these DATAPixx settings")

    # ================================================================
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        """Save these settings, by default to their own file (saveDir)."""
        if filename is None: filename = self.saveDir()
        return super().save(filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix)

    # ================================================================
    def saveDir(self):
        """Return these settings' JSON path."""
        filename = pglStorage.makeValidFilename(self.name)
        if not filename or filename.casefold() == "none":
            raise ValueError("DATAPixx settings need a filename-compatible name other than 'None'")
        return pglSettingsManager.getDatapixxSettingsDir() / f"{filename}.json"


##################################################
# DATAPixx settings editor
##################################################
class pglDatapixxSettingsList(pglTraitSettings):
    settingsList = List(Instance(pglDatapixxSettings), buttons=True, setDefault=True, settingsListKey="name", traitDisplayName="Choose DATAPixx settings",
                        help="Add, copy, delete, and edit DATAPixx settings. The default is used when settings have none chosen.")

    def __init__(self, settingsList=None):
        super().__init__()
        # empty storage creates only an editor draft: Cancel must not save it
        self.settingsList = list(settingsList) if settingsList else [pglDatapixxSettings(name="Default DATAPixx", isDefault=True)]


##################################################
# Test volume triggers settings
##################################################
class pglTestVolumeTriggersSettings(pglTraitSettings):
    """Named settings of the simulated scanner volume triggers (pglTestVolumeTriggers, "Test volume triggers" under
    digitalIO in pgl.settings()): when the first volume comes, the TR between volumes and how many there are. Save one
    for each kind of scan (e.g. retinotopy); chosen with DigitalIO settings in pgl.settings(), edited with
    pgl.testVolumeTriggersSettings()."""
    name = Unicode("New test volume triggers", help="Name of these test volume triggers settings, e.g. the scan they simulate (Retinotopy)")
    delay = Float(0.0, min=0.0, traitDisplayName="Delay (s)", help="Seconds from the run starting (as it begins waiting for volume triggers) to the first volume trigger")
    tr = Float(2.0, min=0.001, traitDisplayName="TR (s)", help="Repetition time: seconds from each volume trigger to the next, exactly")
    nVolumes = Int(100, min=1, traitDisplayName="Volumes", help="How many volume triggers there are. The run goes on after the last one until it ends")

    # ================================================================
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        """Save these settings, by default to their own file (saveDir)."""
        if filename is None: filename = self.saveDir()
        return super().save(filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix)

    # ================================================================
    def saveDir(self):
        """Return these settings' JSON path."""
        filename = pglStorage.makeValidFilename(self.name)
        if not filename or filename.casefold() == "none":
            raise ValueError("Test volume triggers settings need a filename-compatible name other than 'None'")
        return pglSettingsManager.getTestVolumeTriggersSettingsDir() / f"{filename}.json"


##################################################
# Test volume triggers settings editor
##################################################
class pglTestVolumeTriggersSettingsList(pglTraitSettings):
    settingsList = List(Instance(pglTestVolumeTriggersSettings), buttons=True, setDefault=True, settingsListKey="name", traitDisplayName="Choose test volume triggers",
                        help="Add, copy, delete, and edit test volume triggers settings (e.g. one for each kind of scan). The default is used when settings have none chosen.")

    def __init__(self, settingsList=None):
        super().__init__()
        # empty storage creates only an editor draft: Cancel must not save it
        self.settingsList = list(settingsList) if settingsList else [pglTestVolumeTriggersSettings(name="Default test volume triggers", isDefault=True)]


##################################################
# The settings of each digitalIO device chosen
##################################################
class pglDigitalIOSettings(pglTraitSettings):
    """
    Which saved settings each digitalIO device chosen in pglSettings uses (pgl.settings(), DigitalIO settings):
    for each device chosen, its saved settings, the one used first, with a button below to add or edit them.
    Only the devices chosen are shown (useLabJack, useDatapixx, useTestVolumeTriggers). More digitalIO devices are added the same way.
    """
    useLabJack = Bool(False, visible=False, help="Whether a LabJack is chosen under digitalIO (its settings are shown)")
    labJack = List(Instance(pglLabJackSettings), settingsListKey="name", highlightSelector=False, hideAll=True, section="LabJack", traitDisplayName="use settings", contingentOn="useLabJack", contingentHide=True,
                   help="The LabJack settings these settings use (for trigger acquisition: select LabJack digital trigger under digitalIO). Add or edit them with LabJack settings below.")
    editLabJack = Bool(False, isButton=True, clickFunction="editLabJackSettings", traitDisplayName="LabJack settings", contingentOn="useLabJack", contingentHide=True,
                       help="Add, copy, delete and edit the LabJack settings (pgl.labJackSettings()). They are saved when you click OK there.")
    useDatapixx = Bool(False, visible=False, help="Whether a DATAPixx is chosen under digitalIO (its settings are shown)")
    datapixx = List(Instance(pglDatapixxSettings), settingsListKey="name", highlightSelector=False, hideAll=True, section="DATAPixx", traitDisplayName="use settings", contingentOn="useDatapixx", contingentHide=True,
                    help="The DATAPixx settings these settings use. Add or edit them with DATAPixx settings below.")
    editDatapixx = Bool(False, isButton=True, clickFunction="editDatapixxSettings", traitDisplayName="DATAPixx settings", contingentOn="useDatapixx", contingentHide=True,
                        help="Add, copy, delete and edit the DATAPixx settings (pgl.datapixxSettings()). They are saved when you click OK there.")
    useTestVolumeTriggers = Bool(False, visible=False, help="Whether Test volume triggers is chosen under digitalIO (its settings are shown)")
    testVolumeTriggers = List(Instance(pglTestVolumeTriggersSettings), settingsListKey="name", highlightSelector=False, hideAll=True, section="Test volume triggers", traitDisplayName="use settings",
                              contingentOn="useTestVolumeTriggers", contingentHide=True, help="The test volume triggers settings these settings use (delay, TR and number of volumes). Add or edit them with Test volume triggers settings below.")
    editTestVolumeTriggers = Bool(False, isButton=True, clickFunction="editTestVolumeTriggersSettings", traitDisplayName="Test volume triggers settings", contingentOn="useTestVolumeTriggers", contingentHide=True,
                                  help="Add, copy, delete and edit the test volume triggers settings (pgl.testVolumeTriggersSettings()), e.g. one for each kind of scan. They are saved when you click OK there.")

    # ================================================================
    def editLabJackSettings(self):
        """Edit the LabJack settings, the one used first; then choose from them as saved (True: the dialog shows them again)."""
        try:
            pglSettingsManager.labJackSettings(settings=self)
            self.labJack = pglSettingsManager._chosenFirst(pglSettingsManager.getLabJackSettings(returnSettingsList=True), self.labJack[0] if self.labJack else None, "LabJack")
        except Exception as error:
            pglMessages.warning(f"Could not edit the LabJack settings. Error {type(error).__name__}: {error}")
        return True

    # ================================================================
    def editDatapixxSettings(self):
        """Edit the DATAPixx settings, the one used first; then choose from them as saved (True: the dialog shows them again)."""
        try:
            pglSettingsManager.datapixxSettings(settings=self)
            self.datapixx = pglSettingsManager._chosenFirst(pglSettingsManager.getDatapixxSettings(returnSettingsList=True), self.datapixx[0] if self.datapixx else None, "DATAPixx")
        except Exception as error:
            pglMessages.warning(f"Could not edit the DATAPixx settings. Error {type(error).__name__}: {error}")
        return True

    # ================================================================
    def editTestVolumeTriggersSettings(self):
        """Edit the test volume triggers settings, the one used first; then choose from them as saved (True: the dialog shows them again)."""
        try:
            pglSettingsManager.testVolumeTriggersSettings(settings=self)
            self.testVolumeTriggers = pglSettingsManager._chosenFirst(pglSettingsManager.getTestVolumeTriggersSettings(returnSettingsList=True),
                                                                      self.testVolumeTriggers[0] if self.testVolumeTriggers else None, "test volume triggers")
        except Exception as error:
            pglMessages.warning(f"Could not edit the test volume triggers settings. Error {type(error).__name__}: {error}")
        return True


##################################################
# Calibration device (photometer) settings
##################################################
class pglCalibrationDeviceSettings(pglTraitSettings):
    """
    Settings for one implemented luminance calibration device (photometer).
    There is one entry per implemented device; the default one is used when
    a calibration does not name a device.
    """
    deviceClass = Unicode("", visible=False, enabled=False, help="Name of the pglLuminanceCalibrationDevice subclass that runs this device")
    description = Unicode("", traitDisplayName="Device", enabled=False, help="The photometer these settings are for")
    port = Unicode("", hasSetButton=True, buttonFunction="discoverPort", buttonLabel="discover", traitDisplayName="Serial port", help="Serial port the device is connected to. USB-serial ports often change name, so click discover to check the port is still there and choose it again. When a calibration starts, a saved port that is still present on the same adapter is used without asking; otherwise you are asked to choose.")
    portIdentity = Dict(visible=False, enabled=False, help="USB vendor, product, serial number and description of the adapter last used, so it can be found again when its port name changes")
    hasMeasurementOptions = Bool(False, visible=False, enabled=False, help="Whether this device uses the integration time and average count settings")
    integrationTimeMs = Int(0, min=0, max=6000, traitDisplayName="Integration time (ms)", contingentOn="hasMeasurementOptions", help="Measurement integration time in milliseconds. 0 lets the device choose (adaptive); otherwise 10-6000 ms.")
    averageCount = Int(1, min=1, max=99, traitDisplayName="Average count", contingentOn="hasMeasurementOptions", help="Number of measurements the device averages for each reading (1-99).")
    hasRemoteModeDelay = Bool(False, visible=False, enabled=False, help="Whether this device enters remote mode only if its first command arrives a set time after power on (PR650)")
    remoteModeDelay = Float(2.75, min=0.25, max=10.0, traitDisplayName="Remote mode delay (s)", contingentOn="hasRemoteModeDelay", help="Seconds from clicking that the PR650 is being turned on to its first command. Too early puts it in XFER mode (it then answers NAK), too late leaves it in local mode (Press MEASURE). Adjusted by the connect dialog and saved when it changes.")

    # ================================================================
    def discoverPort(self):
        """Ask the user to choose this device's serial port, best guess first. Returns the port (unchanged on cancel)."""
        from ._pglComm import pglSerial
        portInfo = pglSerial.discoverPort(preferredPort=self.port, preferredIdentity=self.portIdentity, title=f"Choose serial port for {self.name}")
        if portInfo is None: return self.port
        self.portIdentity = pglSerial.portIdentity(portInfo)
        return portInfo["device"]

    # ================================================================
    def findSavedPort(self):
        """
        Return the saved port if it is still present and on the same adapter
        that was used last time, otherwise None.
        """
        from ._pglComm import pglSerial
        if not self.port: return None
        for portInfo in pglSerial.listPorts():
            if portInfo["device"] != self.port: continue
            identity = pglSerial.portIdentity(portInfo)
            # an adapter that was never recorded cannot be checked, so accept the path
            if not self.portIdentity: return self.port
            if identity.get("vid") == self.portIdentity.get("vid") and identity.get("pid") == self.portIdentity.get("pid"): return self.port
        return None

    # ================================================================
    def saveDir(self):
        """Return this device's settings JSON path."""
        filename = pglStorage.makeValidFilename(self.name)
        if not filename or filename.casefold() == "none":
            raise ValueError("Calibration device settings require a filename-compatible name other than 'None'")
        return pglSettingsManager.getCalibrationDeviceSettingsDir() / f"{filename}.json"

    # ================================================================
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        """Save the device settings to the calibration device settings directory."""
        if filename is None: filename = self.saveDir()
        return super().save(filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix)


class pglCalibrationDeviceSettingsList(pglTraitSettings):
    # devices are fixed by what is implemented, so no new / copy / delete buttons
    settingsList = List(Instance(pglCalibrationDeviceSettings), buttons=False, setDefault=True, hideKey=True, settingsListKey="name", traitDisplayName="Calibration device", help="Choose a photometer to edit its settings. The default device is used when a calibration does not name one.")

    def __init__(self, settingsList=None):
        super().__init__()
        self.settingsList = list(settingsList) if settingsList else []


##################################################
# Calibration settings: how each kind of calibration runs (the calibration launchers)
##################################################
class pglDatabaseViewerSettings(pglTraitSettings):
    """
    How the database viewer looks and works for you: the colors of the QA marks on session boxes,
    and the code editor code and notebooks open in (codeEditor: VS Code unless you choose another).
    Each person's own, in ~/.pgl/databaseViewer.json; the viewer's Viewer settings button
    edits them (pgl.databaseViewerSettings()).
    """
    dialogTitle = "Viewer settings"
    # where the code editor is (an application, or elsewhere a command line tool): pglDialogs.codeEditor() reads it, and everything
    # that opens code or a notebook in an editor opens it there (pglDialogs._openInEditor), saying its name (pglDialogs.codeEditorName)
    codeEditor = Unicode("", section="Code editor", choicesFunction="codeEditorChoices", choiceBrowse={"title": "Choose a code editor", "directory": "/Applications", "filter": "Applications (*.app)", "tooltip": "Choose another application"}, traitDisplayName="Code editor", help="The application code and notebooks open in (the viewer's Open in … buttons, session.runNotebook(), a task's openSource()): one found in your Applications, or another chosen with …. VS Code unless you choose another")
    qaFirstPassColor = Unicode("#d29922", isColor=True, section="QA marks", traitDisplayName="QA first pass", help="The color of the mark at the left of a session's box whose latest QA flag is a first pass")
    qaIssueColor = Unicode("#f85149", isColor=True, traitDisplayName="QA issue", help="The color of the mark at the left of a session's box whose latest QA flag reports an issue")
    qaCompleteColor = Unicode("#3fb950", isColor=True, traitDisplayName="QA complete", help="The color of the mark at the left of a session's box whose latest QA flag says its QA is complete (cleared flags show no mark)")

    # ================================================================
    def updateTraitsFromDict(self, data, filename=None, typeConverter=None):
        """Restore the settings, reading the QA colors saved under their names from before the QA states were renamed (done is now
        firstPass, passed complete)."""
        if isinstance(data, dict):
            data = dict(data)
            for old, new in (("qaDoneColor", "qaFirstPassColor"), ("qaPassedColor", "qaCompleteColor")):
                if old in data:
                    value = data.pop(old)
                    data.setdefault(new, value)
        return super().updateTraitsFromDict(data, filename=filename, typeConverter=typeConverter)

    # ================================================================
    @default("codeEditor")
    def _defaultCodeEditor(self):
        from .pglDialog import pglDialogs
        return pglDialogs.defaultCodeEditor()

    # ================================================================
    def codeEditorChoices(self):
        """The code editors installed here (pglDialogs.codeEditors(): VS Code, Cursor, PyCharm, ...) for the dropdown, as (where, name),
        and the one chosen if it is another (chosen with …)."""
        from .pglDialog import pglDialogs
        choices = pglDialogs.codeEditors()
        if self.codeEditor and self.codeEditor not in (where for where, _ in choices): choices.append((self.codeEditor, pglDialogs.codeEditorName(self.codeEditor)))
        return choices

    # ================================================================
    def qaColors(self):
        """The QA marks' colors by flag: {"firstPass", "issue", "complete"} (a color that is not "#rrggbb" is its default)."""
        import re
        chosen = {"firstPass": self.qaFirstPassColor, "issue": self.qaIssueColor, "complete": self.qaCompleteColor}
        defaults = {"firstPass": type(self).qaFirstPassColor.default_value, "issue": type(self).qaIssueColor.default_value, "complete": type(self).qaCompleteColor.default_value}
        return {state: color if re.fullmatch(r"#[0-9a-fA-F]{6}", str(color or "")) else defaults[state] for state, color in chosen.items()}

    # ================================================================
    def saveDir(self):
        """Return these settings' JSON path (~/.pgl/databaseViewer.json)."""
        return pglSettingsManager.getPGLSettingsDir() / "databaseViewer.json"

    # ================================================================
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        """Save the settings, in ~/.pgl/databaseViewer.json when filename is omitted."""
        if filename is None: filename = self.saveDir()
        return super().save(filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix)


class pglGeneralSettings(pglTraitSettings):
    """
    PGL's general settings, for everything PGL shows you: the smallest text its windows show (minimumTextSize, pixels). Each
    person's own, in ~/.pgl/general.json; pgl.generalSettings() edits them, pgl.getGeneralSettings() reads them.
    """
    dialogTitle = "General settings"
    minimumTextSize = Int(14, min=10, max=32, section="Text", traitDisplayName="Minimum text size (pixels)", help="No text in PGL's windows (dialogs, the database viewer, the volume viewer, progress and output windows) is smaller than this; larger text stays as it is. Windows opened after a change use it")

    # ================================================================
    def saveDir(self):
        """Return these settings' JSON path (~/.pgl/general.json)."""
        return pglSettingsManager.getPGLSettingsDir() / "general.json"

    # ================================================================
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        """Save the settings, in ~/.pgl/general.json when filename is omitted."""
        if filename is None: filename = self.saveDir()
        return super().save(filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix)


class pglCalibrationSettings(pglTraitSettings):
    """
    Base for the settings of one kind of calibration (luminance, spectrum or temporal),
    which the calibration launchers run with. One file each, in ~/.pgl/calibrationSettings;
    until saved, the defaults are those of the pglDisplayCalibration method they run.
    """
    # luminance, spectrum or temporal: names the file
    settingsKind = ""

    # ================================================================
    def saveDir(self):
        """Return these settings' JSON path."""
        return pglSettingsManager.getCalibrationSettingsDir() / f"{self.settingsKind}.json"

    # ================================================================
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        """Save the settings to the calibration settings directory."""
        if filename is None: filename = self.saveDir()
        return super().save(filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix)


class pglLuminanceCalibrationSettings(pglCalibrationSettings):
    """How the luminance calibration runs (pglDisplayCalibration.calibrateLuminance)."""
    dialogTitle = "Luminance calibration settings"
    settingsKind = "luminance"
    name = Unicode("luminance", visible=False, help="Kind of calibration these settings are for")
    hideMouse = Bool(True, section="Screen", traitDisplayName="Hide mouse", help="Hide the mouse while the calibration screen is open (also for the luminance and spectrum calibration), so it is not over what is measured. It comes back when the screen closes.")
    nSteps = Int(128, min=4, max=1024, section="Calibration", traitDisplayName="Gray levels", help="Number of gray levels measured (with a linear gamma table) to make the gamma table. The curve is smooth, so more levels add time more than accuracy.")
    nRepeats = Int(4, min=1, max=50, traitDisplayName="Repeats", help="Measurements of each gray level; their median is used.")
    extrapolateLowLuminance = Bool(True, traitDisplayName="Extrapolate low luminance", help="Extend the luminance curve down to black when the lowest gray levels are too dim for the device to measure.")
    runValidation = Bool(True, section="Validation", traitDisplayName="Validate gamma 1.0", help="Measure again through the new gamma table for a linear gamma (1.0), which should give a straight line.")
    runGammaValidation = Bool(True, traitDisplayName="Validate gamma 2.2", help="Measure again through the new gamma table for a 2.2 gamma (as for images and movies).")
    nStepsValidation = Int(32, min=2, max=1024, traitDisplayName="Validation gray levels", help="Number of gray levels measured in each gamma validation.")
    nRepeatsValidation = Int(1, min=1, max=50, traitDisplayName="Validation repeats", help="Measurements of each gray level in the gamma validations.")
    runBitDepthValidation = Bool(True, traitDisplayName="Validate bit depth", help="Measure whether the display shows 1024 levels per color with a 10 bit frame buffer (see validateBitDepth).")

    # ================================================================
    def getKwargs(self):
        """Arguments for calibrateLuminance"""
        return {name: getattr(self, name) for name in ("nSteps", "nRepeats", "extrapolateLowLuminance", "runValidation", "runGammaValidation", "nStepsValidation", "nRepeatsValidation", "runBitDepthValidation")}


class pglSpectrumCalibrationSettings(pglCalibrationSettings):
    """How the spectrum (color) calibration runs (pglDisplayCalibration.calibrateSpectrum), alone or after the luminance calibration."""
    dialogTitle = "Spectrum calibration settings"
    settingsKind = "spectrum"
    name = Unicode("spectrum", visible=False, help="Kind of calibration these settings are for")
    hideMouse = Bool(True, section="Screen", traitDisplayName="Hide mouse", help="Hide the mouse while the calibration screen is open (the luminance and spectrum calibration follows the luminance calibration settings), so it is not over what is measured. It comes back when the screen closes.")
    nChannelSteps = Int(64, min=0, max=256, section="Calibration", traitDisplayName="Channel ramp levels", help="Levels at which the red, green and blue channels are each measured alone, so color conversions use each channel's own response curve. 0 skips the channel ramps.")
    nChannelRepeats = Int(2, min=1, max=20, traitDisplayName="Channel ramp repeats", help="Measurements at each level of the channel ramps.")
    runColorValidation = Bool(True, section="Validation", traitDisplayName="Validate color conversion", help="Measure colors converted with the new calibrations (mid gray, luminance contrast and grating colors), at gamma 1.0 and 2.2 (see validateColor).")
    runImageValidation = Bool(True, traitDisplayName="Validate image and movie color", help="Measure sRGB images and Rec.709 movies against the colors they should produce (see validateImageColor). Needs ffmpeg for the movies.")
    nRepeats = Int(4, min=1, max=50, traitDisplayName="Validation repeats", help="Measurements of each color in the color and image validations.")

    # ================================================================
    def getKwargs(self):
        """Arguments for calibrateSpectrum"""
        return {name: getattr(self, name) for name in ("nChannelSteps", "nChannelRepeats", "runColorValidation", "runImageValidation", "nRepeats")}


class pglTemporalCalibrationSettings(pglCalibrationSettings):
    """How the temporal calibration and its validations run (pglDisplayCalibration.calibrateTemporal, validateTemporal, validateTemporalSinusoid)."""
    dialogTitle = "Temporal calibration settings"
    settingsKind = "temporal"
    name = Unicode("temporal", visible=False, help="Kind of calibration these settings are for")
    hideMouse = Bool(True, section="Screen", traitDisplayName="Hide mouse", help="Hide the mouse while the calibration screen is open (over the photodiode), so it is not over what is measured. It comes back when the screen closes.")
    photodiodeChannel = Enum([f"AIN{index}" for index in range(14)], default_value="AIN0", section="Photodiode", traitDisplayName="Photodiode input", help="LabJack analog input the photodiode amplifier's output is connected to. It is read single-ended (against GND).")
    scanRate = Float(5000.0, min=1000.0, max=100000.0, traitDisplayName="Scan rate (samples/s)", help="Photodiode samples per second.")
    voltageRange = Enum([10.0, 1.0], default_value=10.0, itemLabelsFunction="getVoltageRangeLabels", traitDisplayName="Input range", help="LabJack input range the photodiode is read on. ±10 V takes the amplifier's full output; ±1 V measures a small signal more finely but clips anything past 1 V (check with the Oscilloscope).")
    numRepeats = Int(30, min=2, max=500, section="Calibration", traitDisplayName="Repeats", help="Number of white flashes measured; the display delay is their median onset.")
    runFlashValidation = Bool(True, section="Validation", traitDisplayName="Run validation", help="After the calibration, run an experiment that flashes the screen at contrasts 0.2 to 1 and compares the photodiode with the expected onsets (see validateTemporal).")
    flashTrials = Int(5, min=1, max=20, traitDisplayName="Validation trials", contingentOn="runFlashValidation", help="Trials of the validation (one per contrast, in order, repeating).")

    # ================================================================
    def getVoltageRangeLabels(self, traitName, ranges):
        """Each input range as ±volts (e.g. ±10 V)"""
        return [f"±{value:g} V" for value in ranges]
    runSinusoidValidation = Bool(True, traitDisplayName="Run sinusoid validation", help="After the calibration, run an experiment that modulates the screen sinusoidally at 0.5 to 10 Hz and measures the phase shift at each frequency (see validateTemporalSinusoid).")
    sinusoidRepeats = Int(3, min=1, max=10, traitDisplayName="Sinusoid validation repeats", contingentOn="runSinusoidValidation", help="Times each frequency is shown in the sinusoid validation.")


class pglCalibrationLauncher(pglTraitSettings):
    """
    Base of the calibration launcher dialogs (pglLuminanceCalibrationLauncher and
    pglTemporalCalibrationLauncher): the display to calibrate, and what their buttons share.
    Each button is a Bool trait with isButton=True: clicking one closes the dialog, the
    launcher (pgl.luminanceCalibrationLauncher() or pgl.temporalCalibrationLauncher()) does
    what it says in the caller's process (where the devices are connected) and opens the
    dialog again. Buttons with checkFunction are green when they can run and gray, saying
    why, when they can not.
    """
    dialogTitle = "pgl calibration"
    dialogButtons = "close"

    display = List(Unicode(), default_value=[], fullWidth=True, displayFormat="Settings: {}", section="Display", traitDisplayName="Display to calibrate", help="Display settings to calibrate (each connected display of Display settings). Calibrations open it at its resolution and refresh rate and are saved with it.")
    # set by the launcher: the dialog runs in its own process, so this is a trait
    calibrated = Dict(visible=False, help="Kinds of calibration (luminance, spectrum, temporal) run in this launcher, by display name")

    # ================================================================
    def getButtonNames(self):
        """Names of the button traits, in the order they are shown"""
        return pglLauncher.getButtonNames(self)

    # ================================================================
    def getPressedButton(self):
        """Name of the button that closed the dialog, or None if none was pressed"""
        return next((name for name in self.getButtonNames() if getattr(self, name)), None)

    # ================================================================
    def _calibratedHere(self, calibrationType):
        """Display buttons: green once that kind of calibration has been run here for the display chosen"""
        display = self.display[0] if self.display else None
        return (True, "") if calibrationType in (self.calibrated or {}).get(display, []) else (False, "run one first")


class pglLuminanceCalibrationLauncher(pglCalibrationLauncher):
    """
    The dialog of pgl.luminanceCalibrationLauncher(): the display to calibrate, the luminance,
    spectrum and photometer settings, the device to Connect, then the calibrations (each run
    button turns green once its device is connected) and the latest of each (green once one
    has been run here).
    """
    dialogTitle = "pgl luminance and spectrum calibration"
    # reopen where it was last moved to
    dialogPositionKey = "pglLuminanceCalibrationLauncher"
    # the device to connect when it is the simulated one
    SIMULATED = "Simulated (no hardware)"

    luminanceCalibrationSettings = Bool(False, isButton=True, section="Settings", traitDisplayName="Luminance calibration settings", help="Gray levels, repeats and validations of the luminance calibration")
    spectrumCalibrationSettings = Bool(False, isButton=True, traitDisplayName="Spectrum calibration settings", help="Channel ramps and validations of the spectrum calibration")
    calibrationDeviceSettings = Bool(False, isButton=True, traitDisplayName="Photometer settings", help="Each photometer's serial port, the default device and measurement options")
    device = List(Unicode(), default_value=[], fullWidth=True, displayFormat="Device: {}", itemLabelsFunction="getDeviceLabels", section="Photometer", traitDisplayName="Device", help="Photometer or spectroradiometer to measure with (the default device first)")
    connectDevice = Bool(False, isButton=True, checkFunction="checkConnectDevice", checkOn=["device"], traitDisplayName="Connect", help="Connect the device chosen above. Green until it is connected")
    runLuminanceSpectrum = Bool(False, isButton=True, checkFunction="checkLuminanceSpectrum", checkOn=["device"], displayFormat="Luminance and spectrum calibration ({})", section="Calibrate", traitDisplayName="Luminance and spectrum calibration", help="The luminance calibration and its validations, then the spectrum calibration and the color validations, with the luminance and spectrum calibration settings. Needs a device that measures CIE x,y")
    runLuminance = Bool(False, isButton=True, checkFunction="checkLuminance", checkOn=["device"], displayFormat="Luminance calibration ({})", traitDisplayName="Luminance calibration", help="The luminance calibration and its gamma and bit depth validations, with the luminance calibration settings")
    runSpectrum = Bool(False, isButton=True, checkFunction="checkSpectrum", checkOn=["device"], displayFormat="Spectrum calibration ({})", traitDisplayName="Spectrum calibration", help="The spectrum calibration and the color validations, with the spectrum calibration settings. Needs a device that measures CIE x,y")
    showLuminanceCalibration = Bool(False, isButton=True, checkFunction="checkShowLuminance", checkOn=["display"], displayFormat="Display luminance calibration ({})", section="Results", traitDisplayName="Display luminance calibration", help="Show the display's latest luminance calibration and its validations, as Display settings does. Green once a luminance calibration has been run here")
    showSpectrumCalibration = Bool(False, isButton=True, checkFunction="checkShowSpectrum", checkOn=["display"], displayFormat="Display spectrum calibration ({})", traitDisplayName="Display spectrum calibration", help="Show the display's latest spectrum calibration and its validations, as Display settings does. Green once a spectrum calibration has been run here")
    # set by pgl.luminanceCalibrationLauncher(): the dialog runs in its own process, so these are traits
    devices = Dict(visible=False, help="Each device's description, kind (photometer or spectroradiometer) and whether it measures CIE x,y, by device name")
    connectedDevice = Unicode("", visible=False, help="Name of the device connected, empty if none")

    # ================================================================
    def getDeviceLabels(self, traitName, deviceNames):
        """Each device choice with what it is (e.g. PR650 spectroradiometer)"""
        return [f"{self.devices.get(name, {}).get('description') or name}" for name in deviceNames]

    # ================================================================
    def _selectedDevice(self):
        return self.device[0] if self.device else None

    # ================================================================
    def checkConnectDevice(self):
        """Connect: green until the device chosen is connected"""
        name = self._selectedDevice()
        if name is None: return (False, "no devices")
        if name == self.connectedDevice: return (False, f"{name} connected")
        kind = self.devices.get(name, {}).get("kind", "photometer")
        return (True, f"Connect to {kind} ({name})")

    # ================================================================
    def _deviceReady(self, needsChromaticity):
        """Whether the device chosen is connected (and measures x,y when needed), as a button check result"""
        name = self._selectedDevice()
        if not self.connectedDevice: return (False, "connect a device first")
        if name != self.connectedDevice: return (False, f"connect the {name} first")
        if needsChromaticity and not self.devices.get(name, {}).get("chromaticity", False): return (False, f"the {name} does not measure x,y")
        return (True, "")

    # ================================================================
    def checkLuminanceSpectrum(self): return self._deviceReady(True)

    # ================================================================
    def checkLuminance(self): return self._deviceReady(False)

    # ================================================================
    def checkSpectrum(self): return self._deviceReady(True)

    # ================================================================
    def checkShowLuminance(self): return self._calibratedHere("luminance")

    # ================================================================
    def checkShowSpectrum(self): return self._calibratedHere("spectrum")


class pglTemporalCalibrationLauncher(pglCalibrationLauncher):
    """
    The dialog of pgl.temporalCalibrationLauncher(): the display to calibrate, the temporal
    calibration settings, Initialize LabJack and the Oscilloscope, the temporal calibration
    (green once the LabJack is connected) and the latest one (green once one has been run here).
    """
    dialogTitle = "pgl temporal calibration"
    # reopen where it was last moved to
    dialogPositionKey = "pglTemporalCalibrationLauncher"

    temporalCalibrationSettings = Bool(False, isButton=True, section="Settings", traitDisplayName="Temporal calibration settings", help="Photodiode input, scan rate, repeats and validations of the temporal calibration")
    connectLabJack = Bool(False, isButton=True, checkFunction="checkConnectLabJack", section="LabJack", traitDisplayName="Initialize LabJack", help="Connect the LabJack that records the photodiode. Green until it is connected")
    oscilloscope = Bool(False, isButton=True, checkFunction="checkLabJackReady", displayFormat="Oscilloscope ({})", traitDisplayName="Oscilloscope", help="Watch the photodiode amplifier's output live, e.g. to set its gain and check that it does not clip")
    runTemporal = Bool(False, isButton=True, checkFunction="checkLabJackReady", displayFormat="Temporal calibration ({})", section="Calibrate", traitDisplayName="Temporal calibration", help="The temporal calibration (the display delay, from the photodiode), then its flash and sinusoid validations, with the temporal calibration settings, all on one open screen")
    showTemporalCalibration = Bool(False, isButton=True, checkFunction="checkShowTemporal", checkOn=["display"], displayFormat="Display temporal calibration ({})", section="Results", traitDisplayName="Display temporal calibration", help="Show the display's latest temporal calibration and its validations, as Display settings does. Green once a temporal calibration has been run here")
    # set by pgl.temporalCalibrationLauncher(): the dialog runs in its own process, so this is a trait
    labJack = Unicode("", visible=False, help="Description of the LabJack connected, empty if none")

    # ================================================================
    def checkConnectLabJack(self):
        """Initialize LabJack: green until a LabJack is connected"""
        return (False, f"LabJack connected: {self.labJack}") if self.labJack else (True, "")

    # ================================================================
    def checkLabJackReady(self):
        """Temporal calibration and Oscilloscope: green once the LabJack is connected"""
        return (True, "") if self.labJack else (False, "initialize the LabJack first")

    # ================================================================
    def checkShowTemporal(self): return self._calibratedHere("temporal")


class pglCalibrationViewer(pglTraitSettings):
    """
    The dialog of the calibration launchers' Display buttons: one kind of calibration of a
    display, chosen from its saved ones (the latest first), shown as Display settings shows
    it: its plot opens with the dialog, with a button for each of its views (e.g. its
    validations). It changes nothing (the display keeps the calibration it uses).
    """
    dialogTitle = "pgl calibration"
    dialogButtons = "close"
    dialogPositionKey = "pglCalibrationViewer"

    calibration = List(Unicode(), default_value=[], fullWidth=True, hasPlotButton=True, showPlot=True, itemLabelsFunction="getCalibrationLabels", buttonFunction="plotCalibration", viewsFunction="getCalibrationViews", traitDisplayName="Calibration", help="The display's saved calibrations of this kind, the latest first. Display shows the one chosen, with a button for each of its views")
    displayName = Unicode("", visible=False, help="Display settings the calibrations are of")
    calibrationType = Unicode("luminance", visible=False, help="Kind of calibration: luminance, spectrum or temporal")

    # ================================================================
    def _displaySettings(self, selected):
        """The display's settings using the calibration selected (a copy: nothing is saved)"""
        display = pglSettingsManager.getDisplaySettings(self.displayName)
        if display is None: return None
        setattr(display, f"{self.calibrationType}Calibration", [selected] + [name for name in self.calibration if name != selected])
        return display

    # ================================================================
    def getCalibrationLabels(self, traitName, calibrations):
        """Each calibration by the display, its date and device, e.g. "retina spectrum: Dec 20, 2026 19:28 (PR650)" """
        display = pglSettingsManager.getDisplaySettings(self.displayName)
        if display is None: return list(calibrations)
        labels = pglSettingsManager.getCalibrationLabels(pglSettingsManager.getDisplayDir(display) / self.calibrationType, calibrations)
        return [f"{self.displayName} {self.calibrationType}: {label}" for label in labels]

    # ================================================================
    def plotCalibration(self, fig, selected, view="calibration"):
        """Plot the calibration selected (view: one of getCalibrationViews()) as Display settings does"""
        display = self._displaySettings(selected)
        if display is None: return False
        return getattr(display, f"plot{self.calibrationType.capitalize()}Calibration")(fig, selected, view=view)

    # ================================================================
    def getCalibrationViews(self, selected):
        """The views of the calibration selected (the calibration and each of its validations)"""
        display = self._displaySettings(selected)
        if display is None: return []
        return getattr(display, f"get{self.calibrationType.capitalize()}CalibrationViews")(selected)


##################################################
# pglToolSettings
##################################################
class pglToolSettings(pglTraitSettings):
    """Base for machine-local tool configuration edited by pglDialogs.

    Subclasses declare their editable traits. configNames explicitly identifies
    which values belong in the persistent tool-settings document.

    Tool identity is supplied by the adapter and is not editable in the GUI.
    """

    name = Unicode("", enabled=False, help="Tool")
    toolName = Unicode("", visible=False, enabled=False, help="Stable tool identifier")

    configNames = ()


class pglExecutableToolSettings(pglToolSettings):
    """Configuration for tools resolved from an executable directory."""

    directory = Unicode(
        "",
        isPath=True,
        help="Directory containing the tool executables. Leave blank to use automatic discovery through PATH.",
    )

    configNames = ("directory",)


class pglToolSettingsList(pglTraitSettings):
    """Existing traits-dialog selector for registered tool configurations."""

    settingsList = List(
        Instance(pglToolSettings),
        settingsListKey="name",
        hideKey=True,
        traitDisplayName="Choose tool",
        help="Edit machine-local tool configuration. Blank paths use automatic discovery.",
    )

    def __init__(self, settingsList=None):
        super().__init__()
        if settingsList is not None: self.settingsList = settingsList

##################################################
# Stencil settings
##################################################
class pglStencilSettings(pglTraitSettings):

    name = Unicode("New stencil", help="Name of this stencil preset")

    useCircle = Bool(False, help="Include a filled circle in this stencil")
    centerX = Float(0.0, help="Circle center x coordinate", validate="validateFiniteNumber", contingentOn="useCircle",)
    centerY = Float(0.0, help="Circle center y coordinate", validate="validateFiniteNumber", contingentOn="useCircle",)
    radius = Unicode(
        "y",
        help=(
            "Positive numeric radius, or x for half the screen width, "
            "or y for half the screen height."
        ),
        validate="validateRadius",
        contingentOn="useCircle",
    )

    usePolygon = Bool(False, help="Include a filled polygon in this stencil")
    polygonCoordinates = Unicode(
        "[-x,-y], [x,-y], [x,y], [-x,y]",
        help=(
            "At least three coordinate pairs, for example: "
            "[0,1], [2,2], [5,10]. "
            "Use -x/x for the left/right edges and -y/y for the bottom/top edges. "
            "An enclosing list is also accepted. "
            "The polygon closes automatically."
        ),
        validate="validatePolygonCoordinates",
        contingentOn="usePolygon",
    )
    
    useExcludePolygon = Bool(
        False,
        help="Remove the exclusion polygon from the stencil",
    )

    excludePolygonCoordinates = Unicode(
        "[-x,-y], [x,-y], [x,y], [-x,y]",
        help=(
            "Polygon to remove from the aperture, in visual-angle units. "
            "Use coordinate pairs such as [-1,-1], [1,-1], [1,1], [-1,1]. "
            "Screen-edge tokens -x, x, -y, y are also accepted. "
            "If neither inclusion shape is enabled, this polygon is removed "
            "from the full screen."
        ),
        validate="validateExcludePolygonCoordinates",
        contingentOn="useExcludePolygon",
    )
    
    ################################################################
    # validateExcludePolygonCoordinates
    ################################################################
    def validateExcludePolygonCoordinates(self, value):
        """
        Allow empty text only when the exclusion polygon is disabled.

        Uses the same coordinate parser as the inclusion polygon.
        """
        if not isinstance(value, str): return False
        if not value.strip(): return not self.useExcludePolygon
        return self.parsePolygonCoordinates(value) is not None

    ################################################################
    # validateFiniteNumber
    ################################################################
    def validateFiniteNumber(self, value): return bool(np.isfinite(value))

    ################################################################
    # parseRadius
    ################################################################
    @staticmethod
    def parseRadius(value):
        """
        Parse a positive numeric radius or the exact tokens x and y.

        Returns:
            float, str, or None: Positive radius, symbolic token, or None
                when invalid. Symbols represent screen half-dimensions.
        """
        if not isinstance(value, str): return None
        value = value.strip()

        if value in ("x", "y"): return value

        try:
            radius = float(value)
            return radius if np.isfinite(radius) and radius > 0 else None
        except (ValueError, OverflowError):
            return None

    ################################################################
    # validateRadius
    ################################################################
    def validateRadius(self, value): return self.parseRadius(value) is not None

    ################################################################
    # parsePolygonCoordinates
    ################################################################
    @staticmethod
    def parsePolygonCoordinates(value):
        """
        Parse polygon text without executing expressions.

        Accepted examples:
            [0,1], [2,2], [5,10]
            [[0,1], [2,2], [5,10]]
            [-x,-y], [x,-y], [x,y], [-x,y]

        Each coordinate must be a finite number or one of:
            -x, x, -y, y

        Returns:
            list or None: Pairs containing floats or symbolic strings.
                Returns None when invalid.

        Checks coordinate structure, not self-intersections or other
        geometric properties. Symbolic values are resolved at drawing time.
        """
        if not isinstance(value, str) or not value.strip(): return None

        def parseCoordinate(node):
            # Accept numeric literals, but not booleans or quoted strings.
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                number = float(node.value)
                return number if np.isfinite(number) else None

            # Accept only the exact symbolic names x and y.
            if isinstance(node, ast.Name) and node.id in ("x", "y"):
                return node.id

            # Accept signed numeric literals and the edge tokens -x/-y.
            if isinstance(node, ast.UnaryOp):
                if isinstance(node.op, ast.USub):
                    if isinstance(node.operand, ast.Name) and node.operand.id in ("x", "y"):
                        return "-" + node.operand.id

                if isinstance(node.op, (ast.USub, ast.UAdd)):
                    operand = node.operand
                    if isinstance(operand, ast.Constant) and type(operand.value) in (int, float):
                        number = float(operand.value)
                        if isinstance(node.op, ast.USub): number = -number
                        return number if np.isfinite(number) else None

            # Reject arithmetic, calls, attributes, and all other expressions.
            return None

        try:
            # Parse syntax only. Never compile or evaluate this tree.
            vertices = ast.parse(value.strip(), mode="eval").body

            if not isinstance(vertices, (ast.List, ast.Tuple)) or len(vertices.elts) < 3:
                return None

            coordinates = []
            for vertex in vertices.elts:
                if not isinstance(vertex, (ast.List, ast.Tuple)) or len(vertex.elts) != 2:
                    return None

                pair = [parseCoordinate(node) for node in vertex.elts]
                if any(coordinate is None for coordinate in pair): return None
                coordinates.append(pair)

            return coordinates

        except Exception:
            return None

    ################################################################
    # validatePolygonCoordinates
    ################################################################
    def validatePolygonCoordinates(self, value):
        """
        Allow empty text only when the polygon is disabled.

        Nonempty text is validated even when the polygon is disabled.
        The general validator warns and restores defaults on failure.
        """
        if not isinstance(value, str): return False
        if not value.strip(): return not self.usePolygon
        return self.parsePolygonCoordinates(value) is not None
    
    ################################################################
    # save
    ################################################################
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        """Save this stencil preset, using its name when no path is supplied."""
        if filename is None: filename = self.saveDir()
        return super().save(
            filename=filename,
            filesystem=filesystem,
            filesystemPrefix=filesystemPrefix,
        )

    ################################################################
    # saveDir
    ################################################################
    def saveDir(self):
        """Return the JSON path for this named stencil preset."""
        return pglSettingsManager.getStencilSettingsDir() / f"{pglStorage.makeValidFilename(self.name)}.json"


##################################################
# Stencil settings dialog list
##################################################
class pglStencilSettingsList(pglTraitSettings):

    settingsList = List(
        Instance(pglStencilSettings),
        buttons=True,
        settingsListKey="name",
        traitDisplayName="Choose stencil",
        help="Add, copy, delete, and edit named stencil presets",
    )

    buttons = [("Test", "testStencil")]

    def __init__(self, settingsList=None):
        super().__init__()

        # The existing list editor requires at least one entry.
        self.settingsList = list(settingsList) if settingsList else [pglStencilSettings()]

    ################################################################
    # testStencil
    ################################################################
    def testStencil(self):
        """
        Test the currently displayed stencil using default experiment settings.

        Uses copies so unsaved dialog edits are available to the test without
        changing the saved stencil or default settings.
        """
        # Imports stay local to avoid circular dependencies.
        from pgl import pgl
        from .pglExperiment import pglExperiment
        from .pglTasks import pglTestTask

        if not self.settingsList:
            pglMessages.warning("No stencil is available to test.")
            return

        try:
            # The dialog keeps the currently displayed preset first.
            stencil = deepcopy(self.settingsList[0])

            # Invalid values warn and reset on the test copy only.
            stencil.validateSettings()

            # Load default settings without changing the saved selection.
            defaultSettings = pgl.getSettings()
            if defaultSettings is None:
                pglMessages.warning("Could not load default settings for the stencil test.")
                return

            testSettings = deepcopy(defaultSettings)
            testSettings.stencil = [stencil]

            # Always close the test display when the test finishes.
            # This changes only the temporary settings copy.
            testSettings.closeScreenOnEnd = True

            # Use the existing experiment test workflow so initScreen()
            # creates the stencil and normal finalization handles cleanup.
            display = pgl()
            experiment = pglExperiment(display, settings=testSettings)
            experiment.addTask(pglTestTask(display))

            experiment.initScreen()
            experiment.run()

        except Exception as error:
            # initScreen() and run() already handle their recovery paths.
            pglMessages.warning(
                f"Could not test stencil: {type(error).__name__}: {error}"
            )
##################################################
# Import settings
##################################################
class pglImportSettings(pglTraitSettings):

    name = Unicode("default", help="Display name for these import settings")
    experimentPath = Unicode("~/data", help="Root directory containing experiment data", isPath=True)
    # no longer used (Flywheel files are kept in the database settings' cacheDir, the session cache): kept, hidden, so that saved profiles load as they are
    cacheDir = Unicode("~/data/pgl/cache", isPath=True, visible=False, help="No longer used: Flywheel files are kept in the database settings' cacheDir.")
    # The dialog sends transient input directly to storeFlywheelApiKey().
    # The actual key must never be assigned to this settings trait.
    # Store in keychain verifies it in a window beside the dialog (buttonWindow); the empty field says when one was saved (placeholderFunction)
    flywheelApiKey = Unicode("", hasSetButton=True, buttonFunction="storeFlywheelApiKey", buttonLabel="Store in keychain", isPassword=True, transientInput=True,
        buttonWindow=True, buttonNoticeFunction="flywheelApiKeyNotice", buttonResultLabels=["API key verified and saved", "API key not saved"], placeholderFunction="flywheelApiKeyHint", placeholderOn=["uuid"],
        help=(
            "Enter the complete Flywheel API key, including its server hostname, "
            "then click Store in keychain to verify and save it securely. "
            "Unsubmitted input is discarded. "
            "Cancel does not undo a successful keychain write."
        ),
    )

    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        """Save import settings, using saveDir() when filename is omitted."""
        # Resolve the destination, then use the existing settings serializer.
        if filename is None: filename = self.saveDir()
        return super().save(filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix)

    def saveDir(self):
        return pglSettingsManager.getImportSettingsDir() / f"{pglStorage.makeValidFilename(self.name)}.json"

    @staticmethod
    def _flywheelCredentialStore():
        """Return a supported OS credential store, or None.

        Follows the PostgreSQL credential-store policy without depending
        on PostgreSQL. Rejects plaintext, encrypted-file, and unknown backends.
        """
        try:
            import keyring

            # Accept only the explicitly supported OS credential stores.
            backend = keyring.get_keyring()
            backendType = (type(backend).__module__, type(backend).__name__)
            supported = {
                ("keyring.backends.macOS", "Keyring"),
                ("keyring.backends.Windows", "WinVaultKeyring"),
                ("keyring.backends.SecretService", "Keyring"),
            }

            if backendType not in supported:
                raise RuntimeError("Unsupported credential backend.")

            return backend

        except Exception:
            # Do not expose backend exception details or use a fallback store.
            pglMessages.oneTimeWarning(
                "Secure Flywheel credential storage is unavailable. "
                "Install keyring and configure macOS Keychain, Windows "
                "Credential Manager, or Linux Secret Service. "
                "No fallback credential source will be used.",
                level=0,
            )
            return None

    def _flywheelCredentialIdentity(self):
        """Use the profile UUID so renaming settings preserves access."""
        # Validate and normalize the UUID before using it as a keychain account.
        try:
            profileID = str(uuid.UUID(self.uuid))
        except (ValueError, TypeError, AttributeError):
            raise ValueError("Import settings require a valid UUID.") from None

        return "pgl.flywheel.v1", profileID

    def flywheelApiKeyNotice(self):
        """What Store in keychain's window says while it checks an API key."""
        return "Verifying the API key with Flywheel …"

    def flywheelApiKeyHint(self):
        """What the empty API key field says: "API key saved (date)" when the keychain has this profile's key, else ""."""
        from .pglPostgres import _keychainSavedText, _keychainSavedWhen
        try:
            service, account = self._flywheelCredentialIdentity()
            store = self._flywheelCredentialStore()
        except Exception:
            return ""
        def readKey(): return store.get_password(service, account) if store is not None else None
        return _keychainSavedText(_keychainSavedWhen(service, account, readKey), "API key")

    def storeFlywheelApiKey(self, apiKey):
        """Verify and securely store transient dialog input.

        Never assigns the key to a settings trait.
        Failed verification leaves any previously saved key unchanged.
        Returns "" after successful storage so the dialog clears its input.
        Cancel does not undo a completed keychain write.
        """
        try:
            # Validate input without including the supplied value in errors.
            if not isinstance(apiKey, str) or not apiKey.strip():
                raise ValueError("Enter a nonempty Flywheel API key.")

            if any(character in apiKey for character in ("\n", "\r", "\x00")):
                raise ValueError("Flywheel API keys must contain no newline or NUL characters.")

            if apiKey != apiKey.strip():
                raise ValueError("Remove leading or trailing whitespace from the Flywheel API key.")

            # Resolve this profile's keychain entry and require secure storage.
            service, account = self._flywheelCredentialIdentity()
            store = self._flywheelCredentialStore()
            if store is None:
                raise RuntimeError("Secure Flywheel credential storage is unavailable.")

            # Load the SDK only when a Flywheel key is being configured.
            try:
                import flywheel
            except ImportError:
                raise RuntimeError("Install the Flywheel SDK using: pip install flywheel-sdk") from None

            # Verify only the supplied key. SDK exception details may contain
            # credentials or authenticated URLs, so replace them with safe text.
            client = None
            try:
                client = flywheel.Client(apiKey)
                user = client.get_current_user()
                if user is None:
                    raise RuntimeError("No authenticated Flywheel user returned.")
            except Exception:
                raise RuntimeError(
                    "Could not verify the Flywheel API key. "
                    "Check the complete key and your network connection."
                ) from None
            finally:
                # Release this reference; this is not secure memory erasure.
                client = None

            # Write to the keychain only after verification succeeds.
            try:
                store.set_password(service, account, apiKey)
            except Exception:
                raise RuntimeError("The Flywheel API key was verified but could not be saved securely.") from None

            # Returning an empty string instructs the dialog to clear its input.
            pglMessages.message("Flywheel API key verified and saved in the OS credential store.")
            return ""

        finally:
            # Clearing a local reference does not guarantee secure memory erasure.
            apiKey = None

    # ========================================================================
    @staticmethod
    def _unlockRemoteFlywheelKeychain(store):
        """Give a remote macOS notebook one chance to unlock a locked keychain."""
        import os
        import sys

        from .pglDialog import pglRemoteDialog

        if sys.platform != "darwin" or not pglRemoteDialog._isRemote(): return False

        import ctypes
        from IPython import get_ipython

        prompt = getattr(getattr(get_ipython(), "kernel", None), "getpass", None)
        if not callable(prompt): return False

        keychainPath = getattr(store, "keychain", None) or Path.home() / "Library/Keychains/login.keychain-db"
        try:
            security = ctypes.CDLL("/System/Library/Frameworks/Security.framework/Security")
            coreFoundation = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            security.SecKeychainOpen.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            security.SecKeychainOpen.restype = ctypes.c_int32
            security.SecKeychainGetStatus.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            security.SecKeychainGetStatus.restype = ctypes.c_int32
            security.SecKeychainUnlock.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_ubyte]
            security.SecKeychainUnlock.restype = ctypes.c_int32
            coreFoundation.CFRelease.argtypes = [ctypes.c_void_p]
            coreFoundation.CFRelease.restype = None
        except (OSError, AttributeError):
            return False

        keychain = ctypes.c_void_p()
        if security.SecKeychainOpen(os.fsencode(os.path.expanduser(keychainPath)), ctypes.byref(keychain)) != 0 or not keychain:
            return False

        try:
            status = ctypes.c_uint32()
            unlocked = 1  # kSecUnlockStateStatus
            if security.SecKeychainGetStatus(keychain, ctypes.byref(status)) != 0 or status.value & unlocked:
                return False

            # ipykernel sends password input through the notebook's stdin channel.
            # Keep the unlock in this process, where keyring will retry the read.
            try:
                password = prompt("Enter the macOS Keychain password for the SSH host to load the saved Flywheel key")
            except EOFError:
                password = None
            except Exception:
                raise RuntimeError("The notebook could not show a masked Keychain password prompt. Unlock the keychain in the Remote SSH terminal and retry.") from None
            if not password: raise RuntimeError("Flywheel Keychain unlock cancelled. Rerun the cell when you are ready to unlock it.")

            passwordBytes = bytearray(password, "utf-8")
            password = None
            buffer = (ctypes.c_ubyte * len(passwordBytes)).from_buffer(passwordBytes)
            try:
                result = security.SecKeychainUnlock(keychain, len(passwordBytes), buffer, 1)
            finally:
                ctypes.memset(buffer, 0, len(passwordBytes))

            if result == -25293:  # errSecAuthFailed
                raise RuntimeError("macOS rejected the Keychain password. Rerun the cell and enter the password for the SSH host's keychain.")
            if result != 0:
                raise RuntimeError("macOS could not unlock the keychain from the notebook. Unlock it in the Remote SSH terminal and retry.")
            return True
        finally:
            coreFoundation.CFRelease(keychain)

    # ========================================================================
    def _readSavedFlywheelApiKey(self):
        """Retrieve this profile's key without prompting for an API key.

        A Remote SSH notebook may prompt to unlock a locked macOS keychain.
        There is no environment-variable or file fallback.
        """
        # Resolve the same identity used when storing the key.
        service, account = self._flywheelCredentialIdentity()
        store = self._flywheelCredentialStore()
        if store is None:
            raise RuntimeError("Secure Flywheel credential storage is unavailable.")

        # Read only from the approved OS credential store.
        readError = "Could not read the saved Flywheel API key from the OS credential store."
        try:
            apiKey = store.get_password(service, account)
        except Exception:
            if not self._unlockRemoteFlywheelKeychain(store): raise RuntimeError(readError) from None
            try:
                apiKey = store.get_password(service, account)
            except Exception:
                raise RuntimeError(f"{readError} Check the Flywheel entry's Access Control settings on the SSH host.") from None

        # Missing credentials must be configured through importSettings().
        if not isinstance(apiKey, str) or not apiKey:
            raise RuntimeError(
                "No Flywheel API key is saved for these import settings. "
                "Open importSettings(), select this profile, and use 'Store in keychain'."
            )

        return apiKey


##################################################
# Import settings dialog list
##################################################
class pglImportSettingsList(pglTraitSettings):

    settingsList = List(
        Instance(pglImportSettings),
        buttons=True,
        setDefault=True,
        settingsListKey="name",
        traitDisplayName="Choose import settings",
        help="List of import settings",
    )

    def __init__(self, settingsList=None):
        super().__init__()
        if settingsList is not None: self.settingsList = settingsList
        
class pglStateDataSettings(pglTraitSettings):
    '''
    Base class for classes like experiments, parameters, staircases etc which
    have settings, state and data
    '''
    
    @classmethod
    def load(cls, dataPath, filesystem=None, filesystemPrefix=None, loadAsClass=None):
        """Load pglStateDataSettings

        Args:
            filename (str or Path): Path to the JSON file. May include a protocol
                qualifier (e.g. 'ssh://...') when `filesystem` is None.
            filesystem (fsspec.AbstractFileSystem, optional): Filesystem to read
                through. If None, it is inferred from `filename` (falling back to
                a local filesystem). Defaults to None.
            filesystemPrefix (str): 'ssh://' like strings to qualify filename

        Returns:
            The loaded object, or None if it could not be loaded.
        """
        # Validate/resolve filesystem and normalise the path
        from .pglStorage import pglStorage
        filesystem, dataPath, _ = pglStorage.validateFilesystem(filesystem=filesystem, dataPath=dataPath, filesystemPrefix=filesystemPrefix)
        if filesystem is None:
            pglMessages.warning(f"(pglSerialize) Could not resolve a filesystem for '{dataPath}'")
            return None
    
        # if there is a traits file then    
        if filesystem.exists(posixpath.join(dataPath, "traits.json")):
            # call parent class load (i.e. pglSerialize all the traits)
            obj = super().load(filename=posixpath.join(dataPath, "traits.json"), filesystem=filesystem, loadAsClass=loadAsClass)
            if obj is None:
                pglMessages.warning(f"Could not load traits for: {posixpath.join(dataPath, 'traits.json')}")
                return None
        else:
            try:
                obj = cls()
            except Exception as e:
                pglMessages.warning(f"Could not initialize {cls.__name__} using __init__ function")
                return
        
        # load settings
        try:
            obj.settings = pglTraitSettings.load(filename=posixpath.join(dataPath, "settings.json"), filesystem=filesystem)
        except Exception as e:
            pglMessages.warning(f"Could not load settings {posixpath.join(dataPath, 'settings.json')}: {e}")
        try:
            obj.state = pglTraitSettings.load(filename=posixpath.join(dataPath, "state.json"), filesystem=filesystem)
        except Exception as e:
            pglMessages.warning(f"Could not load state {posixpath.join(dataPath, 'state.json')}: {e}")
        try:    
            obj.data = pglTraitSettings.load(filename=posixpath.join(dataPath, "data.json"), filesystem=filesystem)
        except Exception as e:
            pglMessages.warning(f"Could not load data {posixpath.join(dataPath, 'data.json')}: {e}")
        return obj

    def save(self, dataPath, filesystem=None, filesystemPrefix=None):
        '''
        Save pglStateDataSettings

        Args:
            filename (str or Path): Path to the JSON file. May include a protocol
                qualifier (e.g. 'ssh://...') when `filesystem` is None.
            filesystem (fsspec.AbstractFileSystem, optional): Filesystem to read
                through. If None, it is inferred from `filename` (falling back to
                a local filesystem). Defaults to None.
            filesystemPrefix (str): 'ssh://' like strings to qualify filename
        '''
        # Validate/resolve filesystem and normalise the path
        from .pglStorage import pglStorage
        filesystem, dataPath, _ = pglStorage.validateFilesystem(filesystem=filesystem, dataPath=dataPath, filesystemPrefix=filesystemPrefix, create=True)
        if filesystem is None:
            pglMessages.warning(f"(pglSerialize) Could not resolve a filesystem for '{dataPath}'")
            return None
        
        # call parent class save (i.e. pglSerialize all the traits), but only if it has traits
        # that are not just the default ones in pglTraitSettings 
        if set(self.traits()) != set(pglTraitSettings().traits()):
            super().save(filename=posixpath.join(dataPath, "traits.json"), filesystem=filesystem)
        
        # save settings
        settings = getattr(self, 'settings', None)
        if settings is None:
            pglMessages.warning(f"Instance of {type(self).__name__} does not have settings, nothing to save",level=1)
        else:
            settings.save(filename=posixpath.join(dataPath, "settings.json"), filesystem=filesystem)
            
        # save state
        state = getattr(self, 'state', None)
        if state is None:
            pglMessages.warning(f"Instance of {type(self).__name__} does not have state, nothing to save",level=1)
        else:
            state.save(filename=posixpath.join(dataPath, "state.json"), filesystem=filesystem)
            
        # save data
        data = getattr(self, 'data', None)
        if data is None:
            pglMessages.warning(f"Instance of {type(self).__name__} does not have data, nothing to save",level=1)
        else:
            data.save(filename=posixpath.join(dataPath, "data.json"), filesystem=filesystem)
            
    def saveBundleStrict(self, dataPath, filesystem=None, filesystemPrefix=None):
        """Save required components to a directory, propagating failures.

        Preserves the existing traits/settings/state/data layout.
        Does not provide atomic writes or remove partial output.
        """
        from .pglStorage import pglStorage

        # Resolve required values before creating the destination directory.
        components = {}
        for name in ("settings", "state", "data"):
            component = getattr(self, name, None)
            if component is None: raise ValueError(f"Cannot save {type(self).__name__}: missing {name}")
            if not callable(getattr(component, "saveStrict", None)):
                raise TypeError(f"Cannot save {type(self).__name__}.{name}: no saveStrict() method")
            components[name] = component

        filesystem, dataPath, _ = pglStorage.validateFilesystem(
            filesystem=filesystem,
            dataPath=dataPath,
            filesystemPrefix=filesystemPrefix,
            create=True,
        )
        if filesystem is None: raise ValueError(f"Could not resolve bundle destination: {dataPath!r}")

        # Match the existing bundle layout, including optional traits.json.
        if set(self.traits()) != set(pglTraitSettings().traits()):
            super().saveStrict(filename=posixpath.join(dataPath, "traits.json"), filesystem=filesystem)

        for name, component in components.items():
            component.saveStrict(filename=posixpath.join(dataPath, f"{name}.json"), filesystem=filesystem)

        return dataPath
            
##################################################
# pglItem
##################################################
class pglItem(pglTraitSettings):
    name = Unicode("",visible=False)    

##################################################
# display Settings 
##################################################
class pglDisplayModeSettings(pglTraitSettings):
    modeName = Unicode("", help="Temp")
    pixelDims = Tuple(Int(), Int(), default_value=(0,0), visible=False, help="Pixel dimensions of screen")
    refreshRate = List(Float(), help="Refresh rates supported for this pixel dimension")

    def __eq__(self, other):
        '''
        compare to other displayMode or to a tuple which has (pixelWidth, pixelHeight, refreshRate, ...)
        '''
        
        if isinstance(other, pglDisplayModeSettings):
            return (self.screenWidth, self.screenHeight, self.refresh) == \
                   (other.screenWidth, other.screenHeight, other.refresh)
        elif isinstance(other, tuple):
            if len(other) < 3:
                return False
            else:
                return (self.pixelDims[0], self.pixelDims[1], self.refreshRate) == other[0:3]
        return NotImplemented

class pglDisplaySettings(pglTraitSettings):
    name = Unicode("default", help="Names of screen")
    uuid = Unicode("", help="UUID of display", enabled=False)
    vendor = Int(0, help="Vendor number", enabled=False)
    model = Int(0, help="Model number", enabled=False)
    serialNumber = Int(0, help="Serial number", enabled=False)
    currentDisplayNum = Int(-1, help="Which display number this corresponds to. If not currently connected will be -1", enabled=False)
    gammaTableSize = Int(-1, help="Size of gamma table", enabled=False)
    currentDisplayMode = Tuple(Int(), Int(), Float(), labels=("width","height", "refreshRate"), default_value=(0,0,0), help="Current display mode (width, height, refreshRate)", enabled=False)
    isMain = Bool(False, rowLabel="Display Type", help="Whether the display is the main display", enabled=False)
    isBuiltin = Bool(False, help="Whether the display is the built-in display of e.g. a laptop", enabled=False)
    displayDistance = Float(57, min=0.0, help="Distance from subject eyes to display in cm, used to calculate degress of visual angle")
    displaySize = Tuple(Float, Float, labels=("width","height"), default_value=(30, 20), help="Width and height of display in cm, used to calculate degrees of visual angle")
    flipLeftRight = Bool(False, rowLabel="Flip",help="Whether to flip the display left-right")
    flipUpDown = Bool(False, help="Whether to flip the display up-down")
    windowPosition = Tuple(Int(), Int(), labels=("x","y"), default_value=(100, 100), help="Position of window in pixels", visible=False)
    windowSize = Tuple(Int(), Int(), labels=("width","height"), default_value=(800, 600), help="Size of window in pixels", visible=False)
    setDisplayMode = Bool(True, help="Apply the selected resolution and refresh rate at experiment startup. Leave unchecked to keep the current display mode.")
    displayModes = List(Instance(pglDisplayModeSettings), settingsListKey="modeName", hideKey=True, highlightSelector=False, traitDisplayName="pixelDims", contingentOn="setDisplayMode", help="All supported display modes")
    luminanceCalibration = List(Unicode(), hasPlotButton=True, itemLabelsFunction="getCalibrationLabels", buttonFunction="plotLuminanceCalibration", viewsFunction="getLuminanceCalibrationViews", default_value=['None'], help="Which luminance calibration to use")
    spectrumCalibration = List(Unicode(), hasPlotButton=True, itemLabelsFunction="getCalibrationLabels", buttonFunction="plotSpectrumCalibration", viewsFunction="getSpectrumCalibrationViews", default_value=['None'], help="Which spectrum calibration to use")
    # Calibrate buttons, each under the calibrations it makes: pgl.displaySettings() clears them
    # (so they are never saved pressed), saves the changes, then opens that calibration launcher
    calibrateLuminanceSpectrum = Bool(False, isButton=True, fieldWidth=True, traitDisplayName="Calibrate luminance and spectrum", help="Calibrate the luminance and spectrum of this display: saves the changes made here, then opens the luminance and spectrum calibration launcher (pgl.luminanceCalibrationLauncher()) with this display")
    temporalCalibration = List(Unicode(), hasPlotButton=True, itemLabelsFunction="getCalibrationLabels", buttonFunction="plotTemporalCalibration", viewsFunction="getTemporalCalibrationViews", default_value=['None'], help="Which temporal calibration to use")
    calibrateTemporal = Bool(False, isButton=True, fieldWidth=True, traitDisplayName="Calibrate temporal", help="Calibrate the timing of this display: saves the changes made here, then opens the temporal calibration launcher (pgl.temporalCalibrationLauncher()) with this display")
    
    @classmethod
    def load(cls, filename, filesystem=None, filesystemPrefix=None):
        '''
        Load pglDisplaySettings. 
    
        Also loads displays list so that it has up to date display settings
        '''
        filesystem, filename, _ = pglStorage.validateFilesystem(filesystem=filesystem, dataPath=filename, filesystemPrefix=filesystemPrefix)
        
        # check if filename exists
        if not filesystem.exists(str(filename)):
            # look for it in the display directory
            filename = str(Path(pglSettingsManager.getDisplayDir()) / pglStorage.makeValidFilename(filename) / "display.json")
            if not filesystem.exists(filename):
                pglMessages.warning(f"File {filename} does not exist")
                return None
            
        # call super function to load all fields
        cls = super().load(filename=filename, filesystem=filesystem)
        
        return cls
    
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        '''
        save
        
        Args:
            filename: Filename to save to, if ommitted, will generate path and filename using pglSettingsManager.getDisplayDir
        '''
        # get the filename
        if not filename: filename = self.saveDir()

        super().save(filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix)
        pglMessages.message(f"Saved display settings to {filename}")
                
    def saveDir(self):
        return pglSettingsManager.getDisplayDir(self) / "display.json"

    # ================================================================
    def refreshDisplayNum(self):
        '''
        Update currentDisplayNum from the displays connected now, matched by UUID, and return it
        (-1 if this display is not connected). Display numbers are positions in macOS's list of
        active displays, so they change when displays are connected, disconnected or reconfigured.
        The windowed display is always 0. If the displays cannot be listed, currentDisplayNum is kept.
        '''
        if self.uuid == "windowed":
            self.currentDisplayNum = 0
            return 0
        try:
            import Quartz
            import CoreFoundation
            try:
                from ColorSync import CGDisplayCreateUUIDFromDisplayID
            except ImportError:
                from Quartz import CGDisplayCreateUUIDFromDisplayID
            error, active, _ = Quartz.CGGetActiveDisplayList(16, None, None)
            if error: return self.currentDisplayNum
            displayNum = -1
            for iDisplay, displayID in enumerate(active or ()):
                if str(CoreFoundation.CFUUIDCreateString(None, CGDisplayCreateUUIDFromDisplayID(displayID))) == self.uuid:
                    displayNum = iDisplay
                    break
            self.currentDisplayNum = displayNum
        except Exception as error:
            pglMessages.warning(f"Could not check which displays are connected: {error}", level=1)
        return self.currentDisplayNum
    
    # ================================================================
    def getDisplayID(self):
        '''
        CGDirectDisplayID of this display if it is connected (the main display for the
        windowed display), else None
        '''
        try:
            import Quartz
            if self.uuid == "windowed": return Quartz.CGMainDisplayID()
            displayNum = self.refreshDisplayNum()
            if displayNum < 0: return None
            error, active, _ = Quartz.CGGetActiveDisplayList(16, None, None)
            if error or displayNum >= len(active or ()): return None
            return active[displayNum]
        except Exception as error:
            pglMessages.warning(f"Could not find display {self.name}: {error}", level=1)
            return None

    # ================================================================
    def getColorProfile(self):
        '''
        The ICC color profile macOS has for this display, as bytes. When the display is
        connected it is read from macOS and a copy is kept in the display's folder
        (displayProfile/<sha256>.icc), so that it can be shown and used on other
        machines; otherwise the most recently kept copy is returned. Experiments use
        it to convert images and movies to displays without a spectral calibration.

        Returns:
            bytes or None
        '''
        import hashlib
        from .pglCalibration import pglColorSpace
        profileDir = pglSettingsManager.getDisplayDir(self) / "displayProfile"
        displayID = self.getDisplayID()
        profile = pglColorSpace.getDisplayProfile(displayID) if displayID is not None else None
        if profile is not None:
            # keep a copy, named by its hash so each distinct profile is kept once
            try:
                profileFile = profileDir / f"{hashlib.sha256(profile).hexdigest()}.icc"
                if not profileFile.exists():
                    profileDir.mkdir(parents=True, exist_ok=True)
                    profileFile.write_bytes(profile)
                else:
                    profileFile.touch()
            except OSError as error:
                pglMessages.warning(f"Could not keep a copy of the color profile of {self.name}: {error}", level=1)
            return profile
        # not connected: the most recently kept copy
        copies = sorted(profileDir.glob("*.icc"), key=lambda path: path.stat().st_mtime) if profileDir.is_dir() else []
        return copies[-1].read_bytes() if copies else None

    # ================================================================
    def _getColorSyncDevice(self):
        '''
        (ColorSync module, device UUID, profile ID) for assigning color profiles to this display,
        or None (with a warning) if it is not connected or ColorSync is not available
        '''
        try:
            import ColorSync
        except ImportError:
            pglMessages.warning("Changing display color profiles needs pyobjc's ColorSync module. To fix: python -m pip install pyobjc-framework-ColorSync")
            return None
        displayID = self.getDisplayID()
        if displayID is None or self.uuid == "windowed":
            pglMessages.warning(f"Display {self.name} is not connected, so its color profile can't be changed.")
            return None
        uuid = ColorSync.CGDisplayCreateUUIDFromDisplayID(displayID)
        info = ColorSync.ColorSyncDeviceCopyDeviceInfo(ColorSync.kColorSyncDisplayDeviceClass, uuid) or {}
        factory = info.get(ColorSync.kColorSyncFactoryProfiles) or {}
        profileID = info.get(ColorSync.kColorSyncDeviceDefaultProfileID) or factory.get(ColorSync.kColorSyncDeviceDefaultProfileID) or "1"
        return ColorSync, uuid, profileID

    # ================================================================
    def getCustomColorProfile(self):
        '''
        Path of the color profile assigned to this display in place of the one macOS made for
        it (as in System Settings > Displays > Color profile), or None if there is none (or the
        display is not connected)
        '''
        device = self._getColorSyncDevice()
        if device is None: return None
        ColorSync, uuid, profileID = device
        info = ColorSync.ColorSyncDeviceCopyDeviceInfo(ColorSync.kColorSyncDisplayDeviceClass, uuid) or {}
        url = (info.get(ColorSync.kColorSyncCustomProfiles) or {}).get(profileID)
        if url is None: return None
        path = url.path() if hasattr(url, "path") else str(url)
        return str(path) if path else None

    # ================================================================
    def setColorProfile(self, profileFile=None):
        '''
        Assign a color profile to this display, which macOS (ColorSync) then converts colors
        to, as choosing it in System Settings > Displays would. None removes an assigned
        profile, so the display goes back to the one macOS made for it. This changes the
        display for all apps until it is changed back, and macOS reloads the display's gamma
        table, so set it before opening a screen.

        Args:
            profileFile (str or Path, optional): ICC profile file to assign; None to remove the assigned one
        Returns:
            bool: True if it was set
        '''
        device = self._getColorSyncDevice()
        if device is None: return False
        ColorSync, uuid, profileID = device
        import CoreFoundation
        from Foundation import NSURL, NSNull
        if profileFile is not None:
            profileFile = Path(profileFile).expanduser().resolve()
            if not profileFile.is_file():
                pglMessages.warning(f"Color profile {profileFile} does not exist, so it was not assigned to display {self.name}.")
                return False
        value = NSURL.fileURLWithPath_(str(profileFile)) if profileFile is not None else NSNull.null()
        ok = ColorSync.ColorSyncDeviceSetCustomProfiles(ColorSync.kColorSyncDisplayDeviceClass, uuid, {profileID: value, ColorSync.kColorSyncProfileUserScope: CoreFoundation.kCFPreferencesCurrentUser})
        if not ok:
            pglMessages.warning(f"macOS did not accept the color profile {profileFile} for display {self.name}. Check that it is a valid display profile.")
            return False
        return True

    # ================================================================
    def getColorSpace(self):
        '''
        The color profile macOS has for this display (see getColorProfile) as a pglColorSpace
        (primaries and tone curve), or None if there is none or it is not a matrix profile
        '''
        profile = self.getColorProfile()
        if not profile: return None
        from .pglCalibration import pglColorSpace
        return pglColorSpace.fromICC(profile, warn=False)

    def getCalibrations(self):
        '''
        Looks into calibrations direcotry of display to find luminance, temporal and spectral calibrations
        This will populate the fields luminanceCalibration, temporalCalibration and spectrumCalibration
        with a list of directory names of the calibrations
        '''
        
        # get all the luminance calibrations
        luminanceCalibrationDir = pglSettingsManager.getDisplayLuminanceCalibrationDir(displaySettings=self)
        self.luminanceCalibration = pglSettingsManager.getCalibrations(luminanceCalibrationDir, self.luminanceCalibration)
        
        # get all the temporal calibrations
        temporalCalibrationDir = pglSettingsManager.getDisplayTemporalCalibrationDir(displaySettings=self)
        self.temporalCalibration = pglSettingsManager.getCalibrations(temporalCalibrationDir, self.temporalCalibration)

        # get all the spectral calibrations
        spectrumCalibrationDir = pglSettingsManager.getDisplaySpectrumCalibrationDir(displaySettings=self)
        self.spectrumCalibration = pglSettingsManager.getCalibrations(spectrumCalibrationDir, self.spectrumCalibration)

    # ================================================================
    def _getCalibrationDir(self, calibrationType, calibrationName=None):
        '''
        Directory of the selected calibration of one type, or None if none is selected or found.

        Args:
            calibrationType (str): "luminance", "temporal" or "spectrum"
            calibrationName (str, optional): calibration directory name; defaults to the one
                selected in the settings, with "Latest" resolved to the newest one
        '''
        calibrationDir = pglSettingsManager.getDisplayDir(self) / calibrationType
        if not calibrationName:
            selection = getattr(self, f"{calibrationType}Calibration")
            if not selection or selection[0] == 'None':
                return None
            calibrationName = selection[0]
            if calibrationName == 'Latest':
                latest = pglSettingsManager.getLatestCalibration(calibrationDir)
                if latest is None:
                    pglMessages.warning(f"{calibrationType.capitalize()} calibration set to Latest: No {calibrationType} calibrations found for {self.name}")
                    return None
                calibrationName = latest.name
                pglMessages.message(f"{calibrationType.capitalize()} calibration set to Latest: Using {calibrationName} for {self.name}")
        return calibrationDir / calibrationName

    # ================================================================
    def getCalibrationLabels(self, traitName, calibrations):
        '''
        Readable names of the calibration choices of luminanceCalibration, temporalCalibration or
        spectrumCalibration for the settings dialog, e.g. "Dec 20, 2026 19:28 (PR650)" and
        "Latest: Dec 20, 2026 19:28 (PR650)" (see pglSettingsManager.getCalibrationLabels)
        '''
        calibrationType = traitName.replace("Calibration", "")
        return pglSettingsManager.getCalibrationLabels(pglSettingsManager.getDisplayDir(self) / calibrationType, calibrations)

    def plotLuminanceCalibration(self, fig, selected, view="calibration"):
        '''
        load and plot the luminance calibration on the passed in axis

        Args:
            view (str, optional): what to show, one of getLuminanceCalibrationViews(), e.g. "gamma 2.2 validation"
        '''
        if selected == "None":
            return False
        
        if self.luminanceCalibration == 'None':
            pglMessages.message(f"LuminanceCalibration set to None: No luminance calibrations found for {self.name}")
            return False
        else:
            calibration = self.getLuminanceCalibration()
            if calibration is None: return False
            calibration.display(fig=fig, view=view)
        
        return True

    # ================================================================
    def getLuminanceCalibrationViews(self, selected):
        '''
        The views the selected luminance calibration can display (e.g. "calibration", "gamma 1.0 validation",
        "gamma 2.2 validation", "bit depth"), used by the settings dialog for its plot view buttons
        '''
        if selected == "None": return []
        calibration = self.getLuminanceCalibration()
        return calibration.getDisplayViews() if calibration is not None else []
    
    def getLuminanceCalibration(self, calibrationName=None):
        '''
        get the luminance calibration
        '''
        luminanceCalibrationDir = self._getCalibrationDir("luminance", calibrationName)
        if luminanceCalibrationDir is None:
            return

        # load the calibration
        from .pglCalibration import pglDisplayLuminanceCalibrationData
        calibration = pglDisplayLuminanceCalibrationData.load(displayName=self.name, filepath=luminanceCalibrationDir)
        if calibration is None:
            pglMessages.warning(f"Could not load luminance calibration from {luminanceCalibrationDir}") 
            return
       
        return calibration
    
    def setGamma(self, pgl, gamma):
        '''
        Set the gamma using the calibration
        '''
        
        # get the current luminance calibration
        calibration = self.getLuminanceCalibration()
        
        # and set the gamma
        if calibration:
            calibration.setDisplayToGamma(pgl, self, gamma)
        
    def plotTemporalCalibration(self, fig, selected, view="calibration"):
        '''
        load and plot the temporal calibration on the passed in axis

        Args:
            view (str, optional): what to show, one of getTemporalCalibrationViews(), e.g. "validation Dec 26 22:42"
        '''
        if selected == "None":
            return False

        # load the calibration
        calibration = self.getTemporalCalibration()
        if calibration is None:
            pglMessages.warning(f"Could not load temporal calibration for {self.name}") 
            return False

        # display
        calibration.display(fig=fig, view=view)
        
        return True

    # ================================================================
    def getTemporalCalibrationViews(self, selected):
        '''
        The views the selected temporal calibration can display ("calibration" and one per
        temporal validation), used by the settings dialog for its plot view buttons
        '''
        if selected == "None": return []
        calibration = self.getTemporalCalibration()
        return calibration.getDisplayViews() if calibration is not None else []
    
    def getTemporalCalibration(self, calibrationName=None):
        '''
        get the temporal calibration
        '''
        filepath = self._getCalibrationDir("temporal", calibrationName)
        if filepath is None:
            return

        # load the calibration
        from .pglCalibration import pglDisplayTemporalCalibrationData
        calibration = pglDisplayTemporalCalibrationData.load(displayName=self.name, filepath=filepath)
        if calibration is None:
            pglMessages.warning(f"Could not load temporal calibration from {filepath}") 
            return
       
        return calibration

    # ================================================================
    def plotSpectrumCalibration(self, fig, selected, view="calibration"):
        '''
        load and plot the spectral calibration into the passed in figure

        Args:
            view (str, optional): what to show, one of getSpectrumCalibrationViews(), e.g. "color validation"
        '''
        # the color profile macOS has for the display (shown when there is no spectral calibration)
        if view == "macOS profile" or selected == "None":
            colorSpace = self.getColorSpace()
            if colorSpace is None: return False
            colorSpace.display(fig=fig, title=f"{self.name}: macOS color profile '{colorSpace.description}' (from the manufacturer, not measured)")
            return True
        calibration = self.getSpectrumCalibration()
        if calibration is None:
            pglMessages.warning(f"Could not load spectral calibration for {self.name}")
            return False
        calibration.display(fig=fig, view=view, displayProfile=self.getColorSpace() if view == "calibration" else None)
        return True

    # ================================================================
    def getSpectrumCalibrationViews(self, selected):
        '''
        The views the selected spectral calibration can display ("calibration" and, if run, "color validation"),
        plus "macOS profile" (the color profile macOS has for the display) if there is one, used by the
        settings dialog for its plot view buttons
        '''
        profileViews = ["macOS profile"] if self.getColorSpace() is not None else []
        if selected == "None": return profileViews
        calibration = self.getSpectrumCalibration()
        return (calibration.getDisplayViews() if calibration is not None else []) + profileViews

    # ================================================================
    def getSpectrumCalibration(self, calibrationName=None):
        '''
        get the spectral calibration (pglDisplaySpectralCalibrationData)

        Args:
            calibrationName (str, optional): calibration directory name, defaults to the selected one
        '''
        filepath = self._getCalibrationDir("spectrum", calibrationName)
        if filepath is None:
            return None
        from .pglCalibration import pglDisplaySpectralCalibrationData
        calibration = pglDisplaySpectralCalibrationData.load(displayName=self.name, filepath=filepath)
        if calibration is None:
            pglMessages.warning(f"Could not load spectral calibration from {filepath}")
        return calibration


class pglDisplaySettingsList(pglTraitSettings):

    settingsList = List(Instance(pglDisplaySettings), settingsListKey="name", traitDisplayName="Choose display", help="List of display settings")
    buttons = [("Test", "testDisplay")]

    ##########################
    # test display settings
    ##########################
    def testDisplay(self):
        try:
            from pgl import pgl
            pgl = pgl()
            pgl.cleanUp()
            from .pglExperiment import pglExperiment
            from .pglTasks import pglTestTask

            e = pglExperiment(pgl, displaySettings=self.settingsList[0])

            # initialize task
            t = pglTestTask(pgl)
            e.addTask(t)
            
            # open screen
            e.initScreen()
            
            # and run
            e.run()

            # print settings
            if not e.state.runFinishedWithError:
                self.settingsList[0].print()
                self.settingsList[0].displayModes[0].print()
            else:
                # clean up windows just in case the window did no close properly
                pgl.cleanUp()


        except Exception as e:
            pglMessages.warning(f"Could not run test. Error {type(e).__name__}: {e}")    
            return

        
    def __init__(self, settingsList=None):
        super().__init__()
        if settingsList is not None:
            self.settingsList = settingsList

class pglDisplaySettingsWindowed(pglDisplaySettings):
    windowPosition = Tuple(Int(), Int(), labels=("x","y"), default_value=(0, 0), help="Position of window in pixels", visible=True)
    windowSize = Tuple(Int(), Int(), labels=("width","height"), default_value=(800, 600), help="Size of window in pixels", visible=True)
    setDisplayMode = Bool(False, visible=False)
    displayModes = List(Instance(pglDisplayModeSettings), settingsListKey="modeName", hideKey=True, highlightSelector=False, traitDisplayName="pixelDims", contingentOn="setDisplayMode", help="All supported display modes", visible=False)

##################################################
# Settings 
##################################################
class pglSettings(pglTraitSettings):
    
    # pgl.settings() sets its groups out in two columns
    dialogColumns = 2

    name = Unicode("default", help="Display name for these settings")
    displays = List(Instance(pglDisplaySettings), settingsListKey="name", highlightSelector=False, traitDisplayName="choose display", hideAll=True, group="Display", help="Display - to edit display settings run pgl.displaySettings")
    stencil = List(Instance(pglStencilSettings),settingsListKey="name",highlightSelector=False,hideAll=True,traitDisplayName="stencil",help="Stencil to use to mask portions of the screen (used for example in the scanner bore where you may want to mask out regions of the projection beyond the projection screen).\n\nEdit stencils with pgl.stencilSettings().\n\nNone disables stenciling.")
    calibrateForGamma = List(Float, default_value=[0, 1.0, 2.2, 2.4], rowLabel="display settings", help="What gamma to target calibration for:\n\n0.0 = No calibration\n\n1.0=linear\n\n2.2 typical for images/movies\n\n2.4 the BT.1886 video standard\n\nWith colorManagement 'pgl', images and movies look the same whatever is chosen, because they are converted for the gamma table in use.")
    colorBitDepth = Enum(["8 bit", "10 bit", "16 bit float"], sameRow=True, default_value="8 bit", help="Bits per color of the frame buffer.\n\n8 bit (bgra8Unorm) gives 256 levels per primary. \n\n10 bit (bgr10a2Unorm: 10 bits each for red, green and blue plus 2 bits of alpha) gives 1024 levels per primary, if the display chain (GPU, cable and display) supports it; check with pglDisplayCalibration.validateBitDepth. Particular useful for threshold contrast displays. The 2 bits of alpha likely does not matter in practice because alpha blending of a texture for instance happens before the quatization to 2bits. The 2 bits of alpha is not used by mglMetal at all, it would only affect if mglMetal rendered on a semi-transparent background so that you could see other apps and the desktop through, which it does not.\n\n16 bit float (rgba16Float, half float per channel, steps of about 1/2048 near 1) is experimental: macOS may color manage it, and the display connection and panel still limit what is shown. See pgl.setColorBitDepth")
    colorManagement = Enum(["pgl", "macOS"], sameRow=True, default_value="pgl", traitDisplayName="color management", help="Who manages colors on the display.\n\npgl (default): macOS does not color manage what pgl draws, so drawn values go to the display unchanged (apart from the gamma table) and pgl's calibrations fully describe what is shown. Images and movies in a color space such as sRGB are converted to the display on the GPU, using the display's spectral calibration (or its macOS color profile if it has none); see imageColorProfile.\n\nmacOS: frames are tagged as sRGB and macOS (ColorSync) converts them to the display's color profile, mixing the primaries. Luminance calibrations still work if measured in this mode, but color conversions (XYZ, Lab, DKL) are not accurate. Images and movies look as they do in other Mac apps.\n\nCalibrate in the mode you run in.")
    imageColorProfile = Enum(["automatic", "sRGB", "raw"], rowLabel="image/movie color", default_value="automatic", traitDisplayName="color profile", help="Color space of images and movies loaded from files, used to convert them to the display when colorManagement is 'pgl' (ignored for 'macOS').\n\nautomatic: the color profile embedded in the image (or the color tags of the movie); untagged images are taken as sRGB and untagged movies as Rec.709.\n\nsRGB: take every image and movie as sRGB.\n\nraw: no conversion; values go to the display unchanged, like other pgl stimuli.\n\nImages made from numpy arrays are raw unless a colorSpace is given. Override for a single image or movie with the colorSpace argument of pgl.imageCreate or pgl.movie.")
    imageGamma = Enum(["automatic", "1.0", "2.2", "2.4"], sameRow=True, default_value="automatic", traitDisplayName="gamma", help="Tone curve used to decode image and movie values to light (ignored for raw).\n\nautomatic: the curve of the color profile (the sRGB curve for sRGB images, a 2.4 power (BT.1886) for Rec.709 movies).\n\n1.0: values are linear in light.\n\n2.2 or 2.4: a power function.\n\nOverride for a single image or movie with the gamma argument of pgl.imageCreate or pgl.movie.")
    backgroundColor = List(trait=Float(min=0.0, max=1.0), default_value=[0.5, 0.5, 0.5],minlen=3,maxlen=3,group="Screen", help="Background color as a list of RGB values").tag(isRGB=True)
    startScreen = List(Unicode(), default_value=["fixation cross", "blank", "waiting message"],help="What to show on the screen before the experiment starts.\n\nfixation cross: the fixation set under Fixation (a cross or ABC).")
    hideCursor = Bool(False, rowLabel="screen", help="Hide cursor when screen initializes")
    shieldWindow = Bool(True, help="Keep the screen above other apps' windows, dialogs and notifications, so that a pop-up (an update or permission prompt, for example) can't cover the stimulus. A shielded screen also covers pgl's own dialogs and other apps on its display, so turn this off for a window on the display you work on. See pgl.setWindowShield")
    closeScreenOnEnd = Bool(True, rowLabel='end experiment', help="Whether to close the screen when the experiment ends")
    # the fixation tasks and the start screen draw (pglFixation(settings=...) reads these)
    fixationType = Enum(["cross", "ABC"], default_value="cross", rowLabel="fixation", traitDisplayName="type", group="Fixation", help="Kind of fixation drawn by pglFixation (the start screen's fixation cross, fixation tasks):\n\ncross: a plus sign, over a disc in the background color that blocks the stimulus behind it.\n\nABC: the fixation target of Thaler, Schütz, Goodale & Gegenfurtner (2013) Vision Research 76:31-42, a disc with a cross cut through it and a dot at its center, which they found best for steady fixation.")
    fixationLineWidth = Float(0.1, min=0.0, stepButtons=False, decimals=2, sameRow=True, traitDisplayName="line width (deg)", help="Width of the fixation's lines in degrees of visual angle (never thinner than one pixel): the arms of a cross, the bars of ABC.")
    fixationX = Float(0.0, stepButtons=False, decimals=2, rowLabel="position, size (deg)", traitDisplayName="x", help="Horizontal position of the fixation's center in degrees of visual angle (0 is the screen's center, positive is right). A task that places its fixation itself (e.g. at its image's center) uses its own position.")
    fixationY = Float(0.0, stepButtons=False, decimals=2, sameRow=True, traitDisplayName="y", help="Vertical position of the fixation's center in degrees of visual angle (0 is the screen's center, positive is up). A task that places its fixation itself (e.g. at its image's center) uses its own position.")
    fixationSize = Float(1.0, min=0.0, stepButtons=False, decimals=2, sameRow=True, traitDisplayName="size", help="Width of the fixation in degrees of visual angle (the length of a cross's arms end to end, the diameter of ABC's disc).")
    fixationAlpha = Float(1.0, min=0.0, max=1.0, traitDisplayName="alpha", help="Opacity of the fixation: 1 is opaque, 0 is fully transparent, and values between let the stimulus show through. The cross's background disc keeps its own opacity (pglFixation backgroundAlpha).")
    _digitalIO = List(Instance(pglItem),settingsListKey="name",multiSelect=True,style="dropdown",traitDisplayName="digitalIO",group="Devices", help="Select digital output devices and scanner-trigger acquisition.",visible=True)
    # the settings each digitalIO device uses, the one used first: chosen with DigitalIO settings (pglDigitalIOSettings), not shown here
    labJack = List(Instance(pglLabJackSettings),settingsListKey="name",highlightSelector=False,hideAll=True,visible=False,traitDisplayName="LabJack preset",help="LabJack trigger-acquisition preset. Choose it with DigitalIO settings in pgl.settings(); edit presets with pgl.labJackSettings(). Selecting a preset does not enable acquisition; select LabJack digital trigger under digitalIO.")
    datapixx = List(Instance(pglDatapixxSettings),settingsListKey="name",highlightSelector=False,hideAll=True,visible=False,traitDisplayName="DATAPixx settings",help="DATAPixx settings. Choose them with DigitalIO settings in pgl.settings(); edit them with pgl.datapixxSettings().")
    testVolumeTriggers = List(Instance(pglTestVolumeTriggersSettings), settingsListKey="name", highlightSelector=False, hideAll=True, visible=False, traitDisplayName="Test volume triggers settings",
                              help="Test volume triggers settings (delay, TR and number of volumes of the simulated volume triggers). Choose them with DigitalIO settings in pgl.settings(); edit them with pgl.testVolumeTriggersSettings(). Used when Test volume triggers is selected under digitalIO.")
    _devices = List(Instance(pglItem), settingsListKey="name", multiSelect=True, style="dropdown", traitDisplayName="devices", help="Select input devices for responses and scanner triggers", visible=True)
    eyetracker = List(Unicode(), default_value=['None', 'Eyelink', 'TRACKPixx', 'TestEyeTracker'], help="Eyetracker (TestEyeTracker simulates one, with the gaze following the mouse, for running without an eye tracker)")
    startKey = Unicode("space", allow_none=True, rowLabel="keys", traitDisplayName="start", contingentOn="enableStartKey", inlineContingent=True, group="Keys", help="Key to start experiment. Editable only when enable is checked. With startOnVolumeTrigger, the experiment starts on whichever comes first: a volume trigger or this key. With manualPreStart, this key ends the manual pre-start")
    enableStartKey = Bool(True, traitDisplayName="enable", help="Whether startKey starts the experiment. When checked, startKey starts it even with startOnVolumeTrigger set. When unchecked, startKey is ignored: without startOnVolumeTrigger the experiment starts immediately")
    endKey = Unicode("escape", allow_none=True, sameRow=True, traitDisplayName="end", help="Key to end experiment")
    volumeTriggerKey = Unicode("`", allow_none=True, rowLabel='keyboard inputs', traitDisplayName="volume trigger", help="Key press that signals scanner volume acquisition trigger")
    responseKeys = Unicode("1234", sameRow=True, traitDisplayName="response", help="Keys used for subject responses. Use compact characters such as 1234 or asdf, or comma-separated key names such as left,right,up,down,space,return. Other examples include tab,escape,delete,enter,f1,f2. A recognized single name such as left or space denotes one key. Listed order maps to response 0,1,2,etc.")
    specialKeysToEat = Unicode("", rowLabel="eat keys", traitDisplayName="Special keys", contingentOn="eatSpecialKeys", inlineContingent=True, help="Additional keys to suppress from other applications. Use compact characters such as asdf, or comma-separated key names such as a,s,d,f,left,right,up,down,space,return,tab,escape,delete,f1. A recognized single name such as left or space denotes one key. Keys remain available to the experiment; Escape retains its fail-safe behavior.")
    eatSpecialKeys = Bool(False, traitDisplayName="Special", help="Suppress the additional keys entered beside this checkbox.")
    eatKeys = Bool(True, traitDisplayName="Experiment", help="Suppress configured start, end, scanner-volume, and response keys from other applications. Keys remain available to the experiment.")
    eatAllKeys = Bool(False, traitDisplayName="All", rowBreakAfter=True, help="Suppress all captured keyboard keys from other applications. Escape still releases suppression and remains available to end the experiment.")
    startOnVolumeTrigger = Bool(False, rowLabel='start experiment', group="Starting", help="Whether to start the experiment on a keyboard or digital scanner-volume trigger. If enableStartKey is checked, startKey also starts it")
    manualPreStart = Bool(False, help="Whether to manually start the experiment before the volume trigger")
    ignoreInitialVolumes = Int(0, min=0, step=1, help="Number of initial volumes to ignore")
    dataPath = Unicode("~/data",group="Data and recording", help="Path to data directory").tag(isPath=True)
    saveAbortedRunsToTrash = Bool(True, rowLabel="aborted runs", traitDisplayName="save to trash", help="When a run is detected as aborted, saves that run into trash of the session directory")
    verbose = Bool(False, rowLabel="messages", traitDisplayName="verbose", help="Typically set to False so that only essential messages and warnings are printed during experiment run")
    recordFrameTimes = Bool(True, rowLabel="record", traitDisplayName="frame times", help="Record when each frame was presented (and which were dropped), saved with each run in recording.h5. Movie frame times are recorded either way.")
    recordDisplayCommands = Bool(False, traitDisplayName="display commands", help="Also record every drawing command sent to the display, saved with each run in recording.h5, so that the run can be replayed: for example, made into a stimulus movie (makeStimulusMovie). Off by default: it makes each run's recording larger.")
    
    def __init__(self, refreshDisplays=True):
        super().__init__()

        # Recorded-settings restoration must not discover current hardware
        # or replace recorded selections with current presets.
        if refreshDisplays:
            self.reloadDisplays()
            self.reloadStencils()
            self.reloadLabJackSettings()
            self.reloadDatapixxSettings()
            self.reloadTestVolumeTriggersSettings()

    @classmethod
    def load(cls, filename, filesystem=None, refresh=True):
        """Load settings; refresh=False preserves embedded recorded values."""
        obj = super().load(filename=filename, filesystem=filesystem)
        if obj is None:
            pglMessages.warning(f"Could not load settings from {filename}")
            return None

        if refresh:
            obj.reloadDisplays()
            obj.reloadStencils()
            obj.reloadLabJackSettings()
            obj.reloadDatapixxSettings()
            obj.reloadTestVolumeTriggersSettings()
            obj.reconcileDefaults("_digitalIO")
            obj.reconcileDefaults("_devices")
            obj.reconcileDefaults("eyetracker")

        return obj

    @classmethod
    def fromJSONdict(cls, data, type="all", filename=None):
        """
        Restore settings without discovering displays or current presets.

        Ordinary loading ignores obsolete top-level LabJack trigger fields.
        Move the old trigger-device choice to digitalIO, preserving selection.

        Historical settings are not populated with today's LabJack default.
        Normal load(refresh=True) resolves defaults afterward.

        Strict restoration rejects documents requiring these changes rather
        than silently discarding or rewriting serialized metadata.
        """
        from .pglSerialize import _pglStrictRestorePath

        if not isinstance(data, dict):
            raise TypeError("Settings restoration requires a dictionary")

        obsoleteFields = {
            "volumeTriggerChannel",
            "volumeTriggerEdge",
            "labJackMigration",
        }.intersection(data)

        oldDevices = data.get("_devices", [])
        legacyItems = [
            item for item in oldDevices
            if isinstance(item, pglItem)
            and item.name.casefold() == "labjack digital trigger"
        ]

        if _pglStrictRestorePath.get() is not None and (obsoleteFields or legacyItems):
            raise ValueError(
                "These settings contain obsolete trigger fields or device "
                "selection metadata. Ordinary loading supports them, but "
                "strict restoration cannot discard or change that metadata."
            )

        # Do not mutate the decoded source objects or their selection flags.
        restoredData = deepcopy(data)

        # Obsolete fields are not acquisition configuration anymore.
        for fieldName in obsoleteFields: restoredData.pop(fieldName)

        if legacyItems:
            devices = list(restoredData["_devices"])
            movedItems = [
                item for item in devices
                if isinstance(item, pglItem)
                and item.name.casefold() == "labjack digital trigger"
            ]
            restoredData["_devices"] = [
                item for item in devices
                if not (
                    isinstance(item, pglItem)
                    and item.name.casefold() == "labjack digital trigger"
                )
            ]

            # Preserve ordinary choices when an old document omitted this list.
            digitalIO = list(restoredData.get("_digitalIO", [
                pglItem(name="DATAPixx"),
                pglItem(name="LabJack"),
                pglItem(name="LabJack digital trigger"),
                pglItem(name="Test volume triggers"),
            ]))

            matching = [
                item for item in digitalIO
                if isinstance(item, pglItem)
                and item.name.casefold() == "labjack digital trigger"
            ]

            if not matching:
                matching = [pglItem(name="LabJack digital trigger")]
                digitalIO.extend(matching)

            # Preserve an enabled selection from either location.
            selected = any(item.isSelected for item in movedItems + matching)
            for item in matching:
                item.name = "LabJack digital trigger"
                item.isSelected = selected

            restoredData["_digitalIO"] = digitalIO

        obj = cls(refreshDisplays=False)
        obj.updateTraitsFromDict(restoredData, filename=filename)
        return obj

    ################################################################
    # Default input-device choices
    ################################################################
    @default("_devices")
    def _defaultDevices(self):
        """Create fresh non-digital input choices for each settings instance."""
        return [pglItem(name="RESPONSEPixx")]
            
    @property
    def digitalIO(self):
        return [d.name for d in self._digitalIO if d.isSelected]

    @property
    def devices(self):
        return [d.name for d in self._devices if d.isSelected]
    
    @default("username")
    def _defaultUsername(self):
        try:
            return getpass.getuser()
        except (ImportError, KeyError, OSError):
            pglMessages.warning("Could not determine the OS username. Set username in pglSettings before saving to the data store.", level=0)
            return ""
    
    #classmethod
    def reconcileDefaults(self, traitName):
        """
        Append missing defaults and normalize capitalization.

        Supports string lists and object lists with settingsListKey metadata.
        Preserves loaded order, custom entries, and other object settings.
        """
        trait = self.traits().get(traitName)
        if not isinstance(trait, List):
            raise TypeError(f"{traitName!r} must be a List trait")

        # trait_defaults also supports defaults defined with @default.
        defaultValues = self.trait_defaults(traitName)
        loadedValues = list(getattr(self, traitName))
        keyName = trait.metadata.get("settingsListKey")

        def getName(item):
            name = getattr(item, keyName) if keyName else item
            if not isinstance(name, str):
                raise TypeError(
                    f"{traitName!r} must contain strings or objects "
                    "with a string settingsListKey"
                )
            return name

        defaultsByName = {
            getName(item).casefold(): item
            for item in defaultValues
        }

        # Correct capitalization without replacing loaded objects.
        loadedNames = set()

        for index, item in enumerate(loadedValues):
            foldedName = getName(item).casefold()
            loadedNames.add(foldedName)

            if foldedName in defaultsByName:
                defaultItem = defaultsByName[foldedName]

                if keyName:
                    defaultName = getName(defaultItem)
                    if getName(item) != defaultName:
                        setattr(item, keyName, defaultName)
                else:
                    loadedValues[index] = defaultItem

        # Copy missing defaults so mutable objects are not shared.
        for defaultItem in defaultValues:
            foldedName = getName(defaultItem).casefold()

            if foldedName not in loadedNames:
                loadedValues.append(deepcopy(defaultItem))
                loadedNames.add(foldedName)

        # Reassign rather than mutate the trait list in place.
        setattr(self, traitName, loadedValues)
        
    def save(self, filename=None, filesystem=None, filesystemPrefix=None):
        '''
        save
        
        Args:
            filename: Filename to save to, if ommitted, will generate path and filename using pglSettingsManager.getSettingsDir
        '''
        # get the filename
        if not filename: filename = self.saveDir()

        super().save(filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix)
        pglMessages.message(f"Saved settings to {filename}")
        
    def saveDir(self):
        return pglSettingsManager.getSettingsDir() / f"{pglStorage.makeValidFilename(self.name)}.json"

    
    # ========================================================================
    def reloadDisplays(self, selected=None, overwrite=False):
        '''
        reload the displays so we have the most up-to-date display settings to choose from
        
        Args:
            Selected (pglDisplaySettings): If set, puts the selected display on top of the dispaly list
            overwrite (Bool): If True, uses the selected and updates only the currentDispalyNum from loaded
                used for pgl.displaySettings button callback (which doesn't update from saved)
        '''

        # load all the display settings
        displays = pglSettingsManager.getDisplaySettings()
        if displays is None: return
        
        if selected is None:
            if self.displays is None or len(self.displays) == 0:
                # no selection, no existing displays, just use default list
                self.displays = displays
                return
            else:
                # get selected from top of existing list
                selected = self.displays[0]
                
        # if displays is not empty, then see if the selected display (the one on top)
        # matches one of the newly loaded displays
        if displays:
            if selected in displays:
                # get the currentDisplayNum
                selectedMatch = displays.pop(displays.index(selected))
                # if overwrite then just copy currentDisplayNum
                if overwrite:
                    selected.currentDisplayNum = selectedMatch.currentDisplayNum
                else:
                    # if not overwrite, then get the latest version of the display
                    # which loads from disk and updates selectf ields like currentDisplayNum
                    # from current settings
                    selected = selectedMatch
                displays.insert(0, selected)
            else:
                displays.insert(0, selected)
            self.displays = displays
        else:
            if selected in self.displays:
                self.displays.pop(self.displays.index(selected))
                self.displays.insert(0, selected)
            else:
                self.displays.insert(0, selected)
                
    ################################################################
    # Default stencil selection
    ################################################################
    @default("stencil")
    def _defaultStencil(self):
        # A fixed identity distinguishes the no-stencil option from presets.
        # Construct a fresh object for each settings instance.
        return [
            pglStencilSettings(
                name="None",
                uuid="pgl-stencil-none",
                useCircle=False,
                usePolygon=False,
            )
        ]

    ################################################################
    # reloadStencils
    ################################################################
    def reloadStencils(self):
        """
        Refresh available stencil presets while preserving the selection.

        Match by UUID so renaming a preset preserves its selection.
        If a selected preset was deleted, retain its saved definition rather
        than silently removing the experiment's mask.
        """
        # Preserve the currently selected preset.
        selected = self.stencil[0] if self.stencil else None

        # Build a fresh no-stencil option and load current saved presets.
        noneStencil = self._defaultStencil()[0]
        available = [noneStencil] + pglSettingsManager.getStencilSettings()

        if selected is None:
            self.stencil = available
            return

        # Refresh the selected definition from disk when it still exists.
        matchingIndex = next(
            (
                index
                for index, preset in enumerate(available)
                if preset.uuid == selected.uuid
            ),
            None,
        )

        if matchingIndex is not None:
            available.insert(0, available.pop(matchingIndex))
        else:
            # Keep the recorded definition available if its source was removed.
            available.insert(0, selected)
            pglMessages.warning(
                f"Stencil preset '{selected.name}' is no longer in the preset "
                "directory. Keeping its saved definition in these settings."
            )

        # Selected-first order is the dialog's existing selection convention.
        self.stencil = available
        
    ################################################################
    # Default digital-IO choices
    ################################################################
    @default("_digitalIO")
    def _defaultDigitalIO(self):
        """Create independent input/output selection objects."""
        return [
            pglItem(name="DATAPixx"),
            pglItem(name="LabJack"),
            pglItem(name="LabJack digital trigger"),
            pglItem(name="Test volume triggers"),
        ]

    ################################################################
    # Refresh named presets while preserving explicit selection
    ################################################################
    def reloadLabJackSettings(self):
        """
        Refresh available presets without replacing a missing selected preset.

        An empty selection resolves to the explicitly marked saved default.
        Existing selections match by UUID, not by name.

        Does not save or repair preset files.
        """
        selected = self.labJack[0] if self.labJack else None
        available = pglSettingsManager.getLabJackSettings(returnSettingsList=True)

        if selected is None:
            if not available:
                self.labJack = []
                return

            defaults = [preset for preset in available if preset.isDefault]
            if len(defaults) != 1:
                raise ValueError("Select exactly one default LabJack preset before using it")

            selected = defaults[0]

        matching = next(
            (preset for preset in available if preset.uuid == selected.uuid),
            None,
        )

        if matching is not None:
            selected = matching
        elif available or self.labJack:
            pglMessages.message(
                f"Keeping embedded LabJack preset {selected.name!r}; "
                "its UUID is not present in the saved preset directory."
            )

        self.labJack = [selected] + [
            preset for preset in available if preset.uuid != selected.uuid
        ]

    ################################################################
    # Refresh the DATAPixx settings to choose from
    ################################################################
    def reloadDatapixxSettings(self):
        """The saved DATAPixx settings to choose from, the one chosen first (matched by UUID; one no longer saved is kept),
        or with none chosen the default. Does not save anything."""
        self.datapixx = pglSettingsManager._chosenFirst(pglSettingsManager.getDatapixxSettings(returnSettingsList=True), self.datapixx[0] if self.datapixx else None, "DATAPixx")

    ################################################################
    # Refresh the test volume triggers settings to choose from
    ################################################################
    def reloadTestVolumeTriggersSettings(self):
        """The saved test volume triggers settings to choose from, the one chosen first (matched by UUID; one no longer saved is
        kept), or with none chosen the default. Does not save anything."""
        self.testVolumeTriggers = pglSettingsManager._chosenFirst(pglSettingsManager.getTestVolumeTriggersSettings(returnSettingsList=True),
                                                                  self.testVolumeTriggers[0] if self.testVolumeTriggers else None, "test volume triggers")

    ################################################################
    # The test volume triggers settings a run uses
    ################################################################
    def getTestVolumeTriggersSettings(self):
        """The test volume triggers settings these settings use (Test volume triggers under digitalIO), as a copy: the one chosen
        (testVolumeTriggers, first), else the saved default, else unsaved defaults (pglTestVolumeTriggersSettings())."""
        chosen = self.testVolumeTriggers[0] if self.testVolumeTriggers else pglSettingsManager.getTestVolumeTriggersSettings()
        return deepcopy(chosen) if chosen is not None else pglTestVolumeTriggersSettings(name="Default test volume triggers")

    ################################################################
    # Resolve a validated acquisition snapshot
    ################################################################
    def getLabJackPreset(self):
        """
        Return an independent, validated selected LabJack preset.

        No discovery, hardware access, settings mutation, or persistent writes.
        Normal settings refresh supplies the saved default when unselected.
        """
        if not self.labJack:
            raise ValueError(
                "No LabJack preset is selected. Create a default with "
                "labJackSettings(), then reload/select it in settings."
            )

        selected = self.labJack[0]
        if not isinstance(selected, pglLabJackSettings):
            raise TypeError("Selected LabJack preset has an unexpected type")

        selected.getDigitalReadConfig()
        return deepcopy(selected)    

        
                        
class pglSettingsList(pglTraitSettings):

    # the dialog (pgl.settings()): its settings' groups in two columns
    dialogColumns = 2
    settingsList = List(Instance(pglSettings), buttons=True, setDefault=True, settingsListKey="name", traitDisplayName="Choose settings", help="List of settings")
    # Test, then (a button's width apart) the dialogs for what these settings choose from; the eye tracker's and the
    # digitalIO devices' are gray until one is chosen (their checks: see _pglTraitsDialog._refreshCustomButtons)
    buttons = [("Test", "testDisplay"), None, ("Display settings", "editDisplaySettings"), ("Eye tracker settings", "editEyeTrackerSettings", "canEditEyeTrackerSettings"),
               ("DigitalIO settings", "editDigitalIOSettings", "canEditDigitalIOSettings")]

    ##########################
    # edit the display settings
    ##########################
    def editDisplaySettings(self):
        """Edit the display settings (pgl.displaySettings()), the shown settings' display first.
        These settings then use what was saved; True tells the dialog to show them again."""
        try:
            pglSettingsManager.displaySettings(settings=self.settingsList[0])
            for settings in self.settingsList: settings.reloadDisplays()
        except Exception as error:
            pglMessages.warning(f"Could not edit the display settings. Error {type(error).__name__}: {error}")
        return True

    ##########################
    # edit the eye tracker settings
    ##########################
    def canEditEyeTrackerSettings(self):
        """Whether Eye tracker settings is enabled: the shown settings' eye tracker has settings to edit. Returns (enabled, tooltip)."""
        eyeTracker = (list(self.settingsList[0].eyetracker) or ["None"])[0] if self.settingsList else "None"
        if str(eyeTracker).lower() in pglSettingsManager._eyeTrackerSettingsClasses(): return True, f"Edit the {eyeTracker} settings (pgl.eyeTrackerSettings())"
        if str(eyeTracker) == "None": return False, "Choose an eyetracker (under Devices) to edit its settings"
        return False, f"{eyeTracker} has no settings to edit"

    # ========================================================================
    def editEyeTrackerSettings(self):
        """Edit the settings of the shown settings' eye tracker (pgl.eyeTrackerSettings()).
        They are saved in the eye tracker's own file, so nothing here changes."""
        eyeTracker = (list(self.settingsList[0].eyetracker) or ["None"])[0]
        enabled, why = self.canEditEyeTrackerSettings()
        if not enabled:
            pglMessages.warning(f"{why}.", level=1)
            return None
        try:
            pglSettingsManager.eyeTrackerSettings(eyeTracker=eyeTracker)
        except Exception as error:
            pglMessages.warning(f"Could not edit the {eyeTracker} settings. Error {type(error).__name__}: {error}")
        return None

    ##########################
    # choose the digitalIO devices' settings
    ##########################
    @staticmethod
    def _digitalIODevices(settings):
        """The digitalIO devices with settings that settings choose (LabJack, which also does LabJack digital trigger, DATAPixx, and Test
        volume triggers), as (useLabJack, useDatapixx, useTestVolumeTriggers)."""
        chosen = [name.casefold() for name in settings.digitalIO]
        return any(name.startswith("labjack") for name in chosen), any(name.startswith("datapixx") for name in chosen), "test volume triggers" in chosen

    # ========================================================================
    def canEditDigitalIOSettings(self):
        """Whether DigitalIO settings is enabled: the shown settings choose a digitalIO device. Returns (enabled, tooltip)."""
        chosen = self.settingsList[0].digitalIO if self.settingsList else []
        if not chosen: return False, "Choose a digitalIO device (under Devices) to choose its settings"
        return True, f"Choose which settings {', '.join(chosen)} use{'s' if len(chosen) == 1 else ''}, and edit them"

    # ========================================================================
    def editDigitalIOSettings(self):
        """
        Choose which saved settings each digitalIO device chosen uses (pglDigitalIOSettings), the one used kept first in
        these settings (labJack, datapixx, testVolumeTriggers), with a button for each device to edit its settings. A device chosen with no saved
        settings gets a default saved first, to choose. True tells the dialog to show the settings again.
        """
        settings = self.settingsList[0]
        useLabJack, useDatapixx, useTestVolumeTriggers = self._digitalIODevices(settings)
        try:
            # each device shown needs saved settings to choose from
            if useLabJack and not pglSettingsManager.getLabJackSettings(returnSettingsList=True):
                pglLabJackSettings(name="Default LabJack", isDefault=True).save()
                pglMessages.message("Saved default LabJack settings (Default LabJack) to choose from; edit them with LabJack settings.")
            if useDatapixx and not pglSettingsManager.getDatapixxSettings(returnSettingsList=True):
                pglDatapixxSettings(name="Default DATAPixx", isDefault=True).save()
                pglMessages.message("Saved default DATAPixx settings (Default DATAPixx) to choose from; edit them with DATAPixx settings.")
            if useTestVolumeTriggers and not pglSettingsManager.getTestVolumeTriggersSettings(returnSettingsList=True):
                pglTestVolumeTriggersSettings(name="Default test volume triggers", isDefault=True).save()
                pglMessages.message("Saved default test volume triggers settings (Default test volume triggers) to choose from; edit them with Test volume triggers settings.")
            settings.reloadLabJackSettings()
            settings.reloadDatapixxSettings()
            settings.reloadTestVolumeTriggersSettings()
            chosen = pglDigitalIOSettings(useLabJack=useLabJack, labJack=list(settings.labJack), useDatapixx=useDatapixx, datapixx=list(settings.datapixx),
                                          useTestVolumeTriggers=useTestVolumeTriggers, testVolumeTriggers=list(settings.testVolumeTriggers))
            modified = pglDialogs.traitsDialog(chosen)
            # settings edited there are saved: every settings here chooses from them as saved, the one chosen there first
            for each in self.settingsList:
                each.reloadLabJackSettings()
                each.reloadDatapixxSettings()
                each.reloadTestVolumeTriggersSettings()
            if modified is not None:
                if useLabJack and modified.labJack: pglSettingsManager._moveToTop(settings.labJack, modified.labJack[0])
                if useDatapixx and modified.datapixx: pglSettingsManager._moveToTop(settings.datapixx, modified.datapixx[0])
                if useTestVolumeTriggers and modified.testVolumeTriggers: pglSettingsManager._moveToTop(settings.testVolumeTriggers, modified.testVolumeTriggers[0])
        except Exception as error:
            pglMessages.warning(f"Could not choose the digitalIO settings. Error {type(error).__name__}: {error}")
        return True

    ##########################
    # test display settings
    ##########################
    def testDisplay(self):
        try:
            # imports (inside function to avoid circular imports)
            from .pglExperiment import pglExperiment
            from .pglTasks import pglTestTask
            from pgl import pgl
            
            # init pgl
            pgl = pgl()

            # init experiment
            e = pglExperiment(pgl, settings=self.settingsList[0])
                    
            # initialize task
            e.addTask(pglTestTask(pgl))
            
            # open screen
            e.initScreen()
            
            # and run
            e.run()
            
            if not e.state.runFinishedWithError:
                # print settings
                self.settingsList[0].print()
                self.settingsList[0].displays[0].print()
                self.settingsList[0].displays[0].displayModes[0].print()
            else:
                # clean up windows just in case the window did no close properly
                pgl.cleanUp()

        except Exception as e:
            pglMessages.warning(f"Could not run test. Error {type(e).__name__}: {e}")    
            return
        
    def __init__(self, settingsList=None):
        super().__init__()
        if settingsList is not None:
            self.settingsList = settingsList


################################################################
# pglLauncher
################################################################
# =====================================================================
def main():
    """The pglLauncher command and the PGL Launcher app: open the pgl launcher (pgl.launcher()) until it is closed.

    It lists the tasks in pgl (tasks defined in a notebook need pgl.launcher() in
    that notebook). It shows its dialogs itself, so they belong to its Dock icon
    (and Keep in Dock keeps PGL Launcher); windows opened in other processes,
    such as a run's output log, show its name and icon.
    """
    import os
    import sys
    from .pglDialog import _pglDesktopApp
    # Started from a launcher there may be no terminal (on Windows, no stdout or stderr at all)
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None: setattr(sys, name, open(os.devnull, "w"))
    app = _pglDesktopApp.LAUNCHER.start()
    # one dialog closes before the next opens: that must not quit the application
    app.setQuitOnLastWindowClosed(False)
    _pglDesktopApp.dialogsInProcess = True
    _pglDesktopApp.LAUNCHER.markEnvironment()
    # runs need keyboard access (macOS Accessibility permission): ask now, rather than at the first Run
    # (Not now opens the launcher anyway, and Run asks again)
    from .pglKeyboardMouse import pglKeyboardMouse
    pglKeyboardMouse.ensureAccessibilityPermission(atStart=True)
    pglSettingsManager.launcher()


#####################################################################
class pglLauncher(pglTraitSettings):
    """
    A dialog of full width buttons that open other pgl dialogs (pgl.launcher()).
    Each button is a Bool trait with isButton=True whose name is the
    pglSettingsManager method it runs. The launcher stays open until Close
    (pglDialogs.liveDialog): clicking a button grays it while the method runs
    in the caller's process (so changes reach the pgl session), then it shows
    what that changed. At the top, study is a
    dropdown of the studies in the database (studyNames, or No study), task one
    of task classes (pglTask.getSubclasses, shown with No study) and settingsName
    one of the saved settings (default first), all filled in by pgl.launcher().
    The subjectID (set with its button, which shows it once set) enables Run;
    with a study, runChoice chooses the run of the subject's session to run
    (runLabels, one per run), and Run says which. Choosing another study, run
    or database presses the hidden reopen button, so pgl.launcher() shows what
    that changes. The subjectID, Task parameters and Run
    buttons are handled by pgl.launcher() itself, and a button whose method
    takes a settings argument gets the settings selected. Under Database,
    Upload to database turns green when runs of the selected task (and
    subject, if set) are not yet in the database (checked in a background thread).
    """
    dialogTitle = "pgl"
    dialogButtons = "close"
    # reopen where it was last moved to
    dialogPositionKey = "pglLauncher"

    study = Unicode("", choicesFunction="getStudyChoices", choicesOn=["studyNames"], pressOnChange="reopen", fullWidth=True, displayFormat="Study: {}", section="Experiment", traitDisplayName="Study", help="The study to run, from those in the database chosen under Database: Set subjectID then finds the subject's next session, and Run runs its runs in order. No study: choose a task to run instead")
    task = List(Unicode(), default_value=[], fullWidth=True, displayFormat="Task: {}", itemLabelsFunction="getTaskLabels", contingentOn="inStudy", contingentValues=[False], contingentHide=True, traitDisplayName="Task", help="Task to run: every subclass of pglTask in pgl and in this session (the selected one is first)")
    taskParameters = Bool(False, isButton=True, contingentOn="inStudy", contingentValues=[False], contingentHide=True, traitDisplayName="Task parameters", help="Set the arguments the task is created with (its __init__ parameters), starting from their defaults")
    setSubjectID = Bool(False, isButton=True, valueTrait="subjectID", displayFormat="subjectID: {}", traitDisplayName="Set subjectID", help="Set the ID of the subject to run (of the study's form, e.g. s0123: without a study, the letter s and four digits). With a study, it finds the subject's next session and lists its runs. Run is enabled once it is set")
    subjectID = Unicode("", visible=False, help="ID of the subject to run, set with the subjectID button")
    runChoice = Unicode("", choicesFunction="getRunChoices", choicesOn=["runLabels", "subjectID"], pressOnChange="reopen", fullWidth=True, contingentOn=["inStudy", "hasRuns"], contingentHide=["inStudy"], traitDisplayName="Run to run", help="The run of the subject's session that Run runs: the next in its session plan's run order, or another chosen here (a block random run plan's run shows the run plan the block chose for it, then the block). Its settings are chosen in Settings to use")
    settingsName = List(Unicode(), default_value=[], fullWidth=True, displayFormat="Settings: {}", traitDisplayName="Settings to use", help="Settings the task runs with (display, eye tracker, devices and keys): the saved pgl settings, starting with the default ones (in a study, those of the run shown: its run plan's, or its session plan's). Edit them with Settings")
    run = Bool(False, isButton=True, buttonStyle="run", contingentOn=["subjectID", "runnable"], labelFunction="getRunLabel", disabledLabel="Run (subjectID not set)", section="", traitDisplayName="Run", help="Run an experiment for the subject, with the settings selected above: the run shown of the study's session (then the launcher moves on to the next), or without a study, the task and its parameters (enabled once the subjectID is set)")
    settings = Bool(False, isButton=True, section="Settings", traitDisplayName="Settings", help="Edit pgl settings: the display, resolution, eye tracker and devices each experiment uses")
    displaySettings = Bool(False, isButton=True, traitDisplayName="Display settings", help="Edit display settings: size, distance, calibrations and color management")
    eyeTrackerSettings = Bool(False, isButton=True, traitDisplayName="Eye tracker settings", help="Edit settings for the eye tracker of the settings selected above")
    labJackSettings = Bool(False, isButton=True, traitDisplayName="LabJack settings", help="Edit the named LabJack presets")
    databaseName = List(Unicode(), default_value=[], fullWidth=True, displayFormat="Database: {}", pressOnChange="reopen", section="Database", traitDisplayName="Database to use", help="Database runs are uploaded to: the saved database settings, starting with the default ones. Edit them with Database settings")
    databaseSettings = Bool(False, isButton=True, traitDisplayName="Database settings", help="Edit database settings: where each database is, and which is the default")
    uploadToDatabase = Bool(False, isButton=True, checkFunction="checkUpload", checkOn=["task", "settingsName", "databaseName"], displayFormat="Upload to database ({})", traitDisplayName="Upload to database", help="Save the runs of the task selected above (for the subjectID if it is set, otherwise for all subjects) that are not yet in the database, as raw sessions (a session with new runs is saved whole). Enabled (green) once the database has been checked and there are runs to upload")
    # set by pgl.launcher(): the dialog runs in its own process, so these are traits (saved with the launcher)
    dataPaths = Dict(visible=False, help="Where each settings saves runs (dataPath), by settings name")
    taskSaveNames = Dict(visible=False, help="Folder each task's runs are saved in (its camelCase taskName), by task class name")
    uploadChecks = Dict(visible=False, help="Results of checkUpload by folder, subjectID and database, passed by pgl.launcher() from one launcher to the next, and cleared after Run and Upload")
    uploadMarker = Unicode("", visible=False, help="Marker file of an upload running in its own window (see pglLauncher.startUpload); it is removed when the upload ends")
    uploadKey = Unicode("", visible=False, help="The upload check (folder|subjectID|database) of the upload running, which waits for it")
    # the study's part, set by pgl.launcher(): the studies to choose from, and the runs of the subject's session
    reopen = Bool(False, isButton=True, visible=False, help="Pressed by choosing another study, run or database: pgl.launcher() shows what they change (e.g. the studies of another database, or the runs of another study)")
    studyNames = List(Unicode(), visible=False, help="The names of the studies in the database chosen (the study dropdown's choices, after No study)")
    inStudy = Bool(False, visible=False, help="Whether a study is chosen (its runs are run, rather than a task chosen here)")
    runLabels = List(Unicode(), visible=False, help="The runs of the subject's session in the study, one label each (pglPlannedRun.getLabel): the choices of runChoice, by their index")
    hasRuns = Bool(False, visible=False, help="Whether the subject's session has runs to choose from")
    runnable = Bool(True, visible=False, help="Whether Run can run once the subjectID is set (in a study, once its session has runs)")

    # the file (in ~/.pgl) keeping what the launcher chose last, for the next time it opens (loadChoices, saveChoices), and what it keeps
    CHOICES_FILE = "launcher.json"
    CHOICE_NAMES = ("study", "task", "settingsName", "databaseName")

    # ================================================================
    def getStudyChoices(self):
        """The study dropdown's choices: No study (""), then the studies in the database (studyNames)."""
        return [("", "No study (choose a task)")] + [(name, name) for name in self.studyNames]

    # ================================================================
    def getRunChoices(self):
        """The run dropdown's choices: each run of the subject's session (runLabels) by its index, or a note of why there are none."""
        if self.runLabels: return [(str(index), label) for index, label in enumerate(self.runLabels)]
        return [("", "Runs: set the subjectID to list the runs of their next session" if not self.subjectID else "Runs: none to run")]

    # ================================================================
    def getRunLabel(self):
        """What Run says: in a study, which run it runs ("Run 2: bars left"), or why it can't yet."""
        if not self.subjectID: return "Run (subjectID not set)"
        if not self.inStudy: return "Run"
        if not self.runLabels: return "Run (no runs to run)"
        return self.runLabels[int(self.runChoice)] if self.runChoice.isdigit() and int(self.runChoice) < len(self.runLabels) else self.runLabels[0]

    # ================================================================
    @staticmethod
    def readStudies(databaseName=None):
        """
        The studies in the database with settings databaseName (the default
        database if None), as pglDatabase.getStudies records: [] without
        database settings, None if they could not be read (with a warning).
        """
        from .pglDatabase import pglDatabase
        databaseSettings = pglDatabase.getSettings(settingsName=databaseName)
        if databaseSettings is None or not (getattr(databaseSettings, "databasePath", "") or "").strip(): return []
        return pglDatabase.getStudies(settingsName=databaseSettings.name)

    # ================================================================
    @staticmethod
    def loadSubjectRuns(record, subjectID, databaseName=None, askToEnroll=False):
        """
        The next session subject subjectID runs in a study (record: its
        pglDatabase.getStudies record; pglStudy.getNextPlannedSession) and its
        runs (pglPlannedSession.getRuns), for pgl.launcher(). A subject not
        enrolled in it is, with askToEnroll, asked about (Enroll enrolls them);
        otherwise the launcher says so.

        Returns:
            tuple: (pglPlannedSession, list of pglPlannedRun), or None if there is
            none (with a warning or a message saying why)
        """
        from .pglStudy import pglStudy
        name = record["name"]
        prefix, digits = record["subjectIDPrefix"], record["subjectIDDigits"]
        if not pglSubjectID.isValid(subjectID, prefix, digits):
            pglMessages.message(f"Subject {subjectID} is not in study {name!r}: its subject IDs are {pglSubjectID.formatText(prefix, digits)}.\n\nSet the subjectID of one of its subjects.")
            return None
        # as it is now (subjects may have been enrolled since the studies were read)
        study = pglStudy.loadStudy(record["studyID"], settingsName=databaseName)
        if study is None: return None
        if subjectID not in study.getSubjectIDs():
            if not askToEnroll:
                pglMessages.message(f"Subject {subjectID} is not enrolled in study {name!r}, so the subjectID was cleared.\n\nSet the subjectID of one of its subjects (or enroll them).")
                return None
            answer = pglDialogs.confirm(f"Subject {subjectID} is not enrolled in study {name!r}.", title="Enroll subject",
                                        details=f"Enroll them to run the study's sessions with them: study {name!r} has {len(study.getSubjectIDs())} of {study.targetSubjects} subjects enrolled so far. Cancel keeps the subjectID as it was.",
                                        confirmButtonText=f"Enroll {subjectID}")
            if answer is not True or study.enrollSubject(subjectID, settingsName=databaseName) is None: return None
        session = study.getNextPlannedSession(subjectID, settingsName=databaseName)
        if session is None: return None
        runs = session.getRuns()
        pglMessages.print(f"Subject {subjectID}, study {name}: session {session.number} of {session.nSessions}, {session.sessionPlan.name} ({len(runs)} run{'s' if len(runs) != 1 else ''}).")
        return session, runs

    # ================================================================
    @classmethod
    def loadChoices(cls):
        """What the launcher chose last (CHOICE_NAMES: study, task, settingsName and databaseName, by name), from ~/.pgl/launcher.json; {} if there is none."""
        import json
        path = pglSettingsManager.getPGLSettingsDir() / cls.CHOICES_FILE
        try:
            if not path.is_file(): return {}
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            pglMessages.warning(f"The launcher's last choices could not be read, so it starts as new.\n\n{path}: {error}", level=1)
            return {}
        return {name: saved[name] for name in cls.CHOICE_NAMES if isinstance(saved, dict) and isinstance(saved.get(name), str)}

    # ================================================================
    @classmethod
    def saveChoices(cls, **choices):
        """Keep what the launcher chose (CHOICE_NAMES, e.g. study="vwfa pilot") in ~/.pgl/launcher.json, for the next time it opens."""
        import json
        path = pglSettingsManager.getPGLSettingsDir() / cls.CHOICES_FILE
        saved = {name: str(value or "") for name, value in choices.items() if name in cls.CHOICE_NAMES}
        try:
            if cls.loadChoices() == saved: return
            path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            pglMessages.warning(f"The launcher's choices could not be kept for the next time it opens.\n\n{path}: {error}", level=1)

    # ================================================================
    def getButtonNames(self):
        """
        Names of the button traits, in the order they are shown
        """
        # class definition order (traits() is alphabetical), subclass buttons after the base class's
        names = [name for cls in reversed(type(self).__mro__) for name, trait in cls.__dict__.items() if isinstance(trait, TraitType) and trait.metadata.get("isButton", False)]
        return list(dict.fromkeys(names))

    # ================================================================
    def getPressedButton(self):
        """
        Name of the button that closed the dialog, or None if none was pressed
        """
        return next((name for name in self.getButtonNames() if getattr(self, name)), None)

    # ================================================================
    def getUploadFolder(self):
        """
        Folder holding the selected task's runs, dataPath/experimentSaveName (the
        experiment is named after the task, see pglSettingsManager._runLauncherTask),
        or None if the task or settings is not set. Uses dataPaths and taskSaveNames,
        set by pgl.launcher().
        """
        task = self.task[0] if self.task else None
        settingsName = self.settingsName[0] if self.settingsName else None
        if task not in self.taskSaveNames or not self.dataPaths.get(settingsName): return None
        return Path(self.dataPaths[settingsName]).expanduser() / self.taskSaveNames[task]

    # ================================================================
    def checkUpload(self):
        """
        Check for the Upload to database button, run in a background thread:
        whether runs of the selected task (for the subjectID, if set, otherwise
        for all subjects) are not yet in the database. Results are kept in
        uploadChecks, which pgl.launcher() passes from one launcher to the next.

        Returns:
            tuple: (isReady, label, details): label is shown in the button, e.g.
            "3 new runs", or why it is gray, e.g. "database unavailable"; details
            are added to its tooltip
        """
        folder = self.getUploadFolder()
        if folder is None: return (False, "no new runs", "No task or settings is selected.")
        databaseName = self.databaseName[0] if self.databaseName else None
        if databaseName is None: return (False, "database not configured", "There are no database settings. Set them up with Database settings.")
        key = f"{folder}|{self.subjectID}|{databaseName}"
        # while an upload of these runs is running, say so and look again shortly; once it ends, check the database again
        if self.uploadMarker and key == self.uploadKey:
            if pglLauncher.uploadRunning(self.uploadMarker): return (False, "uploading…", "An upload is running: see its window.", 2)
            self.uploadChecks.pop(key, None)
        if key not in self.uploadChecks:
            try:
                sessions, nNew, label, details = pglLauncher.findRunsToUpload(folder, self.subjectID or None, databaseName=databaseName)
                result = [bool(sessions), label, details]
            except Exception as error:
                result = [False, "check failed", f"Could not check the database: {type(error).__name__}: {error}"]
            # changed in place: the check runs in a background thread, and no notification is needed
            self.uploadChecks[key] = result
        return tuple(self.uploadChecks[key])

    # ================================================================
    @staticmethod
    def findRunsToUpload(folder, subjectID=None, databaseName=None):
        """
        The runs saved under folder (dataPath/experiment, holding subjectID/session/run),
        for subjectID or, if None, for every subject, that are not yet in a raw
        checkpoint of the database with settings databaseName (the default database
        if None), see pglDatabase.getSavedRawRuns. Only complete runs count
        (those loadSession can load); aborted runs saved in trash do not.

        Returns:
            tuple: (sessions, nNew, label, details): sessions is {session folder:
            {"runs": all of its complete runs, "saved": {sessionID: number of its runs
            in that raw checkpoint} for runs already saved, "nNew": number of its runs
            not yet saved, "today": whether it is today's session (session_YYYY-MM-DD,
            the name pglExperiment gives it)}} for the sessions with runs not yet in
            the database (empty if there are none or the database can't be checked),
            nNew the number of those runs, label a short summary for the Upload button
            ("2 previous sessions, 3 runs from today", "add 2 new runs from today",
            "no new runs", "database unavailable" or "database not configured", see
            uploadLabel) and details a longer one
        """
        from .pglDatabase import pglDatabase
        required = ("experimentSettings.json", "settings.json", "data.json", "state.json", "pgl.json")
        folder = Path(folder).expanduser()
        subjectPaths = [folder / subjectID] if subjectID else (sorted(path for path in folder.iterdir() if path.is_dir()) if folder.is_dir() else [])
        where = f"{folder / subjectID}" if subjectID else f"{folder} (all subjects)"
        runsBySession = {}
        for subjectPath in subjectPaths:
            if not subjectPath.is_dir(): continue
            for sessionPath in sorted(path for path in subjectPath.iterdir() if path.is_dir()):
                runs = [str(run) for run in sorted(sessionPath.iterdir()) if run.is_dir() and all((run / name).is_file() for name in required)]
                if runs: runsBySession[str(sessionPath)] = runs
        nRuns = sum(len(runs) for runs in runsBySession.values())
        if not nRuns: return ({}, 0, "no new runs", f"No runs are saved in {where}.")

        # the database is used only if it is configured
        databaseSettings = pglDatabase.getSettings(settingsName=databaseName)
        if databaseSettings is None or not databaseSettings.databasePath.strip(): return ({}, 0, "database not configured", f"No databasePath is set for database {databaseName or '(default)'}. Set it with Database settings.")
        saved = pglDatabase.getSavedRawRuns([run for runs in runsBySession.values() for run in runs], settings=databaseSettings)
        if not isinstance(saved, dict): return ({}, 0, "database unavailable", f"Could not reach the database ({databaseSettings.name}: {databaseSettings.databasePath}), so the {nRuns} run{'s' if nRuns != 1 else ''} in {where} could not be checked. Choose another database with Database settings, or start this one (for a local database, pglDatabase.postgresStart()).")

        sessions = {}
        # a new day starts a new session: pglExperiment names it session_YYYY-MM-DD
        todayName = f"session_{datetime.now().strftime('%Y-%m-%d')}"
        for session, runs in runsBySession.items():
            if all(saved.get(run, None) is not None for run in runs): continue
            savedIn = [saved[run] for run in runs if saved.get(run, None) is not None]
            sessions[session] = {"runs": runs, "saved": {sessionID: savedIn.count(sessionID) for sessionID in sorted(set(savedIn))},
                                 "nNew": len(runs) - len(savedIn), "today": Path(session).name == todayName}
        nNew = sum(session["nNew"] for session in sessions.values())
        if not nNew: return ({}, 0, "no new runs", f"All {nRuns} run{'s' if nRuns != 1 else ''} in {where} {'are' if nRuns != 1 else 'is'} in the database ({databaseSettings.name}).")
        label = pglLauncher.uploadLabel(sessions)
        return (sessions, nNew, label, f"{nNew} new run{'s' if nNew != 1 else ''} in {len(sessions)} session{'s' if len(sessions) != 1 else ''} of {where} to upload to the database ({databaseSettings.name}).")

    # ================================================================
    @staticmethod
    def uploadLabel(sessions):
        """
        The Upload button's summary of sessions (see findRunsToUpload): sessions from
        earlier days not yet (fully) uploaded, then today's runs: "2 previous sessions,
        3 runs from today", or "add 3 new runs from today" when today's session is
        already in the database and has new runs since
        """
        previous = [entry for entry in sessions.values() if not entry["today"]]
        today = [entry for entry in sessions.values() if entry["today"]]
        parts = [f"{len(previous)} previous session{'s' if len(previous) != 1 else ''}"] if previous else []
        if today:
            nToday = sum(entry["nNew"] for entry in today)
            runs = f"{nToday} {'new ' if all(entry['saved'] for entry in today) else ''}run{'s' if nToday != 1 else ''} from today"
            parts.append(f"add {runs}" if all(entry["saved"] for entry in today) else runs)
        return ", ".join(parts)

    # ================================================================
    @staticmethod
    def uploadRuns(folder, subjectID=None, databaseName=None, sessionPaths=None, progress=None, stopRequested=None):
        """
        Save each session under folder (for subjectID, or every subject if None) that
        has runs not yet in the database (with settings databaseName, the default
        database if None) as a raw database checkpoint, with all of its runs (loaded
        with pglActions.loadSession), and print what was saved. A session some of
        whose runs are already in a raw checkpoint is saved as a new version of that
        checkpoint (pglDatabase.updateRawSession), so the database lists it once.

        sessionPaths: only these session folders (see chooseSessionsToUpload); all if None.
        progress(start, end, status): called as each step begins (loading a session's
        runs, then saving it), spanning start to end of the whole upload (0 to 1).
        stopRequested(): True to stop at the next safe point: a session being loaded is
        not saved, and one being saved is finished first, so no save is cut short.

        Returns:
            dict: {"results": [(sessionName, nRuns, replaces, sessionID or None if not
            saved)], "stopped": whether it stopped early, "skipped": names of the
            sessions not uploaded because it stopped}, or None if there was nothing to upload
        """
        from .pglActions import pglActions
        progress = progress or (lambda start, end, status: None)
        stopRequested = stopRequested or (lambda: False)
        sessions, nNew, label, details = pglLauncher.findRunsToUpload(folder, subjectID, databaseName=databaseName)
        if sessionPaths is not None:
            sessions = {path: entry for path, entry in sessions.items() if path in set(map(str, sessionPaths))}
            nNew = sum(entry["nNew"] for entry in sessions.values())
            details = f"{nNew} new run{'s' if nNew != 1 else ''} in the {len(sessions)} session{'s' if len(sessions) != 1 else ''} chosen."
        if not sessions:
            pglMessages.warning(f"Nothing uploaded: {details}", level=1)
            return None
        pglMessages.printHeader("Upload to database")
        pglMessages.print(details)
        results, skipped, stopped = [], [], False
        names = [str(Path(sessionPath).relative_to(Path(folder).expanduser())) for sessionPath in sessions]
        # each session is two steps of the bar: loading its runs (a third), then saving it
        for index, ((sessionPath, entry), sessionName) in enumerate(zip(sessions.items(), names)):
            if stopRequested():
                stopped, skipped = True, names[index:]
                break
            runs, savedIn = entry["runs"], entry["saved"]
            # update the raw checkpoint holding most of the session's runs (the latest if tied)
            replaces = max(savedIn, key=lambda sessionID: (savedIn[sessionID], sessionID)) if savedIn else None
            which = f"Session {index + 1} of {len(sessions)}: {sessionName.replace('/', ' · ')}"
            runText = f"{len(runs)} run{'s' if len(runs) != 1 else ''}"
            pglMessages.print(f"Uploading {sessionName} ({runText}" + (f", updating session {replaces})" if replaces is not None else ")"))
            if len(savedIn) > 1: pglMessages.warning(f"Runs of {sessionName} are in more than one raw checkpoint ({', '.join(map(str, savedIn))}); updating session {replaces}.", level=1)
            progress(index / len(sessions), (index + 1 / 3) / len(sessions), f"{which}: loading its {runText}…")
            session = pglActions.loadSession.execute(fullDataPath=runs)
            # stopping now saves nothing of this session
            if stopRequested():
                stopped, skipped = True, names[index:]
                break
            progress((index + 1 / 3) / len(sessions), (index + 1) / len(sessions), f"{which}: saving it to the database" + (f" (updating session {replaces})…" if replaces is not None else "…"))
            if session is None: sessionID = None
            elif replaces is None: sessionID = session.saveRawSession(settingsName=databaseName)
            else: sessionID = session.updateRawSession(replaces=replaces, settingsName=databaseName)
            results.append((sessionName, len(runs), replaces, sessionID))
        pglMessages.printHeader("Upload summary")
        for line in pglLauncher.uploadSummary(results, skipped): pglMessages.print(f"  {line}")
        pglMessages.printHeader()
        return {"results": results, "stopped": stopped, "skipped": skipped}

    # ================================================================
    @staticmethod
    def uploadSummary(results, skipped=()):
        """Lines saying what happened to each session uploadRuns was given: saved (as which session), not saved, or not uploaded because it stopped."""
        lines = []
        for sessionName, nRuns, replaces, sessionID in results:
            if sessionID is None: outcome = "NOT saved (see the details)"
            elif replaces is not None: outcome = f"saved as session {sessionID} (replaces session {replaces})"
            else: outcome = f"saved as session {sessionID}"
            lines.append(f"{sessionName.replace('/', ' · ')}: {nRuns} run{'s' if nRuns != 1 else ''} {outcome}")
        lines += [f"{sessionName.replace('/', ' · ')}: not uploaded (stopped)" for sessionName in skipped]
        return lines

    # ================================================================
    @staticmethod
    def startUpload(folder, subjectID=None, databaseName=None, sessionPaths=None):
        """
        Upload (uploadRuns) in a window of its own, which shows the progress with a
        Cancel button and a summary at the end, and doesn't block other windows (it
        is a separate process). Returns the process (its marker attribute is the file
        that exists while the upload runs, see uploadRunning), or None if the upload
        ran here instead (over VS Code Remote SSH, or if the window could not start),
        printing its progress.
        """
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from .pglDialog import pglRemoteDialog
        arguments = {"folder": str(folder), "subjectID": subjectID, "databaseName": databaseName, "sessionPaths": None if sessionPaths is None else [str(path) for path in sessionPaths]}
        if not pglRemoteDialog._isRemote():
            try:
                # removed by the upload when it ends (see uploadRunning), so the launcher's button can follow it
                handle, marker = tempfile.mkstemp(prefix="pglUploadRunning_", suffix=".txt")
                os.close(handle)
                arguments["markerFile"] = marker
                handle, argumentsFile = tempfile.mkstemp(prefix="pglUpload_", suffix=".json")
                with os.fdopen(handle, "w", encoding="utf-8") as file: json.dump(arguments, file)
                script = Path(__file__).parent / "pglTraitsDialogStandalone.py"
                process = subprocess.Popen([sys.executable, str(script), "--upload", argumentsFile], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                Path(marker).write_text(str(process.pid), encoding="utf-8")
                process.marker = marker
                return process
            except OSError as error:
                pglMessages.warning(f"Could not open the upload window ({error}), so the upload runs here.", level=1)
        pglLauncher.uploadRuns(folder, subjectID, databaseName=databaseName, sessionPaths=sessionPaths)
        return None

    # ================================================================
    @staticmethod
    def uploadRunning(marker):
        """Whether the upload of startUpload whose marker file this is is still running: the file is there and its process (the id in it) is alive."""
        import os
        try: pid = int(Path(marker).read_text(encoding="utf-8").strip() or 0)
        except (OSError, ValueError): return False
        if pid <= 0: return True  # just started: its id is being written
        try: os.kill(pid, 0)
        except ProcessLookupError: return False
        except OSError: return True
        return True

    # ================================================================
    @staticmethod
    def uploadWork(arguments):
        """The work of the upload window (see startUpload and _pglProgressWindow): uploadRuns with its progress shown, returning the summary lines and outcome."""
        def work(progress, stopRequested):
            try:
                outcome = pglLauncher.uploadRuns(arguments["folder"], arguments.get("subjectID"), databaseName=arguments.get("databaseName"),
                                                 sessionPaths=arguments.get("sessionPaths"), progress=progress, stopRequested=stopRequested)
            finally:
                # the upload has ended (the window may stay open to show it): the launcher's button checks again
                if arguments.get("markerFile"): Path(arguments["markerFile"]).unlink(missing_ok=True)
            # uploadRuns has printed why (shown in the details)
            if outcome is None: return (["Nothing was uploaded. The details say why."], "failed")
            lines = pglLauncher.uploadSummary(outcome["results"], outcome["skipped"])
            if any(sessionID is None for *_, sessionID in outcome["results"]): return (lines, "failed")
            return (lines, "stopped" if outcome["stopped"] else "done")
        return work

    # ================================================================
    @staticmethod
    def chooseSessionsToUpload(folder, sessions):
        """
        Ask which sessions to upload (sessions from findRunsToUpload), in a list of
        checkboxes with only today's session checked: older sessions not yet uploaded
        are listed so they can be added. Returns the session folders chosen, or None
        if cancelled.
        """
        chooser = pglUploadSessions()
        items = []
        # today's first (the list starts on it), then the earlier ones, newest first (session_YYYY-MM-DD folders sort by date)
        for path, entry in sorted(sessions.items(), key=lambda item: (item[1]["today"], Path(item[0]).name), reverse=True):
            item = pglUploadSessionItem()
            item.path = path
            item.name = pglUploadSessions.describe(path, entry)
            item.isSelected = entry["today"]
            items.append(item)
        chooser.sessions = items
        result = pglDialogs.traitsDialog(chooser, width=700)
        if result is None: return None
        return [item.path for item in result.sessions if item.isSelected]

    # ================================================================
    def getTaskLabels(self, traitName, taskNames):
        """
        Readable names of the task choices (each task class's taskName, see
        pglTask.getTaskName), with the class name added where two tasks share one
        """
        from .pglExperiment import pglTask
        tasks = pglTask.getSubclasses()
        labels = [tasks[name].getTaskName() if name in tasks else name for name in taskNames]
        return [f"{label} ({name})" if labels.count(label) > 1 and label != name else label for name, label in zip(taskNames, labels)]


################################################################
# pglUploadSessions
################################################################
class pglUploadSessionItem(pglTraitSettings):
    """A session in pglUploadSessions: its name (shown) and folder"""
    path = Unicode("", visible=False, help="Folder of the session (dataPath/experiment/subjectID/session)")


class pglUploadSessions(pglTraitSettings):
    """
    The sessions the Upload to database button of pgl.launcher() can upload, to
    choose from when sessions from earlier days have not been uploaded yet (see
    pglLauncher.chooseSessionsToUpload). Today's session starts checked.
    """
    dialogTitle = "Upload to database"
    sessions = List(Instance(pglUploadSessionItem), default_value=[], settingsListKey="name", multiSelect=True, hideAll=True, maxRowsVisible=6, traitDisplayName="Sessions to upload", help="Sessions with runs not yet in the database. Today's session is checked; check earlier ones to upload them too")

    # ================================================================
    @staticmethod
    def describe(path, entry):
        """A session's line in the list: its subjectID and session (folder dataPath/experiment/subjectID/session), its new runs, and whether it adds to a session already in the database."""
        nNew = entry["nNew"]
        text = f"{Path(path).parent.name} · {Path(path).name}: {nNew} {'new ' if entry['saved'] else ''}run{'s' if nNew != 1 else ''}"
        if entry["saved"]: text += f" (adds to session {max(entry['saved'], key=lambda sessionID: (entry['saved'][sessionID], sessionID))})"
        return text + (" · today" if entry["today"] else "")


################################################################
# pglSubjectID
################################################################
class pglSubjectID(pglTraitSettings):
    """
    The ID of a subject: a prefix followed by a number of digits, e.g.
    s0123. A study sets the form of its subjects' IDs (pglStudy:
    subjectIDPrefix and subjectIDDigits); without one it is s and 4 digits
    (DEFAULT_PREFIX, DEFAULT_DIGITS). Edited with pgl.launcher()'s subjectID
    button and when a subject is enrolled in a study
    (pglStudy.enrollSubject), in a field of that form; isValid checks an ID
    has it, and everything that checks subject IDs does so through it.

    Example:
        pglSubjectID.isValid("s0123")
        pglSubjectID.isValid("nsd005", prefix="nsd", digits=3)
        editor = pglSubjectID(subjectIDPrefix="nsd", subjectIDDigits=3)
    """
    DEFAULT_PREFIX, DEFAULT_DIGITS = "s", 4
    dialogTitle = "Subject ID"
    # its pattern follows subjectIDPrefix and subjectIDDigits (see __init__)
    subjectID = Unicode("", initialFocus=True, traitDisplayName="subjectID", help="ID of the subject")
    subjectIDPrefix = Unicode(DEFAULT_PREFIX, visible=False, help="The letters the ID starts with, before its digits (a study's subjectIDPrefix)")
    subjectIDDigits = Int(DEFAULT_DIGITS, visible=False, help="How many digits follow the prefix (a study's subjectIDDigits)")

    # ================================================================
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.takeForm()

    # ================================================================
    @observe("subjectIDPrefix", "subjectIDDigits")
    def _formChanged(self, change):
        """A new form: the field takes it (also when it is made from JSON, as the dialog's own program makes it: the form is set after __init__)."""
        self.takeForm()

    # ================================================================
    def takeForm(self):
        """The subjectID field takes the form of subjectIDPrefix and subjectIDDigits, starting with the prefix."""
        prefix, digits, value = self.subjectIDPrefix, self.subjectIDDigits, self.subjectID
        form, example = self.formatText(prefix, digits), self.example(prefix, digits)
        self.add_traits(subjectID=Unicode("", pattern=self.pattern(prefix, digits), patternHint=f"{form}, e.g. {example}", initialFocus=True, startText=prefix, traitDisplayName="subjectID",
                                          help=f"ID of the subject: {self.formatText(prefix, digits, long=True)}, e.g. {example}"))
        self.subjectID = value

    # ================================================================
    @classmethod
    def _format(cls, prefix=None, digits=None):
        """(prefix, digits), the defaults for those not given."""
        return (cls.DEFAULT_PREFIX if prefix is None else str(prefix)), (cls.DEFAULT_DIGITS if digits is None else int(digits))

    # ================================================================
    @classmethod
    def pattern(cls, prefix=None, digits=None):
        """The regular expression a subject ID of this form matches (the prefix, then the digits)."""
        import re
        prefix, digits = cls._format(prefix, digits)
        return re.escape(prefix) + f"[0-9]{{{digits}}}"

    # ================================================================
    @classmethod
    def formatText(cls, prefix=None, digits=None, long=False):
        """The form of a subject ID, e.g. "sNNNN", or (long) "s followed by 4 digits"."""
        prefix, digits = cls._format(prefix, digits)
        if long: return (f"{prefix} followed by " if prefix else "") + f"{digits} digit{'s' if digits != 1 else ''}"
        return prefix + "N" * digits

    # ================================================================
    @classmethod
    def example(cls, prefix=None, digits=None):
        """A subject ID of this form, e.g. s0123."""
        prefix, digits = cls._format(prefix, digits)
        return prefix + "0123"[-digits:].rjust(digits, "0")

    # ================================================================
    @classmethod
    def isValid(cls, subjectID, prefix=None, digits=None):
        """
        Whether subjectID has the form of subject IDs: prefix followed by digits digits (s and 4 if not given)
        """
        import re
        return isinstance(subjectID, str) and re.fullmatch(cls.pattern(prefix, digits), subjectID) is not None

    # ================================================================
    @classmethod
    def formatProblem(cls, subjectID, prefix=None, digits=None):
        """Why subjectID is not of this form (what happened first, then what the form is), or None if it is."""
        if cls.isValid(subjectID, prefix, digits): return None
        return f"{subjectID!r} is not a subject ID of the form {cls.formatText(prefix, digits)}.\n\nSubject IDs here are {cls.formatText(prefix, digits, long=True)}, e.g. {cls.example(prefix, digits)}."


################################################################
# pglTaskParameters
################################################################
class pglTaskParameters(pglTraitSettings):
    """
    The arguments a task is created with (pglTask.getInitParameters) as traits, so
    a dialog can show and edit them (Task parameters in pgl.launcher()). The traits
    are added to each instance from fields, which is saved with it, so a saved or
    copied pglTaskParameters gets them back.

    Usage:
        parameters = pglTaskParameters(pglBarTask)
        parameters = pglDialogs.traitsDialog(parameters)
        task = pglBarTask(pgl, **parameters.getKwargs())
    """
    taskName = Unicode("", visible=False, help="Name of the task class")
    fields = List(Dict(), visible=False, help="The task's __init__ arguments, from pglTask.getInitParameters")
    # reopen where it was last moved to
    dialogPositionKey = "pglTaskParameters"

    # ================================================================
    def __init__(self, taskClass=None):
        super().__init__()
        if taskClass is not None:
            self.taskName = taskClass.__name__
            self.fields = taskClass.getInitParameters()

    # ================================================================
    @property
    def dialogTitle(self):
        """Window title of the dialog"""
        return f"{self.taskName} parameters"

    # ================================================================
    @observe("fields")
    def _addFieldTraits(self, change):
        """
        Add a trait for each field that does not have one yet
        """
        reserved = set(dir(pglTaskParameters))
        traits = {}
        for field in self.fields:
            name, kind, default = field["name"], field["type"], field["default"]
            if self.has_trait(name): continue
            if name in reserved:
                pglMessages.warning(f"{self.taskName} argument {name} has the same name as a pglTaskParameters attribute, so it can't be set here and the task uses its default.", level=1)
                continue
            # what the task declared its dialog shows it with (a parameter trait's: e.g. isPath for a file chooser, its label)
            metadata = dict(field.get("metadata") or {})
            label = metadata.pop("traitDisplayName", name) + (" (required)" if field["required"] else "")
            help = field.get("help") or ""
            if kind == "value": help = (help + " " if help else "") + "Any Python value, e.g. None, 3, 0.5, [1, 2] or 'text' (text without quotes is used as a string)."
            metadata.update(traitDisplayName=label, help=help)
            if kind == "bool": traits[name] = Bool(bool(default), **metadata)
            elif kind == "int": traits[name] = Int(int(default), **metadata)
            elif kind == "float": traits[name] = Float(float(default), **metadata)
            elif kind == "enum": traits[name] = Enum(list(field.get("values") or [default]), default_value=default, **metadata)
            else: traits[name] = Unicode(str(default), **metadata)
        if traits: self.add_traits(**traits)

    # ================================================================
    @classmethod
    def fromJSONdict(cls, data, type="all", filename=None):
        """
        Restore from a saved dictionary: the field traits first, then their values
        """
        obj = cls()
        if "taskName" in data: obj.taskName = data["taskName"]
        if "fields" in data: obj.fields = data["fields"]
        obj.updateTraitsFromDict(data, filename=filename)
        return obj

    # ================================================================
    def setValues(self, **values):
        """
        Set arguments from Python values, checking that each is an argument of the
        task and has the right type. Nothing is set, with a warning listing every
        problem, if any value is wrong.

        Returns:
            bool: True if all were set
        """
        fields = {field["name"]: field for field in self.fields}
        problems, converted = [], {}
        for name, value in values.items():
            field = fields.get(name)
            if field is None:
                problems.append(f"{name} is not an argument of {self.taskName} (its arguments: {', '.join(fields) or 'none'})")
                continue
            if not self.has_trait(name):
                problems.append(f"{name} can't be set here (see the earlier warning), so {self.taskName} uses its default")
                continue
            # numpy scalars to Python values
            if hasattr(value, "item") and getattr(value, "ndim", None) == 0: value = value.item()
            kind = field["type"]
            if kind == "value":
                # kept as the text of a Python literal, which the dialog shows and edits
                text = repr(value)
                try:
                    ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    problems.append(f"{name}={text[:40]} is not a plain Python value (number, string, bool, None, or a list, tuple or dict of them); convert it, e.g. a numpy array with .tolist()")
                    continue
                converted[name] = text
            elif kind == "enum":
                if value not in (field.get("values") or []):
                    problems.append(f"{name} should be one of {', '.join(repr(choice) for choice in field.get('values') or [])}, not {value!r:.40}")
                    continue
                converted[name] = value
            else:
                expected = {"bool": (bool,), "int": (int,), "float": (int, float), "str": (str,)}[kind]
                if not isinstance(value, expected) or (kind in ("int", "float") and isinstance(value, bool)):
                    problems.append(f"{name} should be {'a number' if kind == 'float' else 'an int' if kind == 'int' else 'True or False' if kind == 'bool' else 'a string'}, not {type(value).__name__} {value!r:.40}")
                    continue
                converted[name] = float(value) if kind == "float" else value
        if problems:
            pglMessages.warning(f"Could not set the parameters of {self.taskName}:\n  " + "\n  ".join(problems))
            return False
        for name, value in converted.items(): setattr(self, name, value)
        return True

    # ================================================================
    def getMissing(self):
        """
        The required arguments (those with no default) that are not set yet:
        left empty, so the task can't be created until they are (getKwargs
        refuses). An empty list when all are set.

        Returns:
            list of str: their names, in the task's order

        Example:
            if parameters.getMissing(): parameters = pglDialogs.traitsDialog(parameters)
        """
        missing = []
        for field in self.fields:
            name = field["name"]
            if not field.get("required") or not self.has_trait(name): continue
            if field["type"] in ("value", "str") and not str(getattr(self, name)).strip(): missing.append(name)
        return missing

    # ================================================================
    def getKwargs(self):
        """
        Keyword arguments to create the task with: each field's value, with "value"
        fields converted from their text. None (with a warning) if a required
        argument was not set.

        Returns:
            dict or None
        """
        missing = self.getMissing()
        kwargs = {}
        for field in self.fields:
            name = field["name"]
            if not self.has_trait(name) or name in missing: continue
            value = getattr(self, name)
            if field["type"] in ("value", "str") and not str(value).strip():
                if field["type"] == "value": value = None
            elif field["type"] == "value":
                try:
                    value = ast.literal_eval(value.strip())
                except (ValueError, SyntaxError):
                    # not a Python literal: use the text, e.g. a path entered without quotes
                    value = value.strip()
            kwargs[name] = value
        if missing:
            pglMessages.warning(f"{self.taskName} needs {', '.join(missing)}. Set {'it' if len(missing) == 1 else 'them'} with Task parameters.")
            return None
        return kwargs

