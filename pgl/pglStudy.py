################################################################
#   filename: pglStudy.py
#    purpose: Studies: run from a study plan, with the subjects enrolled in them
#         by: JLG
#       date: January 1, 2027
################################################################

###########
# Import
##########
import copy
from traitlets import Bool, Int, List, Unicode, observe
from .pglSettings import pglTraitSettings, pglSubjectID
from .pglMessages import pglMessages


#################################################################
# pglStudy: a study run from a study plan
#################################################################
class pglStudy(pglTraitSettings):
    """
    A study run from a study plan (pglStudyPlan): its name, the study plan it
    follows (studyPlan), the number of subjects it aims for
    (targetSubjects), the form of its subjects' IDs (subjectIDPrefix
    followed by subjectIDDigits digits, e.g. s0123; pglSubjectID checks it),
    notes, the subjects enrolled in it and the sessions that belong to it (a
    session can belong to several studies). Saved in the database
    (saveStudy, pglDatabase.saveStudy) with a UUID (studyUUID) and who made
    it and when. A study keeps its study plan's UUID (studyPlanUUID), so it
    finds the plan (getStudyPlan) whatever the plan is renamed to; both
    UUIDs are (hidden) traits, so they go with it when it is copied or
    saved as JSON.

    A saved study can be edited (edit, then saveStudy), within what its
    enrolled subjects and sessions allow: its target can't be fewer than the
    subjects enrolled, the form of its subject IDs is fixed once any are
    (their IDs have that form), and its study plan once it has sessions
    (they were run from it).

    Example:
        study = pglStudy(name="vwfa pilot", studyPlan="vwfa", targetSubjects=12, subjectIDPrefix="vw", subjectIDDigits=3)
        study.saveStudy()
        study.enrollSubject("vw001")
        study = pglStudy.loadStudy("vwfa pilot")
        study.print()
        study.getPlannedSessions()              # the sessions every subject runs, in order
        study.getNextPlannedSession("vw001")    # the one vw001 runs next (what the launcher runs)
    """
    name = Unicode("", pattern=r"\s*\S.*", patternHint="a name for the study", initialFocus=True, traitDisplayName="Study name", help="Name of the study: unique among studies")
    studyPlan = Unicode("", choicesFunction="getStudyPlanChoices", traitDisplayName="Study plan", help="The study plan the study follows: the sessions each of its subjects runs")
    targetSubjects = Int(10, min=1, traitDisplayName="Target number of subjects", help="How many subjects the study aims to enroll")
    subjectIDPrefix = Unicode(pglSubjectID.DEFAULT_PREFIX, pattern=r"[A-Za-z_-]*", patternHint="letters, e.g. s", traitDisplayName="Subject ID prefix", help="The letters every subject ID of the study starts with, before its digits (e.g. s for s0123). Enrolling a subject, and the launcher, take IDs of this form")
    subjectIDDigits = Int(pglSubjectID.DEFAULT_DIGITS, min=1, max=12, traitDisplayName="Subject ID digits", help="How many digits follow the prefix in every subject ID of the study (e.g. 4 for s0123)")
    notes = Unicode("", lines=3, traitDisplayName="Notes", help="Notes about the study")
    # the study's UUID and its study plan's, set when it is saved or loaded ("" until then): not edited in its dialog
    studyUUID = Unicode("", visible=False, help="The study's UUID in the database (set when it is saved)")
    studyPlanUUID = Unicode("", visible=False, help="The UUID of the study plan it follows (set when it is saved), by which it finds the plan whatever it is renamed to")
    # the study plans its dialog offers, set by edit() while the dialog is open (it runs in a program of its own, so gets only traits)
    studyPlanChoices = List(Unicode(), default_value=[], visible=False, help="The study plans the dialog offers (edit() sets them while it is open)")
    # what its dialog may change (set by edit(): see editLimits): the subjects enrolled and whether it has sessions, when it was loaded
    nEnrolled = Int(0, visible=False, help="How many subjects were enrolled when it was opened to edit: its target can't be fewer, and the form of its subject IDs is fixed once there are any")
    hasSessions = Bool(False, visible=False, help="Whether it had sessions when it was opened to edit: its study plan is fixed once it does")

    # not traits: set when it is saved or loaded (None until then), and read again from the database as subjects are enrolled
    studyID = None
    createdBy = ""
    createdAt = None
    # the subjects enrolled (dicts of subjectID, enrolledBy, enrolledAt) and the sessions that belong to it (sessionID, addedBy, addedAt)
    subjects = ()
    sessions = ()

    # =====================================================================
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # its dialog's limits, from nEnrolled and hasSessions
        self.editLimits()

    # =====================================================================
    @observe("nEnrolled", "hasSessions")
    def _limitsChanged(self, change):
        """New limits for its dialog (also when it is made from JSON, as the dialog's own program makes it: they are set after __init__)."""
        self.editLimits()

    # =====================================================================
    def editLimits(self):
        """
        Limit what its dialog may change by nEnrolled and hasSessions: the
        target no fewer than the subjects enrolled (raised to that if it is
        fewer), the form of subject IDs fixed once any are enrolled, and the
        study plan once it has sessions. The same rules pglDatabase.saveStudy
        (and the database) keep.
        """
        enrolled, base = int(self.nEnrolled or 0), pglStudy.class_traits()
        def limited(name, help, **metadata):
            trait = copy.copy(base[name])
            trait.metadata = dict(trait.metadata, **metadata)
            if help: trait.help = trait.metadata["help"] = f"{trait.help}. {help}"
            return trait
        values = {name: getattr(self, name) for name in ("targetSubjects", "subjectIDPrefix", "subjectIDDigits", "studyPlan")}
        target = limited("targetSubjects", f"At least the {enrolled} enrolled" if enrolled else "")
        target.min = max(1, enrolled)
        fixed = "Fixed now that subjects are enrolled: their IDs have this form" if enrolled else ""
        plan = "Fixed now that the study has sessions: they were run from it" if self.hasSessions else ""
        self.add_traits(targetSubjects=target, subjectIDPrefix=limited("subjectIDPrefix", fixed, enabled=not enrolled), subjectIDDigits=limited("subjectIDDigits", fixed, enabled=not enrolled),
                        studyPlan=limited("studyPlan", plan, enabled=not self.hasSessions))
        values["targetSubjects"] = max(values["targetSubjects"], target.min)
        for name, value in values.items(): setattr(self, name, value)

    # =====================================================================
    @property
    def dialogTitle(self):
        """Window title of the dialog"""
        return f"Study: {self.name}" if self.studyID is not None else "New study"

    # =====================================================================
    def validateStudy(self):
        """The study's name without surrounding spaces; raises ValueError if the name, study plan, target or subject ID form is not usable."""
        name = (self.name or "").strip()
        if not name or "\x00" in name: raise ValueError("A study needs a name.")
        if not (self.studyPlan or "").strip() and not self.studyPlanUUID: raise ValueError(f"Say which study plan study {name!r} follows (studyPlan=its name).")
        if int(self.targetSubjects) < 1: raise ValueError(f"Study {name!r} needs a target of at least one subject.")
        import re
        if not re.fullmatch(r"[A-Za-z_-]*", self.subjectIDPrefix or ""): raise ValueError(f"Study {name!r}'s subject ID prefix {self.subjectIDPrefix!r} can hold only letters, - and _.")
        if not 1 <= int(self.subjectIDDigits) <= 12: raise ValueError(f"Study {name!r}'s subject IDs need 1 to 12 digits, not {self.subjectIDDigits}.")
        self.name = name
        return name

    # =====================================================================
    @classmethod
    def fromRecord(cls, record):
        """The study a pglDatabase.getStudies record describes."""
        study = cls(name=record["name"], studyPlan=record["studyPlan"], targetSubjects=record["targetSubjects"], notes=record["notes"],
                    subjectIDPrefix=record["subjectIDPrefix"], subjectIDDigits=record["subjectIDDigits"], studyUUID=record["studyUUID"], studyPlanUUID=record["studyPlanUUID"])
        study.studyID = record["studyID"]
        study.createdBy, study.createdAt = record["createdBy"], record["createdAt"]
        study.subjects, study.sessions = list(record["subjects"]), list(record["sessions"])
        return study

    # =====================================================================
    def getSubjectIDs(self):
        """The IDs of the subjects enrolled, in the order they were."""
        return [subject["subjectID"] for subject in self.subjects]

    # =====================================================================
    def isValidSubjectID(self, subjectID):
        """Whether subjectID has the form of the study's subject IDs (subjectIDPrefix, then subjectIDDigits digits)."""
        return pglSubjectID.isValid(subjectID, self.subjectIDPrefix, self.subjectIDDigits)

    # =====================================================================
    def subjectIDForm(self, long=False):
        """The form of the study's subject IDs, e.g. "sNNNN", or (long) "s followed by 4 digits"."""
        return pglSubjectID.formatText(self.subjectIDPrefix, self.subjectIDDigits, long=long)

    # =====================================================================
    def getStudyPlanChoices(self):
        """The study plans its dialog offers (studyPlanChoices, which edit() sets)."""
        return list(self.studyPlanChoices)

    # =====================================================================
    def edit(self, studyPlans=None):
        """
        Edit the study in a dialog: its name (needed before OK), the study
        plan it follows (from studyPlans, names; those saved in the database
        if None), its target number of subjects, the form of its subjects'
        IDs and its notes. A saved study's dialog keeps what its subjects and
        sessions need (editLimits); save the changes with saveStudy().

        Returns:
            pglStudy: the edited study, or None if cancelled
        """
        from .pglDialog import pglDialogs
        if studyPlans is None:
            # read here, from the database this study is of: the dialog runs in a program of its own
            from .pglDatabase import pglDatabase
            records = pglDatabase.getPlans("study", settingsName=getattr(self, "_settingsName", None))
            if records is None: return None
            studyPlans = [record["name"] for record in records]
        self.studyPlanChoices = list(studyPlans)
        # a saved study: no fewer subjects than enrolled, and the subject ID form (once any are) and study plan (once it has sessions) fixed
        self.nEnrolled, self.hasSessions = len(self.subjects), bool(self.sessions)
        try:
            # a new study starts with the first study plan chosen
            if not self.studyPlan and self.studyPlanChoices: self.studyPlan = self.studyPlanChoices[0]
            edited = pglDialogs.traitsDialog(self)
        finally:
            self.studyPlanChoices = []
        if edited is None: return None
        edited.studyPlanChoices = []
        for name in ("studyID", "createdBy", "createdAt", "subjects", "sessions", "_settingsName"):
            if name in vars(self): setattr(edited, name, getattr(self, name))
        # another study plan chosen: the UUID is the new one's, found when it is saved
        if edited.studyPlan != self.studyPlan: edited.studyPlanUUID = ""
        return edited

    # =====================================================================
    def saveStudy(self, *, settings=None, settingsName=None):
        """
        Save the study in the database: a new study, or the changes to one
        saved (see pglDatabase.saveStudy).

        Returns:
            int: its ID, or None if it was not saved (with a warning)
        """
        from .pglDatabase import pglDatabase
        return pglDatabase.saveStudy(self, settings=settings, settingsName=settingsName or getattr(self, "_settingsName", None))

    # =====================================================================
    @classmethod
    def loadStudy(cls, selector, *, settings=None, settingsName=None):
        """
        Load a study from the database, by ID, UUID or name (see pglDatabase.loadStudy).

        Example:
            study = pglStudy.loadStudy("vwfa pilot")
        """
        from .pglDatabase import pglDatabase
        return pglDatabase.loadStudy(selector, settings=settings, settingsName=settingsName)

    # =====================================================================
    def enrollSubject(self, subjectID=None, *, settings=None, settingsName=None):
        """
        Enroll a subject in the study (saved): subjectID of the form of its
        subject IDs (subjectIDPrefix and subjectIDDigits, e.g. s0123), or
        None to ask for it in the Subject ID dialog. See pglDatabase.enrollSubject.

        Returns:
            str: the subjectID enrolled, or None if they were not (cancelled, or with a warning)
        """
        from .pglDatabase import pglDatabase
        if self.studyID is None:
            pglMessages.warning(f"Study {self.name!r} is not saved yet.\n\nSave it (saveStudy()) first, then enroll subjects in it.")
            return None
        settingsName = settingsName or getattr(self, "_settingsName", None)
        enrolled = pglDatabase.enrollSubject(self.studyID, subjectID, settings=settings, settingsName=settingsName)
        if enrolled is not None:
            # its subjects as they are now (others may have enrolled some meanwhile); as they were if they can't be read
            try:
                self._readSubjectsAndSessions(settings=settings, settingsName=settingsName)
            except Exception:
                pass
        return enrolled

    # =====================================================================
    def getStudyPlan(self, *, settings=None, settingsName=None):
        """
        The study plan the study follows (a pglStudyPlan), loaded from the
        database by its UUID, so it is found whatever it has been renamed to.
        None (with a warning) if it can't be.
        """
        import uuid
        from .pglDatabase import pglDatabase
        if not self.studyPlanUUID:
            pglMessages.warning(f"Study {self.name!r} is not saved yet, so it has no study plan to load.\n\nSave it (saveStudy()) first, or load the plan by name with pglStudyPlan.loadPlan({self.studyPlan!r}).")
            return None
        return pglDatabase.loadPlan(uuid.UUID(self.studyPlanUUID), kind="study", settings=settings, settingsName=settingsName or getattr(self, "_settingsName", None))

    # =====================================================================
    def getPlannedSessions(self, subjectID=None, *, settings=None, settingsName=None):
        """
        The sessions each subject of the study runs, in order: as many of each
        session plan of its study plan as it asks for (pglStudyPlan.getSessionCounts,
        with the run orders as saved), each a pglPlannedSession. Every subject
        runs the same ones.

        With subjectID (a subject enrolled in the study), each also says
        which of the study's sessions the subject ran for it (sessionID, None
        for one not run yet): the subject's sessions in the study, in the
        order they were added to it, are taken as their planned sessions in
        order (a session's subject is read by pglDatabase.getSessionMetadata).

        Returns:
            list of pglPlannedSession: [] (with a warning) if they can't be worked out

        Example:
            study = pglStudy.loadStudy("vwfa pilot")
            for session in study.getPlannedSessions(): session.print()
        """
        try:
            return self._plannedSessions(subjectID, settings=settings, settingsName=settingsName or getattr(self, "_settingsName", None))
        except Exception as error:
            pglMessages.warning(f"The planned sessions of study {self.name!r} could not be worked out.\n\n{pglMessages.formatError(error)}")
            return []

    # =====================================================================
    def getNextPlannedSession(self, subjectID, *, settings=None, settingsName=None):
        """
        The next session subject subjectID (enrolled in the study) is to run:
        the first of their planned sessions (getPlannedSessions) they have not
        run yet, a pglPlannedSession. What the launcher runs.

        Returns:
            pglPlannedSession: the next session, or None if they have run them
            all (said so), or it can't be worked out (with a warning)

        Example:
            study = pglStudy.loadStudy("vwfa pilot")
            session = study.getNextPlannedSession("vw001")
            session.print()
        """
        if not subjectID:
            pglMessages.warning(f"Say which subject of study {self.name!r} to find the next session of.\n\nGive their subject ID, e.g. getNextPlannedSession({pglSubjectID.example(self.subjectIDPrefix, self.subjectIDDigits)!r}).")
            return None
        try:
            sessions = self._plannedSessions(subjectID, settings=settings, settingsName=settingsName or getattr(self, "_settingsName", None))
        except Exception as error:
            pglMessages.warning(f"The next session of subject {subjectID} in study {self.name!r} could not be worked out.\n\n{pglMessages.formatError(error)}")
            return None
        if not sessions:
            pglMessages.warning(f"Study {self.name!r} has no sessions to run: its study plan {self.studyPlan!r} has no session plans.\n\nAdd session plans to it (in the database viewer's Study plans view).")
            return None
        upcoming = next((session for session in sessions if session.sessionID is None), None)
        if upcoming is None: pglMessages.print(f"Subject {subjectID} has run all {len(sessions)} session{'s' if len(sessions) != 1 else ''} of study {self.name!r}.")
        return upcoming

    # =====================================================================
    def _plannedSessions(self, subjectID, *, settings=None, settingsName=None):
        """getPlannedSessions, raising when they can't be worked out (after a warning, for what loads its own)."""
        from .pglDatabase import pglDatabase
        from .pglPlan import pglStudyPlan
        if subjectID is not None:
            self._readSubjectsAndSessions(settings=settings, settingsName=settingsName)
            if subjectID not in self.getSubjectIDs():
                enrolled = ", ".join(self.getSubjectIDs()) or "none yet"
                raise ValueError(f"Subject {subjectID} is not enrolled in study {self.name!r} (enrolled: {enrolled}).\n\nEnroll them first (enrollSubject({subjectID!r})).")
        if not self.studyPlanUUID: raise ValueError(f"Study {self.name!r} is not saved yet, so it has no planned sessions.\n\nSave it (saveStudy()) first.")
        studyPlan = self.getStudyPlan(settings=settings, settingsName=settingsName)
        if studyPlan is None: raise RuntimeError(f"Its study plan {self.studyPlan!r} could not be loaded.")
        counts = studyPlan.getSessionCounts(settings=settings, settingsName=settingsName)
        if not counts and studyPlan.getMembers(): raise RuntimeError(f"How many sessions study plan {studyPlan.name!r} asks for could not be read.")
        sessionPlans = studyPlan.loadMembers(settings=settings, settingsName=settingsName)
        missing = [name for name, plan in zip(studyPlan.getMembers(), sessionPlans) if plan is None]
        if missing: raise RuntimeError(f"Session plan{'s' if len(missing) != 1 else ''} {', '.join(repr(name) for name in missing)} of study plan {studyPlan.name!r} could not be loaded.")
        sequence = pglStudyPlan.sessionSequence(counts)
        # the subject's sessions in the study, in the order they were added, as their planned sessions in order
        ran = []
        if subjectID is not None:
            for session in self.sessions:
                metadata = pglDatabase.getSessionMetadata(session["sessionID"], settings=settings, settingsName=settingsName)
                if metadata is None: raise RuntimeError(f"The subject of session {session['sessionID']} could not be read.")
                if subjectID in metadata["subjectID"]: ran.append(session["sessionID"])
        return [pglPlannedSession(self.name, sessionPlans[position], number=index + 1, nSessions=len(sequence), position=position, repeat=repeat, nRepeats=nRepeats,
                                  subjectID=subjectID, sessionID=ran[index] if index < len(ran) else None, settings=settings, settingsName=settingsName)
                for index, (position, repeat, nRepeats) in enumerate(sequence)]

    # =====================================================================
    def _readSubjectsAndSessions(self, *, settings=None, settingsName=None):
        """Read its enrolled subjects and sessions again from the database (others may have changed them since it was loaded). Raises if they can't be."""
        from .pglDatabase import pglDatabase
        if self.studyID is None: raise ValueError(f"Study {self.name!r} is not saved yet, so it has no subjects or sessions.\n\nSave it (saveStudy()) and enroll its subjects first.")
        records = pglDatabase.getStudies(settings=settings, settingsName=settingsName)
        if records is None: raise RuntimeError("The studies could not be read.")
        record = next((record for record in records if record["studyID"] == self.studyID), None)
        if record is None: raise RuntimeError(f"Study {self.name!r} is no longer in the database.")
        self.subjects, self.sessions = list(record["subjects"]), list(record["sessions"])

    # =====================================================================
    def deleteStudy(self, *, settings=None, settingsName=None):
        """
        Delete the study from the database: it, its enrolled subjects and its
        list of sessions (the sessions themselves stay). See pglDatabase.deleteStudy.

        Returns:
            bool: True if it was deleted
        """
        from .pglDatabase import pglDatabase
        if self.studyID is None:
            pglMessages.warning(f"Study {self.name!r} is not saved, so there is nothing to delete.")
            return False
        deleted = pglDatabase.deleteStudy(self.studyID, settings=settings, settingsName=settingsName or getattr(self, "_settingsName", None))
        if deleted: self.studyID, self.studyUUID = None, ""
        return deleted

    # =====================================================================
    def summaryRows(self):
        """What print() shows of the study, as (label, value) rows: the database viewer lays them out to fit its pane."""
        from .pglDatabase import pglDatabase
        rows = [("Name", self.name or "(no name yet)")]
        rows.append(("Saved", f"study {self.studyID}, made by {self.createdBy}, {pglDatabase._formatLocalTime(self.createdAt)}" if self.studyID is not None else "not saved"))
        rows.append(("Study plan", self.studyPlan or "(none)"))
        rows.append(("Subjects", f"{len(self.subjects)} of {self.targetSubjects} enrolled" + (f": {', '.join(self.getSubjectIDs())}" if self.subjects else "")))
        rows.append(("Subject IDs", f"{self.subjectIDForm()} ({self.subjectIDForm(long=True)}, e.g. {pglSubjectID.example(self.subjectIDPrefix, self.subjectIDDigits)})"))
        rows.append(("Sessions", f"{len(self.sessions)}" + (f": {', '.join(str(session['sessionID']) for session in self.sessions)}" if self.sessions else "")))
        if self.notes: rows.append(("Notes", self.notes))
        if self.studyUUID: rows.append(("UUID", self.studyUUID))
        return rows

    # =====================================================================
    def print(self, all=False):
        """Print the study: its study plan, target, notes, who made it, and its enrolled subjects and sessions (summaryRows)."""
        pglMessages.printHeader(f"Study {self.name}" if self.name else "Study (no name yet)")
        for label, value in self.summaryRows()[1:]: pglMessages.print(f"{label}: {value}")
        return True


#################################################################
# pglPlannedSession: one of the sessions a study's subjects run
#################################################################
class pglPlannedSession:
    """
    One of the sessions each subject of a study runs (pglStudy.getPlannedSessions,
    getNextPlannedSession): its session plan (sessionPlan, a pglSessionPlan),
    which session of the study it is (number, from 1, of nSessions), where its
    session plan is in the study plan (position, from 0) and which of that
    session plan's sessions it is (repeat, from 1, of nRepeats). For a
    subject (subjectID), the session they ran for it (sessionID), or None if
    they have not yet. getRuns gives its runs, each with the run plan it
    runs (what the launcher lists and runs); beginRun and endRun run one,
    a block random run plan's with the run plan its runner chooses then.

    Example:
        session = pglStudy.loadStudy("vwfa pilot").getNextPlannedSession("vw001")
        session.getRunOrder()   # the run plan of each of its runs
        session.getRuns()       # its runs, a block random run plan's each with the run plan its runner would choose
        run = session.beginRun(0)
        ...                     # run it, saving run.runner with it if it has one (pglExperiment.addBlockRunner)
        session.endRun(True)
        session.print()
    """

    # =====================================================================
    def __init__(self, study, sessionPlan, *, number, nSessions, position, repeat, nRepeats, subjectID=None, sessionID=None, settings=None, settingsName=None):
        self.study, self.sessionPlan = study, sessionPlan
        self.number, self.nSessions, self.position, self.repeat, self.nRepeats = number, nSessions, position, repeat, nRepeats
        self.subjectID, self.sessionID = subjectID, sessionID
        # the database its plans are loaded from, and those loaded (getRuns), by name
        self._database = (settings, settingsName)
        self._runPlans, self._blockMembers = None, {}
        # each block's runner (getBlockRunner), by the block's name, as the runs run so far left it; where the subject's runs are saved
        # (dataPath of each of this computer's settings, where loadRunner looks for their last run of a block), found when first needed
        self._runners, self.dataPaths = {}, None
        # the runs run through so far (endRun), by index: the run plan each ran; and the run begun, until it ends (beginRun)
        self.runsDone, self._running = {}, None

    # =====================================================================
    def getRunOrder(self):
        """The run plan of each of its runs, by name ("" for a run not chosen yet): its session plan's run order (pglSessionPlan.getRunOrder)."""
        return self.sessionPlan.getRunOrder()

    # =====================================================================
    def getRuns(self, nextRun=None):
        """
        Its runs, in order, each a pglPlannedRun (index from 0) with the run
        plan it runs: the one its run order names, or for a block random run
        plan the one its runner would choose (getBlockRunner: the block's
        runs not yet run take its next choices, in order). nextRun: the run
        to run next (e.g. one chosen out of order), which takes its block's
        next choice, the block's other runs the choices after it, as
        beginRun would. A run already run through (endRun) has the run plan
        it ran, and says so (done). The plans are loaded from the database
        once, and kept.

        Returns:
            list of pglPlannedRun: [] (with a warning) if they can't be worked out

        Example:
            for run in session.getRuns(): print(run.getLabel(), run.getSettingsName())
        """
        try:
            return self._runs(nextRun)
        except Exception as error:
            pglMessages.warning(f"The runs of session {self.number} ({self.sessionPlan.name}) of study {self.study!r} could not be worked out.\n\n{pglMessages.formatError(error)}")
            return []

    # =====================================================================
    def _runs(self, nextRun=None):
        """getRuns, raising when they can't be worked out."""
        import copy
        from .pglPlan import pglBlockRandomRunPlan
        self._loadPlans()
        # what each block's runner would choose next, from copies of them (so they are not advanced)
        upcoming = {}
        order, runs = self.getRunOrder(), []
        # (the run to run next first, so it takes its block's next choice; listed in order after)
        indices = list(range(len(order)))
        if isinstance(nextRun, int) and 0 <= nextRun < len(order): indices.insert(0, indices.pop(nextRun))
        for index in indices:
            name = order[index]
            plan = self._runPlans.get(name) if name else None
            if index in self.runsDone:
                ran = self.runsDone[index]
                block = plan if isinstance(plan, pglBlockRandomRunPlan) else None
                member = self._blockMembers.get(name, {}).get(ran) if block is not None else plan
                runs.append(pglPlannedRun(index, name, member, block=block, sessionPlan=self.sessionPlan, done=True))
            elif not name: runs.append(pglPlannedRun(index, name, sessionPlan=self.sessionPlan, problem=f"Run {index} of session plan {self.sessionPlan.name!r} has no run plan chosen yet: choose one in its run order (in the database viewer's Study plans view)."))
            elif plan is None: runs.append(pglPlannedRun(index, name, sessionPlan=self.sessionPlan, problem=f"Run plan {name!r} of run {index} could not be loaded from the database."))
            elif isinstance(plan, pglBlockRandomRunPlan):
                if name not in upcoming: upcoming[name] = copy.deepcopy(self.getBlockRunner(name))
                runs.append(self._blockRun(index, name, plan, upcoming[name]))
            else: runs.append(pglPlannedRun(index, name, plan, sessionPlan=self.sessionPlan))
        return sorted(runs, key=lambda run: run.index)

    # =====================================================================
    def _loadPlans(self):
        """Load its run plans (and the run plans of its blocks) from the database, once."""
        from .pglPlan import pglBlockRandomRunPlan
        settings, settingsName = self._database
        if self._runPlans is not None: return
        plans = self.sessionPlan.loadMembers(settings=settings, settingsName=settingsName)
        self._runPlans = {name: plan for name, plan in zip(self.sessionPlan.getMembers(), plans) if plan is not None}
        for name, plan in self._runPlans.items():
            if isinstance(plan, pglBlockRandomRunPlan): self._blockMembers[name] = {member.name: member for member in plan.loadMembers(settings=settings, settingsName=settingsName) if member is not None}

    # =====================================================================
    def _blockRun(self, index, name, block, runner):
        """Run index of block (named name), with the run plan runner chooses next (advancing it): a pglPlannedRun, its runner runner."""
        chosen = runner.get()[runner.settings.name] if block.getMembers() else None
        member = self._blockMembers.get(name, {}).get(chosen) if chosen else None
        if chosen is None: problem = f"Block random run plan {name!r} of run {index} has no run plans to choose among: choose them in its Edit… (in the database viewer)."
        elif member is None: problem = f"Run plan {chosen!r}, chosen by block {name!r} for run {index}, could not be loaded from the database."
        else: problem = ""
        return pglPlannedRun(index, name, member, block=block, runner=runner, sessionPlan=self.sessionPlan, problem=problem)

    # =====================================================================
    def getBlockRunner(self, blockName):
        """
        The runner of block blockName (a block random run plan of its run
        order): a pglParameter over the block's run plans, continued from
        where the subject's last run of it left it (pglBlockRandomRunPlan.loadRunner,
        looking among the runs saved under dataPaths: the dataPath of each of
        this computer's settings unless set), or new. Kept while this session
        is used: its runs advance it (beginRun). None if it is not a block of
        its run order.

        Example:
            session.getBlockRunner("bars or wedges").print()
        """
        from .pglPlan import pglBlockRandomRunPlan
        self._loadPlans()
        block = self._runPlans.get(blockName)
        if not isinstance(block, pglBlockRandomRunPlan): return None
        if blockName not in self._runners:
            if self.dataPaths is None:
                from .pglSettings import pglSettingsManager
                self.dataPaths = [getattr(settings, "dataPath", "") for settings in pglSettingsManager.getSettings(returnSettingsList=True) or []]
            self._runners[blockName] = block.loadRunner(self.subjectID, study=self.study, dataPaths=self.dataPaths)
        return self._runners[blockName]

    # =====================================================================
    def beginRun(self, index):
        """
        Begin run index (from 0): its pglPlannedRun, with the run plan it
        runs. A block random run plan's run has the one the block's runner
        chooses now (advancing it): the run saves that runner (run.runner,
        pglExperiment.addBlockRunner), so the subject's next run of the block
        continues from it. endRun says how the run went.

        Returns:
            pglPlannedRun: the run (see its getProblem before running it), or None (with a warning) if there is no run index
        """
        import copy
        runs = self.getRuns()
        if not 0 <= index < len(runs):
            pglMessages.warning(f"Session {self.number} ({self.sessionPlan.name}) has no run {index}: its runs are 0 to {len(runs) - 1}.")
            return None
        run = runs[index]
        if run.block is not None and not run.done:
            name = run.planName
            runner = self.getBlockRunner(name)
            # as it was, to go back to if the run does not run through (endRun)
            self._running = (index, name, copy.deepcopy(runner), None)
            run = self._blockRun(index, name, run.block, runner)
        else: self._running = (index, None, None, None)
        self._running = self._running[:3] + (run,)
        return run

    # =====================================================================
    def endRun(self, finished):
        """
        End the run begun (beginRun). finished: it ran through (and was
        saved): it counts as done, and a block's runner keeps the choice it
        made. Otherwise (it failed, or was aborted) the runner goes back to
        where it was, so its next run makes that choice again.
        """
        if self._running is None: return
        index, name, before, run = self._running
        self._running = None
        if finished: self.runsDone[index] = run.runPlan.name if run is not None and run.runPlan is not None else run.planName
        elif name is not None: self._runners[name] = before

    # =====================================================================
    def __repr__(self):
        return f"pglPlannedSession(study={self.study!r}, session {self.number} of {self.nSessions}: {self.sessionPlan.name!r} {self.repeat} of {self.nRepeats})"

    # =====================================================================
    def print(self):
        """Print which session it is, its session plan and its runs, and for a subject whether they have run it."""
        pglMessages.printHeader(f"Session {self.number} of {self.nSessions}: {self.sessionPlan.name}")
        pglMessages.print(f"Study: {self.study}")
        pglMessages.print(f"Session plan: {self.sessionPlan.name} (session {self.repeat} of {self.nRepeats} of it)")
        runs = self.getRunOrder()
        pglMessages.print(f"Runs: {len(runs)}")
        for index, name in enumerate(runs): pglMessages.print(f"  {index + 1}: {name or '(not chosen yet)'}")
        if self.subjectID is not None:
            pglMessages.print(f"Subject {self.subjectID}: " + (f"ran it as session {self.sessionID}" if self.sessionID is not None else "not run yet"))
        return True


#################################################################
# pglPlannedRun: one run of a planned session
#################################################################
class pglPlannedRun:
    """
    One run of a planned session (pglPlannedSession.getRuns): its place in
    the session (index, from 0), the plan its session plan's run order names
    for it (planName: a run plan, or a block random run plan), and the run
    plan it runs (runPlan: that one, or the run plan the block's runner
    chose for it, block being the block and runner its runner, a
    pglParameter, for the run to save). done: it has run through (in
    pglPlannedSession.endRun). problem says why it can't be run ("" if it
    can, as far as the plans go: getProblem also checks its task and
    parameters).

    Example:
        run = session.getRuns()[0]
        run.getLabel()          # "Run 0: bars left"
        run.getSettingsName()   # the settings it runs with (its run plan's, its block's or its session plan's)
        run.print()
    """

    # =====================================================================
    def __init__(self, index, planName, runPlan=None, *, block=None, runner=None, sessionPlan=None, problem="", done=False):
        self.index, self.planName, self.runPlan = index, planName, runPlan
        self.block, self.runner, self.sessionPlan, self.problem, self.done = block, runner, sessionPlan, problem, done

    # =====================================================================
    def getLabel(self):
        """
        What the launcher calls it: "Run 0: bars left", for a block's run
        the run plan chosen and then the block, "Run 2: wedges (bars or
        wedges)", and "Run 3: (not chosen yet)" for one with no run plan;
        one run through already ends " · done".
        """
        if not self.planName: return f"Run {self.index}: (not chosen yet)"
        done = " · done" if self.done else ""
        if self.block is not None and self.runPlan is not None: return f"Run {self.index}: {self.runPlan.name} ({self.block.name}){done}"
        return f"Run {self.index}: {self.planName}{done}"

    # =====================================================================
    def getSettingsName(self):
        """The settings it runs with (pglRunPlan.getSettingsName): its run plan's, else its block's, else its session plan's; "" if none says."""
        if self.runPlan is None: return ""
        return self.runPlan.getSettingsName(self.sessionPlan, block=self.block)

    # =====================================================================
    def getProblem(self):
        """
        Why it can't be run here, "" if it can: no run plan (or it could not
        be loaded), a task this computer does not have, or task parameters
        that must be set first (pglRunPlan.getMissingTaskParameters).
        """
        if self.problem: return self.problem
        if self.runPlan is None: return f"Run {self.index} has no run plan."
        plan = self.runPlan
        if not plan.taskName: return f"Run plan {plan.name!r} (run {self.index}) has no task chosen.\n\nChoose one with its Edit… in the database viewer."
        if plan.getTaskClass() is None: return f"Run plan {plan.name!r} (run {self.index}) runs task {plan.taskName}, which this computer does not have.\n\nRun it on a computer that has the task, or choose another run."
        missing = plan.getMissingTaskParameters()
        if missing: return (f"Run plan {plan.name!r} (run {self.index}) can't run: its task parameter{'s' if len(missing) != 1 else ''} {', '.join(missing)} {'are' if len(missing) != 1 else 'is'} not set.\n\n"
                            "Set them with Edit task parameters… in the run plan's view in the database viewer.")
        return ""

    # =====================================================================
    def __repr__(self):
        return f"pglPlannedRun({self.getLabel()!r})"

    # =====================================================================
    def print(self):
        """Print the run: its run plan (and the block that chose it), its task, the settings it runs with, and why it can't run, if it can't."""
        pglMessages.printHeader(self.getLabel())
        pglMessages.print(f"Run plan: {self.runPlan.name if self.runPlan is not None else '(none)'}")
        if self.block is not None: pglMessages.print(f"Chosen by block: {self.block.name}" + (f" (random seed {self.runner.settings.randomSeed})" if self.runner is not None else ""))
        if self.done: pglMessages.print("Run through already")
        if self.runPlan is not None: pglMessages.print(f"Task: {self.runPlan.getTaskLabel()}")
        pglMessages.print(f"Settings: {self.getSettingsName() or '(none chosen)'}")
        problem = self.getProblem()
        if problem: pglMessages.print(f"Can't run: {problem.splitlines()[0]}")
        return True
