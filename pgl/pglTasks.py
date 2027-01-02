################################################################
#   filename: pglTasks.py
#    purpose: Some pre-defined tasks for use in PGL experiments
#         by: JLG
#       date: March 26, 2026
################################################################

#############
# Import modules
#############
from .pglExperiment import pglTask
from traitlets import Unicode
from .pglStaircase import pglStaircaseUpDown
from .pglParameter import pglParameter
from .pglMessages import pglMessages
from .pglEyeTracker import pglEyePositionSample
import matplotlib.pyplot as plt
import numpy as np

#############
# Fixation task: 2AFC on which arm of the fixation cross dims
#############
class pglFixationTaskLeftRight(pglTask):
    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("Fixation Task Left Right")

    ########################
    def __init__(self, pgl, demo=False):
        super().__init__(pgl)
        
        # for demo make fixSize large, and slow down timing. Otherwise the fixation
        # (type, size, line width, alpha, position) is the one set in the experiment's
        # settings (their Fixation fields), so fixSize None means the settings' size
        if demo:
            fixSize = 10.0
            slowDownFactor = 5
        else:
            fixSize = None
            slowDownFactor = 1
        
        # keep fixed parameters in settings (so they get saved)
        self.settings.config.fixSize = fixSize
        self.settings.config.slowDownFactor = slowDownFactor
        
        # segments. Fixation, Stimulus, Response
        self.settings.seglen = (slowDownFactor * np.array([0.5, 0.2, 3.0])).tolist()
        
        # do not print messages while running
        self.settings.verbose = False
        
        # add a parameter for which side of the fixation cross dims
        self.addParameter(pglParameter('side',(-1,1)))
        
        # initialize stairase
        self.staircase = pglStaircaseUpDown()
        self.staircase.startStaircase()

        # the fixation, made once the experiment's settings are known (configure)
        self.fixation = None
        self.horizontalColor = self.verticalColor = self.leftColor = self.rightColor = 1.0
        self.gotResponse = False

    ########################
    def configure(self, e):
        '''
        Make the fixation from the experiment's settings. A cross has a background
        disc (in the background color) blocking the stimulus behind it; ABC's own
        disc does that.
        '''
        super().configure(e)
        self.fixation = self.pgl.fixation(settings=e.settings, size=self.settings.config.fixSize)

    ########################
    def startSegment(self, startTime):
        '''
        Start a segment.
        '''
        super().startSegment(startTime)
        # display stimulus only during first segment
        if self.state.currentSegment==0:
            # reset response
            self.gotResponse = False
            # fixation cross starts out white
            self.horizontalColor = self.verticalColor = 1.0
            # get the current decrement value from the staircase
            self.decrement = self.staircase.get()
        elif self.state.currentSegment==1:
            # during the stimulus phase, the left and right sides are different colored
            self.leftColor = self.rightColor = 1.0
            # dim left or right side of fixation cross
            if self.currentParams['side']==-1:
                self.leftColor = 1-self.decrement
            else:
                self.rightColor = 1-self.decrement
        elif self.state.currentSegment==2:
            # during response phase, make vertical change color
            self.verticalColor = [0.0, 1.0, 1.0]

    ########################
    def updateScreen(self):
        
        # made here if configure did not run (e.g. the task drawn on its own)
        if self.fixation is None: self.fixation = self.pgl.fixation(settings=self.e.settings if self.e is not None else None, size=self.settings.config.fixSize)

        # the arms' colors: during the stimulus, the left and right arms differ,
        # otherwise the horizontal arms share one color. The vertical arms and
        # where the arms meet take the vertical color
        if self.state.currentSegment==1:
            self.fixation.leftColor, self.fixation.rightColor = self.leftColor, self.rightColor
        else:
            self.fixation.leftColor = self.fixation.rightColor = self.horizontalColor
        self.fixation.topColor = self.fixation.bottomColor = self.fixation.centerColor = self.verticalColor

        # draw the fixation
        self.fixation.display()
        
    ########################
    def handleSubjectResponse(self, response, updateTime):
        # already received a response
        if self.gotResponse: return None
        # mark that we got a response
        self.gotResponse = True
        # default to incorrect
        self.leftColor = self.rightColor = self.horizontalColor = self.verticalColor = [1.0, 0.0, 0.0]
        correct = False
        # check if response is correct
        if ((response==0 and self.currentParams['side']==-1) or
            (response==1 and self.currentParams['side']==1)):
            correct = True 
            self.leftColor = self.rightColor = self.horizontalColor = self.verticalColor = [0.0, 1.0, 0.0]
        # update staircase
        self.staircase.update(self.decrement, correct)
        print(f"(fixationTaskLeftRight) Decrement {self.decrement}: {'correct' if correct else 'incorrect'}")
        # return response type
        return correct

# todo: If subject does not respond within time limit, treat as incorrect response
# todo: Only allow one response per trial
# todo: Restart at previous threshold


# Set up bar task
class pglBarTask(pglTask):
    
    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("Bar Mapping Task")

    # Record the drawing commands, so a stimulus movie can be made from each run
    # (e.g. for pRF fitting). Each frame draws one bar: about 4 commands (two
    # transforms, the quad, the flush); 6 allows for a little more.
    recordDisplayCommands = True
    commandsPerFrame = 6

    ########################
    def __init__(self, pgl, volumePeriod=1.0, barSweepPeriod=24.0, sweepWidth=None, sweepHeight=None, randomSeed=None):
        super().__init__(pgl)

        # Validate timing independently of the screen, so runDuration is
        # available before initScreen() for recording-capacity estimates.
        volumePeriod = float(volumePeriod)
        barSweepPeriod = float(barSweepPeriod)
        if not np.isfinite(volumePeriod) or volumePeriod <= 0: raise ValueError("volumePeriod must be finite and greater than zero.")
        if not np.isfinite(barSweepPeriod) or barSweepPeriod <= 0: raise ValueError("barSweepPeriod must be finite and greater than zero.")

        # Require at least two volumes so a half-length catch is nonempty.
        nVolumesPerSweep = round(barSweepPeriod / volumePeriod)
        if nVolumesPerSweep < 2: raise ValueError("barSweepPeriod must round to at least two scanner volumes.")
        barSweepPeriod = nVolumesPerSweep * volumePeriod

        # set as main task for detecting aborted runs
        self.settings.isMainTask = True
        
        # Every segment runs for half a nominal volume period, then waits
        # for the next scanner trigger.
        self.settings.seglen = [volumePeriod / 2] * nVolumesPerSweep
        self.settings.waitUntilVolumeTrigger = [True] * nVolumesPerSweep

        # Store stimulus settings, but do not read screen dimensions yet.
        # None means configure() will use the initialized screen dimensions.
        config = self.settings.config
        config.barWidth = 2
        config.directions = np.arange(0, 360, 45)
        config.volumePeriod = volumePeriod
        config.nVolumesPerSweep = nVolumesPerSweep
        config.barSweepPeriod = barSweepPeriod
        config.sweepWidth = sweepWidth
        config.sweepHeight = sweepHeight

        # Catch duration rounds down for odd sweep lengths.
        config.nVolumesForBlankCatchTrial = nVolumesPerSweep // 2

        # One planned run contains every direction once and one blank catch.
        # These estimates do not change the task's trial limit.
        config.nTrialsPerRun = len(config.directions) + 1
        config.nVolumesPerRun = len(config.directions) * config.nVolumesPerSweep + config.nVolumesForBlankCatchTrial
        config.runDuration = config.nVolumesPerRun * config.volumePeriod

        # Report nominal duration, excluding calibration and pre-start waiting.
        catchDuration = config.nVolumesForBlankCatchTrial * config.volumePeriod
        print(f"(pglBarTask) Planned run: {config.nTrialsPerRun} trials ({len(config.directions)} stimulus sweeps + 1 blank catch), {config.runDuration // 60:.0f} minutes {config.runDuration % 60:.1f} seconds, {config.nVolumesPerRun} volumes.")
        print(f"  Stimulus sweep: {config.barSweepPeriod:.1f} seconds, {config.nVolumesPerSweep} volumes.")
        print(f"  Blank catch: {catchDuration:.1f} seconds, {config.nVolumesForBlankCatchTrial} volumes.")

        # Insert a randomly positioned catch without consuming a direction.
        dirParam = pglParameter('directions', config.directions, randomSeed=randomSeed, catchTrialEvery=config.nTrialsPerRun)
        self.addParameter(dirParam)
        self.settings.randomSeed = dirParam.settings.randomSeed

        # set the number of trials to run for
        self.settings.nTrials = self.settings.config.nTrialsPerRun
        
        # Stimulus creation is deferred until the screen has been initialized.
        self.bars = None
        
    ########################
    @classmethod
    def estimateDuration(cls, **taskParameters):
        """How long a run takes (seconds), from volumePeriod (the TR): its sweeps, then the blank catch trial of half a sweep
        (config.runDuration), not counting the wait for the first volume. None if the parameters can't make the task."""
        task = cls._makeForEstimate(**taskParameters)
        return float(task.settings.config.runDuration) if task is not None else None

    ########################
    def configure(self, e):
        """Resolve screen-dependent dimensions and create the bar stimulus.

        Called by initScreen() after the screen and visual-angle coordinates
        are initialized. Resolved dimensions remain in config for saving and
        subsequent stimulus reconstruction.
        """
        super().configure(e)

        if not self.pgl.isOpen(): raise RuntimeError("The screen must be open before configuring the bar task.")
        if self.pgl.coordinateFrame != "visualAngle": raise RuntimeError("The bar task requires visual-angle coordinates.")

        config = self.settings.config

        # Resolve defaults only now, never from stale or uninitialized screen
        # dimensions during task construction.
        sweepWidth = self.pgl.screenWidth.deg if config.sweepWidth is None else config.sweepWidth
        sweepHeight = self.pgl.screenHeight.deg if config.sweepHeight is None else config.sweepHeight
        sweepWidth = float(sweepWidth)
        sweepHeight = float(sweepHeight)

        # Reject invalid geometry here instead of crashing during acquisition
        # when the checkerboard attempts to index an empty coordinate array.
        if not np.isfinite(sweepWidth) or sweepWidth <= 0: raise ValueError(f"Bar sweep width must be finite and positive; got {sweepWidth}.")
        if not np.isfinite(sweepHeight) or sweepHeight <= 0: raise ValueError(f"Bar sweep height must be finite and positive; got {sweepHeight}.")

        config.sweepWidth = sweepWidth
        config.sweepHeight = sweepHeight

        # Construct the checkerboard only after its dimensions are valid.
        self.bars = self.pgl.bar(width=config.barWidth, nVolumesPerSweep=config.nVolumesPerSweep, sweepWidth=config.sweepWidth, sweepHeight=config.sweepHeight)
        if self.bars is None: raise RuntimeError("Could not create the bar stimulus.")
        
    ########################
    def modifyTrialSegments(self, seglen):
        """Shorten blank catches to the configured number of scanner volumes."""
        if self.currentParams['directions'] is None:
            return seglen[:self.settings.config.nVolumesForBlankCatchTrial]
        return seglen
                
    ########################
    def startTrial(self, startTime):
        """Restart the bar for each new trial."""
        super().startTrial(startTime)

        # Each trial starts a fresh sweep, independently of how many scanner
        # triggers arrived during the previous trial. Initialize on the next
        # actual draw so the sweep uses that frame's current volume number.
        # Blank catches do not draw, so initialization remains deferred.
        if self.bars is not None: self.bars.volumeNumber = None
                
    ########################
    def updateScreen(self):
        
        # draw the bars (but if the dir is None then this is a catch trial)
        dir = self.currentParams['directions']
        if dir is not None: self.bars.display(dir=dir, volumeNumber=self.e.state.volumeNumber)
        
    ########################
    def getStimulusFrames(self, pgl, events, settings, screenWidth=800, screenHeight=600):
        """Reconstruct stimulus and blank frames from recorded segment starts.

        Catch duration comes from the recorded events, so shortened catches
        need no special timing calculation here.

        Requires scanner volume triggers. Volumes with no segment start
        remain zero-filled, matching the existing reconstruction behavior.
        """
        config = self.settings.config

        print(
            f"(pglBarTask:getStimulusFrames) Initializing bar stimulus with "
            f"width={config.barWidth}, nVolumesPerSweep={config.nVolumesPerSweep}, "
            f"sweepWidth={config.sweepWidth}, sweepHeight={config.sweepHeight}"
        )

        self.bars = pgl.bar(
            width=config.barWidth,
            nVolumesPerSweep=config.nVolumesPerSweep,
            sweepWidth=config.sweepWidth,
            sweepHeight=config.sweepHeight,
        )

        # Merge scanner events and task boundaries without modifying inputs.
        combinedEvents = sorted(list(events) + list(self.data.events), key=lambda event: event.timestamp)
        volumeTimestamps = [event.timestamp for event in combinedEvents if event.type == 'volumeTrigger']
        nVols = len(volumeTimestamps)
        if nVols == 0: raise ValueError("Cannot reconstruct volume-indexed frames without volume triggers.")

        frames = np.zeros((nVols, screenHeight, screenWidth, 4))
        timeStamps = [timestamp - volumeTimestamps[0] for timestamp in volumeTimestamps]
        print(f"(pglBarTask:getStimulusFrames) Capturing {nVols} frames")

        # Preserve the existing pixel-to-visual-angle coordinate calculation.
        y, x = np.indices((screenHeight, screenWidth))
        xDeg = np.degrees(2 * np.arctan(((x - screenWidth / 2) * (settings.displayWidth / screenWidth)) / (2 * settings.displayDistance)))
        yDeg = np.degrees(2 * np.arctan(((y - screenHeight / 2) * (settings.displayHeight / screenHeight)) / (2 * settings.displayDistance)))

        volumeNumber = 0
        trialNumber = 0
        direction = None
        screenOpened = False
        captureStarted = False

        try:
            # Initialize the standalone reconstruction screen.
            pgl.open(0, screenWidth, screenHeight)
            screenOpened = pgl.isOpen()
            if not screenOpened: raise RuntimeError("Could not open the reconstruction screen.")

            pgl.visualAngle(settings.displayDistance, settings.displayWidth, settings.displayHeight)
            pgl.clearScreen(0.5)
            pgl.frameGrabInit()
            captureStarted = True
            pgl.flush()

            for event in combinedEvents:
                if event.type == 'volumeTrigger': volumeNumber += 1

                if event.type == 'trial' and event.eventType == 'start':
                    if trialNumber >= len(self.data.params):
                        raise ValueError("Recorded trial starts exceed saved parameter entries.")

                    # None explicitly denotes a catch; a missing key is an error.
                    direction = self.data.params[trialNumber]['directions']
                    trialNumber += 1
                    # Match acquisition: each trial begins a fresh bar sweep.
                    self.bars.volumeNumber = None

                if event.type == 'segment' and event.eventType == 'start':
                    if trialNumber == 0: raise ValueError("Segment start occurred before any trial start.")
                    if not 1 <= volumeNumber <= nVols:
                        raise ValueError("Segment start has no valid scanner-volume index.")

                    # Clear explicitly so a catch cannot retain the prior bars.
                    # This is standalone reconstruction, not concurrent tasks.
                    pgl.clearScreen(0.5)
                    if direction is not None: self.bars.display(dir=direction, volumeNumber=volumeNumber)

                    pgl.flush()
                    frames[volumeNumber - 1] = pgl.frameGrab()

                    # Do not access bar sweep state during a blank catch.
                    print(
                        f"(pglBarTask:getStimulusFrames) Captured frame for "
                        f"dir={direction} segmentNum={event.segmentNum} "
                        f"volumeNumber={volumeNumber}/{nVols}"
                    )

        finally:
            # Attempt screen closure even if stopping frame capture fails.
            try:
                if captureStarted: pgl.frameGrabEnd()
            finally:
                if screenOpened: pgl.close()

        return frames, xDeg, yDeg, timeStamps
    
##############################################
# test task for testing settings
##############################################
class pglTestTask(pglTask):
    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("Test Task")

    responseText = ""
    eventDescription = ""
    # frame buffer bit depth text, worked out once the screen is open
    _colorBitDepthText = None
    # key and eat keys settings text, worked out once
    _keySettingsText = None
    _eatKeysText = None

    ########################
    def _getKeySettingsText(self):
        '''
        Text for the experiment's keys (start and end only when enabled) and for which
        keys are suppressed from other applications.
        '''
        settings = self.e.settings
        keys = []
        if settings.enableStartKey and settings.startKey: keys.append(f"start: {settings.startKey}")
        if settings.endKey: keys.append(f"end: {settings.endKey}")
        keys.append(f"volume trigger: {settings.volumeTriggerKey or 'none'}")
        keys.append(f"response: {settings.responseKeys or 'none'}")

        # all keys covers the others; otherwise list experiment keys and special keys
        if settings.eatAllKeys:
            eaten = ["all keys (escape still ends the experiment)"]
        else:
            eaten = []
            if settings.eatKeys: eaten.append("experiment keys")
            if settings.eatSpecialKeys and settings.specialKeysToEat: eaten.append(f"special keys: {settings.specialKeysToEat}")
        return "keys: " + ", ".join(keys), "eat keys: " + (", ".join(eaten) or "none")

    ########################
    def _getColorBitDepthText(self):
        '''
        The frame buffer bit depth, e.g. "10 bit (validated)". 8 bit is assumed to work; deeper
        bit depths say whether pglDisplayCalibration.validateBitDepth measured them with the
        display's luminance calibration.
        '''
        bitDepth = self.pgl.colorBitDepth
        if bitDepth == "8 bit": return bitDepth
        result = None
        if self.e.state.display.luminanceCalibration[0] != "None":
            luminance = self.e.getDisplayCalibrations().luminance
            if luminance is not None: result = luminance.getBitDepthValidation(bitDepth)
        if result is None: return f"{bitDepth} (unvalidated)"
        status = {"finer than 8 bit": "validated", "8 bit": "validation failed: measured as 8 bit", "too noisy to tell": "validation inconclusive"}.get(result.get("behavesLike"), "unvalidated")
        return f"{bitDepth} ({status})"

    def updateScreen(self):
        # put upt the bulls eye
        self.pgl.bullseye()

        # draw the text above the experiment's stencil so all of it shows, then
        # turn the stencil back on (other tasks always draw inside the stencil)
        stencil = self.pgl.currentStencil
        if stencil: self.pgl.stencilSelect(0)
        try:
            self._displayText()
        finally:
            if stencil: self.pgl.stencilSelect(stencil)

    ########################
    def _displayText(self):
        # screen dimensions, top right
        self.pgl.text(f"[distance: {self.pgl.distanceToScreen.cm:.1f} cm]", line=1, xAlign=1, x=self.pgl.screenWidth.deg/2)
        self.pgl.text(f"[{self.pgl.screenWidth.cm} x {self.pgl.screenHeight.cm}] cm", line=2, xAlign=1, x=self.pgl.screenWidth.deg/2)
        self.pgl.text(f"[{self.pgl.screenWidth.deg:.1f} x {self.pgl.screenHeight.deg:.1f}] deg", line=3, xAlign=1, x=self.pgl.screenWidth.deg/2)
        self.pgl.text(f"[{self.pgl.screenWidth.pix} x {self.pgl.screenHeight.pix}] pixels frameRate: {self.pgl.frameRate}", line=4, xAlign=1, x=self.pgl.screenWidth.deg/2)

        # display how to end
        self.pgl.text("Press 'ESC' to quit", line=1, xAlign=-1, x=-self.pgl.screenWidth.deg/2)
        
        # and text for what trial we are on 
        # This will just update every trial
        self.pgl.text(f"Trial {self.state.currentTrial+1}", line=2, xAlign=-1, x=-self.pgl.screenWidth.deg/2)
        
        if self.e is not None:
            # print volume number
            self.pgl.text(f"Volume {self.e.state.volumeNumber}", line=3, xAlign=-1, x=-self.pgl.screenWidth.deg/2)
            triggerStats = self.e.data.getTriggerStats()
            if triggerStats.last is not None:
                self.pgl.text(f"Last volume interval: {triggerStats.last:.6f} seconds", line=4, xAlign=-1, x=-self.pgl.screenWidth.deg/2)
            
            
            elapsed = self.pgl.getSecs() - self.e.data.startTime
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            self.pgl.text(f"{minutes:02d}:{seconds:02d}", line=5, xAlign=-1, x=-self.pgl.screenWidth.deg/2)
            if self.responseText != "":
                self.pgl.text(self.responseText, line=6, xAlign=-1, x=-self.pgl.screenWidth.deg/2)
            
            # add some more info about experiemnt, with the frame buffer bit depth on the same line
            if self._colorBitDepthText is None: self._colorBitDepthText = self._getColorBitDepthText()
            if self.e.state.display.luminanceCalibration[0] == "None":
                self.pgl.text(f"No luminance calibration, {self._colorBitDepthText}", line=-1, xAlign=1, x=self.pgl.screenWidth.deg/2)
            elif self.e.settings.calibrateForGamma[0] == 0:
                self.pgl.text(f"Using default gamma table, {self._colorBitDepthText}", line=-1, xAlign=1, x=self.pgl.screenWidth.deg/2)
            else:
                self.pgl.text(f"gamma: {self.e.settings.calibrateForGamma[0]} using calibration: {self.e.state.calibrations.get('luminance', self.e.state.display.luminanceCalibration[0])}, {self._colorBitDepthText}", line=-1, xAlign=1, x=self.pgl.screenWidth.deg/2)
            
            # selected hardware above the display calibration info: digitalIO, devices, then eyetracker
            settings = self.e.settings
            eyetracker = settings.eyetracker[0] if settings.eyetracker else "None"
            self.pgl.text(f"eyetracker: {eyetracker}", line=-4, xAlign=1, x=self.pgl.screenWidth.deg/2)
            self.pgl.text(f"devices: {', '.join(settings.devices) or 'None'}", line=-3, xAlign=1, x=self.pgl.screenWidth.deg/2)
            self.pgl.text(f"digitalIO: {', '.join(settings.digitalIO) or 'None'}", line=-2, xAlign=1, x=self.pgl.screenWidth.deg/2)

            # key settings above the key press notices, and eat keys settings above those
            if self._keySettingsText is None: self._keySettingsText, self._eatKeysText = self._getKeySettingsText()
            self.pgl.text(self._eatKeysText, line=-3, xAlign=-1, x=-self.pgl.screenWidth.deg/2)
            self.pgl.text(self._keySettingsText, line=-2, xAlign=-1, x=-self.pgl.screenWidth.deg/2)

            # display events
            if self.eventDescription != "":
                self.pgl.text(self.eventDescription, line=-1, xAlign=-1, x=-self.pgl.screenWidth.deg/2)
    
    def handleSubjectResponse(self, response, updateTime):
        self.responseText = f"Subject response received: {response} at {updateTime - self.e.data.startTime:.2f} seconds"

    ########################
    def handleEvents(self, events):
        for event in events:
            if event.eventType in {'keydown','keyup'}:
                self.eventDescription = f"{event.eventType}: {event.keyChar}"
            else:
                self.eventDescription = f"{event.eventType}"

##############################################
# Eye tracking calibration task
##############################################
class pglEyeTrackingCalibrationTask(pglTask):
    
    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("Eye Tracking Calibration")

    ########################
    def __init__(self, pgl):
        super().__init__(pgl)

    ########################
    def configure(self, e):
        '''
        Configure the eye tracker settings, this will be called by initScreen once the experiment is setup
        '''
        if e.eyeTrackerSettings is None:
            pglMessages.message("No eye tracker settings found, cannot run eye tracking calibration task")
            self.settings.config.hasEyeTracker = False
            return
        
        # check if eye tracker is initialized
        if e.eyeTracker is None:
            pglMessages.message("No eye tracker initialized, cannot run eye tracking calibration task")
            self.settings.config.hasEyeTracker = False
            return
        
        # has eye tracker
        self.settings.config.hasEyeTracker = True
        
        # calibration width and height in degrees (the settings give them in degrees or percent of the screen)
        calibrationWidth, calibrationHeight = e.eyeTrackerSettings.calibrationSizeDeg(self.pgl.screenWidth.deg, self.pgl.screenHeight.deg)

        # calibration settings
        self.settings.config.calibrationPoints = self.makeCalibrationPoints(nCalibrationPoints=e.eyeTrackerSettings.nCalibrationPoints, calibrationWidth=calibrationWidth, calibrationHeight=calibrationHeight)
        if self.settings.config.calibrationPoints is None: return
        self.settings.config.nCalibrationPoints = e.eyeTrackerSettings.nCalibrationPoints
        self.settings.config.calibrationWidth = calibrationWidth
        self.settings.config.calibrationHeight = calibrationHeight

        # set parameters for stable fixation check. Duration is the time (in seconds) that
        # stable fixation must be held for, Fixation tolerance is how far one sample
        # can be (max) from the next sample to be considered stable fixation. If greater
        # than this amount, then the duration interval is reset to 0. Samples are taken
        # once every screen refresh
        self.settings.config.stableDuration= float(e.eyeTrackerSettings.stableDuration)/1000.0
        self.settings.config.stableFixationTolerance = e.eyeTrackerSettings.stableFixationTolerance
        
        # number of repeats and trials
        self.settings.nRepeats = e.eyeTrackerSettings.nRepeats
        self.settings.nTrials = e.eyeTrackerSettings.nRepeats * e.eyeTrackerSettings.nCalibrationPoints
        
        # First segment is to give subject time to acquire targer
        # Second segment is over when stable fixation is detected
        self.settings.seglen = [0.2, np.inf]

        # add parameters for calibration points
        calibrationPoints = pglParameter('calibrationPoint',self.settings.config.calibrationPoints)        
        self.addParameter(calibrationPoints)
       
    ########################
    # startSegment
    ########################
    def startTask(self, startTime):
        '''
        If no eye tracker is initialized, then return False to abort running this task
        '''
        if self.settings.config.hasEyeTracker == False: 
            return False
        else:
            return True

    ########################
    # startSegment
    ########################
    def startSegment(self, startTime):
        '''
        Start a segment.
        '''        
        if self.state.currentSegment == 0:
            # where the subject is asked to look (pglTestEyeTracker looks there while the mouse is still)
            if self.e.eyeTracker is not None: self.e.eyeTracker.setGazeTarget(*self.currentParams['calibrationPoint'])
        if self.state.currentSegment == 1:
            # initialize stable fixation window
            self.state.stableFixationStart = startTime
            self.state.stableFixationSamples = []

    ########################
    # endTask
    ########################
    def endTask(self):
        '''No target to look at once the task is done.'''
        if self.e.eyeTracker is not None: self.e.eyeTracker.setGazeTarget(None)

    ########################
    # pointDescription
    ########################
    def pointDescription(self):
        '''"Calibration point 3 of 17 at (12.5, 7.0) deg", for the current trial.'''
        x, y = self.currentParams['calibrationPoint']
        return f"Calibration point {self.state.currentTrial + 1} of {int(self.settings.nTrials)} at ({x:.1f}, {y:.1f}) deg"
            

    ########################
    # updateScreen
    ########################
    def updateScreen(self):
        '''
        draw calibration points
        '''
        calibrationPoint = self.currentParams['calibrationPoint']
        self.pgl.fixationABC(x=calibrationPoint[0], y=calibrationPoint[1])
        
        # if we are in the segment for testing stable fixation
        if self.state.currentSegment == 1:
            # get next sample
            if self.e.eyeTracker is None:
                # no eye tracker initialized, just wait 1 s
                if self.pgl.getSecs() - self.startSegment > (1 - self.seglen[0]):
                    pglMessages.message("No eye tracker")
                    self.jumpSegment()
                    return
            else:
                # get eye position
                eyePosition = self.e.eyeTracker.getEyePosition().get('either',None)

                if eyePosition is None:
                    # must be failed eye tracker, reset stableFixation
                    self.state.stableFixationSamples = []
                else:
                    # check if this is the first sample
                    if len(self.state.stableFixationSamples) == 0:
                        # keep the time
                        self.state.stableFixationStart = self.pgl.getSecs()
                    # check distance of last fixation, note that - is overloaded for euclidean distance
                    elif eyePosition - self.state.stableFixationSamples[-1] > self.settings.config.stableFixationTolerance:
                        # sample is too far away from last fixation, so must have broken fixation, restart
                        self.state.stableFixationSamples = []
                        self.state.stableFixationStart = self.pgl.getSecs()
                    
                    # save sample
                    self.state.stableFixationSamples.append(eyePosition)

                    # passed fixation tolerance test, so check if we now have passed duration 
                    if self.pgl.getSecs() - self.state.stableFixationStart > self.settings.config.stableDuration:
                        # passed stable fixation test, so we now are done,
                        eyePosition = pglEyePositionSample.median(self.state.stableFixationSamples)
                        self.data.trialVariables[-1]['eyePosition'] = eyePosition
                        error = np.hypot(eyePosition.x - calibrationPoint[0], eyePosition.y - calibrationPoint[1])
                        pglMessages.message(f"{self.pointDescription()}: gaze held at ({eyePosition.x:.2f}, {eyePosition.y:.2f}), error {error:.2f} deg", messageType='experiment')
                        #  jump to next segment will move to next fixation point
                        self.jumpSegment()
                        return
                                        
    ########################
    # handle events
    ########################
    def handleEvents(self, events):
        for event in events:
            if event.eventType == 'keydown' and event.keyChar == 'space':
                # jump out of segment (can be used for aborting stable fixation check)
                if self.state.currentSegment == 1: pglMessages.message(f"{self.pointDescription()}: skipped", messageType='experiment')
                self.jumpSegment()

    ########################
    # display
    ########################
    def display(self, ax=None):
        '''
        Display calibration targets and measured eye positions.

        Calibration targets are shown as solid circles. Eye positions measured
        for trials are shown as '+' markers in the color corresponding to the
        calibration target presented on that trial.
        '''
        if self.settings.config.hasEyeTracker == False: 
            pglMessages.message("No eye tracker initialized, cannot display eye tracking calibration task")
            return
        
        # Create an axes if the caller did not provide one.
        if ax is None:
            figure, ax = plt.subplots()

        calibrationPoints = self.settings.config.calibrationPoints

        if not calibrationPoints:
            pglMessages.warning("No calibration points available.")
            return ax

        # Get colormap for each of the calibration points, and make a dict to
        # retrieve the right color for each calibration point
        colorMap = plt.get_cmap('tab20')
        pointColors = {
            tuple(calibrationPoint): colorMap(pointIndex)
            for pointIndex, calibrationPoint in enumerate(calibrationPoints)
        }

        # Draw every calibration target once as a filled circle.
        for pointIndex, calibrationPoint in enumerate(calibrationPoints):
            x, y = calibrationPoint
            color = pointColors[tuple(calibrationPoint)]

            ax.scatter(x,y,s=100,marker='o',color=color,edgecolors='white',linewidths=0.75,zorder=2,label=f'Calibration point {pointIndex + 1}')

        # self.data.params and self.data.trialVariables have one entry
        # per trial, in matching order.
        for trialIndex, (trialParams, trialVariables) in enumerate(
            zip(self.data.params, self.data.trialVariables)
        ):
            calibrationPoint = trialParams.get('calibrationPoint', None)

            if calibrationPoint is None: continue

            eyePosition = trialVariables.get('eyePosition', None)

            # A trial can have no eyePosition, e.g. no tracker or aborted trial.
            if eyePosition is None: continue

            calibrationPoint = tuple(calibrationPoint)

            # Plot measured position as a plus sign matching its target's color.
            ax.scatter(eyePosition.x,eyePosition.y,s=150,marker='+',color=pointColors[calibrationPoint],linewidths=2.5,zorder=3)

        ax.axhline(0, color='0.8', linewidth=0.75, zorder=0)
        ax.axvline(0, color='0.8', linewidth=0.75, zorder=0)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('Horizontal position (deg)')
        ax.set_ylabel('Vertical position (deg)')
        ax.set_title(self.settings.taskName)
        ax.grid(True, alpha=0.25)

        return ax
    
    ########################
    # make calibration points
    ########################
    def makeCalibrationPoints(self, nCalibrationPoints, calibrationWidth, calibrationHeight):
        """
        Validate a requested calibration-point count and return calibration
        target positions centered at (0, 0).

        Parameters
        ----------
        nCalibrationPoints : int
            Must be one of: 5, 9, 13, or 17.

        calibrationWidth : float
            Total horizontal width covered by calibration targets.
            Targets range from -calibrationWidth / 2 to +calibrationWidth / 2.

        calibrationHeight : float
            Total vertical height covered by calibration targets.
            Targets range from -calibrationHeight / 2 to +calibrationHeight / 2.

        Returns
        -------
        list[tuple[float, float]]
            List of (x, y) calibration-target coordinates.
        """

        validCalibrationPointCounts = (5, 9, 13, 17)

        if nCalibrationPoints not in validCalibrationPointCounts:
            pglMessages.warning(f"nCalibrationPoints must be one of {validCalibrationPointCounts}; got {nCalibrationPoints}")
            return None

        if not isinstance(calibrationWidth, (int, float)):
            pglMessages.warning(f"calibrationWidth must be a finite numeric value; got {calibrationWidth!r}")
            return None

        if not isinstance(calibrationHeight, (int, float)):
            pglMessages.warning(f"calibrationHeight must be a finite numeric value; got {calibrationHeight!r}")
            return None

        if calibrationWidth <= 0:
            pglMessages.warning(f"calibrationWidth must be greater than zero; got {calibrationWidth}")
            return None

        if calibrationHeight <= 0:
            pglMessages.warning(f"calibrationHeight must be greater than zero; got {calibrationHeight}")
            return None

        halfWidth = calibrationWidth / 2.0
        halfHeight = calibrationHeight / 2.0

        innerWidth = calibrationWidth / 4.0
        innerHeight = calibrationHeight / 4.0

        centerPoint = (0.0, 0.0)

        # Four outer corners.
        outerCornerPoints = [
            (-halfWidth, -halfHeight),
            ( halfWidth, -halfHeight),
            ( halfWidth,  halfHeight),
            (-halfWidth,  halfHeight),
        ]

        # Four midpoint targets on the outer rectangle.
        outerEdgePoints = [
            (0.0,       -halfHeight),  # top
            (halfWidth,  0.0),         # right
            (0.0,        halfHeight),  # bottom
            (-halfWidth, 0.0),         # left
        ]

        # Four corners of an inner rectangle.
        innerCornerPoints = [
            (-innerWidth, -innerHeight),
            ( innerWidth, -innerHeight),
            ( innerWidth,  innerHeight),
            (-innerWidth,  innerHeight),
        ]

        # Four midpoint targets on the inner rectangle.
        innerEdgePoints = [
            (0.0,        -innerHeight),
            (innerWidth,  0.0),
            (0.0,         innerHeight),
            (-innerWidth, 0.0),
        ]

        if nCalibrationPoints == 5:
            # Center + four corners.
            calibrationPoints = [
                centerPoint,
                *outerCornerPoints,
            ]

        elif nCalibrationPoints == 9:
            # Standard 3 x 3 layout:
            # center + four corners + top/right/bottom/left edge midpoints.
            calibrationPoints = [
                centerPoint,
                *outerCornerPoints,
                *outerEdgePoints,
            ]

        elif nCalibrationPoints == 13:
            # 9-point outer layout plus four inner-diagonal points.
            calibrationPoints = [
                centerPoint,
                *outerCornerPoints,
                *outerEdgePoints,
                *innerCornerPoints,
            ]

        else:  # nCalibrationPoints == 17
            # Outer 8-point ring + inner 8-point ring + center.
            calibrationPoints = [
                centerPoint,
                *outerCornerPoints,
                *outerEdgePoints,
                *innerCornerPoints,
                *innerEdgePoints,
            ]

        assert len(calibrationPoints) == nCalibrationPoints

        return calibrationPoints

##############################################
# display a message and prompt for subject to hit key
##############################################
class pglMessageAckTask(pglTask):
    
    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("Acknowledge Message")

    ########################
    def __init__(self, pgl, message="Hit any button to continue", ackKey='space'):
        super().__init__(pgl)

        # set seglens
        self.settings.seglen = [np.inf]

        # fixed parameters, these will automatically be saved in the settings file
        self.settings.config.message = message
        self.settings.config.ackKey = ackKey
        self.settings.nTrials=1

    ########################
    def configure(self, e):

        self.state.ackKeyCode = self.pgl.devicesGetKeyboard().charToKeyCode(self.settings.config.ackKey)

    ########################
    # updateScren
    ########################
    def updateScreen(self):
        '''
        draw text
        '''
        self.pgl.text(self.settings.config.message,y=0)

    ########################
    # handleSubjectResponse
    ########################    
    def handleSubjectResponse(self, response, updateTime):
        self.jumpSegment()


    ########################
    # handleEvents
    ########################
    def handleEvents(self, events):
        '''
        '''
        if [e for e in events if e.type == "keyboard" and e.eventType == "keydown"and e.keyCode == self.state.ackKeyCode]: 
            self.jumpSegment()


        

##############################################
# Temporal validation task: flash the screen at stepped contrasts
##############################################
class pglTemporalValidationTask(pglTask):
    """Flashes the whole screen white and black, for the temporal validation.

    Each trial has nSegments segments of segmentLength seconds (rounded to frames
    by the display), alternating white (even segments) and black (odd segments).
    White is drawn at the trial's contrast, a parameter that steps through
    contrasts in order, one per trial (not randomized). Used by
    pglDisplayCalibration.validateTemporal, which records the screen with a
    photodiode while it runs.
    """

    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("Temporal Validation Task")

    ########################
    def __init__(self, pgl, contrasts=(0.2, 0.4, 0.6, 0.8, 1.0), nTrials=5, nSegments=10, segmentLength=0.1):
        super().__init__(pgl)

        contrasts = [float(value) for value in contrasts]
        if not contrasts or any(not np.isfinite(value) or not 0 <= value <= 1 for value in contrasts): raise ValueError("contrasts must be values between 0 and 1.")
        if int(nSegments) < 2: raise ValueError("nSegments must be at least 2, so each trial has a white and a black segment.")
        if not np.isfinite(segmentLength) or segmentLength <= 0: raise ValueError("segmentLength must be a positive number of seconds.")

        # set as main task for detecting aborted runs
        self.settings.isMainTask = True

        # segments of equal length, alternating white and black
        self.settings.seglen = [float(segmentLength)] * int(nSegments)

        # one contrast per trial, in the order given
        self.addParameter(pglParameter("contrast", contrasts, randomize=False, description="Gray level of the white segments (normalized 0-1)"))
        self.settings.nTrials = int(nTrials)

    ########################
    def updateScreen(self):
        # white segments at the trial's contrast, black ones at 0, over the whole screen
        level = self.currentParams["contrast"] if self.state.currentSegment % 2 == 0 else 0.0
        self.pgl.rect(0, 0, self.pgl.screenWidth.deg, self.pgl.screenHeight.deg, [level, level, level])

##############################################
# Temporal validation task: sinusoidal luminance modulation at stepped frequencies
##############################################
class pglTemporalSinusoidTask(pglTask):
    """Modulates the whole screen sinusoidally around mid gray, for the temporal validation.

    Each trial is one segment of segmentLength seconds at the trial's frequency, a
    parameter that steps through frequencies in order (not randomized), repeated
    nRepeats times. As in a real experiment, the phase steps by frame count from the
    segment's start (like pglStimulusFlicker(framewise=True)): frame n of a segment
    shows gray level 0.5 + 0.5 * contrast * sin(2 pi frequency n / frameRate), so each
    trial starts at mid gray, rising. Used by pglDisplayCalibration.validateTemporalSinusoid,
    which records the screen with a photodiode while it runs.
    """

    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("Temporal Sinusoid Task")

    ########################
    def __init__(self, pgl, frequencies=(0.5, 1, 2, 3, 5, 10), nRepeats=3, segmentLength=2.0, contrast=1.0):
        super().__init__(pgl)

        frequencies = [float(value) for value in frequencies]
        if not frequencies or any(not np.isfinite(value) or value <= 0 for value in frequencies): raise ValueError("frequencies must be positive numbers of cycles per second (Hz).")
        if not np.isfinite(segmentLength) or segmentLength <= 0: raise ValueError("segmentLength must be a positive number of seconds.")
        if not 0 < contrast <= 1: raise ValueError("contrast must be greater than 0 and at most 1.")
        self.contrast = float(contrast)

        # set as main task for detecting aborted runs
        self.settings.isMainTask = True

        # one segment per trial
        self.settings.seglen = [float(segmentLength)]

        # one frequency per trial, in the order given, repeated nRepeats times
        self.addParameter(pglParameter("frequency", frequencies, randomize=False, description="Temporal frequency of the luminance modulation (Hz)"))
        self.settings.nTrials = len(frequencies) * int(nRepeats)

        # frames drawn since the current segment started (see updateScreen)
        self._segmentKey, self._segmentFrame = None, 0

    ########################
    def updateScreen(self):
        # count frames from the segment's start: frame 0 is the segment's first frame
        key = (self.state.currentTrial, self.state.currentSegment)
        if key != self._segmentKey: self._segmentKey, self._segmentFrame = key, 0
        else: self._segmentFrame += 1

        # mid gray modulated sinusoidally over the whole screen
        phase = 2 * np.pi * self.currentParams["frequency"] * self._segmentFrame / self.pgl.frameRate
        level = 0.5 + 0.5 * self.contrast * np.sin(phase)
        self.pgl.rect(0, 0, self.pgl.screenWidth.deg, self.pgl.screenHeight.deg, [level, level, level])

##############################################
# Temporal validation task: the flash, sinusoid and frame rate tests, played as movies
##############################################
class pglTemporalMovieTask(pglTask):
    """Plays a full screen movie in each trial, for the movie temporal validation.

    Each trial shows one movie of the design (in order): half a second of the movie's
    background gray level, the movie (played by the renderer, as a movie task does), then
    half a second of background. The movies are uniform gray, made with ffmpeg (makeMovies)
    from each entry of the design:

    - "flash": white at the entry's contrast and black, alternating every flashLength
      seconds, at the display's frame rate (background black)
    - "sinusoid": 0.5 + 0.5 * contrast * sin(2 pi frequency n / frameRate) in frame n, at the
      display's frame rate, as pglTemporalSinusoidTask draws it (background mid gray)
    - "frameRate": a staircase of gray levels (0.2, 0.4, 0.6, 0.8, then again), one step per
      movie frame, at the entry's frame rate, so each movie frame's onset can be seen and a
      dropped frame (a skipped level) told from a held one (background black)

    They are shown without color conversion (colorSpace "raw"), so with the run's linear gamma
    table the photodiode follows the gray levels. The movies are the task's stimulus database
    (a pglMovieDatabase), saved with the run with a manifest of what each one is. Used by
    pglDisplayCalibration.validateTemporalMovie, which records the screen with a photodiode.
    """

    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("Temporal Movie Task")
    # the frame rate staircase's gray levels, one per movie frame in turn
    STAIRCASE = (0.2, 0.4, 0.6, 0.8)
    # the movies' size: uniform gray, stretched over the screen
    MOVIE_PIXELS = 128

    ########################
    def __init__(self, pgl, design, movieDirectory, displayFrameRate, backgroundLength=0.5):
        super().__init__(pgl)
        from .pglImage import pglMovieDatabase
        if not design: raise ValueError("design must list at least one movie.")
        if not np.isfinite(displayFrameRate) or displayFrameRate <= 0: raise ValueError("displayFrameRate must be a positive number of frames per second.")

        # set as main task for detecting aborted runs
        self.settings.isMainTask = True

        # background, the movie (as long as it plays), background
        self.backgroundLength = float(backgroundLength)
        self.settings.seglen = [self.backgroundLength, float("inf"), self.backgroundLength]

        # the movies, and the database that shows them (saved with the run)
        self.makeMovies(movieDirectory, design, displayFrameRate)
        self.stimulusDatabase = pglMovieDatabase(str(movieDirectory))
        self.stimulusDatabase.useManifest(filenameColumn="filename", indexColumn="index", conditionColumn="part")
        self.stimulusDatabase.setTrialOrder(range(len(design)))
        self.addParameter(pglParameter("movieNum", np.arange(len(design)), randomize=False, description="The movie of the trial (its number in the design)"))
        self.settings.nTrials = len(design)
        self.movie, self._currentStimulusTrial, self.background = None, None, 0.0

    ########################
    @staticmethod
    def movieRate(entry, displayFrameRate):
        """A design entry's frame rate, as a fraction (fractions.Fraction): its own (frame rate test), else the display's.
        Rates like 29.97 become 30000/1001, as video makes them."""
        from fractions import Fraction
        rate = float(entry.get("rate") or displayFrameRate)
        for base in (24, 30, 48, 60, 120):
            if abs(rate - base * 1000 / 1001) < 0.005: return Fraction(base * 1000, 1001)
        return Fraction(rate).limit_denominator(1000)

    ########################
    @classmethod
    def movieLevels(cls, entry, displayFrameRate):
        """The gray level (normalized 0-1) of each frame of a design entry's movie, and its background level."""
        rate = float(cls.movieRate(entry, displayFrameRate))
        frames = np.arange(max(int(round(float(entry["length"]) * rate)), 1))
        if entry["part"] == "flash":
            half = max(int(round(float(entry["flashLength"]) * rate)), 1)
            return np.where((frames // half) % 2 == 0, float(entry["contrast"]), 0.0), 0.0
        if entry["part"] == "sinusoid":
            return 0.5 + 0.5 * float(entry["contrast"]) * np.sin(2 * np.pi * float(entry["frequency"]) * frames / rate), 0.5
        if entry["part"] == "frameRate":
            return np.asarray(cls.STAIRCASE)[frames % len(cls.STAIRCASE)], 0.0
        raise ValueError(f"Unknown movie validation part {entry['part']!r}: use flash, sinusoid or frameRate.")

    ########################
    @classmethod
    def makeMovies(cls, directory, design, displayFrameRate):
        """Make each design entry's movie in directory (H.264, Rec.709 tagged, video range, as movies usually are), with a
        manifest.csv saying what each one is (part, frame rate, levels, background ...). Raises RuntimeError if ffmpeg can't."""
        import csv
        import subprocess
        from pathlib import Path
        from .pglImage import pglMovieFile
        ffmpeg = pglMovieFile.toolPath("ffmpeg")
        if ffmpeg is None: raise RuntimeError("ffmpeg, which makes the validation movies, was not found. Install it (brew install ffmpeg, or conda install ffmpeg in the pgl environment).")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        size = cls.MOVIE_PIXELS
        rows = []
        for index, entry in enumerate(design):
            rate = cls.movieRate(entry, displayFrameRate)
            levels, background = cls.movieLevels(entry, displayFrameRate)
            name = entry.get("name") or f"{entry['part']}{index:02d}"
            filename = f"{index:02d}_{name}.mp4"
            # uniform gray frames in Rec.709 video range, written as Y'CbCr directly (luma 16 + 219 * level, neutral chroma), so
            # no conversion rounds them; players decode them back to the levels ((Y' - 16) / 219, decodeLevels)
            luma = np.round(16 + 219 * np.clip(levels, 0, 1)).astype(np.uint8)
            frames = np.concatenate([np.repeat(luma[:, None], size * size, axis=1), np.full((len(levels), size * size // 2), 128, dtype=np.uint8)], axis=1)
            command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-color_range", "tv", "-s", f"{size}x{size}", "-r", f"{rate.numerator}/{rate.denominator}", "-i", "-",
                       "-vf", "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                       "-c:v", "libx264", "-profile:v", "high", "-preset", "veryfast", "-crf", "1", "-movflags", "+faststart", str(directory / filename)]
            result = subprocess.run(command, input=frames.tobytes(), capture_output=True)
            if result.returncode != 0: raise RuntimeError(f"ffmpeg could not make the validation movie {filename}: {result.stderr.decode(errors='replace').strip()[:300]}")
            rows.append({"filename": filename, "index": index, "part": entry["part"], "name": name, "frameRate": float(rate), "frameRateFraction": f"{rate.numerator}/{rate.denominator}",
                         "nFrames": len(levels), "lengthSeconds": len(levels) / float(rate), "background": background, "contrast": entry.get("contrast", ""),
                         "frequency": entry.get("frequency", ""), "flashLength": entry.get("flashLength", ""), "nominalRate": entry.get("rate", "")})
        with open(directory / "manifest.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return directory

    ########################
    @staticmethod
    def decodeLevels(filename):
        """Each frame's gray level (normalized 0-1) in a uniform gray movie, as a player decodes it: from the mean luma of the
        frame's center, (Y' - 16) / 219 (Rec.709 video range). An array, one per movie frame; raises RuntimeError if ffmpeg can't."""
        import subprocess
        from .pglImage import pglMovieFile
        ffmpeg = pglMovieFile.toolPath("ffmpeg")
        if ffmpeg is None: raise RuntimeError("ffmpeg, which reads the validation movies, was not found. Install it (brew install ffmpeg, or conda install ffmpeg in the pgl environment).")
        # the center 16 x 16 pixels of each frame, as 8 bit luma (the movie's own values, not converted)
        result = subprocess.run([ffmpeg, "-v", "error", "-i", str(filename), "-vf", "crop=16:16,extractplanes=y", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True)
        if result.returncode != 0: raise RuntimeError(f"ffmpeg could not read the movie {filename}: {result.stderr.decode(errors='replace').strip()[:300]}")
        luma = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, 16 * 16).mean(axis=1)
        return np.clip((luma - 16) / 219, 0, 1)

    ########################
    def configure(self, e):
        # start tracking the movie trials (each is completed as its task trial ends, endTrial)
        self._currentStimulusTrial = None
        self.stimulusDatabase.startRun(reset=True)

    ########################
    def startSegment(self, startTime):
        super().startSegment(startTime)
        if self.state.currentSegment == 0:
            # this trial's movie: loaded during the background, so it is ready to play
            trial = self.stimulusDatabase.getTrial(self.state.currentTrial)
            if trial is not self.stimulusDatabase.nextTrial() or trial.stimulusNum != self.currentParams["movieNum"]:
                pglMessages.warning("Task trial and movie sequence are out of sync")
            self._currentStimulusTrial = trial
            self.background = float((trial.stimulus.metadata or {}).get("background", 0.0))
            self.movie = self.pgl.movie(str(trial.stimulus.filename), colorSpace="raw")
        elif self.state.currentSegment == 1:
            # over the whole screen; play returns when the movie has ended
            if self.movie is not None and self.movie.movieNum is not None:
                self.movie.play(x=0, y=0, displayWidth=self.pgl.screenWidth.deg, displayHeight=self.pgl.screenHeight.deg)
            self.jumpSegment()

    ########################
    def updateScreen(self):
        # the movie's background before and after it (the renderer draws the movie itself)
        if self.state.currentSegment != 1:
            self.pgl.rect(0, 0, self.pgl.screenWidth.deg, self.pgl.screenHeight.deg, [self.background] * 3)

    ########################
    def endTrial(self, endTime):
        super().endTrial(endTime)
        if self.movie is not None: self.movie.delete()
        self.movie = None
        if self._currentStimulusTrial is not None: self.stimulusDatabase.completeTrial(self._currentStimulusTrial.trialId)
        self._currentStimulusTrial = None
