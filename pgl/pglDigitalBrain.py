################################################################
#   filename: pglDigitalBrain
#    purpose: Code for digital brain (memory pilot, NSD-mini and Things tasks)
#         by: JLG
#       date: Aug 23, 2026
################################################################

# import
from .pglSettings import pglTraitSettings
from traitlets import Unicode, Int, Float, List, Tuple
from .pglExperiment import pglTask
from .pglKeyboardMouse import pglKeyBuffer
from .pglImage import pglMovieDatabase, pglImageDatabase, pglImageFileNSDMini
from .pglParameter import pglParameter, pglParameterBatch
from .pglMessages import pglMessages
from .pglTasks import pglMessageAckTask, pglEyeTrackingCalibrationTask
from pathlib import Path
import numpy as np

###########################################
# choose settings for block
###########################################
class pglChooseBlock(pglTraitSettings):
    subjectID = Unicode(default_value="s000", help="Subject ID")
    descriptionLength = Int(12, help="description length in seconds", min=0)
    displayWidth = Int(50, help="Size of movie width in deg", min=0)
    moviePath = Unicode("/Users/justin/Desktop/digitalbrain/digital", help="Folder holding each block's folder of movies (1<subject><day><block>)")

    def __init__(self, subjectMax=5, dayMax=2, blockMax=5, **kwargs):
        super().__init__(**kwargs)

        self.add_traits(
            subjectNum=Int(
                min=0,
                max=subjectMax,
                default_value=0,
                help="Subject number for memory pilot"
            ),
            dayNum=Int(
                min=0,
                max=dayMax,
                default_value=0,
                help="Day of experiment"
            ),
            blockNum=Int(
                min=0,
                max=blockMax,
                default_value=0,
                help="Which block"
            ),
        )

def pglDigitalBrainConfigure(e, currentRun):
    if currentRun is None:
        pglMessages.warning("Must set current run parameters for each block before initializing experiment")

    # get pgl
    pgl = e.pgl

    # other settings
    descriptionLength = currentRun.descriptionLength
    displayWidth = currentRun.displayWidth

    # First run a calibration
    messageAckTask = pglMessageAckTask(pgl, "Press space to start eye calibration")
    messageAckTask.settings.phaseNum=0
    e.addTask(messageAckTask)
    calibrationTask = pglEyeTrackingCalibrationTask(pgl)
    calibrationTask.settings.phaseNum=1
    e.addTask(calibrationTask)

    # description task
    descriptionTask = pglDigitalBrainMemoryTask(pgl, subjectNum=currentRun.subjectNum, dayNum=currentRun.dayNum, blockNum=currentRun.blockNum, descriptionLength=descriptionLength, displayWidth=displayWidth, moviePath=getattr(currentRun, "moviePath", "/Users/justin/Desktop/digitalbrain/digital"))
    descriptionTask.settings.phaseNum = 2
    e.addTask(descriptionTask)

    # calibration
    messageAckTask = pglMessageAckTask(pgl, "Press any response key to start eye calibration")
    messageAckTask.settings.phaseNum = 3
    e.addTask(messageAckTask)
    calibrationTask = pglEyeTrackingCalibrationTask(pgl)
    calibrationTask.settings.phaseNum = 4
    e.addTask(calibrationTask)

    return e

###########################################
# Memory task
###########################################
class pglDigitalBrainMemoryTask(pglTask):
    
    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("Memory description task")

    ########################
    def __init__(self, pgl, subjectNum, dayNum, blockNum, descriptionLength=12, displayWidth=30, moviePath='/Users/justin/Desktop/digitalbrain/digital', nTrials=None):
        '''
        Args:
            subjectNum (int): the subject's number in the movie blocks (the block folder is 1<subject><day><block>)
            dayNum (int): the day's number in the movie blocks
            blockNum (int): the block's number in the movie blocks
            descriptionLength (int): seconds to type a description of each movie
            displayWidth (int): width of the movie on the display (degrees)
            moviePath (str): the folder holding each block's folder of movies (1<subject><day><block>, with one CSV manifest giving each movie's trial_index and condition)
            nTrials (value): how many trials to run: the block's first nTrials movies, in its manifest's order. None: every movie of the block

        The movies are the task's stimulus database (task.stimulusDatabase, a pglMovieDatabase), one trial per
        movie in the manifest's order, so the movies each run shows are saved with it, for analyses and the
        database viewer (run.getMovieShowings(), run.getMovieFile()).
        '''
        super().__init__(pgl)
        
        # initialize the key buffer
        self.keyBuffer = pglKeyBuffer(maxLineLength=40)
        
        # set seglens
        self.settings.seglen = [0.5, float('inf'), descriptionLength, 0.5]

        # fixed parameters, these will automatically be saved in the settings file
        self.settings.fixedParameters = {
            #'moviePath':'/Users/Shared/digital-assets/stimulus/digital/0008',
            #'moviePath':'/Users/justin/Desktop/testvideos',
            #'moviePath':'/Users/Shared/digital',
            'moviePath': str(moviePath),
            'displayWidth': displayWidth,
            'subjectNum': subjectNum,
            'dayNum': dayNum,
            'blockNum': blockNum,
        }        
        p = self.settings.fixedParameters

        # response mappings for proper display
        self.data.responseMapping = {
            # Correct
            0: ("high confidence new", "#0072B2"),  # dark blue
            1: ("low confidence new",  "#8FC4E8"),  # light blue
            2: ("low confidence old",  "#F6BE73"),  # light orange
            3: ("high confidence old", "#D55E00"),  # dark orange-red
            4: ("remembered",          "#7B3294"),  # purple

            # Incorrect: same response category, muted / grayish version
            5: ("incorrect: high confidence new", "#6F8794"),
            6: ("incorrect: low confidence new",  "#B7C4CC"),
            7: ("incorrect: low confidence old",  "#C9B69C"),
            8: ("incorrect: high confidence old", "#9A7768"),
            9: ("incorrect: remembered",          "#8F7C96"),
        }
        
        # create the blockPath
        self.state.blockPath = Path(p['moviePath']) / f"1{subjectNum}{dayNum}{blockNum}"

        # load movie database: the task's stimulus database, so the movies shown are saved with the run
        self.stimulusDatabase = pglMovieDatabase(self.state.blockPath)
        self.stimulusDatabase.useManifest(filenameColumn="filename", indexColumn="trial_index", conditionColumn="condition")
        self.mdb = self.stimulusDatabase
        # one trial per movie, in the manifest's order (movieNum below follows it): the first nTrials, or all of them
        if nTrials is not None and not 1 <= int(nTrials) <= self.mdb.nStimuli:
            raise ValueError(f"nTrials must be from 1 to the {self.mdb.nStimuli} movies of block {self.state.blockPath.name}, or None for all of them.")
        nTrials = self.mdb.nStimuli if nTrials is None else int(nTrials)
        self.stimulusDatabase.setTrialOrder(range(nTrials))
        
        # get number of trials to run for 
        self.settings.nTrials = nTrials
        
        # add parameters
        self.addParameter(pglParameter('movieNum',np.arange(nTrials),randomize=False))
        self.addParameter(pglParameter('description',["description"]))
        
        # print
        print("=!"*40)
        print(f"{self.state.blockPath.name} subject={p['subjectNum']} day={p['dayNum']} block={p['blockNum']}")
        print("=!"*40)
        
        # print out the trials
        for iStimulus in range(nTrials):
            m = self.mdb.stimuli[iStimulus]
            print(f"{iStimulus}: filename: {m.filename} condition: {m.condition}")
                    
                    
    ########################
    def configure(self, e):
        '''
        Start tracking the movie trials (each is completed as its task trial ends, endTrial).
        '''
        self._currentStimulusTrial = None
        self.stimulusDatabase.startRun(reset=True)

    ########################
    def startSegment(self, startTime):
        '''
        Start a segment.
        '''
        super().startSegment(startTime)
        
        if self.state.currentSegment == 0:
            self.e.flush = True
            # do not eat keys
            self.e.setEatAllKeys(False)
            # this trial's movie (the stimulus database's trial, which movieNum follows)
            trial = self.stimulusDatabase.getTrial(self.state.currentTrial)
            if trial is not self.stimulusDatabase.nextTrial() or trial.stimulusNum != self.currentParams['movieNum']:
                pglMessages.warning("Task trial and movie sequence are out of sync")
            self._currentStimulusTrial = trial
            # load the movie
            moviePath = trial.stimulus.filename
            condition = trial.stimulus.condition
            self.m = self.pgl.movie(filename=str(moviePath),displayWidth=self.settings.fixedParameters['displayWidth'])
            pglMessages.message(f"{self.state.currentTrial}: {self.m} moviePath: {moviePath} condition: {condition}")
        
        elif self.state.currentSegment == 1:
            self.state.gotResponse = False
            # play the movie
            self.m.play(displayWidth=self.settings.fixedParameters['displayWidth'])
            self.jumpSegment()

        elif self.state.currentSegment == 2:
            # description segment
            self.e.setEatAllKeys(True)
            self.keyBuffer.clear()
            self.state.keyBufferDirty=False
            self.state.elapsedTime = -1
            self.e.flush = False

        elif self.state.currentSegment == 3:
            self.e.flush = True
            self.e.setEatAllKeys(False)
            # save the description
            self.currentParams['description'] = self.keyBuffer.getText()
    ########################
    def updateScreen(self):
        if self.state.currentSegment == 0:
            pass
        elif self.state.currentSegment == 2:
            # calcluate elapsed time
            elapsedTime = round(self.settings.seglen[self.state.currentSegment]-(self.pgl.getSecs()-self.state.segmentStartTime),0)
            
            # decide if we need to draw (only if elapsed time has changed or keyBufferDirty)
            if elapsedTime != self.state.elapsedTime or self.state.keyBufferDirty:
                # update elapsed time
                self.state.elapsedTime = elapsedTime
                # draw text
                self.pgl.text(f"Describe: {elapsedTime:0.1f}", line="center")
            
                # draw the subject text
                text = self.keyBuffer.getWrappedText()
                for line in text.split('\n'):
                    self.pgl.text(line)
                self.state.keyBufferDirty = False
                
                # flush screen
                self.e.pgl.flush()
    
    ########################
    def handleEvents(self, events):
        for event in events:
            if event.eventType == 'keydown':
                self.keyBuffer.processEvent(event)
                self.state.keyBufferDirty = True

    ########################
    # handleSubjectResponse
    ########################    
    def handleSubjectResponse(self, response, updateTime):
        '''
        Handle the subject response. Returns the value 0-4 if correct see responseMapping above for explanation
        For incorrect answers returns 5-9
        '''
        
        # already received a response
        if self.state.gotResponse: return None
        # mark that we got a response
        self.state.gotResponse = True
        
        condition = self.mdb.stimuli[self.currentParams['movieNum']].condition
        if condition.lower().startswith("new"):
            # if not a new response then make it incorrect
            if response not in {0,1}: response += 5
        else:
            # if a new response then make it incorrect
            if response in {0,1}: response += 5
               
        # check if response is correct 
        return response
    
    ########################
    # endTrial
    ########################
    def endTrial(self, endTime):
        '''
        Record the movie trial completed only after all segments of this trial finish.
        '''
        super().endTrial(endTime)
        trial = getattr(self, "_currentStimulusTrial", None)
        if trial is None: return
        self.stimulusDatabase.completeTrial(trial.trialId)
        self._currentStimulusTrial = None

    ########################
    # end
    ########################    
    def end(self, **kwargs):
        '''
        end of task
        '''
        super().end(**kwargs)
        # make sure flush is set back to normal
        self.e.flush = True
        # do not eat keys
        self.e.setEatAllKeys(False)

###########################################
###########################################
# NSD-mini task
###########################################
###########################################
class pglNSDMiniTask(pglTask):
    '''
    NSD-mini image task: each trial shows an image (or a blank) and then waits
    for a volume trigger. Images follow the experiment design's masterordering;
    experimentFilePath (required) is the folder holding the experiment's files.
    stimuliFile and expdesignFile name the stimulus HDF5 and experiment design
    files within it; an absolute path is used as is.
    runNum=None continues from the last saved run.

    Its parameters are traits (taskParameter=True, see pglTask.getParameterTraits),
    so Task parameters shows them with a folder chooser for experimentFilePath.
    '''

    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("NSD-mini")

    # parameters: set when the task is created (pglNSDMiniTask(pgl, experimentFilePath, tr=1.6)), or in Task parameters
    experimentFilePath = Unicode("", taskParameter=True, required=True, isPath=True, pathType="directory", help="The folder holding the experiment's files (its stimuli and experiment design)")
    stimuliFile = Unicode("nsdmini_stimuli.hdf5", taskParameter=True, help="The stimulus HDF5 file, in the experiment folder (an absolute path is used as is)")
    expdesignFile = Unicode("nsdmini_expdesign.mat", taskParameter=True, help="The experiment design (.mat) file, in the experiment folder (an absolute path is used as is)")
    runNum = Int(None, allow_none=True, taskParameter=True, help="The run to show (from 0): None continues from the last saved run")
    tr = Float(1.5, taskParameter=True, help="Time between volumes (seconds)")

    # each run's trials (blanks at the start, the images, blanks among them, blanks at the end), and each trial's segments: the image
    # (2 s), then a blank until the next volume after 0.8 s. estimateDuration works the run's length out from them
    START_BLANK_TRIALS, N_IMAGES_PER_RUN, N_BLANKS_PER_RUN, END_BLANK_TRIALS = 5, 103, 6, 6
    SEGLEN, WAIT_UNTIL_VOLUME_TRIGGER = (2, 0.8), (False, True)

    ########################
    # estimated length
    ########################
    @classmethod
    def estimateDuration(cls, **taskParameters):
        """How long a run takes (seconds): its trials, each ending at the volume after its image and blank (tr apart). Worked out from
        tr, without loading the experiment's files. None for a tr that is not a positive number."""
        tr = taskParameters.get("tr", cls.getParameterTraits()["tr"].default_value)
        try: tr = float(tr)
        except (TypeError, ValueError): return None
        if not tr > 0: return None
        nTrials = cls.START_BLANK_TRIALS + cls.N_IMAGES_PER_RUN + cls.N_BLANKS_PER_RUN + cls.END_BLANK_TRIALS
        return cls._durationOfTrials(nTrials, cls.SEGLEN, cls.WAIT_UNTIL_VOLUME_TRIGGER, tr)

    ########################
    # init
    ########################
    def __init__(self, pgl, experimentFilePath=None, **taskParameters):
        # experimentFilePath may also be given by position
        if experimentFilePath is not None: taskParameters["experimentFilePath"] = experimentFilePath
        super().__init__(pgl, **taskParameters)

        # is main task for analysis code
        self.settings.isMainTask = True
        self.settings.trialPrintNewline = False

        # fixed parameters, these will automatically be saved in the settings file
        self.settings.config.imageWidth = 7.4
        self.settings.config.imageCenterX = 0
        self.settings.config.imageCenterY = 2.5
        # locate the stimulus and experiment design files in the experiment folder
        experimentFolder = Path(self.experimentFilePath).expanduser()
        self.settings.config.experimentFilePath = str(experimentFolder)
        self.settings.config.stimuliFilePath = str(experimentFolder / Path(self.stimuliFile).expanduser())
        self.settings.config.expdesignFilePath = str(experimentFolder / Path(self.expdesignFile).expanduser())
        for label, filePath in (("stimuli", self.settings.config.stimuliFilePath), ("experiment design", self.settings.config.expdesignFilePath)):
            if not Path(filePath).is_file(): raise FileNotFoundError(f"NSD-mini {label} file not found: {filePath}")
        self.settings.config.tr = self.tr
        # the fixation (type, size, line width, alpha) is the one set in the
        # experiment's settings, drawn at the image's center (configure)

        # trial counts
        self.settings.config.startBlankTrials = self.START_BLANK_TRIALS
        self.settings.config.nImagesPerRun = self.N_IMAGES_PER_RUN
        self.settings.config.nBlanksPerRun = self.N_BLANKS_PER_RUN
        self.settings.config.endBlankTrials = self.END_BLANK_TRIALS

        self.settings.config.minContinuousBlockLen = 12
        self.settings.config.maxContinuousBlockLen = 19

        # Use the precomputed blank/stimulus pattern by default.
        self.settings.config.useStimpattern = True
        self.settings.config.printTrialOrders = False

        # segment 0 is image display, segment 1 is blank
        self.settings.seglen = list(self.SEGLEN)
        self.settings.waitUntilVolumeTrigger = list(self.WAIT_UNTIL_VOLUME_TRIGGER)
        #self.settings.seglen = [0.2, 0.1]
        #self.settings.waitUntilVolumeTrigger = [True, True]

        # scipy is only needed to read the experiment design
        import scipy.io as sio

        # initialize the image database
        self.stimulusDatabase = pglImageDatabase(
            dataPath=self.settings.config.stimuliFilePath,
            stimulusFileClass=pglImageFileNSDMini
        )

        # get the stimulus ordering (use 0 based indexing)
        expdesign = sio.loadmat(self.settings.config.expdesignFilePath, simplify_cells=True)
        self.settings.config.masterOrdering = expdesign['masterordering']-1

        # Validate the precomputed pattern when opening the experiment design.
        if 'stimpattern' not in expdesign:
            raise ValueError("Experiment design is missing stimpattern")

        stimpattern = np.asarray(expdesign['stimpattern'])
        if stimpattern.shape != (10, 120):
            raise ValueError(f"stimpattern must have shape (10, 120); got {stimpattern.shape}")
        if not np.all(np.isin(stimpattern, [0, 1])):
            raise ValueError("stimpattern must contain only 0 (blank) and 1 (stimulus)")

        expectedBlanks = (
            self.settings.config.startBlankTrials
            + self.settings.config.nBlanksPerRun
            + self.settings.config.endBlankTrials
        )
        stimulusCounts = np.count_nonzero(stimpattern == 1, axis=1)
        blankCounts = np.count_nonzero(stimpattern == 0, axis=1)
        invalidRows = np.flatnonzero(
            (stimulusCounts != self.settings.config.nImagesPerRun)
            | (blankCounts != expectedBlanks)
        )
        if invalidRows.size:
            raise ValueError(
                f"Each stimpattern row must contain {self.settings.config.nImagesPerRun} "
                f"stimuli and {expectedBlanks} blanks; invalid zero-based rows: {invalidRows.tolist()}"
            )

        self.settings.config.stimpattern = stimpattern.astype(int)

        # set the runNum, if this is None, it will automatically set it based on the last run
        self.settings.config.runNum = self.runNum
        # add parameter for image number
        #imageNumParameter = pglParameterBatch('imageNum',np.arange(p['nImages']),batchSize=p['nImagesPerTrial'], catchTrialEvery=p['catchTrialEvery'], catchBatchEvery=p['catchBatchEvery'])
        #self.addParameter(imageNumParameter)

    ########################
    # configure
    ########################
    def configure(self, e):
        import math

        # Keep textures on the task, not in serialized settings/state/data.
        self._images = {}
        self._currentStimulusTrial = None
        self._currentImage = None

        # Initialize fixation and response state. The fixation follows the
        # experiment's settings, centered on the image
        self.fixation = self.pgl.fixation(settings=e.settings, x=self.settings.config.imageCenterX, y=self.settings.config.imageCenterY)
        self.state.fixColor = [1, 1, 1]
        self.state.gotResponse = False

        # get the last run
        if self.settings.config.runNum is None:
            lastRun = e.getLastRun(task=self)
            if lastRun is not None:
                self.settings.config.runNum = lastRun.settings.config.runNum+1
            else:
                self.settings.config.runNum = 0
        #pglMessages.print(f"runNum: {self.settings.config.runNum}", messageType="experiment", emphasize=2)
        self.status(f"runNum: {self.settings.config.runNum}", messageType="experiment", emphasize=True)
            
        # get the image ordering for this run
        trialOrder = self.makeTrialOrder(startImage = self.settings.config.nImagesPerRun*self.settings.config.runNum, seed=42+self.settings.config.runNum, printTrialOrders=False)
        self.stimulusDatabase.setTrialOrder(trialOrder)

        # compute number of trials
        self.settings.nTrials = len(trialOrder)
        
        # print trial info
        print(trialOrder)
        print(f"nTrials={self.settings.nTrials:.0f} nVols={self.settings.nTrials*2+1:.0f} runLen={self.settings.nTrials * math.ceil(sum(self.settings.seglen) / self.settings.config.tr) * self.settings.config.tr}s")
        print("~="*50)


        # preload images
        # Create one texture per unique image used in this run; skip blanks.
        for trialNum in range(self.stimulusDatabase.nTrials):
            trial = self.stimulusDatabase.getTrial(trialNum)
            if trial.isBlank or trial.stimulusNum in self._images: continue

            # Accessing trial.img loads and caches its PIL image.
            self._images[trial.stimulusNum] = self.pgl.imageCreate(np.array(trial.img))

        self.stimulusDatabase.startRun()

    ########################
    # startSegment
    ########################
    def startSegment(self, startTime):
        '''
        Start a segment
        '''
        super().startSegment(startTime)
        if self.state.currentSegment != 0: return

        # Get the stimulus trial corresponding to this task trial.
        trial = self.stimulusDatabase.getTrial(self.state.currentTrial)
        if trial is not self.stimulusDatabase.nextTrial():
            pglMessages.warning("Task trial and stimulus sequence are out of sync")

        if trial.isBlank:
            pglMessages.print("Blank trial", messageType="experiment")
        else:
            pglMessages.print(f"Stimulus trial {trial.stimulusNum}", messageType="experiment")
            
        self._currentStimulusTrial = trial
        self._currentImage = None if trial.isBlank else self._images[trial.stimulusNum]

        # Reset response and fixation state for this presentation.
        self.state.gotResponse = False
        self.state.fixColor = [1, 1, 1]

    ########################
    # endTrial
    ########################
    def endTrial(self, endTime):
        '''
        Record completion only after all segments of this trial finish.
        '''
        super().endTrial(endTime)
        trial = self._currentStimulusTrial
        if trial is None: return

        self.stimulusDatabase.completeTrial(trial.trialId)

        self._currentStimulusTrial = None
        self._currentImage = None

    ########################
    # updateScreen
    ########################
    def updateScreen(self):
        '''
        update the screen
        '''
        # Clear the previous image, including during blanks and segment 1.
        # This task owns background clearing; coordinate this if other tasks draw too.
        self.pgl.clearScreen(0.5)

        if self.state.currentSegment == 0 and self._currentImage is not None:
            self._currentImage.display(x=self.settings.config.imageCenterX, y=self.settings.config.imageCenterY, width=self.settings.config.imageWidth)

        # draw fixation cross (its opacity is the settings' fixation alpha)
        self.fixation.setColor(self.state.fixColor)
        self.fixation.display()

    ########################
    # handleSubjectResponse
    ########################
    def handleSubjectResponse(self, response, updateTime):
        '''
        Handle the subject response. Response will come in as an integer
        value of what button was pressed. The order of buttons is set
        in pgl.settings() in the field "responseKeys"
        '''
        # already received a response
        if self.state.gotResponse: return None
        if self._currentStimulusTrial is None: return None

        # mark that we got a response
        self.state.gotResponse = True

        # Count earlier image trials, excluding inserted blanks, to locate this
        # presentation in the master sequence. Do not include the current image.
        trial = self._currentStimulusTrial
        correct = False
        if not trial.isBlank:
            precedingImages = sum(
                not previousTrial.isBlank
                for previousTrial in self.stimulusDatabase.trials[:trial.trialNum]
            )
            masterIndex = self.settings.config.startImage + precedingImages
            earlierImages = np.asarray(self.settings.config.masterOrdering)[:masterIndex]
            correct = bool(np.any(earlierImages == trial.stimulusNum))

        # A button press is correct for a repeated image, incorrect otherwise.
        self.state.fixColor = [0,1,0] if correct else [1,0,0]

        # return response type
        return correct
    
    ########################
    # makeTrialOrder
    ########################
    def makeTrialOrder(self, startImage=0, seed=None, useStimpattern=None, printTrialOrders=None):
        '''
        Build a trial order using images from masterOrdering and -1 for blanks.

        By default, use the appropriate row of the precomputed stimpattern.
        Set useStimpattern=False to use the original randomized block method.
        Set printTrialOrders=True to generate and print both methods, returning
        only the selected method.

        None flags use their corresponding settings.config values.
        '''
        if useStimpattern is None: useStimpattern = self.settings.config.useStimpattern
        if printTrialOrders is None: printTrialOrders = self.settings.config.printTrialOrders

        if startImage < 0 or startImage + self.settings.config.nImagesPerRun > len(self.settings.config.masterOrdering):
            pglMessages.warning("Not enough images in masterOrdering for the requested slice")
            return None

        # get image numbers from masterOrdering
        selectedImages = np.asarray(self.settings.config.masterOrdering)[startImage:startImage + self.settings.config.nImagesPerRun]

        # Generate only the selected method unless both are requested for printing.
        loadedOrder = None
        computedOrder = None
        if useStimpattern or printTrialOrders:
            loadedOrder = self._loadTrialOrder(selectedImages, startImage)
        if not useStimpattern or printTrialOrders:
            computedOrder = self._computeTrialOrder(selectedImages, seed=seed)

        if printTrialOrders:
            loadedText = "unavailable" if loadedOrder is None else np.array2string(loadedOrder, threshold=loadedOrder.size)
            computedText = "unavailable" if computedOrder is None else np.array2string(computedOrder, threshold=computedOrder.size)
            print(f"Precomputed trial order (startImage={startImage}):\n{loadedText}")
            print(f"Computed trial order (startImage={startImage}, seed={seed}):\n{computedText}")

        trialOrdering = loadedOrder if useStimpattern else computedOrder
        if trialOrdering is None: return None

        self.settings.config.startImage = startImage

        return trialOrdering

    ########################
    # _loadTrialOrder
    ########################
    def _loadTrialOrder(self, selectedImages, startImage):
        '''
        Fill the selected stimpattern row with image numbers in master order.
        Zero entries become -1; one entries receive successive image numbers.
        '''
        nImagesPerRun = self.settings.config.nImagesPerRun
        if startImage % nImagesPerRun != 0:
            pglMessages.warning("Precomputed trial ordering requires startImage to be a multiple of nImagesPerRun")
            return None

        # configure() uses startImage = nImagesPerRun * runNum.
        runNum = startImage // nImagesPerRun
        if not 0 <= runNum < self.settings.config.stimpattern.shape[0]:
            pglMessages.warning(f"No stimpattern row for zero-based runNum {runNum}")
            return None

        stimulusMask = self.settings.config.stimpattern[runNum] == 1
        if np.count_nonzero(stimulusMask) != len(selectedImages):
            pglMessages.warning("stimpattern stimulus count does not match the requested image count")
            return None

        trialOrdering = np.full(stimulusMask.size, -1, dtype=int)
        trialOrdering[stimulusMask] = selectedImages

        return trialOrdering

    ########################
    # _computeTrialOrder
    ########################
    def _computeTrialOrder(self, selectedImages, seed=None):
        '''
        Original randomized block method.

        Each run consists of 15-s blank + (103 stimulus trials + 6 blank trials) * 3-s + 18-s blank = 360 s.
        103*10 = 1030 stimulus trials.
        Each run has 120 trials (but only 103 are stimulus trials).
        1030 stimulus trials corresponds to the 515 images being shown 2 times.
        For the central 103 stimulus trials, blank trials are placed in between these trials such that the minimum continuous duration
        of stimulus trials is 36 s (12 trials) and the maximum continuous duration of stimulus trials is 57 s (19 trials).
        '''
        rng = np.random.default_rng(seed)
        nBlocks = self.settings.config.nBlanksPerRun + 1

        # Check that the requested images fit within the block-length limits.
        if not nBlocks * self.settings.config.minContinuousBlockLen <= self.settings.config.nImagesPerRun <= nBlocks * self.settings.config.maxContinuousBlockLen:
            pglMessages.warning(f"{self.settings.config.nImagesPerRun} images cannot fit into {nBlocks} blocks of {self.settings.config.minContinuousBlockLen}–{self.settings.config.maxContinuousBlockLen} images")
            return None

        # Start every block at its minimum, then randomly distribute remaining images.
        blockLengths = np.full(nBlocks, self.settings.config.minContinuousBlockLen, dtype=int)
        for _ in range(self.settings.config.nImagesPerRun - blockLengths.sum()):
            blockLengths[rng.choice(np.flatnonzero(blockLengths < self.settings.config.maxContinuousBlockLen))] += 1

        # Split at block boundaries, inserting one blank between blocks.
        blocks = np.split(selectedImages, np.cumsum(blockLengths)[:-1])
        trialOrdering = [-1] * self.settings.config.startBlankTrials
        for blockNum, block in enumerate(blocks):
            if blockNum > 0: trialOrdering.append(-1)
            trialOrdering.extend(block.tolist())

        # Append the ending blank trials.
        trialOrdering.extend([-1] * self.settings.config.endBlankTrials)

        return np.asarray(trialOrdering, dtype=int)

###########################################
# Things task: streams of Things images with repeated (catch) images to detect
###########################################
class pglThingsTask(pglTask):
    # human readable name (shown in pgl.launcher(); its camelCase form names saved data)
    taskName = Unicode("Things")
    
    ########################
    def __init__(self, pgl, imagesDirectory="/Users/justin/proj/things/things_200_img_12reps", catchImagesDirectory="/Users/justin/proj/things/things_200_catch_img_12reps"):
        super().__init__(pgl)
        
        # set task parameters, these will automatically be saved in the settings file
        self.settings.nTrials = 23
        
        # fixed parameters, these will automatically be saved in the settings file
        self.settings.fixedParameters = {
            #'imagesDirectory': "ssh://justin@lagavulin/Users/justin/Desktop/NSD_shared1000",
            #'manifestColumnNames': {'filenameColumn':"filename",'indexColumn':"index",'captionColumn':"caption_1"},
            #'imagesDirectory': "ssh://justin@lagavulin/Users/justin/Desktop/things_200_img_12reps",
            'imagesDirectory': imagesDirectory,
            'manifestColumnNames': {'filenameColumn':"image_filename",'indexColumn':"test_image_nr",'captionColumn':"concept"},
            'nImages': 200,
            #'catchImagesDirectory': "ssh://justin@lagavulin/Users/justin/Desktop/things_200_catch_img_12reps",
            'catchImagesDirectory': catchImagesDirectory,
            'catchManifestColumnNames': {'filenameColumn':"image_filename",'indexColumn':"catch_nr",'captionColumn':"original_filename"},
            'nCatchImages': 200,
            'imageSize': 18,
            'nImagesPerTrial': 10,
            'catchTrialEvery': 12,
            'catchBatchEvery': 23,
            'numConditionBits': 10,
            'catchConditionNum': 254,
            'catchBatchConditionNum': 255,
        }        
        p = self.settings.fixedParameters
        
        # setup digitalIO
        from .pglLabJack import pglLabJack
        self.digIO = pglLabJack()
        #from pgl import pglDataPixx
        #self.dataPixx = pglDataPixx()

        if self.digIO.isActive:
            try:
                # initialize digital ports
                for channel in range(8):
                    self.digIO.setupDigitalOutput(channel=channel, group="FI0", pulseLen=3)
                self.digIO.setupDigitalOutputWord(channels=[0,1,2,3,4,5,6,7])
                #self.digIO.setupConditions(numBits=p['numConditionBits'])
                # keep a pointer for digIO (so in principle the code can work with a differnt digIO device)
                #self.digIO = self.dataPixx
                # add to pgl, so that pgl.poll() will return button press events
                #self.pgl.devicesAdd(self.digIO)
            except Exception as e:
                pglMessages.warning(f"Error setting up dataPixx: {e}")    
                #self.digIO = None
                self.dataPixx = None        
        else:
            pglMessages.warning("DataPixx not active, digitalIO and button presses will not function")
            #self.digIO = None
            self.dataPixx = None
        

        # set seglens, 
        # 1st segment is image display
        # 2nd segment is blank
        self.settings.seglen = [0.5, 0.5] * p['nImagesPerTrial']

        # the fixation, made once the experiment's settings are known (configure)
        self.fixation = None
        self.state._currentImage = None
        self.state.fixColor = 1

        # initialize image database using parameters set from fixedParameters
        self.state._imdb = pglImageDatabase(p['imagesDirectory'])
        if self.state._imdb.nStimuli==0:
            pglMessages.warning(f"No images found in {p['imagesDirectory']}")
            return
        # load manifest
        self.state._imdb.useManifest(
            filenameColumn=p['manifestColumnNames']['filenameColumn'],
            indexColumn=p['manifestColumnNames']['indexColumn'],
            captionColumn=p['manifestColumnNames']['captionColumn'],            
        )
        
        # initialize catch image database using parameters set from fixedParameters
        self.state._imdbCatch = pglImageDatabase(p['catchImagesDirectory'])
        if self.state._imdbCatch.nStimuli==0:
            pglMessages.warning(f"No images found in {p['catchImagesDirectory']}")
            return
        # load manifest
        self.state._imdbCatch.useManifest(
            filenameColumn=p['catchManifestColumnNames']['filenameColumn'],
            indexColumn=p['catchManifestColumnNames']['indexColumn'],
            captionColumn=p['catchManifestColumnNames']['captionColumn'],
        )
        
        # preload images
        for iImage in range(p['nImages']):
            self.state._imdb.preload(iImage)
        for iImage in range(p['nCatchImages']):
            self.state._imdbCatch.preload(iImage)
            
        # add parameter for image number
        imageNumParameter = pglParameterBatch('imageNum',np.arange(p['nImages']),batchSize=p['nImagesPerTrial'], catchTrialEvery=p['catchTrialEvery'], catchBatchEvery=p['catchBatchEvery'])
        self.addParameter(imageNumParameter)
        
        # create a self-tracked parameter of the catch images
        self.state.catchNumParameter = pglParameter('catchNum',np.arange(p['nCatchImages']))
        
        # set current values
        self.state.currentImage = None
        self.state._currentImage = None
        self.state.isCatch= False
        self.state.wasCatch = False
        self.state.gotResponse = False
        self.state.fixColor = 1
        self.state.catchConditionNum = p['catchConditionNum']
        self.state.catchBatchConditionNum = p['catchBatchConditionNum']

        imageNumParameter.print()

    ########################
    # configure
    ########################
    def configure(self, e):
        '''
        Make the fixation from the experiment's settings (its Fixation fields).
        '''
        super().configure(e)
        self.fixation = self.pgl.fixation(settings=e.settings)

    ########################
    # startSegment
    ########################
    def startSegment(self, startTime):
        '''
        Start a segment
        '''
        super().startSegment(startTime)
    
        # load the image
        if self.state.currentSegment % 2 == 0: 
            # remember if the last segment was a catch
            self.state.wasCatch = self.state.isCatch
            self.state.gotResponse = False
            # set fixation color
            self.state.fixColor = 1
            # get the current image number
            imageNums = self.currentParams['imageNum']
            if imageNums:
                # load an image
                imageNum = imageNums[int(self.state.currentSegment/2)]
                if imageNum:
                    # get the image data
                    img = self.state._imdb.get(imageNum)
                    self.state.isCatch = False
                else:
                    # get a catch image
                    catchNum = self.state.catchNumParameter.get()['catchNum']
                    img = self.state._imdbCatch.get(catchNum)    
                    self.state.isCatch = True
                    imageNums[int(self.state.currentSegment/2)] = -catchNum
                    print(f"CATCH: {self.state.currentSegment}")
                img.convert("RGB")
                print(f"img: {img}")
                # turn into a pglImage
                self.state._currentImage = self.pgl.imageCreate(np.array(img))
                # send digital pulse
                if self.digIO is not None: 
                    #self.dataPixx.writeCondition(imageNum)
                    if self.state.isCatch:
                        #self.dataPixx.writeCondition(self.state.catchConditionNum)
                        self.digIO.digitalOutputWord(self.state.catchConditionNum)
                    else:
                        #self.dataPixx.writeCondition(int(imageNum)+1)
                        self.digIO.digitalOutputWord(int(imageNum)+1)
            else:
                # catch batch
                self.state._currentImage = None                 
                #self.dataPixx.writeCondition(self.state.catchBatchConditionNum)
                if self.digIO is not None: self.digIO.digitalOutputWord(self.state.catchBatchConditionNum)

    ########################
    # handleSubjectResponse
    ########################    
    def handleSubjectResponse(self, response, updateTime):
        '''
        Handle the subject response. Response will come in as an integer
        value of what button was pressed. The order of buttons is set
        in pgl.settings() in the field "responseKeys"
        '''
        # already received a response
        if self.state.gotResponse: return None
        # mark that we got a response
        self.state.gotResponse = True
        
        # if this was a catchTrial or the last one was, then it is correct
        if self.state.isCatch or self.state.wasCatch:
            correct = True 
            self.state.fixColor = [0,1,0]
        else:
            correct = False
            self.state.fixColor = [1,0,0]
            
        # return response type
        return correct

    ########################
    # updateScreen
    ########################
    def updateScreen(self):
        '''
        update the screen
        '''
        if self.state.currentSegment % 2 == 0: 
            if self.state._currentImage:
                self.state._currentImage.display(height=self.settings.fixedParameters['imageSize'])
        
        # draw the fixation (made here if configure did not run)
        if self.fixation is None: self.fixation = self.pgl.fixation(settings=self.e.settings if self.e is not None else None)
        self.fixation.setColor(self.state.fixColor)
        self.fixation.display()
