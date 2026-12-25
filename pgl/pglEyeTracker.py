################################################################
#   filename: pglEyeTracker.py
#    purpose: Eye tracker class for PGL
#         by: JLG
#       date: August 1, 2025
################################################################

###########
# Import
##########
from .pglDevice import pglDevice
from .pglData import pglTimeSeries, pglEventsData
from .pglEvent import pglEvent
from dataclasses import dataclass, field
from .pglMessages import pglMessages
import numpy as np
from traitlets import Float, Enum, Unicode, Int
from .pglSettings import pglTraitSettings
from .pglTimestamp import pglTimestamp
from datetime import datetime
import json
import os
import threading
import time

################################
# setting
################################
class pglEyeTrackerSettings(pglTraitSettings):
    nCalibrationPoints = Enum(values=[5,9,13,17],default_value=17,help='Number of points for calibration')
    nRepeats = Int(1,help='Number of repeats to run for all calibration values')
    calibrationUnits = Enum(values=['percent', 'deg'], default_value='percent', help='Units of calibrationWidth and calibrationHeight: percent of the screen width and height, or degrees of visual angle')
    calibrationWidth = Float(80, min=0.0, help='Width of the region to calibrate (in calibrationUnits): the outer targets are at plus and minus half of it')
    calibrationHeight = Float(80, min=0.0, help='Height of the region to calibrate (in calibrationUnits): the outer targets are at plus and minus half of it')
    skipCalibrationPointKey = Unicode('space', help='Key used to abort calibration point (typically when tracker cannot get calibration lockj)')
    stableDuration = Int(500, min=0, help='Duration in ms for a fixation during calibration to count as a stable fixation')
    stableFixationTolerance = Float(0.5, min=0.0, help='Max distance in degrees between each fixation sample to still be considered a stable fixation')

    # how far (deg) the outer calibration targets' centers must be inside the screen edge: half of a 1 deg target
    TARGET_MARGIN = 0.5

    # =====================================================================
    @classmethod
    def fromJSONdict(cls, data, type="all", filename=None):
        """Settings saved before calibrationUnits existed gave calibrationWidth and calibrationHeight in degrees."""
        if isinstance(data, dict) and "calibrationUnits" not in data: data = {**data, "calibrationUnits": "deg"}
        return super().fromJSONdict(data, type=type, filename=filename)

    # =====================================================================
    def calibrationSizeDeg(self, screenWidthDeg, screenHeightDeg):
        """The calibration region's width and height in degrees, on a screen of screenWidthDeg by screenHeightDeg."""
        if self.calibrationUnits == 'percent':
            return self.calibrationWidth / 100.0 * screenWidthDeg, self.calibrationHeight / 100.0 * screenHeightDeg
        return float(self.calibrationWidth), float(self.calibrationHeight)

    # =====================================================================
    def calibrationProblem(self, screenWidthDeg, screenHeightDeg):
        """
        Why calibration can't run on a screen of screenWidthDeg by screenHeightDeg
        (outer targets off the screen), or None if it fits.

        Example:
            problem = settings.calibrationProblem(pgl.screenWidth.deg, pgl.screenHeight.deg)
        """
        width, height = self.calibrationSizeDeg(screenWidthDeg, screenHeightDeg)
        maxWidth, maxHeight = screenWidthDeg - 2 * self.TARGET_MARGIN, screenHeightDeg - 2 * self.TARGET_MARGIN
        if width <= maxWidth and height <= maxHeight: return None
        given = f"{self.calibrationWidth:g} x {self.calibrationHeight:g}% of the screen, which is {width:.1f} x {height:.1f} deg" if self.calibrationUnits == 'percent' else f"{width:.1f} x {height:.1f} deg"
        tooBig = " and ".join(name for name, over in (("wider", width > maxWidth), ("taller", height > maxHeight)) if over)
        largest = f"{100 * maxWidth / screenWidthDeg:.0f} x {100 * maxHeight / screenHeightDeg:.0f}% of the screen ({maxWidth:.1f} x {maxHeight:.1f} deg)"
        return (f"The eye tracker calibration region (calibrationWidth x calibrationHeight = {given}) is {tooBig} than the "
                f"{screenWidthDeg:.1f} x {screenHeightDeg:.1f} deg screen, so the outer calibration targets would be off the screen. "
                f"Make it smaller in the eye tracker settings (pgl.eyeTrackerSettings()): the largest that fits is {largest}. "
                f"Setting calibrationUnits to percent keeps it on any screen.")

################################
# # class for an eye sample
################################
class pglEyePositionSample(pglTraitSettings):
    '''
    sample of an eye position
    '''
    x = Float(help='x position of gaze sample')
    y = Float(help='y position of gaze sample')
    pupilSize = Float(allow_none=True, help='pupilSize')
    whichEye = Enum(values=['left', 'right', 'both', 'unknown'],default_value='unknown',help='Eye of gaze sample')
    units = Enum(values=['device','pix','deg', 'unknown'],default_value='device',help='Units that x,y are in')
    def __init__(self, x, y, pupilSize=None, whichEye='unknown', pix2deg=None, units=None):
        '''
        initialize with x, y and pupilSize
        
        Args:
            x (float): x position of eye
            y (float): y position of eye
            pupilSize (float): pupil size
            whichEye (str): EIther 'left', 'right', 'both' means the average of left/right, defaults to 'unknown'
            pix2deg (callable, optional): Function accepting (x, y) and returning (xDeg, yDeg). 
                If provided, will use function to convert and save value in deg. Will also set units to 'deg'
            units (str): Either 'device, 'pix' or 'deg. If ommitted will be set to device or deg depending on whether pix2deg is provided
  
        '''
        super().__init__()

        self.x = x
        self.y = y
        self.pupilSize = pupilSize
        self.whichEye = whichEye
        if units is not None: self.units = units

        if pix2deg is not None:
            if not callable(pix2deg):
                pglMessages.warning("pix2deg must be a function accepting x and y and return xDeg, yDeg. Keeping coordinates in device coordinate frame")
            else:
                try:
                    self.x, self.y = pix2deg(x,y)
                    self.units = 'deg'
                except Exception as e:
                    pglMessages.warning(f"Error converting pix2dge: {e}")
                
        
    def __sub__(self, other):
        '''
        Subtraction operator computes euclidian distance between two samples
        '''
        return np.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)

    def __repr__(self):
        '''
        '''
        return f"({self.x}, {self.y}) units={self.units} pupilSize={self.pupilSize} whichEye={self.whichEye}"

    @classmethod
    def _getAggregateMetadata(cls, samples):
        """
        Determine units and eye metadata for an aggregate of samples.

        Warn when samples have mixed units or eye labels.
        """
        sampleUnits = {sample.units for sample in samples}
        sampleEyes = {sample.whichEye for sample in samples}

        if len(sampleUnits) == 1:
            units = samples[0].units
        else:
            pglMessages.warning(
                "Cannot safely aggregate eye-position samples with different "
                f"units: {sorted(sampleUnits)}. Result units will be 'unknown'."
            )

            units = 'unknown'

        if len(sampleEyes) == 1:
            whichEye = samples[0].whichEye
        else:
            pglMessages.warning(
                "Aggregating eye-position samples from different eyes: "
                f"{sorted(sampleEyes)}. Setting whichEye to 'unknown'."
            )
            whichEye = 'unknown'

        return units, whichEye

    @classmethod
    def average(cls, samples):
        '''
        Returns the average of a collection of eye position samples.
        '''
        samples = list(samples)

        if not samples:
            raise ValueError("Cannot aggregate an empty collection of samples")
        
        x = np.mean([sample.x for sample in samples])
        y = np.mean([sample.y for sample in samples])

        pupilSizes = [
            sample.pupilSize
            for sample in samples
            if sample.pupilSize is not None
        ]

        pupilSize = np.mean(pupilSizes) if pupilSizes else None

        units, whichEye = cls._getAggregateMetadata(samples)
        return cls(
            x=x,
            y=y,
            pupilSize=pupilSize,
            whichEye=whichEye,
            units=units,
        )
    
    @classmethod
    def median(cls, samples):
        '''
        Returns the median of a collection of eye position samples.
        '''
        samples = list(samples)

        if not samples:
            raise ValueError("Cannot aggregate an empty collection of samples")

        x = np.median([sample.x for sample in samples])
        y = np.median([sample.y for sample in samples])

        pupilSizes = [
            sample.pupilSize
            for sample in samples
            if sample.pupilSize is not None
        ]

        pupilSize = np.median(pupilSizes) if pupilSizes else None

        units, whichEye = cls._getAggregateMetadata(samples)
        return cls(
            x=x,
            y=y,
            pupilSize=pupilSize,
            whichEye=whichEye,
            units=units,
        )
    
    @classmethod
    def fromJSONdict(cls, data, type="all", filename=None):
        """Restore recorded coordinates without rerunning coordinate conversion.

        Requires stored x and y rather than inventing default coordinates.
        Uses the existing field-restoration machinery for remaining fields.
        """
        if not isinstance(data, dict):
            raise TypeError(f"Expected an eye-position dictionary in {filename or '<dict>'}.")

        missingFields = [name for name in ("x", "y") if name not in data]

        if missingFields:
            raise ValueError(f"Eye-position sample is missing {missingFields} in {filename or '<dict>'}.")

        # These coordinates are already in the recorded units. Never apply
        # pix2deg again while restoring a saved sample.
        obj = cls(x=data["x"], y=data["y"], pupilSize=data.get("pupilSize"), whichEye=data.get("whichEye", "unknown"), units=data.get("units", "device"))
        obj.updateTraitsFromDict(data, filename=filename)
        return obj

#################################################################
# Parent class for eye tracker devices
#################################################################
class pglEyeTracker(pglDevice):
    """
    Parent class for eye trackers in PGL.
    This class is intended to be subclassed by specific eye tracker implementations.
    """
    
    def __init__(self, pgl=None, deviceType=None):
        """
        Initialize the eye tracker device.
        """
        # default device type if not provided
        if deviceType is None: deviceType = "pglEyeTracker"
        # call superclass constructor
        super().__init__(deviceType)
        # state of the calibration and tracking
        self.isCalibrated = False
        self.calibrationTime = None
        self.isTracking = False 
        self.pgl = pgl

    def __del__(self):
        """Destructor to clean up resources."""
        # stop tracking if it is active
        if self.isTracking: 
            print("(pglEyeTracker) Eye tracker is still tracking, stopping before cleanup.")
            self.stop()
        print(f"(pglEyeTracker) Eye tracker {self.deviceType} shutdown.")
        self.status = -1
        self.isCalibrated = False


    def calibrate(self):
        """Calibrate the eye tracker."""
        # perform calibration logic here
        self.isCalibrated = True
        self.calibrationTime = pglTimestamp.getDateAndTime()

    def setGazeTarget(self, x=None, y=None):
        """
        Tell the eye tracker where the subject is asked to look (degrees), e.g. a
        calibration or fixation target; None when there is none. Real eye
        trackers ignore it; pglTestEyeTracker's simulated eye looks there while
        the mouse is not moved.
        """
        pass

    def start(self):
        """Start eye tracking."""
        if not self.isCalibrated:
            print("(pglEyeTracker:start) ❌ Eye tracker must be calibrated before starting tracking.")
            return
        # start tracking
        self.isTracking = True
        print("(pglEyeTracker) Eye tracking started.")


    def stop(self):
        """Stop eye tracking."""
        self.isTracking = False
        print("(pglEyeTracker) Eye tracking stopped.")

    def save(self, filename):
        """Stop recording and retrieve data file.
        
        Args:
            filename (str): Name of the file to save locally
        """
        # This method should be implemented by subclasses to save the eye tracking data
        raise NotImplementedError("saveData method must be implemented by subclasses of pglEyeTracker.")
    
    def getEyePosition(self):
        '''
        Gets a sample of the current eye position.

        Returns:
            A dictionary with pglEyePositionSample for:
                'left': left eye
                'right': right eye
                'either': whichever eye has valid data; if both have valid
                        data, will be the average.
            If there is no data for an eye, its value will be None.
            
        '''
        # This method should be implemented by subclasses
        # note that the below_addEitherEyePosition can be used by subclass to compute
        # the either entry from left and right entries 
        raise NotImplementedError("getEyePosition method must be implemented by subclasses of pglEyeTracker.")
        
    def _addEitherEyePosition(self, eyePositions):
        '''
        Helper function, which can be called by subclassed getEyePosition.

        Adds an 'either' entry to an eye position dictionary.
        '''

        left = eyePositions['left']
        right = eyePositions['right']

        if left is not None and right is not None:
            # the average of the two eyes (average() would warn that the eyes differ, which they always do here)
            pupilSizes = [sample.pupilSize for sample in (left, right) if sample.pupilSize is not None]
            if left.units == right.units:
                units = left.units
            else:
                pglMessages.warning(f"Averaging left and right eye positions in different units ({left.units}, {right.units}). Setting units to 'unknown'.", level=1)
                units = 'unknown'
            eyePositions['either'] = pglEyePositionSample(x=(left.x + right.x) / 2, y=(left.y + right.y) / 2, pupilSize=np.mean(pupilSizes) if pupilSizes else None, whichEye='both', units=units)

        elif left is not None:
            
            eyePositions['either'] = left
            eyePositions['either'].whichEye = 'left'

        elif right is not None:
            eyePositions['either'] = right
            eyePositions['either'].whichEye = 'right'

        else:
            eyePositions['either'] = None

        return eyePositions



#################################################################
# saccade events
#################################################################
@dataclass
class pglEventSaccade(pglEvent):
    eye: float = field(metadata={"units": "eye: -1 = left, 1 = right"})
    timeStart: float = field(metadata={"units": "s"})
    timeEnd: float = field(metadata={"units": "s"})
    xStart: float = field(metadata={"units": "deg"})
    yStart: float = field(metadata={"units": "deg"})
    xEnd: float = field(metadata={"units": "deg"})
    yEnd: float = field(metadata={"units": "deg"})
    maxVelocity: float = field(metadata={"units": "deg/s"})
    duration: float = field(metadata={"units": "s"})
    amplitude: float = field(metadata={"units": "deg"})
    direction: float = field(metadata={"units": "deg"})
    
    def __init__(self, eye, timeStart, timeEnd, xStart, yStart, xEnd, yEnd, maxVelocity=None, duration=None, amplitude=None, direction=None):
        '''
        init with field names from annotation above
        
        Args:
            eye: float indicating which eye ( -1 = left, 1 = right)
            timeStart: float timestamp for start of saccade
            timeEnd: float timestamp for end of saccade   
            xStart: float x position of start of saccade
            yStart: float y position of start of saccade
            xEnd: float x position of end of saccade
            yEnd: float y position of end of saccade
            maxVelocity: float max velocity of saccade
            duration: float duration of saccade
            amplitude: float amplitude of saccade
            direction: float direction of saccade
        '''
        # compute fields
        if duration is None: duration = timeEnd - timeStart
        if amplitude is None:
            amplitude = np.sqrt((xEnd-xStart)**2 + (yEnd-yStart)**2)
        if direction is None:
            if amplitude > 0:
                direction = np.degrees(np.arctan2(yEnd - yStart, xEnd - xStart))
            else:
                direction = np.nan
        
        # and use super init to set them (as super set all annotation fields)
        super().__init__(
            type="saccadeEvent",
            eye=eye,
            timeStart=timeStart,
            timeEnd=timeEnd,
            xStart=xStart,
            yStart=yStart,
            xEnd=xEnd,
            yEnd=yEnd,
            maxVelocity=maxVelocity,
            duration=duration,
            amplitude=amplitude,
            direction=direction
        )
    
#################################################################
# saccade events
#################################################################
@dataclass
class pglEventBlink(pglEvent):
    timeStart: float = field(metadata={"units": "s"})
    timeEnd: float = field(metadata={"units": "s"})
    duration: float = field(metadata={"units": "s"})
    
    def __init__(self, timeStart, timeEnd, duration=None):
        '''
        init with field names from annotation above
        
        Args:
            timeStart: float timestamp for start of blink
            timeEnd: float timestamp for end of blink
            duration: float duration of blink
        '''
        # compute fields
        if duration is None: duration = timeEnd - timeStart
        
        # and use super init to set them (as super set all annotation fields)
        super().__init__(
            type="blinkEvent",
            timeStart=timeStart,
            timeEnd=timeEnd,
            duration=duration,
        )
#################################################################
# trial events
#################################################################
@dataclass
class pglEventEyeTrackerTrial(pglEvent):
    taskID: float = field(metadata={"units": "n"})
    trialNum: float = field(metadata={"units": "n"})
    segmentNum: float = field(metadata={"units": "n"})
    timestamp: float = field(metadata={"units": "s"})
 
    
#################################################################
# Parent class for eye tracker data
#################################################################
class pglEyeTrackerData():
    def __init__(self):
        """
        initializes the eye tracker data. 
        """
        # initializes time series and events
        self.timeSeries = None
        self.trialEvents = pglEventsData(pglEventEyeTrackerTrial)
        self.saccadeEvents = pglEventsData(pglEventSaccade)
        self.blinkEvents = pglEventsData(pglEventBlink)

    def addTimeseries(self, timeSeries, channelNames, units, sampleRate):
        '''
        Add time series data
        
        Args:
            timeSeries (Array): Array of timeSeries data, rows are time, columns are different variables
            channelNames (List): List of string names of each column of data
            units (List): List of strings which identify units of each column of data
            samplingRate (Int): Sampling rate of data
        '''
        # set the timeseries
        self.timeSeries = pglTimeSeries.fromArray(data=timeSeries, channelNames=channelNames, units=units, sampleRate=sampleRate)
    
    def print(self):
        """
        print information about the eye tracker data
        """
        # if there is timeSeries data then print information about that
        if self.timeSeries is not None:
            self.timeSeries.print()
            
        # print trial events
        if self.trialEvents is not None:
            self.trialEvents.print()
    
    def display(self):
        """
        display plots of data
        """
        pass

    def alignTimeSeriesToTrialEvents(self, trialEvents):
        """
        Align the time series data by trial events.
        
        Args:
            trialEvents (list of pglEventEyeTrackerTrial): The list of trial events to align to.
        """
        # check if trialEvents is a list of pglEventEyeTrackerTrial
        if not isinstance(trialEvents, list) or not all(isinstance(e, pglEventEyeTrackerTrial) for e in trialEvents):
            raise ValueError("(pglEyeTrackerData:alignTimeSeriesToTrialEvents) ❌ trialEvents must be a list of pglEventEyeTrackerTrial instances.")


        # check if timeSeries data exists
        if self.timeSeries is None:
            print("(pglEyeTrackerData:alignTimeSeriesToTrialEvents) ❌ No time series data to align.")
            return

#################################################################
#################################################################
# Test eye tracker: a simulated tracker for running and checking
# settings on systems without an eye tracker
#################################################################
#################################################################

################################
# settings
################################
class pglTestEyeTrackerSettings(pglEyeTrackerSettings):
    gazeSource = Enum(values=['mouse', 'center'], default_value='mouse', help="What the simulated gaze follows: the mouse over the stimulus screen, or the center of the screen (during calibration, a center gaze looks at each target)")
    gazeNoise = Float(0.1, min=0.0, help='Standard deviation in degrees of the jitter added to each simulated gaze sample')
    sampleRate = Int(500, min=1, max=2000, help='Gaze samples per second recorded while tracking')

#################################################################
# Test eye tracker device
#################################################################
class pglTestEyeTracker(pglEyeTracker):
    """
    A simulated eye tracker, selected as "TestEyeTracker" in the experiment
    settings, for running experiments on systems without an eye tracker.

    It behaves like pglEyelink: calibrate() shows calibration targets on the
    pgl screen, start() and stop() record, sendMessage() keeps the pgl
    trial and segment messages, getEyePosition() returns the current gaze
    (in degrees) and save() writes what was recorded. The gaze follows the
    mouse over the stimulus screen (macOS), or stays at the center
    (gazeSource), with small jitter (gazeNoise). While a target is shown
    (setGazeTarget, e.g. by pglEyeTrackingCalibrationTask) and the mouse has
    not moved since it appeared, the simulated eye looks at the target, so
    leaving the mouse alone runs a calibration by itself. Calibration uses the shared
    eye tracker settings (nCalibrationPoints, calibrationWidth/Height,
    nRepeats, stableDuration, stableFixationTolerance and
    skipCalibrationPointKey), so they can be tried out here.

    Example:
        tracker = pglTestEyeTracker(pgl=pgl)
        tracker.calibrate()
        tracker.start()
        position = tracker.getEyePosition()['either']
        tracker.save('~/data/testeyetracker')
    """
    # simulated pupil size (arbitrary units, as trackers report)
    PUPIL_SIZE = 1000.0

    # =====================================================================
    def __init__(self, pgl=None, deviceType="TestEyeTracker", settings=None):
        super().__init__(pgl, deviceType)
        self.settings = settings if settings is not None else pglTestEyeTrackerSettings()
        self.isAvailable = True
        self.calibrationResults = []
        self.samples = []
        self.messages = []
        self.startSecs = None
        self.recordingThread = None
        self.lock = threading.Lock()
        self.random = np.random.default_rng()
        # the target the subject is asked to look at (setGazeTarget), and where the mouse was when it appeared
        self.target = None
        self.targetMouse = None
        self.mouseMoved = False
        # how mouse positions map to stimulus screen pixels (set by updateScreenMapping)
        self.screenMapping = None
        self.warnedMouse = False
        pglMessages.message(f"Simulated eye tracker, gaze from the {self.settings.gazeSource}.")

    # =====================================================================
    def __del__(self):
        if getattr(self, "isTracking", False): self.stop()

    # =====================================================================
    def updateScreenMapping(self):
        """Find where the stimulus window is, so mouse positions can be converted to its pixels (macOS; call on the main thread)."""
        self.screenMapping = None
        if self.settings.gazeSource != 'mouse': return
        try:
            import AppKit
            screens = AppKit.NSScreen.screens()
            if self.pgl is None or not self.pgl.isOpen(): raise RuntimeError("no pgl screen is open")
            # where the window is in its display (backing pixels, from the bottom left), and which display
            frame = self.pgl.getWindowFrameInDisplay()
            if not frame: raise RuntimeError("the window's location could not be read")
            screen = screens[int(frame['whichScreen']) - 1]
            self.screenMapping = {
                'primaryHeight': screens[0].frame().size.height,
                'screenX': screen.frame().origin.x, 'screenY': screen.frame().origin.y,
                'scale': screen.backingScaleFactor(),
                'windowX': frame['screenX'], 'windowY': frame['screenY'], 'windowHeight': frame['screenHeight'],
            }
        except Exception as error:
            if not self.warnedMouse:
                pglMessages.warning(f"Cannot follow the mouse ({error}), so the simulated gaze stays at the center.", level=1)
                self.warnedMouse = True

    # =====================================================================
    def mouseGaze(self):
        """The mouse position in the stimulus screen's degrees, or None if it can't be read."""
        mapping = self.screenMapping
        if mapping is None: return None
        try:
            import Quartz
            # global position in points from the top left of the main display, made bottom left like the screen frames
            location = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
            x = (location.x - mapping['screenX']) * mapping['scale'] - mapping['windowX']
            yFromBottom = (mapping['primaryHeight'] - location.y - mapping['screenY']) * mapping['scale'] - mapping['windowY']
            xDeg, yDeg = self.pgl.pix2deg(x, mapping['windowHeight'] - yFromBottom)
            if xDeg is None: return None
            return float(xDeg), float(yDeg)
        except Exception:
            return None

    # =====================================================================
    def setGazeTarget(self, x=None, y=None):
        """Where the subject is asked to look (degrees), or None: the simulated eye looks there until the mouse is moved."""
        self.target = None if x is None or y is None else (float(x), float(y))
        self.targetMouse = self.mouseGaze() if self.target is not None and self.settings.gazeSource == 'mouse' else None
        self.mouseMoved = False

    # =====================================================================
    def gaze(self):
        """Where the simulated eyes look, in degrees, before jitter: the target while the mouse is still, else the mouse (or the center)."""
        if self.settings.gazeSource == 'mouse':
            position = self.mouseGaze()
            if position is not None:
                # moving the mouse (more than a tenth of a degree) takes over from the target until the next one
                if self.target is None or self.targetMouse is None: return position
                if not self.mouseMoved and np.hypot(position[0] - self.targetMouse[0], position[1] - self.targetMouse[1]) > 0.1: self.mouseMoved = True
                if self.mouseMoved: return position
        if self.target is not None: return self.target
        return (0.0, 0.0)

    # =====================================================================
    def getEyePosition(self):
        '''
        Gets a sample of the current (simulated) eye position.

        Returns:
            A dictionary with pglEyePositionSample (in degrees) for 'left',
            'right' and 'either' (the average of the two).
        '''
        xLeft, yLeft, xRight, yRight = self.sample()
        eyePositions = {
            'left': pglEyePositionSample(x=xLeft, y=yLeft, pupilSize=self.PUPIL_SIZE, whichEye='left', units='deg'),
            'right': pglEyePositionSample(x=xRight, y=yRight, pupilSize=self.PUPIL_SIZE, whichEye='right', units='deg'),
        }
        return self._addEitherEyePosition(eyePositions)

    # =====================================================================
    def sample(self):
        """One simulated sample: xLeft, yLeft, xRight, yRight (degrees), the gaze with independent jitter for each eye."""
        x, y = self.gaze()
        noise = self.settings.gazeNoise
        jitter = self.random.normal(0.0, noise, 4) if noise > 0 else np.zeros(4)
        return (x + jitter[0], y + jitter[1], x + jitter[2], y + jitter[3])

    # =====================================================================
    def secs(self):
        return self.pgl.getSecs() if self.pgl is not None else pglTimestamp.getSecs()

    # =====================================================================
    def start(self, filename=None):
        """Start recording gaze samples (at sampleRate, in a background thread). Starting while recording does nothing."""
        if self.isTracking: return
        self.updateScreenMapping()
        self.isTracking = True
        self.startSecs = self.secs()
        now = datetime.now()
        self.sendMessage(f"pgl: start date={now.strftime('%Y/%m/%d')}")
        self.sendMessage(f"pgl: start time={now.strftime('%H:%M:%S')}")
        self.sendMessage(f"pgl: start isoformat={now.isoformat()}")
        self.sendMessage(f"pgl: start getSecs={self.startSecs}")
        if self.pgl is not None:
            self.sendMessage(f"pgl: start screenWidthPix={self.pgl.screenWidth.pix} screenHeightPix={self.pgl.screenHeight.pix} screenWidthDeg={self.pgl.screenWidth.deg} screenHeightDeg={self.pgl.screenHeight.deg}")
        self.recordingThread = threading.Thread(target=self.record, name="pglTestEyeTracker", daemon=True)
        self.recordingThread.start()
        pglMessages.message("Eye tracking started.")

    # =====================================================================
    def record(self):
        """Sample the simulated gaze at sampleRate until stopped (runs in the recording thread)."""
        interval = 1.0 / self.settings.sampleRate
        nextTime = time.perf_counter()
        while self.isTracking:
            sample = (self.secs(), *self.sample(), self.PUPIL_SIZE)
            with self.lock: self.samples.append(sample)
            nextTime += interval
            time.sleep(max(0.0, nextTime - time.perf_counter()))

    # =====================================================================
    def sendMessage(self, message):
        """Keep a message (e.g. pgl trial and segment messages), timestamped with getSecs."""
        with self.lock: self.messages.append((self.secs(), str(message)))

    # =====================================================================
    def stop(self):
        """Stop recording. Returns True (also when it was not recording: the run's cleanup counts False as a failure)."""
        if not self.isTracking: return True
        now = datetime.now()
        self.sendMessage(f"pgl: stop date={now.strftime('%Y/%m/%d')}")
        self.sendMessage(f"pgl: stop time={now.strftime('%H:%M:%S')}")
        self.sendMessage(f"pgl: stop isoformat={now.isoformat()}")
        self.sendMessage(f"pgl: stop getSecs={self.secs()}")
        self.isTracking = False
        if self.recordingThread is not None: self.recordingThread.join(timeout=1.0)
        self.recordingThread = None
        pglMessages.message("Eye tracking stopped.")
        return True

    # =====================================================================
    def save(self, filename):
        """Stop recording and save the samples and messages to filename (as .npz; read with pglTestEyeTrackerData). Returns True when saved."""
        if self.isTracking: self.stop()
        filename = os.path.splitext(os.path.expanduser(os.fspath(filename)))[0] + ".npz"
        directory = os.path.dirname(filename)
        if directory: os.makedirs(directory, exist_ok=True)
        with self.lock:
            samples = np.array(self.samples, dtype=float).reshape(-1, 6)
            messages = list(self.messages)
        metadata = {
            'deviceType': self.deviceType,
            'settings': self.settings.toJSONdict() if hasattr(self.settings, 'toJSONdict') else {},
            'isCalibrated': bool(self.isCalibrated),
            'calibrationTime': self.calibrationTime,
            'calibrationResults': self.calibrationResults,
        }
        np.savez_compressed(
            filename,
            samples=samples,
            sampleChannels=np.array(pglTestEyeTrackerData.CHANNELS),
            messageTimes=np.array([t for t, _ in messages], dtype=float),
            messageTexts=np.array([text for _, text in messages], dtype=str),
            metadata=np.array(json.dumps(metadata, default=str)),
        )
        pglMessages.message(f"Saved {len(samples)} samples and {len(messages)} messages to {filename}")
        return True

    # =====================================================================
    @staticmethod
    def calibrationPoints(nPoints=17, width=50, height=28.125):
        """Calibration target positions (degrees), the layout of pglEyeTrackingCalibrationTask: center and corners (5), plus edge midpoints (9), plus half-way corners (13), plus half-way edge midpoints (17)."""
        right, top = width / 2, height / 2
        points = [(0, 0), (-right, -top), (right, -top), (right, top), (-right, top)]
        if nPoints >= 9: points += [(0, -top), (right, 0), (0, top), (-right, 0)]
        if nPoints >= 13: points += [(right / 2, top / 2), (-right / 2, top / 2), (-right / 2, -top / 2), (right / 2, -top / 2)]
        if nPoints >= 17: points += [(0, top / 2), (right / 2, 0), (0, -top / 2), (-right / 2, 0)]
        return [(float(x), float(y)) for x, y in points]

    # =====================================================================
    def calibrate(self):
        """
        Run a simulated calibration on the pgl screen: each target is shown
        until the gaze holds still (within stableFixationTolerance for
        stableDuration), or skipCalibrationPointKey is pressed. Prints how far
        the gaze was from each target, and keeps that in calibrationResults.

        Returns:
            True if it ran, False if there is no pgl screen.
        """
        if self.pgl is None or not self.pgl.isOpen():
            pglMessages.warning("Calibration needs an open pgl screen. Open one with pgl.open() (or initScreen in an experiment), then calibrate.")
            return False
        from .pglEventListener import charToKeyCode
        settings = self.settings
        problem = settings.calibrationProblem(self.pgl.screenWidth.deg, self.pgl.screenHeight.deg)
        if problem is not None:
            pglMessages.warning(f"Calibration was not run. {problem}")
            return False
        self.updateScreenMapping()
        skipKey = settings.skipCalibrationPointKey
        skipKeyCode = charToKeyCode(skipKey)
        width, height = settings.calibrationSizeDeg(self.pgl.screenWidth.deg, self.pgl.screenHeight.deg)
        points = self.calibrationPoints(int(settings.nCalibrationPoints), width, height)
        # center first, the rest in random order, for each repeat
        order = []
        for repeat in range(max(1, settings.nRepeats)):
            order += [0] + list(self.random.permutation(np.arange(1, len(points))))
        keyboard = self.pgl.devicesGetKeyboard()
        eatKeys = keyboard.eatKeyCodes if keyboard is not None else None
        self.pgl.setEatKeys(keyChars=[skipKey])
        self.sendMessage(f"pgl: calibrationStart nPoints={len(order)}")
        results = []
        try:
            for iPoint, whichPoint in enumerate(order):
                results.append(self.calibratePoint(iPoint, len(order), points[whichPoint], skipKey, skipKeyCode))
        finally:
            self.setGazeTarget(None)
            if eatKeys is not None: self.pgl.setEatKeys(keyCodes=eatKeys)
        self.sendMessage("pgl: calibrationEnd")
        self.calibrationResults = results
        self.isCalibrated = True
        self.calibrationTime = pglTimestamp.getDateAndTime()
        # the outcome in the output and on the screen for a moment
        errors = [result['error'] for result in results if not result['skipped']]
        nSkipped = sum(result['skipped'] for result in results)
        summary = f"Calibration done: mean error {np.mean(errors):.2f} deg" if errors else "Calibration done: every point was skipped"
        if nSkipped: summary += f" ({nSkipped} skipped)"
        pglMessages.message(summary, messageType='experiment')
        endTime = self.secs() + 1.5
        while self.secs() < endTime:
            self.pgl.clearScreen(0.5)
            self.pgl.text(summary, y=0)
            self.pgl.flush()
        self.pgl.clearScreen(0.5)
        self.pgl.flush()
        return True

    # =====================================================================
    def calibratePoint(self, iPoint, nPoints, target, skipKey, skipKeyCode):
        """Show one calibration target until the gaze holds still on it, or it is skipped: a result dictionary."""
        settings = self.settings
        self.setGazeTarget(*target)
        self.sendMessage(f"pgl: calibrationPoint pointNum={iPoint} x={target[0]} y={target[1]}")
        stableSecs = settings.stableDuration / 1000.0
        recent = []
        startTime = self.secs()
        instructions = f"Look at the dot ({iPoint + 1} of {nPoints}). {skipKey} skips the point."
        while True:
            now = self.secs()
            sample = self.getEyePosition()['either']
            recent.append((now, sample.x, sample.y))
            # the samples of the last stableDuration
            while len(recent) > 1 and now - recent[1][0] >= stableSecs: recent.pop(0)
            if now - recent[0][0] >= stableSecs and len(recent) > 1:
                positions = np.array([(x, y) for _, x, y in recent])
                spread = np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))
                if spread <= settings.stableFixationTolerance:
                    gazeX, gazeY = np.median(positions, axis=0)
                    break
            # draw the target: a white disc with a dark center
            self.pgl.clearScreen(0.5)
            self.pgl.text(instructions, line=1)
            self.pgl.dots(target[0], target[1], color=[1, 1, 1], dotSize=0.6)
            self.pgl.dots(target[0], target[1], color=[0, 0, 0], dotSize=0.15)
            self.pgl.flush()
            events = self.pgl.poll()
            if any(getattr(event, 'type', None) == "keyboard" and getattr(event, 'eventType', None) == "keydown" and getattr(event, 'keyCode', None) == skipKeyCode for event in events):
                self.sendMessage(f"pgl: calibrationSkip pointNum={iPoint}")
                pglMessages.message(f"Calibration point {iPoint + 1} of {nPoints} at ({target[0]:.1f}, {target[1]:.1f}) deg: skipped", messageType='experiment')
                return {'pointNum': iPoint, 'targetX': target[0], 'targetY': target[1], 'gazeX': None, 'gazeY': None, 'error': None, 'skipped': True, 'duration': now - startTime}
        error = float(np.hypot(gazeX - target[0], gazeY - target[1]))
        self.sendMessage(f"pgl: calibrationAccept pointNum={iPoint} gazeX={gazeX} gazeY={gazeY} error={error}")
        pglMessages.message(f"Calibration point {iPoint + 1} of {nPoints} at ({target[0]:.1f}, {target[1]:.1f}) deg: gaze held at ({gazeX:.2f}, {gazeY:.2f}), error {error:.2f} deg", messageType='experiment')
        return {'pointNum': iPoint, 'targetX': target[0], 'targetY': target[1], 'gazeX': float(gazeX), 'gazeY': float(gazeY), 'error': error, 'skipped': False, 'duration': now - startTime}

    # =====================================================================
    def printCalibration(self):
        """Print each calibration point: target, where the gaze held still, and the error (degrees)."""
        print("(pglTestEyeTracker) Calibration (degrees)")
        print(f"  {'point':>5}  {'target x':>9}  {'target y':>9}  {'gaze x':>8}  {'gaze y':>8}  {'error':>6}")
        for result in self.calibrationResults:
            if result['skipped']:
                print(f"  {result['pointNum'] + 1:>5}  {result['targetX']:>9.2f}  {result['targetY']:>9.2f}  {'skipped':>8}")
            else:
                print(f"  {result['pointNum'] + 1:>5}  {result['targetX']:>9.2f}  {result['targetY']:>9.2f}  {result['gazeX']:>8.2f}  {result['gazeY']:>8.2f}  {result['error']:>6.2f}")

#################################################################
# Test eye tracker data
#################################################################
class pglTestEyeTrackerData(pglEyeTrackerData):
    """
    Reads a file saved by pglTestEyeTracker.save.

    samples: dictionary of arrays: time (s, getSecs), xLeft, yLeft, xRight, yRight (deg) and pupil
    messages: dictionary of arrays: time (s, getSecs) and text
    metadata: the tracker settings and calibration results

    Example:
        data = pglTestEyeTrackerData('~/data/testeyetracker.npz')
        data.print()
    """
    CHANNELS = ['time', 'xLeft', 'yLeft', 'xRight', 'yRight', 'pupil']

    # =====================================================================
    def __init__(self, filename):
        super().__init__()
        self.filename = os.path.expanduser(os.fspath(filename))
        with np.load(self.filename, allow_pickle=False) as file:
            samples = file['samples']
            channels = [str(name) for name in file['sampleChannels']]
            self.samples = {name: samples[:, i] for i, name in enumerate(channels)}
            self.messages = {'time': file['messageTimes'], 'text': [str(text) for text in file['messageTexts']]}
            self.metadata = json.loads(str(file['metadata']))

    # =====================================================================
    def __repr__(self):
        return f"pglTestEyeTrackerData('{self.filename}', {len(self.samples['time'])} samples, {len(self.messages['text'])} messages)"

    # =====================================================================
    def print(self):
        times = self.samples['time']
        duration = times[-1] - times[0] if len(times) > 1 else 0.0
        rate = (len(times) - 1) / duration if duration > 0 else 0.0
        print(f"(pglTestEyeTrackerData) {self.filename}")
        print(f"  {len(times)} samples over {duration:.2f} s ({rate:.0f} samples/s), {len(self.messages['text'])} messages")
        calibration = self.metadata.get('calibrationResults') or []
        errors = [result['error'] for result in calibration if not result.get('skipped')]
        if errors: print(f"  calibration: {len(calibration)} points, mean error {np.mean(errors):.2f} deg")
