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
from .pglMessages import pglMessages, pglHelp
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
    # the columns of the samples save() writes (time in s on pgl.getSecs; positions in degrees)
    SAMPLE_CHANNELS = ['time', 'xLeft', 'yLeft', 'xRight', 'yRight', 'pupil']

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
        """Stop recording and save the samples and messages to filename (as .npz; read with pglEyeRecording.read, or session.eye). Returns True when saved."""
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
            sampleChannels=np.array(self.SAMPLE_CHANNELS),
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
#################################################################
# Eye-tracking data: what the runs of a session recorded (pglEye)
#
# Every tracker's recording is read into one standard form
# (pglEyeRecording): samples (gaze in degrees, pupil) on the
# experiment's clock (pgl.getSecs, as the runs' trials and events),
# messages, and the events the tracker marked, in PGL's event
# vocabulary (pglEyeEvents). session.eye (pglEye) reads them by
# run, trial, segment or time, and an event-detection product
# (e.g. pglActionsEye.eyeREMoDNaV) replaces the tracker's events.
#################################################################
#################################################################

#################################################################
# The event vocabulary shared by every tracker and detector
#################################################################
class pglEyeEvents:
    """The kinds of eye-movement events PGL uses for every eye tracker and event detector, and the columns of an event table.

    Each detector names events its own way (EyeLink: EFIX, ESACC, EBLINK;
    REMoDNaV: FIXA, SACC, ISAC, PURS, HPSO, LPSO, ...; TrackPixx: its
    fixation, saccade and blink flags). They are put into these types, and
    the detector's own name is kept in the label column. TYPES describes
    each type; DETECTORS lists, for each detector, its labels and the type
    each becomes, and which types it can mark at all.
    """

    # the types, in the order tables and plots list them
    TYPES = {
        "fixation": "The eye held on one place (with its slow drift and tremor), between saccades.",
        "saccade": "A fast, ballistic movement of the eye from one place to another.",
        "microsaccade": "A small saccade (under about 1°) made while fixating, when a detector marks these apart from saccades.",
        "postSaccadicOscillation": "The wobble of the eye as a saccade ends (also called a glissade), before it settles.",
        "smoothPursuit": "A slow, smooth movement of the eye following something that moves.",
        "blink": "The eyelid closing: the tracker loses the pupil.",
        "vestibuloOcular": "The eye turning against a movement of the head, keeping gaze on one place (vestibulo-ocular reflex).",
        "optokineticNystagmus": "Slow following of a moving scene with fast resetting saccades between (optokinetic nystagmus).",
        "vergence": "The two eyes turning in or out together, to look nearer or farther.",
        "unclassified": "Samples a detector did not put in any type (e.g. noise, or signal loss that is not a blink).",
    }

    # the labels each detector uses, the type each becomes, and the types it can mark at all
    DETECTORS = {
        "EyeLink": {"labels": {"EFIX": "fixation", "ESACC": "saccade", "EBLINK": "blink"},
                    "about": "SR Research's online parser: saccades by velocity (30°/s) and acceleration (8000°/s²) thresholds, fixations between, blinks when the pupil is lost."},
        "REMoDNaV": {"labels": {"FIXA": "fixation", "SACC": "saccade", "ISAC": "saccade", "PURS": "smoothPursuit", "HPSO": "postSaccadicOscillation",
                                "IHPS": "postSaccadicOscillation", "LPSO": "postSaccadicOscillation", "ILPS": "postSaccadicOscillation"},
                     "about": "Dar, Wagner & Hanke (2021): adaptive velocity thresholds (after Nyström & Holmqvist, 2010), with pursuit told from fixation by a drift-velocity threshold. "
                              "SACC: a major saccade; ISAC: a saccade found inside an interval between major saccades; HPSO/IHPS and LPSO/ILPS: post-saccadic oscillations with high or low velocity."},
        "TrackPixx": {"labels": {"fixationFlag": "fixation", "saccadeFlag": "saccade", "blinkFlag": "blink"},
                      "about": "VPixx TRACKPixx3's online flags for fixations, saccades and blinks."},
        "MRC": {"labels": {}, "about": "MRC eye tracker (not read yet)."},
    }

    # the columns of an event table (getEvents): name -> (units, meaning)
    COLUMNS = {
        "runIndex": ("", "The run (session.runs index)"),
        "type": ("", "The event's type (pglEyeEvents.TYPES)"),
        "label": ("", "What the detector called it (e.g. ESACC, ISAC, HPSO)"),
        "detector": ("", "What marked it (e.g. EyeLink, REMoDNaV)"),
        "eye": ("", "left or right"),
        "getSecs": ("s", "When it started, on the experiment's clock (pgl.getSecs, as the run's trials and events)"),
        "endSecs": ("s", "When it ended, on the experiment's clock"),
        "duration": ("s", "How long it lasted"),
        "startX": ("deg", "Where it started, horizontally (degrees from the screen's center, rightward positive)"),
        "startY": ("deg", "Where it started, vertically (degrees from the screen's center, upward positive)"),
        "endX": ("deg", "Where it ended, horizontally"),
        "endY": ("deg", "Where it ended, vertically"),
        "amplitude": ("deg", "Distance from start to end"),
        "direction": ("deg", "Direction from start to end: 0 rightward, 90 upward, 180 leftward, 270 downward"),
        "peakVelocity": ("deg/s", "Its fastest speed (as the detector measured it)"),
        "meanVelocity": ("deg/s", "Its average speed"),
        "medianVelocity": ("deg/s", "Its median speed"),
        "meanX": ("deg", "Average horizontal position (e.g. of a fixation)"),
        "meanY": ("deg", "Average vertical position"),
        "meanPupil": ("tracker units", "Average pupil size (area or diameter, as the tracker reports it)"),
        "withBlink": ("", "True for a saccade the tracker marked around a blink (its amplitude and velocity are not a real saccade's)"),
    }

    # ==============================================================
    @classmethod
    def table(cls, rows=None):
        """An event table (a pandas DataFrame with COLUMNS, in order) from rows (dicts, or a DataFrame); what rows lack is filled in:
        duration from the times, amplitude and direction from the start and end."""
        import pandas as pd

        frame = pd.DataFrame(rows if rows is not None else [])
        for name in cls.COLUMNS:
            if name not in frame: frame[name] = np.nan if name not in ("type", "label", "detector", "eye", "withBlink") else (False if name == "withBlink" else None)
        frame = frame[list(cls.COLUMNS)].copy()
        if len(frame):
            frame["duration"] = frame["duration"].where(frame["duration"].notna(), frame["endSecs"] - frame["getSecs"])
            dx, dy = frame["endX"] - frame["startX"], frame["endY"] - frame["startY"]
            frame["amplitude"] = frame["amplitude"].where(frame["amplitude"].notna(), np.hypot(dx, dy))
            # no direction for an event that does not move (e.g. a fixation)
            frame["direction"] = frame["direction"].where(frame["direction"].notna(), (np.degrees(np.arctan2(dy, dx)) % 360).where((dx != 0) | (dy != 0)))
            frame["direction"] = frame["direction"].where(frame["amplitude"] != 0)
            frame["withBlink"] = frame["withBlink"].fillna(False).astype(bool)
            frame["runIndex"] = pd.to_numeric(frame["runIndex"], errors="coerce").astype("Int64")
        return frame.sort_values("getSecs", kind="stable").reset_index(drop=True) if len(frame) else frame

    # ==============================================================
    @classmethod
    def typeOf(cls, detector, label):
        """The type (TYPES) a detector's label becomes, or "unclassified"."""
        return cls.DETECTORS.get(detector, {}).get("labels", {}).get(label, "unclassified")

    # ==============================================================
    @classmethod
    def print(cls, verbose=False):
        """Print the event types, the labels each detector uses for them, and an event table's columns (verbose=True: what each means
        and how each detector works), then how to get events."""
        pglMessages.printHeader("eye-movement events")
        width = max(len(kind) for kind in cls.TYPES)
        for kind, about in cls.TYPES.items(): pglMessages.print(f"  {kind:<{width}}  {about}")
        pglMessages.print("Detectors (their labels → types):")
        for detector, entry in cls.DETECTORS.items():
            labels = ", ".join(f"{label} → {kind}" for label, kind in entry["labels"].items()) or "none read yet"
            pglMessages.print(f"  {detector}: {labels}")
            if verbose: pglMessages.print(f"      {entry['about']}")
        columns = cls.COLUMNS.items()
        if verbose:
            pglMessages.print("Columns of an event table:")
            width = max(len(name) for name in cls.COLUMNS)
            unitWidth = max(len(units) for units, _ in cls.COLUMNS.values())
            for name, (units, meaning) in columns: pglMessages.print(f"  {name:<{width}}  {units:<{unitWidth}}  {meaning}")
        else:
            pglMessages.print(f"Columns of an event table: {', '.join(name for name, _ in columns)} (print(verbose=True): what each means)")
        pglHelp.printCommands([('session.eye.getEvents(runIndex, "saccade")', "A run's events of one type, as an event table"),
                               ("session.eye.getEventSource(runIndex)", "Which detector its events come from"),
                               ('pglEyeEvents.typeOf("REMoDNaV", "ISAC")', "The type a detector's label becomes")], more="session.eye.getEvents")


#################################################################
# One run's recording, in the standard form
#################################################################
class pglEyeRecording:
    """One run's eye-tracking recording in PGL's standard form, whatever recorded it (read: pglEyeRecording.read).

    samples: a pandas DataFrame, one row per sample: trackerTime (s, the
        tracker's clock), getSecs (s, the experiment's clock: pgl.getSecs,
        as the run's trials and events), and for each eye recorded
        xLeft, yLeft, pupilLeft, xRight, yRight, pupilRight (gaze in degrees
        from the screen's center, rightward and upward positive; pupil in
        the tracker's units); NaN where the eye was lost (e.g. blinks).
    events: the events the tracker marked (pglEyeEvents.table).
    messages: a DataFrame of trackerTime, getSecs and text.
    info: what is known about the recording: tracker, model, file,
        sampleRate, eyes, screen (widthPixels, heightPixels, widthDegrees,
        heightDegrees), blocks (recording periods, getSecs), clock (how
        the tracker's clock was put on the experiment's), calibrations and
        validations (as the tracker reported them), recordingDate.
    """

    # recordings read, by file and its size and time, so a run read twice is read once
    _cache = {}
    CACHE_SIZE = 4
    EYES = ("Left", "Right")

    # ==============================================================
    def __init__(self, samples, events, messages, info):
        self.samples, self.events, self.messages, self.info = samples, events, messages, info

    # ==============================================================
    def __repr__(self):
        info = self.info
        return f"<pglEyeRecording {info.get('tracker')}: {len(self.samples):,} samples at {info.get('sampleRate') or 0:g} Hz, {'/'.join(info.get('eyes') or [])} eye, {len(self.events):,} events>"

    # ==============================================================
    def getInfo(self):
        """What the recording is, as a dict: tracker, model, file, recording date, sample rate, eyes, tracking mode, samples, duration (of
        its recording blocks) and how many blocks, the share of each eye's samples lost (e.g. blinks), screen, how its clock was put on
        the experiment's, calibrations and validations, and how many of each type of event the tracker marked (pglEye.getInfo adds
        the run and the events of its current source)."""
        info, samples = self.info, self.samples
        blocks = info.get("blocks") or []
        lost = {eye: float(samples[f"x{eye.capitalize()}"].isna().mean()) for eye in self.eyes if f"x{eye.capitalize()}" in samples}
        return {
            "tracker": info.get("tracker"), "model": info.get("model"), "file": info.get("file"), "recordingDate": info.get("recordingDate"),
            "sampleRate": info.get("sampleRate"), "eyes": self.eyes, "trackingMode": info.get("trackingMode"), "nSamples": int(len(samples)),
            "durationSeconds": float(sum(end - start for start, end in blocks if np.isfinite(start) and np.isfinite(end))) if blocks else None, "nBlocks": len(blocks),
            "lostFraction": lost, "screen": info.get("screen"), "clock": info.get("clock"), "calibrations": info.get("calibrations"), "validations": info.get("validations"),
            "eventCounts": {kind: int(count) for kind, count in self.events["type"].value_counts().items()} if len(self.events) else {},
        }

    # ==============================================================
    def print(self):
        """Print what the recording is (pglEye.infoLines of getInfo: tracker, samples, eyes, how much was lost, clock, validations and
        the tracker's events), then what you can do with it."""
        pglMessages.print("pglEyeRecording")
        for label, value in pglEye.infoLines(self.getInfo()): pglMessages.print(f"  {label:<14}: {value}")
        pglMessages.print(f"  {'Messages':<14}: {len(self.messages):,}")
        pglHelp.printCommands([("recording.samples", "Gaze (degrees from the screen's center) and pupil per sample, on both clocks (DataFrame)"),
                               ("recording.events", "The events the tracker marked (an event table: pglEyeEvents.print())"),
                               ("recording.messages", "The messages sent to the tracker, with their times"),
                               ("recording.regularGaze(eye)", "One eye's gaze on a regular grid of times, as event detectors need it"),
                               ("recording.toGetSecs(trackerTimes)", "Tracker times put on the experiment's clock (pgl.getSecs)"),
                               ("session.eye.getTraces(runIndex, trialNum=3)", "The samples of a trial, labelled with trial and segment times")], more="session.eye.getTraces")

    # ==============================================================
    @property
    def eyes(self):
        """The eyes recorded: e.g. ["left"], or ["left", "right"]."""
        return list(self.info.get("eyes") or [])

    # ==============================================================
    @classmethod
    def read(cls, path, *, screen=None, cacheDirectory=None):
        """Data: The recording in a file, by its kind: an EyeLink .edf (converted with edf2asc, pglEdf2asc) or .asc, a
        pglTestEyeTracker .npz, or a TRACKPixx .csv. screen ({widthPixels, heightPixels, widthDegrees, heightDegrees}, e.g.
        the run's pgl.json) converts screen pixels to degrees when the file does not say. Raises ValueError for another kind."""
        from pathlib import Path

        path = Path(path)
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, None if screen is None else tuple(sorted(screen.items())))
        recording = cls._cache.pop(key, None)
        if recording is None:
            suffix = path.suffix.lower()
            if suffix == ".edf": recording = cls.fromEyelink(path, screen=screen, cacheDirectory=cacheDirectory)
            elif suffix == ".asc": recording = cls.fromAsc(path, screen=screen)
            elif suffix == ".npz": recording = cls.fromTestEyeTracker(path, screen=screen)
            elif suffix == ".csv": recording = cls.fromTrackPixx(path, screen=screen)
            else: raise ValueError(f"{path.name} is not an eye-tracking file PGL reads (EyeLink .edf or .asc, pglTestEyeTracker .npz, TRACKPixx .csv).")
        cls._cache[key] = recording
        while len(cls._cache) > cls.CACHE_SIZE: cls._cache.pop(next(iter(cls._cache)))
        return recording

    ################################################################
    # Shared: pgl's messages, the clock, degrees
    ################################################################
    @staticmethod
    def pglMessage(text):
        """A message pgl sent the tracker ("pgl: <type> key=value ..."), as {messageType, key: value}, or {} for another message."""
        tokens = str(text).split()
        if len(tokens) < 2 or tokens[0] != "pgl:": return {}
        result = {"messageType": tokens[1]}
        for token in tokens[2:]:
            if "=" not in token: continue
            key, value = token.split("=", 1)
            for kind in (int, float):
                try:
                    result[key] = kind(value)
                    break
                except ValueError:
                    continue
            else:
                result[key] = None if value == "None" else value
        return result

    # ==============================================================
    @classmethod
    def clockSync(cls, messages):
        """How the tracker's clock is put on the experiment's (pgl.getSecs), from pgl's messages: each start, stop, trial and segment
        message carries the time pgl sent it (getSecs=, timestamp=), and the tracker timed its arrival. A line fitted through those
        pairs (an offset alone with one) gives getSecs = offset + slope · trackerTime. Returns {method, nPairs, slope, offset,
        maxResidualMs}, or None without any."""
        pairs = []
        for trackerTime, text in zip(messages["trackerTime"], messages["text"]):
            message = cls.pglMessage(text)
            sent = message.get("getSecs", message.get("timestamp"))
            if isinstance(sent, (int, float)) and np.isfinite(sent) and not isinstance(sent, bool): pairs.append((float(trackerTime), float(sent)))
        if not pairs: return None
        tracker, pgl = np.array(pairs).T
        if len(pairs) >= 2 and np.ptp(tracker) > 1.0:
            slope, offset = np.polyfit(tracker - tracker[0], pgl, 1)
            offset -= slope * tracker[0]
        else:
            slope, offset = 1.0, float(np.median(pgl - tracker))
        residual = pgl - (offset + slope * tracker)
        return {"method": "pgl messages (sent time vs the tracker's time of arrival)", "nPairs": len(pairs), "slope": float(slope), "offset": float(offset), "maxResidualMs": float(np.abs(residual).max() * 1000)}

    # ==============================================================
    @staticmethod
    def screenFromMessages(texts, screen=None):
        """The screen's size in pixels and degrees: screen (the run's, pglRun.getScreen) when given, else from pgl's start message
        to the tracker (screenWidthPix=... screenWidthDeg=...)."""
        if screen: return dict(screen)
        for text in texts:
            message = pglEyeRecording.pglMessage(text)
            if message.get("messageType") == "start" and "screenWidthPix" in message:
                try:
                    return {"widthPixels": float(message["screenWidthPix"]), "heightPixels": float(message["screenHeightPix"]),
                            "widthDegrees": float(message["screenWidthDeg"]), "heightDegrees": float(message["screenHeightDeg"])}
                except (KeyError, TypeError, ValueError):
                    break
        return dict(screen) if screen else None

    # ==============================================================
    @staticmethod
    def pixelsToDegrees(x, y, screen):
        """Screen pixels (from the top left) to degrees from the screen's center, rightward and upward positive, as pgl.pix2deg."""
        if not screen: return np.full(np.shape(x), np.nan), np.full(np.shape(y), np.nan)
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        return x * screen["widthDegrees"] / screen["widthPixels"] - screen["widthDegrees"] / 2, screen["heightDegrees"] / 2 - y * screen["heightDegrees"] / screen["heightPixels"]

    # ==============================================================
    @staticmethod
    def _messageTable(trackerTimes, texts, clock):
        import pandas as pd

        trackerTimes = np.asarray(trackerTimes, dtype=float)
        frame = pd.DataFrame({"trackerTime": trackerTimes, "text": list(texts)})
        frame["getSecs"] = clock["offset"] + clock["slope"] * trackerTimes if clock else np.nan
        return frame[["trackerTime", "getSecs", "text"]]

    ################################################################
    # EyeLink: .edf through edf2asc, then the .asc
    ################################################################
    @classmethod
    def fromEyelink(cls, edfFile, *, screen=None, cacheDirectory=None):
        """Data: An EyeLink .edf recording: converted to text with SR Research's edf2asc (pglEdf2asc, kept in a cache by the file's
        contents), then read (fromAsc)."""
        from .pglExternalTools import pglEdf2asc

        ascFile = pglEdf2asc().convert(edfFile, cacheDirectory=cacheDirectory)
        if ascFile is None: raise RuntimeError(f"{edfFile} could not be converted with edf2asc (see the warning above).")
        recording = cls.fromAsc(ascFile, screen=screen)
        recording.info["file"] = str(edfFile)
        return recording

    # ==============================================================
    @classmethod
    def fromAsc(cls, ascFile, *, screen=None):
        """Data: An EyeLink recording converted to text (.asc, edf2asc): its samples, the events EyeLink's parser marked (EFIX,
        ESACC, EBLINK), messages, calibrations and validations, on the experiment's clock (clockSync)."""
        import io
        import re

        import pandas as pd

        with open(ascFile, encoding="latin-1") as stream: lines = stream.read().split("\n")
        header, messages, events, samplesConfig = [], [], [], None
        sampleBlocks, current = [], None
        for line in lines:
            if not line: continue
            first = line[0]
            if first.isdigit():
                if current is not None: current["lines"].append(line)
                continue
            parts = line.split()
            if not parts: continue
            word = parts[0]
            if word == "MSG":
                pieces = line.split(None, 2)
                if len(pieces) == 3:
                    try: messages.append((float(pieces[1]) / 1000.0, pieces[2].strip()))
                    except ValueError: pass
            elif word in ("EFIX", "ESACC", "EBLINK"):
                events.append(parts)
            elif word == "START":
                current = {"start": float(parts[1]) / 1000.0, "lines": [], "config": None}
                sampleBlocks.append(current)
            elif word == "END":
                if current is not None: current["end"] = float(parts[1]) / 1000.0
                current = None
            elif word == "SAMPLES":
                samplesConfig = parts
                if current is not None: current["config"] = parts
            elif line.startswith("**"):
                header.append(line[2:].strip())

        # the experiment's clock, from pgl's messages
        messageTable = pd.DataFrame({"trackerTime": [time for time, _ in messages], "text": [message for _, message in messages]})
        clock = cls.clockSync(messageTable)
        if clock is None: pglMessages.warning(f"{ascFile}: no pgl messages give the experiment's time, so times are the tracker's (getSecs is NaN).", level=1)
        def toPgl(trackerTimes): return clock["offset"] + clock["slope"] * np.asarray(trackerTimes, dtype=float) if clock else np.full(np.shape(trackerTimes), np.nan)
        screen = cls.screenFromMessages(messageTable["text"], screen)
        gazeCoords = next((message for message in messageTable["text"] if message.startswith("GAZE_COORDS")), None)
        if screen is None and gazeCoords is not None:
            pglMessages.warning(f"{ascFile}: the screen's size in degrees is unknown (no pgl start message), so gaze is not in degrees.", level=1)

        # the samples of each recording block: time, then x, y, pupil for each eye
        frames, eyesSeen, rates = [], [], []
        for block in sampleBlocks:
            config = block["config"] or samplesConfig or []
            eyes = [eye for eye in ("LEFT", "RIGHT") if eye in config]
            if "RATE" in config:
                try: rates.append(float(config[config.index("RATE") + 1]))
                except (IndexError, ValueError): pass
            if not block["lines"] or not eyes: continue
            names = ["trackerTime"] + [f"{kind}{eye.capitalize()}Pixels" if kind != "pupil" else f"pupil{eye.capitalize()}" for eye in eyes for kind in ("x", "y", "pupil")]
            frame = pd.read_csv(io.StringIO("\n".join(block["lines"])), sep=r"\s+", header=None, usecols=range(len(names)), names=names, na_values=["."], engine="c")
            frame["trackerTime"] = frame["trackerTime"] / 1000.0
            for eye in eyes:
                name = eye.capitalize()
                frame[f"x{name}"], frame[f"y{name}"] = cls.pixelsToDegrees(frame.pop(f"x{name}Pixels"), frame.pop(f"y{name}Pixels"), screen)
                # a pupil of 0 is the eye lost
                frame[f"pupil{name}"] = frame[f"pupil{name}"].where(frame[f"pupil{name}"] > 0)
            frames.append(frame)
            eyesSeen += [eye.lower() for eye in eyes if eye.lower() not in eyesSeen]
        samples = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame({"trackerTime": []})
        for eye in eyesSeen:
            for kind in ("x", "y", "pupil"):
                if f"{kind}{eye.capitalize()}" not in samples: samples[f"{kind}{eye.capitalize()}"] = np.nan
        samples.insert(1, "getSecs", toPgl(samples["trackerTime"]))

        # the events EyeLink's parser marked
        rows = []
        for parts in events:
            word, eye = parts[0], "left" if parts[1] == "L" else "right"
            values = [float(value) if value not in (".", "") else np.nan for value in parts[2:]]
            row = {"type": pglEyeEvents.typeOf("EyeLink", word), "label": word, "detector": "EyeLink", "eye": eye, "trackerStart": values[0] / 1000.0, "trackerEnd": values[1] / 1000.0}
            # durations count both end samples (end - start + 1 ms)
            row["duration"] = values[2] / 1000.0 if len(values) > 2 else np.nan
            if word == "EFIX" and len(values) >= 6:
                (row["meanX"],), (row["meanY"],) = [np.atleast_1d(value) for value in cls.pixelsToDegrees([values[3]], [values[4]], screen)]
                row["meanPupil"] = values[5]
                row["startX"], row["startY"], row["endX"], row["endY"] = row["meanX"], row["meanY"], row["meanX"], row["meanY"]
                row["amplitude"] = 0.0
            elif word == "ESACC" and len(values) >= 9:
                (startX, endX), (startY, endY) = cls.pixelsToDegrees([values[3], values[5]], [values[4], values[6]], screen)
                # amplitude and peak velocity as EyeLink measured them (with its own pixels per degree at each point)
                row.update(startX=startX, startY=startY, endX=endX, endY=endY, amplitude=values[7], peakVelocity=values[8] if len(values) > 8 else np.nan)
            rows.append(row)
        events = pd.DataFrame(rows)
        if len(events):
            events["getSecs"], events["endSecs"] = toPgl(events.pop("trackerStart")), toPgl(events.pop("trackerEnd"))
            # EyeLink wraps every blink in a saccade (the pupil lost and found again): its times are right, but not its positions,
            # amplitude or velocity, so it is marked withBlink (as SR Research advises)
            blinks = events[events["type"] == "blink"]
            if len(blinks) and (events["type"] == "saccade").any():
                saccades = events.index[events["type"] == "saccade"]
                for eye, eyeBlinks in blinks.groupby("eye"):
                    starts, ends = eyeBlinks["getSecs"].to_numpy(), eyeBlinks["endSecs"].to_numpy()
                    mine = saccades[events.loc[saccades, "eye"] == eye]
                    position = np.searchsorted(starts, events.loc[mine, "endSecs"].to_numpy(), side="right") - 1
                    valid = position >= 0
                    inside = np.zeros(len(mine), dtype=bool)
                    inside[valid] = ends[position[valid]] >= events.loc[mine, "getSecs"].to_numpy()[valid]
                    events.loc[mine[inside], "withBlink"] = True
        events = pglEyeEvents.table(events)

        # what the file says about the tracker, its calibrations and validations
        recordConfig = next((message.split() for message in messageTable["text"] if message.startswith("RECCFG")), None)
        validations = []
        for messageTime, message in zip(messageTable["trackerTime"], messageTable["text"]):
            match = re.search(r"!CAL VALIDATION (\S+) (\S+) (\S+)\s+(\S+) ERROR ([\d.]+) avg\. ([\d.]+) max\s+OFFSET ([\d.]+) deg", message)
            if match:
                validations.append({"getSecs": float(toPgl([messageTime])[0]), "points": match.group(1), "eye": match.group(3).lower(), "quality": match.group(4),
                                    "errorAverage": float(match.group(5)), "errorMaximum": float(match.group(6)), "offset": float(match.group(7))})
        calibrations = [message for message in messageTable["text"] if message.startswith("!CAL") and "CALIBRATION" in message and "VALIDATION" not in message]
        info = {
            "tracker": "EyeLink", "model": next((line for line in header if line.startswith("EYELINK")), next((line.split(":", 1)[1].strip() for line in header if line.startswith("VERSION:")), None)), "file": str(ascFile),
            "recordingDate": next((line.split(":", 1)[1].strip() for line in header if line.startswith("DATE:")), None),
            "sampleRate": float(np.median(rates)) if rates else (float(recordConfig[2]) if recordConfig and len(recordConfig) > 2 else None),
            "eyes": eyesSeen, "screen": screen, "clock": clock, "eventDetector": "EyeLink",
            "blocks": [[float(toPgl([block["start"]])[0]), float(toPgl([block.get("end", block["start"])])[0])] for block in sampleBlocks],
            "trackingMode": recordConfig[1] if recordConfig and len(recordConfig) > 1 else None,
            "calibrations": calibrations, "validations": validations, "header": header,
        }
        return cls(samples, events, cls._messageTable(messageTable["trackerTime"], messageTable["text"], clock), info)

    ################################################################
    # pglTestEyeTracker: samples already on pgl's clock, in degrees
    ################################################################
    @classmethod
    def fromTestEyeTracker(cls, npzFile, *, screen=None):
        """Data: A recording of pglTestEyeTracker (.npz): its samples and messages are already in degrees and on the experiment's clock.
        It marks no events (run an event detector, e.g. pglActionsEye.eyeREMoDNaV)."""
        import json

        import pandas as pd

        with np.load(npzFile, allow_pickle=False) as stored:
            values = stored["samples"]
            channels = [str(name) for name in stored["sampleChannels"]]
            messageTimes, messageTexts = stored["messageTimes"], [str(text) for text in stored["messageTexts"]]
            metadata = json.loads(str(stored["metadata"]))
        columns = {name: values[:, index] for index, name in enumerate(channels)}
        times = columns.get("time", np.zeros(0))
        samples = pd.DataFrame({"trackerTime": times, "getSecs": times, "xLeft": columns.get("xLeft"), "yLeft": columns.get("yLeft"), "pupilLeft": columns.get("pupil"),
                                "xRight": columns.get("xRight"), "yRight": columns.get("yRight"), "pupilRight": columns.get("pupil")})
        clock = {"method": "the same clock (pgl.getSecs)", "nPairs": 0, "slope": 1.0, "offset": 0.0, "maxResidualMs": 0.0}
        settings = metadata.get("settings") or {}
        rate = float(len(times) - 1) / float(times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else None
        info = {"tracker": "TestEyeTracker", "model": "pglTestEyeTracker (simulated)", "file": str(npzFile), "recordingDate": None,
                "sampleRate": float(settings.get("sampleRate") or rate or 0) or None, "eyes": ["left", "right"], "screen": cls.screenFromMessages(messageTexts, screen), "clock": clock,
                "eventDetector": None, "blocks": [[float(times[0]), float(times[-1])]] if len(times) else [], "trackingMode": "simulated",
                "calibrations": [], "validations": [{"getSecs": None, "points": len(metadata.get("calibrationResults") or []), "eye": "both", "quality": None,
                                                     "errorAverage": float(np.mean([result["error"] for result in metadata.get("calibrationResults") or [] if not result.get("skipped")] or [np.nan])), "errorMaximum": None, "offset": None}]
                if metadata.get("calibrationResults") else [], "header": []}
        return cls(samples, pglEyeEvents.table(), cls._messageTable(messageTimes, messageTexts, clock), info)

    ################################################################
    # TRACKPixx3: the samples and flags saved as .csv
    ################################################################
    @classmethod
    def fromTrackPixx(cls, csvFile, *, screen=None):
        """Data: A TRACKPixx3 recording (.csv, as pglTrackPixx3 saves it): samples (eye positions in pixels from the screen's center,
        upward positive, as VPixx reports them) and its online fixation, saccade and blink flags as events. Its clock is the
        VPixx device's, which pgl does not yet put on the experiment's (getSecs is NaN): times are the tracker's."""
        import pandas as pd

        table = pd.read_csv(csvFile)
        times = table["TimeTag"].to_numpy(dtype=float)
        samples = pd.DataFrame({"trackerTime": times, "getSecs": np.full(len(times), np.nan)})
        for eye in ("Left", "Right"):
            x, y = table[f"{eye}EyeX"].to_numpy(dtype=float), table[f"{eye}EyeY"].to_numpy(dtype=float)
            if screen:
                x, y = x * screen["widthDegrees"] / screen["widthPixels"], y * screen["heightDegrees"] / screen["heightPixels"]
            else:
                x, y = np.full(len(times), np.nan), np.full(len(times), np.nan)
            lost = table[f"{eye}Blink"].to_numpy() > 0
            samples[f"x{eye}"], samples[f"y{eye}"] = np.where(lost, np.nan, x), np.where(lost, np.nan, y)
            samples[f"pupil{eye}"] = np.where(lost, np.nan, table[f"{eye}PupilDiameter"].to_numpy(dtype=float))
        # each run of a flag is an event, on the tracker's clock
        rows = []
        for eye in ("Left", "Right"):
            for column, label in ((f"{eye}EyeFixationFlag", "fixationFlag"), (f"{eye}EyeSaccadeFlag", "saccadeFlag"), (f"{eye}Blink", "blinkFlag")):
                if column not in table: continue
                flag = np.r_[False, table[column].to_numpy() > 0, False]
                starts, ends = np.flatnonzero(~flag[:-1] & flag[1:]), np.flatnonzero(flag[:-1] & ~flag[1:]) - 1
                for start, end in zip(starts, ends):
                    row = {"type": pglEyeEvents.typeOf("TrackPixx", label), "label": label, "detector": "TrackPixx", "eye": eye.lower(), "getSecs": times[start], "endSecs": times[end],
                           "startX": samples[f"x{eye}"].iloc[start], "startY": samples[f"y{eye}"].iloc[start], "endX": samples[f"x{eye}"].iloc[end], "endY": samples[f"y{eye}"].iloc[end]}
                    if label == "fixationFlag":
                        row.update(meanX=np.nanmean(samples[f"x{eye}"].iloc[start:end + 1]), meanY=np.nanmean(samples[f"y{eye}"].iloc[start:end + 1]), amplitude=0.0)
                    rows.append(row)
        info = {"tracker": "TrackPixx", "model": "VPixx TRACKPixx3", "file": str(csvFile), "recordingDate": None,
                "sampleRate": float(round(1.0 / np.median(np.diff(times)))) if len(times) > 1 else None, "eyes": ["left", "right"], "screen": screen,
                "clock": None, "eventDetector": "TrackPixx", "blocks": [[np.nan, np.nan]], "trackingMode": None, "calibrations": [], "validations": [], "header": []}
        pglMessages.warning(f"{csvFile}: TRACKPixx3 times are on the VPixx device's clock, not yet put on the experiment's: trial and segment times are not known for it.", level=1)
        return cls(samples, pglEyeEvents.table(rows), cls._messageTable([], [], None), info)

    ################################################################
    # What one eye's gaze is, on a regular time grid
    ################################################################
    def regularGaze(self, eye=None):
        """One eye's gaze on a regular grid of times (sampleRate), as event detectors need it: (trackerTime (n,), x (n,), y (n,) in
        degrees, the eye used). Times are on the tracker's clock, whose samples fall on the grid (toGetSecs puts them on the
        experiment's); irregular samples (pglTestEyeTracker's) are interpolated onto it. Gaps between recording blocks, and lost
        samples, are NaN. eye: "left", "right", "average" (of both, where both are tracked), or None (the one recorded, or with
        both, the one with fewer lost samples)."""
        samples, rate = self.samples, self.info.get("sampleRate")
        if not rate or not len(samples): raise ValueError("The recording has no samples, or no known sample rate.")
        eyes = self.eyes
        if eye is None:
            eye = eyes[0] if len(eyes) == 1 else min(eyes, key=lambda name: samples[f"x{name.capitalize()}"].isna().mean())
        if eye == "average":
            x = samples[[f"x{name.capitalize()}" for name in eyes]].mean(axis=1, skipna=False).to_numpy()
            y = samples[[f"y{name.capitalize()}" for name in eyes]].mean(axis=1, skipna=False).to_numpy()
        elif eye in eyes:
            x, y = samples[f"x{eye.capitalize()}"].to_numpy(dtype=float), samples[f"y{eye.capitalize()}"].to_numpy(dtype=float)
        else:
            raise ValueError(f"eye is {eye!r}, but the recording has the {' and '.join(eyes)} eye{'s' if len(eyes) > 1 else ''} (or use 'average' or None).")
        times = samples["trackerTime"].to_numpy(dtype=float)
        step = 1.0 / rate
        grid = times[0] + step * np.arange(int(np.floor((times[-1] - times[0]) / step + 0.5)) + 1)
        index = np.rint((times - times[0]) / step).astype(np.int64)
        offGrid = np.abs(times - grid[np.clip(index, 0, len(grid) - 1)]) > step * 0.25
        if offGrid.mean() < 0.01:
            # a tracker's own samples fall on the grid
            gridX, gridY = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
            keep = (index >= 0) & (index < len(grid)) & ~offGrid
            gridX[index[keep]], gridY[index[keep]] = x[keep], y[keep]
        else:
            # irregular samples: interpolated onto the grid, across gaps of up to 3 samples
            valid = np.isfinite(x) & np.isfinite(y)
            gridX, gridY = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
            if valid.sum() >= 2:
                known = times[valid]
                gridX, gridY = np.interp(grid, known, x[valid]), np.interp(grid, known, y[valid])
                after = np.clip(np.searchsorted(known, grid), 1, len(known) - 1)
                gap = known[after] - known[after - 1]
                outside = (grid < known[0]) | (grid > known[-1]) | (gap > 3 * step)
                gridX[outside], gridY[outside] = np.nan, np.nan
        return grid, gridX, gridY, eye

    # ==============================================================
    def toGetSecs(self, trackerTimes):
        """Times on the tracker's clock (s) put on the experiment's (pgl.getSecs), with the recording's clock (info["clock"]); NaN
        when it is not known."""
        clock = self.info.get("clock")
        trackerTimes = np.asarray(trackerTimes, dtype=float)
        return clock["offset"] + clock["slope"] * trackerTimes if clock else np.full(trackerTimes.shape, np.nan)


#################################################################
# Eye tracking of a session (session.eye)
#################################################################
class pglEye(pglHelp):
    """Eye tracking: the eye-tracking recordings of a session's runs (session.eye), read by run, trial, segment or time.

    Help order: Information, Traces, Events, Analysis, Figures

    Each run recorded with an eye tracker keeps the tracker's file
    (eyelink.edf, testeyetracker.npz, trackpixx.csv), read into one standard
    form (pglEyeRecording): gaze in degrees from the screen's center
    (rightward and upward positive) and pupil size, on the experiment's
    clock (pgl.getSecs, as the run's trials and events), and events in one
    vocabulary (pglEyeEvents: fixation, saccade, blink, smoothPursuit,
    postSaccadicOscillation, ...).

    Events come from the newest event-detection product that covers the
    run (e.g. pglActionsEye.eyeREMoDNaV), else from the tracker itself
    (EyeLink's parser); source="tracker" always gives the tracker's.
    Traces are always the recorded samples.

    Times: getSecs is the experiment's clock; experimentTime is seconds
    from the start of the run's first task (as getMovieShowings); trialTime
    and segmentTime are seconds into the trial and segment of the task
    running then (or of taskName, when given).

    Example:
        session.eye.print()
        saccades = session.eye.getEvents(0, "saccade")
        traces = session.eye.getTraces(0, trialNum=[3, 4])
    """

    # the kind of the products that replace a tracker's events (event detectors, e.g. pglActionsEye.eyeREMoDNaV)
    PRODUCT_KIND = "eyeEvents"

    # ==============================================================
    def __init__(self, session):
        import weakref

        self._session = weakref.ref(session)
        # each run's trials and segments (its tasks' starts), found once
        self._timelines = {}

    # ==============================================================
    def _getSession(self):
        session = self._session()
        if session is None: raise RuntimeError("The session this eye-tracking data belongs to is gone.")
        return session

    # ==============================================================
    def __repr__(self):
        runs = self.getRuns()
        return f"<pglEye: {len(runs)} run{'s' if len(runs) != 1 else ''} with eye tracking ({', '.join(str(run) for run in runs)})>"

    ################################################################
    # Information
    ################################################################
    def getRuns(self):
        """Information: The runs with eye tracking: their indices in session.runs."""
        return [index for index, run in enumerate(self._getSession().runs or []) if run._eyeTrackerFile() is not None]

    # ==============================================================
    def _run(self, runIndex):
        runs = self._getSession().runs or []
        if isinstance(runIndex, (np.integer,)): runIndex = int(runIndex)
        if type(runIndex) is not int or not 0 <= runIndex < len(runs): raise ValueError(f"runIndex must be one of the session's runs (0 through {len(runs) - 1}).")
        if runs[runIndex]._eyeTrackerFile() is None:
            raise ValueError(f"Run {runIndex} has no eye tracking (none of {', '.join(runs[runIndex]._eyeTrackerFiles)}). Runs with eye tracking: {self.getRuns()}.")
        return runs[runIndex]

    # ==============================================================
    def getRecording(self, runIndex):
        """Data: A run's eye-tracking recording as recorded (pglEyeRecording: samples, the tracker's events, messages and info), read
        from the tracker's file (an EyeLink .edf is converted with edf2asc, pglEdf2asc), with gaze put in degrees with the run's
        screen (pglRun.getScreen)."""
        run = self._run(runIndex)
        screen = run.getScreen()
        if screen is not None: screen = {key: screen[key] for key in ("widthPixels", "heightPixels", "widthDegrees", "heightDegrees")}
        return pglEyeRecording.read(run._localFile(run._eyeTrackerFile()), screen=screen)

    # ==============================================================
    def getInfo(self, runIndex, source="current"):
        """Information: What a run's eye tracking is, as a dict: tracker, model, file, recording date, sample rate, eyes, duration,
        samples, the share lost (e.g. blinks), screen, how its clock was put on the experiment's, calibrations and validations,
        and where its events come from (getEventSource) with how many of each type."""
        events = self.getEvents(runIndex, source=source, label=False)
        return {"runIndex": runIndex, **self.getRecording(runIndex).getInfo(), "events": self.getEventSource(runIndex, source=source),
                "eventCounts": {kind: int(count) for kind, count in events["type"].value_counts().items()} if len(events) else {}}

    # ==============================================================
    def print(self, runIndex=None):
        """Information: Print each run's eye tracking (or runIndex's): tracker, samples, eyes, how much was lost, calibration and the events."""
        runs = self.getRuns() if runIndex is None else [runIndex]
        pglMessages.printHeader("eye tracking")
        if not runs: pglMessages.print("No run has eye tracking.")
        for index in runs:
            try:
                for label, value in self.infoLines(self.getInfo(index)): pglMessages.print(f"{label:<22}: {value}")
            except Exception as error:
                pglMessages.print(f"Run {index}: could not be read ({pglMessages.formatError(error)})")
            pglMessages.print("")
        if runs:
            pglHelp.printCommands([('session.eye.getEvents(runIndex, "saccade")', "A run's events of one type (pglEyeEvents.print(): the types)"),
                                   ("session.eye.getTraces(runIndex, trialNum=3)", "Gaze and pupil samples of a trial, segment or time range"),
                                   ("session.eye.getRecording(runIndex)", "The recording as read from the tracker's file (pglEyeRecording)"),
                                   ("session.eye.display(runIndex)", "The standard plots of its events (main sequence, amplitudes, …)")], more="session.eye.getEvents")

    # ==============================================================
    @staticmethod
    def infoLines(info):
        """Information: getInfo (or pglEyeRecording.getInfo) as [(label, text)] for printing and the database viewer."""
        lines = ([("Run", info["runIndex"])] if "runIndex" in info else []) + [("Tracker", str(info["tracker"]) + (f" ({info['model']})" if info.get("model") else ""))]
        if info.get("recordingDate"): lines.append(("Recorded", info["recordingDate"]))
        if info.get("sampleRate"): lines.append(("Sample rate", f"{info['sampleRate']:g} Hz"))
        lines.append(("Eyes", " and ".join(info["eyes"]) or "unknown"))
        if info.get("durationSeconds") is not None: lines.append(("Duration", f"{info['durationSeconds'] / 60:.1f} min in {info['nBlocks']} recording block{'s' if info['nBlocks'] != 1 else ''}, {info['nSamples']:,} samples"))
        if info["lostFraction"]: lines.append(("Samples lost", ", ".join(f"{eye} {share * 100:.1f}%" for eye, share in info["lostFraction"].items()) + " (blinks, or the eye not found)"))
        screen = info.get("screen")
        if screen: lines.append(("Screen", f"{screen['widthPixels']:.0f} × {screen['heightPixels']:.0f} pixels, {screen['widthDegrees']:.1f}° × {screen['heightDegrees']:.1f}°"))
        clock = info.get("clock")
        lines.append(("Clock", "the tracker's own (not put on the experiment's)" if not clock else f"{clock['method']}" + (f": {clock['nPairs']} messages, within {clock['maxResidualMs']:.1f} ms" if clock.get("nPairs") else "")))
        for validation in info.get("validations") or []:
            if validation.get("errorAverage") is None or not np.isfinite(validation["errorAverage"]): continue
            eyes = "both eyes" if validation.get("eye") == "both" else f"{validation.get('eye')} eye"
            quality = f" ({validation['quality']})" if validation.get("quality") else ""
            maximum = f", maximum {validation['errorMaximum']:.2f}°" if validation.get("errorMaximum") is not None else ""
            lines.append(("Validation", f"{eyes}: average error {validation['errorAverage']:.2f}°{maximum}{quality}"))
        # a run's events come from its current source (getEventSource); a recording's alone are the tracker's
        lines.append(("Events from", info["events"]["description"] if info.get("events") else "the tracker"))
        if info["eventCounts"]: lines.append(("Events", ", ".join(f"{count:,} {kind}" for kind, count in info["eventCounts"].items())))
        return lines

    ################################################################
    # Trials and segments: labelling times
    ################################################################
    def _timeline(self, runIndex, taskName):
        """A run's trial and segment starts, for its tasks (taskName: one task; None: every task, in turn as they ran):
        (trials [(taskName, trialNum, getSecs)], segments [(taskName, trialNum, segmentNum, getSecs)], origin: the start of the run's
        first task (getSecs), or None)."""
        run = self._run(runIndex)
        key = (runIndex, id(run))
        if key not in self._timelines:
            names = list(dict.fromkeys(str(name) for name in (getattr(run.experimentSettings, "tasks", None) or [])))
            timelines, origins, aliases = [], [], {}
            for name in names:
                found, origin = run._trialStarts([name])
                if not found: continue
                timelines += found
                origins.append(origin)
                # a task is labelled with its own name (task.settings.taskName), and also found by its name in the run's task list
                aliases[name] = found[0][0]
            trials = sorted(((name, trial, start) for name, starts, _ in timelines for trial, start in starts), key=lambda item: item[2])
            segments = sorted(((name, trial, segment, start) for name, _, starts in timelines for trial, segment, start in starts), key=lambda item: item[3])
            self._timelines[key] = (trials, segments, min(origins) if origins else None, aliases)
        trials, segments, origin, aliases = self._timelines[key]
        taskName = aliases.get(taskName, taskName)
        if taskName is not None:
            if not any(item[0] == taskName for item in trials):
                known = sorted({item[0] for item in trials})
                raise ValueError(f"taskName is {taskName!r}, which has no trials in run {runIndex} (its tasks with trials: {', '.join(known) or 'none'}).")
            trials, segments = [item for item in trials if item[0] == taskName], [item for item in segments if item[0] == taskName]
        return trials, segments, origin

    # ==============================================================
    @staticmethod
    def _label(frame, timeColumn, trials, segments, origin):
        """Add experimentTime, taskName, trialNum, trialTime, segmentNum, segmentTime to frame (rows timed by timeColumn, getSecs):
        each row belongs to the last trial started at or before its time (and the last segment of that trial). Before the first
        trial: taskName None, trialNum and segmentNum -1, trialTime and segmentTime NaN."""
        times = frame[timeColumn].to_numpy(dtype=float)
        frame["experimentTime"] = times - origin if origin is not None else np.nan
        # tasks as numbers (0: none), to compare quickly
        taskNumbers = {name: number + 1 for number, name in enumerate(dict.fromkeys([name for name, _, _ in trials] + [name for name, _, _, _ in segments]))}
        names = np.array([None] + [name for name, _, _ in trials], dtype=object)
        trialTasks = np.array([0] + [taskNumbers[name] for name, _, _ in trials], dtype=int)
        trialNums = np.array([-1] + [trial for _, trial, _ in trials], dtype=int)
        trialOnsets = np.array([np.nan] + [start for _, _, start in trials], dtype=float)
        # position 0 is "before any trial"
        position = np.searchsorted(trialOnsets[1:], times, side="right") if len(trials) else np.zeros(len(times), dtype=int)
        frame["taskName"], frame["trialNum"], frame["trialTime"] = names[position], trialNums[position], times - trialOnsets[position]
        segmentTasks = np.array([0] + [taskNumbers[name] for name, _, _, _ in segments], dtype=int)
        segmentTrials = np.array([-1] + [trial for _, trial, _, _ in segments], dtype=int)
        segmentNums = np.array([-1] + [segment for _, _, segment, _ in segments], dtype=int)
        segmentOnsets = np.array([np.nan] + [start for _, _, _, start in segments], dtype=float)
        segmentPosition = np.searchsorted(segmentOnsets[1:], times, side="right") if len(segments) else np.zeros(len(times), dtype=int)
        # a segment counts only within its own trial
        inTrial = (segmentPosition > 0) & (segmentTasks[segmentPosition] == trialTasks[position]) & (segmentTrials[segmentPosition] == trialNums[position])
        segmentPosition = np.where(inTrial, segmentPosition, 0)
        frame["segmentNum"], frame["segmentTime"] = segmentNums[segmentPosition], times - segmentOnsets[segmentPosition]
        return frame

    # ==============================================================
    @staticmethod
    def _select(frame, trialNum, segmentNum, startTime, endTime, timeColumn="experimentTime"):
        """The rows of frame in the trials (trialNum: one or a list), segments and experiment times (startTime to endTime) asked for."""
        keep = np.ones(len(frame), dtype=bool)
        if trialNum is not None: keep &= frame["trialNum"].isin(np.atleast_1d(trialNum)).to_numpy()
        if segmentNum is not None: keep &= frame["segmentNum"].isin(np.atleast_1d(segmentNum)).to_numpy()
        if startTime is not None: keep &= (frame[timeColumn] >= float(startTime)).to_numpy()
        if endTime is not None: keep &= (frame[timeColumn] < float(endTime)).to_numpy()
        return frame[keep].reset_index(drop=True)

    ################################################################
    # Traces
    ################################################################
    def getTraces(self, runIndex, *, taskName=None, trialNum=None, segmentNum=None, startTime=None, endTime=None, eye=None):
        """Traces: A run's gaze and pupil samples as recorded, one row per sample (a pandas DataFrame).

        Columns: getSecs (the experiment's clock), trackerTime (the
        tracker's), x, y (degrees from the screen's center, rightward and
        upward positive) and pupil for each eye (xLeft, yLeft, pupilLeft,
        xRight, ...; NaN where the eye was lost), experimentTime (s from the
        start of the run's first task), taskName, trialNum, trialTime (s into
        the trial), segmentNum, segmentTime (None, -1 and NaN before the
        first trial).

        Args:
            runIndex (int): the run (session.runs index)
            taskName (str): only this task's trials and segments label the
                samples (and trialNum, segmentNum select from them); None:
                each sample is labelled with the task running then (pass
                taskName with trialNum when the run has several tasks)
            trialNum (int or list): only these trials of taskName
            segmentNum (int or list): only these segments
            startTime, endTime (float): only samples from startTime up to
                (not including) endTime, in experimentTime (s)
            eye (str): "left" or "right" for one eye's columns only (as x,
                y, pupil); None: every eye recorded

        Example:
            traces = session.eye.getTraces(0, trialNum=5)
            traces.plot(x="trialTime", y=["xLeft", "yLeft"])
        """
        recording = self.getRecording(runIndex)
        frame = recording.samples.copy()
        if eye is not None:
            if eye not in recording.eyes: raise ValueError(f"eye is {eye!r}, but run {runIndex} recorded the {' and '.join(recording.eyes)} eye.")
            name = eye.capitalize()
            frame = frame[["trackerTime", "getSecs", f"x{name}", f"y{name}", f"pupil{name}"]].rename(columns={f"x{name}": "x", f"y{name}": "y", f"pupil{name}": "pupil"})
        trials, segments, origin = self._timeline(runIndex, taskName)
        frame = self._label(frame, "getSecs", trials, segments, origin)
        return self._select(frame, trialNum, segmentNum, startTime, endTime)

    ################################################################
    # Events: from the newest detection product, else the tracker
    ################################################################
    def _eventProducts(self, runIndex):
        """The committed event-detection products (PRODUCT_KIND) covering a run, newest first: [(productID, name)]."""
        from .pglPipeline import pglActionStatus

        found = []
        for entry in reversed(self._getSession().actionHistory or []):
            if entry.actionStatus != pglActionStatus.SUCCESS: continue
            for record in entry.actionProducts or []:
                if record.get("kind") != self.PRODUCT_KIND or record.get("recordStatus") != "committed": continue
                found.append((record["productID"], record.get("name")))
        covering = []
        for productID, name in found:
            product = self._getSession().getProduct(productID=productID)
            if product is not None and any(item.get("runIndex") == runIndex for item in (product.metadata or {}).get("runs") or []): covering.append((productID, name))
        return covering

    # ==============================================================
    def getEventSource(self, runIndex, source="current"):
        """Events: Where a run's events come from: {source ("product" or "tracker"), detector, productID, productName, description}.

        source: "current" (default): the newest event-detection product that
        covers the run (e.g. pglActionsEye.eyeREMoDNaV), else the tracker's
        own events; "tracker": the tracker's; or a product's ID.
        """
        recording = self.getRecording(runIndex)
        tracker = {"source": "tracker", "detector": recording.info.get("eventDetector"), "productID": None, "productName": None,
                   "description": f"the tracker ({recording.info.get('eventDetector')})" if recording.info.get("eventDetector") else "the tracker, which marked none (run an event detector, e.g. pglActionsEye.eyeREMoDNaV)"}
        if source == "tracker": return tracker
        products = self._eventProducts(runIndex)
        if source not in (None, "current"):
            products = [item for item in products if item[0] == source]
            if not products: raise ValueError(f"source is {source!r}, which is not an event-detection product covering run {runIndex} (use 'current', 'tracker', or one of: {[item[0] for item in self._eventProducts(runIndex)]}).")
        if not products: return tracker
        productID, name = products[0]
        product = self._getSession().getProduct(productID=productID)
        detector = (product.metadata or {}).get("detector")
        return {"source": "product", "detector": detector, "productID": productID, "productName": name, "description": f"product {name!r} ({detector})"}

    # ==============================================================
    def _productEvents(self, runIndex, productID):
        """A run's events from an event-detection product (its run's events table), recording that it was read (pglProductSelector)."""
        import pandas as pd

        from .pglPipeline import pglProductSelector

        product = pglProductSelector(productID=productID, kind=self.PRODUCT_KIND).resolve(self._getSession())
        record = next(item for item in product.metadata["runs"] if item["runIndex"] == runIndex)
        path = product.getFile(record["eventsRole"])
        if path is None: raise ValueError(f"The events of run {runIndex} in product {product.name!r} could not be retrieved.")
        return pglEyeEvents.table(pd.read_csv(path, sep="\t"))

    # ==============================================================
    def getEvents(self, runIndex=None, eventType=None, *, source="current", taskName=None, trialNum=None, segmentNum=None, startTime=None, endTime=None, eye=None, label=True):
        """Events: A run's eye-movement events, one row per event (a pandas DataFrame, pglEyeEvents.COLUMNS).

        Columns: runIndex, type (fixation, saccade, blink, smoothPursuit,
        postSaccadicOscillation, ...; pglEyeEvents.TYPES), label (the
        detector's name for it), detector, eye, getSecs and endSecs (start
        and end on the experiment's clock), duration (s), startX, startY,
        endX, endY (degrees), amplitude (deg), direction (deg: 0 rightward,
        90 upward), peakVelocity, meanVelocity, medianVelocity (deg/s),
        meanX, meanY, meanPupil, withBlink (saccades the tracker marked
        around a blink), and as getTraces, experimentTime, taskName,
        trialNum, trialTime, segmentNum, segmentTime of its start.

        Args:
            runIndex (int or list): the run(s); None: every run with eye tracking
            eventType (str or list): only these types (e.g. "saccade")
            source (str): "current" (default): the newest event-detection
                product covering the run, else the tracker's events;
                "tracker": the tracker's own; or a product's ID
                (getEventSource says which is used)
            taskName, trialNum, segmentNum, startTime, endTime: as getTraces
                (events starting in those trials, segments and times)
            eye (str): only this eye's events
            label (bool): False leaves out the trial and segment columns
                (quicker)

        Example:
            saccades = session.eye.getEvents(0, "saccade")
            saccades.plot.scatter(x="amplitude", y="peakVelocity", loglog=True)
        """
        import pandas as pd

        runIndices = self.getRuns() if runIndex is None else list(np.atleast_1d(runIndex))
        tables = []
        for index in runIndices:
            index = int(index)
            used = self.getEventSource(index, source=source)
            events = self._productEvents(index, used["productID"]) if used["source"] == "product" else self.getRecording(index).events.copy()
            events["runIndex"] = index
            if eventType is not None:
                unknown = set(np.atleast_1d(eventType)) - set(pglEyeEvents.TYPES)
                if unknown: raise ValueError(f"eventType {sorted(unknown)} is not one of {list(pglEyeEvents.TYPES)}.")
                events = events[events["type"].isin(np.atleast_1d(eventType))]
            if eye is not None: events = events[events["eye"] == eye]
            events = events.reset_index(drop=True)
            if label or any(value is not None for value in (trialNum, segmentNum, startTime, endTime)):
                trials, segments, origin = self._timeline(index, taskName)
                events = self._select(self._label(events, "getSecs", trials, segments, origin), trialNum, segmentNum, startTime, endTime)
            tables.append(events)
        if not tables: return pglEyeEvents.table()
        return pd.concat(tables, ignore_index=True) if len(tables) > 1 else tables[0]

    ################################################################
    # Analysis: the saccadic main sequence
    ################################################################
    # published main sequences of healthy adults, drawn for comparison on main-sequence plots. Peak velocity depends on the
    # tracker, its filtering and sampling, the direction of the saccade (horizontal is fastest) and age: a guide, not a cut-off.
    MAIN_SEQUENCE_NORMS = {
        # V = K·√A: K 114.5 ± 13.6 °/s per √deg (mean ± SD), 1058 adults aged 16-40, horizontal saccades of 1.5° and more, 1 kHz
        # infrared oculography: Bargary, Bosten, Goodbourn, Lawrance-Owen, Hogg & Mollon (2017) Vision Research 141:157-169.
        # Lebedev, Van Gelder & Tsui (1996, IOVS 37:2750) found this form alone held across amplitudes from 1.5 to 30°.
        "squareRoot": {"K": 114.5, "sd": 13.6, "minAmplitude": 1.5, "maxAmplitude": 30.0,
                       "reference": "Bargary et al. (2017) Vision Res 141:157", "short": "Bargary et al. 2017"},
        # V = Vmax·(1 − exp(−A/C)): the saturating exponential (Bahill, Clark & Stark, 1975, Math Biosci 24:191), with
        # Vmax 551 °/s and C 14° measured by Baloh, Sills, Kumley & Honrubia (1975) Neurology 25:1065
        "exponential": {"Vmax": 551.0, "C": 14.0, "reference": "Baloh et al. (1975) Neurology 25:1065", "short": "Baloh et al. 1975"},
        # duration D = intercept + slope·A: the extremes of 10 adults' linear fits over 4-20° (intercepts 20.3-30.4 ms, slopes
        # 2.22-3.37 ms/°, 1 kHz): Harwood, Mezey & Harris (1999) Journal of Neuroscience 19:9098
        "duration": {"lowIntercept": 20.3, "lowSlope": 2.22, "highIntercept": 30.4, "highSlope": 3.37, "minAmplitude": 4.0, "maxAmplitude": 20.0,
                     "reference": "Harwood et al. (1999) J Neurosci 19:9098", "short": "Harwood et al. 1999"},
    }

    # ==============================================================
    @staticmethod
    def saccadesForMainSequence(events, minAmplitude=0.2, maxAmplitude=None):
        """Analysis: The saccades of an event table fit for a main sequence: saccades (not around blinks) with finite amplitude and peak velocity,
        amplitude from minAmplitude (deg) to maxAmplitude, and a peak velocity under 1000°/s (faster is a tracker artifact)."""
        saccades = events[(events["type"] == "saccade") & ~events["withBlink"].astype(bool)]
        amplitude, velocity = saccades["amplitude"].to_numpy(dtype=float), saccades["peakVelocity"].to_numpy(dtype=float)
        keep = np.isfinite(amplitude) & np.isfinite(velocity) & (amplitude >= minAmplitude) & (velocity > 0) & (velocity < 1000)
        if maxAmplitude is not None: keep &= amplitude <= maxAmplitude
        return saccades[keep]

    # ==============================================================
    @staticmethod
    def fitMainSequence(amplitude, peakVelocity):
        """Analysis: Fit the saccadic main sequence (peak velocity against amplitude) the standard ways: the square root V = K · √A
        (K: the peak velocity of a 1° saccade, compared with healthy adults' in MAIN_SEQUENCE_NORMS; Lebedev et al., 1996; Bargary
        et al., 2017; fitted on log axes), the saturating exponential V = Vmax · (1 − exp(−A / C)) (Bahill, Clark & Stark, 1975) and the power law
        V = K · A^L (fitted on log axes). The square root is fitted to saccades of 1.5 to 30° (where it holds), when there are 5.

        Returns {"squareRoot": {"K", "rmse", "zScore", "n"}, "exponential": {"Vmax", "C", "rmse"}, "power": {"K", "L", "rmse"}, "n"}
        (rmse in deg/s; zScore: K against healthy adults'), or None for fewer than 5 saccades."""
        from scipy.optimize import curve_fit

        amplitude, peakVelocity = np.asarray(amplitude, dtype=float), np.asarray(peakVelocity, dtype=float)
        keep = np.isfinite(amplitude) & np.isfinite(peakVelocity) & (amplitude > 0) & (peakVelocity > 0)
        amplitude, peakVelocity = amplitude[keep], peakVelocity[keep]
        if len(amplitude) < 5: return None
        result = {"n": int(len(amplitude))}
        norms = pglEye.MAIN_SEQUENCE_NORMS["squareRoot"]
        inRange = (amplitude >= norms["minAmplitude"]) & (amplitude <= norms["maxAmplitude"])
        if inRange.sum() < 5: inRange = np.ones(len(amplitude), dtype=bool)
        root = np.sqrt(amplitude[inRange])
        # fitted on log axes (the geometric mean of V/√A), as the scatter is proportional to the velocity
        K = float(np.exp(np.mean(np.log(peakVelocity[inRange] / root))))
        result["squareRoot"] = {"K": K, "rmse": float(np.sqrt(np.mean((peakVelocity[inRange] - K * root) ** 2))), "zScore": (K - norms["K"]) / norms["sd"], "n": int(inRange.sum())}
        L, logK = np.polyfit(np.log(amplitude), np.log(peakVelocity), 1)
        power = np.exp(logK) * amplitude ** L
        result["power"] = {"K": float(np.exp(logK)), "L": float(L), "rmse": float(np.sqrt(np.mean((peakVelocity - power) ** 2)))}
        try:
            (vmax, c), _ = curve_fit(lambda a, vmax, c: vmax * (1 - np.exp(-a / c)), amplitude, peakVelocity, p0=(max(500.0, peakVelocity.max()), 10.0), bounds=([1.0, 0.05], [5000.0, 200.0]), maxfev=10000)
            exponential = vmax * (1 - np.exp(-amplitude / c))
            result["exponential"] = {"Vmax": float(vmax), "C": float(c), "rmse": float(np.sqrt(np.mean((peakVelocity - exponential) ** 2)))}
        except Exception:
            result["exponential"] = None
        return result

    ################################################################
    # Figures
    ################################################################
    # colors of the plots (readable on a white background)
    COLORS = {"data": "#3b7ddd", "fixation": "#2a9d55", "median": "#e08e0b", "squareRoot": "#e08e0b", "exponential": "#d62728", "power": "#8a63c9", "norm": "#8c8c8c"}

    # ==============================================================
    def summaryFigure(self, runIndex, source="current", fig=None, columns=3):
        """Figures: Draw the standard plots of a run's eye tracking into one figure (fig, or a new one), and return it: the saccades'
        amplitudes, their directions (a polar histogram), fixation durations, the main sequence (peak velocity against amplitude,
        fitted, with the range of healthy adults) and saccade duration against amplitude (with healthy adults' range). Events come
        from source (getEvents). columns: 3 (two rows) or 1 (one plot below another, the main sequence first, as the database
        viewer's Eye tracking view shows them, at any width of its pane)."""
        import matplotlib.pyplot as plt

        if columns not in (1, 3): raise ValueError("columns must be 1 or 3.")
        events = self.getEvents(runIndex, source=source, label=False)
        detector = self.getEventSource(runIndex, source=source).get("detector") or "the tracker"
        saccades = events[(events["type"] == "saccade") & ~events["withBlink"].astype(bool)]
        fixations = events[events["type"] == "fixation"]
        if columns == 3:
            figure = fig if fig is not None else plt.figure(figsize=(15, 9.5))
            grid = figure.add_gridspec(2, 3, height_ratios=(1, 1.25), hspace=0.38, wspace=0.28, top=0.88, bottom=0.07, left=0.06, right=0.97)
            places = {"amplitudes": grid[0, 0], "directions": grid[0, 1], "fixations": grid[0, 2], "mainSequence": grid[1, 0:2], "durations": grid[1, 2]}
        else:
            figure = fig if fig is not None else plt.figure(figsize=(8, 25))
            # margins fitted to the figure's size whenever it is drawn (the viewer's pane can be narrow or wide)
            figure.set_layout_engine("constrained", h_pad=0.15)
            grid = figure.add_gridspec(5, 1, height_ratios=(1.5, 1, 1.2, 1, 1))
            places = {"mainSequence": grid[0], "amplitudes": grid[1], "directions": grid[2], "durations": grid[3], "fixations": grid[4]}
        self.plotMainSequence(figure.add_subplot(places["mainSequence"]), saccades)
        self.plotAmplitudes(figure.add_subplot(places["amplitudes"]), saccades)
        self.plotDirections(figure.add_subplot(places["directions"], projection="polar"), saccades)
        self.plotDurations(figure.add_subplot(places["durations"]), saccades)
        self.plotFixationDurations(figure.add_subplot(places["fixations"]), fixations)
        figure.suptitle(f"Run {runIndex}: eye-movement events from {detector}", fontsize=12)
        return figure

    # ==============================================================
    @classmethod
    def _histogram(cls, axes, values, color, unitText, xLabel, yLabel, title):
        """A histogram of values (up to their 99th percentile) with its median marked."""
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        axes.set_xlabel(xLabel)
        axes.set_ylabel(yLabel)
        axes.set_title(title, fontsize=10)
        if not len(values):
            axes.text(0.5, 0.5, "None", transform=axes.transAxes, ha="center", va="center", color=cls.COLORS["norm"])
            return
        top = float(np.percentile(values, 99))
        axes.hist(values[values <= top], bins=min(60, max(10, len(values) // 15)), color=color)
        median = float(np.median(values))
        axes.axvline(median, color=cls.COLORS["median"], linewidth=1.4)
        axes.annotate(f"median {median:.3g} {unitText}", xy=(median, 1), xycoords=("data", "axes fraction"), xytext=(4, -14), textcoords="offset points", color=cls.COLORS["median"], fontsize=9)

    # ==============================================================
    @classmethod
    def plotAmplitudes(cls, axes, saccades):
        """Figures: A histogram of saccade amplitudes (an event table's saccades) into axes."""
        cls._histogram(axes, saccades["amplitude"], cls.COLORS["data"], "°", "Saccade amplitude (deg)", "Number of saccades (count)", f"Saccade amplitudes ({len(saccades):,} saccades)")

    # ==============================================================
    @classmethod
    def plotFixationDurations(cls, axes, fixations):
        """Figures: A histogram of fixation durations (an event table's fixations) into axes."""
        cls._histogram(axes, fixations["duration"] * 1000, cls.COLORS["fixation"], "ms", "Fixation duration (ms)", "Number of fixations (count)", f"Fixation durations ({len(fixations):,} fixations)")

    # ==============================================================
    @classmethod
    def plotDirections(cls, axes, saccades):
        """Figures: A polar histogram of saccade directions (0° rightward, 90° upward) into polar axes."""
        direction = np.radians(saccades["direction"].to_numpy(dtype=float))
        direction = direction[np.isfinite(direction)]
        counts, edges = np.histogram(direction, bins=36, range=(0, 2 * np.pi))
        axes.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=cls.COLORS["data"], edgecolor="white", linewidth=0.5)
        axes.set_theta_zero_location("E")
        axes.set_theta_direction(1)
        axes.set_rlabel_position(112)
        axes.set_xticks(np.radians([0, 90, 180, 270]), ["Right", "Up", "Left", "Down"])
        axes.set_title("Saccade directions\n(number of saccades per 10°)", fontsize=10, pad=12)

    # ==============================================================
    @classmethod
    def _logAxes(cls, axes):
        """Log axes with ticks written as plain numbers (0.1, 1, 10)."""
        from matplotlib.ticker import FuncFormatter, NullFormatter

        axes.set_xscale("log")
        axes.set_yscale("log")
        for axis in (axes.xaxis, axes.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            axis.set_minor_formatter(NullFormatter())

    # ==============================================================
    @classmethod
    def plotMainSequence(cls, axes, saccades):
        """Figures: Peak velocity against amplitude of saccades (an event table's) on log axes, into axes: with the fitted square
        root, exponential and power law (fitMainSequence) and the range of healthy adults (MAIN_SEQUENCE_NORMS). Returns the fit."""
        usable = cls.saccadesForMainSequence(saccades)
        amplitude, velocity = usable["amplitude"].to_numpy(dtype=float), usable["peakVelocity"].to_numpy(dtype=float)
        fit = cls.fitMainSequence(amplitude, velocity)
        axes.set_xlabel("Saccade amplitude (deg)")
        axes.set_ylabel("Peak velocity (deg/s)")
        axes.set_title("Main sequence", fontsize=10)
        if fit is None:
            axes.text(0.5, 0.5, "Fewer than 5 saccades with an amplitude and peak velocity", transform=axes.transAxes, ha="center", va="center", color=cls.COLORS["norm"])
            return None
        span = np.geomspace(max(0.1, amplitude.min() * 0.8), max(amplitude.max() * 1.2, 1.0), 200)
        cls._drawNorms(axes, span)
        axes.scatter(amplitude, velocity, s=7, color=cls.COLORS["data"], alpha=0.45, linewidths=0, label=f"Saccades (n={fit['n']:,})")
        parameters = fit["squareRoot"]
        axes.plot(span, parameters["K"] * np.sqrt(span), color=cls.COLORS["squareRoot"], linewidth=2, label=f"$V = {parameters['K']:.0f}\\sqrt{{A}}$ (z = {parameters['zScore']:+.1f} against healthy adults)")
        if fit.get("exponential"):
            parameters = fit["exponential"]
            axes.plot(span, parameters["Vmax"] * (1 - np.exp(-span / parameters["C"])), color=cls.COLORS["exponential"], linewidth=1.2, linestyle="--",
                      label=f"$V = {parameters['Vmax']:.0f}\\,(1 - e^{{-A/{parameters['C']:.1f}}})$")
        parameters = fit["power"]
        axes.plot(span, parameters["K"] * span ** parameters["L"], color=cls.COLORS["power"], linewidth=1.2, linestyle=":", label=f"$V = {parameters['K']:.0f}\\,A^{{{parameters['L']:.2f}}}$")
        cls._logAxes(axes)
        axes.legend(fontsize=8, loc="lower right", framealpha=0.9)
        return fit

    # ==============================================================
    @classmethod
    def plotDurations(cls, axes, saccades):
        """Figures: Saccade duration against amplitude (an event table's saccades) into axes, with the range of healthy adults
        (MAIN_SEQUENCE_NORMS["duration"])."""
        usable = cls.saccadesForMainSequence(saccades)
        amplitude, duration = usable["amplitude"].to_numpy(dtype=float), usable["duration"].to_numpy(dtype=float) * 1000
        axes.set_xlabel("Saccade amplitude (deg)")
        axes.set_ylabel("Saccade duration (ms)")
        axes.set_title("Saccade duration", fontsize=10)
        norms = cls.MAIN_SEQUENCE_NORMS["duration"]
        span = np.linspace(norms["minAmplitude"], norms["maxAmplitude"], 50)
        axes.fill_between(span, norms["lowIntercept"] + norms["lowSlope"] * span, norms["highIntercept"] + norms["highSlope"] * span, color=cls.COLORS["norm"], alpha=0.22, linewidth=0,
                          label=f"Healthy adults ({norms['short']})")
        keep = np.isfinite(amplitude) & np.isfinite(duration)
        axes.scatter(amplitude[keep], duration[keep], s=7, color=cls.COLORS["data"], alpha=0.45, linewidths=0, label=f"Saccades (n={int(keep.sum()):,})")
        if keep.sum() >= 5:
            slope, intercept = np.polyfit(amplitude[keep], duration[keep], 1)
            line = np.linspace(0, np.percentile(amplitude[keep], 99), 50)
            axes.plot(line, intercept + slope * line, color=cls.COLORS["squareRoot"], linewidth=1.8, label=f"$D = {intercept:.0f} + {slope:.1f}\\,A$ ms")
        axes.set_xlim(left=0)
        axes.set_ylim(bottom=0)
        axes.legend(fontsize=8, loc="upper left", framealpha=0.9)

    # ==============================================================
    @classmethod
    def _drawNorms(cls, axes, span):
        """Shade the range of healthy adults' main sequences (MAIN_SEQUENCE_NORMS: 95% of K in V = K·√A, over the amplitudes it
        was measured for) and draw their exponential (Baloh et al., 1975) over the same amplitudes."""
        norms = cls.MAIN_SEQUENCE_NORMS["squareRoot"]
        measured = span[(span >= norms["minAmplitude"]) & (span <= norms["maxAmplitude"])]
        if not len(measured): return
        low, high = (norms["K"] - 1.96 * norms["sd"]) * np.sqrt(measured), (norms["K"] + 1.96 * norms["sd"]) * np.sqrt(measured)
        axes.fill_between(measured, low, high, color=cls.COLORS["norm"], alpha=0.22, linewidth=0, label=f"Healthy adults, 95% ({norms['short']})")
        exponential = cls.MAIN_SEQUENCE_NORMS["exponential"]
        axes.plot(measured, exponential["Vmax"] * (1 - np.exp(-measured / exponential["C"])), color=cls.COLORS["norm"], linewidth=1, linestyle="-.", label=f"Healthy adults ({exponential['short']})")

    # ==============================================================
    def display(self, runIndex=None, source="current"):
        """Figures: Print and plot each run's (or runIndex's) eye tracking: print(), then summaryFigure."""
        import matplotlib.pyplot as plt

        for index in (self.getRuns() if runIndex is None else [runIndex]):
            self.print(index)
            self.summaryFigure(index, source=source)
            plt.show()
