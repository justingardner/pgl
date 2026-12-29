################################################################
#   filename: pglEyelink.py
#    purpose: Eyetracker class for using SR-Research Eyelink
#         by: JLG
#       date: August 26, 2025
################################################################

#############
# Import modules
#############
import sys, array
import numpy as np
from pynput import keyboard
from .pglEyeTracker import pglEyeTracker, pglEyePositionSample
from .pglKeyboardMouse import pglEventKeyboard
import socket
import os
import os
from datetime import datetime
from .pglMessages import pglMessages
try:
    import pylink
    _HAVE_PYLINK = True
except ImportError:
    pylink = None
    _HAVE_PYLINK = False
from .pglEyeTracker import pglEyeTrackerSettings
from traitlets import Enum, Float

# global variable to set print of debug messages
debugVerbose = False 

#############
# Eyelink settings
#############
class pglEyelinkSettings(pglEyeTrackerSettings):
    nEyelinkCalibrationPoints = Enum(values=[5,9,13],default_value=9,help='Number of points for calibration for Eyelink calibriation')
    eyelinkCalibrationProportion = Float(0.7, min=0.0, max=1.0, help='Proportion of screen over which to do calibration')
    
#############
# Eyelink class
#############
class pglEyelink(pglEyeTracker):
    """
    pglEyelink class for interfacing with SR-Research Eyelink.
    Based on example code: pygame_eyelink_display.py form pylink manual
    """

    def __init__(self, pgl=None, deviceType="Eyelink", eyelinkAddress="100.1.1.1", edfFilename="test.edf"):
        """
        Initialize the Eyelink device.
        """
        # call superclass constructor
        super().__init__(pgl, deviceType)
        self.isAvailable = False

        try:
            # get library
            if not _HAVE_PYLINK:
                pglMessages.warning(f"pylink is not installed. Please install it from SR-Research website to use Eyelink. Download with: pip install sr-research-pylink")
                return
        
            pglMessages.message(f"(pglEyelink) Attempting to connect to Eyelink at {eyelinkAddress}...")
        
            if not self.eyelinkIsAvailable(eyelinkAddress=eyelinkAddress):
                pglMessages.warning(f"No Eyelink found at {eyelinkAddress}.")
                self.eyelink = None
                return
            
            # create an eyelink instance
            try:
                self.eyelink = pylink.EyeLink(eyelinkAddress)
            except RuntimeError as e:
                pglMessages.warning(f"(pglEyelink) Error initializing Eyelink: {e}")
                self.eyelink = None
                return
            
            # open a data file
            self.edfFilename = ""
            if not self.openEDF(edfFilename):
                pglMessages.warning(f"Not recording to EDF file because of error opening file")
            
            # send over a command to let the tracker know the correct screen resolution
            if not self.pgl is None:
                screenCoordsCommand = f"screen_pixel_coords = 0 0 {self.pgl.screenWidth.pix-1} {self.pgl.screenHeight.pix-1}"
                self.eyelink.sendCommand(screenCoordsCommand)

                # setup our custom display so that the eyelink calls pgl functions
                # to display targets for calibration and validation
                pylink.closeGraphics()
                self.customDisplay = pglEyelinkCustomDisplay(self.pgl, self.eyelink)
                pylink.openGraphicsEx(self.customDisplay)
                
                pglMessages.message(f"(pglEyelink) Using pgl display for Eyelink calibration and validation.")
                self.isAvailable=True
        except Exception as e:
            pglMessages.warning(f"Could not initialize Eyelink: {e}")


    @staticmethod
    def eyelinkIsAvailable(eyelinkAddress="100.1.1.1", timeout=3.0):
        """Conservatively check host reachability without calling PyLink.

        Despite the historical method name, True means only that the
        configured IPv4 address answered a ping. It does not verify an
        EyeLink service or guarantee that subsequent SDK calls are safe.

        False prevents the constructor from entering the SDK. Hosts that
        block ICMP will therefore be skipped even if their SDK service works.

        Uses a bounded subprocess, not a background Python thread.
        """
        import ipaddress
        import math
        import shutil
        import subprocess
        import sys

        # Accept a numeric IPv4 address only: no DNS lookup, shell command,
        # SDK dummy mode, or user-supplied ping arguments.
        try:
            if not isinstance(eyelinkAddress, str): return False
            address = str(ipaddress.IPv4Address(eyelinkAddress))
            if isinstance(timeout, (bool, np.bool_)): return False
            timeout = float(timeout)
            if not math.isfinite(timeout) or timeout <= 0: return False
        except (TypeError, ValueError):
            return False

        # These ping arguments are supported on macOS and Linux.
        # Fail closed on platforms not covered by this implementation.
        if sys.platform != "darwin" and not sys.platform.startswith("linux"):
            return False

        pingPath = shutil.which("ping")
        if pingPath is None and sys.platform == "darwin":
            pingPath = shutil.which("/sbin/ping")
        if pingPath is None: return False

        try:
            result = subprocess.run(
                [pingPath, "-n", "-c", "1", address],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            )
            return result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            # subprocess.run kills and waits for its child on timeout.
            # No SDK connection attempt or background thread survives.
            return False

    def __del__(self):
        """Best-effort cleanup, including partially initialized objects.

        Python exception handling does not protect against native SDK crashes.
        An object skipped by the reachability gate has no tracker to call.
        """
        tracker = getattr(self, "eyelink", None)
        if tracker is None: return

        try:
            if tracker.isConnected():
                pglMessages.message("(pglEyelink) Closing connection to Eyelink.")
                tracker.close()
        except Exception:
            # Never propagate ordinary errors from a destructor, especially
            # during interpreter shutdown.
            pass

    def start(self, filename="PGL00000"):
        """Start eye tracking.

        Args:
            filename: Name of file on Eyelink to save data to
        """
        if self.eyelink is None:
            pglMessages.warning("Cannot start recording: Eyelink is not initialized",level=1)
            return

        if not self.edfFilename:
            pglMessages.warning(f"Data not being saved because openEDF has not been called",level=1)

        # start recording
        error = self.eyelink.startRecording(1,1,1,1)
        pylink.pumpDelay(100)

        # check for errors
        if error == 0:
            if self.eyelink.isRecording() == 0:
                # write a message so we can recover info about this session
                self.sendMessage(f"pgl: start date={datetime.now().strftime("%Y/%m/%d")}")
                self.sendMessage(f"pgl: start time={datetime.now().strftime("%H:%M:%S")}")
                self.sendMessage(f"pgl: start isoformat={datetime.now().isoformat()}")
                self.sendMessage(f"pgl: start getSecs={self.pgl.getSecs()}")
                self.sendMessage(f"pgl: start screenWidthPix={self.pgl.screenWidth.pix} screenHeightPix={self.pgl.screenHeight.pix} screenWidthDeg={self.pgl.screenWidth.deg} screenHeightDeg={self.pgl.screenHeight.deg}")

                pglMessages.message("Eye tracking started.")
            else:
                pglMessages.warning("Recording command sent but not confirmed",level=1)
        else:
            pglMessages.warning(f"Could not start recording. Error: {error}")

    def sendMessage(self, message):
        '''sendMessage'''
        if not self.edfFilename:
            pglMessages.warning(f"Could not send message {message}, openEDF must be used to initialize file")
            return
        else:
            #pglMessages.message(f"Sending message {message}")
            pass
        self.eyelink.sendMessage(message)

    def stop(self):
        """Stop eye tracking."""
        if self.eyelink is None:
            pglMessages.message("Cannot stop recording: Eyelink is not initialized")
            return False
        
        # Add small delay before stopping
        pylink.pumpDelay(100)
    
        # send stop time
        self.sendMessage(f"pgl: stop date={datetime.now().strftime("%Y/%m/%d")}")
        self.sendMessage(f"pgl: stop time={datetime.now().strftime("%H:%M:%S")}")
        self.sendMessage(f"pgl: stop isoformat={datetime.now().isoformat()}")
        self.sendMessage(f"pgl: stop getSecs={self.pgl.getSecs()}")

        # Stop recording
        self.eyelink.stopRecording()
    
        # Wait for stop to complete
        pylink.msecDelay(500)
    
        # Verify stopped
        if self.eyelink.isRecording() != 0:
            pglMessages.message("Eye tracking stopped.")
            return True
        else:
            pglMessages.warning("Still recording after stop command", level=1)
            return False    

    def openEDF(self, filename):
        """Open an EDF file on the Host PC.
    
        Args:
            filename (str): Name of file (max 8 chars, no extension needed)
    
        Returns:
            bool: True if file opened successfully, False otherwise.
        """
        # Ensure file name is valid (max 8 chars for DOS compatibility)
        filestem, fileext = os.path.splitext(filename)
        if len(filestem) > 8:
            pglMessages.warning(f"File name '{filename}' too long. Truncating to 8 chars.",level=1)
            filestem = filestem[:8]
        filename = filestem + ".edf"
    
        # Open file on Host PC
        try:
            error = self.eyelink.openDataFile(filename)
        
            if error == 0:
                pglMessages.message(f"Data file opened: {filename}")
                self.edfFilename = filename
                return True
            else:
                pglMessages.warning(f"Failed to open data file. Error: {error}")
                self.edfFilename = ""
                return False
            
        except Exception as e:
            pglMessages.warning(f"Exception opening file: {e}")
            self.edfFilename = filename
            return False
        
    def save(self, filename):
        """Stop recording, close the host EDF, and retrieve it locally.

        Returns True on success and False for reported stop/transfer failures.
        Unexpected SDK/filesystem exceptions propagate to the caller.
        """
        tracker = getattr(self, "eyelink", None)
        if tracker is None:
            pglMessages.warning("Cannot save EyeLink data: tracker is not initialized.")
            return False

        if not getattr(self, "edfFilename", ""):
            pglMessages.warning("Cannot save EyeLink data: no EDF filename is available.")
            return False

        # PyLink returns zero when recording is active.
        if tracker.isRecording() == 0:
            if not self.stop():
                pglMessages.warning("EyeLink recording did not stop; EDF transfer was not attempted.")
                return False

        # Close the host file before requesting transfer.
        pglMessages.message("Closing EyeLink data file...")
        tracker.closeDataFile()
        pylink.msecDelay(100)

        # Normalize the local filename and ensure its directory exists.
        filename = os.fspath(filename)
        filename = os.path.splitext(filename)[0] + ".edf"
        localDir = os.path.dirname(filename)
        if localDir: os.makedirs(localDir, exist_ok=True)

        pglMessages.message("Transferring EyeLink data file...")
        result = tracker.receiveDataFile(self.edfFilename, filename)

        if result <= 0:
            pglMessages.warning(f"EyeLink transfer failed. Error code: {result}")
            return False

        if not os.path.isfile(filename):
            pglMessages.warning(f"EyeLink reported a successful transfer, but {filename} was not found.")
            return False

        filesize = os.path.getsize(filename)
        if filesize <= 0:
            pglMessages.warning(f"EyeLink transferred an empty file: {filename}")
            return False

        pglMessages.message(f"Successfully saved: {filename} ({filesize} bytes)")
        return True
    
    def setCustomCalibrationPoints(self, margin=0.2, numPoints=9):
        """Set custom calibrtion points
        
        Args: 
            margin: Location relative to edge for targets (percent of screen)           
            numPoints: Number of calibration points (5, 9, or 13) 
        """
        if self.eyelink is None:
            pglMessages.warning("Eyelink is not initialized.",level=1)
            return
        
        # Set custom calibration targets based on screen size
        # Margin as percentage from edge (0.2 = 20% from edge)
        screenWidth = self.pgl.screenWidth.pix
        screenHeight = self.pgl.screenHeight.pix
        
        # Calculate calibration positions based on number of points
        # Default to 9-point calibration
        points = [
            (screenWidth//2, screenHeight//2),  # center
            (screenWidth//2, int(screenHeight * margin)),  # top
            (screenWidth//2, int(screenHeight * (1 - margin))),  # bottom
            (int(screenWidth * margin), screenHeight//2),  # left
            (int(screenWidth * (1 - margin)), screenHeight//2),  # right
            (int(screenWidth * margin), int(screenHeight * margin)),  # top-left
            (int(screenWidth * (1 - margin)), int(screenHeight * margin)),  # top-right
            (int(screenWidth * margin), int(screenHeight * (1 - margin))),  # bottom-left
            (int(screenWidth * (1 - margin)), int(screenHeight * (1 - margin))),  # bottom-right
        ]

        match numPoints:
            case 5:
                # Just use first 5 points
                points = points[:5]  
                self.eyelink.sendCommand("calibration_type = HV5")
            case 9:
                # Already set as default
                self.eyelink.sendCommand("calibration_type = HV9")
                pass
            case 13:
                # Add 4 mid-edge points to the 9-point layout
                points.extend([
                    (screenWidth//2, int(screenHeight * 0.5 * margin + screenHeight * 0.5 * 0.5)),  # top-mid
                    (screenWidth//2, int(screenHeight * 0.5 * (1 - margin) + screenHeight * 0.5 * 0.5)),  # bottom-mid
                    (int(screenWidth * 0.5 * margin + screenWidth * 0.5 * 0.5), screenHeight//2),  # left-mid
                    (int(screenWidth * 0.5 * (1 - margin) + screenWidth * 0.5 * 0.5), screenHeight//2),  # right-mid
                ])
                self.eyelink.sendCommand("calibration_type = HV13")
            case _:
                pglMessages.warning(f"{numPoints} points not supported, defaulting to 9",level=1)
                self.eyelink.sendCommand("calibration_type = HV9")
            
        # send the calibration targets
        calTargets = " ".join([f"{x},{y}" for x, y in points])
        self.eyelink.sendCommand(f"calibration_targets = {calTargets}")
        self.eyelink.sendCommand(f"validation_targets = {calTargets}")

    def calibrate(self):
        """Calibrate the eye tracker."""
        if self.eyelink is not None:
            # clear the jupyter notebook window
            print("#"*80)
            print("(pglEyelink:calibrate) Starting calibration routine")
            print("             Enter: Show camera image")
            print("             C: (C)alibrate V: (V)alidate")
            print("             0 or Q: (Q)uit calibration")
            print("#"*80)
            try:
                # Put tracker in offline mode before calibration
                self.eyelink.setOfflineMode()
            
                # Wait briefly for mode switch
                pylink.msecDelay(50)

                # get current eat codes
                k = self.pgl.devicesGetKeyboard()            
                eatKeys = k.eatKeyCodes

                # eat relevant keys
                self.pgl.setEatKeys(keyChars=['return', 'c', 'v', 'q', '0'])
                
                # Now do the setup
                self.eyelink.doTrackerSetup()

            except Exception as e:
                pglMessages.warning(f"Error during calibration: {e}")

            finally:
                # reset eatkeys
                self.pgl.setEatKeys(eatKeys)
  
        else:
            pglMessages.warning("Eyelink is not initialized.")
 
    def getEyePosition(self):
        '''
        Gets a sample of the current eye position.

        Returns:
            A dictionary with tuple values (x, y, pupilSize) for:
                'left': left eye
                'right': right eye
                'either': whichever eye has valid data; if both have valid
                        data, will be the average.

            If there is no valid eye position data, the value will be None.
            If an eye has valid x,y data but pupilSize is unavailable,
            pupilSize will be None.
        '''

        if not self.isAvailable:
            pglMessages.warning("Eyetracker is not available")
            return {'left': None, 'right': None, 'either': None}

        # Get sample from EyeLink.
        sample = self.eyelink.getNewestSample()

        if sample is None:
            return {'left': None, 'right': None, 'either': None}

        eyePositions = {
            'left': self._getEyePositionFromSample(sample, 'left'),
            'right': self._getEyePositionFromSample(sample, 'right')
        }

        # Add either eye position.
        return self._addEitherEyePosition(eyePositions)


    def _getEyePositionFromSample(self, sample, whichEye):
        '''
        Gets the eye position from a PyLink sample.

        Returns:
            A tuple (x, y, pupilSize), or None if no valid eye position
            data is available. If valid x,y data is available but pupilSize
            is not, pupilSize will be None.
        '''

        if whichEye == 'left':
            if not sample.isLeftSample():
                return None
            eye = sample.getLeftEye()

        elif whichEye == 'right':
            if not sample.isRightSample():
                return None
            eye = sample.getRightEye()

        else:
            raise ValueError("whichEye must be 'left' or 'right'")

        gaze = eye.getGaze()

        if gaze is None: return None

        # if we get a 0 pupil size then it has lost tracking so return None
        pupilSize = eye.getPupilSize()
        if pupilSize == 0: return None

        eyePositionSample = pglEyePositionSample(
            x=gaze[0],
            y=gaze[1], 
            pupilSize = pupilSize,
            whichEye = whichEye,
            pix2deg = self.pgl.pix2deg
        )

        return eyePositionSample

# define the custom display class for eyelink
if _HAVE_PYLINK:
    class pglEyelinkCustomDisplay(pylink.EyeLinkCustomDisplay):
        def __init__(self, pgl, eyelink=None):
            # init super class
            super().__init__()

            # if debug, will show print messages
            self.debug = debugVerbose
            # store pgl and eyelink instance
            self.pgl = pgl
            self._tracker = eyelink

            # Configure EyeLink camera image (maybe hallucinated by chatGPT)
            #self._tracker.sendCommand("draw_link_crosshairs = ON")

            # background and foreground colors
            self.backgroundColor = (0.5, 0.5, 0.5)
            self.foregroundColor = (0, 0, 0)
            # Make this target size about 1 degree
            self.targetSizePixels = round((self.pgl.xDeg2Pix + self.pgl.yDeg2Pix)/2)
            
            # sounds, Fix, Fix, fix to play sounds
            self.beepTarget = None
            self.beepDone = None
            self.beepError = None
            
            # size of the camera image, this is hard coded
            # here, but can be updated by system in callback
            # setup_image_display()
            self.cameraImageSize = (384, 320)
                
            # buffer to store camera image
            self.cameraImageBuffer = array.array('I')  
            
            # image palette; its indices are used to reconstruct the camera image
            self.imagePalette = []
            
            # title to be displayed below the camera image
            self.cameraImageTitle = ""
            
            # setup keymap
            self.keyMap = {
                'f1': pylink.F1_KEY,
                'f2': pylink.F2_KEY,
                'f3': pylink.F3_KEY,
                'f4': pylink.F4_KEY,
                'f5': pylink.F5_KEY,
                'f6': pylink.F6_KEY,
                'f7': pylink.F7_KEY,
                'f8': pylink.F8_KEY,
                'f9': pylink.F9_KEY,
                'f10': pylink.F10_KEY,
                'up': pylink.CURS_UP,
                'down': pylink.CURS_DOWN,
                'left': pylink.CURS_LEFT,
                'right': pylink.CURS_RIGHT,
                'page_up': pylink.PAGE_UP,
                'page_down': pylink.PAGE_DOWN,
                'delete': ord('\b'),
                'return': pylink.ENTER_KEY,
                'enter': pylink.ENTER_KEY,
                'space': ord(' '),
                'escape': pylink.ESC_KEY,
                'tab': ord('\t'),
                # Map q and 0 to ESC for quitting calibration
                'q': pylink.ESC_KEY,
                '0': pylink.ESC_KEY,
            }
            
        def __str__(self):
            """ overwrite __str__ """
            return "Using pglEyelinkCustomDisplay"
            
        def setup_cal_display(self):
            """ setup calibration/validation display. Docs say: This will be called just before we enter into the calibration or validation or drift correction mode. Any allocation per
                calibration or validation drift correction can be done here. Also, it is normal to clear the display in this call."""
            self.clear_cal_display()

        def exit_cal_display(self):
            """ exit calibration/validation display"""
            self.clear_cal_display()

        def record_abort_hide(self):
            """This function is called if abort of record.
                It is used to hide display from subject."""
            pass

        def setup_image_display(self, width, height):
            """ set up the camera image display
            return 1 to request high-resolution camera image. Docs say: It takes expected image size of the source image. This may be called repeatedly for same display. If this fails, It
            should return 1 if success and 0 otherwise. If 1 is returned, the tracker will send high-resolution images (if available) to the host. If 0 is returned, the tracker will send low-resolution images (if available) to the host."""
            
            # allocate buffer for camera image
            self.cameraImageSize = (width, height)
            # Fix, fix, fix: allocate4 cameaImageBuffer
            self.cameraImageBuffer = np.zeros((height, width, 3), dtype=np.float32)
            # clear display
            self.clear_cal_display()
            if self.debug: pglMessages.message("setup_image_display")
            return 1

        def image_title(self, text):
            """ show the camera image title
            target distance, and pupil/CR thresholds below the image. To prevent
            drawing glitches, we cache the image title and draw it with the camera
            image in the draw_image_line function instead"""
            self.cameraImageTitle = text

        def draw_image_line(self, width, line, totlines, buff):
            """ draw the camera image. docs say: This function is called with an array of bytes containing picture colors. The byte on pixels are just palette indexes.
                This index should be used against the palette created on the call to set_image_palette_hook(). The image
                is given line by line from top to bottom. It may be efficient to collect one full image and do a full blit of the entire
                image."""
                
            # add line to camera image buffer
            for iPixel in range(width):
                self.cameraImageBuffer[line,iPixel,:] = self.imagePalette[buff[iPixel]]
        
            # if last line, draw the full image
            if line == totlines-1:
                # clear display
                self.pgl.clearScreen(self.backgroundColor)
                # draw the camera image
                im = self.pgl.imageCreate(self.cameraImageBuffer[0:totlines,0:width])
                im.display()
                # draw the title below the image
                if self.cameraImageTitle:
                    # Draw title
                    self.pgl.text(self.cameraImageTitle,fontSize=10,color=(0,0,0),x=im.displayLeft+(im.displayRight-im.displayLeft)/2,y=im.displayTop+0.5)

                # TUrn this on - and maybe it draws cross hairs (might bave to set on the eye tracker computer)
                # right now, the coordinates need to be converted to work with draw_line
                #self.draw_cross_hair()

                # flush to screen
                self.pgl.flush()
                
        def set_image_palette(self, r, g, b):
            """ get the color palette for the camera image"""
            self.imagePalette = np.stack([r, g, b], axis=1)
        
        def erase_cal_target(self):
            """ erase the calibration target"""
            self.clear_cal_display()

        def draw_cal_target(self, x, y):
            """ draw the calibration target, i.e., a bull's eye"""
            
            if self.debug: pglMessages.message(f"Calibration target at ({x},{y})")

            # draw target as a filled circle with a cross
            self.pgl.circle(x=x, y=y, radius=self.targetSizePixels/2, color=self.foregroundColor, fill=True, units='pix')
            self.pgl.fixationCross(x=x, y=y, size=self.targetSizePixels, color=self.backgroundColor, units='pix')
            self.pgl.flush()
            
        def play_beep(self, beepid):
            """ play warning beeps if being requested"""
            pass

        def get_input_key(self):
            """ handle key input and send it over to the tracker"""
            keyboardEvents = []
            
            # poll for keyboard events
            events = self.pgl.poll()
            
            for event in events:
                if isinstance(event, pglEventKeyboard):
                    # Only process keydown events, ignore keyup
                    if event.eventType != 'keydown':
                        continue
                    
                    # Build modifier mask
                    modifier = 0
                    if event.shift: modifier |= 0x0001  # KMOD_LSHIFT
                    if event.ctrl:  modifier |= 0x0040  # KMOD_LCTRL
                    if event.alt:   modifier |= 0x0100  # KMOD_LALT
                    if event.cmd:   modifier |= 0x0400  # KMOD_LMETA (Mac Command key)
                      
                    # Use keyChar (the string), not key (the dictionary)
                    keyChar = event.keyChar
                    keyCode = event.keyCode
                    
                    if self.debug: pglMessages.message(f">>> Processing keydown: '{keyChar}' (code: {keyCode})")
                    
                    # Check if it's a special key in our map
                    if keyChar in self.keyMap:
                        pylinkKey = self.keyMap[keyChar]
                        if self.debug: pglMessages.message(f">>> Mapped special key '{keyChar}' -> {pylinkKey}")
                        keyboardEvents.append(pylink.KeyInput(pylinkKey, modifier))
                    
                    # Single character (letters, numbers, symbols)
                    elif keyChar and len(keyChar) == 1:
                        pylinkKey = ord(keyChar)
                        if self.debug: pglMessages.message(f">>> Single char '{keyChar}' -> {pylinkKey}")
                        keyboardEvents.append(pylink.KeyInput(pylinkKey, modifier))
                    
                    # Fallback to keyCode
                    elif keyCode is not None:
                        if self.debug: pglMessages.message(f">>> Using keyCode: {keyCode}")
                        keyboardEvents.append(pylink.KeyInput(keyCode, modifier))
                    
                    else:
                        if self.debug: pglMessages.message(f">>> Skipping unknown key")
            
            return keyboardEvents
        def draw_line(self, x1, y1, x2, y2, colorindex):
            """
              draw lines. Coordinate frame needs to be worked out - as this is called when  draw_cross_hair is
              run at the end of the image, but the coordinate frame appears to be centered on the center
              of the image because you get negative coordinates - the image size is stored in self.cameraImageSize as a tuple

            """
            pglMessages.message(f"line: {x1},{y1}->{x2},{y2}")
            self.pgl.line(x1, y1, x2, y2, self.getColorFromIndex(colorindex),units='pix')    
            
        def draw_lozenge(self, x, y, width, height, colorindex):
            """ draw the search limits with two lines and two arcs. Docs say this is never called
                so it has not been tested. """

            # Draw as a quad
            color = self.getColorFromIndex(colorindex)

            self.pgl.ellipse( x=x, y=y, width=width, height=height, color=color, fill=False, units='pix' )

        def get_mouse_state(self):
            """ get mouse position and states. Docs say this:
            This function should return the mouse location and the state at the time of call. ((x,y),state). At the moment we
            only care if the mouse is clicked or not. So, if clicked the state = 1, 0 otherwise. This function is only useful for
            EyeLink1000."""
            
            # Fix, fix, fix: get mouse position and state from pgl
            return((0,0),0)

        def clear_cal_display(self):
            """ clear the display"""
            self.pgl.clearScreen(self.backgroundColor)
            self.pgl.flush()
            

        def getColorFromIndex(self, colorindex):
            """ color scheme for different elements """
            if colorindex == pylink.CR_HAIR_COLOR:
                return (1, 1, 1)
            elif colorindex == pylink.PUPIL_HAIR_COLOR:
                return (1, 1, 1)
            elif colorindex == pylink.PUPIL_BOX_COLOR:
                return (0, 1, 0)
            elif colorindex == pylink.SEARCH_LIMIT_BOX_COLOR:
                return (1, 0, 0)
            elif colorindex == pylink.MOUSE_CURSOR_COLOR:
                return (1, 0, 0)
            else:
                return (0, 0, 0)

        def exit_image_display(self):
            """ exit the camera image display"""
            self.clear_cal_display()

        def alert_printf(self, msg):
            pglMessages.warning(msg, level=0)
