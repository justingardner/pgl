################################################################
#   filename: pglBase.py
#    purpose: Base module for the pgl psychophysics and experiment library
#         by: JLG
#       date: July 9, 2025
################################################################

#############
# Import modules
#############
from datetime import datetime
import glob
import inspect
import json
import platform, subprocess, random, string, os, time
from pprint import pprint
import sys
import numpy as np
from . import _pglComm as pglComm
from . import _resolution
from types import SimpleNamespace
import signal
import glob
import psutil
from pathlib import Path
from dataclasses import dataclass, field
from .pglSerialize import pglSerialize
import re
from .pglMessages import pglMessages
from .pglInfo import pglInfo
from importlib.metadata import version as _pkg_version, PackageNotFoundError
import functools

#############
# Main class
#############
class pglBase:
    ################################################################
    # Variables
    ################################################################
    _verbose = 1 # verbosity level, 0 = silent, 1 = normal, 2 = verbose
    macOSversion = None
    cpuInfo = None
    gpuInfo = None
    commandResults = None
    s = None  # socket connection to mglMetal application
    screenX = SimpleNamespace(pix = 0)
    screenY = SimpleNamespace(pix = 0)
    screenWidth = SimpleNamespace(pix = 0, cm = 0.0, deg = 0.0)
    screenHeight = SimpleNamespace(pix = 0, cm = 0.0, deg = 0.0)
    distanceToScreen = SimpleNamespace(cm = 0.0)
    clearScreenColor = [0.0, 0.0, 0.0]
    frameRate = 0

    ################################################################
    # Init Function
    ################################################################
    def __init__(self):
        
        pglMessages.printHeader("pglBase: init")
        # print how you can get error log
        pglMessages.print("(pgl) mglMetal error log can be viewed in MacOS Console app by searching for PROCESS mglMetal or in a terminal with:")
        pglMessages.print("      log stream --level info --process mglMetal")
        pglMessages.print("(pgl) To search for something specifc, e.g. messages from mglMovie:")        
        pglMessages.print("      log stream --predicate 'eventMessage CONTAINS \"mglMovie\"' --style syslog --level info")

        # check os
        if not self.checkOS():
            raise Exception("(pglBase) Unsupported OS")
                
        # get some directories
        self.homeDir = os.path.expanduser("~")
        self.pglDir = pglInfo.getPGLDir()
        
        # github status
        
        # get socket path
        self.metalSocketPath = os.path.join(self.homeDir, "Library/Containers/gru.mglMetal/Data")

        # print what we are doing
        if self.verbose > 0: 
            pglMessages.message("Main library instance created")
            pglMessages.printHeader()
    
    ################################################################
    # Delete Function
    ################################################################
    def __del__(self):

        self.close()  # close the socket if it exists
        # print what we are doing
        if self.verbose > 0: pglMessages.message("Main library closed")
    
    ################################################################
    # Verbose property
    ################################################################
    @property
    def verbose(self):
        # Get the current verbosity level.
        return self._verbose
    @verbose.setter
    def verbose(self, level):
        # Set the verbosity level.
        if level < 0 or level > 2:
            pglMessages.message("Verbosity level must be between 0 and 2")
        else:
            # set the verbosity level
            self._verbose = level
            # tell the displayInfo c-code library to set the verbosity level
            _resolution.setVerbose(level)
            # if we have a socket, set the verbosity level there too
            if hasattr(self, 's') and self.s:
                self.s.verbose = level

        # Print the new verbosity level
        if self._verbose > 0: pglMessages.message(f"Verbosity level set to {self._verbose}")

    ################################################################
    # getPGLDir
    ################################################################


    ################################################################
    # Open a screen
    ################################################################
    def open(self, whichScreen=None, screenWidth=None, screenHeight=None, screenX=None, screenY=None, backgroundColor=None, shieldWindow=True, stable=False, mglMetalPath=None, hidden=False):
        """
        Open a screen on the specified display.

        Args:
            whichScreen (int): The screen number to open, 0 is the primary display
                               the default is to open the non-primary display
            screenWidth (int, optional): The width of the screen in pixels.
            screenHeight (int, optional): The height of the screen in pixels.
            If screenWidth and screenHeight are not provided, the screen will open full screen
            screenX (int, optional): The x-coordinate of the screen in pixels.
            screenY (int, optional): The y-coordinate of the screen in pixels
            shieldWindow (bool, optional): Keep the window above other apps' windows, dialogs and
                                     notifications, so a pop-up can't cover the stimulus (default True).
                                     See setWindowShield.
            hidden (bool, optional): Open an invisible window that does not take focus, for offscreen
                                     work such as reconstructing a recording or grabbing frames
                                     (default False). It never opens full screen or shields, and
                                     mglMetal draws on a timer, so it is not for showing stimuli.

            Advanced arguments for debugging:
            stable (bool, optional): If True, forces the use of a stable version of the mglMetal application,
                                     rather than looking for a later compiled version.
            mglMetalPath (str, optional): The file path to the mglMetal application, if omitted will search in the pgl directory
            backgroundColor (list, optional): The background color as a list of RGB values, each between 0 and 1.
        Returns:
            bool: True if the screen was opened successfully, False otherwise.
        """
        pglMessages.printHeader("pglBase:open")
        # get how many displays we have
        (numDisplays, defaultDisplay) = self.getNumDisplaysAndDefault()
        if numDisplays == 0:
            pglMessages.warning("No displays are available to this session. Connect a display and run PGL from the Mac's graphical login session.")
            return False
        if whichScreen is None: whichScreen = defaultDisplay

        # Check if the screen number is valid
        if whichScreen < 0 or whichScreen >= numDisplays:
            pglMessages.warning(f"Error: Invalid screen number {whichScreen}. Must be between 0 and {numDisplays-1}.")
            return False

        # Check whether any screen positioning was provided, in which
        # case we will not open full screen
        if (screenWidth, screenHeight, screenX, screenY) == (None, None, None, None):
            fullScreen = True
        else:
            fullScreen = False
        # a hidden window is never full screen or shielded
        if hidden: fullScreen, shieldWindow = False, False

        # Set ddefault values
        screenWidth = screenWidth if screenWidth is not None else 800
        screenHeight = screenHeight if screenHeight is not None else 600
        screenX = screenX if screenX is not None else 100
        screenY = screenY if screenY is not None else 100            

        # get metal app name
        self.metalAppName = self.getMetalAppName(stable=stable, mglMetalPath=mglMetalPath)

        # get a socket name that incorporated date, time and a random string
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        randomString = ''.join(random.choices(string.ascii_letters + string.digits, k=10))
        self.metalSocketName = f"pglMetal.socket.{timestamp}.{randomString}"

        # create the socket path
        socketName = os.path.join(self.metalSocketPath, self.metalSocketName)

        # start up mglMetal application
        if not os.path.exists(self.metalAppName):
            pglMessages.warning(f"Error: mglMetal application not found at {self.metalAppName}")
            return False
        else:
            if self.verbose > 0: 
                pglMessages.message(f"Starting mglMetal application: {self.metalAppName}")
                pglMessages.message(f"Using socket with address: {socketName}")
            try:
                # start the mglMetal application
                # hidden: -g launches in the background, and -mglHidden makes mglMetal's window invisible
                result = subprocess.run(
                    ["open", "-n"] + (["-g"] if hidden else []) + [self.metalAppName,
                    "--args", "-mglConnectionAddress", socketName] + (["-mglHidden"] if hidden else []),
                    check=True)
            except Exception as e:
                pglMessages.warning(f"Error starting mglMetal application: {e}")
                return False
        
        # now try to connect to the socket
        self.s = pglComm._pglComm(socketName,self)

        if not self.s.isOpen():
            pglMessages.warning(f"Error: Could not connect to mglMetal application.")
            self.s = None
            return False

        # and parse command types
        commandTypesFilename = os.path.join(self.pglDir, "metal/mglCommandTypes.h")
        self.s.parseCommandValues(commandTypesFilename)
        if not self.s.isOpen():
            pglMessages.warning(f"Error: Could not parse command types.")
            self.s = None
            return False

        # stop if mglMetal sends command results in a format this pgl does not read
        if not self.s.checkProtocolVersion():
            self.close()
            return False

        # set the window location and size
        self.setWindowFrameInDisplay(whichScreen, screenX, screenY, screenWidth, screenHeight)

        # keep the window above pop-ups (set before going fullscreen, so
        # mglMetal keeps the level through the fullscreen transition)
        self.windowShielded = False
        if shieldWindow: self.setWindowShield(True)

        # set full screen if requested
        if fullScreen: 
            self.fullScreen(True)
            #self.waitSecs(0.1)
        
        # get the window location
        self.getWindowFrameInDisplay()

        # get frame rate
        frameRate = self.getFrameRate(whichScreen)
        if frameRate is None or frameRate < 0:
            self.close()
            return False
        self.frameRate = frameRate

        # mglMetal starts with an 8 bit frame buffer, color managed by macOS
        self.colorBitDepth = "8 bit"
        self.colorManagement = "macOS"
        self.sourceColorConversion = None
        # a new screen has no stencil selected
        self.currentStencil = 0

        # clear screen
        if backgroundColor is None:
            backgroundColor = [0.4, 0.2, 0.5]
        self.clearScreen(backgroundColor)
        self.flush()
        
        pglMessages.printHeader()
        # success
        return True
 
    ################################################################
    # Close this renderer and its client connection
    ################################################################
    def close(self):
        """Close this instance's renderer and socket without touching other instances.

        Returns True only when renderer termination and socket closure were
        successful. An absent connection is already closed.

        If renderer identification fails, still close the client socket, but
        return False because renderer shutdown could not be confirmed.
        """
        connection = self.s
        if connection is None: return True

        socketName = getattr(connection, "socketName", None)
        rendererStopped = False
        socketClosed = False
        socketPathRemoved = True

        try:
            pid = connection.getPID()

            if pid is None:
                pglMessages.warning("Could not identify this connection's renderer; closing the client socket without terminating a process.")
            else:
                try:
                    process = psutil.Process(pid)

                    # Check again immediately before termination. PID discovery
                    # and shutdown are separate operations.
                    if pid == os.getpid() or process.name() != "mglMetal":
                        pglMessages.warning(f"Refusing to terminate PID {pid}: it is not an identified mglMetal renderer.")
                    else:
                        if self.verbose > 0: pglMessages.message(f"Closing mglMetal renderer with PID {pid}")

                        # Give this renderer a chance to exit normally.
                        process.terminate()
                        try:
                            process.wait(timeout=3)
                        except psutil.TimeoutExpired:
                            pglMessages.warning(f"Renderer {pid} did not exit; forcefully terminating this renderer.")
                            process.kill()
                            process.wait(timeout=3)

                        rendererStopped = True

                except psutil.NoSuchProcess:
                    # The identified renderer exited before/during shutdown.
                    rendererStopped = True

        except Exception as error:
            pglMessages.warning(f"Could not close renderer: {type(error).__name__}: {error}")

        finally:
            # Client closure must happen even when PID lookup or termination
            # fails. _pglComm.close() explicitly closes the underlying socket.
            try:
                socketClosed = connection.close() is not False
            except Exception as error:
                pglMessages.warning(f"Could not close client socket: {type(error).__name__}: {error}")
            finally:
                self.s = None

            # Only remove this socket pathname after its renderer has stopped.
            # Do not unlink a live or unidentified renderer's listening socket.
            if rendererStopped and socketName:
                try:
                    os.unlink(socketName)
                except FileNotFoundError:
                    pass
                except OSError as error:
                    socketPathRemoved = False
                    pglMessages.warning(f"Could not remove stopped renderer's socket {socketName}: {error}")

        return rendererStopped and socketClosed and socketPathRemoved
    
    ################################################################
    # flush
    ################################################################
    def flush(self):
        """Present drawing commands and retain enabled recording information.

        Pending movie draws are associated with this flush attempt. Their
        presentation timing is retained only when flush logging is enabled.

        Returns:
            drawablePresented: Renderer presentation time, or None if absent.
        """
        # Make sure that a screen is open.
        if self.isOpen() is False:
            pglMessages.warning("No screen is open", level=1)
            return None

        # Preserve the capture setting for this synchronous command exchange.
        recordTiming = self.flushRecording
        commandIndex = -1

        try:
            commandSent = self.s.writeCommand("mglFlush")

            # Capture this command's association immediately after sending it.
            if recordTiming:
                commandIndex = self.commandRecordIndex() if commandSent else -1

            self.commandResults = self.s.readCommandResults()

        except BaseException:
            # Do not allow pending movie samples to attach to a later flush
            # after this exchange was interrupted. Preserve the original error.
            if getattr(self, "_movieDrawPending", None):
                try:
                    self.movieRecordFlush(None, recordTiming, interrupted=True)
                except Exception:
                    pass
            raise

        # Consume movie associations before profiling or buffer exports.
        # Even absent results belong to this attempt, not the next flush.
        if getattr(self, "_movieDrawPending", None):
            self.movieRecordFlush(self.commandResults, recordTiming)

        # Preserve missing results as a row instead of silently dropping them.
        if recordTiming: self._presentationLog.append(self.commandResults, commandIndex)

        if self.commandResults is None:
            self.currentLine = 1
            return None

        # Keep profile information if profileMode is set.
        if self.profileMode > 0:
            # Check if we need to reallocate the buffer.
            if self.profileModeBufferIndex >= self.profileModeBufferSize:
                self.profileModeBufferSize *= 2
                self.profileModeFlushBuffer = np.resize(self.profileModeFlushBuffer, self.profileModeBufferSize)

                # Reallocate the commandResults buffer.
                if self._profileMode >= 2:
                    self.profileModeCommandResults.extend(
                        [{} for _ in range(self.profileModeBufferSize - len(self.profileModeCommandResults))]
                    )

            # Store the selected result, preserving missing timing as NaN.
            profileValue = self.commandResults.get(self.profileCommandResultsField)
            self.profileModeFlushBuffer[self.profileModeBufferIndex] = np.nan if profileValue is None else profileValue

            # Save the whole command structure if needed.
            if self._profileMode >= 2:
                self.profileModeCommandResults[self.profileModeBufferIndex] = self.commandResults
            self.profileModeBufferIndex += 1

        # Reset line counter for pglDraw:text.
        self.currentLine = 1
        return self.commandResults.get("drawablePresented", None)

    ################################################################
    # getPresentationTimes
    ################################################################
    def getPresentationTimes(self, frameNumbers, timeout=0.25):
        """When frames were actually shown, from their measured presentation times.

        A flush's reply comes before its frame is on screen, so it carries the frame's number
        (commandResults["frameNumber"]) and the time the system intended to show it
        (commandResults["presentationTarget"]). The measured time arrives with a later reply.
        This collects the measured times of the given frames, pinging mglMetal until they have
        all arrived or timeout seconds have passed (normally about one frame).

        Args:
            frameNumbers: Frame numbers from flush replies (0 means no presented frame).
            timeout (float): Most seconds to wait for times that have not arrived yet.

        Returns:
            np.ndarray: Measured time of each frame in seconds, 0 when macOS did not show it,
                NaN when it did not arrive in time (or the frame number is 0).
        """
        frameNumbers = np.atleast_1d(np.asarray(frameNumbers, dtype=np.int64))
        if self.isOpen() is False:
            pglMessages.warning("No screen is open", level=1)
            return np.full(frameNumbers.shape, np.nan)

        def lookUp():
            known = self.s.measuredPresentations
            times = np.array([known.get(int(frame), np.nan) if frame > 0 else np.nan for frame in frameNumbers])
            # a flush recording keeps the measured times of the whole run
            log = getattr(self, "_presentationLog", None)
            if log is not None and np.any(np.isnan(times)):
                missing = np.isnan(times)
                times[missing] = log.getMeasured(frameNumbers[missing])
            return times

        times = lookUp()
        deadline = time.time() + timeout
        # the pings ask for times; they draw nothing, so keep them out of a command recording
        commandRecording, self.commandRecording = self.commandRecording, False
        try:
            while np.any(np.isnan(times) & (frameNumbers > 0)) and time.time() < deadline:
                # wait about half a frame, then ping: its reply carries the times that arrived since
                time.sleep(0.5 / self.frameRate if self.frameRate else 0.005)
                if not self.s.writeCommand("mglPing"): break
                ack = self.s.readAck()
                if ack is None or self.s.read(np.uint16) is None: break
                if self.s.readCommandResults(ack) is None: break
                times = lookUp()
        finally:
            self.commandRecording = commandRecording
        return times

    ################################################################
    # setDesiredFrameRate
    ################################################################
    def setDesiredFrameRate(self, desiredFrameRate):
        """
        Set the desired frame rate. In modern versions of MacOS
        frameRates can dynamically change, so apps have to request
        a desired frame rate. Note that this will not necessarily
        be followed by the OS, as it depends on system load and
        energy saving modes etc.
 
        Args:
            desiredFrameRate (int): The desired frame rate to report to OS
        """
        # make sure that a screen is open
        if self.s is None: 
            pglMessages.warning(f"No screen is open",level=1)
            return
        try:
            # pause interrupts so we don't get interrupted by Ctrl-C
            self.pauseInterrupts()
            # send the commands
            pglMessages.message(f"mglSetDesiredFrameRate: {desiredFrameRate})")
            self.s.writeCommand("mglSetDesiredFrameRate")
            self.s.write(np.uint32(desiredFrameRate))
            self.commandResults = self.s.readCommandResults()
        finally:
            # restore interrupts
            self.restoreInterrupts()


    ################################################################
    # Frame buffer bit depth
    ################################################################
    # bits per color: (format index for mglSetViewColorPixelFormat, format name reported by info())
    colorBitDepths = {"8 bit": (0, "bgra8Unorm"), "10 bit": (4, "bgr10a2Unorm"), "16 bit float": (2, "rgba16Float")}
    # bits per color of the open screen's frame buffer, kept by open() and setColorBitDepth()
    colorBitDepth = "8 bit"

    # ================================================================
    def setColorBitDepth(self, colorBitDepth="8 bit"):
        """
        Set the bits per color of the frame buffer that pgl draws into:

            "8 bit" (default): bgra8Unorm, 8 bits each for red, green, blue and alpha
                (256 levels per primary, 0-255).
            "10 bit": bgr10a2Unorm, 10 bits each for red, green and blue plus 2 bits of
                alpha in the same 32-bit pixel (1024 levels per primary, 0-1023). Colors
                are blended in floating point in the shader using the drawn alpha, so the
                2-bit frame buffer alpha does not limit transparency or masks.
            "16 bit float" (experimental): rgba16Float, a half float per channel. Its 10-bit
                mantissa gives steps of about 1/2048 between 0.5 and 1 and finer steps for
                darker values. macOS may treat a float frame buffer as extended range and
                color manage it, and the display connection and panel still limit what is
                shown (usually 8 or 10 bits). The grating quantization check skips it.

        Drawn colors, images and textures are floating point, so they use whatever the
        frame buffer can hold. Whether the display shows the extra levels depends on the
        GPU, cable and display; measure it with pglDisplayCalibration.validateBitDepth.
        Experiments set this from the colorBitDepth setting when they open the screen.

        Args:
            colorBitDepth (str): "8 bit", "10 bit" or "16 bit float"

        Returns:
            bool: True if the frame buffer now has that bit depth
        """
        if colorBitDepth not in self.colorBitDepths:
            pglMessages.warning(f"Unknown colorBitDepth '{colorBitDepth}'. Use one of {list(self.colorBitDepths)}.")
            return False
        if self.s is None or self.isOpen() is False:
            pglMessages.warning("No screen is open. Open one before setting the color bit depth.")
            return False
        formatIndex, formatName = self.colorBitDepths[colorBitDepth]
        try:
            # pause interrupts so we don't get interrupted by Ctrl-C
            self.pauseInterrupts()
            self.s.writeCommand("mglSetViewColorPixelFormat")
            self.s.write(np.uint32(formatIndex))
            self.commandResults = self.s.readCommandResults()
        finally:
            self.restoreInterrupts()

        # check that the frame buffer changed
        currentBitDepth = self.getColorBitDepth()
        if currentBitDepth is None:
            pglMessages.warning(f"Could not check that the frame buffer is {colorBitDepth}: mglMetal did not report its format.", level=1)
        elif currentBitDepth != colorBitDepth:
            pglMessages.warning(f"Could not set the frame buffer to {colorBitDepth} ({formatName}); it is {currentBitDepth}.")
            return False
        self.colorBitDepth = colorBitDepth
        return True

    # ================================================================
    def getColorBitDepth(self):
        """
        Get the bits per color of the frame buffer pgl draws into (see setColorBitDepth).

        Returns:
            str: "8 bit", "10 bit" or "16 bit float", the frame buffer format name if it is
                another one, or None if no screen is open
        """
        formatName = self.info().get("view.colorPixelFormatString")
        if formatName is None: return None
        for colorBitDepth, (formatIndex, name) in self.colorBitDepths.items():
            if name == formatName: return colorBitDepth
        return formatName

    ################################################################
    # Color management
    ################################################################
    # colorManagement: mode value for mglSetColorManagement
    colorManagementModes = {"macOS": 0, "pgl": 1}
    # color management of the open screen, kept by open() and setColorManagement()
    colorManagement = "macOS"
    # display conversion of images and movies sent to mglMetal (see setSourceColorConversion)
    sourceColorConversion = None

    # ================================================================
    def setColorManagement(self, colorManagement="pgl"):
        """
        Set who manages the colors of what pgl draws:

            "pgl": macOS does not color manage the frames, so drawn values go to the
                display unchanged (apart from the gamma table) and pgl's calibrations
                describe what is shown. Images and movies with a color space are
                converted to the display on the GPU once setSourceColorConversion
                has been given the display's conversion.
            "macOS": frames are tagged as sRGB and macOS (ColorSync) converts them to
                the display's color profile, as other Mac apps are. This is what
                mglMetal does when it starts.

        Experiments set this from the colorManagement setting when they open the screen.

        Args:
            colorManagement (str): "pgl" or "macOS"

        Returns:
            bool: True if it was set
        """
        if colorManagement not in self.colorManagementModes:
            pglMessages.warning(f"Unknown colorManagement '{colorManagement}'. Use one of {list(self.colorManagementModes)}.")
            return False
        if self.s is None or self.isOpen() is False:
            pglMessages.warning("No screen is open. Open one before setting color management.")
            return False
        if self.s.getCommandValue("mglSetColorManagement") is None:
            pglMessages.warning(f"This version of mglMetal can't set color management. Update {self.metalAppName} (and metal/mglCommandTypes.h) to a version with mglSetColorManagement.")
            return False
        try:
            self.pauseInterrupts()
            self.s.writeCommand("mglSetColorManagement")
            self.s.write(np.uint32(self.colorManagementModes[colorManagement]))
            self.commandResults = self.s.readCommandResults()
        finally:
            self.restoreInterrupts()

        # check what the view's layer is tagged with now
        colorSpace = self.info().get("view.colorSpace")
        if colorSpace is None:
            pglMessages.warning(f"Could not check color management: mglMetal did not report its colorspace. Update {self.metalAppName}.")
            return False
        if (colorSpace == "none") != (colorManagement == "pgl"):
            pglMessages.warning(f"Could not set color management to {colorManagement}: the view's colorspace is {colorSpace}.")
            return False
        self.colorManagement = colorManagement
        if colorManagement == "macOS" and self.sourceColorConversion is not None: self.setSourceColorConversion(None)
        return True

    # ================================================================
    def setSourceColorConversion(self, conversion=None):
        """
        Give mglMetal the display side of the conversion of images and movies with a
        color space (see pglDisplayCalibrations.getSourceConversion), or with None stop
        converting them so their values are drawn unchanged. Only used with
        colorManagement "pgl".

        Args:
            conversion (dict or None): from pglDisplayCalibrations.getSourceConversion

        Returns:
            bool: True if it was set
        """
        if self.s is None or self.isOpen() is False:
            pglMessages.warning("No screen is open. Open one before setting the color conversion.")
            return False
        if self.s.getCommandValue("mglSetDisplayColorConversion") is None:
            pglMessages.warning(f"This version of mglMetal can't convert images and movies. Update {self.metalAppName} (and metal/mglCommandTypes.h).")
            return False
        enabled = conversion is not None
        fromXYZ = np.asarray(conversion["fromXYZ"], dtype=np.float32) if enabled else np.eye(3, dtype=np.float32)
        lut = np.asarray(conversion["lut"], dtype=np.float32) if enabled else np.zeros((0, 3), dtype=np.float32)
        try:
            self.pauseInterrupts()
            self.s.writeCommand("mglSetDisplayColorConversion")
            self.s.write(np.uint32(enabled))
            self.s.write(np.ascontiguousarray(fromXYZ).flatten())
            self.s.write(np.uint32(len(lut)))
            if len(lut): self.s.write(np.ascontiguousarray(lut).flatten())
            self.commandResults = self.s.readCommandResults()
        finally:
            self.restoreInterrupts()
        if self.commandResults is None or not np.all(self.commandResults.get("success", 0)):
            pglMessages.warning("mglMetal could not set the color conversion of images and movies.")
            return False

        # the color table (for primaries whose color changes with level), or none
        table = conversion.get("table") if enabled else None
        if self.s.getCommandValue("mglSetDisplayColorTable") is None:
            if table is not None: pglMessages.warning(f"This version of mglMetal can't use a color table, so images and movies are converted without accounting for the primaries changing color with level. Update {self.metalAppName} (and metal/mglCommandTypes.h).", level=1)
        else:
            table = None if table is None else np.ascontiguousarray(table, dtype=np.float32)
            size = 0 if table is None else int(round(len(table) ** (1 / 3)))
            # linear r,g,b range the table covers (low row, then high row)
            tableRange = np.asarray(conversion.get("tableRange", [[0, 0, 0], [1, 1, 1]]), dtype=np.float32) if size else None
            try:
                self.pauseInterrupts()
                self.s.writeCommand("mglSetDisplayColorTable")
                self.s.write(np.uint32(size))
                if size:
                    self.s.write(np.ascontiguousarray(tableRange).flatten())
                    self.s.write(table.flatten())
                self.commandResults = self.s.readCommandResults()
            finally:
                self.restoreInterrupts()
            if self.commandResults is None or not np.all(self.commandResults.get("success", 0)):
                pglMessages.warning("mglMetal could not set the color table for images and movies.")
                return False
        self.sourceColorConversion = conversion
        return True

    ################################################################
    # setWindowFrameInDisplay
    ################################################################
    def setWindowFrameInDisplay(self, whichScreen, screenX, screenY, screenWidth, screenHeight):
        """
        Set the window frame location and size
 
        Args:
            whichScreen (int): The screen number to set the window frame for.
            screenX (int): The x-coordinate of the window frame.
            screenY (int): The y-coordinate of the window frame.
            screenWidth (int): The width of the window frame.
            screenHeight (int): The height of the window frame.
        """
        # make sure that a screen is open
        if self.s is None: 
            pglMessages.warning(f"No screen is open",level=1)
            return
        try:
            # pause interrupts so we don't get interrupted by Ctrl-C
            self.pauseInterrupts()
            # send the commands
            self.s.writeCommand("mglSetWindowFrameInDisplay")
            self.s.write(np.uint32(whichScreen+1))  # whichScreen is 0-indexed in Python, but 1-indexed in mglMetal
            self.s.write(np.uint32(screenX))
            self.s.write(np.uint32(screenY))
            self.s.write(np.uint32(screenWidth))
            self.s.write(np.uint32(screenHeight))
            self.commandResults = self.s.readCommandResults()
        finally:
            # restore interrupts
            self.restoreInterrupts()

        # save pixel dimensions
        self.screenWidth.pix = screenWidth
        self.screenHeight.pix = screenHeight
    
    ################################################################
    # getWindowFrameInDisplay
    ################################################################
    def getWindowFrameInDisplay(self):
        """
        Get the current window frame location and size.

        Returns:
            dict: A dictionary containing the window frame information.
            - 'whichScreen' (int): The screen number where the window frame is located.
            - 'screenX' (int): The x-coordinate of the window frame in pixels.
            - 'screenY' (int): The y-coordinate of the window frame in pixels.
            - 'screenWidth' (int): The width of the window frame in pixels.
            - 'screenHeight' (int): The height of the window frame in pixels.
        """
        # make sure that a screen is open
        if self.s is None: 
            pglMessages.warning(f"No screen is open",level=1)
            return {}

        self.s.writeCommand("mglGetWindowFrameInDisplay")
        ack = self.s.readAck()
        responseIncoming = self.s.read(np.double)
        if responseIncoming < 0:
            pglMessages.warning(f"Error getting window frame size",level=1)
            windowLocation = {}
        else:
            windowLocation = {'whichScreen': self.s.read(np.uint32),
                              'screenX': self.s.read(np.uint32),
                              'screenY': self.s.read(np.uint32),
                              'screenWidth': self.s.read(np.uint32),
                              'screenHeight': self.s.read(np.uint32)} 
        self.commandResults = self.s.readCommandResults(ack)

        # update the stored values
        self.whichScreen = windowLocation.get('whichScreen', 0)
        self.screenX.pix = int(windowLocation.get('screenX', 0))
        self.screenY.pix = int(windowLocation.get('screenY', 0))
        self.screenWidth.pix = int(windowLocation.get('screenWidth', 0))
        self.screenHeight.pix = int(windowLocation.get('screenHeight', 0))

        return windowLocation
    ################################################################
    # getInfo
    ################################################################
    def info(self):
        '''
        Get information about the mglMetal application
        
        Returns:
        
            info: dict of information about the mglMetal application
        '''
        # make sure that a screen is open
        if self.isOpen() is False or self.s is None: 
            pglMessages.warning(f"No screen is open",level=1)
            return {}

        # send command
        self.s.writeCommand("mglInfo")
        ack = self.s.readAck()
        
        info = {}
        while True:
            command = self.s.readCommand()      # key command
            if command == "mglSendFinished":
                break
            
            # the key is always a string
            if command != "mglSendString":
                pglMessages.warning(f"Unexpected key command: {command}",level=1)
                break
            key = self.s.readString()

            # read the value command, then dispatch on its type
            valueCommand = self.s.readCommand()

            if valueCommand == "mglSendString":
                info[key] = self.s.readString()
            elif valueCommand == "mglSendDouble":
                info[key] = self.s.read(np.double)
            elif valueCommand == "mglSendDoubleArray":
                info[key] = self.s.readArray(np.double)
            else:
                pglMessages.warning(f"Unexpected value command: {valueCommand}",level=1)
                break

            # print what we got
            if self.verbose>1:
                pglMessages.message(f"{key}: {info[key]}")
                
        # get command results
        self.commandResults = self.s.readCommandResults(ack)  
        
        # return info
        return(info)

    ################################################################
    # fullScreen
    ################################################################
    def fullScreen(self, goFullScreen=True):
        """
        Set the window to fullScreen mode.

        Args:
            goFullScreen (bool): If True, set the window to fullscreen. If False, exit fullscreen.

        Returns:
            bool: True if the fullscreen mode was set successfully, False otherwise.
        """
        # make sure that a screen is open
        if self.s is None: 
            pglMessages.warning(f"No screen is open",level=1)
            return False

        if goFullScreen:
            self.s.writeCommand("mglFullscreen")
        else:
            self.s.writeCommand("mglWindowed")
        self.commandResults = self.s.readCommandResults()
        if self.commandResults.get('success',False) is False:
            pglMessages.warning("Error setting fullscreen mode",level=1)
            return False
        return True

    ################################################################
    # setWindowShield
    ################################################################
    def setWindowShield(self, shield=True):
        """
        Keep the window above other apps' windows.

        A shielded window is drawn at the shielding level that macOS uses for
        captured displays: above other apps' windows, dialogs, notifications
        and the Dock, so that a pop-up (an update or permission prompt, for
        example) can't cover the stimulus or a calibration measurement.
        open() shields the window unless called with shieldWindow=False
        (experiments follow the shieldWindow setting in pgl.settings()).

        A shielded window also covers pgl's own dialogs and other apps on its
        display, which matters for a window on the display you work on.

        Args:
            shield (bool): True to shield the window, False for the normal window level.

        Returns:
            bool: True if the window level was set, False otherwise.
        """
        if self.s is None:
            pglMessages.warning("No screen is open", level=1)
            return False
        if self.s.getCommandValue("mglSetWindowLevel") is None:
            pglMessages.warning(f"metal/mglCommandTypes.h has no mglSetWindowLevel command, so pop-ups could cover the screen. Update metal/mglCommandTypes.h and {self.metalAppName}.", level=1)
            return False
        try:
            self.pauseInterrupts()
            if not self.s.writeCommandWithValue("mglSetWindowLevel", bool(shield)): return False
            # an older mglMetal acknowledges a command it does not know, then discards it without results
            ack = self.s.readAck()
            if ack is None or not self.s.waitForData(3.0):
                pglMessages.warning(f"This version of mglMetal can't keep its window above other apps, so pop-ups could cover the screen. Update {self.metalAppName}.", level=1)
                return False
            self.commandResults = self.s.readCommandResults(ack)
        finally:
            self.restoreInterrupts()
        if self.commandResults is None or not np.all(self.commandResults.get("success", 0)):
            pglMessages.warning("mglMetal could not set its window level, so pop-ups could cover the screen.", level=1)
            return False
        self.windowShielded = bool(shield)
        return True

    ################################################################
    # getCoveringWindows
    ################################################################
    def getCoveringWindows(self):
        """
        List the windows that are on top of pgl's window and overlap it, such
        as a dialog or notification from another app, or one of pgl's own
        dialogs. A shielded window (see setWindowShield) should have none.
        The cursor, the microphone/camera privacy indicator and the Dock's
        transparent full screen window are always on top and not listed.

        Returns:
            list of dict, one per covering window, front to back, with
            'owner' (app name), 'pid', 'layer' (window level) and 'bounds'
            (x, y, width, height in points, origin at the top left of the
            main display). Empty if nothing covers the window, no screen is
            open, or the windows could not be listed.
        """
        if self.s is None: return []
        try:
            import Quartz
        except Exception as error:
            pglMessages.warning(f"Could not load Quartz to list windows ({error}). Install pyobjc-framework-Quartz in the PGL Python environment.", level=1)
            return []

        # pid of this screen's mglMetal (looked up once per connection, since it uses lsof)
        if getattr(self.s, "rendererPID", None) is None: self.s.rendererPID = self.s.getPID()
        pid = self.s.rendererPID
        if pid is None: return []

        # on screen windows, front to back
        windows = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements, Quartz.kCGNullWindowID) or []
        def bounds(window):
            b = window.get("kCGWindowBounds", {})
            return (float(b.get("X", 0)), float(b.get("Y", 0)), float(b.get("Width", 0)), float(b.get("Height", 0)))

        # pgl's window is the largest one this mglMetal has on screen
        ownIndex, ownArea = None, 0
        for index, window in enumerate(windows):
            if window.get("kCGWindowOwnerPID") != pid: continue
            x, y, width, height = bounds(window)
            if width * height > ownArea: ownIndex, ownArea = index, width * height
        if ownIndex is None: return []
        ownX, ownY, ownWidth, ownHeight = bounds(windows[ownIndex])

        # whole display rectangles, to recognize the Dock's full screen window
        error, displayIDs, numDisplays = Quartz.CGGetActiveDisplayList(32, None, None)
        displayRects = set()
        for displayID in (displayIDs or [])[:numDisplays]:
            rect = Quartz.CGDisplayBounds(displayID)
            displayRects.add((float(rect.origin.x), float(rect.origin.y), float(rect.size.width), float(rect.size.height)))

        # visible windows of other processes in front of it that overlap it
        covering = []
        for window in windows[:ownIndex]:
            if window.get("kCGWindowOwnerPID") == pid: continue
            if float(window.get("kCGWindowAlpha", 1)) <= 0: continue
            owner, name = window.get("kCGWindowOwnerName"), window.get("kCGWindowName")
            x, y, width, height = bounds(window)
            # macOS always has these above other windows: the cursor and the microphone/camera
            # privacy indicator (above even the shielding level), and the Dock's transparent full
            # screen window (Dock items and notifications are other windows, which are reported)
            if owner == "Window Server" and name in ("Cursor", "StatusIndicator"): continue
            if owner == "Dock" and (x, y, width, height) in displayRects: continue
            if x >= ownX + ownWidth or ownX >= x + width or y >= ownY + ownHeight or ownY >= y + height: continue
            covering.append({"owner": str(owner or "unknown"), "pid": int(window.get("kCGWindowOwnerPID", -1)), "layer": int(window.get("kCGWindowLayer", 0)), "bounds": (x, y, width, height)})
        return covering

    ################################################################
    # getTimestamps
    ################################################################
    def getTimestamps(self):
        """
        Get the timestamps for the cpu and gpu

        Returns:
            tuple: (cpuTime, gpuTime)
        """
        if self.isOpen() is False:
            pglMessages.warning(f"No screen is open",level=1)
            return {}

        self.s.writeCommand("mglSampleTimestamps")
        ack = self.s.readAck()
        cpuTime = self.s.read(np.double)
        gpuTime = self.s.read(np.double)
        self.commandResults = self.s.readCommandResults(ack)

        return (cpuTime, gpuTime)

    ################################################################
    # getTargetPresentationTimestamp - the time at which the next
    # frame is scheduled to be presented by the GPU
    ################################################################
    def getTargetPresentationTimestamp(self):
        """
        Get the timestamps for when the next frame is scheduled to be presented by the GPU

        Returns:
            double: targetPresentationTimestamp
        """
        if self.isOpen() is False:
            pglMessages.warning(f"No screen is open",level=1)
            return 0

        self.s.writeCommand("mglGetTargetPresentationTimestamp")
        ack = self.s.readAck()
        targetPresentationTimestamp = self.s.read(np.double)
        self.commandResults = self.s.readCommandResults(ack)

        return targetPresentationTimestamp

    ################################################################
    # isOpen
    ################################################################
    def isOpen(self):
        """
        Check if a screen is currently open.

        Returns:
            bool: True if a screen is open, False otherwise.
        """
        return self.s is not None
    
    ################################################################
    # printCommandResults
    ################################################################
    def printCommandResults(self, commandResults=None, relativeToTime=None, prefix="(pglBase:printCommandResults)", index=0):
        """
        Print the results of a command.

        Args:
            commandResults (dict): The command results to print.
        """
        if commandResults is None: commandResults = self.commandResults

        # fieldnames that have special printing. All times are seconds on the mglSecs clock
        # (detailed GPU stage times are converted by mglMetal); they print in ms.
        commandsInt = {'commandCode','success','frameNumber'}
        commandsTime = {'ack','processedTime','presentationTarget','presentationMeasured','drawablePresented',
                        'drawableAcquired','vertexStart','vertexEnd','fragmentStart','fragmentEnd'}
        # per-reply lists of measured times, not one value per command
        commandsSkip = {'measuredFrameNumbers','measuredPresentedTimes'}

        # extract all valid values from the commandReults
        # that is, ones where the field has the indexed
        # value and put it into a new dict for easy access
        extractedValues = {}
        for field in commandResults.keys():
            if field in commandsSkip: continue
            # get the field value, ignoring None
            value = commandResults.get(field)
            if value is None: continue
            # as a float64 array (float32 cannot resolve ms at seconds-since-boot values)
            value = np.asarray(value, dtype=np.float64).flatten()
            if index >= value.size:
                pglMessages.print(f"Index {index} out of bounds for {field} array")
                continue
            value = value[index]
            # get the value and save it to extractedValues
            if value != 0 and np.isfinite(value): extractedValues[field] = value
        # get relativeTime if not set
        postfix = ''
        if relativeToTime is None:
            ack = extractedValues.get('ack',None)
            if ack is None:
                postfix = '(absolute time)'
                relativeToTime = 0.0
            else:
                postfix = "(relative to ack)"
                relativeToTime = ack
            
        # print everything that made it to extractedValues
        for field in extractedValues.keys():
            value = extractedValues[field]
            if field in commandsInt:
                pglMessages.print(f"{prefix} {field}: {int(value)}")
            elif field in commandsTime:
                pglMessages.print(f"{prefix} {field}: {(value - relativeToTime) * 1000.0:0.3f} ms {postfix}")
            else:
                pglMessages.print(f"{prefix} {field}: {value}")


    ################################################################
    # Check OS compatibility
    ################################################################
    def checkOS(self):
        """
        Check if the current operating system is macOS and retrieves system information.

        This method verifies if the code is running on macOS (Darwin). If so, it obtains the macOS
        version and hardware information by calling the system profiler. The hardware info is parsed
        into a dictionary for easy access.

        Returns:
            bool: True if running on macOS and information was retrieved (or attempted),
                  False if running on a non-macOS system.

        Verbose Mode:
            Module-level 'verbose' (pgl.verbose) can be set to display:
                - 1 MacOS version
                - 2 Hardware information

        Author:
            JLG

        Date:
            July 9, 2025
        """
        # get python information
        self.pythonVersion = sys.version
        pglMessages.message(f"Python version: {self.pythonVersion}")
        
        # check keyboard
        
        if platform.system() == "Darwin":
            
            # get version
            self.macOSversion = platform.mac_ver()

            # get hardware and gpu info
            try:
                # get cpu info and parse into a dict for easier access
                self.cpuInfo = getCPUInfo()
                # get gpu info and parse into a dict for easier access
                self.gpuInfo = getGPUInfo() 

            except subprocess.CalledProcessError as e:
                self.cpuInfo["error"] = f"Error retrieving hardware info: {e}"
                self.gpuInfo["error"] = f"Error retrieving gpu info: {e}"
            # Print the macOS version and hardware info
            if self.verbose > 0:
                modelName = self.cpuInfo.get("Model Name", "Unknown Model").strip()
                modelID = self.cpuInfo.get("Model Identifier", "Unknown Identifier").strip()
                osVersion = self.macOSversion[0].strip()
                pglMessages.message(f"Running on {modelName} ({modelID}) with macOS version: {osVersion}")
            if self.verbose > 0: 
                if self.verbose > 0:
                    pglMessages.message(
                        f"{self.cpuInfo.get('Processor', 'Unknown')} "
                        f"Cores: {self.cpuInfo.get('Total Number of Cores', 'Unknown')} "
                        f"Memory: {self.cpuInfo.get('Memory', 'Unknown')}"
                    )
            # Print GPU info
            if self.verbose > 0:
                for gpuName, gpuInfo in self.gpuInfo.items():
                    gpuChipset = gpuInfo.get("Chipset Model", "Unknown")
                    gpuBus = gpuInfo.get("Bus", "Unknown")
                    gpuMetalSupport = gpuInfo.get("Metal Support", "Unknown metal")
                    gpuNumCores = gpuInfo.get("Total Number of Cores", "Unknown")
                    pglMessages.message(f"GPU: {gpuChipset} ({gpuBus}) {gpuNumCores} cores, {gpuMetalSupport} support" )
                    displays = gpuInfo.get("Displays", [])
                    if not displays: continue
                    numDisplays, _ = self.getNumDisplaysAndDefault()
                    for iDisplay, display in enumerate(displays):
                        displayName = display.get("DisplayName", "Unnamed")
                        displayResolution = display.get("Resolution", "Unknown resolution")
                        displayType = display.get("Display Type", "Unknown type")
                        # The profiler may report displays that this session cannot query.
                        displayGammaTableSize = "unavailable"
                        if iDisplay < numDisplays:
                            try:
                                gammaTableSize = self.getGammaTableSize(iDisplay)
                            except (ValueError, RuntimeError):
                                gammaTableSize = -1
                            if gammaTableSize > 0: displayGammaTableSize = gammaTableSize
                        if display.get("Main Display", "No") == "Yes":
                            pglMessages.message(f"   {displayName} [Main Display]: {displayResolution} ({displayType}) GammaTable size: {displayGammaTableSize}")
                        else:
                            pglMessages.message(f"   {displayName}: {displayResolution} ({displayType}) GammaTable size: {displayGammaTableSize}")

            return True
        else:
            # not macOS
            pglMessages.warning("PGL is only supported on macOS")
            return False
    
    ################################################################
    # Save PGL state, reporting failures as warnings
    ################################################################
    def save(self, filepath=None):
        """Save cached PGL state, preserving the existing warning-only behavior."""
        try:
            return self.saveStrict(filepath)
        except Exception as error:
            pglMessages.warning(f"Failed to save PGL state: {type(error).__name__}: {error}")

    ################################################################
    # Save PGL state, propagating failures
    ################################################################
    def saveStrict(self, filepath=None):
        """Build and save cached PGL state without querying the renderer."""
        if filepath is None:
            pglMessages.message("No filepath given, saving to Desktop.")
            filepath = Path.home() / "Desktop" / "pgl.json"

        # Build the saved state here only, so both save paths stay consistent.
        self.state = pglState()
        self.state.version = pglInfo.versionDict()
        self.state.screenWidthPixels = self.screenWidth.pix
        self.state.screenHeightPixels = self.screenHeight.pix
        self.state.screenWidthDegrees = self.screenWidth.deg
        self.state.screenHeightDegrees = self.screenHeight.deg
        self.state.frameRate = self.frameRate

        # Propagate encoding and filesystem errors to the caller.
        return self.state.saveStrict(filepath)
        
    ################################################################
    # Clean up open windows (which may be orphaned) and their socket connections
    ################################################################
    def cleanUp(self):
        '''
        Clean up open windows (which may be orphaned) and their socket connections
        '''
        if self.isOpen(): self.close()
        self.shutdownAll()
        self.removeOrphanedSockets()

    ################################################################
    # Shutdown all mglMetal processes
    ################################################################
    @staticmethod
    def shutdownAll():
        '''
        Shutdown all mglMetal processes
        '''
        for proc in psutil.process_iter(['name']):
            if proc.info['name'] == 'mglMetal':
                pglMessages.message(f"Shutting down mglMetal process: {proc.pid}")
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except TimeoutExpired:
                    pglMessages.message(f"Forcefully killing mglMetal process: {proc.pid}")
                    proc.kill()

    ################################################################
    # Remove orphaned sockets
    ################################################################
    def removeOrphanedSockets(self):
        '''
        Remove orphaned sockets
        '''
        if not hasattr(self, 'metalSocketPath'):
            pglMessages.warning("No metalSocketPath defined, cannot remove orphaned sockets",level=1)
            return
        
        socketPattern = os.path.join(self.metalSocketPath, "pglMetal.socket.*")

        # check for all mglMetal processes that are running, what their socket address are
        openMetalSockets = []
        for proc in psutil.process_iter(['name']):
            try:
                if proc.info['name'] == 'mglMetal':
                    # check UNIX socket connections for this process
                    for conn in proc.connections(kind='unix'):
                        if conn.laddr:  # laddr is the socket path
                            openMetalSockets.append(conn.laddr)

            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue  # skip processes we can't inspect
        
        # print out open sockets
        for socket in list(set(openMetalSockets)):
            pglMessages.message(f"Found open socket: {socket}")

        nRemovedSockets = 0
        for socketPath in glob.glob(socketPattern):
            # check if it is one that mglMetal is using
            if not socketPath in openMetalSockets:
                pglMessages.message(f"Removing orphaned socket: {socketPath}")
                try:
                    os.remove(socketPath)
                    nRemovedSockets += 1
                except OSError as e:
                    pglMessages.warning(f"Failed to remove {socketPath}: {e}",level=1)
        
        # Display how many sockets were removed
        if nRemovedSockets > 0:
            pglMessages.message(f"Removed {nRemovedSockets} orphaned sockets")
        else:
            pglMessages.message(f"No orphaned sockets found in {self.metalSocketPath}")
    #################################################################
    # Pause interrupts
    #################################################################
    def pauseInterrupts(self):
        """
        Pause interrupts by ignoring the SIGINT signal (Ctrl-C).
        
        Used for when running communication to mglMetal
        """
        # keep original handler so we can restore it later
        self.originalHandler = signal.getsignal(signal.SIGINT)
        # ignore SIGINT (Ctrl-C)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    
    #################################################################
    # Pause interrupts
    #################################################################
    def restoreInterrupts(self):
        """
        Restore interrupts by re-enabling the SIGINT signal (Ctrl-C).
        """
        signal.signal(signal.SIGINT, self.originalHandler)

    ###################################
    # get the name of the mglMetalApp
    ###################################
    def getMetalAppName(self, stable=False, mglMetalPath=None):
        '''
        Get the mglMetal app. Picks the most recently compiled build.
        '''
        if mglMetalPath is not None: return mglMetalPath

        stableAppPath = os.path.join(self.pglDir, "metal/mglMetal.app")
        derivedDataDirectory = os.path.join(self.homeDir, "Library/Developer/Xcode/DerivedData")
        if stable: return stableAppPath

        latestBuildPath = None
        latestBuildTime = 0
        for dirPath, dirNames, fileNames in os.walk(derivedDataDirectory):
            # skip Xcode indexing byproducts, they are not launchable
            if "Index.noindex" in dirPath:
                continue
            for dirName in dirNames:
                # must be exactly mglMetal.app (not the UI test runner)
                if dirName != "mglMetal.app":
                    continue
                appPath = os.path.join(dirPath, dirName)
                # stat the inner binary for a reliable build time
                binaryPath = os.path.join(appPath, "Contents/MacOS/mglMetal")
                statPath = binaryPath if os.path.exists(binaryPath) else appPath
                modificationTime = os.path.getmtime(statPath)
                if modificationTime > latestBuildTime:
                    latestBuildTime = modificationTime
                    latestBuildPath = appPath

        if latestBuildPath:
            if self.verbose > 0:
                pglMessages.message(f"Using latest build: {latestBuildPath}")
            return latestBuildPath
        return stableAppPath

    ###################################
    # whether mglMetal is sandboxed
    ###################################
    # the folders a sandboxed app's entitlements let it read (home-relative), by entitlement
    _sandboxFolders = {"com.apple.security.assets.movies.read-only": "Movies", "com.apple.security.assets.movies.read-write": "Movies",
                       "com.apple.security.assets.pictures.read-only": "Pictures", "com.apple.security.assets.pictures.read-write": "Pictures",
                       "com.apple.security.assets.music.read-only": "Music", "com.apple.security.assets.music.read-write": "Music",
                       "com.apple.security.files.downloads.read-only": "Downloads", "com.apple.security.files.downloads.read-write": "Downloads"}
    # what was read of each app ((path, its binary's modification time): result)
    _sandboxCache = {}

    def getMetalSandbox(self, appPath=None):
        '''
        Whether the mglMetal app is sandboxed by macOS, and so which files it can read.

        mglMetal should not be sandboxed: a sandboxed build can read only the folders its
        entitlements name (usually ~/Movies, ~/Pictures and ~/Downloads), so movies kept
        anywhere else (/Users/Shared, the Desktop, another drive) fail to load with "No
        permission for file". Builds of the mgl project (~/proj/mgl, metal/mglMetal.xcodeproj)
        are not sandboxed (ENABLE_APP_SANDBOX = NO, and no app-sandbox entitlement); an app
        that is can be unsandboxed by signing it again without entitlements:
            codesign --force --deep --sign - <app>

        Args:
            appPath (str, optional): the app to check. None: the one this pgl runs (the one
                open() uses, see getMetalAppName)

        Returns:
            dict: appPath; sandboxed (True or False, None if it could not be told);
            readableFolders (for a sandboxed app, the folders it can read; None when it is not
            sandboxed: it reads whatever this account can); entitlements (as signed); and
            problem (why it could not be told, else None).

        Example:
            p = pgl()
            p.getMetalSandbox()["sandboxed"]
        '''
        import plistlib
        # the one open() uses; before it opens, the one it would (found once)
        if appPath is None:
            appPath = getattr(self, "metalAppName", None)
            if not appPath:
                if not getattr(self, "_defaultMetalAppName", None): self._defaultMetalAppName = self.getMetalAppName()
                appPath = self._defaultMetalAppName
        appPath = str(appPath)
        binary = os.path.join(appPath, "Contents", "MacOS", "mglMetal")
        try: stamp = os.path.getmtime(binary if os.path.exists(binary) else appPath)
        except OSError: return {"appPath": appPath, "sandboxed": None, "readableFolders": None, "entitlements": {}, "problem": f"The mglMetal app {appPath} was not found."}
        if (appPath, stamp) in self._sandboxCache: return dict(self._sandboxCache[(appPath, stamp)])

        # its entitlements, as signed (an app not signed has none, so it is not sandboxed)
        result = {"appPath": appPath, "sandboxed": None, "readableFolders": None, "entitlements": {}, "problem": None}
        try:
            signed = subprocess.run(["codesign", "-d", "--entitlements", "-", "--xml", appPath], capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as error:
            result["problem"] = f"Could not read the entitlements of {appPath} with codesign: {error}"
            return result
        said = signed.stderr.decode(errors="replace")
        if signed.returncode != 0 and "not signed at all" not in said:
            result["problem"] = f"Could not read the entitlements of {appPath} with codesign: {said.strip()[-300:]}"
            return result
        try:
            entitlements = plistlib.loads(signed.stdout) if signed.stdout.strip() else {}
        except Exception as error:
            result["problem"] = f"Could not read the entitlements of {appPath}: {error}"
            return result
        result["entitlements"] = entitlements
        result["sandboxed"] = bool(entitlements.get("com.apple.security.app-sandbox"))
        if result["sandboxed"]:
            folders = [os.path.join(self.homeDir, folder) for key, folder in self._sandboxFolders.items() if entitlements.get(key)]
            # folders allowed by exception, absolute or from home
            for key, base in (("com.apple.security.temporary-exception.files.absolute-path.read-only", ""), ("com.apple.security.temporary-exception.files.absolute-path.read-write", ""),
                              ("com.apple.security.temporary-exception.files.home-relative-path.read-only", self.homeDir), ("com.apple.security.temporary-exception.files.home-relative-path.read-write", self.homeDir)):
                paths = entitlements.get(key) or []
                folders += [os.path.join(base, str(path).lstrip("/")) if base else str(path) for path in (paths if isinstance(paths, list) else [paths])]
            result["readableFolders"] = list(dict.fromkeys(folders))
        self._sandboxCache[(appPath, stamp)] = dict(result)
        return result

    def metalReadProblem(self, filename, appPath=None):
        '''
        Why mglMetal could not read a file, or None if it can: the file is missing, this
        account cannot read it, or mglMetal is sandboxed (getMetalSandbox) and the file is
        outside the folders it may read.

        Args:
            filename (str): the file (e.g. a movie to play)
            appPath (str, optional): the mglMetal app; None: the one this pgl runs

        Example:
            problem = p.metalReadProblem("/Users/Shared/digital/1024/008.mp4")
        '''
        path = os.path.realpath(os.path.expanduser(str(filename)))
        if not os.path.isfile(path): return f"{filename} was not found"
        if not os.access(path, os.R_OK): return f"{filename} cannot be read by this account (check its permissions)"
        sandbox = self.getMetalSandbox(appPath)
        if not sandbox["sandboxed"]: return None
        folders = [os.path.realpath(folder) for folder in sandbox["readableFolders"] or []]
        if any(path == folder or path.startswith(folder.rstrip(os.sep) + os.sep) for folder in folders): return None
        where = ", ".join(folder.replace(self.homeDir, "~", 1) for folder in sandbox["readableFolders"] or []) or "no folders"
        return (f"{filename} is outside the folders the sandboxed mglMetal may read ({where}). mglMetal should not be sandboxed: "
                f"sign it again without its sandbox (codesign --force --deep --sign - {sandbox['appPath']}), or rebuild it from the mgl project, which is not sandboxed")
    #################################################################
    # validate which screen
    #################################################################
    def validateWhichScreen(self, whichScreen = None):
        """
        Get the index of the screen currently being used by pgl.

        This function returns the index of the display that pgl is currently using for rendering.
        If pgl is not running, it returns 0 (the primary display).

        Args:
            None
        """
        # Get default for whichScreen if not provided
        if whichScreen is None:
            if self.isOpen():
                # If pgl is open, use the screen on which it is running
                windowLocation = self.getWindowFrameInDisplay()
                whichScreen = windowLocation.get('whichScreen', 1)-1
            else:
                # If pgl is not open, use the primary display
                whichScreen = 0

        # Validate whichScreen
        numDisplays, _ = self.getNumDisplaysAndDefault()
        if whichScreen < 0 or whichScreen >= numDisplays:
            pglMessages.warning(f"Error: Invalid screen number {whichScreen}. Must be between 0 and {numDisplays-1}.")
            return None
        
        return whichScreen

    ################################################################
    # Display or hide the mouse cursor
    ################################################################
    def displayCursor(self, dispCursor=True):
        """Show or hide the mouse cursor while mglMetal has focus.

        Args:
            dispCursor: True/1 to show; False/0 to hide. Defaults to show.

        Returns:
            Command-result dictionary, or None if no screen is open,
            the command could not be sent, or results are unavailable.

        Unlike the MATLAB wrapper, arbitrary nonzero values are rejected.
        This controls the pointer, not keyboard input or mouse movement.
        No flush is required.
        """
        if (
            not isinstance(dispCursor, (bool, int, np.bool_, np.integer))
            or dispCursor not in (0, 1)
        ):
            raise ValueError("dispCursor must be True/1 or False/0.")

        if self.s is None or not self.s.isOpen():
            pglMessages.warning(
                "Cursor visibility was not changed: no screen connection is open.",
                level=1,
            )
            return None

        self.commandResults = None
        self.pauseInterrupts()
        try:
            if self.s.writeCommand("mglDisplayCursor") is False:
                pglMessages.warning(
                    "Cursor visibility was not changed: the command could not be sent.",
                    level=1,
                )
                return None

            ack = self.s.readAck()
            self.s.write(np.uint32(dispCursor))
            self.commandResults = self.s.readCommandResults(ack)
            return self.commandResults
        finally:
            self.restoreInterrupts()
    #################################################################
    # get the github revision
    #################################################################

    #################################################################
    # get repo dirty files
    #################################################################
    
    #################################################################
    # get repo branch
    #################################################################
        
    #################################################################
    # get PGL version
    #################################################################

    #################################################################
    # get PGL version dict
    #################################################################

################
# getCPUInfo   #
################
def getCPUInfo():
    """
    Get and Parse the output of `system_profiler SPHardwareDataType` into a structured dictionary.

    Returns:
        dict: A dictionary containing CPU information.
    """
    try:
        systemProfilerOutput = subprocess.run(
            ["system_profiler", "SPHardwareDataType"],
            capture_output=True,
            text=True,
            check=True
        )
        # parse into a dict for easier access
        lines = systemProfilerOutput.stdout.splitlines()
        cpuInfo = {"system_profiler_output": systemProfilerOutput.stdout}
        for line in lines:
            if ":" in line:
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()
                # add to dict
                cpuInfo[key] = value

        # extract processor name, which can be named different things on different systems
        processor = next((cpuInfo.get(k) for k in ("Chip", "Processor Name", "CPU Type", "CPU") if cpuInfo.get(k)), "Unknown")

        # add on procesor speed if it exists
        processor += (f" {cpuInfo.get('Processor Speed', '')}" if "Processor Speed" in cpuInfo else "")
        
        # add to processor entry
        cpuInfo["Processor"] = processor
        return cpuInfo
    except Exception as e:
        pglMessages.warning(f"Warning: {e}")
        return {}

################
# getGPUInfo   #
################
def getGPUInfo():
    """
    Get and Parse the output of `system_profiler SPDisplaysDataType` into a structured dictionary.

    Supports multiple GPUs, nested display info

    Args:
        text (str): Raw text output from system_profiler.

    Returns:
        dict: A dictionary mapping GPU names to their attributes and associated displays.
    """
    try:
        # gpu info
        systemProfilerOutput = subprocess.run(
            ["system_profiler", "SPDisplaysDataType"],
            capture_output=True,
            text=True,
            check=True
        )
        # split into lines
        lines = systemProfilerOutput.stdout.splitlines()
        gpuInfo = {}
        currentGpu = None
        currentDisplay = None
        displayList = []
        inDisplaysSection = False

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            indent = len(line) - len(line.lstrip())

            # Detect top-level GPU name
            if indent == 4 and line.endswith(":") and not stripped.startswith("Displays:"):
                currentGpu = stripped.rstrip(":")
                gpuInfo[currentGpu] = {"system_profiler_output": systemProfilerOutput.stdout}
                displayList = []
                inDisplaysSection = False

            # Start of Displays section
            elif indent == 6 and stripped == "Displays:":
                inDisplaysSection = True
                gpuInfo[currentGpu]["Displays"] = displayList

            # GPU metadata
            elif indent == 6 and ":" in stripped and not inDisplaysSection:
                key, value = map(str.strip, stripped.split(":", 1))
                gpuInfo[currentGpu][key] = value

            # New display name
            elif indent == 8 and stripped.endswith(":") and inDisplaysSection:
                currentDisplay = {"DisplayName": stripped.rstrip(":")}
                displayList.append(currentDisplay)

            # Display metadata
            elif indent >= 10 and ":" in stripped and currentDisplay is not None:
                key, value = map(str.strip, stripped.split(":", 1))
                currentDisplay[key] = value

        return gpuInfo

    except Exception as e:
        pglMessages.warning(f"Parsing failed with error: {e}")
        return {}

##############################################
# State for pglState
##############################################
@dataclass
class pglState(pglSerialize):
    version: dict = field(default_factory=dict)
    screenWidthPixels: int = 0
    screenHeightPixels: int = 0
    screenWidthDegrees: int = 0
    screenHeightDegrees: int = 0
    frameRate: int = 0
    
