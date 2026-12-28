################################################################
#   filename: pglCalibration.py
#    purpose: Handles calibration of display
#         by: JLG
#       date: September 18, 2025
################################################################

#############
# Import modules
#############
from contextlib import contextmanager
import numpy as np
import matplotlib.pyplot as plt
from ._pglComm import pglSerial
from .pglSettings import pglSettings, pglDisplaySettings, pglSettingsManager, pglTraitSettings
from traitlets import Unicode, Int, Instance, Dict, Tuple, Float, List, Bool, Enum, observe
from datetime import datetime
import time
import re
from pathlib import Path
from .pglExperiment import pglExperiment
from .pglBase import pglBase
from tqdm.notebook import tqdm
from traitlets import HasTraits
from .pglSerialize import pglSerialize
from .pglDevice import pglDigitalIODevice, pglAnalogInputDevice, pglAnalogTraceData
from .pglMessages import pglMessages
# scipy is imported where it is used, since importing it is slow (pglSettings imports this module for calibration names)
from .pglSettings import pglSettingsManager
from datetime import datetime, date as Date
from .pglStorage import pglStorage

################################################################
# Luminance calibration devices (photometers)
################################################################
class pglLuminanceCalibrationDevice():
    '''
    Base class for a photometer used to calibrate displays. It handles everything
    that does not depend on the hardware: settings, choosing and opening the serial
    port, connection instructions, printing and closing. Subclasses supply the
    hardware specific parts:

        settingsName, description: name used to select the device and its description
        serialParameters: dict of pglSerial arguments (baudrate, dataLen, parity, stopBits, timeout)
        connectInstructions: lines telling the user how to connect the device, shown in a
            confirm dialog before the serial port opens (empty: no dialog, e.g. the PR650,
            which shows its own dialog in _initDevice)
        supportsChromaticity: True if _measure returns CIE 1931 x,y with the luminance.
            That is all the color calibration needs (calibrateSpectrum, validateColor,
            validateImageColor): the RGB to XYZ conversion is made from the measured
            luminance and x,y of the primaries and the channel ramps.
        supportsSpectrum: True if the device also measures spectral radiance
            (_measureSpectrum). Spectra are saved and plotted with the color calibration,
            but are not used for color conversion.
        _initDevice(): put the device into remote mode, returns True on success
        _measure(): returns (luminance, x, y) or None if the measurement failed
            (x and y None if the device does not measure chromaticity)
        _measureSpectrum(): returns (wavelength, radiance) arrays (only if supportsSpectrum)

    For example, the Minolta CS-100A measures luminance and x,y (supportsChromaticity),
    and the PR650 also measures spectra (supportsChromaticity and supportsSpectrum). Add a
    device by subclassing, setting these attributes, implementing the functions and adding
    the class to implementedDevices().

    Create the default device (see pgl.calibrationDeviceSettings()) or a named one with:

        device = pglLuminanceCalibrationDevice.fromSettings()
        device = pglLuminanceCalibrationDevice.fromSettings("PR650")
    '''
    # hardware specific attributes, set by subclasses
    settingsName = ""
    description = "Unknown device"
    serialParameters = None
    connectInstructions = []
    # what the device measures besides luminance (see above)
    supportsChromaticity = False
    supportsSpectrum = False
    hasMeasurementOptions = False
    # whether the device needs its first command a set time after power on (settings.remoteModeDelay)
    hasRemoteModeDelay = False
    spectrumUnits = "W/(sr m2 nm)"
    # check that nothing covers the screen being measured, set by pglDisplayCalibration (see _measureUncovered)
    coveringCheck = None

    # ================================================================
    def __init__(self, settings=None, port=None, verbose=True):
        '''
        Connect to the calibration device.

        Args:
            settings: pglCalibrationDeviceSettings to use. None loads the saved settings for this device.
            port: serial port to use. None uses the saved port if it is still present, otherwise asks.
            verbose: print each measurement
        '''
        self.verbose = verbose
        self.serial = None
        self.isConnected = False
        self.lastMeasurement = None
        # when True, device error codes (e.g. low light) are recorded in lastError but not warned
        # about, for measurements that are expected to fail (searching for the lowest measurable level)
        self.quietErrors = False
        self.lastError = None
        # set by _initDevice when the user cancels one of its dialogs
        self.cancelled = False

        # get settings for this device
        if settings is None and self.settingsName:
            settings = pglSettingsManager.getCalibrationDeviceSettings(self.settingsName)
        self.settings = settings

        # devices without a serial connection (e.g. debug) are ready now
        if self.serialParameters is None:
            self.isConnected = self._initDevice()
            return

        # tell user how to connect the device
        if self.connectInstructions:
            from .pglDialog import pglDialogs
            if pglDialogs.confirm(f"Connect the {self.description}", title=f"Connect {self.description}", details="\n".join(self.connectInstructions), confirmButtonText="Connected") is not True:
                pglMessages.printHeader("Cancelled")
                return

        # open the serial port and put the device into remote mode. If the port
        # stops working while connecting (e.g. unplugged), ask what to do and try again
        portError = None
        while True:
            if not self._openSerial(port, portError): return
            if self._initDevice(): break
            # the user cancelled a dialog in _initDevice
            if self.cancelled:
                pglMessages.printHeader("Cancelled")
                self.close()
                return
            if self.serial is None or not self.serial.lost:
                pglMessages.warning(f"Could not initialize the {self.description}. Check that it is on and connected to {self.serial.port}, then create the device again.")
                self.close()
                return
            port, portError = self.serial.port, self.serial.lastError
            self.close()

        self.isConnected = True
        pglMessages.printHeader(f"{self.description} Connected")

    # ================================================================
    def __del__(self):
        '''
        Close the serial port when the device is deleted.
        '''
        self.close()

    # ================================================================
    def __repr__(self):
        port = f" on {self.serial.port}" if self.serial is not None and self.serial.isOpen() else ""
        return f"<{self.__class__.__name__}: {self.description}{port}>"

    # ================================================================
    @classmethod
    def implementedDevices(cls):
        '''
        Return the device classes that have settings (one entry each in pgl.calibrationDeviceSettings())
        '''
        return [pglLuminanceCalibrationDeviceMinolta, pglLuminanceCalibrationDevicePR650]

    # ================================================================
    @classmethod
    def defaultSettings(cls):
        '''
        Default pglCalibrationDeviceSettings for this device class.
        '''
        from .pglSettings import pglCalibrationDeviceSettings
        return pglCalibrationDeviceSettings(name=cls.settingsName, description=cls.description, deviceClass=cls.__name__, hasMeasurementOptions=cls.hasMeasurementOptions, hasRemoteModeDelay=cls.hasRemoteModeDelay)

    # ================================================================
    @staticmethod
    def fromSettings(settingsName=None, port=None, verbose=True):
        '''
        Create and connect the calibration device named in settings.

        Args:
            settingsName: device name such as "PR650" or "Minolta CS-100A". None uses the default device.
            port: serial port to use. None uses the saved port if it is still present, otherwise asks.
            verbose: print each measurement

        Returns:
            The connected device, or None if it could not be connected.
        '''
        settings = pglSettingsManager.getCalibrationDeviceSettings(settingsName)
        if settings is None: return None
        deviceClass = next((c for c in pglLuminanceCalibrationDevice.implementedDevices() if c.__name__ == settings.deviceClass), None)
        if deviceClass is None:
            pglMessages.warning(f"Calibration device {settings.name!r} names an unknown device class {settings.deviceClass!r}.")
            return None
        device = deviceClass(settings=settings, port=port, verbose=verbose)
        return device if device.isConnected else None

    # ================================================================
    def _openSerial(self, port=None, error=None):
        '''
        Open the serial port: the one passed in, else the saved one if it is still
        on the same adapter, else ask the user (best guess first). If the port does
        not open, a dialog offers to choose another port, try again or cancel. A newly
        chosen port is saved to the device settings. Returns True if the port opened.

        Args:
            port: serial port to open. None uses the saved port or asks.
            error: error from a port that just stopped working, to show the dialog before trying again
        '''
        from ._pglComm import pglSerial
        portIdentity = None
        preferredPort = self.settings.port if self.settings is not None else None
        preferredIdentity = self.settings.portIdentity if self.settings is not None else None
        title = f"Choose serial port for {self.description}"

        if port is None and self.settings is not None:
            # use saved port if it is still there
            port = self.settings.findSavedPort()
            if port is not None:
                self._print(f"Using saved serial port {port}. To change it use pgl.calibrationDeviceSettings()")
        if port is None:
            # otherwise discover
            portInfo = pglSerial.discoverPort(preferredPort=preferredPort, preferredIdentity=preferredIdentity, title=title)
            if portInfo is None:
                pglMessages.printHeader("Cancelled")
                return False
            port = portInfo["device"]
            portIdentity = pglSerial.portIdentity(portInfo)

        # open the port, asking what to do if it does not open
        while True:
            if error is None:
                self.serial = pglSerial(port=port, **self.serialParameters)
                if self.serial.isOpen(): break
                error = self.serial.lastError or "The port did not open"
            answer = self._askAboutPort(port, error)
            error = None
            if answer is None:
                pglMessages.printHeader("Cancelled")
                return False
            if answer == "choose":
                # no ports: ask again, so the adapter can be plugged in first
                if not pglSerial.listPorts():
                    error = "No serial ports found. Check that the USB-serial adapter is plugged in"
                    continue
                portInfo = pglSerial.discoverPort(preferredPort=preferredPort, preferredIdentity=preferredIdentity, title=title)
                if portInfo is None:
                    pglMessages.printHeader("Cancelled")
                    return False
                port = portInfo["device"]
                portIdentity = pglSerial.portIdentity(portInfo)

        # remember a newly chosen port
        if self.settings is not None and (self.serial.port != self.settings.port or portIdentity):
            if portIdentity is None:
                portInfo = next((p for p in pglSerial.listPorts() if p["device"] == self.serial.port), None)
                portIdentity = pglSerial.portIdentity(portInfo)
            self.settings.port = self.serial.port
            self.settings.portIdentity = portIdentity
            try:
                self.settings.save()
            except Exception as error:
                pglMessages.warning(f"Could not save serial port to calibration device settings: {error}", level=1)
        return True

    # ================================================================
    def _askAboutPort(self, port, error):
        '''
        Ask the user what to do when the serial port did not open or stopped working.
        Returns "choose" (pick another port), "retry" (same port) or None (cancel).
        '''
        from .pglDialog import pglDialogs
        chooseButton, retryButton = "Choose another port", "Try again"
        details = "\n".join([
            f"Error: {error}",
            "",
            "If the USB-serial adapter was unplugged or the computer slept, unplug it, plug it back in",
            "and click Try again. If its port name changed, click Choose another port.",
            "If no port appears, check that the adapter's driver is installed (for a Prolific PL2303",
            "adapter, the PL2303 Serial app from the App Store).",
        ])
        answer = pglDialogs.confirm(f"Could not use serial port {port} for the {self.description}", title=f"{self.description} serial port", details=details, confirmButtonText=None, additionalButtons=[chooseButton, retryButton])
        if answer == chooseButton: return "choose"
        if answer == retryButton: return "retry"
        return None

    # ================================================================
    def close(self):
        '''
        Close the serial port.
        '''
        serial = getattr(self, "serial", None)
        if serial is not None: serial.close()
        self.serial = None
        self.isConnected = False

    # ================================================================
    def _print(self, text, **kwargs):
        '''
        Print a message labelled with the device class
        '''
        pglMessages.print(f"({self.__class__.__name__}) {text}", **kwargs)

    # ================================================================
    def _reportError(self, code, errorTable):
        '''
        Warn about a device error code using the device's table of error messages. The
        error is kept in lastError, and not warned about when quietErrors is set.
        '''
        message = errorTable.get(code, "Unknown error")
        self.lastError = f"{message} (code {code})"
        if getattr(self, "quietErrors", False): return
        pglMessages.warning(f"({self.__class__.__name__}) Device error: {message} (code {code})", level=1)

    ################################################################
    # Measurement
    ################################################################
    # ================================================================
    def measure(self):
        '''
        Measure luminance. Returns luminance (units()), or None if the measurement failed.
        '''
        luminance, x, y = self.measureColor()
        return luminance

    # ================================================================
    def measureColor(self):
        '''
        Measure luminance and CIE 1931 chromaticity.

        Returns:
            (luminance, x, y). Everything is None if the measurement failed;
            x and y are None if the device does not measure chromaticity.
        '''
        if not self._checkConnected(): return (None, None, None)
        self.lastError = None
        result = self._measureUncovered(self._measure)
        if result is None: return (None, None, None)
        luminance, x, y = result
        self.lastMeasurement = {"luminance": luminance, "x": x, "y": y}
        if self.verbose: self._print(f"Luminance={luminance} {self.units()}, x={x}, y={y}")
        return (luminance, x, y)

    # ================================================================
    def measureSpectrum(self):
        '''
        Measure spectral radiance.

        Returns:
            (wavelength, radiance) numpy arrays, wavelength in nm and radiance in spectrumUnits,
            or None if the device cannot measure spectra or the measurement failed.
        '''
        if not self.supportsSpectrum:
            pglMessages.warning(f"{self.description} cannot measure spectra. Use a spectroradiometer, i.e. a device with supportsSpectrum, such as the PR650.")
            return None
        if not self._checkConnected(): return None
        result = self._measureUncovered(self._measureSpectrum)
        if result is None: return None
        wavelength, radiance = result
        if self.verbose: self._print(f"Spectrum: {len(wavelength)} wavelengths {wavelength[0]:g}-{wavelength[-1]:g} nm, peak {np.max(radiance):.4g} {self.spectrumUnits} at {wavelength[np.argmax(radiance)]:g} nm")
        return (wavelength, radiance)

    # ================================================================
    def _measureUncovered(self, measureFunction):
        '''
        Make a measurement with measureFunction while no other window covers the screen. With a
        coveringCheck (set by pglDisplayCalibration), waits until nothing covers the screen before
        measuring, and retakes a measurement if a window covered the screen when it finished.
        Returns what measureFunction returns, or None if the calibration was aborted while waiting.
        '''
        check = self.coveringCheck
        if check is None: return measureFunction()
        while True:
            # wait for the screen to be clear (False if the calibration was aborted meanwhile)
            if not check(wait=True): return None
            result = measureFunction()
            if check(wait=False): return result
            pglMessages.warning("A window covered the screen while it was being measured, so the measurement will be retaken.", level=1)

    # ================================================================
    def _checkConnected(self):
        '''
        Warn and return False if a serial device is not connected
        '''
        if self.serialParameters is None: return True
        if self.serial is not None and self.serial.isOpen(): return True
        pglMessages.warning(f"{self.description} is not connected. Create the device again to connect it.")
        return False

    # ================================================================
    def units(self):
        '''
        units that the device measures luminance in
        '''
        return 'cd/m2'

    ################################################################
    # Hardware specific functions (implemented by subclasses)
    ################################################################
    # ================================================================
    def _initDevice(self):
        '''
        Put the device into a state ready to measure. Returns True on success.
        '''
        return True

    # ================================================================
    def _measure(self):
        '''
        Make one measurement. Returns (luminance, x, y) or None on failure.
        '''
        pglMessages.warning(f"{self.__class__.__name__} does not implement _measure.")
        return None

    # ================================================================
    def _measureSpectrum(self):
        '''
        Make one spectral measurement. Returns (wavelength, radiance) or None on failure.
        '''
        pglMessages.warning(f"{self.__class__.__name__} does not implement _measureSpectrum.")
        return None


################################################################
# Debug device for testing without hardware
################################################################
class pglLuminanceCalibrationDeviceDebug(pglLuminanceCalibrationDevice):
    '''
    Calibration device that returns random measurements, for testing without hardware
    '''
    description = "Debug device"
    supportsChromaticity = True
    supportsSpectrum = True

    # ================================================================
    def _measure(self):
        '''
        Random luminance near a white chromaticity
        '''
        return (float(np.random.rand()), 0.31 + 0.01*np.random.randn(), 0.33 + 0.01*np.random.randn())

    # ================================================================
    def _measureSpectrum(self):
        '''
        Random mixture of three gaussian "primaries" from 380 to 780 nm in 4 nm steps
        '''
        wavelength = np.arange(380.0, 781.0, 4.0)
        weights = np.random.rand(3)
        radiance = sum(w * 0.01 * np.exp(-0.5*((wavelength-peak)/20.0)**2) for w, peak in zip(weights, (450, 540, 610)))
        return (wavelength, radiance)


################################################################
# Minolta CS-100A
################################################################
class pglLuminanceCalibrationDeviceMinolta(pglLuminanceCalibrationDevice):
    '''
    Minolta CS-100A luminance / chrominance meter
    '''
    settingsName = "Minolta CS-100A"
    description = "Minolta CS-100A"
    serialParameters = {"dataLen": 7, "parity": "e", "stopBits": 2, "baudrate": 4800, "timeout": 5.0}
    # measures luminance and x,y, but not spectra
    supportsChromaticity = True
    connectInstructions = [
        "Connect the Minolta CS-100A to the serial port.",
        "Hold down the F key and turn it on.",
        "The Minolta display should show the letter C. Click Connected when it does.",
    ]
    errorCodes = {
        '00': 'Offending command',
        '01': 'Setting error',
        '11': 'Memory value error',
        '10': 'Measuring range over',
        '19': 'Display range over',
        '20': 'EEPROM error',
        '30': 'Battery exhausted'
    }

    # ================================================================
    def _measure(self):
        '''
        Measure with the Minolta. Returns (luminance, x, y) or None.
        '''
        # send measurement command
        self.serial.write("MES\r\n")

        # read response
        r = self.serial.read()
        if r is None: return None

        try:
            # Convert bytes to string and strip whitespace/newlines
            s = r.decode('ascii').strip()

            # Check for error response
            if s.startswith('ER'):
                self._reportError(s[2:4], self.errorCodes)
                return None

            # Split at first comma to separate 'OK13' from the rest
            firstComma = s.index(',')
            rest = s[firstComma+1:]            # e.g., '  10.73, .4795, .4287'

            # Split the rest of the values and convert to float
            values = [float(v.strip()) for v in rest.split(',')]
            luminance, x, y = values
            return (luminance, x, y)

        except Exception as e:
            pglMessages.warning(f"Error parsing response ({r}): {e}", level=1)
            return None


################################################################
# PhotoResearch PR650 SpectraColorimeter
################################################################
class pglLuminanceCalibrationDevicePR650(pglLuminanceCalibrationDevice):
    '''
    PhotoResearch PR650 SpectraColorimeter. Measures luminance, CIE 1931 x,y
    and spectral radiance from 380 to 780 nm in 4 nm steps. Protocol from
    mgl's moncalib.m.
    '''
    settingsName = "PR650"
    description = "PhotoResearch PR650"
    serialParameters = {"baudrate": 9600, "dataLen": 8, "parity": "n", "stopBits": 1, "timeout": 1.0}
    supportsChromaticity = True
    supportsSpectrum = True
    hasMeasurementOptions = True
    hasRemoteModeDelay = True
    # no dialog before the port opens: _initDevice shows the connect dialog, whose click times power on
    connectInstructions = []
    # character(s) ending each command
    commandTerminator = "\n"
    # seconds from clicking (as the PR650 is turned on) to sending the first command, when there are no settings
    remoteModeDelay = 2.75
    # seconds to wait for a reply to the first command
    remoteModeReplyTime = 1.0
    # NAK (negative acknowledge) character: the PR650 answers every command with it in XFER mode
    nak = "\x15"
    # pause before the test measurement, so the PR650 has finished with the previous command
    testMeasurementPause = 0.3
    # seconds to wait for the first reply to the test measurement before sending it again, and number of tries
    testMeasurementRetryTime = 8.0
    testMeasurementTries = 3
    # how much to change remoteModeDelay after a try that was too early or too late (until both have
    # been seen, after which each try is halfway between them)
    remoteModeDelayStep = 0.75
    errorCodes = {
        0: 'Measurement okay', 1: 'No EOS signal at start of measurement', 3: 'No start signal',
        4: 'No EOS signal to start integration time', 5: 'DMA failure', 6: 'No EOS signal after changed to SYNC mode',
        7: 'Unable to sync to light source', 8: 'Sync lost during measurement', 10: 'Weak light signal',
        12: 'Unspecified hardware malfunction', 13: 'Software error', 14: 'No sample in L*u*v* or L*a*b* calculation',
        16: 'Adaptive integration taking too much time finding correct integration time, indicating a possibly variable light source',
        17: 'Main battery is low', 18: 'Low light level', 19: 'Light level too high (overload)',
        20: 'No sync signal', 21: 'RAM error', 29: 'Corrupted data', 30: 'Noisy signal',
    }

    # ================================================================
    def _command(self, command):
        '''
        Send a command to the PR650
        '''
        self.serial.write(command + self.commandTerminator)

    # ================================================================
    def _measurementTimeout(self):
        '''
        Seconds to wait for a measurement: adaptive integration can take several seconds in low light
        '''
        integrationTime = self.settings.integrationTimeMs if self.settings is not None else 0
        averageCount = self.settings.averageCount if self.settings is not None else 1
        perMeasurement = 6.0 if integrationTime == 0 else integrationTime / 1000.0
        return 10.0 + 2.0 * perMeasurement * averageCount

    # ================================================================
    def _initDevice(self):
        '''
        Put the PR650 into remote control mode. A few seconds after power on it shows
        "REMOTE MODE (CTRL)" and waits briefly for a command; with none it calibrates
        and goes to local mode, and a command before that (in its first seconds) puts it
        in XFER (data transfer) mode instead, where it answers every command with NAK.
        The user clicks a dialog button as they turn it on, and remoteModeDelay seconds
        later one command (backlight on) is sent. Only the first command decides the mode,
        so it is not repeated. A test measurement follows straight away, since without one
        the PR650 drops back to local mode; it is resent if nothing comes back. Backlight off
        and the measurement settings follow, each waiting for its reply (the PR650 gets upset
        if hurried). Every step is printed with the time since power on.

        A NAK reply means XFER mode (too early), so the delay is increased for the next try.
        If nothing comes back, the user says what the display shows (XFER: too early,
        Press MEASURE: too late) and the delay is adjusted. Once there has been a too early
        and a too late try, each try is halfway between them. A delay that was adjusted is
        saved in the device settings.
        '''
        from .pglDialog import pglDialogs
        delay = self.settings.remoteModeDelay if self.settings is not None else self.remoteModeDelay
        startDelay = delay
        # longest delay that was too early (XFER) and shortest that was too late (local mode)
        tooEarly, tooLate = None, None
        # what happened on the last try, shown in the next connect dialog
        lastResult = None
        while True:
            # the click on the confirm button is the moment of power on
            details = "\n".join(([lastResult, ""] if lastResult else []) + [
                f"1. The PR650 should be connected to {self.serial.port} and turned OFF.",
                "2. Click \"Turning it on now\" at the same moment you switch it on.",
                f"3. {delay:.2f} s later pgl sends one command, which puts it in remote mode, then takes a",
                "   test measurement straight away (without one it drops back to local mode).",
                "4. If that does not work, the delay is adjusted for the next try (you may be asked",
                "   what the display shows).",
                "",
                "The PR650 enters remote mode only if a command arrives while it shows REMOTE MODE (CTRL)",
                "a few seconds after power on: earlier puts it in XFER (data transfer) mode, later leaves it",
                "in local mode (Press MEASURE). The delay is saved in pgl.calibrationDeviceSettings().",
            ])
            if pglDialogs.confirm("Turn on the PR650", title="Connect the PR650", details=details, confirmButtonText="Turning it on now") is not True:
                self.cancelled = True
                return False
            clickTime = time.time()
            self._connectStartTime = clickTime

            # wait out the PR650's start up, then send one command (backlight on)
            self._print(f"Sending the first command {delay:.2f} s after power on...")
            time.sleep(delay)
            reply = self._exchange("B3", timeout=self.remoteModeReplyTime)
            if self.serial.lost: return False
            result = "xfer" if self._isNak(reply) else None
            if result is None:
                self._print(f"{self._elapsed()}" + ("PR650 answered" if reply else "No answer to B3 (it may not reply to it)") + ", taking a test measurement")
                # measure straight away (the PR650 drops back to local mode without one), which
                # confirms remote mode. Settings follow the test measurement.
                time.sleep(self.testMeasurementPause)
                parsed = self._testMeasurement()
                if self.serial.lost: return False
                if parsed == "xfer": result = "xfer"
                elif parsed is not None:
                    quality, luminance, x, y = parsed
                    status = "ok" if quality == 0 else f"{self.errorCodes.get(quality, 'unknown error')} (code {quality})"
                    self._print(f"{self._elapsed()}Test measurement: Y={luminance}, x={x}, y={y} [{status}]")
                    # backlight off (so it does not add light) and measurement parameters: integration time
                    # (0 = adaptive, else 10-6000 ms), number of averages (1-99) and units (1 = cd/m2 / lux, 0 = footLamberts)
                    self._exchange("B0")
                    integrationTime = self.settings.integrationTimeMs if self.settings is not None else 0
                    averageCount = self.settings.averageCount if self.settings is not None else 1
                    self._exchange(f"S,,,,,{integrationTime},{averageCount},1")
                    self._connectStartTime = None
                    if delay != startDelay: self._saveRemoteModeDelay(delay)
                    self._print("PR650 is in remote mode")
                    return True
            self._connectStartTime = None

            # NAK: XFER mode, so the command came too early
            if result == "xfer":
                self._print(f"PR650 answered NAK: it is in XFER mode, so the command at {delay:.2f} s came too early")
            else:
                # no answer: ask what the display shows
                xferButton, localButton, otherButton = "REMOTE MODE (XFER)", "Press MEASURE", "Something else"
                answer = pglDialogs.confirm(
                    "The PR650 did not answer. What does its display show?",
                    title="PR650 did not answer",
                    details="\n".join([
                        f"{xferButton}: the first command came too early.",
                        f"{localButton} (or F for next screen): it is in local mode, the command came too late.",
                        f"{otherButton}: try again with the same delay. If it keeps failing, check the cable and",
                        f"the serial port ({self.serial.port}) in pgl.calibrationDeviceSettings().",
                    ]),
                    confirmButtonText=None, additionalButtons=[xferButton, localButton, otherButton],
                )
                if answer is False:
                    self.cancelled = True
                    return False
                result = {xferButton: "xfer", localButton: "local"}.get(answer)

            # next delay: halfway between a too early and a too late try, else one step from the last
            if result == "xfer": tooEarly = delay if tooEarly is None else max(tooEarly, delay)
            elif result == "local": tooLate = delay if tooLate is None else min(tooLate, delay)
            lastDelay = delay
            if result is not None:
                if tooEarly is not None and tooLate is not None: delay = (tooEarly + tooLate) / 2
                elif tooEarly is not None: delay = tooEarly + self.remoteModeDelayStep
                else: delay = max(0.25, tooLate - self.remoteModeDelayStep)
            lastResult = {"xfer": f"Last try: {lastDelay:.2f} s was too early (XFER mode). Trying {delay:.2f} s.",
                          "local": f"Last try: {lastDelay:.2f} s was too late (local mode). Trying {delay:.2f} s."}.get(result, f"Last try at {lastDelay:.2f} s did not work. Trying the same delay again.")
            self._print(f"Turn the PR650 OFF for the next try: the command will be sent {delay:.2f} s after you click.")

    # ================================================================
    def _exchange(self, command, timeout=1.0):
        '''
        Send a command and return the reply lines: waits up to timeout seconds for the
        first line, then for more until none arrive for 0.2 s. Replies are printed.
        '''
        self._command(command)
        # the PR650 gets upset if hurried (PsychoPy's PR650 driver)
        time.sleep(0.1)
        lines = []
        line = self.serial.readLine(timeout=timeout)
        while line is not None:
            lines.append(line)
            line = self.serial.readLine(timeout=0.2)
        if lines: self._print(f"{self._elapsed()}{command} -> {lines}")
        return lines

    # ================================================================
    def _isNak(self, lines):
        '''
        Whether any reply line contains NAK, which the PR650 sends for every command in XFER mode
        '''
        return any(self.nak in line for line in lines)

    # ================================================================
    def _elapsed(self):
        '''
        While connecting, a "t=1.23 s: " prefix giving the time since the PR650 was turned on
        '''
        startTime = getattr(self, "_connectStartTime", None)
        return "" if startTime is None else f"t={time.time() - startTime:.2f} s: "

    # ================================================================
    def _testMeasurement(self):
        '''
        Take the test measurement after entering remote mode (command M1), sending it again if
        nothing at all comes back within testMeasurementRetryTime seconds. Every reply is printed.
        Returns (quality, luminance, x, y), "xfer" if it answered NAK (XFER mode), or None if no measurement came back.
        '''
        for iTry in range(self.testMeasurementTries):
            self._print(f"{self._elapsed()}Sending M1 (test measurement, try {iTry + 1} of {self.testMeasurementTries})")
            self._command("M1")
            # wait for the reply to start, then read until a measurement line (the full measurement time)
            line = self.serial.readLine(timeout=self.testMeasurementRetryTime)
            if line is None:
                if self.serial.lost: return None
                self._print(f"{self._elapsed()}No reply to M1 within {self.testMeasurementRetryTime:g} s")
                continue
            self._print(f"{self._elapsed()}M1 -> {line!r}")
            if self._isNak([line]): return "xfer"
            parsed = self._parseMeasurement(line)
            if parsed is None: parsed = self._readMeasurement(self._measurementTimeout(), printOther=True)
            if parsed is not None: return parsed
        return None

    # ================================================================
    def _saveRemoteModeDelay(self, delay):
        '''
        Save the delay that put the PR650 in remote mode, so the next connection starts from it
        '''
        if self.settings is None or abs(self.settings.remoteModeDelay - delay) < 1e-6: return
        self.settings.remoteModeDelay = round(delay, 2)
        try:
            self.settings.save()
            self._print(f"Saved remote mode delay of {self.settings.remoteModeDelay:.2f} s to the PR650 settings")
        except Exception as error:
            pglMessages.warning(f"Could not save remote mode delay to calibration device settings: {error}", level=1)

    # ================================================================
    @staticmethod
    def _parseMeasurement(line):
        '''
        Parse a PR650 measurement line "QQ,U,Y.YYYYEsee,.xxxx,.yyyy" into (quality, luminance, x, y), or None
        '''
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5: return None
        try:
            return (int(fields[0]), float(fields[2]), float(fields[3]), float(fields[4]))
        except ValueError:
            return None

    # ================================================================
    def _measure(self):
        '''
        Measure luminance and x, y (command M1). Returns (luminance, x, y) or None.
        '''
        self._command("M1")
        timeout = self._measurementTimeout()
        parsed = self._readMeasurement(timeout)
        if parsed is None:
            pglMessages.warning(f"No measurement received from the PR650 within {timeout:.0f} s. Check that it is in remote mode.", level=1)
            self._discardLateReply()
            return None
        if parsed == "xfer":
            pglMessages.warning("The PR650 answered NAK, so it is in XFER mode rather than remote control mode. Turn it off and create the device again to reconnect.")
            return None
        quality, luminance, x, y = parsed
        if quality != 0:
            self._reportError(quality, self.errorCodes)
            return None
        return (luminance, x, y)

    # ================================================================
    def _readMeasurement(self, timeout, printOther=False):
        '''
        Wait up to timeout seconds for a measurement line, skipping anything else
        (printed if printOther). Returns (quality, luminance, x, y), "xfer" if the PR650
        answered NAK (XFER mode), or None if none arrived.
        '''
        startTime = time.time()
        while (remaining := timeout - (time.time() - startTime)) > 0:
            line = self.serial.readLine(timeout=remaining)
            if line is None: break
            if self.nak in line: return "xfer"
            parsed = self._parseMeasurement(line)
            if parsed is not None: return parsed
            if printOther: self._print(f"Skipped reply from PR650: {line!r}")
        return None

    # ================================================================
    def _discardLateReply(self, quietTime=1.0):
        '''
        After a timeout, the PR650 may still be measuring. Wait for its late reply
        and discard it, so it is not taken as the result of the next command.

        Args:
            quietTime (float): seconds without any data that mean the PR650 has finished
        '''
        startTime = time.time()
        lines = []
        # wait up to one more measurement time for the reply to start, then until it stops
        line = self.serial.readLine(timeout=self._measurementTimeout())
        while line is not None and (time.time() - startTime) < 2 * self._measurementTimeout():
            lines.append(line)
            line = self.serial.readLine(timeout=quietTime)
        if lines: self._print(f"Discarded late reply from PR650: {lines[:2]}")

    # ================================================================
    @staticmethod
    def _parseSpectrum(lines):
        '''
        Parse PR650 spectral data lines. A header line carries the quality code,
        followed by lines of "wavelength,radiance". Returns (quality, wavelength, radiance).
        '''
        quality = None
        wavelength = []
        radiance = []
        for line in lines:
            fields = [field.strip() for field in line.split(",")]
            # header line: quality code first, not a wavelength,radiance pair
            if quality is None and not wavelength and len(fields) != 2 and fields[0].isdigit():
                quality = int(fields[0])
                continue
            if len(fields) != 2: continue
            try:
                w, r = float(fields[0]), float(fields[1])
            except ValueError:
                continue
            # spectral lines have wavelengths in the visible range
            if 300 <= w <= 900:
                wavelength.append(w)
                radiance.append(r)
        return (quality, np.array(wavelength), np.array(radiance))

    # ================================================================
    def _measureSpectrum(self, lastWavelength=780.0):
        '''
        Measure spectral radiance (measure with M0, then dump spectral data with D5).
        Returns (wavelength, radiance) or None.
        '''
        self._command("M0")
        self._command("D5")

        # read lines until the last wavelength arrives
        timeout = self._measurementTimeout()
        startTime = time.time()
        lines = []
        while (time.time() - startTime) < timeout:
            line = self.serial.readLine(timeout=timeout - (time.time() - startTime))
            if line is None: break
            lines.append(line)
            fields = line.split(",")
            try:
                if len(fields) == 2 and float(fields[0]) >= lastWavelength: break
            except ValueError:
                pass

        quality, wavelength, radiance = self._parseSpectrum(lines)
        if quality not in (None, 0):
            self._reportError(quality, self.errorCodes)
            return None
        if len(wavelength) == 0:
            pglMessages.warning(f"No spectral data received from the PR650 within {timeout:.0f} s. Received: {lines[:3]}", level=1)
            self._discardLateReply()
            return None
        if wavelength[-1] < lastWavelength:
            pglMessages.warning(f"Spectral data from the PR650 stopped at {wavelength[-1]:.0f} nm (expected up to {lastWavelength:.0f} nm) within {timeout:.0f} s.", level=1)
            self._discardLateReply()
            return None
        return (wavelength, radiance)


##########################
# Calibration class
##########################
class pglDisplayCalibration():
    '''
    Runs calibration for a display
    '''
    def __init__(self, pgl, luminanceCalibrationDevice = None, digitalIODevice : pglDigitalIODevice = None, analogInputDevice: pglAnalogInputDevice = None):
        '''
        Initialize the calibration.

        Args:
            pgl: pgl instance
            luminanceCalibrationDevice: pglLuminanceCalibrationDevice, or the name of a device in
                pgl.calibrationDeviceSettings() such as "PR650". If None, the default device is
                connected when a luminance or spectrum calibration starts.
            digitalIODevice: pglDigitalIODevice for temporal calibration
            analogInputDevice: pglAnalogInputDevice for temporal calibration
        '''
        # keep pgl reference
        self.pgl = pgl

        # make a dict for where to save calibration data
        self.calibrationModeSaveLocation = {
            "minsearch": "init",
            "minmax": "init",
            "full": "calibration",
            "done": "None",
        }
        
        # value for how close to min and max a value can be
        # to just be considered min or max when doing the
        # search for min and max values
        self.epsilon = 0.001
        # number of times to try a measurement before recording it as failed (NaN)
        self.nMeasurementTries = 3
        # seconds to let the display settle after showing a color before measuring it (color validation)
        self.colorSettleTime = 0.5
        # seconds a validation movie plays before it is measured (it holds its last frame while measured)
        self.movieSettleTime = 1.0
        # set when the end key (escape) is pressed during a calibration
        self.aborted = False
        # set by requestCancel (e.g. a Cancel button of a calibration launcher): kept until clearCancel
        self.cancelRequested = False
        # the experiment a temporal validation is running, so a cancel can end it
        self._runningExperiment = None
        # keepScreenOpen: whether temporal calibrations and validations leave their screen open
        # for the next one, the experiment whose screen is open, and the pgl that reconstructs
        # validation stimuli in a hidden window meanwhile
        self._keepScreen = False
        self._keptScreenExperiment = None
        # keepScreenOpen(steps=): the steps that use the screen, and how many have ended
        self._keepScreenSteps = None
        self._screenStepsEnded = 0
        self._reconstructionPGL = None

        # set the devices. A device that did not connect (or was cancelled) leaves the object usable:
        # calibrations then stop with a warning instead of failing on a half made object
        self.digitalIODevice = None
        self.analogInputDevice = None
        if not self.addLuminanceCalibrationDevice(luminanceCalibrationDevice):
            pglMessages.warning("No luminance calibration device is connected, so calibrations will stop until one is. Create pglDisplayCalibration again to retry the connection.")
        if not self.addDigitalIODevice(digitalIODevice): return
        if not self.addAnalogInputDevice(analogInputDevice): return
    
    def addLuminanceCalibrationDevice(self, luminanceCalibrationDevice = None):
        ''''
        add a luminanceCalibrationDevice to run luminanceCalibrations
        
        Args:
            luminanceCalibrationDevice: pglLuminanceCalibrationDevice for measuring luminance, or the
                name of a device in pgl.calibrationDeviceSettings() (e.g. "PR650") to connect it
        '''
        self.luminanceCalibrationDevice = None
        # a requested device that did not connect is not replaced by the default one later
        self.luminanceCalibrationDeviceFailed = False
        # connect a device by name
        if isinstance(luminanceCalibrationDevice, str):
            luminanceCalibrationDevice = pglLuminanceCalibrationDevice.fromSettings(luminanceCalibrationDevice)
            if luminanceCalibrationDevice is None:
                self.luminanceCalibrationDeviceFailed = True
                return False
        if luminanceCalibrationDevice is not None:
            # check luminance calibration device
            if not isinstance(luminanceCalibrationDevice, pglLuminanceCalibrationDevice):
                pglMessages.warning("luminanceCalibrationDevice must be a pglLuminanceCalibrationDevice or the name of a device in pgl.calibrationDeviceSettings().", level=2)
                return False
            self.luminanceCalibrationDevice = luminanceCalibrationDevice        
            self.luminanceCalibrationDevice.verbose = False
            # measurements wait while another window covers the calibration screen
            self.luminanceCalibrationDevice.coveringCheck = self._screenUncovered
        return True

    def addDigitalIODevice(self, digitalIODevice : pglDigitalIODevice = None):
        ''''
        add a digitalIODevice
        
        Args:
            digitalIODevice: pglDigitalIODevice for digital IO
        '''
        self.digitalIODevice = None
        
        # check digitalIO device
        if digitalIODevice is not None:
            if not isinstance(digitalIODevice, pglDigitalIODevice):
                pglMessages.warning("digitalIODevice must be of type pglDigitalIODevice.", level=2)
                return False
            self.digitalIODevice = digitalIODevice
        return True

    def addAnalogInputDevice(self, analogInputDevice : pglAnalogInputDevice = None):
        ''''
        add a analogInputDevice
        
        Args:
            analogInputDevice: pglAnalogInputDevice for analog input
        '''
        self.analogInputDevice= None
        
        # check analogInputDevice device
        if analogInputDevice is not None:
            if not isinstance(analogInputDevice, pglAnalogInputDevice):
                pglMessages.warning("analogInputDevice must be of type analogInputDevice.", level=2)
                return False
            self.analogInputDevice = analogInputDevice

        return True

    # ================================================================
    def oscilloscope(self, channels="AIN0", *, timeSpan=0.1, voltageRange=10.0, scanRate=10000.0, trigger=None, triggerLevel=0.0, differential=False):
        '''
        Watch the photodiode amplifier's output live, like an oscilloscope, before a temporal
        calibration: e.g. to check its gain, offset, noise and whether it clips.

        Opens a window on the analog input device's traces until it is closed. The vertical scale
        is the full input range (±voltageRange), and the window has channel buttons and controls
        for the time span, input range, scan rate and a trigger. See pglOscilloscope for the
        arguments.

        Example:
            c.oscilloscope()                                   # AIN0, 100 ms across, ±10 V
            c.oscilloscope(timeSpan=0.05, trigger="rising", triggerLevel=1.0)
            c.oscilloscope(differential=True)                  # AIN0 − AIN1: amp output on AIN0, its BNC shield on AIN1
        '''
        device = self.analogInputDevice
        if device is None:
            pglMessages.warning("oscilloscope needs an analog input device. Add one with c.addAnalogInputDevice(pglLabJack()), then try again.")
            return
        from .pglOscilloscope import pglOscilloscope
        pglOscilloscope(device, channels, timeSpan=timeSpan, voltageRange=voltageRange, scanRate=scanRate, trigger=trigger, triggerLevel=triggerLevel, differential=differential).run()

    # ================================================================
    def requestCancel(self):
        '''
        Stop the calibration that is running, as the end key (escape) does: it stops at its next
        check (e.g. after the current measurement) and saves nothing more. Safe to call from
        another thread (e.g. a Cancel button). Stays in effect, including for calibrations
        started later, until clearCancel().
        '''
        self.cancelRequested = True
        self.aborted = True
        # a running validation experiment ends at its next frame
        experiment = self._runningExperiment
        if experiment is not None: experiment.state.experimentDone = True

    # ================================================================
    def clearCancel(self):
        '''Clear a cancel (requestCancel) before starting another calibration.'''
        self.cancelRequested = False
        self.aborted = False

    # ================================================================
    @contextmanager
    def keepScreenOpen(self, steps=None):
        '''
        Keep the screen open between temporal calibrations and validations: inside the
        with block, calibrateTemporal, validateTemporal and validateTemporalSinusoid leave the
        screen open when their measurement ends, and the next one on the same display takes
        it over instead of opening its own (each is still its own experiment, saved as
        before). The screen closes, restoring the display (its resolution and gamma table),
        when the measurement of the last of steps (the number of those calls in the block)
        ends, before that step's analysis (e.g. reconstructing a validation's stimulus);
        otherwise at the end of the block, or when a step fails.

        Args:
            steps (int, optional): how many calibrations and validations the block runs; None
                keeps the screen open until the block ends

        Example:
            with c.keepScreenOpen(steps=3):
                data = c.calibrateTemporal(settings)
                c.validateTemporal(settings, temporalCalibration=data.getCalibrationName())
                c.validateTemporalSinusoid(settings, temporalCalibration=data.getCalibrationName())
        '''
        outer = (self._keepScreen, self._keepScreenSteps, self._screenStepsEnded)
        self._keepScreen, self._keepScreenSteps, self._screenStepsEnded = True, steps, 0
        try:
            yield self
        finally:
            self._keepScreen, self._keepScreenSteps, self._screenStepsEnded = outer
            if not self._keepScreen: self._closeKeptScreen()

    # ================================================================
    def _screenToTakeOver(self, settings):
        '''
        The experiment whose open screen (keepScreenOpen) an experiment with settings takes
        over: one on the same display, else None (closing one kept open on another display)
        '''
        e = self._keptScreenExperiment
        if e is None: return None
        display = getattr(e.state, "display", None)
        if self.pgl.isOpen() and display is not None and display.uuid == settings.displays[0].uuid: return e
        self._closeKeptScreen()
        return None

    # ================================================================
    def _keepScreenOf(self, e, failed=False):
        '''After the measurement of a temporal calibration or validation experiment e ends: keep its screen open for the next one (keepScreenOpen), or close it if the step failed or was the last of its steps'''
        if not self._keepScreen: return
        self._screenStepsEnded += 1
        if not self.pgl.isOpen(): return
        # e has the screen if it opened or took it over (it is the one that knows how to restore the display)
        if getattr(e.state, "openScreen", False): self._keptScreenExperiment = e
        lastStep = self._keepScreenSteps is not None and self._screenStepsEnded >= self._keepScreenSteps
        if failed or lastStep: self._closeKeptScreen()

    # ================================================================
    def _closeKeptScreen(self):
        '''Close the screen kept open by keepScreenOpen, restoring the display as its experiment opened it'''
        e, self._keptScreenExperiment = self._keptScreenExperiment, None
        if e is None or not self.pgl.isOpen(): return
        e.settings.closeScreenOnEnd = True
        try:
            e.endScreen(clearScreen=False)
        except Exception as error:
            pglMessages.warning(f"Could not close the calibration screen cleanly ({type(error).__name__}: {error}); closing every PGL screen.", level=1)
            self.pgl.cleanUp()

    # ================================================================
    def _getReconstructionPGL(self):
        '''The pgl that reconstructs validation stimuli: this calibration's own, unless its screen is open (keepScreenOpen), then a second one, which opens its own hidden window'''
        if not self.pgl.isOpen(): return self.pgl
        if self._reconstructionPGL is None:
            from ._graphics import pgl
            self._reconstructionPGL = pgl()
        return self._reconstructionPGL

    # ================================================================
    @staticmethod
    def _experimentSettings(settingsName):
        '''
        pglExperiment arguments that open the display with settingsName: the name of saved PGL
        settings (None for the default ones), or pglSettings themselves, e.g. made with
        pglSettingsManager.getSettings(displayName=...) to calibrate a display that no saved
        settings use (as the calibration launchers do)
        '''
        if isinstance(settingsName, pglSettings): return {"settings": settingsName}
        return {"settingsName": settingsName}

    # ================================================================
    @staticmethod
    def _settingsLabel(settingsName):
        '''Name of the settings for messages: the name given, or the name of pglSettings given'''
        return settingsName.name if isinstance(settingsName, pglSettings) else settingsName

    # ================================================================
    def _settingsRecord(self, settingsName, e):
        '''
        The settings name and settings a calibration records: pglSettings given are recorded as
        they are; a name (None meaning the default settings, recorded by the name of the
        settings the display opened with) is recorded with the saved settings of that name
        '''
        if isinstance(settingsName, pglSettings): return settingsName.name, e.settings
        if settingsName is None: settingsName = e.settings.name
        return settingsName, pglSettingsManager.getSettings(settingsName)

    # ================================================================
    def _calibrationScreenOpened(self, e):
        '''
        Call after a calibration screen opens. Shows pgl messages, which experiments hide while
        the screen is open unless settings.verbose (endScreen restores the setting), and starts
        watching for the experiment's end key (escape) to abort the calibration.
        '''
        pglMessages.setEnabledTypes(None)
        self._calibrationExperiment = e
        # a cancel requested before the screen opened still holds
        self.aborted = self.cancelRequested
        if getattr(e.state, "endKeyCode", None) is not None:
            pglMessages.print(f"Press {e.settings.endKey} to abort the calibration (it stops after the current measurement).")

    # ================================================================
    def _checkAbort(self):
        '''
        Whether the calibration should stop: True once the end key (escape) has been pressed on the
        open calibration screen. Measurement loops call this before each measurement.
        '''
        if getattr(self, "aborted", False): return True
        e = getattr(self, "_calibrationExperiment", None)
        keyCode = getattr(getattr(e, "state", None), "endKeyCode", None)
        if keyCode is None: return False
        try:
            events = list(self.pgl.poll())
        except Exception:
            return False
        if any(getattr(event, "type", None) == "keyboard" and getattr(event, "keyCode", None) == keyCode for event in events):
            self.aborted = True
            pglMessages.print("")
            pglMessages.printHeader(f"{e.settings.endKey} pressed: stopping the calibration")
        return self.aborted

    # ================================================================
    def _screenUncovered(self, wait=True):
        '''
        Whether no other window covers the calibration screen (see pgl.getCoveringWindows), so
        that it can be measured. With wait, a covered screen is reported, then waited on until it
        is clear and has had colorSettleTime to settle. Returns True when the screen is clear (or
        no screen is open), False if it is covered (without wait) or if the end key (escape) was
        pressed while waiting.
        '''
        if not self.pgl.isOpen(): return True
        covering = self.pgl.getCoveringWindows()
        if not covering: return True
        if not wait: return False
        owners = ", ".join(sorted({window["owner"] for window in covering}))
        pglMessages.warning(f"A window from {owners} is covering the calibration screen. Measurements are paused until it is closed. Close it, or press the end key to abort. Shielding the screen (the shieldWindow setting in pgl.settings()) keeps pop-ups from covering it.", level=1)
        while covering:
            if self._checkAbort(): return False
            self.pgl.waitSecs(0.5)
            covering = self.pgl.getCoveringWindows()
        pglMessages.print("Nothing covers the calibration screen now, resuming measurements.")
        self.pgl.waitSecs(self.colorSettleTime)
        return True

    # ================================================================
    def _abortCalibration(self, e=None):
        '''
        End an aborted calibrateLuminance: close the screen if it is still open and say so.
        Results of the step that was stopped are not saved. Returns None.
        '''
        if e is not None and self.pgl.isOpen(): e.endScreen()
        pglMessages.printHeader("Calibration aborted")
        pglMessages.print("The step that was running was stopped and its results were not saved. Steps that finished and were saved are kept.")
        return None

    # ================================================================
    def _getLuminanceCalibrationDevice(self):
        '''
        Return the attached luminance calibration device, connecting the default
        device from pgl.calibrationDeviceSettings() if none is attached.
        '''
        # a device that failed or was cancelled when this object was made is not retried here
        if getattr(self, "luminanceCalibrationDeviceFailed", False): return None
        if getattr(self, "luminanceCalibrationDevice", None) is None:
            pglMessages.message("No luminance calibration device attached, connecting the default device (see pgl.calibrationDeviceSettings())")
            device = pglLuminanceCalibrationDevice.fromSettings()
            if device is None: return None
            self.addLuminanceCalibrationDevice(device)
        return self.luminanceCalibrationDevice

    # ================================================================
    def _getColorCalibrationDevice(self, purpose="Color calibration"):
        '''
        Return the calibration device (see _getLuminanceCalibrationDevice) if it measures CIE
        x,y, which the color calibration and validations need; otherwise warn and return None.
        Spectra are not needed (any device with supportsChromaticity, e.g. the Minolta
        CS-100A or the PR650).
        '''
        device = self._getLuminanceCalibrationDevice()
        if device is None:
            pglMessages.warning("No calibration device connected. Connect one with pgl.calibrationDeviceSettings() or pass a device to pglDisplayCalibration.")
            return None
        if not device.supportsChromaticity:
            pglMessages.warning(f"{purpose} needs a device that measures CIE x,y as well as luminance, which the {device.description} does not. Use one such as the Minolta CS-100A or the PR650, e.g. pglDisplayCalibration(pgl, 'PR650').")
            return None
        return device

    @property
    def calibrationMode(self):
        '''
        Get the current calibration mode.
        '''
        return self._calibrationMode
    @calibrationMode.setter
    def calibrationMode(self, mode):
        '''
        Set the current calibration mode.
        '''
        validModes = ["minmax", "minsearch", "full", "done"]
        if mode not in validModes:
            pglMessages.warning(f"Invalid calibration mode: {mode}. Valid modes are: {validModes}")
            return
        self._calibrationMode = mode
        # get save location for current mode
        self.saveLocation = self.calibrationModeSaveLocation.get(mode, "None")
    def __del__(self):
        '''
        Destructor for the calibration class.
        '''
        pass

    def calibrateTemporal(
        self, settingsName=None, settings=None, displayName=None,
        displaySettings=None, waitToStart=None, *,
        photodiodeChannel="AIN0", scanRate=5000.0, voltageRange=10.0, minimumAmplitude=0.01, useBatch=True,
        numRepeats=30, stimulusDurationFrames=(2, 3, 8, 0),
    ):
        """
        Record and analyze photodiode onset relative to drawablePresented.

        photodiodeChannel is the LabJack analog input the photodiode amplifier is
        connected to (default "AIN0"). Only that channel is recorded, at scanRate
        samples/s (default 5000) on the +/-voltageRange V input range (default 10;
        the LabJack T7 also has 1, 0.1 and 0.01), whatever the analog channels of
        the settings' LabJack preset are. A smaller range measures small photodiode
        signals more finely, but clips any that go past it.
        minimumAmplitude is an explicit detector acceptance threshold in volts.
        Digital output is not required to establish the analog clock origin.

        Display/experiment resources are owned by this operation. Supplied
        analog/digital devices remain caller-owned and are never closed here.
        """
        from copy import deepcopy
        from numbers import Integral, Real
        from pathlib import Path

        if self.analogInputDevice is None:
            raise RuntimeError("An analog input device is required.")
        required = (
            "collectClockCalibration", "fitClockCalibrations",
            "getClockEvents", "getAnalogReadStatus",
        )
        if any(not callable(getattr(self.analogInputDevice, name, None)) for name in required):
            raise RuntimeError(
                "This presentation-relative path requires a clock-calibrated "
                "analog driver. Legacy sync-relative analysis remains separate."
            )
        if type(useBatch) is not bool:
            raise TypeError("useBatch must be Boolean.")
        if (
            isinstance(numRepeats, (bool, np.bool_))
            or not isinstance(numRepeats, Integral) or numRepeats < 1
        ):
            raise ValueError("numRepeats must be a positive integer.")
        if not isinstance(photodiodeChannel, str) or re.fullmatch(r"AIN[0-9]+", photodiodeChannel) is None:
            raise ValueError('photodiodeChannel must be a LabJack analog input name such as "AIN0".')
        if (
            isinstance(scanRate, (bool, np.bool_)) or not isinstance(scanRate, Real)
            or not np.isfinite(scanRate) or not 0 < scanRate <= 100000
        ):
            raise ValueError("scanRate must be between 0 and 100000 samples/s.")
        if (
            isinstance(minimumAmplitude, (bool, np.bool_))
            or not isinstance(minimumAmplitude, Real)
            or not np.isfinite(minimumAmplitude) or minimumAmplitude <= 0
        ):
            raise ValueError("minimumAmplitude must be positive and finite.")
        durations = list(stimulusDurationFrames)
        if (
            len(durations) != 4
            or any(
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Integral) or value < 0
                for value in durations
            )
            or durations[1] < 1 or durations[2] + durations[3] < 1
        ):
            raise ValueError("Frame durations need a white phase and a following black phase.")
        if waitToStart is not None and (
            isinstance(waitToStart, (bool, np.bool_))
            or not isinstance(waitToStart, Real)
            or not np.isfinite(waitToStart) or waitToStart < 0
        ):
            raise ValueError("waitToStart must be nonnegative and finite.")

        localSettings = self._temporalMeasurementSettings(settingsName, settings, displayName, displaySettings)
        # the screen a calibration step before this one left open (keepScreenOpen), else none may be open
        screenFrom = self._screenToTakeOver(localSettings)
        if self.pgl.isOpen() and screenFrom is None:
            raise RuntimeError(
                "Close the existing display before temporal calibration. "
                "Caller-owned display resources will not be replaced."
            )
        localSettings.closeScreenOnEnd = not self._keepScreen

        # record only the photodiode, so it is column 0 of the recording
        dataChannel = 0
        analogConfig = self._photodiodeReadConfig(photodiodeChannel, scanRate, voltageRange)

        data = pglDisplayTemporalCalibrationData()
        self.temporalCalibrationData = data
        data.settingsName = localSettings.name
        data.settings = localSettings
        data.creationDateTime = datetime.now()
        data.analogInputDescription = self.analogInputDevice.deviceDescription
        data.digitalIOdeviceDescription = "Not required for calibrated-clock analysis"
        data.numRepeats = int(numRepeats)
        data.stimulusDurationFrames = [int(value) for value in durations]
        # drawablePresented holds each frame's own measured presentation time, from its
        # drawable's presented handler (mglProtocolVersion 2); presentationTarget holds when the
        # system intended to show it.
        data.frameTimestampProvenance = {
            "field": "drawablePresented",
            "source": "presentationMeasured",
            "method": "batchCommandResults" if useBatch else "flushCommandResults",
            "clockDomain": "assumedPGLHostClock",
            "absoluteUncertaintySeconds": None,
            "successRequired": 1,
        }
        data.acquisitionMetadata = {
            "analogRequested": deepcopy(analogConfig),
            "useBatch": useBatch,
            "digitalSyncUsedForTimeOrigin": False,
            "measurementPosition": "notRecorded",
            "detectorDescription": "notRecorded",
        }

        print(
            f"Photodiode input: {photodiodeChannel} at {scanRate:g} samples/s (+/-{voltageRange:g} V); "
            f"minimum excursion: {minimumAmplitude:g} V; "
            f"presentation mode: {'batch' if useBatch else 'non-batch'}."
        )

        experiment = None
        failure = None
        try:
            experiment = pglExperiment(self.pgl, settings=localSettings)
            if not experiment.isInitialized:
                raise RuntimeError("Calibration display experiment did not initialize.")
            experiment.initScreen(startRecording=False, screenFrom=screenFrom)
            # shows pgl messages (experiments hide them while the screen is open) and watches the end key (escape) to abort
            self._calibrationScreenOpened(experiment)
            if not self.pgl.isOpen():
                raise RuntimeError("Calibration display did not open.")
            data.displaySettings = experiment.settings.displays[0]
            # the display as macOS reports it (its type names it in titles, see getDisplayName)
            try:
                gpu = next(iter(self.pgl.gpuInfo.values()))
                data.displayInfo = gpu.get("Displays", [])[data.displaySettings.currentDisplayNum]
                data.metalInfo = self.pgl.info()
            except Exception as error:
                pglMessages.warning(f"Could not record the display's information ({type(error).__name__}: {error}); titles will use its PGL name.", level=1)

            self.pgl.fullScreen(True)
            self.pgl.waitSecs(0.75)
            self.pgl.clearScreen(0)
            self.pgl.flush()
            if waitToStart:
                self.pgl.waitSecs(waitToStart)

            self._calibrateTemporal(
                analogConfig=analogConfig,
                useBatch=useBatch,
                dataChannel=int(dataChannel),
                minimumAmplitude=float(minimumAmplitude),
            )

        except (Exception, KeyboardInterrupt, SystemExit) as error:
            failure = error
            pglMessages.warning(
                f"Temporal calibration did not complete: {type(error).__name__}: "
                f"{error}. Retained data remain in temporalCalibrationData.",
                level=2,
            )
        finally:
            if experiment is not None:
                cleanupErrors = []
                # These experiment-owned device lists were deliberately disabled.
                for label, action in (
                    ("stop experiment inputs", experiment.endDevices),
                    ("close experiment digital IO", experiment.endDigitalIO),
                    (
                        "close calibration display",
                        lambda: experiment.endScreen(
                            clearScreen=False,
                            resetStencil=failure is None,
                        ),
                    ),
                ):
                    try:
                        action()
                    except (Exception, KeyboardInterrupt, SystemExit) as error:
                        cleanupErrors.append(f"{label}: {type(error).__name__}: {error}")
                data.temporalCleanupErrors = cleanupErrors
                # keepScreenOpen: the screen stays open for the next step, unless this one failed
                self._keepScreenOf(experiment, failed=failure is not None or bool(cleanupErrors))
                if cleanupErrors:
                    pglMessages.warning(
                        "Temporal calibration cleanup reported errors: "
                        + "; ".join(cleanupErrors),
                        level=2,
                    )
                # Persist cleanup outcome if raw publication already succeeded.
                if data.calibrationDataReference:
                    try:
                        data.save()
                    except Exception as error:
                        data.pendingSaveFailure = f"{type(error).__name__}: {error}"
                        pglMessages.warning(
                            "Temporal cleanup metadata could not be saved. "
                            "The in-memory calibration remains available for retry.",
                            level=2,
                        )

        if failure is not None:
            raise failure

        # Report the result (display() also shows it with the traces).
        if data.analysisMethod == "photodiodeThresholdRelativeToDrawablePresented":
            data.printTemporalTimingReport()
            if data.analysisStatus != "complete":
                pglMessages.warning(
                    f"Temporal calibration found no usable photodiode onset ({data.analysisStatus}). "
                    "See the excluded reasons above; check the photodiode position and photodiodeChannel, "
                    "and view the traces with display().",
                    level=2,
                )
        # the display uses its latest temporal calibration: this one, if it found the display delay
        # (a failed one is saved too, but should not become the display's)
        if data.analysisStatus == "complete" and data.getCalibrationName() is not None:
            pglSettingsManager.setCalibrationToLatest(localSettings.displays[0], "temporal")
        return data
    
    # ================================================================
    def _temporalMeasurementSettings(self, settingsName=None, settings=None, displayName=None, displaySettings=None):
        """Settings copy for photodiode measurements (temporal calibration and validation).

        Resolves the settings without getSettings()'s default creation or repair,
        and turns off what would compete with the measurement: digital IO (the
        LabJack records the photodiode instead), other input devices and the eye
        tracker. The background is black and the screen closes at the end.
        """
        from copy import deepcopy

        # settings given in place of a name (see _experimentSettings)
        if isinstance(settingsName, pglSettings): settings, settingsName = settingsName, None

        # Resolve existing settings without invoking getSettings()'s default
        # creation/default-repair save behavior.
        if settings is not None:
            if not isinstance(settings, pglSettings):
                raise TypeError("settings must be pglSettings.")
            localSettings = deepcopy(settings)
        elif settingsName is not None:
            selected = pglSettingsManager.getSettings(settingsName=settingsName)
            if selected is None:
                raise ValueError("Named experiment settings were not found.")
            localSettings = deepcopy(selected)
        else:
            candidates = [
                pglSettings.load(filename=path, refresh=False)
                for path in sorted(
                    pglSettingsManager.getSettingsDir().glob("*.json")
                )
            ]
            if any(candidate is None for candidate in candidates):
                raise ValueError("A saved settings file could not be restored.")
            defaults = [candidate for candidate in candidates if candidate.isDefault]
            if len(defaults) != 1:
                raise ValueError(
                    "Temporal calibration requires one saved default settings profile "
                    "or explicitly supplied settings. No profile was created or repaired."
                )
            localSettings = deepcopy(defaults[0])
            localSettings.reloadDisplays()
            localSettings.reloadLabJackSettings()

        if displayName is not None or displaySettings is not None:
            localSettings = pglSettingsManager.getSettings(
                settings=localSettings,
                displayName=displayName,
                displaySettings=displaySettings,
            )
        if localSettings is None:
            raise ValueError("Display settings could not be resolved.")

        # Explicit calibration-only settings copy: do not initialize a second
        # connection, a digital stream, other experiment inputs, or an eye tracker.
        for item in localSettings._digitalIO:
            item.isSelected = False
        for item in localSettings._devices:
            item.isSelected = False
        localSettings.eyetracker = ["None"]
        localSettings.closeScreenOnEnd = True
        localSettings.backgroundColor = [0.0, 0.0, 0.0]
        return localSettings

    # ================================================================
    @staticmethod
    def _warnIfClipped(trace, voltageRange, what):
        '''Warn when the photodiode recording of what (e.g. "temporal calibration") reached the end of the input range, which flattens its peaks'''
        try:
            values = pglDisplayTemporalCalibrationData._photodiodeValues(trace)
        except Exception:
            return
        values = values[np.isfinite(values)]
        if not len(values) or not voltageRange: return
        clipped = float(np.mean(np.abs(values) >= 0.99 * float(voltageRange)))
        if clipped < 0.001: return
        fix = "Lower the photodiode amplifier's gain" if float(voltageRange) >= 10 else "Use the ±10 V input range (Temporal calibration settings, or voltageRange=10), or lower the photodiode amplifier's gain"
        pglMessages.warning(f"The photodiode reached the end of the ±{float(voltageRange):g} V input range in {clipped * 100:.1f}% of the {what}'s samples (from {np.min(values):.3f} to {np.max(values):.3f} V), so its peaks are clipped flat. {fix}, checking with the Oscilloscope that it stays inside the range.", level=1)

    # ================================================================
    @staticmethod
    def _photodiodeReadConfig(photodiodeChannel, scanRate, voltageRange=10.0):
        """LabJack analog read of just the photodiode input: 1 s reads, on the +/-voltageRange V input range (default 10, the amplifier's output range)."""
        return {
            "channels": [photodiodeChannel],
            "scanRate": float(scanRate),
            "scansPerRead": max(1, int(round(scanRate))),
            "voltageRange": float(voltageRange),
        }

    def _calibrateTemporal(
        self, *, analogConfig, useBatch, dataChannel, minimumAmplitude,
    ):
        """
        One stop-controlled analog stream through the entire frame sequence.

        Retain all attempted frame rows, including missing/failed presentations.
        Save raw recording before analysis; never close the supplied device.
        """
        from copy import deepcopy
        import time

        data = self.temporalCalibrationData
        device = self.analogInputDevice
        framesPerRepeat = sum(data.stimulusDurationFrames)
        cumulativeFrames = np.cumsum(data.stimulusDurationFrames)
        frameRows = []
        errors = []
        started = False
        beginning = None
        mapping = None
        trace = None

        # Metadata uses finite values/None; raw nonfinite frame values go in HDF5.
        data.acquisitionMetadata["errors"] = errors
        data.acquisitionMetadata["status"] = "starting"
        data.analysisStatus = "notAnalyzed"

        def appendError(stage, error):
            errors.append({
                "stage": stage,
                "type": type(error).__name__,
                "message": str(error),
            })

        def scalar(value):
            if value is None:
                return float("nan")
            array = np.asarray(value)
            if array.ndim != 0 or array.dtype.kind not in "iuf":
                raise ValueError("Frame result must be a numeric scalar or None.")
            return float(array)

        def waitForSamples(target):
            # Explicit progress/readiness checks. This sleep is only polling
            # backoff, not an assumption that the hardware has started.
            deadline = time.monotonic() + 10.0
            while True:
                status = device.getAnalogReadStatus()
                if status.get("error") or status.get("cleanupErrors"):
                    raise RuntimeError(f"Analog acquisition failed: {status.get('error')}")
                if status.get("validSampleCount", 0) >= target:
                    return
                if not status.get("running") or not status.get("streamActive"):
                    raise RuntimeError("Analog acquisition stopped before required samples.")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Analog acquisition did not provide required sample support.")
                self.pgl.waitSecs(0.005)

        try:
            data.frameRate = float(self.pgl.getFrameRate())
            if not np.isfinite(data.frameRate) or data.frameRate <= 0:
                raise ValueError("Invalid display frame rate.")

            # A fresh acquisition-specific beginning collection follows display
            # initialization; it does not refit the frozen connection mapping.
            beginning = device.collectClockCalibration(phase="beginning")
            data.acquisitionMetadata["beginningCalibrationId"] = beginning.eventId

            started = True
            actualRate = device.startAnalogRead(duration=None, **analogConfig)
            data.analogScanRate = float(actualRate)
            data.acquisitionMetadata["actualScanRate"] = float(actualRate)
            status = device.getAnalogReadStatus()
            if not status.get("ready"):
                raise RuntimeError("Analog startup returned without readiness.")
            waitForSamples(int(np.ceil(0.05 * actualRate)))

            width = self.pgl.screenWidth.deg
            height = self.pgl.screenHeight.deg

            for repeatIndex in range(data.numRepeats):
                # cancelled (requestCancel): stop flashing, nothing is saved
                if self._checkAbort(): break
                status = device.getAnalogReadStatus()
                if status.get("error") or not status.get("running"):
                    raise RuntimeError("Analog acquisition is not active for the next repeat.")

                repeatRows = []
                for frameIndex in range(framesPerRepeat):
                    phase = int(np.searchsorted(cumulativeFrames, frameIndex, side="right"))
                    row = {
                        "repeatIndex": repeatIndex,
                        "frameIndex": frameIndex,
                        "stimulusPhase": phase,
                        "frameNumber": 0,
                        "drawablePresented": float("nan"),
                        "presentationTarget": float("nan"),
                        "processedTime": float("nan"),
                        "success": float("nan"),
                        "drawablePresentedPresent": False,
                    }
                    repeatRows.append(row)

                if useBatch:
                    # Retain intended rows before submission can fail.
                    frameRows.extend(repeatRows)
                    self.pgl.batchStart()
                    for row in repeatRows:
                        color = 1 if row["stimulusPhase"] == 1 else 0
                        self.pgl.rect(0, 0, width, height, color)
                        self.pgl.flush()
                    self.pgl.batchRun()
                    self.pgl.batchEnd()  # Return value may be processedTime; do not use it.
                    results = self.pgl.profileInfo["commandResults"]

                    # mglMetal holds batch results until the frames' measured times are in,
                    # so presentationMeasured is each frame's own presentation time (NaN if missing)
                    for field, source in (
                        ("drawablePresented", "presentationMeasured"),
                        ("presentationTarget", "presentationTarget"),
                        ("frameNumber", "frameNumber"),
                        ("processedTime", "processedTime"),
                        ("success", "success"),
                    ):
                        values = results.get(source)
                        if values is None:
                            continue
                        values = np.atleast_1d(values)
                        if len(values) != framesPerRepeat:
                            raise ValueError(f"Batch {source} count differs from intended frames.")
                        for row, value in zip(repeatRows, values):
                            row[field] = int(value) if field == "frameNumber" else scalar(value)
                    for row in repeatRows:
                        row["drawablePresentedPresent"] = bool(np.isfinite(row["drawablePresented"]))

                else:
                    for row in repeatRows:
                        frameRows.append(row)
                        color = 1 if row["stimulusPhase"] == 1 else 0
                        self.pgl.rect(0, 0, width, height, color)
                        returnedPresentation = self.pgl.flush()
                        results = self.pgl.commandResults or {}
                        for field in ("presentationTarget", "processedTime", "success"):
                            row[field] = scalar(results.get(field))
                        row["frameNumber"] = int(results.get("frameNumber") or 0)
                        # Preserve the public flush return independently.
                        row["flushReturn"] = scalar(returnedPresentation)

                    # Each frame's measured time arrives with a later reply: collect them.
                    measured = self.pgl.getPresentationTimes([row["frameNumber"] for row in repeatRows])
                    for row, value in zip(repeatRows, measured):
                        row["drawablePresented"] = float(value)
                        row["drawablePresentedPresent"] = bool(np.isfinite(value))

            # Retain trailing black samples from the same uninterrupted stream.
            beforeTail = device.getAnalogReadStatus()["samplesReturned"]
            waitForSamples(beforeTail + int(np.ceil(0.05 * actualRate)))
            data.acquisitionMetadata["status"] = "framesCompleted"

        except (Exception, KeyboardInterrupt, SystemExit) as error:
            appendError("acquisition", error)

        finally:
            if started:
                try:
                    trace = device.stopAnalogRead(
                        waitToFinish=False, doNotTruncate=True
                    )
                except (Exception, KeyboardInterrupt, SystemExit) as error:
                    appendError("stopAnalogRead", error)
                    # Do not discard buffered samples because shutdown failed.
                    try:
                        trace = device.getAnalogReadSnapshot()
                        trace.timing["snapshotIncomplete"] = True
                        trace.timing["snapshotReason"] = "stopAnalogReadFailed"
                        data.acquisitionMetadata["partialSnapshotRetained"] = True
                    except (Exception, KeyboardInterrupt, SystemExit) as snapshotError:
                        appendError("getAnalogReadSnapshot", snapshotError)

            if trace is not None:
                data.analogTraceData = trace
                self._warnIfClipped(trace, analogConfig.get("voltageRange"), "temporal calibration")
                if getattr(trace, "scanRate", None) is not None:
                    data.analogScanRate = float(trace.scanRate)
                rawStatus = trace.timing.get("status", {}) if trace.timing else {}
                if rawStatus.get("error") or rawStatus.get("cleanupErrors"):
                    errors.append({
                        "stage": "analogStatus",
                        "type": "AcquisitionIncomplete",
                        "message": str(rawStatus.get("error") or rawStatus.get("cleanupErrors")),
                    })

            # No endpoint reads while a worker or unresolved stream owns hardware.
            try:
                status = device.getAnalogReadStatus()
                if (
                    beginning is not None and trace is not None
                    and not (getattr(trace, "timing", None) or {}).get("snapshotIncomplete", False)
                ):
                    if status.get("running") or status.get("streamActive"):
                        raise RuntimeError("Cannot calibrate ending while analog stream is active.")
                    ending = device.collectClockCalibration(phase="ending")
                    mapping = device.fitClockCalibrations(
                        [beginning.eventId, ending.eventId], purpose="postRun"
                    )
                    data.acquisitionMetadata["endingCalibrationId"] = ending.eventId
                    data.acquisitionMetadata["postRunMappingId"] = mapping.eventId
            except (Exception, KeyboardInterrupt, SystemExit) as error:
                appendError("endingClockCalibration", error)

            data.clockCalibrationEvents = device.getClockEvents()

        fieldNames = (
            "repeatIndex", "frameIndex", "stimulusPhase", "frameNumber",
            "drawablePresented", "presentationTarget", "processedTime", "success",
            "drawablePresentedPresent",
        )
        data.frameRecords = {}
        for field in fieldNames:
            dtype = (
                np.int64 if field in ("repeatIndex", "frameIndex", "stimulusPhase", "frameNumber")
                else np.bool_ if field == "drawablePresentedPresent"
                else np.float64
            )
            data.frameRecords[field] = np.asarray(
                [row[field] for row in frameRows], dtype=dtype
            )
        if not useBatch:
            data.frameRecords["flushReturn"] = np.asarray(
                [row.get("flushReturn", float("nan")) for row in frameRows],
                dtype=np.float64,
            )
        # New recordings have one canonical frame dataset, not a second alias.
        data.flushTimes = None

        if data.analogTraceData is None and started:
            # Without a snapshot, an empty trace would falsely represent
            # a possibly nonempty driver buffer. Keep ownership/data in memory.
            raise RuntimeError(
                "Analog shutdown/snapshot failed. No empty recording was "
                "substituted. Recover buffered data from the supplied device "
                "before closing or starting another acquisition."
            )

        if data.analogTraceData is None:
            # Save a genuine empty/failed acquisition, not fabricated samples.
            empty = pglAnalogTraceData(
                time=np.empty(0),
                data=np.empty((0, len(analogConfig["channels"]))),
                channelNames=analogConfig["channels"],
            )
            empty.scanRate = None
            empty.timing = {
                "validSampleCount": 0,
                "timelineValid": False,
                "status": device.getAnalogReadStatus(),
            }
            data.analogTraceData = empty

        data.acquisitionMetadata["status"] = "partialOrFailed" if errors else "complete"
        data.acquisitionMetadata["frameRowsRetained"] = len(frameRows)
        data.analysisStatus = "notAnalyzed" if mapping is not None else "clockMappingUnavailable"

        if self._checkAbort():
            pglMessages.printHeader("Temporal calibration cancelled: nothing was saved")
            return

        # Freeze raw metadata before first publication. Later derived analysis
        # changes only explicit result fields, not trace/acquisition metadata.
        data.save()

        if mapping is not None and data.analogTraceData.nSamples:
            try:
                data.analyzePhotodiodeOnsets(
                    dataChannel=dataChannel,
                    mappingId=mapping.eventId,
                    minimumAmplitude=minimumAmplitude,
                )
            except Exception as error:
                data.analysisStatus = "failed"
                data.analysisFailure = f"{type(error).__name__}: {error}"
                pglMessages.warning(
                    f"Photodiode analysis failed; raw recording retained: {error}",
                    level=2,
                )
            data.save()

        if errors:
            pglMessages.warning(
                "Temporal recording retained partial/failure evidence: "
                + "; ".join(f"{entry['stage']}: {entry['message']}" for entry in errors),
                level=2,
            )
            raise RuntimeError("Temporal acquisition did not complete; retained data are available.")

        return data
            
    # ================================================================
    def validateTemporal(self, settingsName=None, *, photodiodeChannel="AIN0", scanRate=5000.0, voltageRange=10.0, contrasts=(0.2, 0.4, 0.6, 0.8, 1.0), nTrials=5, nSegments=10, segmentLength=0.1, minimumAmplitude=0.01, save=True, temporalCalibration=None):
        '''
        Validate experiment timing with a photodiode: run a real experiment that flashes the
        screen, and check that its segment times match when the display changed.

        Runs pglTemporalValidationTask through pglExperiment, using the display's selected
        temporal calibration: nTrials trials of nSegments segments of segmentLength seconds,
        alternating white (at the trial's contrast, stepping through contrasts in order) and
        black. While it runs, the LabJack records the photodiode, and the experiment records
        every drawing command (settings recordDisplayCommands). Then, from the saved run:

        - segment times come from the behavior table (session.getBehaviorTable()): the
          measured presentation time of each segment's first frame. The expected stimulus
          onset is the segment time plus the calibration's display delay;
        - each white segment's photodiode onset, and each black segment's offset, is found at
          50% of its light change and compared with the expected onset;
        - the stimulus is reconstructed from the saved recording (pgl.recordingReconstruct),
          with each frame at its expected display time, and the center pixel is plotted
          (reconstructed at 5% of the screen's resolution, which is all the center needs).

        The run, the photodiode recording and the results are saved with the temporal
        calibration (in validations/<date_time> of its folder) and plotted. The calibration's
        displayTemporalValidation() plots them again.

        Args:
            settingsName (str or pglSettings): PGL settings that open the display, by name or themselves. None (default) uses the default settings.
            photodiodeChannel (str): LabJack analog input of the photodiode amplifier (default "AIN0")
            scanRate (float): photodiode samples per second (default 5000)
            voltageRange (float): photodiode input range, +/- volts (default 10; the LabJack T7 also has 1, 0.1 and 0.01)
            contrasts: gray level of the white segments of each trial, in order (normalized 0-1)
            nTrials (int): number of trials (default 5, one per contrast)
            nSegments (int): segments per trial (default 10)
            segmentLength (float): segment length in seconds (default 0.1; the display rounds it to frames)
            minimumAmplitude (float): smallest light change, in volts, accepted as a flash (default 0.01)
            save (bool): save the results with the temporal calibration (default True)
            temporalCalibration (str, optional): the temporal calibration to validate, by
                directory name (e.g. from getCalibrationName() of calibrateTemporal()'s result);
                default the one selected for the display in pgl.displaySettings()

        Returns:
            dict: the validation results (one entry of the calibration's validations), or None
        '''
        from .pglTasks import pglTemporalValidationTask

        columns = ["sourceTrialNum", "trialStartTime", "parameterContrast"] + [f"segmentStart{index:02d}" for index in range(nSegments)]
        run = self._runTemporalValidation(
            settingsName, lambda experiment: pglTemporalValidationTask(self.pgl, contrasts=contrasts, nTrials=nTrials, nSegments=nSegments, segmentLength=segmentLength),
            experimentName="temporalValidation", duration=nTrials * nSegments * segmentLength, columns=columns,
            photodiodeChannel=photodiodeChannel, scanRate=scanRate, voltageRange=voltageRange, temporalCalibration=temporalCalibration,
            description=f"{nTrials} trials of {nSegments} segments of {segmentLength * 1000:g} ms")
        if run is None: return None
        delay = run["delay"]

        ################################################################
        # Segment times from the behavior table of the saved run
        ################################################################
        segments = []
        for _, row in run["table"].iterrows():
            for segmentIndex in range(nSegments):
                column = f"segmentStart{segmentIndex:02d}"
                start = row.get(column)
                segmentTime = float(row["trialStartTime"] + start) if start is not None and np.isfinite(start) else None
                expectedOnset = segmentTime + float(delay) if segmentTime is not None else None
                segments.append({"trial": int(row["sourceTrialNum"]), "segment": segmentIndex, "contrast": float(row["parameterContrast"]), "white": segmentIndex % 2 == 0, "segmentTime": segmentTime, "expectedOnsetTime": expectedOnset})

        ################################################################
        # Compare, save and plot
        ################################################################
        segments = pglDisplayTemporalCalibrationData._analyzeTemporalValidation(segments, run["hostTimes"], run["values"], segmentLength, minimumAmplitude)
        record = self._temporalValidationRecord(run)
        record.update({
            "validationType": "flash",
            "contrasts": [float(value) for value in contrasts],
            "nTrials": int(nTrials), "nSegments": int(nSegments), "segmentLength": float(segmentLength),
            "minimumAmplitude": float(minimumAmplitude),
            "segments": segments,
            "summary": pglDisplayTemporalCalibrationData._summarizeTemporalValidation(segments),
        })
        pglDisplayTemporalCalibrationData.printTemporalValidation(record)
        if save: self._saveTemporalValidation(run, record)
        pglDisplayTemporalCalibrationData.plotTemporalValidation(record, run["hostTimes"], run["values"], run["frameTimes"], run["centerValues"])
        return record

    # ================================================================
    def _runTemporalValidation(self, settingsName, makeTask, *, experimentName, duration, columns, photodiodeChannel, scanRate, description, voltageRange=10.0, temporalCalibration=None, backgroundColor=None, recordCommands=True):
        """Run a temporal validation experiment while the LabJack records the photodiode.

        Shared by validateTemporal and validateTemporalSinusoid. Uses the display's selected
        temporal calibration and saves the run in validations/<date_time> of its folder.
        makeTask(experiment) makes the task (after the experiment exists); the run records every
        drawing command (unless recordCommands is False). Afterwards it relates the LabJack's clock
        to the computer's, reads the run's behavior table (columns) through pglSession, and (with
        recordCommands) reconstructs the stimulus's center pixel at each frame's display time
        (presentation + display delay) in a hidden window.

        Returns:
            dict: settings, temporal calibration, delay, IDs and paths, the photodiode trace
                (values, hostTimes), the behavior table, and the reconstructed frameTimes and
                centerValues; or None after a warning
        """
        from .pglSession import pglSession
        from .pglRecordingFile import pglRecordingFile

        device = self.analogInputDevice
        required = ("collectClockCalibration", "fitClockCalibrations", "getClockEvents", "getAnalogReadStatus", "startAnalogRead", "stopAnalogRead")
        if device is None or any(not callable(getattr(device, name, None)) for name in required):
            pglMessages.warning("The temporal validation needs a LabJack to record the photodiode. To fix, create the calibration with pglDisplayCalibration(pgl, analogInputDevice=pglLabJack()).")
            return None
        # settings for the measurement; the run starts right away, without a start key or volume trigger
        localSettings = self._temporalMeasurementSettings(settingsName)
        # the screen a calibration step before this one left open (keepScreenOpen), else none may be open
        screenFrom = self._screenToTakeOver(localSettings)
        if self.pgl.isOpen() and screenFrom is None:
            pglMessages.warning("Close the open display (pgl.close()) before the temporal validation, which opens its own (or run it with the calibration inside keepScreenOpen()).")
            return None
        localSettings.closeScreenOnEnd = not self._keepScreen
        localSettings.enableStartKey = False
        localSettings.startOnVolumeTrigger = False
        localSettings.manualPreStart = False
        localSettings.saveAbortedRunsToTrash = False
        # its drawing commands are recorded, for the analysis that follows (only for this run)
        localSettings.recordFrameTimes, localSettings.recordDisplayCommands = True, bool(recordCommands)
        if backgroundColor is not None: localSettings.backgroundColor = [float(value) for value in backgroundColor]
        # a linear gamma (1.0), so the photodiode follows the gray levels drawn (only for this run)
        localSettings.calibrateForGamma = [1.0] + [float(gamma) for gamma in localSettings.calibrateForGamma if float(gamma) != 1.0]

        # the temporal calibration being validated: the one given, else the display's selected
        # one. The run uses it too (only for this run: the display settings are not changed).
        display = localSettings.displays[0]
        if temporalCalibration: display.temporalCalibration = [temporalCalibration] + [name for name in display.temporalCalibration if name != temporalCalibration]
        temporalDir = display._getCalibrationDir("temporal")
        temporal = display.getTemporalCalibration() if temporalDir is not None else None
        delay = temporal.getDisplayDelay() if temporal is not None else None
        if delay is None:
            if temporalCalibration: pglMessages.warning(f"Temporal calibration {temporalCalibration} of display {display.name} was not found or has no display delay, so there is nothing to validate. Check it in pgl.displaySettings().")
            else: pglMessages.warning(f"Display {display.name} has no temporal calibration with a display delay selected, so there is nothing to validate. To fix, run calibrateTemporal() and select its calibration for the display in pgl.displaySettings(), or pass temporalCalibration=.")
            return None
        temporalDir = Path(temporalDir)

        # the run is saved in the calibration's folder
        validationID = datetime.now().strftime("%Y%m%d_%H%M%S")
        validationDir = temporalDir / "validations" / validationID
        localSettings.dataPath = str(validationDir)
        analogConfig = self._photodiodeReadConfig(photodiodeChannel, scanRate, voltageRange)
        print(f"Temporal validation of {display.name} with temporal calibration {temporalDir.name} (display delay {delay * 1000:.3f} ms)")
        print(f"Photodiode input: {photodiodeChannel} at {scanRate:g} samples/s (+/-{voltageRange:g} V); {description}")

        experiment = pglExperiment(self.pgl, settings=localSettings, experimentName=experimentName)
        if not experiment.isInitialized:
            pglMessages.warning("The temporal validation experiment did not initialize; see the messages above.")
            return None
        experiment.addTask(makeTask(experiment))

        ################################################################
        # Run the experiment while recording the photodiode
        ################################################################
        trace, beginning, started, failure, actualRate = None, None, False, None, None
        try:
            experiment.initScreen(estimatedDuration=duration + 30, screenFrom=screenFrom)
            if not self.pgl.isOpen(): raise RuntimeError("The display did not open.")

            # clock calibration, then the photodiode, with a quarter second of background before the run
            beginning = device.collectClockCalibration(phase="beginning")
            actualRate = device.startAnalogRead(duration=None, **analogConfig)
            started = True
            deadline = time.monotonic() + 10.0
            while device.getAnalogReadStatus().get("validSampleCount", 0) < int(np.ceil(0.25 * actualRate)):
                if time.monotonic() > deadline: raise TimeoutError("The LabJack did not start recording.")
                self.pgl.waitSecs(0.005)

            # the run saves itself (with its command recording) and closes the screen; requestCancel ends it
            if not self._checkAbort():
                self._runningExperiment = experiment
                experiment.run()
        except (Exception, KeyboardInterrupt) as error:
            failure = error
        finally:
            self._runningExperiment = None
            if started:
                try:
                    trace = device.stopAnalogRead(waitToFinish=False, doNotTruncate=True)
                except Exception as error:
                    failure = failure or error
            if self.pgl.isOpen():
                try:
                    experiment.endScreen()
                except Exception:
                    pass
            # keepScreenOpen: the screen stays open for the next step, unless this one failed
            self._keepScreenOf(experiment, failed=failure is not None)
        if failure is not None:
            pglMessages.warning(f"The temporal validation did not complete: {type(failure).__name__}: {failure}")
            return None
        if self._checkAbort():
            pglMessages.printHeader("Temporal validation cancelled: nothing was saved")
            return None

        # relate the LabJack's clock to the computer's, from clock calibrations before and after
        try:
            ending = device.collectClockCalibration(phase="ending")
            mapping = device.fitClockCalibrations([beginning.eventId, ending.eventId], purpose="postRun")
            sampleOrigin, sampleSpacing = pglDisplayTemporalCalibrationData._sampleClock(trace, device.getClockEvents(), mapping.eventId)
        except Exception as error:
            pglMessages.warning(f"Could not relate the LabJack's clock to the computer's ({type(error).__name__}: {error}), so the photodiode recording cannot be compared with the segment times. Check the LabJack connection and run the validation again.")
            return None
        values = pglDisplayTemporalCalibrationData._photodiodeValues(trace)
        hostTimes = sampleOrigin + np.arange(len(values)) * sampleSpacing
        self._warnIfClipped(trace, voltageRange, "validation")

        runPath = getattr(experiment, "fullDataPath", None)
        if not runPath or getattr(experiment.data, "saveStatus", None) != "complete":
            pglMessages.warning(f"The validation run was not saved ({getattr(experiment.data, 'saveStatus', None)}), so its segment times cannot be read; see the messages above.")
            return None
        runPath = Path(runPath)

        # trial and segment times from the behavior table of the saved run
        table = pglSession(runList=[str(runPath)]).getBehaviorTable(columns=columns)
        if table is None:
            pglMessages.warning("Could not get the behavior table of the validation run; see the messages above.")
            return None

        ################################################################
        # Reconstruct the stimulus from the saved recording
        ################################################################
        frameTimes, centerValues = [], []
        def keepCenter(frame):
            image = frame["image"]
            height, width = image.shape[:2]
            frameTimes.append(np.nan if frame.get("displayTime") is None else float(frame["displayTime"]))
            centerValues.append(float(np.mean(image[height // 2, width // 2, :3])))
        reconstruction = {}
        try:
            if not recordCommands: raise StopIteration
            recording = pglRecordingFile.load(runPath / "recording.h5")
            # only the center pixel is used, so reconstruct at low resolution for fast readback
            # (in a hidden window of a second pgl while the screen is kept open, see keepScreenOpen)
            reconstruction = self._getReconstructionPGL().recordingReconstruct(recording, onFrame=keepCenter, scale=0.05)
        except StopIteration:
            pass  # not recorded: the caller makes the expected stimulus (validateTemporalMovie, from the movies)
        except Exception as error:
            pglMessages.warning(f"Could not reconstruct the stimulus from the validation run's recording ({type(error).__name__}: {error}); the photodiode results are still saved.", level=1)

        # the luminance calibration the run used (its gamma table linearizes the display), with a readable label
        luminanceName = dict(getattr(experiment.state, "calibrations", None) or {}).get("luminance")
        luminanceDir = display._getCalibrationDir("luminance", luminanceName) if luminanceName else None
        luminance = {"luminanceCalibration": luminanceName,
                     "luminanceCalibrationLabel": pglSettingsManager.getCalibrationLabel(luminanceDir) if luminanceDir is not None else None,
                     "calibrateForGamma": float(localSettings.calibrateForGamma[0]) if localSettings.calibrateForGamma else None}
        return {
            "luminance": luminance,
            "settings": localSettings, "display": display, "temporal": temporal, "temporalDir": temporalDir, "delay": float(delay),
            "validationID": validationID, "validationDir": validationDir, "analogConfig": analogConfig, "photodiodeChannel": photodiodeChannel,
            "actualRate": float(actualRate), "experiment": experiment, "trace": trace, "mapping": mapping,
            "sampleOrigin": float(sampleOrigin), "sampleSpacing": float(sampleSpacing), "values": values, "hostTimes": hostTimes,
            "runPath": runPath, "table": table, "reconstruction": reconstruction,
            "frameTimes": np.asarray(frameTimes, dtype=np.float64), "centerValues": np.asarray(centerValues, dtype=np.float64),
        }

    # ================================================================
    @staticmethod
    def _temporalValidationRecord(run):
        """The part of a temporal validation's record that every kind of validation shares."""
        temporalDir, runPath, experiment = run["temporalDir"], run["runPath"], run["experiment"]
        return {
            "validationID": run["validationID"],
            "creationDateTime": datetime.now().astimezone().isoformat(),
            "settingsName": run["settings"].name,
            "temporalCalibration": temporalDir.name,
            "displayDelaySeconds": run["delay"],
            "photodiodeChannel": run["photodiodeChannel"],
            "scanRate": run["actualRate"],
            "runPath": str(runPath.relative_to(temporalDir)) if runPath.is_relative_to(temporalDir) else str(runPath),
            "measuredPresentations": dict((experiment.data.taskTiming or {}).get("measuredPresentations") or {}),
            "presentationTiming": dict((experiment.data.taskTiming or {}).get("presentationTiming") or {}),
            "postRunMappingId": run["mapping"].eventId,
            "sampleTimeOrigin": run["sampleOrigin"], "sampleSpacingSeconds": run["sampleSpacing"],
            "reconstructedFrames": int(len(run["frameTimes"])),
            "reconstructionDisplayDelaySeconds": run["reconstruction"].get("displayDelay"),
            **run.get("luminance", {}),
        }

    # ================================================================
    @staticmethod
    def _saveTemporalValidation(run, record):
        """Save a validation with the temporal calibration it validates: the photodiode trace and
        reconstructed frames as raw data, and the record in the calibration's validations."""
        temporal, temporalDir, validationDir = run["temporal"], run["temporalDir"], run["validationDir"]
        storage = pglDisplayTemporalCalibrationData._getTemporalStorageClass()
        try:
            record["rawDirectory"] = str((validationDir / "photodiode").relative_to(temporalDir))
            record["rawReference"] = storage.saveRaw(validationDir / "photodiode", run["trace"], {"frameDisplayTime": run["frameTimes"], "frameCenterValue": run["centerValues"]}, {"validationID": record["validationID"], "analogRequested": run["analogConfig"]})
            temporal.validations = list(temporal.validations) + [record]
            temporal.save(filepath=temporalDir)
            print(f"Saved the temporal validation {record['validationID']} with the temporal calibration in {temporalDir}")
        except Exception as error:
            pglMessages.warning(f"Could not save the temporal validation with the calibration in {temporalDir} ({type(error).__name__}: {error}). The run itself is saved in {run['runPath']}.")

    # ================================================================
    def validateTemporalSinusoid(self, settingsName=None, *, photodiodeChannel="AIN0", scanRate=5000.0, voltageRange=10.0, frequencies=(0.5, 1, 2, 3, 5, 10), nRepeats=3, segmentLength=2.0, contrast=1.0, save=True, temporalCalibration=None):
        '''
        Validate experiment timing with sinusoidal luminance modulation: run a real experiment
        that modulates the screen at several temporal frequencies, and check, from the Fourier
        transform of the photodiode, that each modulation's phase is where the experiment's
        trial times and the display delay put it.

        Runs pglTemporalSinusoidTask through pglExperiment on a mid gray background, using the
        display's selected temporal calibration: one trial of segmentLength seconds per
        frequency (in order, repeated nRepeats times), each starting at mid gray and rising.
        While it runs, the LabJack records the photodiode and the experiment records every
        drawing command. Then, as in an analysis of a real experiment, from the saved run:

        - trial times come from the behavior table (session.getBehaviorTable()): the measured
          presentation time of each trial's first frame;
        - the stimulus is reconstructed from the saved recording (pgl.recordingReconstruct),
          each frame at its expected display time (presentation + display delay). This is the
          expected stimulus;
        - over each trial's expected window (trial time + display delay, for segmentLength
          seconds), the photodiode and the expected stimulus are Fourier transformed, and the
          phase shift at the trial's frequency is the photodiode's lag behind the expected
          stimulus, in time. It should be 0. The expected stimulus's own shift from an ideal
          sinusoid (about half a frame, since each frame holds its value) is reported too.

        The run, the photodiode recording and the results are saved with the temporal
        calibration (in validations/<date_time> of its folder) and plotted. The calibration's
        displayTemporalValidation() plots them again.

        Args:
            settingsName (str or pglSettings): PGL settings that open the display, by name or themselves. None (default) uses the default settings.
            photodiodeChannel (str): LabJack analog input of the photodiode amplifier (default "AIN0")
            scanRate (float): photodiode samples per second (default 5000)
            voltageRange (float): photodiode input range, +/- volts (default 10; the LabJack T7 also has 1, 0.1 and 0.01)
            frequencies: temporal frequencies of the trials, in order (Hz). Whole cycles in
                segmentLength keep each one on a single Fourier frequency.
            nRepeats (int): times each frequency is shown (default 3)
            segmentLength (float): trial length in seconds (default 2)
            contrast (float): modulation around mid gray, 0.5 +/- 0.5 * contrast (default 1)
            save (bool): save the results with the temporal calibration (default True)
            temporalCalibration (str, optional): the temporal calibration to validate, by
                directory name (e.g. from getCalibrationName() of calibrateTemporal()'s result);
                default the one selected for the display in pgl.displaySettings()

        Returns:
            dict: the validation results (one entry of the calibration's validations), or None
        '''
        from .pglTasks import pglTemporalSinusoidTask

        frequencies = [float(value) for value in frequencies]
        columns = ["sourceTrialNum", "trialStartTime", "parameterFrequency", "segmentStart00"]
        run = self._runTemporalValidation(
            settingsName, lambda experiment: pglTemporalSinusoidTask(self.pgl, frequencies=frequencies, nRepeats=nRepeats, segmentLength=segmentLength, contrast=contrast),
            experimentName="temporalSinusoidValidation", duration=len(frequencies) * nRepeats * segmentLength, columns=columns,
            photodiodeChannel=photodiodeChannel, scanRate=scanRate, voltageRange=voltageRange, temporalCalibration=temporalCalibration, backgroundColor=[0.5, 0.5, 0.5],
            description=f"{len(frequencies)} frequencies ({', '.join(f'{value:g}' for value in frequencies)} Hz) x {nRepeats} repeats of {segmentLength:g} s")
        if run is None: return None

        # each trial's time: the measured presentation of its first frame
        trials = []
        for _, row in run["table"].iterrows():
            start = row.get("segmentStart00")
            trialTime = float(row["trialStartTime"] + (start if start is not None and np.isfinite(start) else 0.0))
            trials.append({"trial": int(row["sourceTrialNum"]), "frequency": float(row["parameterFrequency"]), "trialTime": trialTime if np.isfinite(trialTime) else None})

        # phase of each trial's modulation, then save and plot
        record = self._temporalValidationRecord(run)
        record.update({"validationType": "sinusoid", "frequencies": frequencies, "nRepeats": int(nRepeats), "segmentLength": float(segmentLength), "contrast": float(contrast)})
        analysis = pglDisplayTemporalCalibrationData._analyzeSinusoidValidation(record, trials, run["hostTimes"], run["values"], run["frameTimes"], run["centerValues"])
        record.update({"trials": analysis["trials"], "summary": analysis["summary"], "expectedBasis": analysis["expectedBasis"]})
        pglDisplayTemporalCalibrationData.printTemporalSinusoidValidation(record)
        if save: self._saveTemporalValidation(run, record)
        pglDisplayTemporalCalibrationData.plotTemporalSinusoidValidation(record, run["hostTimes"], run["values"], run["frameTimes"], run["centerValues"])
        pglDisplayTemporalCalibrationData.plotTemporalSinusoidReconstruction(record, run["hostTimes"], run["values"], run["frameTimes"], run["centerValues"])
        return record

    # ================================================================
    def validateTemporalMovie(self, settingsName=None, *, parts=("flash", "sinusoid", "frameRate"), photodiodeChannel="AIN0", scanRate=5000.0, voltageRange=10.0, movieLength=10.0, contrasts=(0.2, 0.4, 0.6, 0.8, 1.0), flashLength=0.1, frequencies=(0.5, 1, 2, 3, 5, 10), contrast=1.0, frameRates=(23.976, 24, 25, 29.97, 30, 50, 59.94, 60), minimumAmplitude=0.01, save=True, temporalCalibration=None):
        '''
        Validate movie timing with a photodiode: the flash and sinusoid validations played as
        movies, and a test of movies at the common video frame rates. Checks that the times a
        run records for each movie frame (run.getMovieShowings) are when the display showed it.

        Runs pglTemporalMovieTask through pglExperiment, using the display's selected temporal
        calibration (with a linear gamma table, gamma 1.0): one trial per movie, each a full
        screen uniform gray movie of movieLength seconds between half a second of background,
        played by the renderer as a movie task's are. The parts (any of them, in this order):

        - "flash": a movie per contrast alternating white (at the contrast) and black every
          flashLength seconds, at the display's frame rate. Each change's photodiode onset is
          compared with its movie frame's recorded time plus the display delay, as
          validateTemporal compares segment times, and with its nominal time (the movie's start
          plus its frame number over the frame rate), which assumes the movie played perfectly
        - "sinusoid": a movie per frequency of 0.5 + 0.5 * contrast * sin(2 pi f n / frameRate),
          at the display's frame rate, analyzed as validateTemporalSinusoid does
        - "frameRate": a movie per frame rate (23.976 ... 60) stepping through 4 gray levels, one
          per movie frame. Reports the playback speed (from the recording and the photodiode),
          the cadence (display refreshes per movie frame), dropped frames, and each frame's onset
          against its recorded time; the photodiode's level tells a dropped frame from a held one

        The expected stimulus comes from the movies themselves (each frame's gray level, decoded),
        at the times the recording says each frame was shown. Frames the photodiode shows at
        another time (or level) than recorded are marked on a frame timeline of the run (as the
        database viewer's Recording view draws it, run.plotFrameTimeline). The run (with its
        movies), the photodiode recording and the results are saved with the temporal calibration
        (in validations/<date_time> of its folder) and plotted; displayTemporalValidation()
        plots them again.

        Args:
            settingsName (str or pglSettings): PGL settings that open the display, by name or themselves. None (default) uses the default settings.
            parts: which tests to run: "flash", "sinusoid" and "frameRate" (default all, about 3.5 minutes)
            photodiodeChannel (str): LabJack analog input of the photodiode amplifier (default "AIN0")
            scanRate (float): photodiode samples per second (default 5000)
            voltageRange (float): photodiode input range, +/- volts (default 10)
            movieLength (float): seconds of each movie (default 10)
            contrasts: gray level of the flash movies' white, one movie each (normalized 0-1)
            flashLength (float): seconds of each white and black in the flash movies (default 0.1)
            frequencies: temporal frequencies of the sinusoid movies, one each (Hz)
            contrast (float): the sinusoids' modulation around mid gray (default 1)
            frameRates: frame rates of the staircase movies, one each (frames per second; 23.976,
                29.97 and 59.94 are made as 24000/1001, 30000/1001 and 60000/1001, as video is)
            minimumAmplitude (float): smallest light change, in volts, accepted as a change (default 0.01)
            save (bool): save the results with the temporal calibration (default True)
            temporalCalibration (str, optional): the temporal calibration to validate, by directory
                name; default the one selected for the display in pgl.displaySettings()

        Returns:
            dict: the validation results (one entry of the calibration's validations), or None
        '''
        import shutil
        import tempfile
        from .pglSession import pglSession
        from .pglTasks import pglTemporalMovieTask

        requested = [parts] if isinstance(parts, str) else list(parts or [])
        unknown = set(requested) - {"flash", "sinusoid", "frameRate"}
        parts = [part for part in ("flash", "sinusoid", "frameRate") if part in requested]
        if not parts or unknown:
            pglMessages.warning("parts must name one or more of the movie validation's tests: \"flash\", \"sinusoid\" and \"frameRate\".")
            return None
        movieLength = float(movieLength)
        design = []
        if "flash" in parts: design += [{"part": "flash", "name": f"flash{value * 100:03.0f}", "contrast": float(value), "flashLength": float(flashLength), "length": movieLength} for value in contrasts]
        if "sinusoid" in parts: design += [{"part": "sinusoid", "name": f"sinusoid{value:g}Hz".replace(".", "p"), "frequency": float(value), "contrast": float(contrast), "length": movieLength} for value in frequencies]
        if "frameRate" in parts: design += [{"part": "frameRate", "name": f"rate{value:g}".replace(".", "p"), "rate": float(value), "length": movieLength} for value in frameRates]

        # the movies are made for the display's frame rate (the screen it opens on), in a folder of their own: the run saves them
        movieDirectory = Path(tempfile.mkdtemp(prefix="pglMovieValidation-"))
        made = {}
        def makeTask(experiment):
            display = experiment.settings.displays[0]
            if self.pgl.isOpen(): rate = self.pgl.frameRate
            else:
                screen = display.currentDisplayNum if display.currentDisplayNum >= 0 else self.pgl.getNumDisplaysAndDefault()[1]
                rate = self.pgl.getFrameRate(screen)
            if not rate or rate <= 0:
                pglMessages.warning(f"Could not read the frame rate of display {display.name}; making the movies for 60 Hz.", level=1)
                rate = 60.0
            made["frameRate"] = float(rate)
            print(f"Making {len(design)} validation movies for {float(rate):g} Hz")
            return pglTemporalMovieTask(self.pgl, design, movieDirectory, float(rate))

        try:
            run = self._runTemporalValidation(
                settingsName, makeTask, experimentName="temporalMovieValidation", duration=len(design) * (movieLength + 1.0), columns=["sourceTrialNum", "trialStartTime", "parameterMovieNum"],
                photodiodeChannel=photodiodeChannel, scanRate=scanRate, voltageRange=voltageRange, temporalCalibration=temporalCalibration, recordCommands=False,
                description=f"{len(design)} movies of {movieLength:g} s ({', '.join(parts)})")
        finally:
            # the run has its own copy of the movies (its movie database)
            shutil.rmtree(movieDirectory, ignore_errors=True)
        if run is None: return None

        # the run as saved, with its movies, and the analysis
        with pglMessages.collectWarnings():
            savedRun = pglSession(runList=[str(run["runPath"])]).runs[0]
        record = self._temporalValidationRecord(run)
        record.update({"validationType": "movie", "parts": parts, "movieLength": movieLength, "movieFrameRate": made.get("frameRate"), "contrasts": [float(value) for value in contrasts],
                       "flashLength": float(flashLength), "frequencies": [float(value) for value in frequencies], "contrast": float(contrast), "frameRates": [float(value) for value in frameRates],
                       "minimumAmplitude": float(minimumAmplitude)})
        analysis = pglDisplayTemporalCalibrationData._analyzeMovieValidation(record, savedRun, run["hostTimes"], run["values"])
        if analysis is None: return None
        run["frameTimes"], run["centerValues"] = analysis.pop("frameTimes"), analysis.pop("centerValues")
        record.update(analysis)
        record["reconstructedFrames"] = int(len(run["frameTimes"]))
        pglDisplayTemporalCalibrationData.printTemporalMovieValidation(record)
        if save: self._saveTemporalValidation(run, record)
        pglDisplayTemporalCalibrationData.plotTemporalMovieValidation(record, run["hostTimes"], run["values"], run["frameTimes"], run["centerValues"], savedRun)
        return record

    def calibrateLuminance(self, settingsName=None, nRepeats=4, nSteps=128, runValidation=True, nStepsValidation=None, nRepeatsValidation=None, runGammaValidation=True, runSpectrum=None, extrapolateLowLuminance=True, runColorValidation=True, runBitDepthValidation=True, lowestMeasurableValue=None, runImageValidation=True, nChannelSteps=None, nChannelRepeats=None, nRepeatsColorValidation=None):
        '''
        User faceing function which runs the luminance calibration process. It will get a luminance calibration
        and then validate that you get a linear gamma (gamma=1.0) if runValidation is set and a 2.2 gamma
        for display natural images and movies if runGammaValidation is set.
        
        You need to make sure that you have initialized with a luminnaceCalibrationDevice or run addLuminanceCalibrationDevice
        
        Args:
            settingsName (str or pglSettings): PGL settings to calibrate with, by name or themselves. None (default) uses the default settings.
            nRepeats (int): Number of times to repeat each measurement.
            nSteps (int): Number of gray levels measured (default 128; the curve is smooth, so more add
                time more than accuracy).
            runValidation (bool): If True, run validation after calibration.
            nStepsValidation (int): Number of steps in the validation. If None, will use 32 (or nSteps if fewer)
            nRepeatsValidation (int): Number of times to repeat each measurement in the validation. If None, will use 1
            runGammaValidation (bool): If True, run gamma validation after calibration. This can validate
                for making a gamma of 2.2 for videos
            runSpectrum (bool): If True, also make the color calibration: measure the luminance and x,y
                of the primaries, other test colors and channel ramps, and their spectra if the device
                measures spectra (see calibrateSpectrum). None (default) does so when the device measures
                x,y (supportsChromaticity, e.g. the Minolta CS-100A or the PR650).
            extrapolateLowLuminance (bool): If the device cannot measure the lowest display values,
                extrapolate the luminance curve down to black (default). If False, the inverse table
                starts at the lowest measured value. Saved with the calibration; can be changed later.
            runColorValidation (bool): If True (default) and the color calibration was made, validate
                color conversion with the new luminance and spectral calibrations (see validateColor).
            runImageValidation (bool): If True (default) and the color calibration was made, validate the
                color of sRGB images and Rec.709 movies shown with the new calibrations (see validateImageColor).
            lowestMeasurableValue (float): Gray level (0-1) of the lowest level the device can measure,
                to skip the search for it (e.g. from the "Measurable range" printed by an earlier
                calibration of the same display and device). None (default) searches.
            runBitDepthValidation (bool): If True (default), measure whether the display shows more
                than 8 bits per color, comparing an 8 bit with a 10 bit frame buffer (see validateBitDepth).
                None does so only when the settings' colorBitDepth is more than 8 bit.
            nChannelSteps, nChannelRepeats (int): the color calibration's channel ramps (see
                calibrateSpectrum; None uses its defaults, 64 levels measured twice)
            nRepeatsColorValidation (int): measurements of each color in the color and image
                validations (None: nRepeats)
        '''
        if self._getLuminanceCalibrationDevice() is None:
            pglMessages.warning("No luminance calibration device connected. Connect one with pgl.calibrationDeviceSettings() or pass a device to pglDisplayCalibration.")
            return None

        # initialize calibration data
        self.luminanceCalibrationData = None
        self.luminanceValidationData = None
        self.luminanceGammaValidationData = None
        
        # open the display with specified settings
        e = pglExperiment(self.pgl, **self._experimentSettings(settingsName))
        if e.isInitialized is False:
            pglMessages.warning(f"(pglDisplayLuminanceCalibrationData:attachSettings) Could not initialize experiment with settings: {self._settingsLabel(settingsName)}")
            return None

        # work out which steps will run
        if nStepsValidation is None:
            nStepsValidation = min(32, nSteps)
        if nRepeatsValidation is None:
            nRepeatsValidation = min(1, nRepeats)
        device = self.luminanceCalibrationDevice
        if runSpectrum is None: runSpectrum = device.supportsChromaticity
        elif runSpectrum and not device.supportsChromaticity:
            pglMessages.warning(f"Skipping the color calibration and validations: the {device.description} does not measure CIE x,y.", level=1)
            runSpectrum = False
        runColorValidation = runColorValidation and runSpectrum
        runImageValidation = runImageValidation and runSpectrum
        colorBitDepth = e.settings.colorBitDepth
        if runBitDepthValidation is None: runBitDepthValidation = colorBitDepth != "8 bit"
        bitDepths = ("8 bit", "10 bit" if colorBitDepth == "8 bit" else colorBitDepth)

        # print the plan: each step's keyword is also the title of its progress bar
        colorStep = self._colorMeasurementStepName(device)
        spectraText = "the spectrum, luminance and x,y" if device.supportsSpectrum else "the luminance and x,y"
        startText = "after finding the lowest measurable gray level" if lowestMeasurableValue is None else f"from gray {lowestMeasurableValue:g} (lowestMeasurableValue) to 1"
        plan = [("Calibrating luminance", f"measure {nSteps} gray levels x {nRepeats} repeat{'s' if nRepeats != 1 else ''} with a linear gamma table, {startText}")]
        if runValidation: plan.append(("Validating gamma 1.0", f"measure {nStepsValidation} gray levels x {nRepeatsValidation} repeat{'s' if nRepeatsValidation != 1 else ''} with the new gamma table for gamma 1.0, which should be linear, starting at the lowest level the calibration could measure"))
        if runGammaValidation: plan.append(("Validating gamma 2.2", f"measure {nStepsValidation} gray levels x {nRepeatsValidation} repeat{'s' if nRepeatsValidation != 1 else ''} with the new gamma table for gamma 2.2, starting at the lowest level the calibration could measure"))
        if runSpectrum: plan.append((colorStep, f"measure {spectraText} of {len(self.defaultSpectrumTestColors)} colors (primaries, black, white and secondaries), then the luminance and x,y of the red, green and blue channels alone at {self.defaultChannelSteps} levels x {self.defaultChannelRepeats} repeats"))
        if runColorValidation: plan.append(("Validating color", f"measure DKL test colors x {nRepeatsColorValidation or nRepeats} repeat{'s' if (nRepeatsColorValidation or nRepeats) != 1 else ''} converted with the new luminance and spectral calibrations, at gamma 1.0 and 2.2"))
        if runImageValidation: plan.append(("Validating image and movie color", f"measure {len(self.getImageValidationPatches()[1])} sRGB patches x {nRepeatsColorValidation or nRepeats} repeat{'s' if (nRepeatsColorValidation or nRepeats) != 1 else ''} shown as images and as H.264 and ProRes movies at calibrateForGamma 2.2, against the colors they should produce"))
        if runBitDepthValidation: plan.append(("Validating bit depth", f"measure small gray steps with {bitDepths[0]} and {bitDepths[1]} frame buffers (16 steps x 16 repeats each; set runBitDepthValidation=False to skip)"))
        pglMessages.printHeader(f"Calibrating {e.settings.name} with the {device.description}")
        for iStep, (keyword, description) in enumerate(plan):
            pglMessages.print(f"{iStep + 1}. {keyword}: {description}")
        pglMessages.print(f"Calibrations are saved after the luminance validations{' and after the color calibration' if runSpectrum else ''}.")
        if e.settings.endKey: pglMessages.print(f"Press {e.settings.endKey} on the calibration screen to abort (it stops after the current measurement).")
        pglMessages.printHeader()
        def startStep(keyword):
            iStep = next(i for i, (k, d) in enumerate(plan) if k == keyword)
            pglMessages.printHeader(f"Step {iStep + 1} of {len(plan)}: {keyword}")

        e.settings.closeScreenOnEnd = True
        e.initScreen(startRecording=False)  # calibration screens are not recorded
        self._calibrationScreenOpened(e)
        if self.pgl.isOpen() is False:
            pglMessages.warning(f"Display {self._settingsLabel(settingsName)} did not open, cannot calibrate.")
            return None
        
        # run calibraiton
        startStep("Calibrating luminance")
        self.luminanceCalibrationData = self._calibrateLuminance(e, settingsName, nRepeats, nSteps, validate=False, extrapolateLowLuminance=extrapolateLowLuminance, lowestMeasurableValue=lowestMeasurableValue, lowestMeasurableSource=None if lowestMeasurableValue is None else "given by lowestMeasurableValue")
        if self.luminanceCalibrationData is None: return self._abortCalibration(e)
        self.luminanceCalibrationData.display()

        # run validation
        if runValidation:
            startStep("Validating gamma 1.0")
            self.luminanceValidationData = self.validateLuminance(e, nRepeats=nRepeatsValidation, nSteps=nStepsValidation, gamma=1.0)
            if self.aborted: return self._abortCalibration(e)
            if self.luminanceValidationData is not None: self.luminanceValidationData.display(gamma=1.0, black=self.luminanceCalibrationData.getBlackLuminance())
    
        if runGammaValidation:
            startStep("Validating gamma 2.2")
            self.luminanceGammaValidationData = self.validateLuminance(e, nRepeats=nRepeatsValidation, nSteps=nStepsValidation, gamma=2.2)
            if self.aborted: return self._abortCalibration(e)
            if self.luminanceGammaValidationData is not None: self.luminanceGammaValidationData.display(gamma=2.2, black=self.luminanceCalibrationData.getBlackLuminance())

        # and save
        luminanceDir = self.saveLuminanceCalibration()

        # color calibration: the primaries, other test colors and channel ramps (and their spectra if the device can)
        self.spectralCalibrationData = None
        spectrumDir = None
        if runSpectrum:
            startStep(colorStep)
            self.spectralCalibrationData = self._calibrateSpectrum(e, settingsName, nChannelSteps=nChannelSteps, nChannelRepeats=nChannelRepeats)
            if self.aborted: return self._abortCalibration(e)
            if self.spectralCalibrationData is not None:
                spectrumDir = self.spectralCalibrationData.save()
                # the display uses its latest spectrum calibration: this one
                if spectrumDir is not None: pglSettingsManager.setCalibrationToLatest(e.settings.displays[0], "spectrum")
                self.spectralCalibrationData.display()
        
        # close screen
        e.endScreen()

        # validate color conversion with the calibrations just made (whichever are selected in the display settings)
        if runColorValidation:
            startStep("Validating color")
            if luminanceDir is not None and spectrumDir is not None:
                self.validateColor(settingsName, nRepeats=nRepeatsColorValidation or nRepeats, luminanceCalibration=luminanceDir.name, spectrumCalibration=spectrumDir.name)
                if self.aborted: return self._abortCalibration()
            else: pglMessages.warning("Skipping color validation: the luminance or spectral calibration was not saved.", level=1)

        # validate the color of images and movies shown with the new calibrations
        if runImageValidation:
            startStep("Validating image and movie color")
            if luminanceDir is not None and spectrumDir is not None:
                self.validateImageColor(settingsName, nRepeats=nRepeatsColorValidation or nRepeats, luminanceCalibration=luminanceDir.name, spectrumCalibration=spectrumDir.name)
                if self.aborted: return self._abortCalibration()
            else: pglMessages.warning("Skipping image validation: the luminance or spectral calibration was not saved.", level=1)

        # check the frame buffer bit depth with the photometer, by default when the settings use more than 8 bits
        if runBitDepthValidation:
            startStep("Validating bit depth")
            if luminanceDir is not None:
                self.validateBitDepth(settingsName, bitDepths=bitDepths, luminanceCalibration=luminanceDir.name)
                if self.aborted: return self._abortCalibration()
            else: pglMessages.warning("Skipping bit depth validation: the luminance calibration was not saved.", level=1)
        pglMessages.printHeader("Calibration complete")

    def validateLuminance(self, e=None, nRepeats=None, nSteps=None, gamma=1.0):
        '''
        Validate the display calibration by applying inverse gamma and re-measuring. Usually
        run automatically by calibrate() after calibration is complete.
        
        Args:
            e: The experiment variable which contains the display settings (None will start a new one)
            nRepeats (int): Number of times to repeat each measurement (None will use the same as calibration)
            nSteps (int): Number of steps in the validation. (None will use the same as calibration)
        '''
        if self._getLuminanceCalibrationDevice() is None:
            pglMessages.warning("No luminance calibration device connected. Connect one with pgl.calibrationDeviceSettings() or pass a device to pglDisplayCalibration.")
            return None

        if not self.checkLuminanceCalibrationData(self.luminanceCalibrationData):
            pglMessages.warning("Calibration data is not valid. Cannot run validation.")
            return None
        pglMessages.message("(pglCalibration) Starting validation with inverse gamma correction...")
        
        closeScreenOnEnd = False
        if e is None:
            # open the display with specified settings
            e = pglExperiment(self.pgl, self.luminanceCalibrationData.settingsName)
            if e.isInitialized is False:
                pglMessages.warning(f"(pglDisplayCalibration:validateLuminance) Could not initialize experiment with settings: {self.luminanceCalibrationData.settingsName}")
                return None

            e.initScreen(startRecording=False)  # calibration screens are not recorded
            self._calibrationScreenOpened(e)
            closeScreenOnEnd = True
            if self.pgl.isOpen() is False:
                pglMessages.message(f"Display {self.luminanceCalibrationData.settingsName} did not open, cannot validate.")
                return None
        
        # defaults for nRepeats and nSteps
        if nRepeats is None:
            nRepeats = self.luminanceCalibrationData.nRepeats
        if nSteps is None:
            nSteps = self.luminanceCalibrationData.nSteps
            
        # Calculate inverse gamma table from calibration measurements
        inverseGammaTable = self.luminanceCalibrationData.calculateInverseGamma(gamma=gamma)
        if inverseGammaTable is None: return None
        
        # start at the lowest gray level the gamma table maps to a level the calibration could
        # measure, so the search for the lowest measurable level is not repeated
        lowestValue, lowestSource = self._lowestMeasurableValidationValue(inverseGammaTable)

        # Run calibration with the inverse gamma table
        luminanceValidationData = self._calibrateLuminance(
            e,
            self.luminanceCalibrationData.settingsName,
            nRepeats=nRepeats, 
            nSteps=nSteps,
            validate=True,
            inverseGammaTable=inverseGammaTable,
            validationGamma=gamma,
            lowestMeasurableValue=lowestValue,
            lowestMeasurableSource=lowestSource
        )
        
        # aborted (end key)
        if luminanceValidationData is None:
            if closeScreenOnEnd: e.endScreen()
            return None

        # save the gamma that we were trying to achieve
        luminanceValidationData.gamma = gamma
        
        if closeScreenOnEnd:
            self.luminanceValidationData = luminanceValidationData
            e.endScreen()
            self.saveLuminanceCalibration()
            
        return luminanceValidationData
 
    # ================================================================
    def _lowestMeasuredGray(self):
        '''
        The lowest gray level (0-1, linear gamma table) measured in the current luminance
        calibration, or None if there is no luminance calibration with measurements.
        '''
        data = getattr(self, "luminanceCalibrationData", None)
        if data is None or not self.checkLuminanceCalibrationData(data): return None
        medians = data.getMedianMeasurements()
        if medians is None: return None
        values, measurements = np.asarray(medians[0], dtype=float), np.asarray(medians[1], dtype=float)
        measured = values[np.isfinite(measurements)]
        return float(np.min(measured)) if len(measured) else None

    # ================================================================
    def _lowestMeasurableValidationValue(self, inverseGammaTable):
        '''
        The lowest gray level to validate with inverseGammaTable: the first one the table maps to
        a display output at or above the lowest level measured in the luminance calibration (made
        with a linear table). Returns (value, description), or (None, None) to search instead.
        '''
        lowestOutput = self._lowestMeasuredGray()
        if lowestOutput is None: return (None, None)
        # gray levels whose output on every channel reaches that level
        table = np.minimum.reduce([np.asarray(channel, dtype=float) for channel in inverseGammaTable])
        reached = np.nonzero(table >= lowestOutput - 1e-9)[0]
        if len(reached) == 0: return (None, None)
        value = reached[0] / (len(table) - 1)
        if lowestOutput <= 0: return (value, "black was measurable in the calibration")
        return (value, f"calculated from the calibration: the gamma table maps it to gray {lowestOutput:.4f}, the lowest level measured")

    ################################################################
    # Color (spectral) calibration
    ################################################################
    # colors measured by default: primaries, black, white and secondaries
    defaultSpectrumTestColors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]]
    # display values and measurements at each value of the red, green and blue channel ramps
    defaultChannelSteps = 64
    defaultChannelRepeats = 2

    # ================================================================
    def calibrateSpectrum(self, settingsName=None, testColors=None, runColorValidation=True, nChannelSteps=None, nChannelRepeats=None, runImageValidation=True, nRepeats=4):
        '''
        Measure the luminance and CIE x,y of the display for a set of test colors (by
        default the R, G, B primaries, black, white and the secondaries) and of each
        channel alone, with a linear gamma table. Color conversions (RGB to XYZ, DKL, Lab)
        are made from these. Needs a device that measures x,y (supportsChromaticity, e.g.
        the Minolta CS-100A or the PR650). A device that also measures spectra
        (supportsSpectrum, e.g. the PR650) records the spectrum of each test color too,
        which display() plots but which is not needed for color conversion. Saves to the
        display's spectrum calibration directory.

        Args:
            settingsName (str or pglSettings): PGL settings to calibrate with, by name or themselves. None (default) uses the default settings.
            testColors: list of [r, g, b] colors in 0-1 to measure. None uses defaultSpectrumTestColors.
            runColorValidation (bool): If True (default), validate color conversion with the new
                spectral calibration and the luminance calibration selected for the display (see validateColor).
            nChannelSteps (int): also measure the red, green and blue channels alone at this many display
                values (None: defaultChannelSteps, 64; 0 to skip). Color conversions then use each channel's own response, so
                gray keeps its color at every level even when the channels' curves differ.
            nChannelRepeats (int): measurements at each display value of the channel ramps (None: defaultChannelRepeats, 2)
            runImageValidation (bool): If True (default), validate the color of sRGB images and
                Rec.709 movies with the new spectral calibration (see validateImageColor).
            nRepeats (int): measurements of each color in the validations (default 4)

        Returns:
            pglDisplaySpectralCalibrationData, or None if the calibration could not run.
        '''
        if self._getColorCalibrationDevice("The color calibration") is None: return None

        # open the display with specified settings
        e = pglExperiment(self.pgl, **self._experimentSettings(settingsName))
        if e.isInitialized is False:
            pglMessages.warning(f"(pglDisplayCalibration:calibrateSpectrum) Could not initialize experiment with settings: {self._settingsLabel(settingsName)}")
            return None
        e.settings.closeScreenOnEnd = True
        e.initScreen(startRecording=False)  # calibration screens are not recorded
        self._calibrationScreenOpened(e)
        if self.pgl.isOpen() is False:
            pglMessages.warning(f"Display {self._settingsLabel(settingsName)} did not open, cannot calibrate.")
            return None

        # measure, save and show
        self.spectralCalibrationData = self._calibrateSpectrum(e, settingsName, testColors, nChannelSteps=nChannelSteps, nChannelRepeats=nChannelRepeats)
        e.endScreen()
        if self.spectralCalibrationData is None: return None
        spectrumDir = self.spectralCalibrationData.save()
        # the display uses its latest spectrum calibration: this one
        if spectrumDir is not None: pglSettingsManager.setCalibrationToLatest(e.settings.displays[0], "spectrum")
        self.spectralCalibrationData.display()
        spectrum = self.spectralCalibrationData
        if runColorValidation and spectrumDir is not None:
            self.validateColor(settingsName, nRepeats=nRepeats, spectrumCalibration=spectrumDir.name)
            if self.aborted: return spectrum
        if runImageValidation and spectrumDir is not None:
            self.validateImageColor(settingsName, nRepeats=nRepeats, spectrumCalibration=spectrumDir.name)
        return spectrum

    # ================================================================
    def _calibrateSpectrum(self, e, settingsName, testColors=None, nChannelSteps=None, nChannelRepeats=None):
        '''
        Measure the luminance and x,y (and the spectrum, if the device measures spectra) of
        each test color on an open display, then (if nChannelSteps > 0) each channel alone
        (see _measureChannelRamps). Returns pglDisplaySpectralCalibrationData (not saved),
        or None on failure.
        '''
        device = self.luminanceCalibrationDevice
        if testColors is None: testColors = self.defaultSpectrumTestColors
        if nChannelSteps is None: nChannelSteps = self.defaultChannelSteps
        if nChannelRepeats is None: nChannelRepeats = self.defaultChannelRepeats
        testColors = np.array(testColors, dtype=float)
        if testColors.ndim != 2 or testColors.shape[1] != 3:
            pglMessages.warning("testColors must be a list of [r, g, b] colors.")
            return None

        # record what was measured
        data = pglDisplaySpectralCalibrationData()
        data.creationDateTime = datetime.now()
        # None means the default settings: record the name of the settings the display opened with
        data.settingsName, data.settings = self._settingsRecord(settingsName, e)
        data.deviceDescription = device.description
        data.units = device.units()
        data.spectrumUnits = device.spectrumUnits
        data.testColors = testColors
        # fit the conversion to all the measured colors (see colorModel)
        data.colorModel = "fit"
        displayNumber = data.settings.displays[0].currentDisplayNum
        try:
            gpu = next(iter(self.pgl.gpuInfo.values()))
            data.displayInfo = gpu.get('Displays', [])[displayNumber]
            data.metalInfo = self.pgl.info()
        except Exception as ex:
            pglMessages.warning(f"Could not get display info: {ex}", level=1)

        # measure with a linear gamma table
        originalGammaTable = self.pgl.getGammaTable(displayNumber)
        self.pgl.setGammaTableLinear(displayNumber)
        stepName = self._colorMeasurementStepName(device)
        pglMessages.printHeader(f"{stepName}: {len(testColors)} colors")
        # black is often too dim for the device. Skip it if the luminance calibration could not
        # measure it; otherwise try it once without device warnings, since it may fail
        # (only a luminance calibration made with the same settings counts)
        sameSettings = getattr(getattr(self, "luminanceCalibrationData", None), "settingsName", None) == data.settingsName
        lowestMeasurable = self._lowestMeasuredGray() if sameSettings else None
        skipBlack = lowestMeasurable is not None and lowestMeasurable > 0
        if skipBlack: pglMessages.print(f"Black will not be measured: the luminance calibration could not measure below gray {lowestMeasurable:.4f}.")
        radiance, luminance, chromaticity, failedColors = [], [], [], []
        blackNotMeasured = False
        try:
            for color in tqdm(testColors, desc=stepName, unit="colors"):
                # stop if the end key (escape) was pressed
                if self._checkAbort(): return None
                isBlack = not np.any(color)
                if isBlack and skipBlack:
                    blackNotMeasured = True
                    radiance.append(None)
                    luminance.append(np.nan)
                    chromaticity.append([np.nan, np.nan])
                    continue
                # show the color and let the display settle
                for iFlush in range(2):
                    self.pgl.clearScreen(list(color))
                    self.pgl.flush()
                self.pgl.waitSecs(self.colorSettleTime)
                # spectrum (if the device measures spectra), then luminance and x,y, trying a few
                # times since dim colors can fail (black once and quietly, since it is expected
                # to fail on many displays)
                nTries = 1 if isBlack else self.nMeasurementTries
                spectrum, thisLuminance, x, y = None, None, None, None
                device.quietErrors = isBlack
                try:
                    if device.supportsSpectrum:
                        for iTry in range(nTries):
                            spectrum = device.measureSpectrum()
                            if spectrum is not None: break
                    # a color too dim for a spectrum is too dim for luminance and x,y as well
                    if spectrum is not None or not device.supportsSpectrum:
                        for iTry in range(nTries):
                            thisLuminance, x, y = device.measureColor()
                            if thisLuminance is not None: break
                finally:
                    device.quietErrors = False
                # the spectrum, kept even if luminance and x,y then failed
                if spectrum is not None:
                    wavelength, thisRadiance = spectrum
                    if data.wavelength is None: data.wavelength = wavelength
                    if len(thisRadiance) != len(data.wavelength):
                        pglMessages.warning(f"Spectrum for color {list(color)} has {len(thisRadiance)} wavelengths, expected {len(data.wavelength)}. Stopping the color calibration.")
                        return None
                radiance.append(None if spectrum is None else thisRadiance)
                if thisLuminance is None:
                    # record as not measured (NaN) and carry on with the other colors
                    if isBlack: blackNotMeasured = True
                    else: failedColors.append(color.tolist())
                    luminance.append(np.nan)
                    chromaticity.append([np.nan, np.nan])
                    continue
                luminance.append(thisLuminance)
                chromaticity.append([np.nan if x is None else x, np.nan if y is None else y])

            # each channel alone, still with the linear gamma table, for its own response curve
            if nChannelSteps > 0:
                ramps = self._measureChannelRamps(nChannelSteps, nChannelRepeats)
                if ramps is None: return None
                data.channelValues, data.channelLuminance, data.channelChromaticity = ramps
                data.nChannelSteps, data.nChannelRepeats = int(nChannelSteps), int(nChannelRepeats)
        finally:
            # restore the original gamma table
            self.pgl.setGammaTable(displayNumber, originalGammaTable[0], originalGammaTable[1], originalGammaTable[2])

        if not np.any(np.isfinite(luminance)):
            pglMessages.warning("None of the test colors could be measured. Check that the device is pointed at the display and working.")
            return None
        if blackNotMeasured:
            pglMessages.print("Black was too dim to measure, so it is saved as not measured (NaN). Color conversions and the predictions from the primaries assume black emits no light.")
        if failedColors:
            pglMessages.warning(f"Could not measure {failedColors} after {self.nMeasurementTries} tries, probably because the light level is too low for the device. These colors are saved as not measured (NaN).", level=1)

        # failed colors get NaN spectra (no spectra at all if the device does not measure them)
        if data.wavelength is not None: data.radiance = np.array([np.full(len(data.wavelength), np.nan) if r is None else r for r in radiance])
        data.luminance = np.array(luminance)
        data.chromaticity = np.array(chromaticity)
        # with the channel ramps, each primary's color at each level (see colorModel)
        if data.hasChannelCurves(): data.colorModel = "levels"
        return data

    # ================================================================
    @staticmethod
    def _colorMeasurementStepName(device):
        '''
        Title of the step that measures the test colors: "Measuring spectrum" for a device that
        measures spectra, otherwise "Measuring color"
        '''
        return "Measuring spectrum" if device.supportsSpectrum else "Measuring color"

    # ================================================================
    def _measureChannelRamps(self, nSteps=64, nRepeats=2):
        '''
        Measure the luminance and x,y of the red, green and blue channels, each alone, at nSteps
        display values from 1/nSteps to 1 (rounded to 8-bit levels), on an open display that has a
        linear gamma table. Each channel is measured from full intensity down and stops at the first
        value that can't be measured (lower values are dimmer still); the dim end is later
        extrapolated as for the luminance calibration.

        Returns:
            (values, luminance, chromaticity) sorted by value: values (nSteps * nRepeats), luminance
            (3 x n) and chromaticity (3 x n x 2), NaN where not measured; or None if aborted
        '''
        device = self.luminanceCalibrationDevice
        nSteps, nRepeats = int(nSteps), max(1, int(nRepeats))
        levels = np.round(np.arange(1, nSteps + 1) / nSteps * 255) / 255
        values = np.repeat(levels, nRepeats)
        luminance = np.full((3, len(values)), np.nan)
        chromaticity = np.full((3, len(values), 2), np.nan)
        pglMessages.printHeader(f"Measuring the red, green and blue channels alone: {nSteps} levels x {nRepeats} repeat{'s' if nRepeats != 1 else ''}")
        progress = tqdm(total=3 * nSteps, desc="Measuring channels", unit="levels")
        try:
            for channel, name in enumerate(pglDisplaySpectralCalibrationData.channelNames):
                lowest = None
                for iLevel in reversed(range(nSteps)):
                    # stop if the end key (escape) was pressed
                    if self._checkAbort(): return None
                    color = [0.0, 0.0, 0.0]
                    color[channel] = float(levels[iLevel])
                    for iFlush in range(2):
                        self.pgl.clearScreen(color)
                        self.pgl.flush()
                    self.pgl.waitSecs(self.colorSettleTime)
                    # the dimmest levels are expected to fail, so device warnings are quiet
                    device.quietErrors = True
                    try:
                        for iRepeat in range(nRepeats):
                            for iTry in range(self.nMeasurementTries):
                                thisLuminance, x, y = device.measureColor()
                                if thisLuminance is not None: break
                            if thisLuminance is None:
                                # too dim: don't spend more tries on this level
                                if iRepeat == 0: break
                                continue
                            index = iLevel * nRepeats + iRepeat
                            luminance[channel, index] = thisLuminance
                            chromaticity[channel, index] = [np.nan if x is None else x, np.nan if y is None else y]
                    finally:
                        device.quietErrors = False
                    progress.update(1)
                    if not np.any(np.isfinite(luminance[channel, iLevel * nRepeats:(iLevel + 1) * nRepeats])):
                        # lower levels are dimmer, so skip them
                        progress.update(iLevel)
                        break
                    lowest = levels[iLevel]
                if lowest is None: pglMessages.warning(f"The {name} channel could not be measured at all. Check that the device is pointed at the display.", level=1)
                else: pglMessages.print(f"{name} channel: measured from display value 1 down to {lowest:.3f}{'' if lowest <= levels[0] else '; below that it is extrapolated'}")
        finally:
            progress.close()
        return values, luminance, chromaticity

    ################################################################
    # Color validation
    ################################################################
    # ================================================================
    @staticmethod
    def getColorValidationTargets():
        '''
        Default colors for validateColor, as DKL coordinates (luminance, L-M, S cone contrast
        relative to the display's mid gray) with labels: the mid gray, luminance contrast
        +-0.5, and the endpoints of the pglStimulusGrating redGreen and blueYellow
        gratings at contrast 0.5 and 1.

        Returns:
            (np.ndarray n x 3, list of str)
        '''
        from .pglStimuli import pglStimulusGrating
        targets, labels = [[0, 0, 0], [0.5, 0, 0], [-0.5, 0, 0]], ["gray", "lighter", "darker"]
        for shortcut, names in (("redGreen", ("red", "green")), ("blueYellow", ("violet", "yellow"))):
            colorSpace, first, second = pglStimulusGrating.colorShortcuts[shortcut]
            for contrast in (0.5, 1.0):
                targets += [list(contrast * np.array(first)), list(contrast * np.array(second))]
                labels += [f"{names[0]} {contrast:g}", f"{names[1]} {contrast:g}"]
        return np.array(targets, dtype=float), labels

    # ================================================================
    def validateColor(self, settingsName=None, gammas=(1.0, 2.2), targets=None, nRepeats=4, save=True, luminanceCalibration=None, spectrumCalibration=None):
        '''
        Validate color conversion: show colors computed from the display's calibrations
        and measure them. For each gamma setting, opens the display through
        pglExperiment (as an experiment would), converts each target color to drawn rgb
        with e.getDisplayCalibrations(), shows it full screen and measures its
        luminance and CIE x,y. Results (target and measured XYZ, DKL and Lab, and the
        errors) are added to the spectral calibration's colorValidation and plotted
        with its displayColorValidation(). Matching results across gamma settings show
        that the conversion accounts for the gamma table.

        Needs a device that measures x,y (supportsChromaticity, e.g. the Minolta CS-100A or the PR650), and a luminance and a
        spectral calibration selected for the display in pgl.displaySettings().

        Args:
            settingsName (str or pglSettings): PGL settings that open the display, by name or themselves. None (default) uses the default settings.
            gammas (list of float): calibrateForGamma settings to test
            targets (array, optional): colors to measure as DKL coordinates (n x 3,
                relative to the mid gray). Defaults to getColorValidationTargets().
                Include [0, 0, 0] (gray) so measured contrasts are relative to the measured gray.
            nRepeats (int): measurements of each color (default 4); the median luminance and x, y are used.
                Each color is shown for colorSettleTime seconds (default 0.5) before it is measured.
            save (bool): save the results in the spectral calibration (default True)
            luminanceCalibration, spectrumCalibration (str, optional): which calibrations to
                validate, by directory name (e.g. "20261212_143002"); default to the ones
                selected for the display in pgl.displaySettings()

        Returns:
            pglDisplaySpectralCalibrationData with the results, or None if the validation could not run
        '''
        device = self._getColorCalibrationDevice("Color validation")
        if device is None: return None
        if targets is None: targets, labels = self.getColorValidationTargets()
        else:
            targets = np.atleast_2d(np.asarray(targets, dtype=float))
            labels = [f"DKL {np.round(t, 3).tolist()}" for t in targets]
        if targets.shape[1] != 3:
            pglMessages.warning("Color validation targets must be DKL coordinates, 3 values per color.")
            return None

        spectrum, spectrumDir, validationID = None, None, datetime.now().isoformat(timespec="seconds")
        for gamma in gammas:
            # open the display with this gamma setting (only for this experiment, settings are not changed)
            e = pglExperiment(self.pgl, **self._experimentSettings(settingsName))
            if e.isInitialized is False:
                pglMessages.warning(f"Could not initialize experiment with settings: {self._settingsLabel(settingsName)}")
                return None
            e.settings.calibrateForGamma = [gamma] + [g for g in e.settings.calibrateForGamma if g != gamma]
            # calibrations to validate, if not the ones selected for the display
            if luminanceCalibration: e.settings.displays[0].luminanceCalibration = [luminanceCalibration]
            if spectrumCalibration: e.settings.displays[0].spectrumCalibration = [spectrumCalibration]
            e.settings.closeScreenOnEnd = True
            e.initScreen(startRecording=False)  # calibration screens are not recorded
            self._calibrationScreenOpened(e)
            if self.pgl.isOpen() is False:
                pglMessages.warning(f"Display {self._settingsLabel(settingsName)} did not open, cannot validate.")
                return None
            try:
                calibrations = e.getDisplayCalibrations()
                if calibrations.luminance is None or calibrations.spectrum is None:
                    if luminanceCalibration or spectrumCalibration: pglMessages.warning(f"Could not load the calibrations to validate (luminance {luminanceCalibration or 'selected'}, spectrum {spectrumCalibration or 'selected'}) for display {calibrations.displayName}. Check that they exist in pgl.displaySettings().")
                    else: pglMessages.warning(f"Color validation needs a luminance and a spectral calibration for display {calibrations.displayName}. Select both in pgl.displaySettings() and rerun.")
                    return None
                result = self._measureColorTargets(calibrations, targets, nRepeats)
            finally:
                e.endScreen()
            if result is None: return None
            result.update({"validationID": validationID, "gamma": float(gamma), "labels": labels, "settingsName": e.settings.name, "device": device.description, "units": device.units(), "calibrations": dict(e.state.calibrations)})
            # results go with the spectral calibration that was used
            if spectrum is None: spectrum, spectrumDir = calibrations.spectrum, e._getDisplayCalibrationDir("spectrum")
            spectrum.colorValidation = list(spectrum.colorValidation) + [result]

        if save and spectrumDir is not None: spectrum.save(filepath=spectrumDir)
        self.spectralCalibrationData = spectrum
        spectrum.displayColorValidation()
        return spectrum

    # ================================================================
    def _measureColorTargets(self, calibrations, targets, nRepeats=4):
        '''
        Show and measure each DKL target on an open display: wait colorSettleTime, then measure
        nRepeats times and use the median luminance and x, y. Returns a dict of lists (JSON
        serializable) with target and measured colors (and every measurement), or None on failure.
        '''
        device = self.luminanceCalibrationDevice
        # what to draw and the color it should produce
        drawn = calibrations.dkl2rgb(targets)
        targetXYZ = calibrations.dkl2XYZ(targets)
        if drawn is None or targetXYZ is None: return None

        nRepeats = max(1, int(nRepeats))
        pglMessages.printHeader(f"Measuring {len(targets)} colors x {nRepeats} repeat{'s' if nRepeats != 1 else ''} (calibrateForGamma {calibrations.gamma})")
        measuredXYZ, repeatXYZ = [], []
        for color in tqdm(drawn, desc=f"Validating color (gamma {calibrations.gamma})", unit="colors"):
            # stop if the end key (escape) was pressed
            if self._checkAbort(): return None
            for iFlush in range(2):
                self.pgl.clearScreen(list(color))
                self.pgl.flush()
            # let the display settle, then measure
            xyY = self._measureShownColor(nRepeats)
            if xyY is None: return None
            repeatXYZ.append(calibrations.spectrum.xyY2XYZ(xyY).tolist())
            measuredXYZ.append(self._medianXYZ(xyY))
        measuredXYZ = np.array(measuredXYZ, dtype=float)
        if np.isnan(measuredXYZ).any():
            pglMessages.warning("Some colors could not be measured; they are saved as not measured (NaN).", level=1)

        # contrasts relative to the measured gray if it was measured, otherwise the predicted one
        iGray = np.where(np.all(targets == 0, axis=1))[0]
        grayXYZ = measuredXYZ[iGray[0]] if len(iGray) and np.all(np.isfinite(measuredXYZ[iGray[0]])) else None
        measuredDKL = calibrations.XYZ2dkl(measuredXYZ, backgroundXYZ=grayXYZ)
        targetLab, measuredLab = calibrations.spectrum.XYZ2lab(targetXYZ), calibrations.spectrum.XYZ2lab(measuredXYZ)
        return {"targetDKL": targets.tolist(), "drawnRGB": np.asarray(drawn).tolist(), "targetXYZ": targetXYZ.tolist(), "measuredXYZ": measuredXYZ.tolist(),
                "nRepeats": nRepeats, "settleTime": self.colorSettleTime, "measuredXYZRepeats": repeatXYZ,
                "measuredDKL": measuredDKL.tolist(), "relativeToMeasuredGray": grayXYZ is not None, "targetLab": targetLab.tolist(), "measuredLab": measuredLab.tolist(),
                "deltaE": np.linalg.norm(measuredLab - targetLab, axis=-1).tolist()}

    # ================================================================
    def _measureShownColor(self, nRepeats):
        '''
        Measure the color on the screen: wait colorSettleTime for the display to settle, then
        measure luminance and CIE x, y nRepeats times (trying each up to nMeasurementTries times).
        If the first measurement fails every try (usually a color too dim for the device), the
        other repeats are skipped, since they would fail too.

        Returns:
            np.ndarray (nRepeats x 3) of x, y, luminance, NaN for a measurement that failed every
            try, or None if the calibration was aborted or the device does not measure x, y
        '''
        device = self.luminanceCalibrationDevice
        self.pgl.waitSecs(self.colorSettleTime)
        xyY = np.full((max(1, int(nRepeats)), 3), np.nan)
        for iRepeat in range(len(xyY)):
            if self._checkAbort(): return None
            for iTry in range(self.nMeasurementTries):
                luminance, x, y = device.measureColor()
                if luminance is not None: break
            if luminance is not None and x is None:
                pglMessages.warning(f"{device.description} did not return CIE x,y, which color validation needs. Use a device that measures x,y, such as the Minolta CS-100A or the PR650.")
                return None
            if luminance is not None: xyY[iRepeat] = [x, y, luminance]
            elif iRepeat == 0:
                # not measurable: the other repeats would fail too
                if len(xyY) > 1: pglMessages.print(f"Could not measure this color in {self.nMeasurementTries} tries (too dim for the {device.description}?); skipping its other {len(xyY) - 1} repeats.")
                break
        return xyY

    # ================================================================
    @staticmethod
    def _medianXYZ(xyY):
        '''XYZ of the median of the measurements (x, y, luminance rows) that worked, NaN if none did'''
        valid = np.all(np.isfinite(xyY), axis=1)
        if not np.any(valid): return np.full(3, np.nan)
        return pglDisplaySpectralCalibrationData.xyY2XYZ(np.median(xyY[valid], axis=0))

    ################################################################
    # Image and movie color validation
    ################################################################
    # ================================================================
    @staticmethod
    def getImageValidationPatches():
        '''
        The sRGB values validateImageColor shows: red, green and blue at 0.25, 0.5,
        0.75 and 1, grays from black to white, and cyan, magenta and yellow. Values
        are rounded to 8 bits, as they are stored in the images and movies.

        Returns:
            (np.ndarray n x 3, list of str)
        '''
        values, labels = [], []
        for name, channel in (("red", 0), ("green", 1), ("blue", 2)):
            for level in (0.25, 0.5, 0.75, 1.0):
                value = np.zeros(3)
                value[channel] = level
                values.append(value)
                labels.append(f"{name} {level:g}")
        for level in (0.0, 0.25, 0.5, 0.75, 1.0):
            values.append(np.full(3, level))
            labels.append("black" if level == 0 else "white" if level == 1 else f"gray {level:g}")
        for name, value in (("cyan", [0, 1, 1]), ("magenta", [1, 0, 1]), ("yellow", [1, 1, 0])):
            values.append(np.array(value, dtype=float))
            labels.append(name)
        return np.round(np.array(values) * 255) / 255, labels

    # ================================================================
    def validateImageColor(self, settingsName=None, nRepeats=4, movies=True, save=True, luminanceCalibration=None, spectrumCalibration=None, gamma=2.2, colorManagement=None, displayProfile=None):
        '''
        Validate the color of images and movies: show patches as sRGB-tagged PNG
        images through pglImage (imageCreate and imageDisplay, as an experiment
        would) and, if movies is True, as Rec.709-tagged movies (H.264 and ProRes
        422 HQ, made with ffmpeg) through pgl.movie, full screen, and measure each
        with the photometer. Measured colors are compared with the colors the
        images and movies should produce on a correctly color managed display:

            XYZ = display black + whiteLuminance * (XYZ of the value in its color space)

        where whiteLuminance is the luminance pgl shows image white at (the
        brightest D65 white the display can produce). Images are decoded with the
        sRGB curve, movies with BT.1886 (a 2.4 power, as pgl decodes Rec.709).

        Runs with the colorManagement of the settings, or the one given. With "pgl",
        this checks the GPU conversion of images and movies to the display. With
        "macOS", ColorSync converts them to the display's color profile, and image
        white is shown as the display's own white at full luminance (ColorSync's
        relative colorimetric conversion), so the expected colors are adapted (Bradford)
        to the display white. The profile can be the one macOS has for the display
        (displayProfile "macOS"), or one pgl makes from the display's calibrations
        (displayProfile "pgl", see pglDisplayCalibrations.makeColorProfile), which tests
        how well ColorSync does when it is given the measured primaries.

        Needs a device that measures x,y (supportsChromaticity, e.g. the Minolta CS-100A or the PR650), and for colorManagement
        "pgl" a spectral calibration or a color profile for the display. Results
        are added to the spectral calibration's imageValidation and plotted with its
        displayImageValidation().

        Args:
            settingsName (str or pglSettings): PGL settings that open the display, by name or themselves. None (default) uses the default settings.
            nRepeats (int): measurements of each patch (default 4); the median is used
            movies (bool): also validate movies (default True). Needs ffmpeg to make them.
            save (bool): save the results in the spectral calibration (default True)
            luminanceCalibration, spectrumCalibration (str, optional): which calibrations to
                use, by directory name; default to the ones selected for the display
            gamma (float): calibrateForGamma to show the images and movies with (default 2.2, as
                they are normally shown; the display is set to it only for the validation, settings
                are not changed). With 1.0 the gamma table is very steep for dark values, which the
                display does not reproduce exactly, so colors that need a dark level of a primary
                are off.
            colorManagement (str, optional): "pgl" or "macOS" for this validation; defaults to the
                settings' colorManagement (settings are not changed)
            displayProfile (str, optional): with colorManagement "macOS", the display profile
                ColorSync converts to: "macOS" (default) for the one macOS has for the display, or
                "pgl" for one made from the display's calibrations (saved in the spectral calibration's
                folder). The pgl profile is assigned to the display for the validation only (macOS
                uses it for all apps meanwhile), and the display's own profile is restored after.

        Returns:
            list of dict: results for each source (image, and each movie format), or None if the validation could not run
        '''
        import io, shutil, hashlib, time
        from PIL import Image, ImageCms
        device = self._getColorCalibrationDevice("Image color validation")
        if device is None: return None
        values, labels = self.getImageValidationPatches()
        nRepeats = max(1, int(nRepeats))
        validationID = datetime.now().isoformat(timespec="seconds")

        # the movies, made before the display opens (in ~/Movies, which mglMetal can read)
        movieDir, moviePaths = None, {}
        if movies:
            movieDir = Path.home() / "Movies" / "pglValidation" / datetime.now().strftime("%Y%m%d_%H%M%S")
            try:
                movieDir.mkdir(parents=True, exist_ok=True)
                moviePaths = self._makeValidationMovies(values, movieDir) or {}
            except OSError as error:
                pglMessages.warning(f"Skipping the movie validation: could not make the movies in {movieDir} ({error}).", level=1)

        # open the display as an experiment would
        e = pglExperiment(self.pgl, **self._experimentSettings(settingsName))
        if e.isInitialized is False:
            pglMessages.warning(f"Could not initialize experiment with settings: {self._settingsLabel(settingsName)}")
            if movieDir is not None: shutil.rmtree(movieDir, ignore_errors=True)
            return None
        # this gamma setting only for this experiment, settings are not changed
        e.settings.calibrateForGamma = [gamma] + [g for g in e.settings.calibrateForGamma if g != gamma]
        if luminanceCalibration: e.settings.displays[0].luminanceCalibration = [luminanceCalibration]
        if spectrumCalibration: e.settings.displays[0].spectrumCalibration = [spectrumCalibration]
        if colorManagement is not None: e.settings.colorManagement = colorManagement
        e.settings.closeScreenOnEnd = True

        # the display profile ColorSync converts to with colorManagement macOS: assigned before the
        # screen opens, since macOS reloads the display's gamma table when its profile changes
        display, previousProfile, profileAssigned = e.settings.displays[0], None, False
        if displayProfile not in (None, "macOS", "pgl") or (displayProfile == "pgl" and getattr(e.settings, "colorManagement", "macOS") != "macOS"):
            pglMessages.warning(f"displayProfile {displayProfile!r} can't be used: it is \"macOS\" or \"pgl\", for colorManagement \"macOS\". Pass colorManagement=\"macOS\" to validate with a display profile.")
            if movieDir is not None: shutil.rmtree(movieDir, ignore_errors=True)
            return None
        if displayProfile == "pgl":
            profileFile = self._makeValidationColorProfile(e)
            previousProfile = display.getCustomColorProfile() if profileFile is not None else None
            if profileFile is None or not display.setColorProfile(profileFile):
                if movieDir is not None: shutil.rmtree(movieDir, ignore_errors=True)
                return None
            profileAssigned = True
            pglMessages.print(f"Assigned the color profile {profileFile} to display {display.name} for the validation")
            # let macOS apply it
            time.sleep(1)

        results, spectrum, spectrumDir = [], None, None
        try:
            e.initScreen(startRecording=False)  # calibration screens are not recorded
            self._calibrationScreenOpened(e)
            if self.pgl.isOpen() is False:
                pglMessages.warning(f"Display {self._settingsLabel(settingsName)} did not open, cannot validate.")
                return None
            mode = (e.state.colorManagement or {}).get("colorManagement", "macOS")
            conversion = self.pgl.sourceColorConversion
            if mode == "pgl" and conversion is None:
                pglMessages.warning("Cannot validate image color: there is no conversion of images to this display (it needs a spectral calibration or a color profile for the display). Select a spectral calibration in pgl.displaySettings() and rerun.")
                return None
            # the display profile ColorSync converts to, recorded with the results
            profileSpace, profileInfo = None, None
            if mode == "macOS":
                profileBytes = display.getColorProfile()
                profileSpace = pglColorSpace.fromICC(profileBytes, warn=False) if profileBytes else None
                profileInfo = {"source": displayProfile or "macOS", "description": profileSpace.description if profileSpace is not None else None,
                               "toXYZ": profileSpace.toXYZ.tolist() if profileSpace is not None else None, "sha256": hashlib.sha256(profileBytes).hexdigest() if profileBytes else None}
                pglMessages.print(f"colorManagement macOS: ColorSync converts images and movies to the display profile \"{profileInfo['description']}\" ({'made from pgl calibrations' if displayProfile == 'pgl' else 'the one macOS has for the display'}); image white is shown as the display's own white.")
            calibrations = e.getDisplayCalibrations()
            spectrum, spectrumDir = calibrations.spectrum, e._getDisplayCalibrationDir("spectrum")
            width, height = self.pgl.screenWidth.deg, self.pgl.screenHeight.deg
            srgbProfile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            sources = [("image (sRGB PNG)", None)] + [(f"movie ({name})", paths) for name, paths in moviePaths.items()]
            pglMessages.printHeader(f"Measuring {len(values)} patches x {nRepeats} repeat{'s' if nRepeats != 1 else ''} as {', '.join(name for name, paths in sources)} (colorManagement {mode})")

            for sourceName, paths in sources:
                measuredXYZ, repeatXYZ, colorSpace = [], [], None
                for iValue, value in enumerate(tqdm(values, desc=f"Validating {sourceName}", unit="patches")):
                    if self._checkAbort(): return None
                    if paths is None:
                        # an sRGB-tagged PNG, read back so its profile is read as for an image file
                        buffer = io.BytesIO()
                        Image.new("RGB", (64, 64), tuple(int(round(v * 255)) for v in value)).save(buffer, format="PNG", icc_profile=srgbProfile)
                        buffer.seek(0)
                        imageInstance = self.pgl.imageCreate(Image.open(buffer), colorSpace="automatic", gamma="automatic")
                        if imageInstance is None:
                            pglMessages.warning("Could not create the validation image.")
                            return None
                        colorSpace = imageInstance.colorSpace
                        for iFlush in range(2):
                            self.pgl.clearScreen([0, 0, 0])
                            self.pgl.imageDisplay(imageInstance, x=0, y=0, width=width, height=height)
                            self.pgl.flush()
                        xyY = self._measureShownColor(nRepeats)
                        self.pgl.imageDelete(imageInstance)
                    else:
                        # play the movie for movieSettleTime; it holds its last frame while measured
                        movie = self.pgl.movie(str(paths[iValue]), colorSpace="automatic", gamma="automatic")
                        if movie.setDisplayPosition(x=0, y=0, displayWidth=width, displayHeight=height) is False:
                            pglMessages.warning(f"Could not open the validation movie {paths[iValue]}.")
                            return None
                        colorSpace = movie.colorSpace
                        startTime = self.pgl.getSecs()
                        while self.pgl.getSecs() - startTime < self.movieSettleTime:
                            self.pgl.clearScreen([0, 0, 0])
                            movie.drawFrame()
                            self.pgl.flush()
                        xyY = self._measureShownColor(nRepeats)
                        movie.delete()
                    if xyY is None: return None
                    repeatXYZ.append(pglDisplaySpectralCalibrationData.xyY2XYZ(xyY).tolist())
                    measuredXYZ.append(self._medianXYZ(xyY))
                result = self._compareImageValidation(values, np.array(measuredXYZ, dtype=float), colorSpace, mode, conversion, spectrum, displayProfile=profileSpace)
                result.update({"validationID": validationID, "source": sourceName, "labels": labels, "values": values.tolist(), "measuredXYZRepeats": repeatXYZ,
                               "nRepeats": nRepeats, "settleTime": self.colorSettleTime, "movieSettleTime": self.movieSettleTime if paths is not None else None,
                               "gamma": float(e.settings.calibrateForGamma[0]) if e.settings.calibrateForGamma else None,
                               "settingsName": e.settings.name, "device": device.description, "units": device.units(), "calibrations": dict(e.state.calibrations),
                               "displayProfile": profileInfo})
                results.append(result)
        finally:
            e.endScreen()
            # give the display back its own profile
            if profileAssigned and display.setColorProfile(previousProfile): pglMessages.print(f"Restored the color profile of display {display.name}")
            # calibration screens are not recorded: discard the movie playback bookkeeping, which
            # would otherwise stop the next screen from opening (e.g. validateBitDepth)
            self.pgl.movieRecordClear()
            self.pgl.movieDrawRecordClear()
            if movieDir is not None: shutil.rmtree(movieDir, ignore_errors=True)

        # results go with the spectral calibration that was used
        if spectrum is not None:
            spectrum.imageValidation = list(spectrum.imageValidation) + results
            if save and spectrumDir is not None: spectrum.save(filepath=spectrumDir)
            self.spectralCalibrationData = spectrum
            spectrum.displayImageValidation(validationID)
        else:
            if save: pglMessages.warning("The image validation results are not saved, since the display has no spectral calibration to save them with.", level=1)
            pglDisplaySpectralCalibrationData.plotImageValidation(results)
        return results

    # ================================================================
    def _makeValidationColorProfile(self, e):
        '''
        Make an ICC profile of the experiment's display from its calibrations, with the gamma
        table the experiment will load (see pglDisplayCalibrations.makeColorProfile), and save it
        in the spectral calibration's folder. Returns its path, or None (with a warning).
        '''
        calibrations = e.getDisplayCalibrations()
        spectrumDir = e._getDisplayCalibrationDir("spectrum")
        if calibrations.luminance is None or calibrations.spectrum is None or spectrumDir is None:
            pglMessages.warning(f"A display profile from pgl calibrations needs a luminance and a spectral calibration for display {calibrations.displayName}. Select both in pgl.displaySettings() and rerun.")
            return None
        gamma = calibrations.gamma if calibrations.gamma is not None else 0.0
        profile = calibrations.makeColorProfile(description=f"pgl {calibrations.displayName} {spectrumDir.name}, calibrateForGamma {gamma:g}")
        if profile is None: return None
        profileFile = Path(spectrumDir) / f"displayProfile_gamma{gamma:g}.icc"
        try:
            profileFile.write_bytes(profile)
        except OSError as error:
            pglMessages.warning(f"Could not save the display profile {profileFile}: {error}")
            return None
        return profileFile

    # ================================================================
    @staticmethod
    def _compareImageValidation(values, measuredXYZ, colorSpace, mode, conversion, spectrum, displayProfile=None):
        '''
        Expected colors of image validation patches and their difference from the measured ones.
        With colorManagement "pgl", image white is shown at the conversion's whiteLuminance above
        the display black. With "macOS", ColorSync shows image white as the display's own white
        at full luminance, so targets are adapted (Bradford) to it; with the display profile
        (pglColorSpace) ColorSync converted to, colors outside the profile's gamut are marked
        and their expected (clipped) colors given. Returns a JSON serializable dict.
        '''
        if colorSpace is None:
            # shown as raw values; compare with sRGB
            colorSpace = pglColorSpace("sRGB")
        sourceXYZ, sourceWhite = colorSpace.rgb2XYZ(values), colorSpace.toXYZ.sum(axis=1)
        displayWhiteXYZ = spectrum.rgb2XYZ(np.ones(3)) if spectrum is not None else None
        inGamut, expectedXYZ = None, None
        if mode == "pgl":
            black, whiteLuminance = np.asarray(conversion["black"], dtype=float), float(conversion["whiteLuminance"])
            linear = sourceXYZ @ np.asarray(conversion["fromXYZ"], dtype=float).T
            inGamut = np.all((linear >= -1e-3) & (linear <= 1 + 1e-3), axis=1).tolist()
            targetXYZ, whiteXYZ = black + whiteLuminance * sourceXYZ, black + whiteLuminance * sourceWhite
        elif displayWhiteXYZ is not None:
            # ColorSync (relative colorimetric) shows image white as the display's own white
            black = np.nan_to_num(np.asarray(spectrum.rgb2XYZ(np.zeros(3)), dtype=float))
            whiteXYZ = np.asarray(displayWhiteXYZ, dtype=float)
            whiteLuminance = float(whiteXYZ[1] - black[1])
            targetXYZ = black + whiteLuminance * sourceXYZ @ pglColorSpace.adaptation(sourceWhite, (whiteXYZ - black) / whiteLuminance).T
            if displayProfile is not None:
                # the linear rgb ColorSync draws for each color, from the profile (white has Y = 1)
                profileToXYZ = np.asarray(displayProfile.toXYZ, dtype=float)
                profileToXYZ = profileToXYZ / profileToXYZ.sum(axis=1)[1]
                linear = (sourceXYZ @ pglColorSpace.adaptation(sourceWhite, profileToXYZ.sum(axis=1)).T) @ np.linalg.inv(profileToXYZ).T
                # ColorSync clips them; expected is what the display shows for the clipped values
                clippedXYZ = spectrum.rgb2XYZ(np.clip(linear, 0, 1))
                shown = ~spectrum.isVisiblyClipped(spectrum.rgb2XYZ(linear), clippedXYZ, whiteXYZ=whiteXYZ)
                inGamut = shown.tolist()
                expectedXYZ = np.where(shown[:, None], targetXYZ, clippedXYZ)
        else:
            # no spectral calibration: D65 white scaled to the measured white
            black = np.zeros(3)
            iWhite = np.where(np.all(values == 1, axis=1))[0]
            whiteLuminance = float(measuredXYZ[iWhite[0], 1]) if len(iWhite) else np.nan
            targetXYZ, whiteXYZ = whiteLuminance * sourceXYZ, whiteLuminance * sourceWhite
        lab = spectrum if spectrum is not None else pglDisplaySpectralCalibrationData()
        targetLab, measuredLab = lab.XYZ2lab(targetXYZ, whiteXYZ=whiteXYZ), lab.XYZ2lab(measuredXYZ, whiteXYZ=whiteXYZ)
        return {"colorManagement": mode, "colorSpace": colorSpace.description, "whiteLuminance": whiteLuminance, "blackXYZ": black.tolist(), "whiteXYZ": np.asarray(whiteXYZ).tolist(),
                "targetXYZ": targetXYZ.tolist(), "measuredXYZ": measuredXYZ.tolist(), "inGamut": inGamut, "expectedXYZ": None if expectedXYZ is None else expectedXYZ.tolist(),
                "targetLab": targetLab.tolist(), "measuredLab": measuredLab.tolist(), "deltaE": np.linalg.norm(measuredLab - targetLab, axis=-1).tolist()}

    # ================================================================
    @staticmethod
    def _findFFmpeg():
        '''Path of an ffmpeg that runs (from the python environment, the PATH or Homebrew), or None'''
        import shutil, sys, os, subprocess
        candidates = [os.path.join(sys.prefix, "bin", "ffmpeg"), shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"]
        for path in dict.fromkeys(path for path in candidates if path and os.path.isfile(path) and os.access(path, os.X_OK)):
            # skip a broken install (e.g. missing libraries)
            try:
                if subprocess.run([path, "-version"], capture_output=True, timeout=10).returncode == 0: return path
            except (OSError, subprocess.SubprocessError):
                pass
        return None

    # ================================================================
    def _makeValidationMovies(self, values, directory, duration=3):
        '''
        Make a short movie of each value (8 bit sRGB values) in each format, tagged Rec.709
        (primaries, transfer function and YCbCr matrix, video range), with ffmpeg.

        Returns:
            dict of format name to the list of movie paths (one per value); formats that could not be made are left out
        '''
        import subprocess
        ffmpeg = self._findFFmpeg()
        if ffmpeg is None:
            pglMessages.warning("Skipping the movie validation: ffmpeg, which makes the movies, was not found. Install it (brew install ffmpeg, or conda install ffmpeg in the pgl environment) and rerun.", level=1)
            return {}
        tags = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
        formats = {"H.264": ("mp4", "rgb24", "yuv420p", ["-c:v", "libx264", "-profile:v", "high", "-crf", "10"]),
                   "ProRes 422 HQ": ("mov", "rgb48le", "yuv422p10le", ["-c:v", "prores_ks", "-profile:v", "3"])}
        movies = {}
        for name, (extension, inputFormat, pixelFormat, codec) in formats.items():
            paths = []
            for iValue, value in enumerate(values):
                color = "0x" + "".join(f"{int(round(v * 255)):02x}" for v in value)
                path = directory / f"{name.split()[0].replace('.', '')}_{iValue:02d}.{extension}"
                command = [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:s=128x128:r=30:d={duration},format={inputFormat}",
                           "-vf", f"scale=out_color_matrix=bt709:out_range=tv,format={pixelFormat},{tags}"] + codec + [str(path)]
                result = subprocess.run(command, capture_output=True, text=True)
                if result.returncode != 0:
                    pglMessages.warning(f"Skipping the {name} movie validation: ffmpeg could not make the movies ({result.stderr.strip()[:300]}).", level=1)
                    paths = None
                    break
                paths.append(path)
            if paths: movies[name] = paths
        return movies

    ################################################################
    # Bit depth validation
    ################################################################
    # ================================================================
    def validateBitDepth(self, settingsName=None, base=0.5, nSteps=16, nRepeats=16, bitDepths=("8 bit", "10 bit"), save=True, luminanceCalibration=None):
        '''
        Measure whether the display shows more than 8 bits per color. For each frame
        buffer bit depth (the colorBitDepth setting), opens the display, sets a linear
        gamma table and measures luminance for gray levels from base upward in steps of
        one 10-bit level (1/1023), nRepeats times each. With 10 bits, luminance rises in
        even steps; with 8 bits, it rises in a staircase, once every 4 steps. The 8 bit
        run is the comparison. Many displays sold as 10 bit are 8 bit with temporal
        dithering; the photometer averages over time, so those measure as finer than 8 bit.

        Each step is a small change in luminance (about 0.4% at 0.5), so it needs repeated
        measurements: if the steps are not larger than the measurement noise, increase
        nRepeats. Repeats alternate up and down through the levels so slow drift averages out.

        Results are added to the luminance calibration's bitDepthValidation and plotted
        (displayBitDepthValidation shows them again).

        Args:
            settingsName (str or pglSettings): PGL settings that open the display, by name or themselves. None (default) uses the default settings.
            base (float): first gray level (0-1)
            nSteps (int): number of 10-bit levels to step through (16 spans four 8-bit levels)
            nRepeats (int): measurements of each level
            bitDepths (list of str): colorBitDepth settings to test
            save (bool): save the results in the luminance calibration (default True)
            luminanceCalibration (str, optional): luminance calibration to save the results in,
                by directory name; defaults to the one selected for the display

        Returns:
            list of dict: the results for each bit depth, or None if the test could not run
        '''
        device = self._getLuminanceCalibrationDevice()
        if device is None:
            pglMessages.warning("No calibration device connected. Connect one with pgl.calibrationDeviceSettings() or pass a device to pglDisplayCalibration.")
            return None
        # exact 10-bit levels, so each step is one level
        values = (np.round(base * 1023) + np.arange(nSteps)) / 1023
        if values[-1] > 1 or values[0] < 0:
            pglMessages.warning(f"Gray levels from base {base} in {nSteps} steps of 1/1023 go outside 0-1. Lower base or nSteps.")
            return None

        results, luminanceData, luminanceDir = [], None, None
        validationID = datetime.now().isoformat(timespec="seconds")
        for bitDepth in bitDepths:
            # open the display with this bit depth (only for this experiment, settings are not changed)
            e = pglExperiment(self.pgl, **self._experimentSettings(settingsName))
            if e.isInitialized is False:
                pglMessages.warning(f"Could not initialize experiment with settings: {self._settingsLabel(settingsName)}")
                return None
            e.settings.colorBitDepth = bitDepth
            if luminanceCalibration: e.settings.displays[0].luminanceCalibration = [luminanceCalibration]
            e.settings.closeScreenOnEnd = True
            try:
                e.initScreen(startRecording=False)  # calibration screens are not recorded
                self._calibrationScreenOpened(e)
            except Exception as error:
                pglMessages.warning(f"Could not open {self._settingsLabel(settingsName)} with colorBitDepth {bitDepth}: {error}")
                return None
            if self.pgl.isOpen() is False:
                pglMessages.warning(f"Display {self._settingsLabel(settingsName)} did not open, cannot validate the bit depth.")
                return None
            try:
                # linear gamma table, so each drawn step goes to the display unchanged
                self.pgl.setGammaTableLinear(e.state.display.currentDisplayNum)
                luminance = self._measureBitDepthSteps(values, nRepeats, bitDepth)
                if luminanceData is None:
                    luminanceData = e.getDisplayCalibrations().luminance
                    luminanceDir = e._getDisplayCalibrationDir("luminance")
            finally:
                # also restores the original gamma table
                e.endScreen()
            if luminance is None: return None
            result = self._analyzeBitDepthSteps(values, luminance)
            result.update({"validationID": validationID, "bitDepth": bitDepth, "settingsName": e.settings.name, "device": device.description, "units": device.units()})
            results.append(result)

        # results go with the luminance calibration
        if luminanceData is not None:
            luminanceData.bitDepthValidation = list(luminanceData.bitDepthValidation) + results
            if save and luminanceDir is not None: luminanceData.save(filepath=luminanceDir)
        elif save:
            pglMessages.warning("No luminance calibration is selected for the display, so the bit depth results were not saved.", level=1)
        pglDisplayLuminanceCalibrationData.plotBitDepthValidation(results)
        return results

    # ================================================================
    def _measureBitDepthSteps(self, values, nRepeats, bitDepth):
        '''
        Measure luminance for each gray level on an open display, nRepeats times, alternating
        up and down. Returns an nRepeats x nValues array (NaN where a measurement failed), or None.
        '''
        device = self.luminanceCalibrationDevice
        luminance = np.full((nRepeats, len(values)), np.nan)
        pglMessages.printHeader(f"Measuring {len(values)} gray levels {nRepeats} times ({bitDepth})")
        with tqdm(total=nRepeats * len(values), desc=f"Validating bit depth ({bitDepth})", unit="measurements") as progress:
            for iRepeat in range(nRepeats):
                order = range(len(values)) if iRepeat % 2 == 0 else reversed(range(len(values)))
                for iValue in order:
                    # stop if the end key (escape) was pressed
                    if self._checkAbort(): return None
                    for iFlush in range(2):
                        self.pgl.clearScreen([values[iValue]] * 3)
                        self.pgl.flush()
                    for iTry in range(self.nMeasurementTries):
                        measured = device.measure()
                        if measured is not None: break
                    if measured is not None: luminance[iRepeat, iValue] = measured
                    progress.update(1)
        if np.all(np.isnan(luminance)):
            pglMessages.warning("No measurements succeeded. Check that the device is pointed at the display and working.")
            return None
        return luminance

    # ================================================================
    @staticmethod
    def _analyzeBitDepthSteps(values, luminance):
        '''
        Fit a straight line and an 8-bit staircase to the median luminance of each gray level
        and compare the size of one 10-bit step with the measurement noise. Returns a dict of
        lists and numbers (JSON serializable).
        '''
        median = np.nanmedian(luminance, axis=0)
        nValid = np.sum(np.isfinite(luminance), axis=0)
        se = np.nanstd(luminance, axis=0, ddof=1) / np.sqrt(np.maximum(nValid, 1))
        # straight line: every 10-bit level shown
        line = np.polyfit(values, median, 1)
        rmsLine = float(np.sqrt(np.mean((median - np.polyval(line, values))**2)))
        # staircase: levels rounded to 8 bits
        values8 = np.round(values * 255) / 255
        if len(np.unique(values8)) > 1:
            staircase = np.polyfit(values8, median, 1)
            rmsStaircase = float(np.sqrt(np.mean((median - np.polyval(staircase, values8))**2)))
        else:
            staircase, rmsStaircase = [0.0, float(np.mean(median))], float("nan")
        step = float(line[0] / 1023)
        stepToNoise = float(step / np.nanmedian(se))
        if stepToNoise < 1: behavesLike = "too noisy to tell"
        elif rmsLine < rmsStaircase: behavesLike = "finer than 8 bit"
        else: behavesLike = "8 bit"
        return {"values": values.tolist(), "luminance": luminance.tolist(), "median": median.tolist(), "se": se.tolist(), "line": np.asarray(line).tolist(),
                "staircase": np.asarray(staircase).tolist(), "rmsLine": rmsLine, "rmsStaircase": rmsStaircase, "step": step, "stepToNoise": stepToNoise, "behavesLike": behavesLike}

    # ================================================================
    def _calibrateLuminance(self, e, settingsName, nRepeats=4, nSteps=128, validate=False, inverseGammaTable=None, extrapolateLowLuminance=True, validationGamma=1.0, lowestMeasurableValue=None, lowestMeasurableSource=None):
        '''
        Measure the display characteristics.
        
        Args:
            settingsName (str or pglSettings): PGL settings to calibrate with, by name or themselves. None (default) uses the default settings.
            nRepeats (int): Number of times to repeat each measurement.
            nSteps (int): Number of steps in the calibration.
            validate (bool): If True, use inverseGammaTable instead of linear gamma.
            inverseGammaTable: Tuple of (R, G, B) gamma tables to apply for validation.
            extrapolateLowLuminance (bool): extrapolate below the lowest measurable value (see calibrateLuminance)
            validationGamma (float): gamma being validated, used for the progress bar title
            lowestMeasurableValue (float): gray level (0-1) to start the full calibration at, skipping
                the search for the lowest measurable level. None searches.
            lowestMeasurableSource (str): where lowestMeasurableValue came from, for the range report
        '''
        
        # initialize calibration data
        self.currentLuminanceCalibrationData = pglDisplayLuminanceCalibrationData()
        # validations only check the corrected output, so they are not extrapolated
        self.currentLuminanceCalibrationData.extrapolateLowLuminance = extrapolateLowLuminance and not validate
        self.currentLuminanceCalibrationData.deviceDescription = self.luminanceCalibrationDevice.description
        self.currentLuminanceCalibrationData.units = self.luminanceCalibrationDevice.units()
        self.calibrationIndex = 0
        self.fullCalibrationIndex = None
        self.findMinIndex = None
        
        # no progress bar at start; its title matches the step in calibrateLuminance's plan
        self.progressBar = None
        self.progressTitle = f"Validating gamma {validationGamma:g}" if validate else "Calibrating luminance"
        
        # start with trying to measure min and max, unless the lowest measurable level is known
        self._searchLuminance = {}
        self.lowestMeasurableSource = lowestMeasurableSource
        if lowestMeasurableValue is None:
            self.calibrationMode = "minmax"
        else:
            self.minCalibrationVal = float(lowestMeasurableValue)
            self.maxCalibrationVal = 1.0
            self.calibrationMode = "full"
        
        # get calibration date and time
        self.currentLuminanceCalibrationData.creationDateTime = datetime.now()

        # save settings name
        # None means the default settings: record the name of the settings the display opened with
        self.currentLuminanceCalibrationData.settingsName, self.currentLuminanceCalibrationData.settings = self._settingsRecord(settingsName, e)
        
        # save the current gamma table so we can replace it
        displayNumber = self.currentLuminanceCalibrationData.settings.displays[0].currentDisplayNum
        self.currentGammaTable = self.pgl.getGammaTable(displayNumber)
        
        # Set gamma table - either linear or inverse for validation
        if validate and inverseGammaTable is not None:
            self.pgl.setGammaTable(displayNumber, inverseGammaTable[0], inverseGammaTable[1], inverseGammaTable[2])
        else:
            self.pgl.setGammaTableLinear(displayNumber)
        
        # get the gamma table and save it
        self.currentLuminanceCalibrationData.gammaTableSize = self.pgl.getGammaTableSize(displayNumber)
        gammaTable = self.pgl.getGammaTable(displayNumber)
        self.currentLuminanceCalibrationData.gammaTable = tuple(np.array(table) for table in gammaTable)

        # set number of repeats and steps
        self.currentLuminanceCalibrationData.nRepeats = nRepeats
        self.currentLuminanceCalibrationData.nSteps = nSteps

        # get the display info
        try:
            # get display info if available
            gpu = next(iter(self.pgl.gpuInfo.values()))
            displays = gpu.get('Displays', [])
            self.currentLuminanceCalibrationData.displayInfo = displays[displayNumber]
            
            # get info from pgl
            self.currentLuminanceCalibrationData.metalInfo = self.pgl.info()
            
        except Exception as ex:
            pglMessages.warning(f"Could not get display info: {ex}")
        
        # now, tell operator to make sure everything is setup before continuing
        if validate:
            pglMessages.message("Starting validation measurement...")
            pglMessages.printHeader("Validating calibration with inverse gamma")

        # find the measurable range first (unless it is known). Failures are expected there, so
        # the device's warnings about them are suppressed until the full calibration starts
        device = self.luminanceCalibrationDevice
        if self.calibrationMode == "minmax":
            pglMessages.printHeader("Finding the measurable range")
            pglMessages.print("Measuring white (gray 1.0), then black (gray 0.0). If black is too dim to measure, a bisection search finds the")
            pglMessages.print("lowest gray level that can be measured. Failed measurements are expected here, so the device's warnings about")
            pglMessages.print("them are not shown; each result is listed below. Warnings are shown again during the full calibration.")
            device.quietErrors = True
        try:
            # set the current display (for a known range this prints the range report)
            self.setDisplay()
            # loop to set display and make measurements
            while (self.setDisplay() != -1):
                # stop if the end key (escape) was pressed
                if self._checkAbort(): break
                # make a measurement
                self.measure()
                # and display
                self.displayProgress()
        finally:
            device.quietErrors = False

        # restore the original gamma table
        self.pgl.setGammaTable(displayNumber, self.currentGammaTable[0], self.currentGammaTable[1], self.currentGammaTable[2])

        # aborted (end key): discard the unfinished calibration
        if getattr(self, "aborted", False):
            if self.progressBar is not None: self.progressBar.close()
            self.currentLuminanceCalibrationData = None
            return None
        
        # collect min and max measurements (lowest and highest steps that could be measured)
        _, measurements, _, _ = self.currentLuminanceCalibrationData.getMedianMeasurements()
        measured = measurements[np.isfinite(measurements)]
        if len(measured) == 0:
            pglMessages.warning("No luminance measurements succeeded. Check that the device is pointed at the display and working.")
        else:
            self.currentLuminanceCalibrationData.minLuminance = measured[0]
            self.currentLuminanceCalibrationData.maxLuminance = measured[-1]

        # return the calibration data
        calibrationData = self.currentLuminanceCalibrationData
        if not validate: calibrationData.warnLowLuminance()
        self.currentLuminanceCalibrationData = None
        return(calibrationData)
    
    def checkLuminanceCalibrationData(self, luminanceCalibrationData):
        '''
        Check if the calibration data is valid.
        
        Args:
            luminanceCalibrationData: The calibration data to check.
        
        Returns:
            True if valid, False otherwise.
        '''
        
        if luminanceCalibrationData is None:
            pglMessages.warning("No calibration data available. Please run calibrate() first.")
            return False
        
        # Check that calibration data is complete
        if not hasattr(luminanceCalibrationData, 'calibrationValues') or \
        not hasattr(luminanceCalibrationData, 'calibrationMeasurements'):
            pglMessages.warning("Calibration data is incomplete. Please run calibrate() first.")
            return False
        
        # Verify the calibration data matches expected size
        expectedSize = luminanceCalibrationData.nRepeats * luminanceCalibrationData.nSteps
        if len(luminanceCalibrationData.calibrationValues) != expectedSize or \
        len(luminanceCalibrationData.calibrationMeasurements) != expectedSize:
            pglMessages.warning(f"Calibration data size mismatch. Expected {expectedSize}, got {len(luminanceCalibrationData.calibrationValues)}")
            return False
        return True 

    def display(self):
        '''
        Display results of calibration and validation
        '''
        black = None
        if self.checkLuminanceCalibrationData(self.luminanceCalibrationData):
            self.luminanceCalibrationData.display()
            black = self.luminanceCalibrationData.getBlackLuminance()
        if self.checkLuminanceCalibrationData(self.luminanceValidationData):
            self.luminanceValidationData.display(gamma=1.0, black=black)
        if self.checkLuminanceCalibrationData(self.luminanceGammaValidationData):
            self.luminanceGammaValidationData.display(gamma=2.2, black=black)

    def displayProgress(self, startProgress=False):
        '''
        Display the progress of the calibration.
        '''
        if startProgress:
            self.progressBar = tqdm(total=self.currentLuminanceCalibrationData.nSteps*self.currentLuminanceCalibrationData.nRepeats, desc=self.progressTitle, unit="measurements")
        else:
            measurement = self.calibrationMeasurementGet(-1)
            measurementString = "failed" if not np.isfinite(measurement) else f"{measurement}"
            if self.calibrationMode in ("minmax", "minsearch"):
                # searching for the measurable range: list each result
                device = self.luminanceCalibrationDevice
                value = self.calibrationValueGet(-1)
                self._searchLuminance.setdefault(value, []).append(measurement)
                label = "white" if value == 1.0 else "black" if value == 0.0 else "search"
                if np.isfinite(measurement): result = f"{measurement:.4g} {device.units()}"
                else: result = "not measurable" + (f" ({device.lastError})" if device.lastError else "")
                pglMessages.print(f"  gray {value:.4f} ({label}): {result}")
            elif self.calibrationMode == "full":
                pglMessages.print(f"{measurementString:<6} ", end="")
                if self.progressBar is not None:
                    self.progressBar.update(1)
        
    def getNextCalibrationValue(self):
        '''
        Get the calibration values. This chooses which value to test
        based on what values have been measured so far. Sometimes
        calibration devices have a problem with low luminance measurements
        so will need to skip values if measurents fail
        '''
        # if we already have a calibration value that hasn't been measured
        # then return that
        if self.currentLuminanceCalibrationData.hasLastMeasurement(self.saveLocation) is False:
            return self.currentLuminanceCalibrationData.getLastValue(self.saveLocation)
        # check for minmax mode to get min and max values
        if self.calibrationMode == "minmax":
            return self.getMinMaxCalibrationValue()
        elif self.calibrationMode == "minsearch":
            # this mode is to try to find a measurable min value
            return self.getFindMinCalibrationValue()
        elif self.calibrationMode == "full":
            # this mode is to do a full calibration
            return self.getFullCalibrationValue()
        else:
            pglMessages.message("Calibration is complete.")
            return None
    
    def getMinMaxCalibrationValue(self):
        '''
        Get the min and max calibration values. This mode is to establish
        the min and max measurable values
        '''
        # first show the max value (this should always be measurable
        if self.calibrationIndex < self.currentLuminanceCalibrationData.nRepeats:
            self.calibrationValueAppend(1.0)
        # next show the min value (this may not be measurable)
        elif self.calibrationIndex < 2*self.currentLuminanceCalibrationData.nRepeats:
            self.calibrationValueAppend(0.0)
        # Check if we have valid min and max values
        else:
            # get the measured min and max
            self.maxCalibrationVal = self.calibrationValueGet(0)
            # see how many measurement failures we had for min
            minMeasurements = np.asarray(self.calibrationMeasurementGet(self.currentLuminanceCalibrationData.nRepeats, 2*self.currentLuminanceCalibrationData.nRepeats), dtype=float)
            nMeasurementFailures = int(np.sum(~np.isfinite(minMeasurements)))
            if nMeasurementFailures == 0:
                # get the min value
                self.minCalibrationVal = self.calibrationValueGet(-1)
                # and set our mode to full calibration
                self.calibrationMode = "full"
                return self.getFullCalibrationValue()
            else:
                # this calibration mode is to try to find the min value
                self.calibrationMode = "minsearch"
                pglMessages.print(f"Black is too dim to measure: searching for the lowest measurable gray level (to within {self.epsilon:g})")
                return self.getFindMinCalibrationValue()
                
        # return the value that was set
        return self.calibrationValueGet(-1)

    def getFindMinCalibrationValue(self):
        '''
        Returns values that do a bisection search to find the minimum
        measurable value
        '''
        
        # if we have no measurements yet, start at 0.5
        if self.findMinIndex is None:
            # remember where we started the min search
            self.findMinIndex = self.calibrationIndex
            # set the interval to search between
            self.findMinUnmeasurableVal = 0.0
            self.findMinMeasurableVal = self.maxCalibrationVal
        else:
            # see if the last measurement was valid
            if np.isfinite(self.calibrationMeasurementGet(-1)):
                if self.calibrationValueGet(-1) < self.findMinMeasurableVal:
                    self.findMinMeasurableVal = self.calibrationValueGet(-1)
            else:
                # Unmeasurable, so replace unmeasurable value
                if self.calibrationValueGet(-1) > self.findMinUnmeasurableVal:
                    self.findMinUnmeasurableVal = self.calibrationValueGet(-1)
            # if we are within epsilon of the unmeasurable value, then accept
            if (self.findMinMeasurableVal-self.findMinUnmeasurableVal) < self.epsilon:
                self.minCalibrationVal = self.findMinMeasurableVal
                self.calibrationMode = "full"
                return self.getFullCalibrationValue()
        # Check the halfway point between the current unmesurable and measurable
        newVal = self.findMinUnmeasurableVal + (self.findMinMeasurableVal - self.findMinUnmeasurableVal) / 2.0
        self.calibrationValueAppend(newVal)
        
        return self.calibrationValueGet(-1)
    
    def _printMeasurableRange(self):
        '''
        Print the range of gray levels (and their luminance) found by the search,
        which the full calibration measures between
        '''
        units = self.luminanceCalibrationDevice.units()
        searchLuminance = getattr(self, "_searchLuminance", {})
        def describe(value):
            measured = [m for m in searchLuminance.get(value, []) if np.isfinite(m)]
            return f"gray {value:.4f} = {np.median(measured):.4g} {units}" if measured else f"gray {value:.4f}"
        pglMessages.printHeader(f"Measurable range: gray {self.minCalibrationVal:.4f} to {self.maxCalibrationVal:.4f}")
        lowest = describe(self.minCalibrationVal)
        source = getattr(self, "lowestMeasurableSource", None)
        if source: lowest += f" ({source})"
        elif self.minCalibrationVal > 0:
            lowest += " (black is too dim to measure" + ("; the calibration extrapolates below this)" if self.currentLuminanceCalibrationData.extrapolateLowLuminance else ")")
        pglMessages.print(f"Lowest:  {lowest}")
        pglMessages.print(f"Highest: {describe(self.maxCalibrationVal)}")
        nSteps, nRepeats = self.currentLuminanceCalibrationData.nSteps, self.currentLuminanceCalibrationData.nRepeats
        pglMessages.print(f"Measuring {nSteps} gray levels x {nRepeats} repeat{'s' if nRepeats != 1 else ''} in this range. Device warnings are shown again.")
        pglMessages.printHeader()

    def getFullCalibrationValue(self):
        '''
        Get the next calibration value for a full calibration
        '''

        # starting fullcalibration
        if self.fullCalibrationIndex is None:
            self.fullCalibrationIndex = self.calibrationIndex
            # report the range that the full calibration covers, and warn about failures again
            self.luminanceCalibrationDevice.quietErrors = False
            self._printMeasurableRange()
            self.displayProgress(startProgress=True)

        if ((self.calibrationIndex-self.fullCalibrationIndex) % self.currentLuminanceCalibrationData.nRepeats) == 0:
            # set the next value to measure
            self.currentStep = (self.calibrationIndex-self.fullCalibrationIndex) // self.currentLuminanceCalibrationData.nRepeats
            if self.currentStep == self.currentLuminanceCalibrationData.nSteps:
                pglMessages.print(f"")
                pglMessages.printHeader("Full calibration complete.")
                self.calibrationMode = "done"
                return -1
            value = self.minCalibrationVal + (self.maxCalibrationVal - self.minCalibrationVal) * (self.currentStep / (self.currentLuminanceCalibrationData.nSteps - 1))
            pglMessages.print(f"\n(pglCalibration) Measuring step {self.currentStep+1:>3d}/{self.currentLuminanceCalibrationData.nSteps}: {value:.4f} = ", end="")
            self.calibrationValueAppend(value)
        else:
            # repeat last value
            self.calibrationValueAppend(self.calibrationValueGet(-1))

        return self.calibrationValueGet(-1)

    def calibrationValueAppend(self, value):
        '''
        Append a calibration value to calibrationData
        '''
        self.currentLuminanceCalibrationData.appendValue(value, self.saveLocation)
    
    def calibrationValueGet(self, startIndex, endIndex=None):
        '''
        Get calibration value(s) from calibrationData
        '''
        if endIndex is None:
            return self.currentLuminanceCalibrationData.getValues(startIndex, None, self.saveLocation)
        else:
            return self.currentLuminanceCalibrationData.getValues(startIndex, endIndex, self.saveLocation)
    
    def calibrationMeasurementAppend(self, measurement):
        '''
        Append a calibration measurement to calibrationData
        '''
        self.currentLuminanceCalibrationData.appendMeasurement(measurement, self.saveLocation)
    
    def calibrationMeasurementGet(self, startIndex, endIndex=None):
        '''
        Get calibration measurement(s) from calibrationData
        '''
        if endIndex is None:
            return self.currentLuminanceCalibrationData.getMeasurements(startIndex, None, self.saveLocation)
        else:
            return self.currentLuminanceCalibrationData.getMeasurements(startIndex, endIndex, self.saveLocation)
    
    def setDisplay(self):
        '''
        Set the display to the calibration value
        '''
        # get the next calibration value
        value = self.getNextCalibrationValue()
        if value == -1: return -1
        
        # set the display to that value
        self.pgl.clearScreen(value)
        self.pgl.flush()
        self.pgl.clearScreen(value)
        self.pgl.flush()
        return value
    
    def measure(self): 
        '''
        Measure the display using the calibration device
        '''
        if self.luminanceCalibrationDevice is None:
            pglMessages.warning("No calibration device specified.")
            return None

        # make measurement, keeping chromaticity as well as luminance. Devices can fail
        # at low luminance, so try a few times before recording the measurement as failed (NaN)
        for iTry in range(self.nMeasurementTries):
            luminance, x, y = self.luminanceCalibrationDevice.measureColor()
            if luminance is not None: break
        self.currentLuminanceCalibrationData.appendChromaticity(x, y, self.saveLocation)
        self.calibrationMeasurementAppend(np.nan if luminance is None else luminance)
        
        # increment index
        self.calibrationIndex += 1
        return self.calibrationMeasurementGet(-1)

    def saveLuminanceCalibration(self):
        '''
        Save calibration data to a file.
        
        Args:
            filename (str, optional): The filename to save the calibration data to.
            If None, a default filename based on the current date will be used.
        '''
        # check calibration data
        if not self.checkLuminanceCalibrationData(self.luminanceCalibrationData):
            pglMessages.warning("Calibration data is not valid. Cannot save.")
            return None
        
        # save calibration and validations into the same new directory
        filepath = pglSettingsManager.getDisplayLuminanceCalibrationDir(displaySettings=self.luminanceCalibrationData.settings.displays[0], newCalibration=True)
        if filepath is None: return None
        self.luminanceCalibrationData.save(filepath=filepath)
        if self.checkLuminanceCalibrationData(getattr(self, "luminanceValidationData", None)):
            self.luminanceValidationData.save(filename="validation", filepath=filepath)
        if self.checkLuminanceCalibrationData(getattr(self, "luminanceGammaValidationData", None)):
            self.luminanceGammaValidationData.save(filename="gammaValidation", filepath=filepath)
        # the display uses its latest luminance calibration: this one
        pglSettingsManager.setCalibrationToLatest(self.luminanceCalibrationData.settings.displays[0], "luminance")
        return filepath
        
    @staticmethod
    def chooseCalibrationFilepath(displayName, calibrationType=None, date=None):
        '''
        List the available calibration directories for a display and let the
        user choose one. Returns the chosen directory Path, or None.

        Args:
            displayName: the display name whose calibrations to list
            date: optional filter (str "YYYYMMDD", datetime, or date)
        '''
        
        filepath = pglDisplayCalibration.getCalibrationFilepath(displayName, makePath=False, calibrationType=calibrationType)
        if filepath is None:
            pglMessages.warning(f"Could not get filepath for calibrations")
            return
        
        # get all directories
        dirList = [d for d in filepath.iterdir() if d.is_dir()]
        
        # filter by date if requested
        if date is not None:
            if isinstance(date, str):
                dateStr = date
            elif isinstance(date, datetime):
                dateStr = date.strftime("%Y%m%d")
            elif isinstance(date, Date):
                dateStr = date.strftime("%Y%m%d")
            else:
                raise TypeError("date must be a string, datetime.date, datetime.datetime, or None")
            dirList = [d for d in dirList if d.name.startswith(dateStr)]

        # sort the directory list
        dirList = sorted(dirList, key=lambda d: d.name)

        # nothing to show
        if len(dirList) == 0:
            pglMessages.warning(f"No calibration directories found in: {filepath}")
            return None

        # print header
        pglMessages.message(f"Calibration directory: {filepath}")

        # print each directory
        for i, d in enumerate(dirList, start=1):
            try:
                # try to parse the typical timestamp name
                dt = datetime.strptime(d.name, "%Y%m%d_%H%M%S")
                printName = dt.strftime("%A %B %-d, %Y %-I:%M%p")

                # try to read a calibration file for extra info
                calibrationFilename = d / "calibration.json"
                if calibrationFilename.exists():
                    try:
                        calibrationData = pglSerialize.load(calibrationFilename)
                        # add some useful summary info
                        printName += f" | nSteps: {calibrationData.nSteps}"
                        printName += f" | nRepeats: {calibrationData.nRepeats}"
                        printName += f" | maxLum: {calibrationData.maxLuminance:.2f}"
                    except:
                        pass

                # add the raw folder name
                printName = f"{printName} ({d.name})"
            except:
                # not a typical name, just show it
                printName = d.name

            pglMessages.print(f"{i}. {printName}", flush=True)

        # ask the user to choose
        pglMessages.print("\nSelect a directory number: ", flush=True)
        choice = int(input())
        if choice < 1 or choice > len(dirList):
            pglMessages.warning(f"Invalid choice: {choice}",level=1)
            return None

        # return the chosen directory
        chosenDir = dirList[choice - 1]
        return chosenDir
    
    @staticmethod
    def getCalibrationFilepath(displayName, makePath=False, calibrationType="luminance"):
        '''
        Get default calibration filepath for a display (~/.pgl/displays/<display>/<calibrationType>)
        
        Args:
            displayName: the name of the display to get the filepath for
            makePath: Set to true when saving and it will append the data (and time if necessary)
                and will make the path if it does not exist
        '''
        from pgl import pgl
        
        # calibrations are saved with the display settings (see pglSettingsManager.getDisplayDir)
        settingsPath = pglSettingsManager.getDisplayDir()
        settingsPath = settingsPath / pglStorage.makeValidFilename(displayName)
        settingsPath = settingsPath / calibrationType
        
        # Check if directory exists, if so add time
        if makePath:
            # add the data
            dateStem = datetime.now().strftime("%Y%m%d")
            filepath = settingsPath / dateStem
            if filepath.exists():
                dateStem = datetime.now().strftime("%Y%m%d_%H%M%S")
                filepath = settingsPath / dateStem
        else:
            filepath = settingsPath

        # Create the directory
        if makePath:
            filepath.mkdir(parents=True, exist_ok=True)
        else:
            # check that the path exists
            if not filepath.exists() or not filepath.is_dir():
                pglMessages.warning(f"Could not find calibration directory: {filepath}")
                return None
        
        return(filepath)

# Calibration settings, subclass of pglSettings to inherit load/save functionality
class pglDisplayTemporalCalibrationData(pglTraitSettings):
    
    settingsName = Unicode("Default", help="Settings name used to open display")
    settings = Instance(pglSettings, allow_none=True, help="Settings used during calibration") 
    displaySettings = Instance(pglDisplaySettings, allow_none=True, help="Display settings used during calibration")
    displayInfo = Dict(allow_none=True, default_value=None, help="Display information at time of calibration")
    metalInfo = Dict(allow_none=True, default_value=None, help="PGL info including display info such as UUID, serial number, and other information at time of calibration")   
    creationDateTime = Instance(datetime, default_value=datetime.now(), help="Date and time of calibration creation")
    digitalIOdeviceDescription = Unicode("Unknown", help="Desciption of digitalIO measurement device")
    analogInputDescription = Unicode("Unknown", help="Desciption of analog input measurement device")
    analogTraceData = Instance(pglAnalogTraceData, allow_none=True, default_value=None, help="analong measurement from photodiode")
    analogScanRate = Float(1000.0, help="Actual device-returned analog scan rate (Hz).")
    syncChannel = Int(1, help="Channel with sync pulse on it")     
    syncChannelThreshold = Float(0.2, help="Threshold for considering sync to be active")
    stimulusDurationFrames = List(Int, help="Frames used for each part of stimulus: first number is pre-stimulus black, second number is the actual stimulus duration, third number is post-stimulus black, fourth number is inter-trial interval ")    
    numRepeats = Int(help="Number of repeats of stimulus")
    frameRate = Float(help="Frame rate of display")
    flushTimes = Instance(np.ndarray, allow_none=True, default_value=None, help="Matrix of repeats x frames which reports the flush times")
    onsetDelay = Float(allow_none=True, default_value=None, help="delay to frame onset, computed from calibration data")
    
    # ================================================================
    def getDisplayDelay(self):
        """Display delay in seconds: the median time from a frame's presentation to the display changing.

        This is the median photodiode onset after each white frame's measured
        presentation time (onset at 50% of the light change). Trial and segment
        times in the behavior table are frame presentation times, without it; add it
        to them for when the display changed. Experiments record it with their
        drawing recording, and reconstruction adds it to time reconstructed frames.
        Returns None for a legacy (sync-relative) calibration or one without valid
        repeats.
        """
        if self.analysisMethod != "photodiodeThresholdRelativeToDrawablePresented": return None
        delays = [row["onsetDelaySeconds"] for row in (self.onsetResults or []) if row.get("status") == "valid"]
        delays = [value for value in delays if value is not None and np.isfinite(value)]
        return float(np.median(delays)) if delays else None

    ################################################################
    # Temporal validation (see pglDisplayCalibration.validateTemporal)
    ################################################################
    # sequential blue ramp, light to dark, for contrast levels (ordered, so one hue)
    _contrastColors = ("#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")

    # ================================================================
    @staticmethod
    def _sampleClock(trace, clockEvents, mappingId):
        """Computer-clock time of a trace's first sample and the spacing of its samples, through a clock mapping."""
        from copy import copy, deepcopy
        view = copy(trace)
        view.timing = deepcopy(trace.timing)
        records = {}
        for event in list(view.timing.get("clockEvents", [])) + list(clockEvents):
            records.setdefault(getattr(event, "eventId", None), deepcopy(event))
        view.timing["clockEvents"] = list(records.values())
        origin = view.getSampleTiming(0, mappingId)
        return float(origin["timestamp"]), float(origin["sampleSpacingSeconds"])

    # ================================================================
    @staticmethod
    def _photodiodeValues(trace, channel=0):
        """Valid photodiode samples of a trace in volts, with missing samples as NaN."""
        samples = np.asarray(trace.data)
        if samples.ndim == 1: samples = samples.reshape(-1, 1)
        count = min(len(samples), int((trace.timing or {}).get("validSampleCount", len(samples))))
        values = samples[:count, channel].astype(float, copy=True)
        values[(values == -9999) | ~np.isfinite(values)] = np.nan
        return values

    # ================================================================
    @staticmethod
    def _analyzeTemporalValidation(segments, hostTimes, values, segmentLength, minimumAmplitude=0.01):
        """Find when the light changed for each segment, and compare it with the expected onset.

        Each segment has its segmentTime (the presentation of its first frame, from the
        behavior table) and its expectedOnsetTime (segmentTime plus the display delay).
        A white segment's onset, or a black segment's offset, is where the photodiode
        crosses 50% of the way from the level before the expected onset (the last 40% of
        the previous segment) to the level after it (the second half of this segment),
        interpolated between samples. errorSeconds is that time minus the expected onset,
        and delaySeconds is that time minus the segment time.
        """
        results = []
        for segment in segments:
            row = dict(segment, status="valid", transitionTime=None, errorSeconds=None, delaySeconds=None, levelBefore=None, levelAfter=None)
            results.append(row)
            expected = segment.get("expectedOnsetTime")
            if expected is None or not np.isfinite(expected):
                row["status"] = "noSegmentTime"
                continue
            before = values[(hostTimes >= expected - 0.4 * segmentLength) & (hostTimes < expected)]
            after = values[(hostTimes >= expected + 0.5 * segmentLength) & (hostTimes < expected + 0.95 * segmentLength)]
            if np.sum(np.isfinite(before)) < 2 or np.sum(np.isfinite(after)) < 2:
                row["status"] = "outsideRecording"
                continue
            levelBefore, levelAfter = float(np.nanmedian(before)), float(np.nanmedian(after))
            row.update(levelBefore=levelBefore, levelAfter=levelAfter)
            amplitude = levelAfter - levelBefore
            if abs(amplitude) < minimumAmplitude:
                row["status"] = "noLightChange"
                continue

            # first crossing of the halfway level, in the direction of the change, within half a segment of the expected onset
            threshold = levelBefore + amplitude / 2
            window = np.flatnonzero((hostTimes >= expected - 0.5 * segmentLength) & (hostTimes < expected + 0.5 * segmentLength))
            signed = (values[window] - threshold) * np.sign(amplitude)
            crossings = np.flatnonzero((signed[:-1] < 0) & (signed[1:] >= 0))
            if not len(crossings):
                row["status"] = "noCrossing"
                continue
            left = window[crossings[0]]
            fraction = (threshold - values[left]) / (values[left + 1] - values[left])
            transition = float(hostTimes[left] + fraction * (hostTimes[left + 1] - hostTimes[left]))
            row.update(transitionTime=transition, errorSeconds=transition - expected, delaySeconds=transition - segment["segmentTime"])
        return results

    # ================================================================
    @staticmethod
    def _summarizeTemporalValidation(segments):
        """For each contrast, onsets (white) and offsets (black): median delay after the segment time, and median and SD of the error from the expected onset."""
        summary = []
        for contrast in sorted({row["contrast"] for row in segments}):
            for white in (True, False):
                rows = [row for row in segments if row["contrast"] == contrast and row["white"] == white and row["status"] == "valid"]
                errors = np.array([row["errorSeconds"] for row in rows], dtype=float)
                delays = np.array([row["delaySeconds"] for row in rows], dtype=float)
                summary.append({
                    "contrast": contrast,
                    "transition": "onset" if white else "offset",
                    "n": int(len(errors)),
                    "medianDelaySeconds": float(np.median(delays)) if len(delays) else None,
                    "medianErrorSeconds": float(np.median(errors)) if len(errors) else None,
                    "sdErrorSeconds": float(np.std(errors, ddof=1)) if len(errors) > 1 else None,
                })
        return summary

    # ================================================================
    @staticmethod
    def printTemporalValidation(record):
        """Print a temporal validation's results by contrast."""
        from collections import Counter
        from .pglPresentationLog import pglPresentationLog
        pglMessages.printHeader("Display temporal validation")
        print(f"Validation {record['validationID']} of temporal calibration {record['temporalCalibration']} (display delay {record['displayDelaySeconds'] * 1000:.3f} ms)")
        print(pglDisplayTemporalCalibrationData._luminanceCalibrationLine(record))
        counts = record.get("measuredPresentations") or {}
        print(f"Segment starts with measured presentation times: {counts.get('measured', 0)} (frame not shown, so the next shown frame's time: {counts.get('nextShownFrame', 0)}; predicted time only: {counts.get('notShown', 0) + counts.get('predicted', 0)}; no time: {counts.get('noTime', 0)})")
        if record.get("presentationTiming"): print(f"Presentation timing: {pglPresentationLog.describeTiming(record['presentationTiming'])}")
        print(f"Reconstructed frames: {record.get('reconstructedFrames', 0)}")
        print("Photodiode change (50% of the light change): delay after the segment time, and error from the expected onset (segment time + display delay):")
        print(f"  {'contrast':>8} | {'onset delay':>11} {'error':>9} {'SD':>8} {'n':>3} | {'offset delay':>12} {'error':>9} {'SD':>8} {'n':>3}")
        byContrast = {}
        for row in record["summary"]: byContrast.setdefault(row["contrast"], {})[row["transition"]] = row
        def ms(value, width, sign=True): return f"{'—':>{width}}" if value is None else f"{value * 1000:{'+' if sign else ''}{width - 3}.2f} ms"
        def text(row, width): return f"{ms(row['medianDelaySeconds'], width)} {ms(row['medianErrorSeconds'], 9)} {ms(row['sdErrorSeconds'], 8, False)} {row['n']:>3}"
        for contrast, rows in byContrast.items():
            print(f"  {contrast:>8.2f} | {text(rows['onset'], 11)} | {text(rows['offset'], 12)}")
        excluded = Counter(row["status"] for row in record["segments"] if row["status"] != "valid")
        for reason, count in sorted(excluded.items()): print(f"Excluded: {reason} (n={count})")
        print(f"Analog sample spacing: {record['sampleSpacingSeconds'] * 1e6:.1f} µs")

    # ================================================================
    @classmethod
    def plotTemporalValidation(cls, record, hostTimes, values, frameTimes, centerValues, fig=None):
        """Plot a temporal validation: photodiode and reconstructed stimulus against the segment times.

        Thin dashed lines are segment times (the presentation of each segment's first
        frame, from the behavior table); solid lines are the expected stimulus onsets
        (segment time plus the display delay). Rows: (1) the photodiode recording;
        (2) the center pixel of the reconstructed stimulus, each frame at its expected
        display time, each trial in its contrast's color; (3) photodiode traces aligned
        to the white segments' times, in the same colors. Lines are labeled directly,
        without legends, and the traces are drawn on top of them. The onset and offset
        errors are in the printed report (printTemporalValidation).
        """
        segments = record["segments"]
        segmentLength = record["segmentLength"]
        delay = record["displayDelaySeconds"]
        times = np.array([np.nan if row["segmentTime"] is None else row["segmentTime"] for row in segments], dtype=float)
        if not np.any(np.isfinite(times)):
            pglMessages.warning("The temporal validation has no segment times to plot.", level=1)
            return None
        origin = float(np.nanmin(times))
        contrasts = sorted({row["contrast"] for row in segments})
        positions = np.round(np.linspace(0, len(cls._contrastColors) - 1, len(contrasts))).astype(int) if len(contrasts) > 1 else [len(cls._contrastColors) // 2]
        colors = {contrast: cls._contrastColors[position] for contrast, position in zip(contrasts, positions)}
        traceColor = "#257de0"
        segmentLine = {"color": "black", "linewidth": 0.5, "linestyle": (0, (4, 3)), "alpha": 0.6, "zorder": 0}
        onsetLine = {"color": "black", "linewidth": 0.8, "alpha": 0.5, "zorder": 0}

        # traces above the segment and onset lines (zorder 0) and the grid
        traceOnTop = {"zorder": 3}

        if fig is None: fig = plt.figure(figsize=(12, 12))
        else: fig.clear()
        grid = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.2])
        axes = [fig.add_subplot(grid[0])]
        axes.append(fig.add_subplot(grid[1], sharex=axes[0]))
        axes.append(fig.add_subplot(grid[2]))

        # (1) and (2): the whole run, with each segment time and expected onset
        for axis in axes[:2]:
            for segmentTime in times[np.isfinite(times)] - origin:
                axis.axvline(segmentTime, **segmentLine)
                axis.axvline(segmentTime + delay, **onsetLine)
        axes[0].plot(hostTimes - origin, values, color=traceColor, linewidth=0.8, **traceOnTop)
        axes[0].set(title=f"Photodiode recording ({record['photodiodeChannel']})", ylabel="Photodiode signal (V)")
        axes[0].set_xlim(-0.25, np.nanmax(times) - origin + segmentLength + 0.25)
        if len(frameTimes):
            # each trial in its contrast's color, from its first expected onset to the next trial's
            usable = np.isfinite(frameTimes)
            frameX, frameY = frameTimes[usable] - origin, centerValues[usable]
            trialStarts = {}
            for row in segments:
                if row["segmentTime"] is not None: trialStarts[row["trial"]] = min(trialStarts.get(row["trial"], np.inf), row["segmentTime"] - origin + delay)
            trialOrder = sorted(trialStarts, key=trialStarts.get)
            trialContrast = {row["trial"]: row["contrast"] for row in segments}
            bounds = [-np.inf] + [trialStarts[trial] for trial in trialOrder] + [np.inf]
            pieceColors = ["#8c8c8c"] + [colors[trialContrast[trial]] for trial in trialOrder]
            for start, end, color in zip(bounds[:-1], bounds[1:], pieceColors):
                inPiece = (frameX >= start) & (frameX < end)
                if not np.any(inPiece): continue
                pieceX, pieceY = frameX[inPiece], frameY[inPiece]
                # hold the last frame until the next piece begins, so the trace has no gaps
                after = np.flatnonzero(frameX >= end)
                if len(after): pieceX, pieceY = np.append(pieceX, frameX[after[0]]), np.append(pieceY, pieceY[-1])
                axes[1].step(pieceX, pieceY, where="post", color=color, linewidth=1.6, **traceOnTop)
        else:
            axes[1].text(0.5, 0.5, "No reconstructed stimulus", transform=axes[1].transAxes, ha="center", va="center")
        axes[1].set(title="Stimulus reconstruction", xlabel="Time from the first segment (s)", ylabel="Display luminance\n(normalized 0-1)")

        # (3): photodiode around each white segment's time, by contrast
        grid = np.arange(-0.02, segmentLength + 0.04, 0.0002)
        for contrast in contrasts:
            traces = []
            for row in segments:
                if not row["white"] or row["contrast"] != contrast or row["segmentTime"] is None: continue
                window = (hostTimes >= row["segmentTime"] + grid[0] - 0.001) & (hostTimes <= row["segmentTime"] + grid[-1] + 0.001)
                if np.sum(window) < 2: continue
                aligned = np.interp(grid, hostTimes[window] - row["segmentTime"], values[window], left=np.nan, right=np.nan)
                traces.append(aligned)
                axes[2].plot(grid * 1000, aligned, color=colors[contrast], linewidth=0.6, alpha=0.35, **traceOnTop)
            if traces:
                axes[2].plot(grid * 1000, np.nanmean(traces, axis=0), color=colors[contrast], linewidth=2, **traceOnTop)
        # the white segment's start and end (the next segment's start, the median measured
        # length of the white segments), each with its expected onset on the display
        lengths = [following["segmentTime"] - row["segmentTime"] for row, following in zip(segments[:-1], segments[1:])
                   if row["white"] and row["segmentTime"] is not None and following["segmentTime"] is not None and following["trial"] == row["trial"]]
        boundaries = [(0.0, "segment"), (float(np.median(lengths)) if lengths else segmentLength, "next segment")]
        lineLabels = axes[2].get_xaxis_transform()
        # a light background keeps the labels readable where they cross a trace
        labelBox = {"boxstyle": "square,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.8}
        for boundary, label in boundaries:
            axes[2].axvline(boundary * 1000, **{**segmentLine, "alpha": 1, "linewidth": 0.8})
            axes[2].axvline((boundary + delay) * 1000, **{**onsetLine, "alpha": 1, "linewidth": 1})
            # vertical labels at mid height: the segment's left of its line, "expected" right of its line
            axes[2].text(boundary * 1000 - 0.6, 0.5, label, transform=lineLabels, rotation=90, ha="right", va="center", fontsize=9, bbox=labelBox, zorder=4)
            axes[2].text((boundary + delay) * 1000 + 0.6, 0.5, "expected", transform=lineLabels, rotation=90, ha="left", va="center", fontsize=9, bbox=labelBox, zorder=4)
        axes[2].set(title="Photodiode aligned to the white segments' times", xlabel="Time from the segment time (ms)", ylabel="Photodiode signal (V)")

        for axis in axes:
            axis.grid(True, alpha=0.3)
            axis.set_axisbelow(True)
        title = fig.suptitle(f"{record.get('plotTitle') or 'Display temporal validation'} {record['validationID']}\n{cls._luminanceCalibrationLine(record)}\n{record.get('plotSubtitle') or 'Segment times against the photodiode'}\nDisplay delay: {delay * 1000:.3f} ms", fontsize=13, y=0.995)
        # tight_layout leaves room for the figure title (all three lines), whatever the figure's size
        fig.tight_layout()
        return fig

    # ================================================================
    @staticmethod
    def _sinusoidTrialSignals(record, trial, hostTimes, values, frameTimes, centerValues):
        """A sinusoid validation trial's photodiode and expected stimulus over its expected window.

        The window starts at the trial time plus the display delay and lasts segmentLength,
        sampled at the photodiode's sample spacing. The expected stimulus holds each
        reconstructed frame's center value from its display time (presentation + display
        delay); without a reconstruction it is the ideal sinusoid. Returns (times from the
        window start, photodiode, expected, basis), or None when the window is not recorded.
        """
        if trial.get("trialTime") is None: return None
        spacing, length, delay = record["sampleSpacingSeconds"], record["segmentLength"], record["displayDelaySeconds"]
        count = int(round(length / spacing))
        relative = np.arange(count) * spacing
        times = trial["trialTime"] + delay + relative
        if not len(hostTimes) or times[0] < hostTimes[0] or times[-1] > hostTimes[-1]: return None
        photodiode = np.interp(times, hostTimes, values)
        if not np.all(np.isfinite(photodiode)): return None
        usable = np.isfinite(frameTimes)
        if np.any(usable):
            order = np.argsort(frameTimes[usable])
            shownTimes, shownValues = frameTimes[usable][order], centerValues[usable][order]
            index = np.searchsorted(shownTimes, times, side="right") - 1
            if index[0] >= 0: return relative, photodiode, shownValues[index], "reconstruction"
        return relative, photodiode, 0.5 + 0.5 * record.get("contrast", 1.0) * np.sin(2 * np.pi * trial["frequency"] * relative), "idealSinusoid"

    # ================================================================
    @classmethod
    def _analyzeSinusoidValidation(cls, record, trials, hostTimes, values, frameTimes, centerValues):
        """Phase of each sinusoid validation trial's modulation, from Fourier transforms.

        The photodiode measures luminance, while the expected stimulus is in gray levels, so
        the expected stimulus is first mapped to photodiode volts by a cubic fit of the
        photodiode against gray level over all trials (the display's luminance curve, which
        would otherwise move the phase of a modulation that a held frame made lopsided).
        At the trial's frequency: phaseShiftSeconds is the photodiode's lag behind the expected
        stimulus (positive: later; 0 expected), expectedIdealShiftSeconds the expected stimulus's
        lag behind an ideal sinusoid starting at the window start (about half a frame, as each
        frame holds its value, plus any held frames), and amplitudeVolts the photodiode's
        amplitude there.
        """
        def wrap(angle): return (angle + np.pi) % (2 * np.pi) - np.pi
        signals = [cls._sinusoidTrialSignals(record, trial, hostTimes, values, frameTimes, centerValues) for trial in trials]
        recorded = [signal for signal in signals if signal is not None]
        # the display's luminance curve: photodiode volts against expected gray level
        coefficients = None
        if recorded:
            gray, volts = np.concatenate([signal[2] for signal in recorded]), np.concatenate([signal[1] for signal in recorded])
            if np.ptp(gray) > 0: coefficients = [float(value) for value in np.polyfit(gray, volts, 3 if len(np.unique(gray)) > 3 else 1)]
        record["expectedToPhotodiodeCoefficients"] = coefficients
        results, bases = [], set()
        for trial, signal in zip(trials, signals):
            result = dict(trial)
            if signal is None:
                result["status"] = "notRecorded"
                results.append(result)
                continue
            relative, photodiode, expected, basis = signal
            bases.add(basis)
            spacing, frequency = record["sampleSpacingSeconds"], trial["frequency"]
            frequencies = np.fft.rfftfreq(len(relative), spacing)
            expectedVolts = np.polyval(coefficients, expected) if coefficients is not None else expected
            photodiodeSpectrum = np.fft.rfft(photodiode - np.mean(photodiode))
            expectedSpectrum = np.fft.rfft(expectedVolts - np.mean(expectedVolts))
            graySpectrum = np.fft.rfft(expected - np.mean(expected))
            bin = int(np.argmin(np.abs(frequencies - frequency)))
            # an ideal sine starting at the window start has phase -pi/2
            perRadian = 1.0 / (2 * np.pi * frequency)
            result.update({
                "status": "valid",
                "frequencyBinHz": float(frequencies[bin]),
                "phaseShiftSeconds": float(-wrap(np.angle(photodiodeSpectrum[bin]) - np.angle(expectedSpectrum[bin])) * perRadian),
                "expectedIdealShiftSeconds": float(-wrap(np.angle(graySpectrum[bin]) + np.pi / 2) * perRadian),
                "amplitudeVolts": float(2 * np.abs(photodiodeSpectrum[bin]) / len(relative)),
                "peakFrequencyHz": float(frequencies[1 + int(np.argmax(np.abs(photodiodeSpectrum[1:])))]),
            })
            results.append(result)
        summary = []
        for frequency in sorted({trial["frequency"] for trial in trials}):
            rows = [row for row in results if row["frequency"] == frequency and row["status"] == "valid"]
            shifts = np.array([row["phaseShiftSeconds"] for row in rows])
            summary.append({
                "frequency": frequency, "n": len(rows),
                "phaseShiftMeanSeconds": float(np.mean(shifts)) if len(rows) else None,
                "phaseShiftSDSeconds": float(np.std(shifts, ddof=1)) if len(rows) > 1 else None,
                "expectedIdealShiftMeanSeconds": float(np.mean([row["expectedIdealShiftSeconds"] for row in rows])) if rows else None,
                "amplitudeMeanVolts": float(np.mean([row["amplitudeVolts"] for row in rows])) if rows else None,
            })
        basis = "reconstruction" if bases == {"reconstruction"} else ("idealSinusoid" if bases == {"idealSinusoid"} else "mixed")
        return {"trials": results, "summary": summary, "expectedBasis": basis}

    # ================================================================
    @staticmethod
    def printTemporalSinusoidValidation(record):
        """Print a sinusoid temporal validation's settings, timing and phase shifts."""
        from .pglPresentationLog import pglPresentationLog
        pglMessages.printHeader("Display sinusoid temporal validation")
        print(f"Validation {record['validationID']} of temporal calibration {record['temporalCalibration']} (display delay {record['displayDelaySeconds'] * 1000:.3f} ms)")
        print(pglDisplayTemporalCalibrationData._luminanceCalibrationLine(record))
        print(f"{len(record['frequencies'])} frequencies x {record['nRepeats']} repeats of {record['segmentLength']:g} s, contrast {record['contrast']:g} around mid gray")
        if record.get("presentationTiming"): print(f"Presentation timing: {pglPresentationLog.describeTiming(record['presentationTiming'])}")
        print(f"Reconstructed frames: {record.get('reconstructedFrames', 0)}")
        basis = "the reconstructed stimulus" if record.get("expectedBasis") == "reconstruction" else "an ideal sinusoid (no reconstruction)"
        print(f"Phase shift at each frequency: photodiode lag behind the expected stimulus ({basis}, at trial time + display delay); 0 is expected:")
        print("  frequency |  phase shift        SD  n | expected minus ideal | amplitude")
        for row in record["summary"]:
            def ms(value): return f"{value * 1000:+8.2f} ms" if value is not None else "       --  "
            sd = f"{row['phaseShiftSDSeconds'] * 1000:6.2f} ms" if row["phaseShiftSDSeconds"] is not None else "     --  "
            amplitude = f"{row['amplitudeMeanVolts']:.3f} V" if row["amplitudeMeanVolts"] is not None else "--"
            print(f"  {row['frequency']:6g} Hz | {ms(row['phaseShiftMeanSeconds'])} {sd} {row['n']:2d} |          {ms(row['expectedIdealShiftMeanSeconds'])} | {amplitude}")
        missing = sum(1 for trial in record["trials"] if trial["status"] != "valid")
        if missing: print(f"Trials outside the photodiode recording: {missing}")
        pglMessages.printHeader()

    # ================================================================
    @classmethod
    def plotTemporalSinusoidValidation(cls, record, hostTimes, values, frameTimes, centerValues, fig=None, maxFrequency=12.0):
        """Plot a sinusoid temporal validation: one row per frequency.

        Left: the photodiode for each repeat (blue) over the stimulus reconstruction (gray:
        the center pixel of each frame reconstructed from the recording, held from its
        expected display time as in the flash validation, scaled to the range of the
        photodiode in that row), against the time from the trial time, with the trial's start
        and end (dashed) and their expected display (solid, + display delay). Right: the
        photodiode's amplitude spectrum over the expected window, averaged over repeats, up to
        maxFrequency, with the trial's frequency in green, labeled with its phase shift (the
        photodiode's lag behind the stimulus reconstruction; 0 expected). Each column has one
        vertical scale (named on its middle row) and one time or frequency scale (labeled on
        the bottom row), so the rows can be tall. plotTemporalSinusoidReconstruction shows the
        stimulus reconstruction itself.
        """
        return cls._plotSinusoidRows(record, hostTimes, values, frameTimes, centerValues, fig=fig, maxFrequency=maxFrequency, reconstruction=False)

    # ================================================================
    @classmethod
    def plotTemporalSinusoidReconstruction(cls, record, hostTimes, values, frameTimes, centerValues, fig=None, maxFrequency=12.0):
        """Plot the stimulus reconstruction of a sinusoid temporal validation: one row per frequency.

        Left: the stimulus reconstruction of the first repeat (gray: the center pixel of each
        frame reconstructed from the recording, held from its expected display time) against
        the ideal sinusoid (dotted black: 0.5 + 0.5 * contrast * sin, starting at the trial
        time + display delay), in gray levels, against the time from the trial time. Right:
        the stimulus reconstruction's amplitude spectrum over the expected window, averaged
        over repeats, labeled with its phase shift (its lag behind the ideal sinusoid: about
        half a frame, as each frame holds its value, plus any held frames).
        """
        return cls._plotSinusoidRows(record, hostTimes, values, frameTimes, centerValues, fig=fig, maxFrequency=maxFrequency, reconstruction=True)

    # ================================================================
    @classmethod
    def _plotSinusoidRows(cls, record, hostTimes, values, frameTimes, centerValues, fig=None, maxFrequency=12.0, reconstruction=False):
        """The rows of plotTemporalSinusoidValidation (reconstruction False: the photodiode
        and its spectrum) or plotTemporalSinusoidReconstruction (True: the stimulus
        reconstruction against the ideal sinusoid, and its spectrum)."""
        delay, length, spacing = record["displayDelaySeconds"], record["segmentLength"], record["sampleSpacingSeconds"]
        contrast = record.get("contrast", 1.0)
        frequencies = sorted({trial["frequency"] for trial in record["trials"]})
        summary = {row["frequency"]: row for row in record["summary"]}
        traceColor, expectedColor, peakColor, otherColor = "#257de0", "#8c8c8c", "#2ca02c", "#5a5a5a"
        segmentLine = {"color": "black", "linewidth": 0.6, "linestyle": (0, (4, 3)), "zorder": 0}
        onsetLine = {"color": "black", "linewidth": 0.9, "zorder": 0}
        labelBox = {"boxstyle": "square,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.8}

        if fig is None: fig = plt.figure(figsize=(14, 2.6 * len(frequencies) + 1.2))
        else: fig.clear()
        grid = fig.add_gridspec(len(frequencies), 2, width_ratios=[2.2, 1])
        # the row that labels each column's vertical scale, and the one that labels its time or frequency scale
        middleRow, bottomRow = (len(frequencies) - 1) // 2, len(frequencies) - 1
        # each column's axes (sharing the first row's scales) and the largest peak of the spectra
        columns = {"time": [], "spectrum": []}
        tops = []
        # measured trial length: the median interval between consecutive trial times
        trialTimes = sorted(trial["trialTime"] for trial in record["trials"] if trial.get("trialTime") is not None)
        intervals = np.diff(trialTimes)
        trialLength = float(np.median(intervals[intervals < 1.5 * length])) if np.any(intervals < 1.5 * length) else length
        plotTimes = np.arange(-0.1, trialLength + delay + 0.1, 0.001)
        spectrumFrequencies = np.fft.rfftfreq(int(round(length / spacing)), spacing)
        # the reconstructed frames, in display order
        usableFrames = np.isfinite(frameTimes)
        frameOrder = np.argsort(frameTimes[usableFrames])
        shownTimes, shownValues = frameTimes[usableFrames][frameOrder], centerValues[usableFrames][frameOrder]

        # ================================================================
        def addAxis(name, column):
            '''This row's axis of a column, sharing the scales of the column's first row'''
            first = columns[name][0] if columns[name] else None
            axis = fig.add_subplot(grid[row, column], sharex=first, sharey=first)
            columns[name].append(axis)
            return axis

        # ================================================================
        def reconstructionSteps(trial):
            '''The stimulus reconstruction around a trial: each frame's center pixel held from its expected display time (as in the flash validation), as step corners in time from the trial time'''
            if not len(shownTimes): return None
            start, end = trial["trialTime"] + plotTimes[0], trial["trialTime"] + plotTimes[-1]
            first = max(int(np.searchsorted(shownTimes, start, side="right")) - 1, 0)
            last = int(np.searchsorted(shownTimes, end, side="right"))
            frameX = np.clip(shownTimes[first:last] - trial["trialTime"], plotTimes[0], None)
            frameY = shownValues[first:last]
            if not len(frameX): return None
            return np.append(frameX, plotTimes[-1]), np.append(frameY, frameY[-1])

        for row, frequency in enumerate(frequencies):
            timeAxis, spectrumAxis = addAxis("time", 0), addAxis("spectrum", 1)
            trials = [trial for trial in record["trials"] if trial["frequency"] == frequency and trial.get("trialTime") is not None]

            # ---- left: against the time from the trial time
            for boundary, label in ((0.0, "segment"), (trialLength, "next segment")):
                timeAxis.axvline(boundary, **segmentLine)
                timeAxis.axvline(boundary + delay, **onsetLine)
                if row == 0:
                    lineLabels = timeAxis.get_xaxis_transform()
                    timeAxis.text(boundary - 0.008, 0.5, label, transform=lineLabels, rotation=90, ha="right", va="center", fontsize=8, bbox=labelBox, zorder=4)
                    timeAxis.text(boundary + delay + 0.008, 0.5, "expected", transform=lineLabels, rotation=90, ha="left", va="center", fontsize=8, bbox=labelBox, zorder=4)
            spectra, measured = [], []
            for trial in trials:
                if not reconstruction:
                    times = trial["trialTime"] + plotTimes
                    inside = (times >= hostTimes[0]) & (times <= hostTimes[-1]) if len(hostTimes) else np.zeros(len(times), bool)
                    if not np.any(inside): continue
                    photodiode = np.interp(times[inside], hostTimes, values)
                    measured.append(photodiode)
                    timeAxis.plot(plotTimes[inside], photodiode, color=traceColor, linewidth=0.8, alpha=0.7, zorder=3)
                # the spectrum over the expected window (trial time + display delay, for segmentLength)
                signals = cls._sinusoidTrialSignals(record, trial, hostTimes, values, frameTimes, centerValues)
                if signals is None: continue
                relative, windowPhotodiode, windowReconstruction, basis = signals
                if reconstruction and basis != "reconstruction": continue
                signal = windowReconstruction if reconstruction else windowPhotodiode
                spectra.append(2 * np.abs(np.fft.rfft(signal - np.mean(signal))) / len(relative))
            steps = reconstructionSteps(trials[0]) if trials else None
            if reconstruction:
                # the ideal sinusoid over the expected window, then the reconstruction of the first repeat
                window = plotTimes[(plotTimes >= delay) & (plotTimes <= delay + length)]
                timeAxis.plot(window, 0.5 + 0.5 * contrast * np.sin(2 * np.pi * frequency * (window - delay)), color="black", linewidth=1.2, linestyle=(0, (1, 2)), zorder=3)
                if steps is not None: timeAxis.plot(*steps, drawstyle="steps-post", color=expectedColor, linewidth=2.2, alpha=0.8, zorder=2)
                else: timeAxis.text(0.5, 0.5, "No stimulus reconstruction", transform=timeAxis.transAxes, ha="center", va="center")
            elif steps is not None and measured:
                # the reconstruction of the first repeat, scaled to the range of the photodiode in this row
                frameX, frameY = steps
                low, high = float(np.nanmin(np.concatenate(measured))), float(np.nanmax(np.concatenate(measured)))
                if np.ptp(frameY) > 0: frameY = low + (frameY - np.min(frameY)) / np.ptp(frameY) * (high - low)
                timeAxis.plot(frameX, frameY, drawstyle="steps-post", color=expectedColor, linewidth=2.2, alpha=0.8, zorder=2)
            # the frequency inside the plot, so the rows need no room between them for titles
            timeAxis.text(0.005, 0.96, f"{frequency:g} Hz", transform=timeAxis.transAxes, ha="left", va="top", fontsize=10, fontweight="bold", bbox=labelBox, zorder=5)
            if row == 0: timeAxis.set_title("Stimulus reconstruction (gray) and ideal sinusoid (dotted black)" if reconstruction else "Photodiode (blue) and stimulus reconstruction (gray, scaled to the photodiode)", fontsize=10)
            timeAxis.set_xlim(plotTimes[0], plotTimes[-1])
            if reconstruction: timeAxis.set_ylim(-0.05, 1.05)
            if row == middleRow: timeAxis.set_ylabel("Gray level\n(normalized 0-1)" if reconstruction else "Photodiode (V)")
            if row == bottomRow: timeAxis.set_xlabel("Time from the trial time (s)")
            else: timeAxis.tick_params(labelbottom=False)
            timeAxis.grid(True, alpha=0.3)
            timeAxis.set_axisbelow(True)

            # ---- right: the mean amplitude spectrum as stems, the trial's frequency in green labeled with its phase shift
            shift = summary.get(frequency, {}).get("expectedIdealShiftMeanSeconds" if reconstruction else "phaseShiftMeanSeconds")
            if spectra:
                amplitude = np.mean(spectra, axis=0)
                shown = (spectrumFrequencies > 0) & (spectrumFrequencies <= maxFrequency + 1e-9)
                peak = int(np.argmin(np.abs(spectrumFrequencies - frequency)))
                others = shown.copy()
                others[peak] = False
                for mask, color in ((others, otherColor), (np.arange(len(shown)) == peak, peakColor)):
                    markers, stems, base = spectrumAxis.stem(spectrumFrequencies[mask], amplitude[mask], basefmt=" ")
                    plt.setp(markers, color=color, markersize=4)
                    plt.setp(stems, color=color, linewidth=1.5 if color == peakColor else 1.0)
                if shift is not None:
                    spectrumAxis.annotate(f"phase shift {shift * 1000:+.1f} ms", (spectrumFrequencies[peak], amplitude[peak]), xytext=(6, -2), textcoords="offset points", ha="left", va="top", fontsize=9, color=peakColor)
                if np.any(shown): tops.append(float(np.max(amplitude[shown])))
            else:
                spectrumAxis.text(0.5, 0.5, "Not recorded", transform=spectrumAxis.transAxes, ha="center", va="center")
            spectrumAxis.set_xlim(0, maxFrequency + 0.5)
            if row == 0: spectrumAxis.set_title("Stimulus reconstruction spectrum" if reconstruction else "Photodiode amplitude spectrum", fontsize=10)
            if row == middleRow: spectrumAxis.set_ylabel("Stimulus reconstruction\namplitude (gray level 0-1)" if reconstruction else "Photodiode amplitude (V)")
            if row == bottomRow: spectrumAxis.set_xlabel("Frequency (Hz)")
            else: spectrumAxis.tick_params(labelbottom=False)
            spectrumAxis.grid(True, alpha=0.3)
            spectrumAxis.set_axisbelow(True)

        # the spectrum column's shared scale: up to its largest peak in any row
        if columns["spectrum"]: columns["spectrum"][0].set_ylim(0, 1.25 * max(tops) if tops else 1)

        name = (record.get("reconstructionTitle") or "Display sinusoid stimulus reconstruction") if reconstruction else (record.get("plotTitle") or "Display sinusoid temporal validation")
        fig.suptitle(f"{name} {record['validationID']}\n{cls._luminanceCalibrationLine(record)}\nDisplay delay: {delay * 1000:.3f} ms", fontsize=13)
        cls._layoutBelowTitle(fig, hPad=0.3)
        return fig

    # ================================================================
    @staticmethod
    def _luminanceCalibrationLine(record):
        '''Title line saying which luminance calibration a temporal validation's run used: the validation depends on its linearized gamma'''
        if "luminanceCalibration" not in record: return "Luminance calibration: not recorded"
        if not record["luminanceCalibration"]: return "Luminance calibration: none (the display's gamma was not linearized)"
        gamma = record.get("calibrateForGamma")
        return f"Luminance calibration: {record.get('luminanceCalibrationLabel') or record['luminanceCalibration']}" + (f", gamma {gamma:g}" if gamma is not None else "")

    # ================================================================
    @staticmethod
    def _layoutBelowTitle(fig, pad=0.01, hPad=None):
        '''Lay out a figure's plots with tight_layout (hPad: space between rows, in font sizes),
        then lower them if their titles reach the figure title (tight_layout does not always
        leave room for a multi-line one).'''
        fig.tight_layout(h_pad=hPad)
        title = fig._suptitle
        if title is None: return
        try:
            renderer = fig.canvas.get_renderer()
            titleBottom = title.get_window_extent(renderer=renderer).y0 / fig.bbox.height
            plotsTop = max(axis.get_tightbbox(renderer).y1 for axis in fig.axes) / fig.bbox.height
        except Exception:
            return
        if plotsTop > titleBottom - pad: fig.subplots_adjust(top=fig.subplotpars.top - (plotsTop - titleBottom + pad))

    ################################################################
    # Movie temporal validation (validateTemporalMovie)
    ################################################################
    # ================================================================
    @classmethod
    def _analyzeMovieValidation(cls, record, run, hostTimes, values):
        """Analyze a movie temporal validation run: each part's results, the frames the photodiode showed at another time or
        level than recorded (photodiodeDisagreements), and the expected stimulus (frameTimes, centerValues: each movie frame's
        decoded gray level at its recorded time plus the display delay, and the background between movies at pgl's frames).

        run is the saved run (pglRun). Returns a dict of the record's results, with frameTimes and centerValues, or None.
        """
        from .pglImage import pglMovieDatabase
        from .pglTasks import pglTemporalMovieTask
        delay, minimumAmplitude = record["displayDelaySeconds"], record["minimumAmplitude"]
        table = run.getMovieShowings(displayDelay=delay)
        database = next((task.stimulusDatabase for task in run.tasks or [] if isinstance(getattr(task, "stimulusDatabase", None), pglMovieDatabase)), None)
        timeline = run.getFrameTimeline()
        if table is None or not len(table) or database is None or timeline is None:
            pglMessages.warning("The movie validation run has no movie frame times (its recording) or no movies saved with it, so it cannot be analyzed; see the messages above.")
            return None
        displayRate = timeline.get("frameRate") or record.get("movieFrameRate") or 60.0
        refresh = 1.0 / float(displayRate)

        # each movie shown: what it is (its manifest row), its frames' decoded levels, and the frames the recording says were shown
        movies = []
        for _, rows in table.groupby("showing", sort=True):
            rows = rows.sort_values("getSecs")
            first = rows.iloc[0]
            meta = dict(database.stimuli[int(first["stimulusNum"])].metadata or {})
            levels = pglTemporalMovieTask.decodeLevels(run.getMovieFile(first))
            frames = rows["movieFrame"].to_numpy(dtype=int)
            rate = float(meta["frameRate"])
            movies.append({"meta": meta, "part": meta["part"], "rate": rate, "levels": levels, "background": float(meta["background"]), "trial": int(first["trialNum"]),
                           "frames": frames, "shownLevels": levels[np.clip(frames, 0, len(levels) - 1)], "times": rows["getSecs"].to_numpy(dtype=float),
                           "measured": rows["timeMeasured"].to_numpy(dtype=bool), "durations": rows["durationSeconds"].to_numpy(dtype=float), "refreshes": rows["refreshes"].to_numpy(dtype=float),
                           # when movie frame 0 was (or would have been) shown, on the presentation clock
                           "start": float(first["getSecs"] - first["movieFrame"] / rate)})

        # the expected stimulus: the movies' frames, and the background at pgl's own frames (between movies)
        backgrounds = {movie["trial"]: movie["background"] for movie in movies}
        trialStarts = sorted(timeline["trials"], key=lambda item: item[1])
        pglTimes = timeline["frames"] + timeline["origin"]
        def backgroundAt(time):
            relative = time - timeline["origin"]
            trialNum = next((trialNum for trialNum, start in reversed(trialStarts) if start <= relative), trialStarts[0][0] if trialStarts else None)
            return backgrounds.get(trialNum, movies[0]["background"])
        frameTimes = np.concatenate([movie["times"] for movie in movies] + [pglTimes]) + delay
        centerValues = np.concatenate([movie["shownLevels"] for movie in movies] + [np.array([backgroundAt(time) for time in pglTimes])])
        order = np.argsort(frameTimes, kind="stable")
        frameTimes, centerValues = frameTimes[order], centerValues[order]
        disagreements = []
        results = {"frameTimes": frameTimes, "centerValues": centerValues, "displayFrameRate": float(displayRate)}

        # flash: each change of level, against its recorded time and its nominal one
        flashMovies = [movie for movie in movies if movie["part"] == "flash"]
        if flashMovies:
            segments = []
            for movie in flashMovies:
                previous, previousFrame, count = movie["background"], -1, 0
                for frame, level, time, measured in zip(movie["frames"], movie["shownLevels"], movie["times"], movie["measured"]):
                    if abs(level - previous) > 0.02:
                        # the movie frame the design changes at (a dropped frame shows the change late)
                        changed = next((index for index in range(previousFrame + 1, frame + 1) if abs(movie["levels"][index] - previous) > 0.02), frame)
                        segments.append({"trial": movie["trial"], "segment": count, "contrast": float(movie["meta"]["contrast"]), "white": bool(level > previous),
                                         "segmentTime": float(time), "expectedOnsetTime": float(time + delay), "nominalOnsetTime": float(movie["start"] + changed / movie["rate"] + delay),
                                         "movieFrame": int(frame), "timeMeasured": bool(measured)})
                        count += 1
                    previous, previousFrame = level, frame
            flashLength = record["flashLength"]
            segments = cls._analyzeTemporalValidation(segments, hostTimes, values, flashLength, minimumAmplitude)
            for row in segments:
                row["nominalErrorSeconds"] = row["transitionTime"] - row["nominalOnsetTime"] if row.get("transitionTime") is not None else None
                if row.get("errorSeconds") is not None and abs(row["errorSeconds"]) > refresh / 2: disagreements.append({"time": row["segmentTime"], "kind": "flash change", "errorSeconds": row["errorSeconds"]})
            summary = cls._summarizeTemporalValidation(segments)
            for row in summary:
                nominal = np.array([item["nominalErrorSeconds"] for item in segments if item["contrast"] == row["contrast"] and item["white"] == (row["transition"] == "onset") and item["status"] == "valid"], dtype=float)
                row.update(medianNominalErrorSeconds=float(np.median(nominal)) if len(nominal) else None, sdNominalErrorSeconds=float(np.std(nominal, ddof=1)) if len(nominal) > 1 else None)
            results["flash"] = {"segments": segments, "summary": summary, "segmentLength": flashLength, "plotTitle": "Movie flash temporal validation",
                                "plotSubtitle": "Movie frame times (as recorded) against the photodiode"}

        # sinusoid: each movie's phase, from the movie frames' levels at their recorded times
        sinusoidMovies = [movie for movie in movies if movie["part"] == "sinusoid"]
        if sinusoidMovies:
            trials = [{"trial": movie["trial"], "frequency": float(movie["meta"]["frequency"]), "trialTime": movie["start"]} for movie in sinusoidMovies]
            sub = dict(record, segmentLength=float(min(len(movie["levels"]) / movie["rate"] for movie in sinusoidMovies)), contrast=record["contrast"])
            analysis = cls._analyzeSinusoidValidation(sub, trials, hostTimes, values, frameTimes, centerValues)
            results["sinusoid"] = {"trials": analysis["trials"], "summary": analysis["summary"], "expectedBasis": analysis["expectedBasis"], "segmentLength": sub["segmentLength"],
                                   "contrast": record["contrast"], "frequencies": sorted({trial["frequency"] for trial in trials}), "nRepeats": 1,
                                   "expectedToPhotodiodeCoefficients": sub.get("expectedToPhotodiodeCoefficients"), "plotTitle": "Movie sinusoid temporal validation",
                                   "reconstructionTitle": "Movie sinusoid stimulus (the movies' frames, as recorded)"}

        # frame rates: playback speed, cadence, dropped frames, and each frame's onset and level from the photodiode
        rateMovies = [movie for movie in movies if movie["part"] == "frameRate"]
        if rateMovies:
            staircase = np.asarray(pglTemporalMovieTask.STAIRCASE)
            rows = []
            for movie in rateMovies:
                frames, times, durations = movie["frames"], movie["times"], movie["durations"]
                nFrames = len(movie["levels"])
                recordedRate = float(1.0 / np.polyfit(frames, times, 1)[0]) if len(frames) > 2 else None
                # each frame's onset: the change from the frame before (each frame steps the staircase)
                onsets = np.full(len(frames), np.nan)
                for index, time in enumerate(times):
                    length = durations[index] if index == 0 else min(durations[index - 1], durations[index])
                    if not np.isfinite(length) or length <= 0: length = 1.0 / movie["rate"]
                    result = cls._analyzeTemporalValidation([{"segmentTime": float(time), "expectedOnsetTime": float(time + delay)}], hostTimes, values, float(length), minimumAmplitude)[0]
                    if result["status"] == "valid": onsets[index] = result["transitionTime"]
                errors = onsets - (times + delay)
                found = np.isfinite(errors)
                photodiodeRate = float(1.0 / np.polyfit(frames[found], onsets[found], 1)[0]) if np.sum(found) > 2 else None
                # each frame's level: the photodiode halfway through it, classified to the nearest of the levels' typical voltages
                middles = np.interp(times + delay + durations / 2, hostTimes, values, left=np.nan, right=np.nan)
                stepIndex = np.argmin(np.abs(movie["shownLevels"][:, None] - staircase[None, :]), axis=1)
                volts = np.array([np.nanmedian(middles[stepIndex == step]) if np.any(stepIndex == step) else np.nan for step in range(len(staircase))])
                observed = np.argmin(np.abs(middles[:, None] - volts[None, :]), axis=1) if np.all(np.isfinite(volts)) else stepIndex
                levelMatch = (observed == stepIndex) | ~np.isfinite(middles)
                # how long the photodiode shows each frame (to the next one's onset), against the recording: more than half a refresh apart is another length
                measuredDurations = np.full(len(frames), np.nan)
                measuredDurations[:-1] = np.diff(onsets)
                durationMatch = ~np.isfinite(measuredDurations) | ~np.isfinite(durations) | (np.abs(measuredDurations - durations) <= refresh / 2)
                for index in np.flatnonzero((found & (np.abs(np.nan_to_num(errors)) > refresh / 2)) | ~levelMatch):
                    disagreements.append({"time": float(times[index]), "kind": "frame rate onset" if levelMatch[index] else "frame rate level", "errorSeconds": float(errors[index]) if found[index] else None})
                cadence = {int(value): int(count) for value, count in zip(*np.unique(movie["refreshes"][np.isfinite(movie["refreshes"])], return_counts=True))}
                rows.append({"rate": float(movie["meta"].get("nominalRate") or movie["rate"]), "frameRate": movie["rate"], "frameRateFraction": movie["meta"].get("frameRateFraction"), "trial": movie["trial"],
                             "nFrames": int(nFrames), "shown": int(len(np.unique(frames))), "dropped": int(nFrames - len(np.unique(frames))),
                             "recordedRate": recordedRate, "photodiodeRate": photodiodeRate,
                             "speedErrorPercent": (recordedRate / movie["rate"] - 1) * 100 if recordedRate else None,
                             "photodiodeSpeedErrorPercent": (photodiodeRate / movie["rate"] - 1) * 100 if photodiodeRate else None,
                             "expectedRefreshes": float(displayRate / movie["rate"]), "cadence": cadence,
                             "onsetsFound": int(np.sum(found)), "onsetErrorMedianSeconds": float(np.median(errors[found])) if np.any(found) else None,
                             "onsetErrorSDSeconds": float(np.std(errors[found], ddof=1)) if np.sum(found) > 1 else None,
                             "onsetErrorMaxSeconds": float(np.max(np.abs(errors[found]))) if np.any(found) else None,
                             "levelMismatches": int(np.sum(~levelMatch)), "durationMismatches": int(np.sum(~durationMatch)),
                             # per frame, for the plots: seconds from the movie's start, and the onset error (NaN where not found)
                             "frameTimesSeconds": [float(value) for value in times - movie["start"]], "onsetErrorsSeconds": [float(value) for value in errors]})
            results["frameRate"] = {"movies": rows}
        results["photodiodeDisagreements"] = disagreements
        return results

    # ================================================================
    @staticmethod
    def printTemporalMovieValidation(record):
        """Print a movie temporal validation's results, part by part."""
        from .pglPresentationLog import pglPresentationLog
        def ms(value, width=8, sign=True): return f"{'—':>{width}}" if value is None else f"{value * 1000:{'+' if sign else ''}{width}.2f}"
        print(f"Movie validation {record['validationID']} of temporal calibration {record['temporalCalibration']} (display delay {record['displayDelaySeconds'] * 1000:.3f} ms)")
        print(f"Movies of {record['movieLength']:g} s; the flash and sinusoid movies at the display's {record.get('displayFrameRate') or record.get('movieFrameRate'):g} Hz")
        if record.get("presentationTiming"): print(f"Presentation timing: {pglPresentationLog.describeTiming(record['presentationTiming'])}")
        if record.get("flash"):
            print("\nFlash movies: change of level, photodiode minus expected (ms), from the recorded frame times and from the nominal ones")
            print(f"{'contrast':>8} {'change':>7} {'recorded':>9} {'SD':>7} {'nominal':>9} {'SD':>7} {'n':>4}")
            for row in record["flash"]["summary"]:
                print(f"{row['contrast']:>8.2f} {row['transition']:>7} {ms(row['medianErrorSeconds'], 9)} {ms(row['sdErrorSeconds'], 7, False)} {ms(row.get('medianNominalErrorSeconds'), 9)} {ms(row.get('sdNominalErrorSeconds'), 7, False)} {row['n']:>4}")
        if record.get("sinusoid"):
            print("\nSinusoid movies: photodiode lag behind the expected stimulus (ms), and the expected stimulus's own lag behind an ideal sinusoid")
            for row in record["sinusoid"]["summary"]:
                print(f"{row['frequency']:>6g} Hz: {ms(row['phaseShiftMeanSeconds'])} ms   expected vs ideal {ms(row['expectedIdealShiftMeanSeconds'])} ms   n {row['n']}")
        if record.get("frameRate"):
            print("\nFrame rate movies (4 level staircase, one step per frame)")
            print(f"{'rate':>7} {'shown':>9} {'speed error (%)':>16} {'refreshes per frame':>32} {'onset error (ms)':>17} {'not as recorded':>16}")
            print(f"{'':>7} {'':>9} {'record':>7} {'photo':>8} {'expected':>9} {'shown (count)':>22} {'median':>8} {'SD':>8} {'level':>7} {'length':>8}")
            for row in record["frameRate"]["movies"]:
                def percent(value): return f"{'—':>7}" if value is None else f"{value:+7.2f}"
                cadence = " ".join(f"{refreshes}:{count}" for refreshes, count in sorted(row["cadence"].items(), key=lambda item: int(item[0])))
                print(f"{row['rate']:>7g} {row['shown']:>4}/{row['nFrames']:<4} {percent(row['speedErrorPercent'])} {percent(row['photodiodeSpeedErrorPercent'])} {row['expectedRefreshes']:>9.2f} {cadence[:22]:>22} {ms(row['onsetErrorMedianSeconds'])} {ms(row['onsetErrorSDSeconds'], 8, False)} {row['levelMismatches']:>7} {row['durationMismatches']:>8}")
        disagreements = record.get("photodiodeDisagreements") or []
        print(f"\nFrames the photodiode showed at another time (more than half a refresh) or level than recorded: {len(disagreements)}")

    # ================================================================
    @classmethod
    def plotTemporalMovieFrameRates(cls, record, fig=None):
        """Plot the frame rate part of a movie validation: each rate's playback speed error, cadence (refreshes per movie frame),
        onset error (photodiode minus recorded), and the frames dropped or shown at another level or length than recorded."""
        rows = (record.get("frameRate") or {}).get("movies") or []
        if not rows:
            pglMessages.warning("This movie validation has no frame rate test to plot.", level=1)
            return None
        rows = sorted(rows, key=lambda row: row["rate"])
        if fig is None: fig = plt.figure(figsize=(13, 9))
        axes = fig.subplots(2, 2)
        positions = np.arange(len(rows))
        labels = [f"{row['rate']:g}" for row in rows]
        def finish(ax, ylabel):
            ax.set_xticks(positions, labels)
            ax.set_xlabel("Movie frame rate (frames per second)")
            ax.set_ylabel(ylabel)
            for side in ("top", "right"): ax.spines[side].set_visible(False)
        # playback speed
        ax = axes[0, 0]
        ax.axhline(0, color="#8c8c8c", linewidth=0.8)
        ax.plot(positions, [np.nan if row["speedErrorPercent"] is None else row["speedErrorPercent"] for row in rows], "o", color="#257de0", label="recorded frame times")
        ax.plot(positions, [np.nan if row["photodiodeSpeedErrorPercent"] is None else row["photodiodeSpeedErrorPercent"] for row in rows], "s", markerfacecolor="none", color="#d62728", label="photodiode")
        ax.set_title("Playback speed")
        ax.legend(frameon=False, fontsize=9)
        finish(ax, "Playback speed error\n(% of the frame rate)")
        # cadence
        ax = axes[0, 1]
        for position, row in zip(positions, rows):
            total = max(sum(row["cadence"].values()), 1)
            for refreshes, count in row["cadence"].items():
                ax.scatter(position, int(refreshes), s=10 + 400 * count / total, color="#257de0", alpha=0.6, edgecolors="none")
            ax.plot([position - 0.3, position + 0.3], [row["expectedRefreshes"]] * 2, color="black", linewidth=1.2)
        ax.set_title("Cadence (dot area: share of frames;\nline: refreshes per frame expected)")
        finish(ax, "Display refreshes per movie frame (count)")
        # onset error
        ax = axes[1, 0]
        errors = [np.asarray(row["onsetErrorsSeconds"], dtype=float) * 1000 for row in rows]
        ax.axhline(0, color="#8c8c8c", linewidth=0.8)
        ax.boxplot([values[np.isfinite(values)] if np.any(np.isfinite(values)) else [np.nan] for values in errors], positions=positions, widths=0.5, showfliers=True, flierprops={"markersize": 2})
        ax.set_title("Movie frame onsets: photodiode minus recorded time")
        finish(ax, "Onset error (ms)")
        # frames not as recorded
        ax = axes[1, 1]
        width = 0.27
        for offset, key, label, color in ((-width, "dropped", "dropped (recording)", "#8c8c8c"), (0, "levelMismatches", "other level (photodiode)", "#d62728"), (width, "durationMismatches", "other length (photodiode)", "#ff9f1a")):
            ax.bar(positions + offset, [row[key] for row in rows], width=width, color=color, label=label)
        ax.set_title("Movie frames not shown as recorded")
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=9)
        finish(ax, "Movie frames (count)")
        fig.suptitle(f"Movie frame rate validation {record['validationID']}\n{cls._luminanceCalibrationLine(record)}\nDisplay {record.get('displayFrameRate') or record.get('movieFrameRate'):g} Hz; display delay {record['displayDelaySeconds'] * 1000:.3f} ms", fontsize=13)
        cls._layoutBelowTitle(fig)
        return fig

    # ================================================================
    @staticmethod
    def movieValidationMarks(record):
        """The frames a movie validation's photodiode showed at another time or level than recorded, as plotFrameTimeline marks."""
        colors = {"flash change": "#9467bd", "frame rate onset": "#9467bd", "frame rate level": "#d62728"}
        labels = {"flash change": "photodiode: other time than recorded", "frame rate onset": "photodiode: other time than recorded", "frame rate level": "photodiode: other level than recorded"}
        return [(item["time"], colors.get(item["kind"], "#9467bd"), labels.get(item["kind"], item["kind"])) for item in record.get("photodiodeDisagreements") or []]

    # ================================================================
    @classmethod
    def plotTemporalMovieValidation(cls, record, hostTimes, values, frameTimes, centerValues, run=None):
        """Plot each part of a movie validation (the flash and sinusoid plots of validateTemporal and validateTemporalSinusoid,
        the frame rate plot), and the run's frame timeline with the photodiode's disagreements marked (with run). Returns the figures."""
        figures = []
        if record.get("flash"): figures.append(cls.plotTemporalValidation({**record, **record["flash"]}, hostTimes, values, frameTimes, centerValues))
        if record.get("sinusoid"):
            figures.append(cls.plotTemporalSinusoidValidation({**record, **record["sinusoid"]}, hostTimes, values, frameTimes, centerValues))
            figures.append(cls.plotTemporalSinusoidReconstruction({**record, **record["sinusoid"]}, hostTimes, values, frameTimes, centerValues))
        if record.get("frameRate"): figures.append(cls.plotTemporalMovieFrameRates(record))
        if run is not None:
            figure = run.plotFrameTimeline(marks=cls.movieValidationMarks(record))
            if figure is not None:
                figure.axes[0].set_title(f"Movie validation {record['validationID']}: frame timeline, one row per movie")
                figures.append(figure)
        return [figure for figure in figures if figure is not None]

    # ================================================================
    def displayTemporalValidation(self, validationID=None, fig=None, reconstruction=False, part=None):
        """Plot a saved temporal validation of this calibration (the latest one by default).
        reconstruction=True plots a sinusoid validation's stimulus reconstruction against the
        ideal sinusoid instead (plotTemporalSinusoidReconstruction). For a movie validation
        (validateTemporalMovie), part chooses what to plot: "flash", "sinusoid" (with
        reconstruction), "frameRate" or "timeline" (the run's frame timeline, with the frames the
        photodiode showed at another time or level marked); default its first part."""
        if not self.validations:
            pglMessages.warning("This temporal calibration has no validations. Run pglDisplayCalibration.validateTemporal() to make one.", level=1)
            return None
        records = [record for record in self.validations if validationID is None or record["validationID"] == validationID]
        if not records:
            pglMessages.warning(f"This temporal calibration has no validation {validationID}; it has {', '.join(record['validationID'] for record in self.validations)}.")
            return None
        record = records[-1]
        directory = getattr(self, "_temporalSaveDirectory", None) or getattr(self, "_temporalLoadedDirectory", None)
        if directory is None or "rawDirectory" not in record:
            pglMessages.warning("The photodiode recording of this validation is not saved, so it cannot be plotted.")
            return None
        restored = self._getTemporalStorageClass().loadRaw(Path(directory) / record["rawDirectory"], record["rawReference"])
        trace, frames = restored["trace"], restored["frameArrays"]
        values = self._photodiodeValues(trace)
        hostTimes = record["sampleTimeOrigin"] + np.arange(len(values)) * record["sampleSpacingSeconds"]
        frameTimes, centerValues = np.asarray(frames["frameDisplayTime"]), np.asarray(frames["frameCenterValue"])
        if record.get("validationType") == "movie": return self._displayMovieValidation(record, Path(directory), hostTimes, values, frameTimes, centerValues, fig=fig, reconstruction=reconstruction, part=part)
        if record.get("validationType") == "sinusoid":
            if reconstruction: return self.plotTemporalSinusoidReconstruction(record, hostTimes, values, frameTimes, centerValues, fig=fig)
            self.printTemporalSinusoidValidation(record)
            return self.plotTemporalSinusoidValidation(record, hostTimes, values, frameTimes, centerValues, fig=fig)
        if reconstruction:
            pglMessages.warning(f"Validation {record['validationID']} is a flash validation; only sinusoid validations have a stimulus reconstruction plot.", level=1)
            return None
        self.printTemporalValidation(record)
        return self.plotTemporalValidation(record, hostTimes, values, frameTimes, centerValues, fig=fig)

    # ================================================================
    def _displayMovieValidation(self, record, directory, hostTimes, values, frameTimes, centerValues, fig=None, reconstruction=False, part=None):
        """Plot one part of a saved movie validation (see displayTemporalValidation)."""
        part = part or next((name for name in ("flash", "sinusoid", "frameRate") if record.get(name)), "timeline")
        if part == "timeline":
            from .pglSession import pglSession
            runPath = Path(record["runPath"]) if Path(record["runPath"]).is_absolute() else directory / record["runPath"]
            if not runPath.is_dir():
                pglMessages.warning(f"The run of movie validation {record['validationID']} is not in {runPath}, so its frame timeline cannot be plotted.")
                return None
            with pglMessages.collectWarnings():
                run = pglSession(runList=[str(runPath)]).runs[0]
            figure = run.plotFrameTimeline(ax=fig.add_subplot(1, 1, 1) if fig is not None else None, marks=self.movieValidationMarks(record))
            if figure is not None: figure.axes[0].set_title(f"Movie validation {record['validationID']}: frame timeline, one row per movie")
            return figure
        if not record.get(part):
            pglMessages.warning(f"Movie validation {record['validationID']} has no {part} test; it has {', '.join(name for name in ('flash', 'sinusoid', 'frameRate') if record.get(name))}.", level=1)
            return None
        self.printTemporalMovieValidation(record)
        if part == "flash": return self.plotTemporalValidation({**record, **record["flash"]}, hostTimes, values, frameTimes, centerValues, fig=fig)
        if part == "sinusoid":
            plot = self.plotTemporalSinusoidReconstruction if reconstruction else self.plotTemporalSinusoidValidation
            return plot({**record, **record["sinusoid"]}, hostTimes, values, frameTimes, centerValues, fig=fig)
        return self.plotTemporalMovieFrameRates(record, fig=fig)

    def _displayLegacyTemporal(self, fig=None):
        '''
        display the timing calibration data
        
        Args:
            fig:     matplotlib fig to plot into, None to create new plot
        '''
        if self.analogTraceData is None:
            pglMessages.message(f"No data to display)")
            return
        
        # display the analog traces        
        self.analogTraceData.display(fig=fig, digitalSyncChannel=self.syncChannel, digitalSyncThreshold=self.syncChannelThreshold, ignoreInitial=0)
        self.displayOnset()
        
    def save(self, filename=None, filepath=None):
        """
        Save raw HDF5 once, then publish calibration.json with derived results.

        Previous JSON revisions and staging files are retained.
        Publication is per-file, not an atomic two-file transaction.
        Failures propagate; the in-memory data remain available for retry.
        """
        import os
        from pathlib import Path
        from uuid import uuid4
        from .pglSerialize import pglSerialize

        if filename not in (None, "calibration", "calibration.json"):
            raise ValueError("Temporal recordings use the filename calibration.json.")

        storage = self._getTemporalStorageClass()

        if filepath is None:
            retainedDirectory = getattr(self, "_temporalSaveDirectory", None)
            if retainedDirectory is not None:
                directory = Path(retainedDirectory)
            else:
                # Reserve a unique directory atomically; never reuse an earlier run.
                parent = pglSettingsManager.getDisplayTemporalCalibrationDir(
                    displaySettings=self.displaySettings, newCalibration=False
                )
                parent.mkdir(parents=True, exist_ok=True)
                directory = parent / (
                    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    + "_" + uuid4().hex[:8]
                )
                directory.mkdir(exist_ok=False)
        else:
            directory = Path(filepath).expanduser().resolve()
            directory.mkdir(parents=True, exist_ok=True)

        self._temporalSaveDirectory = str(directory)
        frames, metadata = self._prepareTemporalPayload()

        # Preserve legacy arrays in the HDF5 payload without assuming they are
        # drawablePresented. The layout/provenance is explicitly recorded.
        legacyFlush = self.flushTimes
        if legacyFlush is not None:
            if frames:
                count = len(next(iter(frames.values())))
                if legacyFlush.size != count:
                    raise ValueError(
                        "flushTimes and frameRecords differ in size. "
                        "Provide matching frame records; values were not reshaped silently."
                    )
            frames["legacyFlushTimes"] = legacyFlush.reshape(-1)

        reference = dict(self.calibrationDataReference)
        if reference:
            if "calibrationUUID" in reference and reference["calibrationUUID"] != self.uuid:
                raise ValueError("Raw reference belongs to another calibration.")
            restored = storage.loadRaw(directory, reference)
            self._assertSameTemporalPayload(
                self.analogTraceData, frames, metadata, restored
            )
        else:
            if (directory / "calibration.json").exists():
                raise FileExistsError(
                    "Existing calibration.json has no bound raw reference on this "
                    "object. Use a new directory for migration or a new recording."
                )
            reference = storage.saveRaw(
                directory, self.analogTraceData, frames, metadata
            )
            reference["calibrationUUID"] = self.uuid
            # Retain publication immediately: a later JSON failure must not cause
            # retry to overwrite or republish the immutable raw recording.
            self.calibrationDataReference = reference

        text = self.toJSON(strict=True)
        destination = directory / "calibration.json"
        attemptId = str(uuid4())
        staging = directory / f".calibration.{attemptId}.staging.json"

        with staging.open("x", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())

        if destination.exists():
            # Preserve the previous bytes before replacing the public JSON name.
            previous = destination.read_bytes()
            # only its class and uuid are checked, so read it leniently: a calibration
            # saved before a trait was added (e.g. validations) lacks that field
            oldObject = pglSerialize.fromJSON(
                previous.decode("utf-8"), strict=False
            )
            if not isinstance(oldObject, type(self)) or oldObject.uuid != self.uuid:
                raise ValueError("Existing JSON belongs to another calibration.")
            with (directory / f"calibration.previous-{attemptId}.json").open("xb") as file:
                file.write(previous)

            # Atomic replacement of the JSON name, retaining staging evidence.
            publish = directory / f".calibration.{attemptId}.publish.json"
            os.link(staging, publish)
            os.replace(publish, destination)
        else:
            # Fail rather than overwrite a destination created concurrently.
            os.link(staging, destination)

        self._temporalLastSaveFailure = None
        return destination

    @classmethod
    def load(cls, displayName=None, filename=None, filepath=None, date=None):
        """
        Restore HDF5-backed temporal data or an existing JSON-only recording.

        Does not recalibrate, analyze, or rewrite historical recordings.
        Missing legacy timing evidence remains explicitly unavailable.
        """
        from pathlib import Path
        from .pglSerialize import pglSerialize

        if filename not in (None, "calibration", "calibration.json"):
            raise ValueError("Temporal recordings use the filename calibration.json.")

        if filepath is None:
            filepath = pglDisplayCalibration.chooseCalibrationFilepath(
                displayName, date=date, calibrationType="temporal"
            )
            if filepath is None:
                return None

        directory = Path(filepath).expanduser().resolve()
        filename = directory / "calibration.json"

        # Ordinary restoration preserves legacy trait defaults. Do not reinterpret
        # legacy sync-relative onsetDelay as presentation-relative latency.
        obj = pglSerialize.fromJSON(
            filename.read_text(encoding="utf-8"), filename=str(filename)
        )
        if not isinstance(obj, cls):
            raise TypeError("Calibration JSON restored an unexpected class.")

        reference = obj.calibrationDataReference
        if reference:
            storage = cls._getTemporalStorageClass()
            restored = storage.loadRaw(directory, reference)
            if restored["metadata"].get("calibrationUUID") != obj.uuid:
                raise ValueError("JSON and raw calibration identities disagree.")

            if reference.get("calibrationUUID", obj.uuid) != obj.uuid:
                raise ValueError("JSON raw reference belongs to another calibration.")

            obj.analogTraceData = restored["trace"]
            frames = dict(restored["frameArrays"])
            legacyFlush = frames.pop("legacyFlushTimes", None)
            shape = restored["metadata"].get("legacyFlushTimesShape")

            if restored["metadata"].get("legacyFlushTimesStored"):
                if legacyFlush is None or shape is None:
                    raise ValueError("Missing retained flush-time array/shape.")
                obj.flushTimes = legacyFlush.reshape(tuple(shape))
            else:
                if legacyFlush is not None:
                    raise ValueError("Unexpected legacy flush-time dataset.")
                obj.flushTimes = None

            obj.frameRecords = frames

        # A loaded historical directory is not an automatic save destination.
        # Reanalysis requires an explicit save destination.
        obj._temporalLoadedDirectory = str(directory)
        return obj
    
    def getDisplayName(self):
        '''
        Get the display name associated with this data: the display's type as macOS reports
        it (e.g. "Built-in Liquid Retina XDR Display") when the calibration recorded it,
        otherwise the PGL display name (e.g. "retina")
        '''
        info = self.displayInfo or {}
        if info.get("Display Type") or info.get("DisplayName"): return info.get("Display Type") or info.get("DisplayName")
        return self.displaySettings.name if self.displaySettings is not None else self.settingsName
    
    def getUUID(self):
        '''
        Get the UUID associated with this data
        '''
        return self.displaySettings.uuid
    
    def getCalibrationName(self):
        """
        Name of the directory this calibration is saved in (e.g. "20261227_161502_123456_ab12cd34"),
        as pgl.displaySettings() lists it and validateTemporal(temporalCalibration=...) takes it;
        None if it has not been saved or loaded
        """
        directory = getattr(self, "_temporalSaveDirectory", None) or getattr(self, "_temporalLoadedDirectory", None)
        return Path(directory).name if directory else None

    # ================================================================
    def displayOnset(self):
        # draw vertical lines for onset and offset of video frames
        if self.onsetDelay is not None:
            times = [self.onsetDelay + 1000*i/self.frameRate for i in range(self.stimulusDurationFrames[1]+1)]
            pglMessages.print(f"times: {times}")
            [plt.axvline(x=t, color='red', linestyle='--') for t in times]

    def computeFrameOnsetDelay(self):
        '''
        Use saved analogTraceData to estimate frame onset time
        
        '''
        if self.analogTraceData is None:
            pglMessages.message("No analog data recorded to computeFrameOnsetDelay from. Run temporal calibration first")
            return
        
        # chanel which has data on it
        dataChannel = 0 if self.syncChannel == 1 else 1
        # get the cycleData
        cycleData = self.analogTraceData.getCycles(digitalSyncChannel=self.syncChannel, digitalSyncThreshold=self.syncChannelThreshold, ignoreInitial=0)
        
        # get mask for last 250 ms of data
        maxTime = np.max(self.analogTraceData.time)
        mask = self.analogTraceData.time >= (maxTime-0.25)
        #print(self.analogTraceData.data[dataChannel].size)
        #print(mask.size)
        baseline = np.mean(self.analogTraceData.data[mask][dataChannel])
        baselineSTD = np.std(self.analogTraceData.data[mask][dataChannel])
        
        # calculate standard deviation around 0 for beginning of cycleData
        #baseline = np.mean(cycleData['median'][dataChannel][mask])
        #baselineSTD = np.std(cycleData['median'][dataChannel][mask])
        
        # now see when the median trace goes 2 std above the baseline
        onset = np.argmax(cycleData['median'][dataChannel]>(baseline+baselineSTD*6))
        #print(f"baseline: {baseline} baselineSTD: {baselineSTD}")
        #print(f"onset: {onset}")
        
        # let's refine the search for the onset, by fitting a linear
        # finction and finding the intersection with baseline

        # let's refine the search for the onset, by fitting a linear
        # finction and finding the intersection with baseline
        cycle = cycleData['median'][dataChannel]
        minCycle = np.min(cycle)
        maxCycle = np.max(cycle)

        # set the thresholds for where we will do the linear fit.
        leftThreshold = baseline + baselineSTD * 1.5
        rightThreshold = baseline + baselineSTD * 20

        # Search backwards from onset
        leftIndex = onset
        while leftIndex > 0 and cycle[leftIndex] > leftThreshold:
            leftIndex -= 1

        # Find right point
        rightIndex = onset
        while rightIndex < len(cycle) - 1 and cycle[rightIndex] < rightThreshold:
            rightIndex += 1

        leftIndex = max(0, onset - 2)
        rightIndex = min(len(cycle) - 1, onset + 2)

        # Make sure we have enough points to fit
        linearFit = False
        if rightIndex - leftIndex < 3:
            pglMessages.warning("Warning: fitting window too small, using fallback",level=1)
        else:
            # Fit linear function over this adaptive window
            xFit = np.arange(leftIndex, rightIndex + 1)
            yFit = cycle[leftIndex:rightIndex + 1]
            pglMessages.print(f"xFit: {xFit}")
            pglMessages.print(f"yFit: {yFit}")
            coeffs = np.polyfit(xFit, yFit, 1)
            m, c = coeffs
            
            # Find intercept with 20% to max from baseline
            target = baseline + 0.20 * (maxCycle-minCycle)
            if m != 0:
                onset = (target - c) / m
                linearFit = True

        plt.ion()
        plt.figure(figsize=(14,7))
        plt.plot(cycle, 'k-', label='Median trace', linewidth=1.5)
            #plt.axvline(x=58, color='r', linestyle='--', linewidth=2)
        plt.axvline(x=onset, color='g', linestyle='--', linewidth=2)
        if linearFit:
            xLineExtended = np.array([onset, rightIndex])
            yLineExtended = m * xLineExtended + c
            plt.plot(xLineExtended, yLineExtended, 'b-', linewidth=2.5, label='Fitted line', alpha=0.8)
            plt.xlim(onset-10,onset+10)
            
        # return onset in ms (not the scanRate of the analog device)
        self.onsetDelay = float(onset*1000/self.analogScanRate)


    calibrationDataReference = Dict(
        default_value={}, help="Reference to immutable calibrationData.h5."
    )
    frameRecords = Dict(
        default_value={}, help="Numeric frame-record arrays stored in HDF5."
    )
    acquisitionMetadata = Dict(
        default_value={}, help="Acquisition configuration, validity and provenance."
    )
    clockCalibrationEvents = List(
        default_value=[], help="Retained clock calibration and mapping events."
    )
    frameTimestampProvenance = Dict(
        default_value={}, help="Presentation timestamp field and clock assumptions."
    )
    onsetResults = List(
        default_value=[], help="Per-repeat onset results and exclusions."
    )
    detectionConfiguration = Dict(
        default_value={}, help="Explicit photodiode onset-detection configuration."
    )
    timingUncertainty = Dict(
        default_value={}, help="Clock and measurement uncertainty with assumptions."
    )
    analysisMethod = Unicode(
        "legacySyncRelative",
        help="Analysis method; legacy values are not presentation-relative latency."
    )
    analysisVersion = Unicode("legacy", help="Temporal analysis version.")
    analysisStatus = Unicode("notAnalyzed", help="Analysis outcome.")
    timingEvidenceStatus = Unicode(
        "unavailable", help="Availability of calibrated timing evidence."
    )
    temporalPersistenceVersion = Int(2, help="Temporal data storage schema.")
    validations = List(
        default_value=[], help="Temporal validations of this calibration (pglDisplayCalibration.validateTemporal): settings, segment results and where the run and photodiode recording are saved."
    )

    @staticmethod
    def _getTemporalStorageClass():
        from .pglTemporalCalibrationFile import pglTemporalCalibrationFile
        return pglTemporalCalibrationFile

    def toJSONdict(self, type="all"):
        """
        HDF5-backed recordings serialize references, not duplicate raw arrays.

        Objects without an HDF5 reference retain legacy inline serialization.
        save() always publishes HDF5 before writing a new JSON reference.
        """
        result = super().toJSONdict(type)
        if self.calibrationDataReference:
            result["analogTraceData"] = None
            result["flushTimes"] = None
            result["frameRecords"] = {}
        return result

    def _prepareTemporalPayload(self):
        """Prepare raw arrays and small metadata without changing their values."""
        from copy import deepcopy

        if self.analogTraceData is None:
            raise ValueError(
                "No analog trace is available. Retain partial acquisition "
                "diagnostics in memory; do not publish a fabricated recording."
            )

        frames = dict(self.frameRecords)
        reservedName = "legacyFlushTimes"
        if reservedName in frames:
            raise ValueError(f"{reservedName} is reserved by temporal persistence.")

        flushShape = None
        if self.flushTimes is not None:
            if (
                not isinstance(self.flushTimes, np.ndarray)
                or self.flushTimes.dtype.kind not in "iuf"
            ):
                raise TypeError("flushTimes must be a numeric array or None.")
            flushShape = list(self.flushTimes.shape)

        # The storage writer requires equally sized numeric frame columns.
        # Preserve legacy flushTimes independently if it has another layout.
        metadata = {
            "calibrationUUID": self.uuid,
            "acquisitionMetadata": deepcopy(self.acquisitionMetadata),
            "frameTimestampProvenance": deepcopy(self.frameTimestampProvenance),
            "legacyFlushTimesShape": flushShape,
            "legacyFlushTimesStored": self.flushTimes is not None,
        }
        return frames, metadata

    @staticmethod
    def _assertSameTemporalPayload(trace, frames, metadata, restored):
        """Do not silently reuse an immutable raw artifact for changed raw data."""
        from .pglSerialize import pglSerialize

        previous = restored["trace"]
        if (
            trace.data.dtype != previous.data.dtype
            or trace.time.dtype != previous.time.dtype
            or trace.data.shape != previous.data.shape
            or trace.time.shape != previous.time.shape
            or not np.array_equal(trace.data, previous.data, equal_nan=True)
            or not np.array_equal(trace.time, previous.time, equal_nan=True)
        ):
            raise ValueError(
                "Raw analog arrays differ from the published artifact. "
                "Save changed raw data in a new calibration directory."
            )

        def traceMetadata(value):
            return {
                key: item for key, item in vars(value).items()
                if not key.startswith("_") and key not in ("time", "data")
            }

        if pglSerialize.toJSON(traceMetadata(trace), strict=True) != (
            pglSerialize.toJSON(traceMetadata(previous), strict=True)
        ):
            raise ValueError(
                "Raw trace metadata changed after publication. Keep derived "
                "clock/analysis results in the temporal data fields instead."
            )

        previousFrames = restored["frameArrays"]
        if set(frames) != set(previousFrames):
            raise ValueError("Frame record fields changed after publication.")
        for key, array in frames.items():
            other = previousFrames[key]
            if (
                array.dtype != other.dtype
                or array.shape != other.shape
                or not np.array_equal(array, other, equal_nan=True)
            ):
                raise ValueError(f"Raw frame field changed after publication: {key}")

        if pglSerialize.toJSON(metadata, strict=True) != (
            pglSerialize.toJSON(restored["metadata"], strict=True)
        ):
            raise ValueError(
                "Acquisition metadata changed after raw publication. "
                "Use separate analysis/result fields for derived information."
            )

    onsetAnalysisHistory = List(default_value=[], help="Retained prior temporal analysis results.")

    def analyzePhotodiodeOnsets(
        self, *, dataChannel, mappingId, minimumAmplitude,
        thresholdFraction=0.50, baselineDuration=0.020,
        searchBefore=0.005, searchAfter=0.050,
    ):
        """
        Compare photodiode threshold crossings with drawablePresented.

        All times are seconds. Channels are explicit array-column indices.
        Baseline is the median over the pre-search baseline window.
        Threshold is baseline + thresholdFraction * (search maximum - baseline). The
        default is halfway up the rise, so short light pulses as the white comes in
        (seen on the MacBook Pro display, up to about 20% of the rise) do not count as onset.

        Interpolate only between an actual below/above sample pair. Preserve
        that pair as the sample-localization interval; interpolation is not
        independent evidence of sub-sample accuracy.

        Existing onsetDelay remains legacy sync-relative and is not relabeled.
        """
        from copy import copy, deepcopy
        from numbers import Integral, Real
        from .pglSerialize import pglSerialize

        def finite(value):
            return (
                not isinstance(value, (bool, np.bool_))
                and isinstance(value, Real)
                and np.isfinite(value)
            )

        if (
            isinstance(dataChannel, (bool, np.bool_))
            or not isinstance(dataChannel, Integral)
            or dataChannel < 0
        ):
            raise ValueError("dataChannel must be an explicit nonnegative column index.")
        for name, value in (
            ("minimumAmplitude", minimumAmplitude),
            ("baselineDuration", baselineDuration),
            ("searchAfter", searchAfter),
        ):
            if not finite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        if not finite(searchBefore) or searchBefore < 0:
            raise ValueError("searchBefore must be finite and nonnegative.")
        if not finite(thresholdFraction) or not 0 < thresholdFraction < 1:
            raise ValueError("thresholdFraction must lie strictly between zero and one.")
        if not isinstance(mappingId, str) or not mappingId:
            raise ValueError("Specify the mapping ID used for analysis.")

        trace = self.analogTraceData
        if trace is None or not callable(getattr(trace, "getSampleTiming", None)):
            raise ValueError("A trace supporting calibrated sample timing is required.")
        if not getattr(trace, "timing", None):
            raise ValueError("Legacy trace has no calibrated timing evidence.")

        samples = np.asarray(trace.data)
        if samples.ndim == 1:
            samples = samples.reshape(-1, 1)
        if (
            samples.ndim != 2 or samples.shape[0] != len(trace.time)
            or not 0 <= dataChannel < samples.shape[1]
        ):
            raise ValueError("Invalid samples × channels shape or channel index.")

        # Independent timing metadata, shared read-only sample arrays.
        # Never attach endpoint records by mutating the immutable raw trace.
        view = copy(trace)
        view.timing = deepcopy(trace.timing)
        records = {}
        for event in (
            list(view.timing.get("clockEvents", []))
            + list(self.clockCalibrationEvents)
        ):
            eventId = getattr(event, "eventId", None)
            if not isinstance(eventId, str) or not eventId:
                raise ValueError("Clock record lacks an identity.")
            previous = records.get(eventId)
            if previous is not None:
                if previous.toJSON(strict=True) != event.toJSON(strict=True):
                    raise ValueError("Conflicting clock records share an identity.")
            else:
                records[eventId] = deepcopy(event)
        view.timing["clockEvents"] = list(records.values())

        liveMappingId = view.timing["liveMappingId"]
        if mappingId not in records or liveMappingId not in records:
            raise ValueError("Requested or live mapping record is unavailable.")

        segment = view.timing["segment"]
        actualRate = segment["scanRate"]
        if not finite(actualRate) or actualRate <= 0:
            raise ValueError("Invalid actual scan rate.")
        relativeTime = np.asarray(trace.time)
        if (
            relativeTime.ndim != 1
            or not np.all(np.isfinite(relativeTime))
            or not np.allclose(
                relativeTime, np.arange(len(samples)) / actualRate,
                rtol=0, atol=1e-10,
            )
        ):
            raise ValueError("Relative sample times conflict with the recorded scan rate.")

        # This also checks retained mapping/calibration reference identities.
        origin = view.getSampleTiming(0, mappingId)
        hostSpacing = origin["sampleSpacingSeconds"]
        if not finite(hostSpacing) or hostSpacing <= 0:
            raise ValueError("Invalid mapped sample spacing.")
        hostTimes = origin["timestamp"] + np.arange(len(samples)) * hostSpacing

        frames = self.frameRecords
        required = ("repeatIndex", "frameIndex", "drawablePresented", "success")
        if any(name not in frames for name in required):
            raise ValueError("Required per-frame presentation records are missing.")
        arrays = {name: np.asarray(frames[name]) for name in required}
        if (
            any(array.ndim != 1 for array in arrays.values())
            or len({len(array) for array in arrays.values()}) != 1
        ):
            raise ValueError("Frame columns must be equal-length vectors.")
        for name in ("repeatIndex", "frameIndex"):
            array = arrays[name]
            if array.dtype.kind not in "iu" or np.any(array < 0):
                raise ValueError(f"{name} must contain nonnegative integer indices.")

        durations = list(self.stimulusDurationFrames)
        if (
            len(durations) != 4
            or any(
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Integral) or value < 0
                for value in durations
            )
            or durations[1] < 1
            or durations[2] + durations[3] < 1
        ):
            raise ValueError("Stimulus frame durations must include white and following black frames.")
        firstWhite = int(durations[0])
        firstBlack = int(durations[0] + durations[1])
        framesPerRepeat = sum(durations)

        validCount = int(view.timing["validSampleCount"])
        if not 0 <= validCount <= len(samples):
            raise ValueError("Invalid valid-sample prefix length.")

        config = {
            "dataChannel": int(dataChannel),
            "channelName": trace.channelNames[dataChannel],
            "minimumAmplitudeVolts": float(minimumAmplitude),
            "thresholdFraction": float(thresholdFraction),
            "baselineDurationSeconds": float(baselineDuration),
            "searchBeforeSeconds": float(searchBefore),
            "searchAfterSeconds": float(searchAfter),
            "baselineMethod": "medianBeforeSearchWindow",
            "amplitudeMethod": "maximumInSearchWindowMinusBaseline",
            "onsetMethod": "firstRisingThresholdCrossingLinearInterpolation",
            "interpolationAccuracyEstablished": False,
            "mappingId": mappingId,
            "liveMappingId": liveMappingId,
        }
        results = []

        for repeatIndex in range(self.numRepeats):
            result = {
                "repeatIndex": repeatIndex,
                "status": "excluded",
                "reason": None,
                "mappingId": mappingId,
                "liveMappingId": liveMappingId,
            }
            results.append(result)

            def exclude(reason):
                result["reason"] = reason

            rows = np.flatnonzero(arrays["repeatIndex"] == repeatIndex)
            # Preserve received frame order. Do not sort away duplicates/gaps.
            if (
                len(rows) != framesPerRepeat
                or not np.array_equal(
                    arrays["frameIndex"][rows], np.arange(framesPerRepeat)
                )
            ):
                exclude("missingDuplicateOrOutOfOrderFrameRecords")
                continue

            presented = arrays["drawablePresented"][rows]
            success = arrays["success"][rows]
            if presented.dtype.kind not in "iuf" or success.dtype.kind not in "iuf":
                exclude("unusablePresentationRecords")
                continue
            if not np.all(success == 1):
                exclude("unsuccessfulFrames")
                continue

            # Only the first white and first black frames' times are used. Other frames may
            # lack a time (NaN: it did not arrive; 0: macOS did not show the frame).
            frameOnset = float(presented[firstWhite])
            frameOffset = float(presented[firstBlack])
            if not np.isfinite(frameOnset) or not np.isfinite(frameOffset):
                exclude("missingPresentationTimeAtWhiteOrBlackFrame")
                continue
            if frameOnset <= 0 or frameOffset <= 0:
                exclude("whiteOrBlackFrameNotShown")
                continue
            known = presented[np.isfinite(presented) & (presented > 0)]
            if np.any(np.diff(known) <= 0):
                exclude("nonIncreasingPresentationTimes")
                continue

            result["framePresentationHostTime"] = frameOnset
            result["frameOffsetPresentationHostTime"] = frameOffset

            searchStart = frameOnset - searchBefore
            searchStop = min(frameOnset + searchAfter, frameOffset)
            baselineStart = searchStart - baselineDuration

            # Require recorded valid support through the requested windows.
            if (
                baselineStart < hostTimes[0]
                or searchStop > hostTimes[-1]
                or searchStop <= searchStart
            ):
                exclude("analysisWindowOutsideRecording")
                continue

            baselineIndices = np.flatnonzero(
                (hostTimes >= baselineStart) & (hostTimes < searchStart)
            )
            searchIndices = np.flatnonzero(
                (hostTimes >= searchStart) & (hostTimes < searchStop)
            )
            if len(baselineIndices) < 3 or len(searchIndices) < 3:
                exclude("insufficientSampleSupport")
                continue

            lastRequired = max(int(baselineIndices[-1]), int(searchIndices[-1]))
            if lastRequired >= validCount:
                exclude("analysisWindowTouchesInvalidTimeline")
                continue

            baselineValues = samples[baselineIndices, dataChannel]
            searchValues = samples[searchIndices, dataChannel]
            if (
                not np.all(np.isfinite(baselineValues))
                or not np.all(np.isfinite(searchValues))
                or np.any(baselineValues == -9999)
                or np.any(searchValues == -9999)
            ):
                exclude("nonfiniteOrMissingAnalogSamples")
                continue

            baseline = float(np.median(baselineValues))
            peak = float(np.max(searchValues))
            amplitude = peak - baseline
            result.update({
                "baselineVolts": baseline,
                "baselineStdVolts": float(np.std(baselineValues)),
                "peakVolts": peak,
                "amplitudeVolts": amplitude,
            })
            if amplitude < minimumAmplitude:
                exclude("insufficientSignalAmplitude")
                continue

            threshold = baseline + thresholdFraction * amplitude
            result["thresholdVolts"] = threshold
            if searchValues[0] >= threshold:
                exclude("signalAlreadyAboveThresholdAtSearchStart")
                continue

            candidates = np.flatnonzero(
                (searchValues[:-1] < threshold)
                & (searchValues[1:] >= threshold)
            )
            if not len(candidates):
                exclude("noSupportedRisingThresholdCrossing")
                continue

            pair = int(candidates[0])
            left = int(searchIndices[pair])
            right = int(searchIndices[pair + 1])
            if right != left + 1:
                exclude("nonAdjacentCrossingSamples")
                continue

            difference = float(samples[right, dataChannel] - samples[left, dataChannel])
            if difference <= 0:
                exclude("nonPositiveCrossingSlope")
                continue
            fraction = float((threshold - samples[left, dataChannel]) / difference)
            if not 0 <= fraction <= 1:
                exclude("unsupportedCrossingInterpolation")
                continue

            samplePosition = left + fraction

            # Cross-check: the photodiode should go dark when the black frame is shown, about as
            # long after its presentation time as it lit after the white frame's. A difference of
            # two frames or more means the presentation times do not match what was on screen.
            offsetDelay = None
            offsetIndices = np.flatnonzero(
                (hostTimes >= frameOffset - searchBefore)
                & (hostTimes < frameOffset + searchAfter)
                & (np.arange(len(hostTimes)) < validCount)
            )
            if len(offsetIndices) >= 3:
                offsetValues = samples[offsetIndices, dataChannel]
                falls = np.flatnonzero((offsetValues[:-1] >= threshold) & (offsetValues[1:] < threshold))
                if len(falls):
                    fallLeft = int(offsetIndices[falls[0]])
                    drop = float(samples[fallLeft, dataChannel] - samples[fallLeft + 1, dataChannel])
                    fallFraction = float((samples[fallLeft, dataChannel] - threshold) / drop) if drop > 0 else 0.0
                    offsetDelay = float(hostTimes[fallLeft] + fallFraction * hostSpacing - frameOffset)

            selected = view.getSampleTiming(samplePosition, mappingId)
            live = view.getSampleTiming(samplePosition, liveMappingId)
            leftTime = view.getSampleTiming(left, mappingId)
            rightTime = view.getSampleTiming(right, mappingId)

            if any(
                item["outsideObservationSpan"]
                for item in (selected, leftTime, rightTime)
            ):
                exclude("crossingOutsideSelectedCalibrationSpan")
                continue

            # Interval propagation, not RSS. This bounds the sampled threshold
            # location under the clock model—not detector/display physics.
            partialLower = (
                leftTime["timestamp"] + leftTime["clockErrorLowerSeconds"] - frameOnset
            )
            partialUpper = (
                rightTime["timestamp"] + rightTime["clockErrorUpperSeconds"] - frameOnset
            )
            result.update({
                "status": "valid",
                "reason": None,
                "samplePosition": float(samplePosition),
                "crossingSampleIndices": [left, right],
                "photodiodeOnsetHostTime": selected["timestamp"],
                "livePhotodiodeOnsetHostTime": live["timestamp"],
                "onsetDelaySeconds": selected["timestamp"] - frameOnset,
                "liveOnsetDelaySeconds": live["timestamp"] - frameOnset,
                "clockErrorIntervalSeconds": [
                    selected["clockErrorLowerSeconds"],
                    selected["clockErrorUpperSeconds"],
                ],
                "sampleSpacingSeconds": selected["sampleSpacingSeconds"],
                "sampleBracketDelaySeconds": [
                    leftTime["timestamp"] - frameOnset,
                    rightTime["timestamp"] - frameOnset,
                ],
                "partialClockAndSampleDelayIntervalSeconds": [
                    partialLower, partialUpper,
                ],
                "offsetDelaySeconds": offsetDelay,
                "totalTimingBoundAvailable": False,
            })

        valid = [result for result in results if result["status"] == "valid"]
        delays = [result["onsetDelaySeconds"] for result in valid]
        uncertainty = {
            "validRepeatCount": len(valid),
            "excludedRepeatCount": len(results) - len(valid),
            "meanDelaySeconds": float(np.mean(delays)) if delays else None,
            "acrossRepeatStdSeconds": (
                float(np.std(delays, ddof=1)) if len(delays) > 1 else None
            ),
            "sharedClockUncertaintyReducedByRepeatCount": False,
            "clockErrorEnvelopeSeconds": (
                [
                    min(result["clockErrorIntervalSeconds"][0] for result in valid),
                    max(result["clockErrorIntervalSeconds"][1] for result in valid),
                ] if valid else None
            ),
            "unknownContributions": [
                "withinRunNonlinearClockVariation",
                "hostTimestampUncertainty",
                "presentationTimestampUncertainty",
                "channelApertureUncertainty",
                "onsetDetectionNoiseAndModelError",
                "photodiodeAndAmplifierResponse",
            ],
            "presentationClockAssumption": "drawablePresentedInPGLHostClock",
            "totalTimingBoundAvailable": False,
        }

        # Commit derived results only; raw HDF5-backed fields remain unchanged.
        if self.onsetResults or self.analysisStatus != "notAnalyzed":
            self.onsetAnalysisHistory.append({
                "method": self.analysisMethod,
                "version": self.analysisVersion,
                "status": self.analysisStatus,
                "configuration": deepcopy(self.detectionConfiguration),
                "results": deepcopy(self.onsetResults),
                "uncertainty": deepcopy(self.timingUncertainty),
            })
        self.onsetResults = results
        self.detectionConfiguration = config
        self.timingUncertainty = uncertainty
        self.analysisMethod = "photodiodeThresholdRelativeToDrawablePresented"
        # version 2: only the first white and first black frames need presentation times
        self.analysisVersion = "2"
        self.analysisStatus = "complete" if valid else "noValidRepeats"
        self.timingEvidenceStatus = "conditionalCalibratedClock"
        return deepcopy(results)


    analysisFailure = Unicode("", help="Retained derived-analysis failure.")
    pendingSaveFailure = Unicode("", help="Retained final save failure.")
    temporalCleanupErrors = List(default_value=[], help="Owned-resource cleanup errors.")


    def printTemporalTimingReport(self):
        """Print retained analysis results without refitting or hardware access."""
        from collections import Counter
        from copy import deepcopy
        import numpy as np

        pglMessages.printHeader("Display temporal calibration")
        if self.analysisMethod != "photodiodeThresholdRelativeToDrawablePresented":
            print("Legacy sync-relative recording; presentation-relative latency unavailable.")
            print("Clock-alignment uncertainty is unavailable, not zero.")
            return {
                "method": self.analysisMethod,
                "presentationRelativeLatencyAvailable": False,
            }

        valid = [row for row in self.onsetResults if row.get("status") == "valid"]
        exclusions = Counter(
            row.get("reason", "unspecified")
            for row in self.onsetResults if row.get("status") != "valid"
        )
        summary = deepcopy(self.timingUncertainty)

        print(f"Analysis: {self.analysisStatus} | method version: {self.analysisVersion}")
        print(
            f"Repeats: {len(valid)} valid, "
            f"{len(self.onsetResults) - len(valid)} excluded"
        )

        if valid:
            delays = np.asarray([row["onsetDelaySeconds"] for row in valid])
            print(
                f"Display delay (median photodiode onset after recorded presentation): "
                f"{np.median(delays) * 1000:+.3f} ms; mean {np.mean(delays) * 1000:+.3f} ms"
            )
            if len(delays) > 1:
                print(
                    f"Across-repeat standard deviation: "
                    f"{np.std(delays, ddof=1) * 1000:.3f} ms"
                )
            else:
                print("Across-repeat standard deviation: unavailable (one valid repeat)")

            bounds = [
                min(row["clockErrorIntervalSeconds"][0] for row in valid),
                max(row["clockErrorIntervalSeconds"][1] for row in valid),
            ]
            print(
                "Envelope of onset-specific conditional clock errors: "
                f"[{bounds[0] * 1e6:+.1f}, {bounds[1] * 1e6:+.1f}] µs"
            )
            spacing = [row["sampleSpacingSeconds"] * 1e6 for row in valid]
            print(
                f"Analog sample spacing: {min(spacing):.2f}–"
                f"{max(spacing):.2f} µs"
            )

            # The photodiode should go dark about as long after the black frame's presentation
            # time as it lit after the white frame's (recordings analyzed before version 2 lack this).
            offsets = np.asarray([row["offsetDelaySeconds"] for row in valid if row.get("offsetDelaySeconds") is not None])
            if len(offsets):
                mismatch = np.mean(offsets) - np.mean(delays)
                print(
                    f"Photodiode offset relative to recorded black-frame presentation: "
                    f"{np.mean(offsets) * 1000:+.3f} ms (mean, n={len(offsets)})"
                )
                # display rise and fall times alone can differ by a few ms, so warn from two frames
                framePeriod = 1.0 / self.frameRate if self.frameRate else None
                if framePeriod is not None and abs(mismatch) >= 2 * framePeriod:
                    pglMessages.warning(
                        f"The photodiode's white phase lasted {mismatch * 1000:+.1f} ms longer than the recorded "
                        f"presentation times say (one frame is {framePeriod * 1000:.1f} ms). The presentation "
                        "times may not match what was on screen; check that mglMetal is current.",
                        level=1,
                    )
        else:
            print("Photodiode-to-presentation delay: unavailable.")

        criterion = self.detectionConfiguration
        fraction = criterion.get("thresholdFraction")
        if fraction is not None:
            print(
                f"Onset criterion: {fraction * 100:g}% of the measured "
                "baseline-to-peak excursion; adjacent-sample interpolation."
            )
        print(
            "Interpolation does not establish sub-sample accuracy. "
            "Shared clock uncertainty is not reduced by the repeat count."
        )
        for reason, count in sorted(exclusions.items()):
            print(f"Excluded: {reason} (n={count})")
        unknown = summary.get("unknownContributions", [])
        if unknown:
            print("Additional unknown contributions: " + ", ".join(unknown))
        print(
            "Presentation timestamps are assumed to share the PGL clock. "
            "No total worst-case latency accuracy is claimed."
        )
        return {
            "method": self.analysisMethod,
            "presentationRelativeLatencyAvailable": bool(valid),
            "summary": summary,
            "exclusions": dict(exclusions),
        }

    def plotPresentationLatency(self, fig=None):
        """
        Plot the photodiode recording and the onset results.

        Rows: the whole photodiode trace; each repeat's trace aligned to its recorded
        white-frame presentation, with their mean and the detected onsets; and each
        repeat's onset delay. Alignment uses the recorded presentation times and the
        selected clock mapping. No nominal-period alignment or new onset fit is applied.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        if self.analysisMethod != "photodiodeThresholdRelativeToDrawablePresented":
            raise ValueError("This recording has no presentation-relative analysis.")

        if fig is None:
            fig, axes = plt.subplots(3, 1, figsize=(12, 13))
        else:
            fig.clear()
            axes = fig.subplots(3, 1)

        traceColor = "tab:blue"
        valid = [row for row in self.onsetResults if row.get("status") == "valid"]
        trace = self.analogTraceData
        channel = self.detectionConfiguration.get("dataChannel", 0)

        # ================================================================
        # Row 1: the whole photodiode trace
        samples = None if trace is None else np.asarray(trace.data)
        if samples is not None and samples.ndim == 1:
            samples = samples.reshape(-1, 1)
        if samples is None or not len(samples) or not 0 <= channel < samples.shape[1]:
            axes[0].text(0.5, 0.5, "No photodiode recording", transform=axes[0].transAxes, ha="center", va="center")
        else:
            validCount = trace.timing.get("validSampleCount", len(samples)) if trace.timing else len(samples)
            count = min(len(samples), validCount)
            values = samples[:count, channel].astype(float, copy=True)
            values[(values == -9999) | ~np.isfinite(values)] = np.nan
            times = np.asarray(trace.time[:count], dtype=float)
            axes[0].plot(times, values, color=traceColor, linewidth=0.8)
            # mark each analyzed repeat's recorded white-frame presentation
            scanRate = 1.0 / (times[1] - times[0]) if count > 1 else None
            if scanRate and valid:
                frameTimes = [
                    (row["samplePosition"] - row["onsetDelaySeconds"] / row["sampleSpacingSeconds"]) / scanRate
                    for row in valid
                ]
                # one vertical line per repeat, drawn behind the trace; only the first is labeled for the legend
                for index, frameTime in enumerate(frameTimes):
                    axes[0].axvline(frameTime, color="black", linewidth=0.6, alpha=0.5, zorder=0,
                                    label="Recorded white-frame presentation" if index == 0 else None)
                axes[0].legend(fontsize=8, loc="upper right")
        channelName = trace.channelNames[channel] if trace is not None and channel < len(trace.channelNames) else ""
        axes[0].set(
            title=f"Photodiode recording ({channelName})",
            xlabel="Time from recording start (s)",
            ylabel="Photodiode signal (V)",
        )

        if not valid or samples is None:
            for axis in axes[1:]:
                axis.text(0.5, 0.5, "No valid presentation-relative onset results;\nsee the excluded reasons in the report",
                          transform=axis.transAxes, ha="center", va="center")
            return fig

        # ================================================================
        # Row 2: each repeat aligned to its recorded white-frame presentation
        validCount = trace.timing["validSampleCount"]
        indices = np.arange(min(len(samples), validCount))
        searchBefore = self.detectionConfiguration["searchBeforeSeconds"]
        searchAfter = self.detectionConfiguration["searchAfterSeconds"]
        # show the whole white phase and the fall after it
        offsets = [row.get("offsetDelaySeconds") for row in valid]
        falls = [
            row["frameOffsetPresentationHostTime"] - row["framePresentationHostTime"] + (delay if delay is not None else 0.0)
            for row, delay in zip(valid, offsets)
        ]
        windowStart = -searchBefore - 0.01
        windowEnd = max(searchAfter, max(falls) + 0.015)
        grid = np.arange(windowStart, windowEnd, 1e-4)
        aligned = []
        for index, row in enumerate(valid):
            # The retained affine mapping makes spacing constant. Center around
            # the saved crossing rather than materializing another host-time array.
            times = (
                row["photodiodeOnsetHostTime"] - row["framePresentationHostTime"]
                + (indices - row["samplePosition"]) * row["sampleSpacingSeconds"]
            )
            mask = (times >= windowStart) & (times <= windowEnd)
            values = samples[indices[mask], channel].astype(float, copy=True)
            values[(values == -9999) | ~np.isfinite(values)] = np.nan
            axes[1].plot(times[mask] * 1000, values, color=traceColor, alpha=0.25, linewidth=0.8,
                         label="Each repeat" if index == 0 else None)
            aligned.append(np.interp(grid, times[mask], values, left=np.nan, right=np.nan))
        # at the window edges some times have no repeat's samples: leave those NaN without warning
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            meanTrace = np.nanmean(aligned, axis=0)
        axes[1].plot(grid * 1000, meanTrace, color="black", linewidth=1.8, label=f"Mean of {len(valid)} repeats")
        axes[1].plot(
            [row["onsetDelaySeconds"] * 1000 for row in valid], [row["thresholdVolts"] for row in valid],
            "o", color="tab:green", markersize=4, label="Detected onset",
        )
        axes[1].axvline(0, color="black", linestyle="--", linewidth=1, label="Recorded white-frame presentation")
        axes[1].set(
            title="Photodiode traces aligned to the recorded white-frame presentation",
            xlabel="Time relative to white-frame presentation (ms)",
            ylabel="Photodiode signal (V)",
        )

        # ================================================================
        # Row 3: each repeat's onset delay
        repeatNumbers = np.asarray([row["repeatIndex"] + 1 for row in valid])
        delays = np.asarray([row["onsetDelaySeconds"] for row in valid])
        clockLower = np.asarray([row["clockErrorIntervalSeconds"][0] for row in valid])
        clockUpper = np.asarray([row["clockErrorIntervalSeconds"][1] for row in valid])
        for index, row in enumerate(valid):
            lower, upper = row["sampleBracketDelaySeconds"]
            axes[2].vlines(
                repeatNumbers[index], lower * 1000, upper * 1000,
                color="gray", linewidth=4, alpha=0.35,
                label="Samples either side of the onset" if index == 0 else None,
            )
        axes[2].errorbar(
            repeatNumbers, delays * 1000,
            yerr=np.vstack([-clockLower, clockUpper]) * 1000,
            fmt="o", capsize=3, color=traceColor,
            label="Onset delay ± clock alignment uncertainty",
        )
        stdText = (
            f"{np.std(delays, ddof=1) * 1000:.3f} ms"
            if len(delays) > 1 else "unavailable"
        )
        axes[2].set(
            title=(
                f"Display delay (median): {np.median(delays) * 1000:+.3f} ms | "
                f"Mean: {np.mean(delays) * 1000:+.3f} ms | SD: {stdText} | n={len(valid)}"
            ),
            xlabel="Repeat (number)",
            ylabel="Display delay (ms)",
        )
        for axis in axes:
            axis.grid(True, alpha=0.2)
        # legends inside, at the bottom right
        for axis in axes[1:]:
            axis.legend(fontsize=8, loc="lower right")
        fig.suptitle(f"{self.getDisplayName()} temporal calibration: {np.median(delays) * 1000:.3f} ms", fontsize=12)
        # just enough room between rows that titles clear the axis labels above them
        fig.tight_layout()
        return fig

    # ================================================================
    def print(self):
        """Print what the temporal calibration recorded (when, with what, at which frame rate) and how it was analyzed.

        A photodiode analysis also prints its timing report (printTemporalTimingReport).
        """
        when = f"{self.creationDateTime:%Y-%m-%d %H:%M:%S}" if self.creationDateTime is not None else "unknown date"
        pglMessages.printHeader(f"Temporal calibration {when}")
        pglMessages.print(f"Recorded: {when}" + (f" with {self.analogInputDescription}" if self.analogInputDescription else ""))
        if self.frameRate: pglMessages.print(f"Frame rate: {self.frameRate:g} Hz")
        if self.stimulusDurationFrames: pglMessages.print(f"Stimulus durations: {', '.join(str(frames) for frames in self.stimulusDurationFrames)} frames, {self.numRepeats} repeats each")
        pglMessages.print(f"Analysis: {self.analysisMethod} ({self.analysisStatus})")
        if self.analysisMethod == "photodiodeThresholdRelativeToDrawablePresented": self.printTemporalTimingReport()

    # ================================================================
    def getDisplayViews(self):
        """The views display(view=...) can show: the calibration, named with its date
        ("Calibration Dec 26, 2026"), and, if they were run, its temporal validations:
        "Validation" for one, or each with its date ("Validation Dec 26"), adding the time
        ("Validation Dec 26 22:42") when two share a date."""
        return [self._calibrationViewName()] + list(self._validationViews())

    # ================================================================
    def _calibrationViewName(self):
        """The calibration's view name, with its date (display(view="calibration") also shows it)."""
        when = self.creationDateTime
        return f"Calibration {when:%b} {when.day}, {when:%Y}" if when is not None else "Calibration"

    # the views of each kind of validation ((validationType, part), name), in the order listed: a movie validation's of
    # its parts (displayTemporalValidation's part), its sinusoid reconstruction and its frame timeline
    VALIDATION_VIEWS = ((("flash", None), "Validation"), (("sinusoid", None), "Sinusoid validation"), (("sinusoid", None), "Sinusoid reconstruction"),
                        (("movie", "flash"), "Movie flash validation"), (("movie", "sinusoid"), "Movie sinusoid validation"), (("movie", "sinusoid"), "Movie sinusoid reconstruction"),
                        (("movie", "frameRate"), "Movie frame rates"), (("movie", "timeline"), "Movie frame timeline"))

    # ================================================================
    def _validationViews(self):
        """Map each validation's view name to its validationID (see getDisplayViews): flash
        validations are "Validation" and sinusoid ones "Sinusoid validation", with their
        stimulus reconstructions "Sinusoid reconstruction"; movie validations have a view for
        each of their parts ("Movie flash validation", "Movie sinusoid validation" and its
        reconstruction, "Movie frame rates") and "Movie frame timeline" (VALIDATION_VIEWS). Each
        has the date (and the time, for ones that share a date) when there is more than one of a kind."""
        def viewName(base, validationID, detail):
            if detail is None: return base
            try: when = datetime.strptime(validationID, "%Y%m%d_%H%M%S")
            except (TypeError, ValueError): return f"{base} {validationID}"
            return f"{base} {when:%b} {when.day}" + {"date": "", "minute": f" {when:%H:%M}", "second": f" {when:%H:%M:%S}"}[detail]
        views = {}
        for kind, base in self.VALIDATION_VIEWS:
            validationIDs = [record.get("validationID") for record in (self.validations or []) if record.get("validationID") and record.get("validationType", "flash") == kind[0]
                             and (kind[1] is None or kind[1] == "timeline" or record.get(kind[1]))]
            if len(validationIDs) == 1:
                views[base] = validationIDs[0]
                continue
            # the date alone, or with the time for validations that share a date (or a minute)
            names = [viewName(base, validationID, "date") for validationID in validationIDs]
            for detail in ("minute", "second"):
                names = [viewName(base, validationID, detail) if names.count(name) > 1 else name for validationID, name in zip(validationIDs, names)]
            views.update(zip(names, validationIDs))
        # oldest first, whatever their kind (a validation's views in the order of VALIDATION_VIEWS)
        bases = [base for _, base in self.VALIDATION_VIEWS]
        return dict(sorted(views.items(), key=lambda item: (item[1], next(index for index, base in enumerate(bases) if item[0].startswith(base)))))

    # ================================================================
    def _validationViewPart(self, view):
        """What a validation view (see _validationViews) shows: (reconstruction, part) for displayTemporalValidation."""
        base = max((base for _, base in self.VALIDATION_VIEWS if view.startswith(base)), key=len, default="")
        kind = next(kind for kind, name in self.VALIDATION_VIEWS if name == base) if base else ("flash", None)
        return base.endswith("reconstruction"), kind[1]

    # ================================================================
    def display(self, fig=None, view="calibration"):
        """Select the display appropriate to the recording's analysis provenance.

        view: "calibration" (default) or one of the views getDisplayViews() lists: the
        calibration ("Calibration Dec 26, 2026"), a temporal validation or a sinusoid
        validation's stimulus reconstruction (see displayTemporalValidation).
        """
        if view not in ("calibration", self._calibrationViewName()):
            validationID = self._validationViews().get(view)
            if validationID is None:
                pglMessages.warning(f"No {view} to display for this temporal calibration. Views available: {', '.join(self.getDisplayViews())}")
                return None
            reconstruction, part = self._validationViewPart(view)
            return self.displayTemporalValidation(validationID, fig=fig, reconstruction=reconstruction, part=part)
        if self.analysisMethod == "photodiodeThresholdRelativeToDrawablePresented":
            self.printTemporalTimingReport()
            return self.plotPresentationLatency(fig=fig)
        return self._displayLegacyTemporal(fig=fig)




        
# Calibration settings, subclass of pglSettings to inherit load/save functionality
class pglDisplayLuminanceCalibrationData(pglTraitSettings):
    
    settingsName = Unicode("Default", help="Settings name used to open display")
    displayInfo = Dict(help="Display information at time of calibration")
    settings = Instance(pglSettings, allow_none=True, help="Settings used during calibration") 
    metalInfo = Dict(help="PGL info including display info such as UUID, serial number, and other information at time of calibration")   
    gammaTableSize = Int(-1, help="Size of the gamma table at time of calibration")
    gammaTable = Tuple(Instance(np.ndarray), Instance(np.ndarray), Instance(np.ndarray), allow_none=True, help="Gamma table at time of calibration")
    creationDateTime = Instance(datetime, default_value=datetime.now(), help="Date and time of calibration creation")
    nRepeats = Int(4, help="Number of repeats per calibration value")
    nSteps = Int(128, help="Number of steps in the calibration")
    initValues = Instance(np.ndarray, allow_none=True, help="Initial display values used in calibration, if any, used for finding min and max values")
    initMeasurements = Instance(np.ndarray, allow_none=True, help="Measured luminance values corresponding to initValues calibration")
    calibrationValues = Instance(np.ndarray, allow_none=True, help="Display values used in calibration")
    calibrationMeasurements = Instance(np.ndarray, allow_none=True, help="Measured luminance values from calibration")
    initChromaticity = Instance(np.ndarray, allow_none=True, help="CIE 1931 x,y (n x 2) measured with initMeasurements, NaN where the device does not report chromaticity")
    calibrationChromaticity = Instance(np.ndarray, allow_none=True, help="CIE 1931 x,y (n x 2) measured with calibrationMeasurements, NaN where the device does not report chromaticity")
    minLuminance = Float(-1.0, help="Minimum measured luminance from calibration")
    maxLuminance = Float(-1.0, help="Maximum measured luminance from calibration")
    gamma = Float(0.0, help="If not 0 then this is a validation run trying to achieve this gamma - i.e. 1.0 = linear")
    units = Unicode("cd/m2", help="Units that were used for measurement")
    deviceDescription = Unicode("Unknown", help="Desciption of measurement device")
    trimThreshold = Float(allow_none=True, default_value=None, help="Threshold to trim flat portions of curves when computing inverse, value of 1 means trim at either end of curve if the values are not increasing by more than 1/nSteps. Defaults to None, try values of less than one and see them with display")
    bitDepthValidation = List(help="Results of pglDisplayCalibration.validateBitDepth, one entry per frame buffer bit depth tested: luminance measured in steps of one 10-bit level")
    extrapolateLowLuminance = Bool(True, help="If the device could not measure the lowest display values, extrapolate the luminance curve down to display value 0 (fitting luminance = black + b * value^gamma to the lowest measurements) so the inverse table covers the full range. If False, the inverse table starts at the lowest measured value, so black is shown at that luminance")
    def getDisplayName(self):
        '''
        Get the display name associated with this data
        '''
        return self.displayInfo.get("DisplayName",self.settingsName)
    
    def getUUID(self):
        '''
        Get the UUID associated with this data
        '''
        return self.metalInfo.get("display.uuid","Unknown")

    # ================================================================
    def getColorManagement(self):
        '''
        Color management the calibration was measured with: "pgl" (frames not converted by
        macOS) or "macOS" (frames converted by ColorSync from sRGB to the display's profile,
        which includes every calibration made before pgl could turn that off)
        '''
        return "pgl" if (self.metalInfo or {}).get("view.colorSpace") == "none" else "macOS"
        
        
    def save(self, filename=None, filepath=None):
        '''
        save
        
        Args:
            filename: If none defaults to calibration.json
            filepath: If none defaults to calibrationDir / display name / data
        '''
        # get a filepath
        if filepath is None:
            filepath = pglSettingsManager.getDisplayLuminanceCalibrationDir(displaySettings=self.settings.displays[0], newCalibration=True)
        
        # get the filename
        if filename is None:
            filename = "calibration"

        pglMessages.print(filepath / filename)
        # call parent to save
        super().save(filepath / filename)
    
    @classmethod
    def load(cls, displayName, filename=None, filepath=None, date=None):
        '''
        load
        
        Args:
            displayName: displayName to load
            filename: If none defaults to calibration.json
            filepath: If none defaults to calibrationDir / display name / data
        '''
        # get a filepath
        if filepath is None:
            filepath = pglDisplayCalibration.chooseCalibrationFilepath(displayName, date=date, calibrationType="luminance")
            if filepath is None: return
        # accept a string path as well as a Path
        filepath = Path(filepath).expanduser()
        # get the filename
        if filename is None:
            filename = "calibration.json"
        
        pglMessages.print(f"Loading {filepath / filename}")

        # call super load to instantiate the object and load it
        calibration = super(pglDisplayLuminanceCalibrationData, cls).load(filepath / filename)

        # remember the directory, where the gamma validations saved with it are (see getValidation)
        if calibration is not None: calibration._filepath = Path(filepath)
        return calibration

    # ================================================================
    # Validations saved with the calibration
    # ================================================================
    # files the gamma validations are saved in (by pglDisplayCalibration.saveLuminanceCalibration)
    validationFilenames = ("validation.json", "gammaValidation.json")

    # ================================================================
    def getValidation(self, gamma):
        '''
        The gamma validation saved with this calibration: a luminance calibration measured
        with the inverse gamma table for that gamma (see pglDisplayCalibration.validateLuminance).

        Args:
            gamma (float): the gamma validated, e.g. 1.0 or 2.2

        Returns:
            pglDisplayLuminanceCalibrationData or None if that gamma was not validated
            (or the calibration was not loaded from a directory)
        '''
        return self._getValidations().get(float(gamma))

    # ================================================================
    def getValidationGammas(self):
        '''
        The gammas validated for this calibration (list of float, e.g. [1.0, 2.2])
        '''
        return sorted(self._getValidations())

    # ================================================================
    def _getValidations(self):
        '''
        Load (once) the gamma validations saved in this calibration's directory, by gamma
        '''
        validations = self.__dict__.get("_validations")
        if validations is not None: return validations
        validations = {}
        filepath = self.__dict__.get("_filepath")
        for filename in self.validationFilenames if filepath is not None else ():
            if not (filepath / filename).is_file(): continue
            try:
                validation = super(pglDisplayLuminanceCalibrationData, type(self)).load(filepath / filename)
            except Exception as error:
                pglMessages.warning(f"Could not load the gamma validation {filepath / filename}: {error}", level=1)
                continue
            if validation is not None and validation.gamma: validations[float(validation.gamma)] = validation
        self._validations = validations
        return validations

    # ================================================================
    def getDisplayViews(self):
        '''
        The views display(view=...) can show for this calibration: "calibration" and, if they
        were run, "gamma 1.0 validation" (etc. for each validated gamma) and "bit depth"
        '''
        # gamma shown as 1.0, 2.2 (or 1.25)
        views = ["calibration"] + [f"gamma {gamma:g}{'.0' if gamma == int(gamma) else ''} validation" for gamma in self.getValidationGammas()]
        if self.bitDepthValidation: views.append("bit depth")
        return views
    
    @classmethod
    def loadMatlab(cls, filename):
        '''
        load a calibration from mgl Matlab file
        
        Args:
            filename: The filename of the .mat calibration file
        '''
        try:
            from scipy.io import loadmat
            matData = loadmat(filename, squeeze_me=True, struct_as_record=False)
        except Exception as loadError:
            pglMessages.warning(f"Failed to load {filename}: {loadError}")
            return None

        # check for calib strcuture
        calib = matData.get('calib', None)
        if calib is None:
            pglMessages.warning(f"Could not find calib structure in: {filename}")
            return None
        
        # instantiate the class
        c = cls()
        
        # get creation time
        try:
            c.creationDateTime = datetime.strptime(calib.date, '%d-%b-%Y %H:%M:%S')
        except (AttributeError, ValueError) as dateError:
            pglMessages.warning(f"Could not parse date: {dateError}")
            c.creationDateTime = None
            
        # set num repeats, because we only have the stored median value, always set to 1
        c.nRepeats = 1
        
        try:
            c.calibrationValues = np.array(calib.uncorrected.outputValues).T
            c.calibrationMeasurements = np.array(calib.uncorrected.luminance).T
            c.nSteps = len(c.calibrationValues)
        except (AttributeError, ValueError) as e:
            pglMessages.warning(f"Could not parse calibration: {e}")
            return None
        
        # get min and max luminance
        c.minLuminance = np.min(c.calibrationMeasurements)
        c.maxLuminance = np.max(c.calibrationMeasurements)

        # get the monitor ID and set as DisplayName  
        try:
            c.displayInfo["DisplayName"] = calib.monitor.ID
        except (AttributeError, ValueError) as e:
            pglMessages.warning(f"Could not parse monitor ID: {e}")
            
        c.deviceDescription = "Import from matlab"
        return(c,calib) 
    
    def attachSettings(self, settingsName):
        '''
        attach settings to the data (useful for import from matlab)
        
        Args:
            pgl: pgl instance
            settingsName: name of settings to attach to these data
        '''
           
        # set information
        self.settingsName = settingsName
        self.settings = pglSettingsManager.getSettings(settingsName)
        
         
    def print(self, verbose=False):
        '''
        print the calibration data in a readable format.
        
        Args:
            verbose (bool): If True, print detailed information.
        '''   
        pglMessages.printHeader()
        pglMessages.print (f"Calibration Data for settings: {self.settingsName}")
        if self.gammaTableSize > 0:
            pglMessages.print (f"Gamma Table Size: {self.gammaTableSize}")
        pglMessages.print (f"Creation Date and Time: {self.creationDateTime}")
        pglMessages.print (f"Color management: {self.getColorManagement()}")
        pglMessages.print (f"Number of Repeats: {self.nRepeats} number of Steps: {self.nSteps}")
        white = self.getWhiteChromaticity()
        if white: pglMessages.print (f"Gray chromaticity (median of top half of range): x={white[0]:.4f} y={white[1]:.4f}")
        extrapolation = self.getLowLuminanceExtrapolation()
        if extrapolation is not None:
            pglMessages.print (f"Lowest measured: display value {extrapolation['minValue']:.4f} = {extrapolation['minLuminance']:.4g} {self.units}; below that extrapolated with gamma {extrapolation['gamma']:.2f} to black = {extrapolation['black']:.4g} {self.units}")
        if verbose:
            values, measurements, minMeasurements, maxMeasurements = self.getMedianMeasurements()
            for iStep in range(self.nSteps):
                pglMessages.print(f"Step {iStep:3d}/{self.nSteps}: {values[iStep]:<5.3f} = median: {measurements[iStep]:<7.3f} (min: {minMeasurements[iStep]:<7.3f}, max: {maxMeasurements[iStep]:<7.3f}, percent difference: {((maxMeasurements[iStep]-minMeasurements[iStep])/measurements[iStep]*100):<5.3f}%)")
            # compute max difference between max and min in percentage
            maxDiff = np.max(np.abs(maxMeasurements - minMeasurements)/measurements * 100)
            pglMessages.print(f"Maximum difference between max and min measurements: {maxDiff:.3f}%")
        if verbose > 1:
            super().print()
            
    def displayInverse(self, gamma=1.0, fig=None):
        '''
        display a graph of the inverse table
        
        Args:
            gamma (float): Gamma to achieve (default 1.0)
            fig (matplotlib.fig, optional): If provided, plots into this figure
        '''
        # use the passed-in axis, or create a new figure/axis if none given
        if fig is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        else:
            ax = fig.add_subplot(111)

        inverseTable = self.calculateInverseGamma(gamma=gamma, gammaTableSize=1024, trimThreshold=self.trimThreshold)
        values = np.linspace(0, 1, 1024)
        ax.plot(values, inverseTable[0], 'o--', label='Median', color='green', markeredgecolor='green', markersize=2)

        ax.legend()
        ax.set_xlabel("Display value\n(normalized 0-1)")
        ax.set_ylabel(f"Table value\n(normalized 0-1)")
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        ax.set_title(f"{self.getDisplayName()} UUID: {self.getUUID()}\n{self.deviceDescription}: {self.creationDateTime}\nnRepeats: {self.nRepeats} nSteps: {self.nSteps} min = {self.minLuminance:.2f}, max = {self.maxLuminance:.2f}\nInverse table for gamma: {gamma if gamma is not None else 'N/A'}")

        ax.grid(True)

        plt.show()        
        
    def display(self, gamma=None, fig=None, view="calibration", black=None):
        '''
        display graph of calibration data
        Args:
            gamma (float, optional): If provided, display the ideal gamma curve (1.0 or 2.2 or whatever) for comparison.
            black (float, optional): for a validation, the luminance the inverse gamma table targets at display
                value 0 (getBlackLuminance() of the calibration it was made from), where the ideal curve starts.
                Defaults to this data's lowest measured luminance, which is too high when the lowest values
                could not be measured.
            fig (matplotlib.fig, optional): If provided, plot into this figure instead of creating a new figure.
            view (str, optional): what to show, one of getDisplayViews(): "calibration" (default),
                "gamma 1.0 validation" (etc. for each validated gamma) or "bit depth"

        Example:
            calibration = displaySettings.getLuminanceCalibration()
            calibration.getDisplayViews()
            calibration.display(view="gamma 2.2 validation")
        '''
        # the validations saved with the calibration
        if view == "bit depth":
            self.displayBitDepthValidation(fig=fig)
            return
        if view != "calibration":
            match = re.fullmatch(r"gamma (\S+) validation", str(view))
            validation = self.getValidation(float(match.group(1))) if match else None
            if validation is None:
                pglMessages.warning(f"No {view} to display for this calibration. Views available: {', '.join(self.getDisplayViews())}")
                return
            validation.display(gamma=validation.gamma, fig=fig, black=self.getBlackLuminance())
            return

        if self.calibrationValues is None or self.calibrationMeasurements is None:
            pglMessages.message("No calibration data to display.")
            return

        # set the ideal gamma if we have one saved
        if gamma is None and self.gamma != 0:
            gamma = self.gamma

        # a validation shows the inverse gamma table it was measured with on the right; a
        # calibration with chromaticity shows the CIE diagram and x,y by display value there
        showTable = self.gamma != 0 and self.gammaTable is not None
        hasChromaticity = self.hasChromaticity() and not showTable

        # use the passed-in figure, or create a new one if none given
        if fig is None: fig = plt.figure(figsize=(14, 7) if (hasChromaticity or showTable) else (10, 6))
        if hasChromaticity:
            grid = fig.add_gridspec(3, 2, width_ratios=[1.3, 1], height_ratios=[1.2, 1.2, 1])
            ax = fig.add_subplot(grid[:, 0])
        elif showTable:
            grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])
            ax = fig.add_subplot(grid[0, 0])
        else:
            ax = fig.add_subplot(111)
        # plot raw data points
        ax.plot(self.calibrationValues, self.calibrationMeasurements, '.')

        # plot median
        values, measurements, minMeasurements, maxMeasurements = self.getMedianMeasurements()
        if gamma is not None:
            # plot points without line
            ax.plot(values, measurements, 'o', label='Median', color='black', markeredgecolor='white', markersize=8)
            # plot ideal gamma curve, from black at display value 0 to white at 1
            if black is None: black = self.minLuminance
            idealValues = np.linspace(0, 1, 101)
            idealMeasurements = np.power(idealValues, gamma) * (self.maxLuminance - black) + black
            ax.plot(idealValues, idealMeasurements, 'r--', label=f'Ideal Gamma {gamma}')
        else:
            ax.plot(values, measurements, 'o-', label='Median', color='black', markeredgecolor='white', markersize=8)
            
        # extrapolation below the lowest measurable value
        extrapolation = self.getLowLuminanceExtrapolation()
        if extrapolation is not None:
            ax.plot(np.append(extrapolation["values"], extrapolation["minValue"]), np.append(extrapolation["luminance"], extrapolation["minLuminance"]), "--", color="gray", label=f"extrapolated (gamma {extrapolation['gamma']:.2f})")

        if self.trimThreshold:
            (trimX, trimY) = self.trimFlatRegions(x=values,y=measurements,trimThreshold=self.trimThreshold)
            # plot vertical lines at trimThreshold values
            ax.axvline(x=trimX[0], color='red', linestyle='--', label='trim border for inverese')
            ax.axvline(x=trimX[-1], color='red', linestyle='--', label='trim border for inverese')
            
            
        ax.legend()
        # a validation's values go through its gamma table, so they are gray levels, not display values
        ax.set_xlabel("Gray level\n(normalized 0-1)" if self.gamma != 0 else "Display value\n(normalized 0-1)")
        ax.set_ylabel(f"Measured luminance\n({self.units})")

        if gamma is None:
            ax.set_title(f"{self.getDisplayName()} UUID: {self.getUUID()}\n{self.deviceDescription}: {self.creationDateTime}\nnRepeats: {self.nRepeats} nSteps: {self.nSteps} min = {self.minLuminance:.2f}, max = {self.maxLuminance:.2f}\nCalibration data")
        else:
            ax.set_title(f"{self.getDisplayName()} UUID: {self.getUUID()}\n{self.deviceDescription}: {self.creationDateTime}\nnRepeats: {self.nRepeats} nSteps: {self.nSteps} min = {self.minLuminance:.2f}, max = {self.maxLuminance:.2f}\nValidation for gamma: {gamma if gamma is not None else 'N/A'}")

        ax.grid(True)

        if hasChromaticity:
            self.displayChromaticity(fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1]), fig.add_subplot(grid[2, 1]))
        if showTable:
            self.displayGammaTable(fig.add_subplot(grid[0, 1]))
        if (hasChromaticity or showTable) and fig.get_layout_engine() is None: fig.set_layout_engine("constrained")

        plt.show()

    # ================================================================
    def displayGammaTable(self, ax=None):
        '''
        Plot the gamma table this data was measured with: for a validation, the inverse
        gamma table that should make the display follow its gamma. Each gray level
        measured is marked, at the display value the table sent to the display for it.

        Args:
            ax (matplotlib axis, optional): axis to draw into; a new figure if None
        '''
        if self.gammaTable is None:
            pglMessages.message("No gamma table to display.")
            return
        if ax is None: ax = plt.figure(figsize=(6, 6)).add_subplot(111)
        table = np.asarray(self.gammaTable[0], dtype=float)
        entries = np.linspace(0, 1, len(table))
        ax.plot([0, 1], [0, 1], ":", color="gray", linewidth=1, label="identity (no correction)")
        ax.plot(entries, table, "-", color="black", linewidth=1.5, label="gamma table")
        # gray levels measured, where they went through the table (open if they could not be measured)
        if self.calibrationValues is not None:
            values, measurements, _, _ = self.getMedianMeasurements()
            sent, measured = np.interp(values, entries, table), np.isfinite(measurements)
            ax.plot(values[measured], sent[measured], "o", color="black", markeredgecolor="white", markersize=7, label="gray levels measured")
            if not np.all(measured): ax.plot(values[~measured], sent[~measured], "o", markerfacecolor="none", markeredgecolor="black", markersize=7, label="not measurable")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Gray level\n(normalized 0-1)")
        ax.set_ylabel("Display value sent\n(normalized 0-1)")
        title = f"Inverse gamma table for gamma {self.gamma:g}{'.0' if self.gamma == int(self.gamma) else ''}" if self.gamma else "Gamma table"
        ax.set_title(f"{title} ({len(table)} entries)", fontsize=10)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True)        

    # ================================================================
    def getBitDepthValidation(self, bitDepth):
        '''
        The latest pglDisplayCalibration.validateBitDepth result for one frame buffer bit depth.

        Args:
            bitDepth (str): colorBitDepth setting, e.g. "10 bit"

        Returns:
            dict or None: the result (its "behavesLike" is "finer than 8 bit", "8 bit" or
            "too noisy to tell"), or None if that bit depth has not been validated
        '''
        results = [r for r in self.bitDepthValidation if r.get("bitDepth") == bitDepth]
        return results[-1] if results else None

    # ================================================================
    def displayBitDepthValidation(self, validationID=None, fig=None):
        '''
        Plot the results of pglDisplayCalibration.validateBitDepth saved with this calibration.

        Args:
            validationID (str, optional): which validation to show; defaults to the latest
            fig (matplotlib.figure, optional): figure to plot into
        '''
        if not self.bitDepthValidation:
            pglMessages.warning("No bit depth validation to display. Run pglDisplayCalibration.validateBitDepth first.")
            return
        if validationID is None: validationID = self.bitDepthValidation[-1].get("validationID")
        results = [r for r in self.bitDepthValidation if r.get("validationID") == validationID]
        self.plotBitDepthValidation(results, fig=fig, title=f"Bit depth: {self.getDisplayName()}")

    # ================================================================
    @staticmethod
    def plotBitDepthValidation(results, fig=None, title="Bit depth"):
        '''
        Print and plot bit depth results (from pglDisplayCalibration.validateBitDepth): one
        panel per frame buffer bit depth, with luminance against gray level in 10-bit steps,
        each measurement (gray), the median and its standard error, a straight line (every
        10-bit level shown) and an 8-bit staircase (levels rounded to 8 bits). The fit that
        matches better (smaller rms error) is solid, the other dashed.

        Args:
            results (list of dict): results from validateBitDepth
            fig (matplotlib.figure, optional): figure to plot into
            title (str): figure title
        '''
        if not results: return
        # table
        pglMessages.printHeader(f"{title} ({results[0].get('validationID', '')})")
        for r in results:
            pglMessages.print(f"{r['bitDepth']}: {r['behavesLike']}. rms from a straight line {r['rmsLine']:.4g}, from an 8-bit staircase {r['rmsStaircase']:.4g}")

        # categorical colors in fixed order, gray for single measurements
        seriesColors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
        faint, grid = "#888888", "#e6e6e6"
        if fig is None: fig = plt.figure(figsize=(6 * len(results), 4.8))
        axes = np.atleast_1d(fig.subplots(1, len(results), sharey=True))
        for iResult, (ax, r) in enumerate(zip(axes, results)):
            color = seriesColors[iResult % len(seriesColors)]
            values, luminance = np.array(r["values"]), np.array(r["luminance"], dtype=float)
            level = np.round(values * 1023).astype(int)
            ax.grid(color=grid, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"): ax.spines[side].set_visible(False)
            # each measurement, then median and standard error, then the two fits
            for row in luminance: measurements = ax.scatter(level, row, s=8, color=faint, alpha=0.5, linewidths=0, label="measurement")
            median = ax.errorbar(level, r["median"], yerr=r["se"], fmt="o", color=color, markersize=6, capsize=0, linewidth=1.2, zorder=3, label="median and standard error")
            # the better fit (smaller rms error; the line if the staircase could not be fit) solid, the other dashed
            lineIsBetter = not (r["rmsStaircase"] < r["rmsLine"])
            lineStyle, stairStyle = ("-", "--") if lineIsBetter else ("--", "-")
            line, = ax.plot(level, np.polyval(r["line"], values), color=color, linewidth=1.5 if lineIsBetter else 1, linestyle=lineStyle, label="straight line" + (" (better fit)" if lineIsBetter else ""))
            staircase, = ax.step(level, np.polyval(r["staircase"], np.round(values * 255) / 255), where="mid", color=color, linewidth=1 if lineIsBetter else 1.5, linestyle=stairStyle, label="8-bit staircase" + ("" if lineIsBetter else " (better fit)"))
            # one legend: the fits, then the points
            ax.legend(handles=[line, staircase, measurements, median], loc="upper left", frameon=False, fontsize=8)
            # bit depth setting with its frame buffer pixel format, e.g. 10 bit (bgr10a2Unorm)
            pixelFormat = pglBase.colorBitDepths.get(r["bitDepth"], (None, None))[1]
            ax.set_title(f"{r['bitDepth']} ({pixelFormat})" if pixelFormat else r["bitDepth"], fontsize=10)
            ax.set_xlabel("Gray level\n(normalized 0-1)")
            # ticks every 4 levels (one 8-bit level), starting from the first level
            ax.set_xticks(np.arange(level.min(), level.max() + 1, 4))
        axes[0].set_ylabel(f"Luminance ({results[0].get('units', '')})")

        fig.suptitle(title)
        fig.tight_layout()
        plt.show()

    # ================================================================
    def hasChromaticity(self):
        '''
        True if the measurement device reported CIE x,y for the calibration measurements
        '''
        return self.calibrationChromaticity is not None and len(self.calibrationChromaticity) > 0 and bool(np.any(np.isfinite(self.calibrationChromaticity)))

    # ================================================================
    def getMedianChromaticity(self):
        '''
        Median CIE x,y of the measurements at each calibration step.

        Returns:
            np.ndarray: nSteps x 2 (x, y), NaN where the device gave no chromaticity, or None without chromaticity
        '''
        if not self.hasChromaticity(): return None
        chromaticity = np.full((self.nSteps, 2), np.nan)
        for iStep in range(self.nSteps):
            stepValues = self.calibrationChromaticity[iStep*self.nRepeats:(iStep+1)*self.nRepeats]
            valid = stepValues[np.all(np.isfinite(stepValues), axis=1)]
            if len(valid): chromaticity[iStep] = np.median(valid, axis=0)
        return chromaticity

    # ================================================================
    def getWhiteChromaticity(self, minFraction=0.5):
        '''
        Median CIE x,y of the gray levels in the top part of the luminance range,
        where the measurement is most reliable.

        Args:
            minFraction (float): use steps whose luminance is above this fraction of the range
        Returns:
            tuple: (x, y), or None without chromaticity
        '''
        chromaticity = self.getMedianChromaticity()
        if chromaticity is None: return None
        _, measurements, _, _ = self.getMedianMeasurements()
        threshold = self.minLuminance + minFraction * (self.maxLuminance - self.minLuminance)
        use = (measurements >= threshold) & np.all(np.isfinite(chromaticity), axis=1)
        if not np.any(use): return None
        return tuple(np.median(chromaticity[use], axis=0))

    # ================================================================
    def displayChromaticity(self, axDiagram=None, axZoom=None, axProfile=None):
        '''
        Plot the CIE x,y of each gray level on the full chromaticity diagram, on a
        diagram zoomed in on the gray levels, and x and y as a function of display value.
        On the diagrams, gray levels next to each other in luminance are joined by a line.

        Args:
            axDiagram, axZoom, axProfile (matplotlib axis, optional): axes to draw into; a new figure if all are None
        '''
        chromaticity = self.getMedianChromaticity()
        if chromaticity is None:
            pglMessages.message("No chromaticity data to display.")
            return
        if axDiagram is None and axZoom is None and axProfile is None:
            fig = plt.figure(figsize=(6, 12), layout="constrained")
            axDiagram, axZoom, axProfile = (fig.add_subplot(3, 1, i) for i in (1, 2, 3))
        values, measurements, _, _ = self.getMedianMeasurements()
        valid = np.all(np.isfinite(chromaticity), axis=1)
        white = self.getWhiteChromaticity()
        whiteText = f"x={white[0]:.4f} y={white[1]:.4f}" if white else "no reliable measurements"

        # gray levels in order of luminance, so neighbors can be joined
        order = np.where(valid)[0][np.argsort(measurements[valid], kind="stable")]
        def plotGrayLevels(ax):
            pglDisplaySpectralCalibrationData.plotChromaticityDiagram(ax)
            ax.plot(chromaticity[order, 0], chromaticity[order, 1], "-", color="k", linewidth=0.6, zorder=3)
            ax.plot(chromaticity[order, 0], chromaticity[order, 1], "o", markersize=4, markerfacecolor="k", markeredgecolor="w", markeredgewidth=0.5, zorder=4)

        # full diagram
        if axDiagram is not None:
            plotGrayLevels(axDiagram)
            axDiagram.set_title(f"Gray chromaticity: {whiteText}", fontsize=9)

        # zoomed in on the gray levels and D65, since they are close together
        if axZoom is not None:
            plotGrayLevels(axZoom)
            xy = np.vstack([chromaticity[valid], [[0.3127, 0.3290]]])
            center = (xy.min(axis=0) + xy.max(axis=0)) / 2
            halfWidth = max(0.03, 0.6 * np.max(xy.max(axis=0) - xy.min(axis=0)))
            axZoom.set_xlim(center[0] - halfWidth, center[0] + halfWidth)
            axZoom.set_ylim(center[1] - halfWidth, center[1] + halfWidth)
            axZoom.annotate("D65", (0.3127, 0.3290), textcoords="offset points", xytext=(6, 4), fontsize=7)
            axZoom.set_title("Gray chromaticity (zoomed, + is D65)", fontsize=9)

        # x and y by display value, with each repeat and the median
        if axProfile is not None:
            repeatValues = self.calibrationValues[:len(self.calibrationChromaticity)]
            for i, (name, color) in enumerate((("x", "tab:red"), ("y", "tab:green"))):
                axProfile.plot(repeatValues, self.calibrationChromaticity[:, i], ".", color=color, alpha=0.3, markersize=3)
                axProfile.plot(values[valid], chromaticity[valid, i], "o-", color=color, markersize=3, label=name)
                if white: axProfile.axhline(white[i], color=color, linestyle="--", linewidth=0.8)
            axProfile.set_xlabel("Display value\n(normalized 0-1)")
            axProfile.set_ylabel("CIE 1931 chromaticity x, y")
            axProfile.legend(fontsize=7)
            axProfile.grid(True, alpha=0.3)
            axProfile.set_title("x,y by gray level (dashed: top-half median)", fontsize=9)
        
    def appendValue(self, value, mode="calibration"):
        '''
        Append a calibration value.
        
        Args:
            value (float): The display value to append.
            mode (str): "init" to append to initial values, "calibration" to append to calibration values.
        '''
        if mode == "init":
            if self.initValues is None:
                self.initValues = np.array([value])
            else:
                self.initValues = np.append(self.initValues, value)
        else:
            if self.calibrationValues is None:
                self.calibrationValues = np.array([value])
            else:
                self.calibrationValues = np.append(self.calibrationValues, value)

    def getValues(self, startIndex, endIndex=None, mode="calibration"):
        '''
        Get calibration value(s).
        
        Args:
            index (int or slice): Index or slice of values to get.
            mode (str): "init" to get from initial values, "calibration" to get from calibration values.
            
        Returns:
            float or np.ndarray: The requested calibration value(s).
        '''
        if mode == "init":
            if self.initValues is None:
                return None
            if endIndex is None:
                return self.initValues[startIndex]
            else:                
                return self.initValues[startIndex:endIndex]
        else:
            if self.calibrationValues is None:
                return None
            if endIndex is None:
                return self.calibrationValues[startIndex]
            else:
                return self.calibrationValues[startIndex:endIndex]
            
    def getMedianMeasurements(self):
        '''
        Get the median of the calibration measurements for each step.
        
        Returns:
            tuple: A tuple containing four numpy arrays: (medianValues, medianMeasurements, min_measurements, max_measurements)
        '''
        
        if self.calibrationMeasurements is None:
            return None
        
        values = np.zeros(self.nSteps)
        measurements = np.zeros(self.nSteps)
        minMeasurement = np.zeros(self.nSteps)
        maxMeasurement = np.zeros(self.nSteps)
        for iStep in range(self.nSteps):
            # get value and measurements
            value = self.calibrationValues[iStep*self.nRepeats:(iStep+1)*self.nRepeats] if self.calibrationValues is not None else None
            measurement = self.calibrationMeasurements[iStep*self.nRepeats:(iStep+1)*self.nRepeats] if self.calibrationMeasurements is not None else None
            # compute median if both value and measurement are available
            if value is not None and measurement is not None:
                values[iStep] = np.median(value)
                # failed measurements are NaN; a step where all failed stays NaN
                measurement = np.asarray(measurement, dtype=float)
                measurement = measurement[np.isfinite(measurement)]
                if len(measurement) == 0:
                    measurements[iStep] = minMeasurement[iStep] = maxMeasurement[iStep] = np.nan
                    continue
                measurements[iStep] = np.median(measurement)
                # compute min and max
                minMeasurement[iStep] = np.min(measurement)
                maxMeasurement[iStep] = np.max(measurement)
        
        return (values, measurements, minMeasurement, maxMeasurement)

    def getMeasurements(self, startIndex, endIndex=None,mode="calibration"):
        '''
        Get calibration measurement(s).
        
        Args:
            index (int or slice): Index or slice of measurements to get.
            mode (str): "init" to get from initial measurements, "calibration" to get from calibration measurements.
            
        Returns:
            float or np.ndarray: The requested calibration measurement(s).
        '''
        if mode == "init":
            if self.initMeasurements is None:
                return None
            if endIndex is None:
                return self.initMeasurements[startIndex]
            else:                
                return self.initMeasurements[startIndex:endIndex]
        else:
            if self.calibrationMeasurements is None:
                return None
            if endIndex is None:
                return self.calibrationMeasurements[startIndex]
            else:
                return self.calibrationMeasurements[startIndex:endIndex]
 
    def appendMeasurement(self, measurement, mode="calibration"):
        '''
        Append a calibration measurement.
        
        Args:
            measurement (float): The measured luminance value to append.
            mode (str): "init" to append to initial measurements, "calibration" to append to calibration measurements.
        '''
        if mode == "init":
            if self.initMeasurements is None:
                self.initMeasurements = np.array([measurement])
            else:
                self.initMeasurements = np.append(self.initMeasurements, measurement)
        else:
            if self.calibrationMeasurements is None:
                self.calibrationMeasurements = np.array([measurement])
            else:
                self.calibrationMeasurements = np.append(self.calibrationMeasurements, measurement)
                
    def appendChromaticity(self, x, y, mode="calibration"):
        '''
        Append the CIE 1931 x,y measured along with a luminance measurement.

        Args:
            x, y (float or None): chromaticity, None if the device does not report it
            mode (str): "init" or "calibration", as for appendMeasurement
        '''
        row = np.array([[np.nan if x is None else x, np.nan if y is None else y]])
        traitName = "initChromaticity" if mode == "init" else "calibrationChromaticity"
        current = getattr(self, traitName)
        setattr(self, traitName, row if current is None else np.vstack([current, row]))

    # ================================================================
    def hasLastMeasurement(self, mode="calibration"):
        '''
        Check if there is a last measurement.
        
        Args:
            mode (str): "init" to check initial measurements, "calibration" to check calibration measurements.
            
        Returns:
            bool: True if there is a measurement for each value, False otherwise.
        '''
        if mode == "init":
            # If no values exist yet, return True (nothing missing)
            if self.initValues is None:
                return True
            # If values exist but no measurements, return False
            if self.initMeasurements is None:
                return False
            # Check if counts match
            return len(self.initMeasurements) == len(self.initValues)
        else:
            if self.calibrationValues is None:
                return True
            if self.calibrationMeasurements is None:
                return False
            return len(self.calibrationMeasurements) == len(self.calibrationValues)       

    def getLastValue(self, mode="calibration"):
        '''
        Get the last calibration value.
        
        Args:
            mode (str): "init" to get from initial values, "calibration" to get from calibration values.
            
        Returns:
            float: The last calibration value.
        '''
        if mode == "init":
            if self.initValues is None or len(self.initValues) == 0:
                return None
            return self.initValues[-1]
        else:
            if self.calibrationValues is None or len(self.calibrationValues) == 0:
                return None
            return self.calibrationValues[-1]
        
    def calculateInverseGamma(self, gamma = 1.0, gammaTableSize=None, trimThreshold=None):
        '''
        Calculate inverse gamma table from calibration measurements.
        
        Args:
            gamma: The target gamma value for inverse (default is 1.0 = linear table).
            trimThreshold: If not None, then will trim flat ends of curve, set to 1 to
              use a threshold in which each step has to increase the luminance by 1/nSteps
              
        
        Returns:
            Tuple of three numpy arrays (R, G, B) for the inverse gamma table.
        '''
        # Average the repeated measurements for each step
        nSteps = self.nSteps
        nRepeats = self.nRepeats
        
        # median of each step, dropping steps where every measurement failed
        medianValues, medianMeasurements, _, _ = self.getMedianMeasurements()
        valid = np.isfinite(medianMeasurements)
        medianValues, medianMeasurements = medianValues[valid], medianMeasurements[valid]
        if len(medianValues) < 2:
            pglMessages.warning("Not enough luminance measurements to compute an inverse gamma table. Rerun the calibration.")
            return None

        if trimThreshold:
            (medianValues, medianMeasurements) = self.trimFlatRegions(medianValues, medianMeasurements, trimThreshold)

        # extend the curve down to display value 0 if the lowest values could not be measured
        extrapolation = self.getLowLuminanceExtrapolation(medianValues, medianMeasurements)
        if extrapolation is not None:
            medianValues = np.concatenate([extrapolation["values"], medianValues])
            medianMeasurements = np.concatenate([extrapolation["luminance"], medianMeasurements])
        
        # Normalize measurements to 0-1 range
        minLum = np.min(medianMeasurements)
        maxLum = np.max(medianMeasurements)
        normalizedMeasurements = (medianMeasurements - minLum) / (maxLum - minLum)
        
        # Create interpolation function: maps desired linear output to required input
        # We want: given a desired output level, what input do we need?
        #interpFunc = interp1d(normalizedMeasurements, medianValues, 
        #                    kind='cubic', 
        #                    bounds_error=False, 
        #                    fill_value='extrapolate')
        
        
        # ensure strictly increasing x values before interpolation
        sortIdx = np.argsort(normalizedMeasurements)
        normalizedMeasurements = normalizedMeasurements[sortIdx]
        medianValues = medianValues[sortIdx]

        # drop points that aren't strictly increasing (duplicates / flattened top)
        mask = np.concatenate(([True], np.diff(normalizedMeasurements) > 1e-6))
        normalizedMeasurements = normalizedMeasurements[mask]
        medianValues = medianValues[mask]
        
        from scipy.interpolate import PchipInterpolator
        interpFunc = PchipInterpolator(normalizedMeasurements, medianValues, extrapolate=True)
        
        # Create inverse gamma table
        if gammaTableSize is None: gammaTableSize = self.gammaTableSize
        linearOutput = np.linspace(0, 1, gammaTableSize)
        gammaOutput = np.power(linearOutput, gamma)
        inverseGamma = interpFunc(gammaOutput)
        
        # Clip to valid range [0, 1] and convert to float32
        inverseGamma = np.clip(inverseGamma, 0, 1).astype(np.float32)
        
        # For RGB, use the same correction for all channels (can be modified for per-channel)
        return (inverseGamma, inverseGamma.copy(), inverseGamma.copy())
    
    # ================================================================
    def getBlackLuminance(self):
        '''
        The luminance the inverse gamma tables (calculateInverseGamma) target at display value 0:
        the bottom of every gamma curve. This is the lowest measurement, or, when the lowest values
        could not be measured and extrapolateLowLuminance is set, the extrapolated black.

        Returns:
            float or None without measurements
        '''
        values, measurements, _, _ = self.getMedianMeasurements()
        valid = np.isfinite(measurements)
        if not np.any(valid): return None
        black = float(np.min(measurements[valid]))
        extrapolation = self.getLowLuminanceExtrapolation(values[valid], measurements[valid])
        if extrapolation is not None: black = min(black, float(np.min(extrapolation["luminance"])))
        return black

    # ================================================================
    def getLowLuminanceExtrapolation(self, values=None, measurements=None, nPoints=16):
        '''
        Extrapolate the luminance curve below the lowest display value that could be
        measured, down to display value 0. Fits luminance = black + b * value^gamma to
        the lower half of the measured curve to get black and gamma, then joins the
        extrapolation to the lowest measurement: black + (lowest - black) * (value/lowest value)^gamma.

        Args:
            values, measurements: median display values and luminances of the measured steps
                (defaults to the calibration, without failed steps)
            nPoints (int): number of extrapolated points

        Returns:
            dict with "values", "luminance", "black", "gamma", "minValue" and "minLuminance",
            or None if the lowest display value was measured or extrapolateLowLuminance is False
        '''
        if not self.extrapolateLowLuminance: return None
        if values is None or measurements is None:
            medianValues, medianMeasurements, _, _ = self.getMedianMeasurements()
            valid = np.isfinite(medianMeasurements)
            values, measurements = medianValues[valid], medianMeasurements[valid]
        if len(values) == 0: return None
        minValue, minLuminance = float(values[0]), float(measurements[0])
        if minValue <= 1e-6: return None

        # fit the lower half of the measured curve (at least 3 points)
        black, gamma = 0.0, 2.2
        lower = values <= minValue + 0.5 * (values[-1] - minValue)
        if np.sum(lower) < 3: lower = np.arange(len(values)) < 3
        if np.sum(lower) >= 3:
            try:
                from scipy.optimize import curve_fit
                def model(v, black, scale, gamma): return black + scale * np.power(v, gamma)
                (black, scale, gamma), _ = curve_fit(model, values[lower], measurements[lower], p0=[0.0, max(measurements[-1], 1e-6), 2.2], bounds=([0.0, 0.0, 1.0], [minLuminance, np.inf, 5.0]))
            except Exception as e:
                pglMessages.warning(f"Could not fit the low luminance curve ({e}). Extrapolating with gamma 2.2 and black at 0.", level=1)
                black, gamma = 0.0, 2.2

        # extrapolated values from 0 up to (not including) the lowest measured value
        extrapolatedValues = np.linspace(0, minValue, nPoints, endpoint=False)
        extrapolatedLuminance = black + (minLuminance - black) * np.power(extrapolatedValues / minValue, gamma)
        return {"values": extrapolatedValues, "luminance": extrapolatedLuminance, "black": float(black), "gamma": float(gamma), "minValue": minValue, "minLuminance": minLuminance}

    # ================================================================
    def warnLowLuminance(self):
        '''
        Warn (level 1) if the lowest display values could not be measured, explaining
        how the inverse table handles them (extrapolation, or starting at the lowest measurement)
        '''
        medianValues, medianMeasurements, _, _ = self.getMedianMeasurements()
        valid = np.isfinite(medianMeasurements)
        if not np.any(valid): return
        minValue, minLuminance = medianValues[valid][0], medianMeasurements[valid][0]
        if minValue <= 1e-6: return
        nFailed = int(np.sum(~valid))
        failedText = f" ({nFailed} calibration step{'s' if nFailed != 1 else ''} also failed and {'were' if nFailed != 1 else 'was'} left out)" if nFailed else ""
        message = f"The {self.deviceDescription} could not measure luminance below display value {minValue:.4f} ({minLuminance:.4g} {self.units}), probably because the light level is too low for it{failedText}. "
        extrapolation = self.getLowLuminanceExtrapolation()
        if extrapolation is not None:
            message += (f"Luminance below that is extrapolated by fitting luminance = black + b * value^gamma to the lower half of the curve "
                        f"(gamma = {extrapolation['gamma']:.2f}, black = {extrapolation['black']:.4g} {self.units}), so the inverse table covers the full range "
                        f"down to black. Levels below {minLuminance:.4g} {self.units} follow this fit rather than measurements, and are shown dashed in the plot. "
                        f"To use only measured levels, set extrapolateLowLuminance=False; black is then shown at {minLuminance:.4g} {self.units}.")
        else:
            message += (f"extrapolateLowLuminance is False, so the inverse table starts at the lowest measured level and black is shown at {minLuminance:.4g} {self.units}. "
                        f"Set extrapolateLowLuminance=True to extrapolate down to black.")
        pglMessages.warning(message, level=1)

    # ================================================================
    def trimFlatRegions(self, x, y, trimThreshold=0.5):
        """
        Trim flat regions from the start and end of a monotonic curve.
        
        Args:
            x: input values
            y: measured luminance values
            trimThreshold: minimum fraction of the x-range that must be covered
                            per step to not be considered "flat"
        
        Returns:
            trimmed x, y arrays
        """
        yRange = y.max() - y.min()
        xSteps = len(x)
        minStep = trimThreshold * (yRange / xSteps)
        #print(f"yRange: {yRange} xSteps: {xSteps} minStep: {minStep}")

        # find where the curve starts rising meaningfully from the bottom
        dy = np.diff(y)
        startIdx = 0
        for i in range(len(dy)):
            if dy[i] > minStep:
                startIdx = i
                break

        # find where the curve stops rising meaningfully at the top
        endIdx = len(y) - 1
        for i in range(len(dy) - 1, -1, -1):
            #print(f"i={i} dy[i]={dy[i]}")
            if dy[i] > minStep:
                endIdx = i + 1
                break
        
        #print(f"{x[startIdx]}:{x[endIdx]}")
        return x[startIdx:endIdx+1], y[startIdx:endIdx+1]
    def setDisplayToGamma(self, pgl, display, gamma = 1.0):
        '''
        Uses the saved gamma calibration data to set the display to the requested gamma
        
        Args:
            display (pglDisplaySettings): The display that the gamma is being set on
            gamma (Float): The gamma to achieve: 1.0 = linear (default), 2.2 = industry standard for natural iamges, 0 = do nothing
        '''
        if gamma == 0.0: return
        
        # set the gamma table size
        self.gammaTableSize = display.gammaTableSize

        inverseGammaTable = self.calculateInverseGamma(gamma, self.gammaTableSize)
        if inverseGammaTable is None:
            pglMessages.warning(f"Not able to compute gamma table for display {display.displayName}")
            return
        
        # check display Num
        if display.currentDisplayNum == -1:
            pglMessages.warning(f"Display {display.displayName} is not currently connected, cannot set gamma table")
            return

        # set the gamma table
        pgl.setGammaTable(display.currentDisplayNum, rgbGammaTable=inverseGammaTable)


################################################################
# Spectral calibration data
################################################################
class pglDisplaySpectralCalibrationData(pglTraitSettings):
    '''
    Luminance and CIE 1931 x,y of a display for a set of test colors (by default
    primaries, black, white and secondaries) and for each channel alone, measured
    with a linear gamma table, and the spectral radiance of the test colors if the
    device measures spectra. Made by pglDisplayCalibration.calibrateSpectrum and saved
    in the display's spectrum calibration directory. The RGB to XYZ transformation for
    the display is computed from the luminance and x,y (spectra are only plotted), so
    any device that measures x,y can make it (e.g. the Minolta CS-100A or the PR650).
    '''
    settingsName = Unicode("Default", help="Settings name used to open display")
    displayInfo = Dict(help="Display information at time of calibration")
    settings = Instance(pglSettings, allow_none=True, help="Settings used during calibration")
    metalInfo = Dict(help="PGL info including display info such as UUID, serial number, and other information at time of calibration")
    creationDateTime = Instance(datetime, allow_none=True, help="Date and time of calibration creation")
    deviceDescription = Unicode("Unknown", help="Description of measurement device")
    units = Unicode("cd/m2", help="Units of luminance")
    spectrumUnits = Unicode("W/(sr m2 nm)", help="Units of spectral radiance")
    testColors = Instance(np.ndarray, allow_none=True, help="RGB test colors (n x 3, 0-1) that were measured")
    wavelength = Instance(np.ndarray, allow_none=True, help="Wavelengths (nm) of the spectral measurements")
    radiance = Instance(np.ndarray, allow_none=True, help="Spectral radiance (n colors x n wavelengths); None if the device does not measure spectra")
    luminance = Instance(np.ndarray, allow_none=True, help="Luminance of each test color")
    chromaticity = Instance(np.ndarray, allow_none=True, help="CIE 1931 x,y of each test color (n x 2)")
    colorValidation = List(help="Results of pglDisplayCalibration.validateColor, one entry per gamma setting tested: target and measured colors and their errors")
    imageValidation = List(help="Results of pglDisplayCalibration.validateImageColor, one entry per source (sRGB image, and each movie format): expected and measured colors of sRGB/Rec.709 patches and their errors")
    channelValues = Instance(np.ndarray, allow_none=True, help="Display values of the red, green and blue channel ramps (nChannelSteps x nChannelRepeats, ascending), each channel measured alone with a linear gamma table")
    channelLuminance = Instance(np.ndarray, allow_none=True, help="Luminance of each channel ramp measurement (3 x len(channelValues)), NaN where it could not be measured")
    channelChromaticity = Instance(np.ndarray, allow_none=True, help="CIE 1931 x,y of each channel ramp measurement (3 x len(channelValues) x 2), NaN where it could not be measured")
    nChannelSteps = Int(0, help="Number of display values in each channel ramp (0: no channel ramps were measured)")
    nChannelRepeats = Int(0, help="Number of measurements at each display value of the channel ramps")
    colorModel = Enum(["primaries", "fit", "levels"], default_value="primaries", help="How linear RGB is converted to XYZ. primaries: the XYZ of the red, green and blue primaries measured alone. fit: a least squares fit to all measured test colors (primaries, secondaries and white) with white exact, which accounts for light the channels add when on together (crosstalk). levels: each channel's XYZ at its own level, from the channel ramps, for displays whose primaries change color with level (needs the channel ramps; otherwise primaries is used)")

    # ================================================================
    def getDisplayName(self):
        '''
        Get the display name associated with this data
        '''
        return self.displayInfo.get("DisplayName", self.settingsName)

    # ================================================================
    def getColorManagement(self):
        '''
        Color management the calibration was measured with: "pgl" (frames not converted by
        macOS) or "macOS" (frames converted by ColorSync from sRGB to the display's profile,
        which includes every calibration made before pgl could turn that off)
        '''
        return "pgl" if (self.metalInfo or {}).get("view.colorSpace") == "none" else "macOS"

    # ================================================================
    def save(self, filename=None, filepath=None):
        '''
        save

        Args:
            filename: If none defaults to calibration.json
            filepath: If none makes a new directory in the display's spectrum calibration directory

        Returns:
            the directory saved in, or None
        '''
        if filepath is None:
            filepath = pglSettingsManager.getDisplaySpectrumCalibrationDir(displaySettings=self.settings.displays[0], newCalibration=True)
            if filepath is None: return None
        if filename is None: filename = "calibration"
        pglMessages.print(filepath / filename)
        super().save(filepath / filename)
        return filepath

    # ================================================================
    @classmethod
    def load(cls, displayName, filename=None, filepath=None, date=None):
        '''
        load

        Args:
            displayName: displayName to load
            filename: If none defaults to calibration.json
            filepath: If none asks which calibration in the display's spectrum directory to load
            date: optional filter for the list of calibrations (str "YYYYMMDD", datetime, or date)
        '''
        if filepath is None:
            filepath = pglDisplayCalibration.chooseCalibrationFilepath(displayName, date=date, calibrationType="spectrum")
            if filepath is None: return
        # accept a string path as well as a Path
        filepath = Path(filepath).expanduser()
        if filename is None: filename = "calibration.json"
        pglMessages.print(f"Loading {filepath / filename}")
        return super(pglDisplaySpectralCalibrationData, cls).load(filepath / filename)

    # ================================================================
    def getColorIndex(self, color):
        '''
        Index of a test color (e.g. [1, 0, 0]) in testColors, or None if it was not measured
        '''
        if self.testColors is None: return None
        matches = np.where(np.all(np.isclose(self.testColors, np.array(color, dtype=float)), axis=1))[0]
        return int(matches[0]) if len(matches) else None

    ##########################################################################
    # Color conversion
    ##########################################################################

    # ================================================================
    @observe("luminance", "chromaticity", "testColors")
    def _clearConversionCache(self, change=None):
        '''
        Forget the cached conversion matrix when the measurements change
        '''
        self._conversion = None

    # ================================================================
    def _getConversion(self):
        '''
        RGB to XYZ matrix, its inverse, black and white XYZ, computed from the
        measurements on first use and cached. None if a primary was not measured.
        '''
        if getattr(self, "_conversion", None) is not None: return self._conversion
        xyz = self.getMeasuredXYZ()
        iRGB = [self.getColorIndex(c) for c in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
        if xyz is None or any(i is None or not np.all(np.isfinite(xyz[i])) for i in iRGB):
            pglMessages.warning("The red, green and blue primaries were not all measured, so the RGB to XYZ matrix cannot be computed. Rerun calibrateSpectrum.")
            return None
        # black is taken as 0 if it was too dim to measure
        iBlack = self.getColorIndex([0, 0, 0])
        black = xyz[iBlack] if iBlack is not None and np.all(np.isfinite(xyz[iBlack])) else np.zeros(3)
        M = np.column_stack([xyz[i] - black for i in iRGB])
        levels = None
        if self.colorModel == "fit":
            fitted = self._fitRGB2XYZMatrix(xyz, black)
            if fitted is not None: M = fitted
        elif self.colorModel == "levels":
            levels = self._getChannelLevels(black)
            # at full level, the primaries are the tops of the ramps
            if levels is not None: M = self._levelMatrix(levels, np.ones((1, 3)))[0]
        # white from the matrix, so that white is exactly rgb [1, 1, 1] in Lab
        self._conversion = {"M": M, "inverse": np.linalg.inv(M), "black": black, "white": M.sum(axis=1) + black, "levels": levels}
        return self._conversion

    # ================================================================
    def _getChannelLevels(self, black):
        '''
        For colorModel "levels": each channel's luminance at full level (minus black) and its
        chromaticity as a function of its linear level (0-1, the fraction of its full light),
        from the channel ramps. None (with a warning) if the ramps were not measured.
        '''
        if not self.hasChannelCurves():
            pglMessages.warning("colorModel levels needs the channel ramps, which this calibration did not measure; using the primaries. Rerun calibrateSpectrum with nChannelSteps > 0.", level=1)
            return None
        values = np.asarray(self.channelValues, dtype=float)
        levels = []
        for channel in range(3):
            curve = pglDisplayCalibrations._buildNativeCurve(self.getChannelCalibration(channel))
            if curve is None: return None
            luminance, chromaticity = np.asarray(self.channelLuminance[channel], dtype=float), np.asarray(self.channelChromaticity[channel], dtype=float)
            # median of each display value that was measured, from dim to bright
            points = []
            for value in np.unique(values):
                use = np.isclose(values, value) & np.isfinite(luminance) & np.all(np.isfinite(chromaticity), axis=1)
                if np.any(use): points.append([value, np.median(luminance[use]), *np.median(chromaticity[use], axis=0)])
            if len(points) < 2: return None
            points = np.array(points)
            # linear level of each point: the fraction of the channel's full light
            linear = np.clip(curve["forward"](points[:, 0]), 0, 1)
            order = np.argsort(linear)
            linear, xy = linear[order], points[order, 2:4]
            keep = np.concatenate(([True], np.diff(linear) > 1e-9))
            levels.append({"linear": linear[keep], "x": xy[keep, 0], "y": xy[keep, 1], "fullY": float(points[-1, 1] - black[1])})
        return levels

    # ================================================================
    @staticmethod
    def _levelMatrix(levels, rgb):
        '''
        For colorModel "levels": the RGB to XYZ matrix of each color (n x 3 x 3), whose column
        for each channel is that channel's XYZ at full light with the chromaticity it has at the
        color's level of that channel (levels outside 0-1 use the chromaticity at 0 or 1)
        '''
        rgb = np.atleast_2d(rgb)
        M = np.zeros((len(rgb), 3, 3))
        for channel, level in enumerate(levels):
            x = np.interp(rgb[:, channel], level["linear"], level["x"])
            y = np.interp(rgb[:, channel], level["linear"], level["y"])
            M[:, :, channel] = level["fullY"] * np.column_stack([x / y, np.ones_like(x), (1 - x - y) / y])
        return M

    # ================================================================
    def _fitRGB2XYZMatrix(self, xyz, black):
        '''
        Least squares fit of the RGB to XYZ matrix to all measured test colors (other than
        black), with white (rgb [1, 1, 1]) exact. None if white or a secondary was not measured.
        '''
        colors = np.asarray(self.testColors, dtype=float)
        use = np.all(np.isfinite(xyz), axis=1) & np.any(colors > 0, axis=1)
        iWhite = self.getColorIndex([1, 1, 1])
        if iWhite is None or not use[iWhite] or np.sum(use & (np.sum(colors > 0, axis=1) == 2)) == 0: return None
        white = xyz[iWhite] - black
        # each row of M (X, Y or Z) independently: m3 = white - m1 - m2, so only m1 and m2 are fit
        rgb, target = colors[use], xyz[use] - black
        A = np.column_stack([rgb[:, 0] - rgb[:, 2], rgb[:, 1] - rgb[:, 2]])
        M = np.zeros((3, 3))
        for row in range(3):
            m12 = np.linalg.lstsq(A, target[:, row] - white[row] * rgb[:, 2], rcond=None)[0]
            M[row] = [m12[0], m12[1], white[row] - m12.sum()]
        return M

    # ================================================================
    @observe("colorModel", "testColors", "luminance", "chromaticity", "channelValues", "channelLuminance", "channelChromaticity")
    def _clearConversion(self, change):
        '''
        Recompute the conversion when the color model or the measurements change
        '''
        self._conversion = None

    ################################################################
    # Channel ramps: the response of each channel alone
    ################################################################
    channelNames = ("red", "green", "blue")

    # ================================================================
    def hasChannelCurves(self):
        '''
        True if the red, green and blue channel ramps were measured, so color conversions
        use each channel's own response instead of the gray luminance calibration
        '''
        return self.nChannelSteps > 0 and self.channelLuminance is not None and self.channelValues is not None and all(np.any(np.isfinite(self.channelLuminance[c])) for c in range(3))

    # ================================================================
    def getChannelCalibration(self, channel):
        '''
        The ramp of one channel as a luminance calibration (pglDisplayLuminanceCalibrationData),
        e.g. to plot it with display() or get its medians, with the dim end extrapolated as for
        the gray luminance calibration.

        Args:
            channel (int or str): 0, 1, 2 or "red", "green", "blue"
        Returns:
            pglDisplayLuminanceCalibrationData, or None if the ramps were not measured
        '''
        if not self.hasChannelCurves(): return None
        if isinstance(channel, str): channel = self.channelNames.index(channel.lower())
        calibration = pglDisplayLuminanceCalibrationData()
        calibration.settingsName, calibration.displayInfo, calibration.metalInfo = self.settingsName, dict(self.displayInfo), dict(self.metalInfo)
        if self.creationDateTime is not None: calibration.creationDateTime = self.creationDateTime
        calibration.deviceDescription, calibration.units = f"{self.deviceDescription} ({self.channelNames[channel]} channel)", self.units
        calibration.nSteps, calibration.nRepeats = self.nChannelSteps, self.nChannelRepeats
        calibration.calibrationValues = np.asarray(self.channelValues, dtype=float)
        calibration.calibrationMeasurements = np.asarray(self.channelLuminance[channel], dtype=float)
        if self.channelChromaticity is not None: calibration.calibrationChromaticity = np.asarray(self.channelChromaticity[channel], dtype=float)
        measured = calibration.calibrationMeasurements[np.isfinite(calibration.calibrationMeasurements)]
        calibration.minLuminance, calibration.maxLuminance = float(np.min(measured)), float(np.max(measured))
        return calibration

    # ================================================================
    def displayChannelCurves(self, fig=None):
        '''
        Plot the luminance of each channel alone against display value (left), and each
        normalized from black to its maximum (right): channels whose normalized curves differ
        would change the color of gray with level if one gamma table were used for all three.

        Args:
            fig (matplotlib.figure, optional): figure to plot into
        '''
        if not self.hasChannelCurves():
            pglMessages.warning("No channel ramps to display. Run pglDisplayCalibration.calibrateSpectrum to measure them.")
            return
        if fig is None: fig = plt.figure(figsize=(13, 5.5))
        axAbsolute, axNormalized = fig.subplots(1, 2)
        colors = ("#d62728", "#2ca02c", "#1f77b4")
        for channel, (name, color) in enumerate(zip(self.channelNames, colors)):
            calibration = self.getChannelCalibration(channel)
            values, measurements, _, _ = calibration.getMedianMeasurements()
            valid = np.isfinite(measurements)
            values, measurements = values[valid], measurements[valid]
            extrapolation = calibration.getLowLuminanceExtrapolation(values, measurements)
            black = extrapolation["black"] if extrapolation is not None else 0.0
            axAbsolute.plot(calibration.calibrationValues, calibration.calibrationMeasurements, ".", color=color, alpha=0.4, markersize=4)
            axAbsolute.plot(values, measurements, "o-", color=color, markersize=4, linewidth=1.2, label=name)
            normalized = (measurements - black) / (measurements[-1] - black)
            axNormalized.plot(values, normalized, "o-", color=color, markersize=4, linewidth=1.2, label=name)
            if extrapolation is not None:
                xs = np.append(extrapolation["values"], extrapolation["minValue"]); ys = np.append(extrapolation["luminance"], extrapolation["minLuminance"])
                axAbsolute.plot(xs, ys, "--", color=color, linewidth=1)
                axNormalized.plot(xs, (ys - black) / (measurements[-1] - black), "--", color=color, linewidth=1)
        axAbsolute.set_title(f"Channel luminance\n({self.nChannelSteps} levels, n={self.nChannelRepeats}, dashed: extrapolated)", fontsize=10)
        axAbsolute.set_ylabel(f"Luminance ({self.units})")
        axNormalized.set_title("Normalized channel luminance", fontsize=10)
        axNormalized.set_ylabel("Luminance\n(fraction of maximum)")
        for ax in (axAbsolute, axNormalized):
            ax.set_xlabel("Display value\n(normalized 0-1)")
            ax.grid(True)
            ax.legend(loc="upper left", fontsize=8)
        fig.suptitle(f"{self.getDisplayName()} channel ramps {self.creationDateTime:%Y-%m-%d %H:%M}\n({self.deviceDescription})" if self.creationDateTime else "Channel ramps")
        if fig.get_layout_engine() is None: fig.set_layout_engine("constrained")
        plt.show()

    # ================================================================
    @staticmethod
    def xyY2XYZ(xyY):
        '''
        Convert CIE x, y, Y (luminance) to XYZ.

        Args:
            xyY (array): x, y, Y as (3,) or (n, 3)
        Returns:
            np.ndarray: XYZ with the same shape
        '''
        xyY = np.asarray(xyY, dtype=float)
        x, y, Y = xyY[..., 0], xyY[..., 1], xyY[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.stack([x / y * Y, Y, (1 - x - y) / y * Y], axis=-1)

    # ================================================================
    @staticmethod
    def XYZ2xyY(XYZ):
        '''
        Convert CIE XYZ to x, y, Y (luminance).

        Args:
            XYZ (array): XYZ as (3,) or (n, 3)
        Returns:
            np.ndarray: x, y, Y with the same shape
        '''
        XYZ = np.asarray(XYZ, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            total = XYZ.sum(axis=-1)
            return np.stack([XYZ[..., 0] / total, XYZ[..., 1] / total, XYZ[..., 1]], axis=-1)

    # ================================================================
    def getMeasuredXYZ(self):
        '''
        CIE XYZ of each test color, from the measured luminance and x, y (Y in the luminance units).

        Returns:
            np.ndarray: n colors x 3, NaN for colors that could not be measured
        '''
        if self.luminance is None or self.chromaticity is None: return None
        return self.xyY2XYZ(np.column_stack([self.chromaticity, self.luminance]))

    # ================================================================
    def getRGB2XYZMatrix(self):
        '''
        Matrix that converts linear RGB (0-1, proportional to light output) to CIE XYZ:
        XYZ = M @ rgb + black. The columns of M are the XYZ of the red, green and blue
        primaries at full intensity, minus black. If black could not be measured (too
        dim for the device), it is taken as 0. With colorModel "levels", this is the
        matrix at full level; rgb2XYZ and XYZ2rgb also account for the primaries'
        color changing with level.

        Returns:
            tuple: (M (3 x 3), black XYZ (3,)), or None if a primary was not measured
        '''
        conversion = self._getConversion()
        if conversion is None: return None
        return conversion["M"].copy(), conversion["black"].copy()

    # ================================================================
    def getWhiteXYZ(self):
        '''
        CIE XYZ of the display white (rgb [1, 1, 1]) predicted from the primaries; the reference white for Lab
        '''
        conversion = self._getConversion()
        return None if conversion is None else conversion["white"].copy()

    # ================================================================
    def rgb2XYZ(self, rgb):
        '''
        Convert linear RGB to CIE XYZ (Y is luminance in the calibration's units).

        Args:
            rgb (array): linear RGB, 0-1 and proportional to light output (i.e. after
                gamma correction to a linear display), as (3,) or (n, 3)
        Returns:
            np.ndarray: XYZ with the same shape, or None without a matrix
        '''
        conversion = self._getConversion()
        if conversion is None: return None
        rgb = np.asarray(rgb, dtype=float)
        if conversion["levels"] is None: return rgb @ conversion["M"].T + conversion["black"]
        # each channel's XYZ at its own level
        flat = rgb.reshape(-1, 3)
        XYZ = np.einsum("nij,nj->ni", self._levelMatrix(conversion["levels"], flat), flat) + conversion["black"]
        return XYZ.reshape(rgb.shape)

    # ================================================================
    def XYZ2rgb(self, XYZ):
        '''
        Convert CIE XYZ to the linear RGB that produces it on this display. Values
        outside 0-1 mean the color is outside what the display can show (out of gamut,
        or dimmer than black).

        Args:
            XYZ (array): XYZ (Y in the calibration's luminance units), as (3,) or (n, 3)
        Returns:
            np.ndarray: linear RGB with the same shape (not clipped), or None without a matrix
        '''
        conversion = self._getConversion()
        if conversion is None: return None
        XYZ = np.asarray(XYZ, dtype=float)
        rgb = (XYZ - conversion["black"]) @ conversion["inverse"].T
        if conversion["levels"] is None: return rgb
        # each channel's color depends on its level, so solve for the levels: start from the full
        # level primaries and refine with the matrix at the current levels until they stop changing
        target, rgb = (XYZ - conversion["black"]).reshape(-1, 3), rgb.reshape(-1, 3)
        for iteration in range(50):
            updated = np.linalg.solve(self._levelMatrix(conversion["levels"], rgb), target[:, :, None])[:, :, 0]
            change = np.nanmax(np.abs(updated - rgb)) if updated.size else 0
            rgb = updated
            if change < 1e-10: break
        return rgb.reshape(XYZ.shape)

    # ================================================================
    def XYZ2lab(self, XYZ, whiteXYZ=None):
        '''
        Convert CIE XYZ to CIE 1976 L*a*b*.

        Args:
            XYZ (array): XYZ as (3,) or (n, 3)
            whiteXYZ (array, optional): reference white; defaults to the display white
                (getWhiteXYZ), so display white is L*=100, a*=b*=0
        Returns:
            np.ndarray: L*, a*, b* with the same shape, or None without a reference white
        '''
        if whiteXYZ is None: whiteXYZ = self.getWhiteXYZ()
        if whiteXYZ is None: return None
        ratio = np.asarray(XYZ, dtype=float) / np.asarray(whiteXYZ, dtype=float)
        delta = 6 / 29
        f = np.where(ratio > delta ** 3, np.cbrt(ratio), ratio / (3 * delta ** 2) + 4 / 29)
        return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)

    # ================================================================
    def lab2XYZ(self, lab, whiteXYZ=None):
        '''
        Convert CIE 1976 L*a*b* to CIE XYZ.

        Args:
            lab (array): L*, a*, b* as (3,) or (n, 3)
            whiteXYZ (array, optional): reference white; defaults to the display white (getWhiteXYZ)
        Returns:
            np.ndarray: XYZ with the same shape, or None without a reference white
        '''
        if whiteXYZ is None: whiteXYZ = self.getWhiteXYZ()
        if whiteXYZ is None: return None
        lab = np.asarray(lab, dtype=float)
        fy = (lab[..., 0] + 16) / 116
        f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
        delta = 6 / 29
        ratio = np.where(f > delta, f ** 3, 3 * delta ** 2 * (f - 4 / 29))
        return ratio * np.asarray(whiteXYZ, dtype=float)

    # ================================================================
    def rgb2lab(self, rgb, whiteXYZ=None):
        '''
        Convert linear RGB to CIE 1976 L*a*b*, with the display white as the reference white by default.

        Args:
            rgb (array): linear RGB (0-1, proportional to light output) as (3,) or (n, 3)
            whiteXYZ (array, optional): reference white; defaults to the display white (getWhiteXYZ)
        Returns:
            np.ndarray: L*, a*, b* with the same shape, or None without a matrix
        '''
        XYZ = self.rgb2XYZ(rgb)
        return None if XYZ is None else self.XYZ2lab(XYZ, whiteXYZ)

    # ================================================================
    def lab2rgb(self, lab, whiteXYZ=None):
        '''
        Convert CIE 1976 L*a*b* to the linear RGB that produces it on this display.
        Values outside 0-1 mean the color cannot be shown.

        Args:
            lab (array): L*, a*, b* as (3,) or (n, 3)
            whiteXYZ (array, optional): reference white; defaults to the display white (getWhiteXYZ)
        Returns:
            np.ndarray: linear RGB with the same shape (not clipped), or None without a matrix
        '''
        XYZ = self.lab2XYZ(lab, whiteXYZ)
        return None if XYZ is None else self.XYZ2rgb(XYZ)

    # ================================================================
    def getAdditivity(self):
        '''
        Compare each measured non-primary test color (white, secondaries, ...) with its
        prediction from the primaries (rgb2XYZ). A display with independent channels
        predicts well; large errors mean the RGB to XYZ conversion is approximate.

        Returns:
            list of dicts with "color", "measured" and "predicted" XYZ, "luminanceError"
            (percent) and "chromaticityError" (distance in x, y), for each measured color
        '''
        xyz = self.getMeasuredXYZ()
        if xyz is None or self.getRGB2XYZMatrix() is None: return []
        results = []
        for i, color in enumerate(self.testColors):
            if np.sum(color > 0) < 2 or not np.all(np.isfinite(xyz[i])): continue
            predicted = self.rgb2XYZ(color)
            measuredxyY, predictedxyY = self.XYZ2xyY(xyz[i]), self.XYZ2xyY(predicted)
            results.append({"color": color.tolist(), "measured": xyz[i], "predicted": predicted,
                            "luminanceError": 100 * (predicted[1] - xyz[i][1]) / xyz[i][1],
                            "chromaticityError": float(np.hypot(*(predictedxyY[:2] - measuredxyY[:2])))})
        return results

    # ================================================================
    def print(self):
        '''
        Print a summary of the measurements, the RGB to XYZ matrix and the additivity check
        '''
        pglMessages.printHeader()
        pglMessages.print(f"Spectral calibration for settings: {self.settingsName} ({self.deviceDescription})")
        pglMessages.print(f"Creation Date and Time: {self.creationDateTime}")
        pglMessages.print(f"Color management: {self.getColorManagement()}")
        pglMessages.print(f"Color model: {self.colorModel}")
        if self.testColors is None: return
        for i, color in enumerate(self.testColors):
            if not np.isfinite(self.luminance[i]):
                pglMessages.print(f"RGB {np.array2string(color, precision=2)}: not measured (too dim)")
                continue
            pglMessages.print(f"RGB {np.array2string(color, precision=2)}: luminance={self.luminance[i]:.4g} {self.units} x={self.chromaticity[i,0]:.4f} y={self.chromaticity[i,1]:.4f}")
        matrix = self.getRGB2XYZMatrix()
        if matrix is None: return
        M, black = matrix
        pglMessages.print(f"\nRGB to XYZ (XYZ = M @ rgb + black, Y in {self.units}):")
        for row in M: pglMessages.print("    " + "  ".join(f"{value:9.4f}" for value in row))
        pglMessages.print(f"black = {np.array2string(black, precision=4)}")
        additivity = self.getAdditivity()
        if additivity:
            pglMessages.print("\nAdditivity (prediction from primaries vs measured):")
            for result in additivity:
                pglMessages.print(f"RGB {np.array2string(np.array(result['color']), precision=2)}: luminance {result['luminanceError']:+.2f}%, x,y off by {result['chromaticityError']:.4f}")

    # ================================================================
    def hasSpectra(self):
        '''
        True if spectra were measured (devices with supportsSpectrum, e.g. the PR650). Spectra
        are only plotted: color conversions use the measured luminance and x,y.
        '''
        return self.radiance is not None and self.wavelength is not None and bool(np.any(np.all(np.isfinite(self.radiance), axis=1)))

    # ================================================================
    def getDisplayViews(self):
        '''
        The views display(view=...) can show for this calibration: "calibration" and, if they
        were measured, "channel curves" and, if validateColor or validateImageColor were run,
        "color validation" and "image validation"
        '''
        return ["calibration"] + (["channel curves"] if self.hasChannelCurves() else []) + (["color validation"] if self.colorValidation else []) + (["image validation"] if self.imageValidation else [])

    # ================================================================
    def display(self, fig=None, view="calibration", displayProfile=None):
        '''
        Plot the measured spectra as filled, transparent curves: the primaries (R, G, B)
        on top of each other, the secondaries (C, M, Y) below them and then white and
        black. Secondaries and white also show (dotted) the sum of the primaries that
        make them up. The measured colors and the display gamut are shown on the CIE
        1931 xy chromaticity diagram on the right. A calibration made with a device that
        does not measure spectra (e.g. the Minolta CS-100A) shows the luminance of each
        test color instead of its spectrum, with the sum of the primaries dotted.

        Args:
            fig (matplotlib.figure, optional): figure to plot into
            view (str, optional): what to show, one of getDisplayViews(): "calibration"
                (default), "channel curves" (see displayChannelCurves), "color validation"
                (see displayColorValidation) or "image validation" (see displayImageValidation)
            displayProfile (pglColorSpace, optional): a color profile of the display (such as
                the one macOS has for it) whose gamut is drawn dashed on the chromaticity diagram
        '''
        if view == "color validation":
            self.displayColorValidation(fig=fig)
            return
        if view == "image validation":
            self.displayImageValidation(fig=fig)
            return
        if view == "channel curves":
            self.displayChannelCurves(fig=fig)
            return
        if view != "calibration":
            pglMessages.warning(f"No {view} to display for this calibration. Views available: {', '.join(self.getDisplayViews())}")
            return

        if self.testColors is None or self.luminance is None or self.chromaticity is None:
            pglMessages.warning("No color calibration data to display.")
            return
        if fig is None: fig = plt.figure(figsize=(13, 8))
        hasSpectra = self.hasSpectra()
        # colors that could not be measured (too dim for the device) are NaN
        measured = np.isfinite(self.luminance) & np.all(np.isfinite(self.chromaticity), axis=1)
        measuredSpectrum = np.all(np.isfinite(self.radiance), axis=1) if hasSpectra else np.zeros(len(self.testColors), dtype=bool)
        iRGB = [self.getColorIndex(c) for c in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
        haveRGB = all(i is not None and measured[i] for i in iRGB)
        haveRGBSpectra = all(i is not None and measuredSpectrum[i] for i in iRGB)
        iBlack = self.getColorIndex([0, 0, 0])

        # sort the test colors into panels, leaving out colors that were not measured (e.g. a black
        # too dim for the device): spectra if there are spectra, otherwise luminance and x,y
        shown = measuredSpectrum if hasSpectra else measured
        groups = {"Primaries": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "Secondaries": [[0, 1, 1], [1, 0, 1], [1, 1, 0]], "White and black": [[1, 1, 1], [0, 0, 0]]}
        panels, used = [], set()
        for title, colors in groups.items():
            indices = [i for i in (self.getColorIndex(c) for c in colors) if i is not None]
            used.update(indices)
            indices = [i for i in indices if shown[i]]
            if title == "White and black" and indices and all(np.all(self.testColors[i] == 1) for i in indices): title = "White"
            if indices: panels.append((title, indices))
        others = [i for i in range(len(self.testColors)) if i not in used and shown[i]]
        if others: panels.append(("Other colors", others))
        if not panels:
            pglMessages.warning("None of the test colors were measured, so there is nothing to display.")
            return

        # fill and outline colors for one test color
        def colors(i):
            color = np.clip(self.testColors[i], 0, 1)
            if np.all(color == 1): return [0.75, 0.75, 0.75], [0.25, 0.25, 0.25]
            if np.all(color == 0): return [0.15, 0.15, 0.15], [0.0, 0.0, 0.0]
            # yellow is too light to see as a fill, so darken it a little
            fill = color * 0.85 if (color[0] > 0.5 and color[1] > 0.5) else color
            return fill, color * 0.55

        # prediction of a measured quantity (spectra, or luminance) from the primaries,
        # removing black so it is not counted more than once (black is 0 if not measured)
        def predicted(i, values, valid):
            black = values[iBlack] if iBlack is not None and valid[iBlack] else 0
            return black + sum(c * (values[j] - black) for c, j in zip(self.testColors[i], iRGB))

        def shortName(i):
            return {(1, 0, 0): "R", (0, 1, 0): "G", (0, 0, 1): "B", (0, 1, 1): "C", (1, 0, 1): "M", (1, 1, 0): "Y", (1, 1, 1): "W", (0, 0, 0): "K"}.get(tuple(self.testColors[i]), np.array2string(self.testColors[i], precision=2))

        def label(i):
            if not measured[i]: return f"{shortName(i)}: not measured (too dim)"
            return f"{shortName(i)}: {self.luminance[i]:.3g} {self.units}  x={self.chromaticity[i,0]:.3f} y={self.chromaticity[i,1]:.3f}"

        if hasSpectra:
            # spectra
            w = self.wavelength
            grid = fig.add_gridspec(len(panels), 2, width_ratios=[1.5, 1])
            axes = []
            for iPanel, (title, indices) in enumerate(panels):
                ax = fig.add_subplot(grid[iPanel, 0], sharex=axes[0] if axes else None)
                axes.append(ax)
                hasPrediction = False
                for i in indices:
                    fill, edge = colors(i)
                    ax.fill_between(w, 0, self.radiance[i], color=fill, alpha=0.35, linewidth=0)
                    ax.plot(w, self.radiance[i], "-", color=edge, linewidth=1.5, label=label(i))
                    if haveRGBSpectra and i not in iRGB and i != iBlack:
                        ax.plot(w, predicted(i, self.radiance, measuredSpectrum), ":", color=edge, linewidth=1.5)
                        hasPrediction = True
                ax.set_title(title + (" (dotted: sum of primaries)" if hasPrediction else ""), fontsize=9, loc="left")
                ax.set_ylabel(f"Radiance\n({self.spectrumUnits})", fontsize=8)
                ax.set_ylim(bottom=0)
                ax.legend(fontsize=7, loc="upper right")
                ax.grid(True, alpha=0.3)
                if iPanel < len(panels) - 1: ax.tick_params(labelbottom=False)
            axes[-1].set_xlabel("Wavelength (nm)")
            axes[-1].set_xlim(w[0], w[-1])
        else:
            # no spectra (device measures luminance and x,y only): luminance of each test color, log scale
            grid = fig.add_gridspec(1, 2, width_ratios=[1.5, 1])
            ax = fig.add_subplot(grid[0, 0])
            order = [i for title, indices in panels for i in indices]
            values, hasPrediction = [], False
            for position, i in enumerate(order):
                fill, edge = colors(i)
                ax.bar(position, self.luminance[i], width=0.7, color=fill, alpha=0.6, edgecolor=edge, linewidth=1.5, label=label(i))
                values.append(self.luminance[i])
                if haveRGB and i not in iRGB and i != iBlack:
                    hasPrediction = True
                    prediction = predicted(i, self.luminance, measured)
                    # a dotted line across the bar, a little wider so it shows when it matches the measurement
                    ax.hlines(prediction, position - 0.45, position + 0.45, colors=[edge], linestyles=":", linewidth=2)
                    values.append(prediction)
            ax.set_xticks(range(len(order)), [shortName(i) for i in order])
            positive = [v for v in values if np.isfinite(v) and v > 0]
            if positive:
                limits = (10 ** np.floor(np.log10(min(positive) / 1.5)), 10 ** np.ceil(np.log10(max(positive) * 1.5)))
                self.setLogAxes(ax, limits, axes="y")
            ax.set_ylabel(f"Luminance ({self.units})")
            self.setAxisTitle(ax, "Luminance of each test color (" + ("dotted: sum of primaries; " if hasPrediction else "") + f"no spectra: the {self.deviceDescription} does not measure them)", fontsize=9)
            ax.legend(fontsize=7, loc="upper right")
            ax.grid(True, axis="y", alpha=0.3)

        # chromaticity diagram
        ax = fig.add_subplot(grid[:, 1])
        self.plotChromaticityDiagram(ax)
        if haveRGB:
            triangle = self.chromaticity[iRGB + [iRGB[0]]]
            ax.plot(triangle[:, 0], triangle[:, 1], "k-", linewidth=1.2, label="display gamut")
        if displayProfile is not None: displayProfile.plotGamut(ax, label="macOS profile gamut")
        for i in np.where(measured)[0]:
            ax.plot(self.chromaticity[i, 0], self.chromaticity[i, 1], "o", markersize=8, markerfacecolor=np.clip(self.testColors[i], 0, 1), markeredgecolor="k")
        ax.legend(fontsize=7, loc="upper right")
        dateString = f"{self.creationDateTime:%Y-%m-%d %H:%M}" if self.creationDateTime else ""
        fig.suptitle(f"{self.getDisplayName()} {'spectral' if hasSpectra else 'color'} calibration {dateString}\n({self.deviceDescription}, color management: {self.getColorManagement()})", fontsize=10)
        if fig.get_layout_engine() is None: fig.set_layout_engine("constrained")
        plt.show()

    # ================================================================
    def getIsoluminantGamut(self, nPoints=360):
        '''
        The colors this display can show at the luminance of its mid gray (half the white's
        light output, the default DKL background): the edge of the gamut in the DKL
        isoluminant plane, found along nPoints directions around gray.

        Args:
            nPoints (int): number of points on the edge
        Returns:
            dict or None: "dkl" (nPoints x 3: luminance 0, L-M, S cone contrast), "XYZ"
            (nPoints x 3) and "backgroundXYZ" (the gray), or None without a conversion
        '''
        backgroundXYZ = self.rgb2XYZ(np.full(3, 0.5))
        if backgroundXYZ is None: return None
        LMS0 = pglDisplayCalibrations._XYZ2LMS @ backgroundXYZ
        # directions around gray, with L-M scaled down since the display reaches much less L-M than S contrast
        angles = np.linspace(0, 2 * np.pi, nPoints, endpoint=False)
        directions = np.column_stack([np.zeros(nPoints), 0.15 * np.cos(angles), np.sin(angles)])

        # a color is shown if the linear rgb that makes it is within 0-1
        def inGamut(dkl):
            rgb = self.XYZ2rgb(pglDisplayCalibrations.dkl2XYZFromBackground(dkl, LMS0))
            return np.all(np.isfinite(rgb), axis=1) & np.all((rgb >= -1e-9) & (rgb <= 1 + 1e-9), axis=1)

        # bisect the distance from gray to the edge along each direction
        low, high = np.zeros(nPoints), np.full(nPoints, 4.0)
        for iteration in range(40):
            middle = (low + high) / 2
            shown = inGamut(directions * middle[:, None])
            low, high = np.where(shown, middle, low), np.where(shown, high, middle)
        dkl = directions * low[:, None]
        return {"dkl": dkl, "XYZ": pglDisplayCalibrations.dkl2XYZFromBackground(dkl, LMS0), "backgroundXYZ": backgroundXYZ}

    # ================================================================
    def isVisiblyClipped(self, targetXYZ, clippedXYZ, whiteXYZ=None, threshold=0.5):
        '''
        Whether clipping a color to what the display can show changes it noticeably: by more
        than threshold delta E*ab (relative to whiteXYZ, by default the display white). Colors
        that are just outside the gamut (by less than this) are treated as inside it.

        Args:
            targetXYZ, clippedXYZ (array): XYZ of the colors and of their clipped versions, as (n, 3)
            whiteXYZ (array, optional): reference white for Lab
            threshold (float): delta E*ab above which a color counts as outside the gamut
        Returns:
            np.ndarray: n bools
        '''
        return np.linalg.norm(self.XYZ2lab(targetXYZ, whiteXYZ=whiteXYZ) - self.XYZ2lab(clippedXYZ, whiteXYZ=whiteXYZ), axis=-1) > threshold

    # ================================================================
    def getColorTableRange(self, displayToXYZ, black):
        '''
        Range of full level linear rgb covered by the color table mglMetal uses for images and
        movies with colorModel "levels" (see pglDisplayCalibrations.getSourceConversion): the
        image of the surface of the cube of levels, which reaches a little outside 0..1 since
        the primaries' colors differ with level.

        Args:
            displayToXYZ (array): 3x3 matrix from full level linear rgb to XYZ
            black (array): XYZ of black
        Returns:
            np.ndarray: 2 x 3, lowest and highest linear r, g, b
        '''
        edge = np.linspace(0, 1, 33)
        a, b = [x.ravel() for x in np.meshgrid(edge, edge)]
        surface = np.vstack([np.insert(np.column_stack([a, b]), face, value, axis=1) for face in range(3) for value in (0, 1)])
        shown = self.rgb2XYZ(surface)
        if shown is None: return np.array([[0.0, 0, 0], [1, 1, 1]])
        nominal = np.linalg.solve(displayToXYZ, (shown - black).T).T
        return np.array([np.minimum(nominal.min(axis=0), 0), np.maximum(nominal.max(axis=0), 1)])

    # ================================================================
    def getExpectedImageColor(self, targetXYZ):
        '''
        The colors this display is expected to show for image and movie colors converted by
        pgl (colorManagement "pgl"), as mglMetal converts them: the target itself if it is
        inside the display gamut, otherwise clipped. Each channel of full level linear rgb is
        clamped to the color table's range and the levels that make it are clipped to 0-1
        (colorModel "levels"), or linear rgb is clipped to 0-1 (other color models).

        Args:
            targetXYZ (array): target XYZ as (n, 3), with the display black included
        Returns:
            dict or None: "inGamut" (n bools: False if clipping changes the color noticeably, see
            isVisiblyClipped) and "XYZ" of the expected colors, or None without a conversion
        '''
        targetXYZ = np.atleast_2d(np.asarray(targetXYZ, dtype=float))
        black, primaries = self.rgb2XYZ(np.zeros(3)), self.rgb2XYZ(np.eye(3))
        if black is None or primaries is None: return None
        displayToXYZ = (primaries - black).T
        nominal = np.linalg.solve(displayToXYZ, (targetXYZ - black).T).T
        if self.colorModel == "levels" and self.hasChannelCurves():
            low, high = self.getColorTableRange(displayToXYZ, black)
            XYZ = self.rgb2XYZ(np.clip(self.XYZ2rgb(np.clip(nominal, low, high) @ displayToXYZ.T + black), 0, 1))
        else:
            XYZ = np.clip(nominal, 0, 1) @ displayToXYZ.T + black
        inGamut = ~self.isVisiblyClipped(targetXYZ, XYZ)
        return {"inGamut": inGamut, "XYZ": np.where(inGamut[:, None], targetXYZ, XYZ)}

    # ================================================================
    def getExpectedColor(self, targetXYZ):
        '''
        The colors this display is expected to show for target colors: the target itself if
        it is inside the display gamut, otherwise the target with its linear rgb clipped to
        0-1, as pgl clips colors it draws. Measured colors should match these, so a
        difference from an out of gamut target that matches the expected color is not an
        error of the calibration.

        Args:
            targetXYZ (array): target XYZ as (n, 3)
        Returns:
            dict or None: "inGamut" (n bools: False if clipping changes the color noticeably, see
            isVisiblyClipped), "XYZ", "DKL" (relative to the display's mid
            gray, as DKL targets are) and "Lab" of the expected colors, or None without a conversion
        '''
        targetXYZ = np.atleast_2d(np.asarray(targetXYZ, dtype=float))
        linear, grayXYZ = self.XYZ2rgb(targetXYZ), self.rgb2XYZ(np.full(3, 0.5))
        if linear is None or grayXYZ is None: return None
        clippedXYZ = self.rgb2XYZ(np.clip(linear, 0, 1))
        inGamut = ~self.isVisiblyClipped(targetXYZ, clippedXYZ)
        XYZ = np.where(inGamut[:, None], targetXYZ, clippedXYZ)
        DKL = pglDisplayCalibrations.XYZ2dklFromBackground(XYZ, pglDisplayCalibrations._XYZ2LMS @ grayXYZ)
        return {"inGamut": inGamut, "XYZ": XYZ, "DKL": DKL, "Lab": self.XYZ2lab(XYZ)}

    # ================================================================
    def plotIsoluminantPlane(self, ax, gamut, limits, color="#444444"):
        '''
        Fill the DKL isoluminant plane (L-M, S cone contrast) in ax with the approximate
        colors the display shows there, within its isoluminant gamut, and outline the gamut
        with a dotted line.

        Args:
            ax (matplotlib axis): axis to draw into
            gamut (dict): from getIsoluminantGamut
            limits (tuple): (xmin, xmax, ymin, ymax) of the plane to fill
            color: color of the gamut outline
        '''
        from matplotlib.path import Path as MplPath
        from matplotlib.patches import PathPatch
        LMS0 = pglDisplayCalibrations._XYZ2LMS @ gamut["backgroundXYZ"]
        lm, sCone = np.meshgrid(np.linspace(limits[0], limits[1], 300), np.linspace(limits[2], limits[3], 300))
        XYZ = pglDisplayCalibrations.dkl2XYZFromBackground(np.stack([np.zeros_like(lm), lm, sCone], axis=-1), LMS0)
        # gray is shown as a light gray, keeping the colors' relative lightness
        rgb = self.approximateColor(XYZ, whiteY=gamut["backgroundXYZ"][1] / 0.5)
        image = ax.imshow(rgb, origin="lower", extent=limits, aspect="auto", interpolation="bilinear", zorder=0)
        edge = np.vstack([gamut["dkl"][:, 1:], gamut["dkl"][:1, 1:]])
        patch = PathPatch(MplPath(edge), facecolor="none", edgecolor="none")
        ax.add_patch(patch)
        image.set_clip_path(patch)
        ax.plot(edge[:, 0], edge[:, 1], ":", color=color, linewidth=1.3, zorder=2)
        ax.set_xlim(limits[0], limits[1])
        ax.set_ylim(limits[2], limits[3])

    # ================================================================
    def displayColorValidation(self, validationID=None, fig=None):
        '''
        Print and plot the results of pglDisplayCalibration.validateColor: target
        colors (open circles) and measured colors (filled, one color per gamma setting)
        on the DKL isoluminant plane, measured against expected luminance, and the color
        difference delta E*ab of each color (about 2.3 is just noticeable). The printed
        table also gives the luminance contrast of isoluminant colors (ideally none).

        Targets outside the display gamut can't be shown: pgl clips them, so the display is
        expected to show the clipped color (open diamond; see getExpectedColor). Errors are
        shown from that expected color (solid), and also from the target (faint) for those
        colors, so that a measurement which matches the clipped color is not mistaken for
        an error of the calibration.

        Args:
            validationID (str, optional): which validation to show; defaults to the latest
            fig (matplotlib.figure, optional): figure to plot into
        '''
        if not self.colorValidation:
            pglMessages.warning("No color validation to display. Run pglDisplayCalibration.validateColor first.")
            return
        if validationID is None: validationID = self.colorValidation[-1].get("validationID")
        results = [r for r in self.colorValidation if r.get("validationID") == validationID]
        if not results:
            pglMessages.warning(f"No color validation with validationID {validationID}.")
            return
        labels = results[0]["labels"]
        targetDKL, targetXYZ = np.array(results[0]["targetDKL"]), np.array(results[0]["targetXYZ"])

        # what the display is expected to show: the target, clipped if it is out of gamut
        expected = self.getExpectedColor(targetXYZ)
        if expected is None: expected = {"inGamut": np.ones(len(labels), dtype=bool), "XYZ": targetXYZ, "DKL": targetDKL, "Lab": np.array(results[0]["targetLab"], dtype=float)}
        outOfGamut = ~expected["inGamut"]
        for r in results:
            measuredLab = np.array(r["measuredLab"], dtype=float)
            r["_deltaEExpected"] = np.linalg.norm(measuredLab - expected["Lab"], axis=-1)

        # table of results
        pglMessages.printHeader(f"Color validation {validationID} ({results[0].get('device', '')})")
        for r in results:
            measuredDKL, deltaE, deltaEExpected = np.array(r["measuredDKL"], dtype=float), np.array(r["deltaE"], dtype=float), r["_deltaEExpected"]
            pglMessages.print(f"calibrateForGamma {r['gamma']:.1f}: contrasts relative to the {'measured' if r.get('relativeToMeasuredGray') else 'predicted'} gray")
            pglMessages.print(f"  {'color':<12}{'target DKL (lum, L-M, S)':<28}{'measured DKL':<28}{'delta E':>8}{'from expected':>15}")
            for i, (label, target, measured) in enumerate(zip(labels, targetDKL, measuredDKL)):
                flag = "  (outside display gamut)" if outOfGamut[i] else ""
                pglMessages.print(f"  {label:<12}{np.array2string(target, precision=3, suppress_small=True):<28}{np.array2string(measured, precision=3, suppress_small=True):<28}{deltaE[i]:8.2f}{deltaEExpected[i]:15.2f}{flag}")
            # isoluminant targets that can be shown (clipping changes the luminance of the others)
            isoluminant = np.isclose(targetDKL[:, 0], 0) & np.any(targetDKL[:, 1:] != 0, axis=1) & ~outOfGamut
            inside = ~outOfGamut & np.isfinite(deltaE)
            summary = f"  delta E inside the display gamut: mean {np.mean(deltaE[inside]):.2f}, max {np.max(deltaE[inside]):.2f}" if inside.any() else "  no colors inside the display gamut"
            if outOfGamut.any(): summary += f"; from expected, all colors: mean {np.nanmean(deltaEExpected):.2f}, max {np.nanmax(deltaEExpected):.2f}"
            if isoluminant.any(): summary += f"; largest luminance contrast of isoluminant colors inside the gamut {np.nanmax(np.abs(measuredDKL[isoluminant, 0])) * 100:.1f}%"
            pglMessages.print(summary)

        # categorical colors and marker shapes for the gamma settings (fixed order), gray ink for targets and text
        seriesColors, markers = ["#257de0", "#f47230", "#00b894", "#f2a600"], ["o", "s", "^", "v"]
        ink, faint, grid = "#444444", "#888888", "#e6e6e6"
        # opacity of errors from out of gamut targets, which are not expected to match
        outOfGamutAlpha = 0.25
        # later series are drawn larger and below earlier ones, so measurements that coincide all show
        markerSize = lambda iResult: 30 + 25 * iResult
        markerOrder = lambda iResult: 3 + 0.1 * (len(results) - iResult)
        if fig is None: fig = plt.figure(figsize=(12, 10))
        layout = fig.add_gridspec(2, 2)
        axes = [fig.add_subplot(layout[0, 0]), fig.add_subplot(layout[0, 1]), fig.add_subplot(layout[1, :])]
        for ax in axes:
            ax.grid(color=grid, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"): ax.spines[side].set_visible(False)

        # colors with a chromatic target: these are labeled on the DKL plane
        chromatic = np.any(targetDKL[:, 1:] != 0, axis=1) | np.all(targetDKL == 0, axis=1)

        # DKL isoluminant plane, filled with its approximate colors within the isoluminant gamut: target,
        # expected and measured colors, with a line from each expected color to its measurement, and for
        # out of gamut targets a dotted line from the target to the expected (clipped) color
        ax = axes[0]
        ax.axhline(0, color=faint, linewidth=0.8, zorder=1)
        ax.axvline(0, color=faint, linewidth=0.8, zorder=1)
        target, expectedPlane = targetDKL[:, 1:], expected["DKL"][:, 1:]
        measuredPlane = [np.array(r["measuredDKL"], dtype=float)[:, 1:] for r in results]
        for t, e in zip(target[outOfGamut], expectedPlane[outOfGamut]): ax.plot([t[0], e[0]], [t[1], e[1]], ":", color=ink, linewidth=1, zorder=3)
        for iResult, measured in enumerate(measuredPlane):
            color = seriesColors[iResult % len(seriesColors)]
            for e, m in zip(expectedPlane, measured): ax.plot([e[0], m[0]], [e[1], m[1]], color=color, linewidth=1, alpha=0.7)
            ax.scatter(measured[:, 0], measured[:, 1], s=markerSize(iResult), marker=markers[iResult % len(markers)], color=color, edgecolors="white", linewidths=1, zorder=markerOrder(iResult))
        ax.scatter(target[~outOfGamut, 0], target[~outOfGamut, 1], s=80, facecolors="none", edgecolors=ink, linewidths=1.2, zorder=4)
        ax.scatter(target[outOfGamut, 0], target[outOfGamut, 1], s=80, facecolors="none", edgecolors=ink, linewidths=1.2, alpha=0.4, zorder=4)
        ax.scatter(expectedPlane[outOfGamut, 0], expectedPlane[outOfGamut, 1], s=55, marker="D", facecolors="none", edgecolors=ink, linewidths=1.2, zorder=4)
        # name only the full level colors (such as "red 1"), which are less crowded
        for label, t, show in zip(labels, target, chromatic):
            if show and label.endswith(" 1"): ax.annotate(label, t, xytext=(6, 6), textcoords="offset points", fontsize=8, color=ink)
        isoluminantGamut = self.getIsoluminantGamut()
        limits = self.fitLimits([target] + measuredPlane + ([isoluminantGamut["dkl"][:, 1:]] if isoluminantGamut is not None else []), margin=0.08, equal=False)
        if isoluminantGamut is not None: self.plotIsoluminantPlane(ax, isoluminantGamut, limits, color=ink)
        else:
            ax.set_xlim(limits[0], limits[1])
            ax.set_ylim(limits[2], limits[3])
        ax.set_xlabel("L-M cone contrast\n(fraction of gray)")
        ax.set_ylabel("S cone contrast\n(fraction of gray)")
        self.setAxisTitle(ax, "DKL isoluminant plane (dotted: isoluminant gamut)")

        # luminance, measured against expected (solid), and against the target (faint) for out of gamut targets
        ax = axes[1]
        units = results[0].get("units", "cd/m2")
        targetY, expectedY = targetXYZ[:, 1], expected["XYZ"][:, 1]
        for iResult, r in enumerate(results):
            color, marker, measuredY = seriesColors[iResult % len(seriesColors)], markers[iResult % len(markers)], np.array(r["measuredXYZ"], dtype=float)[:, 1]
            for i in np.flatnonzero(outOfGamut): ax.plot([targetY[i], expectedY[i]], [measuredY[i]] * 2, color=color, linewidth=1, alpha=outOfGamutAlpha)
            ax.scatter(targetY[outOfGamut], measuredY[outOfGamut], s=markerSize(iResult), marker=marker, color=color, alpha=outOfGamutAlpha, edgecolors="white", linewidths=1, zorder=markerOrder(iResult))
            ax.scatter(expectedY, measuredY, s=markerSize(iResult), marker=marker, color=color, edgecolors="white", linewidths=1, zorder=markerOrder(iResult))
        allY = np.concatenate([targetY, expectedY] + [np.array(r["measuredXYZ"], dtype=float)[:, 1] for r in results])
        positive = allY[np.isfinite(allY) & (allY > 0)]
        if positive.size:
            limits = (positive.min() / 1.3, positive.max() * 1.3)
            ax.plot(limits, limits, color=faint, linewidth=1, linestyle="--")
            self.setLogAxes(ax, limits)
        ax.set_xlabel(f"Expected luminance\n({units})")
        ax.set_ylabel(f"Measured luminance\n({units})")
        self.setAxisTitle(ax, "Luminance" + (" (faint: against the out of gamut target)" if outOfGamut.any() else ""))

        # delta E of each color, grouped by gamma setting: solid from the expected color, faint from the out of gamut target
        ax = axes[2]
        x = np.arange(len(labels))
        width = 0.8 / len(results)
        for iResult, r in enumerate(results):
            color = seriesColors[iResult % len(seriesColors)]
            offset = (iResult - (len(results) - 1) / 2) * width
            ax.bar(x[outOfGamut] + offset, np.array(r["deltaE"], dtype=float)[outOfGamut], width=width * 0.9, color=color, alpha=outOfGamutAlpha)
            ax.bar(x + offset, r["_deltaEExpected"], width=width * 0.9, color=color)
        ax.axhline(2.3, color=faint, linewidth=1, linestyle="--")
        ax.annotate("about 1 just noticeable difference", (len(labels) - 0.5, 2.3), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color=ink)
        ax.set_xticks(x)
        ax.set_xticklabels([label + (" *" if out else "") for label, out in zip(labels, outOfGamut)], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Perceptual color error\n(ΔE*ab)")
        self.setAxisTitle(ax, "Color difference" + (" (solid: from expected, faint: from target; * outside the display gamut, can't be shown exactly)" if outOfGamut.any() else ""))

        # one legend for the figure
        from matplotlib.lines import Line2D
        # measured on the first line, target and expected on the second
        measuredHandles = [Line2D([], [], marker=markers[i % len(markers)], linestyle="none", color=seriesColors[i % len(seriesColors)], markersize=7, label=f"measured, calibrateForGamma {r['gamma']:.1f}") for i, r in enumerate(results)]
        referenceHandles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", markeredgecolor=ink, markersize=9, label="target")]
        if outOfGamut.any(): referenceHandles.append(Line2D([], [], marker="D", linestyle="none", markerfacecolor="none", markeredgecolor=ink, markersize=7, label="expected (out of gamut target, clipped)"))
        fig.suptitle(f"Color validation: {self.getDisplayName()}", y=0.995)
        legendBottom = self.setFigureLegend(fig, [measuredHandles, referenceHandles])
        fig.tight_layout(rect=(0, 0, 1, legendBottom))
        for r in results: r.pop("_deltaEExpected", None)
        plt.show()

    # ================================================================
    def displayImageValidation(self, validationID=None, fig=None):
        '''
        Print and plot the results of pglDisplayCalibration.validateImageColor (see
        plotImageValidation), with the display gamut of this calibration

        Args:
            validationID (str, optional): which validation to show; defaults to the latest
            fig (matplotlib.figure, optional): figure to plot into
        '''
        if not self.imageValidation:
            pglMessages.warning("No image validation to display. Run pglDisplayCalibration.validateImageColor first.")
            return
        if validationID is None: validationID = self.imageValidation[-1].get("validationID")
        results = [r for r in self.imageValidation if r.get("validationID") == validationID]
        if not results:
            pglMessages.warning(f"No image validation with validationID {validationID}.")
            return
        gamut = None
        primaries = [self.getColorIndex(c) for c in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
        if self.chromaticity is not None and all(i is not None for i in primaries): gamut = self.chromaticity[primaries]
        # what the display is expected to show: with pgl conversion, the target clipped as mglMetal clips it
        # (macOS: as recorded with the validation, from the display profile ColorSync converted to)
        expected = []
        for r in results:
            targetXYZ, deltaE = np.array(r["targetXYZ"], dtype=float), np.array(r["deltaE"], dtype=float)
            inGamut = np.ones(len(targetXYZ), dtype=bool) if r.get("inGamut") is None else np.array(r["inGamut"], dtype=bool)
            if r.get("expectedXYZ") is not None: expectedXYZ = np.array(r["expectedXYZ"], dtype=float)
            elif r.get("colorManagement") == "pgl" and (clipped := self.getExpectedImageColor(targetXYZ)) is not None: expectedXYZ, inGamut = clipped["XYZ"], clipped["inGamut"]
            else:
                expected.append({"XYZ": targetXYZ, "inGamut": inGamut, "deltaE": deltaE})
                continue
            # Lab relative to the image white, as the targets are (older results: D65 at whiteLuminance above black)
            whiteXYZ = np.array(r["whiteXYZ"], dtype=float) if r.get("whiteXYZ") is not None else np.asarray(r["blackXYZ"], dtype=float) + r["whiteLuminance"] * pglColorSpace.xy2XYZ(pglColorSpace.d65)
            expectedLab = self.XYZ2lab(expectedXYZ, whiteXYZ=whiteXYZ)
            expected.append({"XYZ": expectedXYZ, "inGamut": inGamut, "deltaE": np.linalg.norm(np.array(r["measuredLab"], dtype=float) - expectedLab, axis=-1)})
        self.plotImageValidation(results, fig=fig, title=f"Image and movie color validation: {self.getDisplayName()}", displayGamut=gamut, expected=expected)

    # ================================================================
    @classmethod
    def plotImageValidation(cls, results, fig=None, title="Image and movie color validation", displayGamut=None, expected=None):
        '''
        Print and plot image validation results: the target (open circles) and measured
        (filled, one marker per source) chromaticity of each patch, measured against
        expected luminance, and the color difference delta E*ab of each patch (about 2.3
        is just noticeable).

        Patches outside the display gamut can't be shown exactly: they are clipped, so the
        display is expected to show the clipped color (open diamond). Errors are shown from
        that expected color (solid), and also from the target (faint) for those patches,
        so that a measurement which matches the clipped color is not mistaken for an error.

        Args:
            results (list of dict): results of validateImageColor, one per source
            fig (matplotlib.figure, optional): figure to plot into
            title (str): figure title
            displayGamut (array, optional): CIE x,y of the display primaries (3 x 2), drawn dashed
            expected (list of dict, optional): for each result, "XYZ" and "inGamut" of the
                colors the display is expected to show and "deltaE" of the measurement from
                them (see pglDisplaySpectralCalibrationData.getExpectedImageColor); defaults to the targets
        '''
        labels, values = results[0]["labels"], np.array(results[0]["values"], dtype=float)
        if expected is None:
            expected = [{"XYZ": np.array(r["targetXYZ"], dtype=float), "deltaE": np.array(r["deltaE"], dtype=float),
                         "inGamut": np.ones(len(labels), dtype=bool) if r.get("inGamut") is None else np.array(r["inGamut"], dtype=bool)} for r in results]
        # patches outside the gamut for any source, marked on the bar plot
        outOfGamut = np.any([~np.asarray(e["inGamut"], dtype=bool) for e in expected], axis=0)

        # table of results
        first = results[0]
        pglMessages.printHeader(f"Image and movie color validation {first.get('validationID', '')} ({first.get('device', '')}, colorManagement {first.get('colorManagement')})")
        if first.get("displayProfile"): pglMessages.print(f"ColorSync converted to the display profile \"{first['displayProfile'].get('description')}\" ({'made from pgl calibrations' if first['displayProfile'].get('source') == 'pgl' else 'the one macOS has for the display'})")
        pglMessages.print(f"Image white is shown at {first['whiteLuminance']:.4g} {first.get('units', 'cd/m2')} above black" + (" (the display's own white)" if first.get("colorManagement") != "pgl" else ""))
        for r, e in zip(results, expected):
            measuredXYZ, targetXYZ, deltaE, out = np.array(r["measuredXYZ"], dtype=float), np.array(r["targetXYZ"], dtype=float), np.array(r["deltaE"], dtype=float), ~np.asarray(e["inGamut"], dtype=bool)
            pglMessages.print(f"\n{r['source']}: decoded as {r['colorSpace']}")
            pglMessages.print(f"  {'patch':<12}{'value':<20}{'target Y':>10}{'expected Y':>11}{'measured Y':>11}{'x,y target':>17}{'x,y measured':>17}{'delta E':>9}{'from expected':>15}")
            targetxy, measuredxy = cls.XYZ2xyY(targetXYZ)[:, :2], cls.XYZ2xyY(measuredXYZ)[:, :2]
            for i, label in enumerate(labels):
                flag = "  (outside display gamut)" if out[i] else ""
                pglMessages.print(f"  {label:<12}{np.array2string(values[i], precision=3):<20}{targetXYZ[i, 1]:10.4g}{e['XYZ'][i, 1]:11.4g}{measuredXYZ[i, 1]:11.4g}{targetxy[i, 0]:9.4f},{targetxy[i, 1]:.4f}{measuredxy[i, 0]:9.4f},{measuredxy[i, 1]:.4f}{deltaE[i]:9.2f}{e['deltaE'][i]:15.2f}{flag}")
            shown = ~out & np.isfinite(deltaE)
            summary = f"  delta E inside the display gamut: median {np.median(deltaE[shown]):.2f}, max {np.max(deltaE[shown]):.2f} ({labels[int(np.flatnonzero(shown)[np.argmax(deltaE[shown])])]})" if shown.any() else "  no patches inside the display gamut were measured"
            measured = np.isfinite(e["deltaE"])
            if out.any() and measured.any(): summary += f"; from expected, all patches: median {np.median(e['deltaE'][measured]):.2f}, max {np.max(e['deltaE'][measured]):.2f}"
            pglMessages.print(summary)

        # one marker shape and color per source (fixed order), gray ink for targets and text
        seriesColors, markers = ["#257de0", "#f47230", "#00b894", "#f2a600"], ["o", "s", "^", "v"]
        ink, faint, grid = "#444444", "#888888", "#e6e6e6"
        # opacity of errors from out of gamut targets, which are not expected to match
        outOfGamutAlpha = 0.25
        # later series are drawn larger and below earlier ones, so measurements that coincide all show
        markerSize = lambda iResult: 30 + 25 * iResult
        markerOrder = lambda iResult: 3 + 0.1 * (len(results) - iResult)
        if fig is None: fig = plt.figure(figsize=(12, 10))
        # the chromaticity panel is drawn to equal scale, so the top row gets more of the height
        layout = fig.add_gridspec(2, 2, height_ratios=[2.0, 1])
        axes = [fig.add_subplot(layout[0, 0]), fig.add_subplot(layout[0, 1]), fig.add_subplot(layout[1, :])]
        for ax in axes:
            ax.grid(color=grid, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"): ax.spines[side].set_visible(False)

        # sRGB chromaticity (the space the patches are defined in): target (open circles) and measured, with a
        # line from each expected color to its measurement, and for out of gamut targets a dotted line to the
        # expected (clipped) color
        ax = axes[0]
        chromaticity = cls.XYZ2srgbChromaticity
        targetrg = chromaticity(np.array(first["targetXYZ"], dtype=float))
        firstOut = ~np.asarray(expected[0]["inGamut"], dtype=bool)
        chromatic = ~np.all(np.isclose(values, values[:, :1]), axis=1)
        # display gamut from its primaries' CIE x, y
        gamutrg = None if displayGamut is None else chromaticity(np.array([[x / y, 1, (1 - x - y) / y] for x, y in displayGamut]))
        # framed on the sRGB triangle and the colors (a wide display gamut runs off the edges)
        fit = [targetrg, np.array([[0, 0], [1, 0], [0, 1]])] + [chromaticity(np.array(r["measuredXYZ"], dtype=float)) for r in results] + [chromaticity(e["XYZ"]) for e in expected]
        # a small margin: the panel's height limits its size, since it is drawn to equal scale
        cls.plotSRGBChromaticityDiagram(ax, cls.fitLimits(fit, margin=0.05), displayGamut=gamutrg)
        for iResult, (r, e) in enumerate(zip(results, expected)):
            color, marker = seriesColors[iResult % len(seriesColors)], markers[iResult % len(markers)]
            measuredrg, expectedrg, out = chromaticity(np.array(r["measuredXYZ"], dtype=float)), chromaticity(e["XYZ"]), ~np.asarray(e["inGamut"], dtype=bool)
            for t, x in zip(targetrg[out], expectedrg[out]): ax.plot([t[0], x[0]], [t[1], x[1]], ":", color=ink, linewidth=1, zorder=3)
            for x, m in zip(expectedrg, measuredrg): ax.plot([x[0], m[0]], [x[1], m[1]], color=color, linewidth=1, alpha=0.7)
            ax.scatter(measuredrg[:, 0], measuredrg[:, 1], s=markerSize(iResult), marker=marker, color=color, edgecolors="white", linewidths=1, zorder=markerOrder(iResult))
            ax.scatter(expectedrg[out, 0], expectedrg[out, 1], s=55, marker="D", facecolors="none", edgecolors=ink, linewidths=1.2, zorder=4)
        ax.scatter(targetrg[~firstOut, 0], targetrg[~firstOut, 1], s=80, facecolors="none", edgecolors=ink, linewidths=1.2, zorder=4)
        ax.scatter(targetrg[firstOut, 0], targetrg[firstOut, 1], s=80, facecolors="none", edgecolors=ink, linewidths=1.2, alpha=0.4, zorder=4)
        for label, t, show in zip(labels, targetrg, chromatic):
            # name each chromaticity once: the full level of red, green and blue, and the secondaries
            if show and (label.endswith(" 1") or not label[-1].isdigit()): ax.annotate(label.removesuffix(" 1"), t, xytext=(6, 6), textcoords="offset points", fontsize=8, color=ink)
        cls.setAxisTitle(ax, "sRGB chromaticity (colored: display gamut, dotted: sRGB gamut)")

        # luminance, measured against expected (solid), and against the target (faint) for out of gamut targets
        ax = axes[1]
        units = first.get("units", "cd/m2")
        for iResult, (r, e) in enumerate(zip(results, expected)):
            color, marker = seriesColors[iResult % len(seriesColors)], markers[iResult % len(markers)]
            targetY, expectedY, measuredY, out = np.array(r["targetXYZ"], dtype=float)[:, 1], e["XYZ"][:, 1], np.array(r["measuredXYZ"], dtype=float)[:, 1], ~np.asarray(e["inGamut"], dtype=bool)
            for i in np.flatnonzero(out): ax.plot([targetY[i], expectedY[i]], [measuredY[i]] * 2, color=color, linewidth=1, alpha=outOfGamutAlpha)
            ax.scatter(targetY[out], measuredY[out], s=markerSize(iResult), marker=marker, color=color, alpha=outOfGamutAlpha, edgecolors="white", linewidths=1, zorder=markerOrder(iResult))
            ax.scatter(expectedY, measuredY, s=markerSize(iResult), marker=marker, color=color, edgecolors="white", linewidths=1, zorder=markerOrder(iResult))
        allY = np.concatenate([np.array(r["targetXYZ"], dtype=float)[:, 1] for r in results] + [e["XYZ"][:, 1] for e in expected] + [np.array(r["measuredXYZ"], dtype=float)[:, 1] for r in results])
        positive = allY[np.isfinite(allY) & (allY > 0)]
        if positive.size:
            limits = (positive.min() / 1.5, positive.max() * 1.5)
            ax.plot(limits, limits, color=faint, linewidth=1, linestyle="--")
            cls.setLogAxes(ax, limits)
        ax.set_xlabel(f"Expected luminance\n({units})")
        ax.set_ylabel(f"Measured luminance\n({units})")
        cls.setAxisTitle(ax, "Luminance" + (" (faint: against the out of gamut target)" if outOfGamut.any() else ""))

        # delta E of each patch, grouped by source: solid from the expected color, faint from the out of gamut target
        ax = axes[2]
        x = np.arange(len(labels))
        width = 0.8 / len(results)
        for iResult, (r, e) in enumerate(zip(results, expected)):
            color, out = seriesColors[iResult % len(seriesColors)], ~np.asarray(e["inGamut"], dtype=bool)
            offset = (iResult - (len(results) - 1) / 2) * width
            ax.bar(x[out] + offset, np.array(r["deltaE"], dtype=float)[out], width=width * 0.9, color=color, alpha=outOfGamutAlpha)
            ax.bar(x + offset, e["deltaE"], width=width * 0.9, color=color)
        ax.axhline(2.3, color=faint, linewidth=1, linestyle="--")
        ax.annotate("about 1 just noticeable difference", (len(labels) - 0.5, 2.3), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color=ink)
        ax.set_xticks(x)
        ax.set_xticklabels([label + (" *" if out else "") for label, out in zip(labels, outOfGamut)], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Perceptual color error\n(ΔE*ab)")
        cls.setAxisTitle(ax, "Color difference" + (" (solid: from expected, faint: from target; * outside the display gamut, can't be shown exactly)" if outOfGamut.any() else ""))

        # one legend for the figure
        from matplotlib.lines import Line2D
        # the image and movies on the first line, target and expected on the second
        measuredHandles = [Line2D([], [], marker=markers[i % len(markers)], linestyle="none", color=seriesColors[i % len(seriesColors)], markersize=7, label=r["source"]) for i, r in enumerate(results)]
        referenceHandles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", markeredgecolor=ink, markersize=9, label="target")]
        if outOfGamut.any(): referenceHandles.append(Line2D([], [], marker="D", linestyle="none", markerfacecolor="none", markeredgecolor=ink, markersize=7, label="expected (out of gamut target, clipped)"))
        profile = first.get("displayProfile") or {}
        profileText = "" if not profile else (", profile from pgl calibrations" if profile.get("source") == "pgl" else f", macOS profile \"{profile.get('description')}\"")
        fig.suptitle(f"{title} (colorManagement {first.get('colorManagement')}{profileText})", y=0.995)
        legendBottom = cls.setFigureLegend(fig, [measuredHandles, referenceHandles])
        fig.tight_layout(rect=(0, 0, 1, legendBottom))
        plt.show()

    # ================================================================
    @staticmethod
    def _spectralLocus():
        '''
        CIE 1931 x,y of monochromatic light from 380 to 700 nm in 1 nm steps (outline of the
        chromaticity diagram), interpolated from the CIE table in 10 nm steps with 5 nm
        steps around the bend at 480-540 nm
        '''
        table = np.array([
            [380, 0.1741, 0.0050], [390, 0.1738, 0.0049], [400, 0.1733, 0.0048], [410, 0.1726, 0.0048], [420, 0.1714, 0.0051],
            [430, 0.1689, 0.0069], [440, 0.1644, 0.0109], [450, 0.1566, 0.0177], [460, 0.1440, 0.0297], [470, 0.1241, 0.0578],
            [480, 0.0913, 0.1327], [485, 0.0687, 0.2007], [490, 0.0454, 0.2950], [495, 0.0235, 0.4127], [500, 0.0082, 0.5384],
            [505, 0.0039, 0.6548], [510, 0.0139, 0.7502], [515, 0.0389, 0.8120], [520, 0.0743, 0.8338], [525, 0.1142, 0.8262],
            [530, 0.1547, 0.8059], [535, 0.1929, 0.7816], [540, 0.2296, 0.7543], [550, 0.3016, 0.6923], [560, 0.3731, 0.6245],
            [570, 0.4441, 0.5547], [580, 0.5125, 0.4866], [590, 0.5752, 0.4242], [600, 0.6270, 0.3725], [610, 0.6658, 0.3340],
            [620, 0.6915, 0.3083], [630, 0.7079, 0.2920], [640, 0.7190, 0.2809], [650, 0.7260, 0.2740], [660, 0.7300, 0.2700],
            [670, 0.7320, 0.2680], [680, 0.7334, 0.2666], [690, 0.7344, 0.2656], [700, 0.7347, 0.2653],
        ])
        wavelength = np.arange(380, 701)
        from scipy.interpolate import PchipInterpolator
        return np.stack([PchipInterpolator(table[:, 0], table[:, i])(wavelength) for i in (1, 2)], axis=1)

    # ================================================================
    @staticmethod
    def approximateColor(XYZ, whiteY=None):
        '''
        Approximate sRGB colors (encoded, 0-1) for showing XYZ colors on a plot. Colors
        outside sRGB are clipped, so they are only approximate.

        Args:
            XYZ (array): XYZ as (..., 3)
            whiteY (float, optional): Y shown as sRGB white, which keeps the colors' relative
                lightness; None (default) scales each color to its brightest channel
        Returns:
            np.ndarray: sRGB values with the same shape
        '''
        toSRGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
        rgb = np.clip(np.asarray(XYZ, dtype=float) @ toSRGB.T, 0, None)
        if whiteY is None: rgb = rgb / np.maximum(rgb.max(axis=-1, keepdims=True), 1e-9)
        else: rgb = np.clip(rgb / whiteY, 0, 1)
        return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 1 / 2.4) - 0.055)

    # ================================================================
    @staticmethod
    def fitLimits(points, margin=0.03, equal=True):
        '''
        Axis limits (xmin, xmax, ymin, ymax) that fit the given x,y points with a margin

        Args:
            points (list of arrays): x,y points (n x 2) to fit; non-finite points are ignored
            margin (float): fraction of the range added on each side
            equal (bool): if True (default), pad both axes by the larger range (for axes
                drawn to the same scale); otherwise pad each axis by its own range
        '''
        points = np.vstack([np.asarray(p, dtype=float).reshape(-1, 2) for p in points])
        points = points[np.all(np.isfinite(points), axis=1)]
        low, high = points.min(axis=0), points.max(axis=0)
        pad = margin * (np.full(2, max(high - low)) if equal else (high - low))
        return (low[0] - pad[0], high[0] + pad[0], low[1] - pad[1], high[1] + pad[1])

    # ================================================================
    @staticmethod
    def setAxisTitle(ax, title, fontsize=10):
        '''
        Set an axis title. If it is too long for the axis, a parenthesized explanation goes
        below it, one line for each part separated by "; "; other long titles are wrapped
        between words.

        Args:
            ax (matplotlib axis): axis to title
            title (str): the title, such as "Luminance (dashed: measured = expected; faint: target)"
            fontsize (float): font size in points
        '''
        import textwrap
        # characters that fit across the axis, at about 0.55 em per character
        nChars = max(20, int(ax.get_position().width * ax.figure.get_figwidth() * 72 / (0.55 * fontsize)))
        if len(title) > nChars:
            if " (" in title and title.endswith(")"):
                main, explanation = title[:-1].split(" (", 1)
                title = "\n".join([main] + explanation.split("; "))
            else:
                title = "\n".join(textwrap.wrap(title, nChars))
        ax.set_title(title, fontsize=fontsize)

    # ================================================================
    @staticmethod
    def setFigureLegend(fig, rows, top=0.97, fontsize=10):
        '''
        Figure legend below the figure title, one centered line per row of handles

        Args:
            fig (matplotlib figure): figure to add the legend to
            rows (list of lists): legend handles for each line (empty rows are skipped)
            top (float): top of the first line, as a fraction of the figure height
            fontsize (float): font size in points
        Returns:
            float: the bottom of the legend, as a fraction of the figure height (for the layout of the axes)
        '''
        lineHeight = 1.9 * fontsize / (fig.get_figheight() * 72)
        for handles in [row for row in rows if row]:
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, top), ncol=len(handles), frameon=False, fontsize=fontsize)
            top -= lineHeight
        return top - 0.01

    # ================================================================
    @staticmethod
    def setLogAxes(ax, limits, axes="xy"):
        '''
        Make both axes (or only x or y) logarithmic over the same limits, with tick labels
        written as plain numbers (0.1, 1, 10, not powers of ten). Ranges under about two decades
        also get ticks at 2 and 5 times each power of ten, and ranges under a decade at each multiple.

        Args:
            ax (matplotlib axis): axis to set
            limits (tuple): (low, high), both positive
            axes (str): which axes to make logarithmic: "xy" (default), "x" or "y"
        '''
        from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
        if "x" in axes:
            ax.set_xscale("log")
            ax.set_xlim(limits)
        if "y" in axes:
            ax.set_yscale("log")
            ax.set_ylim(limits)
        decades = np.log10(limits[1] / limits[0])
        subs = (1.0,) if decades > 2.5 else (1.0, 2.0, 5.0) if decades > 1 else tuple(np.arange(1.0, 10.0))
        for axis in [a for name, a in (("x", ax.xaxis), ("y", ax.yaxis)) if name in axes]:
            axis.set_major_locator(LogLocator(base=10, subs=subs))
            axis.set_major_formatter(FuncFormatter(lambda value, position: np.format_float_positional(value, precision=6, trim="-")))
            axis.set_minor_formatter(NullFormatter())

    # ================================================================
    @staticmethod
    def XYZ2srgbChromaticity(XYZ):
        '''
        sRGB chromaticity r, g of XYZ colors: linear sRGB R, G, B divided by R + G + B, as CIE
        x, y divides X, Y, Z by their sum. The sRGB gamut is the triangle (0, 0) blue, (1, 0)
        red and (0, 1) green, with D65 white at (1/3, 1/3); colors outside sRGB have
        negative r, g or b = 1 - r - g.

        Args:
            XYZ (array): XYZ as (3,) or (n, 3)
        Returns:
            np.ndarray: r, g as (2,) or (n, 2)
        '''
        rgb = np.asarray(XYZ, dtype=float) @ np.linalg.inv(pglColorSpace("sRGB").toXYZ).T
        with np.errstate(invalid="ignore", divide="ignore"):
            return rgb[..., :2] / rgb.sum(axis=-1, keepdims=True)

    # ================================================================
    @staticmethod
    def plotSRGBChromaticityDiagram(ax, limits, displayGamut=None, colored=True):
        '''
        Draw the sRGB chromaticity diagram (see XYZ2srgbChromaticity) into ax, for plotting
        chromaticities on top: what the display can show (its gamut) filled with approximate
        colors, the sRGB gamut (dotted triangle) and D65 white. Without a display gamut, all
        visible colors (inside the spectral locus) are filled.

        Args:
            ax (matplotlib axis): axis to draw into
            limits (tuple): (rmin, rmax, gmin, gmax) to show (see fitLimits)
            displayGamut (array, optional): sRGB r, g of the display primaries (3 x 2)
            colored (bool): fill the diagram with (approximate, sRGB) colors
        '''
        from matplotlib.path import Path as MplPath
        from matplotlib.patches import PathPatch
        cls = pglDisplaySpectralCalibrationData
        if displayGamut is not None:
            outline = np.vstack([displayGamut, displayGamut[:1]])
        else:
            locusxy = cls._spectralLocus()
            locus = cls.XYZ2srgbChromaticity(np.column_stack([locusxy[:, 0] / locusxy[:, 1], np.ones(len(locusxy)), (1 - locusxy.sum(axis=1)) / locusxy[:, 1]]))
            outline = np.vstack([locus, locus[:1]])
        if colored:
            # color each r, g (with b = 1 - r - g), scaled to the brightest channel
            r, g = np.meshgrid(np.linspace(limits[0], limits[1], 300), np.linspace(limits[2], limits[3], 300))
            rgb = np.stack([r, g, 1 - r - g], axis=-1)
            image = ax.imshow(cls.approximateColor(rgb @ pglColorSpace("sRGB").toXYZ.T), origin="lower", extent=limits, alpha=0.55, interpolation="bilinear", zorder=0)
            patch = PathPatch(MplPath(outline), facecolor="none", edgecolor="none")
            ax.add_patch(patch)
            image.set_clip_path(patch)
        ax.plot(outline[:, 0], outline[:, 1], "-", color=[0.4, 0.4, 0.4], linewidth=1, zorder=1)
        triangle = np.array([[0, 0], [1, 0], [0, 1], [0, 0]])
        cls.plotReferenceLine(ax, triangle[:, 0], triangle[:, 1], ":", color="#444444", linewidth=1.3, zorder=2)
        ax.plot(1 / 3, 1 / 3, "+", color="k", markersize=10, markeredgewidth=1.5, zorder=5)
        ax.set_xlabel("sRGB red\n(fraction of RGB)")
        ax.set_ylabel("sRGB green\n(fraction of RGB)")
        ax.set_xlim(limits[0], limits[1])
        ax.set_ylim(limits[2], limits[3])
        ax.set_aspect("equal", adjustable="box")

    # ================================================================
    @staticmethod
    def plotChromaticityDiagram(ax, colored=True, whitePoint=True, srgbGamut=True, limits=None):
        '''
        Draw the CIE 1931 xy chromaticity diagram (the spectral locus, filled with
        approximate colors) into ax, for plotting measured chromaticities on top.

        Args:
            ax (matplotlib axis): axis to draw into
            colored (bool): fill the diagram with (approximate, sRGB) colors
            whitePoint (bool): mark the D65 white point
            srgbGamut (bool): outline the sRGB gamut with a dotted line, for comparison with the display
            limits (tuple, optional): (xmin, xmax, ymin, ymax) to zoom to (see fitLimits);
                defaults to the whole diagram
        '''
        from matplotlib.path import Path as MplPath
        from matplotlib.patches import PathPatch
        locus = pglDisplaySpectralCalibrationData._spectralLocus()
        outline = np.vstack([locus, locus[:1]])
        if colored:
            # color each x,y at Y=1, scaled to the brightest channel
            x, y = np.meshgrid(np.linspace(0, 0.8, 320), np.linspace(0, 0.9, 360))
            y = np.maximum(y, 1e-3)
            rgb = pglDisplaySpectralCalibrationData.approximateColor(np.stack([x / y, np.ones_like(x), (1 - x - y) / y], axis=-1))
            image = ax.imshow(rgb, origin="lower", extent=(0, 0.8, 0, 0.9), alpha=0.55, interpolation="bilinear", zorder=0)
            patch = PathPatch(MplPath(outline), facecolor="none", edgecolor="none")
            ax.add_patch(patch)
            image.set_clip_path(patch)
        ax.plot(outline[:, 0], outline[:, 1], "-", color=[0.4, 0.4, 0.4], linewidth=1)
        for nm in (460, 480, 500, 520, 540, 560, 580, 600, 620):
            lx, ly = locus[nm - 380]
            ax.annotate(f"{nm}", (lx, ly), textcoords="offset points", xytext=(-14 if nm <= 500 else 4, 0 if nm != 520 else 4), fontsize=6, color=[0.4, 0.4, 0.4])
        if srgbGamut: pglDisplaySpectralCalibrationData.plotSRGBGamut(ax)
        if whitePoint: ax.plot(0.3127, 0.3290, "+", color="k", markersize=10, markeredgewidth=1.5, zorder=5, label="D65")
        ax.set_xlabel("CIE 1931 chromaticity x")
        ax.set_ylabel("CIE 1931 chromaticity y")
        if limits is None: limits = (0, 0.8, 0, 0.9)
        ax.set_xlim(limits[0], limits[1])
        ax.set_ylim(limits[2], limits[3])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)

    # ================================================================
    # CIE x,y of the sRGB (and Rec.709) red, green and blue primaries
    srgbPrimaries = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])

    # ================================================================
    @staticmethod
    def plotSRGBGamut(ax, color=(0.25, 0.25, 0.25), label="sRGB gamut"):
        '''
        Outline the sRGB gamut (the triangle of the sRGB primaries) on a CIE x,y
        plot with a dotted line, without changing the axis limits.

        Args:
            ax (matplotlib axis): axis to draw into
            color: line color
            label (str): legend label
        '''
        triangle = np.vstack([pglDisplaySpectralCalibrationData.srgbPrimaries, pglDisplaySpectralCalibrationData.srgbPrimaries[:1]])
        pglDisplaySpectralCalibrationData.plotReferenceLine(ax, triangle[:, 0], triangle[:, 1], ":", color=color, linewidth=1.3, zorder=2, label=label)

    # ================================================================
    @staticmethod
    def plotReferenceLine(ax, x, y, *args, **kwargs):
        '''
        Plot a line for reference (such as a gamut outline) that does not count
        toward the axis autoscaling, so a plot zoomed to its data stays zoomed.
        Takes the same arguments as ax.plot.
        '''
        dataLim = ax.dataLim.frozen()
        ignoreExisting = ax.ignore_existing_data_limits
        lines = ax.plot(x, y, *args, scalex=False, scaley=False, **kwargs)
        ax.dataLim.set(dataLim)
        ax.ignore_existing_data_limits = ignoreExisting
        return lines


################################################################
# Color spaces that image and movie values are encoded in
################################################################
class pglColorSpace:
    '''
    An RGB color space that image or movie values are encoded in, such as sRGB
    or Rec.709: the matrix from linear rgb to CIE XYZ (white has Y = 1) and the
    tone curve that decodes values to linear rgb. With colorManagement "pgl",
    mglMetal converts textures and movies that have a color space to the
    display on the GPU (see pglDisplayCalibrations.getSourceConversion).

    The tone curve is the ICC parametric curve with parameters
    (g, a, b, c, d, e, f): linear = (a*v+b)^g + e for v >= d, else c*v + f.

    Create one from a preset name ("sRGB", "rec709", "displayP3", "adobeRGB",
    "rec2020"), from the ICC profile embedded in an image (fromICC) or the one
    of a display (fromDisplay).

    Attributes:
        name (str): preset name, or a description of the profile
        toXYZ (np.ndarray): 3x3 matrix from linear rgb to XYZ (D65 white for the presets)
        curve (tuple): the 7 tone curve parameters
    '''
    # ================================================================
    # tone curves (g, a, b, c, d, e, f)
    srgbCurve = (2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045, 0.0, 0.0)

    # ================================================================
    @staticmethod
    def gammaCurve(gamma):
        '''Tone curve parameters of a pure power function linear = v^gamma'''
        return (float(gamma), 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # ================================================================
    # CIE x,y of the primaries and white point of the presets. Rec.709 video is
    # decoded with BT.1886 (a 2.4 power for a display with zero black).
    d65 = (0.3127, 0.3290)
    presets = {
        "sRGB": {"primaries": ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)), "white": (0.3127, 0.3290), "curve": srgbCurve, "description": "sRGB (IEC 61966-2-1)"},
        "rec709": {"primaries": ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)), "white": (0.3127, 0.3290), "curve": (2.4, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0), "description": "Rec.709 video, BT.1886 (2.4) decoding"},
        "displayP3": {"primaries": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)), "white": (0.3127, 0.3290), "curve": srgbCurve, "description": "Display P3"},
        "adobeRGB": {"primaries": ((0.64, 0.33), (0.21, 0.71), (0.15, 0.06)), "white": (0.3127, 0.3290), "curve": (563 / 256, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0), "description": "Adobe RGB (1998)"},
        "rec2020": {"primaries": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)), "white": (0.3127, 0.3290), "curve": (2.4, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0), "description": "Rec.2020 video, BT.1886 (2.4) decoding"},
    }

    # Bradford cone response matrix, for chromatic adaptation
    bradford = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])

    # ================================================================
    def __init__(self, name="sRGB", toXYZ=None, curve=None, description=None):
        '''
        Args:
            name (str): a preset name, or a name for a custom color space
            toXYZ (array, optional): 3x3 matrix from linear rgb to XYZ, for a custom color space
            curve (tuple, optional): 7 tone curve parameters; defaults to the preset's
            description (str, optional): longer description
        '''
        preset = self.presets.get(name)
        if toXYZ is None:
            if preset is None: raise ValueError(f"Unknown color space {name}. Use one of {list(self.presets)} or give toXYZ.")
            toXYZ = self.primariesToXYZ(preset["primaries"], preset["white"])
        if curve is None: curve = preset["curve"] if preset is not None else self.srgbCurve
        self.name = name
        self.toXYZ = np.asarray(toXYZ, dtype=float)
        self.curve = tuple(float(value) for value in curve)
        self.description = description or (preset["description"] if preset is not None else name)

    # ================================================================
    def __repr__(self):
        return f"<pglColorSpace {self.name}: {self.description}, curve {self.describeCurve()}>"

    # ================================================================
    @staticmethod
    def xy2XYZ(xy, Y=1.0):
        '''XYZ of CIE x,y at luminance Y'''
        x, y = xy
        return np.array([x / y * Y, Y, (1 - x - y) / y * Y])

    # ================================================================
    @classmethod
    def primariesToXYZ(cls, primaries, white):
        '''
        Matrix from linear rgb to XYZ for primaries and a white point given as CIE x,y,
        scaled so that white (rgb 1,1,1) has Y = 1
        '''
        P = np.column_stack([cls.xy2XYZ(xy) for xy in primaries])
        return P * np.linalg.solve(P, cls.xy2XYZ(white))

    # ================================================================
    @classmethod
    def adaptation(cls, fromWhiteXYZ, toWhiteXYZ):
        '''Bradford chromatic adaptation matrix from one white (XYZ) to another'''
        coneFrom, coneTo = cls.bradford @ np.asarray(fromWhiteXYZ, dtype=float), cls.bradford @ np.asarray(toWhiteXYZ, dtype=float)
        return np.linalg.inv(cls.bradford) @ np.diag(coneTo / coneFrom) @ cls.bradford

    # ================================================================
    def withGamma(self, gamma):
        '''
        A copy decoded with a different tone curve: "automatic" keeps this one,
        a number (or "1.0", "2.2", "2.4") uses a pure power function
        '''
        if gamma is None or gamma == "automatic": return self
        gamma = float(gamma)
        return pglColorSpace(name=self.name, toXYZ=self.toXYZ, curve=self.gammaCurve(gamma), description=f"{self.description}, decoded with gamma {gamma:g}")

    # ================================================================
    def describeCurve(self):
        '''Short description of the tone curve'''
        g, a, b, c, d, e, f = self.curve
        if np.allclose(self.curve, self.srgbCurve, atol=1e-6): return "sRGB"
        if a == 1 and b == 0 and c == 0 and d == 0 and e == 0 and f == 0: return f"gamma {g:g}"
        return "parametric " + ", ".join(f"{value:.4g}" for value in self.curve)

    # ================================================================
    def decode(self, values):
        '''
        Decode values encoded in this color space (0-1) to linear rgb

        Args:
            values (array): encoded values, any shape
        Returns:
            np.ndarray: linear values with the same shape
        '''
        g, a, b, c, d, e, f = self.curve
        v = np.clip(np.asarray(values, dtype=float), 0, 1)
        return np.where(v >= d, np.power(np.maximum(a * v + b, 0), g) + e, c * v + f)

    # ================================================================
    def encode(self, linear):
        '''
        Encode linear rgb (0-1) to values in this color space, inverting decode numerically

        Args:
            linear (array): linear values, any shape
        Returns:
            np.ndarray: encoded values with the same shape
        '''
        grid = np.linspace(0, 1, 4096)
        decoded = self.decode(grid)
        keep = np.concatenate(([True], decoded[1:] > np.maximum.accumulate(decoded)[:-1]))
        return np.interp(np.clip(np.asarray(linear, dtype=float), 0, 1), decoded[keep], grid[keep])

    # ================================================================
    def rgb2XYZ(self, values):
        '''
        CIE XYZ (white has Y = 1) of encoded values in this color space

        Args:
            values (array): encoded rgb (0-1) as (3,) or (n, 3)
        Returns:
            np.ndarray: XYZ with the same shape
        '''
        return self.decode(values) @ self.toXYZ.T

    # ================================================================
    def toJSON(self):
        '''A JSON-serializable description, for history'''
        return {"name": self.name, "description": self.description, "toXYZ": self.toXYZ.round(6).tolist(), "curve": [round(value, 6) for value in self.curve]}

    # ================================================================
    @classmethod
    def fromJSON(cls, data):
        '''Inverse of toJSON'''
        return cls(name=data["name"], toXYZ=data["toXYZ"], curve=data["curve"], description=data.get("description"))

    # ================================================================
    @classmethod
    def resolve(cls, colorSpace):
        '''
        A pglColorSpace from a preset name or a pglColorSpace; None for "raw" or None
        (values to draw unchanged)
        '''
        if colorSpace is None or (isinstance(colorSpace, str) and colorSpace.lower() in ("raw", "none", "device")): return None
        if isinstance(colorSpace, pglColorSpace): return colorSpace
        if isinstance(colorSpace, str):
            for name in cls.presets:
                if name.lower() == colorSpace.lower(): return cls(name)
        raise ValueError(f"Unknown color space {colorSpace}. Use 'raw', one of {list(cls.presets)} or a pglColorSpace.")

    ##########################################################################
    # ICC profiles
    ##########################################################################
    # ================================================================
    @classmethod
    def fromICC(cls, profile, warn=True):
        '''
        The color space of a matrix/TRC ICC profile (as embedded in images, or a
        display's profile). The colorants of an ICC profile are adapted to D50; they
        are adapted back with the profile's chad tag, or assuming a D65 white if it
        has none. Returns None (with a warning) for profiles that are not RGB
        matrix/TRC profiles, such as lookup table or CMYK profiles.

        Args:
            profile (bytes): the ICC profile
            warn (bool): warn about profiles that can't be used
        Returns:
            pglColorSpace or None
        '''
        import struct
        try:
            data = bytes(profile)
            nTags = struct.unpack(">I", data[128:132])[0]
            tags = {}
            for i in range(nTags):
                signature, offset, size = struct.unpack(">4sII", data[132 + 12 * i:144 + 12 * i])
                tags[signature.decode("latin-1")] = (offset, size)

            def readXYZ(tag):
                offset, _ = tags[tag]
                return np.array(struct.unpack(">iii", data[offset + 8:offset + 20])) / 65536

            def readCurve(tag):
                offset, _ = tags[tag]
                kind = data[offset:offset + 4]
                if kind == b"curv":
                    count = struct.unpack(">I", data[offset + 8:offset + 12])[0]
                    if count == 0: return cls.gammaCurve(1.0)
                    if count == 1: return cls.gammaCurve(struct.unpack(">H", data[offset + 12:offset + 14])[0] / 256)
                    table = np.array(struct.unpack(f">{count}H", data[offset + 12:offset + 12 + 2 * count])) / 65535
                    return cls._fitCurve(table)
                if kind == b"para":
                    function = struct.unpack(">H", data[offset + 8:offset + 10])[0]
                    p = [value / 65536 for value in struct.unpack(f">{[1, 3, 4, 5, 7][function]}i", data[offset + 12:offset + 12 + 4 * [1, 3, 4, 5, 7][function]])]
                    if function == 0: return cls.gammaCurve(p[0])
                    if function == 1: return (p[0], p[1], p[2], 0.0, -p[2] / p[1], 0.0, 0.0)
                    if function == 2: return (p[0], p[1], p[2], 0.0, -p[2] / p[1], p[3], p[3])
                    if function == 3: return (p[0], p[1], p[2], p[3], p[4], 0.0, 0.0)
                    return tuple(p)
                raise ValueError(f"unsupported tone curve type {kind}")

            def readDescription():
                if "desc" not in tags: return ""
                offset, _ = tags["desc"]
                kind = data[offset:offset + 4]
                if kind == b"desc":
                    count = struct.unpack(">I", data[offset + 8:offset + 12])[0]
                    return data[offset + 12:offset + 12 + count].split(b"\0")[0].decode("latin-1")
                if kind == b"mluc":
                    length, recordOffset = struct.unpack(">II", data[offset + 20:offset + 28])
                    return data[offset + recordOffset:offset + recordOffset + length].decode("utf-16-be")
                return ""

            description = readDescription() or "ICC profile"
            d50 = np.array([0.9642, 1.0, 0.8249])
            if all(tag in tags for tag in ("rXYZ", "gXYZ", "bXYZ", "rTRC", "gTRC", "bTRC")):
                colorantsD50 = np.column_stack([readXYZ(tag) for tag in ("rXYZ", "gXYZ", "bXYZ")])
                curves = [readCurve(tag) for tag in ("rTRC", "gTRC", "bTRC")]
            elif "kTRC" in tags:
                # gray profile: sRGB primaries with the gray tone curve
                colorantsD50 = cls.adaptation(cls.xy2XYZ(cls.d65), d50) @ cls("sRGB").toXYZ
                curves = [readCurve("kTRC")] * 3
            else:
                if warn: pglMessages.warning(f"The color profile '{description}' is not an RGB matrix profile (it may be a lookup table or CMYK profile), so it can't be used to convert the image. Treating the image as sRGB.", level=1)
                return None

            # adapt the colorants from D50 back to the profile's own white
            if "chad" in tags:
                offset, _ = tags["chad"]
                chad = np.array(struct.unpack(">9i", data[offset + 8:offset + 44])).reshape(3, 3) / 65536
                toXYZ = np.linalg.inv(chad) @ colorantsD50
            else:
                toXYZ = cls.adaptation(d50, cls.xy2XYZ(cls.d65)) @ colorantsD50
            toXYZ = toXYZ / toXYZ[1].sum()

            # one tone curve for all three channels
            if warn and not all(np.allclose(curve, curves[1], atol=1e-3) for curve in curves):
                pglMessages.warning(f"The color profile '{description}' has different tone curves for red, green and blue; using the green one for all three.", level=1)
            colorSpace = cls(name=description, toXYZ=toXYZ, curve=curves[1], description=description)

            # use the preset name if it matches one
            for name in cls.presets:
                preset = cls(name)
                if np.allclose(preset.toXYZ, colorSpace.toXYZ, atol=2e-3) and np.allclose(preset.decode(np.linspace(0, 1, 64)), colorSpace.decode(np.linspace(0, 1, 64)), atol=5e-4):
                    return cls(name, description=f"{preset.description} ({description})")
            return colorSpace
        except Exception as error:
            if warn: pglMessages.warning(f"Could not read the color profile ({error}). Treating the image as sRGB.", level=1)
            return None

    # ================================================================
    @classmethod
    def _fitCurve(cls, table):
        '''
        Parametric curve for a tone curve table: the sRGB curve if it matches,
        otherwise the best fitting pure power function
        '''
        values = np.linspace(0, 1, len(table))
        srgb = cls(name="sRGB").decode(values)
        if np.max(np.abs(srgb - table)) < 0.001: return cls.srgbCurve
        valid = (values > 0.05) & (values < 0.95) & (table > 0)
        gamma = float(np.sum(np.log(table[valid]) * np.log(values[valid])) / np.sum(np.log(values[valid]) ** 2)) if np.any(valid) else 2.2
        error = np.max(np.abs(np.power(values, gamma) - table))
        if error > 0.01: pglMessages.warning(f"A color profile tone curve is not a power function (fitting gamma {gamma:.3f} is off by up to {error:.3f}); using the power function.", level=1)
        return cls.gammaCurve(gamma)

    # ================================================================
    @classmethod
    def fromImage(cls, image, warn=True):
        '''
        The color space of a PIL image: its embedded ICC profile, a PNG gamma
        chunk (with sRGB primaries), or sRGB if it has neither

        Args:
            image (PIL.Image.Image): the image
        Returns:
            pglColorSpace
        '''
        info = getattr(image, "info", {}) or {}
        if info.get("icc_profile"):
            colorSpace = cls.fromICC(info["icc_profile"], warn=warn)
            if colorSpace is not None: return colorSpace
        if info.get("gamma"):
            # PNG gAMA stores the encoding exponent (e.g. 0.45455 for gamma 2.2)
            gamma = 1 / float(info["gamma"])
            return cls(name="sRGB", curve=cls.gammaCurve(gamma), description=f"sRGB primaries, gamma {gamma:.3g} (PNG gAMA)")
        return cls("sRGB", description="sRGB (untagged image)")

    # ================================================================
    @classmethod
    def makeICCProfile(cls, toXYZ, curves, description="pgl display profile"):
        '''
        An ICC (version 4.3) matrix/TRC display profile, as macOS ColorSync uses to convert
        colors to a display: the XYZ of its red, green and blue primaries and a tone curve
        for each (the light, 0-1, each channel gives for evenly spaced drawn values).

        Args:
            toXYZ (array): 3x3 matrix from linear rgb to XYZ (columns are the primaries),
                relative to the display's own white; it is scaled so white has Y = 1
            curves (list of 3 arrays): tone curve of each channel, light (0-1) for drawn
                values evenly spaced from 0 to 1
            description (str): profile name, as macOS shows it
        Returns:
            bytes: the profile
        '''
        import struct
        from datetime import datetime as _datetime
        toXYZ = np.asarray(toXYZ, dtype=float)
        toXYZ = toXYZ / toXYZ.sum(axis=1)[1]
        d50 = np.array([0.9642, 1.0, 0.8249])
        # colorants adapted from the display white to D50 (the profile connection space), and that adaptation (chad)
        chad = cls.adaptation(toXYZ.sum(axis=1), d50)
        colorants = chad @ toXYZ

        fixed = lambda values: b"".join(struct.pack(">i", int(round(v * 65536))) for v in values)
        def text(string):
            encoded = string.encode("utf-16-be")
            return b"mluc" + bytes(4) + struct.pack(">II", 1, 12) + b"enUS" + struct.pack(">II", len(encoded), 28) + encoded
        def curve(values):
            values = np.clip(np.asarray(values, dtype=float), 0, 1)
            return b"curv" + bytes(4) + struct.pack(">I", len(values)) + struct.pack(f">{len(values)}H", *np.round(values * 65535).astype(int))
        tags = [(b"desc", text(description)), (b"cprt", text("No copyright, use freely")), (b"wtpt", b"XYZ " + bytes(4) + fixed(d50)), (b"chad", b"sf32" + bytes(4) + fixed(chad.ravel())),
                (b"rXYZ", b"XYZ " + bytes(4) + fixed(colorants[:, 0])), (b"gXYZ", b"XYZ " + bytes(4) + fixed(colorants[:, 1])), (b"bXYZ", b"XYZ " + bytes(4) + fixed(colorants[:, 2])),
                (b"rTRC", curve(curves[0])), (b"gTRC", curve(curves[1])), (b"bTRC", curve(curves[2]))]

        # tag data after the header and tag table, each starting on a 4 byte boundary
        offset = 128 + 4 + 12 * len(tags)
        table, data = struct.pack(">I", len(tags)), b""
        for signature, content in tags:
            table += signature + struct.pack(">II", offset + len(data), len(content))
            data += content + bytes(-len(content) % 4)
        size = offset + len(data)
        now = _datetime.now()
        header = (struct.pack(">I", size) + bytes(4) + struct.pack(">I", 0x04300000) + b"mntrRGB XYZ " + struct.pack(">6H", now.year, now.month, now.day, now.hour, now.minute, now.second)
                  + b"acspAPPL" + bytes(4) + bytes(8) + bytes(8) + struct.pack(">I", 0) + fixed(d50) + b"pgl " + bytes(16) + bytes(28))
        return header + table + data

    # ================================================================
    @staticmethod
    def getDisplayProfile(displayID):
        '''
        The ICC profile (bytes) macOS uses for a display, or None

        Args:
            displayID (int): CGDirectDisplayID of the display
        '''
        try:
            import Quartz
            colorSpace = Quartz.CGDisplayCopyColorSpace(displayID)
            data = Quartz.CGColorSpaceCopyICCData(colorSpace) if colorSpace is not None else None
            return bytes(data) if data is not None else None
        except Exception as error:
            pglMessages.warning(f"Could not read the color profile of display {displayID}: {error}", level=1)
            return None

    ##########################################################################
    # Display
    ##########################################################################
    # ================================================================
    def getChromaticities(self):
        '''
        CIE 1931 x,y of the red, green and blue primaries (3 x 2) and of white (rgb = 1)
        '''
        XYZ = np.column_stack([self.toXYZ, self.toXYZ.sum(axis=1)])
        xy = (XYZ[:2] / XYZ.sum(axis=0)).T
        return xy[:3], xy[3]

    # ================================================================
    def plotGamut(self, ax, color=(0.1, 0.3, 0.8), label=None, linestyle="--"):
        '''
        Draw the triangle of the primaries and the white point on a chromaticity diagram,
        without changing its zoom

        Args:
            ax (matplotlib.axes.Axes): chromaticity diagram axis
            color: line color
            label (str, optional): legend label; defaults to the description
        '''
        primaries, white = self.getChromaticities()
        triangle = np.vstack([primaries, primaries[:1]])
        pglDisplaySpectralCalibrationData.plotReferenceLine(ax, triangle[:, 0], triangle[:, 1], linestyle, color=color, linewidth=1.2, label=label or self.description)
        pglDisplaySpectralCalibrationData.plotReferenceLine(ax, [white[0]], [white[1]], "x", color=color, markersize=7)

    # ================================================================
    def display(self, fig=None, title=None):
        '''
        Plot the color space: its primaries and white point on the CIE 1931 x,y
        chromaticity diagram (with the sRGB gamut dotted) and its tone curve, with
        the rgb to XYZ matrix. Used by pgl.displaySettings() to show the color
        profile macOS has for a display.

        Args:
            fig (matplotlib.figure, optional): figure to plot into
            title (str, optional): figure title; defaults to the description
        '''
        if fig is None: fig = plt.figure(figsize=(12, 6))
        grid = fig.add_gridspec(1, 2, width_ratios=[1, 1])
        primaries, white = self.getChromaticities()

        # chromaticity diagram
        ax = fig.add_subplot(grid[0, 0])
        pglDisplaySpectralCalibrationData.plotChromaticityDiagram(ax)
        self.plotGamut(ax, color="k", label="profile gamut", linestyle="-")
        for xy, rgb, name in zip(primaries, np.eye(3), "RGB"):
            ax.plot(xy[0], xy[1], "o", markersize=8, markerfacecolor=rgb, markeredgecolor="k", label=f"{name}: x={xy[0]:.3f} y={xy[1]:.3f}")
        ax.plot([], [], "kx", label=f"white: x={white[0]:.4f} y={white[1]:.4f}")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_title("Primaries (dotted: sRGB)", fontsize=9)

        # gamma curve (the profile's tone response curve), with the matrix
        ax = fig.add_subplot(grid[0, 1])
        values = np.linspace(0, 1, 256)
        ax.plot(values, self.decode(values), "k-", linewidth=2, label=f"profile: {self.describeCurve()}")
        for gamma, style in ((1.0, ":"), (2.2, "--")):
            ax.plot(values, np.power(values, gamma), style, color=(0.5, 0.5, 0.5), linewidth=1, label=f"gamma {gamma}")
        ax.set_xlabel("Display value\n(normalized 0-1)")
        ax.set_ylabel("Light output\n(fraction of white)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
        ax.set_title("Gamma curve", fontsize=9)
        matrix = "\n".join("  ".join(f"{value:7.4f}" for value in row) for row in self.toXYZ)
        ax.text(0.98, 0.03, f"rgb to XYZ (white Y = 1):\n{matrix}", transform=ax.transAxes, fontsize=7, family="monospace", ha="right", va="bottom", bbox=dict(facecolor="white", alpha=0.8, edgecolor=(0.8, 0.8, 0.8)))
        fig.suptitle(title or self.description, fontsize=10)
        if fig.get_layout_engine() is None: fig.set_layout_engine("constrained")
        plt.show()

################################################################
# Calibrations of a display as used by an experiment
################################################################
class pglDisplayCalibrations:
    '''
    The calibrations of the display an experiment uses, from
    pglExperiment.getDisplayCalibrations().

    Color conversions take and return the rgb values you draw with in pgl and
    account for the gamma table in use, so they are correct whatever
    calibrateForGamma is set to. A drawn value goes through the gamma table in
    use, then the display's native response (measured with a linear gamma table)
    gives the light from each primary, and the spectral calibration converts that
    light to CIE XYZ. The native response of each channel is its own ramp if the
    spectral calibration measured them (see calibrateSpectrum), otherwise the gray
    luminance calibration for all three.

    Attributes:
        luminance (pglDisplayLuminanceCalibrationData or None)
        spectrum (pglDisplaySpectralCalibrationData or None)
        temporal (pglDisplayTemporalCalibrationData or None): loaded on first use
        gamma (float or None): the calibrateForGamma setting
        gammaTable (tuple of 3 arrays or None): gamma table in use (red, green, blue),
            None for a linear table
        names (dict): the calibration used for each type, e.g. {"luminance":
            "20261220_192804", "spectrum": "20261220_200024"}; a type with no
            calibration is left out

    Example:
        calibrations = session.runs[0].getDisplayCalibrations()
        calibrations.print(verbose=True)   # each calibration in full
        calibrations.display()             # every calibration's plots and validations
        rgb = calibrations.lab2rgb([50, 20, 0])
    '''
    # ================================================================
    def __init__(self, luminance=None, spectrum=None, gammaTable=None, gamma=None, displayName=None, temporalLoader=None, names=None):
        '''
        Args:
            luminance (pglDisplayLuminanceCalibrationData, optional): luminance calibration
            spectrum (pglDisplaySpectralCalibrationData, optional): spectral calibration
            gammaTable (tuple of 3 arrays, optional): gamma table in use, None for a linear table
            gamma (float, optional): the calibrateForGamma setting, for information
            displayName (str, optional): display name, for messages
            temporalLoader (callable, optional): returns the temporal calibration when first asked for
            names (dict, optional): the calibration used for each type, e.g. {"luminance": "20261220_192804"}
        '''
        self.luminance = luminance
        self.names = dict(names or {})
        self.spectrum = spectrum
        self.gamma = gamma
        self.displayName = displayName
        self.gammaTable = None if gammaTable is None or any(table is None for table in gammaTable) else tuple(np.asarray(table, dtype=float) for table in gammaTable)
        self._temporalLoader = temporalLoader
        self._temporal = None
        self._nativeCurves = None

        # without a luminance calibration (or channel ramps), drawn values can't be turned into light
        if spectrum is not None and luminance is None and not spectrum.hasChannelCurves():
            pglMessages.warning(f"Display {displayName} has a spectral (color) calibration but no luminance calibration, so color conversions assume drawn rgb values are proportional to light output. That is only true if the display is already linear; otherwise converted colors will be wrong in both luminance and chromaticity. To fix, run a luminance calibration (pglDisplayCalibration.calibrateLuminance) and select it for the display in pgl.displaySettings().", level=1)

    # ================================================================
    @property
    def temporal(self):
        '''
        Temporal calibration (pglDisplayTemporalCalibrationData), loaded on first use, or None
        '''
        if self._temporal is None and self._temporalLoader is not None: self._temporal = self._temporalLoader()
        return self._temporal

    ##########################################################################
    # Drawn rgb values and light from each primary
    ##########################################################################
    # ================================================================
    def _usesChannelCurves(self):
        '''
        True if conversions use each channel's own ramp from the spectral calibration
        '''
        return self.spectrum is not None and self.spectrum.hasChannelCurves()

    # ================================================================
    def _getNativeCurves(self):
        '''
        The native response of the red, green and blue channels (list of 3, see _buildNativeCurve):
        each channel's own ramp from the spectral calibration if it measured them, otherwise the
        gray luminance calibration for all three. Built on first use; None if it can't be.
        '''
        if self._nativeCurves is not None: return self._nativeCurves
        if self._usesChannelCurves():
            curves = [self._buildNativeCurve(self.spectrum.getChannelCalibration(channel)) for channel in range(3)]
        else:
            curve = self._buildNativeCurve(self.luminance)
            curves = [curve] * 3
        if any(curve is None for curve in curves): return None
        self._nativeCurves = curves
        return curves

    # ================================================================
    @staticmethod
    def _buildNativeCurve(calibration):
        '''
        A native luminance response (measured with a linear gamma table), normalized from
        black (0) to its maximum (1), with forward and inverse interpolators; None if it can't be.

        Args:
            calibration (pglDisplayLuminanceCalibrationData): gray calibration or one channel's ramp
        '''
        # median of each step, extended down to 0 if the lowest values could not be measured
        values, measurements, _, _ = calibration.getMedianMeasurements()
        valid = np.isfinite(measurements)
        values, measurements = np.asarray(values)[valid], np.asarray(measurements)[valid]
        if len(values) < 2:
            pglMessages.warning("Not enough luminance measurements to convert drawn rgb values to light. Rerun the luminance calibration.")
            return None
        extrapolation = calibration.getLowLuminanceExtrapolation(values, measurements)
        if extrapolation is not None:
            values = np.concatenate([extrapolation["values"], values])
            measurements = np.concatenate([extrapolation["luminance"], measurements])

        # normalize, as calculateInverseGamma does
        order = np.argsort(values)
        values, measurements = values[order], measurements[order]
        normalized = (measurements - np.min(measurements)) / (np.max(measurements) - np.min(measurements))

        # keep points that increase in both, so the curve can be inverted (drops noise and flat ends)
        keep = [0]
        for i in range(1, len(values)):
            if values[i] > values[keep[-1]] and normalized[i] > normalized[keep[-1]] + 1e-6: keep.append(i)
        values, normalized = values[keep], normalized[keep]
        if len(values) < 2:
            pglMessages.warning("The luminance calibration does not increase with display value, so drawn rgb values can't be converted to light. Rerun the luminance calibration.")
            return None

        from scipy.interpolate import PchipInterpolator
        return {"values": values, "normalized": normalized, "forward": PchipInterpolator(values, normalized), "inverse": PchipInterpolator(normalized, values)}

    # ================================================================
    @staticmethod
    def _invertTable(table):
        '''
        (table outputs, drawn values) for inverting a gamma table, keeping the first drawn
        value of any flat run so the outputs strictly increase
        '''
        drawn = np.linspace(0, 1, len(table))
        keep = np.concatenate(([True], table[1:] > np.maximum.accumulate(table)[:-1]))
        return table[keep], drawn[keep]

    # ================================================================
    def rgb2linear(self, rgb):
        '''
        Convert drawn rgb values to linear rgb: the light from each primary as a fraction
        (0-1) of its full output above black, through the gamma table in use and the
        display's native response.

        Args:
            rgb (array): rgb values as drawn in pgl (0-1), as (3,) or (n, 3)
        Returns:
            np.ndarray: linear rgb with the same shape, or None if it can't be computed
        '''
        rgb = np.clip(np.asarray(rgb, dtype=float), 0, 1)
        if self.luminance is None and not self._usesChannelCurves(): return rgb
        curves = self._getNativeCurves()
        if curves is None: return None

        # gamma table: drawn value -> value the display receives
        received = rgb.copy()
        if self.gammaTable is not None:
            for channel, table in enumerate(self.gammaTable):
                received[..., channel] = np.interp(rgb[..., channel], np.linspace(0, 1, len(table)), table)

        # native response of each channel: received value -> light
        linear = np.empty_like(received)
        for channel, curve in enumerate(curves):
            linear[..., channel] = curve["forward"](np.clip(received[..., channel], curve["values"][0], curve["values"][-1]))
        return np.clip(linear, 0, 1)

    # ================================================================
    def linear2rgb(self, linear):
        '''
        Convert linear rgb (the light from each primary as a fraction of its full output
        above black) to the rgb values to draw in pgl, through the display's native
        response and the gamma table in use. Values outside 0-1 can't be shown; they are
        clipped with a warning.

        Args:
            linear (array): linear rgb as (3,) or (n, 3)
        Returns:
            np.ndarray: rgb values to draw with the same shape, or None if it can't be computed
        '''
        linear = np.asarray(linear, dtype=float)
        if np.any(linear < -1e-6) or np.any(linear > 1 + 1e-6):
            pglMessages.warning("Some colors are outside what the display can show (out of gamut, or dimmer than black or brighter than white). They were clipped to the nearest displayable rgb values.", level=1)
        linear = np.clip(linear, 0, 1)
        if self.luminance is None and not self._usesChannelCurves(): return linear
        curves = self._getNativeCurves()
        if curves is None: return None

        # native response of each channel: light -> value the display must receive
        received = np.empty_like(linear)
        for channel, curve in enumerate(curves):
            received[..., channel] = curve["inverse"](np.clip(linear[..., channel], curve["normalized"][0], curve["normalized"][-1]))
        received = np.clip(received, 0, 1)

        # gamma table: value the display receives -> drawn value
        rgb = received.copy()
        if self.gammaTable is not None:
            for channel, table in enumerate(self.gammaTable):
                outputs, drawn = self._invertTable(table)
                rgb[..., channel] = np.interp(received[..., channel], outputs, drawn)
        return rgb

    ##########################################################################
    # Color conversion
    ##########################################################################
    # ================================================================
    def _requireSpectrum(self):
        '''
        True if there is a spectral calibration for color conversion, warns otherwise
        '''
        if self.spectrum is not None: return True
        pglMessages.warning(f"Display {self.displayName} has no spectral (color) calibration, which color conversions need. To fix, run pglDisplayCalibration.calibrateSpectrum and select the calibration for the display in pgl.displaySettings().")
        return False

    # ================================================================
    def rgb2XYZ(self, rgb):
        '''
        Convert drawn rgb values to CIE XYZ (Y is luminance in the calibration's units).

        Args:
            rgb (array): rgb values as drawn in pgl (0-1), as (3,) or (n, 3)
        Returns:
            np.ndarray: XYZ with the same shape, or None if it can't be computed
        '''
        if not self._requireSpectrum(): return None
        linear = self.rgb2linear(rgb)
        return None if linear is None else self.spectrum.rgb2XYZ(linear)

    # ================================================================
    def XYZ2rgb(self, XYZ):
        '''
        Convert CIE XYZ to the rgb values to draw in pgl. Colors the display can't show are clipped with a warning.

        Args:
            XYZ (array): XYZ (Y in the calibration's luminance units), as (3,) or (n, 3)
        Returns:
            np.ndarray: rgb values to draw with the same shape, or None if it can't be computed
        '''
        if not self._requireSpectrum(): return None
        linear = self.spectrum.XYZ2rgb(XYZ)
        return None if linear is None else self.linear2rgb(linear)

    # ================================================================
    def rgb2xyY(self, rgb):
        '''
        Convert drawn rgb values to CIE x, y and luminance Y.

        Args:
            rgb (array): rgb values as drawn in pgl (0-1), as (3,) or (n, 3)
        Returns:
            np.ndarray: x, y, Y with the same shape, or None if it can't be computed
        '''
        XYZ = self.rgb2XYZ(rgb)
        return None if XYZ is None else self.spectrum.XYZ2xyY(XYZ)

    # ================================================================
    def xyY2rgb(self, xyY):
        '''
        Convert CIE x, y and luminance Y to the rgb values to draw in pgl.

        Args:
            xyY (array): x, y, Y as (3,) or (n, 3)
        Returns:
            np.ndarray: rgb values to draw with the same shape, or None if it can't be computed
        '''
        if not self._requireSpectrum(): return None
        return self.XYZ2rgb(self.spectrum.xyY2XYZ(xyY))

    # ================================================================
    def rgb2lab(self, rgb, whiteXYZ=None):
        '''
        Convert drawn rgb values to CIE 1976 L*a*b*, with the display white as the reference white by default.

        Args:
            rgb (array): rgb values as drawn in pgl (0-1), as (3,) or (n, 3)
            whiteXYZ (array, optional): reference white; defaults to the display white
        Returns:
            np.ndarray: L*, a*, b* with the same shape, or None if it can't be computed
        '''
        XYZ = self.rgb2XYZ(rgb)
        return None if XYZ is None else self.spectrum.XYZ2lab(XYZ, whiteXYZ)

    # ================================================================
    def lab2rgb(self, lab, whiteXYZ=None):
        '''
        Convert CIE 1976 L*a*b* to the rgb values to draw in pgl.

        Args:
            lab (array): L*, a*, b* as (3,) or (n, 3)
            whiteXYZ (array, optional): reference white; defaults to the display white
        Returns:
            np.ndarray: rgb values to draw with the same shape, or None if it can't be computed
        '''
        if not self._requireSpectrum(): return None
        XYZ = self.spectrum.lab2XYZ(lab, whiteXYZ)
        return None if XYZ is None else self.XYZ2rgb(XYZ)

    # ================================================================
    def getWhiteXYZ(self):
        '''
        CIE XYZ of the display white (drawn rgb [1, 1, 1]); the reference white for Lab
        '''
        if not self._requireSpectrum(): return None
        return self.spectrum.getWhiteXYZ()

    ##########################################################################
    # DKL (cone contrast) color space
    ##########################################################################
    # Smith & Pokorny cone fundamentals as a transform of CIE XYZ: rows give L, M, S.
    # Scaled so L + M = Y, so changes that keep L + M fixed keep luminance fixed.
    # (Defined for Judd-Vos corrected XYZ; with CIE 1931 XYZ the S cone is slightly off.)
    _XYZ2LMS = np.array([[0.15514, 0.54312, -0.03286], [-0.15514, 0.45684, 0.03286], [0.0, 0.0, 0.00801]])

    # ================================================================
    def _getBackgroundLMS(self, background, backgroundXYZ=None):
        '''
        L, M, S cone excitation of the DKL background (drawn rgb, or XYZ), by default the
        display's mid gray: its white at half its maximum light output
        '''
        if backgroundXYZ is not None: XYZ = np.asarray(backgroundXYZ, dtype=float)
        elif background is None: XYZ = self.spectrum.rgb2XYZ([0.5, 0.5, 0.5])
        else: XYZ = self.rgb2XYZ(background)
        return None if XYZ is None else self._XYZ2LMS @ XYZ

    # ================================================================
    def XYZ2dkl(self, XYZ, background=None, backgroundXYZ=None):
        '''
        Convert CIE XYZ to DKL coordinates (Derrington, Krauskopf & Lennie, 1984), the
        cone contrast of a color relative to a gray background, along three axes:
          luminance: luminance contrast, all three cones changing together (-1 is black)
          L-M (red-green): opposite L and M cone changes that keep luminance and S fixed;
              the value is the length of the L and M cone contrast vector, positive toward
              more L (reddish)
          S (blue-yellow): S cone contrast with L and M fixed, positive toward violet,
              negative toward yellow-green
        Colors with luminance 0 have the background's luminance (isoluminant).

        Args:
            XYZ (array): XYZ as (3,) or (n, 3)
            background (array, optional): drawn rgb of the background; defaults to the
                display's mid gray (half the white's light output)
            backgroundXYZ (array, optional): XYZ of the background instead of its drawn
                rgb, e.g. a measured gray
        Returns:
            np.ndarray: luminance, L-M, S with the same shape, or None if it can't be computed
        '''
        if not self._requireSpectrum(): return None
        LMS0 = self._getBackgroundLMS(background, backgroundXYZ)
        return None if LMS0 is None else self.XYZ2dklFromBackground(XYZ, LMS0)

    # ================================================================
    @classmethod
    def XYZ2dklFromBackground(cls, XYZ, LMS0):
        '''
        Convert CIE XYZ to DKL coordinates (see XYZ2dkl) relative to a background given by
        its L, M, S cone excitation (_XYZ2LMS @ the background's XYZ)
        '''
        L0, M0, S0 = LMS0
        delta = np.asarray(XYZ, dtype=float) @ cls._XYZ2LMS.T - LMS0
        # luminance axis: scales all cones together, so it carries the whole change in L + M
        luminance = (delta[..., 0] + delta[..., 1]) / (L0 + M0)
        residual = delta - luminance[..., None] * LMS0
        # what is left changes L and M by equal and opposite amounts, plus S alone
        return np.stack([luminance, residual[..., 0] * np.sqrt(1 / L0**2 + 1 / M0**2), residual[..., 2] / S0], axis=-1)

    # ================================================================
    def dkl2XYZ(self, dkl, background=None):
        '''
        Convert DKL coordinates (luminance, L-M, S cone contrast; see XYZ2dkl) to CIE XYZ.

        Args:
            dkl (array): luminance, L-M, S as (3,) or (n, 3)
            background (array, optional): drawn rgb of the background; defaults to the display's mid gray
        Returns:
            np.ndarray: XYZ with the same shape, or None if it can't be computed
        '''
        if not self._requireSpectrum(): return None
        LMS0 = self._getBackgroundLMS(background)
        return None if LMS0 is None else self.dkl2XYZFromBackground(dkl, LMS0)

    # ================================================================
    @classmethod
    def dkl2XYZFromBackground(cls, dkl, LMS0):
        '''
        Convert DKL coordinates (see XYZ2dkl) to CIE XYZ, relative to a background given by
        its L, M, S cone excitation (_XYZ2LMS @ the background's XYZ)
        '''
        L0, M0, S0 = LMS0
        dkl = np.asarray(dkl, dtype=float)
        LMS = LMS0 * (1 + dkl[..., 0:1])
        lm = dkl[..., 1] / np.sqrt(1 / L0**2 + 1 / M0**2)
        LMS = LMS + np.stack([lm, -lm, dkl[..., 2] * S0], axis=-1)
        return LMS @ np.linalg.inv(cls._XYZ2LMS).T

    # ================================================================
    def rgb2dkl(self, rgb, background=None):
        '''
        Convert drawn rgb values to DKL coordinates (luminance, L-M, S cone contrast; see XYZ2dkl).

        Args:
            rgb (array): rgb values as drawn in pgl (0-1), as (3,) or (n, 3)
            background (array, optional): drawn rgb of the background; defaults to the display's mid gray
        Returns:
            np.ndarray: luminance, L-M, S with the same shape, or None if it can't be computed
        '''
        XYZ = self.rgb2XYZ(rgb)
        return None if XYZ is None else self.XYZ2dkl(XYZ, background)

    # ================================================================
    def dkl2rgb(self, dkl, background=None):
        '''
        Convert DKL coordinates (luminance, L-M, S cone contrast; see XYZ2dkl) to the rgb
        values to draw in pgl. For example, with the default mid gray background:
          [0, 0.12, 0] and [0, -0.12, 0]: isoluminant red and green
          [0, 0, 0.7] and [0, 0, -0.7]: isoluminant violet and yellow-green
          [0.5, 0, 0]: gray at 50% luminance contrast

        Args:
            dkl (array): luminance, L-M, S as (3,) or (n, 3)
            background (array, optional): drawn rgb of the background; defaults to the display's mid gray
        Returns:
            np.ndarray: rgb values to draw with the same shape, or None if it can't be computed
        '''
        XYZ = self.dkl2XYZ(dkl, background)
        return None if XYZ is None else self.XYZ2rgb(XYZ)

    ##########################################################################
    # Conversion of images and movies on the GPU
    ##########################################################################
    # ================================================================
    def makeColorProfile(self, description=None, curveLength=1024):
        '''
        An ICC display profile (bytes) describing the display as it is driven with these
        calibrations, for macOS ColorSync to convert colors to it (colorManagement
        "macOS"): the primaries from the spectral calibration and, as tone curves, the
        light each channel gives for each drawn value through the gamma table in use.
        A profile can only describe primaries whose color does not change with level and
        channels that add, so it is less accurate than pgl's own conversion for displays
        that do not.

        Args:
            description (str, optional): profile name; defaults to one naming the display
            curveLength (int): entries in each tone curve
        Returns:
            bytes or None: the profile, or None (with a warning) without the calibrations it needs
        '''
        if not self._requireSpectrum(): return None
        if self.luminance is None and not self._usesChannelCurves():
            pglMessages.warning(f"A color profile for display {self.displayName} needs a luminance calibration (or channel ramps in the spectral calibration) for its tone curves. Run pglDisplayCalibration.calibrateLuminance and select it in pgl.displaySettings().")
            return None
        black, primaries = self.spectrum.rgb2XYZ(np.zeros(3)), self.spectrum.rgb2XYZ(np.eye(3))
        linear = self.rgb2linear(np.repeat(np.linspace(0, 1, curveLength)[:, None], 3, axis=1))
        if black is None or primaries is None or linear is None: return None
        if description is None: description = f"pgl {self.displayName or 'display'}" + (f", calibrateForGamma {self.gamma:g}" if self.gamma is not None else "")
        return pglColorSpace.makeICCProfile((primaries - black).T, [linear[:, channel] for channel in range(3)], description=description)

    # ================================================================
    def getSourceConversion(self, whiteLuminance=None, displayProfile=None, lutLength=1024, tableSize=65):
        '''
        The display side of the conversion that mglMetal applies on the GPU to
        images and movies whose values are in a source color space (pglColorSpace,
        such as sRGB). A source color with XYZ (white has Y = 1) is shown as

            display black + whiteLuminance * XYZ

        so source white is D65 at whiteLuminance. The display's primaries come
        from the spectral calibration, or else from displayProfile (the profile
        macOS has for the display, from pglDisplaySettings.getColorProfile),
        with whiteLuminance then relative to the display's white.

        Args:
            whiteLuminance (float, optional): luminance of source white, in the
                spectral calibration's units (cd/m2); defaults to the brightest D65
                white the display can show. Brighter values clip bright colors.
            displayProfile (pglColorSpace, optional): the display's profile, used
                when there is no spectral calibration
            lutLength (int): entries in the encode lookup table
            tableSize (int): size n of the n x n x n color table made when the spectral
                calibration's colorModel is "levels" (see below)

        Returns:
            dict or None: "fromXYZ" (3x3 matrix from XYZ to linear display rgb, with
            the primaries at full level), "lut" (lutLength x 3 values to draw for linear
            rgb 0..1 of each primary, through the native response and the gamma table in
            use), "table" (with colorModel "levels": tableSize^3 x 3 values to draw for
            linear display rgb on a grid, red fastest, which mglMetal uses instead of lut,
            accounting for primaries whose color changes with level; otherwise None),
            "tableRange" (2 x 3: lowest and highest linear r, g, b of the table, which
            extends past 0..1 to cover every color the display can show; grid point i of
            a channel is at (cbrt(low) + i/(n-1) * (cbrt(high) - cbrt(low)))^3 with
            signed cube roots), "whiteLuminance", "maxWhiteLuminance", "black" (XYZ),
            "displayToXYZ" (3x3) and "source" (str)
        '''
        # matrix from linear display rgb to XYZ, and black
        if self.spectrum is not None:
            black = self.spectrum.rgb2XYZ(np.zeros(3))
            primaries = self.spectrum.rgb2XYZ(np.eye(3))
            if black is None or primaries is None: return None
            displayToXYZ = (primaries - black).T
            source = "spectral calibration"
        elif displayProfile is not None:
            black = np.zeros(3)
            displayToXYZ = np.asarray(displayProfile.toXYZ, dtype=float)
            source = f"display profile ({displayProfile.description})"
        else:
            pglMessages.warning(f"Display {self.displayName} has no spectral (color) calibration and no display profile, so images and movies can't be converted to it. To fix, run pglDisplayCalibration.calibrateSpectrum, or use colorManagement 'macOS'.")
            return None

        # brightest D65 white that the display can show
        linearWhite = np.linalg.solve(displayToXYZ, pglColorSpace.xy2XYZ(pglColorSpace.d65))
        if np.any(linearWhite <= 0):
            pglMessages.warning(f"D65 white is outside the gamut of display {self.displayName} ({source}), so images and movies can't be converted to it. Check the calibration.")
            return None
        maxWhiteLuminance = 1 / np.max(linearWhite)
        if whiteLuminance is None: whiteLuminance = maxWhiteLuminance
        elif whiteLuminance > maxWhiteLuminance * (1 + 1e-6):
            pglMessages.warning(f"Source white at {whiteLuminance:.4g} is brighter than the brightest D65 white display {self.displayName} can show ({maxWhiteLuminance:.4g}), so bright colors will be clipped.", level=1)
        fromXYZ = np.linalg.inv(displayToXYZ) * whiteLuminance

        # encode table: linear rgb of each primary -> value to draw
        grid = np.repeat(np.linspace(0, 1, lutLength)[:, None], 3, axis=1)
        if self.luminance is not None or self._usesChannelCurves():
            lut = self.linear2rgb(grid)
            if lut is None: return None
        elif self.spectrum is None and displayProfile is not None:
            # the profile's tone curve, then the gamma table in use
            lut = displayProfile.encode(grid)
            if self.gammaTable is not None:
                for channel, table in enumerate(self.gammaTable):
                    outputs, drawn = self._invertTable(table)
                    lut[:, channel] = np.interp(lut[:, channel], outputs, drawn)
        else:
            # no luminance calibration: assume the display is linear (warned in __init__)
            lut = grid

        # color table, for primaries whose color changes with level: what the full level
        # primaries call for at each grid point, solved with each primary's color at its level
        table, tableRange = None, np.array([[0.0, 0, 0], [1, 1, 1]])
        if self.spectrum is not None and self.spectrum.colorModel == "levels" and self._usesChannelCurves() and tableSize > 1:
            tableRange = self.spectrum.getColorTableRange(displayToXYZ, black)
            # grid evenly spaced in the signed cube root of each channel
            root = np.cbrt(tableRange)
            grid = [np.linspace(root[0, c], root[1, c], int(tableSize)) ** 3 for c in range(3)]
            blue, green, red = np.meshgrid(grid[2], grid[1], grid[0], indexing="ij")
            nominal = np.column_stack([red.ravel(), green.ravel(), blue.ravel()])
            linear = self.spectrum.XYZ2rgb(nominal @ displayToXYZ.T + black)
            table = self.linear2rgb(np.clip(linear, 0, 1)) if linear is not None else None
        return {"fromXYZ": fromXYZ, "lut": lut, "table": table, "tableRange": tableRange, "whiteLuminance": float(whiteLuminance), "maxWhiteLuminance": float(maxWhiteLuminance), "black": np.asarray(black, dtype=float), "displayToXYZ": displayToXYZ, "source": source}

    # ================================================================
    def print(self, verbose=False):
        '''
        Print which calibrations are available, how drawn rgb values are converted, and
        the color conversions they allow

        Args:
            verbose (bool): also print each calibration in full (luminance, spectral and temporal)
        '''
        pglMessages.printHeader(f"Calibrations for display {self.displayName}")
        for label, calibrationType, calibration in (("Luminance", "luminance", self.luminance), ("Spectrum", "spectrum", self.spectrum)):
            measured = getattr(calibration, "creationDateTime", None)
            name = self.names.get(calibrationType)
            if calibration is None: description = f"{name} (not available)" if name else "none"
            else: description = (name or "loaded") + (f" (measured {measured:%Y-%m-%d %H:%M})" if measured is not None else "")
            pglMessages.print(f"{label}: {description}")
        # named only: the temporal calibration is loaded when first used
        pglMessages.print(f"Temporal: {self.names.get('temporal') or 'none'}")
        if self.gammaTable is None:
            tableDescription = "linear"
        else:
            tableDescription = f"{len(self.gammaTable[0])} entries"
        pglMessages.print(f"calibrateForGamma: {self.gamma}, gamma table in use: {tableDescription}")
        if self.spectrum is not None and self.luminance is not None:
            white, gray = self.getWhiteXYZ(), self.rgb2XYZ([0.5, 0.5, 0.5])
            if white is not None and gray is not None:
                pglMessages.print(f"White luminance: {white[1]:.2f}, drawn rgb [0.5, 0.5, 0.5] luminance: {gray[1]:.2f} (L* {self.rgb2lab([0.5, 0.5, 0.5])[0]:.1f})")

        # the conversions these calibrations allow
        if self.spectrum is not None:
            pglMessages.print("Color conversions: rgb2XYZ/XYZ2rgb, rgb2xyY/xyY2rgb, rgb2lab/lab2rgb, rgb2dkl/dkl2rgb, XYZ2dkl/dkl2XYZ, rgb2linear/linear2rgb, getWhiteXYZ")
        elif self.luminance is not None:
            pglMessages.print("Color conversions: rgb2linear/linear2rgb only (XYZ, xyY, Lab and DKL need a spectral calibration)")
        else:
            pglMessages.print("Color conversions: none (no luminance or spectral calibration)")

        # each calibration in full
        if verbose:
            for calibration in (self.luminance, self.spectrum, self.temporal):
                if calibration is not None: calibration.print()

    # ================================================================
    def display(self):
        '''
        Plot every calibration: for the luminance, spectral and temporal calibrations
        in turn, each view its getDisplayViews() lists (the calibration itself, then
        e.g. gamma validations, bit depth, channel curves, color and image validations),
        one figure each

        Returns:
            list of matplotlib figures (empty, after a warning, if there are no calibrations)
        '''
        import matplotlib.pyplot as plt
        figures = []
        for calibration in (self.luminance, self.spectrum, self.temporal):
            if calibration is None: continue
            for view in calibration.getDisplayViews():
                figure = plt.figure(figsize=(10, 6))
                calibration.display(fig=figure, view=view)
                figures.append(figure)
        if not figures: pglMessages.warning(f"Display {self.displayName} has no calibrations to display.", level=1)
        return figures
