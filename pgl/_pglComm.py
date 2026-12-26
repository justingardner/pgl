################################################################
# socket.py: manages the unix socket which is used to 
#            communicate with the standalone mgl engine for
#            pgl psychophysics and experiment library
################################################################
import sys, time, struct, subprocess, os, re
from socket import socket, AF_UNIX, SOCK_STREAM
import numpy as np
import time
from .pglMessages import pglMessages

class _pglComm:
    # init variables
    s = None
    socketName = None
    verbose = 1
    # command results format this code reads (mglProtocolVersion in mglCommandTypes.h)
    protocolVersion = None
    # whether mglMetal sends detailed results (drawableAcquired and GPU stage times), see setResultsDetail
    resultsDetail = False
    # measured presentation times by frame number, as they arrive with replies (bounded, newest kept)
    measuredPresentations = None
    measuredPresentationsLimit = 100000

    # Init Function
    def __init__(self, socketName, pgl=None, timeout=10):
        # keep pgl reference
        self.pgl = pgl
        self.measuredPresentations = {}

        # initialize start time
        startTime = time.time()
        attempt = 0

        # display what we are doing
        pglMessages.print("(pgl:_pglComm) ", end="", flush=True)
        while True:
            try:
                self.s = socket(AF_UNIX, SOCK_STREAM)
                self.s.connect(socketName)
                self.socketName = socketName
                pglMessages.print(f"Connected to: {socketName}")
                return
            except (FileNotFoundError, ConnectionRefusedError):
                # Keep trying until timeout
                elapsed = time.time() - startTime
                if elapsed > timeout:
                    pglMessages.warning(f"\nTimeout: Could not connect to socket: {socketName}",level=1)
                    self.s = None
                    return None
                # Print a dot for feedback
                pglMessages.print(".", end="", flush=True)
                time.sleep(0.5)  # Wait before retrying

    def isOpen(self):
        """
        Check if the socket is open.
        """
        return self.s is not None

    
    def close(self):
        """Close the underlying client socket without unlinking the server path.

        The renderer owns the listening socket pathname. Closing a client
        connection must not remove that pathname while the renderer is alive.
        """
        connection = self.s
        if connection is None: return True

        try:
            connection.close()
        finally:
            # Never reuse a connection whose close was attempted, even if
            # close() raised. Let the caller report the failure.
            self.s = None

        return True
    
    def write(self, message):
        """
        Write a message to the socket.
        """
        # check socket
        if not self.s:
            pglMessages.warning(f"Not connected to socket",level=1)
            return
        # Pack data for sending
        if type(message) == np.uint16:
            packed = struct.pack('@H', message)
        # single int value
        elif type(message) == np.uint32:
            # Pack as 4-byte unsigned int
            packed = struct.pack('@I', message)        
        # single float value
        elif type(message) == float or type(message) == np.float32:
            # Pack as 4-byte double float
            packed = struct.pack('@f', message)
        elif type(message) == np.double or type(message) == np.float64:
            # Pack as 8-byte double float
            packed = struct.pack('@d', message)
        # array of floats
        elif isinstance(message, np.ndarray) and np.issubdtype(message.dtype, np.float32):
            # pack as 4 byte floats
            packed = message.astype(np.float32).tobytes()
        # array of doubles
        elif isinstance(message, np.ndarray) and np.issubdtype(message.dtype, np.float64):
            # pack as 8 byte doubles
            packed = message.astype(np.float64).tobytes()
        elif isinstance(message, str):
            # String, encode as utf-16
            encoded = message.encode('utf-16le')
            # prepend length as uint32 (number of code units)
            lengthPrefix = struct.pack('@I', len(encoded)//2)
            packed = lengthPrefix + encoded
        else:
            raise TypeError("Unsupported data type")

        try:
            if self.verbose>=3:pglMessages.message(f"Sending message with length {len(packed)} bytes")
             # if we are logging commands for replay, log the command values
            if self.pgl.commandRecording: self.pgl.logCommandData(packed)
            # send the packed data
            self.s.sendall(packed)
            if self.verbose > 1: pglMessages.message(f"Message sent: {message}")
        except Exception as e:
            pglMessages.warning(f"Error sending message: {e}")
    
    def writeCommand(self, commandName):
        """
        Write a command to the socket by its name.

        Args:
            commandName (str): The name of the command to send.
        
        Returns:
            bool: True if the command was sent successfully, False otherwise.
        """
        if not self.s:
            pglMessages.warning(f"Not connected to socket",level=1)
            return False
        
        # get the command value from the string
        commandValue = self.getCommandValue(commandName)
        if commandValue is None:
            pglMessages.warning(f"Command '{commandName}' not found",level=1)
            return False
        
        # display command if high verbosity is set
        if self.verbose>1:
            pglMessages.message(f"Sending command: {commandName} (value: {commandValue})")

        # if we are logging commands for replay, log the command
        if self.pgl.commandRecording: self.pgl.logCommandValue(commandValue)

        # write the command value to the socket
        self.write(commandValue)
        return True

    def writeCommandWithValue(self, commandName, value):
        """
        Write a command and its one uint32 argument in a single send, so that they
        arrive together. Use for a command that an older mglMetal may not know: it
        acknowledges the command, then discards the data that has arrived, which
        then includes the argument (sent separately, a late argument would be read
        as further commands).

        Returns:
            bool: True if the command was sent, False otherwise.
        """
        if not self.s:
            pglMessages.warning("Not connected to socket", level=1)
            return False
        commandValue = self.getCommandValue(commandName)
        if commandValue is None:
            pglMessages.warning(f"Command '{commandName}' not found", level=1)
            return False
        packedValue = struct.pack('@I', np.uint32(value))
        # log the command and its argument for replay like writeCommand and write do
        if self.pgl.commandRecording:
            self.pgl.logCommandValue(commandValue)
            self.pgl.logCommandData(packedValue)
        try:
            self.s.sendall(struct.pack('@H', commandValue) + packedValue)
        except Exception as e:
            pglMessages.warning(f"Error sending message: {e}")
            return False
        return True
    def replayCommand(self, commandData):
        """
        Replay a command to the socket.
        
        Args:
            commandValue (int): The value of the command to send.
            commandData (bytes, optional): Additional data associated with the command.
        
        Returns:
            bool: True if the command was sent successfully, False otherwise.
        """
        if not self.s:
            pglMessages.warning("Not connected to socket",level=1)
            return False
        
        for chunk in commandData: self.s.sendall(chunk)
 
        # read the command results
        commandResults = self.readCommandResults()
        
        return True
    
    def getCommandValue(self,commandName):
        """
        Get the value of a command by its name.
        """
        return(self.commandValues.get(commandName))
    def getCommandName(self,commandValue):
        """
        Get the name of a command by its value.
        """
        return(self.commandNames.get(commandValue))
    
    def readCommand(self):
        """
        Read a command code from the socket. A command code is a single
        uint16 value (matching the Swift mglCommandCode enum, which has an
        underlying type of uint16_t) written by writeCommand.

        Returns:
            str: The command name (e.g. "mglSendString"), or None if the
                 value could not be read or is not a known command. The raw
                 numeric value is available via self.getCommandName if needed.
        """
        if not self.s:
            pglMessages.warning("Not connected to socket",level=1)
            return None

        try:
            # read the raw command value as a uint16
            commandValue = self.read(np.uint16)
            if commandValue is None:
                pglMessages.warning("Error reading command code")
                return None
            # convert to a plain python int so it can be used as a dict key
            commandValue = int(commandValue)

            # look up the command name from the value
            commandName = self.getCommandName(commandValue)
            if commandName is None:
                pglMessages.warning(f"Unknown command code: {commandValue}")
                # still return the raw value so caller can decide what to do
                return commandValue

            # display command if high verbosity is set
            if self.verbose > 1:
                pglMessages.message(f"Read command: {commandName} (value: {commandValue})")

            return commandName

        except Exception as e:
            pglMessages.warning(f"Error reading command code: {e}")
            return None
        
    def read(self, dataType, numRows=1, numCols=1, numSlices=1):
        """
        Read a message from the socket.
        """
        if not self.s:
            pglMessages.warning(f"Not connected to socket",level=1)
            return None

        try:
            # Read the appropriate number of bytes based on the data type
            numBytes = np.dtype(dataType).itemsize*numRows*numCols*numSlices
            packed = self.recvBlocking(numBytes)
            # check length of packed data
            if len(packed) != numBytes:
                pglMessages.warning(f"Expected {numBytes} bytes ({numRows}x{numCols}x{numSlices} of {np.dtype(dataType).itemsize}), but received {len(packed)} bytes")
                return None
            else:
                # unpack the data and reshape it
                return np.squeeze(np.frombuffer(packed, dtype=dataType).reshape((numRows, numCols, numSlices)))
        except Exception as e:
            pglMessages.warning(f"Error reading message: {e}")
            return None
    
    def readString(self):
        """
        Read a string from the socket that was written using the Swift
        writeString function. That function first sends a uint16 with the
        number of utf-16 code units, followed by the string encoded as
        utf-16 (little endian) code units.

        Returns:
            str: The decoded string, or None if an error occurs.
        """
        if not self.s:
            pglMessages.warning(f"Not connected to socket",level=1)
            return None

        try:
            # read the length prefix (number of utf-16 code units) as uint16
            codeUnitCount = self.read(np.uint16)
            if codeUnitCount is None:
                pglMessages.warning(f"Error reading string length")
                return None
            # convert to a plain python int for byte math
            codeUnitCount = int(codeUnitCount)

            # each utf-16 code unit is 2 bytes
            numBytes = codeUnitCount * 2

            # handle empty string
            if numBytes == 0:
                return ""

            # read the raw utf-16 bytes
            packed = self.recvBlocking(numBytes)
            if len(packed) != numBytes:
                pglMessages.warning(f"Expected {numBytes} bytes, but received {len(packed)} bytes")
                return None

            # decode as little endian utf-16
            return bytes(packed).decode('utf-16le')

        except Exception as e:
            pglMessages.warning(f"Error reading string: {e}")
            return None
    
    def readArray(self, dataType):
        """
        Read a message from the socket.
        """
        if not self.s:
            pglMessages.warning(f"Not connected to socket",level=1)
            return None

        try:
            # read number of elements in array
            numElements = self.read(np.uint32)
            # Read the appropriate number of bytes based on the data type
            numBytes = np.dtype(dataType).itemsize*numElements
            packed = self.recvBlocking(numBytes)
            # check length of packed data
            if len(packed) != numBytes:
                pglMessages.warning(f"Expected {numBytes} bytes ({numElements} of {np.dtype(dataType).itemsize}), but received {len(packed)} bytes")
                return None
            else:
                # unpack the data and reshape it
                return np.frombuffer(packed, dtype=dataType)
        except Exception as e:
            pglMessages.warning(f"Error reading message: {e}")
            return None

    def recvBlocking(self, numBytes):
        '''
        Receive exactly numBytes from the socket. Will block until all bytes are received.
        '''
        bytesReceived = 0
        packed = bytearray()  # Use a bytearray to collect the bytes

        while bytesReceived < numBytes:
            chunk = self.s.recv(numBytes - bytesReceived)  # Receive remaining bytes
            if not chunk:  # If chunk is empty, the connection has been closed
                raise ConnectionError("(pgl:_pglComm:recvBlocking) Connection closed unexpectedly")
            packed.extend(chunk)  # Append the received chunk to the packed bytearray
            bytesReceived += len(chunk)  # Update the count of received bytes

        return packed

    def waitForData(self, timeout):
        '''
        Wait up to timeout seconds for data from mglMetal. Returns True if data is
        ready to read. Use before reading the reply to a command that an older
        mglMetal may not know (it discards unknown commands without replying),
        so that the read does not block forever.
        '''
        if not self.s: return False
        import select
        readable, _, _ = select.select([self.s], [], [], timeout)
        return bool(readable)

    def readAck(self):
        """
        Read an acknowledgment from the socket.
        
        Returns:
            float: The acknowledgment time from the socket, or None if an error occurs.
        """
        if not self.s:
            pglMessages.warning("Not connected to socket",level=1)
            return None
        
        try:
            ack = self.read(np.double)
            if ack is None:
                pglMessages.warning(f"Error reading acknowledgment")
                return None
            return ack
        except Exception as e:
            pglMessages.warning(f"Error reading acknowledgment: {e}")
            return None
    def readCommandResults(self, ack=None, nCommands=1):
        """
        Read the results from the socket after sending a command.
        
        Returns:
            np.ndarray: The results read from the socket, or None if an error occurs.
        """
        if not self.s:
            pglMessages.warning(f"Not connected to socket",level=1)
            return None
        
        try:
            commandResults = {}
            # Read ack if not passed in
            if ack is None:
                commandResults['ack'] = self.read(np.double)
            else:
                commandResults['ack'] = ack

            # Each field comes for all commands before the next field (mglProtocolVersion 2,
            # see sendResults in mglCommandInterface.swift); read them in one receive.
            fields = [
                ('commandCode', np.uint16), ('success', np.uint32), ('processedTime', np.double),
                ('frameNumber', np.uint32), ('presentationTarget', np.double),
            ]
            if self.resultsDetail:
                fields += [(name, np.double) for name in ('drawableAcquired', 'vertexStart', 'vertexEnd', 'fragmentStart', 'fragmentEnd')]
            packed = self.recvBlocking(sum(np.dtype(dataType).itemsize for _, dataType in fields) * nCommands)
            offset = 0
            for name, dataType in fields:
                values = np.frombuffer(packed, dtype=dataType, count=nCommands, offset=offset)
                offset += values.nbytes
                commandResults[name] = values[0] if nCommands == 1 else values.copy()

            # Then the measured presentation times that arrived since the last reply.
            measuredCount = int(self.read(np.uint32))
            measuredFrames = np.empty(0, dtype=np.uint32)
            measuredTimes = np.empty(0, dtype=np.double)
            if measuredCount > 0:
                packed = self.recvBlocking(measuredCount * (4 + 8))
                measuredFrames = np.frombuffer(packed, dtype=np.uint32, count=measuredCount).copy()
                measuredTimes = np.frombuffer(packed, dtype=np.double, count=measuredCount, offset=4 * measuredCount).copy()
                self._keepMeasuredPresentations(measuredFrames, measuredTimes)
            commandResults['measuredFrameNumbers'] = measuredFrames
            commandResults['measuredPresentedTimes'] = measuredTimes

            # presentationMeasured: when each frame was shown, if that is known yet (NaN until it
            # arrives with a later reply, 0 when macOS did not show it). drawablePresented: the
            # best time known now, the measured time when known, otherwise the target (also for
            # a frame reported not shown, which presentationMeasured marks with 0).
            frameNumbers = np.atleast_1d(commandResults['frameNumber'])
            measured = np.array([self.measuredPresentations.get(int(frame), np.nan) if frame else np.nan for frame in frameNumbers])
            target = np.atleast_1d(commandResults['presentationTarget']).astype(np.double)
            best = np.where(np.isfinite(measured) & (measured > 0), measured, np.where(frameNumbers > 0, target, 0.0))
            commandResults['presentationMeasured'] = measured[0] if nCommands == 1 else measured
            commandResults['drawablePresented'] = best[0] if nCommands == 1 else best
            return(commandResults)
        
        except Exception as e:
            pglMessages.warning(f"Error reading results: {e}")
            return None

    ################################################################
    # Keep measured presentation times by frame number
    ################################################################
    def _keepMeasuredPresentations(self, frameNumbers, times):
        """Remember measured presentation times as they arrive, keeping the newest ones."""
        if self.measuredPresentations is None: self.measuredPresentations = {}
        for frame, time_ in zip(frameNumbers, times): self.measuredPresentations[int(frame)] = float(time_)
        # a flush recording keeps every measured time for the whole run (this dictionary keeps only the newest)
        if getattr(self.pgl, "flushRecording", False) and getattr(self.pgl, "_presentationLog", None) is not None:
            self.pgl._presentationLog.addMeasured(frameNumbers, times)
        excess = len(self.measuredPresentations) - self.measuredPresentationsLimit
        if excess > 0:
            for frame in sorted(self.measuredPresentations)[:excess]: del self.measuredPresentations[frame]

    ################################################################
    # Check the command results format
    ################################################################
    def checkProtocolVersion(self):
        """
        Ask mglMetal for its command results format and compare it with the one this code reads
        (mglProtocolVersion in mglCommandTypes.h). An mglMetal that predates the question
        acknowledges it but sends no answer, so wait for the answer with a timeout.

        Returns:
            bool: True if they match. Otherwise warns how to fix it and returns False.
        """
        fix = (
            "Rebuild mglMetal from the mgl repository (mgl/metal/mglMetal.xcodeproj) together with "
            "this pgl, or pass mglMetalPath= to pglBase.open() to use a matching mglMetal.app."
        )
        if self.protocolVersion is None:
            pglMessages.warning(f"mglCommandTypes.h does not define mglProtocolVersion, so pgl cannot check that mglMetal sends results it can read. Update pgl/metal/mglCommandTypes.h from the mgl repository.")
            return False
        if not self.writeCommand("mglGetProtocolVersion"): return False
        ack = self.readAck()
        if ack is None: return False
        if not self.waitForData(2.0):
            pglMessages.warning(f"mglMetal ({self.pgl.metalAppName if self.pgl is not None else 'app'}) is older than this pgl and sends command results in a format pgl can no longer read. {fix}")
            return False
        appVersion = int(self.read(np.uint32))
        if self.readCommandResults(ack) is None: return False
        if appVersion != self.protocolVersion:
            pglMessages.warning(f"mglMetal sends command results format {appVersion}, but this pgl reads format {self.protocolVersion}. {fix}")
            return False
        return True

    ################################################################
    # Turn detailed command results on or off
    ################################################################
    def setResultsDetail(self, detail):
        """
        Turn mglMetal's detailed command results on or off. They add drawableAcquired and the GPU
        vertex and fragment stage times (in seconds) to every reply, starting with this command's
        own reply. pgl turns them on for profileMode 2.

        Returns:
            bool: True if mglMetal confirmed the change.
        """
        if not self.writeCommandWithValue("mglSetResultsDetail", 1 if detail else 0): return False
        ack = self.readAck()
        if ack is None: return False
        self.resultsDetail = bool(detail)
        commandResults = self.readCommandResults(ack)
        return commandResults is not None and bool(commandResults.get("success"))



    def parseCommandValues(self, filename="mglCommandTypes.h"):
        """
        Parse the command values from the mglCommandTypes.h file.

        This function reads the mglCommandTypes.h file, extracts command names and their values,
        and returns a dictionary mapping command names to their corresponding values.

        """
        self.commandValues = {}

        # check for file
        if not os.path.isfile(filename):
            pglMessages.warning(f"Error: File not found: {filename}")
            # close connection, since we are now screwed
            self.close()
            return
        
        with open(filename, "r") as f:
            lines = f.readlines()

        inEnum = False

        for line in lines:
            line = line.strip()

            # Start of the enum
            if line.startswith("typedef enum mglCommandCode"):
                inEnum = True
                continue

            if inEnum:
                # End of the enum
                if line.startswith("}"): 
                    inEnum = False
                    break

                # Match lines like: mglPing = 0,
                match = re.match(r"(mgl\w+)\s*=\s*([0-9]+|UINT16_MAX)", line)
                if match:
                    name, valueStr = match.groups()
                    if valueStr == "UINT16_MAX":
                        value = np.uint16(0xFFFF)
                    else:
                        value = np.uint16(int(valueStr))
                    self.commandValues[name] = value
        # now let's make a reverse lookup dictionary
        self.commandNames = {v: k for k, v in self.commandValues.items()}

        # the command results format this pgl reads, checked against mglMetal by checkProtocolVersion
        self.protocolVersion = None
        for line in lines:
            match = re.match(r"\s*#define\s+mglProtocolVersion\s+([0-9]+)", line)
            if match: self.protocolVersion = int(match.group(1))

    def getPID(self):
        """Find the unique mglMetal process associated with this socket path.

        Use machine-readable lsof output rather than matching human-readable
        lines. Never return the Python client or guess between renderers.
        """
        import psutil

        if not self.socketName: return None

        try:
            result = subprocess.run(
                ["lsof", "-t", "-a", "-U", self.socketName],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )

            # lsof normally returns 1 when no matching open file was found.
            if result.returncode not in (0, 1):
                pglMessages.warning(f"Could not inspect socket {self.socketName}: {result.stderr.strip()}")
                return None

            rendererPIDs = set()
            for line in result.stdout.splitlines():
                if not line.strip().isdigit(): continue
                pid = int(line.strip())
                if pid == os.getpid(): continue

                try:
                    if psutil.Process(pid).name() == "mglMetal": rendererPIDs.add(pid)
                except psutil.NoSuchProcess:
                    # The process may have exited during inspection.
                    continue

            if len(rendererPIDs) == 1: return rendererPIDs.pop()

            if len(rendererPIDs) > 1:
                pglMessages.warning(f"Multiple mglMetal processes found for {self.socketName}; refusing to select one.")

            return None

        except (OSError, subprocess.TimeoutExpired, psutil.Error) as error:
            pglMessages.warning(f"Could not identify renderer for {self.socketName}: {error}")
            return None    
   
class pglSerial:
    '''
    Class representing a serial communication interface.    
    '''
    # USB vendor IDs of common USB to serial adapters, used to rank
    # candidate ports when discovering which one a device is on
    usbSerialVendors = {
        0x0403: "FTDI",
        0x067B: "Prolific",
        0x06CD: "Keyspan",
        0x10C4: "Silicon Labs",
        0x1A86: "WCH",
        0x0557: "ATEN",
        0x2478: "Tripp Lite",
    }
    # words in a port name or description that suggest a USB to serial adapter
    usbSerialKeywords = ("usbserial", "usb-serial", "usb serial", "uart", "keyspan", "usa19", "ftdi", "pl2303", "cp210", "ch34", "serial")
    # ports that are never an external serial device
    excludedPortKeywords = ("bluetooth", "debug-console", "wlan-debug")

    # ================================================================
    def __init__(self, port=None, baudrate=9600, dataLen=8, parity='n', stopBits=1, timeout=1):
        '''
        Initialize the serial communication interface.
        Args:
            port (str, optional): The serial port to connect to. If None, will discover candidate ports and ask the user to choose one.
            baudrate (int, optional): The baud rate for the serial communication. Default is 9600.
            dataLen (int, optional): The number of data bits. Default is 8.
            parity (str, optional): The parity bit ('e','o','n'). Default is 'n' (none).
            stopBits (int, optional): The number of stop bits. Default is 1.
            timeout (float, optional): The read timeout in seconds. Default is 1 second.
        '''
        self.serial = None
        self.port = None
        # the last error opening or using the port, and whether the port stopped working (e.g. unplugged)
        self.lastError = None
        self.lost = False
        try:
            import serial
        except ImportError:
            self.lastError = "The pyserial library is not installed. Install it with: python -m pip install pyserial"
            pglMessages.warning(self.lastError)
            return

       # parse arguments
        parityMap = {
              'e': serial.PARITY_EVEN,
              'o': serial.PARITY_ODD,
              'n': serial.PARITY_NONE}
        parity = parityMap.get(parity.lower(), serial.PARITY_NONE)
        
        # get the dataLen
        dataLenMap = {
            5: serial.FIVEBITS,
            6: serial.SIXBITS,
            7: serial.SEVENBITS,
            8: serial.EIGHTBITS}    
        dataLen = dataLenMap.get(dataLen, serial.EIGHTBITS)
        
        # get the stopBits
        stopBitsMap = {
            1: serial.STOPBITS_ONE,
            1.5: serial.STOPBITS_ONE_POINT_FIVE,
            2: serial.STOPBITS_TWO}
        stopBits = stopBitsMap.get(stopBits, serial.STOPBITS_ONE)
        
        # get port if not provided
        if port is None:
            portInfo = pglSerial.discoverPort()
            if portInfo is None: return
            port = portInfo["device"]

        try:
            # open port
            self.serial = serial.Serial(port, baudrate, timeout=timeout, bytesize=dataLen, parity=parity, stopbits=stopBits)
            self.port = port
            pglMessages.message(f"Connected to serial port: {port} at {baudrate} baud.")
        
        except Exception as e:
            # check for error on opening port
            self.lastError = str(e)
            pglMessages.warning(f"Error connecting to serial port {port}: {e}")
            self.serial = None

    # ================================================================
    def _lose(self, error):
        '''
        The port failed while in use (e.g. the adapter was unplugged, giving
        "Device not configured"): warn once, record the error and close the port,
        so that later reads and writes return quietly and isOpen() is False.
        '''
        self.lastError = str(error)
        if not self.lost: pglMessages.warning(f"Serial port {self.port} stopped working: {error}. Unplug the USB-serial adapter, plug it back in and connect again.")
        self.lost = True
        try:
            self.serial.close()
        except Exception:
            pass
        self.serial = None

    ################################################################
    # Port discovery
    ################################################################
    # ================================================================
    @staticmethod
    def listPorts():
        '''
        List the serial ports on this computer, leaving out ports that are
        never an external device (e.g. Bluetooth). Each port is a dict with
        device, description, manufacturer, vid, pid, serialNumber and location.
        '''
        try:
            import serial.tools.list_ports
        except ImportError:
            pglMessages.warning("pyserial is not installed. Install it with: python -m pip install pyserial")
            return []

        ports = []
        for p in serial.tools.list_ports.comports():
            text = f"{p.device} {p.description}".lower()
            if any(keyword in text for keyword in pglSerial.excludedPortKeywords): continue
            ports.append({"device": p.device, "description": p.description or "", "manufacturer": p.manufacturer or "", "vid": p.vid, "pid": p.pid, "serialNumber": p.serial_number or "", "location": p.location or ""})
        return ports

    # ================================================================
    @staticmethod
    def portIdentity(portInfo):
        '''
        The parts of a port that identify the USB adapter itself, which stay the
        same when the device path changes (e.g. after plugging into another USB socket)
        '''
        if portInfo is None: return {}
        return {key: portInfo.get(key) for key in ("vid", "pid", "serialNumber", "description")}

    # ================================================================
    @staticmethod
    def rankPorts(ports, preferredPort=None, preferredIdentity=None):
        '''
        Sort ports so that the most likely serial device is first. This is a heuristic:
        ports matching the adapter used last time come first, then known USB to serial
        adapters, then anything else. Returns a list of (score, port, reasons).

        Args:
            ports: list of port dicts from listPorts()
            preferredPort: device path used last time
            preferredIdentity: portIdentity() of the adapter used last time
        '''
        ranked = []
        for port in ports:
            score = 0
            reasons = []
            # matches the adapter that was used last time
            if preferredIdentity and preferredIdentity.get("vid") is not None and port["vid"] == preferredIdentity.get("vid") and port["pid"] == preferredIdentity.get("pid"):
                score += 100
                if preferredIdentity.get("serialNumber") and port["serialNumber"] == preferredIdentity.get("serialNumber"): score += 50
                reasons.append("adapter used last time")
            # same path as last time
            if preferredPort and port["device"] == preferredPort:
                score += 40
                reasons.append("port used last time")
            # known USB to serial adapter vendor
            if port["vid"] in pglSerial.usbSerialVendors:
                score += 30
                reasons.append(f"{pglSerial.usbSerialVendors[port['vid']]} USB-serial adapter")
            # name or description looks like a serial adapter
            text = f"{port['device']} {port['description']} {port['manufacturer']}".lower()
            if any(keyword in text for keyword in pglSerial.usbSerialKeywords):
                score += 20
                if not reasons: reasons.append("looks like a USB-serial adapter")
            # on macOS the call-out (cu.) device is the one to open
            if port["device"].startswith("/dev/tty.") and sys.platform == "darwin": score -= 10
            ranked.append((score, port, reasons))

        # sort by score, keeping the original order for ties
        ranked.sort(key=lambda entry: -entry[0])
        return ranked

    # ================================================================
    @staticmethod
    def discoverPort(preferredPort=None, preferredIdentity=None, title="Choose serial port"):
        '''
        Find the serial ports, rank them by how likely they are to be the device
        and ask the user to confirm one in a selection dialog, with the best guess
        selected at the top.

        Args:
            preferredPort: device path used last time
            preferredIdentity: portIdentity() of the adapter used last time
            title: title for the selection dialog

        Returns:
            The chosen port dict (see listPorts), or None if there are no ports or the user cancels.
        '''
        ports = pglSerial.listPorts()
        if not ports:
            pglMessages.warning("No serial ports found. Check that the USB-serial adapter is plugged in and its driver is installed, then try again.")
            return None

        # rank and make labels for the dialog
        ranked = pglSerial.rankPorts(ports, preferredPort, preferredIdentity)
        labels = []
        for score, port, reasons in ranked:
            label = f"{port['device']}  -  {port['description']}"
            if reasons: label += f"   ({', '.join(reasons)})"
            labels.append(label)

        # ask the user to confirm
        from .pglDialog import pglDialogs
        index = pglDialogs.chooseItem(labels, title=title)
        if index is None:
            pglMessages.message("Serial port selection cancelled.")
            return None
        return ranked[index][1]

    ################################################################
    # Communication
    ################################################################
    # ================================================================
    def write(self, data, flushInput=True):
        '''
        Write data to the serial port, waiting until it has been sent.

        Args:
            data: str or bytes to write
            flushInput: discard any unread input before writing, so that a following read only gets the reply
        '''
        if self.serial is None:
            if not self.lost: pglMessages.warning("Serial port not initialized.",level=1)
            return
        try:
            # discard stale input (but never unsent output)
            if flushInput: self.serial.reset_input_buffer()
            # convert string data to bytes
            if isinstance(data, str):
                data = data.encode('utf-8')
            # write data and wait for it to go out
            self.serial.write(data)
            self.serial.flush()
            
        except Exception as e:
            self._lose(e)
    
    # ================================================================
    def readLine(self, timeout=10.0, terminator=b"\n"):
        '''
        Read one line from the serial port, waiting up to timeout seconds.
        Returns the line as a stripped string, or None if nothing arrived.
        '''
        if self.serial is None:
            if not self.lost: pglMessages.warning("Serial port not initialized.")
            return None
        try:
            # setting the timeout reconfigures the port, so it can fail too
            oldTimeout = self.serial.timeout
            self.serial.timeout = timeout
            line = self.serial.read_until(terminator)
            self.serial.timeout = oldTimeout
        except Exception as e:
            self._lose(e)
            return None
        if not line: return None
        return line.decode("ascii", errors="replace").strip()

    # ================================================================
    def read(self, timeout=10.0):
        """
        Read all available data from the serial port, waiting up to `timeout` seconds
        for a response.
        """
        if self.serial is None:
            if not self.lost: pglMessages.warning("Serial port not initialized.")
            return None

        start_time = time.time()
        received_data = bytearray()

        try:
            while True:
                # Check how many bytes are waiting
                bytes_waiting = self.serial.in_waiting
                if bytes_waiting:
                    # Read all available bytes
                    received_data += self.serial.read(bytes_waiting)
                    time.sleep(0.1)  # Short delay to allow more data to arrive
            
                # Break if we have received some data and no new bytes arrived
                if received_data and self.serial.in_waiting == 0:
                    break

                # Break if timeout expired
                if (time.time() - start_time) > timeout:
                    break

                # wait before checking again
                time.sleep(0.2)

            if received_data:
                return bytes(received_data)  # return as immutable bytes
            else:
                pglMessages.warning(" No data received before timeout.")
                return None

        except Exception as e:
            self._lose(e)
            return None
        
    def flush(self):
        '''
        Flush the serial port input and output buffers.
        '''
        if self.serial is None:
            pglMessages.warning("Serial port not initialized.")
            return
        try:
            self.serial.reset_input_buffer()
            self.serial.reset_output_buffer()
        except Exception as e:
            pglMessages.warning(f"Error flushing serial port: {e}")
            
    def close(self):
        '''
        Close the serial port.
        '''
        if self.serial is None:
            return
        try:
            self.serial.close()
        except Exception as e:
            pglMessages.warning(f"Error closing serial port: {e}") 
    
    def isOpen(self):
        '''
        Check if the serial port is open.
        '''
        return self.serial is not None and self.serial.is_open
