################################################################
#   filename: pglDevice.py
#    purpose: Device class
#         by: JLG
#       date: July 28, 2025
################################################################

###########
# # Import
##########
from asyncio import subprocess
import io
import sys
from time import sleep
from typing import Optional
from .pglTimestamp import pglTimestamp
from .pglEvent import List, pglEvent, pglEventDigitalInput
from dataclasses import dataclass
from .pglSerialize import pglSerialize
import matplotlib.pyplot as plt
import numpy as np
from .pglMessages import pglMessages
from .pglTimestamp import pglTimestamp
import time
import threading
from .pglSettings import pglTraitSettings
from traitlets import Unicode, Float, Union

#################################################################
# Parent class for devices
#################################################################
class pglDevice(pglTraitSettings):
    
    deviceType = Unicode("", help='Name of device type')
    deviceDescription = Unicode(allow_none=True, default_value=None, help='Device description')
    startTime = Unicode(allow_none=True, default_value=None, help='start time of device as timestamp')
    startTimeSecs = Float(allow_none=True, default_value=None, help='start time of device as getSecs')
    # do not try to serialze unregistered fields because they will contain handles and other information that is not needed
    _serializeUnregisteredFields = False


    """
    Parent class for all pglDevice types
    """
    def __init__(self, deviceType, deviceDescription=None):  
        '''
        Initialize the _pglDevice instance.
        
        Args:
            pgl (object): The pgl instance.
            type (str): The type of the device.
                
        Returns:
            None
        '''
        # set the device type
        self.deviceType = deviceType
        if deviceDescription == None:
            self.deviceDescription = deviceType
        else:
            self.deviceDescription = deviceDescription
        # set the initialization time
        self.startTime = pglTimestamp.getDateAndTime()
        self.startTimeSecs = pglTimestamp.getSecs()
        # set the device status
        self.currentStatus = 0
        # some fields about the device that will be set by subclasses
        self.device = None
        self.deviceAttributes = {}
        # set verbosity
        self.verbose = 1


    def __repr__(self):
        return f"<pglDevice type={self.deviceType}>"
    
    def __del__(self):
        """
        Clean up the _pglDevice instance.
        """
        # Perform any necessary cleanup here
        pglMessages.message(f"Cleaning up device of type {self.deviceType}")
        pass

    def poll(self):
        """
        Poll the event.

        This method is used to poll the event for any updates or changes.
        Should be implemented in subclasses.

        """
        # Implement polling logic here
        return f"(pglDevice) Device {self.deviceType}: poll not implemented"
    
    def start(self):
        pass
    def stop(self):
        pass
    
    def status(self):
        """
        Get the status of the device.

        This method retrieves the current status of the device.
        Should be implemented in subclasses.

        Returns:
            str: A string representing the current status of the device.
        """
        # Implement status retrieval logic here
        return f"(pglDevice) Device {self.deviceType}: status not implemented"

    @property
    def isActive(self):
        '''
        True if initialized and running, False if not.
        
        Should be implemented in subclass, defaults to returning True
        '''
        return True
    
    def close(self):
        '''
        Close the device
        '''
        pass
        
#################################################################
# pglDevices is mixed into pgl and handles multiple pglDevice instances
#################################################################
class pglDevices:
    """
    Class to manage multiple pglDevice instances.
    """
    
    def __init__(self):
        """
        Initialize the pglDevices instance.
        """
        self.devices = []

    def devicesAdd(self, device):
        """
        Register a device once, using object identity rather than settings UUID.

        Registration does not start acquisition or transfer hardware ownership.

        Returns:
            bool: True when registered or already present, False for invalid input.
        """
        if not isinstance(device, pglDevice):
            pglMessages.warning("Device must be an instance of pglDevice.")
            return False

        # The same hardware object may serve several experiment roles.
        if any(existing is device for existing in self.devices): return True

        self.devices.append(device)
        pglMessages.message(f"Added device: {device.deviceType}")
        return True

    def devicesRemove(self, device):
        """
        Unregister a device without stopping or closing it.

        The owner is responsible for acquisition shutdown and hardware cleanup.
        Removes all registrations of this exact object, including old duplicates.

        Returns:
            bool: True if a registration was removed.
        """
        originalCount = len(self.devices)
        self.devices[:] = [existing for existing in self.devices if existing is not device]
        return len(self.devices) != originalCount

    def devicesGet(self, deviceType):
        '''
        Get a pglDevice instance by its type.

        Args:
            deviceType (str): The type of the device to retrieve.

        Returns:
            pglDevice: The device instance if found, None otherwise.
        '''
        return [d for d in self.devices if isinstance(d, deviceType)]

    def devicesGetKeyboard(self):
        '''
        Get a pglKeyboardMouse device from pgl. This assumes that there is only
        one pglKeyboardMouse device in the devices list.

        Returns:
            pglDevice: The device instance if found, None otherwise.
        '''
        from .pglKeyboardMouse import pglKeyboardMouse
        d = self.devicesGet(pglKeyboardMouse)
        return d[0] if len(d) > 0 else None

    def setEatKeys(self, keyCodes=None, keyChars=None):
        '''
        Set eat keys for keyboard device. This calls the function setEatKeys on the pglKeyboardMouse device if it exists.

        Args:
            keyCodes (list, optional): List of key codes to eat. Defaults to None.
            keyChars (list, optional): List of key characters to eat. Defaults to None.
        '''
        keyboardDevice = self.devicesGetKeyboard()
        if keyboardDevice is not None:
            keyboardDevice.setEatKeys(keyCodes=keyCodes, keyChars=keyChars)

    def setEatAllKeys(self, eatAllKeys=False):
        '''
        Set to eat all keys, if set to False will still eatKeys as set by setEatKeys

        Args:
            eatAllKeys (Bool): True/False to eat all keys or not
        '''
        keyboardDevice = self.devicesGetKeyboard()
        if keyboardDevice is not None:
            keyboardDevice.setEatAllKeys(eatAllKeys)

    def poll(self):
        """
        Poll all devices for updates.

        This method iterates through all devices and calls their poll method.
        """
        eventList = []
        for device in self.devices: 
            # poll each device for events
            eventList.extend(device.poll())

        # return the eventList
        return eventList

    def deviceStatus(self):
        """
        display status of all devices

        This method iterates through all devices and calls their status method.
        """
        for device in self.devices: device.status()

################################################################
#  Abstract base class defining the interface for
#  digital IO devices. Concrete devices (e.g.,
#  pglLabJack) should inherit from this and implement
#  the stubbed methods.
################################################################
class pglDigitalIODevice(pglDevice):
    '''
    Abstract base class for digital IO devices.

    Any concrete digital IO device (e.g., a LabJack, an Arduino, a
    National Instruments DAQ, etc.) should inherit from this class and
    implement the stubbed methods below. This defines the common
    interface that the rest of pgl can rely on regardless of the
    underlying hardware.

    Subclasses are expected to:
        - Establish/close the hardware connection (in __init__ / stop)
        - Set self.digitalOutputConfigured appropriately
        - Implement all methods marked as NotImplementedError below
    '''

    def __init__(self, deviceType="DigitalIODevice"):
        # whether a digital output channel has been configured
        self.digitalOutputConfigured = False
        self.digitalChannels={}
        
        # for outputing words
        self.wordDigitalChanels = []
        self.wordBits = 0
        self.wordMaxValue = 0
        
        super().__init__(deviceType=deviceType)

    def __repr__(self):
        return f"<pglDigitalIODevice deviceType={getattr(self, 'deviceType', 'Unknown')}>"

    ################################################################
    # Digital output interface
    ################################################################
    def setupDigitalOutput(self, channel=0, pulseLen = 1):
        '''
        Configure a digital output channel.

        Implementations should convert the channel argument into the
        hardware-specific representation, set the channel as an output,
        initialize it to a known state (typically LOW), and set
        self.digitalOutputConfigured = True on success (False on failure).

        Args:
            channel (int or str): Digital channel number or name
            pulseLen (int): Time in ms for digital pulse to last (for digitalOutputPulse)
        '''
        # store pulseLen for this channel, which is used by digitalOutputPulse and digitalOutputPulseAtTime
        self.digitalChannels[channel]= {"pulseLen": pulseLen}

    def digitalOutput(self, state, pulseLen=None):
        '''
        Set the digital output state immediately.

        Implementations should check self.digitalOutputConfigured first.
        If pulseLen is provided, the output should return to the opposite
        state after pulseLen milliseconds.

        Args:
            state (bool): True for HIGH, False for LOW
            pulseLen (float or None): Pulse length in milliseconds

        Returns:
            timestamp (float or None): Timestamp when output was set,
                                       or None on error.
        '''
        raise NotImplementedError("(pglDigitalIODevice:digitalOutput) Subclass must implement digitalOutput().")

    def setupDigitalOutputWord(self, channels=None, **kwargs):
        '''
        sets up the channels (list of channel numbers) for outputing words, where the list goes
        from lowst order bit to highest order bit in order
        
        channels must first be initialized with setupDigitalOutput
        
        Args:
            channels (list of int): channels to use in word
            kwargs: are ignored unless the subclass needs them
        '''
        if channels is None:
            pglMessages.warning(f"digital output word has no channels")
            return
        
        # make sure each channel is valid
        channelsNotSetup = set(channels) - self.digitalChannels.keys()
        if channelsNotSetup:
            for channel in channelsNotSetup:
                pglMessages.warning(f"Channel {channel} has not been setup",level=1)
            return      
        
        # save the list
        self.wordDigitalChanels = channels
        self.wordBits = len(channels)
        self.wordMaxValue = 2**self.wordBits-1
              
        
    def digitalOutputWord(self, outputWord):
        """
        Pulse the set bits of a digital word.

        Returns:
            float or None: Timestamp returned for the first HIGH bit.
                None if configuration is missing, validation or a write fails,
                or outputWord is zero (no pulse).
        """
        if not self.wordDigitalChanels:
            pglMessages.warning("Digital word channels have not been configured")
            return None

        if isinstance(outputWord, bool) or not isinstance(outputWord, int):
            pglMessages.warning("outputWord must be an integer")
            return None

        if outputWord < 0 or outputWord > self.wordMaxValue:
            pglMessages.warning(f"outputWord must be between 0 and {self.wordMaxValue}: {outputWord}", level=1)
            return None

        firstTimestamp = None

        for iBit, channel in enumerate(self.wordDigitalChanels):
            if (outputWord >> iBit) & 0x1:
                timestamp = self.digitalOutputPulse(channel)
                if timestamp is None:
                    pglMessages.warning(f"Failed to send word {outputWord} on channel {channel}; earlier bits may already have pulsed")
                    return None

                if firstTimestamp is None:
                    firstTimestamp = timestamp

        return firstTimestamp            
    def digitalOutputPulse(self, channel):
        '''
        Send a digital output pulse. Call setupDigitalOutput() first to configure the channel.

        Args:
            channel: channel to place the digital output pulse on to
        Returns:
            timestamp (float): Timestamp of when the digital output was set,
                               or None if there was an error.
        '''
        # create a function to end pulse
        def restoreState():
            try:
                # wait for pluseLen (in ms)
                time.sleep(self.digitalChannels[channel]["pulseLen"] / 1000.0)
                # reset the state
                self.digitalOutput(channel, 0)
            except Exception as e:
                pglMessages.warning(f"Error restoring digital output channel {channel}: {e}")

        # set high
        timestamp = self.digitalOutput(channel, 1)
        if timestamp is None: return
        
        # start thread to reset state
        thread = threading.Thread(target=restoreState, daemon=True)
        thread.start()
        
        return timestamp

    def digitalOutputPulseAtTime(self, targetTime, channel):
        '''
        Set the digital output state at a specified future time. Call setupDigitalOutput() first to configure the channel.

        WARNING: If calling mulitple times, ensure pulses don't overlap in time as this code
            does not currently handle multiple overlapping pulses and may produce unexpected results if pulses overlap.

        Args:
            targetTime (float): Timestamp (in seconds) when the pulse should be delivered.
                                Must be in the future relative to pglTimestamp.getSecs().
            channel: channel to put the pulse on

        Returns:
            bool: True if the pulse was successfully scheduled, False otherwise
        '''

        if not self.digitalOutputConfigured:
            pglMessages.warning("Digital output channel not configured. Call setupDigitalOutput() first.")
            return False

        # Validate that targetTime is in the future
        currentTime = pglTimestamp.getSecs()
        if targetTime <= currentTime:
            pglMessages.warning(f"Target time {targetTime:.6f} is not in the future (current time: {currentTime:.6f}).")
            return False

        def waitAndPulse():
            try:
                # Busy wait until target time
                while pglTimestamp.getSecs() < targetTime:
                    pass  # Busy wait for precise timing
                
                # send a pulse
                self.digitalOutputPulse(channel)
                    
            except Exception as e:
                pglMessages.warning(f"Error in scheduled pulse: {e}")

        # Start thread to wait and deliver pulse
        thread = threading.Thread(target=waitAndPulse, daemon=True)
        thread.start()

        return True


################################################################
# A digitalIO device that makes simulated scanner volume triggers
################################################################
class pglTestVolumeTriggers(pglDigitalIODevice):
    '''
    A digitalIO device with no hardware that delivers simulated scanner volume triggers, to run an experiment as it
    would run in the scanner. Chosen as "Test volume triggers" under digitalIO in pgl.settings(); its settings
    (pglTestVolumeTriggersSettings: delay, TR and number of volumes, chosen with DigitalIO settings there and edited
    with pgl.testVolumeTriggersSettings()) can be saved as several, e.g. one for a retinotopy scan and one for another
    experiment.

    Each volume is a digitalInput event (pglEventDigitalInput, channel "simulated", rising edge, sampleIndex its
    volume number) that poll() hands out once its time has come, timestamped exactly at its scheduled time: the time
    startTriggers() was called (the run starting) + delay + volume * TR, for volumes 0 to nVolumes - 1. Nothing runs
    in the background: stopDigitalRead() (the experiment ending, also early with the end key) stops them, and polls
    after it give no more. Its digital outputs (triggers configured on it) do nothing but return when they were set.

    Example:
        device = pglTestVolumeTriggers(delay=2, tr=1.5, nVolumes=10)
        device.startDigitalRead(); device.startTriggers()
        events = device.poll()   # the volumes whose time has come
    '''
    # what its events' deviceType and channel say (pglExperiment._isVolumeTrigger matches them)
    DEVICE_TYPE, CHANNEL = "TestVolumeTriggers", "simulated"

    # ================================================================
    def __init__(self, delay=0.0, tr=2.0, nVolumes=100, settingsName=None):
        '''
        Args:
            delay (float): seconds from the run starting (startTriggers) to the first volume
            tr (float): seconds from each volume to the next (the repetition time), more than 0
            nVolumes (int): how many volumes it delivers
            settingsName (str): the name of the settings it was made from, to say which
        '''
        if not float(tr) > 0: raise ValueError(f"The TR must be more than 0 seconds (it is {tr}).")
        if float(delay) < 0 or int(nVolumes) < 0: raise ValueError(f"The delay ({delay}) and number of volumes ({nVolumes}) cannot be negative.")
        super().__init__(deviceType=self.DEVICE_TYPE)
        self.deviceDescription = f"Test volume triggers ({settingsName})" if settingsName else "Test volume triggers"
        self.delay, self.tr, self.nVolumes, self.settingsName = float(delay), float(tr), int(nVolumes), settingsName
        # the acquisition: its identity (set by startDigitalRead), when its volumes are timed from (startTriggers), how many have
        # been handed out, and when it was stopped (stopDigitalRead); poll() and the experiment's thread share them
        self.acquisitionId, self.triggerStart, self.volumesDelivered, self.stopTime = None, None, 0, None
        self._lock = threading.Lock()

    def __repr__(self):
        return f"<pglTestVolumeTriggers delay={self.delay:g} s, TR={self.tr:g} s, {self.nVolumes} volumes>"

    # ================================================================
    def startDigitalRead(self, **kwargs):
        '''Start an acquisition (as pglLabJack.startDigitalRead does), its volumes timed from startTriggers(). Other
        arguments are ignored. Returns its rate: volumes per second.'''
        from uuid import uuid4
        with self._lock: self.acquisitionId, self.triggerStart, self.volumesDelivered, self.stopTime = str(uuid4()), None, 0, None
        return 1.0 / self.tr

    # ================================================================
    def startTriggers(self, timestamp=None):
        '''Time the volumes from timestamp (default now, pglTimestamp.getSecs()): the first comes delay seconds later. Once
        per acquisition: later calls change nothing. Returns the time they are timed from (None before startDigitalRead).'''
        with self._lock:
            if self.acquisitionId is not None and self.triggerStart is None and self.stopTime is None:
                self.triggerStart = pglTimestamp.getSecs() if timestamp is None else float(timestamp)
            return self.triggerStart

    # ================================================================
    def volumeTime(self, volume):
        '''When volume (0 the first) is, in pglTimestamp's clock; None before startTriggers().'''
        return None if self.triggerStart is None else self.triggerStart + self.delay + volume * self.tr

    # ================================================================
    def poll(self):
        '''The volumes whose time has come since the last poll, as digitalInput events timestamped at their scheduled time
        (none before startTriggers(), none past nVolumes, and none scheduled after stopDigitalRead()).'''
        with self._lock:
            if self.acquisitionId is None or self.triggerStart is None: return []
            now = pglTimestamp.getSecs() if self.stopTime is None else self.stopTime
            elapsed = now - self.triggerStart - self.delay
            due = 0 if elapsed < 0 else min(self.nVolumes, int(np.floor(elapsed / self.tr)) + 1)
            events = []
            for volume in range(self.volumesDelivered, due):
                event = pglEventDigitalInput(channel=self.CHANNEL, eventType="rising", timestamp=self.volumeTime(volume), sampleIndex=volume,
                                             scanRate=1.0 / self.tr, deviceType=self.DEVICE_TYPE, timestampMethod="simulated")
                event.acquisitionId = self.acquisitionId
                events.append(event)
            self.volumesDelivered = max(self.volumesDelivered, due)
            return events

    # ================================================================
    def stopDigitalRead(self):
        '''Stop the acquisition: volumes scheduled after now are never delivered (those already due are, by the next poll).'''
        with self._lock:
            if self.acquisitionId is not None and self.stopTime is None: self.stopTime = pglTimestamp.getSecs()

    # ================================================================
    def getDigitalReadStatus(self):
        '''The acquisition's state, with the keys pglLabJack.getDigitalReadStatus gives that the experiment reads (running,
        streamActive, recovering, error, acquisitionId, scanRate, pendingEvents) and its own (delay, tr, nVolumes,
        volumesDelivered, triggerStart, stopTime).'''
        with self._lock:
            running = self.acquisitionId is not None and self.stopTime is None
            return {"running": running, "streamActive": running, "recovering": False, "error": None, "acquisitionId": self.acquisitionId,
                    "scanRate": 1.0 / self.tr if self.acquisitionId is not None else None, "pendingEvents": 0, "delay": self.delay, "tr": self.tr,
                    "nVolumes": self.nVolumes, "volumesDelivered": self.volumesDelivered, "triggerStart": self.triggerStart, "stopTime": self.stopTime}

    # ================================================================
    def setupDigitalOutput(self, channel=0, pulseLen=1):
        '''Accept a digital output channel (nothing is there to set).'''
        super().setupDigitalOutput(channel=channel, pulseLen=pulseLen)
        self.digitalOutputConfigured = True

    # ================================================================
    def digitalOutput(self, channel, state):
        '''Set nothing; returns now, when the output would have been set.'''
        return pglTimestamp.getSecs()

    # ================================================================
    def status(self):
        '''Print what it delivers and how far it has got.'''
        status = self.getDigitalReadStatus()
        pglMessages.print(f"{self.deviceDescription}: {self.nVolumes} volumes, TR {self.tr:g} s, first {self.delay:g} s after the run starts; "
                          f"{status['volumesDelivered']} delivered" + (" (stopped)" if status["stopTime"] is not None else ""))

    # ================================================================
    def close(self):
        '''Stop the acquisition (there is no hardware to close).'''
        self.stopDigitalRead()


################################################################
#  Abstract base class defining the interface for
#  digital IO devices. Concrete devices (e.g.,
#  pglLabJack) should inherit from this and implement
#  the stubbed methods.
################################################################
class pglAnalogInputDevice(pglDevice):
    '''
    Abstract base class for analog input device.

    Any concrete ADC device (e.g., a LabJack, an Arduino)
    should inherit from this class and implement the
    stubbed methods below. This defines the common interface
    that the rest of pgl can rely on regardless of the
    underlying hardware.

    Subclasses are expected to:
        - Establish/close the hardware connection (in __init__ / stop)
        - Set self.analogInputConfigured appropriately
        - Implement all methods marked as NotImplementedError below
    '''

    def __init__(self, deviceType="analogIputDevice"):
        # whether a digital output channel has been configured
        self.analogInputConfigured = False
        super().__init__(deviceType=deviceType)

    def __repr__(self):
        return f"<pglAnalogInputDevice deviceType={getattr(self, 'deviceType', 'Unknown')}>"

    ################################################################
    # start analog input
    ################################################################
    def startAnalogRead(self, duration=2, channels=[0], scanRate=1000, scansPerRead=1000, voltageRange=10.0, differential=False):
        '''
        Start analog input reading from specified channels.

        Args:
            duration (float): Duration of recording in seconds, or None to stream until stopAnalogRead
            channels (list): List of channel numbers or names
            scanRate (int): Sampling rate in Hz
            scansPerRead (int): Number of scans per read operation
            voltageRange (float): Voltage range for analog inputs (±volts)
            differential (bool): False reads each channel against ground; True reads each
                channel against its pair's negative input (devices that report
                "differential" in getAnalogInputCapabilities)

        Returns:
            float: the actual scan rate, once streaming
        '''
        raise NotImplementedError("(pglDigitalIODevice:startAnalogRead) Subclass must implement startAnalogRead().")

    ################################################################
    # stop analog input, should return data
    ################################################################
    def stopAnalogRead(self, waitToFinish=False, doNotTruncate=False):
        '''
        Stop the analog reading and return time and data arrays.

        Args:
            waitToFinish (bool): If True, wait for acquisition to finish.
            doNotTruncate (bool): If True, do not truncate to exact sample count.

        Returns:
            tuple: (time, data) arrays, or (None, None) on error.
        '''
        raise NotImplementedError("(pglDigitalIODevice:stopAnalogRead) Subclass must implement stopAnalogRead().")

    ################################################################
    # status of the current (or last) acquisition
    ################################################################
    def getAnalogReadStatus(self):
        '''
        Diagnostics of the current or last acquisition, without reading the hardware.

        Returns:
            dict: at least "running" (whether acquisition is still going) and, when it
                stopped on a problem, "error"
        '''
        raise NotImplementedError("(pglAnalogInputDevice:getAnalogReadStatus) Subclass must implement getAnalogReadStatus().")

    ################################################################
    # newest scans of a running acquisition
    ################################################################
    def getAnalogReadLatest(self, nScans):
        '''
        Copy the newest nScans scans while acquisition continues, for live displays.

        Returns:
            dict: "data" (scans x channels, volts, NaN where invalid; fewer than nScans early on),
                "scanCount" (scans so far), "scanRate", "channels", "voltageRange" and "running"
        '''
        raise NotImplementedError("(pglAnalogInputDevice:getAnalogReadLatest) Subclass must implement getAnalogReadLatest().")

    ################################################################
    # what the analog inputs can do
    ################################################################
    def getAnalogInputCapabilities(self):
        '''
        What the analog inputs can do, for callers that offer choices (e.g. pglOscilloscope).

        Returns:
            dict: "channels" (names), "voltageRanges" (±volts), "maxAggregateScanRate"
                (samples/s summed over channels) and optionally "maxRetainedSamples" (samples a
                stream that runs until stopped should keep before it is restarted) and
                "differential" (whether startAnalogRead(differential=True) is supported)
        '''
        raise NotImplementedError("(pglAnalogInputDevice:getAnalogInputCapabilities) Subclass must implement getAnalogInputCapabilities().")

    ################################################################
    # live view, like an oscilloscope
    ################################################################
    def oscilloscope(self, channels="AIN0", **settings):
        '''
        Watch analog inputs live, like an oscilloscope (see pglOscilloscope for the window and
        settings: timeSpan, voltageRange, scanRate, trigger, triggerLevel). Works for any device
        that implements the calls above.
        '''
        from .pglOscilloscope import pglOscilloscope
        pglOscilloscope(self, channels, **settings).run()

    
class pglAnalogTraceData(pglSerialize):
    # Stores short trains of analog data created by pglDigitalIODevice
    # and offers functions for display
    def __init__(self, time, data, channelNames=None, *, scanRate=None, timing=None):
        '''
        store the time and data
        '''
        self.time = time
        self.data = data
        
        # compute number of channels
        self.numChannels = 1 if data.ndim == 1 else data.shape[1]
        
        # Handle channel names
        if channelNames is None:
            channelNames = []
        else:
            channelNames = list(channelNames)

        # figure out zero-padding width based on channel count
        padWidth = max(3, len(str(self.numChannels - 1)))

        # build a normalized list of channelNames (if any are missing)
        # Will add channelNames like: CH001
        normalizedChannelNames = []
        for i in range(self.numChannels):
            if i < len(channelNames) and channelNames[i] is not None and str(channelNames[i]).strip() != "":
                # coerce existing entry to string
                normalizedChannelNames.append(str(channelNames[i]))
            else:
                # fill missing/blank entry with CHnnn
                normalizedChannelNames.append(f"CH{i:0{padWidth}d}")

        # warn if caller supplied more names than there are channels
        if len(channelNames) > self.numChannels:
            pglMessages.warning(f"(pglAnalogTraceData) Warning: {len(channelNames)} names given but only {self.numChannels} channels. Extra names ignored.")
        
        # store the normalized channel names
        self.channelNames = normalizedChannelNames

        from copy import deepcopy
        self.scanRate = None if scanRate is None else float(scanRate)
        self.timing = deepcopy(timing)
        
    def __len__(self):
        if self.time is not None:
            return len(self.time)
        else:
            return 0
    
    @property
    def nSamples(self):
        return self.__len__()
    
    def getCycles(self, cycleLen=None, digitalSyncChannel=None, digitalSyncThreshold=None, ignoreInitial=None):
        '''
        Extract cycles from analog data based on fixed cycle length or digital sync triggers.
        
        Args:
            cycleLen (float): Fixed cycle length in seconds (used if digitalSyncChannel is None)
            digitalSyncChannel (int): Channel index to use for digital sync detection
            digitalSyncThreshold (float): Voltage threshold for detecting digital pulse rising edge
            ignoreInitial (float): Number of seconds to ignore from the beginning of data.
                                  If None (default), no data is ignored. Must be non-negative.
            
        Returns:
            dict: Dictionary containing:
                - 'cycles': list of arrays, one per channel, each array is (numCycles, samplesPerCycle)
                - 'cycleTime': time array for one cycle
                - 'mean': list of mean cycles per channel
                - 'std': list of std cycles per channel
                - 'median': list of median cycles per channel
                - 'numCycles': number of cycles detected
                - 'cycleLen': actual cycle length used
                - 'ignoredSamples': number of samples ignored from the beginning
        '''
        if self.time is None or self.data is None:
            pglMessages.message("No data provided.")
            return None
        
        # Validate ignoreInitial parameter
        if ignoreInitial is not None:
            if not isinstance(ignoreInitial, (int, float)):
                pglMessages.warning(f"Error: ignoreInitial must be a number or None, got {type(ignoreInitial).__name__}")
                return None
            if ignoreInitial < 0:
                pglMessages.warning(f"Error: ignoreInitial must be non-negative, got {ignoreInitial}")
                return None
            if ignoreInitial >= self.time[-1] - self.time[0]:
                pglMessages.warning(f"Error: ignoreInitial ({ignoreInitial}s) is greater than or equal to total data duration ({self.time[-1] - self.time[0]:.3f}s)")
                return None
        
        # Filter data if ignoreInitial is specified
        ignoredSamples = 0
        time=self.time
        data=self.data
        if ignoreInitial is not None and ignoreInitial > 0:
            # Find the index where time exceeds ignoreInitial seconds from start
            startTime = self.time[0] + ignoreInitial
            maskIndices = np.where(self.time >= startTime)[0]
            
            if len(maskIndices) == 0:
                pglMessages.warning(f"Error: No data remains after ignoring initial {ignoreInitial}s")
                return None
            
            startIdx = maskIndices[0]
            ignoredSamples = startIdx
            
            # Slice the data
            time = self.time[startIdx:]
            if data.ndim == 1:
                data = self.data[startIdx:]
            else:
                data = self.data[startIdx:, :]
            
            pglMessages.message(f"Ignoring first {ignoreInitial}s ({ignoredSamples} samples)")
        
        # Handle single or multi-channel data
        if data.ndim == 1:
            dataToProcess = data.reshape(-1, 1)
            numChannels = 1
        else:
            dataToProcess = data
            numChannels = data.shape[1]
        
        # Determine cycle start indices and samples per cycle
        if digitalSyncChannel is not None and digitalSyncThreshold is not None:
            # Use digital sync channel to detect cycle starts
            syncData = dataToProcess[:, digitalSyncChannel]
            
            # Detect rising edges (when signal crosses threshold from below)
            aboveThreshold = syncData > digitalSyncThreshold
            risingEdges = np.where(np.diff(aboveThreshold.astype(int)) > 0)[0] + 1
            
            if len(risingEdges) < 2:
                pglMessages.warning(f"Found {len(risingEdges)} rising edges. Need at least 2 for cycle analysis.")
                return None
            
            # Calculate cycle length from detected triggers
            cycleLengths = np.diff(risingEdges)
            samplesPerCycle = int(np.median(cycleLengths))
            cycleLen = samplesPerCycle * np.median(np.diff(time))
            
            # Use detected trigger indices as cycle starts
            cycleStarts = risingEdges[:-1]  # Exclude last one to ensure complete cycles
            
        else:
            # Use fixed cycleLen
            if cycleLen is None:
                pglMessages.warning("Must provide either cycleLen or digitalSyncChannel/digitalSyncThreshold.")
                return None
                
            dt = np.mean(np.diff(time))
            samplesPerCycle = int(cycleLen / dt)
            
            # Check if data is long enough for at least one cycle
            if len(time) < samplesPerCycle:
                pglMessages.warning(f"Warning: Data length ({len(time)} samples) is shorter than one cycle ({samplesPerCycle} samples).")
                return None
            
            # Generate regular cycle starts
            numCycles = len(dataToProcess) // samplesPerCycle
            cycleStarts = np.arange(numCycles) * samplesPerCycle
        
        # Create cycle time array
        cycleTime = np.linspace(0, cycleLen, samplesPerCycle)
        
        # Extract cycles for each channel
        allCycles = []
        allMeans = []
        allStds = []
        allMedians = []
        
        for ch in range(numChannels):
            channelData = dataToProcess[:, ch]
            cycles = []
            
            for startIdx in cycleStarts:
                endIdx = startIdx + samplesPerCycle
                
                # Skip if cycle extends beyond data
                if endIdx > len(channelData):
                    continue
                
                cycle = channelData[startIdx:endIdx]
                
                # Pad or trim to exact samplesPerCycle length (for digital sync with varying lengths)
                if len(cycle) < samplesPerCycle:
                    cycle = np.pad(cycle, (0, samplesPerCycle - len(cycle)), mode='edge')
                elif len(cycle) > samplesPerCycle:
                    cycle = cycle[:samplesPerCycle]
                    
                cycles.append(cycle)
            
            if len(cycles) == 0:
                pglMessages.message(f"No complete cycles found for channel {ch}.")
                return None
            
            # Convert to array (numCycles, samplesPerCycle)
            cycles = np.array(cycles)
            
            # Calculate statistics
            meanCycle = np.mean(cycles, axis=0)
            stdCycle = np.std(cycles, axis=0)
            medianCycle = np.median(cycles, axis=0)
            
            allCycles.append(cycles)
            allMeans.append(meanCycle)
            allStds.append(stdCycle)
            allMedians.append(medianCycle)
        
        return {
            'cycles': allCycles,
            'cycleTime': cycleTime,
            'mean': allMeans,
            'std': allStds,
            'median': allMedians,
            'numCycles': len(cycles),
            'cycleLen': cycleLen,
            'ignoredSamples': ignoredSamples
        }
    
    def display(self, cycleLen=None, digitalSyncChannel=None, digitalSyncThreshold=3, ignoreInitial=None, displayStartEnd=None, fig=None):
        '''
        Plot the analog read data

        Args:
            cycleLen (float): If provided, creates a second subplot showing cycle-averaged data
            digitalSyncChannel (int): Channel index to use for digital sync detection
            digitalSyncThreshold (float): Voltage threshold for detecting digital pulse rising edge
            ignoreInitial (float): Time in seconds to ignore at the beginning of the recording for
                displaying cycles (e.g., to exclude initial transients). If None, no data is ignored. Must be non-negative.
            displayStartEnd (float): If not None, will display the first displayStartEnd seconds as separate graphs  
            fig (matplotlib fig): If not none, will plot into the supplied fig
            
        Returns:
            dict: Dictionary containing:
            - 'fig': Figure object
            - 'cycleData': dict from getCycles function (if cycleLen or digitalSyncChannel is provided), otherwise None
            - 'axes': Dictionary of axis objects with keys:
                - 'fullTrace': Full trace axis (always present)
                - 'start': Start segment axis (if displayStartEnd is set)
                - 'end': End segment axis (if displayStartEnd is set)
                - 'cycle': Cycle-averaged axis (if cycleLen or digitalSyncChannel is set)
   
        '''
        retval = {}

        if self.time is None or self.data is None:
            pglMessages.message("No data to plot.")
            return
        
        # Determine number of rows needed
        numRows = 1  # Always have full trace row
        if displayStartEnd is not None:
            numRows += 1  # Add row for start/end segments
        if cycleLen is not None or digitalSyncChannel is not None:
            numRows += 1  # Add row for cycle-averaged data
        
        # Determine grid layout
        if displayStartEnd is not None or (cycleLen is not None or digitalSyncChannel is not None):
            if fig is not None:
                fig.clear()
            else:
                fig = plt.figure(figsize=(16, 6 * numRows / 2))
            gs = fig.add_gridspec(numRows, 2, hspace=0.3, wspace=0.3)
        else:
            if fig is not None:
                fig.clear()
            else:
                fig = plt.figure(figsize=(16, 6))
            gs = fig.add_gridspec(1, 1)
        retval['fig'] = fig
        currentRow = 0
        
        # First row: Full analog trace (spans both columns)
        axFullTrace = fig.add_subplot(gs[currentRow, :])
        retval['fullTrace'] = axFullTrace
        if self.data.ndim == 1:
            # Single channel
            axFullTrace.plot(self.time, self.data, label=self.channelNames[0])
        else:
            # Multiple channels
            for i in range(self.data.shape[1]):
                axFullTrace.plot(self.time, self.data[:, i], label=self.channelNames[i])
        
        axFullTrace.set_xlabel("Time (s)")
        axFullTrace.set_ylabel("Voltage (V)")
        axFullTrace.set_title("Analog Trace Data")
        axFullTrace.legend()
        axFullTrace.grid(True)
        currentRow += 1
        
        # Second row: Start and end segments (if requested)
        if displayStartEnd is not None:
            # Determine if we should use ms or s for display
            useMilliseconds = displayStartEnd < 1.0
            timeMultiplier = 1000 if useMilliseconds else 1
            timeUnit = "ms" if useMilliseconds else "s"
            
            # Left column: First displayStartEnd seconds
            axStart = fig.add_subplot(gs[currentRow, 0])
            retval['start'] = axStart
            startIdx = int(displayStartEnd * self.scanRate)
            timeStart = self.time[:startIdx] * timeMultiplier
            if self.data.ndim == 1:
                axStart.plot(timeStart, self.data[:startIdx], label=self.channelNames[0])
            else:
                for ch in range(self.data.shape[1]):
                    axStart.plot(timeStart, self.data[:startIdx, ch], label=self.channelNames[ch])
            
            axStart.set_xlabel(f"Time ({timeUnit})")
            axStart.set_ylabel("Voltage (V)")
            axStart.set_title(f"First {displayStartEnd} seconds")
            axStart.legend()
            axStart.grid(True)
            
            # Right column: Last displayStartEnd seconds
            axEnd = fig.add_subplot(gs[currentRow, 1])
            retval['end'] = axEnd
            endIdx = int(displayStartEnd * self.scanRate)
            timeEnd = self.time[-endIdx:] * timeMultiplier
            if data.ndim == 1:
                axEnd.plot(timeEnd, self.data[-endIdx:], label=self.channelNames[0])
            else:
                for ch in range(self.data.shape[1]):
                    axEnd.plot(timeEnd, self.data[-endIdx:, ch], label=self.channelNames[ch])
            
            axEnd.set_xlabel(f"Time ({timeUnit})")
            axEnd.set_ylabel("Voltage (V)")
            axEnd.set_title(f"Last {displayStartEnd} seconds")
            axEnd.legend()
            axEnd.grid(True)
            currentRow += 1
        
        # Next row: Cycle-averaged data (if requested, spans both columns)
        if cycleLen is not None or digitalSyncChannel is not None:
            axCycle = fig.add_subplot(gs[currentRow, :])
            retval['cycle'] = axCycle
            
            # Get cycles using the getCycles function
            cycleData = self.getCycles(cycleLen, digitalSyncChannel, digitalSyncThreshold, ignoreInitial)
            retval['cycleData'] = cycleData
            
            if cycleData is None:
                axCycle.text(0.5, 0.5, 'Unable to extract cycles', 
                           ha='center', va='center', transform=axCycle.transAxes)
                axCycle.set_xlabel("Time in Cycle (s)")
                axCycle.set_ylabel("Voltage (V)")
                axCycle.set_title("Cycle-Averaged Data")
            else:
                cycleTime = cycleData['cycleTime']
                numChannels = len(cycleData['cycles'])
                
                # Convert time to ms, if cycle time is less than 1 second
                if max(cycleTime) < 1.0:
                    cycleTime = cycleTime * 1000
                    xAxisLabel = "Time in Cycle (ms)"
                else:
                    xAxisLabel = "Time in Cycle (s)"
                    
                for ch in range(numChannels):
                    cycles = cycleData['cycles'][ch]
                    medianCycle = cycleData['median'][ch]
                    
                    # Plot individual trials as thin lines in background
                    for i in range(cycles.shape[0]):
                        axCycle.plot(cycleTime, cycles[i, :], color=f'C{ch}', alpha=0.2, linewidth=0.5)
                                        
                    # Plot median as solid line
                    axCycle.plot(cycleTime, medianCycle, color=f'C{ch}', 
                               linewidth=2, label=self.channelNames[ch])
                
                titleStr = "Trigger-Averaged Data" if digitalSyncChannel is not None else "Cycle-Averaged Data"
                axCycle.set_xlabel(xAxisLabel)
                axCycle.set_ylabel("Voltage (V)")
                axCycle.set_title(f"{titleStr} (n={cycleData['numCycles']} cycles)")
                axCycle.legend()
                axCycle.grid(True)
        
        #plt.tight_layout()
        #plt.show(block=False)    
        
        # Return figure and axes dictionary
        return retval

    def getSampleTiming(self, samplePosition, mappingId=None):
        """
        Convert a possibly fractional sample position using retained clock records.

        Does not infer photon/edge onset accuracy from interpolation.
        Invalid/missing regions cannot supply timestamps.
        """
        import math
        from numbers import Real

        timing = getattr(self, "timing", None)
        if not timing:
            raise RuntimeError("This trace has no calibrated clock metadata.")
        if (
            isinstance(samplePosition, (bool, np.bool_))
            or not isinstance(samplePosition, Real)
            or not np.isfinite(samplePosition)
            or samplePosition < 0 or samplePosition > self.nSamples - 1
        ):
            raise ValueError("Sample position is outside the recorded trace.")

        validCount = timing["validSampleCount"]
        if math.ceil(samplePosition) >= validCount:
            raise ValueError("Sample position touches an invalid/missing region.")

        mappingId = timing["mappingId"] if mappingId is None else mappingId
        records = timing["clockEvents"]
        mappings = [
            record for record in records
            if record.type == "labJackClockMapping" and record.eventId == mappingId
        ]
        if len(mappings) != 1 or mappings[0].status != "validConditional":
            raise ValueError("No unique applicable mapping is retained.")
        mapping = mappings[0]
        if mapping.connectionId != timing["connectionId"]:
            raise ValueError("Mapping belongs to another device connection.")

        collections = []
        for eventId in mapping.calibrationEventIds:
            matches = [
                record for record in records
                if record.type == "labJackClockCalibration"
                and record.eventId == eventId
            ]
            if len(matches) != 1 or matches[0].connectionId != mapping.connectionId:
                raise ValueError("Calibration reference is missing, ambiguous, or foreign.")
            collections.append(matches[0])

        segment = timing["segment"]
        parameters = mapping.parameters
        nominalRate = parameters["nominalTicksPerSecond"]

        # Subtract integer references before converting to floating-point seconds.
        deviceSeconds = (
            (segment["streamStartTicks"] - parameters["tickReference"]) / nominalRate
            + float(samplePosition) / segment["scanRate"]
        )
        hostBase = parameters["hostBase"]
        offset = parameters["hostReferenceOffset"]
        scale = parameters["clockScale"]
        estimateRelative = deviceSeconds + offset + (scale - 1) * deviceSeconds

        projected = [
            deviceSeconds + a + drift * deviceSeconds
            for a, drift in parameters["affineRegion"]
        ]
        observedTicks = [
            row["unwrappedTicks"]
            for collection in collections
            for row in collection.observations
            if row.get("unwrappedTicks") is not None
        ]
        if not observedTicks:
            raise ValueError("Mapping has no resolved supporting observations.")

        coordinate = (
            segment["streamStartTicks"]
            + float(samplePosition) * nominalRate / segment["scanRate"]
        )
        return {
            "timestamp": hostBase + estimateRelative,
            "clockMappingId": mappingId,
            "labJackTimestamp": (
                segment["streamStartTicks"] / nominalRate
                + float(samplePosition) / segment["scanRate"]
            ),
            "samplePosition": float(samplePosition),
            "sampleSpacingSeconds": scale / segment["scanRate"],
            "clockErrorLowerSeconds": min(projected) - estimateRelative,
            "clockErrorUpperSeconds": max(projected) - estimateRelative,
            "outsideObservationSpan": not min(observedTicks) <= coordinate <= max(observedTicks),
            "boundStatus": "conditional",
            "totalTimingBoundAvailable": False,
            "unknownContributions": [
                "hostTimestampUncertainty",
                "withinRunNonlinearClockVariation",
                "channelApertureUncertainty",
            ],
        }
 
        
        
        
    


    