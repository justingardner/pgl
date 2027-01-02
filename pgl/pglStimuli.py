################################################################
#   filename: pglStimuli.py
#    purpose: Class that implements common psychophysical stimuli
#             such as random dots and gabors
#         by: JLG
#       date: July 26, 2025
################################################################

#############
# Import modules
#############
from datetime import time
import threading

import numpy as np
import matplotlib.pyplot as plt
from .pglMessages import pglMessages

#############
# Stimuli class
#############
class pglStimuli:
    '''
    Class for generating common psychophysical stimuli.

    '''
    def grating(self, width=None, height=None, spatialFrequency=1.0, orientation=0.0, contrast=1.0, phase=0.0, temporalFrequency=0.0, direction = 1, returnAsMatrix = False):
        '''
        Generate a sinusoidal grating

        Parameters:
        - spatialFrequency (float): Frequency of the grating in cycles per degree.
        - temporalFrequency (float): Temporal frequency of the grating in Hz. (default is 0)
        - phase (float): Phase of the grating in degrees.
        - orientation (float): Orientation of the grating in degrees.
        - contrast (float): Contrast of the grating (0 to 1).
        - width (float): Width of the grating in degrees (default is screenWidth).
        - height (float): Height of the grating in degrees (default is screenHeight).

        Returns:
        - A numpy array representing the grating stimulus.
        '''
        if self.coordinateFrame != "visualAngle":
            print("(pgl:pglStimuli:gaussian) Error: gaussian can only be generated in visualAngle coordinates. run visualAngle() ")
            return None

        # Validate inputs
        if not isinstance(spatialFrequency, (int, float)) or spatialFrequency <= 0:
            print("(pgl:pglStimuli:gaussian) spatialFrequency must be a positive number.")
            return None
        if not isinstance(phase, (int, float)):
            print("(pgl:pglStimuli:gaussian) phase must be a number.")
            return None
        if not isinstance(orientation, (int, float)):
            print("(pgl:pglStimuli:gaussian) orientation must be a number.")
            return None
        if not isinstance(contrast, (int, float)) or not (-1 <= contrast <= 1):
            print("(pgl:pglStimuli:gaussian) contrast must be a number between -1 and 1.")
            return None
        if not isinstance(direction, int) or direction not in [-1, 0, 1]:
            print("(pgl:pglStimuli:gaussian) direction must be -1, 0, or 1.")
            return None

        if width is None: width = self.screenWidth.deg
        if height is None: height = self.screenHeight.deg

        # create a squence of frames for this temporal frequency
        if temporalFrequency != 0:
            # get deltaT of monitor
            deltaT = 1 / self.getFrameRate()
            # calculate on period
            period = 1 / temporalFrequency
            # get time points to compute images from
            phasePoints = np.arange(0, period, deltaT)
            # set direction
            if direction == -1: phasePoints = phasePoints[::-1]
            nPhase = len(phasePoints)
            # Now, preallocate array
            grating = np.zeros((int(height * self.yDeg2Pix), int(width * self.xDeg2Pix), nPhase), dtype=np.float32)
            # for each phasePoint, compute the grating
            for iPhase, phaseValue in enumerate(phasePoints):
                # get the phase for this frame
                thisPhase = phase + direction * 360 * iPhase / nPhase
                # if direction = 0, this is a contrast reversing grating
                if direction == 0:
                    thisContrast = contrast * np.cos(2 * np.pi * iPhase / nPhase)
                else:
                    thisContrast = contrast
                # compute frame
                grating[..., iPhase] = self.grating(width, height, spatialFrequency, orientation, thisContrast, thisPhase)
            if returnAsMatrix: return grating
            # create a pglStimulusImage
            gratingStimulus = pglStimulusImage(self)
            for iPhase in range(nPhase):
                gratingStimulus.addImage(grating[..., iPhase])
            return gratingStimulus
            
        # Create a grid of coordinates with resolution
        # set by the current screen resolution
        x = np.linspace(-width/2, width/2, int(width * self.xDeg2Pix))
        y = np.linspace(-height/2, height/2, int(height * self.yDeg2Pix))
        X, Y = np.meshgrid(x, y)

        # Convert orientation to radians
        theta = np.deg2rad(orientation)
        phase = np.deg2rad(phase)

        # Calculate the grating
        grating = contrast * np.sin(2 * np.pi * spatialFrequency * (X * np.cos(theta) + Y * np.sin(theta)) + phase)
        return grating

    def gaussian(self, width=None, height=None, stdX=None, stdY=None, centerX=0, centerY=0, orientation=0.0, contrast=1.0):
        '''
        Generate a Gaussian 

        Parameters:
        - width: Width of the grating in degrees (default is screenWidth).
        - height: Height of the grating in degrees (default is screenHeight).
        - stdX: Standard deviation in the X direction (default is 1/8 width).
        - stdY: Standard deviation in the Y direction (default is 1/8 height).
        - centerX: Center position in the X direction (default is 0).
        - centerY: Center position in the Y direction (default is 0).
        - orientation: Orientation of the Gaussian in degrees (default is 0).

        Returns:
        - A numpy array representing the Gaussian grating stimulus.
        '''
        if self.coordinateFrame != "visualAngle":
            print("(pgl:pglStimuli:gaussian) Error: gaussian can only be generated in visualAngle coordinates. run visualAngle() ")
            return None
    
        # Validate inputs
        if not isinstance(centerX, (int, float)):
            print("(pgl:pglStimuli:gaussian) centerX must be a number.")
            return None
        if not isinstance(centerY, (int, float)):
            print("(pgl:pglStimuli:gaussian) centerY must be a number.")
            return None
        if not isinstance(orientation, (int, float)):
            print("(pgl:pglStimuli:gaussian) orientation must be a number.")
            return None
        if not isinstance(contrast, (int, float)) or not (0 <= contrast <= 1):
            print("(pgl:pglStimuli:gaussian) contrast must be a number between 0 and 1.")
            return None
        if width is None: width = self.screenWidth.deg
        if height is None: height = self.screenHeight.deg
        if stdX is None: stdX = width / 8
        if stdY is None: stdY = height / 8
        if height is None: height = self.screenHeight.deg
        if not isinstance(stdX, (int, float)) or stdX <= 0:
            print("(pgl:pglStimuli:gaussian) stdX must be a positive number.")
            return None
        if not isinstance(stdY, (int, float)) or stdY <= 0:
            print("(pgl:pglStimuli:gaussian) stdY must be a positive number.")
            return None

        # Create a grid of coordinates with resolution
        # set by the current screen resolution
        x = np.linspace(-width/2, width/2, int(width * self.xDeg2Pix))
        y = np.linspace(-height/2, height/2, int(height * self.yDeg2Pix))
        X, Y = np.meshgrid(x, y)

        # Convert to radians
        theta = np.deg2rad(orientation) 

        # Rotation coefficients
        a = np.cos(theta)**2 / (2 * stdX**2) + np.sin(theta)**2 / (2 * stdY**2)
        b = -np.sin(2 * theta) / (4 * stdX**2) + np.sin(2 * theta) / (4 * stdY**2)
        c = np.sin(theta)**2 / (2 * stdX**2) + np.cos(theta)**2 / (2 * stdY**2)

        # Gaussian function
        gaussian = np.exp(-(a * (X - centerX)**2 + 2 * b * (X - centerX) * (Y - centerY) + c * (Y - centerY)**2))

        return gaussian
    
    def gabor(self, width=None, height=None, spatialFrequency=1.0, orientation=0.0, contrast=1.0, phase=0.0, stdX=None, stdY=None, returnAsMatrix = False, **kwargs):
        '''
        Generate a Gabor patch: a pglStimulusGrating with a gaussian aperture.

        Parameters:
        - spatialFrequency: Frequency of the grating in cycles per degree.
        - phase: Phase of the grating in degrees.
        - orientation: Orientation of the grating in degrees.
        - contrast: Contrast of the grating (0 to 1).
        - width: Width of the Gabor patch in degrees (default is screenWidth).
        - height: Height of the Gabor patch in degrees (default is screenHeight).
        - stdX: Standard deviation in the X direction (default is 1/8 width).
        - stdY: Standard deviation in the Y direction (default is 1/8 height).
        - returnAsMatrix (False): If True, return the gabor as a matrix of gray levels (0-1)
            instead of the stimulus.
        - Other keyword arguments (e.g. color, calibrations, temporalFrequency) are passed
            to pglStimulusGrating; see its help.

        Returns:
        - A pglStimulusGrating. Use the display() method to show it.

        e.g.:
        gabor = pgl.gabor(width=5, height=5, spatialFrequency=1.0, orientation=0.0, contrast=1.0, phase=0.0, stdX=0.5, stdY=0.5)
        gabor.display()
        pgl.flush()
        '''
        if width is None: width = self.screenWidth.deg
        if height is None: height = self.screenHeight.deg
        std = (width / 8 if stdX is None else stdX, height / 8 if stdY is None else stdY)
        if returnAsMatrix: return (self.grating(width, height, spatialFrequency, orientation, contrast, phase) * self.gaussian(width, height, std[0], std[1]) + 1) / 2
        return pglStimulusGrating(self, width=width, height=height, spatialFrequency=spatialFrequency, orientation=orientation, phase=phase, contrast=contrast, aperture="gaussian", std=std, **kwargs)
    
    def randomDots(self, width=10, height=10, color=[1,1,1], aperture='elliptical', density=10, dotSize=0.1, dotShape=1, dotAntialiasingBorder=0, noiseType='randomwalk'):
        '''
        Generate a random dot stimulus.

        Parameters:
        - width: Width of the stimulus in degrees (default is 10).
        - height: Height of the stimulus in degrees (default is 10).
        - aperture: Shape of the aperture ('elliptical' or 'rectangular', default is 'elliptical').
        - density: Density of dots per square degree (default is 10).
        - dotSize: Size of the dots in degrees (default is 1).
        - dotShape: Shape of the dots (0 for rectangular, 1 for circular, default is 1).
        - dotAntialiasingBorder: Antialiasing border size in pixels (default is 0).

        Returns:
        - A pglStimulusRandomDots instance.
        '''
        rdk = pglStimulusRandomDots(self, width, height, color, aperture, density, dotSize, dotShape, dotAntialiasingBorder, noiseType)
        return rdk

    ####################################################
    # checkerboard
    ####################################################
    def checkerboard(self, x=0, y=0, width=None, height=None, checkWidth=1.0, checkHeight = 1.0, temporalFrequency = 1.0, color=None, type='sliding', temporalSquareWave=True):
        """
        Checkerboard stimulus 
        Args:
            x (float): x coordinate of the center of the checkerboard.
            y (float): y coordinate of the center of the checkerboard.
            width (float, optional): Width of the checkerboard in degrees. If None, will use screenWidth.
            height (float, optional): Height of the checkerboard in degrees. If None, will use screenHeight.
            checkWidth (float): Width of each checker square in degrees. Default=1.0
            checkHeight (float): Height of each checker square in degrees. Default=1.0
            temporalFrequency (float): Temporal frequency of the checkerboard in Hz. Default=1.0
            color (list or tuple, optional): RGB color values as a list or tuple of three floats in the range [0, 1].
            type (str, optional): Type of checkerboard ('sliding' or 'flickering'). Default='sliding'. When temporalFrequency
                                  is not zero will either flicker or slide. For bars used in pRF mapping, we use sliding
                                  type.
            temporalSquareWave (bool, optional): If True, the checkerboard will use a square wave temporal profile.
                                                  Default is True. This only changes how flickering stimuli are presented
        """
        if self.coordinateFrame != "visualAngle":
            print("(pgl:pglStimuli:checkerboard) Error: checkerboard can only be generated in visualAngle coordinates. run visualAngle() ")
            return None

        # Validate inputs
        if not isinstance(x, (int, float)):
            print("(pgl:pglStimuli:checkerboard) ❌ x must be a number.")
            return None
        if not isinstance(y, (int, float)):
            print("(pgl:pglStimuli:checkerboard) ❌ y must be a number.")
            return None
        if not isinstance(checkWidth, (int, float)) or checkWidth <= 0:
            print("(pgl:pglStimuli:checkerboard) ❌ checkWidth must be a positive number.")
            return None
        if not isinstance(checkHeight, (int, float)) or checkHeight <= 0:
            print("(pgl:pglStimuli:checkerboard) ❌ checkHeight must be a positive number.")
            return None
        if not isinstance(temporalFrequency, (int, float)) or temporalFrequency < 0:
            print("(pgl:pglStimuli:checkerboard) ❌ temporalFrequency must be a non-negative number.")
            return None
        if not isinstance(width, (int, float)) and width is not None:
            print("(pgl:pglStimuli:checkerboard) ❌ width must be a positive number.")
            return None
        if not isinstance(height, (int, float)) and height is not None:
            print("(pgl:pglStimuli:checkerboard) ❌ height must be a positive number.")
            return None
        if type not in ['sliding', 'flickering','flicker','slide']:
            print("(pgl:pglStimuli:checkerboard) ❌ type must be 'sliding' or 'flickering'.")
            return None
        if temporalSquareWave not in [True, False]:
            print("(pgl:pglStimuli:checkerboard) ❌ temporalSquareWave must be a boolean.")
            return None

        # Create the checkerboard stimulus
        if type in ['sliding', 'slide']:
            checkerboardStimulus = pglStimulusCheckerboardSliding(self, x=x, y=y, width=width, height=height,
                                                                 checkWidth=checkWidth, checkHeight=checkHeight,
                                                                 temporalFrequency=temporalFrequency, color=color)
        else:
            checkerboardStimulus = pglStimulusCheckerboardFlickering(self, x=x, y=y, width=width, height=height,
                                                                   checkWidth=checkWidth, checkHeight=checkHeight,
                                                                   temporalFrequency=temporalFrequency, color=color,
                                                                   temporalSquareWave=temporalSquareWave)
        return checkerboardStimulus
    
    ####################################################
    # bar
    ####################################################
    def bar(self, width=1.0, speed=1.0, dir=0, sweepWidth=None, sweepHeight=None, nVolumesPerSweep=None):
        '''
        Create a bar stimulus. Used for pRF mapping
        
        Args:
            width (float): The width of the bar stimulus in degrees
            speed (float): The speed in deg/s the bar stimulus moves across screen
            sweepWidth (float, optional): The width of the sweep area in degrees. If None, defaults to screen width.
            sweepHeight (float, optional): The height of the sweep area in degrees. If None, defaults to screen height.
            nVolumesPerSweep (int, optional): Number of volumes per sweep period.bar
        '''
        # Validate inputs
        if not isinstance(width, (int, float)) or width <= 0:
            print("(pgl:pglStimuli:bar) ❌ width must be a positive number.")
            return None

        if not isinstance(speed, (int, float)) or speed <= 0:
            print("(pgl:pglStimuli:bar) ❌ speed must be a positive number.")
            return None

        # Create the bar stimulus
        barStimulus = pglStimulusBar(self, width=width, speed=speed, dir=dir, sweepWidth=sweepWidth, sweepHeight=sweepHeight, nVolumesPerSweep=nVolumesPerSweep)
        return barStimulus

    ####################################################
    # movie
    ####################################################
    def movie(self, filename, colorSpace=None, gamma=None, **positionParams):
        '''
        Create a movie stimulus. 

        Args:
            filename (str): The file name of the movie file
            colorSpace (str or pglColorSpace, optional): color space of the movie's values, used
                with colorManagement "pgl" to convert it to the display: "automatic" (from the
                movie's color tags, Rec.709 if untagged), "raw", "sRGB", "rec709" or a
                pglColorSpace. Defaults to the imageColorProfile setting.
            gamma (str or float, optional): "automatic" or a power to decode the values with;
                defaults to the imageGamma setting
            Can also take positionParams such as (x,y,displayWidth,displayHeight,xAlign,yAlign - see pglMovie.setDisplayPosition)
        '''
        # Validate inputs
        if not isinstance(filename, str):
            print("(pgl:pglStimuli:movie) ❌ filename must be a string.")
            return None

        # Create the movie stimulus
        movieStimulus = pglStimulusMovie(self, filename=filename, colorSpace=colorSpace, gamma=gamma, **positionParams)
        return movieStimulus

    ####################################################
    # radialCheckerboard
    ####################################################
    def radialCheckerboard(self, pgl, x=0, y=0, radialWidth=360, theta=0, outerRadius=None, innerRadius=None, checkRadialWidth=15.0, checkRadialLength=1.0, temporalFrequency=1.0, temporalSquareWave=True, color=None, type='flickering'):
        """
        Radial checkerboard stimulus
        Args:
            x (float): x coordinate of the center of the checkerboard.
            y (float): y coordinate of the center of the checkerboard.
            radialWidth (float, optional): Width of the checkerboard in degrees. If None, will use screenWidth.
            theta (float, optional): Rotation angle of the checkerboard in degrees. Default=0.
            innerRadius (float, optional): inner radius of checkerboard pattern
            outerRadius (float, optional): outer radius of checkerboard pattern
            checkRadialWidth (float): radial width of checkerboard pattern (degrees around circle)
            checkRadialLength (float): radial length of checks in degrees of visual angle
            temporalFrequency (float): Temporal frequency of the checkerboard in Hz. Default=1.0
            color (list or tuple, optional): RGB color values as a list or tuple of three floats in the range [0, 1].
            type (str, optional): Type of checkerboard ('sliding' or 'flickering'). Default='sliding'. When temporalFrequency
                                  is not zero will either flicker or slide. For bars used in pRF mapping, we use sliding
                                  type.
            temporalSquareWave (bool, optional): If True, the checkerboard will use a square wave temporal profile.
                                                  Default is True. This only changes how flickering stimuli are presented
        """
        if self.coordinateFrame != "visualAngle":
            print("(pgl:pglStimuli:checkerboard) Error: checkerboard can only be generated in visualAngle coordinates. run visualAngle() ")
            return None

        # Validate inputs
        if not isinstance(x, (int, float)):
            print("(pgl:pglStimuli:checkerboard) ❌ x must be a number.")
            return None
        if not isinstance(y, (int, float)):
            print("(pgl:pglStimuli:checkerboard) ❌ y must be a number.")
            return None
        if not isinstance(checkRadialWidth, (int, float)) or checkRadialWidth <= 0:
            print("(pgl:pglStimuli:checkerboard) ❌ checkRadialWidth must be a positive number.")
            return None
        if not isinstance(checkRadialLength, (int, float)) or checkRadialLength <= 0:
            print("(pgl:pglStimuli:checkerboard) ❌ checkRadialLength must be a positive number.")
            return None
        if not isinstance(temporalFrequency, (int, float)) or temporalFrequency < 0:
            print("(pgl:pglStimuli:checkerboard) ❌ temporalFrequency must be a non-negative number.")
            return None
        if not isinstance(radialWidth, (int, float)) and radialWidth is not None:
            print("(pgl:pglStimuli:checkerboard) ❌ radialWidth must be a positive number.")
            return None
        if not isinstance(innerRadius, (int, float)) and innerRadius is not None:
            print("(pgl:pglStimuli:checkerboard) ❌ innerRadius must be a positive number.")
            return None
        if not isinstance(outerRadius, (int, float)) and outerRadius is not None:
            print("(pgl:pglStimuli:checkerboard) ❌ outerRadius must be a positive number.")
            return None
        if type not in ['sliding', 'flickering','flicker','slide']:
            print("(pgl:pglStimuli:checkerboard) ❌ type must be 'sliding' or 'flickering'.")
            return None
        if temporalSquareWave not in [True, False]:
            print("(pgl:pglStimuli:checkerboard) ❌ temporalSquareWave must be a boolean.")
            return None

        # Create the checkerboard stimulus
        if type in ['sliding', 'slide']:
            checkerboardStimulus = pglStimulusRadialCheckerboardSliding(self, x=x, y=y, radialWidth=radialWidth, theta=theta,
                                                                        outerRadius=outerRadius, innerRadius=innerRadius,
                                                                        checkRadialWidth=checkRadialWidth, checkRadialLength=checkRadialLength,
                                                                        temporalFrequency=temporalFrequency, color=color)
        else:
            checkerboardStimulus = pglStimulusRadialCheckerboardFlickering(self, x=x, y=y, radialWidth=radialWidth, theta=theta,
                                                                          outerRadius=outerRadius, innerRadius=innerRadius,
                                                                          checkRadialWidth=checkRadialWidth, checkRadialLength=checkRadialLength,
                                                                          temporalFrequency=temporalFrequency, color=color,
                                                                          temporalSquareWave=temporalSquareWave)
        return checkerboardStimulus

    ####################################################
    # flicker
    ####################################################
    def flicker(self, pgl, temporalFrequency=None, x=None, y=None, width=None, height=None, type='square', phase=0.0, framewise=False):
        '''
        Uniform flicker stimulus
        
        Args:
            temporalFrequency (float): Temporal frequency of the flicker in Hz. If None, defaults to half the frame rate.
            type (str): Type of flicker ('square' or 'sinusoidal'). Default is 'square'.
            x (float): X position of the center of the flicker in degrees. If None, defaults to 0.
            y (float): Y position of the center of the flicker in degrees. If None, defaults to 0.
            width (float): Width of the flicker in degrees. If None, defaults to screen width.
            height (float): Height of the flicker in degrees. If None, defaults to screen height.
            phase (float): Phase of the flicker in degrees. Default is 0.
            framewise (bool): If True, rather than use timestamps, the stimulus will assume that it is being
                called every frame and will update the phase based on the number of frames that have passed.
        '''
        flickerStimulus = pglStimulusFlicker(pgl, temporalFrequency, type, x, y, width, height, phase,framewise)
        return flickerStimulus

    ####################################################
    # fixation
    ####################################################
    def fixation(self, fixationType=None, settings=None, settingsName=None, **fixationParams):
        '''
        Make a fixation mark (a cross or the ABC target) to draw with its display().

        Args:
            fixationType (str): "cross" or "ABC".
            settings (pglSettings) or settingsName (str): take the type, size, line
                width, alpha and position from these settings' Fixation fields.
            **fixationParams: any other pglFixation argument (size, lineWidth, x, y,
                alpha, color, leftColor, ..., backgroundColor, backgroundAlpha, units).

        Returns:
            pglFixation

        e.g.:
            fixation = pgl.fixation("ABC", size=0.6)
            fixation.display()
        '''
        return pglFixation(self, fixationType=fixationType, settings=settings, settingsName=settingsName, **fixationParams)

################################################################
# Basre stimulus class
################################################################
class _pglStimulus:
    '''
    Base class for all stimuli.
    This class is not meant to be instantiated directly.
    '''
    pgl = None
    def __init__(self, pgl):
        self.pgl = pgl

    def display(self):
        '''
        Display the stimulus.
        This method should be implemented by subclasses.
        '''
        raise NotImplementedError("(_pglStimulus) Subclasses must implement this method.")
    def print(self):
        '''
        Print information about the stimulus.
        This method should be implemented by subclasses.
        '''
        raise NotImplementedError("(_pglStimulus) Subclasses must implement this method.")

################################################################
# Fixation (cross or ABC)
################################################################
class pglFixation(_pglStimulus):
    '''
    A fixation mark: a cross, or the ABC target of Thaler, Schütz, Goodale &
    Gegenfurtner (2013) Vision Research 76:31-42 (a disc with a cross cut
    through it and a dot at its center).

    Every part has its own color: the four arms (leftColor, rightColor,
    topColor, bottomColor) and where they meet (centerColor), the ABC's disc
    (discColor) and dot (dotColor), and a background disc drawn behind it all
    (backgroundColor). The background disc blocks the stimulus around a cross
    (on by default); for ABC it is clear by default. alpha sets the opacity of
    the fixation, backgroundAlpha that of the background disc; a color given
    as rgba multiplies its part's opacity. The parts do not overlap, so a
    partly transparent fixation shows the stimulus evenly through it.

    Change any of these attributes between frames (e.g. fixation.leftColor =
    [1, 0, 0], or setColor() for all the arms) and the next display() draws them.

    Args:
        fixationType (str): "cross" or "ABC".
        size (float): width in deg. Default: 1 for a cross, 0.6 for ABC.
        lineWidth (float): width of the lines in deg, never thinner than a
            pixel. Default: size/10 for a cross, size/4 for ABC.
        x, y (float): center in deg. Default 0, 0.
        alpha (float): opacity of the fixation, 0 (clear) to 1 (opaque).
        color: color of the arms and center (each overridden by its own
            color below). Default white.
        leftColor, rightColor, topColor, bottomColor, centerColor: colors of
            each arm and of where they meet.
        discColor: color of the ABC's disc. Default black.
        dotColor: color of the ABC's center dot. Default discColor.
        dotSize (float): diameter of the ABC's dot in deg. Default size/5.
        backgroundColor: color of the background disc. Default the
            settings' (or screen's) background color.
        backgroundAlpha (float): opacity of the background disc. Default 1
            for a cross, 0 (clear) for ABC.
        backgroundSize (float): diameter of the background disc in deg.
            Default size.
        settings (pglSettings) or settingsName (str): take fixationType,
            size, lineWidth, alpha, x, y (the Fixation fields of
            pgl.settings()) and the background color from these settings.
            Arguments given here override them.
        units (str): None or "deg" for degrees, "pix" for pixels (x, y as
            screen pixel coordinates, sizes in pixels).

    e.g.:
        fixation = pgl.fixation(settings=e.settings)
        fixation.display()
    '''
    FIXATION_TYPES = ("cross", "ABC")
    # defaults that differ by type
    TYPE_DEFAULTS = {
        "cross": {"size": 1.0, "lineWidthFraction": 1/10, "backgroundAlpha": 1.0},
        "ABC": {"size": 0.6, "lineWidthFraction": 1/4, "backgroundAlpha": 0.0},
    }
    # the parts, in the order they are drawn (background first)
    PARTS = ("background", "disc", "dot", "center", "left", "right", "top", "bottom")
    # segments in a full circle
    CIRCLE_SEGMENTS = 64

    ####################################################
    # __init__
    ####################################################
    def __init__(self, pgl, fixationType=None, size=None, lineWidth=None, x=None, y=None, alpha=None, color=None, leftColor=None, rightColor=None, topColor=None, bottomColor=None, centerColor=None, discColor=None, dotColor=None, dotSize=None, backgroundColor=None, backgroundAlpha=None, backgroundSize=None, settings=None, settingsName=None, units=None):
        super().__init__(pgl)

        # values from the settings, when given
        fromSettings = {}
        if settings is not None or settingsName is not None:
            settings = pgl.getSettings(settingsName=settingsName, settings=settings)
            if settings is None:
                pglMessages.warning("pglFixation could not read its settings, so it uses its defaults.\n\nCheck the settings or settingsName passed to it.", level=1)
            else:
                fromSettings = {"fixationType": settings.fixationType, "size": settings.fixationSize, "lineWidth": settings.fixationLineWidth, "alpha": settings.fixationAlpha,
                                "x": settings.fixationX, "y": settings.fixationY, "backgroundColor": list(settings.backgroundColor)}
        def chosen(name, value, default=None):
            if value is not None: return value
            if fromSettings.get(name) is not None: return fromSettings[name]
            return default
        # a number, or its default (with a warning) when it is not one
        def number(name, value, default):
            if value is None: return default
            try:
                return float(value)
            except (TypeError, ValueError):
                pglMessages.warning(f"pglFixation's {name} {value!r} is not a number, so it uses {'the default' if default is None else default}.")
                return default

        # type (case does not matter)
        fixationType = str(chosen("fixationType", fixationType, "cross"))
        matches = [t for t in self.FIXATION_TYPES if t.lower() == fixationType.lower()]
        if not matches:
            pglMessages.warning(f"pglFixation has no type '{fixationType}', so it draws a cross.\n\nUse one of {', '.join(self.FIXATION_TYPES)}.")
            matches = ["cross"]
        self.fixationType = matches[0]
        typeDefaults = self.TYPE_DEFAULTS[self.fixationType]

        # sizes and position (None means the type's default, worked out when drawn)
        self.units = units
        self.size = number("size", chosen("size", size), None)
        self.lineWidth = number("lineWidth", chosen("lineWidth", lineWidth), None)
        self.dotSize = number("dotSize", dotSize, None)
        self.backgroundSize = number("backgroundSize", backgroundSize, None)
        self.x = number("x", chosen("x", x), 0.0)
        self.y = number("y", chosen("y", y), 0.0)

        # opacities
        self.alpha = number("alpha", chosen("alpha", alpha), 1.0)
        self.backgroundAlpha = number("backgroundAlpha", backgroundAlpha, typeDefaults["backgroundAlpha"])

        # colors of the parts
        color = [1.0, 1.0, 1.0] if color is None else color
        self.leftColor = color if leftColor is None else leftColor
        self.rightColor = color if rightColor is None else rightColor
        self.topColor = color if topColor is None else topColor
        self.bottomColor = color if bottomColor is None else bottomColor
        self.centerColor = color if centerColor is None else centerColor
        self.discColor = 0.0 if discColor is None else discColor
        self.dotColor = dotColor
        self.backgroundColor = chosen("backgroundColor", backgroundColor, [0.5, 0.5, 0.5])

        # the shapes last drawn, kept until a size changes
        self._shapeKey = None
        self._shapes = None

    ####################################################
    # setColor
    ####################################################
    def setColor(self, color):
        '''
        Set the color of the whole cross at once: all four arms and where they
        meet (leftColor, rightColor, topColor, bottomColor, centerColor), e.g.
        to turn it green after a correct response. A gray level, rgb or rgba.
        '''
        self.leftColor = self.rightColor = self.topColor = self.bottomColor = self.centerColor = color

    ####################################################
    # __repr__
    ####################################################
    def __repr__(self):
        size, lineWidth, dotSize, backgroundSize = self._sizes()
        return f"<pglFixation {self.fixationType} size={size:g} lineWidth={lineWidth:g} at ({self.x:g}, {self.y:g}) alpha={self.alpha:g}>"

    ####################################################
    # print
    ####################################################
    def print(self):
        '''
        Print the fixation's type, sizes, position, opacities and colors.
        '''
        size, lineWidth, dotSize, backgroundSize = self._sizes()
        unitName = "pix" if self._inPixels() else "deg"
        print(f"pglFixation: {self.fixationType}")
        print(f"  size: {size:g} {unitName}, line width: {lineWidth:g} {unitName}" + (f", dot: {dotSize:g} {unitName}" if self.fixationType == "ABC" else ""))
        print(f"  position: ({self.x:g}, {self.y:g}) {unitName}")
        print(f"  alpha: {self.alpha:g}, background alpha: {self.backgroundAlpha:g} (background disc {backgroundSize:g} {unitName})")
        for part in self.PARTS:
            if self.fixationType == "cross" and part in ("disc", "dot"): continue
            print(f"  {part} color: {np.round(self._partColor(part), 3).tolist()}")

    ####################################################
    # display
    ####################################################
    def display(self):
        '''
        Draw the fixation (in one drawing command).
        '''
        if not self.pgl.isOpen():
            pglMessages.warning("pglFixation could not draw: no screen is open.\n\nOpen one with pgl.open().")
            return
        if self._inPixels() and not self.pgl.xPix2Deg:
            pglMessages.warning("pglFixation could not draw in pixels: the screen has no visual angle set, so pixels can't be converted to deg.\n\nSet the display's distance and size (pgl.displaySettings()), or give the fixation in deg.")
            return
        try:
            vertices, parts = self._getShapes()
            colors = np.array([self._partColor(part) for part in parts], dtype=np.float32)
            center = self._center()
        except Exception as error:
            pglMessages.warning(f"pglFixation could not draw: {error}")
            return

        # leave out clear parts
        visible = colors[:,3] > 0
        if not np.any(visible): return
        self.pgl.quad(vertices[visible] + center, color=colors[visible])

    ####################################################
    # _inPixels
    ####################################################
    def _inPixels(self):
        return isinstance(self.units, str) and self.units.lower() in ("pixels", "pix", "pixel", "px")

    ####################################################
    # _center: the center in deg
    ####################################################
    def _center(self):
        if not self._inPixels(): return np.array([self.x, self.y], dtype=np.float32)
        x, y = self.pgl.pix2deg(self.x, self.y)
        return np.array([float(x), float(y)], dtype=np.float32)

    ####################################################
    # _sizes: size, line width, dot and background disc diameters (in the fixation's units)
    ####################################################
    def _sizes(self):
        typeDefaults = self.TYPE_DEFAULTS[self.fixationType]
        size = float(self.size) if self.size is not None else typeDefaults["size"]
        # type defaults were set in deg
        if self.size is None and self._inPixels() and self.pgl.xPix2Deg: size = size / self.pgl.xPix2Deg
        lineWidth = float(self.lineWidth) if self.lineWidth is not None else size * typeDefaults["lineWidthFraction"]
        dotSize = float(self.dotSize) if self.dotSize is not None else size / 5
        backgroundSize = float(self.backgroundSize) if self.backgroundSize is not None else size
        return size, lineWidth, dotSize, backgroundSize

    ####################################################
    # _partColor: rgba of a part
    ####################################################
    def _partColor(self, part):
        color = {"background": self.backgroundColor, "disc": self.discColor, "dot": self.discColor if self.dotColor is None else self.dotColor,
                 "center": self.centerColor, "left": self.leftColor, "right": self.rightColor, "top": self.topColor, "bottom": self.bottomColor}[part]
        color = np.atleast_1d(np.array(color, dtype=np.float32)).flatten()
        if color.size == 1: color = np.repeat(color, 3)
        if color.size < 3: raise ValueError(f"its {part} color {color.tolist()} is not a gray level, rgb or rgba.")
        alpha = color[3] if color.size > 3 else 1.0
        alpha *= self.backgroundAlpha if part == "background" else self.alpha
        return np.array([color[0], color[1], color[2], np.clip(alpha, 0, 1)], dtype=np.float32)

    ####################################################
    # _getShapes: quads (n x 4 x 2, in deg about the center) and the part each belongs to
    ####################################################
    def _getShapes(self):
        size, lineWidth, dotSize, backgroundSize = self._sizes()
        # sizes in deg
        scale = self.pgl.xPix2Deg if self._inPixels() and self.pgl.xPix2Deg else 1.0
        size, lineWidth, dotSize, backgroundSize = size * scale, lineWidth * scale, dotSize * scale, backgroundSize * scale
        # lines never thinner than a pixel
        if self.pgl.xPix2Deg: lineWidth = max(lineWidth, self.pgl.xPix2Deg)

        key = (self.fixationType, size, lineWidth, dotSize, backgroundSize)
        if key != self._shapeKey:
            self._shapes = self._makeShapes(self.fixationType, size / 2, min(lineWidth, size) / 2, dotSize / 2, backgroundSize / 2)
            self._shapeKey = key
        return self._shapes

    ####################################################
    # _makeShapes
    ####################################################
    @classmethod
    def _makeShapes(cls, fixationType, radius, halfWidth, dotRadius, backgroundRadius):
        '''
        Cut the fixation into quads that do not overlap (so a partly transparent
        one is even). Triangles go as quads whose last corner repeats the first.
        radius is half the size, halfWidth half the line width.
        '''
        quads, parts = [], []
        def addTriangles(points, center, part):
            for i in range(len(points) - 1):
                quads.append([center, points[i], points[i+1], center])
                parts.append(part)
        def addRect(x1, y1, x2, y2, part):
            quads.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            parts.append(part)
        def arcPoints(r, start, stop, cx=0.0, cy=0.0):
            n = max(2, int(np.ceil(cls.CIRCLE_SEGMENTS * abs(stop - start) / (2 * np.pi))))
            angles = np.linspace(start, stop, n + 1)
            return [[cx + r * np.cos(a), cy + r * np.sin(a)] for a in angles]

        # background disc, drawn first, behind the rest
        if backgroundRadius > 0: addTriangles(arcPoints(backgroundRadius, 0, 2 * np.pi), [0.0, 0.0], "background")

        h, r = halfWidth, radius
        # the quadrants (signs of x and y), and the arm on each axis
        signs = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
        if fixationType == "ABC":
            # the disc, less the cross: in each quadrant the part of the disc beyond both bars
            if h < r / np.sqrt(2):
                edge = np.sqrt(r**2 - h**2)
                start, stop = np.arctan2(h, edge), np.arctan2(edge, h)
                # its ends exactly on the bars' edges, so no seam shows between them
                arc = arcPoints(r, start, stop)
                arc[0], arc[-1] = [edge, h], [h, edge]
                for sx, sy in signs:
                    points = [[sx * p[0], sy * p[1]] for p in arc]
                    addTriangles(points, [sx * h, sy * h], "disc")
            # the dot, and where the bars meet less the dot
            d = min(dotRadius, h)
            if d > 0: addTriangles(arcPoints(d, 0, 2 * np.pi), [0.0, 0.0], "dot")
            for sx, sy in signs:
                corner = [sx * h, sy * h]
                points = [[sx * p[0], sy * p[1]] for p in arcPoints(d, 0, np.pi / 2)]
                addTriangles([[sx * h, 0.0]] + points + [[0.0, sy * h]], corner, "center")
        else:
            # where the arms meet
            addRect(-h, -h, h, h, "center")

        # the arms, from where they meet out to the edge
        if r > h:
            addRect(-r, -h, -h, h, "left")
            addRect(h, -h, r, h, "right")
            addRect(-h, h, h, r, "top")
            addRect(-h, -r, h, -h, "bottom")

        return np.array(quads, dtype=np.float32), parts

################################################################
# Full screen flicker stimulus
################################################################
class pglStimulusFlicker(_pglStimulus):
    '''
    Base class for random dot stimuli.
    
    Args:
        pgl: pgl instance
        temporalFrequency (float): Temporal frequency of the flicker in Hz. If None, defaults to half the frame rate.
        type (str): Type of flicker ('square' or 'sinusoidal'). Default is 'square'.
        x (float): X position of the center of the flicker in degrees. If None, defaults to 0.
        y (float): Y position of the center of the flicker in degrees. If None, defaults to 0.
        width (float): Width of the flicker in degrees. If None, defaults to screen width.
        height (float): Height of the flicker in degrees. If None, defaults to screen height.
        phase (float): Phase of the flicker in degrees. Default is 0.
        framewise (bool): If True, rather than use timestamps, the stimulus will assume that it is being
            called every frame and will update the phase based on the number of frames that have passed. 

    '''
    def __init__(self, pgl, temporalFrequency=None, type='square', x=None, y=None, width=None, height=None, phase=0.0, framewise=False):
        # call init function of parent class
        super().__init__(pgl)
        self.temporalFrequency = temporalFrequency
        self.type = type
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.phase = 2*np.pi*phase/360
        
        # get frame rate
        self.frameRate = pgl.getFrameRate()

        # set temporal frequency
        if temporalFrequency is None:
            self.temporalFrequency = self.frameRate / 2
        if width is None:
            self.width = pgl.screenWidth.deg
        if height is None:
            self.height = pgl.screenHeight.deg
        if x is None:
            self.x = 0
        if y is None:
            self.y = 0
            
        # interpret type
        if type.lower() in ['sinusoidal', 'sine', 'sin']:
            self.type = 0
        elif type.lower() in ['square']:
            self.type = 1
        else:
            print(f"(pgl:pglStimulusFlicker:init) Unknown type '{type}'. Defaulting to square")
            self.type = 1
            
        # initialize start time
        self.startTime = -1
        
        # initialize the frameCount used for framewise updates
        if framewise:
            self.framewise = True
            self.frameCount = 0
            self.framesPerCycle = self.frameRate / self.temporalFrequency
            if abs(round(self.framesPerCycle) - self.framesPerCycle) < 1e-9:
                print(f"(pgl:pglStimulusFlicker:init) Warning: temporalFrequency of {self.temporalFrequency} Hz corresponds to a non-integer number of frames per cycle ({self.framesPerCycle}). This may lead to temporal aliasing. Consider choosing a temporal frequency that is a divisor of the frame rate ({self.frameRate} Hz) to avoid this issue. Using {round(self.framesPerCycle)} frames per cycle instead.")
                self.framesPerCycle = round(self.framesPerCycle)
        else:
            self.framewise = False
        
    def __repr__(self):
        return f"<pglStimulusFlicker: temporalFrequency={self.temporalFrequency}, type={self.type}, x={self.x}, y={self.y}, width={self.width}, height={self.height}>"

    def display(self, useTargetPresentationTimestamp=True):
        '''
        Display the flicker stimulus

        Args:    
            useTargetPresentationTimestamp (bool): If True, target presentation timestamp is used, rather that getSecs to decide
                which phase of the stimulus to show. targetPresentationTimestamp gives the time
                that Metal predicts that the frame will be displayed (rather than the current cpu time)

        Returns:
            bool: True if a new cycle just started on this frame, False otherwise
        '''
        if self.framewise:
            # if framewise, we ignore timestamps and just update the phase based on the number of frames that have passed
            phase = self.phase + 2 * np.pi * (self.frameCount / self.framesPerCycle)
            newCycle = (self.frameCount % self.framesPerCycle) < 1
            self.frameCount += 1
        else:
            if useTargetPresentationTimestamp:
                # get the target presentation timestamp for this frame
                currentTime = self.pgl.getTargetPresentationTimestamp()
            else:
                # get the current time using getSecs
                currentTime = self.pgl.getSecs()
        
            if self.startTime == -1:
                self.startTime = currentTime
                self.lastCycleCount = 0
    
            # get elapsed time
            elapsedTime = currentTime - self.startTime
    
            # compute phase and cycle count
            phase = self.phase + 2 * np.pi * (elapsedTime * self.temporalFrequency % 1.0)
            currentCycleCount = int(elapsedTime * self.temporalFrequency)
    
            # detect new cycle
            newCycle = (currentCycleCount > self.lastCycleCount)
            self.lastCycleCount = currentCycleCount
    
        if self.type == 0:
            # sinusoidal flicker
            intensity = (np.sin(phase) + 1) / 2
        else:
            # square flicker
            intensity = 1.0 if phase < np.pi else 0.0
    
        # draw the rectangle
        self.pgl.rect(self.x, self.y, self.width, self.height, color=[intensity, intensity, intensity])
    
        return newCycle          
################################################################
# Random dot stimulus class
################################################################
class pglStimulusRandomDots(_pglStimulus):
    '''
    Base class for random dot stimuli.
    '''
    def __init__(self, pgl, width=10, height=10, color=[1,1,1], aperture='elliptical', density=10, dotSize=1, dotShape=1, dotAntialiasingBorder=0, noiseType='randomwalk'):
        # call init function of parent class
        super().__init__(pgl)
        self.width = width
        self.height = height
        self.aperture = aperture
        self.density = density
        self.dotSize = dotSize
        self.dotShape = dotShape
        self.dotAntialiasingBorder = dotAntialiasingBorder

        if noiseType.lower() in ['randomwalk', 'random', 'random walk']:
            self.noiseType = 0
        elif noiseType.lower() in ['movshon', 'replot']:
            self.noiseType = 1
        else:
            print(f"(pgl:pglStimulus:init) Unknown noise type '{noiseType}'. Defaulting to 'randomwalk'.")
            self.noiseType = 0

        # calculate number of dots
        self.n = int(self.width * self.height * self.density)
        if self.pgl.verbose>1: print(f"(pgl:pglStimulus:init) Creating random dot stimulus with {self.n} dots, size {self.dotSize}, shape {self.dotShape}, aperture {self.aperture}.")
        
        # validate color
        self.color = pgl.validateColor(color, n=self.n, forceN=True)
        self.color[:,3] = 1

        # create arrays of random positions
        rx = self.width / 2
        ry = self.height / 2
        self.x = np.random.uniform(-rx, rx, self.n)
        self.y = np.random.uniform(-ry, ry, self.n)
        self.z = np.zeros(self.n)

        # compute the radii squared for checking against oval apertures
        self.rx2 = rx * rx
        self.ry2 = ry * ry

        # default aperture check type
        if aperture not in ['elliptical', 'rectangular']:
            print(f"(pgl:pglStimulus:init) Error: Unknown aperture type '{aperture}'. Use 'elliptical' or 'rectangular'. Defaulting to elliptical")
            aperture = 'elliptical'

        if aperture == 'elliptical':
            self.apertureCheck = lambda x, y: (x**2 / self.rx2) + (y**2 / self.ry2) > 1
        elif aperture == 'rectangular':
            self.apertureCheck = lambda x, y: (np.abs(x) > rx) | (np.abs(y) > ry)
    
    def __repr__(self):
        return f"<pglStimulusRandomDot: {self.n} dots, size={self.dotSize}, shape={self.dotShape}, aperture={self.aperture}>"

    def display(self, direction=0, coherence=1.0, speed=1.0):
        '''
        Display the random dot stimulus

        Parameters:
        - direction: Direction of motion in degrees (default is 0).
        - coherence: Coherence of the motion (0 to 1, default is 1.0).
        - speed: Speed of the motion in degrees per second (default is 1.0
        '''
        # check if the dots are within the aperture
        invalidDots = self.apertureCheck(self.x, self.y)
        # make all dots visible
        self.color[:,3] = 1
        if np.any(invalidDots):
            # make dots outside of the aperture invisible
            self.color[invalidDots, 3] = 0
            self.x[invalidDots] = -self.x[invalidDots]
            self.y[invalidDots] = -self.y[invalidDots]
            self.z[invalidDots] = 0

        # draw the dots
        self.pgl.dots(self.x, self.y, self.z, color=self.color, dotSize=self.dotSize, dotShape=self.dotShape, dotAntialiasingBorder=self.dotAntialiasingBorder)

        # convert direction into an array of directions
        direction = np.deg2rad(direction)
        direction = np.tile(direction, self.n)

        # for incoherent motion, set the proportion of incoherent dots
        # to have a random direction
        incoherentDots = np.random.rand(self.n) > coherence
        if np.any(incoherentDots):
            if self.noiseType == 0:
                # set the direction of incoherent dots to a random direction
                randomDirections = np.random.uniform(0, 2 * np.pi, np.sum(incoherentDots))
                direction[incoherentDots] = randomDirections
            else:
                numIncoherentDots = np.sum(incoherentDots)
                # replot randomly
                self.x[incoherentDots] = np.random.uniform(-self.width/2, self.width/2, numIncoherentDots)
                self.y[incoherentDots] = np.random.uniform(-self.height/2, self.height/2, numIncoherentDots)
                

        # update positions based on direction and speed
        if speed != 0:
            self.x += (speed * np.cos(direction))/self.pgl.frameRate
            self.y += (speed * np.sin(direction))/self.pgl.frameRate

################################################################
# Image stimulus class
################################################################
class pglStimulusImage(_pglStimulus):
    '''
    Base class for image stimuli.
    '''
    def __init__(self, pgl):
        '''
        Initialize the image stimulus with an image instance.
        
        Args:
        '''
        super().__init__(pgl)
        self.nImages = 0
        self.currentImage = 0
        self.imageList = []
    
    def __repr__(self):
        return f"<pglStimulusImage: {self.currentImage+1}/{self.nImages}>"

    def addImage(self, imageData):
        '''
        Add an image to the stimulus.
        
        Args:
        - imageData: The image data to be added.
        '''
        (tf,imageData) = self.pgl.imageValidate(imageData)
        if not tf: return None
        
        # make into a pgl image
        imageInstance = self.pgl.imageCreate(imageData)
        if self.pgl.verbose>1: print(f"(pgl:pglStimulus:addImage) Adding image {imageInstance.imageNum} ({imageInstance.width}x{imageInstance.height})")
        self.imageList.append(imageInstance)
        # update count
        self.nImages += 1

    def display(self):
        '''
        Display the current image.
        '''
        if self.nImages == 0:
            print("(pgl:pglStimulus:display) No images to display.")
            return None
        
        # Print information about the stimulus
        if self.pgl.verbose>1: print(f"(pgl:pglStimulus:display) Displaying image {self.currentImage} of {self.nImages}.")

        # display current image        
        self.imageList[self.currentImage].display()

        # Increment the current image index
        self.currentImage = (self.currentImage + 1) % self.nImages
        
    def print(self):
        '''
        Print information about the stimulus.
        '''
        print(self.__repr__())
        # print info on each image
        for iImage in range(self.nImages):
            self.imageList[iImage].print()

################################################################
# Grating stimulus class
################################################################
class pglStimulusGrating(_pglStimulus):
    '''
    Sinusoidal grating between two colors, in a gaussian (Gabor), circular or
    rectangular aperture. With the defaults it is a 1 cycle/deg, 100% contrast
    black and white Gabor:

        gabor = pglStimulusGrating(pgl)
        gabor.display()

    Color:
        color is a shortcut name, one color, or two colors (the endpoints of the
        grating) in colorSpace. Shortcuts:
          "luminance" (default): black and white, rgb [1, 1, 1] and [0, 0, 0]
          "redGreen": isoluminant red and green, DKL [0, 0.12, 0] and [0, -0.12, 0]
          "blueYellow": isoluminant violet and yellow-green, DKL [0, 0, 0.7] and [0, 0, -0.7]
        One color means a grating from that color to gray (the display's mid gray,
        half the white's light output). Contrast shrinks both endpoints toward their
        midpoint; at contrast 1 the grating reaches the endpoints. The two colors are
        mixed in light (not in drawn values or Lab), so the grating averages to the
        midpoint color and two colors of equal luminance give an isoluminant grating.

        colorSpace is one of:
          "rgb" (default): drawn rgb values (0-1)
          "dkl": cone contrast relative to the mid gray: [luminance, L-M, S] (see
              pglDisplayCalibrations.XYZ2dkl). The redGreen and blueYellow shortcuts
              use it, because its axes isolate the cone-opponent channels of early vision.
          "lab": CIE L*a*b* relative to the display white, e.g. [70, 40, 0] and [70, -40, 0]
          "xyz", "xyy": CIE XYZ, or x, y and luminance Y

    Calibration:
        Colors other than rgb need calibrations=e.getDisplayCalibrations() (luminance and
        spectral calibrations of the display) to convert them to drawn rgb. With
        calibrations, the grating is correct whatever calibrateForGamma is set to; but use
        1.0 for gratings, so that pixels blended by display scaling still mix in light.
        Without calibrations, rgb colors are mixed in drawn values, which is only right on
        a display linearized with calibrateForGamma 1.0.

    Background:
        The aperture fades to the grating's mean color, so draw it on that color for no
        visible edge: pgl.clearScreen(grating.background)

    Bit depth:
        The frame buffer holds 256 levels per color (colorBitDepth "8 bit") or 1024 ("10 bit"),
        so a low contrast grating spans only a few levels. When it is made, the grating rounds
        its colors to those levels and keeps in grating.quantization how many levels it spans,
        how much rounding changes its contrast and, for isoluminant gratings, how much
        luminance contrast rounding adds. It warns (once for similar gratings) if there are
        fewer than 16 levels, contrast changes by more than 10%, or more than 0.5% luminance
        contrast is added; warnQuantization=False turns this off.

    Drifting:
        With temporalFrequency set, one cycle of frames is made ahead of time, and each
        display() shows the frame for the current time (from the frame's target
        presentation time), so the drift keeps the right speed even if frames are dropped
        or display() is not called every frame. Call display() each frame the grating
        is shown; reset() restarts the cycle at its first frame. Since the stripes only
        change across the grating, each frame is a single row of colors (exact at any
        gamma), and the aperture is a mask drawn on top. The display blends a soft
        mask edge (gaussian, or circular with edgeWidth > 0) in drawn values, which is
        exact only with calibrateForGamma 1.0; at other settings there is a warning.

    Args:
        pgl: pgl instance (screen open in visualAngle coordinates)
        width, height (float): size in degrees (default 8); None for the screen size
        spatialFrequency (float): cycles per degree
        orientation (float): degrees clockwise, 0 for vertical stripes; the aperture turns with the stripes
        phase (float): degrees
        contrast (float): 0 to 1, fraction of the way from the midpoint to the endpoints
        color (str or array): shortcut, one color, or two colors (see above)
        colorSpace (str): space of color: "rgb", "dkl", "lab", "xyz" or "xyy"
        calibrations (pglDisplayCalibrations): from e.getDisplayCalibrations(); needed
            for colors other than rgb
        aperture (str): "gaussian" (default), "circular" (elliptical if width and height
            differ) or "rectangular"
        std (float or (float, float)): gaussian standard deviation in degrees across and
            along the stripes (x, y at orientation 0); defaults to width / 8, height / 8
        edgeWidth (float): width in degrees of the soft (raised cosine) edge of the circular aperture
        temporalFrequency (float): drift in Hz (0 for a static grating)
        direction (int): 1 or -1 to drift either way, 0 for a contrast reversing grating
        warnQuantization (bool): warn when rounding to the frame buffer's levels changes the
            grating (see Bit depth above); default True

    e.g., isoluminant red-green grating in a circular aperture:
        calibrations = e.getDisplayCalibrations()
        grating = pglStimulusGrating(pgl, color="redGreen", contrast=0.5, aperture="circular", calibrations=calibrations)
        pgl.clearScreen(grating.background)
        grating.display()
    '''
    # color shortcuts: (color space, first endpoint, second endpoint)
    colorShortcuts = {"luminance": ("rgb", [1, 1, 1], [0, 0, 0]), "redGreen": ("dkl", [0, 0.12, 0], [0, -0.12, 0]), "blueYellow": ("dkl", [0, 0, 0.7], [0, 0, -0.7])}

    # ================================================================
    def __init__(self, pgl, width=8, height=8, spatialFrequency=1.0, orientation=0.0, phase=0.0, contrast=1.0, color="luminance", colorSpace="rgb", calibrations=None, aperture="gaussian", std=None, edgeWidth=0.5, temporalFrequency=0.0, direction=1, warnQuantization=True):
        super().__init__(pgl)
        self.width = pgl.screenWidth.deg if width is None else width
        self.height = pgl.screenHeight.deg if height is None else height
        self.spatialFrequency, self.orientation, self.phase, self.contrast = spatialFrequency, orientation, phase, contrast
        self.color, self.colorSpace, self.calibrations = color, colorSpace.lower(), calibrations
        self.aperture, self.std, self.edgeWidth = aperture.lower(), std, edgeWidth
        self.temporalFrequency, self.direction = temporalFrequency, direction
        self.warnQuantization = warnQuantization
        # what rounding to the frame buffer's levels does to the grating (see _checkQuantization)
        self.quantization = None
        # drawn rgb of the grating's mean color, to draw it on
        self.background = None
        # one image for a static grating; for a drifting one, a one-row image per frame of a cycle and an aperture mask
        self.images = []
        self.mask = None
        # drawn rgb of a static grating, in its own frame (before rotating to its orientation)
        self.matrix = None
        self.startTime = None

        if pgl.coordinateFrame != "visualAngle":
            pglMessages.warning("Gratings are sized in degrees. Run pgl.visualAngle() before making one.")
            return
        if not 0 <= contrast <= 1:
            pglMessages.warning(f"Grating contrast must be between 0 and 1, not {contrast}.")
            return
        if direction not in (-1, 0, 1):
            pglMessages.warning(f"Grating direction must be 1 or -1 to drift, or 0 to reverse contrast, not {direction}.")
            return

        # endpoints as linear rgb (light from each primary), and the light at the midpoint
        endpoints = self._getEndpoints()
        if endpoints is None: return
        mean, halfDifference = (endpoints[0] + endpoints[1]) / 2, (endpoints[0] - endpoints[1]) / 2
        if not self._checkGamut(mean, halfDifference): return
        self.background = self._linear2drawn(mean)

        # pixel positions in degrees in the grating's own frame, across the stripes (u) and along
        # them (v); display() rotates the grating to its orientation
        u = np.linspace(-self.width / 2, self.width / 2, int(self.width * pgl.xDeg2Pix))
        v = np.linspace(-self.height / 2, self.height / 2, int(self.height * pgl.yDeg2Pix))
        U, V = np.meshgrid(u, v)
        weight = self._getAperture(U, V)
        if weight is None: return
        position = 2 * np.pi * spatialFrequency * u + np.deg2rad(phase)
        self._checkQuantization(mean, halfDifference, position)

        # static: one image with the aperture built in, exact at any gamma
        if temporalFrequency == 0:
            carrier = np.sin(position)[None, :]
            # mix the endpoints in light: -1 is the second endpoint, 1 the first
            self.matrix = self._linear2drawn(mean + (contrast * weight * carrier)[..., None] * halfDifference)
            self.images.append(self._createImage(self.matrix))
            return

        # drifting or contrast reversing: the stripes only change across the grating, so each frame
        # is one row of colors (one frame per display refresh over a cycle)
        nFrames = max(1, int(round(pgl.getFrameRate() / abs(temporalFrequency))))
        for iFrame in range(nFrames):
            cyclePhase = 2 * np.pi * iFrame / nFrames
            if direction == 0: carrier = np.cos(cyclePhase) * np.sin(position)
            else: carrier = np.sin(position + direction * cyclePhase)
            self.images.append(self._createImage(self._linear2drawn(mean + (contrast * carrier)[:, None] * halfDifference)[None]))

        # the aperture is a mask in the background color drawn on top, transparent where the grating shows
        if self.aperture == "rectangular": return
        self.mask = self._createImage(np.concatenate([np.broadcast_to(self.background, weight.shape + (3,)), (1 - weight)[..., None]], axis=-1))
        # the display blends the mask in drawn values, which are proportional to light only at gamma 1.0
        if self.calibrations is not None and self.calibrations.gamma != 1.0 and np.any((weight > 0.001) & (weight < 0.999)):
            pglMessages.warning(f"The soft edge of this drifting grating's {self.aperture} aperture is blended into the background by the display in drawn rgb values, which are proportional to light only with calibrateForGamma 1.0 (it is {self.calibrations.gamma}). The stripes are exact, but the falloff to the background will be slightly off in color and luminance. To fix, use calibrateForGamma 1.0, or a hard edge (aperture='circular' with edgeWidth=0, or 'rectangular').", level=1)

    # ================================================================
    # warned once per bit depth, color and contrast range (factor of 2) in a session
    _quantizationWarnings = set()

    # ================================================================
    def _checkQuantization(self, mean, halfDifference, position):
        '''
        Round one row across the grating (at full aperture weight) to the frame buffer's levels
        and check what that does: how many levels the modulation spans, how much its contrast
        changes and, for an isoluminant grating, how much luminance contrast rounding adds.
        Keeps the result in self.quantization and warns if rounding changes the grating.
        '''
        bitDepth = getattr(self.pgl, "colorBitDepth", None)
        nLevels = {"8 bit": 255, "10 bit": 1023}.get(bitDepth)
        if nLevels is None or self.contrast == 0: return
        drawn = self._linear2drawn(mean + (self.contrast * np.sin(position))[:, None] * halfDifference)
        shown = np.round(drawn * nLevels) / nLevels
        result = {"bitDepth": bitDepth, "levels": int(max(len(np.unique(shown[:, channel])) for channel in range(3)))}

        if self.calibrations is not None and self.calibrations.spectrum is not None:
            # contrast along the grating's direction in DKL space, relative to its mean color
            intended = self.calibrations.rgb2dkl(drawn, background=self.background)
            displayed = self.calibrations.rgb2dkl(shown, background=self.background)
            peak = intended[np.argmax(np.linalg.norm(intended, axis=1))]
            direction = peak / np.linalg.norm(peak)
            amplitude = lambda dkl: (np.max(dkl @ direction) - np.min(dkl @ direction)) / 2
            result["contrastError"] = float(abs(amplitude(displayed) / amplitude(intended) - 1))
            # an isoluminant grating should have no luminance contrast
            if np.max(np.abs(intended[:, 0])) < 1e-3: result["addedLuminance"] = float(np.max(np.abs(displayed[:, 0])))
        else:
            # without calibrations, contrast in drawn values of the channel that changes most
            channel = int(np.argmax(np.ptp(drawn, axis=0)))
            result["contrastError"] = float(abs(np.ptp(shown[:, channel]) / np.ptp(drawn[:, channel]) - 1))
        self.quantization = result

        # warn once for similar gratings
        problems = []
        if result["levels"] < 16: problems.append(f"spans only {result['levels']} levels per color")
        if result["contrastError"] > 0.1: problems.append(f"rounding changes its contrast by {result['contrastError'] * 100:.0f}%")
        if result.get("addedLuminance", 0) > 0.005: problems.append(f"rounding adds {result['addedLuminance'] * 100:.1f}% luminance contrast")
        if not problems or not self.warnQuantization: return
        key = (bitDepth, str(self.color), self.colorSpace, int(np.floor(np.log2(self.contrast))))
        if key in pglStimulusGrating._quantizationWarnings: return
        pglStimulusGrating._quantizationWarnings.add(key)
        if bitDepth == "8 bit": fix = 'For more levels, set colorBitDepth to "10 bit" in pgl.settings() (check that the display shows them with pglDisplayCalibration.validateBitDepth).'
        else: fix = "This is near the limit of what the display can show."
        pglMessages.warning(f"With a {bitDepth} frame buffer, this grating (contrast {self.contrast}) {', and '.join(problems)}. {fix} Similar gratings will not warn again; warnQuantization=False turns this off.", level=1)

    # ================================================================
    def _createImage(self, imageData):
        '''
        Make a pgl image that does not wrap at its edges when filtered
        '''
        image = self.pgl.imageCreate(imageData)
        if image is not None: image.addressMode = 0
        return image

    # ================================================================
    def _getEndpoints(self):
        '''
        The grating's two endpoint colors as linear rgb (2 x 3), or None with a warning
        '''
        if isinstance(self.color, str):
            if self.color not in self.colorShortcuts:
                pglMessages.warning(f"Unknown grating color '{self.color}'. Use one of {list(self.colorShortcuts)}, or give one or two colors.")
                return None
            colorSpace, first, second = self.colorShortcuts[self.color]
            colors = np.array([first, second], dtype=float)
        else:
            colorSpace, colors = self.colorSpace, np.atleast_2d(np.asarray(self.color, dtype=float))
            if colors.shape not in ((1, 3), (2, 3)):
                pglMessages.warning(f"Grating color should be one color or two colors of 3 values each, not shape {np.asarray(self.color).shape}.")
                return None
        linear = self._color2linear(colors, colorSpace)
        if linear is None: return None
        # one color: a grating from that color to the mid gray
        if len(linear) == 1: linear = np.vstack([linear, [0.5, 0.5, 0.5]])
        return linear

    # ================================================================
    def _color2linear(self, colors, colorSpace):
        '''
        Convert colors in colorSpace to linear rgb (not clipped), or None with a warning
        '''
        if colorSpace not in ("rgb", "dkl", "lab", "xyz", "xyy"):
            pglMessages.warning(f"Unknown grating colorSpace '{colorSpace}'. Use 'rgb', 'dkl', 'lab', 'xyz' or 'xyy'.")
            return None
        # drawn rgb: through the calibration if there is one, otherwise taken as already linear
        if colorSpace == "rgb":
            return colors if self.calibrations is None else self.calibrations.rgb2linear(colors)
        if self.calibrations is None:
            pglMessages.warning(f"A grating with {colorSpace} colors needs the display calibrations to convert them to rgb. Pass calibrations=e.getDisplayCalibrations().")
            return None
        if not self.calibrations._requireSpectrum(): return None
        if colorSpace == "dkl": XYZ = self.calibrations.dkl2XYZ(colors)
        elif colorSpace == "lab": XYZ = self.calibrations.spectrum.lab2XYZ(colors)
        elif colorSpace == "xyy": XYZ = self.calibrations.spectrum.xyY2XYZ(colors)
        else: XYZ = colors
        return None if XYZ is None else self.calibrations.spectrum.XYZ2rgb(XYZ)

    # ================================================================
    def _checkGamut(self, mean, halfDifference):
        '''
        True if the grating at its contrast is within what the display can show,
        otherwise warns with the largest contrast that is
        '''
        low, high = mean - self.contrast * np.abs(halfDifference), mean + self.contrast * np.abs(halfDifference)
        if np.all(low >= -1e-6) and np.all(high <= 1 + 1e-6): return True
        with np.errstate(divide="ignore", invalid="ignore"):
            maxContrast = np.min(np.where(halfDifference != 0, np.minimum(mean, 1 - mean) / np.abs(halfDifference), np.inf))
        name = f"{self.color} grating" if isinstance(self.color, str) else "grating"
        if maxContrast < 0: pglMessages.warning(f"The mean color of the {name} is outside what the display can show. Choose colors closer to gray.")
        else: pglMessages.warning(f"The {name} at contrast {self.contrast} is outside what the display can show. The largest contrast it can show is {maxContrast:.2f}; lower the contrast or choose colors closer to gray.")
        return False

    # ================================================================
    def _linear2drawn(self, linear):
        '''
        Convert linear rgb to the rgb values to draw (unchanged without calibrations)
        '''
        linear = np.clip(linear, 0, 1)
        return linear if self.calibrations is None else self.calibrations.linear2rgb(linear)

    # ================================================================
    def _getAperture(self, X, Y):
        '''
        Aperture weight (0-1) at each pixel, or None with a warning
        '''
        if self.aperture == "gaussian":
            std = (self.width / 8, self.height / 8) if self.std is None else np.broadcast_to(self.std, 2)
            return np.exp(-X**2 / (2 * std[0]**2) - Y**2 / (2 * std[1]**2))
        if self.aperture == "circular":
            # distance inside the edge in degrees, ramped with a raised cosine over edgeWidth
            radiusX, radiusY = self.width / 2, self.height / 2
            inside = (1 - np.sqrt((X / radiusX)**2 + (Y / radiusY)**2)) * min(radiusX, radiusY)
            if self.edgeWidth <= 0: return (inside >= 0).astype(float)
            return 0.5 - 0.5 * np.cos(np.pi * np.clip(inside / self.edgeWidth, 0, 1))
        if self.aperture == "rectangular": return np.ones_like(X)
        pglMessages.warning(f"Unknown grating aperture '{self.aperture}'. Use 'gaussian', 'circular' or 'rectangular'.")
        return None

    # ================================================================
    def __repr__(self):
        return f"<pglStimulusGrating: {self.color} {self.width}x{self.height} deg, {self.spatialFrequency} c/deg, contrast {self.contrast}, {self.aperture} aperture, {len(self.images)} frame(s)>"

    # ================================================================
    def display(self, x=0, y=0):
        '''
        Draw the grating centered at x, y (degrees). A drifting grating draws the frame for the current time.
        '''
        if len(self.images) == 0: return
        # orientation is clockwise, image rotation counterclockwise
        rotation = -self.orientation
        iFrame = 0
        if len(self.images) > 1:
            currentTime = self.pgl.getTargetPresentationTimestamp()
            if self.startTime is None: self.startTime = currentTime
            # nearest frame to the current point in the cycle
            iFrame = int(round(((currentTime - self.startTime) * abs(self.temporalFrequency) % 1) * len(self.images))) % len(self.images)
        self.images[iFrame].display(x, y, self.width, self.height, rotation=rotation)
        if self.mask is not None: self.mask.display(x, y, self.width, self.height, rotation=rotation)

    # ================================================================
    def reset(self):
        '''
        Restart a drifting grating at the first frame of its cycle on the next display()
        '''
        self.startTime = None

    # ================================================================
    def print(self):
        '''
        Print information about the grating
        '''
        pglMessages.print(self.__repr__())
        if self.background is not None: pglMessages.print(f"Background (mean color) rgb: {np.round(self.background, 4)}")
        if self.quantization is not None: pglMessages.print(f"Rounded to the {self.quantization['bitDepth']} frame buffer: {self.quantization}")

################################################################
# Checkerboard stimulus class
################################################################
class _pglStimulusCheckerboard(_pglStimulus):
    '''
    Base class for checkerboard stimuli.
    '''
    def __init__(self, pgl,x=0,y=0,width=None,height=None,checkWidth=1.0,checkHeight=1.0,temporalFrequency=1.0,color=None,temporalSquareWave=True):
        '''
        Initialize the checkerboard stimulus.
        '''
        super().__init__(pgl)
        self.x = x
        self.y = y
        self.width = pgl.screenWidth.deg if width is None else width
        self.height = pgl.screenHeight.deg if height is None else height
        self.checkWidth = checkWidth
        self.checkHeight = checkHeight
        self.color = pgl.validateColor(color, n=2, forceN=True, withAlpha=False) if color is not None else np.array([[1, 1, 1], [0, 0, 0]], dtype=np.float32)
        self.startTime = pgl.getSecs()
        self.temporalFrequency = temporalFrequency
        self.temporalSquareWave = temporalSquareWave

        if self.width <= 0:
            print("(pgl:pglStimuli:checkerboard) ❌ width must be greater than 0, resetting to screen width.")
            self.width = pgl.screenWidth.deg

        if self.height <= 0:
            print("(pgl:pglStimuli:checkerboard) ❌ height must be greater than 0, resetting to screen height.")
            self.height = pgl.screenHeight.deg

    def __repr__(self):
        return f"<pglStimulusCheckerboard: center: ({self.x}, {self.y}) size: {self.width}x{self.height} checkSize: {self.checkWidth}x{self.checkHeight} color: {self.color}>"

################################################################
# Flickering Checkerboard stimulus class
################################################################
class pglStimulusCheckerboardFlickering(_pglStimulusCheckerboard):
    def display(self, stimulusPhase=0):
        '''
        Display the checkerboard stimulus
        '''
        # x coordinates
        xMin = self.x - self.width / 2
        xMax = self.x + self.width / 2
        
        # calculate the phase of the checkerboard
        phase = stimulusPhase + self.temporalFrequency * 2 * np.pi * (self.pgl.getSecs() - self.startTime)
        
        # Make the temporal pattern a square wave if set
        # otherwise sinusoidal motion
        if self.temporalSquareWave:
            cosPhase = np.where(np.cos(phase) >= 0, 1, 0)
        else:
          cosPhase = np.cos(phase)
        
        # calculate x coordinates
        xCoords = np.arange(xMin + cosPhase*self.checkWidth, xMax, self.checkWidth)
        if (xCoords[-1] < xMax): xCoords = np.append(xCoords, xMax)
        if (xCoords[0] < xMin): xCoords[0] = xMin
        xCoords = np.insert(xCoords, 0, xMin)
        # calculate the number of x coordinates
        Nx = len(xCoords) - 1

        # y coordinates
        yMin = self.y - self.height / 2
        yMax = self.y + self.height / 2
        yCoords = np.arange(yMin, yMax, self.checkHeight)
        if (yCoords[-1] < yMax): yCoords = np.append(yCoords, yMax)
        if (yCoords[0] > yMin): yCoords = np.insert(yCoords, 0, yMin)
        Ny = len(yCoords) - 1

        # create a checkerboard pattern
        iQuad = 0
        quad = np.zeros((Nx * Ny, 4, 2), dtype=np.float32)
        colors = np.zeros((Nx * Ny, 3), dtype=np.float32)
        for jCoord in range(len(yCoords)-1):
            colorIndex = jCoord % 2
            for iCoord in range(len(xCoords)-1):
                quad[iQuad,:,:] = np.array([[xCoords[iCoord], yCoords[jCoord]],
                                         [xCoords[iCoord+1], yCoords[jCoord]],
                                         [xCoords[iCoord+1], yCoords[jCoord+1]],
                                         [xCoords[iCoord], yCoords[jCoord+1]]])
                colors[iQuad,:] = self.color[colorIndex % 2]
                colorIndex += 1
                iQuad += 1
        # draw the checkerboard
        self.pgl.quad(quad, color=colors)

################################################################
# Sliding Checkerboard stimulus class
################################################################
class pglStimulusCheckerboardSliding(_pglStimulusCheckerboard):
    def display(self, stimulusPhase=0):
        '''
        Display the checkerboard stimulus
        '''
        # x coordinates
        xMin = self.x - self.width / 2
        xMax = self.x + self.width / 2
        
        # calculate the phase of the checkerboard
        phase = -1 + 2 * ((stimulusPhase + self.temporalFrequency * (self.pgl.getSecs() - self.startTime)) % 1)

        # calculate x coordinates that slide in one direction 
        xCoordsOdd = np.arange(xMin + phase*self.checkWidth, xMax, self.checkWidth)        
        if (xCoordsOdd[-1] < xMax): xCoordsOdd = np.append(xCoordsOdd, xMax)
        if (phase <= 0): xCoordsOdd[0] = xMin        
        xCoordsOdd = np.insert(xCoordsOdd, 0, xMin)

        # calculate the number of x coordinates
        NxOdd = len(xCoordsOdd) - 1

        # calculate x coordinates that slide in the other direction 
        xCoordsEven = np.arange(xMin - phase*self.checkWidth, xMax, self.checkWidth)        
        if (xCoordsEven[-1] < xMax): xCoordsEven = np.append(xCoordsEven, xMax)
        if (phase > 0): xCoordsEven[0] = xMin        
        xCoordsEven = np.insert(xCoordsEven, 0, xMin)

        # calculate the number of x coordinates
        NxEven = len(xCoordsEven) - 1

        # y coordinates
        yMin = self.y - self.height / 2
        yMax = self.y + self.height / 2
        yCoords = np.arange(yMin, yMax, self.checkHeight)
        if (yCoords[-1] < yMax): yCoords = np.append(yCoords, yMax)
        if (yCoords[0] > yMin): yCoords = np.insert(yCoords, 0, yMin)
        Ny = len(yCoords) - 1

        Nx = max(NxOdd, NxEven)
        # create a checkerboard pattern
        iQuad = 0
        quad = np.zeros((Nx * Ny, 4, 2), dtype=np.float32)
        colors = np.zeros((Nx * Ny, 3), dtype=np.float32)
        for jCoord in range(len(yCoords)-1):
            if jCoord % 2 == 0:
                # even rows use xCoordsEven
                xCoords = xCoordsEven
            else:
                # odd rows use xCoordsOdd
                xCoords = xCoordsOdd
            colorIndex = jCoord % 2
            for iCoord in range(len(xCoords)-1):
                quad[iQuad,:,:] = np.array([[xCoords[iCoord], yCoords[jCoord]],
                                            [xCoords[iCoord+1], yCoords[jCoord]],
                                            [xCoords[iCoord+1], yCoords[jCoord+1]],
                                            [xCoords[iCoord], yCoords[jCoord+1]]])
                colors[iQuad,:] = self.color[colorIndex % 2]
                colorIndex += 1
                iQuad += 1
        # draw the checkerboard
        self.pgl.quad(quad, color=colors)
 
################################################################
# Radial Checkerboard stimulus class
################################################################
class _pglStimulusRadialCheckerboard(_pglStimulus):
    '''
    Base class for radial checkerboard stimuli.
    '''
    def __init__(self, pgl, x=0, y=0, radialWidth=360, theta=0, outerRadius=None, innerRadius=None, checkRadialWidth = 15.0, checkRadialLength=1.0, temporalFrequency = 1.0, temporalSquareWave=True, color=None):
        '''
        Initialize the checkerboard stimulus.
        '''
        super().__init__(pgl)
        self.x = x
        self.y = y
        self.radialWidth = np.deg2rad(radialWidth)
        self.theta = np.deg2rad(theta)

        minRadius = min(self.pgl.screenWidth.deg,self.pgl.screenHeight.deg)/2 
        self.innerRadius = 0 if innerRadius is None else innerRadius
        self.outerRadius = minRadius if outerRadius is None else outerRadius

        self.checkRadialWidth = np.deg2rad(checkRadialWidth)
        self.checkRadialLength = checkRadialLength
        self.color = pgl.validateColor(color, n=2, forceN=True, withAlpha=False) if color is not None else np.array([[1, 1, 1], [0, 0, 0]], dtype=np.float32)
        
        self.startTime = pgl.getSecs()
        self.temporalFrequency = temporalFrequency
        self.temporalSquareWave = temporalSquareWave

        if self.radialWidth <= 0:
            print("(pgl:pglStimuli:checkerboard) ❌ radialWidth must be greater than 0, resetting to 360 degrees.")
            self.radialWidth = np.deg2rad(360)

        if self.innerRadius < 0:
            print("(pgl:pglStimuli:checkerboard) ❌ innerRadius must be greater than or equal to 0, resetting to 0.")
            self.innerRadius = 0

        if self.outerRadius <= 0:
            print("(pgl:pglStimuli:checkerboard) ❌ outerRadius must be greater than 0, resetting to minRadius.")
            self.outerRadius = minRadius

    def __repr__(self):
        return f"<pglStimulusCheckerboard: center: ({self.x}, {self.y}) theta: {np.rad2deg(self.theta)} radius: {self.innerRadius}->{self.outerRadius} radialWidth: {np.rad2deg(self.radialWidth)} checkSize: {np.rad2deg(self.checkRadialWidth)}x{self.checkRadialLength} color: {self.color}>"

################################################################
# Flickering Radial Checkerboard stimulus class
################################################################
class pglStimulusRadialCheckerboardFlickering(_pglStimulusRadialCheckerboard):
    def display(self, stimulusPhase=0):
        '''
        Display the checkerboard stimulus
        '''

        # calculate the phase of the checkerboard
        phase = stimulusPhase + self.temporalFrequency * 2 * np.pi * (self.pgl.getSecs() - self.startTime)
        
        # Make the temporal pattern a square wave if set
        # otherwise sinusoidal motion
        if self.temporalSquareWave:
            cosPhase = np.where(np.cos(phase) >= 0, 1, 0)
        else:
          cosPhase = np.cos(phase)

        # calculate r coordinates
        rCoords = np.arange(self.innerRadius + cosPhase*self.checkRadialLength, self.outerRadius, self.checkRadialLength)
        if (rCoords[-1] < self.outerRadius): rCoords = np.append(rCoords, self.outerRadius)
        if (rCoords[0] < self.innerRadius): rCoords[0] = self.innerRadius
        rCoords = np.insert(rCoords, 0, self.innerRadius)
        # calculate the number of r coordinates
        Nr = len(rCoords) - 1

        # theta coordinates
        thetaMin = self.theta - self.radialWidth / 2
        thetaMax = self.theta + self.radialWidth / 2
        thetaCoords = np.arange(thetaMin, thetaMax + self.checkRadialWidth, self.checkRadialWidth)
        Ntheta = len(thetaCoords) - 1

        # create a checkerboard pattern
        iQuad = 0
        quad = np.zeros((Nr * Ntheta, 4, 2), dtype=np.float32)
        colors = np.zeros((Nr * Ntheta, 3), dtype=np.float32)
        for jCoord in range(len(thetaCoords)-1):
            colorIndex = jCoord % 2
            for iCoord in range(len(rCoords)-1):
                quad[iQuad,:,:] = np.array([[self.x + rCoords[iCoord] * np.cos(thetaCoords[jCoord]), self.y + rCoords[iCoord] * np.sin(thetaCoords[jCoord])],
                                         [self.x + rCoords[iCoord+1] * np.cos(thetaCoords[jCoord]), self.y + rCoords[iCoord+1] * np.sin(thetaCoords[jCoord])],
                                         [self.x + rCoords[iCoord+1] * np.cos(thetaCoords[jCoord+1]), self.y + rCoords[iCoord+1] * np.sin(thetaCoords[jCoord+1])],
                                         [self.x + rCoords[iCoord] * np.cos(thetaCoords[jCoord+1]), self.y + rCoords[iCoord] * np.sin(thetaCoords[jCoord+1])]])
                colors[iQuad,:] = self.color[colorIndex % 2]
                colorIndex += 1
                iQuad += 1
        # draw the checkerboard
        self.pgl.quad(quad, color=colors)

################################################################
# Sliding Radial checkerboard stimulus class
################################################################
class pglStimulusRadialCheckerboardSliding(_pglStimulusRadialCheckerboard):
    def display(self, stimulusPhase=0):
        '''
        Display the checkerboard stimulus
        '''
        # calculate the phase of the checkerboard
        phase = -1 + 2 * ((stimulusPhase + self.temporalFrequency * (self.pgl.getSecs() - self.startTime)) % 1)

        # calculate r coordinates that slide in one direction 
        rCoordsOdd = np.arange(self.innerRadius + phase*self.checkRadialLength, self.outerRadius, self.checkRadialLength)
        if (rCoordsOdd[-1] < self.outerRadius): rCoordsOdd = np.append(rCoordsOdd, self.outerRadius)
        if (phase <= 0): rCoordsOdd[0] = self.innerRadius        
        rCoordsOdd = np.insert(rCoordsOdd, 0, self.innerRadius)

        # calculate the number of r coordinates
        NrOdd = len(rCoordsOdd) - 1

        # calculate r coordinates that slide in the other direction 
        rCoordsEven = np.arange(self.innerRadius - phase*self.checkRadialLength, self.outerRadius, self.checkRadialLength)        
        if (rCoordsEven[-1] < self.outerRadius): rCoordsEven = np.append(rCoordsEven, self.outerRadius)
        if (phase > 0): rCoordsEven[0] = self.innerRadius        
        rCoordsEven = np.insert(rCoordsEven, 0, self.innerRadius)

        # calculate the number of r coordinates
        NrEven = len(rCoordsEven) - 1

        # theta coordinates
        thetaMin = self.theta - self.radialWidth / 2
        thetaMax = self.theta + self.radialWidth / 2
        thetaCoords = np.arange(thetaMin, thetaMax + self.checkRadialWidth, self.checkRadialWidth)
        Ntheta = len(thetaCoords) - 1

        Nr = max(NrOdd, NrEven)
        # create a checkerboard pattern
        iQuad = 0
        quad = np.zeros((Nr * Ntheta, 4, 2), dtype=np.float32)
        colors = np.zeros((Nr * Ntheta, 3), dtype=np.float32)
        for jCoord in range(len(thetaCoords)-1):
            if jCoord % 2 == 0:
                # even rows use rCoordsEven
                rCoords = rCoordsEven
            else:
                # odd rows use rCoordsOdd
                rCoords = rCoordsOdd
            colorIndex = jCoord % 2
            for iCoord in range(len(rCoords)-1):
                quad[iQuad,:,:] = np.array([[self.x + rCoords[iCoord] * np.cos(thetaCoords[jCoord]), self.y + rCoords[iCoord] * np.sin(thetaCoords[jCoord])],
                                            [self.x + rCoords[iCoord+1] * np.cos(thetaCoords[jCoord]), self.y + rCoords[iCoord+1] * np.sin(thetaCoords[jCoord])],
                                            [self.x + rCoords[iCoord+1] * np.cos(thetaCoords[jCoord+1]), self.y + rCoords[iCoord+1] * np.sin(thetaCoords[jCoord+1])],
                                            [self.x + rCoords[iCoord] * np.cos(thetaCoords[jCoord+1]), self.y + rCoords[iCoord] * np.sin(thetaCoords[jCoord+1])]])
                colors[iQuad,:] = self.color[colorIndex % 2]
                colorIndex += 1
                iQuad += 1
        # draw the checkerboard
        self.pgl.quad(quad, color=colors)
       
################################################################
# Bar stimulus class
################################################################
class pglStimulusBar(_pglStimulus):
    def __init__(self, pgl, width=1.0, speed=1.0, dir=0, nVolumesPerSweep=None, stepPosition=True, sweepWidth=None, sweepHeight=None, volumeNumber=None):
        super().__init__(pgl)
        
        # save parameters
        self.width = width
        self.speed = speed
        self.dir = dir
        self.stepPosition = stepPosition
        self.nVolumesPerSweep = nVolumesPerSweep
        
        # get the screen width and height if not provided
        self.sweepWidth = pgl.screenWidth.deg if sweepWidth is None else sweepWidth
        self.sweepHeight = pgl.screenHeight.deg if sweepHeight is None else sweepHeight

        # set the height to the diagonal length (so that the bars
        # display full screen even if they are moving in an oblique direction)
        self.height = np.sqrt(self.sweepHeight**2 + self.sweepWidth**2)
                
        # create the bar stimulus
        self.barStimulus = pglStimulusCheckerboardSliding(pgl, width=self.width, height=self.height)

        # start the pass
        if volumeNumber is not None:
            self.initPass(volumeNumber=volumeNumber)
        else:
            # signal that we need to initPass when we get the first volume
            self.volumeNumber = None
        
    def display(self, dir=0, volumeNumber=0):
        """Display the bar, restarting completed sweeps when drawing resumes.

        Volume-based drawing may pause during blank catch trials. Restart
        when the previous sweep has reached or passed its final boundary,
        rather than requiring a display call at exactly that boundary.
        """
        # Initialize the first pass in either time-based or volume-based mode.
        if self.volumeNumber is None:
            self.initPass(volumeNumber=volumeNumber)

        # Drawing can skip the exact boundary during a catch. Anchor the next
        # sweep to the current volume so it starts at the beginning, not midway.
        elif self.nVolumesPerSweep is not None and volumeNumber - self.volumeNumber >= self.nVolumesPerSweep:
            self.initPass(volumeNumber=volumeNumber)

        # Rotate the bar into the requested sweep direction.
        self.pgl.setTransformRotation(dir)

        # Position relative to this sweep's starting volume or starting time.
        if self.nVolumesPerSweep is not None:
            self.barStimulus.x = self.passStartX + self.stepSizePerVolume * (volumeNumber - self.volumeNumber)
        elif self.stepPosition:
            # Time-based stepped motion advances by approximately a bar width.
            self.thisX = self.passStartX + self.speed * (self.pgl.getSecs() - self.passStartTime)
            if self.thisX - self.barStimulus.x > self.width: self.barStimulus.x = self.thisX
        else:
            # Time-based continuous motion.
            self.barStimulus.x = self.passStartX + self.speed * (self.pgl.getSecs() - self.passStartTime)

        # Draw the checkerboard bar and restore the coordinate rotation.
        self.barStimulus.display()
        self.pgl.setTransformRotation(0)

        # Time-based sweeps restart after moving beyond the sweep area.
        if self.nVolumesPerSweep is None and self.barStimulus.x > self.passEndX:
            self.initPass(volumeNumber=volumeNumber)

                  
    def initPass(self, volumeNumber=0):
        """Initialize a sweep with the bar inside its first and last boundaries.

        Positions refer to the bar's center in its unrotated coordinate frame.
        The first and last bars lie fully inside the configured sweep width.
        """
        self.passDir = self.dir
        self.passStartTime = self.pgl.getSecs()
        self.volumeNumber = volumeNumber

        # Inset the center by half a bar width so the first and last positions
        # contain a full bar rather than placing it entirely outside the sweep.
        self.passStartX = -self.sweepWidth / 2 + self.width / 2
        self.passEndX = self.sweepWidth / 2 - self.width / 2
        self.passStartY = 0
        self.passEndY = 0

        # Initialize the checkerboard at the beginning of the sweep.
        self.barStimulus.x = self.passStartX
        self.barStimulus.y = self.passStartY

        # Distribute scanner-driven positions evenly between both endpoints.
        if self.nVolumesPerSweep is not None:
            if self.nVolumesPerSweep < 2: raise ValueError("Volume-based bar sweeps require at least two volumes.")
            self.stepSizePerVolume = (self.passEndX - self.passStartX) / (self.nVolumesPerSweep - 1)
            
################################################################
# videoTransform which specifies preferred orientation of movies
################################################################
class videoTransform:
    def __init__(self):
        # Init to identity transform
        self.a, self.b, self.c, self.d, self.tx, self.ty = 1, 0, 0, 1, 0, 0
    
    @property
    def matrix(self):
        """Returns 3x3 transformation matrix"""
        return np.array([
            [self.a,  self.c,  self.tx],
            [self.b,  self.d,  self.ty],
            [0,       0,       1      ]
        ], dtype=np.float32)
    
    def rotationAngle(self):
        """Extract rotation angle in degrees"""
        import math
        angle = math.atan2(self.b, self.a)
        degrees = math.degrees(angle)
        # Normalize to 0, 90, 180, 270
        return round(degrees / 90) * 90 % 360
    
    def print(self):
        """Print the transform"""
        print (f"VideoTransform(rotation={self.rotationAngle()}°)\n"
                f"  a={self.a:7.2f}  c={self.c:7.2f}  tx={self.tx:7.2f}\n"
                f"  b={self.b:7.2f}  d={self.d:7.2f}  ty={self.ty:7.2f}\n")
    
    def __repr__(self):
        """Compact representation"""
        return f"videoTransform(a={self.a}, b={self.b}, c={self.c}, d={self.d}, tx={self.tx}, ty={self.ty})"

################################################################
# Movie stimulus class
################################################################
class pglStimulusMovie(_pglStimulus):
    
    '''
    Base class for movie stimuli.
    '''
    # error codes
    movieError = {-1.0: "File not found",
                  -2.0: "No permission for file",
                  -3.0: "Invalid format",
                  -4.0: "Error reading vertices",
                  -5.0: "Error creating movie",
                  -6.0: "Error adding movie"}
    
    # default dimensions
    width = 0
    height = 0
    
    # arrays of timestamps to be filled in by drawFrames
    drawFrameTimes = []
    targetPresentationTimestamps = []
    movieTimes = []
    
    # whether dimensions have been read from movie
    hasDimensions = False
    
    def __init__(self, pgl, filename="", colorSpace=None, gamma=None, **positionParams):
        '''
        Initialize the movie stimulus with a movie instance.

        Args:
            pgl: reference to pgl
            filename: name of movie file
            colorSpace: color space of the movie's values (see pgl.movie), applied once the
                movie's information has loaded (in setDisplayPosition)
            gamma: "automatic" or a power to decode the values with (see pgl.movie)
            positionParams - you can set any parameter that setDisplayPosition takes
                (x, y, displayWidth, displayHeight, xAlign, yAlign).
                Be aware that this will block until dimensions are read from
                the movie file. See setDisplayPosition for more info.

        During command recording, associate the returned movie ID with its
        creation command and the filename exactly as supplied. The filename
        is an external reference; movie contents are not embedded or copied.
        '''
        super().__init__(pgl)
        self.pgl = pgl
        self.filename = filename
        self.movieNum = None

        # color space requested, and the one applied (pglColorSpace, None for raw)
        self.requestedColorSpace = colorSpace
        self.requestedGamma = gamma
        self.colorSpace = None
        self.colorTags = None
        self.colorSpaceApplied = False

        # Make sure that a screen is open.
        if self.pgl.isOpen() is False:
            pglMessages.warning("No screen is open")
            return

        # Send movie creation command and retain its recorded command index.
        if not self.pgl.s.writeCommand("mglMovieCreate"): return
        commandIndex = self.pgl.commandRecordIndex() if self.pgl.commandRecording else -1
        ackTime = self.pgl.s.readAck()
        self.pgl.s.write(filename)

        # Get the existing creation result.
        result = self.pgl.s.read(np.float64)
        if result is None:
            pglMessages.warning(f"Did not receive movie creation result for {filename}")
            return

        if result < 0:
            errorMessage = self.movieError.get(int(result), "Unrecognized Error")
            pglMessages.warning(f"Error creating movie {filename}: {errorMessage}")
            if int(result) == -2:
                pglMessages.warning(
                    "Permission errors can be caused by sandboxing of mglMetal.app. "
                    "Consider unsandboxing using:\n"
                    f"codesign --force --deep --sign - {pgl.metalAppName}",
                    wrapText=False,
                )
            self.commandResults = self.pgl.s.readCommandResults(ackTime)
            return

        # Initialize preferredTransform.
        self.preferredTransform = videoTransform()

        # If details are ready for the movie, read them.
        self.dimensionsReady = threading.Event()
        if result > 1.0:
            self.readDimensions()

        # Read the movie number.
        self.movieNum = self.pgl.s.read(np.uint32)

        # Preserve the returned identity as soon as it is available, before
        # reading the movie count or ordinary completion results. Filename is
        # retained exactly as supplied, without resolving, hashing, or embedding.
        if self.movieNum is not None and commandIndex != -1:
            self.pgl.commandRecordResource(
                commandIndex,
                "movie",
                self.movieNum,
                source="externalMovie",
                filename=self.filename,
            )

        nMovies = self.pgl.s.read(np.uint32)
        if self.pgl.verbose > 0:
            print(f"(pglStimulusMovie:init) Created movie {self.movieNum} ({nMovies} total movies)")

        # Get command results.
        self.commandResults = self.pgl.s.readCommandResults(ackTime)

        # Apply positionParams if given. This can block because
        # setDisplayPosition keeps calling status until dimensions are read.
        if positionParams:
            self.setDisplayPosition(**positionParams)
            
    def readDimensions(self):
        '''
        Read the dimensions of the movie
        '''
        #if self.movieNum is None:
        #    print(f"(pglStimulusMovie:readDimensions) ❌ Movie has been deleted")
        #    return False
        
        # read details of movie
        self.frameRate = self.pgl.s.read(np.float64)
        self.duration = self.pgl.s.read(np.float64)
        self.totalFrames = self.pgl.s.read(np.uint32)
        self.width = self.pgl.s.read(np.uint32)
        self.height = self.pgl.s.read(np.uint32)
        self.preferredTransform.a = self.pgl.s.read(np.float64)
        self.preferredTransform.b = self.pgl.s.read(np.float64)
        self.preferredTransform.c = self.pgl.s.read(np.float64)
        self.preferredTransform.d = self.pgl.s.read(np.float64)
        self.preferredTransform.tx = self.pgl.s.read(np.float64)
        self.preferredTransform.ty = self.pgl.s.read(np.float64)
        self.dimensionsReady.set() 

        return True
    def __del__(self):
        try:
            if getattr(self, "movieNum", None) is not None:
                movieNum = self.movieNum
                self.delete()
                pglMessages.message(f"Deleted movie {movieNum}")
        except Exception:
            # Never raise from a destructor, particularly during interpreter shutdown.
            pass
    def delete(self):
        '''
        delete the movie stimulus
        '''
        if self.movieNum is None:
            pglMessages.warning(f"Movie has been deleted",level=1)
            return False
        self.pgl.s.writeCommand("mglMovieDelete")
        ackTime = self.pgl.s.readAck()
        self.pgl.s.write(np.uint32(self.movieNum))
        success = self.pgl.s.read(np.float64)
        self.commandResults = self.pgl.s.readCommandResults(ackTime)
        self.movieNum = None
        return success

    def __repr__(self):
        return f"<pglStimulusMovie: {self.filename} {self.width}x{self.height}pix, duration={self.duration}s, {self.frameRate}fps, totalFrames={self.totalFrames}>"

    def setDisplayPosition(self, dimensionsReadMaxAttempts=100, dimensionsReadTimeout=1, **positionParams):
        '''
        Sets the display position. This function should be called before display (either through init, play or displayFrame
            or through a direct call). It needs to have information read from the movie file. Specifically the
            field preferredTransform which sets the rotation of the image. It also needs width/height
            for aspectRatio. It takes a small (2-3 ms, but possibly longer depending on file system) amount of time after the file is open
            for these parameters to be read by the AVPlayer. So, it is often good to call init
            on the movie, do something else, and then come back setDisplayPosition so that you
            don't block while waiting for these parameters to be available. This function
            will repeatedly call self.status() which checks status from mglMetal and reads
            the parameters if they are ready. If the dimensions have already been read, it will
            not block and call status again, but will set the parameters directly
        
        args:
        -  dimensionsReadMaxAttempts: number of attempts to get dimensions before giving up (default=10)
        -  dimensionsReadTimeout: time to wait in ms between attempts to get dimensions (default=1ms)
        -  x: x location for movie (default = 0)
        -  y: y location for movie (default = 0)
        -  displayWidth: width for movie (default = 0) If height is set, and width is 0 
            then width will default to correct value to maintain aspect ratio if the movie
            information has been loaded. Otherwise will default to screenWidth
        -  displayHeight: height for movie (default = 0) Behaves the same as displayWidth
        -  xAlign: xAlginment (-1 left, 0 center, 1 right: default = 0)
        -  yAlign: xAlginment (-1 top, 0 center, 1 bottom: default = 0)
        '''
        if self.movieNum is None:
            print(f"(pglStimulusMovie:setDisplayPosition) ❌ Movie has been deleted")
            return False
        
        # check that dimension parameters have been read from mglMetal
        if not self.dimensionsReady.is_set():
            startTime = self.pgl.getSecs()
            # if not, attempt to read them by calling status
            for attempt in range(dimensionsReadMaxAttempts):
                # Try to update dimensions
                self.status()  
                # wait
                if self.dimensionsReady.wait(timeout=dimensionsReadTimeout / 1000):
                    # Got dimensions
                    break
            else:
                print(f"(pglStimulusMovie:setDisplayPosition) ❌ Failed to read dimensions after {dimensionsReadMaxAttempts} attempts")
                return False
            print(f"(pglStimulusMovie:setDisplayPosition) Time taken to read dimensions: {1000*(self.pgl.getSecs() - startTime):.3f} ms")

        # the movie's information has loaded, so its color space can be set
        if not self.colorSpaceApplied: self.setColorSpace(self.requestedColorSpace, self.requestedGamma)
           
        # handle default
        defaultPositionParams = {
            'x': 0,
            'y': 0,
            'displayWidth': 0,
            'displayHeight': 0,
            'xAlign': 0,
            'yAlign': 0
        }
        
        # merge defaults with passed in values
        defaultPositionParams.update(positionParams)
        self.positionParams = defaultPositionParams
        
        # get rotation. This will default to 0 degrees if not 
        # recovered by mglMetal from avplayer
        rotation = self.preferredTransform.rotationAngle()
        #pglMessages.message(f"Rotation: {rotation} degrees")
        
        # Calculate aspect ratio if video dimensions are known
        if self.width == 0 or self.height == 0:
            aspectRatio = None
        else:
            aspectRatio = self.width / self.height
        screenAspect = self.pgl.screenWidth.deg / self.pgl.screenHeight.deg

        # Handle width and height defaults
        displayWidth = self.positionParams['displayWidth']
        displayHeight = self.positionParams['displayHeight']
        if rotation in (90, 270):
            # swap desired displayWidth and displayHeight
            displayWidth, displayHeight = displayHeight, displayWidth
            
            # Swap dimensions for 90/270 degree rotations
            if displayWidth == 0 and displayHeight == 0:
                # If no aspectRatio then just set to full screen
                if aspectRatio is None:
                    displayWidth = self.pgl.screenHeight.deg
                    displayHeight = self.pgl.screenWidth.deg
                else:
                    if aspectRatio < screenAspect:
                        # Video is wider than screen - fit to width
                        displayWidth = self.pgl.screenHeight.deg
                        displayHeight = displayWidth * aspectRatio
                    else:
                        # Video is taller than screen - fit to height
                        displayHeight = self.pgl.screenWidth.deg
                        displayWidth = displayHeight / aspectRatio 
            elif displayWidth == 0:
                if aspectRatio is None:
                    displayWidth = self.pgl.screenHeight.deg
                else:
                    displayWidth = (1 / aspectRatio) * displayHeight
            elif displayHeight == 0:
                if aspectRatio is None:
                    displayHeight = self.pgl.screenWidth.deg
                else:
                    displayHeight = aspectRatio * displayWidth
        else:
            # Normal dimensions for 0/180 degree rotations
            if displayWidth == 0 and displayHeight == 0:
                # If no aspectRatio then just set to full screen
                if aspectRatio is None:
                    displayWidth = self.pgl.screenWidth.deg
                    displayHeight = self.pgl.screenHeight.deg
                else:
                    if aspectRatio > screenAspect:
                        # Video is wider than screen - fit to width
                        displayWidth = self.pgl.screenWidth.deg
                        displayHeight = displayWidth / aspectRatio
                    else:
                        # Video is taller than screen - fit to height
                        displayHeight = self.pgl.screenHeight.deg
                        displayWidth = displayHeight * aspectRatio 
            elif displayWidth == 0:
                if aspectRatio is None:
                    displayWidth = self.pgl.screenWidth.deg
                else:
                    displayWidth = aspectRatio * displayHeight
            elif displayHeight == 0:
                if aspectRatio is None:
                    displayHeight = self.pgl.screenHeight.deg
                else:
                    displayHeight = (1 / aspectRatio) * displayWidth      
        
        # allow for 0, 90, 180 or 270 rotation
        if rotation == 0:
            # tex coords for 0 degrees
            texCoords = [
                (1, 0), (0, 0), (0, 1),  # First triangle
                (1, 0), (0, 1), (1, 1)   # Second triangle
            ]
        elif rotation == 270:
            # swap displayWidth and displayHeight
            displayWidth, displayHeight = displayHeight, displayWidth
            # tex coords for 270 degree rotation
            texCoords = [
                (1, 1), (1, 0), (0, 0),
                (1, 1), (0, 0), (0, 1)
            ]
        elif rotation == 180:
            # tex coords for 180 degree rotation
            texCoords = [
                (0, 1), (1, 1), (1, 0),
                (0, 1), (1, 0), (0, 0)
            ]
        elif rotation == 90:
            # swap displayWidth and displayHeight
            displayWidth, displayHeight = displayHeight, displayWidth
            # tex coords for 90 degree rotation
            texCoords = [
                (0, 0), (0, 1), (1, 1),
                (0, 0), (1, 1), (1, 0)
            ]
        else:
            print(f"(pglMovie:setDisplayPosition) Warning: Invalid rotation {rotation}, using 0 degrees")
            texCoords = [
                (1, 0), (0, 0), (0, 1),
                (1, 0), (0, 1), (1, 1)
            ]

        # vertex coordinates in device coordinates
        displayLeft = self.positionParams['x'] - (self.positionParams['xAlign'] + 1) / 2 * displayWidth
        displayRight = displayLeft + displayWidth
        displayTop = self.positionParams['y'] + (self.positionParams['yAlign'] + 1) / 2 * displayHeight
        displayBottom = displayTop - displayHeight

        # no z coordinate
        z = 0

        # create the two triangles which map the texture (ie image)
        # to vertices in device coordinates
        vertices = np.array([
            [displayRight, displayTop, z, texCoords[0][0], texCoords[0][1]],
            [displayLeft, displayTop, z, texCoords[1][0], texCoords[1][1]],
            [displayLeft, displayBottom, z, texCoords[2][0], texCoords[2][1]],

            [displayRight, displayTop, z, texCoords[3][0], texCoords[3][1]],
            [displayLeft, displayBottom, z, texCoords[4][0], texCoords[4][1]],
            [displayRight, displayBottom, z, texCoords[5][0], texCoords[5][1]]
        ], dtype=np.float32)
        nVertices = np.float32(vertices.shape[0])

        # write command for display position
        self.pgl.s.writeCommand("mglMovieSetDisplayPosition")
        ackTime = self.pgl.s.readAck()
        self.pgl.s.write(np.uint32(self.movieNum))
        
        # write the vertices
        self.pgl.s.write(np.uint32(nVertices))
        self.pgl.s.write(vertices)
        
        # get command results
        self.commandResults = self.pgl.s.readCommandResults(ackTime)

    def play(self, **positionParams):
        '''
        Play the movie and retain its renderer-reported timing.

        Args:
            Position parameters accepted by setDisplayPosition(), including
            x, y, displayWidth, displayHeight, xAlign, and yAlign.

        Playback timing is retained on PGL independently of command and flush
        recording. The latest timing arrays also remain available on this movie.
        '''
        if self.movieNum is None:
            pglMessages.warning("Cannot play movie: movie has been deleted.")
            return False

        # Apply requested position parameters or wait for movie dimensions.
        if positionParams or not self.dimensionsReady.is_set():
            if self.setDisplayPosition(**positionParams) is False: return False

        # Snapshot metadata before starting playback. Source identity currently
        # uses the supplied filename; a stable database asset ID/hash comes later.
        def scalar(value):
            return value.item() if isinstance(value, (np.ndarray, np.generic)) and np.size(value) == 1 else value

        transform = getattr(self, "preferredTransform", None)
        metadata = {
            "filename": self.filename,
            "originalMovieID": int(self.movieNum),
            "widthPixels": scalar(getattr(self, "width", None)),
            "heightPixels": scalar(getattr(self, "height", None)),
            "duration": scalar(getattr(self, "duration", None)),
            "sourceFrameRate": scalar(getattr(self, "frameRate", None)),
            "totalFrames": scalar(getattr(self, "totalFrames", None)),
            "positionParameters": dict(getattr(self, "positionParams", {})),
            "preferredTransform": None if transform is None else {
                name: scalar(getattr(transform, name))
                for name in ("a", "b", "c", "d", "tx", "ty")
            },
            "hostTimestampUnits": "seconds",
            "hostClockBasis": "assumedSameAsGetSecs",
            "movieTimeUnits": "seconds",
            "movieTimeBasis": "sourceMovie",
            # how the movie's values were interpreted (recordColor)
            **self.recordColor(),
        }

        # Send the existing playback command.
        if not self.pgl.s.writeCommand("mglMoviePlay"): return False

        # Associate playback with its command when command capture is active.
        metadata["commandIndex"] = self.pgl.commandRecordIndex() if self.pgl.commandRecording else -1

        ackTime = self.pgl.s.readAck()
        self.pgl.s.write(np.uint32(self.movieNum))

        # Read renderer presentation times.
        self.presentedTimes = self.pgl.s.readArray(np.float64)

        # Read corresponding times within the source movie.
        self.movieTimes = self.pgl.s.readArray(np.float64)

        # Read the OS's predicted presentation times.
        self.targetPresentationTimestamps = self.pgl.s.readArray(np.float64)

        # Read times when the frame-drawing code ran, distinct from presentation.
        self.drawFrameTimes = self.pgl.s.readArray(np.float64)

        # Read ordinary command completion results.
        self.commandResults = self.pgl.s.readCommandResults(ackTime)

        # Retain before statistics/reporting so an analysis error cannot discard
        # the timing arrays already received from the renderer.
        self.pgl.movieRecordPlayback(
            metadata,
            self.presentedTimes,
            self.movieTimes,
            self.targetPresentationTimestamps,
            self.drawFrameTimes,
            self.commandResults,
        )

        # Preserve missing/inconsistent arrays in the record, but do not pass
        # them into statistics code that expects matching complete arrays.
        timingArrays = (
            self.presentedTimes,
            self.movieTimes,
            self.targetPresentationTimestamps,
            self.drawFrameTimes,
        )
        if any(values is None for values in timingArrays):
            pglMessages.warning("Movie playback returned incomplete timing arrays; available data was retained.")
            return False

        if len({len(values) for values in timingArrays}) != 1:
            pglMessages.warning("Movie playback returned timing arrays with different lengths; available data was retained.")
            return False

        # Print summary if verbose.
        if self.pgl.verbose > 1:
            print(f"(pglStimulusMovie:play) Movie played {len(self.presentedTimes)} timing entries")

        # The existing statistics method requires nonempty arrays.
        if self.pgl.verbose > 0 and len(self.presentedTimes) > 0:
            self.displayFrameStatistics()

    # display frame statistics    
    def displayFrameStatistics(self):
        
        # offset all time values to the first non-zero presentation timestamp
        offsetValue = next((v for v in self.targetPresentationTimestamps if v != 0), 0)
        drawFrameTimes = 1000*(self.drawFrameTimes - offsetValue)
        targetPresentationTimestamps = 1000*(self.targetPresentationTimestamps - offsetValue)
        presentedTimes = np.where((self.presentedTimes == -1) | (self.presentedTimes == 0), -1, 1000 * (self.presentedTimes - offsetValue))
        
        # convert movie time to ms
        movieTimes = np.where((self.movieTimes == -1), -1, 1000 * self.movieTimes)
        
        # compute how long each frame was presented for, i.e. the difference
        # between consecutive presentedTimes, but put -1 if either value is -1
        frameLen = np.array([
            presentedTimes[i] - presentedTimes[i-1] if presentedTimes[i] != -1 and presentedTimes[i-1] != -1 else -1
            for i in range(1, len(presentedTimes))
        ])
        
        # compute the discrepancy for all frames in frameTimes
        # that have a value with presentedTimes. We
        # will use this to determine how closely the presented times
        # match the frame times
        lastValidMovieTime = None
        lastPresentedTime = None
        delay = []
        for i in range(len(movieTimes)):
            if movieTimes[i] != -1:
                lastValidMovieTime = movieTimes[i]
            # Use last valid frame if current is -1
            movieTime = lastValidMovieTime if lastValidMovieTime is not None else 0
            # if presentedTiems is -1 it is a dropped frame
            if presentedTimes[i] == -1 or presentedTimes[i] == 0:
                # this means a frame was dropped, so the last presented frame
                # is still displaying, so compute the delay relative to that frame
                if lastPresentedTime != None:
                    delay.append(lastPresentedTime - movieTime)
                else:
                    # if there is no lastPresentedTime, then nan
                    delay.append(np.nan)
            else:
                # compute difference betwen the presentedTime and the frameTime
                delay.append(presentedTimes[i] - movieTime)
                # keep this presented time, in case there is a dropped frame
                lastPresentedTime = presentedTimes[i]


        # Determine the maximum width dynamically to represent the numbers
        maxWidth = max(len(f"{v:.1f}") for v in drawFrameTimes) + 1  # +1 for spacing

        # ok, print out timeline. 
        # frame num: Is the frame number from start of movie play (starting at 0)
        # drawFrame: Is the time at which drawFrame is called
        # target: Is the targetPresentationTimestamp which is the predicted time of frame display
        # presented: is the time that the frame was actually presented
        # frameLen: Is how long the frame was shown for
        # Movie time: is the time in the movie that is being displayed
        # Delay: is the difference in time between movie time and presented time (negative
        # values mean that the frame was displayed before the movie time)
        print("frame num: " + " ".join(f"{v:{maxWidth}.0f}" for v in np.arange(len(presentedTimes))))            
        print("drawFrame: " + " ".join(f"{v:{maxWidth}.1f}" for v in drawFrameTimes))            
        print("target:    " + " ".join(f"{v:{maxWidth}.1f}" for v in targetPresentationTimestamps))            
        print("presented: " + " ".join(
            f"{v:{maxWidth}.1f}" if v != -1 else f"{'-':>{maxWidth}}"
            for v in presentedTimes
        ))    
        print("frameLen:  " + " ".join(
            f"{v:{maxWidth}.1f}" if v != -1 else f"{'-':>{maxWidth}}"
            for v in frameLen
        ))    
        print("Movie time:" + " ".join(
            f"{v:{maxWidth}.1f}" if v != -1 else f"{'-':>{maxWidth}}"
            for v in movieTimes
        ))    
        print("Delay:     " + " ".join(
            f"{v:{maxWidth}.1f}" if v != -1 else f"{'-':>{maxWidth}}"
            for v in delay
        ))  
        print(f"Delay: {np.nanmean(delay):.1f} ± {np.nanstd(delay):.1f} ms")        
  
        # report dropped frames (i.e when presentedTimes = -1)
        droppedFrameIndexes = [i for i, t in enumerate(presentedTimes) if t == -1]
        print(f"{len(droppedFrameIndexes)} dropped frames:" + " ".join(str(i) for i in droppedFrameIndexes))

        # Compute differences between consecutive elements
        presentedTimesNoZeros = [t for t in presentedTimes if t != -1]
        frameLens = np.diff(presentedTimesNoZeros)  # diffs[i] = times[i+1] - times[i]

        # now we will compute how many frames are in what frameRate, 
        # we will test against the expected frameTime (e.g. 1/120) with
        # this tolerance in %
        tolerance = 0.05

        # Expected frame durations, based on multiples of the refresh rate
        multiples = np.array([1, 1.5, 2, 2.5, 3, 3.5, 4])
        refreshRate = self.pgl.getFrameRate()
        expectedFrameDuration = 1000 * multiples / refreshRate  # milliseconds per frame
        labels = [f"{int(refreshRate / m)}Hz" for m in multiples]

        # Prepare classification dict
        classified = {label: [] for label in labels}
        unclassified = []

        for idx, t in enumerate(frameLens):
            matched = False
            for label, expected in zip(labels, expectedFrameDuration):
                # check length against expected duration with tolerance
                if abs(t - expected) / expected <= tolerance:                    
                    classified[label].append(idx)
                    matched = True
                    break
            if not matched:
                unclassified.append((idx, t))

        totalFrames = len(frameLens)

        # Print report of how many frames were classified into each category
        for label in labels:
            indices = classified[label]
            count = len(indices)
            if count > 0:
                percent = count / totalFrames * 100
                print(f"{count} frames ({percent:.1f}%) at {label}: {' '.join(str(i) for i in indices)}")

        # Print unclassified
        if unclassified:
            count = len(unclassified)
            percent = count / totalFrames * 100
            unclassifiedString = " ".join(f"{i} ({t*1000:.2f}ms)" for i, t in unclassified)
            print(f"{count} frames ({percent:.1f}%) unclassified: {unclassifiedString}")
        
    def drawFrame(self, **positionParams):
        '''
        Draw the current movie frame; a subsequent pgl.flush() presents it.

        Returned frame information is retained on PGL independently of the
        arrays returned by play(). The next flush associates pending draws
        with its presentation attempt.

        Args:
            Position parameters accepted by setDisplayPosition().
        '''
        if self.movieNum is None:
            pglMessages.warning("Cannot draw movie frame: movie has been deleted.")
            return False

        # Apply requested position parameters or wait for dimensions.
        if positionParams or not self.dimensionsReady.is_set():
            if self.setDisplayPosition(**positionParams) is False: return False

        if not self.pgl.s.writeCommand("mglMovieDrawFrame"): return False
        ackTime = self.pgl.s.readAck()
        self.pgl.s.write(np.uint32(self.movieNum))

        # Read the existing movie-specific results. A source time of -1 means
        # no new source frame; retain it rather than forward-filling here.
        drawFrameTime = self.pgl.s.read(np.float64)
        targetPresentationTimestamp = self.pgl.s.read(np.float64)
        movieTime = self.pgl.s.read(np.float64)

        # Retain received frame information before reading normal completion
        # results, so a later interruption does not discard these values.
        self.pgl.movieRecordDraw(self, drawFrameTime, targetPresentationTimestamp, movieTime)

        self.commandResults = self.pgl.s.readCommandResults(ackTime)

        if any(value is None for value in (drawFrameTime, targetPresentationTimestamp, movieTime)):
            pglMessages.warning("Movie draw returned incomplete timing; available data was retained.")
            return False

    def status(self):
        '''
        get the status of the Movie.
        
        '''
        if self.movieNum is None:
            print(f"(pglStimulusMovie:setDisplayPosition) ❌ Movie has been deleted")
            return False

        self.pgl.s.writeCommand("mglMovieStatus")
        ackTime = self.pgl.s.readAck()
        self.pgl.s.write(np.uint32(self.movieNum))

        status = self.pgl.s.read(np.float64)
        if self.pgl.verbose>1: print(f"(pglStimulusMovie:status) Movie status: {status}")
        
        if status>0:
            # read details of movie
            self.readDimensions()

        self.commandResults = self.pgl.s.readCommandResults(ackTime)
        if self.pgl.verbose>1: print(self.pgl.commandResults)

    # ================================================================
    def getColorTags(self):
        '''
        Color tags of the movie's video track, once its information has loaded: a dict with
        colorPrimaries (e.g. "ITU_R_709_2", "P3_D65"), transferFunction (e.g. "ITU_R_709_2",
        "SMPTE_ST_2084_PQ", "UseGamma"), yCbCrMatrix and gammaLevel (empty or 0 if untagged).
        None if the information has not loaded or mglMetal can't report it.
        '''
        if self.movieNum is None or self.pgl.s.getCommandValue("mglMovieGetColorInfo") is None: return None
        self.pgl.s.writeCommand("mglMovieGetColorInfo")
        ackTime = self.pgl.s.readAck()
        self.pgl.s.write(np.uint32(self.movieNum))
        status = self.pgl.s.read(np.float64)
        tags = None
        if status is not None and status > 0:
            tags = {"colorPrimaries": self.pgl.s.readString(), "transferFunction": self.pgl.s.readString(), "yCbCrMatrix": self.pgl.s.readString(), "gammaLevel": float(self.pgl.s.read(np.float64))}
        self.commandResults = self.pgl.s.readCommandResults(ackTime)
        return tags

    # ================================================================
    def resolveColorSpace(self, colorSpace=None, gamma=None, tags=None):
        '''
        The color space (pglColorSpace) of the movie's frame values, or None for raw.
        mglMetal receives frames from AVFoundation already converted to Rec.709
        primaries, so "automatic" uses Rec.709 primaries with the tone curve the movie
        is tagged with: BT.1886 (2.4) for Rec.709 or untagged movies, the sRGB curve,
        a tagged gamma, or linear. HDR movies (PQ, HLG) are not supported.

        Args:
            colorSpace: "automatic", "raw", a preset or a pglColorSpace; defaults to the
                imageColorProfile setting
            gamma: "automatic" or a power; defaults to the imageGamma setting
            tags (dict, optional): color tags from getColorTags
        '''
        from .pglCalibration import pglColorSpace
        if colorSpace is None: colorSpace = self.pgl.imageColorProfile
        if isinstance(colorSpace, str) and colorSpace == "automatic":
            transfer = (tags or {}).get("transferFunction", "")
            resolved = pglColorSpace("rec709")
            if transfer in ("IEC_sRGB", "sRGB"):
                resolved = pglColorSpace("rec709", curve=pglColorSpace.srgbCurve, description="Rec.709 primaries, sRGB curve")
            elif transfer == "UseGamma" and (tags or {}).get("gammaLevel", 0) > 0:
                resolved = pglColorSpace("rec709", curve=pglColorSpace.gammaCurve(tags["gammaLevel"]), description=f"Rec.709 primaries, gamma {tags['gammaLevel']:g}")
            elif transfer == "Linear":
                resolved = pglColorSpace("rec709", curve=pglColorSpace.gammaCurve(1.0), description="Rec.709 primaries, linear")
            elif transfer in ("SMPTE_ST_2084_PQ", "ITU_R_2100_HLG"):
                pglMessages.warning(f"Movie {self.filename} is HDR ({transfer}), which pgl can't convert accurately; showing it as Rec.709.", level=1)
            elif transfer not in ("", "ITU_R_709_2", "ITU_R_2020", "SMPTE_240M_1995"):
                pglMessages.warning(f"Movie {self.filename} has an unknown transfer function {transfer}; showing it as Rec.709.", level=1)
        else:
            resolved = pglColorSpace.resolve(colorSpace)
        if resolved is None: return None
        return resolved.withGamma(self.pgl.imageGamma if gamma is None else gamma)

    # ================================================================
    def recordColor(self):
        '''
        How the movie's values were interpreted, for its recording (JSON): colorSpace (the
        pglColorSpace applied: its name and description; None for raw), colorTags (what the
        movie file is tagged with, getColorTags), the color space and gamma asked for, and
        the color management in use.
        '''
        def plain(value):
            if value is None or isinstance(value, (bool, int, float, str)): return value
            return str(getattr(value, "name", value))
        colorSpace = self.colorSpace
        return {
            "colorSpace": None if colorSpace is None else {"name": str(colorSpace.name), "description": str(colorSpace.description)},
            "colorTags": dict(self.colorTags) if self.colorTags else None,
            "requestedColorSpace": plain(self.requestedColorSpace),
            "requestedGamma": plain(self.requestedGamma),
            "colorManagement": plain(getattr(self.pgl, "colorManagement", None)),
        }

    # ================================================================
    def setColorSpace(self, colorSpace=None, gamma=None):
        '''
        Set the color space of the movie's values, so that with colorManagement "pgl"
        mglMetal converts the movie to the display (see resolveColorSpace). Called by
        setDisplayPosition once the movie's information has loaded.

        Args:
            colorSpace: "automatic", "raw", a preset or a pglColorSpace; defaults to the
                imageColorProfile setting
            gamma: "automatic" or a power; defaults to the imageGamma setting

        Returns:
            bool: True if it was set
        '''
        if self.movieNum is None: return False
        self.colorTags = self.getColorTags()
        self.colorSpace = self.resolveColorSpace(colorSpace, gamma, self.colorTags)
        self.colorSpaceApplied = True
        # with macOS color management, macOS converts every frame (as sRGB) instead
        if self.pgl.colorManagement != "pgl": return True
        return self.pgl.setSourceColorSpace("movie", self.movieNum, self.colorSpace)

    def print(self):
        '''
        Print information about the stimulus.
        '''
        print(self.__repr__())
        self.preferredTransform.print()
