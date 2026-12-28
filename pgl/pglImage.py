################################################################
#   filename: pglImage.py
#    purpose: Module for displaying images
#         by: JLG
#       date: July 22, 2025
################################################################

#############
# Import modules
#############
import numpy as np
from types import SimpleNamespace
from .pglMessages import pglMessages
from .pglStorage import pglStorage
from .pglSettings import pglTraitSettings
from PIL import Image, UnidentifiedImageError
from traitlets import HasTraits, Float, Int, List, Tuple, TraitError, Unicode, Dict, default, link, Bool, TraitType, Instance
from fsspec import AbstractFileSystem
import posixpath
import os
import matplotlib.pyplot as plt
import pandas as pd
import imageio.v2 as imageio
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from contextlib import contextmanager
import h5py
from numbers import Integral
from datetime import datetime, timezone
from traitlets import Bool
import hashlib
import io
import json
import os
import posixpath
import tempfile
import uuid
from pathlib import Path

import numpy as np
from traitlets import Dict

#############
# Image class
#############
class pglImage:
    '''
    Class for displaying images.

    '''
    # Defaults for the color space of images and movies loaded from files (PIL images
    # and movie files), set by experiments from the imageColorProfile and imageGamma
    # settings: "automatic", "sRGB" or "raw", and "automatic", "1.0", "2.2" or "2.4"
    imageColorProfile = "automatic"
    imageGamma = "automatic"

    # ================================================================
    def imageColorSpace(self, imageData=None, colorSpace=None, gamma=None):
        '''
        The color space (pglColorSpace) that an image's values are encoded in, or None
        for values to draw unchanged (raw). PIL images (as loaded from files) default to
        the imageColorProfile setting, where "automatic" reads the profile embedded in
        the image (sRGB if it has none); numpy arrays default to raw.

        Args:
            imageData: a PIL image or array
            colorSpace (str or pglColorSpace, optional): "automatic", "raw", a preset
                such as "sRGB" or "displayP3", or a pglColorSpace; overrides the default
            gamma (str or float, optional): "automatic", or a power to decode values
                with (such as 2.2); defaults to the imageGamma setting

        Returns:
            pglColorSpace or None
        '''
        from .pglCalibration import pglColorSpace
        isFileImage = isinstance(imageData, Image.Image)
        if colorSpace is None: colorSpace = self.imageColorProfile if isFileImage else "raw"
        if isinstance(colorSpace, str) and colorSpace == "automatic":
            resolved = pglColorSpace.fromImage(imageData) if isFileImage else pglColorSpace("sRGB")
        else:
            resolved = pglColorSpace.resolve(colorSpace)
        if resolved is None: return None
        return resolved.withGamma(self.imageGamma if gamma is None else gamma)

    # ================================================================
    def setSourceColorSpace(self, target, number, colorSpace):
        '''
        Tell mglMetal the color space of a texture's or movie's values, so that it converts
        them to the display (with colorManagement "pgl" and a display conversion set, see
        setSourceColorConversion). None draws the values unchanged.

        Args:
            target (str): "texture" or "movie"
            number (int): texture or movie number
            colorSpace (pglColorSpace or None)

        Returns:
            bool: True if it was set
        '''
        if self.s is None or self.isOpen() is False: return False
        if self.s.getCommandValue("mglSetSourceColorSpace") is None:
            pglMessages.warning(f"This version of mglMetal can't convert images and movies. Update {self.metalAppName} (and metal/mglCommandTypes.h).", level=1)
            return False
        enabled = colorSpace is not None
        toXYZ = np.asarray(colorSpace.toXYZ if enabled else np.eye(3), dtype=np.float32)
        curve = np.asarray(colorSpace.curve if enabled else (1, 1, 0, 0, 0, 0, 0), dtype=np.float32)
        self.s.writeCommand("mglSetSourceColorSpace")
        self.s.write(np.uint32({"texture": 0, "movie": 1}[target]))
        self.s.write(np.uint32(number))
        self.s.write(np.uint32(enabled))
        self.s.write(np.ascontiguousarray(toXYZ).flatten())
        self.s.write(curve)
        results = self.s.readCommandResults()
        return results is not None and bool(np.all(results.get("success", 0)))

    # ================================================================
    def imageCreate(self, imageData, colorSpace=None, gamma=None):
        '''
        Creates a new image from the provided image data.

        Args:
            imageData: The image data to create the image from. Can be HxW
                grayscale, HxWx3 RGB, or HxWx4 RGBA data, or a PIL image (as
                loaded from a file, keeping its color profile).
            colorSpace (str or pglColorSpace, optional): color space the values are
                encoded in, used with colorManagement "pgl" to convert the image to
                the display on the GPU: "automatic" (the image's embedded profile,
                sRGB if none), "raw" (draw values unchanged), a preset such as "sRGB",
                or a pglColorSpace. Defaults to the imageColorProfile setting for PIL
                images and to "raw" for arrays (see imageColorSpace).
            gamma (str or float, optional): "automatic" or a power to decode the
                values with; defaults to the imageGamma setting.

        Returns:
            An instance of pglImageInstance or None if the image could not
            be created. Use imageDisplay() or the instance's display()
            method to display it repeatedly without uploading it again.

        During command recording, the outgoing command already retains
        the uploaded pixels. Record the returned texture ID separately
        so later reconstruction can map resource identities without
        duplicating pixel data.

        Example:
            pgl.open()
            imageData = np.random.rand(480, 640, 3)
            imageInstance = pgl.imageCreate(imageData)
            if imageInstance is not None:
                pgl.imageDisplay(imageInstance)
        '''
        # Color space of the values (None for raw), read before converting to an array.
        imageColorSpace = self.imageColorSpace(imageData, colorSpace, gamma)

        # Check dimensions and convert to supported RGBA image data.
        tf, imageData = self.imageValidate(imageData)
        if not tf: return None

        # Get image width and height.
        imageWidth = imageData.shape[1]
        imageHeight = imageData.shape[0]

        # Flatten and convert to float32.
        imageData = imageData.astype(np.float32).flatten()

        # Send the createTexture command and capture its recorded index.
        if not self.s.writeCommand("mglCreateTexture"): return None
        commandIndex = self.commandRecordIndex() if self.commandRecording else -1
        ackTime = self.s.readAck()

        # Send the image width, height and data. Command capture retains
        # the packed bytes through the existing socket write hooks.
        self.s.write(np.uint32(imageWidth))
        self.s.write(np.uint32(imageHeight))
        if self.verbose > 1:
            print(f"(pglImage:imageCreate) Creating image {imageWidth}x{imageHeight}")
        self.s.write(imageData)

        # Read the existing texture-specific result.
        result = self.s.read(np.float64)
        if result is None:
            pglMessages.warning("Did not receive image creation result.")
            return None
        if result < 0:
            print("(pglImage:imageCreate) Error creating image")
            return None

        # Preserve the returned identity before reading the texture count
        # or ordinary completion results. This records receipt of an ID,
        # not proof that command completion succeeded.
        imageNum = self.s.read(np.uint32)
        if imageNum is not None and commandIndex != -1:
            self.commandRecordResource(
                commandIndex,
                "texture",
                imageNum,
                source="uploadedPixels",
                widthPixels=int(imageWidth),
                heightPixels=int(imageHeight),
            )

        nImages = self.s.read(np.uint32)
        if self.verbose > 1:
            print(f"(pglImage:imageCreate) Created image {imageNum} ({nImages} total images)")
        self.s.readCommandResults(ackTime)

        # Do not construct an image reference without a returned texture ID.
        if imageNum is None:
            pglMessages.warning("Did not receive image texture ID.")
            return None

        # With pgl color management, have mglMetal convert the image to the display.
        # With macOS color management, macOS converts every frame (as sRGB) instead.
        if imageColorSpace is not None and self.colorManagement == "pgl":
            self.setSourceColorSpace("texture", imageNum, imageColorSpace)

        # Create an instance of pglImageInstance.
        imageInstance = pglImageInstance(imageNum, imageWidth, imageHeight, self)
        imageInstance.colorSpace = imageColorSpace
        return imageInstance
    
    def imageDisplay(self, imageInstance, x=None, y=None, width=None, height=None, xAlign=0, yAlign=0, rotation=0):
        '''
        Displays an image. If you want to display an image multiple times and want
        to avoid the overhead of creating the image each time, you can use the
        pglImageInstance returned by imageCreate.

        Args:
            imageInstance: Either what is returned by imageCreate or a numpy matrix
            x,y: The location to display the image. Defaults to 0,0
            width,height: The size to display the image. If only one is set, then the
                other one will be set to maintain the aspect ratio. If neither are set, then
                will display at full resolution given the pixel dimensions or if the image
                is bigger then the window to fit within the window         
            xAlign: Horizontal alignment of the image relative to x. -1=left, 0=center, 1=right
            yAlign: Vertical alignment of the image relative to y. -1=top, 0=center, 1=bottom
            rotation: Angle in degrees to rotate the image counterclockwise around x,y (default 0)

        Returns:
            None

        Example:
            pgl.open()
            imageData = np.random.rand(480, 640, 3)
            imageInstance = pgl.imageCreate(imageData)
            if imageInstance is not None:
                pgl.imageDisplay(imageInstance, x=100, y=100, width=200, height=200)

        '''
        if self.isOpen() == False:
            print("(pgl:pglStimulus:display) pgl is not open. Cannot display image.")
            return None
        
        # check for image passed in
        if not isinstance(imageInstance, pglImageInstance):
            imageInstance = self.imageCreate(imageInstance)
            if imageInstance is None: return None

        if width is None:
            if height is None:
                widthRatio = imageInstance.width.pix / self.screenWidth.pix
                heightRatio = imageInstance.height.pix / self.screenHeight.pix
                maxRatio = max(widthRatio, heightRatio)
                if maxRatio > 1:
                    # scale down to fit within window
                    width = imageInstance.width.pix * self.xPix2Deg / maxRatio
                    height = imageInstance.height.pix * self.yPix2Deg / maxRatio
                else:
                    # default size is image size
                    width = imageInstance.width.pix * self.xPix2Deg
                    height = imageInstance.height.pix * self.yPix2Deg
            else:
                # make width proportional to height
                width = height * (imageInstance.width.pix / imageInstance.height.pix)
        if height is None:
            # default location is center of screen
            height = width * (imageInstance.height.pix / imageInstance.width.pix)
        if x is None: x = 0
        if y is None: y = 0

        # vertex coordinates in device coordinates
        imageInstance.displayLeft = x - (xAlign + 1) / 2 * width
        imageInstance.displayRight = imageInstance.displayLeft + width
        imageInstance.displayTop = y + (yAlign + 1) / 2 * height
        imageInstance.displayBottom = imageInstance.displayTop - height
        imageInstance.displayWidth = width
        imageInstance.displayHeight = height

        # keep this coordinates for reference
        imageInstance.displayed = True
        imageInstance.displayTime = self.getDateAndTime()

        if self.verbose>1:
            print(f"(pglImage:imageDisplay) Displaying image {imageInstance.imageNum} at {displayLocation} with size {displaySize}.")
        # no z coordinate
        z = 0

        # texture coordinates which map to vertex coordinates
        texRight = 1
        texLeft = 0
        texTop = 0
        texBottom = 1
        
        # create the two triangles which map the texture (ie image)
        # to vertices in device coordinates
        vertices = np.array([
            [imageInstance.displayRight, imageInstance.displayTop, z, texRight, texTop],
            [imageInstance.displayLeft, imageInstance.displayTop, z, texLeft, texTop],
            [imageInstance.displayLeft, imageInstance.displayBottom, z, texLeft, texBottom],

            [imageInstance.displayRight, imageInstance.displayTop, z, texRight, texTop],
            [imageInstance.displayLeft, imageInstance.displayBottom, z, texLeft, texBottom],
            [imageInstance.displayRight, imageInstance.displayBottom, z, texRight, texBottom]
        ], dtype=np.float32) 

        # rotate the corners counterclockwise around x,y
        if rotation != 0:
            c, s = np.cos(np.deg2rad(rotation)), np.sin(np.deg2rad(rotation))
            dx, dy = vertices[:, 0] - x, vertices[:, 1] - y
            vertices[:, 0], vertices[:, 1] = x + c * dx - s * dy, y + s * dx + c * dy
        nVertices = np.float32(vertices.shape[0])

        self.s.writeCommand("mglBltTexture")
        ackTime = self.s.readAck()
        self.s.write(np.uint32(imageInstance.minMagFilter))
        self.s.write(np.uint32(imageInstance.mipFilter))
        self.s.write(np.uint32(imageInstance.addressMode))
        self.s.write(np.uint32(nVertices))
        self.s.write(vertices)
        self.s.write(np.float32(imageInstance.phase))
        self.s.write(np.uint32(imageInstance.imageNum))
        self.commandResults = self.s.readCommandResults(ackTime)
 
    def imageDelete(self, imageInstance):
        '''
        Delete an image texture from the renderer.

        Successful deletion clears imageNum so a later explicit deletion
        or pglImageInstance destructor cannot delete the same texture twice.

        Returns:
            True if already deleted or deletion reports success.
            False if the renderer is unavailable or deletion is unconfirmed.
        '''
        if not isinstance(imageInstance, pglImageInstance):
            print("(pglImage:imageDelete) imageInstance should be an instance of pglImageInstance.")
            return False

        # An explicitly deleted image may subsequently reach its destructor.
        if imageInstance.imageNum is None: return True
        if not self.isOpen(): return False

        imageNum = imageInstance.imageNum
        if self.verbose > 1:
            print(
                f"(pglImage:imageDelete) Deleting image {imageNum} "
                f"({imageInstance.width.pix}x{imageInstance.height.pix})"
            )

        # Send the existing texture deletion protocol.
        if not self.s.writeCommand("mglDeleteTexture"): return False
        self.s.write(np.uint32(imageNum))
        self.commandResults = self.s.readCommandResults()

        # Do not claim successful deletion when completion is missing.
        success = None if self.commandResults is None else self.commandResults.get("success")
        if success is None:
            pglMessages.warning("Texture deletion returned no success result.")
            return False

        success = np.asarray(success)
        if success.size != 1 or not bool(np.all(success == 1)):
            pglMessages.warning("Texture deletion did not report success=1.")
            return False

        # Prevent a later destructor from deleting this ID again.
        imageInstance.imageNum = None
        return True
    
    def imageValidate(self, imageData):
        '''
        Validate the image data and return a tuple of (True, imageData) if valid,
        or (False, None) if invalid. This will insure that images are WxHx4 numpy matrices.
        '''
        imageData = np.array(imageData)
        if not isinstance(imageData, np.ndarray) or imageData.ndim < 2 or imageData.ndim > 3:
            print("(pglImage:imageValidate) imageData should be a numpy matrix either WxH, WxHx3 or WxHx4.")
            return (False, None)
                
        # make float32
        imageData = imageData.astype(np.float32)

        # check if any alues are less than 0
        if np.any(imageData < 0):
            # if all values are between -1 and 1, we can scale them
            if np.all(imageData >= -1) and np.all(imageData <= 1):
                imageData = (imageData + 1) / 2
                if self.verbose>1: print(f"(pglImage:imageValidate) imageData values were scaled from [{-1}, {1}] to [0, 1].")
            else:
                # scale between min and max
                minVal = np.min(imageData)
                maxVal = np.max(imageData)
                imageData = (imageData - minVal) / (maxVal - minVal)
                if self.verbose>1: print(f"(pglImage:imageValidate) imageData values were scaled from [{minVal}, {maxVal}] to [0, 1].")
        # check if any values are greater than 1
        elif np.any(imageData > 1):
            # if all values are whole numbers between 0 and 255, this is an 8 bit image
            if np.all(np.floor(imageData) == imageData) and np.all((imageData>=0) & (imageData<=255)):
                if self.verbose>1: print(f"(pglImage:imageValidate) imageData values were scaled from [0, 255] to [0, 1].")
                imageData = imageData / 255.0
            else:
                # scale between min and max
                minVal = np.min(imageData)
                maxVal = np.max(imageData)
                imageData = (imageData - minVal) / (maxVal - minVal)
                if self.verbose>1: print(f"(pglImage:imageValidate) imageData values were scaled from [{minVal}, {maxVal}] to [0, 1].")

        # check dimensions
        if imageData.ndim == 2:
            # assume grayscale image, convert to RGBA
            imageData = np.stack((imageData,)*4, axis=-1)
            # set alpha channel to 1
            imageData[..., 3] = 1
        elif imageData.ndim == 3 and imageData.shape[2] == 3:
            # assume RGB image, convert to RGBA
            imageData = np.concatenate((imageData, np.ones((imageData.shape[0], imageData.shape[1], 1), dtype=imageData.dtype)), axis=-1)
        elif imageData.ndim == 3 and imageData.shape[2] != 4:
            print("(pglImage:imageValidate) imageData should be a WxHx3 or WxHx4 numpy matrix.")
            return (False, None)
        
        return (True, imageData)
       

 
#container class that holds image reference
class pglImageInstance:
    # minMagFilter -- optional value to choose sampler filtering:
    #   0: nearest
    #   1: linear (default)
    minMagFilter = 1
    # mipFilter -- optional value to choose sampler filtering:
    #   0: not mipmapped
    #   1: nearest
    #   2: linear (default)
    mipFilter = 2
    # addressMode -- optional value to choose sampler addressing:
    #   0: clamp to edge
    #   1: mirror clamp to edge
    #   2: repeat (default)
    #   3: mirror repeat
    #   4: clamp to zero
    #   5: clamp to border color
    addressMode = 2
    # phase -- optional value to choose sampler phase:
    #   0: phase (default)
    phase = 0
    def __init__(self, imageNum, imageWidth, imageHeight, pgl):
        
        # keep reference to pgl 
        self.pgl = pgl
        
        # and image info
        self.width = SimpleNamespace(pix=imageWidth)
        self.height = SimpleNamespace(pix=imageHeight)
        self.imageNum = imageNum
        self.displayed = None
        # color space of the image's values (pglColorSpace), None if drawn unchanged
        self.colorSpace = None
        if pgl.verbose>1: 
            pglMessages.message(f"Created image instance with: {self.imageNum} ({self.width.pix}x{self.height.pix})")
    def __del__(self):
        # call the pgl function 
        self.pgl.imageDelete(self)
    def display(self, x=None, y=None, width=None, height=None, xAlign=0, yAlign=0, rotation=0):
        '''
          Display the image at the specified location and size, rotated counterclockwise
          by rotation degrees around x,y.
        '''
        # call the pgl function to display
        self.pgl.imageDisplay(self, x, y, width, height, xAlign, yAlign, rotation)
    def print(self):
       if self.displayed is not None:
            print(f"Image {self.imageNum} ({self.width.pix}x{self.height.pix}) displayed: left={self.displayLeft} right={self.displayRight} bottom={self.displayBottom} top={self.displayTop} time={self.displayTime}")
       else:
           print(f"Image: {self.imageNum} ({self.width.pix}x{self.height.pix})")

################################################
# pglStimulusFile
################################################
class pglStimulusFile(pglTraitSettings):
    # filesystem, name and prefix for where stimulus is saved
    name = Unicode(help="name of image")
    filesystem = Instance(AbstractFileSystem, allow_none=True, serialize=False, help="filesystem for serialization")
    filename= Unicode(allow_none=True, default_value="", help="Full path to images", visible=False)
    filesystemPrefix = Unicode(allow_none=True, default_value="", help="Prefix like ssh:// used for accessing filesystem", visible=False)
    caption = Unicode(default_value="", help="Image caption")
    condition = Unicode(default_value="", help="condition")
    conditionNum = Int(allow_none=True, default_value=None, help="conditionNum")
    # Preserve image identity and original provenance across run export/reload.
    stimulusId = Unicode(default_value="", help="Stable stimulus identifier")
    sourceInfo = Dict(default_value={}, help="Original stimulus source provenance")
    # Complete image-level manifest row, separate from presentation-specific metadata.
    metadata = Dict(default_value={}, help="Complete stimulus manifest metadata")

################################################
# pglImageFile
################################################
class pglImageFile(pglStimulusFile):

    # filesystem, name and prefix for where the images were loaded from
    _size = Tuple(Int, Int, labels=("width","height"), property="size", enabled=False, allow_none=True, default_value=None, help="Image width x height")
    _mode = Unicode(allow_none=True, default_value=None, property="mode", enabled=False, help="Image mode")
    _format = Unicode(allow_none=True, default_value=None, property="format", enabled=False, help="Image format")
    _img = Instance(Image.Image, allow_none=True, default_value=None, serialize=False, visible=False, help="The loaded PIL image")
    
    def _loadMetadata(self):
        pglMessages.message(f"Loading image metadata: {self.filesystemPrefix}/{self.filename}")
        filesystem, filename, _ = pglStorage.validateFilesystem(filesystem=self.filesystem, dataPath=self.filename, filesystemPrefix=self.filesystemPrefix)
        with filesystem.open(filename, "rb") as h:
            img = Image.open(h)
            self._size = img.size
            self._mode = img.mode
            self._format = img.format

    def _loadImage(self):
        pglMessages.message(f"Loading image: {self.filesystemPrefix}/{self.filename}")
        filesystem, filename, _ = pglStorage.validateFilesystem(filesystem=self.filesystem, dataPath=self.filename, filesystemPrefix=self.filesystemPrefix)
        with filesystem.open(filename, "rb") as h:
            img = Image.open(h)
            img.load()
            self._img = img
            # also cache metadata if not already set
            if self._size is None: self._size = img.size
            if self._mode is None: self._mode = img.mode
            if self._format is None: self._format = img.format

    @property
    def size(self):
        '''imageSize.'''
        if self._size is None: self._loadMetadata()
        return self._size

    @size.setter
    def size(self, value):
        self._size = value    

    @property
    def mode(self):
        '''imageMode.'''
        if self._mode is None: self._loadMetadata()
        return self._mode

    @mode.setter
    def mode(self, value):
        self._mode = value    

    @property
    def format(self):
        '''imageFormat.'''
        if self._format is None: self._loadMetadata()
        return self._format

    @format.setter
    def format(self, value):
        self._format = value    
        
    @property
    def img(self):
        '''image'''
        if self._img is None: self._loadImage()
        return self._img

    @img.setter
    def img(self, value):
        self._img = value    

    def __repr__(self):
        return f"{os.path.basename(self.filename)} {self.size[0]}x{self.size[1]} {self.mode}"
    
    def print(self):
        print(self.__repr__())
        
    def display(self, fig=None, ax=None):
        if fig:
            ax = fig.subplots()
        if ax is None:
            fig, ax = plt.subplots()
        # self.img triggers _loadImage (full pixel decode) — only now
        img = self.img
        if self.mode in ("L", "I", "F", "I;16"):
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(self.img)
        ax.set_title(repr(self))
        ax.axis("off")
        return ax

################################################
# pglHdf5Source
################################################
class pglH5Source:

    def __init__(self, filename, filesystem=None, filesystemPrefix=""):
        '''
        Own a shared filesystem stream and HDF5 handle.

        Opening is lazy. After close(), a subsequent open() reopens the source.
        Live source objects must not be shared across worker processes.
        '''
        self.filename = filename
        self.filesystem = filesystem
        self.filesystemPrefix = filesystemPrefix
        self._fileHandle = None
        self._hdfFile = None

    @property
    def isOpen(self):
        '''Whether this source currently owns an open HDF5 handle.'''
        return self._hdfFile is not None and bool(self._hdfFile.id.valid)

    def open(self):
        '''
        Return the shared HDF5 handle, opening it only when necessary.

        Callers borrow this handle; only the source owner should close it.
        '''
        if self.isOpen: return self._hdfFile

        # Clear any stale resources before opening a new stream.
        self.close()
        filesystem, filename, _ = pglStorage.validateFilesystem(
            filesystem=self.filesystem,
            dataPath=self.filename,
            filesystemPrefix=self.filesystemPrefix
        )
        if filesystem is None: raise ValueError(f"Could not resolve HDF5 file: {self.filename}")

        fileHandle = filesystem.open(filename, "rb")
        try:
            hdfFile = h5py.File(fileHandle, "r")
        except Exception:
            # A failed HDF5 open must not leave the filesystem stream open.
            fileHandle.close()
            raise

        self._fileHandle = fileHandle
        self._hdfFile = hdfFile
        return self._hdfFile

    def close(self):
        '''
        Release both handles in the required order.

        Safe to call repeatedly. Already loaded PIL images remain usable.
        '''
        hdfFile, fileHandle = self._hdfFile, self._fileHandle
        self._hdfFile = None
        self._fileHandle = None

        try:
            if hdfFile is not None: hdfFile.close()
        finally:
            if fileHandle is not None: fileHandle.close()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exceptionType, exceptionValue, traceback):
        self.close()

################################################
# pglImageFileH5
################################################
class pglImageFileH5(pglImageFile):

    # Identify one image inside an HDF5 dataset.
    datasetPath = Unicode(default_value="", help="Dataset path inside the HDF5 file")
    imageIndex = Int(default_value=0, min=0, help="Zero-based image index inside the dataset")
    imageAxis = Int(default_value=0, min=0, help="Dataset axis that indexes images")
    # Optional shared runtime source; retain existing locator fields for serialization.
    source = Instance(pglH5Source, allow_none=True, default_value=None, serialize=False, visible=False, help="Shared HDF5 source")
    
    @contextmanager
    def _openDataset(self):
        '''
        Borrow a dataset from a shared source, or open a temporary source.

        Shared handles remain open between image reads. Standalone images
        retain per-operation cleanup. Dataset handles must not escape this
        context; read pixels into memory before returning.
        '''
        if not self.datasetPath: raise ValueError("datasetPath must identify an HDF5 image dataset")

        # A standalone image owns its temporary source; shared images do not.
        ownsSource = self.source is None
        source = self.source if self.source is not None else pglH5Source(
            filename=self.filename,
            filesystem=self.filesystem,
            filesystemPrefix=self.filesystemPrefix
        )

        try:
            hdfFile = source.open()
            if self.datasetPath not in hdfFile:
                raise KeyError(f"Dataset '{self.datasetPath}' not found in {source.filename}")

            dataset = hdfFile[self.datasetPath]
            if not isinstance(dataset, h5py.Dataset):
                raise TypeError(f"'{self.datasetPath}' is not an HDF5 dataset")

            yield dataset
        finally:
            # Only the owner closes a shared source, not individual images.
            if ownsSource: source.close()

    def _getImageMetadata(self, dataset):
        '''
        Validate the default layout and return PIL-compatible size and mode.

        Removing imageAxis must leave (height, width), (height, width, 3),
        or (height, width, 4). Subclasses can override this layout hook.
        '''
        if self.imageAxis >= dataset.ndim:
            raise ValueError(f"imageAxis={self.imageAxis} is invalid for dataset shape {dataset.shape}")

        nImages = dataset.shape[self.imageAxis]
        if not 0 <= self.imageIndex < nImages:
            raise IndexError(f"imageIndex={self.imageIndex} out of range [0, {nImages})")

        # Inspect shape and dtype only; do not read image pixels.
        imageShape = dataset.shape[:self.imageAxis] + dataset.shape[self.imageAxis + 1:]
        if dataset.dtype.name != "uint8":
            raise TypeError(f"Default HDF5 image loading requires uint8 data, got {dataset.dtype}")

        if len(imageShape) == 2:
            mode = "L"
        elif len(imageShape) == 3 and imageShape[2] in (3, 4):
            mode = "RGB" if imageShape[2] == 3 else "RGBA"
        else:
            raise ValueError(f"Unsupported image shape {imageShape}; expected (H, W), (H, W, 3), or (H, W, 4)")

        if any(dimension == 0 for dimension in imageShape):
            raise ValueError(f"Image dimensions must be nonzero, got {imageShape}")

        # PIL reports size as (width, height), not array order.
        return (imageShape[1], imageShape[0]), mode

    def _readImage(self, dataset):
        '''
        Read only the selected image.

        Subclasses can override this hook for axis reordering or decoding.
        '''
        selection = [slice(None)] * dataset.ndim
        selection[self.imageAxis] = self.imageIndex
        return dataset[tuple(selection)]

    def _loadMetadata(self):
        '''Cache image metadata without loading image pixels.'''
        pglMessages.message(f"Loading HDF5 image metadata: {self.filename}:{self.datasetPath}[{self.imageIndex}]")

        with self._openDataset() as dataset:
            size, mode = self._getImageMetadata(dataset)

        self._size = size
        self._mode = mode
        self._format = "HDF5"

    def _loadImage(self):
        '''Read one image and cache it as a PIL image, matching pglImageFile.'''
        pglMessages.message(f"Loading HDF5 image: {self.filename}:{self.datasetPath}[{self.imageIndex}]")

        with self._openDataset() as dataset:
            size, mode = self._getImageMetadata(dataset)
            imageData = self._readImage(dataset)

        # imageData is now in memory and independent of the closed HDF5 file.
        img = Image.fromarray(imageData)
        if img.size != size or img.mode != mode:
            raise ValueError(f"Decoded image does not match expected size={size}, mode={mode}")

        self._img = img
        self._size = img.size
        self._mode = img.mode
        self._format = "HDF5"

    def __repr__(self):
        return f"{os.path.basename(self.filename)}:{self.datasetPath}[{self.imageIndex}] {self.size[0]}x{self.size[1]} {self.mode}"


################################################
# pglImageFileNSD-mini
################################################
class pglImageFileNSDMini(pglImageFileH5):

    # NSDmini stores images in this dataset by default.
    datasetPath = Unicode(default_value="imgBrick", help="NSDmini image dataset path")

    def _getImageMetadata(self, dataset):
        '''
        Validate NSDmini's (image, height, width, RGB channel) layout.

        Do not hardcode image count or spatial dimensions.
        '''
        if self.imageAxis != 0:
            raise ValueError("NSDmini images must use imageAxis=0")

        if dataset.ndim != 4 or dataset.shape[-1] != 3:
            raise ValueError(f"Expected NSDmini dataset shape (N, H, W, 3), got {dataset.shape}")

        return super()._getImageMetadata(dataset)
    
    @classmethod
    def discoverImages(cls, source, datasetPath=None):
        '''
        Create unloaded image objects sharing one HDF5 source.

        The selected class supplies dataset defaults and layout validation.
        The caller owns the source and is responsible for closing it.
        '''
        imageSettings = {
            "filename": source.filename,
            "filesystem": source.filesystem,
            "filesystemPrefix": source.filesystemPrefix,
            "source": source
        }
        if datasetPath is not None: imageSettings["datasetPath"] = datasetPath

        # Use a temporary image object to apply this class's format knowledge.
        probe = cls(imageIndex=0, **imageSettings)
        with probe._openDataset() as dataset:
            # Validate the layout and first image without loading pixels.
            # Empty datasets are rejected because they contain no valid first image.
            probe._getImageMetadata(dataset)
            nImages = dataset.shape[probe.imageAxis]

        # Stable names and source indices are independent of later trial ordering.
        namePrefix = probe.datasetPath.strip("/").replace("/", "_")
        indexWidth = max(4, len(str(nImages - 1)))

        return [
            cls(
                name=f"{namePrefix}_{imageIndex:0{indexWidth}d}",
                imageIndex=imageIndex,
                **imageSettings
            )
            for imageIndex in range(nImages)
        ]


################################################
# pglMovieFile
################################################
class pglMovieFile(pglStimulusFile):

    # what the movie file says about itself (info()), kept once read (a saved run's from its manifest)
    movieInfo = Dict(default_value={}, help="What the movie file says about itself: size, frame rate, frames, codec, color", visible=False)

    # ================================================================
    def localFile(self):
        '''
        The movie as a local file (a Path), as imageio and FFmpeg need it: the file itself, or
        for a movie saved with a run in the database, its verified copy in the session cache
        (downloaded if needed). Raises ValueError for a movie on another computer that has no
        such copy.
        '''
        filesystem, filename, _ = pglStorage.validateFilesystem(filesystem=self.filesystem, dataPath=self.filename, filesystemPrefix=self.filesystemPrefix)
        if filesystem is None: raise ValueError(f"Could not resolve the movie's file: {self.filename}")

        # a database checkpoint's file: its copy in the session cache
        localFile = getattr(filesystem, "localFile", None)
        if callable(localFile): return Path(localFile(filename))

        # fsspec filesystems generally identify local files with protocol="file"
        protocol = filesystem.protocol
        isLocal = "file" in protocol if isinstance(protocol, (tuple, list)) else protocol == "file"
        if not isLocal: raise ValueError(f"Cannot read a movie from a nonlocal filesystem ({protocol}): {filename}")
        return Path(filesystem._strip_protocol(filename))

    # ================================================================
    def get(self):
        '''
        Get movie-stimulus reader

        Returns:
            imageio reader, or None if unavailable.
        '''
        try:
            localFilename = self.localFile()
        except (ValueError, OSError) as error:
            pglMessages.warning(f"Cannot read movie {self.name}: {error}")
            return None

        # Do not open it with filesystem.open(): imageio/FFmpeg wants the
        # actual local filename, and it manages the file handle itself.
        return imageio.get_reader(str(localFilename))

    # ================================================================
    def info(self):
        '''
        What the movie file says about itself (read once, then kept in movieInfo): a dict of
        widthPixels, heightPixels, fps, frameCount, durationSeconds, codec, pixelFormat,
        colorSpace (the matrix, e.g. bt709), colorPrimaries, colorTransfer, colorRange,
        bitRate and sizeBytes (None where the file does not say). Read with ffprobe, or
        imageio's FFmpeg when ffprobe is not found.

        Example:
            stimuli = session.runs[0].getMainTask().stimulusDatabase
            stimuli.stimuli[0].info()
        '''
        if self.movieInfo: return dict(self.movieInfo)
        self.movieInfo = self.probe(self.localFile())
        return dict(self.movieInfo)

    # ================================================================
    @staticmethod
    def toolPath(name="ffmpeg"):
        '''The path of FFmpeg's ffmpeg or ffprobe: with this Python, on PATH, or Homebrew's; None if not found.'''
        import shutil
        import sys
        candidates = [os.path.join(sys.prefix, "bin", name), shutil.which(name), f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"]
        return next((path for path in candidates if path and os.path.isfile(path) and os.access(path, os.X_OK)), None)

    # ================================================================
    @staticmethod
    def probe(filename):
        '''What a local movie file says about itself (see info()).'''
        import subprocess
        from fractions import Fraction

        filename = Path(filename)
        def number(value, kind=float):
            try:
                value = kind(Fraction(str(value))) if kind is float else kind(value)
                return value if value and (kind is not float or np.isfinite(value)) else None
            except (TypeError, ValueError, ZeroDivisionError): return None
        info = {name: None for name in ("widthPixels", "heightPixels", "fps", "frameCount", "durationSeconds", "codec", "pixelFormat", "colorSpace", "colorPrimaries", "colorTransfer", "colorRange", "bitRate")}
        info["sizeBytes"] = filename.stat().st_size

        ffprobe = pglMovieFile.toolPath("ffprobe")
        if ffprobe is not None:
            entries = "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,codec_name,pix_fmt,color_space,color_primaries,color_transfer,color_range,bit_rate:format=duration"
            result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "json", str(filename)], capture_output=True, text=True, timeout=60)
            if result.returncode == 0:
                document = json.loads(result.stdout or "{}")
                stream = (document.get("streams") or [{}])[0]
                info.update(widthPixels=number(stream.get("width"), int), heightPixels=number(stream.get("height"), int),
                            fps=number(stream.get("avg_frame_rate")) or number(stream.get("r_frame_rate")), frameCount=number(stream.get("nb_frames"), int),
                            durationSeconds=number(stream.get("duration")) or number((document.get("format") or {}).get("duration")),
                            codec=stream.get("codec_name"), pixelFormat=stream.get("pix_fmt"), colorSpace=stream.get("color_space"),
                            colorPrimaries=stream.get("color_primaries"), colorTransfer=stream.get("color_transfer"), colorRange=stream.get("color_range"),
                            bitRate=number(stream.get("bit_rate"), int))
                if info["frameCount"] is None and info["fps"] and info["durationSeconds"]: info["frameCount"] = int(round(info["fps"] * info["durationSeconds"]))
                return info

        # imageio's FFmpeg: size, frame rate, duration and codec
        reader = imageio.get_reader(str(filename))
        try: metadata = reader.get_meta_data()
        finally: reader.close()
        size = metadata.get("size") or (None, None)
        info.update(widthPixels=size[0], heightPixels=size[1], fps=number(metadata.get("fps")), durationSeconds=number(metadata.get("duration")),
                    codec=metadata.get("codec"), pixelFormat=metadata.get("pix_fmt"))
        if info["fps"] and info["durationSeconds"]: info["frameCount"] = int(round(info["fps"] * info["durationSeconds"]))
        return info

    def display(self, ax=None):
        '''
        Display movie once in `ax`, without blocking.

        If ax is omitted, create a new figure and axes.

        Returns:
            animation: Keep this reference if you want to control the animation.
        '''
        if ax is None:
            fig, ax = plt.subplots()

        elif isinstance(ax, plt.Figure):
            fig = ax
            ax = fig.add_subplot(111)

        else:
            fig = ax.figure

        reader = self.get()
        if reader is None:
            return None

        fps = reader.get_meta_data().get("fps", 30)

        # Read only the first frame now, so Matplotlib has something to display.
        frameIterator = reader.iter_data()
        firstFrame = next(frameIterator)

        imageArtist = ax.imshow(firstFrame)
        ax.axis("off")

################################################
# Trial stimulus conventions
################################################
blankStimulusNum = -1


################################################
# pglStimulusTrial
################################################
class pglStimulusTrial:

    def __init__(self, trialNum, stimulusNum, stimulus=None, metadata=None):
        '''
        Represent one planned presentation.

        Trial numbers are zero-based. The initial trial ID equals the trial
        number; it identifies this presentation, not the underlying image.
        '''
        self.trialNum = trialNum
        self.trialId = trialNum
        self.stimulusNum = stimulusNum
        self.stimulus = stimulus
        self.metadata = {} if metadata is None else dict(metadata)
        self.status = "pending"
        self.completedAt = None

    @property
    def isBlank(self):
        return self.stimulusNum == blankStimulusNum

    @property
    def img(self):
        '''
        Retrieve an image lazily through the referenced image stimulus.

        Blank trials have no image. For other stimulus types, use stimulus
        and its corresponding loading interface instead.
        '''
        return None if self.isBlank else self.stimulus.img
    
################################################
# pglStimulusDaabase
################################################
class pglStimulusDatabase(pglTraitSettings):
    
    # filesystem, name and prefix for where the images were loaded from
    filesystem = Instance(AbstractFileSystem, allow_none=True, serialize=False, help="filesystem for serialization")
    dataPath = Unicode(allow_none=True, default_value="", help="Full path to stimuli", visible=False)
    filesystemPrefix = Unicode(allow_none=True, default_value="", help="Prefix like ssh:// used for accessing filesystem", visible=False)
    stimuli = List(Instance(pglStimulusFile), default_value=[], settingsListKey="name", traitDisplayName="Choose stimulus", hasPlotButton=True, buttonFunction="display", help="List of stimuli in database")
    # Trial objects are runtime state; explicit run export/reload will handle persistence.
    trials = List(Instance(pglStimulusTrial), default_value=[], serialize=False, visible=False, help="Ordered trial presentations")
    _runStarted = Bool(default_value=False, serialize=False, visible=False, help="Whether run tracking has started")
    nStimuli = Int(0, help="Number of stimuli", enable=False)
    
    def __init__(self, dataPath=None, knownFileExtensions=None, filesystem=None, stimulusFileClass=pglStimulusFile):
        '''
        Initialize by pointing to a directory where images live
        '''
        if dataPath:
    
            # parse filesystem
            self.filesystem, self.dataPath, self.filesystemPrefix = pglStorage.validateFilesystem(filesystem, dataPath)
            if not self.filesystem:
                pglMessages.warning(f"Could not resolve path to images: {self.dataPaths}")
                return
                            
            # look for stimuli in directory
            for f in self.filesystem.ls(self.dataPath, detail=True):
                # only open files
                if f["type"] != "file": continue
                if os.path.splitext(f["name"])[1].lower() in knownFileExtensions:
                    self.stimuli.append(stimulusFileClass(
                        name = os.path.basename(f["name"]),
                        filename = f["name"],
                        filesystem = self.filesystem,
                        filesystemPrefix = self.filesystemPrefix
                    ))
            # store number of images                    
            self.nStimuli = len(self.stimuli)
            
            # alphabetically sort the images by name
            self.stimuli.sort(key=lambda x: x.name.lower())
            
            # and let the world know
            pglMessages.message(f"Found {self.nStimuli} stimulus files in {dataPath}")

    def useManifest(self, filenameColumn="filename", indexColumn="index", captionColumn=None, conditionColumn=None, conditionNumColumn=None):
        '''
        Load image ordering and complete image metadata from a CSV manifest.

        Every CSV column is retained in stimulus.metadata, including filename
        and index. Optional columns also populate the existing convenience
        fields: caption, condition, and conditionNum.

        Call before setTrialOrder(), because this method sorts the inventory.
        Invalid input leaves the existing inventory and metadata unchanged.
        '''
        # Reordering would invalidate the numeric references already assigned to trials.
        if self.trials:
            pglMessages.warning("Load the image manifest before setting trial order; existing trials were left unchanged")
            return

        if self.filesystem is None or not self.dataPath:
            pglMessages.warning("Cannot load an image manifest without a filesystem and dataPath")
            return

        # This method handles directory-backed CSV manifests, not container trial order.
        if not self.filesystem.isdir(self.dataPath):
            pglMessages.warning("useManifest() requires an image directory containing one CSV manifest")
            return

        csvFilenames = self.filesystem.glob(os.path.join(self.dataPath, "*.csv"))
        if len(csvFilenames) != 1:
            pglMessages.warning(
                f"Expected exactly one CSV manifest in {self.dataPath}; found {len(csvFilenames)}"
            )
            return

        csvFilename = csvFilenames[0]

        try:
            # Preserve filename strings, including numeric-looking names.
            with self.filesystem.open(csvFilename, "rb") as fileHandle:
                dataFrame = pd.read_csv(fileHandle, dtype={filenameColumn: str})

            requiredColumns = [filenameColumn, indexColumn]
            requiredColumns.extend(
                column for column in (captionColumn, conditionColumn, conditionNumColumn)
                if column is not None
            )
            missingColumns = [column for column in requiredColumns if column not in dataFrame.columns]
            if missingColumns:
                raise ValueError(f"Missing manifest columns: {missingColumns}")

            filenames = [stimulus.name for stimulus in self.stimuli]
            manifestFilenames = dataFrame[filenameColumn]

            # A unique manifest row must correspond to each unique stimulus name.
            if len(set(filenames)) != len(filenames):
                raise ValueError("Loaded stimulus names are not unique")
            if manifestFilenames.isna().any() or manifestFilenames.duplicated().any():
                raise ValueError("Manifest filenames must be present and unique")
            if set(manifestFilenames) != set(filenames):
                raise ValueError("Manifest must contain exactly the loaded stimulus filenames")
            if dataFrame[indexColumn].isna().any():
                raise ValueError("Manifest ordering indices must not be missing")

            # Convert each parsed row to plain scalar values suitable for JSON.
            # to_dict('records') avoids the cross-column coercion of iterrows().
            metadataByFilename = {}
            for row in dataFrame.to_dict(orient="records"):
                metadata = {}
                for key, value in row.items():
                    if pd.isna(value):
                        value = None
                    elif isinstance(value, np.generic):
                        value = value.item()
                    metadata[key] = value

                metadataByFilename[metadata[filenameColumn]] = metadata

            # Prepare convenience fields and validate them before changing objects.
            preparedUpdates = []
            for stimulus in self.stimuli:
                metadata = metadataByFilename[stimulus.name]
                convenienceFields = {}

                if captionColumn is not None:
                    value = metadata[captionColumn]
                    convenienceFields["caption"] = "" if value is None else str(value)

                if conditionColumn is not None:
                    value = metadata[conditionColumn]
                    convenienceFields["condition"] = "" if value is None else str(value)

                if conditionNumColumn is not None:
                    value = metadata[conditionNumColumn]
                    if value is None:
                        convenienceFields["conditionNum"] = None
                    else:
                        conditionNum = int(value)
                        if not isinstance(value, str) and conditionNum != value:
                            raise ValueError(f"Noninteger condition number for {stimulus.name}: {value}")
                        convenienceFields["conditionNum"] = conditionNum

                preparedUpdates.append((stimulus, metadata, convenienceFields))

            # Calculate ordering before committing metadata or inventory changes.
            sortedStimuli = sorted(
                self.stimuli,
                key=lambda stimulus: metadataByFilename[stimulus.name][indexColumn]
            )

        except Exception as error:
            pglMessages.warning(f"Could not load manifest {csvFilename}: {error}", level=1)
            return

        # Commit only after parsing and validation have succeeded.
        for stimulus, metadata, convenienceFields in preparedUpdates:
            stimulus.metadata = metadata
            for fieldName, value in convenienceFields.items():
                setattr(stimulus, fieldName, value)

        self.stimuli = sortedStimuli
        self.nStimuli = len(sortedStimuli)
        self.manifest = dataFrame

        pglMessages.message(
            f"Sorted {self.nStimuli} stimuli and retained all {len(dataFrame.columns)} "
            f"manifest columns from {os.path.basename(csvFilename)}"
        )

    def validateStimulusNum(self, stimulusNum):
        '''
        validate stimulus Num
        
        Args:
            stimulusNum (int): stimulusNum to validate

        Returns Bool for whether stimulusNum is valid or not
        '''
        if stimulusNum < 0 or stimulusNum >= self.nStimuli:
            pglMessages.warning(f"Could not preload image: stimulusNum={stimulusNum} out of range [0,{self.nStimuli})")
            return False
        return True
    
    def preload(self,stimulusNum=None):
        '''
        preload - to be defined by subclasses, will do any preloading necessary for the asset type
                  this default function validates stimulusNum and just returns whatever get returns
        Args:
            stimulusNum(int): Number of stimulus to preload
        '''
        if stimulusNum is None:
            for stimulusNum in range(self.nStimuli):
                self.preload(stimulusNum)
            return
        if not self.validateStimulusNum(stimulusNum): return
        return self.get(stimulusNum)
        
    def get(self, stimulusNum):
        '''
        get stimulus from database. define in subclass
        
        Args:
            stimulusNum (int): number of stimulus to get
        '''
        pass
    
    @property
    def nTrials(self):
        return len(self.trials)

    def setTrialOrder(self, imageOrder, metadata=None):
        '''
        Set a planned trial sequence without rearranging the stimulus inventory.

        Args:
            imageOrder: Iterable of zero-based stimulus numbers; -1 means blank.
            metadata: Optional iterable of dictionaries, one per trial.

        Calling this method replaces the previous trial sequence and resets
        trial status. Invalid input leaves the existing sequence unchanged.
        '''
        # Do not silently discard an unfinished run.
        if self._runStarted and any(trial.status == "pending" for trial in self.trials):
            pglMessages.warning("Cannot replace trial order during an unfinished run")
            return
        
        imageOrder = list(imageOrder)

        # Each trial gets its own metadata dictionary, including repeated images.
        if metadata is None:
            trialMetadata = [{} for _ in imageOrder]
        else:
            trialMetadata = list(metadata)
            if len(trialMetadata) != len(imageOrder):
                raise ValueError("metadata must contain one dictionary per trial")

        # Build locally so validation failures do not partially replace trials.
        trials = []
        for trialNum, (stimulusNum, trialInfo) in enumerate(zip(imageOrder, trialMetadata)):
            if isinstance(stimulusNum, bool) or not isinstance(stimulusNum, Integral):
                raise TypeError(f"Trial {trialNum}: stimulusNum must be an integer, got {stimulusNum!r}")

            stimulusNum = int(stimulusNum)
            if stimulusNum != blankStimulusNum and not 0 <= stimulusNum < len(self.stimuli):
                raise ValueError(
                    f"Trial {trialNum}: stimulusNum={stimulusNum} must be "
                    f"{blankStimulusNum} or in [0, {len(self.stimuli)})"
                )

            if not isinstance(trialInfo, dict):
                raise TypeError(f"Trial {trialNum}: metadata must be a dictionary")

            # Handle the blank sentinel before indexing: -1 must never select an image.
            stimulus = None if stimulusNum == blankStimulusNum else self.stimuli[stimulusNum]
            trials.append(pglStimulusTrial(
                trialNum=trialNum,
                stimulusNum=stimulusNum,
                stimulus=stimulus,
                metadata=trialInfo
            ))

        self.trials = trials
        self._runStarted = False

    def getTrial(self, trialNum):
        '''
        Return a trial by its zero-based position without advancing progress.

        Retrieving the trial does not load pixels; accessing trial.img does.
        '''
        if isinstance(trialNum, bool) or not isinstance(trialNum, Integral):
            raise TypeError("trialNum must be an integer")

        trialNum = int(trialNum)
        if not 0 <= trialNum < self.nTrials:
            raise IndexError(f"trialNum={trialNum} out of range [0, {self.nTrials})")

        return self.trials[trialNum]
    
    def startRun(self, reset=False):
        '''
        Start or restart tracking the configured trial sequence.

        Restarting clears completion status and timestamps. Warn unless
        reset=True explicitly acknowledges that progress will be discarded.
        '''
        if not self.trials:
            raise RuntimeError("Set a nonempty trial order before starting a run")

        if self._runStarted and not reset:
            pglMessages.warning("Restarting trial sequence; previous completion status and timestamps will be cleared")

        for trial in self.trials:
            trial.status = "pending"
            trial.completedAt = None

        self._runStarted = True
        
    def nextTrial(self):
        '''
        Return the first pending trial without advancing or loading its image.

        Return None when the run has no pending trials.
        '''
        if not self._runStarted:
            raise RuntimeError("Call startRun() before requesting the next trial")

        return next((trial for trial in self.trials if trial.status == "pending"), None)

    def completeTrial(self, trialId):
        '''
        Complete the current pending trial and record its UTC completion time.

        Reject duplicate, out-of-order, and invalid completion requests.
        Return the completed trial without loading its image.
        '''
        if not self._runStarted:
            raise RuntimeError("Call startRun() before completing a trial")
        if isinstance(trialId, bool) or not isinstance(trialId, Integral):
            raise TypeError("trialId must be an integer")

        trialId = int(trialId)
        trial = next((trial for trial in self.trials if trial.trialId == trialId), None)
        if trial is None:
            raise ValueError(f"Unknown trialId={trialId}")
        if trial.status != "pending":
            raise RuntimeError(f"Trial {trialId} is already {trial.status}")

        pendingTrial = self.nextTrial()
        if trial is not pendingTrial:
            raise RuntimeError(f"Cannot complete trial {trialId}; next pending trial is {pendingTrial.trialId}")

        # Advancing is implicit: nextTrial() now finds the next pending record.
        trial.completedAt = datetime.now(timezone.utc).isoformat()
        trial.status = "completed"
        return trial    
    
    def display(self, ax=None):
        ''' 
        display a representation of stimulus database. define in subclass
        '''
        pass
    
    # ================================================================
    def print(self):
        '''
        Print a summary of the stimulus database: how many stimuli, how the run's trials
        used them (blanks, repeats, status), where they came from, their conditions,
        and how long the trials took.

        Example:
            session.runs[0].getMainTask().stimulusDatabase.print()
        '''
        lines = self._summaryLines()
        width = max(len(label) for label, _ in lines)
        pglMessages.printHeader(f"{type(self).__name__}")
        for label, text in lines: pglMessages.print(f"{label:<{width}} : {text}")

    # ================================================================
    @staticmethod
    def fromRunDirectory(taskDirectory, filesystem=None, filesystemPrefix=None):
        '''
        Load the stimulus bundle saved in a task directory (its stimuli/manifest.json), with
        the database class that saved it: pglMovieDatabase for movies, else pglImageDatabase.
        '''
        resolved, directory, prefix = pglStorage.validateFilesystem(filesystem=filesystem, dataPath=str(taskDirectory), filesystemPrefix=filesystemPrefix)
        if resolved is None: raise ValueError(f"Could not resolve task directory: {taskDirectory}")
        with resolved.open(posixpath.join(directory, "stimuli", "manifest.json"), "rt", encoding="utf-8") as handle: formatName = (json.load(handle) or {}).get("formatName")
        databaseClass = pglMovieDatabase if formatName == pglMovieDatabase.runFormatName else pglImageDatabase
        return databaseClass.fromRun(taskDirectory=directory, filesystem=resolved, filesystemPrefix=prefix)

    # ================================================================
    def _summaryLines(self):
        '''
        The lines print shows, as [(label, text)]. Also used by the database viewer's
        Stimuli view, which adds the task and the run's color settings.
        '''
        from collections import Counter
        stimuli, trials = list(self.stimuli or []), list(self.trials or [])
        shown = Counter(trial.stimulusNum for trial in trials if not trial.isBlank)
        blanks = sum(1 for trial in trials if trial.isBlank)
        statuses = Counter(trial.status for trial in trials)
        size = ""
        if stimuli and hasattr(stimuli[0], "img"):
            try:
                picture = stimuli[0].img
                size = f", {picture.width} x {picture.height} {picture.mode}"
            except Exception as error:
                size = f" (could not read the first: {error})"
        lines = [("Stimuli", f"{len(stimuli)} ({type(self).__name__}){size}"),
                 ("Trials", f"{len(trials)}: {len(trials) - blanks} with a stimulus, {blanks} blank" + ("".join(f", {count} {status}" for status, count in sorted(statuses.items())) if statuses else ""))]
        if shown: lines.append(("Repeated", f"{sum(1 for count in shown.values() if count > 1)} stimuli shown more than once (at most {max(shown.values())} times)"))
        sources = Counter((str((getattr(stimulus, "sourceInfo", None) or {}).get("filename") or ""), (getattr(stimulus, "sourceInfo", None) or {}).get("datasetPath")) for stimulus in stimuli)
        for (filename, dataset), count in sorted(sources.items(), key=lambda item: -item[1]):
            if filename: lines.append(("Source", f"{filename}" + (f", dataset {dataset}" if dataset else "") + f" ({count} stimuli)"))
        conditions = Counter(stimulus.condition for stimulus in stimuli if getattr(stimulus, "condition", ""))
        if conditions: lines.append(("Conditions", ", ".join(f"{condition}: {count}" for condition, count in sorted(conditions.items()))))
        completed = [time for time in self._completionTimes() if time is not None]
        if completed: lines.append(("Duration", f"{(max(completed) - min(completed)).total_seconds():.1f} s from the first trial completed to the last"))
        return lines

    # ================================================================
    def _completionTimes(self):
        '''
        When each trial was completed (a datetime, or None if it was not recorded)
        '''
        from datetime import datetime
        times = []
        for trial in self.trials or []:
            try: times.append(datetime.fromisoformat(trial.completedAt) if trial.completedAt else None)
            except (TypeError, ValueError): times.append(None)
        return times

    # ================================================================
    def _presentations(self):
        '''
        For each trial, which showing of its stimulus it was and how many times the
        trials showed it: (1, 2), (2, 2), ...; None for a blank trial
        '''
        from collections import Counter
        trials = list(self.trials or [])
        counts, seen, presentations = Counter(trial.stimulusNum for trial in trials if not trial.isBlank), Counter(), []
        for trial in trials:
            if trial.isBlank:
                presentations.append(None)
                continue
            seen[trial.stimulusNum] += 1
            presentations.append((seen[trial.stimulusNum], counts[trial.stimulusNum]))
        return presentations

############################################
# pglMovieDatabse
############################################
class pglMovieDatabase(pglStimulusDatabase):
    '''
    A task's movies, from a directory of .mp4 files (optionally ordered and described by a CSV
    manifest, useManifest), with the trial order that shows them (setTrialOrder, startRun,
    completeTrial), as pglImageDatabase does for images. Attached as task.stimulusDatabase, it is
    saved with each run (saveRun: the movies the trials show, copied into the run's task
    directory with their hashes), so analyses and the database viewer have the movies themselves.
    '''
    runFormatName = "pglMovieDatabaseRun"

    def __init__(self, dataPath=None, filesystem=None):
        '''
        Initialize a movie database
        '''
        # call super
        super().__init__(dataPath=dataPath, knownFileExtensions=['.mp4'], filesystem=filesystem, stimulusFileClass=pglMovieFile)

    def preload(self,stimulusNum):
        '''
        preloadImage from database. This will preload the image into memory
        '''
        pass
        
    def get(self, stimulusNum):
        '''
        Get movie-stimulus reader from database.

        Args:
            stimulusNum (int): number of stimulus to get

        Returns:
            imageio reader, or None if unavailable/nonlocal.
        '''
        if not self.validateStimulusNum(stimulusNum):
            return None

        return self.stimuli[stimulusNum].get()
    
    def display(self, stimulusNum=0, ax=None):
        self.stimuli[stimulusNum].display(ax=ax)

    # ================================================================
    def findStimulus(self, filename=None, name=None):
        '''
        The stimulus (pglMovieFile) a movie filename or name refers to, or None: by its original
        filename (as it was played, sourceInfo), its current filename, or its name.
        '''
        def same(left, right): return bool(left) and bool(right) and os.path.normpath(str(left)) == os.path.normpath(str(right))
        for stimulus in self.stimuli:
            original = (stimulus.sourceInfo or {}).get("filename")
            if same(filename, original) or same(filename, stimulus.filename): return stimulus
        base = os.path.basename(str(filename)) if filename else name
        return next((stimulus for stimulus in self.stimuli if base and stimulus.name == base), None)

    # ================================================================
    def checkPlayable(self, pgl):
        '''
        Whether pgl's renderer (mglMetal) can play the movies the trials show (all of them if
        there are no trials): each is there, this account can read it, and mglMetal may read it,
        as it may not if it is sandboxed and the movie is outside the folders its sandbox allows
        (pgl.getMetalSandbox, pgl.metalReadProblem). pglExperiment checks each task's
        stimulusDatabase this way before it opens the screen, so a run does not start with
        movies that cannot be shown.

        Args:
            pgl: the pgl whose renderer will play them

        Returns:
            None if every movie can be played, else what is wrong, as text to show.

        Example:
            problem = task.stimulusDatabase.checkPlayable(e.pgl)
        '''
        movies = {trial.stimulusNum: trial.stimulus for trial in self.trials if not trial.isBlank} if self.trials else dict(enumerate(self.stimuli))
        missing, blocked, sandboxed = [], [], None
        for _, stimulus in sorted(movies.items()):
            problem = pgl.metalReadProblem(stimulus.filename)
            if problem is None: continue
            # outside a sandbox: said once for them all
            if "sandboxed mglMetal" in problem: blocked.append(str(stimulus.filename))
            else: missing.append(problem)
        if not missing and not blocked: return None
        lines = [f"{len(missing) + len(blocked)} of the {len(movies)} movies cannot be played:"]
        if missing: lines += [f"  {problem}" for problem in missing[:5]] + ([f"  ... and {len(missing) - 5} more"] if len(missing) > 5 else [])
        if blocked:
            sandboxed = pgl.getMetalSandbox()
            folders = ", ".join(folder.replace(os.path.expanduser("~"), "~", 1) for folder in sandboxed["readableFolders"] or []) or "no folders"
            lines += [f"  {len(blocked)} are outside the folders the sandboxed mglMetal may read ({folders}), e.g. {blocked[0]}",
                      f"  mglMetal should not be sandboxed. Sign it again without its sandbox: codesign --force --deep --sign - {sandboxed['appPath']}",
                      "  (or rebuild it from the mgl project, which is not sandboxed)."]
        return "\n".join(lines)

    # ================================================================
    def saveRun(self, taskDirectory):
        '''
        Save the movies the trials show (all of them if there are no trials) and the trial order
        into a local task directory: stimuli/movies/<movie>.mp4 and stimuli/manifest.json, with
        each movie's SHA-256, size and what it says about itself (info()). Repeated trials share
        one copy; a file already there with the same contents is kept. The manifest is written
        last. Returns its path. Errors propagate for experiment recovery.
        '''
        taskDirectory = Path(taskDirectory).expanduser()
        bundlePath = taskDirectory / "stimuli"
        moviePath = bundlePath / "movies"

        # the trials and the movies they show (checked before anything is written)
        trialRecords, referenced = [], {}
        for trialNum, trial in enumerate(self.trials):
            if trial.trialNum != trialNum: raise ValueError("Trial numbers must match their positions in the sequence")
            if trial.status not in ("pending", "completed"): raise ValueError(f"Unsupported status for trial {trialNum}: {trial.status}")
            if not trial.isBlank:
                if not 0 <= trial.stimulusNum < len(self.stimuli) or trial.stimulus is not self.stimuli[trial.stimulusNum]:
                    raise ValueError("Stimulus inventory changed after trial ordering was configured")
                referenced[trial.stimulusNum] = trial.stimulus
            trialRecords.append({"trialNum": trial.trialNum, "trialId": trial.trialId, "stimulusNum": trial.stimulusNum, "status": trial.status,
                                 "completedAt": trial.completedAt, "metadata": trial.metadata})
        if not self.trials: referenced = dict(enumerate(self.stimuli))
        if len({record["trialId"] for record in trialRecords}) != len(trialRecords): raise ValueError("Trial IDs must be unique")

        stimulusRecords = []
        for stimulusNum, stimulus in sorted(referenced.items()):
            if not stimulus.stimulusId: stimulus.stimulusId = uuid.uuid4().hex
            sourceInfo = dict(stimulus.sourceInfo) or {"filename": stimulus.filename, "filesystemPrefix": stimulus.filesystemPrefix, "originalStimulusNum": stimulusNum}
            stimulusRecords.append({"stimulusNum": stimulusNum, "stimulusId": stimulus.stimulusId, "name": stimulus.name, "metadata": dict(stimulus.metadata),
                                    "caption": stimulus.caption, "condition": stimulus.condition, "conditionNum": stimulus.conditionNum, "sourceInfo": sourceInfo})
        manifest = {"formatName": self.runFormatName, "formatVersion": 1, "runStarted": self._runStarted, "stimuli": stimulusRecords, "trials": trialRecords}
        json.dumps(manifest, default=pglImageDatabase._manifestJsonDefault, allow_nan=False)

        moviePath.mkdir(parents=True, exist_ok=True)
        existing = {path.name.casefold(): path for path in moviePath.iterdir()}
        def fileHash(path):
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""): digest.update(block)
            return digest.hexdigest()

        for record in stimulusRecords:
            stimulus = referenced[record["stimulusNum"]]
            source = stimulus.localFile()
            info = stimulus.info()
            # a copy in the bundle (hashed as it is written), then published under a free name
            with tempfile.NamedTemporaryFile(dir=moviePath, prefix=".pgl-", delete=False) as target:
                temporary = Path(target.name)
                digest, size = hashlib.sha256(), 0
                try:
                    with open(source, "rb") as handle:
                        for block in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(block); size += len(block); target.write(block)
                    target.flush(); os.fsync(target.fileno())
                except BaseException:
                    temporary.unlink(missing_ok=True); raise
            movieHash = digest.hexdigest()
            stem = self._portableStem(record["sourceInfo"].get("filename") or stimulus.filename, record["stimulusNum"])
            extension = os.path.splitext(str(stimulus.filename))[1].lower() or ".mp4"
            candidate, suffix = f"{stem}{extension}", 2
            while True:
                found = existing.get(candidate.casefold())
                if found is None:
                    filename = moviePath / candidate
                    os.replace(temporary, filename)
                    existing[candidate.casefold()] = filename
                    break
                if found.is_file() and found.stat().st_size == size and fileHash(found) == movieHash:
                    temporary.unlink(missing_ok=True)
                    filename = found
                    break
                candidate, suffix = f"{stem}_{suffix}{extension}", suffix + 1
            record.update({"filename": f"movies/{filename.name}", "sha256": movieHash, "sizeBytes": size, "movie": info})

        manifestPath = bundlePath / "manifest.json"
        pglImageDatabase._writeRunFile(manifestPath, (json.dumps(manifest, indent=2, default=pglImageDatabase._manifestJsonDefault, allow_nan=False) + "\n").encode("utf-8"))
        total = sum(record["sizeBytes"] for record in stimulusRecords)
        pglMessages.message(f"Saved {len(trialRecords)} trials and {len(stimulusRecords)} movies ({total / 1e6:.1f} MB) to {bundlePath}")
        return manifestPath

    # ================================================================
    @staticmethod
    def _portableStem(filename, stimulusNum):
        '''A portable file name (without extension) for a saved movie, from its original filename.'''
        stem = posixpath.splitext(str(filename or "").replace("\\", "/").rsplit("/", 1)[-1])[0]
        stem = "".join("_" if ord(character) < 32 or character in '<>:"/\\|?*' else character for character in stem).strip(" .")
        if not stem: stem = f"movie{stimulusNum + 1:04d}"
        if stem.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10))}: stem = f"movie_{stem}"
        return stem

    # ================================================================
    @classmethod
    def fromRun(cls, taskDirectory, filesystem=None, filesystemPrefix=None):
        '''
        Load a saved movie bundle (saveRun) without the original movie files: the movies are read
        from the run (movie.localFile() gets a local copy when one is needed), with their saved
        trial order and progress.
        '''
        filesystem, taskDirectory, filesystemPrefix = pglStorage.validateFilesystem(filesystem=filesystem, dataPath=str(taskDirectory), filesystemPrefix=filesystemPrefix)
        if filesystem is None: raise ValueError(f"Could not resolve task directory: {taskDirectory}")
        bundlePath = posixpath.join(taskDirectory, "stimuli")
        with filesystem.open(posixpath.join(bundlePath, "manifest.json"), "rt", encoding="utf-8") as handle: manifest = json.load(handle)
        if not isinstance(manifest, dict) or manifest.get("formatName") != cls.runFormatName or manifest.get("formatVersion") != 1:
            raise ValueError("Unsupported movie manifest format or version")
        stimulusRecords, trialRecords, runStarted = manifest.get("stimuli"), manifest.get("trials"), manifest.get("runStarted")
        if not isinstance(stimulusRecords, list) or not isinstance(trialRecords, list) or not isinstance(runStarted, bool):
            raise ValueError("Movie manifest must contain stimulus and trial lists and runStarted")

        database = cls()
        database.filesystem, database.dataPath, database.filesystemPrefix = filesystem, bundlePath, filesystemPrefix
        stimuli, localNum, identifiers = [], {}, set()
        for record in stimulusRecords:
            savedNum, stimulusId, relative = record.get("stimulusNum"), record.get("stimulusId"), record.get("filename")
            if type(savedNum) is not int or savedNum < 0 or savedNum in localNum: raise ValueError(f"Invalid or duplicate saved stimulus number: {savedNum}")
            if not isinstance(stimulusId, str) or not stimulusId or stimulusId in identifiers: raise ValueError("Stimulus IDs must be unique nonempty strings")
            identifiers.add(stimulusId)
            movieHash = record.get("sha256")
            if not isinstance(movieHash, str) or len(movieHash) != 64 or any(character not in "0123456789abcdef" for character in movieHash): raise ValueError("Invalid movie SHA-256")
            # only a direct child of movies/, never an arbitrary path
            parts = relative.split("/") if isinstance(relative, str) else []
            if len(parts) != 2 or parts[0] != "movies" or not parts[1] or any(character in relative for character in ("\\", "\x00", ":")): raise ValueError("Invalid saved movie path")
            filename = posixpath.join(bundlePath, relative)
            if not filesystem.isfile(filename): raise FileNotFoundError(f"Saved movie is missing: {filename}")
            localNum[savedNum] = len(stimuli)
            stimuli.append(pglMovieFile(name=record["name"], metadata=record.get("metadata", {}), filename=filename, filesystem=filesystem, filesystemPrefix=filesystemPrefix,
                                        stimulusId=stimulusId, sourceInfo=record["sourceInfo"], caption=record["caption"], condition=record["condition"],
                                        conditionNum=record["conditionNum"], movieInfo=dict(record.get("movie") or {})))
        database.stimuli, database.nStimuli = stimuli, len(stimuli)

        order, metadata = [], []
        for trialNum, record in enumerate(trialRecords):
            if record.get("trialNum") != trialNum: raise ValueError("Saved trial numbers must be consecutive and zero-based")
            savedNum = record.get("stimulusNum")
            if savedNum == blankStimulusNum: order.append(blankStimulusNum)
            elif savedNum in localNum: order.append(localNum[savedNum])
            else: raise ValueError(f"Trial {trialNum} references an unknown movie")
            if record.get("status") not in ("pending", "completed"): raise ValueError(f"Unsupported trial status: {record.get('status')}")
            metadata.append(record.get("metadata") or {})
        database.setTrialOrder(order, metadata=metadata)
        for trial, record in zip(database.trials, trialRecords): trial.trialId, trial.status, trial.completedAt = record["trialId"], record["status"], record["completedAt"]
        database._runStarted = runStarted
        return database

    # ================================================================
    def _summaryLines(self):
        '''The lines print shows: the stimulus database's, then the movies' sizes, frame rates and lengths.'''
        lines = super()._summaryLines()
        infos = [dict(stimulus.movieInfo) for stimulus in self.stimuli if stimulus.movieInfo]
        if infos:
            sizes = sorted({f"{info.get('widthPixels')} x {info.get('heightPixels')}" for info in infos})
            rates = sorted({f"{info.get('fps'):g} fps" for info in infos if info.get("fps")})
            seconds = [info["durationSeconds"] for info in infos if info.get("durationSeconds")]
            lines.append(("Movies", ", ".join(sizes + rates) + (f", {min(seconds):.1f} to {max(seconds):.1f} s long" if seconds else "")))
        return lines

############################################
# pglImageDatabase
############################################
class pglImageDatabase(pglStimulusDatabase):

    # Runtime resource only; open handles must never be serialized.
    _h5Source = Instance(pglH5Source, allow_none=True, default_value=None, serialize=False, visible=False, help="Shared HDF5 source")

    def __init__(self, dataPath=None, filesystem=None, stimulusFileClass=None, datasetPath=None):
        '''
        Initialize from an image directory or an HDF5 container.

        Directories retain the existing behavior. For HDF5 containers, select
        an HDF5 image class; format-specific subclasses supply sensible defaults.
        '''
        if stimulusFileClass is None: stimulusFileClass = pglImageFile
        if not issubclass(stimulusFileClass, pglImageFile):
            raise TypeError("stimulusFileClass must inherit from pglImageFile")

        # Preserve construction of an empty database.
        if not dataPath:
            super().__init__()
            return

        isH5Class = issubclass(stimulusFileClass, pglImageFileH5)

        if not isH5Class:
            if datasetPath is not None:
                raise ValueError("datasetPath requires an HDF5 image class")

            # Preserve ordinary image-directory discovery and alphabetical ordering.
            Image.init()
            imageExtensions = set(Image.registered_extensions().keys())
            super().__init__(
                dataPath=dataPath,
                knownFileExtensions=imageExtensions,
                filesystem=filesystem,
                stimulusFileClass=stimulusFileClass
            )
            return

        # Initialize without invoking directory discovery for a container file.
        super().__init__()
        self.filesystem, self.dataPath, self.filesystemPrefix = pglStorage.validateFilesystem(
            filesystem=filesystem,
            dataPath=dataPath
        )
        if self.filesystem is None:
            raise ValueError(f"Could not resolve HDF5 path: {dataPath}")
        if not self.filesystem.isfile(self.dataPath):
            raise ValueError(f"Expected an HDF5 container file: {dataPath}")

        source = pglH5Source(
            filename=self.dataPath,
            filesystem=self.filesystem,
            filesystemPrefix=self.filesystemPrefix
        )

        try:
            # Discovery reads metadata only; all images share this source.
            stimuli = stimulusFileClass.discoverImages(source, datasetPath=datasetPath)
            self.stimuli = stimuli
            self.nStimuli = len(stimuli)
            self._h5Source = source
        except Exception:
            # Constructor failures must not leak the shared file handles.
            source.close()
            raise

        # Keep dataset index order rather than applying directory-style sorting.
        pglMessages.message(f"Found {self.nStimuli} images in {dataPath}")

    def preload(self, stimulusNum=None):
        '''
        Preload one image, or all images when stimulusNum is omitted.
        '''
        if stimulusNum is None:
            for stimulusNum in range(self.nStimuli): self.preload(stimulusNum)
            return

        if not self.validateStimulusNum(stimulusNum): return
        return self.stimuli[stimulusNum].img

    def get(self, stimulusNum):
        '''
        Get a PIL image by its zero-based database stimulus number.
        '''
        if not self.validateStimulusNum(stimulusNum): return
        return self.stimuli[stimulusNum].img

    def close(self):
        '''
        Close the shared source without clearing cached images.

        Accessing an uncached image later will reopen the source.
        Directory-backed databases have no persistent source to close.
        '''
        if self._h5Source is not None: self._h5Source.close()

    def __enter__(self):
        return self

    def __exit__(self, exceptionType, exceptionValue, traceback):
        self.close()
        
    @staticmethod
    def _manifestJsonDefault(value):
        '''
        Convert NumPy values commonly found in trial metadata to JSON values.

        Unsupported objects raise rather than being silently converted to text.
        '''
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        raise TypeError(f"Cannot save {type(value).__name__} in stimulus metadata")

    @staticmethod
    def _writeRunFile(filename, contents):
        '''
        Write a local file through a temporary file in the same directory.

        Replacement prevents readers from seeing a partially written file.
        This is not a transaction covering the entire stimulus bundle.
        '''
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        temporaryPath = None

        try:
            with tempfile.NamedTemporaryFile(dir=filename.parent, prefix=".pgl-", delete=False) as fileHandle:
                temporaryPath = Path(fileHandle.name)
                fileHandle.write(contents)
                fileHandle.flush()
                os.fsync(fileHandle.fileno())

            os.replace(temporaryPath, filename)
        finally:
            if temporaryPath is not None and temporaryPath.exists(): temporaryPath.unlink()

    def saveRun(self, taskDirectory):
        '''
        Export a self-contained stimulus bundle into a local task directory.

        Save all referenced images, including pending trials. Repeated trials
        share one stimulus entry and image file. Blank trials have no image.

        Use readable filenames and retain SHA-256 hashes in the manifest.
        Publish the manifest last; never overwrite an existing image with
        different contents.

        Return the manifest path. Errors propagate for experiment recovery.
        '''
        taskDirectory = Path(taskDirectory).expanduser()
        bundlePath = taskDirectory / "stimuli"
        imagePath = bundlePath / "images"

        stimulusRecords = []
        trialRecords = []
        referencedStimuli = {}

        # Validate trial references before writing anything.
        for trialNum, trial in enumerate(self.trials):
            if trial.trialNum != trialNum:
                raise ValueError("Trial numbers must match their positions in the sequence")
            if trial.status not in ("pending", "completed"):
                raise ValueError(f"Unsupported status for trial {trialNum}: {trial.status}")

            if trial.isBlank:
                if trial.stimulus is not None:
                    raise ValueError(f"Blank trial {trialNum} unexpectedly references a stimulus")
            else:
                stimulusNum = trial.stimulusNum
                if not 0 <= stimulusNum < len(self.stimuli):
                    raise ValueError(f"Trial {trialNum} references an invalid stimulus")
                if trial.stimulus is not self.stimuli[stimulusNum]:
                    raise ValueError("Stimulus inventory changed after trial ordering was configured")
                referencedStimuli[stimulusNum] = trial.stimulus

            trialRecords.append({
                "trialNum": trial.trialNum,
                "trialId": trial.trialId,
                "stimulusNum": trial.stimulusNum,
                "status": trial.status,
                "completedAt": trial.completedAt,
                "metadata": trial.metadata
            })

        trialIds = [record["trialId"] for record in trialRecords]
        if len(set(trialIds)) != len(trialIds):
            raise ValueError("Trial IDs must be unique")

        # Prepare one inventory entry per referenced stimulus.
        for stimulusNum, stimulus in sorted(referencedStimuli.items()):
            if not stimulus.stimulusId: stimulus.stimulusId = uuid.uuid4().hex

            sourceInfo = dict(stimulus.sourceInfo)
            if not sourceInfo:
                sourceInfo = {
                    "filename": stimulus.filename,
                    "filesystemPrefix": stimulus.filesystemPrefix,
                    "originalStimulusNum": stimulusNum
                }
                if isinstance(stimulus, pglImageFileH5):
                    sourceInfo.update({
                        "datasetPath": stimulus.datasetPath,
                        "imageIndex": stimulus.imageIndex,
                        "imageAxis": stimulus.imageAxis
                    })

            stimulusRecords.append({
                "stimulusNum": stimulusNum,
                "stimulusId": stimulus.stimulusId,
                "name": stimulus.name,
                "metadata": dict(stimulus.metadata),
                "caption": stimulus.caption,
                "condition": stimulus.condition,
                "conditionNum": stimulus.conditionNum,
                "sourceInfo": sourceInfo
            })

        stimulusIds = [record["stimulusId"] for record in stimulusRecords]
        if len(set(stimulusIds)) != len(stimulusIds):
            raise ValueError("Referenced stimulus inventory contains duplicate stimulus IDs")

        manifest = {
            "formatName": "pglImageDatabaseRun",
            "formatVersion": 2,
            "runStarted": self._runStarted,
            "stimuli": stimulusRecords,
            "trials": trialRecords
        }

        # Validate metadata before reading pixels or writing image files.
        json.dumps(manifest, default=self._manifestJsonDefault, allow_nan=False)
        imagePath.mkdir(parents=True, exist_ok=True)

        # Track names case-insensitively for portable exports.
        existingNames = {filename.name.casefold(): filename for filename in imagePath.iterdir()}

        for record in stimulusRecords:
            stimulusNum = record["stimulusNum"]
            stimulus = referencedStimuli[stimulusNum]
            img = stimulus.img

            if img.mode not in ("L", "RGB", "RGBA"):
                raise ValueError(f"Cannot export image mode {img.mode!r} losslessly with this exporter")

            with io.BytesIO() as buffer:
                img.save(buffer, format="PNG")
                imageBytes = buffer.getvalue()

            imageHash = hashlib.sha256(imageBytes).hexdigest()
            preferredName = self._getRunImageFilename(stimulus, stimulusNum)
            imageStem = posixpath.splitext(preferredName)[0]
            candidateName = preferredName
            suffix = 2

            # Reuse matching files; preserve differing files with a numeric suffix.
            while True:
                existingPath = existingNames.get(candidateName.casefold())
                if existingPath is None:
                    filename = imagePath / candidateName
                    self._writeRunFile(filename, imageBytes)
                    existingNames[candidateName.casefold()] = filename
                    break

                if existingPath.is_file() and hashlib.sha256(existingPath.read_bytes()).hexdigest() == imageHash:
                    filename = existingPath
                    break

                candidateName = f"{imageStem}_{suffix}.png"
                suffix += 1

            record.update({
                "filename": f"images/{filename.name}",
                "sha256": imageHash,
                "size": list(img.size),
                "mode": img.mode
            })

        # Publish only after all referenced images are available.
        manifestBytes = (
            json.dumps(manifest, indent=2, default=self._manifestJsonDefault, allow_nan=False) + "\n"
        ).encode("utf-8")
        manifestPath = bundlePath / "manifest.json"
        self._writeRunFile(manifestPath, manifestBytes)

        pglMessages.message(
            f"Saved {len(trialRecords)} trials and {len(stimulusRecords)} referenced stimuli to {bundlePath}"
        )
        return manifestPath

    @classmethod
    def fromRun(cls, taskDirectory, filesystem=None, filesystemPrefix=None):
        '''
        Load a saved stimulus bundle without accessing the original image source.

        Read the manifest and check image-file existence, but leave image pixels
        unloaded. Exported stimulus numbers are mapped to a compact local inventory.
        '''
        filesystem, taskDirectory, filesystemPrefix = pglStorage.validateFilesystem(
            filesystem=filesystem,
            dataPath=str(taskDirectory),
            filesystemPrefix=filesystemPrefix
        )
        if filesystem is None:
            raise ValueError(f"Could not resolve task directory: {taskDirectory}")

        bundlePath = posixpath.join(taskDirectory, "stimuli")
        manifestPath = posixpath.join(bundlePath, "manifest.json")
        with filesystem.open(manifestPath, "rt", encoding="utf-8") as fileHandle:
            manifest = json.load(fileHandle)

        if not isinstance(manifest, dict):
            raise ValueError("Stimulus manifest must be a JSON object")
        if manifest.get("formatName") != "pglImageDatabaseRun" or manifest.get("formatVersion") not in (1, 2):
            raise ValueError("Unsupported stimulus manifest format or version")

        stimulusRecords = manifest.get("stimuli")
        trialRecords = manifest.get("trials")
        runStarted = manifest.get("runStarted")
        if not isinstance(stimulusRecords, list) or not isinstance(trialRecords, list):
            raise ValueError("Stimulus manifest must contain stimulus and trial lists")
        if not isinstance(runStarted, bool):
            raise ValueError("Manifest runStarted must be Boolean")

        database = cls()
        database.filesystem = filesystem
        database.dataPath = bundlePath
        database.filesystemPrefix = filesystemPrefix

        stimuli = []
        localNumBySavedNum = {}
        stimulusIds = set()

        for record in stimulusRecords:
            savedNum = record["stimulusNum"]
            if type(savedNum) is not int or savedNum < 0 or savedNum in localNumBySavedNum:
                raise ValueError(f"Invalid or duplicate saved stimulus number: {savedNum}")

            stimulusId = record["stimulusId"]
            if not isinstance(stimulusId, str) or not stimulusId or stimulusId in stimulusIds:
                raise ValueError("Stimulus IDs must be unique nonempty strings")
            stimulusIds.add(stimulusId)

            # Both versions retain hashes; version 2 permits readable filenames.
            imageHash = record["sha256"]
            if not isinstance(imageHash, str) or len(imageHash) != 64 or any(c not in "0123456789abcdef" for c in imageHash):
                raise ValueError("Invalid image SHA-256")

            relativePath = record["filename"]
            if not isinstance(relativePath, str):
                raise ValueError("Exported image path must be a string")

            # Only allow a direct PNG child of images/, never arbitrary paths.
            pathParts = relativePath.split("/")
            if (
                len(pathParts) != 2
                or pathParts[0] != "images"
                or not pathParts[1].lower().endswith(".png")
                or "\\" in relativePath
                or "\x00" in relativePath
                or ":" in pathParts[1]
            ):
                raise ValueError("Invalid exported image path")

            if manifest["formatVersion"] == 1 and relativePath != f"images/{imageHash}.png":
                raise ValueError("Invalid version 1 exported image path")

            filename = posixpath.join(bundlePath, relativePath)
            if not filesystem.isfile(filename):
                raise FileNotFoundError(f"Exported image is missing: {filename}")

            localNumBySavedNum[savedNum] = len(stimuli)
            stimuli.append(pglImageFile(
                name=record["name"],
                metadata=record.get("metadata", {}),
                filename=filename,
                filesystem=filesystem,
                filesystemPrefix=filesystemPrefix,
                stimulusId=stimulusId,
                sourceInfo=record["sourceInfo"],
                caption=record["caption"],
                condition=record["condition"],
                conditionNum=record["conditionNum"]
            ))

        database.stimuli = stimuli
        database.nStimuli = len(stimuli)

        imageOrder = []
        metadata = []
        trialIds = set()

        for trialNum, record in enumerate(trialRecords):
            if type(record["trialNum"]) is not int or record["trialNum"] != trialNum:
                raise ValueError("Saved trial numbers must be consecutive and zero-based")

            trialId = record["trialId"]
            if type(trialId) is not int or trialId < 0 or trialId in trialIds:
                raise ValueError("Trial IDs must be unique nonnegative integers")
            trialIds.add(trialId)

            savedNum = record["stimulusNum"]
            if type(savedNum) is not int:
                raise ValueError("Saved stimulus numbers must be integers")
            if savedNum == blankStimulusNum:
                imageOrder.append(blankStimulusNum)
            elif savedNum in localNumBySavedNum:
                imageOrder.append(localNumBySavedNum[savedNum])
            else:
                raise ValueError(f"Trial {trialNum} references an unknown stimulus")

            status = record["status"]
            completedAt = record["completedAt"]
            if status not in ("pending", "completed"):
                raise ValueError(f"Unsupported trial status: {status}")
            if status == "pending" and completedAt is not None:
                raise ValueError("Pending trials must not have completion timestamps")
            if status == "completed":
                if not runStarted or not isinstance(completedAt, str):
                    raise ValueError("Completed trials require a started run and completion timestamp")
                datetime.fromisoformat(completedAt)

            metadata.append(record["metadata"])

        # Restore trial relationships, then restore progress without calling startRun().
        database.setTrialOrder(imageOrder, metadata=metadata)
        for trial, record in zip(database.trials, trialRecords):
            trial.trialId = record["trialId"]
            trial.status = record["status"]
            trial.completedAt = record["completedAt"]

        database._runStarted = runStarted
        return database
    
    @staticmethod
    def _getRunImageFilename(stimulus, stimulusNum):
        '''
        Choose a readable PNG filename.

        Keep ordinary image filenames where possible. Container images use
        their original image index, displayed as a one-based number.
        '''
        sourceInfo = stimulus.sourceInfo
        isContainerImage = isinstance(stimulus, pglImageFileH5) or "datasetPath" in sourceInfo

        if isContainerImage:
            imageIndex = sourceInfo.get("imageIndex", getattr(stimulus, "imageIndex", stimulusNum))
            return f"image{imageIndex + 1:04d}.png"

        # For reloaded exports, use original provenance rather than the export path.
        originalFilename = sourceInfo.get("filename") or stimulus.filename
        originalName = str(originalFilename).replace("\\", "/").rsplit("/", 1)[-1]
        imageStem = posixpath.splitext(originalName)[0]

        # Replace characters that are unsuitable for portable filenames.
        imageStem = "".join(
            "_" if ord(character) < 32 or character in '<>:"/\\|?*' else character
            for character in imageStem
        ).strip(" .")

        if not imageStem: imageStem = f"image{stimulusNum + 1:04d}"

        # Avoid reserved Windows device filenames.
        reservedNames = {"CON", "PRN", "AUX", "NUL"}
        reservedNames.update(f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10))
        if imageStem.split(".")[0].upper() in reservedNames: imageStem = f"image_{imageStem}"

        return f"{imageStem}.png"@staticmethod
    
    @staticmethod
    def _getRunImageFilename(stimulus, stimulusNum):
        '''
        Choose a readable PNG filename.

        Keep ordinary image filenames where possible. Container images use
        their original image index, displayed as a one-based number.
        '''
        sourceInfo = stimulus.sourceInfo
        isContainerImage = isinstance(stimulus, pglImageFileH5) or "datasetPath" in sourceInfo

        if isContainerImage:
            imageIndex = sourceInfo.get("imageIndex", getattr(stimulus, "imageIndex", stimulusNum))
            return f"image{imageIndex + 1:04d}.png"

        # For reloaded exports, use original provenance rather than the export path.
        originalFilename = sourceInfo.get("filename") or stimulus.filename
        originalName = str(originalFilename).replace("\\", "/").rsplit("/", 1)[-1]
        imageStem = posixpath.splitext(originalName)[0]

        # Replace characters that are unsuitable for portable filenames.
        imageStem = "".join(
            "_" if ord(character) < 32 or character in '<>:"/\\|?*' else character
            for character in imageStem
        ).strip(" .")

        if not imageStem: imageStem = f"image{stimulusNum + 1:04d}"

        # Avoid reserved Windows device filenames.
        reservedNames = {"CON", "PRN", "AUX", "NUL"}
        reservedNames.update(f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10))
        if imageStem.split(".")[0].upper() in reservedNames: imageStem = f"image_{imageStem}"

        return f"{imageStem}.png"


    def display(self, trialNum=None, ax=None):
        '''
        Show the image a trial displayed, with its caption: the stimulus, which
        showing of it this was (e.g. 2 of 3), and when in the run. With no trialNum,
        a contact sheet of the stimuli (the first 64).

        Args:
            trialNum (int, optional): the trial (from 0, as in trials); None for the contact sheet
            ax (matplotlib axes, optional): axes to draw a trial's image into

        Example:
            stimuli = session.runs[0].getMainTask().stimulusDatabase
            stimuli.display(5)    # the image trial 5 showed
            stimuli.display()     # all the stimuli
        '''
        import matplotlib.pyplot as plt
        stimuli, trials = list(self.stimuli or []), list(self.trials or [])

        # a contact sheet of the stimuli
        if trialNum is None:
            if not stimuli:
                pglMessages.warning("The stimulus database has no stimuli to display.", level=1)
                return None
            shown = stimuli[:64]
            # read quietly: each image says it is loading
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()): pictures = [np.asarray(stimulus.img) for stimulus in shown]
            columns = min(8, len(shown))
            rows = -(-len(shown) // columns)
            figure, axes = plt.subplots(rows, columns, figsize=(1.6 * columns, 1.75 * rows + 0.4), squeeze=False)
            for index, axis in enumerate(axes.flat):
                axis.axis("off")
                if index >= len(shown): continue
                axis.imshow(pictures[index])
                axis.set_title(f"{index}: {shown[index].name}", fontsize=6)
            figure.suptitle(f"{len(stimuli)} stimuli" + (f" (the first {len(shown)})" if len(shown) < len(stimuli) else ""))
            figure.tight_layout()
            return figure

        # one trial's image
        if not 0 <= trialNum < len(trials):
            pglMessages.warning(f"There is no trial {trialNum}: the database has {len(trials)} trials (0 to {len(trials) - 1}).")
            return None
        trial = trials[trialNum]
        presentation = self._presentations()[trialNum]
        times = self._completionTimes()
        first = next((time for time in times if time is not None), None)
        when = f", at {(times[trialNum] - first).total_seconds():.1f} s" if times[trialNum] is not None and first is not None else ""
        if ax is None: _, ax = plt.subplots(figsize=(6, 6.4))
        if trial.isBlank or trial.stimulus is None:
            # gray where the image would be (axes left on, so their background shows, without ticks)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
            ax.set_facecolor("0.5")
            ax.text(0.5, 0.5, "blank trial", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"Trial {trialNum}: blank{when}", fontsize=10)
        else:
            ax.axis("off")
            picture = trial.stimulus.img
            ax.imshow(np.asarray(picture))
            ax.set_title(f"Trial {trialNum}: stimulus {trial.stimulusNum} {trial.stimulus.name}\n"
                         f"showing {presentation[0]} of {presentation[1]}{when}, {picture.width} x {picture.height} {picture.mode}", fontsize=10)
        return ax.figure

