################################################################
#   filename: pglVolumeViewer.py
#    purpose: Viewer for MRI volumes (3D or 4D NIfTI images): linked
#             orthogonal views, a 3D view, single planes and montages,
#             animation over frames and scans, and the qform/sform
#         by: JLG
#       date: 12/23/2026
################################################################
"""
pglVolumeViewer combines the volume viewing of mrTools:

- mlrVol: three linked orthogonal views (click one to move the others),
  typed voxel and magnet coordinates (or canonical, or FreeSurfer's Talairach
  space when the scan has them), the header and its qform/sform, header
  transform adjustments, and a second volume overlaid to check alignment.
- mrLoadRet: a 3D view of three crossing planes that can be rotated, single
  planes, and three slices with the 3D view.
- mlrDisplayEPI: animating over frames, slices and scans, and showing all
  slices, frames or scans at once.
- mrLoadRet's overlays: a map computed from the scan (tSNR), or another scan,
  drawn over it in a colormap with a colorbar, and a voxel's time series and
  its Fourier transform.

Display convention (as mlrVol): sagittal with anterior to the right, coronal
and axial with the subject's right on screen right (neurological), superior up in sagittal and coronal, and
anterior up in axial. Each scan's voxel planes are shown as stored, without
resampling, assigned to the anatomical axis nearest to each voxel axis by the
scan's transform. Voxels are drawn at their true aspect ratio.

Several scans can be loaded together. The cursor is kept in magnet (scanner)
coordinates, so moving between scans of different geometry keeps the same
place in the head.

Example:
    pglVolumeViewer.open(["anat.nii.gz", "bold.nii.gz"])
"""

from collections import OrderedDict
from functools import partial
import html
import math
from pathlib import Path
from threading import Thread

import numpy as np

from PySide6.QtCore import QByteArray, QDataStream, QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSettings, Qt, QSignalBlocker, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPolygonF, QShortcut, QTransform, qRgb
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMenu, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QSpacerItem, QSpinBox, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from .pglDialog import CenteredComboBox, _pglPaneSplitter, _pglSidePanesSplitter, _pglTextSize, _pglTextSizes, _pglTraitsDialog
from .pglMessages import pglMessages


###########################################################################
# Volumes: data, transforms and orientation
###########################################################################
# the anatomical (world, RAS+) axes: their names, and the letters for their negative and positive ends
WORLD_AXES = ("Left-right", "Posterior-anterior", "Inferior-superior")
WORLD_LETTERS = (("L", "R"), ("P", "A"), ("I", "S"))
# each view: (the world axis it slices, its horizontal world axis, its vertical world axis)
VIEW_AXES = {"sagittal": (0, 1, 2), "coronal": (1, 0, 2), "axial": (2, 0, 1)}
VIEW_NAMES = ("sagittal", "coronal", "axial")
# NIfTI transform codes
XFORM_CODES = ((0, "0: unknown"), (1, "1: scanner"), (2, "2: aligned"), (3, "3: Talairach"), (4, "4: MNI"))


class _pglFrameSelection:
    """Some frames of an array-like (x, y, z, frame), e.g. a scan's acquisition with the volumes mriRemoveSteadyStateVolumes removed
    left out (pglMRI._viewerItem's frames), indexed as _pglViewerVolume indexes its data: frames are read from the source only as
    asked for (a NIfTI image's dataobj reads them from the file)."""

    # =====================================================================
    def __init__(self, data, frames):
        self.source = data
        self.frames = np.asarray(frames, dtype=np.int64)
        self.shape = tuple(int(size) for size in data.shape[:3]) + (len(self.frames),)
        self.dtype = getattr(data, "dtype", np.dtype(np.float32))

    # =====================================================================
    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if any(part is Ellipsis for part in key):
            at = next(index for index, part in enumerate(key) if part is Ellipsis)
            key = key[:at] + (slice(None),) * (4 - (len(key) - 1)) + key[at + 1:]
        key = key + (slice(None),) * (4 - len(key))
        spatial, chosen = key[:3], self.frames[key[3]]
        if np.ndim(chosen) == 0: return np.asarray(self.source[spatial + (int(chosen),)])
        if chosen.size == 0: return np.asarray(self.source[spatial + (slice(0, 0),)])
        # the span of frames holding those chosen, read at once, then those chosen taken from it
        first = int(chosen.min())
        block = np.asarray(self.source[spatial + (slice(first, int(chosen.max()) + 1),)])
        return block[..., chosen - first]


class _pglViewerVolume:
    """One volume (3D, or 4D with frames) for pglVolumeViewer.

    data is array-like with dimensions (x, y, z[, frame...]), e.g. a NIfTI
    image's dataobj (read one frame at a time) or a numpy array. qform and
    sform are 4x4 voxel-to-world (mm) matrices or None, with their NIfTI
    codes. The viewer may edit them; the originals are kept for reset and
    nothing is written back to the source.
    """
    FRAME_CACHE = 12
    # the most slices a scan can have to be shown in its own plane (fewSliceView), as scouts of 1 to 5 slices are
    FEW_SLICES = 8
    # maps computed from a scan of several frames (computedMap()): their short names (menus, the info line) and colorbar labels
    COMPUTED_MAPS = {"tsnr": "tSNR"}
    COMPUTED_LABELS = {"tsnr": "Temporal signal-to-noise ratio (mean / sd)"}

    # =====================================================================
    def __init__(self, data, *, name, qform=None, sform=None, qformCode=0, sformCode=0, zooms=None, trSeconds=None, path=None, details=None):
        shape = tuple(int(size) for size in data.shape)
        if len(shape) < 2: raise ValueError(f"{name}: a volume needs at least two dimensions (has shape {shape}).")
        self.data = data
        self.name = name
        self.path = path
        self.details = dict(details or {})
        self.shape = shape + (1,) * max(0, 3 - len(shape))
        self.shape3 = self.shape[:3]
        self.frameShape = self.shape[3:]
        self.nFrames = int(np.prod(self.frameShape)) if self.frameShape else 1
        self.zooms = tuple(float(size) for size in (zooms or (1, 1, 1))[:3]) + (1.0,) * max(0, 3 - len(zooms or (1, 1, 1)))
        self.trSeconds = trSeconds
        self.qform = None if qform is None else np.array(qform, dtype=float)
        self.sform = None if sform is None else np.array(sform, dtype=float)
        self.qformCode, self.sformCode = int(qformCode or 0), int(sformCode or 0)
        self.original = (self.qform, self.sform, self.qformCode, self.sformCode)
        # which transform orients the display and links scans: "auto" (sform if coded, else qform), "qform", "sform" or "voxel" (none)
        self.useTransform = "auto"
        # display window (lo, hi), set on first use from the data
        self.window = None
        self._frames = OrderedDict()
        self._orientation = None
        # each voxel's mean and sd over frames and the volume's range (statistics()), and maps computed from them (computedMap())
        self._statistics = None
        self._computedMaps = {}
        # transforms from this volume's voxels to named spaces, e.g. {"canonical": scan2canonical} (pglMRI._viewerItem), for showing ROIs
        self.spaces = {}
        # a session scan's (fromItem): each frame's acquisition volume number (None: its index), the version of its data shown and
        # those it has (pglMRI.getDataStages, the Data dropdown's), the volumes mriRemoveSteadyStateVolumes removed and whether they
        # are shown, and a callable(stageID, includeDiscarded, progress) giving the item of another (None: it cannot switch)
        self.volumeIndices, self.stageID, self.stages = None, None, []
        self.discarded, self.includeDiscarded, self.loadStage = [], False, None

    # =====================================================================
    @classmethod
    def fromFile(cls, path, *, name=None, sourcePath=None, transforms=None, spaces=None):
        """A volume read from a NIfTI (or other NiBabel) file. Uncompressed files are memory mapped; .nii.gz reads each frame from the start of the file.

        sourcePath: the file to show in the header when path is a working copy of it (e.g. an uncompressed copy in the cache).
        transforms: the qform and sform to use instead of the file's ({"qform", "qformCode", "sform", "sformCode"}, millimeters):
        for a session's scan, its pglMRIScan.getTransforms() (pglMRI._viewerItem), so the viewer shows where the session puts it
        (e.g. its sform after mriAlignToCanonical), not the acquisition file's header.
        spaces: transforms from its voxels to named spaces ({"canonical": scan2canonical}), where ROIs in those spaces are shown.
        """
        import nibabel
        path = Path(path).expanduser()
        image = nibabel.load(str(path))
        shown = Path(sourcePath) if sourcePath is not None else path
        volume = cls.fromImage(image, name=name or _stripNifti(shown.name), path=str(shown), transforms=transforms)
        volume.spaces = {space: np.asarray(matrix, dtype=float) for space, matrix in (spaces or {}).items() if matrix is not None}
        return volume

    # =====================================================================
    @classmethod
    def fromImage(cls, image, *, name="volume", path=None, transforms=None):
        """A volume from a NiBabel image (its data is read lazily, one frame at a time). transforms: as fromFile."""
        header = image.header
        if transforms is not None:
            qform, qformCode = transforms.get("qform"), transforms.get("qformCode") or 0
            sform, sformCode = transforms.get("sform"), transforms.get("sformCode") or 0
            if qform is None: qformCode = 0
            if sform is None: sformCode = 0
        else:
            qform, qformCode = image.get_qform(coded=True) if hasattr(image, "get_qform") else (None, 0)
            sform, sformCode = image.get_sform(coded=True) if hasattr(image, "get_sform") else (None, 0)
        if qform is None and sform is None: qform, qformCode = image.affine, 0
        zooms = header.get_zooms()
        trSeconds = None
        if len(zooms) > 3 and zooms[3] > 0:
            units = header.get_xyzt_units()[1] if hasattr(header, "get_xyzt_units") else "sec"
            trSeconds = float(zooms[3]) / (1000.0 if units == "msec" else 1e6 if units == "usec" else 1.0)
        details = {"dataType": str(header.get_data_dtype())}
        return cls(image.dataobj, name=name, qform=qform, sform=sform, qformCode=int(qformCode or 0), sformCode=int(sformCode or 0),
                   zooms=zooms[:3], trSeconds=trSeconds, path=path, details=details)

    # =====================================================================
    @classmethod
    def fromItem(cls, item):
        """A session scan's volume from its viewer item (pglMRI._viewerItem, or as a viewer in another process reads it: _readItems):
        its raw acquisition's file (only its frames shown, when some are left out) or a replacement's lazy array (x, y, z, volume), with
        the stages it can switch among."""
        if item.get("view") is not None:
            volume = cls.fromFile(item["view"], name=item["name"], sourcePath=item.get("source"), transforms=item.get("transforms"), spaces=item.get("spaces"))
            if item.get("frames") is not None: volume.setData(_pglFrameSelection(volume.data, item["frames"]))
        else:
            transforms, data = item.get("transforms") or {}, item["data"]
            qform, sform = transforms.get("qform"), transforms.get("sform")
            qformCode, sformCode = (transforms.get("qformCode") or 0) if qform is not None else 0, (transforms.get("sformCode") or 0) if sform is not None else 0
            # its voxel sizes, from the transform that places it
            placing = sform if sform is not None and sformCode else qform if qform is not None else sform
            zooms = tuple(np.sqrt((np.asarray(placing, dtype=float)[:3, :3] ** 2).sum(axis=0))) if placing is not None else None
            volume = cls(data, name=item["name"], qform=qform, sform=sform, qformCode=qformCode, sformCode=sformCode, zooms=zooms,
                         trSeconds=item.get("trSeconds"), path=item.get("bundle"), details={"dataType": str(getattr(data, "dtype", "float32"))})
            volume.spaces = {space: np.asarray(matrix, dtype=float) for space, matrix in (item.get("spaces") or {}).items() if matrix is not None}
        volume.volumeIndices = [int(index) for index in item["volumeIndices"]] if item.get("volumeIndices") is not None else None
        volume.stageID, volume.stages = item.get("stageID"), [dict(stage) for stage in item.get("stages") or []]
        volume.discarded, volume.includeDiscarded, volume.loadStage = list(item.get("discarded") or []), bool(item.get("includeDiscarded")), item.get("load")
        return volume

    # =====================================================================
    def setData(self, data):
        """Read the volume from data instead (an array-like of the same voxel grid), forgetting what was read from the old."""
        shape = tuple(int(size) for size in data.shape)
        self.data = data
        self.shape = shape + (1,) * max(0, 3 - len(shape))
        self.shape3, self.frameShape = self.shape[:3], self.shape[3:]
        self.nFrames = int(np.prod(self.frameShape)) if self.frameShape else 1
        self._frames.clear()
        self._statistics, self._computedMaps = None, {}

    # =====================================================================
    def stageLabel(self):
        """The readable name of the version of the data shown (pglMRI.getDataStages), or None for a volume not from a session."""
        return next((stage["label"] for stage in self.stages if stage["stageID"] == self.stageID), None)

    # =====================================================================
    def volumeNumber(self, frameIndex):
        """A frame's acquisition volume number (removed volumes are left out of the frames), else its index."""
        if self.volumeIndices is not None and 0 <= frameIndex < len(self.volumeIndices): return int(self.volumeIndices[frameIndex])
        return int(frameIndex)

    # =====================================================================
    def frameOfVolume(self, number):
        """The frame showing an acquisition volume number (volumeNumber), else the nearest."""
        if self.volumeIndices is None: return int(min(max(number, 0), self.nFrames - 1))
        return int(np.argmin(np.abs(np.asarray(self.volumeIndices) - number)))

    # =====================================================================
    @classmethod
    def fromArray(cls, array, affine=None, *, name="volume", zooms=None):
        """A volume from an array (x, y, z[, frame]) and an optional voxel-to-world affine (used as a coded qform and sform)."""
        array = np.asarray(array)
        if affine is not None:
            affine = np.array(affine, dtype=float)
            if zooms is None: zooms = tuple(np.sqrt((affine[:3, :3] ** 2).sum(axis=0)))
        return cls(array, name=name, qform=affine, sform=affine, qformCode=1 if affine is not None else 0, sformCode=1 if affine is not None else 0,
                   zooms=zooms, details={"dataType": str(array.dtype)})

    # =====================================================================
    def frame(self, frameIndex):
        """One frame (x, y, z) as float32, cached (the last few)."""
        frameIndex = int(min(max(frameIndex, 0), self.nFrames - 1))
        cached = self._frames.get(frameIndex)
        if cached is not None:
            self._frames.move_to_end(frameIndex)
            return cached
        if self.frameShape:
            index = (slice(None),) * 3 + tuple(int(i) for i in np.unravel_index(frameIndex, self.frameShape))
            values = self.data[index]
        else:
            values = self.data[...]
        values = np.asarray(values, dtype=np.float32).reshape(self.shape3)
        self._frames[frameIndex] = values
        while len(self._frames) > self.FRAME_CACHE: self._frames.popitem(last=False)
        return values

    # =====================================================================
    def frameSeries(self, axis, index):
        """One slice (along voxel axis) in every frame: an array (frame, a, b), read without caching whole frames."""
        index3 = [slice(None)] * 3
        index3[axis] = int(index)
        if not self.frameShape: return np.asarray(self.data[tuple(index3)], dtype=np.float32)[None]
        values = np.asarray(self.data[tuple(index3) + (Ellipsis,)], dtype=np.float32)
        values = values.reshape(values.shape[:2] + (self.nFrames,))
        return np.moveaxis(values, -1, 0)

    # =====================================================================
    def voxelSeries(self, voxel):
        """One voxel's value in every frame: an array (frame,) of float64, read without caching whole frames."""
        index = tuple(int(value) for value in voxel[:3])
        if not self.frameShape: return np.asarray([self.data[index]], dtype=float)
        return np.asarray(self.data[index + (Ellipsis,)], dtype=float).reshape(-1)

    # =====================================================================
    def statistics(self, progress=None):
        """Each voxel's mean and standard deviation over frames, and the lowest and highest values in the whole volume, worked out once.

        A dict: "mean" and "sd" (arrays x, y, z of float32, NaN where a voxel
        has no finite value) and "fullRange" (low, high). One pass reads a few
        frames at a time; a compressed file (read from its start for each
        part) is read once, unscaled, with its scaling applied part by part.
        Non-finite values are left out. The standard deviation divides by the
        number of frames (as numpy's std). progress: optional callable(fraction,
        description), e.g. a pglProgress, told the share of frames read.
        """
        if self._statistics is not None: return self._statistics
        def done(count):
            if progress is not None: progress(count / max(self.nFrames, 1), "Reading frames")
        total, squares = np.zeros(self.shape3), np.zeros(self.shape3)
        count = np.zeros(self.shape3, dtype=np.int64)
        low, high = np.inf, -np.inf

        def include(block, slope=1.0, inter=0.0):
            # block: (x, y, z, frames)
            nonlocal low, high
            block = np.asarray(block, dtype=np.float64).reshape(self.shape3 + (-1,))
            if slope != 1.0 or inter != 0.0: block = block * slope + inter
            finite = np.isfinite(block)
            if not finite.any(): return
            low, high = min(low, float(block.min(where=finite, initial=np.inf))), max(high, float(block.max(where=finite, initial=-np.inf)))
            if not finite.all(): block = np.where(finite, block, 0.0)
            total[...] += block.sum(axis=-1); squares[...] += (block * block).sum(axis=-1); count[...] += finite.sum(axis=-1)

        # about 16 million values at a time
        step = max(1, (16 << 20) // max(int(np.prod(self.shape3)), 1))
        compressed = str(getattr(self.data, "file_like", "")).endswith(".gz") and hasattr(self.data, "get_unscaled")
        if compressed and len(self.frameShape) <= 1:
            unscaled = np.asarray(self.data.get_unscaled()).reshape(self.shape3 + (-1,))
            slope, inter = float(getattr(self.data, "slope", 1.0)), float(getattr(self.data, "inter", 0.0))
            for first in range(0, unscaled.shape[-1], step):
                include(unscaled[..., first:first + step], slope, inter)
                done(min(first + step, unscaled.shape[-1]))
            del unscaled
        elif len(self.frameShape) == 1:
            for first in range(0, self.nFrames, step):
                include(self.data[..., first:first + step])
                done(min(first + step, self.nFrames))
        elif self.frameShape:
            for frameIndex in range(self.nFrames):
                include(self.frame(frameIndex))
                done(frameIndex + 1)
        else:
            include(self.data[...])
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / count
            sd = np.sqrt(np.maximum(squares / count - mean * mean, 0.0))
        self._statistics = {"mean": mean.astype(np.float32), "sd": sd.astype(np.float32),
                            "fullRange": (low, high) if np.isfinite(low) else (0.0, 1.0)}
        return self._statistics

    # =====================================================================
    def fullRange(self):
        """The lowest and highest finite values in the whole volume (every voxel and frame), as (low, high), from statistics()."""
        return self.statistics()["fullRange"]

    # =====================================================================
    def computedMap(self, kind):
        """A map computed from the scan, if its statistics are known (None until then): (values x, y, z, (low, high) to color).

        kind: "tsnr", each voxel's temporal signal to noise ratio (its mean
        over frames divided by its standard deviation; NaN where that is 0),
        colored from 0 to its 99.5th percentile.
        """
        if self._statistics is None or kind not in self.COMPUTED_MAPS: return None
        cached = self._computedMaps.get(kind)
        if cached is None:
            statistics = self._statistics
            with np.errstate(invalid="ignore", divide="ignore"):
                values = np.where(statistics["sd"] > 0, statistics["mean"] / statistics["sd"], np.nan).astype(np.float32)
            finite = values[np.isfinite(values)]
            high = float(np.percentile(finite, 99.5)) if finite.size else 1.0
            cached = self._computedMaps[kind] = (values, (0.0, high if high > 0 else 1.0))
        return cached

    # =====================================================================
    def autoWindow(self):
        """A display window from the data: its 0.5th to 99.5th percentiles (from the first and middle frames), so outliers do not wash it out."""
        samples = []
        for frameIndex in sorted({0, self.nFrames // 2}):
            values = self.frame(frameIndex)
            step = max(1, round((values.size / 400000) ** (1 / 3)))
            samples.append(values[::step, ::step, ::step].ravel())
        values = np.concatenate(samples)
        values = values[np.isfinite(values)]
        if values.size == 0: return (0.0, 1.0)
        lo, hi = (float(v) for v in np.percentile(values, (0.5, 99.5)))
        if hi <= lo: lo, hi = float(values.min()), float(values.max())
        if hi <= lo: hi = lo + 1.0
        return (lo, hi)

    # =====================================================================
    def displayWindow(self):
        if self.window is None: self.window = self.autoWindow()
        return self.window

    # =====================================================================
    def transform(self):
        """(4x4 voxel-to-world matrix, label) used to orient the display and link scans."""
        choice = self.useTransform
        if choice == "auto":
            if self.sform is not None and self.sformCode > 0: return self.sform, "sform"
            if self.qform is not None and self.qformCode > 0: return self.qform, "qform"
            if self.qform is not None: return self.qform, "qform (uncoded)"
            if self.sform is not None: return self.sform, "sform (uncoded)"
        elif choice == "qform" and self.qform is not None: return self.qform, "qform"
        elif choice == "sform" and self.sform is not None: return self.sform, "sform"
        return np.diag(list(self.zooms) + [1.0]), "voxel axes"

    # =====================================================================
    def transformsChanged(self):
        """Call after editing qform/sform (or useTransform): forgets the orientation worked out from them."""
        self._orientation = None

    # =====================================================================
    def orientation(self):
        """For each world axis: the voxel axis nearest to it, and its direction (+1: increasing index runs toward R, A or S)."""
        if self._orientation is None:
            matrix = self.transform()[0]
            rotation = np.array(matrix, dtype=float)[:3, :3]
            if not np.all(np.isfinite(rotation)) or abs(np.linalg.det(rotation)) < 1e-12: rotation = np.eye(3)
            # greedy assignment of voxel axes to world axes by the largest normalized components
            unit = rotation / np.maximum(np.linalg.norm(rotation, axis=0), 1e-12)
            voxelAxis, direction = [None] * 3, [1] * 3
            available = np.abs(unit).copy()
            for _ in range(3):
                worldAxis, k = np.unravel_index(np.argmax(available), available.shape)
                voxelAxis[worldAxis], direction[worldAxis] = int(k), (1 if unit[worldAxis, k] >= 0 else -1)
                available[worldAxis, :], available[:, k] = -1, -1
            # how far each voxel axis is from its anatomical axis (degrees)
            obliquity = [math.degrees(math.acos(min(1.0, abs(unit[w, voxelAxis[w]])))) for w in range(3)]
            self._orientation = (voxelAxis, direction, obliquity)
        return self._orientation

    # =====================================================================
    def fewSliceView(self):
        """For a scan of a few slices (e.g. a scout): the view that shows its slices whole ("sagittal", "coronal" or "axial"); otherwise None.

        A few slices: FEW_SLICES or fewer along one voxel axis, with the other two at least four times as many.
        """
        thin = [k for k in range(3) if self.shape3[k] <= self.FEW_SLICES and all(self.shape3[j] >= 4 * self.shape3[k] for j in range(3) if j != k)]
        if len(thin) != 1: return None
        voxelAxis = self.orientation()[0]
        return next((view for view in VIEW_NAMES if voxelAxis[VIEW_AXES[view][0]] == thin[0]), None)

    # =====================================================================
    def orientationString(self):
        """e.g. "LPI": for each voxel axis, the anatomical end it starts from (as mlrVol)."""
        voxelAxis, direction, _ = self.orientation()
        letters = [""] * 3
        for worldAxis in range(3): letters[voxelAxis[worldAxis]] = WORLD_LETTERS[worldAxis][0 if direction[worldAxis] > 0 else 1]
        return "".join(letters)

    # =====================================================================
    def sliceGeometry(self, view):
        """How to cut and draw one view: the voxel axes it slices and shows across and up, the flips, and the edge letters."""
        sliceWorld, horizontalWorld, verticalWorld = VIEW_AXES[view]
        voxelAxis, direction, _ = self.orientation()
        kS, kH, kV = voxelAxis[sliceWorld], voxelAxis[horizontalWorld], voxelAxis[verticalWorld]
        negative, positive = WORLD_LETTERS[horizontalWorld]
        return {
            "view": view, "kS": kS, "kH": kH, "kV": kV,
            "flipH": direction[horizontalWorld] < 0, "flipV": direction[verticalWorld] > 0,
            "nS": self.shape3[kS], "nH": self.shape3[kH], "nV": self.shape3[kV],
            "pixelSize": (self.zooms[kH], self.zooms[kV]),
            # left, right, top, bottom
            "letters": (negative, positive) + WORLD_LETTERS[verticalWorld][::-1],
        }

    # =====================================================================
    @staticmethod
    def cutSlice(volume3, geometry, index):
        """The 2D image of one slice (rows top to bottom, columns left to right) from a 3D array."""
        kS, kH, kV = geometry["kS"], geometry["kH"], geometry["kV"]
        index = int(min(max(index, 0), volume3.shape[kS] - 1))
        # a view rather than a copy (np.take copies, slowly, across the array's strides)
        plane = volume3[(slice(None),) * kS + (index,)]
        # the two remaining axes come in increasing order; rows should be the vertical axis
        if kH < kV: plane = plane.T
        if geometry["flipH"]: plane = plane[:, ::-1]
        if geometry["flipV"]: plane = plane[::-1, :]
        return plane

    # =====================================================================
    @staticmethod
    def voxelToPixel(geometry, voxel):
        """The (column, row) of a voxel in a view's image."""
        ih, iv = voxel[geometry["kH"]], voxel[geometry["kV"]]
        col = geometry["nH"] - 1 - ih if geometry["flipH"] else ih
        row = geometry["nV"] - 1 - iv if geometry["flipV"] else iv
        return col, row

    # =====================================================================
    @staticmethod
    def pixelToVoxel(geometry, col, row, voxel):
        """The voxel at (column, row) of a view's image, keeping voxel's slice coordinate."""
        voxel = list(voxel)
        col = int(min(max(math.floor(col), 0), geometry["nH"] - 1))
        row = int(min(max(math.floor(row), 0), geometry["nV"] - 1))
        voxel[geometry["kH"]] = geometry["nH"] - 1 - col if geometry["flipH"] else col
        voxel[geometry["kV"]] = geometry["nV"] - 1 - row if geometry["flipV"] else row
        return voxel

    # =====================================================================
    def voxelToWorld(self, voxel):
        return (self.transform()[0] @ np.array(list(voxel[:3]) + [1.0]))[:3]

    # =====================================================================
    def coordinateSpaces(self):
        """The spaces its positions can be given in (mm), for the coordinates the viewer shows and takes: [{key, label (for the menu),
        name (for the lines that show them), note, matrix (its voxels to the space)}]: the magnet through its qform; through its sform,
        named canonical when the sform places it in the canonical anatomy (its canonical space, as mriAlignToCanonical sets it), else
        magnet; canonical, when that is not its sform; and FreeSurfer's Talairach space (MNI305) when it is given (spaces)."""
        spaces = []
        if self.qform is not None:
            spaces.append({"key": "qform", "label": "Magnet (qform)", "name": "magnet", "note": "mm in the magnet, through the qform", "matrix": self.qform})
        canonical = self.spaces.get("canonical")
        if self.sform is not None and self.sformCode > 0:
            sformCanonical = canonical is not None and np.allclose(self.sform, canonical, atol=1e-3)
            spaces.append({"key": "sform", "label": "Canonical (sform)" if sformCanonical else "Magnet (sform)", "name": "canonical" if sformCanonical else "magnet",
                           "note": "mm in the canonical anatomy, through the sform" if sformCanonical else "mm in the magnet, through the sform", "matrix": self.sform})
            if sformCanonical: canonical = None
        if canonical is not None:
            spaces.append({"key": "canonical", "label": "Canonical", "name": "canonical", "note": "mm in the canonical anatomy", "matrix": canonical})
        if self.spaces.get("talairach") is not None:
            spaces.append({"key": "talairach", "label": "Talairach (MNI305)", "name": "talairach",
                           "note": "mm in FreeSurfer's Talairach space (MNI305), through its talairach.xfm", "matrix": self.spaces["talairach"]})
        if not spaces:
            spaces.append({"key": "voxel", "label": "Voxel axes (mm)", "name": "position", "note": "mm along the voxel axes (no qform or sform)", "matrix": self.transform()[0]})
        return spaces

    # =====================================================================
    def worldToVoxel(self, world, clip=True):
        """The voxel nearest a world point; None if it falls outside the volume and clip is False."""
        matrix = self.transform()[0]
        try:
            voxel = np.linalg.solve(matrix, np.array(list(world[:3]) + [1.0]))[:3]
        except np.linalg.LinAlgError:
            return None
        voxel = np.rint(voxel).astype(int)
        inside = all(0 <= voxel[k] < self.shape3[k] for k in range(3))
        if not inside and not clip: return None
        return [int(min(max(voxel[k], 0), self.shape3[k] - 1)) for k in range(3)]


# =========================================================================
def _stripNifti(name):
    """A file name without its .nii, .nii.gz or .img extension."""
    for extension in (".nii.gz", ".nii", ".img", ".hdr", ".mgz"):
        if name.lower().endswith(extension): return name[: -len(extension)]
    return name


###########################################################################
# Images: colormaps and contrast
###########################################################################
COLORMAPS = ("gray", "bone", "hot", "viridis", "inferno", "magma", "jet", "coolwarm")
# the colormaps an overlay can be drawn in (the overlays dialog): sequential, diverging, cyclic and categorical ones
OVERLAY_COLORMAPS = ("hot", "jet", "viridis", "inferno", "magma", "plasma", "cividis", "gray", "bone", "coolwarm", "RdBu_r", "twilight", "hsv", "tab10", "tab20")
_colorTables = {}


# =========================================================================
def _colorTable(name):
    """A 256-entry Qt color table for a matplotlib colormap."""
    table = _colorTables.get(name)
    if table is None:
        from matplotlib import colormaps
        colors = (colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255).round().astype(int)
        table = _colorTables[name] = [qRgb(int(r), int(g), int(b)) for r, g, b in colors]
    return table


# =========================================================================
def _toImage(plane, window, colormap="gray", gamma=1.0):
    """An indexed QImage of a 2D array, scaled through window (lo, hi) and gamma into a colormap; NaN shows as the colormap's bottom."""
    lo, hi = window
    scaled = (np.asarray(plane, dtype=np.float32) - lo) / max(hi - lo, 1e-12)
    scaled = np.clip(np.nan_to_num(scaled, nan=0.0), 0.0, 1.0)
    if gamma != 1.0: scaled = scaled ** gamma
    indices = np.ascontiguousarray((scaled * 255).round().astype(np.uint8))
    height, width = indices.shape
    image = QImage(indices.data, width, height, indices.strides[0], QImage.Format_Indexed8).copy()
    image.setColorTable(_colorTable(colormap))
    return image


# =========================================================================
def _toOverlayImage(plane, window, colormap="hot", alpha=0.6):
    """An ARGB QImage of a 2D array in a colormap (values beyond window take its end colors), with opacity alpha (1: the overlay alone), transparent where it is NaN (outside the overlaid volume)."""
    from matplotlib import colormaps
    lo, hi = window
    finite = np.isfinite(plane)
    scaled = np.clip((np.nan_to_num(plane) - lo) / max(hi - lo, 1e-12), 0, 1)
    rgba = (colormaps[colormap](scaled) * 255).round().astype(np.uint8)
    rgba[..., 3] = np.where(finite, np.round(255 * alpha), 0).astype(np.uint8)
    # Qt's ARGB32 is BGRA in memory on little-endian machines
    bgra = np.ascontiguousarray(rgba[..., [2, 1, 0, 3]])
    height, width = plane.shape
    return QImage(bgra.data, width, height, bgra.strides[0], QImage.Format_ARGB32).copy()


# =========================================================================
def _withOverlay(image, overlay):
    """An image with an overlay (from _toOverlayImage, the same size) drawn over it, or the image itself when overlay is None."""
    if overlay is None: return image
    combined = image.convertToFormat(QImage.Format_ARGB32_Premultiplied)
    painter = QPainter(combined)
    painter.drawImage(0, 0, overlay)
    painter.end()
    return combined


# =========================================================================
def _segmentPath(segments):
    """A QPainterPath of separate line segments ((n, 4): x0, y0, x1, y1), built in one step from its stream form (as pyqtgraph does),
    much faster than adding thousands of lines one at a time."""
    import struct
    segments = np.asarray(segments, dtype=float).reshape(-1, 4)
    elements = np.empty(2 * len(segments), dtype=[("kind", ">i4"), ("x", ">f8"), ("y", ">f8")])
    # move to each segment's start (0), then draw a line to its end (1)
    elements["kind"][0::2], elements["kind"][1::2] = 0, 1
    elements["x"][0::2], elements["y"][0::2], elements["x"][1::2], elements["y"][1::2] = segments[:, 0], segments[:, 1], segments[:, 2], segments[:, 3]
    # QDataStream's form of a path: the element count, the elements, then where the last subpath starts and the fill rule
    path = QPainterPath()
    QDataStream(QByteArray(struct.pack(">i", len(elements)) + elements.tobytes() + struct.pack(">ii", 0, 0))) >> path
    return path


# =========================================================================
def _steadyNumbers(widget):
    """Draw a widget's digits all the same width (tabular figures), so its numbers stay in place as they change."""
    font = QFont(widget.font())
    try:
        font.setFeature(QFont.Tag("tnum"), 1)
    except (AttributeError, TypeError):
        font.setStyleHint(QFont.Monospace)
    widget.setFont(font)
    return widget


###########################################################################
# Display widgets
###########################################################################
class _pglSliceView(QWidget):
    """One 2D view: a slice image drawn at its voxels' aspect ratio, with crosshairs and orientation letters.

    Left click or drag picks a point; hovering reports the voxel under the
    pointer; the scroll wheel steps the slice; right drag changes contrast
    (horizontal: width, vertical: level); double click reports the point
    (column, row; None beside the image), whose voxel's time series the
    viewer shows.
    """
    picked = Signal(str, float, float)
    hovered = Signal(str, object)
    stepped = Signal(str, int)
    windowDragged = Signal(float, float)
    doubleClicked = Signal(str, object)
    MARGIN, TITLE = 16, 20

    # =====================================================================
    def __init__(self, view):
        super().__init__()
        self.view = view
        self.image = None
        self.pixelSize = (1.0, 1.0)
        self.cursor = None
        self.letters = ("", "", "", "")
        self.title, self.detail = "", ""
        # surface outlines drawn over the image: [(color, QPainterPath in image pixels)] (pglVolumeViewer.surfaceOutlines)
        self.outlines = []
        self.showCrosshair = True
        self.active = False
        self.dragButton = None
        self.lastPos = None
        self.wheelAccumulator = 0
        self.setMouseTracking(True)
        self.setMinimumSize(140, 140)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    # =====================================================================
    def setContent(self, image, pixelSize, cursor, letters, title, detail, outlines=None):
        self.image, self.pixelSize, self.cursor, self.letters, self.title, self.detail = image, pixelSize, cursor, letters, title, detail
        self.outlines = list(outlines or [])
        self.update()

    # =====================================================================
    def imageRect(self):
        """Where the image is drawn: as large as fits, at the voxels' aspect ratio."""
        if self.image is None: return QRectF()
        area = QRectF(self.MARGIN, self.TITLE + self.MARGIN - 4, self.width() - 2 * self.MARGIN, self.height() - self.TITLE - 2 * self.MARGIN + 4)
        width = self.image.width() * self.pixelSize[0]
        height = self.image.height() * self.pixelSize[1]
        if width <= 0 or height <= 0 or area.width() <= 0 or area.height() <= 0: return QRectF()
        scale = min(area.width() / width, area.height() / height)
        drawWidth, drawHeight = width * scale, height * scale
        return QRectF(area.center().x() - drawWidth / 2, area.center().y() - drawHeight / 2, drawWidth, drawHeight)

    # =====================================================================
    def toPixel(self, position, clamp=False):
        """The image (column, row) under a widget position, or None outside the image."""
        rect = self.imageRect()
        if rect.isEmpty(): return None
        col = (position.x() - rect.left()) / rect.width() * self.image.width()
        row = (position.y() - rect.top()) / rect.height() * self.image.height()
        inside = 0 <= col < self.image.width() and 0 <= row < self.image.height()
        if not inside and not clamp: return None
        return min(max(col, 0), self.image.width() - 1e-3), min(max(row, 0), self.image.height() - 1e-3)

    # =====================================================================
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111214"))
        if self.active: painter.setPen(QPen(QColor("#4a8cff"), 1)); painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        font = QFont(painter.font()); font.setPixelSize(_pglTextSize(12))
        painter.setFont(font)
        painter.setPen(QColor("#eaecef"))
        painter.drawText(QRectF(8, 2, self.width() - 16, self.TITLE), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        painter.setPen(QColor("#9aa0a6"))
        painter.drawText(QRectF(8, 2, self.width() - 16, self.TITLE), Qt.AlignRight | Qt.AlignVCenter, self.detail)
        rect = self.imageRect()
        if self.image is None or rect.isEmpty(): return
        painter.drawImage(rect, self.image)
        # surface outlines, in image pixels scaled onto the image, one screen pixel wide whatever the zoom
        if self.outlines:
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setTransform(QTransform(rect.width() / self.image.width(), 0, 0, rect.height() / self.image.height(), rect.left(), rect.top()))
            painter.setClipRect(QRectF(0, 0, self.image.width(), self.image.height()))
            painter.setBrush(Qt.NoBrush)
            for color, path in self.outlines:
                pen = QPen(color, 1.25); pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawPath(path)
            painter.restore()
        # crosshairs through the cursor voxel's center
        if self.showCrosshair and self.cursor is not None:
            x = rect.left() + (self.cursor[0] + 0.5) / self.image.width() * rect.width()
            y = rect.top() + (self.cursor[1] + 0.5) / self.image.height() * rect.height()
            painter.setRenderHint(QPainter.Antialiasing, False)
            painter.setPen(QPen(QColor(80, 220, 255, 150), 1))
            gap = 6
            painter.drawLine(QPointF(rect.left(), y), QPointF(x - gap, y)); painter.drawLine(QPointF(x + gap, y), QPointF(rect.right(), y))
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, y - gap)); painter.drawLine(QPointF(x, y + gap), QPointF(x, rect.bottom()))
        # orientation letters at the middle of each edge
        font.setBold(True); painter.setFont(font)
        painter.setPen(QColor("#f0c674"))
        left, right, top, bottom = self.letters
        painter.drawText(QRectF(rect.left() - self.MARGIN, rect.center().y() - 8, self.MARGIN - 2, 16), Qt.AlignRight | Qt.AlignVCenter, left)
        painter.drawText(QRectF(rect.right() + 2, rect.center().y() - 8, self.MARGIN, 16), Qt.AlignLeft | Qt.AlignVCenter, right)
        painter.drawText(QRectF(rect.center().x() - 10, rect.top() - self.MARGIN + 1, 20, self.MARGIN - 2), Qt.AlignCenter, top)
        painter.drawText(QRectF(rect.center().x() - 10, rect.bottom() + 1, 20, self.MARGIN - 2), Qt.AlignCenter, bottom)

    # =====================================================================
    def mousePressEvent(self, event):
        self.dragButton, self.lastPos = event.button(), event.position()
        if event.button() == Qt.LeftButton:
            pixel = self.toPixel(event.position())
            if pixel is not None: self.picked.emit(self.view, *pixel)

    # =====================================================================
    def mouseMoveEvent(self, event):
        if self.dragButton == Qt.LeftButton:
            pixel = self.toPixel(event.position(), clamp=True)
            if pixel is not None: self.picked.emit(self.view, *pixel)
        elif self.dragButton == Qt.RightButton and self.lastPos is not None:
            delta = event.position() - self.lastPos
            self.lastPos = event.position()
            self.windowDragged.emit(delta.x() / max(self.width(), 1), delta.y() / max(self.height(), 1))
        else:
            self.hovered.emit(self.view, self.toPixel(event.position()))

    # =====================================================================
    def mouseReleaseEvent(self, event):
        self.dragButton, self.lastPos = None, None

    # =====================================================================
    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton: self.doubleClicked.emit(self.view, self.toPixel(event.position()))

    # =====================================================================
    def leaveEvent(self, event):
        self.hovered.emit(self.view, None)

    # =====================================================================
    def wheelEvent(self, event):
        # one slice per notch (120 units); trackpads send smaller steps that add up
        self.wheelAccumulator += event.angleDelta().y()
        steps = int(self.wheelAccumulator / 120)
        if steps:
            self.wheelAccumulator -= steps * 120
            self.stepped.emit(self.view, steps)
        event.accept()

    # =====================================================================
    def contextMenuEvent(self, event):
        event.accept()  # right drag adjusts contrast


class _pgl3DCamera:
    """What the 3D views share: the angle, zoom and position (drag to rotate, right drag, middle drag or shift drag to move, scroll to
    zoom, double click to reset), where a point of the box
    (mm, R, A and S increasing) lands on the screen, and the title, box, crosshairs and letters drawn over what the view shows."""
    DEFAULT_VIEW = (-35.0, 25.0)
    # the zoom it starts at, and returns to on a reset
    DEFAULT_ZOOM = 1.0

    # =====================================================================
    def initCamera(self):
        self.planes = {}
        self.extent = (1.0, 1.0, 1.0)
        self.cursorMM = (0.5, 0.5, 0.5)
        self.azimuth, self.elevation = self.DEFAULT_VIEW
        self.zoom = self.DEFAULT_ZOOM
        # how far the picture is moved from the middle of the view (pixels, right and down)
        self.pan = QPointF(0, 0)
        self.showCrosshair = True
        # whether its axes are drawn: the bounding box (where showBox has it) and R, A and S at the positive end of each axis (the
        # crosshair lines follow showCrosshair alone)
        self.showAxes = True
        # how opaque the planes are drawn (1: opaque)
        self.planeAlpha = 1.0
        self.title = "3D"
        self.lastPos, self.dragMode = None, None
        self.setMinimumSize(180, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    # =====================================================================
    def setContent(self, planes, extent, cursorMM, title="3D", alpha=1.0):
        """planes: {view: (image, corners, split)}: corners are the 3D points (mm) of the image's top-left, top-right,
        bottom-right and bottom-left; split is the image (column, row) where the other two planes cross it. alpha: how opaque the
        planes are drawn (0.05 to 1)."""
        self.planes, self.extent, self.cursorMM, self.title = planes, extent, cursorMM, title
        self.planeAlpha = min(max(float(alpha), 0.05), 1.0)
        self.update()

    # =====================================================================
    def setView(self, azimuth, elevation):
        self.azimuth, self.elevation = float(azimuth), float(min(max(elevation, -90.0), 90.0))
        self.update()

    # =====================================================================
    def rotation(self):
        """The 3x3 rotation of the view: azimuth about S, then elevation; after it x runs right, y away from the viewer and z up."""
        a, e = math.radians(self.azimuth), math.radians(self.elevation)
        turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        tilt = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
        return tilt @ turn

    # =====================================================================
    def screenScale(self):
        """Pixels per millimeter: the box's diagonal fills 80% of the view at zoom 1."""
        return self.zoom * 0.8 * min(self.width(), self.height() - 20) / max(np.linalg.norm(self.extent), 1e-6)

    # =====================================================================
    def project(self, point):
        """Screen (x, y) and depth of a 3D point (mm): rotate about the box's center (rotation()), then view from the front."""
        x, y, z = self.rotation() @ (np.array(point, dtype=float) - np.array(self.extent) / 2)
        scale = self.screenScale()
        return QPointF(self.width() / 2 + self.pan.x() + x * scale, 10 + (self.height() - 10) / 2 + self.pan.y() - z * scale), y

    # =====================================================================
    def paintTitle(self, painter):
        font = QFont(painter.font()); font.setPixelSize(_pglTextSize(12)); painter.setFont(font)
        painter.setPen(QColor("#eaecef"))
        painter.drawText(QRectF(8, 2, self.width() - 16, 20), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        painter.setPen(QColor("#9aa0a6"))
        painter.drawText(QRectF(8, 2, self.width() - 16, 20), Qt.AlignRight | Qt.AlignVCenter, f"rotate {self.azimuth:.0f}°  tilt {self.elevation:.0f}°")

    # =====================================================================
    def paintBox(self, painter):
        """The axes (showAxes): the bounding box (unless showBox is off) and R, A and S at the positive end of each axis; and the lines
        where the planes cross (showCrosshair)."""
        painter.setRenderHint(QPainter.Antialiasing, True)
        ex, ey, ez = self.extent
        boxCorners = [(x, y, z) for x in (0, ex) for y in (0, ey) for z in (0, ez)]
        painter.setPen(QPen(QColor(150, 155, 165, 110), 1))
        for i, a in enumerate(boxCorners if self.showAxes and getattr(self, "showBox", True) else []):
            for b in boxCorners[i + 1:]:
                if sum(1 for u, v in zip(a, b) if u != v) == 1: painter.drawLine(self.project(a)[0], self.project(b)[0])
        if self.showCrosshair:
            cx, cy, cz = self.cursorMM
            painter.setPen(QPen(QColor(80, 220, 255, 170), 1))
            for a, b in (((0, cy, cz), (ex, cy, cz)), ((cx, 0, cz), (cx, ey, cz)), ((cx, cy, 0), (cx, cy, ez))):
                painter.drawLine(self.project(a)[0], self.project(b)[0])
        if not self.showAxes: return
        font = QFont(painter.font()); font.setPixelSize(_pglTextSize(12)); font.setBold(True); painter.setFont(font); painter.setPen(QColor("#f0c674"))
        for letter, point in (("R", (ex * 1.08, ey / 2, ez / 2)), ("A", (ex / 2, ey * 1.08, ez / 2)), ("S", (ex / 2, ey / 2, ez * 1.08))):
            position = self.project(point)[0]
            painter.drawText(QRectF(position.x() - 10, position.y() - 8, 20, 16), Qt.AlignCenter, letter)

    # =====================================================================
    def mousePressEvent(self, event):
        self.lastPos = event.position()
        # left drag turns it; right or middle drag, or shift with the left, moves it
        moving = event.button() in (Qt.RightButton, Qt.MiddleButton) or (event.button() == Qt.LeftButton and event.modifiers() & Qt.ShiftModifier)
        self.dragMode = "move" if moving else "turn" if event.button() == Qt.LeftButton else None

    # =====================================================================
    def mouseMoveEvent(self, event):
        if self.lastPos is None or self.dragMode is None: return
        delta = event.position() - self.lastPos
        self.lastPos = event.position()
        if self.dragMode == "move":
            self.pan += delta
            self.update()
            return
        # the near side follows the mouse: dragging right turns it right (a larger azimuth), dragging down tips it down
        self.setView(self.azimuth + delta.x() * 0.5, self.elevation + delta.y() * 0.5)
        self.rotated.emit(self.azimuth, self.elevation)

    # =====================================================================
    def mouseReleaseEvent(self, event):
        self.lastPos, self.dragMode = None, None

    # =====================================================================
    def contextMenuEvent(self, event):
        event.accept()  # right drag moves the view

    # =====================================================================
    def resetView(self):
        """Back to the default angle, zoom and position."""
        self.zoom = self.DEFAULT_ZOOM
        self.pan = QPointF(0, 0)
        self.setView(*self.DEFAULT_VIEW)
        self.rotated.emit(self.azimuth, self.elevation)

    # =====================================================================
    def mouseDoubleClickEvent(self, event):
        self.resetView()

    # =====================================================================
    def wheelEvent(self, event):
        self.zoom = min(max(self.zoom * (1.0015 ** event.angleDelta().y()), 0.3), 6.0)
        self.update()
        event.accept()


class _pgl3DView(_pgl3DCamera, QWidget):
    """The three orthogonal planes through the cursor, drawn crossing in 3D (as mrLoadRet's 3D view), with QPainter: for when OpenGL
    is not available (_pgl3DGLView draws the surfaces too).

    Drag to rotate, right drag (or middle or shift drag) to move, scroll to zoom, double click to reset the view. Each
    plane is split into four pieces where the others cross it, and the
    pieces are drawn from back to front.
    """
    rotated = Signal(float, float)
    drawsSurfaces = False

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.initCamera()

    # =====================================================================
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111214"))
        self.paintTitle(painter)
        # with no planes, only the axes (and crosshairs)
        if not self.planes:
            self.paintBox(painter)
            return
        painter.setRenderHint(QPainter.Antialiasing, True)
        pieces = []
        for view, (image, corners, split) in self.planes.items():
            topLeft, topRight, bottomRight, bottomLeft = (np.array(c, dtype=float) for c in corners)
            width, height = image.width(), image.height()
            cols = sorted({0.0, min(max(split[0], 0.0), width), float(width)})
            rows = sorted({0.0, min(max(split[1], 0.0), height), float(height)})

            def point(col, row):
                return topLeft + (col / width) * (topRight - topLeft) + (row / height) * (bottomLeft - topLeft)
            for c0, c1 in zip(cols[:-1], cols[1:]):
                for r0, r1 in zip(rows[:-1], rows[1:]):
                    if c1 - c0 < 1e-6 or r1 - r0 < 1e-6: continue
                    quad = [point(c0, r0), point(c1, r0), point(c1, r1), point(c0, r1)]
                    projected = [self.project(q) for q in quad]
                    depth = self.project(sum(quad) / 4)[1]
                    pieces.append((depth, image, QRectF(c0, r0, c1 - c0, r1 - r0), [p for p, _ in projected]))
        # farthest first (larger depth is farther from the viewer), each as opaque as the planes are
        painter.setOpacity(self.planeAlpha)
        for depth, image, source, corners in sorted(pieces, key=lambda piece: -piece[0]):
            transform = QTransform()
            sourceQuad = QPolygonF([source.topLeft(), source.topRight(), source.bottomRight(), source.bottomLeft()])
            if not QTransform.quadToQuad(sourceQuad, QPolygonF(corners), transform): continue
            painter.setTransform(transform)
            painter.drawImage(source, image, source)
        painter.setOpacity(1.0)
        painter.resetTransform()
        self.paintBox(painter)


# =========================================================================
def _openGLFormat(samples=4):
    """The OpenGL the 3D view asks for: 4.1 core (as macOS offers), a depth buffer, and (samples) multisampling for smooth edges."""
    from PySide6.QtGui import QSurfaceFormat
    surfaceFormat = QSurfaceFormat()
    surfaceFormat.setVersion(4, 1); surfaceFormat.setProfile(QSurfaceFormat.CoreProfile)
    surfaceFormat.setDepthBufferSize(24); surfaceFormat.setSamples(samples)
    return surfaceFormat


# =========================================================================
def _openGLAvailable():
    """Whether this display can make the OpenGL context _pgl3DGLView needs (not, e.g., Qt's offscreen platform)."""
    try:
        from PySide6.QtGui import QGuiApplication, QOpenGLContext
        if QGuiApplication.platformName() in ("offscreen", "minimal"): return False
        context = QOpenGLContext()
        context.setFormat(_openGLFormat())
        return bool(context.create()) and context.format().majorVersion() >= 3 and _glDrawElements() is not None
    except Exception:
        return False


# =========================================================================
_glDrawElementsFunction = []


def _glDrawElements():
    """OpenGL's glDrawElements, called directly (PySide6's binding refuses an offset into the bound index buffer); None if it cannot be found.
    It is in every platform's OpenGL library, as it has been part of OpenGL since 1.1."""
    if not _glDrawElementsFunction:
        import ctypes, ctypes.util, sys
        function = None
        try:
            if sys.platform == "darwin": library = ctypes.CDLL("/System/Library/Frameworks/OpenGL.framework/OpenGL")
            elif sys.platform == "win32": library = ctypes.WinDLL("opengl32")
            else: library = ctypes.CDLL(ctypes.util.find_library("GL") or "libGL.so.1")
            function = library.glDrawElements
            function.argtypes, function.restype = [ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p], None
        except (OSError, AttributeError):
            function = None
        _glDrawElementsFunction.append(function)
    return _glDrawElementsFunction[0]


class _pgl3DGLView(_pgl3DCamera, QOpenGLWidget):
    """The 3D view with OpenGL: the planes through the cursor and the canonical anatomy's surfaces, hidden behind one another where
    they are, so the surfaces pass through the planes (as mrLoadRet's 3D view and mrSurfViewer).

    Drag to rotate, right drag (or middle or shift drag) to move, scroll to zoom, double click to reset the view. Each
    surface is sent to the graphics card once (its vertices, normals and
    shading, and its triangles), in the canonical anatomy's space; the scan
    shown places it in the box with canonical2box, so moving the cursor or
    turning the view only redraws.
    """
    rotated = Signal(float, float)
    drawsSurfaces = True
    # whether it draws the scan's box around what it shows (the surface view does not: only the letters)
    showBox = True
    GL_TRIANGLES, GL_TRIANGLE_FAN, GL_FLOAT, GL_UNSIGNED_INT, GL_DEPTH_TEST = 0x0004, 0x0006, 0x1406, 0x1405, 0x0B71
    GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_LINES, GL_POLYGON_OFFSET_FILL = 0x4000, 0x0100, 0x0001, 0x8037
    GL_BLEND, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_LESS, GL_LEQUAL = 0x0BE2, 0x0302, 0x0303, 0x0201, 0x0203
    SURFACE_SHADERS = ("""#version 410 core
        layout(location = 0) in vec3 position;
        layout(location = 1) in vec3 normal;
        layout(location = 2) in float shade;
        layout(location = 3) in vec3 vertexColor;
        uniform mat4 canonical2clip;
        uniform mat4 normal2view;
        uniform vec3 color;
        // each vertex's own color (e.g. the ROIs or the overlay on it) instead of the surface's, and how opaque the surface is
        uniform int useVertexColors;
        uniform float alpha;
        out vec4 shaded;
        void main() {
            gl_Position = canonical2clip * vec4(position, 1.0);
            // a light at the viewer: brightest facing it (y runs away from the viewer), lit on either side
            vec3 facing = normalize((normal2view * vec4(normal, 0.0)).xyz);
            // the sulci darkened in the surface's color; vertex colors have it in their base already (vertexColors), so an overlay or
            // ROI laid over it at full opacity shows its own color
            vec3 base = useVertexColors != 0 ? vertexColor : color * shade;
            shaded = vec4(base * (0.3 + 0.7 * abs(facing.y)), alpha);
        }""", """#version 410 core
        in vec4 shaded;
        out vec4 fragment;
        void main() { fragment = shaded; }""")
    PLANE_SHADERS = ("""#version 410 core
        layout(location = 0) in vec3 position;
        layout(location = 1) in vec2 corner;
        uniform mat4 box2clip;
        out vec2 imagePoint;
        void main() { gl_Position = box2clip * vec4(position, 1.0); imagePoint = corner; }""", """#version 410 core
        in vec2 imagePoint;
        uniform sampler2D image;
        uniform float alpha;
        out vec4 fragment;
        void main() { vec4 color = texture(image, imagePoint); fragment = vec4(color.rgb, color.a * alpha); }""")
    LINE_SHADERS = ("""#version 410 core
        layout(location = 0) in vec3 position;
        uniform mat4 box2clip;
        void main() { gl_Position = box2clip * vec4(position, 1.0); }""", """#version 410 core
        uniform vec3 color;
        uniform float alpha;
        out vec4 fragment;
        void main() { fragment = vec4(color, alpha); }""")

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.initCamera()
        self.setFormat(_openGLFormat())
        # the surfaces ({key: {vertices (canonical), faces, curvature, color}}), those drawn, the transform placing them in the box, how
        # opaque they are drawn, and each one's vertex colors ((n, 3), 0 to 1) when it is colored by vertex (setSurfaceColors)
        self.surfaces, self.surfacesShown, self.canonical2box, self.surfaceAlpha, self.surfaceColors, self.shownColors = {}, [], None, 1.0, {}, {}
        # where the surfaces cross the planes: [(color, (2n, 3) segment ends in box mm)], and how opaque they are drawn
        self.outlines, self.outlineAlpha = [], 1.0
        self._surfaceBuffers, self._planeTextures, self._programs = {}, {}, None

    # =====================================================================
    def setSurfaces(self, surfaces):
        """The surfaces the view can draw: {key: {vertices ((n, 3), canonical mm), faces ((m, 3)), curvature ((n,) or None), color ("#rrggbb")}}."""
        self.surfaces = dict(surfaces)
        self._surfaceBuffers = {}
        self.update()

    # =====================================================================
    def setSurface(self, key, surface):
        """Add or replace one surface (as setSurfaces takes them). One already on the graphics card with the same triangles (e.g. the
        mid-cortical surface at another depth) has its vertices rewritten in place; another is sent when next drawn."""
        previous = self.surfaces.get(key)
        self.surfaces[key] = surface
        found = self._surfaceBuffers.get(key)
        if found is not None and self._programs:
            self.makeCurrent()
            array, vertexBuffer, indexBuffer, count, colorBuffer = found
            if previous is not None and previous["faces"] is surface["faces"]:
                interleaved = self.vertexData(surface)
                vertexBuffer.bind(); vertexBuffer.write(0, interleaved.tobytes(), interleaved.nbytes); vertexBuffer.release()
            else:
                array.destroy(); vertexBuffer.destroy(); indexBuffer.destroy(); colorBuffer.destroy()
                del self._surfaceBuffers[key]
            self.doneCurrent()
        self.update()

    # =====================================================================
    def showSurfaces(self, keys, canonical2box, alpha=1.0, colors=None):
        """Draw the surfaces keys (of setSurfaces) placed in the box by canonical2box (4x4: canonical mm to box mm), or none (keys empty or
        canonical2box None), alpha opaque (1: solid; below, the nearest surface is drawn over what is behind it), each in its color
        ("#rrggbb" in colors, else the one setSurfaces gave it)."""
        self.surfacesShown = [key for key in keys if key in self.surfaces] if canonical2box is not None else []
        self.shownColors = dict(colors or {})
        self.canonical2box = None if canonical2box is None else np.asarray(canonical2box, dtype=float)
        self.surfaceAlpha = min(max(float(alpha), 0.0), 1.0)
        self.update()

    # =====================================================================
    def setSurfaceColors(self, key, colors):
        """Color a surface by vertex: colors (n, 3), 0 to 1, one per vertex; or None for the surface's own color."""
        colors = None if colors is None else np.ascontiguousarray(np.asarray(colors, dtype=np.float32).reshape(-1, 3))
        self.surfaceColors[key] = colors
        found = self._surfaceBuffers.get(key)
        if found is not None and colors is not None and self._programs and key in self.surfaces and len(colors) == len(self.surfaces[key]["vertices"]):
            self.makeCurrent()
            found[4].bind(); found[4].write(0, colors.tobytes(), colors.nbytes); found[4].release()
            self.doneCurrent()
        self.update()

    # =====================================================================
    def setOutlines(self, outlines, alpha=1.0):
        """Draw where the surfaces cross the planes: [(color ("#rrggbb" or QColor), (n, 2, 3) segments in box mm)], or [] for none, alpha opaque."""
        self.outlines = [(color, np.ascontiguousarray(np.asarray(segments, dtype=np.float32).reshape(-1, 3))) for color, segments in outlines if len(segments)]
        self.outlineAlpha = min(max(float(alpha), 0.0), 1.0)
        self.update()

    # =====================================================================
    def initializeGL(self):
        from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram, QOpenGLVertexArrayObject, QOpenGLBuffer
        # a new context (e.g. the view moved to another window) has none of the old buffers
        self._surfaceBuffers, self._planeTextures = {}, {}
        self._programs = {}
        self.context().aboutToBeDestroyed.connect(self.releaseGL, Qt.DirectConnection)
        for name, (vertexSource, fragmentSource) in (("surface", self.SURFACE_SHADERS), ("plane", self.PLANE_SHADERS), ("line", self.LINE_SHADERS)):
            program = QOpenGLShaderProgram(self)
            program.addShaderFromSourceCode(QOpenGLShader.Vertex, vertexSource)
            program.addShaderFromSourceCode(QOpenGLShader.Fragment, fragmentSource)
            if not program.link(): pglMessages.warning(f"The 3D view's {name} shader did not compile: {program.log()}", level=1)
            self._programs[name] = program
        # the planes: four corners each (position, image corner), rewritten as the cursor moves
        self._planeArray = QOpenGLVertexArrayObject(self); self._planeArray.create(); self._planeArray.bind()
        self._planeBuffer = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer); self._planeBuffer.create(); self._planeBuffer.bind()
        self._planeBuffer.setUsagePattern(QOpenGLBuffer.DynamicDraw)
        self._planeBuffer.allocate(4 * 5 * 4)
        # (the program's setAttributeBuffer: PySide6's glVertexAttribPointer refuses an offset into the bound buffer)
        for location, (count, offset) in enumerate(((3, 0), (2, 12))):
            self._programs["plane"].enableAttributeArray(location); self._programs["plane"].setAttributeBuffer(location, self.GL_FLOAT, offset, count, 20)
        self._planeArray.release()
        # the outlines on the planes: segment ends, rewritten as the cursor moves (the buffer grows as needed)
        self._lineArray = QOpenGLVertexArrayObject(self); self._lineArray.create(); self._lineArray.bind()
        self._lineBuffer = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer); self._lineBuffer.create(); self._lineBuffer.bind()
        self._lineBuffer.setUsagePattern(QOpenGLBuffer.DynamicDraw)
        self._lineBuffer.allocate(1 << 20)
        self._programs["line"].enableAttributeArray(0); self._programs["line"].setAttributeBuffer(0, self.GL_FLOAT, 0, 3, 12)
        self._lineArray.release()

    # =====================================================================
    def releaseGL(self):
        """Free the textures and buffers while their context still exists (it is going away)."""
        self.makeCurrent()
        for _, texture in self._planeTextures.values(): texture.destroy()
        for array, vertexBuffer, indexBuffer, _, colorBuffer in self._surfaceBuffers.values(): array.destroy(); vertexBuffer.destroy(); indexBuffer.destroy(); colorBuffer.destroy()
        if self._programs: self._planeArray.destroy(); self._planeBuffer.destroy(); self._lineArray.destroy(); self._lineBuffer.destroy()
        self._surfaceBuffers, self._planeTextures, self._programs = {}, {}, None
        self.doneCurrent()

    # =====================================================================
    def box2clip(self):
        """The 4x4 matrix from box mm to OpenGL's clip space: rotation() about the box's center, scaled as project() places points on the screen."""
        width, height = max(self.width(), 1), max(self.height(), 1)
        scale = self.screenScale()
        toView = np.eye(4)
        toView[:3, :3] = self.rotation()
        toView[:3, 3] = -self.rotation() @ (np.array(self.extent) / 2)
        # x across, z up (10 pixels lower, under the title), and y into the screen as depth, with room for surfaces beyond the box
        depth = 2 * (np.linalg.norm(self.extent) + 300.0)
        toClip = np.array([[2 * scale / width, 0, 0, 2 * self.pan.x() / width], [0, 0, 2 * scale / height, (-10.0 - 2 * self.pan.y()) / height], [0, 1 / depth, 0, 0], [0, 0, 0, 1]])
        return toClip @ toView

    # =====================================================================
    @staticmethod
    def _matrix(array):
        from PySide6.QtGui import QMatrix4x4
        return QMatrix4x4(*[float(value) for value in np.asarray(array, dtype=float).ravel()])

    # =====================================================================
    @staticmethod
    def curvatureShade(curvature, nVertices):
        """How bright the surface's color is at each vertex ((n,)): sulci (positive curvature) darker, as FreeSurfer's binary curvature;
        all 1 without its curvature."""
        return np.where(np.asarray(curvature) > 0, 0.62, 1.0) if curvature is not None else np.ones(nVertices)

    # =====================================================================
    @staticmethod
    def vertexData(surface):
        """A surface's vertices as the surface shader reads them: (n, 7) float32 rows of position, normal and shade."""
        vertices = np.asarray(surface["vertices"], dtype=np.float64)
        faces = np.asarray(surface["faces"], dtype=np.int64)
        # each vertex's normal: the sum of its triangles' (area-weighted) normals
        faceNormals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
        normals = np.stack([np.bincount(faces.ravel(), weights=np.repeat(faceNormals[:, axis], 3), minlength=len(vertices)) for axis in range(3)], axis=1)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        shade = _pgl3DGLView.curvatureShade(surface.get("curvature"), len(vertices))
        return np.ascontiguousarray(np.hstack([vertices, normals, shade[:, None]]).astype(np.float32))

    # =====================================================================
    def surfaceBuffers(self, key):
        """A surface's buffers on the graphics card (made the first time it is drawn): its vertex array, vertex buffer, index buffer, how many
        indices it draws, and its vertex colors' buffer (setSurfaceColors)."""
        from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLVertexArrayObject
        found = self._surfaceBuffers.get(key)
        if found is not None: return found
        surface = self.surfaces[key]
        interleaved = self.vertexData(surface)
        indices = np.ascontiguousarray(np.asarray(surface["faces"]).astype(np.uint32))
        array = QOpenGLVertexArrayObject(self); array.create(); array.bind()
        vertexBuffer = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer); vertexBuffer.create(); vertexBuffer.bind()
        vertexBuffer.allocate(interleaved.tobytes(), interleaved.nbytes)
        program = self._programs["surface"]
        for location, (count, offset) in enumerate(((3, 0), (3, 12), (1, 24))):
            program.enableAttributeArray(location); program.setAttributeBuffer(location, self.GL_FLOAT, offset, count, 28)
        # its vertex colors (read only while it is colored by vertex), in a buffer of their own, rewritten when they change
        colors = self.surfaceColors.get(key)
        if colors is None or len(colors) * 7 != interleaved.size: colors = np.zeros((interleaved.size // 7, 3), dtype=np.float32)
        colorBuffer = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer); colorBuffer.create(); colorBuffer.bind()
        colorBuffer.allocate(colors.tobytes(), colors.nbytes)
        program.enableAttributeArray(3); program.setAttributeBuffer(3, self.GL_FLOAT, 0, 3, 12)
        indexBuffer = QOpenGLBuffer(QOpenGLBuffer.IndexBuffer); indexBuffer.create(); indexBuffer.bind()
        indexBuffer.allocate(indices.tobytes(), indices.nbytes)
        array.release()
        found = self._surfaceBuffers[key] = (array, vertexBuffer, indexBuffer, int(indices.size), colorBuffer)
        return found

    # =====================================================================
    def planeTexture(self, view, image):
        """The texture of a plane's image, remade when the image changes."""
        from PySide6.QtOpenGL import QOpenGLTexture
        found = self._planeTextures.get(view)
        if found is not None and found[0] is image: return found[1]
        if found is not None: found[1].destroy()
        texture = QOpenGLTexture(image.convertToFormat(QImage.Format_RGBA8888), QOpenGLTexture.DontGenerateMipMaps)
        texture.setMinificationFilter(QOpenGLTexture.Nearest); texture.setMagnificationFilter(QOpenGLTexture.Nearest)
        texture.setWrapMode(QOpenGLTexture.ClampToEdge)
        self._planeTextures[view] = (image, texture)
        return texture

    # =====================================================================
    def paintGL(self):
        functions = self.context().functions()
        ratio = self.devicePixelRatioF()
        functions.glViewport(0, 0, int(round(self.width() * ratio)), int(round(self.height() * ratio)))
        background = QColor("#111214")
        functions.glClearColor(background.redF(), background.greenF(), background.blueF(), 1.0)
        functions.glClear(self.GL_COLOR_BUFFER_BIT | self.GL_DEPTH_BUFFER_BIT)
        if self._programs and (self.planes or self.surfacesShown):
            functions.glEnable(self.GL_DEPTH_TEST)
            box2clip = self.box2clip()
            seeThrough = self.planeAlpha < 0.999

            def drawPlanes():
                """The planes: each image on its four corners (image top-left at texture point (0, 0)). Opaque, before the surfaces; see-through,
                after them, blended over what is behind, the farthest first, hidden where a surface is in front but not hiding it."""
                program = self._programs["plane"]
                program.bind()
                program.setUniformValue("box2clip", self._matrix(box2clip))
                program.setUniformValue("image", 0)
                program.setUniformValue1f("alpha", self.planeAlpha)
                self._planeArray.bind()
                # pushed back a little, so outlines lying on them are drawn in front
                functions.glEnable(self.GL_POLYGON_OFFSET_FILL); functions.glPolygonOffset(1.0, 1.0)
                order = list(self.planes.items())
                if seeThrough:
                    functions.glEnable(self.GL_BLEND); functions.glBlendFunc(self.GL_SRC_ALPHA, self.GL_ONE_MINUS_SRC_ALPHA); functions.glDepthMask(False)
                    order.sort(key=lambda item: -self.project(np.mean(np.asarray(item[1][1], dtype=float), axis=0))[1])
                for view, (image, corners, split) in order:
                    points = np.hstack([np.asarray(corners, dtype=np.float32), np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)])
                    self._planeBuffer.bind(); self._planeBuffer.write(0, points.tobytes(), points.nbytes)
                    texture = self.planeTexture(view, image)
                    texture.bind(0)
                    functions.glDrawArrays(self.GL_TRIANGLE_FAN, 0, 4)
                    texture.release(0)
                if seeThrough: functions.glDisable(self.GL_BLEND); functions.glDepthMask(True)
                functions.glDisable(self.GL_POLYGON_OFFSET_FILL)
                self._planeArray.release()
                program.release()
            if self.planes and not seeThrough: drawPlanes()
            # the surfaces
            if self.surfacesShown:
                program = self._programs["surface"]
                program.bind()
                canonical2clip = box2clip @ self.canonical2box
                # normals turn with the inverse transpose of canonical2box, then with the view
                normal2view = np.eye(4)
                normal2view[:3, :3] = self.rotation() @ np.linalg.inv(self.canonical2box[:3, :3]).T
                program.setUniformValue("canonical2clip", self._matrix(canonical2clip))
                program.setUniformValue("normal2view", self._matrix(normal2view))
                program.setUniformValue1f("alpha", self.surfaceAlpha)
                drawElements = _glDrawElements()

                def drawSurfaces():
                    for key in self.surfacesShown:
                        array, _, _, count, _ = self.surfaceBuffers(key)
                        color = QColor(self.shownColors.get(key) or self.surfaces[key]["color"])
                        program.setUniformValue("color", color.redF(), color.greenF(), color.blueF())
                        program.setUniformValue1i("useVertexColors", int(self.surfaceColors.get(key) is not None))
                        array.bind()
                        drawElements(self.GL_TRIANGLES, count, self.GL_UNSIGNED_INT, None)
                        array.release()
                if self.surfaceAlpha >= 0.999: drawSurfaces()
                else:
                    # see-through: first only their depth, so only the nearest surface is drawn, then it blended over the planes behind
                    functions.glColorMask(False, False, False, False); drawSurfaces(); functions.glColorMask(True, True, True, True)
                    functions.glEnable(self.GL_BLEND); functions.glBlendFunc(self.GL_SRC_ALPHA, self.GL_ONE_MINUS_SRC_ALPHA); functions.glDepthFunc(self.GL_LEQUAL)
                    drawSurfaces()
                    functions.glDisable(self.GL_BLEND); functions.glDepthFunc(self.GL_LESS)
                program.release()
            if self.planes and seeThrough: drawPlanes()
            # the outlines on the planes, hidden where a surface is in front of them
            if self.outlines and self.planes:
                program = self._programs["line"]
                program.bind()
                program.setUniformValue("box2clip", self._matrix(box2clip))
                program.setUniformValue1f("alpha", self.outlineAlpha)
                if self.outlineAlpha < 0.999: functions.glEnable(self.GL_BLEND); functions.glBlendFunc(self.GL_SRC_ALPHA, self.GL_ONE_MINUS_SRC_ALPHA)
                self._lineArray.bind(); self._lineBuffer.bind()
                needed = sum(points.nbytes for _, points in self.outlines)
                if needed > self._lineBuffer.size(): self._lineBuffer.allocate(2 * needed)
                offset = 0
                for color, points in self.outlines:
                    self._lineBuffer.write(offset, points.tobytes(), points.nbytes)
                    offset += points.nbytes
                first = 0
                for color, points in self.outlines:
                    color = QColor(color)
                    program.setUniformValue("color", color.redF(), color.greenF(), color.blueF())
                    functions.glDrawArrays(self.GL_LINES, first, len(points))
                    first += len(points)
                functions.glDisable(self.GL_BLEND)
                self._lineArray.release()
                program.release()
            functions.glDisable(self.GL_DEPTH_TEST)
        # the title, box, crosshairs and letters over the picture (the axes even with nothing else drawn)
        painter = QPainter(self)
        self.paintTitle(painter)
        self.paintBox(painter)
        painter.end()


class _pglColorButton(QToolButton):
    """A small button showing a color; clicking it opens a color chooser. colorChosen is emitted with the color chosen ("#rrggbb")."""
    colorChosen = Signal(str)

    # =====================================================================
    def __init__(self, color, what):
        """color: the color shown first ("#rrggbb"); what: what it colors, for its tooltip and the chooser's title."""
        super().__init__()
        self.what = what
        self.setFixedSize(26, 20)
        self.setToolTip(f"The color of {what}: click to choose another")
        self.clicked.connect(self.choose)
        self.setColor(color)

    # =====================================================================
    def setColor(self, color):
        """Show color ("#rrggbb"), without emitting colorChosen."""
        self.color = QColor(color).name()
        # disabled: the color faded into the background, so it does not look in use
        faded = QColor(color); background = QColor("#26282c")
        faded = QColor.fromRgbF(*(0.3 * a + 0.7 * b for a, b in zip(faded.getRgbF()[:3], background.getRgbF()[:3]))).name()
        self.setStyleSheet(f"QToolButton {{ background-color: {self.color}; border: 1px solid #6b7078; border-radius: 3px; padding: 0px; }}"
                           f"QToolButton:disabled {{ background-color: {faded}; border: 1px solid #3a3d42; }}")

    # =====================================================================
    def choose(self):
        from PySide6.QtWidgets import QColorDialog
        color = QColorDialog.getColor(QColor(self.color), self, f"Color of {self.what}")
        if not color.isValid() or color.name() == self.color: return
        self.setColor(color.name())
        self.colorChosen.emit(self.color)


class _pglStayOpenMenu(QMenu):
    """A menu whose checkable items toggle without closing it, so several can be chosen at once."""

    # =====================================================================
    def mouseReleaseEvent(self, event):
        action = self.actionAt(event.position().toPoint())
        if action is not None and action.isEnabled() and action.isCheckable():
            action.trigger()
            event.accept()
            return
        super().mouseReleaseEvent(event)


###########################################################################
class _pglPlaneSelector(QToolButton):
    """The 3D view's planes through the cursor to show (Sagittal, Coronal, Axial: several at once), or None, from a menu, as the
    surfaces rows' hemisphere selectors (and as wide, in their place). Choosing None clears the planes; choosing a plane clears None.
    changed is emitted with the planes chosen (a list in VIEW_NAMES order)."""
    changed = Signal(list)
    SHORT = {"sagittal": "Sag", "coronal": "Cor", "axial": "Ax"}

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.setObjectName("planeSelector")
        self.setPopupMode(QToolButton.InstantPopup)
        self.menu_ = _pglStayOpenMenu(self)
        self.noneAction = self.menu_.addAction("None"); self.noneAction.setCheckable(True)
        self.noneAction.triggered.connect(lambda checked: self.choose([]))
        self.menu_.addSeparator()
        self.planeActions = {}
        for view in VIEW_NAMES:
            action = self.menu_.addAction(view.capitalize()); action.setCheckable(True)
            action.triggered.connect(lambda checked: self.choose([view for view, each in self.planeActions.items() if each.isChecked()]))
            self.planeActions[view] = action
        self.setMenu(self.menu_)
        self.setToolTip("The planes through the cursor the 3D view shows (several at once), or None")
        self.setPlanes(list(VIEW_NAMES))

    # =====================================================================
    def planes(self):
        return [view for view in VIEW_NAMES if self.planeActions[view].isChecked()]

    # =====================================================================
    def setPlanes(self, planes):
        """Show planes chosen (and None when there are none), without emitting changed."""
        for view, action in self.planeActions.items():
            with QSignalBlocker(action): action.setChecked(view in planes)
        with QSignalBlocker(self.noneAction): self.noneAction.setChecked(not self.planes())
        chosen = self.planes()
        text = "None" if not chosen else "All" if len(chosen) == len(VIEW_NAMES) else chosen[0].capitalize() if len(chosen) == 1 else "+".join(self.SHORT[view] for view in chosen)
        self.setText(text)

    # =====================================================================
    def choose(self, planes):
        self.setPlanes(planes)
        self.changed.emit(self.planes())


###########################################################################
class _pglColoringControls(QWidget):
    """The ROIs and Overlay buttons, each with the opacity slider beside it, at the right end of a row of the controls (so that the
    rows' line up): whether what the row draws (a surfaces row's surfaces, the 3D view's planes) is colored by the ROIs shown and by
    the overlay, and how opaque those colors are laid over it, the row's own, apart from the other rows'. The ROIs button is greyed
    out while there are no ROIs shown, and the Overlay button while no overlay is chosen (setAvailable), each keeping whether it is
    pressed (an overlay still being read colors once it is). changed is emitted on any change."""
    changed = Signal()

    # =====================================================================
    def __init__(self, what, rois=True, overlay=True):
        """what: what the row draws, for the tooltips (e.g. "outlines on the slices"); rois and overlay: whether each button starts pressed."""
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.roiButton, self.overlayButton = QToolButton(), QToolButton()
        self.roiButton.setText("ROIs"); self.overlayButton.setText("Overlay")
        self.roiTip = f"Color the {what} by the ROIs shown (the ROIs button in the top bar chooses them), in their colors"
        self.overlayTip = f"Color the {what} by the overlay (the Overlay button in the top bar chooses it), in its colormap"
        self.roiButton.setToolTip(self.roiTip); self.overlayButton.setToolTip(self.overlayTip)
        for button, pressed in ((self.roiButton, rois), (self.overlayButton, overlay)): button.setCheckable(True); button.setChecked(pressed)
        self.roiAlphaSlider, self.overlayAlphaSlider = QSlider(Qt.Horizontal), QSlider(Qt.Horizontal)
        for slider, value in ((self.roiAlphaSlider, 50), (self.overlayAlphaSlider, 70)): slider.setRange(5, 100); slider.setFixedWidth(56); slider.setValue(value)
        self.roiAlphaSlider.setToolTip(f"How opaque the ROIs' colors are laid over the {what}")
        self.overlayAlphaSlider.setToolTip(f"How opaque the overlay's colors are laid over the {what}")
        for widget in (self.roiButton, self.roiAlphaSlider, self.overlayButton, self.overlayAlphaSlider): layout.addWidget(widget)
        for button in (self.roiButton, self.overlayButton): button.toggled.connect(lambda checked: self.changed.emit())
        for slider in (self.roiAlphaSlider, self.overlayAlphaSlider): slider.valueChanged.connect(lambda value: self.changed.emit())
        self.roiAvailable, self.overlayAvailable, self.shown = True, True, True

    # =====================================================================
    def state(self):
        """{rois, overlay (whether colored by each), roiAlpha, overlayAlpha (how opaque those colors, 0.05 to 1)}."""
        return {"rois": self.roiButton.isChecked(), "overlay": self.overlayButton.isChecked(),
                "roiAlpha": self.roiAlphaSlider.value() / 100, "overlayAlpha": self.overlayAlphaSlider.value() / 100}

    # =====================================================================
    def setState(self, state):
        """Set the controls from state (as state() gives it; keys missing or unreadable are left), without emitting changed."""
        for key, button in (("rois", self.roiButton), ("overlay", self.overlayButton)):
            if state.get(key) is not None:
                with QSignalBlocker(button): button.setChecked(state[key] in (True, "true", "1", 1))
        for key, slider in (("roiAlpha", self.roiAlphaSlider), ("overlayAlpha", self.overlayAlphaSlider)):
            try:
                with QSignalBlocker(slider): slider.setValue(int(round(min(max(float(state[key]), 0.05), 1.0) * 100)))
            except (KeyError, TypeError, ValueError):
                pass

    # =====================================================================
    def setAvailable(self, rois, overlay, overlayChosen=True):
        """Whether there are ROIs shown and an overlay shown to color by: None when there are, else why not, said in the tooltips; the ROIs
        button (and its slider) is greyed out while there are none, and the Overlay button (and its slider) while no overlay is chosen
        (overlayChosen)."""
        self.roiAvailable, self.overlayAvailable = rois is None, bool(overlayChosen)
        for button, why, tip in ((self.roiButton, rois, self.roiTip), (self.overlayButton, overlay, self.overlayTip)):
            button.setToolTip(tip if why is None else f"{tip}\n\n{why}")
        self.setShown(self.shown)

    # =====================================================================
    def setShown(self, shown):
        """Whether the row draws anything (e.g. a surfaces row with hemisphere None): greyed out when it does not."""
        self.shown = bool(shown)
        for widget in (self.roiButton, self.roiAlphaSlider): widget.setEnabled(self.shown and self.roiAvailable)
        for widget in (self.overlayButton, self.overlayAlphaSlider): widget.setEnabled(self.shown and self.overlayAvailable)


class _pglCutoffBox(QFrame):
    """The overlay cutoffs (above the Slices row's ROIs and Overlay buttons, as wide): a list of the overlays whose cutoffs apply, the
    overlay shown (greyed out until it is read, in bold once it is; its action's default cutoff applies while it is shown) and every
    overlay whose cutoff the user set above its lowest value (they stay, their cutoffs still applying to whatever overlay is shown, set
    back to their lowest too, until the viewer closes; another overlay is dropped from the list as soon as one is chosen in its place);
    under it, the cutoff of the one
    chosen in the list, its number and a slider over its values. A voxel of the overlay shown is drawn only where each listed
    overlay's value is at or above its cutoff. cutoffChosen(key, value) is emitted as the user moves a cutoff, chosen(key) as they
    choose an overlay in the list."""
    cutoffChosen = Signal(str, float)
    chosen = Signal(str)
    TIP = ("The overlays whose cutoffs apply: the one shown, and those whose cutoffs were set (they stay, still applying). The overlay shown\n"
           "is drawn only where each one's value is at or above its cutoff, in every view (the slices, montages, the 3D view and the surfaces\n"
           "colored by it), as mrLoadRet's clip. Choose one to set its cutoff below; at its lowest value it cuts nothing.")

    # =====================================================================
    def __init__(self):
        from PySide6.QtWidgets import QListWidget
        super().__init__()
        self.setObjectName("cutoffBox")
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(8, 6, 8, 6)
        self.grid.setHorizontalSpacing(8); self.grid.setVerticalSpacing(4)
        self.title = QLabel("Overlay cutoffs"); self.title.setObjectName("barLabel")
        self.list = QListWidget(); self.list.setObjectName("cutoffList")
        # as tall as the rows beside the box leave it (its own wish, a long list's, is ignored), at least the lines setWide gives
        self.list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.list.setToolTip(self.TIP); self.title.setToolTip(self.TIP)
        self.cutoffLabel = QLabel("Cutoff")
        self.spin = QDoubleSpinBox(); self.spin.setKeyboardTracking(False); self.spin.setFixedWidth(96)
        self.spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        _steadyNumbers(self.spin)
        self.slider = QSlider(Qt.Horizontal); self.slider.setRange(0, 1000)
        for widget in (self.cutoffLabel, self.spin, self.slider): widget.setToolTip("The cutoff of the overlay chosen in the list: its values below it are not drawn (at its lowest, none are cut)")
        self.wide = None
        self.setWide(False)
        self.entries, self.range = [], (0.0, 1.0)
        self.list.currentRowChanged.connect(self.rowChosen)
        self.slider.valueChanged.connect(lambda value: self.valueChosen(self.range[0] + (self.range[1] - self.range[0]) * value / 1000))
        self.spin.valueChanged.connect(self.valueChosen)

    # =====================================================================
    def setWide(self, wide):
        """Lay the box out tall (its title, the list of at least three lines, then the cutoff and its slider: over the Slices row's buttons)
        or wide (the list of two lines between its title and the cutoff, with the slider under the number: beside the surface view's rows)."""
        wide = bool(wide)
        if wide == self.wide: return
        self.wide = wide
        for widget in (self.title, self.list, self.cutoffLabel, self.spin, self.slider): self.grid.removeWidget(widget)
        for column in range(4): self.grid.setColumnStretch(column, 0)
        for row in range(4): self.grid.setRowStretch(row, 0)
        lines = 2 if wide else 3
        self.list.setMinimumHeight(lines * self.list.fontMetrics().height() + 8)
        if wide:
            self.title.setText("Overlay\ncutoffs")
            self.grid.addWidget(self.title, 0, 0, 2, 1, Qt.AlignVCenter); self.grid.addWidget(self.list, 0, 1, 2, 1)
            self.grid.addWidget(self.cutoffLabel, 0, 2); self.grid.addWidget(self.spin, 0, 3); self.grid.addWidget(self.slider, 1, 2, 1, 2)
            # the list takes the room (the slider is as long as the cutoff's label and number above it)
            self.grid.setColumnStretch(1, 1)
        else:
            self.title.setText("Overlay cutoffs")
            self.grid.addWidget(self.title, 0, 0, 1, 2); self.grid.addWidget(self.list, 1, 0, 1, 2)
            self.grid.addWidget(self.cutoffLabel, 2, 0); self.grid.addWidget(self.spin, 2, 1, Qt.AlignRight); self.grid.addWidget(self.slider, 3, 0, 1, 2)
            self.grid.setRowStretch(1, 1)

    # =====================================================================
    def setEntries(self, entries, selected):
        """Show entries, [{key, name, tip, known (its values read), low, high (its values' range, when known), value (its cutoff, or
        None), shown (the overlay drawn)}], with the one keyed selected chosen (else the first known)."""
        from PySide6.QtWidgets import QListWidgetItem
        self.entries = list(entries)
        known = [entry["key"] for entry in self.entries if entry["known"]]
        if selected not in known: selected = known[0] if known else None
        with QSignalBlocker(self.list):
            self.list.clear()
            for entry in self.entries:
                if not entry["known"]: state = "loading…"
                elif entry["value"] is None or entry["value"] <= entry["low"]: state = "no cutoff"
                else: state = f"≥ {entry['value']:.{self.decimals(entry)}f}"
                item = QListWidgetItem(f"{entry['name']}   {state}")
                item.setData(Qt.UserRole, entry["key"])
                item.setToolTip(entry["tip"])
                if not entry["known"]: item.setFlags(item.flags() & ~Qt.ItemIsEnabled & ~Qt.ItemIsSelectable)
                if entry["shown"]:
                    font = item.font(); font.setBold(True); item.setFont(font)
                self.list.addItem(item)
            self.list.setCurrentRow(next((row for row, entry in enumerate(self.entries) if entry["key"] == selected), -1))
        self.showCutoff()

    # =====================================================================
    @staticmethod
    def decimals(entry):
        """Decimals to show a cutoff in, from the range of the overlay's values."""
        return int(min(max(3 - np.floor(np.log10(max(abs(entry["high"] - entry["low"]), 1e-12))), 0), 6))

    # =====================================================================
    def selectedEntry(self):
        row = self.list.currentRow()
        return self.entries[row] if 0 <= row < len(self.entries) and self.entries[row]["known"] else None

    # =====================================================================
    def showCutoff(self):
        """The chosen overlay's cutoff on the number and the slider (greyed out without one chosen)."""
        entry = self.selectedEntry()
        for widget in (self.cutoffLabel, self.spin, self.slider): widget.setEnabled(entry is not None)
        if entry is None: return
        low, high = entry["low"], entry["high"]
        self.range = (low, high if high > low else low + 1)
        value = low if entry["value"] is None else min(max(entry["value"], low), high)
        with QSignalBlocker(self.spin), QSignalBlocker(self.slider):
            self.spin.setDecimals(self.decimals(entry)); self.spin.setRange(low, high); self.spin.setSingleStep((high - low) / 100 or 1)
            self.spin.setValue(value)
            self.slider.setValue(int(round(1000 * (value - self.range[0]) / (self.range[1] - self.range[0]))))

    # =====================================================================
    def rowChosen(self, row):
        self.showCutoff()
        entry = self.selectedEntry()
        if entry is not None: self.chosen.emit(entry["key"])

    # =====================================================================
    def valueChosen(self, value):
        entry = self.selectedEntry()
        if entry is not None: self.cutoffChosen.emit(entry["key"], float(value))


class _pglSurfaceRow(QWidget):
    """A row of the controls choosing the canonical anatomy's surfaces drawn, as outlines on the slice views or as solid surfaces in the
    3D view: the hemispheres (None, Left, Right or Both), and for them the white matter surface (the check left of the slider, with
    its color left of it), the pial surface (right of it, its color right of it) and a mid-cortical surface at the depth the slider
    and the number beside it give, from 0 at the white matter surface to 1 at the pial surface; then how opaque they are drawn, and
    whether they are colored by the ROIs shown and by the overlay. Laid out as _pglSliderRow, so its slider and number line up with
    the rows above. The ROIs and the overlay each color it at an opacity of the row's own (the slider beside each button), apart from
    how opaque they are drawn on the slices. changed is emitted on any change."""
    changed = Signal()
    HEMISPHERES = (("None", "none"), ("Left", "left"), ("Right", "right"), ("Both", "both"))

    # =====================================================================
    def __init__(self, label, what, coloring=None):
        """label: the row's title; what: what is drawn, for the tooltips (e.g. "outlines on the slices"); coloring: other ROIs and overlay
        controls (_pglColoringControls) shown at its right end in place of its own, for the Slices row, whose buttons color the slices
        and their outlines alike (the viewer's outlineState)."""
        from .pglMRI import pglMRISurface
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.label = QLabel(label); self.label.setFixedWidth(_pglSliderRow.LABEL_WIDTH)
        self.hemisphereSelector = CenteredComboBox(); self.hemisphereSelector.setObjectName("barSelector")
        for text, data in self.HEMISPHERES: self.hemisphereSelector.addItem(text, data)
        # as wide as the 3D view's planes selector below them, so they line up
        self.hemisphereSelector.setFixedWidth(SELECTOR_WIDTH)
        self.hemisphereSelector.setToolTip(f"The hemispheres whose surfaces are drawn as {what} (None draws none); the controls beside it apply to them")
        # white with its label before its box, so the two checks frame the slider, and each surface's color outside its check
        self.whiteCheck, self.pialCheck, self.midCheck = QCheckBox("white"), QCheckBox("pial"), QCheckBox("mid-cortical")
        self.whiteCheck.setLayoutDirection(Qt.RightToLeft)
        self.whiteCheck.setToolTip(f"Draw the white matter surface (the boundary between white and gray matter) as {what}")
        self.pialCheck.setToolTip(f"Draw the pial surface (the outer boundary of the gray matter) as {what}")
        self.midCheck.setToolTip(f"Draw a surface through the cortex as {what}, at the depth set beside it: 0 is the white matter surface, 1 the pial surface,\n"
                                 "0.5 halfway; its color is between the white matter surface's and the pial surface's")
        self.whiteColor = _pglColorButton(pglMRISurface.COLORS["white"], "the white matter surface")
        self.pialColor = _pglColorButton(pglMRISurface.COLORS["pial"], "the pial surface")
        # the style draws a check box's label a little wider than it measures it: room so its last letter shows
        for check in (self.whiteCheck, self.pialCheck, self.midCheck): check.setMinimumWidth(check.sizeHint().width() + 8)
        self.depthSlider = QSlider(Qt.Horizontal); self.depthSlider.setRange(0, 100)
        self.depthSlider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.depthSpin = QDoubleSpinBox(); self.depthSpin.setRange(0.0, 1.0); self.depthSpin.setSingleStep(0.05); self.depthSpin.setDecimals(2)
        self.depthSpin.setFixedWidth(84); self.depthSpin.setAlignment(Qt.AlignRight | Qt.AlignVCenter); self.depthSpin.setKeyboardTracking(False)
        _steadyNumbers(self.depthSpin)
        for widget in (self.depthSlider, self.depthSpin): widget.setToolTip("The mid-cortical surface's depth: 0 is the white matter surface, 1 the pial surface, 0.5 halfway")
        # how opaque, and the colorings: by the ROIs shown, by the overlay
        self.alphaLabel = QLabel("α"); self.alphaLabel.setObjectName("barLabel")
        self.alphaSlider = QSlider(Qt.Horizontal); self.alphaSlider.setRange(5, 100); self.alphaSlider.setFixedWidth(70)
        for widget in (self.alphaLabel, self.alphaSlider): widget.setToolTip(f"How opaque the {what} are drawn")
        # the colorings by the ROIs and the overlay (each vertex takes the overlay's value at the voxel nearest it), at the right end
        self.colorsSurfaces = coloring is None
        if coloring is None:
            self.coloring = _pglColoringControls(what, rois=False, overlay=False)
            self.coloring.overlayTip += ": each vertex takes the\noverlay's value at the voxel nearest it"
            self.coloring.setAvailable(None, None)
        else: self.coloring = coloring
        # the rest where the other rows have their "of …" label and extra control
        self.rest = QWidget(); restLayout = QHBoxLayout(self.rest); restLayout.setContentsMargins(0, 0, 0, 0); restLayout.setSpacing(8)
        for widget in (self.midCheck, self.alphaLabel, self.alphaSlider): restLayout.addWidget(widget)
        restLayout.addStretch(1)
        self.rest.setMinimumWidth(_pglSliderRow.OF_WIDTH + _pglSliderRow.EXTRA_WIDTH + 8)
        # the surfaces' controls, together (setSurfacesShown hides them without surfaces, or greys them out); laid out as the other rows'
        self.surfaceControls = QWidget(); surfaceLayout = QHBoxLayout(self.surfaceControls)
        surfaceLayout.setContentsMargins(0, 0, 0, 0); surfaceLayout.setSpacing(8)
        for widget in (self.hemisphereSelector, self.whiteColor, self.whiteCheck): surfaceLayout.addWidget(widget)
        surfaceLayout.addWidget(self.depthSlider, stretch=1)
        for widget in (self.pialCheck, self.pialColor, self.depthSpin, self.rest): surfaceLayout.addWidget(widget)
        layout.addWidget(self.label); layout.addWidget(self.surfaceControls, stretch=1)
        # (holds the coloring, no wider than it needs, at the right end while the surfaces' controls are hidden)
        layout.addItem(QSpacerItem(0, 0, QSizePolicy.Expanding, QSizePolicy.Minimum))
        policy = self.coloring.sizePolicy(); policy.setHorizontalPolicy(QSizePolicy.Maximum); self.coloring.setSizePolicy(policy)
        layout.addWidget(self.coloring)
        self.setDepth(0.5)
        with QSignalBlocker(self.alphaSlider): self.alphaSlider.setValue(100)
        self.hemisphereSelector.currentIndexChanged.connect(self.hemisphereChosen)
        for check in (self.whiteCheck, self.midCheck, self.pialCheck): check.toggled.connect(lambda checked: self.hemisphereChosen())
        for button in (self.whiteColor, self.pialColor): button.colorChosen.connect(lambda color: self.changed.emit())
        self.alphaSlider.valueChanged.connect(lambda value: self.changed.emit())
        self.coloring.changed.connect(self.changed.emit)
        self.depthSlider.valueChanged.connect(lambda value: self.depthChosen(value / 100))
        self.depthSpin.valueChanged.connect(self.depthChosen)
        self.hemisphereChosen(emit=False)

    # =====================================================================
    def alphaOffset(self):
        """How far the α label's left edge is from the row's right end (in pixels): the same at any width, as everything right of the
        slider has a fixed width. The part holding the α is laid out here, so it is known while the row is hidden (and so that the
        style's margins around check boxes, which the widgets' sizes leave out, are counted)."""
        def width(widget): return max(widget.sizeHint().width(), widget.minimumWidth())
        self.rest.resize(width(self.rest), self.rest.height()); self.rest.layout().activate()
        return width(self.coloring) + self.layout().spacing() + width(self.rest) - self.alphaLabel.x()

    # =====================================================================
    def setDepth(self, depth):
        """Show depth on the slider and the number, without emitting changed."""
        depth = min(max(float(depth), 0.0), 1.0)
        with QSignalBlocker(self.depthSlider), QSignalBlocker(self.depthSpin):
            self.depthSlider.setValue(int(round(depth * 100))); self.depthSpin.setValue(depth)

    # =====================================================================
    def depthChosen(self, depth):
        self.setDepth(depth)
        self.changed.emit()

    # =====================================================================
    def hemisphereChosen(self, *args, emit=True):
        """Gray out what has no effect: with None chosen, the rest of the row (it chooses nothing); each surface's color while it is not
        drawn, the depth while the mid-cortical surface is not, and how opaque and the colorings while none is."""
        drawn = self.hemisphereSelector.currentData() != "none"
        for check in (self.whiteCheck, self.pialCheck, self.midCheck): check.setEnabled(drawn)
        self.whiteColor.setEnabled(drawn and self.whiteCheck.isChecked()); self.pialColor.setEnabled(drawn and self.pialCheck.isChecked())
        for widget in (self.depthSlider, self.depthSpin): widget.setEnabled(drawn and self.midCheck.isChecked())
        for widget in (self.alphaLabel, self.alphaSlider): widget.setEnabled(self.drawsAny())
        if self.colorsSurfaces: self.coloring.setShown(self.drawsAny())
        if emit: self.changed.emit()

    # =====================================================================
    def drawsAny(self):
        """Whether it draws any surface: a hemisphere, and one of its surfaces, checked."""
        return self.hemisphereSelector.currentData() != "none" and any(check.isChecked() for check in (self.whiteCheck, self.pialCheck, self.midCheck))

    # =====================================================================
    def setSurfacesShown(self, shown, enabled=True):
        """Show the surfaces' controls (all but the title and the coloring: the Slices row has its slices' coloring without surfaces),
        and whether they can be used (not for a scan not aligned to the surfaces)."""
        self.surfaceControls.setVisible(shown); self.surfaceControls.setEnabled(enabled)

    # =====================================================================
    def setColoringAvailable(self, rois, overlay, overlayChosen=True):
        """Whether there are ROIs shown and an overlay shown to color by (_pglColoringControls.setAvailable); not for the Slices row,
        whose coloring is the slices' (the viewer sets it)."""
        if self.colorsSurfaces: self.coloring.setAvailable(rois, overlay, overlayChosen)

    # =====================================================================
    def state(self):
        """{hemisphere ("none", "left", "right" or "both"), white, mid, pial (whether each is drawn), depth (0 to 1, the mid-cortical
        surface's), whiteColor and pialColor ("#rrggbb"), alpha (how opaque, 0.05 to 1), rois and overlay (whether colored by them),
        roiAlpha and overlayAlpha (how opaque those colorings, 0.05 to 1; not for the Slices row, whose outlines are colored as its
        slices are: the viewer's outlineState)}."""
        return {"hemisphere": self.hemisphereSelector.currentData(), "white": self.whiteCheck.isChecked(), "mid": self.midCheck.isChecked(),
                "pial": self.pialCheck.isChecked(), "depth": self.depthSpin.value(), "whiteColor": self.whiteColor.color, "pialColor": self.pialColor.color,
                "alpha": self.alphaSlider.value() / 100,
                **(self.coloring.state() if self.colorsSurfaces else {})}

    # =====================================================================
    def setState(self, state):
        """Set the controls from state (as state() gives it; keys missing or unreadable are left), without emitting changed."""
        def flag(value): return value in (True, "true", "1", 1)
        with QSignalBlocker(self.hemisphereSelector):
            index = self.hemisphereSelector.findData(state.get("hemisphere"))
            if index >= 0: self.hemisphereSelector.setCurrentIndex(index)
        for key, check in (("white", self.whiteCheck), ("mid", self.midCheck), ("pial", self.pialCheck)):
            if state.get(key) is not None:
                with QSignalBlocker(check): check.setChecked(flag(state[key]))
        for key, button in (("whiteColor", self.whiteColor), ("pialColor", self.pialColor)):
            if isinstance(state.get(key), str) and QColor(state[key]).isValid(): button.setColor(state[key])
        try:
            self.setDepth(state["depth"])
        except (KeyError, TypeError, ValueError):
            pass
        try:
            with QSignalBlocker(self.alphaSlider): self.alphaSlider.setValue(int(round(min(max(float(state["alpha"]), 0.05), 1.0) * 100)))
        except (KeyError, TypeError, ValueError):
            pass
        if self.colorsSurfaces: self.coloring.setState(state)
        self.hemisphereChosen(emit=False)


class _pglNotchedSlider(QSlider):
    """A horizontal slider with a notch at one value (notch), marked above and below its groove (the style draws no tick marks here)."""

    # =====================================================================
    def __init__(self, notch):
        super().__init__(Qt.Horizontal)
        self.notch = notch

    # =====================================================================
    def paintEvent(self, event):
        from PySide6.QtWidgets import QStyle, QStyleOptionSlider
        super().paintEvent(event)
        option = QStyleOptionSlider(); self.initStyleOption(option)
        groove = self.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderGroove, self)
        handle = self.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderHandle, self)
        x = groove.x() + handle.width() / 2 + QStyle.sliderPositionFromValue(self.minimum(), self.maximum(), self.notch, groove.width() - handle.width())
        painter = QPainter(self)
        painter.setPen(QPen(QColor("#c8ccd2" if self.isEnabled() else "#5a5f66"), 2))
        painter.drawLine(QPointF(x, 1), QPointF(x, 5)); painter.drawLine(QPointF(x, self.height() - 5), QPointF(x, self.height() - 1))
        painter.end()


class _pglSurfaceViewControls(QWidget):
    """The surface view's controls, two rows laid out as the surfaces rows. Display surface: the hemispheres drawn (None, Left, Right or
    Both), their color, and the surface drawn, on a slider from the white matter surface (left) through the pial surface (the notch
    in the middle, where the slider catches) to the inflated surface (right), each point between two of them their interpolation (the
    inflated hemispheres moved apart as they inflate, as freeview shows them); how opaque. Data surface: where the overlay and the
    ROIs are taken from, from the white matter surface (0) to the pial surface (1), its slider under the white-to-pial half of the one
    above (mrLoadRet's surface viewer draws its "outer surface" and takes the data from between its "inner" and "outer coords"
    surfaces at a "cortical depth"), and whether the surface is colored by the ROIs shown and by the overlay, at opacities of its own.
    changed is emitted on any change."""
    changed = Signal()
    # the slider's steps from the white matter surface to the pial surface (and again to the inflated one), and how near the middle it catches
    STEPS, CATCH = 100, 4
    END_WIDTH, STATE_WIDTH = 44, 96

    # =====================================================================
    def __init__(self):
        super().__init__()
        # one grid for both rows, so their sliders and the controls after them line up (the data surface's slider under the white-to-pial
        # half of the display surface's), whatever each row has at its right end
        grid = QGridLayout(self); grid.setContentsMargins(0, 0, 0, 0); grid.setHorizontalSpacing(8); grid.setVerticalSpacing(4)
        def endLabel(text, alignment):
            label = QLabel(text); label.setObjectName("barLabel"); label.setFixedWidth(self.END_WIDTH); label.setAlignment(alignment | Qt.AlignVCenter)
            return label
        # display surface
        title = QLabel("Display surface")
        self.hemisphereSelector = CenteredComboBox(); self.hemisphereSelector.setObjectName("barSelector")
        for text, value in _pglSurfaceRow.HEMISPHERES: self.hemisphereSelector.addItem(text, value)
        self.hemisphereSelector.setFixedWidth(SELECTOR_WIDTH)
        self.hemisphereSelector.setCurrentIndex(self.hemisphereSelector.findData("both"))
        self.hemisphereSelector.setToolTip("The hemispheres the surface view draws (None draws none)")
        self.colorButton = _pglColorButton("#c9ccd1", "the surface (its sulci shaded darker)")
        self.slider = _pglNotchedSlider(self.STEPS); self.slider.setRange(0, 2 * self.STEPS)
        self.slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.sliderTip = ("The surface drawn: the white matter surface at the left, the pial surface at the notch in the middle (where the slider\n"
                          "catches), the inflated surface at the right; between two of them, their interpolation")
        self.slider.setToolTip(self.sliderTip)
        self.inflatedEnd = endLabel("inflated", Qt.AlignLeft); self.inflatedEnd.setFixedWidth(56)
        self.stateLabel = QLabel(); self.stateLabel.setObjectName("ofLabel"); self.stateLabel.setFixedWidth(self.STATE_WIDTH)
        self.stateLabel.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.alphaLabel = alphaLabel = QLabel("α"); alphaLabel.setObjectName("barLabel")
        self.alphaSlider = QSlider(Qt.Horizontal); self.alphaSlider.setRange(5, 100); self.alphaSlider.setFixedWidth(70); self.alphaSlider.setValue(100)
        for widget in (alphaLabel, self.alphaSlider): widget.setToolTip("How opaque the surface is drawn")
        alpha = QWidget(); alphaLayout = QHBoxLayout(alpha); alphaLayout.setContentsMargins(0, 0, 0, 0); alphaLayout.setSpacing(8)
        alphaLayout.addWidget(alphaLabel); alphaLayout.addWidget(self.alphaSlider); alphaLayout.addStretch(1)
        # data surface: its slider as long as the white-to-pial half of the display surface's; the colorings (by what it samples) at its end
        dataTitle = QLabel("Data surface")
        self.depthSlider = QSlider(Qt.Horizontal); self.depthSlider.setRange(0, self.STEPS); self.depthSlider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.depthSpin = QDoubleSpinBox(); self.depthSpin.setRange(0.0, 1.0); self.depthSpin.setSingleStep(0.05); self.depthSpin.setDecimals(2)
        self.depthSpin.setFixedWidth(84); self.depthSpin.setAlignment(Qt.AlignRight | Qt.AlignVCenter); self.depthSpin.setKeyboardTracking(False)
        _steadyNumbers(self.depthSpin)
        dataTip = ("Where the overlay and the ROIs are taken from: 0 is the white matter surface, 1 the pial surface, 0.5 halfway through the\n"
                   "cortex (mrLoadRet's cortical depth, between its inner and outer coords surfaces); the display surface above is only where they are drawn")
        for widget in (dataTitle, self.depthSlider, self.depthSpin): widget.setToolTip(dataTip)
        half = QWidget(); halfLayout = QHBoxLayout(half); halfLayout.setContentsMargins(0, 0, 0, 0); halfLayout.setSpacing(0)
        halfLayout.addWidget(self.depthSlider, stretch=1); halfLayout.addStretch(1)
        self.coloring = _pglColoringControls("surface", rois=True, overlay=True)
        self.coloring.overlayTip += ": each vertex takes the\noverlay's value at the voxel nearest its point on the data surface"
        self.whiteEnds = [endLabel("white", Qt.AlignRight), endLabel("white", Qt.AlignRight)]
        for column, widget in enumerate((title, self.hemisphereSelector, self.colorButton, self.whiteEnds[0], self.slider, self.inflatedEnd, self.stateLabel, alpha)):
            grid.addWidget(widget, 0, column)
        grid.addWidget(dataTitle, 1, 0); grid.addWidget(self.whiteEnds[1], 1, 3); grid.addWidget(half, 1, 4)
        grid.addWidget(self.depthSpin, 1, 6, Qt.AlignRight); grid.addWidget(self.coloring, 1, 7)
        grid.setColumnStretch(4, 1)
        self.inflatedAvailable = True
        self.setDepth(0.5)
        self.setPosition(1.0)
        self.hemisphereSelector.currentIndexChanged.connect(self.hemisphereChosen)
        self.colorButton.colorChosen.connect(lambda color: self.changed.emit())
        self.slider.valueChanged.connect(self.positionMoved)
        self.alphaSlider.valueChanged.connect(lambda value: self.changed.emit())
        self.coloring.changed.connect(lambda: self.hemisphereChosen())
        self.depthSlider.valueChanged.connect(lambda value: self.depthChosen(value / self.STEPS))
        self.depthSpin.valueChanged.connect(self.depthChosen)
        self.hemisphereChosen(emit=False)

    # =====================================================================
    def setInflatedAvailable(self, available):
        """Whether there are inflated surfaces: without them the slider ends at the pial surface."""
        self.inflatedAvailable = bool(available)
        position = self.position()
        with QSignalBlocker(self.slider): self.slider.setRange(0, (2 if available else 1) * self.STEPS)
        self.inflatedEnd.setText("inflated" if available else "pial")
        self.slider.setToolTip(self.sliderTip if available else self.sliderTip + "\n\nThis reconstruction kept no inflated surfaces: the slider ends at the pial surface")
        self.setPosition(position)

    # =====================================================================
    def position(self):
        """The surface drawn: 0 the white matter surface, 1 the pial surface, 2 the inflated surface, between them their interpolation."""
        return self.slider.value() / self.STEPS

    # =====================================================================
    def setPosition(self, position):
        """Show the surface drawn (position, as position() gives it) on the slider and its label, without emitting changed."""
        position = min(max(float(position), 0.0), 2.0 if self.inflatedAvailable else 1.0)
        with QSignalBlocker(self.slider): self.slider.setValue(int(round(position * self.STEPS)))
        self.showPosition()

    # =====================================================================
    def showPosition(self):
        position = self.position()
        if position <= 0: text = "white"
        elif position < 1: text = f"{position * 100:.0f}% to pial"
        elif position == 1: text = "pial"
        elif position < 2: text = f"{(position - 1) * 100:.0f}% inflated"
        else: text = "inflated"
        self.stateLabel.setText(text)

    # =====================================================================
    def positionMoved(self, value):
        """The slider moved: it catches at the pial surface (the notch) when near it."""
        if value != self.STEPS and abs(value - self.STEPS) <= self.CATCH:
            with QSignalBlocker(self.slider): self.slider.setValue(self.STEPS)
        self.showPosition()
        self.changed.emit()

    # =====================================================================
    def setDepth(self, depth):
        """Show the data surface's depth (0 white, 1 pial) on its slider and number, without emitting changed."""
        depth = min(max(float(depth), 0.0), 1.0)
        with QSignalBlocker(self.depthSlider), QSignalBlocker(self.depthSpin):
            self.depthSlider.setValue(int(round(depth * self.STEPS))); self.depthSpin.setValue(depth)

    # =====================================================================
    def depthChosen(self, depth):
        self.setDepth(depth)
        self.changed.emit()

    # =====================================================================
    def hemisphereChosen(self, *args, emit=True):
        """Gray out what has no effect: the controls while no hemisphere is drawn, and the data surface's depth while the surface is
        colored by neither the ROIs nor the overlay (it is where they are taken from)."""
        shown = self.hemisphereSelector.currentData() != "none"
        for widget in [self.colorButton, self.slider, self.inflatedEnd, self.stateLabel, self.alphaLabel, self.alphaSlider, self.whiteEnds[0]]: widget.setEnabled(shown)
        self.coloring.setShown(shown)
        colored = self.coloring.state()
        sampled = shown and (bool(colored["rois"]) and self.coloring.roiAvailable or bool(colored["overlay"]) and self.coloring.overlayAvailable)
        for widget in (self.depthSlider, self.depthSpin, self.whiteEnds[1]): widget.setEnabled(sampled)
        if emit: self.changed.emit()

    # =====================================================================
    def state(self):
        """{hemisphere ("none", "left", "right" or "both"), position (the display surface: 0 white, 1 pial, 2 inflated), color ("#rrggbb"),
        alpha (how opaque, 0.05 to 1), depth (the data surface: 0 white, 1 pial), rois and overlay (whether colored by them), roiAlpha and
        overlayAlpha (how opaque those colorings)}."""
        return {"hemisphere": self.hemisphereSelector.currentData(), "position": self.position(), "color": self.colorButton.color,
                "alpha": self.alphaSlider.value() / 100, "depth": self.depthSpin.value(), **self.coloring.state()}

    # =====================================================================
    def setState(self, state):
        """Set the controls from state (as state() gives it; keys missing or unreadable are left), without emitting changed."""
        with QSignalBlocker(self.hemisphereSelector):
            index = self.hemisphereSelector.findData(state.get("hemisphere"))
            if index >= 0: self.hemisphereSelector.setCurrentIndex(index)
        if isinstance(state.get("color"), str) and QColor(state["color"]).isValid(): self.colorButton.setColor(state["color"])
        for key, setter in (("position", self.setPosition), ("depth", self.setDepth)):
            try:
                setter(state[key])
            except (KeyError, TypeError, ValueError):
                pass
        try:
            with QSignalBlocker(self.alphaSlider): self.alphaSlider.setValue(int(round(min(max(float(state["alpha"]), 0.05), 1.0) * 100)))
        except (KeyError, TypeError, ValueError):
            pass
        self.coloring.setState(state)
        self.hemisphereChosen(emit=False)


class _pglOverlayDialog(QDialog):
    """The overlays dialog (the Overlay button in the top bar): what is drawn over the scan, and in which colormap.

    From lists where overlays come from: the viewer (a map it computes from
    the scan, such as tSNR, or another scan loaded, to check alignment), and
    each product of the session whose action made maps (pglMRI.getOverlays:
    GLMsingle's R², mriNCSNR's ncsnr, the Benson atlas's polar angle, ...).
    Choosing one lists its overlays; choosing an overlay draws it. Each
    colormap is shown as a swatch; a product's overlay starts in the one
    its action chose. Changes show at once. How opaque the overlay is
    drawn, and its cutoff, are set in the controls under the views (the
    Slices row), not here.
    """

    # =====================================================================
    def __init__(self, viewer):
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QListWidget
        super().__init__(viewer)
        self.viewer = viewer
        self.setWindowTitle("Overlays")
        self.setPalette(_pglTraitsDialog._darkPalette())
        # the lists dark, as the rest of the viewer
        self.setStyleSheet("""
            QListWidget { background-color: #26282c; color: #eaecef; border: 1px solid #3a3d42; border-radius: 4px; outline: none; }
            QListWidget::item { padding: 3px 4px; }
            QListWidget::item:selected { background-color: #3d6fd1; color: white; }
            QListWidget::item:disabled { color: #6b7078; }
        """)
        self.resize(860, 480)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        lists = QHBoxLayout(); lists.setSpacing(10)
        self.sourceList, self.overlayList, self.colormapList = QListWidget(), QListWidget(), QListWidget()
        self.sourceList.setToolTip("Where overlays come from: the viewer (maps it computes from the scan, and the other scans loaded), or an action's product")
        self.overlayList.setToolTip("Choose an overlay to draw it over the scan")
        self.colormapList.setToolTip("The colormap the overlay is drawn in")
        self.colormapList.setIconSize(QSize(88, 12)); self.colormapList.setMinimumWidth(210)
        for widget in (self.sourceList, self.overlayList, self.colormapList): widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for title, widget, stretch in (("From", self.sourceList, 4), ("Overlay", self.overlayList, 3), ("Colormap", self.colormapList, 2)):
            column = QVBoxLayout(); column.setSpacing(4)
            label = QLabel(title); label.setObjectName("barLabel")
            column.addWidget(label); column.addWidget(widget, stretch=1)
            lists.addLayout(column, stretch)
        layout.addLayout(lists, stretch=1)
        self.descriptionLabel = QLabel(); self.descriptionLabel.setWordWrap(True); self.descriptionLabel.setObjectName("barLabel")
        layout.addWidget(self.descriptionLabel)
        # changes show at once, so the dialog only needs closing
        buttons = QHBoxLayout(); buttons.addStretch(1)
        closeButton = QPushButton("Close"); closeButton.setAutoDefault(False); closeButton.setToolTip("Close the overlays dialog (the overlay stays as chosen)")
        closeButton.clicked.connect(self.close)
        buttons.addWidget(closeButton)
        layout.addLayout(buttons)
        self.sourceList.currentRowChanged.connect(self.sourceChosen)
        self.overlayList.currentRowChanged.connect(self.overlayChosen)
        self.colormapList.currentRowChanged.connect(self.colormapChosen)
        self.sources = []

    # =====================================================================
    @staticmethod
    def swatch(name):
        """A colormap's swatch, for its entry in the list."""
        from PySide6.QtGui import QIcon, QPixmap
        indices = np.ascontiguousarray(np.arange(256, dtype=np.uint8).reshape(1, 256))
        image = QImage(indices.data, 256, 1, indices.strides[0], QImage.Format_Indexed8).copy()
        image.setColorTable(_colorTable(name))
        return QIcon(QPixmap.fromImage(image.scaled(88, 12)))

    # =====================================================================
    def sync(self):
        """Show the viewer's overlays and what it draws (called when either changes)."""
        from PySide6.QtWidgets import QListWidgetItem
        viewer = self.viewer
        self.sources = viewer.overlayChoices()
        choice = viewer.overlayChoice
        current = next((index for index, (_, entries) in enumerate(self.sources) if any(entry[1] == choice for entry in entries)), 0)
        with QSignalBlocker(self.sourceList):
            if [self.sourceList.item(row).text() for row in range(self.sourceList.count())] != [name for name, _ in self.sources]:
                self.sourceList.clear()
                for name, _ in self.sources:
                    self.sourceList.addItem(name)
                    self.sourceList.item(self.sourceList.count() - 1).setToolTip(name)
            if self.sourceList.currentRow() < 0 or not any(entry[1] == choice for entry in self.sources[self.sourceList.currentRow()][1]): self.sourceList.setCurrentRow(current)
        self.fillOverlays()
        colormaps = list(OVERLAY_COLORMAPS) + [name for name in (viewer.overlayColormap,) if name not in OVERLAY_COLORMAPS]
        with QSignalBlocker(self.colormapList):
            if self.colormapList.count() != len(colormaps):
                self.colormapList.clear()
                for name in colormaps: self.colormapList.addItem(QListWidgetItem(self.swatch(name), name))
            self.colormapList.setCurrentRow(colormaps.index(viewer.overlayColormap))
            self.colormapList.setEnabled(choice is not None)
        self.descriptionLabel.setText(viewer.overlayDescription())

    # =====================================================================
    def fillOverlays(self):
        """The overlays of the source chosen, the one drawn chosen among them."""
        from PySide6.QtWidgets import QListWidgetItem
        row = self.sourceList.currentRow()
        entries = self.sources[row][1] if 0 <= row < len(self.sources) else []
        with QSignalBlocker(self.overlayList):
            self.overlayList.clear()
            for name, choice, enabled, tip in entries:
                item = QListWidgetItem(name)
                item.setData(Qt.UserRole, choice)
                if not enabled: item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
                if tip: item.setToolTip(tip)
                self.overlayList.addItem(item)
            chosen = next((index for index, entry in enumerate(entries) if entry[1] == self.viewer.overlayChoice), -1)
            self.overlayList.setCurrentRow(chosen)

    # =====================================================================
    def sourceChosen(self, row):
        self.fillOverlays()

    # =====================================================================
    def overlayChosen(self, row):
        item = self.overlayList.item(row)
        if item is not None and item.flags() & Qt.ItemIsEnabled: self.viewer.setOverlayChoice(item.data(Qt.UserRole))

    # =====================================================================
    def colormapChosen(self, row):
        item = self.colormapList.item(row)
        if item is not None: self.viewer.setOverlayColormap(item.text())


class _pglColorbar(QWidget):
    """A colorbar for an overlay: its colormap from the low end to the high end (bottom to top, or left to right when horizontal), with
    ticks, their values and a label, and the cutoff (values below it not drawn) as a line across it with the part below it dimmed. It
    is drawn over the views (_pglColorbarArea), on a translucent panel so it reads over an image."""
    BAR_WIDTH, MARGIN = 14, 14
    # its width when vertical (over the views' right edge), and its height when horizontal (beneath the sagittal image)
    WIDTH, HEIGHT = 96, 62

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.colormap, self.window, self.label, self.cutoff = "hot", (0.0, 1.0), "", None
        self.horizontal = False

    # =====================================================================
    def setContent(self, colormap, window, label, cutoff=None):
        if (colormap, tuple(window), label, cutoff) == (self.colormap, self.window, self.label, self.cutoff): return
        self.colormap, self.window, self.label, self.cutoff = colormap, tuple(window), label, cutoff
        self.update()

    # =====================================================================
    def setHorizontal(self, horizontal):
        """Draw it across (low end at the left) or up (low end at the bottom)."""
        if bool(horizontal) == self.horizontal: return
        self.horizontal = bool(horizontal)
        self.update()

    # =====================================================================
    def ticks(self):
        """Round values within the range, about one per 50 pixels of bar (70 across, for their labels' width)."""
        from matplotlib.ticker import MaxNLocator
        lo, hi = self.window
        rect = self.barRect()
        count = max(2, min(8, int(rect.width() / 70) if self.horizontal else int(rect.height() / 50)))
        return [value for value in MaxNLocator(nbins=count).tick_values(lo, hi) if lo - 1e-9 * abs(hi - lo) <= value <= hi + 1e-9 * abs(hi - lo)]

    # =====================================================================
    def barRect(self):
        if self.horizontal: return QRectF(self.MARGIN, 8, max(self.width() - 2 * self.MARGIN, 10), self.BAR_WIDTH)
        top = _pglSliceView.TITLE + self.MARGIN
        return QRectF(10, top, self.BAR_WIDTH, max(self.height() - top - self.MARGIN, 10))

    # =====================================================================
    def along(self, value):
        """Where a value falls along the bar: its x when horizontal, else its y."""
        lo, hi = self.window
        rect = self.barRect()
        share = (value - lo) / max(hi - lo, 1e-12)
        return rect.left() + share * rect.width() if self.horizontal else rect.bottom() - share * rect.height()

    # =====================================================================
    def paintEvent(self, event):
        painter = QPainter(self)
        rect = self.barRect()
        lo, hi = self.window
        # behind the bar and its labels, a translucent panel
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen); painter.setBrush(QColor(17, 18, 20, 170))
        panel = QRectF(3, 0, self.width() - 6, self.height()) if self.horizontal else QRectF(3, rect.top() - 10, self.width() - 6, rect.height() + 20)
        painter.drawRoundedRect(panel, 6, 6)
        painter.setRenderHint(QPainter.Antialiasing, False); painter.setBrush(Qt.NoBrush)
        # the colormap, its high end at the top (or the right)
        if self.horizontal: indices = np.ascontiguousarray(np.arange(256, dtype=np.uint8).reshape(1, 256))
        else: indices = np.ascontiguousarray(np.arange(255, -1, -1, dtype=np.uint8).reshape(256, 1))
        image = QImage(indices.data, indices.shape[1], indices.shape[0], indices.strides[0], QImage.Format_Indexed8).copy()
        image.setColorTable(_colorTable(self.colormap))
        painter.drawImage(rect, image)
        painter.setPen(QPen(QColor("#6b7078"), 1)); painter.drawRect(rect)
        # the cutoff: below it dimmed (not drawn), and a line at it
        if self.cutoff is not None and lo < self.cutoff:
            at = self.along(min(self.cutoff, hi))
            dimmed = QRectF(rect.left(), rect.top(), at - rect.left(), rect.height()) if self.horizontal else QRectF(rect.left(), at, rect.width(), rect.bottom() - at)
            painter.fillRect(dimmed, QColor(17, 18, 20, 190))
            painter.setPen(QPen(QColor("#eaecef"), 2))
            if self.horizontal: painter.drawLine(QPointF(at, rect.top() - 3), QPointF(at, rect.bottom() + 3))
            else: painter.drawLine(QPointF(rect.left() - 3, at), QPointF(rect.right() + 3, at))
        font = QFont(painter.font()); font.setPixelSize(_pglTextSize(11)); painter.setFont(font)
        metrics = QFontMetrics(font)
        widest = 0
        for value in self.ticks():
            at = self.along(value)
            text = f"{value:g}"
            widest = max(widest, metrics.horizontalAdvance(text))
            painter.setPen(QPen(QColor("#9aa0a6"), 1))
            if self.horizontal:
                painter.drawLine(QPointF(at, rect.bottom()), QPointF(at, rect.bottom() + 4))
                painter.setPen(QColor("#eaecef"))
                painter.drawText(QRectF(at - 30, rect.bottom() + 5, 60, 14), Qt.AlignHCenter | Qt.AlignTop, text)
            else:
                painter.drawLine(QPointF(rect.right(), at), QPointF(rect.right() + 4, at))
                painter.setPen(QColor("#eaecef"))
                painter.drawText(QRectF(rect.right() + 7, at - 8, 60, 16), Qt.AlignLeft | Qt.AlignVCenter, text)
        painter.setPen(QColor("#eaecef"))
        # the label: under the values (on one line) when horizontal, else beside them reading upward
        if self.horizontal:
            painter.drawText(QRectF(rect.left(), rect.bottom() + 20, rect.width(), metrics.height() + 2), Qt.AlignCenter, self.label.replace("\n", " "))
            return
        painter.save()
        painter.translate(rect.right() + 12 + widest + 4 + metrics.height(), rect.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-rect.height() / 2, -metrics.height(), rect.height(), 2 * metrics.height()), Qt.AlignCenter | Qt.TextWordWrap, self.label)
        painter.restore()


class _pglColorbarArea(QWidget):
    """The views, with the overlay's colorbar (_pglColorbar) drawn over them where the viewer places it (colorbarPlacement) rather than
    beside them, so showing and hiding it moves nothing. Placed again when the area or a view changes size, and at each render (place)."""

    # =====================================================================
    def __init__(self, views, colorbar, placement):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0); layout.setSpacing(0)
        layout.addWidget(views)
        self.colorbar, self.placement = colorbar, placement
        colorbar.setParent(self); colorbar.raise_()
        # clicks and drags reach the views under it
        colorbar.setAttribute(Qt.WA_TransparentForMouseEvents)

    # =====================================================================
    def watch(self, widgets):
        """Place the colorbar again when any of these (the views) changes size or shows."""
        for widget in widgets: widget.installEventFilter(self)

    # =====================================================================
    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Resize, QEvent.Show): self.place()
        return False

    # =====================================================================
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.place()

    # =====================================================================
    def place(self):
        """Put the colorbar where the viewer says (colorbarPlacement: a rectangle in this area, and whether it is horizontal)."""
        rect, horizontal = self.placement()
        self.colorbar.setHorizontal(horizontal)
        if self.colorbar.geometry() != rect: self.colorbar.setGeometry(rect)
        self.colorbar.raise_()


class _pglMontageView(QWidget):
    """Many images at once in a grid (all slices, all frames or all scans), each labeled.

    Click a tile to choose it (and the point in it); double click to show it
    alone.
    """
    tileClicked = Signal(int, float, float)
    tileActivated = Signal(int)
    GAP = 2

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.tiles, self.labels = [], []
        self.pixelSizes, self.cellMM = [], (1.0, 1.0)
        self.current = None
        self.cursor = None
        self.title = ""
        self.showCrosshair = True
        self.setMinimumSize(180, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    # =====================================================================
    def setTiles(self, tiles, labels, pixelSize, current=None, cursor=None, title=""):
        """pixelSize is one (width, height) in mm for every tile, or a list with one per tile (e.g. scans of different shapes)."""
        self.tiles, self.labels, self.current, self.cursor, self.title = tiles, labels, current, cursor, title
        self.pixelSizes = list(pixelSize) if isinstance(pixelSize, list) else [pixelSize] * len(tiles)
        # cells as wide and as tall (in mm) as the largest tile
        sizes = [self.tileSize(index) for index in range(len(tiles))]
        self.cellMM = (max((width for width, _ in sizes), default=1.0), max((height for _, height in sizes), default=1.0))
        self.update()

    # =====================================================================
    def tileSize(self, index):
        """A tile's size in mm."""
        return self.tiles[index].width() * self.pixelSizes[index][0], self.tiles[index].height() * self.pixelSizes[index][1]

    # =====================================================================
    def layout(self):
        """(columns, tile width, tile height, left, top): the grid that makes the tiles largest."""
        n = len(self.tiles)
        if not n: return None
        width, height = self.cellMM
        areaWidth, areaHeight = self.width() - 8, self.height() - 26
        best = None
        for columns in range(1, n + 1):
            rows = math.ceil(n / columns)
            scale = min((areaWidth - self.GAP * (columns - 1)) / (columns * width), (areaHeight - self.GAP * (rows - 1)) / (rows * height))
            if best is None or scale > best[1]: best = (columns, scale)
        columns, scale = best
        tileWidth, tileHeight = max(width * scale, 1), max(height * scale, 1)
        rows = math.ceil(n / columns)
        left = (self.width() - (columns * tileWidth + (columns - 1) * self.GAP)) / 2
        top = 22 + (areaHeight - (rows * tileHeight + (rows - 1) * self.GAP)) / 2
        return columns, tileWidth, tileHeight, left, top

    # =====================================================================
    def tileRect(self, index, grid):
        """Where a tile is drawn: centered in its cell, at the same scale (pixels per mm) as every other tile."""
        columns, cellWidth, cellHeight, left, top = grid
        row, col = divmod(index, columns)
        width, height = self.tileSize(index)
        scale = min(cellWidth / max(self.cellMM[0], 1e-9), cellHeight / max(self.cellMM[1], 1e-9))
        x = left + col * (cellWidth + self.GAP) + (cellWidth - width * scale) / 2
        y = top + row * (cellHeight + self.GAP) + (cellHeight - height * scale) / 2
        return QRectF(x, y, width * scale, height * scale)

    # =====================================================================
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111214"))
        font = QFont(painter.font()); font.setPixelSize(_pglTextSize(12)); painter.setFont(font)
        painter.setPen(QColor("#eaecef"))
        painter.drawText(QRectF(8, 2, self.width() - 16, 20), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        grid = self.layout()
        if grid is None: return
        font.setPixelSize(_pglTextSize(10)); painter.setFont(font)
        for index, image in enumerate(self.tiles):
            rect = self.tileRect(index, grid)
            painter.drawImage(rect, image)
            if index == self.current:
                if self.showCrosshair and self.cursor is not None:
                    x = rect.left() + (self.cursor[0] + 0.5) / image.width() * rect.width()
                    y = rect.top() + (self.cursor[1] + 0.5) / image.height() * rect.height()
                    painter.setPen(QPen(QColor(80, 220, 255, 150), 1))
                    painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y)); painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                painter.setPen(QPen(QColor("#4a8cff"), 2)); painter.drawRect(rect.adjusted(-1, -1, 1, 1))
            if rect.height() >= 24:
                painter.setPen(QColor("#f0c674"))
                painter.drawText(rect.adjusted(3, 1, -2, -2), Qt.AlignLeft | Qt.AlignTop, self.labels[index])

    # =====================================================================
    def tileAt(self, position):
        grid = self.layout()
        if grid is None: return None
        for index in range(len(self.tiles)):
            rect = self.tileRect(index, grid)
            if rect.contains(position):
                image = self.tiles[index]
                return index, (position.x() - rect.left()) / rect.width() * image.width(), (position.y() - rect.top()) / rect.height() * image.height()
        return None

    # =====================================================================
    def mousePressEvent(self, event):
        hit = self.tileAt(event.position())
        if hit is not None and event.button() == Qt.LeftButton: self.tileClicked.emit(*hit)

    # =====================================================================
    def mouseDoubleClickEvent(self, event):
        hit = self.tileAt(event.position())
        if hit is not None: self.tileActivated.emit(hit[0])


###########################################################################
# Controls
###########################################################################
class _pglTimeSeriesPanel(QWidget):
    """The time series of one voxel, or its Fourier transform, with its place and statistics in the title above.

    The dropdowns at the top right choose the plot and its vertical axis. A
    time series is drawn from 0 to its max, from its min to its max, or over
    the full range of the whole volume (every voxel and frame), which keeps
    the axis still as the cursor moves. The Fourier transform shows the
    amplitude (a sinusoid of amplitude A peaks at A) or power (amplitude
    squared) at each temporal frequency up to the Nyquist frequency, without
    the zero frequency term (the mean, given in the title). On a time series
    the frame shown in the views is marked (a dashed line), and clicking the
    plot shows that frame (frameChosen). The plot (matplotlib) is made the
    first time a series is shown.
    """
    frameChosen = Signal(int)
    fullRangeWanted = Signal()
    PLOTS = (("Time series", "series"), ("Fourier transform", "fourier"))
    RANGES = {"series": (("0 to max", "zero"), ("Min to max", "minMax"), ("Full range", "full")),
              "fourier": (("Amplitude", "amplitude"), ("Power", "power"))}
    RANGE_TIPS = {"series": "Vertical axis: from 0 to the voxel's max, from its min to its max, or the full range of the whole volume (so it stays still as the cursor moves)",
                  "fourier": "Vertical axis: the amplitude at each temporal frequency, or the power (amplitude squared)"}

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.setObjectName("timeSeriesPanel")
        self.panelLayout = QVBoxLayout(self)
        self.panelLayout.setContentsMargins(12, 6, 12, 2)
        self.panelLayout.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.title = QLabel(); self.title.setObjectName("seriesTitle")
        self.title.setWordWrap(True)
        self.title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        top.addWidget(self.title, stretch=1)
        self.plotSelector = self.selector("Plot", self.PLOTS, "Plot the voxel's time series, or its Fourier transform (amplitude or power at each temporal frequency)")
        self.rangeSelector = self.selector("Vertical axis", (), "")
        top.addWidget(self.plotSelector, alignment=Qt.AlignTop)
        top.addWidget(self.rangeSelector, alignment=Qt.AlignTop)
        self.panelLayout.addLayout(top)
        self.canvas, self.axes, self.frameLine = None, None, None
        # the vertical axis chosen for each plot
        self.choices = {"series": "minMax", "fourier": "amplitude"}
        # what is plotted: the values (one per frame), the TR, the frame shown, and the whole volume's range (once known)
        self.values, self.trSeconds, self.frame, self.fullRange = None, None, 0, None
        self.step = 1.0
        self.fillRangeSelector()
        self.plotSelector.currentIndexChanged.connect(self.plotChanged)
        self.rangeSelector.currentIndexChanged.connect(self.rangeChanged)

    # =====================================================================
    @staticmethod
    def selector(name, items, tooltip):
        combo = CenteredComboBox()
        combo.setObjectName("barSelector")
        combo.setAccessibleName(name)
        combo.displayFormat = "{}  ▾"
        combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        combo.setToolTip(tooltip)
        for label, data in items: combo.addItem(label, data)
        return combo

    # =====================================================================
    def plotMode(self):
        return self.plotSelector.currentData()

    # =====================================================================
    def rangeMode(self):
        return self.rangeSelector.currentData()

    # =====================================================================
    def wantsFullRange(self):
        """Whether the plot needs the whole volume's range (a time series over the full range) and does not have it yet."""
        return self.plotMode() == "series" and self.rangeMode() == "full" and self.fullRange is None

    # =====================================================================
    def setChoices(self, plot=None, seriesRange=None, fourierRange=None):
        """Choose the plot and each plot's vertical axis (e.g. as saved last time); unknown values are ignored."""
        for key, value in (("series", seriesRange), ("fourier", fourierRange)):
            if value in [data for _, data in self.RANGES[key]]: self.choices[key] = value
        with QSignalBlocker(self.plotSelector):
            if self.plotSelector.findData(plot) >= 0: self.plotSelector.setCurrentIndex(self.plotSelector.findData(plot))
        self.fillRangeSelector()

    # =====================================================================
    def fillRangeSelector(self):
        """The vertical axis choices of the plot chosen, with its last choice selected."""
        mode = self.plotMode()
        with QSignalBlocker(self.rangeSelector):
            self.rangeSelector.clear()
            for label, data in self.RANGES[mode]: self.rangeSelector.addItem(label, data)
            self.rangeSelector.setCurrentIndex(max(self.rangeSelector.findData(self.choices[mode]), 0))
        self.rangeSelector.setToolTip(self.RANGE_TIPS[mode])

    # =====================================================================
    def plotChanged(self, index):
        self.fillRangeSelector()
        if self.wantsFullRange(): self.fullRangeWanted.emit()
        self.redraw()

    # =====================================================================
    def rangeChanged(self, index):
        self.choices[self.plotMode()] = self.rangeMode()
        if self.wantsFullRange(): self.fullRangeWanted.emit()
        self.redraw()

    # =====================================================================
    def ensureCanvas(self):
        if self.canvas is not None: return
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        figure = Figure(facecolor="#1e1f22", layout="constrained")
        self.canvas = FigureCanvasQTAgg(figure)
        self.canvas.setMinimumHeight(100)
        self.axes = figure.add_subplot(111)
        self.canvas.mpl_connect("button_press_event", self.plotClicked)
        self.panelLayout.addWidget(self.canvas, stretch=1)

    # =====================================================================
    def showSeries(self, values, *, trSeconds, title, frame, fullRange=None):
        """Plot values (one per frame), with trSeconds (None: unknown) and the frame shown; fullRange: the whole volume's (low, high), if known."""
        self.values, self.trSeconds, self.frame, self.fullRange = np.asarray(values, dtype=float), trSeconds, frame, fullRange
        self.title.setText(title)
        self.redraw()

    # =====================================================================
    def setFullRange(self, fullRange):
        """The whole volume's (low, high), once read: redraw a time series shown over the full range."""
        self.fullRange = fullRange
        if self.plotMode() == "series" and self.rangeMode() == "full": self.redraw()

    # =====================================================================
    def redraw(self):
        """Draw the plot chosen of the values shown."""
        if self.values is None: return
        self.ensureCanvas()
        axes = self.axes
        axes.clear()
        axes.set_axis_on()
        axes.set_facecolor("#111214")
        if self.plotMode() == "fourier": self.drawFourier(axes)
        else: self.drawSeries(axes)
        axes.tick_params(colors="#9aa0a6", labelsize=9)
        for spine in axes.spines.values(): spine.set_color("#6b7078")
        axes.grid(True, color="#3a3d42", linewidth=0.6)
        self.canvas.draw_idle()

    # =====================================================================
    def drawSeries(self, axes):
        """The values against time (TR known) or frame number, marking the frame shown, over the vertical range chosen."""
        values = self.values
        self.step = self.trSeconds or 1.0
        times = np.arange(len(values)) * self.step
        axes.plot(times, values, color="#4a8cff", linewidth=1.2, marker="o" if len(values) <= 40 else None, markersize=3)
        self.frameLine = axes.axvline(self.frame * self.step, color="#f0c674", linewidth=1, linestyle="--")
        axes.set_xlim(times[0], times[-1] if len(times) > 1 else self.step)
        axes.set_xlabel("Time (s)" if self.trSeconds else "Frame (number)", color="#eaecef", fontsize=10)
        axes.set_ylabel("Image intensity", color="#eaecef", fontsize=10)
        finite = values[np.isfinite(values)]
        if finite.size == 0: return
        low, high = float(finite.min()), float(finite.max())
        mode = self.rangeMode()
        if mode == "full" and self.fullRange is not None:
            low, high = self.fullRange
            pad = 0.0
        else:
            pad = (high - low) * 0.05 or max(abs(high) * 0.05, 1.0)
        if mode == "zero":
            # from 0 (or below it, for negative values) to the max
            low, high = min(0.0, low - pad if low < 0 else 0.0), max(0.0, high + pad)
        else:
            low, high = low - pad, high + pad
        if high <= low: high = low + 1.0
        axes.set_ylim(low, high)

    # =====================================================================
    def drawFourier(self, axes):
        """The one-sided amplitude (or power) spectrum: frequencies from 1/(n TR) to the Nyquist frequency, without the zero frequency term."""
        self.frameLine = None
        values = self.values.copy()
        finite = np.isfinite(values)
        values[~finite] = values[finite].mean() if finite.any() else 0.0
        count = len(values)
        amplitude = np.abs(np.fft.rfft(values - values.mean())) / count
        # one-sided: each frequency but 0 and (for an even count) the Nyquist frequency counts twice, so a sinusoid of amplitude A peaks at A
        amplitude[1:] *= 2
        if count % 2 == 0: amplitude[-1] /= 2
        frequencies = np.fft.rfftfreq(count, d=self.trSeconds or 1.0)[1:]
        amplitude = amplitude[1:]
        shown = amplitude ** 2 if self.rangeMode() == "power" else amplitude
        axes.plot(frequencies, shown, color="#4a8cff", linewidth=1.2, marker="o" if len(frequencies) <= 40 else None, markersize=3)
        axes.set_xlim(0, frequencies[-1] if len(frequencies) else 1)
        axes.set_ylim(0, float(shown.max()) * 1.05 if len(shown) and shown.max() > 0 else 1.0)
        axes.set_xlabel("Temporal frequency (Hz)" if self.trSeconds else "Temporal frequency\n(cycles per frame)", color="#eaecef", fontsize=10)
        axes.set_ylabel("Power\n(image intensity²)" if self.rangeMode() == "power" else "Amplitude\n(image intensity)", color="#eaecef", fontsize=10)

    # =====================================================================
    def showMessage(self, text):
        """Text in place of a time series (e.g. a scan of one frame)."""
        self.title.setText(text)
        self.values, self.frameLine = None, None
        if self.axes is not None:
            self.axes.clear()
            self.axes.set_axis_off()
            self.canvas.draw_idle()

    # =====================================================================
    def setFrame(self, frame):
        """Move the mark to the frame shown in the views (a time series only)."""
        self.frame = frame
        if self.frameLine is None: return
        self.frameLine.set_xdata([frame * self.step] * 2)
        self.canvas.draw_idle()

    # =====================================================================
    def plotClicked(self, event):
        if event.inaxes is self.axes and event.xdata is not None and event.button == 1 and self.frameLine is not None:
            self.frameChosen.emit(int(round(event.xdata / self.step)))


###########################################################################
class _pglStatusBox(QLabel):
    """The top bar's status box: what the viewer is doing, with a blue bar filling it from the left as far along as the work is
    (setFraction; None draws none, for work whose progress is not known)."""
    FILL, BACKGROUND = "#24497f", "#1e1f22"

    # =====================================================================
    def __init__(self):
        super().__init__()
        self.setObjectName("statusBox")
        self.fraction = None

    # =====================================================================
    def setFraction(self, fraction):
        fraction = None if fraction is None else min(max(float(fraction), 0.0), 1.0)
        if fraction == self.fraction: return
        self.fraction = fraction
        self.update()

    # =====================================================================
    def paintEvent(self, event):
        # its background, and the bar, under the style's border and the text (the style sheet leaves the background clear)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        outline = QPainterPath(); outline.addRoundedRect(rect, 4, 4)
        painter.fillPath(outline, QColor(self.BACKGROUND))
        if self.fraction:
            painter.setClipPath(outline)
            painter.fillRect(QRectF(rect.left(), rect.top(), rect.width() * self.fraction, rect.height()), QColor(self.FILL))
        painter.end()
        super().paintEvent(event)


class _pglPaneDivider(QFrame):
    """A divider above a pane at the bottom of a window, drawn as _pglPaneSplitter's are: its arrow (or a click anywhere on it) hides
    the pane, giving its room to what is above, and shows it again at its own height. The arrow points down while the pane is shown
    and up while it is hidden. Unlike a splitter's divider, there is nothing to drag: the pane is always as tall as its contents."""
    toggled = Signal(bool)

    # =====================================================================
    def __init__(self, pane, paneName):
        super().__init__()
        self.pane, self.paneName = pane, paneName
        # kept here: Qt counts a pane not yet in a shown window as hidden
        self.shown = True
        self.setObjectName("paneDivider")
        self.setAttribute(Qt.WA_Hover, True)
        self.setFixedHeight(14)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch(1)
        self.tab = QToolButton(self)
        self.tab.setObjectName("paneTab")
        self.tab.setAutoRaise(True)
        # the whole divider takes the click, the arrow included
        self.tab.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.tab.setFixedSize(36, 14)
        layout.addWidget(self.tab, alignment=Qt.AlignCenter)
        layout.addStretch(1)
        self.updateTab()

    # =====================================================================
    def paneShown(self):
        return self.shown

    # =====================================================================
    def setPaneShown(self, shown):
        """Show or hide the pane."""
        self.shown = bool(shown)
        self.pane.setHidden(not self.shown)
        self.updateTab()
        self.toggled.emit(bool(shown))

    # =====================================================================
    def updateTab(self):
        shown = self.paneShown()
        self.tab.setArrowType(Qt.DownArrow if shown else Qt.UpArrow)
        self.tab.setAccessibleName(f"{'Hide' if shown else 'Show'} the {self.paneName}")
        self.setToolTip(f"Click to {'hide the ' + self.paneName + ', making room for the views' if shown else 'show the ' + self.paneName + ' again'}")

    # =====================================================================
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()): self.setPaneShown(not self.paneShown())


class _pglArrowKeysFilter(QObject):
    """Keeps the arrow keys the viewer's (pglVolumeViewer.arrowPressed) when a number box has the keyboard: its text field would take
    Left and Right to move its typing cursor, so they did nothing in the viewer once a box (contrast, coordinates, ...) was clicked.
    Left and Right go to the box only while its number is being typed (its text changed and not yet entered)."""

    # =====================================================================
    def eventFilter(self, watched, event):
        if event.type() == QEvent.ShortcutOverride and event.key() in (Qt.Key_Left, Qt.Key_Right) and isinstance(watched, QAbstractSpinBox):
            editor = watched.lineEdit()
            if editor is None or not editor.isModified():
                event.ignore()
                return True
        return False


###########################################################################
class _pglSliderRow(QWidget):
    """A labeled slider with a spin box beside it, kept in step: a position, frame or scan.

    play adds a play/pause button (playToggled). ends sets small labels at
    the slider's ends (e.g. "L" and "R").
    """
    valueChanged = Signal(int)
    playToggled = Signal(bool)
    LABEL_WIDTH = 150
    # the "of …" label beside the spin box: fixed, so the slider does not resize as its text changes
    OF_WIDTH = 190
    # room at the right end for an extra control (e.g. the frame rate), kept in every row so the sliders line up
    EXTRA_WIDTH = 84

    # =====================================================================
    def __init__(self, label, *, play=False, extra=None):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.playButton = None
        if play:
            self.playButton = QToolButton()
            self.playButton.setCheckable(True)
            self.playButton.setText("▶")
            self.playButton.setFixedSize(28, 24)
            self.playButton.setToolTip("Play / pause")
            self.playButton.toggled.connect(self.togglePlay)
            layout.addWidget(self.playButton)
        self.label = QLabel(label)
        self.label.setFixedWidth(self.LABEL_WIDTH - (36 if play else 0))
        layout.addWidget(self.label)
        self.leftEnd, self.rightEnd = QLabel(), QLabel()
        for end in (self.leftEnd, self.rightEnd):
            end.setObjectName("sliderEnd")
            end.setFixedWidth(14)
            end.setAlignment(Qt.AlignCenter)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.spin = QSpinBox()
        self.spin.setFixedWidth(84)
        self.spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        _steadyNumbers(self.spin)
        self.spin.setKeyboardTracking(False)
        self.ofLabel = QLabel()
        self.ofLabel.setObjectName("ofLabel")
        self.ofLabel.setFixedWidth(self.OF_WIDTH)
        # against its right end, which alignToAlpha lines up with the surfaces rows' α
        self.ofLabel.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        _steadyNumbers(self.ofLabel)
        layout.addWidget(self.leftEnd)
        layout.addWidget(self.slider, stretch=1)
        layout.addWidget(self.rightEnd)
        layout.addWidget(self.spin)
        layout.addWidget(self.ofLabel)
        slot = extra if extra is not None else QWidget()
        slot.setFixedWidth(self.EXTRA_WIDTH)
        layout.addWidget(slot)
        self.slider.valueChanged.connect(self.sliderChanged)
        self.spin.valueChanged.connect(self.spinChanged)

    # =====================================================================
    def alignToAlpha(self, offset):
        """Shorten the row so that its "of …" text ends where an α label begins offset pixels from the row's right end (the surfaces
        rows', _pglSurfaceRow.alphaOffset): the slider gives up the room, and the extra control (e.g. the frame rate) stands past it."""
        layout = self.layout()
        layout.setContentsMargins(0, 0, max(0, offset - layout.spacing() - self.EXTRA_WIDTH), 0)

    # =====================================================================
    def sliderChanged(self, value):
        with QSignalBlocker(self.spin): self.spin.setValue(value)
        self.valueChanged.emit(value)

    # =====================================================================
    def spinChanged(self, value):
        with QSignalBlocker(self.slider): self.slider.setValue(value)
        self.valueChanged.emit(value)

    # =====================================================================
    def togglePlay(self, playing):
        self.playButton.setText("❚❚" if playing else "▶")
        self.playToggled.emit(playing)

    # =====================================================================
    def setPlaying(self, playing):
        if self.playButton is None: return
        with QSignalBlocker(self.playButton): self.playButton.setChecked(playing)
        self.playButton.setText("❚❚" if playing else "▶")

    # =====================================================================
    def setState(self, value, count, *, label=None, of=None, ends=("", ""), inverted=False):
        """Set the range (0 to count-1), the value and the labels, without sending valueChanged."""
        with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
            self.slider.setRange(0, max(count - 1, 0))
            self.spin.setRange(0, max(count - 1, 0))
            self.slider.setInvertedAppearance(inverted)
            self.slider.setInvertedControls(inverted)
            self.slider.setValue(int(value))
            self.spin.setValue(int(value))
        if label is not None: self.label.setText(label)
        text = of if of is not None else f"of {count}"
        # a long scan name is shortened to fit, and shown whole in the tooltip
        self.ofLabel.setText(self.ofLabel.fontMetrics().elidedText(text, Qt.ElideMiddle, self.OF_WIDTH))
        self.ofLabel.setToolTip(text)
        self.leftEnd.setText(ends[0]); self.rightEnd.setText(ends[1])


###########################################################################
# ROIs: default colors, the ROI dialog and the ROI panel
###########################################################################
# the colors ROIs are given by default, far apart from one another on a gray anatomy (picked so that touching ROIs differ)
_ROI_PALETTE = ((0.93, 0.17, 0.17), (0.16, 0.56, 1.0), (1.0, 0.84, 0.0), (0.15, 0.78, 0.30), (0.71, 0.33, 0.96), (1.0, 0.50, 0.05),
                (0.0, 0.86, 0.86), (1.0, 0.42, 0.76), (0.62, 0.88, 0.10), (0.58, 0.38, 0.20), (0.36, 0.36, 0.96), (0.55, 0.80, 1.0))


# =========================================================================
def _roiStem(roi):
    """An ROI's name without its hemisphere (lV1 and rV1 are V1): pglMRIROI.stem of its name and hemisphere."""
    from .pglMRI import pglMRIROI
    return pglMRIROI.stem(roi["name"], roi.get("hemisphere"))


# =========================================================================
def _labColors(rgb):
    """sRGB colors (n, 3; 0-1) in CIE L*a*b* (D65), where distances follow how different colors look."""
    rgb = np.asarray(rgb, dtype=float)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


# =========================================================================
def _roiNeighbors(rois, families, faces=None):
    """Which families of ROIs touch: pairs (a, b) of families[i] whose voxels are next to each other (26 neighbors) or overlap, or
    whose surface vertices are (vertex ROIs: on one triangle of the surfaces, faces {hemisphere: (m, 3)}, or shared).

    The voxel ROIs of each space are put on one grid (its finest voxel
    size, through each ROI's roi2space) and compared there.
    """
    pairs = _vertexNeighbors(rois, families, faces or {})
    bySpace = {}
    for index, roi in enumerate(rois):
        if roi.get("roiType", "voxels") == "voxels" and len(roi["coords"]): bySpace.setdefault(roi["space"], []).append(index)
    # half of the 26 neighbors (the other half is the same pairs the other way round)
    offsets = [offset for offset in np.ndindex(3, 3, 3) if offset > (1, 1, 1)]
    for indices in bySpace.values():
        step = min(float(np.linalg.norm(np.asarray(rois[index]["roi2space"], dtype=float)[:3, :3], axis=0).min()) for index in indices)
        cells, labels = [], []
        for index in indices:
            matrix = np.asarray(rois[index]["roi2space"], dtype=float)
            millimeters = np.asarray(rois[index]["coords"], dtype=float) @ matrix[:3, :3].T + matrix[:3, 3]
            cells.append(np.rint(millimeters / step).astype(np.int64)); labels.append(np.full(len(millimeters), families[index] + 1, dtype=np.int32))
        cells, labels = np.concatenate(cells), np.concatenate(labels)
        cells -= cells.min(axis=0) - 1
        shape = tuple(int(size) for size in cells.max(axis=0) + 2)
        # ROIs far apart on a fine grid: too large a box to compare (they keep the colors they get without neighbors)
        if math.prod(shape) > 64_000_000: continue
        # each cell labeled with a family drawn there (where ROIs overlap, the last; overlaps are found below)
        volume = np.zeros(shape, dtype=np.int32)
        volume[tuple(cells.T)] = labels
        for offset in offsets:
            here = tuple(slice(max(0, 1 - o), shape[k] - max(0, o - 1)) for k, o in enumerate(offset))
            there = tuple(slice(max(0, o - 1), shape[k] - max(0, 1 - o)) for k, o in enumerate(offset))
            a, b = volume[here], volume[there]
            touching = (a > 0) & (b > 0) & (a != b)
            if touching.any():
                for code in np.unique(a[touching].astype(np.int64) * 1_000_000 + b[touching]): pairs.add((int(code // 1_000_000) - 1, int(code % 1_000_000) - 1))
        # ROIs that overlap (e.g. V1 of both hemispheres, and lV1): cells claimed by more than one family
        order = np.lexsort(cells.T[::-1])
        sortedCells, sortedLabels = cells[order], labels[order]
        same = np.all(sortedCells[1:] == sortedCells[:-1], axis=1) & (sortedLabels[1:] != sortedLabels[:-1])
        for code in np.unique(sortedLabels[:-1][same].astype(np.int64) * 1_000_000 + sortedLabels[1:][same]): pairs.add((int(code // 1_000_000) - 1, int(code % 1_000_000) - 1))
    return {(a, b) if a < b else (b, a) for a, b in pairs if a != b}


# =========================================================================
def _vertexNeighbors(rois, families, faces):
    """Pairs (a, b) of families[i] of vertex ROIs that share a vertex or a triangle edge of a hemisphere's surface (faces {hemisphere: (m, 3)})."""
    from scipy import sparse
    pairs, count = set(), max(families, default=-1) + 1
    for side, sideFaces in faces.items():
        members = [(index, np.asarray(roi["vertices"][side])) for index, roi in enumerate(rois) if roi.get("roiType") == "vertices" and len((roi.get("vertices") or {}).get(side, ()))]
        if len({families[index] for index, _ in members}) < 2: continue
        sideFaces = np.asarray(sideFaces, dtype=np.int64)
        vertexCount = int(max(sideFaces.max(), max(int(vertices.max()) for _, vertices in members))) + 1
        # each vertex's families (vertices × families), and which vertices are joined (an edge of a triangle, or the vertex itself)
        rows = np.concatenate([vertices for _, vertices in members])
        columns = np.concatenate([np.full(len(vertices), families[index]) for index, vertices in members])
        membership = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)), shape=(vertexCount, count))
        edges = sideFaces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        joined = sparse.csr_matrix((np.ones(len(edges), dtype=np.float32), (edges[:, 0], edges[:, 1])), shape=(vertexCount, vertexCount))
        joined = joined + joined.T + sparse.identity(vertexCount, dtype=np.float32, format="csr")
        touching = (membership.T @ joined @ membership).tocoo()
        pairs.update((int(a), int(b)) for a, b in zip(touching.row, touching.col) if a != b)
    return pairs


# =========================================================================
def _roiContrastColors(rois, pairHemispheres=True, faces=None):
    """Default colors for ROIs (one (r, g, b) each), from _ROI_PALETTE, so that ROIs that touch look different.

    With pairHemispheres, the ROIs of a group whose names differ only by
    hemisphere (lV1, rV1 and V1: _roiStem) are one family with one color.
    faces ({hemisphere: (m, 3)}, the surfaces' triangles) tells which vertex
    ROIs touch. The families are colored most constrained first (the most colored
    neighbors), then the largest (so the largest get the palette's first
    colors), each with the palette color farthest (CIE L*a*b*) from its
    neighbors' (any far enough counts as far), then the one used least, so
    colors repeat only between ROIs apart. ROIs in a family of areas (a
    colorGroup, e.g. the early visual areas) take their color in its scheme
    (groupColor, pglMRIROI.groupColor) instead.
    """
    keys = [(roi["group"], roi.get("checkpoint"), _roiStem(roi) if pairHemispheres else roi["name"]) for roi in rois]
    familyOf = {key: number for number, key in enumerate(dict.fromkeys(keys))}
    families = [familyOf[key] for key in keys]
    neighbors, sizes = [set() for _ in familyOf], np.zeros(len(familyOf))
    for a, b in _roiNeighbors(rois, families, faces): neighbors[a].add(b); neighbors[b].add(a)
    for index, roi in enumerate(rois): sizes[families[index]] += roi["vertexCount"] if roi.get("roiType") == "vertices" else len(roi["coords"])
    lab = _labColors(_ROI_PALETTE)
    chosen, used = {}, np.zeros(len(_ROI_PALETTE))
    remaining = set(range(len(familyOf)))
    while remaining:
        family = max(remaining, key=lambda f: (len({chosen[n] for n in neighbors[f] if n in chosen}), sizes[f], -f))
        remaining.discard(family)
        around = [chosen[n] for n in neighbors[family] if n in chosen]
        distance = np.min(np.linalg.norm(lab[:, None] - lab[around][None], axis=-1), axis=1) if around else np.full(len(lab), np.inf)
        color = min(range(len(lab)), key=lambda c: (-min(distance[c], 45.0), used[c], c))
        chosen[family] = color
        used[color] += 1
    return [tuple(roi["groupColor"]) if roi.get("groupColor") is not None else tuple(_ROI_PALETTE[chosen[family]]) for roi, family in zip(rois, families)]


# =========================================================================
def _swatchIcon(color, size=14):
    """A square icon of a color ((r, g, b), 0-1), with a thin border."""
    from PySide6.QtGui import QIcon, QPixmap
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor("#6b7078"))
    painter = QPainter(pixmap)
    painter.fillRect(1, 1, size - 2, size - 2, QColor.fromRgbF(*[float(value) for value in color[:3]]))
    painter.end()
    return QIcon(pixmap)


###########################################################################
# the width of the surfaces rows' hemisphere selectors and the 3D view's planes selector, which line up under one another
SELECTOR_WIDTH = 108

# the colors each surfaces row draws the white matter and pial surfaces in by default (the settings dialog changes them): bright on the
# slices' outlines, one pale (shaded) color for the 3D view's solid surfaces
SURFACE_COLORS = {"outlines": {"white": "#f6f435", "pial": "#ff2a2a"}, "surfaces": {"white": "#b5c3d3", "pial": "#b5c3d3"}}
SURFACE_ROWS = (("outlines", "Slice outlines"), ("surfaces", "3D surfaces"))

# what the arrow keys do (the settings dialog's Arrow keys), for each pair of them: move the cursor left/right, inferior/superior or
# anterior/posterior (Right and Up toward R, S and A, the ends the views draw on screen right and up), step the active view's slice,
# the scan or the frame; by step (voxels, slices, scans or frames), wrapping around at the ends when chosen. Kept between sessions.
ARROW_ACTIONS = (("leftRight", "Shift left/right"), ("inferiorSuperior", "Shift inferior/superior"), ("anteriorPosterior", "Shift anterior/posterior"),
                 ("slice", "Slice (the active view's)"), ("scan", "Scan"), ("frame", "Frame"))
# the view whose slice each shift steps (it slices across that axis)
ARROW_SHIFT_VIEWS = {"leftRight": "sagittal", "inferiorSuperior": "axial", "anteriorPosterior": "coronal"}
ARROW_PAIRS = (("horizontal", "Left/right arrows"), ("vertical", "Up/down arrows"))
ARROW_KEYS = {"horizontal": {"action": "frame", "step": 1, "wrap": False}, "vertical": {"action": "slice", "step": 1, "wrap": False}}
ARROW_STEP_MAX = 100


class _pglViewerSettings(QDialog):
    """The viewer's settings (the Settings button in the top bar): how the scan is drawn (the viewer's own colormap, contrast and
    gamma controls, which the Display section holds; the contrast is the shown scan's), and, kept between sessions, the colors surfaces are drawn in by default
    (the white matter surface's and the pial surface's), for the slice outlines and for the 3D surfaces, each row with Apply giving
    the viewer's surfaces of that row those colors; and what the arrow keys do (ARROW_ACTIONS), each pair with its step and Wrap."""

    # =====================================================================
    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer = viewer
        self.setWindowTitle("Viewer settings")
        self.setPalette(_pglTraitsDialog._darkPalette())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        # how the scan is drawn: the viewer's controls, moved here (they stay the viewer's, which keeps them up to date)
        title = QLabel("Display"); title.setStyleSheet("font-weight: bold;")
        layout.addWidget(title)
        display = QGridLayout(); display.setHorizontalSpacing(8); display.setVerticalSpacing(8)
        display.addWidget(QLabel("Colormap"), 0, 0); display.addWidget(viewer.colormapSelector, 0, 1, 1, 4, Qt.AlignLeft)
        display.addWidget(QLabel("Contrast"), 1, 0)
        display.addWidget(viewer.windowLow, 1, 1); display.addWidget(QLabel("to"), 1, 2); display.addWidget(viewer.windowHigh, 1, 3); display.addWidget(viewer.autoButton, 1, 4)
        display.addWidget(QLabel("Gamma (γ)"), 2, 0); display.addWidget(viewer.gammaSpin, 2, 1)
        display.setColumnStretch(5, 1)
        layout.addLayout(display)
        for widget in (viewer.colormapSelector, viewer.windowLow, viewer.windowHigh, viewer.autoButton, viewer.gammaSpin): widget.show()
        title = QLabel("Surface colors"); title.setStyleSheet("font-weight: bold;")
        layout.addWidget(title)
        grid = QGridLayout(); grid.setHorizontalSpacing(14); grid.setVerticalSpacing(8)
        self.colorButtons = {}
        for column, text in ((1, "White matter"), (2, "Pial")): grid.addWidget(QLabel(text), 0, column, Qt.AlignCenter)
        for row, (rowKey, rowText) in enumerate(SURFACE_ROWS, start=1):
            grid.addWidget(QLabel(rowText), row, 0)
            for column, (surface, text) in enumerate((("white", "white matter surface"), ("pial", "pial surface")), start=1):
                button = _pglColorButton(viewer.defaultSurfaceColors[rowKey][surface], f"the {text} in the {rowText.lower()}, by default")
                button.colorChosen.connect(partial(viewer.setDefaultSurfaceColor, rowKey, surface))
                grid.addWidget(button, row, column, Qt.AlignCenter)
                self.colorButtons[rowKey, surface] = button
            apply = QPushButton("Apply"); apply.setAutoDefault(False)
            apply.setToolTip(f"Give the viewer's {rowText.lower()} these colors")
            apply.clicked.connect(partial(viewer.applySurfaceColors, rowKey))
            grid.addWidget(apply, row, 3)
        grid.setColumnStretch(4, 1)
        layout.addLayout(grid)
        # what each pair of arrow keys does, by how much, and whether it wraps around at the ends (ARROW_ACTIONS)
        title = QLabel("Arrow keys"); title.setStyleSheet("font-weight: bold;")
        layout.addWidget(title)
        arrows = QGridLayout(); arrows.setHorizontalSpacing(14); arrows.setVerticalSpacing(8)
        arrows.addWidget(QLabel("Step"), 0, 2, Qt.AlignCenter)
        self.arrowControls = {}
        for row, (pair, text) in enumerate(ARROW_PAIRS, start=1):
            setting = viewer.arrowKeys[pair]
            arrows.addWidget(QLabel(text), row, 0)
            action = QComboBox()
            for key, label in ARROW_ACTIONS: action.addItem(label, key)
            action.setCurrentIndex(max(action.findData(setting["action"]), 0))
            action.setToolTip(f"What the {text.lower()} do; Right and Up shift toward the right, superior and anterior")
            action.currentIndexChanged.connect(lambda index, pair=pair, combo=action: viewer.setArrowKey(pair, action=combo.itemData(index)))
            step = QSpinBox(); step.setRange(1, ARROW_STEP_MAX); step.setValue(setting["step"])
            step.setToolTip("How far each press moves: voxels of the shown scan for a shift or a slice, or scans, or frames")
            step.valueChanged.connect(lambda value, pair=pair: viewer.setArrowKey(pair, step=value))
            wrap = QCheckBox("Wrap"); wrap.setChecked(setting["wrap"])
            wrap.setToolTip("Past the last slice, scan or frame, go on from the first (and back from the first to the last)")
            wrap.toggled.connect(lambda checked, pair=pair: viewer.setArrowKey(pair, wrap=checked))
            arrows.addWidget(action, row, 1); arrows.addWidget(step, row, 2); arrows.addWidget(wrap, row, 3)
            self.arrowControls[pair] = (action, step, wrap)
        arrows.setColumnStretch(4, 1)
        layout.addLayout(arrows)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        closeButton = QPushButton("Close"); closeButton.setAutoDefault(False); closeButton.clicked.connect(self.close)
        buttons.addWidget(closeButton)
        layout.addLayout(buttons)
        self.resize(max(420, self.sizeHint().width()), self.sizeHint().height())


###########################################################################
class _pglROIDialog(QDialog):
    """The ROIs dialog (the ROIs button): which ROIs are drawn, and each one's color.

    The ROIs are listed by group, each checked to draw it, with its color
    (click it to choose another) and its size (voxels, or surface vertices).
    In a group, each row is one area (pglMRIROI.stem: V1 for V1, lV1 and rV1)
    in three columns: the ROI of both hemispheres (or of none recorded),
    the left hemisphere's and the right's, so an atlas's areas line up
    (CELLS). The first row of each group has All and None over each column,
    drawing all of the group's ROIs in it, or none. A filter narrows the
    list. With "Same color for both hemispheres", ROIs whose names differ only
    by hemisphere (lV1, rV1 and V1) share their color, by default and when
    one is changed. Reset colors gives every ROI its default color again,
    chosen so that ROIs that touch look different. Changes show at once.
    """
    # each row's cells: the ROIs of both hemispheres, of the left and of the right, each a name (checked to draw it), color and size
    CELLS = (("both", "Both"), ("left", "Left"), ("right", "Right"))
    CELLWIDTH = 3

    # =====================================================================
    def __init__(self, viewer):
        from PySide6.QtWidgets import QLineEdit, QTreeWidget
        super().__init__(viewer)
        self.viewer = viewer
        self.setWindowTitle("ROIs")
        self.setPalette(_pglTraitsDialog._darkPalette())
        self.resize(860, 620)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        self.filterEdit = QLineEdit(); self.filterEdit.setPlaceholderText("Filter by name or label"); self.filterEdit.setClearButtonEnabled(True)
        self.filterEdit.textChanged.connect(self.applyFilter)
        layout.addWidget(self.filterEdit)
        self.tree = QTreeWidget()
        # the cells' columns, then an empty one taking the room left (so each size stays beside its name)
        self.tree.setColumnCount(len(self.CELLS) * self.CELLWIDTH + 1)
        self.tree.setHeaderLabels([text for _, title in self.CELLS for text in (title, "", "")] + [""])
        # (rows of their own heights: each group's row of buttons is taller)
        self.tree.setRootIsDecorated(True); self.tree.setUniformRowHeights(False); self.tree.setAlternatingRowColors(False)
        self.tree.header().setStretchLastSection(True)
        self.tree.setToolTip("Check an ROI to draw it; click its color to choose another")
        layout.addWidget(self.tree, stretch=1)
        self.tree.header().sectionResized.connect(lambda *args: self.placeCellButtons())
        self.tree.header().geometriesChanged.connect(self.placeCellButtons)
        self.tree.horizontalScrollBar().valueChanged.connect(lambda value: self.placeCellButtons())
        self.tree.itemExpanded.connect(lambda item: QTimer.singleShot(0, self.placeCellButtons))
        self.pairCheck = QCheckBox("Same color for both hemispheres (lV1, rV1 and V1)")
        self.pairCheck.setToolTip("ROIs whose names differ only by hemisphere share their color: by default, and when one of them is given another")
        layout.addWidget(self.pairCheck)
        buttons = QHBoxLayout()
        for text, tip, slot in (("Show all", "Draw every ROI listed (those the filter shows)", partial(self.showListed, True)),
                                ("Hide all", "Draw none of the ROIs listed (those the filter shows)", partial(self.showListed, False)),
                                ("Reset colors", "Give every ROI its default color again (touching ROIs look different)", self.viewer.resetROIColors)):
            button = QPushButton(text); button.setToolTip(tip); button.setAutoDefault(False); button.clicked.connect(slot)
            buttons.addWidget(button)
        buttons.addStretch(1)
        closeButton = QPushButton("Close"); closeButton.setAutoDefault(False); closeButton.clicked.connect(self.close)
        buttons.addWidget(closeButton)
        layout.addLayout(buttons)
        self.items, self.applying = {}, False
        self.fill()
        self.tree.itemChanged.connect(self.itemChanged)
        self.tree.itemClicked.connect(self.itemClicked)
        self.pairCheck.toggled.connect(self.viewer.setPairHemispheres)
        self.sync()

    # =====================================================================
    def fill(self):
        """One item per group (from this session, or the checkpoint with the canonical anatomy), with its ROIs under it, one area per
        row: its ROIs of both hemispheres, the left and the right side by side (a second row when an area has two of one side)."""
        from PySide6.QtWidgets import QTreeWidgetItem
        groups = {}
        for index, roi in enumerate(self.viewer.rois): groups.setdefault((roi["group"], roi.get("checkpoint")), []).append(index)
        sides = [side for side, _ in self.CELLS]
        # self.items: each ROI's (row item, cell); self.groupItems: each group's item and its ROIs
        self.groupItems, self.sideOf, self.buttonRows = [], {}, []
        for (group, checkpoint), indices in groups.items():
            parent = QTreeWidgetItem([f"{group if checkpoint is None else f'{group} (checkpoint {checkpoint})'}  ·  {len(indices)} ROIs"])
            parent.setFlags(parent.flags() | Qt.ItemIsUserCheckable)
            parent.setToolTip(0, "This session's ROIs" if checkpoint is None else f"ROIs of checkpoint {checkpoint}, which holds the canonical anatomy this session is aligned to")
            self.tree.addTopLevelItem(parent)
            parent.setFirstColumnSpanned(True)
            self.groupItems.append((parent, indices))
            # first under it, All and None over each column: the group's ROIs in that column (placed over the columns: placeCellButtons)
            buttonRow = QTreeWidgetItem(); buttonRow.setFlags(Qt.ItemIsEnabled)
            parent.addChild(buttonRow)
            buttonRow.setFirstColumnSpanned(True)
            strip = QWidget(); strip.setFixedHeight(26)
            boxes = []
            for side, title in self.CELLS:
                box = QWidget(strip)
                boxLayout = QHBoxLayout(box); boxLayout.setContentsMargins(0, 0, 0, 0); boxLayout.setSpacing(4)
                which = {"both": "of both hemispheres (or of none recorded)", "left": "of the left hemisphere", "right": "of the right hemisphere"}[side]
                for text, shown in (("All", True), ("None", False)):
                    button = QToolButton(); button.setText(text)
                    button.setToolTip(f"Draw {'every' if shown else 'none of the'} ROI{'' if shown else 's'} of {group} {which} (those the filter lists)")
                    button.clicked.connect(partial(self.showSide, side, shown, indices))
                    boxLayout.addWidget(button)
                boxes.append(box)
            self.tree.setItemWidget(buttonRow, 0, strip)
            self.buttonRows.append((buttonRow, strip, boxes))
            # the rows: each area's ROIs by side, in the order the areas come (pglMRIROI.hemisphereRows, as pglMRI.printROIs lays them out)
            from .pglMRI import pglMRIROI
            rows = pglMRIROI.hemisphereRows([(self.viewer.rois[index]["name"], self.viewer.rois[index].get("hemisphere")) for index in indices])
            rows = [(stem, [None if position is None else indices[position] for position in cells]) for stem, cells in rows]
            for _, cells in rows:
                for cell, index in enumerate(cells):
                    if index is not None: self.sideOf[index] = sides[cell]
            for _, cells in rows:
                item = QTreeWidgetItem()
                for cell, index in enumerate(cells):
                    if index is None: continue
                    roi, column = self.viewer.rois[index], cell * self.CELLWIDTH
                    size = f"{roi['vertexCount']:,} vertices" if roi.get("roiType") == "vertices" else f"{roi.get('voxelCount', len(roi['coords'])):,} voxels"
                    item.setText(column, roi["name"]); item.setText(column + 2, size)
                    item.setData(column, Qt.UserRole, index)
                    item.setTextAlignment(column + 2, Qt.AlignRight | Qt.AlignVCenter)
                    item.setToolTip(column, roi.get("label") or roi["name"])
                    item.setToolTip(column + 1, "Click to choose its color")
                    self.items[index] = (item, column)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                parent.addChild(item)
            parent.setExpanded(True)
        # each column as wide as what it shows
        header = self.tree.header()
        for column in range(self.tree.columnCount() - 1): header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        # the empty last column takes the rest, so the header has no blank end and the right hemisphere's sizes stay beside their names
        header.setStretchLastSection(True)

    # =====================================================================
    def sync(self):
        """Show the viewer's state: which ROIs are drawn (and each group, all, some or none), their colors and whether hemispheres share colors."""
        with QSignalBlocker(self.tree):
            for index, (item, column) in self.items.items():
                item.setCheckState(column, Qt.Checked if index in self.viewer.roiShown else Qt.Unchecked)
                item.setIcon(column + 1, _swatchIcon(self.viewer.roiColor(index)))
            for parent, indices in self.groupItems:
                shown = sum(index in self.viewer.roiShown for index in indices)
                parent.setCheckState(0, Qt.Checked if shown == len(indices) else Qt.PartiallyChecked if shown else Qt.Unchecked)
        with QSignalBlocker(self.pairCheck): self.pairCheck.setChecked(self.viewer.pairHemispheres)

    # =====================================================================
    def itemChanged(self, item, column):
        """A check changed: an ROI's draws it or not; a group's draws all of its ROIs or none."""
        group = next((indices for parent, indices in self.groupItems if parent is item), None)
        if group is not None:
            shown = item.checkState(0) != Qt.Unchecked
            QTimer.singleShot(0, lambda: self.viewer.setROIsShown(self.viewer.roiShown | set(group) if shown else self.viewer.roiShown - set(group)))
            return
        if column % self.CELLWIDTH or self.applying: return
        self.applying = True
        QTimer.singleShot(0, self.applyChecks)

    # =====================================================================
    def applyChecks(self):
        self.applying = False
        self.viewer.setROIsShown({index for index, (item, column) in self.items.items() if item.checkState(column) == Qt.Checked})

    # =====================================================================
    def itemClicked(self, item, column):
        """A click on an ROI's color: choose another."""
        from PySide6.QtWidgets import QColorDialog
        if column % self.CELLWIDTH != 1: return
        index = item.data(column - 1, Qt.UserRole)
        if index is None: return
        roi = self.viewer.rois[index]
        color = QColorDialog.getColor(QColor.fromRgbF(*self.viewer.roiColor(index)), self, f"Color of {roi['name']}")
        if color.isValid(): self.viewer.setROIColor(index, (color.redF(), color.greenF(), color.blueF()))

    # =====================================================================
    def listed(self, index):
        """Whether the filter lists an ROI: its name or label has the filter's text (ignoring case)."""
        text = self.filterEdit.text().strip().lower()
        roi = self.viewer.rois[index]
        return not text or text in roi["name"].lower() or text in (roi.get("label") or "").lower()

    # =====================================================================
    def applyFilter(self, text):
        """List only the rows with an ROI the filter lists, and the groups that have one."""
        rows = {}
        for index, (item, _) in self.items.items(): rows[id(item)] = (item, rows.get(id(item), (item, False))[1] or self.listed(index))
        for item, shown in rows.values(): item.setHidden(not shown)
        buttonRows = {id(row) for row, _, _ in self.buttonRows}
        for parent, _ in self.groupItems:
            parent.setHidden(all(parent.child(child).isHidden() for child in range(parent.childCount()) if id(parent.child(child)) not in buttonRows))
        self.placeCellButtons()

    # =====================================================================
    def placeCellButtons(self):
        """Put each group's All and None buttons over its columns: the first column's where its ROIs' checks are, the others' over their
        names (where the tree has scrolled them)."""
        header = self.tree.header()
        for _, strip, boxes in self.buttonRows:
            left = strip.mapTo(self.tree.viewport(), QPoint(0, 0)).x()
            for cell, box in enumerate(boxes):
                box.adjustSize()
                x = 0 if cell == 0 else header.sectionViewportPosition(cell * self.CELLWIDTH) - left
                box.move(x, (strip.height() - box.height()) // 2)

    # =====================================================================
    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self.placeCellButtons)

    # =====================================================================
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.placeCellButtons()

    # =====================================================================
    def showSide(self, side, shown, indices):
        """A group's All or None over a column: draw all of the group's ROIs (indices) in it (both hemispheres', the left's or the right's)
        that the filter lists, or none of them."""
        chosen = {index for index in indices if self.sideOf.get(index) == side and self.listed(index)}
        self.viewer.setROIsShown(self.viewer.roiShown | chosen if shown else self.viewer.roiShown - chosen)

    # =====================================================================
    def showListed(self, shown):
        """Show all or hide all: the ROIs the filter lists."""
        listed = {index for index in self.items if self.listed(index)}
        self.viewer.setROIsShown(self.viewer.roiShown | listed if shown else self.viewer.roiShown - listed)


###########################################################################
# what the ROI panel's ? button shows: how an ROI's voxels in a scan are found (pglMRIROI.getScanCoords; the viewer computes them the same way)
_ROI_HELP = """
<h2>How an ROI's voxels are found</h2>
<p>An ROI is kept as what it was made from, and its voxels in a scan are worked out when the scan is shown, with the choices
under <b>Voxels in the scan</b>. Your analyses get exactly the same voxels with
<code>roi.getScanCoords(scan, depth=0.5, minCortexShare=0.5, minVolumeShare=None)</code>, and
<code>roi.getScanOverlap(scan, depth)</code> gives the shares below for every voxel the ROI touches.</p>

<h3>Two kinds of ROIs</h3>
<p><b>Surface ROIs</b> (e.g. the Benson atlas areas) are patches of the cortical surface: vertices of the canonical anatomy's
FreeSurfer surfaces. Every vertex has a position on the white matter surface and one on the pial surface, and the cortex lies
between them. V1 is lV1 and rV1 together.</p>
<p><b>Voxel ROIs</b> are voxels of a grid (e.g. drawn on an anatomy), with the transform from that grid into canonical space.</p>
<p>Both are on one canonical anatomy, and a scan shows them only when it is aligned to that anatomy
(<code>mriAlignToCanonical</code>), through its alignment.</p>

<h3>Cortex share and volume share</h3>
<p>For each voxel of the scan, the ROI's part of it is measured two ways, each from 0 to 1:</p>
<ul>
<li><b>Cortex share</b>: of the cortex in this voxel, the share that is the ROI. A voxel on the border of V1 and V2 with 70% of
its cortex in V1 has cortex share 0.7 for V1 and 0.3 for V2.</li>
<li><b>Volume share</b>: of this voxel's volume, the share the ROI fills. A voxel with a sliver of V1 cortex in one corner and
the rest white matter has cortex share 1 (all its cortex is V1) but volume share about 0.1.</li>
</ul>
<p>A voxel is in the ROI when its cortex share is <i>more than</i> <b>Cortex share</b> and, with <b>Volume share</b> checked,
its volume share is more than that too. More than half (0.5, the default) gives each voxel to at most one of ROIs that do not
overlap, so V1 and V2 never share a voxel; 0 keeps every voxel the ROI touches. Checking <b>Volume share</b> also drops voxels
that are mostly white matter or CSF.</p>

<h3>Depth</h3>
<p>Depth says where through the cortex it is sampled: 0 is the white matter surface, 1 the pial surface, 0.5 halfway (the
default). At <b>one depth</b> the cortex is a sheet: a voxel counts when the sheet passes through it, and since a sheet has no
volume there is no volume share. A <b>depth range</b> (e.g. 0 to 1) samples the cortex at several depths, no more than half a
voxel apart through the thickest cortex, each standing for its slab of cortex; the cortex then has a volume, so the volume
share applies.</p>

<h3>How it is computed: surface ROIs</h3>
<ol>
<li>At each depth, every vertex is moved that fraction of the way from its white matter position to its pial position, giving
a surface through the cortex.</li>
<li>Each triangle of that surface is divided into smaller ones, so the sample points are no more than half the scan's smallest
voxel edge apart; no voxel the cortex passes through is missed.</li>
<li>Each point stands for an equal part of its triangle's area (across a depth range, that area × the cortex's thickness there ×
its slab: a volume) and belongs to the triangle corner, the vertex, it is nearest.</li>
<li>Each point is taken into the scan through its alignment and counted in the voxel it falls in.</li>
<li>For each voxel: cortex share = the ROI's points' part / all the cortex's points' part there (of every ROI or none);
volume share = the ROI's cortex volume there / the voxel's volume.</li>
</ol>

<h3>How it is computed: voxel ROIs</h3>
<p>Each scan voxel near the ROI is divided into k×k×k equal sub-cells (k at least 4, so the sub-cells' centers are no more than
half an ROI voxel apart). Each center is taken into the ROI's grid, and the volume share is the fraction of centers that land in
ROI voxels: how much of the scan voxel the ROI covers. A voxel ROI has no cortex share and no depth; its voxels are those with
volume share more than 0.5, or more than <b>Volume share</b> when that is checked.</p>
"""


###########################################################################
class _pglROIHelp(QDialog):
    """The ROI panel's ? button: how an ROI's voxels in a scan are found (_ROI_HELP), in a window of its own beside the viewer."""

    # =====================================================================
    def __init__(self, parent):
        from PySide6.QtWidgets import QTextBrowser
        super().__init__(parent)
        self.setWindowTitle("How an ROI's voxels are found")
        self.setPalette(_pglTraitsDialog._darkPalette())
        self.resize(620, 720)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        text = QTextBrowser(); text.setObjectName("roiHelp"); text.setOpenExternalLinks(False)
        text.setStyleSheet(_pglTextSizes("QTextBrowser#roiHelp { background-color: #1e1f22; color: #dfe1e5; border: none; padding: 12px 16px; font-size: 13px; }"))
        text.document().setDefaultStyleSheet("h2 { color: #eaecef; } h3 { color: #eaecef; margin-top: 14px; } code { color: #f0c674; } li { margin-bottom: 4px; }")
        text.setHtml(_ROI_HELP)
        layout.addWidget(text)


###########################################################################
class _pglROIPanel(QWidget):
    """The ROI pane, to the left of the views: an ROI chosen (or the one clicked in, with Follow the cursor) described (a surface
    ROI's with its cortical thickness); how its voxels in the scan are found (depth, or a depth range, and the cortex share and
    volume share a voxel needs; ? explains them); and, in a pane below whose arrow collapses and reopens it, a histogram of its voxels' values in the shown scan (those of the overlay: tSNR, or another scan; with no overlay, the scan's own),
    with arrows at its mean and median and thin lines one standard deviation either side of the mean."""
    chosen = Signal(int)
    goTo = Signal(int)
    # depth, the depth range or the shares a voxel needs changed (choices())
    choicesChanged = Signal()

    # =====================================================================
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("roiPanel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(6)
        top = QHBoxLayout(); top.setSpacing(6)
        title = QLabel("ROI"); title.setObjectName("sectionTitle")
        top.addWidget(title)
        self.selector = CenteredComboBox(); self.selector.setObjectName("barSelector"); self.selector.displayFormat = "{}  ▾"
        self.selector.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon); self.selector.setMinimumContentsLength(8)
        self.selector.setToolTip("The ROI described below")
        top.addWidget(self.selector, stretch=1)
        self.goButton = QToolButton(); self.goButton.setText("Go to")
        self.goButton.setToolTip("Draw the ROI and move the cursor into it, to its voxel nearest its center")
        top.addWidget(self.goButton)
        layout.addLayout(top)
        self.followCheck = QCheckBox("Follow the cursor"); self.followCheck.setChecked(True)
        self.followCheck.setToolTip("Clicking in an ROI drawn over the scan describes that ROI here")
        layout.addWidget(self.followCheck)
        layout.addWidget(self.buildVoxelChoices())
        # the description above (scrolled when long) and the histogram in a pane below it: its divider drags, its arrow collapses the
        # histogram and reopens it, and while it is open, the arrow above that one opens it over the description (_pglPaneSplitter)
        self.info = QLabel(); self.info.setObjectName("roiInfo"); self.info.setWordWrap(True); self.info.setTextFormat(Qt.RichText)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse); self.info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        infoScroll = QScrollArea(); infoScroll.setObjectName("roiScroll"); infoScroll.setWidgetResizable(True)
        infoScroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); infoScroll.setFrameShape(QFrame.NoFrame)
        infoScroll.setWidget(self.info)
        histogram = QWidget(); histogram.setObjectName("roiPanel")
        histogramLayout = QVBoxLayout(histogram); histogramLayout.setContentsMargins(0, 4, 0, 0); histogramLayout.setSpacing(4)
        histogramTitle = QLabel("Histogram"); histogramTitle.setObjectName("sectionTitle")
        histogramLayout.addWidget(histogramTitle)
        self.histogramNote = QLabel(); self.histogramNote.setObjectName("note"); self.histogramNote.setWordWrap(True)
        histogramLayout.addWidget(self.histogramNote)
        self.canvasHolder = QVBoxLayout(); self.canvasHolder.setContentsMargins(0, 0, 0, 0)
        histogramLayout.addLayout(self.canvasHolder, stretch=1)
        self.split = _pglPaneSplitter(Qt.Vertical, histogram, infoScroll, 300, bottom=True, paneName="histogram", workspaceName="the description")
        self.split.setStretchFactor(1, 1)
        layout.addWidget(self.split, stretch=1)
        # the divider is placed (about 40% down) the first time the panel is tall enough, unless placed as it was left (restorePane)
        self.splitPlaced = False
        self.canvas, self.axes = None, None
        self.selector.currentIndexChanged.connect(lambda row: self.chosen.emit(self.selector.itemData(row)) if self.selector.itemData(row) is not None else None)
        self.goButton.clicked.connect(lambda: self.goTo.emit(self.current()) if self.current() is not None else None)

    # =====================================================================
    def buildVoxelChoices(self):
        """Voxels in the scan: depth (one, or a range), the cortex share and the volume share a voxel needs to be in an ROI, and ? for how."""
        from PySide6.QtWidgets import QGridLayout
        box = QWidget(); box.setObjectName("roiChoices")
        grid = QGridLayout(box); grid.setContentsMargins(0, 6, 0, 2); grid.setHorizontalSpacing(8); grid.setVerticalSpacing(5)
        title = QLabel("Voxels in the scan"); title.setObjectName("sectionTitle")
        self.helpButton = QToolButton(); self.helpButton.setText("?"); self.helpButton.setObjectName("roiHelpButton")
        self.helpButton.setToolTip("How an ROI's voxels in the scan are found: the cortex share, the volume share and depth, explained")
        titleRow = QHBoxLayout(); titleRow.setSpacing(6); titleRow.addWidget(title); titleRow.addWidget(self.helpButton); titleRow.addStretch(1)
        grid.addLayout(titleRow, 0, 0, 1, 2)
        def spin(value, tip, low=0.0, high=1.0):
            control = QDoubleSpinBox(); control.setRange(low, high); control.setSingleStep(0.05); control.setDecimals(2); control.setValue(value)
            control.setKeyboardTracking(False); control.setFixedWidth(70); control.setToolTip(tip)
            return control
        depthTip = ("Where through the cortex surface ROIs are sampled: 0 is the white matter surface, 1 the pial surface, 0.5 halfway (the default).\n"
                    "At one depth the cortex is a sheet: a voxel counts when the sheet passes through it.")
        rangeTip = ("Sample the cortex across depths from the first to the second (0 the white matter surface, 1 the pial surface),\n"
                    "at depths no more than half a voxel apart through the thickest cortex, each standing for its slab of cortex.\n"
                    "The cortex then has a volume, so the volume share applies to surface ROIs.")
        depthLabel = QLabel("Depth"); depthLabel.setToolTip(depthTip)
        self.depthMode = QComboBox(); self.depthMode.setObjectName("barSelector")
        self.depthMode.addItem("One depth", "one"); self.depthMode.addItem("Depth range", "range")
        self.depthMode.setToolTip("One depth through the cortex, or a range of depths sampled across (surface ROIs only)")
        self.depthSpin = spin(0.5, depthTip)
        self.depthLow, self.depthHigh = spin(0.0, rangeTip), spin(1.0, rangeTip)
        self.depthTo = QLabel("to")
        depthRow = QHBoxLayout(); depthRow.setSpacing(6)
        for widget in (self.depthMode, self.depthSpin, self.depthLow, self.depthTo, self.depthHigh): depthRow.addWidget(widget)
        depthRow.addStretch(1)
        grid.addWidget(depthLabel, 1, 0); grid.addLayout(depthRow, 1, 1)
        cortexTip = ("Cortex share: of the cortex in this voxel, the share that is the ROI (0 to 1).\n"
                     "A voxel is in a surface ROI when its cortex share is more than this. More than half (0.5, the default)\n"
                     "gives each voxel to at most one of ROIs that do not overlap: a voxel on the border of V1 and V2 goes to\n"
                     "whichever has most of its cortex. 0 keeps every voxel the ROI's cortex passes through. Surface ROIs only.")
        cortexLabel = QLabel("Cortex share more than"); cortexLabel.setToolTip(cortexTip)
        self.cortexSpin = spin(0.5, cortexTip, high=0.99)
        grid.addWidget(cortexLabel, 2, 0); grid.addWidget(self.cortexSpin, 2, 1, alignment=Qt.AlignLeft)
        volumeTip = ("Volume share: of this voxel's volume, the share the ROI fills (0 to 1).\n"
                     "Checked, a voxel is in the ROI only when its volume share is more than this too, which drops voxels that are\n"
                     "mostly white matter or CSF: a voxel with a sliver of V1 cortex has cortex share 1 but volume share about 0.1.\n"
                     "Surface ROIs have a volume share only across a depth range (at one depth the cortex is a sheet with no volume).\n"
                     "Voxel ROIs always use it: more than 0.5 when unchecked.")
        self.volumeCheck = QCheckBox("Volume share more than"); self.volumeCheck.setToolTip(volumeTip)
        self.volumeSpin = spin(0.5, volumeTip, high=0.99)
        grid.addWidget(self.volumeCheck, 3, 0); grid.addWidget(self.volumeSpin, 3, 1, alignment=Qt.AlignLeft)
        # the check box's text and its (styled, larger) box fit before the number
        grid.setColumnMinimumWidth(0, self.volumeCheck.sizeHint().width() + 24)
        self.choicesNote = QLabel(); self.choicesNote.setObjectName("note"); self.choicesNote.setWordWrap(True)
        grid.addWidget(self.choicesNote, 4, 0, 1, 2)
        grid.setColumnStretch(1, 1)
        # changes settle before the voxels are worked out again (a depth range takes a moment)
        self.choicesTimer = QTimer(self); self.choicesTimer.setSingleShot(True); self.choicesTimer.setInterval(250)
        self.choicesTimer.timeout.connect(self.choicesChanged.emit)
        self.depthMode.currentIndexChanged.connect(self.choiceEdited)
        for control in (self.depthSpin, self.depthLow, self.depthHigh, self.cortexSpin, self.volumeSpin): control.valueChanged.connect(self.choiceEdited)
        self.volumeCheck.toggled.connect(self.choiceEdited)
        self.helpButton.clicked.connect(self.showHelp)
        self.help = None
        self.updateChoiceControls()
        return box

    # =====================================================================
    def choiceEdited(self, *args):
        """A choice changed: keep the range's ends in order, show the controls that apply, and tell the viewer once changes settle."""
        if self.depthLow.value() > self.depthHigh.value():
            sender = self.sender()
            with QSignalBlocker(self.depthLow), QSignalBlocker(self.depthHigh):
                if sender is self.depthLow: self.depthHigh.setValue(self.depthLow.value())
                else: self.depthLow.setValue(self.depthHigh.value())
        self.updateChoiceControls()
        self.choicesTimer.start()

    # =====================================================================
    def updateChoiceControls(self):
        ranged = self.depthMode.currentData() == "range"
        self.depthSpin.setVisible(not ranged)
        for widget in (self.depthLow, self.depthTo, self.depthHigh): widget.setVisible(ranged)
        self.volumeSpin.setEnabled(self.volumeCheck.isChecked())
        note = ""
        if self.volumeCheck.isChecked() and not ranged:
            note = "At one depth the cortex is a sheet with no volume, so the volume share applies to voxel ROIs only: choose a depth range for surface ROIs."
        self.choicesNote.setText(note); self.choicesNote.setVisible(bool(note))

    # =====================================================================
    def choices(self):
        """The choices as pglMRIROI.getScanCoords takes them: {depth (a number, or (low, high)), minCortexShare, minVolumeShare (None unchecked)}."""
        depth = (self.depthLow.value(), self.depthHigh.value()) if self.depthMode.currentData() == "range" else self.depthSpin.value()
        return {"depth": depth, "minCortexShare": self.cortexSpin.value(), "minVolumeShare": self.volumeSpin.value() if self.volumeCheck.isChecked() else None}

    # =====================================================================
    def setChoices(self, choices):
        """Put choices (as choices() gives them, e.g. saved) in the controls, without telling the viewer."""
        widgets = (self.depthMode, self.depthSpin, self.depthLow, self.depthHigh, self.cortexSpin, self.volumeCheck, self.volumeSpin)
        blockers = [QSignalBlocker(widget) for widget in widgets]
        try:
            depth = choices.get("depth", 0.5)
            if isinstance(depth, (list, tuple)) and len(depth) == 2:
                self.depthMode.setCurrentIndex(1); self.depthLow.setValue(float(depth[0])); self.depthHigh.setValue(float(depth[1]))
            else:
                self.depthMode.setCurrentIndex(0); self.depthSpin.setValue(float(depth))
            self.cortexSpin.setValue(float(choices.get("minCortexShare", 0.5)))
            volume = choices.get("minVolumeShare")
            self.volumeCheck.setChecked(volume is not None)
            if volume is not None: self.volumeSpin.setValue(float(volume))
        finally:
            del blockers
        self.updateChoiceControls()

    # =====================================================================
    def choicesText(self, roiType="vertices"):
        """The choices that apply to an ROI of roiType ("vertices" or "voxels") in words, for the description of its voxels in the scan."""
        choices = self.choices()
        if roiType == "voxels": return f"Volume share more than {0.5 if choices['minVolumeShare'] is None else choices['minVolumeShare']:g} (voxel ROIs have no depth or cortex share)"
        depth = choices["depth"]
        ranged = isinstance(depth, tuple)
        text = (f"Depths {depth[0]:g} to {depth[1]:g}" if ranged else f"Depth {depth:g}") + f", cortex share more than {choices['minCortexShare']:g}"
        if choices["minVolumeShare"] is not None: text += f", volume share more than {choices['minVolumeShare']:g}" if ranged else " (the volume share needs a depth range)"
        return text

    # =====================================================================
    def showHelp(self):
        if self.help is None: self.help = _pglROIHelp(self.window())
        self.help.show(); self.help.raise_(); self.help.activateWindow()

    # =====================================================================
    def resizeEvent(self, event):
        super().resizeEvent(event)
        height = self.split.height()
        if not self.splitPlaced and height > 300:
            self.split.setSizes([int(height * 0.4), height - int(height * 0.4)])
            self.split.rememberPaneSize(); self.split.updateTab()
            self.splitPlaced = True

    # =====================================================================
    def setROIs(self, entries):
        """The ROIs to choose from: [(text, index, color)]."""
        current = self.current()
        with QSignalBlocker(self.selector):
            self.selector.clear()
            for text, index, color in entries: self.selector.addItem(_swatchIcon(color), text, index)
            row = self.selector.findData(current)
            self.selector.setCurrentIndex(row if row >= 0 else 0)

    # =====================================================================
    def current(self):
        """The index (of the viewer's ROIs) of the ROI chosen, or None."""
        return self.selector.currentData()

    # =====================================================================
    def choose(self, index):
        """Choose the ROI index (as the user would, so the panel is redrawn)."""
        row = self.selector.findData(index)
        if row >= 0 and row != self.selector.currentIndex(): self.selector.setCurrentIndex(row)

    # =====================================================================
    def setInfo(self, rows):
        """The ROI's description: [(label, value)], values as plain text."""
        from html import escape
        cells = "".join(f"<tr><td style='color:#9aa0a6; padding-right:10px; white-space:nowrap'>{escape(label)}</td><td style='color:#eaecef'>{escape(str(value))}</td></tr>" for label, value in rows)
        self.info.setText(f"<table cellspacing='0' cellpadding='1'>{cells}</table>")

    # =====================================================================
    def ensureCanvas(self):
        if self.canvas is not None: return
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        figure = Figure(facecolor="#1e1f22", layout="constrained")
        self.canvas = FigureCanvasQTAgg(figure)
        self.canvas.setMinimumHeight(220)
        self.axes = figure.add_subplot(111)
        self.canvasHolder.addWidget(self.canvas)

    # =====================================================================
    def showMessage(self, text):
        """Text in place of a histogram (e.g. while tSNR is computed, or for a scan not aligned to the ROI)."""
        self.histogramNote.setText(text)
        if self.axes is not None:
            self.axes.clear(); self.axes.set_axis_off()
            self.canvas.draw_idle()

    # =====================================================================
    def showHistogram(self, values, *, label, note):
        """A histogram of values (NaN left out), labeled label (its quantity and units) under a note saying what they are, with an
        arrow and its value at the mean and at the median, and thin lines one standard deviation either side of the mean, each with
        that standard deviation written along it."""
        values = np.asarray(values, dtype=float).ravel()
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            self.showMessage(note + "\nNone of its voxels has a value.")
            return
        mean, median, sd = float(finite.mean()), float(np.median(finite)), float(finite.std())
        left = values.size - finite.size
        self.histogramNote.setText(note + f"\n{finite.size:,} voxels" + (f" ({left:,} without a value left out)" if left else "") + f": mean {mean:.4g}, median {median:.4g}, sd {sd:.4g}")
        self.ensureCanvas()
        axes = self.axes
        axes.clear(); axes.set_axis_on()
        axes.set_facecolor("#111214")
        low, high = float(finite.min()), float(finite.max())
        if high <= low: low, high = low - 0.5, high + 0.5
        edges = np.histogram_bin_edges(finite, bins="auto", range=(low, high))
        if len(edges) > 101: edges = np.linspace(low, high, 101)
        counts, _, _ = axes.hist(finite, bins=edges, color="#4a8cff", alpha=0.9)
        top = float(counts.max()) or 1.0
        # room above the bars for the arrows and their numbers (inside the plot, so they do not squeeze it)
        axes.set_ylim(0, top * 1.75)
        span = edges[-1] - edges[0]
        axes.set_xlim(min(edges[0], mean - sd) - 0.04 * span, max(edges[-1], mean + sd) + 0.04 * span)
        # one standard deviation either side of the mean: thin lines, each with the standard deviation written along it, outside
        for x, side in ((mean - sd, "right"), (mean + sd, "left")):
            axes.axvline(x, color="#c9ccd1", linewidth=0.7)
            axes.annotate(f"sd {sd:.3g}", xy=(x, top * 0.55), xytext=(-3 if side == "right" else 3, 0), textcoords="offset points", rotation=90,
                          ha=side, va="center", color="#c9ccd1", fontsize=8, bbox={"facecolor": "#111214", "edgecolor": "none", "alpha": 0.6, "pad": 1})
        # arrows at the mean and the median, their numbers above; when the two are close, the mean's number goes left and the median's right
        close = abs(mean - median) < 0.12 * (axes.get_xlim()[1] - axes.get_xlim()[0])
        for name, x, color, shift in (("mean", mean, "#f0c674", -1), ("median", median, "#7ee787", 1)):
            offset = shift * 14 if close else 0
            note = axes.annotate(f"{name}\n{x:.4g}", xy=(x, top * 1.02), xytext=(offset, 0.74), textcoords=("offset points", "axes fraction"), ha="center", va="bottom",
                                 color=color, fontsize=8, arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 1.2, "shrinkA": 1, "shrinkB": 0})
            note.set_in_layout(False)
        axes.set_xlabel(label, color="#eaecef", fontsize=10)
        axes.set_ylabel("Voxels (count)", color="#eaecef", fontsize=10)
        axes.tick_params(colors="#9aa0a6", labelsize=9)
        for spine in axes.spines.values(): spine.set_color("#6b7078")
        axes.grid(True, color="#3a3d42", linewidth=0.6, axis="y")
        axes.set_axisbelow(True)
        self.canvas.draw_idle()


###########################################################################
# The viewer
###########################################################################
class pglVolumeViewer(QDialog):
    """View: Browse MRI volumes in linked orthogonal views, 3D, single planes or montages.

    volumes is a list of NIfTI file names, NiBabel images, arrays (x, y,
    z[, frame]) or (array, affine) pairs; names optionally labels them.
    Use open() to show a viewer from a script or notebook.

    Controls:
        View: three views (click one to move the others), three views with
            3D, 3D, a single sagittal, coronal or axial plane, or all slices,
            frames or scans at once. With a single plane chosen, a scan of
            a few slices (8 or fewer, e.g. a scout) is shown in its own plane.
        Position: sliders and boxes for each slice (voxel indices, from 0)
            and for coordinates (mm) in a space chosen beside them: the magnet
            (through the qform, the default, or the sform), the canonical
            anatomy, or FreeSurfer's Talairach space (MNI305), as the scan
            has them; click or drag in a view, scroll
            to step its slice. Arrow keys step the slice (up/down) and the
            frame (left/right); space plays frames.
        Frames and scans: sliders with play buttons to animate.
        Contrast: right drag in a view changes width (horizontal) and level
            (vertical); Settings has the colormap, the lowest and highest
            values shown, Auto and gamma.
        Overlay: drawn over the scan in its colormap and opacity, with a
            colorbar beside the views (at full opacity only the overlay
            shows): tSNR (each voxel's mean over frames divided by its
            standard deviation, colored from 0 to its 99.5th percentile and
            computed in the background the first time it is shown for a
            scan) or, with several scans loaded, another scan resampled
            through both scans' transforms to check how they line up
            (colored over its contrast). Its value at the cursor (or
            pointer) shows in the line at the bottom (another scan's at its
            nearest voxel).
        ROIs: the ROIs given (pglMRI._viewerROIs: the session's, and those of
            the checkpoint holding its canonical anatomy, voxel ROIs and
            surface-vertex ROIs) are chosen in a dialog (the ROIs button), by
            group, each with its color (click it to choose another) and drawn
            as colored voxels at the opacity chosen there. By default touching
            ROIs get colors far apart, and ROIs whose names differ only by
            hemisphere (lV1, rV1 and V1) share one (unless unchecked). A scan
            shows them through its transform to canonical space
            (scan2canonical), so it must be placed in the canonical anatomy
            they are on. Their voxels in the scan are found as
            pglMRIROI.getScanCoords finds them, with the ROI pane's choices.
        ROI pane: to the left of the views (the arrow on its divider, or
            dragged; from either end its arrow opens it halfway; pulled
            toward the header pane, it shrinks that one). It describes an
            ROI (chosen, or the one clicked in): what made it and when, its
            voxels or vertices, a surface ROI's cortical thickness (mean ±
            sd, median, min and max, from FreeSurfer's ?h.thickness), its
            voxels in the shown scan, and, in a pane below (its arrow
            collapses and reopens it), a histogram of their values (the
            overlay's, e.g. tSNR, or with none the scan's own), with its
            mean and median marked by arrows and lines one standard
            deviation either side of the mean. Its choices set
            how an ROI's voxels in the scan are found: the depth through the
            cortex (one, or a range), the cortex share and the volume share a
            voxel needs (? explains them). Go to moves the cursor into it.
        Header: the scan's size, voxel size, orientation, qform and sform
            (editable), and adjustments to them, in the header pane to the
            right of the views (the Header button opens it; pulled toward
            the ROI pane, it shrinks that one). Changes stay in this viewer.
        Time series: double click a point to show its voxel's value in every
            frame, in a panel that drops down from the top (the arrow on its
            divider closes and reopens it). While it is open it follows the
            cursor; click the plot to show that frame. Its dropdowns show the
            Fourier transform instead (amplitude or power at each temporal
            frequency) and set the vertical axis of a time series (0 to max,
            min to max, or the full range of the whole volume). Double
            clicking a scan of one frame (or beside the image) shows that
            view alone.
    """
    seriesRead = Signal(object, object, object)
    statisticsRead = Signal(int, object)
    # another version of a scan's data was read (the Data dropdown): (scan index, its volume, why it could not be)
    stageLoaded = Signal(int, object, object)
    overlayLoaded = Signal(int, object, object)
    # how far along something being done on a thread is (its activity's key, fraction done), for the status box
    activityProgress = Signal(object, float)
    COMPUTED_OVERLAYS = (("None", None),) + tuple((label, kind) for kind, label in _pglViewerVolume.COMPUTED_MAPS.items())
    # the view modes, in the View dropdown's groups (None: a separator); those with nothing to show are grayed out (modeAvailable)
    VIEW_MODES = (("3D", "3d"), ("Surfaces", "surface"), None, ("Three views + 3D", "multi"), ("Three views", "three"), None,
                  ("Axial", "axial"), ("Coronal", "coronal"), ("Sagittal", "sagittal"), None,
                  ("All slices", "slices"), ("All frames", "frames"), ("All scans", "scans"))
    SINGLE_VIEWS = ("sagittal", "coronal", "axial")
    # how wide the overlay cutoffs are beside the surface view's rows
    WIDE_CUTOFFS = 400
    MONTAGES = ("slices", "frames", "scans")
    # the most tiles a montage of frames shows at once (every Nth frame beyond that)
    MAX_TILES = 400
    _openViewers = set()
    # the application whose aboutToQuit closes the open viewers (closeOpenViewers), by id
    _quitHookedApp = None

    # =====================================================================
    def __init__(self, volumes, *, names=None, title=None, parent=None, rois=None, surfaces=None, overlays=None, remember=True):
        super().__init__(parent)
        # whether it saves its settings (QSettings) when closed: not when opened to show one ROI or overlay (pglMRIROI.display,
        # pglMRIOverlay.display), so the viewer opens next time as it was left
        self.remember = bool(remember)
        # the products' overlays (pglMRI._viewerOverlays): [{key, source, name, label, colormap, range, cutoff, load (or data, frameNames
        # and spaces, from another process)}], each read on a thread when chosen (requestOverlay) and kept: {index: {volume, spaces,
        # window, dataRange, frameNames}}; those being read, and why any could not be
        self.productOverlays = list(overlays or [])
        self._overlayVolumes, self._overlayLoading, self._overlayProblems = {}, set(), {}
        # each overlay's colormap when chosen (by overlayKey; others use their own: a product's, else defaultOverlayColormap), and
        # each one's cutoff ([on, value]: values below value are not drawn while on)
        self.overlayColormaps, self.overlayCutoffs = {}, {}
        # the overlays whose cutoffs were set above their lowest values (by key, in that order: they stay in the cutoffs' box, their cutoffs
        # applying to every overlay shown), each overlay's choice by key (to read its values), and the one chosen in the box
        self.cutoffPinned, self.cutoffChoices, self.cutoffSelected = [], {}, None
        # each computed map's range of values, (scan, kind): (its values, (lowest, highest))
        self._computedRanges = {}
        self.overlayDialog = None
        # ROIs that can be drawn over the scans (pglMRI._viewerROIs): [{group, name, label, roiType, coords, space and roi2space (voxel
        # ROIs) or vertices (vertex ROIs: {hemisphere: indices}), checkpoint, made, ...}]
        # (pglMRI._viewerROIs); those shown, by index, their opacity, and (cached) each ROI's voxels in each scan and each scan's
        # label volume of the ROIs shown
        self.rois = list(rois or [])
        self.roiShown, self.roiAlpha = set(), 0.5
        # whether the slice views draw the ROIs shown and the overlay (the Slices row's buttons; at roiAlpha and overlayAlpha)
        self.sliceShown = {"rois": True, "overlay": True}
        self._roiVoxels, self._roiLabels = {}, {}
        # each ROI's shares in each scan (roiOverlap), and the cortex sampled in each scan for the vertex ROIs (cortexSampling)
        self._roiOverlaps, self._cortexSamplings, self._cortexSurfaces = {}, {}, None
        # ROI colors: by default chosen so touching ROIs differ (_roiContrastColors, worked out when first needed, with and without
        # hemispheres sharing them), and those the user chose, by "group.name"; whether ROIs of both hemispheres share a color
        self.pairHemispheres = True
        self._roiDefaultColors, self.roiCustomColors = {}, {}
        self.roiDialog = None
        # the canonical anatomy's surfaces (pglMRI._viewerSurfaces), each with a pglMRISurface (mesh) in its space
        self.surfaces = self.asSurfaces(surfaces)
        # the surfaces drawn as outlines on the slice views and as solid surfaces in the 3D view, each chosen by a row of the controls
        # (_pglSurfaceRow.state: the hemispheres, which surfaces, and the depth of the mid-cortical one); the mid-cortical surfaces
        # made (pglMRISurface.atDepth), the last few by (hemisphere, depth), and the depth of each the 3D view has, {key: depth}
        # the colors each surfaces row draws surfaces in by default (the settings dialog's, kept between sessions), and that dialog
        self.defaultSurfaceColors, self.settingsDialog = {key: dict(colors) for key, colors in SURFACE_COLORS.items()}, None
        # what each pair of arrow keys does (the settings dialog's, kept between sessions; ARROW_KEYS)
        self.arrowKeys = {pair: dict(setting) for pair, setting in ARROW_KEYS.items()}
        self.outlines2D = {"hemisphere": "both", "white": True, "mid": False, "pial": True, "depth": 0.5, "whiteColor": SURFACE_COLORS["outlines"]["white"],
                           "pialColor": SURFACE_COLORS["outlines"]["pial"], "alpha": 1.0, "rois": False, "overlay": False, "roiAlpha": 0.5, "overlayAlpha": 0.7}
        self.surfaces3D = {**self.outlines2D, "whiteColor": SURFACE_COLORS["surfaces"]["white"], "pialColor": SURFACE_COLORS["surfaces"]["pial"]}
        self._midSurfaces, self._midDepths3D = OrderedDict(), {}
        # the surface view's: each hemisphere's display surface ((side, position): surface), the box it looks at, and what it was given
        self._displaySurfaces, self._surfaceViewBox, self._surfaceViewShown, self._surfaceViewColors = {}, None, {}, {}
        # each surface's vertex colors (vertexColors), by mesh, the last few colorings of each; and those the 3D view has, by key
        import weakref
        self._vertexColors, self._colors3D, self._roiMasks = weakref.WeakKeyDictionary(), {}, {}
        # whether the 3D view shows the planes through the cursor (with the outlines the slice outlines row chooses on them)
        # the planes through the cursor the 3D view shows (VIEW_NAMES order; none for none)
        self.shownPlanes = list(VIEW_NAMES)
        # how opaque the 3D view draws its planes
        self.planesAlpha = 1.0
        # whether the 3D view's planes show the ROIs and the overlay, and how opaque (_pglColoringControls.state)
        self.planes3D = {"rois": True, "overlay": True, "roiAlpha": 0.5, "overlayAlpha": 0.7}
        # the space coordinates are shown and typed in (_pglViewerVolume.coordinateSpaces' key): the magnet through the qform, unless chosen
        self.coordinateChoice = "qform"
        if not isinstance(volumes, (list, tuple)): volumes = [volumes]
        names = list(names or [])
        self.volumes = [self.asVolume(volume, names[index] if index < len(names) else None) for index, volume in enumerate(volumes)]
        if not self.volumes: raise ValueError("pglVolumeViewer needs at least one volume.")
        self.setWindowTitle(title or f"PGL Volume Viewer · {self.volumes[0].name}" + (f" (+{len(self.volumes) - 1})" if len(self.volumes) > 1 else ""))
        self.setWindowFlag(Qt.WindowMinMaxButtonsHint, True)
        self.resize(1280, 820)
        self.preferences = QSettings("pgl", "pglVolumeViewer")

        # state: the scan shown, its frame, the cursor (voxel of the shown scan) and the world point it anchors to
        self.scanIndex, self.frame = 0, 0
        self.cursor = [size // 2 for size in self.vol.shape3]
        self.world = self.vol.voxelToWorld(self.cursor)
        self.mode = "three"
        # the view mode last chosen (saved with the preferences); the mode shown can differ, e.g. a scout shown in its own plane
        self.chosenMode = self.mode
        self.previousMultiMode = "three"
        self.montageOrientation = "axial"
        self.colormap, self.gamma = "gray", 1.0
        self.crosshair = True
        self.activeView = "axial"
        self.hoverVoxel = None
        # what is drawn over the shown scan (None, a kind of _pglViewerVolume.COMPUTED_MAPS, another scan's index, or ("product", index)
        # of productOverlays), the colormap of those that have none of their own, and the opacity
        self.overlayChoice, self.defaultOverlayColormap, self.overlayAlpha = None, "hot", 0.7
        self.message = ""
        self._frameSeries = {}
        # the time series panel: the (scan, voxel) shown, the one wanted, and whether a read is in progress (one at a time)
        self.seriesShown, self.seriesWanted, self.seriesReading = None, None, False
        # scans whose statistics (for the time series' Full range axis and computed overlays) are being read
        self.statisticsReading = set()
        # scans another version of whose data (the Data dropdown) is being read
        self._stageLoading = set()
        # what the viewer is doing in the background, said in the top bar's status box (setActivity): {key: (text, when it started)},
        # and a note shown for a while; the box counts the seconds each has taken, once a second
        self.activities, self.statusNote = {}, ""
        self.statusTimer = QTimer(self); self.statusTimer.setInterval(1000)
        self.statusTimer.timeout.connect(self.showStatus)

        self.buildInterface()
        # Enter in a field must not press a button
        for button in self.findChildren(QPushButton): button.setAutoDefault(False); button.setDefault(False)
        self.restorePreferences()
        self.syncOverlayChoices()
        self.syncDataChoices()
        self.alignSliderRows()
        if self.remember: self.finished.connect(self.savePreferences)
        self.updateModeChoices()
        self.placeViews()
        self.refreshHeader()
        self.updateControls()
        self.render()
        self.scheduleROIPanel()

    # =====================================================================
    @staticmethod
    def asVolume(volume, name=None):
        """A _pglViewerVolume from a file name, NiBabel image, array or (array, affine)."""
        if isinstance(volume, _pglViewerVolume):
            if name: volume.name = name
            return volume
        if isinstance(volume, (str, Path)): return _pglViewerVolume.fromFile(volume, name=name)
        if hasattr(volume, "dataobj") and hasattr(volume, "header"): return _pglViewerVolume.fromImage(volume, name=name or "volume")
        if isinstance(volume, tuple) and len(volume) == 2: return _pglViewerVolume.fromArray(volume[0], volume[1], name=name or "volume")
        return _pglViewerVolume.fromArray(volume, name=name or "volume")

    # =====================================================================
    @classmethod
    def closeOpenViewers(cls):
        """Close every viewer open() opened, saving its preferences, and delete it now, while Qt still runs (on QApplication.aboutToQuit).

        A viewer still open as the application quits would otherwise be deleted by Python as the process ends, its windows (the
        ROIs dialog) after Qt has gone, crashing the application on quitting.
        """
        import shiboken6
        for viewer in list(cls._openViewers):
            if not shiboken6.isValid(viewer): continue
            viewer.close()  # finished: its preferences saved, and it leaves _openViewers
            shiboken6.delete(viewer)
        cls._openViewers.clear()

    # =====================================================================
    @staticmethod
    def asSurfaces(surfaces):
        """Surfaces as pglMRI._viewerSurfaces gives them, each with its pglMRISurface (mesh), which cuts its outlines on a slice."""
        if not surfaces: return []
        from .pglMRI import pglMRISurface
        return [{**{key: value for key, value in surface.items() if key not in ("vertices", "faces", "curvature")},
                 "mesh": pglMRISurface(surface["vertices"], surface["faces"], name=surface["name"], curvature=surface.get("curvature"))} for surface in surfaces]

    # =====================================================================
    @classmethod
    def open(cls, volumes, *, names=None, title=None, rois=None, surfaces=None, overlays=None, chooseOverlay=None, chooseROIs=None, remember=True):
        """Show a viewer. Without a running Qt application (e.g. from a script), this waits until the window is closed.
        chooseOverlay and chooseROIs: what it draws as it opens (choose), else what it drew last time. remember=False: it does not save
        its settings when closed.

        Example:
            pglVolumeViewer.open(["anat.nii.gz", "bold.nii.gz"])
        """
        app = QApplication.instance()
        created = app is None
        if created: app = QApplication([])
        viewer = cls(volumes, names=names, title=title, rois=rois, surfaces=surfaces, overlays=overlays, remember=remember)
        if chooseOverlay is not None or chooseROIs is not None:
            missing = viewer.choose(overlay=chooseOverlay, rois=chooseROIs)
            if missing: pglMessages.warning(f"The viewer does not have {', '.join(missing)}, so it is not drawn.", level=1)
        viewer.setAttribute(Qt.WA_DeleteOnClose, True)
        # keep a reference while the window is open, since nothing else may
        cls._openViewers.add(viewer)
        viewer.finished.connect(lambda result, viewer=viewer: cls._openViewers.discard(viewer))
        # and close it as the application quits (e.g. the database viewer closed, or Cmd-Q, with this still open)
        if cls._quitHookedApp != id(app):
            app.aboutToQuit.connect(cls.closeOpenViewers)
            cls._quitHookedApp = id(app)
        viewer.show()
        viewer.raise_()
        if created: app.exec()
        return viewer

    # =====================================================================
    @classmethod
    def openFiles(cls, files, *, names=None, sourcePaths=None, title=None, transforms=None, spaces=None, rois=None, surfaces=None, overlays=None, chooseOverlay=None, chooseROIs=None, remember=True):
        """Show a viewer of NIfTI files without blocking the caller.

        With a Qt application in this process (e.g. the database viewer, or
        %gui qt in a notebook), the viewer opens here and is returned.
        Otherwise it opens in a Python process of its own, which is returned.

        names: a name for each file. sourcePaths: the file to show in the
        header for each, when files are working copies (e.g. uncompressed copies in the cache).
        transforms: for each file, the qform and sform to show it with instead of the file's (see _pglViewerVolume.fromFile), or None.
        spaces: for each file, transforms from its voxels to named spaces ({"canonical": scan2canonical}), or None.
        rois: ROIs that can be drawn over the scans (pglMRI._viewerROIs), each shown in the scans with a transform to its space.
        surfaces: surfaces to draw as outlines on the slices and in the 3D view (pglMRI._viewerSurfaces), likewise.
        overlays: the products' maps that can be drawn over the scans (pglMRI._viewerOverlays), each read when chosen; a viewer in
        another process is given them all, read first.
        chooseOverlay (an overlay's key, product ID/role) and chooseROIs (group.name of each): what it draws as it opens (choose).
        remember=False: it does not save its settings when closed.
        """
        import json, os, subprocess, sys, tempfile
        files = [str(file) for file in files]
        names = list(names) if names is not None else [_stripNifti(Path(file).name) for file in files]
        sourcePaths = [str(path) for path in sourcePaths] if sourcePaths is not None else list(files)
        transforms = list(transforms) if transforms is not None else [None] * len(files)
        spaces = list(spaces) if spaces is not None else [None] * len(files)
        if QApplication.instance() is not None:
            volumes = [_pglViewerVolume.fromFile(file, name=name, sourcePath=source, transforms=transform, spaces=space) for file, name, source, transform, space in zip(files, names, sourcePaths, transforms, spaces)]
            return cls.open(volumes, title=title, rois=rois, surfaces=surfaces, overlays=overlays, chooseOverlay=chooseOverlay, chooseROIs=chooseROIs, remember=remember)
        # a child process: the caller (e.g. a notebook) keeps running, and needs no Qt event loop.
        # It imports this same checkout, as the caller may have found it through sys.path
        command = [sys.executable, "-m", "pgl.pglVolumeViewer"] + (["--title", title] if title else [])
        def encode(transform):
            if transform is None: return "null"
            return json.dumps({key: (np.asarray(value).tolist() if key in ("qform", "sform") and value is not None else value) for key, value in transform.items() if key in ("qform", "qformCode", "sform", "sformCode")})
        for file, name, source, transform, space in zip(files, names, sourcePaths, transforms, spaces):
            command += ["--file", file, "--name", name, "--source", source, "--transforms", encode(transform),
                        "--spaces", json.dumps({key: np.asarray(value).tolist() for key, value in (space or {}).items() if value is not None})]
        if rois:
            # the ROIs in a file of their own (read and removed by the viewer's process)
            handle, roiFile = tempfile.mkstemp(prefix="pgl-rois-", suffix=".npz")
            os.close(handle)
            cls._writeROIs(roiFile, rois)
            command += ["--rois", roiFile]
        if surfaces:
            # the surfaces likewise
            handle, surfaceFile = tempfile.mkstemp(prefix="pgl-surfaces-", suffix=".npz")
            os.close(handle)
            cls._writeSurfaces(surfaceFile, surfaces)
            command += ["--surfaces", surfaceFile]
        if overlays:
            # the products' maps likewise, each read now
            handle, overlayFile = tempfile.mkstemp(prefix="pgl-overlays-", suffix=".npz")
            os.close(handle)
            cls._writeOverlays(overlayFile, overlays)
            command += ["--overlays", overlayFile]
        if chooseOverlay is not None: command += ["--choose-overlay", chooseOverlay]
        if chooseROIs is not None: command += ["--choose-rois", json.dumps(list(chooseROIs))]
        if not remember: command += ["--no-remember"]
        environment = os.environ.copy()
        packageRoot = str(Path(__file__).resolve().parent.parent)
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, (packageRoot, environment.get("PYTHONPATH"))))
        return subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL)

    # =====================================================================
    @classmethod
    def openItems(cls, items, *, title=None, rois=None, surfaces=None, overlays=None, chooseOverlay=None, chooseROIs=None, remember=True):
        """Show a viewer of a session's scans (pglMRI._viewerItem: for session.mri.display() and the database viewer alike) without
        blocking the caller, as openFiles does: here, when this process has a Qt application, each scan's Data dropdown switching
        among its stages (its item's load); otherwise in a process of its own, given each scan's data as opened (a raw acquisition's
        file, a replacement's Zarr bundle in the cache, or a temporary copy of a replacement kept nowhere on this computer), where the
        dropdown shows the stages but cannot switch. rois, surfaces, overlays, chooseOverlay, chooseROIs, remember: as openFiles.
        """
        import json
        import os
        import subprocess
        import sys
        import tempfile
        if QApplication.instance() is not None:
            volumes = [_pglViewerVolume.fromItem(item) for item in items]
            return cls.open(volumes, title=title, rois=rois, surfaces=surfaces, overlays=overlays, chooseOverlay=chooseOverlay, chooseROIs=chooseROIs, remember=remember)
        # a child process: the scans described in a file of their own (read and removed by the viewer's process: _readItems)
        handle, itemFile = tempfile.mkstemp(prefix="pgl-scans-", suffix=".json")
        os.close(handle)
        cls._writeItems(itemFile, items)
        command = [sys.executable, "-m", "pgl.pglVolumeViewer", "--items", itemFile] + (["--title", title] if title else [])
        for flag, values, writer in (("--rois", rois, cls._writeROIs), ("--surfaces", surfaces, cls._writeSurfaces), ("--overlays", overlays, cls._writeOverlays)):
            if not values: continue
            handle, path = tempfile.mkstemp(prefix=f"pgl-{flag[2:]}-", suffix=".npz")
            os.close(handle)
            writer(path, values)
            command += [flag, path]
        if chooseOverlay is not None: command += ["--choose-overlay", chooseOverlay]
        if chooseROIs is not None: command += ["--choose-rois", json.dumps(list(chooseROIs))]
        if not remember: command += ["--no-remember"]
        environment = os.environ.copy()
        packageRoot = str(Path(__file__).resolve().parent.parent)
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, (packageRoot, environment.get("PYTHONPATH"))))
        return subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL)

    # =====================================================================
    @staticmethod
    def _writeItems(path, items):
        """Save scans' viewer items (pglMRI._viewerItem) to a JSON file for a viewer in another process (_readItems). A replacement
        is given by its Zarr bundle and the positions in it of the volumes shown; one with no bundle on this computer (not yet saved,
        or read from storage) is copied, a volume at a time, into a temporary .npy file, which the viewer removes once it has it open."""
        import json
        import os
        import tempfile
        from numpy.lib.format import open_memmap
        described = []
        for item in items:
            entry = {key: item.get(key) for key in ("name", "stageID", "stages", "discarded", "includeDiscarded", "trSeconds", "frames", "volumeIndices", "bundle")}
            entry["view"] = str(item["view"]) if item.get("view") is not None else None
            entry["source"] = str(item.get("source") or "")
            entry["transforms"] = None if item.get("transforms") is None else {key: (np.asarray(value).tolist() if key in ("qform", "sform") and value is not None else value)
                                                                              for key, value in item["transforms"].items() if key in ("qform", "qformCode", "sform", "sformCode")}
            entry["spaces"] = {key: np.asarray(value).tolist() for key, value in (item.get("spaces") or {}).items() if value is not None}
            if item.get("data") is not None:
                data = item["data"]
                entry["volumeCount"] = int(data.shape[3])
                if item.get("bundle") is None:
                    handle, copy = tempfile.mkstemp(prefix="pgl-stage-", suffix=".npy")
                    os.close(handle)
                    target = open_memmap(copy, mode="w+", dtype=np.float32, shape=tuple(int(size) for size in data.shape))
                    for volume in range(target.shape[3]): target[..., volume] = np.asarray(data[..., volume], dtype=np.float32)
                    target.flush()
                    del target
                    entry["copy"] = copy
            described.append(entry)
        Path(path).write_text(json.dumps(described))

    # =====================================================================
    @staticmethod
    def _readItems(path):
        """The scans' items saved by _writeItems, as _pglViewerVolume.fromItem takes them: a replacement's data read from its Zarr bundle
        (pglStorage.loadDataMatrix), lazily, or from its temporary copy (memory mapped, then removed)."""
        import json
        items = []
        for entry in json.loads(Path(path).read_text()):
            item = dict(entry)
            if entry.get("copy"):
                item["data"] = np.load(entry["copy"], mmap_mode="r")
                Path(entry["copy"]).unlink(missing_ok=True)
            elif entry.get("view") is None:
                from .pglData import pglDataMatrix  # noqa: F401 (restoring a matrix needs its class imported)
                from .pglStorage import pglStorage
                stored = pglStorage.loadDataMatrix(entry["bundle"]).requireData()
                # the volumes shown (removed ones left out), by their acquisition numbers
                storedIndices = list(stored.attrs["pglMRI"]["volumeIndices"])
                shown = entry["volumeIndices"] if entry.get("volumeIndices") is not None else list(range(entry["volumeCount"]))
                positions = [storedIndices.index(number) for number in shown]
                item["data"] = stored.data if positions == list(range(len(storedIndices))) else stored.data[..., positions]
            items.append(item)
        return items

    # =====================================================================
    @staticmethod
    def _writeROIs(path, rois):
        """Save ROIs (as pglMRI._viewerROIs gives them) to an .npz file for a viewer in another process (_readROIs)."""
        import json
        described = [{key: (np.asarray(value).tolist() if key == "roi2space" else value) for key, value in roi.items() if key not in ("coords", "vertices", "thickness")} for roi in rois]
        arrays = {}
        for index, roi in enumerate(rois):
            if roi.get("coords") is not None: arrays[f"coords{index}"] = np.asarray(roi["coords"])
            for side, indices in (roi.get("vertices") or {}).items(): arrays[f"vertices{index}.{side}"] = np.asarray(indices)
            for side, values in (roi.get("thickness") or {}).items(): arrays[f"thickness{index}.{side}"] = np.asarray(values, dtype=np.float32)
        np.savez_compressed(path, described=json.dumps(described), **arrays)

    # =====================================================================
    @staticmethod
    def _readROIs(path):
        """The ROIs saved by _writeROIs."""
        import json
        with np.load(path) as stored:
            described = json.loads(str(stored["described"]))
            rois = []
            for index, roi in enumerate(described):
                if f"coords{index}" in stored: roi = {**roi, "roi2space": np.asarray(roi["roi2space"], dtype=float), "coords": stored[f"coords{index}"]}
                vertices = {key.split(".", 1)[1]: stored[key] for key in stored.files if key.startswith(f"vertices{index}.")}
                if vertices: roi = {**roi, "vertices": vertices}
                thickness = {key.split(".", 1)[1]: stored[key] for key in stored.files if key.startswith(f"thickness{index}.")}
                if thickness: roi = {**roi, "thickness": thickness}
                rois.append(roi)
            return rois

    # =====================================================================
    @staticmethod
    def _writeSurfaces(path, surfaces):
        """Save surfaces (as pglMRI._viewerSurfaces gives them) to an .npz file for a viewer in another process (_readSurfaces)."""
        import json
        arrays = {}
        for index, surface in enumerate(surfaces):
            arrays[f"vertices{index}"], arrays[f"faces{index}"] = np.asarray(surface["vertices"], dtype=np.float32), np.asarray(surface["faces"], dtype=np.int32)
            if surface.get("curvature") is not None: arrays[f"curvature{index}"] = np.asarray(surface["curvature"], dtype=np.float32)
        described = [{key: value for key, value in surface.items() if key not in ("vertices", "faces", "curvature")} for surface in surfaces]
        # uncompressed: compressing millions of coordinates takes seconds, and the file is read once and removed
        np.savez(path, described=json.dumps(described), **arrays)

    # =====================================================================
    @staticmethod
    def _readSurfaces(path):
        """The surfaces saved by _writeSurfaces."""
        import json
        with np.load(path) as stored:
            described = json.loads(str(stored["described"]))
            return [{**surface, "vertices": stored[f"vertices{index}"], "faces": stored[f"faces{index}"],
                     "curvature": stored[f"curvature{index}"] if f"curvature{index}" in stored.files else None} for index, surface in enumerate(described)]

    # =====================================================================
    @staticmethod
    def _writeOverlays(path, overlays):
        """Save the products' maps (as pglMRI._viewerOverlays gives them, each read with its load()) to an .npz file for a viewer in
        another process (_readOverlays). A map that cannot be read is left out, with a warning."""
        import json
        described, arrays = [], {}
        for overlay in overlays:
            try:
                read = overlay["load"]() if overlay.get("load") is not None else overlay
            except Exception as error:
                pglMessages.warning(f"The overlay {overlay['name']} ({overlay['source']}) is not offered: {pglMessages.formatError(error)}", level=1)
                continue
            index = len(described)
            arrays[f"data{index}"] = np.asarray(read["data"], dtype=np.float32)
            described.append({**{key: value for key, value in overlay.items() if key not in ("load", "data", "spaces")},
                              "frameNames": read.get("frameNames"), "spaces": {key: np.asarray(value).tolist() for key, value in read["spaces"].items()}})
        np.savez_compressed(path, described=json.dumps(described), **arrays)

    # =====================================================================
    @staticmethod
    def _readOverlays(path):
        """The products' maps saved by _writeOverlays, as pglVolumeViewer takes them (with data, frameNames and spaces in place of load)."""
        import json
        with np.load(path) as stored:
            described = json.loads(str(stored["described"]))
            return [{**overlay, "data": stored[f"data{index}"], "spaces": {key: np.asarray(value, dtype=float) for key, value in overlay["spaces"].items()}}
                    for index, overlay in enumerate(described)]

    # =====================================================================
    @property
    def vol(self):
        return self.volumes[self.scanIndex]

    # =====================================================================
    def frameIndex(self, volume=None):
        volume = volume or self.vol
        return min(self.frame, volume.nFrames - 1)

    # ++++++++++++++++++++++++++++++ interface ++++++++++++++++++++++++++++++
    # =====================================================================
    def buildInterface(self):
        # light text on dark for anything its style leaves to the palette, whatever the system's appearance
        self.setPalette(_pglTraitsDialog._darkPalette())
        self.setStyleSheet(_pglTraitsDialog._darkStyle() + _pglTextSizes("""
            QDialog { background-color: #1e1f22; }
            QWidget#topBar, QWidget#controls, QWidget#infoBar { background-color: #26282c; }
            QWidget#topBar { border-bottom: 1px solid #3a3d42; }
            QWidget#infoBar { border-top: 1px solid #3a3d42; }
            QFrame#cutoffBox { border: 1px solid #3a3d42; border-radius: 4px; }
            QListWidget#cutoffList { background-color: #1e1f22; color: #eaecef; border: 1px solid #3a3d42; border-radius: 3px; outline: none; font-size: 12px; }
            QListWidget#cutoffList::item { padding: 1px 4px; }
            QListWidget#cutoffList::item:selected { background-color: #2f5fb3; color: #ffffff; }
            QListWidget#cutoffList::item:disabled { color: #6b7078; }
            QLabel#statusBox { background-color: transparent; color: #c8ccd2; border: 1px solid #3a3d42; border-radius: 4px; padding: 2px 8px; font-size: 12px; }
            QWidget#controls { border-top: 1px solid #3a3d42; }
            QLabel#barLabel, QLabel#ofLabel { color: #9aa0a6; }
            QLabel#sliderEnd { color: #f0c674; font-weight: bold; }
            QLabel#infoLine { color: #eaecef; font-family: Menlo, Monaco, monospace; font-size: 12px; }
            QLabel#sectionTitle { color: #ffffff; font-weight: bold; font-size: 13px; padding-top: 6px; }
            QLabel#note { color: #9aa0a6; font-size: 12px; }
            QLabel#headerInfo { color: #eaecef; font-family: Menlo, Monaco, monospace; font-size: 12px; }
            QComboBox#barSelector {
                color: #eaecef; font-size: 13px; background-color: #34373c;
                border: 1px solid #6b7078; border-radius: 4px; padding: 1px 6px;
            }
            QComboBox#barSelector:focus { border-color: #4a8cff; }
            QComboBox#barSelector:disabled, QLabel#barLabel:disabled { color: #6b7078; }
            QSlider::sub-page:horizontal:disabled { background: #4a4d53; }
            QSlider::handle:horizontal:disabled { background: #6b7078; }
            QToolButton, QPushButton {
                background-color: #34373c; color: #eaecef;
                border: 1px solid #6b7078; border-radius: 4px; padding: 2px 8px;
            }
            QToolButton:checked { background-color: #2f5fb3; border-color: #4a8cff; }
            /* disabled: grayed, on or off, so a control that does nothing does not look on */
            QToolButton:disabled, QPushButton:disabled { color: #6b7078; border-color: #3a3d42; }
            QToolButton:checked:disabled { background-color: #3a3d42; border-color: #4a4d53; }
            QLabel:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled { color: #6b7078; }
            QToolButton#planeSelector { font-size: 13px; padding: 1px 6px; }
            QToolButton#planeSelector::menu-indicator { image: none; width: 0px; }
            QToolButton::menu-indicator { image: none; width: 0; }
            QToolButton:hover, QPushButton:hover { background-color: #3d4046; }
            QSlider::groove:horizontal { height: 4px; background: #3a3d42; border-radius: 2px; }
            QSlider::sub-page:horizontal { background: #4a8cff; border-radius: 2px; }
            QSlider::handle:horizontal { background: #eaecef; width: 14px; margin: -6px 0; border-radius: 7px; }
            QTableWidget { background-color: #2b2d31; color: #eaecef; gridline-color: #3a3d42; font-family: Menlo, Monaco, monospace; font-size: 12px; }
            QHeaderView::section { background-color: #26282c; color: #9aa0a6; border: none; }
            QScrollArea#headerPanel, QWidget#headerContents, QWidget#timeSeriesPanel, QScrollArea#roiScroll, QWidget#roiPanel, QWidget#roiChoices { background-color: #1e1f22; }
            QToolButton#roiHelpButton { padding: 0px 7px; font-weight: bold; }
            QLabel#roiInfo { background-color: #1e1f22; font-size: 12px; }
            QTreeWidget { background-color: #2b2d31; color: #eaecef; border: 1px solid #3a3d42; font-size: 12px; }
            QLineEdit { background-color: #2b2d31; color: #eaecef; border: 1px solid #6b7078; border-radius: 4px; padding: 3px 6px; }
            QLabel#seriesTitle { color: #eaecef; font-size: 12px; }
            QSplitter::handle { background-color: #3a3d42; }
            QSplitter::handle:hover { background-color: #4a4d53; }
            QToolButton#paneTab { padding: 0; }
            QFrame#paneDivider { background-color: #3a3d42; }
            QFrame#paneDivider:hover { background-color: #4a4d53; }
        """))
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # the top bar: scan, view, montage plane, colormap, contrast and display options
        topBar = QWidget(); topBar.setObjectName("topBar")
        bar = QHBoxLayout(topBar)
        bar.setContentsMargins(12, 6, 12, 6)
        bar.setSpacing(6)

        def selector(name, items, tooltip):
            combo = CenteredComboBox()
            combo.setObjectName("barSelector")
            combo.setAccessibleName(name)
            combo.displayFormat = "{}  ▾"
            combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
            combo.setToolTip(tooltip)
            # None: a separator between groups
            for item in items:
                if item is None: combo.insertSeparator(combo.count())
                else: combo.addItem(*item)
            return combo

        self.scanSelector = selector("Scan", [(volume.name, index) for index, volume in enumerate(self.volumes)], "The scan shown")
        self.scanSelector.setVisible(len(self.volumes) > 1)
        # long scan names would widen the window: cap the selector, showing the whole name in its list
        self.scanSelector.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.scanSelector.setMinimumContentsLength(10); self.scanSelector.setMaximumWidth(320)
        self.scanSelector.view().setMinimumWidth(self.scanSelector.view().sizeHintForColumn(0) + 24)
        # the version of the shown scan's data (pglMRI.getDataStages: raw, or a replacement such as motion-corrected images), and
        # whether the volumes mriRemoveSteadyStateVolumes removed are shown; for a session's scans
        self.dataSelector = selector("Data", [], "The version of the scan's data shown: its raw acquisition, or what an action replaced it with\n"
                                                 "(e.g. motion-corrected images). session.mri.display(stageID=...) and getDataMatrix(stageID=...) choose the same")
        self.dataSelector.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.dataSelector.setMinimumContentsLength(10); self.dataSelector.setMaximumWidth(320)
        self.dataSelector.setVisible(False)
        self.discardedButton = QToolButton(); self.discardedButton.setText("Removed volumes"); self.discardedButton.setCheckable(True)
        self.discardedButton.setToolTip("Also show the volumes mriRemoveSteadyStateVolumes removed, which are left out as getDataMatrix() leaves them out\n"
                                        "(session.mri.display(includeDiscarded=True) shows them too)")
        self.discardedButton.setVisible(False)
        self.viewSelector = selector("View", self.VIEW_MODES, "How the volume is shown")
        self.orientationSelector = selector("Plane", [(name.capitalize(), name) for name in VIEW_NAMES], "The plane the montage shows")
        self.colormapSelector = selector("Colormap", [(name, name) for name in COLORMAPS], "Colormap")
        # drawn over the scan (the overlays dialog chooses it, its colormap, opacity and cutoff): a map computed from it (e.g. tSNR),
        # another scan (to check alignment), or a product's map (e.g. GLMsingle's R²)
        self.overlayDialogButton = QToolButton(); self.overlayDialogButton.setText("Overlay: None…")
        self.overlayDialogButton.setToolTip("Choose what is drawn over the scan (maps computed from it, other scans, and the maps the session's actions made),\n"
                                            "its colormap, opacity and cutoff")
        self.overlayDialogButton.clicked.connect(self.openOverlayDialog)
        self.windowLow, self.windowHigh = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, tip in ((self.windowLow, "Lowest value shown (darkest)"), (self.windowHigh, "Highest value shown (brightest)")):
            spin.setRange(-1e12, 1e12); spin.setDecimals(2); spin.setKeyboardTracking(False); spin.setFixedWidth(88); spin.setToolTip(tip)
        self.autoButton = QToolButton(); self.autoButton.setText("Auto")
        self.autoButton.setToolTip("Set the contrast from the data (0.5th to 99.5th percentile)")
        self.gammaSpin = QDoubleSpinBox(); self.gammaSpin.setRange(0.1, 5.0); self.gammaSpin.setSingleStep(0.1); self.gammaSpin.setValue(1.0)
        self.gammaSpin.setFixedWidth(64); self.gammaSpin.setToolTip("Gamma: below 1 brightens dark values, above 1 darkens them")
        # seldom changed, so in the settings dialog (its Display section takes them), not the top bar; hidden in the viewer until then
        for widget in (self.colormapSelector, self.windowLow, self.windowHigh, self.autoButton, self.gammaSpin): widget.setParent(self); widget.hide()

        def toggle(text, tip, checked):
            button = QToolButton(); button.setText(text); button.setCheckable(True); button.setChecked(checked); button.setToolTip(tip)
            return button
        # ROIs: a dialog of the ROIs given (by group), each checked to draw it as colored, half-transparent voxels, with its color
        self.roiButton = QToolButton(); self.roiButton.setText("ROIs…")
        self.roiButton.setToolTip("Choose the ROIs drawn over the scan as colored voxels, and their colors")
        self.roiButton.setVisible(bool(self.rois))
        self.roiButton.clicked.connect(self.openROIDialog)
        self.crosshairButton = toggle("Crosshairs", "Show crosshairs at the cursor", True)
        # the viewer's settings, kept between sessions (the header pane opens by its arrow at the right)
        self.settingsButton = QToolButton(); self.settingsButton.setText("Settings…")
        self.settingsButton.setToolTip("The viewer's settings: the colormap, contrast and gamma, and (kept for the next time) the colors the slice outlines\n"
                                       "and 3D surfaces are drawn in by default, and what the arrow keys do")
        self.settingsButton.clicked.connect(self.openSettings)
        for widget in (self.scanSelector, self.dataSelector, self.discardedButton, self.viewSelector, self.orientationSelector, self.overlayDialogButton, self.roiButton): bar.addWidget(widget)
        # what the viewer is doing (reading an overlay, computing a map, placing ROIs: setActivity), across to the crosshairs button
        self.statusBox = _pglStatusBox()
        self.statusBox.setMinimumWidth(0); self.statusBox.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.statusBox.setToolTip("What the viewer is doing: reading an overlay, computing a map, placing the ROIs")
        bar.addWidget(self.statusBox, stretch=1)
        for widget in (self.crosshairButton, self.settingsButton): bar.addWidget(widget)
        root.addWidget(topBar)

        # the views, with the header panel to their right
        self.sliceViews = {view: _pglSliceView(view) for view in VIEW_NAMES}
        # with OpenGL, the 3D view draws the surfaces too. The window draws an OpenGL view through a context of its own, which must be of
        # the same kind for the two to share the picture (macOS cannot share a 4.1 core context with its default 2.1 one): as the window
        # takes the default format when it is made, set that first
        useOpenGL = bool(self.surfaces) and _openGLAvailable()
        if useOpenGL:
            from PySide6.QtGui import QSurfaceFormat
            QSurfaceFormat.setDefaultFormat(_openGLFormat(samples=0))
        self.view3D = _pgl3DGLView() if useOpenGL else _pgl3DView()
        if self.view3D.drawsSurfaces: self.view3D.setSurfaces({index: {"vertices": surface["mesh"].vertices, "faces": surface["mesh"].faces,
                                                                         "curvature": surface["mesh"].curvature, "color": surface["color"]} for index, surface in enumerate(self.surfaces)})
        # the surface view (with OpenGL and surfaces): only the canonical anatomy's surfaces, in its own camera
        self.surfaceView = None
        if useOpenGL:
            self.surfaceView = _pgl3DGLView()
            self.surfaceView.showBox, self.surfaceView.showCrosshair = False, False
            # (its box holds the inflated hemispheres moved apart: closer in, the brain fills the view)
            self.surfaceView.DEFAULT_ZOOM = self.surfaceView.zoom = 1.5
        self.montage = _pglMontageView()
        self.viewArea = QWidget()
        self.viewGrid = QGridLayout(self.viewArea)
        self.viewGrid.setContentsMargins(4, 4, 4, 4)
        self.viewGrid.setSpacing(4)
        # every view is the view area's from the start (placeViews shows those the mode shows): one never shown would otherwise have
        # no parent and be left for Python to delete as the process ends, after Qt has gone, crashing the application on quitting
        for widget in self.allViews(): widget.setParent(self.viewArea); widget.hide()
        self.headerPanel = self.buildHeaderPanel()
        # the ROI pane to the left of the views (with ROIs given) and the header's to their right. Each retracts to its side (the arrow on
        # its divider; the Header button for the header), starting closed, and can be pulled over the views (as the database viewer's
        # right pane: from either end its arrow opens it halfway); pulled past the views, a pane shrinks the other to make room
        self.roiPanel = _pglROIPanel(self)
        # the overlay's colorbar, over the views' right edge while an overlay is shown (so showing it moves nothing)
        self.colorbar = _pglColorbar(); self.colorbar.hide()
        self.colorbarArea = viewsAndColorbar = _pglColorbarArea(self.viewArea, self.colorbar, self.colorbarPlacement)
        self.colorbarArea.watch(self.allViews())
        self.splitter = _pglSidePanesSplitter(self.roiPanel, viewsAndColorbar, self.headerPanel, (420, 440), paneNames={"left": "ROI", "right": "header"},
                                              workspaceName="the views", preferenceName="panes")
        self.splitter.setSizes([0, 1440, 0])
        self.splitter.setPaneAvailable("left", bool(self.rois))
        # the ROI panel is redrawn (after changes settle) only while it shows
        self.roiPanelTimer = QTimer(self); self.roiPanelTimer.setSingleShot(True); self.roiPanelTimer.setInterval(60)
        self.roiPanelTimer.timeout.connect(self.refreshROIPanel)
        # a voxel's time series (double click a point) drops down from the top, full width; the arrow on its divider closes and reopens it
        self.timeSeries = _pglTimeSeriesPanel()
        self.seriesSplitter = _pglPaneSplitter(Qt.Vertical, self.timeSeries, self.splitter, 240, paneName="time series", workspaceName="the views", workspaceCollapsible=False)
        self.seriesSplitter.setSizes([0, 1000])
        self.seriesSplitter.updateTab()
        root.addWidget(self.seriesSplitter, stretch=1)

        # position, world coordinates, frames, scans, 3D view and montage controls
        controls = QWidget(); controls.setObjectName("controls")
        controlLayout = QVBoxLayout(controls)
        controlLayout.setContentsMargins(12, 8, 12, 8)
        controlLayout.setSpacing(4)
        # the position, coordinates, frame and scan rows in a column, the overlay cutoffs beside them (above the Slices row's buttons)
        upperColumn = QVBoxLayout(); upperColumn.setContentsMargins(0, 0, 0, 0); upperColumn.setSpacing(4)
        # (kept: updateControls puts the position rows in order in it)
        self.positionLayout = upperColumn
        self.positionRows = [_pglSliderRow(f"{VIEW_NAMES[w].capitalize()} slice") for w in range(3)]
        for worldAxis, row in enumerate(self.positionRows):
            row.valueChanged.connect(partial(self.positionChanged, worldAxis))
            upperColumn.addWidget(row)
        self.worldRow = worldRow = QWidget()
        worldLayout = QHBoxLayout(worldRow)
        worldLayout.setContentsMargins(0, 0, 0, 0)
        worldLayout.setSpacing(8)
        # the space the coordinates are in (coordinateSpaces: those the scan shown has), then the coordinates
        self.coordinateSelector = CenteredComboBox(); self.coordinateSelector.setObjectName("barSelector")
        self.coordinateSelector.setFixedWidth(_pglSliderRow.LABEL_WIDTH)
        self.coordinateSelector.setToolTip("The space the coordinates here and in the line below are in: the magnet (through the qform or the sform),\n"
                                           "the canonical anatomy (when the scan is placed in it), or FreeSurfer's Talairach space (MNI305)")
        self.coordinateSelector.currentIndexChanged.connect(self.coordinateChosen)
        worldLayout.addWidget(self.coordinateSelector)
        self.worldSpins = []
        for letter in ("R", "A", "S"):
            label = QLabel(letter); label.setObjectName("sliderEnd")
            spin = QDoubleSpinBox(); spin.setRange(-100000, 100000); spin.setDecimals(1); spin.setKeyboardTracking(False); spin.setFixedWidth(96)
            spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter); _steadyNumbers(spin)
            spin.setToolTip(f"Coordinate toward {letter} (mm) in the space chosen beside them; type one to move there")
            spin.valueChanged.connect(self.worldChanged)
            worldLayout.addWidget(label); worldLayout.addWidget(spin)
            self.worldSpins.append(spin)
        self.worldNote = QLabel(); self.worldNote.setObjectName("ofLabel")
        worldLayout.addWidget(self.worldNote)
        worldLayout.addStretch(1)
        upperColumn.addWidget(worldRow)

        self.fpsSpin = QSpinBox(); self.fpsSpin.setRange(1, 60); self.fpsSpin.setValue(10); self.fpsSpin.setSuffix(" fps"); self.fpsSpin.setFixedWidth(84)
        self.fpsSpin.setToolTip("Animation speed (frames or scans per second)")
        self.frameRow = _pglSliderRow("Frame", play=True, extra=self.fpsSpin)
        self.frameRow.valueChanged.connect(self.setFrame)
        self.frameRow.playToggled.connect(self.playFrames)
        upperColumn.addWidget(self.frameRow)
        self.scanRow = _pglSliderRow("Scan", play=True)
        self.scanRow.valueChanged.connect(self.setScan)
        self.scanRow.playToggled.connect(self.playScans)
        upperColumn.addWidget(self.scanRow)
        upperColumn.addStretch(1)
        self.cutoffBox = _pglCutoffBox()
        self.cutoffBox.cutoffChosen.connect(lambda key, value: self.setOverlayCutoff(value, self.cutoffChoices[key]))
        self.cutoffBox.chosen.connect(self.cutoffEntryChosen)
        self.upperLayout = upper = QHBoxLayout(); upper.setContentsMargins(0, 0, 0, 0); upper.setSpacing(8)
        upper.addLayout(upperColumn, stretch=1); upper.addWidget(self.cutoffBox)
        controlLayout.addLayout(upper)

        # the slice views: whether the ROIs and the overlay are drawn on the slices, and how opaque (at the Slices row's right end, lined
        # up with the 3D surfaces row's buttons)
        self.sliceColoring = _pglColoringControls("slice views")
        self.sliceColoring.roiAlphaSlider.setToolTip("How opaque the ROIs are drawn on the slice views and their outlines (the 3D surfaces and the 3D view's planes set their own)")
        self.sliceColoring.overlayAlphaSlider.setToolTip("How opaque the overlay is drawn on the slice views and their outlines (the 3D surfaces and the 3D view's planes set their own)")
        self.sliceColoring.changed.connect(self.sliceColoringChanged)

        # the Slices row: the surfaces' outlines on the slice views (and on the 3D view's planes), and the slices' ROIs and overlay; the
        # 3D surfaces row: solid surfaces in the 3D view (which needs OpenGL for them)
        self.outlineRow = _pglSurfaceRow("Slices", "outlines on the slices (and on the 3D view's planes)", coloring=self.sliceColoring)
        self.surfaceRow = _pglSurfaceRow("3D surfaces", "solid surfaces in the 3D view")
        for row, state in ((self.outlineRow, self.outlines2D), (self.surfaceRow, self.surfaces3D)):
            row.setState(state)
            row.changed.connect(self.surfaceRowChanged)
        controlLayout.addWidget(self.surfaceRow)

        # 3D view: rotation and tilt, which planes to draw, reset
        self.row3D = QWidget()
        layout3D = QHBoxLayout(self.row3D)
        layout3D.setContentsMargins(0, 0, 0, 0)
        layout3D.setSpacing(8)
        title3D = QLabel("3D slices"); title3D.setFixedWidth(_pglSliderRow.LABEL_WIDTH)
        layout3D.addWidget(title3D)
        # the planes through the cursor shown (several, or None), where the surfaces rows have their hemispheres
        self.planeSelector = _pglPlaneSelector(); self.planeSelector.setFixedWidth(SELECTOR_WIDTH)
        self.planeSelector.setPlanes(self.shownPlanes)
        self.planeSelector.changed.connect(self.planesChosen)
        layout3D.addWidget(self.planeSelector)
        self.rotateSpin, self.tiltSpin = QSpinBox(), QSpinBox()
        for label, spin, low, high in (("Rotate", self.rotateSpin, -360, 360), ("Tilt", self.tiltSpin, -90, 90)):
            spin.setRange(low, high); spin.setSuffix("°"); spin.setFixedWidth(84); spin.setWrapping(label == "Rotate")
            spin.valueChanged.connect(self.viewAngleChanged)
            layout3D.addWidget(QLabel(label)); layout3D.addWidget(spin)
        self.view3DRotated(*self.view3D.DEFAULT_VIEW)
        layout3D.addSpacing(12)
        reset3D = QToolButton(); reset3D.setText("Reset view")
        reset3D.setToolTip("Back to the first angle, zoom and position (or double click the view). Drag to turn it, right drag (or shift drag) to move it, scroll to zoom")
        reset3D.clicked.connect(self.view3D.resetView)
        layout3D.addWidget(reset3D)
        # the axes: the bounding box, and R, A and S at the positive end of each axis (the crosshairs follow the Crosshairs button)
        self.axesButton = QToolButton(); self.axesButton.setText("Axes"); self.axesButton.setCheckable(True); self.axesButton.setChecked(True)
        self.axesButton.setToolTip("Show the 3D view's axes: its bounding box, and R, A and S at the positive end of each axis\n"
                                   "(the crosshair lines follow the Crosshairs button in the top bar)")
        self.axesButton.toggled.connect(self.axesToggled)
        layout3D.addWidget(self.axesButton)
        layout3D.addStretch(1)
        # how opaque the planes are, under the surfaces rows' α (laid out as their part after the number: a space as wide as their
        # mid-cortical check, held by one never shown)
        rest3D = QWidget(); restLayout = QHBoxLayout(rest3D); restLayout.setContentsMargins(0, 0, 0, 0); restLayout.setSpacing(8)
        ghost = QCheckBox("mid-cortical"); ghost.setMinimumWidth(ghost.sizeHint().width() + 8)
        policy = ghost.sizePolicy(); policy.setRetainSizeWhenHidden(True); ghost.setSizePolicy(policy); ghost.hide()
        self.planeAlphaLabel = planeAlphaLabel = QLabel("α"); planeAlphaLabel.setObjectName("barLabel")
        self.planeAlphaSlider = QSlider(Qt.Horizontal); self.planeAlphaSlider.setRange(5, 100); self.planeAlphaSlider.setFixedWidth(70)
        self.planeAlphaSlider.setValue(100)
        for widget in (planeAlphaLabel, self.planeAlphaSlider): widget.setToolTip("How opaque the 3D view's planes are drawn (see-through, the surfaces show through them)")
        self.planeAlphaSlider.valueChanged.connect(self.planesAlphaChanged)
        for widget in (ghost, planeAlphaLabel, self.planeAlphaSlider): restLayout.addWidget(widget)
        restLayout.addStretch(1)
        rest3D.setMinimumWidth(_pglSliderRow.OF_WIDTH + _pglSliderRow.EXTRA_WIDTH + 8)
        layout3D.addWidget(rest3D)
        # whether the planes show the ROIs and the overlay, and how opaque, apart from the slice views (lined up with the surfaces rows')
        self.planeColoring = _pglColoringControls("3D view's planes")
        self.planeColoring.setState(self.planes3D)
        self.planeColoring.changed.connect(self.planeColoringChanged)
        layout3D.addWidget(self.planeColoring)
        controlLayout.addWidget(self.row3D)
        # the Slices row, under the 3D slices (whose planes its outlines are drawn on too)
        controlLayout.addWidget(self.outlineRow)

        # montage: show every Nth tile
        self.montageRow = QWidget()
        montageLayout = QHBoxLayout(self.montageRow)
        montageLayout.setContentsMargins(0, 0, 0, 0)
        montageLayout.setSpacing(8)
        montageTitle = QLabel("Montage"); montageTitle.setFixedWidth(_pglSliderRow.LABEL_WIDTH)
        montageLayout.addWidget(montageTitle)
        self.stepSpin = QSpinBox(); self.stepSpin.setRange(1, 64); self.stepSpin.setPrefix("every "); self.stepSpin.setFixedWidth(96)
        self.stepSpin.setToolTip("Show every Nth slice or frame")
        self.stepSpin.valueChanged.connect(lambda value: self.render())
        montageLayout.addWidget(self.stepSpin)
        self.montageNote = QLabel(); self.montageNote.setObjectName("ofLabel")
        montageLayout.addWidget(self.montageNote)
        montageLayout.addStretch(1)
        controlLayout.addWidget(self.montageRow)

        # the surface view's controls: the display surface and the data surface (shown in that mode only)
        self.surfaceViewControls = _pglSurfaceViewControls()
        self.surfaceViewControls.setInflatedAvailable(any(surface.get("surface") == "inflated" for surface in self.surfaces))
        self.surfaceViewControls.changed.connect(self.surfaceViewChanged)
        # the overlay cutoffs move beside them in the surface view (placeCutoffBox), laid out wide
        self.surfaceArea = QHBoxLayout(); self.surfaceArea.setContentsMargins(0, 0, 0, 0); self.surfaceArea.setSpacing(12)
        self.surfaceArea.addWidget(self.surfaceViewControls, stretch=1)
        controlLayout.addLayout(self.surfaceArea)

        # a divider above the controls whose arrow hides them, giving the views their room, and brings them back
        self.controlsDivider = _pglPaneDivider(controls, "controls")
        root.addWidget(self.controlsDivider)
        root.addWidget(controls)
        # the bottom row, as slim as the top bar and always shown (the controls above it can be closed all the way): the cursor's
        # voxel and values, and Close at the right
        infoBar = QWidget(); infoBar.setObjectName("infoBar")
        infoLayout = QHBoxLayout(infoBar)
        infoLayout.setContentsMargins(12, 6, 12, 6)
        self.infoLine = QLabel(); self.infoLine.setObjectName("infoLine")
        self.infoLine.setTextInteractionFlags(Qt.TextSelectableByMouse)
        # (the line can be long: it is cut at the right rather than widening the window)
        self.infoLine.setMinimumWidth(0); self.infoLine.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        infoLayout.addWidget(self.infoLine, stretch=1)
        closeButton = QToolButton(); closeButton.setText("Close"); closeButton.setToolTip("Close the viewer")
        closeButton.clicked.connect(self.close)
        infoLayout.addWidget(closeButton)
        root.addWidget(infoBar)

        # signals
        self.scanSelector.currentIndexChanged.connect(lambda index: self.setScan(self.scanSelector.itemData(index)))
        self.dataSelector.currentIndexChanged.connect(lambda index: self.requestStage(self.scanIndex, self.dataSelector.itemData(index), self.vol.includeDiscarded))
        self.discardedButton.toggled.connect(lambda checked: self.requestStage(self.scanIndex, self.vol.stageID, checked))
        self.stageLoaded.connect(self.receiveStage)
        self.viewSelector.currentIndexChanged.connect(lambda index: self.setMode(self.viewSelector.itemData(index)))
        self.orientationSelector.currentIndexChanged.connect(self.orientationChanged)
        self.colormapSelector.currentIndexChanged.connect(self.colormapChanged)
        self.windowLow.valueChanged.connect(self.windowEdited)
        self.windowHigh.valueChanged.connect(self.windowEdited)
        self.autoButton.clicked.connect(self.autoWindow)
        self.gammaSpin.valueChanged.connect(self.gammaChanged)
        self.crosshairButton.toggled.connect(self.displayOptionsChanged)
        # the ROI pane: redrawn when it comes into view, and for the ROI chosen; its voxels worked out again when their choices change
        for signal in [self.splitter.splitterMoved, self.roiPanel.chosen] + [tab.clicked for tab in self.splitter.arrows["left"]]: signal.connect(self.scheduleROIPanel)
        self.roiPanel.goTo.connect(self.goToROI)
        self.roiPanel.choicesChanged.connect(self.roiChoicesChanged)
        for view in self.sliceViews.values():
            view.picked.connect(self.picked)
            view.hovered.connect(self.hovered)
            view.stepped.connect(self.stepped)
            view.windowDragged.connect(self.windowDragged)
            view.doubleClicked.connect(self.viewDoubleClicked)
        self.timeSeries.frameChosen.connect(self.setFrame)
        self.seriesSplitter.tab.clicked.connect(self.updateTimeSeries)
        self.seriesSplitter.splitterMoved.connect(self.updateTimeSeries)
        self.seriesRead.connect(self.receiveSeries, Qt.QueuedConnection)
        self.timeSeries.fullRangeWanted.connect(self.showFullRange)
        self.statisticsRead.connect(self.receiveStatistics, Qt.QueuedConnection)
        self.activityProgress.connect(self.setActivityProgress, Qt.QueuedConnection)
        self.overlayLoaded.connect(self.receiveOverlay, Qt.QueuedConnection)
        self.view3D.rotated.connect(self.view3DRotated)
        self.montage.tileClicked.connect(self.tileClicked)
        self.montage.tileActivated.connect(self.tileActivated)

        # animation
        self.frameTimer, self.scanTimer = QTimer(self), QTimer(self)
        self.frameTimer.timeout.connect(lambda: self.setFrame((self.frame + 1) % max(self.vol.nFrames, 1)))
        self.scanTimer.timeout.connect(lambda: self.setScan((self.scanIndex + 1) % len(self.volumes)))
        self.fpsSpin.valueChanged.connect(self.fpsChanged)

        # the number boxes leave Left and Right to the viewer, but while a number is typed in them (_pglArrowKeysFilter)
        self.arrowKeysFilter = _pglArrowKeysFilter(self)
        for box in self.findChildren(QAbstractSpinBox): box.installEventFilter(self.arrowKeysFilter)
        # keys: the arrows as the settings choose (arrowPressed; by default up/down step the active view's slice, left/right the frame),
        # space plays, page up/down the scan
        for key, action in ((Qt.Key_Up, lambda: self.arrowPressed("vertical", 1)), (Qt.Key_Down, lambda: self.arrowPressed("vertical", -1)),
                            (Qt.Key_Right, lambda: self.arrowPressed("horizontal", 1)), (Qt.Key_Left, lambda: self.arrowPressed("horizontal", -1)),
                            (Qt.Key_Space, lambda: self.frameRow.playButton.toggle()), (Qt.Key_PageDown, lambda: self.setScan(min(self.scanIndex + 1, len(self.volumes) - 1))),
                            (Qt.Key_PageUp, lambda: self.setScan(max(self.scanIndex - 1, 0)))):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WindowShortcut)
            shortcut.activated.connect(action)

    # =====================================================================
    def restorePreferences(self):
        """The view, colormap and display options chosen last time, and the window's size and place."""
        geometry = self.preferences.value("geometry")
        if isinstance(geometry, QByteArray): self.restoreGeometry(geometry)
        mode = self.preferences.value("viewMode")
        if mode in {item[1] for item in self.VIEW_MODES if item is not None} and self.modeAvailable(mode): self.mode = mode
        if self.mode in self.SINGLE_VIEWS or self.mode in ("three", "multi", "3d"): self.previousMultiMode = self.mode if self.mode in ("three", "multi", "3d") else "three"
        self.chosenMode = self.mode
        # a scan of a few slices (e.g. a scout) opens in its own plane when a single plane is chosen
        thinView = self.vol.fewSliceView()
        if thinView is not None and self.mode in self.SINGLE_VIEWS: self.mode = self.activeView = thinView
        colormap = self.preferences.value("colormap")
        if colormap in COLORMAPS: self.colormap = colormap
        colormap = self.preferences.value("overlay/colormap")
        if colormap in OVERLAY_COLORMAPS: self.defaultOverlayColormap = colormap
        try:
            # an opacity under the slider's 5% floor was saved before the floor existed, and hid the overlay: use the default
            opacity = float(self.preferences.value("overlay/opacity", self.overlayAlpha))
            if opacity >= 0.05: self.overlayAlpha = min(opacity, 1.0)
        except (TypeError, ValueError):
            pass
        orientation = self.preferences.value("montageOrientation")
        if orientation in VIEW_NAMES: self.montageOrientation = orientation
        choice = self.preferences.value("coordinates")
        if isinstance(choice, str) and choice: self.coordinateChoice = choice
        value = self.preferences.value("crosshair")
        if value is not None:
            with QSignalBlocker(self.crosshairButton): self.crosshairButton.setChecked(value in (True, "true", "1", 1))
        self.crosshair = self.crosshairButton.isChecked()
        # how surfaces are shown, and whether the 3D view shows the planes
        import json
        try:
            planes = json.loads(self.preferences.value("view3D/shownPlanes") or "null")
        except (TypeError, ValueError):
            planes = None
        if isinstance(planes, list): self.shownPlanes = [view for view in VIEW_NAMES if view in planes]
        # (before the planes were chosen each: the Slices check, off for none)
        elif self.preferences.value("view3D/slices") in (False, "false", "0", 0): self.shownPlanes = []
        # the default surface colors (the settings'), then the surfaces' rows, as they were left (in those colors, the first time)
        for key, colors in self.defaultSurfaceColors.items():
            for surface in colors:
                color = self.preferences.value(f"settings/{key}Colors/{surface}")
                if isinstance(color, str) and QColor(color).isValid(): colors[surface] = QColor(color).name()
        # what the arrow keys do
        actions = {key for key, _ in ARROW_ACTIONS}
        for pair, setting in self.arrowKeys.items():
            action = self.preferences.value(f"settings/arrowKeys/{pair}/action")
            if action in actions: setting["action"] = action
            try: setting["step"] = int(min(max(int(self.preferences.value(f"settings/arrowKeys/{pair}/step", setting["step"])), 1), ARROW_STEP_MAX))
            except (TypeError, ValueError): pass
            wrap = self.preferences.value(f"settings/arrowKeys/{pair}/wrap")
            if wrap is not None: setting["wrap"] = wrap in (True, "true", "1", 1)
        for row, key, prefix in ((self.outlineRow, "outlines", "slices/outlines"), (self.surfaceRow, "surfaces", "view3D/surfaces")):
            row.setState({"whiteColor": self.defaultSurfaceColors[key]["white"], "pialColor": self.defaultSurfaceColors[key]["pial"]})
            row.setState({name: self.preferences.value(f"{prefix}/{name}") for name in row.state()})
        self.outlines2D, self.surfaces3D = self.outlineRow.state(), self.surfaceRow.state()
        self.planeColoring.setState({key: self.preferences.value(f"view3D/planes/{key}") for key in self.planes3D})
        self.planes3D = self.planeColoring.state()
        self.planeSelector.setPlanes(self.shownPlanes)
        self.surfaceViewControls.setState({key: self.preferences.value(f"surfaceView/{key}") for key in self.surfaceViewControls.state()})
        try:
            self.planesAlpha = min(max(float(self.preferences.value("view3D/planeAlpha", self.planesAlpha)), 0.05), 1.0)
        except (TypeError, ValueError):
            pass
        with QSignalBlocker(self.planeAlphaSlider): self.planeAlphaSlider.setValue(int(round(self.planesAlpha * 100)))
        self.view3D.showAxes = self.preferences.value("view3D/axes", True) not in (False, "false", "0", 0)
        with QSignalBlocker(self.axesButton): self.axesButton.setChecked(self.view3D.showAxes)
        self.updateSliceChecks()
        with QSignalBlocker(self.viewSelector): self.viewSelector.setCurrentIndex(self.viewSelector.findData(self.mode))
        with QSignalBlocker(self.colormapSelector): self.colormapSelector.setCurrentIndex(self.colormapSelector.findData(self.colormap))
        with QSignalBlocker(self.orientationSelector): self.orientationSelector.setCurrentIndex(self.orientationSelector.findData(self.montageOrientation))
        self.splitter.restorePane(self.preferences)
        # the ROIs: their opacity, whether hemispheres share colors, the colors chosen and (by name) those drawn last time
        self.restoreROIPreferences()
        # whether the slice views draw the ROIs and the overlay (their opacities restored with the ROIs' and the overlay's)
        for key in self.sliceShown:
            value = self.preferences.value(f"slices/{key}")
            if value is not None: self.sliceShown[key] = value in (True, "true", "1", 1)
        self.syncSliceColoring()
        # the time series panel keeps its height and its plot choices, but opens only when a point is double clicked (or by its arrow)
        self.timeSeries.setChoices(self.preferences.value("timeSeries/plot"), self.preferences.value("timeSeries/seriesRange"), self.preferences.value("timeSeries/fourierRange"))
        self.seriesSplitter.restorePane(self.preferences)
        if self.seriesOpen(): self.seriesSplitter.togglePane()
        # the controls, shown or hidden as they were left
        shown = self.preferences.value("controls/shown")
        if shown is not None: self.controlsDivider.setPaneShown(shown in (True, "true", "1", 1))

    # =====================================================================
    def savePreferences(self, *args):
        self.preferences.setValue("geometry", self.saveGeometry())
        self.preferences.setValue("viewMode", self.chosenMode)
        self.preferences.setValue("colormap", self.colormap)
        self.preferences.setValue("montageOrientation", self.montageOrientation)
        self.preferences.setValue("crosshair", self.crosshair)
        self.preferences.setValue("coordinates", self.coordinateChoice)
        if self.surfaces:
            for state, prefix in ((self.outlines2D, "slices/outlines"), (self.surfaces3D, "view3D/surfaces")):
                for key, value in state.items(): self.preferences.setValue(f"{prefix}/{key}", value)
        import json
        self.preferences.setValue("view3D/shownPlanes", json.dumps(self.shownPlanes))
        self.preferences.setValue("view3D/planeAlpha", self.planesAlpha)
        self.preferences.setValue("view3D/axes", self.view3D.showAxes)
        for key, value in self.planes3D.items(): self.preferences.setValue(f"view3D/planes/{key}", value)
        for key, value in self.surfaceViewControls.state().items(): self.preferences.setValue(f"surfaceView/{key}", value)
        self.preferences.setValue("controls/shown", self.controlsDivider.paneShown())
        self.preferences.setValue("overlay/colormap", self.defaultOverlayColormap)
        self.preferences.setValue("overlay/opacity", self.overlayAlpha)
        for key, value in self.sliceShown.items(): self.preferences.setValue(f"slices/{key}", value)
        self.splitter.savePane(self.preferences)
        if self.rois:
            import json
            self.preferences.setValue("rois/opacity", self.roiAlpha)
            self.preferences.setValue("rois/pairHemispheres", self.pairHemispheres)
            self.preferences.setValue("rois/colors", json.dumps(self.roiCustomColors))
            self.preferences.setValue("rois/shown", json.dumps(sorted({self.roiKey(index) for index in self.roiShown})))
            self.preferences.setValue("rois/follow", self.roiPanel.followCheck.isChecked())
            self.preferences.setValue("rois/voxelChoices", json.dumps(self.roiPanel.choices()))
            # the histogram's pane in the ROI pane: its height, or collapsed
            if self.roiPanel.splitPlaced: self.roiPanel.split.savePane(self.preferences)
        self.seriesSplitter.savePane(self.preferences)
        self.preferences.setValue("timeSeries/plot", self.timeSeries.plotMode())
        self.preferences.setValue("timeSeries/seriesRange", self.timeSeries.choices["series"])
        self.preferences.setValue("timeSeries/fourierRange", self.timeSeries.choices["fourier"])

    # =====================================================================
    def showEvent(self, event):
        super().showEvent(event)
        # the widgets' sizes are final once styled and shown
        self.alignSliderRows()

    # =====================================================================
    def placeCutoffBox(self, surfaceMode):
        """The overlay cutoffs: beside the surface view's rows, wide (surfaceMode), else beside the position rows, over the Slices row's buttons."""
        box = self.cutoffBox
        if surfaceMode == box.wide: return
        (self.upperLayout if surfaceMode else self.surfaceArea).removeWidget(box)
        box.setWide(surfaceMode)
        if surfaceMode:
            box.setFixedWidth(self.WIDE_CUTOFFS)
            self.surfaceArea.addWidget(box)
        else:
            box.setFixedWidth(self.sliceColoring.sizeHint().width())
            self.upperLayout.addWidget(box)

    # =====================================================================
    def alignSliderRows(self):
        """Shorten the position, frame and scan rows so that their "of …" text ends where the Slices row's α begins."""
        # the cutoffs' box as wide as the Slices row's buttons (their size once styled), so it stands right over them (wide beside the surface view's rows)
        tall = self.sliceColoring.sizeHint().width()
        if not self.cutoffBox.wide: self.cutoffBox.setFixedWidth(tall)
        # (the rows stand in a column left of the cutoffs' box: their right end is the box's width and a space short of the row's)
        offset = self.outlineRow.alphaOffset() - tall - 8
        for row in self.positionRows + [self.frameRow, self.scanRow]: row.alignToAlpha(offset)

    # =====================================================================
    def closeEvent(self, event):
        self.frameTimer.stop(); self.scanTimer.stop()
        # the 3D view's textures and buffers go while their OpenGL context is still there (the process may end right after)
        if self.view3D.drawsSurfaces: self.view3D.releaseGL()
        super().closeEvent(event)

    # +++++++++++++++++++++++++++++++ layout ++++++++++++++++++++++++++++++++
    # =====================================================================
    def openSettings(self):
        """The Settings button: the viewer's settings dialog (_pglViewerSettings)."""
        if self.settingsDialog is None: self.settingsDialog = _pglViewerSettings(self)
        self.settingsDialog.show(); self.settingsDialog.raise_(); self.settingsDialog.activateWindow()

    # =====================================================================
    def setArrowKey(self, pair, **values):
        """Change what a pair of arrow keys does (pair: "horizontal" or "vertical"; values: action, one of ARROW_ACTIONS, step, wrap),
        kept for the next time."""
        setting = self.arrowKeys[pair]
        for name, value in values.items():
            if name == "action" and value in {key for key, _ in ARROW_ACTIONS}: setting["action"] = value
            elif name == "step": setting["step"] = int(min(max(int(value), 1), ARROW_STEP_MAX))
            elif name == "wrap": setting["wrap"] = bool(value)
            else: continue
            self.preferences.setValue(f"settings/arrowKeys/{pair}/{name}", setting[name])

    # =====================================================================
    def arrowPressed(self, pair, sign):
        """An arrow key: what its pair does (arrowKeys), by its step, toward the positive end for Right and Up (sign 1), wrapping at the
        ends if chosen."""
        setting = self.arrowKeys[pair]
        steps, wrap, action = sign * setting["step"], setting["wrap"], setting["action"]

        def moved(position, count):
            return (position + steps) % count if wrap else min(max(position + steps, 0), count - 1)
        if action == "frame": self.setFrame(moved(self.frame, max(self.vol.nFrames, 1)))
        elif action == "scan": self.setScan(moved(self.scanIndex, max(len(self.volumes), 1)))
        elif action == "slice": self.stepped(self.activeView, steps, wrap=wrap)
        else: self.stepped(ARROW_SHIFT_VIEWS[action], steps, wrap=wrap, activate=False)

    # =====================================================================
    def setDefaultSurfaceColor(self, row, surface, color):
        """Make color ("#rrggbb") the one the white or pial surface (surface) is drawn in by default in a surfaces row (row: "outlines" or
        "surfaces"), kept for the next time."""
        self.defaultSurfaceColors[row][surface] = QColor(color).name()
        self.preferences.setValue(f"settings/{row}Colors/{surface}", self.defaultSurfaceColors[row][surface])

    # =====================================================================
    def applySurfaceColors(self, key):
        """Give a surfaces row (key: "outlines", the slice outlines, or "surfaces", the 3D surfaces) its default surface colors."""
        row = {"outlines": self.outlineRow, "surfaces": self.surfaceRow}[key]
        row.setState({"whiteColor": self.defaultSurfaceColors[key]["white"], "pialColor": self.defaultSurfaceColors[key]["pial"]})
        self.surfaceRowChanged()

    # =====================================================================
    def placeViews(self):
        """Put the views the mode shows in the grid, and hide the rest."""
        for widget in self.allViews():
            self.viewGrid.removeWidget(widget)
            widget.hide()
        for index in range(3):
            self.viewGrid.setRowStretch(index, 0); self.viewGrid.setColumnStretch(index, 0)
        placements = {
            "three": [(self.sliceViews["sagittal"], 0, 0), (self.sliceViews["coronal"], 0, 1), (self.sliceViews["axial"], 0, 2)],
            "multi": [(self.sliceViews["sagittal"], 0, 0), (self.sliceViews["coronal"], 0, 1), (self.sliceViews["axial"], 1, 0), (self.view3D, 1, 1)],
            "3d": [(self.view3D, 0, 0)],
            "surface": [(self.surfaceView, 0, 0)],
        }
        placed = placements.get(self.mode) or ([(self.sliceViews[self.mode], 0, 0)] if self.mode in self.SINGLE_VIEWS else [(self.montage, 0, 0)])
        for widget, row, column in placed:
            self.viewGrid.addWidget(widget, row, column)
            self.viewGrid.setRowStretch(row, 1); self.viewGrid.setColumnStretch(column, 1)
            widget.show()
        self.orientationSelector.setVisible(self.mode in self.MONTAGES)

    # =====================================================================
    def allViews(self):
        """Every view widget: the slice views, the 3D view, the surface view (with OpenGL and surfaces) and the montage."""
        return list(self.sliceViews.values()) + [self.view3D] + ([self.surfaceView] if self.surfaceView is not None else []) + [self.montage]

    # =====================================================================
    def modeAvailable(self, mode):
        """Whether a view mode has anything to show: all scans needs several scans, all frames a scan with several frames, the surface
        view the canonical anatomy's surfaces (and OpenGL)."""
        if mode == "surface": return self.surfaceView is not None and bool(self.surfaces)
        if mode == "scans": return len(self.volumes) > 1
        if mode == "frames": return self.vol.nFrames > 1
        return True

    # =====================================================================
    def updateModeChoices(self):
        """Gray out view modes with nothing to show (for the shown scan: all frames; without surfaces or OpenGL: the surface view), and
        leave one if it is chosen."""
        model = self.viewSelector.model()
        for index in range(self.viewSelector.count()):
            item = model.item(index) if hasattr(model, "item") else None
            # (separators have no mode)
            if item is not None and self.viewSelector.itemData(index) is not None: item.setEnabled(self.modeAvailable(self.viewSelector.itemData(index)))
        if not self.modeAvailable(self.mode): self.setMode(self.previousMultiMode, chosen=False)

    # =====================================================================
    def setMode(self, mode, *, chosen=True):
        """Show a view mode; chosen: picked by the user (saved with the preferences), not by the viewer (e.g. for a scout)."""
        if mode is None or not self.modeAvailable(mode): return
        if chosen: self.chosenMode = mode
        if mode == self.mode: return
        if mode in ("three", "multi", "3d"): self.previousMultiMode = mode
        if mode in self.SINGLE_VIEWS: self.activeView = mode
        self.mode = mode
        with QSignalBlocker(self.viewSelector): self.viewSelector.setCurrentIndex(self.viewSelector.findData(mode))
        self.placeViews()
        self.updateControls()
        self.render()

    # ++++++++++++++++++++++++++++++ state changes ++++++++++++++++++++++++++
    # =====================================================================
    def setCursor(self, voxel, *, anchor=True):
        """Move the cursor to a voxel of the shown scan; anchor also moves the world point that other scans follow."""
        self.cursor = [int(min(max(voxel[k], 0), self.vol.shape3[k] - 1)) for k in range(3)]
        if anchor: self.world = self.vol.voxelToWorld(self.cursor)
        self.message = ""
        self.updateControls()
        self.render()
        self.updateTimeSeries()

    # =====================================================================
    def setFrame(self, frame):
        self.frame = int(min(max(frame, 0), max(self.vol.nFrames - 1, 0)))
        self.updateControls()
        self.render()
        self.updateTimeSeries()
        self.scheduleROIPanel()

    # =====================================================================
    def setScan(self, index):
        """Show another scan at the same place in the head (its voxel nearest the world point) and frame."""
        if index is None or not 0 <= index < len(self.volumes): return
        if index != self.scanIndex:
            self.scanIndex = int(index)
            self.cursor = self.vol.worldToVoxel(self.world)
            self._frameSeries = {}
            self.refreshHeader()
            self.updateModeChoices()
            # a scan of a few slices shown in a single plane: show its own plane
            thinView = self.vol.fewSliceView()
            if thinView is not None and self.mode in self.SINGLE_VIEWS: self.setMode(thinView, chosen=False)
            # a computed map drawn, or whose cutoff applies, needs the new scan's statistics
            if isinstance(self.overlayChoice, str) or any(isinstance(self.cutoffChoices[key], str) for key in self.cutoffPinned): self.requestStatistics(self.scanIndex)
            self.syncOverlayChoices()
        with QSignalBlocker(self.scanSelector): self.scanSelector.setCurrentIndex(self.scanIndex)
        self.syncDataChoices()
        self.updateControls()
        self.render()
        self.updateTimeSeries()
        self.scheduleROIPanel()

    # =====================================================================
    def positionChanged(self, worldAxis, value):
        voxelAxis = self.vol.orientation()[0][worldAxis]
        voxel = list(self.cursor)
        voxel[voxelAxis] = value
        self.setCursor(voxel)

    # =====================================================================
    def worldChanged(self, value):
        """A typed coordinate (in the space chosen, coordinateSpace): move to the voxel there (if it is inside the scan)."""
        typed = [spin.value() for spin in self.worldSpins]
        # the point in the world the scans are linked in (the displayed transform's), exactly as typed
        world = (self.vol.transform()[0] @ np.linalg.inv(self.coordinateSpace()["matrix"]) @ np.array(typed + [1.0]))[:3]
        voxel = self.vol.worldToVoxel(world, clip=False)
        if voxel is None:
            self.message = f"({typed[0]:.1f}, {typed[1]:.1f}, {typed[2]:.1f}) mm is outside {self.vol.name}"
            self.updateInfo()
            return
        self.cursor = voxel
        self.world = np.array(world, dtype=float)
        self.message = ""
        self.updateControls()
        self.render()

    # =====================================================================
    def playFrames(self, playing):
        if playing and self.vol.nFrames > 1: self.frameTimer.start(int(1000 / self.fpsSpin.value()))
        else:
            self.frameTimer.stop()
            self.frameRow.setPlaying(False)

    # =====================================================================
    def playScans(self, playing):
        if playing and len(self.volumes) > 1: self.scanTimer.start(int(1000 / self.fpsSpin.value()))
        else:
            self.scanTimer.stop()
            self.scanRow.setPlaying(False)

    # =====================================================================
    def fpsChanged(self, fps):
        for timer in (self.frameTimer, self.scanTimer):
            if timer.isActive(): timer.setInterval(int(1000 / fps))

    # =====================================================================
    def orientationChanged(self, index):
        self.montageOrientation = self.orientationSelector.itemData(index)
        self._frameSeries = {}
        self.updateControls()
        self.render()

    # =====================================================================
    def colormapChanged(self, index):
        self.colormap = self.colormapSelector.itemData(index)
        self.render()

    # =====================================================================
    def openOverlayDialog(self):
        """The Overlay button: show the overlays dialog (made the first time), over the viewer."""
        if self.overlayDialog is None: self.overlayDialog = _pglOverlayDialog(self)
        self.overlayDialog.sync()
        self.overlayDialog.show(); self.overlayDialog.raise_(); self.overlayDialog.activateWindow()

    # =====================================================================
    def overlayChoices(self):
        """What can be drawn over the scan, by where it comes from (for the overlays dialog): [(source, [(name, choice, enabled,
        tooltip)])]: the viewer's (the maps computed from the scan, the other scans loaded), then each product's (productOverlays),
        each starting with None (nothing drawn), so it is easy to find whichever is open."""
        viewer = []
        for kind, label in _pglViewerVolume.COMPUTED_MAPS.items():
            several = self.vol.nFrames > 1
            viewer.append((label, kind, several, f"{_pglViewerVolume.COMPUTED_LABELS[kind]}, computed from the scan's frames" if several else f"{self.vol.name} has one frame, so it has no {label}"))
        if len(self.volumes) > 1:
            for index, volume in enumerate(self.volumes):
                viewer.append((volume.name, index, index != self.scanIndex, "Another scan, resampled through both scans' transforms, to check how they line up" if index != self.scanIndex else "The scan shown"))
        sources = {"Viewer: computed maps and scans loaded": viewer}
        for index, overlay in enumerate(self.productOverlays):
            sources.setdefault(overlay["source"], []).append((overlay["name"], ("product", index), True, overlay["label"].replace("\n", " ")))
        nothing = ("None", None, True, "Draw nothing over the scan")
        return [(source, [nothing] + entries) for source, entries in sources.items()]

    # =====================================================================
    def overlayKey(self, choice=False):
        """A name for an overlay (choice; the one drawn by default) that stays the same as scans are shown: for its colormap and cutoff."""
        choice = self.overlayChoice if choice is False else choice
        if choice is None: return None
        if isinstance(choice, str): return f"computed/{choice}"
        if isinstance(choice, int): return f"scan/{choice}"
        return f"product/{self.productOverlays[choice[1]]['key']}"

    # =====================================================================
    @property
    def overlayColormap(self):
        """The colormap the overlay is drawn in: the one chosen for it, else a product's own, else the viewer's (defaultOverlayColormap)."""
        choice = self.overlayChoice
        if self.overlayKey(choice) in self.overlayColormaps: return self.overlayColormaps[self.overlayKey(choice)]
        if isinstance(choice, tuple): return self.productOverlays[choice[1]]["colormap"]
        return self.defaultOverlayColormap

    # =====================================================================
    def setOverlayChoice(self, choice):
        """Draw a map computed from the scan over it, another scan, a product's map, or nothing; a computed map needs the scan's
        statistics, and a product's map to be read, each on a thread when not known yet."""
        if choice == self.overlayChoice: return
        self.overlayChoice = choice
        # the overlay chosen is the one whose cutoff the cutoffs' box sets
        if choice is not None: self.cutoffSelected = self.overlayKey(choice)
        if isinstance(choice, str): self.requestStatistics(self.scanIndex)
        if isinstance(choice, tuple): self.requestOverlay(choice[1])
        self.syncOverlayChoices()
        self.updateInfo()
        self.render()
        self.scheduleROIPanel()

    # =====================================================================
    def syncOverlayChoices(self):
        """Show what is drawn on the Overlay button and in the overlays dialog."""
        name = self.overlayName()
        shown = name if len(name) <= 24 else name[:23] + "…"
        self.overlayDialogButton.setText(f"Overlay: {shown}…")
        self.syncCutoffBox()
        if self.overlayDialog is not None and self.overlayDialog.isVisible(): self.overlayDialog.sync()

    # =====================================================================
    def setOverlayColormap(self, name):
        """Draw the overlay in colormap name: remembered for a product's map; for the viewer's maps, the one they share (saved)."""
        if self.overlayChoice is None or name == self.overlayColormap: return
        if isinstance(self.overlayChoice, tuple): self.overlayColormaps[self.overlayKey()] = name
        else: self.defaultOverlayColormap = name
        self.render()

    # =====================================================================
    def setOverlayAlpha(self, alpha):
        """How opaque the overlay is drawn on the slice views (0.05 to 1), shown on the Slices row's slider."""
        self.overlayAlpha = min(max(float(alpha), 0.05), 1.0)
        self.syncSliceColoring()
        if self.overlayChoice is not None: self.render()

    # =====================================================================
    def overlayName(self, choice=False):
        """An overlay's name (choice; the one drawn by default), or "None"."""
        choice = self.overlayChoice if choice is False else choice
        if choice is None: return "None"
        if isinstance(choice, str): return _pglViewerVolume.COMPUTED_MAPS[choice]
        if isinstance(choice, int): return self.volumes[choice].name
        return self.productOverlays[choice[1]]["name"]

    # =====================================================================
    def overlayCutoffValue(self, choice=False):
        """The cutoff set for an overlay (choice; the one drawn by default), or None: a product's map starts with its action's."""
        choice = self.overlayChoice if choice is False else choice
        key = self.overlayKey(choice)
        if key is None: return None
        if key not in self.overlayCutoffs: self.overlayCutoffs[key] = self.productOverlays[choice[1]].get("cutoff") if isinstance(choice, tuple) else None
        return self.overlayCutoffs[key]

    # =====================================================================
    def overlayCutoff(self, choice=False):
        """The cutoff an overlay (choice; the one drawn by default) applies: its values below it are not drawn; None when it has none, or
        it is at the overlay's lowest value, or the overlay's values are not known yet."""
        choice = self.overlayChoice if choice is False else choice
        value, found = self.overlayCutoffValue(choice), self.overlayDataRange(choice)
        return value if value is not None and found is not None and value > found[0] else None

    # =====================================================================
    def setOverlayCutoff(self, value, choice=False):
        """Set an overlay's cutoff (choice; the one drawn by default): its values below value are not drawn (None, or its lowest value,
        cuts nothing). Set above its lowest value, the overlay stays in the cutoffs' box, its cutoff applying to every overlay shown;
        an overlay whose cutoff is only its action's default is dropped from the box once another overlay is chosen."""
        choice = self.overlayChoice if choice is False else choice
        key = self.overlayKey(choice)
        if key is None: return
        self.overlayCutoffs[key] = None if value is None else float(value)
        self.cutoffChoices[key] = choice
        if self.overlayCutoff(choice) is not None and key not in self.cutoffPinned: self.cutoffPinned.append(key)
        self.cutoffSelected = key
        self.syncCutoffBox()
        self.render()
        self.updateInfo()

    # =====================================================================
    def cutoffEntries(self):
        """The overlays the cutoffs' box lists, as choices: those whose cutoffs were set, then the overlay drawn (if not among them)."""
        choices = [self.cutoffChoices[key] for key in self.cutoffPinned]
        if self.overlayChoice is not None and self.overlayKey() not in self.cutoffPinned: choices.append(self.overlayChoice)
        return choices

    # =====================================================================
    def activeCutoffs(self):
        """The cutoffs that apply to the overlay drawn: [(choice, cutoff)] of the overlays listed in the cutoffs' box with a cutoff."""
        return [(choice, cutoff) for choice, cutoff in ((choice, self.overlayCutoff(choice)) for choice in self.cutoffEntries()) if cutoff is not None]

    # =====================================================================
    def syncCutoffBox(self):
        """Show the overlays whose cutoffs apply, and the cutoff of the one chosen, in the cutoffs' box."""
        entries = []
        for choice in self.cutoffEntries():
            key = self.overlayKey(choice)
            self.cutoffChoices[key] = choice
            found = self.overlayDataRange(choice)
            source = self.productOverlays[choice[1]]["source"] if isinstance(choice, tuple) else "the viewer"
            entries.append({"key": key, "name": self.overlayName(choice), "tip": f"{self.overlayName(choice)} ({source})" + ("" if found is None else f": values {found[0]:.4g} to {found[1]:.4g}"),
                            "known": found is not None, "low": None if found is None else found[0], "high": None if found is None else found[1],
                            "value": self.overlayCutoffValue(choice), "shown": choice == self.overlayChoice})
        self.cutoffBox.setEntries(entries, self.cutoffSelected)

    # =====================================================================
    def cutoffEntryChosen(self, key):
        """An overlay chosen in the cutoffs' box: its cutoff is the one the box's slider sets."""
        self.cutoffSelected = key

    # =====================================================================
    def overlayDataRange(self, choice=False):
        """An overlay's values (choice; the one drawn by default), (lowest, highest), for its cutoff's range; None until they are known
        (or with no overlay)."""
        choice = self.overlayChoice if choice is False else choice
        if choice is None: return None
        if isinstance(choice, tuple):
            loaded = self._overlayVolumes.get(choice[1])
            return None if loaded is None else loaded["dataRange"]
        if isinstance(choice, str):
            computed = self.computedMap(choice)
            if computed is None: return None
            # worked out once for each map (it is asked for at every drawing while its cutoff applies)
            cached = self._computedRanges.get((self.scanIndex, choice))
            if cached is not None and cached[0] is computed[0]: return cached[1]
            finite = computed[0][np.isfinite(computed[0])]
            found = (float(finite.min()), float(finite.max())) if finite.size else tuple(computed[1])
            self._computedRanges[(self.scanIndex, choice)] = (computed[0], found)
            return found
        other = self.volumes[choice]
        return tuple(other._statistics["fullRange"]) if other._statistics is not None else tuple(other.displayWindow())

    # =====================================================================
    def overlayDescription(self):
        """A line on the overlay drawn, for the overlays dialog: what it is, where it comes from, and its state."""
        choice = self.overlayChoice
        if choice is None: return "Nothing is drawn over the scan."
        problem = self.overlayProblem()
        if isinstance(choice, tuple):
            overlay = self.productOverlays[choice[1]]
            loaded = self._overlayVolumes.get(choice[1])
            frames = f", {loaded['volume'].nFrames} frames (following the frame shown)" if loaded is not None and loaded["volume"].nFrames > 1 else ""
            placed = f", on {overlay['placement']}" if overlay.get("placement") else ""
            text = f"{overlay['name']}: {overlay['label'].replace(chr(10), ' ')}, from {overlay['source']}{placed}{frames}."
        elif isinstance(choice, str): text = f"{_pglViewerVolume.COMPUTED_LABELS[choice]}, computed from {self.vol.name}'s frames."
        else: text = f"{self.volumes[choice].name}, resampled through both scans' transforms."
        return text + (f"  {problem}" if problem else "")

    # =====================================================================
    def overlayProblem(self):
        """Why the overlay chosen is not drawn, or None when it is (or none is chosen)."""
        choice = self.overlayChoice
        if choice is None: return None
        if isinstance(choice, str):
            if self.vol.nFrames <= 1: return f"{self.vol.name} has one frame, so it has no {_pglViewerVolume.COMPUTED_MAPS[choice]} map: choose another overlay."
            return "The overlay is still being computed." if self.computedMap() is None else None
        if isinstance(choice, int): return "The overlay is the scan shown: choose another." if choice == self.scanIndex else None
        index = choice[1]
        if index in self._overlayProblems: return f"It could not be read: {self._overlayProblems[index]}"
        if index not in self._overlayVolumes: return "It is being read…"
        if self.overlayOther() is None:
            spaces = self._overlayVolumes[index]["spaces"]
            if "scanner" not in spaces: return f"It is on the canonical anatomy, and {self.vol.name} is not placed in it (align its session with mriAlignToCanonical)."
            return f"{self.vol.name} has no transform to place it with."
        return None

    # =====================================================================
    def overlayOther(self):
        """The overlay drawn when it is another volume (another scan, or a product's map): (volume, mapping (4×4, the shown scan's
        voxels to its voxels), order (of interpolation: 1, linear, for a scan; 0, nearest, for a map, as mrLoadRet)), else None (a
        computed map, none, or a map not read yet or not placed in the shown scan: overlayProblem says why). A product's map is placed
        through a space both it and the shown scan are in: canonical, else this session's scanner space."""
        if isinstance(self.overlayChoice, int) and self.overlayChoice == self.scanIndex: return None
        return self.overlaySource(self.overlayChoice)

    # =====================================================================
    def overlaySource(self, choice):
        """An overlay that is another volume (choice: a scan, the shown one too, or a product's map), as overlayOther gives it: (volume,
        mapping, order), or None (a computed map, none, or a map not read yet or not placed in the shown scan)."""
        vol = self.vol
        if isinstance(choice, int):
            other = self.volumes[choice]
            return other, np.linalg.solve(other.transform()[0], vol.transform()[0]), 1
        if isinstance(choice, tuple):
            loaded = self._overlayVolumes.get(choice[1])
            if loaded is None: return None
            # placed as pglMRIOverlay.getScanData places it (through canonical, then scanner space)
            from .pglMRI import pglMRIOverlay
            placed = pglMRIOverlay.placement(loaded["spaces"], vol.spaces)
            if placed is None: return None
            return loaded["volume"], placed[1], 0
        return None

    # =====================================================================
    def setActivity(self, key, text=None, repaint=False):
        """Say what the viewer is doing in the status box (text, e.g. "Loading Type A on-off R²"), with the seconds it has taken, under key
        until it is done (text None). Several at once are shown together. repaint: show it at once, for work done here rather than on a thread."""
        import time
        if text is None: self.activities.pop(key, None)
        else: self.activities[key] = (text,) + self.activities.get(key, (None, time.monotonic(), None))[1:]
        if self.activities and not self.statusTimer.isActive(): self.statusTimer.start()
        elif not self.activities: self.statusTimer.stop()
        self.showStatus()
        if repaint: self.statusBox.repaint()

    # =====================================================================
    def setActivityProgress(self, key, fraction):
        """How far along the activity under key is (0 to 1), shown as a percent and by the status box's blue bar; ignored once it is done."""
        if key not in self.activities: return
        text, started, _ = self.activities[key]
        self.activities[key] = (text, started, float(fraction))
        self.showStatus()

    # =====================================================================
    def progressReporter(self, key):
        """For a thread: a progress callable(fraction, description) (as pglProgress) sending the activity under key's progress to the
        status box, in whole percents (activityProgress)."""
        last = [-1]
        def report(fraction=None, description=None):
            if fraction is None: return
            percent = int(min(max(float(fraction), 0.0), 1.0) * 100)
            if percent == last[0]: return
            last[0] = percent
            try:
                self.activityProgress.emit(key, percent / 100)
            except RuntimeError:
                pass  # The viewer closed meanwhile.
        return report

    # =====================================================================
    def setStatusNote(self, text, seconds=10):
        """Show text in the status box for a while (e.g. that an overlay could not be read), after anything being done."""
        self.statusNote = text
        self.showStatus()
        # (with the viewer as its context, so it does not fire once the viewer is gone)
        if text: QTimer.singleShot(int(seconds * 1000), self, partial(self.clearStatusNote, text))

    # =====================================================================
    def clearStatusNote(self, text):
        """The note's time is up: clear it, unless another took its place."""
        if self.statusNote != text: return
        self.statusNote = ""
        self.showStatus()

    # =====================================================================
    def showStatus(self):
        """The status box: each thing being done with how far along it is (e.g. "Loading Type A on-off R²…  45%"), or, when that is not
        known, the seconds it has taken ("Placing ROIs in bold…  3 s"), then any note."""
        import time
        now = time.monotonic()
        # how far along each is: its percent when known (the bar shows it too), else the seconds it has taken
        parts = [f"{what}…  " + (f"{int(now - started)} s" if fraction is None else f"{int(round(fraction * 100))}%") for what, started, fraction in self.activities.values()]
        text = "   ·   ".join(parts + ([self.statusNote] if self.statusNote else []))
        self.statusBox.setText(text)
        # the bar: as far as the furthest behind of those whose progress is known
        fractions = [fraction for _, _, fraction in self.activities.values() if fraction is not None]
        self.statusBox.setFraction(min(fractions) if fractions else None)
        self.statusBox.setToolTip(text or "What the viewer is doing: reading an overlay, computing a map, placing the ROIs")

    # =====================================================================
    def requestOverlay(self, index):
        """A product's map (productOverlays[index]) if read; otherwise read it on a thread (receiveOverlay keeps it) and return None."""
        if index in self._overlayVolumes: return self._overlayVolumes[index]
        if index not in self._overlayLoading and index not in self._overlayProblems:
            self._overlayLoading.add(index)
            overlay = self.productOverlays[index]
            self.setActivity(("overlay", index), f"Loading {overlay['name']}")
            Thread(target=self.loadOverlayJob, args=(index, overlay, self.progressReporter(("overlay", index))), name="pglVolumeOverlay", daemon=True).start()
        return None

    # =====================================================================
    def loadOverlayJob(self, index, overlay, progress=None):
        """Thread: read a product's map (its load(progress), or the data given), and the range it is colored over (its own, else its
        values' 0.5th to 99.5th percentiles) and the range of its values (for the cutoff); progress is told how far the reading is."""
        try:
            read = overlay["load"](progress=progress) if overlay.get("load") is not None else {key: overlay[key] for key in ("data", "frameNames", "spaces")}
            data = np.asarray(read["data"], dtype=np.float32)
            finite = data[np.isfinite(data)]
            if not finite.size: raise ValueError("it has no finite values")
            dataRange = (float(finite.min()), float(finite.max()))
            if overlay.get("range") is not None: window = tuple(float(value) for value in overlay["range"])
            else:
                sample = finite[::max(1, finite.size // 2_000_000)]
                window = tuple(float(value) for value in np.percentile(sample, [0.5, 99.5]))
                if window[1] <= window[0]: window = dataRange if dataRange[1] > dataRange[0] else (dataRange[0], dataRange[0] + 1)
            result, problem = {"data": data, "frameNames": read.get("frameNames"), "spaces": {key: np.asarray(value, dtype=float) for key, value in read["spaces"].items()},
                               "window": window, "dataRange": dataRange}, None
        except Exception as error:
            result, problem = None, pglMessages.formatError(error)
        try:
            self.overlayLoaded.emit(index, result, problem)
        except RuntimeError:
            pass  # The viewer closed while the map was being read.

    # =====================================================================
    def receiveOverlay(self, index, result, problem):
        """A product's map is read: keep it, and draw it if it is the overlay chosen."""
        self._overlayLoading.discard(index)
        overlay = self.productOverlays[index]
        self.setActivity(("overlay", index))
        if problem is not None:
            self._overlayProblems[index] = problem
            pglMessages.warning(f"The overlay {overlay['name']} ({overlay['source']}) could not be read: {problem}", level=1)
            self.setStatusNote(f"Could not load {overlay['name']}: {problem}")
        else:
            volume = _pglViewerVolume.fromArray(result.pop("data"), name=overlay["name"])
            self._overlayVolumes[index] = {**result, "volume": volume}
        if self.overlayChoice == ("product", index):
            self.syncOverlayChoices()
            self.updateInfo()
            self.render()
            self.scheduleROIPanel()

    ################################################################
    # The version of a scan's data shown (the Data dropdown)
    ################################################################
    # =====================================================================
    def syncDataChoices(self):
        """The Data dropdown and Removed volumes button for the shown scan: its stages (pglMRI.getDataStages), the one shown chosen;
        those it cannot switch to (released, or in a viewer with no way to read them) grayed out, and both while one is being read."""
        vol, loading = self.vol, self.scanIndex in self._stageLoading
        with QSignalBlocker(self.dataSelector):
            self.dataSelector.clear()
            for stage in vol.stages:
                self.dataSelector.addItem(stage["label"] + ("" if stage["available"] else "  (released)"), stage["stageID"])
                index = self.dataSelector.count() - 1
                if stage["stageID"] == vol.stageID: why = ""
                elif not stage["available"]: why = "Its data was released (session.mri.keepImageStage), so it can no longer be read"
                elif vol.loadStage is None: why = ("This viewer runs in a process of its own, so it cannot read another version.\n"
                                                   f"Open it with session.mri.display(stageID='{stage['stageID']}'), or from a running Qt application (%gui qt)")
                else: why = f"{'The current version: getDataMatrix() gives it by default' if stage['current'] else 'An earlier version'}\nstageID {stage['stageID']}"
                self.dataSelector.model().item(index).setEnabled(stage["stageID"] == vol.stageID or (stage["available"] and vol.loadStage is not None))
                self.dataSelector.setItemData(index, why, Qt.ToolTipRole)
            self.dataSelector.setCurrentIndex(max(0, self.dataSelector.findData(vol.stageID)))
        self.dataSelector.setVisible(len(vol.stages) > 1)
        self.dataSelector.setEnabled(not loading)
        with QSignalBlocker(self.discardedButton): self.discardedButton.setChecked(vol.includeDiscarded)
        self.discardedButton.setVisible(bool(vol.discarded))
        self.discardedButton.setEnabled(vol.loadStage is not None and not loading)

    # =====================================================================
    def requestStage(self, index, stageID, includeDiscarded):
        """Show another version of a scan's data (a stage, and whether removed volumes are shown): read it on a thread (its loader,
        pglMRI._viewerItem, downloading it into the cache the first time), then show it (receiveStage)."""
        volume = self.volumes[index]
        if stageID is None or volume.loadStage is None or index in self._stageLoading: return
        if stageID == volume.stageID and bool(includeDiscarded) == volume.includeDiscarded: return
        self._stageLoading.add(index)
        label = next((stage["label"] for stage in volume.stages if stage["stageID"] == stageID), stageID)
        self.setActivity(("stage", index), f"Loading {label}")
        self.syncDataChoices()
        Thread(target=self.loadStageJob, args=(index, volume, stageID, bool(includeDiscarded), self.progressReporter(("stage", index))), name="pglVolumeStage", daemon=True).start()

    # =====================================================================
    def loadStageJob(self, index, volume, stageID, includeDiscarded, progress=None):
        """Thread: a scan's volume showing another version of its data (its item from volume.loadStage)."""
        try:
            result, problem = _pglViewerVolume.fromItem(volume.loadStage(stageID, includeDiscarded, progress=progress)), None
        except Exception as error:
            result, problem = None, pglMessages.formatError(error)
        try:
            self.stageLoaded.emit(index, result, problem)
        except RuntimeError:
            pass  # The viewer closed while it was being read.

    # =====================================================================
    def receiveStage(self, index, volume, problem):
        """Another version of a scan's data is read: show it in place of the old, keeping the viewer's header edits and the acquisition
        volume shown; its contrast is set from its own data (its values may be on another scale)."""
        self._stageLoading.discard(index)
        self.setActivity(("stage", index))
        if problem is not None:
            pglMessages.warning(f"Could not show that version of {self.volumes[index].name}: {problem}", level=1)
            self.setStatusNote(f"Could not load it: {problem}")
            if index == self.scanIndex: self.syncDataChoices()
            return
        old = self.volumes[index]
        volume.name, volume.useTransform = old.name, old.useTransform
        volume.qform, volume.sform, volume.qformCode, volume.sformCode, volume.original = old.qform, old.sform, old.qformCode, old.sformCode, old.original
        self.volumes[index] = volume
        self._computedRanges = {key: value for key, value in self._computedRanges.items() if key[0] != index}
        if index == self.scanIndex:
            self.frame = volume.frameOfVolume(old.volumeNumber(self.frameIndex(old)))
            self._frameSeries = {}
            if self.seriesShown is not None and self.seriesShown[0] == index: self.seriesShown = None
            if isinstance(self.overlayChoice, str): self.requestStatistics(index)
            self.refreshHeader()
            self.syncDataChoices()
            self.syncOverlayChoices()
            self.updateControls()
            self.render()
            self.updateTimeSeries()
            self.scheduleROIPanel()
        else: self.render()

    # =====================================================================
    def windowEdited(self, value):
        lo, hi = self.windowLow.value(), self.windowHigh.value()
        if hi <= lo: return
        self.vol.window = (lo, hi)
        self.render()

    # =====================================================================
    def autoWindow(self):
        self.vol.window = self.vol.autoWindow()
        self.updateControls()
        self.render()

    # =====================================================================
    def gammaChanged(self, value):
        self.gamma = float(value)
        self.render()

    # =====================================================================
    def displayOptionsChanged(self, *args):
        self.crosshair = self.crosshairButton.isChecked()
        self.updateInfo()
        self.render()
        self.render()

    # =====================================================================
    def viewAngleChanged(self, value):
        self.view3D.setView(self.rotateSpin.value(), self.tiltSpin.value())

    # =====================================================================
    def view3DRotated(self, azimuth, elevation):
        with QSignalBlocker(self.rotateSpin), QSignalBlocker(self.tiltSpin):
            self.rotateSpin.setValue(int(round(azimuth)) % 360 if abs(azimuth) >= 360 else int(round(azimuth)))
            self.tiltSpin.setValue(int(round(elevation)))

    # ++++++++++++++++++++++++++++++ mouse ++++++++++++++++++++++++++++++++++
    # =====================================================================
    def picked(self, view, col, row):
        """A click or drag in a view: move the cursor there (the other views follow)."""
        geometry = self.vol.sliceGeometry(view)
        self.setActiveView(view)
        self.setCursor(_pglViewerVolume.pixelToVoxel(geometry, col, row, self.cursor))
        self.followCursorROI()

    # =====================================================================
    def hovered(self, view, pixel):
        """The pointer over a view: with crosshairs off, show the voxel under it (as mlrVol), or the cursor again when it leaves."""
        if pixel is None: self.hoverVoxel = None
        else: self.hoverVoxel = _pglViewerVolume.pixelToVoxel(self.vol.sliceGeometry(view), pixel[0], pixel[1], self.cursor)
        self.updateInfo()

    # =====================================================================
    def stepped(self, view, steps, *, wrap=False, activate=True):
        """Scroll (or arrow keys) in a view: step its slice, toward R, A or S for positive steps; wrap: past the last slice, on from the
        first (else it stops there); activate: make it the active view (not for an arrow key's shift, which only moves the cursor)."""
        sliceWorld = VIEW_AXES[view][0]
        voxelAxis, direction, _ = self.vol.orientation()
        voxel = list(self.cursor)
        axis = voxelAxis[sliceWorld]
        voxel[axis] += steps * direction[sliceWorld]
        if wrap: voxel[axis] %= self.vol.shape3[axis]
        if activate: self.setActiveView(view)
        self.setCursor(voxel)

    # =====================================================================
    def setActiveView(self, view):
        self.activeView = view
        for name, widget in self.sliceViews.items():
            if widget.active != (name == view):
                widget.active = name == view
                widget.update()

    # =====================================================================
    def windowDragged(self, dx, dy):
        """Right drag: horizontal changes the contrast width, vertical the level (dragging up brightens)."""
        lo, hi = self.vol.displayWindow()
        autoLo, autoHi = self.vol.autoWindow() if not hasattr(self, "_dragScale") else self._dragScale
        self._dragScale = (autoLo, autoHi)
        scale = max(autoHi - autoLo, 1e-6)
        width, level = max(hi - lo + dx * scale * 2, scale * 1e-3), (hi + lo) / 2 + dy * scale * 2
        self.vol.window = (level - width / 2, level + width / 2)
        self.updateControls()
        self.render()

    # =====================================================================
    def viewActivated(self, view):
        """Show a view alone, or go back to the views shown before."""
        self.setMode(self.previousMultiMode if self.mode == view else view)

    # ++++++++++++++++++++++++++++ time series ++++++++++++++++++++++++++++++
    # =====================================================================
    def viewDoubleClicked(self, view, pixel):
        """Double click a point: show its voxel's time series in the panel at the top. A scan of one frame, or a double click beside the image, shows the view alone (or goes back)."""
        if pixel is None or self.vol.nFrames <= 1:
            self.viewActivated(view)
            return
        self.picked(view, *pixel)
        self.seriesSplitter.showPane(minimumSize=180)
        self.updateTimeSeries()

    # =====================================================================
    def seriesOpen(self):
        return self.seriesSplitter.sizes()[self.seriesSplitter.paneIndex] > 0

    # =====================================================================
    def updateTimeSeries(self, *args):
        """With the panel open, show the cursor voxel's time series, marking the frame shown.

        The series is read on a thread (a compressed file is read from its
        start), one read at a time: a read finishing after the cursor moved on
        is followed by a read where it is now.
        """
        if not self.seriesOpen(): return
        vol = self.vol
        key = (self.scanIndex, tuple(self.cursor))
        if key == self.seriesShown:
            self.timeSeries.setFrame(self.frameIndex())
            return
        self.seriesShown = self.seriesWanted = key
        if vol.nFrames <= 1:
            self.timeSeries.showMessage(f"{vol.name} has one frame, so its voxels have no time series.")
            return
        if not self.seriesReading: self.startSeriesRead(key)

    # =====================================================================
    def startSeriesRead(self, key):
        self.seriesReading = True
        Thread(target=self.readSeriesJob, args=(key, self.volumes[key[0]]), name="pglVoxelSeries", daemon=True).start()
        # a slow read (e.g. a compressed file) says so after a moment
        QTimer.singleShot(400, lambda: self.seriesReading and self.seriesWanted == key and self.timeSeries.title.setText(f"Reading the time series of voxel [{', '.join(str(value) for value in key[1])}]…"))

    # =====================================================================
    def readSeriesJob(self, key, volume):
        """Thread: the voxel's value in every frame."""
        try:
            values, problem = volume.voxelSeries(key[1]), None
        except Exception as error:
            values, problem = None, pglMessages.formatError(error)
        try:
            self.seriesRead.emit(key, values, problem)
        except RuntimeError:
            pass  # The viewer closed while the series was being read.

    # =====================================================================
    def receiveSeries(self, key, values, problem):
        """A series read by readSeriesJob: show it, or read the one wanted now if the cursor moved on."""
        self.seriesReading = False
        if key != self.seriesWanted:
            if self.seriesWanted is not None and self.seriesOpen() and self.volumes[self.seriesWanted[0]].nFrames > 1: self.startSeriesRead(self.seriesWanted)
            return
        voxelText = ", ".join(str(value) for value in key[1])
        if problem is not None:
            self.timeSeries.showMessage(f"Could not read the time series of voxel [{voxelText}]: {problem}")
            return
        volume = self.volumes[key[0]]
        statistics = volume._statistics
        self.timeSeries.showSeries(values, trSeconds=volume.trSeconds, title=self.seriesTitle(volume, key[1], values), frame=self.frameIndex(volume),
                                   fullRange=statistics["fullRange"] if statistics else None)
        if self.timeSeries.wantsFullRange(): self.requestStatistics(key[0])

    # =====================================================================
    def showFullRange(self):
        """The time series wants its scan's full range: give it, or read it (receiveStatistics gives it when read)."""
        if self.seriesShown is None: return
        statistics = self.requestStatistics(self.seriesShown[0])
        if statistics is not None: self.timeSeries.setFullRange(statistics["fullRange"])

    # =====================================================================
    def requestStatistics(self, index):
        """A scan's statistics (each voxel's mean and sd, the volume's range) if known; otherwise read them on a thread (receiveStatistics uses them) and return None."""
        volume = self.volumes[index]
        if volume._statistics is not None: return volume._statistics
        if index not in self.statisticsReading:
            self.statisticsReading.add(index)
            computing = _pglViewerVolume.COMPUTED_MAPS[self.overlayChoice] if isinstance(self.overlayChoice, str) and index == self.scanIndex else "statistics"
            self.setActivity(("statistics", index), f"Computing {computing}" + ("" if len(self.volumes) == 1 else f" of {volume.name}"))
            Thread(target=self.readStatisticsJob, args=(index, volume, self.progressReporter(("statistics", index))), name="pglVolumeStatistics", daemon=True).start()
        return None

    # =====================================================================
    def readStatisticsJob(self, index, volume, progress=None):
        """Thread: read the scan's statistics (kept by the volume), progress told how far along it is."""
        try:
            volume.statistics(progress=progress)
            problem = None
        except Exception as error:
            problem = pglMessages.formatError(error)
        try:
            self.statisticsRead.emit(index, problem)
        except RuntimeError:
            pass  # The viewer closed while the scan was being read.

    # =====================================================================
    def receiveStatistics(self, index, problem):
        """A scan's statistics are read: give its time series the full range, and draw its computed overlay."""
        self.statisticsReading.discard(index)
        volume = self.volumes[index]
        self.setActivity(("statistics", index))
        if problem is not None:
            pglMessages.warning(f"Could not compute the statistics of {volume.name} (for the time series' full range and the overlay): {problem}", level=1)
            self.setStatusNote(f"Could not compute the statistics of {volume.name}: {problem}")
            return
        if self.seriesShown is not None and self.seriesShown[0] == index: self.timeSeries.setFullRange(volume._statistics["fullRange"])
        if index == self.scanIndex: self.syncCutoffBox()
        if index == self.scanIndex and (isinstance(self.overlayChoice, str) or any(isinstance(choice, str) for choice, _ in self.activeCutoffs())):
            self.updateInfo()
            self.render()
            self.scheduleROIPanel()

    # =====================================================================
    def seriesTitle(self, volume, voxel, values):
        """The panel's title: the scan, the voxel and its coordinates (in the space chosen), the frames, and the series' mean, sd and tSNR."""
        space = self.coordinateSpace(volume)
        mean, sd = float(np.nanmean(values)), float(np.nanstd(values))
        frames = f"{len(values)} frames" + (f", TR {volume.trSeconds:g} s" if volume.trSeconds else "")
        statistics = f"mean {mean:.5g}, sd {sd:.4g}" + (f", tSNR {mean / sd:.1f}" if sd > 0 else "")
        parts = (volume.name, f"voxel [{', '.join(str(value) for value in voxel)}]",
                 f"{space['name']} (" + ", ".join(f"{coordinate:.1f}" for coordinate in self.voxelToCoordinates(voxel, volume)) + ") mm", frames, statistics)
        return "   ·   ".join(parts)

    # =====================================================================
    def tileClicked(self, index, col, row):
        """A click on a montage tile: choose that slice, frame or scan, and the point in it."""
        geometry = self.vol.sliceGeometry(self.montageOrientation)
        if self.mode == "slices":
            voxel = _pglViewerVolume.pixelToVoxel(geometry, col, row, self.cursor)
            voxel[geometry["kS"]] = self.montageSlices()[index]
            self.setCursor(voxel)
        elif self.mode == "frames":
            self.frame = self.montageFrames()[index]
            self.setCursor(_pglViewerVolume.pixelToVoxel(geometry, col, row, self.cursor))
        else:
            self.setScan(index)
        self.followCursorROI()

    # =====================================================================
    def tileActivated(self, index):
        """Double click a montage tile: show its plane alone there."""
        self.activeView = self.montageOrientation
        self.setMode(self.montageOrientation)

    # ++++++++++++++++++++++++++++ coordinates ++++++++++++++++++++++++++++++
    # =====================================================================
    def coordinateSpace(self, volume=None):
        """The space coordinates are shown in for a scan (the one shown, or volume): the one chosen (coordinateChoice) when the scan has
        it, else its first (the magnet through its qform), as _pglViewerVolume.coordinateSpaces gives it."""
        spaces = (volume or self.vol).coordinateSpaces()
        return next((space for space in spaces if space["key"] == self.coordinateChoice), spaces[0])

    # =====================================================================
    def voxelToCoordinates(self, voxel, volume=None):
        """A voxel's coordinates (mm) in the space chosen (coordinateSpace)."""
        return (self.coordinateSpace(volume)["matrix"] @ np.array(list(voxel[:3]) + [1.0]))[:3]

    # =====================================================================
    def worldToCoordinates(self, world):
        """A point of the world the scans are linked in (the shown scan's displayed transform; self.world) in the space chosen, exactly."""
        vol = self.vol
        return (self.coordinateSpace()["matrix"] @ np.linalg.inv(vol.transform()[0]) @ np.array(list(world[:3]) + [1.0]))[:3]

    # =====================================================================
    def syncCoordinateChoices(self):
        """The coordinates' menu: the spaces the scan shown has, with the one shown chosen (the one chosen, if the scan has it)."""
        spaces = self.vol.coordinateSpaces()
        shown = self.coordinateSpace()["key"]
        with QSignalBlocker(self.coordinateSelector):
            if [self.coordinateSelector.itemData(i) for i in range(self.coordinateSelector.count())] != [space["key"] for space in spaces] or \
               [self.coordinateSelector.itemText(i) for i in range(self.coordinateSelector.count())] != [space["label"] for space in spaces]:
                self.coordinateSelector.clear()
                for space in spaces: self.coordinateSelector.addItem(space["label"], space["key"])
            self.coordinateSelector.setCurrentIndex(self.coordinateSelector.findData(shown))

    # =====================================================================
    def coordinateChosen(self, index):
        """Another space chosen for the coordinates: show them (and those in the line below and the time series' title) in it."""
        key = self.coordinateSelector.itemData(index)
        if key is None: return
        self.coordinateChoice = key
        self.updateControls()
        self.refreshSeriesTitle()

    # =====================================================================
    def refreshSeriesTitle(self):
        """The time series' title again (its coordinates in the space chosen now), for the series shown."""
        values = getattr(self.timeSeries, "values", None)
        if self.seriesShown is None or self.seriesReading or values is None or not self.seriesOpen(): return
        self.timeSeries.title.setText(self.seriesTitle(self.volumes[self.seriesShown[0]], self.seriesShown[1], values))

    # ++++++++++++++++++++++++++++++ controls +++++++++++++++++++++++++++++++
    # =====================================================================
    def updateControls(self):
        """Bring the sliders, boxes and labels up to date with the state and the mode."""
        vol = self.vol
        voxelAxis, direction, _ = vol.orientation()
        single = self.mode if self.mode in self.SINGLE_VIEWS else self.montageOrientation if self.mode in self.MONTAGES else None
        sliceWorld = VIEW_AXES[single][0] if single else None
        order = [sliceWorld] + [w for w in range(3) if w != sliceWorld] if single else [0, 1, 2]
        layout = self.positionLayout
        for position, worldAxis in enumerate(order):
            row = self.positionRows[worldAxis]
            layout.removeWidget(row); layout.insertWidget(position, row)
            k = voxelAxis[worldAxis]
            # sliders run toward R, A or S whichever way the voxel index runs
            row.setState(self.cursor[k], vol.shape3[k], label=WORLD_AXES[worldAxis], ends=WORLD_LETTERS[worldAxis], inverted=direction[worldAxis] < 0,
                         of=f"of {vol.shape3[k]}  (axis {k})")
        self.syncCoordinateChoices()
        space = self.coordinateSpace()
        with QSignalBlocker(self.worldSpins[0]), QSignalBlocker(self.worldSpins[1]), QSignalBlocker(self.worldSpins[2]):
            # (or 0.0: no "-0.0")
            for spin, value in zip(self.worldSpins, self.worldToCoordinates(self.world)): spin.setValue(round(float(value), 1) or 0.0)
        self.worldNote.setText(space["note"])
        self.frameRow.setVisible((vol.nFrames > 1 or self.mode == "frames") and self.mode != "surface")
        # with removed volumes left out, the frame's acquisition volume number, and its time from the acquisition's start
        number = vol.volumeNumber(self.frameIndex())
        volumeNote = f"  ·  volume {number}" if vol.volumeIndices is not None else ""
        timing = f"  ·  {number * vol.trSeconds:.1f} s" if vol.trSeconds else ""
        self.frameRow.setState(self.frameIndex(), vol.nFrames, of=f"of {vol.nFrames}{volumeNote}{timing}")
        self.scanRow.setVisible(len(self.volumes) > 1 and self.mode != "surface")
        self.scanRow.setState(self.scanIndex, len(self.volumes), of=vol.name)
        # the surfaces' rows: the outlines' with slice views and with the 3D view, which draws them on its planes (with OpenGL); the solid
        # surfaces' with the 3D view (greyed out where they cannot be drawn)
        # the surface view shows only its own controls (with the overlay cutoffs, and the frame and scan, which choose the overlay's values)
        surfaceMode = self.mode == "surface"
        for widget in self.positionRows + [self.worldRow]: widget.setVisible(not surfaceMode)
        self.surfaceViewControls.setVisible(surfaceMode)
        self.placeCutoffBox(surfaceMode)
        # the Slices row: with slice views, its outlines (with surfaces) and the ROIs and overlay on the slices and their outlines; in the
        # 3D view alone, its outlines, which the 3D view draws on its planes (with OpenGL), and their ROIs and overlay; with a montage,
        # only the ROIs and overlay on its tiles (they have no outlines)
        outlines3D = self.mode == "3d" and bool(self.surfaces) and self.view3D.drawsSurfaces
        self.outlineRow.setVisible(self.mode in self.SINGLE_VIEWS + ("three", "multi") + self.MONTAGES or outlines3D)
        self.outlineRow.label.setText("3D slices overlay" if self.mode == "3d" else "Slices")
        self.updateSliceChecks()
        self.surfaceRow.setVisible(bool(self.surfaces) and self.mode in ("multi", "3d"))
        aligned = self.canonical2scan() is not None
        unaligned = "" if aligned else "This scan is not aligned to the canonical anatomy the surfaces are in"
        self.outlineRow.setToolTip(unaligned)
        self.surfaceRow.setEnabled(aligned and self.view3D.drawsSurfaces)
        self.surfaceRow.setToolTip(unaligned or ("" if self.view3D.drawsSurfaces else "The 3D view needs OpenGL to show surfaces"))
        self.row3D.setVisible(self.mode in ("multi", "3d"))
        self.montageRow.setVisible(self.mode in ("slices", "frames"))
        lo, hi = vol.displayWindow()
        with QSignalBlocker(self.windowLow), QSignalBlocker(self.windowHigh):
            self.windowLow.setValue(lo); self.windowHigh.setValue(hi)
        self.updateInfo()

    # =====================================================================
    def updateInfo(self):
        """The line under the controls: the cursor's voxel, its coordinates (in the space chosen) and value (with crosshairs off, those under the pointer).

        Each number has a fixed width (the line is monospaced), so the line stays in place as they change.
        """
        vol = self.vol
        pointer = self.hoverVoxel is not None and not self.crosshair
        voxel = self.hoverVoxel if pointer else self.cursor
        world = vol.voxelToWorld(voxel)
        space = self.coordinateSpace()
        value = float(vol.frame(self.frameIndex())[tuple(voxel)])
        voxelText = ", ".join(f"{voxel[k]:>{len(str(vol.shape3[k] - 1))}d}" for k in range(3))
        coordinateText = ", ".join(f"{coordinate:6.1f}" for coordinate in self.voxelToCoordinates(voxel))
        valueText = f"{value:>8.0f}" if value.is_integer() and abs(value) < 1e7 else f"{value:>8.4g}"
        frameText = f"   frame {self.frameIndex():>{len(str(max(vol.nFrames - 1, 0)))}d}" if vol.nFrames > 1 else ""
        text = f"{'Pointer' if pointer else 'Cursor ':7s}  voxel [{voxelText}]   {space['name']} ({coordinateText}) mm   value {valueText}{frameText}"
        if isinstance(self.overlayChoice, int):
            # another scan: its value at its voxel nearest this point in the head
            other = self.volumes[self.overlayChoice]
            otherVoxel = other.worldToVoxel(world, clip=False)
            if self.overlayChoice == self.scanIndex: text += "   overlay is the scan shown"
            elif otherVoxel is None: text += f"   {other.name} outside it"
            else: text += f"   {other.name} {float(other.frame(self.frameIndex(other))[tuple(otherVoxel)]):>8.4g}"
        elif isinstance(self.overlayChoice, tuple):
            # a product's map: its value at its voxel nearest this one
            name, other = self.productOverlays[self.overlayChoice[1]]["name"], self.overlayOther()
            if other is None: text += f"   {name}: {self.overlayProblem()}"
            else:
                volume, mapping, _ = other
                point = np.rint(mapping[:3, :3] @ np.asarray(voxel, dtype=float) + mapping[:3, 3]).astype(int)
                inside = bool(np.all((point >= 0) & (point < np.asarray(volume.shape3))))
                overlayValue = float(volume.frame(self.frameIndex(volume))[tuple(point)]) if inside else np.nan
                text += f"   {name} {overlayValue:>7.4g}" if np.isfinite(overlayValue) else f"   {name} {'—':>7s}"
        elif self.overlayChoice is not None:
            label = _pglViewerVolume.COMPUTED_MAPS[self.overlayChoice]
            computed = self.computedMap()
            if computed is not None:
                overlayValue = float(computed[0][tuple(voxel)])
                text += f"   {label} {overlayValue:>7.4g}" if np.isfinite(overlayValue) else f"   {label} {'—':>7s}"
            elif vol.nFrames <= 1: text += f"   {label} needs a scan of several frames"
            else: text += f"   {label} computing…"
        text += self.roiText(voxel)
        if self.message: text += f"   ·   {self.message}"
        self.infoLine.setText(text)

    # ++++++++++++++++++++++++++++++ drawing ++++++++++++++++++++++++++++++++
    # =====================================================================
    def colorbarPlacement(self):
        """Where the overlay's colorbar is drawn over the views (_pglColorbarArea): (a QRect in their area, whether it is horizontal).
        In Three views, across beneath the sagittal image (under its bottom letter), as wide as it, leaving the axial view clear; in
        the other modes, up the views' right edge."""
        area = self.colorbarArea
        if self.mode == "three":
            view = self.sliceViews["sagittal"]
            image = view.imageRect()
            if not image.isEmpty() and view.isVisible():
                corner = view.mapTo(area, QPoint(0, 0))
                height = _pglColorbar.HEIGHT
                # below the image's bottom letter, or as low as the view allows
                top = min(corner.y() + int(image.bottom()) + view.MARGIN, corner.y() + view.height() - height)
                return QRect(corner.x() + int(image.left()), top, max(int(image.width()), 160), height), True
        return QRect(area.width() - _pglColorbar.WIDTH, 0, _pglColorbar.WIDTH, area.height()), False

    # =====================================================================
    def render(self):
        """Draw the views the mode shows, and the overlay's colorbar."""
        self.syncSurfaceColoring()
        shown = self.overlayRange()
        if shown is not None: self.colorbar.setContent(self.overlayColormap, *shown, cutoff=self.overlayCutoff())
        self.colorbar.setVisible(shown is not None)
        self.colorbarArea.place()
        if self.mode in self.SINGLE_VIEWS: self.renderSlice(self.mode)
        elif self.mode in ("three", "multi"):
            for view in VIEW_NAMES: self.renderSlice(view)
        if self.mode in ("multi", "3d"): self.render3D()
        if self.mode in self.MONTAGES: self.renderMontage()
        if self.mode == "surface": self.renderSurfaceView()

    # =====================================================================
    def renderSlice(self, view):
        vol = self.vol
        geometry = vol.sliceGeometry(view)
        plane = _pglViewerVolume.cutSlice(vol.frame(self.frameIndex()), geometry, self.cursor[geometry["kS"]])
        image = self.overlaid(_toImage(plane, vol.displayWindow(), self.colormap, self.gamma), geometry)
        widget = self.sliceViews[view]
        widget.showCrosshair = self.crosshair
        widget.setContent(image, geometry["pixelSize"], _pglViewerVolume.voxelToPixel(geometry, self.cursor), geometry["letters"],
                          view.capitalize(), f"slice {self.cursor[geometry['kS']]} of {geometry['nS']}", self.surfaceOutlines(geometry))

    # =====================================================================
    def render3D(self):
        """The three planes through the cursor, placed in a box the size of the scan (mm), with R, A and S increasing."""
        vol = self.vol
        voxelAxis, direction, _ = vol.orientation()
        extent = [vol.shape3[voxelAxis[w]] * vol.zooms[voxelAxis[w]] for w in range(3)]

        # position (mm) of the cursor's voxel center along each world axis
        def place(worldAxis):
            k = voxelAxis[worldAxis]
            index = self.cursor[k] if direction[worldAxis] > 0 else vol.shape3[k] - 1 - self.cursor[k]
            return (index + 0.5) * vol.zooms[k]
        cx, cy, cz = (place(w) for w in range(3))
        ex, ey, ez = extent
        corners = {
            "sagittal": ((cx, 0, ez), (cx, ey, ez), (cx, ey, 0), (cx, 0, 0)),
            "coronal": ((0, cy, ez), (ex, cy, ez), (ex, cy, 0), (0, cy, 0)),
            "axial": ((0, ey, cz), (ex, ey, cz), (ex, 0, cz), (0, 0, cz)),
        }
        planes = {}
        frame = vol.frame(self.frameIndex())
        for view in VIEW_NAMES:
            if view not in self.shownPlanes: continue
            # the plane as the 2D views show it (the box itself shows which way is right)
            geometry = vol.sliceGeometry(view)
            plane = _pglViewerVolume.cutSlice(frame, geometry, self.cursor[geometry["kS"]])
            col, row = _pglViewerVolume.voxelToPixel(geometry, self.cursor)
            image = self.overlaid(_toImage(plane, vol.displayWindow(), self.colormap, self.gamma), geometry, coloring=self.planes3D)
            planes[view] = (image, corners[view], (col + 0.5, row + 0.5))
        self.view3D.showCrosshair = self.crosshair
        if self.view3D.drawsSurfaces:
            canonical2box = self.canonical2box()
            shown = self.surfaceKeys3D() if canonical2box is not None else {}
            self.view3D.showSurfaces(list(shown), canonical2box, alpha=self.surfaces3D["alpha"], colors=shown)
            self.view3D.setOutlines(self.planeOutlines(planes), alpha=self.outlines2D["alpha"])
        self.view3D.setContent(planes, extent, (cx, cy, cz), "3D", alpha=self.planesAlpha)

    # =====================================================================
    def montageSlices(self):
        geometry = self.vol.sliceGeometry(self.montageOrientation)
        return list(range(0, geometry["nS"], self.stepSpin.value()))

    # =====================================================================
    def montageFrames(self):
        step = max(self.stepSpin.value(), math.ceil(self.vol.nFrames / self.MAX_TILES))
        return list(range(0, self.vol.nFrames, step))

    # =====================================================================
    def renderMontage(self):
        """All slices of the chosen plane, the cursor's slice in every frame, or the cursor's slice in every scan."""
        vol = self.vol
        view = self.montageOrientation
        geometry = vol.sliceGeometry(view)
        window = vol.displayWindow()
        cursorPixel = _pglViewerVolume.voxelToPixel(geometry, self.cursor)
        self.montage.showCrosshair = self.crosshair
        if self.mode == "slices":
            frame = vol.frame(self.frameIndex())
            slices = self.montageSlices()
            tiles = [self.overlaid(_toImage(_pglViewerVolume.cutSlice(frame, geometry, index), window, self.colormap, self.gamma), geometry, index) for index in slices]
            current = slices.index(self.cursor[geometry["kS"]]) if self.cursor[geometry["kS"]] in slices else None
            self.montageNote.setText(f"{len(slices)} of {geometry['nS']} {view} slices")
            self.montage.setTiles(tiles, [str(index) for index in slices], geometry["pixelSize"], current, cursorPixel,
                                  f"{vol.name}: all {view} slices, frame {self.frameIndex()}")
        elif self.mode == "frames":
            key = (self.scanIndex, geometry["kS"], self.cursor[geometry["kS"]])
            series = self._frameSeries.get(key)
            if series is None:
                self._frameSeries = {key: vol.frameSeries(geometry["kS"], self.cursor[geometry["kS"]])}
                series = self._frameSeries[key]
            frames = self.montageFrames()
            # the overlay is the same for every frame (a computed map, or the other scan's frame shown)
            overlay = self.overlayPlane(geometry) if self.sliceShown["overlay"] else None
            roiOverlay = self.roiPlane(geometry) if self.sliceShown["rois"] else None
            tiles = []
            for index in frames:
                plane = series[index]
                if geometry["kH"] < geometry["kV"]: plane = plane.T
                if geometry["flipH"]: plane = plane[:, ::-1]
                if geometry["flipV"]: plane = plane[::-1, :]
                tiles.append(_withOverlay(_withOverlay(_toImage(plane, window, self.colormap, self.gamma), roiOverlay), overlay))
            current = frames.index(self.frameIndex()) if self.frameIndex() in frames else None
            self.montageNote.setText(f"{len(frames)} of {vol.nFrames} frames")
            self.montage.setTiles(tiles, [str(index) for index in frames], geometry["pixelSize"], current, cursorPixel,
                                  f"{vol.name}: {view} slice {self.cursor[geometry['kS']]} in every frame")
        else:
            tiles, labels, sizes = [], [], []
            for index, other in enumerate(self.volumes):
                otherGeometry = other.sliceGeometry(view)
                voxel = self.cursor if index == self.scanIndex else other.worldToVoxel(self.world)
                plane = _pglViewerVolume.cutSlice(other.frame(self.frameIndex(other)), otherGeometry, voxel[otherGeometry["kS"]])
                tiles.append(_toImage(plane, other.displayWindow(), self.colormap, self.gamma))
                labels.append(other.name)
                sizes.append(otherGeometry["pixelSize"])
            self.montage.setTiles(tiles, labels, sizes, self.scanIndex, cursorPixel, f"{view.capitalize()} slice through the cursor in every scan")

    # =====================================================================
    def computedMap(self, choice=False):
        """A computed overlay (choice, e.g. "tsnr"; the one drawn by default) of the shown scan, (values, (low, high)), or None (not a
        computed map, a scan of one frame, or still being computed)."""
        choice = self.overlayChoice if choice is False else choice
        if not isinstance(choice, str) or self.vol.nFrames <= 1: return None
        return self.vol.computedMap(choice)

    # =====================================================================
    def overlayRange(self):
        """The overlay's colored range (low, high) and its colorbar label, or None (no overlay, the shown scan itself, or a map still being computed)."""
        choice = self.overlayChoice
        if choice is None: return None
        if isinstance(choice, str):
            computed = self.computedMap()
            return None if computed is None else (computed[1], _pglViewerVolume.COMPUTED_LABELS[choice])
        if isinstance(choice, tuple):
            if self.overlayOther() is None:
                self.requestOverlay(choice[1])
                return None
            return self._overlayVolumes[choice[1]]["window"], self.productOverlays[choice[1]]["label"]
        if choice == self.scanIndex: return None
        other = self.volumes[choice]
        return other.displayWindow(), f"Image intensity of {other.name}"

    # =====================================================================
    def overlaySlice(self, choice, geometry, sliceIndex):
        """An overlay's values (choice) on a slice of the shown scan (float, NaN outside it), or None when they are not known."""
        if isinstance(choice, str):
            computed = self.computedMap(choice)
            return None if computed is None else _pglViewerVolume.cutSlice(computed[0], geometry, sliceIndex)
        source = self.overlaySource(choice)
        if source is None: return None
        other, mapping, order = source
        return self.resampledPlane(other, geometry, sliceIndex, mapping=mapping, order=order)

    # =====================================================================
    def withCutoffs(self, values, valuesOf):
        """values (of the overlay drawn) with NaN where a cutoff in the cutoffs' box cuts (activeCutoffs: where that overlay's value is
        below its cutoff, or not known); valuesOf(choice) gives an overlay's values at the same places (None when not known yet: its
        cutoff waits)."""
        for choice, cutoff in self.activeCutoffs():
            other = values if choice == self.overlayChoice else valuesOf(choice)
            if other is None: continue
            with np.errstate(invalid="ignore"): values = np.where(np.asarray(other) >= cutoff, values, np.nan)
        return values

    # =====================================================================
    def overlayPlane(self, geometry, sliceIndex=None, alpha=None):
        """The overlay's slice (the cursor's, or sliceIndex) as an image to draw over the scan's (alpha opaque, else overlayAlpha), or None."""
        shown = self.overlayRange()
        if shown is None: return None
        if sliceIndex is None: sliceIndex = self.cursor[geometry["kS"]]
        plane = self.overlaySlice(self.overlayChoice, geometry, sliceIndex)
        if plane is None: return None
        # the cutoffs: of the overlay drawn, and of those set in the cutoffs' box
        plane = self.withCutoffs(plane, lambda choice: self.overlaySlice(choice, geometry, sliceIndex))
        return _toOverlayImage(plane, shown[0], self.overlayColormap, self.overlayAlpha if alpha is None else alpha)

    # =====================================================================
    def overlaid(self, image, geometry, sliceIndex=None, coloring=None):
        """A slice's image with the overlay and the ROIs shown drawn over it, as coloring chooses (_pglColoringControls.state: whether
        each is drawn, and how opaque; the 3D view's planes' is planes3D): by default as the slice views draw them (sliceColoringState)."""
        if coloring is None: coloring = self.sliceColoringState()
        overlay = self.overlayPlane(geometry, sliceIndex, alpha=coloring["overlayAlpha"]) if coloring["overlay"] else None
        rois = self.roiPlane(geometry, sliceIndex, alpha=coloring["roiAlpha"]) if coloring["rois"] else None
        # the overlay above the ROIs
        return _withOverlay(_withOverlay(image, rois), overlay)

    # =====================================================================
    def sliceColoringState(self):
        """How the slice views draw the ROIs shown and the overlay, as _pglColoringControls.state: whether each (sliceShown), and how
        opaque (roiAlpha, overlayAlpha)."""
        return {**self.sliceShown, "roiAlpha": self.roiAlpha, "overlayAlpha": self.overlayAlpha}

    # =====================================================================
    def sliceColoringChanged(self):
        """The Slices row's ROIs or Overlay button, or an opacity, changed: draw the slices so (the opacities through their setters)."""
        state = self.sliceColoring.state()
        self.sliceShown = {"rois": state["rois"], "overlay": state["overlay"]}
        if state["roiAlpha"] != self.roiAlpha: self.setROIOpacity(state["roiAlpha"])
        if state["overlayAlpha"] != self.overlayAlpha: self.setOverlayAlpha(state["overlayAlpha"])
        self.render()

    # =====================================================================
    def outlineState(self):
        """How the outlines are drawn (on the slice views and the 3D view's planes): the Slices row's surfaces (outlines2D), colored by
        the ROIs and the overlay as the slices are (sliceColoringState), as _pglSurfaceRow.state gives it."""
        return {**self.outlines2D, **self.sliceColoringState()}

    # =====================================================================
    def syncSliceColoring(self):
        """Show how the slice views draw the ROIs and the overlay on the Slices row's buttons and sliders."""
        self.sliceColoring.setState(self.sliceColoringState())

    # =====================================================================
    def axesToggled(self, shown):
        """The Axes button: show or hide the 3D view's axes (its bounding box and R, A and S letters; not the crosshairs)."""
        self.view3D.showAxes = bool(shown)
        self.view3D.update()

    # =====================================================================
    def planesAlphaChanged(self, value):
        """The 3D row's α: how opaque the planes are drawn."""
        self.planesAlpha = value / 100
        self.render()

    # =====================================================================
    def planeColoringChanged(self):
        """The 3D row's ROIs and Overlay buttons or their opacities changed: draw the planes so."""
        self.planes3D = self.planeColoring.state()
        self.render()

    # ++++++++++++++++++++++++++++++ surfaces +++++++++++++++++++++++++++++++
    # =====================================================================
    def surfaceRowChanged(self):
        """A surfaces row changed (the slice views' outlines or the 3D view's surfaces): draw what they choose."""
        self.outlines2D, self.surfaces3D = self.outlineRow.state(), self.surfaceRow.state()
        self.updateSliceChecks()
        self.render()

    # =====================================================================
    def chosenSurfaces(self, state):
        """The surfaces a surfaces row chooses (state, as _pglSurfaceRow.state gives it): [(key, surface)], the white and pial
        surfaces keyed by their index in self.surfaces and each hemisphere's mid-cortical surface (midSurface) as "lh.mid" or "rh.mid";
        each surface {name, color (the row's: the mid-cortical one's between the white matter surface's and the pial surface's), mesh (pglMRISurface)}."""
        sides = {"none": (), "left": ("lh",), "right": ("rh",)}.get(state["hemisphere"], ("lh", "rh"))
        colors = {"white": state["whiteColor"], "pial": state["pialColor"]}
        chosen = [(index, {**surface, "color": colors[surface["surface"]]}) for index, surface in enumerate(self.surfaces)
                  if surface["name"].split(".")[0] in sides and surface.get("surface") in ("white", "pial") and state[surface["surface"]]]
        if state["mid"]:
            low, high, depth = QColor(colors["white"]), QColor(colors["pial"]), state["depth"]
            color = QColor.fromRgbF(*(a + depth * (b - a) for a, b in ((low.redF(), high.redF()), (low.greenF(), high.greenF()), (low.blueF(), high.blueF())))).name()
            chosen += [(f"{side}.mid", {**surface, "color": color}) for side, surface in ((side, self.midSurface(side, depth)) for side in sides) if surface is not None]
        return chosen

    # =====================================================================
    def midSurface(self, side, depth):
        """A hemisphere's mid-cortical surface at depth (0 the white matter surface, 1 the pial; pglMRISurface.atDepth), {name, surface,
        mesh}, with the white surface's triangles; the last few made are kept. None without both of the hemisphere's surfaces."""
        from .pglMRI import pglMRISurface
        key = (side, round(float(depth), 4))
        if key in self._midSurfaces:
            self._midSurfaces.move_to_end(key)
            return self._midSurfaces[key]
        meshes = {surface["name"]: surface for surface in self.surfaces}
        white, pial = meshes.get(f"{side}.white"), meshes.get(f"{side}.pial")
        if white is None or pial is None: return None
        mesh = pglMRISurface(pglMRISurface.atDepth(white["mesh"].vertices, pial["mesh"].vertices, depth), white["mesh"].faces,
                             name=f"{side}.mid", curvature=white["mesh"].curvature)
        surface = self._midSurfaces[key] = {"name": f"{side}.mid", "surface": "mid", "mesh": mesh}
        # (each hemisphere's for the outlines, the 3D view's surfaces and the surface view's data surface)
        while len(self._midSurfaces) > 8: self._midSurfaces.popitem(last=False)
        return surface

    # =====================================================================
    def syncSurfaceColoring(self):
        """The ROIs and Overlay buttons of every row: the ROIs buttons greyed out while there are no ROIs shown, the Overlay buttons while
        no overlay is chosen, each tooltip saying why one has nothing to color by."""
        if not self.rois: rois = "This session has no ROIs."
        elif not self.roiShown: rois = "Choose ROIs to show with the ROIs… button in the top bar first."
        else: rois = None
        overlay = "Choose an overlay with the Overlay button in the top bar first." if self.overlayChoice is None else self.overlayProblem()
        chosen = self.overlayChoice is not None
        for row in (self.outlineRow, self.surfaceRow): row.setColoringAvailable(rois, overlay, chosen)
        for coloring in (self.planeColoring, self.surfaceViewControls.coloring, self.sliceColoring): coloring.setAvailable(rois, overlay, chosen)
        self.surfaceViewControls.hemisphereChosen(emit=False)

    # =====================================================================
    def outlinePieces(self, surface, state, canonical2scan, axis, position):
        """A surface's outline on a slice of the shown scan (pglMRISurface.sliceSegments through canonical2scan, where voxel axis equals
        position), in pieces of one color: [("#rrggbb", (n, 2, 3) segments in voxel coordinates)], each segment in the color of the vertex
        nearer its first end when the surface is colored by vertex (vertexColors), else all in the surface's color."""
        colors = self.vertexColors(surface, state)
        if colors is None:
            segments = surface["mesh"].sliceSegments(canonical2scan, axis, position)
            return [(surface["color"], segments)] if len(segments) else []
        segments, nearest = surface["mesh"].sliceSegments(canonical2scan, axis, position, nearestVertices=True)
        if not len(segments): return []
        # the colors in 32 steps each of red, green and blue, so there are few pieces
        steps = np.rint(colors[nearest[:, 0]] * 31).astype(np.int32)
        codes = (steps[:, 0] * 32 + steps[:, 1]) * 32 + steps[:, 2]
        order = np.argsort(codes, kind="stable")
        values, starts = np.unique(codes[order], return_index=True)
        pieces = []
        for code, group in zip(values, np.split(order, starts[1:])):
            red, green, blue = code // 1024, (code // 32) % 32, code % 32
            pieces.append((QColor.fromRgbF(red / 31, green / 31, blue / 31).name(), segments[group]))
        return pieces

    # =====================================================================
    def vertexColors(self, surface, state):
        """A surface's color at each vertex ((n, 3), 0 to 1) when its row colors it by the overlay or the ROIs shown, else None: its
        color (its sulci darker: curvatureShade), with each ROI shown laid over it at the row's ROI opacity (roiVertices), then the overlay's
        color (in its colormap, at the value of the voxel nearest the vertex: overlayAtVertices) over that at the row's overlay opacity. The last few made
        for each surface are kept."""
        useOverlay = bool(state["overlay"]) and self.overlayRange() is not None and self.canonical2scan() is not None
        useROIs = bool(state["rois"]) and bool(self.roiShown)
        if not (useOverlay or useROIs): return None
        mesh = surface["mesh"]
        overlayKey = roiKey = None
        overlayAlpha, roiAlpha = float(state["overlayAlpha"]), float(state["roiAlpha"])
        if useOverlay:
            window = tuple(self.overlayRange()[0])
            choice = self.overlayChoice
            if isinstance(choice, str): source = id(self.computedMap()[0])
            else:
                other, mapping, _ = self.overlayOther()
                source = (id(other), self.frameIndex(other), mapping.tobytes())
            cutoffs = tuple((self.overlayKey(choice), cutoff) for choice, cutoff in self.activeCutoffs())
            overlayKey = (choice, self.scanIndex, source, window, self.overlayColormap, overlayAlpha, cutoffs, self.vol.transform()[0].tobytes(), self.canonical2scan().tobytes())
        if useROIs:
            shown = tuple(sorted(self.roiShown))
            roiKey = (shown, tuple(tuple(self.roiColor(index)) for index in shown), roiAlpha)
        key = (surface["color"], overlayKey, roiKey)
        made = self._vertexColors.setdefault(mesh, OrderedDict())
        if key in made:
            made.move_to_end(key)
            return made[key]
        base = QColor(surface["color"])
        colors = np.tile(np.asarray([base.redF(), base.greenF(), base.blueF()], dtype=np.float32), (len(mesh.vertices), 1))
        colors *= _pgl3DGLView.curvatureShade(mesh.curvature, len(mesh.vertices))[:, None].astype(np.float32)
        if useROIs:
            side = surface["name"].split(".")[0]
            for index in roiKey[0]:
                vertices = self.roiVertices(index, side, mesh)
                if len(vertices): colors[vertices] = (1 - roiAlpha) * colors[vertices] + roiAlpha * np.asarray(self.roiColor(index)[:3], dtype=np.float32)
        # the overlay above the ROIs
        if useOverlay:
            from matplotlib import colormaps
            values = self.overlayAtVertices(mesh)
            valid = np.isfinite(values)
            low, high = overlayKey[3]
            mapped = colormaps[self.overlayColormap](np.clip((values[valid] - low) / max(high - low, 1e-12), 0, 1))[:, :3].astype(np.float32)
            colors[valid] = (1 - overlayAlpha) * colors[valid] + overlayAlpha * mapped
        made[key] = colors
        while len(made) > 4: made.popitem(last=False)
        return colors

    # =====================================================================
    def overlayAtVertices(self, mesh):
        """The overlay's value at each vertex of a surface (mesh, canonical space): its value at the voxel nearest the vertex (the shown
        scan's for a computed map, the other scan's for a scan overlaid, through both scans' transforms); NaN outside it."""
        voxels = mesh.voxelVertices(self.canonical2scan())
        values = self.overlayAtVoxels(self.overlayChoice, voxels)
        # the cutoffs (the overlay drawn's, and those set in the cutoffs' box): values they cut are not drawn here either
        return self.withCutoffs(values, lambda choice: self.overlayAtVoxels(choice, voxels))

    # =====================================================================
    def overlayAtVoxels(self, choice, voxels):
        """An overlay's values (choice) at points in the shown scan's voxels ((n, 3)): its value at the voxel nearest each (NaN outside
        it), or None when its values are not known."""
        if isinstance(choice, str):
            computed = self.computedMap(choice)
            if computed is None: return None
            data, points = computed[0], voxels
        else:
            source = self.overlaySource(choice)
            if source is None: return None
            other, mapping, _ = source
            data, points = other.frame(self.frameIndex(other)), voxels @ mapping[:3, :3].T + mapping[:3, 3]
        nearest = np.rint(points).astype(np.int64)
        inside = np.all((nearest >= 0) & (nearest < np.asarray(data.shape[:3])), axis=1)
        values = np.full(len(nearest), np.nan, dtype=np.float32)
        values[inside] = np.asarray(data)[tuple(nearest[inside].T)]
        return values

    # =====================================================================
    def roiVertices(self, index, side, mesh):
        """The vertices of a hemisphere's surface (mesh) in ROI index: a vertex ROI's own vertices of that hemisphere (which every surface
        of it shares), or those of a voxel ROI's that fall in its voxels (the voxel of its grid nearest each vertex)."""
        roi = self.rois[index]
        if roi["roiType"] == "vertices": return np.asarray((roi.get("vertices") or {}).get(side, []), dtype=np.int64)
        if roi.get("space") != "canonical": return np.zeros(0, dtype=np.int64)
        if index not in self._roiMasks:
            coords = np.asarray(roi["coords"], dtype=np.int64).reshape(-1, 3)
            mask = np.zeros(tuple(coords.max(axis=0) + 1) if len(coords) else (1, 1, 1), dtype=bool)
            if len(coords): mask[tuple(coords.T)] = True
            self._roiMasks[index] = mask
        mask = self._roiMasks[index]
        canonical2roi = np.linalg.inv(np.asarray(roi["roi2space"], dtype=float))
        nearest = np.rint(mesh.vertices @ canonical2roi[:3, :3].T + canonical2roi[:3, 3]).astype(np.int64)
        inside = np.all((nearest >= 0) & (nearest < np.asarray(mask.shape)), axis=1)
        found = np.zeros(len(nearest), dtype=bool)
        found[inside] = mask[tuple(nearest[inside].T)]
        return np.nonzero(found)[0]

    # =====================================================================
    def surfaceKeys3D(self):
        """The 3D view's solid surfaces as its row chooses them (surfaces3D): {key of the view's surfaces (chosenSurfaces): its color},
        giving the view each mid-cortical surface when its depth changes, and each surface's vertex colors (vertexColors) when they change."""
        shown = {}
        for key, surface in self.chosenSurfaces(self.surfaces3D):
            if isinstance(key, str) and self._midDepths3D.get(key) != self.surfaces3D["depth"]:
                self.view3D.setSurface(key, {"vertices": surface["mesh"].vertices, "faces": surface["mesh"].faces, "curvature": surface["mesh"].curvature,
                                             "color": surface["color"]})
                self._midDepths3D[key] = self.surfaces3D["depth"]
            colors = self.vertexColors(surface, self.surfaces3D)
            if self._colors3D.get(key) is not colors:
                self.view3D.setSurfaceColors(key, colors)
                self._colors3D[key] = colors
            shown[key] = surface["color"]
        return shown

    # =====================================================================
    def surfaceViewChanged(self):
        """The surface view's controls changed: draw the surface they choose."""
        self.render()

    # =====================================================================
    def displaySurface(self, side, position):
        """A hemisphere's display surface at position (0 white, 1 pial, 2 inflated: _pglSurfaceViewControls.position) as the surface view
        draws it, {vertices (canonical mm), faces (the white surface's, which the others share), curvature}, or None without its
        surfaces. Between the pial and the inflated surface, the inflated one is moved out to its side (45 mm when inflated, as
        freeview shows inflated hemispheres) so the two hemispheres do not overlap."""
        meshes = {surface["name"]: surface["mesh"] for surface in self.surfaces}
        white, pial, inflated = (meshes.get(f"{side}.{name}") for name in ("white", "pial", "inflated"))
        if white is None or pial is None: return None
        key = (side, round(float(position), 4))
        found = self._displaySurfaces.get(key)
        if found is not None: return found
        if position <= 1 or inflated is None: vertices = white.vertices + min(position, 1.0) * (pial.vertices - white.vertices)
        else:
            fraction = position - 1
            moved = inflated.vertices + np.array([-45.0 if side == "lh" else 45.0, 0.0, 0.0])
            vertices = pial.vertices + fraction * (moved - pial.vertices)
        found = {"vertices": np.ascontiguousarray(vertices, dtype=np.float32), "faces": white.faces, "curvature": white.curvature}
        # the one drawn now for each hemisphere is kept
        self._displaySurfaces = {k: v for k, v in self._displaySurfaces.items() if k[0] != side}
        self._displaySurfaces[key] = found
        return found

    # =====================================================================
    def surfaceViewBox(self):
        """Where the surface view's camera looks: (extent (mm), canonical2box), a box around every surface it can draw (white, pial and
        the moved inflated ones of both hemispheres), so the picture holds still as the slider moves."""
        if self._surfaceViewBox is None:
            points = []
            for surface in self.surfaces:
                vertices = surface["mesh"].vertices
                if surface.get("surface") == "inflated": vertices = vertices + np.array([-45.0 if surface["name"].startswith("lh") else 45.0, 0.0, 0.0])
                points += [vertices.min(axis=0), vertices.max(axis=0)]
            low, high = np.min(points, axis=0), np.max(points, axis=0)
            canonical2box = np.eye(4); canonical2box[:3, 3] = -low
            self._surfaceViewBox = (tuple(float(value) for value in high - low), canonical2box)
        return self._surfaceViewBox

    # =====================================================================
    def renderSurfaceView(self):
        """The surface view: each hemisphere chosen, at the display surface's position, colored by the ROIs and the overlay as taken from
        the data surface (vertexColors on the mid-cortical surface at its depth: the same vertices, so their colors carry over)."""
        state = self.surfaceViewControls.state()
        sides = {"none": (), "left": ("lh",), "right": ("rh",)}.get(state["hemisphere"], ("lh", "rh"))
        view, shown = self.surfaceView, {}
        for side in sides:
            surface = self.displaySurface(side, state["position"])
            if surface is None: continue
            key = f"{side}.display"
            if self._surfaceViewShown.get(key) is not surface:
                view.setSurface(key, {**surface, "color": state["color"]})
                self._surfaceViewShown[key] = surface
            data = self.midSurface(side, state["depth"])
            colors = self.vertexColors({"name": key, "mesh": data["mesh"], "color": state["color"]}, state) if data is not None else None
            if self._surfaceViewColors.get(key, False) is not colors:
                view.setSurfaceColors(key, colors)
                self._surfaceViewColors[key] = colors
            shown[key] = state["color"]
        extent, canonical2box = self.surfaceViewBox()
        view.showSurfaces(list(shown), canonical2box, alpha=state["alpha"], colors=shown)
        view.setContent({}, extent, tuple(value / 2 for value in extent), "Surfaces")

    # =====================================================================
    def planesChosen(self, planes):
        """The 3D view's planes selector: show these planes through the cursor (VIEW_NAMES), or none."""
        self.shownPlanes = list(planes)
        self.updateSliceChecks()
        self.render()

    # =====================================================================
    def updateSliceChecks(self):
        """Gray out what has no effect: the 3D slices' α, ROIs and Overlay buttons while no planes are shown; in the 3D view alone, the
        Slices row (its 3D slices overlay: outlines and their ROIs and overlay, drawn only on the planes) while no planes are shown, and
        its ROIs and Overlay buttons while no outlines are drawn there; the Slices row's outlines for a scan not aligned to the surfaces."""
        for widget in (self.planeAlphaLabel, self.planeAlphaSlider): widget.setEnabled(bool(self.shownPlanes))
        self.planeColoring.setShown(bool(self.shownPlanes))
        onPlanes = self.mode != "3d" or bool(self.shownPlanes)
        self.outlineRow.setSurfacesShown(bool(self.surfaces) and self.mode not in self.MONTAGES, self.canonical2scan() is not None and onPlanes)
        self.outlineRow.label.setEnabled(onPlanes)
        self.sliceColoring.setShown(self.mode != "3d" or (bool(self.shownPlanes) and self.outlineRow.drawsAny()))

    # =====================================================================
    def canonical2scan(self, volume=None):
        """The transform from the canonical space (where the surfaces are) to a scan's voxels: the inverse of its scan2canonical
        (pglMRI._viewerItem), or None when the scan is not aligned to the canonical anatomy."""
        scan2canonical = (volume or self.vol).spaces.get("canonical")
        return None if scan2canonical is None else np.linalg.inv(scan2canonical)

    # =====================================================================
    def scan2box(self, volume=None):
        """The transform from a scan's voxels to the 3D view's box (mm, R, A and S increasing: render3D), so voxel centers fall where its planes show them."""
        volume = volume or self.vol
        voxelAxis, direction, _ = volume.orientation()
        matrix = np.eye(4)
        matrix[:3, :3] = 0
        for worldAxis in range(3):
            k, size = voxelAxis[worldAxis], volume.zooms[voxelAxis[worldAxis]]
            # voxel index i spans [i, i + 1] voxel widths along its axis, or counts back from the far end where the axis runs the other way
            if direction[worldAxis] > 0: matrix[worldAxis, k], matrix[worldAxis, 3] = size, 0.5 * size
            else: matrix[worldAxis, k], matrix[worldAxis, 3] = -size, (volume.shape3[k] - 0.5) * size
        return matrix

    # =====================================================================
    def canonical2box(self):
        """Where the surfaces go in the 3D view's box: scan2box composed with canonical2scan, or None when the scan is not aligned."""
        canonical2scan = self.canonical2scan()
        return None if canonical2scan is None else self.scan2box() @ canonical2scan

    # =====================================================================
    def planeOutlines(self, views):
        """For the 3D view: the outlines the slice outlines row chooses (outlines2D, chosenSurfaces), as the slice views draw them, on its
        planes (views), in its box: [(color, (n, 2, 3) segments in box mm)], cut as the slice views cut them (pglMRISurface.sliceSegments
        through canonical2scan) and placed by scan2box."""
        chosen = self.chosenSurfaces(self.outlines2D) if self.surfaces and self.shownPlanes and views else []
        if not chosen: return []
        canonical2scan = self.canonical2scan()
        if canonical2scan is None: return []
        scan2box = self.scan2box()
        outlines = []
        for key, surface in chosen:
            for view in views:
                geometry = self.vol.sliceGeometry(view)
                for color, segments in self.outlinePieces(surface, self.outlineState(), canonical2scan, geometry["kS"], float(self.cursor[geometry["kS"]])):
                    outlines.append((color, segments @ scan2box[:3, :3].T + scan2box[:3, 3]))
        return outlines

    # =====================================================================
    def surfaceOutlines(self, geometry, sliceIndex=None):
        """The outlines the slice outlines row chooses (outlines2D, chosenSurfaces) on a slice of the shown scan (the cursor's, or sliceIndex):
        [(color, QPainterPath in image pixels)], cut by pglMRISurface.sliceSegments through canonical2scan; empty when none are chosen or the
        scan is not aligned to the canonical anatomy."""
        chosen = self.chosenSurfaces(self.outlines2D) if self.surfaces else []
        if not chosen: return []
        canonical2scan = self.canonical2scan()
        if canonical2scan is None: return []
        if sliceIndex is None: sliceIndex = self.cursor[geometry["kS"]]
        outlines = []
        for key, surface in chosen:
            for color, segments in self.outlinePieces(surface, self.outlineState(), canonical2scan, geometry["kS"], float(sliceIndex)):
                # voxel coordinates to image pixels (a voxel's center is half a pixel in)
                across, up = segments[..., geometry["kH"]], segments[..., geometry["kV"]]
                column = (geometry["nH"] - 1 - across if geometry["flipH"] else across) + 0.5
                row = (geometry["nV"] - 1 - up if geometry["flipV"] else up) + 0.5
                color = QColor(color); color.setAlphaF(self.outlines2D["alpha"])
                outlines.append((color, _segmentPath(np.stack([column[:, 0], row[:, 0], column[:, 1], row[:, 1]], axis=1))))
        return outlines

    # ++++++++++++++++++++++++++++++++ ROIs +++++++++++++++++++++++++++++++++
    # =====================================================================
    def openROIDialog(self):
        """The ROIs button: show the ROIs dialog (made the first time), over the viewer."""
        if self.roiDialog is None: self.roiDialog = _pglROIDialog(self)
        self.roiDialog.sync()
        self.roiDialog.show(); self.roiDialog.raise_(); self.roiDialog.activateWindow()

    # =====================================================================
    def roiKey(self, index):
        """An ROI's name in the saved preferences (the ROIs drawn, the colors chosen): group.name."""
        roi = self.rois[index]
        return f"{roi['group']}.{roi['name']}"

    # =====================================================================
    def defaultROIColors(self):
        """Each ROI's default color, so that ROIs that touch look different (_roiContrastColors), with or without hemispheres sharing them."""
        if self.pairHemispheres not in self._roiDefaultColors:
            surfaces = self.cortexSurfaces() or {}
            faces = {side: surface["faces"] for side, surface in surfaces.items()}
            self._roiDefaultColors[self.pairHemispheres] = _roiContrastColors(self.rois, self.pairHemispheres, faces=faces or None)
        return self._roiDefaultColors[self.pairHemispheres]

    # =====================================================================
    def roiColor(self, index):
        """An ROI's color, (r, g, b) from 0 to 1: the one chosen for it, else its default."""
        custom = self.roiCustomColors.get(self.roiKey(index))
        return tuple(custom) if custom is not None else self.defaultROIColors()[index]

    # =====================================================================
    def roiFamily(self, index):
        """The ROIs that take the color chosen for ROI index: with hemispheres sharing colors, those of its group named the same but
        for hemisphere (lV1, rV1 and V1: _roiStem); otherwise itself."""
        if not self.pairHemispheres: return [index]
        def key(roi): return roi["group"], roi.get("checkpoint"), _roiStem(roi)
        return [other for other, roi in enumerate(self.rois) if key(roi) == key(self.rois[index])]

    # =====================================================================
    def setROIColor(self, index, color):
        """Give ROI index (and with hemispheres sharing colors, those of the other hemispheres) a color, (r, g, b) from 0 to 1."""
        for member in self.roiFamily(index): self.roiCustomColors[self.roiKey(member)] = [round(float(value), 4) for value in color[:3]]
        self.roiColorsChanged()

    # =====================================================================
    def resetROIColors(self):
        """Give every ROI its default color again."""
        self.roiCustomColors = {}
        self.roiColorsChanged()

    # =====================================================================
    def setPairHemispheres(self, pair):
        """Whether ROIs whose names differ only by hemisphere share a color."""
        self.pairHemispheres = bool(pair)
        self.roiColorsChanged()

    # =====================================================================
    def roiColorsChanged(self):
        """The ROIs' colors changed: redraw them, and the dialog's and the ROI panel's swatches."""
        if self.roiDialog is not None: self.roiDialog.sync()
        self.syncROIPanelChoices()
        if self.roiShown: self.render()

    # =====================================================================
    def setROIOpacity(self, alpha):
        """How opaque the ROIs are drawn (0.05 to 1)."""
        self.roiAlpha = min(max(float(alpha), 0.05), 1.0)
        self.syncSliceColoring()
        if self.roiShown: self.render()

    # =====================================================================
    def setROIsShown(self, indices):
        """Draw the ROIs at indices (of self.rois), and only those."""
        self.roiShown = {int(index) for index in indices if 0 <= int(index) < len(self.rois)}
        self.roiButton.setText(f"ROIs ({len(self.roiShown)})…" if self.roiShown else "ROIs…")
        if self.roiDialog is not None: self.roiDialog.sync()
        self.render()
        self.updateInfo()

    # =====================================================================
    def choose(self, *, overlay=None, rois=None):
        """Draw a product's overlay (overlay: its key, product ID/role, as pglMRI._viewerOverlays gives it) and only the ROIs named in
        rois (group.name, ignoring case), fully opaque, turning on their drawing in the slice views; and, when there are surfaces, show
        the surface view, both hemispheres colored by them alone, fully opaque (else the scan's slices): what pglMRIOverlay.display
        and pglMRIROI.display open it with. Returns what it does not have, e.g. ["ROI benson.V9"]."""
        missing, drawnROIs, drawnOverlay = [], False, False
        if rois is not None:
            wanted = [str(key) for key in rois]
            indices = [index for index in range(len(self.rois)) if self.roiKey(index).lower() in {key.lower() for key in wanted}]
            found = {self.roiKey(index).lower() for index in indices}
            missing += [f"ROI {key}" for key in wanted if key.lower() not in found]
            if indices:
                self.sliceShown["rois"], drawnROIs = True, True
                self.setROIsShown(indices)
                self.setROIOpacity(1.0)
                self.roiPanel.choose(min(indices))
        if overlay is not None:
            index = next((index for index, entry in enumerate(self.productOverlays) if entry.get("key") == overlay), None)
            if index is None: missing.append(f"overlay {overlay}")
            else:
                self.sliceShown["overlay"], drawnOverlay = True, True
                self.setOverlayChoice(("product", index))
                self.setOverlayAlpha(1.0)
        self.syncSliceColoring()
        # the surface view, when there are surfaces: both hemispheres, colored by what was chosen alone, fully opaque
        if (drawnROIs or drawnOverlay) and self.modeAvailable("surface"):
            self.surfaceViewControls.setState({"hemisphere": "both", "rois": drawnROIs, "overlay": drawnOverlay, "roiAlpha": 1.0, "overlayAlpha": 1.0})
            self.setMode("surface", chosen=False)
            self.surfaceViewChanged()
        return missing

    # =====================================================================
    def restoreROIPreferences(self):
        """The ROIs' opacity, whether hemispheres share colors, the colors chosen, whether the ROI panel follows the cursor, and the
        ROIs drawn last time (by group and name, so the same ROIs of another session are drawn too)."""
        if not self.rois: return
        import json
        def flag(key):
            value = self.preferences.value(key)
            return None if value is None else value in (True, "true", "1", 1)
        try:
            self.roiAlpha = min(max(float(self.preferences.value("rois/opacity", self.roiAlpha)), 0.05), 1.0)
        except (TypeError, ValueError):
            pass
        if flag("rois/pairHemispheres") is not None: self.pairHemispheres = flag("rois/pairHemispheres")
        if flag("rois/follow") is not None: self.roiPanel.followCheck.setChecked(flag("rois/follow"))
        try:
            colors = json.loads(self.preferences.value("rois/colors") or "{}")
            saved = self.preferences.value("rois/shown")
            shown = set(json.loads(saved or "[]"))
        except (TypeError, ValueError):
            colors, saved, shown = {}, None, set()
        try:
            choices = json.loads(self.preferences.value("rois/voxelChoices") or "null")
            if isinstance(choices, dict): self.roiPanel.setChoices(choices)
        except (TypeError, ValueError):
            pass
        # the histogram's pane as it was left (open at its height, or collapsed); otherwise placed when the ROI pane first shows
        if self.preferences.value("histogram/sizes") is not None:
            self.roiPanel.split.restorePane(self.preferences)
            self.roiPanel.splitPlaced = True
        if isinstance(colors, dict): self.roiCustomColors = {key: [float(part) for part in value] for key, value in colors.items() if isinstance(value, list) and len(value) == 3}
        self.roiShown = {index for index in range(len(self.rois)) if self.roiKey(index) in shown}
        # the first time (none saved), the ROIs of both hemispheres (e.g. the Benson atlas's V1, not lV1 and rV1)
        if saved is None: self.roiShown = {index for index, roi in enumerate(self.rois) if str(roi.get("hemisphere") or "").lower() == "both"}
        self.roiButton.setText(f"ROIs ({len(self.roiShown)})…" if self.roiShown else "ROIs…")
        self.syncROIPanelChoices()
        # the ROI panel starts at the first ROI drawn
        if self.roiShown: self.roiPanel.choose(min(self.roiShown))

    # =====================================================================
    def syncROIPanelChoices(self):
        """The ROI panel's list: every ROI, with its color (and its group when there are several)."""
        if not self.rois: return
        several = len({(roi["group"], roi.get("checkpoint")) for roi in self.rois}) > 1
        entries = []
        for index, roi in enumerate(self.rois):
            text = (f"{roi['group']}{'' if roi.get('checkpoint') is None else ' (' + str(roi['checkpoint']) + ')'}." if several else "") + roi["name"]
            if roi.get("label") and roi["label"] != roi["name"]: text += f" · {roi['label']}"
            entries.append((text, index, self.roiColor(index)))
        self.roiPanel.setROIs(entries)

    # =====================================================================
    def scheduleROIPanel(self, *args):
        """Redraw the ROI pane once changes settle, if it shows."""
        if self.rois and self.splitter.paneOpen("left"): self.roiPanelTimer.start()

    # =====================================================================
    def refreshROIPanel(self):
        """Describe the ROI chosen in the ROI panel, and draw the histogram of its voxels' values in the shown scan."""
        index = self.roiPanel.current()
        if index is None: return
        self.roiPanel.setInfo(self.roiDescription(index))
        values, label, note = self.roiValues(index)
        if values is None: self.roiPanel.showMessage(note)
        else: self.roiPanel.showHistogram(values, label=label, note=note)

    # =====================================================================
    @staticmethod
    def _readableDate(text):
        """An ISO date and time as e.g. December 29, 2026 at 4:52 PM (in this computer's time zone), or the text as it is."""
        from datetime import datetime
        try:
            moment = datetime.fromisoformat(str(text))
        except ValueError:
            return str(text)
        if moment.tzinfo is not None: moment = moment.astimezone()
        return f"{moment:%B} {moment.day}, {moment.year} at {moment.hour % 12 or 12}:{moment:%M %p}" + (f" {moment:%Z}" if moment.tzinfo is not None else "")

    # =====================================================================
    def roiDescription(self, index):
        """What the ROI panel says about ROI index: [(label, value)]: its names, where it is saved, what made it and when, its size on
        its own grid and in the shown scan, and its details (e.g. the atlas it came from)."""
        import re
        from .pglMRI import pglMRIROI
        roi, vol = self.rois[index], self.vol
        def sizeText(sizes): return " × ".join(f"{size:.3g}" for size in sizes)
        def volumeText(cubic): return f"{cubic:,.0f} mm³ ({cubic / 1000:.3g} cm³)"
        rows = [("Name", roi["name"])]
        if roi.get("label") and roi["label"] != roi["name"]: rows.append(("Label", roi["label"]))
        rows.append(("Group", roi["group"]))
        if roi.get("hemisphere"): rows.append(("Hemisphere", roi["hemisphere"]))
        rows.append(("Saved in", "This session" if roi.get("checkpoint") is None else f"Checkpoint {roi['checkpoint']}, with the canonical anatomy"))
        made = roi.get("made") or {}
        if made.get("action"): rows.append(("Made by", made["action"] + (f" (version {made['version']})" if made.get("version") else "")))
        if made.get("date"): rows.append(("Made on", self._readableDate(made["date"])))
        if roi.get("productLabel"): rows.append(("Product", f"{roi['productLabel']} ({roi.get('productName')})"))
        if roi.get("combines"): rows.append(("Made of", " and ".join(roi["combines"])))
        if roi.get("roiType") == "vertices":
            vertices = roi.get("vertices") or {}
            perSide = ", ".join(f"{len(indices):,} {'left' if side == 'lh' else 'right'}" for side, indices in vertices.items())
            rows.append(("Kind", "Surface vertices: placed in a scan by where its cortex passes through the scan's voxels"))
            rows.append(("Vertices", f"{int(roi.get('vertexCount', 0)):,}" + (f" ({perSide})" if len(vertices) > 1 else "") + " of the canonical anatomy's surfaces"))
            # its cortical thickness, summed up as roi.print() does (pglMRIROI.getThickness, read with its record)
            if roi.get("thickness") is not None: rows += pglMRIROI.thicknessRows(pglMRIROI.thicknessSummary(roi["thickness"]))
            elif roi.get("thicknessProblem"): rows.append(("Thickness", f"Not read: {roi['thicknessProblem']}"))
        else:
            matrix = np.asarray(roi["roi2space"], dtype=float)[:3, :3]
            count = int(roi.get("voxelCount", len(roi["coords"])))
            rows.append(("Kind", "Voxels: placed in a scan by how much of each scan voxel it fills"))
            rows.append(("Voxels", f"{count:,} of {sizeText(np.linalg.norm(matrix, axis=0))} mm (its own grid, in {roi['space']} space)"))
            rows.append(("Volume", volumeText(count * abs(float(np.linalg.det(matrix))))))
        voxels = self.roiVoxels(index, self.scanIndex)
        if voxels is None: rows.append(("In this scan", f"Not placed: {self.notPlacedReason(index)}"))
        else:
            scan = np.asarray(vol.transform()[0], dtype=float)[:3, :3]
            rows.append(("In this scan", f"{len(voxels):,} voxels of {sizeText(np.linalg.norm(scan, axis=0))} mm, {volumeText(len(voxels) * abs(float(np.linalg.det(scan))))}"))
            rows.append(("Voxels kept", self.roiPanel.choicesText(roi.get("roiType", "voxels"))))
        # anything else recorded with it or its product (e.g. its atlas), named in words
        for key, value in (roi.get("details") or {}).items(): rows.append((re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(key)).capitalize(), value))
        return rows

    # =====================================================================
    @staticmethod
    def _axisLabel(text):
        """An axis label with its units on a second line when it is long (over about 25 characters)."""
        if len(text) > 25 and " (" in text: return text.replace(" (", "\n(", 1)
        return text

    # =====================================================================
    def roiValues(self, index):
        """The values the ROI panel's histogram shows, (values, axis label, note), or (None, None, why not): the overlay's at the ROI's
        voxels of the shown scan (tSNR, or another scan's resampled there through both scans' transforms, at its frame shown), or with
        no overlay the shown scan's own at its frame shown."""
        roi, vol = self.rois[index], self.vol
        voxels = self.roiVoxels(index, self.scanIndex)
        if voxels is None: return None, None, f"{roi['name']} cannot be placed in {vol.name}: {self.notPlacedReason(index)}."
        if not len(voxels):
            touched = len(self.roiOverlap(index, self.scanIndex)["coords"])
            if not touched: return None, None, f"{roi['name']} falls outside {vol.name}."
            return None, None, f"None of the {touched:,} voxels of {vol.name} that {roi['name']} touches has shares above the choices above: lower them to keep some."
        where = f"{roi['name']}'s {len(voxels):,} voxels of {vol.name}"
        choice = self.overlayChoice
        if isinstance(choice, str):
            name = _pglViewerVolume.COMPUTED_MAPS[choice]
            if vol.nFrames <= 1: return None, None, f"{name} needs a scan of several frames, and {vol.name} has one."
            computed = self.computedMap()
            if computed is None:
                self.requestStatistics(self.scanIndex)
                return None, None, f"Computing {name} of {vol.name}…"
            return computed[0][tuple(voxels.T)], self._axisLabel(_pglViewerVolume.COMPUTED_LABELS[choice]), f"{name} in {where}"
        if isinstance(choice, tuple):
            from scipy.ndimage import map_coordinates
            overlay, other = self.productOverlays[choice[1]], self.overlayOther()
            if other is None: return None, None, f"{overlay['name']}: {self.overlayProblem()}"
            volume, mapping, _ = other
            values = map_coordinates(volume.frame(self.frameIndex(volume)), mapping[:3, :3] @ voxels.T.astype(float) + mapping[:3, 3:4], order=0, mode="constant", cval=np.nan)
            frameText = f", frame {self.frameIndex(volume)}" if volume.nFrames > 1 else ""
            return values, self._axisLabel(overlay["label"].replace("\n", " ")), f"{overlay['name']}{frameText} (the overlay) in {where}"
        if isinstance(choice, int) and choice != self.scanIndex:
            from scipy.ndimage import map_coordinates
            other = self.volumes[choice]
            mapping = np.linalg.solve(other.transform()[0], vol.transform()[0])
            otherVoxels = mapping[:3, :3] @ voxels.T.astype(float) + mapping[:3, 3:4]
            values = map_coordinates(other.frame(self.frameIndex(other)), otherVoxels, order=1, mode="constant", cval=np.nan)
            frameText = f", frame {self.frameIndex(other)}" if other.nFrames > 1 else ""
            return values, self._axisLabel("Image intensity (arbitrary units)"), f"{other.name}{frameText} (the overlay) in {where}"
        frameText = f", frame {self.frameIndex()}" if vol.nFrames > 1 else ""
        return (vol.frame(self.frameIndex())[tuple(voxels.T)], self._axisLabel("Image intensity (arbitrary units)"),
                f"Image intensity in {where}{frameText}. Choose an overlay (e.g. tSNR) for its values instead.")

    # =====================================================================
    def followCursorROI(self):
        """After a click: with Follow the cursor, describe the ROI drawn at the cursor in the ROI panel."""
        if not self.rois or not self.roiPanel.followCheck.isChecked(): return
        labels = self.roiLabels()
        if labels is None: return
        index = int(labels[tuple(self.cursor)]) - 1
        if index >= 0: self.roiPanel.choose(index)

    # =====================================================================
    def goToROI(self, index):
        """Draw ROI index and move the cursor into it: to its voxel (in the shown scan) nearest its center."""
        voxels = self.roiVoxels(index, self.scanIndex)
        if voxels is None or not len(voxels):
            self.message = f"{self.rois[index]['name']} is not in {self.vol.name}"
            self.updateInfo()
            return
        center = voxels.mean(axis=0)
        nearest = voxels[int(np.argmin(((voxels - center) ** 2).sum(axis=1)))]
        if index not in self.roiShown: self.setROIsShown(self.roiShown | {index})
        self.roiPanel.choose(index)
        self.setCursor(nearest)

    # =====================================================================
    def roiVoxels(self, roiIndex, volumeIndex):
        """The voxels of a scan in an ROI, with the ROI pane's choices (depth, cortex share, volume share): its shares in the scan
        (roiOverlap) kept above those (pglMRIROI.selectVoxels), as pglMRIROI.getScanCoords keeps them. None when the scan is not placed
        in the canonical space the ROI is in."""
        from .pglMRI import pglMRIROI
        key = (roiIndex, volumeIndex)
        if key not in self._roiVoxels:
            overlap, choices = self.roiOverlap(roiIndex, volumeIndex), self.roiPanel.choices()
            self._roiVoxels[key] = None if overlap is None else pglMRIROI.selectVoxels(overlap, minCortexShare=choices["minCortexShare"], minVolumeShare=choices["minVolumeShare"])
        return self._roiVoxels[key]

    # =====================================================================
    def notPlacedReason(self, roiIndex):
        """Why an ROI cannot be placed in the shown scan, in words."""
        roi = self.rois[roiIndex]
        if self.vol.spaces.get(roi["space"]) is None: return f"{self.vol.name} is not placed in the canonical anatomy (align its session with mriAlignToCanonical)"
        if roi.get("roiType") == "vertices" and self.cortexSurfaces() is None: return "the canonical anatomy's white and pial surfaces could not be read"
        return "it could not be placed"

    # =====================================================================
    def roiOverlap(self, roiIndex, volumeIndex):
        """How much of each voxel of a scan an ROI accounts for, {coords, cortexShare, volumeShare} (as pglMRIROI.getScanOverlap gives it),
        computed by the same functions: pglMRIROI.voxelShares for a voxel ROI; for a vertex ROI, the canonical anatomy's cortex sampled in
        the scan at the ROI pane's depth (cortexSampling) and pglMRIROI.vertexShares. None when the scan is not placed in canonical space
        (or a vertex ROI has no surfaces to be placed with)."""
        from .pglMRI import pglMRIROI
        depth = pglMRIROI.depthRange(self.roiPanel.choices()["depth"])
        roi, volume = self.rois[roiIndex], self.volumes[volumeIndex]
        isVertex = roi.get("roiType") == "vertices"
        # a voxel ROI's shares do not depend on depth
        key = (roiIndex, volumeIndex, depth if isVertex else None)
        if key not in self._roiOverlaps:
            scan2space = volume.spaces.get(roi["space"])
            if scan2space is None: overlap = None
            elif isVertex:
                sampling = self.cortexSampling(volumeIndex, depth)
                if sampling is None: overlap = None
                else:
                    coords, cortexShare, volumeShare = pglMRIROI.vertexShares(sampling, roi["vertices"])
                    overlap = {"coords": coords, "cortexShare": cortexShare, "volumeShare": volumeShare}
            else:
                coords, volumeShare = pglMRIROI.voxelShares(roi["coords"], np.linalg.inv(scan2space) @ roi["roi2space"], volume.shape3)
                overlap = {"coords": coords, "cortexShare": None, "volumeShare": volumeShare}
            self._roiOverlaps[key] = overlap
        return self._roiOverlaps[key]

    # =====================================================================
    def cortexSurfaces(self):
        """The canonical anatomy's white and pial surfaces as pglMRIROI.sampleCortex takes them, {hemisphere: {white, pial, faces}} (canonical
        space), from the surfaces given (pglMRI._viewerSurfaces); None without both of a hemisphere's."""
        if self._cortexSurfaces is None:
            meshes = {surface["name"]: surface["mesh"] for surface in self.surfaces}
            self._cortexSurfaces = {side: {"white": meshes[f"{side}.white"].vertices, "pial": meshes[f"{side}.pial"].vertices, "faces": meshes[f"{side}.white"].faces}
                                    for side in ("lh", "rh") if f"{side}.white" in meshes and f"{side}.pial" in meshes} or False
        return self._cortexSurfaces or None

    # =====================================================================
    def cortexSampling(self, volumeIndex, depth):
        """The cortex sampled in a scan's grid at depth (pglMRIROI.sampleCortex), worked out once for all the vertex ROIs; the last few kept."""
        from .pglMRI import pglMRIROI
        key = (volumeIndex, depth)
        if key not in self._cortexSamplings:
            surfaces, volume = self.cortexSurfaces(), self.volumes[volumeIndex]
            scan2canonical = volume.spaces.get("canonical")
            if surfaces is None or scan2canonical is None: return None
            # said in the status box while it works (here, not on a thread: shown at once)
            self.setActivity("cortexSampling", f"Placing ROIs in {volume.name}", repaint=True)
            try:
                self._cortexSamplings[key] = pglMRIROI.sampleCortex(surfaces, np.linalg.inv(scan2canonical), volume.shape3, depth)
            finally:
                self.setActivity("cortexSampling")
            while len(self._cortexSamplings) > 4: self._cortexSamplings.pop(next(iter(self._cortexSamplings)))
        return self._cortexSamplings[key]

    # =====================================================================
    def roiChoicesChanged(self):
        """The ROI pane's depth or shares changed: work out the ROIs' voxels again, redraw them and the pane."""
        self._roiVoxels, self._roiLabels = {}, {}
        if self.roiShown: self.render()
        self.updateInfo()
        self.scheduleROIPanel()

    # =====================================================================
    def roiLabels(self):
        """The shown scan's volume of the ROIs shown (0 outside them, else 1 + the ROI's index; later ROIs drawn over earlier ones), or None."""
        if not self.roiShown: return None
        shown = tuple(sorted(self.roiShown))
        cached = self._roiLabels.get(self.scanIndex)
        if cached is not None and cached[0] == shown: return cached[1]
        labels = np.zeros(self.vol.shape3, dtype=np.int16)
        for index in shown:
            voxels = self.roiVoxels(index, self.scanIndex)
            if voxels is not None and len(voxels): labels[tuple(voxels.T)] = index + 1
        self._roiLabels[self.scanIndex] = (shown, labels)
        return labels

    # =====================================================================
    def roiPlane(self, geometry, sliceIndex=None, alpha=None):
        """The ROIs shown in a slice (the cursor's, or sliceIndex) as an image to draw over the scan's: each ROI's voxels in its color, alpha
        opaque (else roiAlpha); or None."""
        labels = self.roiLabels()
        if labels is None: return None
        if sliceIndex is None: sliceIndex = self.cursor[geometry["kS"]]
        plane = _pglViewerVolume.cutSlice(labels, geometry, sliceIndex)
        if not plane.any(): return None
        colors = np.zeros((len(self.rois) + 1, 4), dtype=np.uint8)
        opacity = self.roiAlpha if alpha is None else alpha
        for index in range(len(self.rois)): colors[index + 1] = [int(round(255 * float(value))) for value in self.roiColor(index)[:3]] + [int(round(255 * opacity))]
        rgba = colors[plane]
        # Qt's ARGB32 is BGRA in memory on little-endian machines
        bgra = np.ascontiguousarray(rgba[..., [2, 1, 0, 3]])
        height, width = plane.shape
        return QImage(bgra.data, width, height, bgra.strides[0], QImage.Format_ARGB32).copy()

    # =====================================================================
    def roiText(self, voxel):
        """For the info line: the ROIs shown at a voxel of the shown scan, or why the shown scan cannot show them."""
        if not self.roiShown: return ""
        missing = sorted({self.rois[index]["space"] for index in self.roiShown if self.vol.spaces.get(self.rois[index]["space"]) is None})
        if missing: return f"   ROIs: this scan is not aligned to {' or '.join(missing)} space"
        labels = self.roiLabels()
        index = int(labels[tuple(voxel)]) - 1
        return f"   ROI {self.rois[index]['group']}.{self.rois[index]['name']}" if index >= 0 else ""

    # =====================================================================
    def resampledPlane(self, other, geometry, sliceIndex, *, mapping=None, order=1):
        """Another volume's values in a slice of the shown scan, resampled through mapping (the shown scan's voxels to its voxels; by
        default through both scans' transforms, as mlrVol's alignment overlay), linearly (order 1) or at the nearest voxel (order 0); NaN outside it."""
        from scipy.ndimage import map_coordinates
        vol = self.vol
        nH, nV = geometry["nH"], geometry["nV"]
        cols, rows = np.meshgrid(np.arange(nH), np.arange(nV))
        voxels = np.zeros((3, nV, nH))
        voxels[geometry["kS"]] = sliceIndex
        voxels[geometry["kH"]] = nH - 1 - cols if geometry["flipH"] else cols
        voxels[geometry["kV"]] = nV - 1 - rows if geometry["flipV"] else rows
        points = np.vstack([voxels.reshape(3, -1), np.ones((1, nH * nV))])
        if mapping is None: mapping = np.linalg.solve(other.transform()[0], vol.transform()[0])
        otherVoxels = (mapping @ points)[:3]
        return map_coordinates(other.frame(self.frameIndex(other)), otherVoxels, order=order, mode="constant", cval=np.nan).reshape(nV, nH)

    # ++++++++++++++++++++++++++++ header panel +++++++++++++++++++++++++++++
    # =====================================================================
    def buildHeaderPanel(self):
        """The header panel: the scan's size and orientation, its qform and sform (editable), and adjustments to them."""
        panel = QScrollArea(); panel.setObjectName("headerPanel")
        panel.setWidgetResizable(True)
        panel.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        panel.setMinimumWidth(400)
        contents = QWidget(); contents.setObjectName("headerContents")
        layout = QVBoxLayout(contents)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(6)

        def section(text):
            label = QLabel(text); label.setObjectName("sectionTitle")
            layout.addWidget(label)

        def note(text):
            label = QLabel(text); label.setObjectName("note"); label.setWordWrap(True)
            layout.addWidget(label)
            return label

        section("Scan")
        self.headerInfo = QLabel(); self.headerInfo.setObjectName("headerInfo")
        self.headerInfo.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.headerInfo.setWordWrap(True)
        layout.addWidget(self.headerInfo)

        section("Orientation")
        row = QHBoxLayout()
        row.addWidget(QLabel("Orient and link scans by"))
        self.transformSelector = QComboBox()
        for label, data in (("sform if coded, else qform", "auto"), ("qform", "qform"), ("sform", "sform"), ("voxel axes (no transform)", "voxel")):
            self.transformSelector.addItem(label, data)
        self.transformSelector.currentIndexChanged.connect(self.transformChoiceChanged)
        self.transformSelector.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        row.addWidget(self.transformSelector, stretch=1)
        layout.addLayout(row)

        # the two matrices, each editable, with its code and quick settings
        self.matrixTables, self.codeSelectors = {}, {}
        for name in ("qform", "sform"):
            section(name)
            table = QTableWidget(4, 4)
            table.horizontalHeader().setVisible(False); table.verticalHeader().setVisible(False)
            table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            table.verticalHeader().setDefaultSectionSize(22)
            table.setFixedHeight(4 * 22 + 4)
            table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            table.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            table.setToolTip(f"The {name}: voxel (column, from 0) to magnet coordinates (mm); edit a value to change it in this viewer")
            table.itemChanged.connect(partial(self.matrixEdited, name))
            layout.addWidget(table)
            self.matrixTables[name] = table
            row = QHBoxLayout()
            row.addWidget(QLabel("Code"))
            code = QComboBox()
            for value, label in XFORM_CODES: code.addItem(label, value)
            code.currentIndexChanged.connect(partial(self.codeChanged, name))
            code.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            row.addWidget(code, stretch=1)
            self.codeSelectors[name] = code
            layout.addLayout(row)
            row = QHBoxLayout()
            other = "sform" if name == "qform" else "qform"
            for text, action, tip in ((f"From {other}", partial(self.setMatrix, name, "copy"), f"Set the {name} to the {other}"),
                                      ("Voxel size", partial(self.setMatrix, name, "voxel"), f"Set the {name} to the voxel sizes on the diagonal"),
                                      ("Reset", partial(self.setMatrix, name, "reset"), f"Set the {name} back to the scan's own")):
                button = QPushButton(text); button.setToolTip(tip); button.clicked.connect(action)
                button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
                row.addWidget(button)
            layout.addLayout(row)

        # adjustments, as mlrVol: swaps and flips relabel the voxel axes; shifts and rotations move the scan in the world
        section("Adjust")
        row = QHBoxLayout()
        row.addWidget(QLabel("Apply to"))
        self.applyChecks = {name: QCheckBox(name) for name in ("qform", "sform")}
        for check in self.applyChecks.values(): check.setChecked(True); row.addWidget(check)
        row.addStretch(1)
        layout.addLayout(row)
        grid = QGridLayout()
        for column, (text, action) in enumerate((("Swap X↔Y", ("swap", 0, 1)), ("Swap X↔Z", ("swap", 0, 2)), ("Swap Y↔Z", ("swap", 1, 2)))):
            button = QPushButton(text); button.clicked.connect(partial(self.adjustTransform, *action)); grid.addWidget(button, 0, column)
            button.setToolTip("Exchange two voxel axes (applied to the checked transforms)")
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        for column, axis in enumerate("XYZ"):
            button = QPushButton(f"Flip {axis}"); button.clicked.connect(partial(self.adjustTransform, "flip", column)); grid.addWidget(button, 1, column)
            button.setToolTip(f"Reverse voxel axis {axis} (applied to the checked transforms)")
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        layout.addLayout(grid)
        self.shiftSpins, self.rotateSpins = [], []
        for title, spins, suffix, tip in (("Shift (mm)", self.shiftSpins, " mm", "Move the scan in magnet coordinates toward R, A, S"),
                                           ("Rotate (°)", self.rotateSpins, "°", "Rotate the scan about its center: about the R (tilt), A (roll) and S (turn) axes")):
            row = QHBoxLayout()
            label = QLabel(title); label.setFixedWidth(78); label.setToolTip(tip)
            row.addWidget(label)
            for letter in "RAS":
                spin = QDoubleSpinBox(); spin.setRange(-360 if suffix == "°" else -1000, 360 if suffix == "°" else 1000); spin.setDecimals(1)
                spin.setPrefix(f"{letter} "); spin.setToolTip(tip)
                spin.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed); spin.setMinimumWidth(60)
                row.addWidget(spin, stretch=2); spins.append(spin)
            apply = QPushButton("Apply"); apply.clicked.connect(partial(self.adjustTransform, "shift" if suffix == " mm" else "rotate"))
            apply.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed); row.setStretchFactor(apply, 1)
            row.addWidget(apply, stretch=1)
            layout.addLayout(row)
        note("Swaps and flips change which way the voxel axes point (the image is redrawn in its new orientation). "
             "Shifts and rotations move the scan in magnet coordinates, which changes how it lines up with the other scans (choose one as the Overlay in the top bar to check). "
             "Changes stay in this viewer; nothing is saved to the scan.")

        row = QHBoxLayout()
        copy = QPushButton("Copy matrices"); copy.setToolTip("Copy the qform and sform to the clipboard as Python"); copy.clicked.connect(self.copyMatrices)
        printButton = QPushButton("Print header"); printButton.setToolTip("Print the header to the console"); printButton.clicked.connect(self.printHeader)
        row.addWidget(copy); row.addWidget(printButton); row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        panel.setWidget(contents)
        return panel

    # =====================================================================
    def refreshHeader(self):
        """Show the shown scan's header in the panel."""
        vol = self.vol
        voxelAxis, direction, obliquity = vol.orientation()
        lines = [f"<b>{vol.name}</b>"]
        if vol.stageLabel():
            removed = len(vol.discarded) if vol.discarded and not vol.includeDiscarded else 0
            lines.append(f"Data        {html.escape(vol.stageLabel())}" + (f" ({removed} removed volume{'s' if removed != 1 else ''} left out)" if removed else ""))
        if vol.path:
            parts = [("\u200b".join(part[i:i + 24] for i in range(0, len(part), 24))) for part in str(vol.path).split("/")]
            lines.append("<span style='color:#9aa0a6'>" + "/\u200b".join(parts) + "</span>")
        size = " × ".join(str(n) for n in vol.shape3)
        lines.append(f"Size        {size}" + (f" × {vol.nFrames} frames" if vol.nFrames > 1 else ""))
        lines.append("Voxel size  " + " × ".join(f"{z:.4g}" for z in vol.zooms) + " mm")
        if vol.trSeconds: lines.append(f"TR          {vol.trSeconds:.4g} s")
        if vol.details.get("dataType"): lines.append(f"Data type   {vol.details['dataType']}")
        lines.append(f"Orientation {vol.orientationString()}  (from the {vol.transform()[1]})")
        for k in range(3):
            worldAxis = voxelAxis.index(k)
            fromEnd, toEnd = WORLD_LETTERS[worldAxis] if direction[worldAxis] > 0 else WORLD_LETTERS[worldAxis][::-1]
            names = {"L": "left", "R": "right", "P": "posterior", "A": "anterior", "I": "inferior", "S": "superior"}
            tilt = f", {obliquity[worldAxis]:.0f}° oblique" if obliquity[worldAxis] >= 1 else ""
            lines.append(f"  axis {'XYZ'[k]}   {names[fromEnd]} → {names[toEnd]}{tilt}")
        self.headerInfo.setText("<br>".join(line.replace("  ", "&nbsp;&nbsp;") for line in lines))
        self.headerInfo.setToolTip(str(vol.path or ""))
        with QSignalBlocker(self.transformSelector): self.transformSelector.setCurrentIndex(self.transformSelector.findData(vol.useTransform))
        for name in ("qform", "sform"):
            matrix = getattr(vol, name)
            table = self.matrixTables[name]
            with QSignalBlocker(table):
                for r in range(4):
                    for c in range(4):
                        text = "" if matrix is None else f"{matrix[r, c]:.6g}"
                        item = QTableWidgetItem(text)
                        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                        if r == 3: item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                        table.setItem(r, c, item)
            with QSignalBlocker(self.codeSelectors[name]):
                self.codeSelectors[name].setCurrentIndex(max(self.codeSelectors[name].findData(getattr(vol, f"{name}Code")), 0))

    # =====================================================================
    def transformsChanged(self, *, keepWorld=False):
        """After a header edit: recompute the orientation, keep the cursor voxel (or world point), and redraw."""
        self.vol.transformsChanged()
        if keepWorld: self.cursor = self.vol.worldToVoxel(self.world)
        else: self.world = self.vol.voxelToWorld(self.cursor)
        self.refreshHeader()
        self.refreshSeriesTitle()
        self.updateControls()
        self.render()

    # =====================================================================
    def transformChoiceChanged(self, index):
        self.vol.useTransform = self.transformSelector.itemData(index)
        self.transformsChanged()

    # =====================================================================
    def matrixEdited(self, name, item):
        vol = self.vol
        try:
            value = float(item.text())
        except ValueError:
            self.refreshHeader()
            return
        matrix = np.array(getattr(vol, name) if getattr(vol, name) is not None else np.diag(list(vol.zooms) + [1.0]), dtype=float)
        matrix[item.row(), item.column()] = value
        setattr(vol, name, matrix)
        self.transformsChanged()

    # =====================================================================
    def codeChanged(self, name, index):
        setattr(self.vol, f"{name}Code", int(self.codeSelectors[name].itemData(index)))
        self.transformsChanged()

    # =====================================================================
    def setMatrix(self, name, how):
        """Set the qform or sform: from the other one, to the voxel sizes, or back to the scan's own."""
        vol = self.vol
        other = "sform" if name == "qform" else "qform"
        if how == "copy":
            if getattr(vol, other) is None: return
            setattr(vol, name, np.array(getattr(vol, other))); setattr(vol, f"{name}Code", getattr(vol, f"{other}Code"))
        elif how == "voxel":
            setattr(vol, name, np.diag(list(vol.zooms) + [1.0]))
        else:
            qform, sform, qformCode, sformCode = vol.original
            original = {"qform": (qform, qformCode), "sform": (sform, sformCode)}[name]
            setattr(vol, name, None if original[0] is None else np.array(original[0])); setattr(vol, f"{name}Code", original[1])
        self.transformsChanged()

    # =====================================================================
    def adjustTransform(self, operation, *args):
        """Adjust the checked transforms of the shown scan: swap or flip voxel axes, or shift or rotate the scan in the world."""
        vol = self.vol
        if operation == "swap":
            a, b = args
            change = np.eye(4); change[:, [a, b]] = change[:, [b, a]]
            right, left = change, None
        elif operation == "flip":
            (a,) = args
            change = np.eye(4); change[a, a] = -1; change[a, 3] = vol.shape3[a] - 1
            right, left = change, None
        elif operation == "shift":
            left, right = np.eye(4), None
            left[:3, 3] = [spin.value() for spin in self.shiftSpins]
        else:
            # rotate about the scan's center in the world, about R, then A, then S
            rx, ry, rz = (math.radians(spin.value()) for spin in self.rotateSpins)
            rotX = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
            rotY = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
            rotZ = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
            center = vol.voxelToWorld([(n - 1) / 2 for n in vol.shape3])
            left = np.eye(4); left[:3, :3] = rotZ @ rotY @ rotX
            left[:3, 3] = center - left[:3, :3] @ center
            right = None
        changed = False
        for name, check in self.applyChecks.items():
            matrix = getattr(vol, name)
            if not check.isChecked() or matrix is None: continue
            if left is not None: matrix = left @ matrix
            if right is not None: matrix = matrix @ right
            setattr(vol, name, matrix)
            changed = True
        if not changed:
            self.message = "Check qform or sform (one the scan has) to adjust"
            self.updateInfo()
            return
        for spin in self.shiftSpins + self.rotateSpins:
            with QSignalBlocker(spin): spin.setValue(0)
        # swaps and flips keep the cursor on its voxel; shifts and rotations keep it on its voxel too (the scan moves under the world point)
        self.transformsChanged()

    # =====================================================================
    def matricesText(self):
        vol = self.vol

        def text(matrix):
            if matrix is None: return "None"
            rows = ",\n    ".join("[" + ", ".join(f"{value:.6g}" for value in row) + "]" for row in matrix)
            return f"np.array([\n    {rows}])"
        return f"# {vol.name}\nqform = {text(vol.qform)}  # code {vol.qformCode}\nsform = {text(vol.sform)}  # code {vol.sformCode}\n"

    # =====================================================================
    def copyMatrices(self):
        QApplication.clipboard().setText(self.matricesText())
        self.message = "Copied the qform and sform"
        self.updateInfo()

    # =====================================================================
    def printHeader(self):
        """Print the shown scan's header (as mlrVol's Display header)."""
        vol = self.vol
        pglMessages.printHeader(f"{vol.name}")
        if vol.stageLabel(): print(f"  Data        : {vol.stageLabel()}")
        if vol.path: print(f"  File        : {vol.path}")
        print(f"  Size        : {' x '.join(str(n) for n in vol.shape3)}" + (f" x {vol.nFrames} frames" if vol.nFrames > 1 else ""))
        print(f"  Voxel size  : {' x '.join(f'{z:.4g}' for z in vol.zooms)} mm")
        if vol.trSeconds: print(f"  TR          : {vol.trSeconds:.4g} s")
        print(f"  Orientation : {vol.orientationString()} (from the {vol.transform()[1]})")
        print(self.matricesText())
        pglMessages.printHeader()


if __name__ == "__main__":
    # python -m pgl.pglVolumeViewer --file a.nii [--name A] [--source a.nii.gz] --file b.nii ... [--title T]
    # (each --name and --source applies to the --file before it), or just file names
    import argparse, faulthandler, sys
    faulthandler.enable()
    parser = argparse.ArgumentParser(description="PGL volume viewer")
    parser.add_argument("paths", nargs="*", help="NIfTI files")
    parser.add_argument("--file", action="append", default=[])
    parser.add_argument("--name", action="append", default=[])
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--transforms", action="append", default=[], help="JSON qform and sform for the --file before it (null for the file's own)")
    parser.add_argument("--spaces", action="append", default=[], help="JSON transforms from the --file before it to named spaces, e.g. {\"canonical\": [[...]]}")
    parser.add_argument("--rois", help="ROIs to offer, saved by pglVolumeViewer._writeROIs (the file is removed once read)")
    parser.add_argument("--surfaces", help="Surfaces to offer, saved by pglVolumeViewer._writeSurfaces (the file is removed once read)")
    parser.add_argument("--overlays", help="The products' maps to offer as overlays, saved by pglVolumeViewer._writeOverlays (the file is removed once read)")
    parser.add_argument("--title")
    parser.add_argument("--choose-overlay", help="The key (product ID/role) of the overlay to draw as it opens")
    parser.add_argument("--choose-rois", help="JSON list of the ROIs (group.name) to draw as it opens")
    parser.add_argument("--no-remember", action="store_true", help="Do not save the viewer's settings when it is closed")
    parser.add_argument("--items", help="A session's scans to view, saved by pglVolumeViewer._writeItems (the file is removed once read)")
    arguments = parser.parse_args()
    files = arguments.paths + arguments.file
    if not files and not arguments.items: parser.error("no files to view")
    names = [_stripNifti(Path(file).name) for file in arguments.paths] + (arguments.name or [_stripNifti(Path(file).name) for file in arguments.file])
    sources = list(arguments.paths) + (arguments.source or list(arguments.file))
    if not (len(names) == len(sources) == len(files)): parser.error("give a --name and --source for every --file, or none")
    import json
    transforms = [None] * len(arguments.paths) + ([json.loads(text) for text in arguments.transforms] or [None] * len(arguments.file))
    if len(transforms) != len(files): parser.error("give --transforms for every --file, or none")
    spaces = [None] * len(arguments.paths) + ([json.loads(text) for text in arguments.spaces] or [None] * len(arguments.file))
    if len(spaces) != len(files): parser.error("give --spaces for every --file, or none")
    app = QApplication(sys.argv)
    try:
        volumes = [_pglViewerVolume.fromFile(file, name=name, sourcePath=source, transforms=transform, spaces=space) for file, name, source, transform, space in zip(files, names, sources, transforms, spaces)]
        if arguments.items:
            volumes += [_pglViewerVolume.fromItem(item) for item in pglVolumeViewer._readItems(arguments.items)]
            Path(arguments.items).unlink(missing_ok=True)
        rois = None
        if arguments.rois:
            rois = pglVolumeViewer._readROIs(arguments.rois)
            Path(arguments.rois).unlink(missing_ok=True)
        surfaces = None
        if arguments.surfaces:
            surfaces = pglVolumeViewer._readSurfaces(arguments.surfaces)
            Path(arguments.surfaces).unlink(missing_ok=True)
        overlays = None
        if arguments.overlays:
            overlays = pglVolumeViewer._readOverlays(arguments.overlays)
            Path(arguments.overlays).unlink(missing_ok=True)
    except Exception as error:
        pglMessages.warning(f"Volume viewer could not read the images: {pglMessages.formatError(error)}")
        sys.exit(1)
    viewer = pglVolumeViewer.open(volumes, title=arguments.title, rois=rois, surfaces=surfaces, overlays=overlays, chooseOverlay=arguments.choose_overlay,
                                  chooseROIs=None if arguments.choose_rois is None else json.loads(arguments.choose_rois), remember=not arguments.no_remember)
    # queued: quitting from within closing the window on Cmd-Q would end the process at once (as in the database viewer)
    viewer.finished.connect(app.quit, Qt.QueuedConnection)
    sys.exit(app.exec())
