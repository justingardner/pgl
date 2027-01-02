################################################################
#   filename: pglMRI.py
#    purpose: Class for holding mri data used by pglSession
#         by: JLG
#       date: Oct 31, 2026
################################################################

#############
# Import modules
#############
from .pglActionProgress import actionProgress, operationProgress, currentProgress, progressCall, statusOutput, noProgressBar, daskProgress
from copy import deepcopy
from pathlib import Path
import re
from uuid import uuid4
import numpy as np
from traitlets import Any, Dict, Instance, List, Unicode, observe, validate

from .pglPipeline import pglActionable
from .pglSettings import pglTraitSettings
from .pglData import pglDataMatrix
from .pglMessages import pglMessages, pglHelp

################################################################
# MRI filesystem backing
################################################################
class pglMRIFileBacking:
    """Deferred MRI source on a caller-owned fsspec filesystem.

    Construction stores references only: no stat, connection, or payload read.

    Supports ordinary local/remote fsspec filesystems and the database's
    pglCheckpointFilesystem. The filesystem must remain available while
    deferred readers depend on it.

    expectedIdentity optionally records the expected SHA-256 and byte count.
    This class validates that record but does not independently verify bytes.
    Materialization/export will enforce it while streaming the source.

    pglCheckpointFilesystem additionally performs its existing verification
    when a file is opened.

    This runtime object must not be included in serialized scan metadata.
    """

    def __init__(self, filesystem, path, *, expectedIdentity=None):
        from fsspec import AbstractFileSystem

        if not isinstance(filesystem, AbstractFileSystem):
            raise TypeError("MRI backing requires an fsspec filesystem.")

        if not isinstance(path, str) or not path.strip():
            raise ValueError("MRI backing path must be a nonblank string.")

        if "\x00" in path:
            raise ValueError("MRI backing path must not contain NUL.")

        # Store immutable identity components rather than retaining a mutable
        # caller dictionary. No filesystem access occurs during validation.
        self._sha256 = None
        self._sizeBytes = None

        if expectedIdentity is not None:
            import re

            if (
                not isinstance(expectedIdentity, dict)
                or set(expectedIdentity) != {"sha256", "size_bytes"}
            ):
                raise ValueError(
                    "MRI identity must contain exactly sha256 and size_bytes."
                )

            digest = expectedIdentity["sha256"]
            size = expectedIdentity["size_bytes"]

            if (
                not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            ):
                raise ValueError("MRI SHA-256 must be 64 lowercase hex characters.")

            if type(size) is not int or not 0 <= size <= 9223372036854775807:
                raise ValueError("MRI byte count must be a nonnegative bigint.")

            self._sha256 = digest
            self._sizeBytes = size

        self.fs = filesystem
        self.path = path

    @property
    def expectedIdentity(self):
        """Return an independent identity record, or None if not established."""
        if self._sha256 is None: return None
        return {"sha256": self._sha256, "size_bytes": self._sizeBytes}

    def open(self):
        """Open a binary source stream; the caller must close the stream.

        No SQL connection is needed. Database sources use the checkpoint
        filesystem's retained payload-access context.

        Does not close the underlying filesystem, which belongs to its owner.
        Read, authentication, and integrity failures propagate to the caller.
        """
        return self.fs.open(self.path, "rb")
    
    def materialize(self, cacheDirectory):
        """Return a verified local NIfTI path, streaming into cache if needed.

        Does not load image headers or voxel arrays.

        With an expected identity:
            Verify and reuse an existing cached copy, or download and check
            source bytes against that identity.

        Without an expected identity:
            Read the source and establish its identity for this call.
            Does not mutate the backing's expectedIdentity.

        Cache files must remain unchanged and available while image readers
        use them. The cache directory must be trusted and caller-owned.

        Progress is synchronous. Failed transfers clean up private staging.
        Published cache files are never silently overwritten or repaired.

        The underlying filesystem remains caller-owned and is not closed.
        """
        import hashlib
        import os
        import tempfile
        from pathlib import Path

        from .pglProgress import pglProgress

        cacheText = os.fspath(cacheDirectory)
        if (
            not isinstance(cacheText, str)
            or not cacheText.strip()
            or "://" in cacheText
            or "::" in cacheText
            or any(character in cacheText for character in ("\x00", "\n", "\r"))
        ):
            raise ValueError("cacheDirectory must be an ordinary local path.")

        # A database file: its verified copy in the session cache (downloaded
        # if needed, written and hashed once), or in place in local storage.
        localFile = getattr(self.fs, "localFile", None)
        if callable(localFile):
            record = self.fs._payloads.get(self.fs._logicalPath(self.path))
            if record is not None and self.expectedIdentity not in (None, {"sha256": record["sha256"], "size_bytes": record["size_bytes"]}):
                raise ValueError("MRI source identity does not match its checkpoint record.")
            try:
                return Path(localFile(self.path))
            except ValueError:
                pass  # no session cache: keep a copy below

        # Cache filenames retain the format extension required by NiBabel.
        # Source labels and remote paths never become local directory paths.
        lowerPath = self.path.lower()
        if lowerPath.endswith(".nii.gz"):
            filename = "image.nii.gz"
        elif lowerPath.endswith(".nii"):
            filename = "image.nii"
        else:
            raise ValueError("MRI materialization supports .nii and .nii.gz.")

        # files that are not from a database (e.g. Flywheel sources) are kept by their identity
        cacheRoot = Path(cacheText).expanduser().resolve() / "localFiles" / "mri"
        expected = self.expectedIdentity

        def cachePath(identity):
            return cacheRoot / f"{identity['sha256']}-{identity['size_bytes']}" / filename

        def verifyFile(path, identity, progress):
            """Hash actual cached bytes, without accepting leaf symlinks."""
            import stat

            if path.parent.is_symlink() or path.is_symlink():
                raise ValueError("MRI cache files/directories must not be symlinks.")

            digest = hashlib.sha256()
            size = 0
            progress(0, "Verifying cached NIfTI")

            with path.open("rb") as source:
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    raise ValueError("MRI cache payload must be a regular file.")

                while True:
                    block = source.read(1024 * 1024)
                    if not block: break
                    size += len(block)

                    if size > identity["size_bytes"]:
                        raise ValueError("MRI cache payload exceeds its recorded size.")

                    digest.update(block)
                    progress(
                        size / max(identity["size_bytes"], 1),
                        f"Verifying cached NIfTI — {size:,} / "
                        f"{identity['size_bytes']:,} bytes",
                    )

            actual = {"sha256": digest.hexdigest(), "size_bytes": size}
            if actual != identity:
                raise ValueError("MRI cache integrity mismatch.")

            return path

        with pglProgress("Preparing local MRI file") as progress:
            if expected is not None:
                target = cachePath(expected)

                if os.path.lexists(target):
                    verifyFile(target, expected, progress)
                    progress.finish("Verified cached MRI file")
                    return target

            cacheRoot.mkdir(parents=True, exist_ok=True)

            # TemporaryDirectory removes partial bytes on failure or interrupt.
            # Publish only after source hashing and local read-back agree.
            with tempfile.TemporaryDirectory(
                prefix=".building-",
                dir=str(cacheRoot),
            ) as temporary:
                stagedFile = Path(temporary) / filename
                digest = hashlib.sha256()
                size = 0
                transferProgress = progress.section(0, 0.8)
                transferProgress(0, "Opening MRI source")

                # A checkpoint filesystem may verify/spool its payload before
                # returning this stream. That work retains its existing policy.
                with self.open() as source, stagedFile.open("xb") as targetFile:
                    while True:
                        block = source.read(1024 * 1024)
                        if not block: break

                        size += len(block)
                        if expected is not None and size > expected["size_bytes"]:
                            raise ValueError("MRI source exceeds its expected size.")

                        digest.update(block)
                        if targetFile.write(block) != len(block):
                            raise OSError("Incomplete MRI cache write.")

                        if expected is None:
                            transferProgress(
                                None,
                                f"Reading MRI source — {size:,} bytes",
                            )
                        else:
                            transferProgress(
                                size / max(expected["size_bytes"], 1),
                                f"Reading MRI source — {size:,} / "
                                f"{expected['size_bytes']:,} bytes",
                            )

                    targetFile.flush()
                    os.fsync(targetFile.fileno())

                actual = {"sha256": digest.hexdigest(), "size_bytes": size}
                if expected is not None and actual != expected:
                    raise ValueError("MRI source integrity mismatch.")

                transferProgress(1, "MRI source read")
                verifyFile(stagedFile, actual, progress.section(0.8, 0.98))
                target = cachePath(actual)

                if target.parent.is_symlink():
                    raise ValueError("MRI cache directory must not be a symlink.")

                target.parent.mkdir(parents=True, exist_ok=True)

                # An atomic hard link publishes the completed staging file
                # without overwriting another process's cached copy.
                # Both paths are on the same cache filesystem.
                try:
                    os.link(stagedFile, target)
                except FileExistsError:
                    verifyFile(target, actual, progress.section(0.98, 0.99))

            # Staging has been cleaned up. The published link retains the data.
            progress.finish("Verified local MRI file ready")
            return target

################################################################
# NIfTI header snapshots
################################################################
class pglMRINiftiMetadata:
    """Extract original on-disk NIfTI metadata without reading voxel arrays.

    Supports single-file NIfTI-1 and NIfTI-2, compressed or uncompressed.

    Human-readable fields accompany exact encoded header/extension bytes.
    Nonfinite numbers and byte strings use explicit JSON-safe representations.

    This helper does not modify an image, attach metadata, or publish files.
    """

    @staticmethod
    def _encodeValue(value):
        """Convert header values to JSON-safe representations without NaNs."""
        import base64
        import math
        import numpy as np

        if isinstance(value, np.ndarray):
            return pglMRINiftiMetadata._encodeValue(value.tolist())

        if isinstance(value, np.generic):
            return pglMRINiftiMetadata._encodeValue(value.item())

        if isinstance(value, bytes):
            return {
                "encoding": "base64",
                "data": base64.b64encode(value).decode("ascii"),
            }

        if isinstance(value, (list, tuple)):
            return [pglMRINiftiMetadata._encodeValue(item) for item in value]

        if isinstance(value, float) and not math.isfinite(value):
            label = "nan" if math.isnan(value) else ("+inf" if value > 0 else "-inf")
            return {"encoding": "nonfinite", "value": label}

        if value is None or isinstance(value, (str, bool, int, float)):
            return value

        raise TypeError(f"Unsupported NIfTI header value: {type(value).__name__}")

    # ========================================================================
    @classmethod
    def withSform(cls, snapshot, sform, code):
        """A copy of a header snapshot with a new sform (4×4, in the header's spatial units) and sform_code.

        The header is rebuilt from the snapshot's header bytes and changed
        there (NiBabel set_sform), and its fields, transforms and bytes are
        all read back from it, so they agree. The qform is unchanged.
        """
        import base64

        import nibabel as nib

        if type(snapshot) is not dict or type(snapshot.get("transforms")) is not dict or type(snapshot.get("fields")) is not dict:
            raise ValueError("A NIfTI header snapshot is required.")
        headerKey = "workingHeader" if "workingHeader" in snapshot else "raw"
        encoded = (snapshot.get(headerKey) or {}).get("header")
        if not encoded: raise ValueError("The header snapshot has no header bytes to change.")
        headerType = nib.Nifti1Header if snapshot.get("niftiVersion", 1) == 1 else nib.Nifti2Header
        header = headerType(base64.b64decode(encoded))
        header.set_sform(None if not code else np.asarray(sform, dtype=float), code=int(code))

        updated = deepcopy(snapshot)
        updated["fields"] = {name: cls._encodeValue(header[name]) for name in header.keys()}
        updated["transforms"].update({
            "sform": cls._encodeValue(header.get_sform()),
            "sform_code": int(header["sform_code"]),
            "selectedAffine": cls._encodeValue(header.get_best_affine()),
        })
        updated["transforms"].pop("imageAffine", None)
        updated[headerKey] = {**updated[headerKey], "header": base64.b64encode(header.binaryblock).decode("ascii")}
        return updated

    # ========================================================================
    @staticmethod
    def _originalSnapshotsMatch(saved, reconstructed):
        """Compare original headers while allowing roundoff in quaternion calculations."""
        from math import isclose

        if saved == reconstructed: return True
        if type(saved) is not dict or type(saved.get("transforms")) is not dict: return False

        savedTransforms = dict(saved["transforms"])
        transforms = reconstructed["transforms"]
        calculatedMatrices = ["qform"]
        if transforms["sform_code"] == 0 and transforms["qform_code"] != 0:
            calculatedMatrices.append("selectedAffine")

        for name in calculatedMatrices:
            savedMatrix, matrix = savedTransforms.get(name), transforms[name]
            if type(savedMatrix) is not list or len(savedMatrix) != len(matrix): return False
            for rowIndex, (savedRow, row) in enumerate(zip(savedMatrix, matrix)):
                if type(savedRow) is not list or len(savedRow) != len(row): return False
                for columnIndex, (savedValue, value) in enumerate(zip(savedRow, row)):
                    if savedValue == value: continue
                    # Translation and the homogeneous row are copied exactly.
                    if rowIndex >= 3 or columnIndex >= 3: return False
                    if type(savedValue) not in (float, int) or type(value) not in (float, int): return False
                    if not isclose(savedValue, value, rel_tol=1e-12, abs_tol=1e-12): return False

            # The final comparison still checks the raw bytes, decoded
            # fields, extensions, sform, and transform selection exactly.
            savedTransforms[name] = matrix

        return {**saved, "transforms": savedTransforms} == reconstructed

    # ========================================================================
    @classmethod
    def read(cls, filename, *, maxHeaderBytes=16 * 1024 * 1024):
        """Read a complete original header snapshot from a local NIfTI.

        Reads only the header region preceding voxel data. Does not construct
        or load a voxel array.

        Raw header bytes preserve exact stored fields, including string
        padding and original scaling. Extension payloads include their padding.

        maxHeaderBytes bounds the entire uncompressed pre-voxel region.
        Larger headers are rejected rather than partially captured.

        Invalid files and unsupported encodings raise: these are source-data
        errors, not expected user-interface refusals.
        """
        import base64
        import gzip
        import json
        import struct
        from pathlib import Path

        import nibabel as nib
        import numpy as np

        if type(maxHeaderBytes) is not int or maxHeaderBytes < 544:
            raise ValueError("maxHeaderBytes must be an integer of at least 544.")

        path = Path(filename).expanduser().absolute()
        lowerName = path.name.lower()

        if not lowerName.endswith((".nii", ".nii.gz")):
            raise ValueError("Header snapshots require a .nii or .nii.gz file.")

        opener = gzip.open if lowerName.endswith(".gz") else open

        def encodeBytes(content):
            return base64.b64encode(content).decode("ascii")

        with opener(path, "rb") as source:
            firstBytes = source.read(4)
            if len(firstBytes) != 4:
                raise ValueError("Truncated NIfTI header.")

            # sizeof_hdr identifies both the header version and byte order.
            headerSize = None
            endian = None

            for candidate in ("<", ">"):
                size = struct.unpack(candidate + "i", firstBytes)[0]
                if size in (348, 540):
                    headerSize, endian = size, candidate
                    break

            if headerSize is None:
                raise ValueError("Unrecognized NIfTI header size or byte order.")

            headerBytes = firstBytes + source.read(headerSize - 4)
            if len(headerBytes) != headerSize:
                raise ValueError("Truncated NIfTI header.")

            headerClass = nib.Nifti1Header if headerSize == 348 else nib.Nifti2Header

            # Do not let header checking normalize the original stored values.
            # Structural validation below rejects unsupported files explicitly.
            header = headerClass(
                binaryblock=headerBytes,
                endianness=endian,
                check=False,
            )

            # NIfTI-1 stores magic at bytes 344–347.
            # NIfTI-2 stores magic plus its separate EOL check at bytes 4–11.
            # Inspect original bytes, not NumPy string-field conversions.
            signature = headerBytes[344:348] if headerSize == 348 else headerBytes[4:12]
            expectedSignature = b"n+1\x00" if headerSize == 348 else b"n+2\x00\r\n\x1a\n"
            if signature != expectedSignature:
                raise ValueError("Expected a single-file NIfTI image.")
            
            offsetValue = header["vox_offset"].item()
            if (
                not np.isfinite(offsetValue)
                or offsetValue != int(offsetValue)
                or not headerSize + 4 <= offsetValue <= maxHeaderBytes
            ):
                raise ValueError(
                    "Invalid NIfTI voxel offset or header region exceeds "
                    "maxHeaderBytes."
                )

            voxelOffset = int(offsetValue)
            remaining = source.read(voxelOffset - headerSize)
            if len(remaining) != voxelOffset - headerSize:
                raise ValueError("Truncated NIfTI extension/header region.")

        extensionFlag = remaining[:4]
        extensionArea = remaining[4:]
        extensions = []

        if extensionFlag[0] != 0:
            position = 0

            while position < len(extensionArea):
                tail = extensionArea[position:]

                # Preserve otherwise unused alignment bytes separately below.
                if not any(tail): break

                if len(tail) < 8:
                    raise ValueError("Truncated NIfTI extension record.")

                size, code = struct.unpack(endian + "ii", tail[:8])
                if size < 16 or size % 16 or size > len(tail):
                    raise ValueError("Invalid NIfTI extension size.")

                extensions.append({
                    "size": size,
                    "code": code,
                    "payloadEncoding": "base64",
                    "payload": encodeBytes(tail[8:size]),
                })
                position += size

        # These matrices are interpretations of stored fields. The exact
        # original fields and binary bytes remain separately available.
        # A zero transform code means unspecified, not a valid coded transform.
        qformCode = int(header["qform_code"])
        sformCode = int(header["sform_code"])

        snapshot = {
            "version": 1,
            "niftiVersion": 1 if headerSize == 348 else 2,
            "byteOrder": "little" if endian == "<" else "big",
            "fields": {
                name: cls._encodeValue(header[name])
                for name in header.keys()
            },
            "transforms": {
                "qform": cls._encodeValue(header.get_qform()),
                "qform_code": qformCode,
                "sform": cls._encodeValue(header.get_sform()),
                "sform_code": sformCode,
                "selectedAffine": cls._encodeValue(header.get_best_affine()),
                "selectedAffinePolicy": "NiBabel get_best_affine",
            },
            "extensions": extensions,
            "raw": {
                "encoding": "base64",
                "header": encodeBytes(headerBytes),
                "extensionFlag": encodeBytes(extensionFlag),
                "extensionArea": encodeBytes(extensionArea),
            },
        }

        # Explicitly verify compatibility with our strict metadata JSON policy.
        json.dumps(snapshot, allow_nan=False)
        return snapshot
    
    @classmethod
    def fromData(cls, data):
        """Snapshot a working NiBabel image without reading voxel values.

        Unlike read(), this describes in-memory state, not original file bytes.

        Records:
            Every current header field.
            Header-derived qform, sform, and preferred affine.
            The image object's actual affine separately.
            Data-proxy scaling, when a proxy is present.
            Current extensions serialized using NiBabel's extension writer.

        The image affine and header-derived affine can differ after direct
        edits. Record both rather than silently reconciling them.

        Does not call update_header(), get_fdata(), or convert the data proxy
        to an array. Does not mutate the supplied image.
        """
        import base64
        import json
        import struct
        import sys
        from io import BytesIO

        import nibabel as nib

        if not isinstance(data, (nib.Nifti1Image, nib.Nifti2Image)):
            raise TypeError("Expected a single-file NiBabel NIfTI image.")

        header = data.header
        endian = header.endianness
        nativeEndian = "<" if sys.byteorder == "little" else ">"
        extensions = []

        # Extensions may contain edited structured contents. Serialize their
        # current representation, not stale original on-disk payload bytes.
        for extension in header.extensions:
            buffer = BytesIO()
            extension.write_to(buffer, byteswap=endian != nativeEndian)
            content = buffer.getvalue()

            if len(content) < 8:
                raise ValueError("Invalid serialized NIfTI extension.")

            size, code = struct.unpack(endian + "ii", content[:8])
            if size != len(content) or size < 16 or size % 16:
                raise ValueError("Invalid serialized NIfTI extension size.")

            extensions.append({
                "size": size,
                "code": code,
                "payloadEncoding": "base64",
                "payload": base64.b64encode(content[8:]).decode("ascii"),
            })

        # Inspect proxy metadata only. Never access its numerical contents.
        dataObject = data.dataobj
        isProxy = bool(nib.is_proxy(dataObject))
        proxyScaling = None

        if isProxy:
            proxyScaling = {
                "slope": cls._encodeValue(dataObject.slope),
                "intercept": cls._encodeValue(dataObject.inter),
            }

        snapshot = {
            "version": 1,
            "snapshotKind": "workingImage",
            "niftiVersion": 2 if isinstance(header, nib.Nifti2Header) else 1,
            "byteOrder": "little" if endian == "<" else "big",
            "fields": {
                name: cls._encodeValue(header[name])
                for name in header.keys()
            },
            "transforms": {
                "qform": cls._encodeValue(header.get_qform()),
                "qform_code": int(header["qform_code"]),
                "sform": cls._encodeValue(header.get_sform()),
                "sform_code": int(header["sform_code"]),
                "selectedAffine": cls._encodeValue(header.get_best_affine()),
                "selectedAffinePolicy": "NiBabel header.get_best_affine",
                "imageAffine": cls._encodeValue(data.affine),
            },
            "dataRepresentation": {
                "shape": cls._encodeValue(data.shape),
                "isProxy": isProxy,
                "proxyScaling": proxyScaling,
            },
            "extensions": extensions,
            "workingHeader": {
                "encoding": "base64",
                "header": base64.b64encode(header.binaryblock).decode("ascii"),
                "description": (
                    "Current in-memory header bytes, not an original file "
                    "header or a prediction of bytes produced by saving."
                ),
            },
        }

        # Do not permit accidental NaN literals or unsupported objects.
        json.dumps(snapshot, allow_nan=False)
        return snapshot
    
    @classmethod
    def readBacking(cls, backing, *, maxHeaderBytes=16 * 1024 * 1024):
        """Extract original header metadata from a deferred filesystem source.

        Reads the header region without materializing the complete NIfTI or
        constructing a NiBabel image/data proxy.

        A small temporary uncompressed header file lets us reuse the tested
        read() parser. It is deleted before returning.

        For compressed sources, gzip may read ahead beyond the header.
        A checkpoint filesystem may independently verify/spool the entire file
        when opened; this helper does not bypass that filesystem policy.

        This is not full-payload verification. Acquisition export must still
        hash and verify the complete source independently. Callers must keep
        sources unchanged across header extraction and payload export.

        Does not mutate scan metadata or close the caller-owned filesystem.
        Malformed headers and source read failures propagate.
        """
        import gzip
        import math
        import struct
        from contextlib import ExitStack
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import nibabel as nib

        if not isinstance(backing, pglMRIFileBacking):
            raise TypeError("Header extraction requires a pglMRIFileBacking.")

        if type(maxHeaderBytes) is not int or maxHeaderBytes < 544:
            raise ValueError("maxHeaderBytes must be an integer of at least 544.")

        lowerPath = backing.path.lower()
        if not lowerPath.endswith((".nii", ".nii.gz")):
            raise ValueError("Header extraction requires a .nii or .nii.gz source.")

        def readExactly(source, count):
            """Handle streams that return fewer bytes than requested."""
            chunks = []
            remaining = count

            while remaining:
                block = source.read(remaining)
                if not block:
                    raise ValueError("Truncated NIfTI header region.")

                chunks.append(block)
                remaining -= len(block)

            return b"".join(chunks)

        with ExitStack() as resources:
            source = resources.enter_context(backing.open())

            if lowerPath.endswith(".nii.gz"):
                source = resources.enter_context(
                    gzip.GzipFile(fileobj=source, mode="rb")
                )

            firstBytes = readExactly(source, 4)
            headerSize = None
            endian = None

            for candidate in ("<", ">"):
                size = struct.unpack(candidate + "i", firstBytes)[0]
                if size in (348, 540):
                    headerSize, endian = size, candidate
                    break

            if headerSize is None:
                raise ValueError("Unrecognized NIfTI header size or byte order.")

            headerBytes = firstBytes + readExactly(source, headerSize - 4)
            headerClass = nib.Nifti1Header if headerSize == 348 else nib.Nifti2Header
            header = headerClass(
                binaryblock=headerBytes,
                endianness=endian,
                check=False,
            )

            # Reject paired-file NIfTI before interpreting its voxel offset.
            # NIfTI-2's signature spans both magic and the EOL-check field.
            signature = headerBytes[344:348] if headerSize == 348 else headerBytes[4:12]
            expectedSignature = b"n+1\x00" if headerSize == 348 else b"n+2\x00\r\n\x1a\n"
            if signature != expectedSignature:
                raise ValueError("Expected a single-file NIfTI image.")

            offset = header["vox_offset"].item()
            if (
                not math.isfinite(offset)
                or offset != int(offset)
                or not headerSize + 4 <= offset <= maxHeaderBytes
            ):
                raise ValueError(
                    "Invalid NIfTI voxel offset or header region exceeds "
                    "maxHeaderBytes."
                )

            # Never request the voxel region. The bounded temporary file below
            # contains exactly the uncompressed bytes preceding voxel data.
            remainingBytes = readExactly(source, int(offset) - headerSize)

        # The existing parser reads only the pre-voxel region, so this header-
        # only file is sufficient. Do not attempt nib.load() on this file.
        with TemporaryDirectory(prefix="pgl-mri-header-") as temporary:
            headerPath = Path(temporary) / "header.nii"

            with headerPath.open("xb") as target:
                for block in (headerBytes, remainingBytes):
                    if target.write(block) != len(block):
                        raise OSError("Incomplete temporary NIfTI header write.")

            return cls.read(headerPath, maxHeaderBytes=maxHeaderBytes)

################################################################
# A transform between two spaces, as getTransform gives it
################################################################
class pglTransform(np.ndarray):
    """A 4×4 transform between two spaces, as session.mri.getTransform (and scan.getTransform, roi.getTransform) give it.

    It is a numpy array, so it is used as one (xform @ [x, y, z, 1],
    np.linalg.inv(xform), xform[:3, :3]), and it knows what it is: name
    ("from2to", or "qform" or "sform", a scan's header's), source and
    target (the spaces it goes from and to), scanNum (the session's scan
    whose voxels it starts or ends in, or None) and code (a qform's or
    sform's NIfTI code, else None). print() shows it and what to do with
    it; apply(points) moves points through it. What arithmetic on it makes
    (an inverse, a product, a slice) is a plain array: no longer this
    named transform.
    """
    # the spaces, in words (AGENTS.md lists them)
    SPACES = {"scan": "voxel indices of scan {scanNum}", "roi": "the ROI's voxel indices (the grid it was made on)", "scanner": "this session's scanner RAS (mm)",
              "canonical": "the canonical anatomy's scanner RAS (mm)", "orig": "voxel indices of FreeSurfer's orig.mgz", "tkr": "FreeSurfer's tkregister RAS (mm), the surfaces' space",
              "talairach": "FreeSurfer's Talairach space (MNI305 RAS, mm)"}
    # spaces of voxel indices (a transform from one to a space in mm has a voxel size)
    VOXEL_SPACES = ("scan", "roi", "orig")
    # NIfTI qform and sform codes
    CODES = {0: "unknown", 1: "scanner-based anatomical coordinates", 2: "aligned anatomical coordinates", 3: "Talairach coordinates", 4: "MNI 152 coordinates", 5: "template coordinates"}

    # ========================================================================
    def __new__(cls, matrix, name, *, scanNum=None, code=None):
        transform = np.array(matrix, dtype=float).view(cls)
        transform.name, transform.scanNum, transform.code = name, scanNum, code
        return transform

    # ========================================================================
    def __array_finalize__(self, obj):
        self.name, self.scanNum, self.code = getattr(obj, "name", None), getattr(obj, "scanNum", None), getattr(obj, "code", None)

    # ========================================================================
    def __array_wrap__(self, array, context=None, return_scalar=False):
        # what arithmetic on it makes (xform @ point, np.linalg.inv(xform)) is a plain array: no longer this transform
        result = np.asarray(array)
        return result[()] if return_scalar else result

    # ========================================================================
    def __getitem__(self, key): return np.asarray(self)[key]

    # ========================================================================
    def __reduce__(self):
        from functools import partial
        return (partial(pglTransform, scanNum=self.scanNum, code=self.code), (np.asarray(self), self.name))

    # ========================================================================
    @property
    def source(self):
        """The space it goes from (a qform or sform: scan)."""
        return "scan" if self.name in ("qform", "sform") else str(self.name).split("2")[0]

    # ========================================================================
    @property
    def target(self):
        """The space it goes to (a qform or sform: None, the RAS its code names)."""
        return None if self.name in ("qform", "sform") else str(self.name).split("2")[-1]

    # ========================================================================
    def _spaceText(self, space):
        """A space in words (SPACES); None: the RAS a qform's or sform's code names."""
        if space is None: return f"RAS in mm, {self.CODES.get(self.code, 'unknown')} (code {self.code})"
        if space == "scan" and self.scanNum is None: return "the scan's voxel indices"
        return self.SPACES.get(space, space).format(scanNum=self.scanNum)

    # ========================================================================
    def _lines(self, indent=2):
        """What print() and pglMRI.printTransforms show of it: from, to, its rows, and its voxel size where it goes from voxels to mm."""
        pad, matrix = " " * indent, np.asarray(self)
        lines = [f"{pad}From : {self._spaceText(self.source)}", f"{pad}To   : {self._spaceText(self.target)}"]
        lines += [f"{pad}  [" + "  ".join(f"{value:10.4f}" for value in row) + " ]" for row in matrix]
        if self.source in self.VOXEL_SPACES and self.target not in self.VOXEL_SPACES:
            lines.append(f"{pad}Voxel size: " + " × ".join(f"{size:.4g}" for size in np.linalg.norm(matrix[:3, :3], axis=0)) + " mm")
        return lines

    # ========================================================================
    def apply(self, points):
        """Data: Points moved through the transform: points (n × 3, or one point of 3 numbers) in its source space give the same
        shape in its target space (matrix · [x, y, z, 1] for each); None with a warning for points of another shape.

        Example:
            xform = session.mri.getTransform(10, "scan2canonical")
            xform.apply([[0, 0, 0], [10, 20, 30]])
        """
        points = np.asarray(points, dtype=float)
        if points.ndim not in (1, 2) or points.shape[-1] != 3:
            pglMessages.warning(f"points are n × 3 (or one point of 3 numbers), not of shape {points.shape}.")
            return None
        matrix = np.asarray(self)
        return points @ matrix[:3, :3].T + matrix[:3, 3]

    # ========================================================================
    def print(self):
        """Information: Print the transform (where it goes from and to, its matrix, and its voxel size), then what you can do with it."""
        pglMessages.print(f"pglTransform {self.name}" + (f" (scan {self.scanNum})" if self.scanNum is not None else ""))
        for line in self._lines(): pglMessages.print(line)
        scanArgument = "" if self.scanNum is None else f"{self.scanNum}, "
        uses = [("xform.apply(points)", "Points (n × 3) moved from its source space to its target space"),
                ("xform @ [x, y, z, 1]", "One point, in homogeneous coordinates"),
                ("np.linalg.inv(xform)", "Its inverse")]
        if self.target is not None: uses.append((f"session.mri.getTransform({scanArgument}\"{self.target}2{self.source}\")", "Its inverse, by name (and printed as this one is)"))
        if self.scanNum is not None: uses.append((f"session.mri.printTransforms({self.scanNum})", "All of the scan's transforms"))
        pglHelp.printCommands(uses, more="session.mri.getTransform")


################################################################
# MRI scan
################################################################
class pglMRIScan(pglTraitSettings):
    """A NIfTI scan with local or deferred filesystem backing.

    sourceMetadata:
        Original source provenance, including the original on-disk header
        snapshot under sourceMetadata["nifti"].

    metadata:
        Expandable annotations and current NIfTI metadata.
        Use updateMetadata() for validated edits and trait notifications.

    sidecar:
        BIDS-style JSON metadata paired with the scan and preserved in MRI bundles.

    Accessing data resolves the source and returns a cached NiBabel image.
    Header information is read, but the complete voxel array remains lazy.

    NIfTI geometry and transform codes remain sourced from the NIfTI header.
    """
    name = Unicode("", help="Display name of scan")
    
    # Local paths are runtime access information, not portable checkpoint
    # locations. Persistence will handle payload references explicitly.
    localPath = Unicode(
        "",
        help="Local NIfTI filename",
        visible=False,
    ).tag(serialize=False)

    # Preserve source provenance separately from editable annotations.
    # This dictionary is not technically immutable; callers should treat it
    # as a snapshot and put their own corrections/notes in metadata instead.
    sourceMetadata = Dict(
        default_value={},
        help="Original source identifiers and acquisition metadata",
    )

    metadata = Dict(
        default_value={},
        help="Editable scan annotations and application-specific metadata",
    )

    sidecar = Dict(
        default_value={},
        help="BIDS-style JSON metadata associated with this scan",
    )

    # NiBabel readers must never enter JSON metadata.
    _data = Any(default_value=None, allow_none=True, serialize=False)
    
    # Runtime source access and cache configuration are not portable metadata.
    _backing = Any(default_value=None, allow_none=True, serialize=False)
    _cacheDirectory = Unicode("").tag(serialize=False)
    # the pglMRI holding it (a weak reference, set by pglMRI._scansChanged), so display() can show it as session.mri.display does
    _mriReference = Any(default_value=None, allow_none=True, serialize=False)

    # ========================================================================
    def __getstate__(self):
        """Pickled without the weak reference to its pglMRI (which cannot be pickled); a pglMRI unpickled with it sets it again."""
        state = super().__getstate__()
        state["_trait_values"].pop("_mriReference", None)
        return state

    @validate("sidecar")
    def _validateSidecar(self, proposal):
        return self._copyMetadata(proposal["value"])

    @staticmethod
    def _copyMetadata(value):
        """Validate JSON-compatible contents and return an independent copy.

        No implicit conversion of arrays, tuples, timestamps, or arbitrary
        objects. Timestamps should be supplied as ISO strings.

        Reject cycles, non-string dictionary keys, and nonfinite numbers.
        This is an internal validator; public update methods report expected
        validation failures through pglMessages.warning().
        """
        import math
        from copy import deepcopy

        active = set()

        def validate(item):
            if item is None or type(item) in (str, bool, int): return

            if type(item) is float:
                if not math.isfinite(item):
                    raise ValueError("Metadata numbers must be finite.")
                return

            if type(item) not in (dict, list):
                raise TypeError(
                    f"Unsupported metadata type: {type(item).__name__}. "
                    "Use JSON-compatible values; encode timestamps as ISO strings."
                )

            identity = id(item)
            if identity in active:
                raise ValueError("Metadata must not contain circular references.")

            active.add(identity)
            try:
                if type(item) is dict:
                    for key, child in item.items():
                        if not isinstance(key, str):
                            raise TypeError("Metadata dictionary keys must be strings.")
                        validate(child)
                else:
                    for child in item: validate(child)
            finally:
                active.remove(identity)

        if type(value) is not dict:
            raise TypeError("Scan metadata must be a dictionary.")

        validate(value)
        return deepcopy(value)

    @staticmethod
    def _sidecarPath(niftiPath):
        """Return the BIDS JSON filename paired with a NIfTI filename."""
        from pathlib import Path

        path = Path(niftiPath)
        name = path.name
        if name.lower().endswith(".nii.gz"):
            stem = name[:-7]
        elif name.lower().endswith(".nii"):
            stem = name[:-4]
        else:
            raise ValueError("A JSON sidecar requires a .nii or .nii.gz filename.")
        return path.with_name(f"{stem}.json")

    @classmethod
    def _readSidecar(cls, niftiPath):
        """Read a neighboring JSON sidecar, rejecting ambiguous JSON."""
        import json

        sidecarPath = cls._sidecarPath(niftiPath)
        if not sidecarPath.is_file():
            return {}

        def uniqueKeys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate MRI sidecar key: {key!r}.")
                result[key] = value
            return result

        def rejectConstant(value):
            raise ValueError(f"Nonfinite MRI sidecar value is not permitted: {value}.")

        with sidecarPath.open("r", encoding="utf-8") as source:
            document = json.load(
                source,
                object_pairs_hook=uniqueKeys,
                parse_constant=rejectConstant,
            )
        return cls._copyMetadata(document)

    @classmethod
    def _fillSidecarFromNifti(cls, sidecar, snapshot, *, overwrite=False):
        """Fill BIDS fields derivable from a header, optionally syncing changes."""
        import math

        result = cls._copyMetadata(sidecar)
        fields = snapshot.get("fields", {})
        dimensions = fields.get("dim")
        pixelDimensions = fields.get("pixdim")
        units = fields.get("xyzt_units")

        if (
            not isinstance(dimensions, list)
            or not dimensions
            or type(dimensions[0]) is not int
            or dimensions[0] < 4
            or len(dimensions) <= 4
            or type(dimensions[4]) is not int
            or dimensions[4] <= 0
            or not isinstance(pixelDimensions, list)
            or len(pixelDimensions) <= 4
            or type(units) is not int
        ):
            return result

        secondsPerUnit = {8: 1.0, 16: 0.001, 24: 0.000001}.get(units & 0x38)
        spacing = pixelDimensions[4]
        if (
            secondsPerUnit is not None
            and type(spacing) in (int, float)
            and math.isfinite(spacing)
            and spacing > 0
        ):
            if overwrite or "RepetitionTime" not in result:
                result["RepetitionTime"] = float(spacing) * secondsPerUnit

        return result

    @staticmethod
    def _sidecarRepetitionTime(sidecar):
        """Return a validated BIDS RepetitionTime value when available."""
        import math

        if "RepetitionTime" not in sidecar:
            return None

        value = sidecar["RepetitionTime"]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                "MRI sidecar RepetitionTime must be a finite positive number in seconds."
            )
        return float(value)

    @classmethod
    def _writeSidecar(cls, niftiPath, sidecar):
        """Atomically write validated JSON beside a local NIfTI file."""
        import json
        import os
        import tempfile
        from pathlib import Path

        sidecarPath = cls._sidecarPath(niftiPath)
        sidecarPath.parent.mkdir(parents=True, exist_ok=True)
        content = (
            json.dumps(
                cls._copyMetadata(sidecar),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

        temporaryPath = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{sidecarPath.name}.",
                dir=sidecarPath.parent,
                delete=False,
            ) as target:
                temporaryPath = Path(target.name)
                if target.write(content) != len(content):
                    raise OSError("Incomplete MRI sidecar write.")
                target.flush()
                os.fsync(target.fileno())

            os.replace(temporaryPath, sidecarPath)
            temporaryPath = None
        finally:
            if temporaryPath is not None:
                temporaryPath.unlink(missing_ok=True)

    def updateMetadata(self, sectionName, **values):
        """Merge fields into one metadata section without changing provenance.

        Creates the section if absent. Existing sections must be dictionaries.
        Unspecified fields and other sections are preserved.

        A supplied field replaces its previous value in full; nested
        dictionaries are not recursively merged. None is a stored value,
        not an instruction to delete a field.

        Returns an independent copy of the updated section, or None after
        warning about invalid input. Validation failure leaves metadata intact.

        Examples:
            scan.updateMetadata("annotations", notes="Motion", exclude=True)
            scan.updateMetadata("qc", reviewed=True, reviewer="justin")
        """
        from .pglMessages import pglMessages

        try:
            if not isinstance(sectionName, str) or not sectionName.strip():
                raise ValueError("Metadata section name must be a nonblank string.")

            if any(character in sectionName for character in ("\x00", "\n", "\r")):
                raise ValueError("Metadata section name must not contain NUL or newlines.")

            # Validate both existing contents and proposed values before
            # assigning anything. Copy nested values to avoid caller aliases.
            updated = self._copyMetadata(self.metadata)
            changes = self._copyMetadata(values)
            section = updated.get(sectionName, {})

            if type(section) is not dict:
                raise ValueError(
                    f"Metadata section {sectionName!r} already exists "
                    "but is not a dictionary."
                )

            updated[sectionName] = {**section, **changes}
            result = self._copyMetadata(updated[sectionName])

        except (TypeError, ValueError) as error:
            pglMessages.warning(
                f"Scan metadata was not updated: {error}",
                level=0,
            )
            return None

        # Assignment, rather than in-place mutation, notifies trait observers.
        # Observer/programming errors are not hidden as input-validation errors.
        self.metadata = updated
        return result

    @property
    def data(self):
        """Resolve a source and return a cached, lazy NiBabel image.

        Deferred filesystem sources are materialized into a verified cache.
        Existing localPath-only scans retain direct local access.

        Captures the original on-disk header in sourceMetadata["nifti"].
        An existing original snapshot must agree with the source being opened.
        Initializes metadata["nifti"] only if that section is absent.

        Returns a NiBabel image object, not a materialized voxel array.
        Source/cache files must remain unchanged and available while used.

        Missing configuration/dependencies warn and return None.
        Storage, format, and integrity failures propagate.

        Reads a neighboring JSON sidecar when present, then fills missing
        BIDS fields that can be derived from the NIfTI header.
        """
        from pathlib import Path

        from .pglMessages import pglMessages

        if self._data is not None: return self._data

        try:
            import nibabel as nib
        except ImportError:
            pglMessages.warning(
                "MRI data access requires nibabel. Install using: pip install nibabel",
                level=0,
            )
            return None

        if self._backing is None and not self.localPath:
            pglMessages.warning("This MRI scan has no attached source.", level=0)
            return None

        if self._backing is not None and not self._cacheDirectory:
            pglMessages.warning(
                "A local cacheDirectory is required for this MRI source.",
                level=0,
            )
            return None

        # Validate/copy metadata before potentially expensive source reads.
        sourceMetadata = self._copyMetadata(self.sourceMetadata)
        currentMetadata = self._copyMetadata(self.metadata)

        if self._backing is not None:
            if not isinstance(self._backing, pglMRIFileBacking):
                raise TypeError("Unsupported MRI backing type.")

            path = self._backing.materialize(self._cacheDirectory)
        else:
            path = Path(self.localPath).expanduser().absolute()

        # Read stored fields explicitly: NiBabel may consume scaling fields
        # when opening the image, so data.header is not the original header.
        originalSnapshot = pglMRINiftiMetadata.read(path)

        if "nifti" in sourceMetadata:
            if not pglMRINiftiMetadata._originalSnapshotsMatch(sourceMetadata["nifti"], originalSnapshot):
                raise ValueError(
                    "MRI source header differs from its preserved original "
                    "snapshot. Refusing to replace source provenance."
                )
        else:
            sourceMetadata["nifti"] = self._copyMetadata(originalSnapshot)

        if "nifti" not in currentMetadata:
            currentMetadata["nifti"] = self._copyMetadata(originalSnapshot)
        elif type(currentMetadata["nifti"]) is not dict:
            raise ValueError("metadata['nifti'] must be a dictionary.")

        sidecar = self._readSidecar(path)
        sidecar.update(self._copyMetadata(self.sidecar))
        sidecar = self._fillSidecarFromNifti(sidecar, originalSnapshot)

        # Opening creates a lazy data proxy; do not call get_fdata() here.
        data = nib.load(str(path), mmap=True)

        if not isinstance(data, (nib.Nifti1Image, nib.Nifti2Image)):
            raise TypeError("MRI scans currently support single-file NIfTI images.")

        # The open image shows the scan's current sform (pglMRIScan.setSform), as getTransforms() reads it.
        current = currentMetadata["nifti"].get("transforms") or {}
        if current.get("sform_code") != int(data.header["sform_code"]) or (current.get("sform") is not None and not np.allclose(np.asarray(current["sform"], dtype=float), data.header.get_sform(), rtol=0, atol=1e-6)):
            data.header.set_sform(np.asarray(current["sform"], dtype=float) if current.get("sform_code") else None, code=int(current.get("sform_code") or 0))

        self.sourceMetadata = sourceMetadata
        self.metadata = currentMetadata
        self.sidecar = sidecar

        # Retain the backing as authoritative. localPath records its resolved
        # cache location rather than replacing the deferred source reference.
        self.localPath = str(path)
        self._data = data
        return data
    
    def attachBacking(self, backing, *, cacheDirectory):
        """Attach a deferred filesystem source without reading its contents.

        Returns this scan on success, or None with a warning for invalid input.

        Only unattached scans are accepted. Source replacement must explicitly
        handle cached data and provenance rather than carrying them across.

        The caller owns the backing filesystem and must keep it available.
        cacheDirectory is local to the machine running the data reader.
        """
        import os
        from pathlib import Path

        from .pglMessages import pglMessages

        try:
            if not isinstance(backing, pglMRIFileBacking):
                raise TypeError("backing must be a pglMRIFileBacking.")

            if self._backing is not None or self.localPath or self._data is not None:
                raise ValueError("This scan already has an attached source or data.")

            cacheText = os.fspath(cacheDirectory)
            if (
                not isinstance(cacheText, str)
                or not cacheText.strip()
                or "://" in cacheText
                or "::" in cacheText
                or any(character in cacheText for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("cacheDirectory must be an ordinary local path.")

            # Does not inspect the source or create the cache.
            cachePath = str(Path(cacheText).expanduser().absolute())

        except (TypeError, ValueError) as error:
            pglMessages.warning(f"MRI source was not attached: {error}", level=0)
            return None

        self._cacheDirectory = cachePath
        self._backing = backing
        return self
    
    def syncNiftiMetadata(self):
        """Replace current NIfTI metadata from already-loaded scan data.

        Does not resolve a deferred source or read voxel arrays. Updates the
        BIDS RepetitionTime field when the current header provides it and
        atomically writes the neighboring JSON sidecar when localPath exists.
        Original sourceMetadata and other metadata sections are preserved.

        Returns an independent copy of the new snapshot.
        If data has not been opened, warns and returns None.

        Invalid working image/header contents raise rather than silently
        preserving stale metadata and reporting success.
        """
        from .pglMessages import pglMessages

        # Inspect the cache directly. Accessing self.data here would download
        # a deferred source merely to synchronize metadata.
        if self._data is None:
            pglMessages.warning(
                "NIfTI metadata was not synchronized: scan data has not been "
                "opened. Access scan.data first.",
                level=0,
            )
            return None

        updated = self._copyMetadata(self.metadata)
        snapshot = self._copyMetadata(pglMRINiftiMetadata.fromData(self._data))
        result = self._copyMetadata(snapshot)
        previous = updated.get("nifti")
        previousSidecar = self._copyMetadata(self.sidecar)
        if self.localPath:
            previousSidecar.update(self._readSidecar(self.localPath))
            previousSidecar.update(self._copyMetadata(self.sidecar))
        sidecar = self._fillSidecarFromNifti(
            previousSidecar,
            snapshot,
            overwrite=True,
        )

        # Replace the complete section, not a shallow merge. Otherwise raw
        # fields from the original snapshot could survive as stale metadata.
        updated["nifti"] = snapshot
        if self.localPath:
            self._writeSidecar(self.localPath, sidecar)
        self.metadata = updated
        self.sidecar = sidecar

        changes = []
        if isinstance(previous, dict):
            oldFields = previous.get("fields", {})
            newFields = snapshot.get("fields", {})
            for name in ("dim", "pixdim", "xyzt_units"):
                oldValue = oldFields.get(name) if isinstance(oldFields, dict) else None
                newValue = newFields.get(name)
                if oldValue != newValue:
                    changes.append(f"{name}: {oldValue!r} -> {newValue!r}")

            oldTransforms = previous.get("transforms", {})
            newTransforms = snapshot.get("transforms", {})
            for name in ("qform_code", "qform", "sform_code", "sform"):
                oldValue = oldTransforms.get(name) if isinstance(oldTransforms, dict) else None
                newValue = newTransforms.get(name)
                if oldValue != newValue:
                    changes.append(f"{name}: {oldValue!r} -> {newValue!r}")
        else:
            changes.append("Recorded the current NIfTI geometry and timing.")

        oldTR = previousSidecar.get("RepetitionTime")
        newTR = sidecar.get("RepetitionTime")
        if oldTR != newTR:
            changes.append(f"RepetitionTime: {oldTR!r} -> {newTR!r}")

        if changes:
            pglMessages.printHeader("MRI header and sidecar changes")
            for change in changes:
                pglMessages.message(change)
        return result
    
    def exportSource(self, filename, *, filesystem=None):
        """Stream original source bytes to a new destination file.

        Acquisition export only:
            Uses the attached backing, or the original localPath.
            Does not serialize edited self._data or current header metadata.
            Does not materialize a deferred source into a local cache.

        filesystem:
            Explicit destination fsspec filesystem. Without one, filename
            is resolved by fsspec, supporting local paths and supported URLs.

        Returns:
            {"sha256": digest, "size_bytes": size}

        Expected configuration refusals warn and return None.
        Read/write failures and integrity mismatches propagate.

        Destination bytes are read back and verified before returning.
        Existing files are never deliberately overwritten.
        Failed exports may leave a partial destination; the enclosing bundle
        publisher is responsible for staging and cleanup.

        Does not modify scan metadata, publish a manifest, or register SQL rows.
        Source/destination filesystems remain caller-owned.
        """
        import hashlib
        import os
        import posixpath

        from fsspec import AbstractFileSystem
        from fsspec.core import url_to_fs
        from fsspec.implementations.local import LocalFileSystem

        from .pglMessages import pglMessages
        from .pglProgress import pglProgress

        if self._backing is None and not self.localPath:
            pglMessages.warning("MRI source was not exported: no source is attached.", level=0)
            return None

        if self._backing is not None:
            if not isinstance(self._backing, pglMRIFileBacking):
                raise TypeError("Unsupported MRI backing type.")

            sourceBacking = self._backing
        else:
            # Local-only scans still have a source independent of cached data.
            sourceBacking = pglMRIFileBacking(
                LocalFileSystem(),
                str(Path(self.localPath).expanduser().absolute()),
            )

        try:
            destinationText = os.fspath(filename)
            if not isinstance(destinationText, str) or not destinationText.strip():
                raise ValueError("filename must be a nonempty path.")

            if any(character in destinationText for character in ("\x00", "\n", "\r")):
                raise ValueError("filename must not contain NUL or newlines.")

            if filesystem is not None and not isinstance(filesystem, AbstractFileSystem):
                raise TypeError("filesystem must be an fsspec filesystem.")

            # Byte-preserving export must also preserve compression semantics.
            sourceSuffix = ".nii.gz" if sourceBacking.path.lower().endswith(".nii.gz") else ".nii"
            if not sourceBacking.path.lower().endswith((".nii", ".nii.gz")):
                raise ValueError("The MRI source must be .nii or .nii.gz.")

            if not destinationText.lower().endswith(sourceSuffix):
                raise ValueError(f"Destination must retain the source extension {sourceSuffix}.")

            if sourceSuffix == ".nii" and destinationText.lower().endswith(".nii.gz"):
                raise ValueError("An uncompressed source cannot be exported as .nii.gz without conversion.")

        except (TypeError, ValueError) as error:
            pglMessages.warning(f"MRI source was not exported: {error}", level=0)
            return None

        # Filesystem resolution may involve authentication. Do not conceal
        # connection/security failures as ordinary argument refusals.
        if filesystem is None:
            filesystem, destination = url_to_fs(destinationText)
        else:
            destination = filesystem._strip_protocol(destinationText)

        if filesystem.exists(destination):
            pglMessages.warning(
                "MRI source was not exported: the destination already exists. "
                "Nothing was overwritten.",
                level=0,
            )
            return None

        expected = sourceBacking.expectedIdentity
        identity = None

        with pglProgress("Exporting MRI acquisition source") as progress:
            parent = posixpath.dirname(destination)
            if parent: filesystem.makedirs(parent, exist_ok=True)

            copyProgress = progress.section(0, 0.65)
            copyProgress(0, "Opening acquisition source")

            digest = hashlib.sha256()
            size = 0

            # Open the source before creating destination output.
            # A database checkpoint filesystem retains its own verification
            # policy; this exporter does not bypass it.
            with sourceBacking.open() as source:
                with filesystem.open(destination, "xb") as target:
                    while True:
                        block = source.read(1024 * 1024)
                        if not block: break

                        size += len(block)
                        if expected is not None and size > expected["size_bytes"]:
                            raise ValueError("MRI acquisition source exceeds its expected size.")

                        digest.update(block)
                        if target.write(block) != len(block):
                            raise OSError("Incomplete MRI acquisition export.")

                        fraction = None if expected is None else size / max(expected["size_bytes"], 1)
                        copyProgress(fraction, f"Streaming original NIfTI — {size:,} bytes")

            identity = {"sha256": digest.hexdigest(), "size_bytes": size}
            if expected is not None and identity != expected:
                raise ValueError("MRI acquisition source integrity mismatch.")

            copyProgress(1, "Original NIfTI transferred")
            verifyProgress = progress.section(0.65, 1)
            verifyProgress(0, "Verifying destination")

            storedDigest = hashlib.sha256()
            storedSize = 0

            with filesystem.open(destination, "rb") as stored:
                while True:
                    block = stored.read(1024 * 1024)
                    if not block: break

                    storedSize += len(block)
                    if storedSize > size:
                        raise ValueError("Exported MRI exceeds its expected size.")

                    storedDigest.update(block)
                    verifyProgress(
                        storedSize / max(size, 1),
                        f"Verifying destination — {storedSize:,} / {size:,} bytes",
                    )

            if {"sha256": storedDigest.hexdigest(), "size_bytes": storedSize} != identity:
                raise ValueError("Exported MRI integrity mismatch.")

            progress.finish("Original MRI source exported and verified")

        return identity
    
    ################################################################
    # Resolve the human-readable label and original filename
    ################################################################
    def _getScanLabel(self):
        """Resolve the acquisition label and original filename separately."""
        filename = None
        label = None

        # Prefer explicit Flywheel provenance over parsing the display name.
        selection = self.sourceMetadata.get("selection", {})
        if isinstance(selection, dict):
            value = selection.get("fileName")
            if isinstance(value, str) and value.strip(): filename = value

        acquisition = self.sourceMetadata.get("acquisition", {})
        if isinstance(acquisition, dict):
            value = acquisition.get("label")
            if isinstance(value, str) and value.strip(): label = value

        # File metadata can also preserve the original filename.
        fileMetadata = self.sourceMetadata.get("file", {})
        if filename is None and isinstance(fileMetadata, dict):
            value = fileMetadata.get("name")
            if isinstance(value, str) and value.strip(): filename = value

        # Older display names use "acquisition label: filename".
        # Strip only an exact known filename suffix when one is available.
        if filename is not None and label is None:
            suffix = f": {filename}"
            if self.name.endswith(suffix): label = self.name[:-len(suffix)]

        if filename is None:
            prefix, separator, suffix = self.name.rpartition(": ")
            if separator and suffix.lower().endswith((".nii", ".nii.gz")):
                filename = suffix
                if label is None: label = prefix

        # Local scans use their filename; other scans retain their name.
        if filename is None:
            if self._backing is None and self.localPath:
                filename = Path(self.localPath).name
            else:
                filename = self.name or "unnamed"

        # Do not repeat a filename as the leading acquisition label.
        if not label:
            label = self.name if self.name and self.name != filename else "(unlabeled)"

        return label, filename

    ################################################################
    # The DICOM header recorded at import, and parameters read from it
    ################################################################
    def getDicomHeader(self):
        """Information: The DICOM header fields recorded when the scan was imported, as a dict ({} when none was recorded).

        Those Flywheel recorded (the file's info, without its importer's own
        "reaper" record), else the scan's sidecar when the scan was converted
        from DICOM here (dcm2niix made it from the header). Reads only stored
        metadata. It includes the fields that describe people; pglMRI.printDicom
        leaves those out.
        """
        source = self.sourceMetadata if isinstance(self.sourceMetadata, dict) else {}
        fileRecord = source.get("file") if isinstance(source.get("file"), dict) else {}
        header = fileRecord.get("info") if isinstance(fileRecord.get("info"), dict) else {}
        header = {name: value for name, value in header.items() if name != "reaper"}
        if not header and isinstance(self.sidecar, dict) and source.get("conversion"): header = dict(self.sidecar)
        return header

    # ========================================================================
    def print(self, settings=False):
        """Information: Print what the scan is (its name, size, voxel size, TR and the canonical anatomy it is placed in), then what you
        can do with it. session.mri.print(scanNum=scanNum, verbose=True) prints all of it (acquisition, transforms, files).
        settings=True also prints its settings (pglTraitSettings.print).

        Example:
            scan = session.mri.scans[0]
            scan.print()
        """
        summary = self.getScanSummary()
        dims, voxels, units = summary.get("scanDims"), summary.get("voxelDims"), summary.get("spatialUnits")
        rows = []
        if dims: rows.append(("Size", f"{' × '.join(str(int(size)) for size in dims[:3])} voxels" + (f", {int(dims[3])} volumes" if len(dims) > 3 and dims[3] > 1 else "")))
        if voxels: rows.append(("Voxels", " × ".join(f"{float(size):.3g}" for size in voxels[:3]) + (" mm" if units in ("mm", "meter", "micron") else f" ({units})")))
        if summary.get("trSeconds"): rows.append(("TR", f"{summary['trSeconds']:g} s"))
        canonical = self.getCanonical()
        if canonical is None: rows.append(("Canonical", "not placed in a canonical anatomy (pglActionsMRI.mriAlignToCanonical places it)"))
        else:
            where = f" (session {canonical['sessionID']})" if canonical.get("sessionID") is not None else ""
            rows.append(("Canonical", f"anatomy product {canonical['anatomyProductID']}{where}, through its {canonical.get('form') or 'transform'}"))
        pglMessages.print(f"pglMRIScan {self.name}")
        for heading, value in rows: pglMessages.print(f"  {heading:<10}: {value}")
        # scanNum: its index in session.mri.scans, which the session's commands take
        pglHelp.printCommands([
            ("session.mri.getDataMatrix(scanNum)", "Its data (voxel × volume), as processed so far"),
            ("scan.getScanSummary()", "Its size, voxel size, TR and header codes"),
            ('scan.getTransform("qform")', "Its qform (or \"sform\", or a from2to such as \"scan2canonical\"), which prints itself"),
            ("session.mri.printTransforms(scanNum)", "All of its transforms"),
            ("scan.printSidecar()", "Its acquisition parameters (its sidecar)"),
            ("scan.getCanonical()", "The canonical anatomy it is placed in"),
            ("session.mri.print(scanNum=scanNum, verbose=True)", "Everything about it: acquisition, transforms, files"),
            ("scan.display()", "Look at it, with the session's ROIs and overlays")], more="scan.getTransform")
        if settings: super().print()

    # ========================================================================
    def display(self, *, source=None, stageID=None, includeDiscarded=False, backend="pgl", afniDirectory=None, matlabExecutable=None, mlrDirectory=None, cacheDirectory=None):
        """View: Show the scan as session.mri.display(scanNum) does (in PGL's volume viewer, with the session's ROIs and overlays, or in
        AFNI or MATLAB mlrVol: backend), by default its current data (source="raw" its original acquisition, or stageID one of
        session.mri.getDataStages(scanNum)); the other options are those session.mri.display takes. Returns what it returns, or None with
        a warning for a scan in no session's MRI scans.

        Example:
            session.mri.scans[10].display()
        """
        index = self._index()
        if index is None:
            pglMessages.warning(f"Scan {self.name} is not among a session's MRI scans, so it cannot be shown as they are: show a scan with session.mri.display(scanNum).")
            return None
        return self._mriReference().display(index, source=source, stageID=stageID, includeDiscarded=includeDiscarded, backend=backend, afniDirectory=afniDirectory, matlabExecutable=matlabExecutable, mlrDirectory=mlrDirectory, cacheDirectory=cacheDirectory)

    # ========================================================================
    # the sidecar's fields (BIDS names, as dcm2niix writes them), by what they are about, with the units of those that have one;
    # fields not listed come last, under Other
    SIDECAR_GROUPS = (
        ("Scanner", ("Manufacturer", "ManufacturersModelName", "MagneticFieldStrength", "ImagingFrequency", "StationName", "InstitutionName", "DeviceSerialNumber",
                     "SoftwareVersions", "ReceiveCoilName", "ReceiveCoilActiveElements", "CoilString", "Modality", "BodyPartExamined")),
        ("Sequence", ("SeriesDescription", "ProtocolName", "SeriesNumber", "AcquisitionNumber", "AcquisitionTime", "AcquisitionDateTime", "ImageType", "ScanningSequence",
                      "SequenceVariant", "ScanOptions", "SequenceName", "PulseSequenceName", "PulseSequenceDetails", "MRAcquisitionType", "NonlinearGradientCorrection")),
        ("Timing and contrast", ("RepetitionTime", "EchoTime", "EchoTime1", "EchoTime2", "EchoNumber", "InversionTime", "FlipAngle", "AcquisitionDuration", "SliceTiming",
                                 "NumberOfVolumesDiscardedByScanner", "NumberOfVolumesDiscardedByUser", "DelayTime", "SAR", "B1rms")),
        ("Encoding and geometry", ("PhaseEncodingDirection", "InPlanePhaseEncodingDirectionDICOM", "PhaseEncodingSteps", "AcquisitionMatrixPE", "ReconMatrixPE",
                                   "PercentPhaseFOV", "PercentSampling", "PixelBandwidth", "EffectiveEchoSpacing", "DerivedVendorReportedEchoSpacing", "TotalReadoutTime",
                                   "ParallelReductionFactorInPlane", "ParallelAcquisitionTechnique", "MultibandAccelerationFactor", "SliceThickness",
                                   "SpacingBetweenSlices", "PartialFourier", "ImageOrientationPatientDICOM", "PatientPosition")))
    SIDECAR_UNITS = {"MagneticFieldStrength": "T", "ImagingFrequency": "MHz", "RepetitionTime": "s", "EchoTime": "s", "EchoTime1": "s", "EchoTime2": "s",
                     "InversionTime": "s", "FlipAngle": "°", "AcquisitionDuration": "s", "SliceTiming": "s", "DelayTime": "s", "PixelBandwidth": "Hz/pixel",
                     "EffectiveEchoSpacing": "s", "DerivedVendorReportedEchoSpacing": "s", "TotalReadoutTime": "s", "SliceThickness": "mm", "SpacingBetweenSlices": "mm"}

    # ========================================================================
    def printSidecar(self):
        """Information: Print the scan's sidecar (its acquisition parameters, BIDS fields as dcm2niix writes them), grouped by what they
        are about (scanner, sequence, timing and contrast, encoding and geometry, other), with units. Fields that describe or name
        people are never printed; their names are listed at the end. A scan with no sidecar says so, and where else its acquisition
        is recorded (session.mri.printDicom, for one imported from DICOM). session.mri.getSidecar(scanNum) gives the fields.

        Example:
            session.mri.scans[10].printSidecar()
        """
        import json

        index = self._index()
        name = self._getScanLabel()[0] or self.name
        label = f"Scan {index}: {name}" if index is not None else f"Scan {name}"
        sidecar = self.sidecar if isinstance(self.sidecar, dict) else {}
        withheld = sorted(name for name in sidecar if pglMRI._isPersonalField(name))
        fields = pglMRI._withoutPersonalFields(sidecar)
        if not fields:
            where = f"session.mri.printDicom({index}) prints the DICOM header recorded for it, " if self.getDicomHeader() else ""
            pglMessages.print(f"{label} has no sidecar recorded. {where}session.mri.print(scanNum={index if index is not None else 'scanNum'}, verbose=True) what is known of its acquisition.")
            return

        def formatValue(name, value):
            """One field's value on one line: numbers without trailing zeros, long lists shortened, with its unit."""
            unit = self.SIDECAR_UNITS.get(name, "")
            if isinstance(value, float): text = f"{value:.6g}"
            elif isinstance(value, list):
                items = [f"{item:.6g}" if isinstance(item, float) else str(item) for item in value]
                text = ", ".join(items[:8]) + (f", … ({len(items)} values)" if len(items) > 8 else "") if items else "(empty)"
            elif isinstance(value, dict):
                text = json.dumps(value, default=str)
                if len(text) > 100: text = text[:97] + "…"
            else: text = " ".join(str(value).split()) or "(empty)"
            return f"{text} {unit}" if unit and text != "(empty)" else text

        listed = {name for _, names in self.SIDECAR_GROUPS for name in names}
        groups = [(title, [name for name in names if name in fields]) for title, names in self.SIDECAR_GROUPS]
        groups.append(("Other", sorted(name for name in fields if name not in listed)))
        width = max(len(name) for name in fields)
        pglMessages.printHeader(f"{label} · sidecar")
        for title, names in groups:
            if not names: continue
            pglMessages.print(title)
            for name in names: pglMessages.print(f"  {name.ljust(width)} : {formatValue(name, fields[name])}")
        if withheld: pglMessages.print(f"\nNot shown (patient or personal information): {', '.join(withheld)}")
        pglMessages.printHeader()

    # ========================================================================
    def getFieldStrength(self):
        """Information: The magnet's field strength in tesla (MagneticFieldStrength): the sidecar's, else the recorded DICOM header's
        (getDicomHeader); None when neither records it."""
        for record in (self.sidecar if isinstance(self.sidecar, dict) else {}, self.getDicomHeader()):
            value = record.get("MagneticFieldStrength")
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0: return float(value)
        return None

    # ================================================================
    def getSidecar(self):
        """Information: The scan's sidecar (its acquisition parameters, BIDS fields as dcm2niix writes them: e.g. EchoTime, FlipAngle,
        SliceThickness) as a dict, without the fields that describe or name people; {} when it has none. session.mri.getSidecar(scanNum)
        gives the same. getScanSummary() has its geometry and TR.

        Example:
            session.mri.scans[16].getSidecar().get("EchoTime")
        """
        return pglMRI._withoutPersonalFields(dict(self.sidecar)) if isinstance(self.sidecar, dict) else {}

    ################################################################
    # Summarize MRI scan geometry and timing
    ################################################################
    def getScanSummary(self, *, readHeaders=True):
        """Summarize NIfTI geometry and TR without loading voxel arrays.

        Uses the scan's current header (_currentHeader: the session's, with
        an sform set by setSform, else the original; read from the source
        header without opening data when neither is stored), the same header
        getTransforms() reads. Caches a neighboring JSON sidecar and
        header-derived BIDS metadata when available. RepetitionTime prefers
        the sidecar; geometry and qform/sform codes come from the NIfTI header.
        For a scan's qform and sform in millimeters, use getTransforms().

        scanDims contains the first four dimensions, padded with ones.
        Higher dimensions are reported separately rather than collapsed.

        voxelDims and fov are converted to millimeters when spatial units
        are recognized. Affine matrices retain their original header units.
        encodingAxes contains the zero-based frequency, phase, and slice axes
        from dim_info. An unspecified axis is None.

        trSeconds is the sidecar RepetitionTime when available, otherwise
        the fourth-axis spacing converted to seconds.
        Requires a fourth dimension and recognized temporal units.
        Missing, invalid, unknown-unit, or frequency-domain spacing returns None.

        A transform code of zero means the corresponding matrix is uncoded
        and should not be treated as an authoritative spatial transform.
        """
        import math
        from copy import deepcopy

        # The scan's current header, as getTransforms() reads it (never materializes data).
        snapshot = self._currentHeader(readHeaders=readHeaders)

        sidecar = {}
        if self.localPath:
            sidecar = self._readSidecar(self.localPath)
        sidecar.update(self._copyMetadata(self.sidecar))
        if snapshot is not None:
            sidecar = self._fillSidecarFromNifti(sidecar, snapshot)
        if sidecar != self.sidecar:
            self.sidecar = sidecar

        summary = {
            "scanDims": None,
            "extraDims": [],
            "voxelDims": None,
            "fov": None,
            "spatialUnits": "unknown",
            "encodingAxes": [None, None, None],
            "trSeconds": None,
            "qform_code": None,
            "qform": None,
            "sform_code": None,
            "sform": None,
        }
        sidecarTR = self._sidecarRepetitionTime(sidecar)
        if snapshot is None:
            summary["trSeconds"] = sidecarTR
            return summary
        if not isinstance(snapshot, dict): raise ValueError("Invalid NIfTI header snapshot.")

        fields = snapshot.get("fields", {})
        transforms = snapshot.get("transforms", {})
        if not isinstance(fields, dict) or not isinstance(transforms, dict):
            raise ValueError("Invalid NIfTI header fields or transforms.")

        dimInfo = fields.get("dim_info")
        if type(dimInfo) is int:
            codes = [(dimInfo >> shift) & 3 for shift in (0, 2, 4)]
            summary["encodingAxes"] = [code - 1 if code else None for code in codes]

        # Extract active dimensions and pad absent axes with one.
        # Do not reinterpret higher axes as additional time volumes.
        hasTimeDimension = False
        dimensions = fields.get("dim")
        if isinstance(dimensions, list) and dimensions:
            count = dimensions[0]
            if type(count) is int and 1 <= count <= 7 and len(dimensions) > count:
                shape = dimensions[1:count + 1]
                if all(type(size) is int and size > 0 for size in shape):
                    summary["scanDims"] = (shape + [1, 1, 1, 1])[:4]
                    summary["extraDims"] = shape[4:]
                    hasTimeDimension = count >= 4

        # NIfTI's low three unit bits encode spatial units.
        # Do not assume millimeters when the header declares unknown units.
        units = fields.get("xyzt_units")
        millimetersPerUnit = None
        if type(units) is int:
            spatialCode = units & 0x07
            summary["spatialUnits"] = {1: "m", 2: "mm", 3: "um"}.get(spatialCode, "unknown")
            millimetersPerUnit = {1: 1000.0, 2: 1.0, 3: 0.001}.get(spatialCode)

        # Voxel spacing comes from pixdim, not affine translation or rotation.
        pixelDimensions = fields.get("pixdim")
        if millimetersPerUnit is not None and isinstance(pixelDimensions, list) and len(pixelDimensions) >= 4:
            spacing = pixelDimensions[1:4]
            if all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in spacing):
                summary["voxelDims"] = [float(value) * millimetersPerUnit for value in spacing]

        # Temporal units occupy bits 3–5, independently of spatial units.
        # Accept seconds, milliseconds, and microseconds only.
        # Unknown and frequency-domain units cannot establish a TR.
        secondsPerUnit = None
        if type(units) is int:
            temporalCode = units & 0x38
            secondsPerUnit = {8: 1.0, 16: 0.001, 24: 0.000001}.get(temporalCode)

        if (
            hasTimeDimension
            and secondsPerUnit is not None
            and isinstance(pixelDimensions, list)
            and len(pixelDimensions) >= 5
        ):
            temporalSpacing = pixelDimensions[4]
            if (
                type(temporalSpacing) in (int, float)
                and math.isfinite(temporalSpacing)
                and temporalSpacing > 0
            ):
                summary["trSeconds"] = float(temporalSpacing) * secondsPerUnit

        # FOV spans complete voxels along each image axis.
        # This is not the distance between the first and last voxel centers.
        if summary["scanDims"] is not None and summary["voxelDims"] is not None:
            summary["fov"] = [
                count * spacing
                for count, spacing in zip(summary["scanDims"][:3], summary["voxelDims"])
            ]

        # Preserve both header transforms without selecting or reconciling them.
        # The matrices remain in the original header's coordinate units.
        for form in ("qform", "sform"):
            code = fields.get(f"{form}_code", transforms.get(f"{form}_code"))
            summary[f"{form}_code"] = code if type(code) is int else None
            summary[form] = deepcopy(transforms.get(form))

        if sidecarTR is not None:
            summary["trSeconds"] = sidecarTR
        return summary

    ################################################################
    # The scan's geometry: one header, one way to read and change it
    ################################################################
    def _currentHeader(self, *, readHeaders=True):
        """The scan's current NIfTI header snapshot: metadata["nifti"] (the session's current header, with an sform set by
        setSform), else the original (sourceMetadata["nifti"]), else, with readHeaders, read from the source's header without
        opening its data. None when there is none. getScanSummary() and getTransforms() both read this, and only this."""
        snapshot = self.metadata.get("nifti")
        if snapshot is None: snapshot = self.sourceMetadata.get("nifti")
        # a scan made around an open image only (as pglMRIData does to summarize an image) has just that image's header
        if snapshot is None and self._data is not None: snapshot = pglMRINiftiMetadata.fromData(self._data)
        # Read only a missing header, never materialize through self.data.
        # A backing filesystem may independently spool or verify its payload.
        if snapshot is None and readHeaders:
            if self._backing is not None: snapshot = pglMRINiftiMetadata.readBacking(self._backing)
            elif self.localPath: snapshot = pglMRINiftiMetadata.read(self.localPath)
        if snapshot is not None and not isinstance(snapshot, dict): raise ValueError("Invalid NIfTI header snapshot.")
        return snapshot

    # ========================================================================
    def getTransforms(self, *, readHeaders=True):
        """Information: The scan's qform and sform in millimeters, from its current header. The one way to read a scan's position.

        Returns a dict:
            qform, sform: 4×4 numpy arrays (voxel indices to RAS, in
                millimeters), or None when uncoded (code 0) or the header's
                spatial units are unknown.
            qformCode, sformCode: the NIfTI codes (0 uncoded, 1 scanner,
                2 aligned anatomy, ...).
            affine: the sform when it is coded, else the qform (the NIfTI
                rule), or None; affineSource: "sform", "qform" or None.

        The current header is the session's: an sform set with setSform()
        (e.g. by pglActionsMRI.mriAlignToCanonical) is here, saved with the
        session; the acquisition file is never changed. Everything that uses
        a scan's position (summaries, the viewers, masks, exports,
        alignments, images written on the scan's grid) reads it here, so a
        changed sform reaches all of them. writeTransforms() puts these into
        a NIfTI image. Reading a file's own header is only for checking that
        its bytes are the ones recorded, never for the scan's position.
        """
        snapshot = self._currentHeader(readHeaders=readHeaders)
        result = {"qform": None, "qformCode": 0, "sform": None, "sformCode": 0, "affine": None, "affineSource": None}
        if snapshot is None: return result
        fields, transforms = snapshot.get("fields") or {}, snapshot.get("transforms") or {}
        units = fields.get("xyzt_units")
        scale = {1: 1000.0, 2: 1.0, 3: 0.001}.get(units & 0x07) if type(units) is int else None
        for form in ("qform", "sform"):
            code = fields.get(f"{form}_code", transforms.get(f"{form}_code"))
            result[f"{form}Code"] = code if type(code) is int else 0
            matrix = transforms.get(form)
            if not result[f"{form}Code"] or matrix is None or scale is None: continue
            matrix = np.array(matrix, dtype=float)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all(): continue
            matrix[:3] *= scale
            result[form] = matrix
        if result["sform"] is not None: result["affine"], result["affineSource"] = result["sform"], "sform"
        elif result["qform"] is not None: result["affine"], result["affineSource"] = result["qform"], "qform"
        return result

    # ========================================================================
    def setSform(self, sform, *, code=2, canonical=None):
        """Data: Set the scan's sform in its current header: a 4×4 matrix in millimeters (voxel indices to RAS).

        code is the sform_code: 2 (default) for an aligned anatomy, as
        mrTools uses; 0 clears the sform, leaving the qform. The change is
        kept in the session (the scan's current header, metadata["nifti"]),
        saved with it, and seen by getTransforms() and everything that reads
        a scan's position through it. The acquisition file is not changed.

        canonical names the canonical anatomy the new sform maps the scan
        into, {anatomyProductID, sessionID, databaseName} (see
        getCanonical), as pglActionsMRI.mriAlignToCanonical passes it. The
        sform and the anatomy it is aligned to change together: an sform set
        without canonical leaves the scan in no canonical anatomy through
        its sform. Returns getTransforms() after the change.
        """
        snapshot = self._currentHeader()
        if snapshot is None: raise ValueError(f"Scan {self.name!r} has no NIfTI header to set the sform in.")
        if type(code) is not int or not 0 <= code <= 4: raise ValueError("code must be a NIfTI sform code (0 to 4).")
        if canonical is not None:
            if code != 2: raise ValueError("An sform into a canonical anatomy has sform code 2 (aligned anatomy).")
            self._checkCanonical({**canonical, "form": "sform"})
        units = (snapshot.get("fields") or {}).get("xyzt_units")
        scale = {1: 1000.0, 2: 1.0, 3: 0.001}.get(units & 0x07) if type(units) is int else None
        if scale is None: raise ValueError(f"Scan {self.name!r} has unknown spatial units, so an sform in millimeters cannot be set.")
        headerMatrix = None
        if code:
            matrix = np.array(sform, dtype=float)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]) or not np.linalg.det(matrix[:3, :3]):
                raise ValueError("sform must be a finite, invertible 4×4 affine matrix.")
            headerMatrix = matrix.copy()
            headerMatrix[:3] /= scale
        self.updateMetadata("nifti", **pglMRINiftiMetadata.withSform(snapshot, headerMatrix, code))
        # An open image (scan.data) shows the same header.
        if self._data is not None: self._data.header.set_sform(headerMatrix, code=code)
        # the canonical anatomy the sform maps into changes with it (a canonical qform, in the canonical session, stays)
        if canonical is not None: self._setCanonical({**canonical, "form": "sform"})
        elif (self.getCanonical() or {}).get("form") == "sform": self._setCanonical(None)
        return self.getTransforms()

    # ========================================================================
    def getCanonical(self):
        """Information: The canonical anatomy this scan is placed in, or None.

        Returns a copy of {anatomyProductID, sessionID, databaseName,
        databaseID, form}: anatomyProductID is the canonical anatomy's
        product (FreeSurfer's orig.mgz, whose scanner RAS is canonical
        space), sessionID, databaseName and databaseID the checkpoint
        holding it and its database (the settings name it was loaded with,
        and the database's UUID, which identifies it wherever the session
        is exported; all None for the session holding it, and databaseID
        absent from records made before it was recorded), and form which of the scan's transforms
        (getTransforms) maps its voxels into canonical space: "sform" after
        pglActionsMRI.mriAlignToCanonical (setSform), "qform" in the
        session holding the canonical anatomy (pglMRI.setCanonicalSession).
        getTransform("scan2canonical") and ROIs (pglMRIROI.getScanCoords)
        read it here, and only here; ROIs are placed in a scan only when
        they are on the same canonical anatomy.
        """
        from copy import deepcopy

        record = self.metadata.get("canonical")
        return deepcopy(record) if record else None

    # ========================================================================
    @staticmethod
    def _checkCanonical(record):
        """Raise ValueError unless record is a scan's canonical record (getCanonical)."""
        if (type(record) is not dict or set(record) - {"anatomyProductID", "sessionID", "databaseName", "databaseID", "form"} or type(record.get("anatomyProductID")) is not str
                or not record["anatomyProductID"] or record.get("form") not in ("sform", "qform") or type(record.get("sessionID")) not in (int, type(None))
                or type(record.get("databaseName")) not in (str, type(None)) or type(record.get("databaseID")) not in (str, type(None))):
            raise ValueError("A scan's canonical anatomy names its anatomy product (anatomyProductID), the checkpoint holding it and its database (sessionID, databaseName, databaseID: the database's UUID; None for this session) and which transform maps the scan into it (form: sform or qform).")

    # ========================================================================
    def _setCanonical(self, record):
        """Set (or, with None, clear) the canonical anatomy the scan is placed in: by setSform(canonical=) and pglMRI.setCanonicalSession only."""
        if record is not None: self._checkCanonical(record)
        metadata = {key: value for key, value in self.metadata.items() if key != "canonical"}
        if record is not None: metadata["canonical"] = dict(record)
        self.metadata = self._copyMetadata(metadata)

    # ========================================================================
    def getTransform(self, name):
        """Information: One of the scan's transforms (a pglTransform, which prints itself), or None: "qform" or "sform" (its header's,
        voxel indices to RAS in mm, from getTransforms()), or name "from2to" between the scan's voxels and the spaces it is placed in.

        Spaces: scan (its voxel indices), scanner (its session's scanner RAS,
        through the qform) and canonical (the canonical anatomy's scanner
        RAS, through the transform getCanonical() names). Inverses and
        compositions (canonical2scan, scanner2canonical) are made when asked
        for, from getTransforms(). session.mri.getTransform(scanNum, name)
        reaches the other spaces too (orig, tkr, talairach).

        Example:
            scan.getTransform("qform")
            scan.getTransform("canonical2scan")
        """
        if name in ("qform", "sform"):
            transforms = self.getTransforms()
            return None if transforms[name] is None else pglTransform(transforms[name], name, scanNum=self._index(), code=transforms[f"{name}Code"])
        source, target = pglMRI._splitTransformName(name, ("scan", "scanner", "canonical"))
        if source == target: return pglTransform(np.eye(4), name, scanNum=self._index())
        transforms, canonical = self.getTransforms(), self.getCanonical()
        # each space reached from the scan's voxels: scan2space
        toSpace = {"scan": np.eye(4), "scanner": transforms["qform"], "canonical": transforms[canonical["form"]] if canonical else None}
        if toSpace[source] is None or toSpace[target] is None: return None
        return pglTransform(np.asarray(toSpace[target], dtype=float) @ np.linalg.inv(np.asarray(toSpace[source], dtype=float)), name, scanNum=self._index())

    # ========================================================================
    def _index(self):
        """Its index in its session's scans (the pglMRI holding it, pglMRI._scansChanged), or None."""
        mri = self._mriReference() if callable(self._mriReference) else None
        return None if mri is None else next((number for number, scan in enumerate(mri.scans) if scan is self), None)

    # ========================================================================
    def writeTransforms(self, target):
        """Data: Put the scan's qform and sform (getTransforms()) into a NiBabel NIfTI image or header on the scan's voxel grid,
        in millimeters (an uncoded transform stays uncoded; time units are kept). Every NIfTI written on a scan's grid (masks,
        exports, products) uses this, or writeTransformsToFile(). Returns target."""
        transforms = self.getTransforms()
        header = getattr(target, "header", target)
        _, timeUnits = header.get_xyzt_units()
        header.set_xyzt_units("mm", timeUnits)
        for form in ("qform", "sform"):
            matrix = transforms[form]
            getattr(target, f"set_{form}")(matrix, code=transforms[f"{form}Code"] if matrix is not None else 0)
        return target

    # ========================================================================
    def writeTransformsToFile(self, path):
        """Data: Make a NIfTI file on the scan's voxel grid (e.g. a copy of its acquisition) carry the scan's qform and sform.

        Only the header bytes are replaced (the voxels are copied as they
        are), and only when its transforms differ. Returns True when the file
        was changed.
        """
        import gzip
        import shutil

        import nibabel as nib

        path = Path(path)
        image = nib.load(str(path), mmap=False)
        if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)): raise ValueError(f"{path.name} is not a single-file NIfTI image.")
        # the header as stored (NiBabel's loaded header normalizes some fields), changed only in its transforms and spatial units
        size = image.header.sizeof_hdr
        opener = gzip.open if path.name.endswith(".gz") else open
        with opener(path, "rb") as source: before = source.read(size)
        header = type(image.header)(before, check=False)
        self.writeTransforms(header)
        block = header.binaryblock
        if block == before: return False
        if path.name.endswith(".gz"):
            temporary = path.with_name(f".{path.name}.transforms")
            with gzip.open(path, "rb") as source, gzip.open(temporary, "wb", compresslevel=6) as target:
                if source.read(len(block)) != before: raise ValueError(f"{path.name}'s header bytes are not where NIfTI puts them.")
                target.write(block)
                shutil.copyfileobj(source, target, 16 * 1024 * 1024)
            temporary.replace(path)
        else:
            with open(path, "r+b") as target:
                if target.read(len(block)) != before: raise ValueError(f"{path.name}'s header bytes are not where NIfTI puts them.")
                target.seek(0)
                target.write(block)
        return True

    # ========================================================================
    @staticmethod
    def _getScanOrientation(summary, sidecar):
        """Describe the image slice plane and encoding axes in scanner space."""
        voxelAxes = {"i": 0, "j": 1, "k": 2}
        readoutAxis, phaseAxis, sliceAxis = summary["encodingAxes"]
        phaseDirection = sidecar.get("PhaseEncodingDirection")
        if isinstance(phaseDirection, str) and phaseDirection in ("i", "i-", "j", "j-", "k", "k-"):
            phaseAxis = voxelAxes[phaseDirection[0]]
        else:
            phaseDirection = None
            phaseAxisLabel = sidecar.get("PhaseEncodingAxis")
            if isinstance(phaseAxisLabel, str): phaseAxis = voxelAxes.get(phaseAxisLabel, phaseAxis)

        sliceDirection = sidecar.get("SliceEncodingDirection")
        if isinstance(sliceDirection, str): sliceAxis = voxelAxes.get(sliceDirection.removesuffix("-"), sliceAxis)
        if readoutAxis is None and phaseAxis is not None and sliceAxis is not None and phaseAxis != sliceAxis:
            readoutAxis = 3 - phaseAxis - sliceAxis

        # Use scanner space when a header also contains an aligned transform.
        scannerAxes = None
        for form in ("qform", "sform"):
            if summary[f"{form}_code"] != 1 or summary[form] is None: continue
            try:
                matrix = np.asarray(summary[form], dtype=float)
            except (TypeError, ValueError, OverflowError):
                continue
            if matrix.shape == (4, 4) and np.isfinite(matrix).all():
                scannerAxes = matrix[:3, :3]
                break
        if scannerAxes is None: return None, phaseDirection, None

        axisEnds = (("L", "R"), ("P", "A"), ("I", "S"))

        # ====================================================================
        def formatDirection(axis, signedDirection=None):
            if axis is None: return None
            vector = scannerAxes[:, axis]
            if not np.any(vector): return None
            dominant = int(np.argmax(np.abs(vector)))
            start, end = axisEnds[dominant]
            if signedDirection is None: return ("L–R", "A–P", "I–S")[dominant]
            if (vector[dominant] < 0) != signedDirection.endswith("-"): start, end = end, start
            return f"{start}→{end} ({signedDirection})"

        phase = formatDirection(phaseAxis, phaseDirection) or phaseDirection
        readout = formatDirection(readoutAxis)

        # A missing slice axis leaves the plane spanned by image i and j.
        slicePlaneAxis = sliceAxis if sliceAxis is not None else 2
        inPlane = [axis for axis in range(3) if axis != slicePlaneAxis]
        normal = np.cross(scannerAxes[:, inPlane[0]], scannerAxes[:, inPlane[1]])
        if not np.isfinite(normal).all() or not np.any(normal): return None, phase, readout
        dominant = int(np.argmax(np.abs(normal)))
        if normal[dominant] < 0: normal = -normal
        plane = ("sagittal", "coronal", "axial")[dominant]
        tiltAxes = [axis for axis in range(3) if axis != dominant]
        tilt = round(np.degrees(np.arctan2(np.linalg.norm(normal[tiltAxes]), normal[dominant])))
        if tilt:
            negative = ("left", "posterior", "inferior")
            positive = ("right", "anterior", "superior")
            directions = [
                (positive if normal[axis] > 0 else negative)[axis]
                for axis in tiltAxes if abs(normal[axis]) >= normal[dominant] * np.tan(np.radians(0.5))
            ]
            tiltText = f" toward {' and '.join(directions)}" if directions else ""
            plane = f"oblique {plane} (normal tilted {tilt}°{tiltText})"
        if sliceAxis is None: plane += " [image k-plane]"
        return plane, phase, readout


################################################################
# MRI collection
################################################################
class pglMRI(pglActionable, pglHelp):
    """Ordered MRI scans, independent of behavioral runs.

    Help order: Information, View, Data, Image stages, History and products,
    Actions, Storage

    This initial implementation attaches local NIfTI references.
    It does not copy files, publish checkpoints, or infer behavioral matching.
    """


    scans = List(Instance(pglMRIScan), help="Ordered MRI scans")
    # which scans to list: print(show=...) and the database viewer's scans column take these (mode, its name in menus)
    SCAN_SETS = (("matched", "Matched scans"), ("all", "All scans"), ("alignmentScan", "Alignment scan"))
    dataMatrices = Dict(default_value={},help="MRI-owned scientific matrices, including retained image stages and analysis results; persisted explicitly through session checkpoint integration",serialize=False)
    mlrDirectory = Unicode(default_value=None, allow_none=True, help="Last verified local mrTools session folder. Saved with derived MRI checkpoints.")
    alignmentScan = Unicode(default_value=None, allow_none=True, help="UUID of the scan used for alignments (set by pglActionsMRI.mriSetAlignmentScan; read it with getAlignmentScan()). Saved with derived MRI checkpoints.")
    canonicalSession = Dict(default_value=None, allow_none=True, help="Set when this is the canonical session, the one whose FreeSurfer/FastSurfer reconstruction other sessions align to: the reconstruction's tool, input scan and product IDs, and the action that set it (pglActionsMRI.mriFreeSurfer or mriFastSurfer, or pglActionsFixes.setCanonicalSession). Read it with getCanonicalSession() and change it with setCanonicalSession(). Saved with derived MRI checkpoints.")
    anatomyAlignment = Dict(default_value=None, allow_none=True, help="This session's alignment to a canonical anatomy: the rigid scanner2canonical transform from its scanner space to the anatomy's, and the anatomy it names (set by pglActionsMRI.mriAlignToCanonical, which also sets each scan's sform; read it with getAnatomyAlignment(), and each scan's sform with getTransform(scanNum, \"sform\")). Saved with derived MRI checkpoints.")
    roiRecords = Dict(default_value={}, help="The session's ROIs by group and name, {group: {name: {\"productID\", \"key\"}}}: each ROI is in an ROI product (kind \"rois\", e.g. made by pglActionsMRI.mriBensonAtlas). Only the session's own: getROI(group, name), rois.group.name and listROIs() read them, with those of the checkpoint holding the canonical anatomy; change them with setROIs() or removeROIs(). Saved with derived MRI checkpoints.")
    _sessionReference = Any(default_value=None, allow_none=True, help="Runtime weak reference to the owning session", serialize=False)

    # ========================================================================
    @observe("scans")
    def _scansChanged(self, change):
        """Each scan knows the collection holding it (pglMRIScan.display), by a weak reference; scans are always set as a new list."""
        import weakref
        for scan in change["new"] or []: scan._mriReference = weakref.ref(self)

    # ========================================================================
    def __setstate__(self, state):
        """Unpickled: its scans know it again (pickled without that, pglMRIScan.__getstate__)."""
        import weakref
        super().__setstate__(state)
        for scan in self.scans: scan._mriReference = weakref.ref(self)

    def add(self, filename, *, name=None, sourceMetadata=None, sidecar=None):
        """Data: Attach a local NIfTI without opening its header or voxel array.

        Returns the new pglMRIScan.

        Source metadata is copied so subsequent caller edits do not modify
        the attached record. Metadata may contain identifying subject details.
        sidecar optionally provides associated JSON metadata; otherwise a
        neighboring JSON file is read on first metadata or image access.

        File existence and extension are checked here. NIfTI format validation
        occurs on first image access. Recorded source hashes are not verified
        by this attachment operation.

        Example:
            session.mri.add("func_run01.nii.gz", name="run01")
        """
        path = Path(filename).expanduser().absolute()

        if not path.is_file():
            raise FileNotFoundError(f"MRI source file is unavailable: {path}")

        if not path.name.lower().endswith((".nii", ".nii.gz")):
            raise ValueError("MRI scans currently require .nii or .nii.gz files.")

        if name is None:
            name = path.name

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Scan name must be a nonblank string.")

        if sourceMetadata is None:
            sourceMetadata = {}

        if not isinstance(sourceMetadata, dict):
            raise TypeError("sourceMetadata must be a dictionary or None.")

        if sidecar is None:
            sidecar = {}
        sidecar = pglMRIScan._copyMetadata(sidecar)

        scan = pglMRIScan(
            name=name,
            localPath=str(path),
            sourceMetadata=deepcopy(sourceMetadata),
            sidecar=sidecar,
        )

        # Assign a new list so trait observers see the attachment.
        self.scans = [*self.scans, scan]
        # a scan added to the session holding the canonical anatomy is in canonical space through its qform
        if self._holdsCanonical(): self._placeInOwnCanonical(scan)
        return scan
    
    def saveAcquisitionBundle(self, dataPath, *, filesystem=None):
        """Storage: Save original MRI acquisition files and portable scan metadata."""
        return pglMRIBundle.saveAcquisition(self, dataPath, filesystem=filesystem)
    
    @classmethod
    def loadAcquisitionBundle(cls, dataPath, *, filesystem=None, cacheDirectory):
        """Storage: Restore acquisition metadata and deferred MRI file references."""
        return pglMRIBundle.loadAcquisition(dataPath, filesystem=filesystem, cacheDirectory=cacheDirectory)

    # ========================================================================
    def getAlignmentScan(self):
        """Information: The zero-based index of the scan used for alignments, or None when none is set.

        The alignment scan is set by pglActionsMRI.mriSetAlignmentScan
        (normally a T1-weighted anatomy covering the functional scans). Actions
        that need a reference anatomy, such as pglActionsMRI.mriBrainMaskAFNI
        and alignment to a FreeSurfer anatomy, use it unless told otherwise.
        None also when the scan it named is no longer in the session.
        """
        if self.alignmentScan is None: return None
        return next((index for index, scan in enumerate(self.scans) if scan.uuid == self.alignmentScan), None)

    # ========================================================================
    def getCanonicalScan(self):
        """Information: The zero-based index of the scan the canonical anatomy was reconstructed from, when this session holds it, else None.

        Only a session that is itself canonical (getCanonicalSession is set and
        it is not aligned to another session's anatomy) has one: its record's
        scanUUID, as an index. None also when that scan is no longer in the
        session.
        """
        if not self._holdsCanonical(): return None
        scanUUID = self.canonicalSession.get("scanUUID")
        return next((index for index, scan in enumerate(self.scans) if scan.uuid == scanUUID), None)

    # ========================================================================
    def getCanonicalSession(self):
        """Information: The reconstruction that makes this the canonical session (the one other sessions align to), or None.

        A FreeSurfer or FastSurfer reconstruction made in this session
        (pglActionsMRI.mriFreeSurfer or mriFastSurfer) sets it, as does
        pglActionsFixes.setCanonicalSession. Returns a copy of the record:
        tool ("FreeSurfer" or "FastSurfer"), toolVersion, subjectID, scanUUID
        (the input scan), productIDs, the IDs of its anatomy, segmentation,
        surfaces and freesurferSubject products (session.getProduct(
        productID=...) returns each), setBy, the action that set it, and
        scannerMatch, whether this session's scanner space is exactly the
        canonical anatomy's ({match, differenceMM, reason};
        _canonicalScannerMatch), so its scans are placed there by their
        qforms. A session aligned to another session's anatomy names that session in
        getAnatomyAlignment() instead.
        """
        from copy import deepcopy

        return deepcopy(self.canonicalSession)

    # ========================================================================
    def setCanonicalSession(self, record):
        """Make this the canonical session: record names the reconstruction (see getCanonicalSession), or None clears it.

        The one way canonicalSession is changed: pglActionsMRI.mriFreeSurfer,
        mriFastSurfer and pglActionsFixes.setCanonicalSession call it.
        Raises ValueError for an invalid record.
        """
        self._setCanonicalSession(record)

    # ========================================================================
    def _setCanonicalSession(self, record, inputImage=None):
        """setCanonicalSession, for the action whose reconstruction made the anatomy too (pglActionsMRI._pglSurfaceReconstruction):
        inputImage is the reconstruction's copy of its input (mri/rawavg.mgz, the file its anatomy product is registered from) to check
        the session's scanner space against, as its products are not committed yet, so session.getProduct cannot read them."""
        from copy import deepcopy

        if record is not None: self._checkCanonicalSession(record)
        record = deepcopy(record)
        if record is not None:
            # whether the session's scanner space is the canonical anatomy's exactly (the reconstruction's input scan, unchanged), checked
            # once and kept with the record: then each scan's qform places it there; otherwise mriAlignToCanonical registers them (AFNI)
            try:
                with pglMessages.collectWarnings():
                    session = self._getSession()
                    anatomy = session.getProduct(productID=record["productIDs"]["anatomy"]) if session is not None and inputImage is None else None
                check = self._canonicalScannerMatch(record, anatomy, inputImage=inputImage)
            except Exception as error:
                check = {"match": False, "scanIndex": None, "differenceMM": None, "reason": f"it could not be checked ({pglMessages.formatError(error)})"}
            record["scannerMatch"] = {key: check[key] for key in ("match", "differenceMM", "reason")}
            if not check["match"]:
                pglMessages.warning(f"This session's scans are not lined up with its {record['tool']} anatomy by their own positions (qforms), so its ROIs and overlays "
                                    f"are not shown on them yet: {check['reason']}. Run pglActionsMRI.mriAlignToCanonical to align them to the anatomy.", level=1)
        self.canonicalSession = record
        # with its scanner space the canonical one, each scan's qform places it there (pglMRIScan.getCanonical)
        for scan in self.scans: self._placeInOwnCanonical(scan)

    # ========================================================================
    def _placeInOwnCanonical(self, scan):
        """Record in a scan (pglMRIScan.getCanonical) that its qform is canonical when this session holds the canonical anatomy and its
        scanner space was found to be the canonical one (scannerMatch, setCanonicalSession), and clear a qform record otherwise (an sform
        into an anatomy, set by mriAlignToCanonical, stays). By setCanonicalSession and add."""
        current = scan.getCanonical()
        matched = self.canonicalSession is not None and (self.canonicalSession.get("scannerMatch") or {}).get("match") is True
        if matched and self.anatomyAlignment is None and scan.getTransforms()["qform"] is not None:
            scan._setCanonical({"anatomyProductID": self.canonicalSession["productIDs"]["anatomy"], "sessionID": None, "databaseName": None, "databaseID": None, "form": "qform"})
        elif current is not None and current.get("form") == "qform":
            scan._setCanonical(None)

    # ========================================================================
    # how far (mm) a scan's qform may be from the reconstruction's record of its input's and still be the same
    SCANNER_MATCH_MM = 1e-3

    def _canonicalScannerMatch(self, canonicalRecord, anatomyProduct, inputImage=None):
        """Whether this session's scanner space is exactly the canonical anatomy's, so scanner2canonical is the identity and no
        registration is needed: {match, scanIndex, differenceMM, reason}.

        FreeSurfer and FastSurfer keep their input's scanner coordinates
        (orig.mgz is resampled, but in the same space), so the space is the
        same when this session has the scan the anatomy was made from
        (canonicalRecord's scanUUID: the same acquisition, not merely one
        placed alike) and that scan's qform (getTransforms) is still the
        one the reconstruction was given: the vox2ras of its copy of its
        input, mri/rawavg.mgz in anatomyProduct, on the same grid, within
        SCANNER_MATCH_MM. Its header is read only to check that. Anything
        else (another acquisition, a changed qform, no rawavg.mgz) is no
        match, and the session is registered with AFNI. inputImage: that
        file itself (the reconstruction's own, before its products are
        committed; see _setCanonicalSession), instead of anatomyProduct's.
        """
        import nibabel as nib

        def result(match, reason, scanIndex=None, difference=None):
            return {"match": match, "scanIndex": scanIndex, "differenceMM": None if difference is None else float(difference), "reason": reason}
        if canonicalRecord is None or not canonicalRecord.get("scanUUID"): return result(False, "the canonical anatomy does not record the scan it was made from")
        found = [index for index, scan in enumerate(self.scans) if scan.uuid == canonicalRecord["scanUUID"]]
        if not found: return result(False, "this session does not have the scan the canonical anatomy was made from")
        index = found[0]
        qform = self.scans[index].getTransforms()["qform"]
        if qform is None: return result(False, f"scan {index}, the one the canonical anatomy was made from, has no qform", index)
        if inputImage is not None:
            path = inputImage if Path(inputImage).is_file() else None
            if path is None: return result(False, "the reconstruction did not write its copy of the scan it was given (mri/rawavg.mgz) to check the scan against", index)
        else:
            if anatomyProduct is None or "mri/rawavg.mgz" not in anatomyProduct.listArtifacts():
                return result(False, "the anatomy does not keep the reconstruction's copy of the scan it was given (mri/rawavg.mgz) to check the scan against", index)
            path = anatomyProduct.getFile("mri/rawavg.mgz")
            if path is None: return result(False, "the anatomy's mri/rawavg.mgz could not be retrieved", index)
        image = nib.load(str(path))
        dims = self.scans[index].getScanSummary().get("scanDims")
        if dims is not None and tuple(int(value) for value in dims[:3]) != tuple(int(value) for value in image.shape[:3]):
            return result(False, f"scan {index} is {' × '.join(str(int(value)) for value in dims[:3])} voxels, but the reconstruction was given {' × '.join(str(value) for value in image.shape[:3])}", index)
        difference = float(np.abs(np.asarray(qform, dtype=float) - np.asarray(image.affine, dtype=float)).max())
        if difference > self.SCANNER_MATCH_MM: return result(False, f"scan {index}'s qform differs from the one the reconstruction was given (by up to {difference:.3g} mm)", index, difference)
        return result(True, f"scan {index} is the scan the canonical anatomy was made from, with the qform it was given (within {max(difference, 1e-9):.1g} mm)", index, difference)

    # ========================================================================
    @staticmethod
    def _checkCanonicalSession(record):
        """Raise ValueError unless record is a valid canonical-session record (setBy is optional: records saved before it was kept lack it)."""
        roles = {"anatomy", "segmentation", "surfaces", "freesurferSubject"}
        if (
            type(record) is not dict or record.get("schemaVersion") != 1 or record.get("tool") not in ("FreeSurfer", "FastSurfer")
            or type(record.get("productIDs")) is not dict or set(record["productIDs"]) != roles
            or not all(type(value) is str and value for value in record["productIDs"].values())
            or any(type(record.get(key)) is not str for key in ("subjectID", "scanUUID"))
            or type(record.get("setBy", "")) is not str
        ):
            raise ValueError("The canonical session record must name its reconstruction's tool, subject, input scan and the product IDs of its anatomy, segmentation, surfaces and freesurferSubject products.")

    # ========================================================================
    def getAnatomySummary(self):
        """Information: How this session relates to the canonical session and which scan it aligns through, and what set each.

        Returns {"canonicalSession": ..., "alignmentScan": ...}, each None
        when not set:
            canonicalSession: {"session": "this", tool, toolVersion,
                scanIndex, scanName, setBy} when this is the canonical session
                (getCanonicalSession), or {"session": its session ID (None:
                this one), scanIndex, scanName, setBy} when aligned to one
                (getAnatomyAlignment).
            alignmentScan: {scanIndex, scanName, setBy, automatic} (from
                getAlignmentScan and the history entry that set it).
        session.print() and the database viewer's session summary show it
        (pglSession._printOverview); saving a checkpoint keeps a copy with it
        so the summary needs no loaded session.
        """
        def scanText(uuid):
            index = next((index for index, scan in enumerate(self.scans) if scan.uuid == uuid), None)
            name = (self.scans[index].name or "").replace("\n", " ").split(": ")[0] if index is not None else None
            return index, name

        canonical = None
        if self.anatomyAlignment is not None:
            index, name = scanText(self.anatomyAlignment["scanUUID"])
            canonical = {"session": self.anatomyAlignment["anatomy"].get("sessionID"), "scanIndex": index, "scanName": name, "setBy": "mriAlignToCanonical"}
        elif self.canonicalSession is not None:
            index, name = scanText(self.canonicalSession["scanUUID"])
            canonical = {"session": "this", "tool": self.canonicalSession["tool"], "toolVersion": self.canonicalSession.get("toolVersion"), "scanIndex": index, "scanName": name, "setBy": self.canonicalSession.get("setBy")}

        alignment = None
        index = self.getAlignmentScan()
        if index is not None:
            # what set it: the latest mriSetAlignmentScan that chose this scan
            session = self._sessionReference() if callable(self._sessionReference) else None
            application = next((entry.actionApplication for entry in reversed(list(getattr(session, "actionHistory", None) or []))
                                if (entry.actionApplication or {}).get("operation") == "setAlignmentScan" and entry.actionApplication.get("applicationStatus") == "applied"), None)
            setBy = "mriSetAlignmentScan" if application is not None and application.get("scanUUID") == self.alignmentScan else None
            automatic = bool((application.get("selection") or {}).get("automatic")) if setBy else None
            alignment = {"scanIndex": index, "scanName": scanText(self.alignmentScan)[1], "setBy": setBy, "automatic": automatic}
        return {"canonicalSession": canonical, "alignmentScan": alignment}

    # ========================================================================
    @staticmethod
    def _anatomySummaryLines(summary, sessionID=None):
        """The summary lines of getAnatomySummary()'s record, kept short: {"Canonical session": its session number (sessionID: this
        session's, for one that is its own canonical session), "Alignment scan": its scan number and file name}."""
        # a checkpoint saved before the summary was kept with it (December 29, 2026): loading it shows them
        if summary == "notRecorded": return {"Canonical session": "Not recorded", "Alignment scan": "Not recorded"}
        canonical, alignment = (summary or {}).get("canonicalSession"), (summary or {}).get("alignmentScan")
        if canonical is None: canonicalText = "Not set"
        # this session (its own reconstruction, or aligned to its own anatomy)
        elif canonical["session"] in ("this", None): canonicalText = str(sessionID) if sessionID is not None else "This session"
        else: canonicalText = str(canonical["session"])
        if alignment is None: alignmentText = "Not set"
        elif alignment.get("scanIndex") is None: alignmentText = "A scan no longer in the session"
        else: alignmentText = f"{alignment['scanIndex']} ({alignment['scanName']})"
        return {"Canonical session": canonicalText, "Alignment scan": alignmentText}

    # ========================================================================
    def getAnatomyAlignment(self):
        """Information: This session's alignment to a canonical anatomy, or None when it has not been aligned.

        Set by pglActionsMRI.mriAlignToCanonical. Returns a copy of the record:
        scanner2canonical, the rigid 4×4 transform (millimeters, RAS) from this
        session's scanner space to the canonical anatomy's; scanUUID, the
        scan that was registered; anatomy, the session and products of the
        anatomy aligned to; method, "AFNI 3dAllineate", or "identity" when
        the session has the scan the anatomy was made from, unchanged, so its
        scanner space is the anatomy's exactly (scannerMatch says how that
        was checked); and the cost function and the AFNI version (None for
        identity).
        The alignment set each scan's sform (scan2canonical) to
        scanner2canonical·qform (scan2scanner) with setSform; read them with
        getTransform(scanNum, "sform") or getTransform(scanNum, "scan2canonical").
        This record is the alignment's history.
        """
        from copy import deepcopy

        return deepcopy(self.anatomyAlignment)

    # ========================================================================
    @staticmethod
    def _checkAnatomyAlignment(record):
        """Raise ValueError unless record is a valid anatomy-alignment record: a rigid 4×4 scanner2canonical, the registered scan and the anatomy."""
        message = "The anatomy alignment must hold a rigid 4×4 scanner2canonical transform, the registered scan's UUID and the anatomy it was aligned to."
        if type(record) is not dict or record.get("schemaVersion") != 1 or type(record.get("scanUUID")) is not str or type(record.get("anatomy")) is not dict:
            raise ValueError(message)
        try:
            matrix = np.asarray(record.get("scanner2canonical"), dtype=float)
        except (TypeError, ValueError):
            raise ValueError(message) from None
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError(message)
        rotation = matrix[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or abs(np.linalg.det(rotation) - 1) > 1e-4:
            raise ValueError(message)

    ################################################################
    # Named transforms between spaces (from2to), computed when asked for
    ################################################################
    # the spaces getTransform knows (AGENTS.md lists what each is); pglMRIROI.getTransform adds roi
    transformSpaces = ("scan", "scanner", "canonical", "orig", "tkr", "talairach")

    # ========================================================================
    @staticmethod
    def _splitTransformName(name, spaces):
        """(from, to) of a transform name from2to, each one of spaces; ValueError otherwise."""
        parts = name.split("2") if isinstance(name, str) else []
        if len(parts) != 2 or not all(part in spaces for part in parts):
            raise ValueError(f"A transform is named from2to, with from and to each one of {', '.join(spaces)} (e.g. {spaces[0]}2{spaces[-1]}); {name!r} is not.")
        return tuple(parts)

    # ========================================================================
    def getTransform(self, scanNum, name=None):
        """Information: One transform, by name: a pglTransform (a 4×4 numpy array that prints itself, xform.print()), or None with a warning.

        name: "qform" or "sform", scan scanNum's header's (voxel indices to
        RAS in mm, as pglMRIScan.getTransforms reads them: after
        pglActionsMRI.mriAlignToCanonical the sform maps to the canonical
        anatomy's scanner RAS), or "from2to" between two of the session's
        spaces (see _getTransform for each): scan (scanNum's voxel indices),
        scanner, canonical, orig, tkr and talairach, e.g. scan2canonical or
        canonical2scan. A transform between spaces that are not a scan's
        needs no scan: getTransform("tkr2canonical"). printTransforms(scanNum)
        prints all of a scan's.

        Example:
            xform = session.mri.getTransform(10, "qform")
            xform.print()
            session.mri.getTransform(10, "scan2canonical").apply([[0, 0, 0]])
            session.mri.getTransform("tkr2canonical")
        """
        if isinstance(scanNum, str) and name is None: scanNum, name = None, scanNum
        # the order before December 31, 2026: getTransform(name, scanNum)
        if isinstance(scanNum, str) and not isinstance(name, str):
            pglMessages.warning(f"getTransform takes the scan first, then the transform's name: getTransform({name!r}, {scanNum!r}).")
            return None
        which = f"{name!r}" + (f" of scan {scanNum}" if scanNum is not None else "")
        try:
            transform = self._getTransform(name, scanNum)
        except Exception as error:
            pglMessages.warning(f"No transform {which}: {pglMessages.formatError(error)}")
            return None
        if transform is None:
            spaces = {"scan"} if name in ("qform", "sform") else set(str(name).split("2"))
            reasons = []
            if name in ("qform", "sform"): reasons.append(f"scan {scanNum}'s header leaves its {name} uncoded (code 0), or its spatial units are unknown")
            elif "scan" in spaces and spaces & {"canonical", "orig", "tkr", "talairach"} and self.scans[scanNum].getCanonical() is None:
                reasons.append(f"scan {scanNum} is not placed in a canonical anatomy (pglActionsMRI.mriAlignToCanonical places it)")
            elif "scanner" in spaces and spaces & {"canonical", "orig", "tkr", "talairach"} and self._scanner2canonical() is None:
                reasons.append("the session is not aligned to a canonical anatomy (pglActionsMRI.mriAlignToCanonical)")
            if "talairach" in spaces: reasons.append("the canonical anatomy kept no talairach.xfm")
            pglMessages.warning(f"There is no transform {which}" + (f": {'; or '.join(reasons)}." if reasons else "."))
        return transform

    # ========================================================================
    def printTransforms(self, scanNum=None):
        """Information: Print a scan's transforms, each with where it goes from and to, its matrix and voxel size: its header's qform and
        sform (with their codes), and those from its voxels to each space it can be placed in (scan2scanner, scan2canonical, scan2orig,
        scan2tkr, scan2talairach; those it has none to say so). Then how to get one (getTransform). scanNum: by default the alignment
        anatomy, as display() opens.

        Example:
            session.mri.printTransforms(10)
        """
        if scanNum is None: scanNum = self._displayScan()
        if type(scanNum) is not int or not 0 <= scanNum < len(self.scans):
            pglMessages.warning(f"scanNum is a scan of the session (0 through {len(self.scans) - 1}), not {scanNum!r}.")
            return
        pglMessages.printHeader(f"Scan {scanNum}: {self.scans[scanNum]._getScanLabel()[0] or self.scans[scanNum].name} · transforms")
        for name in ("qform", "sform", "scan2scanner", "scan2canonical", "scan2orig", "scan2tkr", "scan2talairach"):
            try:
                transform = self._getTransform(name, scanNum)
            except Exception:
                transform = None
            if transform is None:
                pglMessages.print(f"{name}: none")
                continue
            pglMessages.print(name)
            for line in transform._lines(): pglMessages.print(line)
        pglMessages.printHeader()
        pglHelp.printCommands([(f"xform = session.mri.getTransform({scanNum}, \"qform\")", "One of them, by name (a 4×4 numpy array)"),
                               ("xform.print()", "What it is, and what you can do with it"),
                               (f"xform = session.mri.getTransform({scanNum}, \"canonical2scan\")", "Any from2to between spaces: scan, scanner, canonical, orig, tkr, talairach"),
                               ("xform.apply(points)", "Points (n × 3) moved through it")], more="session.mri.getTransform")

    # ========================================================================
    def getSidecar(self, scanNum):
        """Information: A scan's sidecar (its acquisition parameters, BIDS fields as dcm2niix writes them) as a dict, without the fields
        that describe or name people; {} when it has none; None with a warning for a scan not in the session. printSidecar(scanNum)
        prints it, grouped.

        Example:
            session.mri.getSidecar(16)["RepetitionTime"]
        """
        if type(scanNum) is not int or not 0 <= scanNum < len(self.scans):
            pglMessages.warning(f"scanNum is a scan of the session (0 through {len(self.scans) - 1}), not {scanNum!r}.")
            return None
        return self.scans[scanNum].getSidecar()

    # ========================================================================
    def printSidecar(self, scanNum=None):
        """Information: Print a scan's sidecar, grouped (pglMRIScan.printSidecar). scanNum: by default the alignment anatomy.

        Example:
            session.mri.printSidecar(16)
        """
        if scanNum is None: scanNum = self._displayScan()
        if type(scanNum) is not int or not 0 <= scanNum < len(self.scans):
            pglMessages.warning(f"scanNum is a scan of the session (0 through {len(self.scans) - 1}), not {scanNum!r}.")
            return
        self.scans[scanNum].printSidecar()

    # ========================================================================
    def _getTransform(self, name, scanIndex=None):
        """The 4×4 transform name between two of a session's spaces (a pglTransform), computed from the recorded ones; None when the
        session has none; raises for a name or scan that is not one. getTransform's work, and what PGL's own code uses (getTransform
        warns).

        name "qform" or "sform": scanIndex's header's (pglMRIScan.getTransforms).
        Spaces: scan (scanIndex's voxel indices), scanner (this session's
        scanner RAS in mm, the space of its qforms), canonical (the
        canonical anatomy's scanner RAS, which ROIs are in), orig (the voxel
        indices of the canonical anatomy's FreeSurfer orig.mgz), tkr
        (FreeSurfer's tkregister RAS, the space of its surface vertices) and
        talairach (FreeSurfer's Talairach space, which is MNI305 RAS in mm,
        through the reconstruction's mri/transforms/talairach.xfm).
        Only these are recorded: each scan's qform (scan2scanner) and the
        transform its canonical record names (scan2canonical: the sform set
        by mriAlignToCanonical, or the qform in the session holding the
        canonical anatomy; pglMRIScan.getTransform reads both), the
        alignment's scanner2canonical (getAnatomyAlignment()), and orig.mgz's
        vox2ras and vox2ras-tkr (orig2canonical, orig2tkr), kept with the
        canonical anatomy's product, and its talairach.xfm
        (canonical2talairach, a file of that product). Every other transform, such as
        canonical2scan or tkr2canonical, is an inverse or composition of
        those, made when asked for. Returns None when the session has no
        such transform: scan2canonical of a scan not placed in a canonical
        anatomy, a scan with no qform in known units, or talairach when the
        reconstruction kept no talairach.xfm.
        """
        if name in ("qform", "sform"):
            if type(scanIndex) is not int or not 0 <= scanIndex < len(self.scans): raise ValueError(f"{name} needs scanNum, a scan in the session (0 through {len(self.scans) - 1}).")
            return self.scans[scanIndex].getTransform(name)
        source, target = self._splitTransformName(name, self.transformSpaces)
        if "scan" in (source, target) and (type(scanIndex) is not int or not 0 <= scanIndex < len(self.scans)):
            raise ValueError(f"{name} needs scanNum, a scan in the session (0 through {len(self.scans) - 1}).")
        scanNum = scanIndex if "scan" in (source, target) else None
        if source == target: return pglTransform(np.eye(4), name, scanNum=scanNum)
        # a scan's own spaces: from the scan (its qform, and the transform its canonical record names)
        if "scan" in (source, target) and {source, target} <= {"scan", "scanner", "canonical"}: return self.scans[scanIndex].getTransform(name)
        # anything else meets in canonical space
        def toCanonical(space):
            if space == "canonical": return np.eye(4)
            if space == "scan": return self.scans[scanIndex].getTransform("scan2canonical")
            if space == "scanner": return self._scanner2canonical()
            found = self._canonicalAnatomyProducts()
            if found is None: return None
            if space == "talairach": return self._anatomyTalairach(found[1]["anatomy"])
            return self._anatomyTransforms(found[1]["anatomy"])[space]
        sourceToCanonical, targetToCanonical = toCanonical(source), toCanonical(target)
        if sourceToCanonical is None or targetToCanonical is None: return None
        return pglTransform(np.linalg.inv(np.asarray(targetToCanonical, dtype=float)) @ np.asarray(sourceToCanonical, dtype=float), name, scanNum=scanNum)

    # ========================================================================
    @staticmethod
    def _anatomyTransforms(anatomyProduct):
        """{orig: orig2canonical, tkr: tkr2canonical} of a canonical anatomy product (FreeSurfer's or FastSurfer's): orig.mgz's vox2ras
        and vox2ras-tkr as the reconstruction recorded them (its metadata's coordinates), with tkr2canonical = orig2canonical · inv(orig2tkr).
        The one place these are read: getTransform and pglMRIROI.getTransform use it."""
        coordinates = (anatomyProduct.metadata or {}).get("coordinates") or {}
        # reconstructions made before December 29, 2026 named them vox2ras and vox2rasTkr (FreeSurfer's names)
        orig2scanner, orig2tkr = coordinates.get("orig2scanner", coordinates.get("vox2ras")), coordinates.get("orig2tkr", coordinates.get("vox2rasTkr"))
        if orig2scanner is None or orig2tkr is None: raise ValueError(f"The canonical anatomy {anatomyProduct.name!r} does not record orig.mgz's transforms: run mriFreeSurfer or mriFastSurfer again.")
        orig2canonical, orig2tkr = np.asarray(orig2scanner, dtype=float), np.asarray(orig2tkr, dtype=float)
        return {"orig": orig2canonical, "tkr": orig2canonical @ np.linalg.inv(orig2tkr)}

    # ========================================================================
    # talairach2canonical of each canonical anatomy product read (by product ID): its talairach.xfm, read once
    _talairachTransforms = {}

    # ========================================================================
    @classmethod
    def _anatomyTalairach(cls, anatomyProduct):
        """talairach2canonical of a canonical anatomy product: the inverse of its mri/transforms/talairach.xfm, which FreeSurfer
        records as the linear transform from orig.mgz's scanner RAS (canonical) to its Talairach space (MNI305 RAS, mm); None when
        the reconstruction kept none. The one place it is read (getTransform and pglMRIROI.getTransform use it); read once per product."""
        key = anatomyProduct.productID
        if key not in cls._talairachTransforms:
            role = "mri/transforms/talairach.xfm"
            path = anatomyProduct.getFile(role) if role in anatomyProduct.listArtifacts() else None
            cls._talairachTransforms[key] = None if path is None else np.linalg.inv(cls._readXfm(path))
        found = cls._talairachTransforms[key]
        return None if found is None else found.copy()

    # ========================================================================
    @staticmethod
    def _readXfm(path):
        """The 4×4 matrix of an MNI .xfm file's linear transform (FreeSurfer's talairach.xfm): the three rows after "Linear_Transform =", with 0 0 0 1 below."""
        from pathlib import Path

        text = Path(path).read_text()
        start = text.find("Linear_Transform")
        if start < 0: raise ValueError(f"{path} holds no Linear_Transform.")
        numbers = [float(value) for value in text[text.index("=", start) + 1:].replace(";", " ").split()[:12]]
        if len(numbers) != 12: raise ValueError(f"{path}'s Linear_Transform is not three rows of four numbers.")
        return np.vstack([np.asarray(numbers).reshape(3, 4), [0, 0, 0, 1]])

    # ========================================================================
    def _holdsCanonical(self):
        """Whether this session holds the canonical anatomy itself (and is not aligned to another), so its scanner space is canonical."""
        return self.canonicalSession is not None and self.anatomyAlignment is None

    # ========================================================================
    def _canonicalProductIDs(self):
        """The product IDs of the canonical anatomy this session is in ({anatomy, surfaces, ...}): its own (getCanonicalSession), else
        the one it is aligned to (getAnatomyAlignment), else {}. ROIs on that anatomy, and scans placed in it (pglMRIScan.getCanonical),
        are shown together."""
        if self._holdsCanonical(): return dict(self.canonicalSession["productIDs"])
        if self.anatomyAlignment is not None: return dict(self.anatomyAlignment["anatomy"].get("productIDs") or {})
        return {}

    # ========================================================================
    def _canonicalAnatomyID(self):
        """The product ID of the canonical anatomy this session is in (_canonicalProductIDs), or None."""
        return self._canonicalProductIDs().get("anatomy")

    # ========================================================================
    def _scanner2canonical(self):
        """scanner2canonical: the alignment's (getAnatomyAlignment), the identity in the session holding the canonical anatomy, else None."""
        if self.anatomyAlignment is not None: return np.asarray(self.anatomyAlignment["scanner2canonical"], dtype=float)
        return np.eye(4) if self._holdsCanonical() else None

    ################################################################
    # ROIs: by group and name, each in an ROI product
    ################################################################
    @property
    def rois(self):
        """Information: The session's ROIs, by group and then name: session.mri.rois.benson.lV1 (names ignore case), or rois["benson"]["lV1"].
        Printing it lists them, with the checkpoint of those that come from the one holding the canonical anatomy. The same ROIs as
        listROIs() and getROI(group, name)."""
        return pglMRIROIs(self)

    # ========================================================================
    def listROIs(self):
        """Information: The session's ROI names by group: {group: [name, ...]}.

        The session's own ROIs, then those of the checkpoint holding the
        canonical anatomy it is aligned to (getAnatomyAlignment), when that
        is another checkpoint: only its ROIs on the canonical anatomy this
        session is in (for surface vertex ROIs, on its surfaces too), and
        not its groups named like one of the session's own, which win.
        Reading them loads that checkpoint the first time (its last two are
        kept); its ROIs themselves are retrieved only when asked for
        (getROI). getROI(group, name).checkpoint says where an ROI is from.

        Each group's visual areas come in the visual hierarchy's order
        (pglMRIROI.areaRank, by the name without its hemisphere: V1, lV1 and
        rV1, then V2, ...), then its other ROIs in the order they were made.
        printROIs() prints them laid out by area and hemisphere.
        """
        def ordered(names):
            ranks = [pglMRIROI.areaRank(pglMRIROI.stem(name)) for name in names]
            return [name for _, _, name in sorted((rank if rank is not None else len(names) + 1000, position, name) for position, (name, rank) in enumerate(zip(names, ranks)))]
        return {group: ordered(list(names)) for group, names in self._roiTable().items()}

    # ========================================================================
    def getROI(self, group, name):
        """Information: The ROI name of group (both ignoring case) as a pglMRIROI, or None with a warning when the session has no such ROI.

        The same ROIs as listROIs(): the session's own, and those of the
        checkpoint holding its canonical anatomy (the ROI's checkpoint says
        which: None for the session's own, else that checkpoint's ID).
        Its voxels (coords), its transforms (getTransform, e.g. "roi2canonical"
        or "roi2scan") and its voxels in a scan (getScanCoords, getMask) are
        read from its product when asked for.
        """
        return self._roiFromTable(self._roiTable(), group, name)

    # ========================================================================
    def printROIs(self):
        """Information: Print the session's ROIs by group (listROIs), to pick one for getROI(group, name).

        A group whose areas come in both hemispheres (an atlas such as
        benson's: lV1, rV1 and V1) is laid out as the volume viewer's ROIs
        dialog lays it out (pglMRIROI.hemisphereRows): one area per row,
        its ROIs of both hemispheres, of the left and of the right side by
        side, the areas in the visual hierarchy's order under their family
        (early visual, lateral occipital, ...). Another group lists its
        ROIs, with their labels. Each group says how many ROIs it has, of
        which kind, and the checkpoint it is from when not this session.
        Names are in their colors (their family's, else their own) where
        the output shows colors (a notebook or a terminal).

        Example:
            session.mri.printROIs()
            roi = session.mri.getROI("benson", "lV1")
        """
        table = self._roiTable()
        if not table:
            pglMessages.print("No ROIs (an action such as pglActionsMRI.mriBensonAtlas makes them).")
            return
        colored = pglMessages._outputShowsColor()

        def paint(roi, width):
            """roi's name padded to width, in its color when the output shows colors."""
            padding = " " * max(width - len(roi.name), 0)
            if not colored: return roi.name + padding
            red, green, blue = (int(round(255 * float(value))) for value in (roi.groupColor or roi.color))
            return f"\x1b[38;2;{red};{green};{blue}m{roi.name}\x1b[0m" + padding

        pglMessages.print("ROIs, by group:")
        for group, names in self.listROIs().items():
            rois = [roi for roi in (self._roiFromTable(table, group, name) for name in names) if roi is not None]
            if not rois: continue
            names = [roi.name for roi in rois]
            kinds = sorted({"surface vertices" if roi.roiType == "vertices" else "voxels" for roi in rois})
            notes = [f"{len(rois)} ROI{'' if len(rois) == 1 else 's'}", " and ".join(kinds)] + [f"from checkpoint {checkpoint}" for checkpoint in sorted({roi.checkpoint for roi in rois if roi.checkpoint is not None})]
            pglMessages.print(f"\n{group}  ({', '.join(notes)})")
            rows = pglMRIROI.hemisphereRows([(roi.name, roi.hemisphere) for roi in rois])
            # an atlas's areas, in both hemispheres: a row per area, under its family
            if any(sum(cell is not None for cell in cells) > 1 for _, cells in rows):
                families = [rois[next(cell for cell in cells if cell is not None)].colorGroup for _, cells in rows]
                families = [family or ("other" if any(families) else "") for family in families]
                familyWidth, cellWidth = max(len(family) for family in families), max(len(name) for name in names) + 3
                pglMessages.print(" " * (familyWidth + 4) + "".join(f"{title:<{cellWidth}}" for title in ("Both", "Left", "Right")).rstrip())
                for number, ((_, cells), family) in enumerate(zip(rows, families)):
                    shown = family if number == 0 or family != families[number - 1] else ""
                    pglMessages.print((f"  {shown:<{familyWidth}}  " + "".join(" " * cellWidth if cell is None else paint(rois[cell], cellWidth) for cell in cells)).rstrip())
            else:
                width = max(len(name) for name in names) + 3
                for roi in rois: pglMessages.print(f"  {paint(roi, width)}{roi.label if roi.label != roi.name else ''}".rstrip())
        group = next(iter(self.listROIs().items()))
        pglHelp.printCommands([(f"roi = session.mri.getROI(\"{group[0]}\", \"{group[1][0]}\")", "An ROI, by group and name"),
                               ("roi.print()", "What the ROI is, and what you can do with it")])

    # ========================================================================
    def _roiTable(self):
        """Where each of the session's ROIs is (listROIs, getROI, rois, the viewer's ROIs): {group: {name: (pglMRI holding its record,
        checkpoint: None for this session, else the ID of the checkpoint holding the canonical anatomy)}}, this session's groups first.
        The other checkpoint's ROIs are those on this session's canonical anatomy (_canonicalProductIDs), in groups this session has
        not; one that cannot be read, or is on another anatomy, is left out with a warning."""
        table = {group: {name: (self, None) for name in records} for group, records in self.roiRecords.items()}
        try:
            found = self._canonicalAnatomySession()
        except Exception as error:
            pglMessages.warning(f"The ROIs of the checkpoint holding the canonical anatomy are left out: {pglMessages.formatError(error)}", level=1)
            found = None
        if found is None or found[0] is self._getSession(required=False) or found[0].mri is None: return table
        session, mri = found[0], found[0].mri
        canonical, own = self._canonicalProductIDs(), {group.lower() for group in table}
        elsewhere, problems = [], []
        for group, records in mri.roiRecords.items():
            # the session's own group of that name wins
            if group.lower() in own: continue
            for name, record in records.items():
                try:
                    roi = pglMRIROI(mri, group, name, record["productID"], record["key"])
                    anatomy = roi.canonical or {}
                    onAnatomy = anatomy.get("anatomyProductID") is not None and anatomy["anatomyProductID"] == canonical.get("anatomy")
                    if onAnatomy and (roi.roiType != "vertices" or anatomy.get("surfacesProductID") == canonical.get("surfaces")): table.setdefault(group, {})[name] = (mri, session.sessionID)
                    else: elsewhere.append(f"{group}.{name}")
                except Exception as error:
                    problems.append(f"ROI {group}.{name} of checkpoint {session.sessionID} is left out: {pglMessages.formatError(error)}")
        if elsewhere: problems.append(f"ROIs {', '.join(elsewhere)} of checkpoint {session.sessionID} are on another canonical anatomy than the one this session is in, so they are left out.")
        # each said once for this session, not at every listROIs or getROI
        warned = self.__dict__.setdefault("_roiWarnings", set())
        for problem in problems:
            if problem not in warned: warned.add(problem); pglMessages.warning(problem, level=1)
        return table

    # ========================================================================
    def _roiFromTable(self, table, group, name):
        """getROI's ROI from _roiTable's table (its pglMRI's record, with its checkpoint), or None with a warning."""
        groupName = next((key for key in table if key.lower() == str(group).lower()), None)
        if groupName is None:
            pglMessages.warning(f"The session has no ROI group {group!r}. Its groups: {', '.join(table) or 'none'}.")
            return None
        roiName = next((key for key in table[groupName] if key.lower() == str(name).lower()), None)
        if roiName is None:
            pglMessages.warning(f"ROI group {groupName!r} has no ROI {name!r}. Its ROIs: {', '.join(table[groupName]) or 'none'}.")
            return None
        mri, checkpoint = table[groupName][roiName]
        record = mri.roiRecords[groupName][roiName]
        return pglMRIROI(mri, groupName, roiName, record["productID"], record["key"], checkpoint=checkpoint, askedOf=self)

    # ========================================================================
    def setROIs(self, group, productID, names):
        """Actions: Make group the ROIs names (keys of the "rois" metadata of ROI product productID, of this session), replacing the group's
        earlier ROIs. Called by the actions that make ROIs (e.g. pglActionsMRI.mriBensonAtlas)."""
        records = {name: {"productID": productID, "key": name} for name in names}
        self._checkROIRecords({group: records})
        self.roiRecords = {**{key: value for key, value in self.roiRecords.items() if key.lower() != group.lower()}, group: records}

    # ========================================================================
    def removeROIs(self, group):
        """Actions: Remove ROI group group (its products stay in the session's history)."""
        self.roiRecords = {key: value for key, value in self.roiRecords.items() if key.lower() != str(group).lower()}

    # ========================================================================
    @staticmethod
    def _checkROIRecords(records):
        """Raise ValueError unless records is {group: {name: {"productID": text, "key": text}}} with identifier group and ROI names."""
        identifier = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
        if type(records) is not dict: raise ValueError("The ROI records must be a dict of groups.")
        for group, rois in records.items():
            if type(group) is not str or not identifier.fullmatch(group): raise ValueError(f"An ROI group name must be an identifier (letters, digits, _), not {group!r}.")
            if type(rois) is not dict or not rois: raise ValueError(f"ROI group {group!r} must name its ROIs.")
            for name, record in rois.items():
                if type(name) is not str or not identifier.fullmatch(name): raise ValueError(f"An ROI name must be an identifier (letters, digits, _), not {name!r}.")
                if type(record) is not dict or set(record) != {"productID", "key"} or not all(type(value) is str and value for value in record.values()):
                    raise ValueError(f"ROI {group}.{name} must name its product (productID) and its key in that product.")

    # ========================================================================
    def print(self, show="matched", *, match=None, scanNum=None, verbose=False, displayXform=False, readHeaders=True):
        """Information: Print aligned geometry summaries for all or matching scans.

        show (the first argument, named or not) picks the scans, as the
        database viewer's scans column does (SCAN_SETS): "matched" (the default), the scans matched to the
        session's runs (all of them, with a note, when none are matched);
        "all", every scan; "alignmentScan", the session's alignment scan
        (getAlignmentScan). scanNum instead selects scans by number, one or
        a list: zero-based session.mri.scans indices, the same ones that
        display(), getDataMatrix(), and scanIndices= take. match optionally
        selects, of those, scans whose acquisition label contains the
        supplied string, ignoring case. Filtering occurs before header reads.
        Scans retain their original numbers and collection order.

        The compact view aligns scan numbers and information columns across
        selected scans. It prints the acquisition label first, followed by
        HH:MM and scan info, then the date, timezone, and filename.

        Uses Flywheel's session timezone, falling back to computer-local time.
        Naive timestamps remain unchanged and are labeled explicitly.

        verbose=True puts acquisition time, dimensions, slice orientation,
        and file details on separate lines, followed by transform codes and
        the acquisition, acceleration, and readout parameters. Converted DICOM
        scans show the source file and the saved NIfTI with their own sizes.
        Acquisition parameters come from the sidecar when available, with TR
        also available from the header.
        Duration uses AcquisitionDuration or an estimate from volume count
        and TR. Orientation uses a scanner-space qform or sform.
        displayXform=True displays the qform and sform matrices.
        readHeaders=False avoids opening source files.

        Voxel dimensions and FOV use millimeters.
        Transform matrices retain the original header's spatial units.

        Example:
            session.mri.print()
            session.mri.print("all")
            session.mri.print("alignmentScan", verbose=True)
            session.mri.print(scanNum=0, verbose=True)
            session.mri.print(match="nsdmini")
        """
        import math
        from numbers import Integral
        from pathlib import Path
        from .pglProgress import pglProgress

        if match is not None and not isinstance(match, str):
            raise TypeError("match must be a string or None.")

        scans = list(self.scans)
        if not scans:
            print("No MRI scans.")
            return

        scanNumbers = None
        modes = dict(self.SCAN_SETS)
        if scanNum is None and show not in modes:
            hint = f" (scanNum={show!r} picks scans by number)" if not isinstance(show, str) else ""
            pglMessages.warning(f"show is one of {', '.join(repr(mode) for mode in modes)}, not {show!r}{hint}.")
            return
        if scanNum is None and show == "alignmentScan":
            index = self.getAlignmentScan()
            if index is None:
                print("This session has no alignment scan (pglActionsMRI.mriSetAlignmentScan sets one).")
                return
            scanNumbers = {index}
        elif scanNum is None and show == "matched":
            session = self._getSession(required=False)
            if session is not None and session.scanRunCorrespondence is not None:
                try:
                    correspondence = session._validateScanRunCorrespondence(session.scanRunCorrespondence)
                except (TypeError, ValueError) as error:
                    pglMessages.warning(f"Could not use the saved scan/run matches: {error} Use show=\"all\" to show every scan.")
                    return
                matchedUUIDs = {pair["scanUUID"] for pair in correspondence["pairs"]}
                scanNumbers = {index for index, scan in enumerate(scans) if scan.uuid in matchedUUIDs}
            if not scanNumbers:
                print("No scans are matched to runs, so all of them are listed (show=\"all\").")
                scanNumbers = None
        elif scanNum is not None:
            requested = scanNum if isinstance(scanNum, (list, tuple)) else [scanNum]
            if any(isinstance(number, bool) or not isinstance(number, Integral) or not 0 <= number < len(scans) for number in requested):
                pglMessages.warning(f"Set scanNum to a displayed scan number, or a list of zero-based numbers between 0 and {len(scans) - 1} (show=\"all\" lists every scan).")
                return
            if not requested:
                print("No MRI scan numbers were selected.")
                return
            scanNumbers = set(requested)

        def formatNumber(value):
            """Format finite numbers without unnecessary trailing zeros."""
            if type(value) not in (int, float) or not math.isfinite(value): return "unknown"
            return f"{value:.6g}"

        def formatVector(values):
            return "unknown" if values is None else "[" + ", ".join(formatNumber(value) for value in values) + "]"

        # ====================================================================
        def formatParameter(value, unit="", scale=1):
            """Format sidecar numbers, multi-echo values, or short labels."""
            if not unit and isinstance(value, str): return " ".join(value.split()) or None
            values = value if isinstance(value, list) else [value]
            if not values or any(type(item) not in (int, float) for item in values): return None
            try:
                numbers = [formatNumber(item * scale) for item in values]
            except OverflowError:
                return None
            if "unknown" in numbers: return None
            text = "[" + ", ".join(numbers) + "]" if isinstance(value, list) else numbers[0]
            return f"{text}{unit}"

        # ====================================================================
        def printParameters(label, parameters):
            values = ", ".join(f"{name}={value}" for name, value in parameters if value is not None)
            print(f"   {label}: {values or 'unknown'}")

        # ====================================================================
        def formatDuration(summary, sidecar):
            duration = sidecar.get("AcquisitionDuration")
            estimated = False
            try:
                if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
                    dimensions = summary["scanDims"]
                    tr = summary["trSeconds"]
                    if dimensions is None or dimensions[3] <= 1 or tr is None or sidecar.get("VolumeTiming") is not None:
                        return "unknown"
                    duration = dimensions[3] * tr
                    estimated = True
                if not math.isfinite(duration): return "unknown"
                minutes, seconds = divmod(round(duration, 1), 60)
            except OverflowError:
                return "unknown"
            text = f"{int(minutes)}m {seconds:g}s" if minutes else f"{duration:.3g}s"
            return f"~{text}" if estimated else text

        # ====================================================================
        def printAcquisition(summary, sidecar, phase, readout, fieldStrength):
            printParameters("Acquisition", (
                ("TR", formatParameter(summary["trSeconds"], "s") or "unknown"),
                ("TE", formatParameter(sidecar.get("EchoTime"), "ms", 1000) or "unknown"),
                ("flipAngle", formatParameter(sidecar.get("FlipAngle"), "°") or "unknown"),
                ("TI", formatParameter(sidecar.get("InversionTime"), "ms", 1000)),
                ("fieldStrength", formatParameter(fieldStrength, "T")),
            ))
            printParameters("Acceleration", (
                ("inPlane", formatParameter(sidecar.get("ParallelReductionFactorInPlane"), "×")),
                ("slice (multiband)", formatParameter(sidecar.get("MultibandAccelerationFactor"), "×")),
                ("outOfPlane (3D)", formatParameter(sidecar.get("ParallelReductionFactorOutOfPlane"), "×")),
                ("technique", formatParameter(sidecar.get("ParallelAcquisitionTechnique"))),
                ("partialFourier", formatParameter(sidecar.get("PartialFourier"))),
                ("phaseEncode", phase),
            ))
            printParameters("Readout", (
                ("vendorEchoSpacing", formatParameter(sidecar.get("VendorReportedEchoSpacing"), "ms", 1000)),
                ("effectiveEchoSpacing", formatParameter(sidecar.get("EffectiveEchoSpacing"), "ms", 1000)),
                ("direction", readout),
                ("effectiveReadoutTime", formatParameter(sidecar.get("TotalReadoutTime"), "ms", 1000)),
                ("dwellTime", formatParameter(sidecar.get("DwellTime"), "µs", 1_000_000)),
                ("pixelBandwidth", formatParameter(sidecar.get("PixelBandwidth"), "Hz/pixel")),
                ("phaseEncodeBandwidth", formatParameter(sidecar.get("BandwidthPerPixelPhaseEncode"), "Hz/pixel")),
                ("echoTrainLength", formatParameter(sidecar.get("EchoTrainLength"))),
            ))

        # ====================================================================
        def formatXformCode(form, code):
            descriptions = {
                0: "uncoded, arbitrary coordinates",
                1: "scanner-based anatomical coordinates",
                2: "aligned anatomical coordinates",
                3: "Talairach–Tournoux atlas coordinates",
                4: "MNI152 normalized coordinates",
                5: "other standard template coordinates",
            }
            if code is None: return f"{form}_code=unknown"
            return f"{form}_code={code} ({descriptions.get(code, 'unrecognized NIfTI transform code')})"

        # ====================================================================
        def xformsMatch(summary):
            if summary["qform_code"] is None or summary["qform_code"] != summary["sform_code"]: return False
            try:
                qform = np.asarray(summary["qform"], dtype=float)
                sform = np.asarray(summary["sform"], dtype=float)
            except (TypeError, ValueError, OverflowError):
                return False
            # Quaternion reconstruction and stored affine rows round differently.
            return qform.shape == sform.shape == (4, 4) and np.isfinite(qform).all() and np.allclose(qform, sform, rtol=0, atol=1e-5)

        def printMatrix(matrix):
            """Print a 4x4 matrix with aligned columns."""
            if not isinstance(matrix, list) or len(matrix) != 4:
                print("      unknown")
                return
            if any(not isinstance(row, list) or len(row) != 4 for row in matrix):
                print("      unknown")
                return

            rows = [[formatNumber(value) for value in row] for row in matrix]
            widths = [max(len(row[column]) for row in rows) for column in range(4)]

            for row in rows:
                columns = "  ".join(value.rjust(width) for value, width in zip(row, widths))
                print(f"      [{columns}]")

        # ====================================================================
        def getFileSize(scan, sourceSize, *, preferSource=False):
            """Return the backing, local, or source file's size in bytes."""
            size = None

            # Prefer the backing's recorded byte count when available.
            if scan._backing is not None:
                identity = scan._backing.expectedIdentity
                if identity is not None: size = identity["size_bytes"]

            # The compact summary can display Flywheel's source file size.
            if size is None and preferSource: size = sourceSize

            # Local files require only a filesystem stat, not a payload read.
            if size is None and scan.localPath:
                try:
                    size = Path(scan.localPath).expanduser().stat().st_size
                except OSError:
                    pass

            return sourceSize if size is None else size

        # ====================================================================
        def formatFileSize(size):
            """Format stored file size in MB or GB with one significant digit."""
            if type(size) is not int or size < 0: return "unknown"

            # Use decimal units and round to one significant digit.
            value, unit = (size / 1_000_000, "MB") if size < 1_000_000_000 else (size / 1_000_000_000, "GB")
            rounded = float(f"{value:.1g}")
            return f"{rounded:,.0f} {unit}" if rounded >= 1 or rounded == 0 else f"{rounded:g} {unit}"

        # ====================================================================
        def getVerboseFiles(scan, filename, sourceSize):
            """Identify the original DICOM and the NIfTI used by this scan."""
            conversion = scan.sourceMetadata.get("conversion", {})
            originalFile = conversion.get("sourceFile") if isinstance(conversion, dict) else None
            savedPath = scan._backing.path if scan._backing is not None else scan.localPath
            savedFile = Path(savedPath).name if savedPath else filename
            if originalFile and not savedPath: savedFile = conversion.get("outputFile") or "unknown"
            savedSize = getFileSize(scan, None if originalFile else sourceSize)
            files = []
            if originalFile: files.append(("originalFile", originalFile, sourceSize))
            files.append(("savedFile", savedFile, savedSize))
            return [f"   {label}: {name}  size={formatFileSize(size).replace(' ', '')}" for label, name, size in files]

        def formatAcquisitionTime(scan):
            """Return separate HH:MM and date/timezone strings.

            Missing or unusable session timezones fall back to computer-local
            time. Naive timestamps remain unchanged; their timezone is unknown.
            Original source metadata is never modified.
            """
            from datetime import datetime
            from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

            # Use the scan acquisition timestamp, not database creation time.
            metadata = scan.sourceMetadata
            if not isinstance(metadata, dict): return "unknown", "unknown"

            acquisition = metadata.get("acquisition", {})
            timestamp = acquisition.get("timestamp") if isinstance(acquisition, dict) else None

            if isinstance(timestamp, datetime):
                acquired = timestamp
            elif isinstance(timestamp, str) and timestamp.strip():
                # Accept ISO timestamps, including UTC timestamps ending in Z.
                try:
                    acquired = datetime.fromisoformat(timestamp.strip().replace("Z", "+00:00"))
                except ValueError:
                    return "unknown", "unknown"
            else:
                return "unknown", "unknown"

            # Do not guess the meaning of a timestamp without an offset.
            if acquired.tzinfo is None or acquired.utcoffset() is None:
                return acquired.strftime("%H:%M"), f"{acquired:%m/%d/%Y} (timezone unspecified)"

            sessionMetadata = metadata.get("session", {})
            sessionTimezone = sessionMetadata.get("timezone") if isinstance(sessionMetadata, dict) else None
            displayTimestamp = None

            if isinstance(sessionTimezone, str) and sessionTimezone.strip():
                try:
                    displayTimestamp = acquired.astimezone(ZoneInfo(sessionTimezone.strip()))
                except (ZoneInfoNotFoundError, ValueError, OverflowError, OSError):
                    pglMessages.warning(f"Could not use scanner-session timezone {sessionTimezone!r} for {scan.name!r}; falling back to computer-local time.", level=1)

            # Absent or empty timezone metadata is an ordinary fallback.
            if displayTimestamp is None:
                try:
                    displayTimestamp = acquired.astimezone()
                except (ValueError, OverflowError, OSError):
                    displayTimestamp = acquired
                    pglMessages.warning(f"Could not convert acquisition time for {scan.name!r} to computer-local time; retaining the source timezone.", level=1)

            timezoneLabel = displayTimestamp.tzname() or displayTimestamp.strftime("%z")
            return displayTimestamp.strftime("%H:%M"), f"{displayTimestamp:%m/%d/%Y} ({timezoneLabel})"

        # Filter labels before reading headers or gathering file information.
        # Preserve original scan numbers rather than renumbering matches.
        selectedScans = []
        matchText = match.casefold() if match is not None else None

        for index, scan in enumerate(scans):
            if scanNumbers is not None and index not in scanNumbers: continue
            label, filename = scan._getScanLabel()
            if matchText is not None and matchText not in label.casefold(): continue
            selectedScans.append((index, scan, label, filename))

        if not selectedScans:
            print(f"No MRI scan labels match {match!r}.")
            return

        if match is not None:
            print(f"{len(selectedScans)} of {len(scans)} MRI scans matched {match!r}.")

        if not selectedScans: return

        # Prepare summaries once so every column can use its longest value.
        rows = []
        with pglProgress("Gathering MRI scan information") as progress:
            for position, (index, scan, label, filename) in enumerate(selectedScans):
                # Progress measures completed scans, not downloaded bytes.
                # Header requests can take different amounts of time per scan.
                progress(position / len(selectedScans), f"Reading scan {position + 1}/{len(selectedScans)}: {label}")
                summary = scan.getScanSummary(readHeaders=readHeaders)
                acquisitionTime, acquisitionDate = formatAcquisitionTime(scan)
                fileMetadata = scan.sourceMetadata.get("file", {})
                sourceSize = fileMetadata.get("size") if isinstance(fileMetadata, dict) else None

                rows.append({
                    "index": index,
                    "label": label,
                    "filename": filename,
                    "summary": summary,
                    "sidecar": scan.sidecar,
                    "fieldStrength": scan.getFieldStrength(),
                    "time": acquisitionTime,
                    "date": acquisitionDate,
                    "dims": f"dims={formatVector(summary['scanDims'])}",
                    "voxelDims": f"voxelDims={formatVector(summary['voxelDims'])}mm",
                    "fov": f"fov={formatVector(summary['fov'])}mm",
                    "size": f"size={formatFileSize(getFileSize(scan, sourceSize, preferSource=True))}" if not verbose else "",
                    "files": getVerboseFiles(scan, filename, sourceSize) if verbose else [],
                    "extraDims": f"extraDims={formatVector(summary['extraDims'])}" if summary["extraDims"] else "",
                })

            progress.finish(f"Gathered information for {len(selectedScans)} MRI scans")

        numberWidth = len(str(len(scans) - 1))
        labelWidth = max(len(row["label"]) for row in rows)
        columnNames = ["time", "dims", "voxelDims", "fov", "size"]
        if any(row["extraDims"] for row in rows): columnNames.append("extraDims")
        columnNames.append("date")
        columnWidths = {name: max(len(row[name]) for row in rows) for name in columnNames}

        # Preserve collection order and show zero-based scan indices.
        for row in rows:
            summary = row["summary"]
            heading = f"{row['index']:>{numberWidth}}: {row['label']}"
            if verbose:
                sidecar = row["sidecar"]
                plane, phase, readout = pglMRIScan._getScanOrientation(summary, sidecar)
                acquisitionTime = " ".join(row[name] for name in ("time", "date") if row[name] != "unknown")
                duration = formatDuration(summary, sidecar)
                dimensions = ", ".join(row[name] for name in ("dims", "voxelDims", "fov", "extraDims") if row[name])
                print(heading)
                print(f"   Acquisition time: {acquisitionTime or 'unknown'}, duration={duration}")
                print(f"   Dimensions: {dimensions}")
                print(f"   sliceOrientation: {plane or 'unknown'}")
                for fileLine in row["files"]: print(fileLine)
            else:
                # Keep the ordinary summary on one line without hiding higher axes.
                information = "  ".join(row[name].ljust(columnWidths[name]) for name in columnNames)
                print(f"{heading.ljust(numberWidth + 2 + labelWidth)}  {information} : {row['filename']}")

            # Show both header transform matrices only when requested.
            if verbose or displayXform:
                codes = ", ".join(formatXformCode(form, summary[f"{form}_code"]) for form in ("qform", "sform"))
                note = ", qform and sform are identical" if xformsMatch(summary) else ""
                print(f"   xForms: {codes}{note}")
            if verbose: printAcquisition(summary, sidecar, phase, readout, row["fieldStrength"])
            if displayXform:
                for form in ("qform", "sform"):
                    print(f"   {form} (header spatial units: {summary['spatialUnits']}):")
                    printMatrix(summary[form])

    ################################################################
    # Print a scan's recorded DICOM header
    ################################################################
    # Fields kept although their names mention the patient: they describe the acquisition, not the person
    DICOM_ACQUISITION_FIELDS = ("PatientPosition", "PatientOrientation", "PatientIdentityRemoved", "ImageOrientationPatient", "ImagePositionPatient")
    # Fields that describe or name people (the participant, physicians, operators): never printed
    DICOM_PERSONAL_FIELDS = re.compile(r"Patient|Physician|Operator|Accession|EthnicGroup|Occupation|MedicalAlerts|Allergies|SmokingStatus|PregnancyStatus"
                                       r"|LastMenstrualDate|ResponsiblePerson|ResponsibleOrganization|CountryOfResidence|RegionOfResidence|MilitaryRank|BranchOfService|MedicalRecordLocator")

    @classmethod
    def _isPersonalField(cls, name):
        """Whether a DICOM header field (or sidecar key) describes or names a person (DICOM_PERSONAL_FIELDS), not the acquisition."""
        return name not in cls.DICOM_ACQUISITION_FIELDS and cls.DICOM_PERSONAL_FIELDS.search(name) is not None

    @classmethod
    def _withoutPersonalFields(cls, fields):
        """A copy of a header or sidecar (nested fields and sequences too) without the fields that describe or name people."""
        if isinstance(fields, dict): return {name: cls._withoutPersonalFields(value) for name, value in fields.items() if not cls._isPersonalField(name)}
        if isinstance(fields, list): return [cls._withoutPersonalFields(value) for value in fields]
        return fields

    def printDicom(self, scanNum=0):
        """Information: Print the DICOM header recorded for one scan, without patient information.

        Prints the header fields recorded when the scan was imported from
        DICOM, as an indented tree of fields and sequences: those Flywheel
        recorded (scans imported before loadFlywheel kept only the files it
        pins), else the scan's sidecar, made from the header when converted.
        It reads only the stored metadata, not the scan's files.
        Fields that describe or name people (the participant's name, ID,
        birth date, age, sex, size and weight; physicians; operators) are
        never printed; their names are listed at the end. Fields about the
        acquisition that mention the patient, such as PatientPosition, are
        kept.

        scanNum is a zero-based session.mri.scans index, as in print().

        Example:
            session.mri.printDicom(4)
        """
        from numbers import Integral

        scans = list(self.scans)
        if isinstance(scanNum, bool) or not isinstance(scanNum, Integral) or not 0 <= scanNum < len(scans):
            pglMessages.warning(f"Set scanNum to a zero-based scan number between 0 and {len(scans) - 1}." if scans else "There are no MRI scans.")
            return
        scan = scans[scanNum]
        source = scan.sourceMetadata if isinstance(scan.sourceMetadata, dict) else {}
        header = scan.getDicomHeader()
        acquisition = source.get("acquisition") if isinstance(source.get("acquisition"), dict) else {}
        label = acquisition.get("label") or header.get("SeriesDescription") or scan.name
        if not header:
            pglMessages.warning(f"Scan {scanNum} ({label}) has no recorded DICOM header. Only scans imported from DICOM (e.g. through Flywheel) record one.", level=1)
            return

        withheld = set()
        def personal(name): return self._isPersonalField(name)

        # ====================================================================
        def formatValue(value):
            """One field's value on one line: numbers without trailing zeros, lists comma-separated."""
            if isinstance(value, float): return f"{value:.6g}"
            if isinstance(value, list): return ", ".join(formatValue(item) for item in value) or "(empty)"
            if value is None: return "(none)"
            text = " ".join(str(value).split())
            return text if text else "(empty)"

        # ====================================================================
        def printFields(fields, indent):
            """Print a dict of fields, aligned, with sequences (dicts, or lists of dicts) as indented blocks."""
            shown = {name: value for name, value in fields.items() if not (personal(name) and not withheld.add(name))}
            scalars = [name for name, value in shown.items() if not isinstance(value, dict) and not (isinstance(value, list) and value and all(isinstance(item, dict) for item in value))]
            width = max((len(name) for name in scalars), default=0)
            for name, value in shown.items():
                if name in scalars:
                    print(f"{' ' * indent}{name.ljust(width)} : {formatValue(value)}")
                elif isinstance(value, dict):
                    print(f"{' ' * indent}{name}")
                    printFields(value, indent + 2)
                else:
                    for itemIndex, item in enumerate(value):
                        print(f"{' ' * indent}{name}" + (f" [{itemIndex}]" if len(value) > 1 else ""))
                        printFields(item, indent + 2)

        pglMessages.printHeader(f"Scan {scanNum}: {label} · DICOM header")
        printFields(dict(sorted(header.items())), 2)
        if withheld:
            print()
            print(f"  Not shown (patient or personal information): {', '.join(sorted(withheld))}")
        pglMessages.printHeader()

    ################################################################
    # Display an acquisition in an external viewer
    ################################################################
    def display(self, scanNum=None, *, source=None, stageID=None, includeDiscarded=False, backend="pgl", afniDirectory=None, matlabExecutable=None, mlrDirectory=None, cacheDirectory=None):
        """View #1: Show scans in PGL's volume viewer, AFNI or MATLAB mlrVol: by default their current data (the latest replacement,
        e.g. motion-corrected images, as getDataMatrix() gives), else their raw acquisition or another stage.

        scanNum:
            Zero-based index in this MRI collection's scans; by default the
            alignment anatomy (the alignment scan, else the first scan placed
            in the canonical anatomy, else scan 0), as roi.display() and
            overlay.display() open. The PGL viewer also takes a list of
            indices, to step, animate or compare across those scans in one
            window.

        source, stageID:
            Which version of the data, as getDataMatrix() takes them: None or
            "current" (default) for the current one, "raw" for the original
            acquisition, or stageID for one of getDataStages() (one scan
            only). The PGL viewer's Data dropdown switches among them.

        includeDiscarded:
            False (default) leaves out the volumes mriRemoveSteadyStateVolumes
            removed (getDiscardedVolumes()), as getDataMatrix() does; True
            shows them. The PGL viewer has a checkbox for it.

        backend:
            "pgl" (default), "mlrVol" or "afni", case-insensitive.

        afniDirectory:
            Optional AFNI executable directory.

        matlabExecutable:
            Optional full path to MATLAB's bin/matlab executable.

        mlrDirectory:
            Optional directory containing mlrVol.m.
            Other mrTools dependencies must be available through MATLAB setup.

        cacheDirectory:
            Optional cache override for acquisition retrieval and viewer files.

        The PGL viewer (pglVolumeViewer) shows three orthogonal views, a 3D
        view, single planes, or montages of all slices, frames or scans, and
        displays and adjusts the qform and sform. Its header edits stay in the
        viewer. A raw .nii.gz is unpacked once into the cache, so frames read
        quickly; a replacement is downloaded into the cache once and read a
        volume at a time. AFNI and mlrVol are given a temporary NIfTI of a
        replacement, or of a scan with removed volumes left out. With a running Qt application (e.g.
        %gui qt) the viewer opens in this process and is returned; otherwise
        it opens in a process of its own, which is returned, so the caller is
        not blocked.

        MATLAB returns a viewer record containing its tool and retained paths.
        AFNI retains its existing return behavior. Failures warn and return None.

        Does not access scan.data. mlrVol receives an independent copy because it supports editing/saving.
        MATLAB calls reuse a retained Engine session without the desktop.

        Example:
            session.mri.display()                    # the alignment anatomy, in the PGL volume viewer
            session.mri.display(4)
            session.mri.display(4, source="raw")     # its original acquisition
            session.mri.display([4, 5, 6])           # several scans in one viewer
            session.mri.display(4, backend="mlrVol")
            session.mri.display(4, backend="afni")
        """
        from .pglExternalTools import pglAFNI, pglMATLAB
        from .pglMessages import pglMessages

        if scanNum is None: scanNum = self._displayScan()
        try:
            if not isinstance(backend, str) or backend.lower() not in ("pgl", "afni", "mlrvol"):
                raise ValueError("backend must be 'pgl', 'mlrVol' or 'afni'.")
            backendName = backend.lower()
            backendLabel = {"pgl": "the PGL volume viewer", "afni": "AFNI", "mlrvol": "mlrVol"}[backendName]

            if type(includeDiscarded) is not bool: raise TypeError("includeDiscarded must be True or False.")
            if isinstance(scanNum, (list, tuple)) and stageID is not None:
                raise ValueError("stageID names one scan's stage: give scanNum as one index, or use source='raw' or 'current' for several.")

            if backendName == "pgl":
                return self._openVolumeViewer(scanNum, source=source, stageID=stageID, includeDiscarded=includeDiscarded, cacheDirectory=cacheDirectory)

            if isinstance(scanNum, (list, tuple)):
                raise ValueError(f"{backendLabel} opens one scan at a time: give scanNum as one index, or use backend='pgl' for several.")
            # (downloaded whole into the cache: the NIfTI written holds all of it)
            item = self._viewerItem(scanNum, stageID=self._displayStage(scanNum, source, stageID), includeDiscarded=includeDiscarded, stream=False, cacheDirectory=cacheDirectory)
            stageLabel = next(stage["label"] for stage in item["stages"] if stage["stageID"] == item["stageID"])
            source = self._viewerNifti(item, scanNum)

            # Identify the scan with the same summary line that print() shows
            pglMessages.message(f"Opening MRI scan {scanNum} ({stageLabel}) in {backendLabel}:")
            self.print(scanNum=scanNum)

            if backendName == "afni":
                afni = pglAFNI(directory=afniDirectory)
                return afni.viewer(source, cacheDirectory=cacheDirectory)

            matlab = pglMATLAB.getViewerSession(
                matlabExecutable=matlabExecutable,
            )
            return matlab.viewer(
                source,
                mlrDirectory=mlrDirectory,
                cacheDirectory=cacheDirectory,
            )

        except Exception as error:
            pglMessages.warning(f"MRI viewer could not be opened: {type(error).__name__}: {error}")
            return None

    # =====================================================================
    def _openVolumeViewer(self, scanNums, *, source=None, stageID=None, includeDiscarded=False, cacheDirectory=None, rois=None, overlays=None, chooseOverlay=None, chooseROIs=None, remember=True):
        """display() with the PGL backend: retrieve each scan's data (source, stageID and includeDiscarded as display() takes them; by
        default its current data), then open pglVolumeViewer on them, with the session's
        ROIs and overlays (_viewerROIs, _viewerOverlays) unless rois or overlays are given (pglMRIROI.display and pglMRIOverlay.display
        give just theirs, with what to draw, chooseOverlay and chooseROIs, and remember=False: the viewer does not save its settings)."""
        from .pglMessages import pglMessages
        from .pglVolumeViewer import pglVolumeViewer

        from PySide6.QtWidgets import QApplication
        scanNums = list(scanNums) if isinstance(scanNums, (list, tuple)) else [scanNums]
        if not scanNums: raise ValueError("scanNum must name at least one scan.")
        # a viewer in this process reads a replacement from storage as it shows it; one in another process is given it in the cache
        stream = QApplication.instance() is not None
        items = []
        for scanNum in scanNums:
            item = self._viewerItem(scanNum, stageID=self._displayStage(scanNum, source, stageID), includeDiscarded=includeDiscarded, stream=stream, cacheDirectory=cacheDirectory)
            stageLabel = next(stage["label"] for stage in item["stages"] if stage["stageID"] == item["stageID"])
            pglMessages.message(f"Opening MRI scan {scanNum} ({stageLabel}) in the PGL volume viewer:")
            self.print(scanNum=scanNum)
            items.append(item)
        return self._openViewerItems(items, self._viewerROIs() if rois is None else rois, surfaces=self._viewerSurfaces(), overlays=self._viewerOverlays() if overlays is None else overlays,
                                     title="MRI " + ", ".join(item["name"] for item in items), chooseOverlay=chooseOverlay, chooseROIs=chooseROIs, remember=remember)

    # =====================================================================
    @staticmethod
    def _openViewerItems(items, rois, *, title, surfaces=None, overlays=None, chooseOverlay=None, chooseROIs=None, remember=True):
        """Open pglVolumeViewer on scans (_viewerItem) with ROIs (_viewerROIs), surfaces (_viewerSurfaces) and the products' overlays
        (_viewerOverlays): for display() and the database viewer alike. chooseOverlay (an overlay's key) and chooseROIs (group.name
        of each): what it draws when it opens (pglVolumeViewer.choose), else what it drew last time. remember=False: it does not save
        its settings when closed."""
        from .pglVolumeViewer import pglVolumeViewer

        return pglVolumeViewer.openItems(items, rois=rois, surfaces=surfaces, overlays=overlays, title=title, chooseOverlay=chooseOverlay, chooseROIs=chooseROIs, remember=remember)

    # =====================================================================
    def listOverlays(self):
        """Information: The overlays (maps that can be drawn over the scans) by the product holding them: {product: [name, ...]}, e.g.
        {"GLMsingle": ["typea.onoffR2", "typed.R2", ...], "bensonAtlas": ["angle", "eccen", ...]}. A name is the overlay's role in
        its product (the matrix or file holding it), made short (mri/benson14_angle.mgz is angle). The same overlays as getOverlays (the session's products', newest first, then
        those of the checkpoint holding its canonical anatomy that are placed on that anatomy); a product named like a newer one is
        listed as "name (action N)". getOverlay(product, name) gives one; printOverlays() prints them with their names and colormaps.

        Example:
            session.mri.listOverlays()
            overlay = session.mri.getOverlay("GLMsingle", "typea.onoffR2")
        """
        return {product: list(entries) for product, entries in self._overlayTable().items()}

    # =====================================================================
    def getOverlay(self, product, name):
        """Data: One overlay (pglMRIOverlay), by the product holding it and its name, as listOverlays() gives them (ignoring case), or
        None with a warning. Its print() says what it is and what you can do with it: its values on a scan's voxels (getScanData),
        or looking at it (display).

        Example:
            overlay = session.mri.getOverlay("GLMsingle", "typea.onoffR2")
            r2 = overlay.getScanData(16)
        """
        table = self._overlayTable()
        productKey = next((key for key in table if key.lower() == str(product).lower()), None)
        if productKey is None:
            pglMessages.warning(f"No product of the session holds overlays and is named {product!r}. Those that do: {', '.join(table) or 'none'} (session.mri.listOverlays()).")
            return None
        # by its name in listOverlays, or its role
        shortName = next((key for key, entry in table[productKey].items() if str(name).lower() in (key.lower(), entry["role"].lower())), None)
        if shortName is None:
            pglMessages.warning(f"{productKey} has no overlay {name!r}. Its overlays: {', '.join(table[productKey])}.")
            return None
        return pglMRIOverlay(self, productKey, shortName, table[productKey][shortName])

    # =====================================================================
    def printOverlays(self):
        """Information: Print the session's overlays by the product holding them (listOverlays), to pick one for getOverlay(product, name):
        each with its name for menus, its colormap and range. Each product says how many it holds, the action that made them, where
        they are placed (scan N's voxels, or the canonical anatomy), and the checkpoint it is from when not this session.

        Example:
            session.mri.printOverlays()
            overlay = session.mri.getOverlay("bensonAtlas", "angle")
        """
        table = self._overlayTable()
        if not table:
            pglMessages.print("No overlays (actions such as GLMsingle, mriNCSNR and mriBensonAtlas make them).")
            return
        pglMessages.print("Overlays, by product:")
        for productKey, entries in table.items():
            overlays = [pglMRIOverlay(self, productKey, shortName, entry) for shortName, entry in entries.items()]
            first, places = overlays[0], list(dict.fromkeys(overlay._placedOn() for overlay in overlays))
            notes = [f"{len(overlays)} overlay{'' if len(overlays) == 1 else 's'}", f"action {first.actionNum}" if productKey == first.actionName else f"made by {first.actionName} (action {first.actionNum})"]
            if len(places) == 1: notes.append(f"on {places[0]}")
            if first.checkpoint is not None: notes.append(f"from checkpoint {first.checkpoint}")
            pglMessages.print(f"\n{productKey}  ({', '.join(notes)})")
            nameWidth, textWidth = max(len(overlay.shortName) for overlay in overlays) + 3, max(len(str(overlay.name or "")) for overlay in overlays) + 3
            for overlay in overlays:
                colormap = (overlay.colormap or "") + (f", {overlay.range[0]:g} to {overlay.range[1]:g}" if overlay.range else "")
                where = "" if len(places) == 1 else f"  (on {overlay._placedOn()})"
                pglMessages.print(f"  {overlay.shortName:<{nameWidth}}{str(overlay.name or ''):<{textWidth}}{colormap}{where}".rstrip())
        product, names = next(iter(table.items()))
        pglHelp.printCommands([(f"overlay = session.mri.getOverlay(\"{product}\", \"{next(iter(names))}\")", "An overlay, by product and name"),
                               ("overlay.print()", "What the overlay is, and what you can do with it")])

    # =====================================================================
    def _overlayTable(self):
        """listOverlays and getOverlay's overlays: {product: {name: its getOverlays entry}}, in getOverlays' order. A product is named
        by its name; one named like a newer product (e.g. another GLMsingle) by "name (action N)", with ", checkpoint N" for the
        checkpoint holding the canonical anatomy's. An overlay is named by its role made short (_overlayNames)."""
        grouped, products = {}, {}
        for entry in self.getOverlays():
            key = products.get(entry["productID"])
            if key is None:
                key = entry["productName"]
                if key in grouped: key = f"{key} (action {entry['actionNum']}" + (f", checkpoint {entry['checkpoint']}" if entry["checkpoint"] is not None else "") + ")"
                products[entry["productID"]] = key
            grouped.setdefault(key, []).append(entry)
        return {key: dict(zip(self._overlayNames([entry["role"] for entry in entries]), entries)) for key, entries in grouped.items()}

    # =====================================================================
    @staticmethod
    def _overlayNames(roles):
        """Short names for one product's overlays, from their roles: a file's name without its folder and extension, less the start all
        of them share up to a "_", "." or "-" (the Benson atlas's mri/benson14_angle.mgz is angle); the roles themselves when that would
        name two alike. GLMsingle's typea.onoffR2 stays as it is."""
        import os

        stems = [re.sub(r"\.(nii\.gz|nii|mgz|mgh|npy|npz)$", "", role.rsplit("/", 1)[-1]) for role in roles]
        if len(stems) > 1:
            shared = os.path.commonprefix(stems)
            cut = max(shared.rfind("_"), shared.rfind("."), shared.rfind("-")) + 1
            if cut and all(len(stem) > cut for stem in stems): stems = [stem[cut:] for stem in stems]
        return stems if len(set(stems)) == len(stems) else list(roles)

    # =====================================================================
    def _displayScan(self, fallback=None):
        """The scan to show when none is given (display, pglMRIROI.display, pglMRIOverlay.display), the alignment anatomy:
        the alignment scan (getAlignmentScan), else the first scan placed in the canonical anatomy, else fallback (e.g. the scan an
        overlay was made on), else 0. (With surfaces, the viewer shows the surface view, pglVolumeViewer.choose.)"""
        index = self.getAlignmentScan()
        if index is not None: return index
        anatomy = self._canonicalAnatomyID()
        placed = next((index for index, scan in enumerate(self.scans) if (scan.getCanonical() or {}).get("anatomyProductID") == anatomy and anatomy is not None), None)
        if placed is not None: return placed
        return 0 if fallback is None else fallback

    # =====================================================================
    def getOverlays(self):
        """Information: The maps the session's products hold that can be drawn over its scans (pglDerivedProduct.listOverlays), e.g. a
        GLMsingle fit's R², mriNCSNR's ncsnr, or the Benson atlas's polar angle and eccentricity: [{product (pglDerivedProduct, whose
        getOverlay(role) reads it), productID, productName, productLabel, kind, actionName (the action that made it), actionNum (its
        history entry), checkpoint (None for this session's products, else the session ID of the checkpoint holding the canonical
        anatomy, whose maps placed in orig or canonical space are offered too), role, name, label, colormap, range, cutoff,
        transform (the one recorded: overlay2scan with its scan, overlay2orig or overlay2canonical), shape}], the newest first.
        Products replaced by a later version are left out.

        Example:
            overlays = session.mri.getOverlays()
            overlay = overlays[0]["product"].getOverlay(overlays[0]["role"])
            overlay["data"].shape, overlay["spaces"]["canonical"]
        """
        from .pglPipeline import pglActionStatus, pglDerivedProduct

        sources = [(self._getSession(), None)]
        try:
            found = self._canonicalAnatomySession()
        except Exception as error:
            pglMessages.warning(f"The canonical anatomy's overlays are not offered: {pglMessages.formatError(error)}", level=1)
            found = None
        if found is not None and found[0] is not self._getSession() and found[0].mri is not None: sources.append((found[0], found[0].sessionID))
        overlays = []
        for session, checkpoint in sources:
            for actionNum in range(len(session.actionHistory) - 1, -1, -1):
                entry = session.actionHistory[actionNum]
                if entry.actionStatus != pglActionStatus.SUCCESS: continue
                for record in entry.actionProducts:
                    if record.get("recordStatus") != "committed": continue
                    product = pglDerivedProduct(record, owner=session)
                    declared = product.listOverlays()
                    # another checkpoint's scans are not this session's: only its maps on the canonical anatomy
                    if checkpoint is not None: declared = [overlay for overlay in declared if overlay["transform"]["name"] != "overlay2scan"]
                    if not declared or product._supersededText(session) is not None: continue
                    for overlay in declared:
                        overlays.append({"product": product, "productID": product.productID, "productName": product.name, "productLabel": product.label, "kind": product.kind,
                                         "actionName": entry.actionName, "actionNum": actionNum, "checkpoint": checkpoint, **overlay})
        return overlays

    # =====================================================================
    def _viewerOverlays(self, only=None):
        """The products' overlays (getOverlays) for the volume viewer, each read only when it is chosen: [{key (product ID/role),
        source (the action and product, for the viewer's list of where overlays come from), name, label, colormap, range, cutoff,
        checkpoint, placement (what its recorded transform places it by, e.g. "scan 8's voxels"), load (load(progress=None) reads it: getOverlay's data, frameNames and spaces, progress told how far along it is; raises ValueError saying why it cannot)}]. Another
        checkpoint's are placed only in canonical space, its scanner space not being this session's. only: just the overlays of these
        keys (product ID/role), e.g. pglMRIOverlay.display's one."""
        overlays = []
        try:
            found = self.getOverlays()
        except Exception as error:
            pglMessages.warning(f"The products' overlays are not offered in the viewer: {pglMessages.formatError(error)}", level=1)
            return []
        for overlay in found:
            if only is not None and f"{overlay['productID']}/{overlay['role']}" not in only: continue
            where = "" if overlay["checkpoint"] is None else f", checkpoint {overlay['checkpoint']}"
            source = f"{overlay['actionName']}: {overlay['productLabel']} (action {overlay['actionNum']}{where})"
            # the product keeps its session only weakly: hold it while the viewer may read the overlay
            def load(progress=None, product=overlay["product"], role=overlay["role"], session=overlay["product"]._owner(), elsewhere=overlay["checkpoint"] is not None):
                with pglMessages.collectWarnings() as warned:
                    read = product.getOverlay(role, progress=progress)
                if read is None: raise ValueError(" ".join(str(warning) for warning in warned) or "it could not be read")
                spaces = {space: matrix for space, matrix in read["spaces"].items() if not (elsewhere and space == "scanner")}
                if not spaces: raise ValueError("it cannot be placed in this session's canonical space")
                return {"data": read["data"], "frameNames": read["frameNames"], "spaces": spaces}
            transform = overlay["transform"]
            if transform["name"] == "overlay2scan":
                scanIndex = next((index for index, scan in enumerate(self.scans) if scan.uuid == transform["scanUUID"]), transform.get("scanIndex"))
                placement = f"scan {scanIndex}'s voxels" + ("" if np.allclose(transform["matrix"], np.eye(4)) else " (through its overlay2scan)")
            else:
                placement = "the canonical anatomy's orig.mgz voxels" if transform["name"] == "overlay2orig" else "mm in the canonical anatomy"
                if not np.allclose(transform["matrix"], np.eye(4)): placement += f" (through its {transform['name']})"
            overlays.append({"key": f"{overlay['productID']}/{overlay['role']}", "source": source, "checkpoint": overlay["checkpoint"], "placement": placement, "load": load,
                             **{key: overlay[key] for key in ("name", "label", "colormap", "range", "cutoff")}})
        return overlays

    # =====================================================================
    def _viewerROIs(self, only=None):
        """The ROIs the volume viewer offers (pglMRIROI._viewerRecord: names, color, kind, voxels or vertices and what made them): the
        session's ROIs as listROIs() and getROI() give them (its own, then those of the checkpoint holding its canonical anatomy), each
        with checkpoint, None for this session's, else that checkpoint's ID. Only ROIs on the canonical anatomy this session is in
        (_canonicalProductIDs; for vertex ROIs, on its surfaces too) are offered, as its scans are placed in that one. Their voxels or
        vertices are retrieved from their products; an ROI that cannot be read is left out, with a warning. only: just these ROIs
        ((group, name) each, ignoring case), e.g. pglMRIROI.display's one."""
        rois, elsewhere, canonical = [], [], self._canonicalProductIDs()
        table = self._roiTable()
        wanted = None if only is None else {(str(group).lower(), str(name).lower()) for group, name in only}
        for group, names in self.listROIs().items():
            for name in names:
                if wanted is not None and (group.lower(), name.lower()) not in wanted: continue
                where = "" if table[group][name][1] is None else f" of checkpoint {table[group][name][1]}"
                try:
                    with pglMessages.collectWarnings() as warnings:
                        roi = self._roiFromTable(table, group, name)
                        if roi is not None:
                            record = roi._viewerRecord()
                            onAnatomy = record["anatomyProductID"] is not None and record["anatomyProductID"] == canonical.get("anatomy")
                            if onAnatomy and (record["roiType"] != "vertices" or record["surfacesProductID"] == canonical.get("surfaces")): rois.append({**record, "checkpoint": roi.checkpoint})
                            else: elsewhere.append(f"{group}.{name}{where}")
                    if roi is None and warnings: raise ValueError(warnings[-1])
                except Exception as error:
                    pglMessages.warning(f"ROI {group}.{name}{where} is not offered in the viewer: {pglMessages.formatError(error)}", level=1)
        if elsewhere: pglMessages.warning(f"ROIs {', '.join(elsewhere)} are on another canonical anatomy than the one this session is in, so they are not offered in the viewer.", level=1)
        return rois

    # =====================================================================
    # checkpoints loaded for their canonical anatomy, by (database name, session ID), so the viewer's ROIs and surfaces load one once.
    # A saved checkpoint never changes, so a copy loaded earlier is the same; the last few are kept
    _canonicalCheckpoints = {}

    def _canonicalAnatomySession(self):
        """The session holding the canonical anatomy and that anatomy's product IDs, (session, productIDs): this session when it holds
        the canonical anatomy (getCanonicalSession), else the checkpoint it is aligned to (getAnatomyAlignment), loaded from its
        database; None when it has neither. Keep the session while reading its products' files: they find their files through it."""
        if self._holdsCanonical(): return self._getSession(), self.canonicalSession["productIDs"]
        if self.anatomyAlignment is None: return None
        anatomy = self.anatomyAlignment["anatomy"]
        if anatomy.get("sessionID") is None: return self._getSession(), anatomy["productIDs"]
        key = (anatomy.get("databaseID") or anatomy.get("databaseName"), anatomy["sessionID"])
        session = pglMRI._canonicalCheckpoints.pop(key, None)
        if session is None: session = pglMRI._loadReferencedSession(anatomy, "with the canonical anatomy")
        # the most recently used last; the oldest beyond two go
        pglMRI._canonicalCheckpoints[key] = session
        for old in list(pglMRI._canonicalCheckpoints)[:-2]: pglMRI._canonicalCheckpoints.pop(old, None)
        return session, anatomy["productIDs"]

    # =====================================================================
    @staticmethod
    def _loadReferencedSession(reference, what):
        """The checkpoint a record names ({sessionID, databaseName, databaseID}, as getAnatomyAlignment's anatomy), loaded: the one way a
        session named in another is loaded. It loads with the database settings named databaseName, and must then be in the database
        recorded (databaseID, the database's UUID; records made before it was recorded are not checked), so a settings name that now
        means another database is not taken for it. what says what the checkpoint holds, for the error (e.g. "with the canonical
        anatomy"). Raises ValueError when it cannot be loaded or is in another database."""
        from .pglDatabase import pglDatabase

        sessionID, databaseName, databaseID = reference["sessionID"], reference.get("databaseName"), reference.get("databaseID")
        where = f" from the {databaseName} database" if databaseName else ""
        session = pglDatabase.loadSession(sessionID, settingsName=databaseName)
        if session is None: raise ValueError(f"Checkpoint {sessionID}, {what}, could not be loaded{where}.")
        if databaseID is not None:
            loaded = pglDatabase._getBoundCheckpointReference(session)
            if loaded is None or loaded["databaseID"] != databaseID:
                raise ValueError(f"Checkpoint {sessionID}{where} is in another database (UUID {loaded['databaseID'] if loaded else 'unknown'}) than the one "
                                 f"recorded (UUID {databaseID}), so it is not the checkpoint {what}. Use the database settings for the database with UUID {databaseID}.")
        return session

    # =====================================================================
    def _canonicalAnatomyProducts(self):
        """The session holding the canonical anatomy and its products {anatomy, surfaces} (FreeSurfer or FastSurfer): (session, products),
        this session when it holds the canonical anatomy (getCanonicalSession), else the checkpoint it is aligned to (getAnatomyAlignment);
        None when it has neither. Keep the session while reading the products' files: they find their files through it."""
        found = self._canonicalAnatomySession()
        if found is None: return None
        session, productIDs = found
        products = {}
        for name in ("anatomy", "surfaces"):
            products[name] = session.getProduct(productID=productIDs[name]) if productIDs.get(name) else None
            if products[name] is None: raise ValueError(f"The canonical anatomy's {name} product is not in session {session.sessionID}.")
        return session, products

    # =====================================================================
    def _viewerSurfaces(self):
        """The canonical anatomy's white, pial and (when its reconstruction kept them) inflated surfaces for the volume viewer (whose
        surface view draws a surface from the white to the pial to the inflated one): [{name (e.g. lh.white), surface (white, pial or inflated), color
        (pglMRISurface.COLORS), vertices (canonical space), faces, curvature (?h.curv, or None), space}]. Empty, with a warning when
        they cannot be read, for a session neither holding nor aligned to a canonical anatomy (vertices are placed in canonical space
        through tkr2canonical (getTransform), and each scan shows them through its scan2canonical)."""
        try:
            found = self._canonicalAnatomyProducts()
            if found is None: return []
            anatomySession, products = found
            # the canonical space is orig.mgz's scanner RAS; the vertices are in its tkregister RAS
            tkr2canonical = self._anatomyTransforms(products["anatomy"])["tkr"]
            present = set(products["surfaces"].listArtifacts())
            surfaces = []
            for name in ("white", "pial", "inflated"):
                for hemisphere in ("lh", "rh"):
                    # the inflated surfaces are only for the surface view: a reconstruction without them still shows the rest
                    if name == "inflated" and f"surf/{hemisphere}.{name}" not in present: continue
                    surfaceFile = products["surfaces"].getFile(f"surf/{hemisphere}.{name}")
                    if surfaceFile is None: raise ValueError(f"surf/{hemisphere}.{name} could not be retrieved")
                    curvatureFile = products["surfaces"].getFile(f"surf/{hemisphere}.curv") if f"surf/{hemisphere}.curv" in present else None
                    surface = pglMRISurface.load(surfaceFile, tkr2canonical, name=f"{hemisphere}.{name}", curvatureFile=curvatureFile)
                    surfaces.append({"name": surface.name, "surface": name, "color": pglMRISurface.COLORS.get(name, pglMRISurface.COLORS["white"]), "vertices": surface.vertices.astype(np.float32),
                                     "faces": surface.faces.astype(np.int32), "curvature": surface.curvature, "space": "canonical"})
            del anatomySession
            return surfaces
        except Exception as error:
            pglMessages.warning(f"The canonical anatomy's surfaces are not offered in the viewer: {pglMessages.formatError(error)}", level=1)
            return []

    # =====================================================================
    def _viewerItem(self, scanNum, *, stageID=None, includeDiscarded=False, stream=True, cacheDirectory=None, progress=None):
        """What the PGL volume viewer opens for a scan, for display() and the database viewer alike.

        stageID: the version of its data (getDataStages()); None, the current one, as getDataMatrix() gives by default (when that
        one's data was released, the latest that is not, with a warning). includeDiscarded: also the volumes mriRemoveSteadyStateVolumes
        removed, which (as in getDataMatrix) are otherwise left out. stream: a replacement not in the cache is read from storage a
        volume at a time as the viewer shows it (pglDatabase._streamingMatrices), so it opens at once; False downloads it whole into the
        cache first (for a viewer in another process, AFNI or mlrVol, which need it all). progress: callable(fraction, description),
        told how far that download has come.

        Returns a dict:
            view: the local NIfTI read (an uncompressed copy of the raw acquisition, memory mapped), or None for a replacement
            data: a replacement's lazy array (x, y, z, volume), read a volume at a time (getDataMatrix's), or None for raw
            frames: the frames of view shown (acquisition volume indices) when removed volumes are left out of it, else None
            volumeIndices: each frame's acquisition volume number, or None when they are 0, 1, 2, ...
            source: shown in the viewer's header (the acquisition file, or the replacement's label)
            name, trSeconds, transforms (pglMRIScan.getTransforms, so it shows where the session puts the scan, e.g. its sform
            after mriAlignToCanonical), spaces (_scanSpaces: scan2canonical, where ROIs and surfaces are drawn, for a scan placed
            in the session's canonical anatomy; scan2talairach; scan2scanner)
            stageID, stages (getDataStages), discarded (the removed volumes' indices), includeDiscarded
            bundle: a replacement's local Zarr bundle, read by a viewer in another process, or None
            load: callable(stageID, includeDiscarded, progress=None) giving this scan's item for another stage, for the viewer's
            Data dropdown
        Retrieves the scan's acquisition or replacement to the cache when needed.
        """
        from .pglDatabase import pglDatabase
        scan = self.scans[scanNum]
        stages = self._getDataStages(scanNum)
        acquisitionID = stages[0]["stageID"]
        if stageID is None:
            stageID = next(stage["stageID"] for stage in stages if stage["current"])
            current = next(stage for stage in stages if stage["stageID"] == stageID)
            if not current["available"]:
                fallback = [stage for stage in stages if stage["available"]][-1]
                pglMessages.warning(f"Scan {scanNum}'s current data ({current['label']}) was released, so the viewer shows {fallback['label']}.", level=1)
                stageID = fallback["stageID"]
        elif stageID not in {stage["stageID"] for stage in stages}:
            raise ValueError(f"Scan {scanNum} has no data stage {stageID!r}. Its stages: {', '.join(stage['stageID'] for stage in stages)} (session.mri.printDataStages({scanNum})).")
        stage = next(stage for stage in stages if stage["stageID"] == stageID)
        discarded = list((self._getCommittedVolumeDiscards().get(scan.uuid) or {}).get("volumeIndices", []))
        # the acquisition label (e.g. the series description), else the file name
        label, fileName = scan._getScanLabel()
        if label == "(unlabeled)": label = re.sub(r"\.nii(\.gz)?$", "", fileName or "")
        name = " ".join(str(label or fileName or scan.name or "").split())
        item = {"name": f"Scan {scanNum}: {name}" if name else f"Scan {scanNum}", "transforms": scan.getTransforms(), "spaces": self._scanSpaces(scanNum),
                "stageID": stageID, "stages": stages, "discarded": discarded, "includeDiscarded": bool(includeDiscarded), "trSeconds": None,
                "view": None, "data": None, "frames": None, "volumeIndices": None, "bundle": None,
                "load": lambda stageID, includeDiscarded, progress=None: self._viewerItem(scanNum, stageID=stageID, includeDiscarded=includeDiscarded, stream=stream, cacheDirectory=cacheDirectory, progress=progress)}
        if stageID == acquisitionID:
            # the raw acquisition: its uncompressed copy, memory mapped, with the removed volumes left out unless asked for
            import nibabel
            view, source = self._viewerFile(scanNum, cacheDirectory=cacheDirectory)
            item.update(view=view, source=source)
            shape = nibabel.load(str(view)).shape
            if discarded and not includeDiscarded and len(shape) > 3:
                kept = [index for index in range(int(shape[3])) if index not in set(discarded)]
                if not kept: raise ValueError(f"Every volume of scan {scanNum} was removed by mriRemoveSteadyStateVolumes; show it with includeDiscarded=True.")
                item.update(frames=kept, volumeIndices=kept)
            return item
        # a replacement: getDataMatrix's lazy view of it, as (x, y, z, volume), read from storage as it is shown (stream), or its
        # download into the cache reported to progress
        from contextlib import nullcontext
        with pglDatabase._streamingMatrices() if stream else nullcontext(), pglDatabase._reportingMatrixDownloads(progress):
            matrix = self._getDataMatrix(scanNum, source=None, stageID=stageID, includeDiscarded=includeDiscarded, lazy=True, cacheDirectory=cacheDirectory)
        view = matrix.data
        metadata = view.attrs["pglMRI"]
        volumeIndices = [int(index) for index in view.coords["originalVolumeIndex"].values]
        item.update(data=view.data.reshape(tuple(metadata["spatialShape"]) + (view.shape[1],)), source=stage["label"], trSeconds=metadata.get("trSeconds"),
                    volumeIndices=None if volumeIndices == list(range(len(volumeIndices))) else volumeIndices,
                    bundle=pglDatabase._localMatrixBundle(self.dataMatrices[matrix.provenance["matrixName"]]))
        return item

    # =====================================================================
    def _displayStage(self, scanNum, source, stageID):
        """The stageID display() shows for a scan, from its source ("current"/None or "raw") or stageID, as getDataMatrix takes them; None
        for the current one."""
        if source is not None and source not in ("current", "raw"): raise ValueError("source must be None, 'current' or 'raw'.")
        if source is not None and stageID is not None: raise ValueError("Supply source or stageID, not both.")
        if source == "raw": return f"acquisition:{self.scans[scanNum].uuid}"
        return stageID

    # =====================================================================
    def _viewerNifti(self, item, scanNum):
        """A NIfTI file of what a viewer item shows, for AFNI and mlrVol: the acquisition file itself when that is all of it, else a
        temporary file of the frames shown (a replacement, or the acquisition with removed volumes left out) on the scan's voxel grid,
        with its transforms (pglMRIScan.writeTransforms)."""
        import tempfile

        import nibabel
        if item["data"] is None and item["frames"] is None: return Path(item["source"])
        if item["data"] is not None: values = np.asarray(item["data"], dtype=np.float32)
        else: values = np.asarray(np.asanyarray(nibabel.load(str(item["view"])).dataobj)[..., item["frames"]], dtype=np.float32)
        image = nibabel.Nifti1Image(values, None)
        self.scans[scanNum].writeTransforms(image)
        trSeconds = item["trSeconds"] or self.scans[scanNum].getScanSummary(readHeaders=False).get("trSeconds")
        if trSeconds and values.ndim == 4:
            image.header.set_zooms(tuple(image.header.get_zooms()[:3]) + (float(trSeconds),))
            image.header.set_xyzt_units("mm", "sec")
        folder = Path(tempfile.mkdtemp(prefix="pgl-display-"))
        stage = next(stage for stage in item["stages"] if stage["stageID"] == item["stageID"])
        path = folder / (re.sub(r"[^A-Za-z0-9._-]+", "_", f"scan{scanNum}_{stage['label']}").strip("_") + ".nii")
        nibabel.save(image, str(path))
        return path

    # =====================================================================
    def _scanSpaces(self, scanNum, *, talairach=True):
        """The transforms from a scan's voxels to the spaces ROIs, surfaces and overlays are placed in, {space: scan2space}, for the volume
        viewer (_viewerItem) and pglMRIOverlay.getScanData alike: canonical (when the scan is placed in the canonical anatomy this session
        is in), talairach (with canonical, when the canonical anatomy has its talairach.xfm; talairach=False leaves it out) and scanner."""
        scan = self.scans[scanNum]
        # where ROIs and surfaces are drawn on it: the transform from its voxels to canonical space, when it is placed in the canonical
        # anatomy this session is in (pglMRIScan.getCanonical), the one whose ROIs and surfaces the viewer is given
        placed = scan.getCanonical()
        scan2canonical = self._getTransform("scan2canonical", scanNum) if placed is not None and placed["anatomyProductID"] == self._canonicalAnatomyID() else None
        spaces = {"canonical": scan2canonical} if scan2canonical is not None else {}
        # and to FreeSurfer's Talairach space (MNI305), for coordinates there, when the canonical anatomy has its talairach.xfm
        if scan2canonical is not None and talairach:
            try:
                scan2talairach = self._getTransform("scan2talairach", scanNum)
            except Exception as error:
                pglMessages.warning(f"Talairach coordinates are not offered for scan {scanNum}: {pglMessages.formatError(error)}", level=1)
                scan2talairach = None
            if scan2talairach is not None: spaces["talairach"] = scan2talairach
        # and its scanner space (through its qform), where the products' maps on this session's scans are placed when it has no canonical one
        scan2scanner = self._getTransform("scan2scanner", scanNum)
        if scan2scanner is not None: spaces["scanner"] = scan2scanner
        return spaces

    ################################################################
    # The local file of a scan's original acquisition, for viewers
    ################################################################
    def _acquisitionFile(self, scanNum, *, cacheDirectory=None):
        """The local path of a scan's original acquisition (retrieved to the cache if needed), for viewers.

        Prefers the acquisition backing, so an edited working array is never
        shown in place of the original acquisition. Raises ValueError or
        FileNotFoundError saying what is missing.
        """
        from pathlib import Path

        scans = list(self.scans)
        if not scans: raise ValueError("No MRI scans are attached.")
        if type(scanNum) is not int or not 0 <= scanNum < len(scans):
            raise ValueError(f"scanNum must be a zero-based integer between 0 and {len(scans) - 1}.")
        scan = scans[scanNum]
        if scan._backing is not None:
            cache = scan._cacheDirectory if cacheDirectory is None else cacheDirectory
            if cache is None or not str(cache).strip():
                raise ValueError("A local cache directory is required to retrieve this acquisition.")
            source = Path(scan._backing.materialize(cache))
        elif scan.localPath:
            source = Path(scan.localPath).expanduser().absolute()
        else:
            raise ValueError(f"MRI scan {scanNum} has no acquisition source.")
        if not source.is_file():
            raise FileNotFoundError(f"MRI scan {scanNum}'s acquisition file is unavailable: {source}")
        return source

    # =====================================================================
    def _viewerFile(self, scanNum, *, cacheDirectory=None):
        """(file to view, acquisition file) for a scan: an uncompressed copy of its acquisition, so the volume viewer can memory map frames.

        A database scan's copy is in its session cache's derived/, made while
        the scan downloads (or once from the cached file); another scan's is in
        the cache's localFiles/. A scan already uncompressed is viewed as it is.
        """
        from pathlib import Path
        from .pglStorage import _pglCache

        scans = list(self.scans)
        if not scans: raise ValueError("No MRI scans are attached.")
        if type(scanNum) is not int or not 0 <= scanNum < len(scans):
            raise ValueError(f"scanNum must be a zero-based integer between 0 and {len(scans) - 1}.")
        scan = scans[scanNum]
        backing = scan._backing
        localFile = getattr(backing.fs, "localFile", None) if backing is not None else None
        if callable(localFile):
            try:
                view = Path(localFile(backing.path, uncompressed=True))
                return view, Path(localFile(backing.path))
            except ValueError:
                pass  # no session cache: copy below
        source = self._acquisitionFile(scanNum, cacheDirectory=cacheDirectory)
        cacheValue = cacheDirectory if cacheDirectory is not None else scan._cacheDirectory
        if cacheValue is None:
            from .pglDatabase import pglDatabase
            settings = pglDatabase.getSettings()
            cacheValue = settings.cacheDir if settings is not None else None
        cache = _pglCache.at(cacheValue) if cacheValue is not None else None
        return (cache.uncompressedCopy(source) if cache is not None else source), source

    ################################################################
    # Try the remembered folder before resolving the latest export history
    ################################################################
    def _candidateMLRDirectories(self):
        from .pglPipeline import pglActionStatus

        if self.mlrDirectory is not None: yield self.mlrDirectory
        session = self._getSession(required=False)
        history = session.actionHistory if session is not None else ()
        export = next((
            entry for entry in reversed(history)
            if entry.actionName in ("exportToMLR", "exportToMrTools") and entry.actionStatus == pglActionStatus.SUCCESS
        ), None)
        if export is None: return
        destination = next((
            product["metadata"]["sessionDirectory"] for product in export.actionProducts
            if product.get("kind") == "mrToolsSession" and product.get("recordStatus") == "committed"
        ), None)
        # Older exports configured the whole session directory as destination.
        if not destination: destination = export.actionSettings.get("destination")
        if not destination: return
        directory = Path(destination).expanduser()
        if directory.is_absolute():
            yield directory
            return
        # its external-command records, in history or (once it finished) in an attached file
        for invocation in reversed(export._executionRecords(session)[0] or []):
            working = invocation.get("specification", {}).get("workingDirectory")
            if invocation.get("status") == "success" and working and Path(working).name.startswith(".pgl-mrtools-"):
                yield Path(working).parent / directory.name
                return

    ################################################################
    # Resolve and remember the folder used by viewers and export actions
    ################################################################
    def _resolveMLRDirectory(self, sessionDirectory=None, *, browse=False, requireExport=False):
        def remember(candidate):
            """Check the files needed by this caller before remembering the path."""
            directory = Path(candidate).expanduser().resolve()
            if not (directory / "mrSession.mat").is_file():
                raise FileNotFoundError(f"No mrSession.mat in {directory}. Select the folder containing the session file.")
            if requireExport and not (directory / "Etc" / "pglExport.json").is_file():
                raise FileNotFoundError(f"No Etc/pglExport.json in {directory}. Select a session made by exportToMLR.")
            self.mlrDirectory = str(directory)
            return directory

        if sessionDirectory is not None and not browse: return remember(sessionDirectory)

        initialDirectory = sessionDirectory or self.mlrDirectory
        if not browse:
            for candidate in self._candidateMLRDirectories():
                try:
                    return remember(candidate)
                except (OSError, RuntimeError):
                    if initialDirectory is None: initialDirectory = candidate

        from .pglDialog import pglDialogs

        pglMessages.printHeader("Select an mrTools session")
        if requireExport:
            pglMessages.print("Choose the session folder created by exportToMLR. It contains mrSession.mat and Etc/pglExport.json.")
        else:
            pglMessages.print("Choose the session-named folder that contains mrSession.mat, inside your export destination.")
        while True:
            selected = pglDialogs.selectDirectory(
                "mrTools session folder — Choose the folder containing mrSession.mat",
                initialDirectory=initialDirectory,
            )
            if selected is None: return None
            try:
                return remember(selected)
            except (OSError, RuntimeError) as error:
                pglMessages.warning(str(error), level=1)
                initialDirectory = selected

    ################################################################
    # Resolve the session directory directly
    ################################################################
    def getMLRDirectory(self, sessionDirectory=None, *, browse=False):
        """View: Return and remember a verified mrTools folder, or None on cancellation.

        Example:
            directory = session.mri.getMLRDirectory()
        """
        try:
            return self._resolveMLRDirectory(sessionDirectory, browse=browse)
        except (TypeError, ValueError, OSError, RuntimeError) as error:
            pglMessages.warning(f"Could not find a mrTools session. {error}")
            return None

    ################################################################
    # Open an exported mrTools session in mrLoadRet
    ################################################################
    def openMLR(self, sessionDirectory=None, *, browse=False, matlabExecutable=None, installation=None, timeout=None):
        """View #2: Open mrLoadRet without MATLAB Desktop and return its viewer record.

        Uses the remembered folder or the latest available export, with a folder
        picker as fallback. Pass browse=True to choose a folder directly.
        Pass sessionDirectory to open a known folder by path.
        Uses the configured MATLAB installation. The viewer can also run in a
        standalone MATLAB process when this kernel lacks the Python Engine.

        Example:
            session.mri.openMLR()
            session.mri.openMLR(browse=True)   # choose a different mrTools folder
        """
        from .pglExternalTools import pglMATLAB

        try:
            directory = self._resolveMLRDirectory(sessionDirectory, browse=browse)
            if directory is None: return None

            matlab = pglMATLAB.getViewerSession(
                matlabExecutable=matlabExecutable, installation=installation, sessionDirectory=directory,
            )
            return matlab.openMrLoadRet(directory, timeout=timeout)

        except Exception as error:
            pglMessages.warning(f"mrLoadRet could not be opened. {error}")
            return None

    def getAcquisitionDataMatrix(self, scanNum=0, *, cacheDirectory=None):
        """Data: Return an original acquisition as a lazy MRI image matrix.

        scanNum:
            Zero-based index in this collection.

        cacheDirectory:
            Optional local cache override for a deferred acquisition.
            None uses the scan's existing cache configuration.

        Returns:
            pglDataMatrix containing dimensions (x, y, z, volume); a
            three-dimensional scan (an anatomy, say) has one volume. It never
            raises: an invalid scan, a missing source, or a storage, format or
            integrity failure warns (level 2), saying why, and returns None.

        Always reads the original acquisition source with every volume,
        including volumes removed by mriRemoveSteadyStateVolumes; use
        getDataMatrix(source="raw") to leave those out. Does not use scan.data,
        which may contain working-image edits.

        Deferred sources may require complete download/materialization.
        Construction reads headers, but does not compute scientific arrays.
        Deferred voxel reads apply NIfTI scaling and convert to float32.

        Does not attach the returned matrix, publish a checkpoint, alter
        current-stage selection, or modify the scan's backing/localPath.

        Keep source/cache files unchanged and available while the matrix or
        any lazy views depend on them. Close the matrix when finished.

        Example:
            matrix = session.mri.getAcquisitionDataMatrix(4)
        """
        try:
            return self._getAcquisitionDataMatrix(scanNum, cacheDirectory=cacheDirectory)
        except Exception as error:
            pglMessages.warning(f"The acquisition of MRI scan {scanNum} could not be read: {pglMessages.formatError(error)}")
            return None

    # =====================================================================
    def _getAcquisitionDataMatrix(self, scanNum, *, cacheDirectory):
        """getAcquisitionDataMatrix's work: raises where getAcquisitionDataMatrix warns."""
        from numbers import Integral
        from pathlib import Path

        from .pglMessages import pglMessages

        scans = list(self.scans)

        if isinstance(scanNum, (bool, np.bool_)) or not isinstance(scanNum, Integral):
            pglMessages.warning("scanNum must be a zero-based integer.", callerNameDepth=2)
            return None

        scanNum = int(scanNum)
        if not 0 <= scanNum < len(scans):
            validRange = f"0 through {len(scans) - 1}" if scans else "(no scans)"
            pglMessages.warning(f"scanNum {scanNum} is out of bounds. Valid indices: {validRange}.", callerNameDepth=2)
            return None

        scan = scans[scanNum]
        scanUUID = scan.uuid

        # A stage must resolve to exactly one acquisition in this collection.
        if sum(candidate.uuid == scanUUID for candidate in scans) != 1:
            raise ValueError("The selected scan UUID occurs more than once in this MRI collection.")

        sourceIdentity = None
        if scan._backing is not None:
            if not isinstance(scan._backing, pglMRIFileBacking):
                raise TypeError("Unsupported MRI acquisition backing.")

            cache = scan._cacheDirectory if cacheDirectory is None else cacheDirectory
            if cache is None or not str(cache).strip():
                pglMessages.warning("A local cacheDirectory is required for this acquisition.", callerNameDepth=2)
                return None

            # The backing verifies its recorded identity during materialization.
            # Do not replace acquisition bindings with a derived/working image.
            path = Path(scan._backing.materialize(cache))
            sourceIdentity = scan._backing.expectedIdentity

        elif scan.localPath:
            path = Path(scan.localPath).expanduser().absolute()

        else:
            pglMessages.warning(f"MRI scan {scanNum} has no acquisition source.", callerNameDepth=2)
            return None

        # Verify preserved header provenance before constructing deferred reads.
        # Local-only sources without an expected identity are not thereby
        # certified against a historical full-payload hash.
        snapshot = pglMRINiftiMetadata.read(path)
        original = scan.sourceMetadata.get("nifti")

        if original is not None and not pglMRINiftiMetadata._originalSnapshotsMatch(original, snapshot):
            raise ValueError("Acquisition header differs from its preserved original snapshot.")

        matrix = pglMRIData.fromNifti(
            path,
            scanUUID=scanUUID,
            sourceStageID=f"acquisition:{scanUUID}",
            name=f"acquisition.{scanUUID}",
        )

        # Preserve original on-disk header provenance separately from the
        # working NiBabel header snapshot carried by pglMRIData.
        matrix.provenance = {
            **matrix.provenance,
            "originalNifti": snapshot,
        }
        if sourceIdentity is not None:
            matrix.provenance["sourceIdentity"] = sourceIdentity
        else:
            # Detect changes to an unpinned source without hashing the whole
            # file each time a lazy view is selected.
            state = path.stat()
            matrix.provenance["sourceFileStat"] = {
                "device": state.st_dev,
                "inode": state.st_ino,
                "sizeBytes": state.st_size,
                "modifiedNS": state.st_mtime_ns,
                "changedNS": state.st_ctime_ns,
            }

        return matrix
    
    def _getSession(self, *, required=True):
        """Return the live owning session without reading scientific data.

        Ownership is runtime-only and established by pglSession when this
        collection is attached. Never searches for a session globally.

        required=False permits an unattached collection or an expired owner.
        """
        reference = self._sessionReference
        session = None if reference is None else reference()

        if session is None and required:
            raise ValueError(
                "This MRI collection is not attached to a live session. "
                "Attach it with session.add(mri) before accessing action products."
            )

        return session

    def _bindSession(self, session):
        """Bind this collection to one live session without creating a cycle.

        Called by the session attachment observer, not by scientific actions.
        Rebinding to the same owner is harmless. Sharing one live MRI collection
        between sessions is rejected because its current-stage history would
        otherwise be ambiguous.
        """
        import weakref

        from .pglSession import pglSession

        if not isinstance(session, pglSession):
            raise TypeError("MRI ownership requires a pglSession.")
        if session.mri is not self:
            raise ValueError("The session must attach this MRI collection before binding it.")

        owner = self._getSession(required=False)
        if owner is not None and owner is not session:
            raise ValueError("This MRI collection already belongs to another live session.")

        self._sessionReference = weakref.ref(session)

    def _unbindSession(self, session):
        """Remove this owner's runtime connection without closing payloads.

        Detachment does not delete matrices, alter history, or close readers.
        References belonging to a different owner are never removed.
        """
        if self._getSession(required=False) is session:
            self._sessionReference = None
            
    def _getCommittedImageStages(self):
        """Collect explicit replacement stages from the owning session history.

        Only successful executions and committed image products participate.
        Existing imageStages metadata alone does not declare a replacement.

        New declaration:
            product.metadata["imageReplacements"] = {
                "schemaVersion": 1,
                "stages": [
                    {
                        "scanUUID": ...,
                        "stageID": ...,
                        "matrixName": ...,
                        "matrixUUID": ...,
                        "inputStageID": ...,
                        "replacesStageID": ...,
                    },
                ],
            }

        stageID must be:
            product:<productID>:<matrixName>

        matrixUUID identifies the working matrix independently of its storage
        revision. Checkpoint publication generates new revision IDs, while
        retaining the matrix's scientific-object UUID.

        Returns:
            stages: Records accepted by pglMRIData._resolveImageStage().
            bindings: Stage ID -> exact product/matrix identities.

        Reads metadata only. Does not inspect payload availability or record
        product consumption; the accessor records the selected dependency.

        An unattached collection has no session replacement history.
        """
        from copy import deepcopy
        from uuid import UUID

        from .pglPipeline import pglActionStatus

        session = self._getSession(required=False)
        if session is None: return [], {}

        stages = []
        bindings = {}
        seenProducts = set()

        def requireText(value, label):
            if (
                not isinstance(value, str) or not value.strip()
                or any(character in value for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError(f"{label} must be a nonblank string without NUL or newlines.")

        def requireUUID(value, label):
            requireText(value, label)
            try:
                canonical = str(UUID(value))
            except (ValueError, AttributeError):
                raise ValueError(f"{label} must be a canonical UUID.") from None
            if canonical != value:
                raise ValueError(f"{label} must be a canonical UUID.")

        expectedFields = {
            "scanUUID", "stageID", "matrixName", "matrixUUID",
            "inputStageID", "replacesStageID",
        }

        for entry in session.actionHistory:
            if entry.actionStatus != pglActionStatus.SUCCESS: continue

            for product in entry.actionProducts:
                if product.get("recordStatus") != "committed": continue

                metadata = product.get("metadata")
                if not isinstance(metadata, dict):
                    raise ValueError("Committed product metadata must be a dictionary.")
                if "imageReplacements" not in metadata: continue

                if product.get("kind") != "image":
                    raise ValueError("Only image products may declare image replacements.")

                productID = product.get("productID")
                requireUUID(productID, "Replacement productID")

                if productID in seenProducts:
                    raise ValueError("A replacement product occurs more than once in session history.")
                seenProducts.add(productID)

                if product.get("producerActionID") != entry.actionID:
                    raise ValueError("Replacement product disagrees with its producing execution.")

                declaration = metadata["imageReplacements"]
                if (
                    type(declaration) is not dict
                    or set(declaration) != {"schemaVersion", "stages"}
                    or type(declaration["schemaVersion"]) is not int
                    or declaration["schemaVersion"] != 1
                ):
                    raise ValueError("Unsupported image replacement declaration.")

                records = declaration["stages"]
                if type(records) is not list or not records:
                    raise ValueError("Image replacement declaration requires nonempty stages.")

                productScans = set()
                productMatrices = set()

                for record in records:
                    if type(record) is not dict or set(record) != expectedFields:
                        raise ValueError("Invalid replacement-stage fields.")

                    for field in expectedFields:
                        requireText(record[field], field)
                    requireUUID(record["scanUUID"], "scanUUID")
                    requireUUID(record["matrixUUID"], "matrixUUID")

                    # One replacement per acquisition in a producing product.
                    if record["scanUUID"] in productScans:
                        raise ValueError("One product declares multiple replacements for the same scan.")
                    if record["matrixName"] in productMatrices:
                        raise ValueError("Replacement matrix names must be distinct within a product.")

                    productScans.add(record["scanUUID"])
                    productMatrices.add(record["matrixName"])

                    stageID = record["stageID"]
                    expectedID = f"product:{productID}:{record['matrixName']}"
                    if stageID != expectedID:
                        raise ValueError("Replacement stage identity disagrees with its product and matrix.")
                    if stageID in bindings:
                        raise ValueError("Repeated replacement-stage identity.")

                    stages.append({
                        key: deepcopy(value)
                        for key, value in record.items()
                        if key != "matrixUUID"
                    })
                    bindings[stageID] = {
                        "productID": productID,
                        "producerActionID": entry.actionID,
                        "matrixUUID": record["matrixUUID"],
                    }

        return stages, bindings

    # ========================================================================
    def _getCommittedVolumeDiscards(self):
        """Collect removed acquisition volumes from committed history products.

        Declared by pglActionsMRI.mriRemoveSteadyStateVolumes as products of
        kind "volumeDiscard" whose metadata["volumeDiscards"] lists, per scan,
        the cumulative discardedVolumeIndices (original acquisition indices).

        Returns {scanUUID: {"volumeIndices": sorted list, "productIDs": list}}.
        Reads metadata only. An unattached collection has no discards.
        """
        from .pglPipeline import pglActionStatus

        session = self._getSession(required=False)
        if session is None: return {}

        discards = {}
        for entry in session.actionHistory:
            if entry.actionStatus != pglActionStatus.SUCCESS: continue
            for product in entry.actionProducts:
                if product.get("kind") != "volumeDiscard" or product.get("recordStatus") != "committed": continue
                for record in (product.get("metadata") or {}).get("volumeDiscards", []):
                    indices = record.get("discardedVolumeIndices")
                    if type(indices) is not list or any(type(index) is not int or index < 0 for index in indices):
                        raise ValueError(f"Volume-discard product {product.get('name')!r} has invalid discardedVolumeIndices.")
                    current = discards.setdefault(record["scanUUID"], {"volumeIndices": set(), "productIDs": []})
                    current["volumeIndices"].update(indices)
                    if product["productID"] not in current["productIDs"]: current["productIDs"].append(product["productID"])

        return {scanUUID: {"volumeIndices": sorted(value["volumeIndices"]), "productIDs": value["productIDs"]} for scanUUID, value in discards.items()}

    # ========================================================================
    def getDiscardedVolumes(self, scanNum=0):
        """Data: Return the original acquisition volume indices removed from a scan.

        Volumes removed by pglActionsMRI.mriRemoveSteadyStateVolumes are left
        out of every getDataMatrix() view unless includeDiscarded=True. Returns an
        empty list when none were removed, or None after a warning for an
        invalid scanNum.

        Example:
            removed = session.mri.getDiscardedVolumes(4)   # e.g. [0, 1]
        """
        from numbers import Integral

        from .pglMessages import pglMessages

        scans = list(self.scans)
        if isinstance(scanNum, (bool, np.bool_)) or not isinstance(scanNum, Integral) or not 0 <= int(scanNum) < len(scans):
            validRange = f"0 through {len(scans) - 1}" if scans else "(no scans)"
            pglMessages.warning(f"scanNum {scanNum!r} is not a valid scan index. Valid indices: {validRange}.")
            return None
        record = self._getCommittedVolumeDiscards().get(scans[int(scanNum)].uuid)
        return list(record["volumeIndices"]) if record else []

    # ========================================================================
    def getDataMatrix(self, scanNum=0, *, source=None, stageID=None, includeDiscarded=False, lazy=True, cacheDirectory=None):
        """Data #1: Return a selected MRI image as a voxel-by-volume pglDataMatrix.

        scanNum:
            Zero-based index in this MRI collection.

        source:
            None or "current": current committed replacement, otherwise raw.
            "raw": explicitly read the original acquisition.

        includeDiscarded:
            False (default) leaves out volumes removed by
            pglActionsMRI.mriRemoveSteadyStateVolumes (see
            getDiscardedVolumes()), for every source and stage, raw included.
            True keeps them, for example to inspect the removed volumes.
        The originalVolumeIndex coordinate keeps acquisition numbering.

        stageID:
            Exact retained stage, or acquisition:<scanUUID>.
            Mutually exclusive with an explicitly supplied source.

        lazy:
            True preserves deferred arrays.
            False computes the selected data and rejects nonfinite values.

        Returns:
            pglDataMatrix containing an xarray.DataArray with dimensions
            (voxel, volume), MRI metadata, and selection provenance.

        The result is an analysis view, not a newly attached scientific product.
        It is not automatically added to dataMatrices or checkpointed.

        It never raises: when the matrix cannot be made (an invalid scan or
        argument, inconsistent history, a missing replacement payload, an
        identity mismatch, an unreadable file), it warns (level 2), saying
        why, and returns None. Never silently falls back to raw when a
        declared replacement is unavailable. A three-dimensional scan (an
        anatomy, say) gives one volume.

        Inside an action, derived selection records consumption of the exact
        committed product through pglProductSelector.

        Does not change current stages, apply transforms, normalize values,
        publish products, or delete intermediates.

        Lazy views borrow their source resources. Keep the owning session and
        source matrices/files available while using them.

        Example:
            matrix = session.mri.getDataMatrix(4)                # current stage
            original = session.mri.getDataMatrix(4, source="raw")
        """
        try:
            return self._getDataMatrix(scanNum, source=source, stageID=stageID, includeDiscarded=includeDiscarded, lazy=lazy, cacheDirectory=cacheDirectory)
        except Exception as error:
            pglMessages.warning(f"The data matrix of MRI scan {scanNum} could not be made: {pglMessages.formatError(error)}")
            return None

    # =====================================================================
    def getDataStages(self, scanNum=0):
        """Data #2: The versions of a scan's data that getDataMatrix() and display() can show, oldest first: its raw acquisition, then
        each committed replacement (e.g. motion-corrected images), each replacing the one before. The volume viewer's Data dropdown offers
        these.

        Each is a dict:
            stageID: what getDataMatrix(stageID=...) and display(stageID=...) take (acquisition:<scanUUID> for the raw acquisition).
            label: readable, e.g. "Raw acquisition" or "Motion-corrected images (#12 mriMotionCorrect)".
            productID, actionIndex, actionName: the product holding it, and the action in session history that made it (None for raw).
            current: True for the one getDataMatrix() and display() show by default (the latest).
            available: False when its data was released (keepImageStage(..., keep=False)), so it can no longer be read.

        Returns an empty list, after a warning, for an invalid scanNum or inconsistent replacement history.

        Example:
            stages = session.mri.getDataStages(4)
            session.mri.display(4, stageID=stages[0]["stageID"])   # the raw acquisition
        """
        try:
            return self._getDataStages(scanNum)
        except Exception as error:
            pglMessages.warning(f"The data stages of MRI scan {scanNum} could not be listed: {pglMessages.formatError(error)}")
            return []

    # =====================================================================
    def printDataStages(self, scanNum=0):
        """Information: Print the versions of a scan's data (getDataStages()), oldest first, marking the current one (shown by default)
        and any whose data was released.

        Example:
            session.mri.printDataStages(4)
        """
        stages = self.getDataStages(scanNum)
        if not stages: return
        lines = [f"MRI scan {scanNum} data stages (oldest first; * current, shown by default):"]
        for stage in stages:
            note = "" if stage["available"] else "  (released)"
            lines.append(f"  {'*' if stage['current'] else ' '} {stage['label']}{note}\n      stageID={stage['stageID']}")
        pglMessages.message("\n".join(lines))

    # =====================================================================
    def _getDataStages(self, scanNum):
        """getDataStages's work: raises where getDataStages warns."""
        from numbers import Integral

        from .pglPipeline import pglDerivedProduct

        scans = list(self.scans)
        if isinstance(scanNum, (bool, np.bool_)) or not isinstance(scanNum, Integral) or not 0 <= int(scanNum) < len(scans):
            validRange = f"0 through {len(scans) - 1}" if scans else "(no scans)"
            raise ValueError(f"scanNum {scanNum!r} is not a valid scan index. Valid indices: {validRange}.")
        scanUUID = scans[int(scanNum)].uuid
        acquisitionID = f"acquisition:{scanUUID}"

        # the committed replacement chain (validated as getDataMatrix validates it), then walked from the acquisition
        records, bindings = self._getCommittedImageStages()
        currentRecord = pglMRIData._resolveImageStage(scanUUID, records)
        currentID = acquisitionID if currentRecord is None else currentRecord["stageID"]
        successors = {record["replacesStageID"]: record for record in records if record["scanUUID"] == scanUUID}

        # each product's readable title and the action that made it, by product ID
        session = self._getSession(required=False)
        replacementIDs = {binding["productID"] for binding in bindings.values()}
        products = {}
        for actionIndex, entry in enumerate(session.actionHistory if session is not None else []):
            for product in entry.actionProducts:
                if product.get("productID") in replacementIDs:
                    products[product["productID"]] = (pglDerivedProduct.describeRecord(product)["label"], actionIndex, entry.actionName)

        stages = [{"stageID": acquisitionID, "label": "Raw acquisition", "productID": None, "actionIndex": None, "actionName": None,
                   "current": currentID == acquisitionID, "available": True}]
        stageID = acquisitionID
        while stageID in successors:
            record = successors[stageID]
            stageID = record["stageID"]
            productID = bindings[stageID]["productID"]
            label, actionIndex, actionName = products.get(productID, (record["matrixName"], None, None))
            stages.append({"stageID": stageID, "label": f"{label} (#{actionIndex} {actionName})" if actionIndex is not None else label,
                           "productID": productID, "actionIndex": actionIndex, "actionName": actionName,
                           "current": stageID == currentID, "available": record["matrixName"] in self.dataMatrices})
        return stages

    # =====================================================================
    def _getDataMatrix(self, scanNum, *, source, stageID, includeDiscarded, lazy, cacheDirectory):
        """getDataMatrix's work: raises where getDataMatrix warns."""
        from copy import deepcopy
        from numbers import Integral

        from .pglMessages import pglMessages
        from .pglPipeline import pglProductSelector

        if source is not None and source not in ("current", "raw"):
            raise ValueError("source must be None, 'current', or 'raw'.")
        if stageID is not None:
            if not isinstance(stageID, str) or not stageID.strip():
                raise ValueError("stageID must be a nonblank string or None.")
            if source is not None:
                raise ValueError("Supply source or stageID, not both.")
        if type(lazy) is not bool:
            raise TypeError("lazy must be Boolean.")
        if type(includeDiscarded) is not bool:
            raise TypeError("includeDiscarded must be Boolean.")

        scans = list(self.scans)
        if isinstance(scanNum, (bool, np.bool_)) or not isinstance(scanNum, Integral):
            pglMessages.warning("scanNum must be a zero-based integer.", callerNameDepth=2)
            return None

        scanNum = int(scanNum)
        if not 0 <= scanNum < len(scans):
            validRange = f"0 through {len(scans) - 1}" if scans else "(no scans)"
            pglMessages.warning(f"scanNum {scanNum} is out of bounds. Valid indices: {validRange}.", callerNameDepth=2)
            return None

        scan = scans[scanNum]
        scanUUID = scan.uuid
        if sum(candidate.uuid == scanUUID for candidate in scans) != 1:
            raise ValueError("Selected scan UUID is ambiguous in this MRI collection.")

        acquisitionID = f"acquisition:{scanUUID}"
        selected = None
        binding = None

        # Explicit acquisition access deliberately bypasses replacement history.
        # It is an override, not a fallback after a replacement error.
        explicitRaw = source == "raw" or stageID == acquisitionID

        if not explicitRaw:
            stages, bindings = self._getCommittedImageStages()
            selected = pglMRIData._resolveImageStage(scanUUID, stages, stageID=stageID)
            if selected is not None:
                binding = bindings[selected["stageID"]]

        if selected is None:
            imageMatrix = self.getAcquisitionDataMatrix(scanNum, cacheDirectory=cacheDirectory)
            if imageMatrix is None: return None

            resolvedStageID = acquisitionID
            productID = None
            producerActionID = None
            matrixName = None

        else:
            session = self._getSession()
            matrixName = selected["matrixName"]

            if matrixName not in self.dataMatrices:
                raise ValueError(
                    f"Image stage {selected['stageID']!r} has no retained matrix "
                    f"{matrixName!r}. Its payload may have been released. "
                    "Use source='raw' only if acquisition data is intended."
                )

            imageMatrix = self.dataMatrices[matrixName]
            if not isinstance(imageMatrix, pglDataMatrix):
                raise TypeError("Replacement attachment must be a pglDataMatrix.")
            if imageMatrix.uuid != binding["matrixUUID"]:
                raise ValueError("Replacement matrix UUID differs from its committed stage record.")

            image = pglMRIData.validate(imageMatrix)
            metadata = image.attrs["pglMRI"]

            if metadata["scanUUID"] != scanUUID:
                raise ValueError("Replacement matrix belongs to another acquisition.")
            if metadata["sourceStageID"] != selected["stageID"]:
                raise ValueError("Replacement matrix metadata identifies a different image stage.")

            # Resolving by exact product ID also records consumption when an
            # execution recorder is active. Never resolve by display name.
            product = pglProductSelector(productID=binding["productID"], kind="image").resolve(session)
            if product is None:
                raise ValueError("The selected replacement product could not be resolved.")
            if product.producerActionID != binding["producerActionID"]:
                raise ValueError("Replacement producer identity changed during selection.")

            resolvedStageID = selected["stageID"]
            productID = binding["productID"]
            producerActionID = binding["producerActionID"]

        view = pglMRIData.getDataMatrix(imageMatrix, lazy=lazy)

        # Leave out volumes removed by mriRemoveSteadyStateVolumes from every
        # source, raw included, unless the caller explicitly asks for them.
        discarded = None if includeDiscarded else self._getCommittedVolumeDiscards().get(scanUUID)
        if discarded:
            originalIndices = view.coords["originalVolumeIndex"].values
            kept = np.flatnonzero(~np.isin(originalIndices, discarded["volumeIndices"]))
            if kept.size == 0:
                raise ValueError(f"Every volume of scan {scanNum} was removed by a volume-discard product.")
            attrs = deepcopy(view.attrs)
            view = view.isel(volume=kept)
            attrs["pglMRI"]["volumeIndices"] = [int(index) for index in originalIndices[kept]]
            view.attrs = attrs
            # Inside an action, resolving by exact ID records the dependency.
            session = self._getSession()
            for discardProductID in discarded["productIDs"]:
                if pglProductSelector(productID=discardProductID, kind="volumeDiscard").resolve(session) is None:
                    raise ValueError("A volume-discard product could not be resolved.")

        result = pglDataMatrix(view, name=f"{scan.name or scanUUID} data")

        # This records the selection, not a claim that a new processing action
        # produced or committed the returned analysis view.
        result.provenance = {
            "operation": "MRIDataMatrixView",
            "scanUUID": scanUUID,
            "sourceStageID": resolvedStageID,
            # Raw reads construct fresh wrappers for the same acquisition.
            "sourceMatrixUUID": imageMatrix.uuid if selected is not None else None,
            "sourceMatrixRevisionID": imageMatrix.matrixRevisionID,
            "matrixName": matrixName,
            "productID": productID,
            "producerActionID": producerActionID,
            "selection": {
                "source": source,
                "stageID": stageID,
                "includeDiscarded": includeDiscarded,
                "lazy": lazy,
            },
            "discardedVolumeIndices": list(discarded["volumeIndices"]) if discarded else [],
            "volumeDiscardProductIDs": list(discarded["productIDs"]) if discarded else [],
            "sourceProvenance": deepcopy(imageMatrix.provenance),
        }

        return result
    
    def publishImageReplacement(self, action, matrix, *, scanNum=0, inputStageID, replacesStageID, outputName, cacheDirectory, label=None):
        """Image stages: Publish one replacement through the shared multi-scan publisher.

        Retains the existing single-scan API. Publication, validation, Zarr
        storage, and action commitment semantics are implemented centrally.
        """
        from dask.diagnostics import ProgressBar
        from .pglMessages import pglMessages
        return self.publishImageReplacements(
            action,
            [{
                "scanNum": scanNum,
                "matrix": matrix,
                "inputStageID": inputStageID,
                "replacesStageID": replacesStageID,
            }],
            outputName=outputName,
            cacheDirectory=cacheDirectory,
            label=label,
        )
        
    @operationProgress("Publishing MRI replacements")
    def publishImageReplacements(self, action, replacements, *, outputName, cacheDirectory, metadata=None, inputProductIDs=None, label=None):
        """Image stages: Publish multiple scan replacements as one committed image product.

        replacements:
            Nonempty list of dictionaries containing exactly:
                scanNum
                matrix
                inputStageID
                replacesStageID

            Each matrix is a native-shaped MRI pglDataMatrix whose metadata
            identifies its scientific input stage before publication.

        metadata:
            Additional product metadata, such as transform and sampling
            provenance. imageReplacements is reserved for this publisher.

        inputProductIDs:
            Additional scientific dependencies. Each must be either committed
            in this session or already registered in this active execution.
            Supports immediate application of newly estimated transforms.

        label:
            Readable title of the image product (pglAction.registerProduct).
            None uses the action's outputLabel, if it has one.

        Validates every selection before writing. Writes each image through
        the existing Zarr backend and reopens it lazily.

        All completed matrices are attached in one dictionary assignment.
        One product declares every replacement. Action success determines
        commitment; no independent current-stage pointer is changed.

        Failure can leave cache bundles and, after attachment, diagnostic
        matrices. No filesystem or arbitrary observer rollback is claimed.
        Current selection ignores uncommitted declarations.

        Does not close existing readers or delete intermediates. The action
        runner applies its retention policy only after successful commitment.
        Concurrent actions on the same session remain unsupported.
        """
        _progress = currentProgress()
        import os
        from copy import deepcopy
        from numbers import Integral
        from pathlib import Path
        from uuid import uuid4

        import dask.array as da

        from .pglExternalTools import getExecutionRecorder, _copyProvenance
        from .pglPipeline import pglAction, pglActionStatus, pglProductSelector
        from .pglStorage import pglStorage

        session = self._getSession()
        recorder = getExecutionRecorder()

        if (
            not isinstance(action, pglAction)
            or not getattr(action, "_executionInProgress", False)
            or recorder is None
            or not action.actionHistory
            or recorder.actionID != action.actionHistory[-1].actionID
        ):
            raise RuntimeError("Image publication requires its producing action's active execution.")

        if session._failedActionIDs or self._failedActionIDs:
            raise ValueError("Cannot publish replacements on a working object with unresolved failures.")

        def requireText(value, label):
            if (
                not isinstance(value, str) or not value.strip()
                or any(character in value for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError(f"{label} must be a nonblank string without NUL or newlines.")

        requireText(outputName, "outputName")

        if type(replacements) is not list or not replacements:
            raise ValueError("replacements must be a nonempty list.")

        cacheText = os.fspath(cacheDirectory)
        if (
            not isinstance(cacheText, str) or not cacheText.strip()
            or "://" in cacheText or "::" in cacheText
            or any(character in cacheText for character in ("\x00", "\n", "\r"))
        ):
            raise ValueError("cacheDirectory must be an ordinary local path.")

        metadata = {} if metadata is None else _copyProvenance(metadata)
        if type(metadata) is not dict:
            raise TypeError("metadata must be a dictionary.")
        if {"imageReplacements", "_productRevision"}.intersection(metadata):
            raise ValueError("Replacement/revision metadata is reserved for the publisher.")

        dependencies = [] if inputProductIDs is None else _copyProvenance(inputProductIDs)
        if type(dependencies) is not list:
            raise TypeError("inputProductIDs must be a list.")
        for identifier in dependencies: requireText(identifier, "Input product ID")
        if len(set(dependencies)) != len(dependencies):
            raise ValueError("Input product IDs must be unique.")

        stagedProducts = recorder.exportProducts()
        if any(record["name"] == outputName for record in stagedProducts):
            raise ValueError("This execution already registered outputName.")
        if any(
            record.get("name") == outputName and record.get("recordStatus") == "committed"
            for entry in session.actionHistory
            if entry.actionStatus == pglActionStatus.SUCCESS
            for record in entry.actionProducts
        ):
            raise ValueError("outputName already identifies a committed product; choose a new name.")

        # Same-execution dependencies need no committed selector yet. Their
        # exact IDs are linked in the output and commit with the same history.
        stagedByID = {record["productID"]: record for record in stagedProducts}

        for identifier in dependencies:
            if identifier in stagedByID:
                if stagedByID[identifier]["producerActionID"] != recorder.actionID:
                    raise ValueError("Staged dependency belongs to another execution.")
            else:
                product = pglProductSelector(productID=identifier).resolve(session)
                if product is None:
                    raise ValueError("An explicit scientific dependency is unavailable.")

        stages, bindings = self._getCommittedImageStages()
        scans = list(self.scans)
        attachments = dict(self.dataMatrices)
        scanUUIDs = [scan.uuid for scan in scans]
        productID = str(uuid4())
        prepared = []
        selectedScans = set()

        stagedScans = set()
        for record in stagedProducts:
            declaration = record.get("metadata", {}).get("imageReplacements", {})
            for stage in declaration.get("stages", []):
                stagedScans.add(stage["scanUUID"])

        expectedFields = {"scanNum", "matrix", "inputStageID", "replacesStageID"}

        for request in replacements:
            if type(request) is not dict or set(request) != expectedFields:
                raise ValueError("Each replacement requires scanNum, matrix, inputStageID, and replacesStageID.")

            index = request["scanNum"]
            if isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral):
                raise TypeError("scanNum must be a zero-based integer.")
            index = int(index)
            if not 0 <= index < len(scans):
                raise ValueError("scanNum is outside this MRI collection.")

            scanUUID = scanUUIDs[index]
            if scanUUIDs.count(scanUUID) != 1:
                raise ValueError("Selected acquisition UUID is ambiguous.")
            if scanUUID in selectedScans or scanUUID in stagedScans:
                raise ValueError("This execution may replace each scan only once.")
            selectedScans.add(scanUUID)

            inputStageID = request["inputStageID"]
            replacesStageID = request["replacesStageID"]
            requireText(inputStageID, "inputStageID")
            requireText(replacesStageID, "replacesStageID")

            matrix = request["matrix"]
            image = pglMRIData.validate(matrix)
            pglStorage.requireSafeSave(matrix)
            imageMetadata = image.attrs["pglMRI"]

            if imageMetadata["scanUUID"] != scanUUID:
                raise ValueError("Replacement matrix belongs to another acquisition.")
            if imageMetadata["sourceStageID"] != inputStageID:
                raise ValueError("Replacement matrix must identify its scientific input before publication.")

            acquisitionID = f"acquisition:{scanUUID}"
            current = pglMRIData._resolveImageStage(scanUUID, stages)
            currentID = acquisitionID if current is None else current["stageID"]
            if replacesStageID != currentID:
                raise ValueError("replacesStageID is not the current committed stage.")

            pglMRIData._resolveImageStage(scanUUID, stages, stageID=inputStageID)

            # Preserve exact image dependencies even when input and replaced
            # stages differ, as in recomputation from original acquisitions.
            for identifier in dict.fromkeys((inputStageID, replacesStageID)):
                if identifier == acquisitionID: continue
                binding = bindings[identifier]
                product = pglProductSelector(productID=binding["productID"], kind="image").resolve(session)
                if product is None:
                    raise ValueError("An upstream image product is unavailable.")
                if product.productID not in dependencies:
                    dependencies.append(product.productID)

            # Readable attachment name; stable scientific identities remain in provenance.
            baseName = f"{outputName}_scan{index}"
            matrixName = baseName
            suffix = 2
            while matrixName in attachments:
                matrixName = f"{baseName}_v{suffix}"
                suffix += 1
            
            candidate = {
                "scanUUID": scanUUID,
                "stageID": f"product:{productID}:{matrixName}",
                "matrixName": matrixName,
                "inputStageID": inputStageID,
                "replacesStageID": replacesStageID,
            }
            pglMRIData._resolveImageStage(scanUUID, [*stages, candidate])

            prepared.append({
                "matrix": matrix,
                "image": image,
                "imageAttrs": deepcopy(image.attrs),
                "candidate": candidate,
            })

        def requireUnchanged():
            """Check bindings/history before attachment, without computing arrays."""
            if self._getSession() is not session or session.mri is not self:
                raise ValueError("MRI ownership changed during publication.")
            if session._failedActionIDs or self._failedActionIDs:
                raise ValueError("The working object acquired an unresolved failure.")

            if (
                len(self.scans) != len(scans)
                or any(left is not right for left, right in zip(self.scans, scans))
                or [scan.uuid for scan in self.scans] != scanUUIDs
            ):
                raise ValueError("MRI acquisition collection changed during publication.")

            if (
                set(self.dataMatrices) != set(attachments)
                or any(self.dataMatrices[name] is not matrix for name, matrix in attachments.items())
            ):
                raise ValueError("MRI attachments changed during publication.")

            currentStages, currentBindings = self._getCommittedImageStages()
            if currentStages != stages or currentBindings != bindings:
                raise ValueError("Committed replacement history changed during publication.")

            for item in prepared:
                if item["matrix"].data is not item["image"] or item["image"].attrs != item["imageAttrs"]:
                    raise ValueError("A replacement matrix changed during publication.")
                pglStorage.requireSafeSave(item["matrix"])

        def requireFinite(block):
            if not np.isfinite(block).all():
                raise ValueError("Replacement image contains nonfinite voxel values.")
            return block

        root = Path(cacheText).expanduser().absolute() / "mriImages"
        opened = {}
        declarations = []
        attachmentAttempted = False

        try:
            for imagePosition, item in enumerate(prepared):
                _imageProgress = _progress.section(imagePosition / len(prepared), (imagePosition + 1) / len(prepared))
                requireUnchanged()
                candidate = item["candidate"]
                image = item["image"]
                statusOutput(f"Writing replacement image {candidate['scanUUID']} ({imagePosition} of {len(prepared)} completed): shape={image.shape}, dtype={image.dtype}.")
                

                outputData = image.copy(deep=False)
                outputData.attrs = deepcopy(item["imageAttrs"])
                outputData.attrs["pglMRI"]["sourceStageID"] = candidate["stageID"]

                values = da.asarray(outputData.data)
                outputData.data = values.map_blocks(
                    requireFinite,
                    dtype=values.dtype,
                    meta=np.empty((0,) * values.ndim, dtype=values.dtype),
                )

                output = pglDataMatrix(outputData, name=candidate["matrixName"])
                output.provenance = {
                    "operation": "MRIImageReplacement",
                    "productID": productID,
                    "producerActionID": recorder.actionID,
                    "scanUUID": candidate["scanUUID"],
                    "inputStageID": candidate["inputStageID"],
                    "replacesStageID": candidate["replacesStageID"],
                    "sourceProvenance": deepcopy(item["matrix"].provenance),
                }
                matrixUUID = output.uuid
                pglMRIData.validate(output)

                # Dask reports completed graph tasks, not bytes or volumes.
                # The graph includes delayed correction and Zarr writing.
                with noProgressBar(minimum=0, dt=0.5):
                    with daskProgress(_imageProgress.section(0, 0.95), f"Writing image {candidate['scanUUID']}"):
                        savedPath = pglStorage.saveDataMatrix(output, root)

                statusOutput("Zarr write finished. Reopening and validating replacement metadata.")
                restored = pglStorage.loadDataMatrix(savedPath)
                opened[candidate["matrixName"]] = restored

                stored = pglMRIData.validate(restored)
                if restored.uuid != matrixUUID:
                    raise ValueError("Zarr restoration changed the replacement matrix UUID.")
                if stored.shape != outputData.shape or stored.dtype != outputData.dtype:
                    raise ValueError("Zarr restoration changed replacement shape or dtype.")
                if stored.attrs != outputData.attrs:
                    raise ValueError("Zarr restoration changed replacement metadata.")

                declarations.append({**candidate, "matrixUUID": matrixUUID})
                _imageProgress(1, f"Image {candidate['scanUUID']} — written and validated")
                statusOutput("All replacement images have been written and validated.")
                
            requireUnchanged()
            if set(opened).intersection(attachments):
                raise ValueError("A replacement attachment name already exists.")

            # One assignment installs the complete batch. Observer failures can
            # occur after assignment, so do not close potentially attached readers.
            statusOutput(f"All {len(prepared)} replacement images validated. Attaching matrices and registering the image product.")
            attachmentAttempted = True
            self.dataMatrices = {**attachments, **opened}

            return action.registerProduct(
                outputName,
                "image",
                session=session,
                productID=productID,
                label=label,
                inputProductIDs=dependencies,
                metadata={
                    **metadata,
                    "imageReplacements": {
                        "schemaVersion": 1,
                        "stages": declarations,
                    },
                },
            )

        finally:
            if not attachmentAttempted:
                for matrix in opened.values():
                    matrix.close()
            
    def releaseImageIntermediates(self, *, keepStageIDs=None, dryRun=False):
        """Image stages: Release superseded image attachments while preserving provenance.

        Always keeps:
            Each scan's current committed replacement.
            Persistently pinned stages set through keepImageStage().
            Additional keepStageIDs supplied for this call.
            Matrices not declared as committed image replacements.

        keepStageIDs:
            Optional list/tuple of extra historical stages to retain for this
            call. Does not create or remove persistent pins.

        dryRun:
            Return the proposed changes without changing attachments.

        Removing an attachment excludes it from subsequent checkpoint saves.
        Complete stage/product history remains, so requests for released data
        fail explicitly instead of silently selecting another stage.

        Does not delete cache/database files or close readers. Existing lazy
        views may still depend on detached matrices. Saved checkpoints are
        never modified.

        Validation completes before a single dictionary replacement.
        Failed working objects are rejected. Concurrent execution/mutation is
        unsupported. Automatic action integration is not implemented here.

        Example:
            session.mri.releaseImageIntermediates(dryRun=True)   # preview
            session.mri.releaseImageIntermediates()
        """
        from .pglExternalTools import getExecutionRecorder

        session = self._getSession()

        if getExecutionRecorder() is not None:
            raise RuntimeError("Release image intermediates only outside action execution.")
        if session._failedActionIDs or self._failedActionIDs:
            raise ValueError("Cannot release intermediates from a working object with unresolved action failures.")
        if type(dryRun) is not bool:
            raise TypeError("dryRun must be Boolean.")

        if keepStageIDs is None:
            keepStageIDs = []
        elif not isinstance(keepStageIDs, (list, tuple)):
            raise TypeError("keepStageIDs must be a list/tuple of exact stage IDs or None.")
        else:
            keepStageIDs = list(keepStageIDs)

        if any(
            not isinstance(identifier, str) or not identifier.strip()
            or any(character in identifier for character in ("\x00", "\n", "\r"))
            for identifier in keepStageIDs
        ):
            raise ValueError("keepStageIDs must contain nonblank stage IDs without NUL or newlines.")
        if len(set(keepStageIDs)) != len(keepStageIDs):
            raise ValueError("keepStageIDs must not contain duplicates.")

        stages, bindings = self._getCommittedImageStages()
        byID = {stage["stageID"]: stage for stage in stages}
        unknownIDs = set(keepStageIDs) - set(byID)
        if unknownIDs:
            raise ValueError(f"Requested retained image stages are not declared: {sorted(unknownIDs)}")

        persistentPins = self._getKeptImageStageIDs(stages)
        protectedIDs = set(keepStageIDs) | persistentPins

        scans = list(self.scans)
        scanPositions = {}
        for index, scan in enumerate(scans):
            scanPositions.setdefault(scan.uuid, []).append(index)

        # Validate every represented chain before preparing any removal.
        for scanUUID in sorted({stage["scanUUID"] for stage in stages}):
            if len(scanPositions.get(scanUUID, [])) != 1:
                raise ValueError("A replacement acquisition is absent or ambiguous in this MRI collection.")

            current = pglMRIData._resolveImageStage(scanUUID, stages)
            if current is not None: protectedIDs.add(current["stageID"])

        attachments = dict(self.dataMatrices)
        usedMatrixNames = set()

        for stage in stages:
            identifier = stage["stageID"]
            matrixName = stage["matrixName"]

            if matrixName in usedMatrixNames:
                raise ValueError("Multiple image stages declare the same matrix attachment name.")
            usedMatrixNames.add(matrixName)

            matrix = attachments.get(matrixName)
            if matrix is None:
                if matrixName in attachments:
                    raise TypeError(f"Image attachment {matrixName!r} is None.")
                if identifier in protectedIDs:
                    raise ValueError(f"Cannot retain unavailable image stage {identifier!r}.")
                continue

            # Never remove unrelated data that reused a historical matrix name.
            if not isinstance(matrix, pglDataMatrix):
                raise TypeError(f"Image attachment {matrixName!r} is not a pglDataMatrix.")
            if matrix.uuid != bindings[identifier]["matrixUUID"]:
                raise ValueError(f"Image attachment {matrixName!r} has a different matrix UUID.")

            image = pglMRIData.validate(matrix)
            metadata = image.attrs["pglMRI"]
            if metadata["scanUUID"] != stage["scanUUID"] or metadata["sourceStageID"] != identifier:
                raise ValueError(f"Image attachment {matrixName!r} disagrees with its declared stage.")
            if matrix._failedActionIDs:
                raise ValueError(f"Image attachment {matrixName!r} has unresolved action failures.")

        releasedNames = sorted(
            stage["matrixName"]
            for stage in stages
            if stage["stageID"] not in protectedIDs
            and stage["matrixName"] in attachments
        )

        result = {
            "dryRun": dryRun,
            "releaseMatrixNames": releasedNames,
            "retainedImageMatrixNames": sorted(byID[identifier]["matrixName"] for identifier in protectedIDs),
            "alreadyReleasedStageIDs": sorted(
                stage["stageID"]
                for stage in stages
                if stage["matrixName"] not in attachments
            ),
            "persistentlyKeptStageIDs": sorted(persistentPins),
        }

        if dryRun or not releasedNames:
            return result

        # Recheck declarations, pins, collections, and attachment identities.
        currentAttachments = self.dataMatrices
        if (
            set(currentAttachments) != set(attachments)
            or any(currentAttachments[name] is not matrix for name, matrix in attachments.items())
        ):
            raise ValueError("MRI matrix attachments changed while preparing retention.")

        currentStages, currentBindings = self._getCommittedImageStages()
        if currentStages != stages or currentBindings != bindings:
            raise ValueError("Committed image stages changed while preparing retention.")
        if self._getKeptImageStageIDs(currentStages) != persistentPins:
            raise ValueError("Persistent image retention changed while preparing release.")
        if len(self.scans) != len(scans) or any(left is not right for left, right in zip(self.scans, scans)):
            raise ValueError("MRI scan collection changed while preparing retention.")

        releasedSet = set(releasedNames)

        # Do not close readers or delete files. Returned views and other
        # references may still depend on detached matrices.
        self.dataMatrices = {
            name: matrix
            for name, matrix in attachments.items()
            if name not in releasedSet
        }

        return result
    
    def _getKeptImageStageIDs(self, stages=None):
        """Read and validate persistent image-retention annotations.

        Annotations live in scan.metadata["imageRetention"]:
            {"schemaVersion": 1, "keepStageIDs": [...]}

        Uses committed stage declarations, not attachment names or timestamps.
        Does not read scientific arrays or modify metadata.

        A declared pin must identify a committed stage of that acquisition.
        Payload availability is checked by retention/access operations.
        """
        if stages is None:
            stages, _ = self._getCommittedImageStages()

        byID = {stage["stageID"]: stage for stage in stages}
        kept = set()
        annotatedScans = set()

        for scan in self.scans:
            if "imageRetention" not in scan.metadata: continue

            if scan.uuid in annotatedScans:
                raise ValueError("Retention annotations contain an ambiguous scan UUID.")
            annotatedScans.add(scan.uuid)

            record = scan.metadata["imageRetention"]
            if (
                type(record) is not dict
                or set(record) != {"schemaVersion", "keepStageIDs"}
                or type(record["schemaVersion"]) is not int
                or record["schemaVersion"] != 1
            ):
                raise ValueError("Invalid image-retention metadata.")

            identifiers = record["keepStageIDs"]
            if (
                type(identifiers) is not list
                or any(not isinstance(value, str) or not value.strip() for value in identifiers)
                or len(set(identifiers)) != len(identifiers)
            ):
                raise ValueError("keepStageIDs must contain unique nonblank stage IDs.")

            for identifier in identifiers:
                stage = byID.get(identifier)
                if stage is None or stage["scanUUID"] != scan.uuid:
                    raise ValueError("A persistent retention annotation does not identify a committed stage of its scan.")
                kept.add(identifier)

        return kept

    def keepImageStage(self, stageID, *, keep=True):
        """Image stages: Protect or unprotect a committed image stage from future cleanup.

        keep=True:
            Require an available, valid replacement matrix and persist its pin.

        keep=False:
            Remove the pin. Does not immediately release the attachment.

        Writes only scan.metadata["imageRetention"]. Original sourceMetadata,
        current-stage selection, arrays, and action history are unchanged.

        Returns the sorted persistent keepStageIDs for the selected scan.
        Use saveSession() to preserve the annotation in a new checkpoint.

        Does not restore previously released payloads, delete files, or run
        processing. Must be called outside action execution on a safe session.

        Example:
            session.mri.keepImageStage(stageID)              # stageID from history(showProducts=True)
            session.mri.keepImageStage(stageID, keep=False)
        """
        from .pglExternalTools import getExecutionRecorder

        session = self._getSession()

        if getExecutionRecorder() is not None:
            raise RuntimeError("Change image retention outside action execution.")
        if session._failedActionIDs or self._failedActionIDs:
            raise ValueError("Cannot change retention on a working object with unresolved action failures.")
        if type(keep) is not bool:
            raise TypeError("keep must be Boolean.")
        if not isinstance(stageID, str) or not stageID.strip():
            raise ValueError("stageID must be a nonblank string.")

        stages, bindings = self._getCommittedImageStages()
        existingPins = self._getKeptImageStageIDs(stages)
        byID = {stage["stageID"]: stage for stage in stages}

        stage = byID.get(stageID)
        if stage is None:
            raise ValueError("stageID must identify a committed derived image stage.")

        matches = [scan for scan in self.scans if scan.uuid == stage["scanUUID"]]
        if len(matches) != 1:
            raise ValueError("The image stage's acquisition is absent or ambiguous.")
        scan = matches[0]

        # Validate the chain even when removing a pin. Retention must not conceal
        # malformed lineage or competing replacements.
        pglMRIData._resolveImageStage(scan.uuid, stages, stageID=stageID)

        if keep:
            matrix = self.dataMatrices.get(stage["matrixName"])
            if not isinstance(matrix, pglDataMatrix):
                raise ValueError("Cannot protect a released or unavailable image matrix.")
            if matrix.uuid != bindings[stageID]["matrixUUID"]:
                raise ValueError("Image attachment UUID differs from its committed stage.")
            if matrix._failedActionIDs:
                raise ValueError("The image matrix has unresolved action failures.")

            image = pglMRIData.validate(matrix)
            metadata = image.attrs["pglMRI"]
            if metadata["scanUUID"] != scan.uuid or metadata["sourceStageID"] != stageID:
                raise ValueError("Image matrix metadata differs from its committed stage.")

        selectedPins = {
            identifier for identifier in existingPins
            if byID[identifier]["scanUUID"] == scan.uuid
        }

        if keep:
            selectedPins.add(stageID)
        else:
            selectedPins.discard(stageID)

        identifiers = sorted(selectedPins)
        updated = scan.updateMetadata(
            "imageRetention",
            schemaVersion=1,
            keepStageIDs=identifiers,
        )
        if updated is None:
            raise RuntimeError("Image retention metadata was not updated.")

        return identifiers
    
    
    
################################################################
# MRI acquisition bundles
################################################################
class pglMRIBundle:
    """Portable acquisition payloads and ordered scan metadata.

    This contract stores scan UUIDs, names, provenance, annotations, and paired
    JSON sidecars.
    It does not persist collection action history or database/session state.

    Payloads are original source bytes, not edited working images.
    Database publication and lazy bundle restoration are separate steps.
    """

    contract = "pgl.mri.acquisition.v1"

    @staticmethod
    def _encodeSidecar(sidecar):
        import json

        return (
            json.dumps(
                pglMRIScan._copyMetadata(sidecar),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    @classmethod
    def _writeSidecar(cls, filesystem, root, relativePath, sidecar):
        import hashlib
        import posixpath

        content = cls._encodeSidecar(sidecar)
        path = posixpath.join(root, relativePath)
        with filesystem.open(path, "xb") as target:
            if target.write(content) != len(content):
                raise OSError("Incomplete MRI bundle sidecar write.")
        with filesystem.open(path, "rb") as source:
            if source.read(len(content) + 1) != content:
                raise ValueError("MRI bundle sidecar verification failed.")
        return {
            "sidecarPath": relativePath,
            "sidecar_sha256": hashlib.sha256(content).hexdigest(),
            "sidecar_size_bytes": len(content),
        }

    @classmethod
    def _readSidecar(cls, filesystem, root, record):
        import hashlib
        import json
        import posixpath

        if "sidecarPath" not in record:
            return {}

        expectedSize = record["sidecar_size_bytes"]
        path = posixpath.join(root, record["sidecarPath"])
        with filesystem.open(path, "rb") as source:
            content = source.read(expectedSize + 1)
        if len(content) != expectedSize:
            raise ValueError("MRI bundle sidecar size mismatch.")
        if hashlib.sha256(content).hexdigest() != record["sidecar_sha256"]:
            raise ValueError("MRI bundle sidecar checksum mismatch.")

        def uniqueKeys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate MRI sidecar key: {key!r}.")
                result[key] = value
            return result

        def rejectConstant(value):
            raise ValueError(f"Nonfinite MRI sidecar value is not permitted: {value}.")

        document = json.loads(
            content,
            object_pairs_hook=uniqueKeys,
            parse_constant=rejectConstant,
        )
        return pglMRIScan._copyMetadata(document)

    @classmethod
    def saveAcquisition(cls, mri, dataPath, *, filesystem=None):
        """Stream original scan files into a fresh acquisition bundle.

        Writes each JSON sidecar beside its NIfTI, then writes mri.json last
        after payload and metadata verification.
        No complete local staging copy or voxel-array loading is required.

        Original header snapshots are extracted from verified exported bytes.
        Existing sourceMetadata["nifti"] must agree with those bytes.

        Annotations are retained. The saved metadata["nifti"] is reset to an
        independent original-header snapshot because this is an acquisition
        export, not a save of current image/header edits.

        Working scans, metadata, readers, and sources are not modified.
        Concurrent mutation of scans, metadata, or sources is unsupported.

        Returns the destination path, or None for expected input refusals.
        Storage, serialization, and integrity failures propagate.
        Failed saves may leave partial output; no automatic deletion occurs.
        """
        import hashlib
        import json
        import os
        import posixpath

        from fsspec import AbstractFileSystem
        from fsspec.core import url_to_fs
        from fsspec.implementations.local import LocalFileSystem

        from .pglMessages import pglMessages

        if type(mri) is not pglMRI:
            pglMessages.warning("MRI export requires a pglMRI instance.", level=0)
            return None

        scans = list(mri.scans)
        if not scans:
            pglMessages.warning("MRI bundle was not saved: no scans are attached.", level=0)
            return None

        try:
            pathText = os.fspath(dataPath)
            if not isinstance(pathText, str) or not pathText.strip():
                raise ValueError("dataPath must be a nonempty path.")

            if any(character in pathText for character in ("\x00", "\n", "\r")):
                raise ValueError("dataPath must not contain NUL or newlines.")

            if filesystem is not None and not isinstance(filesystem, AbstractFileSystem):
                raise TypeError("filesystem must be an fsspec filesystem.")

        except (TypeError, ValueError) as error:
            pglMessages.warning(f"MRI bundle was not saved: {error}", level=0)
            return None

        # Resolve outside argument handling: authentication and storage errors
        # must not be disguised as ordinary input refusals.
        if filesystem is None:
            filesystem, destination = url_to_fs(pathText)
        else:
            destination = filesystem._strip_protocol(pathText)

        if filesystem.exists(destination):
            pglMessages.warning(
                "MRI bundle was not saved: the destination already exists. "
                "Nothing was overwritten.",
                level=0,
            )
            return None

        prepared = []

        # Validate all records before creating output. No header or voxel
        # access occurs here. Copies prevent later edits from changing records.
        for index, scan in enumerate(scans):
            if scan._backing is not None:
                if not isinstance(scan._backing, pglMRIFileBacking):
                    raise TypeError("Unsupported MRI source backing.")

                sourcePath = scan._backing.path
            else:
                sourcePath = scan.localPath

            if not sourcePath:
                pglMessages.warning(
                    f"MRI bundle was not saved: scan {index} has no source.",
                    level=0,
                )
                return None

            if not sourcePath.lower().endswith((".nii", ".nii.gz")):
                pglMessages.warning(
                    f"MRI bundle was not saved: scan {index} is not a .nii or .nii.gz source.",
                    level=0,
                )
                return None

            # Avoid creating a bundle beneath a source file's path.
            # Ordinary existing destinations were already rejected above.
            suffix = ".nii.gz" if sourcePath.lower().endswith(".nii.gz") else ".nii"
            sidecar = scan._copyMetadata(scan.sidecar)
            if scan.localPath:
                sidecarFromFile = scan._readSidecar(scan.localPath)
                sidecarFromFile.update(sidecar)
                sidecar = sidecarFromFile
            prepared.append({
                "scan": scan,
                "uuid": scan.uuid,
                "name": scan.name,
                "sourceMetadata": scan._copyMetadata(scan.sourceMetadata),
                "metadata": scan._copyMetadata(scan.metadata),
                "sidecar": sidecar,
                "originalSidecar": scan._copyMetadata(scan.sidecar),
                "path": f"scans/{index:06d}/source{suffix}",
            })

        # Validate metadata encoding before starting payload writes.
        # Compact encoding: mri.json is machine-read, and indentation
        # roughly doubled its size (and its transfer time on every load).
        def encode(document):
            return json.dumps(
                document,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")

        for item in prepared:
            encode({
                key: value for key, value in item.items()
                if key not in {"scan", "originalSidecar"}
            })

        # For local storage, reject a dangling destination symlink too.
        if isinstance(filesystem, LocalFileSystem):
            if os.path.lexists(filesystem._strip_protocol(destination)):
                pglMessages.warning("MRI bundle destination already exists.", level=0)
                return None

        filesystem.makedirs(destination, exist_ok=False)
        records = []

        for index, item in enumerate(prepared):
            scan = item["scan"]
            relativePath = item["path"]
            target = posixpath.join(destination, relativePath)

            pglMessages.message(f"Exporting MRI scan {index + 1}/{len(scans)}: {item['name']}")
            identity = scan.exportSource(target, filesystem=filesystem)

            if identity is None:
                raise RuntimeError("MRI payload export was refused; the bundle is incomplete.")

            # Re-read the destination header through the tested source parser.
            # This snapshot describes the exported bytes, not a separate read
            # from a potentially changing original source.
            exportedBacking = pglMRIFileBacking(
                filesystem,
                target,
                expectedIdentity=identity,
            )
            originalHeader = pglMRINiftiMetadata.readBacking(exportedBacking)

            sourceMetadata = scan._copyMetadata(item["sourceMetadata"])
            metadata = scan._copyMetadata(item["metadata"])

            if "nifti" in sourceMetadata and not pglMRINiftiMetadata._originalSnapshotsMatch(sourceMetadata["nifti"], originalHeader):
                raise ValueError(
                    f"Scan {index}: exported header differs from preserved "
                    "original provenance."
                )

            sourceMetadata["nifti"] = scan._copyMetadata(originalHeader)

            # This archive contains original acquisition bytes. Do not pair
            # them with current-header edits that were not actually exported.
            metadata["nifti"] = scan._copyMetadata(originalHeader)
            sidecar = pglMRIScan._fillSidecarFromNifti(
                item["sidecar"],
                originalHeader,
            )
            sidecarIdentity = cls._writeSidecar(
                filesystem,
                destination,
                f"scans/{index:06d}/source.json",
                sidecar,
            )

            records.append({
                "index": index,
                "uuid": item["uuid"],
                "name": item["name"],
                "path": relativePath,
                **identity,
                **sidecarIdentity,
                "sourceMetadata": sourceMetadata,
                "metadata": metadata,
            })

        # Detect collection replacement/reordering and metadata edits before
        # publishing the descriptor. In-place image edits are irrelevant here:
        # this operation intentionally exports the original source bytes.
        if len(mri.scans) != len(scans) or any(
            current is not original for current, original in zip(mri.scans, scans)
        ):
            raise ValueError("MRI scan collection changed during export.")

        for item in prepared:
            scan = item["scan"]
            if (
                scan.uuid != item["uuid"]
                or scan.name != item["name"]
                or scan.sourceMetadata != item["sourceMetadata"]
                or scan.metadata != item["metadata"]
                or scan.sidecar != item["originalSidecar"]
            ):
                raise ValueError("MRI scan metadata changed during export.")

        descriptor = {
            "contract": cls.contract,
            "scans": records,
        }
        cls.validateDescriptor(descriptor)
        content = encode(descriptor)
        descriptorPath = posixpath.join(destination, "mri.json")

        # The descriptor is the completion record. Never write it before all
        # scan exports and metadata checks succeed.
        with filesystem.open(descriptorPath, "xb") as target:
            if target.write(content) != len(content):
                raise OSError("Incomplete MRI descriptor write.")

        with filesystem.open(descriptorPath, "rb") as source:
            stored = source.read(len(content) + 1)

        if len(stored) != len(content) or hashlib.sha256(stored).digest() != hashlib.sha256(content).digest():
            raise ValueError("MRI descriptor verification failed.")

        pglMessages.message(f"Saved acquisition bundle containing {len(records)} MRI scans.")
        return destination
    
    @classmethod
    def validateDescriptor(cls, descriptor):
        """Validate acquisition metadata without reading any payload files.

        Requires ordered scans, deterministic safe paths, valid identities,
        and independent JSON-compatible metadata.

        Repeated scan UUIDs are permitted: the same scan may appear more than
        once in an ordered collection. Payload paths remain unique.

        Structural validation does not establish that header metadata agrees
        with actual NIfTI bytes. First data access checks that correspondence.
        """
        import re
        from uuid import UUID

        if not isinstance(descriptor, dict) or set(descriptor) != {"contract", "scans"}:
            raise ValueError("Invalid MRI bundle descriptor fields.")

        if descriptor["contract"] != cls.contract:
            raise ValueError("Unsupported MRI acquisition bundle contract.")

        records = descriptor["scans"]
        if not isinstance(records, list) or not records:
            raise ValueError("MRI acquisition bundle must contain scans.")

        expectedFields = {
            "index", "uuid", "name", "path", "sha256", "size_bytes",
            "sourceMetadata", "metadata",
        }
        sidecarFields = {
            "sidecarPath", "sidecar_sha256", "sidecar_size_bytes",
        }

        for index, record in enumerate(records):
            if not isinstance(record, dict) or set(record) not in (
                expectedFields,
                expectedFields | sidecarFields,
            ):
                raise ValueError(f"MRI scan {index}: invalid record fields.")

            if type(record["index"]) is not int or record["index"] != index:
                raise ValueError("MRI scan indices must be consecutive and ordered.")

            identifier = record["uuid"]
            if not isinstance(identifier, str):
                raise ValueError(f"MRI scan {index}: uuid must be a string.")

            try:
                canonicalUUID = str(UUID(identifier))
            except ValueError:
                raise ValueError(f"MRI scan {index}: invalid UUID.") from None

            if identifier != canonicalUUID:
                raise ValueError(f"MRI scan {index}: UUID must use canonical formatting.")

            if not isinstance(record["name"], str) or not record["name"].strip():
                raise ValueError(f"MRI scan {index}: name must be nonblank.")

            # Exact paths exclude traversal, absolute paths, aliases, and
            # undeclared filenames while retaining compression semantics.
            allowedPaths = {
                f"scans/{index:06d}/source.nii",
                f"scans/{index:06d}/source.nii.gz",
            }
            if not isinstance(record["path"], str) or record["path"] not in allowedPaths:
                raise ValueError(f"MRI scan {index}: invalid payload path.")

            digest = record["sha256"]
            size = record["size_bytes"]

            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"MRI scan {index}: invalid SHA-256.")

            if type(size) is not int or not 0 <= size <= 9223372036854775807:
                raise ValueError(f"MRI scan {index}: invalid byte count.")

            if sidecarFields.issubset(record):
                if record["sidecarPath"] != f"scans/{index:06d}/source.json":
                    raise ValueError(f"MRI scan {index}: invalid sidecar path.")
                if (
                    not isinstance(record["sidecar_sha256"], str)
                    or re.fullmatch(r"[0-9a-f]{64}", record["sidecar_sha256"]) is None
                ):
                    raise ValueError(f"MRI scan {index}: invalid sidecar SHA-256.")
                sidecarSize = record["sidecar_size_bytes"]
                if type(sidecarSize) is not int or not 0 <= sidecarSize <= 64 * 1024 * 1024:
                    raise ValueError(f"MRI scan {index}: invalid sidecar byte count.")

            sourceMetadata = pglMRIScan._copyMetadata(record["sourceMetadata"])
            metadata = pglMRIScan._copyMetadata(record["metadata"])
            original = sourceMetadata.get("nifti")

            expectedHeaderFields = {
                "version", "niftiVersion", "byteOrder", "fields",
                "transforms", "extensions", "raw",
            }
            if not isinstance(original, dict) or set(original) != expectedHeaderFields:
                raise ValueError(f"MRI scan {index}: missing or invalid original NIfTI snapshot.")

            if type(original["version"]) is not int or original["version"] != 1:
                raise ValueError("Unsupported NIfTI snapshot version.")

            if type(original["niftiVersion"]) is not int or original["niftiVersion"] not in (1, 2):
                raise ValueError("Unsupported NIfTI version.")

            if original["byteOrder"] not in ("little", "big"):
                raise ValueError("Invalid NIfTI byte order.")

            for field in ("fields", "transforms", "raw"):
                if not isinstance(original[field], dict):
                    raise ValueError(f"NIfTI snapshot {field} must be a dictionary.")

            if not isinstance(original["extensions"], list):
                raise ValueError("NIfTI extensions must be a list.")

            # Validate all decoded header fields/extensions by replaying the
            # existing header parser against its exact preserved raw bytes.
            import base64
            import binascii
            from pathlib import Path
            from tempfile import TemporaryDirectory

            raw = original["raw"]
            if set(raw) != {"encoding", "header", "extensionFlag", "extensionArea"} or raw["encoding"] != "base64":
                raise ValueError("Invalid original NIfTI raw-header encoding.")

            try:
                parts = []
                for field in ("header", "extensionFlag", "extensionArea"):
                    if not isinstance(raw[field], str):
                        raise ValueError("Raw header components must be base64 strings.")
                    parts.append(base64.b64decode(raw[field], validate=True))
            except (ValueError, binascii.Error):
                raise ValueError("Invalid original NIfTI base64 content.") from None

            headerSize = 348 if original["niftiVersion"] == 1 else 540
            if len(parts[0]) != headerSize or len(parts[1]) != 4:
                raise ValueError("Invalid original NIfTI header/extension-flag size.")

            headerBytes = b"".join(parts)
            if len(headerBytes) > 16 * 1024 * 1024:
                raise ValueError("NIfTI header snapshot exceeds the supported size limit.")

            # Only descriptor metadata is written here, never voxel payloads.
            with TemporaryDirectory(prefix="pgl-mri-validate-header-") as temporary:
                path = Path(temporary) / "header.nii"
                path.write_bytes(headerBytes)
                reconstructed = pglMRINiftiMetadata.read(path)

            if not pglMRINiftiMetadata._originalSnapshotsMatch(original, reconstructed):
                raise ValueError(f"MRI scan {index}: NIfTI snapshot fields disagree with its preserved raw header.")

            # Acquisition files contain original bytes, so their initial current
            # header snapshot must not claim unapplied working-image edits.
            if metadata.get("nifti") != original:
                raise ValueError("Acquisition current-header metadata differs from its original header.")

        return descriptor

    @classmethod
    def loadAcquisition(cls, dataPath, *, filesystem=None, cacheDirectory, maxDescriptorBytes=64 * 1024 * 1024):
        """Restore ordered scan metadata, JSON sidecars, and deferred backings.

        Reads mri.json and verifies paired JSON sidecars. Header-snapshot
        validation uses descriptor metadata; no NIfTI payload is opened or stat'ed.

        Requires a caller-owned local cache for eventual scan.data access.
        Does not create that cache during restoration.

        File hashes are enforced during materialization. Existing valid cached
        payloads may be reused without reopening their original source.

        This standalone descriptor is trusted input: hashes establish payload
        correspondence, not authenticity. Database integration will verify the
        descriptor against the checkpoint's registered identity.

        Returns pglMRI, or None for expected argument refusals.
        Storage, decoding, and integrity failures propagate.
        """
        import json
        import os
        import posixpath

        from fsspec import AbstractFileSystem
        from fsspec.core import url_to_fs

        from .pglMessages import pglMessages

        try:
            pathText = os.fspath(dataPath)
            cacheText = os.fspath(cacheDirectory)

            if not isinstance(pathText, str) or not pathText.strip():
                raise ValueError("dataPath must be a nonempty path.")

            if any(character in pathText for character in ("\x00", "\n", "\r")):
                raise ValueError("dataPath must not contain NUL or newlines.")

            if (
                not isinstance(cacheText, str)
                or not cacheText.strip()
                or "://" in cacheText
                or "::" in cacheText
                or any(character in cacheText for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("cacheDirectory must be an ordinary local path.")

            if filesystem is not None and not isinstance(filesystem, AbstractFileSystem):
                raise TypeError("filesystem must be an fsspec filesystem.")

            if type(maxDescriptorBytes) is not int or maxDescriptorBytes <= 0:
                raise ValueError("maxDescriptorBytes must be a positive integer.")

        except (TypeError, ValueError) as error:
            pglMessages.warning(f"MRI bundle was not loaded: {error}", level=0)
            return None

        if filesystem is None:
            filesystem, root = url_to_fs(pathText)
        else:
            root = filesystem._strip_protocol(pathText)

        def uniqueKeys(pairs):
            """Reject duplicate JSON keys rather than silently losing fields."""
            result = {}
            for key, value in pairs:
                if key in result: raise ValueError(f"Duplicate MRI descriptor key: {key!r}")
                result[key] = value
            return result

        with filesystem.open(posixpath.join(root, "mri.json"), "rb") as source:
            content = source.read(maxDescriptorBytes + 1)

        if len(content) > maxDescriptorBytes:
            raise ValueError("MRI descriptor exceeds the configured size limit.")

        descriptor = json.loads(content, object_pairs_hook=uniqueKeys)
        cls.validateDescriptor(descriptor)
        return cls._restoreScans(filesystem, root, descriptor, cacheText)

    ################################################################
    # Restore scans from an already validated bundle descriptor
    ################################################################
    @classmethod
    def _restoreScans(cls, filesystem, root, descriptor, cacheDirectory):
        """Build scan wrappers with deferred NIfTI backing."""
        import os
        import posixpath

        cacheText = os.fspath(cacheDirectory)
        if (
            not isinstance(cacheText, str) or not cacheText.strip()
            or "://" in cacheText or "::" in cacheText
            or any(character in cacheText for character in ("\x00", "\n", "\r"))
        ):
            raise ValueError("cacheDirectory must be an ordinary local path.")

        scans = []

        for record in descriptor["scans"]:
            sidecar = cls._readSidecar(filesystem, root, record)
            scan = pglMRIScan(
                uuid=record["uuid"],
                name=record["name"],
                sourceMetadata=pglMRIScan._copyMetadata(record["sourceMetadata"]),
                metadata=pglMRIScan._copyMetadata(record["metadata"]),
                sidecar=sidecar,
            )

            # Construction is read-free. The filesystem is retained, not closed;
            # its owner must keep it available for future payload access.
            backing = pglMRIFileBacking(
                filesystem,
                posixpath.join(root, record["path"]),
                expectedIdentity={key: record[key] for key in ("sha256", "size_bytes")},
            )
            if scan.attachBacking(backing, cacheDirectory=cacheText) is None:
                raise RuntimeError("Could not attach a validated MRI bundle backing.")

            scans.append(scan)

        mri = pglMRI()
        mri.scans = scans
        mri.mlrDirectory = descriptor.get("mlrDirectory")
        mri.alignmentScan = descriptor.get("alignmentScan")
        # checkpoints saved before the field was renamed (December 29, 2026) call it canonicalAnatomy
        mri.canonicalSession = deepcopy(descriptor.get("canonicalSession", descriptor.get("canonicalAnatomy")))
        mri.anatomyAlignment = deepcopy(descriptor.get("anatomyAlignment"))
        mri.roiRecords = deepcopy(descriptor.get("rois") or {})
        return mri

    ################################################################
    # The session-level MRI fields saved beside the scans
    ################################################################
    @staticmethod
    def _annotations(mri, scanUUIDs):
        """The session-level fields of a derived MRI descriptor: mlrDirectory, alignmentScan (only while that scan is in the
        session), canonicalSession, anatomyAlignment and rois (roiRecords). Both the bundle save (saveDerived) and the database checkpoint save
        (pglDatabase._stageDerivedMRICheckpoint) write these, so a new field is added here once."""
        annotations = {}
        if mri.mlrDirectory is not None: annotations["mlrDirectory"] = mri.mlrDirectory
        if mri.alignmentScan is not None and mri.alignmentScan in scanUUIDs: annotations["alignmentScan"] = mri.alignmentScan
        if mri.canonicalSession is not None: annotations["canonicalSession"] = deepcopy(mri.canonicalSession)
        if mri.anatomyAlignment is not None: annotations["anatomyAlignment"] = deepcopy(mri.anatomyAlignment)
        if mri.roiRecords: annotations["rois"] = deepcopy(mri.roiRecords)
        return annotations

    ################################################################
    # Save acquisition sources with current derived-session annotations
    ################################################################
    @classmethod
    def saveDerived(cls, mri, dataPath, *, filesystem=None):
        """Export MRI acquisitions and current annotations to a fresh bundle.

        Original NIfTI source bytes remain acquisition payloads.
        Current scan metadata is preserved independently of those bytes.

        Does NOT serialize scan._data or claim that working-image/header edits
        have been applied to acquisition files. Processed images belong in
        explicit image products and session.derivedFiles.

        Writes each JSON sidecar beside its NIfTI, then writes mri.json last
        after source export and metadata validation.
        Does not publish database records or modify the MRI collection.

        Returns the destination path.
        Failures propagate and may leave an incomplete destination.
        """
        import json
        import os
        import posixpath
        from copy import deepcopy
        from pathlib import Path

        from fsspec import AbstractFileSystem
        from fsspec.core import url_to_fs
        from fsspec.implementations.local import LocalFileSystem

        from .pglMessages import pglMessages

        if type(mri) is not pglMRI:
            raise TypeError("Derived MRI export requires a pglMRI instance.")

        scans = list(mri.scans)
        if not scans: raise ValueError("Derived MRI export requires at least one scan.")
        annotations = cls._annotations(mri, {scan.uuid for scan in scans})

        pathText = os.fspath(dataPath)
        if not isinstance(pathText, str) or not pathText.strip():
            raise ValueError("dataPath must be a nonempty path.")
        if any(character in pathText for character in ("\x00", "\n", "\r")):
            raise ValueError("dataPath must not contain NUL or newlines.")
        if filesystem is not None and not isinstance(filesystem, AbstractFileSystem):
            raise TypeError("filesystem must be an fsspec filesystem.")

        if filesystem is None:
            if "://" not in pathText and "::" not in pathText:
                pathText = str(Path(pathText).expanduser().absolute())
            filesystem, destination = url_to_fs(pathText)
        else:
            destination = filesystem._strip_protocol(pathText)
            if isinstance(filesystem, LocalFileSystem):
                destination = str(Path(destination).expanduser().absolute())

        if filesystem.exists(destination):
            raise FileExistsError(f"MRI bundle destination already exists: {destination}")
        if isinstance(filesystem, LocalFileSystem) and os.path.lexists(destination):
            raise FileExistsError(f"MRI bundle destination already exists: {destination}")

        # Compact encoding: mri.json is machine-read, and indentation
        # roughly doubled its size (and its transfer time on every load).
        def encode(document):
            return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

        prepared = []

        ################################################################
        # Snapshot metadata and source bindings before writing
        ################################################################
        for index, scan in enumerate(scans):
            backing = scan._backing
            if backing is not None:
                if not isinstance(backing, pglMRIFileBacking):
                    raise TypeError(f"Scan {index}: unsupported MRI backing.")
                sourcePath = backing.path
            else:
                sourcePath = scan.localPath

            if not sourcePath or not sourcePath.lower().endswith((".nii", ".nii.gz")):
                raise ValueError(f"Scan {index}: an original .nii or .nii.gz source is required.")

            # Resolve lazy UUID defaults before taking the metadata snapshot.
            identifier = scan.uuid
            suffix = ".nii.gz" if sourcePath.lower().endswith(".nii.gz") else ".nii"

            item = {
                "scan": scan,
                "backing": backing,
                "backingFilesystem": None if backing is None else backing.fs,
                "sourcePath": sourcePath,
                "expectedIdentity": None if backing is None else backing.expectedIdentity,
                "localPath": scan.localPath,
                "uuid": identifier,
                "name": scan.name,
                "sourceMetadata": scan._copyMetadata(scan.sourceMetadata),
                "metadata": scan._copyMetadata(scan.metadata),
                "sidecar": scan._copyMetadata(scan.sidecar),
                "originalSidecar": scan._copyMetadata(scan.sidecar),
                "path": f"scans/{index:06d}/source{suffix}",
            }
            if scan.localPath:
                sidecarFromFile = scan._readSidecar(scan.localPath)
                sidecarFromFile.update(item["sidecar"])
                item["sidecar"] = sidecarFromFile

            # Validate identifiers before exporting potentially large sources.
            from uuid import UUID

            try:
                canonical = str(UUID(identifier))
            except (ValueError, TypeError, AttributeError):
                raise ValueError(f"Scan {index}: invalid UUID.") from None

            if canonical != identifier:
                raise ValueError(f"Scan {index}: UUID must use canonical formatting.")
            if not isinstance(scan.name, str) or not scan.name.strip():
                raise ValueError(f"Scan {index}: name must be nonblank.")

            if "nifti" in item["metadata"] and type(item["metadata"]["nifti"]) is not dict:
                raise ValueError(f"Scan {index}: metadata['nifti'] must be a dictionary.")

            encode({
                "uuid": identifier,
                "name": item["name"],
                "sourceMetadata": item["sourceMetadata"],
                "metadata": item["metadata"],
                "sidecar": item["sidecar"],
            })
            prepared.append(item)

        def requireUnchanged():
            """Detect collection, metadata, and source-binding replacement."""
            if cls._annotations(mri, {scan.uuid for scan in scans}) != annotations:
                raise ValueError("The session's MRI fields (mrTools folder, alignment scan, canonical session, anatomy alignment or ROIs) changed during MRI export.")
            current = list(mri.scans)
            if len(current) != len(scans) or any(left is not right for left, right in zip(current, scans)):
                raise ValueError("MRI collection changed during export.")

            for item in prepared:
                scan = item["scan"]
                if (
                    scan.uuid != item["uuid"]
                    or scan.name != item["name"]
                    or scan.sourceMetadata != item["sourceMetadata"]
                    or scan.metadata != item["metadata"]
                    or scan.sidecar != item["originalSidecar"]
                    or scan._backing is not item["backing"]
                    or scan.localPath != item["localPath"]
                ):
                    raise ValueError("MRI metadata or source binding changed during export.")

                backing = item["backing"]
                if backing is not None and (
                    backing.fs is not item["backingFilesystem"]
                    or backing.path != item["sourcePath"]
                    or backing.expectedIdentity != item["expectedIdentity"]
                ):
                    raise ValueError("MRI filesystem backing changed during export.")

        ################################################################
        # Export original bytes, never the cached working image
        ################################################################
        filesystem.makedirs(destination, exist_ok=False)
        records = []

        pglMessages.message(
            "Saving MRI acquisition sources and current annotations. "
            "Processed images are saved separately through derived-file products; "
            "cached scan.data images are not serialized here."
        )

        for index, item in enumerate(prepared):
            requireUnchanged()
            scan = item["scan"]
            target = posixpath.join(destination, item["path"])

            pglMessages.message(f"Exporting MRI acquisition {index + 1}/{len(prepared)}: {item['name']}")
            identity = scan.exportSource(target, filesystem=filesystem)
            if identity is None:
                raise RuntimeError(f"Scan {index}: original-source export was refused.")

            # Snapshot the actual exported source, not an edited working image.
            exportedBacking = pglMRIFileBacking(filesystem, target, expectedIdentity=identity)
            originalHeader = pglMRINiftiMetadata.readBacking(exportedBacking)
            sourceMetadata = deepcopy(item["sourceMetadata"])

            if "nifti" in sourceMetadata and not pglMRINiftiMetadata._originalSnapshotsMatch(sourceMetadata["nifti"], originalHeader):
                raise ValueError(f"Scan {index}: exported header conflicts with original provenance.")

            sourceMetadata["nifti"] = scan._copyMetadata(originalHeader)
            sidecar = pglMRIScan._fillSidecarFromNifti(
                item["sidecar"],
                originalHeader,
            )
            sidecarIdentity = cls._writeSidecar(
                filesystem,
                destination,
                f"scans/{index:06d}/source.json",
                sidecar,
            )

            records.append({
                "index": index,
                "uuid": item["uuid"],
                "name": item["name"],
                "path": item["path"],
                **identity,
                **sidecarIdentity,
                "sourceMetadata": sourceMetadata,
                # Unlike acquisition export, do not reset current annotations.
                "metadata": deepcopy(item["metadata"]),
            })

        descriptor = {
            "contract": "pgl.mri.derived.v1",
            "scans": records,
        }
        descriptor.update(annotations)
        cls.validateDerivedDescriptor(descriptor)
        requireUnchanged()

        ################################################################
        # Publish the completion descriptor only after validation
        ################################################################
        content = encode(descriptor)
        descriptorPath = posixpath.join(destination, "mri.json")

        with filesystem.open(descriptorPath, "xb") as target:
            if target.write(content) != len(content):
                raise OSError("Incomplete derived MRI descriptor write.")

        with filesystem.open(descriptorPath, "rb") as source:
            if source.read(len(content) + 1) != content:
                raise ValueError("Derived MRI descriptor verification failed.")

        pglMessages.message(f"Exported {len(records)} MRI acquisitions with current annotations. No database checkpoint was published by this helper.")
        return destination

    ################################################################
    # Validate a derived MRI descriptor independently of payload access
    ################################################################
    @classmethod
    def validateDerivedDescriptor(cls, descriptor):
        """Validate acquisition references and independent current metadata.

        Payloads are original acquisition bytes, not working-image exports.
        Original header snapshots retain the acquisition validator's checks.

        Current metadata may differ from the original snapshot. That difference
        is an annotation/state record, not evidence of a modified source file.

        Does not read NIfTI payloads or mutate the supplied descriptor.
        """
        from copy import deepcopy
        from pathlib import PurePosixPath, PureWindowsPath

        if type(descriptor) is not dict or not {"contract", "scans"} <= set(descriptor) <= {"contract", "scans", "mlrDirectory", "alignmentScan", "canonicalSession", "canonicalAnatomy", "anatomyAlignment", "rois"}:
            raise ValueError("Invalid derived MRI descriptor fields.")
        # canonicalAnatomy: the field's name in checkpoints saved before December 29, 2026
        for key in ("canonicalSession", "canonicalAnatomy"):
            if key in descriptor: pglMRI._checkCanonicalSession(descriptor[key])
        if "anatomyAlignment" in descriptor: pglMRI._checkAnatomyAlignment(descriptor["anatomyAlignment"])
        if "rois" in descriptor: pglMRI._checkROIRecords(descriptor["rois"])
        if "alignmentScan" in descriptor and (
            type(descriptor["alignmentScan"]) is not str or type(descriptor["scans"]) is not list
            or not any(type(record) is dict and record.get("uuid") == descriptor["alignmentScan"] for record in descriptor["scans"])
        ):
            raise ValueError("The saved alignment scan must be the UUID of one of the scans.")
        if "mlrDirectory" in descriptor:
            directory = descriptor["mlrDirectory"]
            if (
                not isinstance(directory, str) or any(char in directory for char in ("\x00", "\n", "\r"))
                or not (PurePosixPath(directory).is_absolute() or PureWindowsPath(directory).is_absolute())
            ):
                raise ValueError("The saved mrTools session folder must be an absolute local path.")
        if descriptor["contract"] != "pgl.mri.derived.v1":
            raise ValueError("Unsupported derived MRI descriptor contract.")
        if type(descriptor["scans"]) is not list or not descriptor["scans"]:
            raise ValueError("Derived MRI descriptor requires a nonempty scan list.")

        # Reuse the acquisition validator for UUIDs, paths, payload identities,
        # and exact original-header reconstruction. Only its temporary view
        # receives an original current-header snapshot.
        validationView = {
            "contract": cls.contract,
            "scans": [],
        }

        for index, record in enumerate(descriptor["scans"]):
            if type(record) is not dict:
                raise ValueError(f"Scan {index}: invalid derived MRI record.")

            currentMetadata = pglMRIScan._copyMetadata(record.get("metadata"))
            sourceMetadata = pglMRIScan._copyMetadata(record.get("sourceMetadata"))

            if "nifti" in currentMetadata and type(currentMetadata["nifti"]) is not dict:
                raise ValueError(f"Scan {index}: current NIfTI metadata must be a dictionary.")

            original = sourceMetadata.get("nifti")
            if type(original) is not dict:
                raise ValueError(f"Scan {index}: original NIfTI snapshot is required.")

            acquisitionView = deepcopy(record)
            acquisitionView["metadata"] = {"nifti": deepcopy(original)}
            validationView["scans"].append(acquisitionView)

        cls.validateDescriptor(validationView)
        return descriptor

    ################################################################
    # Restore derived MRI annotations and deferred acquisition sources
    ################################################################
    @classmethod
    def loadDerived(cls, dataPath, *, filesystem=None, cacheDirectory,
                    maxDescriptorBytes=64 * 1024 * 1024):
        """Restore a derived MRI bundle without opening NIfTI payloads.

        Reads mri.json and verifies paired JSON sidecars and original headers.
        Installs verified-identity filesystem backings for acquisition sources.

        Preserves current metadata independently of original provenance.
        Does not reconstruct cached working images or processed-image products;
        the enclosing session loader restores products and derived attachments.

        Returns a pglMRI collection. Failures propagate.
        The supplied filesystem remains caller-owned.
        """
        import json
        import os
        import posixpath
        from pathlib import Path

        from fsspec import AbstractFileSystem
        from fsspec.core import url_to_fs
        from fsspec.implementations.local import LocalFileSystem

        if type(maxDescriptorBytes) is not int or maxDescriptorBytes <= 0:
            raise ValueError("maxDescriptorBytes must be a positive integer.")

        pathText = os.fspath(dataPath)
        cacheText = os.fspath(cacheDirectory)

        if not isinstance(pathText, str) or not pathText.strip():
            raise ValueError("dataPath must be a nonempty path.")
        if any(character in pathText for character in ("\x00", "\n", "\r")):
            raise ValueError("dataPath must not contain NUL or newlines.")
        if (
            not isinstance(cacheText, str) or not cacheText.strip()
            or "://" in cacheText or "::" in cacheText
            or any(character in cacheText for character in ("\x00", "\n", "\r"))
        ):
            raise ValueError("cacheDirectory must be an ordinary local path.")
        if filesystem is not None and not isinstance(filesystem, AbstractFileSystem):
            raise TypeError("filesystem must be an fsspec filesystem.")

        if filesystem is None:
            if "://" not in pathText and "::" not in pathText:
                pathText = str(Path(pathText).expanduser().absolute())
            filesystem, root = url_to_fs(pathText)
        else:
            root = filesystem._strip_protocol(pathText)
            if isinstance(filesystem, LocalFileSystem):
                root = str(Path(root).expanduser().absolute())

        def uniqueKeys(pairs):
            result = {}
            for key, value in pairs:
                if key in result: raise ValueError(f"Duplicate MRI descriptor key: {key!r}")
                result[key] = value
            return result

        def rejectConstant(value):
            raise ValueError(f"Nonfinite JSON constant is not permitted: {value}")

        with filesystem.open(posixpath.join(root, "mri.json"), "rb") as source:
            content = source.read(maxDescriptorBytes + 1)
        if len(content) > maxDescriptorBytes:
            raise ValueError("MRI descriptor exceeds the configured size limit.")

        descriptor = json.loads(
            content,
            object_pairs_hook=uniqueKeys,
            parse_constant=rejectConstant,
        )
        cls.validateDerivedDescriptor(descriptor)
        return cls._restoreScans(filesystem, root, descriptor, cacheText)
    
################################################################
# Coordinate-frame and linear-transform metadata
################################################################
class pglMRITransforms:
    """Construct and manipulate explicit linear coordinate mappings.

    Records contain JSON-compatible metadata, not image arrays or readers.

    All matrices use homogeneous column vectors:
        destination = matrix @ source

    Physical geometry is represented internally as RAS millimeters:
        positive X = Right, positive Y = Anterior, positive Z = Superior.

    This module does not decide which NIfTI header is authoritative. Callers
    must explicitly supply the acquisition geometry selected and validated by
    the action/tool adapter.

    These are internal scientific helpers. Invalid definitions raise to the
    owning action runner, which warns and stops execution.

    No file writes, source modification, resampling, or external-tool calls
    occur here.
    """

    ################################################################
    # Validate a homogeneous matrix
    ################################################################
    @staticmethod
    def _matrix(value, label):
        """Return a finite, invertible 4x4 matrix without caller aliases."""
        try:
            matrix = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"{label} must contain numerical values.") from None

        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"{label} must be a finite 4x4 matrix.")
        if not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-10):
            raise ValueError(f"{label} must have homogeneous last row [0, 0, 0, 1].")

        try:
            np.linalg.inv(matrix[:3, :3])
        except np.linalg.LinAlgError:
            raise ValueError(f"{label} must be invertible.") from None

        return matrix.copy()

    @staticmethod
    def _text(value, label):
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError(f"{label} must be a nonblank string without NUL.")
        return value

    ################################################################
    # Construct a coordinate-frame record
    ################################################################
    @classmethod
    def makeFrame(cls, *, geometryID, physicalSpaceID, spatialShape, voxelToPhysicalMM, representation, voxelToFrame=None, frameID=None):
        """Describe coordinates associated with an explicitly identified grid.

        geometryID:
            Stable identity of this exact image geometry/source stage.
            Do not generate a different identity each time it is inspected.

        physicalSpaceID:
            Identity of the physical reference used by voxelToPhysicalMM.
            A label such as RAS or scanner is not a reference-space identity.
            Do not assume different acquisitions share a reference merely
            because their headers contain the same transform code.

        spatialShape:
            Three spatial dimensions in voxel-index order.

        voxelToPhysicalMM:
            Full voxel-center-index to physical-coordinate matrix, including
            origin, orientation, and spacing. Coordinates must be RAS mm.

        representation:
            voxelIndices:
                Zero-based voxel-center indices; voxelToFrame is identity.

            scannerRAS:
                RAS physical coordinates in mm.

            scannerLPS:
                LPS physical coordinates in mm.

            toolNominal:
                Tool-defined nominal dataset coordinates in mm.
                Requires an explicit voxelToFrame supplied by its adapter.
                The original acquisition angle remains separately recorded in
                voxelToPhysicalMM.

        A representation label does not prove that a tool used those coordinates.
        Tool adapters must establish that correspondence through testing.
        """
        cls._text(geometryID, "geometryID")
        cls._text(physicalSpaceID, "physicalSpaceID")
        if frameID is not None: cls._text(frameID, "frameID")

        if (
            not isinstance(spatialShape, (list, tuple))
            or len(spatialShape) != 3
            or any(type(size) is not int or size <= 0 for size in spatialShape)
        ):
            raise ValueError("spatialShape must contain three positive integers.")

        physical = cls._matrix(voxelToPhysicalMM, "voxelToPhysicalMM")
        rasToLPS = np.diag([-1.0, -1.0, 1.0, 1.0])

        if representation == "voxelIndices":
            expected = np.eye(4)
            units = "voxel"
        elif representation == "scannerRAS":
            expected = physical
            units = "mm"
        elif representation == "scannerLPS":
            expected = rasToLPS @ physical
            units = "mm"
        elif representation == "toolNominal":
            if voxelToFrame is None:
                raise ValueError("toolNominal requires an explicit voxelToFrame matrix.")
            expected = None
            units = "mm"
        else:
            raise ValueError("Unsupported coordinate representation.")

        mapping = expected if voxelToFrame is None else cls._matrix(voxelToFrame, "voxelToFrame")

        if expected is not None and not np.allclose(mapping, expected, rtol=0, atol=1e-8):
            raise ValueError("voxelToFrame disagrees with the declared coordinate representation.")

        return {
            "schemaVersion": 1,
            "frameID": frameID or str(uuid4()),
            "geometryID": geometryID,
            "physicalSpaceID": physicalSpaceID,
            "spatialShape": list(spatialShape),
            "representation": representation,
            "units": units,
            "indexOrigin": 0,
            "indexLocation": "voxelCenter",
            "voxelToFrame": mapping.tolist(),
            "voxelToPhysicalMM": physical.tolist(),
        }

    ################################################################
    # Validate a restored frame
    ################################################################
    @classmethod
    def _validateFrame(cls, frame):
        """Validate recorded definitions without fabricating missing fields."""
        expectedFields = {
            "schemaVersion", "frameID", "geometryID", "physicalSpaceID",
            "spatialShape", "representation", "units", "indexOrigin",
            "indexLocation", "voxelToFrame", "voxelToPhysicalMM",
        }
        if not isinstance(frame, dict) or set(frame) != expectedFields:
            raise ValueError("Invalid coordinate-frame fields.")
        if type(frame["schemaVersion"]) is not int or frame["schemaVersion"] != 1:
            raise ValueError("Unsupported coordinate-frame version.")
        if type(frame["indexOrigin"]) is not int or frame["indexOrigin"] != 0:
            raise ValueError("Only zero-based voxel indices are supported.")
        if frame["indexLocation"] != "voxelCenter":
            raise ValueError("Only voxel-center indexing is supported.")

        validated = cls.makeFrame(
            geometryID=frame["geometryID"],
            physicalSpaceID=frame["physicalSpaceID"],
            spatialShape=frame["spatialShape"],
            voxelToPhysicalMM=frame["voxelToPhysicalMM"],
            representation=frame["representation"],
            voxelToFrame=frame["voxelToFrame"],
            frameID=frame["frameID"],
        )
        if frame["units"] != validated["units"]:
            raise ValueError("Coordinate units disagree with the representation.")

        return validated

    ################################################################
    # Construct a transform record
    ################################################################
    @classmethod
    def makeTransform(cls, matrix, *, domainFrame, codomainFrame, purpose="sampling", interpretationStatus="provisional", adapter="explicit", transformID=None, inputTransformIDs=None):
        """Record an affine mapping with explicit endpoint frames.

        domainFrame:
            Coordinates accepted by the matrix.

        codomainFrame:
            Coordinates produced by the matrix.

        purpose:
            sampling: output/reference location -> input sampling location.
            pointMapping: source point -> destination point.

        interpretationStatus:
            provisional: coordinate interpretation still needs validation.
            validated: the supplying adapter has established the convention.

        'validated' is a recorded assertion by the caller/adapter, not a test
        performed by this constructor. Coordinate conversion cannot upgrade
        a provisional interpretation.

        All matrices are recorded as affine. A rigid physical transform may
        have a nonorthogonal numerical matrix after conversion to differently
        scaled voxel coordinates; do not infer rigidity from that matrix alone.

        inputTransformIDs links algebraic conversions/composites to their
        inputs. Product registration supplies action/invocation provenance
        and references to original tool artifacts separately.
        """
        mapping = cls._matrix(matrix, "transform matrix")
        domain = cls._validateFrame(domainFrame)
        codomain = cls._validateFrame(codomainFrame)

        if purpose not in ("sampling", "pointMapping"):
            raise ValueError("purpose must be sampling or pointMapping.")
        if interpretationStatus not in ("provisional", "validated"):
            raise ValueError("interpretationStatus must be provisional or validated.")
        cls._text(adapter, "adapter")
        if transformID is not None: cls._text(transformID, "transformID")

        inputs = [] if inputTransformIDs is None else list(inputTransformIDs)
        for identifier in inputs: cls._text(identifier, "input transform identity")
        if len(set(inputs)) != len(inputs):
            raise ValueError("inputTransformIDs must not contain duplicates.")

        if domain["frameID"] == codomain["frameID"] and domain != codomain:
            raise ValueError("One frame ID cannot have conflicting definitions.")

        return {
            "schemaVersion": 1,
            "transformID": transformID or str(uuid4()),
            "transformType": "affine",
            "matrixConvention": "homogeneousColumnVectors",
            "matrix": mapping.tolist(),
            "domainFrame": domain,
            "codomainFrame": codomain,
            "purpose": purpose,
            "interpretationStatus": interpretationStatus,
            "adapter": adapter,
            "inputTransformIDs": inputs,
        }

    ################################################################
    # Validate a restored transform
    ################################################################
    @classmethod
    def _validateTransform(cls, transform):
        expectedFields = {
            "schemaVersion", "transformID", "transformType", "matrixConvention",
            "matrix", "domainFrame", "codomainFrame", "purpose",
            "interpretationStatus", "adapter", "inputTransformIDs",
        }
        if not isinstance(transform, dict) or set(transform) != expectedFields:
            raise ValueError("Invalid transform fields.")
        if type(transform["schemaVersion"]) is not int or transform["schemaVersion"] != 1:
            raise ValueError("Unsupported transform version.")
        if transform["transformType"] != "affine":
            raise ValueError("This implementation supports affine matrices only.")
        if transform["matrixConvention"] != "homogeneousColumnVectors":
            raise ValueError("Unsupported matrix convention.")
        if type(transform["inputTransformIDs"]) is not list:
            raise ValueError("inputTransformIDs must be a list.")

        return cls.makeTransform(
            transform["matrix"],
            domainFrame=transform["domainFrame"],
            codomainFrame=transform["codomainFrame"],
            purpose=transform["purpose"],
            interpretationStatus=transform["interpretationStatus"],
            adapter=transform["adapter"],
            transformID=transform["transformID"],
            inputTransformIDs=transform["inputTransformIDs"],
        )

    ################################################################
    # Convert coordinate descriptions without moving image data
    ################################################################
    @classmethod
    def convert(cls, transform, *, domainFrame=None, codomainFrame=None):
        """Re-express a mapping in other coordinates of the same endpoint grids.

        Does not infer registration between different images or grids.

        If B maps voxel indices into a frame, conversion from frame F to G is:
            coordinatesG = B_G @ inverse(B_F) @ coordinatesF

        Therefore:
            newMatrix =
                B_newCodomain @ inverse(B_oldCodomain)
                @ oldMatrix
                @ B_oldDomain @ inverse(B_newDomain)

        No voxel data are interpolated. Provisional status is preserved.
        """
        original = cls._validateTransform(transform)
        oldDomain = original["domainFrame"]
        oldCodomain = original["codomainFrame"]
        newDomain = oldDomain if domainFrame is None else cls._validateFrame(domainFrame)
        newCodomain = oldCodomain if codomainFrame is None else cls._validateFrame(codomainFrame)

        def requireSameGeometry(old, new):
            if (
                old["geometryID"] != new["geometryID"]
                or old["physicalSpaceID"] != new["physicalSpaceID"]
                or old["spatialShape"] != new["spatialShape"]
                or not np.allclose(old["voxelToPhysicalMM"], new["voxelToPhysicalMM"], rtol=0, atol=1e-8)
            ):
                raise ValueError("Coordinate conversion requires the same endpoint image geometry.")
            if old["frameID"] == new["frameID"] and old != new:
                raise ValueError("A changed frame definition requires a different frame ID.")

        requireSameGeometry(oldDomain, newDomain)
        requireSameGeometry(oldCodomain, newCodomain)

        oldDomainMatrix = np.asarray(oldDomain["voxelToFrame"])
        oldCodomainMatrix = np.asarray(oldCodomain["voxelToFrame"])
        newDomainMatrix = np.asarray(newDomain["voxelToFrame"])
        newCodomainMatrix = np.asarray(newCodomain["voxelToFrame"])

        matrix = (
            newCodomainMatrix
            @ np.linalg.inv(oldCodomainMatrix)
            @ np.asarray(original["matrix"])
            @ oldDomainMatrix
            @ np.linalg.inv(newDomainMatrix)
        )

        return cls.makeTransform(
            matrix,
            domainFrame=newDomain,
            codomainFrame=newCodomain,
            purpose=original["purpose"],
            interpretationStatus=original["interpretationStatus"],
            adapter="pgl.coordinateConversion.v1",
            inputTransformIDs=[original["transformID"]],
        )

    ################################################################
    # Compose connected mappings
    ################################################################
    @classmethod
    def compose(cls, first, second):
        """Return the mapping obtained by applying first, THEN second.

        With column vectors:
            result.matrix = second.matrix @ first.matrix

        The intermediate frame identity and complete definition must match.
        Convert coordinate descriptions explicitly before composition if needed.

        Does not sample images. Any provisional input keeps the result
        provisional.
        """
        first = cls._validateTransform(first)
        second = cls._validateTransform(second)

        if first["codomainFrame"] != second["domainFrame"]:
            raise ValueError("Transform endpoints do not connect. Resolve/convert the intermediate frame explicitly.")
        if first["purpose"] != second["purpose"]:
            raise ValueError("Sampling and point mappings must not be composed without explicit interpretation.")

        inputs = list(dict.fromkeys([first["transformID"], second["transformID"]]))
        status = (
            "validated"
            if first["interpretationStatus"] == second["interpretationStatus"] == "validated"
            else "provisional"
        )

        return cls.makeTransform(
            np.asarray(second["matrix"]) @ np.asarray(first["matrix"]),
            domainFrame=first["domainFrame"],
            codomainFrame=second["codomainFrame"],
            purpose=first["purpose"],
            interpretationStatus=status,
            adapter="pgl.affineComposition.v1",
            inputTransformIDs=inputs,
        )

    ################################################################
    # Explain coordinates in ordinary language
    ################################################################
    @classmethod
    def describeFrame(cls, frame):
        """Generate an explanation from validated structured fields."""
        frame = cls._validateFrame(frame)
        representation = frame["representation"]

        descriptions = {
            "voxelIndices": (
                "Positions are measured by voxel number along the image's first, "
                "second, and third axes, starting at zero at the center of the "
                "first voxel. Fractional positions lie between voxel centers."
            ),
            "scannerRAS": (
                "Positions are measured in millimeters in the recorded physical "
                "reference space. Positive axes point Right, Anterior, and "
                "Superior. The image's recorded position and acquisition angle "
                "are included in the voxel-to-coordinate mapping."
            ),
            "scannerLPS": (
                "Positions are measured in millimeters in the recorded physical "
                "reference space. Positive axes point Left, Posterior, and "
                "Superior. The image's recorded position and acquisition angle "
                "are included in the voxel-to-coordinate mapping."
            ),
            "toolNominal": (
                "Positions are measured in millimeters using the tool's nominal "
                "description of the image grid. The angle at which the scan was "
                "acquired is not included in these axes; the original physical "
                "geometry is stored separately. Axis order, signs, spacing, and "
                "origin are defined by voxelToFrame, not guessed from the tool name."
            ),
        }
        return descriptions[representation]

    ################################################################
    # Explain a complete transform
    ################################################################
    @classmethod
    def describe(cls, transform):
        """Return readable semantics without maintaining a separate text truth."""
        record = cls._validateTransform(transform)

        meaning = (
            "For each location in the output/reference, this matrix gives the "
            "location to sample in the input. It does not directly describe "
            "where to push an input voxel."
            if record["purpose"] == "sampling" else
            "For a point in the source frame, this matrix gives its position "
            "in the destination frame."
        )
        status = (
            "PROVISIONAL: coordinate interpretation is not approved for application."
            if record["interpretationStatus"] == "provisional" else
            "Coordinate interpretation is declared validated by the supplying adapter; "
            "this does not establish scientific registration quality."
        )

        return (
            f"Transform: {record['transformID']}\n"
            f"Mapping: {record['domainFrame']['frameID']} → {record['codomainFrame']['frameID']}\n\n"
            f"{meaning}\n\n"
            f"Starting coordinates:\n{cls.describeFrame(record['domainFrame'])}\n\n"
            f"Result coordinates:\n{cls.describeFrame(record['codomainFrame'])}\n\n"
            "Recording, converting, or composing this matrix does not change "
            "image data. Applying it to generate an image generally requires "
            "interpolation on an explicitly selected output grid.\n\n"
            f"{status}"
        )
        
    ################################################################
    # Interpret within-run AFNI motion matrices
    ################################################################
    @classmethod
    def interpretAFNIVolreg(cls, matrixRows, *, attributes, geometryID, physicalSpaceID, spatialShape, voxelToPhysicalMM, volumeIndices, referenceVolumeIndex, afniVersion, transformNamespace=None, voxelFrameID=None):
        """Convert native within-run 3dvolreg matrices to voxel sampling maps.

        Pure metadata/matrix operation:
            No image reads, header edits, resampling, or external commands.

        matrixRows:
            Native -1Dmatrix_save rows, one 12-value row per estimated volume.

        attributes:
            Numerical values obtained from the SAME source image using
            3dAttribute:
                ORIENT_SPECIFIC
                DELTA
                ORIGIN
                IJK_TO_DICOM_REAL

        voxelToPhysicalMM:
            Original acquisition voxel-to-RAS-mm mapping, selected and
            validated by the calling action.

        volumeIndices:
            Original acquisition volume indices in matrix-row order.
            Must also describe the order of volumes supplied to 3dvolreg.

        referenceVolumeIndex:
            Original acquisition index of the reference in that same series.

        afniVersion:
            Reported version/build text from the installation used.

        transformNamespace and voxelFrameID restore stable identities when
        reconstructing a referenced product.

        Scope:
            Within-run, common-grid 3dvolreg -1Dmatrix_save interpretation.
            Reference and input share the supplied geometry.
            Does not handle an external reference image or another source grid.

        Convention:
            Native matrices map reference locations to input sampling
            locations in AFNI's nominal dataset coordinates.

            B maps voxel indices to those nominal coordinates.
            V = inverse(B) @ M @ B maps reference voxel indices to input
            voxel indices.

        Returns:
            A portable record containing frames, native interpreted transforms,
            converted sampling transforms, original-volume associations, and
            readable descriptions.

        Validation:
            Coordinate interpretation was tested using AFNI 26.3.11 on macOS
            ARM with synthetic translation, rotation, and permuted/flipped axes.
            This does not independently verify registration quality or certify
            every AFNI build. The actual build is retained separately.

        Raises internally to the owning action runner on invalid definitions.
        """
        from uuid import uuid5

        if not isinstance(afniVersion, str) or not afniVersion.strip():
            raise ValueError("Record the actual AFNI version/build used.")

        if (
            type(volumeIndices) is not list or not volumeIndices
            or any(type(index) is not int or index < 0 for index in volumeIndices)
            or len(set(volumeIndices)) != len(volumeIndices)
        ):
            raise ValueError("volumeIndices must contain unique nonnegative original-volume indices.")

        if type(referenceVolumeIndex) is not int or referenceVolumeIndex not in volumeIndices:
            raise ValueError("The reference must be a volume represented in this motion estimate.")

        rows = np.asarray(matrixRows, dtype=float)
        if rows.shape != (len(volumeIndices), 12) or not np.isfinite(rows).all():
            raise ValueError("Expected one finite 12-value matrix row per declared volume.")

        if not isinstance(attributes, dict):
            raise TypeError("AFNI geometry attributes must be a dictionary.")

        values = {}
        for name, count in (
            ("ORIENT_SPECIFIC", 3),
            ("DELTA", 3),
            ("ORIGIN", 3),
            ("IJK_TO_DICOM_REAL", 12),
        ):
            try:
                value = np.asarray(attributes[name], dtype=float)
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Missing or invalid AFNI attribute {name}.") from None

            if value.size != count or not np.isfinite(value).all():
                raise ValueError(f"AFNI attribute {name} must contain {count} finite values.")
            values[name] = value.reshape(-1)

        orientation = values["ORIENT_SPECIFIC"]
        if not np.equal(orientation, np.floor(orientation)).all():
            raise ValueError("AFNI orientation codes must be integers.")

        orientation = orientation.astype(int)
        if np.any(orientation < 0) or np.any(orientation > 5):
            raise ValueError("Unsupported AFNI orientation codes.")

        # AFNI codes:
        # 0 R→L, 1 L→R, 2 P→A, 3 A→P, 4 I→S, 5 S→I.
        # DELTA already includes direction signs; do not apply them twice.
        physicalAxes = [int(code // 2) for code in orientation]
        if len(set(physicalAxes)) != 3:
            raise ValueError("AFNI orientation must describe three distinct axes.")

        delta = values["DELTA"]
        expectedSigns = np.array([1, -1, -1, 1, 1, -1])[orientation]
        if np.any(delta == 0) or not np.array_equal(np.sign(delta), expectedSigns):
            raise ValueError("AFNI DELTA signs disagree with ORIENT_SPECIFIC.")

        physical = cls._matrix(voxelToPhysicalMM, "voxelToPhysicalMM")
        spacing = np.linalg.norm(physical[:3, :3], axis=0)

        # 3dAttribute prints rounded numerical text. These checks establish
        # correspondence, not permission to alter the acquisition geometry.
        if not np.allclose(np.abs(delta), spacing, rtol=0, atol=0.001):
            raise ValueError("AFNI nominal voxel spacing differs from the declared acquisition spacing.")

        nominal = np.zeros((4, 4))
        nominal[3, 3] = 1
        for voxelAxis, physicalAxis in enumerate(physicalAxes):
            nominal[physicalAxis, voxelAxis] = delta[voxelAxis]
            nominal[physicalAxis, 3] = values["ORIGIN"][voxelAxis]

        geometry = {
            "geometryID": geometryID,
            "physicalSpaceID": physicalSpaceID,
            "spatialShape": spatialShape,
            "voxelToPhysicalMM": physical,
        }
        nativeFrame = cls.makeFrame(
            **geometry,
            representation="toolNominal",
            voxelToFrame=nominal,
            frameID=None if transformNamespace is None else str(uuid5(transformNamespace, "nativeFrame")),
        )
        voxelFrame = cls.makeFrame(**geometry, representation="voxelIndices", frameID=voxelFrameID)

        realDICOM = np.eye(4)
        realDICOM[:3] = values["IJK_TO_DICOM_REAL"].reshape(3, 4)
        realDICOM = cls._matrix(realDICOM, "AFNI IJK_TO_DICOM_REAL")
        rasToLPS = np.diag([-1.0, -1.0, 1.0, 1.0])

        corners = np.array([
            [x, y, z, 1.0]
            for x in (0, spatialShape[0] - 1)
            for y in (0, spatialShape[1] - 1)
            for z in (0, spatialShape[2] - 1)
        ]).T
        geometryError = float(np.linalg.norm(
            ((realDICOM - rasToLPS @ physical) @ corners)[:3],
            axis=0,
        ).max())

        if geometryError > 0.01:
            raise ValueError(
                f"AFNI's reported physical mapping differs from the supplied "
                f"acquisition geometry by up to {geometryError:.6g} mm."
            )

        nativeTransforms = []
        voxelTransforms = []
        associations = []
        adapter = "pgl.AFNI.3dvolreg.sharedGrid.v1"

        for rowIndex, (originalVolumeIndex, row) in enumerate(zip(volumeIndices, rows)):
            matrix = np.eye(4)
            matrix[:3] = row.reshape(3, 4)

            # Within a shared nominal millimeter frame, 3dvolreg's linear
            # component should be a proper rotation, not scale/shear/reflection.
            linear = matrix[:3, :3]
            if (
                not np.allclose(linear.T @ linear, np.eye(3), rtol=0, atol=0.0001)
                or abs(np.linalg.det(linear) - 1.0) > 0.0001
            ):
                raise ValueError(f"Motion matrix row {rowIndex} is not a rigid rotation/translation.")

            native = cls.makeTransform(
                matrix,
                domainFrame=nativeFrame,
                codomainFrame=nativeFrame,
                purpose="sampling",
                interpretationStatus="validated",
                adapter=adapter,
                transformID=None if transformNamespace is None else str(uuid5(transformNamespace, f"native:{originalVolumeIndex}")),
            )
            converted = cls.convert(
                native,
                domainFrame=voxelFrame,
                codomainFrame=voxelFrame,
            )
            if transformNamespace is not None:
                converted["transformID"] = str(uuid5(transformNamespace, f"voxel:{originalVolumeIndex}"))

            nativeTransforms.append(native)
            voxelTransforms.append(converted)
            associations.append({
                "rowIndex": rowIndex,
                "originalVolumeIndex": originalVolumeIndex,
                "referenceVolumeIndex": referenceVolumeIndex,
                "nativeTransformID": native["transformID"],
                "voxelTransformID": converted["transformID"],
            })

        explanation = (
            "These motion estimates describe head rotation and movement relative "
            "to a reference volume. AFNI expresses positions in millimeters using "
            "its nominal image-grid axes, rather than including the recorded "
            "angle of the acquisition in those axes.\n\n"
            "The native matrix tells us where to sample the input for a location "
            "in the reference. PGL converts that description into zero-based voxel "
            "coordinates using the recorded axis order, signs, spacing, and origin.\n\n"
            "The converted matrix tells us which input voxel location to sample "
            "for each reference voxel. Fractional voxel positions require "
            "interpolation when correction is applied. Conversion alone changes "
            "neither voxel values nor image headers."
        )

        return {
            "schemaVersion": 1,
            "kind": "AFNIWithinRunMotionInterpretation",
            "adapter": adapter,
            "afniVersion": afniVersion,
            "validationScope": {
                "coordinateInterpretation": "validatedForSharedGridWithinRunMapping",
                "evidence": (
                    "Synthetic translation and rotation tests, including "
                    "permuted/flipped axes, passed with AFNI 26.3.11 on macOS ARM."
                ),
                "registrationQuality": "Not established by coordinate conversion.",
                "crossGridRegistration": "Not supported by this adapter.",
            },
            "geometryID": geometryID,
            "nativeFrame": nativeFrame,
            "voxelFrame": voxelFrame,
            "afniAttributes": {name: value.tolist() for name, value in values.items()},
            "attributeGeometryErrorMM": geometryError,
            "volumeAssociations": associations,
            "nativeTransforms": nativeTransforms,
            "voxelTransforms": voxelTransforms,
            "description": explanation,
        }
        
    ################################################################
    # Describe motion in patient-oriented units
    ################################################################
    @classmethod
    def motionSummary(cls, transforms, *, volumeIndices, referenceVolumeIndex, trSeconds=None, volumeTimesSeconds=None, measurementPointRASMM=None):
        """Calculate readable motion traces without reading or changing images.

        transforms:
            One validated reference-to-input sampling transform per volume.
            Endpoint definitions must describe a common physical reference
            space. All transforms must use the same reference image geometry.

            Matrices are converted to RAS millimeters before decomposition.
            Raw AFNI matrix rows are not accepted directly.

        volumeIndices:
            Original acquisition volume indices in transform order.

        referenceVolumeIndex:
            Original acquisition index of the reference volume.

        trSeconds:
            Optional positive acquisition TR. When explicit times are absent,
            time is originalVolumeIndex * TR. Dropped volumes do not reset time.

        volumeTimesSeconds:
            Optional explicit acquisition-relative volume times in seconds,
            one per transform. Takes precedence over TR-derived times.
            Times must increase in the supplied volume order.

        measurementPointRASMM:
            Fixed physical point at which displacement is measured.
            None uses the center of the reference image's voxel grid.
            This is an image-center measurement, not a tracked anatomical
            landmark or automatically estimated center of the head.

        Interpretation:
            For rigid registration of anatomy, a reference-to-input sampling
            map describes estimated head position relative to the reference.
            It is not the inverse correction point map.

            For general affine registration, scale/shear describe the fitted
            image mapping, not necessarily actual physical deformation.

        Rotation:
            Right polar decomposition separates rotation from symmetric
            stretch: linear = rotation @ stretch.
            Rotation-vector components use the principal angle (up to 180 deg).
            They are not sequential Euler rotations.

        Scale/shear:
            diagonal(stretch) - 1 is reported as percent stretch.
            Off-diagonal stretch entries are reported as percent symmetric
            cross-axis coupling after removing rotation.
            These are not engineering shear strains or shear angles.

        Returns JSON-compatible numbers and generated descriptions.
        Internal validation errors propagate to the action/display boundary.
        Does not plot, interpolate images, or mutate the supplied transforms.
        """
        import math
        from scipy.spatial.transform import Rotation

        if not isinstance(transforms, (list, tuple)) or not transforms:
            raise ValueError("Supply at least one interpreted transform.")

        if (
            type(volumeIndices) is not list
            or len(volumeIndices) != len(transforms)
            or any(type(index) is not int or index < 0 for index in volumeIndices)
            or len(set(volumeIndices)) != len(volumeIndices)
        ):
            raise ValueError("volumeIndices must provide one unique nonnegative original index per transform.")

        if type(referenceVolumeIndex) is not int or referenceVolumeIndex not in volumeIndices:
            raise ValueError("The reference volume must be represented in volumeIndices.")

        if trSeconds is not None:
            if type(trSeconds) not in (int, float) or not math.isfinite(trSeconds) or trSeconds <= 0:
                raise ValueError("trSeconds must be positive and finite.")

        if volumeTimesSeconds is not None:
            if not isinstance(volumeTimesSeconds, (list, tuple)) or len(volumeTimesSeconds) != len(transforms):
                raise ValueError("Supply one explicit time per transform.")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in volumeTimesSeconds):
                raise ValueError("Explicit volume times must be finite numbers.")

            timeValues = [float(value) for value in volumeTimesSeconds]
            if any(right <= left for left, right in zip(timeValues, timeValues[1:])):
                raise ValueError("Explicit volume times must increase in the supplied order.")

            timeSource = "explicitVolumeTimes"
            timeUnits = "seconds"
            timeLabel = "Time from acquisition start (s)"

        elif trSeconds is not None:
            timeValues = [float(index * trSeconds) for index in volumeIndices]
            timeSource = "originalVolumeIndexTimesTR"
            timeUnits = "seconds"
            timeLabel = "Time from acquisition start (s)"

        else:
            timeValues = list(volumeIndices)
            timeSource = "originalVolumeIndex"
            timeUnits = "volumeIndex"
            timeLabel = "Original volume index"

        records = [cls._validateTransform(record) for record in transforms]
        referenceFrame = records[0]["domainFrame"]

        for record in records:
            if record["purpose"] != "sampling":
                raise ValueError("Motion display requires declared reference-to-input sampling maps.")
            if record["interpretationStatus"] != "validated":
                raise ValueError("Motion display requires a validated coordinate interpretation.")

            domain = record["domainFrame"]
            codomain = record["codomainFrame"]

            if (
                domain["geometryID"] != referenceFrame["geometryID"]
                or domain["physicalSpaceID"] != referenceFrame["physicalSpaceID"]
                or domain["spatialShape"] != referenceFrame["spatialShape"]
                or not np.allclose(
                    domain["voxelToPhysicalMM"],
                    referenceFrame["voxelToPhysicalMM"],
                    rtol=0,
                    atol=1e-8,
                )
            ):
                raise ValueError("All motion estimates must share one reference image geometry.")

            if domain["physicalSpaceID"] != codomain["physicalSpaceID"]:
                raise ValueError(
                    "Motion endpoints do not share a declared physical reference. "
                    "Provide an explicit common-frame interpretation before display."
                )

        referencePhysical = np.asarray(referenceFrame["voxelToPhysicalMM"])

        if measurementPointRASMM is None:
            centerVoxel = (np.asarray(referenceFrame["spatialShape"], dtype=float) - 1) / 2
            point = (referencePhysical @ np.append(centerVoxel, 1.0))[:3]
            pointDescription = "Center of the reference image grid"
        else:
            point = np.asarray(measurementPointRASMM, dtype=float)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError("measurementPointRASMM must contain three finite coordinates.")
            pointDescription = "Explicit fixed measurement point"

        def physicalFrame(frame):
            """Change coordinate representation, not the underlying image."""
            return cls.makeFrame(
                geometryID=frame["geometryID"],
                physicalSpaceID=frame["physicalSpaceID"],
                spatialShape=frame["spatialShape"],
                voxelToPhysicalMM=frame["voxelToPhysicalMM"],
                representation="scannerRAS",
            )

        displacements = []
        rotations = []
        stretches = []
        couplings = []

        for record in records:
            converted = cls.convert(
                record,
                domainFrame=physicalFrame(record["domainFrame"]),
                codomainFrame=physicalFrame(record["codomainFrame"]),
            )
            matrix = np.asarray(converted["matrix"])
            linear = matrix[:3, :3]

            # Reject reflected mappings rather than forcing them into a
            # plausible-looking positive rotation.
            if np.linalg.det(linear) <= 0:
                raise ValueError("Reflected mappings cannot be displayed as ordinary head motion.")

            left, singularValues, rightTranspose = np.linalg.svd(linear)
            rotation = left @ rightTranspose
            stretch = rightTranspose.T @ np.diag(singularValues) @ rightTranspose

            displacement = linear @ point + matrix[:3, 3] - point
            rotationVector = Rotation.from_matrix(rotation).as_rotvec(degrees=True)

            displacements.append(displacement.tolist())
            rotations.append(rotationVector.tolist())
            stretches.append((100 * (np.diag(stretch) - 1)).tolist())
            couplings.append((100 * np.array([
                stretch[0, 1], stretch[0, 2], stretch[1, 2],
            ])).tolist())

        referenceRow = volumeIndices.index(referenceVolumeIndex)

        return {
            "schemaVersion": 1,
            "kind": "motionSummary",
            "transformIDs": [record["transformID"] for record in records],
            "volumeIndices": list(volumeIndices),
            "referenceVolumeIndex": referenceVolumeIndex,
            "referenceRow": referenceRow,
            "time": {
                "values": timeValues,
                "units": timeUnits,
                "source": timeSource,
                "label": timeLabel,
                "referenceValue": timeValues[referenceRow],
            },
            "coordinateConvention": "patientRAS",
            "axisLabels": [
                "Left–right (+ right)",
                "Posterior–anterior (+ toward face)",
                "Inferior–superior (+ toward top of head)",
            ],
            "measurementPointRASMM": point.tolist(),
            "measurementPointDescription": pointDescription,
            "translationMM": displacements,
            "rotationVectorDegrees": rotations,
            "stretchPercent": stretches,
            "symmetricCouplingPercent": couplings,
            "couplingLabels": [
                "Left–right / posterior–anterior",
                "Left–right / inferior–superior",
                "Posterior–anterior / inferior–superior",
            ],
            "description": (
                "Estimated movement relative to the reference volume. Zero "
                "displacement means the fixed measurement point has not moved; "
                "zero rotation means no rotation relative to the reference. "
                "The reference estimates are not artificially reset to zero.\n\n"
                "Translations describe movement of the reference image center "
                "or explicitly supplied point, not movement of scanner coordinate "
                "zero. Rotations are rotation-vector components about fixed "
                "patient right, anterior, and superior axes, in degrees; they "
                "are not three successive Euler rotations.\n\n"
                "For affine estimates, stretch and symmetric cross-axis coupling "
                "describe the fitted image mapping after rotation is separated. "
                "A coupling of 1% corresponds to 1 mm of cross-axis displacement "
                "per 100 mm along the other axis in that symmetric stretch "
                "mapping. These values are not automatically physical head deformation."
            ),
        }
    
    ################################################################
    # Display motion in patient-oriented units
    ################################################################
    @classmethod
    def displayMotion(cls, transforms, *, volumeIndices, referenceVolumeIndex, trSeconds=None, volumeTimesSeconds=None, measurementPointRASMM=None, showAffineComponents=None, title="Head movement relative to reference", fig=None):
        """Plot interpreted motion without changing scientific data.

        Uses motionSummary() for coordinate conversion and numerical values.

        showAffineComponents:
            False: translation and rotation panels only.
            True: also show stretch and symmetric cross-axis coupling.
            None: show affine panels when either exceeds 0.001 percent.
            This display threshold does not modify or round recorded values.

        fig:
            Optional Matplotlib figure to replace after input validation.
            None creates a new figure.

        Returns:
            Matplotlib figure, or None after a warning.
            Does not call plt.show(), save a file, or modify session state.

        Validation failures use the default stopping-warning level.
        Rendering failures use level=1 because scientific results remain valid.

        Translation is displacement at a fixed point: the reference image
        center by default, not an automatically identified anatomical landmark.

        Rotations are principal rotation-vector components, not sequential
        Euler rotations. Positive angles follow the right-hand rule around
        the positive patient RAS axes.

        Affine stretch/coupling describe the fitted image mapping. They should
        not automatically be interpreted as physical deformation of the head.
        """
        from .pglMessages import pglMessages

        try:
            if showAffineComponents is not None and type(showAffineComponents) is not bool:
                raise ValueError("showAffineComponents must be True, False, or None.")
            if not isinstance(title, str) or not title.strip():
                raise ValueError("title must be a nonblank string.")

            # Finish scientific validation before touching an existing figure.
            summary = cls.motionSummary(
                transforms,
                volumeIndices=volumeIndices,
                referenceVolumeIndex=referenceVolumeIndex,
                trSeconds=trSeconds,
                volumeTimesSeconds=volumeTimesSeconds,
                measurementPointRASMM=measurementPointRASMM,
            )

        except Exception as error:
            pglMessages.warning(f"Motion display stopped: {type(error).__name__}: {error}")
            return None

        createdFigure = False
        plt = None

        try:
            import matplotlib.pyplot as plt

            timeValues = np.asarray(summary["time"]["values"])
            translation = np.asarray(summary["translationMM"])
            rotation = np.asarray(summary["rotationVectorDegrees"])
            stretch = np.asarray(summary["stretchPercent"])
            coupling = np.asarray(summary["symmetricCouplingPercent"])

            includeAffine = showAffineComponents
            if includeAffine is None:
                includeAffine = bool(
                    np.max(np.abs(stretch)) > 0.001
                    or np.max(np.abs(coupling)) > 0.001
                )

            panelCount = 4 if includeAffine else 2

            if fig is None:
                fig = plt.figure(figsize=(11, 10 if includeAffine else 7), constrained_layout=True)
                createdFigure = True
            else:
                fig.clear()
                fig.set_layout_engine("constrained")

            axes = fig.subplots(panelCount, 1, sharex=True, squeeze=False)[:, 0]
            colors = ("#0072B2", "#D55E00", "#009E73")
            markers = ("o", "s", "^")

            # Fixed patient directions—not voxel-axis order or head-following axes.
            translationLabels = (
                "Left–right (+ right)",
                "Back–front (+ toward face)",
                "Feet–head (+ toward top of head)",
            )
            rotationLabels = (
                "About left–right axis",
                "About back–front axis",
                "About feet–head axis",
            )
            stretchLabels = (
                "Left–right",
                "Back–front",
                "Feet–head",
            )
            couplingLabels = (
                "Left–right / back–front",
                "Left–right / feet–head",
                "Back–front / feet–head",
            )

            panels = [
                (translation, translationLabels, "Displacement (mm)", "Movement at the fixed reference point"),
                (rotation, rotationLabels, "Rotation (degrees)", "Rotation-vector components in fixed patient axes"),
            ]

            if includeAffine:
                panels.extend([
                    (stretch, stretchLabels, "Stretch change (%)", "Stretch after separating rotation"),
                    (coupling, couplingLabels, "Cross-axis coupling (%)", "Symmetric cross-axis coupling after separating rotation"),
                ])

            # Sorting is for display only. Scientific records retain their
            # original transform/volume ordering.
            order = np.argsort(timeValues, kind="stable")
            plottedTimes = timeValues[order]
            referenceTime = summary["time"]["referenceValue"]

            for axis, (values, labels, ylabel, panelTitle) in zip(axes, panels):
                axis.axhline(0, color="0.55", linewidth=0.8, zorder=0)

                for component, (label, color, marker) in enumerate(zip(labels, colors, markers)):
                    axis.plot(
                        plottedTimes,
                        values[order, component],
                        label=label,
                        color=color,
                        linewidth=1.2,
                        marker=marker,
                        markersize=3,
                    )

                axis.axvline(
                    referenceTime,
                    color="0.25",
                    linestyle="--",
                    linewidth=1,
                    label=f"Reference volume {referenceVolumeIndex}",
                )
                axis.set_ylabel(ylabel)
                axis.set_title(panelTitle, fontsize=10, loc="left")
                axis.grid(True, alpha=0.2)
                axis.legend(loc="best", fontsize=8)

            axes[-1].set_xlabel(summary["time"]["label"])

            if len(plottedTimes) == 1:
                width = 0.5
                if summary["time"]["units"] == "seconds" and trSeconds is not None:
                    width = float(trSeconds) / 2
                axes[-1].set_xlim(float(plottedTimes[0]) - width, float(plottedTimes[0]) + width)

            point = summary["measurementPointRASMM"]
            pointText = ", ".join(f"{value:.2f}" for value in point)

            explanation = (
                f"Reference: original volume {referenceVolumeIndex} (zero-based)\n"
                f"{summary['measurementPointDescription']}: RAS [{pointText}] mm\n"
                "Positive rotation: right-hand rule about patient Right, Anterior, Superior axes.\n"
                "Rotation components describe one axis/angle vector—not successive Euler rotations."
            )
            if includeAffine:
                explanation += (
                    "\nAffine panels describe the fitted mapping, not necessarily head deformation."
                )

            fig.suptitle(f"{title}\n{explanation}", fontsize=10)
            return fig

        except Exception as error:
            # A rendering failure must not invalidate completed estimation.
            # Close only a figure created here, never the caller's figure.
            if createdFigure and plt is not None:
                plt.close(fig)

            pglMessages.warning(
                f"Motion results are available, but plotting failed: "
                f"{type(error).__name__}: {error}",
                level=1,
            )
            return None
        
    ################################################################
    # Validate a recorded within-run motion product
    ################################################################
    @classmethod
    def validateMotionProduct(cls, record):
        """Validate motion metadata without accessing payload files.

        Version 1:
            Native AFNI outputs with unverified coordinate interpretation.

        Version 2:
            Adds interpretation and timing to each scan record.
            Interpretation is produced by interpretAFNIVolreg().
            Timing contains trSeconds and volumeTimesSeconds, either of which
            may be None.

        Version 3:
            Stores a compact frame and AFNI interpretation inputs. The native
            artifact supplies matrix rows on demand and covers the full run.

        Returns independent scan records indexed by acquisition UUID.

        Structural/numerical consistency is checked, not provenance
        authenticity or registration quality. Artifact bytes must be verified
        separately when consumed.

        Invalid definitions raise to the calling action or display boundary.
        """
        import re

        from .pglExternalTools import _copyProvenance

        record = _copyProvenance(record)
        if type(record) is not dict or record.get("kind") != "rigidMotion":
            raise ValueError("Expected a rigidMotion product.")

        metadata = record.get("metadata")
        artifacts = record.get("artifacts")
        if type(metadata) is not dict or type(artifacts) is not dict:
            raise ValueError("Motion product requires metadata and artifact references.")

        expectedFields = {"schemaVersion", "operation", "backend", "matrixConvention", "scans"}
        if set(metadata) != expectedFields:
            raise ValueError("Invalid motion metadata fields.")

        version = metadata["schemaVersion"]
        if type(version) is not int or version not in (1, 2, 3):
            raise ValueError("Unsupported motion metadata version.")
        if metadata["operation"] != "withinRunMotion" or metadata["backend"] != "AFNI":
            raise ValueError("Expected AFNI within-run motion metadata.")

        expectedConvention = {
            "format": "AFNI aff12.1D",
            "producerOption": "3dvolreg -1Dmatrix_save",
            "mappingStatus": "unverified" if version == 1 else "interpreted",
        }
        if metadata["matrixConvention"] != expectedConvention:
            raise ValueError("Motion matrix convention does not match its metadata version.")

        scans = metadata["scans"]
        if type(scans) is not list or not scans:
            raise ValueError("Motion metadata must contain scan records.")

        expectedScanFields = {
            "scanIndex", "scanUUID", "sourceStageID", "sourceIdentity",
            "referenceVolumeIndex",
            "matricesRole", "motionParametersRole",
        }
        expectedScanFields.add("volumeCount" if version == 3 else "volumeIndices")
        if version >= 2: expectedScanFields |= {"interpretation", "timing"}

        byScan = {}
        scanIndices = set()
        usedRoles = set()

        def requireText(value, label):
            if (
                not isinstance(value, str) or not value.strip()
                or any(character in value for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError(f"{label} must be a nonblank string without NUL or newlines.")

        def validateIdentity(identity):
            if type(identity) is not dict or set(identity) != {"sha256", "size_bytes"}:
                raise ValueError("Identity requires sha256 and size_bytes.")
            if not isinstance(identity["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", identity["sha256"]) is None:
                raise ValueError("Invalid SHA-256.")
            if type(identity["size_bytes"]) is not int or identity["size_bytes"] <= 0:
                raise ValueError("Byte count must be a positive integer.")

        for scan in scans:
            if type(scan) is not dict or set(scan) != expectedScanFields:
                raise ValueError("Invalid motion scan record fields.")

            index = scan["scanIndex"]
            if type(index) is not int or index < 0 or index in scanIndices:
                raise ValueError("Motion scan indices must be unique nonnegative integers.")
            scanIndices.add(index)

            scanUUID = scan["scanUUID"]
            requireText(scanUUID, "scanUUID")
            if scanUUID in byScan: raise ValueError("Motion product contains a repeated scan UUID.")

            requireText(scan["sourceStageID"], "sourceStageID")
            validateIdentity(scan["sourceIdentity"])

            if version == 3:
                count = scan["volumeCount"]
                if type(count) is not int or count < 2:
                    raise ValueError("Motion volumeCount must describe a full run with at least two volumes.")
                scan["volumeIndices"] = list(range(count))
            indices = scan["volumeIndices"]
            if (
                type(indices) is not list or not indices
                or any(type(value) is not int or value < 0 for value in indices)
                or len(set(indices)) != len(indices)
            ):
                raise ValueError("volumeIndices must contain unique nonnegative original-volume indices.")

            reference = scan["referenceVolumeIndex"]
            if type(reference) is not int or reference not in indices:
                raise ValueError("referenceVolumeIndex must identify a represented original volume.")

            for field in ("matricesRole", "motionParametersRole"):
                role = scan[field]
                requireText(role, field)
                if role in usedRoles: raise ValueError("Motion artifact roles must be distinct.")
                usedRoles.add(role)

                artifact = artifacts.get(role)
                if type(artifact) is not dict or set(artifact) != {"attachmentName", "sha256", "size_bytes"}:
                    raise ValueError(f"Missing or invalid artifact role {role!r}.")
                requireText(artifact["attachmentName"], "attachmentName")
                validateIdentity({key: artifact[key] for key in ("sha256", "size_bytes")})

            if version >= 2:
                interpreted = scan["interpretation"]
                timing = scan["timing"]

                if type(timing) is not dict or set(timing) != {"trSeconds", "volumeTimesSeconds"}:
                    raise ValueError("Motion timing requires trSeconds and volumeTimesSeconds.")

            if version == 3:
                if type(interpreted) is not dict or set(interpreted) != {"adapter", "afniVersion", "afniAttributes", "voxelFrame"}:
                    raise ValueError("Invalid referenced AFNI motion interpretation.")
                if interpreted["adapter"] != "pgl.AFNI.3dvolreg.sharedGrid.v1" or type(interpreted["afniAttributes"]) is not dict:
                    raise ValueError("Unsupported referenced AFNI motion interpretation.")
                requireText(interpreted["afniVersion"], "AFNI version")
                frame = cls._validateFrame(interpreted["voxelFrame"])
                if frame["representation"] != "voxelIndices" or frame["geometryID"] != scan["sourceStageID"]:
                    raise ValueError("Interpreted geometry must identify the motion source voxel grid.")
                tr = timing["trSeconds"]
                if timing["volumeTimesSeconds"] is not None or (tr is not None and (type(tr) not in (float, int) or not np.isfinite(tr) or tr <= 0)):
                    raise ValueError("Referenced AFNI motion requires regular timing or an unknown TR.")

            if version == 2:
                if (
                    type(interpreted) is not dict
                    or type(interpreted.get("schemaVersion")) is not int
                    or interpreted["schemaVersion"] != 1
                    or interpreted.get("kind") != "AFNIWithinRunMotionInterpretation"
                    or interpreted.get("adapter") != "pgl.AFNI.3dvolreg.sharedGrid.v1"
                ):
                    raise ValueError("Unsupported AFNI motion interpretation.")

                requireText(interpreted.get("afniVersion"), "AFNI version")
                if interpreted.get("geometryID") != scan["sourceStageID"]:
                    raise ValueError("Interpreted geometry must identify the motion source stage.")

                nativeFrame = cls._validateFrame(interpreted["nativeFrame"])
                voxelFrame = cls._validateFrame(interpreted["voxelFrame"])
                if nativeFrame["representation"] != "toolNominal":
                    raise ValueError("Native AFNI frame must use toolNominal coordinates.")
                if voxelFrame["representation"] != "voxelIndices":
                    raise ValueError("Converted frame must use voxel indices.")
                if nativeFrame["geometryID"] != scan["sourceStageID"]:
                    raise ValueError("Native frame does not identify the motion source stage.")

                native = interpreted.get("nativeTransforms")
                converted = interpreted.get("voxelTransforms")
                associations = interpreted.get("volumeAssociations")
                if any(type(values) is not list or len(values) != len(indices) for values in (native, converted, associations)):
                    raise ValueError("Interpretation must contain one transform and association per volume.")

                transformIDs = []

                for rowIndex, originalIndex in enumerate(indices):
                    nativeRecord = cls._validateTransform(native[rowIndex])
                    voxelRecord = cls._validateTransform(converted[rowIndex])

                    if nativeRecord["domainFrame"] != nativeFrame or nativeRecord["codomainFrame"] != nativeFrame:
                        raise ValueError("Native motion transform has inconsistent endpoint frames.")
                    if voxelRecord["domainFrame"] != voxelFrame or voxelRecord["codomainFrame"] != voxelFrame:
                        raise ValueError("Converted motion transform has inconsistent endpoint frames.")

                    if (
                        nativeRecord["purpose"] != "sampling"
                        or nativeRecord["interpretationStatus"] != "validated"
                        or nativeRecord["adapter"] != interpreted["adapter"]
                    ):
                        raise ValueError("Native motion transform lacks the supported interpreted sampling convention.")

                    linear = np.asarray(nativeRecord["matrix"])[:3, :3]
                    if (
                        not np.allclose(linear.T @ linear, np.eye(3), rtol=0, atol=0.0001)
                        or abs(np.linalg.det(linear) - 1) > 0.0001
                    ):
                        raise ValueError("Native rigid-motion transform contains scale, shear, or reflection.")

                    expected = cls.convert(
                        nativeRecord,
                        domainFrame=voxelFrame,
                        codomainFrame=voxelFrame,
                    )
                    if (
                        voxelRecord["purpose"] != expected["purpose"]
                        or voxelRecord["interpretationStatus"] != expected["interpretationStatus"]
                        or voxelRecord["adapter"] != expected["adapter"]
                        or voxelRecord["inputTransformIDs"] != expected["inputTransformIDs"]
                        or not np.allclose(voxelRecord["matrix"], expected["matrix"], rtol=0, atol=1e-8)
                    ):
                        raise ValueError("Stored voxel transform disagrees with its native-coordinate conversion.")

                    expectedAssociation = {
                        "rowIndex": rowIndex,
                        "originalVolumeIndex": originalIndex,
                        "referenceVolumeIndex": reference,
                        "nativeTransformID": nativeRecord["transformID"],
                        "voxelTransformID": voxelRecord["transformID"],
                    }
                    if associations[rowIndex] != expectedAssociation:
                        raise ValueError("Transform/volume association is inconsistent.")

                    transformIDs.extend([nativeRecord["transformID"], voxelRecord["transformID"]])

                if len(set(transformIDs)) != len(transformIDs):
                    raise ValueError("Motion transform identities must be unique within a scan record.")

                # Reuse the tested checks for time, physical frames, and
                # displayable sampling semantics. No image payload is read.
                cls.motionSummary(
                    converted,
                    volumeIndices=indices,
                    referenceVolumeIndex=reference,
                    trSeconds=timing["trSeconds"],
                    volumeTimesSeconds=timing["volumeTimesSeconds"],
                )

            byScan[scanUUID] = scan

        return byScan

    ################################################################
    # Resolve motion matrices from verified native rows
    ################################################################
    @classmethod
    def _resolveMotionInterpretation(cls, record, scan, rows):
        """Return interpreted transforms from a validated scan and artifact rows."""
        from uuid import NAMESPACE_URL, uuid5

        interpretation = scan["interpretation"]
        if record["metadata"]["schemaVersion"] == 2:
            storedRows = np.array([np.asarray(transform["matrix"])[:3].reshape(-1) for transform in interpretation["nativeTransforms"]])
            if rows.shape != storedRows.shape or not np.allclose(rows, storedRows, rtol=0, atol=1e-10):
                raise ValueError("Native matrix file disagrees with the product's interpreted matrices.")
            return interpretation

        frame = interpretation["voxelFrame"]
        namespace = uuid5(NAMESPACE_URL, f"pgl:motion:{record['productID']}:{scan['scanUUID']}")
        return cls.interpretAFNIVolreg(
            rows,
            attributes=interpretation["afniAttributes"],
            geometryID=frame["geometryID"],
            physicalSpaceID=frame["physicalSpaceID"],
            spatialShape=frame["spatialShape"],
            voxelToPhysicalMM=frame["voxelToPhysicalMM"],
            volumeIndices=scan["volumeIndices"],
            referenceVolumeIndex=scan["referenceVolumeIndex"],
            afniVersion=interpretation["afniVersion"],
            transformNamespace=namespace,
            voxelFrameID=frame["frameID"],
        )

    ################################################################
    # Display a bound, interpreted motion product
    ################################################################
    @classmethod
    def displayMotionProduct(cls, product, *, scanIndices=None, showAffineComponents=None, measurementPointRASMM=None, cacheDirectory=None):
        """Return one motion figure per selected scan from a bound product.

        scanIndices:
            Optional zero-based indices in the owner's CURRENT MRI collection.
            None displays all scans represented by the product.

        Verifies exact product ownership and matrix/parameter artifact bytes.
        Native matrix rows must agree with the interpreted transforms.

        Returns a list of figures. Rendering failures may omit a figure after
        a recoverable warning. Dependency/metadata/integrity failures raise
        before any figures are created.

        Does not estimate, apply, save, or automatically show images.
        Current scan indices are resolved by UUID, not historical position.
        """
        from pathlib import Path

        from .pglExternalTools import pglExternalTool

        owner = product._requireOwner()
        product._findProducingAction(owner)
        record = product.record
        byScan = cls.validateMotionProduct(record)

        if record["metadata"]["schemaVersion"] < 2:
            raise ValueError(
                "This motion product contains native matrices without interpreted "
                "coordinate frames. Patient-coordinate motion cannot be plotted yet."
            )
        if getattr(owner, "mri", None) is None:
            raise ValueError("The owning session has no MRI collection.")

        scans = list(owner.mri.scans)
        positions = {}

        for index, scan in enumerate(scans):
            positions.setdefault(scan.uuid, []).append(index)

        if scanIndices is None:
            selected = []
            for scanUUID in byScan:
                matches = positions.get(scanUUID, [])
                if len(matches) != 1:
                    raise ValueError("A motion scan is absent or ambiguous in the current MRI collection.")
                selected.append(matches[0])
        else:
            if not isinstance(scanIndices, (list, tuple)) or not scanIndices:
                raise ValueError("scanIndices must be a nonempty list/tuple or None.")
            selected = list(scanIndices)
            if any(type(index) is not int or not 0 <= index < len(scans) for index in selected):
                raise ValueError("Invalid zero-based session.mri.scans index.")
            if len(set(selected)) != len(selected):
                raise ValueError("scanIndices must not contain duplicates.")

        def artifactPath(role):
            """Resolve exact bytes through the existing attachment interface."""
            artifact = record["artifacts"][role]
            attachment = owner.derivedFiles.get(artifact["attachmentName"])
            if attachment is None:
                raise ValueError(f"Motion artifact {role!r} is unavailable or was discarded.")

            expected = {key: artifact[key] for key in ("sha256", "size_bytes")}
            if any(attachment.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Attachment identity differs from motion artifact {role!r}.")

            path = owner.getDerivedFile(artifact["attachmentName"], cacheDirectory=cacheDirectory)
            if path is None: raise ValueError(f"Motion artifact {role!r} could not be retrieved.")
            path = Path(path)

            if pglExternalTool._fileIdentity(path) != expected:
                raise ValueError(f"Motion artifact {role!r} failed byte verification.")
            return path

        prepared = []

        # Validate all requested data before creating any figures.
        for index in selected:
            scan = scans[index]
            if len(positions[scan.uuid]) != 1:
                raise ValueError("The selected acquisition UUID appears more than once.")
            if scan.uuid not in byScan:
                raise ValueError(f"Motion product does not cover MRI scan {index}.")

            entry = byScan[scan.uuid]
            count = len(entry["volumeIndices"])
            matrices = np.loadtxt(artifactPath(entry["matricesRole"]), comments="#", ndmin=2)
            parameters = np.loadtxt(artifactPath(entry["motionParametersRole"]), comments="#", ndmin=2)

            if matrices.shape != (count, 12) or not np.isfinite(matrices).all():
                raise ValueError("Motion matrix file has invalid dimensions or values.")
            if parameters.shape != (count, 6) or not np.isfinite(parameters).all():
                raise ValueError("Motion parameter file has invalid dimensions or values.")

            interpreted = cls._resolveMotionInterpretation(record, entry, matrices)

            timing = entry["timing"]
            cls.motionSummary(
                interpreted["voxelTransforms"],
                volumeIndices=entry["volumeIndices"],
                referenceVolumeIndex=entry["referenceVolumeIndex"],
                trSeconds=timing["trSeconds"],
                volumeTimesSeconds=timing["volumeTimesSeconds"],
                measurementPointRASMM=measurementPointRASMM,
            )
            prepared.append((index, scan.name, {**entry, "interpretation": interpreted}))

        figures = []
        for index, name, entry in prepared:
            timing = entry["timing"]
            figure = cls.displayMotion(
                entry["interpretation"]["voxelTransforms"],
                volumeIndices=entry["volumeIndices"],
                referenceVolumeIndex=entry["referenceVolumeIndex"],
                trSeconds=timing["trSeconds"],
                volumeTimesSeconds=timing["volumeTimesSeconds"],
                measurementPointRASMM=measurementPointRASMM,
                showAffineComponents=showAffineComponents,
                title=f"{product.name} — MRI scan {index}: {name}",
            )
            if figure is not None: figures.append(figure)

        return figures
    
    ################################################################
    # Describe fixed run-to-reference alignments
    ################################################################
    @classmethod
    def runAlignmentSummary(cls, transforms, *, scanIndices, referenceScanIndex, scanNames=None):
        """Calculate patient-oriented movement for one shared-grid run group.

        transforms:
            One validated common-reference -> run-reference sampling map per
            selected scan. The reference scan must also have a transform,
            normally identity.

        scanIndices:
            Zero-based session.mri.scans indices, in the requested display order.
            These are scan indices, not volume indices or timestamps.

        referenceScanIndex:
            Explicit common reference scan in scanIndices.

        scanNames:
            Optional display labels corresponding to scanIndices.

        Initial scope:
            Rigid run-to-reference mappings on matching acquisition grids.
            All endpoints must use the same declared physical reference space.
            Different grid geometries require a separately supported adapter.

        Measures displacement at the common reference image's center.
        Rotations are principal rotation-vector components in patient RAS axes.

        Returns portable summary metadata. Does not read images, display
        figures, resample data, or modify transforms.

        Errors propagate to the action/display validation boundary.
        """
        from scipy.spatial.transform import Rotation

        if not isinstance(transforms, (list, tuple)) or not transforms:
            raise ValueError("Supply one interpreted alignment transform per scan.")

        if (
            type(scanIndices) is not list
            or len(scanIndices) != len(transforms)
            or any(type(index) is not int or index < 0 for index in scanIndices)
            or len(set(scanIndices)) != len(scanIndices)
        ):
            raise ValueError("scanIndices must contain one unique nonnegative MRI index per transform.")

        if type(referenceScanIndex) is not int or referenceScanIndex not in scanIndices:
            raise ValueError("referenceScanIndex must identify one of the selected scans.")

        if scanNames is None:
            scanNames = [f"MRI scan {index}" for index in scanIndices]
        elif (
            not isinstance(scanNames, (list, tuple))
            or len(scanNames) != len(scanIndices)
            or any(not isinstance(name, str) for name in scanNames)
        ):
            raise ValueError("scanNames must contain one string per selected scan.")

        records = [cls._validateTransform(transform) for transform in transforms]
        referenceFrame = records[0]["domainFrame"]
        referencePhysical = np.asarray(referenceFrame["voxelToPhysicalMM"])
        centerVoxel = (np.asarray(referenceFrame["spatialShape"], dtype=float) - 1) / 2
        center = (referencePhysical @ np.append(centerVoxel, 1.0))[:3]

        def requireSharedGrid(frame):
            """Restrict this display contract to the tested shared-grid case."""
            if frame["physicalSpaceID"] != referenceFrame["physicalSpaceID"]:
                raise ValueError("Alignment endpoints do not share a declared patient reference space.")
            if frame["spatialShape"] != referenceFrame["spatialShape"]:
                raise ValueError("This run-alignment display supports matching acquisition grids only.")
            if not np.allclose(
                frame["voxelToPhysicalMM"],
                referencePhysical,
                rtol=0,
                atol=0.0001,
            ):
                raise ValueError("Alignment endpoint geometry differs from the common acquisition grid.")

        def physicalFrame(frame):
            return cls.makeFrame(
                geometryID=frame["geometryID"],
                physicalSpaceID=frame["physicalSpaceID"],
                spatialShape=frame["spatialShape"],
                voxelToPhysicalMM=frame["voxelToPhysicalMM"],
                representation="scannerRAS",
            )

        translations = []
        rotations = []

        for record in records:
            if record["purpose"] != "sampling":
                raise ValueError("Run alignment requires reference-to-input sampling mappings.")
            if record["interpretationStatus"] != "validated":
                raise ValueError("Run alignment requires validated coordinate interpretation.")

            domain = record["domainFrame"]
            codomain = record["codomainFrame"]

            if domain["geometryID"] != referenceFrame["geometryID"]:
                raise ValueError("All run alignments must start from the same reference image geometry.")

            requireSharedGrid(domain)
            requireSharedGrid(codomain)

            physical = cls.convert(
                record,
                domainFrame=physicalFrame(domain),
                codomainFrame=physicalFrame(codomain),
            )
            matrix = np.asarray(physical["matrix"])
            linear = matrix[:3, :3]

            # Do not silently turn an affine deformation into a head-rotation
            # plot. This first run-alignment contract is explicitly rigid.
            if (
                not np.allclose(linear.T @ linear, np.eye(3), rtol=0, atol=0.0001)
                or abs(np.linalg.det(linear) - 1.0) > 0.0001
            ):
                raise ValueError("Run alignment contains scale, shear, or reflection instead of rigid motion.")

            # Remove only numerical nonorthogonality when extracting angles.
            left, _, rightTranspose = np.linalg.svd(linear)
            rotation = left @ rightTranspose

            translations.append((linear @ center + matrix[:3, 3] - center).tolist())
            rotations.append(Rotation.from_matrix(rotation).as_rotvec(degrees=True).tolist())

        referencePosition = scanIndices.index(referenceScanIndex)

        # The reference-to-itself mapping should be identity. Report a bad
        # association instead of visually forcing its plotted values to zero.
        if (
            np.max(np.abs(translations[referencePosition])) > 0.001
            or np.max(np.abs(rotations[referencePosition])) > 0.001
        ):
            raise ValueError("The selected reference scan does not have an approximately identity alignment.")

        return {
            "schemaVersion": 1,
            "kind": "runAlignmentSummary",
            "scanIndices": list(scanIndices),
            "scanNames": list(scanNames),
            "referenceScanIndex": referenceScanIndex,
            "referencePosition": referencePosition,
            "transformIDs": [record["transformID"] for record in records],
            "coordinateConvention": "patientRAS",
            "measurementPointRASMM": center.tolist(),
            "translationMM": translations,
            "rotationVectorDegrees": rotations,
            "axisLabels": [
                "Left–right (+ right)",
                "Back–front (+ toward face)",
                "Feet–head (+ toward top of head)",
            ],
            "description": (
                "One fixed alignment per run, relative to the selected common "
                "reference run. These are between-run estimates, not the "
                "per-volume movement within each run.\n\n"
                "Translation measures displacement at the common reference "
                "image's center. Rotation-vector components describe rotation "
                "about fixed patient Right, Anterior, and Superior axes. "
                "Positive rotation follows the right-hand rule. The components "
                "are not three successive Euler rotations.\n\n"
                "These plots show what registration estimated. Anatomical "
                "overlays are still needed to evaluate whether it aligned "
                "the images correctly."
            ),
        }

    ################################################################
    # Display fixed run-to-reference alignments
    ################################################################
    @classmethod
    def displayRunAlignment(cls, transforms, *, scanIndices, referenceScanIndex, scanNames=None, groupLabel=None, applicationMessage=None, fig=None):
        """Plot one geometry group's between-run translations and rotations.

        Returns a Matplotlib figure, or None after a warning.
        Does not call plt.show(), save figures, or access image payloads.

        applicationMessage:
            Optional text derived by the caller from recorded application
            provenance. When absent, the figure makes no application claim.

            Do not infer "applied" from the mere existence of transform files.

        Numeric/coordinate validation occurs before clearing a supplied figure.
        Validation failures stop with the default warning level.
        Recoverable rendering failures warn with level=1.

        Preserves selected run order. Connecting lines are visual guides,
        not claims about continuous acquisition timing.
        """
        from .pglMessages import pglMessages

        try:
            for name, value in (("groupLabel", groupLabel), ("applicationMessage", applicationMessage)):
                if value is not None and (not isinstance(value, str) or not value.strip()):
                    raise ValueError(f"{name} must be a nonblank string or None.")

            summary = cls.runAlignmentSummary(
                transforms,
                scanIndices=scanIndices,
                referenceScanIndex=referenceScanIndex,
                scanNames=scanNames,
            )

        except Exception as error:
            pglMessages.warning(f"Run-alignment display stopped: {type(error).__name__}: {error}")
            return None

        createdFigure = False
        plt = None

        try:
            import matplotlib.pyplot as plt

            if fig is None:
                fig = plt.figure(figsize=(11, 8), constrained_layout=True)
                createdFigure = True
            else:
                fig.clear()
                fig.set_layout_engine("constrained")

            axes = fig.subplots(2, 1, sharex=True)
            positions = np.arange(len(summary["scanIndices"]))
            referencePosition = summary["referencePosition"]
            colors = ("#0072B2", "#D55E00", "#009E73")
            markers = ("o", "s", "^")

            panels = (
                (
                    summary["translationMM"],
                    summary["axisLabels"],
                    "Displacement (mm)",
                    "Movement at the common reference image center",
                ),
                (
                    summary["rotationVectorDegrees"],
                    [
                        "About left–right axis",
                        "About back–front axis",
                        "About feet–head axis",
                    ],
                    "Rotation (degrees)",
                    "Rotation-vector components in fixed patient axes",
                ),
            )

            for axis, (values, labels, ylabel, heading) in zip(axes, panels):
                values = np.asarray(values)
                axis.axhline(0, color="0.55", linewidth=0.8, zorder=0)
                axis.axvspan(
                    referencePosition - 0.2,
                    referencePosition + 0.2,
                    color="0.5",
                    alpha=0.15,
                    label=f"Reference scan {referenceScanIndex}",
                )

                for component, (label, color, marker) in enumerate(zip(labels, colors, markers)):
                    axis.plot(
                        positions,
                        values[:, component],
                        color=color,
                        marker=marker,
                        linestyle="--",
                        linewidth=1,
                        markersize=5,
                        label=label,
                    )

                axis.set_ylabel(ylabel)
                axis.set_title(heading, fontsize=10, loc="left")
                axis.grid(True, alpha=0.2)
                axis.legend(loc="best", fontsize=8)

            # short labels (scan names can be long enough to squeeze the plots into a corner)
            labels = [f"scan {index}" + ("\n(reference)" if index == referenceScanIndex else "") for index in summary["scanIndices"]]
            axes[-1].set_xticks(positions)
            axes[-1].set_xticklabels(labels, rotation=0, ha="center")
            axes[-1].set_xlabel("MRI scans in selected order (zero-based session.mri.scans indices)")
            axes[-1].set_xlim(-0.5, max(0.5, len(positions) - 0.5))

            heading = "Between-run alignment"
            if groupLabel is not None: heading += f" — {groupLabel}"
            pointText = ", ".join(f"{value:.2f}" for value in summary["measurementPointRASMM"])

            statusText = (
                applicationMessage
                if applicationMessage is not None
                else "Estimates shown; image-application status is not specified."
            )
            fig.suptitle(
                f"{heading}\n"
                f"Common reference: MRI scan {referenceScanIndex}\n"
                f"Measurement point: reference image center, RAS [{pointText}] mm\n"
                f"{statusText}",
                fontsize=10,
            )
            fig.supxlabel(
                "Positive rotations follow the right-hand rule. Lines connect selected runs, not continuous time.\n"
                "Estimated movement is not proof of anatomical alignment; inspect image overlays too.",
                fontsize=8,
            )
            return fig

        except Exception as error:
            if createdFigure and plt is not None: plt.close(fig)
            pglMessages.warning(
                f"Run-alignment results are available, but plotting failed: "
                f"{type(error).__name__}: {error}",
                level=1,
            )
            return None
        
    ################################################################
    # Validate a recorded run-alignment product
    ################################################################
    @classmethod
    def validateRunAlignmentProduct(cls, record):
        """Validate the shared-grid run-alignment product without reading files.

        Checks group membership, reference associations, endpoint geometry,
        and native artifact references. Version 1 includes complete transforms.
        Version 2 reconstructs the fitted matrices when artifacts are consumed.

        Returns an independent product metadata copy.

        Cached summaries are not authoritative; summaries are recomputed from
        the recorded transforms when displayed.

        Does not establish payload availability or registration quality.
        Composition must additionally match the exact within-run motion
        product and verify its reference/source associations.
        """
        import re

        from .pglExternalTools import _copyProvenance

        record = _copyProvenance(record)
        if type(record) is not dict or record.get("kind") != "runAlignment":
            raise ValueError("Expected a runAlignment product.")

        metadata = record.get("metadata")
        artifacts = record.get("artifacts")
        if type(metadata) is not dict or type(artifacts) is not dict:
            raise ValueError("Run alignment requires metadata and artifact records.")
        version = metadata.get("schemaVersion")
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported run-alignment metadata version.")
        if metadata.get("operation") != "runReferenceAlignment" or metadata.get("backend") != "AFNI":
            raise ValueError("Unsupported run-alignment operation/backend.")

        motionID = metadata.get("withinRunMotionProductID")
        producerID = metadata.get("withinRunMotionProducerActionID")
        if not isinstance(motionID, str) or not motionID:
            raise ValueError("Run alignment must identify its input motion product.")
        if not isinstance(producerID, str) or not producerID:
            raise ValueError("Run alignment must identify its input motion execution.")
        if record.get("inputProductIDs") != [motionID]:
            raise ValueError("Run-alignment input links disagree with its motion-product association.")

        plan = metadata.get("plan")
        entries = metadata.get("scans")
        if type(plan) is not dict or type(entries) is not list or not entries:
            raise ValueError("Run alignment requires a resolved plan and scan records.")
        if plan.get("requiresExplicitOutputGrid") is not False:
            raise ValueError("This run-alignment contract supports independent matching-grid groups only.")

        plannedMotion = plan.get("withinRunMotion", {})
        if (
            plannedMotion.get("productID") != motionID
            or plannedMotion.get("producerActionID") != producerID
        ):
            raise ValueError("The alignment plan names a different input motion product.")

        groups = plan.get("alignmentGroups")
        if type(groups) is not list or not groups:
            raise ValueError("Run alignment has no reference groups.")

        def requireText(value, label):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a nonblank string.")

        def validateIdentity(identity):
            if (
                type(identity) is not dict
                or not isinstance(identity.get("sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", identity["sha256"]) is None
                or type(identity.get("size_bytes")) is not int
                or identity["size_bytes"] <= 0
            ):
                raise ValueError("Invalid recorded file identity.")

        byIndex = {}
        scanUUIDs = set()

        for entry in entries:
            if type(entry) is not dict:
                raise ValueError("Invalid run-alignment scan record.")

            index = entry.get("scanIndex")
            if type(index) is not int or index < 0 or index in byIndex:
                raise ValueError("Recorded scan indices must be unique nonnegative integers.")

            scanUUID = entry.get("scanUUID")
            requireText(scanUUID, "scanUUID")
            if scanUUID in scanUUIDs:
                raise ValueError("Run alignment contains repeated acquisition UUIDs.")
            scanUUIDs.add(scanUUID)

            requireText(entry.get("sourceStageID"), "sourceStageID")
            validateIdentity(entry.get("sourceIdentity"))

            if version == 2:
                count = entry.get("volumeCount")
                if type(count) is not int or count < 2 or "volumeIndices" in entry:
                    raise ValueError("Referenced alignment requires an original volume count.")
                entry["volumeIndices"] = list(range(count))
            volumes = entry.get("volumeIndices")
            referenceVolume = entry.get("referenceVolumeIndex")
            referenceRow = entry.get("referenceRow")
            if (
                type(volumes) is not list or not volumes
                or any(type(value) is not int or value < 0 for value in volumes)
                or len(set(volumes)) != len(volumes)
                or type(referenceVolume) is not int or referenceVolume not in volumes
                or type(referenceRow) is not int
                or referenceRow != volumes.index(referenceVolume)
            ):
                raise ValueError("Invalid run-reference volume correspondence.")

            if type(entry.get("isReference")) is not bool:
                raise ValueError("isReference must be Boolean.")

            byIndex[index] = entry

        usedScans = set()
        usedGroups = set()
        usedRoles = set()

        for group in groups:
            if type(group) is not dict:
                raise ValueError("Invalid alignment group.")

            groupIndex = group.get("groupIndex")
            members = group.get("scanIndices")
            referenceIndex = group.get("referenceScanIndex")

            if type(groupIndex) is not int or groupIndex < 0 or groupIndex in usedGroups:
                raise ValueError("Alignment group indices must be unique nonnegative integers.")
            usedGroups.add(groupIndex)

            if (
                type(members) is not list or not members
                or any(type(index) is not int for index in members)
                or len(set(members)) != len(members)
                or any(index not in byIndex for index in members)
                or usedScans.intersection(members)
                or type(referenceIndex) is not int or referenceIndex not in members
            ):
                raise ValueError("Alignment groups have missing, repeated, or invalid scan references.")

            usedScans.update(members)
            reference = byIndex[referenceIndex]
            if group.get("referenceScanUUID") != reference["scanUUID"]:
                raise ValueError("Group reference UUID disagrees with its scan record.")

            voxelTransforms = []

            for index in members:
                entry = byIndex[index]
                isReference = index == referenceIndex

                if (
                    entry.get("groupIndex") != groupIndex
                    or entry["isReference"] != isReference
                    or entry.get("commonReferenceScanIndex") != referenceIndex
                    or entry.get("commonReferenceScanUUID") != reference["scanUUID"]
                    or entry.get("commonReferenceSourceStageID") != reference["sourceStageID"]
                    or entry.get("commonReferenceVolumeIndex") != reference["referenceVolumeIndex"]
                ):
                    raise ValueError("Run alignment has inconsistent common-reference associations.")

                recordedVoxel = entry["voxelTransform"]
                if version == 2 and (type(recordedVoxel) is not dict or "matrix" in recordedVoxel):
                    raise ValueError("Referenced voxel alignment must omit the matrix.")
                # Validate the transform fields and frames with a placeholder.
                # The checked native artifact supplies the fitted values.
                voxel = cls._validateTransform(
                    recordedVoxel if version == 1 else {**recordedVoxel, "matrix": np.eye(4)},
                )
                if (
                    voxel["purpose"] != "sampling"
                    or voxel["interpretationStatus"] != "validated"
                    or voxel["domainFrame"]["representation"] != "voxelIndices"
                    or voxel["codomainFrame"]["representation"] != "voxelIndices"
                    or voxel["domainFrame"]["geometryID"] != reference["sourceStageID"]
                    or voxel["codomainFrame"]["geometryID"] != entry["sourceStageID"]
                ):
                    raise ValueError("Run alignment has inconsistent voxel sampling frames.")

                if isReference:
                    if (
                        entry.get("matricesRole") is not None
                        or entry.get("motionParametersRole") is not None
                        or entry.get("interpretation") is not None
                        or not np.allclose(voxel["matrix"], np.eye(4), rtol=0, atol=1e-10)
                    ):
                        raise ValueError("The reference scan must have an explicit identity without fabricated native files.")

                else:
                    interpretation = entry.get("interpretation")
                    if (
                        type(interpretation) is not dict
                        or interpretation.get("kind") != "AFNIRunReferenceAlignment"
                        or interpretation.get("adapter") != "pgl.AFNI.3dvolreg.crossRunSharedGrid.v1"
                        or interpretation.get("inputStageID") != entry["sourceStageID"]
                        or interpretation.get("referenceStageID") != reference["sourceStageID"]
                        or interpretation.get("inputVolume") != entry["referenceRow"]
                        or interpretation.get("referenceVolume") != reference["referenceRow"]
                    ):
                        raise ValueError("Unsupported or inconsistent AFNI alignment interpretation.")

                    if version == 1 and interpretation.get("voxelTransform") != recordedVoxel:
                        raise ValueError("Duplicate voxel-transform records disagree.")

                    recordedNative = interpretation["nativeTransform"]
                    if version == 2 and (type(recordedNative) is not dict or "matrix" in recordedNative or "voxelTransform" in interpretation):
                        raise ValueError("Referenced AFNI alignment must omit fitted matrices.")
                    native = cls._validateTransform(
                        recordedNative if version == 1 else {**recordedNative, "matrix": np.eye(4)},
                    )
                    if (
                        native["purpose"] != "sampling"
                        or native["interpretationStatus"] != "validated"
                        or native["domainFrame"]["representation"] != "toolNominal"
                        or native["codomainFrame"]["representation"] != "toolNominal"
                    ):
                        raise ValueError("Invalid native AFNI alignment convention.")

                    expected = cls.convert(
                        native,
                        domainFrame=voxel["domainFrame"],
                        codomainFrame=voxel["codomainFrame"],
                    )
                    if (
                        voxel["inputTransformIDs"] != expected["inputTransformIDs"]
                        or (version == 1 and not np.allclose(voxel["matrix"], expected["matrix"], rtol=0, atol=1e-8))
                    ):
                        raise ValueError("Voxel alignment disagrees with the native matrix conversion.")

                    for field in ("matricesRole", "motionParametersRole"):
                        role = entry.get(field)
                        requireText(role, field)
                        if role in usedRoles:
                            raise ValueError("Run-alignment artifact roles must be distinct.")
                        usedRoles.add(role)

                        artifact = artifacts.get(role)
                        if type(artifact) is not dict:
                            raise ValueError(f"Missing alignment artifact {role!r}.")
                        requireText(artifact.get("attachmentName"), "attachmentName")
                        validateIdentity(artifact)

                voxelTransforms.append(voxel)

            if version == 1:
                # Referenced transforms are validated once their artifact is read.
                cls.runAlignmentSummary(voxelTransforms, scanIndices=members, referenceScanIndex=referenceIndex)

        if usedScans != set(byIndex):
            raise ValueError("Some alignment scan records are not assigned to a group.")

        return metadata
    
    ################################################################
    # Reconstruct a run alignment from its native artifact
    ################################################################
    @classmethod
    def _resolveRunAlignmentTransform(cls, entry, rows=None):
        """Resolve one validated alignment scan, including an implicit reference identity."""
        voxel = entry["voxelTransform"]
        if entry["isReference"]:
            return {**voxel, "matrix": np.eye(4).tolist()}

        recorded = entry["interpretation"]["nativeTransform"]
        if rows is None or rows.shape != (1, 12) or not np.isfinite(rows).all():
            raise ValueError("Run alignment requires one finite 12-value native matrix row.")
        if "matrix" in recorded:
            if not np.allclose(rows.reshape(3, 4), np.asarray(recorded["matrix"])[:3], rtol=0, atol=1e-10):
                raise ValueError("Native alignment file disagrees with the interpreted matrix.")
            return voxel

        matrix = np.eye(4)
        matrix[:3] = rows.reshape(3, 4)
        linear = matrix[:3, :3]
        if not np.allclose(linear.T @ linear, np.eye(3), atol=0.0001, rtol=0) or abs(np.linalg.det(linear) - 1) > 0.0001:
            raise ValueError("Native AFNI run alignment must be a proper rigid transform.")

        converted = cls.convert({**recorded, "matrix": matrix}, domainFrame=voxel["domainFrame"], codomainFrame=voxel["codomainFrame"])
        if {key: value for key, value in converted.items() if key not in ("transformID", "matrix")} != {key: value for key, value in voxel.items() if key != "transformID"}:
            raise ValueError("Reconstructed voxel alignment differs from its recorded coordinate mapping.")
        return {**voxel, "matrix": converted["matrix"]}

    ################################################################
    # Display a recorded run-alignment product
    ################################################################
    @classmethod
    def displayRunAlignmentProduct(cls, product, *, scanIndices=None, cacheDirectory=None):
        """Return one alignment-summary figure per selected geometry group.

        Uses the product's bound session and resolves current scan positions
        by UUID, never by an obsolete recorded collection index.

        scanIndices:
            Optional current zero-based MRI indices selecting groups to show.
            Each selected group is displayed in full, including its reference.

        Verifies native matrix/parameter files before plotting.
        Identity-reference records require no fabricated file.

        Does not apply transforms, read voxel arrays, save figures, or call
        plt.show(). Does not infer application status from file existence.

        Invalid products/dependencies raise to product.display(), which warns.
        Recoverable plotting failures are handled by displayRunAlignment().
        """
        from pathlib import Path

        from .pglExternalTools import pglExternalTool

        owner = product._requireOwner()
        product._findProducingAction(owner)
        record = product.record
        metadata = cls.validateRunAlignmentProduct(record)

        if getattr(owner, "mri", None) is None:
            raise ValueError("The owning session has no MRI collection.")

        scans = list(owner.mri.scans)
        positions = {}
        for index, scan in enumerate(scans):
            positions.setdefault(scan.uuid, []).append(index)

        entries = {entry["scanIndex"]: entry for entry in metadata["scans"]}
        groups = metadata["plan"]["alignmentGroups"]

        if scanIndices is not None:
            if (
                not isinstance(scanIndices, (list, tuple)) or not scanIndices
                or any(type(index) is not int or not 0 <= index < len(scans) for index in scanIndices)
                or len(set(scanIndices)) != len(scanIndices)
            ):
                raise ValueError("scanIndices must be unique current MRI indices.")

            selectedUUIDs = {scans[index].uuid for index in scanIndices}
            availableUUIDs = {entry["scanUUID"] for entry in entries.values()}
            if selectedUUIDs - availableUUIDs:
                raise ValueError("The alignment product does not cover every selected scan.")

            groups = [
                group for group in groups
                if any(entries[index]["scanUUID"] in selectedUUIDs for index in group["scanIndices"])
            ]

        def artifactValues(role, columns):
            artifact = record["artifacts"][role]
            attachment = owner.derivedFiles.get(artifact["attachmentName"])
            expected = {key: artifact[key] for key in ("sha256", "size_bytes")}

            if attachment is None or any(attachment.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Alignment artifact {role!r} is unavailable or its identity changed.")

            path = owner.getDerivedFile(artifact["attachmentName"], cacheDirectory=cacheDirectory)
            if path is None: raise ValueError(f"Alignment artifact {role!r} could not be retrieved.")
            path = Path(path)

            if pglExternalTool._fileIdentity(path) != expected:
                raise ValueError(f"Alignment artifact {role!r} failed byte verification.")

            values = np.loadtxt(path, comments="#", ndmin=2)
            if values.shape != (1, columns) or not np.isfinite(values).all():
                raise ValueError(f"Invalid alignment artifact {role!r}.")
            return values

        prepared = []

        # Resolve and validate all selected groups before creating figures.
        for group in groups:
            groupEntries = [entries[index] for index in group["scanIndices"]]
            currentIndices = []
            transforms = []

            for entry in groupEntries:
                matches = positions.get(entry["scanUUID"], [])
                if len(matches) != 1:
                    raise ValueError("An alignment scan is absent or ambiguous in the current session.")
                currentIndices.append(matches[0])

                rows = None
                if not entry["isReference"]:
                    rows = artifactValues(entry["matricesRole"], 12)
                    artifactValues(entry["motionParametersRole"], 6)
                transforms.append(cls._resolveRunAlignmentTransform(entry, rows))

            referenceUUID = entries[group["referenceScanIndex"]]["scanUUID"]
            referenceIndex = positions[referenceUUID][0]
            names = [scans[index].name for index in currentIndices]

            cls.runAlignmentSummary(
                transforms,
                scanIndices=currentIndices,
                referenceScanIndex=referenceIndex,
                scanNames=names,
            )
            prepared.append((group, transforms, currentIndices, referenceIndex, names))

        figures = []
        for group, transforms, indices, referenceIndex, names in prepared:
            figure = cls.displayRunAlignment(
                transforms,
                scanIndices=indices,
                referenceScanIndex=referenceIndex,
                scanNames=names,
                groupLabel=f"Geometry group {group['groupIndex']}",
                applicationMessage=(
                    "Alignment estimates shown. Estimation did not modify images; "
                    "later application status is not yet resolved by this display."
                ),
            )
            if figure is not None: figures.append(figure)

        return figures
    
    ################################################################
    # Compose recorded within-run motion and between-run alignment
    ################################################################
    @classmethod
    def composeRunMotion(cls, motionProduct, alignmentProduct, *, readMatrices=None, readAlignmentMatrices=None):
        """Prepare composite sampling maps from explicitly matched products.

        Both arguments are product-record dictionaries.
        Referenced products require their matrix reader to supply verified native rows.

        Verifies:
            Exact input motion product and producing execution.
            Scan UUID, source stage, content identity, and volume correspondence.
            Recorded within-run and common-reference volumes.
            Compatible endpoint geometry and sampling conventions.

        Initial support:
            Within-run rigid motion plus fixed shared-grid run alignment.
            Each output retains its own acquisition grid.
            Grids may differ only by small numerical geometry roundoff.

        Sampling order:
            Original output-grid voxel
                -> common reference voxel
                -> this run's reference voxel
                -> this run's original input voxel.

        For exactly matching grids:
            composite = withinRun @ runAlignment

        Explicit coordinate bridges connect separately recorded descriptions
        of the same source grid. They do not estimate another registration.

        Returns a portable application plan. All intermediate transforms
        referenced by generated lineage are retained in derivedTransforms.
        Original transforms remain in the explicitly linked input products.

        The caller supplies verified rows for referenced motion. This helper
        does not resample images, publish products, or modify history.

        Staged records are permitted for immediate application within their
        producing action. This helper does not commit an action's products.
        """
        from copy import deepcopy

        from .pglExternalTools import _copyProvenance

        motionProduct = _copyProvenance(motionProduct)
        alignmentProduct = _copyProvenance(alignmentProduct)

        motionByScan = cls.validateMotionProduct(motionProduct)
        version = motionProduct["metadata"]["schemaVersion"]
        if version < 2:
            raise ValueError("Composition requires interpreted motion.")
        if version == 3 and not callable(readMatrices):
            raise ValueError("Composition of referenced motion requires a verified matrix reader.")

        alignment = cls.validateRunAlignmentProduct(alignmentProduct)
        if alignment["schemaVersion"] == 2 and not callable(readAlignmentMatrices):
            raise ValueError("Composition of referenced alignment requires a verified matrix reader.")

        for record, label in (
            (motionProduct, "motion"),
            (alignmentProduct, "run alignment"),
        ):
            cls._text(record.get("productID"), f"{label} productID")
            cls._text(record.get("producerActionID"), f"{label} producerActionID")

        if (
            alignment["withinRunMotionProductID"] != motionProduct["productID"]
            or alignment["withinRunMotionProducerActionID"] != motionProduct["producerActionID"]
        ):
            raise ValueError(
                "Run alignment was not estimated from this exact motion product "
                "and producing execution. Supply the recorded input product."
            )

        entries = alignment["scans"]
        alignmentByScan = {entry["scanUUID"]: entry for entry in entries}
        geometryToleranceMM = 0.001

        def requireMatchingGrid(left, right):
            """Check grid locations without changing either recorded geometry."""
            if left["spatialShape"] != right["spatialShape"]:
                raise ValueError("Composite application requires matching spatial dimensions.")

            shape = left["spatialShape"]
            corners = np.array([
                [x, y, z, 1.0]
                for x in (0, shape[0] - 1)
                for y in (0, shape[1] - 1)
                for z in (0, shape[2] - 1)
            ]).T
            difference = (
                np.asarray(left["voxelToPhysicalMM"], dtype=float)
                - np.asarray(right["voxelToPhysicalMM"], dtype=float)
            )
            error = float(np.linalg.norm((difference @ corners)[:3], axis=0).max())

            if error > geometryToleranceMM:
                raise ValueError(
                    f"Acquisition grids differ by up to {error:.6g} mm. "
                    "Cross-grid application is not supported by this adapter."
                )

        def sameSourceBridge(sourceFrame, targetFrame):
            """Connect coordinate descriptions of the same identified source.

            The source-stage identity and physical geometry must agree.
            Different physicalSpaceID labels are permitted only here, where
            the product associations establish that both describe the same
            acquisition/source stage.
            """
            sourceFrame = cls._validateFrame(sourceFrame)
            targetFrame = cls._validateFrame(targetFrame)

            if sourceFrame["geometryID"] != targetFrame["geometryID"]:
                raise ValueError("A same-source bridge requires matching geometry IDs.")

            if sourceFrame["spatialShape"] != targetFrame["spatialShape"]:
                raise ValueError("Conflicting dimensions for the same source stage.")

            if not np.allclose(
                sourceFrame["voxelToPhysicalMM"],
                targetFrame["voxelToPhysicalMM"],
                rtol=0,
                atol=1e-8,
            ):
                raise ValueError("Conflicting physical geometry for the same source stage.")

            matrix = (
                np.asarray(targetFrame["voxelToFrame"], dtype=float)
                @ np.linalg.inv(np.asarray(sourceFrame["voxelToFrame"], dtype=float))
            )
            return cls.makeTransform(
                matrix,
                domainFrame=sourceFrame,
                codomainFrame=targetFrame,
                purpose="sampling",
                interpretationStatus="validated",
                adapter="pgl.sameSourceCoordinateBridge.v1",
            )

        # Verify all scientific associations before constructing the plan.
        for entry in entries:
            scanUUID = entry["scanUUID"]
            motion = motionByScan.get(scanUUID)

            if motion is None:
                raise ValueError(f"Motion product does not cover alignment scan {scanUUID!r}.")

            for field in (
                "sourceStageID", "sourceIdentity",
                "volumeIndices", "referenceVolumeIndex",
            ):
                if entry[field] != motion[field]:
                    raise ValueError(f"Run alignment disagrees with within-run motion: {field}.")

            expectedRow = motion["volumeIndices"].index(motion["referenceVolumeIndex"])
            if entry["referenceRow"] != expectedRow:
                raise ValueError("Run-alignment reference row disagrees with motion volume ordering.")

            referenceUUID = entry["commonReferenceScanUUID"]
            referenceMotion = motionByScan.get(referenceUUID)
            referenceAlignment = alignmentByScan.get(referenceUUID)

            if referenceMotion is None or referenceAlignment is None:
                raise ValueError("The common reference is missing from the input products.")

            if (
                not referenceAlignment["isReference"]
                or referenceAlignment["groupIndex"] != entry["groupIndex"]
            ):
                raise ValueError("The common reference is not this group's identity-reference record.")

            if (
                entry["commonReferenceSourceStageID"] != referenceMotion["sourceStageID"]
                or entry["commonReferenceVolumeIndex"] != referenceMotion["referenceVolumeIndex"]
            ):
                raise ValueError("The common reference stage/volume disagrees with within-run motion.")

        results = []

        for entry in entries:
            scanUUID = entry["scanUUID"]
            motion = motionByScan[scanUUID]
            interpretation = motion["interpretation"]
            if version == 3:
                interpretation = cls._resolveMotionInterpretation(motionProduct, motion, readMatrices(motion))

            withinFrame = cls._validateFrame(interpretation["voxelFrame"])
            if alignment["schemaVersion"] == 2:
                rows = None if entry["isReference"] else readAlignmentMatrices(entry)
                runTransform = cls._resolveRunAlignmentTransform(entry, rows)
            else:
                runTransform = cls._validateTransform(entry["voxelTransform"])
            commonFrame = runTransform["domainFrame"]
            runFrame = runTransform["codomainFrame"]
            referenceMotion = motionByScan[entry["commonReferenceScanUUID"]]
            referenceWithinFrame = cls._validateFrame(
                referenceMotion["interpretation"]["voxelFrame"]
            )

            if any(
                frame["representation"] != "voxelIndices"
                for frame in (withinFrame, runFrame, commonFrame, referenceWithinFrame)
            ):
                raise ValueError("Composite application requires interpreted voxel sampling maps.")

            if (
                runFrame["geometryID"] != motion["sourceStageID"]
                or commonFrame["geometryID"] != referenceMotion["sourceStageID"]
            ):
                raise ValueError("Run-alignment endpoint stages disagree with the motion product.")

            # Verify both representations of the common reference describe
            # the exact same source geometry, even though their space labels
            # were assigned by different producing executions.
            if (
                commonFrame["spatialShape"] != referenceWithinFrame["spatialShape"]
                or not np.allclose(
                    commonFrame["voxelToPhysicalMM"],
                    referenceWithinFrame["voxelToPhysicalMM"],
                    rtol=0,
                    atol=1e-8,
                )
            ):
                raise ValueError("Common-reference geometry differs between the input products.")

            requireMatchingGrid(commonFrame, runFrame)

            # The output remains this run's own acquisition grid. Give its
            # group-coordinate description an explicit frame definition.
            outputFrame = cls.makeFrame(
                geometryID=withinFrame["geometryID"],
                physicalSpaceID=commonFrame["physicalSpaceID"],
                spatialShape=withinFrame["spatialShape"],
                voxelToPhysicalMM=withinFrame["voxelToPhysicalMM"],
                representation="voxelIndices",
            )
            requireMatchingGrid(outputFrame, commonFrame)

            originalToOutput = sameSourceBridge(withinFrame, outputFrame)
            runToWithin = sameSourceBridge(runFrame, withinFrame)

            # Preserve tiny grid differences explicitly instead of replacing
            # an acquisition header or silently assuming identical coordinates.
            outputToCommon = cls.makeTransform(
                np.linalg.inv(np.asarray(commonFrame["voxelToPhysicalMM"], dtype=float))
                @ np.asarray(outputFrame["voxelToPhysicalMM"], dtype=float),
                domainFrame=outputFrame,
                codomainFrame=commonFrame,
                purpose="sampling",
                interpretationStatus="validated",
                adapter="pgl.sharedAcquisitionGridBridge.v1",
            )

            # compose(first, second) applies first THEN second.
            originalToCommon = cls.compose(originalToOutput, outputToCommon)
            originalToRun = cls.compose(originalToCommon, runTransform)
            originalToWithin = cls.compose(originalToRun, runToWithin)

            derivedTransforms = [
                originalToOutput,
                outputToCommon,
                runToWithin,
                originalToCommon,
                originalToRun,
                originalToWithin,
            ]
            composites = []

            for rowIndex, withinTransform in enumerate(interpretation["voxelTransforms"]):
                withinTransform = cls._validateTransform(withinTransform)
                final = cls.compose(originalToWithin, withinTransform)

                if (
                    final["domainFrame"] != withinFrame
                    or final["codomainFrame"] != withinFrame
                ):
                    raise ValueError("Composite endpoints do not describe the original acquisition grid.")

                derivedTransforms.append(final)
                composites.append({
                    "rowIndex": rowIndex,
                    "originalVolumeIndex": motion["volumeIndices"][rowIndex],
                    "withinRunTransformID": withinTransform["transformID"],
                    "runAlignmentTransformID": runTransform["transformID"],
                    "transform": final,
                })

            # Every generated lineage reference must resolve either to another
            # retained derived transform or to an explicit input transform.
            inputTransformIDs = {
                runTransform["transformID"],
                *(
                    transform["transformID"]
                    for transform in interpretation["voxelTransforms"]
                ),
            }
            generatedIDs = [transform["transformID"] for transform in derivedTransforms]

            if len(set(generatedIDs)) != len(generatedIDs):
                raise ValueError("Generated transform identities are not unique.")

            knownIDs = inputTransformIDs | set(generatedIDs)
            for transform in derivedTransforms:
                if set(transform["inputTransformIDs"]) - knownIDs:
                    raise ValueError("Composite lineage refers to a missing transform.")

            results.append({
                "scanUUID": scanUUID,
                "recordedScanIndex": entry["scanIndex"],
                "groupIndex": entry["groupIndex"],
                "sourceStageID": motion["sourceStageID"],
                "sourceIdentity": deepcopy(motion["sourceIdentity"]),
                "volumeIndices": list(motion["volumeIndices"]),
                "withinRunReferenceVolumeIndex": motion["referenceVolumeIndex"],
                "commonReferenceScanUUID": entry["commonReferenceScanUUID"],
                "commonReferenceVolumeIndex": entry["commonReferenceVolumeIndex"],
                "outputFrame": withinFrame,
                "inputTransformIDs": sorted(inputTransformIDs),
                "runAlignmentTransform": runTransform,
                "derivedTransforms": derivedTransforms,
                "composites": composites,
            })

        return {
            "schemaVersion": 1,
            "kind": "withinAndBetweenRunMotionApplicationPlan",
            "motionProductID": motionProduct["productID"],
            "motionProducerActionID": motionProduct["producerActionID"],
            "alignmentProductID": alignmentProduct["productID"],
            "alignmentProducerActionID": alignmentProduct["producerActionID"],
            "gridToleranceMM": geometryToleranceMM,
            "outputGrid": "eachOriginalAcquisition",
            "scans": results,
            "description": (
                "For each voxel on a run's original acquisition grid, locate "
                "the corresponding common-reference position, then the run's "
                "reference position, then the original input-volume sampling "
                "position. Apply this composite once to the original source. "
                "No already-corrected image is used as input."
            ),
        }
        
################################################################
#    pglMRIData.py
#    purpose: MRI image tensors and matrix views
################################################################
class pglMRIData:
    """Construct and inspect MRI matrices using existing PGL storage.

    Stored representation:
        xarray.DataArray with dimensions (x, y, z, volume).

    Analysis representation:
        xarray.DataArray with dimensions (voxel, volume).

    Voxel flattening uses C order: z varies fastest, then y, then x.
    Dimensions describe array axes, not anatomical directions.

    These helpers do not select current stages, attach session products,
    publish database records, or delete storage.

    Ordinary pglDataMatrix objects are used so existing Zarr/database
    persistence remains authoritative.
    """

    contract = "pgl.mri.image.v1"

    @classmethod
    def fromNifti(cls, filename, *, scanUUID, sourceStageID, volumeIndices=None, name=None):
        """Construct a lazy MRI tensor from an explicitly resolved NIfTI.

        filename:
            Existing local source selected by the image-source resolver.

        scanUUID:
            Acquisition identity associated with this image.

        sourceStageID:
            Exact scientific source stage, not a filename or display name.

        volumeIndices:
            Original acquisition indices in stored volume order.
            None is permitted only for an acquisition stage.

        Reads image/header metadata, not voxel arrays. Deferred reads apply
        NIfTI scaling and convert values to float32. A three-dimensional
        image (an anatomy, say) is one volume.

        The source file must remain unchanged and available while readers
        depend on it. Source-byte verification belongs to the resolver.

        Does not attach the result to a session or write Zarr data.
        """
        from pathlib import Path

        import dask.array as da
        import nibabel as nib
        import xarray as xr

        from .pglMRI import pglMRIScan, pglMRINiftiMetadata

        for label, value in (("scanUUID", scanUUID), ("sourceStageID", sourceStageID)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a nonblank string.")

        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("name must be a nonblank string or None.")

        path = Path(filename).expanduser().absolute()
        if not path.is_file() or not path.name.lower().endswith((".nii", ".nii.gz")):
            raise ValueError("MRI import requires an existing local .nii or .nii.gz file.")

        image = nib.load(str(path), mmap=True)
        if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
            raise TypeError("MRI import requires a single-file NIfTI image.")
        # a three-dimensional image (e.g. an anatomy) is one volume
        shape = tuple(int(size) for size in image.shape)
        single = len(shape) == 3
        if single: shape += (1,)
        if len(shape) != 4 or any(size <= 0 for size in shape):
            raise ValueError(f"MRI import requires a nonempty three- or four-dimensional image, not one of shape {tuple(image.shape)}.")
        if np.dtype(image.get_data_dtype()).kind not in "iuf":
            raise TypeError("MRI import supports real integer and floating-point values.")

        count = shape[3]

        if volumeIndices is None:
            if sourceStageID != f"acquisition:{scanUUID}":
                raise ValueError("Derived sources require explicit original-volume indices.")
            volumeIndices = list(range(count))
        else:
            volumeIndices = list(volumeIndices)

        if (
            len(volumeIndices) != count
            or any(type(index) is not int or index < 0 for index in volumeIndices)
            or len(set(volumeIndices)) != count
        ):
            raise ValueError("Supply one unique nonnegative original-volume index per stored volume.")

        affine = np.asarray(image.affine, dtype=float)
        if affine.shape != (4, 4) or not np.isfinite(affine).all():
            raise ValueError("The selected image must have a finite 4x4 affine.")

        # Reuse the existing header-summary implementation. This temporary
        # wrapper inspects the supplied image; it does not reopen the source.
        headerScan = pglMRIScan()
        headerScan._data = image
        summary = headerScan.getScanSummary(readHeaders=False)

        # One volume per source-read task. A lock protects proxy reads, and
        # explicit meta prevents Dask from probing scientific array values.
        # asarray=True applies NiBabel proxy scaling before float32 conversion.
        values = da.from_array(
            image.dataobj,
            chunks=shape[:3] if single else (*shape[:3], 1),
            name=False,
            lock=True,
            asarray=True,
            fancy=False,
            meta=np.empty((0,) * len(image.shape), dtype=image.get_data_dtype()),
        ).astype(np.float32)
        if single: values = values[..., np.newaxis]

        metadata = {
            "contract": cls.contract,
            "scanUUID": scanUUID,
            "sourceStageID": sourceStageID,
            "spatialShape": [int(size) for size in image.shape[:3]],
            "volumeIndices": volumeIndices,
            "voxelOrder": "C",
            # The source file's own affine, kept to check that later reads use the same bytes; a scan's position is
            # pglMRIScan.getTransforms() (which an alignment's sform changes), never this.
            "affine": affine.tolist(),
            "spatialUnits": summary["spatialUnits"],
            "trSeconds": summary["trSeconds"],
            "intensityScaling": "NIfTI scaling applied to array values",
            "nifti": pglMRINiftiMetadata.fromData(image),
        }

        data = xr.DataArray(
            values,
            dims=("x", "y", "z", "volume"),
            name="image",
            attrs={"pglMRI": metadata},
        )
        matrix = pglDataMatrix(data, name=name or f"mri.{scanUUID}")
        matrix.provenance = {
            "operation": "importNifti",
            "scanUUID": scanUUID,
            "sourceStageID": sourceStageID,
            "outputDtype": "float32",
        }

        cls.validate(matrix)
        return matrix

    @classmethod
    def validate(cls, matrix):
        """Validate MRI structure and metadata without computing array values.

        Returns the image DataArray.

        This checks the representation, not voxel finiteness, anatomical
        alignment, source integrity, or correctness of volume correspondence.
        """
        import math

        import xarray as xr

        if not isinstance(matrix, pglDataMatrix):
            raise TypeError("Expected a pglDataMatrix.")

        data = matrix.requireData()
        if not isinstance(data, xr.DataArray):
            raise TypeError("An MRI image matrix must contain an xarray.DataArray.")
        if tuple(data.dims) != ("x", "y", "z", "volume"):
            raise ValueError("MRI image dimensions must be (x, y, z, volume).")
        if any(size <= 0 for size in data.shape):
            raise ValueError("MRI image dimensions must be nonempty.")
        if np.dtype(data.dtype).kind not in "iuf":
            raise TypeError("MRI image values must be real numerical data.")

        metadata = data.attrs.get("pglMRI")
        if not isinstance(metadata, dict) or metadata.get("contract") != cls.contract:
            raise ValueError("Missing or unsupported MRI image metadata.")

        for field in ("scanUUID", "sourceStageID"):
            value = metadata.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"MRI metadata requires {field}.")

        if metadata.get("spatialShape") != list(data.shape[:3]):
            raise ValueError("MRI spatialShape disagrees with the stored array.")
        if metadata.get("voxelOrder") != "C":
            raise ValueError("Unsupported MRI voxel flattening order.")

        indices = metadata.get("volumeIndices")
        if (
            type(indices) is not list
            or len(indices) != data.shape[3]
            or any(type(index) is not int or index < 0 for index in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("MRI volumeIndices must identify every stored volume uniquely.")

        affine = np.asarray(metadata.get("affine"), dtype=float)
        if affine.shape != (4, 4) or not np.isfinite(affine).all():
            raise ValueError("MRI affine must be finite and 4x4.")
        if not np.allclose(affine[3], [0, 0, 0, 1], rtol=0, atol=1e-10):
            raise ValueError("MRI affine must have a homogeneous last row.")
        try:
            np.linalg.inv(affine[:3, :3])
        except np.linalg.LinAlgError:
            raise ValueError("MRI affine must have an invertible spatial mapping.") from None

        if metadata.get("spatialUnits") not in ("unknown", "m", "mm", "um"):
            raise ValueError("Unsupported MRI spatial units.")

        trSeconds = metadata.get("trSeconds")
        if trSeconds is not None and (
            type(trSeconds) not in (int, float)
            or not math.isfinite(trSeconds)
            or trSeconds <= 0
        ):
            raise ValueError("MRI trSeconds must be positive and finite, or None.")

        return data

    @classmethod
    def getDataMatrix(cls, matrix, *, lazy=True):
        """Return a (voxel, volume) analysis view without changing its owner.

        Default:
            Preserve lazy backing and do not read scientific values.

        lazy=False:
            Compute an independent analysis result and reject nonfinite values.
            Does not replace the stored image tensor.

        Voxel index:
            ((x * ny) + y) * nz + z

        The returned xarray object is a view, not a separately owned PGL
        product. Keep its source matrix open for deferred reads.
        """
        from copy import deepcopy

        import xarray as xr

        if type(lazy) is not bool:
            raise TypeError("lazy must be Boolean.")

        data = cls.validate(matrix)
        metadata = deepcopy(data.attrs["pglMRI"])
        voxelCount = int(np.prod(data.shape[:3], dtype=np.int64))
        values = data.data.reshape((voxelCount, data.shape[3]))

        result = xr.DataArray(
            values,
            dims=("voxel", "volume"),
            name="image",
            coords={
                "originalVolumeIndex": (
                    "volume",
                    np.asarray(metadata["volumeIndices"], dtype=np.int64),
                ),
            },
            attrs={"pglMRI": metadata},
        )

        if not lazy:
            result = result.compute()
            if not np.isfinite(result.data).all():
                raise ValueError("Selected MRI data contains nonfinite values.")

        return result
    
    @staticmethod
    def _resolveImageStage(scanUUID, stages, *, stageID=None):
        """Resolve one explicit, unbranched acquisition replacement chain.

        stages:
            List of stage records already selected from successful, committed
            action products. The caller must verify their producer identities.

            Each record contains exactly:
                scanUUID
                stageID
                matrixName
                inputStageID
                replacesStageID

        inputStageID:
            Scientific image input used to generate this stage.

        replacesStageID:
            Previous current stage displaced by this result.

        Those links can differ. For example, a combined motion correction can
        read the acquisition while replacing a prior corrected result.

        stageID:
            None selects the unique current stage.
            An explicit acquisition or historical stage selects that version.

        Returns:
            None for the original acquisition.
            An independent stage dictionary for a derived image.

        Validates the selected scan's complete chain before selection.
        Missing predecessors, cycles, disconnected records, and competing
        replacements raise. Scientific inputs must be earlier chain stages
        or the original acquisition.

        Does not inspect payload availability, open arrays, mutate records,
        choose by timestamps, publish stages, or delete intermediates.

        Historical stages remain in the chain after their payloads are
        released. Payload availability is checked separately at data access.
        """
        from copy import deepcopy

        def requireText(value, label):
            if (
                not isinstance(value, str) or not value.strip()
                or any(character in value for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError(f"{label} must be a nonblank string without NUL or newlines.")

        requireText(scanUUID, "scanUUID")
        if stageID is not None: requireText(stageID, "stageID")
        if type(stages) is not list:
            raise TypeError("stages must be a list.")

        acquisitionID = f"acquisition:{scanUUID}"
        expectedFields = {
            "scanUUID", "stageID", "matrixName",
            "inputStageID", "replacesStageID",
        }
        byID = {}
        allIDs = set()

        for record in stages:
            if type(record) is not dict or set(record) != expectedFields:
                raise ValueError("Invalid image-stage record fields.")

            for field in expectedFields:
                requireText(record[field], field)

            identifier = record["stageID"]
            if identifier.startswith("acquisition:"):
                raise ValueError("Derived stages must not use acquisition stage identities.")
            if identifier in allIDs:
                raise ValueError(f"Repeated image-stage identity: {identifier!r}.")
            allIDs.add(identifier)

            if record["scanUUID"] != scanUUID: continue
            byID[identifier] = record

        # Every predecessor must belong to this scan or be its acquisition.
        # A replacement cannot silently cross scan identities.
        successors = {}

        for identifier, record in byID.items():
            previousID = record["replacesStageID"]

            if previousID != acquisitionID and previousID not in byID:
                raise ValueError(f"Stage {identifier!r} has an unavailable replacement predecessor.")
            if previousID == identifier:
                raise ValueError("An image stage cannot replace itself.")
            if previousID in successors:
                raise ValueError(
                    f"Competing image replacements for {previousID!r}. "
                    "Resolve the branch explicitly before selecting current data."
                )

            successors[previousID] = identifier

        # Walk from the acquisition; every record must belong to this chain.
        # This rejects disconnected cycles as well as ordinary dangling links.
        visited = set()
        ancestors = {acquisitionID}
        currentID = acquisitionID

        while currentID in successors:
            nextID = successors[currentID]
            if nextID in visited:
                raise ValueError("Image replacement chain contains a cycle.")

            record = byID[nextID]
            if record["inputStageID"] not in ancestors:
                raise ValueError(
                    f"Stage {nextID!r} does not identify an earlier stage "
                    "of this acquisition as its scientific input."
                )

            visited.add(nextID)
            ancestors.add(nextID)
            currentID = nextID

        if visited != set(byID):
            raise ValueError("Image replacement records contain a disconnected or cyclic chain.")

        selectedID = currentID if stageID is None else stageID

        if selectedID == acquisitionID:
            return None
        if selectedID not in byID:
            raise ValueError(f"Requested image stage {selectedID!r} is unavailable for this scan.")

        return deepcopy(byID[selectedID])
    
    @staticmethod
    def prepareVolumeSource(filename, *, cacheDirectory):
        """Prepare a local NIfTI for efficient repeated volume reads.

        .nii:
            Return the existing source path without copying.

        .nii.gz:
            Stream decompressed bytes into a fresh local working directory.
            Read through gzip EOF to validate its checksum/trailer.
            Verify that the output header matches the compressed source.
            Publish the completed .nii by renaming its private staging file.

        Returns:
            Path to an uncompressed .nii suitable for NiBabel memory mapping.

        Does not load voxel arrays, apply NIfTI scaling, resample images, or
        modify acquisition bindings/provenance.

        Source identity verification remains the caller's responsibility.
        The acquisition must remain unchanged throughout processing.

        Progress reports compressed input bytes consumed, not output volume
        count. Text messages are also captured by the action console logger.

        Each compressed-source call creates a new working copy. Reuse and
        automatic eviction are deliberately not inferred from filenames.
        Successful files remain available for dependent readers. Failed
        preparation removes its own private directory only.
        """
        import gzip
        import os
        import shutil
        import tempfile
        import time
        from pathlib import Path

        from .pglProgress import pglProgress

        sourcePath = Path(filename).expanduser().absolute()
        if not sourcePath.is_file():
            raise FileNotFoundError(f"NIfTI source is unavailable: {sourcePath}")

        lowerName = sourcePath.name.lower()
        if lowerName.endswith(".nii"):
            return sourcePath
        if not lowerName.endswith(".nii.gz"):
            raise ValueError("Volume preparation requires a .nii or .nii.gz source.")

        cacheText = os.fspath(cacheDirectory)
        if (
            not isinstance(cacheText, str) or not cacheText.strip()
            or "://" in cacheText or "::" in cacheText
            or any(character in cacheText for character in ("\x00", "\n", "\r"))
        ):
            raise ValueError("cacheDirectory must be an ordinary local path.")

        # Header-only interpretation; preserve original encoded fields,
        # including dtype, scaling, geometry, extensions, and voxel offset.
        sourceHeader = pglMRINiftiMetadata.read(sourcePath)

        cacheRoot = Path(cacheText).expanduser().absolute() / "mriVolumeSources"
        cacheRoot.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="source-", dir=cacheRoot))
        stagedPath = directory / "image.nii.partial"
        outputPath = directory / "image.nii"

        started = time.monotonic()
        lastTextUpdate = started
        lastBarUpdate = started
        outputBytes = 0

        statusOutput(f"Preparing memory-mapped volume source: {sourcePath}", flush=True)
        statusOutput(f"  Uncompressed working copy: {outputPath}", flush=True)

        try:
            with sourcePath.open("rb") as compressed:
                before = os.fstat(compressed.fileno())
                compressedSize = before.st_size

                with pglProgress("Decompressing MRI acquisition once") as progress:
                    progress(0, "Streaming gzip bytes to an uncompressed working file")

                    with gzip.GzipFile(fileobj=compressed, mode="rb") as incoming:
                        with stagedPath.open("xb") as outgoing:
                            while True:
                                block = incoming.read(4 * 1024 * 1024)
                                if not block: break

                                if outgoing.write(block) != len(block):
                                    raise OSError("Incomplete uncompressed MRI write.")
                                outputBytes += len(block)

                                now = time.monotonic()
                                consumed = compressed.tell()

                                if now - lastBarUpdate >= 0.5:
                                    # Reserve completion for checksum, flush,
                                    # source-change checks, and header validation.
                                    fraction = 0.95 * consumed / max(compressedSize, 1)
                                    progress(
                                        min(fraction, 0.95),
                                        f"Input {consumed / (1024 ** 2):,.1f} / "
                                        f"{compressedSize / (1024 ** 2):,.1f} MiB; "
                                        f"output {outputBytes / (1024 ** 2):,.1f} MiB",
                                    )
                                    lastBarUpdate = now

                                if now - lastTextUpdate >= 10:
                                    statusOutput(
                                        f"  Decompression: input "
                                        f"{consumed / (1024 ** 2):,.1f} / "
                                        f"{compressedSize / (1024 ** 2):,.1f} MiB; "
                                        f"output {outputBytes / (1024 ** 2):,.1f} MiB; "
                                        f"{now - started:,.1f}s elapsed",
                                        flush=True,
                                    )
                                    lastTextUpdate = now

                            outgoing.flush()
                            os.fsync(outgoing.fileno())

                    after = os.fstat(compressed.fileno())
                    if (
                        after.st_size != before.st_size
                        or after.st_mtime_ns != before.st_mtime_ns
                    ):
                        raise ValueError("Compressed acquisition changed during preparation.")

                    if outputBytes == 0 or stagedPath.stat().st_size != outputBytes:
                        raise ValueError("Uncompressed MRI has an invalid output size.")

                    # The directory is private and uniquely created by this call.
                    stagedPath.rename(outputPath)
                    progress(0.97, "Validating the uncompressed NIfTI header")

                    if pglMRINiftiMetadata.read(outputPath) != sourceHeader:
                        raise ValueError("Decompression changed the NIfTI header representation.")

                    progress.finish("Uncompressed volume source ready")

            statusOutput(
                f"Volume source ready: {outputBytes / (1024 ** 2):,.1f} MiB "
                f"in {time.monotonic() - started:,.1f}s",
                flush=True,
            )
            return outputPath

        except BaseException:
            # Delete only this call's private, incomplete preparation.
            # Never remove acquisition sources or an existing cache directory.
            shutil.rmtree(directory, ignore_errors=True)
            raise


################################################################################
# FreeSurfer surfaces: vertices in scanner space and their outlines on slices
################################################################################
class pglMRISurface:
    """A FreeSurfer surface (such as lh.white or rh.pial) as triangles in scanner coordinates.

    FreeSurfer stores surface vertices in tkregister RAS; scanner RAS is
    vox2ras · inv(vox2ras-tkr) · tkrRAS, with both matrices from the subject's
    orig.mgz (FreeSurfer's CoordinateSystems page). Scanner RAS is shared with
    the anatomy the surfaces were built from, so a scan aligned to that
    anatomy (its sform) can show the surface outlines on its own slices.

    vertices:
        (n, 3) vertex positions in scanner RAS millimeters.
    faces:
        (m, 3) zero-based vertex indices of each triangle.
    curvature:
        Optional (n,) curvature of each vertex (FreeSurfer's ?h.curv:
        positive in sulci), for shading the surface in 3D.
    """
    # FreeSurfer's colors for its surfaces (as Freeview draws them): the white matter surface yellow, the pial surface red
    COLORS = {"white": "#ffd400", "pial": "#ff2a2a"}
    # how many voxel grids (worldToVoxel matrices) the vertices are kept in, with their per-axis triangle extents (sliceSegments)
    GRID_CACHE = 4

    def __init__(self, vertices, faces, *, name=None, curvature=None):
        from collections import OrderedDict
        import numpy as np

        self.vertices = np.asarray(vertices, dtype=float)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.name = name
        self.curvature = None if curvature is None else np.asarray(curvature, dtype=np.float32)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("A surface needs (n, 3) vertices and (m, 3) faces.")
        if self.curvature is not None and self.curvature.shape != (len(self.vertices),): raise ValueError("A surface's curvature needs one value per vertex.")
        self._grids = OrderedDict()

    # ========================================================================
    @staticmethod
    def atDepth(white, pial, depth):
        """Vertex positions at depth through the cortex: 0 the white matter surface, 1 the pial surface, 0.5 halfway (a mid-cortical
        surface). white and pial are the matching (n, 3) vertices of one hemisphere's white and pial surfaces (FreeSurfer numbers their
        vertices alike, so a vertex moves straight from one to the other); returns (n, 3). The one way PGL places points through the cortex."""
        import numpy as np

        white, pial = np.asarray(white, dtype=float), np.asarray(pial, dtype=float)
        return white + float(depth) * (pial - white)

    # ========================================================================
    @classmethod
    def load(cls, surfaceFile, tkr2scanner, *, name=None, curvatureFile=None):
        """Read a FreeSurfer surface file and place its vertices in scanner RAS with the tkr2scanner matrix (pglMRI.getTransform("tkr2canonical") for the canonical anatomy's).
        curvatureFile: optionally, its curvature (e.g. surf/lh.curv, which serves both lh.white and lh.pial)."""
        import nibabel as nib
        import numpy as np

        vertices, faces = nib.freesurfer.read_geometry(str(surfaceFile))
        matrix = np.asarray(tkr2scanner, dtype=float)
        vertices = vertices @ matrix[:3, :3].T + matrix[:3, 3]
        curvature = nib.freesurfer.read_morph_data(str(curvatureFile)) if curvatureFile is not None else None
        if curvature is not None and len(curvature) != len(vertices): curvature = None
        return cls(vertices, faces, name=name, curvature=curvature)

    # ========================================================================
    def voxelVertices(self, worldToVoxel):
        """The vertices in a voxel grid's coordinates: (n, 3), through the 4x4 worldToVoxel (scanner RAS to voxels), kept for the last few grids."""
        return self._grid(worldToVoxel)["voxels"]

    # ========================================================================
    def _grid(self, worldToVoxel):
        """The cached vertices in a voxel grid (voxels) and each axis's triangle extents ({axis: _axisExtents}), for the last GRID_CACHE grids."""
        import numpy as np

        matrix = np.asarray(worldToVoxel, dtype=float)
        key = matrix.tobytes()
        grid = self._grids.get(key)
        if grid is None:
            grid = self._grids[key] = {"voxels": self.vertices @ matrix[:3, :3].T + matrix[:3, 3], "axes": {}}
            while len(self._grids) > self.GRID_CACHE: self._grids.popitem(last=False)
        else:
            self._grids.move_to_end(key)
        return grid

    # ========================================================================
    def _axisExtents(self, grid, axis):
        """Each triangle's lowest and highest voxel coordinate along axis, sorted by the lowest: (order, lows, highs, the largest extent).
        A slice then finds the triangles it cuts with two binary searches, instead of testing every triangle."""
        import numpy as np

        extents = grid["axes"].get(axis)
        if extents is None:
            corners = grid["voxels"][:, axis][self.faces]
            low, high = corners.min(axis=1), corners.max(axis=1)
            order = np.argsort(low, kind="stable")
            extents = grid["axes"][axis] = (order, low[order], high[order], float((high - low).max()) if len(low) else 0.0)
        return extents

    # ========================================================================
    def sliceSegments(self, worldToVoxel, axis, position, *, nearestVertices=False):
        """The outline of the surface on one slice of a voxel grid.

        worldToVoxel:
            4x4 matrix from scanner RAS millimeters to the grid's voxel
            coordinates (the inverse of its sform, or qform).
        axis, position:
            The slice is the plane where voxel coordinate axis (0, 1 or 2)
            equals position.
        nearestVertices:
            Also return, for each segment end, the vertex nearer it of the
            triangle edge it lies on ((n, 2) vertex indices), e.g. to color
            the outline by values on the vertices.

        Returns an (n, 2, 3) array: each row is one line segment (its two
        ends) in voxel coordinates, where a triangle crosses the plane (with
        nearestVertices, a tuple of it and the (n, 2) vertices). The
        vertices in the grid and the triangles' sorted extents along the
        axis are kept (for the last few grids), so later slices take well
        under a millisecond.
        """
        import numpy as np

        grid = self._grid(worldToVoxel)
        order, lows, highs, span = self._axisExtents(grid, axis)
        # the triangles with a corner below the plane and one on or above it: lowest in [position - span, position), highest >= position
        start, stop = np.searchsorted(lows, position - span, side="left"), np.searchsorted(lows, position, side="left")
        crossing = start + np.nonzero(highs[start:stop] >= position)[0]
        if not len(crossing): return (np.zeros((0, 2, 3)), np.zeros((0, 2), dtype=np.int64)) if nearestVertices else np.zeros((0, 2, 3))
        faces = self.faces[order[crossing]]
        corners = grid["voxels"][faces]
        distance = corners[..., axis] - position

        # A crossing triangle has exactly two edges whose ends lie on opposite sides.
        points, nearest = [], []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            cut = (distance[:, a] >= 0) != (distance[:, b] >= 0)
            fraction = np.where(cut, distance[:, a] / np.where(cut, distance[:, a] - distance[:, b], 1.0), np.nan)
            points.append(corners[:, a] + fraction[:, None] * (corners[:, b] - corners[:, a]))
            nearest.append(np.where(fraction < 0.5, faces[:, a], faces[:, b]))
        points = np.stack(points, axis=1)
        valid = ~np.isnan(points[..., 0])
        order = np.argsort(~valid, axis=1, kind="stable")[:, :2]
        segments = np.take_along_axis(points, order[..., None], axis=1)
        if not nearestVertices: return segments
        return segments, np.take_along_axis(np.stack(nearest, axis=1), order, axis=1)


################################################################
# ROIs: voxels of the grid they were made on, placed by roi2<space>
################################################################
class pglMRIROI:
    """An ROI of a session (session.mri.getROI(group, name) or session.mri.rois.group.name).

    An ROI is one of two kinds (roiType):

    - "vertices": vertices of the canonical anatomy's cortical surfaces
      (FreeSurfer's white and pial surfaces of each hemisphere, which share
      their vertices), as an atlas such as pglActionsMRI.mriBensonAtlas
      labels them. getVertices() gives them, for drawing on a surface.
    - "voxels": voxels of a grid (coords, zero-based voxel indices), with
      the transform from that grid to canonical space (roi2canonical).

    An ROI is on one canonical anatomy (canonical: its anatomy product, the
    FreeSurfer orig.mgz whose scanner RAS is canonical space). It is placed
    in a scan (getScanCoords, getMask, getScanOverlap) only when the scan is
    placed in the same canonical anatomy (pglMRIScan.getCanonical: set by
    pglActionsMRI.mriAlignToCanonical, or the scans of the session holding
    the canonical anatomy), through the scan's canonical2scan.

    Which of a scan's voxels are in the ROI is decided by how much of each
    voxel the ROI accounts for, measured two ways (getScanOverlap gives both
    for every voxel the ROI touches):

    - cortexShare (vertex ROIs): of the cortex in this voxel, the share that
      is the ROI. The cortex is sampled at depth (0 the white matter
      surface, 1 the pial surface, 0.5 halfway) or across a depth range,
      e.g. (0, 1). A voxel straddling V1 and V2 with 70% of its cortex in
      V1 has cortexShare 0.7 for V1 and 0.3 for V2.
    - volumeShare: of this voxel's volume, the share the ROI fills. For a
      voxel ROI, how much of the scan voxel its voxels cover; for a vertex
      ROI, how much its cortex fills (only with a depth range: at one depth
      the cortex is a sheet with no volume). A voxel with a sliver of V1
      cortex and the rest white matter has cortexShare 1 but volumeShare
      about 0.1.

    getScanCoords keeps the voxels whose shares are more than
    minCortexShare (default 0.5: more than half, so ROIs that do not overlap
    never share a voxel) and, if given, minVolumeShare (voxel ROIs: 0.5 when
    not given). 0 keeps every voxel the ROI touches. How the shares are
    computed: pglMRIROI.sampleCortex and pglMRIROI.voxelShares.

    Each ROI is kept in an ROI product (kind "rois"): its vertices or voxels
    in a file, retrieved when first asked for, and the rest in the
    product's metadata["rois"][key] (label, hemisphere, color, type and
    counts); an ROI made of others (V1 of lV1 and rV1) names them
    (combines) instead of keeping its own. Every transform other than the
    recorded ones is made when asked for (getTransform), so a scan whose
    alignment changes shows its ROIs where the new alignment puts them.

    Attributes: group, name, productID, key, checkpoint (None for the
    session's own ROI, else the ID of the checkpoint holding the canonical
    anatomy it came from, pglMRI.listROIs); label, hemisphere, color,
    roiType, canonical, combines, voxelCount and shape (voxel ROIs),
    vertexCount (vertex ROIs), space (from its product).
    """
    TYPES = ("voxels", "vertices")
    # the canonical anatomy's surfaces (by surfaces product) and the cortex sampled in a scan, kept for the last few
    SURFACE_CACHE, SAMPLING_CACHE = 2, 4
    _surfaceCache, _samplingCache = None, None
    # FreeSurfer's ?h.thickness of the canonical anatomy (by surfaces product), for the last few
    _thicknessCache = None

    # ========================================================================
    def __init__(self, mri, group, name, productID, key, *, checkpoint=None, askedOf=None):
        self._mri, self.group, self.name, self.productID, self.key = mri, group, name, productID, key
        # the session's pglMRI it was asked of (its scans are the ones a scan index names, and its scanner space is scanner): mri, unless
        # the ROI is from the checkpoint holding that session's canonical anatomy
        self._askedMRI = askedOf if askedOf is not None else mri
        self._product, self._coords, self._vertices = None, None, None
        # where it is from: None for the session it was asked of, else the ID of the checkpoint holding the canonical anatomy (pglMRI.listROIs),
        # whose session it keeps, so its product's files can be read (a pglMRI refers to its session only weakly)
        self.checkpoint = checkpoint
        self._checkpointSession = mri._getSession(required=False) if checkpoint is not None else None
        # the checkpoint holding the canonical anatomy, when its products are read from there (kept while their files are read)
        self._anatomySession = None

    # ========================================================================
    @property
    def product(self):
        """The ROI product holding this ROI (from the session, by productID)."""
        if self._product is None:
            session = self._mri._getSession()
            product = session.getProduct(productID=self.productID)
            if product is None: raise ValueError(f"ROI {self.group}.{self.name}: its product {self.productID} is not in the session.")
            if product.kind != "rois" or self.key not in (product.metadata.get("rois") or {}):
                raise ValueError(f"ROI {self.group}.{self.name}: product {product.name!r} ({product.kind}) has no ROI {self.key!r}.")
            self._product = product
        return self._product

    # ========================================================================
    @property
    def _info(self): return self.product.metadata["rois"][self.key]

    @property
    def label(self): return self._info.get("label", self.name)

    @property
    def hemisphere(self): return self._info.get("hemisphere")

    @property
    def color(self): return tuple(self._info.get("color", (1.0, 0.0, 0.0)))

    # ---- color groups: ROIs of a family of areas (the early visual areas, LO1 and LO2, ...) colored in related shades
    # well-known families of visual areas, each area's color in its family's scheme (ROIs named for them, by their area or their
    # name without its hemisphere, take these: colorGroup, groupColor), in the visual hierarchy's order, which lists them (areaRank)
    COLOR_GROUPS = {
        "early visual": {"V1": "#4c78db", "V2": "#59a5e8", "V3": "#45c4d9", "hV4": "#5bbe73", "V3a": "#8b8fe8", "V3b": "#b39deb", "V3ab": "#9f96ea"},
        "lateral occipital": {"LO1": "#f2a541", "LO2": "#f7c873"},
        "temporal occipital": {"TO1": "#e8606f", "TO2": "#f29bb0"},
        "ventral occipital": {"VO1": "#c066c9", "VO2": "#de9ae3"},
    }
    # the base colors of groups recorded with ROIs (colorGroup) that are not above, in turn; each member is a shade of its group's
    GROUP_HUES = ("#4c78db", "#f2a541", "#e8606f", "#c066c9", "#5bbe73", "#45c4d9", "#e0c341")

    # ========================================================================
    @staticmethod
    def stem(name, hemisphere=None):
        """An ROI's name without its hemisphere (lV1 and rV1 are V1; lh.V1 and V1_rh too), so ROIs of both hemispheres can be paired.

        The hemisphere recorded with the ROI (left or right) tells a prefix l or
        r from a name that begins with one (lLO1 is LO1, but LO1 stays LO1).
        """
        import re

        hemisphere = str(hemisphere or "").lower()
        stripped = re.sub(r"^(?:lh|rh|left|right)[._-]|[._-](?:lh|rh|left|right)$", "", name, flags=re.IGNORECASE)
        if stripped != name: return stripped
        if hemisphere in ("left", "right") and len(name) > 1 and name[0] == hemisphere[0]: return name[1:]
        # without a hemisphere recorded: a prefix l or r before a capital or a digit (lV1), or before a known area (lhV4)
        if not hemisphere and (re.match(r"^[lr][A-Z0-9]", name) or (name[:1] in ("l", "r") and pglMRIROI.areaRank(name[1:]) is not None)): return name[1:]
        return name

    # ========================================================================
    @staticmethod
    def hemisphereRows(rois):
        """ROIs laid out one area per row, as the volume viewer's ROIs dialog and pglMRI.printROIs show them. rois: [(name, hemisphere)],
        in order. Gives [(area, [both, left, right])]: area, the ROIs' name without its hemisphere (stem); each cell, the index in rois
        of the area's ROI of both hemispheres (or of none recorded), of the left, and of the right, or None. An area with two ROIs of
        one side takes a second row. The rows come in the order their areas first come in rois."""
        rows = []
        for index, (name, hemisphere) in enumerate(rois):
            side = str(hemisphere or "").lower()
            cell = ("left", "right").index(side) + 1 if side in ("left", "right") else 0
            stem = pglMRIROI.stem(name, hemisphere)
            row = next((row for row in rows if row[0] == stem and row[1][cell] is None), None)
            if row is None:
                cells: list = [None, None, None]
                row = (stem, cells); rows.append(row)
            row[1][cell] = index
        return rows

    # ========================================================================
    @property
    def area(self):
        """The area the ROI is of, both hemispheres alike: the one recorded with it (e.g. by mriBensonAtlas), else its name without its hemisphere (stem)."""
        return self._info.get("area") or self.stem(self.name, self.hemisphere)

    # ========================================================================
    @property
    def colorGroup(self):
        """The family of areas the ROI is colored with (e.g. "early visual"), or None: the one recorded with it (colorGroup), else the
        well-known family (COLOR_GROUPS) its area is in."""
        return self._info.get("colorGroup") or pglMRIROI.groupOf(self.area)

    # ========================================================================
    @property
    def groupColor(self):
        """The ROI's color in its family's scheme, (r, g, b) from 0 to 1, or None without a colorGroup (pglMRIROI.schemeColor; the
        members of a recorded group not in COLOR_GROUPS are its product's ROIs of that group, in order)."""
        group = self.colorGroup
        if group is None: return None
        rois = self.product.metadata.get("rois") or {}
        groups = list(dict.fromkeys(info.get("colorGroup") for info in rois.values() if info.get("colorGroup") and info.get("colorGroup") not in pglMRIROI.COLOR_GROUPS))
        members = list(dict.fromkeys(info.get("area") or self.stem(key, info.get("hemisphere")) for key, info in rois.items() if info.get("colorGroup") == group))
        return pglMRIROI.schemeColor(self.area, group, members=members, groupIndex=groups.index(group) if group in groups else 0)

    # ========================================================================
    @staticmethod
    def areaRank(area):
        """Where an area comes in the visual hierarchy (COLOR_GROUPS' order: V1, V2, V3, hV4, V3a, V3b, LO1, LO2, TO1, TO2, VO1, VO2),
        ignoring case, or None for an area not there."""
        order = [name.lower() for colors in pglMRIROI.COLOR_GROUPS.values() for name in colors]
        key = str(area or "").lower()
        return order.index(key) if key in order else None

    # ========================================================================
    @staticmethod
    def groupOf(area):
        """The well-known family of areas (COLOR_GROUPS) an area is in (ignoring case), or None."""
        key = str(area or "").lower()
        return next((group for group, colors in pglMRIROI.COLOR_GROUPS.items() if key in (name.lower() for name in colors)), None)

    # ========================================================================
    @staticmethod
    def schemeColor(area, group, members=(), groupIndex=0):
        """An area's color in its group's scheme, (r, g, b) from 0 to 1: its color in COLOR_GROUPS, else a shade of the group's base
        color (COLOR_GROUPS' first, or GROUP_HUES[groupIndex] for another group), lighter the later it is in members."""
        from matplotlib.colors import to_rgb

        colors = {name.lower(): color for name, color in pglMRIROI.COLOR_GROUPS.get(group, {}).items()}
        if str(area).lower() in colors: return tuple(round(value, 4) for value in to_rgb(colors[str(area).lower()]))
        base = np.asarray(to_rgb(next(iter(colors.values())) if colors else pglMRIROI.GROUP_HUES[groupIndex % len(pglMRIROI.GROUP_HUES)]))
        members = list(members) or [area]
        rank = members.index(area) if area in members else len(members)
        mix = 0.55 * rank / max(len(members), 1)
        return tuple(round(float(value), 4) for value in base + (1 - base) * mix)

    @property
    def roiType(self):
        """"vertices" (of the canonical anatomy's surfaces) or "voxels" (of a grid)."""
        return self._info.get("type", "voxels")

    @property
    def combines(self):
        """The ROIs (keys in the same product) this ROI is made of, e.g. ["lV1", "rV1"] for V1; empty for an ROI kept on its own."""
        return list(self._info.get("combines") or [])

    @property
    def shape(self): return tuple(self._info["shape"]) if self.roiType == "voxels" else None

    @property
    def voxelCount(self): return int(self._info["voxelCount"]) if self.roiType == "voxels" else None

    @property
    def vertexCount(self):
        """How many vertices a vertex ROI has, over both hemispheres (None for a voxel ROI)."""
        if self.roiType != "vertices": return None
        return int(sum(len(vertices) for vertices in self.getVertices().values()))

    @property
    def space(self):
        """The space its points are in: canonical for a voxel ROI's roi2canonical; tkr (FreeSurfer's, the surfaces' space) for a vertex ROI."""
        if self.roiType == "vertices": return "tkr"
        return next(iter(self._info["transforms"])).split("2")[1]

    @property
    def canonical(self):
        """The canonical anatomy the ROI is on: {anatomyProductID, surfacesProductID, sessionID, databaseName, databaseID} (the checkpoint
        holding it and its database's UUID; None for the session that made the ROI), from its product's anatomy record; None when that is not recorded."""
        anatomy = self.product.metadata.get("anatomy") or {}
        productIDs = anatomy.get("productIDs") or {}
        if not productIDs.get("anatomy"): return None
        return {"anatomyProductID": productIDs["anatomy"], "surfacesProductID": productIDs.get("surfaces"), "sessionID": anatomy.get("sessionID"), "databaseName": anatomy.get("databaseName"), "databaseID": anatomy.get("databaseID")}

    # ========================================================================
    def _stored(self):
        """The ROI product's file of vertices or voxels (an .npz), retrieved when first asked for."""
        path = self.product.getFile(self._info["file"])
        if path is None: raise ValueError(f"ROI {self.group}.{self.name}: its file ({self._info['file']}) could not be retrieved.")
        return np.load(path)

    # ========================================================================
    @property
    def coords(self):
        """Data: A voxel ROI's (n, 3) zero-based voxel indices of its grid (retrieved from its product the first time); None, with a
        warning, for a vertex ROI (getVertices, or getScanCoords for its voxels in a scan)."""
        if self.roiType != "voxels":
            pglMessages.warning(f"ROI {self.group}.{self.name} is made of surface vertices, not voxels: getVertices() gives them, and getScanCoords(scan) its voxels in a scan.", level=1)
            return None
        if self._coords is None:
            with self._stored() as stored: coords = np.asarray(stored[self.key], dtype=np.int32)
            if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) != self.voxelCount: raise ValueError(f"ROI {self.group}.{self.name}: its saved voxels are not the {self.voxelCount} recorded.")
            self._coords = coords
        return self._coords.copy()

    # ========================================================================
    def getVertices(self, hemisphere=None):
        """Data: A vertex ROI's vertices: {"lh": indices, "rh": indices} (zero-based vertex indices of that hemisphere's white and pial
        surfaces, which share them), only the hemispheres it is on; with hemisphere ("lh" or "rh"), that hemisphere's indices (empty when it
        has none). An ROI made of others (V1 of lV1 and rV1) has theirs. None, with a warning, for a voxel ROI.

        Example:
            session.mri.rois.benson.V1.getVertices()["lh"]
        """
        if self.roiType != "vertices":
            pglMessages.warning(f"ROI {self.group}.{self.name} is made of voxels, not surface vertices: coords gives them.", level=1)
            return None
        if self._vertices is None:
            if self.combines:
                merged = {}
                for key in self.combines:
                    if key not in (self.product.metadata.get("rois") or {}): raise ValueError(f"ROI {self.group}.{self.name} is made of {key!r}, which its product does not have.")
                    for side, vertices in pglMRIROI(self._mri, self.group, key, self.productID, key).getVertices().items(): merged.setdefault(side, []).append(vertices)
                self._vertices = {side: np.unique(np.concatenate(parts)).astype(np.int32) for side, parts in merged.items()}
            else:
                with self._stored() as stored: self._vertices = {side: np.asarray(stored[f"{self.key}.{side}"], dtype=np.int32) for side in ("lh", "rh") if f"{self.key}.{side}" in stored.files}
        if hemisphere is None: return {side: vertices.copy() for side, vertices in self._vertices.items()}
        if hemisphere not in ("lh", "rh"): raise ValueError("hemisphere is lh or rh.")
        return self._vertices.get(hemisphere, np.zeros(0, np.int32)).copy()

    # ========================================================================
    def getSurfacePoints(self, depth=0.5, hemisphere=None):
        """Data: Where a vertex ROI's vertices are in canonical space (mm), at depth through the cortex (0 the white matter surface, 1 the
        pial surface, 0.5 halfway): {"lh": (n, 3), "rh": (m, 3)}, in getVertices' order; with hemisphere, that hemisphere's. For drawing it."""
        vertices = self.getVertices()
        if vertices is None: return None
        low, high = self.depthRange(depth)
        if low != high: raise ValueError("getSurfacePoints takes one depth (a number from 0 to 1).")
        surfaces = self._surfaces()
        points = {side: pglMRISurface.atDepth(surfaces[side]["white"][indices], surfaces[side]["pial"][indices], low) for side, indices in vertices.items()}
        return points if hemisphere is None else points.get(hemisphere, np.zeros((0, 3)))

    # ========================================================================
    def getThickness(self, hemisphere=None):
        """Data: The cortical thickness (mm) at a vertex ROI's vertices, as FreeSurfer measured it (its surf/?h.thickness in the canonical
        anatomy's surfaces product): {"lh": (n,), "rh": (m,)}, in getVertices' order, only the hemispheres it is on; with hemisphere ("lh" or
        "rh"), that hemisphere's (empty when it has none). FreeSurfer gives vertices it does not measure (e.g. on the medial wall) 0.
        None, with a warning, for a voxel ROI or when the reconstruction did not keep ?h.thickness.

        Example:
            thickness = np.concatenate(list(session.mri.rois.benson.V1.getThickness().values()))
            print(thickness[thickness > 0].mean())
        """
        try:
            if self.roiType != "vertices":
                pglMessages.warning(f"ROI {self.group}.{self.name} is made of voxels, not surface vertices: cortical thickness is measured at a surface ROI's vertices.", level=1)
                return None
            if hemisphere not in (None, "lh", "rh"): raise ValueError("hemisphere is lh or rh.")
            thickness = self._thickness()
            return thickness if hemisphere is None else thickness.get(hemisphere, np.zeros(0))
        except Exception as error:
            pglMessages.warning(f"ROI {self.group}.{self.name}: its cortical thickness could not be read.\n\n{pglMessages.formatError(error)}")
            return None

    # ========================================================================
    def _thickness(self):
        """getThickness' {hemisphere: thickness at its vertices}; raises when it cannot be read. Each hemisphere's ?h.thickness is read
        once per surfaces product (the last few kept)."""
        import nibabel as nib
        from collections import OrderedDict

        vertices = self.getVertices()
        canonical = self.canonical
        if canonical is None or not canonical.get("surfacesProductID"): raise ValueError("its product does not name the canonical anatomy's surfaces, which hold FreeSurfer's thickness.")
        key = canonical["surfacesProductID"]
        if pglMRIROI._thicknessCache is None: pglMRIROI._thicknessCache = OrderedDict()
        perSide = pglMRIROI._thicknessCache.pop(key, {})
        missing = [side for side in vertices if side not in perSide]
        if missing:
            product = self._anatomyProduct("surfaces")
            present = set(product.listArtifacts())
            for side in missing:
                name = f"surf/{side}.thickness"
                if name not in present: raise ValueError(f"the canonical anatomy's surfaces product ({product.name}) has no {name}: its reconstruction did not keep it.")
                path = product.getFile(name)
                if path is None: raise ValueError(f"the canonical anatomy's {name} could not be retrieved.")
                perSide[side] = np.asarray(nib.freesurfer.read_morph_data(str(path)), dtype=float)
        pglMRIROI._thicknessCache[key] = perSide
        while len(pglMRIROI._thicknessCache) > self.SURFACE_CACHE: pglMRIROI._thicknessCache.popitem(last=False)
        thickness = {}
        for side, indices in vertices.items():
            if len(indices) and int(indices.max()) >= len(perSide[side]): raise ValueError(f"its {side} vertices go up to {int(indices.max())}, but {side}.thickness has {len(perSide[side])} values: they are not of the same surface.")
            thickness[side] = perSide[side][indices].copy()
        return thickness

    # ========================================================================
    @staticmethod
    def thicknessSummary(thickness):
        """Cortical thickness at an ROI's vertices summed up, as roi.print() and the volume viewer's ROI pane show it: {vertices (how many
        were measured), unmeasured (how many FreeSurfer gave 0, e.g. on the medial wall, which are left out), mean, median, sd, min, max}
        in mm, or None when none was measured. thickness: getThickness' {hemisphere: values}, or one array."""
        values = np.concatenate([np.asarray(part, dtype=float).ravel() for part in thickness.values()]) if isinstance(thickness, dict) else np.asarray(thickness, dtype=float).ravel()
        measured = values[np.isfinite(values) & (values > 0)]
        if not measured.size: return None
        return {"vertices": int(measured.size), "unmeasured": int(values.size - measured.size), "mean": float(measured.mean()), "median": float(np.median(measured)),
                "sd": float(measured.std()), "min": float(measured.min()), "max": float(measured.max())}

    # ========================================================================
    @staticmethod
    def thicknessRows(summary):
        """thicknessSummary in words, as rows [(label, value)] for roi.print() and the volume viewer's ROI pane."""
        if summary is None: return [("Thickness", "none of its vertices measured")]
        left = f", {summary['unmeasured']:,} unmeasured left out" if summary["unmeasured"] else ""
        return [("Thickness", f"mean {summary['mean']:.2f} ± {summary['sd']:.2f} mm (± sd)"),
                ("", f"median {summary['median']:.2f} mm, min {summary['min']:.2f} mm, max {summary['max']:.2f} mm"),
                ("", f"over {summary['vertices']:,} vertices{left}, as FreeSurfer measured it")]

    # ========================================================================
    def getTransform(self, name, scan=None):
        """Information: The 4×4 transform name ("from2to") between the ROI's spaces and a scan's (a pglTransform, which prints itself), or None when there is none.

        Spaces: roi (a voxel ROI's voxel indices), orig and tkr (the voxel
        indices of its canonical anatomy's orig.mgz, and FreeSurfer's
        tkregister RAS, the space of the surfaces a vertex ROI is on),
        talairach (FreeSurfer's Talairach space, MNI305, through its
        talairach.xfm), canonical, and scan and scanner (scan's, a pglMRIScan or the index
        of one of this session's scans). Only roi2canonical (a voxel ROI's)
        and the canonical anatomy's orig2canonical and orig2tkr
        (pglMRI.getTransform) are recorded, with the scan's own
        (pglMRIScan.getTransform); the rest, e.g. roi2scan =
        canonical2scan · roi2canonical, are made when asked for. A scan
        placed in another canonical anatomy (pglMRIScan.getCanonical) has no
        transform to the ROI: None.

        Example:
            roi.getTransform("tkr2scan", session.mri.scans[10])
        """
        spaces = ("roi",) + pglMRI.transformSpaces
        source, target = pglMRI._splitTransformName(name, spaces)
        scanObject = self._scanArgument(scan) if scan is not None else None
        scanNum = scanObject._index() if scanObject is not None and "scan" in (source, target) else None
        if source == target: return pglTransform(np.eye(4), name, scanNum=scanNum)
        if "scan" in (source, target) and scanObject is None: raise ValueError(f"{name} needs scan, a pglMRIScan (or the index of one of the session's scans).")

        def toCanonical(space):
            if space == "canonical": return np.eye(4)
            if space == "roi":
                if self.roiType != "voxels": raise ValueError(f"ROI {self.group}.{self.name} is made of surface vertices, in tkr space: roi is a voxel ROI's grid.")
                if self.space != "canonical": raise ValueError(f"ROI {self.group}.{self.name} is in {self.space} space, not canonical.")
                return np.asarray(next(iter(self._info["transforms"].values())), dtype=float)
            if space in ("orig", "tkr"): return pglMRI._anatomyTransforms(self._anatomyProduct("anatomy"))[space]
            if space == "talairach": return pglMRI._anatomyTalairach(self._anatomyProduct("anatomy"))
            if space == "scan": return scanObject.getTransform("scan2canonical") if self._sameCanonical(scanObject) else None
            if scanObject is not None: return scanObject.getTransform("scanner2canonical") if self._sameCanonical(scanObject) else None
            return self._askedMRI._scanner2canonical()
        sourceToCanonical, targetToCanonical = toCanonical(source), toCanonical(target)
        if sourceToCanonical is None or targetToCanonical is None: return None
        return pglTransform(np.linalg.inv(np.asarray(targetToCanonical, dtype=float)) @ np.asarray(sourceToCanonical, dtype=float), name, scanNum=scanNum)

    # ========================================================================
    def getScanOverlap(self, scan, depth=0.5):
        """Data: How much of each voxel of scan the ROI accounts for: {coords, cortexShare, volumeShare}, or None with a warning when the
        scan is not placed in the ROI's canonical anatomy.

        coords: (m, 3) zero-based voxel indices of the scan voxels the ROI
        touches. cortexShare: for each, of the cortex in this voxel, the
        share that is the ROI (vertex ROIs; None for voxel ROIs).
        volumeShare: of this voxel's volume, the share the ROI fills (voxel
        ROIs, and vertex ROIs with a depth range; else None).

        scan: a pglMRIScan (of any session placed in the ROI's canonical
        anatomy), or the index of one of this session's scans. depth (vertex
        ROIs): where through the cortex it is sampled, 0 (the white matter
        surface) to 1 (the pial surface), default 0.5; or a range, e.g.
        (0, 1), sampled across. Use the shares as weights, or getScanCoords
        to keep the voxels above a share.
        """
        scan = self._scanArgument(scan)
        canonical = self.canonical
        if canonical is None:
            pglMessages.warning(f"ROI {self.group}.{self.name} does not record the canonical anatomy it is on, so it cannot be placed in a scan: make it again.")
            return None
        if not self._sameCanonical(scan):
            placed = scan.getCanonical()
            where = "not placed in a canonical anatomy" if placed is None else f"placed in canonical anatomy {placed['anatomyProductID']}"
            pglMessages.warning(f"ROI {self.group}.{self.name} is on canonical anatomy {canonical['anatomyProductID']}"
                                f"{'' if canonical['sessionID'] is None else ' (checkpoint ' + str(canonical['sessionID']) + ')'}, but scan {scan.name!r} is {where}: "
                                "align its session to that anatomy with pglActionsMRI.mriAlignToCanonical.")
            return None
        canonical2scan = scan.getTransform("canonical2scan")
        dims = scan.getScanSummary()["scanDims"]
        if canonical2scan is None or dims is None:
            pglMessages.warning(f"Scan {scan.name!r} has no {'transform to canonical space' if canonical2scan is None else 'known size'}, so ROI {self.group}.{self.name} cannot be placed in it.")
            return None
        shape = tuple(int(value) for value in dims[:3])
        if self.roiType == "voxels":
            coords, volumeShare = self.voxelShares(self.coords, canonical2scan @ self.getTransform("roi2canonical"), shape)
            return {"coords": coords, "cortexShare": None, "volumeShare": volumeShare}
        coords, cortexShare, volumeShare = self.vertexShares(self._sampling(canonical2scan, shape, depth), self.getVertices())
        return {"coords": coords, "cortexShare": cortexShare, "volumeShare": volumeShare}

    # ========================================================================
    def getScanCoords(self, scan, depth=0.5, minCortexShare=0.5, minVolumeShare=None):
        """Data: The ROI's voxels in scan: unique (m, 3) zero-based voxel indices, or None with a warning when the scan is not placed in
        the ROI's canonical anatomy (run pglActionsMRI.mriAlignToCanonical).

        A voxel is in the ROI when its shares (getScanOverlap) are more
        than these:
            minCortexShare (vertex ROIs; default 0.5): of the cortex in this
                voxel, the share that is the ROI. More than half (the
                default) gives each voxel to at most one of ROIs that do not
                overlap, e.g. V1 and V2; 0 keeps every voxel the ROI's
                cortex passes through.
            minVolumeShare (default None): of this voxel's volume, the share
                the ROI fills. For a voxel ROI it is the only measure, 0.5
                when None. For a vertex ROI it needs a depth range (at one
                depth the cortex is a sheet with no volume) and is not
                applied when None; e.g. depth=(0, 1), minVolumeShare=0.3
                keeps V1's voxels that are at least 30% V1's cortex.
        scan: a pglMRIScan, or the index of one of this session's scans.
        depth (vertex ROIs): 0 (the white matter surface) to 1 (the pial
        surface), default 0.5 (halfway), or a range sampled across, e.g.
        (0, 1).

        Example:
            session.mri.rois.benson.V1.getScanCoords(session.mri.scans[10], depth=(0, 1))
        """
        overlap = self.getScanOverlap(scan, depth)
        if overlap is None: return None
        if minVolumeShare is not None and overlap["volumeShare"] is None:
            pglMessages.warning("minVolumeShare is not applied: at one depth the cortex is a sheet with no volume, so a vertex ROI has a volume share only across a depth range, e.g. depth=(0, 1).", level=1)
            minVolumeShare = None
        return self.selectVoxels(overlap, minCortexShare=minCortexShare, minVolumeShare=minVolumeShare)

    # ========================================================================
    def getMask(self, scan, depth=0.5, minCortexShare=0.5, minVolumeShare=None):
        """Data: A Boolean volume the size of scan, True in the ROI's voxels (getScanCoords, with the same choices), or None when it has none."""
        coords = self.getScanCoords(scan, depth=depth, minCortexShare=minCortexShare, minVolumeShare=minVolumeShare)
        if coords is None: return None
        mask = np.zeros(tuple(int(value) for value in self._scanArgument(scan).getScanSummary()["scanDims"][:3]), dtype=bool)
        mask[tuple(coords.T)] = True
        return mask

    # ========================================================================
    def display(self, scanNum=None):
        """View: Show it in the PGL volume viewer, alone (no other ROIs or overlays offered), fully opaque: on the surfaces (the surface
        view, both hemispheres) when the session has them, else on the alignment anatomy's slices. The viewer does not save its settings
        when closed, so session.mri.display() opens as it did. scanNum: the scan to open, else the alignment anatomy (pglMRI._displayScan)."""
        mri = self._askedMRI
        try:
            return mri._openVolumeViewer(mri._displayScan() if scanNum is None else scanNum, rois=mri._viewerROIs(only=[(self.group, self.name)]), overlays=[],
                                         chooseROIs=[f"{self.group}.{self.name}"], remember=False)
        except Exception as error:
            pglMessages.warning(f"ROI {self.group}.{self.name} could not be shown: {pglMessages.formatError(error)}")
            return None

    # ========================================================================
    def _scanArgument(self, scan):
        """A pglMRIScan from scan: one, or the index of one of this session's scans."""
        if isinstance(scan, pglMRIScan): return scan
        if type(scan) is int and 0 <= scan < len(self._askedMRI.scans): return self._askedMRI.scans[scan]
        raise ValueError(f"scan is a pglMRIScan, or the index of one of the session's scans (0 through {len(self._askedMRI.scans) - 1}).")

    # ========================================================================
    def _sameCanonical(self, scan):
        """Whether scan is placed in the canonical anatomy the ROI is on (pglMRIScan.getCanonical)."""
        placed, canonical = scan.getCanonical(), self.canonical
        return placed is not None and canonical is not None and placed["anatomyProductID"] == canonical["anatomyProductID"]

    # ========================================================================
    def _anatomyProduct(self, role):
        """The canonical anatomy's product role ("anatomy" or "surfaces") the ROI is on: from its session, else from the checkpoint holding
        the canonical anatomy its session is aligned to (kept while its files are read)."""
        canonical = self.canonical
        productID = None if canonical is None else canonical.get(f"{role}ProductID")
        if productID is None: raise ValueError(f"ROI {self.group}.{self.name}: its product does not name the canonical anatomy's {role}.")
        session = self._mri._getSession()
        with pglMessages.collectWarnings():
            product = session.getProduct(productID=productID) if session is not None else None
        if product is None:
            found = self._mri._canonicalAnatomySession()
            if found is not None and productID in found[1].values():
                self._anatomySession = found[0]
                with pglMessages.collectWarnings(): product = found[0].getProduct(productID=productID)
        if product is None: raise ValueError(f"ROI {self.group}.{self.name}: the canonical anatomy's {role} product ({productID}) is neither in its session nor in the checkpoint its session is aligned to.")
        return product

    # ========================================================================
    def _surfaces(self):
        """The canonical anatomy's white and pial surfaces in canonical space (mm): {hemisphere: {white, pial, faces}}, read once per surfaces product."""
        from collections import OrderedDict

        key = self.canonical["surfacesProductID"]
        if pglMRIROI._surfaceCache is None: pglMRIROI._surfaceCache = OrderedDict()
        surfaces = pglMRIROI._surfaceCache.pop(key, None)
        if surfaces is None:
            product, tkr2canonical = self._anatomyProduct("surfaces"), self.getTransform("tkr2canonical")
            surfaces = {}
            for side in ("lh", "rh"):
                files = {name: product.getFile(f"surf/{side}.{name}") for name in ("white", "pial")}
                missing = [name for name, path in files.items() if path is None]
                if missing: raise ValueError(f"The canonical anatomy's surf/{side}.{missing[0]} could not be retrieved.")
                white, pial = pglMRISurface.load(files["white"], tkr2canonical), pglMRISurface.load(files["pial"], tkr2canonical)
                if white.vertices.shape != pial.vertices.shape: raise ValueError(f"The canonical anatomy's {side}.white and {side}.pial do not share their vertices.")
                surfaces[side] = {"white": white.vertices, "pial": pial.vertices, "faces": white.faces}
        pglMRIROI._surfaceCache[key] = surfaces
        while len(pglMRIROI._surfaceCache) > self.SURFACE_CACHE: pglMRIROI._surfaceCache.popitem(last=False)
        return surfaces

    # ========================================================================
    def _sampling(self, canonical2scan, shape, depth):
        """sampleCortex of the canonical anatomy's surfaces in a scan grid, kept for the last few grids and depths."""
        from collections import OrderedDict

        key = (self.canonical["surfacesProductID"], np.round(np.asarray(canonical2scan, dtype=float), 6).tobytes(), tuple(shape), self.depthRange(depth))
        if pglMRIROI._samplingCache is None: pglMRIROI._samplingCache = OrderedDict()
        sampling = pglMRIROI._samplingCache.pop(key, None)
        if sampling is None: sampling = self.sampleCortex(self._surfaces(), canonical2scan, shape, depth)
        pglMRIROI._samplingCache[key] = sampling
        while len(pglMRIROI._samplingCache) > self.SAMPLING_CACHE: pglMRIROI._samplingCache.popitem(last=False)
        return sampling

    ################################################################
    # How the shares are computed (the volume viewer uses these too)
    ################################################################
    @staticmethod
    def depthRange(depth):
        """(low, high) of depth: a number from 0 (the white matter surface) to 1 (the pial surface), giving (depth, depth), or a range
        (low, high) with 0 <= low <= high <= 1. ValueError otherwise."""
        try:
            low, high = (float(depth), float(depth)) if np.ndim(depth) == 0 else tuple(float(value) for value in depth)
        except (TypeError, ValueError):
            raise ValueError("depth is a number from 0 (the white matter surface) to 1 (the pial surface), or a range (low, high), e.g. (0, 1).") from None
        if not 0 <= low <= high <= 1: raise ValueError("depth is from 0 (the white matter surface) to 1 (the pial surface); a range (low, high) has low no more than high.")
        return round(low, 6), round(high, 6)

    # ========================================================================
    @staticmethod
    def selectVoxels(overlap, minCortexShare=0.5, minVolumeShare=None):
        """The (m, 3) voxels of overlap (getScanOverlap) whose shares are more than minCortexShare (when it has cortex shares) and
        minVolumeShare (when it has volume shares; for a voxel ROI, which has no cortex share, 0.5 when None). See getScanCoords."""
        coords, cortexShare, volumeShare = overlap["coords"], overlap["cortexShare"], overlap["volumeShare"]
        keep = np.ones(len(coords), dtype=bool)
        if cortexShare is not None and minCortexShare is not None: keep &= cortexShare > float(minCortexShare)
        if minVolumeShare is None and cortexShare is None: minVolumeShare = 0.5
        if minVolumeShare is not None and volumeShare is not None: keep &= volumeShare > float(minVolumeShare)
        return np.asarray(coords[keep], dtype=np.int32)

    # ========================================================================
    @staticmethod
    def xformCoords(coords, roi2target, shape):
        """The voxels of a target grid (shape) that the ROI voxels coords (n, 3) fall in, through roi2target (ROI voxels to target
        voxels): unique (m, 3) indices inside the grid. ROI voxels larger than the target's are sampled at several points each, so
        none of the target voxels they cover is missed (as mrTools' xformROIcoords does). voxelShares starts from these."""
        import math

        coords = np.asarray(coords, dtype=float).reshape(-1, 3)
        matrix = np.asarray(roi2target, dtype=float)
        # how many target voxels one ROI voxel spans along its widest axis: the samples per axis
        count = max(1, math.ceil(float(np.linalg.norm(matrix[:3, :3], axis=0).max()) - 1e-6))
        offsets = (np.arange(count) + 0.5) / count - 0.5
        grid = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 3)
        found = []
        for start in range(0, len(coords), 200000):
            points = (coords[start:start + 200000, None, :] + grid[None]).reshape(-1, 3)
            voxels = np.rint(points @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.int64)
            inside = np.all((voxels >= 0) & (voxels < np.asarray(shape[:3])), axis=1)
            found.append(voxels[inside])
        voxels = np.concatenate(found) if found else np.zeros((0, 3), np.int64)
        return np.unique(voxels, axis=0).astype(np.int32)

    # ========================================================================
    @staticmethod
    def voxelShares(coords, roi2scan, shape):
        """The volume share of a voxel ROI in each scan voxel it touches: ((m, 3) scan voxels, (m,) shares from 0 to 1).

        Each scan voxel that could touch the ROI (those its voxels fall in,
        xformCoords, and their neighbors) is divided into k×k×k equal
        sub-cells, k chosen so the sub-cells' centers are no more than half
        an ROI voxel apart (at least 4: 64 points). Each center is taken into
        the ROI's grid (scan2roi) and rounded to the ROI voxel it is in; the
        share is the fraction of centers that land in ROI voxels, which is
        the fraction of the scan voxel's volume the ROI covers, to within
        about one sub-cell along each edge the ROI crosses.
        """
        import math

        coords = np.asarray(coords, dtype=np.int64).reshape(-1, 3)
        shape = np.asarray(shape[:3], dtype=np.int64)
        if not len(coords): return np.zeros((0, 3), np.int32), np.zeros(0)
        roi2scan = np.asarray(roi2scan, dtype=float)
        scan2roi = np.linalg.inv(roi2scan)
        # the scan voxels the ROI's voxels fall in, and their neighbors: every scan voxel that can touch the ROI
        found = pglMRIROI.xformCoords(coords, roi2scan, shape).astype(np.int64)
        steps = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
        candidates = (found[:, None, :] + steps[None]).reshape(-1, 3)
        candidates = np.unique(candidates[np.all((candidates >= 0) & (candidates < shape), axis=1)], axis=0)
        # the ROI as a Boolean volume over its bounding box
        low = coords.min(axis=0)
        mask = np.zeros(tuple(coords.max(axis=0) - low + 1), dtype=bool)
        mask[tuple((coords - low).T)] = True
        # sub-cells no more than half an ROI voxel apart: k per scan voxel edge, from the scan voxel's size in ROI voxels
        k = int(min(16, max(4, math.ceil(2 * float(np.linalg.norm(scan2roi[:3, :3], axis=0).max()) - 1e-6))))
        offsets = (np.arange(k) + 0.5) / k - 0.5
        grid = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 3)
        shares = np.zeros(len(candidates))
        chunk = max(1, 4000000 // len(grid))
        for start in range(0, len(candidates), chunk):
            points = candidates[start:start + chunk, None, :] + grid[None]
            inROI = np.rint(points @ scan2roi[:3, :3].T + scan2roi[:3, 3]).astype(np.int64) - low
            inside = np.all((inROI >= 0) & (inROI < np.asarray(mask.shape)), axis=2)
            hits = np.zeros(inside.shape, dtype=bool)
            hits[inside] = mask[tuple(inROI[inside].T)]
            shares[start:start + chunk] = hits.mean(axis=1)
        touched = shares > 0
        return candidates[touched].astype(np.int32), shares[touched]

    # ========================================================================
    @staticmethod
    def sampleCortex(surfaces, canonical2scan, shape, depth=0.5):
        """The cortex of the canonical anatomy sampled in a scan's grid, for vertexShares: which vertex's cortex is in which voxel, how much.

        surfaces: {hemisphere: {white, pial (n, 3) vertex positions in
        canonical space, mm; faces (m, 3)}}. depth: 0 (the white matter
        surface) to 1 (the pial surface), or a range (low, high).

        At each depth the cortex is the surface between the white and pial
        surfaces at that fraction of the way (each vertex moved along the
        line from its white to its pial position). Each triangle of it is
        divided into smaller ones so sample points are no more than half
        the scan's smallest voxel edge apart (so no voxel the cortex passes
        through is missed), and each point stands for an equal part of the
        triangle's area and belongs to the triangle corner it is nearest.
        A range is sampled at depths spaced the same way through the
        thickest cortex (each standing for its slab), and each point then
        stands for a volume: its area × the cortex's thickness there × its
        slab. Each point is rounded to the scan voxel it is in.

        Returns {voxels (u, 3): the scan voxels with cortex; pairVoxel,
        pairVertex, pairWeight: for each (voxel, vertex) pair, how much of
        that vertex's cortex is in the voxel (mm², or mm³ across a depth
        range); voxelTotal (u,): all the cortex in each voxel; offsets
        ({hemisphere: its first vertex in pairVertex}); volumes (whether the
        weights are volumes); voxelVolume (mm³); depths}.
        """
        import math

        low, high = pglMRIROI.depthRange(depth)
        matrix = np.asarray(canonical2scan, dtype=float)
        scan2canonical = np.linalg.inv(matrix)
        edges = np.linalg.norm(scan2canonical[:3, :3], axis=0)
        spacing = 0.5 * float(edges.min())
        voxelVolume = abs(float(np.linalg.det(scan2canonical[:3, :3])))
        shape = np.asarray(shape[:3], dtype=np.int64)
        sides = [side for side in ("lh", "rh") if side in surfaces]
        offsets, count = {}, 0
        for side in sides: offsets[side], count = count, count + len(surfaces[side]["white"])
        thickness = {side: np.linalg.norm(np.asarray(surfaces[side]["pial"], float) - np.asarray(surfaces[side]["white"], float), axis=1) for side in sides}
        volumes = high > low
        if volumes:
            # depths through the thickest cortex (its 95th percentile) no more than spacing apart, each the middle of its slab
            thickest = float(np.percentile(np.concatenate(list(thickness.values())), 95)) if sides else 0.0
            steps = max(1, math.ceil((high - low) * thickest / spacing - 1e-9))
            slab = (high - low) / steps
            depths = low + (np.arange(steps) + 0.5) * slab
        else:
            slab, depths = None, np.asarray([low])
        # barycentric points of a triangle divided level times along each edge, and the corner each is nearest
        patterns = {}
        def pattern(level):
            if level not in patterns:
                weights = np.asarray([(level - i - j, i, j) for i in range(level + 1) for j in range(level + 1 - i)], dtype=np.float32) / level
                patterns[level] = (weights, np.argmax(weights, axis=1))
            return patterns[level]
        def sampleSurface(side, fraction):
            """One hemisphere's cortex at one depth: its (voxel, vertex) keys and how much of each vertex's cortex is in each voxel."""
            faces = np.asarray(surfaces[side]["faces"], dtype=np.int64)
            vertices = pglMRISurface.atDepth(surfaces[side]["white"], surfaces[side]["pial"], fraction)
            voxels = vertices @ matrix[:3, :3].T + matrix[:3, 3]
            # triangles with a corner in (or next to) the scan's grid
            near = np.all((voxels >= -1) & (voxels <= shape), axis=1)
            keptFaces = near[faces].any(axis=1)
            kept = faces[keptFaces]
            if not len(kept): return None
            a, b, c = vertices[kept[:, 0]], vertices[kept[:, 1]], vertices[kept[:, 2]]
            areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            longest = np.maximum(np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1)), np.linalg.norm(a - c, axis=1))
            levels = np.clip(np.ceil(longest / spacing - 1e-9), 1, 8).astype(int)
            faceWeights = areas * (thickness[side][kept].mean(axis=1) * slab if volumes else 1.0)
            depthKeys, depthWeights = [], []
            voxels32 = voxels.astype(np.float32)
            for level in np.unique(levels):
                barycentric, nearest = pattern(int(level))
                chosen = np.flatnonzero(levels == level)
                for start in range(0, len(chosen), 200000):
                    part = kept[chosen[start:start + 200000]]
                    # the points of each triangle (in scan voxels), each rounded to the voxel it is in; outside the grid (a negative
                    # index is a huge unsigned one) left out
                    index = np.rint(np.matmul(barycentric, voxels32[part])).astype(np.int64)
                    inside = (index[..., 0].astype(np.uint64) < shape[0]) & (index[..., 1].astype(np.uint64) < shape[1]) & (index[..., 2].astype(np.uint64) < shape[2])
                    linear = (index[..., 0] * shape[1] + index[..., 1]) * shape[2] + index[..., 2]
                    vertex = part[:, nearest] + offsets[side]
                    weight = np.broadcast_to((faceWeights[chosen[start:start + 200000]] / len(barycentric))[:, None], inside.shape)
                    depthKeys.append(linear[inside] * count + vertex[inside])
                    depthWeights.append(weight[inside])
            return pglMRIROI._sumByKey(np.concatenate(depthKeys), np.concatenate(depthWeights)) if depthKeys else None
        # the barycentric patterns are made before the threads start, so none is made twice at once
        for level in range(1, 9): pattern(level)
        # each hemisphere at each depth on a thread of its own (numpy works without holding Python's lock)
        from concurrent.futures import ThreadPoolExecutor
        import os
        tasks = [(side, float(fraction)) for side in sides for fraction in depths]
        with ThreadPoolExecutor(max_workers=max(1, min(len(tasks), os.cpu_count() or 1, 8))) as pool: results = [result for result in pool.map(lambda task: sampleSurface(*task), tasks) if result is not None]
        keys, weights = [result[0] for result in results], [result[1] for result in results]
        if keys:
            unique, pairWeight = pglMRIROI._sumByKey(np.concatenate(keys), np.concatenate(weights))
            order = np.argsort(unique, kind="stable")
            unique, pairWeight = unique[order], pairWeight[order]
        else:
            unique, pairWeight = np.zeros(0, np.int64), np.zeros(0)
        linear, pairVertex = unique // max(count, 1), (unique % max(count, 1)).astype(np.int64)
        voxelLinear, pairVoxel = np.unique(linear, return_inverse=True)
        voxels = np.stack(np.unravel_index(voxelLinear, tuple(shape)), axis=1).astype(np.int32) if len(voxelLinear) else np.zeros((0, 3), np.int32)
        return {"voxels": voxels, "pairVoxel": pairVoxel, "pairVertex": pairVertex, "pairWeight": pairWeight, "voxelTotal": np.bincount(pairVoxel, weights=pairWeight, minlength=len(voxels)),
                "offsets": offsets, "vertexCount": count, "volumes": volumes, "voxelVolume": voxelVolume, "depths": [float(value) for value in depths]}

    # ========================================================================
    @staticmethod
    def _sumByKey(keys, values):
        """The distinct keys and the sum of values for each (in the order first seen), by hashing (pandas.factorize), faster than sorting."""
        import pandas as pd

        codes, unique = pd.factorize(keys, sort=False)
        return np.asarray(unique, dtype=np.int64), np.bincount(codes, weights=values, minlength=len(unique))

    # ========================================================================
    @staticmethod
    def vertexShares(sampling, vertices):
        """The shares of a vertex ROI (vertices: {hemisphere: indices}) in the scan voxels its cortex passes through, from sampleCortex:
        ((m, 3) voxels, (m,) cortex shares, (m,) volume shares or None at one depth).

        cortexShare: of the cortex in this voxel (all the cortex sampled in
        it, of every ROI or none), the share that is the ROI's (its
        vertices' cortex). volumeShare: of this voxel's volume, the share
        the ROI's cortex fills (its cortex's volume in the voxel over the
        voxel's), only across a depth range.
        """
        mask = np.zeros(sampling["vertexCount"], dtype=bool)
        for side, indices in vertices.items():
            if side in sampling["offsets"]: mask[sampling["offsets"][side] + np.asarray(indices, dtype=np.int64)] = True
        chosen = mask[sampling["pairVertex"]]
        roiWeight = np.bincount(sampling["pairVoxel"][chosen], weights=sampling["pairWeight"][chosen], minlength=len(sampling["voxels"]))
        touched = roiWeight > 0
        cortexShare = roiWeight[touched] / sampling["voxelTotal"][touched]
        volumeShare = np.minimum(roiWeight[touched] / sampling["voxelVolume"], 1.0) if sampling["volumes"] else None
        return sampling["voxels"][touched], cortexShare, volumeShare

    # ========================================================================
    def _provenance(self):
        """Where the ROI came from (print, _viewerRecord): (made, details). made: the action that made its product {action, version, date},
        or None; details: the simple values of its product's and its own metadata (e.g. the atlas)."""
        product = self.product
        with pglMessages.collectWarnings():
            entry = product.getProducingAction()
        made = None if entry is None else {"action": entry.actionName, "version": entry.actionVersion, "date": entry.runDateTime}
        simple = (str, int, float, bool)
        skip = {"schemaVersion", "label", "hemisphere", "color", "voxelCount", "file", "group", "command", "type", "area", "colorGroup"}
        details = {key: value for source in (product.metadata, self._info) for key, value in source.items() if isinstance(value, simple) and key not in skip}
        return made, details

    # ========================================================================
    def _viewerRecord(self):
        """What the volume viewer needs to draw it and describe it (pglMRI._viewerROIs): names, hemisphere, color, its kind (roiType) and
        canonical anatomy (anatomyProductID, surfacesProductID), its voxels and stored transform (coords, roi2space: voxel ROIs) or vertices
        (vertex ROIs) and their cortical thickness (thickness, getThickness's, or thicknessProblem saying why it could not be read), and
        where it came from: its product (productID, productName, productLabel), the action that made it (made: action, version, date) and
        details (the simple values of its product's and its own metadata, e.g. the atlas)."""
        product = self.product
        made, details = self._provenance()
        canonical = self.canonical or {}
        groupColor = self.groupColor
        record = {"group": self.group, "name": self.name, "label": self.label, "hemisphere": self.hemisphere, "color": list(self.color), "roiType": self.roiType,
                  "area": self.area, "colorGroup": self.colorGroup, "groupColor": None if groupColor is None else list(groupColor),
                  "anatomyProductID": canonical.get("anatomyProductID"), "surfacesProductID": canonical.get("surfacesProductID"), "combines": self.combines,
                  "productID": self.productID, "productName": product.name, "productLabel": product.label, "made": made, "details": details}
        if self.roiType == "voxels":
            record.update({"coords": self.coords, "space": self.space, "roi2space": np.asarray(next(iter(self._info["transforms"].values())), dtype=float), "voxelCount": self.voxelCount})
        else:
            vertices = self.getVertices()
            record.update({"vertices": vertices, "space": "canonical", "vertexCount": int(sum(len(indices) for indices in vertices.values()))})
            # its cortical thickness (getThickness), or why it could not be read; the ROI is offered either way
            try:
                record["thickness"] = self._thickness()
            except Exception as error:
                record["thicknessProblem"] = pglMessages.formatError(error)
        return record

    # ========================================================================
    def __repr__(self):
        try:
            where = "" if self.checkpoint is None else f", from checkpoint {self.checkpoint}"
            if self.roiType == "vertices": return f"<pglMRIROI {self.group}.{self.name}: {self.label}, {self.vertexCount} surface vertices{where}>"
            return f"<pglMRIROI {self.group}.{self.name}: {self.label}, {self.voxelCount} voxels in {self.space} space{where}>"
        except Exception:
            return f"<pglMRIROI {self.group}.{self.name} (product {self.productID})>"

    # ========================================================================
    def print(self):
        """Information: Print what the ROI is (its name, hemisphere, size, canonical anatomy, the product and action that made it, and the
        checkpoint it is from), then what you can do with it.

        Example:
            roi = session.mri.getROI("benson", "lV1")
            roi.print()
        """
        product = self.product
        made, details = self._provenance()
        canonical = self.canonical or {}
        rows = [("Label", self.label), ("Hemisphere", self.hemisphere or "not recorded")]
        if self.roiType == "vertices":
            vertices = self.getVertices()
            sides = ", ".join(f"{'left' if side == 'lh' else 'right'} {len(indices)}" for side, indices in vertices.items())
            rows.append(("Kind", f"surface vertices: {sum(len(indices) for indices in vertices.values())} ({sides or 'none'})"))
            try:
                rows += self.thicknessRows(self.thicknessSummary(self._thickness()))
            except Exception as error:
                rows.append(("Thickness", f"not read: {pglMessages.formatError(error)}"))
        else:
            rows.append(("Kind", f"voxels: {self.voxelCount} on a {' × '.join(str(size) for size in self.shape)} grid in {self.space} space"))
        if self.combines: rows.append(("Made of", ", ".join(self.combines)))
        rows.append(("Color", "(" + ", ".join(f"{value:.2f}" for value in self.color) + ")"))
        if canonical:
            anatomy = f"anatomy product {canonical['anatomyProductID']}" + (f", surfaces product {canonical['surfacesProductID']}" if canonical.get("surfacesProductID") else "")
            rows.append(("Canonical", anatomy + (f" (session {canonical['sessionID']})" if canonical.get("sessionID") is not None else "")))
        else:
            rows.append(("Canonical", "not recorded (it cannot be placed in scans)"))
        if self.checkpoint is not None: rows.append(("From", f"checkpoint {self.checkpoint}, which holds this session's canonical anatomy"))
        rows.append(("Product", f"{product.name} (product {self.productID}, key {self.key})"))
        if made: rows.append(("Made by", f"{made['action']} {made.get('version') or ''}".rstrip() + (f" on {str(made['date'])[:16].replace('T', ' ')}" if made.get("date") else "")))
        if details: rows.append(("Details", ", ".join(f"{key}: {value}" for key, value in details.items())))
        pglMessages.print(f"pglMRIROI {self.group}.{self.name}")
        # a row with no heading continues the one above
        for heading, value in rows: pglMessages.print(f"  {heading:<11}: {value}" if heading else f"  {'':<11}  {value}")
        # what can be done with it (scanNum: an index of session.mri.scans, or a pglMRIScan)
        uses = [("roi.getMask(scanNum)", "Boolean volume the size of the scan, True in the ROI's voxels"),
                ("roi.getScanCoords(scanNum)", "The ROI's voxels in the scan, (n, 3) voxel indices"),
                ("roi.getScanOverlap(scanNum)", "How much of each voxel the ROI accounts for (cortexShare, volumeShare)"),
                (f"roi.getTransform(\"{'tkr' if self.roiType == 'vertices' else 'roi'}2scan\", scanNum)", "A transform from the ROI's space to the scan's voxels")]
        uses += [("session.mri.getDataMatrix(scanNum).data.isel(voxel=roi.getMask(scanNum).reshape(-1))", "The scan's data in the ROI's voxels (voxel × volume)"),
                 ("roi.display()", "Show it in the volume viewer: on the surfaces, else on the alignment anatomy")]
        uses += [("roi.getVertices()", "Its surface vertices, by hemisphere"), ("roi.getSurfacePoints()", "Its vertices at mid-cortical depth (canonical mm)"),
                 ("roi.getThickness()", "The cortical thickness at its vertices, by hemisphere (mm)")] if self.roiType == "vertices" else [("roi.coords", "Its voxels on its own grid")]
        pglHelp.printCommands(uses, more="roi.getScanCoords")


################################################################
# An overlay: a product's map drawn over a session's scans
################################################################
class pglMRIOverlay:
    """An overlay of a session (session.mri.getOverlay(product, name)): a map a product holds that can be drawn over the session's
    scans, e.g. GLMsingle's R², mriNCSNR's ncsnr, or the Benson atlas's polar angle and eccentricity.

    Its values are on its own voxel grid (getData), which its product
    records the one transform placing (transform: overlay2scan, naming a
    scan of the session that made it; overlay2orig or overlay2canonical, on
    the canonical anatomy). getScanData gives its value at each voxel of one
    of the session's scans, as the volume viewer draws it: the value of its
    voxel nearest each scan voxel's center, placed through canonical space
    (both placed in the canonical anatomy), else scanner space (on this
    session's scans), NaN where it does not reach. It is read from its
    product the first time it is asked for, then kept.

    Attributes: product (pglDerivedProduct holding it), productName and
    shortName (as listOverlays names them), productID, role (the matrix or
    file of its product holding it), name (for menus, e.g. "Type A on-off R²"),
    label (for its colorbar), colormap, range, cutoff, transform, shape,
    actionName and actionNum (the action that made it, in its session's
    history), checkpoint (None for this session's product, else the ID of
    the checkpoint holding its canonical anatomy, it came from).
    """

    # ========================================================================
    def __init__(self, mri, productName, shortName, entry):
        # the session's pglMRI it was asked of: its scans are the ones a scan index names
        self._mri, self.productName, self.shortName = mri, productName, shortName
        self.product, self.productID, self.role, self.checkpoint = entry["product"], entry["productID"], entry["role"], entry["checkpoint"]
        self.name, self.label, self.colormap, self.range, self.cutoff = entry["name"], entry["label"], entry["colormap"], entry["range"], entry["cutoff"]
        self.transform, self.shape, self.actionName, self.actionNum = entry["transform"], entry.get("shape"), entry["actionName"], entry["actionNum"]
        # the product keeps its session only weakly: keep it (another checkpoint's, too) while the overlay may be read
        self._productSession = self.product._owner()
        self._read = None

    # ========================================================================
    def __repr__(self):
        where = "" if self.checkpoint is None else f", from checkpoint {self.checkpoint}"
        return f"<pglMRIOverlay {self.productName}.{self.shortName}: {self.name}{where}>"

    # ========================================================================
    def _getRead(self):
        """The product's getOverlay(role) (data, frameNames, spaces, ...), read the first time; None, with getOverlay's warning, when it
        cannot be read. Another checkpoint's is placed only in canonical space, its scanner space not being this session's."""
        if self._read is None:
            read = self.product.getOverlay(self.role)
            if read is None: return None
            if self.checkpoint is not None: read["spaces"] = {space: matrix for space, matrix in read["spaces"].items() if space != "scanner"}
            self._read = read
        return self._read

    # ========================================================================
    @property
    def frameNames(self):
        """A name for each of its frames (e.g. one per run), or None when it has one (read the first time)."""
        read = self._getRead()
        return None if read is None else read["frameNames"]

    # ========================================================================
    def getData(self, frame=None):
        """Data: Its values on its own voxel grid (float32, x by y by z, with frames last when it has several, e.g. one per run; frame: one
        of them, by number or frameNames' name), or None with a warning. getScanData gives them on a scan's voxels."""
        read = self._getRead()
        if read is None: return None
        return self._frame(read["data"], frame)

    # ========================================================================
    def _frame(self, data, frame):
        """data's frame (by number or name) when frame is given; data itself otherwise."""
        if frame is None: return data
        names = self.frameNames or []
        index = names.index(frame) if isinstance(frame, str) and frame in names else frame
        if data.ndim < 4 or type(index) is not int or not -data.shape[3] <= index < data.shape[3]:
            raise ValueError(f"frame is the number of one of its {data.shape[3] if data.ndim > 3 else 1} frames" + (f" or one of {', '.join(names)}" if names else "") + ".")
        return data[..., index]

    # ========================================================================
    @staticmethod
    def placement(overlaySpaces, scanSpaces):
        """How an overlay is placed in a scan: (space, scan2overlay), the transform from the scan's voxels to the overlay's, through the
        first space both are in of canonical, then scanner; None when they share neither. overlaySpaces: {space: overlay2space}
        (pglDerivedProduct.getOverlay's spaces); scanSpaces: {space: scan2space} (pglMRI._scanSpaces). The one way PGL places an
        overlay in a scan: getScanData and the volume viewer both use it."""
        space = next((space for space in ("canonical", "scanner") if overlaySpaces.get(space) is not None and scanSpaces.get(space) is not None), None)
        if space is None: return None
        return space, np.linalg.inv(np.asarray(overlaySpaces[space], dtype=float)) @ np.asarray(scanSpaces[space], dtype=float)

    # ========================================================================
    def getScanData(self, scan, frame=None):
        """Data: Its value at each voxel of a scan (scan: the index of one of the session's scans, or a pglMRIScan of them): float32, the
        scan's x by y by z (with its frames last when it has several, unless frame picks one), the value of its voxel nearest each scan
        voxel's center (placement), as the volume viewer draws it; NaN where it does not reach. None, with a warning, when it cannot be
        read or is not placed in the scan. .reshape(-1) of one frame lines up with the voxels of getDataMatrix(scanNum), and
        [roi.getMask(scanNum)] gives its values in an ROI.

        Example:
            r2 = overlay.getScanData(16)
            r2[session.mri.getROI("benson", "V1").getMask(16)].mean()
        """
        scans = list(self._mri.scans)
        index = next((number for number, candidate in enumerate(scans) if candidate is scan), None) if isinstance(scan, pglMRIScan) else scan
        if type(index) is not int or not 0 <= index < len(scans):
            pglMessages.warning(f"scan is a pglMRIScan of the session, or the index of one of its scans (0 through {len(scans) - 1}).")
            return None
        read = self._getRead()
        if read is None: return None
        placed = self.placement(read["spaces"], self._mri._scanSpaces(index, talairach=False))
        if placed is None:
            pglMessages.warning(f"{self.productName}.{self.shortName} is not placed in scan {index}: they share no space (canonical: both placed in the canonical anatomy, e.g. by "
                                f"pglActionsMRI.mriAlignToCanonical; scanner: an overlay on this session's scans). It is in: {', '.join(read['spaces']) or 'none'}.")
            return None
        data = self._frame(read["data"], frame)
        shape = tuple(int(size) for size in scans[index].getScanSummary()["scanDims"][:3])
        scan2overlay = placed[1]
        result = np.full(shape + data.shape[3:], np.nan, dtype=np.float32)
        # a slab of the scan at a time (its first axis), so a large scan's voxels are not all held at once
        ys, zs = np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
        for x in range(shape[0]):
            voxels = np.stack([np.full(ys.size, x), ys.ravel(), zs.ravel()], axis=1).astype(float)
            nearest = np.rint(voxels @ scan2overlay[:3, :3].T + scan2overlay[:3, 3]).astype(np.int64)
            inside = np.all((nearest >= 0) & (nearest < np.asarray(data.shape[:3])), axis=1)
            values = np.full((len(nearest),) + data.shape[3:], np.nan, dtype=np.float32)
            values[inside] = np.asarray(data)[tuple(nearest[inside].T)]
            result[x] = values.reshape(shape[1:] + data.shape[3:])
        return result

    # ========================================================================
    def _madeOn(self):
        """The index of the session's scan its overlay2scan names (found by its UUID, as the scans are now), or None (placed otherwise;
        another checkpoint's overlays are never placed on its scans, getOverlays)."""
        if self.transform.get("name") != "overlay2scan": return None
        return next((index for index, scan in enumerate(self._mri.scans) if scan.uuid == self.transform.get("scanUUID")), self.transform.get("scanIndex"))

    # ========================================================================
    def _placedOn(self):
        """Where its grid is, in words, from the transform recorded (print, pglMRI.printOverlays): "scan N's voxels" (overlay2scan), "the
        canonical anatomy's orig.mgz voxels" (overlay2orig) or "mm in the canonical anatomy" (overlay2canonical)."""
        name = (self.transform or {}).get("name")
        if name == "overlay2scan": return f"scan {self._madeOn()}'s voxels"
        if name == "overlay2orig": return "the canonical anatomy's orig.mgz voxels"
        return "mm in the canonical anatomy"

    # ========================================================================
    def display(self, scanNum=None):
        """View: Show it in the PGL volume viewer, alone (no ROIs or other overlays offered), fully opaque: on the surfaces (the surface
        view, both hemispheres) when the session has them, else over the alignment anatomy's slices. The viewer does not save its
        settings when closed, so session.mri.display() opens as it did. scanNum: the scan to open, else the alignment anatomy (pglMRI._displayScan;
        the scan it was made on when there is none)."""
        if scanNum is None: scanNum = self._mri._displayScan(fallback=self._madeOn() if self.checkpoint is None else None)
        key = f"{self.productID}/{self.role}"
        try:
            return self._mri._openVolumeViewer(scanNum, rois=[], overlays=self._mri._viewerOverlays(only=[key]), chooseOverlay=key, remember=False)
        except Exception as error:
            pglMessages.warning(f"{self.productName}.{self.shortName} could not be shown: {pglMessages.formatError(error)}")
            return None

    # ========================================================================
    def print(self):
        """Information: Print what the overlay is (its product, name, colorbar label, colormap and range, what places it and the action
        that made it), then what you can do with it."""
        transform, placed = self.transform or {}, self._placedOn()
        if transform.get("matrix") is not None and not np.allclose(transform["matrix"], np.eye(4)): placed += f" (through its {transform['name']})"
        rows = [("Name", self.name), ("Colorbar", str(self.label).replace("\n", " ")), ("Colormap", self.colormap + (f", over {self.range[0]:g} to {self.range[1]:g}" if self.range else ""))]
        if self.cutoff is not None: rows.append(("Cutoff", f"values below {self.cutoff:g} hidden"))
        if self.shape: rows.append(("Grid", " × ".join(str(size) for size in self.shape)))
        rows += [("Placed on", placed), ("Made by", f"{self.actionName} (action {self.actionNum})")]
        if self.checkpoint is not None: rows.append(("From", f"checkpoint {self.checkpoint}, which holds this session's canonical anatomy"))
        if self._read is not None and self._read["frameNames"]: rows.append(("Frames", ", ".join(self._read["frameNames"])))
        pglMessages.print(f"pglMRIOverlay {self.productName}.{self.shortName}" + ("" if self.shortName == self.role else f" ({self.role})"))
        for heading, value in rows: pglMessages.print(f"  {heading:<9}: {value}")
        pglHelp.printCommands([("overlay.getScanData(scanNum)", "Its value at each voxel of a scan (x × y × z, NaN where it does not reach)"),
                               ("overlay.getScanData(scanNum)[roi.getMask(scanNum)]", "Its values in an ROI's voxels"),
                               ("overlay.getScanData(scanNum).reshape(-1)", "One value per voxel of session.mri.getDataMatrix(scanNum)"),
                               ("overlay.getData()", "Its values on its own grid"),
                               ("overlay.display()", "Show it in the volume viewer: on the surfaces, else over the alignment anatomy"),
                               ("overlay.product", "The product holding it (its print() lists what else it holds)")], more="overlay.getScanData")


################################################################
# Attribute access to a session's ROIs: session.mri.rois.benson.lV1
################################################################
class pglMRIROIs:
    """The session's ROI groups (session.mri.rois): rois.benson (or rois["benson"]) is a group, and rois.benson.lV1 its ROI (pglMRI.getROI).
    Names ignore case. The same ROIs as pglMRI.listROIs (the session's own, and those of the checkpoint holding its canonical anatomy).
    Printing it lists the groups and their ROIs."""

    def __init__(self, mri): object.__setattr__(self, "_mri", mri)

    def _group(self, group):
        name = next((key for key in self._mri.listROIs() if key.lower() == str(group).lower()), None)
        return None if name is None else _pglMRIROIGroup(self._mri, name)

    def __getattr__(self, group):
        if group.startswith("_"): raise AttributeError(group)
        found = self._group(group)
        if found is None: raise AttributeError(f"The session has no ROI group {group!r}. Its groups: {', '.join(self._mri.listROIs()) or 'none'}.")
        return found

    def __getitem__(self, group):
        found = self._group(group)
        if found is None: raise KeyError(group)
        return found

    def __iter__(self): return iter(list(self._mri.listROIs()))
    def __len__(self): return len(self._mri.listROIs())
    def __contains__(self, group): return self._group(group) is not None
    def __dir__(self): return list(self._mri.listROIs())

    def __repr__(self):
        table = self._mri._roiTable()
        if not table: return "No ROIs (an action such as pglActionsMRI.mriBensonAtlas makes them)."
        def where(group): return "".join(sorted({f" (from checkpoint {checkpoint})" for _, checkpoint in table[group].values() if checkpoint is not None}))
        return "\n".join(f"{group}{where(group)}: {', '.join(names)}" for group, names in self._mri.listROIs().items())

    # ========================================================================
    def print(self):
        """Information: Print the ROI groups and their ROIs, an atlas's by area and hemisphere (pglMRI.printROIs)."""
        self._mri.printROIs()


class _pglMRIROIGroup:
    """One ROI group of a session (session.mri.rois.benson): its ROIs by name (ignoring case), as pglMRIROI."""

    def __init__(self, mri, group): self._mri, self.group = mri, group

    def _names(self): return self._mri.listROIs().get(self.group, [])

    def __getattr__(self, name):
        if name.startswith("_"): raise AttributeError(name)
        if not any(key.lower() == name.lower() for key in self._names()):
            raise AttributeError(f"ROI group {self.group!r} has no ROI {name!r}. Its ROIs: {', '.join(self._names())}.")
        return self._mri.getROI(self.group, name)

    def __getitem__(self, name):
        if not any(key.lower() == str(name).lower() for key in self._names()): raise KeyError(name)
        return self._mri.getROI(self.group, name)

    def __iter__(self):
        table = self._mri._roiTable()
        return (self._mri._roiFromTable(table, self.group, name) for name in self._mri.listROIs().get(self.group, []))
    def __len__(self): return len(self._names())
    def __dir__(self): return list(self._names())
    def __repr__(self): return f"{self.group}: {', '.join(self._names())}"

    # ========================================================================
    def print(self):
        """Information: Print the group's ROIs."""
        print(repr(self))
