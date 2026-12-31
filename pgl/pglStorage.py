################################################################
#   filename: pglStorage.py
#    purpose: Standalone scientific file storage, integrity
#             verification, and figure export
#         by: JLG
#       date: Oct 5, 2026
################################################################

import hashlib
import json
import os
import posixpath
import re
import threading
from pathlib import Path

from fsspec import AbstractFileSystem
from fsspec.core import url_to_fs

from .pglMessages import pglMessages


class pglStorage:
    """Provide persistence operations independent of PostgreSQL.

    Public capabilities:
        Save/load standalone scientific matrix bundles.
        Export individual figures or vertically stacked figure rows.
        Hash files and copy files with byte-identity verification.
        Encode deterministic JSON and validate portable matrix contents.

    Database checkpoint publication, manifests, registered locations,
    lineage, and lifecycle operations belong to pglDatabase.

    Filesystem writes are not database transactions. Failed publication can
    leave incomplete files or directories. Individual methods document their
    completion and overwrite behavior.

    Runtime filesystem credentials are supplied by callers and are not
    written into matrix metadata by this class.
    """

    MATRIX_CONTRACT = "pgl.matrix.zarr.v1"
    MAX_METADATA_BYTES = 16 * 1024 * 1024
    # Saved action history grows with processing (MRI motion records keep
    # per-volume transforms), so archived history.json reads use this bound.
    MAX_HISTORY_BYTES = 512 * 1024 * 1024
    # Large enough that each SFTP read/write pipelines many 32 KB blocks.
    COPY_CHUNK_BYTES = 8 * 1024 * 1024

    # =====================================================================
    # PUBLIC API
    # =====================================================================

    # ---------------------------------------------------------------------
    # Scientific matrices: standalone publication and loading
    #
    # Called directly for filesystem-only persistence, and by pglDatabase
    # when publishing or opening separately registered matrix products.
    # These methods do not query or register database records.
    # ---------------------------------------------------------------------

    # +++++++++++++++++++++++++ saveDataMatrix +++++++++++++++++++++++++++++
    @classmethod
    def saveDataMatrix(cls, matrix, dataPath, *, filesystem=None, storageOptions=None, chunks=None):
        """Publish a new standalone Zarr matrix bundle.

        Creates:
            <dataPath>/matrix-<new UUID>/data.zarr/
            <dataPath>/matrix-<new UUID>/matrix.json

        matrix.json is written last and serves as the publication descriptor.
        A missing or invalid descriptor prevents normal loading.

        Usage:
            savedPath = pglStorage.saveDataMatrix(matrix, "~/data/matrices")
            savedPath = pglStorage.saveDataMatrix(matrix, remoteRoot, filesystem=filesystem)

        Called by:
            Users saving standalone matrices.
            pglDatabase when publishing session or dataset products.

        Parameters:
            matrix:
                A pglDataMatrix with xarray scientific contents.
            dataPath:
                Parent directory for a new UUID-named bundle.
            filesystem:
                Optional resolved fsspec filesystem.
            storageOptions:
                Options for resolving dataPath when filesystem is omitted.
            chunks:
                Optional xarray chunk specification applied before writing.

        Returns:
            Filesystem-qualified path of the newly published bundle.

        Reads scientific arrays to write Zarr. Validates metadata and encoding
        first, but does not perform a full read-back verification of Zarr data.

        Does not change the working matrix's revision ID or register SQL rows.
        Lightweight identity defaults may be initialized during serialization.

        Existing bundles are not intentionally overwritten. Failure may leave
        an incomplete bundle. Concurrent mutation of the matrix is unsupported.
        Exceptions propagate.
        """
        from uuid import uuid4

        import xarray as xr

        from .pglData import pglDataMatrix
        from .pglSerialize import pglSerialize

        if not isinstance(matrix, pglDataMatrix):
            raise TypeError("matrix must be a pglDataMatrix.")

        cls.requireSafeSave(matrix)
        data = matrix.requireData()
        cls.validateDataMatrixEncoding(data)

        filesystem, root = cls._resolveStoragePath(dataPath, filesystem=filesystem, storageOptions=storageOptions, label="dataPath")
        revisionID = str(uuid4())
        bundlePath = posixpath.join(root, f"matrix-{revisionID}")
        zarrPath = posixpath.join(bundlePath, "data.zarr")

        # Materialize lightweight identity defaults before strict encoding.
        # Do not manufacture new construction provenance during saving.
        _ = matrix.uuid
        _ = matrix.pglVersion
        _ = matrix.github

        sourceMetadataText = matrix.toJSON(strict=True)
        metadataObject = pglSerialize.fromJSON(sourceMetadataText, strict=True)

        if type(metadataObject) is not type(matrix):
            raise TypeError("Matrix metadata restored as a different class.")

        if metadataObject.data is not None:
            raise ValueError("Matrix restoration must not construct scientific data.")

        metadataObject.matrixRevisionID = revisionID

        # A fresh artifact must not inherit a possibly stale content hash.
        metadataObject.contentHash = None
        metadataObject.hashAlgorithm = None
        metadataObject.hashSchemaVersion = None

        publishedMetadataText = metadataObject.toJSON(strict=True)
        restoredMetadata = pglSerialize.fromJSON(publishedMetadataText, strict=True)

        if restoredMetadata.toJSON(strict=True) != publishedMetadataText:
            raise ValueError("Published matrix metadata did not round-trip exactly.")

        if isinstance(data, xr.DataArray):
            valueName = "__pgl_matrix_values__"

            while valueName in data.coords or valueName in data.sizes:
                valueName += "_"

            persisted = data.to_dataset(name=valueName)
            kind = "DataArray"
            arrayName = data.name
        else:
            persisted = data
            kind = "Dataset"
            valueName = None
            arrayName = None

        # Remove backend-specific encoding without changing the source object.
        persisted = persisted.drop_encoding()

        if chunks is not None:
            persisted = persisted.chunk(chunks)

        descriptor = {
            "contractVersion": cls.MATRIX_CONTRACT,
            "zarrFormat": 2,
            "matrixRevisionID": revisionID,
            "kind": kind,
            "valueName": valueName,
            "arrayName": arrayName,
            "metadata": json.loads(publishedMetadataText),
        }

        # Preserve the existing matrix descriptor representation. Database
        # comparisons may use encodeJSON() for canonical structural comparison.
        descriptorBytes = json.dumps(descriptor, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")

        if len(descriptorBytes) > cls.MAX_METADATA_BYTES:
            raise ValueError("Matrix descriptor exceeds the metadata size limit.")

        if filesystem.exists(bundlePath):
            raise FileExistsError(bundlePath)

        filesystem.makedirs(bundlePath, exist_ok=False)
        mapper = filesystem.get_mapper(zarrPath)

        # Preserve zeros and Boolean False as values, not missing sentinels.
        # Floating-point NaNs remain scientific array values.
        encoding = {name: {"_FillValue": None} for name in persisted.variables}
        persisted.to_zarr(mapper, mode="w-", consolidated=True, zarr_format=2, encoding=encoding)

        # Detect bookkeeping and attachment changes before publishing.
        # This cannot detect every in-place mutation of scientific arrays.
        cls.requireSafeSave(matrix)

        if matrix.data is not data or matrix.toJSON(strict=True) != sourceMetadataText:
            raise ValueError("Matrix attachment or metadata changed during publication.")

        descriptorPath = posixpath.join(bundlePath, "matrix.json")

        with filesystem.open(descriptorPath, "xb") as target:
            if target.write(descriptorBytes) != len(descriptorBytes):
                raise OSError("Incomplete matrix publication descriptor write.")

        return filesystem.unstrip_protocol(bundlePath)

    # +++++++++++++++++++++++++ loadDataMatrix +++++++++++++++++++++++++++++
    @classmethod
    def loadDataMatrix(cls, dataPath, *, filesystem=None, storageOptions=None):
        """Open a standalone matrix with lazy Zarr-backed scientific variables.

        Usage:
            matrix = pglStorage.loadDataMatrix(savedBundlePath)

        Called by:
            Users opening standalone matrix bundles.
            pglDatabase after resolving and checking a registered revision.

        dataPath identifies the bundle directory containing matrix.json and
        data.zarr, not the parent directory supplied to saveDataMatrix().

        Reads the descriptor and consolidated Zarr metadata. Does not scan
        scientific values or calculate payload hashes.

        Dimension indexes are not created automatically, avoiding eager
        coordinate reads. Label-based selection may require set_xindex().

        Returns:
            A restored pglDataMatrix with lazy scientific contents.

        The wrapper class must already be imported for strict restoration.
        Call matrix.close() when its resources are no longer needed.

        Does not connect to PostgreSQL or confirm catalog correspondence.
        Runtime credentials are not added to serialized metadata.
        Exceptions propagate; opened xarray resources are closed on failure.
        """
        filesystem, root = cls._resolveStoragePath(dataPath, filesystem=filesystem, storageOptions=storageOptions, label="dataPath")
        descriptor = cls._readMatrixDescriptor(filesystem, root)
        return cls._openMatrixPayload(filesystem, root, descriptor)

    # ++++++++++++++++++++++++ _openMatrixPayload ++++++++++++++++++++++++
    @classmethod
    def _openMatrixPayload(cls, filesystem, root, descriptor, *, store=None):
        """Restore a matrix and its lazy reader using a verified descriptor. store: the Zarr store of its data.zarr to read instead of
        filesystem's (e.g. pglDatabase's _pglMatrixFill, keeping what it reads in the cache)."""
        import xarray as xr

        matrix = cls._restoreMatrixMetadata(descriptor)

        mapper = store if store is not None else filesystem.get_mapper(posixpath.join(root, "data.zarr"))
        opened = xr.open_zarr(mapper, consolidated=True, chunks={}, mask_and_scale=False, decode_times=False, decode_timedelta=False, create_default_indexes=False)

        try:
            if descriptor["kind"] == "DataArray":
                valueName = descriptor["valueName"]

                if set(opened.data_vars) != {valueName}:
                    raise ValueError("DataArray payload has unexpected scientific variables.")

                data = opened[valueName].rename(descriptor["arrayName"])
                data.set_close(opened.close)
            else:
                data = opened

            cls.validateDataMatrixEncoding(data)
            matrix.data = data

            # Remember the restored data so a later checkpoint save can
            # reference this revision when the matrix is unchanged
            # (pglDataMatrix.isUnchangedRestoredRevision).
            matrix._markRestored(data)

            # A runtime origin reference, not a claim that exposed arrays
            # remain unchanged after loading.
            matrix._payloadReference = {
                "contractVersion": descriptor["contractVersion"],
                "matrixRevisionID": descriptor["matrixRevisionID"],
                "path": filesystem.unstrip_protocol(root),
            }

            return matrix

        except BaseException:
            opened.close()
            raise

    # ++++++++++++++++++++++++ _restoreMatrixMetadata ++++++++++++++++++++++++
    @staticmethod
    def _restoreMatrixMetadata(descriptor):
        """Restore the matrix wrapper from a validated descriptor without opening Zarr."""
        from .pglData import pglDataMatrix
        from .pglSerialize import pglSerialize

        matrix = pglSerialize.fromJSON(json.dumps(descriptor["metadata"], allow_nan=False), strict=True)
        if not isinstance(matrix, pglDataMatrix):
            raise TypeError("Descriptor metadata did not restore a pglDataMatrix.")
        if matrix.data is not None:
            raise ValueError("Metadata restoration unexpectedly attached scientific data.")
        if matrix.matrixRevisionID != descriptor["matrixRevisionID"]:
            raise ValueError("Matrix revision disagrees with its descriptor.")

        return matrix
        
    @classmethod
    def inventoryDataMatrixBundle(cls, dataPath, *, filesystem=None, storageOptions=None, expectedDescriptor=None, expectedFiles=None, progress=None):
        """Inventory current matrix-bundle bytes without opening scientific arrays.

        Reads bounded JSON metadata and streams every stored file for SHA-256.
        Requires individual Zarr metadata to match consolidated metadata.

        expectedDescriptor:
            Optional catalog descriptor to compare structurally.

        expectedFiles:
            Optional prior inventory: sorted records containing exactly
            name, sha256, and size_bytes. Requires exact file-set/byte equality.

        Returns:
            descriptor: Validated standalone publication descriptor.
            files: Sorted bundle-relative byte identities.
            bundleBytes: Sum of actual hashed file sizes.

        This establishes an observed stored-byte inventory, NOT complete Zarr
        semantic validity, required-chunk coverage, or integrity since original
        publication. Those require additional validation or trusted prior hashes.

        Detectable symlinks and special entries are rejected. Generic backend
        safety depends on accurate ls() metadata; local paths receive explicit
        symlink checks. Listings must be authoritative and complete.

        Concurrent mutation is unsupported. Repeated listing/size checks detect
        some changes but do not provide an atomic filesystem snapshot.

        Does not query SQL, decode chunks, construct matrices, write files, or
        close a caller-supplied filesystem. Errors propagate.
        Optional progress:
            A pglProgress-compatible reporter supporting call() and section().
            Reports this helper's work only; never finishes the parent display.
            Caller callback errors propagate like the existing hash/copy helpers.

        """
        from copy import deepcopy

        if progress is not None: progress(0, "Listing and validating matrix metadata")

        from fsspec.implementations.local import LocalFileSystem

        filesystem, root = cls._resolveStoragePath(
            dataPath,
            filesystem=filesystem,
            storageOptions=storageOptions,
            label="matrix bundle",
        )
        root = root.rstrip("/")
        if not root: raise ValueError("A matrix bundle cannot be the filesystem root.")

        def validateName(name):
            """Require a portable bundle-relative POSIX filename."""
            if (
                not isinstance(name, str) or not name
                or name.startswith("/") or "\\" in name
                or any(character in name for character in ("\x00", "\n", "\r"))
                or any(part in ("", ".", "..") for part in name.split("/"))
            ):
                raise ValueError(f"Invalid matrix inventory filename: {name!r}")

        def requireLocalPathSafe(path):
            """Reject local symlinks, including symlinked ancestor directories."""
            if isinstance(filesystem, LocalFileSystem):
                localPath = Path(path).absolute()
                for candidate in (localPath, *localPath.parents):
                    if candidate.is_symlink():
                        raise ValueError(f"Symlinked matrix inventory path: {candidate}")

        def listFiles():
            """Enumerate through immediate children without silently skipping entries."""
            requireLocalPathSafe(root)
            if not filesystem.isdir(root): raise NotADirectoryError(root)

            pending = [root]
            visited = set()
            files = {}

            while pending:
                directory = pending.pop()
                if directory in visited: raise ValueError("Repeated matrix bundle directory.")
                visited.add(directory)

                for entry in filesystem.ls(directory, detail=True):
                    path = filesystem._strip_protocol(entry["name"])
                    relativeName = posixpath.relpath(path, root)
                    validateName(relativeName)

                    # A backend must return immediate children of this directory.
                    if posixpath.dirname(path.rstrip("/")) != directory:
                        raise ValueError("Backend listing returned a non-child bundle entry.")

                    requireLocalPathSafe(path)
                    if entry.get("islink") or entry.get("type") in ("link", "symlink"):
                        raise ValueError(f"Symlink inside matrix bundle: {relativeName}")

                    if relativeName != "matrix.json" and relativeName != "data.zarr" and not relativeName.startswith("data.zarr/"):
                        raise ValueError(f"Unexpected matrix bundle entry: {relativeName}")

                    kind = entry.get("type")
                    if kind == "directory":
                        if relativeName == "matrix.json":
                            raise ValueError("matrix.json must be a file.")
                        pending.append(path)
                    elif kind == "file":
                        if relativeName == "data.zarr":
                            raise ValueError("data.zarr must be a directory.")
                        if relativeName in files:
                            raise ValueError("Duplicate matrix bundle filename.")
                        size = entry.get("size")
                        if type(size) is not int or size < 0:
                            raise ValueError("Backend returned an invalid file size.")
                        files[relativeName] = size
                    else:
                        raise ValueError(f"Unsupported bundle entry type: {relativeName}")

            required = {
                "matrix.json",
                "data.zarr/.zgroup",
                "data.zarr/.zattrs",
                "data.zarr/.zmetadata",
            }
            if not required.issubset(files):
                raise ValueError("Matrix bundle lacks required descriptor/Zarr metadata.")

            return files

        def readJSON(name):
            """Read bounded metadata, rejecting duplicate keys and nonfinite numbers."""
            def uniqueKeys(pairs):
                result = {}
                for key, value in pairs:
                    if key in result: raise ValueError(f"Duplicate JSON key in {name}: {key!r}")
                    result[key] = value
                return result

            def rejectConstant(value):
                raise ValueError(f"Invalid JSON constant in {name}: {value}")

            with filesystem.open(posixpath.join(root, name), "rb") as source:
                content = source.read(cls.MAX_METADATA_BYTES + 1)
            if len(content) > cls.MAX_METADATA_BYTES:
                raise ValueError(f"Matrix metadata exceeds the size limit: {name}")

            document = json.loads(content, object_pairs_hook=uniqueKeys, parse_constant=rejectConstant)
            # Also reject nonfinite numbers produced by oversized JSON exponents.
            cls.encodeJSON(document)
            return document, {
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
            }

        # Validate prior verification evidence before any payload hashing.
        priorFiles = None
        if expectedFiles is not None:
            if type(expectedFiles) is not list:
                raise TypeError("expectedFiles must be a list or None.")

            priorFiles = {}
            names = []
            for record in expectedFiles:
                if type(record) is not dict or set(record) != {"name", "sha256", "size_bytes"}:
                    raise ValueError("Invalid expected matrix file record.")
                name = record["name"]
                validateName(name)
                if not isinstance(record["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None:
                    raise ValueError("Invalid expected matrix SHA-256.")
                if type(record["size_bytes"]) is not int or record["size_bytes"] < 0:
                    raise ValueError("Invalid expected matrix file size.")
                names.append(name)
                priorFiles[name] = dict(record)

            if names != sorted(set(names)):
                raise ValueError("Expected matrix filenames must be unique and sorted.")

        if expectedDescriptor is not None:
            cls._validateMatrixDescriptor(expectedDescriptor)
            expectedDescriptor = deepcopy(expectedDescriptor)

        before = listFiles()
        descriptor, descriptorIdentity = readJSON("matrix.json")
        cls._validateMatrixDescriptor(descriptor)

        if expectedDescriptor is not None and cls.encodeJSON(descriptor) != cls.encodeJSON(expectedDescriptor):
            raise ValueError("Stored matrix descriptor differs from catalog metadata.")

        consolidated, consolidatedIdentity = readJSON("data.zarr/.zmetadata")
        if (
            type(consolidated) is not dict
            or set(consolidated) != {"metadata", "zarr_consolidated_format"}
            or type(consolidated["zarr_consolidated_format"]) is not int
            or consolidated["zarr_consolidated_format"] != 1
            or type(consolidated["metadata"]) is not dict
        ):
            raise ValueError("Unsupported consolidated Zarr metadata.")

        metadata = consolidated["metadata"]
        metadataNames = set()
        metadataIdentities = {
            "matrix.json": descriptorIdentity,
            "data.zarr/.zmetadata": consolidatedIdentity,
        }

        for relativeName, expectedDocument in metadata.items():
            validateName(relativeName)
            if posixpath.basename(relativeName) not in {".zgroup", ".zattrs", ".zarray"}:
                raise ValueError("Unexpected consolidated Zarr metadata key.")

            name = f"data.zarr/{relativeName}"
            if name not in before:
                raise ValueError(f"Consolidated metadata has no stored counterpart: {name}")

            document, identity = readJSON(name)
            if type(document) is not dict:
                raise ValueError(f"Zarr metadata must contain an object: {name}")
            if cls.encodeJSON(document) != cls.encodeJSON(expectedDocument):
                raise ValueError(f"Consolidated and individual metadata disagree: {name}")

            metadataNames.add(name)
            metadataIdentities[name] = identity

        actualMetadataNames = {
            name for name in before
            if name.startswith("data.zarr/")
            and posixpath.basename(name) in {".zgroup", ".zattrs", ".zarray"}
        }
        if metadataNames != actualMetadataNames:
            raise ValueError("Consolidated metadata does not cover all stored Zarr metadata.")

        group = metadata.get(".zgroup")
        if type(group) is not dict or type(group.get("zarr_format")) is not int or group["zarr_format"] != 2:
            raise ValueError("Expected a Zarr format 2 root group.")

        records = []
        names = sorted(before)
        hashProgress = progress.section(0.05, 0.95) if progress is not None else None

        # Hash every stored file in one batch (server-side over SSH).
        identities = cls.hashFiles(
            filesystem, [posixpath.join(root, name) for name in names],
            progress=hashProgress, expectedSizes=[before[name] for name in names],
            description="Hashing stored matrix files",
        )
        for name, identity in zip(names, identities):
            if identity["size_bytes"] != before[name]:
                raise ValueError(f"Matrix file size changed during inventory: {name}")
            if name in metadataIdentities and identity != metadataIdentities[name]:
                raise ValueError(f"Matrix metadata changed during inventory: {name}")

            record = {"name": name, **identity}
            if priorFiles is not None and priorFiles.get(name) != record:
                raise ValueError(f"Matrix bytes differ from the expected inventory: {name}")
            records.append(record)

        if priorFiles is not None and set(priorFiles) != set(before):
            raise ValueError("Matrix file set differs from the expected inventory.")
        if progress is not None: progress(0.95, "Rechecking matrix file inventory")
        if listFiles() != before:
            raise ValueError("Matrix file inventory changed while hashing.")
        if progress is not None: progress(1, "Matrix byte inventory verified")

        return {
            "descriptor": descriptor,
            "files": records,
            "bundleBytes": sum(record["size_bytes"] for record in records),
        }
        
    @classmethod
    def inventoryDataMatrixBundleLayout(
        cls, dataPath, *, requireAllChunks, filesystem=None,
        storageOptions=None, expectedDescriptor=None, expectedFiles=None, progress=None,
    ):
        """Inventory stored bytes and validate the supported matrix chunk layout.

        Reuses inventoryDataMatrixBundle(); does not change its byte-inventory
        contract. Supports a flat Zarr-v2 group containing portable arrays.

        requireAllChunks:
            Required explicit Boolean policy.
            True: reject absent grid chunks, including an absent scalar chunk.
            False: report absent grid chunks without interpreting their values.

            Strict coverage is an eligibility policy, not proof that a sparse
            Zarr store is corrupt. No missing scientific values are inferred.

        Returns the existing descriptor/files/bundleBytes fields plus:
            layout:
                policy and aggregate chunk counts.
                arrays: sorted per-array schema and chunk counts.

        Validates:
            Flat group/array hierarchy and consolidated metadata coverage
            through the existing byte-inventory helper.
            Array shape, chunks, portable stored dtype, order, and separator.
            xarray dimension metadata and consistent dimension lengths.
            DataArray valueName correspondence.
            Canonical chunk keys, dimensionality, bounds, and optional coverage.

        Codec configurations receive structural checks only. Fill-value
        semantics, codec availability, encoded chunk contents, scientific
        values, and complete xarray reconstruction are NOT validated.

        Metadata read here is bound to the returned byte inventory by SHA-256.
        Concurrent mutation remains unsupported; this is not an atomic snapshot.

        Does not query SQL, decode chunks, construct matrices, write files,
        close caller-owned filesystems, or set bundleInventoryComplete.
        Optional progress:
            A pglProgress-compatible reporter supporting call() and section().
            Reports this helper's work only; never finishes the parent display.
            Caller callback errors propagate like the existing hash/copy helpers.

        """
        import hashlib
        import json
        import math
        import posixpath
        import re

        import numpy as np

        if type(requireAllChunks) is not bool:
            raise TypeError("requireAllChunks must be an explicit Boolean.")

        filesystem, root = cls._resolveStoragePath(
            dataPath,
            filesystem=filesystem,
            storageOptions=storageOptions,
            label="matrix bundle",
        )
        root = root.rstrip("/")

        inventory = cls.inventoryDataMatrixBundle(
            root,
            filesystem=filesystem,
            expectedDescriptor=expectedDescriptor,
            expectedFiles=expectedFiles,
            progress=progress.section(0, 0.90) if progress is not None else None,
        )
        if progress is not None: progress(0.90, "Validating matrix array and chunk layout")
        records = {record["name"]: record for record in inventory["files"]}

        # The existing helper parsed this exact metadata with bounded reads,
        # duplicate-key rejection, and strict JSON validation. Bind this second
        # read to those inventoried bytes before using its contents.
        metadataName = "data.zarr/.zmetadata"
        with filesystem.open(posixpath.join(root, metadataName), "rb") as source:
            content = source.read(cls.MAX_METADATA_BYTES + 1)

        if len(content) > cls.MAX_METADATA_BYTES:
            raise ValueError("Consolidated Zarr metadata exceeds the size limit.")

        metadataRecord = records[metadataName]
        if (
            len(content) != metadataRecord["size_bytes"]
            or hashlib.sha256(content).hexdigest() != metadataRecord["sha256"]
        ):
            raise ValueError("Consolidated metadata changed after byte inventory.")

        metadata = json.loads(content)["metadata"]

        def validateSchemaName(value, label):
            """Use the writer's portable variable/dimension name restrictions."""
            if (
                not isinstance(value, str) or not value or value in (".", "..")
                or any(character in value for character in ("/", "\\", "\x00"))
            ):
                raise ValueError(f"Invalid {label}: {value!r}")

        def validateCodecConfig(config, label):
            """Check configuration structure without importing/constructing codecs."""
            if (
                type(config) is not dict
                or not isinstance(config.get("id"), str)
                or not config["id"]
            ):
                raise ValueError(f"Invalid {label} codec configuration.")

        # saveDataMatrix writes an xarray Dataset at the root, not nested groups.
        arrayNames = set()
        for name in metadata:
            if name in (".zgroup", ".zattrs"): continue

            parts = name.split("/")
            if len(parts) != 2 or parts[1] not in (".zarray", ".zattrs"):
                raise ValueError(f"Unsupported matrix metadata hierarchy: {name}")

            validateSchemaName(parts[0], "array name")
            arrayNames.add(parts[0])

        arrays = {}
        dimensionSizes = {}
        requiredFields = {
            "zarr_format", "shape", "chunks", "dtype", "compressor",
            "fill_value", "order", "filters",
        }
        allowedFields = requiredFields | {"dimension_separator"}

        for arrayName in sorted(arrayNames):
            arrayKey = f"{arrayName}/.zarray"
            attrsKey = f"{arrayName}/.zattrs"

            if arrayKey not in metadata or attrsKey not in metadata:
                raise ValueError(f"Array lacks .zarray or .zattrs metadata: {arrayName}")

            array = metadata[arrayKey]
            attrs = metadata[attrsKey]

            if (
                not requiredFields.issubset(array)
                or not set(array).issubset(allowedFields)
                or type(array["zarr_format"]) is not int
                or array["zarr_format"] != 2
            ):
                raise ValueError(f"Unsupported Zarr array metadata: {arrayName}")

            shape = array["shape"]
            chunks = array["chunks"]
            if (
                type(shape) is not list or type(chunks) is not list
                or len(shape) != len(chunks)
                or any(type(size) is not int or size < 0 for size in shape)
                or any(type(size) is not int or size <= 0 for size in chunks)
            ):
                raise ValueError(f"Invalid array shape/chunks: {arrayName}")

            # Validate dtype metadata only; do not allocate an array.
            dtypeText = array["dtype"]
            if not isinstance(dtypeText, str):
                raise ValueError(f"Unsupported stored dtype: {arrayName}")

            try:
                dtype = np.dtype(dtypeText)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid stored dtype: {arrayName}") from error

            if (
                dtype.fields is not None or dtype.subdtype is not None
                or dtype.kind not in "biufU" or dtype.itemsize <= 0
                or (dtype.kind == "f" and dtype.itemsize not in (2, 4, 8))
            ):
                raise ValueError(f"Unsupported stored dtype for {arrayName}: {dtypeText}")

            order = array["order"]
            separator = array.get("dimension_separator", ".")
            if order not in ("C", "F") or separator not in (".", "/"):
                raise ValueError(f"Invalid array order or dimension separator: {arrayName}")

            if array["compressor"] is not None:
                validateCodecConfig(array["compressor"], f"{arrayName} compressor")

            filters = array["filters"]
            if filters is not None:
                if type(filters) is not list:
                    raise ValueError(f"Invalid filters for array: {arrayName}")
                for config in filters:
                    validateCodecConfig(config, f"{arrayName} filter")

            dimensions = attrs.get("_ARRAY_DIMENSIONS")
            if type(dimensions) is not list or len(dimensions) != len(shape):
                raise ValueError(f"Invalid _ARRAY_DIMENSIONS for array: {arrayName}")

            for dimension, size in zip(dimensions, shape):
                validateSchemaName(dimension, "dimension name")
                if dimension in dimensionSizes and dimensionSizes[dimension] != size:
                    raise ValueError(f"Inconsistent stored dimension length: {dimension}")
                dimensionSizes[dimension] = size

            chunkGrid = [
                (size + chunk - 1) // chunk
                for size, chunk in zip(shape, chunks)
            ]
            arrays[arrayName] = {
                "name": arrayName,
                "shape": list(shape),
                "chunks": list(chunks),
                "dimensions": list(dimensions),
                "dtype": dtypeText,
                "order": order,
                "dimensionSeparator": separator,
                "chunkGrid": chunkGrid,
                # Scalars have one grid chunk; zero-length axes yield zero.
                "expectedChunkCount": math.prod(chunkGrid),
                "observedChunkCount": 0,
            }

        descriptor = inventory["descriptor"]
        if descriptor["kind"] == "DataArray" and descriptor["valueName"] not in arrays:
            raise ValueError("DataArray descriptor valueName has no stored array.")

        metadataFiles = {
            "matrix.json", "data.zarr/.zmetadata",
            *(f"data.zarr/{name}" for name in metadata),
        }

        for name in records:
            if name in metadataFiles: continue

            if not name.startswith("data.zarr/"):
                raise ValueError(f"Unexpected matrix file: {name}")

            relativeName = name[len("data.zarr/"):]
            parts = relativeName.split("/", 1)
            if len(parts) != 2 or parts[0] not in arrays:
                raise ValueError(f"Stored file has no owning array: {name}")

            array = arrays[parts[0]]
            chunkKey = parts[1]

            if not array["shape"]:
                if chunkKey != "0":
                    raise ValueError(f"Invalid scalar chunk key: {name}")
            else:
                coordinates = chunkKey.split(array["dimensionSeparator"])
                if (
                    len(coordinates) != len(array["shape"])
                    or any(
                        re.fullmatch(r"0|[1-9][0-9]*", coordinate) is None
                        for coordinate in coordinates
                    )
                ):
                    raise ValueError(f"Invalid chunk key: {name}")

                if any(
                    int(coordinate) >= bound
                    for coordinate, bound in zip(coordinates, array["chunkGrid"])
                ):
                    raise ValueError(f"Chunk coordinate outside array grid: {name}")

            array["observedChunkCount"] += 1

        arrayReports = []
        for arrayName in sorted(arrays):
            array = arrays[arrayName]
            array["missingChunkCount"] = (
                array["expectedChunkCount"] - array["observedChunkCount"]
            )

            # Canonical keys and unique filenames guarantee unique coordinates.
            # Count equality therefore establishes grid coverage without building
            # or iterating over every theoretically possible chunk coordinate.
            if array["missingChunkCount"] < 0:
                raise ValueError(f"Too many stored chunks for array: {arrayName}")

            if requireAllChunks and array["missingChunkCount"]:
                raise ValueError(
                    f"Strict chunk coverage failed for {arrayName}: "
                    f"{array['missingChunkCount']} grid chunk(s) absent."
                )

            arrayReports.append(array)

        expectedCount = sum(array["expectedChunkCount"] for array in arrayReports)
        observedCount = sum(array["observedChunkCount"] for array in arrayReports)
        if progress is not None: progress(1, "Matrix byte inventory and layout verified")

        return {
            **inventory,
            "layout": {
                "requireAllChunks": requireAllChunks,
                "allGridChunksPresent": expectedCount == observedCount,
                "expectedChunkCount": expectedCount,
                "observedChunkCount": observedCount,
                "missingChunkCount": expectedCount - observedCount,
                "arrays": arrayReports,
            },
        }
        
    @classmethod
    def copyDataMatrixBundle(
        cls, dataPath, destinationPath, *, expectedDescriptor, expectedFiles,
        requireAllChunks, sourceFilesystem=None, destinationFilesystem=None,
        sourceStorageOptions=None, destinationStorageOptions=None, progress=None,
    ):
        """Copy a matrix bundle unchanged against previously captured identities.

        destinationPath:
            Exact new bundle path, not a parent directory. Its parent must
            already exist. Existing destinations are rejected, never reused.

        expectedDescriptor / expectedFiles:
            Required catalog/publication descriptor and captured byte inventory.
            Source preflight, streamed copying, read-back verification, and
            final destination inventory must agree with this evidence.

        requireAllChunks:
            Required explicit Boolean coverage policy. Passed unchanged to
            source and destination layout validation.

        Returns:
            destinationPath: Filesystem-qualified copied bundle path.
            inventory: Verified destination descriptor/files/bytes/layout.

        Copies stored bytes without generating a revision UUID, rewriting
        provenance, decoding chunks, or constructing scientific arrays.

        Copies matrix.json last, but this is NOT atomic publication. A failure
        during or after its copy may leave a descriptor at the destination.
        Successful return is required before later catalog registration.
        No SQL registration or bundleInventoryComplete promotion occurs here.

        Failure retains all created directories and partial files. Nothing is
        deleted, rolled back, retried, or silently substituted.

        Local destination paths receive ancestor-symlink checks. Generic
        backend safety depends on authoritative metadata and exclusive-create
        semantics. Concurrent writers/mutation and aliased remote namespaces
        are unsupported. Overlap checks cover local paths and matching
        filesystem instances; they do not establish arbitrary remote identity.

        Does not close caller-supplied or fsspec-resolved filesystems.
        Errors propagate.
        Optional progress:
            A pglProgress-compatible reporter supporting call() and section().
            Reports this helper's work only; never finishes the parent display.
            Caller callback errors propagate like the existing hash/copy helpers.

        """
        from copy import deepcopy
        from .pglProgress import pglProgress
        from pathlib import Path
        import posixpath

        from fsspec.implementations.local import LocalFileSystem

        if type(requireAllChunks) is not bool:
            raise TypeError("requireAllChunks must be an explicit Boolean.")
        if expectedDescriptor is None or expectedFiles is None:
            raise ValueError("A captured descriptor and file inventory are required.")

        # Snapshot caller evidence before filesystem work. The inventory helper
        # validates its full structure, ordering, hashes, and catalog contract.
        expectedDescriptor = deepcopy(expectedDescriptor)
        expectedFiles = deepcopy(expectedFiles)

        sourceFilesystem, sourceRoot = cls._resolveStoragePath(
            dataPath,
            filesystem=sourceFilesystem,
            storageOptions=sourceStorageOptions,
            label="source matrix bundle",
        )
        destinationFilesystem, destinationRoot = cls._resolveStoragePath(
            destinationPath,
            filesystem=destinationFilesystem,
            storageOptions=destinationStorageOptions,
            label="destination matrix bundle",
        )
        sourceRoot = sourceRoot.rstrip("/")
        destinationRoot = destinationRoot.rstrip("/")

        if not sourceRoot or not destinationRoot:
            raise ValueError("A matrix bundle cannot be the filesystem root.")

        def requireDestinationSafe(path):
            """Reject local symlinked ancestors without resolving them away."""
            if isinstance(destinationFilesystem, LocalFileSystem):
                localPath = Path(path).absolute()
                for candidate in (localPath, *localPath.parents):
                    if candidate.is_symlink():
                        raise ValueError(f"Symlinked matrix destination path: {candidate}")

        def pathsOverlap(first, second):
            """Compare normalized paths within an already identified namespace."""
            first = posixpath.normpath(first)
            second = posixpath.normpath(second)
            return (
                first == second
                or first.startswith(second.rstrip("/") + "/")
                or second.startswith(first.rstrip("/") + "/")
            )

        requireDestinationSafe(destinationRoot)

        bothLocal = (
            isinstance(sourceFilesystem, LocalFileSystem)
            and isinstance(destinationFilesystem, LocalFileSystem)
        )
        if bothLocal:
            first = str(Path(sourceRoot).absolute())
            second = str(Path(destinationRoot).absolute())
            if pathsOverlap(first, second):
                raise ValueError("Source and destination matrix paths must not overlap.")
        elif sourceFilesystem is destinationFilesystem:
            if pathsOverlap(sourceRoot, destinationRoot):
                raise ValueError("Source and destination matrix paths must not overlap.")

        if destinationFilesystem.exists(destinationRoot):
            raise FileExistsError(destinationRoot)

        parent = posixpath.dirname(destinationRoot) or "."
        requireDestinationSafe(parent)
        if not destinationFilesystem.isdir(parent):
            raise NotADirectoryError(
                f"Matrix destination parent must already exist: {parent}"
            )

        # Fail before creating a destination if the source no longer matches
        # the evidence captured by export inspection.
        sourceInventory = cls.inventoryDataMatrixBundleLayout(
            sourceRoot,
            filesystem=sourceFilesystem,
            expectedDescriptor=expectedDescriptor,
            expectedFiles=expectedFiles,
            requireAllChunks=requireAllChunks,
            progress=progress.section(0, 0.20) if progress is not None else None,
        )

        # These checks are defensive, not a concurrency/atomicity guarantee.
        requireDestinationSafe(destinationRoot)
        if destinationFilesystem.exists(destinationRoot):
            raise FileExistsError(destinationRoot)
        destinationFilesystem.makedirs(destinationRoot, exist_ok=False)
        requireDestinationSafe(destinationRoot)

        records = sourceInventory["files"]
        descriptorRecord = next(
            record for record in records if record["name"] == "matrix.json"
        )
        copyOrder = [
            record for record in records if record["name"] != "matrix.json"
        ] + [descriptorRecord]

        copyProgress = progress.section(0.20, 0.80) if progress is not None else None
        for record, fileProgress in pglProgress.fileSections(copyOrder, copyProgress):
            name = record["name"]
            target = posixpath.join(destinationRoot, name)
            requireDestinationSafe(target)

            cls.copyVerifiedFile(
                sourceFilesystem,
                posixpath.join(sourceRoot, name),
                destinationFilesystem,
                destinationRoot,
                {
                    "sha256": record["sha256"],
                    "size_bytes": record["size_bytes"],
                },
                objectKey=name,
                progress=fileProgress,
                verifyStored=False,  # the destination inventory below verifies every file
            )

        # Check the complete observed destination file set, metadata, hashes,
        # and layout rather than relying solely on per-file copy success.
        destinationInventory = cls.inventoryDataMatrixBundleLayout(
            destinationRoot,
            filesystem=destinationFilesystem,
            expectedDescriptor=expectedDescriptor,
            expectedFiles=expectedFiles,
            requireAllChunks=requireAllChunks,
            progress=progress.section(0.80, 0.99) if progress is not None else None,
        )
        if destinationInventory != sourceInventory:
            raise ValueError("Copied matrix inventory differs from source preflight.")
        if progress is not None: progress(1, "Matrix bundle copy verified")

        return {
            "destinationPath": destinationFilesystem.unstrip_protocol(destinationRoot),
            "inventory": destinationInventory,
        }

    # ---------------------------------------------------------------------
    # Figures: individual export and row collection
    #
    # Optional presentation output. Failures warn instead of failing the
    # scientific analysis. No database configuration is involved.
    # ---------------------------------------------------------------------

    # ++++++++++++++++++++++++++++ exportFig ++++++++++++++++++++++++++++++++
    @classmethod
    def exportFig(cls, fig, filename=None, *, filesystem=None, storageOptions=None, dpi=100, overwrite=True):
        """Export a Matplotlib figure or request browser display.

        Usage:
            pglStorage.exportFig(fig, "~/reports/result.png")
            pglStorage.exportFig(fig)

        Without filename:
            Render a temporary PNG and request a browser tab.
            Do not produce inline Jupyter display.
            Retain the temporary file for asynchronous browser access.

        With filename:
            Write through fsspec.
            Support PNG, SVG, PDF, JPEG, and WebP.
            Replace missing or unsupported extensions with .png.

        Plain local paths expand ~. Remote paths use backend semantics.
        Rendering completes before the destination is opened.

        Returns:
            Resolved output path, or temporary browser-image path.
            None on export/render failure.

        Browser-launch failure warns but returns the rendered image path.
        Writes are not transactional and may leave partial output.
        Exclusive creation depends on backend support when overwrite=False.

        Does not close, clear, or display the figure inline.
        """
        import tempfile
        import webbrowser
        from io import BytesIO

        from matplotlib.figure import Figure

        try:
            if not isinstance(fig, Figure):
                raise TypeError("fig must be a Matplotlib Figure.")

            if type(dpi) is not int or dpi <= 0:
                raise ValueError("dpi must be a positive integer.")

            if type(overwrite) is not bool:
                raise ValueError("overwrite must be a boolean.")

            displayOnly = filename is None
            outputFormat = "png"
            destination = None
            destinationFS = None

            if displayOnly:
                if filesystem is not None or storageOptions:
                    raise ValueError("Filesystem options require an export filename.")
            else:
                destinationFS, destination, outputFormat = cls._resolveFigureDestination(filename, filesystem=filesystem, storageOptions=storageOptions)
                cls._checkOutputDestination(destinationFS, destination, overwrite=overwrite)

            # Finish rendering before creating or truncating output.
            with BytesIO() as buffer:
                fig.savefig(buffer, format=outputFormat, dpi=dpi, facecolor="white", transparent=False)
                content = buffer.getvalue()

            if displayOnly:
                with tempfile.NamedTemporaryFile(prefix="pgl-figure-", suffix=".png", delete=False) as temporary:
                    if temporary.write(content) != len(content):
                        raise OSError("Incomplete temporary figure write.")

                    displayPath = Path(temporary.name).resolve()

                try:
                    opened = webbrowser.open(displayPath.as_uri(), new=2)
                except Exception:
                    opened = False

                if opened:
                    pglMessages.message(f"Requested browser display: {displayPath}")
                else:
                    pglMessages.warning(f"Could not open a browser. The figure is available at {displayPath}.", level=1)

                return str(displayPath)

            parent = posixpath.dirname(destination)

            if parent:
                destinationFS.makedirs(parent, exist_ok=True)

            mode = "wb" if overwrite else "xb"

            with destinationFS.open(destination, mode) as target:
                if target.write(content) != len(content):
                    raise OSError("Incomplete figure write.")

            pglMessages.message(f"Figure exported as {outputFormat.upper()}: {posixpath.basename(destination)}")
            return destination

        except FileExistsError:
            pglMessages.warning("Figure export skipped: the output file already exists. Use overwrite=True to replace it.", level=1)
            return None

        except IsADirectoryError:
            pglMessages.warning("Figure export skipped: the destination is a directory. Supply a filename such as evoked.png.", level=1)
            return None

        except Exception as error:
            # Backend exception text can expose credentials or signed URLs.
            # KeyboardInterrupt and SystemExit still propagate.
            pglMessages.warning(f"Could not export/display figure ({type(error).__name__}). Check the figure, filename, format support, storage options, and permissions. Processing will continue.", level=1)
            return None

    # ++++++++++++++++++++++++++ exportFigRows ++++++++++++++++++++++++++++++
    @staticmethod
    def exportFigRows(filename=None, *, filesystem=None, storageOptions=None, dpi=100, overwrite=True, maxPixels=100_000_000):
        """Create a collector that exports figure rows as one PNG.

        Usage:
            with pglStorage.exportFigRows("report.png") as output:
                output.add(firstFigure)
                output.add(secondFigure)
                output.finish()

        add() renders each figure immediately to temporary storage.
        finish() explicitly assembles and publishes the combined image.
        Leaving the with block only cleans up; it does not auto-publish.

        filename=None creates a silent no-op collector.
        Does not open a browser or produce inline display.
        Does not close the supplied figures.

        Returns:
            A pglFigureRowExport collector.

        maxPixels limits final image area, not total process memory.
        """
        return pglFigureRowExport(filename, filesystem=filesystem, storageOptions=storageOptions, dpi=dpi, overwrite=overwrite, maxPixels=maxPixels)

    ###################################
    # make valid filename
    ###################################
    @staticmethod
    def makeValidFilename(nameStr):
        
        # replace anything that isn't a letter, number, dash or underscore with an underscore
        cleanStr = re.sub(r'[^A-Za-z0-9_-]', '_', nameStr)
        
        # collapse runs of underscores into one
        cleanStr = re.sub(r'_+', '_', cleanStr)
        
        # strip leading/trailing underscores and dots
        cleanStr = cleanStr.strip('_.')
        
        # guard against an empty result
        return cleanStr.lower() or 'unnamed'

    ################################################################
    # makeCamelCaseName
    ################################################################
    @staticmethod
    def makeCamelCaseName(name):
        '''
        File system friendly camelCase version of a human readable name, e.g. for the
        folders experiments and tasks are saved in: "Bar Mapping Task" -> "barMappingTask",
        "NSD-mini" -> "nsdMini". Words are split at anything that is not a letter or digit;
        the first word is lowercased (all of it if it is an acronym, otherwise its first
        letter, so a class name such as "pglBarTask" stays as it is) and the others are
        capitalized. Returns "" if name has no letters or digits.
        '''
        words = re.findall(r"[A-Za-z0-9]+", str(name))
        if not words: return ""
        first = words[0].lower() if words[0].isupper() else words[0][0].lower() + words[0][1:]
        return first + "".join(word[0].upper() + word[1:] for word in words[1:])


    ################################################################
    # validate filesystem: used for fsspec 
    ################################################################
    @staticmethod
    def validateFilesystem(filesystem=None, dataPath=None, filesystemPrefix="", create=False, requireExists=True):
        '''
        Return a valid fsspec filesystem and data path.

        Filesystem selection priority:
            1. Explicitly supplied filesystem
            2. Explicitly supplied filesystemPrefix
            3. Prefix embedded in dataPath
            4. Local filesystem ("file")
        '''

        import fsspec
        from fsspec.core import url_to_fs
        from fsspec import AbstractFileSystem

        # ------------------------------------------------------------
        # 1. Normalize dataPath and separate any embedded prefix
        # ------------------------------------------------------------
        dataPath = str(dataPath) if dataPath is not None else None
        originalDataPath = dataPath
        if dataPath is None or dataPath == "":
            dataPath = ""
            dataPathPrefix = ""

        else:
            dataPath = str(dataPath)

            if "://" in dataPath:
                protocol, _, rest = dataPath.partition("://")
                authority = rest.split("/", 1)[0]
                dataPathPrefix = f"{protocol}://{authority}"
                dataPath = rest[len(authority):]
            else:
                dataPathPrefix = ""

        # ------------------------------------------------------------
        # 2. Determine filesystem
        # ------------------------------------------------------------

        if filesystem is not None:

            if not isinstance(filesystem, AbstractFileSystem):
                pglMessages.warning(f"Expected an fsspec AbstractFileSystem, got {type(filesystem).__name__}.")
                return None, dataPath, ""

            dataPath = filesystem._strip_protocol(originalDataPath) if originalDataPath else ""
            filesystemPrefix = filesystemPrefix or dataPathPrefix
                
        elif filesystemPrefix:

            filesystemPrefix = str(filesystemPrefix)
            try:
                filesystem, dataPath = url_to_fs(f"{filesystemPrefix.rstrip('/')}/{dataPath.lstrip('/')}")
            except Exception as e:
                pglMessages.warning(f"Error accessing filesystem {filesystemPrefix}: {e}")

        elif dataPathPrefix:

            filesystemPrefix = dataPathPrefix
            try:
                filesystem, dataPath = url_to_fs(originalDataPath)
            except Exception as e:
                pglMessages.warning(f"Error accessing filesystem {filesystemPrefix}: {e}")
            
        else:

            filesystemPrefix = ""
            filesystem = fsspec.filesystem("file")

        # ------------------------------------------------------------
        # 3. Validate filesystem and dataPath
        # ------------------------------------------------------------
        try:
            if not filesystem.exists(dataPath):
                if create:
                    filesystem.makedirs(dataPath, exist_ok=True)
                elif requireExists:
                    pglMessages.warning(f"{dataPath} does not exist")
                    filesystem = None
        except Exception as e:
                pglMessages.warning(f"Error accessing {dataPath}: {e}")
                filesystem = None
            
        return filesystem, dataPath, filesystemPrefix
    # ---------------------------------------------------------------------
    # Reusable file operations
    #
    # Used by standalone callers and pglDatabase publication code.
    # These functions know nothing about catalog IDs or checkpoint lineage.
    # ---------------------------------------------------------------------

    # +++++++++++++++++++++++++++++ hashFile ++++++++++++++++++++++++++++++++
    @staticmethod
    def hashFile(filesystem, path, chunkSize=8 * 1024 * 1024, *, progress=None, expectedSize=None, description="Hashing file"):
        """Compute SHA-256 and byte count with optional progress reporting.

        progress receives (fraction, description).
        expectedSize affects progress estimation only; actual bytes are read
        through EOF and returned for the caller's integrity comparison.

        Filesystems that can hash stored bytes where they live (an SSH server,
        see pglSSHFilesystem.serverSHA256) do so instead of downloading the file;
        otherwise the bytes are read and hashed here.

        Does not modify files or register database records.
        """
        if type(chunkSize) is not int or chunkSize <= 0:
            raise ValueError("chunkSize must be a positive integer.")

        if expectedSize is not None and (type(expectedSize) is not int or expectedSize < 0):
            raise ValueError("expectedSize must be a nonnegative integer or None.")

        if progress is not None and not callable(progress):
            raise TypeError("progress must be callable or None.")

        digest = hashlib.sha256()
        sizeBytes = 0

        def reportProgress(finished=False):
            if progress is None:
                return

            if expectedSize is None:
                fraction = 1.0 if finished else None
                detail = f"{sizeBytes / 1048576:.1f} MiB read"
            else:
                fraction = 1.0 if finished else min(sizeBytes / max(expectedSize, 1), 1.0)
                detail = f"{sizeBytes / 1048576:.1f} / {expectedSize / 1048576:.1f} MiB"

            progress(fraction, f"{description} — {detail}")

        # Hash remote files where they live when the filesystem supports it.
        hashInPlace = getattr(filesystem, "serverSHA256", None)
        if callable(hashInPlace):
            if progress is not None: progress(None, f"{description} — on server")
            identity = hashInPlace(path)

            if identity is not None:
                if progress is not None: progress(1.0, f"{description} — {identity['size_bytes'] / 1048576:.1f} MiB hashed on server")
                return identity

        reportProgress()

        with filesystem.open(path, "rb") as source:
            while True:
                chunk = source.read(chunkSize)

                if not chunk:
                    break

                digest.update(chunk)
                sizeBytes += len(chunk)
                reportProgress()

        reportProgress(finished=True)
        return {"sha256": digest.hexdigest(), "size_bytes": sizeBytes}

    # +++++++++++++++++++++++++++++ hashFiles +++++++++++++++++++++++++++++++
    @classmethod
    def hashFiles(cls, filesystem, paths, *, progress=None, expectedSizes=None, description="Hashing files"):
        """Hash several files on one filesystem; return identities in order.

        Each identity is {"sha256", "size_bytes"}, as from hashFile().
        Filesystems that hash in batches where the bytes live (an SSH server,
        see pglSSHFilesystem.serverSHA256Many) verify all paths in a few
        remote commands. Otherwise each file is hashed with hashFile().

        progress: optional pglProgress-compatible reporter (call/section).
        expectedSizes: optional sizes, used only to weight progress.
        """
        from .pglProgress import pglProgress

        paths = list(paths)
        if expectedSizes is not None and len(expectedSizes) != len(paths):
            raise ValueError("expectedSizes must match paths.")

        hashManyInPlace = getattr(filesystem, "serverSHA256Many", None)
        if paths and callable(hashManyInPlace):
            if progress is not None: progress(None, f"{description} — {len(paths)} file(s) on server")
            identities = hashManyInPlace(paths)

            if identities is not None:
                if progress is not None: progress(1.0, f"{description} — {len(paths)} file(s) hashed on server")
                return identities

        # Read and hash each file locally, weighting progress by size.
        sizes = expectedSizes if expectedSizes is not None else [1] * len(paths)
        work = [{"name": path, "size_bytes": size} for path, size in zip(paths, sizes)]
        identities = []

        for item, fileProgress in pglProgress.fileSections(work, progress):
            identities.append(cls.hashFile(filesystem, item["name"], progress=fileProgress, expectedSize=item["size_bytes"] if expectedSizes is not None else None, description=description))

        return identities

    # +++++++++++++++++++++++++ copyVerifiedFile ++++++++++++++++++++++++++++
    @classmethod
    def copyVerifiedFile(cls, sourceFilesystem, sourcePath, destinationFilesystem, destinationRoot, expected, *, objectKey, progress=None, verifyStored=True):
        """Copy exclusively and verify both source and stored bytes.

        progress receives (fraction, description).
        Copying receives half the progress range; read-back verification
        receives the other half.

        verifyStored=False skips the per-file stored-byte check. Use it only
        when the caller verifies the complete destination in one batch right
        afterwards (e.g. copyDataMatrixBundle's destination inventory), so
        every stored file is still verified exactly once. Source bytes are
        always checked against expected while streaming.

        Preserves exclusive creation and all content-identity checks.
        Errors propagate and may leave incomplete or unregistered files.
        Does not register database records or publish a checkpoint.
        """
        expectedHash = expected["sha256"]
        expectedSize = expected["size_bytes"]

        if not isinstance(expectedHash, str) or re.fullmatch(r"[0-9a-f]{64}", expectedHash) is None:
            raise ValueError("Expected SHA-256 must contain 64 lowercase hexadecimal characters.")

        if type(expectedSize) is not int or expectedSize < 0:
            raise ValueError("Expected size must be a nonnegative integer.")

        if not isinstance(objectKey, str) or objectKey.startswith("/") or "\\" in objectKey or "\x00" in objectKey or any(part in {"", ".", ".."} for part in objectKey.split("/")):
            raise ValueError("objectKey must be a valid relative POSIX path.")

        if progress is not None and not callable(progress):
            raise TypeError("progress must be callable or None.")

        protocols = destinationFilesystem.protocol
        protocols = {protocols} if isinstance(protocols, str) else set(protocols)
        copyDescription = "Copying file" if protocols.intersection({"file", "local"}) else "Uploading file"

        if progress is not None:
            progress(0, "Preparing destination")

        destinationPath = posixpath.join(destinationRoot, objectKey)
        destinationFilesystem.makedirs(posixpath.dirname(destinationPath), exist_ok=True)

        digest = hashlib.sha256()
        sizeBytes = 0

        if progress is not None:
            progress(0, f"{copyDescription} — 0.0 / {expectedSize / 1048576:.1f} MiB")

        with sourceFilesystem.open(sourcePath, "rb") as source:
            with destinationFilesystem.open(destinationPath, "xb") as destination:
                while True:
                    chunk = source.read(cls.COPY_CHUNK_BYTES)

                    if not chunk:
                        break

                    sizeBytes += len(chunk)

                    if sizeBytes > expectedSize:
                        raise ValueError(f"Source payload exceeds its expected size: {objectKey}")

                    if destination.write(chunk) != len(chunk):
                        raise OSError(f"Incomplete payload write: {objectKey}")

                    digest.update(chunk)

                    if progress is not None:
                        progress(0.5 * sizeBytes / max(expectedSize, 1), f"{copyDescription} — {sizeBytes / 1048576:.1f} / {expectedSize / 1048576:.1f} MiB")

                if progress is not None:
                    progress(0.5, "Closing copied file")

        if digest.hexdigest() != expectedHash or sizeBytes != expectedSize:
            raise ValueError(f"Source bytes do not match the expected identity: {objectKey}")

        if not verifyStored:
            if progress is not None: progress(1, "Copied; stored bytes verified with the batch")
            return {"object_key": objectKey, "sha256": expectedHash, "size_bytes": expectedSize}

        def reportVerification(fraction, description):
            if progress is not None:
                progress(None if fraction is None else 0.5 + 0.5 * fraction, description)

        stored = cls.hashFile(destinationFilesystem, destinationPath, progress=reportVerification if progress is not None else None, expectedSize=expectedSize, description="Verifying copied file")

        if stored != {"sha256": expectedHash, "size_bytes": expectedSize}:
            raise ValueError(f"Stored payload verification failed: {objectKey}")

        if progress is not None:
            progress(1, "Copy verified")

        return {"object_key": objectKey, **stored}

    # ++++++++++++++++++++++++++++++ syncFiles ++++++++++++++++++++++++++++++
    @classmethod
    def syncFiles(cls, sourceFilesystem, sourceRoot, destinationFilesystem, destinationRoot, entries, *, progress=None):
        """Copy files to the same relative keys, resuming earlier copies.

        entries: [{"key", "sha256", "size_bytes"}], keys relative to both
        roots. A key listed twice must have one identity.

        Local-to-SSH copies use rsync when available (see
        pglSSHFilesystem.rsyncUpload). Otherwise files already present at
        the expected size are skipped and the rest are copied one by one.
        Either way, every destination file is then hashed in one batch
        (on the server over SSH). Mismatches are deleted and copied again
        with source and stored verification. A remaining mismatch raises.

        Returns {"files", "bytes", "method", "repaired", "verified"}: verified
        maps each key to the identity found on the destination ({"sha256",
        "size_bytes"}, equal to its entry's), so registration need not hash
        the files again. Does not delete destination files outside entries or
        register database records.
        """
        from fsspec.implementations.local import LocalFileSystem
        from .pglProgress import pglProgress

        identities = {}
        for entry in entries:
            key = entry["key"]
            identity = {"sha256": entry["sha256"], "size_bytes": entry["size_bytes"]}
            if not isinstance(key, str) or not key or key.startswith("/") or "\\" in key or "\x00" in key or any(part in {"", ".", ".."} for part in key.split("/")):
                raise ValueError(f"Invalid relative file key: {key!r}")
            if identities.setdefault(key, identity) != identity:
                raise ValueError(f"One file key has two content identities: {key}")

        keys = sorted(identities)
        result = {"files": len(keys), "bytes": sum(identity["size_bytes"] for identity in identities.values()), "method": None, "repaired": [], "verified": {}}
        if not keys: return result

        sourceRoot = sourceRoot.rstrip("/")
        destinationRoot = destinationRoot.rstrip("/")
        transferProgress = progress.section(0, 0.85) if progress is not None else None
        destinationFilesystem.makedirs(destinationRoot, exist_ok=True)

        def copyOne(key, fileProgress=None, verifyStored=False):
            cls.copyVerifiedFile(sourceFilesystem, posixpath.join(sourceRoot, key), destinationFilesystem, destinationRoot, identities[key], objectKey=key, progress=fileProgress, verifyStored=verifyStored)

        rsyncUpload = getattr(destinationFilesystem, "rsyncUpload", None)
        if isinstance(sourceFilesystem, LocalFileSystem) and callable(rsyncUpload) and rsyncUpload(sourceRoot, keys, destinationRoot, progress=transferProgress):
            result["method"] = "rsync"
        else:
            # One listing finds files left by an earlier attempt.
            present = {}
            if destinationFilesystem.exists(destinationRoot):
                for path, info in destinationFilesystem.find(destinationRoot, detail=True).items():
                    present[posixpath.relpath(destinationFilesystem._strip_protocol(path), destinationRoot)] = info.get("size")

            missing = [key for key in keys if present.get(key) != identities[key]["size_bytes"]]
            work = [{"name": key, "size_bytes": identities[key]["size_bytes"]} for key in missing]

            for item, fileProgress in pglProgress.fileSections(work, transferProgress):
                key = item["name"]
                if key in present: destinationFilesystem.rm(posixpath.join(destinationRoot, key))
                copyOne(key, fileProgress)

            result["method"] = "copy"

        # Verify everything once, including files skipped as already present.
        paths = [posixpath.join(destinationRoot, key) for key in keys]
        actual = cls.hashFiles(destinationFilesystem, paths, progress=progress.section(0.85, 0.99) if progress is not None else None, expectedSizes=[identities[key]["size_bytes"] for key in keys], description="Verifying transferred files")

        for key, identity in zip(keys, actual):
            if identity == identities[key]: continue
            # A stale or damaged copy from an earlier attempt: replace it once.
            destinationFilesystem.rm(posixpath.join(destinationRoot, key))
            copyOne(key, verifyStored=True)
            result["repaired"].append(key)
        # every key now holds its expected identity (a repaired copy is verified as it is stored, or raises)
        result["verified"] = {key: dict(identities[key]) for key in keys}

        if progress is not None: progress(1, f"{len(keys)} file(s) transferred and verified")
        return result

    # ++++++++++++++++++++++++++++ encodeJSON +++++++++++++++++++++++++++++++
    @staticmethod
    def encodeJSON(document):
        """Encode JSON deterministically as UTF-8 bytes.

        Used for stable metadata comparisons and content fingerprints by
        standalone persistence and database checkpoint code.

        Sorts dictionary keys, uses compact separators, preserves Unicode,
        and rejects NaN/infinity in metadata.

        Returns bytes without modifying the input.
        Unsupported values and circular structures raise serialization errors.

        This defines PGL's deterministic encoding; it is not a claim of
        compliance with an external canonical-JSON standard.
        """
        return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")

    # ---------------------------------------------------------------------
    # Reusable persistence validation
    #
    # These checks protect standalone exports as well as database publication.
    # They do not establish catalog correspondence or scientific correctness.
    # ---------------------------------------------------------------------

    # ++++++++++++++++++++++++++ requireSafeSave ++++++++++++++++++++++++++++
    @staticmethod
    def requireSafeSave(actionable):
        """Reject an actionable object affected by failed action attempts.

        Called before standalone matrix saving and by pglDatabase before
        publishing scientific working objects.

        Checks runtime failure bookkeeping only. Does not inspect arrays,
        validate database history baselines, or clear failure restrictions.

        Returns None when the guard passes.
        Raises TypeError for a non-actionable object or ValueError when failed
        actions may have left partial changes.

        A passing guard is not proof of scientific validity.
        """
        from .pglPipeline import pglActionable

        if not isinstance(actionable, pglActionable):
            raise TypeError("Scientific saving requires a pglActionable object.")

        failedIDs = tuple(actionable._failedActionIDs)

        if not failedIDs:
            return

        failedIDSet = set(failedIDs)
        names = list(dict.fromkeys(entry.actionName for entry in actionable.actionHistory if entry.actionID in failedIDSet))
        details = ", ".join(names) if names else ", ".join(failedIDs)

        raise ValueError(f"Cannot save: this working object may contain partial changes from failed actions: {details}. Reload saved data and rerun the corrected analysis. A later successful action does not clear this restriction.")

    # ++++++++++++++++++++ validateDataMatrixEncoding +++++++++++++++++++++++
    @staticmethod
    def validateDataMatrixEncoding(data):
        """Validate the portable xarray schema supported by matrix storage.

        Called by saveDataMatrix(), loadDataMatrix(), and database publication
        preflight checks.

        Accepts:
            xarray DataArray or Dataset.
            Real numeric, Boolean, and fixed-width Unicode variables.
            Attributes composed of plain JSON types.

        Checks names, dtype metadata, attributes, and reserved encoding fields.
        Does not scan or compute scientific arrays.

        Returns None on success.
        Raises TypeError or ValueError for unsupported encoding.

        This is structural validation, not scientific-value validation or
        proof that every backend can successfully write the supplied data.
        """
        import math

        import xarray as xr

        if not isinstance(data, (xr.DataArray, xr.Dataset)):
            raise TypeError("Expected an xarray DataArray or Dataset.")

        # +++++++++++++++++++++++++ validateName ++++++++++++++++++++++++++++
        def validateName(value, label):
            """Reject names incompatible with the portable storage layout."""
            if not isinstance(value, str) or not value or value in (".", "..") or any(character in value for character in ("/", "\\", "\x00")):
                raise ValueError(f"{label} must be a nonempty string without path separators or NUL.")

        # +++++++++++++++++++++++ validateAttribute +++++++++++++++++++++++++
        def validateAttribute(value, path, active):
            """Validate JSON attributes recursively, rejecting active cycles."""
            if value is None or type(value) in (str, bool, int):
                if isinstance(value, str) and "\x00" in value:
                    raise ValueError(f"{path}: attribute strings must not contain NUL.")
                return

            if type(value) is float:
                if not math.isfinite(value):
                    raise ValueError(f"{path}: attribute numbers must be finite.")
                return

            if type(value) not in (list, dict):
                raise TypeError(f"{path}: attributes must use plain JSON types, not {type(value).__name__}.")

            identity = id(value)

            if identity in active:
                raise ValueError(f"{path}: circular attributes are not supported.")

            active.add(identity)

            try:
                if isinstance(value, dict):
                    for key, child in value.items():
                        if not isinstance(key, str) or "\x00" in key:
                            raise ValueError(f"{path}: attribute keys must be strings without NUL.")

                        validateAttribute(child, f"{path}.{key}", active)
                else:
                    for index, child in enumerate(value):
                        validateAttribute(child, f"{path}[{index}]", active)
            finally:
                active.remove(identity)

        for name in data.sizes:
            validateName(name, "Dimension name")

        validateAttribute(dict(data.attrs), "attrs", set())

        if isinstance(data, xr.Dataset):
            variables = [(name, variable, True) for name, variable in data.variables.items()]
        else:
            if data.name is not None:
                validateName(data.name, "DataArray name")

            variables = [(name, variable, True) for name, variable in data.coords.items()]
            variables.append(("<values>", data, False))

        for name, variable, namedVariable in variables:
            if namedVariable:
                validateName(name, "Variable name")

            if variable.dtype.fields is not None or variable.dtype.kind not in "biufU":
                raise TypeError(f"Variable {name!r} has unsupported dtype {variable.dtype}. Provide an explicit portable encoding before publishing.")

            if variable.dtype.kind == "f" and variable.dtype.itemsize not in (2, 4, 8):
                raise TypeError(f"Variable {name!r} uses unsupported floating-point precision.")

            reserved = {"_ARRAY_DIMENSIONS", "_FillValue", "missing_value", "scale_factor", "add_offset", "coordinates"}
            conflicts = reserved.intersection(variable.attrs)

            if conflicts:
                raise ValueError(f"Variable {name!r} has reserved encoding attributes: {sorted(conflicts)}.")

            validateAttribute(dict(variable.attrs), f"variable[{name!r}].attrs", set())

    # =====================================================================
    # IMPLEMENTATION SUPPORT
    # =====================================================================

    # ---------------------------------------------------------------------
    # Filesystem resolution
    #
    # Shared by standalone matrix operations and figure destination handling.
    # Resolution may establish backend connections, but does not write files.
    # ---------------------------------------------------------------------

    # ++++++++++++++++++++++++ _resolveStoragePath ++++++++++++++++++++++++++
    @staticmethod
    def _resolveStoragePath(location, *, filesystem=None, storageOptions=None, label="path"):
        """Resolve a local path or URL without creating its destination.

        Internal helper for matrix saving/loading and figure exports.

        Accepts strings or os.PathLike values. Expands ~ for ordinary local
        paths, but leaves remote home-directory conventions to the backend.

        Returns:
            (filesystem, backendPath)

        A supplied filesystem owns its authentication configuration, so
        nonempty storageOptions cannot also be supplied.
        Resolution and authentication errors propagate.
        """
        if filesystem is not None and storageOptions:
            raise ValueError("Supply filesystem or storageOptions, not both.")

        if location is None:
            raise ValueError(f"{label} is required.")

        try:
            text = os.fspath(location)
        except TypeError as error:
            raise ValueError(f"{label} must be a path or URL.") from error

        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{label} must be a nonempty path or URL.")

        if any(character in text for character in ("\x00", "\n", "\r")):
            raise ValueError(f"{label} must not contain NUL or newline characters.")

        if filesystem is None:
            if "://" not in text and "::" not in text:
                text = str(Path(text).expanduser())

            filesystem, path = url_to_fs(text, **(storageOptions or {}))
        else:
            if not isinstance(filesystem, AbstractFileSystem):
                raise TypeError("filesystem must be an fsspec AbstractFileSystem.")

            path = filesystem._strip_protocol(text)

        return filesystem, path

    # ---------------------------------------------------------------------
    # Matrix descriptor loading and validation
    #
    # loadDataMatrix() owns the sequence:
    # read descriptor -> validate descriptor -> restore wrapper -> open Zarr.
    # ---------------------------------------------------------------------

    # ++++++++++++++++++++++++ _readMatrixDescriptor ++++++++++++++++++++++++
    @classmethod
    def _readMatrixDescriptor(cls, filesystem, root):
        """Read and validate a bounded matrix.json document.

        Used by loadDataMatrix(). Reads metadata only, not scientific arrays.
        Rejects duplicate JSON keys and nonstandard numeric constants.

        Returns the validated descriptor dictionary.
        File, decoding, and validation failures propagate.
        """
        descriptorPath = posixpath.join(root, "matrix.json")

        with filesystem.open(descriptorPath, "rb") as source:
            content = source.read(cls.MAX_METADATA_BYTES + 1)

        if len(content) > cls.MAX_METADATA_BYTES:
            raise ValueError("Matrix descriptor exceeds the metadata size limit.")

        # +++++++++++++++++++++++++ uniqueObject ++++++++++++++++++++++++++++
        def uniqueObject(pairs):
            """Reject duplicate object keys instead of silently keeping one."""
            result = {}

            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate matrix descriptor key: {key!r}")

                result[key] = value

            return result

        # ++++++++++++++++++++++++ rejectConstant +++++++++++++++++++++++++++
        def rejectConstant(value):
            """Reject NaN and infinity tokens in publication metadata."""
            raise ValueError(f"Invalid JSON constant in matrix descriptor: {value}")

        descriptor = json.loads(content, object_pairs_hook=uniqueObject, parse_constant=rejectConstant)
        cls._validateMatrixDescriptor(descriptor)
        return descriptor

    # ++++++++++++++++++++++ _validateMatrixDescriptor ++++++++++++++++++++++
    @classmethod
    def _validateMatrixDescriptor(cls, descriptor):
        """Validate standalone descriptor structure without filesystem access.

        Used by _readMatrixDescriptor(). Does not reconstruct metadata,
        inspect Zarr, or compare a database revision.

        Returns None on success; malformed descriptors raise ValueError.
        """
        from uuid import UUID

        expectedFields = {"contractVersion", "zarrFormat", "matrixRevisionID", "kind", "valueName", "arrayName", "metadata"}

        if not isinstance(descriptor, dict) or set(descriptor) != expectedFields:
            raise ValueError("Invalid matrix descriptor fields.")

        if descriptor["contractVersion"] != cls.MATRIX_CONTRACT:
            raise ValueError("Unsupported matrix persistence contract.")

        if type(descriptor["zarrFormat"]) is not int or descriptor["zarrFormat"] != 2:
            raise ValueError("Unsupported matrix Zarr format.")

        revisionID = descriptor["matrixRevisionID"]

        if not isinstance(revisionID, str):
            raise ValueError("Matrix revision UUID must be a string.")

        try:
            canonicalRevision = str(UUID(revisionID))
        except (ValueError, AttributeError) as error:
            raise ValueError("Invalid matrix revision UUID.") from error

        if revisionID != canonicalRevision:
            raise ValueError("Matrix revision must use canonical UUID formatting.")

        if descriptor["kind"] not in ("DataArray", "Dataset"):
            raise ValueError("Unsupported matrix container kind.")

        if not isinstance(descriptor["metadata"], dict):
            raise ValueError("Matrix metadata must contain a serialized object.")

        if descriptor["kind"] == "Dataset":
            if descriptor["valueName"] is not None or descriptor["arrayName"] is not None:
                raise ValueError("Dataset descriptor contains DataArray-only fields.")
        else:
            valueName = descriptor["valueName"]
            arrayName = descriptor["arrayName"]

            if not isinstance(valueName, str) or not valueName:
                raise ValueError("DataArray descriptor lacks a stored variable name.")

            if arrayName is not None and not isinstance(arrayName, str):
                raise ValueError("Invalid original DataArray name.")

    # ---------------------------------------------------------------------
    # Figure destination handling
    #
    # Shared by exportFig() and pglFigureRowExport.
    # Helpers raise errors; the optional-export callers translate them into
    # warnings and disable export without suppressing scientific errors.
    # ---------------------------------------------------------------------

    # ++++++++++++++++++++++ _resolveFigureDestination ++++++++++++++++++++++
    @classmethod
    def _resolveFigureDestination(cls, filename, *, filesystem=None, storageOptions=None, pngOnly=False):
        """Resolve and normalize an output filename without creating it.

        Returns (filesystem, backendPath, outputFormat).
        Checks directory misuse and normalizes supported extensions.

        pngOnly=True is used by the row collector.
        Existing-file overwrite policy is checked separately.
        """
        try:
            location = os.fspath(filename)
        except TypeError as error:
            raise ValueError("filename must be a path or URL.") from error

        if not isinstance(location, str) or not location.strip():
            raise ValueError("filename must be a nonempty path or URL.")

        if location.endswith(("/", "\\")):
            raise ValueError("Supply a figure filename, not only a directory.")

        filesystem, destination = cls._resolveStoragePath(location, filesystem=filesystem, storageOptions=storageOptions, label="filename")
        protocols = filesystem.protocol
        protocols = {protocols} if isinstance(protocols, str) else set(protocols)

        if protocols.intersection({"file", "local"}):
            destination = str(Path(destination).expanduser().resolve())

        if not destination or destination.endswith("/"):
            raise ValueError("Supply a figure filename.")

        if filesystem.isdir(destination):
            raise IsADirectoryError("The requested figure destination is a directory.")

        stem, extension = posixpath.splitext(destination)
        extension = extension.lower()

        if pngOnly:
            if extension and extension != ".png":
                pglMessages.warning("Combined figure export uses PNG; the filename extension was changed to .png.", level=0)

            return filesystem, stem + ".png", "png"

        formats = {".png": "png", ".svg": "svg", ".pdf": "pdf", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp"}

        if extension not in formats:
            if extension:
                pglMessages.warning(f"Unsupported figure extension {extension!r}; exporting as PNG instead.", level=0)

            return filesystem, stem + ".png", "png"

        return filesystem, stem + extension, formats[extension]

    # +++++++++++++++++++++++ _checkOutputDestination +++++++++++++++++++++++
    @staticmethod
    def _checkOutputDestination(filesystem, destination, *, overwrite):
        """Reject an existing directory or a protected existing output file.

        Used before rendering/assembly by figure exporters.
        Does not create files and is not an atomic reservation.

        Exporters also use exclusive creation when overwrite=False.
        """
        if not filesystem.exists(destination):
            return

        if filesystem.isdir(destination):
            raise IsADirectoryError("The normalized destination is a directory.")

        if not overwrite:
            raise FileExistsError("The output already exists.")


# =========================================================================
# FIGURE ROW EXPORT
# =========================================================================

class pglFigureRowExport:
    """Collect rendered figure rows and publish one vertically stacked PNG.

    Normally constructed through pglStorage.exportFigRows().

    Row figures are rendered immediately to temporary files; figure handles
    are not retained. Narrower rows are centered without resizing.

    Lifecycle:
        add(fig) renders and collects a row.
        finish() assembles and publishes output.
        close() discards temporary files without publishing.
        A with block guarantees close(), but does not call finish().

    Export errors warn and disable the collector rather than failing analysis.
    maxPixels limits final image area, not total process memory.

    Direct construction retains its existing conservative defaults.
    The pglStorage.exportFigRows() convenience factory has separate defaults.
    """

    # =====================================================================
    # PUBLIC API
    # =====================================================================

    # +++++++++++++++++++++++++++++ __init__ ++++++++++++++++++++++++++++++++
    def __init__(self, filename, *, filesystem=None, storageOptions=None, dpi=200, overwrite=False, maxPixels=40_000_000):
        """Prepare an optional PNG destination without creating its output.

        filename=None creates a silent no-op collector.

        Creates temporary local storage for requested exports after validating
        the destination. Preparation failures warn and disable the collector.
        Does not open a browser or retain any figure.
        """
        from tempfile import TemporaryDirectory

        self._temporary = None
        self._rows = []
        self._width = 0
        self._height = 0
        self._filesystem = None
        self._destination = None
        self._result = None
        self._closed = False
        self._finished = False
        self._disabled = filename is None
        self._dpi = dpi
        self._overwrite = overwrite
        self._maxPixels = maxPixels
        self._exportRequested = filename is not None

        if self._disabled:
            return

        try:
            if type(dpi) is not int or dpi <= 0:
                raise ValueError("dpi must be a positive integer.")

            if type(overwrite) is not bool:
                raise ValueError("overwrite must be a boolean.")

            if type(maxPixels) is not int or maxPixels <= 0:
                raise ValueError("maxPixels must be a positive integer.")

            filesystem, destination, _ = pglStorage._resolveFigureDestination(filename, filesystem=filesystem, storageOptions=storageOptions, pngOnly=True)
            pglStorage._checkOutputDestination(filesystem, destination, overwrite=overwrite)

            self._filesystem = filesystem
            self._destination = destination
            self._temporary = TemporaryDirectory(prefix="pgl-figure-rows-")

        except Exception as error:
            self._fail("prepare figure export", error)

    # +++++++++++++++++++++++++++++++ add +++++++++++++++++++++++++++++++++++
    def add(self, fig):
        """Render one figure row immediately without retaining its handle.

        Called by plotting code after completing each row.

        Returns True when collected, otherwise False.
        Does not display, clear, or close the supplied figure.

        Checks approximate pixel area before rendering and actual area after.
        Rendering or resource errors disable this optional export.
        """
        if self._disabled or self._closed or self._finished:
            if self._exportRequested and not self._finished:
                pglMessages.warning("This figure row was NOT collected: combined PNG export was cancelled earlier. Notebook display and report generation are continuing, but no combined PNG will be saved.", level=1)

            return False

        try:
            import math

            import matplotlib
            from matplotlib.figure import Figure
            from PIL import Image

            if not isinstance(fig, Figure):
                raise TypeError("fig must be a Matplotlib Figure.")

            widthInches, heightInches = fig.get_size_inches()
            estimatedWidth = math.ceil(float(widthInches) * self._dpi)
            estimatedHeight = math.ceil(float(heightInches) * self._dpi)

            if estimatedWidth <= 0 or estimatedHeight <= 0:
                raise ValueError("Figure dimensions must be positive.")

            estimatedPixels = max(self._width, estimatedWidth) * (self._height + estimatedHeight)

            if estimatedPixels > self._maxPixels:
                pglMessages.warning(f"Combined figure export would exceed maxPixels={self._maxPixels:,}. Reduce dpi, reduce the number of rows, or explicitly increase maxPixels.", level=1)
                self._disabled = True
                self.close()
                return False

            rowPath = Path(self._temporary.name) / f"row{len(self._rows):06d}.png"

            # Preserve the designed canvas size even if global settings use
            # savefig.bbox='tight'.
            with matplotlib.rc_context({"savefig.bbox": None}):
                fig.savefig(rowPath, format="png", dpi=self._dpi, facecolor="white", transparent=False, bbox_inches=None)

            with Image.open(rowPath) as image:
                width, height = image.size

            combinedWidth = max(self._width, width)
            combinedHeight = self._height + height

            if combinedWidth * combinedHeight > self._maxPixels:
                pglMessages.warning(f"Rendered rows exceed maxPixels={self._maxPixels:,}; combined figure export was cancelled.", level=1)
                self._disabled = True
                self.close()
                return False

            self._rows.append((rowPath, width, height))
            self._width = combinedWidth
            self._height = combinedHeight
            return True

        except Exception as error:
            self._fail("render figure row", error)
            return False

    # +++++++++++++++++++++++++++++ finish ++++++++++++++++++++++++++++++++++
    def finish(self):
        """Assemble collected rows and explicitly publish the final PNG.

        Returns the resolved destination on success, otherwise None.
        Repeated calls after success return the original result without
        rewriting output.

        Builds the complete PNG locally before opening the destination.
        Remote writes are streamed, but image assembly requires memory for
        the final canvas and a decoded row.

        A failed write may leave partial output. Temporary files are cleaned
        up on both success and failure.
        """
        if self._finished:
            return self._result

        if self._disabled or self._closed:
            return None

        try:
            if not self._rows:
                pglMessages.warning("No figure rows were collected; no PNG was exported.", level=1)
                self.close()
                return None

            if self._width * self._height > self._maxPixels:
                raise ValueError("Combined image exceeds maxPixels.")

            pglStorage._checkOutputDestination(self._filesystem, self._destination, overwrite=self._overwrite)

            pglMessages.message(f"Assembling {len(self._rows)} figure rows into one PNG ({self._width} × {self._height} pixels)...")
            combinedPath = self._assembleRows()
            self._writeCombinedImage(combinedPath)

            self._result = self._destination
            self._finished = True
            pglMessages.message(f"Combined figure exported: {posixpath.basename(self._destination)}")
            return self._result

        except Exception as error:
            self._fail("save combined figure", error)
            return None

        finally:
            self.close()

    # ++++++++++++++++++++++++++++++ close ++++++++++++++++++++++++++++++++++
    def close(self):
        """Discard temporary files without publishing unfinished output.

        Safe to call repeatedly, including after finish() or export failure.
        Does not remove a completed or partially written destination file.
        Cleanup failures warn rather than replacing an earlier error.
        """
        self._closed = True
        temporary = self._temporary
        self._temporary = None
        self._rows = []

        if temporary is not None:
            try:
                temporary.cleanup()
            except Exception as error:
                pglMessages.warning(f"Could not remove temporary figure-export files ({type(error).__name__}).", level=1)

    # ++++++++++++++++++++++++++++ __enter__ ++++++++++++++++++++++++++++++++
    def __enter__(self):
        """Return this collector for deterministic cleanup in a with block."""
        return self

    # +++++++++++++++++++++++++++++ __exit__ ++++++++++++++++++++++++++++++++
    def __exit__(self, exceptionType, exception, traceback):
        """Clean up without auto-publishing or suppressing caller errors."""
        self.close()
        return False

    # =====================================================================
    # IMPLEMENTATION SUPPORT
    # =====================================================================

    # ---------------------------------------------------------------------
    # Assembly and publication
    #
    # finish() calls these in order. Neither changes the success bookkeeping;
    # finish() records success only after the destination write has completed.
    # ---------------------------------------------------------------------

    # +++++++++++++++++++++++++++ _assembleRows +++++++++++++++++++++++++++++
    def _assembleRows(self):
        """Assemble temporary row images into one complete local PNG.

        Called only by finish() after final dimension and destination checks.
        Centers rows on a white RGB canvas without resizing.

        Returns the temporary combined-image Path.
        Releases Pillow image resources before returning or propagating errors.
        Does not open the final destination.
        """
        from PIL import Image

        combinedPath = Path(self._temporary.name) / "combined.png"
        canvas = Image.new("RGB", (self._width, self._height), color="white")

        try:
            top = 0

            for rowPath, width, height in self._rows:
                with Image.open(rowPath) as source:
                    rowImage = source.convert("RGBA")

                    try:
                        left = (self._width - width) // 2
                        canvas.paste(rowImage, (left, top), rowImage)
                    finally:
                        rowImage.close()

                top += height

            canvas.save(combinedPath, format="PNG", dpi=(self._dpi, self._dpi))

        finally:
            canvas.close()

        return combinedPath

    # ++++++++++++++++++++++++ _writeCombinedImage ++++++++++++++++++++++++++
    def _writeCombinedImage(self, combinedPath):
        """Stream the assembled PNG to the final fsspec destination.

        Called by finish() after local assembly succeeds.
        Creates parent directories and respects the overwrite policy.

        Returns None on success. Write errors propagate to finish(), which
        disables export and warns. Partial destination files are not removed.
        """
        parent = posixpath.dirname(self._destination)

        if parent:
            self._filesystem.makedirs(parent, exist_ok=True)

        mode = "wb" if self._overwrite else "xb"

        with combinedPath.open("rb") as source:
            with self._filesystem.open(self._destination, mode) as target:
                while True:
                    chunk = source.read(pglStorage.COPY_CHUNK_BYTES)

                    if not chunk:
                        break

                    if target.write(chunk) != len(chunk):
                        raise OSError("Incomplete combined figure write.")

    # ---------------------------------------------------------------------
    # Optional-export failure handling
    # ---------------------------------------------------------------------

    # ++++++++++++++++++++++++++++++ _fail ++++++++++++++++++++++++++++++++++
    def _fail(self, operation, error):
        """Disable this optional export, report the category, and clean up.

        Called by construction, add(), and finish() after export failures.
        Does not print backend exception text that might expose credentials.
        Does not suppress exceptions raised by the surrounding analysis.
        """
        self._disabled = True

        if isinstance(error, FileExistsError):
            pglMessages.warning("Combined figure export skipped: the output already exists. Use overwrite=True to replace it.", level=2)
        elif isinstance(error, MemoryError):
            pglMessages.warning("Combined figure export stopped: insufficient memory. Reduce dpi or export fewer rows. Analysis and notebook display will continue.", level=2)
        else:
            pglMessages.warning(f"Could not {operation} ({type(error).__name__}); combined export was disabled. Analysis and notebook display will continue.", level=2)

        self.close()


################################################################
# Local cache of database files
################################################################
class _pglCache:
    """PGL's local cache of database files, kept in settings.cacheDir.

    Each session read from a database has its own folder, laid out like the
    session in the database:

        <cacheDir>/<database>/sessions/session000055/files/runs/000001/data.json
        <cacheDir>/<database>/sessions/session000055/files/mri/scans/000004/source.nii.gz
        <cacheDir>/<database>/sessions/session000055/derived/mri/scans/000004/source.nii

    files/ holds exact copies of database files; derived/ holds files PGL
    makes from them (e.g. the volume viewer's uncompressed scans); matrices/
    holds the data matrices (Zarr bundles) saved from this computer with the
    session, by revision (matrices/matrix-<revision>), so that reading them
    later needs no download. A bundle is indexed, and removed by the limits,
    as one item (kind "matrix"); notebooks/ holds the notebooks started for
    the session (pglSession.newNotebook), which are not indexed, so the
    limits never remove them (clearing the session's folder does). Other areas:
    unsaved areas, for files made for a session not yet saved: each
    session's working folder (pglSession._workingFolder), where its actions
    keep their files (DICOM conversions, motion correction, logs, ...). One
    made from a saved session is inside that session's folder, e.g.
    lagavulin/sessions/session000005/unsaved/1 for the checkpoint after
    session 5, so work never saved is found (and cleared) with the session it
    came from; one for a new session is newSessions/newSession-1. (Earlier
    versions kept them all in unsaved/<name>, still recognized.) Also
    localFiles/ for files that are not from a database, and toolLogs/ for
    external tools' logs.

    An index (pglCache.sqlite) records each file's area, size, SHA-256 and
    last use. A file is hashed once, when it is added, and trusted afterwards
    while its size is unchanged. A file another area already holds is hard
    linked rather than copied. Limits (the database settings' sessionCacheLimitGB,
    cacheLimitGB and the space to keep free on disk; see limits()) remove the least recently used files when adding one would
    exceed them; the file just added is always kept, and unsaved areas (the
    only copy of their files) are never removed by them. Clearing (clear())
    keeps an unsaved area while the process that made it runs.

    One instance per cache folder and process (at()); safe to use from any
    thread and alongside other processes using the same folder.
    """
    INDEX_NAME = "pglCache.sqlite"
    # where earlier versions kept the limits (now the database settings'); skipped where an old copy remains
    SETTINGS_NAME = "pglCache.json"
    # how often the limits are read (seconds)
    LIMITS_SECONDS = 60
    # a file's last use is written at most this often (seconds)
    TOUCH_SECONDS = 60
    # leftover partial downloads older than this are removed (seconds)
    PARTIAL_SECONDS = 24 * 3600
    # external tools' logs are kept this long (seconds)
    TOOL_LOG_SECONDS = 7 * 24 * 3600
    _instances = {}
    _instancesLock = threading.Lock()

    # =====================================================================
    @classmethod
    def at(cls, cacheDirectory):
        """The cache in a folder (a local path, e.g. settings.cacheDir), or None if it is not a usable local path."""
        try:
            text = os.fspath(cacheDirectory)
        except TypeError:
            return None
        if not isinstance(text, str) or not text.strip() or "://" in text or "::" in text or any(c in text for c in ("\x00", "\n", "\r")): return None
        root = Path(text).expanduser().resolve()
        with cls._instancesLock:
            cache = cls._instances.get(root)
            if cache is None: cache = cls._instances[root] = cls(root)
        return cache

    # =====================================================================
    def __init__(self, root):
        import queue
        self.root = Path(root)
        self._threadLocal = threading.local()
        self._lock = threading.RLock()
        # files known to be verified in this process: relative path -> (sha256, size)
        self._verified = {}
        # when each file's last use was last written: relative path -> time
        self._touched = {}
        self._work = queue.Queue()
        self._worker = None
        self._maintained = False
        # each database's folder, once looked up: key -> folder (see databaseFolder)
        self._databaseFolders = {}

    ################################################################
    # Index
    ################################################################
    # =====================================================================
    def _db(self):
        """This thread's connection to the index (created with the cache folder if needed)."""
        import sqlite3
        connection = getattr(self._threadLocal, "connection", None)
        if connection is None:
            self.root.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self.root / self.INDEX_NAME), timeout=30, isolation_level=None)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("""CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY, area TEXT NOT NULL, kind TEXT NOT NULL,
                sha256 TEXT, size INTEGER NOT NULL, source TEXT, added REAL NOT NULL, lastUsed REAL NOT NULL)""")
            connection.execute("CREATE INDEX IF NOT EXISTS filesIdentity ON files(sha256, size)")
            connection.execute("CREATE INDEX IF NOT EXISTS filesArea ON files(area)")
            # files in storage on this computer, used in place (never copied or removed by the cache)
            connection.execute("CREATE TABLE IF NOT EXISTS storage (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, size INTEGER NOT NULL, mtimeNs INTEGER NOT NULL)")
            connection.execute("""CREATE TABLE IF NOT EXISTS areas (
                area TEXT PRIMARY KEY, label TEXT, ownerPID INTEGER, saved INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL)""")
            # each database's folder (a readable name, see databaseFolder), by what identifies the database
            connection.execute("CREATE TABLE IF NOT EXISTS databases (key TEXT PRIMARY KEY, folder TEXT NOT NULL UNIQUE, created REAL NOT NULL)")
            self._threadLocal.connection = connection
            self._startMaintenance()
        return connection

    # =====================================================================
    def _record(self, relative, area, kind, sha256, size, *, source=None):
        """Add or replace a file's index entry."""
        import time
        now = time.time()
        self._db().execute("INSERT OR REPLACE INTO files (path, area, kind, sha256, size, source, added, lastUsed) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (relative, area, kind, sha256, size, source, now, now))
        self._db().execute("INSERT OR IGNORE INTO areas (area, created) VALUES (?, ?)", (area, now))
        with self._lock:
            if sha256 is not None: self._verified[relative] = (sha256, size)
            self._touched[relative] = now

    # =====================================================================
    def _forget(self, relative):
        self._db().execute("DELETE FROM files WHERE path = ?", (relative,))
        with self._lock:
            self._verified.pop(relative, None)
            self._touched.pop(relative, None)

    # =====================================================================
    def touch(self, relative):
        """Note a file's use (written at most every TOUCH_SECONDS, in the background)."""
        import time
        now = time.time()
        with self._lock:
            if now - self._touched.get(relative, 0) < self.TOUCH_SECONDS: return
            self._touched[relative] = now
        self.background(lambda: self._db().execute("UPDATE files SET lastUsed = ? WHERE path = ?", (now, relative)))

    ################################################################
    # Background work
    ################################################################
    # =====================================================================
    def background(self, job):
        """Run job on the cache's background thread (failures are reported as minor warnings)."""
        self._work.put(job)
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._runBackground, name="pglCache", daemon=True)
                self._worker.start()

    # =====================================================================
    def _runBackground(self):
        while True:
            job = self._work.get()
            try:
                job()
            except Exception as error:
                pglMessages.warning(f"Cache upkeep in {self.root} failed ({type(error).__name__}: {error}).", level=1)
            finally:
                self._work.task_done()

    # =====================================================================
    def waitForBackground(self):
        """Wait until queued background work is done (e.g. before reporting the cache's size)."""
        self._work.join()

    ################################################################
    # Paths and verification
    ################################################################
    # =====================================================================
    @staticmethod
    def hashFile(path):
        """A file's SHA-256 and size."""
        digest, size = hashlib.sha256(), 0
        with open(path, "rb") as source:
            while block := source.read(8 * 1024 * 1024):
                digest.update(block)
                size += len(block)
        return digest.hexdigest(), size

    # =====================================================================
    def path(self, relative):
        return self.root.joinpath(*relative.split("/"))

    # =====================================================================
    def verifiedPath(self, relative, sha256, size, *, area, kind="files"):
        """The cached file at relative if it holds these bytes, else None (a damaged copy is removed).

        Trusted without hashing when the index (or this process) already
        verified it and its size is unchanged; otherwise hashed once.
        """
        import stat
        path = self.path(relative)
        try:
            info = os.lstat(path)
        except OSError:
            return None
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            self._discard(relative)
            return None
        with self._lock:
            known = self._verified.get(relative)
        if known is None:
            row = self._db().execute("SELECT sha256, size FROM files WHERE path = ?", (relative,)).fetchone()
            known = tuple(row) if row is not None and row[0] is not None else None
        if known != (sha256, size):
            if self.hashFile(path) != (sha256, size):
                self._discard(relative)
                return None
            self._record(relative, area, kind, sha256, size)
        else:
            with self._lock: self._verified[relative] = known
            self.touch(relative)
        return path

    # =====================================================================
    def _discard(self, relative):
        import shutil
        path = self.path(relative)
        # a matrix bundle is a folder, removed whole
        if path.is_dir() and not path.is_symlink(): shutil.rmtree(path, ignore_errors=True)
        else:
            try: os.unlink(path)
            except OSError: pass
        self._forget(relative)

    # =====================================================================
    def verifiedStorageFile(self, path, sha256, size):
        """Whether a file in storage on this computer (used in place, never copied) holds these bytes.

        Hashed once, then trusted while its size and modification time are
        unchanged (it is outside the cache, so a change of either counts).
        """
        info = os.stat(path)
        if info.st_size != size: return False
        key = str(path)
        row = self._db().execute("SELECT sha256, size, mtimeNs FROM storage WHERE path = ?", (key,)).fetchone()
        if row is not None and tuple(row) == (sha256, size, info.st_mtime_ns): return True
        if self.hashFile(path) != (sha256, size): return False
        self._db().execute("INSERT OR REPLACE INTO storage (path, sha256, size, mtimeNs) VALUES (?, ?, ?, ?)", (key, sha256, size, info.st_mtime_ns))
        return True

    # =====================================================================
    def findCopy(self, sha256, size):
        """Another cached file with these bytes (to hard link), or None."""
        for (relative,) in self._db().execute("SELECT path FROM files WHERE sha256 = ? AND size = ? AND kind = 'files'", (sha256, size)).fetchall():
            try:
                if os.lstat(self.path(relative)).st_size == size: return self.path(relative)
            except OSError:
                self._forget(relative)
        return None

    # =====================================================================
    def partialFile(self, relative):
        """A new private file beside where relative belongs, to download or build it in (publish() moves it into place)."""
        import tempfile
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=".partial-", dir=str(target.parent))
        os.close(handle)
        return Path(name)

    # =====================================================================
    def publish(self, partial, relative, *, area, kind="files", sha256=None, size=None, source=None):
        """Move a finished partial file into place and index it; returns its path."""
        target = self.path(relative)
        os.replace(partial, target)
        self._record(relative, area, kind, sha256, os.path.getsize(target) if size is None else size, source=source)
        self.background(lambda: self.enforceLimits(area, keep=relative))
        return target

    # =====================================================================
    def link(self, source, relative, *, area, kind="files", sha256=None, size=None):
        """Hard link an existing file (another area's copy, or a local original) into place, or return None if it is on another disk."""
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.parent / f".partial-link-{os.getpid()}-{target.name}"
        try:
            try: os.unlink(partial)
            except FileNotFoundError: pass
            os.link(source, partial)
            os.replace(partial, target)
        except OSError:
            try: os.unlink(partial)
            except OSError: pass
            return None
        self._record(relative, area, kind, sha256, os.path.getsize(target) if size is None else size)
        return target

    # =====================================================================
    def publishBytes(self, content, relative, *, area, sha256):
        """Keep a copy of verified bytes, written in the background (the caller already has them)."""
        def write():
            if self.verifiedPath(relative, sha256, len(content), area=area) is not None: return
            partial = self.partialFile(relative)
            try:
                partial.write_bytes(content)
                self.publish(partial, relative, area=area, sha256=sha256, size=len(content))
            except BaseException:
                try: os.unlink(partial)
                except OSError: pass
                raise
        self.background(write)

    ################################################################
    # Derived files
    ################################################################
    # =====================================================================
    def uncompressedCopy(self, source, *, relative=None, area=None, sourceKey=None):
        """An uncompressed copy of a gzip file (e.g. image.nii.gz) for fast random access, made once; other files are returned as they are.

        By default a file in a session's files/ gets its copy in that
        session's derived/, and any other file in localFiles/; relative, area
        and sourceKey (what identifies the source's bytes, e.g. its SHA-256)
        place it explicitly. Used by the volume viewer.
        """
        source = Path(source).absolute()
        if not source.name.lower().endswith(".gz"): return source
        if relative is None: relative, area, sourceKey = self._derivedLocation(source)
        row = self._db().execute("SELECT size, source FROM files WHERE path = ?", (relative,)).fetchone()
        target = self.path(relative)
        try:
            if row is not None and row[1] == sourceKey and target.stat().st_size == row[0]:
                self.touch(relative)
                return target
        except OSError:
            pass
        partial = self.partialFile(relative)
        try:
            import gzip
            import shutil
            with gzip.open(source, "rb") as reader, open(partial, "wb") as writer:
                shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)
            target = self.publish(partial, relative, area=area, kind="derived", source=sourceKey)
        except BaseException:
            try: os.unlink(partial)
            except OSError: pass
            raise
        self.background(lambda: self._hashDerived(relative))
        return target

    # =====================================================================
    def _derivedLocation(self, source, *, sourceKey=None):
        """Where a derived uncompressed copy of source belongs: (relative path, area, key identifying the source)."""
        name = source.name[:-3]
        try:
            relative = source.relative_to(self.root).as_posix()
        except ValueError:
            relative = None
        if relative is not None and "/files/" in relative:
            area, _, rest = relative.partition("/files/")
            if sourceKey is None:
                row = self._db().execute("SELECT sha256 FROM files WHERE path = ?", (relative,)).fetchone()
                sourceKey = row[0] if row is not None and row[0] else None
            if sourceKey is None:
                info = source.stat()
                sourceKey = f"{info.st_size}-{info.st_mtime_ns}"
            return f"{area}/derived/{posixpath.dirname(rest) + '/' if posixpath.dirname(rest) else ''}{name}", area, sourceKey
        info = source.stat()
        sourceKey = f"{source}|{info.st_size}|{info.st_mtime_ns}"
        digest = hashlib.sha256(sourceKey.encode("utf-8")).hexdigest()[:24]
        return f"localFiles/uncompressed/{digest}/{name}", "localFiles", sourceKey

    # =====================================================================
    def _hashDerived(self, relative):
        """Record a derived file's SHA-256 (in the background, after it is in use)."""
        path = self.path(relative)
        if not path.exists(): return
        sha256, size = self.hashFile(path)
        self._db().execute("UPDATE files SET sha256 = ?, size = ? WHERE path = ?", (sha256, size, relative))

    ################################################################
    # Areas: sessions, unsaved imports, local files
    ################################################################
    # =====================================================================
    @staticmethod
    def sessionArea(namespace, sessionID):
        """The area of a database session: <database>/sessions/session000055."""
        return f"{namespace}/sessions/session{sessionID:06d}"

    # =====================================================================
    # top-level folders of the cache that are not databases (unsaved: where earlier versions kept every unsaved area)
    RESERVED_FOLDERS = ("newSessions", "unsaved", "localFiles", "toolLogs")
    # unsaved areas for sessions not made from a saved one (new sessions, matrices being saved)
    NEW_SESSIONS_FOLDER = "newSessions"

    # =====================================================================
    @staticmethod
    def _unsavedAreaOfParts(parts):
        """The unsaved area a cache-relative path (split at /) is in, or None: <database>/sessions/session000005/unsaved/<n>,
        newSessions/<name>, or unsaved/<name> (earlier versions)."""
        if len(parts) >= 5 and parts[1] == "sessions" and re.fullmatch(r"session\d{6}", parts[2]) and parts[3] == "unsaved": return "/".join(parts[:5])
        if len(parts) >= 2 and parts[0] in ("newSessions", "unsaved"): return "/".join(parts[:2])
        return None

    # =====================================================================
    @classmethod
    def isUnsavedArea(cls, area):
        """Whether area (as the index names it) is an unsaved area (see newUnsavedArea)."""
        return isinstance(area, str) and cls._unsavedAreaOfParts(area.split("/")) == area

    # =====================================================================
    @classmethod
    def originArea(cls, area):
        """The session area an unsaved area was made from (<database>/sessions/session000005), or None (a new session's).
        Earlier versions' unsaved/<database>-fromSession000005-1 count as made from that session too."""
        if not cls.isUnsavedArea(area): return None
        parts = area.split("/")
        if len(parts) == 5: return "/".join(parts[:3])
        legacy = re.fullmatch(r"(.+)-fromSession(\d{6})-\d+", parts[1]) if parts[0] == "unsaved" else None
        return f"{legacy.group(1)}/sessions/session{legacy.group(2)}" if legacy else None

    # =====================================================================
    def databaseFolder(self, key, name, *, legacy=None):
        """The folder of a database in this cache: a readable name, e.g. lagavulin, the same every time.

        key identifies the database (e.g. a digest of its endpoint) and name
        is the readable name wanted for it. The first database to ask for a
        name gets it; another database wanting the same name gets name-2,
        then name-3, and so on. legacy is the folder an earlier version of
        PGL kept the database in (e.g. pgl-pgl-2cee4a4447a667a7): the first
        time, it is renamed to the new folder, with its index entries. If
        that rename fails, the database keeps its legacy folder.
        """
        with self._lock:
            folder = self._databaseFolders.get(key)
        if folder is not None: return folder
        import time
        base = re.sub(r"[^A-Za-z0-9_-]+", "_", name or "").strip("_-")[:48] or "database"
        db = self._db()
        db.execute("BEGIN IMMEDIATE")
        try:
            row = db.execute("SELECT folder FROM databases WHERE key = ?", (key,)).fetchone()
            if row is not None:
                folder = row[0]
            else:
                taken = {each for (each,) in db.execute("SELECT folder FROM databases")}
                folder, number = base, 1
                # a folder already on disk that is not this database's legacy folder belongs to something else
                while folder in taken or folder in self.RESERVED_FOLDERS or (folder != legacy and os.path.lexists(self.root / folder)):
                    number += 1
                    folder = f"{base}-{number}"
                if legacy and legacy != folder and (self.root / legacy).is_dir():
                    folder = self._moveDatabaseFolder(db, legacy, folder)
                db.execute("INSERT INTO databases (key, folder, created) VALUES (?, ?, ?)", (key, folder, time.time()))
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        with self._lock:
            self._databaseFolders[key] = folder
        return folder

    # =====================================================================
    def _moveDatabaseFolder(self, db, old, new):
        """Rename a database's folder from old to new, with its index entries, in db's open transaction. Returns the folder it is in afterwards (old if the rename failed)."""
        length = len(old) + 2
        for table, column in (("files", "path"), ("files", "area"), ("areas", "area")):
            db.execute(f"UPDATE {table} SET {column} = ? || substr({column}, ?) WHERE substr({column}, 1, ?) = ?", (f"{new}/", length, length - 1, f"{old}/"))
        try:
            os.rename(self.root / old, self.root / new)
        except OSError as error:
            # undo the index changes; the caller's transaction stays open
            for table, column in (("files", "path"), ("files", "area"), ("areas", "area")):
                db.execute(f"UPDATE {table} SET {column} = ? || substr({column}, ?) WHERE substr({column}, 1, ?) = ?", (f"{old}/", len(new) + 2, len(new) + 1, f"{new}/"))
            pglMessages.warning(f"Could not rename the cache folder {self.root / old} to {new}, so it keeps its name. {error}", level=1)
            return old
        with self._lock:
            for store in (self._verified, self._touched):
                for relative in [each for each in store if each.startswith(f"{old}/")]:
                    store[f"{new}/{relative[len(old) + 1:]}"] = store.pop(relative)
        return new

    # =====================================================================
    def labelArea(self, area, label):
        """Describe an area (a JSON-safe dict, e.g. its database and session) for the cache summary."""
        import time
        self.background(lambda: self._db().execute(
            "INSERT INTO areas (area, label, created) VALUES (?, ?, ?) ON CONFLICT(area) DO UPDATE SET label = excluded.label",
            (area, json.dumps(label, sort_keys=True, default=str), time.time())))

    # =====================================================================
    def newUnsavedArea(self, purpose, name="newSession", *, sessionArea=None):
        """A folder for files made for a session that is not saved yet (e.g. a session's working folder, see
        pglSession._workingFolder): returns (area, path).

        With sessionArea (the saved session it is made from, see sessionArea()), it is inside that session's folder:
        <sessionArea>/unsaved/1, /2, ...; otherwise newSessions/name-1, name-2, ... (e.g. newSessions/newSession-1). The
        first number not in use is taken, made at once so that processes sharing the cache never get the same folder.
        purpose says what it is for (in summary()). Its files are linked into the saved session's folder when it is saved
        (see adoptLocalFile); the folder is removed once it is saved and the process that made it has ended. One never
        saved is listed by summary() (orphaned once its process has ended) until cleared, with its session or by itself.
        """
        import time
        if sessionArea is not None: parent, prefix = self.path(f"{sessionArea}/unsaved"), ""
        else: parent, prefix = self.path(self.NEW_SESSIONS_FOLDER), (re.sub(r"[^A-Za-z0-9_-]+", "_", name or "").strip("_-")[:80] or "newSession") + "-"
        parent.mkdir(parents=True, exist_ok=True)
        number = 1
        while True:
            path = parent / f"{prefix}{number}"
            try:
                path.mkdir(exist_ok=False)
                break
            except FileExistsError:
                number += 1
        area = path.relative_to(self.root).as_posix()
        self._db().execute("INSERT OR REPLACE INTO areas (area, label, ownerPID, saved, created) VALUES (?, ?, ?, 0, ?)",
                           (area, json.dumps({"purpose": purpose}), os.getpid(), time.time()))
        return area, path

    # =====================================================================
    def unsavedAreaOf(self, path):
        """The unsaved area a local path is in, or None."""
        try:
            parts = Path(path).absolute().relative_to(self.root).parts
        except ValueError:
            return None
        # a path inside the area, not the area's folder itself
        area = self._unsavedAreaOfParts(list(parts))
        return area if area is not None and len(parts) > len(area.split("/")) else None

    # =====================================================================
    def adoptLocalFile(self, localPath, relative, *, area, sha256, size):
        """Hard link a local file holding a database file's bytes (e.g. a converted scan, just saved) into its session's folder.

        Its bytes are checked against sha256 the first time it is used. A
        file in an unsaved area marks that area saved. Returns the path, or None
        (nothing done) if the file is missing, the wrong size, or on another disk.
        """
        try:
            if os.path.getsize(localPath) != size: return None
        except OSError:
            return None
        if self.verifiedPath(relative, sha256, size, area=area) is not None: return self.path(relative)
        target = self.link(localPath, relative, area=area, sha256=None, size=size)
        unsaved = self.unsavedAreaOf(localPath)
        if target is not None and unsaved is not None:
            self._db().execute("UPDATE areas SET saved = 1 WHERE area = ?", (unsaved,))
        return target

    # =====================================================================
    def markSaved(self, area):
        """Mark an unsaved area saved: it is removed once the process that made it has ended (its files linked elsewhere stay)."""
        self._db().execute("UPDATE areas SET saved = 1 WHERE area = ?", (area,))

    ################################################################
    # Data matrices
    ################################################################
    # =====================================================================
    @staticmethod
    def matrixBundleRelative(area, revisionID):
        """Where a session's area keeps a matrix revision's bundle: <area>/matrices/matrix-<revision>."""
        return f"{area}/matrices/matrix-{revisionID}"

    # =====================================================================
    def addMatrixBundle(self, source, area, revisionID):
        """Keep a matrix bundle (a local folder with matrix.json and data.zarr) in a session's area, by revision; returns its path.

        Its files are hard linked (copied if on another disk). The bundle is
        one index entry (kind "matrix"), so the limits remove it whole.
        Already kept: nothing is done.
        """
        import shutil
        import uuid
        relative = self.matrixBundleRelative(area, revisionID)
        target = self.path(relative)
        if self._db().execute("SELECT 1 FROM files WHERE path = ?", (relative,)).fetchone() is not None and (target / "matrix.json").is_file(): return target
        partial = target.parent / f".partial-{uuid.uuid4().hex}"
        size = 0
        try:
            for directory, _, filenames in os.walk(source):
                folder = partial / Path(directory).relative_to(source)
                folder.mkdir(parents=True, exist_ok=True)
                for filename in filenames:
                    original = Path(directory) / filename
                    try: os.link(original, folder / filename)
                    except OSError: shutil.copy2(original, folder / filename)
                    size += os.path.getsize(original)
            if target.exists(): shutil.rmtree(target)
            os.replace(partial, target)
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise
        self._record(relative, area, "matrix", None, size, source=f"matrix:{revisionID}")
        self.background(lambda: self.enforceLimits(area, keep=relative))
        return target

    # =====================================================================
    def findMatrixBundle(self, namespace, revisionID):
        """A kept bundle of a matrix revision of the database whose folder is namespace (any of its sessions' areas), or None; its use is noted."""
        rows = self._db().execute("SELECT path FROM files WHERE kind = 'matrix' AND source = ?", (f"matrix:{revisionID}",)).fetchall()
        for (relative,) in rows:
            if not relative.startswith(f"{namespace}/"): continue
            if (self.path(relative) / "matrix.json").is_file():
                self.touch(relative)
                return self.path(relative)
            self._discard(relative)
        return None

    ################################################################
    # Limits
    ################################################################
    # =====================================================================
    def limits(self):
        """{"sessionLimitBytes", "totalLimitBytes", "limitBytes", "keepFreeBytes", "minimumBytes"}: bytes, or None (no limit / not on).

        The one place the limits are read: from the database settings that
        keep their cache in this folder (pglDatabaseSettings cacheDir,
        sessionCacheLimitGB, cacheLimitGB, keepFreeGB with keepFreeOnDisk and
        minimumCacheGB with useMinimumCache), or those settings' defaults when
        none does. When several share the folder, the smallest limits, the
        most to keep free and the smallest minimum apply.

        totalLimitBytes, the one enforceLimits() keeps the whole cache within,
        is the cache limit (limitBytes), made smaller where the cache's disk
        would otherwise have less than keepFreeBytes free (counting what the
        cache holds as space it could use, so the limit stays steady as the
        cache fills its disk), but never below minimumBytes for that; None
        with neither a limit nor space to keep free. Read again at most every
        LIMITS_SECONDS.
        """
        import shutil
        import time
        cached = getattr(self, "_limitsRead", None)
        if cached is not None and time.monotonic() - cached[0] < self.LIMITS_SECONDS: return dict(cached[1])
        from .pglDatabase import pglDatabase, pglDatabaseSettings
        try:
            with pglMessages.collectWarnings(): settingsList = pglDatabase.getSettings(returnSettingsList=True) or []
        except Exception:
            settingsList = []
        matching = []
        for settings in settingsList:
            try:
                if Path(str(settings.cacheDir)).expanduser().resolve() == self.root: matching.append(settings)
            except (OSError, RuntimeError, ValueError):
                continue
        # no settings use this folder (e.g. one opened directly): the settings' defaults
        if not matching: matching = [pglDatabaseSettings()]
        def gigabytes(values): return [int(value * 1e9) for value in values if value is not None]
        sessionLimits = gigabytes(settings.sessionCacheLimitGB for settings in matching)
        totalLimits = gigabytes(settings.cacheLimitGB for settings in matching)
        keepFree = gigabytes(settings.keepFreeGB for settings in matching if settings.keepFreeOnDisk)
        minimums = gigabytes(settings.minimumCacheGB for settings in matching if settings.useMinimumCache)
        result = {"sessionLimitBytes": min(sessionLimits) if sessionLimits else None, "limitBytes": min(totalLimits) if totalLimits else None,
                  "keepFreeBytes": max(keepFree) if keepFree else None, "minimumBytes": min(minimums) if minimums else None}
        total = result["limitBytes"]
        if result["keepFreeBytes"] is not None:
            try:
                free = shutil.disk_usage(self.root if self.root.exists() else self.root.parent).free
            except OSError:
                free = None
            if free is not None:
                room = max(free + self._heldBytes() - result["keepFreeBytes"], result["minimumBytes"] or 0)
                total = room if total is None else min(total, room)
        result["totalLimitBytes"] = total
        self._limitsRead = (time.monotonic(), result)
        return dict(result)

    # =====================================================================
    def _heldBytes(self):
        """What the cache's files take on disk (each distinct file once: hard links into several areas share their space)."""
        try:
            return self._db().execute("SELECT COALESCE(SUM(size), 0) FROM (SELECT MAX(size) AS size FROM files GROUP BY CASE WHEN sha256 IS NOT NULL AND kind = 'files' THEN sha256 || ':' || size ELSE path END)").fetchone()[0]
        except Exception:
            return 0

    # =====================================================================
    def enforceLimits(self, area, *, keep=None):
        """Remove least recently used files while an area (or, with area None, every area) or the whole cache is over its limit.

        keep (the file just added) is never removed, nor are unsaved areas.
        Removing a file hard linked into other areas frees no disk space, so
        the total counts each distinct file once and removes all its links together.
        """
        limits = self.limits()
        db = self._db()
        if limits["sessionLimitBytes"] is not None:
            areas = [area] if area is not None else [row[0] for row in db.execute("SELECT DISTINCT area FROM files")]
            for each in areas:
                if self.isUnsavedArea(each): continue
                rows = db.execute("SELECT path, size FROM files WHERE area = ? ORDER BY lastUsed", (each,)).fetchall()
                total = sum(size for _, size in rows)
                for relative, size in rows:
                    if total <= limits["sessionLimitBytes"]: break
                    if relative == keep: continue
                    self._discard(relative)
                    total -= size
        if limits["totalLimitBytes"] is not None:
            groups = {}
            for relative, sha256, size, lastUsed, kind, each in db.execute("SELECT path, sha256, size, lastUsed, kind, area FROM files").fetchall():
                key = (sha256, size) if sha256 is not None and kind == "files" else (relative,)
                group = groups.setdefault(key, {"size": size, "lastUsed": 0, "paths": [], "pinned": False})
                group["lastUsed"] = max(group["lastUsed"], lastUsed)
                group["paths"].append(relative)
                if relative == keep or self.isUnsavedArea(each): group["pinned"] = True
            total = sum(group["size"] for group in groups.values())
            for group in sorted(groups.values(), key=lambda group: group["lastUsed"]):
                if total <= limits["totalLimitBytes"]: break
                if group["pinned"]: continue
                for relative in group["paths"]: self._discard(relative)
                total -= group["size"]

    ################################################################
    # Summary and clearing
    ################################################################
    # =====================================================================
    def summary(self):
        """What the cache holds: its disk use, and each area's files by kind, with unrecognized files.

        Returns {"root", "diskBytes", "limits", "areas": [{"area", "kind"
        ("session", "unsaved", "localFiles" or "toolLogs"), "label", "bytes",
        "categories": {name: [count, bytes]}, "items": {name: [[item,
        bytes]]} (each item of a category, e.g. an MRI scan's folder, as a
        path within the area), "strays": [[path, bytes]]}], "strays": [[path,
        bytes]]} (strays outside any area). An unsaved area also has "origin"
        (the session area it was made from, or None) and "state": "inUse" (its
        process runs), "saved" (removed once its process ends) or "orphaned"
        (never saved, and its process has ended: nothing can save it now).
        """
        import stat
        import time
        if not self.root.exists():
            return {"root": str(self.root), "diskBytes": 0, "limits": self.limits(), "areas": [], "strays": []}
        db = self._db()
        rows = db.execute("SELECT area, label, ownerPID, saved FROM areas").fetchall()
        labels = {area: (json.loads(label) if label else {}) for area, label, _, _ in rows}
        owners = {area: (ownerPID, bool(saved)) for area, _, ownerPID, saved in rows}
        areas, strays, seen, diskBytes = {}, [], set(), 0
        now = time.time()

        def areaOf(parts):
            # an unsaved area first: one made from a session is inside that session's folder
            unsaved = self._unsavedAreaOfParts(parts[:-1])
            if unsaved is not None: return unsaved, "unsaved"
            if len(parts) >= 3 and parts[1] == "sessions" and re.fullmatch(r"session\d{6}", parts[2]): return "/".join(parts[:3]), "session"
            if parts[0] in ("localFiles", "toolLogs"): return parts[0], parts[0]
            return None, None

        for directory, subdirectories, filenames in os.walk(self.root):
            for filename in filenames:
                path = Path(directory) / filename
                relative = path.relative_to(self.root).as_posix()
                try: info = os.lstat(path)
                except OSError: continue
                if (info.st_dev, info.st_ino) not in seen:
                    seen.add((info.st_dev, info.st_ino))
                    diskBytes += info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size
                parts = relative.split("/")
                if len(parts) == 1 and (filename.startswith(self.INDEX_NAME) or filename == self.SETTINGS_NAME): continue
                if filename == ".cache.lock": continue  # the MNE cache's lock (pglMNECache)
                area, kind = areaOf(parts)
                if area is None:
                    strays.append([relative, info.st_size])
                    continue
                entry = areas.setdefault(area, {"area": area, "kind": kind, "label": labels.get(area, {}), "bytes": 0, "categories": {}, "items": {}, "strays": [], "_groups": {}})
                entry["bytes"] += info.st_size
                inArea = relative[len(area) + 1:]
                if any(part.startswith(".partial-") for part in parts) and now - info.st_mtime < self.PARTIAL_SECONDS: category, group = "Files being added", relative
                # a session's folder holds database files (files/, and mne/ for MNE bundles), derived/, matrices/, notebooks/ and the manifest; anything
                # else is unaccounted for. Database files not indexed yet (e.g. copied in by hand) are checked against their SHA-256 when first used
                elif kind == "session" and inArea.split("/")[0] not in ("files", "derived", "mne", "matrices", "notebooks") and inArea != "manifest.json": entry["strays"].append([inArea, info.st_size]); continue
                else: category, group = self._category(kind, inArea)
                counts = entry["categories"].setdefault(category, [0, 0])
                counts[1] += info.st_size
                items = entry["items"].setdefault(category, {})
                item = group[len(area) + 1:] if group.startswith(area + "/") else group
                items[item] = items.get(item, 0) + info.st_size
                if group not in entry["_groups"].setdefault(category, set()):
                    entry["_groups"][category].add(group)
                    counts[0] += 1
        for entry in areas.values():
            entry.pop("_groups")
            if entry["kind"] == "unsaved": entry.update(origin=self.originArea(entry["area"]), state=self._unsavedState(*owners.get(entry["area"], (None, False))))
            entry["items"] = {category: sorted([item, size] for item, size in items.items()) for category, items in entry["items"].items()}
        order = {"session": 0, "unsaved": 1, "localFiles": 2, "toolLogs": 3}
        return {"root": str(self.root), "diskBytes": diskBytes, "limits": self.limits(),
                "areas": sorted(areas.values(), key=lambda entry: (order[entry["kind"]], entry["area"])), "strays": sorted(strays)}

    # =====================================================================
    @staticmethod
    def _category(kind, inArea):
        """(category, what counts as one item) for a file within an area."""
        parts = inArea.split("/")
        # in an unsaved area, each action's working folder is one item
        if kind == "unsaved": return "Unsaved session files", parts[0]
        if kind != "session": return {"localFiles": "Files not from a database", "toolLogs": "External tool logs"}[kind], "/".join(parts[:2])
        if parts[0] == "derived": return "Derived files", inArea
        if parts[0] == "notebooks": return "Notebooks", inArea
        if parts[0] == "matrices" and len(parts) > 2: return "Data matrices", "/".join(parts[:2])
        if parts[:3] == ["files", "mri", "scans"] and len(parts) > 4: return "MRI scans", "/".join(parts[:4])
        if parts[:2] == ["files", "mne"] and len(parts) > 3: return "MEG/EEG recordings", "/".join(parts[:3])
        if parts[0] == "mne" and len(parts) > 2: return "MEG/EEG recordings", "/".join(parts[:2])
        if parts[:2] == ["files", "runs"] and len(parts) > 3: return "Behavioral runs", "/".join(parts[:3])
        return "Other database files", inArea

    # =====================================================================
    def clear(self, areas=None):
        """Remove areas (e.g. a session's folder, with everything in it, including work made from it and never saved), or with
        None everything in the cache folder; returns bytes freed.

        Unsaved areas whose process still runs (an action working, or a session not saved yet) are kept, with a message.
        """
        if not self.root.exists(): return 0
        self.waitForBackground()
        db = self._db()
        if areas is None:
            targets = [path for path in self.root.iterdir() if not (path.name.startswith(self.INDEX_NAME) or path.name == self.SETTINGS_NAME)]
        else:
            # with a session's folder, the work made from it that earlier versions kept in unsaved/<database>-fromSession...
            legacy = self.root / "unsaved"
            areas = list(areas) + ([f"unsaved/{path.name}" for path in legacy.iterdir() if path.is_dir() and self.originArea(f"unsaved/{path.name}") in areas] if legacy.is_dir() else [])
            targets = [self.path(area) for area in areas]
        kept = self.unsavedAreasInUse()
        keptPaths = {self.path(area) for area in kept}
        freed = sum(self._removeKeeping(target, keptPaths) for target in targets)
        # the index rows of what was removed: the areas, and the unsaved areas inside them, except those kept
        removed = [row[0] for row in db.execute("SELECT area FROM areas").fetchall() if row[0] not in kept and (areas is None or any(row[0] == area or row[0].startswith(area + "/") for area in areas))]
        if areas is None:
            db.execute("DELETE FROM files WHERE area NOT IN (SELECT value FROM json_each(?))", (json.dumps(sorted(kept)),))
        else:
            for area in areas:
                db.execute("DELETE FROM files WHERE (area = ? OR substr(area, 1, ?) = ?) AND area NOT IN (SELECT value FROM json_each(?))", (area, len(area) + 1, area + "/", json.dumps(sorted(kept))))
        for area in removed: db.execute("DELETE FROM areas WHERE area = ?", (area,))
        inside = [area for area in kept if areas is None or any(area.startswith(each + "/") or area == each for each in areas)]
        if inside:
            pglMessages.message(f"Kept {len(inside)} unsaved folder{'s' if len(inside) != 1 else ''} still in use by a running process: {', '.join(sorted(inside))}.")
        with self._lock:
            self._verified.clear()
            self._touched.clear()
        for area in areas or ():
            # remove the database's folder too once its last session is gone (and an unsaved area's folders once empty)
            parent = self.path(area).parent
            for folder in (parent, parent.parent, parent.parent.parent):
                if folder == self.root: break
                try: folder.rmdir()
                except OSError: break
        return freed

    # =====================================================================
    def _removeKeeping(self, target, kept):
        """Remove a file or folder, except the folders in kept (and what leads to them); returns bytes freed."""
        import shutil
        if target in kept: return 0
        if target.is_dir() and not target.is_symlink():
            if any(target in path.parents for path in kept):
                freed = 0
                for child in list(target.iterdir()): freed += self._removeKeeping(child, kept)
                return freed
            freed = self._sizeOf(target)
            shutil.rmtree(target, ignore_errors=True)
            return freed
        freed = self._sizeOf(target)
        try: os.unlink(target)
        except OSError: pass
        return freed

    # =====================================================================
    def unsavedAreasInUse(self):
        """The unsaved areas whose process still runs (set of areas): kept by clear(), saved or not, since the process may still read them."""
        rows = self._db().execute("SELECT area, ownerPID FROM areas").fetchall()
        return {area for area, ownerPID in rows if self.isUnsavedArea(area) and ownerPID is not None and self._processAlive(ownerPID)}

    # =====================================================================
    @classmethod
    def _unsavedState(cls, ownerPID, saved):
        """An unsaved area's state (see summary()) from its process and whether it was saved."""
        if ownerPID is not None and cls._processAlive(ownerPID): return "inUse"
        return "saved" if saved else "orphaned"

    # =====================================================================
    @staticmethod
    def _sizeOf(path):
        """Bytes a file or folder uses on disk (hard links counted once)."""
        total, seen = 0, set()
        paths = [path] if not path.is_dir() or path.is_symlink() else (Path(directory) / name for directory, _, names in os.walk(path) for name in names)
        for each in paths:
            try: info = os.lstat(each)
            except OSError: continue
            if (info.st_dev, info.st_ino) in seen: continue
            seen.add((info.st_dev, info.st_ino))
            total += info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size
        return total

    ################################################################
    # Describing the cache
    ################################################################
    # =====================================================================
    @staticmethod
    def formatBytes(count):
        """A byte count for people: 950 B, 12.3 KB, 4.5 MB, 1.20 GB."""
        for unit, size in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
            if count >= size: return f"{count / size:.2f} {unit}" if unit in ("GB", "TB") else f"{count / size:.1f} {unit}"
        return f"{int(count)} B"

    # =====================================================================
    @classmethod
    def areaTitle(cls, entry, *, databases=None):
        """A heading for an area of summary(): e.g. "lagavulin · session 55 (matched)". databases: {namespace: database name} for areas not labeled with one."""
        label = entry.get("label") or {}
        if entry["kind"] == "session":
            sessionID = int(entry["area"].rsplit("session", 1)[1])
            namespace = entry["area"].split("/")[0]
            database = label.get("database") or (databases or {}).get(namespace)
            title = f"{database} · session {sessionID}" if database else f"Session {sessionID} ({namespace})"
            return title + (f" ({label['checkpointName']})" if label.get("checkpointName") else "")
        if entry["kind"] == "unsaved":
            purpose = label.get("purpose", "files")
            state = {"inUse": "in use", "saved": "saved (removed when its process ends)", "orphaned": "orphaned: its process ended without saving it"}.get(entry.get("state"), "")
            origin = entry.get("origin")
            if origin is not None: title = f"Unsaved work from session {int(origin.rsplit('session', 1)[1])} (folder {entry['area'].rsplit('/', 1)[1]}): {purpose}"
            else: title = f"Not saved: {purpose}"
            return title + (f" [{state}]" if state else "")
        return {"localFiles": "Files not from a database", "toolLogs": "External tool logs"}[entry["kind"]]

    # =====================================================================
    @staticmethod
    def areaColumnWidth(entries, *, items=False):
        """The width of the kinds' column that lines up areaLines() of these areas of summary() (with items: their items too)."""
        widths = [len("Unrecognized files")] + [len(name) for entry in entries for name in entry["categories"]]
        if items: widths += [len(item) - 3 for entry in entries for listed in entry.get("items", {}).values() for item, _ in listed]
        return max(widths)

    # =====================================================================
    @classmethod
    def areaLines(cls, entry, *, title, width=0, items=False, indent=""):
        """Lines for one area of summary(): its title and size, then its files by kind (count and size).

        width: the kinds' column width (to line up several areas). items:
        also list each item of a kind (e.g. each MRI scan's folder) with its
        size. indent: before every line.
        """
        lines = [f"{indent}{title} — {cls.formatBytes(entry['bytes'])}"]
        width = max([width, cls.areaColumnWidth([entry], items=items)])
        order = ["MRI scans", "MEG/EEG recordings", "Behavioral runs", "Other database files", "Derived files"]
        for name, (count, size) in sorted(entry["categories"].items(), key=lambda item: (order.index(item[0]) if item[0] in order else len(order), item[0])):
            lines.append(f"{indent}    {name:<{width}}  {count:>5}  {cls.formatBytes(size):>9}")
            # each item indented under its kind, its size in the same column
            if items:
                for item, itemSize in entry.get("items", {}).get(name, []): lines.append(f"{indent}        {item:<{width + 3}}  {cls.formatBytes(itemSize):>9}")
        if entry["strays"]:
            total = sum(size for _, size in entry["strays"])
            lines.append(f"{indent}    {'Unrecognized files':<{width}}  {len(entry['strays']):>5}  {cls.formatBytes(total):>9}")
            shown = entry["strays"] if items else entry["strays"][:5]
            for path, size in shown: lines.append(f"{indent}        {path}  ({cls.formatBytes(size)})")
            if len(entry["strays"]) > len(shown): lines.append(f"{indent}        … and {len(entry['strays']) - len(shown)} more")
        return lines

    # =====================================================================
    @classmethod
    def limitsText(cls, limits):
        """limits() as text, e.g. "no limit per session, 250.00 GB in total (limit 250.00 GB, keeping 50.00 GB free on disk, at least 20.00 GB)"."""
        session = "no limit" if limits["sessionLimitBytes"] is None else cls.formatBytes(limits["sessionLimitBytes"])
        total = "no limit" if limits["totalLimitBytes"] is None else cls.formatBytes(limits["totalLimitBytes"])
        # how the total was reached, while space is kept free on the disk
        how = []
        if limits.get("keepFreeBytes") is not None:
            how.append("no limit" if limits.get("limitBytes") is None else f"limit {cls.formatBytes(limits['limitBytes'])}")
            how.append(f"keeping {cls.formatBytes(limits['keepFreeBytes'])} free on disk")
            if limits.get("minimumBytes") is not None: how.append(f"at least {cls.formatBytes(limits['minimumBytes'])}")
        return f"{session} per session, {total} in total" + (f" ({', '.join(how)})" if how else "")

    # =====================================================================
    @classmethod
    def formatSummary(cls, summary, *, titles=None, databases=None):
        """summary() as text: disk use and limits, then each area's files by kind.

        titles: {area: heading} to use instead of areaTitle(). databases:
        {namespace: database name}, for sessions not labeled with theirs; other
        sessions of the same database also supply it.
        """
        lines = []
        databases = dict(databases or {})
        for entry in summary["areas"]:
            name = (entry.get("label") or {}).get("database")
            if entry["kind"] == "session" and name: databases.setdefault(entry["area"].split("/")[0], name)
        # one column width for every area, so the counts line up
        width = max([len(name) for entry in summary["areas"] for name in entry["categories"]] + [len("Unrecognized files")])
        limits = summary["limits"]
        lines.append(f"Cache folder : {summary['root']}")
        lines.append(f"Disk used    : {cls.formatBytes(summary['diskBytes'])}")
        lines.append(f"Limits       : {cls.limitsText(limits)} (database settings)")
        if not summary["areas"] and not summary["strays"]:
            lines += ["", "The cache is empty."]
        for entry in summary["areas"]:
            lines += [""] + cls.areaLines(entry, title=(titles or {}).get(entry["area"]) or cls.areaTitle(entry, databases=databases), width=width)
        if summary["strays"]:
            # grouped by top-level folder
            groups = {}
            for path, size in summary["strays"]:
                top = path.split("/")[0] + ("/" if "/" in path else "")
                group = groups.setdefault(top, [0, 0])
                group[0] += 1
                group[1] += size
            lines += ["", f"Unrecognized files — {cls.formatBytes(sum(size for _, size in summary['strays']))} (removed by clearing the whole cache)"]
            for top, (count, size) in sorted(groups.items(), key=lambda item: -item[1][1]):
                lines.append(f"    {top}  {count} file{'s' if count != 1 else ''}, {cls.formatBytes(size)}")
        return "\n".join(lines)

    ################################################################
    # Upkeep
    ################################################################
    # =====================================================================
    def _startMaintenance(self):
        """Once per process: tidy the cache in the background."""
        with self._lock:
            if self._maintained: return
            self._maintained = True
        self.background(self._maintain)

    # =====================================================================
    def _maintain(self):
        """Remove saved unsaved areas whose process has ended, old partial downloads, and old tool logs."""
        import shutil
        import time
        db = self._db()
        for area, ownerPID in db.execute("SELECT area, ownerPID FROM areas WHERE saved = 1").fetchall():
            if not self.isUnsavedArea(area) or (ownerPID is not None and self._processAlive(ownerPID)): continue
            shutil.rmtree(self.path(area), ignore_errors=True)
            db.execute("DELETE FROM files WHERE area = ?", (area,))
            db.execute("DELETE FROM areas WHERE area = ?", (area,))
            # a session's unsaved/ folder, once its last area is gone
            if self.originArea(area) is not None:
                try: self.path(area).parent.rmdir()
                except OSError: pass
        now = time.time()
        logs = self.root / "toolLogs"
        if logs.is_dir():
            for folder in logs.iterdir():
                try:
                    if now - folder.stat().st_mtime > self.TOOL_LOG_SECONDS: shutil.rmtree(folder, ignore_errors=True)
                except OSError:
                    pass
        for directory, subdirectories, filenames in os.walk(self.root):
            # a folder being added (a matrix bundle, see addMatrixBundle) left by a process that ended
            for name in [name for name in subdirectories if name.startswith(".partial-")]:
                subdirectories.remove(name)
                try:
                    if now - (Path(directory) / name).stat().st_mtime > self.PARTIAL_SECONDS: shutil.rmtree(Path(directory) / name, ignore_errors=True)
                except OSError:
                    pass
            for filename in filenames:
                if not filename.startswith(".partial-"): continue
                path = Path(directory) / filename
                try:
                    if now - path.stat().st_mtime > self.PARTIAL_SECONDS: os.unlink(path)
                except OSError:
                    pass

    # =====================================================================
    @staticmethod
    def _processAlive(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True


################################################################
# Decompress a gzip download while it arrives
################################################################
class _pglGunzipWriter:
    """Write the decompressed bytes of a gzip stream to a file, on a thread of its own, as its pieces arrive.

    Used while downloading a .nii.gz into the cache, so its uncompressed copy
    (for the volume viewer) is ready about when the download is. feed() takes
    each piece in order, reset() starts over (a retried download), finish()
    waits for the rest and raises any error, abort() stops and removes the file.
    """
    _RESET = object()

    # =====================================================================
    def __init__(self, path):
        import queue
        self.path = Path(path)
        self._queue = queue.Queue(maxsize=64)
        self._error = None
        self._thread = threading.Thread(target=self._run, name="pglGunzip", daemon=True)
        self._thread.start()

    # =====================================================================
    def _run(self):
        import zlib
        try:
            with open(self.path, "wb") as target:
                decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                while True:
                    piece = self._queue.get()
                    if piece is None: break
                    if self._error is not None: continue
                    if piece is self._RESET:
                        target.seek(0)
                        target.truncate()
                        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        continue
                    # a gzip file can hold several members, one after another
                    while piece:
                        if decompressor.eof: decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        target.write(decompressor.decompress(piece))
                        piece = decompressor.unused_data if decompressor.eof else b""
                target.write(decompressor.flush())
        except BaseException as error:
            self._error = error
            # keep taking pieces so the downloader is never blocked
            while self._queue.get() is not None: pass

    # =====================================================================
    def feed(self, piece):
        if self._error is not None: raise self._error
        self._queue.put(bytes(piece))

    # =====================================================================
    def reset(self):
        self._queue.put(self._RESET)

    # =====================================================================
    def finish(self):
        self._queue.put(None)
        self._thread.join()
        if self._error is not None: raise self._error
        return self.path

    # =====================================================================
    def abort(self):
        if self._thread.is_alive():
            self._error = self._error or RuntimeError("aborted")
            self._queue.put(None)
            self._thread.join()
        try: os.unlink(self.path)
        except OSError: pass
