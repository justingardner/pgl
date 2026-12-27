################################################################
#   filename: pglSSHFilesystem.py
#    purpose: Host-key-verified SFTP filesystem for database
#             payload access using caller-resolved SSH settings
#       date: 2024-06-05
#         by: JLG
################################################################

import atexit
import functools
import io
import os
import posixpath
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock
from uuid import uuid4

import paramiko
from fsspec.implementations.sftp import SFTPFileSystem
from fsspec.mapping import FSMap

from .pglMessages import pglMessages
from .pglProgress import _pglNetworkActivity


# =========================================================================
# DROPPED CONNECTIONS, REPORTED AS NETWORK ACTIVITY
# =========================================================================

# +++++++++++++++++++++++++++ _droppedConnection ++++++++++++++++++++++++++++
def _droppedConnection(error):
    """Whether an SFTP or SSH error means the connection failed (it dropped, timed out or closed), not that the request
    was refused (e.g. a missing file, which raises an OSError with an errno)."""
    if isinstance(error, (EOFError, paramiko.SSHException, ConnectionError, TimeoutError, socket.timeout)): return True
    return isinstance(error, OSError) and getattr(error, "errno", None) is None and "closed" in str(error).lower()


# +++++++++++++++++++++++++++++ _reportsDrops +++++++++++++++++++++++++++++++
def _reportsDrops(method):
    """Decorate a method that talks to the server: a dropped connection is reported (_pglNetworkActivity.recordFailure, for status
    displays and for runs that wait for the network to come back), then raised as before."""
    @functools.wraps(method)
    def reporting(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as error:
            if _droppedConnection(error):
                host = getattr(self, "_host", None) or getattr(self, "_accessConfiguration", {}).get("host", "")
                _pglNetworkActivity.recordFailure(host, error)
            raise
    return reporting


# =========================================================================
# BINARY FILE ADAPTER
# =========================================================================

class _pglSFTPFile(io.BufferedIOBase):
    """Normalize Paramiko file behavior and serialize channel operations.

    Created by _pglSFTPClient.open().

    All file operations share the filesystem's reentrant lock. This prevents
    separate threads from concurrently consuming responses on one SFTP client.

    Successful Paramiko writes returning None are normalized to byte counts.
    Stored-byte verification remains the publication caller's responsibility.

    Large writes are pipelined the same way and every block's acknowledgement
    is collected before write() returns, so errors still surface from write().

    Bulk reads of read-only files pipeline exactly the requested byte range
    with Paramiko prefetch, instead of paying one network round-trip per
    32 KB block. The read consumes everything it prefetched, so nothing is
    downloaded beyond what the caller asked for. Small reads (headers,
    random access) use ordinary requests.

    Closing this object closes its file handle, not the SSH connection.
    """

    # Reads at least this large are treated as sequential bulk transfers.
    prefetchThreshold = 1024 * 1024

    # Writes larger than this send their 32 KB SFTP blocks without waiting
    # for each acknowledgement (see write()).
    pipelineThreshold = 64 * 1024

    # +++++++++++++++++++++++++++++ __init__ ++++++++++++++++++++++++++++++++
    # bulk reads are taken from the prefetch in pieces of this size, so transfer progress (_pglNetworkActivity)
    # updates while a large read arrives: about once a second even on a slow (~300 KB/s) link
    reportBytes = 256 * 1024

    def __init__(self, handle, mode, lock, *, name="", host=""):
        """Wrap an open binary handle without reading or writing. name and host label its transfer in activity reports."""
        super().__init__()
        self._handle = handle
        self._mode = mode
        self._ioLock = lock
        self._sizeBytes = None
        self._name, self._host = name, host
        self._activity = None

    # +++++++++++++++++++++++++++++ readable ++++++++++++++++++++++++++++++++
    def readable(self):
        """Report whether the requested mode permits reads."""
        return "r" in self._mode or "+" in self._mode

    # +++++++++++++++++++++++++++++ writable ++++++++++++++++++++++++++++++++
    def writable(self):
        """Report whether the requested mode permits writes."""
        return any(character in self._mode for character in ("w", "a", "x", "+"))

    # +++++++++++++++++++++++++++++ seekable ++++++++++++++++++++++++++++++++
    def seekable(self):
        """SFTP files support explicit positioning."""
        return True

    # +++++++++++++++++++++++++++++++ read ++++++++++++++++++++++++++++++++++
    @_reportsDrops
    def read(self, size=-1):
        """Read bytes while holding the shared SFTP lock.

        A bulk read (size < 0 or >= prefetchThreshold) of a read-only file
        prefetches exactly the range this call returns, so no requests or
        buffered data outlive the call. Prefetch sends its requests from a
        short-lived Paramiko thread; Paramiko serializes those sends and routes
        each response by request number, and the shared lock is held until
        every response for this range has been consumed.
        """
        with self._ioLock:
            self._checkClosed()

            if not self.readable():
                raise io.UnsupportedOperation("File is not readable.")

            # Pipeline bulk reads; leave small/random reads alone.
            bulkRead = size is None or size < 0 or size >= self.prefetchThreshold
            if bulkRead and self._mode == "rb":
                # Read-only payloads do not change size; stat once. Clamp to
                # EOF because Paramiko reports past-EOF prefetch as an error.
                if self._sizeBytes is None: self._sizeBytes = self._handle.stat().st_size
                start = self._handle.tell()
                end = self._sizeBytes if size is None or size < 0 else min(start + size, self._sizeBytes)
                if end <= start: return b""
                # Any bulk range longer than one SFTP request is pipelined,
                # including the short tail of a file read in large chunks.
                if end - start > self._handle.MAX_REQUEST_SIZE:
                    self._handle.prefetch(file_size=end)
                # the prefetch is already in flight: take it in pieces, counting each as it arrives
                pieces = []
                while start < end:
                    piece = self._handle.read(min(self.reportBytes, end - start))
                    if not piece: break
                    self._reportTransfer("download", len(piece))
                    pieces.append(piece)
                    start += len(piece)
                return b"".join(pieces)

            content = self._handle.read(size)
            self._reportTransfer("download", len(content))
            return content

    # +++++++++++++++++++++++++++ _reportTransfer +++++++++++++++++++++++++++
    def _reportTransfer(self, direction, nBytes):
        """Count bytes in this file's transfer (begun at its first read or write, ended when it closes)."""
        if self._activity is None:
            what = "Downloading" if direction == "download" else "Uploading"
            self._activity = _pglNetworkActivity.start(f"{what} {posixpath.basename(self._name) or 'file'}", self._host, totalBytes=self._sizeBytes, direction=direction)
        _pglNetworkActivity.advance(self._activity, nBytes, totalBytes=self._sizeBytes)

    # ++++++++++++++++++++++++++++++ read1 ++++++++++++++++++++++++++++++++++
    def read1(self, size=-1):
        """Provide the binary interface used by text wrappers."""
        return self.read(size)

    # +++++++++++++++++++++++++++++ readinto ++++++++++++++++++++++++++++++++
    def readinto(self, buffer):
        """Fill a writable buffer and return the number of bytes read."""
        view = memoryview(buffer).cast("B")
        content = self.read(len(view))
        view[:len(content)] = content
        return len(content)

    # +++++++++++++++++++++++++++++++ write +++++++++++++++++++++++++++++++++
    @_reportsDrops
    def write(self, content):
        """Write bytes under the shared lock and return an ordinary byte count.

        Writes larger than pipelineThreshold send all their SFTP blocks before
        waiting for acknowledgements, instead of one network round-trip per
        32 KB block. All acknowledgements are collected (and any server error
        raised) before returning, so no requests outlive the call.
        """
        content = bytes(memoryview(content))

        with self._ioLock:
            self._checkClosed()

            if not self.writable():
                raise io.UnsupportedOperation("File is not writable.")

            if len(content) > self.pipelineThreshold:
                self._handle.set_pipelined(True)

                try:
                    written = self._handle.write(content)
                except BaseException:
                    # Keep the channel consistent, but report the write error.
                    self._collectWriteAcknowledgements(raiseErrors=False)
                    raise
                finally:
                    self._handle.set_pipelined(False)

                self._collectWriteAcknowledgements()
            else:
                written = self._handle.write(content)

            if written is None:
                self._reportTransfer("upload", len(content))
                return len(content)

            if type(written) is not int or not 0 <= written <= len(content):
                raise OSError("SFTP returned an invalid write count.")

            self._reportTransfer("upload", written)
            return written

    # +++++++++++++++++++ _collectWriteAcknowledgements +++++++++++++++++++
    def _collectWriteAcknowledgements(self, *, raiseErrors=True):
        """Wait for every outstanding pipelined write and check its status.

        Mirrors Paramiko's own unpipelined write loop (SFTPFile._write), which
        tracks write requests in _reqs. Caller holds the shared lock. The first
        failure is raised after all outstanding responses have been consumed.
        """
        from paramiko.sftp import CMD_STATUS

        requests = self._handle._reqs
        firstError = None

        while requests:
            request = requests.popleft()

            try:
                kind, _ = self._handle.sftp._read_response(request)

                if kind != CMD_STATUS:
                    raise OSError("SFTP write was not acknowledged with a status response.")
            except Exception as error:
                if firstError is None: firstError = error

        if firstError is not None and raiseErrors:
            raise firstError

    # +++++++++++++++++++++++++++++++ seek ++++++++++++++++++++++++++++++++++
    def seek(self, offset, whence=io.SEEK_SET):
        """Position the remote file and return its resulting offset."""
        with self._ioLock:
            self._checkClosed()
            self._handle.seek(offset, whence)
            return self._handle.tell()

    # +++++++++++++++++++++++++++++++ tell ++++++++++++++++++++++++++++++++++
    def tell(self):
        """Return the current remote-file offset."""
        with self._ioLock:
            self._checkClosed()
            return self._handle.tell()

    # +++++++++++++++++++++++++++++++ flush +++++++++++++++++++++++++++++++++
    def flush(self):
        """Flush the remote handle under the shared lock."""
        with self._ioLock:
            self._checkClosed()
            self._handle.flush()

    # +++++++++++++++++++++++++++++++ close +++++++++++++++++++++++++++++++++
    def close(self):
        """Close deterministically, including when flushing fails.

        The lock is reentrant because IOBase.close() calls flush().
        """
        with self._ioLock:
            if self.closed:
                return

            try:
                super().close()
            finally:
                if self._activity is not None: _pglNetworkActivity.finish(self._activity)
                self._handle.close()


# =========================================================================
# SERIALIZED SFTP CLIENT FACADE
# =========================================================================

class _pglSFTPClient:
    """Serialize the SFTP operations used by inherited fsspec methods.

    Installed as pglSSHFilesystem.ftp.

    Wrapping only filesystem._open() would leave stat(), directory listing,
    mkdir(), remove(), rename(), and other inherited operations unprotected.

    Complete synchronous client calls run under one shared lock.
    Returned file handles use the same lock for subsequent operations.

    Raw channel access and lazy directory iterators are handled explicitly.
    This is an internal facade, not a general replacement for Paramiko's API.
    """

    # +++++++++++++++++++++++++++++ __init__ ++++++++++++++++++++++++++++++++
    def __init__(self, client, lock, *, host=""):
        """Retain the connected SFTP client and its filesystem-owned lock. host labels its transfers in activity reports."""
        self._client = client
        self._ioLock = lock
        self._host = host

    # +++++++++++++++++++++++++++++++ open ++++++++++++++++++++++++++++++++++
    @_reportsDrops
    def open(self, filename, mode="rb", bufsize=-1):
        """Open a file with exclusive-mode and write-count compatibility.

        Disable file buffering. Large writes are pipelined and fully
        acknowledged within each write() call, and bulk reads prefetch only
        their own range, so every operation completes under the shared lock
        (see _pglSFTPFile).
        """
        remoteMode = mode.replace("x", "wx") if "x" in mode else mode

        with self._ioLock:
            handle = self._client.open(filename, remoteMode, bufsize=0)
            return _pglSFTPFile(handle, mode, self._ioLock, name=str(filename), host=self._host)

    # +++++++++++++++++++++++++++++++ file ++++++++++++++++++++++++++++++++++
    def file(self, filename, mode="rb", bufsize=-1):
        """Provide Paramiko's file() alias without exposing an unwrapped handle."""
        return self.open(filename, mode=mode, bufsize=bufsize)

    # +++++++++++++++++++++++++++ listdir_iter ++++++++++++++++++++++++++++++
    @_reportsDrops
    def listdir_iter(self, path=".", read_aheads=50):
        """Return a local iterator after synchronously collecting the listing.

        Do not return a remote generator that could perform I/O outside the
        lock. This uses memory proportional to one directory's entries.
        """
        with self._ioLock:
            entries = self._client.listdir_attr(path)

        return iter(entries)

    # +++++++++++++++++++++++++++ __getattr__ +++++++++++++++++++++++++++++++
    def __getattr__(self, name):
        """Delegate synchronous client methods under the shared lock.

        Transfer helpers (get/getfo) disable prefetch so each whole transfer
        completes within one locked call. _pglSFTPFile.read() enables it for
        bulk reads of read-only handles.

        Private state and direct channel access are intentionally unavailable
        through this facade.
        """
        if name.startswith("_") or name == "get_channel":
            raise AttributeError(name)

        target = getattr(self._client, name)

        if not callable(target):
            raise AttributeError(f"Raw SFTP client attribute is not exposed: {name}")

        # ++++++++++++++++++++++++++++ invoke ++++++++++++++++++++++++++++++
        def invoke(*args, **kwargs):
            """Run one synchronous SFTP client operation."""
            if name in {"get", "getfo"}:
                # Both Paramiko signatures place prefetch after callback:
                # get(remote, local, callback=None, prefetch=True, ...)
                arguments = list(args)
                kwargs = dict(kwargs)

                if len(arguments) >= 4:
                    arguments[3] = False
                    kwargs.pop("prefetch", None)
                else:
                    kwargs["prefetch"] = False

                args = tuple(arguments)

            with self._ioLock:
                try:
                    return target(*args, **kwargs)
                except Exception as error:
                    if _droppedConnection(error): _pglNetworkActivity.recordFailure(self._host, error)
                    raise

        return invoke


# =========================================================================
# DASK-TOKENIZABLE ZARR MAPPING
# =========================================================================

class _pglSSHMap(FSMap):
    """Give an SSH-backed mapping a connection-free Dask identity.

    Prevents task-name generation from falling back to pickle reconstruction
    of the embedded filesystem, which would open another SSH connection.

    Tokens describe runtime readers, not immutable scientific contents.
    Process/distributed transfer of live readers is not supported here.
    """

    # +++++++++++++++++++++++++ __dask_tokenize__ +++++++++++++++++++++++++++
    def __dask_tokenize__(self):
        """Describe this mapping without pickling it or accessing storage."""
        return (
            "pglSSHMap",
            self.fs.__dask_tokenize__(),
            self.root,
            self.check,
            self.create,
            self.missing_exceptions,
        )


# =========================================================================
# LOCAL RSYNC DISCOVERY
# =========================================================================

_rsyncSearch = {"done": False, "path": None}

# ++++++++++++++++++++++++++++++ _localRsync ++++++++++++++++++++++++++++++
def _localRsync():
    """Return a local rsync 3.1+ executable, or None; searched once.

    Prefers the copy installed in this Python environment (conda-forge
    rsync), then PATH. macOS's bundled openrsync lacks --info=progress2
    and is not used.
    """
    if _rsyncSearch["done"]: return _rsyncSearch["path"]
    _rsyncSearch["done"] = True

    candidates = [str(Path(sys.executable).parent / "rsync"), shutil.which("rsync")]
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file(): continue
        try:
            output = subprocess.run([candidate, "--version"], capture_output=True, timeout=10).stdout.decode("utf-8", errors="replace")
        except (OSError, subprocess.TimeoutExpired):
            continue

        match = re.match(r"rsync\s+version\s+v?(\d+)\.(\d+)", output)
        if match and (int(match.group(1)), int(match.group(2))) >= (3, 1):
            _rsyncSearch["path"] = candidate
            return candidate

    return None


# =========================================================================
# SHARED SSH CONNECTIONS
# =========================================================================

class _pglSSHConnectionPool:
    """Share authenticated SSH connections among filesystem instances.

    Used by pglSSHFilesystem._connect() and close().

    Each filesystem still opens its own SFTP channel and keeps its own
    operation lock, but the channels ride on a few pooled SSH connections per
    server and SSH identity. Without sharing, every database access context
    opened a separate connection. A notebook holding many lazily loaded
    products could then exhaust the server's connection limit (macOS Remote
    Login accepts at most 42 concurrent connections) and lock out every SSH
    login to that machine, including the save that needed one more.

    usersPerConnection keeps each connection under OpenSSH's default
    MaxSessions of 10 open channels: one SFTP channel per filesystem, plus
    room for the parallel hash commands of serverSHA256Many (parallel=4).

    One idle connection per server is kept open so sequential short-lived
    accesses do not repeat the SSH handshake; other connections close when
    their last user releases them. Connections are per process: a forked
    child never reuses or closes its parent's sockets.
    """

    usersPerConnection = 5

    _lock = RLock()
    _entries = {}

    # +++++++++++++++++++++++++++++++ _key ++++++++++++++++++++++++++++++++++
    @staticmethod
    def _key(access):
        """Identify connections that are interchangeable for this process."""
        return (os.getpid(), access["host"], access["port"], access["username"], tuple(access["identityFiles"]), tuple(access["knownHostsFiles"]), access["agentAvailable"])

    # ++++++++++++++++++++++++++++ _isActive ++++++++++++++++++++++++++++++++
    @staticmethod
    def _isActive(entry):
        """Report whether a pooled connection's transport is still usable."""
        transport = entry["client"].get_transport()
        return transport is not None and transport.is_active()

    # +++++++++++++++++++++++++++ _closeQuietly +++++++++++++++++++++++++++++
    @staticmethod
    def _closeQuietly(entry):
        """Close a pooled connection without raising cleanup errors."""
        try:
            entry["client"].close()
        except Exception:
            pass

    # +++++++++++++++++++++++++++++ acquire +++++++++++++++++++++++++++++++++
    @classmethod
    def acquire(cls, access, connect):
        """Return a pooled connection entry with one more user.

        connect() must return a newly authenticated paramiko.SSHClient. It is
        called outside the pool lock, so a slow handshake to one server does
        not block users of another. Prefers the busiest connection that still
        has room, so connections are added only when the others are full.
        """
        key = cls._key(access)

        with cls._lock:
            entries = cls._entries.setdefault(key, [])

            # Retire dropped connections; close them once nobody uses them.
            for entry in list(entries):
                if entry["usable"] and not cls._isActive(entry): entry["usable"] = False
                if not entry["usable"] and entry["users"] == 0:
                    entries.remove(entry)
                    cls._closeQuietly(entry)

            candidates = [entry for entry in entries if entry["usable"] and entry["users"] < cls.usersPerConnection]

            if candidates:
                entry = max(candidates, key=lambda candidate: candidate["users"])
                entry["users"] += 1
                return entry

        entry = {"key": key, "client": connect(), "users": 1, "usable": True}

        with cls._lock:
            cls._entries.setdefault(key, []).append(entry)

        return entry

    # +++++++++++++++++++++++++++++ release +++++++++++++++++++++++++++++++++
    @classmethod
    def release(cls, entry):
        """Drop one user; close the connection unless it is the idle spare."""
        with cls._lock:
            entry["users"] -= 1
            if entry["users"] > 0: return

            entries = cls._entries.get(entry["key"], [])
            otherIdle = any(other is not entry and other["users"] == 0 and other["usable"] for other in entries)

            if entry["usable"] and not otherIdle and cls._isActive(entry): return
            if entry in entries: entries.remove(entry)

        cls._closeQuietly(entry)

    # +++++++++++++++++++++++++++ retireEntry +++++++++++++++++++++++++++++++
    @classmethod
    def retireEntry(cls, entry):
        """Stop giving a connection to new users (for example, when the
        server refuses another channel on it). Current users keep it."""
        with cls._lock:
            entry["usable"] = False

    # +++++++++++++++++++++++++++ connectionCount +++++++++++++++++++++++++++
    @classmethod
    def connectionCount(cls):
        """Return how many pooled SSH connections this process holds open."""
        with cls._lock:
            return sum(len(entries) for key, entries in cls._entries.items() if key[0] == os.getpid())

    # +++++++++++++++++++++++++++++ closeAll ++++++++++++++++++++++++++++++++
    @classmethod
    def closeAll(cls):
        """Close this process's pooled connections at interpreter exit."""
        with cls._lock:
            ownEntries = [entry for key, entries in cls._entries.items() if key[0] == os.getpid() for entry in entries]
            for key in [key for key in cls._entries if key[0] == os.getpid()]: del cls._entries[key]

        for entry in ownEntries: cls._closeQuietly(entry)


atexit.register(_pglSSHConnectionPool.closeAll)


# =========================================================================
# VERIFIED SSH FILESYSTEM
# =========================================================================

class pglSSHFilesystem(SFTPFileSystem):
    """Provide verified SFTP access with serialized channel operations.

    Constructed by pglDatabase's caller-side backend resolver.

    Security:
        Load configured known-hosts files.
        Reject unknown or changed host keys.
        Do not automatically add keys or prompt for authentication.
        This is not a complete implementation of every OpenSSH policy.

    Authentication:
        Use resolved identity files and the caller's available SSH agent.
        Encrypted keys should be unlocked in the agent before use.

    Concurrency:
        Supported fsspec operations and returned file handles share one lock.
        Threaded Dask execution is permitted, but network I/O on this
        filesystem is serialized.
        Separate filesystem instances have independent locks and SFTP
        channels, carried on pooled SSH connections shared within the process
        (see _pglSSHConnectionPool).
        Multiprocessing/distributed transfer of live readers is not supported.

    Timeouts:
        ioTimeoutSeconds bounds blocking channel reads/writes.
        It does not bound a complete transfer, computation, or lock wait.
        Timeout failures propagate; no transparent reconnect is attempted.

    Lifetime:
        Keep the filesystem open while deferred readers use it.
        close() invalidates those readers.
        Never close it concurrently with active scientific I/O.
    """

    cachable = False

    # +++++++++++++++++++++++++++++ __init__ ++++++++++++++++++++++++++++++++
    def __init__(self, accessConfiguration, *, ioTimeoutSeconds=60):
        """Validate runtime configuration and open a verified SFTP connection.

        accessConfiguration comes from
        pglPostgres.getSSHAccessConfiguration().

        Opens SSH/SFTP, not PostgreSQL. Does not modify registered roots,
        scientific metadata, or authentication files.
        """
        expectedFields = {
            "version",
            "host",
            "port",
            "username",
            "connectTimeoutSeconds",
            "identityFiles",
            "knownHostsFiles",
            "identitiesOnly",
            "publicKeyAuthentication",
            "agentAvailable",
            "strictHostKeyChecking",
        }

        if not isinstance(accessConfiguration, dict) or set(accessConfiguration) != expectedFields:
            raise ValueError("Invalid SSH access configuration fields.")

        if type(ioTimeoutSeconds) is not int or ioTimeoutSeconds <= 0:
            raise ValueError("ioTimeoutSeconds must be a positive integer.")

        access = dict(accessConfiguration)

        if type(access["version"]) is not int or access["version"] != 1:
            raise ValueError("Unsupported SSH access configuration version.")

        for name in ("host", "username"):
            value = access[name]

            if not isinstance(value, str) or not value or any(character.isspace() for character in value) or "\x00" in value:
                raise ValueError(f"Invalid SSH access setting: {name}.")

        if type(access["port"]) is not int or not 1 <= access["port"] <= 65535:
            raise ValueError("Invalid SSH port.")

        if type(access["connectTimeoutSeconds"]) is not int or access["connectTimeoutSeconds"] <= 0:
            raise ValueError("SSH timeout must be a positive integer.")

        for name in ("identitiesOnly", "publicKeyAuthentication", "agentAvailable", "strictHostKeyChecking"):
            if type(access[name]) is not bool:
                raise ValueError(f"SSH setting {name} must be a boolean.")

        if not access["strictHostKeyChecking"]:
            raise ValueError("SSH payload access requires strict host-key checking.")

        if not access["publicKeyAuthentication"]:
            raise NotImplementedError("SSH payload access currently requires public-key authentication.")

        if access["identitiesOnly"]:
            raise NotImplementedError("IdentitiesOnly=True requires explicit agent-key filtering and is not supported by this adapter.")

        for name in ("identityFiles", "knownHostsFiles"):
            paths = access[name]

            if not isinstance(paths, list) or any(not isinstance(path, str) or not path or "\x00" in path for path in paths):
                raise ValueError(f"Invalid SSH path collection: {name}.")

            access[name] = list(paths)

        self._accessConfiguration = access
        self._ioTimeoutSeconds = ioTimeoutSeconds
        self._ioLock = RLock()
        self._pglDaskToken = uuid4().hex
        self._pglClosed = False
        self._remoteHashCommand = None
        self._readManyCompression = None
        self._pglConnection = None
        self.client = None
        self.ftp = None

        # The superclass calls our _connect(), not its AutoAddPolicy path.
        super().__init__(access["host"])

    # +++++++++++++++++++++++++ __dask_tokenize__ +++++++++++++++++++++++++++
    def __dask_tokenize__(self):
        """Return a runtime token without serializing credentials or reconnecting."""
        return ("pglSSHFilesystem", self._pglDaskToken)

    # ++++++++++++++++++++++++++++ get_mapper +++++++++++++++++++++++++++++++
    def get_mapper(self, root="", check=False, create=False, missing_exceptions=None):
        """Return a Zarr mapping that borrows this filesystem's lifetime.

        Task tokenization performs no I/O.
        Explicit check/create requests retain ordinary FSMap behavior.
        """
        if self._pglClosed:
            raise ValueError("SSH filesystem is closed.")

        return _pglSSHMap(root, self, check=check, create=create, missing_exceptions=missing_exceptions)

    # +++++++++++++++++++++++++++++ _connect ++++++++++++++++++++++++++++++++
    def _connect(self):
        """Connect (see _connectNow), reported as network activity while it waits, and as a failed connection if it cannot (for status displays)."""
        host = self._accessConfiguration["host"]
        with _pglNetworkActivity.waiting(f"Connecting to storage on {host}", host, self._accessConfiguration.get("connectTimeoutSeconds")):
            try:
                self._connectNow()
            except (OSError, EOFError, paramiko.SSHException) as error:
                _pglNetworkActivity.recordFailure(host, error)
                raise
        _pglNetworkActivity.recordConnected(host)

    # ++++++++++++++++++++++++++++ _connectNow ++++++++++++++++++++++++++++++
    def _connectNow(self):
        """Verify the host, authenticate, and install serialized SFTP access.

        Called by construction. Borrows a pooled SSH connection (opening and
        verifying a new one only when the pool has none with room) and opens
        this filesystem's own SFTP channel on it. Failures release the
        borrowed connection; a newly created client that fails to
        authenticate is closed. Known-host marker directives and certificate
        identities remain unsupported rather than being silently ignored.
        """
        access = self._accessConfiguration
        timeout = access["connectTimeoutSeconds"]

        # ++++++++++++++++++++++++ connectClient +++++++++++++++++++++++++++
        def connectClient():
            """Open, verify, and authenticate one new SSH connection."""
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.RejectPolicy())

            try:
                loadedFiles = 0

                for filename in access["knownHostsFiles"]:
                    path = Path(filename)

                    if not path.exists():
                        continue

                    if not path.is_file():
                        raise ValueError("A configured known-hosts path is not a regular file.")

                    for line in path.read_text(encoding="utf-8").splitlines():
                        stripped = line.strip()

                        if stripped and not stripped.startswith("#") and stripped.startswith("@"):
                            raise NotImplementedError("Known-hosts marker directives require additional support; this adapter refuses to ignore them.")

                    client.load_host_keys(str(path))
                    loadedFiles += 1

                if not loadedFiles:
                    raise ValueError("No configured known-hosts file could be loaded.")

                keyFiles = []

                for filename in access["identityFiles"]:
                    path = Path(filename)

                    if not path.is_file():
                        continue

                    if path.name.endswith("-cert.pub") or Path(str(path) + "-cert.pub").exists():
                        raise NotImplementedError("SSH certificate identities are not supported by this adapter.")

                    keyFiles.append(str(path))

                client.connect(hostname=access["host"], port=access["port"], username=access["username"], key_filename=keyFiles or None, allow_agent=access["agentAvailable"], look_for_keys=False, timeout=timeout, banner_timeout=timeout, auth_timeout=timeout, channel_timeout=timeout)

                transport = client.get_transport()

                if transport is None or not transport.is_active():
                    raise OSError("SSH transport is not active after authentication.")

                transport.set_keepalive(15)
                return client

            except BaseException:
                client.close()
                raise

        # +++++++++++++++++++++++++ openChannel ++++++++++++++++++++++++++++
        def openChannel(entry):
            """Open this filesystem's SFTP channel on a pooled connection."""
            # Set the channel timeout before SFTP's initial protocol exchange,
            # not just after open_sftp() has completed.
            channel = entry["client"].get_transport().open_session(timeout=timeout)

            try:
                channel.settimeout(self._ioTimeoutSeconds)
                channel.invoke_subsystem("sftp")
                return paramiko.SFTPClient(channel)
            except BaseException:
                channel.close()
                raise

        entry = _pglSSHConnectionPool.acquire(access, connectClient)

        try:
            try:
                sftp = openChannel(entry)
            except paramiko.ChannelException:
                # The server refused another channel on this connection (its
                # MaxSessions is lower than assumed). Stop sharing it and
                # retry once on a connection with room.
                _pglSSHConnectionPool.retireEntry(entry)
                _pglSSHConnectionPool.release(entry)
                entry = None
                entry = _pglSSHConnectionPool.acquire(access, connectClient)
                sftp = openChannel(entry)

        except BaseException:
            if entry is not None: _pglSSHConnectionPool.release(entry)
            raise

        self._pglConnection = entry
        self.client = entry["client"]
        self.ftp = _pglSFTPClient(sftp, self._ioLock, host=self._accessConfiguration["host"])

    # +++++++++++++++++++++++++++++++ _open +++++++++++++++++++++++++++++++++
    @_reportsDrops
    def _open(self, path, mode="rb", block_size=None, **kwargs):
        """Open a binary file protected by the shared SFTP operation lock.

        Used by fsspec, including its text wrappers.
        Filesystem transactions are unsupported; database coordinators manage
        their own staging and publication.

        Exclusive x modes retain exclusive-create protection.
        No fallback to overwrite mode is attempted.
        """
        with self._ioLock:
            if self._pglClosed:
                raise ValueError("SSH filesystem is closed.")

            if kwargs.get("autocommit", True) is False:
                raise NotImplementedError("Filesystem transactions are not supported by this SSH adapter.")

            supportedModes = {"rb", "wb", "ab", "xb", "rb+", "wb+", "ab+", "xb+", "r+b", "w+b", "a+b", "x+b"}

            if mode not in supportedModes:
                raise ValueError(f"Unsupported binary SFTP file mode: {mode!r}")

            path = self._strip_protocol(path)

            if not isinstance(path, str) or not path.startswith("/"):
                raise ValueError("SSH payload paths must be absolute server paths.")

            return self.ftp.open(path, mode, bufsize=0)

    # +++++++++++++++++++++++++++++ makedirs +++++++++++++++++++++++++++++++
    @_reportsDrops
    def makedirs(self, path, exist_ok=False, mode=511):
        """Create a directory and any missing parents.

        fsspec's SFTP version stats every path component on every call, which
        costs one network round-trip per component even when the directory
        already exists. This checks the full path first and walks upward only
        through components that are actually missing.
        """
        path = self._strip_protocol(path).rstrip("/") or "/"

        try:
            info = self.info(path)
        except FileNotFoundError:
            info = None

        if info is not None:
            if info["type"] == "directory" and exist_ok: return
            raise FileExistsError(f"File exists: {path}")

        parent = posixpath.dirname(path)
        if parent and parent != path: self.makedirs(parent, exist_ok=True)

        try:
            self.ftp.mkdir(path, mode)
        except OSError:
            # Another writer may have created it between the check and mkdir.
            if not (exist_ok and self.isdir(path)): raise

    # +++++++++++++++++++++++++++ serverSHA256 ++++++++++++++++++++++++++++++
    @_reportsDrops
    def serverSHA256(self, path):
        """Hash one stored file on the server; see serverSHA256Many."""
        identities = self.serverSHA256Many([path])
        return None if identities is None else identities[0]

    # +++++++++++++++++++++++++ serverSHA256Many ++++++++++++++++++++++++++++
    @_reportsDrops
    def serverSHA256Many(self, paths, *, batchSize=200, batchBytes=256 * 1024 * 1024, parallel=4):
        """Hash stored files on the server instead of downloading them.

        Returns a list of {"sha256", "size_bytes"} in the order of paths, or
        None when the server offers no usable sha256sum/shasum or a path cannot
        be passed safely to a shell; callers then read the bytes instead
        (pglStorage.hashFiles).

        Verifies the same stored bytes a read-back would, without moving them
        across the network. One remote command hashes up to batchSize files
        or about batchBytes, so verifying many small files (e.g. Zarr chunks)
        costs a few round trips rather than one per file. After the first
        batch, up to `parallel` batches run at once on separate SSH channels,
        since one sha256sum process uses a single server core. Sizes come
        from one SFTP stat or directory listing per parent directory.
        Concurrent writers are unsupported, as for any read-back
        verification. Hashing does not hold the SFTP lock.
        """
        if self._pglClosed:
            raise ValueError("SSH filesystem is closed.")

        paths = [self._strip_protocol(path) for path in paths]
        if not paths: return []

        # Only pass plain absolute paths to the remote shell. shlex.quote
        # handles spaces and quotes; "!" can trigger csh history expansion, and
        # backslashes or newlines change how sha256sum prints the name.
        for path in paths:
            if not isinstance(path, str) or not path.startswith("/") or any(character in path for character in ("\x00", "\n", "\r", "!", "\\")):
                return None

        sizes = self._remoteSizes(paths)

        # Split by count and bytes so large files spread across parallel batches.
        batches, batch, batchTotal = [], [], 0
        for path in paths:
            if batch and (len(batch) >= batchSize or batchTotal + sizes[path] > batchBytes):
                batches.append(batch)
                batch, batchTotal = [], 0
            batch.append(path)
            batchTotal += sizes[path]
        batches.append(batch)

        def hashBatch(batch):
            return self._runServerHash(batch, timeout=self._ioTimeoutSeconds + sum(sizes[path] for path in batch) / (20 * 1024 * 1024))

        # The first batch detects the server's hash command; later batches
        # reuse it and raise rather than return None if it stops working.
        results = [hashBatch(batches[0])]
        if results[0] is None: return None

        if len(batches) > 1:
            with ThreadPoolExecutor(max_workers=max(1, min(parallel, len(batches) - 1))) as pool:
                results.extend(pool.map(hashBatch, batches[1:]))

        digests = [digest for batchDigests in results for digest in batchDigests]
        return [{"sha256": digest, "size_bytes": sizes[path]} for path, digest in zip(paths, digests)]

    # +++++++++++++++++++++++++++++ readMany ++++++++++++++++++++++++++++++++
    @_reportsDrops
    def readMany(self, paths, sizes):
        """Read several whole files with one remote command; returns their bytes or None.

        Opening, reading, and closing one file over SFTP takes several network
        round trips each (about a second per small file on a distant server).
        This streams all of them through one `cat` on a separate SSH channel
        instead: one round trip plus the transfer, compressed with gzip when
        the server has it (JSON shrinks several-fold, which matters on a slow
        link). sizes are the expected byte counts (e.g. from a manifest) that
        split the stream. Callers must still verify each file's contents.

        Returns None, for the caller to read the files one at a time, when a
        path cannot be passed safely to the remote shell, a file is missing,
        or the output does not have the expected length. Does not hold the
        SFTP lock.
        """
        if self._pglClosed:
            raise ValueError("SSH filesystem is closed.")

        paths = [self._strip_protocol(path) for path in paths]
        if not paths: return []
        if len(sizes) != len(paths) or any(type(size) is not int or size < 0 for size in sizes): raise ValueError("readMany needs one nonnegative byte count per path.")

        # Plain absolute paths only, as for serverSHA256Many.
        for path in paths:
            if not isinstance(path, str) or not path.startswith("/") or any(character in path for character in ("\x00", "\n", "\r", "!", "\\")):
                return None

        total = sum(sizes)
        quoted = " ".join(shlex.quote(path) for path in paths)
        # Shell startup files may print first; the marker starts the file bytes.
        marker = b"PGL-READ-MANY-" + uuid4().hex.encode() + b"\n"
        compressions = [self._readManyCompression] if self._readManyCompression is not None else [True, False]

        for compressed in compressions:
            command = f"printf '%s\\n' {marker.decode().strip()} && cat -- {quoted}" + (" | gzip -1 -c" if compressed else "")
            _, stdout, _ = self.client.exec_command(command, timeout=self._ioTimeoutSeconds + total / (1024 * 1024))
            # read the stream in pieces, so transfer progress updates as it arrives (compressed bytes: the real download)
            activity = _pglNetworkActivity.start(f"Downloading {len(paths)} file{'s' if len(paths) != 1 else ''} ({_pglNetworkActivity.formatBytes(total)}, compressed)", self._accessConfiguration["host"])
            pieces = []
            try:
                while True:
                    piece = stdout.read(256 * 1024)
                    if not piece: break
                    pieces.append(piece)
                    _pglNetworkActivity.advance(activity, len(piece))
            finally:
                _pglNetworkActivity.finish(activity)
            output = b"".join(pieces)
            status = stdout.channel.recv_exit_status()
            start = output.find(marker)
            content = None
            if status == 0 and start >= 0:
                content = output[start + len(marker):]
                if compressed:
                    # never expand beyond the expected bytes (+1 to detect excess)
                    try:
                        decompressor = zlib.decompressobj(wbits=31)
                        content = decompressor.decompress(content, total + 1)
                        if not decompressor.eof: content = None
                    except zlib.error:
                        content = None
            # a missing file leaves the stream short (cat's status is lost in the pipe)
            if content is not None and len(content) == total:
                self._readManyCompression = compressed
                files, offset = [], 0
                for size in sizes:
                    files.append(content[offset:offset + size])
                    offset += size
                return files
            if self._readManyCompression is not None: return None

        return None

    # +++++++++++++++++++++++++++++++ listTree ++++++++++++++++++++++++++++++
    @_reportsDrops
    def listTree(self, path):
        """Everything in a folder with one remote command: {"files": {path: size}, "folders": [path, ...]} (the folder itself
        among them), or {"files": {}, "folders": []} if it is not there.

        Listing a folder over SFTP costs a few network round trips per folder
        in it (most of a minute for a few dozen on a distant server); this
        runs find on the server instead, with wc -c for the sizes (POSIX, so
        on Linux and macOS alike). Returns None, for the caller to list it
        over SFTP, when the path cannot be passed safely to the remote shell
        or the output is not as expected. Does not hold the SFTP lock.
        """
        if self._pglClosed:
            raise ValueError("SSH filesystem is closed.")

        path = self._strip_protocol(path).rstrip("/")
        if not isinstance(path, str) or not path.startswith("/") or any(character in path for character in ("\x00", "\n", "\r", "!", "\\")): return None

        quoted = shlex.quote(path)
        # Shell startup files may print first; the marker starts the listing. ls -d says whether the folder is there; find prints
        # each folder's path, and wc -c each file's size and path (plus a total line for each batch of files).
        marker = "PGL-LIST-TREE-" + uuid4().hex
        command = f"printf '%s\\n' {marker} ; ls -d -- {quoted} ; find {quoted} -type d -print -o -type f -exec wc -c {{}} +"
        _, stdout, stderr = self.client.exec_command(command, timeout=self._ioTimeoutSeconds)
        output = stdout.read().decode("utf-8", errors="replace")
        stderr.read()
        stdout.channel.recv_exit_status()
        lines = output.splitlines()
        if marker not in lines: return None
        lines = lines[lines.index(marker) + 1:]
        if not lines or lines[0] != path: return {"files": {}, "folders": []}

        files, folders = {}, []
        for line in lines[1:]:
            if line == path or line.startswith(path + "/"):
                folders.append(line)
                continue
            match = re.match(r"^\s*(\d+) (.*)$", line)
            if match is None: return None
            if match.group(2) == "total": continue
            # a name with a newline in it would not read back as a path in the folder: list it over SFTP instead
            if not match.group(2).startswith(path + "/"): return None
            files[match.group(2)] = int(match.group(1))
        return {"files": files, "folders": folders}

    # +++++++++++++++++++++++++++++ removeMany ++++++++++++++++++++++++++++++
    @_reportsDrops
    def removeMany(self, paths, *, folders=False, batchSize=200, progress=None):
        """Delete several files (folders=True: empty folders) with one remote command per batch; returns the paths still there.

        Deleting over SFTP costs a network round trip per file, minutes for a
        few thousand files on a distant server. This runs rm (rmdir) on the
        server instead, batchSize paths at a time, then lists which of them
        are still there. Give folders deepest first: rmdir leaves any that
        are not empty, and those are among the paths returned. progress(done)
        is called after each batch with how many paths were handled so far.

        Returns None, for the caller to delete them one at a time over SFTP,
        when a path cannot be passed safely to the remote shell or the server
        does not run the command (first batch only; later failures raise).
        Does not hold the SFTP lock.
        """
        if self._pglClosed:
            raise ValueError("SSH filesystem is closed.")

        paths = [self._strip_protocol(path) for path in paths]
        if not paths: return []

        # Plain absolute paths only, as for serverSHA256Many.
        for path in paths:
            if not isinstance(path, str) or not path.startswith("/") or any(character in path for character in ("\x00", "\n", "\r", "!", "\\")):
                return None

        remaining = []
        for start in range(0, len(paths), batchSize):
            batch = paths[start:start + batchSize]
            quoted = " ".join(shlex.quote(path) for path in batch)
            # Shell startup files may print first; the marker starts the list of paths still there (ls -d prints each one that exists).
            marker = "PGL-REMOVE-MANY-" + uuid4().hex
            command = f"printf '%s\\n' {marker} ; {'rmdir' if folders else 'rm -f'} -- {quoted} ; ls -d -- {quoted}"
            _, stdout, stderr = self.client.exec_command(command, timeout=self._ioTimeoutSeconds + len(batch) / 100)
            output = stdout.read().decode("utf-8", errors="replace")
            stderr.read()
            stdout.channel.recv_exit_status()
            lines = output.splitlines()
            if marker not in lines:
                if start == 0: return None
                raise OSError(f"Deleting on the server failed for {len(batch)} path(s) starting with {batch[0]!r}.")
            listed = set(lines[lines.index(marker) + 1:])
            remaining += [path for path in batch if path in listed]
            if progress is not None: progress(start + len(batch))

        return remaining

    # +++++++++++++++++++++++++++++ _remoteSizes ++++++++++++++++++++++++++++
    def _remoteSizes(self, paths):
        """Return {path: size}, stat'ing lone files and listing shared parents."""
        byParent = {}
        for path in paths: byParent.setdefault(posixpath.dirname(path), []).append(path)

        sizes = {}

        with self._ioLock:
            for parent, children in byParent.items():
                if len(children) == 1:
                    sizes[children[0]] = self.ftp.stat(children[0]).st_size
                    continue

                listed = {entry.filename: entry.st_size for entry in self.ftp.listdir_attr(parent)}

                for child in children:
                    name = posixpath.basename(child)
                    if name not in listed: raise FileNotFoundError(child)
                    sizes[child] = listed[name]

        return sizes

    # ++++++++++++++++++++++++++++ _runServerHash +++++++++++++++++++++++++++
    def _runServerHash(self, paths, *, timeout):
        """Run sha256sum (or shasum -a 256) on the server; return digests.

        Detects the available command once per filesystem. Returns None if
        neither works; a previously working command failing later raises.
        """
        commands = [self._remoteHashCommand] if self._remoteHashCommand else ["sha256sum", "shasum -a 256"]
        quoted = " ".join(shlex.quote(path) for path in paths)

        for command in commands:
            _, stdout, _ = self.client.exec_command(f"{command} {quoted}", timeout=timeout)
            output = stdout.read().decode("utf-8", errors="replace")
            status = stdout.channel.recv_exit_status()

            # Login-shell startup files may print first; digest lines are last,
            # one per path in argument order ("<hex>  <path>" or "<hex> *<path>").
            lines = [line for line in output.splitlines() if line.strip()][-len(paths):]
            matches = [re.match(r"^([0-9a-f]{64}) [ *](.*)$", line) for line in lines]

            if status == 0 and len(matches) == len(paths) and all(match is not None and match.group(2) == path for match, path in zip(matches, paths)):
                self._remoteHashCommand = command
                return [match.group(1) for match in matches]

            if self._remoteHashCommand:
                raise OSError(f"Server-side hashing failed (exit status {status}) for {len(paths)} file(s) starting with {paths[0]!r}.")

        return None

    # +++++++++++++++++++++++++++++ rsyncUpload +++++++++++++++++++++++++++++
    def rsyncUpload(self, sourceRoot, keys, destinationRoot, *, progress=None):
        """Upload local files to the same relative keys with rsync over SSH.

        sourceRoot: local directory. keys: paths relative to both roots.
        destinationRoot: directory on this filesystem's server.

        Returns True after rsync succeeds, or False without transferring
        anything when no local rsync 3.1+ is installed or rsync cannot log in
        with this filesystem's SSH settings; callers then copy over SFTP.
        Files already present with the same size and modification time are
        skipped, and interrupted files keep their partial data (--partial),
        so running the same upload again resumes it. Callers must verify the
        stored bytes afterwards (for example with pglStorage.hashFiles).

        Uses the configured user, port, identity files, and known-hosts files
        with strict host-key checking and no password prompts (BatchMode).
        """
        keys = list(keys)
        if not keys: return True

        for key in keys:
            if not isinstance(key, str) or not key or key.startswith("/") or any(character in key for character in ("\x00", "\n", "\r")) or any(part in ("", ".", "..") for part in key.split("/")):
                raise ValueError(f"Invalid rsync object key: {key!r}")

        rsync = _localRsync()
        if rsync is None: return False

        access = self._accessConfiguration
        knownHosts = [path for path in access["knownHostsFiles"] if Path(path).is_file()]
        identities = [path for path in access["identityFiles"] if Path(path).is_file()]

        # ssh_config separates known-hosts files with spaces.
        if not knownHosts or any(character.isspace() for path in knownHosts for character in path):
            return False

        ssh = ["ssh", "-p", str(access["port"]), "-l", access["username"], "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + " ".join(knownHosts), "-o", f"ConnectTimeout={access['connectTimeoutSeconds']}", "-o", "ServerAliveInterval=15"]
        for identity in identities: ssh += ["-i", identity]
        if not access["agentAvailable"]: ssh += ["-o", "IdentityAgent=none"]

        # Check login and the server's rsync before starting the transfer.
        try:
            check = subprocess.run([*ssh, access["host"], "rsync --version"], capture_output=True, timeout=access["connectTimeoutSeconds"] + 30)
        except (OSError, subprocess.TimeoutExpired) as error:
            check = None
            detail = str(error)
        else:
            detail = check.stderr.decode("utf-8", errors="replace").strip()[-300:]

        if check is None or check.returncode != 0 or b"rsync" not in check.stdout:
            pglMessages.warning(f"rsync over SSH to {access['host']} is unavailable, so files will be copied over SFTP instead (slower, and an interrupted copy restarts each file). {detail}".strip(), level=1)
            return False

        destinationRoot = self._strip_protocol(destinationRoot).rstrip("/")
        listFile = tempfile.NamedTemporaryFile("wb", suffix=".rsync", delete=False)

        try:
            with listFile:
                listFile.write(b"\0".join(key.encode("utf-8") for key in keys) + b"\0")

            # -t keeps modification times so a rerun can skip completed files;
            # -s passes paths to the server without shell interpretation.
            command = [rsync, "-t", "--partial", "-s", "--from0", f"--files-from={listFile.name}", "--info=progress2", "--no-inc-recursive", "-e", shlex.join(ssh), str(sourceRoot).rstrip("/") + "/", f"{access['host']}:{destinationRoot}/"]
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            tail = []

            try:
                pending = b""
                while True:
                    chunk = process.stdout.read1(65536) if hasattr(process.stdout, "read1") else process.stdout.read(65536)
                    if not chunk: break
                    pending += chunk
                    *lines, pending = re.split(rb"[\r\n]", pending)

                    for line in lines:
                        text = line.decode("utf-8", errors="replace").strip()
                        if not text: continue
                        match = re.match(r"^([\d,]+)\s+(\d+)%\s+(\S+)\s+(\S+)", text)

                        if match is None:
                            tail = (tail + [text])[-20:]
                        elif progress is not None:
                            sent = int(match.group(1).replace(",", ""))
                            progress(int(match.group(2)) / 100, f"rsync {sent / 1e9:.2f} GB at {match.group(3)}, {match.group(4)} left")

                status = process.wait()
            except BaseException:
                # Keep partial files for the next attempt, but stop rsync now.
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise

            if status != 0:
                raise OSError(f"rsync to {access['host']} failed with exit status {status}: " + " | ".join(tail[-5:]) + ". Run the export again to resume from the files already transferred.")

        finally:
            try:
                os.unlink(listFile.name)
            except OSError:
                pass

        if progress is not None: progress(1, f"rsync transferred {len(keys)} file(s)")
        return True

    # +++++++++++++++++++++++++++++++ close +++++++++++++++++++++++++++++++++
    def close(self):
        """Close this filesystem's SFTP channel after dependent readers finish.

        Releases the pooled SSH connection, which closes once no other
        filesystem in the process uses it (one idle connection per server is
        kept for reuse; see _pglSSHConnectionPool).
        Idempotent. Does not delete files or modify catalog records.
        Acquires the operation lock; it is not a cancellation mechanism for
        active transfers or an alternative to joining worker tasks.
        """
        with self._ioLock:
            if self._pglClosed:
                return

            self._pglClosed = True

            try:
                if self.ftp is not None:
                    self.ftp.close()
            finally:
                if self._pglConnection is not None:
                    _pglSSHConnectionPool.release(self._pglConnection)
                    self._pglConnection = None
