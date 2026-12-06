
################################################################
#   filename: pglInfo.py
#    purpose: Provides package version and repository provenance utilities for pgl
#         by: JLG
#       date: Oct 21, 2026
################################################################
            
import functools
import inspect
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path

import numpy as np


class pglInfo:
    """Package metadata without graphics or device dependencies."""

    @classmethod
    def getPGLDir(cls):
        pglDir = inspect.getfile(cls)
        pglDir = os.path.dirname(os.path.dirname(pglDir))
        return(Path(pglDir))

    # ========================================================================
    @classmethod
    def _gitStamp(cls):
        """Modification times of git's HEAD and ref files, so cached answers refresh after a commit or checkout.

        Reads files only, never runs git. None when the checkout is not a
        plain .git folder (for example a worktree), which keeps the old
        per-kernel caching.
        """
        gitDir = cls.getPGLDir() / ".git"
        if not gitDir.is_dir(): return None
        stamps = []
        for name in ("HEAD", "packed-refs"):
            try: stamps.append((gitDir / name).stat().st_mtime_ns)
            except OSError: stamps.append(None)
        try:
            head = (gitDir / "HEAD").read_text().strip()
            if head.startswith("ref: "): stamps.append((gitDir / head[5:]).stat().st_mtime_ns)
        except OSError:
            stamps.append(None)
        return tuple(stamps)

    # ========================================================================
    @classmethod
    def getRepoRevision(cls):
        """Get the git commit of the PGL checkout, cached until HEAD moves."""
        return cls._repoRevision(cls._gitStamp())

    @classmethod
    @functools.lru_cache(maxsize=4)
    def _repoRevision(cls, stamp):
        try:
            result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=cls.getPGLDir())
            return result.stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            return "Unknown"

    # ========================================================================
    @classmethod
    def getRepoDirtyFiles(cls):
        '''
        Get the list of files with uncommitted changes
        '''
        try:
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True, text=True, check=True, cwd=cls.getPGLDir()
            )
            # each line looks like " M pgl/pglDraw.py" or "?? newfile.py"
            return [line[3:] for line in result.stdout.splitlines()]
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            return []

    # ========================================================================
    @classmethod
    def getRepoBranch(cls):
        """Get the checked-out branch, cached until HEAD moves."""
        return cls._repoBranch(cls._gitStamp())

    @classmethod
    @functools.lru_cache(maxsize=4)
    def _repoBranch(cls, stamp):
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True, text=True, check=True, cwd=cls.getPGLDir()
            )
            return result.stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            return "unknown"

    # ========================================================================
    @classmethod
    def getRepoState(cls):
        """Summarize the PGL checkout: version, commit, branch, and local changes.

        localChangesSha256 hashes the current contents of every modified,
        added, deleted, or untracked file git reports, so the same commit and
        hash mean the same code. It is None for a clean checkout. Costs one
        git status call (~25 ms) plus reading the changed files; no diff is
        computed or stored.
        """
        import hashlib

        changed = cls.getRepoDirtyFiles()
        digest = hashlib.sha256()
        for name in sorted(changed):
            # Renames are reported as "old -> new"; hash the new path.
            name = name.split(" -> ")[-1].strip('"')
            path = cls.getPGLDir() / name
            try: content = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "not a file"
            except OSError: content = "unreadable"
            digest.update(f"{name}\0{content}\n".encode("utf-8"))
        return {
            "version": cls.version(),
            "commit": cls.getRepoRevision(),
            "branch": cls.getRepoBranch(),
            "changedFiles": changed,
            "localChangesSha256": digest.hexdigest() if changed else None,
        }

    @classmethod
    def version(cls):
        try:
            v = _pkg_version("pgl")
        except PackageNotFoundError:
            v = "unknown"
        return v

    @classmethod
    def versionDict(cls):
        return {
            "version": cls.version(),
            "github": cls.getRepoRevision(),
            "dirtyFiles": cls.getRepoDirtyFiles(),
            "branch": cls.getRepoBranch(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__
        }
