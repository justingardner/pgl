################################################################
#   filename: pglPostgres.py
#    purpose: PostgreSQL configuration, connections, and local
#             server management
#         by: JLG
#       date: Oct 5, 2026
################################################################

import atexit
import copy
import getpass
import json
import os
import platform
import posixpath
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
from contextlib import contextmanager, nullcontext
from pathlib import Path
from urllib.parse import unquote, urlsplit

import psycopg
from psycopg import sql
from fsspec import AbstractFileSystem
from fsspec.core import url_to_fs
from traitlets import Bool, Int, Unicode, List

from .pglMessages import pglMessages
from .pglProgress import _pglNetworkActivity
from .pglSettings import pglTraitSettings


################################################################
# PostgreSQL connection transport
################################################################

class _pglReportingCursor(psycopg.Cursor):
    """A cursor that reports its queries as network activity (_pglNetworkActivity) for status displays.

    While a query runs it shows as e.g. "Reading the database (storage
    locations)"; when its result has arrived, the result's size is counted,
    so a large result also measures the link's download speed. Installed by
    pglPostgres.connect() on the connections it returns, which carry the
    server's name in _pglNetworkHost.
    """
    # SQL verbs that change the database; others read it
    WRITE_VERBS = {"INSERT", "UPDATE", "DELETE", "MERGE", "CREATE", "ALTER", "DROP", "TRUNCATE", "GRANT", "REVOKE", "COPY"}
    # rows measured to estimate a result's size (measuring every value of a large result would cost more than it reports)
    SAMPLE_ROWS = 64

    # =====================================================================
    def execute(self, query, params=None, **kwargs):
        """Run a query (see psycopg.Cursor.execute), reported while it runs and counted when its result arrives."""
        token = _pglNetworkActivity.start(self._describe(query), getattr(self.connection, "_pglNetworkHost", ""))
        try:
            result = super().execute(query, params, **kwargs)
            _pglNetworkActivity.advance(token, self._resultBytes())
            return result
        except (psycopg.OperationalError, psycopg.InterfaceError) as error:
            self._noteDropped(error)
            raise
        except self.SCHEMA_ERRORS as error:
            _pglNetworkActivity.recordProblem(getattr(self.connection, "_pglNetworkHost", ""), "schema", error)
            raise
        finally:
            _pglNetworkActivity.finish(token)

    # =====================================================================
    def executemany(self, query, paramsSeq, **kwargs):
        """Run a query for each parameter set (see psycopg.Cursor.executemany), reported while it runs."""
        token = _pglNetworkActivity.start(self._describe(query), getattr(self.connection, "_pglNetworkHost", ""))
        try:
            return super().executemany(query, paramsSeq, **kwargs)
        except (psycopg.OperationalError, psycopg.InterfaceError) as error:
            self._noteDropped(error)
            raise
        except self.SCHEMA_ERRORS as error:
            _pglNetworkActivity.recordProblem(getattr(self.connection, "_pglNetworkHost", ""), "schema", error)
            raise
        finally:
            _pglNetworkActivity.finish(token)

    # errors that say the database's schema (or its grants) is not what this PGL expects, e.g. it is older: reported for status displays
    SCHEMA_ERRORS = (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn, psycopg.errors.UndefinedFunction, psycopg.errors.InsufficientPrivilege)

    # =====================================================================
    def _noteDropped(self, error):
        """A query that failed because the connection dropped: report the server's connection as failed (see _pglNetworkActivity.recordFailure)."""
        if getattr(self.connection, "broken", False) or self.connection.closed:
            _pglNetworkActivity.recordFailure(getattr(self.connection, "_pglNetworkHost", ""), error)

    # =====================================================================
    def _describe(self, query):
        """What a query does, for people: "Reading the database (storage locations)"."""
        try:
            text = query.as_string(self) if isinstance(query, sql.Composable) else query.decode("utf-8", "replace") if isinstance(query, bytes) else str(query)
        except Exception:
            return "Querying the database"
        text = text[:4000]
        verb = text.split(None, 1)[0].upper() if text.strip() else ""
        action = "Writing" if verb in self.WRITE_VERBS else "Reading" if verb in {"SELECT", "WITH", "SHOW", "TABLE", "VALUES"} else "Querying"
        # the first table named: after FROM, INTO, UPDATE or TABLE, without its schema
        match = re.search(r'\b(?:FROM|INTO|UPDATE|TABLE)\s+(?:"?\w+"?\.)?"?(\w+)"?', text, re.IGNORECASE)
        table = match.group(1).replace("_", " ") if match and not match.group(1).startswith("pg_") else ""
        return f"{action} the database ({table})" if table else f"{action} the database"

    # =====================================================================
    def _resultBytes(self):
        """About how many bytes the last result took on the network: its values (measured on a sample of rows) plus per-row framing."""
        try:
            result = self.pgresult
            if result is None: return 0
            nRows, nFields = result.ntuples, result.nfields
            if not nRows or not nFields: return 0
            sampled = min(nRows, self.SAMPLE_ROWS)
            valueBytes = sum(len(result.get_value(row, field) or b"") for row in range(sampled) for field in range(nFields))
            # each row is a message: 5 bytes of header, 2 for the field count, 4 per field for its length
            return round(valueBytes * nRows / sampled) + nRows * (7 + 4 * nFields)
        except Exception:
            return 0  # only a report: never let measuring fail a query


###########################################################################
# When a password was saved in the keychain
###########################################################################
def _keychainSavedWhen(service, account, readPassword):
    """When the keychain's password for (service, account) was saved: a datetime (local time; on macOS, from the keychain's record of
    the item, read without its password), True if one is saved but not when (readPassword() says whether one is, elsewhere), or
    None if none is saved. For the hints the settings dialogs show in an empty password field (e.g. "Password saved (Dec 29, 2026)")."""
    from datetime import datetime, timezone
    security = shutil.which("security") if sys.platform == "darwin" else None
    if security is not None:
        try:
            result = subprocess.run([security, "find-generic-password", "-s", service, "-a", account], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            result = None
        if result is not None:
            # 44: no such item
            if result.returncode != 0: return None
            match = re.search(r'"mdat"<timedate>=\S*\s+"(\d{14})Z', result.stdout)
            if match: return datetime.strptime(match.group(1), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).astimezone()
            return True
    try: return True if readPassword() else None
    except Exception: return None


def _keychainSavedText(when, what="Password"):
    """The gray text an empty password field shows for _keychainSavedWhen's answer: "Password saved (Dec 30, 2026)", "Password
    saved" (when not known), or "" (none saved). what names it (e.g. "API key"). The one wording every Store in keychain field uses."""
    if not when: return ""
    if when is True: return f"{what} saved"
    return f"{what} saved ({when:%b} {when.day}, {when:%Y})"


###########################################################################
# SSH logins with a password saved in the keychain
###########################################################################
class _pglSSHLogin:
    """
    Logins over SSH with a password saved in the keychain, for computers reached without an SSH key: the database's
    server (pglPostgresTransport, and reading files over SFTP) and the computers runs run on (pglActionRunnerSSH).

    A login is "user@host" (this computer's user name when the host names none), which is also its keychain entry
    (service SERVICE). storePassword() logs in with the password and saves it only once that works. A login then makes one
    shared OpenSSH connection (a control socket in /tmp/pgl-ssh-<uid>, private to this user) that every program here uses
    for PERSIST, so the password (and Duo, where the computer asks for it) is needed once in that time. ssh reads the
    password through a small program (SSH_ASKPASS) that takes it from the keychain, so it is never in a file, a command
    line or the environment. Duo's prompt is answered DUO_ANSWER (1: a push to your phone).
    """
    SERVICE = "pgl.ssh.v1"
    PERSIST = "12h"
    LOGIN_SECONDS = 120
    CONNECT_SECONDS = 30
    RECHECK_SECONDS = 60
    DUO_ANSWER = "1"
    _known = {}
    _lock = threading.Lock()

    # =====================================================================
    @staticmethod
    def login(host, user=None):
        """user@host for host (which may name its user, else user, else this computer's user name)."""
        named, _, name = str(host).rpartition("@")
        return f"{named or user or getpass.getuser()}@{name}"

    # =====================================================================
    @staticmethod
    def store():
        """The keychain (the OS credential store database passwords are kept in), or None."""
        return pglPostgres._passwordStore()

    # =====================================================================
    @classmethod
    def hasPassword(cls, login):
        """Whether a password is saved in the keychain for login, remembered for RECHECK_SECONDS."""
        known = cls._known.get(login)
        if known is not None and time.monotonic() - known[1] < cls.RECHECK_SECONDS: return known[0]
        saved = cls.password(login) is not None
        cls._known[login] = (saved, time.monotonic())
        return saved

    # =====================================================================
    @classmethod
    def savedWhen(cls, login):
        """When the password for login was saved in the keychain: a datetime (local time), True if one is saved but not when, or
        None if none is saved (see _keychainSavedWhen)."""
        return _keychainSavedWhen(cls.SERVICE, login, lambda: cls.password(login))

    # =====================================================================
    @classmethod
    def password(cls, login):
        """The password saved for login, or None (for an SFTP connection, which cannot use the shared OpenSSH connection)."""
        store = cls.store()
        try:
            return (store.get_password(cls.SERVICE, login) or None) if store is not None else None
        except Exception:
            return None

    # =====================================================================
    @classmethod
    def withPassword(cls, url, options):
        """SFTP options (fsspec, paramiko) for url (ssh:// or sftp://), with the password saved for its login added when there is
        one and options give none. paramiko cannot use the shared OpenSSH connection, so it logs in with the password itself."""
        options = dict(options or {})
        if "password" in options: return options
        parts = urlsplit(str(url))
        if parts.scheme not in ("ssh", "sftp") or not parts.hostname: return options
        login = cls.login(parts.hostname, parts.username or options.get("username"))
        if not cls.hasPassword(login): return options
        password = cls.password(login)
        if password is not None: options["password"] = password
        return options

    # =====================================================================
    @classmethod
    def storePassword(cls, login, password, *, port=None, duo=False):
        """Log in as login with password (and Duo if duo: a push, approve it on your phone) and, once that works, save the password in
        the keychain for that login. The connection made stays open for PERSIST. Raises (saving nothing) if the login fails."""
        if not isinstance(password, str) or not password: raise ValueError("Enter a nonempty password.")
        if any(character in password for character in ("\n", "\r", "\x00")): raise ValueError("Passwords must contain no newline or NUL characters.")
        store = cls.store()
        if store is None: raise RuntimeError("Secure password storage (the keychain) is unavailable here, so the password cannot be saved.")
        pending = login + "#pending"
        store.set_password(cls.SERVICE, pending, password)
        try:
            # the connection open now was made with the password saved before (if any): log in afresh with this one
            cls.stop(login, port=port)
            cls.start(login, port=port, account=pending, duo=duo)
            store.set_password(cls.SERVICE, login, password)
        finally:
            password = None
            try:
                store.delete_password(cls.SERVICE, pending)
            except Exception:
                pass
        cls._known[login] = (True, time.monotonic())
        pglMessages.print(f"Logged in to {login}: its password is saved in the keychain.", emphasize=2)

    # =====================================================================
    @classmethod
    def connection(cls, login, *, port=None, required=False, duo=False, interactive=True, where="the database settings"):
        """The control socket of login's shared connection, made (with the saved password, and Duo if duo) if it is not open and
        interactive; None if the login does not use a password (none is saved, and required is False). Raises if a connection is
        needed and cannot be made (or, not interactive, is not open). where: where to store the password, for the message."""
        # shared connections need Unix control sockets (macOS, Linux)
        if os.name != "posix":
            if required: raise RuntimeError(f"Logging in to {login} with a password needs macOS or Linux here.")
            return None
        controlPath = cls.controlPath(login, port=port)
        if cls.isOpen(login, controlPath): return controlPath
        if not required and not cls.hasPassword(login): return None
        if not interactive: raise RuntimeError(f"There is no SSH connection to {login} open, and making one needs its password" + (" and Duo." if duo else "."))
        cls.start(login, port=port, duo=duo, where=where)
        return controlPath

    # =====================================================================
    @staticmethod
    def controlPath(login, *, port=None):
        """Where the control socket of login's shared connection is: short (Unix socket paths are limited), private to this user, the same for every program here."""
        import hashlib
        directory = Path("/tmp" if Path("/tmp").is_dir() else tempfile.gettempdir()) / f"pgl-ssh-{os.getuid()}"
        directory.mkdir(mode=0o700, exist_ok=True)
        if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
            raise RuntimeError(f"{directory} must belong to this user only (mode 700). Remove it, and it is made again.")
        key = login if port in (None, 22) else f"{login}:{port}"
        return str(directory / hashlib.sha256(key.encode("utf-8")).hexdigest()[:16])

    # =====================================================================
    @staticmethod
    def isOpen(login, controlPath):
        """Whether login's shared connection is open (ssh -O check)."""
        if not os.path.exists(controlPath): return False
        ssh = shutil.which("ssh")
        if ssh is None: return False
        try:
            return subprocess.run([ssh, "-S", controlPath, "-O", "check", login.rpartition("@")[2]], stdin=subprocess.DEVNULL, capture_output=True, timeout=15, check=False).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    # =====================================================================
    @classmethod
    def stop(cls, login, *, port=None):
        """Close login's shared connection, if it is open."""
        controlPath, ssh = cls.controlPath(login, port=port), shutil.which("ssh")
        if ssh is None or not os.path.exists(controlPath): return
        try:
            subprocess.run([ssh, "-S", controlPath, "-O", "exit", login.rpartition("@")[2]], stdin=subprocess.DEVNULL, capture_output=True, timeout=15, check=False)
        except (OSError, subprocess.SubprocessError):
            pass

    # =====================================================================
    @classmethod
    def start(cls, login, *, port=None, account=None, duo=False, where="the database settings"):
        """Log in as login with the password saved for it (account: its keychain entry, login's by default), answering Duo with a push
        if duo, making the shared connection the others use (open for PERSIST). One login at a time for each login, here and in other
        programs (so they do not each send a Duo push). Raises if it fails, saying why."""
        import fcntl
        ssh = shutil.which("ssh")
        if ssh is None: raise RuntimeError("OpenSSH (ssh) was not found on this computer.")
        user, _, name = login.rpartition("@")
        controlPath = cls.controlPath(login, port=port)
        if account is None and cls.password(login) is None:
            raise RuntimeError(f"No password is saved for {login}. Store it in {where} (Password, Store in keychain).")
        with cls._lock, open(controlPath + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if account is None and cls.isOpen(login, controlPath): return
            environment = dict(os.environ, SSH_ASKPASS=str(cls.askPassProgram()), SSH_ASKPASS_REQUIRE="force", DISPLAY=os.environ.get("DISPLAY", ":0"),
                               PGL_ASKPASS_SERVICE=cls.SERVICE, PGL_ASKPASS_ACCOUNT=account or login, PGL_ASKPASS_DUO=cls.DUO_ANSWER)
            # -f: into the background once logged in, to stay as the shared connection (ControlPersist); one password prompt, so a wrong
            # password is not tried again (which could lock the account)
            command = [ssh, "-f", "-N", "-M", "-S", controlPath, "-o", f"ControlPersist={cls.PERSIST}", "-o", "NumberOfPasswordPrompts=1",
                       "-o", "StrictHostKeyChecking=accept-new", "-o", f"ConnectTimeout={cls.CONNECT_SECONDS}", "-o", "ServerAliveInterval=60",
                       *(["-p", str(port)] if port not in (None, 22) else []), "-l", user, name]
            pglMessages.print(f"Logging in to {login} with the password saved for it" + (": approve the Duo push on your phone" if duo else "") + " …")
            # Duo: said where it is hard to miss (a window showing this thread's output shows a dialog until the login is over)
            waitForDuo = pglMessages.attention(f"Check Duo on your phone: approve the push to log in to {name}.") if duo else nullcontext()
            with tempfile.TemporaryFile(mode="w+b") as diagnostic, waitForDuo, _pglNetworkActivity.waiting(f"Logging in to {name}" + (" (approve the Duo push)" if duo else ""), name, cls.LOGIN_SECONDS):
                try:
                    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=diagnostic, env=environment, timeout=cls.LOGIN_SECONDS, check=False)
                    code = result.returncode
                except subprocess.TimeoutExpired:
                    code = None
                diagnostic.seek(0)
                detail = diagnostic.read().decode("utf-8", errors="replace").strip()
        # what ssh said, without Duo's menu (its devices) or warnings about known hosts
        detail = "; ".join(line.strip() for line in detail.splitlines() if line.strip() and not re.match(r"\s*(\d\.|Duo|Enter a passcode|Warning: Permanently added)", line))
        if code is None:
            raise RuntimeError(f"Logging in to {login} took longer than {cls.LOGIN_SECONDS:.0f} s" + (" (was the Duo push approved?)" if duo else "") + ". Try again.")
        if code != 0 or not cls.isOpen(login, controlPath):
            refused = "permission denied" in detail.lower()
            error = RuntimeError(f"Logging in to {login} failed: " + (("the password was refused" + (", or Duo was declined" if duo else "")) if refused else (detail or f"ssh exited with status {code}")) + ".")
            # rejected: the server refused the login (not a network or other problem), as a window showing the result says (_pglRunOutputDialog)
            error.rejected = refused
            raise error

    # =====================================================================
    @classmethod
    def askPassProgram(cls):
        """The program ssh asks for the password and Duo with (SSH_ASKPASS): it answers a password prompt with the password saved in the
        keychain (PGL_ASKPASS_SERVICE, PGL_ASKPASS_ACCOUNT), and Duo's prompt with PGL_ASKPASS_DUO (1: a push), and refuses others (a new
        host key, say). Made in ~/.cache/pgl/askpass as needed, run with this Python (which can read what it saved in the keychain)."""
        directory = Path.home() / ".cache" / "pgl" / "askpass"
        program, script = directory / "pglAskPass", directory / "pglAskPass.py"
        source = """# PGL: answers ssh's password and Duo prompts for a login with a password saved in the keychain (pglActionRunnerSSH)
import os, re, sys
prompt = sys.argv[1] if len(sys.argv) > 1 else ""
if re.search(r"passcode|option \\(|duo", prompt, re.IGNORECASE):
    print(os.environ.get("PGL_ASKPASS_DUO", "1"))
    sys.exit(0)
if re.search(r"password", prompt, re.IGNORECASE) and os.environ.get("PGL_ASKPASS_SERVICE"):
    import keyring
    secret = keyring.get_password(os.environ["PGL_ASKPASS_SERVICE"], os.environ.get("PGL_ASKPASS_ACCOUNT", ""))
    if secret:
        print(secret)
        sys.exit(0)
sys.exit(1)
"""
        wrapper = f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -I {shlex.quote(str(script))} \"$@\"\n"
        try:
            current = script.read_text(encoding="utf-8") == source and program.read_text(encoding="utf-8") == wrapper and os.access(program, os.X_OK)
        except OSError:
            current = False
        if not current:
            directory.mkdir(parents=True, exist_ok=True)
            directory.chmod(0o700)
            script.write_text(source, encoding="utf-8")
            program.write_text(wrapper, encoding="utf-8")
            program.chmod(0o700)
        return program


class pglPostgresTransport:
    """Open direct or SSH-tunneled PostgreSQL connections.

    Connections and tunnels are runtime resources, never serialized.

    SSH uses the system OpenSSH executable, existing SSH keys/agent,
    SSH configuration, and known_hosts. Unknown host keys are not
    accepted automatically.
    """

    class SSHTimeout(TimeoutError, RuntimeError):
        """The SSH server did not answer in time (it accepted the connection, or the network dropped it). Also a
        RuntimeError, so handlers of other SSH tunnel failures still catch it."""

    # ++++++++++++++++++++++++++++ _sshFailure ++++++++++++++++++++++++++++++++
    @classmethod
    def _sshFailure(cls, detail, fallback):
        """The exception for an ssh process that exited early: SSHTimeout when OpenSSH reports a timeout."""
        message = f"SSH tunnel failed: {detail or fallback}"
        return cls.SSHTimeout(message) if "timed out" in (detail or "").lower() else RuntimeError(message)

    @classmethod
    @contextmanager
    def connect(cls, postgres, *, user, password, database=None, sslRootCert=None):
        """Open a connection and close its resources when the context exits."""
        database = postgres.databaseName if database is None else database

        options = {
            "host": postgres.connectionHost,
            "port": postgres.connectionPort,
            "dbname": database,
            "user": user,
            "password": password,
            "connect_timeout": postgres.connectTimeoutSeconds,
            "sslmode": postgres.databaseSSLMode,
            "autocommit": True,
            "application_name": f"pgl:{getpass.getuser()}@{socket.gethostname()}:pid={os.getpid()}"[:63],
            # every lock wait is bounded (lockTimeoutSeconds), so nothing queues behind a wait that never ends (waits meant to
            # last longer retry in steps and say so: pglPostgres.lockTables, lockWaitReporter); keepalives, so a lost client's
            # locks are released within about a minute (sessionOptions)
            "options": postgres.sessionOptions,
            **pglPostgres.KEEPALIVE_OPTIONS,
        }

        if sslRootCert:
            options["sslrootcert"] = str(Path(sslRootCert).expanduser().resolve())

        if postgres.connectionTransport == "direct":
            with cls._direct(options) as connection:
                yield connection

        elif postgres.connectionTransport == "ssh":
            with cls._ssh(postgres, options) as connection:
                yield connection

        else:
            raise ValueError(f"Unsupported connection transport: {postgres.connectionTransport}")
            
    @staticmethod
    def _tunnelOptions(options):
        """Connection options inside an SSH tunnel: the tunnel already encrypts, so with the default
        sslmode "prefer" skip asking the server for TLS and GSSAPI encryption (a round trip each).
        Stricter modes (require, verify-ca, verify-full) are kept."""
        options = dict(options)
        if options.get("sslmode") == "prefer":
            options["sslmode"] = "disable"
            options.setdefault("gssencmode", "disable")
        return options

    @staticmethod
    @contextmanager
    def _direct(options):
        host = options.get("host", "")
        with _pglNetworkActivity.waiting(f"Logging in to the database on {host}", host, options.get("connect_timeout")):
            connection = psycopg.connect(**options)

        try:
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _sshDiagnostic(file):
        file.flush()
        file.seek(0)
        return file.read().decode("utf-8", errors="replace").strip()
    
    @staticmethod
    def _sshControlMasterSupported():
        """Windows OpenSSH does not support ControlMaster/ControlPath sockets."""
        return os.name != "nt"

    @staticmethod
    def _localPortAcceptsConnections(port, timeout=0.5):
        """Report whether the forwarded local tunnel port is accepting connections."""
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=timeout):
                return True
        except OSError:
            return False

    # ================================================================
    # Shared SSH connections (OpenSSH control masters)
    # ================================================================
    # One OpenSSH connection per server and SSH user, kept open for the life of
    # the process. Each database connection adds a port forward to it, which
    # needs no new SSH handshake (several network round trips: seconds on a
    # distant server). Masters are per process: a forked child starts its own.
    _masters = {}
    _mastersLock = threading.Lock()
    # a master that answered its control socket this recently is trusted without asking again (a subprocess each time)
    MASTER_CHECK_SECONDS = 30
    _mastersCleanupRegistered = False

    # ++++++++++++++++++++++++++++ _sshArguments ++++++++++++++++++++++++++++++
    @staticmethod
    def _sshArguments(ssh, postgres):
        """OpenSSH options shared by the master and tunnel-only connections."""
        return [
            ssh, "-N", "-T",
            "-p", str(postgres.sshPort),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
            "-o", "ExitOnForwardFailure=yes",
            "-o", f"ConnectTimeout={postgres.connectTimeoutSeconds}",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
        ] + (["-l", postgres.sshUser] if postgres.sshUser else [])

    # +++++++++++++++++++++++++++++ _masterAlive ++++++++++++++++++++++++++++++
    @staticmethod
    def _masterAlive(ssh, master):
        """Whether a master is running and answering on its control socket (local, no network)."""
        if master.get("shared"): return _pglSSHLogin.isOpen(master["shared"], master["controlPath"])
        if master["process"].poll() is not None or not Path(master["controlPath"]).exists(): return False
        try:
            check = subprocess.run([ssh, "-S", master["controlPath"], "-O", "check", master["host"]], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2, check=False)
        except subprocess.TimeoutExpired:
            return False
        return check.returncode == 0

    # +++++++++++++++++++++++++++++ _stopMaster +++++++++++++++++++++++++++++++
    @staticmethod
    def _stopMaster(master):
        """End a master's SSH connection and remove its control directory (a password login's shared connection is left open, for the other programs using it)."""
        if master.get("shared"): return
        process = master["process"]
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        master["diagnostic"].close()
        shutil.rmtree(master["directory"], ignore_errors=True)

    # ++++++++++++++++++++++++++++ _stopMasters +++++++++++++++++++++++++++++++
    @classmethod
    def _stopMasters(cls):
        """At exit: end this process's masters (never a parent process's)."""
        with cls._mastersLock:
            for key, master in list(cls._masters.items()):
                if key[0] == os.getpid(): cls._stopMaster(master)
                cls._masters.pop(key, None)

    # +++++++++++++++++++++++++++++ _sshMaster ++++++++++++++++++++++++++++++++
    @classmethod
    def _sshMaster(cls, ssh, postgres):
        """A running master for postgres's SSH server, started (and authenticated) if needed. With a password saved in the keychain for
        its login (user@host, see _pglSSHLogin), the master is that login's shared connection, made with the password if it is not open."""
        key = (os.getpid(), postgres.sshHost, postgres.sshPort, postgres.sshUser or "")
        with cls._mastersLock:
            master = cls._masters.get(key)
            if master is not None and (master.get("shared") or master["process"].poll() is None) and time.monotonic() - master.get("checked", 0) < cls.MASTER_CHECK_SECONDS: return master
            if master is not None and cls._masterAlive(ssh, master):
                master["checked"] = time.monotonic()
                return master
            if master is not None: cls._stopMaster(master)
            cls._masters.pop(key, None)

            # a login with a password saved for it: its shared connection (logging in with the password if it is not open)
            login = _pglSSHLogin.login(postgres.sshHost, postgres.sshUser or None)
            if _pglSSHLogin.hasPassword(login):
                controlPath = _pglSSHLogin.connection(login, port=postgres.sshPort)
                if controlPath is not None:
                    master = {"shared": login, "controlPath": controlPath, "host": postgres.sshHost, "checked": time.monotonic()}
                    cls._masters[key] = master
                    return master

            # A short private directory avoids Unix control-socket path limits.
            temporaryRoot = "/tmp" if os.name == "posix" and Path("/tmp").is_dir() else None
            directory = tempfile.mkdtemp(prefix="pgl-ssh-", dir=temporaryRoot)
            controlPath = str(Path(directory) / "control")
            arguments = cls._sshArguments(ssh, postgres)
            # (no ForkAfterAuthentication=no: without -f ssh stays in the foreground anyway, and OpenSSH before 8.7, e.g. Sherlock's 7.4,
            # rejects the option, so the tunnel failed there)
            arguments[3:3] = ["-M", "-S", controlPath, "-o", "ControlPersist=no"]
            arguments.append(postgres.sshHost)
            diagnostic = tempfile.TemporaryFile(mode="w+b")
            process = subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=diagnostic)
            master = {"process": process, "controlPath": controlPath, "directory": directory, "diagnostic": diagnostic, "host": postgres.sshHost}

            try:
                deadline = time.monotonic() + postgres.connectTimeoutSeconds
                with _pglNetworkActivity.waiting(f"Opening an SSH connection to {postgres.sshHost}", postgres.sshHost, postgres.connectTimeoutSeconds):
                    while not cls._masterAlive(ssh, master):
                        if process.poll() is not None:
                            detail = cls._sshDiagnostic(diagnostic)
                            raise cls._sshFailure(detail, "SSH exited before the tunnel was ready.")
                        if time.monotonic() >= deadline:
                            raise cls.SSHTimeout(f"Timed out after {postgres.connectTimeoutSeconds} s waiting for the SSH connection to {postgres.sshHost}.")
                        time.sleep(0.05)
            except BaseException:
                cls._stopMaster(master)
                raise

            master["checked"] = time.monotonic()
            cls._masters[key] = master
            if not cls._mastersCleanupRegistered:
                atexit.register(cls._stopMasters)
                cls._mastersCleanupRegistered = True
            return master

    # +++++++++++++++++++++++++++++ _reservePort ++++++++++++++++++++++++++++++
    @staticmethod
    def _reservePort():
        """A free local port. OpenSSH takes ownership after release; ExitOnForwardFailure makes a binding race fail explicitly."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
            reservation.bind(("127.0.0.1", 0))
            return reservation.getsockname()[1]

    # +++++++++++++++++++++++++++ _masterForward ++++++++++++++++++++++++++++++
    @classmethod
    @contextmanager
    def _masterForward(cls, ssh, postgres, remoteHost, remotePort):
        """A local port forwarded to remoteHost:remotePort (as the SSH server sees it) on postgres's shared SSH connection
        (_sshMaster); the forward is removed on exit."""
        master = cls._sshMaster(ssh, postgres)
        forwardFailure = ""
        for attempt in range(3):
            localPort = cls._reservePort()
            forwarding = f"127.0.0.1:{localPort}:{remoteHost}:{remotePort}"
            result = subprocess.run([ssh, "-S", master["controlPath"], "-O", "forward", "-L", forwarding, postgres.sshHost], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=postgres.connectTimeoutSeconds, check=False)
            if result.returncode == 0: break
            forwardFailure = result.stderr.decode("utf-8", errors="replace").strip()
        else:
            raise RuntimeError(f"SSH tunnel failed: {forwardFailure or 'could not forward a local port.'}")

        try:
            yield localPort
        finally:
            # remove the port forward without making the caller wait for it
            def cancel():
                try:
                    subprocess.run([ssh, "-S", master["controlPath"], "-O", "cancel", "-L", forwarding, postgres.sshHost], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False)
                except (OSError, subprocess.SubprocessError):
                    pass
            threading.Thread(target=cancel, name="pglSSHForwardCancel", daemon=True).start()

    # +++++++++++++++++++++++++++ _forwardedPort ++++++++++++++++++++++++++++++
    @classmethod
    @contextmanager
    def _forwardedPort(cls, postgres, remotePort, remoteHost="127.0.0.1"):
        """A local port reaching remoteHost:remotePort on postgres's SSH server (e.g. a service listening on its loopback address,
        as pglStanfordLoginService does), through its SSH connection; closed on exit."""
        ssh = shutil.which("ssh")
        if ssh is None: raise RuntimeError("OpenSSH was not found.")
        if cls._sshControlMasterSupported():
            with cls._masterForward(ssh, postgres, remoteHost, remotePort) as localPort:
                yield localPort
            return
        # Windows: a tunnel of its own
        localPort = cls._reservePort()
        arguments = cls._sshArguments(ssh, postgres)
        arguments[3:3] = ["-L", f"127.0.0.1:{localPort}:{remoteHost}:{remotePort}", "-o", "ControlMaster=no", "-o", "ControlPath=none"]
        arguments.append(postgres.sshHost)
        with tempfile.TemporaryFile(mode="w+b") as diagnostic:
            process = subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=diagnostic, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                deadline = time.monotonic() + postgres.connectTimeoutSeconds
                while not cls._localPortAcceptsConnections(localPort):
                    if process.poll() is not None: raise cls._sshFailure(cls._sshDiagnostic(diagnostic), "SSH exited before the tunnel was ready.")
                    if time.monotonic() >= deadline: raise cls.SSHTimeout(f"Timed out after {postgres.connectTimeoutSeconds} s waiting for the SSH connection to {postgres.sshHost}.")
                    time.sleep(0.1)
                yield localPort
            finally:
                if process.poll() is None:
                    process.terminate()
                    try: process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

    # ++++++++++++++++++++++++++++++++ _ssh +++++++++++++++++++++++++++++++++++
    @classmethod
    @contextmanager
    def _ssh(cls, postgres, options):
        """Open an SSH-tunneled database connection; the tunnel closes with it.

        On macOS/Linux the tunnel is a port forward on this process's shared
        OpenSSH master for the server (see _sshMaster), so only the first
        connection pays the SSH handshake. Windows OpenSSH lacks control-master
        support, so there each connection runs its own tunnel, ready once the
        forwarded local port accepts connections (OpenSSH binds it only after
        authentication and forward setup).
        """
        ssh = shutil.which("ssh")

        if ssh is None:
            raise RuntimeError("OpenSSH was not found.")

        host = postgres.connectionHost
        forwardHost = f"[{host}]" if ":" in host and not host.startswith("[") else host

        def connectThrough(localPort):
            tunnelOptions = cls._tunnelOptions(options)
            # Preserve the logical database hostname for TLS hostname
            # verification, while connecting to the local tunnel.
            tunnelOptions["hostaddr"] = "127.0.0.1"
            tunnelOptions["port"] = localPort
            with _pglNetworkActivity.waiting(f"Logging in to the database on {postgres.sshHost}", postgres.sshHost, postgres.connectTimeoutSeconds):
                return psycopg.connect(**tunnelOptions)

        if cls._sshControlMasterSupported():
            with cls._masterForward(ssh, postgres, forwardHost, postgres.connectionPort) as localPort:
                connection = connectThrough(localPort)
                try:
                    yield connection
                finally:
                    connection.close()
            return

        # Windows: a tunnel of its own for this connection.
        localPort = cls._reservePort()
        forwarding = f"127.0.0.1:{localPort}:{forwardHost}:{postgres.connectionPort}"
        arguments = cls._sshArguments(ssh, postgres)
        arguments[3:3] = ["-L", forwarding, "-o", "ControlMaster=no", "-o", "ControlPath=none"]
        arguments.append(postgres.sshHost)

        with tempfile.TemporaryFile(mode="w+b") as diagnostic:
            popenOptions = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            process = subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=diagnostic, **popenOptions)

            try:
                deadline = time.monotonic() + postgres.connectTimeoutSeconds

                while not cls._localPortAcceptsConnections(localPort):
                    if process.poll() is not None:
                        detail = cls._sshDiagnostic(diagnostic)
                        raise cls._sshFailure(detail, "SSH exited before the tunnel was ready.")
                    if time.monotonic() >= deadline:
                        raise cls.SSHTimeout(f"Timed out after {postgres.connectTimeoutSeconds} s waiting for the SSH connection to {postgres.sshHost}.")
                    time.sleep(0.1)

                if process.poll() is not None:
                    detail = cls._sshDiagnostic(diagnostic)
                    raise RuntimeError(f"SSH exited while establishing the tunnel: {detail}")

                connection = connectThrough(localPort)
                try:
                    yield connection
                finally:
                    connection.close()

            finally:
                if process.poll() is None:
                    process.terminate()

                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


################################################################
# PostgreSQL configuration and management
################################################################

class pglPostgres(pglTraitSettings):
    """Saved configuration, client connections, and local server management.

    Configuration can be discovered through fsspec.
    SQL connections use psycopg over direct TCP/TLS or an SSH tunnel.
    Scientific payload access belongs to pglStorage.

    Loading does not install software, start a server, or connect.
    Passwords, connections, filesystem objects, and tunnels are not saved.

    Local server management currently supports macOS/Homebrew only.
    """

    # Local server administration.
    postgresVersion = Unicode("17", postgresConfiguration=True, help="PostgreSQL major version used by the locally managed server.")
    postgresHost = Unicode("127.0.0.1", postgresConfiguration=True, help="Address for local server management; must be 127.0.0.1.")
    postgresPort = Int(5432, min=1, max=65535, postgresConfiguration=True, help="Port used by the locally managed PostgreSQL server.")

    databaseName = Unicode("pgl", postgresConfiguration=True, help="Database containing the session data store.")
    databaseSchema = Unicode("pgl", postgresConfiguration=True, help="Schema containing the session data store tables.")
    databaseUser = Unicode("pgl_app", postgresConfiguration=True, help="Default application role used for ordinary reads and writes.")
    adminUser = Unicode("pgl_admin", postgresConfiguration=True, help="Administrator role used for local setup and schema migrations.")

    installDirectory = Unicode("~/data/pgl", postgresConfiguration=True, help="Local server directory containing configuration, log, and database files. Supports ~.")
    storageLocations = List(Unicode(), default_value=[], postgresConfiguration=True, help="Ordered payload storage paths or URLs. Plain paths refer to the installation machine. Setup defaults to installDirectory/storage.")
    installPostgresIfMissing = Bool(True, postgresConfiguration=True, help="Allow Homebrew installation when the configured PostgreSQL version is missing.")

    # Client connection transport.
    connectionTransport = Unicode("direct", postgresConfiguration=True, help="Client database transport: direct or ssh.")
    databaseHost = Unicode("", postgresConfiguration=True, help="Database hostname reached directly or from the SSH server. Empty uses postgresHost.")
    databasePort = Int(default_value=None, allow_none=True, min=1, max=65535, postgresConfiguration=True, help="Database port reached directly or from the SSH server. None uses postgresPort.")

    sshHost = Unicode("", postgresConfiguration=True, help="SSH server hostname, IP address, or alias from the client's SSH configuration.")
    sshPort = Int(22, min=1, max=65535, postgresConfiguration=True, help="SSH server port.")
    sshUser = Unicode("", postgresConfiguration=True, help="SSH username. Empty uses the client's SSH configuration or current username.")

    databaseSSLMode = Unicode("prefer", postgresConfiguration=True, help="PostgreSQL TLS mode: disable, allow, prefer, require, verify-ca, or verify-full.")

    CONFIGURATION_VERSION = 3
    CONFIGURATION_FILENAME = "configuration.json"

    # remote configuration documents read in this process: {key: (monotonic time, result)};
    # reused for this long, and cleared when this process saves a configuration
    CONFIGURATION_CACHE_SECONDS = 300
    _configurationCache = {}
    STARTUP_TIMEOUT_SECONDS = 60
    CONNECT_TIMEOUT_SECONDS = 10
    # how long the SSH port may take to accept a TCP connection before the host is called unreachable:
    # a reachable host answers within a few round trips, so an unreachable one need not hold things up for long
    REACHABILITY_TIMEOUT_SECONDS = 4

    # ------------------------------------------------------------
    # Derived values: not serialized separately
    # ------------------------------------------------------------

    @property
    def rootDirectory(self):
        return Path(self.installDirectory).expanduser().resolve()

    @property
    def dataDirectory(self):
        return self.rootDirectory / "data"

    @property
    def logFile(self):
        return self.rootDirectory / "postgres.log"

    @property
    def configurationFile(self):
        return self.rootDirectory / self.CONFIGURATION_FILENAME

    @property
    def formula(self):
        return f"postgresql@{self.postgresVersion}"

    @property
    def startupTimeoutSeconds(self):
        return self.STARTUP_TIMEOUT_SECONDS

    @property
    def connectionHost(self):
        return self.databaseHost or self.postgresHost

    @property
    def _networkHost(self):
        """The machine database traffic crosses the network to: the SSH server for an SSH tunnel, else the database host (labels round-trip reports)."""
        return self.sshHost if self.connectionTransport == "ssh" else self.connectionHost

    @property
    def connectionPort(self):
        return self.postgresPort if self.databasePort is None else self.databasePort

    @property
    def brew(self):
        return self._findBrew()

    @property
    def binaryDirectory(self):
        result = self._runCommand([self.brew, "--prefix"], capture=True)
        return Path(result.stdout.strip()) / "opt" / self.formula / "bin"

    @property
    def initdb(self):
        return self.binaryDirectory / "initdb"

    @property
    def pgCtl(self):
        return self.binaryDirectory / "pg_ctl"

    @property
    def connectTimeoutSeconds(self):
        return getattr(self, "_connectTimeoutSeconds", self.CONNECT_TIMEOUT_SECONDS)

    @property
    def lockTimeoutSeconds(self):
        return getattr(self, "_lockTimeoutSeconds", 30.0)

    @property
    def sessionOptions(self):
        """Server settings for each connection (libpq options): every lock wait bounded to lockTimeoutSeconds, and TCP
        keepalives, so a server notices within about a minute that a client lost power or network, rolling back its
        transaction and releasing its locks (by default it waits about two hours)."""
        return f"-c lock_timeout={int(self.lockTimeoutSeconds * 1000)} -c tcp_keepalives_idle=30 -c tcp_keepalives_interval=10 -c tcp_keepalives_count=3"

    # libpq keepalives: a client notices a lost server within about a minute too
    KEEPALIVE_OPTIONS = {"keepalives": 1, "keepalives_idle": 30, "keepalives_interval": 10, "keepalives_count": 3}

    @property
    def ioTimeoutSeconds(self):
        return getattr(self, "_ioTimeoutSeconds", 60)

    # ------------------------------------------------------------
    # Configuration serialization
    # ------------------------------------------------------------

    @classmethod
    def _configurationNames(cls):
        return sorted(name for name, trait in cls.class_traits().items() if trait.metadata.get("postgresConfiguration", False))

    def _configurationValues(self):
        return {name: getattr(self, name) for name in self._configurationNames()}

    def toJSONdict(self, type="all"):
        """Only explicitly marked configuration traits are serialized."""
        return {"configurationVersion": self.CONFIGURATION_VERSION, **self._configurationValues()}

    @classmethod
    def fromJSONdict(cls, data, type="all", filename=None):
        """Restore settings and upgrade older configurations in memory."""
        values = dict(data)
        version = values.pop("configurationVersion", None)

        transportFields = {
            "connectionTransport",
            "databaseHost",
            "databasePort",
            "sshHost",
            "sshPort",
            "sshUser",
            "databaseSSLMode",
        }

        expected = set(cls._configurationNames())

        if version == 1:
            legacyFields = expected - transportFields - {"storageLocations"}

            if set(values) != legacyFields:
                raise ValueError("Invalid version-1 Postgres configuration fields.")

            values.update({
                "connectionTransport": "direct",
                "databaseHost": "",
                "databasePort": None,
                "sshHost": "",
                "sshPort": 22,
                "sshUser": "",
                "databaseSSLMode": "prefer",
            })

            version = 2

        if version == 2:
            if set(values) != expected - {"storageLocations"}:
                raise ValueError("Invalid version-2 Postgres configuration fields.")

            # Do not expand ~ or resolve paths here: the configuration may
            # describe a remote installation.
            values["storageLocations"] = [posixpath.join(values["installDirectory"], "storage")]
            version = 3

        if version != cls.CONFIGURATION_VERSION:
            raise ValueError(f"Unsupported Postgres configuration version: {version!r}")

        supplied = set(values)

        if supplied != expected:
            raise ValueError(f"Invalid configuration fields; missing={sorted(expected - supplied)}, unknown={sorted(supplied - expected)}")

        obj = cls(**values)
        obj._validateValues()
        return obj

    @staticmethod
    def _resolveConfigurationFile(filename, filesystem=None, storageOptions=None):
        """Resolve a configuration file using fsspec's native path handling."""
        location = str(filename)

        if filesystem is not None and storageOptions:
            raise ValueError("Supply either filesystem or storageOptions, not both.")

        if filesystem is None:
            if "://" not in location:
                location = str(Path(location).expanduser().resolve())

            filesystem, path = url_to_fs(location, **(storageOptions or {}))

        else:
            if not isinstance(filesystem, AbstractFileSystem):
                raise TypeError("filesystem must be an fsspec AbstractFileSystem.")

            path = filesystem._strip_protocol(location)

        protocols = filesystem.protocol
        protocols = (protocols,) if isinstance(protocols, str) else protocols
        isLocal = any(protocol in {"file", "local"} for protocol in protocols)

        if isLocal:
            path = str(Path(path).expanduser().resolve())

        return filesystem, path, isLocal

    # ========================================================================
    class HostUnreachable(ConnectionError):
        """The SSH host of a databasePath can't be reached (network, VPN, or host down)."""

    # ========================================================================
    @classmethod
    def _requireReachableHost(cls, location):
        """Raise HostUnreachable unless the SSH port of the host in an ssh:// URL accepts a connection.

        The host and port come from `ssh -G`, so ~/.ssh/config aliases work. Only
        opens and closes a TCP connection (an ICMP ping is often blocked).
        """
        parts = urlsplit(location)
        host, port = parts.hostname, parts.port
        if not host: return
        try:
            # resolve ~/.ssh/config (HostName, Port) without connecting
            resolved = subprocess.run(["ssh", "-G", *(["-p", str(port)] if port else []), host], capture_output=True, text=True, timeout=5)
            fields = dict(line.split(" ", 1) for line in resolved.stdout.splitlines() if " " in line)
            host, port = fields.get("hostname", host), int(fields.get("port", port or 22))
        except (OSError, ValueError, subprocess.SubprocessError):
            port = port or 22
        try:
            socket.create_connection((host, port), timeout=cls.REACHABILITY_TIMEOUT_SECONDS).close()
        except OSError as error:
            raise cls.HostUnreachable(f"Host {host} is not reachable.") from error

    @classmethod
    def _readThroughSSHMaster(cls, location, storageOptions):
        """The JSON document at an ssh:// location, read with `cat` over the shared OpenSSH connection
        (pglPostgresTransport._sshMaster); None if that is unavailable or fails for a reason other than
        the file itself, so the caller can try SFTP. A missing or unreadable file raises
        FileNotFoundError or PermissionError, as an SFTP read would, and a server that accepts the
        connection but never answers raises TimeoutError."""

        if not pglPostgresTransport._sshControlMasterSupported(): return None
        ssh = shutil.which("ssh")
        url = urlsplit(location)
        if ssh is None or not url.hostname or not url.path: return None
        # the same server identity (host, port, user) as the tunnel's, so the tunnel finds this connection
        user = unquote(url.username) if url.username is not None else storageOptions.get("username", "")
        server = types.SimpleNamespace(sshHost=url.hostname, sshPort=url.port if url.port is not None else storageOptions.get("port", 22),
                                       sshUser=user or "", connectTimeoutSeconds=cls.CONNECT_TIMEOUT_SECONDS)
        try:
            master = pglPostgresTransport._sshMaster(ssh, server)
        except pglPostgresTransport.SSHTimeout:
            # the server did not answer: SFTP to the same server would only wait as long again
            raise
        except (OSError, RuntimeError, subprocess.SubprocessError):
            return None
        try:
            path = unquote(url.path)
            with _pglNetworkActivity.waiting(f"Reading the database configuration from {server.sshHost}", server.sshHost, cls.CONNECT_TIMEOUT_SECONDS):
                result = subprocess.run([ssh, "-S", master["controlPath"], server.sshHost, "cat -- " + shlex.quote(path)],
                                        stdin=subprocess.DEVNULL, capture_output=True, timeout=cls.CONNECT_TIMEOUT_SECONDS, check=False)
        except (OSError, RuntimeError, TimeoutError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace")
            if "No such file or directory" in detail: raise FileNotFoundError(path)
            if "Permission denied" in detail and "publickey" not in detail: raise PermissionError(path)
            return None
        return json.loads(result.stdout.decode("utf-8"))

    @classmethod
    def _readConfigurationDocument(cls, location, *, filesystem=None, storageOptions=None):
        """Read configuration with explicit filesystem ownership.

        Internally created SFTP filesystems:
            Bypass the instance cache.
            Close their SFTP/SSH resources after reading.
            Retry once if the SSH banner exchange fails or the connection drops during the read.

        Caller-supplied filesystems:
            Are not replaced, closed, or retried.

        Returns filesystem metadata plus the parsed document. An internally
        created SFTP filesystem is already closed when this method returns;
        its configuration attributes remain available for transport inference.
        """
        import errno

        def connectionDropped(error):
            """Recognize transport failures, not authentication or file errors."""
            from paramiko import SSHException
            from paramiko.ssh_exception import AuthenticationException, BadHostKeyException

            if isinstance(error, (AuthenticationException, BadHostKeyException)):
                return False

            if isinstance(error, (EOFError, ConnectionError, TimeoutError)):
                return True

            if isinstance(error, OSError):
                return error.errno in {
                    errno.ECONNRESET,
                    errno.ECONNABORTED,
                    errno.EPIPE,
                    errno.ENOTCONN,
                    errno.ETIMEDOUT,
                }

            if isinstance(error, SSHException):
                message = str(error).lower()
                return (
                    message.startswith("server connection dropped")
                    or message in {"socket is closed", "socket is closed.", "no existing session"}
                )

            return False

        def closeOwnedSFTP(ownedFilesystem):
            """Close the resources used by fsspec's SFTP implementation."""
            for name in ("ftp", "client"):
                resource = getattr(ownedFilesystem, name, None)

                if resource is not None:
                    try:
                        resource.close()
                    except Exception as error:
                        # Do not replace a read error with a cleanup error.
                        pglMessages.warning(
                            f"Could not completely close configuration SFTP "
                            f"resource {name!r} ({type(error).__name__}).",
                            level=0,
                        )

        # Preserve caller ownership and the existing argument validation.
        if filesystem is not None:
            resolvedFilesystem, path, isLocal = cls._resolveConfigurationFile(
                location,
                filesystem=filesystem,
                storageOptions=storageOptions,
            )

            with resolvedFilesystem.open(path, "rt", encoding="utf-8") as file:
                data = json.load(file)

            return resolvedFilesystem, path, isLocal, data

        # A remote configuration read recently in this process is reused: reading it
        # costs a fresh SSH connection (seconds on a distant server) every time.
        remote = urlsplit(location).scheme in ("ssh", "sftp")
        cacheKey = (os.getpid(), str(location), json.dumps(storageOptions or {}, sort_keys=True, default=str))
        if remote:
            cached = cls._configurationCache.get(cacheKey)
            if cached is not None and time.monotonic() - cached[0] < cls.CONFIGURATION_CACHE_SECONDS:
                readFilesystem, path, isLocal, data = cached[1]
                return readFilesystem, path, isLocal, copy.deepcopy(data)

        # Never reuse a cached connection for this short configuration read.
        options = dict(storageOptions or {})
        options["skip_instance_cache"] = True

        # Over SSH, fail fast with a clear message when the host can't be
        # reached, and bound the connection setup (it otherwise waits forever)
        if urlsplit(location).scheme in ("ssh", "sftp"):
            cls._requireReachableHost(location)
            options.setdefault("timeout", cls.CONNECT_TIMEOUT_SECONDS)
            # Read it through this process's shared OpenSSH connection to the server, which the
            # database tunnel then reuses, rather than a separate SFTP connection: a whole SSH
            # handshake (seconds on a distant server) fewer. Falls back to SFTP if that fails.
            data = cls._readThroughSSHMaster(location, storageOptions or {})
            if data is not None:
                readFilesystem = types.SimpleNamespace(protocol=("sftp", "ssh"), storage_options=dict(storageOptions or {}))
                path = unquote(urlsplit(location).path)
                cls._configurationCache[cacheKey] = (time.monotonic(), (readFilesystem, path, False, copy.deepcopy(data)))
                return readFilesystem, path, False, data

        for attempt in range(2):
            ownedFilesystem = None
            ownedSFTP = False

            try:
                # fsspec makes the SFTP connection here
                waiting = _pglNetworkActivity.waiting(f"Reading the database configuration from {urlsplit(location).hostname} over SFTP", urlsplit(location).hostname, cls.CONNECT_TIMEOUT_SECONDS) if remote else nullcontext()
                with waiting:
                    ownedFilesystem, path, isLocal = cls._resolveConfigurationFile(
                        location,
                        storageOptions=_pglSSHLogin.withPassword(location, options),
                    )

                protocols = ownedFilesystem.protocol
                protocols = (protocols,) if isinstance(protocols, str) else protocols
                isSFTP = any(protocol in {"ssh", "sftp"} for protocol in protocols)

                if isSFTP:
                    from fsspec.implementations.sftp import SFTPFileSystem

                    # Only assume resource ownership details for the known
                    # fsspec implementation and its subclasses.
                    ownedSFTP = isinstance(ownedFilesystem, SFTPFileSystem)

                with ownedFilesystem.open(path, "rt", encoding="utf-8") as file:
                    data = json.load(file)

                if remote: cls._configurationCache[cacheKey] = (time.monotonic(), (ownedFilesystem, path, isLocal, copy.deepcopy(data)))
                return ownedFilesystem, path, isLocal, data

            except Exception as error:
                from paramiko import SSHException
                from paramiko.ssh_exception import AuthenticationException, BadHostKeyException

                # A banner failure can occur before fsspec returns the owned filesystem.
                bannerFailed = (
                    isinstance(error, SSHException)
                    and not isinstance(error, (AuthenticationException, BadHostKeyException))
                    and str(error).lower().startswith("error reading ssh protocol banner")
                )
                if not bannerFailed and (not ownedSFTP or not connectionDropped(error)):
                    raise

                if attempt == 1:
                    if bannerFailed: raise
                    raise RuntimeError(
                        "Could not read PostgreSQL configuration: the SFTP "
                        "connection failed again after reconnecting. "
                        "Check SSH access and retry."
                    ) from error

                pglMessages.warning(
                    "SSH greeting failed while opening the configuration; reconnecting once."
                    if bannerFailed else "Configuration SFTP connection was lost; reconnecting once...",
                    level=0,
                )

            finally:
                if ownedSFTP:
                    closeOwnedSFTP(ownedFilesystem)

    @classmethod
    def load(cls, filename=None, *, filesystem=None, storageOptions=None):
        """Load configuration and resolve caller-side SSH transport.

        A direct-loopback configuration discovered through SSH/SFTP describes
        a database on the discovery machine. Adapt the returned object to use
        an SSH tunnel to that machine without rewriting the saved file.

        Explicit SSH endpoints and direct non-loopback endpoints are preserved.
        Other remote protocols do not authorize automatic SSH inference.

        Does not open a SQL connection or administer the server.
        """
        import ipaddress
        from urllib.parse import unquote

        if filename is None:
            directory = cls.class_traits()["installDirectory"].default_value
            filename = posixpath.join(directory, cls.CONFIGURATION_FILENAME)

        location = str(filename)
        filesystem, path, isLocal, data = cls._readConfigurationDocument(location, filesystem=filesystem, storageOptions=storageOptions)
        
        if not isinstance(data, dict):
            raise ValueError("Postgres configuration must be a JSON object.")

        if data.pop("__class__", None) != cls.__name__:
            raise ValueError("The file is not a pglPostgres configuration.")

        # Upgrade and validate the saved document before adapting access.
        obj = cls.fromJSONdict(data)
        obj._configurationLoadedRemotely = not isLocal

        protocols = filesystem.protocol
        protocols = (protocols,) if isinstance(protocols, str) else protocols
        discoveredThroughSSH = not isLocal and any(protocol in {"ssh", "sftp"} for protocol in protocols)

        host = obj.connectionHost
        candidate = host[1:-1] if host.startswith("[") and host.endswith("]") else host

        try:
            loopback = ipaddress.ip_address(candidate).is_loopback
        except ValueError:
            loopback = candidate.lower() == "localhost"

        inferTransport = discoveredThroughSSH and obj.connectionTransport == "direct" and loopback
        inferEndpoint = discoveredThroughSSH and obj.connectionTransport == "ssh" and not obj.sshHost

        if inferTransport or inferEndpoint:
            url = urlsplit(location)
            sourceOptions = dict(getattr(filesystem, "storage_options", {}) or {})
            sourceOptions.update(storageOptions or {})

            if url.scheme in {"ssh", "sftp"} and url.hostname:
                # Preserve the caller's alias instead of replacing it with
                # a resolved hostname; OpenSSH applies the caller's policy.
                sshHost = url.hostname
                sshUser = unquote(url.username) if url.username is not None else sourceOptions.get("username", "")
                sshPort = url.port if url.port is not None else sourceOptions.get("port", 22)
            else:
                # Support an explicitly supplied SSH/SFTP filesystem with
                # a protocol-free configuration path.
                sshHost = getattr(filesystem, "host", "") or sourceOptions.get("host", "")
                sshUser = sourceOptions.get("username", "")
                sshPort = sourceOptions.get("port", getattr(filesystem, "port", 22))

            if not sshHost:
                raise ValueError("Cannot infer the SSH configuration source hostname.")

            if inferTransport:
                # The discovery endpoint, not unused server-side SSH fields,
                # determines access to this installation.
                obj.connectionTransport = "ssh"
                obj.sshHost = sshHost
                obj.sshUser = sshUser or ""
                obj.sshPort = sshPort
            else:
                # Preserve explicitly configured user/port values when
                # completing an existing SSH configuration.
                obj.sshHost = sshHost

                if not obj.sshUser:
                    obj.sshUser = sshUser or ""

                if obj.sshPort == 22:
                    obj.sshPort = sshPort

            obj._validateValues()

        return obj

    @classmethod
    def fromSettings(cls, settings=None, settingsName=None, *, filesystem=None, storageOptions=None):
        """Discover configuration from databasePath in database settings.

        Missing or inaccessible configuration produces a warning and returns None.
        Invalid configuration and authentication failures remain errors.
        """
        from .pglDatabase import pglDatabase

        resolvedSettings = pglDatabase.getSettings(settings=settings, settingsName=settingsName)

        if resolvedSettings is None:
            pglMessages.warning("Could not resolve database settings.")
            return None

        directory = resolvedSettings.databasePath.strip()

        if not directory:
            pglMessages.warning("No databasePath is configured in database settings.")
            return None

        filename = posixpath.join(directory.rstrip("/") + "/", cls.CONFIGURATION_FILENAME)

        try:
            postgres = cls.load(filename, filesystem=filesystem, storageOptions=storageOptions)
            # the settings' account (pglAccounts.py), or a run's login (handed to it, see pglActionRunner._receiveConnection)
            from .pglAccounts import _pglAccountRoles
            # the settings' account, or the shared login when they say so (pglDatabaseSettings.loginAccount)
            account = resolvedSettings.loginAccount() if callable(getattr(resolvedSettings, "loginAccount", None)) else getattr(resolvedSettings, "account", "")
            postgres._loginUser = cls._suppliedLogin or _pglAccountRoles.accountRole(postgres, account)
            # signing in with Stanford instead (pglStanfordLoginService.py), unless this process was handed a login
            postgres._stanfordSignIn = not cls._suppliedLogin and bool(getattr(resolvedSettings, "stanfordSignIn", False))
            # the settings it was made from, whose creator name says who the shared login acts as (pglAccounts._actingUsername)
            postgres._settingsName = getattr(resolvedSettings, "name", None)
            return postgres
        except FileNotFoundError:
            pglMessages.warning(
                f"No PostgreSQL configuration was found in the configured databasePath: {filename}\n"
                "Check databasePath in the selected database settings.\n"
                "For a new locally managed installation, run pglDatabase.initDatabase() on the installation machine.\n"
                "For a remote database, restore access to its existing configuration; do not initialize a replacement locally."
            )
            return None
        except cls.HostUnreachable as error:
            pglMessages.warning(str(error))
            return None
        except TimeoutError:
            # the host accepted a connection but SSH never answered (e.g. the server is hung or overloaded)
            pglMessages.warning(
                f"Timed out reading the PostgreSQL configuration from {urlsplit(filename).hostname or filename}: "
                f"the host accepted a connection but did not respond within {cls.CONNECT_TIMEOUT_SECONDS} s.\n"
                "Check that the server is up and its SSH service is responding (e.g. ssh to it from a terminal), then retry."
            )
            return None
        except PermissionError:
            pglMessages.warning(
                f"Permission denied reading PostgreSQL configuration: {filename}\n"
                "Check that the account accessing this path has read permission on the "
                "configuration file and execute (traverse) permission on its parent directories.\n"
                "For SSH/SFTP paths, verify the remote username; specify it explicitly "
                "with ssh://username@hostname/path if needed."
            )
            return None

    # ++++++++++++++++++++++++ saveClientConfiguration ++++++++++++++++++++++
    def saveClientConfiguration(self, filename, *, overwrite=False):
        """Write an explicit caller-local PostgreSQL client configuration.

        Used when configuring analysis clients for an existing installation.
        Unlike save(), this method performs no installation-path normalization,
        default storage-location assignment, or local-server administration.

        Preserves:
            installDirectory as the installation machine's path.
            storageLocations as registered/configured server roots or URLs.
            Caller-specific direct/SSH connection settings.

        Writes only the existing password-free PostgreSQL configuration
        fields. Does not include agent contents, passwords, or runtime handles.

        filename must be an ordinary local path, preferably a dedicated file
        under ~/.pgl/database-clients/<profile>/configuration.json.

        Existing identical configuration is left unchanged.
        A different existing file requires overwrite=True.
        Publication uses a same-directory temporary file and owner-only mode.

        Returns:
            Absolute path of the saved configuration.

        Does not modify this object or connect to PostgreSQL/SFTP.
        Errors propagate. Parent directories may remain after a failed save.

        Usage:
            postgres.saveClientConfiguration("~/.pgl/database-clients/desktop/configuration.json")
        """
        import json
        import os
        import tempfile
        from pathlib import Path

        if type(overwrite) is not bool:
            raise ValueError("overwrite must be a boolean.")

        try:
            location = os.fspath(filename)
        except TypeError as error:
            raise ValueError("filename must be an ordinary local path.") from error

        if not isinstance(location, str) or not location.strip():
            raise ValueError("filename must be a nonempty local path.")

        if any(character in location for character in ("\x00", "\n", "\r")):
            raise ValueError("filename must not contain NUL or newline characters.")

        if "://" in location or "::" in location:
            raise ValueError("Client configuration publication requires an ordinary local path, not a URL.")

        if location.endswith(("/", "\\")):
            raise ValueError("Supply a configuration filename, not only a directory.")

        self._validateValues()

        if self.connectionTransport == "ssh" and not self.sshHost:
            raise ValueError("A locally saved SSH client configuration requires an explicit sshHost.")

        # Construct the exact configuration wrapper expected by load().
        # Do not serialize arbitrary runtime attributes.
        document = {"__class__": type(self).__name__, **self.toJSONdict()}
        content = json.dumps(document, sort_keys=True, indent=4, ensure_ascii=False, allow_nan=False).encode("utf-8")

        target = Path(location).expanduser().absolute()

        if target.is_symlink():
            raise ValueError("Client configuration destination must not be a symlink.")

        if target.exists():
            if not target.is_file():
                raise IsADirectoryError("Client configuration destination is not a regular file.")

            with target.open("rt", encoding="utf-8") as source:
                existing = json.load(source)

            if existing == document:
                pglMessages.message(f"Client configuration is already current: {target}")
                return str(target)

            if not overwrite:
                raise FileExistsError(f"Different client configuration exists at {target}; use overwrite=True only for an intentional replacement.")

        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporaryPath = None

        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=".pgl-client-", delete=False) as temporary:
                temporaryPath = Path(temporary.name)
                os.chmod(temporaryPath, 0o600)

                if temporary.write(content) != len(content):
                    raise OSError("Incomplete client configuration write.")

                temporary.flush()
                os.fsync(temporary.fileno())

            if overwrite:
                os.replace(temporaryPath, target)
            else:
                # Publish without overwriting a concurrently created file.
                os.link(temporaryPath, target)

        finally:
            if temporaryPath is not None:
                temporaryPath.unlink(missing_ok=True)

        pglMessages.message(f"Client configuration saved: {target}")
        return str(target)

    def save(self, filename=None, *, overwrite=False):
        """Atomically save local configuration with owner-only permissions.

        Remote configuration discovery is supported, but remote publication
        is not implemented here. Publish a password-free configuration using
        the remote backend's appropriate deployment procedure.

        Identical existing settings are left unchanged.
        Changed settings require overwrite=True.
        """
        self._requireLocalConfiguration()
        self.installDirectory = str(self.rootDirectory)
        self._setDefaultStorageLocations()
        self._validateValues()

        filename = self.configurationFile if filename is None else filename
        _, path, isLocal = self._resolveConfigurationFile(filename)

        if not isLocal:
            raise NotImplementedError("Remote configuration publication is not implemented. Save locally and publish using the target backend's deployment procedure.")

        target = Path(path)
        dataDirectory = self.dataDirectory.resolve()

        if target == dataDirectory or dataDirectory in target.parents:
            raise ValueError("Do not store configuration inside Postgres's internal data directory.")

        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

        if target.exists() and not overwrite:
            existing = self.load(target)

            if existing.toJSONdict() != self.toJSONdict():
                raise RuntimeError(f"Different configuration already exists at {target}; use overwrite=True only for an intentional change.")

            pglMessages.message(f"Configuration already saved: {target}")
            return

        temporaryPath = None

        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, prefix=".pgl-postgres-", delete=False) as temporary:
                temporaryPath = Path(temporary.name)
                os.chmod(temporaryPath, 0o600)
                temporary.write(self.toJSON())
                temporary.flush()
                os.fsync(temporary.fileno())

            if overwrite:
                os.replace(temporaryPath, target)
            else:
                os.link(temporaryPath, target)

        finally:
            if temporaryPath is not None:
                temporaryPath.unlink(missing_ok=True)

        pglMessages.message(f"Configuration saved: {target}")
        
    def _setDefaultStorageLocations(self):
        """Set the initial payload location without replacing configured locations."""
        self._requireLocalConfiguration()

        if not self.storageLocations:
            self.storageLocations = [str(self.rootDirectory / "storage")]        

    # ------------------------------------------------------------
    # Validation and display
    # ------------------------------------------------------------

    def _validateValues(self):
        """Validate saved values without probing the server or local hardware."""
        if self.postgresHost != "127.0.0.1":
            raise ValueError("postgresHost is for local management and must be 127.0.0.1. Use databaseHost for a remote endpoint.")

        if not re.fullmatch(r"[0-9]+", self.postgresVersion) or int(self.postgresVersion) < 10:
            raise ValueError("postgresVersion must be a PostgreSQL major version string of 10 or later.")

        for name in ("databaseName", "databaseSchema", "databaseUser", "adminUser"):
            value = getattr(self, name)

            if not value.strip() or "\x00" in value or len(value.encode("utf-8")) > 63:
                raise ValueError(f"{name} must contain 1–63 UTF-8 bytes, must not be blank, and must not contain NUL.")

        if self.databaseUser == self.adminUser:
            raise ValueError("Use separate administrator and application accounts.")

        if self.databaseUser.startswith("pg_") or self.adminUser.startswith("pg_"):
            raise ValueError("Postgres reserves role names beginning with pg_.")

        if self.databaseSchema.startswith("pg_") or self.databaseSchema in {"public", "information_schema"}:
            raise ValueError("Choose a dedicated application schema.")

        if self.databaseName in {"postgres", "template0", "template1"}:
            raise ValueError("Choose a dedicated application database.")

        if not self.installDirectory.strip() or "\x00" in self.installDirectory:
            raise ValueError("installDirectory must not be blank or contain NUL.")

        if "://" in self.installDirectory:
            raise ValueError("installDirectory is a server-local path, not an fsspec URL. Use databasePath in databasepg settings for configuration discovery.")

        if self.connectionTransport not in {"direct", "ssh"}:
            raise ValueError("connectionTransport must be direct or ssh.")

        if not self.connectionHost.strip() or any(character.isspace() for character in self.connectionHost) or "\x00" in self.connectionHost or "," in self.connectionHost or "/" in self.connectionHost:
            raise ValueError("databaseHost must be a single hostname or IP address.")

        if self.sshHost and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:%-]*", self.sshHost):
            raise ValueError("sshHost must be a hostname, IP address, or SSH alias—not a URL.")
        
        if self.sshUser and (self.sshUser.startswith("-") or any(character.isspace() for character in self.sshUser) or "\x00" in self.sshUser):
            raise ValueError("Invalid SSH username.")

        if self.databaseSSLMode not in {"disable", "allow", "prefer", "require", "verify-ca", "verify-full"}:
            raise ValueError("Invalid databaseSSLMode.")
        
        for location in self.storageLocations:
            if not location.strip() or any(character in location for character in ("\x00", "\n", "\r")):
                raise ValueError("Storage locations must be nonempty paths or URLs without NUL or newline characters.")

        if len(self.storageLocations) != len(set(self.storageLocations)):
            raise ValueError("Storage locations must not contain duplicate entries.")

    def _requireLocalConfiguration(self):
        if getattr(self, "_configurationLoadedRemotely", False):
            raise RuntimeError("This configuration was loaded remotely. Local server administration and local configuration saving are disabled.")

    def _validateLocalEnvironment(self):
        self._requireLocalConfiguration()
        self._validateValues()

        if self.rootDirectory in {Path("/"), Path.home().resolve()}:
            raise ValueError("Choose a dedicated installation subdirectory.")

        if self.rootDirectory.exists() and not self.rootDirectory.is_dir():
            raise ValueError(f"Installation path is not a directory: {self.rootDirectory}")

        return self._findBrew()

    def showConfiguration(self):
        """Display configuration without requiring Homebrew or a connection."""
        pglMessages.message("Postgres configuration")

        for name, value in self._configurationValues().items():
            pglMessages.message(f"{name:<28} {value}")

        pglMessages.message(f"{'connectionHost':<28} {self.connectionHost}")
        pglMessages.message(f"{'connectionPort':<28} {self.connectionPort}")

        source = "remote" if getattr(self, "_configurationLoadedRemotely", False) else "local or newly constructed"
        pglMessages.message(f"{'configurationSource':<28} {source}")

    def validateConfiguration(self):
        """Validate and display settings without requiring a running server."""
        self._validateValues()
        self.showConfiguration()

        if getattr(self, "_configurationLoadedRemotely", False):
            pglMessages.message("Remote client configuration; local server checks skipped.")
            return

        brew = self._validateLocalEnvironment()

        values = {
            "configurationVersion": self.CONFIGURATION_VERSION,
            "rootDirectory": self.rootDirectory,
            "dataDirectory": self.dataDirectory,
            "logFile": self.logFile,
            "configurationFile": self.configurationFile,
            "brew": brew,
            "formula": self.formula,
            "startupTimeoutSeconds": self.startupTimeoutSeconds,
            "connectTimeoutSeconds": self.connectTimeoutSeconds,
        }

        for name, value in values.items():
            pglMessages.message(f"{name:<28} {value}")

    # ------------------------------------------------------------
    # Runtime helpers
    # ------------------------------------------------------------

    @staticmethod
    def _findBrew():
        if platform.system() != "Darwin":
            raise RuntimeError("Local Postgres management currently supports macOS only.")

        if os.geteuid() == 0:
            raise RuntimeError("Run local setup as your normal macOS user, not as root.")

        candidates = [shutil.which("brew"), "/opt/homebrew/bin/brew", "/usr/local/bin/brew"]
        brew = next((Path(path) for path in candidates if path and Path(path).is_file() and os.access(path, os.X_OK)), None)

        if brew is None:
            raise RuntimeError("Homebrew was not found.")

        return brew

    def _runCommand(self, arguments, *, capture=False, check=True, environmentOverrides=None):
        """Run a local management command with optional environment overrides.

        Overrides apply only to this subprocess and its descendants.
        The Python process's environment is never modified.
        """
        self._requireLocalConfiguration()
        environment = os.environ.copy()
        environment["PATH"] = f"{self._findBrew().parent}{os.pathsep}{environment.get('PATH', '')}"

        if environmentOverrides is not None:
            environment.update(environmentOverrides)

        return subprocess.run(
            [str(argument) for argument in arguments],
            check=check,
            text=True,
            stdout=subprocess.PIPE if capture else None,
            env=environment,
        )
        
    @contextmanager
    def _localConnect(self, *, user=None, database=None, password=None):
        """Open a verified local connection, or yield None on cancellation.

        Used by setup and migrations, independently of client transport.
        An explicitly supplied password is attempted first; otherwise the
        OS credential store is consulted before prompting.

        Newly entered credentials are saved only after validation succeeds.
        Caller operations are outside the authentication retry loop.
        """
        from contextlib import ExitStack

        self._requireLocalConfiguration()
        self._validateValues()

        databaseUser = self.adminUser if user is None else user
        database = self.databaseName if database is None else database
        self._passwordStoreIdentity(user=databaseUser, local=True)

        fromSavedPassword = False

        if password is None:
            password = self._readSavedPassword(databaseUser, local=True)
            fromSavedPassword = password is not None

        with ExitStack() as resources:
            try:
                while True:
                    if password is None:
                        password = self._askPassword(f"PostgreSQL password for {databaseUser}: ")
                        fromSavedPassword = False

                    if password is None:
                        yield None
                        return

                    try:
                        if databaseUser == self.adminUser:
                            connection = self._adminConnect(password, database)
                        else:
                            connection = psycopg.connect(host=self.postgresHost, port=self.postgresPort, dbname=database, user=databaseUser, password=password, connect_timeout=self.connectTimeoutSeconds, sslmode="prefer", autocommit=True, options=self.sessionOptions, **self.KEEPALIVE_OPTIONS)

                    except psycopg.OperationalError as error:
                        passwordRejected = error.sqlstate == "28P01" or "password authentication failed" in str(error).lower()

                        if not passwordRejected:
                            raise

                        if fromSavedPassword:
                            self.clearSavedPassword(user=databaseUser, local=True)

                        pglMessages.warning(f"PostgreSQL rejected the password for {databaseUser!r}. Try again, or press Enter without typing to cancel.", level=0)
                        password = None
                        fromSavedPassword = False
                        continue

                    resources.callback(connection.close)
                    break

                identity = connection.execute("SELECT current_database(), current_user").fetchone()

                if identity != (database, databaseUser):
                    raise RuntimeError(f"Unexpected connection identity: {identity}")

                # Administrator server identity was checked by _adminConnect.
                # Application setup validation also checks schema access.
                if databaseUser != self.adminUser:
                    connection.execute(sql.SQL("SET search_path TO {}, pg_catalog").format(sql.Identifier(self.databaseSchema)))

                    if connection.execute("SELECT current_schema()").fetchone()[0] != self.databaseSchema:
                        raise RuntimeError(f"Cannot access configured schema: {self.databaseSchema}")

                    if connection.execute("SELECT 42").fetchone() != (42,):
                        raise RuntimeError("Application query test failed.")

                if not fromSavedPassword:
                    self._saveVerifiedPassword(databaseUser, password, local=True)

            finally:
                password = None

            yield connection

    @staticmethod
    def _askPassword(prompt, *, confirm=False):
        """Prompt privately; return None on empty input, Ctrl-C, or EOF."""
        pglMessages.message("Enter password; press Enter without typing to cancel.", emphasize=True)

        try:
            while True:
                password = getpass.getpass(prompt)

                if not password:
                    pglMessages.warning("Password entry cancelled; operation aborted.", level=0)
                    return None

                if any(character in password for character in ("\n", "\r", "\x00")):
                    pglMessages.warning("Passwords must contain no newline or NUL characters. Please try again.", level=0)
                    continue

                if confirm:
                    confirmation = getpass.getpass("Confirm password (Enter to cancel): ")

                    if not confirmation:
                        pglMessages.warning("Password entry cancelled; operation aborted.", level=0)
                        return None

                    if password != confirmation:
                        pglMessages.warning("Passwords do not match. Please try again.", level=0)
                        continue

                return password

        except (KeyboardInterrupt, EOFError):
            pglMessages.warning("Password entry cancelled; operation aborted.", level=0)
            return None

    @staticmethod
    def _passwordStore():
        """Return a supported OS credential store, or None.

        Explicitly reject plaintext, encrypted-file, and unknown backends.
        Password-store unavailability does not prevent a prompted login.
        """
        try:
            import keyring

            backend = keyring.get_keyring()
            backendType = (type(backend).__module__, type(backend).__name__)

            supported = {
                ("keyring.backends.macOS", "Keyring"),
                ("keyring.backends.Windows", "WinVaultKeyring"),
                ("keyring.backends.SecretService", "Keyring"),
            }

            if backendType not in supported:
                raise RuntimeError(f"Unsupported credential backend: {backendType[0]}.{backendType[1]}")

            return backend

        except Exception as error:
            pglMessages.oneTimeWarning(f"Secure password storage is unavailable ({type(error).__name__}). Install keyring and configure macOS Keychain, Windows Credential Manager, or Linux Secret Service. Passwords will not be saved.", level=0)
            return None

    def _passwordStoreIdentity(self, user=None, *, local=False):
        """Identify a credential without storing it in PGL configuration.

        local=True uses the local administration endpoint rather than
        the configured client transport. Both use the same identity when
        the client configuration describes that same local endpoint.
        """
        import hashlib

        databaseUser = self.loginUser if user is None else user

        if not isinstance(databaseUser, str) or not databaseUser.strip() or "\x00" in databaseUser:
            raise ValueError("Database username must be a nonempty string without NUL.")

        endpoint = {
            "transport": "direct" if local else self.connectionTransport,
            "host": self.postgresHost if local else self.connectionHost,
            "port": self.postgresPort if local else self.connectionPort,
            "database": self.databaseName,
            "ssl_mode": "prefer" if local else self.databaseSSLMode,
        }

        if not local and self.connectionTransport == "ssh":
            endpoint.update({
                "ssh_host": self.sshHost,
                "ssh_port": self.sshPort,
                "ssh_user": self.sshUser or getpass.getuser(),
            })

        encoded = json.dumps(endpoint, sort_keys=True, separators=(",", ":")).encode("utf-8")
        service = "pgl.postgres.v1." + hashlib.sha256(encoded).hexdigest()

        return service, databaseUser

    # passwords this process was handed (database user: password), e.g. by the program that started a run on another computer
    # (pglActionRunnerSSH), which has no keychain of its own there: used before the keychain, held in memory only
    _suppliedPasswords = {}
    # the login this process was handed (a run's, see pglAccounts._createRunLogin): used instead of the settings' account
    _suppliedLogin = ""

    # +++++++++++++++++++++++++++++++ loginUser +++++++++++++++++++++++++++++++
    @property
    def loginUser(self):
        """The PostgreSQL login of ordinary connections: the settings' account (pglAccounts.py), else the shared login databaseUser."""
        return getattr(self, "_loginUser", "") or self.databaseUser

    def _readSavedPassword(self, user, *, local=False):
        """Read a saved credential (one handed to this process first, see _suppliedPasswords), or return None without blocking a prompt."""
        supplied = pglPostgres._suppliedPasswords.get(self.loginUser if user is None else user)
        if supplied: return supplied
        service, databaseUser = self._passwordStoreIdentity(user=user, local=local)
        store = self._passwordStore()

        if store is None:
            return None

        try:
            return store.get_password(service, databaseUser) or None
        except Exception as error:
            pglMessages.warning(f"Could not read the saved password for {databaseUser!r} ({type(error).__name__}). Please enter it instead.", level=0)
            return None

    def passwordSavedWhen(self, user=None):
        """When the password of the database login user (None: loginUser, the login ordinary connections use) was saved in the
        keychain, under the identity connect() reads it with: a datetime, True if saved but not when, or None (see _keychainSavedWhen)."""
        service, databaseUser = self._passwordStoreIdentity(user=user)
        store = self._passwordStore()

        def readPassword():
            return store.get_password(service, databaseUser) if store is not None else None
        return _keychainSavedWhen(service, databaseUser, readPassword)

    def _saveVerifiedPassword(self, user, password, *, local=False):
        """Save only a credential the caller has already verified or installed."""
        if not isinstance(password, str) or not password:
            raise ValueError("Cannot save an empty password.")

        service, databaseUser = self._passwordStoreIdentity(user=user, local=local)
        store = self._passwordStore()

        if store is None:
            return False

        try:
            store.set_password(service, databaseUser, password)
        except Exception as error:
            pglMessages.warning(f"Operation succeeded, but the password for {databaseUser!r} could not be saved securely ({type(error).__name__}).", level=0)
            return False

        pglMessages.message(f"Password saved in the OS credential store for {databaseUser!r}.")
        return True

    def clearSavedPassword(self, *, user=None, local=False):
        """Remove a saved credential without changing the PostgreSQL password.

        Defaults to the application user's client credential.
        Use user=self.adminUser, local=True for local administration.
        Returns True if removed or already absent, otherwise False.
        """
        self._validateValues()
        service, databaseUser = self._passwordStoreIdentity(user=user, local=local)
        store = self._passwordStore()

        if store is None:
            return False

        try:
            if store.get_password(service, databaseUser) is None:
                pglMessages.message(f"No saved PostgreSQL password for {databaseUser!r}.")
                return True

            store.delete_password(service, databaseUser)

        except Exception as error:
            pglMessages.warning(f"Could not clear the saved PostgreSQL password ({type(error).__name__}).", level=0)
            return False

        pglMessages.message(f"Cleared the saved PostgreSQL password for {databaseUser!r}.")
        return True

    def _requireExecutable(self, name):
        executable = self.binaryDirectory / name

        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise RuntimeError(f"Required executable is missing or not executable: {executable}. Run install() first.")

        return executable

    def _checkDataDirectory(self):
        versionFile = self.dataDirectory / "PG_VERSION"

        if not versionFile.is_file():
            raise RuntimeError("Postgres data directory is not initialized. Run init() first.")

        version = versionFile.read_text(encoding="utf-8").strip()

        if version != self.postgresVersion:
            raise RuntimeError(f"Existing data directory uses PostgreSQL {version}, not {self.postgresVersion}. An explicit upgrade is required.")

    # ------------------------------------------------------------
    # Application connections: local or remote
    # ------------------------------------------------------------
    # ++++++++++++++++++++++++ getSSHAccessConfiguration +++++++++++++++++++++
    @staticmethod
    def _sshAgentReachable():
        """Report whether Paramiko can reach an SSH agent from this process.

        POSIX agents are located through SSH_AUTH_SOCK. On Windows, Paramiko
        ignores SSH_AUTH_SOCK and talks directly to the Windows OpenSSH
        agent's named pipe (or Pageant), neither of which sets the variable.
        Agent credentials are never copied; this only enables Paramiko's
        own agent lookup.
        """
        if os.name != "nt":
            return bool(os.environ.get("SSH_AUTH_SOCK"))
        try:
            from paramiko import win_openssh, win_pageant
            return bool(win_openssh.can_talk_to_agent() or win_pageant.can_talk_to_agent())
        except Exception:
            return False

    @staticmethod
    def _splitSSHPathList(value, windows=None):
        """Split a multi-path value printed by `ssh -G` (e.g. UserKnownHostsFile).

        POSIX shlex rules treat backslashes as escapes, which corrupts Windows
        paths such as C:\\Users\\name/.ssh/known_hosts into C:Usersname/...
        On Windows, split without escape processing, strip surrounding quotes,
        and expand Win32-OpenSSH's __PROGRAMDATA__ placeholder.
        """
        import shlex

        windows = (os.name == "nt") if windows is None else windows
        if not windows:
            return shlex.split(value)

        items = []
        for token in shlex.split(value, posix=False):
            if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
                token = token[1:-1]
            if token.startswith("__PROGRAMDATA__"):
                programData = os.environ.get("PROGRAMDATA")
                if not programData:
                    continue
                token = programData + token[len("__PROGRAMDATA__"):]
            items.append(token)
        return items

    def getSSHAccessConfiguration(self):
        """Resolve caller-side SSH settings for database payload access.

        Called by pglDatabase when a server-local storage root must be
        accessed through the same installation machine as the SQL tunnel.

        Uses OpenSSH's configuration evaluation rather than independently
        interpreting aliases with Paramiko. The explicit SSH port and optional
        username match those supplied by pglPostgresTransport._ssh().

        Returns:
            A new runtime dictionary containing the resolved endpoint,
            identity-file paths, known-hosts-file paths, and relevant
            authentication/security settings.

        Does not:
            Open an SSH or PostgreSQL connection.
            Read private-key contents.
            Save configuration or credentials.
            Verify that authentication or SFTP access will succeed.

        OpenSSH may read its configuration files and evaluate trusted local
        configuration directives such as Match exec.

        First implementation restrictions:
            No ProxyJump or ProxyCommand.
            No HostKeyAlias.
            No custom IdentityAgent socket.
            No explicitly configured SSH certificate files.
            Standard user/global known_hosts files are supported.

        These restrictions prevent the payload client from silently ignoring
        routing or identity settings used by the SQL tunnel.

        Host-key verification must still be enforced by the filesystem
        connection implementation. Resolving this dictionary alone does
        not authenticate the server.

        Raises:
            ValueError for invalid configuration.
            NotImplementedError for unsupported SSH arrangements.
            RuntimeError for unavailable OpenSSH or failed resolution.
        """
        import os
        import shlex
        import shutil
        import subprocess
        from pathlib import Path

        self._validateValues()

        if self.connectionTransport != "ssh":
            raise ValueError("SSH access configuration requires connectionTransport='ssh'.")

        if not self.sshHost:
            raise ValueError("SSH access configuration requires sshHost.")

        executable = shutil.which("ssh")

        if executable is None:
            raise RuntimeError("OpenSSH was not found.")

        # Match the SQL tunnel's explicit endpoint selection. In particular,
        # sshPort overrides a Port directive in the user's SSH configuration.
        arguments = [
            executable,
            "-G",
            "-T",
            "-p", str(self.sshPort),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
            "-o", f"ConnectTimeout={self.connectTimeoutSeconds}",
        ]

        if self.sshUser:
            arguments.extend(["-l", self.sshUser])

        arguments.append(self.sshHost)

        try:
            result = subprocess.run(arguments, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=self.connectTimeoutSeconds, check=False)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Timed out resolving OpenSSH access configuration.") from error

        if result.returncode != 0:
            # Configuration diagnostics can expose local command arguments
            # or other private configuration details.
            raise RuntimeError(f"OpenSSH configuration resolution failed with exit status {result.returncode}.")

        values = {}

        for line in result.stdout.splitlines():
            parts = line.split(None, 1)

            if len(parts) != 2:
                continue

            name, value = parts
            values.setdefault(name.lower(), []).append(value.strip())

        # ++++++++++++++++++++++++++++ single +++++++++++++++++++++++++++++++
        def single(name, default=None):
            """Read one resolved setting, rejecting conflicting duplicates."""
            entries = values.get(name, [])

            if not entries:
                return default

            if len(set(entries)) != 1:
                raise ValueError(f"OpenSSH returned conflicting values for {name}.")

            return entries[0]

        # ++++++++++++++++++++++++++++ enabled ++++++++++++++++++++++++++++++
        def enabled(name, default):
            """Decode OpenSSH's Boolean output without permissive coercion."""
            value = single(name, default).lower()

            if value in {"yes", "true"}:
                return True

            if value in {"no", "false"}:
                return False

            raise ValueError(f"Unsupported resolved SSH Boolean setting: {name}.")

        # ++++++++++++++++++++++++++ configured +++++++++++++++++++++++++++++
        def configured(name):
            """Identify an explicitly effective nonempty setting."""
            value = single(name)
            return value is not None and value.lower() not in {"", "none"}

        host = single("hostname")
        username = single("user")
        portText = single("port")

        if not host or any(character.isspace() for character in host) or "\x00" in host:
            raise ValueError("OpenSSH did not resolve a valid SSH hostname.")

        if not username or "\x00" in username or any(character.isspace() for character in username):
            raise ValueError("OpenSSH did not resolve a valid SSH username.")

        try:
            port = int(portText)
        except (TypeError, ValueError) as error:
            raise ValueError("OpenSSH did not resolve a valid SSH port.") from error

        if not 1 <= port <= 65535:
            raise ValueError("Resolved SSH port is outside 1–65535.")

        unsupported = []

        for name in ("proxyjump", "proxycommand", "hostkeyalias", "knownhostscommand"):
            if configured(name):
                unsupported.append(name)

        certificateFiles = [value for value in values.get("certificatefile", []) if value.lower() != "none"]

        if certificateFiles:
            unsupported.append("certificatefile")

        identityAgent = single("identityagent")

        if identityAgent is not None and identityAgent.lower() not in {"none", "ssh_auth_sock", "$ssh_auth_sock"}:
            unsupported.append("identityagent")

        if unsupported:
            raise NotImplementedError("Automatic database payload access does not yet support these SSH settings: " + ", ".join(sorted(unsupported)) + ". SQL tunneling and payload access must not silently use different connection policies.")

        # +++++++++++++++++++++++++++ localPath +++++++++++++++++++++++++++++
        def localPath(value, settingName):
            """Expand an already-resolved local SSH configuration path.

            Unsupported token expressions are rejected rather than guessed.
            Paths identify caller-local files, not server storage roots.
            """
            if not value or any(character in value for character in ("\x00", "\n", "\r")):
                raise ValueError(f"Invalid path in SSH setting {settingName}.")

            if "%" in value or "${" in value or value.startswith("$"):
                raise NotImplementedError(f"Unresolved path tokens in SSH setting {settingName} are not supported.")

            return str(Path(value).expanduser().resolve())

        identityFiles = []

        for value in values.get("identityfile", []):
            if value.lower() == "none":
                continue

            # IdentityFile output is one path per line. Do not split it:
            # a legitimate local filename can contain spaces.
            path = localPath(value, "identityfile")

            if path not in identityFiles:
                identityFiles.append(path)

        knownHostsFiles = []

        for settingName in ("userknownhostsfile", "globalknownhostsfile"):
            for value in values.get(settingName, []):
                # These settings can contain multiple quoted paths.
                for item in self._splitSSHPathList(value):
                    if item.lower() == "none":
                        continue

                    path = localPath(item, settingName)

                    if path not in knownHostsFiles:
                        knownHostsFiles.append(path)

        if not knownHostsFiles:
            raise ValueError("No known_hosts files are configured for strict SSH payload verification.")

        # Do not copy agent credentials. Only report whether the caller's
        # current process has an agent available and the SSH policy permits it.
        agentPermitted = identityAgent is None or identityAgent.lower() != "none"
        agentAvailable = agentPermitted and self._sshAgentReachable()

        return {
            "version": 1,
            "host": host,
            "port": port,
            "username": username,
            "connectTimeoutSeconds": self.connectTimeoutSeconds,
            "identityFiles": identityFiles,
            "knownHostsFiles": knownHostsFiles,
            "identitiesOnly": enabled("identitiesonly", "no"),
            "publicKeyAuthentication": enabled("pubkeyauthentication", "yes"),
            "agentAvailable": agentAvailable,
            "strictHostKeyChecking": True,
        }

    @contextmanager
    def connect(self, *, user=None, sslRootCert=None, rememberPassword=True, useSavedPassword=True, password=None):
        """Open a client connection, or yield None on password-entry cancellation.

        Without an explicit password:
            Uses the existing saved-password and interactive-prompt behavior.
            Rejected saved passwords are removed.

        With an explicit password:
            Attempts that password once.
            Never reads or removes an existing saved password.
            Never prompts for a PostgreSQL password or retries authentication.
            Authentication failures propagate.

        rememberPassword controls saving after successful login and
        database/schema validation. Set it False when the caller will
        explicitly store the credential after connection cleanup.

        Connections and SSH tunnels close on exit.
        SSH authentication retains its existing transport behavior.
        """
        from contextlib import ExitStack

        self._validateValues()

        if not isinstance(rememberPassword, bool) or not isinstance(useSavedPassword, bool):
            raise ValueError("rememberPassword and useSavedPassword must be True or False.")

        explicitPassword = password is not None

        if explicitPassword:
            if not isinstance(password, str) or not password:
                raise ValueError("An explicit password must be a nonempty string.")

            if any(character in password for character in ("\n", "\r", "\x00")):
                raise ValueError("Passwords must contain no newline or NUL characters.")

        if self.connectionTransport == "ssh" and not self.sshHost:
            raise RuntimeError("No SSH hostname is available. Load configuration from an ssh:// URL or specify sshHost.")

        databaseUser = self.loginUser if user is None else user
        service, databaseUser = self._passwordStoreIdentity(user=databaseUser)

        if getattr(self, "_configurationLoadedRemotely", False):
            if self.connectionTransport == "direct" and self.connectionHost.lower() in {"127.0.0.1", "localhost", "::1"}:
                raise RuntimeError("Remote configuration points directly to loopback. Configure an SSH transport or a directly reachable database endpoint.")

        # signing in with Stanford (a profile's stanfordSignIn, pglStanfordLoginService.py): the login a sign-in gives (signing in
        # first if there is none), never a saved or entered password
        signIn = None
        if user is None and not explicitPassword and getattr(self, "_stanfordSignIn", False):
            from .pglStanfordLoginService import pglStanfordSignIn
            signIn = pglStanfordSignIn.login(self)
            if signIn is None:
                yield None
                return
            databaseUser, password = signIn["login"], signIn["password"]
            rememberPassword = useSavedPassword = False
        signedInAgain = False

        store = self._passwordStore() if rememberPassword or (useSavedPassword and not explicitPassword) else None
        fromSavedPassword = False
        # a password this process was handed (a run's, see _suppliedPasswords): used first, never saved or removed from the keychain
        fromSupplied = False

        if not explicitPassword and useSavedPassword and pglPostgres._suppliedPasswords.get(databaseUser):
            password, fromSupplied = pglPostgres._suppliedPasswords[databaseUser], True
        elif not explicitPassword and store is not None and useSavedPassword:
            try:
                password = store.get_password(service, databaseUser)
                fromSavedPassword = bool(password)
            except Exception as error:
                pglMessages.warning(f"Could not read the saved PostgreSQL password ({type(error).__name__}). Please enter it instead.", level=0)
                password = None

        with ExitStack() as resources:
            try:
                while True:
                    if not password:
                        password = self._askPassword(f"PostgreSQL password for {databaseUser}: ")
                        fromSavedPassword = False

                    if password is None:
                        yield None
                        return

                    try:
                        connection = resources.enter_context(
                            pglPostgresTransport.connect(
                                self,
                                user=databaseUser,
                                password=password,
                                sslRootCert=sslRootCert,
                            )
                        )
                    except psycopg.OperationalError as error:
                        passwordRejected = error.sqlstate == "28P01" or "password authentication failed" in str(error).lower()
                        # a sign-in's login that was ended (signed out, its account disabled) may no longer log in
                        if signIn is not None and (error.sqlstate == "28000" or "not permitted to log in" in str(error).lower()): passwordRejected = True

                        # the server could not be reached, or it rejected the password: report it for status displays
                        if not passwordRejected:
                            _pglNetworkActivity.recordFailure(self._networkHost, error)
                        else:
                            _pglNetworkActivity.recordProblem(self._networkHost, "password", error)

                        # Explicit credentials get exactly one attempt.
                        # Do not delete an existing credential or prompt.
                        if explicitPassword:
                            raise

                        if not passwordRejected:
                            raise

                        # the sign-in expired or was ended (signed out, or the account disabled): sign in again, once
                        if signIn is not None:
                            if signedInAgain: raise
                            pglMessages.warning("The database no longer accepts your sign-in (it expired or was ended).", level=0)
                            signIn, signedInAgain = pglStanfordSignIn.login(self, again=True), True
                            if signIn is None:
                                yield None
                                return
                            databaseUser, password = signIn["login"], signIn["password"]
                            continue

                        if fromSupplied:
                            pglPostgres._suppliedPasswords.pop(databaseUser, None)
                            pglMessages.warning(f"PostgreSQL rejected the password this process was given for {databaseUser!r}.", level=0)
                        elif fromSavedPassword:
                            try:
                                store.delete_password(service, databaseUser)
                            except Exception as deleteError:
                                pglMessages.warning(f"Could not remove the rejected saved password ({type(deleteError).__name__}).", level=0)

                            pglMessages.warning(f"PostgreSQL rejected the saved password for {databaseUser!r}. Enter a replacement, or press Enter without typing to cancel.", level=0)
                        else:
                            pglMessages.warning(f"PostgreSQL rejected the password for {databaseUser!r}. Try again, or press Enter without typing to cancel.", level=0)

                        password = None
                        fromSavedPassword = fromSupplied = False
                        continue
                    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                        # e.g. an SSH tunnel that could not be opened, or timed out
                        _pglNetworkActivity.recordFailure(self._networkHost, error)
                        raise

                    break

                # Check the connection's identity and schema, and set the search path, in
                # one round trip (on a distant server each round trip is a noticeable wait).
                # Timing it gives the link's round-trip time for status displays, at no extra cost
                roundTripStart = time.monotonic()
                try:
                    cursor = connection.execute(sql.SQL(
                        "SET search_path TO {schema}, pg_catalog; "
                        "SELECT current_database(), current_user, EXISTS (SELECT 1 FROM pg_namespace WHERE nspname = {name}), current_schema()"
                    ).format(schema=sql.Identifier(self.databaseSchema), name=sql.Literal(self.databaseSchema)))
                    cursor.nextset()
                    database, connectedUser, schemaExists, currentSchema = cursor.fetchone()
                except (psycopg.OperationalError, psycopg.InterfaceError) as error:
                    _pglNetworkActivity.recordFailure(self._networkHost, error)
                    raise
                _pglNetworkActivity.recordRoundTrip(self._networkHost, time.monotonic() - roundTripStart)
                _pglNetworkActivity.recordConnected(self._networkHost)
                # from here on, report this connection's queries as network activity
                connection._pglNetworkHost = self._networkHost
                connection.cursor_factory = _pglReportingCursor

                if (database, connectedUser) != (self.databaseName, databaseUser):
                    raise RuntimeError(f"Unexpected connection identity: {(database, connectedUser)}")

                if not schemaExists:
                    raise RuntimeError(f"Database schema does not exist: {self.databaseSchema}")

                if currentSchema != self.databaseSchema:
                    raise RuntimeError(f"Cannot access configured schema: {self.databaseSchema}")

                if rememberPassword and store is not None and not fromSavedPassword and not fromSupplied:
                    try:
                        store.set_password(service, databaseUser, password)
                    except Exception as error:
                        pglMessages.warning(f"Connected successfully, but could not save the password securely ({type(error).__name__}).", level=0)
                    else:
                        pglMessages.message(f"PostgreSQL password saved in the OS credential store for {databaseUser!r}.")

            finally:
                # Drop this local reference; Python does not guarantee
                # secure memory erasure.
                password = None

            # Caller errors remain outside the authentication retry loop.
            yield connection

    def verifyDatabase(self, *, user=None, sslRootCert=None):
        """Verify client access; return False on cancellation or connection failure."""
        try:
            with self.connect(user=user, sslRootCert=sslRootCert) as connection:
                if connection is None:
                    return False

                identity = connection.execute("SELECT current_database(), current_user, current_schema()").fetchone()

                if connection.execute("SELECT 42").fetchone() != (42,):
                    raise RuntimeError("Database query test failed.")

        except (psycopg.OperationalError, OSError, RuntimeError) as error:
            pglMessages.warning(f"Could not verify database access: {error}")
            return False

        pglMessages.message(f"Database: {identity[0]}")
        pglMessages.message(f"User: {identity[1]}")
        pglMessages.message(f"Schema: {identity[2]}")
        pglMessages.message(f"Transport: {self.connectionTransport}")
        pglMessages.message("Application connection and query test passed.")
        return True
    
    # ------------------------------------------------------------
    # Inspect database activity
    # ------------------------------------------------------------

    def inspectDatabaseActivity(self, *, user=None, sslRootCert=None):
        """Return other sessions in this database for lock diagnostics.

        Uses the normal direct/SSH client connection.
        Returns None on password-entry cancellation.

        Query visibility depends on the connected role's permissions.
        Does not cancel queries, terminate sessions, or change data.
        """
        from psycopg.rows import dict_row

        statement = """
            SELECT
                a.pid,
                a.backend_start,
                a.usename,
                a.application_name,
                a.client_addr,
                a.state,
                a.xact_start,
                clock_timestamp() - a.xact_start AS transaction_age,
                a.wait_event_type,
                a.wait_event,
                pg_blocking_pids(a.pid) AS blocking_pids,
                EXISTS (
                    SELECT 1
                    FROM pg_locks AS l
                    WHERE l.pid = a.pid
                      AND l.locktype = 'advisory'
                      AND l.granted
                ) AS holds_advisory_lock,
                a.query AS last_query
            FROM pg_stat_activity AS a
            WHERE a.datname = current_database()
              AND a.pid <> pg_backend_pid()
            ORDER BY a.xact_start NULLS LAST, a.pid
        """

        with self.connect(user=user, sslRootCert=sslRootCert) as connection:
            if connection is None:
                return None

            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(statement)
                return cursor.fetchall()
    
    
    # ------------------------------------------------------------
    # acquire transaction lock
    # ------------------------------------------------------------ 
    @staticmethod
    def acquireTransactionLock(connection, lockName, *, description="database operation", timeoutSeconds=30.0, pollSeconds=0.25):
        """Acquire a transaction advisory lock with bounded contention waiting.

        Requires an active explicit transaction.
        The acquired lock remains held until that transaction ends.

        On initial contention:
            Report the operation and timeout.
            Inspect the exact advisory lock and display its current holders.
            Remember displayed connection identities for PID-only recovery.

        Lock diagnostics use a savepoint so a diagnostic SQL failure does not
        invalidate the enclosing save transaction.

        Raises TimeoutError on contention deadline. The caller must let that
        exception unwind its transaction before handling it.

        The deadline bounds contention retries, not network stalls inside an
        individual SQL request. No connection is automatically terminated.
        """
        import math
        import time

        from psycopg.pq import TransactionStatus
        from psycopg.rows import dict_row

        from .pglDatabase import pglDatabase

        if not isinstance(lockName, str) or not lockName or "\x00" in lockName:
            raise ValueError("lockName must be a nonempty string without NUL.")

        for name, value in (("timeoutSeconds", timeoutSeconds), ("pollSeconds", pollSeconds)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number.")

        if connection.info.transaction_status != TransactionStatus.INTRANS:
            raise RuntimeError("acquireTransactionLock() requires an active explicit transaction.")

        def reportLockOwners():
            """Inspect holders of this exact bigint advisory-lock key."""
            statement = """
                WITH requested AS (
                    SELECT hashtextextended(%s, 0) AS lock_key
                )
                SELECT
                    a.pid,
                    a.backend_start AS "backendStart",
                    a.usename AS "databaseUser",
                    a.application_name AS "clientIdentity",
                    a.client_addr AS "clientAddress",
                    a.state,
                    clock_timestamp() - a.backend_start AS "connectionAge",
                    clock_timestamp() - a.xact_start AS "transactionAge",
                    clock_timestamp() - a.state_change AS "stateAge",
                    CASE
                        WHEN a.state IN (
                            'idle',
                            'idle in transaction',
                            'idle in transaction (aborted)'
                        )
                        THEN clock_timestamp() - a.state_change
                        ELSE NULL
                    END AS "idleTime",
                    a.wait_event_type AS "waitType",
                    a.wait_event AS "waitEvent",
                    pg_blocking_pids(a.pid) AS "blockingPIDs",
                    (
                        SELECT count(*)
                        FROM pg_locks AS held
                        WHERE held.pid = a.pid
                          AND held.locktype = 'advisory'
                          AND held.granted
                    ) AS "heldAdvisoryLocks",
                    left(a.query, 1000) AS "lastQuery"
                FROM requested AS requested_lock
                JOIN pg_locks AS lock
                  ON lock.locktype = 'advisory'
                 AND lock.objsubid = 1
                 AND lock.classid::bigint =
                     ((requested_lock.lock_key >> 32) & 4294967295::bigint)
                 AND lock.objid::bigint =
                     (requested_lock.lock_key & 4294967295::bigint)
                 AND lock.database = (
                     SELECT oid
                     FROM pg_database
                     WHERE datname = current_database()
                 )
                JOIN pg_stat_activity AS a ON a.pid = lock.pid
                WHERE lock.granted
                  AND a.pid <> pg_backend_pid()
                ORDER BY a.pid
            """

            try:
                # This creates a savepoint within the caller's transaction.
                with connection.transaction():
                    with connection.cursor(row_factory=dict_row) as cursor:
                        cursor.execute(statement, (lockName,))
                        records = cursor.fetchall()

            except Exception as error:
                pglMessages.warning(f"Could not inspect the lock owner ({type(error).__name__}). The bounded lock wait will continue.", level=0)
                return

            if not records:
                pglMessages.message("Lock owner changed or is unavailable to inspection; retrying acquisition.")
                return

            for record in records:
                pglMessages.message(f"Lock holder: {pglDatabase._formatPostgresLock(record)}", wrapText=False)

        started = time.monotonic()
        deadline = started + timeoutSeconds
        reportedWait = False
        # what is waited for, and who holds it, for the status while it lasts
        reportWait = pglPostgres.lockWaitReporter(connection, description, advisoryName=lockName)

        while True:
            if reportedWait and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {timeoutSeconds:g} s waiting for {description}. "
                    "Another database session held a conflicting lock. "
                    "Run pglDatabase.inspectPostgresLocks() to inspect current owners. "
                    "An idle database connection may still be uploading or verifying files."
                )

            acquired = connection.execute("SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))", (lockName,)).fetchone()[0]

            if acquired:
                if reportedWait:
                    pglMessages.message(f"Lock acquired for {description} after {time.monotonic() - started:.1f} s.")

                return

            if not reportedWait:
                pglMessages.message(f"Waiting for {description}: another database session holds a conflicting lock (timeout: {timeoutSeconds:g} s)...")
                reportedWait = True
                reportLockOwners()
            reportWait()

            remaining = deadline - time.monotonic()

            if remaining > 0:
                time.sleep(min(pollSeconds, remaining))
                
    # ------------------------------------------------------------
    # Local administrator connections
    # ------------------------------------------------------------

    def _verifyServerConnection(self, connection):
        """Verify a locally managed server before administrative operations."""
        actualDirectory = Path(connection.execute("SHOW data_directory").fetchone()[0]).resolve()
        listenAddresses = connection.execute("SHOW listen_addresses").fetchone()[0]
        socketDirectories = connection.execute("SHOW unix_socket_directories").fetchone()[0]
        serverVersion = connection.execute("SHOW server_version").fetchone()[0]
        versionNumber = int(connection.execute("SHOW server_version_num").fetchone()[0])
        actualPort = int(connection.execute("SHOW port").fetchone()[0])

        if actualDirectory != self.dataDirectory.resolve():
            raise RuntimeError(f"Connected to an unexpected data directory: {actualDirectory}")

        if listenAddresses != self.postgresHost or socketDirectories != "" or actualPort != self.postgresPort:
            raise RuntimeError("Server networking does not match the local management configuration.")

        if versionNumber // 10000 != int(self.postgresVersion):
            raise RuntimeError(f"Expected PostgreSQL {self.postgresVersion}, found {serverVersion}.")

        return serverVersion, actualDirectory

    def _adminConnect(self, password, database="postgres"):
        """Open a verified local administrator connection; caller closes it.

        Retained for compatibility with pglDatabase's local migration runner.
        Does not use the client SSH/direct transport settings.
        """
        self._requireLocalConfiguration()
        self._validateValues()

        connection = psycopg.connect(host=self.postgresHost, port=self.postgresPort, dbname=database, user=self.adminUser, password=password, connect_timeout=self.connectTimeoutSeconds, sslmode="prefer", autocommit=True, options=self.sessionOptions, **self.KEEPALIVE_OPTIONS)

        try:
            self._verifyServerConnection(connection)
        except Exception:
            connection.close()
            raise

        return connection

    # ========================================================================
    @contextmanager
    def _adminConnectSSH(self, password, database=None):
        """Administrator connection to the server of an SSH configuration, through its tunnel.

        For a configuration loaded over SSH (e.g. to apply migrations from the
        viewer). The connection arrives at the server's loopback address like a
        local administrator connection. Before yielding, it verifies that it
        reached the configured server: data directory, port, and major version.
        """
        self._validateValues()
        if self.connectionTransport != "ssh" or not self.sshHost:
            raise RuntimeError("SSH administration requires a configuration with an SSH transport.")
        with pglPostgresTransport.connect(self, user=self.adminUser, password=password, database=database) as connection:
            identity = connection.execute("SELECT current_user").fetchone()[0]
            dataDirectory = connection.execute("SHOW data_directory").fetchone()[0]
            port = int(connection.execute("SHOW port").fetchone()[0])
            versionNumber = int(connection.execute("SHOW server_version_num").fetchone()[0])
            # installDirectory is a path on the server, possibly starting with ~/
            expected = posixpath.join(self.installDirectory.rstrip("/"), "data")
            if expected.startswith("~/"): matches = dataDirectory.endswith(expected[1:])
            else: matches = posixpath.normpath(dataDirectory) == posixpath.normpath(expected)
            if identity != self.adminUser:
                raise RuntimeError(f"Unexpected administrator identity on {self.sshHost}: {identity}")
            if not matches or port != self.postgresPort:
                raise RuntimeError(f"The server on {self.sshHost} ({dataDirectory}, port {port}) is not the configured one ({expected}, port {self.postgresPort}).")
            if versionNumber // 10000 != int(self.postgresVersion):
                raise RuntimeError(f"Expected PostgreSQL {self.postgresVersion} on {self.sshHost}, found {versionNumber // 10000}.")
            yield connection

    # ------------------------------------------------------------
    # Local software installation
    # ------------------------------------------------------------

    def install(self):
        """Locate/install PostgreSQL, verify executables, and save configuration."""
        self._validateLocalEnvironment()
        self.installDirectory = str(self.rootDirectory)
        self._setDefaultStorageLocations()
        binaryDirectory = self.binaryDirectory

        # Catch conflicting saved settings before invoking Homebrew.
        if self.configurationFile.exists():
            existing = self.load(self.configurationFile)

            if existing.toJSONdict() != self.toJSONdict():
                raise RuntimeError("A different configuration is already saved. Review it and use save(overwrite=True) explicitly before installing.")

        if not (binaryDirectory / "postgres").is_file():
            if not self.installPostgresIfMissing:
                raise RuntimeError(f"{self.formula} is missing and installation is disabled.")

            self._runCommand([self.brew, "install", self.formula])

        for name in ("postgres", "initdb", "pg_ctl"):
            executable = binaryDirectory / name

            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise RuntimeError(f"Required executable is missing or not executable: {executable}")

        result = self._runCommand([binaryDirectory / "postgres", "--version"], capture=True)
        version = result.stdout.strip()

        if not re.search(rf"\b{re.escape(self.postgresVersion)}(?:\.|\s|$)", version):
            raise RuntimeError(f"Expected PostgreSQL {self.postgresVersion}, found: {version}")

        self.save()
        pglMessages.message(f"PostgreSQL available: {version}")
        pglMessages.message(f"Executable directory: {binaryDirectory}")

    # ------------------------------------------------------------
    # Local data-directory initialization
    # ------------------------------------------------------------

    def init(self):
        """Initialize local server data without overwriting existing data.

        Reuses a saved administrator password, or asks for a new one.
        Saves a newly entered password only after initdb succeeds.
        Returns False on cancellation, otherwise True.
        """
        self._validateLocalEnvironment()
        initdb = self._requireExecutable("initdb")
        dataDirectory = self.dataDirectory
        versionFile = dataDirectory / "PG_VERSION"

        self.rootDirectory.mkdir(parents=True, exist_ok=True, mode=0o700)

        if dataDirectory.exists() and not dataDirectory.is_dir():
            raise RuntimeError(f"Data path is not a directory: {dataDirectory}")

        if versionFile.exists():
            self._checkDataDirectory()
            pglMessages.message(f"Using existing PostgreSQL data directory: {dataDirectory}")
            return True

        if dataDirectory.exists() and any(dataDirectory.iterdir()):
            raise RuntimeError(f"Refusing to initialize a nonempty directory: {dataDirectory}")

        password = self._readSavedPassword(self.adminUser, local=True)
        fromSavedPassword = password is not None

        if password is None:
            password = self._askPassword(f"Choose PostgreSQL administrator password for {self.adminUser}: ", confirm=True)

        if password is None:
            return False

        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as passwordFile:
                passwordFile.write(password + "\n")
                passwordFile.flush()
                self._runCommand([initdb, "-D", dataDirectory, "-U", self.adminUser, "--encoding=UTF8", "--auth=scram-sha-256", f"--pwfile={passwordFile.name}"])

            if not fromSavedPassword:
                self._saveVerifiedPassword(self.adminUser, password, local=True)

        finally:
            password = None

        pglMessages.message(f"Initialized PostgreSQL data directory: {dataDirectory}")
        return True

    # +++++++++++++++++++++ _requireLocalManagementTarget +++++++++++++++++++++
    def _requireLocalManagementTarget(self):
        """Reject client configurations that do not target the managed server.

        A locally saved configuration may still describe a remote database.
        Configuration-file locality alone does not authorize local management.

        Does not connect, start software, or change configuration.
        """
        self._requireLocalConfiguration()
        self._validateValues()

        if (
            self.connectionTransport != "direct"
            or self.connectionHost != self.postgresHost
            or self.connectionPort != self.postgresPort
        ):
            raise RuntimeError(
                "Local PostgreSQL management requires the managed server's "
                "direct local endpoint. This configuration describes another "
                "connection. Run server management on the installation machine "
                "using its local server configuration."
            )

    # ========================================================================
    def _sshServiceStatus(self, *, start=False):
        """Inspect the configured cluster on the SSH host, optionally starting it if stopped."""
        self._validateValues()
        if (self.connectionTransport != "ssh" or not self.sshHost or
                self.connectionHost != self.postgresHost or self.connectionPort != self.postgresPort):
            raise ValueError("SSH server management requires PostgreSQL on the SSH host's configured loopback endpoint.")
        # Expand server-local paths on the installation machine. Pass values as
        # quoted positional arguments; only the fixed script is shell code.
        script = r"""
set -eu
fail() { echo "$*" >&2; exit 1; }
root=$1
major=$2
port=$3
case "$root" in
    "~/"*) root=$HOME/${root#??} ;;
    /*) ;;
    *) fail "The PostgreSQL installation directory must be an absolute path on the SSH host." ;;
esac
data="$root/data"
[ -O "$data" ] && [ -r "$data/PG_VERSION" ] ||
    fail "The SSH user must own the initialized PostgreSQL data directory: $data"
[ "$(cat "$data/PG_VERSION")" = "$major" ] || fail "Configured PostgreSQL version does not match $data."
pgCtl=$(command -v pg_ctl || true)
matchesVersion() {
    [ -x "$1" ] && "$1" --version | grep -Eq " $major([.]|$)"
}
if ! matchesVersion "$pgCtl"; then
    for brew in "$(command -v brew || true)" /opt/homebrew/bin/brew /usr/local/bin/brew; do
        [ -x "$brew" ] || continue
        prefix=$("$brew" --prefix "postgresql@$major") || continue
        pgCtl="$prefix/bin/pg_ctl"
        matchesVersion "$pgCtl" && break
    done
fi
matchesVersion "$pgCtl" || fail "Cannot find pg_ctl for PostgreSQL $major on the SSH host."
if "$pgCtl" -D "$data" status >/dev/null; then
    echo running
else
    code=$?
    [ "$code" = 3 ] || fail "pg_ctl could not inspect $data (exit $code)."
    if [ "$4" = start ]; then
        LC_ALL=C "$pgCtl" -D "$data" -l "$root/postgres.log" -o "-h 127.0.0.1 -p $port -k ''" -t "$5" -w start </dev/null
        echo running
    else
        echo stopped
    fi
fi
"""
        command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                   "-o", f"ConnectTimeout={self.connectTimeoutSeconds}", "-p", str(self.sshPort)]
        if self.sshUser: command.extend(["-l", self.sshUser])
        remote = ["sh", "-s", "--", self.installDirectory, self.postgresVersion, str(self.postgresPort),
                  "start" if start else "status", str(self.startupTimeoutSeconds)]
        command.extend([self.sshHost, shlex.join(remote)])
        result = subprocess.run(command, input=script, text=True, capture_output=True, errors="replace",
                                timeout=self.connectTimeoutSeconds + self.startupTimeoutSeconds + 10)
        state = result.stdout.strip().splitlines()
        if result.returncode or not state or state[-1] not in ("running", "stopped"):
            detail = result.stderr.strip() or f"Unexpected response from pg_ctl (SSH exit {result.returncode})."
            raise RuntimeError(f"PostgreSQL on {self.sshHost}: {detail}")
        return state[-1] == "running"

    # +++++++++++++++++++++++++++++++ status +++++++++++++++++++++++++++++++++
    def status(self):
        """Display local server process status without opening a SQL connection.

        Returns:
            True: pg_ctl reports this instance running.
            False: pg_ctl reports this instance stopped.

        Inspection/configuration errors propagate rather than being reported
        as stopped. Does not request passwords, initialize data, or start
        PostgreSQL. A running process does not establish application access.

        Local management currently supports macOS/Homebrew only.
        """
        self._requireLocalManagementTarget()
        self._validateLocalEnvironment()
        pgCtl = self._requireExecutable("pg_ctl")
        self._checkDataDirectory()

        # Inspect the configured data directory, not merely the TCP port.
        result = self._runCommand(
            [pgCtl, "-D", self.dataDirectory, "status"],
            capture=True,
            check=False,
        )

        if result.returncode not in (0, 3):
            detail = result.stdout.strip()
            raise RuntimeError(
                f"Could not inspect PostgreSQL; pg_ctl exited with "
                f"status {result.returncode}."
                + (f"\n{detail}" if detail else "")
            )

        running = result.returncode == 0
        pglMessages.message(f"PostgreSQL is {'running' if running else 'stopped'}.")
        pglMessages.message(f"Data directory: {self.dataDirectory}")
        pglMessages.message(f"Configured endpoint: {self.postgresHost}:{self.postgresPort}")
        pglMessages.message(f"Server log: {self.logFile}")

        return running
    # ------------------------------------------------------------
    # Local server lifecycle
    # ------------------------------------------------------------

    # +++++++++++++++++++++++++++++++ start ++++++++++++++++++++++++++++++++++
    def start(self):
        """Start the managed server, leaving a running instance unchanged.

        Returns True when already running or startup succeeds.
        Returns False when the port is unavailable or pg_ctl startup fails.

        Startup command failures display the recent server log.
        Configuration, missing-installation, and inspection errors propagate.

        Does not initialize data, migrate schemas, or verify SQL access.
        """
        self._requireLocalManagementTarget()
        self._validateLocalEnvironment()
        pgCtl = self._requireExecutable("pg_ctl")
        self._checkDataDirectory()

        status = self._runCommand(
            [pgCtl, "-D", self.dataDirectory, "status"],
            capture=True,
            check=False,
        )

        if status.returncode == 0:
            pglMessages.message("This Postgres instance is already running.")
            pglMessages.message(f"Server log: {self.logFile}")
            return True

        if status.returncode != 3:
            raise RuntimeError(
                f"Could not inspect Postgres; pg_ctl exited with "
                f"status {status.returncode}."
            )

        # Refuse startup when the configured port cannot be bound.
        # This probe is advisory; pg_ctl still handles any subsequent race.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((self.postgresHost, self.postgresPort))
            except OSError as error:
                pglMessages.warning(
                    f"Cannot start PostgreSQL: port {self.postgresPort} "
                    f"on {self.postgresHost} is unavailable ({error}).\n"
                    "No startup command was issued. Check for another server "
                    "or process using this port.",
                    level=0,
                )
                return False

        options = shlex.join([
            "-h", self.postgresHost,
            "-p", str(self.postgresPort),
            "-k", "",
        ])

        # Explicit locale avoids the macOS startup failure:
        # "postmaster became multithreaded during startup".
        # Scope this to pg_ctl start and its server child; do not change
        # the notebook environment or the locale used by initdb.
        result = self._runCommand(
            [
                pgCtl,
                "-D", self.dataDirectory,
                "-l", self.logFile,
                "-o", options,
                "-t", self.startupTimeoutSeconds,
                "-w", "start",
            ],
            capture=True,
            check=False,
            environmentOverrides={"LC_ALL": "C"},
        )
        
        if result.returncode != 0:
            pglMessages.warning(
                f"PostgreSQL startup failed or timed out "
                f"(pg_ctl exit status {result.returncode}).\n"
                "Recent server log entries follow; check their timestamps "
                "because the log also contains earlier startup attempts.\n"
                "A timeout does not necessarily mean the server is stopped. "
                "Check status before retrying. Do not reinitialize the database "
                "or delete its files to resolve this error.",
                level=2,
            )

            if result.stdout and result.stdout.strip():
                pglMessages.message(result.stdout.strip(), wrapText=False)

            self.showLog()
            return False

        pglMessages.message(f"Postgres started at {self.postgresHost}:{self.postgresPort}.")
        pglMessages.message(f"Server log: {self.logFile}")
        return True

    def stop(self):
        """Stop the local server cleanly without deleting data.

        Disconnects clients and rolls back active transactions.
        """
        self._requireLocalManagementTarget()
        self._validateLocalEnvironment()
        pgCtl = self._requireExecutable("pg_ctl")
        self._checkDataDirectory()

        status = self._runCommand([pgCtl, "-D", self.dataDirectory, "status"], capture=True, check=False)

        if status.returncode == 3:
            pglMessages.message("This Postgres instance is already stopped.")
            return

        if status.returncode != 0:
            raise RuntimeError(f"Could not inspect Postgres; pg_ctl exited with status {status.returncode}.")

        try:
            self._runCommand([pgCtl, "-D", self.dataDirectory, "stop", "-m", "fast", "-t", self.startupTimeoutSeconds, "-w"])
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Postgres shutdown failed or timed out. Check {self.logFile}") from error

        pglMessages.message("Postgres stopped.")


    # +++++++++++++++++++++++++++++ showLog ++++++++++++++++++++++++++++++++++
    def showLog(self, nLines=60):
        """Display the end of the local PostgreSQL log without changing it.

        Returns True when read successfully, False when unavailable.
        Reads incrementally rather than loading the complete log into memory.
        """
        from collections import deque

        if type(nLines) is not int or nLines <= 0:
            raise ValueError("nLines must be a positive integer.")

        self._requireLocalManagementTarget()
        logFile = self.logFile

        try:
            with logFile.open("rt", encoding="utf-8", errors="replace") as source:
                lines = deque(source, maxlen=nLines)
        except OSError as error:
            pglMessages.warning(f"Could not read PostgreSQL log {logFile}: {error}", level=0)
            return False

        pglMessages.message(f"PostgreSQL log: {logFile} (last {nLines} lines)", wrapText=False)

        if not lines:
            pglMessages.message("The log file is empty.")
        else:
            for line in lines:
                pglMessages.print(line.rstrip("\r\n"))

        return True
    # ------------------------------------------------------------
    # Local role/database/schema creation
    # ------------------------------------------------------------

    def createDatabase(self, *, resetApplicationPassword=False):
        """Create the role/database; return False on cancellation or connection failure."""
        try:
            return self._createDatabase(resetApplicationPassword=resetApplicationPassword)
        except psycopg.OperationalError as error:
            pglMessages.warning(f"Could not complete database setup. Check the server and credentials. Earlier setup steps may have completed; rerun after resolving the issue.\n{error}")
            return False
        
    def _createDatabase(self, *, resetApplicationPassword=False):
        """Create local role/database/schema and verify application access.

        Reuses saved credentials. Explicit password resets always prompt.
        New application credentials are saved only after successful login.
        CREATE DATABASE cannot be transactional; partial setup may persist.
        """
        self._requireLocalConfiguration()
        self._validateValues()

        if not isinstance(resetApplicationPassword, bool):
            raise ValueError("resetApplicationPassword must be True or False.")

        applicationPassword = None

        try:
            with self._localConnect(database="postgres") as connection:
                if connection is None:
                    return False

                role = connection.execute("SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls, rolcanlogin FROM pg_roles WHERE rolname = %s", (self.databaseUser,)).fetchone()

                if role is not None:
                    # it cannot log in when an admin turned the shared login off (pglAccounts.setSharedLogin)
                    if any(role[:5]):
                        raise RuntimeError("Application role has unexpected privileges.")

                    # it is a member of its account's login and group roles (pglAccounts.py), and of nothing else
                    from .pglAccounts import _pglAccountRoles
                    memberships = [name for (name,) in connection.execute("SELECT parent.rolname FROM pg_auth_members membership JOIN pg_roles member ON member.oid = membership.member JOIN pg_roles parent ON parent.oid = membership.roleid WHERE member.rolname = %s", (self.databaseUser,)).fetchall()]

                    if any(not _pglAccountRoles.isAccountsRole(self, name) for name in memberships):
                        raise RuntimeError(f"Application role has memberships requiring review: {memberships}")

                owner = connection.execute("SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = %s", (self.databaseName,)).fetchone()

                if owner is not None and owner[0] != self.adminUser:
                    raise RuntimeError(f"Database is owned by {owner[0]!r}, not {self.adminUser!r}.")

                # Check existing ownership before making changes.
                if owner is not None:
                    with self._localConnect(database=self.databaseName) as databaseConnection:
                        if databaseConnection is None:
                            return False

                        schemaOwner = databaseConnection.execute("SELECT pg_get_userbyid(nspowner) FROM pg_namespace WHERE nspname = %s", (self.databaseSchema,)).fetchone()

                        if schemaOwner is not None and schemaOwner[0] != self.adminUser:
                            raise RuntimeError(f"Schema is owned by {schemaOwner[0]!r}, not {self.adminUser!r}.")

                settingPassword = role is None or resetApplicationPassword

                if settingPassword:
                    # Rebuilding a missing role may reuse its saved password.
                    # An explicit reset instead requires a new choice.
                    if not resetApplicationPassword:
                        applicationPassword = self._readSavedPassword(self.databaseUser, local=True)

                    if applicationPassword is None:
                        applicationPassword = self._askPassword(f"Choose PostgreSQL application password for {self.databaseUser}: ", confirm=True)

                    if applicationPassword is None:
                        return False

                if role is None:
                    statement = sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS PASSWORD {}").format(sql.Identifier(self.databaseUser), sql.Literal(applicationPassword))
                    connection.execute(statement)

                elif resetApplicationPassword:
                    statement = sql.SQL("ALTER ROLE {} PASSWORD {}").format(sql.Identifier(self.databaseUser), sql.Literal(applicationPassword))
                    connection.execute(statement)

                if owner is None:
                    connection.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(sql.Identifier(self.databaseName), sql.Identifier(self.adminUser)))

                connection.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(self.databaseName), sql.Identifier(self.databaseUser)))

            with self._localConnect(database=self.databaseName) as connection:
                if connection is None:
                    return False

                with connection.transaction():
                    owner = connection.execute("SELECT pg_get_userbyid(nspowner) FROM pg_namespace WHERE nspname = %s", (self.databaseSchema,)).fetchone()

                    if owner is None:
                        connection.execute(sql.SQL("CREATE SCHEMA {} AUTHORIZATION {}").format(sql.Identifier(self.databaseSchema), sql.Identifier(self.adminUser)))
                    elif owner[0] != self.adminUser:
                        raise RuntimeError(f"Schema is owned by {owner[0]!r}, not {self.adminUser!r}.")

                    connection.execute(sql.SQL("REVOKE CREATE ON SCHEMA {} FROM PUBLIC").format(sql.Identifier(self.databaseSchema)))
                    connection.execute(sql.SQL("REVOKE CREATE ON SCHEMA {} FROM {}").format(sql.Identifier(self.databaseSchema), sql.Identifier(self.databaseUser)))
                    connection.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(sql.Identifier(self.databaseSchema), sql.Identifier(self.databaseUser)))
                    connection.execute(sql.SQL("ALTER ROLE {} IN DATABASE {} SET search_path = {}, pg_catalog").format(sql.Identifier(self.databaseUser), sql.Identifier(self.databaseName), sql.Identifier(self.databaseSchema)))

            # Verifies and saves a new password, or retrieves/retries an
            # existing one. No setup SQL is rerun on authentication failure.
            # The shared login can't be checked when it is turned off.
            if role is not None and not role[5]:
                pglMessages.message(f"The shared login {self.databaseUser} is turned off (Accounts in the database viewer), so it was not checked.")
            else:
                with self._localConnect(user=self.databaseUser, database=self.databaseName, password=applicationPassword) as connection:
                    if connection is None:
                        return False

        finally:
            applicationPassword = None

        pglMessages.message(f"Application account ready: {self.databaseUser}")
        pglMessages.message(f"Database ready: {self.databaseName}")
        pglMessages.message(f"Schema ready: {self.databaseSchema} (owner: {self.adminUser})")
        pglMessages.message("Application login verified.")
        return True

    def verify(self):
        """Verify the local server using saved credentials when available."""
        try:
            with self._localConnect(database="postgres") as connection:
                if connection is None:
                    return False

                version = connection.execute("SHOW server_version").fetchone()[0]

        except psycopg.OperationalError as error:
            pglMessages.warning(f"Could not verify local PostgreSQL: {error}", level=0)
            return False

        pglMessages.message(f"Verified PostgreSQL {version}")
        pglMessages.message(f"Verified data directory: {self.dataDirectory}")
        pglMessages.message(f"Verified endpoint: {self.postgresHost}:{self.postgresPort}")
        return True
    
    def inspectLocks(self, *, user=None, sslRootCert=None):
        """Return advisory-lock holders and blocked sessions in this database.

        Uses normal direct/SSH client access.
        Returns None on connection cancellation.

        A transaction's age or idle state does not establish abandonment.
        Query text and other-role visibility depend on PostgreSQL permissions.

        Does not cancel queries, terminate connections, or change data.
        """
        from psycopg.rows import dict_row

        statement = """
            SELECT
                a.pid,
                a.backend_start AS "backendStart",
                a.usename AS "databaseUser",
                a.application_name AS "clientIdentity",
                a.client_addr AS "clientAddress",
                a.state,
                clock_timestamp() - a.backend_start AS "connectionAge",
                clock_timestamp() - a.xact_start AS "transactionAge",
                clock_timestamp() - a.state_change AS "stateAge",
                CASE
                    WHEN a.state IN ('idle', 'idle in transaction', 'idle in transaction (aborted)')
                    THEN clock_timestamp() - a.state_change
                    ELSE NULL
                END AS "idleTime",
                a.wait_event_type AS "waitType",
                a.wait_event AS "waitEvent",
                pg_blocking_pids(a.pid) AS "blockingPIDs",
                (
                    SELECT count(*)
                    FROM pg_locks AS l
                    WHERE l.pid = a.pid
                      AND l.locktype = 'advisory'
                      AND l.granted
                ) AS "heldAdvisoryLocks",
                left(a.query, 1000) AS "lastQuery"
            FROM pg_stat_activity AS a
            WHERE a.datname = current_database()
              AND a.pid <> pg_backend_pid()
              AND (
                  EXISTS (
                      SELECT 1
                      FROM pg_locks AS l
                      WHERE l.pid = a.pid
                        AND l.locktype = 'advisory'
                  )
                  OR cardinality(pg_blocking_pids(a.pid)) > 0
              )
            ORDER BY a.xact_start NULLS LAST, a.pid
        """

        with self.connect(user=user, sslRootCert=sslRootCert) as connection:
            if connection is None:
                return None

            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(statement)
                return cursor.fetchall()
            
    def terminateLockOwner(self, pid, backendStart, *, sslRootCert=None):
        """Administratively terminate a confirmed abandoned advisory-lock owner.

        Uses the configured administrator role over normal client transport.
        Requires PID plus backendStart from inspectLocks() and typed confirmation.

        Refuses an owner with currently blocked followers. Resolve abandoned
        waiting saves first; otherwise releasing the owner could start them.

        Terminates the whole connection, not just one lock. Its uncommitted
        transaction rolls back. Payload files are not removed.

        Returns True for confirmed termination, False for refusal/cancellation,
        or None for administrator connection cancellation.

        PostgreSQL permissions remain authoritative. This method's admin-only
        interface does not revoke PostgreSQL's ability for a role to signal
        its own other sessions through direct SQL.
        """
        from datetime import datetime
        from pprint import pformat

        from psycopg.rows import dict_row

        if type(pid) is not int or pid <= 0:
            raise ValueError("pid must be a positive integer.")

        if not isinstance(backendStart, datetime) or backendStart.tzinfo is None:
            raise ValueError("backendStart must be the timezone-aware value returned by inspectLocks().")

        statement = """
            SELECT
                a.pid,
                a.backend_start AS "backendStart",
                a.usename AS "databaseUser",
                a.application_name AS "clientIdentity",
                a.state,
                clock_timestamp() - a.xact_start AS "transactionAge",
                clock_timestamp() - a.state_change AS "stateAge",
                left(a.query, 1000) AS "lastQuery",
                ARRAY(
                    SELECT follower.pid
                    FROM pg_stat_activity AS follower
                    WHERE a.pid = ANY(pg_blocking_pids(follower.pid))
                    ORDER BY follower.pid
                ) AS "waitingPIDs"
            FROM pg_stat_activity AS a
            WHERE a.pid = %s
              AND a.backend_start = %s
              AND a.datname = current_database()
              AND a.pid <> pg_backend_pid()
              AND EXISTS (
                  SELECT 1
                  FROM pg_locks AS l
                  WHERE l.pid = a.pid
                    AND l.locktype = 'advisory'
                    AND l.granted
              )
        """

        with self.connect(user=self.adminUser, sslRootCert=sslRootCert) as connection:
            if connection is None:
                return None

            if connection.execute("SELECT current_user").fetchone() != (self.adminUser,):
                raise PermissionError("Lock-owner termination requires the configured administrator account.")

            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(statement, (pid, backendStart))
                owner = cursor.fetchone()

            if owner is None:
                pglMessages.warning("That exact connection no longer holds an advisory lock in this database. Nothing was terminated.", level=0)
                return False

            pglMessages.message(pformat(owner, sort_dicts=False), wrapText=False)

            if owner["waitingPIDs"]:
                pglMessages.warning(f"Refusing to terminate this owner while sessions {owner['waitingPIDs']} are queued behind it. Cancel confirmed abandoned waiting saves first, then inspect again.", level=2)
                return False

            pglMessages.warning("Only continue if this connection belongs to an abandoned operation. A database-idle connection may still be uploading files. Termination rolls back uncommitted SQL but does not remove uploaded files.", level=2)
            expected = f"terminate {pid}"

            try:
                response = input(f"Type '{expected}' to terminate this connection; anything else cancels: ")
            except (KeyboardInterrupt, EOFError, OSError):
                pglMessages.message("Termination cancelled.")
                return False

            if response.strip() != expected:
                pglMessages.message("Termination cancelled.")
                return False

            # Fresh autocommit query after confirmation: no diagnostic snapshot
            # or transaction is kept open while waiting for user input.
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(statement, (pid, backendStart))
                current = cursor.fetchone()

            if current is None:
                pglMessages.warning("The connection is gone or no longer holds an advisory lock. Nothing was terminated.", level=0)
                return False

            if current["waitingPIDs"]:
                pglMessages.warning(f"New waiting sessions appeared: {current['waitingPIDs']}. Nothing was terminated; inspect again.", level=2)
                return False

            result = connection.execute(
                """
                SELECT pg_terminate_backend(a.pid, 5000)
                FROM pg_stat_activity AS a
                WHERE a.pid = %s
                  AND a.backend_start = %s
                  AND a.datname = current_database()
                  AND a.pid <> pg_backend_pid()
                  AND EXISTS (
                      SELECT 1
                      FROM pg_locks AS l
                      WHERE l.pid = a.pid
                        AND l.locktype = 'advisory'
                        AND l.granted
                  )
                  AND NOT EXISTS (
                      SELECT 1
                      FROM pg_stat_activity AS follower
                      WHERE a.pid = ANY(pg_blocking_pids(follower.pid))
                  )
                """,
                (pid, backendStart),
            ).fetchone()

        if result is None:
            pglMessages.warning("The termination conditions changed. Nothing was terminated; inspect again.", level=0)
            return False

        if not result[0]:
            pglMessages.warning("Termination was not confirmed. Inspect PostgreSQL activity before retrying.", level=2)
            return False

        pglMessages.message(f"Connection {pid} terminated. Its transaction locks are released; uploaded payload files were not removed.")
        return True
    
    @staticmethod
    def validateTimeouts(*, lockTimeoutSeconds, ioTimeoutSeconds, connectTimeoutSeconds):
        """Validate runtime timeout values without opening connections."""
        import math

        if isinstance(lockTimeoutSeconds, bool) or not isinstance(lockTimeoutSeconds, (int, float)) or not math.isfinite(lockTimeoutSeconds) or lockTimeoutSeconds <= 0:
            raise ValueError("lockTimeoutSeconds must be a finite positive number.")

        if type(ioTimeoutSeconds) is not int or ioTimeoutSeconds <= 0:
            raise ValueError("ioTimeoutSeconds must be a positive integer.")

        if type(connectTimeoutSeconds) is not int or connectTimeoutSeconds < 2:
            raise ValueError("connectTimeoutSeconds must be an integer of at least 2 seconds.")
        
    def withTimeouts(self, *, lockTimeoutSeconds=None, ioTimeoutSeconds=None, connectTimeoutSeconds=None):
        """Return an independent configuration copy with runtime timeouts.

        None preserves this object's effective timeout.
        Copies configuration and remote-discovery status, not connections.

        Overrides are ordinary private attributes, not serialized traits.
        The original object and its saved configuration remain unchanged.
        """
        lockTimeoutSeconds = self.lockTimeoutSeconds if lockTimeoutSeconds is None else lockTimeoutSeconds
        ioTimeoutSeconds = self.ioTimeoutSeconds if ioTimeoutSeconds is None else ioTimeoutSeconds
        connectTimeoutSeconds = self.connectTimeoutSeconds if connectTimeoutSeconds is None else connectTimeoutSeconds

        self.validateTimeouts(lockTimeoutSeconds=lockTimeoutSeconds, ioTimeoutSeconds=ioTimeoutSeconds, connectTimeoutSeconds=connectTimeoutSeconds)

        copied = type(self).fromJSONdict(self.toJSONdict())
        copied._configurationLoadedRemotely = getattr(self, "_configurationLoadedRemotely", False)
        copied._loginUser = getattr(self, "_loginUser", "")
        copied._stanfordSignIn = getattr(self, "_stanfordSignIn", False)
        copied._settingsName = getattr(self, "_settingsName", None)
        copied._lockTimeoutSeconds = float(lockTimeoutSeconds)
        copied._ioTimeoutSeconds = ioTimeoutSeconds
        copied._connectTimeoutSeconds = connectTimeoutSeconds
        return copied
    
    def acquireTableShareLock(self, connection, tableName, *, description="dataset dependency lock", progress=None, pollSeconds=0.25):
        """Acquire a SHARE table lock with bounded contention waiting.

        Uses this configuration's schema and lockTimeoutSeconds.
        Requires an active explicit transaction.

        Each NOWAIT attempt uses a savepoint. Successful acquisition remains
        held until the outer transaction ends.

        Initial contention reports conflicting granted relation-lock holders.
        Diagnostics are snapshots, not proof of abandonment, and do not cache
        targets for termination.

        Does not change session-wide SQL timeout settings.
        The deadline bounds retries, not network stalls within SQL requests.
        """
        import math
        import time

        from psycopg.pq import TransactionStatus
        from psycopg.rows import dict_row

        from .pglDatabase import pglDatabase

        if not isinstance(tableName, str) or not tableName or "\x00" in tableName:
            raise ValueError("tableName must be a nonempty string without NUL.")

        if isinstance(pollSeconds, bool) or not isinstance(pollSeconds, (int, float)) or not math.isfinite(pollSeconds) or pollSeconds <= 0:
            raise ValueError("pollSeconds must be a finite positive number.")

        if connection.info.transaction_status != TransactionStatus.INTRANS:
            raise RuntimeError("acquireTableShareLock() requires an active explicit transaction.")

        timeoutSeconds = self.lockTimeoutSeconds
        table = sql.Identifier(self.databaseSchema, tableName)
        statement = sql.SQL("LOCK TABLE {} IN SHARE MODE NOWAIT").format(table)
        started = time.monotonic()
        deadline = started + timeoutSeconds
        reportedWait = False

        def reportOwners():
            """Describe granted relation locks conflicting with SHARE."""
            diagnostic = """
                SELECT DISTINCT
                    a.pid,
                    a.backend_start AS "backendStart",
                    a.usename AS "databaseUser",
                    a.application_name AS "clientIdentity",
                    a.state,
                    clock_timestamp() - a.backend_start AS "connectionAge",
                    clock_timestamp() - a.xact_start AS "transactionAge",
                    clock_timestamp() - a.state_change AS "stateAge",
                    a.wait_event_type AS "waitType",
                    a.wait_event AS "waitEvent",
                    pg_blocking_pids(a.pid) AS "blockingPIDs",
                    (
                        SELECT count(*)
                        FROM pg_locks AS held
                        WHERE held.pid = a.pid
                          AND held.locktype = 'advisory'
                          AND held.granted
                    ) AS "heldAdvisoryLocks",
                    l.mode AS "tableLockMode"
                FROM pg_locks AS l
                JOIN pg_stat_activity AS a ON a.pid = l.pid
                JOIN pg_class AS c ON c.oid = l.relation
                JOIN pg_namespace AS n ON n.oid = c.relnamespace
                WHERE l.locktype = 'relation'
                  AND l.database = (SELECT oid FROM pg_database WHERE datname = current_database())
                  AND n.nspname = %s
                  AND c.relname = %s
                  AND l.granted
                  AND l.mode IN (
                      'RowExclusiveLock',
                      'ShareUpdateExclusiveLock',
                      'ShareRowExclusiveLock',
                      'ExclusiveLock',
                      'AccessExclusiveLock'
                  )
                  AND a.pid <> pg_backend_pid()
                ORDER BY a.pid
            """

            try:
                with connection.transaction():
                    with connection.cursor(row_factory=dict_row) as cursor:
                        cursor.execute(diagnostic, (self.databaseSchema, tableName))
                        records = cursor.fetchall()
            except Exception as error:
                pglMessages.warning(f"Could not inspect dependency-lock holders ({type(error).__name__}).", level=0)
                return

            if not records:
                pglMessages.message("No conflicting granted holder is currently visible; the lock may have changed or be blocked behind a queued request.")
                return

            for record in records:
                pglMessages.message(f"Table-lock holder: {pglDatabase._formatPostgresLock(record)} | table lock: {record['tableLockMode']}", wrapText=False)

        # what is waited for, and who holds it, for the status while it lasts
        reportWait = self.lockWaitReporter(connection, description, schema=self.databaseSchema, progress=progress, tables=[tableName])

        while True:
            if reportedWait and time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out after {timeoutSeconds:g} s waiting for {description}.")

            try:
                with connection.transaction():
                    connection.execute(statement)
            except psycopg.errors.LockNotAvailable:
                if not reportedWait:
                    reportedWait = True

                    if progress is not None:
                        progress(None, f"Waiting for {description} (timeout {timeoutSeconds:g} s)")

                    pglMessages.message(f"Waiting for {description} (timeout: {timeoutSeconds:g} s)...")
                    reportOwners()

                reportWait()

                remaining = deadline - time.monotonic()

                if remaining > 0:
                    time.sleep(min(pollSeconds, remaining))
            else:
                if reportedWait:
                    pglMessages.message(f"Acquired {description} after {time.monotonic() - started:.1f} s.")

                return

    # =====================================================================
    # Waiting for locks: brief, bounded, and said so while it lasts
    # =====================================================================
    @staticmethod
    def _formatWait(seconds):
        """A wait or age in words for a status: 12 s, 4 min, 3 h 57 min."""
        seconds = max(0, int(seconds))
        if seconds < 60: return f"{seconds} s"
        if seconds < 3600: return f"{seconds // 60} min"
        return f"{seconds // 3600} h {seconds % 3600 // 60} min"

    # =====================================================================
    @classmethod
    def describeLockHolders(cls, connection, *, schema=None, tables=None, advisoryName=None, advisoryKey=None):
        """Who holds what this connection waits for, as a phrase for a status, e.g. "action run 7 on Clunker-3.local (in a
        transaction for 3 h 57 min)", or None if no holder is visible. tables: the tables (names in this schema) waited for;
        advisoryName or advisoryKey: an advisory lock's name (acquireTransactionLock) or bigint key; none of these: the oldest other open transaction in this
        database. schema: the PGL schema (its action_runs name the runs; None: the first schema that has them). Runs in a savepoint, so a failed lookup never disturbs the caller's transaction."""
        from psycopg.rows import tuple_row
        columns = "a.pid, a.application_name, extract(epoch FROM clock_timestamp() - a.xact_start)"
        if tables:
            statement, parameters = f"""
                SELECT DISTINCT {columns}, a.xact_start FROM pg_locks AS l JOIN pg_stat_activity AS a ON a.pid = l.pid
                JOIN pg_class AS c ON c.oid = l.relation JOIN pg_namespace AS n ON n.oid = c.relnamespace
                WHERE l.locktype = 'relation' AND l.granted AND l.pid <> pg_backend_pid() AND n.nspname = %s AND c.relname = ANY(%s)
                ORDER BY a.xact_start NULLS LAST""", (schema, list(tables))
        elif advisoryName is not None or advisoryKey is not None:
            statement, parameters = f"""
                SELECT DISTINCT {columns}, a.xact_start FROM pg_locks AS l JOIN pg_stat_activity AS a ON a.pid = l.pid
                CROSS JOIN (SELECT {'hashtextextended(%s, 0)' if advisoryName is not None else '%s::bigint'} AS lock_key) AS requested
                WHERE l.locktype = 'advisory' AND l.granted AND l.pid <> pg_backend_pid()
                  AND l.classid::bigint = ((requested.lock_key >> 32) & 4294967295::bigint) AND l.objid::bigint = (requested.lock_key & 4294967295::bigint)
                ORDER BY a.xact_start NULLS LAST""", (advisoryName if advisoryName is not None else advisoryKey,)
        else:
            statement, parameters = f"""
                SELECT {columns}, a.xact_start FROM pg_stat_activity AS a
                WHERE a.datname = current_database() AND a.pid <> pg_backend_pid() AND (a.xact_start IS NOT NULL OR a.state IS NULL)
                ORDER BY a.xact_start NULLS LAST""", ()
        try:
            with connection.transaction():
                with connection.cursor(row_factory=tuple_row) as cursor:
                    rows = cursor.execute(statement, parameters).fetchall()
                    if not rows: return None
                    pid, client, age, _ = rows[0]
                    # a pgl client names its host and process (connect): an action run, when that process is one
                    who = f"database process {pid}"
                    match = re.fullmatch(r"pgl:[^@]*@(.+):pid=([0-9]+)", client or "")
                    if match:
                        who = f"a pgl process on {match.group(1)} (pid {match.group(2)})"
                        try:
                            with connection.transaction():
                                runsSchema = schema or (cursor.execute("SELECT n.nspname FROM pg_class AS c JOIN pg_namespace AS n ON n.oid = c.relnamespace WHERE c.relname = 'action_runs' AND c.relkind = 'r' ORDER BY n.nspname LIMIT 1").fetchone() or [None])[0]
                                if runsSchema is None: raise psycopg.errors.UndefinedTable("no action runs")
                                runs = sql.Identifier(runsSchema, "action_runs")
                                run = cursor.execute(sql.SQL("SELECT run_id FROM {} WHERE state IN ('starting', 'running') AND host = %s AND pid = %s ORDER BY run_id DESC LIMIT 1").format(runs),
                                                     (match.group(1), int(match.group(2)))).fetchone()
                            if run is not None: who = f"action run {run[0]} on {match.group(1)}"
                        except psycopg.Error:
                            pass  # an older schema, or no permission to read runs
                    elif client:
                        who = f"{client} (database process {pid})"
                    if age is not None: who += f" (in a transaction for {cls._formatWait(age)})"
                    if len(rows) > 1: who += f" and {len(rows) - 1} other{'s' if len(rows) > 2 else ''}"
                    return who
        except psycopg.Error:
            return None

    # =====================================================================
    @classmethod
    def lockWaitReporter(cls, connection, description, *, schema=None, progress=None, tables=None, advisoryName=None, advisoryKey=None, intervalSeconds=1.0):
        """A function to call after each try that found a lock held: it says, at most once per intervalSeconds, what is
        waited for, who holds it and for how long so far ("Waiting for a database lock (checkpoint publication), held by
        action run 7 on Clunker-3.local (in a transaction for 3 h 57 min): 12 s so far"), to progress (a pglProgress) and to
        _pglStage (the viewer's status, a run's activity), so a status never names work that is still waiting to start."""
        from .pglProgress import _pglStage
        started = time.monotonic()
        state = {"next": started, "holder": None, "lookedUp": None}

        def report():
            now = time.monotonic()
            if now < state["next"]: return
            state["next"] = now + intervalSeconds
            # who holds it, looked up again every few seconds (holders change)
            if state["lookedUp"] is None or now - state["lookedUp"] >= 5 * intervalSeconds:
                state["holder"], state["lookedUp"] = cls.describeLockHolders(connection, schema=schema, tables=tables, advisoryName=advisoryName, advisoryKey=advisoryKey), now
            text = f"Waiting for a database lock ({description})" + (f", held by {state['holder']}" if state["holder"] else "") + f": {cls._formatWait(now - started)} so far"
            if progress is not None:
                try: progress(None, text)
                except Exception: pass  # a display problem must never stop the work
            _pglStage.report(text)
        return report

    # =====================================================================
    def lockTables(self, connection, tables, mode="EXCLUSIVE", *, description=None, timeoutSeconds=None, progress=None, pollSeconds=0.25):
        """Lock tables (names in this schema; views too) in mode for the rest of the caller's transaction, waiting at most
        timeoutSeconds (default lockTimeoutSeconds; math.inf: until they are free) while others hold them. Each try is NOWAIT
        in a savepoint, so a wait never queues later requests behind this one, and while it waits it says so, with who holds
        them (lockWaitReporter). Raises psycopg.errors.LockNotAvailable when the time is up."""
        from psycopg.pq import TransactionStatus
        if connection.info.transaction_status != TransactionStatus.INTRANS:
            raise RuntimeError("lockTables() requires an active explicit transaction.")
        if mode not in ("ACCESS SHARE", "ROW SHARE", "ROW EXCLUSIVE", "SHARE UPDATE EXCLUSIVE", "SHARE", "SHARE ROW EXCLUSIVE", "EXCLUSIVE", "ACCESS EXCLUSIVE"):
            raise ValueError(f"Unknown lock mode: {mode}")
        tables = list(tables)
        timeoutSeconds = self.lockTimeoutSeconds if timeoutSeconds is None else timeoutSeconds
        statement = sql.SQL("LOCK TABLE {} IN " + mode + " MODE NOWAIT").format(sql.SQL(", ").join(sql.Identifier(self.databaseSchema, name) for name in tables))
        report = self.lockWaitReporter(connection, description or f"{', '.join(tables)} tables", schema=self.databaseSchema, progress=progress, tables=tables)
        deadline = time.monotonic() + timeoutSeconds
        while True:
            try:
                with connection.transaction():
                    connection.execute(statement)
                return
            except psycopg.errors.LockNotAvailable:
                if time.monotonic() >= deadline: raise
                report()
                time.sleep(min(pollSeconds, max(0.0, deadline - time.monotonic())))
