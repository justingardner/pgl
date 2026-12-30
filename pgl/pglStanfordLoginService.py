"""
Signing in to a PGL database with Stanford (SUNet ID and Duo, in the browser).

Two halves, one on each side of the database's SSH tunnel:

pglStanfordLoginService runs on the database's server, as the account that
runs PostgreSQL there (on lagavulin: justin, kept running by launchd). It
listens only on that computer's loopback address, so it is reached through
the same SSH tunnel as the database. It holds the sign-in's Stanford client
secret and the database administrator's password, both in files only that
account can read. Given the code Stanford sends to the person's browser, it
asks Stanford who signed in, and makes a temporary PostgreSQL login for their
database account (pgl_stanford_sign_in, 0032_stanford_sign_in.sql), lasting
12 hours (pglAccounts.SIGN_IN_SECONDS).

pglStanfordSignIn runs in the person's PGL, for a database profile with
stanfordSignIn set: it opens Stanford's sign-in page in the browser (with
PKCE, RFC 7636, and a loopback redirect, RFC 8252), catches the code
Stanford sends back to this computer, hands it to the service through the
tunnel, and keeps the login it gets in the keychain until it expires.

Setting up the service (on the database's server, as its account):

    from pgl.pglStanfordLoginService import pglStanfordLoginService
    pglStanfordLoginService.configure(clientID="...", secretFile="~/Downloads/secret.txt", databasePath="~/pgl-database")
    pglStanfordLoginService.install()    # macOS: a LaunchAgent keeps it running
    pglStanfordLoginService.status()

Then turn sign-in on for the database (an admin: Accounts in the database
viewer, or pglAccounts.setStanfordSignIn(True)), and set stanfordSignIn in a
database profile's settings.
"""

import base64
import getpass
import hashlib
import http.server
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from .pglMessages import pglMessages

################################################################
# Shared settings
################################################################
# the service's port on the database server's loopback address
SERVICE_PORT = 8642
# the ports of this computer's loopback address Stanford may send the browser back to (each registered with Stanford as
# http://127.0.0.1:<port>/callback); the first free one is used
REDIRECT_PORTS = (8643, 8644, 8645)
REDIRECT_PATH = "/callback"
ISSUER = "https://login.stanford.edu"
# openid: who signed in; profile: SUNet ID (preferred_username) and name; email. Add eduperson_entitlement for workgroups.
SCOPES = "openid profile email"


# =====================================================================
def _base64url(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


# =====================================================================
def _isLoopbackURL(url):
    return urllib.parse.urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1")


################################################################
# The login service (on the database's server)
################################################################
class pglStanfordLoginService:
    """
    The login service, on the database's server: turns a Stanford sign-in
    into a temporary login for the person's database account.

    Its files are in directory (~/.pgl/stanfordLogin), readable only by the
    account it runs as: config.json (what configure() was given), secret
    (Stanford's client secret), adminPassword (the database administrator's
    password) and service.log (who signed in when; never secrets).
    """

    directory = Path("~/.pgl/stanfordLogin").expanduser()
    LAUNCH_AGENT_LABEL = "edu.stanford.pgl.stanfordLogin"
    # the longest request body accepted
    MAXIMUM_REQUEST_BYTES = 16384
    HTTP_TIMEOUT_SECONDS = 20

    # =====================================================================
    @classmethod
    def configure(cls, clientID, *, databasePath, secretFile=None, port=SERVICE_PORT, redirectPorts=REDIRECT_PORTS,
                  issuer=ISSUER, scopes=SCOPES, signInSeconds=None, adminPassword=None):
        """
        Set up the login service on the database's server, as the account
        that runs PostgreSQL there.

        clientID: the client ID Stanford gave the sign-in's registration (in
        SPDB). secretFile: a file holding its client secret, copied into the
        service's own files (readable only by this account) and best then
        deleted; None keeps the secret already set up, or asks for it.
        databasePath: the folder of the database's configuration (as in the
        database settings on this computer). redirectPorts: the ports
        registered with Stanford as http://127.0.0.1:<port>/callback.
        adminPassword: the database administrator's password; None uses the
        one saved in this computer's keychain, or asks for it. It is
        checked, then kept for the service.

        Returns True if set up, else False (with a warning).
        """
        from .pglPostgres import pglPostgres
        from .pglAccounts import pglAccounts

        if not isinstance(clientID, str) or not clientID.strip():
            pglMessages.warning("Give the client ID Stanford gave the sign-in's registration (in SPDB).")
            return False
        redirectPorts = [int(value) for value in redirectPorts]
        if not redirectPorts or any(not 1024 <= value <= 65535 for value in redirectPorts) or not 1024 <= int(port) <= 65535:
            pglMessages.warning("The service port and redirect ports must be between 1024 and 65535.")
            return False
        if not issuer.startswith("https://") and not _isLoopbackURL(issuer):
            pglMessages.warning(f"The issuer must be an https address, not {issuer!r}.")
            return False

        # the database: its configuration here, and the administrator's password, checked
        configurationFile = Path(databasePath).expanduser() / pglPostgres.CONFIGURATION_FILENAME
        try:
            postgres = pglPostgres.load(str(configurationFile))
        except (OSError, ValueError) as error:
            pglMessages.warning(f"Could not read the database configuration {configurationFile}: {error}")
            return False
        if adminPassword is None: adminPassword = postgres._readSavedPassword(postgres.adminUser, local=True)
        if adminPassword is None: adminPassword = postgres._askPassword(f"PostgreSQL password for the administrator {postgres.adminUser}: ")
        if not adminPassword: return False
        try:
            with cls._adminConnection(postgres, adminPassword) as connection:
                connection.execute("SELECT 1")
        except Exception as error:
            pglMessages.warning(f"Could not log in to the database as its administrator {postgres.adminUser}: {error}")
            return False

        # the client secret
        secret = None
        if secretFile is not None:
            try: secret = Path(secretFile).expanduser().read_text(encoding="utf-8").strip()
            except OSError as error:
                pglMessages.warning(f"Could not read the client secret file: {error}")
                return False
        elif not (cls.directory / "secret").exists():
            secret = getpass.getpass("Stanford client secret (Enter to cancel): ").strip()
        if secret is not None and not secret:
            pglMessages.warning("No client secret was given.")
            return False

        config = dict(clientID=clientID.strip(), databasePath=str(Path(databasePath).expanduser()), port=int(port), redirectPorts=redirectPorts,
                      issuer=issuer.rstrip("/"), scopes=scopes, signInSeconds=int(signInSeconds or pglAccounts.SIGN_IN_SECONDS))
        cls._writePrivate("config.json", json.dumps(config, indent=2) + "\n")
        cls._writePrivate("adminPassword", adminPassword)
        if secret is not None: cls._writePrivate("secret", secret)
        pglMessages.message(f"The Stanford login service is set up in {cls.directory}." + (" Delete the secret file you gave it." if secretFile is not None else ""))
        return True

    # =====================================================================
    @classmethod
    def _writePrivate(cls, name, text):
        """Write one of the service's files, readable only by this account, replacing it whole."""
        cls.directory.mkdir(parents=True, exist_ok=True)
        cls.directory.chmod(0o700)
        path = cls.directory / name
        temporary = path.with_name(f".{name}.{os.getpid()}")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle: handle.write(text)
        os.replace(temporary, path)

    # =====================================================================
    @classmethod
    def _readConfig(cls):
        """The service's settings, secret and administrator password; raises RuntimeError if it is not set up."""
        try:
            config = json.loads((cls.directory / "config.json").read_text(encoding="utf-8"))
            secret = (cls.directory / "secret").read_text(encoding="utf-8").strip()
            adminPassword = (cls.directory / "adminPassword").read_text(encoding="utf-8")
        except (OSError, ValueError) as error:
            raise RuntimeError(f"The Stanford login service is not set up ({error}). Run pglStanfordLoginService.configure().") from error
        return config, secret, adminPassword

    # =====================================================================
    @staticmethod
    @contextmanager
    def _adminConnection(postgres, password):
        """A connection to the database as its administrator, on this computer, in a transaction."""
        # never prompts or touches the keychain: the service runs unattended
        connection = postgres._adminConnect(password, postgres.databaseName)
        try:
            with connection.transaction():
                yield connection
        finally:
            connection.close()

    ################################################################
    # Running the service
    ################################################################
    # =====================================================================
    @classmethod
    def serve(cls, *, ready=None, stop=None):
        """
        Run the service until stopped (launchd runs it so; see install).
        ready: an Event set once it listens. stop: an Event that stops it.
        """
        config, _, _ = cls._readConfig()
        server = http.server.ThreadingHTTPServer(("127.0.0.1", int(config["port"])), _pglStanfordLoginHandler)
        server.daemon_threads = True
        server.service = cls
        cls._log(f"listening on 127.0.0.1:{config['port']}")
        if ready is not None: ready.set()
        if stop is not None: threading.Thread(target=lambda: (stop.wait(), server.shutdown()), daemon=True).start()
        try:
            server.serve_forever(poll_interval=0.5)
        finally:
            server.server_close()
            cls._log("stopped")

    # =====================================================================
    @classmethod
    def _log(cls, text):
        """A line in the service's log: when, and what (never secrets or tokens)."""
        try:
            cls.directory.mkdir(parents=True, exist_ok=True)
            with open(cls.directory / "service.log", "a", encoding="utf-8") as handle:
                handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        except OSError:
            pass

    # =====================================================================
    @classmethod
    def publicConfig(cls):
        """What a person's PGL needs to start signing in (nothing secret)."""
        config, _, _ = cls._readConfig()
        provider = cls._provider(config["issuer"])
        return dict(clientID=config["clientID"], authorizationEndpoint=provider["authorization_endpoint"], scopes=config["scopes"],
                    redirectPorts=config["redirectPorts"], redirectPath=REDIRECT_PATH)

    # cached discovery documents: {issuer: (time read, document)}
    _providers = {}
    _providersLock = threading.Lock()

    # =====================================================================
    @classmethod
    def _provider(cls, issuer):
        """The issuer's OpenID Connect discovery document (cached for an hour)."""
        with cls._providersLock:
            cached = cls._providers.get(issuer)
            if cached is not None and time.monotonic() - cached[0] < 3600: return cached[1]
        document = cls._fetchJSON(urllib.request.Request(f"{issuer}/.well-known/openid-configuration"))
        if document.get("issuer", "").rstrip("/") != issuer:
            raise RuntimeError(f"The sign-in provider says it is {document.get('issuer')!r}, not {issuer!r}.")
        with cls._providersLock: cls._providers[issuer] = (time.monotonic(), document)
        return document

    # =====================================================================
    @classmethod
    def _fetchJSON(cls, request):
        """Send request (https, or loopback for tests) and read its JSON answer; RuntimeError says why it failed."""
        if not request.full_url.startswith("https://") and not _isLoopbackURL(request.full_url):
            raise RuntimeError(f"Will not send a sign-in request over plain http: {request.full_url}")
        try:
            with urllib.request.urlopen(request, timeout=cls.HTTP_TIMEOUT_SECONDS) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            try: answer = json.loads(error.read().decode("utf-8"))
            except ValueError: answer = {}
            detail = answer.get("error_description") or answer.get("error") or error.reason
            raise RuntimeError(f"The sign-in provider refused ({error.code}: {detail}).") from error
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise RuntimeError(f"Could not reach the sign-in provider: {error}") from error

    # =====================================================================
    @classmethod
    def signIn(cls, request):
        """
        Turn a person's Stanford sign-in into a login for their database
        account. request: code (what Stanford sent the browser), codeVerifier
        (its PKCE verifier), redirectURI, nonce, fromHost.

        Returns {login, password, account, created, expiresAt (seconds since
        1970)}. Raises PermissionError when the database refuses the person,
        RuntimeError for other failures; their text is for the person.
        """
        config, secret, adminPassword = cls._readConfig()
        code, verifier, redirectURI, nonce = (str(request.get(key) or "") for key in ("code", "codeVerifier", "redirectURI", "nonce"))
        if not code or not verifier or not nonce: raise RuntimeError("The sign-in request is incomplete.")
        allowed = {f"http://127.0.0.1:{port}{REDIRECT_PATH}" for port in config["redirectPorts"]}
        if redirectURI not in allowed: raise RuntimeError("The sign-in came back to an address not registered for it.")

        # who signed in, from Stanford's token endpoint (over TLS, with the client secret)
        provider = cls._provider(config["issuer"])
        body = urllib.parse.urlencode(dict(grant_type="authorization_code", code=code, redirect_uri=redirectURI, code_verifier=verifier)).encode("ascii")
        credentials = base64.b64encode(f"{urllib.parse.quote(config['clientID'], safe='')}:{urllib.parse.quote(secret, safe='')}".encode("utf-8")).decode("ascii")
        tokens = cls._fetchJSON(urllib.request.Request(provider["token_endpoint"], data=body, method="POST",
                                                       headers={"Authorization": f"Basic {credentials}", "Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}))
        claims = cls._claims(tokens, provider, config, nonce)
        person = cls._person(claims)

        # their login, made by the database
        from .pglPostgres import pglPostgres
        from .pglAccounts import pglAccounts
        from psycopg import sql
        import psycopg
        postgres = pglPostgres.load(str(Path(config["databasePath"]) / pglPostgres.CONFIGURATION_FILENAME))
        password = secrets.token_urlsafe(32)
        fromHost = str(request.get("fromHost") or "")[:200]
        try:
            with cls._adminConnection(postgres, adminPassword) as connection:
                verifierText = pglAccounts._verifier(connection, password, person["sunet"])
                result, expiresAt = connection.execute(sql.SQL("SELECT r, extract(epoch FROM (r->>'expiresAt')::timestamptz)::float8 FROM {}(%s, %s, %s, %s, %s, %s, %s) AS r").format(
                    sql.Identifier(postgres.databaseSchema, "pgl_stanford_sign_in")),
                    (person["sunet"], person["name"], person["email"], person["workgroups"], verifierText, int(config["signInSeconds"]), fromHost)).fetchone()
        except psycopg.errors.InsufficientPrivilege as error:
            cls._log(f"refused {person['sunet']} from {fromHost or '?'}: {pglAccounts._problem(error)}")
            raise PermissionError(pglAccounts._problem(error)) from error
        except psycopg.errors.UndefinedFunction as error:
            raise RuntimeError("The database cannot sign people in with Stanford yet: apply its pending migrations (Update schema in the database viewer).") from error
        except psycopg.Error as error:
            cls._log(f"failed for {person['sunet']}: {pglAccounts._problem(error)}")
            raise RuntimeError(f"The database could not sign you in: {pglAccounts._problem(error)}") from error
        cls._log(f"signed in {person['sunet']} as {result['login']} (account {result['account']}{', created' if result['created'] else ''}) from {fromHost or '?'}")
        return dict(login=result["login"], password=password, account=result["account"], created=bool(result["created"]), expiresAt=expiresAt)

    # =====================================================================
    @classmethod
    def _claims(cls, tokens, provider, config, nonce):
        """What the ID token (and the userinfo endpoint) say of who signed in, checked against this sign-in.

        The ID token came straight from the token endpoint over TLS, so its signature need not be checked
        (OpenID Connect Core 3.1.3.7); its issuer, audience, expiry and nonce are.
        """
        idToken = tokens.get("id_token")
        if not isinstance(idToken, str) or idToken.count(".") != 2: raise RuntimeError("The sign-in provider gave no ID token.")
        try:
            payload = idToken.split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as error:
            raise RuntimeError("The sign-in provider's ID token could not be read.") from error
        audience = claims.get("aud")
        audiences = audience if isinstance(audience, list) else [audience]
        if claims.get("iss", "").rstrip("/") != config["issuer"]: raise RuntimeError("The ID token is from another issuer.")
        if config["clientID"] not in audiences or claims.get("azp", config["clientID"]) != config["clientID"]: raise RuntimeError("The ID token is for another application.")
        if not isinstance(claims.get("exp"), (int, float)) or claims["exp"] < time.time() - 60: raise RuntimeError("The ID token has expired.")
        if not secrets.compare_digest(str(claims.get("nonce", "")), nonce): raise RuntimeError("The ID token is not for this sign-in.")
        # the userinfo endpoint can say more (e.g. workgroups), of the same person
        endpoint, accessToken = provider.get("userinfo_endpoint"), tokens.get("access_token")
        if endpoint and accessToken:
            try:
                more = cls._fetchJSON(urllib.request.Request(endpoint, headers={"Authorization": f"Bearer {accessToken}", "Accept": "application/json"}))
            except RuntimeError:
                more = {}
            if isinstance(more, dict) and more.get("sub") == claims.get("sub"):
                claims = {**more, **claims}
        return claims

    # =====================================================================
    @staticmethod
    def _person(claims):
        """The SUNet ID, name, email and workgroups the claims give."""
        email = str(claims.get("email") or "").strip()
        sunet = str(claims.get("preferred_username") or "").strip().lower()
        # the email Stanford gives is the SUNet ID's (eduPersonPrincipalName)
        if not sunet and email.lower().endswith("@stanford.edu"): sunet = email.rpartition("@")[0].lower()
        name = str(claims.get("name") or " ".join(str(claims.get(key) or "") for key in ("given_name", "family_name"))).strip()
        workgroups = []
        for key in ("groups", "eduPersonEntitlement", "eduperson_entitlement"):
            value = claims.get(key)
            if isinstance(value, str): value = [value]
            if isinstance(value, list): workgroups += [str(item).strip() for item in value if str(item).strip()]
        return dict(sunet=sunet, name=name, email=email, workgroups=sorted(set(workgroups)))

    ################################################################
    # Keeping the service running (macOS launchd)
    ################################################################
    # =====================================================================
    @classmethod
    def _launchAgentPath(cls):
        return Path("~/Library/LaunchAgents").expanduser() / f"{cls.LAUNCH_AGENT_LABEL}.plist"

    # =====================================================================
    @classmethod
    def install(cls):
        """
        Keep the service running for this account (macOS: a LaunchAgent,
        started now, at login, and again if it stops). Returns True if
        running, else False (with a warning).
        """
        import plistlib
        if sys.platform != "darwin":
            pglMessages.warning("install() keeps the service running with macOS launchd. Elsewhere run pglStanfordLoginService.serve() under the system's service manager.")
            return False
        try: cls._readConfig()
        except RuntimeError as error:
            pglMessages.warning(str(error))
            return False
        code = str(Path(__file__).resolve().parent.parent)
        program = f"import sys; sys.path.insert(0, {code!r}); from pgl.pglStanfordLoginService import pglStanfordLoginService; pglStanfordLoginService.serve()"
        info = dict(Label=cls.LAUNCH_AGENT_LABEL, ProgramArguments=[sys.executable, "-I", "-c", program], RunAtLoad=True, KeepAlive=True,
                    ThrottleInterval=30, StandardErrorPath=str(cls.directory / "service.err"), StandardOutPath=str(cls.directory / "service.err"))
        path = cls._launchAgentPath()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle: plistlib.dump(info, handle)
        domain = f"gui/{os.getuid()}"
        subprocess.run(["launchctl", "bootout", f"{domain}/{cls.LAUNCH_AGENT_LABEL}"], capture_output=True, check=False)
        result = subprocess.run(["launchctl", "bootstrap", domain, str(path)], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            pglMessages.warning(f"launchd could not start the service: {result.stderr.strip() or result.returncode}")
            return False
        pglMessages.message(f"The Stanford login service runs as {getpass.getuser()} ({path}).")
        return True

    # =====================================================================
    @classmethod
    def uninstall(cls):
        """Stop the service and stop keeping it running (its files stay)."""
        path = cls._launchAgentPath()
        subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{cls.LAUNCH_AGENT_LABEL}"], capture_output=True, check=False)
        if path.exists(): path.unlink()
        return True

    # =====================================================================
    @classmethod
    def status(cls):
        """Print whether the service is set up and answering, and return that (True or False)."""
        try: config, _, _ = cls._readConfig()
        except RuntimeError as error:
            pglMessages.print(str(error))
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{config['port']}/config", timeout=5) as response:
                answer = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError) as error:
            pglMessages.print(f"The Stanford login service is set up ({cls.directory}) but not answering on 127.0.0.1:{config['port']}: {error}")
            return False
        pglMessages.print(f"The Stanford login service answers on 127.0.0.1:{config['port']} (client {answer.get('clientID')}, issuer {config['issuer']}).")
        return True


# =====================================================================
class _pglStanfordLoginHandler(http.server.BaseHTTPRequestHandler):
    """The service's HTTP requests: GET /config, POST /sign-in (JSON both ways)."""

    server_version = "pglStanfordLogin"

    def log_message(self, format, *args):
        pass  # the service logs what matters itself (pglStanfordLoginService._log), never the requests' contents

    def answer(self, status, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/config": return self.answer(404, dict(error="Not found."))
        try: self.answer(200, self.server.service.publicConfig())
        except Exception as error:
            self.answer(503, dict(error=f"The login service cannot sign people in now: {error}"))

    def do_POST(self):
        if self.path != "/sign-in": return self.answer(404, dict(error="Not found."))
        service = self.server.service
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= service.MAXIMUM_REQUEST_BYTES: return self.answer(400, dict(error="The sign-in request is too long or empty."))
            request = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(request, dict): raise ValueError("not an object")
        except (ValueError, UnicodeDecodeError):
            return self.answer(400, dict(error="The sign-in request could not be read."))
        try:
            self.answer(200, service.signIn(request))
        except PermissionError as error:
            self.answer(403, dict(error=str(error)))
        except Exception as error:
            service._log(f"sign-in failed: {type(error).__name__}: {error}")
            self.answer(502, dict(error=str(error)))


################################################################
# Signing in (on the person's computer)
################################################################
class pglStanfordSignIn:
    """
    Signing in with Stanford from this computer, for a database profile with
    stanfordSignIn set: pglPostgres.connect logs in with the login a sign-in
    gives (login), signing in first when there is none. A sign-in is kept in
    the keychain until it expires.
    """

    # whether connecting may open the browser to sign in (the database viewer turns this off: it signs in when asked)
    interactive = True
    # the service's port on the database's server (pglStanfordLoginService's)
    servicePort = SERVICE_PORT
    # how long to wait for the person to finish signing in, in the browser
    timeoutSeconds = 300
    # a sign-in this close to its expiry is not used
    MARGIN_SECONDS = 120
    # the sign-ins of this process: {keychain service: record}
    _signIns = {}
    _lock = threading.Lock()
    # set to stop a sign-in waiting for the browser
    _cancel = threading.Event()

    # =====================================================================
    @staticmethod
    def _key(postgres):
        """Where postgres's sign-in is kept: (keychain service, name)."""
        return postgres._passwordStoreIdentity(user="pgl-stanford-sign-in")

    # =====================================================================
    @classmethod
    def cached(cls, postgres):
        """postgres's current sign-in, {login, password, account, expiresAt}, or None if there is none (or it is about to expire)."""
        service, name = cls._key(postgres)
        with cls._lock: record = cls._signIns.get(service)
        if record is None:
            store = postgres._passwordStore()
            try: text = store.get_password(service, name) if store is not None else None
            except Exception: text = None
            try: record = json.loads(text) if text else None
            except ValueError: record = None
        if not isinstance(record, dict) or not {"login", "password", "account", "expiresAt"} <= set(record): return None
        if record["expiresAt"] - cls.MARGIN_SECONDS < time.time():
            cls.forget(postgres)
            return None
        with cls._lock: cls._signIns[service] = record
        return record

    # =====================================================================
    @classmethod
    def forget(cls, postgres):
        """Forget postgres's sign-in here (it still works until it expires, unless ended: pglAccounts.signOut)."""
        service, name = cls._key(postgres)
        with cls._lock: cls._signIns.pop(service, None)
        store = postgres._passwordStore()
        try:
            if store is not None and store.get_password(service, name) is not None: store.delete_password(service, name)
        except Exception:
            pass

    # =====================================================================
    @classmethod
    def _remember(cls, postgres, record):
        service, name = cls._key(postgres)
        record = {key: record[key] for key in ("login", "password", "account", "expiresAt")}
        with cls._lock: cls._signIns[service] = record
        store = postgres._passwordStore()
        try:
            if store is not None: store.set_password(service, name, json.dumps(record))
        except Exception as error:
            pglMessages.warning(f"Signed in, but the sign-in could not be kept in the keychain ({type(error).__name__}); you sign in again next time.", level=0)

    # =====================================================================
    @classmethod
    def login(cls, postgres, *, again=False):
        """
        The login to connect to postgres with: the current sign-in, else a
        new one (opening the browser, if interactive). again: the current one
        was refused, so sign in again. Returns the sign-in record, or None
        (with a warning saying why).
        """
        if again: cls.forget(postgres)
        record = cls.cached(postgres)
        if record is not None: return record
        if not cls.interactive:
            pglMessages.warning("Not signed in: sign in with your SUNet ID (Sign in with SUNet ID in the database viewer).", level=0)
            return None
        return cls.signIn(postgres)

    # =====================================================================
    @classmethod
    def signIn(cls, postgres):
        """
        Sign in with Stanford for postgres's database now: opens Stanford's
        sign-in page in the browser, and waits (up to timeoutSeconds) for the
        person to finish there. Returns the sign-in record, {login, password,
        account, created, expiresAt}, or None (with a warning saying why).
        """
        cls._cancel.clear()
        try:
            with cls._serviceAddress(postgres) as address:
                config = cls._ask(address, "GET", "/config")
                # the browser comes back to this computer, on the first free port registered for it
                receiver = _pglSignInReceiver.open(config["redirectPorts"], config.get("redirectPath", REDIRECT_PATH))
                if receiver is None:
                    pglMessages.warning(f"Could not sign in: ports {', '.join(map(str, config['redirectPorts']))} of this computer are all in use (Stanford sends the browser back to one of them).")
                    return None
                with receiver:
                    verifier, state, nonce = secrets.token_urlsafe(48), secrets.token_urlsafe(24), secrets.token_urlsafe(24)
                    challenge = _base64url(hashlib.sha256(verifier.encode("ascii")).digest())
                    url = config["authorizationEndpoint"] + "?" + urllib.parse.urlencode(dict(
                        response_type="code", client_id=config["clientID"], redirect_uri=receiver.redirectURI, scope=config["scopes"],
                        state=state, nonce=nonce, code_challenge=challenge, code_challenge_method="S256"))
                    pglMessages.message(f"Sign in with your SUNet ID in your browser (if it did not open, go to {url}).")
                    cls._openBrowser(url)
                    answer = receiver.wait(state, cls.timeoutSeconds, cls._cancel)
                    if answer is None: return None
                    record = cls._ask(address, "POST", "/sign-in", dict(code=answer, codeVerifier=verifier, redirectURI=receiver.redirectURI, nonce=nonce, fromHost=socket.gethostname()))
        except _pglSignInRefused as error:
            pglMessages.warning(f"Could not sign in: {error}", level=0)
            return None
        except (OSError, RuntimeError, subprocess.SubprocessError, KeyError, ValueError) as error:
            pglMessages.warning(f"Could not sign in with your SUNet ID: {error}", level=0)
            return None
        cls._remember(postgres, record)
        pglMessages.message(f"Signed in with Stanford as {record['account']}" + (" (a new account)" if record.get("created") else "") + ".")
        return record

    # =====================================================================
    @classmethod
    def cancel(cls):
        """Stop a sign-in waiting for the browser (it returns None)."""
        cls._cancel.set()

    # =====================================================================
    @staticmethod
    def _openBrowser(url):
        import webbrowser
        try: webbrowser.open(url)
        except Exception:
            pass

    # =====================================================================
    @classmethod
    @contextmanager
    def _serviceAddress(cls, postgres):
        """The login service's address from here: through the database's SSH tunnel, or on this computer for a database here."""
        from .pglPostgres import pglPostgresTransport
        if postgres.connectionTransport == "ssh":
            with pglPostgresTransport.forwardedPort(postgres, cls.servicePort) as localPort:
                yield f"http://127.0.0.1:{localPort}"
        elif postgres.connectionHost in ("127.0.0.1", "localhost", "::1"):
            yield f"http://127.0.0.1:{cls.servicePort}"
        else:
            raise RuntimeError("Stanford sign-in reaches the database's login service through an SSH tunnel; this database is reached directly.")

    # =====================================================================
    @staticmethod
    def _ask(address, method, path, body=None):
        """A request to the login service; its JSON answer. _pglSignInRefused carries the service's reason."""
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(address + path, data=data, method=method, headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            try: reason = json.loads(error.read().decode("utf-8")).get("error")
            except ValueError: reason = None
            raise _pglSignInRefused(reason or f"the login service answered {error.code}") from error
        except OSError as error:
            # nothing listening (through the tunnel the connection is reset), or it went away
            raise RuntimeError(f"the database's login service is not answering ({getattr(error, 'reason', None) or error}); ask the database's admin to start it (pglStanfordLoginService.install())") from error


# =====================================================================
class _pglSignInRefused(Exception):
    """The login service (or Stanford, through it) refused the sign-in; its text says why, for the person."""


# =====================================================================
class _pglSignInReceiver:
    """The loopback address Stanford sends the browser back to, with the sign-in's code (RFC 8252)."""

    PAGE = ("<!doctype html><meta charset='utf-8'><title>PGL sign-in</title>"
            "<body style='font-family: -apple-system, sans-serif; margin: 4em; color: #222'><h2>{title}</h2><p>{text}</p></body>")

    def __init__(self, server, redirectURI):
        self.server, self.redirectURI = server, redirectURI
        self.result = None

    # =====================================================================
    @classmethod
    def open(cls, ports, path):
        """Listen on the first of ports free on this computer's loopback address; None if none is."""
        receiver = None
        for port in ports:
            try:
                server = http.server.HTTPServer(("127.0.0.1", int(port)), _pglSignInCallback)
            except OSError:
                continue
            receiver = cls(server, f"http://127.0.0.1:{port}{path}")
            server.receiver, server.path = receiver, path
            server.timeout = 0.25
            return receiver
        return receiver

    def __enter__(self): return self

    def __exit__(self, *exception):
        self.server.server_close()

    # =====================================================================
    def wait(self, state, timeoutSeconds, cancel):
        """The code Stanford sends back for this sign-in (state), or None (with a warning) if refused, cancelled or timed out."""
        deadline = time.monotonic() + timeoutSeconds
        while self.result is None:
            if cancel.is_set():
                pglMessages.warning("Signing in was cancelled.", level=0)
                return None
            if time.monotonic() > deadline:
                pglMessages.warning(f"Signing in was not finished in the browser within {timeoutSeconds // 60} minutes.", level=0)
                return None
            self.server.handle_request()
        query = self.result
        if not secrets.compare_digest(query.get("state", ""), state):
            pglMessages.warning("Could not sign in: the browser came back from another sign-in.", level=0)
            return None
        if "error" in query:
            pglMessages.warning(f"Stanford did not sign you in: {query.get('error_description') or query['error']}", level=0)
            return None
        return query.get("code") or None


# =====================================================================
class _pglSignInCallback(http.server.BaseHTTPRequestHandler):
    """The browser's request back to this computer, with the code (or why not)."""

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path != self.server.path:
            self.send_response(404)
            self.end_headers()
            return
        query = {key: values[0] for key, values in urllib.parse.parse_qs(url.query).items()}
        failed = "error" in query or "code" not in query
        title, text = (("Not signed in", "Stanford did not sign you in. You can close this window and try again in PGL.") if failed
                       else ("Signed in", "You can close this window and go back to PGL."))
        page = _pglSignInReceiver.PAGE.format(title=title, text=text).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)
        if self.server.receiver.result is None: self.server.receiver.result = query
