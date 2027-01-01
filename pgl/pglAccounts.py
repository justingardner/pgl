################################################################
#   filename: pglAccounts.py
#    purpose: Database accounts, groups, permissions, notes (QA flags among them) and session metadata edits
#         by: JLG
#       date: December 26, 2026
################################################################

###########
# Imports #
###########
import json
import secrets
from contextlib import contextmanager

import psycopg
from psycopg import sql

from .pglMessages import pglMessages


################################################################
# Roles: setting them up with the schema
################################################################
# The tables, functions and triggers are in database/migrations/0029_accounts.sql and
# 0030_session_qa.sql, which say how accounts work. Schema setup (pglDatabase._initDatabaseSchema,
# as the database administrator) runs prepareRoles after the migrations, then the table grants
# (pglDatabase._grantApplicationAccess, to the capability roles), then prepareAccounts.
class _pglAccountRoles:

    PERMISSIONS = ("view", "edit", "remove", "qa", "qaManage", "accounts")

    # the functions that run as <db>_accounts (SECURITY DEFINER), with their argument types
    DEFINER_FUNCTIONS = (
        ("pgl_account_of", "text"), ("pgl_account_user_id", ""), ("pgl_has_permission", "text"),
        ("pgl_require_permission", "text, text"), ("pgl_my_account", ""), ("pgl_note_seen", ""),
        ("pgl_sync_account_roles", ""), ("pgl_keep_own_accounts", ""),
        ("pgl_create_account", "text, text, text, text[], text"), ("pgl_update_account", "text, text, text"),
        ("pgl_set_account_password", "text, text"), ("pgl_change_my_password", "text"),
        ("pgl_set_account_enabled", "text, boolean"), ("pgl_set_account_groups", "text, text[]"),
        ("pgl_create_group", "text, text[], text"), ("pgl_set_group_permissions", "text, text[]"),
        ("pgl_delete_group", "text"), ("pgl_set_default_group", "text"),
        ("pgl_create_run_login", "bigint, text, integer"), ("pgl_end_run_login", ""),
        # notes, QA flags among them, and metadata edits (0035_session_metadata_and_notes.sql)
        ("pgl_add_session_note", "bigint, text, text, text"), ("pgl_edit_session_metadata", "bigint, jsonb, text"),
        # deleting notes (0037_session_note_deletions.sql)
        ("pgl_delete_session_note", "bigint, text"),
        # signing in with Stanford (0032_stanford_sign_in.sql)
        ("pgl_end_sign_in", ""), ("pgl_set_stanford_sign_in", "boolean, boolean, text[]"),
    )
    # functions that also run as <db>_accounts but that no login of the database may call: those 0032 wraps, and the login
    # service's (pglStanfordLoginService, as the database administrator, who is given it)
    INTERNAL_FUNCTIONS = (
        ("pgl_sync_account_roles_0029", ""), ("pgl_set_account_enabled_0029", "text, boolean"),
        ("pgl_stanford_sign_in", "text, text, text, text[], text, integer, text"),
    )

    # what the function owner may read and change itself
    OWNER_TABLES = (
        ("accounts", "SELECT, INSERT, UPDATE, DELETE"), ("account_groups", "SELECT, INSERT, UPDATE, DELETE"),
        ("account_group_members", "SELECT, INSERT, UPDATE, DELETE"), ("account_settings", "SELECT, UPDATE"),
        ("run_logins", "SELECT, INSERT, UPDATE, DELETE"), ("users", "SELECT, INSERT"), ("action_runs", "SELECT"),
        ("session", "SELECT, UPDATE (checkpoint_name)"), ("session_notes", "SELECT, INSERT"), ("session_metadata_edits", "SELECT, INSERT"),
        ("session_note_deletions", "SELECT, INSERT"),
        ("sign_in_logins", "SELECT, INSERT, UPDATE, DELETE"),
    )

    # =====================================================================
    @staticmethod
    def roleName(postgres, kind, item=None):
        """The role for kind ('login', 'accounts', 'can', 'group', 'user' or 'run') in this database, as pgl_role_name makes it."""
        return f"{postgres.databaseName}_{kind}" + ("" if item is None else f"_{item}")

    # =====================================================================
    @classmethod
    def accountRole(cls, postgres, account):
        """The PostgreSQL login of an account: the shared login is its own role (pgl_app), other accounts are <db>_user_<name>."""
        account = (account or "").strip()
        if not account or account == postgres.databaseUser: return postgres.databaseUser
        return cls.roleName(postgres, "user", account)

    # =====================================================================
    @classmethod
    def isAccountsRole(cls, postgres, role):
        """Whether role is one of this database's account roles that the shared login may be a member of (its login and group roles)."""
        group = cls.roleName(postgres, "group") + "_"
        return role == cls.roleName(postgres, "login") or (role.startswith(group) and role[len(group):].isdigit())

    # =====================================================================
    @classmethod
    def sharedLoginDisabled(cls, connection, postgres):
        """Whether an admin turned the shared login off (the database has accounts, and the shared login's is disabled)."""
        accounts = sql.Identifier(postgres.databaseSchema, "accounts")
        if connection.execute("SELECT to_regclass(%s)", (accounts.as_string(connection),)).fetchone()[0] is None: return False
        row = connection.execute(sql.SQL("SELECT disabled_at IS NOT NULL FROM {} WHERE shared").format(accounts)).fetchone()
        return bool(row and row[0])

    # =====================================================================
    @staticmethod
    def _isMember(connection, member, parent, *, admin=False):
        """Whether role member is a direct member of role parent (admin: with the admin option)."""
        found = connection.execute(
            "SELECT bool_or(membership.admin_option) FROM pg_auth_members AS membership JOIN pg_roles AS child ON child.oid = membership.member "
            "JOIN pg_roles AS granted ON granted.oid = membership.roleid WHERE child.rolname = %s AND granted.rolname = %s", (member, parent)).fetchone()[0]
        return found is True if admin else found is not None

    # =====================================================================
    @classmethod
    def prepareRoles(cls, connection, postgres):
        """Create the roles that are not per group or account, give the account functions to <db>_accounts, and let it manage
        the roles it needs to. Run as the database administrator after the migrations, in their transaction; repeatable."""
        if connection.info.server_version < 160000:
            raise RuntimeError(f"Accounts need PostgreSQL 16 or later; this server runs {connection.info.server_version // 10000}.")
        schema = sql.Identifier(postgres.databaseSchema)
        login, owner = cls.roleName(postgres, "login"), cls.roleName(postgres, "accounts")
        capabilities = {permission: cls.roleName(postgres, "can", permission.lower()) for permission in cls.PERMISSIONS}
        for role in [login, owner, *capabilities.values()]:
            if len(role.encode()) > 63: raise RuntimeError(f"The role name {role} is longer than PostgreSQL allows; use a shorter database name.")
            if connection.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone() is None:
                connection.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(sql.Identifier(role)))
        connection.execute(sql.SQL("ALTER ROLE {} NOLOGIN CREATEROLE").format(sql.Identifier(owner)))

        # every permission but view includes view; qaManage includes qa
        for permission, role in capabilities.items():
            if permission != "view" and not cls._isMember(connection, role, capabilities["view"]):
                connection.execute(sql.SQL("GRANT {} TO {}").format(sql.Identifier(capabilities["view"]), sql.Identifier(role)))
        if not cls._isMember(connection, capabilities["qaManage"], capabilities["qa"]):
            connection.execute(sql.SQL("GRANT {} TO {}").format(sql.Identifier(capabilities["qa"]), sql.Identifier(capabilities["qaManage"])))

        # the owner grants these to groups and accounts (and manages the shared login), without having their privileges itself
        for role in [login, *capabilities.values(), postgres.databaseUser]:
            if not cls._isMember(connection, owner, role, admin=True):
                connection.execute(sql.SQL("GRANT {} TO {} WITH ADMIN TRUE, INHERIT FALSE, SET FALSE").format(sql.Identifier(role), sql.Identifier(owner)))
        # to end a disabled account's connections
        if not cls._isMember(connection, owner, "pg_signal_backend"):
            connection.execute(sql.SQL("GRANT pg_signal_backend TO {}").format(sql.Identifier(owner)))

        connection.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(postgres.databaseName), sql.Identifier(login)))
        connection.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}, {}").format(schema, sql.Identifier(login), sql.Identifier(owner)))
        for table, privileges in cls.OWNER_TABLES:
            connection.execute(sql.SQL("GRANT {} ON TABLE {} TO {}").format(sql.SQL(privileges), sql.Identifier(postgres.databaseSchema, table), sql.Identifier(owner)))
        connection.execute(sql.SQL("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA {} TO {}").format(schema, sql.Identifier(owner)))

        for name, signature in cls.DEFINER_FUNCTIONS + cls.INTERNAL_FUNCTIONS:
            function = sql.SQL("{}({})").format(sql.Identifier(postgres.databaseSchema, name), sql.SQL(signature))
            connection.execute(sql.SQL("ALTER FUNCTION {} OWNER TO {}").format(function, sql.Identifier(owner)))
            connection.execute(sql.SQL("REVOKE ALL ON FUNCTION {} FROM PUBLIC").format(function))
            if (name, signature) in cls.DEFINER_FUNCTIONS: connection.execute(sql.SQL("GRANT EXECUTE ON FUNCTION {} TO {}").format(function, sql.Identifier(login)))
            else: connection.execute(sql.SQL("REVOKE EXECUTE ON FUNCTION {} FROM {}").format(function, sql.Identifier(login)))
        # the login service signs people in as the database administrator
        signIn = sql.SQL("{}(text, text, text, text[], text, integer, text)").format(sql.Identifier(postgres.databaseSchema, "pgl_stanford_sign_in"))
        connection.execute(sql.SQL("GRANT EXECUTE ON FUNCTION {} TO {}").format(signIn, sql.Identifier(postgres.adminUser)))

    # =====================================================================
    @classmethod
    def prepareAccounts(cls, connection, postgres):
        """Register the shared login as an account (first time: in Managers, as able as before accounts), then sync the roles."""
        accounts = sql.Identifier(postgres.databaseSchema, "accounts")
        if connection.execute(sql.SQL("SELECT 1 FROM {} WHERE shared").format(accounts)).fetchone() is None:
            connection.execute(sql.SQL("INSERT INTO {} (account_name, role_name, shared) VALUES (%s, %s, true)").format(accounts), (postgres.databaseUser, postgres.databaseUser))
            connection.execute(sql.SQL("INSERT INTO {} (account_name, group_id) SELECT %s, group_id FROM {} WHERE name = 'Managers'").format(
                sql.Identifier(postgres.databaseSchema, "account_group_members"), sql.Identifier(postgres.databaseSchema, "account_groups")), (postgres.databaseUser,))
        connection.execute(sql.SQL("SELECT {}()").format(sql.Identifier(postgres.databaseSchema, "pgl_sync_account_roles")))


################################################################
# Accounts, groups and QA: the public API on pglDatabase
################################################################
# pglDatabase inherits these. Changing accounts or groups needs the accounts permission; without it
# (e.g. before there is an admin) they offer to use the database administrator's login instead.
class pglAccounts:

    PERMISSIONS = _pglAccountRoles.PERMISSIONS
    # QA flags (notes with a QA state): firstPass (the first look), issue (a problem, said in its text), complete (the final sign-off)
    # and cleared (earlier flags no longer apply); their names in the database viewer, and the permission each needs
    QA_STATES = ("firstPass", "issue", "complete", "cleared")
    QA_LABELS = {"firstPass": "QA first pass", "issue": "QA issue", "complete": "QA complete", "cleared": "QA clear"}
    QA_PERMISSIONS = {"firstPass": "qa", "issue": "qa", "complete": "qaManage", "cleared": "qaManage"}
    # what each permission lets an account do, for lists and the Accounts page
    PERMISSION_DESCRIPTIONS = {
        "view": "Read sessions, datasets, pipelines, plans, studies and runs",
        "edit": "Save sessions, datasets, plans, studies and pipelines, enroll subjects in studies, and start runs",
        "remove": "Delete, restore or remove sessions and datasets, and delete pipelines, plans and studies",
        "qa": "Mark a session's QA done, or report an issue",
        "qaManage": "Pass a session's QA, or clear its flags",
        "accounts": "Create and change accounts and groups, and reset passwords",
    }
    # how long a run's login lasts (it ends with the run, sooner)
    RUN_LOGIN_SECONDS = 14 * 86400
    # letters and digits that are not easily mistaken for one another, for temporary passwords
    PASSWORD_LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"

    # =====================================================================
    # Helpers
    # =====================================================================
    @staticmethod
    def _temporaryPassword():
        """A password an admin passes on, e.g. k7wm-q2xp-9fhd (about 60 bits)."""
        letters = pglAccounts.PASSWORD_LETTERS
        return "-".join("".join(secrets.choice(letters) for _ in range(4)) for _ in range(3))

    # =====================================================================
    @staticmethod
    def _verifier(connection, password, role):
        """password as a SCRAM-SHA-256 verifier, made here so that the password itself never reaches the server."""
        return connection.pgconn.encrypt_password(password.encode("utf-8"), role.encode("utf-8"), b"scram-sha-256").decode("ascii")

    # =====================================================================
    @staticmethod
    def _problem(error):
        """What a database error says, with its hint."""
        diagnostic = getattr(error, "diag", None)
        primary = (diagnostic.message_primary if diagnostic is not None else None) or str(error).strip()
        hint = diagnostic.message_hint if diagnostic is not None else None
        return primary + ((f" {hint}" if primary.endswith((".", "!", "?")) else f". {hint}") if hint else "")

    # =====================================================================
    @classmethod
    def _function(cls, postgres, name):
        return sql.Identifier(postgres.databaseSchema, name)

    # =====================================================================
    @classmethod
    @contextmanager
    def _accountConnection(cls, postgres, *, sslRootCert=None, adminPassword=None):
        """A connection in a transaction: the logged-in account's, or with adminPassword the database administrator's. None if cancelled."""
        options = {} if adminPassword is None else dict(user=postgres.adminUser, password=adminPassword, rememberPassword=False)
        with postgres.connect(sslRootCert=sslRootCert, **options) as connection:
            if connection is None:
                yield None
                return
            with connection.transaction():
                yield connection

    # =====================================================================
    @classmethod
    def _askAdministratorPassword(cls, postgres, why):
        """The database administrator's saved password, or ask for it (in a terminal). None if cancelled."""
        overSSH = postgres.connectionTransport == "ssh"
        password = postgres._readSavedPassword(postgres.adminUser, local=not overSSH)
        if password is not None: pglMessages.message(f"{why}\nDoing it with the database administrator login ({postgres.adminUser}), whose password is saved here.")
        if password is None:
            pglMessages.message(f"{why}\nYou can do it with the database administrator login ({postgres.adminUser}) instead.")
            password = postgres._askPassword(f"PostgreSQL password for {postgres.adminUser}" + (f" on {postgres.sshHost}" if overSSH else "") + ": ")
        return password

    # =====================================================================
    @classmethod
    def _changeAccounts(cls, what, work, *, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        """Run work(connection, postgres) to change accounts or groups; what completes "Could not ...". Without the accounts permission
        it asks for the database administrator's password (askAdministrator) and does it with that login. Returns work's result,
        or None with a warning."""
        postgres = cls._printPostgres(postgres=postgres, settings=settings, settingsName=settingsName)
        if postgres is None: return None
        try:
            try:
                with cls._accountConnection(postgres, sslRootCert=sslRootCert, adminPassword=adminPassword) as connection:
                    if connection is None: return None
                    return work(connection, postgres)
            except psycopg.errors.InsufficientPrivilege as error:
                if adminPassword is not None or not askAdministrator: raise
                password = cls._askAdministratorPassword(postgres, cls._problem(error))
                if password is None: raise
                with cls._accountConnection(postgres, sslRootCert=sslRootCert, adminPassword=password) as connection:
                    if connection is None: return None
                    return work(connection, postgres)
        except psycopg.errors.UndefinedTable:
            pglMessages.warning(f"Could not {what}: this database has no accounts yet. Apply its pending migrations (Update schema in the database viewer, or pglDatabase.applyMigrations()) and try again.")
        except psycopg.Error as error:
            pglMessages.warning(f"Could not {what}. {cls._problem(error)}")
        except Exception as error:
            pglMessages.warning(f"Could not {what}. {error}")
        return None

    # =====================================================================
    @classmethod
    def _readAccountsTable(cls, what, query, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """Rows of a query of the account views (query takes the schema), or None with a warning."""
        postgres = cls._printPostgres(postgres=postgres, settings=settings, settingsName=settingsName)
        if postgres is None: return None
        try:
            with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
                if connection is None: return None
                cursor = connection.execute(query(postgres.databaseSchema))
                names = [column.name for column in cursor.description]
                return [dict(zip(names, row)) for row in cursor.fetchall()]
        except psycopg.errors.UndefinedTable:
            pglMessages.warning(f"Could not read the {what}: this database has no accounts yet. Apply its pending migrations (Update schema in the database viewer, or pglDatabase.applyMigrations()) and try again.")
        except psycopg.Error as error:
            pglMessages.warning(f"Could not read the {what}. {cls._problem(error)}")
        except Exception as error:
            pglMessages.warning(f"Could not read the {what}. {error}")
        return None

    # =====================================================================
    @classmethod
    def _checkNames(cls, names, what):
        """names as a list of nonempty strings (one string is one name); raises ValueError otherwise."""
        if names is None: return None
        if isinstance(names, str): names = [names]
        names = list(names)
        if not all(isinstance(name, str) and name.strip() for name in names): raise ValueError(f"{what} must be names (strings).")
        return [name.strip() for name in names]

    # =====================================================================
    # Accounts
    # =====================================================================
    @classmethod
    def getAccounts(cls, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        The database's accounts, the shared login (pgl_app) first.

        Returns:
            list of dict: name, displayName, email, shared (the shared login),
            enabled, disabledAt, groups, permissions (what its groups allow),
            mustChangePassword (an admin set its password and it has not
            chosen its own yet), createdAt, createdBy (the login that created
            it) and lastSeen. None if they could not be read (with a warning).

        Example:
            for account in pglDatabase.getAccounts(): print(account["name"], account["groups"])
        """
        rows = cls._readAccountsTable("accounts", lambda schema: sql.SQL(
            "SELECT account_name, display_name, email, shared, disabled_at, must_change_password, created_at, created_by, last_seen_at, groups, permissions "
            "FROM {} ORDER BY shared DESC, account_name").format(sql.Identifier(schema, "account_list")),
            settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)
        if rows is None: return None
        return [dict(name=row["account_name"], displayName=row["display_name"] or "", email=row["email"] or "", shared=row["shared"],
                     enabled=row["disabled_at"] is None, disabledAt=row["disabled_at"], groups=list(row["groups"]), permissions=list(row["permissions"]),
                     mustChangePassword=row["must_change_password"], createdAt=row["created_at"], createdBy=row["created_by"], lastSeen=row["last_seen_at"])
                for row in rows]

    # =====================================================================
    @classmethod
    def createAccount(cls, name, *, displayName=None, email=None, groups=None, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Create an account, with a temporary password to pass on to its owner,
        who is asked to choose their own when they first log in. Needs the
        accounts permission (or the database administrator's password, which
        it asks for: that is how the first admin is made).

        name is 1 to 30 lower-case letters, digits, dots, dashes or
        underscores, starting with a letter (a SUNet ID, for example). groups
        are the groups it joins (names); None joins the default group.

        To log in with it, its owner puts name in the account field of their
        database settings and the password in its password field.

        Returns:
            str: the temporary password, or None if the account was not
            created (with a warning)

        Example:
            password = pglDatabase.createAccount("jdoe", displayName="Jane Doe", email="jdoe@stanford.edu", groups=["Research assistants"])
        """
        return cls._createAccount(name, displayName=displayName, email=email, groups=groups, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def _createAccount(cls, name, *, displayName=None, email=None, groups=None, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        try:
            if not isinstance(name, str) or not name.strip(): raise ValueError("name must be the account's name, e.g. a SUNet ID.")
            groups = cls._checkNames(groups, "groups")
        except ValueError as error:
            pglMessages.warning(f"Could not create the account. {error}")
            return None
        name, password = name.strip(), cls._temporaryPassword()
        def work(connection, postgres):
            role = _pglAccountRoles.accountRole(postgres, name)
            connection.execute(sql.SQL("SELECT {}(%s, %s, %s, %s, %s)").format(cls._function(postgres, "pgl_create_account")),
                               (name, displayName, email, groups, cls._verifier(connection, password, role)))
            return password
        created = cls._changeAccounts(f"create the account {name!r}", work, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert, adminPassword=adminPassword, askAdministrator=askAdministrator)
        if created is not None: pglMessages.message(f"Created the account {name!r}. Its temporary password is {created}: pass it on; it is asked to choose its own when it first logs in.")
        return created

    # =====================================================================
    @classmethod
    def resetAccountPassword(cls, name, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Give an account a new temporary password (a reset): pass it on to its
        owner, who is asked to choose their own when they next log in. For the
        shared login (pgl_app) it is the new shared password, which everyone
        using it then needs. Needs the accounts permission.

        Returns:
            str: the new password, or None if it was not changed (with a warning)

        Example:
            password = pglDatabase.resetAccountPassword("jdoe")
        """
        return cls._resetAccountPassword(name, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def _resetAccountPassword(cls, name, *, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        password = cls._temporaryPassword()
        def work(connection, postgres):
            row = connection.execute(sql.SQL("SELECT role_name FROM {} WHERE account_name = %s").format(sql.Identifier(postgres.databaseSchema, "accounts")), (name,)).fetchone()
            role = row[0] if row is not None else _pglAccountRoles.accountRole(postgres, name)
            connection.execute(sql.SQL("SELECT {}(%s, %s)").format(cls._function(postgres, "pgl_set_account_password")), (name, cls._verifier(connection, password, role)))
            return password
        reset = cls._changeAccounts(f"reset the password of {name!r}", work, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert, adminPassword=adminPassword, askAdministrator=askAdministrator)
        if reset is not None: pglMessages.message(f"The password of {name!r} is now {reset}: pass it on.")
        return reset

    # =====================================================================
    @classmethod
    def disableAccount(cls, name, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Disable an account: it can no longer log in, and its open
        connections and the logins of its runs end at once. What it saved
        stays. Needs the accounts permission; an account cannot disable
        itself. setSharedLogin(False) disables the shared login.

        Returns:
            bool: True if it was disabled

        Example:
            pglDatabase.disableAccount("jdoe")
        """
        return cls._setAccountEnabled(name, False, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def enableAccount(cls, name, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Let a disabled account log in again. Needs the accounts permission.

        Returns:
            bool: True if it was enabled

        Example:
            pglDatabase.enableAccount("jdoe")
        """
        return cls._setAccountEnabled(name, True, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def setSharedLogin(cls, enabled, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Turn the database's shared login (pgl_app) on or off. Off, everyone
        logs in with their own account. Its groups say what it may do while
        it is on (Managers to start with). Needs the accounts permission.

        Returns:
            bool: True if it was changed

        Example:
            pglDatabase.setSharedLogin(False)
        """
        if type(enabled) is not bool:
            pglMessages.warning("enabled must be True or False, e.g. pglDatabase.setSharedLogin(False).")
            return False
        postgres = cls._printPostgres(postgres=postgres, settings=settings, settingsName=settingsName)
        if postgres is None: return False
        return cls._setAccountEnabled(postgres.databaseUser, enabled, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def _setAccountEnabled(cls, name, enabled, *, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        def work(connection, postgres):
            connection.execute(sql.SQL("SELECT {}(%s, %s)").format(cls._function(postgres, "pgl_set_account_enabled")), (name, enabled))
            return True
        done = cls._changeAccounts(f"{'enable' if enabled else 'disable'} the account {name!r}", work, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert, adminPassword=adminPassword, askAdministrator=askAdministrator)
        return bool(done)

    # =====================================================================
    @classmethod
    def setAccountGroups(cls, name, groups, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Set the groups an account is in (names; [] for none). Needs the
        accounts permission.

        Returns:
            bool: True if they were set

        Example:
            pglDatabase.setAccountGroups("jdoe", ["Research assistants"])
        """
        return cls._setAccountGroups(name, groups, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def _setAccountGroups(cls, name, groups, *, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        try: groups = cls._checkNames(groups if groups is not None else [], "groups")
        except ValueError as error:
            pglMessages.warning(f"Could not set the groups of {name!r}. {error}")
            return False
        def work(connection, postgres):
            connection.execute(sql.SQL("SELECT {}(%s, %s)").format(cls._function(postgres, "pgl_set_account_groups")), (name, groups))
            return True
        return bool(cls._changeAccounts(f"set the groups of {name!r}", work, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert, adminPassword=adminPassword, askAdministrator=askAdministrator))

    # =====================================================================
    @classmethod
    def _updateAccount(cls, name, *, displayName=None, email=None, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        """Change an account's display name and email (an admin, or the account itself)."""
        def work(connection, postgres):
            connection.execute(sql.SQL("SELECT {}(%s, %s, %s)").format(cls._function(postgres, "pgl_update_account")), (name, displayName, email))
            return True
        return bool(cls._changeAccounts(f"change the account {name!r}", work, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert, adminPassword=adminPassword, askAdministrator=askAdministrator))

    # =====================================================================
    @classmethod
    def changePassword(cls, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Choose a new password for the account you log in with (asked for
        twice), and save it in the keychain for next time. Do this after an
        admin gave you a temporary one. The shared login's password is
        changed by an admin (resetAccountPassword).

        Returns:
            bool: True if it was changed

        Example:
            pglDatabase.changePassword()
        """
        postgres = cls._printPostgres(postgres=postgres, settings=settings, settingsName=settingsName)
        if postgres is None: return False
        password = postgres._askPassword(f"New password for the account {postgres.loginUser}: ", confirm=True)
        if password is None: return False
        return cls._changePassword(password, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def _changePassword(cls, password, *, postgres, sslRootCert=None):
        """Set the logged-in account's password to password and save it in the keychain."""
        def work(connection, postgres):
            connection.execute(sql.SQL("SELECT {}(%s)").format(cls._function(postgres, "pgl_change_my_password")), (cls._verifier(connection, password, postgres.loginUser),))
            return True
        if not cls._changeAccounts("change the password", work, postgres=postgres, sslRootCert=sslRootCert, askAdministrator=False): return False
        from .pglPostgres import pglPostgres
        if postgres.loginUser in pglPostgres._suppliedPasswords: pglPostgres._suppliedPasswords[postgres.loginUser] = password
        if not postgres._saveVerifiedPassword(postgres.loginUser, password):
            pglMessages.warning("The password was changed, but it could not be saved in the keychain: enter it in the password field of your database settings.", level=1)
        return True

    # =====================================================================
    @classmethod
    def _myAccount(cls, connection, postgres):
        """The logged-in account (pgl_my_account) as a dict: name, displayName, email, shared, runLogin, groups, permissions and
        mustChangePassword; None for a login that is not an account (the database administrator) or a database without accounts."""
        try:
            with connection.transaction():
                row = connection.execute(sql.SQL("SELECT * FROM {}()").format(cls._function(postgres, "pgl_my_account"))).fetchone()
        except (psycopg.errors.UndefinedFunction, psycopg.errors.InsufficientPrivilege):
            return None
        if row is None: return None
        name, displayName, email, shared, runLogin, groups, permissions, mustChange = row
        return dict(name=name, displayName=displayName or "", email=email or "", shared=shared, runLogin=runLogin, groups=list(groups), permissions=list(permissions), mustChangePassword=mustChange)

    # =====================================================================
    @classmethod
    def _admins(cls, connection, postgres):
        """The database's admins (enabled accounts whose groups give the accounts permission), for who to ask: a list of dicts
        with name, displayName and email; None for a database without accounts. Any account may read them (account_list)."""
        try:
            with connection.transaction():
                rows = connection.execute(sql.SQL("SELECT account_name, display_name, email FROM {} WHERE 'accounts' = ANY (permissions) AND disabled_at IS NULL "
                                                  "AND NOT shared ORDER BY account_name").format(sql.Identifier(postgres.databaseSchema, "account_list"))).fetchall()
        except (psycopg.errors.UndefinedTable, psycopg.errors.InsufficientPrivilege):
            return None
        return [dict(name=name, displayName=displayName or "", email=email or "") for name, displayName, email in rows]

    # =====================================================================
    @classmethod
    def _noteSeen(cls, connection, postgres):
        """Record that the logged-in account is using the database (for the Accounts page's last seen); nothing on a database without accounts."""
        try:
            with connection.transaction():
                connection.execute(sql.SQL("SELECT {}()").format(cls._function(postgres, "pgl_note_seen")))
        except (psycopg.errors.UndefinedFunction, psycopg.errors.InsufficientPrivilege):
            pass

    # =====================================================================
    # Groups
    # =====================================================================
    @classmethod
    def getGroups(cls, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        The database's groups, and the permissions each gives its accounts.

        Permissions are view, edit, remove, qa, qaManage and accounts
        (pglDatabase.PERMISSION_DESCRIPTIONS says what each allows).

        Returns:
            list of dict: name, description, permissions, isDefault (the group
            new accounts join), members (account names) and createdAt. None if
            they could not be read (with a warning).

        Example:
            for group in pglDatabase.getGroups(): print(group["name"], group["permissions"])
        """
        rows = cls._readAccountsTable("groups", lambda schema: sql.SQL(
            "SELECT grouped.name, grouped.description, grouped.permissions, grouped.is_default, grouped.created_at, "
            "ARRAY(SELECT member.account_name FROM {} AS member WHERE member.group_id = grouped.group_id ORDER BY member.account_name) AS members "
            "FROM {} AS grouped ORDER BY grouped.group_id").format(sql.Identifier(schema, "account_group_members"), sql.Identifier(schema, "account_group_list")),
            settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)
        if rows is None: return None
        return [dict(name=row["name"], description=row["description"] or "", permissions=list(row["permissions"]), isDefault=row["is_default"],
                     members=list(row["members"]), createdAt=row["created_at"]) for row in rows]

    # =====================================================================
    @classmethod
    def createGroup(cls, name, permissions, *, description=None, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Create a group whose accounts have permissions (some of view, edit,
        remove, qa, qaManage and accounts). Needs the accounts permission.

        Returns:
            bool: True if it was created

        Example:
            pglDatabase.createGroup("Scanner operators", ["view", "edit"], description="Upload and run")
        """
        return cls._createGroup(name, permissions, description=description, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def _createGroup(cls, name, permissions, *, description=None, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        try: permissions = cls._checkPermissions(permissions)
        except ValueError as error:
            pglMessages.warning(f"Could not create the group {name!r}. {error}")
            return False
        def work(connection, postgres):
            connection.execute(sql.SQL("SELECT {}(%s, %s, %s)").format(cls._function(postgres, "pgl_create_group")), (name, permissions, description))
            return True
        return bool(cls._changeAccounts(f"create the group {name!r}", work, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert, adminPassword=adminPassword, askAdministrator=askAdministrator))

    # =====================================================================
    @classmethod
    def setGroupPermissions(cls, name, permissions, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Set what a group's accounts may do (some of view, edit, remove, qa,
        qaManage and accounts). Needs the accounts permission.

        Returns:
            bool: True if they were set

        Example:
            pglDatabase.setGroupPermissions("Research assistants", ["view", "edit", "qa"])
        """
        return cls._setGroupPermissions(name, permissions, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def _setGroupPermissions(cls, name, permissions, *, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        try: permissions = cls._checkPermissions(permissions)
        except ValueError as error:
            pglMessages.warning(f"Could not set the permissions of {name!r}. {error}")
            return False
        def work(connection, postgres):
            connection.execute(sql.SQL("SELECT {}(%s, %s)").format(cls._function(postgres, "pgl_set_group_permissions")), (name, permissions))
            return True
        return bool(cls._changeAccounts(f"set the permissions of {name!r}", work, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert, adminPassword=adminPassword, askAdministrator=askAdministrator))

    # =====================================================================
    @classmethod
    def deleteGroup(cls, name, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Delete a group; its accounts leave it. The group new accounts join
        cannot be deleted. Needs the accounts permission.

        Returns:
            bool: True if it was deleted

        Example:
            pglDatabase.deleteGroup("Scanner operators")
        """
        return cls._deleteGroup(name, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def _deleteGroup(cls, name, *, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        def work(connection, postgres):
            connection.execute(sql.SQL("SELECT {}(%s)").format(cls._function(postgres, "pgl_delete_group")), (name,))
            return True
        return bool(cls._changeAccounts(f"delete the group {name!r}", work, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert, adminPassword=adminPassword, askAdministrator=askAdministrator))

    # =====================================================================
    @classmethod
    def _setDefaultGroup(cls, name, *, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        """Choose the group new accounts join."""
        def work(connection, postgres):
            connection.execute(sql.SQL("SELECT {}(%s)").format(cls._function(postgres, "pgl_set_default_group")), (name,))
            return True
        return bool(cls._changeAccounts(f"make {name!r} the group new accounts join", work, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert, adminPassword=adminPassword, askAdministrator=askAdministrator))

    # =====================================================================
    @classmethod
    def _checkPermissions(cls, permissions):
        """permissions as a list in the usual order; raises ValueError for one that is not a permission."""
        permissions = cls._checkNames(permissions if permissions is not None else [], "permissions")
        unknown = [permission for permission in permissions if permission not in cls.PERMISSIONS]
        if unknown: raise ValueError(f"Unknown permission {', '.join(map(repr, unknown))}; permissions are {', '.join(cls.PERMISSIONS)}.")
        return [permission for permission in cls.PERMISSIONS if permission in permissions]

    # =====================================================================
    # Run logins (pglActionRunner)
    # =====================================================================
    @classmethod
    def _createRunLogin(cls, postgres, runID, *, sslRootCert=None, validSeconds=None):
        """A temporary login for pipeline run runID, acting as the logged-in account: (login, password). None (with no warning)
        on a database without accounts, whose runs are handed the password of whoever started them instead. Raises on other errors."""
        password = secrets.token_urlsafe(24)
        try:
            with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
                if connection is None: raise RuntimeError("The database login was cancelled.")
                role = connection.execute(sql.SQL("SELECT {}(%s, %s, %s)").format(cls._function(postgres, "pgl_create_run_login")),
                                          (runID, cls._verifier(connection, password, _pglAccountRoles.roleName(postgres, "run", runID)), int(validSeconds or cls.RUN_LOGIN_SECONDS))).fetchone()[0]
        except psycopg.errors.UndefinedFunction:
            return None
        except psycopg.Error as error:
            raise RuntimeError(f"Could not make a login for the run. {cls._problem(error)}") from error
        return role, password

    # =====================================================================
    @classmethod
    def _endRunLogin(cls, postgres, *, sslRootCert=None):
        """Called by a run when it ends: its login is removed. Nothing for a login that is not a run's."""
        try:
            with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
                if connection is not None: connection.execute(sql.SQL("SELECT {}()").format(cls._function(postgres, "pgl_end_run_login")))
        except psycopg.Error:
            pass

    # =====================================================================
    # Signing in with Stanford (pglStanfordLoginService.py; 0032_stanford_sign_in.sql)
    # =====================================================================
    # how long a sign-in lasts before signing in again
    SIGN_IN_SECONDS = 12 * 3600

    # =====================================================================
    @classmethod
    def getStanfordSignIn(cls, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        How people sign in with Stanford to the database.

        Returns:
            dict: enabled (whether Stanford sign-in is on), createAccounts
            (whether a first sign-in creates the account, in the group new
            accounts join), and workgroups (the Stanford workgroups a person
            must be in; empty: anyone with a SUNet ID). None if they could not
            be read (with a warning).
        """
        rows = cls._readAccountsTable("sign-in settings", lambda schema: sql.SQL("SELECT stanford_sign_in, stanford_create_accounts, stanford_workgroups FROM {}").format(sql.Identifier(schema, "sign_in_settings")),
                                      settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)
        if not rows: return None
        return dict(enabled=rows[0]["stanford_sign_in"], createAccounts=rows[0]["stanford_create_accounts"], workgroups=list(rows[0]["stanford_workgroups"]))

    # =====================================================================
    @classmethod
    def setStanfordSignIn(cls, enabled, *, createAccounts=True, workgroups=None, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Turn signing in with Stanford on or off for the database (needs the
        accounts permission).

        With it on, a database profile with stanfordSignIn set signs in at
        Stanford in the browser (SUNet ID and Duo) instead of using a
        password; the database's login service (pglStanfordLoginService)
        turns that into a login for the person's account lasting 12 hours.
        The account is the one linked to their SUNet ID, else the one named
        by it. createAccounts: a first sign-in creates the account, in the
        group new accounts join, with the name and email Stanford gives
        (admins raise its permissions). workgroups: the Stanford workgroups
        a person must be in to sign in (None or empty: anyone with a SUNet ID).

        Returns True if changed, else False (with a warning).
        """
        return cls._setStanfordSignIn(enabled, createAccounts=createAccounts, workgroups=workgroups, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def _setStanfordSignIn(cls, enabled, *, createAccounts=True, workgroups=None, settings=None, settingsName=None, postgres=None, sslRootCert=None, adminPassword=None, askAdministrator=True):
        """setStanfordSignIn, optionally with the database administrator's password (the database viewer's Accounts page)."""
        if not isinstance(enabled, bool) or not isinstance(createAccounts, bool):
            pglMessages.warning("enabled and createAccounts must be True or False.")
            return False
        try: workgroups = cls._checkNames(workgroups if workgroups is not None else [], "workgroups")
        except ValueError as error:
            pglMessages.warning(str(error))
            return False
        def work(connection, postgres):
            connection.execute(sql.SQL("SELECT {}(%s, %s, %s)").format(cls._function(postgres, "pgl_set_stanford_sign_in")), (enabled, createAccounts, workgroups))
            return True
        return bool(cls._changeAccounts("change how people sign in", work, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert,
                                        adminPassword=adminPassword, askAdministrator=askAdministrator))

    # =====================================================================
    @classmethod
    def signOut(cls, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Sign out of the database: the Stanford sign-in of this profile can no
        longer log in, and is forgotten here, so the next connection signs in
        at Stanford again. Returns whether there was one to end.
        """
        from .pglStanfordLoginService import pglStanfordSignIn
        postgres = cls._printPostgres(postgres=postgres, settings=settings, settingsName=settingsName)
        if postgres is None: return False
        if pglStanfordSignIn.cached(postgres) is None: return False
        try:
            with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
                if connection is not None: connection.execute(sql.SQL("SELECT {}()").format(cls._function(postgres, "pgl_end_sign_in")))
        except psycopg.Error as error:
            pglMessages.warning(f"Could not end the sign-in on the server ({cls._problem(error)}); it is forgotten here, and ends by itself when it expires.", level=1)
        pglStanfordSignIn.forget(postgres)
        return True

    # =====================================================================
    # Notes on checkpoints, QA flags among them (pglDatabase.addSessionNote; session.addNote, session.setQA), and edits of a
    # session's metadata (pglDatabase.setSessionMetadata; session.setMetadata): migration 0035_session_metadata_and_notes.sql
    # =====================================================================
    # the metadata a person can edit (setSessionMetadata), in the order the database viewer's dialog shows them, with their names there
    METADATA_FIELDS = ("checkpointName", "experimentName", "subjectID")
    METADATA_LABELS = {"checkpointName": "Checkpoint name", "experimentName": "Experiment name", "subjectID": "Subject ID"}
    # a run without an experiment name or subject ID, as lists show it and as setSessionMetadata takes it
    UNKNOWN_LABEL = "Unknown"

    # =====================================================================
    @classmethod
    def _sessionPostgres(cls, session, what):
        """The database a session was loaded from or saved to, and its checkpoint; (None, None) with a warning if it has none."""
        from .pglDatabase import pglDatabase
        from .pglPostgres import pglPostgres
        try: reference = pglDatabase._getBoundCheckpointReference(session)
        except ValueError as error:
            pglMessages.warning(f"Could not {what}. {error}")
            return None, None
        if reference is None:
            pglMessages.warning(f"Could not {what}: the session is not saved in a database. Save it, or load it with pglDatabase.loadSession(sessionID), first.")
            return None, None
        postgres = getattr(session, "_checkpointPostgres", None)
        if postgres is None: postgres = pglPostgres.fromSettings(settingsName=reference["databaseName"])
        if postgres is None: return None, None
        return postgres, reference

    # =====================================================================
    @staticmethod
    def _actingUsername(postgres):
        """Who the shared login acts as (notes and edits record it; an account's own login records the account): the creator name of
        the settings postgres was made from, else of the default settings."""
        from .pglDatabase import pglDatabase
        with pglMessages.collectWarnings():
            settings = pglDatabase.getSettings(settingsName=getattr(postgres, "_settingsName", None))
        return settings.creatorName() if settings is not None else ""

    # =====================================================================
    @staticmethod
    def _checkSessionID(sessionID):
        if type(sessionID) is not int or not 0 <= sessionID <= 9223372036854775807: raise ValueError(f"sessionID is a checkpoint's number (a nonnegative integer), not {sessionID!r}.")

    # =====================================================================
    @classmethod
    def _sessionHistoryProblem(cls, what, error):
        """The warning for a failed note or metadata edit: what happened first, then why."""
        if isinstance(error, (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedFunction)):
            return f"{what}: this database has no notes or metadata edits yet.\n\nApply its pending migrations (Update schema in the database viewer, or pglDatabase.applyMigrations()) and try again."
        if isinstance(error, psycopg.errors.SerializationFailure):
            return f"{what}: it changed since it was read.\n\n{cls._problem(error)}"
        if isinstance(error, psycopg.Error): return f"{what}.\n\n{cls._problem(error)}"
        # a ValueError says why in words (a bad argument, a missing checkpoint); anything else is unexpected, so name the error
        return f"{what}.\n\n{error}" if isinstance(error, ValueError) else f"{what}.\n\n{pglMessages.formatError(error)}"

    # =====================================================================
    @staticmethod
    def _qaRecord(record):
        """A QA state as the catalog gives it (state, comment, setBy, and setAt as text), with setAt a datetime; None for none."""
        if not isinstance(record, dict) or not record.get("state"): return None
        from datetime import datetime
        setAt = record.get("setAt")
        if isinstance(setAt, str):
            try: setAt = datetime.fromisoformat(setAt)
            except ValueError: setAt = None
        return dict(state=record["state"], comment=record.get("comment") or "", setBy=record.get("setBy"), setAt=setAt)

    # =====================================================================
    @staticmethod
    def _noteRecord(record):
        """A note as the catalog gives it (text, qa, writtenBy, and writtenAt as text), with writtenAt a datetime; None for none."""
        if not isinstance(record, dict) or not record.get("text"): return None
        from datetime import datetime
        writtenAt = record.get("writtenAt")
        if isinstance(writtenAt, str):
            try: writtenAt = datetime.fromisoformat(writtenAt)
            except ValueError: writtenAt = None
        return dict(text=record["text"], qa=record.get("qa"), writtenBy=record.get("writtenBy"), writtenAt=writtenAt)

    # =====================================================================
    # Notes
    # =====================================================================
    @classmethod
    def addSessionNote(cls, sessionID, text="", *, qa=None, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Add a note to checkpoint sessionID, recorded with who wrote it and
        when. A note belongs to that checkpoint and is kept as written (notes
        are never changed). Anyone who can view the database can add one.

        qa makes it a QA flag on that checkpoint: "firstPass" (the first
        look) or "issue" (which needs text saying what it is), which need the
        qa permission, or "complete" (the final sign-off) or "cleared"
        (earlier flags no longer apply), which need qaManage (QA_STATES,
        QA_PERMISSIONS). A checkpoint's QA state is its latest QA flag.

        Returns True if it was added (False, with a warning, if not).

        Example:
            pglDatabase.addSessionNote(92, "Run 3 has no eye data")
            pglDatabase.addSessionNote(92, "Looks good", qa="complete")
        """
        what = f"The note was not added to checkpoint {sessionID}"
        try:
            cls._checkSessionID(sessionID)
            if text is None: text = ""
            if not isinstance(text, str): raise ValueError("text is the note, a string.")
            if qa is not None and qa not in cls.QA_STATES: raise ValueError(f"qa is one of {', '.join(cls.QA_STATES)} (or None for a plain note), not {qa!r}.")
            if not text.strip() and qa in (None, "issue"): raise ValueError("An issue needs text saying what it is." if qa else "A note needs its text.")
            postgres = cls._printPostgres(postgres=postgres, settings=settings, settingsName=settingsName)
            if postgres is None: return False
            with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
                if connection is None: return False
                connection.execute(sql.SQL("SELECT {}(%s, %s, %s, %s)").format(cls._function(postgres, "pgl_add_session_note")), (sessionID, text, qa, cls._actingUsername(postgres)))
        except Exception as error:
            pglMessages.warning(cls._sessionHistoryProblem(what, error))
            return False
        return True

    # =====================================================================
    @classmethod
    def getSessionNotes(cls, sessionID, *, allNotes=False, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        The notes on checkpoint sessionID, QA flags among them, oldest first
        (deleted ones left out: deleteSessionNote).

        allNotes: also those on every other checkpoint of its session (its
        raw session and the checkpoints derived from it).

        Returns:
            list of dict: noteID, sessionID (the checkpoint it is on), text,
            qa (a QA flag's state, else None), writtenBy and writtenAt. An
            empty list, with a warning, if they could not be read.

        Example:
            for note in pglDatabase.getSessionNotes(92): print(note["writtenBy"], note["text"])
        """
        try:
            return cls._readSessionNotes(sessionID, allNotes=allNotes, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)
        except Exception as error:
            pglMessages.warning(cls._sessionHistoryProblem(f"The notes on checkpoint {sessionID} could not be read", error))
            return []

    # =====================================================================
    @classmethod
    def _readSessionNotes(cls, sessionID, *, allNotes=False, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """getSessionNotes; raises when they cannot be read."""
        cls._checkSessionID(sessionID)
        postgres = cls._printPostgres(postgres=postgres, settings=settings, settingsName=settingsName)
        if postgres is None: raise ValueError("The database settings could not be read.")
        schema = postgres.databaseSchema
        with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
            if connection is None: raise ValueError("The connection was cancelled.")
            rows = connection.execute(sql.SQL(
                "SELECT note.note_id, note.session_id, note.body, note.qa_state, author.username, note.created_at FROM {notes} AS note "
                "JOIN {users} AS author ON author.user_id = note.created_by "
                "WHERE CASE WHEN %(all)s THEN {lineage}(note.session_id) = {lineage}(%(id)s) ELSE note.session_id = %(id)s END ORDER BY note.note_id").format(
                notes=sql.Identifier(schema, "session_notes_current"), users=sql.Identifier(schema, "users"), lineage=cls._function(postgres, "pgl_lineage_root")),
                {"id": sessionID, "all": bool(allNotes)}).fetchall()
        return [dict(noteID=noteID, sessionID=checkpoint, text=body or "", qa=qa, writtenBy=author, writtenAt=written) for noteID, checkpoint, body, qa, author, written in rows]

    # =====================================================================
    @classmethod
    def deleteSessionNote(cls, noteID, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Delete note noteID (a QA flag among them; getSessionNotes gives each
        note's noteID). Its author may delete it; anyone else needs the
        qaManage permission. A deleted note leaves every list, count and the
        database viewer's marks (a deleted QA flag gives its checkpoint the
        QA state of the flag before it), but is kept in the database with
        who deleted it and when.

        Returns True if it was deleted (False, with a warning, if not).

        Example:
            note = pglDatabase.getSessionNotes(92)[-1]
            pglDatabase.deleteSessionNote(note["noteID"])
        """
        what = f"Note {noteID} was not deleted"
        try:
            if type(noteID) is not int or noteID < 0: raise ValueError(f"noteID is a note's number (getSessionNotes gives each note's noteID), not {noteID!r}.")
            postgres = cls._printPostgres(postgres=postgres, settings=settings, settingsName=settingsName)
            if postgres is None: return False
            with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
                if connection is None: return False
                connection.execute(sql.SQL("SELECT {}(%s, %s)").format(cls._function(postgres, "pgl_delete_session_note")), (noteID, cls._actingUsername(postgres)))
        except Exception as error:
            pglMessages.warning(cls._sessionHistoryProblem(what, error))
            return False
        return True

    # =====================================================================
    @staticmethod
    def _noteTime(moment):
        """When a note was written or an edit made, in this computer's time zone, e.g. Dec 31, 2026 13:41."""
        if moment is None: return "?"
        moment = moment.astimezone()
        return f"{moment:%b} {moment.day}, {moment.year} {moment:%H:%M}"

    # =====================================================================
    @classmethod
    def printSessionNotes(cls, sessionID, *, allNotes=False, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Print the notes on checkpoint sessionID (getSessionNotes), oldest
        first, each with who wrote it and when; allNotes: also those on the
        other checkpoints of its session.

        Example:
            pglDatabase.printSessionNotes(92)
        """
        notes = cls.getSessionNotes(sessionID, allNotes=allNotes, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)
        where = f"checkpoint {sessionID}" + ("'s session" if allNotes else "")
        if not notes:
            pglMessages.print(f"No notes on {where}.")
            return
        pglMessages.print(f"Notes on {where} ({len(notes)}):")
        for number, note in enumerate(notes, 1):
            parts = [f"Note {number}"] + ([cls.QA_LABELS.get(note["qa"], note["qa"])] if note["qa"] else []) + [note["writtenBy"] or "?", cls._noteTime(note["writtenAt"])]
            if note["sessionID"] != sessionID: parts.append(f"on checkpoint {note['sessionID']}")
            pglMessages.print("  " + " · ".join(parts))
            for line in (note["text"] or "(no text)").splitlines(): pglMessages.print(f"      {line}")

    # =====================================================================
    @classmethod
    def _printNotesSummary(cls, postgres, sessionID):
        """The database viewer's session summary: the checkpoint's QA state (its latest QA flag) and how many notes it has; nothing
        without notes."""
        with pglMessages.collectWarnings():
            notes = cls.getSessionNotes(sessionID, postgres=postgres)
        if not notes: return
        pglMessages.print()
        flags = [note for note in notes if note["qa"]]
        if flags:
            latest = flags[-1]
            pglMessages.print(f"  QA    : {cls.QA_LABELS.get(latest['qa'], latest['qa'])}" + (f" — {latest['text']}" if latest["text"] else "") + f"  ({latest['writtenBy']}, {cls._noteTime(latest['writtenAt'])})")
        pglMessages.print(f"  Notes : {len(notes)} (click the folded corner of the checkpoint's box to see them)")

    # =====================================================================
    # QA flags: notes with a QA state (session.setQA, session.getQA)
    # =====================================================================
    @classmethod
    def _setQA(cls, session, state, comment=""):
        """session.setQA: flag the QA of the checkpoint the session was loaded from or saved to. True if it was flagged."""
        if state not in cls.QA_STATES:
            pglMessages.warning(f"QA states are {', '.join(cls.QA_STATES)}, not {state!r}, e.g. session.setQA('firstPass').")
            return False
        postgres, reference = cls._sessionPostgres(session, "set the session's QA")
        if postgres is None: return False
        return cls.addSessionNote(reference["sessionID"], comment or "", qa=state, postgres=postgres)

    # =====================================================================
    @classmethod
    def _getQA(cls, session):
        """session.getQA: the QA state of the checkpoint the session was loaded from or saved to, and its flags."""
        postgres, reference = cls._sessionPostgres(session, "read the session's QA")
        if postgres is None: return None
        try:
            notes = cls._readSessionNotes(reference["sessionID"], postgres=postgres)
        except Exception as error:
            pglMessages.warning(cls._sessionHistoryProblem(f"The QA of checkpoint {reference['sessionID']} could not be read", error))
            return None
        history = [dict(state=note["qa"], comment=note["text"], setBy=note["writtenBy"], setAt=note["writtenAt"], sessionID=note["sessionID"]) for note in notes if note["qa"]]
        latest = history[-1] if history else {}
        return dict(state=latest.get("state"), comment=latest.get("comment", ""), setBy=latest.get("setBy"), setAt=latest.get("setAt"), history=history)

    # =====================================================================
    # Metadata edits
    # =====================================================================
    @classmethod
    def getSessionMetadata(cls, sessionID, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        The metadata of checkpoint sessionID that setSessionMetadata edits,
        and how it was edited.

        Returns:
            dict:
                checkpointName: its name (None if it has none)
                experimentName, subjectID: its session's experiment names and
                    subject IDs, each a list in the order its runs first have
                    them ("Unknown" for runs without one), with its edits
                labels: each run's runIndex, experimentName and subjectID
                    (one entry, runIndex None, for a session without runs)
                original: checkpointName, experimentName and subjectID as
                    they were before any edit
                edited: whether any of them differs from the original
                edits: every edit of them, oldest first: dict of editID,
                    field, before and after (as the lists above show them),
                    reverted (an edit putting back the original), editedBy,
                    editedAt and sessionID (the checkpoint edited from)
            None, with a warning, if it could not be read.

        Example:
            print(pglDatabase.getSessionMetadata(92)["subjectID"])
        """
        try:
            return cls._readSessionMetadata(sessionID, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)[0]
        except Exception as error:
            pglMessages.warning(cls._sessionHistoryProblem(f"The metadata of checkpoint {sessionID} could not be read", error))
            return None

    # =====================================================================
    @classmethod
    def _labelList(cls, labels, field):
        """The distinct values of field (experimentName or subjectID) in labels, in the order the runs first have them, "Unknown" for none."""
        return list(dict.fromkeys(label.get(field) or cls.UNKNOWN_LABEL for label in labels)) if labels else [cls.UNKNOWN_LABEL]

    # =====================================================================
    @staticmethod
    def _runKey(label):
        """How an edit names a run: its index as text, or "session" for a session without runs."""
        return "session" if label.get("runIndex") is None else str(label["runIndex"])

    # =====================================================================
    @classmethod
    def _readSessionMetadata(cls, sessionID, *, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """getSessionMetadata, and the postgres it read it from; raises when it cannot be read."""
        cls._checkSessionID(sessionID)
        postgres = cls._printPostgres(postgres=postgres, settings=settings, settingsName=settingsName)
        if postgres is None: raise ValueError("The database settings could not be read.")
        schema = postgres.databaseSchema
        with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
            if connection is None: raise ValueError("The connection was cancelled.")
            row = connection.execute(sql.SQL("SELECT checkpoint_name, {labels}(session_id, true), {lineage}(session_id) FROM {sessions} WHERE session_id = %s AND removed_at IS NULL").format(
                labels=cls._function(postgres, "pgl_session_labels"), lineage=cls._function(postgres, "pgl_lineage_root"), sessions=sql.Identifier(schema, "session")), (sessionID,)).fetchone()
            if row is None: raise ValueError(f"There is no checkpoint {sessionID}.")
            checkpointName, labels, lineage = row
            edits = connection.execute(sql.SQL(
                "SELECT edit.edit_id, edit.field, edit.old_value, edit.new_value, edit.reverted, author.username, edit.created_at, edit.session_id FROM {edits} AS edit "
                "JOIN {users} AS author ON author.user_id = edit.created_by WHERE edit.root_session_id = %s AND (edit.field <> 'checkpointName' OR edit.session_id = %s) "
                "ORDER BY edit.edit_id").format(edits=sql.Identifier(schema, "session_metadata_edits"), users=sql.Identifier(schema, "users")), (lineage, sessionID)).fetchall()
        labels = [label for label in (labels or []) if isinstance(label, dict)]
        # the original: each value as the first edit of it found it
        original = {"checkpointName": checkpointName}
        originalLabels = {cls._runKey(label): dict(label) for label in labels}
        seen = set()
        for _, field, oldValue, _, _, _, _, _ in edits:
            if field == "checkpointName":
                if field not in seen: original["checkpointName"] = oldValue
                seen.add(field)
                continue
            for runKey, value in (oldValue or {}).items():
                if (field, runKey) not in seen and runKey in originalLabels: originalLabels[runKey][field] = value
                seen.add((field, runKey))
        def shown(field, value):
            """An edit's before or after as the lists show it."""
            if field == "checkpointName": return value
            return ", ".join(dict.fromkeys((item or cls.UNKNOWN_LABEL) for item in (value or {}).values()))
        metadata = {
            "checkpointName": checkpointName, "labels": labels,
            "experimentName": cls._labelList(labels, "experimentName"), "subjectID": cls._labelList(labels, "subjectID"),
            "original": {"checkpointName": original["checkpointName"], "experimentName": cls._labelList(list(originalLabels.values()), "experimentName"),
                         "subjectID": cls._labelList(list(originalLabels.values()), "subjectID")},
            "edits": [dict(editID=editID, field=field, before=shown(field, oldValue), after=shown(field, newValue), reverted=reverted, editedBy=author, editedAt=editedAt, sessionID=checkpoint)
                      for editID, field, oldValue, newValue, reverted, author, editedAt, checkpoint in edits],
        }
        metadata["edited"] = original["checkpointName"] != checkpointName or any(originalLabels[cls._runKey(label)].get(field) != label.get(field) for label in labels for field in ("experimentName", "subjectID"))
        metadata["_originalLabels"] = originalLabels
        return metadata, postgres

    # =====================================================================
    @classmethod
    def _metadataLabel(cls, field):
        """A metadata field's name within a sentence, e.g. "subject ID"."""
        label = cls.METADATA_LABELS[field]
        return label[0].lower() + label[1:]

    # =====================================================================
    @classmethod
    def _metadataValues(cls, value, field):
        """setSessionMetadata's experimentName or subjectID as a list of values (None for "Unknown"): a list, or text separated by commas."""
        items = value.split(",") if isinstance(value, str) else list(value) if isinstance(value, (list, tuple)) else None
        if items is None or not all(isinstance(item, str) for item in items): raise ValueError(f"{field} is text (several separated by commas) or a list of text, not {value!r}.")
        items = [item.strip() for item in items]
        if not items or any(not item for item in items): raise ValueError(f"Each {cls._metadataLabel(field)} needs text: {value!r} has an empty one (use {cls.UNKNOWN_LABEL} for none).")
        if any(character in item for item in items for character in ("\x00", "\n", "\r")): raise ValueError(f"A {cls._metadataLabel(field)} cannot hold a newline.")
        return [None if item == cls.UNKNOWN_LABEL else item for item in items]

    # =====================================================================
    @classmethod
    def _planMetadataEdits(cls, metadata, checkpointName=None, experimentName=None, subjectID=None, *, revert=None):
        """The edits that make metadata (getSessionMetadata's) take these values (None: unchanged), or with revert (the fields to put
        back) the originals: (changes as pgl_edit_session_metadata takes them, what each changes as setSessionMetadata returns it).
        Raises ValueError for values it cannot take."""
        changes, described = [], []
        labels = metadata["labels"]
        wanted = {"checkpointName": checkpointName, "experimentName": experimentName, "subjectID": subjectID}
        for field in cls.METADATA_FIELDS:
            if revert is not None:
                if field not in revert: continue
            elif wanted[field] is None: continue
            if field == "checkpointName":
                if revert is not None: after = metadata["original"]["checkpointName"]
                else:
                    if not isinstance(checkpointName, str) or any(character in checkpointName for character in ("\x00", "\n", "\r")): raise ValueError("checkpointName is one line of text.")
                    after = checkpointName.strip() or None
                if after == metadata["checkpointName"]: continue
                changes.append({"field": field, "oldValue": metadata["checkpointName"], "newValue": after, "reverted": revert is not None})
                described.append(dict(field=field, label=cls.METADATA_LABELS[field], before=metadata["checkpointName"], after=after, runs=None))
                continue
            if revert is not None:
                newByRun = {cls._runKey(label): metadata["_originalLabels"][cls._runKey(label)].get(field) for label in labels}
            else:
                values, current = cls._metadataValues(wanted[field], field), [None if item == cls.UNKNOWN_LABEL else item for item in cls._labelList(labels, field)]
                if len(values) == 1: mapping = {item: values[0] for item in current}
                elif len(values) == len(current): mapping = dict(zip(current, values))
                else: raise ValueError(f"Give one {cls._metadataLabel(field)}, which all runs get, or {len(current)} ({', '.join(cls._labelList(labels, field))}), which replace those one for one; not {len(values)}.")
                newByRun = {cls._runKey(label): mapping[label.get(field)] for label in labels}
            oldByRun = {cls._runKey(label): label.get(field) for label in labels}
            runKeys = [runKey for runKey in oldByRun if newByRun.get(runKey) != oldByRun[runKey]]
            if not runKeys: continue
            changes.append({"field": field, "oldValue": {runKey: oldByRun[runKey] for runKey in runKeys}, "newValue": {runKey: newByRun[runKey] for runKey in runKeys}, "reverted": revert is not None})
            after = [dict(label, **{field: newByRun[cls._runKey(label)]}) for label in labels]
            described.append(dict(field=field, label=cls.METADATA_LABELS[field], before=", ".join(cls._labelList(labels, field)), after=", ".join(cls._labelList(after, field)),
                                  runs=None if runKeys == ["session"] else [int(runKey) for runKey in runKeys]))
        return changes, described

    # =====================================================================
    @classmethod
    def setSessionMetadata(cls, sessionID, *, checkpointName=None, experimentName=None, subjectID=None, preview=False, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Edit the metadata of checkpoint sessionID: its name (checkpointName),
        and its session's experiment name and subject ID, which every
        checkpoint of the session (its raw session and those derived from
        it) then shows, in the database viewer and when loaded. Saved files
        are not changed: each edit is kept with who made it and when
        (getSessionMetadata), and revertSessionMetadata puts the originals
        back. Needs the edit permission. None leaves a value as it is.

        experimentName and subjectID each take one value, which every run
        gets, or as many as the session has now (getSessionMetadata's list,
        in its order), which replace those one for one: the runs with the
        first get the first, and so on. Give several as a list or as text
        separated by commas. "Unknown" stands for none. checkpointName ""
        clears the name.

        preview: return the changes without making them.

        Returns:
            list of dict, one per value changed: field, label (its name),
            before and after (as getSessionMetadata's lists show them) and
            runs (the run indices changed; None for the name, or a session
            without runs). An empty list if nothing changes; None, with a
            warning, if the edit could not be made.

        Example:
            pglDatabase.setSessionMetadata(92, subjectID="s0005")
            pglDatabase.setSessionMetadata(92, subjectID="s0005, s0006", checkpointName="Motion corrected")
        """
        return cls._changeSessionMetadata(sessionID, dict(checkpointName=checkpointName, experimentName=experimentName, subjectID=subjectID), None, preview=preview,
                                          settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def revertSessionMetadata(cls, sessionID, *, fields=None, preview=False, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """
        Put back the original metadata of checkpoint sessionID (as it was
        before any setSessionMetadata edit): its name, and its session's
        experiment name and subject ID. The revert is kept as another edit,
        so the history shows what happened. Needs the edit permission.

        fields: only these ("checkpointName", "experimentName", "subjectID");
        None for all. preview: return the changes without making them.

        Returns the changes as setSessionMetadata does ([] if nothing was
        edited; None, with a warning, if they could not be made).

        Example:
            pglDatabase.revertSessionMetadata(92)
        """
        if fields is None: fields = cls.METADATA_FIELDS
        elif isinstance(fields, str): fields = [fields]
        return cls._changeSessionMetadata(sessionID, None, list(fields), preview=preview, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)

    # =====================================================================
    @classmethod
    def _changeSessionMetadata(cls, sessionID, values, revert, *, preview=False, settings=None, settingsName=None, postgres=None, sslRootCert=None):
        """setSessionMetadata (values) and revertSessionMetadata (revert: the fields to put back)."""
        what = f"The metadata of checkpoint {sessionID} was not {'reverted' if revert is not None else 'edited'}"
        try:
            if revert is not None and not set(revert) <= set(cls.METADATA_FIELDS): raise ValueError(f"fields are among {', '.join(cls.METADATA_FIELDS)}, not {revert!r}.")
            metadata, postgres = cls._readSessionMetadata(sessionID, settings=settings, settingsName=settingsName, postgres=postgres, sslRootCert=sslRootCert)
            changes, described = cls._planMetadataEdits(metadata, **(values or {}), revert=revert)
            if preview or not changes: return described
            with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
                if connection is None: return None
                connection.execute(sql.SQL("SELECT {}(%s, %s::jsonb, %s)").format(cls._function(postgres, "pgl_edit_session_metadata")), (sessionID, json.dumps(changes), cls._actingUsername(postgres)))
        except Exception as error:
            pglMessages.warning(cls._sessionHistoryProblem(what, error))
            return None
        for change in described: pglMessages.message(f"{change['label']} of checkpoint {sessionID}{'' if change['field'] == 'checkpointName' else chr(39) + 's session'}: {change['before'] or '(none)'} → {change['after'] or '(none)'}", wrapText=False)
        return described

    # =====================================================================
    @classmethod
    def _sessionMetadataEdited(cls, session, described):
        """After setMetadata or revertMetadata on a loaded session: give it the edited name and labels, as loading it again would."""
        if not described: return
        postgres, reference = cls._sessionPostgres(session, "read the session's metadata")
        if postgres is None: return
        with pglMessages.collectWarnings():
            metadata = cls.getSessionMetadata(reference["sessionID"], postgres=postgres)
        if metadata is None: return
        session.checkpointName = metadata["checkpointName"]
        try: session._applyLabelEdits(metadata["labels"], session.getSessionLabels())
        except Exception as error: pglMessages.warning(f"The session as loaded still has its old experiment name or subject ID: its labels could not be read.\n\nLoad it again to see the edit. ({error})", level=1)
